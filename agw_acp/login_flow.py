"""Interactive OAuth login bridge and callback relay driving unmodified `agy acp --login`."""

from __future__ import annotations

import asyncio
import codecs
import hmac
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from .account_manager import AccountManager
from .acp_process import _build_subprocess_env, resolve_command_argv
from .config import GatewayConfig
from .log_buffer import redact_sensitive_text

log = logging.getLogger("agw_acp.login")

MAX_ACTIVE_LOGIN_FLOWS = 10
MAX_CALLBACK_INPUT_LEN = 4096
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "expired"})

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_OAUTH_URL_RE = re.compile(r"https://accounts\.google\.com/[^\s\"'<>\x00-\x1f\x7f]+")
_EMAIL_LOGIN_PATTERNS = (
    re.compile(r"(?i)logged\s+in\s+as\s+([^\s,;:<>\"']+@[^\s,;:<>\"']+?)(?:\.(?:\s|$)|[\s,;:<>\"']|$)"),
    re.compile(r"(?i)authenticated\s+successfully\s+as\s+([^\s,;:<>\"']+@[^\s,;:<>\"']+?)(?:\.(?:\s|$)|[\s,;:<>\"']|$)"),
)


def strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def parse_oauth_url_metadata(auth_url: str) -> Tuple[str, str, str, Optional[int], str]:
    """Extract (oauth_state, redirect_uri, oauth_mode, loopback_port, loopback_path) from Google OAuth URL."""
    parsed = urlparse(auth_url)
    qs = parse_qs(parsed.query)
    oauth_state = (qs.get("state") or [""])[0].strip()
    redirect_uri = (qs.get("redirect_uri") or [""])[0].strip()
    oauth_mode = "oob"
    loopback_port: Optional[int] = None
    loopback_path = "/auth/callback"
    if redirect_uri:
        rp = urlparse(redirect_uri)
        host = (rp.hostname or "").lower()
        try:
            port = rp.port
        except ValueError:
            port = None
        if rp.scheme == "http" and host in ("localhost", "127.0.0.1") and port and 1 <= port <= 65535:
            oauth_mode = "loopback"
            loopback_port = port
            loopback_path = rp.path or "/auth/callback"
    return oauth_state, redirect_uri, oauth_mode, loopback_port, loopback_path


def parse_callback_input(raw_input: str) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """Parse user-pasted callback URL or raw authorization code.

    Returns `(stdin_payload, extracted_code, extracted_state, oauth_error)`.
    """
    raw_str = raw_input or ""
    cleaned = raw_str.strip()
    if not cleaned:
        raise ValueError("Callback URL or authorization code cannot be empty")
    if len(cleaned) > MAX_CALLBACK_INPUT_LEN:
        raise ValueError(f"Callback input exceeds maximum length ({MAX_CALLBACK_INPUT_LEN})")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("Callback input must be a single line without control characters")

    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        qs = parse_qs(parsed.query)
        oauth_err = (qs.get("error") or [None])[0]
        if oauth_err:
            err_desc = (qs.get("error_description") or [""])[0]
            msg = f"{oauth_err[:120]}: {err_desc[:240]}".strip(": ")
            st = (qs.get("state") or [None])[0]
            return cleaned, None, (st.strip() if st else None), msg
        code = (qs.get("code") or [None])[0]
        state = (qs.get("state") or [None])[0]
        if not code:
            raise ValueError("Callback URL does not contain a 'code' query parameter")
        return cleaned, code.strip(), (state.strip() if state else None), None

    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Authorization code must not contain whitespace; paste either the full URL or the code")
    return cleaned, cleaned, None, None


@dataclass
class LoginFlow:
    """Tracks one live `agy acp --login` subprocess and its OAuth callback state."""

    flow_id: str
    account_id: str
    label: str
    created_at: float
    expires_at: float
    proc: asyncio.subprocess.Process
    status: str = "starting"  # starting | awaiting_callback | exchanging | completed | failed | cancelled | expired
    auth_url: str = ""
    oauth_state: str = ""
    agy_redirect_uri: str = ""
    oauth_mode: str = "oob"  # loopback | oob
    agy_loopback_port: Optional[int] = None
    agy_loopback_path: str = "/auth/callback"
    email: str = ""
    error: str = ""
    output_lines: List[str] = field(default_factory=list)
    url_ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    submit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    submitted: bool = False
    reader_tasks: List[asyncio.Task[None]] = field(default_factory=list)
    watcher_task: Optional[asyncio.Task[None]] = None

    def append_line(self, raw_line: str) -> None:
        cleaned = strip_ansi(raw_line).strip()
        if not cleaned:
            return
        if not self.auth_url:
            m = _OAUTH_URL_RE.search(cleaned)
            if m:
                self.auth_url = m.group(0).rstrip(".,);]")
                (
                    self.oauth_state,
                    self.agy_redirect_uri,
                    self.oauth_mode,
                    self.agy_loopback_port,
                    self.agy_loopback_path,
                ) = parse_oauth_url_metadata(self.auth_url)
                if self.status == "starting":
                    self.status = "awaiting_callback"
                self.url_ready_event.set()
        if not self.email:
            for pat in _EMAIL_LOGIN_PATTERNS:
                em = pat.search(cleaned)
                if em:
                    self.email = em.group(1).strip()
                    break
        redacted = redact_sensitive_text(cleaned)[:500]
        self.output_lines.append(redacted)
        if len(self.output_lines) > 40:
            del self.output_lines[:-40]

    def to_public_dict(self) -> Dict[str, Any]:
        rem = max(0, int(self.expires_at - time.monotonic()))
        return {
            "flow_id": self.flow_id,
            "account_id": self.account_id,
            "label": self.label,
            "status": self.status,
            "auth_url": self.auth_url,
            "state": self.oauth_state or self.flow_id,
            "oauth_mode": self.oauth_mode,
            "agy_redirect_uri": self.agy_redirect_uri,
            "gateway_callback_url": "/auth/callback",
            "email": self.email,
            "error": self.error,
            "expires_in": rem if self.status not in _TERMINAL_STATUSES else 0,
            "output_tail": self.output_lines[-8:],
        }


def _build_login_argv(acct_cfg: GatewayConfig) -> List[str]:
    argv = resolve_command_argv(list(acct_cfg.agy_command) + list(acct_cfg.agy_acp_subcommand))
    argv += ["--login", "--gemini-dir", str(acct_cfg.resolved_gemini_dir)]
    if acct_cfg.app_data_dir is not None:
        argv += ["--app-data-dir", str(acct_cfg.app_data_dir)]
    if acct_cfg.disable_telemetry:
        argv.append("--disable-telemetry")
    return argv


def _build_login_env(acct_cfg: GatewayConfig) -> Dict[str, str]:
    env = _build_subprocess_env(acct_cfg)
    env.setdefault("SSH_CONNECTION", "127.0.0.1 1 127.0.0.1 22")
    env["BROWSER"] = "false"
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    return env


async def _terminate_proc(proc: asyncio.subprocess.Process) -> None:
    try:
        if proc.stdin is not None and not proc.stdin.is_closing():
            proc.stdin.close()
    except Exception:
        pass
    if proc.returncode is None:
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
        except Exception:
            pass
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        try:
            transport.close()
        except Exception:
            pass


class LoginFlowManager:
    """Coordinates convenient browser/API OAuth login sessions over official `agy acp --login`."""

    def __init__(self, config: GatewayConfig, account_manager: AccountManager) -> None:
        self.config = config
        self.account_manager = account_manager
        self._lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._flows: Dict[str, LoginFlow] = {}

    async def start_login(
        self,
        *,
        account_id: Optional[str] = None,
        label: str = "",
        proxy_url: Optional[str] = None,
        use_default_slot: bool = False,
    ) -> Dict[str, Any]:
        # Serialize flow startup so concurrent starts for the same slot cannot overlap subprocesses.
        async with self._start_lock:
            rec, acct_cfg = await self.account_manager.ensure_account_for_login(
                account_id=account_id,
                label=label,
                proxy_url=proxy_url,
                use_default_slot=use_default_slot,
            )

            to_cancel: List[LoginFlow] = []
            now = time.monotonic()
            async with self._lock:
                for fid, fl in list(self._flows.items()):
                    if fl.status in _TERMINAL_STATUSES and (now - fl.created_at) > 600.0:
                        self._flows.pop(fid, None)
                    elif fl.account_id == rec.account_id and fl.status not in _TERMINAL_STATUSES:
                        to_cancel.append(fl)
                        self._flows.pop(fid, None)
                # Prefer evicting terminal flows before evicting active flows when hitting cap.
                while len(self._flows) >= MAX_ACTIVE_LOGIN_FLOWS:
                    terminal_ids = [k for k, v in self._flows.items() if v.status in _TERMINAL_STATUSES]
                    if terminal_ids:
                        oldest_id = min(terminal_ids, key=lambda k: self._flows[k].created_at)
                        self._flows.pop(oldest_id, None)
                    else:
                        oldest_id = min(self._flows, key=lambda k: self._flows[k].created_at)
                        to_cancel.append(self._flows.pop(oldest_id))

            for old in to_cancel:
                await self._finalize_cancel(
                    old,
                    status="cancelled",
                    reason="Superseded by newer login flow",
                    clear_account_pending=(old.account_id != rec.account_id),
                )

            argv = _build_login_argv(acct_cfg)
            env = _build_login_env(acct_cfg)
            log.info("Starting interactive ACP OAuth login flow for account=%s", rec.account_id)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(acct_cfg.resolved_workspace_dir),
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except Exception as exc:
                await self.account_manager.mark_login_failed(rec.account_id, f"Failed to spawn agy login: {exc}")
                raise RuntimeError(f"Failed to launch agy acp --login: {exc}") from exc

            flow_id = f"flow_{uuid.uuid4().hex[:16]}"
            flow = LoginFlow(
                flow_id=flow_id,
                account_id=rec.account_id,
                label=rec.label or rec.account_id,
                created_at=now,
                expires_at=now + self.config.login_flow_ttl,
                proc=proc,
            )
            self.account_manager.set_active_login_flow(rec.account_id, flow_id)
            flow.reader_tasks = [
                asyncio.create_task(self._read_stream(flow, proc.stdout), name=f"login-out-{flow_id[:10]}"),
                asyncio.create_task(self._read_stream(flow, proc.stderr), name=f"login-err-{flow_id[:10]}"),
            ]
            flow.watcher_task = asyncio.create_task(self._watch_flow(flow), name=f"login-watch-{flow_id[:10]}")

            async with self._lock:
                self._flows[flow_id] = flow

        url_wait = asyncio.create_task(flow.url_ready_event.wait())
        done_wait = asyncio.create_task(flow.done_event.wait())
        try:
            await asyncio.wait(
                {url_wait, done_wait},
                timeout=self.config.login_start_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for w in (url_wait, done_wait):
                if not w.done():
                    w.cancel()
                    try:
                        await w
                    except (asyncio.CancelledError, Exception):
                        pass

        if flow.status == "completed":
            out = flow.to_public_dict()
            out["success"] = True
            out["already_authenticated"] = not bool(flow.auth_url)
            return out

        if flow.status in _TERMINAL_STATUSES:
            raise RuntimeError(flow.error or "agy acp --login exited before emitting OAuth URL")

        if not flow.auth_url:
            await self._finalize_cancel(
                flow,
                status="failed",
                reason=f"Timed out after {self.config.login_start_timeout:.0f}s waiting for OAuth URL from agy acp --login",
            )
            raise RuntimeError(flow.error)

        out = flow.to_public_dict()
        out["success"] = True
        out["already_authenticated"] = False
        return out

    async def _read_stream(self, flow: LoginFlow, stream: Optional[asyncio.StreamReader]) -> None:
        """Incremental UTF-8 line-buffered reader preventing OAuth URL truncation across chunk boundaries (P0-3)."""
        if stream is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""
        try:
            while True:
                data = await stream.read(4096)
                if not data:
                    break
                buf += decoder.decode(data, final=False).replace("\r\n", "\n").replace("\r", "\n")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    flow.append_line(line)
                # Guard unbounded non-newline spam while keeping URL lines intact (Google OAuth URLs < 4 KB).
                if len(buf) > 16384:
                    flow.append_line(buf)
                    buf = ""
            buf += decoder.decode(b"", final=True)
            if buf.strip():
                flow.append_line(buf)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("Login stream read error (%s): %s", flow.flow_id, exc)

    async def _watch_flow(self, flow: LoginFlow) -> None:
        try:
            while True:
                rem = flow.expires_at - time.monotonic()
                try:
                    rc = await asyncio.wait_for(flow.proc.wait(), timeout=max(0.5, rem))
                    break
                except asyncio.TimeoutError:
                    if flow.expires_at > time.monotonic() and flow.status not in _TERMINAL_STATUSES:
                        continue
                    await _terminate_proc(flow.proc)
                    if flow.status not in _TERMINAL_STATUSES:
                        flow.status = "expired"
                        flow.error = "OAuth login flow timed out before completion"
                        await self.account_manager.mark_login_failed(
                            flow.account_id,
                            flow.error,
                            expected_flow_id=flow.flow_id,
                        )
                    return

            for rt in flow.reader_tasks:
                if not rt.done():
                    try:
                        await asyncio.wait_for(rt, timeout=2.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        pass

            # Never overwrite terminal failure/cancel/expiry status set by _finalize_cancel (P0-5).
            if flow.status in _TERMINAL_STATUSES:
                return

            if rc == 0:
                flow.status = "completed"
                flow.error = ""
                await self.account_manager.mark_login_succeeded(
                    flow.account_id,
                    email=flow.email,
                    expected_flow_id=flow.flow_id,
                )
                log.info("ACP OAuth login succeeded: account=%s email=%s", flow.account_id, flow.email or "(unknown)")
            else:
                flow.status = "failed"
                tail = " | ".join(flow.output_lines[-3:]) if flow.output_lines else ""
                flow.error = f"agy acp --login exited with code {rc}" + (f": {tail}" if tail else "")
                await self.account_manager.mark_login_failed(
                    flow.account_id,
                    flow.error,
                    expected_flow_id=flow.flow_id,
                )
                log.warning("ACP OAuth login failed: account=%s rc=%s", flow.account_id, rc)
        except asyncio.CancelledError:
            raise
        finally:
            cur = asyncio.current_task()
            for rt in flow.reader_tasks:
                if not rt.done():
                    rt.cancel()
            for rt in flow.reader_tasks:
                if rt is not cur:
                    try:
                        await rt
                    except (asyncio.CancelledError, Exception):
                        pass
            transport = getattr(flow.proc, "_transport", None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
            flow.done_event.set()

    async def _finalize_cancel(
        self,
        flow: LoginFlow,
        *,
        status: str,
        reason: str,
        clear_account_pending: bool = True,
    ) -> None:
        if flow.status in _TERMINAL_STATUSES:
            return
        flow.status = status
        flow.error = redact_sensitive_text(reason)[:300]
        cur = asyncio.current_task()
        if flow.watcher_task is not None and flow.watcher_task is not cur and not flow.watcher_task.done():
            flow.watcher_task.cancel()
        await _terminate_proc(flow.proc)
        for task in flow.reader_tasks:
            if not task.done():
                task.cancel()
        for task in flow.reader_tasks:
            if task is not cur:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if flow.watcher_task is not None and flow.watcher_task is not cur:
            try:
                await flow.watcher_task
            except (asyncio.CancelledError, Exception):
                pass
        flow.done_event.set()
        if status == "failed":
            await self.account_manager.mark_login_failed(flow.account_id, flow.error, expected_flow_id=flow.flow_id)
        elif status == "cancelled" and clear_account_pending:
            await self.account_manager.clear_pending_login(flow.account_id, expected_flow_id=flow.flow_id)

    async def _resolve_flow(
        self,
        *,
        flow_id: Optional[str] = None,
        state: Optional[str] = None,
        allow_single_active_fallback: bool = True,
    ) -> LoginFlow:
        async with self._lock:
            if flow_id:
                fl = self._flows.get(flow_id.strip())
                if fl is None:
                    raise KeyError(f"Login flow not found: {flow_id}")
                return fl

            if state:
                target = state.strip()
                for fl in self._flows.values():
                    # Strictly match oauth_state when present; never allow flow_id to bypass oauth_state (P0-4).
                    if fl.oauth_state:
                        if hmac.compare_digest(fl.oauth_state, target):
                            return fl
                    elif hmac.compare_digest(fl.flow_id, target):
                        return fl
                raise KeyError("No active login flow matches the provided OAuth state")

            if allow_single_active_fallback:
                active = [
                    fl for fl in self._flows.values() if fl.status in ("starting", "awaiting_callback")
                ]
                if len(active) == 1:
                    return active[0]
                if len(active) > 1:
                    raise ValueError(
                        "Multiple login flows are active; supply flow_id or paste the full callback URL containing state"
                    )
            raise KeyError("No active login flow found; start a login flow first")

    async def submit_callback(
        self,
        *,
        callback_input: str,
        flow_id: Optional[str] = None,
        state: Optional[str] = None,
        allow_single_active_fallback: bool = True,
        reject_if_completed: bool = False,
    ) -> Dict[str, Any]:
        stdin_payload, extracted_code, extracted_state, oauth_error = parse_callback_input(callback_input)
        clean_state_arg = (state or "").strip() or None
        if clean_state_arg and extracted_state and not hmac.compare_digest(clean_state_arg, extracted_state):
            raise ValueError("OAuth state mismatch between parameter and callback URL")
        effective_state = clean_state_arg or extracted_state

        flow = await self._resolve_flow(
            flow_id=flow_id,
            state=effective_state,
            allow_single_active_fallback=allow_single_active_fallback,
        )

        # Validate state match BEFORE inspecting oauth_error so unauthenticated callers cannot abort flows (P0-4).
        if flow.oauth_state and effective_state and not hmac.compare_digest(flow.oauth_state, effective_state):
            raise ValueError("OAuth state mismatch: callback URL does not belong to this login flow")

        async with flow.submit_lock:
            if flow.status == "completed":
                if reject_if_completed:
                    raise KeyError("Login flow already completed")
                out = flow.to_public_dict()
                out["success"] = True
                out["message"] = "账号已完成登录"
                return out
            if flow.status in _TERMINAL_STATUSES:
                raise ValueError(flow.error or f"Login flow is already {flow.status}")

            if oauth_error:
                await self._finalize_cancel(flow, status="failed", reason=f"Google OAuth returned error: {oauth_error}")
                raise ValueError(flow.error)

            flow.status = "exchanging"
            flow.submitted = True
            # Extend watcher deadline so submissions made near flow expiry still get the full exchange timeout.
            flow.expires_at = max(flow.expires_at, time.monotonic() + float(self.config.login_exchange_timeout) + 5.0)
            if (
                flow.oauth_mode == "loopback"
                and flow.agy_loopback_port
                and extracted_code
                and stdin_payload.startswith("http://localhost/auth/callback?")
            ):
                base_redirect = (
                    flow.agy_redirect_uri.split("?", 1)[0]
                    if flow.agy_redirect_uri
                    else f"http://localhost:{flow.agy_loopback_port}{flow.agy_loopback_path}"
                )
                params = {"code": extracted_code}
                eff_st = flow.oauth_state or (effective_state or "")
                if eff_st:
                    params["state"] = eff_st
                stdin_payload = f"{base_redirect}?{urlencode(params)}"

            wrote_stdin = False
            if flow.proc.stdin is not None and not flow.proc.stdin.is_closing() and flow.proc.returncode is None:
                try:
                    flow.proc.stdin.write((stdin_payload + "\n").encode("utf-8"))
                    await flow.proc.stdin.drain()
                    wrote_stdin = True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    wrote_stdin = False

            if (
                not flow.done_event.is_set()
                and flow.oauth_mode == "loopback"
                and flow.agy_loopback_port
                and extracted_code
            ):
                wait_s = 2.5 if wrote_stdin else 0.05
                try:
                    await asyncio.wait_for(flow.done_event.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    await self._relay_to_local_agy_listener(
                        port=flow.agy_loopback_port,
                        path=flow.agy_loopback_path,
                        code=extracted_code,
                        state=flow.oauth_state or (effective_state or ""),
                    )

            try:
                await asyncio.wait_for(flow.done_event.wait(), timeout=self.config.login_exchange_timeout)
            except asyncio.TimeoutError:
                await self._finalize_cancel(
                    flow,
                    status="failed",
                    reason=f"Timed out after {self.config.login_exchange_timeout:.0f}s waiting for agy to complete token exchange",
                )
                raise ValueError(flow.error)

            if flow.status != "completed":
                raise ValueError(flow.error or "OAuth login failed during token exchange")

            out = flow.to_public_dict()
            out["success"] = True
            out["message"] = "账号登录成功，凭据已隔离保存"
            return out

    async def _relay_to_local_agy_listener(self, *, port: int, path: str, code: str, state: str) -> None:
        # Guard port bounds AND never self-call the gateway's own listening port (P1-6).
        if not (1 <= port <= 65535) or port == self.config.port:
            return
        safe_path = path if path.startswith("/") else f"/{path}"
        params: Dict[str, str] = {"code": code}
        if state:
            params["state"] = state
        local_url = f"http://127.0.0.1:{port}{safe_path}?{urlencode(params)}"
        try:
            async with httpx.AsyncClient(timeout=5.0, trust_env=False, follow_redirects=False) as client:
                await client.get(local_url)
        except Exception as exc:
            log.debug("Loopback relay to 127.0.0.1:%d finished with %s", port, redact_sensitive_text(str(exc)))

    async def wait_for_completion(
        self,
        *,
        flow_id: Optional[str] = None,
        state: Optional[str] = None,
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        flow = await self._resolve_flow(flow_id=flow_id, state=state, allow_single_active_fallback=True)
        wait_s = max(0.2, min(60.0, float(timeout)))
        if not flow.done_event.is_set():
            try:
                await asyncio.wait_for(flow.done_event.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass
        out = flow.to_public_dict()
        out["success"] = flow.status == "completed"
        return out

    async def get_flow_status(self, flow_id: str) -> Dict[str, Any]:
        flow = await self._resolve_flow(flow_id=flow_id, allow_single_active_fallback=False)
        return flow.to_public_dict()

    async def list_flows(self) -> List[Dict[str, Any]]:
        async with self._lock:
            return [fl.to_public_dict() for fl in self._flows.values()]

    async def cancel_flow(self, flow_id: str) -> Dict[str, Any]:
        async with self._lock:
            flow = self._flows.get(flow_id.strip())
            if flow is None:
                raise KeyError(flow_id)
        if flow.status not in _TERMINAL_STATUSES:
            await self._finalize_cancel(flow, status="cancelled", reason="Cancelled by operator")
        return flow.to_public_dict()

    async def cancel_flows_for_account(self, account_id: str) -> None:
        async with self._lock:
            targets = [fl for fl in self._flows.values() if fl.account_id == account_id and fl.status not in _TERMINAL_STATUSES]
        for fl in targets:
            await self._finalize_cancel(fl, status="cancelled", reason="Account removed or disabled")

    async def close_all(self) -> None:
        async with self._lock:
            flows = list(self._flows.values())
            self._flows.clear()
        for fl in flows:
            if fl.status not in _TERMINAL_STATUSES:
                await self._finalize_cancel(fl, status="cancelled", reason="Gateway shutting down")
