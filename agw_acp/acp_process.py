"""Async JSON-RPC 2.0 over stdio transport and dual process pool for `agy acp`."""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import pathlib
import shutil
import time
from typing import Any, Deque, Dict, Generic, List, Optional, Sequence, TypeVar

import anyio

from .config import GatewayConfig
from .log_buffer import redact_sensitive_text

log = logging.getLogger("agw_acp.process")

_STREAM_BUFFER_LIMIT = 16 * 1024 * 1024  # 16 MB per NDJSON line
T = TypeVar("T")


class NotifyDeque(Generic[T]):
    """Strict-FIFO async deque backed by `collections.deque` + `asyncio.Event`.

    Unlike `asyncio.Queue.get()` wrapped in waiter tasks, awaiting `wait_nonempty()` never
    pops an item until the consumer is ready, eliminating both FIFO requeue scrambling and
    orphan waiter task leaks on cancellation.
    """

    def __init__(self) -> None:
        self._items: Deque[T] = collections.deque()
        self._event = asyncio.Event()

    def push(self, item: T) -> None:
        self._items.append(item)
        self._event.set()

    def empty(self) -> bool:
        return not self._items

    def pop_all(self) -> List[T]:
        if not self._items:
            return []
        items = list(self._items)
        self._items.clear()
        self._event.clear()
        return items

    def clear(self) -> List[T]:
        return self.pop_all()

    async def wait_nonempty(self) -> None:
        while not self._items:
            await self._event.wait()


class AcpProcessError(RuntimeError):
    """Raised when an ACP JSON-RPC request or subprocess fails."""

    def __init__(self, message: str, *, code: Optional[int] = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


_STRIPPED_EXACT_ENV_KEYS = frozenset({"ACP_API_KEY", "ACP_PANEL_PASSWORD"})
_STRIPPED_ENV_PREFIXES = ("GEMINI_", "GOOGLE_", "GCLOUD_", "VERTEX_", "CLIPROXYAPI_")


def _supports_standard_system_prompt(init_result: Any) -> bool:
    """Return True when the ACP server advertises top-level standard `systemPrompt` append capability."""
    if not isinstance(init_result, dict):
        return False
    caps = init_result.get("agentCapabilities")
    if not isinstance(caps, dict):
        caps = init_result.get("capabilities")
    if not isinstance(caps, dict):
        return False
    sp = caps["systemPrompt"] if "systemPrompt" in caps else caps.get("system_prompt")
    if sp is True:
        return True
    if isinstance(sp, dict):
        if sp.get("enabled") is False or sp.get("append") is False:
            return False
        modes = sp.get("modes")
        if isinstance(modes, list) and "append" not in {str(m).strip().lower() for m in modes}:
            return False
        return True
    return False


_MAX_RPC_ERROR_JSON_BYTES = 65536
_MAX_RPC_ERROR_SPLIT_CHARS = 2048
_HTTP_STATUS_CODES_TO_SURFACE = frozenset({401, 403, 429, 503, 504})


def _extract_rpc_error_detail(data: Any, *, _depth: int = 0) -> str:
    """Extract concise non-redundant status/reason/message detail from JSON-RPC `error.data`."""
    if data is None or _depth > 4:
        return ""
    if isinstance(data, str):
        cleaned = data.strip()
        if not cleaned:
            return ""
        if cleaned[0] in "{[" and len(cleaned) <= _MAX_RPC_ERROR_JSON_BYTES:
            try:
                parsed = json.loads(cleaned)
            except Exception:
                parsed = None
            if parsed is not None:
                nested = _extract_rpc_error_detail(parsed, _depth=_depth + 1)
                if nested:
                    return nested
        return " ".join(cleaned[:_MAX_RPC_ERROR_SPLIT_CHARS].split())[:320]
    if isinstance(data, dict):
        parts: List[str] = []
        seen_low: List[str] = []

        def _add(val: str) -> None:
            norm = " ".join(val[:_MAX_RPC_ERROR_SPLIT_CHARS].split()).strip()
            if not norm:
                return
            low = norm.lower()
            if any(low in existing or existing in low for existing in seen_low):
                if any(existing in low and len(norm) > len(existing) for existing in seen_low):
                    for idx, existing in enumerate(seen_low):
                        if existing in low:
                            parts[idx] = norm
                            seen_low[idx] = low
                            return
                return
            parts.append(norm)
            seen_low.append(low)

        raw_code = data.get("code")
        if isinstance(raw_code, int) and not isinstance(raw_code, bool) and raw_code in _HTTP_STATUS_CODES_TO_SURFACE:
            _add(f"HTTP {raw_code}")

        nested_err = data.get("error")
        if isinstance(nested_err, (dict, str)):
            _add(_extract_rpc_error_detail(nested_err, _depth=_depth + 1))

        for key in ("status", "reason", "message", "detail"):
            val = data.get(key)
            if isinstance(val, str):
                if val.lstrip().startswith(("{", "[")) and len(val) <= _MAX_RPC_ERROR_JSON_BYTES:
                    _add(_extract_rpc_error_detail(val, _depth=_depth + 1))
                else:
                    _add(val)
            elif isinstance(val, (dict, list)):
                _add(_extract_rpc_error_detail(val, _depth=_depth + 1))

        details = data.get("details")
        if isinstance(details, list):
            for item in details[:3]:
                _add(_extract_rpc_error_detail(item, _depth=_depth + 1))
        elif isinstance(details, (dict, str)):
            _add(_extract_rpc_error_detail(details, _depth=_depth + 1))

        if parts:
            return ": ".join(parts)[:320]
        if len(data) <= 32:
            try:
                return " ".join(json.dumps(data, ensure_ascii=False)[:_MAX_RPC_ERROR_SPLIT_CHARS].split())[:240]
            except Exception:
                return ""
        return ""
    if isinstance(data, list):
        items = [_extract_rpc_error_detail(item, _depth=_depth + 1) for item in data[:3]]
        joined = "; ".join(it for it in items if it)
        return joined[:320]
    return ""


def _format_acp_rpc_error_message(err: Dict[str, Any]) -> str:
    """Format JSON-RPC error message including concise structured `error.data` details (redacted, <= 480 chars)."""
    raw_msg = err.get("message")
    base_raw = str(raw_msg or "ACP RPC error")[:_MAX_RPC_ERROR_SPLIT_CHARS]
    base_msg = " ".join(base_raw.split()).strip() or "ACP RPC error"
    detail = _extract_rpc_error_detail(err.get("data"))
    if detail and detail.lower() not in base_msg.lower():
        combined = f"{base_msg[:180]}: {detail[:280]}"
    else:
        combined = base_msg[:480]
    return redact_sensitive_text(combined)[:480]


def _build_subprocess_env(config: GatewayConfig) -> Dict[str, str]:
    # Never leak gateway secrets or conflicting Google/Gemini/Vertex/CLIProxy env vars into child agy processes.
    env = {
        k: v
        for k, v in os.environ.items()
        if (ku := k.upper()) not in _STRIPPED_EXACT_ENV_KEYS
        and not ku.startswith(_STRIPPED_ENV_PREFIXES)
    }
    env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "1"

    if config.force_file_token_storage:
        env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] = "1"

    if config.isolated_home:
        home_dir = config.resolved_home_dir
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(home_dir / ".config")
        env["XDG_DATA_HOME"] = str(home_dir / ".local" / "share")
        env["XDG_STATE_HOME"] = str(home_dir / ".local" / "state")
        env["XDG_CACHE_HOME"] = str(home_dir / ".cache")
        if os.name == "nt":
            env["USERPROFILE"] = str(home_dir)
            env["APPDATA"] = str(home_dir / ".config")
            env["LOCALAPPDATA"] = str(home_dir / ".local" / "share")

    if config.disable_dbus:
        env.pop("DBUS_SESSION_BUS_ADDRESS", None)

    if config.proxy_url:
        env["HTTP_PROXY"] = config.proxy_url
        env["HTTPS_PROXY"] = config.proxy_url
        env["http_proxy"] = config.proxy_url
        env["https_proxy"] = config.proxy_url
        env.pop("ALL_PROXY", None)
        env.pop("all_proxy", None)
    else:
        # Align direct egress with `quota_client.py` (`trust_env=False`) when no proxy_url is configured.
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)

    # Unconditionally ensure loopback bypasses ANY inherited or configured proxy so
    # agy acp always reaches our local 127.0.0.1 VirtualMCPServer directly (and never leaks route_token).
    existing: List[str] = []
    for key in ("NO_PROXY", "no_proxy"):
        for part in (env.get(key) or "").split(","):
            h = part.strip()
            if h and h not in existing:
                existing.append(h)
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing:
            existing.append(host)
    no_proxy_val = ",".join(existing)
    env["NO_PROXY"] = no_proxy_val
    env["no_proxy"] = no_proxy_val
    return env


def resolve_command_argv(raw_argv: Sequence[str]) -> List[str]:
    """Resolve bare executables via PATH and wrap Windows `.cmd`/`.bat` shims for `create_subprocess_exec`."""
    argv = list(raw_argv)
    if argv and not os.path.isabs(argv[0]):
        resolved = shutil.which(argv[0])
        if resolved:
            argv[0] = resolved
    if os.name == "nt" and argv and pathlib.PureWindowsPath(argv[0]).suffix.lower() in (".cmd", ".bat"):
        comspec = os.environ.get("COMSPEC") or shutil.which("cmd.exe") or "cmd.exe"
        # Use `/d /c call` instead of `/d /s /c` so cmd.exe preserves quotes when multiple paths contain spaces.
        return [comspec, "/d", "/c", "call", *argv]
    return argv


def _build_acp_argv(
    config: GatewayConfig,
    *,
    gemini_dir: pathlib.Path,
    log_file: pathlib.Path,
    process_per_session: bool,
) -> List[str]:
    argv = resolve_command_argv(list(config.agy_command) + list(config.agy_acp_subcommand))
    argv += ["--agent", config.agent_name]
    argv += ["--gemini-dir", str(gemini_dir)]
    if config.app_data_dir is not None:
        argv += ["--app-data-dir", str(config.app_data_dir)]
    if not config.include_default_customizations:
        argv.append("--include-default-customizations=false")
    if config.disable_telemetry:
        argv.append("--disable-telemetry")
    argv += ["--log-file", str(log_file)]
    if process_per_session:
        argv.append("--process-per-session")
        # Safe because minimal-gateway sets `tools: []` (all built-in tools stripped); only virtual MCP tools exist.
        argv.append("--dangerously-skip-permissions")
    return argv


class AcpProcess:
    """Single running `agy acp` subprocess multiplexing concurrent JSON-RPC sessions."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        workspace_dir: pathlib.Path,
        gemini_dir: pathlib.Path,
        log_file: pathlib.Path,
        process_per_session: bool = False,
    ):
        self.config = config
        self.workspace_dir = workspace_dir
        self.gemini_dir = gemini_dir
        self.log_file = log_file
        self.process_per_session = process_per_session

        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stdout_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._close_task: Optional[asyncio.Task[None]] = None
        self._close_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._write_lock = asyncio.Lock()
        self._write_holder_deadline: float = 0.0
        self._next_id = 0
        self._pending: Dict[int, asyncio.Future[Dict[str, Any]]] = {}
        self._abandoned_new_sessions: "collections.OrderedDict[int, Optional[str]]" = collections.OrderedDict()
        self._session_deques: Dict[str, NotifyDeque[Dict[str, Any]]] = {}
        self._stderr_tail: Deque[str] = collections.deque(maxlen=64)
        self._closed = False
        self._eof_seen = False
        self.init_result: Dict[str, Any] = {}
        self.last_activity_at: float = time.monotonic()

    @property
    def is_busy(self) -> bool:
        return bool(self._pending or self._session_deques)

    @property
    def alive(self) -> bool:
        return (
            not self._closed
            and not self._eof_seen
            and self._proc is not None
            and self._proc.returncode is None
        )

    @property
    def stderr_tail(self) -> List[str]:
        return list(self._stderr_tail)

    async def start(self) -> Dict[str, Any]:
        argv = _build_acp_argv(
            self.config,
            gemini_dir=self.gemini_dir,
            log_file=self.log_file,
            process_per_session=self.process_per_session,
        )
        env = _build_subprocess_env(self.config)
        log.info(
            "Spawning ACP subprocess (process_per_session=%s): %s",
            self.process_per_session,
            argv[0],
        )
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(self.workspace_dir),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_BUFFER_LIMIT,
        )
        self._closed = False
        self._eof_seen = False
        self._stdout_task = asyncio.create_task(self._stdout_loop(), name="acp-stdout")
        self._stderr_task = asyncio.create_task(self._stderr_loop(), name="acp-stderr")

        try:
            self.init_result = await self.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientInfo": {
                        "name": self.config.client_name,
                        "version": self.config.client_version,
                    },
                    "clientCapabilities": {},
                },
                timeout=self.config.init_timeout,
            )
            return self.init_result
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self.close()
            raise

    @property
    def is_write_locked(self) -> bool:
        return self._write_lock.locked()

    def _schedule_close_wedged(self) -> None:
        """Schedule asynchronous teardown of a wedged/broken subprocess without deadlocking caller."""
        if self._close_task is None or self._close_task.done():
            self._close_task = asyncio.create_task(self.close(), name="acp-close-wedged")

    async def _send_json(self, obj: Dict[str, Any], *, write_timeout: float = 15.0) -> None:
        if not self.alive or self._proc is None or self._proc.stdin is None:
            raise AcpProcessError("ACP subprocess is not running")
        try:
            method = obj.get("method")
            if method in ("session/new", "session/prompt"):
                line = await asyncio.to_thread(
                    lambda: (json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                )
            else:
                line = (json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise AcpProcessError(f"Non-JSON-compliant ACP payload: {exc}", code=400) from exc

        wt = max(0.5, float(write_timeout))
        # Large 400K-token payloads (>256 KB) need extra drain headroom on shared daemon stdin
        # so slow pipe backpressure does not prematurely tear down sibling sessions.
        if len(line) > 256 * 1024:
            wt = max(wt, 60.0)
        try:
            await asyncio.wait_for(self._write_lock.acquire(), timeout=wt)
        except asyncio.TimeoutError as exc:
            # Only tear down the shared daemon if no holder is still actively draining within its own deadline;
            # short-timeout control frames (cancel_session 2s / close_session 5s) must not kill a healthy 60s large write.
            holder_dl = self._write_holder_deadline
            if holder_dl <= 0.0 or time.monotonic() >= holder_dl:
                self._eof_seen = True
                self._schedule_close_wedged()
            raise AcpProcessError(
                f"ACP subprocess stdin stalled (write lock timed out after {wt:.1f}s)",
                code=504,
            ) from exc

        self._write_holder_deadline = time.monotonic() + wt
        try:
            if not self.alive or self._proc is None or self._proc.stdin is None:
                raise AcpProcessError("ACP subprocess closed while writing")
            try:
                self._proc.stdin.write(line)
                await asyncio.wait_for(self._proc.stdin.drain(), timeout=wt)
                self.last_activity_at = time.monotonic()
            except asyncio.TimeoutError as exc:
                self._eof_seen = True
                self._schedule_close_wedged()
                raise AcpProcessError(
                    f"ACP subprocess stdin backpressure timed out after {wt:.1f}s",
                    code=504,
                ) from exc
            except (BrokenPipeError, ConnectionResetError, OSError, RuntimeError) as exc:
                self._eof_seen = True
                self._schedule_close_wedged()
                raise AcpProcessError(f"ACP subprocess pipe broken: {exc}") from exc
        finally:
            self._write_holder_deadline = 0.0
            self._write_lock.release()

    def _spawn_reply(self, obj: Dict[str, Any]) -> None:
        """Send a server->client JSON-RPC reply on a short background task so _stdout_loop never blocks."""
        async def _send() -> None:
            try:
                await self._send_json(obj)
            except Exception as exc:
                log.debug("Ignoring failed background reply to ACP subprocess: %s", exc)

        task = asyncio.create_task(_send(), name="acp-reply")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _spawn_close_orphan_session(self, session_id: str) -> None:
        """Close an ACP session whose `session/new` response arrived after the caller timed out or cancelled."""
        if not session_id or not self.alive:
            return

        async def _close() -> None:
            try:
                log.warning("Closing late orphaned ACP session %s from abandoned session/new", session_id[:8])
                await self.close_session(session_id)
            except Exception as exc:
                log.debug("Ignoring orphan session/close error for %s: %s", session_id, exc)

        task = asyncio.create_task(_close(), name=f"acp-close-orphan-{session_id[:8]}")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def request(
        self,
        method: str,
        params: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        sent = False
        try:
            write_timeout = min(float(timeout), 30.0) if timeout is not None else 30.0
            await self._send_json(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
                write_timeout=write_timeout,
            )
            sent = True
            if timeout is not None:
                try:
                    return await asyncio.wait_for(fut, timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise AcpProcessError(f"ACP request '{method}' timed out after {timeout}s", code=504) from exc
            return await fut
        except BaseException:
            if method in ("session/new", "session/resume") and (sent or self.alive):
                fallback_sid = str(params.get("sessionId") or "") if method == "session/resume" else ""
                if fut.done() and not fut.cancelled():
                    try:
                        late_res = fut.result()
                    except Exception:
                        late_res = None
                    if isinstance(late_res, dict):
                        late_sid = str(late_res.get("sessionId") or "") or fallback_sid
                        if late_sid:
                            self._spawn_close_orphan_session(late_sid)
                else:
                    self._abandoned_new_sessions[req_id] = fallback_sid or None
                    while len(self._abandoned_new_sessions) > 1024:
                        self._abandoned_new_sessions.popitem(last=False)
            raise
        finally:
            self._pending.pop(req_id, None)

    async def notify(self, method: str, params: Dict[str, Any], *, write_timeout: float = 15.0) -> None:
        await self._send_json(
            {"jsonrpc": "2.0", "method": method, "params": params},
            write_timeout=write_timeout,
        )

    def attach_session_deque(self, session_id: str) -> NotifyDeque[Dict[str, Any]]:
        dq: NotifyDeque[Dict[str, Any]] = NotifyDeque()
        self._session_deques[session_id] = dq
        return dq

    def detach_session_deque(self, session_id: str) -> None:
        self._session_deques.pop(session_id, None)

    async def new_session(
        self,
        *,
        mcp_servers: Sequence[Dict[str, Any]] = (),
        system_prompt_append: str = "",
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "cwd": str(self.workspace_dir),
            "mcpServers": list(mcp_servers),
        }
        if system_prompt_append and self.config.system_prompt_mode == "meta_append":
            if _supports_standard_system_prompt(self.init_result):
                params["systemPrompt"] = {
                    "mode": "append",
                    "content": [{"type": "text", "text": system_prompt_append}],
                }
            else:
                params["_meta"] = {
                    "antigravity": {"systemPrompt": {"append": system_prompt_append}}
                }
        return await self.request("session/new", params, timeout=self.config.init_timeout)

    async def resume_session(
        self,
        session_id: str,
        *,
        mcp_servers: Sequence[Dict[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Resume a persisted ACP session from disk across process restarts via `session/resume`."""
        return await self.request(
            "session/resume",
            {
                "sessionId": session_id,
                "cwd": str(self.workspace_dir),
                "mcpServers": list(mcp_servers),
            },
            timeout=self.config.init_timeout,
        )

    async def set_config_option(
        self, session_id: str, config_id: str, value: str
    ) -> Dict[str, Any]:
        return await self.request(
            "session/set_config_option",
            {"sessionId": session_id, "configId": config_id, "value": value},
            timeout=self.config.init_timeout,
        )

    async def prompt(
        self, session_id: str, prompt_blocks: List[Dict[str, Any]], *, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        return await self.request(
            "session/prompt",
            {"sessionId": session_id, "prompt": prompt_blocks},
            timeout=timeout,
        )

    async def cancel_session(self, session_id: str) -> None:
        if not self.alive:
            return
        try:
            await self.notify("session/cancel", {"sessionId": session_id}, write_timeout=2.0)
        except Exception as exc:
            log.debug("Failed to send session/cancel for %s: %s", session_id, exc)

    async def close_session(self, session_id: str) -> None:
        self.detach_session_deque(session_id)
        if not self.alive:
            return
        try:
            await self.request("session/close", {"sessionId": session_id}, timeout=5.0)
        except Exception as exc:
            log.debug("Ignoring session/close error for %s: %s", session_id, exc)

    async def _stdout_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_bytes = await self._proc.stdout.readline()
                if not raw_bytes:
                    break
                raw = raw_bytes.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log.warning("Non-JSON line from ACP stdout: %s", raw[:200])
                    continue

                if not isinstance(msg, dict):
                    continue
                self.last_activity_at = time.monotonic()

                # 1) Response to an outbound request
                if "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg.get("id")
                    valid_req_id = isinstance(req_id, int) and not isinstance(req_id, bool)
                    fut = self._pending.get(req_id) if valid_req_id else None
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            if isinstance(err, dict):
                                fut.set_exception(
                                    AcpProcessError(
                                        _format_acp_rpc_error_message(err),
                                        code=err.get("code"),
                                        data=err.get("data"),
                                    )
                                )
                            else:
                                fut.set_exception(AcpProcessError(str(err)))
                        else:
                            result = msg.get("result")
                            fut.set_result(result if isinstance(result, dict) else {"value": result})
                    elif valid_req_id and req_id in self._abandoned_new_sessions:
                        fallback_sid = self._abandoned_new_sessions.pop(req_id, None)
                        if "error" not in msg or msg["error"] is None:
                            result = msg.get("result")
                            orphan_sid = (
                                str(result.get("sessionId") or "") if isinstance(result, dict) else ""
                            ) or (fallback_sid or "")
                            if orphan_sid:
                                self._spawn_close_orphan_session(orphan_sid)
                    continue

                # 2) Server -> Client RPC request (e.g. session/request_permission)
                method = msg.get("method")
                if "id" in msg and method:
                    if method == "session/request_permission":
                        self._spawn_reply(
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"outcome": {"outcome": "cancelled"}},
                            }
                        )
                    else:
                        self._spawn_reply(
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
                            }
                        )
                    continue

                # 3) Notification (session/update)
                if method == "session/update":
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    sid = str(params.get("sessionId") or "")
                    dq = self._session_deques.get(sid)
                    if dq is not None:
                        dq.push(params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("ACP stdout reader failed: %s", exc)
            # Terminate broken subprocess (e.g. >16MB NDJSON framing overflow) and reap pipes in background.
            if self._proc is not None:
                try:
                    if self._proc.stdin is not None and not self._proc.stdin.is_closing():
                        self._proc.stdin.close()
                except Exception:
                    pass
                if self._proc.returncode is None:
                    try:
                        self._proc.terminate()
                    except Exception:
                        pass
            if not self._closed and self._close_task is None:
                # Keep fatal teardown outside _bg_tasks so close() never cancels itself (P0-1).
                self._close_task = asyncio.create_task(self.close(), name="acp-fatal-close")
        finally:
            self._fail_all_pending()
            if not self._closed:
                self._schedule_close_wedged()

    async def _stderr_loop(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        buf = ""
        try:
            while True:
                chunk = await self._proc.stderr.read(65536)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    cleaned = line.rstrip("\r")
                    if cleaned:
                        self._stderr_tail.append(cleaned[:1000])
                if len(buf) > 4096:
                    self._stderr_tail.append(buf[:1000])
                    buf = ""
            if buf.strip():
                self._stderr_tail.append(buf.strip()[:1000])
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    def _fail_all_pending(self) -> None:
        self._eof_seen = True
        tail = " | ".join(list(self._stderr_tail)[-3:])
        msg = "ACP subprocess terminated unexpectedly" + (f" ({tail})" if tail else "")
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(AcpProcessError(msg))
        self._pending.clear()
        self._abandoned_new_sessions.clear()
        for dq in list(self._session_deques.values()):
            dq.push({"_acp_eof": True, "error": msg})

    async def close(self) -> None:
        with anyio.CancelScope(shield=True):
            async with self._close_lock:
                if self._closed:
                    return
                self._closed = True
                cur = asyncio.current_task()
                proc = self._proc
                try:
                    for task in list(self._bg_tasks):
                        if task is not cur and not task.done():
                            task.cancel()
                    if proc is not None:
                        try:
                            if proc.stdin is not None and not proc.stdin.is_closing():
                                proc.stdin.close()
                        except Exception:
                            pass
                        if proc.returncode is None:
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=1.5)
                            except asyncio.TimeoutError:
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
                    for task in (self._stdout_task, self._stderr_task):
                        if task is not None and task is not cur and not task.done():
                            task.cancel()
                            try:
                                await task
                            except (asyncio.CancelledError, Exception):
                                pass
                finally:
                    if proc is not None:
                        if proc.returncode is None:
                            try:
                                proc.kill()
                            except (ProcessLookupError, OSError):
                                pass
                        transport = getattr(proc, "_transport", None)
                        if transport is not None:
                            try:
                                transport.close()
                            except Exception:
                                pass
                    self._stdout_task = None
                    self._stderr_task = None
                    self._proc = None
                    self._fail_all_pending()


class AcpProcessPool:
    """Manages two dedicated ACP daemons: shared fast chat daemon + process-per-session tool daemon."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        workspace_dir: pathlib.Path,
        gemini_dir: pathlib.Path,
        logs_dir: pathlib.Path,
    ):
        self.config = config
        self.workspace_dir = workspace_dir
        self.gemini_dir = gemini_dir
        self.logs_dir = logs_dir

        self._chat_lock = asyncio.Lock()
        self._tool_lock = asyncio.Lock()
        self._chat_proc: Optional[AcpProcess] = None
        self._tool_proc: Optional[AcpProcess] = None
        self._retired: bool = False
        now_m = time.monotonic()
        self.last_used_at: float = now_m
        self.chat_last_used_at: float = now_m
        self.tool_last_used_at: float = now_m

    def has_live_daemons(self) -> bool:
        return bool((self._chat_proc and self._chat_proc.alive) or (self._tool_proc and self._tool_proc.alive))

    async def get_chat_process(self) -> AcpProcess:
        async with self._chat_lock:
            if self._retired:
                raise AcpProcessError("Account pool retired", code=503)
            now_m = time.monotonic()
            self.last_used_at = now_m
            self.chat_last_used_at = now_m
            if self._chat_proc is not None and self._chat_proc.alive:
                self._chat_proc.last_activity_at = now_m
                return self._chat_proc
            if self._chat_proc is not None:
                await self._chat_proc.close()
            proc = AcpProcess(
                self.config,
                workspace_dir=self.workspace_dir,
                gemini_dir=self.gemini_dir,
                log_file=self.logs_dir / "acp_chat.log",
                process_per_session=False,
            )
            await proc.start()
            self._chat_proc = proc
            now_m = time.monotonic()
            self.last_used_at = now_m
            self.chat_last_used_at = now_m
            return proc

    async def get_tool_process(self) -> AcpProcess:
        async with self._tool_lock:
            if self._retired:
                raise AcpProcessError("Account pool retired", code=503)
            now_m = time.monotonic()
            self.last_used_at = now_m
            self.tool_last_used_at = now_m
            if self._tool_proc is not None and self._tool_proc.alive:
                self._tool_proc.last_activity_at = now_m
                return self._tool_proc
            if self._tool_proc is not None:
                await self._tool_proc.close()
            proc = AcpProcess(
                self.config,
                workspace_dir=self.workspace_dir,
                gemini_dir=self.gemini_dir,
                log_file=self.logs_dir / "acp_tools.log",
                process_per_session=True,
            )
            await proc.start()
            self._tool_proc = proc
            now_m = time.monotonic()
            self.last_used_at = now_m
            self.tool_last_used_at = now_m
            return proc

    async def close_idle_daemons(
        self,
        idle_ttl: float,
        *,
        is_account_active_fn: Optional[Any] = None,
    ) -> bool:
        """Hibernate idle chat/tool daemons independently without touching any in-flight RPC or active session."""
        if idle_ttl <= 0:
            return False
        hibernated = False
        async with self._chat_lock:
            if (
                self._chat_proc is not None
                and not self._chat_proc.is_busy
                and (is_account_active_fn is None or not is_account_active_fn())
            ):
                last_act = max(self.chat_last_used_at, self._chat_proc.last_activity_at)
                if (time.monotonic() - last_act) > idle_ttl:
                    await self._chat_proc.close()
                    self._chat_proc = None
                    hibernated = True
        async with self._tool_lock:
            if (
                self._tool_proc is not None
                and not self._tool_proc.is_busy
                and (is_account_active_fn is None or not is_account_active_fn())
            ):
                last_act = max(self.tool_last_used_at, self._tool_proc.last_activity_at)
                if (time.monotonic() - last_act) > idle_ttl:
                    await self._tool_proc.close()
                    self._tool_proc = None
                    hibernated = True
        return hibernated

    def status_snapshot(self) -> Dict[str, Any]:
        return {
            "chat_daemon_alive": bool(self._chat_proc and self._chat_proc.alive),
            "tool_daemon_alive": bool(self._tool_proc and self._tool_proc.alive),
            "chat_agent_info": (self._chat_proc.init_result.get("agentInfo") if self._chat_proc else None),
        }

    def live_log_paths(self) -> set[pathlib.Path]:
        """Return resolved log paths held open by currently alive chat/tool daemons."""
        paths: set[pathlib.Path] = set()
        if self._chat_proc is not None and self._chat_proc.alive:
            try:
                paths.add(self._chat_proc.log_file.resolve())
            except OSError:
                pass
        if self._tool_proc is not None and self._tool_proc.alive:
            try:
                paths.add(self._tool_proc.log_file.resolve())
            except OSError:
                pass
        return paths

    async def close_all(self, *, retire: bool = False) -> None:
        if retire:
            self._retired = True
        async with self._chat_lock:
            if retire:
                self._retired = True
            if self._chat_proc is not None:
                await self._chat_proc.close()
                self._chat_proc = None
        async with self._tool_lock:
            if retire:
                self._retired = True
            if self._tool_proc is not None:
                await self._tool_proc.close()
                self._tool_proc = None
