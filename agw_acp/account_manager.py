"""Multi-account isolated directory registry and AcpProcessPool scheduler."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import pathlib
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from urllib.parse import urlparse

import anyio

from .acp_process import AcpProcessError, AcpProcessPool
from .config import GatewayConfig
from .log_buffer import redact_sensitive_text
from .quota_client import (
    compute_batch_jitter_seconds,
    fetch_account_quota,
    parse_rfc3339_utc,
    sanitize_quota_snapshot,
)
from .stats import StatsCollector
from .translators import UsageStats, parse_model_spec
from .workspace import prepare_clean_environment

log = logging.getLogger("agw_acp.accounts")

DEFAULT_ACCOUNT_ID = "default"
_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
_RESERVED_ACCOUNT_IDS = frozenset({"batch", "login", "quota"})
_ALLOWED_PROXY_SCHEMES = frozenset({"http", "https", "socks4", "socks5", "socks5h"})
_VALID_STATUSES = frozenset({"ready", "pending_login", "unauthenticated", "error"})


def validate_account_id(raw: str) -> str:
    """Validate an account identifier against strict slug rules to prevent path traversal and route collision."""
    cleaned = (raw or "").strip()
    if not _ACCOUNT_ID_RE.match(cleaned) or ".." in cleaned or cleaned.lower() in _RESERVED_ACCOUNT_IDS:
        raise ValueError(
            "Invalid account_id: must be 1-48 chars matching [A-Za-z0-9][A-Za-z0-9_-]* and not reserved (batch/login/quota)"
        )
    return cleaned


def validate_proxy_url(raw: str) -> str:
    """Validate an optional proxy URL (empty allowed, otherwise valid http/https/socks* host and port)."""
    raw_str = raw or ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_str):
        raise ValueError("Invalid proxy_url: must not contain control characters")
    cleaned = raw_str.strip()
    if not cleaned:
        return ""
    if len(cleaned) > 512 or any(ch.isspace() for ch in cleaned):
        raise ValueError("Invalid proxy_url: must not contain whitespace or exceed 512 characters")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("Invalid proxy_url: scheme must be http/https/socks4/socks5/socks5h with a valid host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid proxy_url port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Invalid proxy_url port: must be between 1 and 65535")
    return cleaned


def mask_proxy_url(raw: str) -> str:
    """Mask any userinfo (user:pass@, :pass@, email:pass@, or token@) in a proxy URL before exposing it."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    return re.sub(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s?#]+)@", r"\1***:***@", cleaned)


_MAX_TOKEN_FILE_PEEK_BYTES = 65536


def is_account_disabled_error_text(text: str) -> bool:
    """Detect upstream Google / agy account-disabled / ToS-suspension banners.

    Bounded to short notices (<= 600 chars) so normal multi-paragraph prose discussing
    Terms of Service is never misclassified.
    """
    low = (text or "").strip().lower()
    if not low or len(low) > 600:
        return False
    norm = low.lstrip("⚠\ufe0f! \t\r\n")
    if "this service has been disabled in this account" in norm:
        return True
    if "account has been disabled" in norm and (
        "terms of service" in norm or "violation" in norm or "policy" in norm or low.startswith("⚠")
    ):
        return True
    if "account has been suspended" in norm and (
        "terms of service" in norm or "violation" in norm or low.startswith("⚠")
    ):
        return True
    return False


def _safe_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 0
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        return max(0, int(val)) if math.isfinite(val) else 0
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return max(0, int(f)) if math.isfinite(f) else 0
        except (ValueError, OverflowError):
            return 0
    return 0


def _safe_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) and f >= 0.0 else 0.0
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if math.isfinite(f) and f >= 0.0 else 0.0
        except (ValueError, OverflowError):
            return 0.0
    return 0.0


def extract_tier_from_session_res(res: Any) -> Tuple[str, str]:
    """Extract (tier_name, tier_id) from ACP session/new `_meta.antigravity.tier`."""
    if not isinstance(res, dict):
        return "", ""
    meta = res.get("_meta")
    if not isinstance(meta, dict):
        return "", ""
    ag = meta.get("antigravity")
    if not isinstance(ag, dict):
        return "", ""
    tier = ag.get("tier")
    if not isinstance(tier, dict):
        return "", ""
    raw_name = tier.get("name")
    raw_id = tier.get("id")
    t_name = raw_name.strip()[:80] if isinstance(raw_name, str) else ""
    t_id = raw_id.strip()[:80] if isinstance(raw_id, str) else ""
    return t_name, t_id


def _read_non_secret_token_email(gemini_dir: pathlib.Path) -> str:
    """Read only non-secret `id_token_email` from isolated agy file token storage (bounded & symlink-safe)."""
    tok_path = gemini_dir / "antigravity-cli" / "antigravity-oauth-token"
    try:
        if tok_path.is_symlink() or not tok_path.is_file():
            return ""
        with open(tok_path, "rb") as fh:
            raw = fh.read(_MAX_TOKEN_FILE_PEEK_BYTES + 1)
        if len(raw) > _MAX_TOKEN_FILE_PEEK_BYTES:
            return ""
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, dict):
            raw_email = obj.get("id_token_email")
            if isinstance(raw_email, str):
                email = raw_email.strip()
                if (
                    "@" in email
                    and len(email) <= 160
                    and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in email)
                ):
                    return email
    except Exception:
        pass
    return ""


@dataclass
class AccountRecord:
    """Persistent metadata for one isolated ACP account slot (zero secret token fields stored here)."""

    account_id: str
    label: str = ""
    email: str = ""
    tier_name: str = ""
    tier_id: str = ""
    project_id: str = ""
    proxy_url: str = ""
    enabled: bool = True
    status: str = "unauthenticated"  # ready | pending_login | unauthenticated | error
    is_default_slot: bool = False
    created_at: float = 0.0
    last_login_at: float = 0.0
    last_used_at: float = 0.0
    last_error: str = ""
    total_requests: int = 0
    total_errors: int = 0
    total_input_tokens: int = 0
    total_cached_read_tokens: int = 0
    total_cached_write_tokens: int = 0
    total_output_tokens: int = 0
    total_thought_tokens: int = 0
    quota_snapshot: Optional[Dict[str, Any]] = None

    def to_public_dict(self, *, pool: Optional[AcpProcessPool] = None) -> Dict[str, Any]:
        snap = (
            pool.status_snapshot()
            if pool is not None
            else {
                "chat_daemon_alive": False,
                "tool_daemon_alive": False,
                "chat_agent_info": None,
            }
        )
        total_prompt = self.total_input_tokens + self.total_cached_read_tokens + self.total_cached_write_tokens
        return {
            "account_id": self.account_id,
            "label": self.label or self.account_id,
            "email": self.email,
            "tier_name": self.tier_name,
            "tier_id": self.tier_id,
            "project_id": self.project_id,
            "proxy_url_masked": mask_proxy_url(self.proxy_url),
            "has_custom_proxy": bool(self.proxy_url),
            "enabled": self.enabled,
            "status": self.status if self.enabled else "disabled",
            "raw_status": self.status,
            "is_default_slot": self.is_default_slot,
            "created_at": self.created_at,
            "last_login_at": self.last_login_at,
            "last_used_at": self.last_used_at,
            "last_error": self.last_error,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "usage": {
                "prompt_tokens": total_prompt,
                "input_tokens": self.total_input_tokens,
                "cached_read_tokens": self.total_cached_read_tokens,
                "cached_write_tokens": self.total_cached_write_tokens,
                "output_tokens": self.total_output_tokens,
                "thought_tokens": self.total_thought_tokens,
                "total_tokens": total_prompt + self.total_output_tokens,
            },
            "quota": self.quota_snapshot,
            "daemons": snap,
        }


class AccountManager:
    """Manages isolated per-account directories, persisted metadata, and lazy AcpProcessPool routing."""

    def __init__(
        self,
        config: GatewayConfig,
        default_pool: AcpProcessPool,
        *,
        on_account_teardown: Optional[Callable[[str], Awaitable[None]]] = None,
        stats_collector: Optional[StatsCollector] = None,
    ) -> None:
        self.config = config
        self._default_pool = default_pool
        self._on_account_teardown = on_account_teardown
        self._stats = stats_collector

        self._registry_path = (config.data_dir / "accounts.json").resolve()
        self._accounts_root = config.resolved_accounts_dir
        self._accounts_root.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self._accounts_root, 0o700)
            except OSError:
                pass

        self._lock = asyncio.Lock()
        self._save_lock = asyncio.Lock()
        self._accounts: Dict[str, AccountRecord] = {}
        self._pools: Dict[str, AcpProcessPool] = {}
        self._quota_locks: Dict[str, asyncio.Lock] = {}
        self._cooldown_until: Dict[str, float] = {}
        self._cooldown_set_at: Dict[str, float] = {}
        self._state_epochs: Dict[str, int] = {}
        self._record_revs: Dict[str, int] = {}
        self._active_login_flows: Dict[str, str] = {}
        self._unmanaged_quota: Optional[Dict[str, Any]] = None
        self._rr_cursor = 0
        self._registry_seq: int = 0
        self._registry_dirty: bool = False
        self._last_registry_save: float = 0.0
        self._registry_save_interval: float = 5.0
        self._registry_flush_task: Optional[asyncio.Task[None]] = None
        # Fallback in-memory totals for single-account default mode (when _accounts is empty)
        self._unmanaged_usage = {
            "requests": 0,
            "errors": 0,
            "input_tokens": 0,
            "cached_read_tokens": 0,
            "cached_write_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
        }

        self._load_registry_sync()

    def set_teardown_hook(self, hook: Callable[[str], Awaitable[None]]) -> None:
        self._on_account_teardown = hook

    def _load_registry_sync(self) -> None:
        if not self._registry_path.exists():
            return
        try:
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Failed to read accounts registry %s: %s", self._registry_path, exc)
            return
        items = raw.get("accounts") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = str(item.get("account_id") or "").strip()
            try:
                acct_id = validate_account_id(raw_id)
            except ValueError:
                continue
            status = str(item.get("status") or "unauthenticated").strip()
            if status not in _VALID_STATUSES:
                status = "unauthenticated"
            try:
                proxy_url = validate_proxy_url(str(item.get("proxy_url") or ""))
            except ValueError:
                proxy_url = ""
            rec = AccountRecord(
                account_id=acct_id,
                label=str(item.get("label") or "")[:80],
                email=str(item.get("email") or "")[:160],
                tier_name=str(item.get("tier_name") or "")[:80],
                tier_id=str(item.get("tier_id") or "")[:80],
                project_id=str(item.get("project_id") or "").strip()[:128],
                proxy_url=proxy_url,
                enabled=bool(item.get("enabled", True)),
                status=status,
                is_default_slot=bool(item.get("is_default_slot", acct_id == DEFAULT_ACCOUNT_ID)),
                created_at=_safe_float(item.get("created_at")),
                last_login_at=_safe_float(item.get("last_login_at")),
                last_used_at=_safe_float(item.get("last_used_at")),
                last_error=redact_sensitive_text(str(item.get("last_error") or ""))[:300],
                total_requests=_safe_int(item.get("total_requests")),
                total_errors=_safe_int(item.get("total_errors")),
                total_input_tokens=_safe_int(item.get("total_input_tokens")),
                total_cached_read_tokens=_safe_int(item.get("total_cached_read_tokens")),
                total_cached_write_tokens=_safe_int(item.get("total_cached_write_tokens")),
                total_output_tokens=_safe_int(item.get("total_output_tokens")),
                total_thought_tokens=_safe_int(item.get("total_thought_tokens")),
                quota_snapshot=sanitize_quota_snapshot(item.get("quota_snapshot")),
            )
            if not rec.email:
                backfill = _read_non_secret_token_email(self.build_account_config(rec).resolved_gemini_dir)
                if backfill:
                    rec.email = backfill
            self._accounts[acct_id] = rec

    def _snapshot_registry_json_locked(self) -> Tuple[int, str]:
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "accounts": [asdict(rec) for rec in self._accounts.values()],
        }
        return self._registry_seq, json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"

    def _write_registry_file_sync(self, data: str) -> None:
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".accounts_", suffix=".tmp", dir=str(self.config.data_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(data)
            if os.name != "nt":
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
            os.replace(tmp_name, self._registry_path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _save_registry_sync(self) -> None:
        _, data = self._snapshot_registry_json_locked()
        self._write_registry_file_sync(data)

    def _mark_registry_dirty_locked(self) -> None:
        self._registry_seq += 1
        self._registry_dirty = True

    def _schedule_throttled_registry_flush_locked(self) -> None:
        self._mark_registry_dirty_locked()
        if self._registry_flush_task is not None and not self._registry_flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        elapsed = time.monotonic() - self._last_registry_save
        wait_s = max(0.0, self._registry_save_interval - elapsed)
        self._registry_flush_task = loop.create_task(
            self._debounced_registry_flush(wait_s),
            name="acp-accounts-registry-flush",
        )

    async def _debounced_registry_flush(self, initial_delay: float) -> None:
        try:
            delay = initial_delay
            while True:
                if delay > 0:
                    await asyncio.sleep(delay)
                await self._persist_registry_async(force=False, raise_on_error=False)
                async with self._lock:
                    if not self._registry_dirty:
                        break
                delay = self._registry_save_interval
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("Debounced registry flush failed: %s", exc)
        finally:
            if self._registry_flush_task is asyncio.current_task():
                self._registry_flush_task = None

    async def _persist_registry_async(self, *, force: bool = True, raise_on_error: bool = False) -> None:
        """Persist `accounts.json` off the event loop without holding `self._lock` during disk I/O."""
        async with self._save_lock:
            async with self._lock:
                if not force and not self._registry_dirty:
                    return
                if not force and (time.monotonic() - self._last_registry_save) < self._registry_save_interval:
                    return
                snap_seq, data = self._snapshot_registry_json_locked()

            try:
                await asyncio.to_thread(self._write_registry_file_sync, data)
            except OSError as exc:
                async with self._lock:
                    self._last_registry_save = time.monotonic()
                if raise_on_error:
                    raise
                log.warning("Failed to persist accounts registry %s: %s", self._registry_path, exc)
                return

            async with self._lock:
                self._last_registry_save = time.monotonic()
                if self._registry_seq == snap_seq:
                    self._registry_dirty = False

    async def flush_registry(self) -> None:
        """Force-flush any dirty account registry updates to disk."""
        async with self._lock:
            dirty = self._registry_dirty
        if dirty:
            await self._persist_registry_async(force=True, raise_on_error=False)

    def _account_dir(self, account_id: str) -> pathlib.Path:
        acct_id = validate_account_id(account_id)
        if acct_id == DEFAULT_ACCOUNT_ID:
            return self.config.data_dir.resolve()
        candidate = (self._accounts_root / acct_id).resolve()
        if not candidate.is_relative_to(self._accounts_root):
            raise ValueError(f"Account path escapes accounts directory: {account_id!r}")
        return candidate

    def build_account_config(self, rec: AccountRecord) -> GatewayConfig:
        if rec.is_default_slot or rec.account_id == DEFAULT_ACCOUNT_ID:
            if rec.proxy_url and rec.proxy_url != self.config.proxy_url:
                return replace(self.config, proxy_url=rec.proxy_url)
            return self.config
        acct_dir = self._account_dir(rec.account_id)
        return self.config.for_account(acct_dir, proxy_url=rec.proxy_url or self.config.proxy_url)

    def _active_pool_locked(self, rec: AccountRecord) -> Optional[AcpProcessPool]:
        if rec.account_id in self._pools:
            return self._pools[rec.account_id]
        if (rec.is_default_slot or rec.account_id == DEFAULT_ACCOUNT_ID) and (
            not rec.proxy_url or rec.proxy_url == self.config.proxy_url
        ):
            return self._default_pool
        return None

    def _collect_pools_to_close_locked(
        self, acct_id: str, rec: Optional[AccountRecord]
    ) -> List[AcpProcessPool]:
        """Collect BOTH any custom managed pool in `_pools` AND `_default_pool` for default-slot accounts (P0-2)."""
        pools: List[AcpProcessPool] = []
        popped = self._pools.pop(acct_id, None)
        if popped is not None:
            pools.append(popped)
        if (acct_id == DEFAULT_ACCOUNT_ID or (rec is not None and rec.is_default_slot)) and (
            self._default_pool not in pools
        ):
            pools.append(self._default_pool)
        return pools

    def _get_or_create_pool_locked(self, rec: AccountRecord) -> AcpProcessPool:
        if rec.is_default_slot or rec.account_id == DEFAULT_ACCOUNT_ID:
            if not rec.proxy_url or rec.proxy_url == self.config.proxy_url:
                return self._default_pool
        existing = self._pools.get(rec.account_id)
        if existing is not None:
            return existing
        acct_cfg = self.build_account_config(rec)
        ws_dir = acct_cfg.resolved_workspace_dir
        gemini_dir = acct_cfg.resolved_gemini_dir
        logs_dir = acct_cfg.resolved_logs_dir
        # Fast path: avoid redundant synchronous filesystem prep inside `_lock` when slot dirs are already initialized.
        if not ((ws_dir / ".agents").is_dir() and gemini_dir.is_dir() and logs_dir.is_dir()):
            ws_dir, gemini_dir, logs_dir = prepare_clean_environment(acct_cfg)
        pool = AcpProcessPool(
            acct_cfg,
            workspace_dir=ws_dir,
            gemini_dir=gemini_dir,
            logs_dir=logs_dir,
        )
        self._pools[rec.account_id] = pool
        return pool

    def live_log_paths(self) -> set[pathlib.Path]:
        """Return resolved log file paths currently held open by live agy chat/tool daemons."""
        paths = self._default_pool.live_log_paths()
        for pool in list(self._pools.values()):
            paths.update(pool.live_log_paths())
        return paths

    async def ensure_account_for_login(
        self,
        *,
        account_id: Optional[str] = None,
        label: str = "",
        proxy_url: Optional[str] = None,
        use_default_slot: bool = False,
    ) -> Tuple[AccountRecord, GatewayConfig]:
        """Create or prepare an isolated account slot for an interactive `agy acp --login` flow."""
        clean_label = (label or "").strip()[:80]
        clean_proxy = validate_proxy_url(proxy_url) if proxy_url is not None else None
        pools_to_close: List[AcpProcessPool] = []
        acct_id = ""

        async with self._lock:
            if use_default_slot or (account_id and account_id.strip() == DEFAULT_ACCOUNT_ID):
                acct_id = DEFAULT_ACCOUNT_ID
                is_default = True
            elif account_id and account_id.strip():
                acct_id = validate_account_id(account_id)
                is_default = acct_id == DEFAULT_ACCOUNT_ID
            else:
                acct_id = f"acct-{uuid.uuid4().hex[:8]}"
                while acct_id in self._accounts:
                    acct_id = f"acct-{uuid.uuid4().hex[:8]}"
                is_default = False

            rec = self._accounts.get(acct_id)
            was_new = rec is None
            prev_rec = replace(rec) if rec is not None else None
            now = time.time()
            if rec is None:
                cand_rec = AccountRecord(
                    account_id=acct_id,
                    label=clean_label or (DEFAULT_ACCOUNT_ID if is_default else acct_id),
                    proxy_url=clean_proxy or "",
                    enabled=True,
                    status="pending_login",
                    is_default_slot=is_default,
                    created_at=now,
                )
                proxy_changed_login = False
            else:
                new_label = clean_label if clean_label else rec.label
                proxy_changed_login = clean_proxy is not None and clean_proxy != rec.proxy_url
                new_proxy = clean_proxy if proxy_changed_login else rec.proxy_url
                new_status = "pending_login" if rec.status != "ready" else rec.status
                cand_rec = replace(rec, label=new_label, proxy_url=new_proxy, status=new_status, last_error="")

            acct_cfg = self.build_account_config(cand_rec)
            # Prepare workspace/home BEFORE mutating `_accounts` or popping live pools so `OSError` leaves zero side effects.
            prepare_clean_environment(acct_cfg)
            rec = cand_rec
            self._accounts[acct_id] = rec
            if proxy_changed_login:
                pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)
            my_rev = self._bump_record_rev_locked(acct_id)
            self._mark_registry_dirty_locked()

        try:
            await self._persist_registry_async(force=True, raise_on_error=True)
        except OSError:
            orphan_pools: List[AcpProcessPool] = []
            async with self._lock:
                restored_ids: Set[str] = set()
                if self._record_revs.get(acct_id) == my_rev:
                    if was_new:
                        self._accounts.pop(acct_id, None)
                    elif prev_rec is not None:
                        self._accounts[acct_id] = prev_rec
                        restored_ids.add(acct_id)
                    self._bump_record_rev_locked(acct_id)
                self._restore_pools_or_collect_orphans_locked(
                    [(acct_id, p) for p in pools_to_close],
                    orphan_pools,
                    allowed_ids=restored_ids,
                )
            await self._close_pools_best_effort(orphan_pools)
            raise

        if pools_to_close:
            if self._on_account_teardown is not None:
                await self._on_account_teardown(acct_id)
            for p in pools_to_close:
                await p.close_all(retire=(p is not self._default_pool))
        return rec, acct_cfg

    def set_active_login_flow(self, account_id: str, flow_id: str) -> None:
        """Record the newest active OAuth login flow ID so stale watcher completions are ignored."""
        if account_id and flow_id:
            self._active_login_flows[account_id] = flow_id

    async def mark_login_succeeded(
        self,
        account_id: str,
        *,
        email: str = "",
        expected_flow_id: Optional[str] = None,
    ) -> Optional[AccountRecord]:
        pools_to_close: List[AcpProcessPool] = []
        async with self._lock:
            if expected_flow_id is not None:
                if self._active_login_flows.get(account_id) != expected_flow_id:
                    return None
            self._active_login_flows.pop(account_id, None)
            rec = self._accounts.get(account_id)
            if rec is None:
                return None
            rec.status = "ready"
            rec.enabled = True
            new_email = email.strip()[:160] if email else _read_non_secret_token_email(
                self.build_account_config(rec).resolved_gemini_dir
            )
            if new_email:
                if (not rec.email) or (rec.email != new_email):
                    # New or different account signed into this slot: clear stale tier/project/quota.
                    rec.tier_name = ""
                    rec.tier_id = ""
                    rec.project_id = ""
                    rec.quota_snapshot = None
                rec.email = new_email
            else:
                # Unknown email on re-login: conservatively clear stale tier/project/quota.
                rec.tier_name = ""
                rec.tier_id = ""
                rec.project_id = ""
                rec.quota_snapshot = None
            rec.last_login_at = time.time()
            rec.last_error = ""
            self._cooldown_until.pop(account_id, None)
            self._cooldown_set_at.pop(account_id, None)
            self._bump_state_epoch_locked(account_id)
            self._bump_record_rev_locked(account_id)
            self._mark_registry_dirty_locked()
            pools_to_close = self._collect_pools_to_close_locked(account_id, rec)

        await self._persist_registry_async(force=True, raise_on_error=False)
        if self._on_account_teardown is not None:
            await self._on_account_teardown(account_id)
        for p in pools_to_close:
            await p.close_all(retire=(p is not self._default_pool))
        return rec

    async def mark_login_failed(
        self,
        account_id: str,
        error: str,
        *,
        expected_flow_id: Optional[str] = None,
    ) -> None:
        changed = False
        async with self._lock:
            if expected_flow_id is not None:
                if self._active_login_flows.get(account_id) != expected_flow_id:
                    return
            self._active_login_flows.pop(account_id, None)
            rec = self._accounts.get(account_id)
            if rec is None:
                return
            if rec.status == "pending_login":
                rec.status = "unauthenticated"
            rec.last_error = redact_sensitive_text((error or "Login failed").strip())[:300]
            self._bump_record_rev_locked(account_id)
            self._mark_registry_dirty_locked()
            changed = True
        if changed:
            await self._persist_registry_async(force=True, raise_on_error=False)

    async def clear_pending_login(
        self,
        account_id: str,
        *,
        expected_flow_id: Optional[str] = None,
    ) -> None:
        """Reset a cancelled newly-created slot from pending_login back to unauthenticated."""
        changed = False
        async with self._lock:
            if expected_flow_id is not None:
                if self._active_login_flows.get(account_id) != expected_flow_id:
                    return
            self._active_login_flows.pop(account_id, None)
            rec = self._accounts.get(account_id)
            if rec is None or rec.status != "pending_login":
                return
            rec.status = "unauthenticated"
            self._bump_record_rev_locked(account_id)
            self._mark_registry_dirty_locked()
            changed = True
        if changed:
            await self._persist_registry_async(force=True, raise_on_error=False)

    def _bump_state_epoch_locked(self, account_id: str) -> int:
        nxt = self._state_epochs.get(account_id, 0) + 1
        self._state_epochs[account_id] = nxt
        return nxt

    def _bump_record_rev_locked(self, account_id: str) -> int:
        nxt = self._record_revs.get(account_id, 0) + 1
        self._record_revs[account_id] = nxt
        return nxt

    def get_account_state_epoch(self, account_id: str) -> int:
        return self._state_epochs.get(account_id, 0)

    def get_account_identity(self, account_id: str) -> Optional[Tuple[float, float, str]]:
        rec = self._accounts.get(account_id)
        if rec is None:
            return None
        return (rec.created_at, rec.last_login_at, rec.email)

    def _set_record_enabled_locked(self, acct_id: str, rec: AccountRecord, enabled: bool) -> None:
        new_enabled = bool(enabled)
        if rec.enabled != new_enabled or new_enabled:
            self._bump_state_epoch_locked(acct_id)
        rec.enabled = new_enabled
        if rec.enabled and rec.status == "error" and (rec.last_login_at > 0 or rec.is_default_slot):
            rec.status = "ready"
            rec.last_error = ""
            self._cooldown_until.pop(acct_id, None)
            self._cooldown_set_at.pop(acct_id, None)

    def _restore_pools_or_collect_orphans_locked(
        self,
        detached: Iterable[Tuple[str, AcpProcessPool]],
        orphans: List[AcpProcessPool],
        *,
        allowed_ids: Set[str],
    ) -> None:
        seen = {id(p) for p in orphans}
        for aid, pool in detached:
            if pool is self._default_pool:
                continue
            if aid in allowed_ids and aid in self._accounts and aid not in self._pools:
                self._pools[aid] = pool
            elif id(pool) not in seen:
                seen.add(id(pool))
                orphans.append(pool)

    async def _close_pools_best_effort(self, pools: Iterable[AcpProcessPool]) -> None:
        plist = list(pools)
        if not plist:
            return
        with anyio.CancelScope(shield=True):
            await asyncio.gather(
                *(p.close_all(retire=(p is not self._default_pool)) for p in plist),
                return_exceptions=True,
            )

    def ready_account_count(self, *, exclude_account_ids: Optional[Iterable[str]] = None) -> int:
        excluded = set(exclude_account_ids or ())
        if not self._accounts:
            return 0 if DEFAULT_ACCOUNT_ID in excluded else 1
        return sum(
            1
            for rec in self._accounts.values()
            if rec.enabled and rec.status == "ready" and rec.account_id not in excluded
        )

    async def hibernate_idle_pools(
        self,
        *,
        active_account_ids: Optional[Iterable[str]] = None,
        active_account_ids_fn: Optional[Callable[[], Iterable[str]]] = None,
        idle_ttl: float,
    ) -> int:
        """Concurrently hibernate idle per-account agy daemons while re-checking live session ownership."""
        if idle_ttl <= 0:
            return 0
        def _is_active(aid: str) -> bool:
            if active_account_ids_fn is not None:
                return aid in set(active_account_ids_fn())
            return aid in set(active_account_ids or ())

        candidates: List[Tuple[str, AcpProcessPool]] = []
        async with self._lock:
            for aid, pool in list(self._pools.items()):
                if not _is_active(aid) and pool.has_live_daemons():
                    candidates.append((aid, pool))
            if (
                not _is_active(DEFAULT_ACCOUNT_ID)
                and self._default_pool.has_live_daemons()
                and all(p is not self._default_pool for _, p in candidates)
            ):
                candidates.append((DEFAULT_ACCOUNT_ID, self._default_pool))

        if not candidates:
            return 0

        sem = asyncio.Semaphore(8)

        async def _hib_one(aid: str, pool: AcpProcessPool) -> int:
            async with sem:
                try:
                    if await pool.close_idle_daemons(idle_ttl, is_account_active_fn=lambda: _is_active(aid)):
                        log.info("Hibernated idle ACP daemons for account %s (idle_ttl=%.0fs)", aid, idle_ttl)
                        return 1
                except Exception as exc:
                    log.debug("Ignoring idle daemon hibernation error for %s: %s", aid, exc)
                return 0

        results = await asyncio.gather(*(_hib_one(aid, pool) for aid, pool in candidates))
        return sum(results)

    async def select_pool_for_request(
        self,
        *,
        preferred_account_id: Optional[str] = None,
        sticky_account_id: Optional[str] = None,
        sticky_strict: bool = False,
        active_counts: Optional[Mapping[str, int]] = None,
        busy_counts: Optional[Mapping[str, int]] = None,
        exclude_account_ids: Optional[Iterable[str]] = None,
        allow_excluded_fallback: bool = True,
        sticky_hit_out: Optional[List[bool]] = None,
    ) -> Tuple[str, AcpProcessPool]:
        """Select a healthy, least-loaded account pool with optional multi-turn sticky affinity and cooldown avoidance."""
        excluded = set(exclude_account_ids or ())
        counts = active_counts or {}
        busy = busy_counts if busy_counts is not None else counts
        now_m = time.monotonic()
        if sticky_hit_out is not None:
            sticky_hit_out[:] = [False]
        async with self._lock:
            if preferred_account_id:
                req_id = validate_account_id(preferred_account_id)
                rec = self._accounts.get(req_id)
                if rec is not None:
                    if not rec.enabled or rec.status != "ready":
                        raise AcpProcessError(f"Requested account {req_id!r} is not enabled/ready", code=503)
                    return rec.account_id, self._get_or_create_pool_locked(rec)
                if req_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                    return DEFAULT_ACCOUNT_ID, self._default_pool
                raise AcpProcessError(f"Unknown account {req_id!r}", code=404)

            if sticky_account_id:
                try:
                    sid_norm = validate_account_id(sticky_account_id)
                except ValueError:
                    sid_norm = ""
                if sid_norm and sid_norm not in excluded:
                    s_rec = self._accounts.get(sid_norm)
                    if s_rec is not None and s_rec.enabled and s_rec.status == "ready":
                        if sticky_strict or self._cooldown_until.get(s_rec.account_id, 0.0) <= now_m:
                            if sticky_hit_out is not None:
                                sticky_hit_out[:] = [True]
                            return s_rec.account_id, self._get_or_create_pool_locked(s_rec)
                    elif sid_norm == DEFAULT_ACCOUNT_ID and not self._accounts:
                        if sticky_hit_out is not None:
                            sticky_hit_out[:] = [True]
                        return DEFAULT_ACCOUNT_ID, self._default_pool

            if not self._accounts:
                if not allow_excluded_fallback and DEFAULT_ACCOUNT_ID in excluded:
                    raise AcpProcessError("No remaining eligible ready accounts available", code=503)
                return DEFAULT_ACCOUNT_ID, self._default_pool

            ready_records = [rec for rec in self._accounts.values() if rec.enabled and rec.status == "ready"]
            if ready_records:
                # Filter out explicitly excluded accounts (e.g. failed account during zero-output failover retry).
                candidates = [rec for rec in ready_records if rec.account_id not in excluded]
                if not candidates:
                    if not allow_excluded_fallback:
                        raise AcpProcessError("No remaining eligible ready accounts available", code=503)
                    candidates = ready_records

                # Prefer accounts not currently in transient 429/error cooldown.
                healthy = [rec for rec in candidates if self._cooldown_until.get(rec.account_id, 0.0) <= now_m]
                if healthy:
                    # Rotate by round-robin cursor, preferring fewest busy turns first, then total resident sessions.
                    n = len(healthy)
                    start = self._rr_cursor % n
                    rotated = healthy[start:] + healthy[:start]
                    chosen = min(rotated, key=lambda r: (busy.get(r.account_id, 0), counts.get(r.account_id, 0)))
                    self._rr_cursor += 1
                else:
                    # All candidates in cooldown: distribute by active load first, then soonest expiry (prevents stampede).
                    n = len(candidates)
                    start = self._rr_cursor % n
                    rotated = candidates[start:] + candidates[:start]
                    chosen = min(
                        rotated,
                        key=lambda r: (
                            busy.get(r.account_id, 0),
                            counts.get(r.account_id, 0),
                            self._cooldown_until.get(r.account_id, 0.0),
                        ),
                    )
                    self._rr_cursor += 1
                return chosen.account_id, self._get_or_create_pool_locked(chosen)

            has_any_configured_ready_or_disabled = any(
                (not rec.enabled) or rec.last_login_at > 0 or rec.status == "error"
                for rec in self._accounts.values()
            )
            if not has_any_configured_ready_or_disabled:
                return DEFAULT_ACCOUNT_ID, self._default_pool

            raise AcpProcessError(
                "No enabled authenticated ACP accounts available. Please sign in or enable an account in the panel.",
                code=503,
            )

    async def get_pool_for_models(self) -> Tuple[str, AcpProcessPool]:
        return await self.select_pool_for_request()

    async def record_session_metadata(self, account_id: str, session_res: Any) -> None:
        """Persist non-secret tier info (and backfill email from file token if empty) from ACP session/new."""
        tier_name, tier_id = extract_tier_from_session_res(session_res)
        changed = False
        async with self._lock:
            rec = self._accounts.get(account_id)
            if rec is None:
                return
            if tier_name and tier_name != rec.tier_name:
                rec.tier_name = tier_name
                changed = True
            if tier_id and tier_id != rec.tier_id:
                rec.tier_id = tier_id
                changed = True
            if not rec.email:
                backfill = _read_non_secret_token_email(self.build_account_config(rec).resolved_gemini_dir)
                if backfill:
                    rec.email = backfill
                    changed = True
            if changed:
                self._mark_registry_dirty_locked()
        if changed:
            await self._persist_registry_async(force=True, raise_on_error=False)

    async def record_request_outcome(
        self,
        account_id: str,
        *,
        ok: bool,
        error: str = "",
        usage: Optional[UsageStats] = None,
        protocol: str = "openai",
        model: str = "",
        started_at: Optional[float] = None,
        cancelled: bool = False,
    ) -> None:
        acct_label = ""
        acct_email = ""
        async with self._lock:
            rec = self._accounts.get(account_id)
            if rec is None:
                self._unmanaged_usage["requests"] += 1
                if not ok and not cancelled:
                    self._unmanaged_usage["errors"] += 1
                if usage is not None:
                    self._unmanaged_usage["input_tokens"] += max(0, usage.input_tokens)
                    self._unmanaged_usage["cached_read_tokens"] += max(0, usage.cached_read_tokens)
                    self._unmanaged_usage["cached_write_tokens"] += max(0, usage.cached_write_tokens)
                    self._unmanaged_usage["output_tokens"] += max(0, usage.total_completion_tokens)
                    self._unmanaged_usage["thought_tokens"] += max(0, usage.thought_tokens)
            else:
                acct_label = rec.label or rec.account_id
                acct_email = rec.email
                rec.last_used_at = time.time()
                rec.total_requests += 1
                if usage is not None:
                    rec.total_input_tokens += max(0, usage.input_tokens)
                    rec.total_cached_read_tokens += max(0, usage.cached_read_tokens)
                    rec.total_cached_write_tokens += max(0, usage.cached_write_tokens)
                    rec.total_output_tokens += max(0, usage.total_completion_tokens)
                    rec.total_thought_tokens += max(0, usage.thought_tokens)
                if cancelled:
                    pass
                elif not ok:
                    rec.total_errors += 1
                    err_clean = (error or "").strip()
                    # Preserve an already-disabled account's ban error & skip cooldown churn from concurrent teardowns.
                    if rec.enabled:
                        if err_clean:
                            rec.last_error = redact_sensitive_text(err_clean)[:300]
                        cd_s = float(self.config.account_cooldown_seconds)
                        if cd_s > 0:
                            low_err = err_clean.lower()
                            is_severe = any(
                                tok in low_err
                                for tok in (
                                    "429",
                                    "resource_exhausted",
                                    "resourceexhausted",
                                    "rate limit",
                                    "quota",
                                    "401",
                                    "403",
                                    "unauthenticated",
                                    "unauthorized",
                                    "permission_denied",
                                    "invalid_grant",
                                    "login required",
                                    "token expired",
                                    "timed out",
                                    "stalled",
                                    "pipe broken",
                                )
                            )
                            is_client_400 = (not is_severe) and any(
                                tok in low_err for tok in ("status 400", "http 400", "invalid_request_error")
                            )
                            if not is_client_400:
                                eff_cd = cd_s if is_severe else min(30.0, cd_s)
                                now_m = time.monotonic()
                                self._cooldown_until[account_id] = max(
                                    self._cooldown_until.get(account_id, 0.0),
                                    now_m + eff_cd,
                                )
                                self._cooldown_set_at[account_id] = now_m
                else:
                    if rec.enabled:
                        cd_set_at = self._cooldown_set_at.get(account_id, 0.0)
                        if started_at is None or started_at >= cd_set_at:
                            rec.last_error = ""
                            self._cooldown_until.pop(account_id, None)
                            self._cooldown_set_at.pop(account_id, None)
                self._schedule_throttled_registry_flush_locked()

        if self._stats is not None:
            try:
                self._stats.record_call(
                    account_id=account_id or DEFAULT_ACCOUNT_ID,
                    protocol=protocol,
                    model=model,
                    ok=ok,
                    usage=usage,
                    label=acct_label,
                    email=acct_email,
                )
            except Exception as exc:
                log.warning("Failed to record call stats for %s: %s", account_id, exc)

    async def list_accounts(self) -> List[Dict[str, Any]]:
        async with self._lock:
            return [rec.to_public_dict(pool=self._active_pool_locked(rec)) for rec in self._accounts.values()]

    async def get_account(self, account_id: str) -> Optional[Dict[str, Any]]:
        acct_id = validate_account_id(account_id)
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                return None
            return rec.to_public_dict(pool=self._active_pool_locked(rec))

    async def set_enabled(self, account_id: str, enabled: bool) -> Dict[str, Any]:
        acct_id = validate_account_id(account_id)
        pools_to_close: List[AcpProcessPool] = []
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                raise KeyError(acct_id)
            prev_rec = replace(rec)
            prev_cd = self._cooldown_until.get(acct_id)
            prev_cd_at = self._cooldown_set_at.get(acct_id)
            self._set_record_enabled_locked(acct_id, rec, bool(enabled))
            my_rev = self._bump_record_rev_locked(acct_id)
            self._mark_registry_dirty_locked()
            if not rec.enabled:
                pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)
            result = rec.to_public_dict(pool=self._active_pool_locked(rec))

        try:
            await self._persist_registry_async(force=True, raise_on_error=True)
        except OSError:
            orphan_pools: List[AcpProcessPool] = []
            async with self._lock:
                restored_ids: Set[str] = set()
                if self._record_revs.get(acct_id) == my_rev:
                    self._accounts[acct_id] = prev_rec
                    if prev_cd is not None:
                        self._cooldown_until[acct_id] = prev_cd
                    if prev_cd_at is not None:
                        self._cooldown_set_at[acct_id] = prev_cd_at
                    self._bump_record_rev_locked(acct_id)
                    restored_ids.add(acct_id)
                self._restore_pools_or_collect_orphans_locked(
                    [(acct_id, p) for p in pools_to_close],
                    orphan_pools,
                    allowed_ids=restored_ids,
                )
            await self._close_pools_best_effort(orphan_pools)
            raise

        if not enabled:
            if self._on_account_teardown is not None:
                await self._on_account_teardown(acct_id)
            for p in pools_to_close:
                await p.close_all(retire=(p is not self._default_pool))
        return result

    async def disable_account_for_upstream_ban(
        self,
        account_id: str,
        *,
        reason: str = "",
        expected_identity: Optional[Tuple[float, float, str]] = None,
        expected_epoch: Optional[int] = None,
    ) -> bool:
        """Auto-disable an account slot after confirmed upstream ToS/service-disabled banner,
        persist immediately, tear down active sessions, and close its idle ACP daemons."""
        try:
            acct_id = validate_account_id(account_id)
        except ValueError:
            return False
        clean_reason = redact_sensitive_text((reason or "").strip())[:240]
        err_note = (
            f"账号已被官方停用（自动禁用）: {clean_reason}" if clean_reason else "账号已被官方停用（自动禁用）"
        )
        pools_to_close: List[AcpProcessPool] = []
        changed = False
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                return False
            if expected_identity is not None and (rec.created_at, rec.last_login_at, rec.email) != expected_identity:
                return False
            if expected_epoch is not None and self._state_epochs.get(acct_id, 0) != expected_epoch:
                return False
            was_enabled = rec.enabled
            prev_status = rec.status
            prev_err = rec.last_error
            pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)
            changed = was_enabled or (prev_status != "error") or (prev_err != err_note) or bool(pools_to_close)
            if changed:
                rec.enabled = False
                rec.status = "error"
                rec.last_error = err_note
                self._cooldown_until.pop(acct_id, None)
                self._cooldown_set_at.pop(acct_id, None)
                self._bump_state_epoch_locked(acct_id)
                self._bump_record_rev_locked(acct_id)
                self._mark_registry_dirty_locked()

        if changed:
            log.error("Auto-disabled account %s due to upstream account suspension: %s", acct_id, clean_reason)
            await self._persist_registry_async(force=True, raise_on_error=False)
            if self._on_account_teardown is not None:
                try:
                    await self._on_account_teardown(acct_id)
                except Exception as exc:
                    log.warning("Teardown hook failed while auto-disabling account %s: %s", acct_id, exc)
            for p in pools_to_close:
                try:
                    await p.close_all(retire=(p is not self._default_pool))
                except Exception as exc:
                    log.warning("Pool close failed while auto-disabling account %s: %s", acct_id, exc)
        return True

    async def update_account(
        self,
        account_id: str,
        *,
        label: Optional[str] = None,
        proxy_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        acct_id = validate_account_id(account_id)
        clean_proxy = validate_proxy_url(proxy_url) if proxy_url is not None else None
        pools_to_close: List[AcpProcessPool] = []
        proxy_changed = False

        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                raise KeyError(acct_id)
            prev_rec = replace(rec)
            if label is not None:
                rec.label = label.strip()[:80] or rec.account_id
            if clean_proxy is not None and clean_proxy != rec.proxy_url:
                rec.proxy_url = clean_proxy
                proxy_changed = True
                pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)
            my_rev = self._bump_record_rev_locked(acct_id)
            self._mark_registry_dirty_locked()
            result = rec.to_public_dict(pool=self._active_pool_locked(rec))

        try:
            await self._persist_registry_async(force=True, raise_on_error=True)
        except OSError:
            orphan_pools: List[AcpProcessPool] = []
            async with self._lock:
                restored_ids: Set[str] = set()
                if self._record_revs.get(acct_id) == my_rev:
                    self._accounts[acct_id] = prev_rec
                    self._bump_record_rev_locked(acct_id)
                    restored_ids.add(acct_id)
                self._restore_pools_or_collect_orphans_locked(
                    [(acct_id, p) for p in pools_to_close],
                    orphan_pools,
                    allowed_ids=restored_ids,
                )
            await self._close_pools_best_effort(orphan_pools)
            raise

        if proxy_changed:
            if self._on_account_teardown is not None:
                await self._on_account_teardown(acct_id)
            for p in pools_to_close:
                await p.close_all(retire=(p is not self._default_pool))
        return result

    async def restart_account_pool(self, account_id: str) -> Dict[str, Any]:
        acct_id = validate_account_id(account_id)
        pools_to_close: List[AcpProcessPool] = []
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None and acct_id != DEFAULT_ACCOUNT_ID:
                raise KeyError(acct_id)
            pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)

        if self._on_account_teardown is not None:
            await self._on_account_teardown(acct_id)
        for p in pools_to_close:
            await p.close_all(retire=(p is not self._default_pool))

        return {"account_id": acct_id, "restarted": True}

    def _try_detach_account_dir_locked(self, acct_id: str, candidate: pathlib.Path) -> Tuple[Optional[pathlib.Path], bool]:
        """Atomically rename `candidate` to `.deleting_*` under `_lock` to prevent recreation races."""
        if not candidate.exists():
            return None, True
        trash_dir = self._accounts_root / f".deleting_{acct_id}_{uuid.uuid4().hex[:8]}"
        try:
            candidate.rename(trash_dir)
            return trash_dir, True
        except OSError:
            # Windows may hold a handle while an agy child is still alive; retry after pool close.
            return candidate, False

    async def _cleanup_detached_dir(
        self, acct_id: str, target_dir: Optional[pathlib.Path], detached: bool
    ) -> None:
        if target_dir is None:
            return
        if not detached:
            async with self._lock:
                if acct_id in self._accounts:
                    # Slot was recreated before we could detach; leave the new slot's directory alone.
                    return
                target_dir, _ = self._try_detach_account_dir_locked(acct_id, target_dir)
        if target_dir is not None and target_dir.exists():
            await asyncio.to_thread(shutil.rmtree, target_dir, ignore_errors=True)

    def _detach_account_dir_safe_locked(self, acct_id: str) -> Tuple[Optional[pathlib.Path], bool]:
        """Unlink a slot-level symlink directly (never deleting sibling target dirs), else detach real slot dir."""
        raw_dir = self._accounts_root / acct_id
        if raw_dir.is_symlink():
            try:
                raw_dir.unlink()
            except OSError:
                pass
            return None, True
        candidate = self._account_dir(acct_id)
        if candidate.is_relative_to(self._accounts_root) and candidate != self._accounts_root:
            return self._try_detach_account_dir_locked(acct_id, candidate)
        return None, True

    async def delete_account(self, account_id: str) -> Dict[str, Any]:
        acct_id = validate_account_id(account_id)
        pools_to_close: List[AcpProcessPool] = []
        dir_to_delete: Optional[pathlib.Path] = None
        dir_detached = True
        is_default = False

        async with self._lock:
            rec = self._accounts.pop(acct_id, None)
            if rec is None:
                raise KeyError(acct_id)
            prev_qlock = self._quota_locks.pop(acct_id, None)
            prev_cd = self._cooldown_until.pop(acct_id, None)
            prev_cd_at = self._cooldown_set_at.pop(acct_id, None)
            self._active_login_flows.pop(acct_id, None)
            self._bump_state_epoch_locked(acct_id)
            my_rev = self._bump_record_rev_locked(acct_id)
            is_default = rec.is_default_slot or acct_id == DEFAULT_ACCOUNT_ID
            pools_to_close = self._collect_pools_to_close_locked(acct_id, rec)
            self._mark_registry_dirty_locked()

        try:
            await self._persist_registry_async(force=True, raise_on_error=True)
        except OSError:
            orphan_pools: List[AcpProcessPool] = []
            async with self._lock:
                restored_ids: Set[str] = set()
                if self._record_revs.get(acct_id) == my_rev and acct_id not in self._accounts:
                    self._accounts[acct_id] = rec
                    if prev_qlock is not None:
                        self._quota_locks[acct_id] = prev_qlock
                    if prev_cd is not None:
                        self._cooldown_until[acct_id] = prev_cd
                    if prev_cd_at is not None:
                        self._cooldown_set_at[acct_id] = prev_cd_at
                    self._bump_record_rev_locked(acct_id)
                    restored_ids.add(acct_id)
                self._restore_pools_or_collect_orphans_locked(
                    [(acct_id, p) for p in pools_to_close],
                    orphan_pools,
                    allowed_ids=restored_ids,
                )
            await self._close_pools_best_effort(orphan_pools)
            raise

        if not is_default:
            async with self._lock:
                if acct_id not in self._accounts:
                    dir_to_delete, dir_detached = self._detach_account_dir_safe_locked(acct_id)

        if self._on_account_teardown is not None:
            await self._on_account_teardown(acct_id)
        for p in pools_to_close:
            await p.close_all(retire=(p is not self._default_pool))
        await self._cleanup_detached_dir(acct_id, dir_to_delete, dir_detached)
        return {
            "account_id": acct_id,
            "deleted": True,
            "default_slot_unregistered": is_default,
        }

    async def probe_account(self, account_id: str) -> Dict[str, Any]:
        """Explicitly probe an account's ACP backend via initialize + session/new + session/close."""
        acct_id = validate_account_id(account_id)
        ephemeral_pool: Optional[AcpProcessPool] = None
        orig_identity: Optional[Tuple[float, float, str]] = None
        orig_epoch: Optional[int] = None
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                if acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                    pool = self._default_pool
                else:
                    raise KeyError(acct_id)
            else:
                orig_identity = (rec.created_at, rec.last_login_at, rec.email)
                orig_epoch = self._state_epochs.get(acct_id, 0)
                if not rec.enabled:
                    # Probing a disabled account uses a short-lived pool closed right after probe (P1-7).
                    acct_cfg = self.build_account_config(rec)
                    ws_dir, gemini_dir, logs_dir = prepare_clean_environment(acct_cfg)
                    ephemeral_pool = AcpProcessPool(
                        acct_cfg, workspace_dir=ws_dir, gemini_dir=gemini_dir, logs_dir=logs_dir
                    )
                    pool = ephemeral_pool
                else:
                    pool = self._get_or_create_pool_locked(rec)

        t0 = time.monotonic()
        proc = None
        sid = ""
        auto_ban_reason = ""
        auto_ban_handled = False
        try:
            proc = await pool.get_chat_process()
            res = await proc.new_session(mcp_servers=[])
            sid = str(res.get("sessionId") or "")
            models_obj = res.get("models")
            avail = models_obj.get("availableModels") if isinstance(models_obj, dict) else []
            model_ids = [
                str(m.get("modelId"))
                for m in (avail if isinstance(avail, list) else [])
                if isinstance(m, dict) and m.get("modelId")
            ]
            latency_ms = int((time.monotonic() - t0) * 1000)
            tier_name, tier_id = extract_tier_from_session_res(res)
            should_persist = False
            async with self._lock:
                rec_obj = self._accounts.get(acct_id)
                if (
                    rec_obj is not None
                    and orig_identity is not None
                    and (rec_obj.created_at, rec_obj.last_login_at, rec_obj.email) == orig_identity
                    and self._state_epochs.get(acct_id, 0) == orig_epoch
                ):
                    rec_obj.status = "ready"
                    rec_obj.last_error = ""
                    if tier_name:
                        rec_obj.tier_name = tier_name
                    if tier_id:
                        rec_obj.tier_id = tier_id
                    if not rec_obj.email:
                        backfill = _read_non_secret_token_email(
                            self.build_account_config(rec_obj).resolved_gemini_dir
                        )
                        if backfill:
                            rec_obj.email = backfill
                    self._bump_record_rev_locked(acct_id)
                    self._mark_registry_dirty_locked()
                    should_persist = True
            if should_persist:
                await self._persist_registry_async(force=True, raise_on_error=False)
            return {
                "success": True,
                "account_id": acct_id,
                "latency_ms": latency_ms,
                "tier_name": tier_name,
                "tier_id": tier_id,
                "model_count": len(model_ids),
                "models": model_ids[:30],
            }
        except Exception as exc:
            err_msg = redact_sensitive_text(str(exc))[:300]
            if is_account_disabled_error_text(str(exc)):
                auto_ban_reason = str(exc).strip()
                with anyio.CancelScope(shield=True):
                    disabled = await self.disable_account_for_upstream_ban(
                        acct_id,
                        reason=auto_ban_reason,
                        expected_identity=orig_identity,
                        expected_epoch=orig_epoch,
                    )
                    auto_ban_handled = True
                prefix = "账号已被官方停用（已自动禁用）" if disabled else "账号已被官方停用"
                return {
                    "success": False,
                    "account_disabled": bool(disabled),
                    "account_id": acct_id,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "error": f"{prefix}: {err_msg[:240]}",
                }
            should_persist = False
            async with self._lock:
                rec_obj = self._accounts.get(acct_id)
                if (
                    rec_obj is not None
                    and orig_identity is not None
                    and (rec_obj.created_at, rec_obj.last_login_at, rec_obj.email) == orig_identity
                    and self._state_epochs.get(acct_id, 0) == orig_epoch
                ):
                    rec_obj.last_error = err_msg
                    self._bump_record_rev_locked(acct_id)
                    self._mark_registry_dirty_locked()
                    should_persist = True
            if should_persist:
                await self._persist_registry_async(force=True, raise_on_error=False)
            return {
                "success": False,
                "account_id": acct_id,
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "error": err_msg,
            }
        finally:
            with anyio.CancelScope(shield=True):
                if sid and proc is not None:
                    await proc.close_session(sid)
                if ephemeral_pool is not None:
                    await ephemeral_pool.close_all(retire=True)
                if auto_ban_reason and not auto_ban_handled:
                    await self.disable_account_for_upstream_ban(
                        acct_id,
                        reason=auto_ban_reason,
                        expected_identity=orig_identity,
                        expected_epoch=orig_epoch,
                    )

    async def test_account_message(
        self,
        account_id: str,
        *,
        model: str = "",
        message: str = "",
        timeout: float = 45.0,
    ) -> Dict[str, Any]:
        """Send one real prompt through a specific account's isolated ACP pool to verify it can reply."""
        acct_id = validate_account_id(account_id)
        prompt_text = (message or "").strip() or "请只回复 OK"
        if len(prompt_text) > 4000:
            raise ValueError("测试消息内容不能超过 4000 字符")

        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(float(timeout)):
            eff_timeout = 45.0
        else:
            eff_timeout = min(120.0, max(5.0, float(timeout)))

        spec = parse_model_spec(
            (model or "").strip() or self.config.default_model,
            default_model=self.config.default_model,
            default_thought_level=self.config.default_thought_level,
        )

        ephemeral_pool: Optional[AcpProcessPool] = None
        acct_email = ""
        orig_identity: Optional[Tuple[float, float, str]] = None
        orig_epoch: Optional[int] = None
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                if acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                    pool = self._default_pool
                else:
                    raise KeyError(acct_id)
            elif not rec.enabled:
                acct_email = rec.email
                orig_identity = (rec.created_at, rec.last_login_at, rec.email)
                orig_epoch = self._state_epochs.get(acct_id, 0)
                acct_cfg = self.build_account_config(rec)
                ws_dir, gemini_dir, logs_dir = prepare_clean_environment(acct_cfg)
                ephemeral_pool = AcpProcessPool(
                    acct_cfg, workspace_dir=ws_dir, gemini_dir=gemini_dir, logs_dir=logs_dir
                )
                pool = ephemeral_pool
            else:
                acct_email = rec.email
                orig_identity = (rec.created_at, rec.last_login_at, rec.email)
                orig_epoch = self._state_epochs.get(acct_id, 0)
                pool = self._get_or_create_pool_locked(rec)

        t0 = time.monotonic()
        proc = None
        sid = ""
        update_deque = None
        prompt_completed = False
        auto_ban_reason = ""
        auto_ban_handled = False
        try:
            proc = await pool.get_chat_process()
            res = await proc.new_session(mcp_servers=[])
            sid = str(res.get("sessionId") or "")
            if not sid:
                raise AcpProcessError("ACP session/new returned empty sessionId")

            current_model = ""
            current_thought = ""
            model_opt_id = "model"
            thought_opt_id = "thought_level"
            raw_cfg_opts = res.get("configOptions")
            valid_thoughts: Optional[set[str]] = set() if isinstance(raw_cfg_opts, list) and raw_cfg_opts else None
            for opt in (raw_cfg_opts if isinstance(raw_cfg_opts, list) else []):
                if not isinstance(opt, dict):
                    continue
                oid = str(opt.get("id") or "")
                cat = str(opt.get("category") or "")
                if cat == "model" or oid == "model":
                    model_opt_id = oid or "model"
                    current_model = str(opt.get("currentValue") or "")
                elif cat == "thought_level" or oid == "thought_level":
                    thought_opt_id = oid or "thought_level"
                    current_thought = str(opt.get("currentValue") or "")
                    opts = opt.get("options")
                    if isinstance(opts, list) and opts:
                        valid_thoughts = {str(o.get("value")) for o in opts if isinstance(o, dict) and o.get("value")}

            target_model = spec.acp_model
            if target_model and target_model != current_model:
                set_res = await proc.set_config_option(sid, model_opt_id, target_model)
                if isinstance(set_res.get("configOptions"), list):
                    valid_thoughts = set()
                    current_thought = ""
                    for opt in set_res["configOptions"]:
                        if isinstance(opt, dict) and (
                            opt.get("category") == "thought_level" or opt.get("id") == "thought_level"
                        ):
                            thought_opt_id = str(opt.get("id") or "thought_level")
                            current_thought = str(opt.get("currentValue") or "")
                            opts = opt.get("options")
                            if isinstance(opts, list) and opts:
                                valid_thoughts = {
                                    str(o.get("value")) for o in opts if isinstance(o, dict) and o.get("value")
                                }

            target_thought = spec.thought_level
            if target_thought:
                if target_thought in ("none", "minimal"):
                    target_thought = "low"
                if valid_thoughts is not None:
                    if not valid_thoughts:
                        target_thought = None
                    elif target_thought not in valid_thoughts:
                        if target_thought in ("xhigh", "max") and "high" in valid_thoughts:
                            target_thought = "high"
                        elif "low" in valid_thoughts and target_thought == "low":
                            target_thought = "low"
                        elif "medium" in valid_thoughts:
                            target_thought = "medium"
                        elif "low" in valid_thoughts:
                            target_thought = "low"
                        else:
                            target_thought = None
                if target_thought and target_thought != current_thought:
                    await proc.set_config_option(sid, thought_opt_id, target_thought)

            update_deque = proc.attach_session_deque(sid)
            prompt_res = await proc.prompt(sid, [{"type": "text", "text": prompt_text}], timeout=eff_timeout)
            prompt_completed = True

            thoughts: List[str] = []
            texts: List[str] = []
            fallback_input = 0
            for params in update_deque.pop_all():
                if params.get("_acp_eof"):
                    raise AcpProcessError(str(params.get("error") or "ACP subprocess closed"))
                upd = params.get("update")
                if not isinstance(upd, dict):
                    continue
                kind = upd.get("sessionUpdate")
                if kind == "agent_thought_chunk":
                    content = upd.get("content")
                    chunk = content.get("text", "") if isinstance(content, dict) else ""
                    if chunk:
                        thoughts.append(chunk)
                elif kind == "agent_message_chunk":
                    content = upd.get("content")
                    chunk = content.get("text", "") if isinstance(content, dict) else ""
                    if chunk:
                        texts.append(chunk)
                elif kind == "usage_update":
                    used = upd.get("used")
                    if isinstance(used, int) and not isinstance(used, bool) and used > 0:
                        fallback_input = used

            usage = UsageStats.from_acp_usage(prompt_res.get("usage"))
            if usage.total_prompt_tokens == 0 and fallback_input > 0:
                usage.input_tokens = fallback_input
            stop_reason = str(prompt_res.get("stopReason") or "end_turn")
            latency_ms = int((time.monotonic() - t0) * 1000)
            tier_name, tier_id = extract_tier_from_session_res(res)
            reply_text = "".join(texts)

            has_real_usage = (usage.total_prompt_tokens > 0) or (usage.total_completion_tokens > 0)
            if (not has_real_usage) and is_account_disabled_error_text(reply_text):
                auto_ban_reason = reply_text.strip()
                with anyio.CancelScope(shield=True):
                    disabled = await self.disable_account_for_upstream_ban(
                        acct_id,
                        reason=auto_ban_reason,
                        expected_identity=orig_identity,
                        expected_epoch=orig_epoch,
                    )
                    auto_ban_handled = True
                prefix = "账号已被官方停用（已自动禁用）" if disabled else "账号已被官方停用"
                return {
                    "success": False,
                    "account_disabled": bool(disabled),
                    "account_id": acct_id,
                    "email": acct_email,
                    "model": spec.requested_model,
                    "acp_model": target_model or current_model,
                    "thought_level": target_thought or current_thought or None,
                    "reply": reply_text,
                    "thought": "".join(thoughts),
                    "stop_reason": stop_reason,
                    "latency_ms": latency_ms,
                    "tier_name": tier_name,
                    "tier_id": tier_id,
                    "usage": usage.to_openai_dict(),
                    "error": f"{prefix}: {redact_sensitive_text(auto_ban_reason)[:240]}",
                }

            should_persist = False
            async with self._lock:
                rec_obj = self._accounts.get(acct_id)
                if (
                    rec_obj is not None
                    and orig_identity is not None
                    and (rec_obj.created_at, rec_obj.last_login_at, rec_obj.email) == orig_identity
                    and self._state_epochs.get(acct_id, 0) == orig_epoch
                ):
                    rec_obj.status = "ready"
                    rec_obj.last_error = ""
                    rec_obj.last_used_at = time.time()
                    if tier_name:
                        rec_obj.tier_name = tier_name
                    if tier_id:
                        rec_obj.tier_id = tier_id
                    if not rec_obj.email:
                        backfill = _read_non_secret_token_email(
                            self.build_account_config(rec_obj).resolved_gemini_dir
                        )
                        if backfill:
                            rec_obj.email = backfill
                    acct_email = rec_obj.email
                    self._bump_record_rev_locked(acct_id)
                    self._mark_registry_dirty_locked()
                    should_persist = True
            if should_persist:
                await self._persist_registry_async(force=True, raise_on_error=False)

            return {
                "success": True,
                "account_id": acct_id,
                "email": acct_email,
                "model": spec.requested_model,
                "acp_model": target_model or current_model,
                "thought_level": target_thought or current_thought or None,
                "reply": reply_text,
                "thought": "".join(thoughts),
                "stop_reason": stop_reason,
                "latency_ms": latency_ms,
                "tier_name": tier_name,
                "tier_id": tier_id,
                "usage": usage.to_openai_dict(),
                "error": "",
            }
        except Exception as exc:
            err_msg = redact_sensitive_text(str(exc))[:300]
            drained_ban_text = ""
            if not is_account_disabled_error_text(str(exc)) and update_deque is not None:
                drained_chunks: List[str] = []
                for params in update_deque.pop_all():
                    upd = params.get("update")
                    if isinstance(upd, dict) and upd.get("sessionUpdate") == "agent_message_chunk":
                        content = upd.get("content")
                        chunk = content.get("text", "") if isinstance(content, dict) else ""
                        if chunk:
                            drained_chunks.append(chunk)
                cand_drained = "".join(drained_chunks).strip()
                if is_account_disabled_error_text(cand_drained):
                    drained_ban_text = cand_drained
            if is_account_disabled_error_text(str(exc)) or drained_ban_text:
                auto_ban_reason = drained_ban_text or str(exc).strip()
                redacted_ban = redact_sensitive_text(auto_ban_reason)[:240]
                with anyio.CancelScope(shield=True):
                    disabled = await self.disable_account_for_upstream_ban(
                        acct_id,
                        reason=auto_ban_reason,
                        expected_identity=orig_identity,
                        expected_epoch=orig_epoch,
                    )
                    auto_ban_handled = True
                prefix = "账号已被官方停用（已自动禁用）" if disabled else "账号已被官方停用"
                return {
                    "success": False,
                    "account_disabled": bool(disabled),
                    "account_id": acct_id,
                    "email": acct_email,
                    "model": spec.requested_model,
                    "acp_model": spec.acp_model,
                    "thought_level": spec.thought_level,
                    "reply": "",
                    "thought": "",
                    "stop_reason": "error",
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "tier_name": "",
                    "tier_id": "",
                    "usage": UsageStats().to_openai_dict(),
                    "error": f"{prefix}: {redacted_ban}",
                }
            should_persist = False
            async with self._lock:
                rec_obj = self._accounts.get(acct_id)
                if (
                    rec_obj is not None
                    and orig_identity is not None
                    and (rec_obj.created_at, rec_obj.last_login_at, rec_obj.email) == orig_identity
                    and self._state_epochs.get(acct_id, 0) == orig_epoch
                ):
                    rec_obj.last_error = err_msg
                    self._bump_record_rev_locked(acct_id)
                    self._mark_registry_dirty_locked()
                    should_persist = True
            if should_persist:
                await self._persist_registry_async(force=True, raise_on_error=False)
            return {
                "success": False,
                "account_id": acct_id,
                "email": acct_email,
                "model": spec.requested_model,
                "acp_model": spec.acp_model,
                "thought_level": spec.thought_level,
                "reply": "",
                "thought": "",
                "stop_reason": "error",
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "tier_name": "",
                "tier_id": "",
                "usage": UsageStats().to_openai_dict(),
                "error": err_msg,
            }
        finally:
            with anyio.CancelScope(shield=True):
                if sid and proc is not None:
                    if not prompt_completed:
                        await proc.cancel_session(sid)
                    await proc.close_session(sid)
                if ephemeral_pool is not None:
                    await ephemeral_pool.close_all(retire=True)
                if auto_ban_reason and not auto_ban_handled:
                    await self.disable_account_for_upstream_ban(
                        acct_id,
                        reason=auto_ban_reason,
                        expected_identity=orig_identity,
                        expected_epoch=orig_epoch,
                    )

    async def get_cached_quota(self, account_id: str) -> Dict[str, Any]:
        """Return the last cached quota snapshot for an account without making an external request."""
        acct_id = validate_account_id(account_id)
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None:
                if acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                    return {
                        "account_id": acct_id,
                        "cached": True,
                        "quota": self._unmanaged_quota,
                    }
                raise KeyError(acct_id)
            return {
                "account_id": acct_id,
                "cached": True,
                "tier_name": rec.tier_name,
                "tier_id": rec.tier_id,
                "project_id": rec.project_id,
                "quota": rec.quota_snapshot,
                "account": rec.to_public_dict(pool=self._active_pool_locked(rec)),
            }

    async def query_account_quota(self, account_id: str, *, force: bool = False) -> Dict[str, Any]:
        """Query live Antigravity quota (loadCodeAssist + retrieveUserQuotaSummary + fetchAvailableModels)."""
        acct_id = validate_account_id(account_id)
        async with self._lock:
            rec = self._accounts.get(acct_id)
            if rec is None and not (acct_id == DEFAULT_ACCOUNT_ID and not self._accounts):
                raise KeyError(acct_id)
            quota_lock = self._quota_locks.setdefault(acct_id, asyncio.Lock())

        async with quota_lock:
            acct_cfg_for_refresh: Optional[GatewayConfig] = None
            allow_refresh = False
            orig_identity: Optional[Tuple[float, float, str]] = None
            min_ttl = float(self.config.quota_refresh_min_interval)
            cached_fast_resp: Optional[Dict[str, Any]] = None
            async with self._lock:
                rec = self._accounts.get(acct_id)
                if rec is None:
                    if acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                        acct_cfg_for_refresh = self.config
                        gemini_dir = self.config.resolved_gemini_dir
                        eff_proxy = self.config.proxy_url
                        cached_pid = ""
                        allow_refresh = True
                        if (
                            not force
                            and min_ttl > 0
                            and isinstance(self._unmanaged_quota, dict)
                            and self._unmanaged_quota.get("success")
                            and 0.0 <= (time.time() - _safe_float(self._unmanaged_quota.get("fetched_at"))) < min_ttl
                        ):
                            snap = self._unmanaged_quota
                            cached_fast_resp = {
                                "success": True,
                                "cached": True,
                                "account_id": acct_id,
                                "fetched_at": snap.get("fetched_at", time.time()),
                                "source": snap.get("source", ""),
                                "project_id": "",
                                "tier_name": "",
                                "tier_id": "",
                                "groups": snap.get("groups", []),
                                "model_groups": snap.get("model_groups", []),
                                "error": "",
                                "quota": snap,
                                "account": None,
                            }
                    else:
                        raise KeyError(acct_id)
                else:
                    acct_cfg = self.build_account_config(rec)
                    acct_cfg_for_refresh = acct_cfg
                    gemini_dir = acct_cfg.resolved_gemini_dir
                    eff_proxy = acct_cfg.proxy_url
                    cached_pid = rec.project_id
                    allow_refresh = rec.status == "ready"
                    orig_identity = (rec.created_at, rec.last_login_at, rec.email)
                    if (
                        not force
                        and min_ttl > 0
                        and isinstance(rec.quota_snapshot, dict)
                        and rec.quota_snapshot.get("success")
                        and 0.0 <= (time.time() - _safe_float(rec.quota_snapshot.get("fetched_at"))) < min_ttl
                    ):
                        snap = rec.quota_snapshot
                        cached_fast_resp = {
                            "success": True,
                            "cached": True,
                            "account_id": acct_id,
                            "fetched_at": snap.get("fetched_at", time.time()),
                            "source": snap.get("source", ""),
                            "project_id": rec.project_id,
                            "tier_name": rec.tier_name,
                            "tier_id": rec.tier_id,
                            "groups": snap.get("groups", []),
                            "model_groups": snap.get("model_groups", []),
                            "error": "",
                            "quota": snap,
                            "account": rec.to_public_dict(pool=self._active_pool_locked(rec)),
                        }

            if cached_fast_resp is not None:
                return cached_fast_resp

            async def _refresh_via_agy() -> None:
                # Use an existing warm pool if already alive; otherwise run a short-lived ephemeral pool
                # closed in finally so cold quota refreshes never leave N idle daemons or mutate status/last_error.
                existing_pool: Optional[AcpProcessPool] = None
                async with self._lock:
                    cur_rec = self._accounts.get(acct_id)
                    if cur_rec is not None:
                        if orig_identity is not None and (cur_rec.created_at, cur_rec.last_login_at, cur_rec.email) != orig_identity:
                            raise RuntimeError("Account slot changed during quota refresh")
                        cand_pool = self._active_pool_locked(cur_rec)
                        if (
                            cur_rec.enabled
                            and cand_pool is not None
                            and cand_pool.status_snapshot().get("chat_daemon_alive")
                        ):
                            existing_pool = cand_pool
                    elif acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                        if self._default_pool.status_snapshot().get("chat_daemon_alive"):
                            existing_pool = self._default_pool
                    else:
                        raise RuntimeError("Account deleted during quota refresh")

                ephemeral_pool: Optional[AcpProcessPool] = None
                pool = existing_pool
                if pool is None:
                    if acct_cfg_for_refresh is None:
                        raise RuntimeError("Missing account config for ephemeral token refresh")
                    ws_dir, g_dir, l_dir = prepare_clean_environment(acct_cfg_for_refresh)
                    ephemeral_pool = AcpProcessPool(
                        acct_cfg_for_refresh, workspace_dir=ws_dir, gemini_dir=g_dir, logs_dir=l_dir
                    )
                    pool = ephemeral_pool

                proc = None
                sid = ""
                try:
                    proc = await pool.get_chat_process()
                    session_res = await proc.new_session(mcp_servers=[])
                    sid = str(session_res.get("sessionId") or "")
                finally:
                    with anyio.CancelScope(shield=True):
                        if sid and proc is not None:
                            await proc.close_session(sid)
                        if ephemeral_pool is not None:
                            await ephemeral_pool.close_all(retire=True)

            res = await fetch_account_quota(
                gemini_dir=gemini_dir,
                quota_api_url=self.config.quota_api_url,
                user_agent=self.config.quota_user_agent,
                proxy_url=eff_proxy,
                timeout=self.config.quota_timeout,
                cached_project_id=cached_pid,
                refresh_token_cb=_refresh_via_agy if allow_refresh else None,
            )

            snap = sanitize_quota_snapshot(
                {
                    "success": bool(res.get("success")),
                    "fetched_at": res.get("fetched_at", time.time()),
                    "source": res.get("source", ""),
                    "groups": res.get("groups", []),
                    "model_groups": res.get("model_groups", []),
                    "error": res.get("error", ""),
                }
            )

            public_account: Optional[Dict[str, Any]] = None
            should_persist = False
            async with self._lock:
                rec = self._accounts.get(acct_id)
                if rec is not None:
                    identity_matches = (
                        orig_identity is None
                        or (rec.created_at, rec.last_login_at, rec.email) == orig_identity
                    )
                    if identity_matches:
                        if res.get("project_id"):
                            rec.project_id = str(res["project_id"])[:128]
                        if res.get("tier_name"):
                            rec.tier_name = str(res["tier_name"])[:80]
                        if res.get("tier_id"):
                            rec.tier_id = str(res["tier_id"])[:80]
                        if not rec.email and res.get("email"):
                            rec.email = str(res["email"])[:160]
                        if (
                            res.get("success")
                            or rec.quota_snapshot is None
                            or not rec.quota_snapshot.get("success")
                        ):
                            rec.quota_snapshot = snap
                        self._mark_registry_dirty_locked()
                        should_persist = True
                    public_account = rec.to_public_dict(pool=self._active_pool_locked(rec))
                elif acct_id == DEFAULT_ACCOUNT_ID and not self._accounts:
                    if (
                        res.get("success")
                        or self._unmanaged_quota is None
                        or not self._unmanaged_quota.get("success")
                    ):
                        self._unmanaged_quota = snap
            if should_persist:
                await self._persist_registry_async(force=True, raise_on_error=False)

            return {
                "success": bool(res.get("success")),
                "account_id": acct_id,
                "fetched_at": res.get("fetched_at", time.time()),
                "source": res.get("source", ""),
                "project_id": res.get("project_id", ""),
                "tier_name": res.get("tier_name", ""),
                "tier_id": res.get("tier_id", ""),
                "groups": res.get("groups", []),
                "model_groups": res.get("model_groups", []),
                "error": res.get("error", ""),
                "quota": snap,
                "account": public_account,
            }

    async def refresh_all_quotas(
        self,
        *,
        max_concurrent: int = 5,
        account_ids: Optional[List[str]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Refresh real Antigravity quota across selected or all enabled ready accounts with AGW staggered jitter."""
        if account_ids is not None:
            cleaned_ids: List[str] = []
            seen: set[str] = set()
            for raw_id in account_ids[:100]:
                aid = validate_account_id(str(raw_id))
                if aid not in seen:
                    seen.add(aid)
                    cleaned_ids.append(aid)
            async with self._lock:
                target_ids = [
                    aid
                    for aid in cleaned_ids
                    if aid in self._accounts or (aid == DEFAULT_ACCOUNT_ID and not self._accounts)
                ]
        else:
            async with self._lock:
                target_ids = [
                    rec.account_id
                    for rec in self._accounts.values()
                    if rec.enabled and rec.status == "ready"
                ]
                if not target_ids and not self._accounts:
                    target_ids = [DEFAULT_ACCOUNT_ID]

        total = len(target_ids)
        if total == 0:
            return {"total": 0, "succeeded": 0, "failed": 0, "items": []}

        conc = max(1, min(10, int(max_concurrent)))
        sem = asyncio.Semaphore(conc)

        async def _run_one(slot_idx: int, aid: str) -> Dict[str, Any]:
            delay_s = compute_batch_jitter_seconds(slot_idx, total, max_concurrent=conc)
            if delay_s > 0 and slot_idx < conc:
                await asyncio.sleep(delay_s)
            async with sem:
                if delay_s > 0 and slot_idx >= conc:
                    await asyncio.sleep(delay_s)
                try:
                    return await self.query_account_quota(aid, force=force)
                except KeyError:
                    return {"success": False, "account_id": aid, "error": "账号已删除"}
                except Exception as exc:
                    return {
                        "success": False,
                        "account_id": aid,
                        "error": redact_sensitive_text(str(exc))[:240],
                    }

        items = list(await asyncio.gather(*(_run_one(i, aid) for i, aid in enumerate(target_ids))))
        succeeded = sum(1 for it in items if it.get("success"))
        return {
            "total": total,
            "succeeded": succeeded,
            "failed": total - succeeded,
            "items": items,
        }

    async def batch_toggle_accounts(self, account_ids: List[str], enabled: bool) -> Dict[str, Any]:
        """Enable or disable a deduplicated batch of managed accounts with single persist and parallel teardown."""
        if len(account_ids) > 100:
            raise ValueError("Batch size exceeds limit (100)")
        deduped: List[str] = []
        seen: set[str] = set()
        for raw_id in account_ids:
            cleaned = str(raw_id).strip()
            if cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)

        results: List[Dict[str, Any]] = []
        succeeded = 0
        teardown_ids: List[str] = []
        pools_to_close: List[AcpProcessPool] = []
        seen_pools: set[int] = set()
        eff_enabled = bool(enabled)

        rollback_items: List[Tuple[str, int, AccountRecord, Optional[float], Optional[float]]] = []
        detached_pairs: List[Tuple[str, AcpProcessPool]] = []

        async with self._lock:
            for aid in deduped:
                try:
                    acct_id = validate_account_id(aid)
                except ValueError as exc:
                    results.append({"account_id": aid, "success": False, "error": str(exc)})
                    continue
                rec = self._accounts.get(acct_id)
                if rec is None:
                    results.append({"account_id": aid, "success": False, "error": repr(acct_id)})
                    continue
                prev_snapshot = replace(rec)
                prev_cd = self._cooldown_until.get(acct_id)
                prev_cd_at = self._cooldown_set_at.get(acct_id)
                self._set_record_enabled_locked(acct_id, rec, eff_enabled)
                my_rev = self._bump_record_rev_locked(acct_id)
                rollback_items.append((acct_id, my_rev, prev_snapshot, prev_cd, prev_cd_at))
                succeeded += 1
                results.append({"account_id": rec.account_id, "success": True, "enabled": rec.enabled})
                if not rec.enabled:
                    teardown_ids.append(acct_id)
                    for p in self._collect_pools_to_close_locked(acct_id, rec):
                        detached_pairs.append((acct_id, p))
                        if id(p) not in seen_pools:
                            seen_pools.add(id(p))
                            pools_to_close.append(p)
            if succeeded > 0:
                self._mark_registry_dirty_locked()

        if succeeded > 0:
            try:
                await self._persist_registry_async(force=True, raise_on_error=True)
            except OSError:
                orphan_pools: List[AcpProcessPool] = []
                async with self._lock:
                    restored_ids: Set[str] = set()
                    for aid, item_rev, prev_rec, prev_cd, prev_cd_at in rollback_items:
                        if self._record_revs.get(aid) == item_rev:
                            self._accounts[aid] = prev_rec
                            if prev_cd is not None:
                                self._cooldown_until[aid] = prev_cd
                            if prev_cd_at is not None:
                                self._cooldown_set_at[aid] = prev_cd_at
                            self._bump_record_rev_locked(aid)
                            restored_ids.add(aid)
                    self._restore_pools_or_collect_orphans_locked(
                        detached_pairs,
                        orphan_pools,
                        allowed_ids=restored_ids,
                    )
                await self._close_pools_best_effort(orphan_pools)
                raise

        if teardown_ids and self._on_account_teardown is not None:
            await asyncio.gather(
                *(self._on_account_teardown(aid) for aid in teardown_ids),
                return_exceptions=True,
            )
        if pools_to_close:
            await asyncio.gather(
                *(p.close_all(retire=(p is not self._default_pool)) for p in pools_to_close),
                return_exceptions=True,
            )
        return {"total": len(results), "succeeded": succeeded, "failed": len(results) - succeeded, "items": results}

    async def batch_delete_accounts(self, account_ids: List[str]) -> Dict[str, Any]:
        """Delete a deduplicated batch of managed accounts with single persist and parallel cleanup."""
        if len(account_ids) > 100:
            raise ValueError("Batch size exceeds limit (100)")
        deduped: List[str] = []
        seen: set[str] = set()
        for raw_id in account_ids:
            cleaned = str(raw_id).strip()
            if cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)

        results: List[Dict[str, Any]] = []
        succeeded = 0
        teardown_ids: List[str] = []
        pools_to_close: List[AcpProcessPool] = []
        seen_pools: set[int] = set()
        dirs_to_cleanup: List[Tuple[str, Optional[pathlib.Path], bool]] = []

        rollback_deleted: List[Tuple[str, int, AccountRecord, Optional[asyncio.Lock], Optional[float], Optional[float]]] = []
        detached_pairs: List[Tuple[str, AcpProcessPool]] = []
        non_default_ids: List[str] = []

        async with self._lock:
            for aid in deduped:
                try:
                    acct_id = validate_account_id(aid)
                except ValueError as exc:
                    results.append({"account_id": aid, "success": False, "error": str(exc)})
                    continue
                rec = self._accounts.pop(acct_id, None)
                if rec is None:
                    results.append({"account_id": aid, "success": False, "error": repr(acct_id)})
                    continue
                prev_qlock = self._quota_locks.pop(acct_id, None)
                prev_cd = self._cooldown_until.pop(acct_id, None)
                prev_cd_at = self._cooldown_set_at.pop(acct_id, None)
                self._active_login_flows.pop(acct_id, None)
                self._bump_state_epoch_locked(acct_id)
                my_rev = self._bump_record_rev_locked(acct_id)
                rollback_deleted.append((acct_id, my_rev, rec, prev_qlock, prev_cd, prev_cd_at))
                is_default = rec.is_default_slot or acct_id == DEFAULT_ACCOUNT_ID
                teardown_ids.append(acct_id)
                for p in self._collect_pools_to_close_locked(acct_id, rec):
                    detached_pairs.append((acct_id, p))
                    if id(p) not in seen_pools:
                        seen_pools.add(id(p))
                        pools_to_close.append(p)
                if not is_default:
                    non_default_ids.append(acct_id)
                succeeded += 1
                results.append({"account_id": acct_id, "success": True})
            if succeeded > 0:
                self._mark_registry_dirty_locked()

        if succeeded > 0:
            try:
                await self._persist_registry_async(force=True, raise_on_error=True)
            except OSError:
                orphan_pools: List[AcpProcessPool] = []
                async with self._lock:
                    restored_ids: Set[str] = set()
                    for aid, item_rev, rec, prev_qlock, prev_cd, prev_cd_at in rollback_deleted:
                        if self._record_revs.get(aid) == item_rev and aid not in self._accounts:
                            self._accounts[aid] = rec
                            if prev_qlock is not None:
                                self._quota_locks[aid] = prev_qlock
                            if prev_cd is not None:
                                self._cooldown_until[aid] = prev_cd
                            if prev_cd_at is not None:
                                self._cooldown_set_at[aid] = prev_cd_at
                            self._bump_record_rev_locked(aid)
                            restored_ids.add(aid)
                    self._restore_pools_or_collect_orphans_locked(
                        detached_pairs,
                        orphan_pools,
                        allowed_ids=restored_ids,
                    )
                await self._close_pools_best_effort(orphan_pools)
                raise

        if non_default_ids:
            async with self._lock:
                for acct_id in non_default_ids:
                    if acct_id not in self._accounts:
                        d_path, detached = self._detach_account_dir_safe_locked(acct_id)
                        dirs_to_cleanup.append((acct_id, d_path, detached))

        if teardown_ids and self._on_account_teardown is not None:
            await asyncio.gather(
                *(self._on_account_teardown(aid) for aid in teardown_ids),
                return_exceptions=True,
            )
        if pools_to_close:
            await asyncio.gather(
                *(p.close_all(retire=(p is not self._default_pool)) for p in pools_to_close),
                return_exceptions=True,
            )
        if dirs_to_cleanup:
            await asyncio.gather(
                *(self._cleanup_detached_dir(aid, d_path, det) for aid, d_path, det in dirs_to_cleanup),
                return_exceptions=True,
            )
        return {"total": len(results), "succeeded": succeeded, "failed": len(results) - succeeded, "items": results}

    async def quota_health_distribution(self) -> Dict[str, Any]:
        """Compute AGW-style quota exhaustion/reset-window distribution across cached account snapshots."""
        from datetime import datetime, timezone

        now_utc = datetime.now(timezone.utc)
        lt_1h = 0
        h1_to_5h = 0
        gt_5h = 0
        rows_by_group: Dict[str, Dict[str, Any]] = {}
        error_accounts = 0

        async with self._lock:
            snapshots: List[Optional[Dict[str, Any]]] = []
            if self._accounts:
                for rec in self._accounts.values():
                    if not rec.enabled:
                        continue
                    if rec.last_error or rec.status == "error":
                        error_accounts += 1
                    snapshots.append(rec.quota_snapshot)
            elif self._unmanaged_quota is not None:
                snapshots.append(self._unmanaged_quota)

        for snap in snapshots:
            if not isinstance(snap, Mapping) or not snap.get("success"):
                continue

            raw_groups = snap.get("groups")
            groups_list = raw_groups if isinstance(raw_groups, list) else []

            candidates: List[Tuple[str, float, str]] = []
            covered_families: set[str] = set()
            for g in groups_list:
                if not isinstance(g, Mapping):
                    continue
                g_name = str(g.get("displayName") or "Model Group")
                raw_buckets = g.get("buckets")
                if not isinstance(raw_buckets, list) or not raw_buckets:
                    continue
                group_added = False
                for b in raw_buckets:
                    if not isinstance(b, Mapping):
                        continue
                    w = str(b.get("window") or "")
                    raw_frac = b.get("remainingFraction")
                    if raw_frac is None or isinstance(raw_frac, bool):
                        continue
                    frac = _safe_float(raw_frac)
                    rt = str(b.get("resetTime") or "")
                    candidates.append((f"{g_name} ({w})" if w else g_name, frac, rt))
                    group_added = True
                if group_added:
                    low_name = g_name.lower()
                    if "claude" in low_name:
                        covered_families.add("claude")
                    if "gpt" in low_name or "openai" in low_name:
                        covered_families.add("gpt")
                    if "gemini" in low_name:
                        has_pro = "pro" in low_name
                        has_flash = "flash" in low_name
                        if has_pro:
                            covered_families.update({"gemini-pro", "gemini_pro"})
                        if has_flash:
                            covered_families.update({"gemini-flash", "gemini_flash"})
                        if not has_pro and not has_flash:
                            covered_families.update({"gemini", "gemini-pro", "gemini-flash", "gemini_pro", "gemini_flash"})

            raw_mgs = snap.get("model_groups")
            if isinstance(raw_mgs, list):
                for mg in raw_mgs:
                    if not isinstance(mg, Mapping):
                        continue
                    g_key = str(mg.get("groupKey") or "").lower()
                    if g_key in covered_families:
                        continue
                    g_name = str(mg.get("displayName") or g_key or "Model")
                    raw_frac = mg.get("remainingFraction")
                    if raw_frac is None or isinstance(raw_frac, bool):
                        continue
                    frac = _safe_float(raw_frac)
                    rt = str(mg.get("resetTime") or "")
                    candidates.append((g_name, frac, rt))

            for label, frac, rt in candidates:
                if frac >= 0.05:
                    continue
                reset_dt = parse_rfc3339_utc(rt)
                rem_sec = (reset_dt - now_utc).total_seconds() if reset_dt is not None else 0.0
                if rem_sec <= 0:
                    continue
                row = rows_by_group.setdefault(label, {"group": label, "lt_1h": 0, "h1_to_5h": 0, "gt_5h": 0})
                if rem_sec < 3600:
                    lt_1h += 1
                    row["lt_1h"] += 1
                elif rem_sec <= 18000:
                    h1_to_5h += 1
                    row["h1_to_5h"] += 1
                else:
                    gt_5h += 1
                    row["gt_5h"] += 1

        total_limited = lt_1h + h1_to_5h + gt_5h
        return {
            "lt_1h": lt_1h,
            "h1_to_5h": h1_to_5h,
            "gt_5h": gt_5h,
            "total_limited": total_limited,
            "error_accounts": error_accounts,
            "rows": sorted(rows_by_group.values(), key=lambda r: -(r["lt_1h"] + r["h1_to_5h"] + r["gt_5h"])),
        }

    def ready_account_ids_snapshot(self) -> Optional[Set[str]]:
        """Return IDs of enabled and ready accounts when multi-account entries exist, else None."""
        if not self._accounts:
            return None
        return {
            aid
            for aid, rec in self._accounts.items()
            if rec.enabled and rec.status == "ready"
        }

    def status_snapshot(self) -> Dict[str, Any]:
        total = len(self._accounts)
        ready = sum(1 for r in self._accounts.values() if r.enabled and r.status == "ready")
        disabled = sum(1 for r in self._accounts.values() if not r.enabled)
        pending = sum(1 for r in self._accounts.values() if r.enabled and r.status == "pending_login")
        live_pools = sum(
            1
            for p in self._pools.values()
            if (p._chat_proc and p._chat_proc.alive) or (p._tool_proc and p._tool_proc.alive)
        )
        default_snap = self._default_pool.status_snapshot()
        t_req = sum(r.total_requests for r in self._accounts.values()) + self._unmanaged_usage["requests"]
        t_err = sum(r.total_errors for r in self._accounts.values()) + self._unmanaged_usage["errors"]
        t_in = sum(r.total_input_tokens for r in self._accounts.values()) + self._unmanaged_usage["input_tokens"]
        t_cr = sum(r.total_cached_read_tokens for r in self._accounts.values()) + self._unmanaged_usage["cached_read_tokens"]
        t_cw = sum(r.total_cached_write_tokens for r in self._accounts.values()) + self._unmanaged_usage["cached_write_tokens"]
        t_out = sum(r.total_output_tokens for r in self._accounts.values()) + self._unmanaged_usage["output_tokens"]
        t_th = sum(r.total_thought_tokens for r in self._accounts.values()) + self._unmanaged_usage["thought_tokens"]
        t_prompt = t_in + t_cr + t_cw
        now_m = time.monotonic()
        active_cooldowns = {
            aid: round(until - now_m, 1)
            for aid, until in self._cooldown_until.items()
            if until > now_m
        }
        return {
            "mode": "multi_account" if total > 0 else "default_single",
            "total": total,
            "ready": ready,
            "disabled": disabled,
            "pending_login": pending,
            "cooldown_count": len(active_cooldowns),
            "cooldown_accounts": active_cooldowns,
            "live_managed_pools": live_pools,
            "default_pool": default_snap,
            "usage_totals": {
                "requests": t_req,
                "errors": t_err,
                "prompt_tokens": t_prompt,
                "input_tokens": t_in,
                "cached_read_tokens": t_cr,
                "cached_write_tokens": t_cw,
                "output_tokens": t_out,
                "thought_tokens": t_th,
                "total_tokens": t_prompt + t_out,
            },
        }

    async def close_all(self) -> None:
        flush_task = self._registry_flush_task
        if flush_task is not None and not flush_task.done():
            flush_task.cancel()
            try:
                await flush_task
            except (asyncio.CancelledError, Exception):
                pass
        await self.flush_registry()
        async with self._lock:
            pools = list(self._pools.values())
            self._pools.clear()
        coros = [pool.close_all(retire=True) for pool in pools]
        coros.append(self._default_pool.close_all())
        await asyncio.gather(*coros, return_exceptions=True)
        await self.flush_registry()
