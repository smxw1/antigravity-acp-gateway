"""Runtime-switchable session reuse, resident keepalive, compaction, and account-stickiness policy store."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import pathlib
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

log = logging.getLogger("agw_acp.session_policy")

VALID_SESSION_REUSE_MODES = frozenset({"off", "memory", "resume", "hybrid"})
VALID_ACCOUNT_STICKY_MODES = frozenset({"off", "prefer", "strict"})
VALID_SESSION_PROFILE_NAMES = frozenset({"standard", "hybrid", "pinned", "custom"})

_BEHAVIORAL_FIELDS = (
    "session_reuse",
    "idle_session_ttl",
    "resume_session_ttl",
    "tool_wait_timeout",
    "account_sticky_mode",
    "account_sticky_ttl",
    "max_idle_sessions",
    "min_available_memory_mib",
    "allow_thought_inplace_switch",
    "persist_session_index",
    "retire_on_compaction",
)
_ALLOWED_KEYS = frozenset({"profile", *_BEHAVIORAL_FIELDS})

_BOOL_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE_STRS = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class SessionPolicySettings:
    """Immutable snapshot of session caching, pinning, and resident lifecycle settings."""

    profile: str = "hybrid"  # "standard" | "hybrid" | "pinned" | "custom"
    session_reuse: str = "hybrid"  # "off" | "memory" | "resume" | "hybrid"
    idle_session_ttl: float = 180.0  # 0 = never expire IDLE sessions by wall-clock timer
    resume_session_ttl: float = 86400.0
    tool_wait_timeout: float = 300.0  # 0 = disable SUSPENDED_TOOL expiry timer
    account_sticky_mode: str = "prefer"  # "off" | "prefer" | "strict"
    account_sticky_ttl: float = 86400.0
    max_idle_sessions: int = 0  # 0 = share GatewayConfig.max_sessions
    min_available_memory_mib: int = 512  # 0 = disable Linux MemAvailable soft demotion
    allow_thought_inplace_switch: bool = True
    persist_session_index: bool = True
    retire_on_compaction: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


SESSION_POLICY_PRESETS: Dict[str, SessionPolicySettings] = {
    "standard": SessionPolicySettings(
        profile="standard",
        session_reuse="memory",
        idle_session_ttl=180.0,
        resume_session_ttl=1800.0,
        tool_wait_timeout=60.0,
        account_sticky_mode="off",
        account_sticky_ttl=0.0,
        max_idle_sessions=0,
        min_available_memory_mib=0,
        allow_thought_inplace_switch=False,
        persist_session_index=False,
        retire_on_compaction=False,
    ),
    "hybrid": SessionPolicySettings(
        profile="hybrid",
        session_reuse="hybrid",
        idle_session_ttl=180.0,
        resume_session_ttl=86400.0,
        tool_wait_timeout=300.0,
        account_sticky_mode="prefer",
        account_sticky_ttl=86400.0,
        max_idle_sessions=0,
        min_available_memory_mib=512,
        allow_thought_inplace_switch=True,
        persist_session_index=True,
        retire_on_compaction=True,
    ),
    "pinned": SessionPolicySettings(
        profile="pinned",
        session_reuse="hybrid",
        idle_session_ttl=0.0,
        resume_session_ttl=86400.0,
        tool_wait_timeout=0.0,
        account_sticky_mode="prefer",
        account_sticky_ttl=86400.0,
        max_idle_sessions=0,
        min_available_memory_mib=512,
        allow_thought_inplace_switch=True,
        persist_session_index=True,
        retire_on_compaction=True,
    ),
}


def infer_session_profile(settings: SessionPolicySettings) -> str:
    """Return matching built-in preset name when all behavioral fields match exactly, else 'custom'."""
    for name, preset in SESSION_POLICY_PRESETS.items():
        if all(getattr(settings, f) == getattr(preset, f) for f in _BEHAVIORAL_FIELDS):
            return name
    return "custom"


def _parse_bool_field(name: str, val: Any, fallback: bool, *, strict: bool) -> bool:
    if isinstance(val, bool):
        return val
    if strict:
        raise ValueError(f"字段 {name} 必须是布尔值")
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _BOOL_TRUE_STRS:
            return True
        if low in _BOOL_FALSE_STRS:
            return False
    return fallback


def _parse_float_field(
    name: str,
    val: Any,
    fallback: float,
    *,
    minimum: float,
    maximum: float,
    strict: bool,
) -> float:
    if isinstance(val, bool):
        if strict:
            raise ValueError(f"字段 {name} 必须是数字")
        return fallback
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        if strict:
            raise ValueError(f"字段 {name} 必须是有效数字") from exc
        return fallback
    if not math.isfinite(num):
        if strict:
            raise ValueError(f"字段 {name} 必须是有限数字")
        return fallback
    if num < minimum or num > maximum:
        if strict:
            raise ValueError(f"字段 {name} 超出允许范围 [{minimum:g}, {maximum:g}]")
        return max(minimum, min(maximum, num))
    return num


def _parse_int_field(
    name: str,
    val: Any,
    fallback: int,
    *,
    minimum: int,
    maximum: int,
    strict: bool,
) -> int:
    if isinstance(val, bool):
        if strict:
            raise ValueError(f"字段 {name} 必须是整数")
        return fallback
    if isinstance(val, float):
        if strict and (not math.isfinite(val) or not val.is_integer()):
            raise ValueError(f"字段 {name} 必须是整数")
    try:
        if isinstance(val, str):
            num = int(val.strip())
        elif isinstance(val, int):
            num = val
        elif isinstance(val, float) and math.isfinite(val):
            num = int(val)
        else:
            raise ValueError("not an int")
    except (TypeError, ValueError, OverflowError) as exc:
        if strict:
            raise ValueError(f"字段 {name} 必须是整数") from exc
        return fallback
    if num < minimum or num > maximum:
        if strict:
            raise ValueError(f"字段 {name} 超出允许范围 [{minimum}, {maximum}]")
        return max(minimum, min(maximum, num))
    return num


def _parse_enum_field(
    name: str,
    val: Any,
    allowed: frozenset[str],
    fallback: str,
    *,
    strict: bool,
) -> str:
    if not isinstance(val, str):
        if strict:
            raise ValueError(f"字段 {name} 必须是字符串")
        return fallback
    cleaned = val.strip().lower()
    if cleaned not in allowed:
        if strict:
            opts = ", ".join(sorted(allowed))
            raise ValueError(f"字段 {name} 无效: {val!r}（可选: {opts}）")
        return fallback
    return cleaned


def normalize_session_policy(
    base: SessionPolicySettings,
    raw: Any,
    *,
    strict: bool = False,
) -> SessionPolicySettings:
    """Validate and merge a partial policy dict onto `base` (expanding `profile` preset first when given)."""
    if not isinstance(raw, Mapping):
        if strict:
            raise ValueError("会话策略配置必须是 JSON 对象")
        return base
    if strict:
        unknown = sorted(str(k) for k in raw.keys() if k not in _ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"不支持的会话策略字段: {', '.join(unknown)}")

    seed = base
    if "profile" in raw:
        if raw["profile"] is None:
            if strict:
                raise ValueError("字段 profile 必须是字符串")
        else:
            req_profile = _parse_enum_field(
                "profile", raw["profile"], VALID_SESSION_PROFILE_NAMES, base.profile, strict=strict
            )
            if req_profile in SESSION_POLICY_PRESETS:
                seed = SESSION_POLICY_PRESETS[req_profile]

    session_reuse = (
        _parse_enum_field("session_reuse", raw["session_reuse"], VALID_SESSION_REUSE_MODES, seed.session_reuse, strict=strict)
        if "session_reuse" in raw
        else seed.session_reuse
    )
    idle_session_ttl = (
        _parse_float_field("idle_session_ttl", raw["idle_session_ttl"], seed.idle_session_ttl, minimum=0.0, maximum=604800.0, strict=strict)
        if "idle_session_ttl" in raw
        else seed.idle_session_ttl
    )
    resume_session_ttl = (
        _parse_float_field("resume_session_ttl", raw["resume_session_ttl"], seed.resume_session_ttl, minimum=0.0, maximum=2592000.0, strict=strict)
        if "resume_session_ttl" in raw
        else seed.resume_session_ttl
    )
    tool_wait_timeout = (
        _parse_float_field("tool_wait_timeout", raw["tool_wait_timeout"], seed.tool_wait_timeout, minimum=0.0, maximum=86400.0, strict=strict)
        if "tool_wait_timeout" in raw
        else seed.tool_wait_timeout
    )
    account_sticky_mode = (
        _parse_enum_field(
            "account_sticky_mode",
            raw["account_sticky_mode"],
            VALID_ACCOUNT_STICKY_MODES,
            seed.account_sticky_mode,
            strict=strict,
        )
        if "account_sticky_mode" in raw
        else seed.account_sticky_mode
    )
    account_sticky_ttl = (
        _parse_float_field("account_sticky_ttl", raw["account_sticky_ttl"], seed.account_sticky_ttl, minimum=0.0, maximum=2592000.0, strict=strict)
        if "account_sticky_ttl" in raw
        else seed.account_sticky_ttl
    )
    max_idle_sessions = (
        _parse_int_field("max_idle_sessions", raw["max_idle_sessions"], seed.max_idle_sessions, minimum=0, maximum=10000, strict=strict)
        if "max_idle_sessions" in raw
        else seed.max_idle_sessions
    )
    min_available_memory_mib = (
        _parse_int_field(
            "min_available_memory_mib",
            raw["min_available_memory_mib"],
            seed.min_available_memory_mib,
            minimum=0,
            maximum=1048576,
            strict=strict,
        )
        if "min_available_memory_mib" in raw
        else seed.min_available_memory_mib
    )
    allow_thought_inplace_switch = (
        _parse_bool_field(
            "allow_thought_inplace_switch",
            raw["allow_thought_inplace_switch"],
            seed.allow_thought_inplace_switch,
            strict=strict,
        )
        if "allow_thought_inplace_switch" in raw
        else seed.allow_thought_inplace_switch
    )
    persist_session_index = (
        _parse_bool_field(
            "persist_session_index",
            raw["persist_session_index"],
            seed.persist_session_index,
            strict=strict,
        )
        if "persist_session_index" in raw
        else seed.persist_session_index
    )
    retire_on_compaction = (
        _parse_bool_field(
            "retire_on_compaction",
            raw["retire_on_compaction"],
            seed.retire_on_compaction,
            strict=strict,
        )
        if "retire_on_compaction" in raw
        else seed.retire_on_compaction
    )

    merged = SessionPolicySettings(
        profile="custom",
        session_reuse=session_reuse,
        idle_session_ttl=idle_session_ttl,
        resume_session_ttl=resume_session_ttl,
        tool_wait_timeout=tool_wait_timeout,
        account_sticky_mode=account_sticky_mode,
        account_sticky_ttl=account_sticky_ttl,
        max_idle_sessions=max_idle_sessions,
        min_available_memory_mib=min_available_memory_mib,
        allow_thought_inplace_switch=allow_thought_inplace_switch,
        persist_session_index=persist_session_index,
        retire_on_compaction=retire_on_compaction,
    )
    return dataclasses.replace(merged, profile=infer_session_profile(merged))


def session_policy_from_config(config: Any) -> SessionPolicySettings:
    """Construct baseline SessionPolicySettings from a GatewayConfig instance."""
    raw = SessionPolicySettings(
        profile="custom",
        session_reuse=str(getattr(config, "session_reuse", "hybrid") or "hybrid").strip().lower(),
        idle_session_ttl=float(getattr(config, "idle_session_ttl", 180.0)),
        resume_session_ttl=float(getattr(config, "resume_session_ttl", 86400.0)),
        tool_wait_timeout=float(getattr(config, "tool_wait_timeout", 300.0)),
        account_sticky_mode=str(getattr(config, "account_sticky_mode", "prefer") or "prefer").strip().lower(),
        account_sticky_ttl=float(getattr(config, "account_sticky_ttl", 86400.0)),
        max_idle_sessions=int(getattr(config, "max_idle_sessions", 0)),
        min_available_memory_mib=int(getattr(config, "min_available_memory_mib", 512)),
        allow_thought_inplace_switch=bool(getattr(config, "allow_thought_inplace_switch", True)),
        persist_session_index=bool(getattr(config, "persist_session_index", True)),
        retire_on_compaction=bool(getattr(config, "retire_on_compaction", True)),
    )
    return normalize_session_policy(SESSION_POLICY_PRESETS["hybrid"], raw.to_dict(), strict=False)


def prompt_settings_digest(settings: Any) -> str:
    """Return a short non-reversible SHA-256 digest of PromptProtectionSettings (zero plaintext on disk)."""
    if settings is None:
        return ""
    try:
        payload = dataclasses.asdict(settings) if dataclasses.is_dataclass(settings) else dict(settings)
    except (TypeError, ValueError):
        payload = {"repr": str(settings)}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class SessionPolicyStore:
    """Thread-safe hot-reloadable persistence store for session policy overrides (`session_settings.json`)."""

    def __init__(self, defaults: SessionPolicySettings, *, file_path: Optional[pathlib.Path] = None):
        norm_def = dataclasses.replace(defaults, profile=infer_session_profile(defaults))
        self._defaults = norm_def
        self._current = norm_def
        self._file_path = file_path
        self._has_override = False
        self._lock = threading.RLock()
        if file_path is not None and file_path.is_file():
            self._load_sync(file_path)

    def _load_sync(self, path: pathlib.Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._current = normalize_session_policy(self._defaults, raw, strict=False)
                self._has_override = True
        except Exception as exc:
            log.warning("Ignoring corrupt session policy override file %s: %s", path, exc)

    @property
    def has_override(self) -> bool:
        with self._lock:
            return self._has_override

    def get(self) -> SessionPolicySettings:
        with self._lock:
            return self._current

    def defaults(self) -> SessionPolicySettings:
        return self._defaults

    def describe(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "settings": self._current.to_dict(),
                "defaults": self._defaults.to_dict(),
                "has_override": self._has_override,
                "presets": {k: v.to_dict() for k, v in SESSION_POLICY_PRESETS.items()},
            }

    def update(self, patch: Mapping[str, Any]) -> SessionPolicySettings:
        with self._lock:
            updated = normalize_session_policy(self._current, patch, strict=True)
            if self._file_path is not None:
                self._write_atomic_sync(self._file_path, updated.to_dict())
            self._current = updated
            self._has_override = True
            return updated

    def reset(self) -> SessionPolicySettings:
        with self._lock:
            if self._file_path is not None and self._file_path.exists():
                self._file_path.unlink()
            self._current = self._defaults
            self._has_override = False
            return self._current

    @staticmethod
    def _write_atomic_sync(path: pathlib.Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".session_settings-", suffix=".tmp", dir=str(path.parent))
        tmp_path = pathlib.Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
