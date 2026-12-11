"""Session lifecycle, multi-turn prefix reuse, and Suspended-MCP-Future orchestration."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import logging
import math
import os
import pathlib
import re
import tempfile
import time
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Set, Tuple

import anyio

from .account_manager import AccountManager, DEFAULT_ACCOUNT_ID, is_account_disabled_error_text
from .acp_process import AcpProcess, AcpProcessError, AcpProcessPool, NotifyDeque
from .config import GatewayConfig, compute_recommended_max_sessions
from .session_policy import (
    SessionPolicySettings,
    SessionPolicyStore,
    prompt_settings_digest,
    session_policy_from_config,
)
from .prompt_sanitizer import (
    PromptProtectionSettings,
    PromptSettingsStore,
    SanitizeStats,
    sanitize_canonical_request,
    sanitize_runtime_text,
    sanitize_trailing_addendum_text,
)
from .translators import (
    MCP_INLINE_TOOL_RESULT_MAX_BYTES,
    MCP_INLINE_TOOL_RESULT_MAX_CHARS,
    USER_TAIL_OFFLOAD_BYTES,
    CanonicalMessage,
    CanonicalRequest,
    ToolCallRecord,
    ToolDef,
    ToolNameMapper,
    ToolResultItem,
    UsageStats,
    build_acp_prompt_blocks,
    build_system_prompt_append,
    estimate_request_prompt_tokens,
    estimate_tokens_from_text,
)
from .virtual_mcp import (
    PendingToolCall,
    RegisteredMcpRoute,
    ToolCallCancelledError,
    ToolCallResolution,
    VirtualMCPServer,
)

log = logging.getLogger("agw_acp.session")


@dataclass(frozen=True)
class TurnEvent:
    """Unified streaming event emitted to OpenAI/Anthropic HTTP adapters."""

    kind: str  # "thought" | "text" | "tool_calls" | "done" | "error"
    text: str = ""
    tool_calls: Tuple[ToolCallRecord, ...] = ()
    usage: Optional[UsageStats] = None
    stop_reason: str = "end_turn"
    error: str = ""
    session_id: str = ""


_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_TRANSCRIPT_CHUNK_BYTES = 256 * 1024  # 256 KB streaming read chunks
_MAX_TRANSCRIPT_SCAN_BYTES = 64 * 1024 * 1024  # 64 MB scan budget per incremental read (handles 400K-ctx turns)


def _clone_usage(u: UsageStats) -> UsageStats:
    return UsageStats(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cached_read_tokens=u.cached_read_tokens,
        cached_write_tokens=u.cached_write_tokens,
        thought_tokens=u.thought_tokens,
        peak_prompt_tokens=u.peak_prompt_tokens,
    )


def _usage_has_tokens(u: UsageStats) -> bool:
    return u.total_prompt_tokens > 0 or u.total_completion_tokens > 0


def _reconcile_fallback_in_place(delta: UsageStats, fallback: UsageStats) -> UsageStats:
    """Deduct any prior unverified fallback estimate from an authoritative delta, mutating `fallback` in place."""
    if not _usage_has_tokens(fallback):
        return _clone_usage(delta)

    fb_in = max(0, fallback.input_tokens)
    fb_cr = max(0, fallback.cached_read_tokens)
    fb_cw = max(0, fallback.cached_write_tokens)
    fb_out = max(0, fallback.output_tokens)
    fb_th = max(0, fallback.thought_tokens)

    m_in = min(delta.input_tokens, fb_in)
    d_in = delta.input_tokens - m_in
    fb_in -= m_in

    m_cr = min(delta.cached_read_tokens, fb_cr)
    d_cr = delta.cached_read_tokens - m_cr
    fb_cr -= m_cr

    m_cw = min(delta.cached_write_tokens, fb_cw)
    d_cw = delta.cached_write_tokens - m_cw
    fb_cw -= m_cw

    # Fallback estimates place all prompt tokens into `input_tokens`; spill remainder against cached buckets.
    s_cr = min(d_cr, fb_in)
    d_cr -= s_cr
    fb_in -= s_cr

    s_cw = min(d_cw, fb_in)
    d_cw -= s_cw
    fb_in -= s_cw

    m_out = min(delta.output_tokens, fb_out)
    d_out = delta.output_tokens - m_out
    fb_out -= m_out

    m_th = min(delta.thought_tokens, fb_th)
    d_th = delta.thought_tokens - m_th
    fb_th -= m_th
    if delta.output_tokens >= delta.thought_tokens:
        d_th = min(d_th, d_out)

    fallback.input_tokens = fb_in
    fallback.cached_read_tokens = fb_cr
    fallback.cached_write_tokens = fb_cw
    fallback.output_tokens = fb_out
    fallback.thought_tokens = fb_th
    return UsageStats(
        input_tokens=d_in,
        output_tokens=d_out,
        cached_read_tokens=d_cr,
        cached_write_tokens=d_cw,
        thought_tokens=d_th,
        peak_prompt_tokens=delta.peak_prompt_tokens,
    )


def _subtract_usage_clamped(total: UsageStats, reported: UsageStats) -> UsageStats:
    """Return non-negative remaining usage delta so multi-round tool turns never double-bill.

    When an earlier fallback estimate placed all prompt tokens into `reported.input_tokens`
    (with `cached_read_tokens=0`), spill any excess `reported.input_tokens - total.input_tokens`
    into `cached_read_tokens` and then `cached_write_tokens` so total prompt tokens never double-count.
    """
    rem_in = total.input_tokens - reported.input_tokens
    spill = 0
    if rem_in < 0:
        spill = -rem_in
        rem_in = 0

    rem_cr = total.cached_read_tokens - reported.cached_read_tokens - spill
    spill_cw = 0
    if rem_cr < 0:
        spill_cw = -rem_cr
        rem_cr = 0

    rem_cw = max(0, total.cached_write_tokens - reported.cached_write_tokens - spill_cw)
    rem_out = max(0, total.output_tokens - reported.output_tokens)
    rem_th = max(0, total.thought_tokens - reported.thought_tokens)
    if total.output_tokens >= total.thought_tokens:
        rem_th = min(rem_th, rem_out)
    return UsageStats(
        input_tokens=rem_in,
        output_tokens=rem_out,
        cached_read_tokens=rem_cr,
        cached_write_tokens=rem_cw,
        thought_tokens=rem_th,
        peak_prompt_tokens=total.peak_prompt_tokens,
    )


@dataclass
class _TranscriptScanResult:
    all_usage: UsageStats
    ok_usage: UsageStats
    planner_error_steps: int
    planner_steps: int
    error_message_steps: int
    rate_limit_error_steps: int
    last_error_message: str
    trailing_error_message_steps: int
    trailing_rate_limit_error_steps: int
    trailing_last_error_message: str
    max_step_index: int
    new_byte_offset: int


_HTTP_429_WORD_RE = re.compile(r"(?:^|[^0-9])429(?:[^0-9]|$)")

_AGY_ERROR_PREFIXES = (
    "error:",
    "agent execution terminated",
    "api error (attempt",
    "resource_exhausted",
    "resourceexhausted",
    "this service has been disabled",
    "your account has been disabled",
    "account has been suspended",
)

_WARN_BANNER_ERROR_PREFIXES = (
    "this service has been disabled",
    "your account has been disabled",
    "account has been suspended",
    "error:",
    "api error",
)


def classify_upstream_error_code(err_text: str) -> int:
    if is_account_disabled_error_text(err_text):
        return 403
    low = (err_text or "").lower()
    if _HTTP_429_WORD_RE.search(low):
        return 429
    if any(
        tok in low
        for tok in (
            "resourceexhausted",
            "resource_exhausted",
            "too many requests",
            "rate limit",
            "check quota",
            "quota exhausted",
        )
    ):
        return 429
    return 502


_classify_upstream_error_code = classify_upstream_error_code


def _looks_like_agy_fatal_error_text(text: str) -> bool:
    """Detect agy acp's silent fatal-error termination text (only applied when round usage & PLANNER_RESPONSE are empty)."""
    if is_account_disabled_error_text(text):
        return True
    low = (text or "").strip().lower()
    if not low or len(low) > 600:
        return False
    if "agent execution terminated due to error" in low:
        return True
    if ("resource_exhausted" in low or "resourceexhausted" in low) and (
        bool(_HTTP_429_WORD_RE.search(low))
        or "error" in low
        or "quota" in low
        or "code" in low
    ):
        return True
    if "resource has been exhausted (e.g. check quota)" in low:
        return True
    if low.startswith("api error (attempt ") and (
        bool(_HTTP_429_WORD_RE.search(low)) or "transport error" in low or "error:" in low
    ):
        return True
    return False


def _could_be_agy_fatal_error_buffer(buf: str) -> bool:
    """True when initial buffered text (<= 600 chars) matches a fatal error or is a short prefix of an agy error banner."""
    low = (buf or "").lstrip().lower()
    if not low or len(low) > 600:
        return False
    if _looks_like_agy_fatal_error_text(low):
        return True
    if low.startswith("⚠"):
        after_warn = low.lstrip("⚠\ufe0f \t\r\n")
        if not after_warn:
            return True
        if len(after_warn) <= 120:
            for pfx in _WARN_BANNER_ERROR_PREFIXES:
                if after_warn.startswith(pfx) or pfx.startswith(after_warn):
                    return True
        return False
    if len(low) <= 120:
        for pfx in _AGY_ERROR_PREFIXES:
            if low.startswith(pfx) or pfx.startswith(low):
                return True
    return False


def _scan_transcript_steps(
    gemini_dir: Optional[pathlib.Path],
    session_id: str,
    *,
    after_step_index: int = -1,
    byte_offset: int = 0,
) -> _TranscriptScanResult:
    """Incrementally scan PLANNER_RESPONSE and ERROR_MESSAGE rows from agy's compact transcript.jsonl."""
    if gemini_dir is None or not session_id or not _SAFE_SESSION_ID_RE.match(session_id):
        return _TranscriptScanResult(UsageStats(), UsageStats(), 0, 0, 0, 0, "", 0, 0, "", after_step_index, byte_offset)
    path = gemini_dir / "antigravity-cli" / "brain" / session_id / ".system_generated" / "logs" / "transcript.jsonl"
    try:
        if path.is_symlink() or not path.is_file():
            return _TranscriptScanResult(UsageStats(), UsageStats(), 0, 0, 0, 0, "", 0, 0, "", after_step_index, byte_offset)
        file_size = path.stat().st_size
    except OSError:
        return _TranscriptScanResult(UsageStats(), UsageStats(), 0, 0, 0, 0, "", 0, 0, "", after_step_index, byte_offset)

    start_off = byte_offset if 0 <= byte_offset <= file_size else 0
    if start_off >= file_size:
        return _TranscriptScanResult(UsageStats(), UsageStats(), 0, 0, 0, 0, "", 0, 0, "", after_step_index, start_off)

    all_total = UsageStats()
    ok_total = UsageStats()
    planner_error_steps = 0
    planner_steps = 0
    error_message_steps = 0
    rate_limit_error_steps = 0
    last_error_message = ""
    trailing_error_message_steps = 0
    trailing_rate_limit_error_steps = 0
    trailing_last_error_message = ""
    max_idx = after_step_index
    new_off = start_off
    scanned = 0
    pending = bytearray()
    try:
        with path.open("rb") as fh:
            fh.seek(start_off)
            while scanned < _MAX_TRANSCRIPT_SCAN_BYTES:
                to_read = min(_TRANSCRIPT_CHUNK_BYTES, _MAX_TRANSCRIPT_SCAN_BYTES - scanned)
                buf = fh.read(to_read)
                if not buf:
                    break
                scanned += len(buf)
                pending.extend(buf)
                if b"\n" not in buf:
                    continue
                lines = bytes(pending).split(b"\n")
                pending = bytearray(lines.pop())
                for raw_line in lines:
                    new_off += len(raw_line) + 1
                    # Fast-path C byte scan skips decoding/parsing multi-MB USER_INPUT lines.
                    if b"PLANNER_RESPONSE" not in raw_line and b"ERROR_MESSAGE" not in raw_line:
                        continue
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    row_type = str(obj.get("type") or "")
                    if row_type not in ("PLANNER_RESPONSE", "ERROR_MESSAGE"):
                        continue
                    step_idx = obj.get("step_index")
                    if not isinstance(step_idx, int) or isinstance(step_idx, bool) or step_idx <= after_step_index:
                        continue
                    if step_idx > max_idx:
                        max_idx = step_idx
                    if row_type == "ERROR_MESSAGE":
                        error_message_steps += 1
                        trailing_error_message_steps += 1
                        err_s = str(obj.get("error") or obj.get("content") or "").strip()[:300]
                        if err_s:
                            last_error_message = err_s
                            trailing_last_error_message = err_s
                        if classify_upstream_error_code(err_s) == 429:
                            rate_limit_error_steps += 1
                            trailing_rate_limit_error_steps += 1
                        continue
                    planner_steps += 1
                    trailing_error_message_steps = 0
                    trailing_rate_limit_error_steps = 0
                    trailing_last_error_message = ""
                    u = UsageStats.from_acp_usage(obj)
                    if u.thought_tokens == 0:
                        raw_thinking = obj.get("thinking")
                        if isinstance(raw_thinking, str) and raw_thinking:
                            est_th = estimate_tokens_from_text(raw_thinking)
                            u.thought_tokens = min(u.total_completion_tokens, est_th) if u.total_completion_tokens > 0 else est_th
                    # Preserve per-step `output_tokens >= thought_tokens` additivity across multi-step sums.
                    if u.thought_tokens > u.output_tokens:
                        u.output_tokens = u.thought_tokens
                    step_prompt = u.total_prompt_tokens
                    all_total.input_tokens += u.input_tokens
                    all_total.output_tokens += u.output_tokens
                    all_total.cached_read_tokens += u.cached_read_tokens
                    all_total.cached_write_tokens += u.cached_write_tokens
                    all_total.thought_tokens += u.thought_tokens
                    if step_prompt > all_total.peak_prompt_tokens:
                        all_total.peak_prompt_tokens = step_prompt
                    if str(obj.get("status") or "").strip().upper() == "ERROR":
                        planner_error_steps += 1
                    else:
                        ok_total.input_tokens += u.input_tokens
                        ok_total.output_tokens += u.output_tokens
                        ok_total.cached_read_tokens += u.cached_read_tokens
                        ok_total.cached_write_tokens += u.cached_write_tokens
                        ok_total.thought_tokens += u.thought_tokens
                        if step_prompt > ok_total.peak_prompt_tokens:
                            ok_total.peak_prompt_tokens = step_prompt
    except OSError:
        return _TranscriptScanResult(UsageStats(), UsageStats(), 0, 0, 0, 0, "", 0, 0, "", after_step_index, start_off)
    # No-progress guard: if a single pathological line exceeded the 64 MB scan budget without `\n`,
    # advance `new_off` past the scanned chunk so subsequent turns do not re-scan the same 64 MB infinitely.
    if scanned >= _MAX_TRANSCRIPT_SCAN_BYTES and new_off == start_off:
        log.warning(
            "transcript.jsonl single line exceeded %d bytes without newline (session=%s, offset=%d); advancing cursor",
            _MAX_TRANSCRIPT_SCAN_BYTES,
            session_id[:8],
            start_off,
        )
        new_off = start_off + scanned
    return _TranscriptScanResult(
        all_usage=all_total,
        ok_usage=ok_total,
        planner_error_steps=planner_error_steps,
        planner_steps=planner_steps,
        error_message_steps=error_message_steps,
        rate_limit_error_steps=rate_limit_error_steps,
        last_error_message=last_error_message,
        trailing_error_message_steps=trailing_error_message_steps,
        trailing_rate_limit_error_steps=trailing_rate_limit_error_steps,
        trailing_last_error_message=trailing_last_error_message,
        max_step_index=max_idx,
        new_byte_offset=new_off,
    )


def _read_transcript_steps_detailed(
    gemini_dir: Optional[pathlib.Path],
    session_id: str,
    *,
    after_step_index: int = -1,
    byte_offset: int = 0,
) -> Tuple[UsageStats, UsageStats, int, int, int]:
    """Incrementally stream PLANNER_RESPONSE token counts from agy's compact transcript.jsonl.

    Returns `(all_usage, ok_usage, error_step_count, max_step_index, new_byte_offset)`.
    """
    res = _scan_transcript_steps(
        gemini_dir,
        session_id,
        after_step_index=after_step_index,
        byte_offset=byte_offset,
    )
    return res.all_usage, res.ok_usage, res.planner_error_steps, res.max_step_index, res.new_byte_offset


def _read_transcript_step_usage(
    gemini_dir: Optional[pathlib.Path],
    session_id: str,
    *,
    after_step_index: int = -1,
    byte_offset: int = 0,
) -> Tuple[UsageStats, int, int]:
    """Incrementally stream exact PLANNER_RESPONSE token counts from agy's compact transcript.jsonl."""
    all_total, _, _, max_idx, new_off = _read_transcript_steps_detailed(
        gemini_dir,
        session_id,
        after_step_index=after_step_index,
        byte_offset=byte_offset,
    )
    return all_total, max_idx, new_off


def _ensure_newapi_usage_invariants(
    usage: UsageStats,
    req: CanonicalRequest,
    *,
    emitted_text: str = "",
    emitted_thought: str = "",
    emitted_tool_calls: Sequence[ToolCallRecord] = (),
) -> UsageStats:
    """Enforce strict OpenAI/Anthropic/New-API token invariants so downstream relays never misbill or wipe caches.

    - Guarantees `completion_tokens > 0` whenever text, thinking, or tool_calls were actually emitted
      (New-API treats `completion_tokens == 0` as missing usage and falls back to text counting, wiping `cached_tokens`).
    - Populates `thought_tokens` (`reasoning_tokens`) from streamed thinking text when upstream omitted it,
      always clamped to `thought_tokens <= completion_tokens`.
    - Guarantees `total_prompt_tokens > 0` on non-empty requests with non-empty output.
    """
    out = _clone_usage(usage)
    has_emitted = bool(emitted_text or emitted_thought or emitted_tool_calls)
    if has_emitted and out.total_completion_tokens == 0:
        parts: List[str] = []
        if emitted_text:
            parts.append(emitted_text)
        if emitted_thought:
            parts.append(emitted_thought)
        for tc in emitted_tool_calls:
            parts.append(tc.name)
            parts.append(json.dumps(tc.arguments, ensure_ascii=False))
        est_comp = estimate_tokens_from_text("".join(parts))
        out.output_tokens = max(1, est_comp)
    if emitted_thought and out.thought_tokens == 0 and out.total_completion_tokens > 0:
        out.thought_tokens = min(out.total_completion_tokens, estimate_tokens_from_text(emitted_thought))
    if out.thought_tokens > out.total_completion_tokens:
        out.output_tokens = max(out.output_tokens, out.thought_tokens)
    if (
        out.total_prompt_tokens == 0
        and (has_emitted or out.total_completion_tokens > 0)
        and (req.messages or req.system_prompt)
    ):
        out.input_tokens = max(1, estimate_request_prompt_tokens(req))
    return out


@dataclass
class _SessionUsageMeta:
    gemini_dir: Optional[pathlib.Path]
    latest_usage: UsageStats = field(default_factory=UsageStats)
    unbilled_turn_usage: UsageStats = field(default_factory=UsageStats)
    unreconciled_fallback_usage: UsageStats = field(default_factory=UsageStats)
    reported_usage: UsageStats = field(default_factory=UsageStats)
    recovered_partial_usage: Optional[UsageStats] = None
    last_transcript_step_index: int = -1
    last_transcript_byte_offset: int = 0


@dataclass
class ActiveTurnState:
    """Tracks an in-flight ACP `session/prompt` RPC that may suspend across multiple tool rounds."""

    prompt_task: asyncio.Task[Dict[str, Any]]
    update_deque: NotifyDeque[Dict[str, Any]]
    tool_deque: NotifyDeque[PendingToolCall]
    latest_usage: UsageStats = field(default_factory=UsageStats)
    unbilled_turn_usage: UsageStats = field(default_factory=UsageStats)
    client_unbilled_usage: UsageStats = field(default_factory=UsageStats)
    rpc_reported_usage: UsageStats = field(default_factory=UsageStats)
    unreconciled_fallback_usage: UsageStats = field(default_factory=UsageStats)
    client_unreconciled_fallback_usage: UsageStats = field(default_factory=UsageStats)
    reported_usage: UsageStats = field(default_factory=UsageStats)


@dataclass(frozen=True)
class _StickyAccountBinding:
    """Zero-plaintext tenant-scoped mapping from conversation root key to its pinned account."""

    account_id: str
    explicit: bool
    last_session_id: str
    last_msg_count: int
    last_text_chars: int
    last_has_tools: bool
    last_system_hash: str
    api_token_id: str = ""
    updated_at_wall: float = field(default_factory=time.time)


@dataclass(frozen=True)
class _ResumableSessionRef:
    """Zero-RAM disk reference for cross-process `session/resume` reuse mode."""

    session_id: str
    account_id: str
    model: str
    thought_level: Optional[str]
    requested_thought_level: Optional[str]
    has_tools: bool
    tools_fingerprint: str
    tool_choice_mode: str
    tool_choice_name: str
    last_transcript_step_index: int
    last_transcript_byte_offset: int
    prompt_settings: Optional[PromptProtectionSettings] = None
    prompt_settings_digest: str = ""
    api_token_id: str = ""
    conv_root_key: str = ""
    msg_count: int = 0
    text_chars: int = 0
    system_hash: str = ""
    created_at: float = field(default_factory=time.monotonic)
    created_at_wall: float = field(default_factory=time.time)


def _resolve_target_thought(
    requested: Optional[str],
    valid_thoughts: Optional[Set[str]],
) -> Optional[str]:
    target = requested
    if not target:
        return None
    if target in ("none", "minimal"):
        target = "low"
    if valid_thoughts is not None:
        if not valid_thoughts:
            return None
        if target not in valid_thoughts:
            if target in ("xhigh", "max") and "high" in valid_thoughts:
                return "high"
            if "medium" in valid_thoughts:
                return "medium"
            if "low" in valid_thoughts:
                return "low"
            return None
    return target


@dataclass
class ManagedSession:
    """Managed ACP session with optional Virtual MCP route and suspended tool-call state."""

    session_id: str
    proc: AcpProcess
    model: str
    thought_level: Optional[str]
    system_prompt: str
    has_tools: bool
    tool_deque: NotifyDeque[PendingToolCall]
    requested_thought_level: Optional[str] = None
    tools_fingerprint: str = ""
    tool_choice_mode: str = "auto"
    tool_choice_name: str = ""
    account_id: str = DEFAULT_ACCOUNT_ID
    account_state_epoch: Optional[int] = None
    account_identity: Optional[Tuple[float, float, str]] = None
    account_mgr_epoch: int = 0
    mcp_route: Optional[RegisteredMcpRoute] = None
    state: str = "IDLE"  # "IDLE" | "RUNNING" | "SUSPENDED_TOOL" | "CLOSED"
    state_seq: int = 0
    history_hash: Optional[str] = None
    last_used: float = field(default_factory=time.monotonic)
    last_transcript_step_index: int = -1
    last_transcript_byte_offset: int = 0
    fresh_offload_flags: Optional[Tuple[bool, bool]] = None
    prompt_settings: Optional[PromptProtectionSettings] = None
    prompt_settings_digest: str = ""
    api_token_id: str = ""
    conv_root_key: str = ""
    conv_root_explicit: bool = False
    msg_count: int = 0
    text_chars: int = 0
    system_hash: str = ""
    model_opt_id: str = "model"
    thought_opt_id: str = "thought_level"
    valid_thoughts: Optional[Set[str]] = None
    active_turn: Optional[ActiveTurnState] = None
    suspended_calls: Dict[str, PendingToolCall] = field(default_factory=dict)
    suspended_order: Tuple[str, ...] = ()
    suspended_signature: Tuple[Tuple[str, str], ...] = ()
    suspended_anchor: str = ""
    suspended_watchdog: Optional[asyncio.Task[None]] = None


class SessionManager:
    """Coordinates ACP sessions, model discovery, prefix reuse, and suspended MCP tool loops."""

    def __init__(
        self,
        config: GatewayConfig,
        pool: AcpProcessPool,
        virtual_mcp: VirtualMCPServer,
        *,
        account_manager: Optional[AccountManager] = None,
        prompt_settings: Optional[PromptSettingsStore] = None,
        session_policy: Optional[SessionPolicyStore] = None,
    ):
        self.config = config
        self.pool = pool
        self.virtual_mcp = virtual_mcp
        self.account_manager = account_manager
        if prompt_settings is None:
            defaults = PromptProtectionSettings(
                waf_rewrite_enabled=config.waf_rewrite_enabled,
                waf_rewrite_custom_rules=config.waf_rewrite_custom_rules,
                client_identity_mode=config.client_identity_mode,
                client_identity_keywords=config.client_identity_keywords,
                sanitize_tools_description=config.sanitize_tools_description,
            )
            prompt_settings = PromptSettingsStore(defaults, file_path=None)
        self.prompt_settings = prompt_settings
        if session_policy is None:
            session_policy = SessionPolicyStore(session_policy_from_config(config), file_path=None)
        self.session_policy = session_policy

        self._sessions: Dict[str, ManagedSession] = {}
        self._creating_sessions: int = 0
        self._creating_counts: Dict[str, int] = {}
        self._idle_by_history: Dict[str, str] = {}
        self._resumable_by_history: "collections.OrderedDict[str, _ResumableSessionRef]" = collections.OrderedDict()
        self._sticky_by_root: "collections.OrderedDict[str, _StickyAccountBinding]" = collections.OrderedDict()
        self._suspended_by_call_id: Dict[str, str] = {}
        self._stopped: bool = False
        self._account_epochs: Dict[str, int] = {}
        self._resumable_gen: int = 0
        self._retired_session_ids: "collections.OrderedDict[str, None]" = collections.OrderedDict()
        self._pending_demotions: Dict[str, Tuple[str, int, int, _ResumableSessionRef]] = {}
        self._meta_lock = asyncio.Lock()
        self._index_io_lock = asyncio.Lock()
        self._models_lock = asyncio.Lock()
        self._index_path: pathlib.Path = config.data_dir / "session_index.json"
        self._index_flush_task: Optional[asyncio.Task[None]] = None
        self._index_dirty: bool = False
        self._cache_stats: Dict[str, int] = {
            "mem_hit": 0,
            "resume_hit": 0,
            "sticky_cold_hit": 0,
            "cold_miss": 0,
            "thought_inplace_switches": 0,
            "demoted_to_resume": 0,
            "compaction_retired": 0,
            "evicted_lru": 0,
            "evicted_low_mem": 0,
            "manual_flushed": 0,
        }
        self._miss_reasons: Dict[str, int] = {}

        self._cached_models: List[Dict[str, Any]] = []
        self._models_fetched_at: float = 0.0
        self._recent_usage_meta: "collections.OrderedDict[str, _SessionUsageMeta]" = collections.OrderedDict()
        self._reaper_task: Optional[asyncio.Task[None]] = None
        self._reaper_stop_event: Optional[asyncio.Event] = None

    def _record_usage_meta(
        self,
        session_id: str,
        gemini_dir: Optional[pathlib.Path],
        *,
        latest_usage: Optional[UsageStats] = None,
        unbilled_turn_usage: Optional[UsageStats] = None,
        unreconciled_fallback_usage: Optional[UsageStats] = None,
        reported_usage: Optional[UsageStats] = None,
        recovered_partial_usage: Optional[UsageStats] = None,
        clear_recovered_partial: bool = False,
        last_step_index: int = -1,
        last_byte_offset: Optional[int] = None,
    ) -> None:
        if not session_id:
            return
        meta = self._recent_usage_meta.get(session_id)
        if meta is None:
            meta = _SessionUsageMeta(gemini_dir=gemini_dir)
            self._recent_usage_meta[session_id] = meta
        else:
            meta.gemini_dir = gemini_dir or meta.gemini_dir
            self._recent_usage_meta.move_to_end(session_id)
        if latest_usage is not None:
            meta.latest_usage = _clone_usage(latest_usage)
        if unbilled_turn_usage is not None:
            meta.unbilled_turn_usage = _clone_usage(unbilled_turn_usage)
        if unreconciled_fallback_usage is not None:
            meta.unreconciled_fallback_usage = _clone_usage(unreconciled_fallback_usage)
        if reported_usage is not None:
            meta.reported_usage = _clone_usage(reported_usage)
        if clear_recovered_partial:
            meta.recovered_partial_usage = None
        elif recovered_partial_usage is not None:
            meta.recovered_partial_usage = _clone_usage(recovered_partial_usage)
        if last_step_index > meta.last_transcript_step_index:
            meta.last_transcript_step_index = last_step_index
        if last_byte_offset is not None and last_byte_offset != meta.last_transcript_byte_offset:
            meta.last_transcript_byte_offset = max(0, last_byte_offset)
        cap = max(256, int(self.config.max_sessions) * 2)
        while len(self._recent_usage_meta) > cap:
            self._recent_usage_meta.popitem(last=False)

    async def get_partial_usage(
        self,
        session_id: str,
        req: CanonicalRequest,
        *,
        emitted_text: str = "",
        emitted_thought: str = "",
        emitted_tool_calls: Sequence[ToolCallRecord] = (),
    ) -> UsageStats:
        """Recover real (or conservatively estimated) usage after an interrupted stream without double-billing."""
        meta = self._recent_usage_meta.get(session_id) if session_id else None
        comp_parts: List[str] = []
        if emitted_text:
            comp_parts.append(emitted_text)
        if emitted_thought:
            comp_parts.append(emitted_thought)
        for tc in emitted_tool_calls:
            comp_parts.append(tc.name)
            comp_parts.append(json.dumps(tc.arguments, ensure_ascii=False))
        comp_est = estimate_tokens_from_text("".join(comp_parts))
        th_est = estimate_tokens_from_text(emitted_thought) if emitted_thought else 0

        if meta is not None and meta.recovered_partial_usage is not None:
            recovered_cached = _ensure_newapi_usage_invariants(
                meta.recovered_partial_usage,
                req,
                emitted_text=emitted_text,
                emitted_thought=emitted_thought,
                emitted_tool_calls=emitted_tool_calls,
            )
            if recovered_cached.total_completion_tokens < comp_est:
                recovered_cached.output_tokens = max(recovered_cached.output_tokens, comp_est)
            if recovered_cached.thought_tokens < th_est:
                recovered_cached.thought_tokens = min(recovered_cached.total_completion_tokens, th_est)
            meta.recovered_partial_usage = None
            return recovered_cached

        if meta is not None:
            step_usage, max_idx, new_off = await asyncio.to_thread(
                _read_transcript_step_usage,
                meta.gemini_dir,
                session_id,
                after_step_index=meta.last_transcript_step_index,
                byte_offset=meta.last_transcript_byte_offset,
            )
            if max_idx > meta.last_transcript_step_index:
                meta.last_transcript_step_index = max_idx
            if new_off != meta.last_transcript_byte_offset:
                meta.last_transcript_byte_offset = max(0, new_off)

            if _usage_has_tokens(step_usage):
                reconciled = _reconcile_fallback_in_place(step_usage, meta.unreconciled_fallback_usage)
                recovered = UsageStats(
                    input_tokens=meta.unbilled_turn_usage.input_tokens + reconciled.input_tokens,
                    output_tokens=meta.unbilled_turn_usage.output_tokens + reconciled.output_tokens,
                    cached_read_tokens=meta.unbilled_turn_usage.cached_read_tokens + reconciled.cached_read_tokens,
                    cached_write_tokens=meta.unbilled_turn_usage.cached_write_tokens + reconciled.cached_write_tokens,
                    thought_tokens=meta.unbilled_turn_usage.thought_tokens + reconciled.thought_tokens,
                )
                if recovered.total_completion_tokens < comp_est:
                    recovered.output_tokens = max(recovered.output_tokens, comp_est)
                if recovered.thought_tokens < th_est:
                    recovered.thought_tokens = min(recovered.output_tokens, th_est)
                return recovered

            if _usage_has_tokens(meta.unbilled_turn_usage):
                unbilled = _clone_usage(meta.unbilled_turn_usage)
                if unbilled.total_completion_tokens < comp_est:
                    unbilled.output_tokens = max(unbilled.output_tokens, comp_est)
                if unbilled.thought_tokens < th_est:
                    unbilled.thought_tokens = min(unbilled.output_tokens, th_est)
                return unbilled
            prompt_est = meta.latest_usage.total_prompt_tokens
        else:
            prompt_est = 0

        if prompt_est <= 0:
            prompt_est = estimate_request_prompt_tokens(req)
        return UsageStats(
            input_tokens=prompt_est,
            output_tokens=max(comp_est, th_est),
            thought_tokens=th_est,
        )

    def _current_prompt_settings(self) -> PromptProtectionSettings:
        return self.prompt_settings.get()

    def _effective_prompt_settings(self, req: CanonicalRequest) -> PromptProtectionSettings:
        _ = req
        return self.prompt_settings.get()

    async def _sanitize_request_for_outbound(
        self,
        req: CanonicalRequest,
        settings: PromptProtectionSettings,
    ) -> Tuple[CanonicalRequest, SanitizeStats]:
        if self._estimate_request_chars(req) >= 32768:
            san_req, stats = await asyncio.to_thread(
                sanitize_canonical_request,
                req,
                settings,
                system_prompt_mode=self.config.system_prompt_mode,
            )
        else:
            san_req, stats = sanitize_canonical_request(
                req,
                settings,
                system_prompt_mode=self.config.system_prompt_mode,
            )
        if stats.total_hits > 0:
            log.info(
                "Prompt cleanup applied (waf=%d identity=%d tools=%d%s)",
                stats.waf_hits,
                stats.identity_hits,
                stats.tool_hits,
                f" token={req.api_token_id}" if req.api_token_id else "",
            )
        return san_req, stats

    def _current_session_policy(self) -> SessionPolicySettings:
        return self.session_policy.get()

    @staticmethod
    def _mcp_safety_timeout(policy: SessionPolicySettings) -> float:
        if policy.tool_wait_timeout <= 0:
            return 86400.0
        return max(policy.tool_wait_timeout * 4.0, 600.0)

    def _effective_resume_ttl(self, policy: SessionPolicySettings) -> float:
        ttl = max(0.0, float(policy.resume_session_ttl))
        if self.config.cleanup_retention_days > 0:
            ttl = min(ttl, float(self.config.cleanup_retention_days) * 86400.0)
        return ttl

    def _get_available_memory_mib(self) -> Optional[int]:
        _, avail_mb = compute_recommended_max_sessions(self.config.max_sessions)
        return avail_mb

    def _bump_miss_reason(self, reason: str) -> None:
        if not reason:
            return
        if len(self._miss_reasons) >= 32 and reason not in self._miss_reasons:
            return
        self._miss_reasons[reason] = self._miss_reasons.get(reason, 0) + 1

    @staticmethod
    def _binding_root_key_for_save(req: CanonicalRequest) -> Tuple[str, bool]:
        """Compute root key for binding after a successful Turn 1+ (includes single-user Turn 1 for Turn 2 pickup)."""
        root_key, is_exp = req.conversation_root_key()
        if root_key:
            return root_key, is_exp
        if len(req.messages) == 1 and req.messages[0].role == "user":
            padded = replace(req, messages=(req.messages[0], CanonicalMessage(role="assistant", text="")))
            return padded.conversation_root_key()
        return "", False

    def _build_resumable_ref_locked(self, sess: ManagedSession) -> _ResumableSessionRef:
        p_digest = sess.prompt_settings_digest or prompt_settings_digest(sess.prompt_settings)
        return _ResumableSessionRef(
            session_id=sess.session_id,
            account_id=sess.account_id,
            model=sess.model,
            thought_level=sess.thought_level,
            requested_thought_level=sess.requested_thought_level,
            has_tools=sess.has_tools,
            tools_fingerprint=sess.tools_fingerprint,
            tool_choice_mode=sess.tool_choice_mode,
            tool_choice_name=sess.tool_choice_name,
            last_transcript_step_index=sess.last_transcript_step_index,
            last_transcript_byte_offset=sess.last_transcript_byte_offset,
            prompt_settings=sess.prompt_settings,
            prompt_settings_digest=p_digest,
            api_token_id=sess.api_token_id,
            conv_root_key=sess.conv_root_key,
            msg_count=sess.msg_count,
            text_chars=sess.text_chars,
            system_hash=sess.system_hash,
            created_at=time.monotonic(),
            created_at_wall=time.time(),
        )

    def _snapshot_index_payload_locked(self) -> Dict[str, Any]:
        policy = self._current_session_policy()
        now_wall = time.time()
        res_ttl = self._effective_resume_ttl(policy)
        sticky_ttl = max(0.0, float(policy.account_sticky_ttl))
        res_items: List[Dict[str, Any]] = []
        if res_ttl > 0:
            for hk, ref in self._resumable_by_history.items():
                if not math.isfinite(ref.created_at_wall) or (now_wall - ref.created_at_wall) > res_ttl:
                    continue
                res_items.append(
                    {
                        "history_key": hk,
                        "session_id": ref.session_id,
                        "account_id": ref.account_id,
                        "model": ref.model,
                        "thought_level": ref.thought_level,
                        "requested_thought_level": ref.requested_thought_level,
                        "has_tools": ref.has_tools,
                        "tools_fingerprint": ref.tools_fingerprint,
                        "tool_choice_mode": ref.tool_choice_mode,
                        "tool_choice_name": ref.tool_choice_name,
                        "last_transcript_step_index": ref.last_transcript_step_index,
                        "last_transcript_byte_offset": ref.last_transcript_byte_offset,
                        "prompt_settings_digest": ref.prompt_settings_digest or prompt_settings_digest(ref.prompt_settings),
                        "api_token_id": ref.api_token_id,
                        "conv_root_key": ref.conv_root_key,
                        "msg_count": ref.msg_count,
                        "text_chars": ref.text_chars,
                        "system_hash": ref.system_hash,
                        "created_at_wall": ref.created_at_wall,
                    }
                )
        sticky_items: List[Dict[str, Any]] = []
        if policy.account_sticky_mode != "off" and sticky_ttl > 0:
            for rk, b in self._sticky_by_root.items():
                if not math.isfinite(b.updated_at_wall) or (now_wall - b.updated_at_wall) > sticky_ttl:
                    continue
                sticky_items.append(
                    {
                        "root_key": rk,
                        "account_id": b.account_id,
                        "explicit": b.explicit,
                        "last_session_id": b.last_session_id,
                        "last_msg_count": b.last_msg_count,
                        "last_text_chars": b.last_text_chars,
                        "last_has_tools": b.last_has_tools,
                        "last_system_hash": b.last_system_hash,
                        "api_token_id": b.api_token_id,
                        "updated_at_wall": b.updated_at_wall,
                    }
                )
        return {"version": 1, "saved_at_wall": now_wall, "resumable": res_items, "sticky": sticky_items}

    @staticmethod
    def _write_index_file_sync(path: pathlib.Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        fd, tmp_name = tempfile.mkstemp(prefix=".session_index-", suffix=".tmp", dir=str(path.parent))
        tmp_path = pathlib.Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(blob)
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    async def _write_index_serialized(self, payload: Dict[str, Any]) -> None:
        """Serialize atomic `session_index.json` writes so shutdown never races an in-flight flush thread."""
        with anyio.CancelScope(shield=True):
            async with self._index_io_lock:
                await asyncio.to_thread(self._write_index_file_sync, self._index_path, payload)

    async def _remove_index_file_serialized(self) -> None:
        """Serialize removal of stale `session_index.json` when persistence is disabled."""
        with anyio.CancelScope(shield=True):
            async with self._index_io_lock:
                try:
                    await asyncio.to_thread(self._index_path.unlink, True)
                except OSError as exc:
                    log.debug("Failed to remove stale session_index.json: %s", exc)

    def _mark_session_retired_locked(self, session_id: str) -> None:
        if not session_id:
            return
        self._retired_session_ids[session_id] = None
        self._retired_session_ids.move_to_end(session_id)
        self._pending_demotions.pop(session_id, None)
        while len(self._retired_session_ids) > 512:
            self._retired_session_ids.popitem(last=False)

    def _publish_demoted_ref_locked(
        self,
        history_key: str,
        ref: _ResumableSessionRef,
        *,
        acct_epoch: int,
        orig_gen: int,
        increment_demoted: bool,
    ) -> bool:
        self._pending_demotions.pop(ref.session_id, None)
        cur_policy = self._current_session_policy()
        if (
            self._stopped
            or not history_key
            or self._account_epochs.get(ref.account_id, 0) != acct_epoch
            or self._resumable_gen != orig_gen
            or ref.session_id in self._retired_session_ids
            or cur_policy.session_reuse not in ("resume", "hybrid")
            or self._effective_resume_ttl(cur_policy) <= 0
            or history_key in self._resumable_by_history
        ):
            return False
        self._resumable_by_history[history_key] = ref
        self._resumable_by_history.move_to_end(history_key)
        cap_res = max(256, int(self.config.max_sessions) * 4)
        while len(self._resumable_by_history) > cap_res:
            self._resumable_by_history.popitem(last=False)
        if increment_demoted:
            self._cache_stats["demoted_to_resume"] += 1
        self._schedule_index_flush_locked()
        return True

    def _schedule_index_flush_locked(self) -> None:
        if self._stopped or not self._current_session_policy().persist_session_index:
            return
        self._index_dirty = True
        if self._index_flush_task is not None and not self._index_flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._index_flush_task = loop.create_task(self._debounced_index_flush(), name="acp-session-index-flush")

    async def _debounced_index_flush(self) -> None:
        try:
            while True:
                await asyncio.sleep(1.5)
                async with self._meta_lock:
                    if self._stopped or not self._index_dirty:
                        return
                    if not self._current_session_policy().persist_session_index:
                        self._index_dirty = False
                        return
                    self._index_dirty = False
                    payload = self._snapshot_index_payload_locked()
                try:
                    await self._write_index_serialized(payload)
                except OSError as exc:
                    async with self._meta_lock:
                        if not self._stopped:
                            self._index_dirty = True
                    log.debug("Failed to flush session_index.json: %s", exc)
                    return
                async with self._meta_lock:
                    if self._stopped or not self._index_dirty:
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("Failed to flush session_index.json: %s", exc)

    def _load_session_index_sync(self) -> None:
        policy = self._current_session_policy()
        if not policy.persist_session_index or not self._index_path.is_file():
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Ignoring corrupt session_index.json: %s", exc)
            return
        if not isinstance(raw, dict) or raw.get("version") != 1:
            return
        ready_ids: Optional[Set[str]] = None
        if self.account_manager is not None:
            ready_ids = self.account_manager.ready_account_ids_snapshot()
        now_wall = time.time()
        now_mono = time.monotonic()
        res_ttl = self._effective_resume_ttl(policy)
        sticky_ttl = max(0.0, float(policy.account_sticky_ttl))
        cap_res = max(256, int(self.config.max_sessions) * 4)
        cap_sticky = max(512, int(self.config.max_sessions) * 8)
        loaded_res = 0
        loaded_sticky = 0
        raw_res = raw.get("resumable")
        if isinstance(raw_res, list) and res_ttl > 0:
            for item in raw_res:
                if loaded_res >= cap_res:
                    break
                if not isinstance(item, dict):
                    continue
                hk = str(item.get("history_key") or "").strip()
                sid = str(item.get("session_id") or "").strip()
                aid = str(item.get("account_id") or "").strip()
                if not hk or not sid or not aid or len(hk) > 128 or len(sid) > 256:
                    continue
                if ready_ids is not None and aid not in ready_ids:
                    continue
                try:
                    raw_wall = item.get("created_at_wall", 0.0)
                    if isinstance(raw_wall, bool):
                        continue
                    created_wall = float(raw_wall)
                    if not math.isfinite(created_wall):
                        continue
                    age = now_wall - created_wall
                    if age < -300.0 or age > res_ttl:
                        continue
                    raw_step = item.get("last_transcript_step_index", -1)
                    raw_off = item.get("last_transcript_byte_offset", 0)
                    raw_mc = item.get("msg_count", 0)
                    raw_tc = item.get("text_chars", 0)
                    if any(isinstance(v, bool) for v in (raw_step, raw_off, raw_mc, raw_tc)):
                        continue
                    step_idx = int(raw_step)
                    byte_off = max(0, int(raw_off))
                    msg_cnt = max(0, int(raw_mc))
                    text_chars = max(0, int(raw_tc))
                except (TypeError, ValueError, OverflowError):
                    continue
                self._resumable_by_history[hk] = _ResumableSessionRef(
                    session_id=sid,
                    account_id=aid,
                    model=str(item.get("model") or ""),
                    thought_level=str(item["thought_level"]) if isinstance(item.get("thought_level"), str) else None,
                    requested_thought_level=(
                        str(item["requested_thought_level"])
                        if isinstance(item.get("requested_thought_level"), str)
                        else None
                    ),
                    has_tools=bool(item.get("has_tools", False)),
                    tools_fingerprint=str(item.get("tools_fingerprint") or ""),
                    tool_choice_mode=str(item.get("tool_choice_mode") or "auto"),
                    tool_choice_name=str(item.get("tool_choice_name") or ""),
                    last_transcript_step_index=step_idx,
                    last_transcript_byte_offset=byte_off,
                    prompt_settings=None,
                    prompt_settings_digest=str(item.get("prompt_settings_digest") or ""),
                    api_token_id=str(item.get("api_token_id") or ""),
                    conv_root_key=str(item.get("conv_root_key") or ""),
                    msg_count=msg_cnt,
                    text_chars=text_chars,
                    system_hash=str(item.get("system_hash") or ""),
                    created_at=now_mono - max(0.0, age),
                    created_at_wall=created_wall,
                )
                loaded_res += 1
        raw_sticky = raw.get("sticky")
        if isinstance(raw_sticky, list) and policy.account_sticky_mode != "off" and sticky_ttl > 0:
            for item in raw_sticky:
                if loaded_sticky >= cap_sticky:
                    break
                if not isinstance(item, dict):
                    continue
                rk = str(item.get("root_key") or "").strip()
                aid = str(item.get("account_id") or "").strip()
                if not rk or not aid or len(rk) > 128:
                    continue
                if ready_ids is not None and aid not in ready_ids:
                    continue
                try:
                    raw_upd = item.get("updated_at_wall", 0.0)
                    if isinstance(raw_upd, bool):
                        continue
                    upd_wall = float(raw_upd)
                    if not math.isfinite(upd_wall):
                        continue
                    age = now_wall - upd_wall
                    if age < -300.0 or age > sticky_ttl:
                        continue
                    raw_lmc = item.get("last_msg_count", 0)
                    raw_ltc = item.get("last_text_chars", 0)
                    if any(isinstance(v, bool) for v in (raw_lmc, raw_ltc)):
                        continue
                    last_mc = max(0, int(raw_lmc))
                    last_tc = max(0, int(raw_ltc))
                except (TypeError, ValueError, OverflowError):
                    continue
                self._sticky_by_root[rk] = _StickyAccountBinding(
                    account_id=aid,
                    explicit=bool(item.get("explicit", False)),
                    last_session_id=str(item.get("last_session_id") or ""),
                    last_msg_count=last_mc,
                    last_text_chars=last_tc,
                    last_has_tools=bool(item.get("last_has_tools", False)),
                    last_system_hash=str(item.get("last_system_hash") or ""),
                    api_token_id=str(item.get("api_token_id") or ""),
                    updated_at_wall=upd_wall,
                )
                loaded_sticky += 1
        if loaded_res or loaded_sticky:
            log.info("Loaded session_index.json (resumable=%d sticky=%d)", loaded_res, loaded_sticky)

    async def flush_idle_sessions(
        self,
        *,
        include_resumable: bool = False,
        include_sticky: bool = False,
    ) -> Dict[str, int]:
        """Close all currently IDLE sessions (never disturbing RUNNING or SUSPENDED_TOOL turns)."""
        async with self._meta_lock:
            idle_sids = [sid for sid, s in self._sessions.items() if s.state == "IDLE"]
        closed_idle = 0
        for sid in idle_sids:
            if await self._destroy_session(sid, cancel_first=False, expected_states={"IDLE"}):
                closed_idle += 1
        cleared_res = 0
        cleared_sticky = 0
        async with self._meta_lock:
            if include_resumable:
                self._resumable_gen += 1
                self._pending_demotions.clear()
                cleared_res = len(self._resumable_by_history)
                self._resumable_by_history.clear()
            if include_sticky:
                cleared_sticky = len(self._sticky_by_root)
                self._sticky_by_root.clear()
            self._cache_stats["manual_flushed"] += closed_idle
            payload: Optional[Dict[str, Any]] = None
            remove_stale_index = False
            if include_resumable or include_sticky:
                self._index_dirty = False
                if self._current_session_policy().persist_session_index:
                    payload = self._snapshot_index_payload_locked()
                else:
                    remove_stale_index = True
        if payload is not None:
            try:
                await self._write_index_serialized(payload)
            except OSError as exc:
                async with self._meta_lock:
                    if not self._stopped:
                        self._index_dirty = True
                log.debug("Failed to persist session_index.json after flush: %s", exc)
        elif remove_stale_index:
            await self._remove_index_file_serialized()
        return {
            "closed_idle": closed_idle,
            "cleared_resumable": cleared_res,
            "cleared_sticky": cleared_sticky,
        }

    async def start(self) -> None:
        await asyncio.to_thread(self._load_session_index_sync)
        if self._reaper_task is None:
            self._reaper_stop_event = asyncio.Event()
            self._reaper_task = asyncio.create_task(self._reaper_loop(), name="acp-session-reaper")

    async def stop(self) -> None:
        policy = self._current_session_policy()
        persist = bool(policy.persist_session_index)
        flush_task: Optional[asyncio.Task[None]] = None
        async with self._meta_lock:
            self._stopped = True
            flush_task = self._index_flush_task
            self._index_flush_task = None
        if self._reaper_stop_event is not None:
            self._reaper_stop_event.set()
        if flush_task is not None and not flush_task.done():
            flush_task.cancel()
            try:
                await flush_task
            except (asyncio.CancelledError, Exception):
                pass
        if self._reaper_task is not None:
            try:
                await asyncio.wait_for(self._reaper_task, timeout=10.0)
            except asyncio.TimeoutError:
                self._reaper_task.cancel()
                try:
                    await self._reaper_task
                except (asyncio.CancelledError, Exception):
                    pass
            except (asyncio.CancelledError, Exception):
                pass
            self._reaper_task = None
        async with self._meta_lock:
            # Fold in-flight demotions and promote resident IDLE sessions AFTER stopping the reaper.
            if persist and policy.session_reuse in ("hybrid", "resume") and self._effective_resume_ttl(policy) > 0:
                cap_res = max(256, int(self.config.max_sessions) * 4)
                for sid, (hk, acct_epoch, orig_gen, ref) in list(self._pending_demotions.items()):
                    if (
                        hk
                        and hk not in self._resumable_by_history
                        and self._account_epochs.get(ref.account_id, 0) == acct_epoch
                        and orig_gen == self._resumable_gen
                        and sid not in self._retired_session_ids
                    ):
                        self._resumable_by_history[hk] = ref
                        self._resumable_by_history.move_to_end(hk)
                if policy.session_reuse == "hybrid":
                    for sess in self._sessions.values():
                        if sess.state == "IDLE" and sess.history_hash and sess.session_id not in self._retired_session_ids:
                            self._resumable_by_history[sess.history_hash] = self._build_resumable_ref_locked(sess)
                            self._resumable_by_history.move_to_end(sess.history_hash)
                while len(self._resumable_by_history) > cap_res:
                    self._resumable_by_history.popitem(last=False)
            final_payload = self._snapshot_index_payload_locked() if persist else None
            self._resumable_by_history.clear()
            self._sticky_by_root.clear()
            self._pending_demotions.clear()
            self._retired_session_ids.clear()
            self._index_dirty = False
            sids = list(self._sessions.keys())
        if sids:
            await asyncio.gather(
                *(self._destroy_session(sid, cancel_first=True) for sid in sids),
                return_exceptions=True,
            )
        if final_payload is not None and (final_payload.get("resumable") or final_payload.get("sticky") or self._index_path.is_file()):
            try:
                await self._write_index_serialized(final_payload)
            except OSError as exc:
                log.debug("Failed to write session_index.json on shutdown: %s", exc)
        elif not persist and self._index_path.is_file():
            await self._remove_index_file_serialized()

    def stats_snapshot(self) -> Dict[str, Any]:
        idle = sum(1 for s in self._sessions.values() if s.state == "IDLE")
        running = sum(1 for s in self._sessions.values() if s.state == "RUNNING")
        suspended = sum(1 for s in self._sessions.values() if s.state == "SUSPENDED_TOOL")
        policy = self._current_session_policy()
        return {
            "total": len(self._sessions),
            "idle": idle,
            "running": running,
            "suspended_tool": suspended,
            "resumable_refs": len(self._resumable_by_history),
            "sticky_bindings": len(self._sticky_by_root),
            "policy_profile": policy.profile,
            "session_reuse": policy.session_reuse,
            "account_sticky_mode": policy.account_sticky_mode,
            "idle_session_ttl": policy.idle_session_ttl,
            "tool_wait_timeout": policy.tool_wait_timeout,
            "mem_available_mib": self._get_available_memory_mib(),
            "cache": dict(self._cache_stats),
            "miss_reasons": dict(self._miss_reasons),
        }

    def account_busy_counts(self) -> Dict[str, int]:
        """Count only actively executing or suspended sessions per account (excludes warm IDLE RAM sessions)."""
        counts: Dict[str, int] = {}
        for s in self._sessions.values():
            if s.state in ("RUNNING", "SUSPENDED_TOOL"):
                counts[s.account_id] = counts.get(s.account_id, 0) + 1
        for aid, cnt in self._creating_counts.items():
            if cnt > 0:
                counts[aid] = counts.get(aid, 0) + cnt
        return counts

    def active_session_ids(self) -> Set[str]:
        return set(self._sessions.keys())

    def active_account_ids(self) -> Set[str]:
        active = {s.account_id for s in self._sessions.values() if s.state != "CLOSED"}
        for aid, cnt in self._creating_counts.items():
            if cnt > 0:
                active.add(aid)
        return active

    def account_session_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in self._sessions.values():
            if s.state != "CLOSED":
                counts[s.account_id] = counts.get(s.account_id, 0) + 1
        for aid, cnt in self._creating_counts.items():
            if cnt > 0:
                counts[aid] = counts.get(aid, 0) + cnt
        return counts

    def _is_oneshot_tool_batch(
        self, records: Sequence[ToolCallRecord], req: Optional[CanonicalRequest] = None
    ) -> bool:
        if not records:
            return False
        configured = self.config.oneshot_tool_names
        allowed = {str(x).strip().lower() for x in configured if str(x).strip()}
        if "*" in allowed:
            return True
        if req is not None:
            for t in req.all_tools or req.tools:
                if t.oneshot:
                    allowed.add(t.original_name.strip().lower())
        if not allowed:
            return False
        return all((r.name or "").strip().lower() in allowed for r in records)

    @staticmethod
    def _estimate_request_chars(req: CanonicalRequest) -> int:
        return (
            len(req.system_prompt)
            + sum(
                len(m.text) + sum(len(tr.content) for tr in m.tool_results)
                for m in req.messages
            )
            + sum(len(t.description) for t in (req.all_tools or req.tools))
        )

    async def cancel_session_by_id(self, session_id: str) -> None:
        """Public helper allowing HTTP streaming layers to discard a session on mid-response disconnect."""
        if session_id:
            async with self._meta_lock:
                self._mark_session_retired_locked(session_id)
            await self._destroy_session(session_id, cancel_first=True)

    async def destroy_sessions_for_account(self, account_id: str) -> None:
        """Tear down every session currently bound to a disabled, deleted, or re-authenticated account."""
        async with self._meta_lock:
            self._account_epochs[account_id] = self._account_epochs.get(account_id, 0) + 1
            sids = [sid for sid, sess in self._sessions.items() if sess.account_id == account_id]
            for sid in [k for k, v in self._pending_demotions.items() if v[3].account_id == account_id]:
                self._pending_demotions.pop(sid, None)
            for hk in [k for k, ref in self._resumable_by_history.items() if ref.account_id == account_id]:
                self._resumable_by_history.pop(hk, None)
            for rk in [k for k, b in self._sticky_by_root.items() if b.account_id == account_id]:
                self._sticky_by_root.pop(rk, None)
            self._schedule_index_flush_locked()
        if sids:
            await asyncio.gather(
                *(self._destroy_session(sid, cancel_first=True) for sid in sids),
                return_exceptions=True,
            )

    async def cleanup_dead_proc_sessions(self) -> None:
        """Immediately tear down any sessions whose backing ACP subprocess has exited."""
        async with self._meta_lock:
            dead_sids = [sid for sid, sess in self._sessions.items() if not sess.proc.alive]
        if dead_sids:
            await asyncio.gather(
                *(self._destroy_session(sid, cancel_first=False, require_dead_proc=True) for sid in dead_sids),
                return_exceptions=True,
            )

    async def list_models(self, *, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Discover available models from a real ACP `session/new` response (cached for 5 minutes)."""
        now = time.monotonic()
        if not force_refresh and self._cached_models and (now - self._models_fetched_at) < 300.0:
            return list(self._cached_models)

        async with self._models_lock:
            now = time.monotonic()
            if not force_refresh and self._cached_models and (now - self._models_fetched_at) < 300.0:
                return list(self._cached_models)

            if self.account_manager is not None:
                acct_id, chosen_pool = await self.account_manager.get_pool_for_models()
            else:
                acct_id, chosen_pool = DEFAULT_ACCOUNT_ID, self.pool
            proc = await chosen_pool.get_chat_process()
            res = await proc.new_session(mcp_servers=[])
            sid = str(res.get("sessionId") or "")
            try:
                self._update_cached_models_from_session_res(res)
                if self.account_manager is not None:
                    await self.account_manager.record_session_metadata(acct_id, res)
                return list(self._cached_models)
            finally:
                if sid:
                    with anyio.CancelScope(shield=True):
                        await proc.close_session(sid)

    def _update_cached_models_from_session_res(self, res: Dict[str, Any]) -> None:
        models_obj = res.get("models")
        if isinstance(models_obj, dict):
            avail = models_obj.get("availableModels")
            if isinstance(avail, list) and avail:
                self._cached_models = [m for m in avail if isinstance(m, dict)]
                self._models_fetched_at = time.monotonic()

    async def _demote_or_destroy_idle_session(
        self,
        session_id: str,
        *,
        policy: SessionPolicySettings,
        reason: str = "ttl",
    ) -> bool:
        """Close an IDLE session, demoting it into `_resumable_by_history` first when running in `hybrid` mode."""
        ref: Optional[_ResumableSessionRef] = None
        history_key = ""
        target_sess: Optional[ManagedSession] = None
        orig_seq = 0
        orig_history: Optional[str] = None
        acct_epoch = 0
        orig_gen = 0
        pending_registered = False
        can_demote = policy.session_reuse == "hybrid" and self._effective_resume_ttl(policy) > 0
        async with self._meta_lock:
            sess = self._sessions.get(session_id)
            if sess is None or sess.state != "IDLE":
                return False
            target_sess = sess
            orig_seq = sess.state_seq
            orig_history = sess.history_hash
            if (
                can_demote
                and orig_history
                and not self._stopped
                and sess.proc.alive
                and session_id not in self._retired_session_ids
            ):
                history_key = orig_history
                acct_epoch = self._account_epochs.get(sess.account_id, 0)
                orig_gen = self._resumable_gen
                ref = self._build_resumable_ref_locked(sess)
                self._pending_demotions[session_id] = (history_key, acct_epoch, orig_gen, ref)
                pending_registered = True
        destroyed = False
        published = False
        with anyio.CancelScope(shield=True):
            try:
                destroyed = await self._destroy_session(
                    session_id,
                    cancel_first=False,
                    expected_states={"IDLE"},
                    expected_session=target_sess,
                    expected_state_seq=orig_seq,
                    expected_history_hash=orig_history,
                )
            finally:
                if pending_registered:
                    async with self._meta_lock:
                        if destroyed and ref is not None and history_key:
                            published = self._publish_demoted_ref_locked(
                                history_key,
                                ref,
                                acct_epoch=acct_epoch,
                                orig_gen=orig_gen,
                                increment_demoted=True,
                            )
                        else:
                            self._pending_demotions.pop(session_id, None)
        if published:
            log.debug("Demoted idle session %s to resumable index (reason=%s)", session_id[:8], reason)
        return destroyed

    async def _run_reaper_tick(self) -> None:
        now = time.monotonic()
        now_wall = time.time()
        policy = self._current_session_policy()
        idle_ttl = max(0.0, float(policy.idle_session_ttl))
        eff_res_ttl = self._effective_resume_ttl(policy)
        if policy.session_reuse in ("resume", "hybrid"):
            resumable_ttl = eff_res_ttl
        elif policy.session_reuse == "off":
            resumable_ttl = 0.0
        else:
            resumable_ttl = min(eff_res_ttl, max(300.0, idle_ttl * 10.0))
        sticky_ttl = max(0.0, float(policy.account_sticky_ttl))
        track_sticky = (policy.account_sticky_mode != "off" and sticky_ttl > 0) or policy.retire_on_compaction
        effective_sticky_ttl = sticky_ttl if sticky_ttl > 0 else 86400.0
        idle_expired: List[str] = []
        idle_surplus: List[str] = []
        dead_proc_sids: List[str] = []
        zombie_susp: List[Tuple[str, ManagedSession, int, bool]] = []
        tool_wait_ttl = max(0.0, float(policy.tool_wait_timeout))
        dirty = False
        async with self._meta_lock:
            surviving_idle: List[Tuple[float, str]] = []
            for sid, sess in self._sessions.items():
                if not sess.proc.alive:
                    dead_proc_sids.append(sid)
                elif sess.state == "IDLE":
                    if policy.session_reuse == "off" or (idle_ttl > 0 and (now - sess.last_used) > idle_ttl):
                        idle_expired.append(sid)
                    else:
                        surviving_idle.append((sess.last_used, sid))
                elif sess.state == "SUSPENDED_TOOL":
                    is_zombie = (
                        sess.active_turn is None
                        or sess.active_turn.prompt_task.done()
                        or (bool(sess.suspended_calls) and any(p.future.done() for p in sess.suspended_calls.values()))
                    )
                    is_timed_out = tool_wait_ttl > 0 and (now - sess.last_used) > tool_wait_ttl
                    if is_zombie or is_timed_out:
                        should_cancel = is_timed_out or (
                            sess.active_turn is not None and not sess.active_turn.prompt_task.done()
                        )
                        zombie_susp.append((sid, sess, sess.state_seq, should_cancel))
            if policy.max_idle_sessions > 0 and len(surviving_idle) > policy.max_idle_sessions:
                surviving_idle.sort()
                overflow = len(surviving_idle) - policy.max_idle_sessions
                idle_surplus = [sid for _, sid in surviving_idle[:overflow]]
            expired_refs = [
                hk
                for hk, ref in self._resumable_by_history.items()
                if (
                    resumable_ttl <= 0
                    or not math.isfinite(ref.created_at_wall)
                    or not math.isfinite(ref.created_at)
                    or (now_wall - ref.created_at_wall) > resumable_ttl
                    or (now - ref.created_at) > resumable_ttl
                )
            ]
            for hk in expired_refs:
                self._resumable_by_history.pop(hk, None)
                dirty = True
            if not track_sticky:
                if self._sticky_by_root:
                    self._sticky_by_root.clear()
                    dirty = True
            else:
                expired_sticky = [
                    rk
                    for rk, b in self._sticky_by_root.items()
                    if not math.isfinite(b.updated_at_wall) or (now_wall - b.updated_at_wall) > effective_sticky_ttl
                ]
                for rk in expired_sticky:
                    self._sticky_by_root.pop(rk, None)
                    dirty = True
            if dirty:
                self._schedule_index_flush_locked()
        for sid in idle_expired:
            await self._demote_or_destroy_idle_session(sid, policy=policy, reason="ttl")
        for sid in idle_surplus:
            if await self._demote_or_destroy_idle_session(sid, policy=policy, reason="max_idle"):
                self._cache_stats["evicted_lru"] += 1
        if policy.min_available_memory_mib > 0:
            for _ in range(16):
                avail_mb = self._get_available_memory_mib()
                if avail_mb is None or avail_mb >= policy.min_available_memory_mib:
                    break
                async with self._meta_lock:
                    cands = sorted((s.last_used, sid) for sid, s in self._sessions.items() if s.state == "IDLE")
                if not cands:
                    break
                victim_sid = cands[0][1]
                if await self._demote_or_destroy_idle_session(victim_sid, policy=policy, reason="low_memory"):
                    self._cache_stats["evicted_low_mem"] += 1
                    log.warning(
                        "Low available memory (%d MiB < %d MiB); released/demoted oldest IDLE session %s",
                        avail_mb,
                        policy.min_available_memory_mib,
                        victim_sid[:8],
                    )
        for sid in dead_proc_sids:
            await self._destroy_session(sid, cancel_first=False, require_dead_proc=True)
        for sid, zsess, zseq, should_cancel in zombie_susp:
            await self._destroy_session(
                sid,
                cancel_first=should_cancel,
                expected_states={"SUSPENDED_TOOL"},
                expected_session=zsess,
                expected_state_seq=zseq,
            )
        if self.account_manager is not None and self.config.account_idle_ttl > 0:
            await self.account_manager.hibernate_idle_pools(
                active_account_ids_fn=self.active_account_ids,
                idle_ttl=self.config.account_idle_ttl,
            )

    async def _reaper_loop(self) -> None:
        stop_ev = self._reaper_stop_event
        try:
            while True:
                if stop_ev is not None:
                    try:
                        await asyncio.wait_for(stop_ev.wait(), timeout=15.0)
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(15.0)
                await self._run_reaper_tick()
        except asyncio.CancelledError:
            raise

    async def _reserve_session_slot(self) -> None:
        """Atomically reserve one capacity slot under `_meta_lock`, demoting/evicting IDLE or SUSPENDED victims if needed."""
        policy = self._current_session_policy()
        while True:
            victim_sid: Optional[str] = None
            victim_state: Optional[str] = None
            async with self._meta_lock:
                if len(self._sessions) + self._creating_sessions < self.config.max_sessions:
                    self._creating_sessions += 1
                    return
                idle_candidates = [
                    (s.last_used, sid) for sid, s in self._sessions.items() if s.state == "IDLE"
                ]
                if idle_candidates:
                    idle_candidates.sort()
                    victim_sid = idle_candidates[0][1]
                    victim_state = "IDLE"
                else:
                    susp_candidates = [
                        (s.last_used, sid)
                        for sid, s in self._sessions.items()
                        if s.state == "SUSPENDED_TOOL"
                    ]
                    if susp_candidates:
                        susp_candidates.sort()
                        victim_sid = susp_candidates[0][1]
                        victim_state = "SUSPENDED_TOOL"
            if victim_sid is None or victim_state is None:
                raise AcpProcessError("Maximum concurrent active ACP sessions reached", code=503)
            if victim_state == "IDLE":
                if await self._demote_or_destroy_idle_session(victim_sid, policy=policy, reason="capacity"):
                    self._cache_stats["evicted_lru"] += 1
            else:
                if await self._destroy_session(
                    victim_sid,
                    cancel_first=True,
                    expected_states={victim_state},
                ):
                    self._cache_stats["evicted_lru"] += 1

    async def _destroy_session(
        self,
        session_id: str,
        *,
        cancel_first: bool,
        expected_states: Optional[Set[str]] = None,
        require_dead_proc: bool = False,
        expected_session: Optional[ManagedSession] = None,
        expected_state_seq: Optional[int] = None,
        expected_history_hash: Optional[str] = None,
    ) -> bool:
        """Atomically detach and tear down a session under a shielded cancel scope. Returns True if detached."""
        with anyio.CancelScope(shield=True):
            async with self._meta_lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return False
                if expected_session is not None and sess is not expected_session:
                    return False
                if expected_states is not None and sess.state not in expected_states:
                    return False
                if expected_state_seq is not None and sess.state_seq != expected_state_seq:
                    return False
                if expected_history_hash is not None and sess.history_hash != expected_history_hash:
                    return False
                if require_dead_proc and sess.proc.alive:
                    return False
                self._sessions.pop(session_id, None)
                if sess.history_hash and self._idle_by_history.get(sess.history_hash) == session_id:
                    self._idle_by_history.pop(sess.history_hash, None)
                for cid in list(sess.suspended_calls.keys()):
                    if self._suspended_by_call_id.get(cid) == session_id:
                        self._suspended_by_call_id.pop(cid, None)
                sess.state = "CLOSED"
                sess.state_seq += 1

            # Never cancel the watchdog task if _destroy_session was invoked BY the watchdog itself (P0-1)!
            wd = sess.suspended_watchdog
            sess.suspended_watchdog = None
            if wd is not None and wd is not asyncio.current_task() and not wd.done():
                wd.cancel()

            for pending in list(sess.suspended_calls.values()):
                if not pending.future.done():
                    pending.future.set_exception(ToolCallCancelledError("Session destroyed"))
            sess.suspended_calls.clear()
            sess.suspended_order = ()
            sess.suspended_signature = ()
            sess.suspended_anchor = ""

            for stray in sess.tool_deque.clear():
                if not stray.future.done():
                    stray.future.set_exception(ToolCallCancelledError("Session destroyed"))

            if sess.mcp_route is not None:
                self.virtual_mcp.unregister_session(sess.mcp_route.route_token)
                sess.mcp_route = None

            async def _cancel_prompt_task() -> None:
                if sess.active_turn is None:
                    return
                pt = sess.active_turn.prompt_task
                if not pt.done():
                    pt.cancel()
                    try:
                        await pt
                    except (asyncio.CancelledError, Exception):
                        pass
                elif not pt.cancelled():
                    # Retrieve any stored exception to avoid "Task exception was never retrieved".
                    _ = pt.exception()
                sess.active_turn = None

            # If prompt_task is currently wedged holding _write_lock on stdin backpressure, cancel it FIRST
            # so cancel_session / close_session cannot self-deadlock waiting for _write_lock.
            if sess.proc.is_write_locked:
                await _cancel_prompt_task()

            if cancel_first:
                await sess.proc.cancel_session(session_id)

            await _cancel_prompt_task()
            await sess.proc.close_session(session_id)
            return True

    async def _create_session(
        self,
        req: CanonicalRequest,
        *,
        outbound_req: Optional[CanonicalRequest] = None,
        prompt_settings: Optional[PromptProtectionSettings] = None,
        session_policy: Optional[SessionPolicySettings] = None,
        sticky_account_id: Optional[str] = None,
        sticky_strict: bool = False,
        sticky_hit_out: Optional[List[bool]] = None,
        conv_root_key: str = "",
        conv_root_explicit: bool = False,
        exclude_account_ids: Optional[Set[str]] = None,
        allow_excluded_fallback: bool = True,
        attempted_account_out: Optional[List[str]] = None,
        attempted_epoch_out: Optional[List[int]] = None,
        attempted_identity_out: Optional[List[Tuple[float, float, str]]] = None,
    ) -> ManagedSession:
        await self._reserve_session_slot()
        out_req = outbound_req or req
        eff_settings = prompt_settings or self._current_prompt_settings()
        eff_policy = session_policy or self._current_session_policy()
        has_tools = bool(out_req.tools)
        proc: Optional[AcpProcess] = None
        mcp_route: Optional[RegisteredMcpRoute] = None
        sid = ""
        registered = False
        account_id = ""
        account_state_epoch: Optional[int] = None
        account_identity: Optional[Tuple[float, float, str]] = None
        counted_account = ""
        create_started_at = time.monotonic()

        try:
            if self.account_manager is not None:
                account_id, chosen_pool = await self.account_manager.select_pool_for_request(
                    sticky_account_id=sticky_account_id,
                    sticky_strict=sticky_strict,
                    active_counts=self.account_session_counts(),
                    busy_counts=self.account_busy_counts(),
                    exclude_account_ids=exclude_account_ids,
                    allow_excluded_fallback=allow_excluded_fallback,
                    sticky_hit_out=sticky_hit_out,
                )
                if account_id:
                    account_state_epoch = self.account_manager.get_account_state_epoch(account_id)
                    account_identity = self.account_manager.get_account_identity(account_id)
            else:
                account_id, chosen_pool = DEFAULT_ACCOUNT_ID, self.pool
            local_acct_epoch = 0
            if account_id:
                async with self._meta_lock:
                    local_acct_epoch = self._account_epochs.get(account_id, 0)
                    self._creating_counts[account_id] = self._creating_counts.get(account_id, 0) + 1
                    counted_account = account_id
            if attempted_account_out is not None and account_id:
                attempted_account_out[:] = [account_id]
            if attempted_epoch_out is not None and account_state_epoch is not None:
                attempted_epoch_out[:] = [account_state_epoch]
            if attempted_identity_out is not None and account_identity is not None:
                attempted_identity_out[:] = [account_identity]
            proc = await (chosen_pool.get_tool_process() if has_tools else chosen_pool.get_chat_process())
            tool_deque: NotifyDeque[PendingToolCall] = NotifyDeque()
            mcp_servers: List[Dict[str, Any]] = []
            if has_tools:
                mcp_mapper = ToolNameMapper(server_name="vt")
                mcp_tools: List[ToolDef] = []
                for t in out_req.tools:
                    mname = mcp_mapper.register(t.original_name)
                    mcp_tools.append(
                        ToolDef(
                            original_name=t.original_name,
                            mcp_name=mname,
                            description=t.description,
                            input_schema=t.input_schema,
                            oneshot=t.oneshot,
                        )
                    )
                mcp_route = self.virtual_mcp.register_session(
                    mcp_tools,
                    mcp_mapper,
                    # SessionManager's per-dispatch watchdog enforces exact `tool_wait_timeout`;
                    # VirtualMCPServer keeps a wide backstop so late-coalesced calls don't expire early.
                    safety_timeout=self._mcp_safety_timeout(eff_policy),
                    on_tool_call=tool_deque.push,
                )
                mcp_servers = self.virtual_mcp.build_acp_mcp_config(mcp_route.route_token)

            sys_append = ""
            offload_flags_out: List[bool] = []
            if self.config.system_prompt_mode == "meta_append":
                approx_chars = (
                    len(out_req.system_prompt)
                    + sum(
                        len(m.text) + sum(len(tr.content) for tr in m.tool_results)
                        for m in out_req.messages
                    )
                    + sum(len(t.description) for t in (out_req.all_tools or out_req.tools))
                )
                if approx_chars >= 65536:
                    sys_append = await asyncio.to_thread(
                        build_system_prompt_append,
                        out_req,
                        text_transform=None,
                        offload_large_context=True,
                        offload_flags_out=offload_flags_out,
                        history_tool_result_max_chars=self.config.history_tool_result_max_chars,
                    )
                else:
                    sys_append = build_system_prompt_append(
                        out_req,
                        text_transform=None,
                        offload_large_context=True,
                        offload_flags_out=offload_flags_out,
                        history_tool_result_max_chars=self.config.history_tool_result_max_chars,
                    )

            res = await proc.new_session(
                mcp_servers=mcp_servers,
                system_prompt_append=sys_append,
            )
            self._update_cached_models_from_session_res(res)
            if self.account_manager is not None:
                await self.account_manager.record_session_metadata(account_id, res)
            sid = str(res.get("sessionId") or "")
            if not sid:
                raise AcpProcessError("ACP session/new returned empty sessionId")

            current_model = ""
            current_thought = ""
            model_opt_id = "model"
            thought_opt_id = "thought_level"
            raw_cfg_opts = res.get("configOptions")
            valid_thoughts: Optional[set[str]] = set() if isinstance(raw_cfg_opts, list) and raw_cfg_opts else None
            for opt in raw_cfg_opts or []:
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

            target_model = req.model_spec.acp_model
            if target_model and target_model != current_model:
                set_res = await proc.set_config_option(sid, model_opt_id, target_model)
                if isinstance(set_res.get("configOptions"), list):
                    # Reset before scanning so models WITHOUT thought_level don't inherit stale options (P1-6).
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

            target_thought = _resolve_target_thought(req.model_spec.thought_level, valid_thoughts)
            if target_thought and target_thought != current_thought:
                await proc.set_config_option(sid, thought_opt_id, target_thought)

            sess = ManagedSession(
                session_id=sid,
                proc=proc,
                model=target_model or current_model,
                thought_level=target_thought or current_thought or None,
                system_prompt=req.system_prompt,
                has_tools=has_tools,
                tool_deque=tool_deque,
                requested_thought_level=req.model_spec.thought_level,
                tools_fingerprint=req.tools_fingerprint,
                tool_choice_mode=req.tool_choice_mode,
                tool_choice_name=req.tool_choice_name,
                account_id=account_id,
                account_state_epoch=account_state_epoch,
                account_identity=account_identity,
                account_mgr_epoch=local_acct_epoch,
                mcp_route=mcp_route,
                state="RUNNING",
                fresh_offload_flags=(
                    (offload_flags_out[0], offload_flags_out[1]) if len(offload_flags_out) == 2 else None
                ),
                prompt_settings=eff_settings,
                prompt_settings_digest=prompt_settings_digest(eff_settings),
                api_token_id=req.api_token_id,
                conv_root_key=conv_root_key,
                conv_root_explicit=conv_root_explicit,
                msg_count=len(req.messages),
                text_chars=self._estimate_request_chars(req),
                system_hash=req.system_prompt_hash(),
                model_opt_id=model_opt_id,
                thought_opt_id=thought_opt_id,
                valid_thoughts=valid_thoughts,
            )
            async with self._meta_lock:
                if self._stopped or (account_id and self._account_epochs.get(account_id, 0) != local_acct_epoch):
                    raise AcpProcessError("Account torn down during session/new", code=503)
                self._sessions[sid] = sess
                self._creating_sessions = max(0, self._creating_sessions - 1)
                if counted_account:
                    rem_c = self._creating_counts.get(counted_account, 0) - 1
                    if rem_c > 0:
                        self._creating_counts[counted_account] = rem_c
                    else:
                        self._creating_counts.pop(counted_account, None)
                registered = True
            return sess
        except BaseException as exc:
            if (
                not isinstance(exc, asyncio.CancelledError)
                and self.account_manager is not None
                and account_id
            ):
                with anyio.CancelScope(shield=True):
                    await self.account_manager.record_request_outcome(
                        account_id,
                        ok=False,
                        error=str(exc),
                        protocol=req.protocol,
                        model=req.model_spec.requested_model,
                        started_at=create_started_at,
                    )
            with anyio.CancelScope(shield=True):
                if not registered:
                    async with self._meta_lock:
                        self._creating_sessions = max(0, self._creating_sessions - 1)
                        if counted_account:
                            rem_c = self._creating_counts.get(counted_account, 0) - 1
                            if rem_c > 0:
                                self._creating_counts[counted_account] = rem_c
                            else:
                                self._creating_counts.pop(counted_account, None)
                if mcp_route is not None:
                    self.virtual_mcp.unregister_session(mcp_route.route_token)
                if sid and proc is not None:
                    await proc.close_session(sid)
            raise

    @staticmethod
    def _tool_batch_signature(records: Sequence[ToolCallRecord]) -> Tuple[Tuple[str, str], ...]:
        return tuple(
            (tc.name, json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False))
            for tc in records
        )

    @staticmethod
    def _conversation_anchor(messages: Sequence[CanonicalMessage], tools_fingerprint: str) -> str:
        """Stable ID-agnostic conversation anchor (excludes system_prompt and call_ids so dynamic timestamps & rewritten IDs match)."""
        serialized = [
            {
                "role": m.role,
                "text": m.hash_text if m.hash_text is not None else m.text,
                "images": (
                    list(m.image_digests)
                    if m.image_digests
                    else [hashlib.sha256(img.data_b64.encode("ascii")).hexdigest()[:16] for img in m.images]
                ),
                "tool_calls": [
                    {"name": tc.name, "args": tc.arguments}
                    for tc in m.tool_calls
                ],
                "tool_results": [
                    {"content": tr.content, "err": tr.is_error}
                    for tr in m.tool_results
                ],
            }
            for m in messages
        ]
        blob = json.dumps(
            {"tools": tools_fingerprint, "messages": serialized},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _find_preceding_assistant_tool_calls(req: CanonicalRequest) -> Tuple[int, Tuple[ToolCallRecord, ...]]:
        """Locate the assistant message index and tool_calls immediately preceding the trailing tool_results batch."""
        idx = len(req.messages) - 1
        seen_tool_results = False
        while idx >= 0:
            msg = req.messages[idx]
            if msg.role == "tool":
                seen_tool_results = True
                idx -= 1
                continue
            if msg.role in ("user", "system"):
                if msg.tool_results:
                    seen_tool_results = True
                    idx -= 1
                    continue
                if not seen_tool_results:
                    idx -= 1
                    continue
            break
        if idx >= 0 and req.messages[idx].role == "assistant" and req.messages[idx].tool_calls:
            return idx, req.messages[idx].tool_calls
        return -1, ()

    def _find_unique_signature_candidates_locked(
        self,
        req: CanonicalRequest,
        prev_asst_idx: int,
        prev_tcs: Sequence[ToolCallRecord],
        eff_settings: PromptProtectionSettings,
    ) -> List[ManagedSession]:
        if prev_asst_idx < 0 or not prev_tcs:
            return []
        req_sig = self._tool_batch_signature(prev_tcs)
        req_anchor = self._conversation_anchor(req.messages[:prev_asst_idx], req.tools_fingerprint)
        return [
            s
            for s in self._sessions.values()
            if (
                s.state == "SUSPENDED_TOOL"
                and s.proc.alive
                and s.active_turn is not None
                and not s.active_turn.prompt_task.done()
                and s.model == req.model_spec.acp_model
                and s.requested_thought_level == req.model_spec.thought_level
                and s.tools_fingerprint == req.tools_fingerprint
                and s.tool_choice_mode == req.tool_choice_mode
                and s.tool_choice_name == req.tool_choice_name
                and s.api_token_id == req.api_token_id
                and (s.prompt_settings is None or s.prompt_settings == eff_settings)
                and s.suspended_calls
                and s.suspended_signature == req_sig
                and s.suspended_anchor == req_anchor
                and len(s.suspended_order) == len(prev_tcs)
                and all(not p.future.done() for p in s.suspended_calls.values())
            )
        ]

    async def _try_claim_suspended_session(
        self,
        req: CanonicalRequest,
        *,
        prompt_settings: Optional[PromptProtectionSettings] = None,
    ) -> Optional[Tuple[ManagedSession, Dict[str, ToolResultItem]]]:
        """Claim a suspended tool session when trailing tool_results answer all live pending calls cleanly."""
        if not req.trailing_tool_results:
            async with self._meta_lock:
                active_susp = sum(1 for s in self._sessions.values() if s.state == "SUSPENDED_TOOL")
            if active_susp > 0 and any(m.role == "tool" or m.tool_results for m in req.messages):
                log.info(
                    "Suspended tool resume skipped: no trailing tool_results (active_suspended=%d, last_role=%s)",
                    active_susp,
                    req.messages[-1].role if req.messages else "none",
                )
            return None

        provided = {tr.call_id: tr for tr in req.trailing_tool_results}
        prev_asst_idx, prev_tcs = self._find_preceding_assistant_tool_calls(req)

        # If trailing user/system addendum carries images, we cannot inject images into a pure text MCP tool result;
        # tear down only sessions matched by verified call_id (never via ID-less signature) and fall back to replay.
        if req.trailing_addendum_has_images:
            stale_sids: Set[str] = set()
            async with self._meta_lock:
                for c in provided:
                    if c in self._suspended_by_call_id:
                        cand_sid = self._suspended_by_call_id[c]
                        cand_sess = self._sessions.get(cand_sid)
                        if cand_sess is not None and cand_sess.api_token_id == req.api_token_id:
                            stale_sids.add(cand_sid)
            for sid in stale_sids:
                await self._destroy_session(sid, cancel_first=True, expected_states={"SUSPENDED_TOOL"})
            return None

        stale_to_destroy: List[str] = []
        claimed: Optional[ManagedSession] = None
        resolved_map: Dict[str, ToolResultItem] = {}
        match_mode = ""
        eff_settings = prompt_settings or self._current_prompt_settings()

        async with self._meta_lock:
            matched_sids = {
                self._suspended_by_call_id[cid]
                for cid in provided
                if cid in self._suspended_by_call_id
                and (
                    (cand_s := self._sessions.get(self._suspended_by_call_id[cid])) is not None
                    and cand_s.api_token_id == req.api_token_id
                )
            }

            if len(matched_sids) == 1:
                sid = next(iter(matched_sids))
                sess = self._sessions.get(sid)
                if (
                    sess is not None
                    and sess.state == "SUSPENDED_TOOL"
                    and sess.proc.alive
                    and sess.active_turn is not None
                    and not sess.active_turn.prompt_task.done()
                    and sess.model == req.model_spec.acp_model
                    and sess.requested_thought_level == req.model_spec.thought_level
                    and sess.tools_fingerprint == req.tools_fingerprint
                    and sess.tool_choice_mode == req.tool_choice_mode
                    and sess.tool_choice_name == req.tool_choice_name
                    and sess.api_token_id == req.api_token_id
                    and (sess.prompt_settings is None or sess.prompt_settings == eff_settings)
                    and sess.suspended_calls
                    and set(sess.suspended_calls.keys()).issubset(provided.keys())
                    and all(not p.future.done() for p in sess.suspended_calls.values())
                ):
                    for cid in list(sess.suspended_calls.keys()):
                        self._suspended_by_call_id.pop(cid, None)
                    sess.state = "RUNNING"
                    sess.state_seq += 1
                    sess.last_used = time.monotonic()
                    wd = sess.suspended_watchdog
                    sess.suspended_watchdog = None
                    if wd is not None and not wd.done():
                        wd.cancel()
                    claimed = sess
                    resolved_map = {cid: provided[cid] for cid in sess.suspended_calls}
                    match_mode = "call_id"
                else:
                    stale_to_destroy.append(sid)
            elif len(matched_sids) > 1:
                stale_to_destroy.extend(matched_sids)
            elif self.config.allow_signature_tool_resume:
                # Opt-in fallback when an intermediary single-tenant proxy rewrites tool_call_ids:
                # match uniquely by (model, thought_level, conversation_anchor, tool_name, canonical_args)
                # AND require every preceding tool_call's ID to be present in `provided` with exact cardinality.
                if (
                    prev_tcs
                    and len(prev_tcs) == len(req.trailing_tool_results)
                    and len(provided) == len(prev_tcs)
                    and all(tc.call_id in provided for tc in prev_tcs)
                ):
                    sig_candidates = self._find_unique_signature_candidates_locked(
                        req, prev_asst_idx, prev_tcs, eff_settings
                    )
                    if len(sig_candidates) == 1:
                        sess = sig_candidates[0]
                        mapped: Dict[str, ToolResultItem] = {
                            susp_cid: provided[prev_tc.call_id]
                            for susp_cid, prev_tc in zip(sess.suspended_order, prev_tcs)
                        }
                        for cid in list(sess.suspended_calls.keys()):
                            self._suspended_by_call_id.pop(cid, None)
                        sess.state = "RUNNING"
                        sess.state_seq += 1
                        sess.last_used = time.monotonic()
                        wd = sess.suspended_watchdog
                        sess.suspended_watchdog = None
                        if wd is not None and not wd.done():
                            wd.cancel()
                        claimed = sess
                        resolved_map = mapped
                        match_mode = "signature"
                    elif self._suspended_by_call_id:
                        log.info(
                            "Suspended tool resume missed: active_suspended=%d, trailing_count=%d, sig_candidates=%d",
                            sum(1 for s in self._sessions.values() if s.state == "SUSPENDED_TOOL"),
                            len(req.trailing_tool_results),
                            len(sig_candidates),
                        )

        for sid in stale_to_destroy:
            await self._destroy_session(sid, cancel_first=True, expected_states={"SUSPENDED_TOOL"})

        if claimed is None:
            return None

        # Sanitize tool results and trailing addendum BEFORE checking agy's ~4.7 KB inline MCP cap.
        for cid, orig in list(resolved_map.items()):
            if orig.content:
                san_content, _ = sanitize_runtime_text(orig.content, eff_settings)
                if san_content != orig.content:
                    resolved_map[cid] = ToolResultItem(
                        call_id=orig.call_id,
                        content=san_content,
                        is_error=orig.is_error,
                    )

        # If client attached extra trailing text (e.g. Anthropic [tool_result, <system-reminder>] or
        # OpenAI [tool, system/user] without images), sanitize Track-1/2 prompt content and append to last tool result.
        if req.trailing_addendum_text and claimed.suspended_order:
            last_cid = claimed.suspended_order[-1]
            if last_cid in resolved_map:
                san_addendum = sanitize_trailing_addendum_text(
                    req.trailing_addendum_text,
                    eff_settings,
                    items=req.trailing_addendum_items,
                )
                if san_addendum.strip():
                    orig = resolved_map[last_cid]
                    sep = "\n\n" if orig.content else ""
                    resolved_map[last_cid] = ToolResultItem(
                        call_id=orig.call_id,
                        content=f"{orig.content}{sep}[Additional Context]:\n{san_addendum}",
                        is_error=orig.is_error,
                    )

        # agy acp 1.5.21+ truncates MCP `tools/call` outputs above ~4.7 KB into an unreadable output.txt
        # file when minimal-gateway disables read_file (`tools: []`). Whenever any tool result exceeds the safe
        # inline MCP cap (regardless of system_prompt_mode), tear down the suspended session and replay fresh
        # with the full untruncated tool result.
        max_chars = 0
        max_bytes = 0
        for tr in resolved_map.values():
            if tr.content:
                c_len = len(tr.content)
                if c_len > max_chars:
                    max_chars = c_len
                b_len = len(tr.content.encode("utf-8"))
                if b_len > max_bytes:
                    max_bytes = b_len
        if max_chars > MCP_INLINE_TOOL_RESULT_MAX_CHARS or max_bytes > MCP_INLINE_TOOL_RESULT_MAX_BYTES:
            log.info(
                "Tool result (%d chars / %d bytes) exceeds agy inline MCP cap; tearing down suspended session %s for untruncated fresh replay",
                max_chars,
                max_bytes,
                claimed.session_id[:8],
            )
            await self._destroy_session(claimed.session_id, cancel_first=True)
            return None

        log.info(
            "Resumed suspended tool session %s via %s match (calls=%d, addendum=%s)",
            claimed.session_id[:8],
            match_mode,
            len(resolved_map),
            bool(req.trailing_addendum_text),
        )
        return claimed, resolved_map

    async def _try_resume_disk_session(
        self,
        req: CanonicalRequest,
        ref: _ResumableSessionRef,
        *,
        outbound_req: Optional[CanonicalRequest] = None,
        prompt_settings: Optional[PromptProtectionSettings] = None,
        session_policy: Optional[SessionPolicySettings] = None,
        conv_root_key: str = "",
        conv_root_explicit: bool = False,
    ) -> Optional[ManagedSession]:
        """Re-open a persisted disk session via ACP `session/resume` without holding any IDLE worker RAM."""
        eff_policy = session_policy or self._current_session_policy()
        eff_prompt = prompt_settings if prompt_settings is not None else ref.prompt_settings
        await self._reserve_session_slot()
        proc: Optional[AcpProcess] = None
        mcp_route: Optional[RegisteredMcpRoute] = None
        registered = False
        resumed = False
        counted_account = ""
        try:
            if self.account_manager is not None:
                acct_id, chosen_pool = await self.account_manager.select_pool_for_request(
                    preferred_account_id=ref.account_id
                )
                account_state_epoch = self.account_manager.get_account_state_epoch(acct_id) if acct_id else None
                account_identity = self.account_manager.get_account_identity(acct_id) if acct_id else None
            else:
                acct_id, chosen_pool = DEFAULT_ACCOUNT_ID, self.pool
                account_state_epoch = None
                account_identity = None
            local_acct_epoch = 0
            if acct_id:
                async with self._meta_lock:
                    local_acct_epoch = self._account_epochs.get(acct_id, 0)
                    self._creating_counts[acct_id] = self._creating_counts.get(acct_id, 0) + 1
                    counted_account = acct_id
            proc = await (chosen_pool.get_tool_process() if ref.has_tools else chosen_pool.get_chat_process())
            tool_deque: NotifyDeque[PendingToolCall] = NotifyDeque()
            mcp_servers: List[Dict[str, Any]] = []
            if ref.has_tools:
                mcp_mapper = ToolNameMapper(server_name="vt")
                mcp_tools: List[ToolDef] = []
                out_tools = (outbound_req or req).tools
                for t in out_tools:
                    mname = mcp_mapper.register(t.original_name)
                    mcp_tools.append(
                        ToolDef(
                            original_name=t.original_name,
                            mcp_name=mname,
                            description=t.description,
                            input_schema=t.input_schema,
                            oneshot=t.oneshot,
                        )
                    )
                mcp_route = self.virtual_mcp.register_session(
                    mcp_tools,
                    mcp_mapper,
                    safety_timeout=self._mcp_safety_timeout(eff_policy),
                    on_tool_call=tool_deque.push,
                )
                mcp_servers = self.virtual_mcp.build_acp_mcp_config(mcp_route.route_token)

            res_resume = await proc.resume_session(ref.session_id, mcp_servers=mcp_servers)
            resumed = True

            # Re-sync model & thought_level when agy reports differing restored defaults or caller changed tier in place.
            model_opt_id = "model"
            thought_opt_id = "thought_level"
            current_model = ""
            current_thought = ""
            raw_cfg_opts = res_resume.get("configOptions") if isinstance(res_resume, dict) else None
            valid_thoughts: Optional[Set[str]] = set() if isinstance(raw_cfg_opts, list) and raw_cfg_opts else None
            for opt in raw_cfg_opts or []:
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

            target_model = req.model_spec.acp_model or ref.model
            if raw_cfg_opts and target_model and target_model != current_model:
                set_res = await proc.set_config_option(ref.session_id, model_opt_id, target_model)
                if isinstance(set_res, dict) and isinstance(set_res.get("configOptions"), list):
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

            target_thought = _resolve_target_thought(req.model_spec.thought_level, valid_thoughts)
            if target_thought and (
                (raw_cfg_opts and target_thought != current_thought)
                or (not raw_cfg_opts and eff_policy.allow_thought_inplace_switch and target_thought != ref.thought_level)
            ):
                await proc.set_config_option(ref.session_id, thought_opt_id, target_thought)
                if target_thought != ref.thought_level:
                    self._cache_stats["thought_inplace_switches"] += 1

            sess = ManagedSession(
                session_id=ref.session_id,
                proc=proc,
                model=target_model,
                thought_level=target_thought or current_thought or ref.thought_level,
                system_prompt=req.system_prompt,
                has_tools=ref.has_tools,
                tool_deque=tool_deque,
                requested_thought_level=req.model_spec.thought_level,
                tools_fingerprint=ref.tools_fingerprint,
                tool_choice_mode=ref.tool_choice_mode,
                tool_choice_name=ref.tool_choice_name,
                account_id=acct_id,
                account_state_epoch=account_state_epoch,
                account_identity=account_identity,
                account_mgr_epoch=local_acct_epoch,
                mcp_route=mcp_route,
                state="RUNNING",
                last_transcript_step_index=ref.last_transcript_step_index,
                last_transcript_byte_offset=ref.last_transcript_byte_offset,
                prompt_settings=eff_prompt,
                prompt_settings_digest=ref.prompt_settings_digest or prompt_settings_digest(eff_prompt),
                api_token_id=ref.api_token_id,
                conv_root_key=conv_root_key or ref.conv_root_key,
                conv_root_explicit=conv_root_explicit,
                msg_count=len(req.messages),
                text_chars=self._estimate_request_chars(req),
                system_hash=req.system_prompt_hash(),
                model_opt_id=model_opt_id,
                thought_opt_id=thought_opt_id,
                valid_thoughts=valid_thoughts,
            )
            async with self._meta_lock:
                if self._stopped or (acct_id and self._account_epochs.get(acct_id, 0) != local_acct_epoch):
                    raise AcpProcessError("Account torn down during session/resume", code=503)
                self._sessions[ref.session_id] = sess
                self._creating_sessions = max(0, self._creating_sessions - 1)
                if counted_account:
                    rem_c = self._creating_counts.get(counted_account, 0) - 1
                    if rem_c > 0:
                        self._creating_counts[counted_account] = rem_c
                    else:
                        self._creating_counts.pop(counted_account, None)
                registered = True
            log.info("Resumed persisted disk session %s on account %s via session/resume", ref.session_id[:8], acct_id)
            return sess
        except BaseException as exc:
            with anyio.CancelScope(shield=True):
                if not registered:
                    async with self._meta_lock:
                        self._creating_sessions = max(0, self._creating_sessions - 1)
                        if counted_account:
                            rem_c = self._creating_counts.get(counted_account, 0) - 1
                            if rem_c > 0:
                                self._creating_counts[counted_account] = rem_c
                            else:
                                self._creating_counts.pop(counted_account, None)
                if mcp_route is not None:
                    self.virtual_mcp.unregister_session(mcp_route.route_token)
                if resumed and not registered and proc is not None:
                    await proc.close_session(ref.session_id)
            if isinstance(exc, Exception):
                log.info("Disk session/resume missed for %s (%s); falling back to fresh session", ref.session_id[:8], exc)
                return None
            raise

    async def _try_claim_idle_session(
        self,
        req: CanonicalRequest,
        *,
        outbound_req: Optional[CanonicalRequest] = None,
        prompt_settings: Optional[PromptProtectionSettings] = None,
        session_policy: Optional[SessionPolicySettings] = None,
        conv_root_key: str = "",
        conv_root_explicit: bool = False,
        hit_kind_out: Optional[List[str]] = None,
        miss_reason_out: Optional[List[str]] = None,
    ) -> Optional[ManagedSession]:
        """Reuse an idle RAM session (`memory`/`hybrid`) or persisted disk session (`resume`/`hybrid`) on prefix match."""
        policy = session_policy or self._current_session_policy()
        reuse_mode = policy.session_reuse

        def _set_miss(reason: str) -> None:
            if miss_reason_out is not None:
                miss_reason_out[:] = [reason]

        if reuse_mode == "off":
            _set_miss("reuse_off")
            return None
        can_mem = reuse_mode in ("memory", "hybrid") and bool(self._idle_by_history)
        can_res = reuse_mode in ("resume", "hybrid") and bool(self._resumable_by_history)
        if not can_mem and not can_res:
            _set_miss("ttl_expired_or_new")
            return None
        if (
            not req.messages
            or req.messages[-1].role != "user"
            or req.messages[-1].tool_results
            or req.trailing_tool_results
        ):
            _set_miss("non_user_tail")
            return None
        out_req = outbound_req or req
        eff_settings = prompt_settings or self._current_prompt_settings()
        eff_digest = prompt_settings_digest(eff_settings)
        # Avoid agy's ~192 KB USER_INPUT cap on oversized single user turns by falling back to fresh meta_append offload.
        if (
            self.config.system_prompt_mode == "meta_append"
            and out_req.messages
            and not out_req.messages[-1].images
            and (
                len(out_req.messages[-1].text) > USER_TAIL_OFFLOAD_BYTES
                or len(out_req.messages[-1].text.encode("utf-8")) > USER_TAIL_OFFLOAD_BYTES
            )
        ):
            _set_miss("oversized_tail")
            return None

        inc_thought = not policy.allow_thought_inplace_switch
        if self._estimate_request_chars(req) >= 65536:
            prefix_key = await asyncio.to_thread(
                req.prefix_hash,
                include_thought_level=inc_thought,
                normalize_assistant_ws=True,
            )
        else:
            prefix_key = req.prefix_hash(
                include_thought_level=inc_thought,
                normalize_assistant_ws=True,
            )
        if not prefix_key:
            _set_miss("empty_prefix")
            return None

        # 1) Try warm IDLE RAM session first (`memory` and `hybrid`).
        if can_mem:
            stale_sid: Optional[str] = None
            claimed: Optional[ManagedSession] = None
            async with self._meta_lock:
                sid = self._idle_by_history.pop(prefix_key, None)
                if sid is not None:
                    sess = self._sessions.get(sid)
                    if sess is not None and sess.state == "IDLE" and sess.proc.alive:
                        if sess.api_token_id != req.api_token_id:
                            self._idle_by_history[prefix_key] = sid
                        elif sess.prompt_settings is not None and sess.prompt_settings != eff_settings:
                            stale_sid = sid
                        else:
                            sess.state = "RUNNING"
                            sess.state_seq += 1
                            sess.history_hash = None
                            sess.last_used = time.monotonic()
                            if conv_root_key and not sess.conv_root_key:
                                sess.conv_root_key = conv_root_key
                                sess.conv_root_explicit = conv_root_explicit
                            claimed = sess
            if stale_sid is not None:
                await self._destroy_session(stale_sid, cancel_first=False, expected_states={"IDLE"})
                _set_miss("prompt_settings_changed")
                return None
            if claimed is not None:
                if claimed.mcp_route is not None:
                    claimed.mcp_route.safety_timeout = self._mcp_safety_timeout(policy)
                if policy.allow_thought_inplace_switch and req.model_spec.thought_level != claimed.requested_thought_level:
                    target_thought = _resolve_target_thought(req.model_spec.thought_level, claimed.valid_thoughts)
                    if target_thought and target_thought != claimed.thought_level:
                        try:
                            await claimed.proc.set_config_option(
                                claimed.session_id,
                                claimed.thought_opt_id,
                                target_thought,
                            )
                            claimed.thought_level = target_thought
                            claimed.requested_thought_level = req.model_spec.thought_level
                            self._cache_stats["thought_inplace_switches"] += 1
                        except BaseException as exc:
                            with anyio.CancelScope(shield=True):
                                await self._destroy_session(claimed.session_id, cancel_first=False, expected_session=claimed)
                            if not isinstance(exc, Exception):
                                raise
                            log.info(
                                "In-place thought_level switch failed on session %s (%s); rebuilding session",
                                claimed.session_id[:8],
                                exc,
                            )
                            _set_miss("thought_switch_failed")
                            return None
                    else:
                        claimed.requested_thought_level = req.model_spec.thought_level
                if hit_kind_out is not None:
                    hit_kind_out[:] = ["mem_hit"]
                return claimed

        # 2) Try zero-RAM persisted disk session via ACP `session/resume` (`resume` and `hybrid`).
        if can_res:
            res_ttl = self._effective_resume_ttl(policy)
            now_wall = time.time()
            async with self._meta_lock:
                ref = self._resumable_by_history.pop(prefix_key, None)
                if ref is not None:
                    self._schedule_index_flush_locked()
            if ref is not None:
                if ref.api_token_id != req.api_token_id:
                    async with self._meta_lock:
                        self._resumable_by_history[prefix_key] = ref
                    _set_miss("tenant_mismatch")
                    return None
                if res_ttl <= 0 or (now_wall - ref.created_at_wall) > res_ttl:
                    _set_miss("ttl_expired_or_new")
                    return None
                if ref.prompt_settings is not None:
                    if ref.prompt_settings != eff_settings:
                        _set_miss("prompt_settings_changed")
                        return None
                elif ref.prompt_settings_digest != eff_digest:
                    _set_miss("prompt_settings_changed")
                    return None
                resumed_sess = await self._try_resume_disk_session(
                    req,
                    ref,
                    outbound_req=out_req,
                    prompt_settings=eff_settings,
                    session_policy=policy,
                    conv_root_key=conv_root_key,
                    conv_root_explicit=conv_root_explicit,
                )
                if resumed_sess is not None:
                    if hit_kind_out is not None:
                        hit_kind_out[:] = ["resume_hit"]
                    return resumed_sess
                _set_miss("resume_failed")
                return None

        _set_miss(await self._classify_prefix_miss_reason(req, conv_root_key))
        return None

    async def _classify_prefix_miss_reason(self, req: CanonicalRequest, conv_root_key: str) -> str:
        if not conv_root_key:
            return "prefix_diverged"
        req_sys_hash = req.system_prompt_hash()
        async with self._meta_lock:
            b = self._sticky_by_root.get(conv_root_key)
            if b is None or b.api_token_id != req.api_token_id:
                return "ttl_expired_or_new"
            sess = self._sessions.get(b.last_session_id)
            if sess is not None and sess.api_token_id == req.api_token_id:
                if sess.model != req.model_spec.acp_model:
                    return "model_changed"
                if sess.tools_fingerprint != req.tools_fingerprint:
                    return "tools_changed"
                if sess.system_hash != req_sys_hash:
                    return "system_changed"
                return "prefix_diverged"
            if b.last_system_hash != req_sys_hash:
                return "system_changed"
            return "prefix_diverged"

    async def _lookup_sticky_account(self, conv_root_key: str, api_token_id: str, policy: SessionPolicySettings) -> str:
        if policy.account_sticky_mode == "off" or not conv_root_key or policy.account_sticky_ttl <= 0:
            return ""
        now_wall = time.time()
        async with self._meta_lock:
            b = self._sticky_by_root.get(conv_root_key)
            if b is None or b.api_token_id != api_token_id:
                return ""
            if not math.isfinite(b.updated_at_wall) or (now_wall - b.updated_at_wall) > policy.account_sticky_ttl:
                self._sticky_by_root.pop(conv_root_key, None)
                self._schedule_index_flush_locked()
                return ""
            self._sticky_by_root.move_to_end(conv_root_key)
            return b.account_id

    async def _record_sticky_binding(
        self,
        sess: ManagedSession,
        req: CanonicalRequest,
        *,
        policy: SessionPolicySettings,
        extra_assistant_chars: int = 0,
        extra_messages: int = 0,
    ) -> None:
        track_sticky = (policy.account_sticky_mode != "off" and policy.account_sticky_ttl > 0) or policy.retire_on_compaction
        if not track_sticky or not sess.account_id:
            return
        root_key = sess.conv_root_key
        is_exp = sess.conv_root_explicit
        if not root_key:
            root_key, is_exp = self._binding_root_key_for_save(req)
            sess.conv_root_key = root_key
            sess.conv_root_explicit = is_exp
        if not root_key:
            return
        msg_cnt = len(req.messages) + extra_messages
        txt_chars = self._estimate_request_chars(req) + max(0, extra_assistant_chars)
        sys_hash = req.system_prompt_hash()
        sess.msg_count = msg_cnt
        sess.text_chars = txt_chars
        sess.system_hash = sys_hash
        async with self._meta_lock:
            if (
                self._stopped
                or sess.state == "CLOSED"
                or self._account_epochs.get(sess.account_id, 0) != sess.account_mgr_epoch
            ):
                return
            prev = self._sticky_by_root.get(root_key)
            # Never let a single-turn non-tool helper request (e.g. title generator sharing metadata.user_id)
            # overwrite the tracked main tool-enabled session account or compaction pointer—even after helper failover.
            if (
                prev is not None
                and prev.api_token_id == req.api_token_id
                and prev.last_has_tools
                and not sess.has_tools
                and len(req.messages) <= 1
                and prev.last_system_hash != sys_hash
            ):
                self._sticky_by_root[root_key] = replace(prev, updated_at_wall=time.time())
            else:
                self._sticky_by_root[root_key] = _StickyAccountBinding(
                    account_id=sess.account_id,
                    explicit=is_exp,
                    last_session_id=sess.session_id,
                    last_msg_count=msg_cnt,
                    last_text_chars=txt_chars,
                    last_has_tools=sess.has_tools,
                    last_system_hash=sys_hash,
                    api_token_id=req.api_token_id,
                    updated_at_wall=time.time(),
                )
            self._sticky_by_root.move_to_end(root_key)
            cap_sticky = max(512, int(self.config.max_sessions) * 8)
            while len(self._sticky_by_root) > cap_sticky:
                self._sticky_by_root.popitem(last=False)
            if policy.account_sticky_mode != "off" and policy.account_sticky_ttl > 0:
                self._schedule_index_flush_locked()

    async def _maybe_retire_compacted_session(
        self,
        req: CanonicalRequest,
        *,
        has_tools: bool,
        conv_root_key: str,
        conv_root_explicit: bool,
        policy: SessionPolicySettings,
    ) -> bool:
        """Retire an obsolete bloated IDLE/resumable session when a matching conversation shrinks after client compaction.

        Guards strictly on tenant, `has_tools`, and `system_hash` (or multi-turn explicit key) so lightweight
        single-turn helper calls (e.g. title generation) never kill a resident main session.
        """
        if not policy.retire_on_compaction or not conv_root_key:
            return False
        cur_msg_count = len(req.messages)
        cur_text_chars = self._estimate_request_chars(req)
        req_sys_hash = req.system_prompt_hash()
        old_sid = ""
        removed_res = 0
        async with self._meta_lock:
            b = self._sticky_by_root.get(conv_root_key)
            if b is None or b.api_token_id != req.api_token_id or not b.last_session_id:
                return False
            if b.last_has_tools != has_tools:
                return False
            if b.last_system_hash != req_sys_hash and not (
                conv_root_explicit and (cur_msg_count >= 2 or (cur_msg_count == 1 and has_tools))
            ):
                return False
            was_substantial = b.last_msg_count >= 4 or b.last_text_chars >= 6000
            shrank_sharply = cur_msg_count < b.last_msg_count and (
                cur_text_chars <= int(b.last_text_chars * 0.65)
                or cur_msg_count <= max(2, b.last_msg_count // 2)
            )
            if not (was_substantial and shrank_sharply):
                return False
            old_sid = b.last_session_id
            self._mark_session_retired_locked(old_sid)
            for hk in [k for k, ref in self._resumable_by_history.items() if ref.session_id == old_sid]:
                self._resumable_by_history.pop(hk, None)
                removed_res += 1
            if removed_res:
                self._schedule_index_flush_locked()
        closed_idle = await self._destroy_session(old_sid, cancel_first=False, expected_states={"IDLE"})
        if closed_idle or removed_res:
            self._cache_stats["compaction_retired"] += 1
            log.info(
                "Retired compacted session %s (closed_idle=%s removed_res=%d msgs=%d chars=%d)",
                old_sid[:8],
                closed_idle,
                removed_res,
                cur_msg_count,
                cur_text_chars,
            )
            return True
        return False

    @staticmethod
    def _is_account_disabled_exc(exc: AcpProcessError) -> bool:
        if isinstance(exc.data, dict) and bool(exc.data.get("account_disabled")):
            return True
        return is_account_disabled_error_text(str(exc))

    async def stream_turn(self, req: CanonicalRequest) -> AsyncIterator[TurnEvent]:
        """Execute or resume a single API request turn and yield streaming TurnEvents."""
        eff_settings = self._effective_prompt_settings(req)
        eff_policy = self._current_session_policy()

        # 1) Fast path A: Resume an active suspended Virtual MCP tool call batch inside the SAME ACP turn.
        # INVARIANT: `sess.active_turn` (and its 5 usage counters) MUST survive across SUSPENDED_TOOL and NEVER be recreated here.
        suspended_claim = await self._try_claim_suspended_session(req, prompt_settings=eff_settings)
        if suspended_claim is not None:
            sess, provided_results = suspended_claim
            assert sess.active_turn is not None
            assert not sess.active_turn.prompt_task.done()
            for cid, pending in list(sess.suspended_calls.items()):
                tr = provided_results[cid]
                if not pending.future.done():
                    pending.future.set_result(ToolCallResolution(content=tr.content, is_error=tr.is_error))
            sess.suspended_calls.clear()
            sess.suspended_order = ()
            sess.suspended_signature = ()
            sess.suspended_anchor = ""
            inner = self._consume_active_turn(sess, req, session_policy=eff_policy)
            try:
                async for ev in inner:
                    yield ev
            except AcpProcessError as turn_exc:
                if self._is_account_disabled_exc(turn_exc):
                    if self.account_manager is not None and sess.account_id:
                        with anyio.CancelScope(shield=True):
                            await self.account_manager.disable_account_for_upstream_ban(
                                sess.account_id,
                                reason=str(turn_exc),
                                expected_identity=sess.account_identity,
                                expected_epoch=sess.account_state_epoch,
                            )
                    raise AcpProcessError(
                        "Upstream ACP account disabled during resumed tool turn",
                        code=503,
                    ) from turn_exc
                if (
                    turn_exc.code not in (400, 401, 403, 404, 429, 503, 504)
                    and classify_upstream_error_code(str(turn_exc)) == 429
                ):
                    raise AcpProcessError(str(turn_exc), code=429, data=turn_exc.data) from turn_exc
                raise
            finally:
                with anyio.CancelScope(shield=True):
                    await inner.aclose()
            return

        # Run optional coding-client prompt cleanup (WAF / client identity / tool scrubbing) ONCE.
        out_req, _ = await self._sanitize_request_for_outbound(req, eff_settings)

        conv_root_key, conv_root_explicit = req.conversation_root_key()

        # 2) Fast path B: Multi-turn prefix reuse on an existing idle/resumable ACP session.
        hit_kind_box: List[str] = []
        miss_reason_box: List[str] = []
        reused_sess = await self._try_claim_idle_session(
            req,
            outbound_req=out_req,
            prompt_settings=eff_settings,
            session_policy=eff_policy,
            conv_root_key=conv_root_key,
            conv_root_explicit=conv_root_explicit,
            hit_kind_out=hit_kind_box,
            miss_reason_out=miss_reason_box,
        )
        sticky_account_id = ""
        if reused_sess is not None:
            hk_kind = hit_kind_box[0] if hit_kind_box else "mem_hit"
            self._cache_stats[hk_kind] = self._cache_stats.get(hk_kind, 0) + 1
            if eff_policy.account_sticky_mode == "strict" and reused_sess.account_id:
                sticky_account_id = reused_sess.account_id
        else:
            miss_reason = miss_reason_box[0] if miss_reason_box else "ttl_expired_or_new"
            if await self._maybe_retire_compacted_session(
                req,
                has_tools=bool(out_req.tools),
                conv_root_key=conv_root_key,
                conv_root_explicit=conv_root_explicit,
                policy=eff_policy,
            ):
                miss_reason = "compaction_detected"
            if len(req.messages) >= 2 and eff_policy.session_reuse != "off":
                self._bump_miss_reason(miss_reason)
            sticky_account_id = await self._lookup_sticky_account(conv_root_key, req.api_token_id, eff_policy)
        sticky_strict = eff_policy.account_sticky_mode == "strict" and bool(sticky_account_id)
        ready_accts = self.account_manager.ready_account_count() if self.account_manager is not None else 1
        max_failover_attempts = min(3, ready_accts) if ready_accts >= 2 else 1
        max_total_attempts = (min(32, max(max_failover_attempts, ready_accts)) if ready_accts >= 2 else 1) + (
            1 if reused_sess is not None else 0
        )
        failed_accounts: Set[str] = set()
        rate_limit_failovers = 0
        non_ban_failovers = 0
        same_acct_cold_retried = False
        orig_reused_acct = reused_sess.account_id if reused_sess is not None else ""

        for attempt_idx in range(max_total_attempts):
            sess = reused_sess if attempt_idx == 0 else None
            incremental = sess is not None
            used_sticky_pin = False

            # 3) Cold path: Spawn a fresh ACP session (preferring sticky account when bound; excluding failed accounts).
            if sess is None:
                attempted_acct: List[str] = []
                attempted_epoch: List[int] = []
                attempted_identity: List[Tuple[float, float, str]] = []
                sticky_hit_box: List[bool] = []
                try:
                    sess = await self._create_session(
                        req,
                        outbound_req=out_req,
                        prompt_settings=eff_settings,
                        session_policy=eff_policy,
                        sticky_account_id=sticky_account_id or None,
                        sticky_strict=sticky_strict or (same_acct_cold_retried and attempt_idx == 1),
                        sticky_hit_out=sticky_hit_box,
                        conv_root_key=conv_root_key,
                        conv_root_explicit=conv_root_explicit,
                        exclude_account_ids=failed_accounts if failed_accounts else None,
                        allow_excluded_fallback=not bool(failed_accounts),
                        attempted_account_out=attempted_acct,
                        attempted_epoch_out=attempted_epoch,
                        attempted_identity_out=attempted_identity,
                    )
                    used_sticky_pin = bool(sticky_hit_box and sticky_hit_box[0])
                    if (
                        same_acct_cold_retried
                        and attempt_idx == 1
                        and orig_reused_acct
                        and sess.account_id != orig_reused_acct
                    ):
                        # Original slot became unavailable during same-account cold retry; count this hop as failover.
                        failed_accounts.add(orig_reused_acct)
                        non_ban_failovers += 1
                    if attempt_idx == 0:
                        if used_sticky_pin:
                            self._cache_stats["sticky_cold_hit"] += 1
                        else:
                            self._cache_stats["cold_miss"] += 1
                        if len(req.messages) >= 2 and eff_policy.session_reuse != "off":
                            log.info(
                                "Session cache miss [reason=%s reuse=%s sticky=%s acct=%s msgs=%d]",
                                miss_reason,
                                eff_policy.session_reuse,
                                "hit" if used_sticky_pin else eff_policy.account_sticky_mode,
                                sess.account_id,
                                len(req.messages),
                            )
                except AcpProcessError as create_exc:
                    is_ban = self._is_account_disabled_exc(create_exc)
                    if (
                        same_acct_cold_retried
                        and attempt_idx == 1
                        and orig_reused_acct
                        and attempted_acct
                        and attempted_acct[0] != orig_reused_acct
                    ):
                        failed_accounts.add(orig_reused_acct)
                        non_ban_failovers += 1
                    if is_ban and attempted_acct and self.account_manager is not None:
                        with anyio.CancelScope(shield=True):
                            await self.account_manager.disable_account_for_upstream_ban(
                                attempted_acct[0],
                                reason=str(create_exc),
                                expected_identity=attempted_identity[0] if attempted_identity else None,
                                expected_epoch=attempted_epoch[0] if attempted_epoch else None,
                            )
                    is_create_rl = (not is_ban) and (
                        create_exc.code == 429
                        or (
                            create_exc.code not in (400, 401, 403, 404, 503, 504)
                            and classify_upstream_error_code(str(create_exc)) == 429
                        )
                    )
                    next_excluded = failed_accounts | ({attempted_acct[0]} if attempted_acct else set())
                    # Only fail over when another un-excluded ready account actually exists.
                    has_remaining_ready = (
                        self.account_manager is not None
                        and self.account_manager.ready_account_count(exclude_account_ids=next_excluded) > 0
                    )
                    can_failover_create = (
                        is_ban and has_remaining_ready
                        if is_ban
                        else (
                            has_remaining_ready
                            and (not (sticky_strict and attempted_acct and attempted_acct[0] == sticky_account_id))
                            and create_exc.code != 400
                            and ((not is_create_rl) or (rate_limit_failovers < 1))
                            and non_ban_failovers + 1 < max_failover_attempts
                        )
                    )
                    if attempted_acct and can_failover_create and attempt_idx + 1 < max_total_attempts:
                        if is_create_rl:
                            rate_limit_failovers += 1
                        if not is_ban:
                            non_ban_failovers += 1
                        failed_accounts.add(attempted_acct[0])
                        log.warning(
                            "Session creation failed on account %s (attempt %d/%d, ban=%s); failing over to another healthy account: %s",
                            attempted_acct[0],
                            attempt_idx + 1,
                            max_total_attempts,
                            is_ban,
                            create_exc,
                        )
                        continue
                    if is_ban:
                        raise AcpProcessError(
                            "Upstream ACP account disabled; no healthy accounts remaining",
                            code=503,
                        ) from create_exc
                    raise
                incremental = False

            inner_owned = False
            emitted_any = False
            try:
                update_deque = sess.proc.attach_session_deque(sess.session_id)
                # Drain/cancel any stray tool calls left over on a reused idle session.
                for stray in sess.tool_deque.clear():
                    if not stray.future.done():
                        stray.future.set_exception(ToolCallCancelledError("Stale tool call drained before new turn"))

                embed_system = self.config.system_prompt_mode != "meta_append"
                precomputed_offload = sess.fresh_offload_flags
                sess.fresh_offload_flags = None
                offload_large = (not embed_system) and (not incremental)
                heavy_prompt_build = (
                    not incremental
                    and (embed_system or not (precomputed_offload and precomputed_offload[0] and precomputed_offload[1]))
                    and self._estimate_request_chars(out_req) >= 65536
                )
                if heavy_prompt_build:
                    prompt_blocks = await asyncio.to_thread(
                        build_acp_prompt_blocks,
                        out_req,
                        incremental_only=incremental,
                        embed_system_in_prompt=embed_system,
                        text_transform=None,
                        offload_large_context=offload_large,
                        precomputed_offload=precomputed_offload,
                        history_tool_result_max_chars=self.config.history_tool_result_max_chars,
                    )
                else:
                    prompt_blocks = build_acp_prompt_blocks(
                        out_req,
                        incremental_only=incremental,
                        embed_system_in_prompt=embed_system,
                        text_transform=None,
                        offload_large_context=offload_large,
                        precomputed_offload=precomputed_offload,
                        history_tool_result_max_chars=self.config.history_tool_result_max_chars,
                    )
                # Pass timeout=None so multi-round suspended tool loops aren't killed by one cumulative timer;
                # per-phase LLM generation timeout is enforced inside _consume_active_turn (P1-1).
                prompt_task = asyncio.create_task(
                    sess.proc.prompt(sess.session_id, prompt_blocks, timeout=None),
                    name=f"acp-prompt-{sess.session_id[:8]}",
                )
                sess.active_turn = ActiveTurnState(
                    prompt_task=prompt_task,
                    update_deque=update_deque,
                    tool_deque=sess.tool_deque,
                )

                inner = self._consume_active_turn(sess, req, session_policy=eff_policy)
                inner_owned = True
                try:
                    async for ev in inner:
                        emitted_any = True
                        yield ev
                    return
                finally:
                    with anyio.CancelScope(shield=True):
                        await inner.aclose()
            except AcpProcessError as turn_exc:
                if not inner_owned:
                    with anyio.CancelScope(shield=True):
                        await self._destroy_session(sess.session_id, cancel_first=True)
                is_ban = self._is_account_disabled_exc(turn_exc)
                if is_ban and self.account_manager is not None and sess.account_id:
                    with anyio.CancelScope(shield=True):
                        await self.account_manager.disable_account_for_upstream_ban(
                            sess.account_id,
                            reason=str(turn_exc),
                            expected_identity=sess.account_identity,
                            expected_epoch=sess.account_state_epoch,
                        )
                # Cap 429 failover to 1 alternate account (2 attempts total ≈ 13s) so model-wide capacity
                # saturation returns HTTP 429 swiftly to New-API instead of burning minutes across accounts.
                # For confirmed upstream account bans (`is_ban`), allow stepping past all newly-disabled
                # accounts until a healthy account answers or the pool is empty.
                is_rate_limit = (not is_ban) and (
                    turn_exc.code == 429
                    or (
                        turn_exc.code not in (400, 401, 403, 404, 503, 504)
                        and classify_upstream_error_code(str(turn_exc)) == 429
                    )
                )
                # Allow one clean same-account cold rebuild when a reused IDLE/resumed session dies before output
                # with a non-400/non-429/non-ban failure (including single-account and strict-sticky deployments).
                if (
                    attempt_idx == 0
                    and incremental
                    and not emitted_any
                    and not is_ban
                    and not is_rate_limit
                    and turn_exc.code != 400
                    and not same_acct_cold_retried
                    and attempt_idx + 1 < max_total_attempts
                ):
                    same_acct_cold_retried = True
                    if sess.account_id:
                        sticky_account_id = sess.account_id
                    log.warning(
                        "Reused session %s on account %s failed before emitting output (%s); retrying once with a fresh session",
                        sess.session_id[:8],
                        sess.account_id,
                        turn_exc,
                    )
                    continue
                next_excluded = failed_accounts | ({sess.account_id} if sess.account_id else set())
                has_remaining_ready = (
                    self.account_manager is not None
                    and self.account_manager.ready_account_count(exclude_account_ids=next_excluded) > 0
                )
                if is_ban:
                    can_failover = (not emitted_any) and has_remaining_ready and (attempt_idx + 1 < max_total_attempts)
                else:
                    can_failover_429 = (not is_rate_limit) or (rate_limit_failovers < 1)
                    strict_pinned_here = sticky_strict and (used_sticky_pin or (reused_sess is not None and sess.account_id == sticky_account_id))
                    can_failover = (
                        (not emitted_any)
                        and has_remaining_ready
                        and (not strict_pinned_here)
                        and turn_exc.code != 400
                        and can_failover_429
                        and (non_ban_failovers + 1 < max_failover_attempts)
                        and (attempt_idx + 1 < max_total_attempts)
                    )
                if can_failover:
                    if is_rate_limit:
                        rate_limit_failovers += 1
                    if not is_ban:
                        non_ban_failovers += 1
                    failed_accounts.add(sess.account_id)
                    log.warning(
                        "Account %s failed before emitting output (%s); retrying cleanly on another account",
                        sess.account_id,
                        turn_exc,
                    )
                    continue
                if is_ban:
                    raise AcpProcessError(
                        "Upstream ACP account disabled; no healthy accounts remaining",
                        code=503,
                    ) from turn_exc
                if is_rate_limit and turn_exc.code != 429:
                    raise AcpProcessError(str(turn_exc), code=429, data=turn_exc.data) from turn_exc
                raise
            except BaseException:
                if not inner_owned:
                    with anyio.CancelScope(shield=True):
                        await self._destroy_session(sess.session_id, cancel_first=True)
                raise

    async def _consume_active_turn(
        self,
        sess: ManagedSession,
        req: CanonicalRequest,
        *,
        session_policy: Optional[SessionPolicySettings] = None,
    ) -> AsyncIterator[TurnEvent]:
        turn_policy = session_policy or self._current_session_policy()
        turn = sess.active_turn
        assert turn is not None
        suspended_for_tool = False
        completed = False
        outcome_recorded = False
        emitted_text_parts: List[str] = []
        emitted_thought_parts: List[str] = []
        round_text_parts: List[str] = []
        round_thought_parts: List[str] = []
        round_new_chars = 0
        turn_started_at = time.monotonic()
        phase_deadline = turn_started_at + self.config.turn_timeout
        last_activity = turn_started_at
        emitted_event_count = 0
        round_emitted_count = 0
        held_suspect_error_chunks: List[str] = []
        watch_step_idx = sess.last_transcript_step_index
        watch_byte_off = sess.last_transcript_byte_offset
        last_watch_scan = turn_started_at
        seen_429_errors = 0
        seen_err_msg_count = 0
        last_seen_err_msg = ""
        max_429_retries = max(0, int(self.config.max_upstream_429_retries))
        self._record_usage_meta(
            sess.session_id,
            sess.proc.gemini_dir,
            latest_usage=turn.latest_usage,
            unbilled_turn_usage=turn.unbilled_turn_usage,
            unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
            reported_usage=turn.reported_usage,
            clear_recovered_partial=True,
            last_step_index=sess.last_transcript_step_index,
            last_byte_offset=sess.last_transcript_byte_offset,
        )

        def _emit_clean_text(clean_chunk: str, emitted: List[TurnEvent]) -> None:
            nonlocal round_new_chars
            if not clean_chunk:
                return
            emitted_text_parts.append(clean_chunk)
            round_text_parts.append(clean_chunk)
            round_new_chars += len(clean_chunk)
            emitted.append(TurnEvent(kind="text", text=clean_chunk, session_id=sess.session_id))

        def _flush_held_suspect_chunks(emitted: List[TurnEvent]) -> None:
            nonlocal emitted_event_count, round_emitted_count
            if not held_suspect_error_chunks:
                return
            for hc in held_suspect_error_chunks:
                emitted_event_count += 1
                round_emitted_count += 1
                _emit_clean_text(hc, emitted)
            held_suspect_error_chunks.clear()

        def _drain_updates_fifo() -> List[TurnEvent]:
            nonlocal last_activity, emitted_event_count, round_emitted_count
            emitted: List[TurnEvent] = []
            for params in turn.update_deque.pop_all():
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
                        _flush_held_suspect_chunks(emitted)
                        last_activity = time.monotonic()
                        emitted_event_count += 1
                        round_emitted_count += 1
                        emitted_thought_parts.append(chunk)
                        round_thought_parts.append(chunk)
                        emitted.append(TurnEvent(kind="thought", text=chunk, session_id=sess.session_id))
                elif kind == "agent_message_chunk":
                    content = upd.get("content")
                    chunk = content.get("text", "") if isinstance(content, dict) else ""
                    if chunk:
                        last_activity = time.monotonic()
                        if round_emitted_count == 0:
                            candidate = "".join(held_suspect_error_chunks) + chunk
                            if len(candidate) <= 600 and (
                                _could_be_agy_fatal_error_buffer(candidate)
                                or seen_err_msg_count > 0
                            ):
                                held_suspect_error_chunks.append(chunk)
                                continue
                        _flush_held_suspect_chunks(emitted)
                        emitted_event_count += 1
                        round_emitted_count += 1
                        _emit_clean_text(chunk, emitted)
                elif kind == "usage_update":
                    used = upd.get("used")
                    if isinstance(used, int) and not isinstance(used, bool) and used > 0:
                        last_activity = time.monotonic()
                        turn.latest_usage.input_tokens = used
                        self._record_usage_meta(
                            sess.session_id,
                            sess.proc.gemini_dir,
                            latest_usage=turn.latest_usage,
                            unbilled_turn_usage=turn.unbilled_turn_usage,
                            unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
                            reported_usage=turn.reported_usage,
                            last_step_index=sess.last_transcript_step_index,
                            last_byte_offset=sess.last_transcript_byte_offset,
                        )
            return emitted

        def _accumulate_usage(target: UsageStats, delta: UsageStats) -> None:
            target.input_tokens += delta.input_tokens
            target.output_tokens += delta.output_tokens
            target.cached_read_tokens += delta.cached_read_tokens
            target.cached_write_tokens += delta.cached_write_tokens
            target.thought_tokens += delta.thought_tokens
            d_peak = delta.peak_prompt_tokens or delta.total_prompt_tokens
            if d_peak > target.peak_prompt_tokens:
                target.peak_prompt_tokens = d_peak

        try:
            while True:
                # 1) Strict FIFO drain of all available stdout updates.
                def _cancel_tool_items(items: Sequence[PendingToolCall], reason_msg: str) -> None:
                    for pending_item in items:
                        if not pending_item.future.done():
                            pending_item.future.set_exception(ToolCallCancelledError(reason_msg))

                # Defer draining to Step 3 whenever prompt_task is already done so final error-only chunks
                # arriving alongside RPC completion are inspected BEFORE yielding, and stale tool futures fail fast.
                if not turn.prompt_task.done():
                    for ev in _drain_updates_fifo():
                        yield ev
                elif not turn.tool_deque.empty():
                    _cancel_tool_items(turn.tool_deque.pop_all(), "Prompt task already finished")

                # 2) Check for live (non-cancelled) virtual MCP tool calls while prompt_task is still active.
                if not turn.prompt_task.done() and not turn.tool_deque.empty():
                    last_activity = time.monotonic()
                    batch = [p for p in turn.tool_deque.pop_all() if not p.future.done()]
                    debounce_s = self.config.tool_batch_debounce_ms / 1000.0
                    if batch and debounce_s > 0:
                        deadline = time.monotonic() + debounce_s
                        while not turn.prompt_task.done():
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            upd_wait = asyncio.create_task(turn.update_deque.wait_nonempty())
                            tool_wait = asyncio.create_task(turn.tool_deque.wait_nonempty())
                            try:
                                done, pending = await asyncio.wait(
                                    {turn.prompt_task, upd_wait, tool_wait},
                                    timeout=rem,
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                            finally:
                                for w in (upd_wait, tool_wait):
                                    if not w.done():
                                        w.cancel()
                                        try:
                                            await w
                                        except (asyncio.CancelledError, Exception):
                                            pass
                            if not done or turn.prompt_task.done():
                                break
                            for ev in _drain_updates_fifo():
                                yield ev
                            for p in turn.tool_deque.pop_all():
                                if not p.future.done():
                                    batch.append(p)

                    if turn.prompt_task.done():
                        _cancel_tool_items(batch, "Prompt task ended during tool debounce")
                        _cancel_tool_items(turn.tool_deque.pop_all(), "Prompt task ended during tool debounce")
                        continue

                    # Final FIFO flush of any trailing text before dispatching tools.
                    flushed_before_tool = _drain_updates_fifo()
                    _flush_held_suspect_chunks(flushed_before_tool)
                    for ev in flushed_before_tool:
                        yield ev

                    batch = [p for p in batch if not p.future.done()]
                    if not batch:
                        continue

                    batch_records = tuple(p.record for p in batch)
                    is_oneshot = self._is_oneshot_tool_batch(batch_records, req=req)

                    # Compute per-round usage & record account outcome BEFORE committing SUSPENDED_TOOL state
                    # so cancellation during these awaits tears down the session cleanly without leaking a slot.
                    tr_all_usage, tr_ok_usage, tr_err_steps, max_step_idx, new_off = await asyncio.to_thread(
                        _read_transcript_steps_detailed,
                        sess.proc.gemini_dir,
                        sess.session_id,
                        after_step_index=sess.last_transcript_step_index,
                        byte_offset=sess.last_transcript_byte_offset,
                    )
                    if new_off != sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = max(0, new_off)
                    if _usage_has_tokens(tr_all_usage):
                        sess.last_transcript_step_index = max_step_idx
                        tool_upstream_usage = _reconcile_fallback_in_place(
                            tr_all_usage, turn.unreconciled_fallback_usage
                        )
                        if tr_err_steps > 0 and _usage_has_tokens(tr_ok_usage):
                            tool_client_usage = _reconcile_fallback_in_place(
                                tr_ok_usage, turn.client_unreconciled_fallback_usage
                            )
                        else:
                            tool_client_usage = _reconcile_fallback_in_place(
                                tr_all_usage, turn.client_unreconciled_fallback_usage
                            )
                        tool_usage_source = "transcript"
                    else:
                        est_prompt = turn.latest_usage.total_prompt_tokens or estimate_request_prompt_tokens(req)
                        tool_text_parts = list(round_text_parts) + list(round_thought_parts)
                        for p in batch:
                            tool_text_parts.append(p.record.name)
                            tool_text_parts.append(json.dumps(p.record.arguments, ensure_ascii=False))
                        est_comp = estimate_tokens_from_text("".join(tool_text_parts))
                        est_thought = estimate_tokens_from_text("".join(round_thought_parts))
                        tool_upstream_usage = UsageStats(
                            input_tokens=est_prompt,
                            output_tokens=max(est_comp, est_thought),
                            thought_tokens=est_thought,
                        )
                        tool_client_usage = _clone_usage(tool_upstream_usage)
                        _accumulate_usage(turn.unreconciled_fallback_usage, tool_upstream_usage)
                        _accumulate_usage(turn.client_unreconciled_fallback_usage, tool_client_usage)
                        tool_usage_source = "usage_update_est" if turn.latest_usage.total_prompt_tokens > 0 else "fallback_est"

                    # Apply New-API invariants to THIS RPC's delta before folding prior-round unbilled tokens,
                    # and record any synthesized fallback tokens so subsequent transcript flushes never double-bill.
                    pre_up = _clone_usage(tool_upstream_usage)
                    pre_cl = _clone_usage(tool_client_usage)
                    tool_upstream_usage = _ensure_newapi_usage_invariants(
                        tool_upstream_usage,
                        req,
                        emitted_text="".join(round_text_parts),
                        emitted_thought="".join(round_thought_parts),
                        emitted_tool_calls=batch_records,
                    )
                    tool_client_usage = _ensure_newapi_usage_invariants(
                        tool_client_usage,
                        req,
                        emitted_text="".join(round_text_parts),
                        emitted_thought="".join(round_thought_parts),
                        emitted_tool_calls=batch_records,
                    )
                    synth_up = _subtract_usage_clamped(tool_upstream_usage, pre_up)
                    if _usage_has_tokens(synth_up):
                        _accumulate_usage(turn.unreconciled_fallback_usage, synth_up)
                    synth_cl = _subtract_usage_clamped(tool_client_usage, pre_cl)
                    if _usage_has_tokens(synth_cl):
                        _accumulate_usage(turn.client_unreconciled_fallback_usage, synth_cl)

                    susp_sig: Tuple[Tuple[str, str], ...] = ()
                    susp_anchor = ""
                    if not is_oneshot:
                        # Run anchor hashing and sticky write BEFORE clearing usage ledgers or recording outcome.
                        if self.config.allow_signature_tool_resume:
                            susp_sig = self._tool_batch_signature(batch_records)
                            susp_anchor = await asyncio.to_thread(
                                self._conversation_anchor, req.messages, req.tools_fingerprint
                            )
                        await self._record_sticky_binding(
                            sess,
                            req,
                            policy=turn_policy,
                            extra_messages=1,
                        )
                        if turn.prompt_task.done():
                            _cancel_tool_items(batch, "Prompt task ended before tool dispatch")
                            _cancel_tool_items(turn.tool_deque.pop_all(), "Prompt task ended before tool dispatch")
                            continue

                    # `rpc_reported_usage` tracks ONLY the current `session/prompt` RPC (never prior rounds).
                    _accumulate_usage(turn.rpc_reported_usage, tool_upstream_usage)

                    if _usage_has_tokens(turn.unbilled_turn_usage):
                        _accumulate_usage(tool_upstream_usage, turn.unbilled_turn_usage)
                        turn.unbilled_turn_usage = UsageStats()
                    if _usage_has_tokens(turn.client_unbilled_usage):
                        _accumulate_usage(tool_client_usage, turn.client_unbilled_usage)
                        turn.client_unbilled_usage = UsageStats()

                    _accumulate_usage(turn.reported_usage, tool_upstream_usage)
                    log.info(
                        "Turn usage [session=%s acct=%s kind=tool_calls source=%s in=%d cached=%d out=%d thought=%d err_steps=%d client_in=%d client_out=%d oneshot=%s]",
                        sess.session_id[:8],
                        sess.account_id,
                        tool_usage_source,
                        tool_upstream_usage.input_tokens,
                        tool_upstream_usage.cached_read_tokens,
                        tool_upstream_usage.total_completion_tokens,
                        tool_upstream_usage.thought_tokens,
                        tr_err_steps,
                        tool_client_usage.total_prompt_tokens,
                        tool_client_usage.total_completion_tokens,
                        is_oneshot,
                    )
                    self._record_usage_meta(
                        sess.session_id,
                        sess.proc.gemini_dir,
                        latest_usage=turn.latest_usage,
                        unbilled_turn_usage=turn.unbilled_turn_usage,
                        unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
                        reported_usage=turn.reported_usage,
                        last_step_index=sess.last_transcript_step_index,
                        last_byte_offset=sess.last_transcript_byte_offset,
                    )
                    if self.account_manager is not None:
                        with anyio.CancelScope(shield=True):
                            await self.account_manager.record_request_outcome(
                                sess.account_id,
                                ok=True,
                                usage=tool_upstream_usage,
                                protocol=req.protocol,
                                model=req.model_spec.requested_model,
                                started_at=turn_started_at,
                            )
                        outcome_recorded = True

                    if is_oneshot:
                        # Single-shot tool configured via ACP_ONESHOT_TOOL_NAMES or x-agw-oneshot: release the
                        # agy worker immediately instead of holding ~250 MiB in SUSPENDED_TOOL waiting for a
                        # tool_result that will never arrive.
                        completed = True
                        await self._destroy_session(sess.session_id, cancel_first=True)
                        log.info(
                            "Released one-shot tool session %s immediately (tools=%s)",
                            sess.session_id[:8],
                            [r.name for r in batch_records],
                        )
                        yield TurnEvent(
                            kind="tool_calls",
                            tool_calls=batch_records,
                            usage=tool_client_usage,
                            stop_reason="tool_use",
                            session_id="",
                        )
                        return

                    prompt_ended_mid_dispatch = False
                    async with self._meta_lock:
                        if turn.prompt_task.done():
                            _cancel_tool_items(batch, "Prompt task ended before tool dispatch")
                            _cancel_tool_items(turn.tool_deque.pop_all(), "Prompt task ended before tool dispatch")
                            prompt_ended_mid_dispatch = True
                        elif sess.state == "CLOSED" or sess.session_id not in self._sessions:
                            _cancel_tool_items(batch, "Session closed")
                            raise AcpProcessError("ACP session closed before tool dispatch")
                        else:
                            sess.suspended_calls = {p.record.call_id: p for p in batch}
                            sess.suspended_order = tuple(p.record.call_id for p in batch)
                            sess.suspended_signature = susp_sig
                            sess.suspended_anchor = susp_anchor
                            sess.last_used = time.monotonic()
                            sess.state = "SUSPENDED_TOOL"
                            sess.state_seq += 1
                            susp_seq = sess.state_seq
                            for cid in sess.suspended_calls:
                                self._suspended_by_call_id[cid] = sess.session_id
                            if turn_policy.tool_wait_timeout > 0:
                                sess.suspended_watchdog = asyncio.create_task(
                                    self._suspended_watchdog(
                                        sess.session_id,
                                        turn_policy.tool_wait_timeout,
                                        expected_state_seq=susp_seq,
                                    ),
                                    name=f"acp-tool-watchdog-{sess.session_id[:8]}",
                                )
                            else:
                                sess.suspended_watchdog = None
                            suspended_for_tool = True
                    if prompt_ended_mid_dispatch:
                        # Preserve undelivered client usage and allow Step 3 to report incremental delta or RPC failure.
                        turn.client_unbilled_usage = tool_client_usage
                        outcome_recorded = False
                        continue
                    yield TurnEvent(
                        kind="tool_calls",
                        tool_calls=batch_records,
                        usage=tool_client_usage,
                        stop_reason="tool_use",
                        session_id=sess.session_id,
                    )
                    return

                # 3) Check if the ACP prompt RPC completed.
                if turn.prompt_task.done():
                    pre_tail_total_emitted = emitted_event_count
                    pre_tail_round_emitted = round_emitted_count
                    pre_tail_emitted_text_len = len(emitted_text_parts)
                    pre_tail_emitted_thought_len = len(emitted_thought_parts)
                    tail_events = _drain_updates_fifo()

                    try:
                        res = turn.prompt_task.result()
                    except Exception as prompt_exc:
                        tail_text_only = "".join(held_suspect_error_chunks) + "".join(
                            ev.text for ev in tail_events if ev.kind == "text"
                        )
                        preserve_tail = pre_tail_round_emitted > 0
                        if preserve_tail:
                            if held_suspect_error_chunks:
                                flushed_held: List[TurnEvent] = []
                                _flush_held_suspect_chunks(flushed_held)
                                tail_events = flushed_held + tail_events
                            for ev in tail_events:
                                yield ev
                        else:
                            emitted_event_count = pre_tail_total_emitted
                            round_emitted_count = pre_tail_round_emitted
                            del emitted_text_parts[pre_tail_emitted_text_len:]
                            del emitted_thought_parts[pre_tail_emitted_thought_len:]
                            round_text_parts.clear()
                            round_thought_parts.clear()
                            held_suspect_error_chunks.clear()
                            round_new_chars = 0
                        if (
                            not preserve_tail
                            and pre_tail_round_emitted == 0
                            and is_account_disabled_error_text(tail_text_only)
                        ):
                            ban_detail = tail_text_only.strip()[:300]
                            log.warning(
                                "Detected upstream account-disabled banner prior to RPC error (session=%s acct=%s): %s",
                                sess.session_id[:8],
                                sess.account_id,
                                ban_detail,
                            )
                            raise AcpProcessError(
                                f"Upstream ACP error (HTTP 403): {ban_detail}",
                                code=403,
                                data={"account_disabled": True},
                            ) from prompt_exc
                        raise

                    acp_res_usage = UsageStats.from_acp_usage(res.get("usage"))
                    tr_scan = await asyncio.to_thread(
                        _scan_transcript_steps,
                        sess.proc.gemini_dir,
                        sess.session_id,
                        after_step_index=sess.last_transcript_step_index,
                        byte_offset=sess.last_transcript_byte_offset,
                    )
                    tr_all_usage = tr_scan.all_usage
                    tr_ok_usage = tr_scan.ok_usage
                    tr_err_steps = tr_scan.planner_error_steps
                    max_step_idx = tr_scan.max_step_index
                    new_off = tr_scan.new_byte_offset
                    if max_step_idx > sess.last_transcript_step_index:
                        sess.last_transcript_step_index = max_step_idx
                    if new_off != sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = max(0, new_off)

                    # Detect silent agy acp fatal error terminations (e.g. 8x HTTP 429 RESOURCE_EXHAUSTED followed by
                    # an ~84-char / 21-token error string and stopReason="end_turn" with zero PLANNER_RESPONSE & zero
                    # new RPC usage delta). Intercept before yielding `tail_events` so clients never receive error text
                    # as HTTP 200 or get billed.
                    acp_rpc_delta = (
                        _subtract_usage_clamped(acp_res_usage, turn.rpc_reported_usage)
                        if _usage_has_tokens(acp_res_usage)
                        else UsageStats()
                    )
                    tail_text_combined = "".join(held_suspect_error_chunks) + "".join(
                        ev.text for ev in tail_events if ev.kind == "text"
                    )
                    looks_like_fatal_err = _looks_like_agy_fatal_error_text(tail_text_combined)
                    has_unrecovered_errors = (
                        tr_scan.trailing_error_message_steps > 0
                        or (tr_scan.planner_steps == 0 and seen_err_msg_count > 0)
                    )
                    no_new_planner_usage = (
                        not _usage_has_tokens(acp_rpc_delta)
                        and tr_scan.planner_steps == 0
                    )
                    is_error_only_turn = (
                        pre_tail_round_emitted == 0
                        and (
                            (no_new_planner_usage and (has_unrecovered_errors or looks_like_fatal_err))
                            or (
                                tr_scan.trailing_error_message_steps > 0
                                and (looks_like_fatal_err or not tail_text_combined.strip())
                            )
                            or (
                                _usage_has_tokens(turn.rpc_reported_usage)
                                and tr_scan.planner_steps == 0
                                and has_unrecovered_errors
                                and (looks_like_fatal_err or not tail_text_combined.strip())
                            )
                        )
                    )
                    if is_error_only_turn:
                        err_detail = (
                            tr_scan.trailing_last_error_message
                            or tr_scan.last_error_message
                            or last_seen_err_msg
                            or tail_text_combined.strip()
                            or "Upstream ACP execution terminated due to error"
                        )[:300]
                        is_acct_ban = is_account_disabled_error_text(tail_text_combined) or is_account_disabled_error_text(
                            err_detail
                        )
                        err_code = 403 if is_acct_ban else classify_upstream_error_code(err_detail)
                        # Roll back ONLY this round's discarded tail events so prior emitted prose/usage remain intact.
                        emitted_event_count = pre_tail_total_emitted
                        round_emitted_count = pre_tail_round_emitted
                        del emitted_text_parts[pre_tail_emitted_text_len:]
                        del emitted_thought_parts[pre_tail_emitted_thought_len:]
                        round_text_parts.clear()
                        round_thought_parts.clear()
                        held_suspect_error_chunks.clear()
                        round_new_chars = 0
                        log.warning(
                            "Detected silent agy error-only termination (session=%s acct=%s code=%d ban=%s err_msgs=%d): %s",
                            sess.session_id[:8],
                            sess.account_id,
                            err_code,
                            is_acct_ban,
                            max(tr_scan.trailing_error_message_steps, tr_scan.error_message_steps, seen_err_msg_count),
                            err_detail,
                        )
                        raise AcpProcessError(
                            f"Upstream ACP error (HTTP {err_code}): {err_detail}",
                            code=err_code,
                            data={"account_disabled": True} if is_acct_ban else None,
                        )

                    if held_suspect_error_chunks:
                        flushed_held: List[TurnEvent] = []
                        _flush_held_suspect_chunks(flushed_held)
                        tail_events = flushed_held + tail_events
                    for ev in tail_events:
                        yield ev

                    # Resolve the unbilled usage delta for THIS completed `session/prompt` RPC:
                    # 1) Prefer ACP res["usage"] when non-empty (cumulative over THIS RPC's steps).
                    # 2) Otherwise prefer exact incremental transcript.jsonl PLANNER_RESPONSE counters
                    #    reconciled against any prior unverified fallback estimates.
                    # 3) Otherwise fall back to usage_update / text estimation so completed turns never report 0/0.
                    # When agy executed internal invisible `status="ERROR"` safety retries alongside `DONE` steps,
                    # `upstream_delta` records true Antigravity account burn while `client_delta` excludes the
                    # invisible ERROR step so New-API never double-charges callers.
                    if _usage_has_tokens(acp_res_usage):
                        rpc_delta = _subtract_usage_clamped(acp_res_usage, turn.rpc_reported_usage)
                        if tr_all_usage.peak_prompt_tokens > 0:
                            rpc_delta.peak_prompt_tokens = tr_all_usage.peak_prompt_tokens
                        _reconcile_fallback_in_place(acp_res_usage, turn.unreconciled_fallback_usage)
                        done_usage_source = "acp_res"
                    elif _usage_has_tokens(tr_all_usage):
                        rpc_delta = _reconcile_fallback_in_place(tr_all_usage, turn.unreconciled_fallback_usage)
                        done_usage_source = "transcript"
                    else:
                        round_comp_text = "".join(round_text_parts) + "".join(round_thought_parts)
                        est_comp = estimate_tokens_from_text(round_comp_text) if round_comp_text else 0
                        est_th = estimate_tokens_from_text("".join(round_thought_parts)) if round_thought_parts else 0
                        est_prompt = turn.latest_usage.input_tokens
                        had_usage_upd = est_prompt > 0
                        if est_prompt <= 0 and (est_comp > 0 or est_th > 0):
                            est_prompt = estimate_request_prompt_tokens(req)
                        if est_prompt > 0 or est_comp > 0 or est_th > 0:
                            rpc_delta = UsageStats(
                                input_tokens=est_prompt,
                                output_tokens=max(est_comp, est_th),
                                thought_tokens=est_th,
                            )
                            _accumulate_usage(turn.unreconciled_fallback_usage, rpc_delta)
                            _accumulate_usage(turn.client_unreconciled_fallback_usage, rpc_delta)
                            done_usage_source = "usage_update_est" if had_usage_upd else "fallback_est"
                        else:
                            rpc_delta = UsageStats()
                            done_usage_source = "empty"

                    if tr_err_steps > 0 and _usage_has_tokens(tr_ok_usage):
                        client_delta = _reconcile_fallback_in_place(tr_ok_usage, turn.client_unreconciled_fallback_usage)
                    else:
                        if _usage_has_tokens(acp_res_usage):
                            _reconcile_fallback_in_place(acp_res_usage, turn.client_unreconciled_fallback_usage)
                        elif _usage_has_tokens(tr_all_usage):
                            _reconcile_fallback_in_place(tr_all_usage, turn.client_unreconciled_fallback_usage)
                        client_delta = _clone_usage(rpc_delta)

                    _accumulate_usage(turn.unbilled_turn_usage, rpc_delta)
                    _accumulate_usage(turn.client_unbilled_usage, client_delta)

                    self._record_usage_meta(
                        sess.session_id,
                        sess.proc.gemini_dir,
                        latest_usage=turn.latest_usage,
                        unbilled_turn_usage=turn.unbilled_turn_usage,
                        unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
                        reported_usage=turn.reported_usage,
                        last_step_index=sess.last_transcript_step_index,
                        last_byte_offset=sess.last_transcript_byte_offset,
                    )
                    stop_reason = str(res.get("stopReason") or "end_turn")

                    final_assistant_text = "".join(emitted_text_parts)
                    final_thought_text = "".join(emitted_thought_parts)
                    final_usage = _ensure_newapi_usage_invariants(
                        turn.unbilled_turn_usage,
                        req,
                        emitted_text=final_assistant_text,
                        emitted_thought=final_thought_text,
                    )
                    final_client_usage = _ensure_newapi_usage_invariants(
                        turn.client_unbilled_usage,
                        req,
                        emitted_text=final_assistant_text,
                        emitted_thought=final_thought_text,
                    )
                    _accumulate_usage(turn.reported_usage, final_usage)
                    turn.unbilled_turn_usage = UsageStats()
                    turn.client_unbilled_usage = UsageStats()
                    log.info(
                        "Turn usage [session=%s acct=%s kind=done source=%s in=%d cached=%d out=%d thought=%d err_steps=%d client_in=%d client_out=%d reuse=%s]",
                        sess.session_id[:8],
                        sess.account_id,
                        done_usage_source,
                        final_usage.input_tokens,
                        final_usage.cached_read_tokens,
                        final_usage.total_completion_tokens,
                        final_usage.thought_tokens,
                        tr_err_steps,
                        final_client_usage.total_prompt_tokens,
                        final_client_usage.total_completion_tokens,
                        turn_policy.session_reuse,
                    )
                    self._record_usage_meta(
                        sess.session_id,
                        sess.proc.gemini_dir,
                        latest_usage=turn.latest_usage,
                        unbilled_turn_usage=turn.unbilled_turn_usage,
                        unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
                        reported_usage=turn.reported_usage,
                        last_step_index=sess.last_transcript_step_index,
                        last_byte_offset=sess.last_transcript_byte_offset,
                    )
                    reuse_mode = turn_policy.session_reuse
                    sess.active_turn = None
                    sess.proc.detach_session_deque(sess.session_id)
                    sess.last_used = time.monotonic()
                    # Record completed upstream usage under a shielded scope BEFORE any cancellable post-turn awaits.
                    if not outcome_recorded and self.account_manager is not None:
                        with anyio.CancelScope(shield=True):
                            await self.account_manager.record_request_outcome(
                                sess.account_id,
                                ok=True,
                                usage=final_usage,
                                protocol=req.protocol,
                                model=req.model_spec.requested_model,
                                started_at=turn_started_at,
                            )
                        outcome_recorded = True

                    await self._record_sticky_binding(
                        sess,
                        req,
                        policy=turn_policy,
                        extra_assistant_chars=len(final_assistant_text),
                        extra_messages=1,
                    )

                    if reuse_mode == "off":
                        # Pure stateless mode: zero history hashing CPU and zero IDLE worker RAM.
                        completed = True
                        await self._destroy_session(sess.session_id, cancel_first=False)
                    else:
                        inc_thought = not turn_policy.allow_thought_inplace_switch
                        if self._estimate_request_chars(req) + len(final_assistant_text) >= 65536:
                            history_key = await asyncio.to_thread(
                                req.full_history_hash,
                                assistant_text=final_assistant_text,
                                include_thought_level=inc_thought,
                                normalize_assistant_ws=True,
                            )
                        else:
                            history_key = req.full_history_hash(
                                assistant_text=final_assistant_text,
                                include_thought_level=inc_thought,
                                normalize_assistant_ws=True,
                            )

                        if reuse_mode == "resume":
                            resumable_ref: Optional[_ResumableSessionRef] = None
                            acct_epoch = 0
                            orig_gen = 0
                            pending_registered = False
                            async with self._meta_lock:
                                if (
                                    sess.state != "CLOSED"
                                    and not self._stopped
                                    and sess.session_id not in self._retired_session_ids
                                    and self._effective_resume_ttl(turn_policy) > 0
                                ):
                                    acct_epoch = self._account_epochs.get(sess.account_id, 0)
                                    orig_gen = self._resumable_gen
                                    resumable_ref = self._build_resumable_ref_locked(sess)
                                    self._pending_demotions[sess.session_id] = (history_key, acct_epoch, orig_gen, resumable_ref)
                                    pending_registered = True
                                completed = True
                            # Always close the live worker FIRST before publishing the resumable disk ref,
                            # so a concurrent follow-up turn cannot resume the same session_id mid-close.
                            destroyed_res = False
                            with anyio.CancelScope(shield=True):
                                try:
                                    destroyed_res = await self._destroy_session(
                                        sess.session_id,
                                        cancel_first=False,
                                        expected_session=sess,
                                    )
                                finally:
                                    if pending_registered:
                                        async with self._meta_lock:
                                            if destroyed_res and resumable_ref is not None:
                                                self._publish_demoted_ref_locked(
                                                    history_key,
                                                    resumable_ref,
                                                    acct_epoch=acct_epoch,
                                                    orig_gen=orig_gen,
                                                    increment_demoted=False,
                                                )
                                            else:
                                                self._pending_demotions.pop(sess.session_id, None)
                        else:
                            displaced_idle_sid: Optional[str] = None
                            async with self._meta_lock:
                                if sess.state != "CLOSED":
                                    sess.state = "IDLE"
                                    sess.state_seq += 1
                                    sess.history_hash = history_key
                                    prev_sid = self._idle_by_history.get(history_key)
                                    if prev_sid and prev_sid != sess.session_id:
                                        displaced_idle_sid = prev_sid
                                    self._idle_by_history[history_key] = sess.session_id
                                # Mark completed inside `_meta_lock` before any subsequent await so cancellation
                                # during `displaced_idle_sid` teardown can never destroy a session already reclaimed by Request B.
                                completed = True
                            if displaced_idle_sid:
                                await self._destroy_session(
                                    displaced_idle_sid,
                                    cancel_first=False,
                                    expected_states={"IDLE"},
                                )
                    yield TurnEvent(
                        kind="done",
                        usage=final_client_usage,
                        stop_reason=stop_reason,
                        session_id=sess.session_id,
                    )
                    return

                # 4) Enforce per-phase total timeout AND silent-stream idle stall timeout (both pause while SUSPENDED_TOOL).
                # Google streamGenerateContent + agy acp buffer the entire JSON payload of a `functionCall`
                # with zero intermediate SSE chunks until completion (empirically 77s+ for 16 KB, 130-240s+ for 30 KB+).
                # Therefore tool-enabled sessions must not be aborted early by the pure-text idle cap;
                # they are bounded by `max(idle_stream_timeout, turn_timeout)` / `phase_deadline`.
                now_m = time.monotonic()
                rem_phase = phase_deadline - now_m
                if rem_phase <= 0:
                    raise AcpProcessError(
                        f"ACP generation phase timed out after {self.config.turn_timeout}s "
                        f"(session={sess.session_id[:8]}, model={sess.model}, chunks={emitted_event_count})",
                        code=504,
                    )
                idle_cap = (
                    max(float(self.config.idle_stream_timeout), float(self.config.turn_timeout))
                    if sess.has_tools
                    else max(5.0, float(self.config.idle_stream_timeout))
                )
                rem_idle = (last_activity + idle_cap) - now_m
                if rem_idle <= 0:
                    raise AcpProcessError(
                        f"ACP upstream stream stalled with no output for {idle_cap}s "
                        f"(session={sess.session_id[:8]}, model={sess.model}, chunks={emitted_event_count})",
                        code=504,
                    )
                watch_active = (
                    max_429_retries > 0
                    and round_emitted_count == 0
                )
                wait_timeout = (
                    min(rem_phase, rem_idle, max(0.05, 1.5 - (now_m - last_watch_scan)))
                    if watch_active
                    else min(rem_phase, rem_idle)
                )

                upd_waiter = asyncio.create_task(turn.update_deque.wait_nonempty())
                tool_waiter = asyncio.create_task(turn.tool_deque.wait_nonempty())
                try:
                    done, _ = await asyncio.wait(
                        {turn.prompt_task, upd_waiter, tool_waiter},
                        timeout=wait_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for w in (upd_waiter, tool_waiter):
                        if not w.done():
                            w.cancel()
                            try:
                                await w
                            except (asyncio.CancelledError, Exception):
                                pass

                should_scan_watch = (
                    watch_active
                    and not turn.prompt_task.done()
                    and turn.tool_deque.empty()
                    and (not done or (time.monotonic() - last_watch_scan) >= 1.5)
                )
                if should_scan_watch or not done:
                    if should_scan_watch:
                        last_watch_scan = time.monotonic()
                        w_scan = await asyncio.to_thread(
                            _scan_transcript_steps,
                            sess.proc.gemini_dir,
                            sess.session_id,
                            after_step_index=watch_step_idx,
                            byte_offset=watch_byte_off,
                        )
                        if w_scan.max_step_index > watch_step_idx:
                            watch_step_idx = w_scan.max_step_index
                        if w_scan.new_byte_offset != watch_byte_off:
                            watch_byte_off = max(0, w_scan.new_byte_offset)
                        if w_scan.planner_steps > 0:
                            # Reset trailing counters on any PLANNER_RESPONSE (including a late-flushed prior round)
                            # without permanently disabling watching for subsequent 429 retries in this round.
                            seen_429_errors = w_scan.trailing_rate_limit_error_steps
                            seen_err_msg_count = w_scan.trailing_error_message_steps
                            last_seen_err_msg = w_scan.trailing_last_error_message
                        else:
                            seen_429_errors += w_scan.rate_limit_error_steps
                            seen_err_msg_count += w_scan.error_message_steps
                            if w_scan.last_error_message:
                                last_seen_err_msg = w_scan.last_error_message
                        if seen_err_msg_count > 0 and is_account_disabled_error_text(last_seen_err_msg):
                            log.warning(
                                "Fast-failing session %s on account %s due to upstream account-disabled ERROR_MESSAGE: %s",
                                sess.session_id[:8],
                                sess.account_id,
                                last_seen_err_msg,
                            )
                            raise AcpProcessError(
                                f"Upstream ACP error (HTTP 403): {last_seen_err_msg}",
                                code=403,
                                data={"account_disabled": True},
                            )
                        if seen_429_errors >= max_429_retries:
                            elapsed_s = time.monotonic() - turn_started_at
                            log.warning(
                                "Fast-failing session %s on account %s after %d consecutive upstream 429 retries (%.1fs): %s",
                                sess.session_id[:8],
                                sess.account_id,
                                seen_429_errors,
                                elapsed_s,
                                last_seen_err_msg,
                            )
                            raise AcpProcessError(
                                f"Upstream rate limited (HTTP 429) after {seen_429_errors} retries: {last_seen_err_msg}",
                                code=429,
                            )
                    if not done:
                        now_after = time.monotonic()
                        if now_after >= last_activity + idle_cap:
                            raise AcpProcessError(
                                f"ACP upstream stream stalled with no output for {idle_cap}s "
                                f"(session={sess.session_id[:8]}, model={sess.model}, chunks={emitted_event_count})",
                                code=504,
                            )
                        if now_after >= phase_deadline:
                            raise AcpProcessError(
                                f"ACP generation phase timed out after {self.config.turn_timeout}s "
                                f"(session={sess.session_id[:8]}, model={sess.model}, chunks={emitted_event_count})",
                                code=504,
                            )
                    continue

        except BaseException as exc:
            is_cancelled = isinstance(exc, asyncio.CancelledError)
            if not is_cancelled and not isinstance(exc, Exception):
                raise
            partial_upstream: Optional[UsageStats] = None
            if (
                not outcome_recorded
                and (
                    emitted_event_count > 0
                    or bool(emitted_text_parts)
                    or bool(emitted_thought_parts)
                    or _usage_has_tokens(turn.unbilled_turn_usage)
                )
            ):
                with anyio.CancelScope(shield=True):
                    p_all, p_ok, p_errs, p_idx, p_off = await asyncio.to_thread(
                        _read_transcript_steps_detailed,
                        sess.proc.gemini_dir,
                        sess.session_id,
                        after_step_index=sess.last_transcript_step_index,
                        byte_offset=sess.last_transcript_byte_offset,
                    )
                    if p_idx > sess.last_transcript_step_index:
                        sess.last_transcript_step_index = p_idx
                    if p_off != sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = max(0, p_off)
                    emitted_txt = "".join(emitted_text_parts)
                    emitted_th = "".join(emitted_thought_parts)
                    comp_est = estimate_tokens_from_text(emitted_txt + emitted_th)
                    th_est = estimate_tokens_from_text(emitted_th) if emitted_th else 0
                    if _usage_has_tokens(p_all):
                        up_delta = _reconcile_fallback_in_place(p_all, turn.unreconciled_fallback_usage)
                        if p_errs > 0 and _usage_has_tokens(p_ok):
                            cl_delta = _reconcile_fallback_in_place(p_ok, turn.client_unreconciled_fallback_usage)
                        elif p_errs > 0 and not _usage_has_tokens(p_ok) and (
                            _usage_has_tokens(turn.client_unbilled_usage) or not (round_text_parts or round_thought_parts)
                        ):
                            cl_delta = UsageStats()
                        else:
                            cl_delta = _reconcile_fallback_in_place(p_all, turn.client_unreconciled_fallback_usage)
                        partial_upstream = _clone_usage(turn.unbilled_turn_usage)
                        _accumulate_usage(partial_upstream, up_delta)
                        partial_client = _clone_usage(turn.client_unbilled_usage)
                        _accumulate_usage(partial_client, cl_delta)
                    elif _usage_has_tokens(turn.unbilled_turn_usage):
                        partial_upstream = _clone_usage(turn.unbilled_turn_usage)
                        partial_client = _clone_usage(turn.client_unbilled_usage)
                    else:
                        prompt_est = turn.latest_usage.total_prompt_tokens or estimate_request_prompt_tokens(req)
                        partial_upstream = UsageStats(
                            input_tokens=prompt_est,
                            output_tokens=max(comp_est, th_est),
                            thought_tokens=th_est,
                        )
                        partial_client = _clone_usage(partial_upstream)
                    for target_u in (partial_upstream, partial_client):
                        if target_u.total_completion_tokens < comp_est:
                            target_u.output_tokens = max(target_u.output_tokens, comp_est)
                        if target_u.thought_tokens < th_est:
                            target_u.thought_tokens = min(target_u.total_completion_tokens, th_est)
                    partial_upstream = _ensure_newapi_usage_invariants(
                        partial_upstream, req, emitted_text=emitted_txt, emitted_thought=emitted_th
                    )
                    partial_client = _ensure_newapi_usage_invariants(
                        partial_client, req, emitted_text=emitted_txt, emitted_thought=emitted_th
                    )
                    self._record_usage_meta(
                        sess.session_id,
                        sess.proc.gemini_dir,
                        latest_usage=turn.latest_usage,
                        unbilled_turn_usage=UsageStats(),
                        unreconciled_fallback_usage=turn.unreconciled_fallback_usage,
                        reported_usage=turn.reported_usage,
                        recovered_partial_usage=partial_client,
                        last_step_index=sess.last_transcript_step_index,
                        last_byte_offset=sess.last_transcript_byte_offset,
                    )
            if not outcome_recorded and self.account_manager is not None and (not is_cancelled or partial_upstream is not None):
                with anyio.CancelScope(shield=True):
                    await self.account_manager.record_request_outcome(
                        sess.account_id,
                        ok=is_cancelled,
                        error="" if is_cancelled else str(exc),
                        usage=partial_upstream,
                        protocol=req.protocol,
                        model=req.model_spec.requested_model,
                        started_at=turn_started_at,
                        cancelled=is_cancelled,
                    )
                outcome_recorded = True
            raise
        finally:
            if not suspended_for_tool and not completed:
                await self._destroy_session(sess.session_id, cancel_first=True)
                if not sess.proc.alive:
                    await self.cleanup_dead_proc_sessions()

    async def _suspended_watchdog(
        self,
        session_id: str,
        delay_s: float,
        *,
        expected_state_seq: Optional[int] = None,
    ) -> None:
        wait_s = max(0.0, float(delay_s))
        try:
            while True:
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                cur_timeout = float(self._current_session_policy().tool_wait_timeout)
                if cur_timeout <= 0:
                    return
                sess = self._sessions.get(session_id)
                if sess is None or sess.state != "SUSPENDED_TOOL":
                    return
                if expected_state_seq is not None and sess.state_seq != expected_state_seq:
                    return
                remaining = cur_timeout - (time.monotonic() - sess.last_used)
                if remaining > 0.25:
                    wait_s = remaining
                    continue
                log.warning("Suspended tool session %s timed out waiting for client tool_result", session_id)
                await self._destroy_session(
                    session_id,
                    cancel_first=True,
                    expected_states={"SUSPENDED_TOOL"},
                    expected_session=sess,
                    expected_state_seq=expected_state_seq,
                )
                return
        except asyncio.CancelledError:
            raise
