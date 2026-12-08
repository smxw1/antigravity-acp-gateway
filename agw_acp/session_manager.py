"""Session lifecycle, multi-turn prefix reuse, and Suspended-MCP-Future orchestration."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import logging
import pathlib
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Set, Tuple

import anyio

from .account_manager import AccountManager, DEFAULT_ACCOUNT_ID, is_account_disabled_error_text
from .acp_process import AcpProcess, AcpProcessError, AcpProcessPool, NotifyDeque
from .config import GatewayConfig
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
    api_token_id: str = ""
    created_at: float = field(default_factory=time.monotonic)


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
    mcp_route: Optional[RegisteredMcpRoute] = None
    state: str = "IDLE"  # "IDLE" | "RUNNING" | "SUSPENDED_TOOL" | "CLOSED"
    history_hash: Optional[str] = None
    last_used: float = field(default_factory=time.monotonic)
    last_transcript_step_index: int = -1
    last_transcript_byte_offset: int = 0
    fresh_offload_flags: Optional[Tuple[bool, bool]] = None
    prompt_settings: Optional[PromptProtectionSettings] = None
    api_token_id: str = ""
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

        self._sessions: Dict[str, ManagedSession] = {}
        self._creating_sessions: int = 0
        self._creating_counts: Dict[str, int] = {}
        self._idle_by_history: Dict[str, str] = {}
        self._resumable_by_history: "collections.OrderedDict[str, _ResumableSessionRef]" = collections.OrderedDict()
        self._suspended_by_call_id: Dict[str, str] = {}
        self._stopped: bool = False
        self._account_epochs: Dict[str, int] = {}
        self._meta_lock = asyncio.Lock()
        self._models_lock = asyncio.Lock()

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
        last_byte_offset: int = 0,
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
        if last_byte_offset > meta.last_transcript_byte_offset:
            meta.last_transcript_byte_offset = last_byte_offset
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
            if new_off > meta.last_transcript_byte_offset:
                meta.last_transcript_byte_offset = new_off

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

    async def start(self) -> None:
        if self._reaper_task is None:
            self._reaper_stop_event = asyncio.Event()
            self._reaper_task = asyncio.create_task(self._reaper_loop(), name="acp-session-reaper")

    async def stop(self) -> None:
        async with self._meta_lock:
            self._stopped = True
            self._resumable_by_history.clear()
        if self._reaper_stop_event is not None:
            self._reaper_stop_event.set()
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
        sids = list(self._sessions.keys())
        if sids:
            await asyncio.gather(
                *(self._destroy_session(sid, cancel_first=True) for sid in sids),
                return_exceptions=True,
            )

    def stats_snapshot(self) -> Dict[str, int]:
        idle = sum(1 for s in self._sessions.values() if s.state == "IDLE")
        running = sum(1 for s in self._sessions.values() if s.state == "RUNNING")
        suspended = sum(1 for s in self._sessions.values() if s.state == "SUSPENDED_TOOL")
        return {
            "total": len(self._sessions),
            "idle": idle,
            "running": running,
            "suspended_tool": suspended,
        }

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
            await self._destroy_session(session_id, cancel_first=True)

    async def destroy_sessions_for_account(self, account_id: str) -> None:
        """Tear down every session currently bound to a disabled, deleted, or re-authenticated account."""
        async with self._meta_lock:
            self._account_epochs[account_id] = self._account_epochs.get(account_id, 0) + 1
            sids = [sid for sid, sess in self._sessions.items() if sess.account_id == account_id]
            for hk in [k for k, ref in self._resumable_by_history.items() if ref.account_id == account_id]:
                self._resumable_by_history.pop(hk, None)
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
                now = time.monotonic()
                idle_expired: List[str] = []
                dead_proc_sids: List[str] = []
                resumable_ttl = max(300.0, float(self.config.idle_session_ttl) * 10.0)
                async with self._meta_lock:
                    for sid, sess in self._sessions.items():
                        if not sess.proc.alive:
                            dead_proc_sids.append(sid)
                        elif sess.state == "IDLE" and (now - sess.last_used) > self.config.idle_session_ttl:
                            idle_expired.append(sid)
                    expired_refs = [
                        hk for hk, ref in self._resumable_by_history.items() if (now - ref.created_at) > resumable_ttl
                    ]
                    for hk in expired_refs:
                        self._resumable_by_history.pop(hk, None)
                for sid in idle_expired:
                    await self._destroy_session(sid, cancel_first=False, expected_states={"IDLE"})
                for sid in dead_proc_sids:
                    await self._destroy_session(sid, cancel_first=False, require_dead_proc=True)
                if self.account_manager is not None and self.config.account_idle_ttl > 0:
                    await self.account_manager.hibernate_idle_pools(
                        active_account_ids_fn=self.active_account_ids,
                        idle_ttl=self.config.account_idle_ttl,
                    )
        except asyncio.CancelledError:
            raise

    async def _reserve_session_slot(self) -> None:
        """Atomically reserve one capacity slot under `_meta_lock`, evicting IDLE/SUSPENDED victims if needed."""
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
            await self._destroy_session(
                victim_sid,
                cancel_first=(victim_state == "SUSPENDED_TOOL"),
                expected_states={victim_state},
            )

    async def _destroy_session(
        self,
        session_id: str,
        *,
        cancel_first: bool,
        expected_states: Optional[Set[str]] = None,
        require_dead_proc: bool = False,
        expected_session: Optional[ManagedSession] = None,
    ) -> None:
        """Atomically detach and tear down a session under a shielded cancel scope."""
        with anyio.CancelScope(shield=True):
            async with self._meta_lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return
                if expected_session is not None and sess is not expected_session:
                    return
                if expected_states is not None and sess.state not in expected_states:
                    return
                if require_dead_proc and sess.proc.alive:
                    return
                self._sessions.pop(session_id, None)
                if sess.history_hash and self._idle_by_history.get(sess.history_hash) == session_id:
                    self._idle_by_history.pop(sess.history_hash, None)
                for cid in list(sess.suspended_calls.keys()):
                    if self._suspended_by_call_id.get(cid) == session_id:
                        self._suspended_by_call_id.pop(cid, None)
                sess.state = "CLOSED"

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

    async def _create_session(
        self,
        req: CanonicalRequest,
        *,
        outbound_req: Optional[CanonicalRequest] = None,
        prompt_settings: Optional[PromptProtectionSettings] = None,
        exclude_account_ids: Optional[Set[str]] = None,
        attempted_account_out: Optional[List[str]] = None,
        attempted_epoch_out: Optional[List[int]] = None,
    ) -> ManagedSession:
        await self._reserve_session_slot()
        out_req = outbound_req or req
        eff_settings = prompt_settings or self._current_prompt_settings()
        has_tools = bool(out_req.tools)
        proc: Optional[AcpProcess] = None
        mcp_route: Optional[RegisteredMcpRoute] = None
        sid = ""
        registered = False
        account_id = ""
        account_state_epoch: Optional[int] = None
        counted_account = ""
        create_started_at = time.monotonic()

        try:
            if self.account_manager is not None:
                account_id, chosen_pool = await self.account_manager.select_pool_for_request(
                    active_counts=self.account_session_counts(),
                    exclude_account_ids=exclude_account_ids,
                )
                if account_id:
                    account_state_epoch = self.account_manager.get_account_state_epoch(account_id)
            else:
                account_id, chosen_pool = DEFAULT_ACCOUNT_ID, self.pool
            if account_id:
                async with self._meta_lock:
                    self._creating_counts[account_id] = self._creating_counts.get(account_id, 0) + 1
                    counted_account = account_id
            if attempted_account_out is not None and account_id:
                attempted_account_out[:] = [account_id]
            if attempted_epoch_out is not None and account_state_epoch is not None:
                attempted_epoch_out[:] = [account_state_epoch]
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
                    safety_timeout=max(self.config.tool_wait_timeout * 4.0, 600.0),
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

            target_thought = req.model_spec.thought_level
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
                mcp_route=mcp_route,
                state="RUNNING",
                fresh_offload_flags=(
                    (offload_flags_out[0], offload_flags_out[1]) if len(offload_flags_out) == 2 else None
                ),
                prompt_settings=eff_settings,
                api_token_id=req.api_token_id,
            )
            async with self._meta_lock:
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
                "text": m.text,
                "images": [hashlib.sha256(img.data_b64.encode("ascii")).hexdigest()[:16] for img in m.images],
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
        while idx >= 0 and req.messages[idx].role in ("user", "system"):
            if req.messages[idx].tool_results:
                idx -= 1
                break
            idx -= 1
        while idx >= 0 and req.messages[idx].role == "tool":
            idx -= 1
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
    ) -> Optional[ManagedSession]:
        """Re-open a persisted disk session via ACP `session/resume` without holding any IDLE worker RAM."""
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
            else:
                acct_id, chosen_pool = DEFAULT_ACCOUNT_ID, self.pool
            if acct_id:
                async with self._meta_lock:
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
                    safety_timeout=max(self.config.tool_wait_timeout * 4.0, 600.0),
                    on_tool_call=tool_deque.push,
                )
                mcp_servers = self.virtual_mcp.build_acp_mcp_config(mcp_route.route_token)

            await proc.resume_session(ref.session_id, mcp_servers=mcp_servers)
            resumed = True
            sess = ManagedSession(
                session_id=ref.session_id,
                proc=proc,
                model=ref.model,
                thought_level=ref.thought_level,
                system_prompt=req.system_prompt,
                has_tools=ref.has_tools,
                tool_deque=tool_deque,
                requested_thought_level=ref.requested_thought_level,
                tools_fingerprint=ref.tools_fingerprint,
                tool_choice_mode=ref.tool_choice_mode,
                tool_choice_name=ref.tool_choice_name,
                account_id=acct_id,
                account_state_epoch=(
                    self.account_manager.get_account_state_epoch(acct_id)
                    if self.account_manager is not None and acct_id
                    else None
                ),
                mcp_route=mcp_route,
                state="RUNNING",
                last_transcript_step_index=ref.last_transcript_step_index,
                last_transcript_byte_offset=ref.last_transcript_byte_offset,
                prompt_settings=ref.prompt_settings,
                api_token_id=ref.api_token_id,
            )
            async with self._meta_lock:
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
    ) -> Optional[ManagedSession]:
        """Reuse an idle RAM session (`memory`) or persisted disk session (`resume`) when exact prefix matches."""
        reuse_mode = self.config.session_reuse
        if reuse_mode == "off":
            return None
        if reuse_mode == "memory" and not self._idle_by_history:
            return None
        if reuse_mode == "resume" and not self._resumable_by_history:
            return None
        if (
            not req.messages
            or req.messages[-1].role != "user"
            or req.messages[-1].tool_results
            or req.trailing_tool_results
        ):
            return None
        out_req = outbound_req or req
        eff_settings = prompt_settings or self._current_prompt_settings()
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
            return None

        if self._estimate_request_chars(req) >= 65536:
            prefix_key = await asyncio.to_thread(req.prefix_hash)
        else:
            prefix_key = req.prefix_hash()
        if not prefix_key:
            return None

        if reuse_mode == "resume":
            async with self._meta_lock:
                ref = self._resumable_by_history.pop(prefix_key, None)
            if ref is None:
                return None
            if ref.api_token_id != req.api_token_id:
                return None
            if ref.prompt_settings is not None and ref.prompt_settings != eff_settings:
                return None
            return await self._try_resume_disk_session(req, ref, outbound_req=out_req)

        stale_sid: Optional[str] = None
        async with self._meta_lock:
            sid = self._idle_by_history.pop(prefix_key, None)
            if sid is None:
                return None
            sess = self._sessions.get(sid)
            if sess is None or sess.state != "IDLE" or not sess.proc.alive:
                return None
            if sess.api_token_id != req.api_token_id:
                # Re-insert under its original key (defense in depth; prefix_hash already includes api_token_id)
                self._idle_by_history[prefix_key] = sid
                return None
            if sess.prompt_settings is not None and sess.prompt_settings != eff_settings:
                stale_sid = sid
                sess = None
            else:
                sess.state = "RUNNING"
                sess.history_hash = None
                sess.last_used = time.monotonic()
                return sess
        if stale_sid is not None:
            await self._destroy_session(stale_sid, cancel_first=False, expected_states={"IDLE"})
        return None

    @staticmethod
    def _is_account_disabled_exc(exc: AcpProcessError) -> bool:
        if isinstance(exc.data, dict) and bool(exc.data.get("account_disabled")):
            return True
        return is_account_disabled_error_text(str(exc))

    async def stream_turn(self, req: CanonicalRequest) -> AsyncIterator[TurnEvent]:
        """Execute or resume a single API request turn and yield streaming TurnEvents."""
        eff_settings = self._effective_prompt_settings(req)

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
            inner = self._consume_active_turn(sess, req)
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

        # 2) Fast path B: Multi-turn prefix reuse on an existing idle/resumable ACP session.
        reused_sess = await self._try_claim_idle_session(
            req,
            outbound_req=out_req,
            prompt_settings=eff_settings,
        )
        ready_accts = self.account_manager.ready_account_count() if self.account_manager is not None else 1
        max_failover_attempts = min(3, ready_accts) if ready_accts >= 2 else 1
        max_total_attempts = min(32, max(max_failover_attempts, ready_accts)) if ready_accts >= 2 else 1
        failed_accounts: Set[str] = set()
        rate_limit_failovers = 0
        non_ban_failovers = 0

        for attempt_idx in range(max_total_attempts):
            sess = reused_sess if attempt_idx == 0 else None
            incremental = sess is not None

            # 3) Cold path: Spawn a fresh ACP session (excluding any account that failed with 0 output).
            if sess is None:
                attempted_acct: List[str] = []
                attempted_epoch: List[int] = []
                try:
                    sess = await self._create_session(
                        req,
                        outbound_req=out_req,
                        prompt_settings=eff_settings,
                        exclude_account_ids=failed_accounts if failed_accounts else None,
                        attempted_account_out=attempted_acct,
                        attempted_epoch_out=attempted_epoch,
                    )
                except AcpProcessError as create_exc:
                    is_ban = self._is_account_disabled_exc(create_exc)
                    if is_ban and attempted_acct and self.account_manager is not None:
                        with anyio.CancelScope(shield=True):
                            await self.account_manager.disable_account_for_upstream_ban(
                                attempted_acct[0],
                                reason=str(create_exc),
                                expected_epoch=attempted_epoch[0] if attempted_epoch else None,
                            )
                    # Only fail over when a specific account was selected and the failure is not a client 400 error.
                    has_remaining_ready = (
                        self.account_manager is None or self.account_manager.ready_account_count() > 0
                    )
                    can_failover_create = (
                        is_ban and has_remaining_ready
                        if is_ban
                        else (create_exc.code != 400 and non_ban_failovers + 1 < max_failover_attempts)
                    )
                    if attempted_acct and can_failover_create and attempt_idx + 1 < max_total_attempts:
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

                inner = self._consume_active_turn(sess, req)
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
                has_remaining_ready = (
                    self.account_manager is None or self.account_manager.ready_account_count() > 0
                )
                if is_ban:
                    can_failover = (not emitted_any) and has_remaining_ready and (attempt_idx + 1 < max_total_attempts)
                else:
                    can_failover_429 = (not is_rate_limit) or (rate_limit_failovers < 1)
                    can_failover = (
                        (not emitted_any)
                        and turn_exc.code != 400
                        and can_failover_429
                        and (non_ban_failovers + 1 < max_failover_attempts)
                        and (attempt_idx + 1 < max_total_attempts)
                    )
                if can_failover:
                    if is_rate_limit:
                        rate_limit_failovers += 1
                    elif not is_ban:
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
    ) -> AsyncIterator[TurnEvent]:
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
                # Defer draining to Step 3 when prompt_task is already done (and no tool call is queued)
                # so final error-only chunks arriving alongside RPC completion are inspected BEFORE yielding.
                if not turn.prompt_task.done() or not turn.tool_deque.empty():
                    for ev in _drain_updates_fifo():
                        yield ev

                # 2) Check for live (non-cancelled) virtual MCP tool calls.
                if not turn.tool_deque.empty():
                    last_activity = time.monotonic()
                    batch = [p for p in turn.tool_deque.pop_all() if not p.future.done()]
                    debounce_s = self.config.tool_batch_debounce_ms / 1000.0
                    if batch and debounce_s > 0:
                        deadline = time.monotonic() + debounce_s
                        while True:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            upd_wait = asyncio.create_task(turn.update_deque.wait_nonempty())
                            tool_wait = asyncio.create_task(turn.tool_deque.wait_nonempty())
                            try:
                                done, pending = await asyncio.wait(
                                    {upd_wait, tool_wait},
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
                            if not done:
                                break
                            for ev in _drain_updates_fifo():
                                yield ev
                            for p in turn.tool_deque.pop_all():
                                if not p.future.done():
                                    batch.append(p)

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
                    if new_off > sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = new_off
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

                    # Compute signature/anchor outside `_meta_lock` (skip both entirely unless signature resume is opt-in).
                    if self.config.allow_signature_tool_resume:
                        susp_sig = self._tool_batch_signature(batch_records)
                        susp_anchor = await asyncio.to_thread(
                            self._conversation_anchor, req.messages, req.tools_fingerprint
                        )
                    else:
                        susp_sig = ()
                        susp_anchor = ""
                    async with self._meta_lock:
                        if sess.state == "CLOSED" or sess.session_id not in self._sessions:
                            for p in batch:
                                if not p.future.done():
                                    p.future.set_exception(ToolCallCancelledError("Session closed"))
                            raise AcpProcessError("ACP session closed before tool dispatch")
                        sess.suspended_calls = {p.record.call_id: p for p in batch}
                        sess.suspended_order = tuple(p.record.call_id for p in batch)
                        sess.suspended_signature = susp_sig
                        sess.suspended_anchor = susp_anchor
                        sess.last_used = time.monotonic()
                        sess.state = "SUSPENDED_TOOL"
                        for cid in sess.suspended_calls:
                            self._suspended_by_call_id[cid] = sess.session_id
                        sess.suspended_watchdog = asyncio.create_task(
                            self._suspended_watchdog(sess.session_id, self.config.tool_wait_timeout),
                            name=f"acp-tool-watchdog-{sess.session_id[:8]}",
                        )
                        suspended_for_tool = True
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
                    if new_off > sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = new_off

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
                        self.config.session_reuse,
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
                    reuse_mode = self.config.session_reuse
                    sess.active_turn = None
                    sess.proc.detach_session_deque(sess.session_id)
                    sess.last_used = time.monotonic()

                    if reuse_mode == "off":
                        # Pure stateless mode: zero history hashing CPU and zero IDLE worker RAM.
                        completed = True
                        await self._destroy_session(sess.session_id, cancel_first=False)
                    else:
                        if self._estimate_request_chars(req) + len(final_assistant_text) >= 65536:
                            history_key = await asyncio.to_thread(
                                req.full_history_hash, assistant_text=final_assistant_text
                            )
                        else:
                            history_key = req.full_history_hash(assistant_text=final_assistant_text)

                        if reuse_mode == "resume":
                            resumable_ref: Optional[_ResumableSessionRef] = None
                            acct_epoch = 0
                            async with self._meta_lock:
                                if sess.state != "CLOSED" and not self._stopped:
                                    acct_epoch = self._account_epochs.get(sess.account_id, 0)
                                    resumable_ref = _ResumableSessionRef(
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
                                        api_token_id=sess.api_token_id,
                                    )
                                completed = True
                            # Always close the live worker FIRST before publishing the resumable disk ref,
                            # so a concurrent follow-up turn cannot resume the same session_id mid-close.
                            await self._destroy_session(
                                sess.session_id,
                                cancel_first=False,
                                expected_session=sess,
                            )
                            if resumable_ref is not None:
                                async with self._meta_lock:
                                    if (
                                        not self._stopped
                                        and self._account_epochs.get(resumable_ref.account_id, 0) == acct_epoch
                                    ):
                                        self._resumable_by_history[history_key] = resumable_ref
                                        self._resumable_by_history.move_to_end(history_key)
                                        cap_res = max(256, int(self.config.max_sessions) * 4)
                                        while len(self._resumable_by_history) > cap_res:
                                            self._resumable_by_history.popitem(last=False)
                        else:
                            displaced_idle_sid: Optional[str] = None
                            async with self._meta_lock:
                                if sess.state != "CLOSED":
                                    sess.state = "IDLE"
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
                    if self.account_manager is not None:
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
                wait_timeout = min(rem_phase, rem_idle, 1.5) if watch_active else min(rem_phase, rem_idle)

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

                if not done:
                    if watch_active:
                        w_scan = await asyncio.to_thread(
                            _scan_transcript_steps,
                            sess.proc.gemini_dir,
                            sess.session_id,
                            after_step_index=watch_step_idx,
                            byte_offset=watch_byte_off,
                        )
                        if w_scan.max_step_index > watch_step_idx:
                            watch_step_idx = w_scan.max_step_index
                        if w_scan.new_byte_offset > watch_byte_off:
                            watch_byte_off = w_scan.new_byte_offset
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

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            partial_upstream: Optional[UsageStats] = None
            if (
                emitted_event_count > 0
                or bool(emitted_text_parts)
                or bool(emitted_thought_parts)
                or _usage_has_tokens(turn.unbilled_turn_usage)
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
                    if p_off > sess.last_transcript_byte_offset:
                        sess.last_transcript_byte_offset = p_off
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
            if not outcome_recorded and self.account_manager is not None:
                with anyio.CancelScope(shield=True):
                    await self.account_manager.record_request_outcome(
                        sess.account_id,
                        ok=False,
                        error=str(exc),
                        usage=partial_upstream,
                        protocol=req.protocol,
                        model=req.model_spec.requested_model,
                        started_at=turn_started_at,
                    )
            raise
        finally:
            if not suspended_for_tool and not completed:
                await self._destroy_session(sess.session_id, cancel_first=True)
                if not sess.proc.alive:
                    await self.cleanup_dead_proc_sessions()

    async def _suspended_watchdog(self, session_id: str, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
            sess = self._sessions.get(session_id)
            if sess is not None and sess.state == "SUSPENDED_TOOL":
                log.warning("Suspended tool session %s timed out waiting for client tool_result", session_id)
                await self._destroy_session(
                    session_id,
                    cancel_first=True,
                    expected_states={"SUSPENDED_TOOL"},
                )
        except asyncio.CancelledError:
            raise
