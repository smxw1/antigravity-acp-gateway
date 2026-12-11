"""AGW-style call statistics, hourly trend, model breakdown, and token-to-quota-units accounting."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import pathlib
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .translators import UsageStats

log = logging.getLogger("agw_acp.stats")

_HOURLY_HISTORY_HOURS = 168
_MAX_GLOBAL_MODELS = 128
_MAX_ACCOUNT_MODELS = 64
_MAX_ACCOUNTS = 256
_MAX_HOURLY_LOAD = 512
_OVERFLOW_MODEL_KEY = "_other"
_UNIT_SCALE = 100.0  # 1 USD = 100 reference quota units (matches AGW)
_MODEL_SUFFIXES = (
    "-maxthinking",
    "-nothinking",
    "-extra-low",
    "-thinking",
    "-preview",
    "-minimal",
    "-medium",
    "-search",
    "-tiered",
    "-agent",
    "-think",
    "-xhigh",
    "-high",
    "-max",
    "-low",
)


@dataclass(frozen=True)
class ModelRate:
    """Official API token rate in USD per 1M tokens (supports cache write & long-context tiers)."""

    input_per_1m: float
    cached_per_1m: float
    output_per_1m: float
    thought_per_1m: float
    cache_write_per_1m: Optional[float] = None
    long_context_threshold: int = 0
    long_input_per_1m: float = 0.0
    long_cached_per_1m: float = 0.0
    long_cache_write_per_1m: Optional[float] = None
    long_output_per_1m: float = 0.0
    long_thought_per_1m: float = 0.0


# Official API standard paid-tier rates (USD / 1M tokens, verified 2026-12 against Google pricing.md & Anthropic docs).
DEFAULT_MODEL_RATES: Dict[str, ModelRate] = {
    # Anthropic Claude 5.5 (1M flat context, 0.05x cache read, 1.25x 5m cache write)
    "claude-opus-5-5": ModelRate(4.00, 0.20, 20.00, 20.00, cache_write_per_1m=5.00),
    "claude-opus-5.5": ModelRate(4.00, 0.20, 20.00, 20.00, cache_write_per_1m=5.00),
    "claude-sonnet-5-5": ModelRate(2.00, 0.10, 10.00, 10.00, cache_write_per_1m=2.50),
    "claude-sonnet-5.5": ModelRate(2.00, 0.10, 10.00, 10.00, cache_write_per_1m=2.50),
    "claude-haiku-5-5": ModelRate(
        0.10,
        0.01,
        0.50,
        0.50,
        cache_write_per_1m=0.125,
        long_context_threshold=100_000,
        long_input_per_1m=0.50,
        long_cached_per_1m=0.05,
        long_cache_write_per_1m=0.625,
        long_output_per_1m=2.50,
        long_thought_per_1m=2.50,
    ),
    "claude-haiku-5.5": ModelRate(
        0.10,
        0.01,
        0.50,
        0.50,
        cache_write_per_1m=0.125,
        long_context_threshold=100_000,
        long_input_per_1m=0.50,
        long_cached_per_1m=0.05,
        long_cache_write_per_1m=0.625,
        long_output_per_1m=2.50,
        long_thought_per_1m=2.50,
    ),
    # Anthropic Claude 4.5 / 4.6 (0.1x cache read, 1.25x 5m cache write)
    "claude-opus-4-6": ModelRate(5.00, 0.50, 25.00, 25.00, cache_write_per_1m=6.25),
    "claude-opus-4.6": ModelRate(5.00, 0.50, 25.00, 25.00, cache_write_per_1m=6.25),
    "claude-opus-4-5": ModelRate(5.00, 0.50, 25.00, 25.00, cache_write_per_1m=6.25),
    "claude-opus-4.5": ModelRate(5.00, 0.50, 25.00, 25.00, cache_write_per_1m=6.25),
    "claude-sonnet-4-6": ModelRate(3.00, 0.30, 15.00, 15.00, cache_write_per_1m=3.75),
    "claude-sonnet-4.6": ModelRate(3.00, 0.30, 15.00, 15.00, cache_write_per_1m=3.75),
    "claude-sonnet-4-5": ModelRate(3.00, 0.30, 15.00, 15.00, cache_write_per_1m=3.75),
    "claude-sonnet-4.5": ModelRate(3.00, 0.30, 15.00, 15.00, cache_write_per_1m=3.75),
    "claude-haiku-4-5": ModelRate(1.00, 0.10, 5.00, 5.00, cache_write_per_1m=1.25),
    "claude-haiku-4.5": ModelRate(1.00, 0.10, 5.00, 5.00, cache_write_per_1m=1.25),
    # Generic Claude family fallbacks (current generation)
    "claude-opus": ModelRate(4.00, 0.20, 20.00, 20.00, cache_write_per_1m=5.00),
    "claude-sonnet": ModelRate(2.00, 0.10, 10.00, 10.00, cache_write_per_1m=2.50),
    "claude-haiku": ModelRate(1.00, 0.10, 5.00, 5.00, cache_write_per_1m=1.25),
    # Google Gemini 4 family (1M unified flat context, 0.05x implicit cache read, Dec 1 2026 standard rates)
    "gemini-4-carbon": ModelRate(4.00, 0.20, 20.00, 20.00),
    "gemini-4-argon": ModelRate(4.00, 0.20, 20.00, 20.00),
    "gemini-4-neon": ModelRate(3.00, 0.15, 15.00, 15.00),
    "gemini-4-hydrogen": ModelRate(1.50, 0.075, 7.50, 7.50),
    # Antigravity Orchestrator aliases (map directly to their backing Gemini 4 tier)
    "gemini-pro-orchestrator-neon": ModelRate(3.00, 0.15, 15.00, 15.00),
    "gemini-pro-orchestrator-argon": ModelRate(4.00, 0.20, 20.00, 20.00),
    "gemini-pro-orchestrator-carbon": ModelRate(4.00, 0.20, 20.00, 20.00),
    "gemini-pro-orchestrator": ModelRate(4.00, 0.20, 20.00, 20.00),
    # Google Gemini 3.x / 2.5 Pro (>200K long-context tiering)
    "gemini-3.1-pro": ModelRate(
        2.00,
        0.20,
        12.00,
        12.00,
        long_context_threshold=200_000,
        long_input_per_1m=4.00,
        long_cached_per_1m=0.40,
        long_output_per_1m=18.00,
        long_thought_per_1m=18.00,
    ),
    "gemini-3-pro": ModelRate(
        2.00,
        0.20,
        12.00,
        12.00,
        long_context_threshold=200_000,
        long_input_per_1m=4.00,
        long_cached_per_1m=0.40,
        long_output_per_1m=18.00,
        long_thought_per_1m=18.00,
    ),
    "gemini-2.5-pro": ModelRate(
        1.25,
        0.125,
        10.00,
        10.00,
        long_context_threshold=200_000,
        long_input_per_1m=2.50,
        long_cached_per_1m=0.25,
        long_output_per_1m=15.00,
        long_thought_per_1m=15.00,
    ),
    # Google Gemini 3.x / 2.5 Flash & Flash-Lite
    "gemini-3.8-flash": ModelRate(0.75, 0.075, 3.75, 3.75),
    "gemini-3.6-flash": ModelRate(0.75, 0.075, 3.75, 3.75),
    "gemini-3.5-flash-lite": ModelRate(0.30, 0.03, 2.50, 2.50),
    "gemini-3.5-flash": ModelRate(0.50, 0.05, 3.00, 3.00),
    "gemini-3.1-flash-lite": ModelRate(0.25, 0.025, 1.50, 1.50),
    "gemini-3-flash": ModelRate(0.50, 0.05, 3.00, 3.00),
    "gemini-2.5-flash-lite": ModelRate(0.10, 0.025, 0.40, 0.40),
    "gemini-2.5-flash": ModelRate(0.30, 0.075, 2.50, 2.50),
    "gpt-oss": ModelRate(0.50, 0.125, 2.00, 2.00),
    "default": ModelRate(1.00, 0.25, 4.00, 4.00),
}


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


def normalize_model_key(model_name: str) -> str:
    key = (model_name or "").strip().lower()
    if not key:
        return "default"
    if "/" in key:
        key = key.rsplit("/", 1)[-1]
    changed = True
    while changed:
        changed = False
        for suffix in _MODEL_SUFFIXES:
            if key.endswith(suffix) and len(key) > len(suffix):
                key = key[: -len(suffix)]
                changed = True
    return key or "default"


_WARNED_UNKNOWN_MODELS_LOCK = threading.Lock()
_WARNED_UNKNOWN_MODELS: set[str] = set()
_CUSTOM_RATES_CACHE_LOCK = threading.Lock()
_CUSTOM_RATES_CACHE_RAW: Optional[str] = None
_CUSTOM_RATES_CACHE: Dict[str, ModelRate] = {}


def _safe_optional_nonneg_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) and f >= 0.0 else default
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if math.isfinite(f) and f >= 0.0 else default
        except (ValueError, OverflowError):
            return default
    return default


def _load_custom_model_rates_from_env() -> Dict[str, ModelRate]:
    """Parse optional `ACP_MODEL_RATES_JSON` overrides (cached by raw env string)."""
    global _CUSTOM_RATES_CACHE_RAW, _CUSTOM_RATES_CACHE
    raw = (os.getenv("ACP_MODEL_RATES_JSON") or "").strip()
    with _CUSTOM_RATES_CACHE_LOCK:
        if raw == _CUSTOM_RATES_CACHE_RAW:
            return _CUSTOM_RATES_CACHE
    parsed: Dict[str, ModelRate] = {}
    if raw:
        try:
            obj = json.loads(raw)
            if isinstance(obj, Mapping):
                for mk, mv in obj.items():
                    if not isinstance(mk, str) or not mk.strip() or not isinstance(mv, Mapping):
                        continue
                    in_r = _safe_float(mv.get("input", mv.get("input_per_1m")))
                    out_r = _safe_float(mv.get("output", mv.get("output_per_1m")))
                    if in_r <= 0.0 and out_r <= 0.0:
                        continue
                    cr_r = _safe_optional_nonneg_float(mv.get("cached", mv.get("cached_per_1m")), round(in_r * 0.1, 6))
                    raw_cw = mv.get("cache_write", mv.get("cache_write_per_1m"))
                    cw_r = _safe_optional_nonneg_float(raw_cw, in_r) if raw_cw is not None else None
                    th_r = _safe_optional_nonneg_float(mv.get("thought", mv.get("thought_per_1m")), out_r)
                    lc_thr = _safe_int(mv.get("long_context_threshold"))
                    raw_lc_in = mv.get("long_input", mv.get("long_input_per_1m"))
                    raw_lc_out = mv.get("long_output", mv.get("long_output_per_1m"))
                    has_lc = lc_thr > 0 and (
                        _safe_float(raw_lc_in) > 0.0 or _safe_float(raw_lc_out) > 0.0
                    )
                    if has_lc:
                        lc_in = _safe_optional_nonneg_float(raw_lc_in, in_r)
                        lc_out = _safe_optional_nonneg_float(raw_lc_out, out_r)
                        lc_cr = _safe_optional_nonneg_float(
                            mv.get("long_cached", mv.get("long_cached_per_1m")),
                            round(lc_in * 0.1, 6),
                        )
                        raw_lc_cw = mv.get("long_cache_write", mv.get("long_cache_write_per_1m"))
                        if raw_lc_cw is not None:
                            lc_cw: Optional[float] = _safe_optional_nonneg_float(raw_lc_cw, lc_in)
                        elif cw_r is not None and in_r > 0.0:
                            lc_cw = round(lc_in * (cw_r / in_r), 6)
                        else:
                            lc_cw = None
                        lc_th = _safe_optional_nonneg_float(
                            mv.get("long_thought", mv.get("long_thought_per_1m")),
                            lc_out,
                        )
                    else:
                        lc_thr = 0
                        lc_in = lc_out = lc_cr = lc_th = 0.0
                        lc_cw = None
                    parsed[normalize_model_key(mk)] = ModelRate(
                        input_per_1m=in_r,
                        cached_per_1m=cr_r,
                        output_per_1m=out_r,
                        thought_per_1m=th_r,
                        cache_write_per_1m=cw_r,
                        long_context_threshold=lc_thr,
                        long_input_per_1m=lc_in,
                        long_cached_per_1m=lc_cr,
                        long_cache_write_per_1m=lc_cw,
                        long_output_per_1m=lc_out,
                        long_thought_per_1m=lc_th,
                    )
        except Exception as exc:
            log.warning("Ignoring invalid ACP_MODEL_RATES_JSON: %s", exc)
    with _CUSTOM_RATES_CACHE_LOCK:
        _CUSTOM_RATES_CACHE_RAW = raw
        _CUSTOM_RATES_CACHE = parsed
    return parsed


def resolve_model_rate(model_name: str) -> Tuple[str, ModelRate]:
    norm = normalize_model_key(model_name)
    custom_rates = _load_custom_model_rates_from_env()
    if custom_rates:
        if norm in custom_rates:
            return norm, custom_rates[norm]
        c_prefix = [k for k in custom_rates if k != "default" and norm.startswith(k)]
        if c_prefix:
            best = max(c_prefix, key=len)
            return best, custom_rates[best]
    if norm in DEFAULT_MODEL_RATES:
        return norm, DEFAULT_MODEL_RATES[norm]
    prefix_matches = [k for k in DEFAULT_MODEL_RATES if k != "default" and norm.startswith(k)]
    if prefix_matches:
        best = max(prefix_matches, key=len)
        return best, DEFAULT_MODEL_RATES[best]
    family_hints = (
        ("claude-opus", "claude-opus"),
        ("claude-sonnet", "claude-sonnet"),
        ("claude-haiku", "claude-haiku"),
        ("orchestrator-neon", "gemini-4-neon"),
        ("orchestrator-argon", "gemini-4-argon"),
        ("orchestrator", "gemini-4-carbon"),
        ("neon", "gemini-4-neon"),
        ("argon", "gemini-4-argon"),
        ("carbon", "gemini-4-carbon"),
        ("hydrogen", "gemini-4-hydrogen"),
        ("flash-lite", "gemini-3.5-flash-lite"),
        ("flash", "gemini-3-flash"),
        ("pro", "gemini-3.1-pro"),
        ("gpt", "gpt-oss"),
    )
    for hint, target in family_hints:
        if hint in norm:
            return target, DEFAULT_MODEL_RATES[target]
    default_rate = custom_rates.get("default") or DEFAULT_MODEL_RATES["default"]
    if norm and norm != "default":
        should_warn = False
        with _WARNED_UNKNOWN_MODELS_LOCK:
            if norm not in _WARNED_UNKNOWN_MODELS and len(_WARNED_UNKNOWN_MODELS) < 256:
                _WARNED_UNKNOWN_MODELS.add(norm)
                should_warn = True
        if should_warn:
            log.warning(
                "Unknown model %r (normalized=%r) falling back to default pricing rate (%.2f/%.2f USD per 1M tokens)",
                model_name,
                norm,
                default_rate.input_per_1m,
                default_rate.output_per_1m,
            )
    return "default", default_rate


def _compute_usage_cost_detailed(
    model_name: str, usage: Optional[UsageStats]
) -> Tuple[int, int, int, int, int, bool, float, float]:
    """Compute (prompt_tokens, cached_read, cached_write, output_tokens, thought_tokens, is_long_context, cost_usd, quota_units)."""
    if usage is None:
        return 0, 0, 0, 0, 0, False, 0.0, 0.0
    raw_in = _safe_int(usage.input_tokens)
    cache_write = _safe_int(usage.cached_write_tokens)
    cached_read = _safe_int(usage.cached_read_tokens)
    prompt_tok = raw_in + cache_write + cached_read
    out_total = _safe_int(usage.total_completion_tokens)
    thought_tok = min(_safe_int(usage.thought_tokens), out_total)
    visible_out = max(0, out_total - thought_tok)

    _, rate = resolve_model_rate(model_name)
    # Use peak single-step prompt length (when tracked across multi-step turns) so summed internal retries
    # do not falsely trigger 2x-5x long-context pricing tiers.
    tier_prompt_tok = _safe_int(getattr(usage, "peak_prompt_tokens", 0)) or prompt_tok
    is_long_context = bool(rate.long_context_threshold > 0 and tier_prompt_tok > rate.long_context_threshold)
    if is_long_context:
        in_r = rate.long_input_per_1m
        cr_r = rate.long_cached_per_1m
        cw_r = rate.long_cache_write_per_1m if rate.long_cache_write_per_1m is not None else in_r
        out_r = rate.long_output_per_1m
        th_r = rate.long_thought_per_1m
    else:
        in_r = rate.input_per_1m
        cr_r = rate.cached_per_1m
        cw_r = rate.cache_write_per_1m if rate.cache_write_per_1m is not None else in_r
        out_r = rate.output_per_1m
        th_r = rate.thought_per_1m

    raw_cost = (
        raw_in * in_r
        + cache_write * cw_r
        + cached_read * cr_r
        + visible_out * out_r
        + thought_tok * th_r
    ) / 1_000_000.0
    cost_usd = raw_cost if math.isfinite(raw_cost) and raw_cost >= 0.0 else 0.0
    quota_units = cost_usd * _UNIT_SCALE
    return prompt_tok, cached_read, cache_write, out_total, thought_tok, is_long_context, round(cost_usd, 8), round(quota_units, 6)


def compute_usage_cost(model_name: str, usage: Optional[UsageStats]) -> Tuple[int, int, int, int, float, float]:
    """Compute (prompt_tokens, cached_tokens, output_tokens, thought_tokens, cost_usd, quota_units).

    Follows verified agy acp 1.5.21+ and official API billing semantics:
    - prompt_tokens = input + cached_read + cached_write
    - cached_write is billed at `cache_write_per_1m` (1.25x for Claude, 1.0x for Gemini implicit cache)
    - output_tokens = max(output, thought) — thought is already included in output_tokens, never double-counted
    - Models with `long_context_threshold` (e.g. Gemini 3.1 Pro >200K, Claude Haiku 5.5 >100K) switch the whole turn
      to their long-context rate tier when `prompt_tokens > threshold`.
    """
    prompt_tok, cached_read, _cache_write, out_total, thought_tok, _is_long, cost_usd, quota_units = (
        _compute_usage_cost_detailed(model_name, usage)
    )
    return prompt_tok, cached_read, out_total, thought_tok, cost_usd, quota_units


def _as_local_aware(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now().astimezone()
    if now.tzinfo is None:
        return now.astimezone()
    return now.astimezone()


def _as_utc(now: Optional[datetime] = None) -> datetime:
    return _as_local_aware(now).astimezone(timezone.utc)


def _today_str(now: Optional[datetime] = None) -> str:
    return _as_local_aware(now).strftime("%Y-%m-%d")


def _hour_key_utc(now: Optional[datetime] = None) -> str:
    return _as_utc(now).strftime("%Y-%m-%d %H")


def _empty_model_bucket(*, tier_tracked: bool = True) -> Dict[str, Any]:
    return {
        "total": 0,
        "errors": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "cached_write_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "long_input_tokens": 0,
        "long_cached_tokens": 0,
        "long_cached_write_tokens": 0,
        "long_output_tokens": 0,
        "long_thought_tokens": 0,
        "tier_tracked": bool(tier_tracked),
        "cost_usd": 0.0,
        "quota_units": 0.0,
    }


def _empty_account_bucket(protocol: str, account_id: str, label: str = "", email: str = "") -> Dict[str, Any]:
    return {
        "protocol": protocol,
        "account_id": account_id,
        "label": label or account_id,
        "email": email,
        "requests": 0,
        "errors": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "cached_write_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "quota_units": 0.0,
        "last_used": 0.0,
        "models": {},
    }


def _sanitize_model_bucket(raw: Any) -> Dict[str, Any]:
    b = _empty_model_bucket(tier_tracked=True)
    if not isinstance(raw, Mapping):
        return b
    in_tok = _safe_int(raw.get("input_tokens"))
    cr_tok = min(_safe_int(raw.get("cached_tokens")), in_tok)
    cw_tok = min(_safe_int(raw.get("cached_write_tokens")), max(0, in_tok - cr_tok))
    out_tok = _safe_int(raw.get("output_tokens"))
    th_tok = min(_safe_int(raw.get("thought_tokens")), out_tok)
    l_in = min(_safe_int(raw.get("long_input_tokens")), in_tok)
    l_cr = min(_safe_int(raw.get("long_cached_tokens")), l_in, cr_tok)
    l_cw = min(_safe_int(raw.get("long_cached_write_tokens")), max(0, l_in - l_cr), cw_tok)
    l_out = min(_safe_int(raw.get("long_output_tokens")), out_tok)
    l_th = min(_safe_int(raw.get("long_thought_tokens")), l_out, th_tok)
    if "tier_tracked" in raw:
        tier_tracked = bool(raw.get("tier_tracked"))
    else:
        # Legacy stats.json bucket with existing tokens does not have exact per-turn tier split recorded.
        tier_tracked = in_tok == 0 and out_tok == 0
    b["total"] = _safe_int(raw.get("total"))
    b["errors"] = _safe_int(raw.get("errors"))
    b["input_tokens"] = in_tok
    b["cached_tokens"] = cr_tok
    b["cached_write_tokens"] = cw_tok
    b["output_tokens"] = out_tok
    b["thought_tokens"] = th_tok
    b["long_input_tokens"] = l_in
    b["long_cached_tokens"] = l_cr
    b["long_cached_write_tokens"] = l_cw
    b["long_output_tokens"] = l_out
    b["long_thought_tokens"] = l_th
    b["tier_tracked"] = tier_tracked
    b["cost_usd"] = round(_safe_float(raw.get("cost_usd")), 8)
    b["quota_units"] = round(_safe_float(raw.get("quota_units")), 6)
    return b


def _sanitize_account_bucket(key: str, raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return None
    protocol = str(raw.get("protocol") or "").strip().lower()
    account_id = str(raw.get("account_id") or "").strip()
    if not account_id and ":" in key:
        protocol, account_id = key.split(":", 1)
    if protocol not in ("openai", "anthropic", "gemini"):
        protocol = "openai"
    if not account_id:
        return None
    b = _empty_account_bucket(
        protocol=protocol,
        account_id=account_id[:48],
        label=str(raw.get("label") or account_id)[:80],
        email=str(raw.get("email") or "")[:160],
    )
    b["requests"] = _safe_int(raw.get("requests"))
    b["errors"] = _safe_int(raw.get("errors"))
    b["input_tokens"] = _safe_int(raw.get("input_tokens"))
    b["cached_tokens"] = min(_safe_int(raw.get("cached_tokens")), b["input_tokens"])
    b["cached_write_tokens"] = min(
        _safe_int(raw.get("cached_write_tokens")),
        max(0, b["input_tokens"] - b["cached_tokens"]),
    )
    b["output_tokens"] = _safe_int(raw.get("output_tokens"))
    b["thought_tokens"] = min(_safe_int(raw.get("thought_tokens")), b["output_tokens"])
    b["total_tokens"] = b["input_tokens"] + b["output_tokens"]
    b["cost_usd"] = round(_safe_float(raw.get("cost_usd")), 8)
    b["quota_units"] = round(_safe_float(raw.get("quota_units")), 6)
    b["last_used"] = _safe_float(raw.get("last_used"))
    raw_models = raw.get("models")
    if isinstance(raw_models, Mapping):
        models_clean: Dict[str, Dict[str, Any]] = {}
        for mk, mv in list(raw_models.items())[: _MAX_ACCOUNT_MODELS + 1]:
            if isinstance(mk, str) and mk.strip():
                models_clean[mk.strip()[:120]] = _sanitize_model_bucket(mv)
        if _OVERFLOW_MODEL_KEY in raw_models and _OVERFLOW_MODEL_KEY not in models_clean:
            models_clean[_OVERFLOW_MODEL_KEY] = _sanitize_model_bucket(raw_models[_OVERFLOW_MODEL_KEY])
        b["models"] = models_clean
    return b


def _bounded_model_key(store: Dict[str, Dict[str, Any]], model_id: str, max_entries: int) -> str:
    if model_id in store or len(store) < max_entries:
        return model_id
    return _OVERFLOW_MODEL_KEY


def _ensure_account_cap(store: Dict[str, Dict[str, Any]], acct_key: str) -> None:
    if acct_key in store or len(store) < _MAX_ACCOUNTS:
        return
    # Evict the stalest account entry so bounded memory/disk size holds indefinitely.
    oldest_key = min(store.items(), key=lambda kv: kv[1].get("last_used", 0.0))[0]
    del store[oldest_key]


class StatsCollector:
    """Thread-safe call statistics collector with midnight rollover, bounded maps, and atomic persistence.

    Lock ordering invariant: always acquire `_save_lock` BEFORE `_lock` (never `_lock` -> `_save_lock`).
    """

    def __init__(self, stats_path: pathlib.Path, *, save_interval: float = 5.0) -> None:
        self._path = stats_path.resolve()
        self._save_interval = max(0.0, float(save_interval))
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()

        self._date: str = _today_str()
        self._total: int = 0
        self._errors: int = 0
        self._input_tokens: int = 0
        self._cached_tokens: int = 0
        self._output_tokens: int = 0
        self._thought_tokens: int = 0
        self._cost_usd: float = 0.0
        self._quota_units: float = 0.0

        self._hourly: Dict[str, Dict[str, int]] = {}  # keyed by UTC "%Y-%m-%d %H"
        self._models: Dict[str, Dict[str, Any]] = {}
        self._accounts_today: Dict[str, Dict[str, Any]] = {}
        self._accounts_total: Dict[str, Dict[str, Any]] = {}

        self._state_seq: int = 0
        self._dirty: bool = False
        self._last_save: float = time.monotonic() - self._save_interval
        self._bg_save_task: Optional[asyncio.Task[None]] = None

        self._load_sync()

    def _rollover_if_needed_locked(self, now: Optional[datetime] = None) -> None:
        today = _today_str(now)
        if today <= self._date:
            return
        self._date = today
        self._total = 0
        self._errors = 0
        self._input_tokens = 0
        self._cached_tokens = 0
        self._output_tokens = 0
        self._thought_tokens = 0
        self._cost_usd = 0.0
        self._quota_units = 0.0
        self._models = {}
        self._accounts_today = {}
        self._state_seq += 1
        self._dirty = True

    def _prune_hourly_locked(self, now: Optional[datetime] = None) -> None:
        ref_utc = _as_utc(now)
        cutoff = (ref_utc - timedelta(hours=_HOURLY_HISTORY_HOURS)).strftime("%Y-%m-%d %H")
        max_future = (ref_utc + timedelta(hours=2)).strftime("%Y-%m-%d %H")
        stale = [k for k in self._hourly if k < cutoff or k > max_future]
        for k in stale:
            del self._hourly[k]

    def _load_sync(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Failed to load stats file %s: %s", self._path, exc)
            return
        if not isinstance(raw, Mapping):
            return

        # Cross-day cumulative account consumption
        raw_total_accts = raw.get("accounts_total")
        if isinstance(raw_total_accts, Mapping):
            for ak, av in list(raw_total_accts.items())[:_MAX_ACCOUNTS]:
                cleaned = _sanitize_account_bucket(str(ak), av)
                if cleaned is not None:
                    self._accounts_total[f"{cleaned['protocol']}:{cleaned['account_id']}"] = cleaned

        # Hourly rolling history (validated strict "%Y-%m-%d %H" keys, UTC)
        raw_hourly = raw.get("hourly")
        if isinstance(raw_hourly, Mapping):
            for hk, hv in list(raw_hourly.items())[:_MAX_HOURLY_LOAD]:
                if not isinstance(hk, str) or len(hk) != 13:
                    continue
                try:
                    datetime.strptime(hk, "%Y-%m-%d %H")
                except ValueError:
                    continue
                if isinstance(hv, Mapping):
                    self._hourly[hk] = {
                        "total": _safe_int(hv.get("total")),
                        "errors": _safe_int(hv.get("errors")),
                        "tokens": _safe_int(hv.get("tokens")),
                    }
                else:
                    self._hourly[hk] = {"total": _safe_int(hv), "errors": 0, "tokens": 0}
            self._prune_hourly_locked()

        today = _today_str()
        stored_date = str(raw.get("date") or "").strip()
        if stored_date != today:
            self._date = today
            return

        self._date = stored_date
        self._total = _safe_int(raw.get("total"))
        self._errors = _safe_int(raw.get("errors"))
        self._input_tokens = _safe_int(raw.get("input_tokens"))
        self._cached_tokens = _safe_int(raw.get("cached_tokens"))
        self._output_tokens = _safe_int(raw.get("output_tokens"))
        self._thought_tokens = _safe_int(raw.get("thought_tokens"))
        self._cost_usd = round(_safe_float(raw.get("cost_usd")), 8)
        self._quota_units = round(_safe_float(raw.get("quota_units")), 6)

        raw_models = raw.get("models")
        if isinstance(raw_models, Mapping):
            for mk, mv in list(raw_models.items())[: _MAX_GLOBAL_MODELS + 1]:
                if isinstance(mk, str) and mk.strip():
                    self._models[mk.strip()[:120]] = _sanitize_model_bucket(mv)
            if _OVERFLOW_MODEL_KEY in raw_models and _OVERFLOW_MODEL_KEY not in self._models:
                self._models[_OVERFLOW_MODEL_KEY] = _sanitize_model_bucket(raw_models[_OVERFLOW_MODEL_KEY])

        raw_today_accts = raw.get("accounts_today")
        if isinstance(raw_today_accts, Mapping):
            for ak, av in list(raw_today_accts.items())[:_MAX_ACCOUNTS]:
                cleaned = _sanitize_account_bucket(str(ak), av)
                if cleaned is not None:
                    self._accounts_today[f"{cleaned['protocol']}:{cleaned['account_id']}"] = cleaned

    def _build_persist_dict_locked(self) -> Dict[str, Any]:
        return {
            "version": 2,
            "date": self._date,
            "updated_at": time.time(),
            "total": self._total,
            "errors": self._errors,
            "input_tokens": self._input_tokens,
            "cached_tokens": self._cached_tokens,
            "output_tokens": self._output_tokens,
            "thought_tokens": self._thought_tokens,
            "cost_usd": round(self._cost_usd, 8),
            "quota_units": round(self._quota_units, 6),
            "hourly": {k: dict(v) for k, v in self._hourly.items()},
            "models": {k: dict(v) for k, v in self._models.items()},
            "accounts_today": {
                k: {**v, "models": {mk: dict(mv) for mk, mv in v["models"].items()}}
                for k, v in self._accounts_today.items()
            },
            "accounts_total": {
                k: {**v, "models": {mk: dict(mv) for mk, mv in v["models"].items()}}
                for k, v in self._accounts_total.items()
            },
        }

    def _persist_latest_sync(self, *, force: bool = False) -> None:
        """Persist latest state under strict `_save_lock -> _lock` ordering; backs off and preserves `_dirty` on OSError."""
        with self._save_lock:
            with self._lock:
                if not self._dirty:
                    return
                now_mono = time.monotonic()
                if not force and (now_mono - self._last_save) < self._save_interval:
                    return
                snap_seq = self._state_seq
                payload = self._build_persist_dict_locked()

            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                fd, tmp_name = tempfile.mkstemp(prefix=".stats_", suffix=".tmp", dir=str(self._path.parent))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                        fh.write(data)
                    if os.name != "nt":
                        try:
                            os.chmod(tmp_name, 0o600)
                        except OSError:
                            pass
                    os.replace(tmp_name, self._path)
                finally:
                    if os.path.exists(tmp_name):
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
            except (OSError, ValueError) as exc:
                log.warning("Failed to persist stats to %s: %s", self._path, exc)
                with self._lock:
                    self._last_save = time.monotonic()
                return

            with self._lock:
                self._last_save = time.monotonic()
                if self._state_seq == snap_seq:
                    self._dirty = False

    async def _async_save_once(self, initial_delay: float = 0.0) -> None:
        delay = max(0.0, float(initial_delay))
        try:
            while True:
                if delay > 0:
                    await asyncio.sleep(delay)
                await asyncio.to_thread(self._persist_latest_sync, force=False)
                with self._lock:
                    if not self._dirty:
                        return
                    elapsed = time.monotonic() - self._last_save
                    delay = max(0.1, self._save_interval - elapsed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("Background stats save failed: %s", exc)
        finally:
            if self._bg_save_task is asyncio.current_task():
                self._bg_save_task = None

    def flush(self) -> None:
        """Persist any unsaved stats atomically to disk."""
        self._persist_latest_sync(force=True)

    async def flush_async(self) -> None:
        """Cancel any sleeping trailing flush timer and persist all unsaved stats off the asyncio event loop."""
        bg = self._bg_save_task
        if bg is not None and not bg.done():
            bg.cancel()
            try:
                await bg
            except (asyncio.CancelledError, Exception):
                pass
        await asyncio.to_thread(self._persist_latest_sync, force=True)

    def record_call(
        self,
        *,
        account_id: str,
        protocol: str,
        model: str,
        ok: bool,
        usage: Optional[UsageStats] = None,
        label: str = "",
        email: str = "",
        now: Optional[datetime] = None,
    ) -> None:
        """Record one completed or failed API turn."""
        ref = _as_local_aware(now)
        raw_proto = (protocol or "").strip().lower()
        proto = raw_proto if raw_proto in ("openai", "anthropic", "gemini") else "openai"
        model_id = (model or "unknown").strip()[:120] or "unknown"
        acct_id = (account_id or "default").strip()[:48] or "default"
        acct_key = f"{proto}:{acct_id}"

        prompt_tok, cached_tok, cache_write_tok, out_tok, thought_tok, is_long_ctx, cost_usd, quota_units = (
            _compute_usage_cost_detailed(model_id, usage)
        )
        turn_tokens = prompt_tok + out_tok
        ts = ref.timestamp()
        hk = _hour_key_utc(ref)

        should_save = False
        with self._lock:
            self._rollover_if_needed_locked(ref)
            self._total += 1
            if not ok:
                self._errors += 1
            self._input_tokens += prompt_tok
            self._cached_tokens += cached_tok
            self._output_tokens += out_tok
            self._thought_tokens += thought_tok
            self._cost_usd = round(self._cost_usd + cost_usd, 8)
            self._quota_units = round(self._quota_units + quota_units, 6)

            hb = self._hourly.setdefault(hk, {"total": 0, "errors": 0, "tokens": 0})
            hb["total"] += 1
            if not ok:
                hb["errors"] += 1
            hb["tokens"] += turn_tokens
            self._prune_hourly_locked(ref)

            global_mk = _bounded_model_key(self._models, model_id, _MAX_GLOBAL_MODELS)
            mb = self._models.setdefault(global_mk, _empty_model_bucket())
            mb["total"] += 1
            if not ok:
                mb["errors"] += 1
            mb["input_tokens"] += prompt_tok
            mb["cached_tokens"] += cached_tok
            mb["cached_write_tokens"] = _safe_int(mb.get("cached_write_tokens")) + cache_write_tok
            mb["output_tokens"] += out_tok
            mb["thought_tokens"] += thought_tok
            if is_long_ctx:
                mb["long_input_tokens"] = _safe_int(mb.get("long_input_tokens")) + prompt_tok
                mb["long_cached_tokens"] = _safe_int(mb.get("long_cached_tokens")) + cached_tok
                mb["long_cached_write_tokens"] = _safe_int(mb.get("long_cached_write_tokens")) + cache_write_tok
                mb["long_output_tokens"] = _safe_int(mb.get("long_output_tokens")) + out_tok
                mb["long_thought_tokens"] = _safe_int(mb.get("long_thought_tokens")) + thought_tok
            mb["cost_usd"] = round(mb["cost_usd"] + cost_usd, 8)
            mb["quota_units"] = round(mb["quota_units"] + quota_units, 6)

            for store in (self._accounts_today, self._accounts_total):
                _ensure_account_cap(store, acct_key)
                ab = store.get(acct_key)
                if ab is None:
                    ab = _empty_account_bucket(proto, acct_id, label=label, email=email)
                    store[acct_key] = ab
                else:
                    if label:
                        ab["label"] = label[:80]
                    if email:
                        ab["email"] = email[:160]
                ab["requests"] += 1
                if not ok:
                    ab["errors"] += 1
                ab["input_tokens"] += prompt_tok
                ab["cached_tokens"] += cached_tok
                ab["cached_write_tokens"] = _safe_int(ab.get("cached_write_tokens")) + cache_write_tok
                ab["output_tokens"] += out_tok
                ab["thought_tokens"] += thought_tok
                ab["total_tokens"] = ab["input_tokens"] + ab["output_tokens"]
                ab["cost_usd"] = round(ab["cost_usd"] + cost_usd, 8)
                ab["quota_units"] = round(ab["quota_units"] + quota_units, 6)
                ab["last_used"] = ts

                acct_mk = _bounded_model_key(ab["models"], model_id, _MAX_ACCOUNT_MODELS)
                amb = ab["models"].setdefault(acct_mk, _empty_model_bucket())
                amb["total"] += 1
                if not ok:
                    amb["errors"] += 1
                amb["input_tokens"] += prompt_tok
                amb["cached_tokens"] += cached_tok
                amb["cached_write_tokens"] = _safe_int(amb.get("cached_write_tokens")) + cache_write_tok
                amb["output_tokens"] += out_tok
                amb["thought_tokens"] += thought_tok
                if is_long_ctx:
                    amb["long_input_tokens"] = _safe_int(amb.get("long_input_tokens")) + prompt_tok
                    amb["long_cached_tokens"] = _safe_int(amb.get("long_cached_tokens")) + cached_tok
                    amb["long_cached_write_tokens"] = _safe_int(amb.get("long_cached_write_tokens")) + cache_write_tok
                    amb["long_output_tokens"] = _safe_int(amb.get("long_output_tokens")) + out_tok
                    amb["long_thought_tokens"] = _safe_int(amb.get("long_thought_tokens")) + thought_tok
                amb["cost_usd"] = round(amb["cost_usd"] + cost_usd, 8)
                amb["quota_units"] = round(amb["quota_units"] + quota_units, 6)

            self._state_seq += 1
            self._dirty = True
            elapsed = time.monotonic() - self._last_save
            should_save = elapsed >= self._save_interval
            wait_s = 0.0 if should_save else max(0.05, self._save_interval - elapsed)

        if self._save_interval > 0:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                if self._bg_save_task is None or self._bg_save_task.done():
                    self._bg_save_task = loop.create_task(self._async_save_once(wait_s), name="acp-stats-save")
                return
        if should_save:
            self._persist_latest_sync(force=False)

    def snapshot(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Return today's KPI summary, exact 24-hour DST-safe trend buckets, and sorted model rankings."""
        ref_local = _as_local_aware(now)
        ref_utc = ref_local.astimezone(timezone.utc)
        with self._lock:
            self._rollover_if_needed_locked(ref_local)
            self._prune_hourly_locked(ref_local)

            hourly_24h: List[Dict[str, Any]] = []
            for offset in range(23, -1, -1):
                dt_utc = ref_utc - timedelta(hours=offset)
                dt_local = dt_utc.astimezone() if now is None else dt_utc.astimezone(ref_local.tzinfo)
                hk = dt_utc.strftime("%Y-%m-%d %H")
                bucket = self._hourly.get(hk, {"total": 0, "errors": 0, "tokens": 0})
                hourly_24h.append(
                    {
                        "hour_key": dt_local.strftime("%Y-%m-%d %H:00"),
                        "label": dt_local.strftime("%H:00"),
                        "short_label": dt_local.strftime("%H"),
                        "total": bucket["total"],
                        "errors": bucket["errors"],
                        "tokens": bucket["tokens"],
                    }
                )

            models_list: List[Dict[str, Any]] = []
            total_calls = self._total
            for mid, m in sorted(self._models.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
                m_tot = m["total"]
                m_err = m["errors"]
                m_ok = max(0, m_tot - m_err)
                models_list.append(
                    {
                        "model": mid,
                        "total": m_tot,
                        "success": m_ok,
                        "errors": m_err,
                        "success_rate": round((m_ok / m_tot) * 100.0, 1) if m_tot > 0 else 0.0,
                        "share_percent": round((m_tot / total_calls) * 100.0, 1) if total_calls > 0 else 0.0,
                        "input_tokens": m["input_tokens"],
                        "cached_tokens": m["cached_tokens"],
                        "output_tokens": m["output_tokens"],
                        "thought_tokens": m["thought_tokens"],
                        "total_tokens": m["input_tokens"] + m["output_tokens"],
                        "cost_usd": round(m["cost_usd"], 6),
                        "quota_units": round(m["quota_units"], 4),
                    }
                )

            success_calls = max(0, self._total - self._errors)
            return {
                "date": self._date,
                "date_display": f"{ref_local.month}月{ref_local.day}日",
                "total": self._total,
                "success": success_calls,
                "errors": self._errors,
                "success_rate": round((success_calls / self._total) * 100.0, 1) if self._total > 0 else 100.0,
                "input_tokens": self._input_tokens,
                "cached_tokens": self._cached_tokens,
                "output_tokens": self._output_tokens,
                "thought_tokens": self._thought_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
                "cost_usd": round(self._cost_usd, 6),
                "quota_units": round(self._quota_units, 4),
                "unit_scale": _UNIT_SCALE,
                "hourly_24h": hourly_24h,
                "models": models_list,
            }

    def account_consumption(
        self,
        *,
        scope: str = "today",
        protocol: str = "all",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Return AGW-style per-account token & quota-unit consumption breakdown."""
        eff_scope = "total" if (scope or "").strip().lower() == "total" else "today"
        eff_proto = (protocol or "all").strip().lower()
        if eff_proto not in ("all", "openai", "anthropic", "gemini"):
            eff_proto = "all"

        ref = _as_local_aware(now)
        with self._lock:
            self._rollover_if_needed_locked(ref)
            source = self._accounts_total if eff_scope == "total" else self._accounts_today
            rows: List[Dict[str, Any]] = []
            for entry in source.values():
                if eff_proto != "all" and entry["protocol"] != eff_proto:
                    continue
                top_models = sorted(
                    entry["models"].items(),
                    key=lambda kv: (-kv[1]["cost_usd"], -kv[1]["total"], kv[0]),
                )[:5]
                rows.append(
                    {
                        "protocol": entry["protocol"],
                        "account_id": entry["account_id"],
                        "label": entry["label"],
                        "email": entry["email"],
                        "requests": entry["requests"],
                        "errors": entry["errors"],
                        "input_tokens": entry["input_tokens"],
                        "cached_tokens": entry["cached_tokens"],
                        "output_tokens": entry["output_tokens"],
                        "thought_tokens": entry["thought_tokens"],
                        "total_tokens": entry["total_tokens"],
                        "cost_usd": round(entry["cost_usd"], 6),
                        "quota_units": round(entry["quota_units"], 4),
                        "last_used": entry["last_used"],
                        "top_models": [
                            {
                                "model": mk,
                                "total": mv["total"],
                                "cost_usd": round(mv["cost_usd"], 6),
                                "quota_units": round(mv["quota_units"], 4),
                            }
                            for mk, mv in top_models
                        ],
                    }
                )

        rows.sort(key=lambda r: (-r["cost_usd"], -r["total_tokens"], -r["requests"], r["account_id"]))
        return {
            "scope": eff_scope,
            "protocol": eff_proto,
            "unit_scale": _UNIT_SCALE,
            "summary": {
                "active_accounts": len(rows),
                "total_requests": sum(r["requests"] for r in rows),
                "total_errors": sum(r["errors"] for r in rows),
                "total_quota_units": round(sum(r["quota_units"] for r in rows), 4),
                "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
                "total_tokens": sum(r["total_tokens"] for r in rows),
                "input_tokens": sum(r["input_tokens"] for r in rows),
                "cached_tokens": sum(r["cached_tokens"] for r in rows),
                "output_tokens": sum(r["output_tokens"] for r in rows),
                "thought_tokens": sum(r["thought_tokens"] for r in rows),
            },
            "accounts": rows,
        }

    def reset_account_consumption(
        self,
        *,
        scope: str = "today",
        protocol: str = "all",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Clear account consumption records matching the selected view."""
        eff_scope = "total" if (scope or "").strip().lower() == "total" else "today"
        eff_proto = (protocol or "all").strip().lower()
        if eff_proto not in ("all", "openai", "anthropic", "gemini"):
            eff_proto = "all"

        ref = _as_local_aware(now)
        with self._lock:
            self._rollover_if_needed_locked(ref)
            self._prune_hourly_locked(ref)
            target = self._accounts_total if eff_scope == "total" else self._accounts_today
            if eff_proto == "all":
                removed = len(target)
                target.clear()
            else:
                to_del = [k for k, v in target.items() if v["protocol"] == eff_proto]
                removed = len(to_del)
                for k in to_del:
                    del target[k]
            self._state_seq += 1
            self._dirty = True

        self._persist_latest_sync(force=True)
        return {"cleared": True, "scope": eff_scope, "protocol": eff_proto, "removed": removed}

    @staticmethod
    def _recompute_model_bucket_locked(model_id: str, bucket: Dict[str, Any]) -> bool:
        """Recompute one aggregated model bucket's cost_usd / quota_units using current official API rates."""
        if model_id == _OVERFLOW_MODEL_KEY:
            return False
        in_tot = _safe_int(bucket.get("input_tokens"))
        cr_tot = min(_safe_int(bucket.get("cached_tokens")), in_tot)
        cw_tot = min(_safe_int(bucket.get("cached_write_tokens")), max(0, in_tot - cr_tot))
        out_tot = _safe_int(bucket.get("output_tokens"))
        th_tot = min(_safe_int(bucket.get("thought_tokens")), out_tot)
        if in_tot == 0 and out_tot == 0:
            bucket["cost_usd"] = 0.0
            bucket["quota_units"] = 0.0
            return True

        _, rate = resolve_model_rate(model_id)
        if bucket.get("tier_tracked") or rate.long_context_threshold <= 0:
            # Exact tier-split pricing (or non-tiered model where standard and long rates are identical).
            # Preserves Claude 1.25x cache_write, peak_prompt_tokens decisions, and Global == Per-Account conservation.
            if bucket.get("tier_tracked") and rate.long_context_threshold > 0:
                l_in = min(_safe_int(bucket.get("long_input_tokens")), in_tot)
                l_cr = min(_safe_int(bucket.get("long_cached_tokens")), l_in, cr_tot)
                l_cw = min(_safe_int(bucket.get("long_cached_write_tokens")), max(0, l_in - l_cr), cw_tot)
                l_out = min(_safe_int(bucket.get("long_output_tokens")), out_tot)
                l_th = min(_safe_int(bucket.get("long_thought_tokens")), l_out, th_tot)
            else:
                l_in = l_cr = l_cw = l_out = l_th = 0

            s_in = max(0, in_tot - l_in)
            s_cr = min(max(0, cr_tot - l_cr), s_in)
            s_cw = min(max(0, cw_tot - l_cw), max(0, s_in - s_cr))
            s_uncached = max(0, s_in - s_cr - s_cw)
            s_out = max(0, out_tot - l_out)
            s_th = min(max(0, th_tot - l_th), s_out)

            total_cost = 0.0
            if s_in > 0 or s_out > 0:
                u_std = UsageStats(
                    input_tokens=s_uncached,
                    cached_read_tokens=s_cr,
                    cached_write_tokens=s_cw,
                    output_tokens=s_out,
                    thought_tokens=s_th,
                    peak_prompt_tokens=1,
                )
                _, _, _, _, c_std, _ = compute_usage_cost(model_id, u_std)
                total_cost += c_std

            if l_in > 0 or l_out > 0:
                l_uncached = max(0, l_in - l_cr - l_cw)
                u_long = UsageStats(
                    input_tokens=l_uncached,
                    cached_read_tokens=l_cr,
                    cached_write_tokens=l_cw,
                    output_tokens=l_out,
                    thought_tokens=l_th,
                    peak_prompt_tokens=rate.long_context_threshold + 1,
                )
                _, _, _, _, c_long, _ = compute_usage_cost(model_id, u_long)
                total_cost += c_long

            bucket["cost_usd"] = round(total_cost, 8)
            bucket["quota_units"] = round(total_cost * _UNIT_SCALE, 6)
            return True

        # Legacy pre-tier stats.json bucket on a tiered model: fall back to average prompt across all recorded calls
        # (including partial-usage errors) so errored calls cannot falsely inflate avg_prompt into long-context tiers.
        uncached_in = max(0, in_tot - cr_tot - cw_tot)
        denom = max(1, _safe_int(bucket.get("total")))
        avg_prompt = max(1, in_tot // denom)
        u = UsageStats(
            input_tokens=uncached_in,
            cached_read_tokens=cr_tot,
            cached_write_tokens=cw_tot,
            output_tokens=out_tot,
            thought_tokens=th_tot,
            peak_prompt_tokens=avg_prompt,
        )
        _, _, _, _, cost_usd, quota_units = compute_usage_cost(model_id, u)
        bucket["cost_usd"] = round(cost_usd, 8)
        bucket["quota_units"] = round(quota_units, 6)
        return True

    def recalculate_costs(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Recompute stored USD costs across today's global stats, models, and account views using current API rates."""
        ref = _as_local_aware(now)
        updated_models = 0
        updated_account_keys: set[str] = set()
        with self._lock:
            self._rollover_if_needed_locked(ref)
            self._prune_hourly_locked(ref)
            old_today_usd = round(self._cost_usd, 6)
            old_total_usd = round(sum(_safe_float(ab.get("cost_usd")) for ab in self._accounts_total.values()), 6)
            for mk, mv in self._models.items():
                if self._recompute_model_bucket_locked(mk, mv):
                    updated_models += 1
            if updated_models > 0:
                self._cost_usd = round(sum(_safe_float(m.get("cost_usd")) for m in self._models.values()), 8)
                self._quota_units = round(sum(_safe_float(m.get("quota_units")) for m in self._models.values()), 6)
            new_today_usd = round(self._cost_usd, 6)

            for store in (self._accounts_today, self._accounts_total):
                for ak, ab in store.items():
                    models_map = ab.get("models")
                    if not isinstance(models_map, dict) or not models_map:
                        continue
                    any_recomputed = False
                    for mk, amb in models_map.items():
                        if self._recompute_model_bucket_locked(mk, amb):
                            any_recomputed = True
                    if any_recomputed:
                        ab["cost_usd"] = round(sum(_safe_float(m.get("cost_usd")) for m in models_map.values()), 8)
                        ab["quota_units"] = round(sum(_safe_float(m.get("quota_units")) for m in models_map.values()), 6)
                        updated_account_keys.add(ak)

            new_total_usd = round(sum(_safe_float(ab.get("cost_usd")) for ab in self._accounts_total.values()), 6)
            self._state_seq += 1
            self._dirty = True

        self._persist_latest_sync(force=True)
        return {
            "recalculated": True,
            "old_today_cost_usd": old_today_usd,
            "new_today_cost_usd": new_today_usd,
            "old_total_cost_usd": old_total_usd,
            "new_total_cost_usd": new_total_usd,
            "updated_models": updated_models,
            "updated_accounts": len(updated_account_keys),
        }
