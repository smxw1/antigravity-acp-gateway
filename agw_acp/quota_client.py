"""Antigravity official Cloud Code quota query client (AGW retrieveUserQuotaSummary + fetchAvailableModels)."""

from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import platform
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

import httpx

from .log_buffer import redact_sensitive_text

log = logging.getLogger("agw_acp.quota")

DEFAULT_QUOTA_API_URL = "https://daily-cloudcode-pa.googleapis.com"
LOAD_CODE_ASSIST_PATH = "/v1internal:loadCodeAssist"
QUOTA_SUMMARY_PATH = "/v1internal:retrieveUserQuotaSummary"
FETCH_AVAILABLE_MODELS_PATH = "/v1internal:fetchAvailableModels"

_MAX_TOKEN_FILE_BYTES = 65536
_TOKEN_EXPIRY_SKEW_SECONDS = 120.0
_WINDOW_ORDER = {"5h": 0, "weekly": 1, "daily": 2, "monthly": 3}
_RFC3339_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[Tt](\d{2}:\d{2}:\d{2})(?:\.(\d+))?([Zz]|[+-]\d{2}:\d{2})$"
)
_JITTER_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
_BEIJING_TZ = timezone(timedelta(hours=8))


_DEFAULT_HUB_VERSION = "2.34.0"
_DEFAULT_HUB_CL = "1026637980"


def default_quota_user_agent(version: str = "", cl: str = "") -> str:
    """Return the official Antigravity Hub User-Agent required for full Gemini + Claude/GPT dual-window quota."""
    sys_name = platform.system().lower()
    os_slug = "windows" if sys_name.startswith("win") else ("darwin" if sys_name == "darwin" else "linux")
    mach = platform.machine().lower()
    arch_slug = "arm64" if mach in ("arm64", "aarch64") else "amd64"
    hub_ver = (version or os.getenv("ACP_QUOTA_HUB_VERSION") or _DEFAULT_HUB_VERSION).strip() or _DEFAULT_HUB_VERSION
    hub_cl = (cl or os.getenv("ACP_QUOTA_HUB_CL") or _DEFAULT_HUB_CL).strip() or _DEFAULT_HUB_CL
    return f"antigravity/hub/{hub_ver} (aidev_client; os_type={os_slug}; arch={arch_slug}; cl={hub_cl})"


def sanitize_header_value(raw: str, fallback: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or not cleaned.isascii() or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return fallback
    return cleaned[:200]


def validate_quota_api_url(raw: str) -> str:
    raw_str = raw or ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_str):
        raise ValueError("Invalid quota_api_url: control characters are not allowed")
    cleaned = raw_str.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_QUOTA_API_URL
    if any(ch.isspace() for ch in cleaned) or len(cleaned) > 512:
        raise ValueError("Invalid quota_api_url: must not contain whitespace or exceed 512 characters")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid quota_api_url: must be a valid http:// or https:// URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Invalid quota_api_url: embedded credentials are not allowed")
    if parsed.query or parsed.fragment:
        raise ValueError("Invalid quota_api_url: query or fragment is not allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid quota_api_url port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Invalid quota_api_url port: must be between 1 and 65535")
    return cleaned


def parse_rfc3339_utc(raw: Any) -> Optional[datetime]:
    """Parse RFC3339 / RFC3339Nano timestamps into timezone-aware UTC datetimes."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    m = _RFC3339_RE.match(s)
    if not m:
        return None
    date_part, time_part, frac_part, tz_part = m.groups()
    tz_norm = "+00:00" if tz_part in ("Z", "z") else tz_part
    if frac_part:
        micro = (frac_part[:6]).ljust(6, "0")
        iso = f"{date_part}T{time_part}.{micro}{tz_norm}"
    else:
        iso = f"{date_part}T{time_part}{tz_norm}"
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def format_reset_time_beijing(raw_iso: str) -> str:
    dt = parse_rfc3339_utc(raw_iso)
    if dt is None:
        return ""
    try:
        return dt.astimezone(_BEIJING_TZ).strftime("%m-%d %H:%M")
    except (ValueError, OverflowError):
        return ""


def _safe_fraction(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return 0.0
        return max(0.0, min(1.0, f))
    if isinstance(val, str):
        try:
            f = float(val.strip())
            if not math.isfinite(f):
                return 0.0
            return max(0.0, min(1.0, f))
        except (ValueError, OverflowError):
            return 0.0
    return 0.0


def compute_batch_jitter_seconds(
    slot_index: int,
    total: int,
    *,
    max_concurrent: int = 5,
    rng: Optional[random.Random] = None,
) -> float:
    """AGW-aligned staggered jitter for multi-account batch quota refreshes."""
    if total <= 1 or slot_index <= 0:
        return 0.0
    if (os.getenv("ACP_QUOTA_BATCH_JITTER") or "1").strip().lower() in _JITTER_DISABLED_VALUES:
        return 0.0
    r = rng if rng is not None else random
    conc = max(1, int(max_concurrent))
    if slot_index < conc:
        ms = slot_index * 250 + r.randint(0, 250)
    else:
        ms = r.randint(250, 750)
    return ms / 1000.0


@dataclass(frozen=True)
class OAuthTokenInfo:
    """In-memory view of an account's file-stored Antigravity OAuth token (never serialized to logs/API)."""

    access_token: str
    has_refresh_token: bool = False
    expiry_raw: str = ""
    expiry_utc: Optional[datetime] = None
    email: str = ""
    auth_method: str = ""

    def __repr__(self) -> str:
        return (
            f"OAuthTokenInfo(access_token=<redacted len={len(self.access_token)}>, "
            f"has_refresh_token={self.has_refresh_token}, "
            f"expiry_raw={self.expiry_raw!r}, auth_method={self.auth_method!r})"
        )

    def is_expired(self, *, skew_seconds: float = _TOKEN_EXPIRY_SKEW_SECONDS, now: Optional[datetime] = None) -> bool:
        if not self.access_token:
            return True
        if self.expiry_utc is None:
            return False
        ref = now if now is not None else datetime.now(timezone.utc)
        return self.expiry_utc <= (ref + timedelta(seconds=skew_seconds))


def read_oauth_token_file(gemini_dir: pathlib.Path) -> Optional[OAuthTokenInfo]:
    """Read isolated `antigravity-oauth-token` safely (bounded size, rejects symlinks)."""
    tok_dir = gemini_dir / "antigravity-cli"
    tok_path = tok_dir / "antigravity-oauth-token"
    try:
        if tok_dir.is_symlink() or tok_path.is_symlink() or not tok_path.is_file():
            return None
        with open(tok_path, "rb") as fh:
            raw = fh.read(_MAX_TOKEN_FILE_BYTES + 1)
        if len(raw) > _MAX_TOKEN_FILE_BYTES:
            return None
        obj = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    tok_block = obj.get("token")
    if not isinstance(tok_block, dict):
        return None

    raw_access = tok_block.get("access_token")
    access_token = ""
    if isinstance(raw_access, str):
        cand = raw_access.strip()
        if (
            cand
            and cand.isascii()
            and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cand)
        ):
            access_token = cand

    raw_refresh = tok_block.get("refresh_token")
    has_refresh = isinstance(raw_refresh, str) and bool(raw_refresh.strip())

    # Require either a valid access_token or a refresh_token that agy acp can exchange.
    if not access_token and not has_refresh:
        return None

    expiry_raw = str(tok_block.get("expiry") or "").strip()
    email_raw = obj.get("id_token_email")
    email = ""
    if isinstance(email_raw, str):
        cand_email = email_raw.strip()
        if (
            "@" in cand_email
            and len(cand_email) <= 160
            and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cand_email)
        ):
            email = cand_email
    auth_method = str(obj.get("auth_method") or "").strip()[:32]
    return OAuthTokenInfo(
        access_token=access_token,
        has_refresh_token=has_refresh,
        expiry_raw=expiry_raw,
        expiry_utc=parse_rfc3339_utc(expiry_raw),
        email=email,
        auth_method=auth_method,
    )


def extract_tier_and_project(lca_data: Mapping[str, Any]) -> Tuple[str, str, str]:
    """Extract (project_id, tier_name, tier_id) from `/v1internal:loadCodeAssist` response."""
    if not isinstance(lca_data, Mapping):
        return "", "", ""
    raw_proj = lca_data.get("cloudaicompanionProject")
    project_id = ""
    if isinstance(raw_proj, str):
        project_id = raw_proj.strip()[:128]
    elif isinstance(raw_proj, Mapping):
        pid = raw_proj.get("id")
        if isinstance(pid, str):
            project_id = pid.strip()[:128]

    # Prefer paidTier (e.g. Google AI Ultra / g1-ultra-lite-tier) over fallback currentTier (free-tier)
    tier_obj = lca_data.get("paidTier")
    if not isinstance(tier_obj, Mapping) or not (tier_obj.get("name") or tier_obj.get("id")):
        tier_obj = lca_data.get("currentTier")
    tier_name = ""
    tier_id = ""
    if isinstance(tier_obj, Mapping):
        if isinstance(tier_obj.get("name"), str):
            tier_name = tier_obj["name"].strip()[:80]
        if isinstance(tier_obj.get("id"), str):
            tier_id = tier_obj["id"].strip()[:80]
    return project_id, tier_name, tier_id


def parse_quota_summary(data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Parse `/v1internal:retrieveUserQuotaSummary` response into AGW-compatible dual-window groups."""
    if not isinstance(data, Mapping):
        return []
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list):
        return []

    parsed_groups: List[Dict[str, Any]] = []
    for g in raw_groups[:32]:
        if not isinstance(g, Mapping):
            continue
        raw_buckets = g.get("buckets")
        if not isinstance(raw_buckets, list):
            raw_buckets = []
        buckets: List[Dict[str, Any]] = []
        for b in raw_buckets[:16]:
            if not isinstance(b, Mapping):
                continue
            window = str(b.get("window") or "").strip().lower()[:32]
            frac = _safe_fraction(b.get("remainingFraction"))
            reset_time = str(b.get("resetTime") or "").strip()[:64]
            buckets.append(
                {
                    "bucketId": str(b.get("bucketId") or "")[:80],
                    "displayName": str(b.get("displayName") or "")[:120],
                    "window": window,
                    "remainingFraction": round(frac, 6),
                    "remainingPercent": round(frac * 100.0, 1),
                    "resetTime": reset_time,
                    "resetTimeBeijing": format_reset_time_beijing(reset_time),
                    "description": str(b.get("description") or "")[:300],
                }
            )
        buckets.sort(key=lambda item: _WINDOW_ORDER.get(item["window"], 99))
        parsed_groups.append(
            {
                "displayName": str(g.get("displayName") or "Unknown Group")[:120],
                "description": str(g.get("description") or "")[:300],
                "buckets": buckets,
            }
        )
    return parsed_groups


def _classify_model_family(model_id: str, display_name: str) -> Tuple[str, str]:
    low = f"{model_id} {display_name}".lower()
    if "claude" in low:
        return "claude", "Claude"
    if "gpt" in low:
        return "gpt", "GPT"
    if "gemini" in low or "orchestrator" in low:
        if "pro" in low or "carbon" in low or "neon" in low or "orchestrator" in low:
            return "gemini-pro", "Gemini Pro"
        if "flash" in low or "hydrogen" in low or "lite" in low:
            return "gemini-flash", "Gemini Flash"
        return "gemini", "Gemini"
    return "other", "Other"


def parse_available_models_quota(data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Aggregate per-model `quotaInfo` from `/v1internal:fetchAvailableModels` into clean family cards.

    Proto3 JSON omits scalar `0.0` when a bucket is exhausted (`{"resetTime": "..."}` with no
    `remainingFraction` key), so any entry containing either `remainingFraction` or `resetTime` is retained.
    """
    if not isinstance(data, Mapping):
        return []
    models_map = data.get("models")
    if not isinstance(models_map, Mapping):
        return []

    grouped: Dict[str, Dict[str, Any]] = {}
    for mid, info in list(models_map.items())[:128]:
        if not isinstance(mid, str) or not isinstance(info, Mapping):
            continue
        if mid.startswith("tab_"):
            continue
        qi = info.get("quotaInfo")
        if not isinstance(qi, Mapping):
            continue
        reset_time = str(qi.get("resetTime") or "").strip()[:64]
        if "remainingFraction" not in qi and not reset_time:
            continue
        frac = _safe_fraction(qi.get("remainingFraction"))
        reset_dt = parse_rfc3339_utc(reset_time)
        display_name = str(info.get("displayName") or "").strip()[:80]
        fam_key, fam_label = _classify_model_family(mid, display_name)

        entry = grouped.get(fam_key)
        if entry is None:
            entry = {
                "groupKey": fam_key,
                "displayName": fam_label,
                "remainingFraction": frac,
                "resetTime": reset_time,
                "_reset_dt": reset_dt,
                "models": [],
            }
            grouped[fam_key] = entry
        else:
            if frac < entry["remainingFraction"]:
                entry["remainingFraction"] = frac
                entry["resetTime"] = reset_time
                entry["_reset_dt"] = reset_dt
            elif frac == entry["remainingFraction"] and reset_dt is not None and (
                entry["_reset_dt"] is None or reset_dt < entry["_reset_dt"]
            ):
                entry["resetTime"] = reset_time
                entry["_reset_dt"] = reset_dt
            elif entry["_reset_dt"] is None and reset_dt is not None:
                entry["resetTime"] = reset_time
                entry["_reset_dt"] = reset_dt
        label = display_name or mid
        if label not in entry["models"] and len(entry["models"]) < 12:
            entry["models"].append(label)

    order = {"claude": 0, "gemini-pro": 1, "gemini-flash": 2, "gemini": 3, "gpt": 4, "other": 5}
    out: List[Dict[str, Any]] = []
    for fam_key in sorted(grouped.keys(), key=lambda k: order.get(k, 99)):
        e = grouped[fam_key]
        frac = round(_safe_fraction(e["remainingFraction"]), 6)
        rt = str(e["resetTime"] or "")
        out.append(
            {
                "groupKey": e["groupKey"],
                "displayName": e["displayName"],
                "remainingFraction": frac,
                "remainingPercent": round(frac * 100.0, 1),
                "resetTime": rt,
                "resetTimeBeijing": format_reset_time_beijing(rt),
                "models": sorted(e["models"]),
            }
        )
    return out


def sanitize_quota_snapshot(raw: Any) -> Optional[Dict[str, Any]]:
    """Validate a persisted quota_snapshot dict loaded from accounts.json."""
    if not isinstance(raw, Mapping):
        return None
    fetched_at = raw.get("fetched_at")
    if not isinstance(fetched_at, (int, float)) or isinstance(fetched_at, bool) or not math.isfinite(float(fetched_at)):
        fetched_at = 0.0
    groups = parse_quota_summary({"groups": raw.get("groups")}) if isinstance(raw.get("groups"), list) else []
    raw_mg = raw.get("model_groups")
    model_groups: List[Dict[str, Any]] = []
    if isinstance(raw_mg, list):
        for item in raw_mg[:16]:
            if not isinstance(item, Mapping):
                continue
            frac = _safe_fraction(item.get("remainingFraction"))
            rt = str(item.get("resetTime") or "").strip()[:64]
            models_list = [str(m)[:80] for m in item.get("models", [])[:12] if isinstance(m, str)] if isinstance(item.get("models"), list) else []
            model_groups.append(
                {
                    "groupKey": str(item.get("groupKey") or "")[:32],
                    "displayName": str(item.get("displayName") or "")[:80],
                    "remainingFraction": round(frac, 6),
                    "remainingPercent": round(frac * 100.0, 1),
                    "resetTime": rt,
                    "resetTimeBeijing": format_reset_time_beijing(rt),
                    "models": models_list,
                }
            )
    return {
        "success": bool(raw.get("success", bool(groups or model_groups))),
        "fetched_at": max(0.0, float(fetched_at)),
        "source": str(raw.get("source") or "")[:80],
        "groups": groups,
        "model_groups": model_groups,
        "error": redact_sensitive_text(str(raw.get("error") or ""))[:300],
    }


def _short_http_error(resp: httpx.Response) -> str:
    body = redact_sensitive_text(resp.text.strip())[:240]
    return f"HTTP {resp.status_code}" + (f": {body}" if body else "")


def _exc_summary(exc: Exception) -> str:
    text = redact_sensitive_text(str(exc).strip())
    return text if text else type(exc).__name__


async def fetch_account_quota(
    *,
    gemini_dir: pathlib.Path,
    quota_api_url: str = DEFAULT_QUOTA_API_URL,
    user_agent: str = "",
    proxy_url: str = "",
    timeout: float = 20.0,
    cached_project_id: str = "",
    refresh_token_cb: Optional[Callable[[], Awaitable[None]]] = None,
) -> Dict[str, Any]:
    """Query live Antigravity quota (loadCodeAssist + retrieveUserQuotaSummary + fetchAvailableModels).

    - Uses the account's own isolated `antigravity-oauth-token` and outbound proxy.
    - When an existing token on disk is expired (or Google returns 401 on any of the three endpoints),
      invokes `refresh_token_cb` once so official `agy acp` refreshes the token on disk without
      hardcoding any OAuth client_secret here. Never triggers refresh when the token file is absent.
    """
    base_url = validate_quota_api_url(quota_api_url)
    ua = sanitize_header_value(user_agent, default_quota_user_agent())
    fetched_at = time.time()
    eff_timeout = float(timeout)
    if not math.isfinite(eff_timeout):
        eff_timeout = 20.0
    eff_timeout = max(2.0, min(120.0, eff_timeout))

    tok = read_oauth_token_file(gemini_dir)
    if tok is None:
        return {
            "success": False,
            "fetched_at": fetched_at,
            "source": "",
            "project_id": cached_project_id,
            "tier_name": "",
            "tier_id": "",
            "email": "",
            "groups": [],
            "model_groups": [],
            "error": "未找到账号 OAuth 凭证文件（antigravity-oauth-token），请先通过面板或 CLI 登录账号。",
        }

    refreshed_once = False
    if tok.is_expired() and refresh_token_cb is not None:
        refreshed_once = True
        try:
            await refresh_token_cb()
        except Exception as exc:
            log.warning("Auto-refresh via agy acp failed before quota query: %s", _exc_summary(exc))
        reloaded = read_oauth_token_file(gemini_dir)
        if reloaded is not None:
            tok = reloaded

    if not tok.access_token:
        return {
            "success": False,
            "fetched_at": fetched_at,
            "source": "",
            "project_id": cached_project_id,
            "tier_name": "",
            "tier_id": "",
            "email": tok.email,
            "groups": [],
            "model_groups": [],
            "error": "账号 OAuth access_token 缺失且自动刷新未生成新令牌，请点击「连通测试」或重新登录。",
        }

    eff_proxy = (proxy_url or "").strip() or None
    try:
        client_ctx = httpx.AsyncClient(
            proxy=eff_proxy,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(eff_timeout),
        )
    except Exception as exc:
        err_msg = _exc_summary(exc)
        if "socksio" in err_msg.lower():
            err_msg = "当前账号配置了 SOCKS 代理，请安装 socksio（pip install httpx[socks]）或改用 HTTP/HTTPS 代理。"
        return {
            "success": False,
            "fetched_at": fetched_at,
            "source": "",
            "project_id": cached_project_id,
            "tier_name": "",
            "tier_id": "",
            "email": tok.email,
            "groups": [],
            "model_groups": [],
            "error": err_msg[:300],
        }

    async with client_ctx as client:
        async def _post_with_auth_retry(path: str, payload: Dict[str, Any]) -> httpx.Response:
            nonlocal tok, refreshed_once
            resp = await client.post(
                f"{base_url}{path}",
                json=payload,
                headers={
                    "Authorization": f"Bearer {tok.access_token}",
                    "Content-Type": "application/json",
                    "Accept": "*/*",
                    "User-Agent": ua,
                },
            )
            if resp.status_code == 401 and not refreshed_once and refresh_token_cb is not None:
                refreshed_once = True
                prev_access = tok.access_token
                try:
                    await refresh_token_cb()
                except Exception as exc:
                    log.warning("Auto-refresh via agy acp failed after 401 on %s: %s", path, _exc_summary(exc))
                    return resp
                reloaded = read_oauth_token_file(gemini_dir)
                if reloaded is not None and reloaded.access_token and reloaded.access_token != prev_access:
                    tok = reloaded
                    resp = await client.post(
                        f"{base_url}{path}",
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {tok.access_token}",
                            "Content-Type": "application/json",
                            "User-Agent": ua,
                        },
                    )
            return resp

        lca_payload = {
            "metadata": {
                "ideType": "ANTIGRAVITY",
                "platform": "PLATFORM_UNSPECIFIED",
                "pluginType": "GEMINI",
            }
        }
        try:
            lca_resp = await _post_with_auth_retry(LOAD_CODE_ASSIST_PATH, lca_payload)
        except Exception as exc:
            return {
                "success": False,
                "fetched_at": fetched_at,
                "source": "",
                "project_id": cached_project_id,
                "tier_name": "",
                "tier_id": "",
                "email": tok.email,
                "groups": [],
                "model_groups": [],
                "error": f"连接反重力接口失败: {_exc_summary(exc)[:240]}",
            }

        project_id = cached_project_id
        tier_name = ""
        tier_id = ""
        errors: List[str] = []

        if lca_resp.status_code == 200:
            try:
                lca_json = lca_resp.json()
            except ValueError:
                lca_json = None
            if isinstance(lca_json, Mapping):
                pid, t_name, t_id = extract_tier_and_project(lca_json)
                if pid:
                    project_id = pid
                tier_name = t_name
                tier_id = t_id
            else:
                errors.append("loadCodeAssist: non-object JSON response")
        else:
            errors.append(f"loadCodeAssist {_short_http_error(lca_resp)}")
            if lca_resp.status_code == 401:
                return {
                    "success": False,
                    "fetched_at": fetched_at,
                    "source": "",
                    "project_id": project_id,
                    "tier_name": tier_name,
                    "tier_id": tier_id,
                    "email": tok.email,
                    "groups": [],
                    "model_groups": [],
                    "error": "账号 OAuth 凭证已失效（401），请先点击「连通测试」刷新或重新登录。",
                }

        req_body: Dict[str, Any] = {"project": project_id} if project_id else {}

        groups: List[Dict[str, Any]] = []
        model_groups: List[Dict[str, Any]] = []
        sources: List[str] = []

        # 1) AGW primary endpoint: /v1internal:retrieveUserQuotaSummary (5h + weekly dual window)
        try:
            qs_resp = await _post_with_auth_retry(QUOTA_SUMMARY_PATH, req_body)
            if qs_resp.status_code == 200:
                qs_json = qs_resp.json()
                if isinstance(qs_json, Mapping):
                    groups = parse_quota_summary(qs_json)
                    sources.append("retrieveUserQuotaSummary")
                else:
                    errors.append("retrieveUserQuotaSummary: non-object JSON response")
            else:
                errors.append(f"retrieveUserQuotaSummary {_short_http_error(qs_resp)}")
        except Exception as exc:
            errors.append(f"retrieveUserQuotaSummary: {_exc_summary(exc)[:160]}")

        # 2) Complementary endpoint: /v1internal:fetchAvailableModels (per-family Gemini/Claude quotaInfo)
        try:
            fm_resp = await _post_with_auth_retry(FETCH_AVAILABLE_MODELS_PATH, req_body)
            if fm_resp.status_code == 200:
                fm_json = fm_resp.json()
                if isinstance(fm_json, Mapping):
                    model_groups = parse_available_models_quota(fm_json)
                    sources.append("fetchAvailableModels")
                else:
                    errors.append("fetchAvailableModels: non-object JSON response")
            else:
                errors.append(f"fetchAvailableModels {_short_http_error(fm_resp)}")
        except Exception as exc:
            errors.append(f"fetchAvailableModels: {_exc_summary(exc)[:160]}")

    success = bool(sources)
    return {
        "success": success,
        "fetched_at": fetched_at,
        "source": "+".join(sources),
        "project_id": project_id,
        "tier_name": tier_name,
        "tier_id": tier_id,
        "email": tok.email,
        "groups": groups,
        "model_groups": model_groups,
        "error": "; ".join(errors)[:300] if errors and not success else "",
    }
