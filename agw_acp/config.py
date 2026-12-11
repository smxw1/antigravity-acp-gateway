"""Typed runtime configuration for agw-acp-gateway."""

from __future__ import annotations

import math
import os
import pathlib
import shlex
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, *, minimum: int = 1, maximum: Optional[int] = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    val = max(minimum, val)
    if maximum is not None:
        val = min(maximum, val)
    return val


def _env_float(name: str, default: float, *, minimum: float = 0.01, maximum: Optional[float] = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    val = max(minimum, val)
    if maximum is not None:
        val = min(maximum, val)
    return val


def _env_csv_tuple(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("none", "off", "false", "0", "no", "disabled"):
        return ()
    return tuple(part.strip().lower() for part in cleaned.split(",") if part.strip())


def _parse_command(raw: str) -> Tuple[str, ...]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return ("agy",)
    unquoted = cleaned[1:-1] if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] == '"' else cleaned
    # Single executable path on Windows may contain spaces or apostrophes (e.g. C:\Users\O'Brien\...\agy.EXE)
    if os.path.exists(unquoted):
        return (unquoted,)
    if os.name == "nt":
        try:
            parts = shlex.split(cleaned, posix=False)
        except ValueError:
            lexer = shlex.shlex(cleaned, posix=False)
            lexer.whitespace_split = True
            lexer.quotes = '"'
            parts = list(lexer)
        parts = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] == '"' else p for p in parts]
    else:
        parts = shlex.split(cleaned, posix=True)
    return tuple(parts) if parts else ("agy",)


def compute_recommended_max_sessions(cap: int = 200) -> Tuple[int, Optional[int]]:
    """Estimate a safe concurrent ACP worker ceiling from Linux `/proc/meminfo` (~250 MiB/worker, 60% budget)."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return cap, None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    avail_mb = int(parts[1]) // 1024
                    rec = max(16, min(cap, int((avail_mb * 0.6) // 250)))
                    return rec, avail_mb
    except (OSError, ValueError):
        pass
    return cap, None


@dataclass(frozen=True)
class GatewayConfig:
    """Immutable gateway configuration loaded from environment variables."""

    host: str = "127.0.0.1"
    port: int = 8765
    api_key: str = ""
    panel_password: str = ""
    panel_session_ttl: float = 86400.0
    panel_allow_direct_password: bool = False
    # Explicit trusted reverse-proxy IPs/CIDRs for uvicorn ProxyHeadersMiddleware (empty => proxy_headers=False).
    trusted_proxy_ips: str = ""

    # Executable invocation for `agy` (default: ("agy",); tests may point to python mock_agy.py)
    agy_command: Tuple[str, ...] = ("agy",)
    agy_acp_subcommand: Tuple[str, ...] = ("acp",)

    # Clean-room isolation directories (prevents leaking ~/.gemini/GEMINI.md, plugins, and global skills)
    data_dir: pathlib.Path = field(default_factory=lambda: pathlib.Path(".agw_acp_data").resolve())
    gemini_dir: pathlib.Path | None = None
    app_data_dir: pathlib.Path | None = None
    workspace_dir: pathlib.Path | None = None
    # On headless Linux servers, isolate child HOME + XDG_* per account directory by default
    # so multiple accounts/instances never share ~/.agents/skills or keyring/cache state.
    isolated_home: bool = field(default_factory=lambda: os.name != "nt")
    home_dir: pathlib.Path | None = None
    disable_dbus: bool = False
    # Force agy CLI to store OAuth tokens in file storage under isolated HOME instead of OS keyring/D-Bus.
    force_file_token_storage: bool = field(default_factory=lambda: os.name != "nt")

    # Interactive OAuth login flow timeouts (seconds)
    login_start_timeout: float = 20.0
    login_flow_ttl: float = 300.0
    login_exchange_timeout: float = 45.0

    agent_name: str = "minimal-gateway"
    include_default_customizations: bool = False
    disable_telemetry: bool = True

    client_name: str = "agw-acp-gateway"
    client_version: str = "0.1.0"

    # Optional outbound HTTP/HTTPS/SOCKS proxy for agy acp (loopback NO_PROXY is always forced)
    proxy_url: str = ""

    # System prompt injection mode:
    # - "meta_append" (default): pass via session/new _meta.antigravity.systemPrompt.append (real systemInstruction
    #   track, keeping user prompt clean and avoiding user-turn outer-audit / title-generator exposure)
    # - "prompt_prefix": fallback that prepends <system_instructions> in the initial user turn
    system_prompt_mode: str = "meta_append"

    default_model: str = "gemini-4-carbon"
    default_thought_level: str = "low"
    # Always emit OpenAI streaming final usage chunk unless caller explicitly sets stream_options.include_usage=false
    always_stream_usage: bool = True

    # Optional coding-client prompt hygiene: WAF trigger cleanup, client identity normalization,
    # and tool description / JSON Schema scrubbing (hot-reloadable via Web Panel).
    waf_rewrite_enabled: bool = True
    waf_rewrite_custom_rules: str = ""
    client_identity_mode: str = "rewrite"  # rewrite | off
    client_identity_keywords: str = ""
    sanitize_tools_description: bool = True

    # Antigravity official quota query settings (AGW retrieveUserQuotaSummary + fetchAvailableModels)
    quota_api_url: str = "https://daily-cloudcode-pa.googleapis.com"
    quota_user_agent: str = ""
    quota_timeout: float = 20.0
    # Minimum seconds between repeated live quota refreshes per account unless force=True (prevents 50-account burst storms).
    quota_refresh_min_interval: float = 30.0

    # Session, tool-suspension, and resource limits (tuned for 50+ accounts, 100+ concurrency, ~400K ctx / ~30K out)
    # Cross-turn session reuse & stickiness profile ("standard" | "hybrid" | "pinned"):
    # - "standard": original lightweight mode (memory reuse, 180s idle TTL, 60s tool wait, sticky off)
    # - "hybrid": warm RAM reuse first, soft-demoting to disk `session/resume` on idle/pressure, prefer sticky account
    # - "pinned": single-session resident mode (idle TTL 0 & tool wait 0, guarded by max_idle_sessions / low-mem watermark)
    session_profile: str = "hybrid"
    session_reuse: str = "hybrid"  # "off" | "memory" | "resume" | "hybrid"
    idle_session_ttl: float = 180.0  # 0 = never expire IDLE sessions by wall-clock timer
    resume_session_ttl: float = 86400.0
    tool_wait_timeout: float = 300.0  # 0 = disable SUSPENDED_TOOL expiry watchdog
    account_sticky_mode: str = "prefer"  # "off" | "prefer" | "strict"
    account_sticky_ttl: float = 86400.0
    max_idle_sessions: int = 0  # 0 = share max_sessions
    min_available_memory_mib: int = 512  # 0 = disable Linux MemAvailable soft demotion
    allow_thought_inplace_switch: bool = True
    persist_session_index: bool = True
    retire_on_compaction: bool = True
    # Idle account daemon hibernation: shut down per-account agy chat/tool daemons when 0 sessions remain active.
    account_idle_ttl: float = 120.0
    # Transient cooldown after 429/rate-limit/timeout on multi-account deployments before routing to that account again.
    account_cooldown_seconds: float = 60.0
    # Optional single-shot tool names whose worker is released immediately after returning tool_calls + usage
    # instead of holding SUSPENDED_TOOL waiting for a tool_result. Set "*" to release all tool calls immediately.
    oneshot_tool_names: Tuple[str, ...] = ()
    # Automatic background cleanup of stale agy trajectories (conversations/brain) and old worker logs.
    cleanup_retention_days: float = 3.0
    cleanup_interval_seconds: float = 21600.0
    cleanup_max_log_bytes: int = 50 * 1024 * 1024
    tool_batch_debounce_ms: int = 80
    # Opt-in fallback for single-tenant proxies that rewrite tool_call_ids (disabled by default for multi-tenant safety).
    allow_signature_tool_resume: bool = False
    turn_timeout: float = 900.0
    # Max silent gap with zero upstream chunks/tool-calls on pure non-tool text streams before failing fast.
    # Default 240s survives agy's built-in 8-attempt 429 retry window (~221s); tool-enabled sessions wait up to `turn_timeout`.
    idle_stream_timeout: float = 240.0
    # Fast-fail after N consecutive upstream HTTP 429 / RESOURCE_EXHAUSTED ERROR_MESSAGE retries logged by agy
    # before any output is emitted (default 2 ≈ 6-7s instead of waiting ~150s for agy's 8-attempt backoff; 0 = disabled).
    max_upstream_429_retries: int = 2
    # Max seconds to wait for the first TurnEvent before sending HTTP 200 SSE headers, so fast 429/502/503 failures
    # return real HTTP error status codes (enabling New-API channel failover) without breaking slow keepalive streams.
    stream_pre_header_timeout: float = 25.0
    # Periodic SSE comment keepalive interval (`: keepalive\n\n`) while waiting on silent upstream tool/thinking phases.
    sse_keepalive_interval: float = 10.0
    init_timeout: float = 60.0
    max_sessions: int = 200
    max_request_body_bytes: int = 64 * 1024 * 1024
    max_image_bytes: int = 10 * 1024 * 1024
    max_total_image_bytes: int = 20 * 1024 * 1024
    max_images_per_request: int = 16
    # Sliding window for historical images across multi-turn conversations:
    # latest user message keeps all its images; earlier messages keep only the most recent N images (-1 = keep all).
    history_keep_images: int = 4
    # Opt-in truncation for older historical tool results (0 = keep verbatim; >0 keeps latest 2 history tool results verbatim).
    history_tool_result_max_chars: int = 0
    max_schema_nodes: int = 2000
    max_tools_per_request: int = 128

    log_level: str = "INFO"

    @property
    def resolved_gemini_dir(self) -> pathlib.Path:
        return (self.gemini_dir or (self.data_dir / "gemini_clean")).resolve()

    @property
    def resolved_workspace_dir(self) -> pathlib.Path:
        return (self.workspace_dir or (self.data_dir / "workspace")).resolve()

    @property
    def resolved_logs_dir(self) -> pathlib.Path:
        return (self.data_dir / "logs").resolve()

    @property
    def resolved_home_dir(self) -> pathlib.Path:
        return (self.home_dir or (self.data_dir / "home")).resolve()

    @property
    def resolved_accounts_dir(self) -> pathlib.Path:
        return (self.data_dir / "accounts").resolve()

    @property
    def effective_panel_password(self) -> str:
        return (self.panel_password or self.api_key).strip()

    def for_account(self, account_dir: pathlib.Path, *, proxy_url: Optional[str] = None) -> "GatewayConfig":
        """Create an isolated child GatewayConfig bound to a specific managed account directory."""
        root = account_dir.resolve()
        eff_proxy = self.proxy_url if proxy_url is None else proxy_url.strip()
        return replace(
            self,
            data_dir=root,
            home_dir=root / "home",
            gemini_dir=root / "gemini_clean",
            workspace_dir=root / "workspace",
            app_data_dir=(root / "app_data") if self.app_data_dir is not None else None,
            isolated_home=True,
            force_file_token_storage=True,
            proxy_url=eff_proxy,
        )

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        raw_data_dir = (os.getenv("ACP_DATA_DIR") or "").strip() or ".agw_acp_data"
        data_dir = pathlib.Path(raw_data_dir).expanduser().resolve()
        raw_gemini = (os.getenv("ACP_GEMINI_DIR") or "").strip()
        raw_app_data = (os.getenv("ACP_APP_DATA_DIR") or "").strip()
        raw_ws = (os.getenv("ACP_WORKSPACE_DIR") or "").strip()
        raw_home = (os.getenv("ACP_HOME_DIR") or "").strip()
        sys_mode = (os.getenv("ACP_SYSTEM_PROMPT_MODE") or "meta_append").strip().lower()
        if sys_mode not in ("prompt_prefix", "meta_append"):
            sys_mode = "meta_append"
        from .session_policy import SESSION_POLICY_PRESETS, infer_session_profile, SessionPolicySettings

        raw_profile = (os.getenv("ACP_SESSION_PROFILE") or "hybrid").strip().lower()
        base_policy = SESSION_POLICY_PRESETS.get(raw_profile, SESSION_POLICY_PRESETS["hybrid"])

        raw_reuse = (os.getenv("ACP_SESSION_REUSE") or "").strip().lower()
        if not raw_reuse:
            reuse_mode = base_policy.session_reuse
        elif raw_reuse in ("false", "0", "none", "disabled"):
            reuse_mode = "off"
        elif raw_reuse in ("true", "1"):
            reuse_mode = "memory"
        elif raw_reuse in ("off", "memory", "resume", "hybrid"):
            reuse_mode = raw_reuse
        else:
            reuse_mode = base_policy.session_reuse

        raw_sticky = (os.getenv("ACP_ACCOUNT_STICKY_MODE") or "").strip().lower()
        if not raw_sticky:
            sticky_mode = base_policy.account_sticky_mode
        elif raw_sticky in ("0", "false", "no", "none", "disabled", "off"):
            sticky_mode = "off"
        elif raw_sticky in ("prefer", "strict"):
            sticky_mode = raw_sticky
        else:
            sticky_mode = base_policy.account_sticky_mode

        eff_idle_ttl = _env_float("ACP_IDLE_SESSION_TTL", base_policy.idle_session_ttl, minimum=0.0, maximum=604800.0)
        eff_resume_ttl = _env_float("ACP_RESUME_SESSION_TTL", base_policy.resume_session_ttl, minimum=0.0, maximum=2592000.0)
        eff_tool_wait = _env_float("ACP_TOOL_WAIT_TIMEOUT", base_policy.tool_wait_timeout, minimum=0.0, maximum=86400.0)
        eff_sticky_ttl = _env_float("ACP_ACCOUNT_STICKY_TTL", base_policy.account_sticky_ttl, minimum=0.0, maximum=2592000.0)
        eff_max_idle = _env_int("ACP_MAX_IDLE_SESSIONS", base_policy.max_idle_sessions, minimum=0, maximum=10000)
        eff_min_mem = _env_int("ACP_MIN_AVAILABLE_MEMORY_MIB", base_policy.min_available_memory_mib, minimum=0, maximum=1048576)
        eff_thought_inplace = _env_bool("ACP_ALLOW_THOUGHT_INPLACE_SWITCH", base_policy.allow_thought_inplace_switch)
        eff_persist_idx = _env_bool("ACP_PERSIST_SESSION_INDEX", base_policy.persist_session_index)
        eff_retire_compact = _env_bool("ACP_RETIRE_ON_COMPACTION", base_policy.retire_on_compaction)
        eff_profile = infer_session_profile(
            SessionPolicySettings(
                profile="custom",
                session_reuse=reuse_mode,
                idle_session_ttl=eff_idle_ttl,
                resume_session_ttl=eff_resume_ttl,
                tool_wait_timeout=eff_tool_wait,
                account_sticky_mode=sticky_mode,
                account_sticky_ttl=eff_sticky_ttl,
                max_idle_sessions=eff_max_idle,
                min_available_memory_mib=eff_min_mem,
                allow_thought_inplace_switch=eff_thought_inplace,
                persist_session_index=eff_persist_idx,
                retire_on_compaction=eff_retire_compact,
            )
        )

        raw_max_sessions = (os.getenv("ACP_MAX_SESSIONS") or "").strip().lower()
        if raw_max_sessions == "auto":
            eff_max_sessions, _ = compute_recommended_max_sessions(200)
        else:
            eff_max_sessions = _env_int("ACP_MAX_SESSIONS", 200, minimum=1)

        raw_id_mode = (os.getenv("ACP_CLIENT_IDENTITY_MODE") or "rewrite").strip().lower()
        if raw_id_mode in ("0", "false", "no", "off"):
            client_identity_mode = "off"
        else:
            client_identity_mode = "rewrite"

        return cls(
            host=(os.getenv("ACP_HOST") or "127.0.0.1").strip() or "127.0.0.1",
            port=_env_int("ACP_PORT", 8765, minimum=1),
            api_key=(os.getenv("ACP_API_KEY") or "").strip(),
            panel_password=(os.getenv("ACP_PANEL_PASSWORD") or "").strip(),
            panel_session_ttl=min(604800.0, _env_float("ACP_PANEL_SESSION_TTL", 86400.0, minimum=60.0)),
            panel_allow_direct_password=_env_bool("ACP_PANEL_ALLOW_DIRECT_PASSWORD", False),
            trusted_proxy_ips=(os.getenv("ACP_TRUSTED_PROXY_IPS") or "").strip(),
            agy_command=_parse_command(os.getenv("AGY_BIN", "agy")),
            data_dir=data_dir,
            gemini_dir=pathlib.Path(raw_gemini).expanduser().resolve() if raw_gemini else None,
            app_data_dir=pathlib.Path(raw_app_data).expanduser().resolve() if raw_app_data else None,
            workspace_dir=pathlib.Path(raw_ws).expanduser().resolve() if raw_ws else None,
            isolated_home=_env_bool("ACP_ISOLATED_HOME", os.name != "nt"),
            home_dir=pathlib.Path(raw_home).expanduser().resolve() if raw_home else None,
            disable_dbus=_env_bool("ACP_DISABLE_DBUS", False),
            force_file_token_storage=_env_bool("ACP_FORCE_FILE_TOKEN_STORAGE", os.name != "nt"),
            login_start_timeout=_env_float("ACP_LOGIN_START_TIMEOUT", 20.0, minimum=2.0),
            login_flow_ttl=_env_float("ACP_LOGIN_FLOW_TTL", 300.0, minimum=10.0),
            login_exchange_timeout=_env_float("ACP_LOGIN_EXCHANGE_TIMEOUT", 45.0, minimum=3.0),
            agent_name=(os.getenv("ACP_AGENT_NAME") or "minimal-gateway").strip() or "minimal-gateway",
            include_default_customizations=_env_bool("ACP_INCLUDE_DEFAULT_CUSTOMIZATIONS", False),
            disable_telemetry=_env_bool("ACP_DISABLE_TELEMETRY", True),
            client_name=(os.getenv("ACP_CLIENT_NAME") or "agw-acp-gateway").strip() or "agw-acp-gateway",
            client_version=(os.getenv("ACP_CLIENT_VERSION") or "0.1.0").strip() or "0.1.0",
            proxy_url=(os.getenv("ACP_PROXY_URL") or "").strip(),
            system_prompt_mode=sys_mode,
            default_model=(os.getenv("ACP_DEFAULT_MODEL") or "gemini-4-carbon").strip() or "gemini-4-carbon",
            default_thought_level=(os.getenv("ACP_DEFAULT_THOUGHT_LEVEL") or "low").strip().lower() or "low",
            always_stream_usage=_env_bool("ACP_ALWAYS_STREAM_USAGE", True),
            waf_rewrite_enabled=_env_bool("ACP_WAF_REWRITE", True),
            waf_rewrite_custom_rules=(os.getenv("ACP_WAF_REWRITE_CUSTOM_RULES") or "").strip(),
            client_identity_mode=client_identity_mode,
            client_identity_keywords=(os.getenv("ACP_CLIENT_IDENTITY_KEYWORDS") or "").strip(),
            sanitize_tools_description=_env_bool("ACP_SANITIZE_TOOLS_DESCRIPTION", True),
            quota_api_url=(os.getenv("ACP_QUOTA_API_URL") or "https://daily-cloudcode-pa.googleapis.com").strip()
            or "https://daily-cloudcode-pa.googleapis.com",
            quota_user_agent=(os.getenv("ACP_QUOTA_USER_AGENT") or "").strip(),
            quota_timeout=_env_float("ACP_QUOTA_TIMEOUT", 20.0, minimum=2.0, maximum=120.0),
            quota_refresh_min_interval=_env_float("ACP_QUOTA_REFRESH_MIN_INTERVAL", 30.0, minimum=0.0, maximum=3600.0),
            session_profile=eff_profile,
            session_reuse=reuse_mode,
            idle_session_ttl=eff_idle_ttl,
            resume_session_ttl=eff_resume_ttl,
            tool_wait_timeout=eff_tool_wait,
            account_sticky_mode=sticky_mode,
            account_sticky_ttl=eff_sticky_ttl,
            max_idle_sessions=eff_max_idle,
            min_available_memory_mib=eff_min_mem,
            allow_thought_inplace_switch=eff_thought_inplace,
            persist_session_index=eff_persist_idx,
            retire_on_compaction=eff_retire_compact,
            account_idle_ttl=_env_float("ACP_ACCOUNT_IDLE_TTL", 120.0, minimum=0.0),
            account_cooldown_seconds=_env_float("ACP_ACCOUNT_COOLDOWN_SECONDS", 60.0, minimum=0.0, maximum=3600.0),
            oneshot_tool_names=_env_csv_tuple("ACP_ONESHOT_TOOL_NAMES", ()),
            cleanup_retention_days=_env_float("ACP_CLEANUP_RETENTION_DAYS", 3.0, minimum=0.0, maximum=365.0),
            cleanup_interval_seconds=_env_float("ACP_CLEANUP_INTERVAL_SECONDS", 21600.0, minimum=60.0, maximum=86400.0),
            cleanup_max_log_bytes=_env_int("ACP_CLEANUP_MAX_LOG_BYTES", 50 * 1024 * 1024, minimum=1024 * 1024),
            tool_batch_debounce_ms=_env_int("ACP_TOOL_BATCH_DEBOUNCE_MS", 80, minimum=0),
            allow_signature_tool_resume=_env_bool("ACP_ALLOW_SIGNATURE_TOOL_RESUME", False),
            turn_timeout=_env_float("ACP_TURN_TIMEOUT", 900.0, minimum=5.0),
            idle_stream_timeout=_env_float("ACP_IDLE_STREAM_TIMEOUT", 240.0, minimum=5.0),
            max_upstream_429_retries=_env_int("ACP_MAX_429_RETRIES", 2, minimum=0),
            stream_pre_header_timeout=_env_float("ACP_STREAM_PRE_HEADER_TIMEOUT", 25.0, minimum=0.0, maximum=55.0),
            sse_keepalive_interval=_env_float("ACP_SSE_KEEPALIVE_INTERVAL", 10.0, minimum=0.0, maximum=120.0),
            init_timeout=_env_float("ACP_INIT_TIMEOUT", 60.0, minimum=2.0),
            max_sessions=eff_max_sessions,
            max_request_body_bytes=_env_int("ACP_MAX_REQUEST_BODY_BYTES", 64 * 1024 * 1024, minimum=65536),
            max_image_bytes=_env_int("ACP_MAX_IMAGE_BYTES", 10 * 1024 * 1024, minimum=1024),
            max_total_image_bytes=_env_int("ACP_MAX_TOTAL_IMAGE_BYTES", 20 * 1024 * 1024, minimum=1024),
            max_images_per_request=_env_int("ACP_MAX_IMAGES_PER_REQUEST", 16, minimum=1),
            history_keep_images=_env_int("ACP_HISTORY_KEEP_IMAGES", 4, minimum=-1),
            history_tool_result_max_chars=_env_int("ACP_HISTORY_TOOL_RESULT_MAX_CHARS", 0, minimum=0),
            max_schema_nodes=_env_int("ACP_MAX_SCHEMA_NODES", 2000, minimum=32),
            max_tools_per_request=_env_int("ACP_MAX_TOOLS_PER_REQUEST", 128, minimum=1),
            log_level=(os.getenv("ACP_LOG_LEVEL") or "INFO").strip().upper() or "INFO",
        )
