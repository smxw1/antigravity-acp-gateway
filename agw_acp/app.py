"""FastAPI HTTP server exposing OpenAI and Anthropic compatible endpoints over agy acp."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect

from . import __version__
from .account_manager import AccountManager
from .acp_process import AcpProcessError, AcpProcessPool
from .api_tokens import ApiTokenEntry, ApiTokenStore
from .cleanup import StorageCleanupScheduler
from .config import GatewayConfig, compute_recommended_max_sessions
from .log_buffer import InMemoryLogBuffer, RedactingFormatter
from .login_flow import LoginFlowManager
from .panel_auth import PanelAuthManager
from .panel_routes import build_panel_router
from .prompt_sanitizer import PromptProtectionSettings, PromptSettingsStore
from .session_manager import SessionManager, TurnEvent, classify_upstream_error_code
from .session_policy import SessionPolicyStore, session_policy_from_config
from .stats import StatsCollector
from .translators import (
    AnthropicSSEEncoder,
    CanonicalRequest,
    GeminiSSEEncoder,
    OpenAIResponsesSSEEncoder,
    OpenAISSEEncoder,
    ToolCallRecord,
    UsageStats,
    _extract_top_level_system,
    _normalize_fallback_messages,
    build_anthropic_message_response,
    build_gemini_response,
    build_openai_completion_response,
    build_openai_response_object,
    estimate_tokens_from_text,
    format_gemini_models_list,
    format_gemini_single_model,
    format_openai_models_list,
    map_acp_stop_reason_anthropic,
    map_acp_stop_reason_gemini,
    map_acp_stop_reason_openai,
    parse_anthropic_request,
    parse_gemini_request,
    parse_openai_request,
    parse_openai_responses_request,
    sanitize_client_session_key,
)
from .virtual_mcp import VirtualMCPServer
from .workspace import prepare_clean_environment

log = logging.getLogger("agw_acp.app")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_host_header_hostname(host_hdr: str) -> str:
    raw = (host_hdr or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    # Bare IPv6 address without brackets (e.g. `::1`) contains multiple colons and no port suffix.
    if raw.count(":") > 1:
        return raw
    if ":" in raw:
        return raw.rsplit(":", 1)[0]
    return raw


class _ClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes its async generator (and any unclaimed prefetch) on disconnect."""

    def __init__(
        self,
        *args: Any,
        prefetched: Optional["_StreamPrefetch"] = None,
        sessions: Optional[SessionManager] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._iterator_closed = False
        self._prefetched = prefetched
        self._sessions = sessions

    async def _close_body_iterator(self) -> None:
        if self._iterator_closed:
            return
        self._iterator_closed = True
        aclose = getattr(self.body_iterator, "aclose", None)
        if callable(aclose):
            with anyio.CancelScope(shield=True):
                try:
                    await aclose()
                except Exception:
                    pass
        if (
            self._prefetched is not None
            and not self._prefetched.claimed
            and self._sessions is not None
        ):
            self._prefetched.claimed = True
            tool_sid = (
                self._prefetched.first_event.session_id
                if (
                    self._prefetched.first_event is not None
                    and self._prefetched.first_event.kind == "tool_calls"
                    and self._prefetched.first_event.session_id
                )
                else None
            )
            with anyio.CancelScope(shield=True):
                try:
                    await _cleanup_stream_step(
                        self._sessions,
                        self._prefetched.gen,
                        self._prefetched.next_task,
                        self._prefetched.scope_box,
                        tool_sid,
                    )
                except Exception:
                    pass

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self._close_body_iterator()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._close_body_iterator()


def _extract_presented_api_key(request: Request) -> str:
    """Extract gateway API key (AGW authenticate_flexible compatible: Bearer, x-api-key, x-goog-api-key, ?key=)."""
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        cand = auth[7:].strip()
        if cand:
            return cand
    x_api_key = request.headers.get("x-api-key") or ""
    if x_api_key.strip():
        return x_api_key.strip()
    x_goog_key = request.headers.get("x-goog-api-key") or ""
    if x_goog_key.strip():
        return x_goog_key.strip()
    q_key = request.query_params.get("key") or ""
    if q_key.strip():
        return q_key.strip()
    return ""


def _estimate_anthropic_tokens(obj: Any, *, depth: int = 0, _budget: Optional[List[int]] = None) -> int:
    """Bounded CJK+ASCII calibrated token estimator for Anthropic/Gemini count_tokens without base64 image inflation or CPU DoS."""
    budget = _budget if _budget is not None else [20_000]
    if depth > 12 or obj is None or budget[0] <= 0:
        return 0
    budget[0] -= 1
    if isinstance(obj, str):
        return estimate_tokens_from_text(obj)
    if isinstance(obj, (int, float, bool)):
        return 1
    if isinstance(obj, list):
        total = 0
        for it in itertools.islice(obj, 512):
            if budget[0] <= 0:
                break
            total += _estimate_anthropic_tokens(it, depth=depth + 1, _budget=budget)
        return total
    if isinstance(obj, dict):
        btype = str(obj.get("type") or "").strip().lower()
        if btype in ("image", "image_url", "input_image"):
            return 258
        total = 0
        for k, v in itertools.islice(obj.items(), 128):
            if budget[0] <= 0:
                break
            if k in ("inlineData", "inline_data") and isinstance(v, dict):
                mt = str(v.get("mimeType") or v.get("mime_type") or "").split(";", 1)[0].strip().lower()
                if not mt or mt.startswith("image/"):
                    total += 258
                elif mt.startswith("text/") or mt in ("application/json", "application/xml"):
                    raw_d = v.get("data")
                    total += max(1, (len(raw_d) * 3) // 16) if isinstance(raw_d, str) else 1
                else:
                    total += 258
            elif k == "image_url":
                total += 258
            elif k == "data" and btype in ("base64", "image", "document"):
                total += 258
            else:
                total += estimate_tokens_from_text(str(k)) + _estimate_anthropic_tokens(
                    v, depth=depth + 1, _budget=budget
                )
        return total
    return 0


_GEMINI_RPC_STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    413: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}


def _gemini_error(status_code: int, message: str, status: Optional[str] = None) -> JSONResponse:
    rpc_status = status or _GEMINI_RPC_STATUS.get(status_code, "INTERNAL")
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": status_code, "message": message, "status": rpc_status}},
    )


def _openai_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type, "param": None, "code": str(status_code)}},
    )


def _anthropic_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"type": "error", "error": {"type": err_type, "message": message}},
    )


def _is_rate_limit_acp_error(exc: Exception) -> bool:
    if not isinstance(exc, AcpProcessError):
        return False
    if exc.code == 429:
        return True
    if exc.code in (400, 401, 403, 404, 503, 504):
        return False
    return classify_upstream_error_code(str(exc)) == 429


_UPSTREAM_429_MESSAGE = "Upstream rate limited (HTTP 429). Please retry later."


def _upstream_http_error(protocol: str, exc: AcpProcessError) -> JSONResponse:
    """Map an AcpProcessError to the protocol's native HTTP error response, preserving 429/502/503/504."""
    if _is_rate_limit_acp_error(exc):
        status = 429
    elif exc.code in (502, 503, 504):
        status = exc.code
    else:
        status = 502
    if status == 429:
        msg = _UPSTREAM_429_MESSAGE
        if protocol == "anthropic":
            return _anthropic_error(429, msg, "rate_limit_error")
        if protocol == "gemini":
            return _gemini_error(429, msg, "RESOURCE_EXHAUSTED")
        return _openai_error(429, msg, "rate_limit_error")
    if status == 503:
        msg = "ACP upstream temporarily unavailable"
        if protocol == "anthropic":
            return _anthropic_error(503, msg, "overloaded_error")
        if protocol == "gemini":
            return _gemini_error(503, msg, "UNAVAILABLE")
        return _openai_error(503, msg, "api_error")
    msg = "ACP upstream timed out" if status == 504 else "ACP upstream error"
    if protocol == "anthropic":
        return _anthropic_error(status, msg, "api_error")
    if protocol == "gemini":
        return _gemini_error(status, msg)
    return _openai_error(status, msg, "api_error")


def _log_invalid_request(request: Request, body: Dict[str, Any], detail: Any) -> None:
    """Log structural-only metadata for HTTP 400 validation failures (never logs prompt content or secrets)."""
    raw_msgs = body.get("messages")
    msg_len = len(raw_msgs) if isinstance(raw_msgs, list) else "-"
    raw_contents = body.get("contents")
    contents_len = len(raw_contents) if isinstance(raw_contents, list) else "-"
    keys = sorted(str(k)[:40] for k in itertools.islice(body.keys(), 64))[:20]
    ua = (request.headers.get("user-agent") or "")[:80]
    model_val = body.get("model")
    model_repr = model_val[:80] if isinstance(model_val, str) else f"<{type(model_val).__name__}>"
    has_sys = False
    try:
        has_sys = bool(_extract_top_level_system(body))
    except Exception:
        has_sys = False
    log.warning(
        "HTTP 400 on %s: %s (model=%r keys=%s messages=%s[%s] contents=%s[%s] has_sys=%s has_input=%s has_prompt=%s ua=%r)",
        request.url.path,
        str(detail)[:240],
        model_repr,
        keys,
        type(raw_msgs).__name__,
        msg_len,
        type(raw_contents).__name__,
        contents_len,
        has_sys,
        body.get("input") is not None,
        body.get("prompt") is not None,
        ua,
    )


async def _read_bounded_json(
    request: Request,
    max_bytes: int,
    *,
    protocol: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
    if protocol == "anthropic":
        err_fn = _anthropic_error
    elif protocol == "gemini":
        err_fn = lambda code, msg, _et=None: _gemini_error(code, msg)
    else:
        err_fn = _openai_error
    chunks: List[bytes] = []
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                return None, err_fn(413, f"Request body exceeds limit ({max_bytes} bytes)", "invalid_request_error")
            chunks.append(chunk)
    except ClientDisconnect:
        return None, err_fn(400, "Client disconnected before request body completed", "invalid_request_error")

    def _reject_non_finite(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant: {token}")

    raw_bytes = b"".join(chunks)
    try:
        if len(raw_bytes) >= 65536:
            parsed = await asyncio.to_thread(
                lambda: json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_non_finite)
            )
        else:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_non_finite)
    except Exception:
        return None, err_fn(400, "Invalid JSON request body", "invalid_request_error")
    if not isinstance(parsed, dict):
        return None, err_fn(400, "Request body must be a JSON object", "invalid_request_error")
    return parsed, None


def create_app(config: Optional[GatewayConfig] = None) -> FastAPI:
    """Build a self-contained FastAPI gateway app with isolated lifespan state."""
    cfg = config or GatewayConfig.from_env()
    ws_dir, gemini_dir, logs_dir = prepare_clean_environment(cfg)
    is_loopback = cfg.host.strip().lower() in _LOOPBACK_HOSTS
    if not is_loopback and not cfg.api_key:
        log.warning(
            "SECURITY WARNING: ACP_HOST=%r is non-loopback while ACP_API_KEY is unset! "
            "Set ACP_API_KEY before exposing agw-acp-gateway on a network interface.",
            cfg.host,
        )

    virtual_mcp = VirtualMCPServer(server_name="vt")
    pool = AcpProcessPool(
        cfg,
        workspace_dir=ws_dir,
        gemini_dir=gemini_dir,
        logs_dir=logs_dir,
    )
    stats_collector = StatsCollector(cfg.data_dir / "stats.json")
    prompt_settings = PromptSettingsStore(
        PromptProtectionSettings(
            waf_rewrite_enabled=cfg.waf_rewrite_enabled,
            waf_rewrite_custom_rules=cfg.waf_rewrite_custom_rules,
            client_identity_mode=cfg.client_identity_mode,
            client_identity_keywords=cfg.client_identity_keywords,
            sanitize_tools_description=cfg.sanitize_tools_description,
        ),
        file_path=cfg.data_dir / "prompt_settings.json",
    )
    api_tokens = ApiTokenStore(
        master_api_key=cfg.api_key,
        panel_password=cfg.effective_panel_password,
        allow_anonymous=is_loopback,
        file_path=cfg.data_dir / "api_tokens.json",
    )
    session_policy = SessionPolicyStore(
        session_policy_from_config(cfg),
        file_path=cfg.data_dir / "session_settings.json",
    )
    account_manager = AccountManager(cfg, pool, stats_collector=stats_collector)
    sessions = SessionManager(
        cfg,
        pool,
        virtual_mcp,
        account_manager=account_manager,
        prompt_settings=prompt_settings,
        session_policy=session_policy,
    )
    account_manager.set_teardown_hook(sessions.destroy_sessions_for_account)
    storage_cleaner = StorageCleanupScheduler(
        cfg,
        sessions.active_session_ids,
        live_log_paths_fn=account_manager.live_log_paths,
    )
    login_flows = LoginFlowManager(cfg, account_manager)
    panel_auth = PanelAuthManager(cfg)
    log_buffer = InMemoryLogBuffer(maxlen=400)
    pkg_logger = logging.getLogger("agw_acp")
    uvicorn_access_logger = logging.getLogger("uvicorn.access")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Wrap root/uvicorn Handler formatters in RedactingFormatter so EVERY rendered log line
        # (including custom objects' __str__/__repr__ and full tracebacks) is redacted fail-closed
        # without mutating shared LogRecord attributes across handlers.
        wrapped_formatters: List[Tuple[logging.Handler, Optional[logging.Formatter]]] = []
        seen_handler_ids: set[int] = set()
        for lg in (
            logging.getLogger(),
            pkg_logger,
            logging.getLogger("uvicorn"),
            logging.getLogger("uvicorn.error"),
            uvicorn_access_logger,
        ):
            for h in lg.handlers:
                if id(h) not in seen_handler_ids and not isinstance(h.formatter, RedactingFormatter):
                    seen_handler_ids.add(id(h))
                    orig_fmt = h.formatter
                    h.setFormatter(RedactingFormatter(orig_fmt))
                    wrapped_formatters.append((h, orig_fmt))
        pkg_logger.addHandler(log_buffer)
        rec_cap, avail_mb = compute_recommended_max_sessions(200)
        if avail_mb is not None:
            log.info(
                "Gateway starting (v%s, session_reuse=%s, max_sessions=%d, mem_available=%d MiB, recommended_max_sessions<=%d)",
                __version__,
                session_policy.get().session_reuse,
                cfg.max_sessions,
                avail_mb,
                rec_cap,
            )
            if cfg.max_sessions > rec_cap:
                log.warning(
                    "Configured ACP_MAX_SESSIONS=%d exceeds memory-derived guideline (%d for %d MiB available RAM at ~250 MiB/worker)",
                    cfg.max_sessions,
                    rec_cap,
                    avail_mb,
                )
        try:
            await virtual_mcp.start()
            await sessions.start()
            await storage_cleaner.start()
            yield
        finally:
            t_stop = time.monotonic()
            await storage_cleaner.stop()
            await stats_collector.flush_async()
            await account_manager.flush_registry()
            await login_flows.close_all()
            await sessions.stop()
            await account_manager.close_all()
            await stats_collector.flush_async()
            await virtual_mcp.stop()
            log.info("Gateway shutdown completed in %.1fms", (time.monotonic() - t_stop) * 1000.0)
            pkg_logger.removeHandler(log_buffer)
            for h, orig_fmt in wrapped_formatters:
                h.setFormatter(orig_fmt)

    expose_docs = is_loopback and not bool(cfg.api_key)
    app = FastAPI(
        title="agw-acp-gateway",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if expose_docs else None,
        redoc_url="/redoc" if expose_docs else None,
        openapi_url="/openapi.json" if expose_docs else None,
    )
    app.state.config = cfg
    app.state.pool = pool
    app.state.account_manager = account_manager
    app.state.stats_collector = stats_collector
    app.state.login_flows = login_flows
    app.state.panel_auth = panel_auth
    app.state.log_buffer = log_buffer
    app.state.virtual_mcp = virtual_mcp
    app.state.sessions = sessions
    app.state.prompt_settings = prompt_settings
    app.state.session_policy = session_policy
    app.state.api_tokens = api_tokens

    # In loopback no-auth mode, defend against browser DNS-rebinding and cross-site CSRF
    # while preserving direct local clients, curl, Google OAuth redirects, and ASGI test transports.
    if is_loopback and (not cfg.api_key or not cfg.effective_panel_password):
        @app.middleware("http")
        async def _loopback_noauth_csrf_guard(request: Request, call_next: Any):
            host_name = _extract_host_header_hostname(request.headers.get("host") or "")
            is_asgi_testserver = (
                host_name == "testserver"
                and request.client is not None
                and request.client.host in _LOOPBACK_HOSTS
                and request.client.port == 123
            )
            if host_name and host_name not in _LOOPBACK_HOSTS and not is_asgi_testserver:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Forbidden Host header in loopback no-auth mode"},
                )

            path = request.url.path
            is_oauth_browser_cb = request.method == "GET" and path in (
                "/auth/callback",
                "/panel/accounts/login/callback",
            )
            is_mutating = request.method in ("POST", "PUT", "PATCH", "DELETE") or (
                request.method == "GET"
                and (request.query_params.get("refresh") or "").strip().lower() in ("1", "true", "yes")
            )
            if is_mutating and not is_oauth_browser_cb:
                sec_fetch = (request.headers.get("sec-fetch-site") or "").strip().lower()
                if sec_fetch == "cross-site":
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-site requests are blocked in loopback no-auth mode"},
                    )
                origin = (request.headers.get("origin") or "").strip()
                if origin:
                    if origin.lower() == "null":
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "Null Origin is blocked in loopback no-auth mode"},
                        )
                    try:
                        orig_host = (urlparse(origin).hostname or "").strip().lower()
                    except ValueError:
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "Malformed Origin header in loopback no-auth mode"},
                        )
                    if orig_host not in _LOOPBACK_HOSTS:
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "Cross-origin requests are blocked in loopback no-auth mode"},
                        )
            return await call_next(request)

    app.include_router(
        build_panel_router(
            config=cfg,
            panel_auth=panel_auth,
            account_manager=account_manager,
            login_flows=login_flows,
            sessions=sessions,
            log_buffer=log_buffer,
            stats_collector=stats_collector,
            prompt_settings=prompt_settings,
            session_policy=session_policy,
            api_tokens=api_tokens,
        )
    )

    def _authenticate_api_request(
        request: Request,
        protocol: str,
    ) -> Tuple[Optional[JSONResponse], Optional[ApiTokenEntry], bool]:
        presented = _extract_presented_api_key(request)
        ok, token_entry, is_master = api_tokens.authenticate(presented)
        if not ok:
            if protocol == "anthropic":
                return _anthropic_error(401, "Invalid or missing API key", "authentication_error"), None, False
            if protocol == "gemini":
                return _gemini_error(401, "Invalid or missing API key"), None, False
            return _openai_error(401, "Invalid or missing API key", "authentication_error"), None, False
        return None, token_entry, is_master

    def _check_auth(request: Request, protocol: str) -> Optional[JSONResponse]:
        err, _, _ = _authenticate_api_request(request, protocol)
        return err

    def _extract_client_session_key(request: Request, body: Any, protocol: str) -> str:
        hdr_key = sanitize_client_session_key(request.headers.get("x-acp-session-key"))
        if hdr_key:
            return hdr_key
        if isinstance(body, dict):
            if protocol == "openai":
                return sanitize_client_session_key(body.get("prompt_cache_key"))
            if protocol == "anthropic":
                meta = body.get("metadata")
                if isinstance(meta, dict):
                    return sanitize_client_session_key(meta.get("user_id"))
        return ""

    def _apply_token_policy(
        canon: CanonicalRequest,
        token_entry: Optional[ApiTokenEntry],
        *,
        client_session_key: str = "",
    ) -> CanonicalRequest:
        tok_id = ""
        if token_entry is not None:
            api_tokens.record_hit(token_entry.token_id)
            tok_id = token_entry.token_id
        if not tok_id and not client_session_key:
            return canon
        return replace(
            canon,
            api_token_id=tok_id or canon.api_token_id,
            client_session_key=client_session_key or canon.client_session_key,
        )

    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        # Expose minimal liveness probe to unauthenticated remote callers (and sub-tokens; only master ACP_API_KEY unlocks details).
        client_host = (request.client.host if request.client is not None else "").strip().lower()
        is_client_loopback = client_host in _LOOPBACK_HOSTS
        hz_err, _, hz_is_master = _authenticate_api_request(request, "openai")
        has_auth_gate = (
            bool(cfg.api_key)
            or bool(cfg.effective_panel_password)
            or bool(api_tokens.list_public())
        )
        is_authenticated = has_auth_gate and hz_err is None and hz_is_master
        if not is_loopback and not is_authenticated and (has_auth_gate or not is_client_loopback):
            return JSONResponse({"status": "ok"})
        payload: Dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "session_reuse": session_policy.get().session_reuse,
            "daemons": pool.status_snapshot(),
            "accounts": account_manager.status_snapshot(),
            "sessions": sessions.stats_snapshot(),
            "virtual_mcp_routes": virtual_mcp.active_route_count(),
        }
        if is_loopback:
            payload["virtual_mcp_port"] = virtual_mcp.port
        return JSONResponse(payload)

    @app.get("/v1/models")
    @app.get("/v1/models/")
    @app.get("/models")
    @app.get("/v1/v1/models")
    @app.get("/antigravity/v1/models")
    @app.get("/antigravity/v1/models/")
    @app.get("/antigravity/models")
    async def list_models(request: Request) -> JSONResponse:
        auth_err = _check_auth(request, "openai")
        if auth_err is not None:
            return auth_err
        try:
            raw_models = await sessions.list_models()
            return JSONResponse(format_openai_models_list(raw_models))
        except AcpProcessError as exc:
            status = exc.code if exc.code in (502, 503, 504) else 502
            log.error("ACP list_models failed: %s", exc)
            return _openai_error(status, "ACP backend unavailable", "api_error")
        except Exception as exc:
            log.exception("Unexpected error in /v1/models: %s", exc)
            return _openai_error(500, "Internal gateway error", "server_error")

    @app.get("/v1beta/models")
    @app.get("/v1beta/models/")
    @app.get("/v1/v1beta/models")
    @app.get("/v1/v1beta/models/")
    @app.get("/antigravity/v1beta/models")
    @app.get("/antigravity/v1beta/models/")
    async def list_gemini_models(request: Request) -> JSONResponse:
        auth_err = _check_auth(request, "gemini")
        if auth_err is not None:
            return auth_err
        try:
            raw_models = await sessions.list_models()
            return JSONResponse(format_gemini_models_list(raw_models))
        except AcpProcessError as exc:
            status = exc.code if exc.code in (502, 503, 504) else 502
            log.error("ACP list_gemini_models failed: %s", exc)
            return _gemini_error(status, "ACP backend unavailable")
        except Exception as exc:
            log.exception("Unexpected error in /v1beta/models: %s", exc)
            return _gemini_error(500, "Internal gateway error")

    @app.get("/v1beta/models/{model_id:path}")
    @app.get("/v1/v1beta/models/{model_id:path}")
    @app.get("/antigravity/v1beta/models/{model_id:path}")
    async def get_gemini_model(model_id: str, request: Request) -> JSONResponse:
        auth_err = _check_auth(request, "gemini")
        if auth_err is not None:
            return auth_err
        clean_id = (model_id or "").strip()
        while clean_id.lower().startswith("models/"):
            clean_id = clean_id[7:].strip()
        clean_id = clean_id.strip("/")
        if not clean_id or ":" in clean_id:
            return _gemini_error(404, "Model not found")
        try:
            raw_models = await sessions.list_models()
            listed = format_gemini_models_list(raw_models)["models"]
            for m in listed:
                if m.get("baseModelId") == clean_id or m.get("name") == f"models/{clean_id}":
                    return JSONResponse(m)
        except Exception:
            pass
        return JSONResponse(format_gemini_single_model(clean_id))

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    @app.post("/v1/v1/chat/completions")
    @app.post("/antigravity/v1/chat/completions")
    @app.post("/antigravity/chat/completions")
    async def openai_chat_completions(request: Request):
        auth_err, token_entry, _ = _authenticate_api_request(request, "openai")
        if auth_err is not None:
            return auth_err

        body, body_err = await _read_bounded_json(request, cfg.max_request_body_bytes, protocol="openai")
        if body_err is not None or body is None:
            return body_err

        try:
            canon = await asyncio.to_thread(
                parse_openai_request,
                body,
                default_model=cfg.default_model,
                default_thought_level=cfg.default_thought_level,
                max_image_bytes=cfg.max_image_bytes,
                max_total_image_bytes=cfg.max_total_image_bytes,
                max_images=cfg.max_images_per_request,
                history_keep_images=cfg.history_keep_images,
                max_schema_nodes=cfg.max_schema_nodes,
                max_tools=cfg.max_tools_per_request,
            )
        except ValueError as exc:
            _log_invalid_request(request, body, exc)
            return _openai_error(400, str(exc), "invalid_request_error")
        canon = _apply_token_policy(
            canon,
            token_entry,
            client_session_key=_extract_client_session_key(request, body, "openai"),
        )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if canon.stream:
            prefetched, pre_err = await _prefetch_first_stream_event(
                request,
                sessions,
                canon,
                protocol="openai",
                pre_header_timeout=cfg.stream_pre_header_timeout,
                keepalive_interval=cfg.sse_keepalive_interval,
            )
            if pre_err is not None:
                return pre_err
            return _ClosingStreamingResponse(
                _stream_openai_response(
                    request,
                    sessions,
                    canon,
                    completion_id,
                    default_include_usage=cfg.always_stream_usage,
                    keepalive_interval=cfg.sse_keepalive_interval,
                    prefetched=prefetched,
                ),
                prefetched=prefetched,
                sessions=sessions,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        return await _collect_openai_response(sessions, canon, completion_id)

    @app.post("/v1/responses")
    @app.post("/responses")
    @app.post("/v1/v1/responses")
    @app.post("/antigravity/v1/responses")
    @app.post("/antigravity/responses")
    async def openai_responses(request: Request):
        auth_err, token_entry, _ = _authenticate_api_request(request, "openai")
        if auth_err is not None:
            return auth_err

        body, body_err = await _read_bounded_json(request, cfg.max_request_body_bytes, protocol="openai")
        if body_err is not None or body is None:
            return body_err

        try:
            canon = await asyncio.to_thread(
                parse_openai_responses_request,
                body,
                default_model=cfg.default_model,
                default_thought_level=cfg.default_thought_level,
                max_image_bytes=cfg.max_image_bytes,
                max_total_image_bytes=cfg.max_total_image_bytes,
                max_images=cfg.max_images_per_request,
                history_keep_images=cfg.history_keep_images,
                max_schema_nodes=cfg.max_schema_nodes,
                max_tools=cfg.max_tools_per_request,
            )
        except ValueError as exc:
            _log_invalid_request(request, body, exc)
            return _openai_error(400, str(exc), "invalid_request_error")
        canon = _apply_token_policy(
            canon,
            token_entry,
            client_session_key=_extract_client_session_key(request, body, "openai"),
        )

        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        if canon.stream:
            prefetched, pre_err = await _prefetch_first_stream_event(
                request,
                sessions,
                canon,
                protocol="openai",
                pre_header_timeout=cfg.stream_pre_header_timeout,
                keepalive_interval=cfg.sse_keepalive_interval,
            )
            if pre_err is not None:
                return pre_err
            return _ClosingStreamingResponse(
                _stream_openai_responses_api(
                    request,
                    sessions,
                    canon,
                    response_id,
                    keepalive_interval=cfg.sse_keepalive_interval,
                    prefetched=prefetched,
                ),
                prefetched=prefetched,
                sessions=sessions,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        return await _collect_openai_responses_api(sessions, canon, response_id)

    @app.post("/v1/messages")
    @app.post("/messages")
    @app.post("/v1/v1/messages")
    @app.post("/antigravity/v1/messages")
    @app.post("/antigravity/messages")
    async def anthropic_messages(request: Request):
        auth_err, token_entry, _ = _authenticate_api_request(request, "anthropic")
        if auth_err is not None:
            return auth_err

        body, body_err = await _read_bounded_json(request, cfg.max_request_body_bytes, protocol="anthropic")
        if body_err is not None or body is None:
            return body_err

        try:
            canon = await asyncio.to_thread(
                parse_anthropic_request,
                body,
                default_model=cfg.default_model,
                default_thought_level=cfg.default_thought_level,
                max_image_bytes=cfg.max_image_bytes,
                max_total_image_bytes=cfg.max_total_image_bytes,
                max_images=cfg.max_images_per_request,
                history_keep_images=cfg.history_keep_images,
                max_schema_nodes=cfg.max_schema_nodes,
                max_tools=cfg.max_tools_per_request,
            )
        except ValueError as exc:
            _log_invalid_request(request, body, exc)
            return _anthropic_error(400, str(exc), "invalid_request_error")
        canon = _apply_token_policy(
            canon,
            token_entry,
            client_session_key=_extract_client_session_key(request, body, "anthropic"),
        )

        message_id = f"msg_{uuid.uuid4().hex[:24]}"
        if canon.stream:
            prefetched, pre_err = await _prefetch_first_stream_event(
                request,
                sessions,
                canon,
                protocol="anthropic",
                pre_header_timeout=cfg.stream_pre_header_timeout,
                keepalive_interval=cfg.sse_keepalive_interval,
            )
            if pre_err is not None:
                return pre_err
            return _ClosingStreamingResponse(
                _stream_anthropic_response(
                    request,
                    sessions,
                    canon,
                    message_id,
                    keepalive_interval=cfg.sse_keepalive_interval,
                    prefetched=prefetched,
                ),
                prefetched=prefetched,
                sessions=sessions,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        return await _collect_anthropic_response(sessions, canon, message_id)

    @app.post("/v1/messages/count_tokens")
    @app.post("/messages/count_tokens")
    @app.post("/v1/v1/messages/count_tokens")
    @app.post("/antigravity/v1/messages/count_tokens")
    @app.post("/antigravity/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> JSONResponse:
        auth_err = _check_auth(request, "anthropic")
        if auth_err is not None:
            return auth_err
        body, body_err = await _read_bounded_json(request, cfg.max_request_body_bytes, protocol="anthropic")
        if body_err is not None or body is None:
            return body_err
        raw_model = body.get("model")
        raw_msgs = body.get("messages")
        if not isinstance(raw_model, str) or not raw_model.strip():
            _log_invalid_request(request, body, "Missing required fields: model / messages")
            return _anthropic_error(400, "Missing required fields: model / messages", "invalid_request_error")
        if raw_msgs is not None and not isinstance(raw_msgs, list):
            _log_invalid_request(request, body, "Missing required fields: model / messages")
            return _anthropic_error(400, "Missing required fields: model / messages", "invalid_request_error")
        if not raw_msgs:
            try:
                has_sys = bool(_extract_top_level_system(body))
                has_fb = bool(_normalize_fallback_messages(body, protocol="anthropic"))
            except ValueError as exc:
                _log_invalid_request(request, body, exc)
                return _anthropic_error(400, str(exc), "invalid_request_error")
            if not has_sys and not has_fb:
                _log_invalid_request(request, body, "Missing required fields: model / messages")
                return _anthropic_error(400, "Missing required fields: model / messages", "invalid_request_error")

        def _count() -> int:
            budget = [20_000]
            return (
                _estimate_anthropic_tokens(body.get("system"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("instructions"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("systemInstruction"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("system_instruction"), _budget=budget)
                + _estimate_anthropic_tokens(raw_msgs, _budget=budget)
                + _estimate_anthropic_tokens(body.get("contents"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("input"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("prompt"), _budget=budget)
                + _estimate_anthropic_tokens(body.get("tools"), _budget=budget)
            )

        approx_tokens = await asyncio.to_thread(_count)
        return JSONResponse({"input_tokens": max(1, approx_tokens)})

    @app.post("/v1beta/models/{model_and_action:path}")
    @app.post("/v1/v1beta/models/{model_and_action:path}")
    @app.post("/antigravity/v1beta/models/{model_and_action:path}")
    @app.post("/v1/models/{model_and_action:path}")
    @app.post("/antigravity/v1/models/{model_and_action:path}")
    async def gemini_model_action(model_and_action: str, request: Request):
        auth_err, token_entry, _ = _authenticate_api_request(request, "gemini")
        if auth_err is not None:
            return auth_err

        raw_spec = (model_and_action or "").strip()
        if ":" not in raw_spec:
            return _gemini_error(404, "Expected Gemini action path '{model}:generateContent' / ':streamGenerateContent' / ':countTokens'")
        model_part, action = raw_spec.rsplit(":", 1)
        model_id = model_part.strip()
        while model_id.lower().startswith("models/"):
            model_id = model_id[7:].strip()
        model_id = model_id.strip("/")
        action = action.strip()

        if action not in ("generateContent", "streamGenerateContent", "countTokens"):
            return _gemini_error(404, f"Unsupported Gemini action: {action!r}")
        if not model_id:
            return _gemini_error(400, "Model ID in Gemini action path must not be empty")

        body, body_err = await _read_bounded_json(request, cfg.max_request_body_bytes, protocol="gemini")
        if body_err is not None or body is None:
            return body_err

        if action == "countTokens":
            target = body.get("generateContentRequest")
            if not isinstance(target, dict):
                target = body.get("generate_content_request")
            if not isinstance(target, dict):
                target = body

            def _validate_and_count_gem() -> int:
                raw_contents = target.get("contents")
                if raw_contents is not None and not isinstance(raw_contents, (list, dict, str)):
                    raise ValueError("Field 'contents' must be a non-empty list")
                if isinstance(raw_contents, str):
                    has_contents = bool(raw_contents.strip())
                else:
                    has_contents = bool(raw_contents)

                raw_msgs = target.get("messages")
                if raw_msgs is not None and not isinstance(raw_msgs, list):
                    raise ValueError("Field 'messages' must be a non-empty list")
                has_msgs = bool(raw_msgs)

                if not has_contents and not has_msgs:
                    has_sys = bool(_extract_top_level_system(target))
                    has_fb = bool(_normalize_fallback_messages(target, protocol="openai"))
                    if not has_sys and not has_fb:
                        raise ValueError("Field 'contents' must be a non-empty list")

                budget = [20_000]
                return (
                    _estimate_anthropic_tokens(target.get("systemInstruction"), _budget=budget)
                    + _estimate_anthropic_tokens(target.get("system_instruction"), _budget=budget)
                    + _estimate_anthropic_tokens(target.get("system"), _budget=budget)
                    + _estimate_anthropic_tokens(target.get("instructions"), _budget=budget)
                    + _estimate_anthropic_tokens(raw_contents, _budget=budget)
                    + _estimate_anthropic_tokens(raw_msgs, _budget=budget)
                    + _estimate_anthropic_tokens(target.get("input"), _budget=budget)
                    + _estimate_anthropic_tokens(target.get("prompt"), _budget=budget)
                    + _estimate_anthropic_tokens(target.get("tools"), _budget=budget)
                )

            try:
                approx_tokens = await asyncio.to_thread(_validate_and_count_gem)
            except ValueError as exc:
                _log_invalid_request(request, target, exc)
                return _gemini_error(400, str(exc))
            return JSONResponse({"totalTokens": max(1, approx_tokens)})

        is_stream = action == "streamGenerateContent"
        try:
            canon = await asyncio.to_thread(
                parse_gemini_request,
                body,
                model_id=model_id,
                stream=is_stream,
                default_model=cfg.default_model,
                default_thought_level=cfg.default_thought_level,
                max_image_bytes=cfg.max_image_bytes,
                max_total_image_bytes=cfg.max_total_image_bytes,
                max_images=cfg.max_images_per_request,
                history_keep_images=cfg.history_keep_images,
                max_schema_nodes=cfg.max_schema_nodes,
                max_tools=cfg.max_tools_per_request,
            )
        except ValueError as exc:
            _log_invalid_request(request, body, exc)
            return _gemini_error(400, str(exc))
        canon = _apply_token_policy(
            canon,
            token_entry,
            client_session_key=_extract_client_session_key(request, body, "gemini"),
        )

        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        if is_stream:
            prefetched, pre_err = await _prefetch_first_stream_event(
                request,
                sessions,
                canon,
                protocol="gemini",
                pre_header_timeout=cfg.stream_pre_header_timeout,
                keepalive_interval=cfg.sse_keepalive_interval,
            )
            if pre_err is not None:
                return pre_err
            alt = (request.query_params.get("alt") or "").strip().lower()
            accept = (request.headers.get("accept") or "").lower()
            use_sse = alt == "sse" or (not alt and "text/event-stream" in accept)
            return _ClosingStreamingResponse(
                _stream_gemini_response(
                    request,
                    sessions,
                    canon,
                    response_id,
                    sse=use_sse,
                    keepalive_interval=cfg.sse_keepalive_interval,
                    prefetched=prefetched,
                ),
                prefetched=prefetched,
                sessions=sessions,
                media_type="text/event-stream" if use_sse else "application/json",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        return await _collect_gemini_response(sessions, canon, response_id)

    return app


async def _collect_openai_response(
    sessions: SessionManager,
    canon: CanonicalRequest,
    completion_id: str,
) -> JSONResponse:
    thoughts: List[str] = []
    texts: List[str] = []
    tool_calls: List[ToolCallRecord] = []
    usage = UsageStats()
    stop_reason = "end_turn"
    last_session_id = ""
    pending_tool_sid: Optional[str] = None
    returning_response = False

    gen = sessions.stream_turn(canon)
    try:
        async for ev in gen:
            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "thought":
                thoughts.append(ev.text)
            elif ev.kind == "text":
                texts.append(ev.text)
            elif ev.kind == "tool_calls":
                if ev.session_id:
                    pending_tool_sid = ev.session_id
                tool_calls.extend(ev.tool_calls)
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
            elif ev.kind == "done":
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
    except AcpProcessError as exc:
        if texts or tool_calls:
            log.warning(
                "ACP error in /v1/chat/completions after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "length"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.error("ACP error in /v1/chat/completions: %s", exc)
            return _upstream_http_error("openai", exc)
    except Exception as exc:
        if texts or tool_calls:
            log.warning(
                "Unexpected error in /v1/chat/completions after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "length"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.exception("Unexpected error in /v1/chat/completions: %s", exc)
            return _openai_error(500, "Internal gateway error", "server_error")
    else:
        returning_response = True
    finally:
        with anyio.CancelScope(shield=True):
            await gen.aclose()
            if not returning_response and pending_tool_sid:
                await sessions.cancel_session_by_id(pending_tool_sid)

    return JSONResponse(
        build_openai_completion_response(
            completion_id=completion_id,
            model=canon.model_spec.requested_model,
            text="".join(texts),
            thought="".join(thoughts),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=stop_reason,
        )
    )


async def _collect_openai_responses_api(
    sessions: SessionManager,
    canon: CanonicalRequest,
    response_id: str,
) -> JSONResponse:
    thoughts: List[str] = []
    texts: List[str] = []
    tool_calls: List[ToolCallRecord] = []
    usage = UsageStats()
    stop_reason = "end_turn"
    last_session_id = ""
    pending_tool_sid: Optional[str] = None
    returning_response = False

    gen = sessions.stream_turn(canon)
    try:
        async for ev in gen:
            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "thought":
                thoughts.append(ev.text)
            elif ev.kind == "text":
                texts.append(ev.text)
            elif ev.kind == "tool_calls":
                if ev.session_id:
                    pending_tool_sid = ev.session_id
                tool_calls.extend(ev.tool_calls)
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
            elif ev.kind == "done":
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
    except AcpProcessError as exc:
        if texts or tool_calls:
            log.warning(
                "ACP error in /v1/responses after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "length"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
            returning_response = True
        else:
            log.error("ACP error in /v1/responses: %s", exc)
            return _upstream_http_error("openai", exc)
    except Exception as exc:
        if texts or tool_calls:
            log.warning(
                "Unexpected error in /v1/responses after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "length"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
            returning_response = True
        else:
            log.exception("Unexpected error in /v1/responses: %s", exc)
            return _openai_error(500, "Internal gateway error", "server_error")
    else:
        returning_response = True
    finally:
        with anyio.CancelScope(shield=True):
            await gen.aclose()
            if not returning_response and pending_tool_sid:
                await sessions.cancel_session_by_id(pending_tool_sid)

    return JSONResponse(
        build_openai_response_object(
            response_id=response_id,
            model=canon.model_spec.requested_model,
            text="".join(texts),
            thought="".join(thoughts),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=stop_reason,
        )
    )


async def _stream_openai_responses_api(
    request: Request,
    sessions: SessionManager,
    canon: CanonicalRequest,
    response_id: str,
    *,
    keepalive_interval: float = 15.0,
    prefetched: Optional[_StreamPrefetch] = None,
) -> AsyncIterator[str]:
    encoder = OpenAIResponsesSSEEncoder(
        response_id=response_id,
        model=canon.model_spec.requested_model,
    )
    usage = UsageStats()
    stop_reason = "end_turn"
    if prefetched is not None:
        prefetched.claimed = True
    gen = prefetched.gen if prefetched is not None else sessions.stream_turn(canon)
    next_task: Optional[asyncio.Task[TurnEvent]] = prefetched.next_task if prefetched is not None else None
    scope_box: List[anyio.CancelScope] = prefetched.scope_box if prefetched is not None else []
    pending_first: Optional[TurnEvent] = prefetched.first_event if prefetched is not None else None
    prefetched_exhausted = bool(prefetched.exhausted) if prefetched is not None else False
    prefetched_exc = prefetched.exc if prefetched is not None else None
    pending_tool_sid: Optional[str] = (
        pending_first.session_id
        if pending_first is not None and pending_first.kind == "tool_calls" and pending_first.session_id
        else None
    )
    last_session_id = ""
    emitted_texts: List[str] = []
    emitted_thoughts: List[str] = []
    emitted_tools: List[ToolCallRecord] = []
    done_emitted = False
    try:
        if prefetched_exc is not None:
            raise prefetched_exc
        while not prefetched_exhausted:
            if pending_first is not None:
                ev = pending_first
                pending_first = None
            else:
                if next_task is None:
                    scope_box = []
                    next_task = asyncio.create_task(_next_turn_event_scoped(gen, scope_box))
                if keepalive_interval > 0:
                    done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
                    if not done:
                        if await request.is_disconnected():
                            return
                        yield ": keepalive\n\n"
                        continue
                try:
                    ev = await next_task
                except StopAsyncIteration:
                    next_task = None
                    break
                else:
                    next_task = None

            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "tool_calls" and ev.session_id:
                pending_tool_sid = ev.session_id
            if await request.is_disconnected():
                return
            if ev.kind == "thought":
                emitted_thoughts.append(ev.text)
                for frame in encoder.emit_thought(ev.text):
                    yield frame
            elif ev.kind == "text":
                emitted_texts.append(ev.text)
                for frame in encoder.emit_text(ev.text):
                    yield frame
            elif ev.kind == "tool_calls":
                stop_reason = "tool_use"
                emitted_tools.extend(ev.tool_calls)
                if ev.usage is not None:
                    usage = ev.usage
                for frame in encoder.emit_tool_calls(ev.tool_calls):
                    yield frame
                break
            elif ev.kind == "done":
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
        done_emitted = True
        for frame in encoder.emit_done(usage, stop_reason=stop_reason, has_tool_calls=bool(emitted_tools)):
            yield frame
        pending_tool_sid = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if done_emitted:
            log.warning("Streaming /v1/responses failed while flushing terminal frames: %s", exc)
        elif emitted_texts or emitted_tools:
            log.warning(
                "Streaming /v1/responses interrupted after partial output (chars=%d); finalizing cleanly: %s",
                sum(len(t) for t in emitted_texts),
                exc,
            )
            fallback_reason = "tool_use" if emitted_tools else "length"
            partial_usage = (
                usage
                if (emitted_tools and (usage.total_prompt_tokens > 0 or usage.total_completion_tokens > 0))
                else await sessions.get_partial_usage(
                    last_session_id,
                    canon,
                    emitted_text="".join(emitted_texts),
                    emitted_thought="".join(emitted_thoughts),
                    emitted_tool_calls=emitted_tools,
                )
            )
            done_emitted = True
            for frame in encoder.emit_done(partial_usage, stop_reason=fallback_reason, has_tool_calls=bool(emitted_tools)):
                yield frame
            pending_tool_sid = None
        else:
            log.error("Streaming /v1/responses failed: %s", exc)
            is_429 = _is_rate_limit_acp_error(exc)
            is_timeout = isinstance(exc, AcpProcessError) and exc.code == 504
            msg = (
                _UPSTREAM_429_MESSAGE
                if is_429
                else ("ACP upstream timed out" if is_timeout else "ACP stream error")
            )
            code = "rate_limit_exceeded" if is_429 else ("timeout" if is_timeout else "server_error")
            for frame in encoder.emit_error(msg, code=code):
                yield frame
    finally:
        await _cleanup_stream_step(sessions, gen, next_task, scope_box, pending_tool_sid)


async def _next_turn_event_scoped(
    gen: AsyncIterator[TurnEvent],
    scope_box: List[anyio.CancelScope],
) -> TurnEvent:
    """Await one TurnEvent inside a dedicated anyio.CancelScope so teardown honors inner shielded blocks."""
    with anyio.CancelScope() as scope:
        scope_box.append(scope)
        return await gen.__anext__()
    raise asyncio.CancelledError()


async def _cleanup_stream_step(
    sessions: SessionManager,
    gen: AsyncIterator[TurnEvent],
    next_task: Optional[asyncio.Task[TurnEvent]],
    scope_box: List[anyio.CancelScope],
    pending_tool_sid: Optional[str],
) -> None:
    """Shielded stream teardown: cancel any in-flight step via anyio.CancelScope and release undelivered tool sessions."""
    with anyio.CancelScope(shield=True):
        undelivered_tool_sid = pending_tool_sid
        if next_task is not None:
            if not next_task.done():
                if scope_box:
                    scope_box[0].cancel()
                else:
                    next_task.cancel()
                try:
                    ev = await next_task
                    if isinstance(ev, TurnEvent) and ev.kind == "tool_calls" and ev.session_id:
                        undelivered_tool_sid = ev.session_id
                except (asyncio.CancelledError, StopAsyncIteration, Exception):
                    pass
            elif not next_task.cancelled():
                try:
                    exc = next_task.exception()
                except Exception:
                    exc = True
                if exc is None:
                    ev = next_task.result()
                    if isinstance(ev, TurnEvent) and ev.kind == "tool_calls" and ev.session_id:
                        undelivered_tool_sid = ev.session_id
        if undelivered_tool_sid:
            await sessions.cancel_session_by_id(undelivered_tool_sid)
        await gen.aclose()


@dataclass
class _StreamPrefetch:
    gen: AsyncIterator[TurnEvent]
    first_event: Optional[TurnEvent] = None
    next_task: Optional[asyncio.Task[TurnEvent]] = None
    scope_box: List[anyio.CancelScope] = field(default_factory=list)
    exhausted: bool = False
    exc: Optional[Exception] = None
    claimed: bool = False


async def _prefetch_first_stream_event(
    request: Request,
    sessions: SessionManager,
    canon: CanonicalRequest,
    *,
    protocol: str,
    pre_header_timeout: float,
    keepalive_interval: float,
) -> Tuple[Optional[_StreamPrefetch], Optional[JSONResponse]]:
    """Wait up to `pre_header_timeout` for the first TurnEvent before committing HTTP 200 SSE headers.

    Fast pre-first-token upstream failures return a real HTTP error status code (enabling New-API channel failover and
    zero billing), while slow valid turns hand off their live `next_task` untouched to StreamingResponse so SSE keepalives
    flow cleanly.
    """
    gen = sessions.stream_turn(canon)
    if pre_header_timeout <= 0:
        return _StreamPrefetch(gen=gen), None

    if 0 < keepalive_interval < 1.0:
        eff_wait = min(float(pre_header_timeout), float(keepalive_interval) * 0.5)
    else:
        eff_wait = min(float(pre_header_timeout), 55.0)

    scope_box: List[anyio.CancelScope] = []
    next_task: Optional[asyncio.Task[TurnEvent]] = asyncio.create_task(_next_turn_event_scoped(gen, scope_box))
    deadline = time.monotonic() + eff_wait
    try:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                if await request.is_disconnected():
                    await _cleanup_stream_step(sessions, gen, next_task, scope_box, None)
                    return None, JSONResponse(status_code=499, content={"error": {"message": "Client disconnected"}})
                return _StreamPrefetch(gen=gen, next_task=next_task, scope_box=scope_box), None
            done, _ = await asyncio.wait({next_task}, timeout=min(0.5, rem))
            if done:
                try:
                    ev = next_task.result()
                except StopAsyncIteration:
                    if await request.is_disconnected():
                        await _cleanup_stream_step(sessions, gen, None, [], None)
                        return None, JSONResponse(status_code=499, content={"error": {"message": "Client disconnected"}})
                    return _StreamPrefetch(gen=gen, exhausted=True), None
                except AcpProcessError as exc:
                    if exc.code != 504:
                        log.error("ACP pre-stream error (%s, code=%s): %s", protocol, exc.code, exc)
                        await _cleanup_stream_step(sessions, gen, None, [], None)
                        return None, _upstream_http_error(protocol, exc)
                    # Preserve 504 timeout SSE error frame semantics
                    return _StreamPrefetch(gen=gen, exc=exc), None
                except Exception as exc:
                    return _StreamPrefetch(gen=gen, exc=exc), None
                if await request.is_disconnected():
                    tool_sid = ev.session_id if ev.kind == "tool_calls" and ev.session_id else None
                    await _cleanup_stream_step(sessions, gen, None, [], tool_sid)
                    return None, JSONResponse(status_code=499, content={"error": {"message": "Client disconnected"}})
                return _StreamPrefetch(gen=gen, first_event=ev), None

            if await request.is_disconnected():
                await _cleanup_stream_step(sessions, gen, next_task, scope_box, None)
                return None, JSONResponse(status_code=499, content={"error": {"message": "Client disconnected"}})
    except BaseException:
        await _cleanup_stream_step(sessions, gen, next_task, scope_box, None)
        raise


async def _stream_openai_response(
    request: Request,
    sessions: SessionManager,
    canon: CanonicalRequest,
    completion_id: str,
    *,
    default_include_usage: bool = True,
    keepalive_interval: float = 15.0,
    prefetched: Optional[_StreamPrefetch] = None,
) -> AsyncIterator[str]:
    emit_usage = default_include_usage if canon.include_usage is None else canon.include_usage
    encoder = OpenAISSEEncoder(
        completion_id=completion_id,
        model=canon.model_spec.requested_model,
        include_usage=emit_usage,
    )
    usage = UsageStats()
    finish_reason = "stop"
    if prefetched is not None:
        prefetched.claimed = True
    gen = prefetched.gen if prefetched is not None else sessions.stream_turn(canon)
    next_task: Optional[asyncio.Task[TurnEvent]] = prefetched.next_task if prefetched is not None else None
    scope_box: List[anyio.CancelScope] = prefetched.scope_box if prefetched is not None else []
    pending_first: Optional[TurnEvent] = prefetched.first_event if prefetched is not None else None
    prefetched_exhausted = bool(prefetched.exhausted) if prefetched is not None else False
    prefetched_exc = prefetched.exc if prefetched is not None else None
    pending_tool_sid: Optional[str] = (
        pending_first.session_id
        if pending_first is not None and pending_first.kind == "tool_calls" and pending_first.session_id
        else None
    )
    last_session_id = ""
    emitted_texts: List[str] = []
    emitted_thoughts: List[str] = []
    emitted_tools: List[ToolCallRecord] = []
    done_emitted = False
    try:
        if prefetched_exc is not None:
            raise prefetched_exc
        while not prefetched_exhausted:
            if pending_first is not None:
                ev = pending_first
                pending_first = None
            else:
                if next_task is None:
                    scope_box = []
                    next_task = asyncio.create_task(_next_turn_event_scoped(gen, scope_box))
                if keepalive_interval > 0:
                    done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
                    if not done:
                        if await request.is_disconnected():
                            return
                        # Standard SSE comment keeps reverse proxies / clients from dropping long silent functionCall turns.
                        yield ": keepalive\n\n"
                        continue
                try:
                    ev = await next_task
                except StopAsyncIteration:
                    next_task = None
                    break
                else:
                    next_task = None

            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "tool_calls" and ev.session_id:
                pending_tool_sid = ev.session_id
            if await request.is_disconnected():
                return
            if ev.kind == "thought":
                emitted_thoughts.append(ev.text)
                for frame in encoder.emit_thought(ev.text):
                    yield frame
            elif ev.kind == "text":
                emitted_texts.append(ev.text)
                for frame in encoder.emit_text(ev.text):
                    yield frame
            elif ev.kind == "tool_calls":
                finish_reason = "tool_calls"
                emitted_tools.extend(ev.tool_calls)
                if ev.usage is not None:
                    usage = ev.usage
                for frame in encoder.emit_tool_calls(ev.tool_calls):
                    yield frame
                break
            elif ev.kind == "done":
                finish_reason = map_acp_stop_reason_openai(ev.stop_reason, has_tool_calls=False)
                if ev.usage is not None:
                    usage = ev.usage
                break
        done_emitted = True
        for frame in encoder.emit_done(finish_reason, usage):
            yield frame
        pending_tool_sid = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if done_emitted:
            log.warning("Streaming /v1/chat/completions failed while flushing terminal frames: %s", exc)
        elif emitted_texts or emitted_tools:
            # Preserve already-streamed partial output instead of emitting an error frame that wipes it in New-API/frontends,
            # and attach real/estimated usage so New-API token accounting stays intact.
            log.warning(
                "Streaming /v1/chat/completions interrupted after partial output (chars=%d); finalizing cleanly: %s",
                sum(len(t) for t in emitted_texts),
                exc,
            )
            fallback_reason = "tool_calls" if emitted_tools else "length"
            partial_usage = (
                usage
                if (emitted_tools and (usage.total_prompt_tokens > 0 or usage.total_completion_tokens > 0))
                else await sessions.get_partial_usage(
                    last_session_id,
                    canon,
                    emitted_text="".join(emitted_texts),
                    emitted_thought="".join(emitted_thoughts),
                    emitted_tool_calls=emitted_tools,
                )
            )
            done_emitted = True
            for frame in encoder.emit_done(fallback_reason, partial_usage):
                yield frame
        else:
            log.error("Streaming /v1/chat/completions failed: %s", exc)
            is_429 = _is_rate_limit_acp_error(exc)
            is_timeout = isinstance(exc, AcpProcessError) and exc.code == 504
            err_payload = {
                "error": {
                    "message": (
                        _UPSTREAM_429_MESSAGE
                        if is_429
                        else ("ACP upstream timed out" if is_timeout else "ACP stream error")
                    ),
                    "type": "rate_limit_error" if is_429 else ("timeout_error" if is_timeout else "server_error"),
                    "code": "429" if is_429 else ("504" if is_timeout else "502"),
                }
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
    finally:
        await _cleanup_stream_step(sessions, gen, next_task, scope_box, pending_tool_sid)


async def _collect_anthropic_response(
    sessions: SessionManager,
    canon: CanonicalRequest,
    message_id: str,
) -> JSONResponse:
    thoughts: List[str] = []
    texts: List[str] = []
    tool_calls: List[ToolCallRecord] = []
    usage = UsageStats()
    stop_reason = "end_turn"
    last_session_id = ""
    pending_tool_sid: Optional[str] = None
    returning_response = False

    gen = sessions.stream_turn(canon)
    try:
        async for ev in gen:
            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "thought":
                thoughts.append(ev.text)
            elif ev.kind == "text":
                texts.append(ev.text)
            elif ev.kind == "tool_calls":
                if ev.session_id:
                    pending_tool_sid = ev.session_id
                tool_calls.extend(ev.tool_calls)
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
            elif ev.kind == "done":
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
    except AcpProcessError as exc:
        if texts or tool_calls:
            log.warning(
                "ACP error in /v1/messages after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "max_tokens"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.error("ACP error in /v1/messages: %s", exc)
            return _upstream_http_error("anthropic", exc)
    except Exception as exc:
        if texts or tool_calls:
            log.warning(
                "Unexpected error in /v1/messages after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "max_tokens"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.exception("Unexpected error in /v1/messages: %s", exc)
            return _anthropic_error(500, "Internal gateway error", "api_error")
    else:
        returning_response = True
    finally:
        with anyio.CancelScope(shield=True):
            await gen.aclose()
            if not returning_response and pending_tool_sid:
                await sessions.cancel_session_by_id(pending_tool_sid)

    return JSONResponse(
        build_anthropic_message_response(
            message_id=message_id,
            model=canon.model_spec.requested_model,
            text="".join(texts),
            thought="".join(thoughts),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=stop_reason,
        )
    )


async def _stream_anthropic_response(
    request: Request,
    sessions: SessionManager,
    canon: CanonicalRequest,
    message_id: str,
    *,
    keepalive_interval: float = 15.0,
    prefetched: Optional[_StreamPrefetch] = None,
) -> AsyncIterator[str]:
    # Keep message_start input_tokens at 0 until authoritative usage arrives in message_delta (or on tool_calls start),
    # because Go relays like New-API merge `if delta.Usage.InputTokens > 0` and a guessed start value cannot be lowered
    # to 0 on a 100% cache-hit turn (which would double-bill uncached + cached tokens).
    encoder = AnthropicSSEEncoder(
        message_id=message_id,
        model=canon.model_spec.requested_model,
        initial_input_tokens=0,
    )
    usage = UsageStats()
    stop_reason = "end_turn"
    if prefetched is not None:
        prefetched.claimed = True
    gen = prefetched.gen if prefetched is not None else sessions.stream_turn(canon)
    next_task: Optional[asyncio.Task[TurnEvent]] = prefetched.next_task if prefetched is not None else None
    scope_box: List[anyio.CancelScope] = prefetched.scope_box if prefetched is not None else []
    pending_first: Optional[TurnEvent] = prefetched.first_event if prefetched is not None else None
    prefetched_exhausted = bool(prefetched.exhausted) if prefetched is not None else False
    prefetched_exc = prefetched.exc if prefetched is not None else None
    pending_tool_sid: Optional[str] = (
        pending_first.session_id
        if pending_first is not None and pending_first.kind == "tool_calls" and pending_first.session_id
        else None
    )
    last_session_id = ""
    emitted_texts: List[str] = []
    emitted_thoughts: List[str] = []
    emitted_tools: List[ToolCallRecord] = []
    done_emitted = False
    try:
        if prefetched_exc is not None:
            raise prefetched_exc
        while not prefetched_exhausted:
            if pending_first is not None:
                ev = pending_first
                pending_first = None
            else:
                if next_task is None:
                    scope_box = []
                    next_task = asyncio.create_task(_next_turn_event_scoped(gen, scope_box))
                if keepalive_interval > 0:
                    done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
                    if not done:
                        if await request.is_disconnected():
                            return
                        yield ": keepalive\n\n"
                        continue
                try:
                    ev = await next_task
                except StopAsyncIteration:
                    next_task = None
                    break
                else:
                    next_task = None

            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "tool_calls" and ev.session_id:
                pending_tool_sid = ev.session_id
            if await request.is_disconnected():
                return
            if ev.kind == "thought":
                emitted_thoughts.append(ev.text)
                for frame in encoder.emit_thought(ev.text):
                    yield frame
            elif ev.kind == "text":
                emitted_texts.append(ev.text)
                for frame in encoder.emit_text(ev.text):
                    yield frame
            elif ev.kind == "tool_calls":
                stop_reason = "tool_use"
                emitted_tools.extend(ev.tool_calls)
                if ev.usage is not None:
                    usage = ev.usage
                for frame in encoder.emit_tool_calls(ev.tool_calls, usage=ev.usage):
                    yield frame
                break
            elif ev.kind == "done":
                stop_reason = map_acp_stop_reason_anthropic(ev.stop_reason, has_tool_calls=False)
                if ev.usage is not None:
                    usage = ev.usage
                break
        done_emitted = True
        for frame in encoder.emit_done(stop_reason, usage):
            yield frame
        pending_tool_sid = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if done_emitted:
            log.warning("Streaming /v1/messages failed while flushing terminal frames: %s", exc)
        elif emitted_texts or emitted_tools:
            log.warning(
                "Streaming /v1/messages interrupted after partial output (chars=%d); finalizing cleanly: %s",
                sum(len(t) for t in emitted_texts),
                exc,
            )
            fallback_reason = "tool_use" if emitted_tools else "max_tokens"
            partial_usage = (
                usage
                if (emitted_tools and (usage.total_prompt_tokens > 0 or usage.total_completion_tokens > 0))
                else await sessions.get_partial_usage(
                    last_session_id,
                    canon,
                    emitted_text="".join(emitted_texts),
                    emitted_thought="".join(emitted_thoughts),
                    emitted_tool_calls=emitted_tools,
                )
            )
            done_emitted = True
            for frame in encoder.emit_done(fallback_reason, partial_usage):
                yield frame
        else:
            log.error("Streaming /v1/messages failed: %s", exc)
            is_429 = _is_rate_limit_acp_error(exc)
            is_timeout = isinstance(exc, AcpProcessError) and exc.code == 504
            err_type = "rate_limit_error" if is_429 else "api_error"
            err_msg = (
                _UPSTREAM_429_MESSAGE
                if is_429
                else ("ACP upstream timed out" if is_timeout else "ACP stream error")
            )
            err_data = json.dumps({"type": "error", "error": {"type": err_type, "message": err_msg}}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"
    finally:
        await _cleanup_stream_step(sessions, gen, next_task, scope_box, pending_tool_sid)


async def _collect_gemini_response(
    sessions: SessionManager,
    canon: CanonicalRequest,
    response_id: str,
) -> JSONResponse:
    thoughts: List[str] = []
    texts: List[str] = []
    tool_calls: List[ToolCallRecord] = []
    usage = UsageStats()
    stop_reason = "end_turn"
    last_session_id = ""
    pending_tool_sid: Optional[str] = None
    returning_response = False

    gen = sessions.stream_turn(canon)
    try:
        async for ev in gen:
            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "thought":
                thoughts.append(ev.text)
            elif ev.kind == "text":
                texts.append(ev.text)
            elif ev.kind == "tool_calls":
                if ev.session_id:
                    pending_tool_sid = ev.session_id
                tool_calls.extend(ev.tool_calls)
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
            elif ev.kind == "done":
                stop_reason = ev.stop_reason
                if ev.usage is not None:
                    usage = ev.usage
                break
    except AcpProcessError as exc:
        if texts or tool_calls:
            log.warning(
                "ACP error in Gemini generateContent after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "max_tokens"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.error("ACP error in Gemini generateContent: %s", exc)
            return _upstream_http_error("gemini", exc)
    except Exception as exc:
        if texts or tool_calls:
            log.warning(
                "Unexpected error in Gemini generateContent after partial output (chars=%d); preserving response: %s",
                sum(len(t) for t in texts),
                exc,
            )
            stop_reason = "max_tokens"
            usage = await sessions.get_partial_usage(
                last_session_id,
                canon,
                emitted_text="".join(texts),
                emitted_thought="".join(thoughts),
                emitted_tool_calls=tool_calls,
            )
        else:
            log.exception("Unexpected error in Gemini generateContent: %s", exc)
            return _gemini_error(500, "Internal gateway error")
    else:
        returning_response = True
    finally:
        with anyio.CancelScope(shield=True):
            await gen.aclose()
            if not returning_response and pending_tool_sid:
                await sessions.cancel_session_by_id(pending_tool_sid)

    return JSONResponse(
        build_gemini_response(
            response_id=response_id,
            model=canon.model_spec.requested_model,
            text="".join(texts),
            thought="".join(thoughts),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=stop_reason,
        )
    )


async def _stream_gemini_response(
    request: Request,
    sessions: SessionManager,
    canon: CanonicalRequest,
    response_id: str,
    *,
    sse: bool = True,
    keepalive_interval: float = 15.0,
    prefetched: Optional[_StreamPrefetch] = None,
) -> AsyncIterator[str]:
    encoder = GeminiSSEEncoder(
        response_id=response_id,
        model=canon.model_spec.requested_model,
        sse=sse,
    )
    usage = UsageStats()
    finish_reason = "STOP"
    if prefetched is not None:
        prefetched.claimed = True
    gen = prefetched.gen if prefetched is not None else sessions.stream_turn(canon)
    next_task: Optional[asyncio.Task[TurnEvent]] = prefetched.next_task if prefetched is not None else None
    scope_box: List[anyio.CancelScope] = prefetched.scope_box if prefetched is not None else []
    pending_first: Optional[TurnEvent] = prefetched.first_event if prefetched is not None else None
    prefetched_exhausted = bool(prefetched.exhausted) if prefetched is not None else False
    prefetched_exc = prefetched.exc if prefetched is not None else None
    pending_tool_sid: Optional[str] = (
        pending_first.session_id
        if pending_first is not None and pending_first.kind == "tool_calls" and pending_first.session_id
        else None
    )
    last_session_id = ""
    emitted_texts: List[str] = []
    emitted_thoughts: List[str] = []
    emitted_tools: List[ToolCallRecord] = []
    done_emitted = False
    try:
        if prefetched_exc is not None:
            raise prefetched_exc
        while not prefetched_exhausted:
            if pending_first is not None:
                ev = pending_first
                pending_first = None
            else:
                if next_task is None:
                    scope_box = []
                    next_task = asyncio.create_task(_next_turn_event_scoped(gen, scope_box))
                if keepalive_interval > 0:
                    done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
                    if not done:
                        if await request.is_disconnected():
                            return
                        yield ": keepalive\n\n" if sse else "\n"
                        continue
                try:
                    ev = await next_task
                except StopAsyncIteration:
                    next_task = None
                    break
                else:
                    next_task = None

            if ev.session_id:
                last_session_id = ev.session_id
            if ev.kind == "tool_calls" and ev.session_id:
                pending_tool_sid = ev.session_id
            if await request.is_disconnected():
                return
            if ev.kind == "thought":
                emitted_thoughts.append(ev.text)
                for frame in encoder.emit_thought(ev.text):
                    yield frame
            elif ev.kind == "text":
                emitted_texts.append(ev.text)
                for frame in encoder.emit_text(ev.text):
                    yield frame
            elif ev.kind == "tool_calls":
                finish_reason = "STOP"
                emitted_tools.extend(ev.tool_calls)
                if ev.usage is not None:
                    usage = ev.usage
                for frame in encoder.emit_tool_calls(ev.tool_calls):
                    yield frame
                break
            elif ev.kind == "done":
                finish_reason = map_acp_stop_reason_gemini(ev.stop_reason, has_tool_calls=False)
                if ev.usage is not None:
                    usage = ev.usage
                break
        done_emitted = True
        for frame in encoder.emit_done(finish_reason, usage):
            yield frame
        pending_tool_sid = None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if done_emitted:
            log.warning("Streaming Gemini failed while flushing terminal frames: %s", exc)
        elif emitted_texts or emitted_tools:
            log.warning(
                "Streaming Gemini interrupted after partial output (chars=%d); finalizing cleanly: %s",
                sum(len(t) for t in emitted_texts),
                exc,
            )
            fallback_reason = "STOP" if emitted_tools else "MAX_TOKENS"
            partial_usage = (
                usage
                if (emitted_tools and (usage.total_prompt_tokens > 0 or usage.total_completion_tokens > 0))
                else await sessions.get_partial_usage(
                    last_session_id,
                    canon,
                    emitted_text="".join(emitted_texts),
                    emitted_thought="".join(emitted_thoughts),
                    emitted_tool_calls=emitted_tools,
                )
            )
            done_emitted = True
            for frame in encoder.emit_done(fallback_reason, partial_usage):
                yield frame
        else:
            log.error("Streaming Gemini failed: %s", exc)
            is_429 = _is_rate_limit_acp_error(exc)
            is_timeout = isinstance(exc, AcpProcessError) and exc.code == 504
            code = 429 if is_429 else (504 if is_timeout else 502)
            status = "RESOURCE_EXHAUSTED" if is_429 else ("DEADLINE_EXCEEDED" if is_timeout else "UNAVAILABLE")
            err_msg = (
                _UPSTREAM_429_MESSAGE
                if is_429
                else ("ACP upstream timed out" if is_timeout else "ACP stream error")
            )
            for frame in encoder.emit_error_close(code, err_msg, status):
                yield frame
    finally:
        await _cleanup_stream_step(sessions, gen, next_task, scope_box, pending_tool_sid)
