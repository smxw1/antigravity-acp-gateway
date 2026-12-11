"""Web control panel static routes, AGW-compatible /auth/* login & OAuth callback APIs, and /panel/* management endpoints."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import math
import pathlib
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.requests import ClientDisconnect

from . import __version__
from .account_manager import AccountManager, mask_proxy_url
from .api_tokens import ApiTokenStore
from .config import GatewayConfig
from .log_buffer import InMemoryLogBuffer, redact_sensitive_text
from .login_flow import LoginFlowManager
from .panel_auth import PanelAuthManager, extract_panel_bearer
from .prompt_sanitizer import PromptSettingsStore
from .session_manager import SessionManager
from .session_policy import SessionPolicyStore
from .stats import StatsCollector

log = logging.getLogger("agw_acp.panel")

_STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
_ALLOWED_STATIC_FILES: Dict[str, str] = {
    "panel.css": "text/css; charset=utf-8",
    "panel.js": "application/javascript; charset=utf-8",
}
_MAX_PANEL_BODY_BYTES = 64 * 1024  # 64 KB cap for panel JSON control payloads
_MAX_PROMPT_SETTINGS_BODY_BYTES = 64 * 1024  # 64 KB cap for prompt cleanup settings payload


async def _read_panel_json(
    request: Request,
    *,
    max_bytes: int = _MAX_PANEL_BODY_BYTES,
) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
    raw_ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if raw_ct in ("application/x-www-form-urlencoded", "multipart/form-data", "text/plain"):
        return None, JSONResponse(status_code=415, content={"detail": "仅支持 application/json 请求体"})
    chunks = []
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                return None, JSONResponse(status_code=413, content={"detail": "请求体过大"})
            chunks.append(chunk)
    except ClientDisconnect:
        return None, JSONResponse(status_code=499, content={"detail": "客户端已断开连接"})
    raw = b"".join(chunks).strip()
    if not raw:
        return {}, None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception:
        return None, JSONResponse(status_code=400, content={"detail": "无效的 JSON 请求体"})
    if not isinstance(parsed, dict):
        return None, JSONResponse(status_code=400, content={"detail": "请求体必须是 JSON 对象"})
    return parsed, None


def _render_callback_html(*, ok: bool, title: str, detail: str, account_id: str = "", email: str = "") -> HTMLResponse:
    safe_title = html.escape(title, quote=True)
    safe_detail = html.escape(detail, quote=True)
    safe_acct = html.escape(account_id, quote=True)
    safe_email = html.escape(email, quote=True)
    badge_bg = "#ecfdf5" if ok else "#fef2f2"
    badge_fg = "#047857" if ok else "#b91c1c"
    badge_border = "#a7f3d0" if ok else "#fecaca"
    badge_text = "授权成功" if ok else "授权未完成"
    meta_rows = ""
    if safe_acct:
        meta_rows += f"<div class='meta-row'><span>账号槽位</span><code>{safe_acct}</code></div>"
    if safe_email:
        meta_rows += f"<div class='meta-row'><span>Google 账号</span><code>{safe_email}</code></div>"
    body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title} - AGW ACP Gateway</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif; background:#f4f7fb; color:#0f172a; min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px; }}
  .card {{ background:#ffffff; border:1px solid rgba(15,23,42,0.1); border-radius:16px; box-shadow:0 12px 32px rgba(15,23,42,0.08); max-width:480px; width:100%; padding:28px; }}
  .badge {{ display:inline-block; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600; background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_border}; margin-bottom:14px; }}
  h1 {{ margin:0 0 10px; font-size:20px; line-height:1.35; }}
  p {{ margin:0 0 16px; color:#334155; font-size:14px; line-height:1.6; }}
  .meta {{ background:#f8fafd; border:1px solid rgba(15,23,42,0.08); border-radius:10px; padding:12px 14px; margin-bottom:16px; }}
  .meta-row {{ display:flex; justify-content:space-between; gap:12px; font-size:13px; padding:4px 0; }}
  .meta-row span {{ color:#64748b; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; color:#0f172a; }}
  .hint {{ font-size:12.5px; color:#64748b; }}
</style>
</head>
<body>
  <div class="card">
    <div class="badge">{badge_text}</div>
    <h1>{safe_title}</h1>
    <p>{safe_detail}</p>
    {f"<div class='meta'>{meta_rows}</div>" if meta_rows else ""}
    <div class="hint">您可以直接关闭此标签页，返回 AGW ACP 控制面板查看账号状态。</div>
  </div>
</body>
</html>"""
    return HTMLResponse(
        content=body,
        status_code=200 if ok else 400,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        },
    )


def build_panel_router(
    *,
    config: GatewayConfig,
    panel_auth: PanelAuthManager,
    account_manager: AccountManager,
    login_flows: LoginFlowManager,
    sessions: SessionManager,
    log_buffer: InMemoryLogBuffer,
    stats_collector: Optional[StatsCollector] = None,
    prompt_settings: Optional[PromptSettingsStore] = None,
    session_policy: Optional[SessionPolicyStore] = None,
    api_tokens: Optional[ApiTokenStore] = None,
) -> APIRouter:
    router = APIRouter()
    eff_prompt_settings = prompt_settings or sessions.prompt_settings
    eff_session_policy = session_policy or sessions.session_policy
    eff_api_tokens = api_tokens or ApiTokenStore(
        master_api_key=config.api_key,
        panel_password=config.effective_panel_password,
        allow_anonymous=panel_auth.is_loopback,
        file_path=None,
    )

    # ------------------------------------------------------------------
    # Web Control Panel Frontend
    # ------------------------------------------------------------------
    @router.get("/", response_class=HTMLResponse, include_in_schema=False)
    @router.get("/panel", response_class=HTMLResponse, include_in_schema=False)
    async def serve_panel() -> Response:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            return JSONResponse(status_code=500, content={"detail": "Panel static assets missing"})
        return HTMLResponse(
            content=index_path.read_text(encoding="utf-8"),
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    @router.get("/static/{filename}", include_in_schema=False)
    async def serve_static(filename: str) -> Response:
        media_type = _ALLOWED_STATIC_FILES.get(filename)
        if media_type is None:
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        asset = _STATIC_DIR / filename
        if not asset.is_file():
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return Response(
            content=asset.read_bytes(),
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff"},
        )

    # ------------------------------------------------------------------
    # Panel Session Authentication (/auth/session, /auth/login, /auth/logout)
    # ------------------------------------------------------------------
    @router.get("/auth/session")
    async def auth_session_status(request: Request) -> JSONResponse:
        presented = extract_panel_bearer(request)
        if panel_auth.disabled_unconfigured:
            authenticated = False
        elif not panel_auth.auth_required:
            authenticated = True
        else:
            authenticated, rate_err = panel_auth.authenticate_presented(request, presented)
            if rate_err is not None:
                return rate_err
        return JSONResponse(
            {
                "authenticated": authenticated,
                "auth_required": panel_auth.auth_required,
                "panel_disabled_unconfigured": panel_auth.disabled_unconfigured,
                "is_loopback": panel_auth.is_loopback,
                "version": __version__,
            }
        )

    @router.post("/auth/login")
    async def auth_login(request: Request) -> JSONResponse:
        if panel_auth.disabled_unconfigured:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        "控制面板在非回环监听模式下默认锁定：请先配置 ACP_PANEL_PASSWORD 或 ACP_API_KEY。"
                    )
                },
            )
        rate_err = panel_auth.check_rate_limit(request)
        if rate_err is not None:
            return rate_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        password = str(body.get("password") or "")
        if not panel_auth.auth_required:
            token, ttl = panel_auth.issue_session()
            return JSONResponse({"token": token, "expires_in": ttl, "message": "本地免密模式登录成功"})
        if panel_auth.verify_password(password):
            panel_auth.clear_failures(request)
            token, ttl = panel_auth.issue_session()
            return JSONResponse({"token": token, "expires_in": ttl, "message": "登录成功"})
        panel_auth.record_failure(request)
        return JSONResponse(status_code=401, content={"detail": "密码错误"})

    @router.post("/auth/logout")
    async def auth_logout(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        panel_auth.revoke_session(extract_panel_bearer(request))
        return JSONResponse({"message": "已退出登录"})

    # ------------------------------------------------------------------
    # Convenient Account OAuth Login & Callback APIs (AGW-style /auth/* + /panel/accounts/login/*)
    # ------------------------------------------------------------------
    async def _handle_login_start(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        raw_acct = body.get("account_id")
        account_id = str(raw_acct).strip() if isinstance(raw_acct, str) and raw_acct.strip() else None
        label = str(body.get("label") or "").strip()
        raw_proxy = body.get("proxy_url")
        proxy_url = str(raw_proxy).strip() if isinstance(raw_proxy, str) else None
        raw_default = body.get("use_default_slot", False)
        use_default_slot = raw_default if isinstance(raw_default, bool) else False

        try:
            result = await login_flows.start_login(
                account_id=account_id,
                label=label,
                proxy_url=proxy_url,
                use_default_slot=use_default_slot,
            )
            return JSONResponse(result)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to prepare workspace or persist registry for login flow: %s", exc)
            return JSONResponse(status_code=503, content={"detail": "账号目录准备或配置落盘失败，请检查磁盘空间与权限"})
        except Exception as exc:
            err_msg = redact_sensitive_text(str(exc))[:300]
            log.error("Failed to start ACP OAuth login flow: %s", err_msg)
            return JSONResponse(status_code=500, content={"detail": err_msg})

    @router.post("/auth/start")
    @router.post("/panel/accounts/login/start")
    async def login_start(request: Request) -> JSONResponse:
        return await _handle_login_start(request)

    async def _handle_callback_url(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        callback_input = str(body.get("callback_url") or body.get("code") or "").strip()
        raw_fid = body.get("flow_id")
        flow_id = str(raw_fid).strip() if isinstance(raw_fid, str) and raw_fid.strip() else None
        raw_state = body.get("state")
        state = str(raw_state).strip() if isinstance(raw_state, str) and raw_state.strip() else None

        try:
            result = await login_flows.submit_callback(
                callback_input=callback_input,
                flow_id=flow_id,
                state=state,
                allow_single_active_fallback=True,
            )
            return JSONResponse(result)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc.args[0] if exc.args else exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to prepare workspace or persist registry for login flow: %s", exc)
            return JSONResponse(status_code=503, content={"detail": "账号目录准备或配置落盘失败，请检查磁盘空间与权限"})
        except Exception as exc:
            log.error("Failed to process OAuth callback submission: %s", redact_sensitive_text(str(exc)))
            return JSONResponse(status_code=500, content={"detail": "处理 OAuth 回调失败，请查看服务端日志"})

    @router.post("/auth/callback-url")
    @router.post("/panel/accounts/login/callback-url")
    async def login_callback_url(request: Request) -> JSONResponse:
        return await _handle_callback_url(request)

    @router.post("/auth/callback")
    async def login_wait_callback(request: Request) -> JSONResponse:
        """AGW-compatible polling/wait endpoint for an active login flow."""
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        raw_fid = body.get("flow_id")
        flow_id = str(raw_fid).strip() if isinstance(raw_fid, str) and raw_fid.strip() else None
        raw_state = body.get("state")
        state = str(raw_state).strip() if isinstance(raw_state, str) and raw_state.strip() else None
        try:
            timeout = float(body.get("timeout", 15.0))
            if not math.isfinite(timeout):
                timeout = 15.0
        except (TypeError, ValueError):
            timeout = 15.0
        try:
            res = await login_flows.wait_for_completion(flow_id=flow_id, state=state, timeout=timeout)
            return JSONResponse(res, status_code=200 if res.get("success") else 202)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc.args[0] if exc.args else exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @router.get("/auth/callback", response_class=HTMLResponse)
    @router.get("/panel/accounts/login/callback", response_class=HTMLResponse)
    async def login_browser_callback(request: Request) -> HTMLResponse:
        """Direct browser OAuth callback endpoint authenticated strictly by active high-entropy state."""
        qp = request.query_params
        state = (qp.get("state") or "").strip()
        code = (qp.get("code") or "").strip()
        oauth_err = (qp.get("error") or "").strip()[:120]
        err_desc = (qp.get("error_description") or "").strip()[:240]

        if not state:
            return _render_callback_html(
                ok=False,
                title="缺少 OAuth state 参数",
                detail="回调链接不包含有效的 state 标识，无法匹配正在进行的登录会话。请返回控制面板重新发起登录。",
            )

        if oauth_err:
            raw_cb = f"http://localhost/auth/callback?{urlencode({'error': oauth_err, 'error_description': err_desc, 'state': state})}"
            try:
                await login_flows.submit_callback(
                    callback_input=raw_cb,
                    state=state,
                    allow_single_active_fallback=False,
                    reject_if_completed=True,
                )
            except Exception:
                pass
            return _render_callback_html(
                ok=False,
                title="Google 授权被拒绝或失败",
                detail=f"上游返回错误：{oauth_err}" + (f" ({err_desc})" if err_desc else ""),
            )

        if not code:
            return _render_callback_html(
                ok=False,
                title="缺少授权码 (code)",
                detail="回调参数中未包含 code，请返回控制面板重新发起 Google 授权。",
            )

        synthetic_url = f"http://localhost/auth/callback?{urlencode({'code': code, 'state': state})}"
        try:
            res = await login_flows.submit_callback(
                callback_input=synthetic_url,
                state=state,
                allow_single_active_fallback=False,
                reject_if_completed=True,
            )
            return _render_callback_html(
                ok=True,
                title="Google 账号登录成功",
                detail="凭据已通过官方 agy acp --login 隔离落盘，网关已自动刷新该账号槽位。",
                account_id=str(res.get("account_id") or ""),
                email=str(res.get("email") or ""),
            )
        except KeyError:
            return _render_callback_html(
                ok=False,
                title="登录会话不存在或已过期",
                detail="未找到与此 state 匹配的进行中登录流程（可能已完成、已取消或已超时）。",
            )
        except ValueError as exc:
            return _render_callback_html(
                ok=False,
                title="授权换取失败",
                detail=str(exc),
            )
        except Exception as exc:
            log.error("Unexpected error on GET /auth/callback: %s", redact_sensitive_text(str(exc)))
            return _render_callback_html(
                ok=False,
                title="回调处理异常",
                detail="服务端处理回调时发生错误，请查看控制台实时日志。",
            )

    @router.get("/auth/status/{flow_id}")
    @router.get("/panel/accounts/login/status/{flow_id}")
    async def login_flow_status(flow_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            return JSONResponse(await login_flows.get_flow_status(flow_id))
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"登录流程不存在: {flow_id}"})

    @router.get("/panel/accounts/login/flows")
    async def login_flow_list(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse({"flows": await login_flows.list_flows()})

    @router.post("/panel/accounts/login/cancel/{flow_id}")
    async def login_flow_cancel(flow_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            return JSONResponse(await login_flows.cancel_flow(flow_id))
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"登录流程不存在: {flow_id}"})

    # ------------------------------------------------------------------
    # Panel Overview, Multi-Account Management, Models & Logs
    # ------------------------------------------------------------------
    @router.get("/panel/overview")
    async def panel_overview(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        flows = await login_flows.list_flows()
        active_flows = sum(1 for f in flows if f["status"] in ("starting", "awaiting_callback", "exchanging"))
        ps = eff_prompt_settings.get()
        sp = eff_session_policy.get()
        return JSONResponse(
            {
                "version": __version__,
                "accounts": account_manager.status_snapshot(),
                "sessions": sessions.stats_snapshot(),
                "active_login_flows": active_flows,
                "runtime": {
                    "host": config.host,
                    "port": config.port,
                    "api_key_configured": bool(config.api_key),
                    "panel_password_configured": bool(config.effective_panel_password),
                    "default_model": config.default_model,
                    "default_thought_level": config.default_thought_level,
                    "always_stream_usage": config.always_stream_usage,
                    "session_profile": sp.profile,
                    "session_reuse": sp.session_reuse,
                    "account_sticky_mode": sp.account_sticky_mode,
                    "account_sticky_ttl": sp.account_sticky_ttl,
                    "resume_session_ttl": sp.resume_session_ttl,
                    "max_idle_sessions": sp.max_idle_sessions,
                    "min_available_memory_mib": sp.min_available_memory_mib,
                    "allow_thought_inplace_switch": sp.allow_thought_inplace_switch,
                    "persist_session_index": sp.persist_session_index,
                    "retire_on_compaction": sp.retire_on_compaction,
                    "waf_rewrite_enabled": ps.waf_rewrite_enabled,
                    "client_identity_mode": ps.client_identity_mode,
                    "sanitize_tools_description": ps.sanitize_tools_description,
                    "api_tokens_count": len(eff_api_tokens.list_public()),
                    "quota_api_url": mask_proxy_url(config.quota_api_url),
                    "isolated_home": config.isolated_home,
                    "force_file_token_storage": config.force_file_token_storage,
                    "disable_dbus": config.disable_dbus,
                    "global_proxy_masked": mask_proxy_url(config.proxy_url),
                    "max_sessions": config.max_sessions,
                    "idle_session_ttl": sp.idle_session_ttl,
                    "tool_wait_timeout": sp.tool_wait_timeout,
                    "system_prompt_mode": config.system_prompt_mode,
                },
            }
        )

    @router.get("/panel/prompt-settings")
    async def panel_get_prompt_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse(eff_prompt_settings.describe())

    @router.put("/panel/prompt-settings")
    async def panel_update_prompt_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request, max_bytes=_MAX_PROMPT_SETTINGS_BODY_BYTES)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        try:
            await asyncio.to_thread(eff_prompt_settings.update, body)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to persist prompt_settings.json: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "保存提示词清理配置失败"})
        return JSONResponse(eff_prompt_settings.describe())

    @router.post("/panel/prompt-settings/reset")
    async def panel_reset_prompt_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            await asyncio.to_thread(eff_prompt_settings.reset)
        except OSError as exc:
            log.error("Failed to remove prompt_settings.json on reset: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "重置提示词清理配置失败"})
        return JSONResponse(eff_prompt_settings.describe())

    @router.get("/panel/session-settings")
    async def panel_get_session_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse({**eff_session_policy.describe(), "sessions": sessions.stats_snapshot()})

    @router.put("/panel/session-settings")
    async def panel_update_session_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request, max_bytes=16 * 1024)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        patch = dict(body)
        raw_flush = patch.pop("flush_idle", False)
        if not isinstance(raw_flush, bool):
            return JSONResponse(status_code=400, content={"detail": "字段 flush_idle 必须是布尔值"})
        try:
            await asyncio.to_thread(eff_session_policy.update, patch)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to persist session_settings.json: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "保存会话缓存策略失败"})
        flushed: Optional[Dict[str, int]] = None
        if raw_flush:
            flushed = await sessions.flush_idle_sessions()
        resp_body: Dict[str, Any] = {**eff_session_policy.describe(), "sessions": sessions.stats_snapshot()}
        if flushed is not None:
            resp_body["flushed"] = flushed
        return JSONResponse(resp_body)

    @router.post("/panel/session-settings/reset")
    async def panel_reset_session_settings(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            await asyncio.to_thread(eff_session_policy.reset)
        except OSError as exc:
            log.error("Failed to remove session_settings.json on reset: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "重置会话缓存策略失败"})
        return JSONResponse({**eff_session_policy.describe(), "sessions": sessions.stats_snapshot()})

    @router.post("/panel/sessions/flush-idle")
    async def panel_flush_idle_sessions(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request, max_bytes=4 * 1024)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        include_resumable = body.get("include_resumable", False)
        include_sticky = body.get("include_sticky", False)
        if not isinstance(include_resumable, bool) or not isinstance(include_sticky, bool):
            return JSONResponse(status_code=400, content={"detail": "include_resumable 和 include_sticky 必须是布尔值"})
        res = await sessions.flush_idle_sessions(
            include_resumable=include_resumable,
            include_sticky=include_sticky,
        )
        return JSONResponse({"flushed": res, "sessions": sessions.stats_snapshot()})

    @router.get("/panel/tokens")
    async def panel_list_api_tokens(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse(
            {
                "tokens": eff_api_tokens.list_public(),
                "master_key_configured": bool(config.api_key),
            },
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/panel/tokens")
    async def panel_create_api_token(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        try:
            token_pub, raw_key = await asyncio.to_thread(
                eff_api_tokens.create_token,
                name=body.get("name", ""),
                custom_key=body.get("custom_key", ""),
                enabled=body.get("enabled", True),
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to persist api_tokens.json: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "保存 API 令牌失败"})
        return JSONResponse(
            {"token": token_pub, "raw_key": raw_key},
            status_code=201,
            headers={"Cache-Control": "no-store"},
        )

    @router.patch("/panel/tokens/{token_id}")
    async def panel_update_api_token(token_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        try:
            updated = await asyncio.to_thread(eff_api_tokens.update_token, token_id, body)
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"令牌不存在: {token_id}"})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except OSError as exc:
            log.error("Failed to update api_tokens.json: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "更新 API 令牌失败"})
        return JSONResponse({"token": updated}, headers={"Cache-Control": "no-store"})

    @router.post("/panel/tokens/{token_id}/reveal")
    async def panel_reveal_api_token(token_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            raw_key = eff_api_tokens.reveal_key(token_id)
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"令牌不存在: {token_id}"})
        return JSONResponse(
            {"token_id": token_id, "key": raw_key},
            headers={"Cache-Control": "no-store"},
        )

    @router.delete("/panel/tokens/{token_id}")
    async def panel_delete_api_token(token_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            res = await asyncio.to_thread(eff_api_tokens.delete_token, token_id)
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"令牌不存在: {token_id}"})
        except OSError as exc:
            log.error("Failed to delete from api_tokens.json: %s", exc)
            return JSONResponse(status_code=500, content={"detail": "删除 API 令牌失败"})
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @router.get("/panel/accounts")
    async def panel_list_accounts(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse(
            {
                "accounts": await account_manager.list_accounts(),
                "summary": account_manager.status_snapshot(),
            }
        )

    def _normalize_batch_ids(raw_ids: Any) -> tuple[Optional[list[str]], Optional[JSONResponse]]:
        if not isinstance(raw_ids, list):
            return None, JSONResponse(status_code=400, content={"detail": "字段 account_ids 必须为数组"})
        if len(raw_ids) > 100:
            return None, JSONResponse(status_code=400, content={"detail": "批量操作单次最多 100 个账号"})
        deduped: list[str] = []
        seen: set[str] = set()
        for item in raw_ids:
            cleaned = str(item).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        return deduped, None

    @router.post("/panel/accounts/quota/refresh-all")
    async def panel_refresh_all_quotas(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None:
            return err
        raw_ids = body.get("account_ids") if isinstance(body, dict) else None
        account_ids = None
        if raw_ids is not None:
            account_ids, id_err = _normalize_batch_ids(raw_ids)
            if id_err is not None:
                return id_err
        force = bool(body.get("force", False)) if isinstance(body, dict) else False
        try:
            res = await account_manager.refresh_all_quotas(account_ids=account_ids, force=force)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @router.post("/panel/accounts/batch/toggle")
    async def panel_batch_toggle_accounts(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        enabled = body.get("enabled")
        if not isinstance(enabled, bool):
            return JSONResponse(status_code=400, content={"detail": "字段 enabled 必须为布尔值"})
        account_ids, id_err = _normalize_batch_ids(body.get("account_ids"))
        if id_err is not None or account_ids is None:
            return id_err  # type: ignore[return-value]
        if not enabled:
            for aid in account_ids:
                await login_flows.cancel_flows_for_account(aid)
        try:
            res = await account_manager.batch_toggle_accounts(account_ids, enabled)
            return JSONResponse(res)
        except OSError as exc:
            log.error("Failed to persist registry in batch_toggle_accounts: %s", exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/batch/delete")
    async def panel_batch_delete_accounts(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        account_ids, id_err = _normalize_batch_ids(body.get("account_ids"))
        if id_err is not None or account_ids is None:
            return id_err  # type: ignore[return-value]
        for aid in account_ids:
            await login_flows.cancel_flows_for_account(aid)
        try:
            res = await account_manager.batch_delete_accounts(account_ids)
            return JSONResponse(res)
        except OSError as exc:
            log.error("Failed to persist registry in batch_delete_accounts: %s", exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/{account_id}/toggle")
    async def panel_toggle_account(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        if "enabled" not in body or not isinstance(body["enabled"], bool):
            return JSONResponse(status_code=400, content={"detail": "字段 enabled 必须为布尔值"})
        try:
            if not body["enabled"]:
                await login_flows.cancel_flows_for_account(account_id)
            rec = await account_manager.set_enabled(account_id, body["enabled"])
            return JSONResponse({"account": rec})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.patch("/panel/accounts/{account_id}")
    async def panel_update_account(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        label = str(body["label"]) if "label" in body and body["label"] is not None else None
        proxy_url = str(body["proxy_url"]) if "proxy_url" in body and body["proxy_url"] is not None else None
        try:
            rec = await account_manager.update_account(account_id, label=label, proxy_url=proxy_url)
            return JSONResponse({"account": rec})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    # ------------------------------------------------------------------
    # AGW-Style Call Statistics & Account Consumption (/panel/stats*)
    # ------------------------------------------------------------------
    @router.get("/panel/stats")
    async def panel_stats(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        payload = stats_collector.snapshot() if stats_collector is not None else {
            "date": "",
            "date_display": "",
            "total": 0,
            "success": 0,
            "errors": 0,
            "success_rate": 100.0,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "quota_units": 0.0,
            "unit_scale": 100.0,
            "hourly_24h": [],
            "models": [],
        }
        payload["quota_health"] = await account_manager.quota_health_distribution()
        return JSONResponse(payload)

    @router.get("/panel/stats/accounts")
    async def panel_stats_accounts(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        scope = request.query_params.get("scope") or "today"
        protocol = request.query_params.get("protocol") or "all"
        if stats_collector is None:
            return JSONResponse(
                {
                    "scope": scope,
                    "protocol": protocol,
                    "unit_scale": 100.0,
                    "summary": {
                        "active_accounts": 0,
                        "total_requests": 0,
                        "total_errors": 0,
                        "total_quota_units": 0.0,
                        "total_cost_usd": 0.0,
                        "total_tokens": 0,
                        "input_tokens": 0,
                        "cached_tokens": 0,
                        "output_tokens": 0,
                        "thought_tokens": 0,
                    },
                    "accounts": [],
                }
            )
        return JSONResponse(stats_collector.account_consumption(scope=scope, protocol=protocol))

    @router.post("/panel/stats/accounts/reset")
    async def panel_stats_accounts_reset(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        scope = str(body.get("scope") or "today")
        protocol = str(body.get("protocol") or "all")
        if stats_collector is None:
            return JSONResponse({"cleared": True, "scope": scope, "protocol": protocol, "removed": 0})
        return JSONResponse(
            await asyncio.to_thread(stats_collector.reset_account_consumption, scope=scope, protocol=protocol)
        )

    @router.post("/panel/stats/recalculate")
    async def panel_stats_recalculate(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        if stats_collector is None:
            return JSONResponse(
                {
                    "recalculated": True,
                    "old_today_cost_usd": 0.0,
                    "new_today_cost_usd": 0.0,
                    "old_total_cost_usd": 0.0,
                    "new_total_cost_usd": 0.0,
                    "updated_models": 0,
                    "updated_accounts": 0,
                }
            )
        return JSONResponse(await asyncio.to_thread(stats_collector.recalculate_costs))

    @router.get("/panel/accounts/{account_id}/quota")
    async def panel_get_account_quota(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        refresh = (request.query_params.get("refresh") or "").strip().lower() in ("1", "true", "yes")
        force = (request.query_params.get("force") or "").strip().lower() in ("1", "true", "yes")
        try:
            if refresh:
                res = await account_manager.query_account_quota(account_id, force=force)
                return JSONResponse(res, status_code=200 if res.get("success") else 502)
            res = await account_manager.get_cached_quota(account_id)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/{account_id}/quota")
    async def panel_query_account_quota(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        force = (request.query_params.get("force") or "").strip().lower() in ("1", "true", "yes")
        try:
            res = await account_manager.query_account_quota(account_id, force=force)
            return JSONResponse(res, status_code=200 if res.get("success") else 502)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/{account_id}/probe")
    async def panel_probe_account(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            res = await account_manager.probe_account(account_id)
            return JSONResponse(res, status_code=200 if res.get("success") else 502)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/{account_id}/test-message")
    async def panel_test_account_message(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        body, err = await _read_panel_json(request)
        if err is not None or body is None:
            return err  # type: ignore[return-value]
        raw_model = body.get("model")
        model = str(raw_model).strip() if isinstance(raw_model, str) else ""
        raw_message = body.get("message")
        message = str(raw_message) if isinstance(raw_message, str) else ""
        raw_timeout = body.get("timeout", 45.0)
        if isinstance(raw_timeout, bool):
            timeout_val = 45.0
        else:
            try:
                timeout_val = float(raw_timeout)
                if not math.isfinite(timeout_val):
                    timeout_val = 45.0
            except (TypeError, ValueError, OverflowError):
                timeout_val = 45.0
        try:
            res = await account_manager.test_account_message(
                account_id,
                model=model,
                message=message,
                timeout=timeout_val,
            )
            return JSONResponse(res, status_code=200 if res.get("success") else 502)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.post("/panel/accounts/{account_id}/restart")
    async def panel_restart_account(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            res = await account_manager.restart_account_pool(account_id)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.delete("/panel/accounts/{account_id}")
    async def panel_delete_account(account_id: str, request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            await login_flows.cancel_flows_for_account(account_id)
            res = await account_manager.delete_account(account_id)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except KeyError:
            return JSONResponse(status_code=404, content={"detail": f"账号不存在: {account_id}"})
        except OSError as exc:
            log.error("Failed to persist registry for account %s: %s", account_id, exc)
            return JSONResponse(status_code=503, content={"detail": "账号配置写入磁盘失败，请检查磁盘空间与权限"})

    @router.get("/panel/models")
    async def panel_models(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        refresh = (request.query_params.get("refresh") or "").strip().lower() in ("1", "true", "yes")
        try:
            raw_models = await sessions.list_models(force_refresh=refresh)
            return JSONResponse({"models": raw_models, "count": len(raw_models)})
        except Exception as exc:
            return JSONResponse(
                status_code=502,
                content={"detail": f"拉取模型列表失败: {redact_sensitive_text(str(exc))[:300]}"},
            )

    @router.get("/panel/logs")
    async def panel_logs(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        level = request.query_params.get("level") or "ALL"
        try:
            limit = int(request.query_params.get("limit") or 200)
        except ValueError:
            limit = 200
        return JSONResponse({"items": log_buffer.snapshot(level=level, limit=limit)})

    @router.post("/panel/logs/clear")
    async def panel_clear_logs(request: Request) -> JSONResponse:
        auth_err = panel_auth.require_auth(request)
        if auth_err is not None:
            return auth_err
        log_buffer.clear()
        return JSONResponse({"cleared": True})

    return router
