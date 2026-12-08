"""Offline tests for AGW-style Web Control Panel, convenient OAuth login/callbacks, multi-account pool, and P0 regressions."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
from urllib.parse import parse_qs, urlsplit

import httpx

from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.translators import ToolDef, ToolNameMapper
from agw_acp.virtual_mcp import VirtualMCPServer

MOCK_AGY = pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py"


def _run(coro):
    return asyncio.run(coro)


def _make_panel_config(tmp_path: pathlib.Path, **overrides) -> GatewayConfig:
    base = dict(
        host="127.0.0.1",
        api_key="gw-api-key-secret",
        panel_password="panel-admin-secret",
        agy_command=(sys.executable, str(MOCK_AGY)),
        agy_acp_subcommand=(),
        data_dir=tmp_path / "data",
        isolated_home=True,
        force_file_token_storage=True,
        idle_session_ttl=60.0,
        tool_wait_timeout=10.0,
        turn_timeout=20.0,
        init_timeout=15.0,
        login_start_timeout=10.0,
        login_flow_ttl=60.0,
        login_exchange_timeout=15.0,
    )
    base.update(overrides)
    return GatewayConfig(**base)


def test_panel_auth_bruteforce_logout_and_unconfigured_nonloopback_lockout(tmp_path):
    """Verify non-loopback fail-closed lockout, rate-limiting on /auth/login, opaque session tokens, and static routes."""

    async def _scenario():
        # 1) Non-loopback without API key or panel password must fail closed (503).
        locked_cfg = _make_panel_config(tmp_path / "locked", host="0.0.0.0", api_key="", panel_password="")
        locked_app = create_app(locked_cfg)
        async with locked_app.router.lifespan_context(locked_app):
            transport = httpx.ASGITransport(app=locked_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                rs = await client.get("/auth/session")
                assert rs.status_code == 200
                assert rs.json()["panel_disabled_unconfigured"] is True
                assert rs.json()["authenticated"] is False

                r_login = await client.post("/auth/login", json={"password": ""})
                assert r_login.status_code == 503
                r_ov = await client.get("/panel/overview")
                assert r_ov.status_code == 503

        # 2) Configured password: static assets, brute-force 429 lockout, valid login -> opaque token -> logout revoke.
        cfg = _make_panel_config(tmp_path / "ok")
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r_html = await client.get("/")
                assert r_html.status_code == 200
                assert "AGW ACP 控制台" in r_html.text

                r_css = await client.get("/static/panel.css")
                assert r_css.status_code == 200 and "--bg-canvas: #f4f7fb" in r_css.text

                r_js = await client.get("/static/panel.js")
                assert r_js.status_code == 200 and "agw_acp_theme_v1" in r_js.text

                r_trav = await client.get("/static/..%2Fconfig.py")
                assert r_trav.status_code == 404

                # Unauthenticated panel access denied
                assert (await client.get("/panel/overview")).status_code == 401

                # Direct plaintext password rejected by default (must use /auth/login session token)
                assert (
                    await client.get("/panel/overview", headers={"Authorization": "Bearer panel-admin-secret"})
                ).status_code == 401

                # 5 failed logins -> 6th returns 429 with Retry-After
                for _ in range(5):
                    bad = await client.post("/auth/login", json={"password": "wrong"})
                    assert bad.status_code == 401
                locked = await client.post("/auth/login", json={"password": "panel-admin-secret"})
                assert locked.status_code == 429
                assert "retry-after" in {k.lower() for k in locked.headers}

                # Clear lockout for test continuity and login with real password
                app.state.panel_auth._failures.clear()
                ok = await client.post("/auth/login", json={"password": "panel-admin-secret"})
                assert ok.status_code == 200
                token = ok.json()["token"]
                assert token and token != "panel-admin-secret" and len(token) >= 32

                hdr = {"Authorization": f"Bearer {token}"}
                ov = await client.get("/panel/overview", headers=hdr)
                assert ov.status_code == 200
                assert ov.json()["runtime"]["api_key_configured"] is True

                # Logout revokes session token immediately
                lo = await client.post("/auth/logout", headers=hdr)
                assert lo.status_code == 200
                assert (await client.get("/panel/overview", headers=hdr)).status_code == 401

    _run(_scenario())


def test_convenient_login_flows_callback_url_browser_get_and_loopback_relay(tmp_path, monkeypatch):
    """End-to-end offline tests for /auth/start, /auth/callback-url (URL + raw code), GET /auth/callback, and loopback relay."""

    async def _scenario():
        cfg = _make_panel_config(tmp_path)
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tok = (await client.post("/auth/login", json={"password": "panel-admin-secret"})).json()["token"]
                hdr = {"Authorization": f"Bearer {tok}"}

                # Path A: /auth/start -> paste full callback URL via /auth/callback-url
                s1 = await client.post(
                    "/auth/start",
                    headers=hdr,
                    json={
                        "account_id": "acct-alpha",
                        "label": "Alpha Account",
                        "proxy_url": "http://proxyuser:proxypass@127.0.0.1:18080",
                    },
                )
                assert s1.status_code == 200, s1.text
                f1 = s1.json()
                assert f1["account_id"] == "acct-alpha"
                assert f1["auth_url"].startswith("https://accounts.google.com/o/oauth2/v2/auth?")
                assert f1["oauth_mode"] == "loopback"
                st1 = f1["state"]
                redir1 = f1["agy_redirect_uri"]

                # Mismatched state must be rejected cleanly
                bad_st = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={"flow_id": f1["flow_id"], "callback_url": f"{redir1}?code=GOOD_ALPHA&state=wrong_state"},
                )
                assert bad_st.status_code == 400

                # Valid full callback URL completes login and writes isolated token file
                cb1 = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={"flow_id": f1["flow_id"], "callback_url": f"{redir1}?code=GOOD_ALPHA&state={st1}"},
                )
                assert cb1.status_code == 200, cb1.text
                d1 = cb1.json()
                assert d1["success"] is True and d1["status"] == "completed"
                assert d1["email"] == "goodalpha@example.test"

                tok_file = tmp_path / "data" / "accounts" / "acct-alpha" / "home" / ".config" / "mock_oauth_token.json"
                assert tok_file.is_file()
                meta = json.loads(tok_file.read_text(encoding="utf-8"))
                assert meta["force_file"] == "1"
                assert meta["api_key_leaked"] is False
                assert meta["panel_pwd_leaked"] is False
                assert meta["https_proxy"] == "http://proxyuser:proxypass@127.0.0.1:18080"

                # Path B: /auth/start -> paste raw authorization code (no URL wrapper)
                s2 = await client.post(
                    "/auth/start",
                    headers=hdr,
                    json={"account_id": "acct-beta", "label": "Beta Raw Code"},
                )
                assert s2.status_code == 200
                f2 = s2.json()
                cb2 = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={"flow_id": f2["flow_id"], "code": "RAWCODEBETA99"},
                )
                assert cb2.status_code == 200, cb2.text
                assert cb2.json()["email"] == "rawcodebeta99@example.test"

                # Path C: Browser GET /auth/callback?code=...&state=... (unauthenticated redirect authenticated by state)
                s3 = await client.post("/auth/start", headers=hdr, json={"account_id": "acct-gamma"})
                assert s3.status_code == 200
                f3 = s3.json()
                # Missing state -> 400 escaped HTML
                bad_get = await client.get("/auth/callback?code=X")
                assert bad_get.status_code == 400
                assert "default-src 'none'" in bad_get.headers.get("content-security-policy", "")

                # Valid GET callback completes login and POST /auth/callback returns completed immediately
                ok_get = await client.get(f"/auth/callback?code=GETGAMMA77&state={f3['state']}")
                assert ok_get.status_code == 200
                assert "getgamma77@example.test" in ok_get.text
                wait3 = await client.post("/auth/callback", headers=hdr, json={"flow_id": f3["flow_id"], "timeout": 2})
                assert wait3.status_code == 200 and wait3.json()["status"] == "completed"

                # Path D: Loopback HTTP relay fallback when child ignores stdin (MOCK_LOGIN_MODE=loopback_only)
                monkeypatch.setenv("MOCK_LOGIN_MODE", "loopback_only")
                s4 = await client.post("/auth/start", headers=hdr, json={"account_id": "acct-relay"})
                assert s4.status_code == 200
                f4 = s4.json()
                cb4 = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={
                        "flow_id": f4["flow_id"],
                        "callback_url": f"{f4['agy_redirect_uri']}?code=RELAYDELTA88&state={f4['state']}",
                    },
                )
                assert cb4.status_code == 200, cb4.text
                assert cb4.json()["email"] == "relaydelta88@example.test"
                monkeypatch.delenv("MOCK_LOGIN_MODE", raising=False)

                # Path E: Cancel active flow cleanly + bad code failure
                s5 = await client.post("/auth/start", headers=hdr, json={"account_id": "acct-cancel"})
                f5 = s5.json()
                canc = await client.post(f"/panel/accounts/login/cancel/{f5['flow_id']}", headers=hdr)
                assert canc.status_code == 200 and canc.json()["status"] == "cancelled"

                s6 = await client.post("/auth/start", headers=hdr, json={"account_id": "acct-bad"})
                f6 = s6.json()
                fail_cb = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={"flow_id": f6["flow_id"], "code": "BAD_CODE"},
                )
                assert fail_cb.status_code == 400

    _run(_scenario())


def test_multi_account_round_robin_routing_management_and_log_redaction(tmp_path):
    """Verify multi-account round-robin dispatch, proxy masking, probe/toggle/edit/delete, and log secret redaction."""

    async def _scenario():
        cfg = _make_panel_config(tmp_path)
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tok = (await client.post("/auth/login", json={"password": "panel-admin-secret"})).json()["token"]
                panel_hdr = {"Authorization": f"Bearer {tok}"}
                api_hdr = {"Authorization": "Bearer gw-api-key-secret"}

                # Login two isolated accounts
                for acct_id, proxy, code in [
                    ("acct-one", "http://u1:p1@127.0.0.1:18081", "USERONE1"),
                    ("acct-two", "", "USERTWO2"),
                ]:
                    st = (
                        await client.post(
                            "/auth/start",
                            headers=panel_hdr,
                            json={"account_id": acct_id, "label": acct_id.upper(), "proxy_url": proxy},
                        )
                    ).json()
                    cb = await client.post(
                        "/auth/callback-url",
                        headers=panel_hdr,
                        json={"flow_id": st["flow_id"], "code": code},
                    )
                    assert cb.status_code == 200

                # Account list must mask proxy credentials
                accts = (await client.get("/panel/accounts", headers=panel_hdr)).json()["accounts"]
                by_id = {a["account_id"]: a for a in accts}
                assert by_id["acct-one"]["proxy_url_masked"] == "http://***:***@127.0.0.1:18081"
                assert "p1" not in by_id["acct-one"]["proxy_url_masked"]

                # Round-robin across the two accounts (each request hits a distinct isolated HOME)
                homes = []
                for i in range(2):
                    r = await client.post(
                        "/v1/chat/completions",
                        headers=api_hdr,
                        json={
                            "model": "gemini-4-carbon-low",
                            "messages": [{"role": "user", "content": f"WHOAMI_HOME {i}"}],
                        },
                    )
                    assert r.status_code == 200, r.text
                    payload = json.loads(r.json()["choices"][0]["message"]["content"])
                    homes.append(payload["home"])
                assert len(set(homes)) == 2
                assert any("acct-one" in h for h in homes)
                assert any("acct-two" in h for h in homes)

                # Probe account explicitly -> captures Tier metadata too
                probe = await client.post("/panel/accounts/acct-one/probe", headers=panel_hdr)
                assert probe.status_code == 200
                assert probe.json()["model_count"] == 7
                assert probe.json()["tier_name"] == "Google AI Ultra"

                # OpenAI streaming WITHOUT stream_options still emits final usage chunk (always_stream_usage=True)
                stream_resp = await client.post(
                    "/v1/chat/completions",
                    headers=api_hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Stream usage check"}],
                    },
                )
                assert stream_resp.status_code == 200
                data_frames = [
                    json.loads(line[6:])
                    for line in stream_resp.text.splitlines()
                    if line.startswith("data: ") and line[6:].strip() != "[DONE]"
                ]
                usage_frames = [f for f in data_frames if f.get("usage")]
                assert len(usage_frames) == 1
                assert usage_frames[0]["usage"]["prompt_tokens"] >= usage_frames[0]["usage"]["prompt_tokens_details"]["cached_tokens"]
                assert usage_frames[0]["usage"]["total_tokens"] > 0

                # Panel accounts & overview now report cumulative token usage + Tier badge
                ov = (await client.get("/panel/overview", headers=panel_hdr)).json()
                assert ov["runtime"]["always_stream_usage"] is True
                assert ov["accounts"]["usage_totals"]["total_tokens"] > 0
                accts_after = (await client.get("/panel/accounts", headers=panel_hdr)).json()["accounts"]
                a1 = [a for a in accts_after if a["account_id"] == "acct-one"][0]
                assert a1["tier_name"] == "Google AI Ultra"
                assert a1["usage"]["total_tokens"] > 0

                # Explicit stream_options.include_usage=false suppresses final usage chunk
                no_usage_stream = await client.post(
                    "/v1/chat/completions",
                    headers=api_hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "stream": True,
                        "stream_options": {"include_usage": False},
                        "messages": [{"role": "user", "content": "Suppress usage check"}],
                    },
                )
                assert no_usage_stream.status_code == 200
                no_u_frames = [
                    json.loads(line[6:])
                    for line in no_usage_stream.text.splitlines()
                    if line.startswith("data: ") and line[6:].strip() != "[DONE]"
                ]
                assert not any(f.get("usage") for f in no_u_frames)

                # P0-1: 100%-cached turn (inputTokens=0, cachedReadTokens=8000) + usage_update(used=8000) must NOT 2x bill!
                r_fc = await client.post(
                    "/v1/chat/completions",
                    headers=api_hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [{"role": "user", "content": "FULL_CACHE_HIT"}],
                    },
                )
                assert r_fc.status_code == 200
                fc_usage = r_fc.json()["usage"]
                assert fc_usage["prompt_tokens"] == 8000
                assert fc_usage["prompt_tokens_details"]["cached_tokens"] == 8000
                assert fc_usage["total_tokens"] == 8012

                # Toggle off acct-one -> traffic routes only to acct-two
                t1 = await client.post("/panel/accounts/acct-one/toggle", headers=panel_hdr, json={"enabled": False})
                assert t1.status_code == 200 and t1.json()["account"]["enabled"] is False
                r_only_two = await client.post(
                    "/v1/chat/completions",
                    headers=api_hdr,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "WHOAMI_HOME 3"}]},
                )
                assert r_only_two.status_code == 200
                assert "acct-two" in json.loads(r_only_two.json()["choices"][0]["message"]["content"])["home"]

                # Toggle off acct-two too -> 503 no enabled authenticated accounts
                await client.post("/panel/accounts/acct-two/toggle", headers=panel_hdr, json={"enabled": False})
                r_none = await client.post(
                    "/v1/chat/completions",
                    headers=api_hdr,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "WHOAMI_HOME 4"}]},
                )
                assert r_none.status_code == 503

                # Edit label & delete acct-one (verifying directory cleanup + path traversal rejection)
                upd = await client.patch(
                    "/panel/accounts/acct-two",
                    headers=panel_hdr,
                    json={"label": "Renamed Beta", "proxy_url": ""},
                )
                assert upd.status_code == 200 and upd.json()["account"]["label"] == "Renamed Beta"

                acct_one_dir = tmp_path / "data" / "accounts" / "acct-one"
                assert acct_one_dir.is_dir()
                d_res = await client.delete("/panel/accounts/acct-one", headers=panel_hdr)
                assert d_res.status_code == 200
                assert not acct_one_dir.exists()

                bad_del = await client.delete("/panel/accounts/..evil", headers=panel_hdr)
                assert bad_del.status_code == 400

                # Log buffer captures gateway logs and redacts secrets
                import logging

                logging.getLogger("agw_acp.test").warning(
                    "Leaked test http://alice:supersecret@proxy:8080 ?code=4/0ASecretCode Bearer tok_1234567890"
                )
                logs = (await client.get("/panel/logs?level=WARNING", headers=panel_hdr)).json()["items"]
                joined = "\n".join(it["message"] for it in logs)
                assert "supersecret" not in joined
                assert "4/0ASecretCode" not in joined
                assert "tok_1234567890" not in joined
                assert "***:***" in joined and "[REDACTED]" in joined

    _run(_scenario())


def test_virtual_mcp_nan_id_and_unregister_race_regressions():
    """Lock Reviewer P0-2 (unregister_session during body read) and P0-3 (NaN/Infinity JSON-RPC id -> 400, not 500)."""

    async def _scenario():
        vmcp = VirtualMCPServer(server_name="vt")
        await vmcp.start()
        try:
            mapper = ToolNameMapper()
            tdef = ToolDef(
                original_name="ping",
                mcp_name=mapper.register("ping"),
                description="Ping tool",
                input_schema={"type": "object", "properties": {}},
            )
            route = vmcp.register_session([tdef], mapper, safety_timeout=5.0, on_tool_call=lambda _p: None)
            url = f"http://127.0.0.1:{vmcp.port}/mcp/{route.route_token}"

            async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
                # P0-3: NaN / Infinity must return 400 Parse error, never HTTP 500 crash
                for raw_body in (
                    b'{"jsonrpc":"2.0","id":NaN,"method":"tools/list"}',
                    b'{"jsonrpc":"2.0","id":Infinity,"method":"tools/list"}',
                ):
                    resp = await client.post(url, content=raw_body, headers={"Content-Type": "application/json"})
                    assert resp.status_code == 400
                    assert resp.json()["error"]["code"] == -32700

                # P2-1: Non-string tool name rejected cleanly with -32602
                r_num = await client.post(
                    url,
                    json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": 123}},
                )
                assert r_num.status_code == 200
                assert r_num.json()["error"]["code"] == -32602

                # P0-2: Unregistering session while body stream is in flight must return 404 immediately, never hang 600s
                async def slow_chunks():
                    yield b'{"jsonrpc":"2.0","id":9,"method":"tools/call",'
                    await asyncio.sleep(0.15)
                    yield b'"params":{"name":"ping","arguments":{}}}'

                async def unregister_midflight():
                    await asyncio.sleep(0.05)
                    vmcp.unregister_session(route.route_token)

                req_task = asyncio.create_task(
                    client.post(url, content=slow_chunks(), headers={"Content-Type": "application/json"})
                )
                unreg_task = asyncio.create_task(unregister_midflight())
                r_race, _ = await asyncio.gather(req_task, unreg_task)
                assert r_race.status_code == 404
                assert route.closed is True
                assert not route.pending_by_call_id
        finally:
            await vmcp.stop()

    _run(_scenario())


def test_p0_regressions_callback_replay_ansi_split_cancel_and_proxy_masking(tmp_path):
    """Lock v3 independent review P0-2/P0-3/P0-4/P0-5 and P1-5 fixes."""
    from agw_acp.account_manager import mask_proxy_url, validate_proxy_url
    from agw_acp.log_buffer import redact_sensitive_text
    from agw_acp.login_flow import LoginFlow

    # P1-5: proxy validation & userinfo masking
    assert mask_proxy_url("http://:secret@127.0.0.1:8080") == "http://***:***@127.0.0.1:8080"
    assert mask_proxy_url("http://tokenonly@127.0.0.1:8080") == "http://***:***@127.0.0.1:8080"
    assert "secret" not in redact_sensitive_text("connect http://:secret@proxy:8080")
    assert "tok999" not in redact_sensitive_text("connect socks5://tok999@proxy:1080")
    for bad_proxy in ("http://127.0.0.1:abc", "http://127.0.0.1:99999", "http://127.0.0.1:8080\n"):
        try:
            validate_proxy_url(bad_proxy)
            raise AssertionError(f"Expected ValueError for {bad_proxy!r}")
        except ValueError:
            pass

    # P0-3: ANSI stripping and full line parsing in LoginFlow.append_line
    class _DummyProc:
        returncode = None

    fl = LoginFlow(
        flow_id="flow_ansi",
        account_id="acct-ansi",
        label="ANSI",
        created_at=0.0,
        expires_at=999.0,
        proc=_DummyProc(),  # type: ignore[arg-type]
    )
    fl.append_line(
        "  \x1b[4;34mhttps://accounts.google.com/o/oauth2/v2/auth?redirect_uri=http%3A%2F%2Flocalhost%3A43210%2Fauth%2Fcallback&state=st_clean_123\x1b[0m"
    )
    assert fl.oauth_state == "st_clean_123"
    assert "\x1b" not in fl.auth_url
    assert fl.oauth_mode == "loopback" and fl.agy_loopback_port == 43210

    async def _scenario():
        cfg = _make_panel_config(tmp_path)
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tok = (await client.post("/auth/login", json={"password": "panel-admin-secret"})).json()["token"]
                hdr = {"Authorization": f"Bearer {tok}"}

                # P0-4: Unauthenticated GET /auth/callback?error=...&state=<flow_id> must NOT abort active flow
                st = (await client.post("/auth/start", headers=hdr, json={"account_id": "acct-sec"})).json()
                dos_get = await client.get(f"/auth/callback?error=access_denied&state={st['flow_id']}")
                assert dos_get.status_code == 400
                cur = (await client.get(f"/panel/accounts/login/status/{st['flow_id']}", headers=hdr)).json()
                assert cur["status"] == "awaiting_callback"

                # Complete flow legitimately via GET /auth/callback with real oauth_state
                ok_get = await client.get(f"/auth/callback?code=SECUSER1&state={st['state']}")
                assert ok_get.status_code == 200
                assert "secuser1@example.test" in ok_get.text

                # P0-4: Replaying completed state on GET /auth/callback must return 400 with NO email/account PII
                replay_code = await client.get(f"/auth/callback?code=FAKE&state={st['state']}")
                assert replay_code.status_code == 400
                assert "secuser1@example.test" not in replay_code.text
                assert "acct-sec" not in replay_code.text

                # P0-4: Replaying ?error= on completed state must NOT corrupt flow or account.last_error
                replay_err = await client.get(f"/auth/callback?error=corrupt&state={st['state']}")
                assert replay_err.status_code == 400
                acct_after = [
                    a for a in (await client.get("/panel/accounts", headers=hdr)).json()["accounts"]
                    if a["account_id"] == "acct-sec"
                ][0]
                assert acct_after["status"] == "ready"
                assert acct_after["last_error"] == ""

                # P0-5: Late cancel on completed flow must NOT flip status to cancelled
                late_cancel = await client.post(f"/panel/accounts/login/cancel/{st['flow_id']}", headers=hdr)
                assert late_cancel.status_code == 200
                assert late_cancel.json()["status"] == "completed"

                # P0-5: Cancelling a brand-new pending slot resets status from pending_login -> unauthenticated
                st2 = (await client.post("/auth/start", headers=hdr, json={"account_id": "acct-pend"})).json()
                await client.post(f"/panel/accounts/login/cancel/{st2['flow_id']}", headers=hdr)
                acct_pend = [
                    a for a in (await client.get("/panel/accounts", headers=hdr)).json()["accounts"]
                    if a["account_id"] == "acct-pend"
                ][0]
                assert acct_pend["raw_status"] == "unauthenticated"

                # P0-2: Custom-proxy default slot teardown closes BOTH custom pool and _default_pool
                st_def = (
                    await client.post(
                        "/auth/start",
                        headers=hdr,
                        json={
                            "use_default_slot": True,
                            "proxy_url": "http://127.0.0.1:18099",
                        },
                    )
                ).json()
                cb_def = await client.post(
                    "/auth/callback-url",
                    headers=hdr,
                    json={"flow_id": st_def["flow_id"], "code": "DEFAULTPROXY1"},
                )
                assert cb_def.status_code == 200
                probe_def = await client.post("/panel/accounts/default/probe", headers=hdr)
                assert probe_def.status_code == 200
                # Custom pool exists for default slot -> restarting must close it cleanly with zero leak
                custom_pool = app.state.account_manager._pools.get("default")
                assert custom_pool is not None and custom_pool._chat_proc is not None and custom_pool._chat_proc.alive
                await client.post("/panel/accounts/default/restart", headers=hdr)
                assert "default" not in app.state.account_manager._pools
                assert custom_pool._chat_proc is None

    _run(_scenario())

