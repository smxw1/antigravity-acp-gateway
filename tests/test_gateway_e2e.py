"""Full async end-to-end tests over real stdio pipes (mock_agy_acp.py) + real loopback VirtualMCPServer."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import sys

import httpx
import pytest

from agw_acp.acp_process import _build_acp_argv, _build_subprocess_env
from agw_acp.app import create_app
from agw_acp.config import GatewayConfig

MOCK_ACP = pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py"


def _make_config(tmp_path: pathlib.Path, **overrides) -> GatewayConfig:
    defaults = dict(
        data_dir=tmp_path / "data",
        agy_command=(sys.executable, str(MOCK_ACP)),
        agy_acp_subcommand=(),
        api_key="secret-gateway-key",
        tool_wait_timeout=10.0,
        tool_batch_debounce_ms=80,
        turn_timeout=20.0,
        init_timeout=10.0,
    )
    defaults.update(overrides)
    return GatewayConfig(**defaults)


def _run(coro):
    return asyncio.run(coro)


def test_clean_room_argv_and_no_proxy_loopback_protection(tmp_path):
    cfg = GatewayConfig(
        data_dir=tmp_path / "acct1",
        proxy_url="http://10.0.0.2:7890",
        agent_name="minimal-gateway",
        include_default_customizations=False,
        disable_telemetry=True,
    )
    chat_argv = _build_acp_argv(
        cfg,
        gemini_dir=cfg.resolved_gemini_dir,
        log_file=cfg.resolved_logs_dir / "chat.log",
        process_per_session=False,
    )
    assert "--agent" in chat_argv and "minimal-gateway" in chat_argv
    assert "--include-default-customizations=false" in chat_argv
    assert "--disable-telemetry" in chat_argv
    assert "--gemini-dir" in chat_argv
    assert "--process-per-session" not in chat_argv
    assert "--dangerously-skip-permissions" not in chat_argv

    tool_argv = _build_acp_argv(
        cfg,
        gemini_dir=cfg.resolved_gemini_dir,
        log_file=cfg.resolved_logs_dir / "tools.log",
        process_per_session=True,
    )
    assert "--process-per-session" in tool_argv
    assert "--dangerously-skip-permissions" in tool_argv

    env = _build_subprocess_env(cfg)
    assert env["HTTPS_PROXY"] == "http://10.0.0.2:7890"
    assert "127.0.0.1" in env["NO_PROXY"]
    assert "localhost" in env["NO_PROXY"]
    assert "::1" in env["NO_PROXY"]

    # P1-7: Unconditional loopback NO_PROXY even when ACP_PROXY_URL is empty + ACP_API_KEY stripped
    cfg_no_proxy = GatewayConfig(data_dir=tmp_path / "acct2", proxy_url="", api_key="top-secret")
    env2 = _build_subprocess_env(cfg_no_proxy)
    assert "127.0.0.1" in env2["NO_PROXY"] and "127.0.0.1" in env2["no_proxy"]
    assert "ACP_API_KEY" not in env2


def test_auth_models_openai_anthropic_multiturn_reuse_and_images(tmp_path):
    async def _scenario():
        cfg = _make_config(tmp_path)
        app = create_app(cfg)
        auth_oa = {"Authorization": "Bearer secret-gateway-key"}
        auth_ant = {"x-api-key": "secret-gateway-key"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1) /healthz unauthenticated OK
                rh = await client.get("/healthz")
                assert rh.status_code == 200
                assert rh.json()["virtual_mcp_port"] > 0

                # 2) Auth enforced on /v1/models
                assert (await client.get("/v1/models")).status_code == 401
                assert (await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})).status_code == 401
                rm = await client.get("/v1/models", headers=auth_oa)
                assert rm.status_code == 200
                model_ids = [m["id"] for m in rm.json()["data"]]
                assert "claude-sonnet-5-5-low" in model_ids
                assert "gemini-4-carbon-low" in model_ids

                # 3) OpenAI non-streaming + Turn 2 prefix reuse (same sid + cached_tokens > 0!)
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "messages": [{"role": "user", "content": "Hello turn 1"}],
                    },
                )
                assert r1.status_code == 200
                d1 = r1.json()
                a1 = d1["choices"][0]["message"]["content"]
                assert "turn=1" in a1 and "model=claude-sonnet-5-5" in a1 and "effort=low" in a1
                assert d1["choices"][0]["message"]["reasoning_content"] == "thinking(claude-sonnet-5-5/low)"
                sid1 = a1.split("sid=")[1].split()[0]

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "messages": [
                            {"role": "user", "content": "Hello turn 1"},
                            {"role": "assistant", "content": a1},
                            {"role": "user", "content": "Hello turn 2"},
                        ],
                    },
                )
                assert r2.status_code == 200
                d2 = r2.json()
                a2 = d2["choices"][0]["message"]["content"]
                assert f"sid={sid1}" in a2
                assert "turn=2" in a2
                assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] == 2000

                # Edited history must open a brand-new ACP session (never corrupt reused session)
                r2_edit = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "messages": [
                            {"role": "user", "content": "EDITED turn 1"},
                            {"role": "assistant", "content": a1},
                            {"role": "user", "content": "Hello turn 2"},
                        ],
                    },
                )
                assert r2_edit.status_code == 200
                a2_edit = r2_edit.json()["choices"][0]["message"]["content"]
                assert not a2_edit.startswith(f"sid={sid1} ")
                assert "turn=1" in a2_edit

                # 4) OpenAI SSE streaming with image + usage
                png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n1234").decode("ascii")
                r_sse = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-neon-xhigh",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "See image"},
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                                ],
                            }
                        ],
                    },
                )
                assert r_sse.status_code == 200
                lines = [ln for ln in r_sse.text.splitlines() if ln.startswith("data: ")]
                assert lines[-1] == "data: [DONE]"
                chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
                joined_text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
                joined_thought = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c["choices"])
                assert "imgs=1" in joined_text and "effort=xhigh" in joined_text
                assert "thinking(gemini-4-neon/xhigh)" in joined_thought

                # 5) Anthropic /v1/messages SSE streaming
                r_ant = await client.post(
                    "/v1/messages",
                    headers=auth_ant,
                    json={
                        "model": "claude-opus-5-5",
                        "stream": True,
                        "max_tokens": 256,
                        "messages": [{"role": "user", "content": "Hi Claude"}],
                    },
                )
                assert r_ant.status_code == 200
                ev_lines = [ln for ln in r_ant.text.splitlines() if ln.startswith("event: ")]
                assert "event: message_start" in ev_lines
                assert "event: message_stop" in ev_lines
                assert "Hi Claude" in r_ant.text

                # 6) Unexpected session/request_permission auto-denied without hanging
                r_perm = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [{"role": "user", "content": "ASK_PERMISSION"}],
                    },
                )
                assert r_perm.status_code == 200
                assert "PERMISSION_DENIED_OK" in r_perm.json()["choices"][0]["message"]["content"]

    _run(_scenario())


def test_suspended_virtual_mcp_single_parallel_and_chained_tool_calls(tmp_path):
    async def _scenario():
        cfg = _make_config(tmp_path)
        app = create_app(cfg)
        auth_oa = {"Authorization": "Bearer secret-gateway-key"}
        auth_ant = {"x-api-key": "secret-gateway-key"}

        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather.lookup",
                    "description": "Get weather by city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "format_report",
                    "description": "Format weather report",
                    "parameters": {"type": "object", "properties": {"prev": {"type": "string"}}},
                },
            },
        ]

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1) OpenAI Single Suspended Tool Call -> Resume same ACP turn -> Final answer + cache!
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE"}],
                    },
                )
                assert r1.status_code == 200
                d1 = r1.json()
                assert d1["choices"][0]["finish_reason"] == "tool_calls"
                tcs = d1["choices"][0]["message"]["tool_calls"]
                assert len(tcs) == 1
                # Original dotted tool name must be faithfully restored!
                assert tcs[0]["function"]["name"] == "weather.lookup"
                assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo"}
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_SINGLE"},
                            d1["choices"][0]["message"],
                            {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "22C sunny"},
                        ],
                    },
                )
                assert r2.status_code == 200
                d2 = r2.json()
                assert d2["choices"][0]["finish_reason"] == "stop"
                assert "Tool answered: 22C sunny" in d2["choices"][0]["message"]["content"]
                assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] == 2100
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

                # 2) Anthropic PARALLEL 2-tool call coalesced into ONE response + is_error propagation!
                ant_tools = [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ]
                pa1 = await client.post(
                    "/v1/messages",
                    headers=auth_ant,
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "tools": ant_tools,
                        "max_tokens": 512,
                        "messages": [{"role": "user", "content": "CALL_TOOL_PARALLEL"}],
                    },
                )
                assert pa1.status_code == 200
                p1_body = pa1.json()
                assert p1_body["stop_reason"] == "tool_use"
                tool_blocks = [b for b in p1_body["content"] if b["type"] == "tool_use"]
                assert len(tool_blocks) == 2
                cities = {b["input"]["city"]: b["id"] for b in tool_blocks}
                assert set(cities.keys()) == {"Tokyo", "Paris"}

                pa2 = await client.post(
                    "/v1/messages",
                    headers=auth_ant,
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "tools": ant_tools,
                        "max_tokens": 512,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_PARALLEL"},
                            {"role": "assistant", "content": p1_body["content"]},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "tool_result", "tool_use_id": cities["Tokyo"], "content": "25C"},
                                    {"type": "tool_result", "tool_use_id": cities["Paris"], "content": "sensor_err", "is_error": True},
                                ],
                            },
                        ],
                    },
                )
                assert pa2.status_code == 200
                p2_text = "".join(b["text"] for b in pa2.json()["content"] if b["type"] == "text")
                assert "A=25C" in p2_text and "B=sensor_err" in p2_text and "B_ERR=True" in p2_text

                # 3) Chained 2-step tool call within ONE unbroken ACP turn (Step 1 -> Step 2 -> Final)
                ch1 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [{"role": "user", "content": "CALL_TOOL_CHAINED"}],
                    },
                )
                assert ch1.status_code == 200
                c1_tc = ch1.json()["choices"][0]["message"]["tool_calls"][0]
                assert c1_tc["function"]["name"] == "weather.lookup"

                ch2 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_CHAINED"},
                            ch1.json()["choices"][0]["message"],
                            {"role": "tool", "tool_call_id": c1_tc["id"], "content": "STEP1_OK"},
                        ],
                    },
                )
                assert ch2.status_code == 200
                assert ch2.json()["choices"][0]["finish_reason"] == "tool_calls"
                c2_tc = ch2.json()["choices"][0]["message"]["tool_calls"][0]
                assert c2_tc["function"]["name"] == "format_report"
                assert json.loads(c2_tc["function"]["arguments"])["prev"] == "STEP1_OK"

                ch3 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_CHAINED"},
                            ch1.json()["choices"][0]["message"],
                            {"role": "tool", "tool_call_id": c1_tc["id"], "content": "STEP1_OK"},
                            ch2.json()["choices"][0]["message"],
                            {"role": "tool", "tool_call_id": c2_tc["id"], "content": "STEP2_DONE"},
                        ],
                    },
                )
                assert ch3.status_code == 200
                assert ch3.json()["choices"][0]["finish_reason"] == "stop"
                assert "Chained: STEP1_OK -> STEP2_DONE" in ch3.json()["choices"][0]["message"]["content"]

    _run(_scenario())


def test_crash_recovery_abandoned_tool_cleanup_and_stale_call_id_fallback(tmp_path):
    async def _scenario():
        cfg = _make_config(tmp_path, tool_wait_timeout=1.0)
        app = create_app(cfg)
        auth = {"Authorization": "Bearer secret-gateway-key"}
        oa_tools = [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            }
        ]

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1) Subprocess crash -> clean 502, next request transparently respawns & succeeds!
                r_crash = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "CRASH_NOW"}]},
                )
                assert r_crash.status_code == 502

                r_recover = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "Back online"}]},
                )
                assert r_recover.status_code == 200
                assert "Back online" in r_recover.json()["choices"][0]["message"]["content"]

                # 2) Unknown/stale tool_call_id gracefully falls back to fresh session without hanging
                r_stale = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "Check something"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_nonexistent", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_nonexistent", "content": "stale result"},
                        ],
                    },
                )
                assert r_stale.status_code == 200
                assert "stale result" in r_stale.json()["choices"][0]["message"]["content"]

                # 3) Abandoned suspended tool session is automatically cleaned up after tool_wait_timeout
                r_abandon = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE"}],
                    },
                )
                assert r_abandon.status_code == 200
                assert r_abandon.json()["choices"][0]["finish_reason"] == "tool_calls"
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                # Wait slightly past tool_wait_timeout (1.0s) so the MCP Future times out and watchdog/prompt finishes
                await asyncio.sleep(1.5)
                # After the suspended tool times out, VirtualMCP resolves with timeout error and session should no longer stay suspended
                for _ in range(30):
                    if app.state.sessions.stats_snapshot()["suspended_tool"] == 0:
                        break
                    await asyncio.sleep(0.2)
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

    _run(_scenario())


def test_p0_1_p0_2_p0_3_p1_2_p1_9_p1_10_hardening_regressions(tmp_path):
    """Verify P0-1 watchdog cancel/close, P0-2 strict FIFO bursts, P0-3 anyio disconnect cleanup, P1-2/P1-9/P1-10."""
    import anyio
    from agw_acp.translators import parse_openai_request

    async def _scenario():
        cfg = _make_config(tmp_path, tool_wait_timeout=0.4, max_request_body_bytes=65536)
        app = create_app(cfg)
        auth_oa = {"Authorization": "Bearer secret-gateway-key"}
        auth_ant = {"x-api-key": "secret-gateway-key"}
        oa_tools = [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            }
        ]

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # P0-2: Multi-line stdout burst MUST preserve exact FIFO order "ABCDE"
                r_burst = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "BURST_ORDER"}]},
                )
                assert r_burst.status_code == 200
                assert r_burst.json()["choices"][0]["message"]["content"] == "ABCDE"

                # P0-1: Watchdog expiry MUST actually reach proc.cancel_session + proc.close_session (no self-cancel!)
                r_wd = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={"model": "gemini-4-carbon-low", "tools": oa_tools, "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE"}]},
                )
                assert r_wd.status_code == 200
                tool_proc = await app.state.pool.get_tool_process()
                cancel_calls = []
                close_calls = []
                orig_cancel = tool_proc.cancel_session
                orig_close = tool_proc.close_session

                async def spy_cancel(sid):
                    cancel_calls.append(sid)
                    return await orig_cancel(sid)

                async def spy_close(sid):
                    close_calls.append(sid)
                    return await orig_close(sid)

                tool_proc.cancel_session = spy_cancel  # type: ignore[method-assign]
                tool_proc.close_session = spy_close  # type: ignore[method-assign]
                try:
                    await asyncio.sleep(0.8)
                    assert len(cancel_calls) == 1, "Watchdog self-cancelled before cancel_session!"
                    assert len(close_calls) == 1, "Watchdog self-cancelled before close_session!"
                    assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0
                    assert len(app.state.virtual_mcp._routes) == 0
                finally:
                    tool_proc.cancel_session = orig_cancel  # type: ignore[method-assign]
                    tool_proc.close_session = orig_close  # type: ignore[method-assign]

                # P0-3: Anyio level-triggered cancel scope mid-stream MUST cleanly finish _destroy_session
                canon_slow = parse_openai_request(
                    {"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "SLOW_STREAM"}]}
                )
                async with anyio.create_task_group() as tg:
                    async def _run_and_cancel():
                        gen = app.state.sessions.stream_turn(canon_slow)
                        try:
                            async for ev in gen:
                                if ev.kind == "text":
                                    tg.cancel_scope.cancel()
                                    await anyio.sleep(0)
                        finally:
                            with anyio.CancelScope(shield=True):
                                await gen.aclose()

                    tg.start_soon(_run_and_cancel)
                assert app.state.sessions.stats_snapshot()["running"] == 0

                # P1-2: Invalid model failing set_config_option MUST clean up session & mcp_route
                r_bad_model = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={"model": "invalid-model", "tools": oa_tools, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_bad_model.status_code == 502
                assert "error" in r_bad_model.json()
                assert len(app.state.virtual_mcp._routes) == 0

                # P1-9 & P1-10: Oversized body -> 413 native envelope; Anthropic 401 -> Anthropic native envelope
                r_big = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    content=b'{"model":"gemini-4-carbon-low","messages":[{"role":"user","content":"' + (b"A" * 70000) + b'"}]}',
                )
                assert r_big.status_code == 413
                assert "error" in r_big.json()

                r_ant_401 = await client.post("/v1/messages", json={"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]})
                assert r_ant_401.status_code == 401
                assert r_ant_401.json()["type"] == "error"
                assert r_ant_401.json()["error"]["type"] == "authentication_error"

                r_oa_400 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "assistant", "tool_calls": 123}, {"role": "user", "content": "hi"}]},
                )
                assert r_oa_400.status_code == 400
                assert "error" in r_oa_400.json()

    _run(_scenario())


def test_p2_1_p2_2_virtual_mcp_unknown_tool_and_invalid_jsonrpc_id():
    """P2-1 & P2-2: Unknown tool returns -32602 immediately; non-scalar JSON-RPC id normalizes to null."""
    import time
    from agw_acp.translators import ToolDef, ToolNameMapper
    from agw_acp.virtual_mcp import VirtualMCPServer

    async def _scenario():
        srv = VirtualMCPServer(server_name="vt")
        await srv.start()
        try:
            mapper = ToolNameMapper("vt")
            mname = mapper.register("get_weather")
            route = srv.register_session(
                [ToolDef("get_weather", mname, "Weather", {"type": "object", "properties": {}})],
                mapper,
                safety_timeout=60.0,
                on_tool_call=lambda _p: None,
            )
            url = f"http://127.0.0.1:{srv.port}/mcp/{route.route_token}"
            async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
                # P2-1: Hallucinated/unknown tool must fail fast (-32602), never suspend!
                t0 = time.perf_counter()
                r_unk = await client.post(
                    url,
                    json={"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "hallucinated_tool", "arguments": {}}},
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert r_unk.status_code == 200
                assert dt_ms < 500.0, f"Unknown tool suspended instead of failing fast: {dt_ms:.1f}ms"
                body = r_unk.json()
                assert body["id"] == 7
                assert body["error"]["code"] == -32602

                # P2-2: Non-scalar JSON-RPC ids ([1,2], {"a":1}, true) normalize to null (None)
                for bad_id in ([1, 2], {"a": 1}, True):
                    r_id = await client.post(url, json={"jsonrpc": "2.0", "id": bad_id, "method": "tools/list", "params": {}})
                    assert r_id.status_code == 200
                    assert r_id.json()["id"] is None

                # Late tools/call after route unregistered -> immediate 404
                srv.unregister_session(route.route_token)
                r_late = await client.post(
                    url,
                    json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "get_weather", "arguments": {}}},
                )
                assert r_late.status_code == 404
        finally:
            await srv.stop()

    _run(_scenario())


def test_concurrent_max_sessions_and_duplicate_call_id_race(tmp_path):
    """Verify max_sessions slot reservation under bursts and duplicate concurrent tool_call_id submission."""
    async def _scenario():
        cfg = _make_config(tmp_path, max_sessions=2, tool_wait_timeout=10.0)
        app = create_app(cfg)
        auth = {"Authorization": "Bearer secret-gateway-key"}
        oa_tools = [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            }
        ]

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1) Fire 5 concurrent HOLD_MS:350 turns against max_sessions=2 -> never exceed cap, excess gets 503
                async def _send_hold(idx: int):
                    return await client.post(
                        "/v1/chat/completions",
                        headers=auth,
                        json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": f"HOLD_MS:350 req={idx}"}]},
                    )

                resps = await asyncio.gather(*[_send_hold(i) for i in range(5)])
                codes = [r.status_code for r in resps]
                assert codes.count(200) == 2, f"Expected exactly 2 active slots to succeed, got {codes}"
                assert codes.count(503) == 3, f"Expected 3 excess bursts rejected with 503, got {codes}"
                assert app.state.sessions._creating_sessions == 0
                assert app.state.sessions.stats_snapshot()["total"] <= 2

                # 2) Duplicate concurrent submission of the exact same suspended tool_call_id -> zero 500 / InvalidStateError
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "gemini-4-carbon-low", "tools": oa_tools, "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE"}]},
                )
                assert r1.status_code == 200
                msg1 = r1.json()["choices"][0]["message"]
                cid = msg1["tool_calls"][0]["id"]

                payload_resume = {
                    "model": "gemini-4-carbon-low",
                    "tools": oa_tools,
                    "messages": [
                        {"role": "user", "content": "CALL_TOOL_SINGLE"},
                        msg1,
                        {"role": "tool", "tool_call_id": cid, "content": "DUP_RESULT_22C"},
                    ],
                }
                dup_a, dup_b = await asyncio.gather(
                    client.post("/v1/chat/completions", headers=auth, json=payload_resume),
                    client.post("/v1/chat/completions", headers=auth, json=payload_resume),
                )
                assert dup_a.status_code == 200 and dup_b.status_code == 200
                contents = [dup_a.json()["choices"][0]["message"]["content"], dup_b.json()["choices"][0]["message"]["content"]]
                # Exactly one request resumed the suspended MCP Future; the duplicate safely fell back without error
                assert sum("Tool answered: DUP_RESULT_22C" in c for c in contents) == 1
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

    _run(_scenario())


def test_oversized_stdout_ndjson_line_fails_gracefully_and_respawns(tmp_path, monkeypatch):
    """Exceeding _STREAM_BUFFER_LIMIT must return clean 502, kill broken child, and respawn on next call."""
    import agw_acp.acp_process as ap_mod

    monkeypatch.setattr(ap_mod, "_STREAM_BUFFER_LIMIT", 4096)

    async def _scenario():
        cfg = _make_config(tmp_path)
        app = create_app(cfg)
        auth = {"Authorization": "Bearer secret-gateway-key"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r_big = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "OVERSIZE_LINE"}]},
                )
                assert r_big.status_code == 502
                broken_proc = app.state.pool._chat_proc
                if broken_proc is not None and broken_proc._close_task is not None:
                    await broken_proc._close_task
                    assert broken_proc._closed is True and broken_proc._proc is None

                r_ok = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "Healthy again"}]},
                )
                assert r_ok.status_code == 200
                assert "Healthy again" in r_ok.json()["choices"][0]["message"]["content"]

    _run(_scenario())


def test_linux_isolated_home_dockerfile_compose_and_live_smoke_contracts(tmp_path, monkeypatch):
    """Verify Linux HOME/XDG isolation, non-root Dockerfile, docker-compose security, LF login script, and live_smoke."""
    import importlib.util
    from agw_acp.workspace import prepare_clean_environment

    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    cfg = GatewayConfig(
        data_dir=tmp_path / "linux_acct",
        isolated_home=True,
        disable_dbus=True,
    )
    prepare_clean_environment(cfg)
    assert (cfg.resolved_home_dir / ".config").is_dir()
    assert (cfg.resolved_home_dir / ".local" / "share").is_dir()
    assert (cfg.resolved_home_dir / ".cache").is_dir()

    env = _build_subprocess_env(cfg)
    assert env["HOME"] == str(cfg.resolved_home_dir)
    assert env["XDG_CONFIG_HOME"] == str(cfg.resolved_home_dir / ".config")
    assert env["XDG_DATA_HOME"] == str(cfg.resolved_home_dir / ".local" / "share")
    assert env["XDG_CACHE_HOME"] == str(cfg.resolved_home_dir / ".cache")
    assert "DBUS_SESSION_BUS_ADDRESS" not in env

    root = pathlib.Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    install_py = (root / "scripts" / "install_agy.py").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    service = (root / "deploy" / "agw-acp-gateway.service").read_text(encoding="utf-8")
    login_sh_bytes = (root / "scripts" / "login_account.sh").read_bytes()
    login_sh = login_sh_bytes.decode("utf-8")

    assert "groupadd --system --gid 10001 appuser" in dockerfile
    assert "useradd --system --uid 10001 --gid appuser" in dockerfile
    assert "USER appuser" in dockerfile
    assert "RUN python3 /tmp/install_agy.py" in dockerfile
    assert "RUN python3 -c '" not in dockerfile, "Invalid multi-line RUN python3 -c would fail docker build"
    assert "hashlib.sha512()" in install_py
    assert '"--proto"' in install_py and '"=https"' in install_py and '"--tlsv1.2"' in install_py
    assert "ProxyHandler({})" in dockerfile
    assert "ACP_API_KEY:?Please set ACP_API_KEY in .env" in compose
    assert "init: true" in compose
    assert "127.0.0.1:${ACP_PORT_1:-8765}:8765" in compose
    assert "host.docker.internal:host-gateway" in compose
    assert service.index("Environment=ACP_PORT=") < service.index("EnvironmentFile="), (
        "systemd EnvironmentFile= must come AFTER default Environment= lines so .env overrides defaults"
    )
    assert b"\r\n" not in login_sh_bytes, "login_account.sh must use LF line endings for Linux"
    assert "unset ACP_API_KEY" in login_sh
    assert "ACP_DISABLE_DBUS" in login_sh
    assert "ACP_APP_DATA_DIR" in login_sh
    assert "AGY_CLI_FORCE_FILE_TOKEN_STORAGE" in login_sh

    spec = importlib.util.spec_from_file_location("live_smoke_mod", root / "scripts" / "live_smoke.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._is_loopback_url("http://127.0.0.1:8765") is True
    assert mod._is_loopback_url("http://127.0.0.2:8765") is True
    assert mod._is_loopback_url("http://localhost:8765") is True
    assert mod._is_loopback_url("http://[::1]:8765") is True
    assert mod._is_loopback_url("https://api.example.com") is False


def test_suspended_tool_resume_with_dynamic_system_rewritten_id_and_addendum(tmp_path):
    """Suspended tool sessions must resume cleanly across dynamic system prompts, opt-in rewritten tool_call_ids, and trailing text addenda."""
    async def _scenario():
        cfg = _make_config(tmp_path, allow_signature_tool_resume=True)
        app = create_app(cfg)
        auth_oa = {"Authorization": "Bearer secret-gateway-key"}
        auth_ant = {"x-api-key": "secret-gateway-key"}
        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather.lookup",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        ant_tools = [
            {
                "name": "weather.lookup",
                "description": "Get weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1) Dynamic system prompt + rewritten tool_call_id + trailing system addendum -> still resumes SAME session!
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "system", "content": "Time: 10:00:01"},
                            {"role": "user", "content": "CALL_TOOL_SINGLE"},
                        ],
                    },
                )
                assert r1.status_code == 200
                msg1 = r1.json()["choices"][0]["message"]
                rewritten_msg1 = {
                    "role": "assistant",
                    "content": msg1.get("content"),
                    "tool_calls": [
                        {
                            "id": "proxy_rewritten_id_999",
                            "type": "function",
                            "function": msg1["tool_calls"][0]["function"],
                        }
                    ],
                }
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                r2 = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "system", "content": "Time: 10:00:05"},
                            {"role": "user", "content": "CALL_TOOL_SINGLE"},
                            rewritten_msg1,
                            {"role": "tool", "tool_call_id": "proxy_rewritten_id_999", "content": "25C clear"},
                            {"role": "system", "content": "Answer concisely."},
                        ],
                    },
                )
                assert r2.status_code == 200
                c2 = r2.json()["choices"][0]["message"]["content"]
                assert "Tool answered: 25C clear" in c2
                assert "Answer concisely." in c2
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

                # 2) Anthropic mixed [tool_result + text reminder] resumes live session!
                ra1 = await client.post(
                    "/v1/messages",
                    headers=auth_ant,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": ant_tools,
                        "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE"}],
                    },
                )
                assert ra1.status_code == 200
                tu = next(b for b in ra1.json()["content"] if b["type"] == "tool_use")
                ra2 = await client.post(
                    "/v1/messages",
                    headers=auth_ant,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": ant_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_SINGLE"},
                            {"role": "assistant", "content": ra1.json()["content"]},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "tool_result", "tool_use_id": tu["id"], "content": "19C windy"},
                                    {"type": "text", "text": "REMINDER_NOTE"},
                                ],
                            },
                        ],
                    },
                )
                assert ra2.status_code == 200
                text_out = "".join(b["text"] for b in ra2.json()["content"] if b["type"] == "text")
                assert "Tool answered: 19C windy" in text_out
                assert "REMINDER_NOTE" in text_out
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

                # 3) P1-1 & P1-2 regressions: signature fallback MUST NOT hijack a different conversation
                #    and MUST reject duplicate/mismatched tool_result call_ids.
                r_vic = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [{"role": "user", "content": "CALL_TOOL_SINGLE victim_conv"}],
                    },
                )
                assert r_vic.status_code == 200
                vic_msg = r_vic.json()["choices"][0]["message"]
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                # Different conversation with same (model, tool, args) and unknown call_id must NOT hijack victim!
                r_other = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "UNRELATED_CONVERSATION"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "other_id_1", "type": "function", "function": vic_msg["tool_calls"][0]["function"]}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "other_id_1", "content": "HIJACK_PAYLOAD"},
                        ],
                    },
                )
                assert r_other.status_code == 200
                assert "Tool answered: HIJACK_PAYLOAD" not in r_other.json()["choices"][0]["message"]["content"]
                # Victim session must STILL be suspended and intact!
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                # Same conversation but mismatched tool_call_id between assistant & tool message must NOT claim via signature!
                r_mismatch = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_SINGLE victim_conv"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "rewritten_a", "type": "function", "function": vic_msg["tool_calls"][0]["function"]}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "wrong_id_b", "content": "MISMATCH_PAYLOAD"},
                        ],
                    },
                )
                assert r_mismatch.status_code == 200
                assert "Tool answered: MISMATCH_PAYLOAD" not in r_mismatch.json()["choices"][0]["message"]["content"]
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 1

                # Now genuine victim completes cleanly!
                r_vic_ok = await client.post(
                    "/v1/chat/completions",
                    headers=auth_oa,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": oa_tools,
                        "messages": [
                            {"role": "user", "content": "CALL_TOOL_SINGLE victim_conv"},
                            vic_msg,
                            {"role": "tool", "tool_call_id": vic_msg["tool_calls"][0]["id"], "content": "VICTIM_OK"},
                        ],
                    },
                )
                assert r_vic_ok.status_code == 200
                assert "Tool answered: VICTIM_OK" in r_vic_ok.json()["choices"][0]["message"]["content"]
                assert app.state.sessions.stats_snapshot()["suspended_tool"] == 0

    _run(_scenario())
