"""Tests for long tool description preservation and per-account test-message panel API."""

from __future__ import annotations

import asyncio
import pathlib
import sys

import httpx

from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.translators import (
    build_acp_prompt_blocks,
    build_overflow_tool_specifications,
    build_system_prompt_append,
    format_gemini_models_list,
    format_openai_models_list,
    parse_anthropic_request,
    parse_model_spec,
    parse_openai_request,
)

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())


def test_long_tool_description_preservation_and_model_parsers():
    long_desc = "HEADER_RULES: " + ("Rule details. " * 200) + "TAIL_MARKER_999"
    long_param_desc = "PARAM_HEADER: " + ("Constraint. " * 120) + "PARAM_TAIL_777"
    oa = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "structured_output",
                        "description": long_desc,
                        "parameters": {
                            "type": "object",
                            "properties": {"body": {"type": "string", "description": long_param_desc}},
                            "required": ["body"],
                        },
                    },
                }
            ],
        },
        default_model="gemini-4-carbon",
        default_thought_level="low",
    )
    assert oa.model_spec.acp_model == "gemini-4-carbon"
    assert oa.model_spec.thought_level == "low"
    assert "TAIL_MARKER_999" in oa.tools[0].description
    assert "PARAM_TAIL_777" in oa.tools[0].input_schema["properties"]["body"]["description"]

    overflow = build_overflow_tool_specifications(oa.tools)
    assert "<tool_specifications>" in overflow
    assert "TAIL_MARKER_999" in overflow
    assert "PARAM_TAIL_777" in overflow

    sys_append = build_system_prompt_append(oa)
    assert "TAIL_MARKER_999" in sys_append
    assert "PARAM_TAIL_777" in sys_append

    blocks_prefix = build_acp_prompt_blocks(oa, embed_system_in_prompt=True)
    assert "TAIL_MARKER_999" in blocks_prefix[0]["text"]

    ant = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-medium",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "name": "doc_tool",
                    "description": long_desc,
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
        },
        default_model="gemini-4-carbon",
        default_thought_level="low",
    )
    assert ant.model_spec.acp_model == "claude-sonnet-5-5"
    assert ant.model_spec.thought_level == "medium"
    assert "TAIL_MARKER_999" in ant.tools[0].description

    orch = parse_model_spec("gemini-pro-orchestrator-neon")
    assert orch.acp_model == "gemini-pro-orchestrator-neon"
    assert orch.thought_level is None

    raw_models = [{"modelId": "gemini-4-carbon-low", "name": "Gemini 4 Carbon (Low)"}]
    oa_list = format_openai_models_list(raw_models)
    assert [m["id"] for m in oa_list["data"]] == ["gemini-4-carbon-low"]
    gem_list = format_gemini_models_list(raw_models)
    assert [m["baseModelId"] for m in gem_list["models"]] == ["gemini-4-carbon-low"]


def test_per_account_test_message_api(tmp_path: pathlib.Path):
    async def _run() -> None:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            api_key="test-api-key",
            panel_password="test-panel-password",
            agy_command=(sys.executable, MOCK_AGY),
            agy_acp_subcommand=(),
            data_dir=tmp_path / "data",
            isolated_home=True,
            force_file_token_storage=False,
            session_reuse="memory",
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                login_res = await client.post("/auth/login", json={"password": "test-panel-password"})
                assert login_res.status_code == 200, login_res.text
                ptok = login_res.json()["token"]
                phdr = {"Authorization": f"Bearer {ptok}"}

                am = app.state.account_manager
                await am.ensure_account_for_login(account_id="acct-a", label="Slot A")
                await am.mark_login_succeeded("acct-a", email="a@example.test")
                await am.ensure_account_for_login(account_id="acct-b", label="Slot B")
                await am.mark_login_succeeded("acct-b", email="b@example.test")
                await am.set_enabled("acct-b", False)

                # Unauthenticated rejected
                assert (await client.post("/panel/accounts/acct-a/test-message", json={})).status_code == 401
                # Unknown account -> 404
                assert (await client.post("/panel/accounts/no-such/test-message", headers=phdr, json={})).status_code == 404
                # Overlong message -> 400
                assert (
                    await client.post(
                        "/panel/accounts/acct-a/test-message",
                        headers=phdr,
                        json={"message": "x" * 4001},
                    )
                ).status_code == 400

                # Test enabled account acct-a specifically (WHOAMI_HOME verifies isolated acct-a HOME)
                rt_a = await client.post(
                    "/panel/accounts/acct-a/test-message",
                    headers=phdr,
                    json={"model": "gemini-4-carbon-low", "message": "WHOAMI_HOME"},
                )
                assert rt_a.status_code == 200, rt_a.text
                da = rt_a.json()
                assert da["success"] is True
                assert da["account_id"] == "acct-a"
                assert da["email"] == "a@example.test"
                assert "acct-a" in da["reply"]
                assert da["latency_ms"] >= 0

                # Test disabled account acct-b via ephemeral pool (must work and leave managed pool unspawned)
                rt_b = await client.post(
                    "/panel/accounts/acct-b/test-message",
                    headers=phdr,
                    json={"model": "gemini-4-carbon-low", "message": "hello disabled"},
                )
                assert rt_b.status_code == 200, rt_b.text
                db = rt_b.json()
                assert db["success"] is True
                assert db["account_id"] == "acct-b"
                assert "hello disabled" in db["reply"]
                assert "acct-b" not in am._pools

                # Panel HTML includes testMsgModal
                r_html = await client.get("/")
                assert r_html.status_code == 200
                assert "testMsgModal" in r_html.text

    asyncio.run(_run())
