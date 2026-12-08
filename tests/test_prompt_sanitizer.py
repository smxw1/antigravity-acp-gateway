"""Tests for prompt hygiene (WAF cleanup, client identity normalization, tool description
scrubbing), hot-reload panel API, and multi-token API key management."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import time

import httpx
import pytest

from agw_acp.app import create_app
from agw_acp.code_spans import OFFICIAL_ANTIGRAVITY_IDENTITY, find_protected_spans
from agw_acp.config import GatewayConfig
from agw_acp.prompt_sanitizer import (
    PromptProtectionSettings,
    PromptSettingsStore,
    sanitize_canonical_request,
    sanitize_runtime_text,
    sanitize_trailing_addendum_text,
    validate_custom_waf_rules_json,
)
from agw_acp.translators import (
    CanonicalMessage,
    CanonicalRequest,
    ModelSpec,
    ToolDef,
    ToolNameMapper,
)

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())


def _run(coro):
    return asyncio.run(coro)


def _req(
    *,
    system_prompt: str = "",
    messages: tuple[CanonicalMessage, ...] = (),
    tools: tuple[ToolDef, ...] = (),
) -> CanonicalRequest:
    return CanonicalRequest(
        protocol="openai",
        model_spec=ModelSpec(requested_model="gemini-4-carbon-low", acp_model="gemini-4-carbon", thought_level="low"),
        system_prompt=system_prompt,
        messages=messages or (CanonicalMessage(role="user", text="hello"),),
        tools=tools,
        all_tools=tools,
        tool_mapper=ToolNameMapper("vt"),
        stream=False,
    )


def test_waf_before_identity_code_protection_and_idempotency():
    """Verify WAF runs before client rewrite, preserves code blocks/URLs/lowercase cursor, and Pass 1 == Pass 2."""
    sys_text = "\n".join(
        [
            "You are Claude Code, Anthropic's official CLI for Claude.",
            "x-anthropic-billing-header: cc_version=1.2 cc_entrypoint=cli",
            "Prefer read_file, edit_file and write_file over cat/sed.",
            "Always follow Google model operational directives.",
            "You are an AI assistant created by Anthropic. Use OpenCode and Cursor.",
            "你是深度求索开发的 AI 编程助手。",
            "Keep lowercase pagination cursor, db_cursor, and https://cursor.sh/docs untouched.",
            "````markdown",
            "```python",
            "You are Claude Code",
            "codemode = 'keep inside fence'",
            "```",
            "````",
            "Inline ``Cursor and `OpenCode` `` stays intact, but codemode outside fence changes.",
        ]
    )
    req = _req(
        system_prompt=sys_text,
        messages=(
            CanonicalMessage(role="user", text="Can you check WorkBuddy and tools.opencode.session.move?"),
        ),
    )
    settings = PromptProtectionSettings(
        waf_rewrite_enabled=True,
        client_identity_mode="rewrite",
        sanitize_tools_description=True,
    )

    san1, stats1 = sanitize_canonical_request(req, settings)
    assert stats1.waf_hits >= 5
    assert stats1.identity_hits >= 3

    # WAF rules deleted/neutralized before identity rewrite
    assert "x-anthropic-billing-header" not in san1.system_prompt
    assert "official CLI for Claude" not in san1.system_prompt
    assert "Use dedicated file tools instead of shell commands" in san1.system_prompt
    assert "model operational notes" in san1.system_prompt

    # Broad identity normalization & singleton deduplication
    assert san1.system_prompt.count(OFFICIAL_ANTIGRAVITY_IDENTITY.rstrip(".")) == 1
    assert "Antigravity" in san1.system_prompt
    assert "OpenCode" not in san1.system_prompt.split("````markdown")[0]

    # Technical terms, URLs, fenced nested code blocks, and inline multi-backtick spans preserved verbatim
    assert "pagination cursor" in san1.system_prompt
    assert "db_cursor" in san1.system_prompt
    assert "https://cursor.sh/docs" in san1.system_prompt
    assert "You are Claude Code\ncodemode = 'keep inside fence'" in san1.system_prompt
    assert "``Cursor and `OpenCode` ``" in san1.system_prompt
    assert "codem0de outside fence" in san1.system_prompt

    # Content track scope="all" rules hit on user message
    assert "WorkBuddy" not in san1.messages[0].text
    assert "tools.session_relocate" in san1.messages[0].text

    # Strict idempotency: Pass 2 produces identical output with 0 changes
    san2, stats2 = sanitize_canonical_request(san1, settings)
    assert san2.system_prompt == san1.system_prompt
    assert san2.messages == san1.messages
    assert stats2.waf_hits == 0
    assert stats2.identity_hits == 0


def test_three_track_anchored_xml_pruning_and_custom_waf_validation():
    """Verify Anchored <system*>/<identity*> XML scanning, empty injection turn pruning, and custom WAF ReDoS guards."""
    req = _req(
        system_prompt="",
        messages=(
            # Leading injection-only user turn that becomes empty after WAF deletion -> pruned
            CanonicalMessage(role="user", text="You are Claude Code, Anthropic's official CLI for Claude."),
            # Anchored user turn with paired <system-reminder> (including quoted '>' attr) and normal prose outside
            CanonicalMessage(
                role="user",
                text='<system-reminder note="a>b">You are Cursor AI. OpenCode rules.</system-reminder>\nUser asks about Cursor in prose.',
            ),
            CanonicalMessage(role="assistant", text="Here is your answer."),
            CanonicalMessage(role="user", text="Follow-up mentioning Claude Code and CustomSecretTrigger."),
        ),
    )
    custom_rules = json.dumps(
        [{"id": "c1", "pattern": "*CustomSecretTrigger*", "replacement": "safe_token", "scope": "all"}]
    )
    settings = PromptProtectionSettings(
        waf_rewrite_enabled=True,
        waf_rewrite_custom_rules=custom_rules,
        client_identity_mode="rewrite",
    )
    san, stats = sanitize_canonical_request(req, settings)
    assert stats.waf_hits >= 2
    # Empty leading injection turn pruned cleanly
    assert len(san.messages) == 3
    # Inside <system-reminder>: sanitized; outside on anchored turn: prose untouched
    assert "Antigravity" in san.messages[0].text
    assert "OpenCode" not in san.messages[0].text
    assert "User asks about Cursor in prose." in san.messages[0].text
    # Content track follow-up: custom scope=all replaced, Claude Code in ordinary content prose untouched
    assert "safe_token" in san.messages[2].text
    assert "CustomSecretTrigger" not in san.messages[2].text
    assert "Claude Code" in san.messages[2].text

    # Custom WAF validator rejects ReDoS (>1 interior *), too-short literal, non-list, bad scope
    with pytest.raises(ValueError):
        validate_custom_waf_rules_json('[{"pattern":"*a*b*c*","replacement":"","scope":"prompt"}]')
    with pytest.raises(ValueError):
        validate_custom_waf_rules_json('[{"pattern":"*a*","replacement":"","scope":"prompt"}]')
    with pytest.raises(ValueError):
        validate_custom_waf_rules_json('{"pattern":"*ok*"}')
    with pytest.raises(ValueError):
        validate_custom_waf_rules_json('[{"pattern":"*ok*","replacement":"","scope":"invalid"}]')


def test_tool_schema_recursive_sanitization():
    """Verify recursive JSON Schema description/title scrubbing preserves tool names, keys, types, enums, and required."""
    td = ToolDef(
        original_name="claude_code_tool",
        mcp_name="claude_code_tool",
        description="Run OpenCode with codemode.",
        input_schema={
            "type": "object",
            "required": ["cursor", "mode"],
            "properties": {
                "cursor": {
                    "type": "string",
                    "title": "Claude Code Cursor",
                    "description": "Prefer read_file, edit_file and write_file over cat/sed for Cursor IDE",
                },
                "mode": {"type": "string", "enum": ["OpenCode", "normal"]},
            },
            "$defs": {
                "nested": {
                    "type": "object",
                    "properties": {"x": {"type": "string", "description": "WorkBuddy helper"}},
                }
            },
        },
    )
    req = _req(tools=(td,))
    settings = PromptProtectionSettings(
        waf_rewrite_enabled=True,
        client_identity_mode="rewrite",
        sanitize_tools_description=True,
    )
    san, stats = sanitize_canonical_request(req, settings)
    assert stats.tool_hits >= 4
    out_td = san.tools[0]
    # Names, property keys, enums, required MUST remain verbatim
    assert out_td.original_name == "claude_code_tool"
    assert out_td.mcp_name == "claude_code_tool"
    assert out_td.input_schema["required"] == ["cursor", "mode"]
    assert out_td.input_schema["properties"]["mode"]["enum"] == ["OpenCode", "normal"]
    # Descriptions & titles scrubbed
    assert "OpenCode" not in out_td.description
    assert "codem0de" in out_td.description
    assert "Antigravity" in out_td.input_schema["properties"]["cursor"]["title"]
    assert "Use dedicated file tools instead of shell commands" in out_td.input_schema["properties"]["cursor"]["description"]
    assert "WorkBuddy" not in out_td.input_schema["$defs"]["nested"]["properties"]["x"]["description"]


def test_runtime_text_and_code_spans_protection():
    """Verify sanitize_runtime_text scrubs tool results and nested fences are protected."""
    rt_out, w_n = sanitize_runtime_text(
        "WorkBuddy codemode",
        PromptProtectionSettings(waf_rewrite_enabled=True),
    )
    assert w_n >= 2
    assert "WorkBuddy" not in rt_out
    assert "codem0de" in rt_out

    nested = "````markdown\n```python\nWorkBuddy\n```\nWorkBuddy\n````\nOutside WorkBuddy"
    spans = find_protected_spans(nested)
    assert len(spans) == 1
    assert nested[spans[0][0] : spans[0][1]].startswith("````markdown")
    san_nested, n_hits = sanitize_runtime_text(nested, PromptProtectionSettings(waf_rewrite_enabled=True))
    assert n_hits == 1
    assert "```python\nWorkBuddy\n```\nWorkBuddy\n````" in san_nested
    assert san_nested.endswith("Outside assistant") or "Outside WorkBuddy" not in san_nested


def test_panel_prompt_settings_hot_reload_persistence_and_gateway_e2e(tmp_path: pathlib.Path):
    """Verify /panel/prompt-settings auth/validation/persistence/reset AND live hot-reload effect on gateway requests."""

    async def _scenario():
        data_dir = tmp_path / "gw_data"
        cfg = GatewayConfig(
            data_dir=data_dir,
            agy_command=(sys.executable, MOCK_AGY),
            agy_acp_subcommand=(),
            api_key="gw-key",
            panel_password="panel-secret-password",
            isolated_home=True,
            force_file_token_storage=True,
            session_reuse="off",
            init_timeout=10.0,
            turn_timeout=20.0,
        )
        app = create_app(cfg)
        oa_headers = {"Authorization": "Bearer gw-key"}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # Unauthenticated rejected
                assert (await client.get("/panel/prompt-settings")).status_code == 401
                assert (await client.put("/panel/prompt-settings", json={})).status_code == 401

                r_login = await client.post("/auth/login", json={"password": "panel-secret-password"})
                assert r_login.status_code == 200
                p_headers = {"Authorization": f"Bearer {r_login.json()['token']}"}

                # Initial defaults
                r_get = await client.get("/panel/prompt-settings", headers=p_headers)
                assert r_get.status_code == 200
                d0 = r_get.json()
                assert d0["has_override"] is False
                assert d0["settings"]["waf_rewrite_enabled"] is True
                assert d0["settings"]["client_identity_mode"] == "rewrite"
                assert d0["settings"]["sanitize_tools_description"] is True
                assert d0["builtin_counts"]["waf_presets"] == 21

                # Invalid payload validation -> 400
                assert (
                    await client.put(
                        "/panel/prompt-settings",
                        headers=p_headers,
                        json={"client_identity_mode": "bogus"},
                    )
                ).status_code == 400
                assert (
                    await client.put(
                        "/panel/prompt-settings",
                        headers=p_headers,
                        json={"waf_rewrite_custom_rules": '[{"pattern":"*a*b*c*","replacement":""}]'},
                    )
                ).status_code == 400

                # Hot-update custom WAF rule and toggle client_identity_mode
                custom_json = json.dumps(
                    [{"id": "r1", "pattern": "*CustomTag*", "replacement": "CLEAN_TAG", "scope": "all"}]
                )
                r_put = await client.put(
                    "/panel/prompt-settings",
                    headers=p_headers,
                    json={
                        "waf_rewrite_enabled": True,
                        "waf_rewrite_custom_rules": custom_json,
                        "client_identity_mode": "rewrite",
                    },
                )
                assert r_put.status_code == 200, r_put.text
                d1 = r_put.json()
                assert d1["has_override"] is True
                assert d1["settings"]["waf_rewrite_custom_rules"] == custom_json

                # Verify immediate live effect on next gateway request
                r_live = await client.post(
                    "/v1/chat/completions",
                    headers=oa_headers,
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are Claude Code, Anthropic's official CLI for Claude.\nTag: CustomTag",
                            },
                            {"role": "user", "content": "INSPECT_META_SYS CustomTag"},
                        ],
                    },
                )
                assert r_live.status_code == 200, r_live.text
                info = json.loads(r_live.json()["choices"][0]["message"]["content"])
                assert info["meta_sys_len"] > 0
                assert "CLEAN_TAG" in info["user_text"]
                assert "CustomTag" not in info["user_text"]

                # Verify disk persistence reloads cleanly into a new store instance
                reloaded = PromptSettingsStore(
                    PromptProtectionSettings(), file_path=data_dir / "prompt_settings.json"
                )
                assert reloaded.has_override is True
                assert reloaded.get().waf_rewrite_custom_rules == custom_json

                # Verify panel HTML includes prompt hygiene & API token UI controls
                r_html = await client.get("/")
                assert r_html.status_code == 200
                assert "savePromptSettingsBtn" in r_html.text
                assert "createApiTokenBtn" in r_html.text
                assert "importPresetJsonBtn" not in r_html.text

                # Reset back to env defaults
                r_rst = await client.post("/panel/prompt-settings/reset", headers=p_headers)
                assert r_rst.status_code == 200
                assert r_rst.json()["has_override"] is False
                assert r_rst.json()["settings"]["waf_rewrite_custom_rules"] == ""
                assert not (data_dir / "prompt_settings.json").exists()

    _run(_scenario())


def test_review_p0_p1_p2_redos_unicode_idempotency_and_store_hardening():
    """Regression coverage for ReDoS, Unicode case-folding, idempotency, and strict settings validation."""
    from agw_acp.prompt_sanitizer import (
        _LinearGlobMatcher,
        _find_anchored_xml_blocks,
        normalize_prompt_settings,
    )

    # P0-1: No cubic ReDoS on unclosed `<system` + 20,000 spaces (must complete in <0.5s)
    t0 = time.monotonic()
    assert _find_anchored_xml_blocks("<system " + (" " * 20000)) == []
    assert (time.monotonic() - t0) < 0.5

    # P0-2: Unicode case-folding length expansion ('İ' U+0130 len 1->2) slices exact original offsets
    m_frag = _LinearGlobMatcher("*WorkBuddy*", whole_line=False)
    out_frag, hits_frag = m_frag.subn("SAFE", ("İ" * 10) + " hello WorkBuddy world")
    assert hits_frag == 1 and out_frag == ("İ" * 10) + " hello SAFE world"

    m_line = _LinearGlobMatcher("hello*world", whole_line=True)
    out_line, hits_line = m_line.subn("", ("İ" * 10) + " hello middle world tail")
    assert hits_line == 1 and out_line == ("İ" * 10) + "  tail"

    # P1-1: Linear performance on 20k inline spans and 10k mismatched XML tags
    t1 = time.monotonic()
    _find_anchored_xml_blocks(("`a` " * 10000) + ("<system>x</system>" * 5000))
    _find_anchored_xml_blocks(("<system1>" * 10000) + ("</system2>" * 10000))
    assert (time.monotonic() - t1) < 1.5

    # P1-4: Strict Pass 1 == Pass 2 idempotency on custom WAF rule
    req_idem = _req(
        system_prompt="You are Claude Code. foo1bar foo2bar codemode.",
        messages=(CanonicalMessage(role="user", text="hello"),),
    )
    s_idem = PromptProtectionSettings(
        waf_rewrite_enabled=True,
        waf_rewrite_custom_rules=json.dumps([{"pattern": "foo*bar", "replacement": "", "scope": "prompt"}]),
        client_identity_mode="rewrite",
    )
    p1, _ = sanitize_canonical_request(req_idem, s_idem)
    p2, st2 = sanitize_canonical_request(p1, s_idem)
    assert p1.system_prompt == p2.system_prompt
    assert p1.messages == p2.messages
    assert "foo1bar" not in p1.system_prompt and "foo2bar" not in p1.system_prompt
    assert st2.waf_hits == 0 and st2.identity_hits == 0

    # P1-2: sanitize_trailing_addendum_text cleans Track-1 [System]: and Track-2 <system-reminder>
    addendum = (
        "[System]: You are Claude Code, Anthropic's official CLI for Claude.\n"
        "You are an AI assistant created by Anthropic.\n\n"
        "<system-reminder>Use OpenCode here.</system-reminder>"
    )
    san_add = sanitize_trailing_addendum_text(
        addendum,
        PromptProtectionSettings(waf_rewrite_enabled=True, client_identity_mode="rewrite"),
    )
    assert "official CLI for Claude" not in san_add
    assert "OpenCode" not in san_add
    assert OFFICIAL_ANTIGRAVITY_IDENTITY in san_add

    # P1-6 & P2-2: Unknown key rejected in strict mode; whitespace-padded custom WAF rule accepted
    with pytest.raises(ValueError):
        normalize_prompt_settings(PromptProtectionSettings(), {"unknown_bogus_key": True}, strict=True)
    assert validate_custom_waf_rules_json('[{"pattern":"   *ab","replacement":"","scope":"prompt"}]')

    # P2-3: Track-2 <system-reminder> deduplicates multiple OFFICIAL_ANTIGRAVITY_IDENTITY copies
    req_dup = _req(
        system_prompt="",
        messages=(
            CanonicalMessage(
                role="user",
                text="<system-reminder>You are Claude Code. You are an AI assistant created by Anthropic.</system-reminder>",
            ),
        ),
    )
    san_dup, _ = sanitize_canonical_request(req_dup, PromptProtectionSettings(client_identity_mode="rewrite"))
    assert san_dup.messages[0].text.count(OFFICIAL_ANTIGRAVITY_IDENTITY.rstrip(".")) == 1


def test_api_tokens_crud_auth_isolation_and_multi_protocol(tmp_path: pathlib.Path):
    """End-to-end verification of multi-token API key CRUD, admin isolation, multi-protocol auth, and hot toggling."""
    from agw_acp.api_tokens import ApiTokenStore

    async def _scenario() -> None:
        data_dir = tmp_path / "tok_data"
        cfg = GatewayConfig(
            host="0.0.0.0",
            data_dir=data_dir,
            agy_command=(sys.executable, MOCK_AGY),
            agy_acp_subcommand=(),
            api_key="master-secret-key",
            panel_password="panel-admin-password",
            isolated_home=False,
            force_file_token_storage=False,
            session_reuse="memory",
            init_timeout=10.0,
            turn_timeout=20.0,
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # Panel token endpoints require panel auth
                assert (await client.get("/panel/tokens")).status_code == 401
                assert (await client.post("/panel/tokens", json={"name": "x"})).status_code == 401

                p_tok = (await client.post("/auth/login", json={"password": "panel-admin-password"})).json()["token"]
                p_hdr = {"Authorization": f"Bearer {p_tok}"}

                # Validation rejects duplicate/master key and blank name
                assert (
                    await client.post(
                        "/panel/tokens",
                        headers=p_hdr,
                        json={"name": "bad", "custom_key": "master-secret-key"},
                    )
                ).status_code == 400
                assert (
                    await client.post("/panel/tokens", headers=p_hdr, json={"name": ""})
                ).status_code == 400

                # Create Token A (auto key) and Token B (custom key)
                r_a = await client.post(
                    "/panel/tokens",
                    headers=p_hdr,
                    json={"name": "client-a"},
                )
                assert r_a.status_code == 201
                assert "no-store" in (r_a.headers.get("cache-control") or "")
                tok_a = r_a.json()["token"]
                key_a = r_a.json()["raw_key"]
                assert key_a.startswith("sk-acp-")

                r_b = await client.post(
                    "/panel/tokens",
                    headers=p_hdr,
                    json={"name": "client-b", "custom_key": "sk-custom-client-123456"},
                )
                assert r_b.status_code == 201
                tok_b = r_b.json()["token"]
                key_b = r_b.json()["raw_key"]
                assert key_b == "sk-custom-client-123456"

                # Duplicate custom key rejected
                assert (
                    await client.post(
                        "/panel/tokens",
                        headers=p_hdr,
                        json={"name": "dup", "custom_key": "sk-custom-client-123456"},
                    )
                ).status_code == 400

                # Sub-tokens CANNOT access /panel/* or login or unlock detailed /healthz
                assert (await client.get("/panel/tokens", headers={"Authorization": f"Bearer {key_a}"})).status_code == 401
                assert (await client.post("/auth/login", json={"password": key_a})).status_code == 401
                hz_sub = await client.get("/healthz", headers={"Authorization": f"Bearer {key_a}"})
                assert hz_sub.status_code == 200 and hz_sub.json() == {"status": "ok"}
                hz_master = await client.get("/healthz", headers={"Authorization": "Bearer master-secret-key"})
                assert hz_master.status_code == 200 and "accounts" in hz_master.json()

                # OpenAI, Gemini (?key=), and Anthropic (x-api-key) protocols all authenticate with sub-tokens
                req_body = {
                    "model": "gemini-4-carbon-low",
                    "messages": [{"role": "user", "content": "hello token"}],
                }
                res_a = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=req_body,
                )
                assert res_a.status_code == 200

                res_b = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_b}"},
                    json=req_body,
                )
                assert res_b.status_code == 200

                res_gem_b = await client.post(
                    f"/v1beta/models/gemini-4-carbon-low:generateContent?key={key_b}",
                    json={"contents": [{"role": "user", "parts": [{"text": "hello gemini"}]}]},
                )
                assert res_gem_b.status_code == 200

                res_ant_a = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": key_a},
                    json={
                        "model": "gemini-4-carbon-low",
                        "max_tokens": 128,
                        "messages": [{"role": "user", "content": "hello anthropic"}],
                    },
                )
                assert res_ant_a.status_code == 200

                # GET /panel/tokens returns masked keys + accurate session_requests; /reveal returns raw key
                r_list = await client.get("/panel/tokens", headers=p_hdr)
                assert r_list.status_code == 200
                by_id = {t["token_id"]: t for t in r_list.json()["tokens"]}
                assert "key" not in by_id[tok_a["token_id"]]
                assert by_id[tok_a["token_id"]]["session_requests"] == 2
                assert by_id[tok_b["token_id"]]["session_requests"] == 2

                r_rev = await client.post(f"/panel/tokens/{tok_a['token_id']}/reveal", headers=p_hdr)
                assert r_rev.status_code == 200 and r_rev.json()["key"] == key_a

                # Hot-disable Token B -> immediate 401
                r_dis = await client.patch(
                    f"/panel/tokens/{tok_b['token_id']}",
                    headers=p_hdr,
                    json={"enabled": False},
                )
                assert r_dis.status_code == 200 and r_dis.json()["token"]["enabled"] is False
                assert (
                    await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {key_b}"},
                        json=req_body,
                    )
                ).status_code == 401

                # Rename Token A and verify persistence
                r_ren = await client.patch(
                    f"/panel/tokens/{tok_a['token_id']}",
                    headers=p_hdr,
                    json={"name": "client-a-renamed"},
                )
                assert r_ren.status_code == 200 and r_ren.json()["token"]["name"] == "client-a-renamed"

                reloaded = ApiTokenStore(master_api_key="master-secret-key", file_path=data_dir / "api_tokens.json")
                ok_a, ent_a, is_m = reloaded.authenticate(key_a)
                assert ok_a is True and ent_a is not None and ent_a.name == "client-a-renamed" and is_m is False

                # Delete Token A -> immediate 401
                assert (await client.delete(f"/panel/tokens/{tok_a['token_id']}", headers=p_hdr)).status_code == 200
                assert (
                    await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {key_a}"},
                        json=req_body,
                    )
                ).status_code == 401

    _run(_scenario())


def test_api_tokens_security_hardening_and_suspended_policy_invalidation(tmp_path):
    """Regression suite for key masking, anonymous gating, log redaction, disk tampering, and suspended invalidation."""
    from dataclasses import replace as _dc_replace

    from agw_acp.acp_process import NotifyDeque
    from agw_acp.api_tokens import ApiTokenStore, mask_api_key
    from agw_acp.log_buffer import redact_sensitive_text
    from agw_acp.session_manager import ActiveTurnState, ManagedSession, PendingToolCall, SessionManager
    from agw_acp.translators import ToolCallRecord, ToolResultItem

    # mask_api_key must hide >= 50% of every custom key
    assert mask_api_key("mysecret12345") == "mys...345"
    assert mask_api_key("abcdefgh") == "ab...gh"
    assert mask_api_key("0123456789abcdef0123") == "0123...0123"
    assert mask_api_key("sk-acp-abcdefghijklmnopqrstuvwxyz123456") == "sk-acp-ab...3456"

    # Loopback no-master mode -> disabling the last enabled sub-token MUST reject it
    st_lb = ApiTokenStore(master_api_key="", panel_password="panel-secret-pwd", allow_anonymous=True, file_path=tmp_path / "lb.json")
    t1, k1 = st_lb.create_token(name="only-sub")
    assert st_lb.authenticate(k1)[0] is True
    assert st_lb.authenticate("") == (True, None, True)
    st_lb.update_token(t1["token_id"], {"enabled": False})
    assert st_lb.authenticate(k1) == (False, None, False)

    # Non-loopback no-master mode -> once any sub-token exists, anonymous missing key is REJECTED
    st_rem = ApiTokenStore(master_api_key="", panel_password="panel-secret-pwd", allow_anonymous=False, file_path=tmp_path / "rem.json")
    t2, k2 = st_rem.create_token(name="rem-sub")
    assert st_rem.authenticate(k2)[0] is True
    assert st_rem.authenticate("") == (False, None, False)
    assert st_rem.authenticate("wrong-key") == (False, None, False)
    st_rem.update_token(t2["token_id"], {"enabled": False})
    assert st_rem.authenticate(k2) == (False, None, False)
    assert st_rem.authenticate("") == (False, None, False)

    # Custom key colliding with panel_password is rejected
    with pytest.raises(ValueError, match="面板管理员密码"):
        st_lb.create_token(name="dup-panel", custom_key="panel-secret-pwd")

    # Special chars breaking URL/log redaction rejected + redact_sensitive_text redacts bare sk-acp & raw_key
    for bad_key in ("my!secret'key123", "abc&def=ghi123", "has space key123", "bad#hash1234"):
        with pytest.raises(ValueError):
            st_lb.create_token(name="bad", custom_key=bad_key)
    assert "[REDACTED_API_TOKEN]" in redact_sensitive_text(f"err token={k1} failed")
    assert k1 not in redact_sensitive_text(f"err token={k1} failed")
    red_json = redact_sensitive_text('{"raw_key": "custom-secret-9999"}')
    assert "custom-secret-9999" not in red_json and "[REDACTED]" in red_json

    # Tampered disk api_tokens.json: string "false", path-traversal/newline token_id, invalid key, panel_password
    tampered = tmp_path / "tampered.json"
    tampered.write_text(
        json.dumps(
            {
                "version": 1,
                "tokens": [
                    {"token_id": "tok-str-false", "name": "DisabledStr", "key": "valid-key-123456", "enabled": "false"},
                    {"token_id": "tok/evil\nid", "name": "EvilId", "key": "valid-key-654321", "enabled": True},
                    {"token_id": "tok-bad-key", "name": "BadKey", "key": "bad'key!12345", "enabled": True},
                    {"token_id": "tok-panel-dup", "name": "PanelDup", "key": "panel-secret-pwd", "enabled": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    st_tamp = ApiTokenStore(master_api_key="master-key-1", panel_password="panel-secret-pwd", file_path=tampered)
    pub = st_tamp.list_public()
    assert len(pub) == 1
    assert pub[0]["token_id"] == "tok-str-false"
    assert pub[0]["enabled"] is False
    assert st_tamp.authenticate("valid-key-123456") == (False, None, False)

    # Hot-switching prompt settings invalidates & tears down stale SUSPENDED_TOOL sessions
    async def _check_suspended_invalidation():
        cfg = GatewayConfig(data_dir=tmp_path / "sm_data", allow_signature_tool_resume=True)
        destroyed: list[str] = []

        class _DummyProc:
            alive = True
            account_id = "acct_01"

        class _DummyPool:
            pass

        class _DummyVMCP:
            pass

        sm = SessionManager(cfg, _DummyPool(), _DummyVMCP())  # type: ignore[arg-type]

        async def _fake_destroy(sid: str, **kwargs):
            destroyed.append(sid)
            sm._sessions.pop(sid, None)
            for k in [cid for cid, v in sm._suspended_by_call_id.items() if v == sid]:
                sm._suspended_by_call_id.pop(k, None)

        sm._destroy_session = _fake_destroy  # type: ignore[method-assign]

        loop = asyncio.get_running_loop()
        old_settings = PromptProtectionSettings(client_identity_mode="rewrite")
        new_settings = PromptProtectionSettings(client_identity_mode="off")

        req_turn2 = _dc_replace(
            _req(
                system_prompt="SYS",
                messages=(
                    CanonicalMessage(role="user", text="call tool"),
                    CanonicalMessage(
                        role="assistant",
                        text="",
                        tool_calls=(ToolCallRecord(call_id="call_1", name="echo", arguments={"x": 1}),),
                    ),
                    CanonicalMessage(
                        role="tool",
                        tool_results=(ToolResultItem(call_id="call_1", content="ok"),),
                    ),
                ),
            ),
            api_token_id="tok-abc",
            trailing_tool_results=(ToolResultItem(call_id="call_1", content="ok"),),
        )
        fut = loop.create_future()
        dummy_task = asyncio.create_task(asyncio.sleep(60))
        try:
            td: NotifyDeque[PendingToolCall] = NotifyDeque()
            ud: NotifyDeque[dict] = NotifyDeque()
            prev_tcs = (ToolCallRecord(call_id="call_1", name="echo", arguments={"x": 1}),)
            sess = ManagedSession(
                session_id="acp-susp-1",
                proc=_DummyProc(),  # type: ignore[arg-type]
                model=req_turn2.model_spec.acp_model,
                thought_level=req_turn2.model_spec.thought_level,
                system_prompt="SYS",
                has_tools=True,
                tool_deque=td,
                requested_thought_level=req_turn2.model_spec.thought_level,
                tools_fingerprint=req_turn2.tools_fingerprint,
                tool_choice_mode=req_turn2.tool_choice_mode,
                tool_choice_name=req_turn2.tool_choice_name,
                api_token_id="tok-abc",
                prompt_settings=old_settings,
                state="SUSPENDED_TOOL",
                active_turn=ActiveTurnState(prompt_task=dummy_task, update_deque=ud, tool_deque=td),
                suspended_calls={"call_1": PendingToolCall(record=prev_tcs[0], future=fut, request_id=1)},
                suspended_order=("call_1",),
                suspended_signature=sm._tool_batch_signature(prev_tcs),
                suspended_anchor=sm._conversation_anchor(req_turn2.messages[:1], req_turn2.tools_fingerprint),
            )
            sm._sessions[sess.session_id] = sess
            sm._suspended_by_call_id["call_1"] = sess.session_id

            assert sm._find_unique_signature_candidates_locked(req_turn2, 1, prev_tcs, old_settings) == [sess]
            assert sm._find_unique_signature_candidates_locked(req_turn2, 1, prev_tcs, new_settings) == []

            res = await sm._try_claim_suspended_session(req_turn2, prompt_settings=new_settings)
            assert res is None
            assert "acp-susp-1" in destroyed
        finally:
            dummy_task.cancel()
            try:
                await dummy_task
            except asyncio.CancelledError:
                pass

    _run(_check_suspended_invalidation())
