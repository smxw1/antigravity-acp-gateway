"""Comprehensive tests for hot-switchable session caching profiles (standard / hybrid / pinned),
resident TTL=0 non-closing lifecycle, hybrid disk demotion & session/resume config re-sync,
low-memory soft demotion, zero-plaintext session_index.json persistence, image-window-invariant
prefix hashing, in-place thought_level switching, multi-account stickiness (prefer / strict),
cross-token tenant isolation, compaction-safe retirement, and panel hot-switch routes."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional

import httpx
import pytest

from agw_acp.account_manager import AccountManager
from agw_acp.acp_process import AcpProcessError, AcpProcessPool
from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.session_manager import ManagedSession, SessionManager, _ResumableSessionRef
from agw_acp.session_policy import (
    SESSION_POLICY_PRESETS,
    SessionPolicySettings,
    SessionPolicyStore,
    normalize_session_policy,
)
from agw_acp.translators import (
    CanonicalMessage,
    CanonicalRequest,
    ModelSpec,
    ToolDef,
    ToolNameMapper,
    parse_anthropic_request,
    parse_gemini_request,
    parse_openai_request,
)
from agw_acp.virtual_mcp import VirtualMCPServer

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())

TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


def _run(coro):
    return asyncio.run(coro)


def _make_cfg(tmp_path: pathlib.Path, **overrides: Any) -> GatewayConfig:
    params: Dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 0,
        "api_key": "test-session-key",
        "panel_password": "test-panel-password",
        "agy_command": (sys.executable, MOCK_AGY),
        "agy_acp_subcommand": (),
        "data_dir": tmp_path / "data",
        "isolated_home": True,
        "force_file_token_storage": True,
        "init_timeout": 15.0,
        "turn_timeout": 30.0,
    }
    params.update(overrides)
    return GatewayConfig(**params)


def test_session_policy_presets_validation_persistence_and_env(tmp_path: pathlib.Path, monkeypatch):
    store_path = tmp_path / "session_settings.json"
    store = SessionPolicyStore(SESSION_POLICY_PRESETS["hybrid"], file_path=store_path)
    assert store.has_override is False
    assert store.get().profile == "hybrid"
    assert store.get().session_reuse == "hybrid"
    assert store.get().idle_session_ttl == 180.0
    assert store.get().account_sticky_mode == "prefer"

    # Switch to pinned preset (TTL=0, tool_wait=0)
    p = store.update({"profile": "pinned"})
    assert p.profile == "pinned"
    assert p.idle_session_ttl == 0.0
    assert p.tool_wait_timeout == 0.0
    assert p.session_reuse == "hybrid"
    assert store.has_override is True
    assert store_path.is_file()

    # Preset expansion + explicit override yields "custom"
    c = store.update({"profile": "pinned", "account_sticky_mode": "strict"})
    assert c.profile == "custom"
    assert c.idle_session_ttl == 0.0
    assert c.account_sticky_mode == "strict"

    # Reload from disk preserves override
    reloaded = SessionPolicyStore(SESSION_POLICY_PRESETS["hybrid"], file_path=store_path)
    assert reloaded.has_override is True
    assert reloaded.get() == c

    # Switch back to standard original behavior
    s = store.update({"profile": "standard"})
    assert s.profile == "standard"
    assert s.session_reuse == "memory"
    assert s.account_sticky_mode == "off"
    assert s.tool_wait_timeout == 60.0
    assert s.persist_session_index is False

    # Strict validation rejects unknown key, bool-as-number, NaN, negative values, bad enum
    for bad in (
        {"unknown_key": 1},
        {"idle_session_ttl": True},
        {"max_idle_sessions": False},
        {"idle_session_ttl": float("nan")},
        {"idle_session_ttl": -1},
        {"session_reuse": "bogus"},
        {"account_sticky_mode": "always"},
        {"allow_thought_inplace_switch": "false"},
    ):
        with pytest.raises(ValueError):
            normalize_session_policy(SESSION_POLICY_PRESETS["hybrid"], bad, strict=True)

    # Reset deletes override file
    rst = store.reset()
    assert rst.profile == "hybrid"
    assert store.has_override is False
    assert not store_path.exists()

    # GatewayConfig.from_env() reads ACP_SESSION_PROFILE and allows explicit env overrides
    for k in (
        "ACP_SESSION_PROFILE",
        "ACP_SESSION_REUSE",
        "ACP_IDLE_SESSION_TTL",
        "ACP_TOOL_WAIT_TIMEOUT",
        "ACP_ACCOUNT_STICKY_MODE",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ACP_SESSION_PROFILE", "pinned")
    cfg_pin = GatewayConfig.from_env()
    assert cfg_pin.session_profile == "pinned"
    assert cfg_pin.idle_session_ttl == 0.0
    assert cfg_pin.tool_wait_timeout == 0.0
    assert cfg_pin.session_reuse == "hybrid"

    monkeypatch.setenv("ACP_ACCOUNT_STICKY_MODE", "strict")
    cfg_ovr = GatewayConfig.from_env()
    assert cfg_ovr.session_profile == "custom"
    assert cfg_ovr.idle_session_ttl == 0.0
    assert cfg_ovr.account_sticky_mode == "strict"

    monkeypatch.delenv("ACP_ACCOUNT_STICKY_MODE", raising=False)
    monkeypatch.setenv("ACP_SESSION_PROFILE", "standard")
    cfg_std = GatewayConfig.from_env()
    assert cfg_std.session_profile == "standard"
    assert cfg_std.session_reuse == "memory"
    assert cfg_std.account_sticky_mode == "off"
    assert cfg_std.tool_wait_timeout == 60.0


def test_prefix_hash_image_window_invariance_whitespace_and_tenant_root_key():
    def _img_url(tag: str) -> str:
        # Valid unique base64 payloads per turn (different trailing bytes)
        raw = base64.b64decode(TINY_PNG_B64) + tag.encode("ascii")
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    # Build Turn 5 (5 images -> 4 historical + latest = all 5 kept when history_keep_images=4)
    msgs_t4: List[Dict[str, Any]] = []
    for i in range(5):
        msgs_t4.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"turn {i}"},
                    {"type": "image_url", "image_url": {"url": _img_url(f"img{i}")}},
                ],
            }
        )
        if i < 4:
            msgs_t4.append({"role": "assistant", "content": f"reply {i}  "})

    req_t4 = parse_openai_request({"model": "gemini-4-carbon-low", "messages": msgs_t4}, history_keep_images=4)
    # Turn 6 appends assistant reply (with trailing whitespace stripped by client!) + 6th image -> turn 0 image pruned!
    msgs_t5 = list(msgs_t4) + [
        {"role": "assistant", "content": "reply 4"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "turn 5"},
                {"type": "image_url", "image_url": {"url": _img_url("img5")}},
            ],
        },
    ]
    req_t5 = parse_openai_request({"model": "gemini-4-carbon-high", "messages": msgs_t5}, history_keep_images=4)
    assert "[historical image omitted]" in req_t5.messages[0].text
    assert len(req_t5.messages[0].images) == 0

    h4 = req_t4.full_history_hash(
        assistant_text="reply 4  \n",
        include_thought_level=False,
        normalize_assistant_ws=True,
    )
    h5 = req_t5.prefix_hash(include_thought_level=False, normalize_assistant_ws=True)
    assert h4 == h5, "prefix_hash must stay invariant across image sliding window pruning, assistant rstrip, and thought change"

    # Cross-token tenant isolation on explicit client_session_key
    from dataclasses import replace

    r_a = replace(req_t5, api_token_id="tok-a", client_session_key="shared-session")
    r_b = replace(req_t5, api_token_id="tok-b", client_session_key="shared-session")
    assert r_a.conversation_root_key()[1] is True
    assert r_a.conversation_root_key()[0] != r_b.conversation_root_key()[0]

    # Single-turn without explicit key returns empty root key so one-off requests round-robin evenly
    req_single = parse_openai_request(
        {"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "ping"}]}
    )
    assert req_single.conversation_root_key() == ("", False)


def test_pinned_ttl_zero_hybrid_demote_low_mem_and_zero_plaintext_index(tmp_path: pathlib.Path):
    async def _scenario() -> None:
        cfg = _make_cfg(
            tmp_path,
            session_profile="pinned",
            session_reuse="hybrid",
            idle_session_ttl=0.0,
            resume_session_ttl=3600.0,
            tool_wait_timeout=0.0,
            min_available_memory_mib=512,
            persist_session_index=True,
        )
        from agw_acp.workspace import prepare_clean_environment

        prepare_clean_environment(cfg)
        policy_store = SessionPolicyStore(SESSION_POLICY_PRESETS["pinned"], file_path=cfg.data_dir / "session_settings.json")
        pool = AcpProcessPool(cfg, workspace_dir=cfg.resolved_workspace_dir, gemini_dir=cfg.resolved_gemini_dir, logs_dir=cfg.resolved_logs_dir)
        vmcp = VirtualMCPServer()
        sm = SessionManager(cfg, pool, vmcp, session_policy=policy_store)
        await vmcp.start()
        await sm.start()
        try:
            secret_prompt_phrase = "SUPER_SECRET_USER_PROMPT_NEVER_ON_DISK_98765"
            req1 = parse_openai_request(
                {"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": secret_prompt_phrase}]}
            )
            reply1_parts: List[str] = []
            sid1 = ""
            async for ev in sm.stream_turn(req1):
                if ev.kind == "text":
                    reply1_parts.append(ev.text)
                elif ev.kind == "done":
                    sid1 = ev.session_id
            assert sid1 and sid1 in sm._sessions
            assert sm._sessions[sid1].state == "IDLE"

            # 1) Pinned TTL=0: aging last_used by 10 hours must NOT expire the IDLE session
            sm._sessions[sid1].last_used = time.monotonic() - 36000.0
            sm._get_available_memory_mib = lambda: 4096  # type: ignore[method-assign]
            await sm._run_reaper_tick()
            assert sid1 in sm._sessions and sm._sessions[sid1].state == "IDLE"

            # 2) Low-memory watermark triggers soft demotion to `_resumable_by_history` in hybrid mode
            sm._get_available_memory_mib = lambda: 128  # type: ignore[method-assign]
            await sm._run_reaper_tick()
            assert sid1 not in sm._sessions
            assert len(sm._resumable_by_history) == 1
            assert sm.stats_snapshot()["cache"]["demoted_to_resume"] == 1
            assert sm.stats_snapshot()["cache"]["evicted_low_mem"] == 1

            # 3) Verify resume picks up the exact same session_id and re-syncs config
            reply1 = "".join(reply1_parts)
            req2 = parse_openai_request(
                {
                    "model": "gemini-4-carbon-high",
                    "messages": [
                        {"role": "user", "content": secret_prompt_phrase},
                        {"role": "assistant", "content": reply1 + "  "},
                        {"role": "user", "content": "follow up after demote"},
                    ],
                }
            )
            set_calls: List[tuple[str, str, str]] = []
            orig_proc = await pool.get_chat_process()
            orig_set_cfg = orig_proc.set_config_option

            async def _spy_set(sid: str, cid: str, val: str):
                set_calls.append((sid, cid, val))
                return await orig_set_cfg(sid, cid, val)

            orig_proc.set_config_option = _spy_set  # type: ignore[method-assign]
            sid2 = ""
            reply2_parts: List[str] = []
            async for ev in sm.stream_turn(req2):
                if ev.kind == "text":
                    reply2_parts.append(ev.text)
                elif ev.kind == "done":
                    sid2 = ev.session_id
            assert sid2 == sid1, f"Expected hybrid resume of {sid1}, got {sid2}"
            assert sm.stats_snapshot()["cache"]["resume_hit"] == 1
            assert any(cid == "thought_level" and val == "high" for _, cid, val in set_calls)

            # 4) In-place thought_level switch on warm RAM session keeps same session_id without cold rebuild
            set_calls.clear()
            req3 = parse_openai_request(
                {
                    "model": "gemini-4-carbon-low",
                    "messages": [
                        {"role": "user", "content": secret_prompt_phrase},
                        {"role": "assistant", "content": reply1},
                        {"role": "user", "content": "follow up after demote"},
                        {"role": "assistant", "content": "".join(reply2_parts)},
                        {"role": "user", "content": "switch back to low"},
                    ],
                }
            )
            sid3 = ""
            async for ev in sm.stream_turn(req3):
                if ev.kind == "done":
                    sid3 = ev.session_id
            assert sid3 == sid1
            assert sm.stats_snapshot()["cache"]["mem_hit"] == 1
            assert sm.stats_snapshot()["cache"]["thought_inplace_switches"] == 1
            assert any(cid == "thought_level" and val == "low" for _, cid, val in set_calls)
        finally:
            await sm.stop()
            await pool.close_all(retire=True)
            await vmcp.stop()

        # 5) Shutdown persisted session_index.json with ZERO prompt plaintext and reloads cleanly in a new SessionManager
        idx_path = cfg.data_dir / "session_index.json"
        assert idx_path.is_file()
        raw_idx = idx_path.read_text(encoding="utf-8")
        assert secret_prompt_phrase not in raw_idx
        assert "follow up after demote" not in raw_idx
        parsed = json.loads(raw_idx)
        assert parsed["version"] == 1
        assert len(parsed["resumable"]) == 1
        assert len(parsed["sticky"]) == 1

        pool2 = AcpProcessPool(cfg, workspace_dir=cfg.resolved_workspace_dir, gemini_dir=cfg.resolved_gemini_dir, logs_dir=cfg.resolved_logs_dir)
        vmcp2 = VirtualMCPServer()
        sm2 = SessionManager(cfg, pool2, vmcp2, session_policy=policy_store)
        await vmcp2.start()
        await sm2.start()
        try:
            assert len(sm2._resumable_by_history) == 1
            assert len(sm2._sticky_by_root) == 1
            flushed = await sm2.flush_idle_sessions(include_resumable=True, include_sticky=True)
            assert flushed["cleared_resumable"] == 1
            assert flushed["cleared_sticky"] == 1
        finally:
            await sm2.stop()
            await pool2.close_all(retire=True)
            await vmcp2.stop()

    _run(_scenario())


def test_account_stickiness_prefer_strict_compaction_and_panel_api(tmp_path: pathlib.Path):
    async def _scenario() -> None:
        cfg = _make_cfg(tmp_path, session_profile="hybrid")
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            am: AccountManager = app.state.account_manager
            sm: SessionManager = app.state.sessions
            await am.ensure_account_for_login(account_id="acct-1", label="A1")
            await am.mark_login_succeeded("acct-1", email="a1@example.test")
            await am.ensure_account_for_login(account_id="acct-2", label="A2")
            await am.mark_login_succeeded("acct-2", email="a2@example.test")

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                # Panel auth guard
                assert (await client.get("/panel/session-settings")).status_code == 401
                assert (await client.put("/panel/session-settings", json={"profile": "pinned"})).status_code == 401
                assert (await client.post("/panel/sessions/flush-idle", json={})).status_code == 401

                ptok = (await client.post("/auth/login", json={"password": "test-panel-password"})).json()["token"]
                phdr = {"Authorization": f"Bearer {ptok}"}
                ahdr = {"Authorization": "Bearer test-session-key"}

                # Reject invalid session policy updates -> 400
                assert (await client.put("/panel/session-settings", headers=phdr, json={"bogus": 1})).status_code == 400
                assert (await client.put("/panel/session-settings", headers=phdr, json={"flush_idle": "yes"})).status_code == 400

                # Switch live to pinned mode (TTL=0)
                r_pin = await client.put("/panel/session-settings", headers=phdr, json={"profile": "pinned"})
                assert r_pin.status_code == 200, r_pin.text
                assert r_pin.json()["settings"]["profile"] == "pinned"
                assert r_pin.json()["settings"]["idle_session_ttl"] == 0.0

                # Turn 1 with explicit X-ACP-Session-Key binds to an account
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={**ahdr, "X-ACP-Session-Key": "conv-sticky-1"},
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [
                            {"role": "system", "content": "SYS_MAIN"},
                            {"role": "user", "content": "WHOAMI_HOME turn 1"},
                        ],
                    },
                )
                assert r1.status_code == 200, r1.text
                acct_t1 = "acct-1" if "acct-1" in r1.json()["choices"][0]["message"]["content"] else "acct-2"
                assert len(sm._sessions) == 1

                # Turn 2 with diverged system prompt (forces cold miss) MUST still land on acct_t1 via prefer stickiness!
                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={**ahdr, "X-ACP-Session-Key": "conv-sticky-1"},
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [
                            {"role": "system", "content": "SYS_MAIN_V2"},
                            {"role": "user", "content": "WHOAMI_HOME turn 1"},
                            {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"]},
                            {"role": "user", "content": "WHOAMI_HOME turn 2"},
                        ],
                    },
                )
                assert r2.status_code == 200, r2.text
                assert acct_t1 in r2.json()["choices"][0]["message"]["content"]
                assert sm.stats_snapshot()["cache"]["sticky_cold_hit"] >= 1

                # Strict mode: cooldown on pinned account MUST NOT redirect to alternate account
                am._cooldown_until[acct_t1] = time.monotonic() + 120.0
                assert (
                    await client.put(
                        "/panel/session-settings",
                        headers=phdr,
                        json={"account_sticky_mode": "strict"},
                    )
                ).status_code == 200
                chosen_strict, _ = await am.select_pool_for_request(
                    sticky_account_id=acct_t1,
                    sticky_strict=True,
                )
                assert chosen_strict == acct_t1
                # Prefer mode: cooldown on pinned account seamlessly routes to the other healthy account
                chosen_prefer, _ = await am.select_pool_for_request(
                    sticky_account_id=acct_t1,
                    sticky_strict=False,
                )
                assert chosen_prefer != acct_t1

                # Clear cooldown and test compaction retirement vs side helper preservation
                am._cooldown_until.clear()
                assert (await client.post("/panel/sessions/flush-idle", headers=phdr, json={"include_resumable": True, "include_sticky": True})).status_code == 200

                long_hist = []
                for i in range(4):
                    long_hist.append({"role": "user", "content": f"step {i} " + ("x" * 1000)})
                    long_hist.append({"role": "assistant", "content": f"ans {i} " + ("y" * 1000)})
                long_hist.append({"role": "user", "content": "latest heavy prompt"})
                rc1 = await client.post(
                    "/v1/chat/completions",
                    headers={**ahdr, "X-ACP-Session-Key": "conv-compact-1"},
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": [{"type": "function", "function": {"name": "read_doc", "parameters": {"type": "object"}}}],
                        "messages": [{"role": "system", "content": "CODING_SYS"}, *long_hist],
                    },
                )
                assert rc1.status_code == 200, rc1.text
                heavy_sid = next(iter(sm._sessions.keys()))
                heavy_acct = sm._sessions[heavy_sid].account_id

                # Side single-turn title helper (no tools, different system prompt) must NOT retire heavy_sid
                r_side = await client.post(
                    "/v1/chat/completions",
                    headers={**ahdr, "X-ACP-Session-Key": "conv-compact-1"},
                    json={
                        "model": "gemini-4-carbon-low",
                        "messages": [
                            {"role": "system", "content": "TITLE_HELPER"},
                            {"role": "user", "content": "Summarize title"},
                        ],
                    },
                )
                assert r_side.status_code == 200, r_side.text
                assert heavy_sid in sm._sessions

                # Re-send compacted 2-message history matching tools + system -> retires heavy_sid on the same sticky account!
                # First point sticky binding's last_session_id back to heavy_sid only if overwritten by side helper? Wait:
                # Verify real behavior without monkeypatching: heavy_sid should be retired directly!
                rc2 = await client.post(
                    "/v1/chat/completions",
                    headers={**ahdr, "X-ACP-Session-Key": "conv-compact-1"},
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": [{"type": "function", "function": {"name": "read_doc", "parameters": {"type": "object"}}}],
                        "messages": [
                            {"role": "system", "content": "CODING_SYS"},
                            {"role": "user", "content": "Compacted summary of steps 0-3"},
                            {"role": "assistant", "content": "Understood."},
                            {"role": "user", "content": "Continue step 4"},
                        ],
                    },
                )
                assert rc2.status_code == 200, rc2.text
                assert heavy_sid not in sm._sessions, "Obsolete compacted session must be retired"
                assert sm.stats_snapshot()["cache"]["compaction_retired"] == 1
                newest = [s for s in sm._sessions.values() if s.has_tools]
                assert newest and newest[0].account_id == heavy_acct

                # Account teardown purges sticky bindings & resumable refs for that account
                await am.set_enabled(heavy_acct, False)
                assert all(b.account_id != heavy_acct for b in sm._sticky_by_root.values())

                # Reset session settings back to default + verify panel HTML & overview payload
                r_rst = await client.post("/panel/session-settings/reset", headers=phdr)
                assert r_rst.status_code == 200 and r_rst.json()["has_override"] is False
                ov = (await client.get("/panel/overview", headers=phdr)).json()
                assert ov["runtime"]["session_profile"] == "hybrid"
                assert "cache" in ov["sessions"]
                html_text = (await client.get("/")).text
                for dom_id in (
                    "saveSessionSettingsBtn",
                    "resetSessionSettingsBtn",
                    "flushIdleSessionsBtn",
                    "spPresetStandardBtn",
                    "spPresetHybridBtn",
                    "spPresetPinnedBtn",
                    "sessionCacheStatsLine",
                ):
                    assert dom_id in html_text, f"Missing DOM id {dom_id}"

    _run(_scenario())


def test_review_regressions_concurrency_parsing_and_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # P1-8 & P2-4: huge integer float overflow and profile=None rejected with ValueError (HTTP 400, not 500)
    base = SESSION_POLICY_PRESETS["hybrid"]
    with pytest.raises(ValueError):
        normalize_session_policy(base, {"idle_session_ttl": 10**309}, strict=True)
    with pytest.raises(ValueError):
        normalize_session_policy(base, {"profile": None}, strict=True)

    # P1-9: empty-string Docker Compose passthrough variables must not shadow ACP_SESSION_PROFILE
    monkeypatch.setenv("ACP_SESSION_PROFILE", "pinned")
    for env_key in (
        "ACP_SESSION_REUSE",
        "ACP_IDLE_SESSION_TTL",
        "ACP_RESUME_SESSION_TTL",
        "ACP_TOOL_WAIT_TIMEOUT",
        "ACP_ACCOUNT_STICKY_MODE",
        "ACP_ACCOUNT_STICKY_TTL",
        "ACP_MAX_IDLE_SESSIONS",
        "ACP_MIN_AVAILABLE_MEMORY_MIB",
        "ACP_ALLOW_THOUGHT_INPLACE_SWITCH",
        "ACP_PERSIST_SESSION_INDEX",
        "ACP_RETIRE_ON_COMPACTION",
    ):
        monkeypatch.setenv(env_key, "")
    cfg_env = GatewayConfig.from_env()
    assert cfg_env.session_profile == "pinned"
    assert cfg_env.idle_session_ttl == 0.0
    assert cfg_env.tool_wait_timeout == 0.0
    assert cfg_env.account_sticky_mode == "prefer"
    monkeypatch.setenv("ACP_SESSION_PROFILE", "standard")
    cfg_std = GatewayConfig.from_env()
    assert cfg_std.session_profile == "standard"
    assert cfg_std.session_reuse == "memory"
    assert cfg_std.account_sticky_mode == "off"

    # P1-12: literal user text "[historical image omitted]" remains prefix-hash-invariant after image pruning
    png_b64 = base64.b64encode(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )
    ).decode("ascii")
    literal_line = "[historical image omitted]"

    def _openai_hist(n_img_turns: int) -> CanonicalRequest:
        msgs: List[Dict[str, Any]] = []
        for i in range(n_img_turns):
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{literal_line}\nturn-{i}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                }
            )
            if i + 1 < n_img_turns:
                msgs.append({"role": "assistant", "content": f"ack-{i}"})
        return parse_openai_request({"model": "gemini-4-carbon-low", "messages": msgs}, history_keep_images=2)

    oa3 = _openai_hist(3)
    oa4 = _openai_hist(4)
    assert oa3.full_history_hash(assistant_text="ack-2") == oa4.prefix_hash()

    def _anth_hist(n_img_turns: int) -> CanonicalRequest:
        msgs: List[Dict[str, Any]] = []
        for i in range(n_img_turns):
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{literal_line}\nturn-{i}"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    ],
                }
            )
            if i + 1 < n_img_turns:
                msgs.append({"role": "assistant", "content": f"ack-{i}"})
        return parse_anthropic_request({"model": "gemini-4-carbon-low", "messages": msgs}, history_keep_images=2)

    an3 = _anth_hist(3)
    an4 = _anth_hist(4)
    assert an3.full_history_hash(assistant_text="ack-2") == an4.prefix_hash()

    def _gem_hist(n_img_turns: int) -> CanonicalRequest:
        contents: List[Dict[str, Any]] = []
        for i in range(n_img_turns):
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {"text": f"{literal_line}\nturn-{i}"},
                        {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                    ],
                }
            )
            if i + 1 < n_img_turns:
                contents.append({"role": "model", "parts": [{"text": f"ack-{i}"}]})
        return parse_gemini_request({"contents": contents}, model_id="gemini-4-carbon-low", history_keep_images=2)

    gm3 = _gem_hist(3)
    gm4 = _gem_hist(4)
    assert gm3.full_history_hash(assistant_text="ack-2") == gm4.prefix_hash()

    async def _async_checks() -> None:
        from agw_acp.acp_process import NotifyDeque

        cfg = _make_cfg(tmp_path / "async", session_profile="hybrid")
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            am: AccountManager = app.state.account_manager
            sm: SessionManager = app.state.sessions
            await am.ensure_account_for_login(account_id="acct-ok", label="OK")
            await am.mark_login_succeeded("acct-ok", email="ok@example.test")
            await am.ensure_account_for_login(account_id="acct-off", label="OFF")
            await am.mark_login_succeeded("acct-off", email="off@example.test")
            await am.set_enabled("acct-off", False)
            assert am.ready_account_ids_snapshot() == {"acct-ok"}

            # P1-4: corrupt/non-dict/NaN entries skipped with continue (not break), disabled account filtered out
            now_w = time.time()
            sm._index_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "saved_at_wall": now_w,
                        "resumable": [
                            "not-a-dict",
                            {"history_key": "hk-bad-int", "session_id": "s1", "account_id": "acct-ok", "created_at_wall": now_w, "msg_count": "oops"},
                            {"history_key": "hk-nan", "session_id": "s2", "account_id": "acct-ok", "created_at_wall": "nan"},
                            {"history_key": "hk-off", "session_id": "s3", "account_id": "acct-off", "created_at_wall": now_w},
                            {"history_key": "hk-good", "session_id": "s4", "account_id": "acct-ok", "created_at_wall": now_w, "msg_count": 2},
                        ],
                        "sticky": [
                            123,
                            {"root_key": "rk-bad", "account_id": "acct-ok", "updated_at_wall": now_w, "last_msg_count": "bad"},
                            {"root_key": "rk-inf", "account_id": "acct-ok", "updated_at_wall": "inf"},
                            {"root_key": "rk-off", "account_id": "acct-off", "updated_at_wall": now_w},
                            {"root_key": "rk-good", "account_id": "acct-ok", "updated_at_wall": now_w, "last_msg_count": 3},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sm._resumable_by_history.clear()
            sm._sticky_by_root.clear()
            sm._load_session_index_sync()
            assert list(sm._resumable_by_history.keys()) == ["hk-good"]
            assert list(sm._sticky_by_root.keys()) == ["rk-good"]

            # Re-enable second account for concurrency / strict / helper checks
            await am.set_enabled("acct-off", True)

            class _FakeProc:
                alive = True
                is_write_locked = False
                gemini_dir = None

                async def cancel_session(self, sid: str) -> None:
                    pass

                def __init__(self) -> None:
                    self.closed: List[str] = []
                    self.set_started = asyncio.Event()
                    self.set_gate = asyncio.Event()

                async def set_config_option(self, sid: str, cid: str, val: str) -> Dict[str, Any]:
                    self.set_started.set()
                    await self.set_gate.wait()
                    return {}

                async def close_session(self, sid: str) -> None:
                    self.closed.append(sid)

                def detach_session_deque(self, sid: str) -> None:
                    pass

            # P0-1: CancelledError during in-place thought_level switch destroys claimed session
            req_t1 = parse_openai_request(
                {"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "hello"}]}
            )
            req_t2_high = parse_openai_request(
                {
                    "model": "gemini-4-carbon-high",
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "world"},
                        {"role": "user", "content": "again"},
                    ],
                }
            )
            hk1 = req_t1.full_history_hash(assistant_text="world", include_thought_level=False, normalize_assistant_ws=True)
            fproc = _FakeProc()
            sess_c = ManagedSession(
                session_id="sess-cancel-thought",
                proc=fproc,  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                requested_thought_level="low",
                system_prompt="",
                has_tools=False,
                tool_deque=NotifyDeque(),
                account_id="acct-ok",
                state="IDLE",
                state_seq=1,
                history_hash=hk1,
                valid_thoughts={"low", "high"},
            )
            sm._sessions[sess_c.session_id] = sess_c
            sm._idle_by_history[hk1] = sess_c.session_id
            claim_task = asyncio.create_task(sm._try_claim_idle_session(req_t2_high))
            await fproc.set_started.wait()
            claim_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await claim_task
            assert sess_c.session_id not in sm._sessions
            assert sess_c.state == "CLOSED"
            assert fproc.closed == [sess_c.session_id]

            # P0-2: ABA state_seq stops demotion from closing an advanced session or publishing stale H1 ref
            aba_proc = _FakeProc()
            sess_aba = ManagedSession(
                session_id="sess-aba",
                proc=aba_proc,  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                requested_thought_level="low",
                system_prompt="",
                has_tools=False,
                tool_deque=NotifyDeque(),
                account_id="acct-ok",
                state="IDLE",
                state_seq=5,
                history_hash="H1",
            )
            sm._sessions["sess-aba"] = sess_aba
            sm._idle_by_history["H1"] = "sess-aba"
            sm._resumable_by_history.clear()
            orig_destroy = sm._destroy_session

            async def _interleave_destroy(sid: str, **kwargs: Any) -> bool:
                if sid == "sess-aba":
                    sess_aba.state = "RUNNING"
                    sess_aba.state_seq += 1
                    sess_aba.state = "IDLE"
                    sess_aba.state_seq += 1
                    sess_aba.history_hash = "H2"
                return await orig_destroy(sid, **kwargs)

            sm._destroy_session = _interleave_destroy  # type: ignore[method-assign]
            try:
                assert await sm._demote_or_destroy_idle_session("sess-aba", policy=SESSION_POLICY_PRESETS["hybrid"]) is False
            finally:
                sm._destroy_session = orig_destroy  # type: ignore[method-assign]
            assert "sess-aba" in sm._sessions
            assert sess_aba.history_hash == "H2"
            assert "H1" not in sm._resumable_by_history
            assert "sess-aba" not in sm._pending_demotions
            await sm._destroy_session("sess-aba", cancel_first=False)

            # P1-5: flush_idle_sessions(include_resumable=True) mid-demotion prevents stale ref resurrection
            close_started = asyncio.Event()
            close_release = asyncio.Event()

            class _SlowCloseProc(_FakeProc):
                async def close_session(self, sid: str) -> None:
                    close_started.set()
                    await close_release.wait()
                    self.closed.append(sid)

            sproc = _SlowCloseProc()
            sess_dem = ManagedSession(
                session_id="sess-demote-race",
                proc=sproc,  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                requested_thought_level="low",
                system_prompt="",
                has_tools=False,
                tool_deque=NotifyDeque(),
                account_id="acct-ok",
                state="IDLE",
                state_seq=2,
                history_hash="H-race",
            )
            sm._sessions["sess-demote-race"] = sess_dem
            sm._idle_by_history["H-race"] = "sess-demote-race"
            dem_task = asyncio.create_task(sm._demote_or_destroy_idle_session("sess-demote-race", policy=SESSION_POLICY_PRESETS["hybrid"]))
            await close_started.wait()
            await sm.flush_idle_sessions(include_resumable=True)
            close_release.set()
            assert await dem_task is True
            assert "H-race" not in sm._resumable_by_history

            # P1-10: helper failover to another account must NOT clobber main coding session sticky binding
            main_req = CanonicalRequest(
                protocol="openai",
                model_spec=ModelSpec(requested_model="gemini-4-carbon-low", acp_model="gemini-4-carbon", thought_level="low"),
                system_prompt="SYS_CODING_MAIN",
                messages=tuple(CanonicalMessage(role="user" if i % 2 == 0 else "assistant", text="x" * 2000) for i in range(5)),
                tools=(ToolDef(original_name="bash", mcp_name="vt__bash", description="run", input_schema={"type": "object"}),),
                tool_mapper=ToolNameMapper(server_name="vt"),
                stream=False,
                client_session_key="explicit-coding-root",
            )
            helper_req = CanonicalRequest(
                protocol="openai",
                model_spec=ModelSpec(requested_model="gemini-4-carbon-low", acp_model="gemini-4-carbon", thought_level="low"),
                system_prompt="SYS_TITLE_HELPER",
                messages=(CanonicalMessage(role="user", text="Generate a short title"),),
                tools=(),
                tool_mapper=ToolNameMapper(server_name="vt"),
                stream=False,
                client_session_key="explicit-coding-root",
            )
            root_k, root_exp = main_req.conversation_root_key()
            main_sess = ManagedSession(
                session_id="sess-main-heavy",
                proc=_FakeProc(),  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                system_prompt="SYS_CODING_MAIN",
                has_tools=True,
                tool_deque=NotifyDeque(),
                account_id="acct-ok",
                account_mgr_epoch=sm._account_epochs.get("acct-ok", 0),
                state="IDLE",
                conv_root_key=root_k,
                conv_root_explicit=root_exp,
            )
            helper_sess = ManagedSession(
                session_id="sess-helper-failover",
                proc=_FakeProc(),  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                system_prompt="SYS_TITLE_HELPER",
                has_tools=False,
                tool_deque=NotifyDeque(),
                account_id="acct-off",
                account_mgr_epoch=sm._account_epochs.get("acct-off", 0),
                state="IDLE",
                conv_root_key=root_k,
                conv_root_explicit=root_exp,
            )
            sm._sessions[main_sess.session_id] = main_sess
            sm._sticky_by_root.clear()
            await sm._record_sticky_binding(main_sess, main_req, policy=SESSION_POLICY_PRESETS["hybrid"])
            await sm._record_sticky_binding(helper_sess, helper_req, policy=SESSION_POLICY_PRESETS["hybrid"])
            binding = sm._sticky_by_root[root_k]
            assert binding.account_id == "acct-ok"
            assert binding.last_session_id == "sess-main-heavy"

            # P1-10: sticky=off with retire_on_compaction=True still retires 1-turn tool-enabled explicit-key compaction
            compact_1turn = CanonicalRequest(
                protocol="openai",
                model_spec=ModelSpec(requested_model="gemini-4-carbon-low", acp_model="gemini-4-carbon", thought_level="low"),
                system_prompt="SYS_CODING_MAIN_NEW_TS",
                messages=(CanonicalMessage(role="user", text="Summary of previous context"),),
                tools=main_req.tools,
                tool_mapper=ToolNameMapper(server_name="vt"),
                stream=False,
                client_session_key="explicit-coding-root",
            )
            no_sticky_policy = SessionPolicySettings(
                profile="custom",
                session_reuse="hybrid",
                account_sticky_mode="off",
                retire_on_compaction=True,
            )
            await sm._record_sticky_binding(main_sess, main_req, policy=no_sticky_policy)
            retired = await sm._maybe_retire_compacted_session(
                compact_1turn,
                has_tools=True,
                conv_root_key=root_k,
                conv_root_explicit=True,
                policy=no_sticky_policy,
            )
            assert retired is True
            assert "sess-main-heavy" not in sm._sessions

            # P1-3: strict mode does NOT fail over to alternate account when warm reused session throws pre-output 429
            sm.session_policy.update({"profile": "pinned", "account_sticky_mode": "strict"})
            warm_proc = _FakeProc()
            warm_req_t2 = parse_openai_request(
                {
                    "model": "gemini-4-carbon-low",
                    "messages": [
                        {"role": "user", "content": "strict warm 1"},
                        {"role": "assistant", "content": "strict reply 1"},
                        {"role": "user", "content": "strict warm 2"},
                    ],
                }
            )
            warm_sess = ManagedSession(
                session_id="sess-strict-warm",
                proc=warm_proc,  # type: ignore[arg-type]
                model="gemini-4-carbon",
                thought_level="low",
                requested_thought_level="low",
                system_prompt="",
                has_tools=False,
                tool_deque=NotifyDeque(),
                account_id="acct-ok",
                account_mgr_epoch=sm._account_epochs.get("acct-ok", 0),
                state="IDLE",
                history_hash=warm_req_t2.prefix_hash(include_thought_level=False, normalize_assistant_ws=True),
            )
            sm._sessions[warm_sess.session_id] = warm_sess
            sm._idle_by_history[warm_sess.history_hash] = warm_sess.session_id  # type: ignore[index]
            created_cold: List[str] = []

            async def _fail_429_turn(*args: Any, **kwargs: Any):
                raise AcpProcessError("RESOURCE_EXHAUSTED 429", code=429)
                yield  # pragma: no cover

            async def _spy_create(*args: Any, **kwargs: Any):
                created_cold.append("called")
                raise AssertionError("strict sticky mode must not fail over from warm reused session on 429")

            def _attach_deque(sid: str) -> Any:
                return NotifyDeque()

            async def _fake_prompt(sid: str, blocks: Any, *, timeout: Any = None) -> Dict[str, Any]:
                raise AcpProcessError("RESOURCE_EXHAUSTED 429", code=429)

            warm_proc.attach_session_deque = _attach_deque  # type: ignore[attr-defined]
            warm_proc.prompt = _fake_prompt  # type: ignore[attr-defined]

            orig_run_turn = sm._consume_active_turn
            orig_create = sm._create_session
            sm._consume_active_turn = _fail_429_turn  # type: ignore[method-assign]
            sm._create_session = _spy_create  # type: ignore[method-assign]
            try:
                with pytest.raises(AcpProcessError) as exc_info:
                    async for _ in sm.stream_turn(warm_req_t2):
                        pass
                assert exc_info.value.code == 429
                assert created_cold == []
            finally:
                sm._consume_active_turn = orig_run_turn  # type: ignore[method-assign]
                sm._create_session = orig_create  # type: ignore[method-assign]
                await sm._destroy_session(warm_sess.session_id, cancel_first=True)

    _run(_async_checks())
