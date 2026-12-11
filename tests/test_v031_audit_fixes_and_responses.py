"""Regression tests for v0.3.1 native OpenAI Responses API (/v1/responses) and triple-audit P1/P2 fixes."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List

import httpx
import pytest
from starlette.requests import Request

from agw_acp.account_manager import AccountManager, AccountRecord
from agw_acp.acp_process import AcpProcess, AcpProcessError, NotifyDeque, _build_subprocess_env, resolve_command_argv
from agw_acp.api_tokens import ApiTokenStore
from agw_acp.app import create_app
from agw_acp.cleanup import run_storage_cleanup
from agw_acp.config import GatewayConfig
from agw_acp.panel_auth import PanelAuthManager
from agw_acp.prompt_sanitizer import _LinearGlobMatcher
from agw_acp.session_manager import ActiveTurnState, ManagedSession, SessionManager, TurnEvent
from agw_acp.session_policy import SessionPolicySettings
from agw_acp.stats import StatsCollector
from agw_acp.translators import (
    CanonicalMessage,
    CanonicalRequest,
    ModelSpec,
    ToolCallRecord,
    ToolDef,
    ToolNameMapper,
    ToolResultItem,
    UsageStats,
    parse_anthropic_request,
    parse_openai_request,
    parse_openai_responses_request,
    sanitize_json_schema,
)
from agw_acp.virtual_mcp import PendingToolCall

MOCK_SCRIPT = pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py"


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _make_cfg(tmp_path: pathlib.Path, **overrides: Any) -> GatewayConfig:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    defaults: Dict[str, Any] = dict(
        host="127.0.0.1",
        port=18799,
        api_key="test-v031-key",
        panel_password="test-panel-password",
        agy_command=(sys.executable, str(MOCK_SCRIPT)),
        data_dir=data_dir,
        turn_timeout=30.0,
        init_timeout=15.0,
        sse_keepalive_interval=0.0,
        stream_pre_header_timeout=5.0,
    )
    defaults.update(overrides)
    return GatewayConfig(**defaults)


def _parse_sse_events(body: str) -> List[tuple[str, Dict[str, Any]]]:
    events: List[tuple[str, Dict[str, Any]]] = []
    cur_ev = ""
    data_lines: List[str] = []
    for raw_line in body.splitlines():
        if not raw_line:
            if data_lines:
                events.append((cur_ev, json.loads("\n".join(data_lines))))
            cur_ev = ""
            data_lines = []
        elif raw_line.startswith("event:"):
            cur_ev = raw_line[6:].strip()
        elif raw_line.startswith("data:"):
            data_lines.append(raw_line[5:].strip())
    if data_lines:
        events.append((cur_ev, json.loads("\n".join(data_lines))))
    return events


def test_native_openai_responses_endpoint_sync_stream_tools_and_validation(tmp_path: pathlib.Path):
    async def _scenario() -> None:
        cfg = _make_cfg(tmp_path, session_profile="hybrid")
        app = create_app(cfg)
        hdr = {"Authorization": "Bearer test-v031-key"}
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                # /healthz reflects hot-switched session_reuse live
                app.state.sessions.session_policy.update({"session_reuse": "resume"})
                hz_live = (await client.get("/healthz", headers=hdr)).json()
                assert hz_live["session_reuse"] == "resume"
                app.state.sessions.session_policy.reset()

                # Auth enforced
                assert (await client.post("/v1/responses", json={"input": "hi"})).status_code == 401

                # Validation rejects previous_response_id, conversation, non-bool stream, missing input
                for bad in (
                    {"input": "hi", "previous_response_id": "resp_123"},
                    {"input": "hi", "conversation": "conv_123"},
                    {"input": "hi", "stream": "yes"},
                    {"instructions": 123, "input": "hi"},
                    {},
                ):
                    rb = await client.post("/v1/responses", headers=hdr, json=bad)
                    assert rb.status_code == 400, (bad, rb.status_code, rb.text)

                # Non-streaming response object
                r1 = await client.post(
                    "/v1/responses",
                    headers=hdr,
                    json={
                        "model": "gemini-4-carbon",
                        "instructions": "Be terse.",
                        "reasoning": {"effort": "medium"},
                        "prompt_cache_key": "codex-thread-1",
                        "input": "hello responses",
                    },
                )
                assert r1.status_code == 200, r1.text
                d1 = r1.json()
                assert d1["id"].startswith("resp_")
                assert d1["object"] == "response"
                assert d1["status"] == "completed"
                assert d1["output_text"]
                assert any(item["type"] == "message" and item["role"] == "assistant" for item in d1["output"])
                assert d1["usage"]["total_tokens"] == d1["usage"]["input_tokens"] + d1["usage"]["output_tokens"]
                assert "cached_tokens" in d1["usage"]["input_tokens_details"]
                assert "reasoning_tokens" in d1["usage"]["output_tokens_details"]

                # Streaming SSE event sequence & monotonic sequence_number
                r_sse = await client.post(
                    "/v1/responses",
                    headers=hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "stream": True,
                        "input": [{"role": "user", "content": [{"type": "input_text", "text": "stream hello"}]}],
                    },
                )
                assert r_sse.status_code == 200, r_sse.text
                evs = _parse_sse_events(r_sse.text)
                names = [n for n, _ in evs]
                assert names[0] == "response.created"
                assert names[1] == "response.in_progress"
                assert "response.output_text.delta" in names
                assert names[-1] == "response.completed"
                seqs = [p["sequence_number"] for _, p in evs]
                assert seqs == list(range(len(evs)))
                delta_joined = "".join(p["delta"] for n, p in evs if n == "response.output_text.delta")
                assert delta_joined == evs[-1][1]["response"]["output_text"]

                # Tool call round-trip via mock CALL_TOOL trigger
                tool_def = {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Lookup weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                }
                rt1 = await client.post(
                    "/v1/responses",
                    headers=hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "stream": True,
                        "tools": [tool_def],
                        "tool_choice": {"type": "function", "name": "get_weather"},
                        "input": "CALL_TOOL_SINGLE get_weather Tokyo",
                    },
                )
                assert rt1.status_code == 200, rt1.text
                tevs = _parse_sse_events(rt1.text)
                tnames = [n for n, _ in tevs]
                assert "response.function_call_arguments.done" in tnames
                assert tnames[-1] == "response.completed"
                fc_items = [it for it in tevs[-1][1]["response"]["output"] if it["type"] == "function_call"]
                assert len(fc_items) == 1
                fc = fc_items[0]
                assert fc["name"] == "get_weather"

                rt2 = await client.post(
                    "/v1/responses",
                    headers=hdr,
                    json={
                        "model": "gemini-4-carbon-low",
                        "tools": [tool_def],
                        "input": [
                            {"role": "user", "content": "CALL_TOOL_SINGLE get_weather Tokyo"},
                            {
                                "type": "function_call",
                                "call_id": fc["call_id"],
                                "name": fc["name"],
                                "arguments": fc["arguments"],
                            },
                            {
                                "type": "function_call_output",
                                "call_id": fc["call_id"],
                                "output": "Sunny 24C",
                            },
                        ],
                    },
                )
                assert rt2.status_code == 200, rt2.text
                assert "Sunny 24C" in rt2.json()["output_text"]

    _run(_scenario())


def test_translators_sanitizer_tokens_panel_auth_env_cleanup_and_bump(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # sanitize_json_schema: filters required when properties truncated; preserves root array when force_root_object=False
    trunc = sanitize_json_schema(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}},
            "required": ["a", "b", "c"],
        },
        max_nodes=2,
    )
    assert set(trunc.get("required", [])).issubset(set(trunc.get("properties", {}).keys()))
    arr = sanitize_json_schema({"type": "array", "items": {"type": "string"}}, force_root_object=False)
    assert arr == {"type": "array", "items": {"type": "string"}}
    obj = sanitize_json_schema({"type": "array", "items": {"type": "string"}}, force_root_object=True)
    assert obj["type"] == "object"

    # Responses text.format preserves top-level array schema inside system directive
    resp_req = parse_openai_responses_request(
        {
            "model": "gemini-4-carbon",
            "reasoning": {"effort": "high"},
            "text": {"format": {"type": "json_schema", "name": "tags", "schema": {"type": "array", "items": {"type": "string"}}}},
            "input": "list tags",
        }
    )
    assert resp_req.model_spec.thought_level == "high"
    assert '"type": "array"' in resp_req.response_format_instruction

    # Flat tool_calls preserves top-level arguments, deterministic fallback IDs keep prefix hash stable, legacy function_call aligns
    flat_payload = {
        "model": "gemini-4-carbon-low",
        "messages": [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "bash", "arguments": '{"cmd":"ls"}'}]},
            {"role": "tool", "tool_call_id": "call_1_0", "content": "ok"},
            {"role": "user", "content": "next"},
        ],
    }
    p1 = parse_openai_request(flat_payload)
    p2 = parse_openai_request(flat_payload)
    assert p1.messages[1].tool_calls[0].arguments == {"cmd": "ls"}
    assert p1.messages[1].tool_calls[0].call_id == "call_1_0"
    assert p1.prefix_hash() == p2.prefix_hash()

    leg = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "", "function_call": {"name": "lookup", "arguments": "{}"}},
                {"role": "function", "name": "lookup", "content": "42"},
            ],
        }
    )
    assert leg.messages[1].tool_calls[0].call_id == "call_lookup"
    assert leg.messages[2].tool_results[0].call_id == "call_lookup"

    anth_payload = {
        "model": "gemini-4-carbon-low",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "name": "read", "input": {"p": "x"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1_0", "content": "ok"}]},
        ],
    }
    a1 = parse_anthropic_request(anth_payload)
    a2 = parse_anthropic_request(anth_payload)
    assert a1.messages[1].tool_calls[0].call_id == "toolu_1_0"
    assert a1.prefix_hash() == a2.prefix_hash()

    # _LinearGlobMatcher handles length-expanding Unicode lowercase ('İ' -> 'i\u0307')
    assert _LinearGlobMatcher("ai", whole_line=False).subn("X", "A\u0130B") == ("XB", 1)
    assert _LinearGlobMatcher("i", whole_line=False).subn("X", "\u0130") == ("X", 1)

    # ApiTokenStore: non-loopback without master key stays fail-closed even after deleting last sub-token
    store = ApiTokenStore(master_api_key="", panel_password="secret", allow_anonymous=False, file_path=tmp_path / "tok.json")
    assert store.authenticate("") == (False, None, False)
    assert store.authenticate("random") == (False, None, False)
    tok, raw_k = store.create_token(name="temp")
    assert store.authenticate(raw_k)[0] is True
    assert store.delete_token(tok["token_id"])["deleted"] is True
    assert store.authenticate("") == (False, None, False)
    assert store.authenticate("random") == (False, None, False)

    # PanelAuthManager: expired agwsess_* token must not trigger direct-password IP failure lockout
    cfg_auth = _make_cfg(tmp_path / "auth", panel_allow_direct_password=True)
    pm = PanelAuthManager(cfg_auth)
    issued, _ = pm.issue_session()
    assert issued.startswith("agwsess_")
    pm.revoke_session(issued)
    req_fake = Request({"type": "http", "client": ("10.1.2.3", 5555), "headers": []})
    for _ in range(20):
        ok, err = pm.authenticate_presented(req_fake, issued)
        assert ok is False and err is None
    assert pm.check_rate_limit(req_fake) is None

    # _build_subprocess_env strips inherited proxies when proxy_url is empty, keeps loopback NO_PROXY
    monkeypatch.setenv("HTTP_PROXY", "http://inherited:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://inherited:8080")
    monkeypatch.setenv("ALL_PROXY", "socks5://inherited:1080")
    env_direct = _build_subprocess_env(_make_cfg(tmp_path / "env", proxy_url=""))
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        assert k not in env_direct
    assert "127.0.0.1" in env_direct["NO_PROXY"]

    # resolve_command_argv wraps Windows .cmd/.bat shims via cmd.exe /d /c call (preserves multiple quoted paths with spaces)
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        mp.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
        wrapped = resolve_command_argv([r"C:\Program Files\fake agy\agy.cmd", "acp", "--gemini-dir", r"C:\Users\My User\g"])
    assert wrapped[:4] == [r"C:\Windows\System32\cmd.exe", "/d", "/c", "call"]
    assert wrapped[4:] == [r"C:\Program Files\fake agy\agy.cmd", "acp", "--gemini-dir", r"C:\Users\My User\g"]

    # run_storage_cleanup groups SQLite WAL siblings together so fresh .db-wal protects old .db
    cfg_cln = _make_cfg(tmp_path / "cln", cleanup_retention_days=3.0)
    conv_dir = cfg_cln.resolved_gemini_dir / "antigravity-cli" / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    old_ts = now_ts - 5 * 86400.0
    db_file = conv_dir / "sess123.db"
    wal_file = conv_dir / "sess123.db-wal"
    db_file.write_bytes(b"db")
    wal_file.write_bytes(b"wal")
    os.utime(db_file, (old_ts, old_ts))
    os.utime(wal_file, (now_ts - 60.0, now_ts - 60.0))
    rep1 = run_storage_cleanup(cfg_cln, now_ts=now_ts)
    assert rep1.removed_conversation_files == 0
    assert db_file.exists() and wal_file.exists()
    os.utime(wal_file, (old_ts, old_ts))
    rep2 = run_storage_cleanup(cfg_cln, now_ts=now_ts)
    assert rep2.removed_conversation_files == 2
    assert not db_file.exists() and not wal_file.exists()

    # bump_version.py --agy standalone updates AGY_VERSION instead of silently checking
    fake_repo = tmp_path / "repo"
    (fake_repo / "agw_acp").mkdir(parents=True)
    (fake_repo / "scripts").mkdir(parents=True)
    src_bump = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "bump_version.py"
    dst_bump = fake_repo / "scripts" / "bump_version.py"
    dst_bump.write_text(src_bump.read_text(encoding="utf-8"), encoding="utf-8")
    (fake_repo / "agw_acp" / "__init__.py").write_text('__version__ = "0.3.1"\n', encoding="utf-8")
    (fake_repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "0.3.1"\n', encoding="utf-8")
    (fake_repo / "Dockerfile").write_text("ARG AGY_VERSION=1.5.26\n", encoding="utf-8")
    (fake_repo / "docker-compose.yml").write_text('AGY_VERSION: "${AGY_VERSION:-1.5.26}"\n', encoding="utf-8")
    (fake_repo / ".env.example").write_text("# AGY_VERSION=1.5.26\n", encoding="utf-8")
    proc_r = subprocess.run([sys.executable, str(dst_bump), "--agy", "1.5.99"], capture_output=True, text=True, check=False)
    assert proc_r.returncode == 0, proc_r.stderr
    assert "1.5.99" in (fake_repo / "Dockerfile").read_text(encoding="utf-8")
    assert "1.5.99" in (fake_repo / "docker-compose.yml").read_text(encoding="utf-8")
    assert "1.5.99" in (fake_repo / ".env.example").read_text(encoding="utf-8")


def test_account_session_acp_close_and_stats_regressions(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    async def _scenario() -> None:
        # 1) AccountManager batch_toggle recovery, delete epoch bump, ban epoch fence, OSError rollback, strict exclude, login flow fence, quota families
        cfg = _make_cfg(tmp_path / "am", host="0.0.0.0", api_key="", panel_password="panel-secret")
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            am: AccountManager = app.state.account_manager
            sm: SessionManager = app.state.sessions
            await am.ensure_account_for_login(account_id="acct-a", label="A")
            await am.mark_login_succeeded("acct-a", email="a@example.test")
            am.set_active_login_flow("acct-a", "flow-new")
            await am.mark_login_failed("acct-a", "stale error", expected_flow_id="flow-old")
            assert am._accounts["acct-a"].last_error == ""
            # Even after active login flow map is cleared (cur_fid is None), stale expected_flow_id MUST be ignored
            am._active_login_flows.pop("acct-a", None)
            await am.mark_login_failed("acct-a", "late stale error", expected_flow_id="flow-old")
            assert am._accounts["acct-a"].last_error == ""

            ep0 = am.get_account_state_epoch("acct-a")
            assert await am.disable_account_for_upstream_ban("acct-a", reason="suspended") is True
            ep1 = am.get_account_state_epoch("acct-a")
            assert ep1 > ep0
            assert am._accounts["acct-a"].status == "error" and not am._accounts["acct-a"].enabled

            am._cooldown_until["acct-a"] = time.monotonic() + 300.0
            res_bt = await am.batch_toggle_accounts(["acct-a"], True)
            assert res_bt["succeeded"] == 1
            assert am._accounts["acct-a"].enabled is True
            assert am._accounts["acct-a"].status == "ready"
            assert am._accounts["acct-a"].last_error == ""
            assert "acct-a" not in am._cooldown_until
            assert am.get_account_state_epoch("acct-a") > ep1

            # allow_excluded_fallback=False raises 503 when only ready account is excluded
            with pytest.raises(AcpProcessError) as exc_ex:
                await am.select_pool_for_request(exclude_account_ids={"acct-a"}, allow_excluded_fallback=False)
            assert exc_ex.value.code == 503

            # Gemini Pro quota summary must not suppress Gemini Flash model_group
            from datetime import datetime, timedelta, timezone

            future_rt = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
            am._accounts["acct-a"].quota_snapshot = {
                "success": True,
                "groups": [{"displayName": "Gemini Pro", "buckets": [{"remainingFraction": 0.0, "resetTime": future_rt}]}],
                "model_groups": [{"groupKey": "gemini-flash", "displayName": "Gemini Flash", "remainingFraction": 0.0, "resetTime": future_rt}],
            }
            dist = await am.quota_health_distribution()
            labels = {r["group"] for r in dist["rows"]}
            assert "Gemini Pro" in labels and "Gemini Flash" in labels

            # Registry OSError rollback preserves memory & slot dir and panel route returns 503 JSON
            slot_dir = am._accounts_root / "acct-a"
            slot_dir.mkdir(parents=True, exist_ok=True)
            marker = slot_dir / "keep.txt"
            marker.write_text("ok", encoding="utf-8")
            orig_persist = am._persist_registry_async

            async def _boom_persist(*args: Any, raise_on_error: bool = False, **kwargs: Any) -> None:
                if raise_on_error:
                    raise OSError("disk full")

            am._persist_registry_async = _boom_persist  # type: ignore[method-assign]
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                ptok = (await client.post("/auth/login", json={"password": "panel-secret"})).json()["token"]
                phdr = {"Authorization": f"Bearer {ptok}"}
                r_del = await client.delete("/panel/accounts/acct-a", headers=phdr)
                assert r_del.status_code == 503
                assert "acct-a" in am._accounts
                assert marker.exists()

                r_tog = await client.post("/panel/accounts/batch/toggle", headers=phdr, json={"account_ids": ["acct-a"], "enabled": False})
                assert r_tog.status_code == 503
                assert am._accounts["acct-a"].enabled is True

                # /healthz on non-loopback without ACP_API_KEY hides details when panel_password is set (even from 127.0.0.1 proxy)
                hz_anon = (await client.get("/healthz")).json()
                assert hz_anon == {"status": "ok"}
                hz_panel = (await client.get("/healthz", headers={"Authorization": "Bearer panel-secret"})).json()
                assert hz_panel == {"status": "ok"}

                # panel_test_account_message does not coerce bool timeout=true into 1.0/5.0
                seen_timeouts: List[float] = []

                async def _spy_test_msg(account_id: str, *, model: str = "", message: str = "", timeout: float = 45.0):
                    seen_timeouts.append(timeout)
                    return {"success": True}

                am.test_account_message = _spy_test_msg  # type: ignore[method-assign]
                r_tm = await client.post("/panel/accounts/acct-a/test-message", headers=phdr, json={"timeout": True})
                assert r_tm.status_code == 200
                assert seen_timeouts == [45.0]
            am._persist_registry_async = orig_persist  # type: ignore[method-assign]

            # delete_account bumps _state_epochs
            ep_before_del = am.get_account_state_epoch("acct-a")
            await am.delete_account("acct-a")
            assert am.get_account_state_epoch("acct-a") > ep_before_del

            # 2) SessionManager: stale session_index.json removed on flush when persist_session_index=False
            sm._index_path.write_text('{"version":1,"resumable":[],"sticky":[]}', encoding="utf-8")
            sm.session_policy.update({"persist_session_index": False})
            await sm.flush_idle_sessions(include_resumable=True)
            assert not sm._index_path.exists()

            # 3) SessionManager reaper: off kills IDLE even with ttl=0; hot-switched tool_wait_timeout & partial cancel (any) kill SUSPENDED_TOOL
            class _DummyProc:
                alive = True
                is_write_locked = False
                gemini_dir = None

                def __init__(self) -> None:
                    self.closed: List[str] = []

                async def cancel_session(self, sid: str) -> None:
                    pass

                async def close_session(self, sid: str) -> None:
                    self.closed.append(sid)

                def detach_session_deque(self, sid: str) -> None:
                    pass

            loop = asyncio.get_running_loop()
            f_done = loop.create_future()
            f_done.set_result("x")
            f_open = loop.create_future()
            f_open.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            f_c3 = loop.create_future()
            f_c3.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            live_task = asyncio.create_task(asyncio.sleep(60))
            try:
                p_idle = _DummyProc()
                sm._sessions["s-idle"] = ManagedSession(
                    session_id="s-idle", proc=p_idle, model="m", thought_level="low", system_prompt="",  # type: ignore[arg-type]
                    has_tools=False, tool_deque=NotifyDeque(), state="IDLE", last_used=time.monotonic(),
                )
                p_part = _DummyProc()
                sm._sessions["s-part"] = ManagedSession(
                    session_id="s-part", proc=p_part, model="m", thought_level="low", system_prompt="",  # type: ignore[arg-type]
                    has_tools=True, tool_deque=NotifyDeque(), state="SUSPENDED_TOOL", last_used=time.monotonic(),
                    active_turn=ActiveTurnState(prompt_task=live_task, update_deque=NotifyDeque(), tool_deque=NotifyDeque()),
                    suspended_calls={
                        "c1": PendingToolCall(request_id="r1", record=ToolCallRecord("c1", "t", {}), future=f_done),
                        "c2": PendingToolCall(request_id="r2", record=ToolCallRecord("c2", "t", {}), future=f_open),
                    },
                )
                p_old_susp = _DummyProc()
                sm._sessions["s-old-susp"] = ManagedSession(
                    session_id="s-old-susp", proc=p_old_susp, model="m", thought_level="low", system_prompt="",  # type: ignore[arg-type]
                    has_tools=True, tool_deque=NotifyDeque(), state="SUSPENDED_TOOL", last_used=time.monotonic() - 120.0,
                    active_turn=ActiveTurnState(prompt_task=live_task, update_deque=NotifyDeque(), tool_deque=NotifyDeque()),
                    suspended_calls={"c3": PendingToolCall(request_id="r3", record=ToolCallRecord("c3", "t", {}), future=f_c3)},
                )
                sm.session_policy.update({"session_reuse": "off", "idle_session_ttl": 0.0, "tool_wait_timeout": 30.0})
                await sm._run_reaper_tick()
                assert "s-idle" not in sm._sessions
                assert "s-part" not in sm._sessions
                assert "s-old-susp" not in sm._sessions

                # 4) _suspended_watchdog obeys expected_state_seq (no ABA kill)
                p_aba = _DummyProc()
                sm._sessions["s-wd"] = ManagedSession(
                    session_id="s-wd", proc=p_aba, model="m", thought_level="low", system_prompt="",  # type: ignore[arg-type]
                    has_tools=True, tool_deque=NotifyDeque(), state="SUSPENDED_TOOL", state_seq=3,
                    last_used=time.monotonic() - 120.0,
                )
                await sm._suspended_watchdog("s-wd", 0.0, expected_state_seq=2)
                assert "s-wd" in sm._sessions
                await sm._suspended_watchdog("s-wd", 0.0, expected_state_seq=3)
                assert "s-wd" not in sm._sessions
            finally:
                live_task.cancel()
                try:
                    await live_task
                except asyncio.CancelledError:
                    pass

            # 5) _conversation_anchor uses hash_text/image_digests; _find_preceding_assistant_tool_calls spans multiple user tool_result msgs
            png_b64 = base64.b64encode(
                base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=")
            ).decode("ascii")
            u_kept = parse_openai_request(
                {"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": [{"type": "text", "text": "pic"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}]}]},
                history_keep_images=1,
            ).messages[0]
            u_pruned = parse_openai_request(
                {
                    "model": "gemini-4-carbon-low",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "pic"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}]},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}]},
                        {"role": "assistant", "content": "ok2"},
                        {"role": "user", "content": "now"},
                    ],
                },
                history_keep_images=1,
            ).messages[0]
            assert sm._conversation_anchor([u_kept], "fp") == sm._conversation_anchor([u_pruned], "fp")

            multi_tr_req = CanonicalRequest(
                protocol="anthropic",
                model_spec=ModelSpec("m", "m", "low"),
                system_prompt="",
                messages=(
                    CanonicalMessage(role="user", text="go"),
                    CanonicalMessage(role="assistant", tool_calls=(ToolCallRecord("c1", "f", {}), ToolCallRecord("c2", "g", {}))),
                    CanonicalMessage(role="user", text="t1", tool_results=(ToolResultItem("c1", "r1"),)),
                    CanonicalMessage(role="user", text="t2", tool_results=(ToolResultItem("c2", "r2"),)),
                ),
                tools=(),
                tool_mapper=ToolNameMapper(),
                stream=False,
            )
            a_idx, a_tcs = sm._find_preceding_assistant_tool_calls(multi_tr_req)
            assert a_idx == 1 and len(a_tcs) == 2

            # 6) Single-account cold rebuild when warm reused session fails pre-output with 502
            sm.session_policy.update({"profile": "hybrid"})
            warm_req = parse_openai_request(
                {
                    "model": "gemini-4-carbon-low",
                    "messages": [
                        {"role": "user", "content": "u1"},
                        {"role": "assistant", "content": "a1"},
                        {"role": "user", "content": "u2"},
                    ],
                }
            )
            wproc = _DummyProc()
            wproc.attach_session_deque = lambda sid: NotifyDeque()  # type: ignore[attr-defined]

            async def _wprompt(sid: str, blocks: Any, *, timeout: Any = None) -> Dict[str, Any]:
                return {}

            wproc.prompt = _wprompt  # type: ignore[attr-defined]
            wsess = ManagedSession(
                session_id="s-warm-502", proc=wproc, model="gemini-4-carbon", thought_level="low",  # type: ignore[arg-type]
                requested_thought_level="low", system_prompt="", has_tools=False, tool_deque=NotifyDeque(),
                account_id="default", state="IDLE",
                history_hash=warm_req.prefix_hash(include_thought_level=False, normalize_assistant_ws=True),
            )
            sm._sessions[wsess.session_id] = wsess
            sm._idle_by_history[wsess.history_hash] = wsess.session_id  # type: ignore[index]
            cold_sess = ManagedSession(
                session_id="s-cold-ok", proc=wproc, model="gemini-4-carbon", thought_level="low",  # type: ignore[arg-type]
                requested_thought_level="low", system_prompt="", has_tools=False, tool_deque=NotifyDeque(),
                account_id="default", state="RUNNING",
            )
            calls: List[str] = []

            async def _fake_consume(sess: ManagedSession, *args: Any, **kwargs: Any):
                calls.append(sess.session_id)
                if sess.session_id == "s-warm-502":
                    raise AcpProcessError("stale warm worker", code=502)
                yield TurnEvent(kind="text", text="recovered", session_id=sess.session_id)
                yield TurnEvent(kind="done", usage=UsageStats(input_tokens=5, output_tokens=2), session_id=sess.session_id)

            async def _fake_create(*args: Any, **kwargs: Any) -> ManagedSession:
                return cold_sess

            orig_consume, orig_create = sm._consume_active_turn, sm._create_session
            sm._consume_active_turn = _fake_consume  # type: ignore[method-assign]
            sm._create_session = _fake_create  # type: ignore[method-assign]
            try:
                out_txt = [ev.text async for ev in sm.stream_turn(warm_req) if ev.kind == "text"]
                assert out_txt == ["recovered"]
                assert calls == ["s-warm-502", "s-cold-ok"]
            finally:
                sm._consume_active_turn = orig_consume  # type: ignore[method-assign]
                sm._create_session = orig_create  # type: ignore[method-assign]

            # 7) AcpProcess.close() shields cancellation and kills still-running child process
            started_wait = asyncio.Event()

            class _StubChild:
                returncode = None
                stdin = None
                killed = False
                terminated = False
                _transport = None

                async def wait(self) -> int:
                    started_wait.set()
                    if self.killed:
                        self.returncode = -9
                        return -9
                    await asyncio.sleep(60)
                    return 0

                def terminate(self) -> None:
                    self.terminated = True

                def kill(self) -> None:
                    self.killed = True
                    self.returncode = -9

            ap = AcpProcess(cfg, workspace_dir=cfg.resolved_workspace_dir, gemini_dir=cfg.resolved_gemini_dir, log_file=cfg.resolved_logs_dir / "t.log")
            child = _StubChild()
            ap._proc = child  # type: ignore[assignment]
            close_task = asyncio.create_task(ap.close())
            await started_wait.wait()
            close_task.cancel()
            try:
                await close_task
            except asyncio.CancelledError:
                pass
            assert child.killed is True

            # 8) StatsCollector trailing debounce flush persists writes arriving inside save_interval
            stats_file = tmp_path / "stats.json"
            sc = StatsCollector(stats_file, save_interval=0.2)
            sc.record_call(account_id="a1", protocol="openai", model="gemini-4-carbon", ok=True, usage=UsageStats(input_tokens=10, output_tokens=5))
            sc.record_call(account_id="a1", protocol="openai", model="gemini-4-carbon", ok=True, usage=UsageStats(input_tokens=20, output_tokens=7))
            await asyncio.sleep(0.45)
            assert stats_file.is_file()
            reloaded_sc = StatsCollector(stats_file, save_interval=0.2)
            assert reloaded_sc.account_consumption(scope="total")["summary"]["total_requests"] == 2
            await sc.flush_async()

    _run(_scenario())
