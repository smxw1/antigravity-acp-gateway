"""Tests for AGW-style call statistics, token quota-unit calculation, batch actions, and New-API/AGW model routes."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.stats import StatsCollector, compute_usage_cost, resolve_model_rate
from agw_acp.translators import UsageStats

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())


def _run(coro):
    return asyncio.run(coro)


def test_stats_rate_calculation_and_rollover_persistence(tmp_path: pathlib.Path, monkeypatch):
    # Official 2026-12 API rate resolution, cache_write 1.25x billing, long-context tiering, and non-double-counted thought tokens
    k, r = resolve_model_rate("claude-sonnet-5-5-high")
    assert k == "claude-sonnet-5-5" and r.input_per_1m == 2.0 and r.cached_per_1m == 0.10 and r.output_per_1m == 10.0 and r.cache_write_per_1m == 2.5

    # Gemini 4 family + Orchestrator routing must resolve to exact official 2026-12 API prices (never default fallback)
    assert resolve_model_rate("gemini-4-carbon-low")[1].input_per_1m == 4.0
    assert resolve_model_rate("gemini-4-carbon-low")[1].output_per_1m == 20.0
    assert resolve_model_rate("gemini-4-neon-low")[0] == "gemini-4-neon"
    assert resolve_model_rate("gemini-4-neon-low")[1].input_per_1m == 3.0
    assert resolve_model_rate("gemini-4-argon-high")[1].input_per_1m == 4.0
    assert resolve_model_rate("gemini-4-hydrogen-low")[1].input_per_1m == 1.5
    assert resolve_model_rate("gemini-pro-orchestrator-neon")[1].input_per_1m == 3.0
    assert resolve_model_rate("gemini-pro-orchestrator")[1].input_per_1m == 4.0
    assert resolve_model_rate("claude-opus-5-5-high")[1].input_per_1m == 4.0
    assert resolve_model_rate("claude-opus-5-5-high")[1].output_per_1m == 20.0

    usage = UsageStats(
        input_tokens=2000,
        cached_read_tokens=1000,
        cached_write_tokens=1000,
        output_tokens=100,
        thought_tokens=80,
    )
    prompt_tok, cached_tok, out_tok, thought_tok, cost_usd, quota_units = compute_usage_cost("claude-sonnet-5-5-low", usage)
    assert (prompt_tok, cached_tok, out_tok, thought_tok) == (4000, 1000, 100, 80)
    # 2000*2.0 + 1000*2.5 (5m cache write) + 1000*0.1 (cache read) + 20*10 + 80*10 = 7600 / 1_000_000 = $0.0076
    assert abs(cost_usd - 0.0076) < 1e-7
    assert abs(quota_units - 0.76) < 1e-5

    # Long-context tiering: Gemini 3.1 Pro (>200K switches entire turn to $4/$0.4/$18) & Claude Haiku 5.5 (>100K)
    short_pro = compute_usage_cost("gemini-3.1-pro", UsageStats(input_tokens=100_000, output_tokens=10_000))[4]
    long_pro = compute_usage_cost("gemini-3.1-pro", UsageStats(input_tokens=250_000, output_tokens=10_000))[4]
    assert abs(short_pro - (0.1 * 2.0 + 0.01 * 12.0)) < 1e-6
    assert abs(long_pro - (0.25 * 4.0 + 0.01 * 18.0)) < 1e-6

    short_hk = compute_usage_cost("claude-haiku-5-5", UsageStats(input_tokens=50_000, output_tokens=10_000))[4]
    long_hk = compute_usage_cost("claude-haiku-5-5", UsageStats(input_tokens=150_000, output_tokens=10_000))[4]
    assert abs(short_hk - (0.05 * 0.10 + 0.01 * 0.50)) < 1e-6
    assert abs(long_hk - (0.15 * 0.50 + 0.01 * 2.50)) < 1e-6

    # Optional ACP_MODEL_RATES_JSON runtime override
    monkeypatch.setenv("ACP_MODEL_RATES_JSON", json.dumps({"custom-test-model": {"input": 10.0, "cached": 1.0, "output": 50.0}}))
    ck, cr = resolve_model_rate("custom-test-model-high")
    assert ck == "custom-test-model" and cr.input_per_1m == 10.0 and cr.output_per_1m == 50.0
    monkeypatch.delenv("ACP_MODEL_RATES_JSON", raising=False)

    # Persistence + midnight rollover keeps accounts_total while resetting today
    stats_file = tmp_path / "stats.json"
    day1 = datetime.now().replace(minute=30, second=0, microsecond=0)
    day2 = day1 + timedelta(days=1)

    sc = StatsCollector(stats_file, save_interval=0.0)
    sc.record_call(
        account_id="acct-1",
        protocol="openai",
        model="gemini-4-carbon-low",
        ok=True,
        usage=usage,
        label="Slot 1",
        email="u1@example.test",
        now=day1,
    )
    sc.record_call(
        account_id="acct-1",
        protocol="anthropic",
        model="claude-sonnet-5-5-low",
        ok=False,
        usage=None,
        label="Slot 1",
        email="u1@example.test",
        now=day1,
    )
    sc.flush()
    assert stats_file.is_file()

    snap1 = sc.snapshot(now=day1)
    assert snap1["total"] == 2 and snap1["success"] == 1 and snap1["errors"] == 1
    assert snap1["input_tokens"] == 4000 and snap1["cached_tokens"] == 1000
    assert snap1["output_tokens"] == 100 and snap1["thought_tokens"] == 80
    assert len(snap1["hourly_24h"]) == 24
    assert snap1["hourly_24h"][-1]["total"] == 2

    # Rollover on next day resets today counters, preserves cumulative accounts_total
    snap2 = sc.snapshot(now=day2)
    assert snap2["total"] == 0 and snap2["errors"] == 0
    acc_today = sc.account_consumption(scope="today", protocol="all", now=day2)
    acc_total = sc.account_consumption(scope="total", protocol="all", now=day2)
    assert acc_today["summary"]["active_accounts"] == 0
    assert acc_total["summary"]["active_accounts"] == 2  # openai:acct-1 + anthropic:acct-1

    # Reset only openai in total view
    sc.reset_account_consumption(scope="total", protocol="openai")
    acc_after = sc.account_consumption(scope="total", protocol="all", now=day2)
    assert acc_after["summary"]["active_accounts"] == 1
    assert acc_after["accounts"][0]["protocol"] == "anthropic"

    # Corrupt stats.json must not crash startup
    stats_file.write_text('{"date":"2026-12-01","total":"bad","cost_usd":NaN,"accounts_total":"nope"}', encoding="utf-8")
    sc2 = StatsCollector(stats_file)
    assert sc2.snapshot()["total"] == 0


def test_newapi_agw_model_routes_panel_stats_and_batch_ops(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("ACP_QUOTA_BATCH_JITTER", "0")

    async def _scenario():
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=8765,
            api_key="gw-api-key-secret",
            panel_password="panel-admin-secret",
            agy_command=(sys.executable, MOCK_AGY),
            agy_acp_subcommand=("acp",),
            data_dir=tmp_path / "data",
            isolated_home=True,
            force_file_token_storage=True,
        )
        app = create_app(cfg)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tok = (await client.post("/auth/login", json={"password": "panel-admin-secret"})).json()["token"]
                panel_hdr = {"Authorization": f"Bearer {tok}"}
                api_hdr = {"Authorization": "Bearer gw-api-key-secret"}

                # Login 2 accounts
                for aid, code in [("slot-a", "USERA11"), ("slot-b", "USERB22")]:
                    st = (await client.post("/auth/start", headers=panel_hdr, json={"account_id": aid, "label": aid})).json()
                    cb = await client.post("/auth/callback-url", headers=panel_hdr, json={"flow_id": st["flow_id"], "code": code})
                    assert cb.status_code == 200

                # 1) All New-API / AGW model list routes work with flexible auth
                for path in ["/v1/models", "/models", "/v1/v1/models", "/antigravity/v1/models", "/antigravity/models"]:
                    r = await client.get(path, headers=api_hdr)
                    assert r.status_code == 200, f"{path} -> {r.status_code}: {r.text}"
                    body = r.json()
                    assert body["object"] == "list" and body["has_more"] is False
                    assert len(body["data"]) >= 5
                    assert body["data"][0]["type"] == "model" and body["data"][0]["display_name"]

                # Gemini-format model routes with x-goog-api-key and ?key=
                r_gem1 = await client.get("/v1beta/models", headers={"x-goog-api-key": "gw-api-key-secret"})
                assert r_gem1.status_code == 200
                assert r_gem1.json()["models"][0]["name"].startswith("models/")

                r_gem2 = await client.get("/antigravity/v1beta/models?key=gw-api-key-secret")
                assert r_gem2.status_code == 200
                assert len(r_gem2.json()["models"]) >= 5

                # 2) AGW /antigravity prefix works for OpenAI, Anthropic, and count_tokens
                r_oai = await client.post(
                    "/antigravity/v1/chat/completions",
                    headers=api_hdr,
                    json={"model": "gemini-4-carbon-low", "messages": [{"role": "user", "content": "Hello AGW prefix"}]},
                )
                assert r_oai.status_code == 200, r_oai.text

                r_ant = await client.post(
                    "/antigravity/v1/messages",
                    headers={"x-api-key": "gw-api-key-secret", "anthropic-version": "2023-06-01"},
                    json={"model": "claude-sonnet-5-5-low", "max_tokens": 64, "messages": [{"role": "user", "content": "Hi Claude"}]},
                )
                assert r_ant.status_code == 200, r_ant.text

                r_cnt = await client.post(
                    "/antigravity/v1/messages/count_tokens",
                    headers={"x-api-key": "gw-api-key-secret"},
                    json={"model": "claude-sonnet-5-5-low", "messages": [{"role": "user", "content": "Count me please"}]},
                )
                assert r_cnt.status_code == 200 and r_cnt.json()["input_tokens"] > 0

                # P1-6: count_tokens must reject non-string model and avoid base64 image inflation
                r_bad_cnt = await client.post(
                    "/antigravity/messages/count_tokens",
                    headers={"x-api-key": "gw-api-key-secret"},
                    json={"model": True, "messages": []},
                )
                assert r_bad_cnt.status_code == 400
                r_img_cnt = await client.post(
                    "/v1/messages/count_tokens",
                    headers={"x-api-key": "gw-api-key-secret"},
                    json={
                        "model": "claude-sonnet-5-5-low",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "source": {"type": "base64", "data": "A" * 200000}},
                                    {"type": "text", "text": "describe"},
                                ],
                            }
                        ],
                    },
                )
                assert r_img_cnt.status_code == 200 and r_img_cnt.json()["input_tokens"] < 5000
                # count_tokens accepts system-only payload with messages=None (Go nil slice from New-API)
                r_sys_cnt = await client.post(
                    "/v1/messages/count_tokens",
                    headers={"x-api-key": "gw-api-key-secret"},
                    json={"model": "claude-sonnet-5-5-low", "system": "System only prompt", "messages": None},
                )
                assert r_sys_cnt.status_code == 200 and r_sys_cnt.json()["input_tokens"] > 0
                # Truly empty messages still returns 400 and logs structural metadata to in-memory log buffer
                r_empty_400 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer gw-api-key-secret"},
                    json={"model": "gemini-4-carbon-low", "messages": []},
                )
                assert r_empty_400.status_code == 400
                assert "non-empty list" in r_empty_400.json()["error"]["message"]
                recent_logs = app.state.log_buffer.snapshot(level="WARNING", limit=20)
                assert any("HTTP 400 on /v1/chat/completions" in entry["message"] for entry in recent_logs)

                # P1-2: Reserved account IDs (batch/login/quota) rejected to prevent route shadowing
                r_res = await client.post("/auth/start", headers=panel_hdr, json={"account_id": "batch"})
                assert r_res.status_code == 400

                # P1-1: AccessLogRedactionFilter scrubs ?key= from uvicorn.access 5-tuple args
                import logging
                from agw_acp.log_buffer import AccessLogRedactionFilter

                filt = AccessLogRedactionFilter()
                rec = logging.LogRecord(
                    "uvicorn.access",
                    logging.INFO,
                    "",
                    0,
                    '%s - "%s %s HTTP/%s" %d',
                    ("127.0.0.1:5000", "GET", "/v1beta/models?key=gw-api-key-secret", "1.1", 200),
                    None,
                )
                assert filt.filter(rec) is True
                assert "gw-api-key-secret" not in str(rec.args) and "[REDACTED]" in str(rec.args)

                # 3) Panel Call Statistics APIs reflect both calls
                st_res = await client.get("/panel/stats", headers=panel_hdr)
                assert st_res.status_code == 200
                st_body = st_res.json()
                assert st_body["total"] == 2 and st_body["success"] == 2 and st_body["errors"] == 0
                assert st_body["input_tokens"] > 0 and st_body["output_tokens"] > 0
                assert len(st_body["hourly_24h"]) == 24
                assert len(st_body["models"]) == 2
                assert st_body["quota_health"]["total_limited"] == 0

                acc_st = (await client.get("/panel/stats/accounts?scope=today&protocol=all", headers=panel_hdr)).json()
                assert acc_st["summary"]["active_accounts"] == 2
                assert acc_st["summary"]["total_requests"] == 2

                acc_oai = (await client.get("/panel/stats/accounts?scope=today&protocol=openai", headers=panel_hdr)).json()
                assert acc_oai["summary"]["active_accounts"] == 1

                # Reset openai today view
                rst = await client.post(
                    "/panel/stats/accounts/reset",
                    headers=panel_hdr,
                    json={"scope": "today", "protocol": "openai"},
                )
                assert rst.status_code == 200 and rst.json()["removed"] == 1

                # 4) Batch disable & batch delete
                bt = await client.post(
                    "/panel/accounts/batch/toggle",
                    headers=panel_hdr,
                    json={"account_ids": ["slot-a", "slot-b"], "enabled": False},
                )
                assert bt.status_code == 200 and bt.json()["succeeded"] == 2

                bd = await client.post(
                    "/panel/accounts/batch/delete",
                    headers=panel_hdr,
                    json={"account_ids": ["slot-b"]},
                )
                assert bd.status_code == 200 and bd.json()["succeeded"] == 1
                remaining = (await client.get("/panel/accounts", headers=panel_hdr)).json()["accounts"]
                assert [a["account_id"] for a in remaining] == ["slot-a"]

                # 4b) POST /panel/stats/recalculate requires auth and recomputes stale costs to current official API rates
                assert (await client.post("/panel/stats/recalculate")).status_code == 401
                sc = app.state.stats_collector
                expected_today = sc.snapshot()["cost_usd"]
                expected_total = sc.account_consumption(scope="total")["summary"]["total_cost_usd"]
                with sc._lock:
                    for m in sc._models.values():
                        m["cost_usd"] = 0.000001
                        m["quota_units"] = 0.0001
                    sc._cost_usd = 0.000002
                    sc._quota_units = 0.0002
                    for store in (sc._accounts_today, sc._accounts_total):
                        for ab in store.values():
                            for am in ab["models"].values():
                                am["cost_usd"] = 0.000001
                                am["quota_units"] = 0.0001
                            ab["cost_usd"] = 0.000001
                            ab["quota_units"] = 0.0001
                rc = await client.post("/panel/stats/recalculate", headers=panel_hdr)
                assert rc.status_code == 200
                rc_body = rc.json()
                assert rc_body["recalculated"] is True
                assert rc_body["updated_models"] == 2
                assert rc_body["updated_accounts"] == 2
                assert rc_body["new_today_cost_usd"] == pytest.approx(expected_today, abs=1e-6)
                assert rc_body["new_total_cost_usd"] == pytest.approx(expected_total, abs=1e-6)
                assert rc_body["new_today_cost_usd"] > rc_body["old_today_cost_usd"]
                assert rc_body["new_total_cost_usd"] > rc_body["old_total_cost_usd"]
                assert sc.account_consumption(scope="total")["summary"]["total_cost_usd"] == pytest.approx(
                    expected_total, abs=1e-6
                )

                # 5) Frontend index serves bumped v=acp14 with USD pricing, Gemini selector, prompt cleanup & token routing
                html_r = await client.get("/")
                assert html_r.status_code == 200 and "acp14-20261203" in html_r.text
                assert "今日费用 (USD)" in html_r.text
                assert "recalcStatsCostsBtn" in html_r.text
                assert "snippetGemini" in html_r.text

                # 6) Re-enable slot-a and verify system-only Anthropic /v1/messages with messages=[] returns 200 instead of 400
                re_en = await client.post(
                    "/panel/accounts/batch/toggle",
                    headers=panel_hdr,
                    json={"account_ids": ["slot-a"], "enabled": True},
                )
                assert re_en.status_code == 200 and re_en.json()["succeeded"] == 1
                r_ant_sys_only = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": "gw-api-key-secret", "anthropic-version": "2023-06-01"},
                    json={"model": "claude-sonnet-5-5-low", "max_tokens": 64, "system": "Reply OK", "messages": []},
                )
                assert r_ant_sys_only.status_code == 200, r_ant_sys_only.text

    _run(_scenario())


def test_recalculate_costs_preserves_cache_write_tiers_overflow_and_rollover(tmp_path):
    stats_path = tmp_path / "stats.json"
    sc = StatsCollector(stats_path, save_interval=0.0)
    t_day1 = datetime.now(timezone.utc)
    t_day2 = t_day1 + timedelta(days=1)

    # 1) Claude Sonnet 5.5 with 1.25x cache_write_tokens must keep exact cost after recalculate
    sc.record_call(
        account_id="acct-claude",
        protocol="anthropic",
        model="claude-sonnet-5-5-low",
        ok=True,
        usage=UsageStats(
            input_tokens=2_000,
            cached_read_tokens=1_000,
            cached_write_tokens=1_000,
            output_tokens=100,
            thought_tokens=80,
        ),
        now=t_day1,
    )
    # 2) Multi-step Gemini 3.1 Pro turn (220K summed across 2x110K steps, peak=110K <= 200K standard tier)
    sc.record_call(
        account_id="acct-std",
        protocol="openai",
        model="gemini-3.1-pro",
        ok=True,
        usage=UsageStats(
            input_tokens=220_000,
            output_tokens=10_000,
            peak_prompt_tokens=110_000,
        ),
        now=t_day1,
    )
    # 3) Genuine long-context Gemini 3.1 Pro turn (300K > 200K) on a second account
    sc.record_call(
        account_id="acct-long",
        protocol="openai",
        model="gemini-3.1-pro",
        ok=True,
        usage=UsageStats(
            input_tokens=300_000,
            output_tokens=10_000,
            peak_prompt_tokens=300_000,
        ),
        now=t_day1,
    )
    # 4) Mixed-tier Claude Haiku 5.5 (>100K 5x tier) across two accounts + partial-usage error call
    sc.record_call(
        account_id="acct-std",
        protocol="anthropic",
        model="claude-haiku-5-5",
        ok=True,
        usage=UsageStats(input_tokens=50_000, output_tokens=1_000, peak_prompt_tokens=50_000),
        now=t_day1,
    )
    sc.record_call(
        account_id="acct-std",
        protocol="anthropic",
        model="claude-haiku-5-5",
        ok=False,
        usage=UsageStats(input_tokens=50_000, output_tokens=0, peak_prompt_tokens=50_000),
        now=t_day1,
    )
    sc.record_call(
        account_id="acct-long",
        protocol="anthropic",
        model="claude-haiku-5-5",
        ok=True,
        usage=UsageStats(input_tokens=200_000, output_tokens=2_000, peak_prompt_tokens=200_000),
        now=t_day1,
    )

    live_snap = sc.snapshot(now=t_day1)
    live_accts_today = sc.account_consumption(scope="today", now=t_day1)
    live_global_cost = live_snap["cost_usd"]
    assert live_global_cost == pytest.approx(live_accts_today["summary"]["total_cost_usd"], abs=1e-6)

    # Inject an _other overflow bucket + an _other-only account to verify preservation & non-counting
    with sc._lock:
        sc._models["_other"] = {
            "total": 1,
            "errors": 0,
            "input_tokens": 1000,
            "cached_tokens": 0,
            "cached_write_tokens": 0,
            "output_tokens": 500,
            "thought_tokens": 0,
            "long_input_tokens": 0,
            "long_cached_tokens": 0,
            "long_cached_write_tokens": 0,
            "long_output_tokens": 0,
            "long_thought_tokens": 0,
            "tier_tracked": True,
            "cost_usd": 0.123456,
            "quota_units": 12.3456,
        }
        sc._cost_usd = round(sc._cost_usd + 0.123456, 8)
        sc._accounts_total["openai:only-overflow"] = {
            "protocol": "openai",
            "account_id": "only-overflow",
            "label": "overflow",
            "email": "",
            "requests": 1,
            "errors": 0,
            "input_tokens": 1000,
            "cached_tokens": 0,
            "cached_write_tokens": 0,
            "output_tokens": 500,
            "thought_tokens": 0,
            "total_tokens": 1500,
            "cost_usd": 0.123456,
            "quota_units": 12.3456,
            "last_used": 1.0,
            "models": {"_other": dict(sc._models["_other"])},
        }
        # Corrupt all non-_other costs to stale prices before recalculation
        for mk, mv in sc._models.items():
            if mk != "_other":
                mv["cost_usd"] = 0.00001
                mv["quota_units"] = 0.001
        for store in (sc._accounts_today, sc._accounts_total):
            for ak, ab in store.items():
                if ak == "openai:only-overflow":
                    continue
                for am in ab["models"].values():
                    am["cost_usd"] = 0.00001
                    am["quota_units"] = 0.001
                ab["cost_usd"] = 0.00001
                ab["quota_units"] = 0.001

    res1 = sc.recalculate_costs(now=t_day1)
    assert res1["updated_models"] == 3  # claude-sonnet-5-5-low, gemini-3.1-pro, claude-haiku-5-5 (not _other)
    # Distinct updated account keys: anthropic:acct-claude, openai:acct-std, openai:acct-long,
    # anthropic:acct-std, anthropic:acct-long (only-overflow excluded, today+total not double-counted)
    assert res1["updated_accounts"] == 5

    snap_after = sc.snapshot(now=t_day1)
    accts_after = sc.account_consumption(scope="today", now=t_day1)
    # Exact parity with live billing (plus preserved _other $0.123456)
    assert snap_after["cost_usd"] == pytest.approx(live_global_cost + 0.123456, abs=1e-6)
    assert accts_after["summary"]["total_cost_usd"] == pytest.approx(live_global_cost, abs=1e-6)
    assert sc._models["_other"]["cost_usd"] == pytest.approx(0.123456, abs=1e-6)
    assert sc._accounts_total["openai:only-overflow"]["cost_usd"] == pytest.approx(0.123456, abs=1e-6)

    # Idempotency + persistence reload check
    res2 = sc.recalculate_costs(now=t_day1)
    assert res2["new_today_cost_usd"] == res2["old_today_cost_usd"]
    assert res2["new_total_cost_usd"] == res2["old_total_cost_usd"]

    sc_reloaded = StatsCollector(stats_path, save_interval=0.0)
    assert sc_reloaded.account_consumption(scope="total", now=t_day1)["summary"]["total_cost_usd"] == pytest.approx(
        live_global_cost + 0.123456, abs=1e-6
    )

    # Post-rollover recalculation: today=0, accounts_total still recomputes stale historical spend
    with sc_reloaded._lock:
        for ak, ab in sc_reloaded._accounts_total.items():
            if ak == "openai:only-overflow":
                continue
            ab["cost_usd"] = 0.0001
            for am in ab["models"].values():
                am["cost_usd"] = 0.0001
    res_day2 = sc_reloaded.recalculate_costs(now=t_day2)
    assert res_day2["old_today_cost_usd"] == 0.0
    assert res_day2["new_today_cost_usd"] == 0.0
    assert res_day2["old_total_cost_usd"] < res_day2["new_total_cost_usd"]
    assert res_day2["new_total_cost_usd"] == pytest.approx(live_global_cost + 0.123456, abs=1e-6)


def test_recalculate_legacy_untracked_bucket_handles_errors_without_inflating_tier(tmp_path):
    """Legacy pre-tier stats.json buckets use total calls (not total-errors) so partial-usage errors do not inflate tier."""
    stats_path = tmp_path / "stats.json"
    today_str = datetime.now().astimezone().strftime("%Y-%m-%d")
    legacy_payload = {
        "version": 2,
        "date": today_str,
        "total": 3,
        "errors": 2,
        "input_tokens": 240_000,
        "cached_tokens": 0,
        "output_tokens": 3_000,
        "thought_tokens": 0,
        "cost_usd": 0.01,
        "quota_units": 1.0,
        "hourly": {},
        "models": {
            "gemini-3.1-pro": {
                "total": 3,
                "errors": 2,
                "input_tokens": 240_000,
                "cached_tokens": 0,
                "output_tokens": 3_000,
                "thought_tokens": 0,
                "cost_usd": 0.01,
                "quota_units": 1.0,
            }
        },
        "accounts_today": {},
        "accounts_total": {},
    }
    stats_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    sc = StatsCollector(stats_path, save_interval=0.0)
    assert sc._models["gemini-3.1-pro"]["tier_tracked"] is False

    res = sc.recalculate_costs()
    # avg_prompt = 240_000 // 3 = 80_000 (<= 200K standard tier: 240K*$2/1M + 3K*$12/1M = $0.48 + $0.036 = $0.516)
    assert res["new_today_cost_usd"] == pytest.approx(0.516, abs=1e-6)
