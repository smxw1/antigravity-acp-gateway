"""Unit and loopback-HTTP E2E tests for AGW-style Antigravity quota querying."""

from __future__ import annotations

import asyncio
import http.server
import json
import pathlib
import sys
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import httpx
import pytest

from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.quota_client import (
    compute_batch_jitter_seconds,
    default_quota_user_agent,
    extract_tier_and_project,
    fetch_account_quota,
    format_reset_time_beijing,
    parse_available_models_quota,
    parse_quota_summary,
    parse_rfc3339_utc,
    read_oauth_token_file,
    sanitize_quota_snapshot,
    validate_quota_api_url,
)

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())


def _run(coro):
    return asyncio.run(coro)


def _write_oauth_token(gemini_dir: pathlib.Path, *, access_token: str, expiry: str, email: str) -> pathlib.Path:
    tok_dir = gemini_dir / "antigravity-cli"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_path = tok_dir / "antigravity-oauth-token"
    tok_path.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": access_token,
                    "token_type": "Bearer",
                    "refresh_token": "1//mock-refresh-secret-token",
                    "expiry": expiry,
                    "expires_in": 3599,
                },
                "auth_method": "consumer",
                "id_token_email": email,
            }
        ),
        encoding="utf-8",
    )
    return tok_path


class _MockCloudCodeServer:
    """Real loopback HTTP server simulating daily-cloudcode-pa.googleapis.com endpoints."""

    def __init__(self, *, valid_tokens: set[str]) -> None:
        self.valid_tokens = set(valid_tokens)
        self.calls: List[Dict[str, Any]] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = {}
                auth = self.headers.get("Authorization") or ""
                token = auth[7:].strip() if auth.startswith("Bearer ") else ""
                parent.calls.append({"path": self.path, "token": token, "body": body, "ua": self.headers.get("User-Agent")})

                if token not in parent.valid_tokens:
                    self._send_json(401, {"error": {"code": 401, "message": "Invalid Credentials"}})
                    return

                if self.path == "/v1internal:loadCodeAssist":
                    self._send_json(
                        200,
                        {
                            "cloudaicompanionProject": "proj-ultra-9988",
                            "currentTier": {"id": "free-tier", "name": "Antigravity"},
                            "paidTier": {"id": "g1-ultra-lite-tier", "name": "Google AI Ultra"},
                        },
                    )
                    return

                if self.path == "/v1internal:retrieveUserQuotaSummary":
                    self._send_json(
                        200,
                        {
                            "groups": [
                                {
                                    "displayName": "Claude and GPT models",
                                    "description": "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5",
                                    "buckets": [
                                        {
                                            "bucketId": "3p-weekly",
                                            "displayName": "Weekly Limit Remaining",
                                            "window": "weekly",
                                            "resetTime": "2026-12-08T14:17:18Z",
                                            "remainingFraction": 0.99883837,
                                            "description": "Weekly refresh in 6 days",
                                        },
                                        {
                                            "bucketId": "3p-5h",
                                            "displayName": "Five Hour Limit Remaining",
                                            "window": "5h",
                                            "resetTime": "2026-12-01T19:17:18Z",
                                            "remainingFraction": 0.9976766,
                                            "description": "5h refresh in 4 hours",
                                        },
                                    ],
                                }
                            ]
                        },
                    )
                    return

                if self.path == "/v1internal:fetchAvailableModels":
                    self._send_json(
                        200,
                        {
                            "models": {
                                "claude-opus-5-5-high": {
                                    "displayName": "Claude Opus 5.5 (High)",
                                    "quotaInfo": {"remainingFraction": 1, "resetTime": "2026-12-01T19:57:16Z"},
                                },
                                "gemini-3-flash": {
                                    "displayName": "Gemini 3 Flash",
                                    "quotaInfo": {"remainingFraction": 0.9779436, "resetTime": "2026-12-01T19:13:19Z"},
                                },
                                "gemini-3.5-flash-lite": {
                                    "displayName": "Gemini 3.5 Flash Lite",
                                    "quotaInfo": {"remainingFraction": 0.95, "resetTime": "2026-12-01T19:10:00Z"},
                                },
                                "tab_flash_lite_preview": {
                                    "quotaInfo": {"remainingFraction": 1},
                                },
                            }
                        },
                    )
                    return

                self._send_json(404, {"error": "unknown path"})

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockCloudCodeServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_quota_pure_parsers_and_token_reader(tmp_path: pathlib.Path, monkeypatch):
    # Nanosecond RFC3339 + lowercase 'z' + P1-5 boundary timestamps (never raise OverflowError)
    dt = parse_rfc3339_utc("2026-12-01T15:09:06.621002669Z")
    assert dt is not None and dt.year == 2026 and dt.minute == 9 and dt.tzinfo == timezone.utc
    assert parse_rfc3339_utc("2026-12-01t15:09:06z") is not None
    assert format_reset_time_beijing("9999-12-31T23:59:59Z") == ""
    assert parse_rfc3339_utc("0001-01-01T00:00:00+08:00") is None
    assert parse_rfc3339_utc("not-a-date") is None
    assert parse_rfc3339_utc(12345) is None

    # P2-4 URL validation rejects credentials & query strings
    with pytest.raises(ValueError):
        validate_quota_api_url("https://user:pass@daily-cloudcode-pa.googleapis.com")
    with pytest.raises(ValueError):
        validate_quota_api_url("https://daily-cloudcode-pa.googleapis.com?foo=bar")

    # Tier & project extraction prefers paidTier over currentTier
    pid, t_name, t_id = extract_tier_and_project(
        {
            "cloudaicompanionProject": "proj-123",
            "currentTier": {"id": "free-tier", "name": "Antigravity"},
            "paidTier": {"id": "g1-ultra-lite-tier", "name": "Google AI Ultra"},
        }
    )
    assert (pid, t_name, t_id) == ("proj-123", "Google AI Ultra", "g1-ultra-lite-tier")

    # Fallback to currentTier when paidTier absent
    pid2, t_name2, t_id2 = extract_tier_and_project(
        {
            "cloudaicompanionProject": {"id": "proj-dict"},
            "currentTier": {"id": "standard-tier", "name": "Standard"},
        }
    )
    assert (pid2, t_name2, t_id2) == ("proj-dict", "Standard", "standard-tier")

    # Quota summary sorts 5h before weekly and clamps malformed fractions
    groups = parse_quota_summary(
        {
            "groups": [
                {
                    "displayName": "Claude and GPT models",
                    "buckets": [
                        {"bucketId": "w", "window": "weekly", "remainingFraction": 1.5, "resetTime": "2026-12-08T14:17:18Z"},
                        {"bucketId": "h", "window": "5h", "remainingFraction": float("nan"), "resetTime": "2026-12-01T19:17:18Z"},
                        {"bucketId": "d", "window": "daily", "remainingFraction": True, "resetTime": ""},
                    ],
                }
            ]
        }
    )
    assert len(groups) == 1
    assert [b["window"] for b in groups[0]["buckets"]] == ["5h", "weekly", "daily"]
    assert groups[0]["buckets"][0]["remainingFraction"] == 0.0
    assert groups[0]["buckets"][1]["remainingFraction"] == 1.0
    assert groups[0]["buckets"][2]["remainingFraction"] == 0.0

    # Available models parser skips tab_*, retains Proto3 0%-omitted entries (P1-1), and picks lowest fraction
    mgs = parse_available_models_quota(
        {
            "models": {
                "tab_flash_lite_preview": {"quotaInfo": {"remainingFraction": 0.1}},
                "gemini-3-flash": {"displayName": "Gemini 3 Flash", "quotaInfo": {"remainingFraction": 0.98, "resetTime": "2026-12-01T19:20:00Z"}},
                "gemini-3.5-flash-lite": {"displayName": "Gemini 3.5 Flash Lite", "quotaInfo": {"remainingFraction": 0.91, "resetTime": "2026-12-01T19:10:00Z"}},
                "gemini-3.1-pro": {"displayName": "Gemini 3.1 Pro", "quotaInfo": {"resetTime": "2026-12-01T21:00:00Z"}},
                "claude-sonnet-5-5-low": {"displayName": "Claude Sonnet 5.5 (Low)", "quotaInfo": {"remainingFraction": 1, "resetTime": "2026-12-01T19:57:16Z"}},
            }
        }
    )
    by_key = {m["groupKey"]: m for m in mgs}
    assert set(by_key.keys()) == {"claude", "gemini-pro", "gemini-flash"}
    assert by_key["gemini-flash"]["remainingPercent"] == 91.0
    assert by_key["gemini-flash"]["resetTime"] == "2026-12-01T19:10:00Z"
    assert by_key["gemini-pro"]["remainingPercent"] == 0.0
    assert by_key["gemini-pro"]["resetTime"] == "2026-12-01T21:00:00Z"

    # Token file reader redacts repr and rejects oversized file
    future_exp = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_oauth_token(tmp_path / "g1", access_token="ya29.SECRET_ACCESS_TOKEN_XYZ", expiry=future_exp, email="user@example.test")
    tok = read_oauth_token_file(tmp_path / "g1")
    assert tok is not None and not tok.is_expired() and tok.email == "user@example.test"
    assert "SECRET_ACCESS_TOKEN_XYZ" not in repr(tok)

    big_dir = tmp_path / "g_big" / "antigravity-cli"
    big_dir.mkdir(parents=True)
    (big_dir / "antigravity-oauth-token").write_bytes(b"{" + b" " * 70000 + b"}")
    assert read_oauth_token_file(tmp_path / "g_big") is None

    # Sanitizer handles corrupt persisted snapshot safely
    assert sanitize_quota_snapshot("corrupt") is None
    san = sanitize_quota_snapshot({"fetched_at": float("nan"), "groups": [{"buckets": [{"window": "5h", "remainingFraction": 0.5}]}]})
    assert san is not None and san["fetched_at"] == 0.0 and san["groups"][0]["buckets"][0]["remainingPercent"] == 50.0

    # Batch jitter respects disable flag
    assert compute_batch_jitter_seconds(0, 5) == 0.0
    assert compute_batch_jitter_seconds(1, 1) == 0.0
    monkeypatch.setenv("ACP_QUOTA_BATCH_JITTER", "0")
    assert compute_batch_jitter_seconds(2, 5) == 0.0


def test_quota_auto_refresh_on_expired_or_401(tmp_path: pathlib.Path):
    async def _scenario():
        gdir = tmp_path / "gemini_clean"
        expired = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        fresh = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_oauth_token(gdir, access_token="ya29.EXPIRED_OLD", expiry=expired, email="refresh@example.test")

        refresh_calls = 0

        async def _refresh_cb() -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            _write_oauth_token(gdir, access_token="ya29.FRESH_NEW", expiry=fresh, email="refresh@example.test")

        with _MockCloudCodeServer(valid_tokens={"ya29.FRESH_NEW"}) as srv:
            res = await fetch_account_quota(
                gemini_dir=gdir,
                quota_api_url=srv.base_url,
                refresh_token_cb=_refresh_cb,
            )
            assert res["success"] is True, res
            assert refresh_calls == 1
            assert res["tier_name"] == "Google AI Ultra"
            assert res["project_id"] == "proj-ultra-9988"
            assert res["groups"][0]["buckets"][0]["window"] == "5h"
            assert res["groups"][0]["buckets"][0]["remainingPercent"] == 99.8
            assert res["groups"][0]["buckets"][1]["window"] == "weekly"
            assert any(m["groupKey"] == "gemini-flash" and m["remainingPercent"] == 95.0 for m in res["model_groups"])

            # Also verify 401 retry when expiry looks future but server rejects stale token
            _write_oauth_token(gdir, access_token="ya29.REVOKED_BUT_FUTURE", expiry=fresh, email="refresh@example.test")
            res2 = await fetch_account_quota(
                gemini_dir=gdir,
                quota_api_url=srv.base_url,
                refresh_token_cb=_refresh_cb,
            )
            assert res2["success"] is True, res2
            assert refresh_calls == 2

            # P1-2: Missing token file must NOT trigger refresh_token_cb
            res_missing = await fetch_account_quota(
                gemini_dir=tmp_path / "no_token_here",
                quota_api_url=srv.base_url,
                refresh_token_cb=_refresh_cb,
            )
            assert res_missing["success"] is False
            assert refresh_calls == 2

    _run(_scenario())


def test_panel_quota_endpoints_persistence_and_batch_refresh(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("ACP_QUOTA_BATCH_JITTER", "0")

    async def _scenario():
        with _MockCloudCodeServer(valid_tokens={"ya29.VALID_Q1"}) as srv:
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
                quota_api_url=srv.base_url,
                quota_timeout=10.0,
            )
            app = create_app(cfg)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    tok = (await client.post("/auth/login", json={"password": "panel-admin-secret"})).json()["token"]
                    hdr = {"Authorization": f"Bearer {tok}"}

                    # Login two accounts via mock OAuth flow
                    for acct_id, code in [("acct-q1", "QUOTAONE1"), ("acct-q2", "QUOTATWO2")]:
                        st = (await client.post("/auth/start", headers=hdr, json={"account_id": acct_id})).json()
                        cb = await client.post("/auth/callback-url", headers=hdr, json={"flow_id": st["flow_id"], "code": code})
                        assert cb.status_code == 200

                    # Plant real-format antigravity-oauth-token for acct-q1 only (acct-q2 intentionally missing token)
                    future_exp = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    q1_gdir = tmp_path / "data" / "accounts" / "acct-q1" / "gemini_clean"
                    _write_oauth_token(q1_gdir, access_token="ya29.VALID_Q1", expiry=future_exp, email="q1@example.test")

                    # Single-account live quota query
                    r_q1 = await client.post("/panel/accounts/acct-q1/quota", headers=hdr)
                    assert r_q1.status_code == 200, r_q1.text
                    body_q1 = r_q1.json()
                    assert body_q1["success"] is True
                    assert body_q1["tier_name"] == "Google AI Ultra"
                    assert body_q1["project_id"] == "proj-ultra-9988"
                    assert body_q1["groups"][0]["buckets"][0]["window"] == "5h"
                    assert "ya29.VALID_Q1" not in r_q1.text
                    assert "mock-refresh-secret" not in r_q1.text

                    calls_after_q1 = len(srv.calls)

                    # Cached GET /panel/accounts/acct-q1/quota must NOT hit upstream
                    r_cached = await client.get("/panel/accounts/acct-q1/quota", headers=hdr)
                    assert r_cached.status_code == 200
                    assert r_cached.json()["cached"] is True
                    assert r_cached.json()["quota"]["groups"][0]["displayName"] == "Claude and GPT models"
                    assert len(srv.calls) == calls_after_q1

                    # Account list exposes cached quota + tier + project_id
                    accts = (await client.get("/panel/accounts", headers=hdr)).json()["accounts"]
                    a1 = [a for a in accts if a["account_id"] == "acct-q1"][0]
                    assert a1["tier_name"] == "Google AI Ultra"
                    assert a1["quota"]["success"] is True
                    assert len(a1["quota"]["model_groups"]) == 2

                    # Persisted in accounts.json without secrets
                    reg_text = (tmp_path / "data" / "accounts.json").read_text(encoding="utf-8")
                    assert "proj-ultra-9988" in reg_text
                    assert "Claude and GPT models" in reg_text
                    assert "ya29.VALID_Q1" not in reg_text
                    assert "mock-refresh-secret" not in reg_text

                    # Batch refresh across both accounts (q1 succeeds, q2 fails cleanly without crashing)
                    r_batch = await client.post("/panel/accounts/quota/refresh-all", headers=hdr)
                    assert r_batch.status_code == 200
                    batch = r_batch.json()
                    assert batch["total"] == 2
                    assert batch["succeeded"] == 1
                    assert batch["failed"] == 1

                    # Unknown account -> 404, invalid account_id -> 400
                    assert (await client.post("/panel/accounts/nonexistent/quota", headers=hdr)).status_code == 404
                    assert (await client.post("/panel/accounts/..bad/quota", headers=hdr)).status_code == 400

    _run(_scenario())


def test_default_quota_user_agent_uses_antigravity_hub_format():
    """Quota User-Agent must match Antigravity Hub fingerprint so Google returns both Gemini and Claude/GPT dual-window groups."""
    ua = default_quota_user_agent()
    assert ua.startswith("antigravity/hub/")
    assert "aidev_client;" in ua
    assert "cl=" in ua
    groups = parse_quota_summary(
        {
            "groups": [
                {
                    "displayName": "Gemini Models",
                    "description": "Models within this group: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Hydrogen",
                    "buckets": [
                        {"bucketId": "gemini-weekly", "window": "weekly", "remainingFraction": 0.96, "resetTime": "2026-12-08T14:13:19Z"},
                        {"bucketId": "gemini-5h", "window": "5h", "remainingFraction": 0.95, "resetTime": "2026-12-02T06:48:37Z"},
                    ],
                },
                {
                    "displayName": "Claude and GPT models",
                    "description": "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5",
                    "buckets": [
                        {"bucketId": "3p-weekly", "window": "weekly", "remainingFraction": 0.999},
                        {"bucketId": "3p-5h", "window": "5h", "remainingFraction": 1.0},
                    ],
                },
            ]
        }
    )
    assert [g["displayName"] for g in groups] == ["Gemini Models", "Claude and GPT models"]
    assert [b["window"] for b in groups[0]["buckets"]] == ["5h", "weekly"]
    assert [b["window"] for b in groups[1]["buckets"]] == ["5h", "weekly"]
