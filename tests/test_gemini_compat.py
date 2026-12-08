"""Tests for native Google Gemini REST API compatibility (generateContent, streamGenerateContent, countTokens, tools)."""

from __future__ import annotations

import asyncio
import base64
import json
import pathlib
import sys

import httpx
import pytest

from agw_acp.app import create_app
from agw_acp.config import GatewayConfig
from agw_acp.translators import (
    GeminiSSEEncoder,
    ToolCallRecord,
    UsageStats,
    build_gemini_response,
    parse_gemini_request,
)

MOCK_AGY = str((pathlib.Path(__file__).resolve().parent / "mock_agy_acp.py").resolve())


def _run(coro):
    return asyncio.run(coro)


def test_gemini_request_parser_tools_thinking_images_and_usage():
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nimg_gem").decode("ascii")
    txt_b64 = base64.b64encode("附属文本内容".encode("utf-8")).decode("ascii")

    # 1) Full Gemini payload: systemInstruction, uppercase schema types, thinkingLevel, responseSchema,
    #    multi-turn functionCall/functionResponse without explicit id (FIFO name pairing), historical image pruning
    req = parse_gemini_request(
        {
            "systemInstruction": {"parts": [{"text": "You are a Gemini assistant."}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "old pic"},
                        {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                        {"inlineData": {"mimeType": "text/plain", "data": txt_b64}},
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {"text": "internal thought should be skipped", "thought": True},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Osaka"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"name": "get_weather", "response": {"temp": 22}}},
                        {"functionResponse": {"name": "get_weather", "response": {"temp": 24}}},
                    ],
                },
            ],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "get_weather",
                            "description": "Lookup weather",
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {"city": {"type": "STRING"}},
                                "required": ["city"],
                            },
                        },
                        {
                            "name": "unused_tool",
                            "description": "Not allowed",
                            "parameters": {"type": "OBJECT", "properties": {}},
                        },
                    ]
                },
                {"googleSearch": {}},  # non-function built-in entry ignored cleanly
            ],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["get_weather"],
                }
            },
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": "HIGH"},
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {"summary": {"type": "STRING"}},
                    "required": ["summary"],
                },
            },
        },
        model_id="models/gemini-4-carbon",
        history_keep_images=0,
    )
    assert req.protocol == "gemini"
    assert req.model_spec.acp_model == "gemini-4-carbon"
    assert req.model_spec.thought_level == "high"
    assert req.system_prompt == "You are a Gemini assistant."
    # Latest real user turn (ignoring pure functionResponse turn) preserves its image even with history_keep_images=0
    assert len(req.messages[0].images) == 1
    assert "附属文本内容" in req.messages[0].text
    # Historical model thought part is omitted from assistant text
    assert req.messages[1].text == ""
    assert len(req.messages[1].tool_calls) == 2
    # Deterministic FIFO pairing of omitted IDs on parallel functionCall / functionResponse
    assert [tc.call_id for tc in req.messages[1].tool_calls] == [tr.call_id for tr in req.trailing_tool_results]
    # Gemini uppercase schema types normalized to lowercase
    assert req.tools[0].input_schema["type"] == "object"
    assert req.tools[0].input_schema["properties"]["city"]["type"] == "string"
    assert req.tool_choice_mode == "tool" and req.tool_choice_name == "get_weather"
    assert len(req.tools) == 1 and len(req.all_tools) == 2
    assert "valid JSON" in req.response_format_instruction

    # 2) Usage metadata must NOT double-count thoughtsTokenCount inside candidatesTokenCount
    u = UsageStats(input_tokens=1000, cached_read_tokens=500, output_tokens=200, thought_tokens=150)
    gm_u = u.to_gemini_dict()
    assert gm_u["promptTokenCount"] == 1500
    assert gm_u["cachedContentTokenCount"] == 500
    assert gm_u["candidatesTokenCount"] == 50
    assert gm_u["thoughtsTokenCount"] == 150
    assert gm_u["totalTokenCount"] == 1700

    # 3) Non-streaming response & SSE / JSON-array encoders
    resp = build_gemini_response(
        response_id="resp_1",
        model="gemini-4-carbon-low",
        text="Hello",
        thought="Thinking...",
        tool_calls=[ToolCallRecord(call_id="c1", name="fn", arguments={"x": 1})],
        usage=u,
        stop_reason="end_turn",
    )
    parts = resp["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "Thinking...", "thought": True}
    assert parts[1] == {"text": "Hello"}
    assert parts[2] == {"functionCall": {"id": "c1", "name": "fn", "args": {"x": 1}}}
    assert resp["candidates"][0]["finishReason"] == "STOP"

    enc_json = GeminiSSEEncoder("resp_2", "gemini-4-carbon-low", sse=False)
    raw_stream = "".join(enc_json.emit_thought("T") + enc_json.emit_text("Hi") + enc_json.emit_done("STOP", u))
    arr = json.loads(raw_stream)
    assert isinstance(arr, list) and len(arr) == 3
    assert arr[-1]["candidates"][0]["finishReason"] == "STOP"
    assert arr[-1]["usageMetadata"]["totalTokenCount"] == 1700

    # 4) System-only contents=[] succeeds; truly empty contents=[] or fileData raises ValueError (400)
    req_sys = parse_gemini_request(
        {"systemInstruction": {"parts": [{"text": "Only system"}]}, "contents": []},
        model_id="gemini-4-carbon-low",
    )
    assert req_sys.system_prompt == "Only system" and len(req_sys.messages) == 1
    with pytest.raises(ValueError, match="non-empty list"):
        parse_gemini_request({"contents": []}, model_id="gemini-4-carbon-low")
    with pytest.raises(ValueError, match="fileData"):
        parse_gemini_request(
            {"contents": [{"role": "user", "parts": [{"fileData": {"mimeType": "image/png", "fileUri": "gs://x"}}]}]},
            model_id="gemini-4-carbon-low",
        )

    # 5) P1-3: Mixed explicit-ID + omitted-ID multi-turn functionCall/functionResponse keeps FIFO synced
    req_fifo = parse_gemini_request(
        {
            "contents": [
                {"role": "user", "parts": [{"text": "t1"}]},
                {"role": "model", "parts": [{"functionCall": {"id": "call_t1", "name": "search", "args": {"q": "a"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"id": "call_t1", "name": "search", "response": {"ok": 1}}}]},
                {"role": "model", "parts": [{"functionCall": {"id": "call_t2", "name": "search", "args": {"q": "b"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "search", "response": {"ok": 2}}}]},
            ]
        },
        model_id="gemini-4-carbon-low",
    )
    assert req_fifo.trailing_tool_results[0].call_id == "call_t2"

    # 6) P1-4: Historical non-image inlineData (PDF) still fails 400 (not silently dropped as image),
    #    and invalid base64 text inlineData fails 400 with strict validate=True
    with pytest.raises(ValueError, match="Unsupported image MIME type"):
        parse_gemini_request(
            {
                "contents": [
                    {"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": "NOT_B64!!!"}}]},
                    {"role": "user", "parts": [{"text": "latest"}]},
                ]
            },
            model_id="gemini-4-carbon-low",
            history_keep_images=4,
        )
    with pytest.raises(ValueError, match="Invalid base64 text payload"):
        parse_gemini_request(
            {
                "contents": [
                    {"role": "user", "parts": [{"inlineData": {"mimeType": "text/plain", "data": "!!!hello123!!!"}}]}
                ]
            },
            model_id="gemini-4-carbon-low",
        )

    # 7) P2-1 & P2-2: Non-dict generationConfig rejected 400; bare string trailing user turn prunes old images cleanly
    with pytest.raises(ValueError, match="generationConfig"):
        parse_gemini_request(
            {"generationConfig": "bad", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            model_id="gemini-4-carbon-low",
        )
    req_prune_str = parse_gemini_request(
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": png_b64}} for _ in range(5)],
                },
                "now summarize",
            ]
        },
        model_id="gemini-4-carbon-low",
        max_images=3,
        history_keep_images=1,
    )
    assert len(req_prune_str.messages[0].images) == 1


def test_gemini_http_endpoints_e2e_and_stats(tmp_path: pathlib.Path):
    async def _scenario():
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=8765,
            api_key="gw-secret-key",
            panel_password="panel-secret-password",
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
                tok = (await client.post("/auth/login", json={"password": "panel-secret-password"})).json()["token"]
                panel_hdr = {"Authorization": f"Bearer {tok}"}
                st = (await client.post("/auth/start", headers=panel_hdr, json={"account_id": "gem1", "label": "gem1"})).json()
                cb = await client.post("/auth/callback-url", headers=panel_hdr, json={"flow_id": st["flow_id"], "code": "GEMUSER"})
                assert cb.status_code == 200

                # 1) Auth failure returns Gemini RPC UNAUTHENTICATED envelope
                r_unauth = await client.post("/v1beta/models/gemini-4-carbon-low:generateContent", json={"contents": []})
                assert r_unauth.status_code == 401
                assert r_unauth.json()["error"]["status"] == "UNAUTHENTICATED"

                # 2) List & single model metadata + P1-1 trailing-slash & invalid GET/POST edge cases
                r_list = await client.get("/v1beta/models", headers={"x-goog-api-key": "gw-secret-key"})
                assert r_list.status_code == 200
                assert "countTokens" in r_list.json()["models"][0]["supportedGenerationMethods"]
                assert (await client.get("/v1beta/models/", headers={"x-goog-api-key": "gw-secret-key"})).status_code == 200
                assert (await client.get("/v1/models/", headers={"Authorization": "Bearer gw-secret-key"})).status_code == 200
                assert (await client.get("/antigravity/v1/models/", headers={"Authorization": "Bearer gw-secret-key"})).status_code == 200
                assert (await client.get("/v1beta/models/gemini-4-carbon:generateContent", headers={"x-goog-api-key": "gw-secret-key"})).status_code == 404
                assert (await client.get("/v1beta/models/models/models/", headers={"x-goog-api-key": "gw-secret-key"})).status_code == 404
                assert (await client.post("/v1beta/models/:generateContent", headers={"x-goog-api-key": "gw-secret-key"}, json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})).status_code == 400

                r_one = await client.get("/v1beta/models/gemini-4-carbon-low", headers={"x-goog-api-key": "gw-secret-key"})
                assert r_one.status_code == 200
                assert r_one.json()["name"] == "models/gemini-4-carbon-low"

                # 3) Non-streaming generateContent via x-goog-api-key + ?key= + /v1/models alias
                r_gen = await client.post(
                    "/v1beta/models/gemini-4-carbon-low:generateContent",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={"contents": [{"role": "user", "parts": [{"text": "Hello Gemini"}]}]},
                )
                assert r_gen.status_code == 200, r_gen.text
                body_gen = r_gen.json()
                assert body_gen["candidates"][0]["finishReason"] == "STOP"
                assert any(p.get("text") and not p.get("thought") for p in body_gen["candidates"][0]["content"]["parts"])
                assert body_gen["usageMetadata"]["totalTokenCount"] > 0

                r_v1 = await client.post(
                    "/antigravity/v1beta/models/models/gemini-4-carbon-low:generateContent?key=gw-secret-key",
                    json={"systemInstruction": {"parts": [{"text": "Say hi"}]}, "contents": []},
                )
                assert r_v1.status_code == 200, r_v1.text

                # 4) Streaming SSE (?alt=sse) and raw JSON array (no alt=sse)
                r_sse = await client.post(
                    "/v1beta/models/gemini-4-carbon-low:streamGenerateContent?alt=sse",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={"contents": [{"role": "user", "parts": [{"text": "Stream SSE"}]}]},
                )
                assert r_sse.status_code == 200
                assert "text/event-stream" in r_sse.headers.get("content-type", "")
                sse_events = [
                    json.loads(line[6:])
                    for line in r_sse.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert len(sse_events) >= 2
                assert sse_events[-1]["candidates"][0]["finishReason"] == "STOP"
                assert sse_events[-1]["usageMetadata"]["totalTokenCount"] > 0

                r_arr = await client.post(
                    "/v1/models/gemini-4-carbon-low:streamGenerateContent",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={"contents": [{"role": "user", "parts": [{"text": "Stream JSON array"}]}]},
                )
                assert r_arr.status_code == 200
                assert "application/json" in r_arr.headers.get("content-type", "")
                arr_body = r_arr.json()
                assert isinstance(arr_body, list) and arr_body[-1]["candidates"][0]["finishReason"] == "STOP"

                # 5) Gemini countTokens (supports generateContentRequest wrapper & caps base64 image inflation)
                r_cnt = await client.post(
                    "/v1beta/models/gemini-4-carbon-low:countTokens",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={
                        "generateContentRequest": {
                            "contents": [
                                {
                                    "role": "user",
                                    "parts": [
                                        {"text": "describe image"},
                                        {"inlineData": {"mimeType": "image/png", "data": "A" * 200000}},
                                    ],
                                }
                            ]
                        }
                    },
                )
                assert r_cnt.status_code == 200
                assert 258 <= r_cnt.json()["totalTokens"] < 2000
                # P1-2: countTokens rejects scalar contents/messages and counts prompt/input when provided
                assert (
                    await client.post(
                        "/v1beta/models/gemini-4-carbon-low:countTokens",
                        headers={"x-goog-api-key": "gw-secret-key"},
                        json={"contents": 123},
                    )
                ).status_code == 400
                r_cnt_prompt = await client.post(
                    "/v1beta/models/gemini-4-carbon-low:countTokens",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={"prompt": "这是一段用于验证 countTokens 能够正常计数的中文长文本内容" * 10},
                )
                assert r_cnt_prompt.status_code == 200 and r_cnt_prompt.json()["totalTokens"] > 100

                # 6) Empty contents returns Gemini 400 INVALID_ARGUMENT and logs structural-only metadata (no secret leak)
                r_bad = await client.post(
                    "/v1beta/models/gemini-4-carbon-low:generateContent",
                    headers={"x-goog-api-key": "gw-secret-key"},
                    json={"contents": []},
                )
                assert r_bad.status_code == 400
                assert r_bad.json()["error"]["status"] == "INVALID_ARGUMENT"
                recent_logs = app.state.log_buffer.snapshot(level="WARNING", limit=20)
                assert any("HTTP 400 on /v1beta/models/gemini-4-carbon-low:generateContent" in e["message"] for e in recent_logs)
                assert not any("gw-secret-key" in e["message"] for e in recent_logs)

                # 7) Stats collector records Gemini protocol separately
                gem_stats = (await client.get("/panel/stats/accounts?scope=today&protocol=gemini", headers=panel_hdr)).json()
                assert gem_stats["protocol"] == "gemini"
                assert gem_stats["summary"]["active_accounts"] == 1
                assert gem_stats["summary"]["total_requests"] == 4

    _run(_scenario())
