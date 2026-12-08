"""Pure unit tests for translators, schema sanitizer, SSE encoders, and prefix hashing."""

from __future__ import annotations

import base64
import json

import pytest

from agw_acp.translators import (
    AnthropicSSEEncoder,
    OpenAISSEEncoder,
    ToolCallRecord,
    ToolNameMapper,
    UsageStats,
    build_acp_prompt_blocks,
    format_openai_models_list,
    parse_anthropic_request,
    parse_model_spec,
    parse_openai_request,
    sanitize_json_schema,
)


def test_parse_model_spec_suffixes_and_overrides():
    s1 = parse_model_spec("gemini-4-neon-xhigh")
    assert (s1.acp_model, s1.thought_level) == ("gemini-4-neon", "xhigh")

    s2 = parse_model_spec("claude-sonnet-5-5-medium")
    assert (s2.acp_model, s2.thought_level) == ("claude-sonnet-5-5", "medium")

    s3 = parse_model_spec("claude-opus-5-5", default_thought_level="low")
    assert (s3.acp_model, s3.thought_level) == ("claude-opus-5-5", "low")

    s4 = parse_model_spec("claude-opus-5-5-low", explicit_effort="high")
    assert (s4.acp_model, s4.thought_level) == ("claude-opus-5-5", "high")

    s5 = parse_model_spec("gemini-pro-orchestrator-neon")
    assert (s5.acp_model, s5.thought_level) == ("gemini-pro-orchestrator-neon", None)


def test_tool_name_mapper_sanitizes_and_resolves_collisions_and_mcp_prefix():
    mapper = ToolNameMapper(server_name="vt")
    m1 = mapper.register("fs.read/file")
    m2 = mapper.register("fs_read_file")
    assert m1 != m2
    assert mapper.to_original(m1) == "fs.read/file"
    assert mapper.to_original(f"mcp_vt_{m1}") == "fs.read/file"
    assert mapper.to_original(m2) == "fs_read_file"


def test_sanitize_json_schema_handles_nullable_and_bounds_huge_schemas():
    raw = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
            "nullable_list": {"type": ["string", "null"], "description": "ok"},
            "nullable_anyof": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            **{f"field_{i}": {"type": "string", "description": "x"} for i in range(100)},
        },
        "required": ["nullable_list"],
    }
    cleaned = sanitize_json_schema(raw, max_nodes=30)
    assert "$schema" not in cleaned
    assert cleaned["type"] == "object"
    assert cleaned["properties"]["nullable_list"]["type"] == "string"
    assert cleaned["properties"]["nullable_anyof"]["type"] == "integer"
    assert len(cleaned["properties"]) < 35


def test_parse_openai_request_rejects_remote_image_url_and_accepts_base64_data_uri():
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    ok = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                },
            ],
        }
    )
    assert ok.system_prompt == "Be brief."
    assert len(ok.messages) == 1
    assert len(ok.messages[0].images) == 1
    assert ok.messages[0].images[0].mime_type == "image/png"

    blocks = build_acp_prompt_blocks(ok, incremental_only=False, embed_system_in_prompt=True)
    assert blocks[0]["type"] == "text" and "<system_instructions>" in blocks[0]["text"]
    assert blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/png"

    with pytest.raises(ValueError, match="Only inline base64"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}],
                    }
                ],
            }
        )


def test_parse_openai_and_anthropic_tool_choice_none_strips_tools():
    oa = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "tool_choice": "none",
            "tools": [{"type": "function", "function": {"name": "foo", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert oa.tools == ()

    ant = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5",
            "thinking": {"type": "enabled", "budget_tokens": 12000},
            "tool_choice": {"type": "none"},
            "tools": [{"name": "foo", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert ant.tools == ()
    assert ant.model_spec.thought_level == "high"


def test_prefix_hash_matches_post_turn_full_history_hash():
    req1 = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [{"role": "user", "content": "Turn 1"}],
        }
    )
    post_turn_1 = req1.full_history_hash(assistant_text="Answer 1")

    req2 = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Answer 1"},
                {"role": "user", "content": "Turn 2"},
            ],
        }
    )
    assert req2.prefix_hash() == post_turn_1

    req2_edited = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "user", "content": "Turn 1 EDITED"},
                {"role": "assistant", "content": "Answer 1"},
                {"role": "user", "content": "Turn 2"},
            ],
        }
    )
    assert req2_edited.prefix_hash() != post_turn_1


def test_openai_and_anthropic_sse_encoders_emit_valid_frames():
    oa = OpenAISSEEncoder("chatcmpl-1", "claude-sonnet-5-5-low", include_usage=True)
    frames = []
    frames.extend(oa.emit_thought("plan"))
    frames.extend(oa.emit_text("hello"))
    frames.extend(oa.emit_tool_calls([ToolCallRecord("call_1", "get_weather", {"city": "Tokyo"})]))
    frames.extend(oa.emit_done("tool_calls", UsageStats(input_tokens=100, output_tokens=20, cached_read_tokens=80)))

    assert frames[-1] == "data: [DONE]\n\n"
    parsed = [json.loads(f[len("data: ") :]) for f in frames[:-1]]
    assert parsed[0]["choices"][0]["delta"]["role"] == "assistant"
    assert parsed[1]["choices"][0]["delta"]["reasoning_content"] == "plan"
    assert parsed[2]["choices"][0]["delta"]["content"] == "hello"
    assert parsed[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert parsed[4]["choices"][0]["finish_reason"] == "tool_calls"
    assert parsed[5]["usage"]["prompt_tokens_details"]["cached_tokens"] == 80

    ant = AnthropicSSEEncoder("msg_1", "claude-sonnet-5-5-low")
    aframes = []
    aframes.extend(ant.emit_thought("hmm"))
    aframes.extend(ant.emit_text("hi"))
    aframes.extend(ant.emit_tool_calls([ToolCallRecord("call_1", "get_weather", {"city": "Tokyo"})]))
    aframes.extend(ant.emit_done("tool_use", UsageStats(input_tokens=100, output_tokens=20)))

    event_names = [f.splitlines()[0].split(": ", 1)[1] for f in aframes]
    assert event_names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    # Verify strictly ascending block indices 0 (thinking), 1 (text), 2 (tool_use)
    starts = [json.loads(f.splitlines()[1][6:]) for f in aframes if f.startswith("event: content_block_start")]
    assert [s["index"] for s in starts] == [0, 1, 2]
    assert [s["content_block"]["type"] for s in starts] == ["thinking", "text", "tool_use"]


def test_format_openai_models_list_deduplicates():
    out = format_openai_models_list(
        [
            {"modelId": "gemini-4-carbon-low"},
            {"modelId": "gemini-4-carbon-low"},
            {"modelId": "claude-opus-5-5-high"},
        ]
    )
    assert out["object"] == "list"
    assert [m["id"] for m in out["data"]] == ["gemini-4-carbon-low", "claude-opus-5-5-high"]


def test_p1_5_p1_8_p1_9_p1_10_validation_and_edge_cases():
    from agw_acp.config import _parse_command

    # P1-8: Windows quoted path strips surrounding quotes
    parsed = _parse_command('"C:\\Program Files\\Antigravity\\agy.exe"')
    assert parsed == ("C:\\Program Files\\Antigravity\\agy.exe",)

    # P1-10: Non-list tool_calls and non-string image_url raise ValueError (mapped to 400, not 500)
    with pytest.raises(ValueError, match="tool_calls"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "messages": [{"role": "assistant", "tool_calls": 123}, {"role": "user", "content": "hi"}],
            }
        )
    with pytest.raises(ValueError, match="image_url.url"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 12345}}]}],
            }
        )

    # P1-9: Cumulative multi-image byte limit enforced
    small_png = base64.b64encode(b"\x89PNG" + (b"x" * 2000)).decode("ascii")
    with pytest.raises(ValueError, match="Total image payload"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small_png}"}},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small_png}"}},
                        ],
                    }
                ],
            },
            max_image_bytes=3000,
            max_total_image_bytes=3500,
        )

    # P1-5: Anthropic tool_result accompanied by whitespace-only text block still extracts trailing_tool_results
    ant = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "messages": [
                {"role": "user", "content": "call tool"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "f", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"},
                        {"type": "text", "text": "   \n  "},
                    ],
                },
            ],
        }
    )
    assert len(ant.trailing_tool_results) == 1
    assert ant.trailing_tool_results[0].call_id == "call_1"

    # P2-3: Duplicate tool names deduplicated cleanly
    oa_dup = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "tools": [
                {"type": "function", "function": {"name": "dup_tool", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "dup_tool", "parameters": {"type": "object"}}},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert len(oa_dup.tools) == 1


def test_newapi_usage_accounting_semantics_and_stream_options():
    """Verify empirical agy acp 1.5.21 usage mapping:
    - OpenAI prompt_tokens is INCLUSIVE of cached_read + cached_write (prompt_tokens >= cached_tokens).
    - outputTokens already includes thoughtTokens (never double-counted).
    - Anthropic keeps input_tokens uncached and cache_read/cache_creation separate.
    """
    # Empirical cached turn: inputTokens=2129 (uncached), cachedReadTokens=1764, outputTokens=81 (includes thoughtTokens=74)
    u = UsageStats.from_acp_usage(
        {
            "inputTokens": 2129,
            "outputTokens": 81,
            "cachedReadTokens": 1764,
            "cachedWriteTokens": 50,
            "thoughtTokens": 74,
        }
    )
    oa = u.to_openai_dict()
    assert oa["prompt_tokens"] == 2129 + 1764 + 50
    assert oa["prompt_tokens"] >= oa["prompt_tokens_details"]["cached_tokens"]
    assert oa["prompt_tokens_details"]["cached_tokens"] == 1764
    assert oa["prompt_tokens_details"]["cache_creation_input_tokens"] == 50
    assert oa["completion_tokens"] == 81  # NOT 81 + 74
    assert oa["completion_tokens_details"]["reasoning_tokens"] == 74
    assert oa["total_tokens"] == (2129 + 1764 + 50) + 81

    ant = u.to_anthropic_dict()
    assert ant["input_tokens"] == 2129
    assert ant["output_tokens"] == 81
    assert ant["cache_read_input_tokens"] == 1764
    assert ant["cache_creation_input_tokens"] == 50

    # stream_options: omitted -> None (gateway applies always_stream_usage), explicit false -> False, true -> True
    req_omitted = parse_openai_request({"model": "gemini-4-carbon-low", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert req_omitted.include_usage is None
    req_false = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "stream": True,
            "stream_options": {"include_usage": False},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert req_false.include_usage is False
    req_true = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert req_true.include_usage is True

    # P1-2: Malformed/bool/NaN usage fields safely coerce to 0 without crashing a completed turn
    bad_u = UsageStats.from_acp_usage(
        {
            "inputTokens": True,
            "outputTokens": "not-a-number",
            "cachedReadTokens": float("nan"),
            "cache_creation_input_tokens": -50,
            "thoughtTokens": [1, 2],
        }
    )
    assert bad_u == UsageStats(0, 0, 0, 0, 0)
    # Invalid stream_options types raise ValueError (400) instead of silently turning falsy strings into True
    with pytest.raises(ValueError, match="stream_options"):
        parse_openai_request({"model": "gemini-4-carbon-low", "stream_options": "bad", "messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(ValueError, match="include_usage"):
        parse_openai_request({"model": "gemini-4-carbon-low", "stream_options": {"include_usage": "false"}, "messages": [{"role": "user", "content": "hi"}]})


def test_mid_and_trailing_system_position_rich_blocks_and_history_images():
    """Verify mid/trailing system messages stay in exact chronological position, rich blocks aren't dropped, and history images survive."""
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nimg1").decode("ascii")
    doc_b64 = base64.b64encode("正文文档内容DOC_42".encode("utf-8")).decode("ascii")
    req = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "system", "content": "TOP_SYS"},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "FIRST_USER"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": doc_b64}},
                    ],
                },
                {"role": "assistant", "content": "FIRST_ASST"},
                {"role": "system", "content": "MID_SYS_INJECTION"},
                {"role": "user", "content": "SECOND_USER"},
                {"role": "system", "content": "TAIL_POST_HISTORY_SYS"},
            ],
        }
    )
    assert req.system_prompt == "TOP_SYS"
    assert [m.role for m in req.messages] == ["user", "assistant", "system", "user", "system"]
    assert "FIRST_USER" in req.messages[0].text and "正文文档内容DOC_42" in req.messages[0].text

    blocks = build_acp_prompt_blocks(req, incremental_only=False, embed_system_in_prompt=True)
    # Image in earlier user message MUST be preserved in blocks!
    image_blocks = [b for b in blocks if b["type"] == "image"]
    assert len(image_blocks) == 1
    full_text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
    assert full_text.index("TOP_SYS") < full_text.index("FIRST_USER")
    assert full_text.index("FIRST_USER") < full_text.index("FIRST_ASST")
    assert full_text.index("FIRST_ASST") < full_text.index("MID_SYS_INJECTION")
    assert full_text.index("MID_SYS_INJECTION") < full_text.index("SECOND_USER")
    assert full_text.index("SECOND_USER") < full_text.index("TAIL_POST_HISTORY_SYS")
    assert "MID_SYS_INJECTION" not in req.system_prompt
    assert "TAIL_POST_HISTORY_SYS" not in req.system_prompt

    # Anthropic document block + mixed tool_result + trailing text addendum
    ant = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "document", "source": {"type": "text", "data": "ANTHROPIC_DOC_99"}},
                        {"type": "text", "text": "Read this"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_a", "name": "lookup", "input": {"q": "x"}}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call_a", "content": "FOUND_VAL"},
                        {"type": "text", "text": "<system-reminder>keep going</system-reminder>"},
                    ],
                },
            ],
        }
    )
    assert "ANTHROPIC_DOC_99" in ant.messages[0].text
    assert len(ant.trailing_tool_results) == 1
    assert ant.trailing_tool_results[0].call_id == "call_a"
    assert "<system-reminder>keep going</system-reminder>" in ant.trailing_addendum_text
    assert ant.trailing_addendum_has_images is False

    # Parallel OpenAI tool results grouped cleanly outside <conversation_history> with already-executed guidance
    req_tools = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f1", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f2", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "R1"},
                {"role": "tool", "tool_call_id": "c2", "content": "R2"},
            ],
        }
    )
    tblocks = build_acp_prompt_blocks(req_tools, incremental_only=False, embed_system_in_prompt=True)
    ttext = "\n".join(b["text"] for b in tblocks if b["type"] == "text")
    hist_end = ttext.index("</conversation_history>")
    assert ttext.index("[ToolResult id=c1]: R1") > hist_end
    assert ttext.index("[ToolResult id=c2]: R2") > hist_end
    assert "ALREADY been executed" in ttext


def test_empty_or_missing_messages_with_system_or_fallback_inputs():
    """System-only Anthropic/OpenAI payloads (including New-API Go nil/empty messages) and input/prompt/contents fallbacks."""
    # 1) Anthropic system-only with messages=[] / messages=None / omitted messages (New-API OpenAI->Anthropic relay)
    for raw_msgs in ([], None):
        req = parse_anthropic_request(
            {"model": "claude-sonnet-5-5-low", "system": "请只输出 OK", "messages": raw_msgs}
        )
        assert req.system_prompt == "请只输出 OK"
        assert len(req.messages) == 1 and req.messages[0].role == "user"
    req_omitted = parse_anthropic_request({"model": "claude-sonnet-5-5-low", "system": [{"type": "text", "text": "SYS_BLK"}]})
    assert req_omitted.system_prompt == "SYS_BLK"
    assert len(req_omitted.messages) == 1 and req_omitted.messages[0].role == "user"

    # 2) Anthropic with role='system' inside messages list
    req_ant_sys_msg = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "messages": [{"role": "system", "content": "INLINE_SYS"}],
        }
    )
    assert req_ant_sys_msg.system_prompt == "INLINE_SYS"
    assert len(req_ant_sys_msg.messages) == 1 and req_ant_sys_msg.messages[0].role == "user"

    # 3) OpenAI system-only via top-level system/instructions with messages=[] or None
    req_oai_sys = parse_openai_request(
        {"model": "gemini-4-carbon-low", "instructions": "TOP_INSTR", "messages": []}
    )
    assert req_oai_sys.system_prompt == "TOP_INSTR"
    assert len(req_oai_sys.messages) == 1 and req_oai_sys.messages[0].role == "user"

    # 4) OpenAI Responses API `input` (str + structured list with function_call / function_call_output + input_image)
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nimg_resp").decode("ascii")
    req_resp_str = parse_openai_request({"model": "gemini-4-carbon-low", "instructions": "BE_BRIEF", "input": "hello"})
    assert req_resp_str.system_prompt == "BE_BRIEF"
    assert req_resp_str.messages[0].text == "hello"

    req_resp_list = parse_openai_request(
        {
            "model": "gemini-4-carbon-low",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "check pic"},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
                    ],
                },
                {"type": "function_call", "call_id": "fc_1", "name": "lookup", "arguments": '{"k":"v"}'},
                {"type": "function_call_output", "call_id": "fc_1", "output": "FOUND"},
            ],
        }
    )
    assert [m.role for m in req_resp_list.messages] == ["user", "assistant", "tool"]
    assert len(req_resp_list.messages[0].images) == 1
    assert req_resp_list.messages[1].tool_calls[0].name == "lookup"
    assert req_resp_list.trailing_tool_results[0].content == "FOUND"

    # Non-data HTTP input_image must still be rejected by the base64 image guard
    with pytest.raises(ValueError, match="base64"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "https://example.com/x.png"}],
                    }
                ],
            }
        )

    # 5) Legacy `prompt` and Gemini `contents` + `systemInstruction` fallbacks
    req_prompt = parse_openai_request({"model": "gemini-4-carbon-low", "prompt": ["line1", "line2"]})
    assert req_prompt.messages[0].text == "line1\nline2"

    req_gem = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "systemInstruction": {"parts": [{"text": "GEM_SYS"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "hi gem"}, {"inlineData": {"mimeType": "image/png", "data": png_b64}}]},
                {"role": "model", "parts": [{"text": "hello human"}]},
            ],
        }
    )
    assert req_gem.system_prompt == "GEM_SYS"
    assert [m.role for m in req_gem.messages] == ["user", "assistant"]
    assert len(req_gem.messages[0].images) == 1

    # 6) Truly empty or invalid-type messages still raise ValueError (HTTP 400)
    for fn in (parse_openai_request, parse_anthropic_request):
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low", "messages": []})
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low"})
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low", "system": "SYS", "messages": "not-a-list"})
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low", "system": "SYS", "messages": 123})
        # P1-4: Empty dicts / bools / numbers in system/instructions must not coerce into truthy strings
        for bad_sys in ({}, False, 0, {"parts": "not-a-list"}, "   "):
            with pytest.raises(ValueError, match="non-empty list"):
                fn({"model": "gemini-4-carbon-low", "system": bad_sys, "messages": []})
            with pytest.raises(ValueError, match="non-empty list"):
                fn({"model": "gemini-4-carbon-low", "instructions": bad_sys, "messages": []})
        # P1-2: Degenerate input items ({}, reasoning, empty-name function_call) must not produce bogus user turns
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low", "input": [{}, {"foo": "bar"}, {"type": "reasoning", "id": "r1"}]})
        with pytest.raises(ValueError, match="non-empty list"):
            fn({"model": "gemini-4-carbon-low", "input": [{"type": "function_call", "call_id": "c1"}]})

    # P1-1: Deeply nested JSON string in tool arguments must raise ValueError (400), never RecursionError (500)
    deep_json = "[" * 4000 + "]" * 4000
    with pytest.raises(ValueError, match="depth"):
        parse_anthropic_request(
            {
                "model": "claude-sonnet-5-5-low",
                "input": [{"type": "function_call", "call_id": "c1", "name": "fn", "arguments": deep_json}],
            }
        )
    with pytest.raises(ValueError, match="depth"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": deep_json}}],
                    }
                ],
            }
        )

    # P1-2: Reasoning item after latest user images must NOT advance last_user_idx or bypass max_images
    six_imgs = [{"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"} for _ in range(6)]
    with pytest.raises(ValueError, match="Too many images"):
        parse_openai_request(
            {
                "model": "gemini-4-carbon-low",
                "input": [
                    {"type": "message", "role": "user", "content": six_imgs},
                    {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "..."}]},
                ],
            },
            max_images=5,
            history_keep_images=2,
        )

    # P1-3: Anthropic trailing system after tool_result & parallel fallback function_call/output coalescing
    req_ant_trail = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "f1", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "RES_1"}]},
                {"role": "system", "content": "POST_TOOL_SYS"},
            ],
        }
    )
    assert len(req_ant_trail.trailing_tool_results) == 1
    assert req_ant_trail.trailing_tool_results[0].call_id == "tu_1"
    assert "POST_TOOL_SYS" in req_ant_trail.trailing_addendum_text

    req_par = parse_anthropic_request(
        {
            "model": "claude-sonnet-5-5-low",
            "input": [
                {"type": "message", "role": "user", "content": "run two"},
                {"type": "function_call", "call_id": "p1", "name": "f1", "arguments": '{"a":1}'},
                {"type": "function_call", "call_id": "p2", "name": "f2", "arguments": '{"b":2}'},
                {"type": "function_call_output", "call_id": "p1", "output": "O1"},
                {"type": "function_call_output", "call_id": "p2", "output": "O2"},
            ],
        }
    )
    assert len(req_par.messages) == 3  # user, coalesced assistant(2 tool_calls), coalesced tool(2 tool_results)
    assert len(req_par.messages[1].tool_calls) == 2
    assert [tr.call_id for tr in req_par.trailing_tool_results] == ["p1", "p2"]
