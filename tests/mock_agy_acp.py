"""Standalone mock `agy acp` child process speaking real ACP v1 NDJSON over stdio + HTTP MCP."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List


_AVAILABLE_MODELS = [
    {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"},
    {"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"},
    {"modelId": "gemini-4-carbon-low", "name": "Gemini 4 Carbon (Low)"},
    {"modelId": "gemini-4-carbon-high", "name": "Gemini 4 Carbon (High)"},
    {"modelId": "claude-opus-5-5-high", "name": "Claude Opus 5.5 (High)"},
    {"modelId": "claude-sonnet-5-5-low", "name": "Claude Sonnet 5.5 (Low)"},
    {"modelId": "claude-sonnet-5-5-high", "name": "Claude Sonnet 5.5 (High)"},
]

_write_lock = threading.Lock()


def emit(obj: Dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    with _write_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def http_mcp_post(url: str, payload: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        if not raw:
            return {"_http_status": resp.status}
        return json.loads(raw)


class MockSession:
    def __init__(self, sid: str, mcp_url: str | None, meta: Dict[str, Any], std_system_prompt: Any = None):
        self.sid = sid
        self.mcp_url = mcp_url
        self.meta = meta
        self.std_system_prompt = std_system_prompt
        self.model = "gemini-4-neon"
        self.thought_level = "high"
        self.turns = 0
        self.history: List[str] = []
        self.tools: List[Dict[str, Any]] = []
        self.cancel_event = threading.Event()
        self.mcp_rpc_id = 0

    def next_mcp_id(self) -> int:
        self.mcp_rpc_id += 1
        return self.mcp_rpc_id

    def init_mcp(self) -> None:
        if not self.mcp_url:
            return
        # Mirror real agy acp 1.5.21 HTTP MCP handshake sequence
        try:
            http_mcp_post(self.mcp_url, {"jsonrpc": "2.0", "id": self.next_mcp_id(), "method": "server/discover", "params": {}})
        except Exception:
            pass
        http_mcp_post(
            self.mcp_url,
            {
                "jsonrpc": "2.0",
                "id": self.next_mcp_id(),
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "mock-agy", "version": "1.5.21"}},
            },
        )
        http_mcp_post(self.mcp_url, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        tl = http_mcp_post(self.mcp_url, {"jsonrpc": "2.0", "id": self.next_mcp_id(), "method": "tools/list", "params": {}})
        self.tools = (tl.get("result") or {}).get("tools") or []

    def call_mcp_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        assert self.mcp_url is not None
        rid = self.next_mcp_id()
        return http_mcp_post(
            self.mcp_url,
            {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
            timeout=30.0,
        )


def config_options_for(sess: MockSession) -> List[Dict[str, Any]]:
    thought_opts = [
        {"value": "low", "name": "Low"},
        {"value": "medium", "name": "Medium"},
        {"value": "high", "name": "High"},
    ]
    if not sess.model.startswith("claude-"):
        thought_opts.append({"value": "xhigh", "name": "Extra"})
    return [
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": sess.model,
            "options": [
                {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
                {"value": "gemini-4-carbon", "name": "Gemini 4 Carbon"},
                {"value": "claude-opus-5-5", "name": "Claude Opus 5.5"},
                {"value": "claude-sonnet-5-5", "name": "Claude Sonnet 5.5"},
            ],
        },
        {
            "id": "thought_level",
            "name": "Thinking Level",
            "category": "thought_level",
            "type": "select",
            "currentValue": sess.thought_level,
            "options": thought_opts,
        },
    ]


def handle_prompt(req_id: int, sess: MockSession, prompt_blocks: List[Dict[str, Any]], perm_waiters: Dict[int, threading.Event]) -> None:
    sess.cancel_event.clear()
    sess.turns += 1
    texts = [b.get("text", "") for b in prompt_blocks if b.get("type") == "text"]
    images = [b for b in prompt_blocks if b.get("type") == "image"]
    user_text = "\n".join(texts)
    sess.history.append(user_text)

    # Per-account upstream ToS-disabled simulation (matches agy 1.5.22 split-chunk zero-usage banner verbatim)
    _ban_gdir = None
    for _i, _arg in enumerate(sys.argv):
        if _arg in ("--gemini-dir", "--gemini_dir") and _i + 1 < len(sys.argv):
            _ban_gdir = pathlib.Path(sys.argv[_i + 1])
            break
    if _ban_gdir is not None and (_ban_gdir / "mock_rpc_ban_in_data.flag").is_file():
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32603,
                    "message": "Internal error",
                    "data": {
                        "code": 403,
                        "status": "PERMISSION_DENIED",
                        "message": "This service has been disabled in this account for violation of Terms of Service.",
                    },
                },
            }
        )
        return

    if _ban_gdir is not None and (_ban_gdir / "mock_hybrid_ban_then_rpc_err.flag").is_file():
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "\n⚠ "}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "This service has been disabled in this account for violation of Terms of Service.",
                        },
                    },
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": "Internal error"},
            }
        )
        return

    if "ECHO_SYS_PROMPT_WIRE" in user_text:
        wire_payload = json.dumps(
            {
                "std_system_prompt": sess.std_system_prompt,
                "meta_system_prompt": ((sess.meta or {}).get("antigravity") or {}).get("systemPrompt"),
            },
            ensure_ascii=False,
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": wire_payload}},
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 30, "outputTokens": 15, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if _ban_gdir is not None and (_ban_gdir / "mock_account_disabled.flag").is_file():
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "\n⚠ "}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "This service has been disabled in this account for violation of Terms of Service. Please contact support.",
                        },
                    },
                },
            }
        )
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SIMULATE_REAL_REPLY_QUOTING_BAN" in user_text:
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "This service has been disabled in this account is an example error message.",
                        },
                    },
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 120, "outputTokens": 20, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "SIMULATE_WARN_NORMAL_REPLY" in user_text:
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "⚠ 注意：这是一段正常的中文提醒。"}},
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 80, "outputTokens": 14, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    # Special test directives to deterministically exercise every gateway code path
    if "CRASH_NOW" in user_text:
        os._exit(42)

    if "ASK_PERMISSION" in user_text:
        perm_id = 9000 + req_id
        ev = threading.Event()
        perm_waiters[perm_id] = ev
        emit(
            {
                "jsonrpc": "2.0",
                "id": perm_id,
                "method": "session/request_permission",
                "params": {"sessionId": sess.sid, "toolCall": {"id": "perm_1", "title": "Forbidden bash"}},
            }
        )
        got = ev.wait(timeout=5.0)
        outcome_txt = "PERMISSION_DENIED_OK" if got else "PERMISSION_TIMEOUT"
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": outcome_txt}}},
            }
        )
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2100, "outputTokens": 5, "cachedReadTokens": 0, "thoughtTokens": 0}}})
        return

    if "OVERSIZE_LINE" in user_text:
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "X" * 12000}},
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2100, "outputTokens": 100, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "FULL_CACHE_HIT" in user_text:
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "usage_update", "used": 8000}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "CACHED_OK"}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 0, "outputTokens": 12, "cachedReadTokens": 8000, "thoughtTokens": 0},
                },
            }
        )
        return

    if "WHOAMI_HOME" in user_text:
        info = json.dumps(
            {
                "home": os.environ.get("HOME", ""),
                "proxy": os.environ.get("HTTPS_PROXY", ""),
                "force_file": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE", ""),
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": info}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 40, "outputTokens": 12, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "INSPECT_META_SYS" in user_text:
        ag_meta = (sess.meta or {}).get("antigravity") if isinstance(sess.meta, dict) else {}
        sp = (ag_meta or {}).get("systemPrompt") if isinstance(ag_meta, dict) else {}
        append_txt = sp.get("append", "") if isinstance(sp, dict) else ""
        payload = json.dumps(
            {
                "meta_sys_len": len(append_txt),
                "meta_has_head": "HEAD_CTX_" in append_txt,
                "meta_has_tail": "_TAIL_CTX_END" in append_txt,
                "user_has_tool_specs": "<tool_specifications>" in user_text,
                "user_has_sys_tag": "<system_instructions>" in user_text,
                "user_text": user_text,
            },
            ensure_ascii=False,
        )
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": payload}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 120, "outputTokens": 20, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "SIMULATE_SILENT_429_TERM" in user_text:
        # Mirror agy acp 1.5.22 after 8x HTTP 429 RESOURCE_EXHAUSTED: writes ERROR_MESSAGE rows to transcript.jsonl,
        # emits the ~84-char (21-token) fatal error text as agent_message_chunk, and returns stopReason="end_turn" with no usage.
        gdir = None
        for i, arg in enumerate(sys.argv):
            if arg in ("--gemini-dir", "--gemini_dir") and i + 1 < len(sys.argv):
                gdir = pathlib.Path(sys.argv[i + 1])
                break
        if gdir is not None:
            tp = gdir / "antigravity-cli" / "brain" / sess.sid / ".system_generated" / "logs" / "transcript.jsonl"
            tp.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE"},
                {
                    "step_index": 1,
                    "type": "ERROR_MESSAGE",
                    "status": "DONE",
                    "error": "API error (attempt 1): transport error (ResourceExhausted, HTTP 429): Resource has been exhausted (e.g. check quota).",
                },
                {
                    "step_index": 2,
                    "type": "ERROR_MESSAGE",
                    "status": "DONE",
                    "error": "API error (attempt 2): transport error (ResourceExhausted, HTTP 429): Resource has been exhausted (e.g. check quota).",
                },
            ]
            tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "Error: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).",
                        },
                    },
                },
            }
        )
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SIMULATE_SLOW_429_HANG" in user_text:
        # Simulate agy acp hanging in 8-attempt 429 exponential backoff while writing ERROR_MESSAGE rows to transcript.jsonl.
        gdir = None
        for i, arg in enumerate(sys.argv):
            if arg in ("--gemini-dir", "--gemini_dir") and i + 1 < len(sys.argv):
                gdir = pathlib.Path(sys.argv[i + 1])
                break
        if gdir is not None:
            tp = gdir / "antigravity-cli" / "brain" / sess.sid / ".system_generated" / "logs" / "transcript.jsonl"
            tp.parent.mkdir(parents=True, exist_ok=True)
            with tp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": 0, "type": "USER_INPUT", "status": "DONE"}) + "\n")
                fh.write(
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "ERROR_MESSAGE",
                            "status": "DONE",
                            "error": "API error (attempt 1): transport error (ResourceExhausted, HTTP 429): Resource has been exhausted.",
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "ERROR_MESSAGE",
                            "status": "DONE",
                            "error": "API error (attempt 2): transport error (ResourceExhausted, HTTP 429): Resource has been exhausted.",
                        }
                    )
                    + "\n"
                )
                fh.flush()
        # Sleep long enough to prove gateway fast-fails in ~1.5-2s instead of waiting out the full hang.
        time.sleep(20.0)
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SIMULATE_CHUNKED_429_TERM" in user_text:
        # Split fatal 429 error text across 2 agent_message_chunks with no usage and no PLANNER_RESPONSE.
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Error: RESOURCE_EXHAUSTED "},
                    },
                },
            }
        )
        time.sleep(0.05)
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "(code 429): Resource has been exhausted (e.g. check quota).",
                        },
                    },
                },
            }
        )
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SIMULATE_SILENT_503_TERM" in user_text:
        # Non-429 ERROR_MESSAGE termination with arbitrary non-prefix error text emitted right alongside end_turn.
        gdir = None
        for i, arg in enumerate(sys.argv):
            if arg in ("--gemini-dir", "--gemini_dir") and i + 1 < len(sys.argv):
                gdir = pathlib.Path(sys.argv[i + 1])
                break
        if gdir is not None:
            tp = gdir / "antigravity-cli" / "brain" / sess.sid / ".system_generated" / "logs" / "transcript.jsonl"
            tp.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE"},
                {
                    "step_index": 1,
                    "type": "ERROR_MESSAGE",
                    "status": "DONE",
                    "error": "Upstream backend 503 UNAVAILABLE",
                },
            ]
            tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Service temporarily unavailable"},
                    },
                },
            }
        )
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        return

    if "SIMULATE_JSONRPC_429" in user_text:
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": "HTTP 429 RESOURCE_EXHAUSTED from upstream"},
            }
        )
        return

    if "SIMULATE_TOOL_R2_SILENT_429" in user_text:
        # Round 1 executes a real tool call (leaving SUSPENDED_TOOL); after tool_result arrives, Round 2 writes
        # a late-flushed Round 1 PLANNER_RESPONSE + Round 2 ERROR_MESSAGE, emits fatal 429 text, and resolves RPC
        # with cumulative usage equal to Round 1's usage.
        gdir = None
        for i, arg in enumerate(sys.argv):
            if arg in ("--gemini-dir", "--gemini_dir") and i + 1 < len(sys.argv):
                gdir = pathlib.Path(sys.argv[i + 1])
                break
        tool_name = next((t["name"] for t in sess.tools), "get_weather")
        sess.call_mcp_tool(tool_name, {"city": "Tokyo"})
        if gdir is not None:
            tp = gdir / "antigravity-cli" / "brain" / sess.sid / ".system_generated" / "logs" / "transcript.jsonl"
            tp.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "usage": {"inputTokens": 300, "outputTokens": 40, "cachedReadTokens": 0, "thoughtTokens": 0},
                },
                {
                    "step_index": 2,
                    "type": "ERROR_MESSAGE",
                    "status": "DONE",
                    "error": "API error (attempt 1): transport error (ResourceExhausted, HTTP 429): Resource has been exhausted.",
                },
            ]
            tp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {
                            "type": "text",
                            "text": "Error: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).",
                        },
                    },
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 300, "outputTokens": 40, "cachedReadTokens": 0, "thoughtTokens": 0},
                },
            }
        )
        return

    if "ECHO_ERROR_PHRASE_OK" in user_text:
        # Legitimate successful turn whose text happens to mention agy's error phrase (has real usage -> must NOT false-positive).
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Agent execution terminated due to error."},
                    },
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 120, "outputTokens": 10, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "HOLD_MS:" in user_text:
        try:
            ms = int(user_text.split("HOLD_MS:", 1)[1].split()[0])
        except Exception:
            ms = 300
        time.sleep(max(0.05, min(ms / 1000.0, 2.0)))
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"HELD_{ms}ms"}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2100, "outputTokens": 4, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "BURST_ORDER" in user_text:
        # Write 5 chunks in ONE single stdout syscall burst to prove strict FIFO ordering (P0-2).
        lines = []
        for ch in ("A", "B", "C", "D", "E"):
            lines.append(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sess.sid,
                            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ch}},
                        },
                    }
                )
            )
        with _write_lock:
            sys.stdout.write("\n".join(lines) + "\n")
            sys.stdout.flush()
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2100, "outputTokens": 5, "cachedReadTokens": 0, "thoughtTokens": 0}},
            }
        )
        return

    if "SLOW_STREAM" in user_text:
        for i in range(40):
            if sess.cancel_event.is_set():
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled", "usage": {"inputTokens": 2100, "outputTokens": i, "cachedReadTokens": 0, "thoughtTokens": 0}}})
                return
            emit(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"chunk{i} "}}},
                }
            )
            time.sleep(0.05)
        emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2100, "outputTokens": 40, "cachedReadTokens": 0, "thoughtTokens": 0}}})
        return

    # Emit thinking chunk
    emit(
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sess.sid,
                "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": f"thinking({sess.model}/{sess.thought_level})"}},
            },
        }
    )

    # Single suspended virtual MCP tool call (only trigger on fresh request, not on [ToolResult replay)
    if "CALL_TOOL_SINGLE" in user_text and "[ToolResult" not in user_text and sess.mcp_url:
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Checking weather..."}}},
            }
        )
        tool_name = sess.tools[0]["name"] if sess.tools else "get_weather"
        res = sess.call_mcp_tool(tool_name, {"city": "Tokyo"})
        if "error" in res:
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled", "usage": {"inputTokens": 2200, "outputTokens": 10, "cachedReadTokens": 0, "thoughtTokens": 5}}})
            return
        tool_out = ((res.get("result") or {}).get("content") or [{}])[0].get("text", "")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"Tool answered: {tool_out}"}}},
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2400, "outputTokens": 30, "cachedReadTokens": 2100, "thoughtTokens": 10}},
            }
        )
        return

    # Parallel 2-tool suspended virtual MCP call
    if "CALL_TOOL_PARALLEL" in user_text and sess.mcp_url:
        tool_name = sess.tools[0]["name"] if sess.tools else "get_weather"
        results: Dict[str, Any] = {}

        def _invoke(key: str, city: str) -> None:
            results[key] = sess.call_mcp_tool(tool_name, {"city": city})

        t1 = threading.Thread(target=_invoke, args=("a", "Tokyo"))
        t2 = threading.Thread(target=_invoke, args=("b", "Paris"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        out_a = ((results.get("a", {}).get("result") or {}).get("content") or [{}])[0].get("text", "")
        err_b = bool((results.get("b", {}).get("result") or {}).get("isError", False))
        out_b = ((results.get("b", {}).get("result") or {}).get("content") or [{}])[0].get("text", "")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"Parallel done: A={out_a} B={out_b} B_ERR={err_b}"},
                    },
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2600, "outputTokens": 40, "cachedReadTokens": 2200, "thoughtTokens": 12}},
            }
        )
        return

    # Chained 2-step tool call within ONE ACP turn!
    if "CALL_TOOL_CHAINED" in user_text and sess.mcp_url:
        r1 = sess.call_mcp_tool(sess.tools[0]["name"], {"step": 1})
        o1 = ((r1.get("result") or {}).get("content") or [{}])[0].get("text", "")
        t2_name = sess.tools[1]["name"] if len(sess.tools) > 1 else sess.tools[0]["name"]
        r2 = sess.call_mcp_tool(t2_name, {"step": 2, "prev": o1})
        o2 = ((r2.get("result") or {}).get("content") or [{}])[0].get("text", "")
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sess.sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"Chained: {o1} -> {o2}"}},
                },
            }
        )
        emit(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2800, "outputTokens": 25, "cachedReadTokens": 2400, "thoughtTokens": 8}},
            }
        )
        return

    # Regular text / multimodal reply encoding sessionId, turn#, model, effort, image count, argv echo
    meta_sys = ((sess.meta.get("antigravity") or {}).get("systemPrompt") or {}).get("append", "")
    reply = (
        f"sid={sess.sid} turn={sess.turns} model={sess.model} effort={sess.thought_level} "
        f"imgs={len(images)} meta_sys={bool(meta_sys)} echo={user_text}"
    )
    mid = max(1, len(reply) // 2)
    for part in (reply[:mid], reply[mid:]):
        emit(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": sess.sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": part}}},
            }
        )
    cached = 2000 if sess.turns > 1 else 0
    emit(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 2180 + sess.turns * 20,
                    "outputTokens": 18,
                    "cachedReadTokens": cached,
                    "thoughtTokens": 6,
                },
            },
        }
    )


def run_mock_login() -> int:
    """Simulate official `agy acp --login` interactive OAuth (supports both stdin paste & loopback HTTP)."""
    mode = (os.environ.get("MOCK_LOGIN_MODE") or "stdin").strip().lower()
    oauth_state = f"mockstate_{uuid.uuid4().hex[:12]}"
    done_ev = threading.Event()
    result_box: Dict[str, Any] = {"ok": False, "code": "", "error": ""}

    def _complete_with_code(code: str, recv_state: str | None) -> bool:
        if recv_state is not None and recv_state != oauth_state:
            result_box["error"] = "Error: Invalid state parameter"
            done_ev.set()
            return False
        if not code or "BAD_CODE" in code:
            result_box["error"] = "authorization code exchange failed: invalid_grant"
            done_ev.set()
            return False
        result_box["ok"] = True
        result_box["code"] = code
        done_ev.set()
        return True

    class _CbHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            code = (qs.get("code") or [""])[0]
            st = (qs.get("state") or [None])[0]
            ok = _complete_with_code(code, st)
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"OK" if ok else b"ERR")

        def log_message(self, _fmt, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _CbHandler)
    cb_port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    redirect_uri = f"http://localhost:{cb_port}/auth/callback"
    auth_url = (
        "https://accounts.google.com/o/oauth2/v2/auth?"
        + urllib.parse.urlencode(
            {
                "client_id": "mock-client",
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "state": oauth_state,
            }
        )
    )
    sys.stdout.write(
        "Open this link in a browser to log in with Google:\n"
        f"  {auth_url}\n"
        "Then paste the authorization code, or the full URL of the page you land on, and press Enter: "
    )
    sys.stdout.flush()

    def _stdin_reader() -> None:
        if mode == "loopback_only":
            return
        line = sys.stdin.readline()
        if not line:
            return
        raw = line.strip()
        if raw.startswith(("http://", "https://")):
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(raw).query)
            _complete_with_code((qs.get("code") or [""])[0], (qs.get("state") or [None])[0])
        else:
            _complete_with_code(raw, None)

    threading.Thread(target=_stdin_reader, daemon=True).start()
    done_ev.wait(timeout=20.0)
    server.shutdown()
    server.server_close()

    if not result_box["ok"]:
        sys.stderr.write((result_box["error"] or "Login timed out") + "\n")
        sys.stderr.flush()
        return 1

    code_val = result_box["code"]
    slug = "".join(ch for ch in code_val.lower() if ch.isalnum())[:16] or "user"
    email = f"{slug}@example.test"
    home_dir = pathlib.Path(os.environ.get("HOME") or ".").resolve()
    tok_path = home_dir / ".config" / "mock_oauth_token.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path.write_text(
        json.dumps(
            {
                "email": email,
                "home": str(home_dir),
                "force_file": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE", ""),
                "api_key_leaked": "ACP_API_KEY" in os.environ,
                "panel_pwd_leaked": "ACP_PANEL_PASSWORD" in os.environ,
                "https_proxy": os.environ.get("HTTPS_PROXY", ""),
            }
        ),
        encoding="utf-8",
    )
    sys.stdout.write(f"\nLogged in as {email}.\n")
    sys.stdout.flush()
    return 0


def main() -> None:
    if "--login" in sys.argv[1:]:
        raise SystemExit(run_mock_login())
    sessions: Dict[str, MockSession] = {}
    archived_sessions: Dict[str, MockSession] = {}
    perm_waiters: Dict[int, threading.Event] = {}

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)

        # Response from gateway to server->client permission request
        if "id" in msg and ("result" in msg or "error" in msg):
            ev = perm_waiters.pop(msg["id"], None)
            if ev is not None:
                ev.set()
            continue

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            _init_gdir = None
            for _i, _arg in enumerate(sys.argv):
                if _arg in ("--gemini-dir", "--gemini_dir") and _i + 1 < len(sys.argv):
                    _init_gdir = pathlib.Path(sys.argv[_i + 1])
                    break
            agent_caps: Dict[str, Any] = {
                "loadSession": True,
                "promptCapabilities": {"image": True, "audio": False, "embeddedContext": True},
                "mcpCapabilities": {"http": True},
                "_meta": {"antigravity": {"tier": True, "systemPrompt": {"append": True}}},
            }
            if (
                (_init_gdir is not None and (_init_gdir / "mock_std_system_prompt.flag").is_file())
                or os.environ.get("MOCK_ADVERTISE_STD_SYSTEM_PROMPT") == "1"
            ):
                agent_caps["systemPrompt"] = {"append": True}
            emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentInfo": {"name": "Mock Antigravity ACP Server", "version": "1.5.21-mock"},
                        "agentCapabilities": agent_caps,
                        "_mock_argv": sys.argv[1:],
                    },
                }
            )
        elif method == "session/new":
            _new_gdir = None
            for _i, _arg in enumerate(sys.argv):
                if _arg in ("--gemini-dir", "--gemini_dir") and _i + 1 < len(sys.argv):
                    _new_gdir = pathlib.Path(sys.argv[_i + 1])
                    break
            if _new_gdir is not None and (_new_gdir / "mock_session_new_ban_in_data.flag").is_file():
                emit(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32603,
                            "message": "Internal error",
                            "data": {
                                "code": 403,
                                "status": "PERMISSION_DENIED",
                                "message": "This service has been disabled in this account for violation of Terms of Service.",
                            },
                        },
                    }
                )
                continue
            sid = f"mock-sess-{uuid.uuid4().hex[:10]}"
            mcp_servers = params.get("mcpServers") or []
            mcp_url = mcp_servers[0]["url"] if mcp_servers and isinstance(mcp_servers[0], dict) else None
            sess = MockSession(sid, mcp_url, params.get("_meta") or {}, std_system_prompt=params.get("systemPrompt"))
            try:
                sess.init_mcp()
            except Exception as exc:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": f"MCP init failed: {exc}"}})
                continue
            sessions[sid] = sess
            emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": sid,
                        "models": {"availableModels": _AVAILABLE_MODELS, "currentModelId": "gemini-4-neon-high"},
                        "configOptions": config_options_for(sess),
                        "_meta": {
                            "antigravity": {
                                "tier": {
                                    "name": "Google AI Ultra",
                                    "id": "g1-ultra-lite-tier",
                                }
                            }
                        },
                    },
                }
            )
        elif method == "session/set_config_option":
            sid = params.get("sessionId")
            sess = sessions.get(sid)
            if sess is None:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": "Unknown session"}})
                continue
            cid = params.get("configId")
            val = params.get("value")
            if cid == "model":
                if str(val) == "invalid-model":
                    emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Unknown model"}})
                    continue
                sess.model = str(val)
                if sess.model.startswith("claude-") and sess.thought_level == "xhigh":
                    sess.thought_level = "high"
            elif cid == "thought_level":
                sess.thought_level = str(val)
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": config_options_for(sess)}})
        elif method == "session/prompt":
            sid = params.get("sessionId")
            sess = sessions.get(sid)
            if sess is None:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": "Unknown session"}})
                continue
            t = threading.Thread(
                target=handle_prompt,
                args=(req_id, sess, params.get("prompt") or [], perm_waiters),
                daemon=True,
            )
            t.start()
        elif method == "session/cancel":
            sid = params.get("sessionId")
            sess = sessions.get(sid)
            if sess is not None:
                sess.cancel_event.set()
        elif method == "session/resume":
            sid = str(params.get("sessionId") or "")
            sess = sessions.get(sid) or archived_sessions.pop(sid, None)
            if sess is None:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": "Unknown session"}})
                continue
            mcp_servers = params.get("mcpServers") or []
            sess.mcp_url = mcp_servers[0]["url"] if mcp_servers and isinstance(mcp_servers[0], dict) else None
            try:
                sess.init_mcp()
            except Exception as exc:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": f"MCP init failed: {exc}"}})
                continue
            sessions[sid] = sess
            emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": sid,
                        "models": {"availableModels": _AVAILABLE_MODELS, "currentModelId": sess.model},
                        "configOptions": config_options_for(sess),
                    },
                }
            )
        elif method == "session/close":
            sid = params.get("sessionId")
            closed = sessions.pop(sid, None)
            if closed is not None and sid:
                archived_sessions[sid] = closed
            emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
        else:
            if req_id is not None:
                emit({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}})


if __name__ == "__main__":
    main()
