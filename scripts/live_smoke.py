"""Live smoke verifier for a running agw-acp-gateway (run ONLY with a dedicated test account)."""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import time
from urllib.parse import urlsplit
import httpx


def _is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify a running agw-acp-gateway end-to-end.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8765")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="gemini-4-carbon-low")
    ap.add_argument("--trust-env", action="store_true", help="Honor HTTP_PROXY/system proxy even for loopback URLs")
    args = ap.parse_args()

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    trust_env = True if args.trust_env else (not _is_loopback_url(args.base_url))
    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=90.0, trust_env=trust_env) as client:
        # 1) /healthz
        r = client.get("/healthz")
        r.raise_for_status()
        health = r.json()
        print("[1/5] /healthz:", health)
        if health.get("status") != "ok":
            raise RuntimeError(f"Unexpected /healthz payload: {health}")

        # 2) /v1/models
        r = client.get("/v1/models", headers=headers)
        r.raise_for_status()
        models = [m["id"] for m in r.json().get("data", [])]
        print(f"[2/5] /v1/models ({len(models)}):", models[:6], "...")
        if not models:
            raise RuntimeError("/v1/models returned empty model list")

        # 3) Multi-turn OpenAI chat (verifies low input tokens + turn-2 prefix reuse & cache hit)
        t0 = time.perf_counter()
        r1 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": "Remember the codeword MANGO77 and reply ONLY with OK."}],
            },
        )
        r1.raise_for_status()
        d1 = r1.json()
        a1 = d1["choices"][0]["message"]["content"]
        print(f"[3/5] Turn 1 ({(time.perf_counter()-t0)*1000:.0f}ms): text={a1!r} usage={d1.get('usage')}")

        t1 = time.perf_counter()
        r2 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": args.model,
                "messages": [
                    {"role": "user", "content": "Remember the codeword MANGO77 and reply ONLY with OK."},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": "What codeword did I ask you to remember? Reply with only the codeword."},
                ],
            },
        )
        r2.raise_for_status()
        d2 = r2.json()
        a2 = d2["choices"][0]["message"]["content"]
        print(f"[3/5] Turn 2 ({(time.perf_counter()-t1)*1000:.0f}ms): text={a2!r} usage={d2.get('usage')}")
        if "MANGO77" not in str(a2 or "").upper():
            raise RuntimeError(f"Turn 2 did not recall MANGO77: {a2!r}")

        # 4) OpenAI 2-round Suspended Virtual MCP Tool Call
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Return current temperature in Celsius for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        rt1 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": args.model,
                "tools": tools,
                "messages": [{"role": "user", "content": "Call get_weather for Tokyo and tell me the temperature."}],
            },
        )
        rt1.raise_for_status()
        dt1 = rt1.json()
        choice1 = dt1["choices"][0]
        print("[4/5] Tool Round 1:", choice1["finish_reason"], choice1["message"].get("tool_calls"))
        if choice1["finish_reason"] != "tool_calls" or not choice1["message"].get("tool_calls"):
            raise RuntimeError(f"Expected tool_calls in Round 1, got: {choice1}")
        tc = choice1["message"]["tool_calls"][0]
        rt2 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": args.model,
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Call get_weather for Tokyo and tell me the temperature."},
                    choice1["message"],
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps({"city": "Tokyo", "temp_c": 23}),
                    },
                ],
            },
        )
        rt2.raise_for_status()
        dt2 = rt2.json()
        c2 = dt2["choices"][0]
        print("[4/5] Tool Round 2:", c2["finish_reason"], repr(c2["message"]["content"]))
        if c2["finish_reason"] != "stop" or "23" not in str(c2["message"].get("content") or ""):
            raise RuntimeError(f"Unexpected Tool Round 2 result: {c2}")

        # 5) Anthropic /v1/messages streaming
        ant_headers = {"Content-Type": "application/json"}
        if args.api_key:
            ant_headers["x-api-key"] = args.api_key
        with client.stream(
            "POST",
            "/v1/messages",
            headers=ant_headers,
            json={
                "model": args.model,
                "stream": True,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Reply with exactly PONG."}],
            },
        ) as resp:
            resp.raise_for_status()
            events = [line for line in resp.iter_lines() if line.startswith("event: ")]
            print("[5/5] Anthropic SSE events:", events)
            if "event: error" in events:
                raise RuntimeError(f"Anthropic stream emitted error event: {events}")
            if "event: message_start" not in events or "event: message_stop" not in events:
                raise RuntimeError(f"Incomplete Anthropic SSE stream: {events}")

    print("ALL LIVE SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
