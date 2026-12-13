#!/usr/bin/env python3
"""Probe the deployed qwen4 service for reasoning+tool-call parsing behaviour.

Raw captures (non-streaming JSON and raw SSE bytes) land in ./raw/ so the
parser's output can be read verbatim rather than through a client library.
"""

import json
import os
import sys
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:34625")
MODEL = os.environ.get("VLLM_MODEL", "qwen/qwen4-35b-a3b")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Current local time in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


def post(payload, stream):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return resp.read()


def run(name, messages, extra=None):
    os.makedirs(OUT, exist_ok=True)
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 1024,
        "temperature": 0.0,
        "seed": 42,
    }
    payload.update(extra or {})
    nonstream = post(dict(payload, stream=False), False)
    with open(os.path.join(OUT, name + ".json"), "wb") as f:
        f.write(nonstream)
    raw_sse = post(dict(payload, stream=True, stream_options={"include_usage": True}), True)
    with open(os.path.join(OUT, name + ".sse.txt"), "wb") as f:
        f.write(raw_sse)
    return nonstream, raw_sse


def summarise(name, nonstream):
    msg = json.loads(nonstream)["choices"][0]["message"]
    print(f"--- {name} ---")
    print("  content:", json.dumps(msg.get("content"))[:400])
    print("  reasoning_content:", json.dumps(msg.get("reasoning_content"))[:600])
    print("  tool_calls:", json.dumps(msg.get("tool_calls"))[:800])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    cases = {
        # (a) plain tool call, no reasoning: control
        "a_control": [
            {"role": "user", "content": "What is the weather in Paris? Use the tool."}
        ],
        # (b) multi-step reasoning then two tool calls
        "b_reason_then_tool": [
            {
                "role": "user",
                "content": (
                    "I need the weather in Paris and the time in Tokyo. "
                    "Think step by step about which tools you need, then call "
                    "them both."
                ),
            }
        ],
    }
    for name, messages in cases.items():
        if which != "all" and which != name:
            continue
        nonstream, _ = run(name, messages)
        summarise(name, nonstream)
