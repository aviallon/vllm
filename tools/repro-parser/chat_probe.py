#!/usr/bin/env python3
"""Same prompt through /v1/chat/completions and through a decoded /v1/completions prompt."""

import json
import os
import sys
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:34625")
MODEL = "qwen/qwen4-35b-a3b"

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


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read())


def chat(messages, thinking=True):
    return post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": 700,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"thinking": thinking},
        },
    )


def main():
    cases = json.load(open(os.path.join(os.path.dirname(__file__), "cases_a.json")))
    name = sys.argv[1] if len(sys.argv) > 1 else "a_reason_then_tool"
    case = next(c for c in cases if c["name"] == name)
    res = chat(case["messages"], case.get("thinking", True))
    msg = res["choices"][0]["message"]
    print(f"=== /v1/chat/completions {name} ===")
    print("finish_reason:", res["choices"][0]["finish_reason"])
    print("content       :", json.dumps(msg.get("content")))
    print("reasoning     :", json.dumps(msg.get("reasoning_content")))
    print("tool_calls    :", json.dumps(msg.get("tool_calls")))


main()
