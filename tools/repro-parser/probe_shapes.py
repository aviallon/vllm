#!/usr/bin/env python3
"""Compare streaming vs non-streaming output of the deployed qwen4 service.

Prints, per case, exactly what each endpoint returns, and the *streamed*
concatenation, so a discrepancy between the two API shapes is visible without
re-reading the SSE. Raw SSE bytes and the non-streaming JSON are kept in ./raw/.
"""

import json
import os
import sys
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:34625")
MODEL = "qwen/qwen4-35b-a3b"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "raw")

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
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return resp.read()


def accumulate(sse_bytes):
    """Concatenate the streamed deltas into one message."""
    reasoning, content, calls = [], [], {}
    for line in sse_bytes.decode().splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data.strip() == "[DONE]":
            continue
        chunk = json.loads(data)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    return "".join(reasoning), "".join(content), [calls[i] for i in sorted(calls)]


def run(case):
    os.makedirs(OUT, exist_ok=True)
    name = case["name"]
    payload = {
        "model": MODEL,
        "messages": case["messages"],
        "tools": TOOLS,
        "max_tokens": case.get("max_tokens", 900),
        "temperature": 0.0,
        "seed": 42,
    }
    if "thinking" in case:
        payload["chat_template_kwargs"] = {"thinking": case["thinking"]}

    nonstream = post(dict(payload, stream=False), False)
    open(os.path.join(OUT, name + ".json"), "wb").write(nonstream)
    sse = post(dict(payload, stream=True, stream_options={"include_usage": True}), True)
    open(os.path.join(OUT, name + ".sse.txt"), "wb").write(sse)

    ns = json.loads(nonstream)["choices"][0]
    ns_msg = ns["message"]
    ns_calls = [
        {
            "name": (tc["function"]["name"] or ""),
            "arguments": tc["function"]["arguments"],
        }
        for tc in (ns_msg.get("tool_calls") or [])
    ]
    st_r, st_c, st_calls = accumulate(sse)

    print("=" * 78)
    print(name, "| finish:", ns.get("finish_reason"))
    print("-- NON-STREAMING")
    print("   reasoning_content:", json.dumps(ns_msg.get("reasoning_content")))
    print("   content          :", json.dumps(ns_msg.get("content")))
    print("   tool_calls       :", json.dumps(ns_calls))
    print("-- STREAMING (deltas concatenated)")
    print("   reasoning_content:", json.dumps(st_r))
    print("   content          :", json.dumps(st_c))
    print("   tool_calls       :", json.dumps(st_calls))
    same_content = (ns_msg.get("content") or "") == st_c
    same_calls = ns_calls == st_calls
    print("-- AGREE? content:", same_content, "| tool_calls:", same_calls)


CASES = {
    "a_reason_then_tool": [
        {
            "role": "user",
            "content": (
                "Think carefully about which tools you need, then get the weather "
                "in Paris and the local time in Tokyo. Use the tools."
            ),
        }
    ],
    "b_text_after_call": [
        {
            "role": "user",
            "content": (
                "First call get_weather for Paris. Then, in the same reply, write "
                "the sentence 'Now checking Tokyo.' and only after that sentence "
                "call get_time for Tokyo."
            ),
        }
    ],
    "c_text_between_calls": [
        {
            "role": "user",
            "content": (
                "Call get_weather for Paris, then write a one-sentence remark about "
                "the weather, then call get_time for Tokyo. Put the sentence "
                "between the two calls."
            ),
        }
    ],
    "d_text_after_last_call": [
        {
            "role": "user",
            "content": (
                "Call get_weather for Paris and get_time for Tokyo, and put the "
                "sentence 'Both calls are on their way.' after the last call."
            ),
        }
    ],
    "e_control_no_reasoning": [
        {
            "role": "user",
            "content": "Get the weather in Paris and the local time in Tokyo. Use the tools.",
        }
    ],
}


def main():
    wanted = sys.argv[1:] or list(CASES)
    for name in wanted:
        case = dict(name=name, messages=CASES[name])
        if name == "e_control_no_reasoning":
            case["thinking"] = False
        run(case)


main()
