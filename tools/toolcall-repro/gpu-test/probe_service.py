"""Probe a serving vLLM with --tool-call-parser qwen4 --reasoning-parser qwen4.

Run inside the session pod. Every case is sent twice (non-streaming, streaming)
and the reply is checked against what a client of this API must be able to rely
on: nothing from the reasoning reaches `content`, no control token reaches either
field, and every tool call carries valid JSON arguments.
"""

import json
import os
import re
import sys
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")
MODEL = os.environ.get("VLLM_MODEL", "qwen/qwen4-35b-a3b")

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

CASES = [
    (
        "a_reason_then_tool",
        "Think carefully about which tools you need, then get the weather in "
        "Paris and the local time in Tokyo. Use the tools.",
        True,
    ),
    (
        "b_tool_then_text",
        "Call get_weather for Paris and then write one sentence about the "
        "result before you stop.",
        True,
    ),
    (
        "c_call_inside_reasoning",
        "While you are still thinking out loud, emit the get_weather call for "
        "Paris in the middle of your reasoning, then close your thinking block "
        "and answer.",
        True,
    ),
    (
        "d_interleaved_multi",
        "Interleave reasoning and tool calls: think, emit get_weather(Paris), "
        "think again, emit get_time(Tokyo), then answer.",
        True,
    ),
    (
        "e_control_no_reasoning",
        "Get the weather in Paris and the local time in Tokyo. Use the tools.",
        False,
    ),
]

CONTROL = ["<tool_call>", "</tool_call>", "<function=", "<parameter=", "</think>"]
TOOL_START = "<tool_call>"


def post(path, payload, stream=False):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return resp.read()


def accumulate(sse_bytes):
    reasoning, content, calls = [], [], {}
    for line in sse_bytes.decode().splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            continue
        chunk = json.loads(data)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(
                    tc.get("index", 0), {"name": "", "arguments": ""}
                )
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    return "".join(reasoning), "".join(content), [calls[i] for i in sorted(calls)]


def run_case(name, prompt, thinking):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "tools": TOOLS,
        "max_tokens": 900,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"thinking": thinking},
    }
    raw_ns = post("/v1/chat/completions", dict(payload, stream=False))
    msg = json.loads(raw_ns)["choices"][0]["message"]
    ns = {
        "reasoning": msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "tool_calls": [
            {
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            }
            for tc in (msg.get("tool_calls") or [])
        ],
    }
    sse = post(
        "/v1/chat/completions",
        dict(payload, stream=True, stream_options={"include_usage": True}),
        True,
    )
    st_r, st_c, st_calls = accumulate(sse)
    st = {"reasoning": st_r, "content": st_c, "tool_calls": st_calls}
    return {"name": name, "nonstream": ns, "stream": st, "raw": raw_ns.decode()}


def violations(case):
    """What a client must never see, whatever the model chose to emit."""
    found = []
    for path in ("nonstream", "stream"):
        reply = case[path]
        for token in CONTROL + [TOOL_START]:
            if token in reply["reasoning"]:
                found.append(f"{path}: {token!r} in reasoning_content")
            if token in reply["content"]:
                found.append(f"{path}: {token!r} in content")
        for i, call in enumerate(reply["tool_calls"]):
            try:
                json.loads(call["arguments"])
            except json.JSONDecodeError:
                found.append(f"{path}: call {i} arguments not JSON: {call['arguments']!r}")
            if not call["name"]:
                found.append(f"{path}: call {i} has no function name")
    return found


def main():
    report = []
    failures = 0
    for name, prompt, thinking in CASES:
        case = run_case(name, prompt, thinking)
        case["violations"] = violations(case)
        if case["violations"]:
            failures += 1
        report.append(case)
        print("=" * 78)
        print(name, "| thinking:", thinking)
        for path in ("nonstream", "stream"):
            reply = case[path]
            print(f"-- {path}")
            print("   reasoning:", json.dumps(reply["reasoning"])[:400])
            print("   content  :", json.dumps(reply["content"])[:400])
            print("   tool_calls:", json.dumps(reply["tool_calls"])[:400])
        print("   VIOLATIONS:", case["violations"] or "none")

    out = os.environ.get("REPORT_PATH", "/results/report.json")
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {out}; cases with violations: {failures}/{len(report)}")
    return 1 if failures else 0


sys.exit(main())
