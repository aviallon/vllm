#!/usr/bin/env python3
"""Compare a chat request's output with /v1/completions on the same rendered prompt."""

import json
import os
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:34625")
MODEL = "qwen/qwen4-35b-a3b"


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def main():
    raw = json.load(open(os.path.join(os.path.dirname(__file__), "raw_out.json")))
    case = next(c for c in raw if c["name"] == "a_reason_then_tool")
    prompt = case["prompt_rendered"]
    res = post(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 700,
            "temperature": 0.0,
            "seed": 42,
        },
    )
    print("=== /v1/completions with the pod-rendered prompt ===")
    print(repr(res["choices"][0]["text"]))
    print("finish:", res["choices"][0]["finish_reason"])


main()
