"""Run inside the qwen4 pod: render a chat prompt, then capture RAW model text.

`/v1/chat/completions` never returns raw text when a tool parser is configured
(it strips and reformats tool markup). `/v1/completions` takes a pre-rendered
prompt and applies no chat parsing, so the generated text is exactly what the
model emitted, markup included.

Usage (from the workstation):
    kubectl exec -i <pod> -- python3 - < cases.json > raw.json
"""

import json
import sys
import urllib.request

MODEL_DIR = "/mnt/models"
BASE = "http://127.0.0.1:8000"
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


def render(tokenizer, messages, tools, thinking):
    """Render exactly as `Qwen4Renderer` does: a token-id prompt.

    Handing `/v1/completions` a *string* re-tokenizes it with `add_special_tokens`
    and treats the control tokens as ordinary text, which changes what the model
    sees. The chat path always passes token ids, so pass ids here too.
    """
    return tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def complete(prompt, max_tokens, stop):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stop": stop,
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    cases = json.load(sys.stdin)
    out = []
    for case in cases:
        prompt = render(
            tok,
            case["messages"],
            TOOLS if case.get("tools", True) else None,
            case.get("thinking", True),
        )
        res = complete(prompt, case.get("max_tokens", 700), case.get("stop"))
        out.append(
            {
                "name": case["name"],
                "prompt_ids": prompt,
                "prompt_rendered": tok.decode(prompt, skip_special_tokens=False),
                "raw_text": res["choices"][0]["text"],
                "raw_ids": res["choices"][0].get("token_ids"),
                "finish_reason": res["choices"][0]["finish_reason"],
            }
        )
        print(f"captured {case['name']}", file=sys.stderr)
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)


main()
