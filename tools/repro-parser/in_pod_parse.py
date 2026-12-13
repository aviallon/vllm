"""Run inside the deployed qwen4 pod: drive the REAL parsers over captured text.

The pod's site-packages `vllm` is byte-identical to the deployed image commit,
so this reproduces what the service does without a GPU.

Non-streaming: `Parser.parse()` exactly as
`vllm/entrypoints/openai/chat_completion/serving.py` calls it.
Streaming: `Parser.parse_delta()` fed one real token at a time, with the
rendered prompt as `prompt_token_ids`, as the serving loop does.
"""

import json
import sys

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager

MODEL_DIR = "/mnt/models"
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


def make_request(messages, thinking=True):
    return ChatCompletionRequest(
        model="qwen/qwen4-35b-a3b",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        include_reasoning=True,
        chat_template_kwargs={"thinking": thinking},
    )


def build(tokenizer, reasoning):
    cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4" if reasoning else None,
        enable_auto_tools=True,
        tokenizer=tokenizer,
        model_name="qwen/qwen4-35b-a3b",
    )
    return cls(
        tokenizer,
        tools=TOOLS,
        chat_template_kwargs={"thinking": True},
        model_config=None,
    )


def stream(tokenizer, parser, request, prompt_ids, raw_text):
    ids = tokenizer.encode(raw_text, add_special_tokens=False)
    reasoning, content, calls = [], [], []
    prev_text = ""
    for i, tid in enumerate(ids):
        cur_text = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        delta_text = cur_text[len(prev_text) :]
        prev_text = cur_text
        msg = parser.parse_delta(
            delta_text,
            [tid],
            request,
            prompt_token_ids=prompt_ids if i == 0 else None,
            finished=(i == len(ids) - 1),
        )
        if msg is None:
            continue
        if msg.reasoning:
            reasoning.append(msg.reasoning)
        if msg.content:
            content.append(msg.content)
        for tc in msg.tool_calls or []:
            calls.append(tc)
    return "".join(reasoning), "".join(content), calls


def describe(calls):
    out = []
    for tc in calls:
        fn = getattr(tc, "function", None)
        out.append(
            {
                "name": getattr(fn, "name", None) if fn else getattr(tc, "name", None),
                "arguments": (
                    getattr(fn, "arguments", None) if fn else getattr(tc, "arguments", None)
                ),
            }
        )
    return out


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    cases = json.load(open(sys.argv[1]))
    report = []
    for case in cases:
        raw = case["raw_text"]
        prompt_ids = tok.encode(case["prompt_rendered"], add_special_tokens=False)
        entry = {"name": case["name"], "raw_text": raw}
        for reasoning in (False, True):
            label = "reasoning+tool" if reasoning else "tool_only"
            request = make_request(case["messages"], case.get("thinking", True))
            parser = build(tok, reasoning)

            r, c, calls = parser.parse(raw, request, enable_auto_tools=True)
            entry[label + "_nonstream"] = {
                "reasoning": r,
                "content": c,
                "tool_calls": describe(calls or []),
            }

            parser = build(tok, reasoning)
            sr, sc, scalls = stream(tok, parser, request, prompt_ids, raw)
            entry[label + "_stream"] = {
                "reasoning": sr,
                "content": sc,
                "tool_calls": describe(scalls),
            }
        report.append(entry)
        print("done", case["name"], file=sys.stderr)
    json.dump(report, open(sys.argv[2], "w"), ensure_ascii=False, indent=2)


main()
