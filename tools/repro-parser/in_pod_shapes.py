"""Feed hand-built interleaving shapes through the deployed parsers (pod-side).

These texts are SYNTHETIC: they show what the grammar allows and how the
parsers treat it. They are not model output. Real output comes from the
service captures (raw*.json).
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
                "properties": {"city": {"type": "string"}},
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

WEATHER = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
    "</parameter>\n</function>\n</tool_call>"
)
TIME = (
    "<tool_call>\n<function=get_time>\n<parameter=city>\nTokyo\n"
    "</parameter>\n</function>\n</tool_call>"
)

SHAPES = {
    # (a) reasoning, close, call, reasoning text, call
    "a_tool_then_more_text": (
        "Paris needs get_weather. Tokyo needs get_time.\n</think>\n"
        "I'll check Paris first.\n" + WEATHER + "\nNow, do I need Tokyo? Yes.\n" + TIME
    ),
    # (b) tool call emitted INSIDE the reasoning block, then close, then content
    "b_tool_inside_reasoning": (
        "Let me think about Paris.\n" + WEATHER + "Then Tokyo too.\n</think>\n"
        "Here you go:"
    ),
    # (c) two calls with reasoning between them and no closing text
    "c_calls_split_by_text": (
        "Think first.\n</think>\nChecking Paris.\n" + WEATHER + "\nAlso Tokyo.\n" + TIME
    ),
    # (d) content, then a call, then content again
    "d_text_call_text": (
        "Thought.\n</think>\nBefore:\n" + WEATHER + "After the call."
    ),
    # (e) control: reasoning, close, calls only
    "e_control": "Thought.\n</think>\n" + WEATHER + "\n" + TIME,
    # (f) truncated by max_tokens inside the arguments
    "f_truncated_args": (
        "Thought.\n</think>\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis"
    ),
    # (g) two calls, one <tool_call> wrapper
    "g_shared_wrapper": (
        "Thought.\n</think>\n<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n</function>\n\n"
        "<function=get_time>\n<parameter=city>\nTokyo\n</parameter>\n"
        "</function>\n</tool_call>"
    ),
    # (h) a second reasoning block after a tool call
    "h_reopened_reasoning": (
        "First thought.\n</think>\nChecking Paris.\n" + WEATHER
        + "\n<thi.. >Let me reconsider Tokyo.\n</think>\nNow calling time.\n" + TIME
    ),
    # (i) call directly inside reasoning, then another call, no closing marker
    "i_calls_only_in_reasoning": (
        "Thinking.\n" + WEATHER + "\n" + TIME
    ),
}


def make_request():
    return ChatCompletionRequest(
        model="qwen/qwen4-35b-a3b",
        messages=[{"role": "user", "content": "x"}],
        tools=TOOLS,
        tool_choice="auto",
        include_reasoning=True,
        chat_template_kwargs={"thinking": True},
    )


def build(tokenizer, reasoning):
    cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4" if reasoning else None,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    return cls(
        tokenizer, tools=TOOLS, chat_template_kwargs={"thinking": True}, model_config=None
    )


def calls_of(calls):
    """Normalise both shapes: FunctionCall(name=..,arguments=..) for the
    non-streaming path and ToolCall(function=FunctionCall(...)) deltas for the
    streaming one, merging argument fragments by tool index."""
    merged = {}
    for pos, tc in enumerate(calls or []):
        # Non-streaming FunctionCall objects carry no index: each one is whole,
        # so give each its own slot instead of folding them together.
        idx = getattr(tc, "index", None)
        idx = pos if idx is None else idx
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", None) if fn else getattr(tc, "name", None)
        args = getattr(fn, "arguments", None) if fn else getattr(tc, "arguments", None)
        slot = merged.setdefault(idx, {"name": None, "arguments": ""})
        if name:
            slot["name"] = name
        if args:
            slot["arguments"] += args
    return [merged[i] for i in sorted(merged)]


def stream(tokenizer, parser, request, prompt_ids, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    reasoning, content, calls = [], [], []
    prev = ""
    for i, tid in enumerate(ids):
        cur = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        msg = parser.parse_delta(
            cur[len(prev) :],
            [tid],
            request,
            prompt_token_ids=prompt_ids if i == 0 else None,
            finished=(i == len(ids) - 1),
        )
        prev = cur
        if msg is None:
            continue
        if msg.reasoning:
            reasoning.append(msg.reasoning)
        if msg.content:
            content.append(msg.content)
        for tc in msg.tool_calls or []:
            calls.append(tc)
    return "".join(reasoning), "".join(content), calls


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    prompt_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    out = {}
    for name, text in SHAPES.items():
        entry = {"synthetic_text": text}
        for reasoning in (False, True):
            label = "reasoning+tool" if reasoning else "tool_only"
            parser = build(tok, reasoning)
            r, c, calls = parser.parse(text, make_request(), enable_auto_tools=True)
            entry[label + "_nonstream"] = {
                "reasoning": r,
                "content": c,
                "tool_calls": calls_of(calls),
            }
            parser = build(tok, reasoning)
            sr, sc, scalls = stream(tok, parser, make_request(), prompt_ids, text)
            entry[label + "_stream"] = {
                "reasoning": sr,
                "content": sc,
                "tool_calls": calls_of(scalls),
            }
        out[name] = entry
    json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=2)


main()
