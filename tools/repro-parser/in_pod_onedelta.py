"""Localise the one-delta streaming loss of a call written inside reasoning."""

import json

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager

MODEL_DIR = "/mnt/models"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
TEXT = (
    "Let me start with Paris.\n"
    "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n"
    "</function>\n</tool_call>"
    "Then I need Tokyo too.\n</think>\nHere is what I found."
)


def request():
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        tools=TOOLS,
        tool_choice="auto",
        include_reasoning=True,
        chat_template_kwargs={"thinking": True},
    )


def build(tok, reasoning):
    cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4" if reasoning else None,
        enable_auto_tools=True,
        tokenizer=tok,
    )
    return cls(tok, tools=TOOLS, chat_template_kwargs={"thinking": True}, model_config=None)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    prompt = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    ids = tok.encode(TEXT, add_special_tokens=False)
    print("text len", len(TEXT), "ids", len(ids))

    for reasoning, use_ids in ((True, True), (True, False), (False, True)):
        p = build(tok, reasoning)
        msg = p.parse_delta(
            TEXT, ids if use_ids else [], request(), prompt_token_ids=prompt, finished=True
        )
        label = ("composed" if reasoning else "tool-only") + ("/ids" if use_ids else "/no-ids")
        print(f"\n=== {label}: single delta ===")
        print("  reasoning:", json.dumps(getattr(msg, "reasoning", None)))
        print("  content  :", json.dumps(getattr(msg, "content", None)))
        calls = getattr(msg, "tool_calls", None) or []
        for tc in calls:
            fn = getattr(tc, "function", None)
            print("  call idx", getattr(tc, "index", None), getattr(fn, "name", None), json.dumps(getattr(fn, "arguments", None)))

    # the tool parser alone, one delta, starting in CONTENT
    tool_only = build(tok, False)
    msg = tool_only.parse_delta(TEXT, ids, request(), prompt_token_ids=[], finished=True)
    print("\n=== tool parser alone, single delta ===")
    print("  content:", json.dumps(getattr(msg, "content", None)))
    for tc in getattr(msg, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        print("  call", getattr(tc, "index", None), getattr(fn, "name", None), json.dumps(getattr(fn, "arguments", None)))


main()
