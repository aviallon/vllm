# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4: reasoning and tool calls in the same message.

Qwen4 closes its reasoning with `</think>` and then writes text and tool calls in
whatever order it needs. Every shape below is run through both serving paths --
`Parser.parse()` for a non-streaming request and `Parser.parse_delta()` for a
streamed one -- because they must agree: the caller's `stream` flag may not
decide whether the model's text survives, nor how many tool calls it asked for.

Only the first reasoning block belongs to `reasoning`. Qwen4's template emits a
single reasoning slot per assistant message, so text written after a tool call is
content, not more reasoning.
"""

import json
import re

import pytest
from pydantic import TypeAdapter

from tests.parser.engine.replay_harness import (
    MockTokenizer,
    ParseOutput,
    Sample,
    _test_request,
    assert_no_terminal_leakage,
    collect_output,
    parse_non_streaming,
    replay_streaming,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionToolsParam,
)
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.registered_adapters import (
    Qwen4ParserReasoningAdapter,
    Qwen4ParserToolAdapter,
)

_VOCAB = {" thinking": 50, "</think>": 51, "<tool_call>": 60, "</tool_call>": 61}
# The Qwen4 template opens reasoning for the model, so generation starts inside it.
_PROMPT_IDS = [_VOCAB[" thinking"]]
_TERMINALS = list(_VOCAB)

_TOOLS = [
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
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]


def _call(name: str, city: str) -> str:
    return (
        f"<tool_call>\n<function={name}>\n<parameter=city>{city}</parameter>\n"
        "</function>\n</tool_call>"
    )


_WEATHER = _call("get_weather", "Paris")
_TIME = _call("get_time", "Tokyo")
_WEATHER_ARGS = {"city": "Paris"}
_TIME_ARGS = {"city": "Tokyo"}


class _Qwen4Parser(DelegatingParser):
    reasoning_parser_cls = Qwen4ParserReasoningAdapter
    tool_parser_cls = Qwen4ParserToolAdapter


_TOOL_MODELS = TypeAdapter(list[ChatCompletionToolsParam]).validate_python(_TOOLS)


def _tokenize(text: str) -> list[tuple[int, str]]:
    """One token per control marker, one token per plain run between them."""
    tokens: list[tuple[int, str]] = []
    next_id = 100
    control = re.compile("|".join(re.escape(t) for t in _VOCAB))
    pos = 0

    def emit(chunk: str) -> None:
        nonlocal next_id
        if not chunk:
            return
        for piece in re.findall(r"\S+\s*|\s+", chunk):
            tokens.append((next_id, piece))
            next_id += 1

    for match in control.finditer(text):
        emit(text[pos : match.start()])
        tokens.append((_VOCAB[match.group(0)], match.group(0)))
        pos = match.end()
    emit(text[pos:])
    return tokens


def _make_parser(tokens: list[tuple[int, str]], thinking: bool) -> _Qwen4Parser:
    tokenizer = MockTokenizer(vocab=dict(_VOCAB), tokens=tokens)
    return _Qwen4Parser(
        tokenizer, tools=_TOOL_MODELS, chat_template_kwargs={"thinking": thinking}
    )


def _parse_both_ways(text: str, thinking: bool, chunk_size: int | None):
    tokens = _tokenize(text)
    request = _test_request(tools=_TOOLS)
    streamed = collect_output(
        replay_streaming(
            _make_parser(tokens, thinking),
            tokens,
            chunk_size=chunk_size,
            tools=_TOOLS,
            prompt_token_ids=_PROMPT_IDS if thinking else [],
            finished_on_last=True,
        )
    )
    sample = Sample(
        id="qwen4-shapes",
        description=text,
        source="test",
        vocab=dict(_VOCAB),
        tokens=tokens,
        expected_reasoning=None,
        expected_content=None,
        expected_tool_calls=None,
        tools=_TOOL_MODELS,
    )
    non_streamed = parse_non_streaming(_make_parser(tokens, thinking), sample, request)
    return non_streamed, streamed


def _calls(output: ParseOutput) -> list[dict]:
    return [
        {"name": call["name"], "arguments": json.loads(call["arguments"])}
        for call in output.tool_calls
    ]


# shape -> (generated text, reasoning, content, tool calls)
_SHAPES = {
    # Reasoning, then the calls it decided on.
    "reason-then-tools": (
        "I need the weather and the time.\n</think>\n" + _WEATHER + "\n" + _TIME,
        "I need the weather and the time.\n",
        "",
        [("get_weather", _WEATHER_ARGS), ("get_time", _TIME_ARGS)],
    ),
    # A call, then the model keeps writing: `stream` must not decide whether
    # that closing sentence survives.
    "text-after-call": (
        "The weather first.\n</think>\n"
        + _WEATHER
        + "\nThe weather call is out; I still need the time.",
        "The weather first.\n",
        "The weather call is out; I still need the time.",
        [("get_weather", _WEATHER_ARGS)],
    ),
    # A call emitted in the middle of the reasoning block. It ends reasoning
    # implicitly, and what follows the call is content.
    "call-inside-reasoning": (
        "Let me start with Paris.\n"
        + _WEATHER
        + "Then I need Tokyo too.\n</think>\nHere is what I found.",
        "Let me start with Paris.\n",
        "Then I need Tokyo too.\n\nHere is what I found.",
        [("get_weather", _WEATHER_ARGS)],
    ),
    # Several calls with the model's own text between them.
    "interleaved-many": (
        "Two calls, one after the other.\n</think>\nChecking Paris.\n"
        + _WEATHER
        + "\nNow Tokyo.\n"
        + _TIME
        + "\nBoth are on their way.",
        "Two calls, one after the other.\n",
        "Checking Paris.\n\nNow Tokyo.\n\nBoth are on their way.",
        [("get_weather", _WEATHER_ARGS), ("get_time", _TIME_ARGS)],
    ),
    # Control: no reasoning at all.
    "tools-only": (
        "\n" + _WEATHER + "\n" + _TIME,
        "",
        "",
        [("get_weather", _WEATHER_ARGS), ("get_time", _TIME_ARGS)],
    ),
}

# `tools-only` is the no-thinking control: with thinking on, the newline the
# model writes before its call is reasoning, which the implicit-end test covers.
_CASES = [(shape, True) for shape in _SHAPES if shape != "tools-only"] + [
    ("tools-only", False)
]


@pytest.mark.parametrize("chunk_size", [1, 3, None])
@pytest.mark.parametrize("shape,thinking", _CASES)
def test_streaming_and_non_streaming_agree(shape, thinking, chunk_size):
    text, reasoning, content, calls = _SHAPES[shape]
    non_streamed, streamed = _parse_both_ways(text, thinking, chunk_size)
    expected_calls = [{"name": name, "arguments": args} for name, args in calls]

    for output, path in ((non_streamed, "non-streaming"), (streamed, "streaming")):
        assert _calls(output) == expected_calls, (
            f"{shape}/{path} lost or mangled a tool call: {output.tool_calls}"
        )
        assert output.content.strip() == content.strip(), (
            f"{shape}/{path} content: expected {content!r}, got {output.content!r}"
        )
        expected_reasoning = reasoning if thinking else ""
        assert output.reasoning == expected_reasoning, (
            f"{shape}/{path} reasoning: expected {expected_reasoning!r}, "
            f"got {output.reasoning!r}"
        )
        assert_no_terminal_leakage(output, _TERMINALS, context=f"{shape}/{path}")


def test_reasoning_after_a_call_stays_content():
    """Qwen4 has one reasoning slot: text after a call is not more reasoning."""
    text, _, content, _ = _SHAPES["text-after-call"]
    non_streamed, streamed = _parse_both_ways(text, True, 1)
    for output in (non_streamed, streamed):
        assert "I still need the time" not in output.reasoning
        assert "I still need the time" in output.content


def test_tool_call_ends_reasoning_implicitly():
    """A call closes reasoning even when the model never emits `</think>`."""
    text = "Thinking about Paris.\n" + _WEATHER
    non_streamed, streamed = _parse_both_ways(text, True, 1)
    for output in (non_streamed, streamed):
        assert output.reasoning == "Thinking about Paris.\n"
        assert _calls(output) == [{"name": "get_weather", "arguments": _WEATHER_ARGS}]
