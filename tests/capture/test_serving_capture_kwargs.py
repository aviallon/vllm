# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest


def test_engine_reasoning_kwargs_forwards_chat_template_kwargs_without_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The test venv may lack orjson (production image ships it); stub only the
    # symbols imported by serving.py so the method itself is exercised.
    try:
        import orjson  # noqa: F401
    except ImportError:
        fake = SimpleNamespace(
            loads=json.loads,
            dumps=lambda value: json.dumps(value).encode(),
            OPT_NON_STR_KEYS=0,
        )
        monkeypatch.setitem(sys.modules, "orjson", fake)
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    self_obj = SimpleNamespace(_engine_chat_template_kwargs=lambda d: dict(d))
    request = SimpleNamespace(resolve_reasoning_ended=lambda parser, ids: False)
    method = OpenAIServingChat._engine_reasoning_kwargs

    # New path: no reasoning parser but chat_template_kwargs present -> shipped.
    result = method(
        self_obj, request, None, {"enable_thinking": False}, [1, 2]
    )
    assert result["reasoning_parser_kwargs"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    # Delta: empty kwargs and no reasoning parser stay None (old behaviour).
    result_empty = method(self_obj, request, None, {}, [1, 2])
    assert result_empty["reasoning_parser_kwargs"] is None
    # Existing parser path still forwards the (possibly empty) kwargs dict.
    parser = SimpleNamespace(reasoning_parser=object())
    result_parser = method(self_obj, request, parser, {}, [1, 2])
    assert result_parser["reasoning_parser_kwargs"] == {
        "chat_template_kwargs": {}
    }
