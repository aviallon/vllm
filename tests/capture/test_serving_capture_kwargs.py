# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncGenerator
from types import SimpleNamespace

import pytest
import torch

from tests.capture.helpers import (
    activate_runtime,
    make_batch,
    make_config,
    make_logits,
    make_runtime,
    make_sched_output,
)
from vllm.capture.runtime import capture_emit


def _import_serving(monkeypatch: pytest.MonkeyPatch):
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
    from vllm.v1.engine.async_llm import AsyncLLM

    return OpenAIServingChat, AsyncLLM


def test_reasoning_parser_kwargs_stays_none_without_reasoning_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    OpenAIServingChat, _ = _import_serving(monkeypatch)
    self_obj = SimpleNamespace(_engine_chat_template_kwargs=lambda d: dict(d))
    request = SimpleNamespace(resolve_reasoning_ended=lambda parser, ids: False)
    method = OpenAIServingChat._engine_reasoning_kwargs

    result = method(
        self_obj, request, None, {"enable_thinking": False}, [1, 2]
    )
    assert result["reasoning_parser_kwargs"] is None
    result_empty = method(self_obj, request, None, {}, [1, 2])
    assert result_empty["reasoning_parser_kwargs"] is None

    parser = SimpleNamespace(reasoning_parser=object())
    result_parser = method(self_obj, request, parser, {}, [1, 2])
    assert result_parser["reasoning_parser_kwargs"] == {
        "chat_template_kwargs": {}
    }


def test_engine_capture_kwargs_dedicated_and_capture_gated(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    OpenAIServingChat, _ = _import_serving(monkeypatch)
    self_obj = SimpleNamespace()
    method = OpenAIServingChat._engine_capture_kwargs

    monkeypatch.delenv("VLLM_CAPTURE_DIR", raising=False)
    assert method(self_obj, {"enable_thinking": False}) == {}

    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    assert method(self_obj, {"enable_thinking": False}) == {
        "capture_chat_template_kwargs": {"enable_thinking": False}
    }
    assert method(self_obj, None) == {}


def test_streaming_input_path_does_not_fail_without_reasoning_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, AsyncLLM = _import_serving(monkeypatch)

    async def _empty_gen() -> AsyncGenerator[dict, None]:
        if False:  # pragma: no cover
            yield {}

    calls: list[tuple] = []

    class FakeSelf:
        errored = False
        observability_config = SimpleNamespace(otlp_traces_endpoint=None)
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False)
        )

        async def _add_streaming_input_request(self, *args):
            calls.append(args)
            return "STREAM_SENTINEL"

    fake = FakeSelf()
    params = SimpleNamespace(prompt_logprobs=None, output_kind=None)
    result = asyncio.run(
        AsyncLLM.add_request(
            fake,
            "req-stream",
            _empty_gen(),
            params,
            reasoning_parser_kwargs=None,
            capture_chat_template_kwargs={"enable_thinking": False},
        )
    )
    assert result == "STREAM_SENTINEL"
    assert len(calls) == 1
    # Regression: a non-None reasoning_parser_kwargs still hits the intended
    # NotImplementedError guard for streaming inputs.
    with pytest.raises(NotImplementedError):
        asyncio.run(
            AsyncLLM.add_request(
                fake,
                "req-stream2",
                _empty_gen(),
                params,
                reasoning_parser_kwargs={"chat_template_kwargs": {"x": 1}},
            )
        )


def test_request_chat_template_kwargs_no_longer_derived_from_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    derived = Request(
        request_id="r1",
        prompt_token_ids=[1, 2],
        sampling_params=sp,
        pooling_params=None,
        reasoning_parser_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert derived.chat_template_kwargs is None
    dedicated = Request(
        request_id="r2",
        prompt_token_ids=[1, 2],
        sampling_params=sp,
        pooling_params=None,
        capture_chat_template_kwargs={"enable_thinking": False},
    )
    assert dedicated.chat_template_kwargs == {"enable_thinking": False}


def test_capture_manifest_receives_chat_template_kwargs_from_engine_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    core = EngineCoreRequest(
        request_id="req-ct",
        prompt_token_ids=[1, 2],
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        capture_chat_template_kwargs={"enable_thinking": False},
    )
    request = Request.from_engine_core_request(core, block_hasher=None)
    assert request.chat_template_kwargs == {"enable_thinking": False}
    new_req = NewRequestData.from_request(
        request, block_ids=(), prefill_token_ids=[1, 2]
    )
    assert new_req.chat_template_kwargs == {"enable_thinking": False}

    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        rt.begin_step(
            make_batch(["req-ct"], [0], [2]), make_sched_output([new_req])
        )
        capture_emit(
            "layers.0.mlp_in",
            torch.ones(2, 8, dtype=torch.bfloat16),
            layer=0,
        )
        rt.capture_logits(make_logits(1))
        rt.record_sampled(
            SimpleNamespace(sampled_token_ids=torch.tensor([[5]])),
            torch.tensor([1]),
        )
        rt.end_step()
        rt.finish_request("req-ct", "stop")
    writer.close()
    manifest_path = (
        tmp_path / "capture" / "prefill" / "req-ct" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["complete"] is True
