# SPDX-License-Identifier: Apache-2.0
"""CPU/mock helpers for capture subsystem tests (no GPU required)."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import vllm.capture.runtime as cap_rt
from vllm.capture.config import CaptureConfig, parse_capture_spec
from vllm.capture.runtime import CaptureRuntime
from vllm.capture.writer import AsyncCaptureWriter

HIDDEN = 8
HC_COUNT = 4
LOWRANK = 4
INJECTION = 4
VOCAB = 16


def make_config(tmp_path: Any, *, policy: str = "T2", **overrides: Any) -> CaptureConfig:
    spec: dict[str, Any] = {
        "policy": policy,
        "layers": [0, 1],
        "tags": "all" if policy == "T2" else ["multi_hidden", "sample_hidden_states", "mlp_in"],
        "top_k": 4,
        "disk_budget_bytes": 10 * (1 << 20),
        "max_tokens_per_request": 64,
    }
    spec.update(overrides)
    return parse_capture_spec(spec, str(tmp_path / "capture"))


def make_batch(
    req_ids: list[str],
    start_positions: list[int],
    query_lens: list[int],
    *,
    logits_per_req: list[int] | None = None,
) -> SimpleNamespace:
    qsl = np.zeros(len(req_ids) + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(query_lens)
    if logits_per_req is None:
        logits_per_req = [1] * len(req_ids)
    cul = np.zeros(len(req_ids) + 1, dtype=np.int32)
    cul[1:] = np.cumsum(logits_per_req)
    return SimpleNamespace(
        req_ids=list(req_ids),
        num_reqs=len(req_ids),
        num_tokens=int(sum(query_lens)),
        query_start_loc_np=qsl,
        num_computed_tokens_np=np.asarray(start_positions, dtype=np.int32),
        cu_num_logits_np=cul,
    )


def make_new_request(
    req_id: str,
    prompt_ids: list[int],
    *,
    max_tokens: int = 8,
    adapter: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> SimpleNamespace:
    lora = None
    if adapter is not None:
        lora = SimpleNamespace(
            lora_name=adapter, lora_int_id=1, lora_path="/tmp/lora"
        )
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=list(prompt_ids),
        sampling_params=SimpleNamespace(temperature=0.0, max_tokens=max_tokens),
        lora_request=lora,
        chat_template_kwargs=(
            chat_template_kwargs
            if chat_template_kwargs is not None
            else {"enable_thinking": False}
        ),
        arrival_time=1234.5,
        prompt_len=len(prompt_ids),
    )


def make_sched_output(
    new_reqs: list[Any] | None = None,
    *,
    finished: set[str] | None = None,
    reasons: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduled_new_reqs=list(new_reqs or []),
        finished_req_ids=set(finished or set()),
        finished_req_reasons=dict(reasons or {}),
    )


def deterministic_tensor(rows: int, cols: int, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    base = torch.arange(rows, dtype=torch.float32).unsqueeze(1) * 0.125
    cols_v = torch.arange(cols, dtype=torch.float32).unsqueeze(0) * 0.01
    return (base + cols_v + 1.0).to(dtype)


def make_logits(rows: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, VOCAB, generator=gen, dtype=torch.float32)


def emit_model_tags(rt: CaptureRuntime, num_tokens: int) -> None:
    from vllm.capture.runtime import capture_emit

    capture_emit("embed_out", deterministic_tensor(num_tokens, HIDDEN))
    capture_emit("multi_hidden", deterministic_tensor(num_tokens, HIDDEN * HC_COUNT))
    capture_emit("sample_hidden_states", deterministic_tensor(num_tokens, HIDDEN))


def emit_layer_tags(
    rt: CaptureRuntime,
    layer: int,
    num_tokens: int,
    *,
    partial_attn: bool = False,
    partial_mlp: bool = False,
) -> None:
    from vllm.capture.runtime import capture_emit

    def t(cols: int) -> torch.Tensor:
        return deterministic_tensor(num_tokens, cols, dtype=torch.float16).to(
            torch.bfloat16
        )

    capture_emit(f"layers.{layer}.multi_hidden", t(HIDDEN * HC_COUNT), layer=layer)
    capture_emit(f"layers.{layer}.attn_in", t(HIDDEN), layer=layer)
    capture_emit(
        f"layers.{layer}.attn_out", t(HIDDEN), layer=layer, partial=partial_attn
    )
    capture_emit(f"layers.{layer}.mlp_in", t(HIDDEN), layer=layer)
    capture_emit(
        f"layers.{layer}.mlp_out", t(HIDDEN), layer=layer, partial=partial_mlp
    )
    for suffix in ("attn_hc", "mlp_hc"):
        capture_emit(
            f"layers.{layer}.{suffix}.injection", t(INJECTION), layer=layer
        )
        capture_emit(
            f"layers.{layer}.{suffix}.lowrank", t(LOWRANK), layer=layer
        )
    ids = torch.arange(num_tokens * 2, dtype=torch.int32).view(num_tokens, 2)
    weights = torch.arange(
        num_tokens * 2, dtype=torch.float32
    ).view(num_tokens, 2)
    rt.emit_router(layer, weights, ids)


def emit_logits_and_sampled(
    rt: CaptureRuntime,
    num_logits: int,
    sampled: list[list[int]],
    *,
    seed: int = 0,
) -> None:
    rt.capture_logits(make_logits(num_logits, seed=seed))
    sampled_t = torch.tensor(sampled, dtype=torch.int32)
    num_sampled = torch.full((len(sampled),), sampled_t.shape[1], dtype=torch.int32)
    rt.record_sampled(
        SimpleNamespace(sampled_token_ids=sampled_t), num_sampled
    )


@contextmanager
def activate_runtime(rt: CaptureRuntime | None):
    old = cap_rt._RUNTIME
    cap_rt._RUNTIME = rt
    try:
        yield rt
    finally:
        cap_rt._RUNTIME = old


def make_runtime(
    config: CaptureConfig,
    *,
    rank: int = 0,
    tp_size: int = 1,
    num_layers: int | None = 2,
    model_name: str = "mock-model",
    role: str | None = None,
    start_thread: bool = True,
    writer: AsyncCaptureWriter | None = None,
) -> tuple[CaptureRuntime, AsyncCaptureWriter]:
    if writer is None:
        writer = AsyncCaptureWriter(
            config,
            rank=rank,
            tp_size=tp_size,
            model_name=model_name,
            num_layers=num_layers,
            start_thread=start_thread,
        )
    rt = CaptureRuntime(config, writer, model_name=model_name, role_override=role)
    return rt, writer


def run_full_capture(
    tmp_path: Any,
    *,
    config: CaptureConfig | None = None,
    prompt_ids: tuple[int, ...] = (1, 2),
    output_ids: tuple[int, ...] = (5, 6),
    layers: tuple[int, ...] = (0, 1),
    rank: int = 0,
    tp_size: int = 1,
    role: str | None = None,
    partial_attn: bool = False,
    partial_mlp: bool = False,
    omit_layer: int | None = None,
    omit_emits: bool = False,
    include_logits: bool = True,
    include_sampled: bool = True,
    failure_before_finish: str | None = None,
    req_id: str = "req-1",
    adapter: str | None = None,
    finish_reason: str = "stop",
    only_prefill: bool = False,
    decode_separate_runtime: bool = False,
) -> str:
    cfg = config or make_config(tmp_path)
    capture_dir = cfg.capture_dir

    def run_prefill(rt: CaptureRuntime) -> None:
        new = make_new_request(
            req_id,
            list(prompt_ids),
            max_tokens=max(1, len(output_ids)),
            adapter=adapter,
        )
        sched = make_sched_output([new])
        batch = make_batch([req_id], [0], [len(prompt_ids)])
        rt.begin_step(batch, sched)
        if not omit_emits:
            emit_model_tags(rt, len(prompt_ids))
            for layer in layers:
                if layer == omit_layer:
                    continue
                emit_layer_tags(
                    rt, layer, len(prompt_ids),
                    partial_attn=partial_attn, partial_mlp=partial_mlp,
                )
            if include_logits and include_sampled:
                emit_logits_and_sampled(
                    rt, 1, [[output_ids[0]]], seed=0
                )
            elif include_logits:
                rt.capture_logits(make_logits(1, seed=0))
        if failure_before_finish:
            rt._mark_request_failed(req_id, failure_before_finish)
        rt.end_step()

    def run_decode(rt: CaptureRuntime) -> None:
        sched = make_sched_output([])
        batch = make_batch([req_id], [len(prompt_ids)], [1])
        rt.begin_step(batch, sched)
        if not omit_emits:
            emit_model_tags(rt, 1)
            for layer in layers:
                if layer == omit_layer:
                    continue
                emit_layer_tags(
                    rt, layer, 1,
                    partial_attn=partial_attn, partial_mlp=partial_mlp,
                )
            if include_logits and include_sampled:
                emit_logits_and_sampled(
                    rt, 1, [[output_ids[1]]], seed=1
                )
            elif include_logits:
                rt.capture_logits(make_logits(1, seed=1))
        rt.end_step()

    if decode_separate_runtime:
        # P/D: two worker processes writing the same capture dir, one role each.
        rt_pre, wr_pre = make_runtime(
            cfg, rank=rank, tp_size=tp_size, role="prefill"
        )
        with activate_runtime(rt_pre):
            run_prefill(rt_pre)
            rt_pre.finish_request(req_id, finish_reason)
        wr_pre.close()
        rt_dec, wr_dec = make_runtime(
            cfg, rank=rank, tp_size=tp_size, role="decode"
        )
        with activate_runtime(rt_dec):
            new = make_new_request(
                req_id,
                list(prompt_ids),
                max_tokens=max(1, len(output_ids)),
                adapter=adapter,
            )
            rt_dec.register_request(
                req_id,
                new.prompt_token_ids,
                new.sampling_params,
                new.lora_request,
                new.chat_template_kwargs,
                new.arrival_time,
                prompt_len=new.prompt_len,
            )
            run_decode(rt_dec)
            rt_dec.finish_request(req_id, finish_reason)
        wr_dec.close()
        return capture_dir

    rt, writer = make_runtime(
        cfg, rank=rank, tp_size=tp_size, role=role
    )
    with activate_runtime(rt):
        run_prefill(rt)
        if not only_prefill and len(output_ids) > 1:
            run_decode(rt)
        rt.finish_request(req_id, finish_reason)
    writer.close()
    return capture_dir


def run_rank_capture(
    tmp_path: Any,
    rank: int,
    *,
    config: CaptureConfig | None = None,
    mutate_values: bool = False,
) -> str:
    cfg = config or make_config(tmp_path)
    rt, writer = make_runtime(cfg, rank=rank, tp_size=2)
    req_id = "req-tp"
    prompt = [1, 2]
    with activate_runtime(rt):
        new = make_new_request(req_id, prompt, max_tokens=2)
        batch = make_batch([req_id], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        T = 2
        def t(cols: int) -> torch.Tensor:
            x = deterministic_tensor(T, cols, dtype=torch.float16).to(torch.bfloat16)
            if mutate_values and rank > 0:
                x = x + 1
            return x
        from vllm.capture.runtime import capture_emit

        capture_emit("embed_out", t(HIDDEN))
        capture_emit("multi_hidden", t(HIDDEN * HC_COUNT))
        capture_emit("sample_hidden_states", t(HIDDEN))
        for layer in (0, 1):
            capture_emit(f"layers.{layer}.multi_hidden", t(HIDDEN * HC_COUNT), layer=layer)
            capture_emit(f"layers.{layer}.attn_in", t(HIDDEN), layer=layer)
            capture_emit(f"layers.{layer}.attn_out", t(HIDDEN), layer=layer, partial=True)
            capture_emit(f"layers.{layer}.mlp_in", t(HIDDEN), layer=layer)
            capture_emit(f"layers.{layer}.mlp_out", t(HIDDEN), layer=layer, partial=True)
            capture_emit(f"layers.{layer}.attn_hc.injection", t(INJECTION), layer=layer)
            capture_emit(f"layers.{layer}.mlp_hc.injection", t(INJECTION), layer=layer)
            capture_emit(f"layers.{layer}.attn_hc.lowrank", t(LOWRANK), layer=layer)
            capture_emit(f"layers.{layer}.mlp_hc.lowrank", t(LOWRANK), layer=layer)
            ids = torch.arange(T * 2, dtype=torch.int32).view(T, 2)
            weights = torch.arange(T * 2, dtype=torch.float32).view(T, 2)
            if mutate_values and rank > 0:
                weights = weights + 1
            rt.emit_router(layer, weights, ids)
        emit_logits_and_sampled(rt, 1, [[5]], seed=0)
        rt.end_step()
        rt.finish_request(req_id, "stop")
    writer.close()
    return cfg.capture_dir
