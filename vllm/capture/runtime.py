# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side capture runtime.

The forward pass calls :func:`capture_emit` / :func:`capture_logits`; when no
capture runtime is active these are a single ``None`` check.  All GPU->CPU
copies are non-blocking on a dedicated stream and all I/O is done by the
writer thread.  No file I/O and no device synchronization happen in the model
forward.
"""

from __future__ import annotations

import atexit
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.capture.config import CaptureConfig, capture_config_from_env
from vllm.capture.writer import (
    AsyncCaptureWriter,
    ExcludedTagEvent,
    FinalizeRequest,
    RegisterRequest,
    SampledBatch,
    SampledRow,
    Segment,
    StepEvent,
    TensorBatch,
    TopKBatch,
    _adapter_dict,
)

_RUNTIME: CaptureRuntime | None = None
_ATEXIT_INSTALLED = False


def get_capture_runtime() -> CaptureRuntime | None:
    return _RUNTIME


def capture_enabled() -> bool:
    return _RUNTIME is not None


def capture_emit(
    full_tag: str,
    tensor: torch.Tensor | None,
    *,
    layer: int | None = None,
    partial: bool = False,
    dtype: str = "bfloat16_le",
) -> None:
    rt = _RUNTIME
    if rt is not None and tensor is not None:
        rt.emit(full_tag, tensor, layer=layer, partial=partial, dtype=dtype)


def capture_logits(logits: torch.Tensor | None) -> None:
    rt = _RUNTIME
    if rt is not None and logits is not None:
        rt.capture_logits(logits)


def capture_exclude(full_tag: str, reason: str) -> None:
    rt = _RUNTIME
    if rt is not None:
        rt.exclude_tag(full_tag, reason)


def capture_begin_step(input_batch: Any, scheduler_output: Any) -> None:
    rt = _RUNTIME
    if rt is not None:
        rt.begin_step(input_batch, scheduler_output)


def capture_end_step() -> None:
    rt = _RUNTIME
    if rt is not None:
        rt.end_step()


def capture_record_sampled(sampler_output: Any, num_sampled: Any) -> None:
    rt = _RUNTIME
    if rt is not None:
        rt.record_sampled(sampler_output, num_sampled)


def capture_finish_requests(
    finished_req_ids: Any,
    reasons: Any,
    finished_meta: Any = None,
) -> None:
    rt = _RUNTIME
    if rt is None or not finished_req_ids:
        return
    meta_by_id: dict[str, dict[str, Any]] = {}
    for entry in finished_meta or []:
        if isinstance(entry, dict) and entry.get("request_id") is not None:
            meta_by_id[str(entry["request_id"])] = entry
    for req_id in finished_req_ids:
        reason = (reasons or {}).get(req_id)
        reason_s = None if reason is None else str(reason)
        if req_id in rt._requests:
            rt.finish_request(req_id, reason_s)
            continue
        entry = meta_by_id.get(req_id)
        if entry is None:
            continue
        prompt_ids = entry.get("prompt_token_ids")
        prompt_len = entry.get("prompt_len")
        if prompt_len is None and prompt_ids is not None:
            prompt_len = len(prompt_ids)
        rt.register_request(
            req_id,
            prompt_ids,
            entry.get("sampling_params"),
            entry.get("lora_request"),
            entry.get("chat_template_kwargs"),
            entry.get("arrival_time"),
            prompt_len=prompt_len,
        )
        rt.finish_request(
            req_id,
            reason_s or entry.get("finish_reason"),
            unscheduled=True,
        )


SYNTHETIC_REQUEST_PREFIXES = (
    "_warmup_",
    "_context_warmup_",
    "_v2_mixed_warmup",
    "_dummy_req_",
)


def is_synthetic_request_id(req_id: str) -> bool:
    return req_id.startswith(SYNTHETIC_REQUEST_PREFIXES)


@dataclass
class _RuntimeRequest:
    req_id: str
    prompt_token_ids: list[int] | None
    prompt_len: int
    adapter_name: str | None
    matched: bool
    extra_keep_ranges: tuple[tuple[int, int], ...] = ()
    finalized: bool = False
    registered_writer: bool = False


@dataclass
class _SelectedRow:
    flat_row: int
    req_id: str
    role: str
    token_index: int


@dataclass
class _LogitsSegment:
    req_id: str
    role: str
    logit_row_start: int
    logit_row_end: int
    token_indices: tuple[int, ...]


@dataclass
class _SampledRowSpec:
    req_id: str
    role: str
    batch_row: int
    logits_token_indices: tuple[int, ...]


@dataclass
class _StepContext:
    num_tokens: int
    selections: list[_SelectedRow]
    logits_segments: list[_LogitsSegment]
    logits_total_rows: int
    sampled_rows: list[_SampledRowSpec]
    role_reqs: list[tuple[str, str]]
    logits_captured: bool = False
    sampled_done: bool = False


class CaptureRuntime:
    def __init__(
        self,
        config: CaptureConfig,
        writer: AsyncCaptureWriter,
        *,
        model_name: str = "",
        role_override: str | None = None,
    ) -> None:
        self.config = config
        self.writer = writer
        self.model_name = model_name
        self.role_override = (
            role_override
            or (None if config.role == "auto" else config.role)
        )
        self.rank = writer.rank
        self._requests: dict[str, _RuntimeRequest] = {}
        self._matched_count = 0
        self._request_failures: dict[str, str] = {}
        self._excluded_seen: dict[str, set[tuple[str, str]]] = {}
        self._step: _StepContext | None = None
        self._streams: dict[int, Any] = {}

    # ------------------------------------------------------------------
    # Request metadata / lifecycle
    # ------------------------------------------------------------------
    def register_request(
        self,
        req_id: str,
        prompt_token_ids: list[int] | None,
        sampling_params: Any,
        lora_request: Any = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        arrival_time: float | None = None,
        prompt_len: int | None = None,
    ) -> None:
        adapter_name = None
        if lora_request is not None:
            adapter_name = getattr(lora_request, "lora_name", None) or getattr(
                lora_request, "name", None
            )
        if req_id in self._requests:
            meta = self._requests[req_id]
            if prompt_token_ids is not None:
                meta.prompt_token_ids = list(prompt_token_ids)
                meta.prompt_len = len(meta.prompt_token_ids)
            meta.adapter_name = adapter_name
        else:
            if prompt_token_ids is not None:
                prompt_list = list(prompt_token_ids)
                plen = len(prompt_list)
            else:
                prompt_list = None
                plen = int(prompt_len or 0)
            matched = (
                not is_synthetic_request_id(req_id)
                and self.config.matches_request(req_id, adapter_name)
            )
            if (
                matched
                and self.config.max_requests is not None
                and self._matched_count >= self.config.max_requests
            ):
                matched = False
            meta = _RuntimeRequest(
                req_id=req_id,
                prompt_token_ids=prompt_list,
                prompt_len=plen,
                adapter_name=adapter_name,
                matched=matched,
                extra_keep_ranges=self.config.keep_ranges_for(req_id),
            )
            self._requests[req_id] = meta
            if matched:
                self._matched_count += 1
        if meta.matched:
            self._enqueue_register(
                meta,
                sampling_params=sampling_params,
                lora_request=lora_request,
                chat_template_kwargs=chat_template_kwargs,
                arrival_time=arrival_time,
            )
            meta.registered_writer = True

    def _enqueue_register(
        self,
        meta: _RuntimeRequest,
        *,
        sampling_params: Any,
        lora_request: Any,
        chat_template_kwargs: dict[str, Any] | None,
        arrival_time: float | None,
    ) -> None:
        ok = self.writer.put_nowait(
            RegisterRequest(
                req_id=meta.req_id,
                prompt_token_ids=meta.prompt_token_ids,
                sampling_params=sampling_params,
                lora_request=lora_request,
                chat_template_kwargs=chat_template_kwargs,
                arrival_time=arrival_time,
            )
        )
        if not ok:
            self._mark_request_failed(meta.req_id, "BACKPRESSURE")

    def finish_request(
        self,
        req_id: str,
        finish_reason: str | None,
        *,
        unscheduled: bool = False,
    ) -> None:
        meta = self._requests.pop(req_id, None)
        if meta is None or not meta.matched or meta.finalized:
            self._excluded_seen.pop(req_id, None)
            self._request_failures.pop(req_id, None)
            return
        meta.finalized = True
        failure = self._request_failures.pop(req_id, None)
        ok = self.writer.put_nowait(
            FinalizeRequest(
                req_id=req_id,
                finish_reason=finish_reason,
                failure_reason=failure,
                unscheduled=unscheduled,
            )
        )
        self._excluded_seen.pop(req_id, None)
        if not ok:
            # Queue is full; the writer's request_failures table and
            # close() finalize still leave an incomplete manifest/marker.
            pass

    def _mark_request_failed(self, req_id: str, status: str) -> None:
        self._request_failures.setdefault(req_id, status)
        # No I/O in the forward: the writer emits the FAILED_* marker.
        try:
            self.writer.request_failures.setdefault(req_id, status)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Step context
    # ------------------------------------------------------------------
    def _handle_new_requests(self, scheduler_output: Any) -> None:
        for new in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            req_id = getattr(new, "req_id", None)
            if req_id is None:
                continue
            prompt_ids = getattr(new, "prompt_token_ids", None)
            prompt_len = None
            try:
                prompt_len = int(new.prompt_len)
            except Exception:
                prompt_len = None
            self.register_request(
                req_id,
                prompt_ids,
                getattr(new, "sampling_params", None),
                getattr(new, "lora_request", None),
                getattr(new, "chat_template_kwargs", None),
                getattr(new, "arrival_time", None),
                prompt_len=prompt_len,
            )

    def begin_step(self, input_batch: Any, scheduler_output: Any) -> None:
        """Install a per-step token mapping before the model forward."""
        self._handle_new_requests(scheduler_output)
        finish_reason_map = getattr(scheduler_output, "finished_req_reasons", None) or {}
        for req_id in getattr(scheduler_output, "finished_req_ids", ()) or ():
            reason = finish_reason_map.get(req_id)
            if reason is not None:
                reason = str(reason)
            self.finish_request(req_id, reason)

        req_ids = list(getattr(input_batch, "req_ids", []) or [])
        num_reqs = len(req_ids)
        query_start_loc_np = getattr(input_batch, "query_start_loc_np", None)
        num_computed_np = getattr(input_batch, "num_computed_tokens_np", None)
        cu_num_logits_np = getattr(input_batch, "cu_num_logits_np", None)
        num_tokens = int(getattr(input_batch, "num_tokens", 0) or 0)
        matched_ids = [
            req_id
            for req_id in req_ids
            if (meta := self._requests.get(req_id)) is not None and meta.matched
        ]
        if matched_ids and (
            query_start_loc_np is None
            or num_computed_np is None
            or cu_num_logits_np is None
            or num_tokens <= 0
        ):
            status = (
                "LOGITS_METADATA_MISSING"
                if cu_num_logits_np is None
                else "INPUT_METADATA_MISSING"
            )
            for req_id in matched_ids:
                self._mark_request_failed(req_id, status)
            self._step = None
            return
        if (
            num_reqs == 0
            or query_start_loc_np is None
            or num_computed_np is None
            or cu_num_logits_np is None
            or num_tokens <= 0
        ):
            self._step = None
            return

        timestamp = time.time()
        selections: list[_SelectedRow] = []
        logits_segments: list[_LogitsSegment] = []
        sampled_rows: list[_SampledRowSpec] = []
        role_reqs: list[tuple[str, str]] = []
        role_req_set: set[tuple[str, str]] = set()

        for b in range(num_reqs):
            req_id = req_ids[b]
            meta = self._requests.get(req_id)
            if meta is None or not meta.matched:
                continue
            q_start = int(query_start_loc_np[b])
            q_end = int(query_start_loc_np[b + 1])
            query_len = q_end - q_start
            if query_len <= 0:
                continue
            start_pos = int(num_computed_np[b])
            prompt_len = meta.prompt_len

            role_groups: dict[str, dict[str, list[Any]]] = {}
            for j in range(query_len):
                flat_row = q_start + j
                token_index = start_pos + j
                role = (
                    self.role_override
                    if self.role_override is not None
                    else ("prefill" if token_index < prompt_len else "decode")
                )
                keep, dropped_reason, failure_reason = self.config.token_policy(
                    token_index, prompt_len
                )
                if (
                    not keep
                    and self.config.policy != "T0"
                    and meta.extra_keep_ranges
                    and any(
                        start <= token_index < end
                        for start, end in meta.extra_keep_ranges
                    )
                ):
                    keep, dropped_reason, failure_reason = True, None, None
                group = role_groups.setdefault(
                    role, {"processed": [], "kept": [], "dropped": []}
                )
                group["processed"].append(token_index)
                if failure_reason is not None:
                    self._mark_request_failed(req_id, failure_reason)
                    keep = False
                if keep:
                    group["kept"].append(token_index)
                    selections.append(
                        _SelectedRow(
                            flat_row=flat_row,
                            req_id=req_id,
                            role=role,
                            token_index=token_index,
                        )
                    )
                elif dropped_reason is not None:
                    group["dropped"].append((token_index, dropped_reason))
                if (req_id, role) not in role_req_set:
                    role_req_set.add((req_id, role))
                    role_reqs.append((req_id, role))

            role_source = "env" if self.role_override is not None else "auto"
            for role, group in role_groups.items():
                if not group["processed"]:
                    continue
                if self.rank == 0:
                    ok = self.writer.put_nowait(
                        StepEvent(
                            req_id=req_id,
                            role=role,
                            role_source=role_source,
                            processed_indices=tuple(group["processed"]),
                            kept_indices=tuple(group["kept"]),
                            dropped_indices=tuple(group["dropped"]),
                            timestamp=timestamp,
                        )
                    )
                    if not ok:
                        self._mark_request_failed(req_id, "BACKPRESSURE")

            # Logits rows (and sampled token mapping) for this request.
            logit_start = int(cu_num_logits_np[b])
            logit_end = int(cu_num_logits_np[b + 1])
            num_logits = logit_end - logit_start
            if num_logits > 0:
                logit_tokens = tuple(
                    start_pos + query_len - num_logits + k
                    for k in range(num_logits)
                )
                first_role = (
                    self.role_override
                    if self.role_override is not None
                    else ("prefill" if logit_tokens[0] < prompt_len else "decode")
                )
                logits_segments.append(
                    _LogitsSegment(
                        req_id=req_id,
                        role=first_role,
                        logit_row_start=logit_start,
                        logit_row_end=logit_end,
                        token_indices=logit_tokens,
                    )
                )
                sampled_rows.append(
                    _SampledRowSpec(
                        req_id=req_id,
                        role=first_role,
                        batch_row=b,
                        logits_token_indices=logit_tokens,
                    )
                )

        total_logits = int(cu_num_logits_np[num_reqs]) if num_reqs else 0
        if not selections and not logits_segments and not sampled_rows:
            self._step = None
            return
        self._step = _StepContext(
            num_tokens=num_tokens,
            selections=selections,
            logits_segments=logits_segments,
            logits_total_rows=total_logits,
            sampled_rows=sampled_rows,
            role_reqs=role_reqs,
        )

    def end_step(self) -> None:
        self._step = None

    # ------------------------------------------------------------------
    # Tensor emission and async D2H copies
    # ------------------------------------------------------------------
    def _stream_for(self, device: torch.device) -> Any:
        index = device.index if device.index is not None else 0
        stream = self._streams.get(index)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._streams[index] = stream
        return stream

    @staticmethod
    def _alloc_cpu(shape: Any, dtype: torch.dtype) -> torch.Tensor:
        """Allocate a pinned host buffer when an accelerator is present.

        Unpinned CPU memory turns ``copy_(..., non_blocking=True)`` into a
        host-synchronous blocking copy inside the worker thread and would
        negate the dedicated copy stream.  The bounded writer queue caps the
        number of in-flight pinned buffers.
        """
        if torch.cuda.is_available():
            try:
                return torch.empty(
                    shape, dtype=dtype, device="cpu", pin_memory=True
                )
            except RuntimeError:
                pass
        return torch.empty(shape, dtype=dtype, device="cpu")

    def _copy_single(
        self, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, Any]:
        if not tensor.is_cuda:
            return tensor.detach().to("cpu").clone(), None
        device = tensor.device
        main = torch.cuda.current_stream(device)
        stream = self._stream_for(device)
        tensor = tensor.contiguous()
        tensor.record_stream(stream)
        cpu = self._alloc_cpu(tensor.shape, tensor.dtype)
        with torch.cuda.stream(stream):
            stream.wait_stream(main)
            cpu.copy_(tensor, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return cpu, event

    def _copy_pair(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        if not first.is_cuda and not second.is_cuda:
            return (
                first.detach().to("cpu").clone(),
                second.detach().to("cpu").clone(),
                None,
            )
        device = first.device
        main = torch.cuda.current_stream(device)
        stream = self._stream_for(device)
        first = first.contiguous()
        second = second.contiguous()
        first.record_stream(stream)
        second.record_stream(stream)
        cpu_first = self._alloc_cpu(first.shape, first.dtype)
        cpu_second = self._alloc_cpu(second.shape, second.dtype)
        with torch.cuda.stream(stream):
            stream.wait_stream(main)
            cpu_first.copy_(first, non_blocking=True)
            cpu_second.copy_(second, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return cpu_first, cpu_second, event

    def _select_rows(
        self,
        tensor: torch.Tensor,
        selections: list[_SelectedRow],
        tag: str,
    ) -> tuple[torch.Tensor | None, list[Segment]]:
        step = self._step
        assert step is not None
        row_count = int(tensor.shape[0])
        if row_count != step.num_tokens:
            for req_id, _ in step.role_reqs:
                self._mark_request_failed(req_id, "ROW_MISMATCH")
            return None, []
        idx_list = [row.flat_row for row in selections if row.flat_row < row_count]
        if not idx_list:
            return None, []
        selections = [
            row for row in selections if row.flat_row < row_count
        ]
        # Build segments for contiguous runs of (req, role).
        segments: list[Segment] = []
        seg_start = 0
        for pos in range(1, len(selections) + 1):
            boundary = pos == len(selections) or (
                selections[pos].req_id != selections[seg_start].req_id
                or selections[pos].role != selections[seg_start].role
            )
            if not boundary:
                continue
            rows = selections[seg_start:pos]
            segments.append(
                Segment(
                    req_id=rows[0].req_id,
                    role=rows[0].role,
                    row_start=seg_start,
                    row_end=pos,
                    token_indices=tuple(r.token_index for r in rows),
                )
            )
            seg_start = pos
        contiguous = len(idx_list) == row_count and idx_list[0] == 0 and all(
            idx_list[i] == i for i in range(len(idx_list))
        )
        if contiguous:
            selected = tensor.detach().clone()
        else:
            idx = torch.as_tensor(idx_list, device=tensor.device, dtype=torch.long)
            selected = tensor.detach().index_select(0, idx)
        return selected, segments

    def emit(
        self,
        full_tag: str,
        tensor: torch.Tensor,
        *,
        layer: int | None = None,
        partial: bool = False,
        dtype: str = "bfloat16_le",
    ) -> None:
        step = self._step
        if step is None:
            return
        if not self.config.tag_selected(full_tag, layer=layer):
            return
        if tensor.numel() == 0:
            return
        if len(tensor.shape) == 0:
            return
        if partial and self.writer.tp_size <= 1:
            partial = False
        segments_role = step.role_reqs
        if partial and not self.config.capture_partials:
            for req_id, role in segments_role:
                seen = self._excluded_seen.setdefault(req_id, set())
                key = (role, full_tag)
                if key in seen:
                    continue
                seen.add(key)
                ok = self.writer.put_nowait(
                    ExcludedTagEvent(
                        req_id=req_id,
                        role=role,
                        tag=full_tag,
                        reason="tensor_parallel_rank_partial",
                    )
                )
                if not ok:
                    self._mark_request_failed(req_id, "BACKPRESSURE")
            return
        tag = full_tag
        partial_note = None
        if partial:
            tag = f"partial.rank{self.rank}.{full_tag}"
            partial_note = (
                f"rank {self.rank} partial of {full_tag}; reconcile by summing ranks"
            )
        selected, segments = self._select_rows(tensor, step.selections, tag)
        if selected is None or not segments:
            return
        cpu_tensor, event = self._copy_single(selected)
        ok = self.writer.put_nowait(
            TensorBatch(
                tag=tag,
                cpu_tensor=cpu_tensor,
                dtype=dtype,
                segments=segments,
                event=event,
                partial_note=partial_note,
            )
        )
        if not ok:
            for req_id in {seg.req_id for seg in segments}:
                self._mark_request_failed(req_id, "BACKPRESSURE")

    def exclude_tag(self, full_tag: str, reason: str) -> None:
        step = self._step
        if step is None or not self.config.tag_selected(full_tag):
            return
        for req_id, role in step.role_reqs:
            seen = self._excluded_seen.setdefault(req_id, set())
            key = (role, full_tag)
            if key in seen:
                continue
            seen.add(key)
            ok = self.writer.put_nowait(
                ExcludedTagEvent(
                    req_id=req_id,
                    role=role,
                    tag=full_tag,
                    reason=reason,
                )
            )
            if not ok:
                self._mark_request_failed(req_id, "BACKPRESSURE")

    def emit_router(
        self, layer: int, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> None:
        self.emit(
            f"layers.{layer}.router.topk_ids",
            topk_ids,
            layer=layer,
            dtype="int32_le",
        )
        self.emit(
            f"layers.{layer}.router.topk_weights",
            topk_weights,
            layer=layer,
            dtype="float32_le",
        )

    def capture_logits(self, logits: torch.Tensor) -> None:
        step = self._step
        if step is None or step.logits_captured:
            return
        if int(logits.shape[0]) != step.logits_total_rows:
            step.logits_captured = True
            for req_id, _ in step.role_reqs:
                self._mark_request_failed(req_id, "LOGITS_MISMATCH")
            return
        if not step.logits_segments:
            # Non-final prefill chunks legitimately have zero logits rows;
            # missing top-k is checked in aggregate by the writer at finalize.
            step.logits_captured = True
            return
        step.logits_captured = True
        row_indices: list[int] = []
        segments: list[Segment] = []
        for seg in step.logits_segments:
            start = len(row_indices)
            row_indices.extend(range(seg.logit_row_start, seg.logit_row_end))
            segments.append(
                Segment(
                    req_id=seg.req_id,
                    role=seg.role,
                    row_start=start,
                    row_end=len(row_indices),
                    token_indices=seg.token_indices,
                )
            )
        if not row_indices:
            return
        if row_indices == list(range(int(logits.shape[0]))):
            selected = logits.detach()
        else:
            idx = torch.as_tensor(
                row_indices, device=logits.device, dtype=torch.long
            )
            selected = logits.detach().index_select(0, idx)
        k = min(self.config.top_k, int(selected.shape[-1]))
        values32 = selected.float()
        lse = torch.logsumexp(values32, dim=-1, keepdim=True)
        topk_values, topk_ids = torch.topk(values32, k=k, dim=-1)
        logprobs = topk_values - lse
        vals_cpu, ids_cpu, event = self._copy_pair(logprobs, topk_ids)
        ok = self.writer.put_nowait(
            TopKBatch(
                values=vals_cpu,
                ids=ids_cpu,
                segments=segments,
                event=event,
                k=k,
            )
        )
        if not ok:
            for req_id in {seg.req_id for seg in segments}:
                self._mark_request_failed(req_id, "BACKPRESSURE")

    def record_sampled(
        self,
        sampler_output: Any,
        num_sampled: torch.Tensor,
    ) -> None:
        step = self._step
        if step is None or step.sampled_done:
            return
        step.sampled_done = True
        if self.rank != 0 or not step.sampled_rows:
            return
        sampled = getattr(sampler_output, "sampled_token_ids", None)
        if sampled is None:
            return
        sampled_cpu, num_cpu, event = self._copy_pair(sampled, num_sampled)
        rows = [
            SampledRow(
                req_id=row.req_id,
                role=row.role,
                batch_row=row.batch_row,
                logits_token_indices=row.logits_token_indices,
            )
            for row in step.sampled_rows
        ]
        ok = self.writer.put_nowait(
            SampledBatch(
                rows=rows,
                sampled_token_ids=sampled_cpu,
                num_sampled=num_cpu,
                event=event,
            )
        )
        if not ok:
            for req_id in {row.req_id for row in rows}:
                self._mark_request_failed(req_id, "BACKPRESSURE")

    # ------------------------------------------------------------------
    # Model hook installation
    # ------------------------------------------------------------------
    def install_model_hooks(self, model: torch.nn.Module) -> None:
        layer_re = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
        hooked_routers = 0
        for name, module in model.named_modules():
            cls_name = type(module).__name__
            if cls_name == "GatedResidual":
                match = layer_re.search(name)
                if match and (
                    "attn_hyper_connection" in name or "mlp_hyper_connection" in name
                ):
                    suffix = (
                        "attn_hc"
                        if "attn_hyper_connection" in name
                        else "mlp_hc"
                    )
                    setattr(
                        module,
                        "_capture_tag_prefix",
                        f"layers.{match.group(1)}.{suffix}",
                    )
                continue
            if "mlp" in name or cls_name == "Qwen4ExpSparseMoeBlock":
                experts = getattr(module, "experts", None)
                router = getattr(experts, "router", None) if experts is not None else None
                if router is None:
                    continue
                match = layer_re.search(name)
                if not match:
                    continue
                layer_idx = int(match.group(1))
                setter = getattr(router, "set_router_capture_fn", None)
                if setter is None:
                    continue

                def _make_cb(idx: int):
                    def _cb(topk_weights: torch.Tensor, topk_ids: torch.Tensor):
                        rt = _RUNTIME
                        if rt is not None:
                            rt.emit_router(idx, topk_weights, topk_ids)

                    return _cb

                setter(_make_cb(layer_idx))
                hooked_routers += 1
        if hooked_routers == 0:
            # Not fatal for non-Qwen models, but warn when capture is on.
            import logging

            logging.getLogger(__name__).warning(
                "capture: no MoE router hook installed on model %s",
                type(model).__name__,
            )

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def close(self) -> None:
        for req_id, meta in list(self._requests.items()):
            if meta.matched and not meta.finalized:
                self.finish_request(req_id, None)
        self.writer.close()


def _count_layers(model: Any, vllm_config: Any) -> int | None:
    try:
        hf = vllm_config.model_config.hf_text_config
        num = getattr(hf, "num_hidden_layers", None)
        if num is not None:
            return int(num)
    except Exception:
        pass
    if model is not None:
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is not None:
            try:
                return len(layers)
            except TypeError:
                pass
    return None


def init_capture(
    vllm_config: Any,
    model: torch.nn.Module | None = None,
    *,
    rank: int | None = None,
    tp_size: int | None = None,
    model_name: str | None = None,
    role: str | None = None,
    writer: AsyncCaptureWriter | None = None,
    install_hooks: bool = True,
) -> CaptureRuntime | None:
    global _RUNTIME, _ATEXIT_INSTALLED
    config = capture_config_from_env()
    if config is None:
        return None
    if _RUNTIME is not None:
        return _RUNTIME

    if tp_size is None:
        try:
            tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
        except Exception:
            tp_size = 1
    if rank is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = int(get_tensor_model_parallel_rank())
        except Exception:
            rank = 0
    if model_name is None:
        try:
            served = vllm_config.model_config.served_model_name
            if isinstance(served, (list, tuple)) and served:
                model_name = str(served[0])
            else:
                model_name = str(vllm_config.model_config.model)
        except Exception:
            model_name = ""
    num_layers = _count_layers(model, vllm_config)
    os.makedirs(config.capture_dir, exist_ok=True)
    if writer is None:
        writer = AsyncCaptureWriter(
            config,
            rank=rank,
            tp_size=tp_size,
            model_name=model_name,
            num_layers=num_layers,
        )
    runtime = CaptureRuntime(
        config,
        writer,
        model_name=model_name,
        role_override=role,
    )
    _RUNTIME = runtime
    if install_hooks and model is not None:
        runtime.install_model_hooks(model)
    if not _ATEXIT_INSTALLED:
        atexit.register(shutdown_capture)
        _ATEXIT_INSTALLED = True
    return runtime


def shutdown_capture() -> None:
    global _RUNTIME
    rt = _RUNTIME
    _RUNTIME = None
    if rt is not None:
        rt.close()


def reset_capture_for_tests() -> None:
    global _RUNTIME
    rt = _RUNTIME
    _RUNTIME = None
    if rt is not None:
        try:
            rt.writer.close(timeout=5.0)
        except Exception:
            pass
