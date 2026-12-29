# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asynchronous, budgeted writer for captured tensors and manifests.

``AsyncCaptureWriter`` runs one daemon thread.  The forward pass only enqueues
already-copied CPU tensors (and a synchronization event when the copy ran on a
side stream); all hashing, file I/O and manifest construction happen here.
The bounded queue is capped in both item count and bytes (``max_queue_bytes``),
so pinned host buffers cannot grow without bound; enqueue refusal is surfaced
as a backpressure failure, never silent loss.

A write failure never truncates silently: the request gets a manifest with
``complete: false`` and a ``FAILED_*`` marker file is written next to the role
directory.  A crash leaves the ``.pending`` marker in place.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import numpy as np
import torch

from vllm.capture.config import CaptureConfig

try:  # pragma: no cover - fcntl is present on Linux
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

DTYPE_ITEMSIZE = {
    "bfloat16_le": 2,
    "float32_le": 4,
    "int32_le": 4,
}
DTYPE_EXT = {
    "bfloat16_le": ".bf16",
    "float32_le": ".f32",
    "int32_le": ".i32",
}


def encode_tensor(tensor: torch.Tensor, dtype: str) -> bytes:
    cpu = tensor.detach()
    if dtype == "bfloat16_le":
        if cpu.dtype != torch.bfloat16:
            cpu = cpu.to(torch.bfloat16)
        cpu = cpu.contiguous()
        arr = cpu.view(torch.uint16).numpy()
        return np.asarray(arr, dtype=np.dtype("<u2")).tobytes()
    if dtype == "float32_le":
        arr = cpu.to(torch.float32).contiguous().numpy()
        return np.asarray(arr, dtype=np.dtype("<f4")).tobytes()
    if dtype == "int32_le":
        arr = cpu.to(torch.int32).contiguous().numpy()
        return np.asarray(arr, dtype=np.dtype("<i4")).tobytes()
    raise ValueError(f"unsupported capture dtype {dtype!r}")


def tensor_size_bytes(shape: tuple[int, ...], dtype: str) -> int:
    size = 1
    for dim in shape:
        size *= int(dim)
    return size * DTYPE_ITEMSIZE[dtype]


def compress_ranges(indices: list[int]) -> list[list[int]]:
    if not indices:
        return []
    ranges: list[list[int]] = []
    start = prev = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value == prev:
            continue
        if value == prev + 1:
            prev = value
            continue
        ranges.append([start, prev + 1])
        start = prev = value
    ranges.append([start, prev + 1])
    return ranges


def compress_tagged_ranges(
    items: list[tuple[int, int, str]]
) -> list[dict[str, Any]]:
    """Merge adjacent/equal-reason ``(start, end, reason)`` intervals."""
    if not items:
        return []
    items = sorted(items)
    merged: list[dict[str, Any]] = []
    for start, end, reason in items:
        if end <= start:
            continue
        if (
            merged
            and merged[-1]["reason"] == reason
            and merged[-1]["range"][1] == start
        ):
            merged[-1]["range"][1] = end
        else:
            merged.append({"range": [start, end], "reason": reason})
    return merged


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    try:
        import msgspec

        return _jsonable(msgspec.to_builtins(value))
    except Exception:
        pass
    return str(value)


def _sampling_params_dict(sampling_params: Any) -> dict[str, Any] | None:
    if sampling_params is None:
        return None
    try:
        import msgspec

        return _jsonable(msgspec.to_builtins(sampling_params))
    except Exception:
        pass
    out: dict[str, Any] = {}
    for name in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "max_tokens",
        "min_tokens",
        "stop",
        "stop_token_ids",
        "logprobs",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "ignore_eos",
        "n",
        "best_of",
    ):
        if hasattr(sampling_params, name):
            out[name] = _jsonable(getattr(sampling_params, name))
    return out


def _adapter_dict(lora_request: Any) -> dict[str, Any] | None:
    if lora_request is None:
        return None
    return {
        "name": getattr(lora_request, "lora_name", None)
        or getattr(lora_request, "name", None),
        "id": getattr(lora_request, "lora_int_id", None)
        or getattr(lora_request, "adapter_id", None),
        "path": getattr(lora_request, "lora_path", None)
        or getattr(lora_request, "path", None),
    }


def _safe_request_dir(req_id: str) -> str:
    return quote(req_id, safe="")


def _status_label(status: str) -> str:
    return status if status.startswith("FAILED_") else f"FAILED_{status}"


@dataclass
class Segment:
    req_id: str
    role: str
    row_start: int
    row_end: int
    token_indices: tuple[int, ...]


@dataclass
class RegisterRequest:
    req_id: str
    prompt_token_ids: list[int] | None
    sampling_params: Any
    lora_request: Any = None
    chat_template_kwargs: dict[str, Any] | None = None
    arrival_time: float | None = None


@dataclass
class StepEvent:
    req_id: str
    role: str
    role_source: str
    processed_indices: tuple[int, ...]
    kept_indices: tuple[int, ...]
    dropped_indices: tuple[tuple[int, str], ...]
    timestamp: float


@dataclass
class TensorBatch:
    tag: str
    cpu_tensor: torch.Tensor | None
    dtype: str
    segments: list[Segment]
    event: Any = None
    data: list[tuple[str, str, int, int, bytes]] | None = None
    partial_note: str | None = None
    # For tests: raw encoded segments set directly instead of a CPU tensor.
    raw_segments: list[tuple[Segment, bytes]] | None = None


@dataclass
class TopKBatch:
    values: torch.Tensor | None
    ids: torch.Tensor | None
    segments: list[Segment]
    event: Any = None
    k: int = 0
    raw_segments: list[tuple[Segment, bytes, bytes]] | None = None


@dataclass
class SampledRow:
    req_id: str
    role: str
    batch_row: int
    logits_token_indices: tuple[int, ...]


@dataclass
class SampledBatch:
    rows: list[SampledRow]
    sampled_token_ids: torch.Tensor | None
    num_sampled: torch.Tensor | None
    event: Any = None
    raw_values: list[tuple[str, str, list[tuple[int, int]]]] | None = None


@dataclass
class FinalizeRequest:
    req_id: str
    finish_reason: str | None
    finished_at: float = field(default_factory=time.time)
    failure_reason: str | None = None
    unscheduled: bool = False


@dataclass
class ExcludedTag:
    tag: str
    reason: str


@dataclass
class ExcludedTagEvent:
    req_id: str
    role: str
    tag: str
    reason: str


@dataclass
class FileState:
    tag: str
    filename: str
    dtype: str
    path: str
    fh: Any = None
    hasher: Any = field(default_factory=hashlib.sha256)
    rows: int = 0
    tail_shape: tuple[int, ...] | None = None
    token_indices: list[int] = field(default_factory=list)
    chunk_count: int = 0


@dataclass
class RoleState:
    role: str
    req_id: str
    dir_path: str
    pending_path: str
    files: dict[str, FileState] = field(default_factory=dict)
    excluded_tags: list[ExcludedTag] = field(default_factory=list)
    partial_tags: dict[str, str] = field(default_factory=dict)
    processed_ranges: list[list[int]] = field(default_factory=list)
    captured_ranges: list[list[int]] = field(default_factory=list)
    dropped_items: list[tuple[int, int, str]] = field(default_factory=list)
    processed_set: set[int] = field(default_factory=set)
    sampled_tokens: dict[int, int] = field(default_factory=dict)
    sampled_order: list[int] = field(default_factory=list)
    first_time: float | None = None
    last_time: float | None = None
    steps: int = 0
    role_source: str = "auto"
    failure_reason: str | None = None
    top_k_rows: int = 0
    _top_k_values_tag: str = "logits.topk_values"
    _top_k_ids_tag: str = "logits.topk_ids"
    proof_written: bool = False


@dataclass
class RequestRecord:
    req_id: str
    prompt_token_ids: list[int] | None = None
    sampling_params: dict[str, Any] | None = None
    adapter: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    arrival_time: float | None = None
    roles: dict[str, RoleState] = field(default_factory=dict)
    finish_reason: str | None = None
    final: bool = False
    unscheduled: bool = False
    failure_reason: str | None = None


class AsyncCaptureWriter:
    def __init__(
        self,
        config: CaptureConfig,
        *,
        rank: int = 0,
        tp_size: int = 1,
        model_name: str = "",
        num_layers: int | None = None,
        start_thread: bool = True,
    ) -> None:
        self.config = config
        self.rank = int(rank)
        self.tp_size = int(tp_size)
        self.model_name = model_name
        self.num_layers = num_layers
        self.capture_dir = config.capture_dir
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=config.max_queue_items)
        self._queue_lock = threading.Lock()
        self._queued_bytes = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._requests: dict[str, RequestRecord] = {}
        self._bytes_written = 0
        self._budget_exhausted = False
        self._global_failure: str | None = None
        self._closed = False
        self._proof_handles: dict[tuple[str, int], Any] = {}
        self.request_failures: dict[str, str] = {}
        if start_thread:
            self._thread = threading.Thread(
                target=self._run, name="vllm-capture-writer", daemon=True
            )
            self._thread.start()

    # ------------------------------------------------------------------
    # Enqueue API (called from the worker thread; never blocks on I/O)
    # ------------------------------------------------------------------
    @staticmethod
    def _item_bytes(item: Any) -> int:
        if isinstance(item, TensorBatch):
            if item.raw_segments is not None:
                return sum(len(data) for _, data in item.raw_segments)
            if item.cpu_tensor is not None:
                return int(item.cpu_tensor.numel() * item.cpu_tensor.element_size())
            return 0
        if isinstance(item, TopKBatch):
            if item.raw_segments is not None:
                return sum(len(v) + len(i) for _, v, i in item.raw_segments)
            total = 0
            for tensor in (item.values, item.ids):
                if tensor is not None:
                    total += int(tensor.numel() * tensor.element_size())
            return total
        if isinstance(item, SampledBatch) and item.raw_values is None:
            total = 0
            for tensor in (item.sampled_token_ids, item.num_sampled):
                if tensor is not None:
                    total += int(tensor.numel() * tensor.element_size())
            return total
        return 0

    def put_nowait(self, item: Any) -> bool:
        """Enqueue without blocking, bounded by item count and queued bytes."""
        nbytes = self._item_bytes(item)
        with self._queue_lock:
            if self._closed:
                return False
            if self._queued_bytes + nbytes > self.config.max_queue_bytes:
                return False
            try:
                self._queue.put_nowait((item, nbytes))
            except queue.Full:
                return False
            self._queued_bytes += nbytes
            return True

    def enqueue(self, item: Any) -> bool:
        return self.put_nowait(item)

    def flush(self, timeout: float | None = None) -> None:
        """Wait until queued events are handled, bounded by ``timeout``."""
        if self._thread is None or not self._thread.is_alive():
            if self._queue.unfinished_tasks:
                raise RuntimeError(
                    "capture writer thread is not running with pending events"
                )
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._queue.all_tasks_done:
                if not self._queue.unfinished_tasks:
                    return
                if not self._thread.is_alive():
                    raise RuntimeError(
                        "capture writer thread stopped with pending events"
                    )
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        "capture writer flush timed out with pending events"
                    )
                self._queue.all_tasks_done.wait(
                    0.1 if remaining is None else min(0.1, remaining)
                )

    def close(self, timeout: float = 30.0) -> None:
        """Stop the writer and drain queued events without blocking on put.

        The writer thread polls the queue with a short timeout and exits once
        the queue is empty after ``_stop`` is set, so closing a full queue is
        bounded by ``timeout`` and never blocks on ``queue.put``.
        """
        if self._closed:
            return
        with self._queue_lock:
            self._closed = True
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout)
        if self._thread is None or not self._thread.is_alive():
            self._close_proof_handles()

    def _close_proof_handles(self) -> None:
        for fh in self._proof_handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._proof_handles.clear()

    def _role_dir(self, role: str) -> str:
        return os.path.join(self.capture_dir, role)

    def _marker(self, role: str, status: str, payload: dict[str, Any]) -> None:
        try:
            role_dir = self._role_dir(role)
            os.makedirs(role_dir, exist_ok=True)
            label = status.removeprefix("FAILED_")
            path = os.path.join(role_dir, f"FAILED_{label}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, sort_keys=True)
            # Also keep a top-level marker for operators scanning the root.
            root_marker = os.path.join(
                self.capture_dir, f"FAILED_{label}.rank{self.rank}.json"
            )
            if os.path.abspath(root_marker) != os.path.abspath(path):
                with open(root_marker, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, sort_keys=True)
        except Exception:
            # Disk may be completely full; the missing complete:true manifest
            # and in-memory failure flag still keep the failure detectable.
            pass

    def _fail_global(self, status: str, reason: str, role: str) -> None:
        if self._global_failure is not None:
            return
        self._global_failure = status
        if status == "BUDGET":
            self._budget_exhausted = True
        self._marker(role, status, {"reason": reason, "rank": self.rank})
        for record in self._requests.values():
            if record.finish_reason is None and not record.final:
                record.failure_reason = status
                for rs in record.roles.values():
                    rs.failure_reason = status

    def _fail_request(self, req_id: str, role: str | None, status: str) -> None:
        record = self._requests.get(req_id)
        if record is None:
            return
        record.failure_reason = status
        roles = [role] if role is not None else list(record.roles)
        for role_name in roles:
            rs = record.roles.get(role_name)
            if rs is not None:
                rs.failure_reason = status
        if role is not None:
            self._marker(role, status, {"request_id": req_id, "rank": self.rank})
        else:
            # No role known yet (e.g. budget hit before first token).
            self._marker("prefill", status, {"request_id": req_id, "rank": self.rank})

    # ------------------------------------------------------------------
    # Writer thread body
    # ------------------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                try:
                    entry = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop.is_set():
                        self._finalize_all_incomplete("incomplete_shutdown")
                        break
                    continue
                try:
                    if entry is None:
                        self._finalize_all_incomplete("incomplete_shutdown")
                        break
                    item, nbytes = entry
                    try:
                        self._handle(item)
                    finally:
                        with self._queue_lock:
                            self._queued_bytes = max(0, self._queued_bytes - nbytes)
                finally:
                    self._queue.task_done()
        except BaseException as exc:  # pragma: no cover - defensive
            self._handle_crash(exc)
        finally:
            self._close_open_files()
            self._close_proof_handles()

    def _handle_crash(self, exc: BaseException) -> None:
        self._global_failure = "WRITER_CRASH"
        try:
            os.makedirs(self.capture_dir, exist_ok=True)
            path = os.path.join(
                self.capture_dir, f"WRITER_CRASH.rank{self.rank}.json"
            )
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(
                    {"error": repr(exc), "rank": self.rank},
                    fh,
                    sort_keys=True,
                )
        except Exception:
            pass
        for record in self._requests.values():
            record.failure_reason = "WRITER_CRASH"
            for rs in record.roles.values():
                rs.failure_reason = "WRITER_CRASH"

    def _finalize_all_incomplete(self, reason: str) -> None:
        for record in list(self._requests.values()):
            if record.final:
                continue
            record.failure_reason = (
                record.failure_reason
                or self.request_failures.get(record.req_id)
                or reason
            )
            self._finalize_record(record, finish_reason=record.finish_reason)

    def _close_open_files(self) -> None:
        for record in self._requests.values():
            for rs in record.roles.values():
                for fs in rs.files.values():
                    if fs.fh is not None:
                        try:
                            fs.fh.close()
                        except Exception:
                            pass
                        fs.fh = None

    def _handle(self, item: Any) -> None:
        if isinstance(item, RegisterRequest):
            self._on_register(item)
        elif isinstance(item, StepEvent):
            self._on_step(item)
        elif isinstance(item, TensorBatch):
            self._on_tensor_batch(item)
        elif isinstance(item, TopKBatch):
            self._on_topk_batch(item)
        elif isinstance(item, SampledBatch):
            self._on_sampled(item)
        elif isinstance(item, ExcludedTagEvent):
            self._mark_excluded(item.req_id, item.role, item.tag, item.reason)
        elif isinstance(item, FinalizeRequest):
            self._on_finalize(item)
        else:
            raise TypeError(f"unknown capture event {type(item).__name__}")

    def _get_record(self, req_id: str) -> RequestRecord:
        record = self._requests.get(req_id)
        if record is None:
            record = RequestRecord(req_id=req_id)
            self._requests[req_id] = record
        return record

    def _on_register(self, item: RegisterRequest) -> None:
        record = self._get_record(item.req_id)
        record.prompt_token_ids = (
            None if item.prompt_token_ids is None else list(item.prompt_token_ids)
        )
        record.sampling_params = _sampling_params_dict(item.sampling_params)
        record.adapter = _adapter_dict(item.lora_request)
        record.chat_template_kwargs = _jsonable(item.chat_template_kwargs)
        record.arrival_time = item.arrival_time

    def _get_role_state(self, record: RequestRecord, role: str) -> RoleState:
        rs = record.roles.get(role)
        if rs is not None:
            return rs
        safe = _safe_request_dir(record.req_id)
        dir_path = os.path.join(self.capture_dir, role, safe)
        rs = RoleState(
            role=role,
            req_id=record.req_id,
            dir_path=dir_path,
            pending_path=os.path.join(dir_path, ".pending"),
        )
        record.roles[role] = rs
        if self.rank == 0:
            try:
                os.makedirs(dir_path, exist_ok=True)
                with open(rs.pending_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"request_id": record.req_id, "role": role}))
            except OSError as exc:
                rs.failure_reason = "DISK_FULL"
                self._fail_global("DISK_FULL", f"mkdir failed: {exc}", role)
        return rs

    def _on_step(self, item: StepEvent) -> None:
        if self.rank != 0:
            return
        record = self._get_record(item.req_id)
        rs = self._get_role_state(record, item.role)
        rs.role_source = item.role_source
        if rs.first_time is None:
            rs.first_time = item.timestamp
        rs.last_time = item.timestamp
        rs.steps += 1

        if rs.failure_reason is not None:
            return
        for token_index in item.processed_indices:
            idx = int(token_index)
            if idx in rs.processed_set:
                rs.failure_reason = "OVERLAP"
                self._marker(
                    item.role,
                    "OVERLAP",
                    {"request_id": item.req_id, "token_index": idx},
                )
                return
            rs.processed_set.add(idx)
        self._extend_ranges(rs.processed_ranges, item.processed_indices)
        self._extend_ranges(rs.captured_ranges, item.kept_indices)
        for idx, reason in item.dropped_indices:
            rs.dropped_items.append((int(idx), int(idx) + 1, reason))

    @staticmethod
    def _extend_ranges(ranges: list[list[int]], indices: tuple[int, ...]) -> None:
        if not indices:
            return
        compressed = compress_ranges(list(indices))
        # Merge with existing intervals.
        merged = sorted(ranges + compressed)
        if not merged:
            return
        out = [merged[0][:]]
        for start, end in merged[1:]:
            if start <= out[-1][1]:
                out[-1][1] = max(out[-1][1], end)
            else:
                out.append([start, end])
        ranges[:] = out

    def _open_file(self, rs: RoleState, tag: str, dtype: str, tail_shape: tuple[int, ...]) -> FileState:
        fs = rs.files.get(tag)
        if fs is not None:
            if fs.dtype != dtype:
                raise ValueError(f"dtype mismatch for tag {tag}: {fs.dtype} vs {dtype}")
            if fs.tail_shape != tail_shape:
                raise ValueError(
                    f"shape mismatch for tag {tag}: {fs.tail_shape} vs {tail_shape}"
                )
            if fs.fh is None:
                fs.fh = open(fs.path, "ab")
            return fs
        ext = DTYPE_EXT[dtype]
        filename = re.sub(r"[^A-Za-z0-9._-]", "_", tag) + ext
        abs_path = os.path.join(rs.dir_path, filename)
        fs = FileState(
            tag=tag,
            filename=filename,
            dtype=dtype,
            path=abs_path,
            tail_shape=tail_shape,
        )
        rs.files[tag] = fs
        try:
            os.makedirs(rs.dir_path, exist_ok=True)
            fs.fh = open(abs_path, "ab")
        except OSError:
            rs.failure_reason = "DISK_FULL"
            self._fail_global("DISK_FULL", f"cannot open {abs_path}", rs.role)
        return fs

    def _proof_file(self, role: str, rank: int) -> Any:
        key = (role, rank)
        if key in self._proof_handles:
            return self._proof_handles[key]
        proof_dir = os.path.join(self.capture_dir, role, "proof")
        os.makedirs(proof_dir, exist_ok=True)
        path = os.path.join(proof_dir, f"rank{rank}.jsonl")
        fh = open(path, "a", encoding="utf-8")
        self._proof_handles[key] = fh
        return fh

    def _append_proof(
        self,
        role: str,
        req_id: str,
        tag: str,
        dtype: str,
        shape: tuple[int, ...],
        sha256: str,
        token_indices: list[int],
    ) -> None:
        payload = {
            "request_id": req_id,
            "role": role,
            "tag": tag,
            "dtype": dtype,
            "shape": list(shape),
            "token_ranges": compress_ranges(list(token_indices)),
            "sha256": sha256,
            "rank": self.rank,
            "chunk": 0,
        }
        try:
            fh = self._proof_file(role, self.rank)
            line = json.dumps(payload, sort_keys=True) + "\n"
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _append_file_chunk(
        self,
        rs: RoleState,
        tag: str,
        dtype: str,
        tail_shape: tuple[int, ...],
        token_indices: list[int],
        data: bytes,
    ) -> str | None:
        if rs.failure_reason in (
            "DISK_FULL",
            "BUDGET",
            "FAILED_BUDGET",
            "FAILED_DISK_FULL",
        ):
            return None
        fs = self._open_file(rs, tag, dtype, tail_shape)
        if rs.failure_reason is not None:
            return None
        if self._bytes_written + len(data) > self.config.disk_budget_bytes:
            rs.failure_reason = "FAILED_BUDGET"
            self._fail_global(
                "BUDGET",
                (
                    f"disk budget {self.config.disk_budget_bytes} bytes exceeded "
                    f"writing {tag} (+{len(data)} bytes)"
                ),
                rs.role,
            )
            return None
        # Duplicate/order guard inside a tag.
        if token_indices:
            if fs.token_indices:
                if token_indices[0] <= fs.token_indices[-1]:
                    rs.failure_reason = "OVERLAP"
                    self._marker(
                        rs.role,
                        "OVERLAP",
                        {"request_id": rs.req_id, "tag": tag},
                    )
                    return None
            for prev, cur in zip(token_indices, token_indices[1:]):
                if cur <= prev:
                    rs.failure_reason = "OVERLAP"
                    self._marker(
                        rs.role,
                        "OVERLAP",
                        {"request_id": rs.req_id, "tag": tag},
                    )
                    return None
        try:
            fs.fh.write(data)
            fs.fh.flush()
        except OSError as exc:
            rs.failure_reason = (
                "DISK_FULL" if exc.errno == 28 else "IO_ERROR"
            )
            self._fail_global(rs.failure_reason, f"write failed: {exc}", rs.role)
            return None
        fs.hasher.update(data)
        rows = len(token_indices)
        fs.rows += rows
        fs.token_indices.extend(token_indices)
        self._bytes_written += len(data)
        chunk_sha = hashlib.sha256(data).hexdigest()
        self._append_proof(
            rs.role,
            rs.req_id,
            tag,
            dtype,
            (len(token_indices), *tail_shape),
            chunk_sha,
            token_indices,
        )
        return chunk_sha

    def _on_tensor_batch(self, item: TensorBatch) -> None:
        if item.event is not None:
            item.event.synchronize()
        offset = 0
        if item.raw_segments is not None:
            encoded_segments = item.raw_segments
        else:
            assert item.cpu_tensor is not None
            encoded_segments = []
            for seg in item.segments:
                chunk = item.cpu_tensor[seg.row_start : seg.row_end]
                encoded_segments.append(
                    (seg, encode_tensor(chunk, item.dtype))
                )
        for seg, data in encoded_segments:
            record = self._get_record(seg.req_id)
            if record is None:
                continue
            rs = self._get_role_state(record, seg.role)
            tail_shape = self._segment_tail(item, seg)
            if self.rank != 0:
                if item.tag.startswith(f"partial.rank{self.rank}."):
                    self._append_file_chunk(
                        rs,
                        item.tag,
                        item.dtype,
                        tail_shape,
                        list(seg.token_indices),
                        data,
                    )
                    continue
                # Rank > 0 contributes a proof digest for replicated tensors.
                shape = (seg.row_end - seg.row_start, *tail_shape)
                sha = hashlib.sha256(data).hexdigest()
                self._append_proof(
                    seg.role,
                    seg.req_id,
                    item.tag,
                    item.dtype,
                    shape,
                    sha,
                    list(seg.token_indices),
                )
                continue
            if item.partial_note is not None:
                # Partial rank tensors are stored under a separate tag and
                # never presented as a complete tensor.
                rs.partial_tags[item.tag] = item.partial_note
            if any(e.tag == item.tag for e in rs.excluded_tags):
                continue
            self._append_file_chunk(
                rs,
                item.tag,
                item.dtype,
                tail_shape,
                list(seg.token_indices),
                data,
            )

    @staticmethod
    def _segment_tail(item: TensorBatch, seg: Segment) -> tuple[int, ...]:
        if item.data is not None:
            for req_id, role, start, end, data in item.data:
                if req_id == seg.req_id and role == seg.role:
                    # Not used by encode path; retained for compatibility.
                    break
        if item.cpu_tensor is not None:
            shape = item.cpu_tensor.shape
            return tuple(int(d) for d in shape[1:])
        if item.raw_segments is not None:
            seg_data = None
            for candidate_seg, data in item.raw_segments:
                if candidate_seg is seg:
                    seg_data = data
                    break
            if seg_data is not None:
                rows = max(1, seg.row_end - seg.row_start)
                elems = len(seg_data) // DTYPE_ITEMSIZE[item.dtype]
                if rows and elems % rows == 0:
                    return (elems // rows,)
        return (0,)

    def _on_topk_batch(self, item: TopKBatch) -> None:
        if item.event is not None:
            item.event.synchronize()
        if item.raw_segments is not None:
            encoded = item.raw_segments
        else:
            assert item.values is not None and item.ids is not None
            encoded = []
            for seg in item.segments:
                vals = item.values[seg.row_start : seg.row_end]
                ids = item.ids[seg.row_start : seg.row_end]
                encoded.append(
                    (
                        seg,
                        encode_tensor(vals, "float32_le"),
                        encode_tensor(ids, "int32_le"),
                    )
                )
        for seg, val_data, id_data in encoded:
            rs = self._get_role_state(self._get_record(seg.req_id), seg.role)
            if self.rank != 0:
                self._append_proof(
                    seg.role,
                    seg.req_id,
                    "logits.topk_values",
                    "float32_le",
                    (len(seg.token_indices), item.k),
                    hashlib.sha256(val_data).hexdigest(),
                    list(seg.token_indices),
                )
                self._append_proof(
                    seg.role,
                    seg.req_id,
                    "logits.topk_ids",
                    "int32_le",
                    (len(seg.token_indices), item.k),
                    hashlib.sha256(id_data).hexdigest(),
                    list(seg.token_indices),
                )
                continue
            tokens = list(seg.token_indices)
            self._append_file_chunk(
                rs, "logits.topk_values", "float32_le", (item.k,), tokens, val_data
            )
            self._append_file_chunk(
                rs, "logits.topk_ids", "int32_le", (item.k,), tokens, id_data
            )
            rs.top_k_rows += len(tokens)

    def _mark_excluded(self, req_id: str, role: str, tag: str, reason: str) -> None:
        rs = self._get_role_state(self._get_record(req_id), role)
        if not any(e.tag == tag for e in rs.excluded_tags):
            rs.excluded_tags.append(ExcludedTag(tag=tag, reason=reason))

    def _on_sampled(self, item: SampledBatch) -> None:
        if self.rank != 0:
            return
        if item.event is not None:
            item.event.synchronize()
        if item.raw_values is not None:
            for req_id, role, pairs in item.raw_values:
                record = self._get_record(req_id)
                rs = self._get_role_state(record, role)
                for token_index, token_id in pairs:
                    self._record_sample(rs, token_index, token_id)
            return
        assert item.sampled_token_ids is not None and item.num_sampled is not None
        sampled = item.sampled_token_ids.detach().cpu().numpy()
        num_sampled = item.num_sampled.detach().cpu().numpy()
        for row in item.rows:
            record = self._get_record(row.req_id)
            rs = self._get_role_state(record, row.role)
            row_values = sampled[row.batch_row]
            count = int(num_sampled[row.batch_row])
            if count > len(row.logits_token_indices):
                rs.failure_reason = rs.failure_reason or "SPEC_DECODE_UNSUPPORTED"
                self._marker(
                    row.role,
                    "SPEC_DECODE_UNSUPPORTED",
                    {"request_id": row.req_id, "rank": self.rank},
                )
                continue
            count = min(count, len(row_values))
            for j in range(count):
                token_id = int(row_values[j])
                if token_id < 0:
                    continue
                token_index = int(row.logits_token_indices[j]) + 1
                self._record_sample(rs, token_index, token_id)

    @staticmethod
    def _record_sample(rs: RoleState, token_index: int, token_id: int) -> None:
        prev = rs.sampled_tokens.get(token_index)
        if prev is not None:
            if prev != token_id:
                rs.failure_reason = "OVERLAP"
            return
        rs.sampled_tokens[token_index] = token_id
        rs.sampled_order.append(token_index)

    def _on_finalize(self, item: FinalizeRequest) -> None:
        record = self._requests.get(item.req_id)
        if record is None:
            failure = item.failure_reason or self.request_failures.get(item.req_id)
            if failure is not None:
                self._marker(
                    "prefill",
                    failure,
                    {"request_id": item.req_id, "rank": self.rank},
                )
            return
        record.finish_reason = item.finish_reason
        record.unscheduled = item.unscheduled
        item.failure_reason = (
            item.failure_reason or self.request_failures.get(item.req_id)
        )
        if item.failure_reason is not None:
            record.failure_reason = item.failure_reason
            if not record.roles:
                rs = self._get_role_state(record, "prefill")
                rs.role_source = "failed"
                rs.failure_reason = item.failure_reason
            for rs in record.roles.values():
                rs.failure_reason = rs.failure_reason or item.failure_reason
                self._marker(
                    rs.role,
                    item.failure_reason,
                    {"request_id": item.req_id, "rank": self.rank},
                )
        if record.unscheduled and not record.roles and item.failure_reason is None:
            rs = self._get_role_state(record, "prefill")
            rs.role_source = "unscheduled"
        self._finalize_record(record, finish_reason=item.finish_reason)

    def _finalize_record(
        self, record: RequestRecord, *, finish_reason: str | None
    ) -> None:
        if record.final:
            return
        record.final = True
        for role, rs in record.roles.items():
            for fs in rs.files.values():
                if fs.fh is not None:
                    try:
                        fs.fh.flush()
                        fs.fh.close()
                    except Exception:
                        pass
                    fs.fh = None
            if self.rank == 0:
                self._write_manifest(record, rs, finish_reason)
                try:
                    if os.path.exists(rs.pending_path):
                        os.unlink(rs.pending_path)
                except OSError:
                    pass
            else:
                self._write_partial_sidecar(record, rs)
        self._requests.pop(record.req_id, None)
        self.request_failures.pop(record.req_id, None)

    def _write_partial_sidecar(self, record: RequestRecord, rs: RoleState) -> None:
        partial_files: dict[str, Any] = {}
        for tag, fs in sorted(rs.files.items()):
            if not tag.startswith(f"partial.rank{self.rank}.") or fs.rows == 0:
                continue
            partial_files[tag] = {
                "path": fs.filename,
                "shape": [fs.rows, *(fs.tail_shape or ())],
                "dtype": fs.dtype,
                "sha256": fs.hasher.hexdigest(),
                "token_ranges": compress_ranges(fs.token_indices),
            }
        if not partial_files:
            return
        failure = (
            record.failure_reason
            or rs.failure_reason
            or self.request_failures.get(record.req_id)
        )
        payload = {
            "schema_version": 1,
            "request_id": record.req_id,
            "role": rs.role,
            "rank": self.rank,
            "tp_size": self.tp_size,
            "complete": failure is None,
            "status": "complete" if failure is None else _status_label(failure),
            "files": partial_files,
        }
        try:
            os.makedirs(rs.dir_path, exist_ok=True)
            path = os.path.join(rs.dir_path, f"partial_rank{self.rank}.json")
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, sort_keys=True, indent=2)
            os.replace(tmp, path)
        except OSError as exc:
            self._fail_global("DISK_FULL", f"sidecar write failed: {exc}", rs.role)

    def _write_manifest(
        self, record: RequestRecord, rs: RoleState, finish_reason: str | None
    ) -> None:
        failure = (
            record.failure_reason
            or rs.failure_reason
            or self.request_failures.get(record.req_id)
        )
        if self._global_failure is not None and failure is None:
            failure = (
                "FAILED_BUDGET"
                if self._global_failure == "BUDGET"
                else self._global_failure
            )
        if (
            failure is None
            and rs.processed_set
            and rs.top_k_rows == 0
        ):
            failure = "LOGITS_MISSING"
        normal_finish = finish_reason in ("stop", "length", "repetition")
        complete = failure is None and normal_finish
        status = (
            "complete"
            if complete
            else (_status_label(failure) if failure is not None else "incomplete")
        )

        files: dict[str, Any] = {}
        for tag, fs in sorted(rs.files.items()):
            if fs.rows == 0:
                continue
            files[tag] = {
                "path": fs.filename,
                "shape": [fs.rows, *(fs.tail_shape or ())],
                "dtype": fs.dtype,
                "sha256": fs.hasher.hexdigest(),
                "token_ranges": compress_ranges(fs.token_indices),
            }

        processed_ranges = [list(map(int, r)) for r in rs.processed_ranges]
        captured_ranges = [list(map(int, r)) for r in rs.captured_ranges]
        token_range = (
            [min(r[0] for r in processed_ranges), max(r[1] for r in processed_ranges)]
            if processed_ranges
            else [None, None]
        )
        dropped_ranges = compress_tagged_ranges(rs.dropped_items)

        sampled_indices = sorted(rs.sampled_tokens)
        output_token_ids = [rs.sampled_tokens[idx] for idx in sampled_indices]
        top_k_meta = None
        if rs.top_k_rows:
            v = files.get("logits.topk_values")
            i = files.get("logits.topk_ids")
            if v is not None and i is not None:
                top_k_meta = {
                    "k": int(self.config.top_k),
                    "unit": "logprob",
                    "rows": rs.top_k_rows,
                    "values_file": "logits.topk_values",
                    "ids_file": "logits.topk_ids",
                }

        partial_tags: dict[str, Any] = {}
        for full_tag, note in rs.partial_tags.items():
            prefix = f"partial.rank{self.rank}."
            if full_tag.startswith(prefix):
                base = full_tag[len(prefix):]
                partial_tags[base] = {
                    "ranks": list(range(self.tp_size)),
                    "reconcile": "sum_ranks",
                    "note": note,
                }
        proof_rel = f"../proof/rank{self.rank}.jsonl"
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "request_id": record.req_id,
            "role": rs.role,
            "role_source": rs.role_source,
            "model": self.model_name,
            "adapter": record.adapter,
            "token_index_range": token_range,
            "processed_ranges": processed_ranges,
            "captured_ranges": captured_ranges,
            "dropped_ranges": dropped_ranges,
            "prompt_token_ids": record.prompt_token_ids,
            "output_token_ids": output_token_ids,
            "output_token_indices": sampled_indices,
            "sampling_params": record.sampling_params,
            "chat_template_kwargs": record.chat_template_kwargs,
            "logprobs": top_k_meta,
            "top_k": int(self.config.top_k) if top_k_meta else None,
            "finish_reason": finish_reason,
            "timings": {
                "arrival_time": record.arrival_time,
                "first_step_time": rs.first_time,
                "last_step_time": rs.last_time,
                "steps": rs.steps,
            },
            "usage": {
                "prompt_tokens": (
                    len(record.prompt_token_ids)
                    if record.prompt_token_ids is not None
                    else None
                ),
                "completion_tokens": len(output_token_ids),
                "processed_tokens": len(rs.processed_set),
            },
            "capture_spec": {
                "policy": self.config.policy,
                "layers": (
                    "all" if self.config.layers is None else list(self.config.layers)
                ),
                "resolved_layers": (
                    list(range(self.num_layers))
                    if self.config.layers is None and self.num_layers is not None
                    else (
                        sorted(self.config.layers)
                        if self.config.layers is not None
                        else None
                    )
                ),
                "tags": sorted(self.config.tags),
                "top_k": self.config.top_k,
                "max_tokens_per_request": self.config.max_tokens_per_request,
                "disk_budget_bytes": self.config.disk_budget_bytes,
                "capture_partials": self.config.capture_partials,
                "role": self.config.role,
            },
            "capture_policy": self.config.policy,
            "files": files,
            "excluded_tags": [
                {"tag": e.tag, "reason": e.reason} for e in rs.excluded_tags
            ],
            "partial_tags": partial_tags,
            "unscheduled": record.unscheduled,
            "rank_proof": {
                "tp_size": self.tp_size,
                "rank": self.rank,
                "proof_file": proof_rel if self.tp_size > 1 else None,
                "replicated_tags": (
                    sorted(tag for tag in files if not tag.startswith("partial."))
                    if self.tp_size > 1
                    else []
                ),
            },
            "complete": complete,
            "status": status,
        }
        try:
            if failure is not None:
                self._marker(
                    rs.role,
                    failure,
                    {"request_id": record.req_id, "rank": self.rank},
                )
            os.makedirs(rs.dir_path, exist_ok=True)
            manifest_path = os.path.join(rs.dir_path, "manifest.json")
            tmp_path = manifest_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, sort_keys=True, indent=2)
            os.replace(tmp_path, manifest_path)
            self._append_index(manifest_path, manifest)
        except OSError as exc:
            self._fail_global("DISK_FULL", f"manifest write failed: {exc}", rs.role)

    def _append_index(self, manifest_path: str, manifest: dict[str, Any]) -> None:
        index_path = os.path.join(self.capture_dir, "index.jsonl")
        entry = {
            "request_id": manifest["request_id"],
            "role": manifest["role"],
            "manifest": os.path.relpath(manifest_path, self.capture_dir),
            "complete": manifest["complete"],
            "status": manifest["status"],
            "finish_reason": manifest["finish_reason"],
            "capture_policy": manifest["capture_policy"],
            "files": len(manifest["files"]),
        }
        line = json.dumps(entry, sort_keys=True) + "\n"
        os.makedirs(self.capture_dir, exist_ok=True)
        lock_path = os.path.join(self.capture_dir, ".index.lock")
        with open(lock_path, "a", encoding="utf-8") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                with open(index_path, "a", encoding="utf-8") as fh:
                    fh.write(line)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    # ------------------------------------------------------------------
    # Direct helpers used by tests / lightweight tooling
    # ------------------------------------------------------------------
    def write_json_marker(self, status: str, payload: dict[str, Any]) -> None:
        self._marker("prefill", status, payload)
