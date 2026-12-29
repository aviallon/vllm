# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.capture.helpers import (
    activate_runtime,
    emit_logits_and_sampled,
    emit_model_tags,
    make_batch,
    make_config,
    make_logits,
    make_new_request,
    make_runtime,
    make_sched_output,
    run_full_capture,
)
from vllm.capture.runtime import (
    CaptureRuntime,
    capture_emit,
    capture_finish_requests,
)
from vllm.capture.validate import validate_capture_dir
from vllm.capture.writer import AsyncCaptureWriter, RegisterRequest


def _read_manifest(capture_dir: str, role: str, req_id: str) -> dict:
    path = Path(capture_dir) / role / req_id / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_full_capture_roundtrip_and_validate(tmp_path) -> None:
    prompt = (1, 2)
    capture_dir = run_full_capture(
        tmp_path,
        prompt_ids=prompt,
        output_ids=(5, 6),
        layers=(0, 1),
    )
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    assert report.requests == 1
    assert report.manifests == 2  # prefill (prompt) + decode (generated token)
    assert report.tokens == 3  # prompt_len + output_len - 1

    pre = _read_manifest(capture_dir, "prefill", "req-1")
    dec = _read_manifest(capture_dir, "decode", "req-1")
    assert pre["complete"] is True and dec["complete"] is True
    assert pre["prompt_token_ids"] == list(prompt)
    assert pre["chat_template_kwargs"] == {"enable_thinking": False}
    assert pre["sampling_params"]["temperature"] == 0.0
    assert pre["finish_reason"] == "stop"
    assert pre["captured_ranges"] == [[0, 2]]
    assert dec["captured_ranges"] == [[2, 3]]
    assert pre["token_index_range"] == [0, 2]
    assert dec["token_index_range"] == [2, 3]
    assert pre["output_token_indices"] == [2]
    assert dec["output_token_indices"] == [3]
    assert pre["output_token_ids"] == [5]
    assert dec["output_token_ids"] == [6]
    assert pre["top_k"] == 4
    assert pre["logprobs"]["k"] == 4
    expected_tags = {
        "embed_out",
        "multi_hidden",
        "sample_hidden_states",
        "layers.0.multi_hidden",
        "layers.0.attn_in",
        "layers.0.attn_out",
        "layers.0.mlp_in",
        "layers.0.mlp_out",
        "layers.0.attn_hc.injection",
        "layers.0.mlp_hc.injection",
        "layers.0.attn_hc.lowrank",
        "layers.0.mlp_hc.lowrank",
        "layers.0.router.topk_ids",
        "layers.0.router.topk_weights",
        "layers.1.multi_hidden",
        "layers.1.attn_in",
        "logits.topk_values",
        "logits.topk_ids",
    }
    assert expected_tags <= set(pre["files"])
    # Byte sizes and shapes follow the declared formula.
    for tag, meta in pre["files"].items():
        path = Path(capture_dir) / "prefill" / "req-1" / meta["path"]
        assert path.is_file()
        assert path.stat().st_size == (
            meta["shape"][0]
            * (meta["shape"][1] if len(meta["shape"]) > 1 else 1)
            * {"bfloat16_le": 2, "float32_le": 4, "int32_le": 4}[meta["dtype"]]
        ), tag
    index_lines = (
        Path(capture_dir) / "index.jsonl"
    ).read_text(encoding="utf-8").strip().splitlines()
    assert len(index_lines) == 2


def test_pd_separate_runtimes_join(tmp_path) -> None:
    capture_dir = run_full_capture(
        tmp_path,
        prompt_ids=(1, 2),
        output_ids=(5, 6),
        layers=(0, 1),
        decode_separate_runtime=True,
    )
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    assert report.manifests == 2
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    dec = _read_manifest(capture_dir, "decode", "req-1")
    assert pre["role"] == "prefill" and dec["role"] == "decode"
    assert pre["role_source"] == "env" and dec["role_source"] == "env"
    assert pre["captured_ranges"] == [[0, 2]]
    assert dec["captured_ranges"] == [[2, 3]]


def test_t1_window_with_explicit_drops(tmp_path) -> None:
    cfg = make_config(
        tmp_path,
        policy="T1",
        layers=[0],
        tags=["multi_hidden", "sample_hidden_states", "mlp_in"],
        t1={"tail": 2, "head": 0, "max_output_tokens": 1},
    )
    capture_dir = run_full_capture(
        tmp_path,
        config=cfg,
        prompt_ids=tuple(range(10)),
        output_ids=(5, 6),
        layers=(0,),
    )
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    dec = _read_manifest(capture_dir, "decode", "req-1")
    assert pre["captured_ranges"] == [[8, 10]]
    assert pre["dropped_ranges"] == [
        {"range": [0, 8], "reason": "policy_T1_window"}
    ]
    assert dec["captured_ranges"] == [[10, 11]]
    assert dec["dropped_ranges"] == []
    assert "layers.0.multi_hidden" in pre["files"]
    assert "layers.0.attn_out" not in pre["files"]


def test_t0_metadata_only(tmp_path) -> None:
    cfg = make_config(tmp_path, policy="T0", tags=[], layers=[0])
    capture_dir = run_full_capture(
        tmp_path,
        config=cfg,
        prompt_ids=(1, 2),
        output_ids=(5, 6),
        layers=(0,),
    )
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    assert pre["capture_policy"] == "T0"
    assert pre["captured_ranges"] == []
    assert pre["dropped_ranges"] == []
    assert pre["complete"] is True
    assert set(pre["files"]) == {"logits.topk_values", "logits.topk_ids"}
    assert pre["logprobs"] is not None


def test_disk_budget_exceeded_marks_failed_without_silent_truncation(
    tmp_path,
) -> None:
    cfg = make_config(tmp_path, disk_budget_bytes=100)
    capture_dir = run_full_capture(tmp_path, config=cfg)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    errors = "\n".join(report.errors)
    assert "FAILED_BUDGET" in errors or "complete is not true" in errors
    assert (
        Path(capture_dir) / "FAILED_BUDGET.rank0.json"
    ).is_file() or (Path(capture_dir) / "prefill" / "FAILED_BUDGET.json").is_file()
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    assert pre["complete"] is False
    assert pre["status"] == "FAILED_BUDGET"
    assert "complete" in pre and pre["complete"] is not True


def test_t2_context_too_large_failed_budget(tmp_path) -> None:
    cfg = make_config(tmp_path, max_tokens_per_request=2)
    capture_dir = run_full_capture(
        tmp_path, config=cfg, prompt_ids=(1, 2, 3), output_ids=(5, 6)
    )
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    assert pre["complete"] is False
    assert pre["status"] == "FAILED_BUDGET"
    assert (Path(capture_dir) / "FAILED_BUDGET.rank0.json").is_file()


def test_gate_fails_on_skipped_layer(tmp_path) -> None:
    capture_dir = run_full_capture(tmp_path, omit_layer=1)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any("layers.1." in err and "missing" in err for err in report.errors)


def test_gate_fails_on_skipped_position_hole(tmp_path) -> None:
    capture_dir = run_full_capture(tmp_path)
    manifest_path = Path(capture_dir) / "prefill" / "req-1" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Simulate a dropped/omitted token position with no explicit marker.
    manifest["captured_ranges"] = [[0, 1]]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any(
        "captured_ranges + dropped_ranges" in err or "token_ranges cover" in err
        for err in report.errors
    )


def test_gate_fails_when_hooks_removed(tmp_path) -> None:
    capture_dir = run_full_capture(tmp_path, omit_emits=True)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any("missing" in err for err in report.errors)
    assert any("logprobs/top-k metadata missing" in err for err in report.errors)


def test_writer_backpressure_marks_failed(tmp_path) -> None:
    cfg = make_config(tmp_path, max_queue_items=2, tags=["mlp_in"], layers=[0])
    writer = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )
    rt, _ = make_runtime(cfg, writer=writer)
    import threading

    with activate_runtime(rt):
        new = make_new_request("req-bp", [1, 2], max_tokens=1)
        batch = make_batch(["req-bp"], [0], [2])
        # RegisterRequest + StepEvent fill the 2-slot queue.
        rt.begin_step(batch, make_sched_output([new]))
        # This tensor cannot enter the queue -> request marked BACKPRESSURE.
        capture_emit("layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0)
        writer._thread = threading.Thread(target=writer._run, daemon=True)
        writer._thread.start()
        writer.flush()
        rt.finish_request("req-bp", "stop")
        writer.flush()
        rt.end_step()
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-bp")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_BACKPRESSURE"
    assert (
        Path(cfg.capture_dir) / "prefill" / "FAILED_BACKPRESSURE.json"
    ).is_file()
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_writer_disk_full_enospc_marker(tmp_path, monkeypatch) -> None:
    cfg = make_config(tmp_path, tags=["mlp_in"], layers=[0])
    real_open = open
    import builtins
    import errno

    def fake_open(path, *args, **kwargs):
        if str(path).endswith(".bf16") and "/prefill/" in str(path):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    capture_dir = run_full_capture(tmp_path, config=cfg, layers=(0,))
    monkeypatch.undo()
    manifest = _read_manifest(capture_dir, "prefill", "req-1")
    assert manifest["complete"] is False
    assert manifest["status"] in ("FAILED_DISK_FULL", "FAILED_IO_ERROR")
    assert any(
        Path(capture_dir).glob("**/FAILED_DISK_FULL.json")
    ) or any(Path(capture_dir).glob("**/FAILED_IO_ERROR.json"))
    assert not validate_capture_dir(capture_dir).ok


def test_writer_crash_marker_and_pending_detection(tmp_path) -> None:
    cfg = make_config(tmp_path, tags=["mlp_in"], layers=[0])
    writer = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )

    def boom(item):
        raise RuntimeError("writer crash")

    writer._handle = boom
    import threading

    writer._thread = threading.Thread(target=writer._run, daemon=True)
    writer._thread.start()
    assert writer.put_nowait(
        RegisterRequest("req-crash", [1], None, None, None, 0.0)
    )
    writer._thread.join(2.0)
    assert not writer._thread.is_alive()
    assert (Path(cfg.capture_dir) / "WRITER_CRASH.rank0.json").is_file()

    # A request directory left with .pending and no manifest is detected too.
    pending_dir = Path(cfg.capture_dir) / "prefill" / "req-pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    (pending_dir / ".pending").write_text("{}", encoding="utf-8")
    report = validate_capture_dir(cfg.capture_dir)
    assert not report.ok
    assert any("pending" in err or "no manifest" in err for err in report.errors)


def test_manifest_required_fields_and_sha(tmp_path) -> None:
    capture_dir = run_full_capture(tmp_path)
    manifest = _read_manifest(capture_dir, "prefill", "req-1")
    for key in (
        "request_id",
        "role",
        "model",
        "adapter",
        "prompt_token_ids",
        "output_token_ids",
        "sampling_params",
        "chat_template_kwargs",
        "logprobs",
        "top_k",
        "finish_reason",
        "timings",
        "usage",
        "capture_spec",
        "files",
        "capture_policy",
        "dropped_ranges",
        "complete",
    ):
        assert key in manifest
    assert manifest["capture_spec"]["policy"] == "T2"
    assert manifest["usage"]["prompt_tokens"] == 2


def test_adapter_is_recorded_in_manifest(tmp_path) -> None:
    capture_dir = run_full_capture(
        tmp_path, adapter="qwen4-35b-a3b-uncensored", layers=(0, 1)
    )
    pre = _read_manifest(capture_dir, "prefill", "req-1")
    assert pre["adapter"]["name"] == "qwen4-35b-a3b-uncensored"
    assert pre["adapter"]["id"] == 1
    assert validate_capture_dir(capture_dir).ok


def test_logits_shape_mismatch_marks_failed(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-logits", [1, 2], max_tokens=1)
        batch = make_batch(["req-logits"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        emit_model_tags(rt, 2)
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        # Expected logits rows = 1 (one request); provide a padded/mismatched 3.
        rt.capture_logits(torch.randn(3, 16))
        rt.end_step()
        rt.finish_request("req-logits", "stop")
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-logits")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_LOGITS_MISMATCH"
    assert (Path(cfg.capture_dir) / "FAILED_LOGITS_MISMATCH.rank0.json").is_file()
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_missing_logits_marks_failed(tmp_path) -> None:
    cfg = make_config(tmp_path)
    capture_dir = run_full_capture(tmp_path, config=cfg, include_logits=False)
    manifest = _read_manifest(capture_dir, "prefill", "req-1")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_LOGITS_MISSING"
    assert (Path(capture_dir) / "FAILED_LOGITS_MISSING.rank0.json").is_file()
    assert not validate_capture_dir(capture_dir).ok


def test_row_count_mismatch_marks_failed(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-row", [1, 2], max_tokens=1)
        batch = make_batch(["req-row"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        # Padded/wrong row count (3) is refused, never silently sliced.
        capture_emit(
            "layers.0.mlp_in", torch.ones(3, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(make_logits(1))
        rt.end_step()
        rt.finish_request("req-row", "stop")
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-row")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_ROW_MISMATCH"
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_t0_unscheduled_finished_request_recorded(tmp_path) -> None:
    cfg = make_config(tmp_path, policy="T0", tags=[], layers=[])
    rt, writer = make_runtime(cfg, num_layers=0)
    meta = {
        "request_id": "ignored-1",
        "prompt_token_ids": [1, 2, 3],
        "prompt_len": 3,
        "sampling_params": SimpleNamespace(temperature=0.0, max_tokens=4),
        "lora_request": None,
        "chat_template_kwargs": {"enable_thinking": False},
        "arrival_time": 42.0,
        "finish_reason": "length",
    }
    with activate_runtime(rt):
        capture_finish_requests(
            {"ignored-1"}, {"ignored-1": "length"}, [meta]
        )
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "ignored-1")
    assert manifest["unscheduled"] is True
    assert manifest["complete"] is True
    assert manifest["prompt_token_ids"] == [1, 2, 3]
    assert manifest["sampling_params"]["max_tokens"] == 4
    assert manifest["files"] == {}
    report = validate_capture_dir(cfg.capture_dir)
    assert report.ok, report.errors


def test_pinned_cpu_alloc_requests_pin_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        calls.append(dict(kwargs))
        kwargs = dict(kwargs)
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", fake_empty)
    out = CaptureRuntime._alloc_cpu((2, 3), torch.bfloat16)
    assert out.shape == (2, 3)
    assert calls and calls[0].get("pin_memory") is True


def test_writer_flush_is_bounded(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_config(tmp_path, tags=["mlp_in"], layers=[0])
    writer = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )
    assert writer.put_nowait(
        RegisterRequest("req-flush", [1], None, None, None, 0.0)
    )
    with pytest.raises(RuntimeError, match="not running"):
        writer.flush(0.01)

    writer2 = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )

    def slow_handle(item):
        time.sleep(0.2)

    writer2._handle = slow_handle
    import threading

    writer2._thread = threading.Thread(target=writer2._run, daemon=True)
    writer2._thread.start()
    assert writer2.put_nowait(
        RegisterRequest("req-flush2", [1], None, None, None, 0.0)
    )
    with pytest.raises(TimeoutError, match="timed out"):
        writer2.flush(0.02)
    writer2.flush(1.0)
    writer2.close()


def test_requests_purged_after_finalize(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-purge", [1, 2], max_tokens=1)
        batch = make_batch(["req-purge"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        emit_model_tags(rt, 2)
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(make_logits(1))
        rt.record_sampled(
            SimpleNamespace(sampled_token_ids=torch.tensor([[5]])),
            torch.tensor([1]),
        )
        rt.end_step()
        rt.finish_request("req-purge", "stop")
    assert "req-purge" not in rt._requests
    writer.flush(2.0)
    assert "req-purge" not in writer._requests
    assert "req-purge" not in writer.request_failures
    writer.close()


def test_missing_cu_num_logits_metadata_fails_loud(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-meta", [1, 2], max_tokens=1)
        batch = make_batch(["req-meta"], [0], [2])
        batch.cu_num_logits_np = None
        rt.begin_step(batch, make_sched_output([new]))
        rt.end_step()
        rt.finish_request("req-meta", "stop")
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-meta")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_LOGITS_METADATA_MISSING"
    assert (
        Path(cfg.capture_dir) / "FAILED_LOGITS_METADATA_MISSING.rank0.json"
    ).is_file()
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_overlap_duplicate_token_fails(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-overlap", [1, 2], max_tokens=2)
        batch1 = make_batch(["req-overlap"], [0], [2])
        rt.begin_step(batch1, make_sched_output([new]))
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(make_logits(1))
        rt.end_step()
        # Preemption re-schedules token 0 -> duplicate processed index.
        batch2 = make_batch(["req-overlap"], [0], [1])
        rt.begin_step(batch2, make_sched_output([]))
        rt.capture_logits(make_logits(1))
        rt.end_step()
        rt.finish_request("req-overlap", "stop")
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-overlap")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_OVERLAP"
    assert (Path(cfg.capture_dir) / "prefill" / "FAILED_OVERLAP.json").is_file()
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_spec_decode_multiple_sampled_tokens_unsupported(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-spec", [1, 2], max_tokens=2)
        batch = make_batch(["req-spec"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(make_logits(1))
        rt.record_sampled(
            SimpleNamespace(sampled_token_ids=torch.tensor([[5, 6]])),
            torch.tensor([2]),
        )
        rt.end_step()
        rt.finish_request("req-spec", "stop")
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-spec")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_SPEC_DECODE_UNSUPPORTED"
    assert (
        Path(cfg.capture_dir) / "prefill" / "FAILED_SPEC_DECODE_UNSUPPORTED.json"
    ).is_file()
    assert not validate_capture_dir(cfg.capture_dir).ok


def test_queue_byte_budget_triggers_backpressure(tmp_path) -> None:
    cfg = make_config(
        tmp_path,
        layers=[0],
        tags=["mlp_in"],
        max_queue_items=100,
        max_queue_bytes=64,
    )
    writer = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )
    rt, _ = make_runtime(cfg, writer=writer)
    import threading

    with activate_runtime(rt):
        new = make_new_request("req-bytes", list(range(8)), max_tokens=1)
        batch = make_batch(["req-bytes"], [0], [8])
        rt.begin_step(batch, make_sched_output([new]))
        # 8 x 8 bf16 = 128 bytes > 64 byte queue budget -> refused.
        capture_emit(
            "layers.0.mlp_in", torch.ones(8, 8, dtype=torch.bfloat16), layer=0
        )
        writer._thread = threading.Thread(target=writer._run, daemon=True)
        writer._thread.start()
        writer.flush(2.0)
        rt.finish_request("req-bytes", "stop")
        writer.flush(2.0)
        rt.end_step()
    writer.close()
    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-bytes")
    assert manifest["complete"] is False
    assert manifest["status"] == "FAILED_BACKPRESSURE"
    assert (
        Path(cfg.capture_dir) / "prefill" / "FAILED_BACKPRESSURE.json"
    ).is_file()


def test_close_does_not_block_on_full_queue(tmp_path) -> None:
    import threading

    cfg = make_config(tmp_path, tags=["mlp_in"], layers=[0], max_queue_items=1)
    writer = AsyncCaptureWriter(
        cfg, rank=0, tp_size=1, model_name="mock", num_layers=1, start_thread=False
    )
    started = threading.Event()
    release = threading.Event()

    def slow_handle(item):
        started.set()
        release.wait(2.0)

    writer._handle = slow_handle
    writer._thread = threading.Thread(target=writer._run, daemon=True)
    writer._thread.start()
    assert writer.put_nowait(
        RegisterRequest("req-close-1", [1], None, None, None, 0.0)
    )
    assert started.wait(1.0)
    assert writer.put_nowait(
        RegisterRequest("req-close-2", [1], None, None, None, 0.0)
    )
    t0 = time.monotonic()
    writer.close(timeout=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    release.set()
    writer._thread.join(2.0)


def test_finish_reason_string_mapping() -> None:
    from vllm.v1.request import Request, RequestStatus

    req = Request.__new__(Request)
    cases = {
        RequestStatus.FINISHED_STOPPED: "stop",
        RequestStatus.FINISHED_LENGTH_CAPPED: "length",
        RequestStatus.FINISHED_IGNORED: "length",
        RequestStatus.FINISHED_ABORTED: "abort",
        RequestStatus.FINISHED_ERROR: "error",
        RequestStatus.FINISHED_REPETITION: "repetition",
        RequestStatus.WAITING: "abort",
    }
    for status, expected in cases.items():
        req.status = status
        assert req.get_finished_reason_string() == expected


def test_chunked_prefill_without_intermediate_logits_completes(tmp_path) -> None:
    cfg = make_config(tmp_path, layers=[0], tags=["mlp_in"])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-chunked", [1, 2, 3, 4, 5], max_tokens=2)
        rt.begin_step(
            make_batch(["req-chunked"], [0], [2], logits_per_req=[0]),
            make_sched_output([new]),
        )
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(torch.zeros(0, 16))  # non-final chunk, no logits rows
        rt.end_step()

        rt.begin_step(
            make_batch(["req-chunked"], [2], [2], logits_per_req=[0]),
            make_sched_output([]),
        )
        capture_emit(
            "layers.0.mlp_in", torch.ones(2, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(torch.zeros(0, 16))  # still non-final
        rt.end_step()

        rt.begin_step(
            make_batch(["req-chunked"], [4], [1], logits_per_req=[1]),
            make_sched_output([]),
        )
        capture_emit(
            "layers.0.mlp_in", torch.ones(1, 8, dtype=torch.bfloat16), layer=0
        )
        rt.capture_logits(make_logits(1))
        rt.record_sampled(
            SimpleNamespace(sampled_token_ids=torch.tensor([[5]])),
            torch.tensor([1]),
        )
        rt.end_step()
        rt.finish_request("req-chunked", "stop")
    writer.close()

    manifest = _read_manifest(cfg.capture_dir, "prefill", "req-chunked")
    assert manifest["complete"] is True
    assert manifest["status"] == "complete"
    assert manifest["processed_ranges"] == [[0, 5]]
    assert manifest["files"]["layers.0.mlp_in"]["token_ranges"] == [[0, 5]]
    assert not list(Path(cfg.capture_dir).rglob("FAILED_LOGITS_MISSING*.json"))
    report = validate_capture_dir(cfg.capture_dir)
    assert report.ok, report.errors
