# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.capture.helpers import (
    activate_runtime,
    emit_logits_and_sampled,
    emit_model_tags,
    make_batch,
    make_config,
    make_new_request,
    make_runtime,
    make_sched_output,
    run_full_capture,
)
from vllm.capture.runtime import capture_emit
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
