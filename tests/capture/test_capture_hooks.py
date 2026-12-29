# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os

import pytest
import torch
from torch import nn

from tests.capture.helpers import (
    HIDDEN,
    activate_runtime,
    emit_layer_tags,
    emit_logits_and_sampled,
    emit_model_tags,
    make_batch,
    make_config,
    make_new_request,
    make_runtime,
    make_sched_output,
    run_full_capture,
    run_rank_capture,
)
from vllm.capture.runtime import capture_emit
from vllm.capture.validate import validate_capture_dir


def _reference_forward(x: torch.Tensor) -> torch.Tensor:
    y = x * 1.5 + 0.25
    capture_emit("layers.0.attn_in", x, layer=0)
    return y * y + x


def test_hook_is_pure_clones_and_preserves_outputs(tmp_path) -> None:
    cfg = make_config(
        tmp_path, policy="T1", layers=[0], tags=["attn_in"],
        t1={"tail": 1, "head": 0, "max_output_tokens": 2},
    )
    x = torch.arange(6, dtype=torch.bfloat16).view(2, 3).clone()
    original = x.clone()
    torch.manual_seed(0)
    ref = _reference_forward(x.clone())

    rt, writer = make_runtime(cfg)
    new = make_new_request("req-pure", [1, 2], max_tokens=1)
    batch = make_batch(["req-pure"], [0], [2])
    with activate_runtime(rt):
        rt.begin_step(batch, make_sched_output([new]))
        out = _reference_forward(x)
        rt.capture_logits(torch.randn(1, 4))
        rt.record_sampled(
            type("S", (), {"sampled_token_ids": torch.tensor([[3]])})(),
            torch.tensor([1]),
        )
        # Mutate x in-place right after the hook; the emitted clone must keep
        # the values seen at hook time.
        x.add_(100)
        rt.end_step()
        rt.finish_request("req-pure", "stop")
    writer.close()

    assert torch.equal(out, ref), "capture hook changed model output"
    assert torch.equal(x - 100, original)
    manifest_path = (
        tmp_path
        / "capture"
        / "prefill"
        / "req-pure"
        / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    meta = manifest["files"]["layers.0.attn_in"]
    raw = (manifest_path.parent / meta["path"]).read_bytes()
    captured = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(
        torch.bfloat16
    ).view(tuple(meta["shape"]))
    # Prompt window keeps the last token (token_index 1) only.
    assert torch.equal(captured, original[1:2])


def test_purity_check_detects_mutating_capture_hook(tmp_path) -> None:
    cfg = make_config(
        tmp_path, policy="T1", layers=[0], tags=["attn_in"],
        t1={"tail": 1, "head": 0, "max_output_tokens": 2},
    )
    x = torch.arange(6, dtype=torch.bfloat16).view(2, 3).clone()
    ref = _reference_forward(x.clone())
    rt, writer = make_runtime(cfg)
    original_emit = rt.emit

    def mutating_emit(full_tag, tensor, **kwargs):
        if full_tag == "layers.0.attn_in":
            tensor.zero_()  # deliberate hook mutation through real capture path
        return original_emit(full_tag, tensor, **kwargs)

    rt.emit = mutating_emit
    new = make_new_request("req-mut", [1, 2], max_tokens=1)
    batch = make_batch(["req-mut"], [0], [2])
    with activate_runtime(rt):
        rt.begin_step(batch, make_sched_output([new]))
        out = _reference_forward(x.clone())
        rt.capture_logits(torch.randn(1, 4))
        rt.record_sampled(
            type("S", (), {"sampled_token_ids": torch.tensor([[3]])})(),
            torch.tensor([1]),
        )
        rt.end_step()
        rt.finish_request("req-mut", "stop")
    writer.close()
    assert not torch.equal(out, ref), "real capture hook mutation was not detected"
    with pytest.raises(AssertionError):
        assert torch.equal(out, ref), "mutating capture hook changed output"


def test_router_hook_installed_and_captured(tmp_path) -> None:
    class FakeRouter:
        def __init__(self) -> None:
            self.cb = None

        def set_router_capture_fn(self, fn) -> None:
            self.cb = fn

    class FakeExperts:
        def __init__(self) -> None:
            self.router = FakeRouter()

    class FakeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = FakeExperts()

    class FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = FakeMLP()

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([FakeBlock()])

    cfg = make_config(tmp_path, policy="T2", layers=[0], tags=["router"])
    model = FakeModel()
    rt, writer = make_runtime(cfg, num_layers=1)
    rt.install_model_hooks(model)
    router = model.layers[0].mlp.experts.router
    assert router.cb is not None

    with activate_runtime(rt):
        new = make_new_request("req-router", [1, 2], max_tokens=1)
        batch = make_batch(["req-router"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        router.cb(
            torch.ones(2, 2, dtype=torch.float32),
            torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        )
        emit_logits_and_sampled(rt, 1, [[3]])
        rt.end_step()
        rt.finish_request("req-router", "stop")
    writer.close()
    manifest_path = (
        tmp_path / "capture" / "prefill" / "req-router" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "layers.0.router.topk_ids" in manifest["files"]
    assert "layers.0.router.topk_weights" in manifest["files"]


def test_tp1_partial_flag_treated_complete(tmp_path) -> None:
    cfg = make_config(tmp_path, policy="T2", layers=[0], tags=["attn_out"])
    rt, writer = make_runtime(cfg, tp_size=1, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-part", [1, 2], max_tokens=1)
        batch = make_batch(["req-part"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        emit_layer_tags(rt, 0, 2, partial_attn=True)
        emit_logits_and_sampled(rt, 1, [[3]])
        rt.end_step()
        rt.finish_request("req-part", "stop")
    writer.close()
    manifest = json.loads(
        (
            tmp_path / "capture" / "prefill" / "req-part" / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert "layers.0.attn_out" in manifest["files"]


def test_tp2_partial_excluded_with_marker(tmp_path) -> None:
    cfg = make_config(tmp_path, policy="T2", layers=[0], tags=["attn_out"])
    rt, writer = make_runtime(cfg, rank=0, tp_size=2, num_layers=1)
    with activate_runtime(rt):
        new = make_new_request("req-tp2", [1, 2], max_tokens=1)
        batch = make_batch(["req-tp2"], [0], [2])
        rt.begin_step(batch, make_sched_output([new]))
        emit_layer_tags(rt, 0, 2, partial_attn=True)
        emit_logits_and_sampled(rt, 1, [[3]])
        rt.end_step()
        rt.finish_request("req-tp2", "stop")
    writer.close()
    manifest = json.loads(
        (
            tmp_path / "capture" / "prefill" / "req-tp2" / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert "layers.0.attn_out" not in manifest["files"]
    exclusions = {e["tag"]: e["reason"] for e in manifest["excluded_tags"]}
    assert "partial" in exclusions["layers.0.attn_out"]


def test_tp_rank_proof_equal_passes(tmp_path) -> None:
    capture_dir = run_rank_capture(tmp_path, rank=0)
    run_rank_capture(tmp_path, rank=1)
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    manifest = json.loads(
        (
            tmp_path
            / "capture"
            / "prefill"
            / "req-tp"
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["rank_proof"]["tp_size"] == 2
    assert (tmp_path / "capture" / "prefill" / "proof" / "rank0.jsonl").is_file()
    assert (tmp_path / "capture" / "prefill" / "proof" / "rank1.jsonl").is_file()


def test_tp_rank_proof_mismatch_fails(tmp_path) -> None:
    capture_dir = run_rank_capture(tmp_path, rank=0)
    run_rank_capture(tmp_path, rank=1, mutate_values=True)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any("proof differs" in err for err in report.errors)


def test_missing_tp_rank_proof_fails(tmp_path) -> None:
    capture_dir = run_rank_capture(tmp_path, rank=0)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any("missing TP proof" in err for err in report.errors)


def test_tp2_capture_partials_writes_all_ranks_and_sidecar(tmp_path) -> None:
    cfg = make_config(tmp_path, capture_partials=True)
    capture_dir = run_rank_capture(tmp_path, rank=0, config=cfg)
    run_rank_capture(tmp_path, rank=1, config=cfg)
    report = validate_capture_dir(capture_dir)
    assert report.ok, report.errors
    manifest_path = (
        tmp_path / "capture" / "prefill" / "req-tp" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "layers.0.attn_out" in manifest["partial_tags"]
    assert "partial.rank0.layers.0.attn_out" in manifest["files"]
    assert "partial.rank0.layers.0.mlp_out" in manifest["files"]
    sidecar = json.loads(
        (manifest_path.parent / "partial_rank1.json").read_text(encoding="utf-8")
    )
    assert sidecar["complete"] is True
    assert sidecar["rank"] == 1
    assert "partial.rank1.layers.0.attn_out" in sidecar["files"]
    assert "partial.rank1.layers.0.mlp_out" in sidecar["files"]


def test_gate_fails_when_partial_rank_sidecar_or_file_missing(tmp_path) -> None:
    cfg = make_config(tmp_path, capture_partials=True)
    capture_dir = run_rank_capture(tmp_path, rank=0, config=cfg)
    run_rank_capture(tmp_path, rank=1, config=cfg)
    assert validate_capture_dir(capture_dir).ok
    req_dir = tmp_path / "capture" / "prefill" / "req-tp"
    sidecar_path = req_dir / "partial_rank1.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    rank1_file = req_dir / sidecar["files"]["partial.rank1.layers.0.attn_out"]["path"]
    raw = bytearray(rank1_file.read_bytes())
    raw[0] ^= 0xFF
    rank1_file.write_bytes(raw)
    report = validate_capture_dir(capture_dir)
    assert not report.ok
    assert any("sha256 mismatch" in err for err in report.errors)
    sidecar_path.unlink()
    report2 = validate_capture_dir(capture_dir)
    assert not report2.ok
    assert any("partial sidecar" in err for err in report2.errors)


def test_capture_partials_false_still_excludes_with_marker(tmp_path) -> None:
    cfg = make_config(tmp_path, capture_partials=False)
    capture_dir = run_rank_capture(tmp_path, rank=0, config=cfg)
    run_rank_capture(tmp_path, rank=1, config=cfg)
    manifest = json.loads(
        (tmp_path / "capture" / "prefill" / "req-tp" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["partial_tags"] == {}
    exclusions = {e["tag"]: e["reason"] for e in manifest["excluded_tags"]}
    assert "partial" in exclusions["layers.0.attn_out"]
    assert not list(
        (tmp_path / "capture" / "prefill" / "req-tp").glob("partial_rank*.json")
    )
