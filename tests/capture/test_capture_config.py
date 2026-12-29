# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from vllm.capture.config import (
    CaptureConfig,
    assert_capture_eager,
    capture_config_from_env,
    parse_capture_spec,
    validate_capture_startup,
)


def test_env_disabled_without_capture_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_CAPTURE_DIR", raising=False)
    monkeypatch.delenv("VLLM_CAPTURE_SPEC", raising=False)
    assert capture_config_from_env() is None
    assert validate_capture_startup(SimpleNamespace()) is None


def test_env_spec_parsing_and_role(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    spec = {
        "policy": "T1",
        "layers": [0, 3],
        "tags": ["multi_hidden", "router"],
        "top_k": 7,
        "disk_budget_bytes": 4096,
        "t1": {"tail": 12, "head": 2, "max_output_tokens": 33},
        "filter": {"request_ids": ["abc"], "adapter": "lora-x"},
    }
    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    monkeypatch.setenv("VLLM_CAPTURE_SPEC", json.dumps(spec))
    monkeypatch.setenv("VLLM_CAPTURE_ROLE", "decode")
    cfg = capture_config_from_env()
    assert cfg is not None
    assert cfg.policy == "T1"
    assert cfg.layers == (0, 3)
    assert cfg.tags == frozenset({"multi_hidden", "router"})
    assert cfg.top_k == 7
    assert cfg.disk_budget_bytes == 4096
    assert cfg.t1_tail == 12 and cfg.t1_head == 2 and cfg.t1_max_output_tokens == 33
    assert cfg.role == "decode"
    assert cfg.matches_request("abc", "lora-x")
    assert not cfg.matches_request("other", "lora-x")
    assert not cfg.matches_request("abc", "other")


def test_spec_file_path(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({"policy": "T0"}), encoding="utf-8")
    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    monkeypatch.setenv("VLLM_CAPTURE_SPEC", str(spec_path))
    cfg = capture_config_from_env()
    assert cfg is not None and cfg.policy == "T0"
    assert cfg.tags == frozenset()
    assert cfg.layers == ()


def test_policy_token_selection() -> None:
    t0 = parse_capture_spec({"policy": "T0"}, "/tmp/c")
    assert t0.token_policy(0, 10) == (False, None, None)

    t2 = parse_capture_spec({"policy": "T2", "max_tokens_per_request": 4}, "/tmp/c")
    assert t2.token_policy(3, 10) == (True, None, None)
    assert t2.token_policy(4, 10) == (False, None, "FAILED_BUDGET")

    t1 = parse_capture_spec(
        {"policy": "T1", "t1": {"tail": 2, "head": 1, "max_output_tokens": 2}},
        "/tmp/c",
    )
    assert t1.token_policy(0, 10) == (True, None, None)
    assert t1.token_policy(5, 10) == (False, "policy_T1_window", None)
    assert t1.token_policy(8, 10) == (True, None, None)
    assert t1.token_policy(10, 10) == (True, None, None)
    assert t1.token_policy(12, 10) == (False, "policy_T1_window", None)

    explicit = parse_capture_spec(
        {"policy": "T1", "keep_ranges": [[3, 5]]}, "/tmp/c"
    )
    assert explicit.token_policy(3, 100)[0]
    assert explicit.token_policy(4, 100)[0]
    assert explicit.in_keep_ranges(5) is False


def test_invalid_specs_rejected() -> None:
    with pytest.raises(ValueError):
        parse_capture_spec({"policy": "T9"}, "/tmp/c")
    with pytest.raises(ValueError):
        parse_capture_spec({"policy": "T2", "tags": ["nope"]}, "/tmp/c")
    with pytest.raises(ValueError):
        parse_capture_spec({"policy": "T2", "top_k": 0}, "/tmp/c")
    with pytest.raises(ValueError):
        parse_capture_spec({"policy": "T2", "keep_ranges": [[5, 2]]}, "/tmp/c")


def _cfg(
    *,
    enforce_eager: bool = False,
    cudagraph: str = "NONE",
    compile_mode: str = "NONE",
    prefix_caching: bool = False,
    speculative: object = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(name=cudagraph),
            mode=SimpleNamespace(name=compile_mode),
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        speculative_config=speculative,
        parallel_config=SimpleNamespace(enable_batch_sharded_sampling=False),
    )


def test_cudagraph_guard_rejects_active_graphs(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    monkeypatch.delenv("VLLM_CAPTURE_SPEC", raising=False)
    with pytest.raises(RuntimeError, match="graphs or torch.compile are active"):
        validate_capture_startup(_cfg(cudagraph="FULL_DECODE_ONLY"))
    with pytest.raises(RuntimeError, match="resolved cudagraph_mode"):
        assert_capture_eager(SimpleNamespace(name="FULL_DECODE_ONLY"))
    # Mutation: cudagraph_mode NONE with torch.compile still active is refused.
    with pytest.raises(RuntimeError, match="torch.compile are active"):
        validate_capture_startup(_cfg(compile_mode="VLLM_COMPILE"))
    assert validate_capture_startup(_cfg(enforce_eager=True)) is not None
    assert validate_capture_startup(_cfg()) is not None
    assert_capture_eager(SimpleNamespace(name="NONE"))


def test_prefix_caching_guard_rejects_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    with pytest.raises(RuntimeError, match="prefix caching is enabled"):
        validate_capture_startup(_cfg(enforce_eager=True, prefix_caching=True))
    assert validate_capture_startup(_cfg(enforce_eager=True)) is not None


def test_speculative_guard_rejects_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_CAPTURE_DIR", str(tmp_path / "cap"))
    with pytest.raises(RuntimeError, match="speculative decoding/MTP"):
        validate_capture_startup(
            _cfg(enforce_eager=True, speculative=SimpleNamespace(method="mtp"))
        )


def test_capture_off_has_no_cudagraph_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_CAPTURE_DIR", raising=False)
    assert validate_capture_startup(_cfg(cudagraph="FULL_DECODE_ONLY")) is None
    assert_capture_eager(SimpleNamespace(name="FULL_DECODE_ONLY"))


def test_synthetic_warmup_requests_are_ignored(tmp_path) -> None:
    from tests.capture.helpers import (
        activate_runtime,
        make_batch,
        make_config,
        make_new_request,
        make_runtime,
        make_sched_output,
    )

    cfg = make_config(tmp_path, tags=["mlp_in"], layers=[0])
    rt, writer = make_runtime(cfg, num_layers=1)
    with activate_runtime(rt):
        for req_id in ("_warmup_0_", "_context_warmup_0_", "_v2_mixed_warmup_decode_"):
            new = make_new_request(req_id, [1, 2], max_tokens=1)
            batch = make_batch([req_id], [0], [2])
            rt.begin_step(batch, make_sched_output([new]))
            assert rt._step is None
            rt.end_step()
        rt.finish_request("_warmup_0_", "stop")
    writer.close()
    assert not (tmp_path / "capture" / "prefill").exists() or not any(
        (tmp_path / "capture" / "prefill").rglob("manifest.json")
    )


def test_request_keep_ranges_override_t1_window() -> None:
    cfg = parse_capture_spec(
        {
            "policy": "T1",
            "t1": {"tail": 0, "head": 0, "max_output_tokens": 0},
            "request_keep_ranges": {"req-.*": [[3, 5], [7, 8]]},
        },
        "/tmp/c",
    )
    assert cfg.keep_ranges_for("req-abc") == ((3, 5), (7, 8))
    assert cfg.keep_ranges_for("other") == ()
