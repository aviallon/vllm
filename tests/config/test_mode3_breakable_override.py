# SPDX-License-Identifier: Apache-2.0
"""Why ``-cc '{"mode": 3}'`` reaches the engine as ``CompilationMode.NONE`` on
DeepSeek-V4.1.

The user's mode is not lost while parsing arguments and not forced by the model or
its quant config: it is overwritten in ``VllmConfig.__post_init__`` by
``_maybe_enable_breakable_cudagraph()`` (vllm/config/vllm.py:847), which opts every
architecture in ``default_breakable_cudagraph_architectures()`` into *breakable*
CUDA graphs by exporting ``VLLM_USE_BREAKABLE_CUDAGRAPH=1`` and dropping
torch.compile. On ROCm that set is exactly ``{"DeepseekV41ForCausalLM"}``.

Runs with no GPU and no model weights. The architecture is registered to a
stand-in class: ``ModelConfig`` inspects the real one (device-property queries), and
the override under test reads nothing but the architecture *name*.
"""

import json
import logging
import os
import pathlib
from contextlib import contextmanager

import pytest
import torch
from torch import nn

if not torch.cuda.is_available():
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

from vllm.config import (  # noqa: E402
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
)
from vllm.config.vllm import (  # noqa: E402
    VllmConfig,
    default_breakable_cudagraph_architectures,
)
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402

ARCH = "DeepseekV41ForCausalLM"
BREAKABLE_ENV = "VLLM_USE_BREAKABLE_CUDAGRAPH"


class _StandInDSV41(nn.Module):
    """Only the architecture name matters to the override under test."""

    def __init__(self, *, vllm_config=None, prefix: str = "", **kwargs):
        super().__init__()

    def embed_input_ids(self, input_ids, **kwargs):
        return input_ids

    def forward(self, input_ids, positions, **kwargs):
        return input_ids

    def compute_logits(self, hidden_states, **kwargs):
        return None


ModelRegistry.register_model(ARCH, _StandInDSV41)


@pytest.fixture(autouse=True)
def clean_env():
    os.environ.pop(BREAKABLE_ENV, None)
    default_breakable_cudagraph_architectures.cache_clear()
    yield
    # VllmConfig writes os.environ directly, so monkeypatch cannot undo it.
    os.environ.pop(BREAKABLE_ENV, None)
    default_breakable_cudagraph_architectures.cache_clear()


def _model_dir(tmp_path, arch: str) -> str:
    d = tmp_path / f"fake-{arch}"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "architectures": [arch],
                "model_type": "qwen2",
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "vocab_size": 1024,
                "max_position_embeddings": 2048,
                "torch_dtype": "bfloat16",
                "tie_word_embeddings": False,
            }
        )
    )
    return str(d)


def _engine_config(model: str):
    from vllm.engine.arg_utils import EngineArgs

    args = EngineArgs(
        model=model,
        dtype="bfloat16",
        max_model_len=2048,
        skip_tokenizer_init=True,
        trust_remote_code=True,
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        ),
    )
    return args.create_engine_config()


def _stub(mode=CompilationMode.VLLM_COMPILE, arch: str = ARCH):
    """Minimal receiver for the unbound VllmConfig method (same shape the repo's
    own test_config.py uses)."""
    cfg = type("Stub", (), {})()
    cfg.model_config = type("MC", (), {"architectures": [arch]})()
    cfg.compilation_config = CompilationConfig(mode=mode)
    cfg._uses_breakable_cudagraph_by_default = lambda: (
        VllmConfig._uses_breakable_cudagraph_by_default(cfg)
    )
    cfg._uses_breakable_cudagraph_for_batch_invariance = lambda: False
    return cfg


def test_v41_is_in_the_breakable_cudagraph_set():
    """The premise: V4.1 is opted into breakable cudagraphs by name."""
    assert ARCH in default_breakable_cudagraph_architectures()


def test_rocm_breakable_set_is_exactly_v41(monkeypatch):
    """On ROCm the opt-in set is a single architecture, so the override is not a
    side effect of a broad list — it targets DeepSeek-V4.1 by name."""
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    default_breakable_cudagraph_architectures.cache_clear()
    assert default_breakable_cudagraph_architectures() == frozenset({ARCH})


def test_breakable_opt_in_overwrites_mode_three():
    """THE override: mode 3 -> NONE, and the flag is exported to the engine."""
    cfg = _stub()
    with _capture_vllm_logs() as records:
        assert VllmConfig._maybe_enable_breakable_cudagraph(cfg) is True
    assert cfg.compilation_config.mode == CompilationMode.NONE
    assert os.environ[BREAKABLE_ENV] == "1"
    assert any(
        "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1" in r.getMessage()
        for r in records
    ), [r.getMessage() for r in records]


def test_opt_out_keeps_mode_three():
    """Internal control: with the flag present (even as '0') nothing overwrites the
    user's mode, so the writer is identified and not merely correlated."""
    os.environ[BREAKABLE_ENV] = "0"
    cfg = _stub()
    assert VllmConfig._maybe_enable_breakable_cudagraph(cfg) is False
    assert cfg.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert os.environ[BREAKABLE_ENV] == "0"


@contextmanager
def _capture_vllm_logs():
    """Vllm's logger sets propagate=False, so caplog cannot see it."""
    from vllm.logger import _print_info_once

    records = []

    class _Sink(logging.Handler):
        def emit(self, record):
            records.append(record)

    sink = _Sink()
    vllm_logger = logging.getLogger("vllm")
    previous_level = vllm_logger.level
    # Nothing configures logging before an engine is built: the logger sits at
    # WARNING, so an INFO line would never be emitted at all.
    vllm_logger.setLevel(logging.INFO)
    vllm_logger.addHandler(sink)
    _print_info_once.cache_clear()  # info_once is lru_cached per process
    try:
        yield records
    finally:
        vllm_logger.removeHandler(sink)
        vllm_logger.setLevel(previous_level)


def test_engine_args_mode_three_resolves_to_none(tmp_path):
    """End to end, no engine: EngineArgs(mode=3) -> VllmConfig -> NONE, without
    enforce_eager — exactly what the engine config log shows."""
    cfg = _engine_config(_model_dir(tmp_path, ARCH))

    assert cfg.model_config.architectures == [ARCH]
    assert cfg.compilation_config.mode == CompilationMode.NONE
    assert cfg.model_config.enforce_eager is False
    assert os.environ[BREAKABLE_ENV] == "1"
    assert cfg.model_config.quantization is None  # not the quant config's doing


def test_control_arch_does_not_lose_mode_three(tmp_path):
    """Control: an architecture outside the breakable set is not dropped to NONE
    (on CPU the platform itself rewrites VLLM_COMPILE to DYNAMO_TRACE_ONCE,
    platforms/cpu.py:369 — hence 'not NONE', not '== 3')."""
    cfg = _engine_config(_model_dir(tmp_path, "Qwen2ForCausalLM"))
    assert cfg.compilation_config.mode != CompilationMode.NONE
    assert BREAKABLE_ENV not in os.environ


def test_v41_sources_carry_no_compile_decorator():
    """A premise of the 'keep mode 3' plan: nothing in the V4.1 model tree is
    wrapped by @support_torch_compile, so mode 3 has no module to compile. This
    test flips the day someone makes the model compilable — which is the change
    that would make mode 3 meaningful."""
    root = pathlib.Path(__file__).resolve().parents[2] / "vllm" / "models"
    sources = list((root / "deepseek_v41").rglob("*.py")) + list(
        (root / "deepseek_v4").rglob("*.py")
    )
    decorated = [
        str(f.relative_to(root))
        for f in sources
        if "support_torch_compile" in f.read_text()
        and "cpu" not in f.parts  # vllm/models/deepseek_v4/cpu/model.py only
    ]
    assert decorated == []


def test_opting_out_costs_the_piecewise_graphs():
    """What really happens with -cc.mode=3 and breakable graphs off: there is no
    compiled submodule, so the resolved cudagraph mode silently loses piecewise."""
    from vllm.v1.attention.backend import AttentionCGSupport

    cfg = _stub(mode=CompilationMode.VLLM_COMPILE)
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    resolved = cfg.compilation_config.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.UNIFORM_BATCH,
        "rocm_sparse_swa",
        piecewise_capture_available=False,
    )
    assert resolved == CUDAGraphMode.FULL_DECODE_ONLY

    with_breakable = _stub(mode=CompilationMode.VLLM_COMPILE)
    with_breakable.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    resolved_with_breakable = (
        with_breakable.compilation_config.resolve_cudagraph_mode_and_sizes(
            AttentionCGSupport.UNIFORM_BATCH,
            "rocm_sparse_swa",
            piecewise_capture_available=True,
        )
    )
    assert resolved_with_breakable == CUDAGraphMode.FULL_AND_PIECEWISE


def test_piecewise_graphs_survive_because_breakable_is_on():
    """Why the log shows FULL_AND_PIECEWISE next to mode=NONE: with breakable
    capture available the piecewise fallback is skipped (vllm.py:1085-1102)."""
    cfg = _stub(mode=CompilationMode.NONE)
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    VllmConfig._normalize_piecewise_cudagraph_mode(
        cfg, breakable_cudagraph_enabled=True
    )
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE

    cfg2 = _stub(mode=CompilationMode.NONE)
    cfg2.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    VllmConfig._normalize_piecewise_cudagraph_mode(
        cfg2, breakable_cudagraph_enabled=False
    )
    assert cfg2.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
