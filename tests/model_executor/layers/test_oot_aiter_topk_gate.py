# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The out-of-tree AITER gate, and the routing top-k it pins, without a GPU.

`is_topk_gating_enabled` already keeps `topk_gating` on the archs it was measured
on, but the legacy `topk_softmax` launcher serves every AITER target, so a device
whose in-tree top-k is the tuned one had no way to keep it.
`register_oot_aiter_gate` is that way, and the router reaches AITER only through
it.

Nothing here builds a kernel: the assertions are on *which launcher* the
dispatcher returns. That identity is also the numeric claim — a pinned launch
runs the very function object the gate hands back, so it cannot differ from the
in-tree path by a single ulp.
"""

import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import vllm._aiter_ops as aiter_ops
from vllm._aiter_ops import register_oot_aiter_gate, rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router import (
    aiter_shared_routed_fused_moe_router as shared_router,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    dispatch_topk_sigmoid_func,
    dispatch_topk_softmax_func,
    vllm_topk_sigmoid,
    vllm_topk_softmax,
)

# Every case below is a dispatch decision: no device is initialised, so the
# global cleanup after each test has nothing to release and cannot run without
# one.
pytestmark = pytest.mark.skip_global_cleanup

GATE = "topk_routing"
ROUTER_DIR = Path(shared_router.__file__).parent
GATE_STATES = [True, False]


@pytest.fixture
def aiter_routing(monkeypatch):
    """AITER fused-MoE on, `topk_gating` off: the launch regime of a CDNA2 device."""
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_topk_gating_enabled", lambda: False)
    monkeypatch.setattr(aiter_ops, "_oot_aiter_gates", {})
    yield rocm_aiter_ops


@pytest.fixture
def shared_gate_off(aiter_routing):
    register_oot_aiter_gate(GATE, lambda: False)
    return aiter_routing


def _gating_tensors(num_tokens: int = 2, num_experts: int = 64, top_k: int = 2):
    return (
        torch.zeros(num_tokens, top_k),
        torch.zeros(num_tokens, top_k, dtype=torch.int32),
        torch.zeros(num_tokens, num_experts),
    )


def test_nothing_registered_keeps_every_aiter_target_on(aiter_routing):
    """Without a plugin the hook changes nothing: AITER keeps the launch."""
    assert aiter_routing.is_topk_routing_enabled() is True
    assert dispatch_topk_softmax_func(use_rocm_aiter=True) is aiter_routing.topk_softmax


def test_a_closed_gate_pins_the_in_tree_launcher(shared_gate_off):
    """The gate hands back the very launcher the in-tree pin used to return."""
    assert shared_gate_off.is_topk_routing_enabled() is False
    assert dispatch_topk_softmax_func(use_rocm_aiter=True) is vllm_topk_softmax


@pytest.mark.parametrize("gate_open", GATE_STATES, ids=["open", "closed"])
def test_the_gate_vetoes_topk_gating_too(aiter_routing, monkeypatch, gate_open):
    """It refuses AITER's routing top-k, not just the legacy launcher."""
    monkeypatch.setattr(rocm_aiter_ops, "is_topk_gating_enabled", lambda: True)
    register_oot_aiter_gate(GATE, lambda: gate_open)
    weights, indices, gating = _gating_tensors()
    launcher = dispatch_topk_softmax_func(
        use_rocm_aiter=True,
        topk_weights=weights,
        topk_indices=indices,
        gating_output=gating,
    )
    expected = rocm_aiter_ops.topk_gating if gate_open else vllm_topk_softmax
    assert launcher is expected


@pytest.mark.parametrize("gate_open", GATE_STATES, ids=["open", "closed"])
def test_the_gate_vetoes_sigmoid_gating_too(aiter_routing, monkeypatch, gate_open):
    """Sigmoid had no AITER legacy launcher, so the gate is its only door."""
    monkeypatch.setattr(rocm_aiter_ops, "is_topk_gating_enabled", lambda: True)
    register_oot_aiter_gate(GATE, lambda: gate_open)
    weights, indices, gating = _gating_tensors()
    launcher = dispatch_topk_sigmoid_func(
        use_rocm_aiter=True,
        topk_weights=weights,
        topk_indices=indices,
        gating_output=gating,
    )
    expected = rocm_aiter_ops.topk_sigmoid_gating if gate_open else vllm_topk_sigmoid
    assert launcher is expected


def test_an_explicitly_disabled_aiter_launch_is_untouched(shared_gate_off):
    """`use_rocm_aiter=False` already means vLLM's launcher, gate or not."""
    assert dispatch_topk_softmax_func(use_rocm_aiter=False) is vllm_topk_softmax
    assert dispatch_topk_sigmoid_func(use_rocm_aiter=False) is vllm_topk_sigmoid


def test_another_sub_ops_gate_is_not_consulted(aiter_routing):
    """A gate is per sub-op: registering one must not close another."""
    register_oot_aiter_gate("something_else", lambda: False)
    assert aiter_routing.is_topk_routing_enabled() is True


def test_the_last_gate_registered_wins(shared_gate_off):
    """A re-registration replaces, so a reload cannot resurrect a closed gate."""
    register_oot_aiter_gate(GATE, lambda: True)
    assert rocm_aiter_ops.is_topk_routing_enabled() is True


def _recording_dispatcher(calls: list[dict], launcher):
    def dispatch(**kwargs):
        calls.append(kwargs)
        return launcher

    return dispatch


def _fake_aiter_moe_module(meta_data):
    def inject_shared_expert_weights(weights, ids, **kwargs):
        return weights, ids

    module = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe"
    )
    module.aiter_topK_meta_data = meta_data
    module.inject_shared_expert_weights = inject_shared_expert_weights
    return module


@pytest.mark.parametrize(
    "gate_open,buffer_path",
    [(True, True), (False, False)],
    ids=["aiter_serves_the_buffer", "gate_sends_our_own"],
)
def test_the_shared_expert_router_takes_the_buffer_only_when_aiter_serves_it(
    aiter_routing, monkeypatch, gate_open, buffer_path
):
    """The AITER buffer holds the shared-expert slots an AITER kernel fills.

    With vLLM's own launcher those slots are never written, so the router must
    not hand it the buffer. The two paths are told apart by what they ask the
    dispatcher for: the buffer path passes the shared-expert arguments.
    """
    register_oot_aiter_gate(GATE, lambda: gate_open)

    top_k, num_fse, num_tokens = 2, 2, 3
    calls: list[dict] = []
    meta_data = (
        torch.zeros(num_tokens, top_k + num_fse),
        torch.zeros(num_tokens, top_k + num_fse, dtype=torch.int32),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe",
        _fake_aiter_moe_module(meta_data),
    )
    monkeypatch.setattr(
        rocm_aiter_ops, "fuse_sigmoid_in_kernel", lambda meta: False, raising=False
    )

    router = shared_router.AiterSharedRoutedFusedMoERouter(
        top_k=top_k,
        global_num_experts=64,
        num_fused_shared_experts=num_fse,
        scoring_func="softmax",
    )
    with patch.object(
        shared_router,
        "dispatch_topk_softmax_func",
        _recording_dispatcher(calls, lambda *a, **k: (a[0], a[1])),
    ):
        router._compute_routing(
            torch.zeros(num_tokens, 8),
            torch.zeros(num_tokens, 64 + num_fse),
            indices_type=None,
        )

    assert len(calls) == 1
    assert ("num_shared_experts" in calls[0]) is buffer_path


def test_the_router_carries_no_device_test_of_its_own():
    """One decision, one home: the routing files must not name a device.

    The gate exists so that a device specialisation lives in a plugin; a device
    test back inside the router would be that specialisation again, silently.
    """
    files = sorted(ROUTER_DIR.glob("*router.py"))
    assert files, f"no router modules found under {ROUTER_DIR}"
    for path in files:
        source = path.read_text()
        for device_test in ("on_gfx90a", "on_gfx942", "on_gfx950", "get_cdna_version"):
            assert device_test not in source, f"{path.name} decides on {device_test}"
