# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The out-of-tree MoE backend hook, without a GPU.

`Platform.get_moe_backends` is a classmethod on the in-tree platform class, so
a plugin cannot add to it; `register_oot_moe_backend` is the entry point it
uses, and the W4A8 oracle must return what was registered. Nothing here builds
a kernel: the stub accepts every configuration, so the hook is what is under
test.
"""

from unittest.mock import patch

import pytest

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8 as w4a8
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    W4A8Int8MoeBackend,
    W4A8Int8MoEKernelOracle,
    select_w4a8_int8_moe_backend,
)
from vllm.platforms import current_platform, interface
from vllm.platforms.interface import register_oot_moe_backend

BACKEND_NAME = "plugin_w4a8_experts"


class StubExperts(mk.FusedMoEExperts):
    @classmethod
    def is_supported_config(
        cls, kernel_cls, moe_config, weight_key, activation_key, activation_format
    ):
        return True, None


def _config(moe_backend: str):
    config = make_dummy_moe_config(num_experts=8, hidden_dim=256, intermediate_size=256)
    config.moe_backend = moe_backend
    return config


@pytest.fixture
def registered():
    register_oot_moe_backend(BACKEND_NAME, StubExperts)
    try:
        yield BACKEND_NAME
    finally:
        interface._oot_moe_backends.pop(BACKEND_NAME, None)


def test_platform_publishes_the_registration(registered):
    assert current_platform.get_moe_backends()[registered] is StubExperts


def test_w4a8_oracle_selects_the_registered_backend(registered):
    backend, experts_cls = select_w4a8_int8_moe_backend(_config(registered), None, None)
    assert backend is W4A8Int8MoeBackend.OOT
    assert experts_cls is StubExperts


def test_registered_backend_serves_an_empty_in_tree_list(registered):
    """A device no in-tree backend claims must still reach the plugin."""
    with patch.object(w4a8, "_get_priority_backends", return_value=[]):
        _, experts_cls = select_w4a8_int8_moe_backend(_config(registered), None, None)
    assert experts_cls is StubExperts


def test_nothing_registered_is_invisible():
    """Without a plugin the hook changes nothing: same call, same outcome."""
    assert current_platform.get_moe_backends() == {}
    oracle = W4A8Int8MoEKernelOracle(_config("auto"), None, None)
    assert oracle.select_oot_backend() is None
