# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guards for DeepSeek-V4.1's torch.compile port.

No GPU is needed: these tests only read the class the compiler will see.
"""

import inspect

import pytest
import torch

from vllm.compilation import decorators as compile_decorators

# Importing the model module pulls the ROCm/NVIDIA fan-out; it needs torch,
# not a device.
from vllm.models.deepseek_v41.amd.vl_model import DeepseekV41ForCausalLM

# Every tensor argument of `forward`. A new one must be added to the
# decorator's `dynamic_arg_dims`, or the graph is re-specialized per shape.
_TENSOR_FORWARD_ARGS = (
    "input_ids",
    "positions",
    "intermediate_tensors",
    "inputs_embeds",
    "lookback_token_ids",
)


def _is_patched_by_support_torch_compile(fn) -> bool:
    return getattr(fn, "__code__", None) is not None and fn.__code__.co_filename.endswith(
        "compilation/decorators.py"
    )


def _decorator_dynamic_arg_dims(cls) -> dict:
    """`dynamic_arg_dims` as the decorator captured it.

    `support_torch_compile` keeps it in the closure of the `__init__` it
    installs on the class; reading it back is what lets a test assert that the
    two lists stay in sync.
    """
    code = cls.__init__.__code__
    cells = dict(
        zip(code.co_freevars, (cell.cell_contents for cell in cls.__init__.__closure__))
    )
    assert "dynamic_arg_dims" in cells, sorted(cells)
    return cells["dynamic_arg_dims"]


def test_class_is_decorated():
    """The decorator patches `__init__` and `__call__` on the class itself."""
    assert _is_patched_by_support_torch_compile(DeepseekV41ForCausalLM.__init__)
    assert _is_patched_by_support_torch_compile(DeepseekV41ForCausalLM.__call__)
    assert DeepseekV41ForCausalLM.__init__.__code__ is not inspect.getsource


def test_every_tensor_forward_arg_is_declared_dynamic():
    dims = _decorator_dynamic_arg_dims(DeepseekV41ForCausalLM)
    missing = set(_TENSOR_FORWARD_ARGS) - set(dims)
    assert not missing, f"undeclared dynamic arg(s): {sorted(missing)}"
    params = inspect.signature(DeepseekV41ForCausalLM.forward).parameters
    assert set(dims) <= set(params), sorted(set(dims) - set(params))


def test_forward_is_untouched_and_delegates():
    """`forward` still is the model's own, and still delegates verbatim.

    The compile wrapper resolves through `__call__`; `forward` itself must stay
    the method the model authors wrote, so a future edit cannot hide a change
    of the computation inside the wrapper.
    """
    forward = DeepseekV41ForCausalLM.forward
    assert forward.__code__.co_filename.endswith("deepseek_v41/amd/vl_model.py")
    assert list(inspect.signature(forward).parameters) == [
        "self",
        *_TENSOR_FORWARD_ARGS,
        "kwargs",
    ]

    calls = []

    class _Recorder(torch.nn.Module):
        def forward(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "hidden"

    # Bypass `__init__` (it builds a 700B model); set only what the patched
    # `__call__` and `forward` touch.
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.do_not_compile = True  # the eager path a GPU-less box can take
    object.__setattr__(model, "language_model", _Recorder())

    ids = torch.zeros(3, dtype=torch.long)
    pos = torch.arange(3)
    lookback = torch.full((1, 2), -1, dtype=torch.long)
    out = model(ids, pos, None, inputs_embeds=None, lookback_token_ids=lookback)

    assert out == "hidden"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (ids, pos, None, None)
    assert kwargs == {"lookback_token_ids": lookback}


def test_module_imports_without_a_device():
    """A cheap regression on the import graph: the decorator must not need one."""
    assert DeepseekV41ForCausalLM.__module__ == "vllm.models.deepseek_v41.amd.vl_model"


if __name__ == "__main__":
    pytest.main([__file__])
