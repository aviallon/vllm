# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A failed Engram host registration has to name its return code.

On MI210, two unrelated causes produce the same log line: an incompatible
``HSA_ENABLE_IPC_MODE_LEGACY`` and a ``/dev/shm`` that cannot commit its pages
both fail ``cudaHostRegister`` with ``hipError_t = 1``. ``str()`` on torch's
``cudaError`` wrapper drops the integer (``cudaError.???``, while ``repr()``
renders ``<cudaError.???: 1>`` and ``.value`` is ``1``), so a log built with
``str()`` cannot tell a mode problem from a memory-commit one. These tests pin
the code into the message and refuse any call site that formats it otherwise.

No GPU is needed. Two imports have to be made to work without a device, and
neither is our code:

* ``vllm/platforms/rocm.py`` resolves the GCN arch at import time through
  ``torch.cuda.get_device_properties``, which raises without a device;
* importing anything under ``vllm.models`` reaches ``aiter``, whose
  ``get_gfx_runtime()`` always shells out to ``rocminfo`` -- by design, it
  ignores ``GPU_ARCHS``. A GPU-less box has to answer it, and it is answered
  with the arch this image is built for (gfx90a).
"""

import ast
import contextlib
import functools
import os
import shutil
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


@contextlib.contextmanager
def _gfx90a_answers():
    """Report gfx90a to the two probes that run before a device exists."""
    if torch.cuda.is_available():
        yield
        return
    stub_dir = Path(tempfile.mkdtemp(prefix="dsv41-engram-diag-"))
    rocminfo = stub_dir / "rocminfo"
    rocminfo.write_text(
        "#!/bin/sh\n"
        "echo '=====================  Agent  ====================='\n"
        "echo '  Name:                    gfx90a'\n",
        encoding="utf-8",
    )
    rocminfo.chmod(rocminfo.stat().st_mode | stat.S_IXUSR)
    props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
    previous_path = os.environ["PATH"]
    os.environ["PATH"] = f"{stub_dir}{os.pathsep}{previous_path}"
    try:
        with mock.patch.object(
            torch.cuda, "get_device_properties", return_value=props, create=True
        ):
            yield
    finally:
        os.environ["PATH"] = previous_path
        shutil.rmtree(stub_dir, ignore_errors=True)


@functools.cache
def _engram():
    with _gfx90a_answers():
        from vllm.models.deepseek_v41.common import engram as module

    return module


def _tree() -> ast.Module:
    return ast.parse(Path(_engram().__file__).read_text(encoding="utf-8"))


class _PybindError:
    """The enum contract measured on ``torch._C._cuda_cudaError``.

    ``str()`` loses the code and ``repr()`` keeps it. The class itself cannot be
    built outside a live CUDA context, which is why it is modelled here: the
    property under test is that OUR log names ``.value``, whatever the wrapper's
    text looks like.
    """

    _NAMES = {0: "success", 712: "hostMemoryAlreadyRegistered"}

    def __init__(self, value: int) -> None:
        self.value = value

    def __str__(self) -> str:
        return f"cudaError.{self._NAMES.get(self.value, '???')}"

    def __repr__(self) -> str:
        return f"<cudaError.{self._NAMES.get(self.value, '???')}: {self.value}>"


def _cudart_results(tree: ast.Module) -> set[str]:
    """Names bound to a return value of a ``torch.cuda.cudart()`` call."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        call = node.value
        if not isinstance(target, ast.Name):
            continue
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        module = call.func.value
        if (
            isinstance(module, ast.Call)
            and isinstance(module.func, ast.Attribute)
            and module.func.attr == "cudart"
        ):
            names.add(target.id)
    return names


def _formattings_that_lose_the_code(tree: ast.Module, names: set[str]) -> list[int]:
    """Lines where such a value reaches a log or a raise without the helper."""
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id not in names:
            continue
        if isinstance(node.ctx, ast.Store):
            continue
        parent = parents[node]
        if isinstance(parent, ast.Attribute) and parent.attr == "value":
            continue
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id == "_cuda_error_text"
        ):
            continue
        lines.append(node.lineno)
    return sorted(lines)


def test_message_carries_the_numeric_code():
    for value in (1, 712):
        text = _engram()._cuda_error_text(_PybindError(value))
        assert f"value={value}" in text, text


def test_two_codes_are_distinguishable():
    invalid = _engram()._cuda_error_text(_PybindError(1))
    registered = _engram()._cuda_error_text(_PybindError(712))
    assert invalid != registered
    assert "712" in registered
    assert "712" not in invalid


def test_the_guard_sees_every_cudart_result():
    """Not vacuous: the module's cudart calls are what the next test inspects."""
    names = _cudart_results(_tree())
    assert names, "no `x = torch.cuda.cudart()...` assignment found in the module"
    assert names == {"result"}, names


def test_no_cudart_result_is_formatted_by_hand():
    tree = _tree()
    lines = _formattings_that_lose_the_code(tree, _cudart_results(tree))
    assert not lines, (
        "a cudart return value reaches a log or a raise without _cuda_error_text, "
        f"losing its code (engram.py:{lines})"
    )


def test_shm_state_reports_the_filesystem_requested(tmp_path):
    text = _engram()._shm_state(str(tmp_path))
    assert str(tmp_path) in text
    assert "GiB available of" in text


def test_leftovers_name_what_a_kill_leaves_behind(tmp_path):
    assert "no leftover" in _engram()._engram_shm_leftovers(str(tmp_path))
    (tmp_path / "vllm_engram_leftover").write_bytes(b"\0" * 4096)
    (tmp_path / "unrelated").write_bytes(b"\0" * 4096)
    text = _engram()._engram_shm_leftovers(str(tmp_path))
    assert "1 leftover vllm_engram_* file(s)" in text, text
    assert "GiB" in text
