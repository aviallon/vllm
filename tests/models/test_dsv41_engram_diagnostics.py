# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A failed Engram host registration has to name its cause, and leave no room taken.

On MI210, two unrelated causes produce the same log line: an incompatible
``HSA_ENABLE_IPC_MODE_LEGACY`` and a ``/dev/shm`` that cannot commit its pages
both fail ``cudaHostRegister`` with ``hipError_t = 1``. ``str()`` on torch's
``cudaError`` wrapper drops the integer (``cudaError.???``, while ``repr()``
renders ``<cudaError.???: 1>`` and ``.value`` is ``1``), so a log built with
``str()`` cannot tell a mode problem from a memory-commit one. These tests pin
the code into the message and refuse any call site that formats it otherwise.

The second half of the file covers what made a second attempt fail by
construction: the backing file of a failed registration stays on the tmpfs (it
is unlinked only on a clean exit, and the emptyDir behind ``/dev/shm`` outlives
a container restart), so the preflight reclaims the files no live process holds
and refuses the allocation when the same tables still do not fit -- with both
numbers in the message, which is the line two windows never got to read.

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
import mmap
import os
import shutil
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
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


def _tmpfs(total_bytes: int, directory: Path):
    """Free space as a tmpfs reports it: what the files in it do not commit."""

    def usage(path: str) -> tuple[int, int]:
        committed = sum(
            entry.stat().st_blocks * 512
            for entry in os.scandir(directory)
            if entry.is_file(follow_symlinks=False)
        )
        return max(total_bytes - committed, 0), total_bytes

    return usage


def _call_lines(node: ast.AST, name: str) -> list[int]:
    return sorted(
        call.lineno
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    )


def _definition(tree: ast.Module, name: str) -> ast.AST:
    found = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(found) == 1, f"expected exactly one definition of {name}"
    return found[0]


def test_unlink_keeps_a_holders_pages(tmp_path):
    """What the liveness check exists for, measured rather than assumed.

    Unlinking a file a live peer holds drops the directory entry and nothing
    else: the holder keeps its own mapped bytes and reads them back, its
    `st_nlink` goes to 0, and it can no longer reopen the file by name. So a
    reclaim of a live peer's file would break its next `open` -- while a dead
    attempt's file is exactly what has to go.
    """
    target = tmp_path / "vllm_engram_payload"
    target.write_bytes(b"first-16-bytes!\n" + bytes(4096))
    with open(target, "r+b") as held:
        mapping = mmap.mmap(held.fileno(), 0, flags=mmap.MAP_SHARED)
        os.unlink(target)
        assert not target.exists()
        assert [entry.name for entry in os.scandir(tmp_path)] == []
        assert os.fstat(held.fileno()).st_nlink == 0
        assert mapping[0:16] == b"first-16-bytes!\n"
        mapping.close()


def test_a_dead_attempts_file_is_reclaimed(tmp_path):
    """Reclaiming must return the room the next attempt needs, and only ours."""
    engram = _engram()
    total, needed = 4 << 20, 3 << 20
    leftover = tmp_path / "vllm_engram_dead_attempt"
    leftover.write_bytes(bytes(2 << 20))
    committed = os.stat(leftover).st_blocks * 512
    (tmp_path / "unrelated").write_bytes(bytes(4096))
    (tmp_path / "vllm_engram_dir").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_bytes(bytes(4096))
    os.symlink(elsewhere, tmp_path / "vllm_engram_link")
    assert engram._shm_holders(engram._engram_shm_candidates(str(tmp_path))) == set()

    with mock.patch.object(engram, "_shm_usage", _tmpfs(total, tmp_path)):
        report = engram._cleanup_engram_shm_leftovers(str(tmp_path))
        assert "reclaimed 1 leftover vllm_engram_* file(s)" in report, report
        assert engram._size_text(committed) in report, report
        assert "no leftover vllm_engram_* file" in engram._engram_shm_leftovers(
            str(tmp_path)
        )
        # What the reclaim bought: 2 MiB back on a 4 MiB tmpfs, enough for 3 MiB.
        assert engram._require_shm_room(needed, path=str(tmp_path)) is None

    # The reclaim is bounded by the module's prefix and by the file type: the
    # shared tmpfs belongs to every other user of the pod, and a symlink is not
    # ours to delete.
    assert sorted(entry.name for entry in os.scandir(tmp_path)) == [
        "elsewhere",
        "unrelated",
        "vllm_engram_dir",
        "vllm_engram_link",
    ]
    assert elsewhere.read_bytes() == bytes(4096)


def test_without_the_reclaim_the_same_table_does_not_fit(tmp_path):
    """The mutation control, in-suite: no reclaim, and the preflight refuses."""
    engram = _engram()
    total, needed = 4 << 20, 3 << 20
    (tmp_path / "vllm_engram_dead_attempt").write_bytes(bytes(2 << 20))
    with (
        mock.patch.object(engram, "_shm_usage", _tmpfs(total, tmp_path)),
        mock.patch.object(
            engram, "_cleanup_engram_shm_leftovers", lambda path: "not reclaimed"
        ),
        pytest.raises(RuntimeError, match="Insufficient space"),
    ):
        engram._prepare_shm(needed, str(tmp_path))


def test_a_live_holders_file_is_kept(tmp_path):
    """A peer that still holds its table must not lose the name it opened."""
    engram = _engram()
    peer = tmp_path / "vllm_engram_live_peer"
    peer.write_bytes(bytes(4096))
    with open(peer, "r+b"):
        report = engram._cleanup_engram_shm_leftovers(str(tmp_path))
    assert peer.exists(), "a file a live process holds was reclaimed"
    assert "reclaimed 0 leftover" in report, report
    assert "1 still held by a live process" in report, report


def test_the_preflight_names_what_is_needed_and_what_is_there(tmp_path):
    """The window that died twice never saw these two numbers in one line."""
    engram = _engram()
    with (
        mock.patch.object(engram, "_shm_usage", lambda path: (1 << 20, 4 << 20)),
        pytest.raises(RuntimeError) as failure,
    ):
        engram._require_shm_room(3 << 20, path=str(tmp_path))
    message = str(failure.value)
    assert "needs 3.00 MiB" in message, message
    assert "only 1.00 MiB of 4.00 MiB is available" in message, message
    assert str(tmp_path) in message


def test_the_reclaim_precedes_the_allocation():
    """Not vacuous: the wiring is what the two tests above rely on."""
    tree = _tree()
    allocate = _definition(tree, "_allocate")
    prepare = _call_lines(allocate, "_prepare_shm")
    assert len(prepare) == 1, prepare
    first_file = min(
        call.lineno
        for call in ast.walk(allocate)
        if isinstance(call, ast.Attribute) and call.attr == "NamedTemporaryFile"
    )
    assert prepare[0] < first_file, "the backing file is created before the reclaim"

    share = _definition(tree, "can_share_engram_tables")
    reclaim = _call_lines(share, "_cleanup_engram_shm_leftovers")
    assert reclaim, "deciding to share never reclaims the dead attempts' files"
    for check in ("_require_shm_room", "check_shm_free_space"):
        assert reclaim[0] < min(_call_lines(share, check)), (
            f"{check} runs before the reclaim, so leftovers still refuse sharing"
        )
