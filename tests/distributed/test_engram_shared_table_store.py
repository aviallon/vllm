# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram tables named in a store that several ENGINES map.

The prefill and decode engines of a disaggregated pair are separate processes
with no torch group between them, so a table they share is a file whose state
lives under a lock: the first engine creates and publishes it, the ones after
map what it published. These tests drive that protocol from real processes on
the host -- no GPU, no host-memory registration -- and then the PLE layer that
uses it, with the registration stubbed out.
"""

import multiprocessing
import os
import re
import time
import zlib
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing import get_context

from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.qwen4_exp.common import ngram_embedding as ple_ops
from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding

NAME = "Qwen4-35B-A3B.model.layers.2.ngram_embedding.bfloat16.8x64.etp0of1.bin"
BYTES = 8 * 64 * 2


def _open_elsewhere(store: str, results, timeout: float = 4) -> None:
    """Child entry point: open the table, fill it if it is ours, report."""
    try:
        table = engram_ops.SharedEngramTable(store, NAME, BYTES, timeout=timeout)
        if table.is_creator:
            table.mapping[:] = os.urandom(BYTES)
            table.publish()
        results.put(
            (
                "ok",
                table.is_creator,
                os.fstat(table.file.fileno()).st_ino,
                zlib.crc32(table.mapping),
            )
        )
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        results.put(("error", "", 0, f"{type(exc).__name__}: {exc}"))


def _report(process: multiprocessing.Process, results) -> tuple:
    """Join one spawned opener and collect what it said."""
    process.join(timeout=180)
    assert not process.is_alive(), "a table opener hung"
    assert process.exitcode == 0, f"table opener exited {process.exitcode}"
    return results.get(timeout=5)


def _openers(store: str, count: int, results) -> list[tuple]:
    """Start `count` openers at once and collect their reports in order."""
    context = get_context("spawn")
    processes = [
        context.Process(target=_open_elsewhere, args=(store, results))
        for _ in range(count)
    ]
    for process in processes:
        process.start()
    return [_report(process, results) for process in processes]


def _table_files(store: str) -> list[str]:
    return sorted(name for name in os.listdir(store) if name.endswith(".bin"))


def test_shared_table_name_follows_the_table_identity():
    """Both engines compute the name without a rendezvous, and no two tables
    that could be confused ever take it."""
    table = dict(
        model="Qwen4-35B-A3B-W4A8",
        revision="abc123",
        param="model.layers.2.ngram_embedding",
        dtype=torch.bfloat16,
        shape=(8, 64),
        shard="etp0of2",
    )
    name = engram_ops.shared_table_name(**table)
    assert name == engram_ops.shared_table_name(**table)
    assert name.endswith(".bin") and "/" not in name
    variants = [
        table | {"dtype": torch.float8_e4m3fn},
        table | {"shape": (16, 64)},
        table | {"shard": "etp1of2"},
        table | {"param": "model.layers.3.ngram_embedding"},
        table | {"model": "Qwen4-35B-A3B-V2"},
        table | {"revision": "def456"},
        table | {"revision": None},
    ]
    names = [engram_ops.shared_table_name(**variant) for variant in variants]
    assert len(set(names + [name])) == len(names) + 1


def test_shared_table_name_stays_short_and_distinct():
    """A long parameter name is cut to a path-safe part, and what the cut drops
    still separates two tables."""
    tail = "x" * 400 + ".ngram_embedding"
    first = engram_ops.shared_table_name(
        "m", None, f"model.layers.2{tail}", torch.bfloat16, (8, 64), "etp0of1"
    )
    second = engram_ops.shared_table_name(
        "m", None, f"model.layers.3{tail}", torch.bfloat16, (8, 64), "etp0of1"
    )

    # The layer number sits 400 characters from the end, inside the part the
    # slug drops, so the truncation alone gives both tables one name.
    def without_crc(name: str) -> str:
        return re.sub(r"-[0-9a-f]{8}(?=\.bfloat16)", "", name)

    assert without_crc(first) == without_crc(second)
    assert len(first) < 256
    # The crc of the whole parameter name is what keeps them apart.
    assert first != second


def test_the_first_engine_creates_and_the_later_ones_map_its_table(tmp_path):
    """One creator, one file, one inode, identical bytes."""
    store = str(tmp_path)
    results = get_context("spawn").Queue()

    creator = engram_ops.SharedEngramTable(store, NAME, BYTES)
    assert creator.is_creator
    creator.mapping[:] = os.urandom(BYTES)
    creator.publish()

    reports = _openers(store, 2, results)
    for status, is_creator, inode, checksum in reports:
        assert status == "ok", reports
        assert not is_creator
        assert inode == os.stat(creator.path).st_ino
        assert checksum == zlib.crc32(creator.mapping)
    # One data file, so the host pays for one table, not one per engine.
    assert _table_files(store) == [NAME]


def test_concurrent_openers_elect_one_creator(tmp_path):
    """Engines starting together take the lock in turn, and exactly one wins."""
    store = str(tmp_path)
    reports = _openers(store, 6, get_context("spawn").Queue())

    assert all(report[0] == "ok" for report in reports), reports
    assert sum(report[1] for report in reports) == 1, reports
    assert len({report[2] for report in reports}) == 1, reports
    assert len({report[3] for report in reports}) == 1, reports
    assert _table_files(store) == [NAME]


def test_a_table_that_is_never_published_times_out(tmp_path):
    """A waiting engine falls back instead of waiting for ever."""
    store = str(tmp_path)
    # A creator that is alive and has not published: this process.
    assert engram_ops.SharedEngramTable(store, NAME, BYTES).is_creator
    with pytest.raises(RuntimeError, match="timed out after .* waiting"):
        engram_ops.SharedEngramTable(store, NAME, BYTES, timeout=0.6)


def test_a_creator_that_cannot_hold_the_table_says_so(tmp_path, monkeypatch):
    """The failure is published, so an engine already waiting falls back now."""
    store = str(tmp_path)
    monkeypatch.setattr(
        engram_ops, "_store_shortfall", lambda store, num_bytes: "no room"
    )
    with pytest.raises(RuntimeError, match="cannot hold Engram table"):
        engram_ops.SharedEngramTable(store, NAME, BYTES)
    monkeypatch.undo()
    # The state names this engine, which is alive: nothing to wait out.
    with pytest.raises(RuntimeError, match="cannot be shared: no room"):
        engram_ops.SharedEngramTable(store, NAME, BYTES)


def test_a_missing_store_is_an_error_and_not_a_private_directory(tmp_path):
    """Engines that each made their own directory would share nothing."""
    with pytest.raises(RuntimeError, match="absent"):
        engram_ops.SharedEngramTable(str(tmp_path / "not-mounted"), NAME, BYTES)


def test_a_dead_creators_table_is_replaced_and_not_truncated(tmp_path):
    """A restart takes the name back; a mapping others hold keeps its pages."""
    store = str(tmp_path)
    first = engram_ops.SharedEngramTable(store, NAME, BYTES)
    first.mapping[:] = b"\x01" * BYTES
    first.publish()
    published = os.stat(first.path).st_ino

    # What a creator that died mid-write leaves behind: a "creating" state
    # whose pid is gone, over the table it had published before.
    with open(first.lock_path, "r+b") as lock:
        engram_ops._write_state(
            lock,
            engram_ops.SharedTableState(
                engram_ops._TABLE_CREATING,
                size=BYTES,
                pid=2**22 - 1,
                boot_id=engram_ops._boot_id(),
                started=time.time(),
            ),
        )

    second = engram_ops.SharedEngramTable(store, NAME, BYTES)
    assert second.is_creator
    # The stale table is gone from the name -- unlinked, not truncated, so the
    # engine that still maps it is not disturbed.
    assert not os.path.exists(second.path)
    second.mapping[:] = b"\x02" * BYTES
    second.publish()
    assert os.stat(second.path).st_ino != published
    # The engine that mapped the replaced file reads its own pages throughout.
    assert first.mapping[0] == 1
    third = engram_ops.SharedEngramTable(store, NAME, BYTES)
    assert not third.is_creator
    assert third.mapping[0] == 2


def test_a_table_that_does_not_match_its_footer_is_rejected(tmp_path):
    """The checksum is what proves both engines read the same table."""
    store = str(tmp_path)
    creator = engram_ops.SharedEngramTable(store, NAME, BYTES)
    creator.mapping[:] = b"\x03" * BYTES
    creator.publish()
    with open(creator.path, "r+b") as file:
        file.write(b"\x04")
    with pytest.raises(RuntimeError, match="does not match the table published"):
        engram_ops.SharedEngramTable(store, NAME, BYTES)


def test_a_ready_footer_only_names_the_file_it_published(tmp_path):
    """A file put back under the name is not the published table."""
    store = str(tmp_path)
    creator = engram_ops.SharedEngramTable(store, NAME, BYTES)
    creator.mapping[:] = b"\x06" * BYTES
    creator.publish()
    os.unlink(creator.path)
    with open(creator.path, "wb") as impostor:
        impostor.write(b"\x07" * BYTES)

    second = engram_ops.SharedEngramTable(store, NAME, BYTES)
    assert second.is_creator
    assert second.mapping[0] == 0


def test_a_torn_footer_is_not_trusted(tmp_path):
    """A state file that cannot be read is an absent one, not a table."""
    store = str(tmp_path)
    creator = engram_ops.SharedEngramTable(store, NAME, BYTES)
    creator.mapping[:] = b"\x05" * BYTES
    creator.publish()
    with open(creator.lock_path, "r+b") as lock:
        lock.seek(0)
        lock.truncate()
        lock.write(b"not a state")
    second = engram_ops.SharedEngramTable(store, NAME, BYTES)
    assert second.is_creator
    assert second.mapping[0] == 0


def _fake_registered_host_tensor(mapping, num_bytes):
    """Stand in for cudaHostRegister: a plain CPU tensor over the mapping."""
    return torch.frombuffer(mapping, dtype=torch.uint8)


def _fake_accelerator_view(tensor):
    """A host-only box has no UVA view of host memory; the bytes are the point."""
    return tensor


class _WeightWrites:
    """Record the weight writes a PLE rank makes, without a loader stack."""

    def __init__(self):
        self.calls = 0

    def __call__(self, param, loaded_weight, checkpoint_start=None):
        self.calls += 1
        param.data.copy_(loaded_weight)


class _PrivateTable:
    """The pinned-host allocation a rank that cannot share keeps for itself."""

    def __init__(self):
        self.calls = 0

    def __call__(self, num_embeddings, embedding_dim, dtype):
        self.calls += 1
        return torch.zeros(num_embeddings, embedding_dim, dtype=dtype)


def _bare_shared_embedding(store, prefix="model.layers.2.ngram_embedding"):
    """A shared PLE layer with the module machinery bypassed."""
    embedding = ple_ops.Qwen4ExpPLESharedHostEmbedding.__new__(
        ple_ops.Qwen4ExpPLESharedHostEmbedding
    )
    embedding._shared_group = None
    embedding._shared_store = store
    embedding._shared_table = None
    embedding.prefix = prefix
    embedding.tp_rank = 0
    embedding.tp_size = 1
    return embedding


def _current_config(model="Qwen4-35B-A3B-W4A8", revision="abc123"):
    """The vLLM config a PLE layer reads the store and the model id from."""
    config = type(
        "Config",
        (),
        {
            "engram_config": type("EngramConfig", (), {"shared_table_store": "/s"})(),
            "model_config": type(
                "ModelConfig", (), {"model": model, "revision": revision}
            )(),
        },
    )()
    return set_current_vllm_config(config)


def test_ple_rank_writes_the_table_it_created_and_publishes_it(tmp_path, monkeypatch):
    """The creator writes the table and publishes it once the model is loaded;
    the rank beside it maps the rows the other engine wrote, not its own."""
    monkeypatch.setattr(
        engram_ops, "_registered_host_tensor", _fake_registered_host_tensor
    )
    monkeypatch.setattr(
        engram_ops.current_platform,
        "get_accelerator_view_from_cpu_tensor",
        _fake_accelerator_view,
    )
    store = str(tmp_path)
    writer_writes, reader_writes = _WeightWrites(), _WeightWrites()
    rows = torch.ones(8, 64, dtype=torch.bfloat16)
    with (
        _current_config(),
        patch.object(PLEVocabParallelEmbedding, "weight_loader", writer_writes),
    ):
        writer = _bare_shared_embedding(store)
        weight = writer.allocate_embedding_weight(8, 64, torch.bfloat16)
        assert writer._shared_table is not None
        assert writer._shared_table.is_creator
        writer.weight_loader(weight, rows)
        assert writer_writes.calls == 1
        writer.finalize_shared_table()

    assert _table_files(store) == [
        engram_ops.shared_table_name(
            model="Qwen4-35B-A3B-W4A8",
            revision="abc123",
            param="model.layers.2.ngram_embedding",
            dtype=torch.bfloat16,
            shape=(8, 64),
            shard="etp0of1",
        )
    ]

    with (
        _current_config(),
        patch.object(PLEVocabParallelEmbedding, "weight_loader", reader_writes),
    ):
        reader = _bare_shared_embedding(store)
        mapped = reader.allocate_embedding_weight(8, 64, torch.bfloat16)
        assert reader._shared_table is not None
        assert not reader._shared_table.is_creator
        reader.weight_loader(mapped, torch.zeros(8, 64, dtype=torch.bfloat16))
        assert reader_writes.calls == 0
        reader.finalize_shared_table()
    # What this engine reads is what the other one wrote.
    assert torch.equal(mapped, rows)


def test_ple_rank_keeps_a_private_table_when_the_store_refuses(tmp_path, monkeypatch):
    """A store that cannot be used keeps the engine running, alone."""
    monkeypatch.setattr(
        engram_ops, "_registered_host_tensor", _fake_registered_host_tensor
    )
    monkeypatch.setattr(
        engram_ops, "_store_shortfall", lambda store, num_bytes: "no room"
    )
    private_writes, private_alloc = _WeightWrites(), _PrivateTable()
    with (
        _current_config(),
        patch.object(
            ple_ops.Qwen4ExpPLEPinnedHostEmbedding,
            "allocate_embedding_weight",
            private_alloc,
        ),
        patch.object(PLEVocabParallelEmbedding, "weight_loader", private_writes),
    ):
        writer = _bare_shared_embedding(str(tmp_path))
        weight = writer.allocate_embedding_weight(8, 64, torch.bfloat16)
        assert writer._shared_table is None
        assert private_alloc.calls == 1
        writer.weight_loader(weight, torch.ones(8, 64, dtype=torch.bfloat16))
        writer.finalize_shared_table()
    # A private table is loaded by every rank, as it was before.
    assert private_writes.calls == 1
