# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The per-branch seam counter: it must count, and it must log exactly once.

CPU-only: the counter is plain Python and the assertion that matters is the
one-shot rule -- a line per call would flood the log and add work inside the
step it measures.
"""

import pytest

pytest.importorskip("torch")

from vllm.model_executor.kernels.mhc import branch_stats  # noqa: E402


def setup_function():
    branch_stats.reset()


def test_counts_every_branch_and_reports_once():
    branch_stats.reset()
    lines = []
    # One backbone pass of the shape the model shows: the fused seam takes all
    # but the model-entry seam, which falls to TileLang.
    for _ in range(branch_stats.SEAMS_PER_STEP - 1):
        lines.append(branch_stats.record("fused_seam"))
    assert branch_stats.counts() == {
        "fused_seam": branch_stats.SEAMS_PER_STEP - 1,
        "aiter_delayed": 0,
        "tilelang": 0,
        "native": 0,
    }
    # Nothing is logged before a full pass has been seen.
    assert [line for line in lines if line is not None] == []

    summary = branch_stats.record("tilelang")
    assert summary is not None
    assert branch_stats.counts()["tilelang"] == 1
    for name in branch_stats.BRANCHES:
        assert f"branche={name} appels=" in summary

    # And exactly once: the next pass returns no summary.
    for _ in range(branch_stats.SEAMS_PER_STEP):
        assert branch_stats.record("fused_seam") is None

    branch_stats.reset()
    assert branch_stats.counts() == dict.fromkeys(branch_stats.BRANCHES, 0)


def test_an_unnamed_branch_is_refused():
    branch_stats.reset()
    with pytest.raises(ValueError, match="unknown mHC seam branch"):
        branch_stats.record("aiter_fused")
    assert branch_stats.counts() == dict.fromkeys(branch_stats.BRANCHES, 0)
