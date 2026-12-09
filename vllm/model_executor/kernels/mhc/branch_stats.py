# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which branch of the delayed mHC seam each call takes, counted per process.

The seam's dispatch is a chain of shape predicates, so "the fused seam is
enabled" does not mean "every seam is fused": the model-entry seam and any
shape the fused k-loop cannot tile still leave for another branch, and without
a count that proportion is inferred rather than observed. These counts become
one log line per process, emitted once a full backbone pass has been seen --
one line per call would flood the log and add work inside the step it is
counting.

The counts are Python-side dispatches. A decode step served by a replayed CUDA
graph does not re-enter the op, so the line describes the dispatch of the pass
that was observed (warmup, capture or the first eager step), not a per-step
tally.
"""

# The seam's exit points, in the order the dispatch tries them. A new branch
# must be named here: an unnamed one is refused rather than silently counted
# under a neighbour.
BRANCHES = (
    "fused_seam",
    "aiter_fused_seam",
    "aiter_delayed",
    "tilelang",
    "native",
)

# 40 layers x 2 seams: one backbone pass, i.e. one step's worth of dispatch.
SEAMS_PER_STEP = 80

_counts: dict[str, int] = {}
_total = 0
_reported = False


def reset() -> None:
    """Forget the counts (a new measurement window, and the unit tests)."""
    global _total, _reported
    _counts.clear()
    _total = 0
    _reported = False


def counts() -> dict[str, int]:
    """The counts so far, every branch present (zero included)."""
    return {branch: _counts.get(branch, 0) for branch in BRANCHES}


def record(branch: str) -> str | None:
    """Count one seam call; return the summary to log once per process.

    None on every call but the one that completes the first backbone pass.
    """
    global _total, _reported
    if branch not in BRANCHES:
        raise ValueError(f"unknown mHC seam branch {branch!r}, not in {BRANCHES}")
    _counts[branch] = _counts.get(branch, 0) + 1
    _total += 1
    if _reported or _total < SEAMS_PER_STEP:
        return None
    _reported = True
    return "mhc seam dispatch: " + " ".join(
        f"branche={name} appels={_counts.get(name, 0)}" for name in BRANCHES
    )
