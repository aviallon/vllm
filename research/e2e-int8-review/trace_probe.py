"""Read-only probe of the c8-prof-1 whole-lifetime kernel trace.

Steps are cut at ``_gumbel_sample_kernel`` (one per decode step), the same
convention as the dispatch and band reports.  Prints the per-step kernel
inventory, the launch floor, and the ordered sequence of one layer so the
neighbours of every memset / copy / cast can be named.
"""

import csv
import os
import sys
from collections import defaultdict

CSV = (
    sys.argv[1]
    if len(sys.argv) > 1
    else ("~/.local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv")
)
OUT = sys.argv[2] if len(sys.argv) > 2 else "trace_probe.txt"
STEP_MARK = "_gumbel_sample_kernel"


def short(name: str) -> str:
    for cut in (
        "(int, ",
        "(float const*",
        "(unsigned short",
        "(signed char",
        "<unsigned int",
        "(int const*",
        "(__hip_bfloat16 const*",
    ):
        i = name.find(cut)
        if i > 0:
            return name[:i]
    return name[:70]


Row = tuple[int, int, str, str, int, int, int, int]
rows: list[Row] = []
with open(os.path.expanduser(CSV), newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    idx = {k: i for i, k in enumerate(header)}
    for cells in reader:
        if cells[idx["Kind"]] != "KERNEL_DISPATCH":
            continue
        rows.append(
            (
                int(cells[idx["Start_Timestamp"]]),
                int(cells[idx["End_Timestamp"]]),
                cells[idx["Queue_Id"]],
                cells[idx["Kernel_Name"]],
                int(cells[idx["Grid_Size_X"]]),
                int(cells[idx["Grid_Size_Y"]]),
                int(cells[idx["Grid_Size_Z"]]),
                int(cells[idx["Workgroup_Size_X"]]),
            )
        )
rows.sort()
with open(OUT, "w") as out:
    w = out.write
    w(f"rows {len(rows)}; span {(rows[-1][0] - rows[0][0]) / 1e9:.3f} s\n")

    # ---- steps -----------------------------------------------------------
    marks = [r for r in rows if STEP_MARK in r[3]]
    w(f"steps marked {len(marks)}\n")
    # every step of the lifetime, then keep only the pure c=8 decode steps:
    # 441 dense_gemm_n dispatches and no prefill-only kernel, the signature the
    # dispatch report uses (34 such steps in its window).
    steps = []
    pos = 0
    for a, b in zip(marks[:-1], marks[1:], strict=False):
        while pos < len(rows) and rows[pos][0] < a[0]:
            pos += 1
        j = pos
        while j < len(rows) and rows[j][0] < b[0]:
            j += 1
        steps.append(rows[pos:j])
        pos = j
    n_all = len(steps)
    steps = [
        s
        for s in steps
        if sum("dense_gemm_n_kernel" in r[3] for r in s) == 441
        and not any("chunk_" in r[3] or "recompute_w_u" in r[3] for r in s)
    ]
    n = len(steps)
    w(f"steps in lifetime {n_all}; pure c=8 decode steps analysed {n}\n\n")

    def inventory(
        sel: list[Row],
        title: str,
        top: int = 60,
    ) -> None:
        agg: defaultdict[str, list[float]] = defaultdict(lambda: [0, 0.0])
        for r in sel:
            k = short(r[3])
            agg[k][0] += 1
            agg[k][1] += (r[1] - r[0]) / 1e6
        tot = sum(v[1] for v in agg.values())
        w(f"\n== {title}: {tot / n:.3f} ms/step\n")
        w(f"{'kernel':64s} {'n/step':>8s} {'us/call':>9s} {'ms/step':>9s} {'%':>6s}\n")
        for k, (c, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
            w(
                f"{k[:64]:64s} {c / n:8.1f} {t / c * 1e3:9.2f} "
                f"{t / n:9.3f} {100 * t / tot:6.1f}\n"
            )

    allrows = [r for s in steps for r in s]
    inventory(allrows, "whole c=8 decode step")

    # ---- launch floor ----------------------------------------------------
    small = [(r[1] - r[0]) for r in allrows]
    for lim in (4, 5, 8, 12):
        sel = [d for d in small if d < lim * 1000]
        w(
            f"launches < {lim} us: {len(sel) / n:7.1f}/step, "
            f"{sum(sel) / 1e6 / n:.3f} ms/step\n"
        )
    big = sorted(small, reverse=True)[:40]
    w(f"40 longest calls in {n} steps (us): {[round(d / 1e3, 1) for d in big]}\n")

    # ---- copies / memsets / casts: neighbours ----------------------------
    keys = (
        "fillBuffer",
        "copyBuffer",
        "bfloat16_copy",
        "manual_unroll",
        "sigmoid_kernel",
        "vectorized_elementwise_kernel<4, at::na",
    )
    w("\n== per-queue count and mean duration of the small copy/memset/cast kernels\n")
    for key in keys:
        per_q: defaultdict[str, list[float]] = defaultdict(lambda: [0, 0.0])
        for ev in allrows:
            if key in ev[3]:
                per_q[ev[2]][0] += 1
                per_q[ev[2]][1] += ev[1] - ev[0]
        line = ", ".join(
            f"q{q}: {c / n:.1f}/step {t / c / 1e3:.2f} us"
            for q, (c, t) in sorted(per_q.items())
        )
        w(f"{key:40s} {line}\n")

    # the ordered list of ONE step, with gaps, to name each neighbour
    w("\n== one step in launch order (gap = us since the previous end on ANY queue)\n")
    s = steps[n // 2]
    prev_end = None
    for ev in s:
        d = (ev[1] - ev[0]) / 1e3
        gap = (ev[0] - prev_end) / 1e3 if prev_end is not None else 0.0
        prev_end = ev[1] if prev_end is None else max(prev_end, ev[1])
        flag = "  <--" if any(k in ev[3] for k in keys) else ""
        w(
            f"{gap:8.2f} {d:8.2f} q{ev[2]} "
            f"wg={ev[4] * ev[5] * ev[6] // max(ev[7], 1):5d} "
            f"{short(ev[3])[:70]}{flag}\n"
        )
