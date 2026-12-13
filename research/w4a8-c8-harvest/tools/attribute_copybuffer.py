#!/usr/bin/env python3
"""Attribute `__amd_rocclr_copyBuffer` dispatches to their place in a decode step.

The kernel trace has no attribution column for the rocclr blits, so we read the
dispatch neighbourhood: for each copyBuffer row, what ran just before and just
after it on the same stream, its grid, its bytes (grid x workgroup), and which
step of the traced window it belongs to. Decode window is cut exactly as
tools/w4a8-c8-profile/analyze_step.py cuts it (client JSON, mean ITL).

Usage: attribute_copybuffer.py TRACE CLIENT_JSON [--steps 30]
"""

import argparse
import collections
import csv
import json
import statistics

TARGET = "__amd_rocclr_copyBuffer"
STEPMARK = "_gumbel_sample_kernel"

COLS = [
    "Kernel_Name",
    "Start_Timestamp",
    "End_Timestamp",
    "Stream_Id",
    "Grid_Size_X",
    "Grid_Size_Y",
    "Grid_Size_Z",
    "Workgroup_Size_X",
    "Workgroup_Size_Y",
    "Workgroup_Size_Z",
    "Kind",
]


def load(path, lo, hi):
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                start = int(row["Start_Timestamp"])
                end = int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if lo is not None and start < lo:
                continue
            if hi is not None and start > hi:
                continue
            out.append(
                (
                    row["Kernel_Name"],
                    start,
                    end,
                    row["Stream_Id"],
                    int(row["Grid_Size_X"]),
                    int(row["Workgroup_Size_X"]),
                )
            )
    out.sort(key=lambda r: r[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    with open(args.client) as fh:
        meta = json.load(fh)
    itl = meta["itl_ms"]["mean"]
    keep = args.steps
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(keep * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    print(f"window {keep} steps at ITL {itl:.2f} ms -> [{(hi - lo) / 1e6:.1f} ms]")

    rows = load(args.trace, lo, hi)
    print(f"rows in window: {len(rows)}")

    marks = [i for i, r in enumerate(rows) if STEPMARK in r[0]]
    print(
        f"step marks ({STEPMARK}): {len(marks)} -> counted steps = {len(marks)}"
    )

    # row i belongs to step k while marks[k] <= i < marks[k+1]
    step_of = [0] * len(rows)
    k = 0
    for i in range(len(rows)):
        while k + 1 < len(marks) and i >= marks[k + 1]:
            k += 1
        step_of[i] = k
    nsteps = len(marks)

    n = collections.Counter()
    t = collections.Counter()
    for name, s, e, *_ in rows:
        n[name] += 1
        t[name] += e - s
    print(
        f"\ncopyBuffer: {n[TARGET]} rows -> {n[TARGET] / nsteps:.2f}/step,"
        f" {t[TARGET] / nsteps / 1e6:.4f} ms/step"
    )

    # per-stream sequence for the before/after reading
    by_stream = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_stream[r[3]].append(i)

    pairs = collections.Counter()
    grids = collections.Counter()
    durs = []
    steps_seen = collections.Counter()
    per_step_count = collections.Counter()
    for _stream, idxs in by_stream.items():
        for j, i in enumerate(idxs):
            r = rows[i]
            if TARGET not in r[0]:
                continue
            prev = rows[idxs[j - 1]] if j > 0 else None
            nxt = rows[idxs[j + 1]] if j + 1 < len(idxs) else None
            pn = prev[0].split("(")[0][:44] if prev else "-"
            nn = nxt[0].split("(")[0][:44] if nxt else "-"
            pairs[(pn, nn)] += 1
            grids[(r[4], r[5])] += 1
            durs.append(r[2] - r[1])
            steps_seen[step_of[i]] += 1
            per_step_count[step_of[i]] += 1

    print(
        f"copyBuffer duration: median {statistics.median(durs) / 1e3:.2f} us,"
        f" mean {statistics.mean(durs) / 1e3:.2f} us,"
        f" total {sum(durs) / 1e9:.3f} ms over {len(durs)}"
    )
    print(f"steps covered by copyBuffer: {len(steps_seen)}")
    print(
        f"per-step counts: min {min(per_step_count.values())},"
        f" max {max(per_step_count.values())},"
        f" mean {statistics.mean(per_step_count.values()):.1f}"
    )

    print("\n(prev, next) on the same stream  [count]:")
    for (pn, nn), c in pairs.most_common(20):
        print(f"  {c:5d}  {pn:<44} -> {TARGET} -> {nn}")

    print("\ngrid = (Grid_Size_X, Workgroup_Size_X)  [count]  => elems:")
    for (g, w), c in grids.most_common(15):
        print(f"  {c:5d}  grid={g:<7} wg={w:<4} elems={g * w}")

    # one step's context around each grid size, full names
    def full(nm):
        return nm[:110]

    print("\ncontext of the first copy of each grid class (same step, same stream):")
    shown = set()
    for _stream, idxs in by_stream.items():
        for j, i in enumerate(idxs):
            r = rows[i]
            if TARGET not in r[0]:
                continue
            key = f"{r[4]}/{r[5]}"
            if key in shown:
                continue
            shown.add(key)
            print(
                f"\n  grid={key}  step={step_of[i]}  stream={_stream}"
                f"  dur={((r[2] - r[1]) / 1e3):.2f} us"
            )
            for k in range(max(0, j - 6), min(len(idxs), j + 7)):
                rr = rows[idxs[k]]
                tag = ">>" if k == j else "  "
                print(f"   {tag} {(rr[2] - rr[1]) / 1e3:8.2f}us  {full(rr[0])}")


if __name__ == "__main__":
    main()
