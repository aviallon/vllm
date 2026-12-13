#!/usr/bin/env python3
"""Group every `__amd_rocclr_copyBuffer` by its neighbourhood on the stream.

The key is (prev2, prev, self-grid, next, next2), so a blit can be named by the
op that feeds it.
"""

import argparse
import collections
import csv
import json

TARGET = "__amd_rocclr_copyBuffer"
STEPMARK = "_gumbel_sample_kernel"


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


def short(n):
    n = n.replace("void ", "").replace("at::native::", "")
    n = n.replace("std::array<char*, 1ul>", "arr").replace(
        ", std::array<char*, 1ul>", ""
    )
    return n[:72]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    with open(args.client) as fh:
        meta = json.load(fh)
    itl = meta["itl_ms"]["mean"]
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(args.steps * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    rows = load(args.trace, lo, hi)
    marks = [i for i, r in enumerate(rows) if STEPMARK in r[0]]
    nsteps = len(marks)

    by_stream = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_stream[r[3]].append(i)

    sig = collections.Counter()
    dur = collections.Counter()

    def at(idxs, k):
        return short(rows[idxs[k]][0]) if 0 <= k < len(idxs) else "-"

    for _stream, idxs in by_stream.items():
        for j, i in enumerate(idxs):
            r = rows[i]
            if TARGET not in r[0]:
                continue
            key = (
                at(idxs, j - 2),
                at(idxs, j - 1),
                f"{r[4]}/{r[5]}",
                at(idxs, j + 1),
                at(idxs, j + 2),
            )
            sig[key] += 1
            dur[key] += r[2] - r[1]

    print(f"copyBuffer signatures over {nsteps} steps")
    for key, c in sig.most_common(30):
        print(
            f"\n  n={c} ({c / nsteps:.2f}/step) grid={key[2]}"
            f"  total {dur[key] / 1e6 / nsteps:.4f} ms/step"
            f"  {dur[key] / c / 1e3:.2f} us/copy"
        )
        print(f"     -2 {key[0]}")
        print(f"     -1 {key[1]}")
        print(f"     >> COPY {key[2]}")
        print(f"     +1 {key[3]}")
        print(f"     +2 {key[4]}")


if __name__ == "__main__":
    main()
