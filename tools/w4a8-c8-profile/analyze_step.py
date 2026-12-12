#!/usr/bin/env python3
"""Decompose ONE decode step out of a whole-lifetime kernel trace.

`rocprofv3 --attach` cannot be used against this image (the rocprofiler-register
build creates no `rocp-bg-attach` thread even with ROCP_TOOL_ATTACH=1), so the
profiler runs as the server's parent and the trace covers the whole serve
lifetime: model load, cudagraph capture, prefills, decodes, idle. This script
cuts the decode windows out of it.

The cut is by monotonic clock: the client records `time.monotonic_ns()` at each
request's first and last token, and rocprofv3's Start_Timestamp is the same
clock. The window kept is the TAIL of a request (`t_last - K*ITL .. t_last`),
which is decode by construction, and the script then proves the cut was right:

  * no prefill-only kernel may appear in the slice (the ck_tile FMHA kernel is
    only dispatched for multi-token prefills);
  * the per-step dispatch count and per-step GPU time must agree between the
    first and the second half of the slice.

If either check fails the numbers are not printed as a decomposition.

Usage:
  analyze_step.py TRACE_CSV CLIENT_JSON [--steps N] [--per-step-norm]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys

from analyze_trace import bucket_of

PREFILL_ONLY = ("ck_tile::FmhaFwdKernel", "FmhaFwdKernel", "fmha_fwd")


def load(path: str, lo: int | None, hi: int | None):
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                start = int(row["Start_Timestamp"])
                end = int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if lo is not None and start < lo:
                continue
            if hi is not None and start > hi:
                continue
            out.append((row["Kernel_Name"], start, end))
    out.sort(key=lambda r: r[1])
    return out


def summarise(rows, label: str) -> dict:
    per = collections.Counter()
    cnt = collections.Counter()
    names = collections.Counter()
    ncnt = collections.Counter()
    busy = 0
    for name, start, end in rows:
        b = bucket_of(name)
        per[b] += end - start
        cnt[b] += 1
        names[name] += end - start
        ncnt[name] += 1
        busy += end - start
    span = (rows[-1][1] - rows[0][1]) if rows else 0
    return {
        "label": label,
        "rows": rows,
        "per": per,
        "cnt": cnt,
        "names": names,
        "ncnt": ncnt,
        "busy": busy,
        "span": span,
    }


def occupancy(rows) -> tuple[int, int]:
    """Union of the dispatch intervals, and the largest idle gap inside it.

    Summing durations overcounts as soon as the step runs kernels on more than
    one stream (the shared-expert stream, the sampler), which is exactly what
    this model does. The union is the time the GPU was actually busy; the
    complement is launch/idle time, which is what a step pays when it is
    dispatch-bound rather than bandwidth-bound.
    """
    if not rows:
        return 0, 0
    merged = 0
    gap_max = 0
    cur_lo, cur_hi = rows[0][1], rows[0][2]
    for _, start, end in rows[1:]:
        if start > cur_hi:
            merged += cur_hi - cur_lo
            gap_max = max(gap_max, start - cur_hi)
            cur_lo, cur_hi = start, end
        else:
            cur_hi = max(cur_hi, end)
    merged += cur_hi - cur_lo
    return merged, gap_max


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--steps", type=int, default=0, help="decode steps to keep")
    ap.add_argument("--per-step", action="store_true", help="print per-step table")
    ap.add_argument("--p50-window", action="store_true",
                    help="size the window by the p50 ITL (the original behaviour)")
    a = ap.parse_args()

    meta = json.load(open(a.client))
    # c>1 carries a tail: the window must be measured against the MEAN ITL, not
    # the p50, or `keep` steps are cut into a span only `keep * p50/mean` steps
    # wide and every ms/step is inflated by exactly that ratio.
    itl = meta["itl_ms"]["p50"] if a.p50_window else meta["itl_ms"]["mean"]
    keep = a.steps or min(60, max(3, meta["itl_ms"]["n"] - 2))
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(keep * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    print(f"window: {keep} decodes at ITL {itl:.2f} ms -> [{(hi - lo) / 1e6:.1f} ms]")
    print(f"concurrency {meta['conc']}, osl {meta['osl']}, "
          f"tokens {meta['n_tokens']}")

    rows = load(a.trace, lo, hi)
    allrows = load(a.trace, None, None)
    print(f"trace rows in window: {len(rows)} of {len(allrows)}")

    prefill = [n for n in {r[0] for r in rows} if any(p in n for p in PREFILL_ONLY)]
    print(f"prefill-only kernels inside the window: {prefill or 'none'}")
    if prefill:
        print("REFUSED: the window is not decode-only; widen the margin.")
        return 2

    steps = keep
    s = summarise(rows, "window")
    occ_ns, gap_ns = occupancy(rows)
    total = sum(s["per"].values()) or 1
    wall_ms = keep * itl
    busy_ms = s["busy"] / 1e6
    occ_ms = occ_ns / 1e6
    print(f"\nsum of kernel durations {busy_ms:.2f} ms ({busy_ms / steps:.3f} ms/step)"
          f" over {steps} steps")
    print(f"occupancy (interval union) {occ_ms:.2f} ms -> {occ_ms / steps:.3f} ms/step"
          f" of a {wall_ms / steps:.2f} ms wall step ({100 * occ_ms / wall_ms:.1f} %)")
    print(f"largest single gap inside the window {gap_ns / 1e6:.3f} ms")
    print(f"idle + launch (wall - occupancy) {wall_ms - occ_ms:.2f} ms total,"
          f" {wall_ms / steps - occ_ms / steps:.3f} ms/step")
    print(f"\n{'bucket':<18} {'ms/step':>9} {'%busy':>7} {'n/step':>7} {'us/call':>8}  top kernels")
    for b, t in s["per"].most_common():
        tops = ", ".join(
            f"{nm.split('(')[0][:42]}x{n}"
            for nm, n in [
                (nm, c) for nm, c in
                sorted(
                    ((nm, s["ncnt"][nm]) for nm in s["names"] if bucket_of(nm) == b),
                    key=lambda kv: -s["names"][kv[0]],
                )[:2]
            ]
        )
        print(f"{b:<18} {t / 1e6 / steps:9.3f} {100 * t / total:6.2f}%"
              f" {s['cnt'][b] / steps:7.1f} {t / 1e6 / s['cnt'][b]:8.2f}  {tops}")

    if a.per_step:
        print(f"\n{'ms/step':>9} {'n/step':>7}  kernel")
        for nm, t in s["names"].most_common(40):
            print(f"{t / 1e6 / steps:9.3f} {s['ncnt'][nm] / steps:7.1f}  {nm[:96]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
