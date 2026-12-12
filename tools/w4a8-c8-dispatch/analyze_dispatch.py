#!/usr/bin/env python3
"""Where a c=8 decode step's time goes *between* and *inside* its launches.

`analyze_step.py` prices buckets by summing kernel durations. That cannot see
the two things this asks about:

  * the holes BETWEEN launches — time no kernel is running anywhere;
  * the under-fill INSIDE a launch — a dense call on 68 workgroups runs 3.3x
    longer than the same loads on 288, and its duration is charged to the
    bucket as if the machine had been busy.

One trace, no GPU. Steps are cut at `_gumbel_sample_kernel` (exactly one per
forward) and only COMPLETE steps are averaged, because a window cut by the
client's clock is ragged at both ends: in the reference trace every complete
step is 1646 dispatches / 441 dense calls / 80 MoE gemms, so averaging the
window over a step count inflates every ms/step by the ragged fraction
(`REPORT.md` §1.1 recorded the same defect and fixed it only for its own
table).

The trace's grid columns are in THREADS, not workgroups: all 884 595 rows have
Grid_Size divisible by Workgroup_Size on every axis, and
`dense_gemm_n_kernel<1,1,2>` on `hc.inject` reports (4352, 4) where its plan is
(17 row blocks, 4 k-splits) x 256 threads. That resolves the reconciliation
`research/w4a8-c8-band/REPORT.md` §8.9 recorded as open.

Usage:
  analyze_dispatch.py gaps    TRACE CLIENT [--keep N]
  analyze_dispatch.py occ     TRACE CLIENT [--keep N]
  analyze_dispatch.py ceiling TRACE CLIENT [--keep N]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys

CU = 104               # MI210 CUs
WAVES_PER_CU = 4       # one wave per SIMD: the basis the campaign's 416 uses
RESIDENT_WAVES = CU * WAVES_PER_CU
PEAK_GBS = 1600.0

# Measured streaming curve of this part: a 64 MB read with G workgroups
# (`kBw` in csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip, session dense-3).
KBW = [(1, 10.5), (2, 18.6), (4, 38.4), (8, 73.2), (13, 126.8), (26, 263.1),
       (52, 528.4), (104, 1034.3), (208, 1426.6), (416, 1478.2), (832, 1464.3)]

# The path-N plan table (`kPlanN`, idem) decoded back to launch geometry:
# name, M, K, mt, u, split-K, and the per-step repeat count the trace shows.
#   rows per workgroup = 16*mt, gm = ceil(M / (16*mt)), grid = (gm, ks)
#   n = 8 -> NT = 1 for every row (make_plan: (n <= 16) ? 1 : 2)
# `n_expected` is the model's own call count at c=8 (40 layers, 30 GDN /
# 10 QSA, 2 hyper-connection injections per layer); it is checked against the
# measured count rather than assumed.
FAMILIES = [
    ("hc.inject", 272, 8192, 1, 2, 4, 80),
    ("hc.up", 8192, 256, 2, 2, 1, 80),
    ("mixer.down", 256, 8192, 1, 4, 4, 40),
    ("mlp.gate", 256, 2048, 1, 4, 4, 40),
    ("mlp.shared_expert_gate", 1, 2048, 1, 4, 1, 40),
    ("mlp.shared_expert.gate_up", 512, 2048, 2, 4, 4, 40),
    ("mlp.shared_expert.down", 2048, 256, 1, 2, 1, 40),
    ("gdn.in_proj_qkvz", 6144, 2048, 2, 8, 1, 30),
    ("gdn.in_proj_b_a", 32, 2048, 1, 2, 8, 30),
    ("gdn.out_proj", 2048, 2048, 2, 4, 4, 40),
    ("qsa.qkv_proj", 4608, 2048, 2, 8, 2, 10),
    ("qsa.index_qk_proj", 640, 2048, 1, 8, 2, 10),
    ("ple.kv_proj", 10240, 2048, 2, 8, 2, 1),
    ("lm_head", 124160, 2048, 2, 8, 1, 1),
]

STEP_KERNEL = "_gumbel_sample_kernel"
PREFILL_ONLY = ("ck_tile::FmhaFwdKernel", "FmhaFwdKernel", "fmha_fwd")

# lm_head is the in-serving roofline control: one 508.6 MB cold read per step,
# 3880 workgroups, and the trace measures how long it takes.
LMHEAD_KB = 124160 * 2048 * 2 / 1e6


def bw_at(g: int) -> float:
    if g <= KBW[0][0]:
        return KBW[0][1]
    for i in range(1, len(KBW)):
        if g <= KBW[i][0]:
            (g0, b0), (g1, b1) = KBW[i - 1], KBW[i]
            return b0 + (g - g0) / (g1 - g0) * (b1 - b0)
    return KBW[-1][1]


def geo() -> dict:
    out = {}
    for name, m, k, mt, u, ks, n in FAMILIES:
        gm = (m + 16 * mt - 1) // (16 * mt)
        out[(mt, 1, u, gm, ks)] = (name, m, k, n)
    return out


GEO = geo()


def window(client: str, keep: int | None):
    with open(client) as fh:
        meta = json.load(fh)
    keep = keep or 34
    step = meta["itl_ms"]["p50"]
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(keep * step * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    return lo, hi, meta


def load(trace: str, lo: int, hi: int):
    out = []
    with open(trace, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (lo <= s <= hi):
                continue
            out.append({
                "name": r["Kernel_Name"], "s": s, "e": e,
                "q": r["Queue_Id"],
                "gx": int(r["Grid_Size_X"]) // int(r["Workgroup_Size_X"]),
                "gy": int(r["Grid_Size_Y"]) // int(r["Workgroup_Size_Y"]),
                "gz": int(r["Grid_Size_Z"]) // int(r["Workgroup_Size_Z"]),
            })
    out.sort(key=lambda r: r["s"])
    return out


def params(name: str) -> tuple:
    if "dense_gemm_n_kernel" not in name or "<" not in name:
        return ()
    return tuple(int(x) for x in
                 name.split("<", 1)[1].split(">", 1)[0].split(","))


def steps(rows) -> list:
    """Complete decode steps, cut at the sampler (one launch per forward)."""
    cuts = [i for i, r in enumerate(rows) if STEP_KERNEL in r["name"]]
    segs = [rows[a + 1:b + 1] for a, b in zip(cuts, cuts[1:])]
    if not segs:
        return []
    sig = [sum(1 for r in s if "dense_gemm_n_kernel" in r["name"]) for s in segs]
    want = collections.Counter(sig).most_common(1)[0][0]
    keep = [s for s, k in zip(segs, sig) if k == want]
    print(f"steps: {len(segs)} cuts, {len(keep)} complete (signature {want} dense"
          f" calls/step); ragged steps at the window edges are dropped")
    return keep


def union(rows):
    """The GPU's busy time, and every hole in it."""
    cur_lo, cur_hi = rows[0]["s"], rows[0]["e"]
    merged, holes = 0, []
    for r in rows[1:]:
        if r["s"] > cur_hi:
            merged += cur_hi - cur_lo
            holes.append((r["s"] - cur_hi, cur_lo))
            cur_lo, cur_hi = r["s"], r["e"]
        else:
            cur_hi = max(cur_hi, r["e"])
    merged += cur_hi - cur_lo
    return merged, holes


# --- gaps -----------------------------------------------------------------
def cmd_gaps(steps_):
    n = len(steps_)
    spans = [(s[-1]["e"] - s[0]["s"]) / 1e6 for s in steps_]
    spans.sort()
    print(f"\nwall step median {spans[n // 2]:.3f} ms over {n} steps;"
          f" mean {sum(spans) / n:.3f}, p99 {spans[int(0.99 * n)]:.2f},"
          f" min {spans[0]:.2f}, max {spans[-1]:.2f}")
    print("  per-step spans (ms): " + " ".join(f"{x:.2f}" for x in sorted(spans)))

    mean = sum(spans) / n
    busy = sum(r["e"] - r["s"] for s in steps_ for r in s) / 1e6 / n
    u = [union(s) for s in steps_]
    occ = sum(x[0] for x in u) / 1e6 / n
    print(f"mean step {mean:.3f} ms; sum of kernel durations {busy:8.3f} ms/step"
          f"  ({busy / mean * 100:.1f} % of it -- two queues overlap)")
    print(f"GPU busy (interval union) {occ:7.3f} ms/step  ({occ / mean * 100:.1f} %)")
    print(f"GPU idle                  {mean - occ:7.3f} ms/step"
          f"  ({(mean - occ) / mean * 100:.1f} %)   <- every launch hole in the"
          f" step, on every queue together")

    holes = [h for _, hh in u for h, _ in hh]
    holes.sort(reverse=True)
    print(f"idle is {len(holes) / n:.0f} holes/step: "
          + ", ".join(f"{h / 1e3:.0f} us" for h in holes[:6])
          + f" ... p50 {holes[len(holes) // 2] / 1e3:.1f} us")
    big = sum(h for h in holes if h > 100e3)
    print(f"  the {sum(1 for h in holes if h > 100e3)} holes >100 us carry"
          f" {big / 1e6 / n:.3f} ms/step of the {sum(holes) / 1e6 / n:.3f};"
          f" every other hole in the step is a few microseconds wide")

    # per queue: a queue is serialised, so a hole on it is a bubble -- but only
    # if no other queue is running, which is why the union above is the truth.
    print(f"\nlaunch bubbles per queue (upper bound: a hole on one queue can be"
          f" covered by another)\n  {'q':>3} {'disp/step':>10} {'holes/step':>11}"
          f" {'ms/step':>9} {'p50 us':>8} {'max us':>8}  dense?")
    for q in sorted({r["q"] for s in steps_ for r in s}, key=int):
        allq = [r for s in steps_ for r in s if r["q"] == q]
        g, dq = [], 0
        for s in steps_:
            rs = [r for r in s if r["q"] == q]
            dq += sum(1 for r in rs if "dense_gemm_n_kernel" in r["name"])
            g += [b["s"] - a["e"] for a, b in zip(rs, rs[1:]) if b["s"] > a["e"]]
        g.sort()
        print(f"  {q:>3} {len(allq) / n:10.1f} {len(g) / n:11.1f}"
              f" {sum(g) / 1e6 / n:9.3f}"
              f" {(g[len(g) // 2] / 1e3 if g else 0):8.2f}"
              f" {(g[-1] / 1e3 if g else 0):8.1f}  {dq / n:.0f}/step")

    # the dense family's own holes: between consecutive dense calls the step
    # runs everything else, so this is structural, not recoverable
    gap_tot = idle_in = 0
    calls = 0
    for s in steps_:
        dense = [r for r in s if "dense_gemm_n_kernel" in r["name"]]
        calls += len(dense)
        for a, b in zip(dense, dense[1:]):
            hole = b["s"] - a["e"]
            if hole <= 0:
                continue
            gap_tot += hole
            for h, lo_ in union(s)[1]:
                over = min(lo_ + h, b["s"]) - max(lo_, a["e"])
                idle_in += max(0, over)
    print(f"\ndense family, {calls / n:.0f} calls/step,"
          f" {dense_ms(steps_):.3f} ms/step of kernel time")
    print(f"  holes between consecutive dense calls {gap_tot / 1e6 / n:7.3f} ms/step"
          f" -- but the GPU is idle in only {idle_in / 1e6 / n:.3f} ms/step of"
          f" them; the rest is the MoE, attention and the rest of the graph running"
          f" in that window")
    print("  so removing a dense LAUNCH buys its own duration and nothing more:"
          " the step's dead time is not where the dense bucket's cost is")


# --- occupancy per launch geometry ---------------------------------------
def by_geometry(steps_) -> dict:
    n = len(steps_)
    grp = collections.defaultdict(lambda: {"n": 0, "t": 0, "wg": 0})
    for s in steps_:
        for r in s:
            p = params(r["name"])
            if p == ():
                continue
            g = grp[p + (r["gx"], r["gy"])]
            g["n"] += 1
            g["t"] += r["e"] - r["s"]
            g["wg"] = r["gx"] * r["gy"] * r["gz"]
    for g in grp.values():
        g["n"] /= n
        g["t"] /= n
    return grp


def fam_of(key):
    return GEO.get(key)


def cmd_occ(steps_):
    grp = by_geometry(steps_)
    print(f"\n{distinct(grp)} launch geometries,"
          f" {sum(g['n'] for g in grp.values()):.0f} dense calls/step")
    print(f"resident capacity {RESIDENT_WAVES} waves = {CU} CU x {WAVES_PER_CU};"
          f" a 256-thread workgroup is 4 waves, so {CU} workgroups fill it\n")
    hdr = (f"{'family':<26} {'mt':>2} {'wg':>5} {'waves':>6} {'fill':>5}"
           f" {'n/step':>6} {'us':>7} {'ms/step':>8} {'MB':>7} {'GB/s':>6}"
           f" {'GB/s@G':>7} {'%':>4} {'exp':>4}")
    print(hdr)
    print("-" * len(hdr))
    tm = tn = tb = 0.0
    for key, g in sorted(grp.items(), key=lambda kv: -kv[1]["t"]):
        mt, nt, u, gx, gy = key
        hits = GEO.get(key)
        if hits:
            fam, m, k, exp = hits
            mb = m * k * 2 / 1e6
        else:
            fam, mb, exp = "?", 0.0, 0
        waves = g["wg"] * 4
        us = g["t"] / g["n"] / 1e3
        gbs = (mb * 1e6) / (g["t"] / g["n"]) if mb else 0.0
        tm += g["t"] / 1e6
        tn += g["n"]
        tb += mb * g["n"]
        print(f"{fam:<26} {mt:>2} {g['wg']:>5} {waves:>6} {waves / RESIDENT_WAVES:5.0%}"
              f" {g['n']:6.1f} {us:7.2f} {g['t'] / 1e6:8.3f} {mb:7.2f} {gbs:6.0f}"
              f" {bw_at(g['wg']):7.0f} {gbs / bw_at(g['wg']):4.0%} {exp:>4}")
    print("-" * len(hdr))
    print(f"{'TOTAL':<26} {'':>2} {'':>5} {'':>6} {'':>5} {tn:6.1f} {'':>7}"
          f" {tm:8.3f} {tb:7.2f} {tb / tm:6.0f}")
    print(f"\n{tb / 1e3:.3f} GB/step over {tm:.3f} ms = {tb / tm:.0f} GB/s"
          f"  ({tb / tm / PEAK_GBS:.0%} of the part's 1.6 TB/s)")
    small = {k: v for k, v in grp.items() if v["wg"] < CU}
    print(f"launches too small to put a workgroup on every CU (<{CU} wg):"
          f" {sum(v['n'] for v in small.values()):.0f} calls/step,"
          f" {sum(v['t'] for v in small.values()) / 1e6:.3f} ms/step"
          f" ({sum(v['t'] for v in small.values()) / 1e6 / tm:.0%} of the bucket)")
    half = {k: v for k, v in grp.items() if v["wg"] * 4 < RESIDENT_WAVES / 2}
    print(f"and below half the machine's {RESIDENT_WAVES} waves"
          f" (<{RESIDENT_WAVES // 8} wg of 256):"
          f" {sum(v['n'] for v in half.values()):.0f} calls/step,"
          f" {sum(v['t'] for v in half.values()) / 1e6:.3f} ms/step"
          f" ({sum(v['t'] for v in half.values()) / 1e6 / tm:.0%})")


def distinct(grp):
    return len(grp)


# --- every family in the step --------------------------------------------
def cmd_all(steps_):
    """Occupancy census for the whole step, not just the dense bucket.

    Same question one bucket out: a launch that cannot put a workgroup on every
    CU finishes on latency, and its duration is charged to its bucket as if the
    machine had been busy.
    """
    n = len(steps_)
    grp = collections.defaultdict(lambda: {"n": 0, "t": 0, "wg": []})
    for s in steps_:
        for r in s:
            g = grp[r["name"]]
            g["n"] += 1
            g["t"] += r["e"] - r["s"]
            g["wg"].append(r["gx"] * r["gy"] * r["gz"])
    print(f"\n{'ms/step':>8} {'%step':>6} {'n/step':>7} {'us/call':>8} {'wg':>6}"
          f" {'fill':>6}  kernel")
    tm = sum(g["t"] for g in grp.values()) / 1e6 / n
    for name, g in sorted(grp.items(), key=lambda kv: -kv[1]["t"])[:28]:
        wg = sorted(g["wg"])[len(g["wg"]) // 2]
        ms = g["t"] / 1e6 / n
        print(f"{ms:8.3f} {ms / tm * 100:5.1f}% {g['n'] / n:7.1f}"
              f" {g['t'] / g['n'] / 1e3:8.2f} {wg:6d} {wg * 4 / RESIDENT_WAVES:5.0%}"
              f"  {name.split('(')[0][:64]}")
    small = [(name, g) for name, g in grp.items()
             if sorted(g["wg"])[len(g["wg"]) // 2] < CU]
    st = sum(g["t"] for _, g in small) / 1e6 / n
    print(f"\nlaunches below {CU} workgroups (cannot fill every CU):"
          f" {len(small)} kernels, {st:.3f} ms/step = {st / tm:.0%} of the step's"
          f" {tm:.3f} ms of kernel time")


# --- which launches could legally merge ----------------------------------
def cmd_pairs(steps_):
    """Every consecutive dense pair, classified by what is between them.

    A merge saves wall time only when the two calls are serialised AND the
    second does not depend on the first. The trace says which is which without
    reading the model: nothing between the two (back-to-back), the second
    already running while the first does (the graph parallelised them, so
    pooling buys nothing), or other kernels between them (a dependency the
    grouped launch would have to honour, i.e. it cannot merge them).
    """
    n = len(steps_)
    cat = collections.defaultdict(collections.Counter)
    dur = collections.defaultdict(collections.Counter)
    for s in steps_:
        dense = [r for r in s if "dense_gemm_n_kernel" in r["name"]]
        for a, b in zip(dense, dense[1:]):
            ka = GEO.get(params(a["name"]) + (a["gx"], a["gy"]))
            kb = GEO.get(params(b["name"]) + (b["gx"], b["gy"]))
            key = (f"{ka[0] if ka else '?'} -> {kb[0] if kb else '?'}")
            between = [r for r in s if a["e"] <= r["s"] < b["s"]]
            c = ("already parallel" if b["s"] < a["e"]
                 else "back-to-back" if not between else "dependency")
            cat[c][key] += 1
            dur[c][key] += b["e"] - b["s"]
    tot = sum(sum(v.values()) for v in cat.values())
    print(f"\nconsecutive dense pairs: {tot / n:.1f}/step")
    order = ("back-to-back", "already parallel", "dependency")
    for c in order:
        v = sum(cat[c].values())
        print(f"\n  {c}: {v / n:6.1f}/step ({v / tot:.0%} of pairs), the second"
              f" call's duration {sum(dur[c].values()) / 1e6 / n:6.3f} ms/step")
        for k, x in cat[c].most_common(8):
            print(f"      {k:<54} {x / n:6.1f}/step"
                  f"  {dur[c][k] / 1e6 / n:6.3f} ms/step")
    merge = sum(cat["back-to-back"].values())
    mt = sum(dur["back-to-back"].values()) / 1e6 / n
    print(f"\n  ONLY the back-to-back pairs are poolable, and {merge / n:.0f}"
          f" launches/step is all the dependency graph allows. Their second"
          f" calls total {mt:.3f} ms/step, which bounds what a grouped dispatch"
          f" of them can remove -- not the bucket's {dense_ms(steps_):.3f} ms.")
    print(f"  {sum(cat['already parallel'].values()) / n:.0f} pairs/step are"
          f" already running concurrently: pooling those would make it slower.")


# --- the ceiling ----------------------------------------------------------
def fit(grp):
    """Least squares t_us = a + b * bytes, weighted by calls, over the 11
    geometries: `a` is what a launch costs whatever it reads, `1/b` is the
    marginal streaming rate it reaches when the bytes are large enough."""
    pts = []
    for key, g in grp.items():
        hits = GEO.get(key)
        if not hits or g["n"] == 0:
            continue
        mb = hits[1] * hits[2] * 2 / 1e6
        pts.append((mb, g["t"] / g["n"] / 1e3, g["n"]))
    sw = sum(w for _, _, w in pts)
    mx = sum(w * x for x, _, w in pts) / sw
    my = sum(w * y for _, y, w in pts) / sw
    sxx = sum(w * (x - mx) ** 2 for x, _, w in pts)
    sxy = sum(w * (x - mx) * (y - my) for x, y, w in pts)
    b = sxy / sxx
    a = my - b * mx
    ss = sum(w * (y - (a + b * x)) ** 2 for x, y, w in pts)
    st = sum(w * (y - my) ** 2 for _, y, w in pts)
    return a, b, 1 - ss / st


def dense_ms(steps_) -> float:
    return sum(r["e"] - r["s"] for s in steps_ for r in s
               if "dense_gemm_n_kernel" in r["name"]) / 1e6 / len(steps_)


def mean_step(steps_) -> float:
    return sum((s[-1]["e"] - s[0]["s"]) for s in steps_) / len(steps_) / 1e6


def lmhead(steps_):
    """lm_head is the in-serving control: the same cold stream, a wide grid."""
    n = len(steps_)
    t = sum(r["e"] - r["s"] for s in steps_ for r in s
            if "Cijk_" in r["name"] and "MT96x32x64" in r["name"])
    c = sum(1 for s in steps_ for r in s
            if "Cijk_" in r["name"] and "MT96x32x64" in r["name"])
    return t / n / 1e6, c / n, LMHEAD_KB


def cmd_ceiling(steps_, itl_served=18.75):
    grp = by_geometry(steps_)
    n_dense = sum(g["n"] for g in grp.values())
    t_dense = sum(g["t"] for g in grp.values()) / 1e6
    bytes_gb = sum((GEO[k][1] * GEO[k][2] * 2 / 1e6) * g["n"]
                   for k, g in grp.items() if k in GEO) / 1e3
    a, b, r2 = fit(grp)
    lm_ms, lm_calls, lm_kb = lmhead(steps_)
    lm_gbs = lm_kb / lm_ms          # MB / ms = GB/s

    print("\ndense bucket (the 441 `dense_gemm_n_kernel` calls):")
    print(f"  {n_dense:.0f} calls, {t_dense:.3f} ms/step, {bytes_gb:.3f} GB/step,"
          f" {bytes_gb / t_dense * 1e3:.0f} GB/s")
    print(f"\ntwo-term fit over the 11 geometries (calls-weighted, r2={r2:.3f}):")
    print(f"  t = {a:.2f} us + bytes / {1 / b * 1e3:.0f} GB/s")
    print(f"  -> {n_dense * a / 1e3:.3f} ms/step of the {t_dense:.3f} is paid per"
          f" LAUNCH whatever the call reads ({n_dense * a / 1e3 / t_dense:.0%}),"
          f" and {bytes_gb / (1 / b * 1e3) * 1e3:.3f} ms/step is the stream")
    print(f"\nthe in-serving control: lm_head, ONE call, {lm_kb:.1f} MB, 3880"
          f" workgroups, cold, same step:")
    print(f"  {lm_ms:.3f} ms/step for {lm_calls:.2f} calls"
          f" -> {lm_gbs:.0f} GB/s. That is the rate this step reaches when the"
          f" work per launch is large")

    # A grouped dispatch pools N calls into one launch: the per-launch term is
    # paid N times instead of 441, and the stream keeps whichever rate it can
    # reach. The number of groups left is the dependency graph's, not a choice
    # (see `report` in the .md): the layer chain admits about 5-6.
    def grouped(ngroups: int, gbs: float) -> float:
        return ngroups * a / 1e3 + bytes_gb / gbs * 1e3

    rates = [("fit marginal", 1 / b * 1e3),
             ("lm_head in serving", lm_gbs),
             ("probe grid 208", 1426.6),
             ("probe grid 416", 1478.2)]
    counts = [("441 (today)", 441),
              ("361: the 80 legal merges of `pairs`", 361),
              ("~240: a per-layer regrouping", 240),
              ("40: one per layer (megakernel)", 40),
              ("1: one per step (megakernel)", 1)]
    print(f"\nwhat the bucket costs as the launches are pooled. Per-launch term"
          f" {a:.2f} us (from the fit); stream {bytes_gb:.3f} GB.\n")
    hdr = f"  {'groups left':<28}" + "".join(f" {n:>18}" for n, _ in rates)
    print(hdr)
    for cname, c in counts:
        row = f"  {cname:<28}"
        for _, r in rates:
            row += f" {grouped(c, r):18.3f}"
        print(row)
    print(f"\n  and the same as served ITL / tok per user (baseline ITL"
          f" {itl_served:.2f} ms = 53.40):")
    print(f"  {'groups left':<28}" + "".join(f" {n:>18}" for n, _ in rates))
    for cname, c in counts:
        row = f"  {cname:<28}"
        for _, r in rates:
            itl = itl_served - (t_dense - grouped(c, r))
            row += f" {itl:8.2f}/{1000 / itl:6.1f}   ".rjust(18)
        print(row)
    print(f"\nthe same rows on the trace's own {mean_step(steps_):.3f} ms step"
          f" (shares, not tok/s):")
    tr = mean_step(steps_)
    print(f"  {'groups left':<28}" + "".join(f" {n:>18}" for n, _ in rates))
    for cname, c in counts:
        row = f"  {cname:<28}"
        for _, r in rates:
            row += f" {tr - t_dense + grouped(c, r):18.3f}"
        print(row)
    print(f"\n  (the served baseline is ITL {itl_served:.2f} ms = 53.40 tok/s/user;"
          f" a ms saved in the bucket moves the served ITL by the same ms)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gaps", "occ", "ceiling", "all", "pairs"])
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--keep", type=int, default=0)
    a = ap.parse_args()
    lo, hi, meta = window(a.client, a.keep or None)
    rows = load(a.trace, lo, hi)
    pre = [r["name"] for r in rows if any(p in r["name"] for p in PREFILL_ONLY)]
    if pre:
        print(f"REFUSED: prefill-only kernel in the window ({pre[0][:60]})")
        return 2
    print(f"window [{(hi - lo) / 1e6:.1f} ms]; client ITL p50"
          f" {meta['itl_ms']['p50']:.3f} / mean {meta['itl_ms']['mean']:.3f} ms,"
          f" concurrency {meta['conc']}")
    st = steps(rows)
    if not st:
        print("no complete decode steps in the window")
        return 2
    if a.mode == "gaps":
        cmd_gaps(st)
    elif a.mode == "occ":
        cmd_occ(st)
    elif a.mode == "pairs":
        cmd_pairs(st)
    elif a.mode == "all":
        cmd_all(st)
    else:
        cmd_ceiling(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
