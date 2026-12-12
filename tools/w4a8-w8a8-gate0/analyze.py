#!/usr/bin/env python3
"""Turn the gate-0 artefacts into the report's tables.

Reads the per-cell sweep (gate0.csv: every (shape, n, arm, plan) cell), the
step-width probe and the MFMA rate probe; prints markdown. Only stdlib.
"""

import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
EV = HERE.parents[1] / "research/w4a8-w8a8-fused/evidence-gate0"

# the 11 families the dispatcher routes (vllm/model_executor/layers/utils.py)
ROUTED = {
    "hc.inject", "hc.up", "mlp.gate", "shared_expert_gate",
    "shared_expert.gate_up", "shared_expert.down", "gdn.in_proj_qkvz",
    "gdn.in_proj_ba", "out_proj", "qsa.qkv_proj", "qsa.index_qk_proj",
}


def load_sweep():
    best = collections.defaultdict(dict)
    per_step, shape_dims = {}, {}
    for line in (EV / "gate0.csv").read_text().splitlines():
        f = line.split(",")
        if f[0] != "BEST":
            continue
        _, name, M, K, n, arm, mt, u, nks, us, gbs, ps = f
        best[(name, int(n))][arm] = (float(us), (int(mt), int(u), int(nks)))
        per_step[name] = int(ps)
        shape_dims[name] = (int(M), int(K))
    return best, per_step, shape_dims


def step_totals(best, per_step, n, only_routed):
    tot = dict.fromkeys("NIQ", 0.0)
    for (name, nn), d in best.items():
        if nn != n or (only_routed and name not in ROUTED):
            continue
        for a in tot:
            if a in d:
                tot[a] += d[a][0] * per_step[name] / 1000.0
    return tot


def main() -> int:
    best, per_step, dims = load_sweep()

    print("### n = 8, per family (best of the plan space, per arm)\n")
    print("| family | M×K | /step | N bf16 µs | I W8A16 µs | Q W8A8 µs "
          "| Q vs N | Q plan | N plan | Q ms/step | N ms/step | routed |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|:--:|")
    order = sorted((k for k in best if k[1] == 8),
                   key=lambda k: -best[k]["N"][0] * per_step[k[0]])
    for name, n in order:
        d = best[(name, n)]
        M, K = dims[name]
        N, I, Q = d["N"][0], d.get("I", (0, 0))[0], d.get("Q", (0, 0))[0]
        print(f"| {name} | {M}×{K} | {per_step[name]} | {N:.2f} | {I:.2f} | "
              f"{Q:.2f} | **{N / Q:.3f}×** | "
              f"{'/'.join(map(str, d['Q'][1]))} | "
              f"{'/'.join(map(str, d['N'][1]))} | "
              f"{Q * per_step[name] / 1000:.3f} | "
              f"{N * per_step[name] / 1000:.3f} | "
              f"{'yes' if name in ROUTED else 'no'} |")

    print("\n### ms/step over the step's dispatches\n")
    print("| band | N bf16 | I W8A16 | Q W8A8 | Q vs N | I vs N |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, only in (("11 routed families", True), ("all 14 families", False)):
        for n in (1, 8):
            t = step_totals(best, per_step, n, only)
            print(f"| {label}, n={n} | {t['N']:.3f} | {t['I']:.3f} | "
                  f"{t['Q']:.3f} | **{100 * (t['Q'] / t['N'] - 1):+.1f} %** | "
                  f"{100 * (t['I'] / t['N'] - 1):+.1f} % |")

    print("\n### where the aggregate comes from (n = 8, routed)\n")
    rows = []
    for name, n in list(best):
        if n != 8 or name not in ROUTED:
            continue
        d = best[(name, n)]
        delta = (d["Q"][0] - d["N"][0]) * per_step[name] / 1000.0
        rows.append((delta, name, d["N"][0], d["Q"][0], per_step[name]))
    rows.sort()
    print("| family | Q − N (µs/call) | ×/step | Δ ms/step |")
    print("|---|---:|---:|---:|")
    for delta, name, N, Q, ps in rows:
        print(f"| {name} | {Q - N:+.2f} | {ps} | {delta:+.3f} |")
    print(f"| **total** | | | **{sum(r[0] for r in rows):+.3f}** |")

    for run, sw in (("second run", HERE.parents[1] / "research/w4a8-w8a8-fused/evidence-mfma/stepwidth.csv"),
                    ("first run", EV / "stepwidth.csv")):
        if not sw.exists():
            continue
        print(f"\n### step-width probe, {run} (same instructions, half the bytes)\n")
        print("| shape | grid | steps/wave | width | µs | GB/s moved |")
        print("|---|---:|---:|---:|---:|---:|")
        for line in sw.read_text().splitlines():
            f = line.split(",")
            if f[0] != "CSV" or not f[1][0].isalpha() or f[1] == "name":
                continue
            _, name, M, K, nks, gm, grid, steps, bw, us, gbs = f
            print(f"| {name} | {grid} | {steps} | {bw} B | {float(us):.2f} | "
                  f"{float(gbs):.1f} |")

    mr = HERE.parents[1] / "research/w4a8-w8a8-fused/evidence-mfma/mfma-rate.csv"
    if mr.exists():
        print("\n### MFMA issue rate, operands in registers\n")
        print("| dtype | MACs/instr | grid | µs | TMAC/s | TFLOP/s |")
        print("|---|---:|---:|---:|---:|---:|")
        for line in mr.read_text().splitlines():
            f = line.split(",")
            if f[0] != "CSV" or f[1] == "dtype":
                continue
            _, dt, macs, nacc, iters, grid, us, tmacs, tf = f
            print(f"| {dt} | {macs} | {grid} | {float(us):.2f} | "
                  f"{float(tmacs):.1f} | {float(tf):.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
