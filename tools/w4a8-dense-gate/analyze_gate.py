#!/usr/bin/env python3
"""Turn the gate CSV into the tables the proposal needs.

Reads the dense-gate-graph.csv produced in a gpu-test session (protocol B:
CUDA-graph replay, cold = [read-flush, call] minus [read-flush]) and prints:

  1. the protocol calibration against the c=1 serving trace of
     DENSE-LINEAR-PROPOSAL.md §3.1 (the only independent, known-cold reference);
  2. per (shape, n): the shipped branch, its time, the best measured
     implementation and the verdict;
  3. the per-step replay: 16 families x their dispatch counts, which must land
     near the measured 3.986 ms at c=1 if the protocol is right;
  4. what "LLMM1 first at n == 1" would cost, from the same measurements.

Usage: analyze_gate.py CSV [--md]
"""

# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import csv
import sys
from collections import defaultdict

# §3.1 of the proposal: per-call us in the c=1 rocprofv3 trace, for the
# families it lists. This is the calibration target: it was measured cold, in
# serving, by a different instrument.
SERVING_US = {
    "lm_head": (494, 502),
    "ple.kv_proj": (34.4, 34.4),
    "gdn.in_proj_qkvz": (21.1, 22.4),
    "qsa.qkv_proj": (16.6, 16.6),
    "gdn.out_proj/qsa.o_proj": (9.4, 10.1),
    "hc.inject": (6.4, 8.5),
    "hc.up/mixer.up": (8.6, 9.8),
    "qsa.indexer.index_qk_proj": (4.6, 4.6),
    "mlp.shared_expert.gate_up": (4.5, 4.8),
    "mlp.shared_expert.down": (4.0, 4.2),
    "mlp.gate": (4.0, 4.2),
    "gdn.in_proj_ba": (4.5, 4.6),
    "mlp.shared_expert_gate": (4.0, 4.8),
}

# §1: dispatches per step per rank
COUNTS = {
    "hc.inject": 80,
    "hc.up/mixer.up": 80 + 1,
    "mixer.down": 1,
    "mlp.gate": 40,
    "mlp.shared_expert_gate": 40,
    "mlp.shared_expert.gate_up": 40,
    "mlp.shared_expert.down": 40,
    "gdn.in_proj_qkvz": 30,
    "gdn.in_proj_ba": 30,
    "gdn.out_proj/qsa.o_proj": 30 + 10,
    "qsa.qkv_proj": 10,
    "qsa.indexer.index_qk_proj": 10,
    "ple.kv_proj": 1,
    "lm_head": 1,
}


def shipped(m, k, n, weight_mb):
    """The fork's own predicates (utils.py:591-670)."""
    take_skinny = (
        0 < n <= 5
        and n != 5  # deliberate gfx90a exclusion
        and (m == 1 or m > 8)
        and (n <= 1 or weight_mb < 256.0)  # lmhead_skinny_guard_permits
    )
    return "wvSplitK" if take_skinny else "F.linear"


def main() -> int:
    path = sys.argv[1]
    md = "--md" in sys.argv
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for key in (
            "graph_hot",
            "graph_cold",
            "event_write",
            "wall",
            "cpu",
            "weight_MB",
        ):
            r[key] = float(r[key]) if r[key] else None
        r["n"] = int(r["n"])
        r["M"] = int(r["M"])
        r["K"] = int(r["K"])
        r["mb"] = r["weight_MB"]

    by_key = defaultdict(dict)
    for r in rows:
        t = r["graph_cold"] if r["graph_cold"] is not None else r["graph_hot"]
        if t is not None:
            by_key[(r["module"], r["n"])][r["impl"]] = (t, r)

    print("=" * 78)
    print("1. PROTOCOL CALIBRATION — n=1, shipped branch, gate vs the c=1 trace")
    print("=" * 78)
    print(
        f"{'module':<28}{'gate cold':>10}{'trace us':>12}{'delta':>9}"
        f"{'gate eventW':>13}{'verdict':>10}"
    )
    cal = []
    for mod, (lo, hi) in SERVING_US.items():
        cell = by_key.get((mod, 1), {})
        t, r = cell.get("dispatcher", (None, None))
        if t is None:
            continue
        mid = (lo + hi) / 2
        ev = r["event_write"]
        d = t - mid
        ok = "ok" if abs(d) <= 0.35 * mid + 0.5 else "OFF"
        cal.append((mod, t, mid, d, ev))
        print(f"{mod:<28}{t:>10.2f}{lo:>6.1f}-{hi:<5.1f}{d:>+9.2f}{ev:>13.2f}{ok:>10}")
    if cal:
        mad = sum(abs(c[3]) for c in cal) / len(cal)
        mad_ev = sum(abs(c[4] - c[2]) for c in cal) / len(cal)
        print(
            f"\n  mean |delta| graph-cold: {mad:.2f} us   event-write: {mad_ev:.2f} us"
        )

    print()
    print("=" * 78)
    print("2. PER (shape, n): shipped branch vs the best measured")
    print("=" * 78)
    hdr = (
        f"{'module':<26}{'n':>3}{'shipped':>10}{'ship us':>9}"
        f"{'best':>19}{'best us':>9}{'x':>6}{'GB/s':>7}  verdict"
    )
    print(hdr)
    verdicts = []
    for (mod, n), cell in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        r0 = next(iter(cell.values()))[1]
        m, k, mb = r0["M"], r0["K"], r0["mb"]
        ship = shipped(m, k, n, mb)
        ship_t = cell.get(ship, (None,))[0]
        cand = {i: v for i, v in cell.items() if i != "dispatcher"}
        if not cand:
            continue
        best_i, (best_t, best_r) = min(cand.items(), key=lambda kv: kv[1][0])
        if best_i == ship or ship_t is None:
            v = "shipped already best"
        elif best_i == "wvSplitK":
            v = "ONE-LINE (drop the n==5 exclusion)"
        else:
            v = f"{best_r['reach'].upper()} -> {best_i}"
        gbs = mb * 1e3 / best_t
        verdicts.append((mod, n, ship, ship_t, best_i, best_t, gbs, v, mb))
        print(
            f"{mod:<26}{n:>3}{ship:>10}"
            f"{(f'{ship_t:.2f}' if ship_t else '-'):>9}"
            f"{best_i:>19}{best_t:>9.2f}"
            f"{(f'{ship_t / best_t:.2f}' if ship_t else '-'):>6}"
            f"{gbs:>7.0f}  {v}"
        )

    print()
    print("=" * 78)
    print("3. PER-STEP REPLAY (16 families x dispatch counts, us -> ms)")
    print("=" * 78)
    print("   reference: 3.986 ms measured at c=1, 12.258 ms at c=8\n")
    for n in (1, 2, 4, 8, 16, 32):
        tot_ship = tot_best = tot_llmm1_first = 0.0
        for mod, cnt in COUNTS.items():
            cell = by_key.get((mod, n))
            if not cell:
                continue
            r0 = next(iter(cell.values()))[1]
            m, k, mb = r0["M"], r0["K"], r0["mb"]
            ship = shipped(m, k, n, mb)
            ship_t = cell.get(ship, (None,))[0]
            cand = {i: v for i, v in cell.items() if i != "dispatcher"}
            best_t = min(v[0] for v in cand.values()) if cand else ship_t
            # "LLMM1 first at n == 1": the reordering, nothing else
            llm = cell.get("LLMM1", (None,))[0] if n == 1 else None
            llmm1_first = llm if llm is not None else ship_t
            if ship_t is None:
                continue
            tot_ship += cnt * ship_t
            tot_best += cnt * best_t
            tot_llmm1_first += cnt * llmm1_first
        print(
            f"  n={n:>2}: shipped {'?      ' if not tot_ship else f'{tot_ship / 1e3:7.3f}'} ms"
            f" | best-of-available {tot_best / 1e3:7.3f} ms"
            f" | LLMM1-first-at-n==1 {tot_llmm1_first / 1e3:7.3f} ms"
        )

    print()
    print("=" * 78)
    print("4. THE n == 1 COLUMN (the c=1 regime, where the bucket is 444 GEMMs)")
    print("=" * 78)
    print(
        f"{'module':<26}{'cnt':>4}{'wvSplitK':>10}{'LLMM1':>9}{'F.linear':>10}"
        f"{'LLM/wv':>8}{'us saved':>10}"
    )
    saved = 0.0
    for mod, cnt in COUNTS.items():
        cell = by_key.get((mod, 1), {})
        if not cell:
            continue
        wv = cell.get("wvSplitK", (None,))[0]
        ll = cell.get("LLMM1", (None,))[0]
        fl = cell.get("F.linear", (None,))[0]
        if wv is None or ll is None:
            continue
        ratio = wv / ll
        d = (wv - ll) * cnt
        saved += d
        print(
            f"{mod:<26}{cnt:>4}{wv:>10.2f}{ll:>9.2f}"
            f"{(f'{fl:.2f}' if fl else '-'):>10}{ratio:>8.2f}{d:>+10.1f}"
        )
    print(
        f"\n  net over the 444 dispatches if LLMM1 took every n==1 call:"
        f" {-saved / 1e3:+.3f} ms"
    )
    over_cap = 0.0
    for mod, cnt in COUNTS.items():
        cell = by_key.get((mod, 1), {})
        r0 = next(iter(cell.values()))[1] if cell else None
        if not r0 or r0["mb"] < 256:
            continue
        wv = cell.get("wvSplitK", (None,))[0]
        ll = cell.get("LLMM1", (None,))[0]
        if wv and ll:
            print("  ... but restricted to the weights over the 256 MB skinny cap")
            print(
                f"      ({mod}, {r0['mb']:.1f} MB): {(ll - wv) * cnt:+.1f} us/step"
                f"  ({wv:.2f} -> {ll:.2f} us, {wv / ll:.2f}x)"
            )
            over_cap += (ll - wv) * cnt
    print(f"  net of the cap-scoped fix: {over_cap / 1e3:+.3f} ms")

    print()
    print("=" * 78)
    print("5. THE CLIFF AT n>=6: nothing in the image fixes it")
    print("=" * 78)
    print(
        f"{'module':<26}{'n=8 shipped':>12}{'GB/s':>7}{'best avail':>12}"
        f"{'GB/s':>7}{'n=1 rate':>9}{'cost now':>10}{'at n=1 rate':>12}"
    )
    tot8 = totb8 = totideal = 0.0
    for mod, cnt in COUNTS.items():
        c8 = by_key.get((mod, 8), {})
        c1 = by_key.get((mod, 1), {})
        if not c8 or not c1:
            continue
        r8 = next(iter(c8.values()))[1]
        mb = r8["mb"]
        ship8 = c8.get(shipped(r8["M"], r8["K"], 8, mb), (None,))[0]
        best8 = min(v[0] for i, v in c8.items() if i != "dispatcher")
        best1 = min(v[0] for i, v in c1.items() if i != "dispatcher")
        if ship8 is None:
            continue
        tot8 += cnt * ship8
        totb8 += cnt * best8
        totideal += cnt * (best1 + max(mb * 1e3 / 1400.0 - best1, 0))
        print(
            f"{mod:<26}{ship8:>12.2f}{mb * 1e3 / ship8:>7.0f}{best8:>12.2f}"
            f"{mb * 1e3 / best8:>7.0f}{mb * 1e3 / best1:>9.0f}"
            f"{cnt * ship8 / 1e3:>10.2f}{cnt * (best1 + max(mb * 1e3 / 1400.0 - best1, 0)) / 1e3:>12.2f}"
        )
    print(
        f"\n  shipped at n=8: {tot8 / 1e3:.3f} ms | best of what the image has:"
        f" {totb8 / 1e3:.3f} ms | n=1 per-family rate: {totideal / 1e3:.3f} ms"
    )

    print()
    print("=" * 78)
    print("6. THE n==5 EXCLUSION on gfx90a (open question 4 of the proposal)")
    print("=" * 78)
    tot5 = 0.0
    print(f"{'module':<26}{'cnt':>4}{'wvSplitK':>10}{'F.linear':>10}{'delta/step':>12}")
    for mod, cnt in COUNTS.items():
        c5 = by_key.get((mod, 5), {})
        if not c5:
            continue
        wv = c5.get("wvSplitK", (None,))[0]
        fl = c5.get("F.linear", (None,))[0]
        if wv is None or fl is None:
            continue
        tot5 += (wv - fl) * cnt
        print(f"{mod:<26}{cnt:>4}{wv:>10.2f}{fl:>10.2f}{(wv - fl) * cnt:>+12.1f}")
    print(
        f"\n  dropping the n==5 exclusion everywhere: {tot5 / 1e3:+.3f} ms/step"
        f" (negative = wvSplitK wins)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
