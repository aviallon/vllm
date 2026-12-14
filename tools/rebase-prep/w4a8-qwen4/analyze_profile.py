#!/usr/bin/env python3
"""Analyse a fetched Qwen4 profile session: per-kernel, per-step, per-arm.

Input: the /results tree copied out of the session pod, containing
  prof-<arm>-<mode>/*kernel_trace.csv   rocprofv3 --kernel-trace CSVs
  client-<arm>.log                      the phased load client's marks + usage

Slicing: the client prints PHASE_*_START/END and, per request, the monotonic
timestamp of the first and last STREAMED chunk (REQ_<tag>_DECODE_START/END).
rocprofv3's Start_Timestamp is the same CLOCK_MONOTONIC in nanoseconds, so a
request's decode window is an exact interval: the prefill steps sit outside it
and never contaminate a per-token figure. The alignment is *verifiable* — the
script prints, per window, the count of dispatches found and asks whether the
window's kernel time is plausible against its span.

Per arm and phase the script reports:
  * ms/step of kernel time, of gaps, and their sum (the chain's wall);
  * the same split by kernel family and the top kernels by ms/step;
  * calls/step and ms/call for every kernel (a new kernel with no removed
    sibling would show up here as pure addition);
  * launch-hole statistics (inter-dispatch gaps > 100 us), which is how an
    eager/piecewise path differs from a captured one;
and then the W4A8 - BF16 delta per kernel, which is the actual question.

Usage: analyze_profile.py <results-dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
import statistics
import sys

FAMILIES = [
    ("moe_w4a8", re.compile(
        r"moe_hist|moe_schedule|moe_scatter|moe_act_quant|moe_silu_mul_quant|"
        r"moe_reduce|moe_gemm|w4a8", re.I)),
    ("moe_bf16", re.compile(
        r"fused_moe|moe_align|topk_softmax|silu_and_mul|moe_sum|invoke_fused|"
        r"grouped_gemm|moe_router|moe_gather|moe_combine", re.I)),
    ("attention", re.compile(
        r"attention|paged_attn|gdn|linear_attn|chunk_|causal_conv|"
        r"fused_recurrent|qsa|indexer|flash_attn|reshape_and_cache|"
        r"concat_and_cache|recurrent|delta", re.I)),
    ("collective", re.compile(
        r"nccl|rccl|allreduce|all_reduce|reducescatter|reduce_scatter|allgather|"
        r"custom_all_reduce|msccl|tp_allreduce", re.I)),
    ("gemm_dense", re.compile(
        r"Cijk|rocblas|tensile|gemm|matmul|addmm|bgemm|wvSplitK|skinny", re.I)),
    ("norm_rope", re.compile(r"rms|layer_norm|rotary|rope|gemma", re.I)),
    ("elementwise", re.compile(
        r"elementwise|vectorized_elementwise|unary|binary|silu|gelu|copy_|"
        r"cast|fill|memset|quant|dequant|scaled_dot", re.I)),
]


def family(name: str) -> str:
    for fam, rx in FAMILIES:
        if rx.search(name):
            return fam
    return "other"


def read_trace(d: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(glob.glob(os.path.join(d, "*kernel_trace*.csv"))):
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            nm = next((c for c in cols if "Kernel_Name" in c), None)
            st = next((c for c in cols if "Start_Timestamp" in c), None)
            en = next((c for c in cols if "End_Timestamp" in c), None)
            ag = next((c for c in cols if c.strip() == "Agent_Id"), None)
            if not (nm and st and en):
                print(f"NOT A KERNEL TRACE: {os.path.basename(path)}", file=sys.stderr)
                continue
            for r in rd:
                try:
                    s, e = int(r[st]), int(r[en])
                except (TypeError, ValueError):
                    continue
                agent = (r.get(ag) or "") if ag else ""
                if not re.fullmatch(r"Agent \d+", agent.strip()):
                    continue  # torn line: two rank processes share one csv
                rows.append({"name": r[nm], "start": s, "end": e,
                             "agent": agent.strip()})
    rows.sort(key=lambda r: r["start"])
    print(f"  trace: {len(rows)} dispatches from {len(glob.glob(os.path.join(d, '*kernel_trace*.csv')))} csv, "
          f"agents={sorted({r['agent'] for r in rows})}", file=sys.stderr)
    return rows


def read_client(path: str) -> tuple[dict, list[dict]]:
    """marks (name -> monotonic seconds) and the per-request records."""
    marks: dict = {}
    reqs: list[dict] = []
    if not os.path.exists(path):
        return marks, reqs
    for line in open(path, errors="replace"):
        if line.startswith("MARK "):
            parts = line.split()
            for p in parts[2:]:
                if p.startswith("monotonic="):
                    marks[parts[1]] = float(p.split("=", 1)[1])
        elif line.startswith("REQ "):
            reqs.append(json.loads(line[4:]))
    return marks, reqs


def gap_segments(rows: list[dict], gap_s: float) -> list[list[dict]]:
    """Split a merged timeline at idle gaps >= gap_s.

    Used only when the client log of the traced run is not available (it is
    overwritten when two client runs happen in one serve): the load phases are
    then delimited by the 12 s idle gap the client inserts between them, and the
    segment counted FROM THE TAIL are B, A, WARMUP.
    """
    if not rows:
        return []
    gap_ns = int(gap_s * 1e9)
    cuts = [0]
    last_end = rows[0]["end"]
    for i, r in enumerate(rows[1:], start=1):
        if r["start"] - last_end >= gap_ns:
            cuts.append(i)
        last_end = max(last_end, r["end"])
    return [rows[a:b] for a, b in zip(cuts, cuts[1:] + [len(rows)])]


def steps_from_count(rows: list[dict], probe: tuple[str, int]) -> int:
    """Decode steps = calls of a per-layer kernel / calls per step."""
    name, per_step = probe
    n = sum(1 for r in rows if name in r["name"])
    return n // per_step if n else 0


PROBES = {
    "w4a8": ("moe_hist_kernel", 40),
    "bf16": ("fused_moe_kernel", 80),
}


def window_phase(marks: dict, reqs: list[dict], phase: str, max_isl: int = 0,
                 min_isl: int = 0) -> dict:
    """Decode window of a phase = union of its requests' streamed-token spans."""
    t0, t1 = marks.get(f"PHASE_{phase}_START"), marks.get(f"PHASE_{phase}_END")
    sel = []
    for r in reqs:
        isl = int(r.get("prompt_tokens") or 0)
        if max_isl and isl > max_isl:
            continue
        if min_isl and isl < min_isl:
            continue
        s, e = r.get("t_first_token"), r.get("t_last_token")
        if s is None or e is None:
            continue
        if (t0 is None or s >= t0) and (t1 is None or e <= t1 + 5):
            sel.append(r)
    if not sel:
        # older client logs carry no per-request marks: fall back to the phase
        # window. The handful of prefill steps then sit inside it and are named
        # in the report (a c=1 phase is 384 decode steps against 3 prefills).
        if t0 is None or t1 is None:
            return {}
        # the client's tag is "<arm>-<phase><i>" (e.g. bf16-a2): the last
        # dash-separated component starts with the phase letter
        inphase = [r for r in reqs
                   if str(r.get("tag", "")).split("-")[-1].lower()
                   .startswith(phase.lower())]
        toks = [int(r.get("completion_tokens") or 0) for r in inphase]
        if not toks:
            return {}
        want = sum(toks) if phase == "A" else max(toks)
        return {"start": t0, "end": t1, "requests": inphase, "tokens": want,
                "phase_span": round(t1 - t0, 3), "prefill_contaminated": True}
    return {
        "start": min(r["t_first_token"] for r in sel),
        "end": max(r["t_last_token"] for r in sel),
        "requests": sel,
        "tokens": max(int(r.get("completion_tokens") or r.get("chunks") or 0)
                      for r in sel),
        "phase_span": None if not (t0 and t1) else round(t1 - t0, 3),
    }


def slice_rows(rows: list[dict], w0: float, w1: float) -> list[dict]:
    a, b = int(w0 * 1e9), int(w1 * 1e9)
    return [r for r in rows if a <= r["start"] <= b]


def stats_slice(rows: list[dict], steps: int) -> dict:
    if not rows or not steps:
        return {}
    per = collections.defaultdict(lambda: {"ns": 0, "n": 0})
    for r in rows:
        per[r["name"]]["ns"] += r["end"] - r["start"]
        per[r["name"]]["n"] += 1
    per_agent = collections.Counter(r["agent"] for r in rows)
    dom = per_agent.most_common(1)[0][0]
    arows = [r for r in rows if r["agent"] == dom]
    aspan = max(r["end"] for r in arows) - min(r["start"] for r in arows)
    atotal = sum(r["end"] - r["start"] for r in arows)
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    total = sum(v["ns"] for v in per.values())
    items = [{
        "kernel": n,
        "family": family(n),
        "ms_per_step": round(v["ns"] / 1e6 / steps, 4),
        "calls_per_step": round(v["n"] / steps, 2),
        "ms_per_call": round(v["ns"] / 1e6 / v["n"], 4) if v["n"] else None,
        "count": v["n"],
    } for n, v in per.items()]
    items.sort(key=lambda x: -x["ms_per_step"])
    fams = collections.defaultdict(float)
    for it in items:
        fams[it["family"]] += it["ms_per_step"]
    # launch holes: inter-dispatch gaps on the merged timeline
    holes = []
    prev_end = None
    for r in arows:
        if prev_end is not None:
            g = r["start"] - prev_end
            if g > 100_000:  # > 100 us
                holes.append(g)
        prev_end = max(prev_end, r["end"]) if prev_end else r["end"]
    gap_ns = aspan - atotal
    return {
        "steps": steps,
        "span_ms": round(aspan / 1e6, 3),
        "kernel_ms": round(total / 1e6, 3),
        "kernel_ms_one_rank": round(atotal / 1e6, 3),
        "gap_ms": round(gap_ns / 1e6, 3),
        "agent": dom,
        "ms_per_step_span": round(aspan / 1e6 / steps, 4),
        "kernel_ms_per_step": round(total / 1e6 / steps, 4),
        "gap_ms_per_step": round(gap_ns / 1e6 / steps, 4),
        "gap_share": round(gap_ns / aspan, 4),
        "dispatches_per_step": round(len(rows) / steps, 2),
        "holes_gt_100us_per_step": round(len(holes) / steps, 2),
        "holes_ms_per_step": round(sum(holes) / 1e6 / steps, 4),
        "hole_p50_us": round(statistics.median(holes) / 1e3, 1) if holes else None,
        "family_ms_per_step": {k: round(v, 3)
                               for k, v in sorted(fams.items(), key=lambda x: -x[1])},
        "top": items,
    }


PHASES = [
    ("decode_c1", "A"),
    ("decode_c8", "B"),
]

# Prefill is a different window: the prompt is processed BEFORE the first
# streamed token, so the decode window of a request excludes it. Phase A's
# single cold request gives [t_start, t_first_token] = the prefill, and the
# step count is the number of 4096-token chunks the engine schedules
# (--max-num-batched-tokens 4096).
MAX_BATCHED = 4096


def analyse(root: str) -> dict:
    out: dict = {"root": root, "arms": {}}
    for arm in ("bf16", "w4a8"):
        dirs = sorted(glob.glob(os.path.join(root, f"prof-{arm}-*")))
        if not dirs:
            continue
        marks, reqs = read_client(os.path.join(root, f"client-{arm}.log"))
        arm_rep: dict = {"dirs": [], "phases": {}}
        # one trace dir per (arm, performance-mode, client-mode) serve
        for d in dirs:
            rows = read_trace(d)
            arm_rep["dirs"].append(os.path.basename(d))
            is_decode = "interactivity" in os.path.basename(d)
            for label, ph in PHASES if is_decode else []:
                # a decode phase never accepts a large-prompt request: the
                # marks of the prefill client run can share the same log file
                w = window_phase(marks, reqs, ph, max_isl=8192)
                if not w:
                    continue
                sel = slice_rows(rows, w["start"], w["end"])
                st = stats_slice(sel, w["tokens"])
                if not st:
                    continue
                st["requests"] = [{"tag": r["tag"], "isl": r["prompt_tokens"],
                                   "osl": r["completion_tokens"],
                                   "decode_tok_s": r.get("decode_tok_s")}
                                  for r in w["requests"]]
                st["window_s"] = round(w["end"] - w["start"], 3)
                st["source"] = os.path.basename(d)
                arm_rep["phases"][label] = st
            # fallback: a decode trace whose client log was overwritten by a
            # later prefill run (two client runs in one serve share the name).
            if "interactivity" in os.path.basename(d) and \
                    not any(k in arm_rep["phases"] for k in ("decode_c1", "decode_c8")):
                segs = gap_segments(rows, 10.0)
                probe = PROBES[arm]
                for idx, label in enumerate(("decode_c8", "decode_c1", "warmup")):
                    if len(segs) <= idx:
                        continue
                    seg = segs[-1 - idx]
                    steps = steps_from_count(seg, probe)
                    st = stats_slice(seg, steps)
                    if st and label != "warmup":
                        st["window_s"] = round(st["span_ms"] / 1000, 3)
                        st["steps_source"] = f"count({probe[0]})/{probe[1]}"
                        st["source"] = os.path.basename(d) + " [gap slices]"
                        arm_rep["phases"][label] = st

            # prefill window, from phase A's single cold request
            if is_decode:
                continue
            w = window_phase(marks, reqs, "A", min_isl=8192)
            pre = [r for r in (w.get("requests") or [])
                   if r.get("t_start") and r.get("t_first_token")]
            if pre:
                r0 = pre[0]
                isl = int(r0.get("prompt_tokens") or 0)
                chunks = max(1, -(-isl // MAX_BATCHED))
                sel = slice_rows(rows, r0["t_start"], r0["t_first_token"])
                st = stats_slice(sel, chunks)
                if st:
                    st["requests"] = [{"tag": r0["tag"], "isl": isl,
                                       "osl": r0.get("completion_tokens"),
                                       "prefill_s": round(r0["t_first_token"] - r0["t_start"], 3)}]
                    st["window_s"] = round(r0["t_first_token"] - r0["t_start"], 3)
                    st["prefill_chunks"] = chunks
                    st["source"] = os.path.basename(d)
                    arm_rep["phases"]["prefill"] = st
        out["arms"][arm] = arm_rep
    out["delta"] = {}
    for label in [p[0] for p in PHASES] + ["prefill"]:
        b = out["arms"].get("bf16", {}).get("phases", {}).get(label)
        w = out["arms"].get("w4a8", {}).get("phases", {}).get(label)
        if not (b and w):
            continue
        kb = {i["kernel"]: i for i in b["top"]}
        kw = {i["kernel"]: i for i in w["top"]}
        delta_rows = []
        for name in set(kb) | set(kw):
            mb = kb.get(name, {}).get("ms_per_step") or 0.0
            mw = kw.get(name, {}).get("ms_per_step") or 0.0
            delta_rows.append({"kernel": name, "family": family(name),
                               "bf16_ms": round(mb, 4), "w4a8_ms": round(mw, 4),
                               "delta": round(mw - mb, 4)})
        delta_rows.sort(key=lambda r: -abs(r["delta"]))
        out["delta"][label] = {
            "step_ms_bf16": b["ms_per_step_span"],
            "step_ms_w4a8": w["ms_per_step_span"],
            "kernel_ms_bf16": b["kernel_ms_per_step"],
            "kernel_ms_w4a8": w["kernel_ms_per_step"],
            "rows": delta_rows[:60],
        }
    mb = os.path.join(root, "op_microbench.json")
    if os.path.exists(mb):
        out["op_microbench"] = json.load(open(mb))
    return out


def report(out: dict) -> None:
    for arm, rep in out["arms"].items():
        print(f"\n================ ARM {arm}  (traces: {', '.join(rep['dirs'])})")
        for label, st in rep["phases"].items():
            print(f"-- {label}: {st['steps']} steps/window {st['window_s']}s "
                  f"({st['source']})")
            print(f"   per step: one-rank wall {st['ms_per_step_span']:.3f} ms, "
                  f"one-rank gap {st['gap_ms_per_step']:.3f} ms "
                  f"({st['gap_share']:.1%}); kernel time both ranks "
                  f"{st['kernel_ms_per_step']:.3f} ms (agent {st['agent']})")
            print(f"   dispatches/step {st['dispatches_per_step']} "
                  f"holes>100us/step {st['holes_gt_100us_per_step']} "
                  f"({st['holes_ms_per_step']:.3f} ms, p50 {st['hole_p50_us']} us)")
            print("   families ms/step: " + ", ".join(
                f"{k}={v}" for k, v in st["family_ms_per_step"].items()))
            print("   top kernels by ms/step:")
            for it in st["top"][:12]:
                print(f"     {it['ms_per_step']:8.3f} ms  x{it['calls_per_step']:6.1f}/step  "
                      f"{it['ms_per_call']:8.4f} ms/call  {it['kernel'][:80]}")
    for label, d in out["delta"].items():
        print(f"\n=========== DELTA {label}: step {d['step_ms_bf16']} (bf16) -> "
              f"{d['step_ms_w4a8']} ms (w4a8)")
        for r in d["rows"][:18]:
            print(f"  {r['delta']:+8.3f} ms  bf16={r['bf16_ms']:8.3f} "
                  f"w4a8={r['w4a8_ms']:8.3f}  [{r['family']}] {r['kernel'][:70]}")
    if "op_microbench" in out:
        print("\n=========== STANDALONE OP (TP=2 serving shapes)")
        for r in out["op_microbench"]["rows"]:
            print(f"  M={r['M']:3d} {r['protocol']:>13}  {r['ms_per_call']:.4f} ms/call"
                  f"  nonzero_finite={r['output_nonzero_finite']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = analyse(a.root)
    report(out)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print("\nwrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
