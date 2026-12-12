#!/usr/bin/env python3
"""Independent checks for the c=8 end-to-end INT8 review (read-only inputs)."""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import importlib.util
import sys
from pathlib import Path


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def union_intervals(rows):
    intervals = sorted((r["s"], r["e"]) for r in rows)
    if not intervals:
        return []
    out = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def union_ns(rows) -> int:
    return sum(end - start for start, end in union_intervals(rows))


def exclusive_ns(target, other) -> int:
    blocked = union_intervals(other)
    total = 0
    for start, end in union_intervals(target):
        cursor = start
        for lo, hi in blocked:
            if hi <= cursor:
                continue
            if lo >= end:
                break
            if lo > cursor:
                total += min(end, lo) - cursor
            cursor = max(cursor, hi)
            if cursor >= end:
                break
        if cursor < end:
            total += end - cursor
    return total


def short(name: str) -> str:
    return name.split("(", 1)[0].replace("void ", "").replace("at::native::", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path("/home/aviallon/Programing/Pro/vllm-meta")
    parser.add_argument(
        "--trace",
        default=str(
            Path.home()
            / ".local/share/w4a8-c8-band-evidence/c8-prof-1/2317_kernel_trace.csv"
        ),
    )
    parser.add_argument(
        "--client",
        default=str(
            root
            / "vllm-c8-opt/research/w4a8-c8-band"
            / "evidence-c8-prof-1/client-trace-c8.json"
        ),
    )
    parser.add_argument(
        "--dispatch-tool",
        default=str(root / "vllm-c8-opt/tools/w4a8-c8-dispatch/analyze_dispatch.py"),
    )
    parser.add_argument(
        "--bucket-tool",
        default=str(root / "vllm-c8-opt/tools/w4a8-c8-profile/analyze_trace.py"),
    )
    parser.add_argument(
        "--gate0-csv",
        default=str(
            root / "vllm-w8a8-fused/research/w4a8-w8a8-fused/evidence-gate0/gate0.csv"
        ),
    )
    parser.add_argument(
        "--gate0-sweep1-log",
        default=str(
            root
            / "vllm-w8a8-fused/research/w4a8-w8a8-fused"
            / "evidence-gate0-sweep1/session.log"
        ),
    )
    args = parser.parse_args()

    dispatch = load_module("analyze_dispatch", args.dispatch_tool)
    buckets = load_module("analyze_trace", args.bucket_tool)
    lo, hi, _ = dispatch.window(args.client, 34)
    rows = dispatch.load(args.trace, lo, hi)
    steps = dispatch.steps(rows)
    nsteps = len(steps)
    assert nsteps == 34, nsteps

    print(f"complete steps: {nsteps}")
    print(
        "bucket / kernel: sum, union and target-exclusive ms per step; calls per step"
    )
    selected_buckets = {"copy-cast", "attention", "linear", "moe-w4a8"}
    for bucket in sorted(selected_buckets):
        target = [r for s in steps for r in s if buckets.bucket_of(r["name"]) == bucket]
        other = [r for s in steps for r in s if buckets.bucket_of(r["name"]) != bucket]
        total = sum(r["e"] - r["s"] for r in target) / 1e6 / nsteps
        union = union_ns(target) / 1e6 / nsteps
        exclusive = exclusive_ns(target, other) / 1e6 / nsteps
        print(
            f"{bucket:16s} sum={total:8.3f} union={union:8.3f} "
            f"exclusive={exclusive:8.3f} n={len(target) / nsteps:7.1f}"
        )

    needles = (
        "fillBuffer",
        "copyBuffer",
        "bfloat16_copy",
        "_to_copy",
        "_qsa_sparse_paged_gqa_splitk_kernel",
        "_qsa_mqa_paged_kernel",
        "_qsa_merge_splitk_kernel",
        "_qsa_prepare_kernel",
        "topKPerRowDecode",
        "fused_recurrent_gated_delta_rule_packed_decode_kernel",
        "_causal_conv1d_update_kernel",
        "moe_act_quant_kernel",
        "moe_prep_decode_kernel",
    )
    for needle in needles:
        target = [r for s in steps for r in s if needle in r["name"]]
        if not target:
            continue
        other = [r for s in steps for r in s if needle not in r["name"]]
        total = sum(r["e"] - r["s"] for r in target) / 1e6 / nsteps
        union = union_ns(target) / 1e6 / nsteps
        exclusive = exclusive_ns(target, other) / 1e6 / nsteps
        print(
            f"{needle:58s} sum={total:7.3f} union={union:7.3f} "
            f"exclusive={exclusive:7.3f} n={len(target) / nsteps:6.1f}"
        )
        if needle == "_to_copy":
            for bucket in sorted({buckets.bucket_of(r["name"]) for r in target}):
                subset = [r for r in target if buckets.bucket_of(r["name"]) == bucket]
                duration = sum(r["e"] - r["s"] for r in subset) / 1e6 / nsteps
                print(
                    f"  bucket={bucket:12s} sum={duration:7.3f} "
                    f"n={len(subset) / nsteps:6.1f}"
                )

    for needle in ("fillBuffer", "copyBuffer", "bfloat16_copy"):
        contexts: collections.Counter[tuple[str, str]] = collections.Counter()
        for step in steps:
            for index, row in enumerate(step):
                if needle not in row["name"]:
                    continue
                previous = short(step[index - 1]["name"]) if index else "<step-start>"
                following = (
                    short(step[index + 1]["name"])
                    if index + 1 < len(step)
                    else "<step-end>"
                )
                contexts[(previous, following)] += 1
        print(f"\ncontexts for {needle} (previous -> following), counts over 34 steps")
        for (previous, following), count in contexts.most_common(12):
            print(f"{count / nsteps:7.2f}/step  {previous[:70]}  ->  {following[:70]}")

    grp = dispatch.by_geometry(steps)
    points = []
    for key, geometry in grp.items():
        family = dispatch.GEO.get(key)
        if family and geometry["n"]:
            mb = family[1] * family[2] * 2 / 1e6
            points.append(
                (family[0], mb, geometry["t"] / geometry["n"] / 1e3, geometry["n"])
            )

    def fit(points_):
        sw = sum(weight for _, _, _, weight in points_)
        mx = sum(weight * x for _, x, _, weight in points_) / sw
        my = sum(weight * y for _, _, y, weight in points_) / sw
        sxx = sum(weight * (x - mx) ** 2 for _, x, _, weight in points_)
        sxy = sum(weight * (x - mx) * (y - my) for _, x, y, weight in points_)
        slope = sxy / sxx
        intercept = my - slope * mx
        ss = sum(
            weight * (y - intercept - slope * x) ** 2 for _, x, y, weight in points_
        )
        st = sum(weight * (y - my) ** 2 for _, _, y, weight in points_)
        return intercept, 1 / slope * 1e3, 1 - ss / st

    print("\nweighted two-term fits: descriptive, not a measured launch floor")
    intercept, rate, r2 = fit(points)
    print(f"all families: a={intercept:.3f} us, marginal={rate:.1f} GB/s, r2={r2:.4f}")
    for omitted in sorted({name for name, _, _, _ in points}):
        reduced = [point for point in points if point[0] != omitted]
        intercept, rate, r2 = fit(reduced)
        print(
            f"omit {omitted:26s} a={intercept:8.3f} us "
            f"marginal={rate:9.1f} GB/s r2={r2:.4f}"
        )

    if args.gate0_csv:
        best = {}
        with open(args.gate0_csv, newline="") as handle:
            for row in csv.reader(handle):
                if row and row[0] == "BEST" and int(row[4]) == 8:
                    best[(row[1], row[5])] = float(row[9])
        counts = {
            "hc.inject": 80,
            "hc.up": 81,
            "mlp.gate": 40,
            "shared_expert_gate": 40,
            "shared_expert.gate_up": 40,
            "shared_expert.down": 40,
            "gdn.in_proj_qkvz": 30,
            "gdn.in_proj_ba": 30,
            "out_proj": 40,
            "qsa.qkv_proj": 10,
            "qsa.index_qk_proj": 10,
        }
        print("\ngate0 n=8 reweighted to the 441 calls in the served trace")
        sums = {arm: 0.0 for arm in ("N", "I", "Q")}
        aliases = {
            "out_proj": "gdn.out_proj",
            "gdn.in_proj_ba": "gdn.in_proj_b_a",
        }
        for family, count in counts.items():
            values = {arm: best[(family, arm)] for arm in sums}
            delta = (values["Q"] - values["N"]) * count / 1000
            served_name = aliases.get(family, family)

            def in_family(row, target_name=served_name):
                key = dispatch.params(row["name"]) + (row["gx"], row["gy"])
                geometry = dispatch.GEO.get(key)
                return geometry is not None and geometry[0] == target_name

            target = [r for s in steps for r in s if in_family(r)]
            other = [r for s in steps for r in s if not in_family(r)]
            exclusive = exclusive_ns(target, other) / 1e6 / nsteps
            print(
                f"{family:26s} n={count:3d} N={values['N']:7.3f} us "
                f"Q={values['Q']:7.3f} us Q-N={delta:+8.4f} ms/step "
                f"exclusive={exclusive:7.3f} ms/step"
            )
            for arm in sums:
                sums[arm] += values[arm] * count / 1000
        print(
            "totals ms/step: "
            + ", ".join(f"{arm}={value:.4f}" for arm, value in sums.items())
        )
        print(f"Q-N={(sums['Q'] - sums['N']):+.4f} ms/step")

    sweep1 = {}
    with open(args.gate0_sweep1_log) as handle:
        for line in handle:
            fields = line.strip().split(",")
            if len(fields) >= 5 and fields[1] == "8":
                sweep1[fields[0]] = dict(zip(("N", "I", "Q"), map(float, fields[2:5])))
    selected = ("gdn.in_proj_qkvz", "hc.up", "out_proj", "qsa.qkv_proj")
    print("\nselected four families, first vs second sweep (Q-N, ms/step)")
    for family in selected:
        first = (sweep1[family]["Q"] - sweep1[family]["N"]) * counts[family] / 1000
        second = (best[(family, "Q")] - best[(family, "N")]) * counts[family] / 1000
        print(f"{family:26s} first={first:+.4f} second={second:+.4f}")
    for label, sweep in (("first", sweep1), ("second", None)):
        total = 0.0
        for family in selected:
            if sweep is None:
                delta = best[(family, "Q")] - best[(family, "N")]
            else:
                delta = sweep[family]["Q"] - sweep[family]["N"]
            total += delta * counts[family] / 1000
        print(f"{label} sweep total: {total:+.4f} ms/step")


class Tee:
    def __init__(self, handle):
        self.handle = handle

    def write(self, text):
        sys.__stdout__.write(text)
        self.handle.write(text)

    def flush(self):
        sys.__stdout__.flush()
        self.handle.flush()


if __name__ == "__main__":
    output = Path(__file__).with_name("trace-analysis.txt")
    with output.open("w") as handle, contextlib.redirect_stdout(Tee(handle)):
        main()
