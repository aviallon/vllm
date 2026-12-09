#!/usr/bin/env python3
"""Qwen4-35B-A3B W4A8-int4 run: load, dispatch + landmine probes, generations.

Runs INSIDE a gpu-test session container (2x MI210, TP=2) on the final
seam-merged wheel. Three questions, in order of cost:

1. does the checkpoint load, and does the seam pick the gfx90a HIP backend?
   Asserted on the constructed experts module (its class), not inferred from a
   log line.
2. is the SCALE-INSTALL landmine armed? i.e. are the fp32 group scales the
   kernel reads the ones the loader permuted into the kernel's physical w13 row
   order, or the checkpoint's logical order (silent numeric corruption)?
   Proven by comparing the live `experts.w1_scale` against the SOURCE bf16 rows
   held on the node, with the unpermuted reading as a negative control.
3. do greedy generations come out coherent?

The probe returns the installed scales from inside the workers via
collective_rpc; the expectations are computed here from the bf16 checkpoint, so
nothing is compared against itself.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
from qw4_probe import PROBE_EXPERTS, SRC_ROWS, probe_worker

GROUP = 128
CODE_MAX = 7


def _read_json(path: str) -> dict:
    return json.loads(pathlib.Path(path).read_text())


# --------------------------------------------------------------------------
# expectations from the bf16 source
# --------------------------------------------------------------------------


def _source_scale_rows(src: str, layer: int, proj: str, rows):
    """max|w|/7 per 128-group, for the given logical rows of `proj`, all experts.

    Returns {expert: [scale_row per requested row, in the requested order]}.
    Reading is row-ranged: the bf16 tensors are 1 GB, we only touch what
    the sample needs.
    """
    from quantize_qwen4_w4a8 import bf16_to_f32, read_header  # noqa: PLC0415

    index = _read_json(os.path.join(src, "model.safetensors.index.json"))
    name = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
    shard = os.path.join(src, index["weight_map"][name])
    header, payload, _ = read_header(shard)
    t = header[name]
    k = t.shape[2]
    row_bytes = k * 2
    expert_bytes = t.shape[1] * row_bytes
    want = {e: [] for e in PROBE_EXPERTS}
    with open(shard, "rb") as fh:
        for e in PROBE_EXPERTS:
            base = payload + t.start + e * expert_bytes
            for r in rows:
                fh.seek(base + r * row_bytes)
                raw = fh.read(row_bytes)
                w = bf16_to_f32(raw, (k,))
                want[e].append(
                    (np.abs(w.reshape(-1, GROUP)).max(axis=-1) / CODE_MAX).astype(
                        np.float32
                    )
                )
    return want


def _check(label: str, installed, expected, report: dict) -> bool:
    a = np.asarray(installed, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    same = a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-6, atol=0.0))
    report[label] = {
        "matches": same,
        "max_rel_diff": float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-12))
        if a.shape == b.shape
        else None,
        "installed": a.tolist(),
        "expected": b.tolist(),
    }
    return same


def verify_landmine(probe, src: str, cfg: dict, report: dict) -> bool:
    """Compare the live kernel scales to the SOURCE bf16 rows of layer 0.

    Two readings are tried for w13: the kernel's interleaved physical order
    (must match) and the unpermuted logical order (must NOT match) — the second
    is the control that proves the first discriminates. For w2, the control is
    the other TP rank's group columns.
    """
    inter = int(cfg["intermediate"])
    ok = True
    for idx, res in enumerate(probe):
        rank = rank_of(res, idx)
        entry = res.get("entry")
        if not entry or "w1_scale_shape" not in entry:
            continue
        i_local = entry["w1_scale_shape"][1] // 2
        # w2 is row-parallel: N (hidden) is not sharded, K (intermediate) is, so
        # a rank holds all H rows and the group columns [rank*g_local, ...).
        g_local = entry["w2_scale_shape"][-1]
        k_local = g_local * GROUP
        # kernel physical w13 order: gate j at row 2j, up j at row 2j+1, and TP
        # shards each half's N dim by i_local
        rows_in_order = [
            (rank * i_local + p // 2)
            if p % 2 == 0
            else (inter + rank * i_local + p // 2)
            for p in SRC_ROWS
        ]
        rows_sorted = sorted(set(rows_in_order))
        gu = _source_scale_rows(src, 0, "gate_up_proj", rows_sorted)
        dn = _source_scale_rows(src, 0, "down_proj", SRC_ROWS)
        unpermuted = sorted({rank * i_local + p for p in SRC_ROWS})
        gu_plain = _source_scale_rows(src, 0, "gate_up_proj", unpermuted)
        for e in PROBE_EXPERTS:
            inst1 = entry.get(f"w1_scale_e{e}")
            inst2 = entry.get(f"w2_scale_e{e}")
            if inst1 is None or inst2 is None:
                continue
            exp1 = np.stack([gu[e][rows_sorted.index(r)] for r in rows_in_order])
            ok &= _check(f"landmine/w1_scale/rank{rank}/e{e}", inst1, exp1, report)
            neg = np.stack([gu_plain[e][unpermuted.index(r)] for r in unpermuted])
            report[f"negative_control/unpermuted_w1/rank{rank}/e{e}"] = bool(
                not np.allclose(inst1, neg, rtol=1e-6, atol=0.0)
            )
            lo, hi = rank * g_local, (rank + 1) * g_local
            exp2 = np.stack([dn[e][i][lo:hi] for i in range(len(SRC_ROWS))])
            ok &= _check(f"landmine/w2_scale/rank{rank}/e{e}", inst2, exp2, report)
            other = ((rank + 1) % 2) * g_local
            wrong = np.stack(
                [dn[e][i][other : other + g_local] for i in range(len(SRC_ROWS))]
            )
            report[f"negative_control/other_rank_groups_w2/rank{rank}/e{e}"] = bool(
                not np.allclose(inst2, wrong, rtol=1e-6, atol=0.0)
            )
            got = entry.get(f"w13_weight_packed_bytes_e{e}")
            if got is not None:
                want = expected_packed_bytes(src, 0, "gate_up_proj", rows_in_order, e)
                report[f"packed/w13_bytes/rank{rank}/e{e}"] = {
                    "matches": got == want.hex(),
                    "installed_hex": got,
                    "expected_hex": want.hex(),
                }
                ok &= got == want.hex()
            got2 = entry.get(f"w2_weight_packed_bytes_e{e}")
            if got2 is not None:
                # w2 is row-parallel: rank r holds the intermediate COLUMNS
                # [r * I/tp, (r+1) * I/tp), so its packed row starts inside the
                # groups rather than at group 0.
                want2 = expected_packed_bytes(
                    src, 0, "down_proj", SRC_ROWS, e, k_offset=rank * k_local
                )
                report[f"packed/w2_bytes/rank{rank}/e{e}"] = {
                    "matches": got2 == want2.hex(),
                    "installed_hex": got2,
                    "expected_hex": want2.hex(),
                }
                ok &= got2 == want2.hex()
    return ok


def rank_of(res, fallback: int) -> int:
    """The worker's TP rank: `tp_rank` is not always an attribute, `rank` is."""
    for key in ("tp_rank", "rank"):
        val = res.get(key)
        if isinstance(val, int):
            return val
    return fallback


def expected_packed_bytes(
    src: str, layer: int, proj: str, rows, expert: int, k_offset: int = 0
) -> bytes:
    """The kernel-convention packed bytes our quantiser produced for those rows."""
    from quantize_qwen4_w4a8 import (
        bf16_to_f32,
        f32_to_i8_codes,
        pack_kernel_nibbles,
        read_header,
    )

    index = _read_json(os.path.join(src, "model.safetensors.index.json"))
    name = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
    shard = os.path.join(src, index["weight_map"][name])
    header, payload, _ = read_header(shard)
    t = header[name]
    k = t.shape[2]
    row_bytes = k * 2
    out = bytearray()
    with open(shard, "rb") as fh:
        for r in rows:
            expert_start = payload + t.start + expert * (t.shape[1] * row_bytes)
            fh.seek(expert_start + r * row_bytes)
            w = bf16_to_f32(fh.read(row_bytes), (k,))
            codes, _ = f32_to_i8_codes(w)
            packed = pack_kernel_nibbles(codes)[k_offset // 2 :]
            out += packed[:8].tobytes()
    return bytes(out)


def run(args) -> int:
    import time

    report: dict = {"gates": {}, "ok": True}

    # plain transformers does not know model_type qwen4_moe (the config
    # adapter lives in vLLM); the values we need are plain JSON.
    raw = _read_json(os.path.join(args.model, "config.json"))
    text = raw.get("text_config", raw)
    report["config"] = {
        "hidden": text["hidden_size"],
        "intermediate": text["moe_intermediate_size"],
        "num_experts": text["num_experts"],
        "top_k": text["num_experts_per_tok"],
        "layers": text["num_hidden_layers"],
    }
    print("MODEL_CONFIG", json.dumps(report["config"]), flush=True)

    import torch

    from vllm import LLM, SamplingParams

    print(
        "TORCH",
        torch.__version__,
        "devices",
        torch.accelerator.device_count(),
        flush=True,
    )
    t0 = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=2,
        gpu_memory_utilization=0.92,
        max_model_len=4096,
        max_num_seqs=8,
        enforce_eager=True,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    report["load_seconds"] = round(time.time() - t0, 1)
    print("LOAD_SECONDS", report["load_seconds"], flush=True)

    probe = llm.collective_rpc(probe_worker, timeout=600)
    print("PROBE " + json.dumps(probe), flush=True)
    report["probe"] = probe
    entries = [res["entry"] for res in probe if res.get("entry")]
    report["probe_errors"] = [res.get("errors") for res in probe]
    report["gates"]["moe_layers_per_rank"] = all(
        res.get("n_moe_layers") == report["config"]["layers"] for res in probe
    )
    report["gates"]["dispatch_is_gfx90a_hip"] = bool(entries) and all(
        e.get("experts_cls") == "Gfx90aW4A8Int8Experts" and e.get("is_gfx90a_hip")
        for e in entries
    )
    report["gates"]["first_moe_layer_is_layer0"] = bool(entries) and all(
        "layers.0." in e["module"] for e in entries
    )
    report["backend_fields"] = [
        {
            "quant_method_cls": e.get("quant_method_cls"),
            "backend": e.get("backend"),
            "backend_platform": e.get("backend_platform"),
            "experts_cls": e.get("experts_cls"),
            "tried": e.get("tried"),
        }
        for e in entries
    ]
    report["gates"]["w1_scale_fp32_group128"] = bool(entries) and all(
        e.get("w1_scale_dtype") == "torch.float32"
        and e.get("w1_scale_shape", [0, 0, 0])[-1]
        == report["config"]["hidden"] // GROUP
        for e in entries
    )
    report["gates"]["landmine_scales_interleaved"] = verify_landmine(
        probe, args.src, report["config"], report
    )
    packed = [v["matches"] for k, v in report.items() if k.startswith("packed/")]
    report["gates"]["packed_bytes_match_source"] = bool(packed) and all(packed)
    neg = [v for k, v in report.items() if k.startswith("negative_control/")]
    report["gates"]["negative_control_discriminates"] = bool(neg) and all(neg)

    prompts = [
        "The capital of France is",
        "Compute 17*23 step by step:",
        "Write one sentence about the ocean:",
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=128))
    gens = []
    for p, o in zip(prompts, outs):
        text_out = o.outputs[0].text
        gens.append({"prompt": p, "text": text_out})
        print("PROMPT:", p, flush=True)
        print("GENERATED:", text_out, flush=True)
    report["generations"] = gens
    report["gates"]["generations_nonempty"] = all(g["text"].strip() for g in gens)
    report["gates"]["generation_0_mentions_paris"] = "paris" in (
        gens[0]["text"].lower()
    )
    report["gates"]["generation_1_mentions_391"] = "391" in gens[1]["text"].replace(
        ",", ""
    ).replace(" ", "")

    report["ok"] = all(report["gates"].values())
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print("RUN_REPORT_WRITTEN " + args.report, flush=True)
    print("RUN_OK" if report["ok"] else "RUN_FAILED", flush=True)
    return 0 if report["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", default="/srv/models/Qwen4-35B-A3B")
    ap.add_argument("--report", default="/results/w4a8-run-report.json")
    a = ap.parse_args()
    rc = run(a)
    return rc


if __name__ == "__main__":
    sys.exit(main())
