#!/usr/bin/env python3
"""Is the vendored path-N dense bf16 GEMM (gfx90a) RIGHT, or only fast?

Why this test exists: on the served engine, a batch of 5 or more greedy requests
degenerates into confident repetition, while the same requests one at a time are
exact. The served arm matrix of session degen-diag-4 recorded the text of every
arm, and the one arm whose output is COHERENT for all eight questions at n = 8
is `VLLM_ROCM_DENSE_GEMM_PATH_N=0` — the vendored dense bf16 kernel disabled
(its report scored that arm 1/8 because the battery only counted the one
arithmetic answer; every one of its eight answers was right). Path N only runs
at n = 6..8, and a decode step of 5..7 sequences is padded by the CUDA-graph
request bucket to 8 rows, which is where the ">= 5" threshold would come from.

So the question is not "is it different" (a different split-K order is a
different rounding, and one bf16 ULP is harmless — measured offline) but "is it
WRONG": out of tolerance against an fp32 reference, dependent on the row it is
computing for, or dependent on the launch it happens to be.

Three oracles per shape and n, none of them requiring a model:
  err    max |out - ref| / max|ref| against an fp32 reference, for path N and
         for the fall-through (F.linear) side by side — which one is wrong, not
         just whether they differ
  row    all n rows carry the SAME activation row, so every output row must be
         bitwise identical: a GEMM is a stack of independent rows
  rep    the same launch again, 40 times: a split-K reduction that reduces
         through a residual counter shows up as a result that depends on how
         many times it has run
  graph  the same call inside a CUDA graph capture, replayed 40 times: the
         served decode path is a graph replay, and the kernel's split-K
         workspace is sized BEFORE the capture on purpose ("one launch at a
         time on one stream")

  gemmcheck.py --mode all     # every routed shape, n = 5..9
"""

from __future__ import annotations

import argparse
import json
import os

import torch

SHAPES = [
    (272, 8192),  # hc.inject
    (8192, 256),  # hc.up
    (256, 2048),  # mlp.gate
    (1, 2048),  # shared_expert_gate
    (512, 2048),  # shared_expert.gate_up
    (2048, 256),  # shared_expert.down
    (6144, 2048),  # gdn.in_proj_qkvz
    (32, 2048),  # gdn.in_proj_ba
    (2048, 2048),  # out_proj
    (4608, 2048),  # qsa.qkv_proj
    (640, 2048),  # qsa.index_qk_proj
]

PATH_N_MIN, PATH_N_MAX = 6, 8


def pathn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from vllm import _custom_ops as ops

    return ops.dense_gemm_bf16_gfx90a(x, w)


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    d = (a.float() - ref).abs().max().item()
    s = ref.abs().max().item()
    return d / s if s else d


def check_shape(m: int, k: int, ns: list[int], reps: int, graphs: bool) -> list[dict]:
    torch.manual_seed(1234)
    w = (torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    row = (torch.randn(1, k, dtype=torch.bfloat16, device="cuda")).contiguous()
    out: list[dict] = []
    for n in ns:
        x = row.expand(n, k).contiguous()
        ref = x.float() @ w.float().T
        rec: dict = {"m": m, "k": k, "n": n}

        a = pathn(x, w)
        b = torch.nn.functional.linear(x, w)
        rec["err_pathn"] = rel(a, ref)
        rec["err_fallthrough"] = rel(b, ref)
        # row invariance: identical rows must give identical outputs, bitwise
        rec["row_equal_pathn"] = all(
            torch.equal(a[0], a[i]) for i in range(1, n)
        )
        rec["row_maxdiff_pathn"] = max(
            (a[0].float() - a[i].float()).abs().max().item() for i in range(1, n)
        )
        rec["row_equal_fallthrough"] = all(
            torch.equal(b[0], b[i]) for i in range(1, n)
        )

        # repeat stability: a residual split-K counter makes the k-th launch
        # differ from the first
        outs = [pathn(x, w) for _ in range(reps)]
        rec["rep_identical"] = all(torch.equal(outs[0], o) for o in outs[1:])
        rec["rep_distinct"] = len({o.float().sum().item() for o in outs})
        rec["rep_maxdiff"] = max(
            (outs[0].float() - o.float()).abs().max().item() for o in outs[1:]
        )
        # and with a different shape's launch in between (a decode step calls
        # 444 dense linears of different shapes through the same workspace)
        other_w = (
            torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda") * 0.02
        ).contiguous()
        other_x = (
            torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")
        ).contiguous()
        inter = []
        for _ in range(reps):
            pathn(other_x, other_w)
            inter.append(pathn(x, w))
        rec["inter_identical"] = all(torch.equal(inter[0], o) for o in inter[1:])
        rec["inter_maxdiff"] = max(
            (inter[0].float() - o.float()).abs().max().item() for o in inter[1:]
        )

        if graphs:
            g = torch.cuda.CUDAGraph()
            xs = x.clone()
            buf = torch.empty(n, m, dtype=torch.bfloat16, device="cuda")
            for _ in range(3):
                pathn(xs, w)  # warm the workspace the way prewarm() does
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                buf.copy_(pathn(xs, w))
            g.replay()
            torch.cuda.synchronize()
            first = buf.clone()
            replay_bad = 0
            worst = 0.0
            for _ in range(reps):
                buf.zero_()
                g.replay()
                torch.cuda.synchronize()
                if not torch.equal(buf, first):
                    replay_bad += 1
                    worst = max(
                        worst, (buf.float() - first.float()).abs().max().item()
                    )
            rec["graph_replay_differ"] = replay_bad
            rec["graph_replay_maxdiff"] = worst
            rec["graph_err"] = rel(first, ref)
        out.append(rec)
        print(
            f"m={m:<6}k={k:<5}n={n}  pathN_err={rec['err_pathn']:.3e} "
            f"fall_err={rec['err_fallthrough']:.3e} "
            f"row_eq={rec['row_equal_pathn']} row_d={rec['row_maxdiff_pathn']:.2e} "
            f"rep_eq={rec['rep_identical']}({rec['rep_distinct']}) "
            f"rep_d={rec['rep_maxdiff']:.2e} "
            f"inter_eq={rec['inter_identical']} inter_d={rec['inter_maxdiff']:.2e}"
            + (
                f" graph_diff={rec['graph_replay_differ']}/{reps}"
                f" graph_d={rec['graph_replay_maxdiff']:.2e}"
                f" graph_err={rec['graph_err']:.3e}"
                if graphs
                else ""
            ),
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="5,6,7,8,9")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--out", default="/results/probe")
    ap.add_argument("--shapes", default="")
    a = ap.parse_args()
    ns = [int(x) for x in a.ns.split(",")]
    shapes = SHAPES
    if a.shapes:
        shapes = [
            (int(p.split("x")[0]), int(p.split("x")[1])) for p in a.shapes.split(",")
        ]
    torch.cuda.init()
    print(f"device={torch.cuda.get_device_name(0)} torch={torch.__version__}")
    from vllm import _custom_ops as ops

    print("stats at start:", ops.dense_gemm_bf16_gfx90a_stats())
    os.makedirs(a.out, exist_ok=True)
    recs: list[dict] = []
    for m, k in shapes:
        try:
            recs += check_shape(m, k, ns, a.reps, a.graphs)
        except Exception as e:  # noqa: BLE001 -- a dead shape is a finding
            print(f"m={m} k={k} FAILED {type(e).__name__}: {e}", flush=True)
            recs.append({"m": m, "k": k, "error": f"{type(e).__name__}: {e}"})
    path = os.path.join(a.out, "gemmcheck.json")
    json.dump(recs, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    bad = [
        r
        for r in recs
        if r.get("error")
        or not r.get("row_equal_pathn", True)
        or not r.get("rep_identical", True)
        or not r.get("inter_identical", True)
        or r.get("graph_replay_differ", 0)
    ]
    print(f"\nSUSPECT: {len(bad)} / {len(recs)} (m,k,n) combinations")
    for r in bad:
        print("   ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
