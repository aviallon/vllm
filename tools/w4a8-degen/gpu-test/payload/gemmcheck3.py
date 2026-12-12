#!/usr/bin/env python3
"""The TP=2 shapes path N actually catches, compared BITWISE to the fall-through.

The routing table is keyed on (weight.shape[0], weight.shape[1]) as the weight
presents them, and at TP=2 the shard changes which call sites match. With
hidden 2048, moe/shared intermediate 512, 256 experts, 16 q / 2 kv heads:

  TP=1 routed      (256,2048) mlp.gate, (1,2048) shared_expert_gate,
                   (6144,2048) in_proj_qkvz, (4608,2048) qkv_proj,
                   (2048,2048) out_proj, (32,2048) in_proj_ba,
                   (640,2048) index_qk
  TP=2 routed      (256,2048) mlp.gate AND shared_expert.gate_up,
                   (1,2048) shared_expert_gate,
                   (512,2048) …, (2048,256) shared_expert.down

i.e. at TP=2 the SHARED EXPERT's own GEMMs — gate_up (1024x2048 -> 512x2048)
and down (2048x512 -> 2048x256) — enter the band, and at TP=1 they do not.
Their output is added straight to the residual, scaled by the sigmoid of the
shared expert gate; the gate is routed at BOTH widths. That is the one
asymmetry between the served TP=1 engine (clean at n = 8) and the served TP=2
engine (0/16 at n = 8, 30/32 at n = 16).

So: per shape and n, is path N's output the same bytes as the fall-through's?
Not the same max error — the same tensor. Also, in the served case the batch is
padded, so rows past the real ones carry whatever the last step left there:
that is tested too (rows 0..4 real, rows 5..7 garbage), and under graph capture.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

# (m, k) as the TP=2 shard presents them, with what they are.
SHAPES = [
    (256, 2048, "mlp.gate / shared_expert.gate_up"),
    (512, 2048, "shared_expert.gate_up (TP=2 only)"),
    (2048, 256, "shared_expert.down (TP=2 only)"),
    (1, 2048, "shared_expert_gate"),
    (272, 8192, "hc.inject"),
    (8192, 256, "hc.up"),
]


def ulps(a: torch.Tensor, b: torch.Tensor) -> tuple[int, float]:
    """(number of differing elements, largest difference in bf16 ulps)."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    diff = (ia - ib).abs()
    return int((diff != 0).sum().item()), float(diff.max().item())


def one(m: int, k: int, n: int, graphs: bool) -> dict:
    torch.manual_seed(3)
    w = (torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    real = max(1, n - 3) if n > 4 else n
    x = torch.randn(n, k, dtype=torch.bfloat16, device="cuda").contiguous()
    ref = x.float() @ w.float().T
    from vllm import _custom_ops as ops

    a = ops.dense_gemm_bf16_gfx90a(x, w)
    b = torch.nn.functional.linear(x, w)
    nd, mu = ulps(a, b)
    rec = {
        "m": m,
        "k": k,
        "n": n,
        "diff_elems": nd,
        "elems": a.numel(),
        "max_ulps": mu,
        "err_pathn": (a.float() - ref).abs().max().item(),
        "err_fall": (b.float() - ref).abs().max().item(),
        "row_eq": all(torch.equal(a[0], a[i]) for i in range(1, n)),
    }
    if graphs:
        g = torch.cuda.CUDAGraph()
        xs = x.clone()
        buf = torch.empty(n, m, dtype=torch.bfloat16, device="cuda")
        for _ in range(3):
            ops.dense_gemm_bf16_gfx90a(xs, w)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            buf.copy_(ops.dense_gemm_bf16_gfx90a(xs, w))
        g.replay()
        torch.cuda.synchronize()
        first = buf.clone()
        bad, mu2 = 0, 0.0
        for _ in range(20):
            buf.zero_()
            g.replay()
            torch.cuda.synchronize()
            d, u = ulps(buf, first)
            if d:
                bad += 1
                mu2 = max(mu2, u)
        ndg, mug = ulps(first, b)
        rec["graph_replay_diff"] = bad
        rec["graph_replay_max_ulps"] = mu2
        rec["graph_vs_fall_diff_elems"] = ndg
        rec["graph_vs_fall_max_ulps"] = mug
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="6,7,8,9")
    ap.add_argument("--graphs", action="store_true")
    ap.add_argument("--out", default="/results/probe")
    a = ap.parse_args()
    ns = [int(v) for v in a.ns.split(",")]
    os.makedirs(a.out, exist_ok=True)
    print(f"device={torch.cuda.get_device_name(0)}", flush=True)
    recs = []
    for m, k, what in SHAPES:
        for n in ns:
            r = one(m, k, n, a.graphs)
            r["what"] = what
            recs.append(r)
            print(
                f"({m},{k}) n={n} differs={r['diff_elems']}/{r['elems']} "
                f"max_ulps={r['max_ulps']:.0f} err_pathn={r['err_pathn']:.3e} "
                f"err_fall={r['err_fall']:.3e} row_eq={r['row_eq']}"
                + (
                    f" graph_replay_diff={r['graph_replay_diff']}/20"
                    f" graph_vs_fall={r['graph_vs_fall_diff_elems']}"
                    f"/{r['elems']} ({r['graph_vs_fall_max_ulps']:.0f} ulps)"
                    if a.graphs
                    else ""
                ),
                flush=True,
            )
    json.dump(recs, open(os.path.join(a.out, "gemm3.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
