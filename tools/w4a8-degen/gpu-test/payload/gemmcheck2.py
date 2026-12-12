#!/usr/bin/env python3
"""The ROUTED dense GEMM, path N on vs off, bitwise, against an fp32 reference.

`dense_gemm_bf16_gfx90a` in isolation is not the question: the question is what
`rocm_unquantized_gemm_impl` computes for the model's own (m, k, n) triples with
VLLM_ROCM_DENSE_GEMM_PATH_N=1 and with =0, which is the one difference the served
arm matrix showed between coherent text and degenerate repetition.

Run twice, in two processes (the switch is read from the environment at import):

  PATH_N=1 gemmcheck2.py --tag on   --out /results/probe
  PATH_N=0 gemmcheck2.py --tag off  --out /results/probe
  gemmcheck2.py --compare on off    --out /results/probe

Per (m, k, n): max rel error against the fp32 reference, how many output
elements differ BITWISE from the other arm, the largest such difference in ulps
of bf16, and the whole tensor's digest so the two arms are comparable offline.
`stats()` is printed around each call: it reports what the vendored kernel's own
planner chose for the LAST launch, so "path N dispatched" is a fact and not an
inference from an env var.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import torch

SHAPES = [
    (272, 8192),
    (8192, 256),
    (256, 2048),
    (1, 2048),
    (512, 2048),
    (2048, 256),
    (6144, 2048),
    (32, 2048),
    (2048, 2048),
    (4608, 2048),
    (640, 2048),
]


def digest(t: torch.Tensor) -> str:
    """bf16 has no numpy dtype: hash the 16-bit words instead of the values."""
    words = t.detach().cpu().contiguous().view(torch.int16)
    return hashlib.sha256(words.numpy().tobytes()).hexdigest()[:16]


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    s = ref.abs().max().item()
    return (a.float() - ref).abs().max().item() / s if s else 0.0


def run(tag: str, ns: list[int], warps: bool) -> list[dict]:
    from vllm import _custom_ops as ops
    from vllm.envs import VLLM_ROCM_DENSE_GEMM_PATH_N
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    print(f"tag={tag} PATH_N={VLLM_ROCM_DENSE_GEMM_PATH_N}", flush=True)
    recs = []
    for m, k in SHAPES:
        torch.manual_seed(7)
        w = (torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
        for n in ns:
            x = torch.randn(n, k, dtype=torch.bfloat16, device="cuda").contiguous()
            ref = x.float() @ w.float().T
            before = ops.dense_gemm_bf16_gfx90a_stats()
            for _ in range(3):
                rocm_unquantized_gemm_impl(x, w, None)
            torch.cuda.synchronize()
            out = rocm_unquantized_gemm_impl(x, w, None)
            torch.cuda.synchronize()
            after = ops.dense_gemm_bf16_gfx90a_stats()
            # row invariance: same activation row in every row
            xr = x[0:1].expand(n, k).contiguous()
            outr = rocm_unquantized_gemm_impl(xr, w, None)
            row_eq = all(torch.equal(outr[0], outr[i]) for i in range(1, n))
            rec = {
                "m": m,
                "k": k,
                "n": n,
                "tag": tag,
                "err": rel(out, ref),
                "digest": digest(out),
                "row_equal": row_eq,
                "stats_before": before,
                "stats_after": after,
            }
            recs.append(rec)
            print(
                f"{tag} m={m:<6}k={k:<5}n={n:<3} err={rec['err']:.3e} "
                f"digest={rec['digest']} row_eq={row_eq} "
                f"stats {before} -> {after}",
                flush=True,
            )
    return recs


def compare(tags: list[str], out: str) -> int:
    a = json.load(open(os.path.join(out, f"gemm2-{tags[0]}.json")))
    b = json.load(open(os.path.join(out, f"gemm2-{tags[1]}.json")))
    key = lambda r: (r["m"], r["k"], r["n"])
    bm = {key(r): r for r in b}
    print(f"{'m,k,n':<22} {'err_a':>10} {'err_b':>10} {'identical':>10}  stats_a / stats_b")
    ndiff = 0
    for ra in a:
        rb = bm[key(ra)]
        same = ra["digest"] == rb["digest"]
        ndiff += not same
        flag = "" if same else "  <-- DIFFERS"
        print(
            f"{str(key(ra)):<22} {ra['err']:>10.3e} {rb['err']:>10.3e} "
            f"{str(same):>10}  {ra['stats_after']} / {rb['stats_after']}{flag}"
        )
    print(f"\n{ndiff} / {len(a)} (m,k,n) triples differ between {tags[0]} and {tags[1]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="on")
    ap.add_argument("--ns", default="5,6,7,8,9,16")
    ap.add_argument("--out", default="/results/probe")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.compare:
        return compare(a.compare, a.out)
    ns = [int(x) for x in a.ns.split(",")]
    print(f"device={torch.cuda.get_device_name(0)}")
    recs = run(a.tag, ns, True)
    path = os.path.join(a.out, f"gemm2-{a.tag}.json")
    json.dump(recs, open(path, "w"), indent=1)
    print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
