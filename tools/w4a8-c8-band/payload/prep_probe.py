"""The prep band, through the production op, at M = 1, 4 and 8.

The oracle is built from the LOGICAL int4 codes and their fp32 scales (not from
the packed buffer): the packed layouts are already gated by the wave-12 and
path-N campaigns and by the image's own numel checks, and the repo's own
`reference_w4a8` cannot read a V5 buffer at all — it dequantizes whatever it is
handed as `[E, N, K/2]`, which is the V1 shape, so it raises on the default
layout. This emulates the same pipeline (per-token int8 activation, int4
weights, silu-mul, per-32 int8 intermediate, fp32 atomic accumulation) from the
weights as the loader holds them before packing.

Also dumps the op output per (arm, M) for a cross-arm diff, times the op at M=8,
and — when run under rocprofv3 — is the census: which prep kernels are on the
wire in each arm.
"""

from __future__ import annotations

import json
import os
import sys

import torch

GROUP = 128

E, H, IM, TOPK = 256, 2048, 256, 8


def quantize_rows(rows: torch.Tensor):
    r, k = rows.shape
    g = rows.reshape(r, k // GROUP, GROUP).to(torch.float32)
    amax = g.abs().amax(dim=-1, keepdim=True)
    s = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    code = torch.clamp(torch.round(g / s), -7, 7)
    return code.reshape(r, k).to(torch.int8), s.reshape(r, k // GROUP)


def make_weights(seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randn(E, 2 * IM, H, generator=gen) * 0.5
    w2 = torch.randn(E, H, IM, generator=gen) * 0.5
    q13, s13 = quantize_rows(w13.reshape(E * 2 * IM, H))
    q2, s2 = quantize_rows(w2.reshape(E * H, IM))
    return (
        q13.reshape(E, 2 * IM, H).to("cuda"),
        q2.reshape(E, H, IM).to("cuda"),
        s13.reshape(E, 2 * IM, H // GROUP).to("cuda", torch.float32),
        s2.reshape(E, H, IM // GROUP).to("cuda", torch.float32),
    )


def route(m: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    x = torch.randn(m, H, generator=gen, dtype=torch.float32)
    ids = torch.randint(0, E, (m, TOPK), generator=gen, dtype=torch.int32)
    w = torch.rand(m, TOPK, generator=gen, dtype=torch.float32)
    w = w / w.sum(dim=-1, keepdim=True)
    return x.to("cuda"), ids.to("cuda"), w.to("cuda")


def per_token_int8(x: torch.Tensor):
    mx = x.to(torch.float32).abs().amax(dim=-1, keepdim=True)
    s = torch.where(mx > 0, mx / 127.0, torch.ones_like(mx))
    q = torch.clamp(torch.round(x.to(torch.float32) / s), -127, 127)
    return q.to(torch.int8), s


@torch.no_grad()
def reference(x, ids, w, q13, q2, s13, s2):
    """fp32 emulation of the kernel's fused pipeline, from the logical weights."""
    d13 = q13.to(torch.float32) * s13.repeat_interleave(GROUP, dim=-1)
    d2 = q2.to(torch.float32) * s2.repeat_interleave(GROUP, dim=-1)
    xq, xs = per_token_int8(x)
    out = torch.zeros(x.shape[0], H, dtype=torch.float32, device=x.device)
    for t in range(x.shape[0]):
        xrow = xq[t].to(torch.float32) * xs[t, 0]
        for j in range(TOPK):
            e = int(ids[t, j])
            c1 = d13[e] @ xrow  # [2I] logical order: gate [0,I), up [I,2I)
            y = torch.nn.functional.silu(c1[:IM]) * c1[IM:]
            y32 = y.reshape(IM // 32, 32)
            ya = y32.abs().amax(dim=-1, keepdim=True)
            ys = torch.where(ya > 0, ya / 127.0, torch.ones_like(ya))
            yq = torch.clamp(torch.round(y32 / ys), -127, 127)
            ydeq = (yq * ys).reshape(IM)
            out[t] += float(w[t, j]) * (d2[e] @ ydeq)
    return out.to(x.dtype)


def run_op(x, ids, w, q13, q2, s13, s2):
    from vllm import _custom_ops
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        convert_to_w4a8_int8_moe_format_gfx90a,
        w4a8_weight_layout,
    )

    p13, p2, ps13, ps2 = convert_to_w4a8_int8_moe_format_gfx90a(q13, q2, s13, s2, GROUP)
    _, layout, pad = w4a8_weight_layout()
    out = torch.empty_like(x)
    _custom_ops.moe_w4a8_moe_gfx90a(
        out, x, ids, w, p13, ps13, p2, ps2, TOPK, layout, pad
    )
    return out


def rel_dev(a, b):
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    den = b.abs().amax().clamp(min=1e-6)
    return ((a - b).abs().amax() / den).item()


def main() -> int:
    arm = sys.argv[1] if len(sys.argv) > 1 else "unset"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    dump = sys.argv[3] if len(sys.argv) > 3 else ""
    print(f"arm={arm} shape E={E} H={H} I={IM} topk={TOPK}")
    print("chain env:", os.environ.get("VLLM_W4A8_FUSE_CHAIN", "<unset>"))

    cells = []
    ok = True
    for M in (1, 4, 8):
        q13, q2, s13, s2 = make_weights(seed=M)
        x, ids, w = route(M, seed=M)
        got = run_op(x, ids, w, q13, q2, s13, s2)
        ref = reference(x, ids, w, q13, q2, s13, s2)
        dev = rel_dev(got, ref)
        band = "GEMV (M<=4)" if M <= 4 else "GEMM (M>4)"
        print(f"M={M} band={band} op-vs-reference rel_dev={dev:.3e} gate=1e-3")
        cells.append({"M": M, "band": band, "rel_dev": dev})
        ok = ok and dev < 1e-3
        if dump:
            torch.save(got.float().cpu(), f"{dump}-M{M}.pt")
    print("OP_VS_REFERENCE_VERDICT", "PASS" if ok else "FAIL")

    if reps:
        q13, q2, s13, s2 = make_weights(seed=8)
        x, ids, w = route(8, seed=8)
        from vllm import _custom_ops
        from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
            convert_to_w4a8_int8_moe_format_gfx90a,
            w4a8_weight_layout,
        )

        p13, p2, ps13, ps2 = convert_to_w4a8_int8_moe_format_gfx90a(
            q13, q2, s13, s2, GROUP
        )
        _, layout, pad = w4a8_weight_layout()
        o = torch.empty_like(x)
        call = lambda: _custom_ops.moe_w4a8_moe_gfx90a(  # noqa: E731
            o, x, ids, w, p13, ps13, p2, ps2, TOPK, layout, pad
        )
        for _ in range(20):
            call()
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(reps):
            call()
        t1.record()
        torch.cuda.synchronize()
        us = t0.elapsed_time(t1) * 1e3 / reps
        print(f"TIME M=8 reps={reps} us_per_call={us:.2f}")
        cells.append({"M": 8, "us_per_call": us})

    print("CELLS " + json.dumps(cells))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
