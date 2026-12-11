"""The production dispatch, both arms, against an fp64 reference.

Calls `rocm_unquantized_gemm_impl` — the function the model actually goes
through — not the raw op, so what is checked is the routing as well as the
arithmetic. Three assertions, each of which can fail:

  1. every shape matches fp64 (cosine, max deviation) in BOTH arms: path N is a
     summation-order change, not a different answer;
  2. an excluded shape's and an out-of-band n's output is bit-identical between
     the arms (so the table and the band really hold). The POSITIVE direction is
     only counted, not required: two different summation orders, both fp32
     accurate to ~1e-7, round to the same bf16 most of the time — measured, 9 of
     the 11 routed shapes change and 2 do not. The real proof that path N ran is
     the rocprofv3 kernel name, which the session takes separately; a green byte
     comparison here would be a claim this test cannot support either way.
  3. `dense_gemm_bf16_gfx90a_stats()` — the kernel's own report — names the plan
     after a routed call.
"""

import os

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.utils import (
    _PATH_N_SHAPES,
    rocm_unquantized_gemm_impl,
)

# The three families the campaign measured path N to LOSE on, at the shapes the
# served model gives them: they must keep the shipped path.
EXCLUDED = [(124160, 2048), (10240, 2048), (256, 8192)]
ROUTED = sorted(_PATH_N_SHAPES)

COS_GATE = 0.99999
REL_GATE = 1.0e-2


def arm(flag: int) -> None:
    os.environ["VLLM_ROCM_DENSE_GEMM_PATH_N"] = str(flag)


def ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.double() @ w.double().T


def metrics(y: torch.Tensor, r: torch.Tensor) -> tuple[float, float]:
    yf = y.double().flatten()
    rf = r.flatten()
    cos = float(torch.dot(yf, rf) / (yf.norm() * rf.norm()))
    rel = float((yf - rf).abs().max() / rf.abs().max())
    return cos, rel


failures = []
changed: list[tuple[int, int, int]] = []
print(
    f"{'shape':>16} {'n':>2} | {'f0 cos':>11} {'f0 rel':>9} | "
    f"{'f1 cos':>11} {'f1 rel':>9} | {'same':>5} {'routed':>6}"
)
for m, k in ROUTED + EXCLUDED:
    for n in (4, 6, 7, 8):
        torch.manual_seed(n * 1000 + m)
        x = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        r = ref(x, w)
        out = {}
        for flag in (0, 1):
            arm(flag)
            out[flag] = rocm_unquantized_gemm_impl(x, w)
        cos0, rel0 = metrics(out[0], r)
        cos1, rel1 = metrics(out[1], r)
        same = bool(torch.equal(out[0], out[1]))
        routed = (m, k) in _PATH_N_SHAPES and 6 <= n <= 8
        print(
            f"{str((m, k)):>16} {n:>2} | {cos0:11.8f} {rel0:9.2e} | "
            f"{cos1:11.8f} {rel1:9.2e} | {str(same):>5} {str(routed):>6}"
        )
        if cos0 < COS_GATE or rel0 > REL_GATE:
            failures.append(f"flag0 off-reference at {(m, k)} n={n}")
        if cos1 < COS_GATE or rel1 > REL_GATE:
            failures.append(f"flag1 off-reference at {(m, k)} n={n}")
        if routed and not same:
            changed.append((m, k, n))
        if not routed and not same:
            failures.append(f"{(m, k)} n={n} was routed, and should not have been")

print(
    f"routed shapes whose output changed between the arms: {len(changed)}"
    f" of {sum(1 for m, k in ROUTED for n in (6, 7, 8))}"
)

# The kernel's own report, after a routed call at flag = 1.
arm(1)
torch.manual_seed(7)
x = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
rocm_unquantized_gemm_impl(x, w)
stats = ops.dense_gemm_bf16_gfx90a_stats()
print("stats after a routed call (MT, split-K, burst, grid):", stats)
if stats == [0, 0, 0, 0]:
    failures.append("dense_gemm_bf16_gfx90a_stats() reports no launch")

arm(0)
print("VERDICT:", "PASS" if not failures else "FAIL")
for f in failures:
    print("  FAILURE:", f)
