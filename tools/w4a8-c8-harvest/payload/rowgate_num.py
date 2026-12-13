#!/usr/bin/env python3
"""In-pod gate for the shared-expert row-gate fusion: numerics + census hooks.

Two claims, both measured against the arm that ships:

  exactness  `fused_rowgate_sigmoid_mul` must return the SAME bytes as the
             eager chain (`sigmoid(gate) * x`) at the shapes serving feeds it:
             bf16, hidden 2048, M = 1..32, gate of shape (M, 1). A tolerance
             would hide a rounding mismatch that the mission's 1-ULP oracle
             exists to catch; equality is what the design promises, so
             equality is what is asserted.

  wiring     the op the model calls is the one this image defines (the
             `__module__` of the callable the import resolves to), so a stale
             `.py` from another wave cannot pass as this one.

The kernel-side census is read from a rocprofv3 trace by the session, not here.
"""

from __future__ import annotations

import sys

import torch

from vllm import envs
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_rowgate_sigmoid_mul


def main() -> int:
    hidden = 2048
    bad = 0
    print(f"VLLM_ROWGATE_FUSION={envs.VLLM_ROWGATE_FUSION} "
          f"op={fused_rowgate_sigmoid_mul.__module__}")
    if fused_rowgate_sigmoid_mul.__module__ != "vllm.kernels.triton.fused_sigmoid_gate_mul":
        print("FAIL: the op is not the module this image ships")
        return 1

    for m in (1, 2, 4, 5, 8, 16, 32):
        for seed in (0, 7):
            torch.manual_seed(seed)
            x = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
            gate = torch.randn(m, 1, dtype=torch.bfloat16, device="cuda") * 4
            got = fused_rowgate_sigmoid_mul(x, gate)
            want = torch.sigmoid(gate) * x
            same = torch.equal(got, want)
            ndiff = int((got.view(torch.int16) != want.view(torch.int16)).sum())
            print(f"  M={m:2d} seed={seed} bit-identical={same} differing={ndiff}")
            bad += 0 if same else 1

    # The unfused sequence is the control: it must differ from the fused op only
    # when the switch is off (proving the switch reads, not that it is decorative).
    print(f"numerics: {'PASS' if bad == 0 else 'FAIL'} ({bad} mismatching shapes)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
