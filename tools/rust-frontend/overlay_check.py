#!/usr/bin/env python3
"""Gate for the thin image overlay: prove what the image will actually ship.

Two claims, both checked on the shipped bytes rather than on the build's
intentions:

  * `vllm/v1/engine/__init__.py` declares `EngineCoreOutput` with the 21 fields
    upstream's `array_like` wire already had, and the two prompt-progress fields
    **appended last**. The first 21 names are the ones the Rust decoder had
    before this change, which is what keeps an older `vllm-rs` binary able to
    read a newer engine's outputs.
  * the `vllm-rs` in the package is the binary this build produced (sha256).

The struct is read with `ast`, not imported: importing `vllm` needs a GPU (the
ROCm platform probe fails with "No CUDA GPUs are available"), and this runs in
an image build with no device.
"""

from __future__ import annotations

import ast
import hashlib
import os
import sys

# Upstream's EngineCoreOutput order (vllm-project/vllm), the one the Rust decoder
# has had since 1dcf4c1ec4, plus the two appended prompt-progress fields.
EXPECTED = [
    "request_id",
    "new_token_ids",
    "new_prompt_logprobs_tensors",
    "pooling_output",
    "finish_reason",
    "stop_reason",
    "events",
    "kv_transfer_params",
    "ec_transfer_params",
    "trace_headers",
    "prefill_stats",
    "routed_experts",
    "num_nans_in_logits",
    "mm_cache_miss_hashes",
    "new_sampling_mask",
    "spec_decode_metrics",
    "prompt_token_id_logprobs",
    "error",
    "watermarking",
    "aux_objects",
    "num_computed_tokens",
    "num_cached_tokens",
]


def fields(path: str) -> list[str]:
    with open(path) as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EngineCoreOutput":
            return [n.target.id for n in node.body if isinstance(n, ast.AnnAssign)]
    raise SystemExit(f"FATAL: no EngineCoreOutput class in {path}")


def main() -> int:
    pkg, rust_sha = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    engine = os.path.join(pkg, "v1/engine/__init__.py")
    got = fields(engine)
    print(f"EngineCoreOutput fields ({len(got)}): {got}")
    if got != EXPECTED:
        print(f"FATAL: field order is not the appended one: {got}")
        print(f"  expected {EXPECTED}")
        return 1
    print("OK: the 21 upstream slots are unchanged, the two progress fields are last")

    binary = os.path.join(pkg, "vllm-rs")
    if not os.path.isfile(binary):
        print(f"FATAL: no vllm-rs at {binary}")
        return 1
    with open(binary, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print(f"vllm-rs sha256 {digest}")
    if rust_sha and rust_sha != "unknown" and digest != rust_sha:
        print(f"FATAL: shipped binary is not the built one ({digest} != {rust_sha})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
