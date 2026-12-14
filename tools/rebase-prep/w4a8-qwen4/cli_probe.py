"""Prove the approved flag set against the REAL wheel CLI, on a GPU-less pod.

`vllm serve --help` cannot run in this image without a device: importing
`vllm.platforms.rocm` calls `_get_gcn_arch()`, which calls
`torch.cuda.get_device_properties("cuda")` at module import
(`vllm/platforms/rocm.py:211`), so even `--help` dies with
`RuntimeError: No CUDA GPUs are available`. This shim substitutes the single
properties object that call needs, and nothing else, so the real argparse and the
real entrypoint run unmodified.

Two runs:
  help  -> the actual `vllm serve --help` text (the operator's reference)
  parse -> the full approved argv; an unknown flag makes argparse exit 2 with
           "unrecognized arguments" BEFORE any engine work, a known one lets it
           reach engine construction (which then fails for lack of a GPU here)

Usage: cli_probe.py help|parse
"""

from __future__ import annotations

import sys

import torch


class _Props:
    gcnArchName = "gfx90a:sramecc+:xnack-"
    name = "AMD Instinct MI210"
    total_memory = 64 * 2**30


torch.cuda.get_device_properties = lambda *a, **k: _Props()

MODEL = "/srv/models/Qwen4-35B-A3B"

FLAGS = [
    "--tensor-parallel-size", "2",
    "--trust-remote-code",
    "--served-model-name", "qwen4-speed",
    "--port", "8123",
    "--max-num-seqs", "128",
    "--async-scheduling",
    "--enable-prefix-caching",
    "--seed", "42",
    "--generation-config=auto",
    "--gpu-memory-utilization", "0.95",
    "--max-num-batched-tokens", "4096",
    "--optimization-level", "3",
    "-cc.cudagraph_mode=FULL_DECODE_ONLY",
    "--max-cudagraph-capture-size", "256",
    "-cc.pass_config.fuse_norm_quant=True",
    "--performance-mode", "interactivity",
]


def main() -> int:
    from vllm.entrypoints.cli.main import main as vllm_main

    if sys.argv[1] == "help":
        sys.argv = ["vllm", "serve", MODEL, "--help"]
    else:
        sys.argv = ["vllm", "serve", MODEL, *FLAGS]
    vllm_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
