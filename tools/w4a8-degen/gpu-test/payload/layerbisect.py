#!/usr/bin/env python3
"""Which module first makes a batch of identical sequences disagree with itself?

Every row of a forward pass that carries the SAME prompt must produce the same
numbers: a batch is a stack of independent sequences, so any difference between
two of its row blocks is the corruption itself, wherever it first appears. This
walks the model with forward hooks and reports, per leaf module, the largest
row-block-vs-row-block difference — the first non-zero module is the culprit,
for the price of one process instead of one session per suspect.

  layerbisect.py --n 5                 # eager: is it the batch arithmetic?
  layerbisect.py --n 5 --cudagraph     # same question under FULL_DECODE_ONLY
  layerbisect.py --n 4                 # the control that must stay clean

Prefill rows and decode rows are told apart by the block size (a prefill block
is many rows, a decode block is one), not by a flag, so both are measured in
the same run.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("VLLM_ROCM_DENSE_GEMM_PATH_N", "1")
os.environ.setdefault("VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION", "1")

import torch  # noqa: E402

MODEL = os.environ.get("MODEL", "/srv/models/Qwen4-35B-A3B-W4A8")

PROMPT = (
    "harbour ledger mustard cylinder province galaxy lantern fabric orchard membrane "
    "tremor quilt compass brisket ventricle pasture thimble almanac driftwood raffle "
    "spindle turbine vinegar cello mandate gravel palette sonnet cavity lattice beacon "
    "parsnip trundle accordion fountain gantry hollow inkwell juniper kettle lozenge "
    "marble nimbus obelisk pigment quarry riddle saffron tundra umbrella vellum walnut "
    "yeast zephyr anvil bracket cinder.\nQuestion: What is 17 * 23? Answer with the "
    "number only."
)


def rowdiff(t: torch.Tensor, n: int) -> tuple[float, int]:
    """(max |block i - block 0|, rows per block) over the n requests in a tensor."""
    if not isinstance(t, torch.Tensor) or t.dim() == 0 or t.numel() == 0:
        return float("nan"), 0
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return float("nan"), 0
    if t.shape[0] % n or t.shape[0] // n < 1:
        return float("nan"), 0
    per = t.shape[0] // n
    rows = t.reshape(t.shape[0], -1)
    ref = rows[:per].float()
    worst = 0.0
    for i in range(1, n):
        blk = rows[i * per : (i + 1) * per].float()
        worst = max(worst, float((blk - ref).abs().max()))
    return worst, per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--cudagraph", action="store_true")
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--top", type=int, default=0, help="0 = all modules above tolerance")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    cfg = dict(
        model=MODEL,
        trust_remote_code=True,
        tensor_parallel_size=a.tp,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        enforce_eager=not a.cudagraph,
    )
    if a.cudagraph:
        cfg["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "max_cudagraph_capture_size": 16,
        }
    llm = LLM(**cfg)
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    prefill: dict[str, float] = {}
    decode: dict[str, float] = {}
    armed = {"on": False}

    def hook(name: str):
        def fn(_mod, _inp, out):
            if not armed["on"]:
                return
            t = out[0] if isinstance(out, tuple) else out
            v, per = rowdiff(t, a.n)
            if v != v:
                return
            d = prefill if per > 1 else decode
            if name not in d or d[name] < v:
                d[name] = v

        return fn

    handles = [
        mod.register_forward_hook(hook(name))
        for name, mod in model.named_modules()
        if name and not list(mod.children())
    ]

    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=42)
    # Warmup: compiles, graph capture and first-touch JIT happen here, unarmed.
    llm.generate([PROMPT], params, use_tqdm=False)
    armed["on"] = True
    res = llm.generate([PROMPT] * a.n, params, use_tqdm=False)
    armed["on"] = False
    for h in handles:
        h.remove()

    rows = []
    for name in sorted(set(prefill) | set(decode)):
        p = prefill.get(name, float("nan"))
        d = decode.get(name, float("nan"))
        worst = max([x for x in (p, d) if x == x] or [float("nan")])
        rows.append((name, p, d, worst))
    rows = [r for r in rows if r[3] == r[3]]
    rows.sort(key=lambda r: -r[3])
    print(f"n={a.n} cudagraph={a.cudagraph} leaf modules measured={len(rows)}")
    print(f"{'max|d| prefill':>16} {'max|d| decode':>16}  module")
    for name, p, d, w in rows[:30]:
        print(f"{p:>16.4e} {d:>16.4e}  {name}")
    bad = [r for r in rows if r[3] > a.tolerance]
    print(f"modules above tolerance {a.tolerance}: {len(bad)}")
    for name, p, d, w in bad[:20]:
        print(f"   {w:.3e}  {name}")
    print("--- text (request 0) ---")
    print(repr(res[0].outputs[0].text[:200]))
    texts = {r.outputs[0].text for r in res}
    print(f"distinct completions across the {a.n} identical requests: {len(texts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
