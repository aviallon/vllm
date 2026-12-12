#!/usr/bin/env python3
"""Which module first makes a batch of identical sequences disagree with itself?

Every row of a forward pass that carries the SAME prompt must produce the same
numbers: a batch is a stack of independent sequences, so any difference between
two of its row blocks is the corruption itself, wherever it first appears. This
walks the model with forward hooks and reports, per leaf module, the largest
row-block-vs-row-block difference, IN EXECUTION ORDER — the first module above
the tolerance is the answer, not the biggest one (a cascade makes everything
downstream look worse).

  layerbisect.py --n 5                 # eager: is it the batch arithmetic?
  layerbisect.py --n 5 --cudagraph     # same question under FULL_DECODE_ONLY
  layerbisect.py --n 2                 # does it already show at two rows?

Prefill rows and decode rows are told apart by the block size (a prefill block
is many rows, a decode block is one), not by a flag, so both are measured in the
same run.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("VLLM_ROCM_DENSE_GEMM_PATH_N", "1")
# The module tree lives in the worker, and with V1 multiprocessing ON that is a
# child process this script cannot hook (measured: "could not reach the module
# tree"). The in-process engine is the supported way to keep it here.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION", "1")

import torch  # noqa: E402

MODEL = os.environ.get("MODEL", "/srv/models/Qwen4-35B-A3B-W4A8")

WORDS = (
    "harbour ledger mustard cylinder province galaxy lantern fabric orchard membrane "
    "tremor quilt compass brisket ventricle pasture thimble almanac driftwood raffle "
    "spindle turbine vinegar cello mandate gravel palette sonnet cavity lattice beacon "
    "parsnip trundle accordion fountain gantry hollow inkwell juniper kettle lozenge "
    "marble nimbus obelisk pigment quarry riddle saffron tundra umbrella vellum walnut "
    "yeast zephyr anvil bracket cinder"
).split()


def make_prompt(words: int) -> str:
    out: list[str] = []
    i = 0
    while len(out) < words:
        out.extend(WORDS[i % len(WORDS)] for i in range(i, i + 12))
        out.append(".")
        i += 12
    return " ".join(out) + "\nQuestion: What is 17 * 23? Answer with the number only."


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
    ap.add_argument("--max-tokens", type=int, default=3)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--cudagraph", action="store_true")
    ap.add_argument("--tolerance", type=float, default=1e-2)
    ap.add_argument("--prompt-words", type=int, default=120)
    ap.add_argument("--print-all", action="store_true")
    a = ap.parse_args()
    prompt = make_prompt(a.prompt_words)

    from vllm import LLM, SamplingParams

    cfg = dict(
        model=MODEL,
        trust_remote_code=True,
        tensor_parallel_size=a.tp,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        enforce_eager=not a.cudagraph,
    )
    if a.cudagraph:
        cfg["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "max_cudagraph_capture_size": 16,
        }
    llm = LLM(**cfg)
    model = None
    for path in (
        "llm_engine.model_executor.driver_worker.model_runner.model",
        "llm_engine.model_executor.driver_worker.worker.model_runner.model",
        "llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model",
    ):
        obj = llm
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if hasattr(obj, "named_modules"):
            model = obj
            print(f"model resolved through {path}", flush=True)
            break
    if model is None:
        print("FATAL: could not reach the module tree; hooks not installed", flush=True)
        return 2

    order: list[str] = []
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

    handles = []
    for name, mod in model.named_modules():
        if not name or list(mod.children()):
            continue
        order.append(name)
        handles.append(mod.register_forward_hook(hook(name)))

    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=42)
    llm.generate([prompt], params, use_tqdm=False)  # warmup: compiles, captures
    armed["on"] = True
    res = llm.generate([prompt] * a.n, params, use_tqdm=False)
    armed["on"] = False
    for h in handles:
        h.remove()

    print(f"n={a.n} cudagraph={a.cudagraph} tp={a.tp} "
          f"prompt_words={a.prompt_words} leaf modules={len(order)}")
    print(f"{'prefill |d|':>12} {'decode |d|':>12}  module (execution order)")
    first_bad = None
    nbad = 0
    for name in order:
        p = prefill.get(name, float("nan"))
        d = decode.get(name, float("nan"))
        worst = max([x for x in (p, d) if x == x] or [float("nan")])
        bad = worst == worst and worst > a.tolerance
        if bad:
            nbad += 1
            if first_bad is None:
                first_bad = (name, p, d, worst)
        if bad or a.print_all:
            print(f"{p:>12.4e} {d:>12.4e}  {'!! ' if bad else '   '}{name}")
    if first_bad:
        print(
            f"\nFIRST module above {a.tolerance} in execution order: "
            f"{first_bad[0]} (prefill {first_bad[1]:.3e}, decode {first_bad[2]:.3e})"
        )
    print(f"modules above tolerance: {nbad} / {len(order)}")
    tops = sorted(
        ((n, max([x for x in (prefill.get(n, float('nan')), decode.get(n, float('nan')))
                  if x == x] or [float('nan')]))
         for n in order),
        key=lambda kv: -kv[1],
    )[:8]
    print("largest differences:")
    for name, w in tops:
        print(f"   {w:.3e}  {name}")
    texts = {}
    for r in res:
        texts[r.outputs[0].text] = texts.get(r.outputs[0].text, 0) + 1
    print(f"distinct completions across the {a.n} identical requests: {len(texts)}")
    for t, c in list(texts.items())[:4]:
        print(f"   x{c} {t[:90]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
