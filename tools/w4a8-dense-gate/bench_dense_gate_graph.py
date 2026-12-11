#!/usr/bin/env python3
"""The dense-linear gate, protocol B: CUDA-graph replay (see v1 for the map).

v1 (`bench_dense_gate.py`) timed each call between two HIP events with an L2
flush in front of the pair, and its numbers came out ~2x the serving trace for
every small shape (mlp.gate: 14.2 us against 4.0-4.2 us in the c=1 trace) while
agreeing within 3.5 % on `lm_head` (505.8 against 494-502). Two candidates, and
they are not exclusive: a per-rep event pair leaves a CPU gap inside the timed
interval when the op's host dispatch is slow, and a *write* flush leaves the L2
full of dirty lines whose write-back is charged to the op that evicts them.

So this script measures the same shapes five ways and lets the numbers decide:

  graph_hot   a captured graph of R back-to-back calls, replayed; no flush.
              GPU-only, L2 warm: the floor of the kernel itself.
  graph_cold  a captured graph of [read-flush, call] x R minus a captured graph
              of [read-flush] x R. GPU-only, weight cold, no dirty write-back,
              no CPU in the loop -- the number comparable to a trace.
  event_write v1's protocol, kept so the delta is measured and not asserted.
  wall        back-to-back loop divided by its rep count: max(CPU, GPU), i.e.
              what a dispatch costs if nothing else overlaps.
  cpu         host-side time per call with no synchronisation: the dispatch tax
              a step of 444 dispatches has to hide.

Writes /results/dense-gate-graph.csv when the results mount is present.
"""

# This harness is GPU-only by construction: it times HIP events and captures
# CUDA graphs, so the device-generic wrappers the repo prefers would only
# obscure which device is being timed.
# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import csv
import os
import statistics
import sys
import time
import traceback

import torch
import torch.nn.functional as F

RESULTS = "/results" if os.path.isdir("/results") else "."

# The 16 families of DENSE-LINEAR-PROPOSAL.md §1. M = weight rows, K = its
# reduction depth, counts are per step per rank at TP=2.
SHAPES = [
    ("hc.inject", 272, 8192, 80, "MergedColumnParallel(8192,[256,4])+12 pad"),
    ("hc.up", 8192, 256, 80, "low-rank up, K=256"),
    ("mixer.down", 256, 8192, 1, ""),
    ("mixer.up", 8192, 256, 1, ""),
    ("mlp.gate", 256, 2048, 40, "router"),
    ("mlp.shared_expert_gate", 1, 2048, 40, "hidden->1, 4 kB of weight"),
    ("mlp.shared_expert.gate_up", 512, 2048, 40, ""),
    ("mlp.shared_expert.down", 2048, 256, 40, ""),
    ("gdn.in_proj_qkvz", 6144, 2048, 30, ""),
    ("gdn.in_proj_ba", 32, 2048, 30, ""),
    ("gdn.out_proj", 2048, 2048, 30, ""),
    ("qsa.qkv_proj", 4608, 2048, 10, "packs a sigmoid output gate"),
    ("qsa.o_proj", 2048, 2048, 10, ""),
    ("qsa.indexer.index_qk_proj", 640, 2048, 10, ""),
    ("ple.kv_proj", 10240, 2048, 1, "layer 1 only, disable_tp"),
    ("lm_head", 124160, 2048, 1, "508.6 MB of weight; trips the skinny cap"),
]

DISTINCT = {}
for _n, _m, _k, _c, _note in SHAPES:
    DISTINCT.setdefault((_m, _k), []).append(_n)

NS = [1, 2, 3, 4, 5, 6, 8, 16, 32]

# a read of this costs ~40 us at 1.6 TB/s and leaves the 8 MB L2 full of CLEAN
# lines, so evicting them delays the op by no write-back at all
FLUSH_MB = 64
# above this weight size the L2 cannot hold the weight anyway, so a "hot" loop
# is already cold and the flush subtraction buys nothing
COLD_ONLY_BELOW_MB = 16.0


class Impl:
    """A candidate implementation.

    `applies(M, K, n)` mirrors the fork's own dispatcher predicates
    (vllm/model_executor/layers/utils.py:482-670 as built in the image), so the
    CSV can separate "already chosen" from "reachable" from "unreachable".
    """

    def __init__(self, name, fn, applies, note="", reach="today", n_only=None):
        self.name = name
        self.fn = fn
        self.applies = applies
        self.note = note
        self.reach = reach
        self.n_only = n_only  # LLMM1 is n==1 only; skip the capture otherwise
        self.dead = None

    def __call__(self, x, w, n, m, k):
        return self.fn(x, w, n, m, k)


def build_impls():
    import importlib

    import vllm._custom_ops as ops
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units()
    impls = [
        Impl(
            "wvSplitK",
            lambda x, w, n, m, k: ops.wvSplitK(w, x, cu, None),
            # gfx90a's deliberate n==5 exclusion is part of the shipped rule
            lambda m, k, n: 0 < n <= 5 and n != 5 and (m == 1 or m > 8),
            "csrc/rocm/skinny_gemms_wvsplitk.cu, N_in switch covers 1..5",
        ),
        Impl(
            "F.linear",
            lambda x, w, n, m, k: F.linear(x, w),
            lambda m, k, n: True,
            "hipBLASLt/Tensile (Cijk_...)",
        ),
        Impl(
            "LLMM1",
            lambda x, w, n, m, k: ops.LLMM1(w, x, 4),
            lambda m, k, n: n == 1 and m % 4 == 0 and k <= 8192,
            "the dispatcher branch the wvSplitK guard above it makes inert",
            reach="one-line",
            n_only=1,
        ),
    ]

    def unit_out(x, w, n, m, k):
        xv = x.reshape(n, k).float()
        wc = w.reshape(-1).float()
        return (xv * wc).sum(-1, keepdim=True).to(x.dtype)

    impls.append(
        Impl(
            "unitout_reduce",
            unit_out,
            lambda m, k, n: m == 1 and n <= 512,
            "the dispatcher's m==1 fp32 dot (UNIT_OUTPUT_GEMM_REDUCTION)",
            reach="flag",
        )
    )
    impls.append(
        Impl(
            "dispatcher",
            lambda x, w, n, m, k: rocm_unquantized_gemm_impl(x, w),
            lambda m, k, n: True,
            "rocm_unquantized_gemm_impl: what serving actually calls",
            reach="today",
        )
    )

    def load_tgemm():
        mod = importlib.import_module("aiter.tuned_gemm")
        mm = mod.tgemm.mm
        return lambda x, w, n, m, k: mm(x, w, None)

    def load_triton_a16w16():
        mod = importlib.import_module("aiter.ops.triton.gemm_a16w16")
        return lambda x, w, n, m, k: mod.gemm_a16w16(x, w, None)

    for label, loader in [
        ("aiter_tgemm", load_tgemm),
        ("aiter_triton_a16w16", load_triton_a16w16),
    ]:
        try:
            fn = loader()
            impls.append(
                Impl(
                    label,
                    fn,
                    lambda m, k, n: False,
                    "aiter",
                    reach="extension",
                )
            )
        except Exception as e:  # noqa: BLE001
            dead = Impl(label, None, lambda m, k, n: False, "aiter", "extension")
            dead.dead = f"unavailable: {type(e).__name__}: {e}"[:160]
            impls.append(dead)
    return impls, cu


# --- protocols ------------------------------------------------------------
def capture(inner, warmup=2):
    """Capture `inner` into a graph; `inner` must do all reps itself."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            inner()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inner()
    return g


def replay_us(g, reps, samples=3):
    ev = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(samples):
        ev.record()
        g.replay()
        ev2.record()
        torch.cuda.synchronize()
        out.append(ev.elapsed_time(ev2) * 1e3 / reps)
    return statistics.median(out)


def event_write_us(call, flush_write, reps, samples=3):
    """v1's protocol, kept as the A/B: per-rep events, dirty (write) flush."""
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
    out = []
    for _ in range(samples):
        for s, e in ev:
            flush_write()
            s.record()
            call()
            e.record()
        torch.cuda.synchronize()
        out.append(statistics.median(s.elapsed_time(e) for s, e in ev) * 1e3)
    return statistics.median(out)


def wall_us(call, reps, samples=3):
    a = torch.cuda.Event(True)
    b = torch.cuda.Event(True)
    out = []
    for _ in range(samples):
        a.record()
        for _ in range(reps):
            call()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / reps)
    return statistics.median(out)


def cpu_us(call, reps=100):
    call()  # warm
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        call()
    out = (time.perf_counter() - t0) / reps * 1e6
    torch.cuda.synchronize()
    return out


def main() -> int:
    t_start = time.time()
    p = torch.cuda.get_device_properties(0)
    print(
        f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} "
        f"({p.gcnArchName}, {p.multi_processor_count} CUs)"
    )
    import vllm

    print(f"vllm {getattr(vllm, '__version__', '?')}")

    impls, cu = build_impls()
    print("impls: " + ", ".join(f"{i.name}{'*' if i.dead else ''}" for i in impls))

    torch.manual_seed(0)
    # FLUSH_MB of bf16 = FLUSH_MB * 2**19 elements
    read_flush_buf = torch.zeros(FLUSH_MB << 19, dtype=torch.bfloat16, device="cuda")
    flush_read = lambda: read_flush_buf.sum()  # noqa: E731
    flush_write = lambda: read_flush_buf.zero_()  # noqa: E731

    print(
        f"--- protocol check: a read flush of {FLUSH_MB} MB and a write flush "
        f"of the same buffer, GPU-only ---"
    )
    for label, f in (("read", flush_read), ("write", flush_write)):
        g = capture(f)
        print(f"  {label:>5} flush: {replay_us(g, 1):.2f} us/replay")
        del g

    rows = []
    csv_path = os.path.join(RESULTS, "dense-gate-graph.csv")
    fcsv = open(csv_path, "w", newline="")
    cw = csv.writer(fcsv)
    cw.writerow(
        [
            "module",
            "M",
            "K",
            "n",
            "impl",
            "applies",
            "reach",
            "status",
            "graph_hot",
            "graph_cold",
            "event_write",
            "wall",
            "cpu",
            "weight_MB",
            "gbs_cold",
            "rel_err",
        ]
    )

    for (m, k), aliases in DISTINCT.items():
        label = "/".join(aliases)
        w = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
        for r0 in range(0, m, 8192):
            nrows = min(8192, m - r0)
            w[r0 : r0 + nrows] = torch.randn(
                nrows, k, dtype=torch.float32, device="cuda"
            ).bfloat16()
        mb = w.numel() * 2 / 1e6
        want_cold = mb <= COLD_ONLY_BELOW_MB
        print(
            f"\n=== {label}  M={m} K={k}  ({mb:.2f} MB of weight) "
            f"{'cold measured' if want_cold else 'L2-irrelevant, hot only'} ==="
        )
        for n in NS:
            x = (torch.randn(n, k, dtype=torch.float32, device="cuda") * 0.1).bfloat16()
            ref = None
            if w.numel() * 4 <= (192 << 20):
                ref = F.linear(x.float(), w.float())
            for impl in impls:
                rec = dict(
                    module=label,
                    M=m,
                    K=k,
                    n=n,
                    impl=impl.name,
                    applies=int(bool(impl.applies(m, k, n))),
                    reach=impl.reach,
                    status="",
                    graph_hot="",
                    graph_cold="",
                    event_write="",
                    wall="",
                    cpu="",
                    mb=mb,
                    rel_err="",
                )
                if impl.dead:
                    rec["status"] = impl.dead
                elif impl.n_only is not None and n != impl.n_only:
                    rec["status"] = f"n=={impl.n_only} only"
                else:
                    call = lambda a=x, b=w, c=n, d=m, e=k, f=impl: f(a, b, c, d, e)
                    try:
                        y = call()
                        torch.cuda.synchronize()
                        if y is None or y.shape != (n, m):
                            rec["status"] = (
                                f"BAD SHAPE {None if y is None else tuple(y.shape)}"
                            )
                        elif not torch.isfinite(y).all():
                            rec["status"] = "NON-FINITE OUTPUT"
                        else:
                            if ref is not None:
                                rec["rel_err"] = (
                                    f"{(y.float() - ref).abs().max().item() / ref.abs().max().item():.2e}"
                                )
                            del y
                        torch.cuda.empty_cache()
                    except Exception as e:  # noqa: BLE001
                        msg = f"{type(e).__name__}: {e}"
                        rec["status"] = msg.split("\n")[0][:170]
                        if any(
                            s in msg
                            for s in ("HIP error", "device-side", "out of memory")
                        ):
                            impl.dead = "DISABLED after device error: " + rec["status"]

                if not rec["status"]:
                    errs = []

                    def attempt(key, f):
                        try:
                            rec[key] = f()
                        except Exception as e:  # noqa: BLE001
                            errs.append(f"{key}={type(e).__name__}: {e}"[:120])
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

                    attempt("cpu", lambda: f"{cpu_us(call):.2f}")
                    # reps: fewer for a slow cell, so a capture stays cheap
                    probe = wall_us(call, 5, samples=1)
                    reps = int(4 if probe > 100 else (32 if probe > 20 else 64))

                    def hot():
                        g = capture(lambda: [call() for _ in range(reps)])
                        v = replay_us(g, reps)
                        del g
                        return f"{v:.3f}"

                    def cold():
                        def mixed():
                            for _ in range(reps):
                                flush_read()
                                call()

                        def only_flush():
                            for _ in range(reps):
                                flush_read()

                        gm = capture(mixed)
                        gf = capture(only_flush)
                        v = replay_us(gm, reps) - replay_us(gf, reps)
                        del gm, gf
                        return f"{max(v, 1e-3):.3f}"

                    attempt("graph_hot", hot)
                    if want_cold:
                        attempt("graph_cold", cold)
                    attempt(
                        "event_write",
                        lambda: f"{event_write_us(call, flush_write, reps):.3f}",
                    )
                    attempt("wall", lambda: f"{wall_us(call, reps):.3f}")
                    if errs:
                        rec["status"] = "PARTIAL: " + " | ".join(errs)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                rows.append(rec)
                cw.writerow(
                    [
                        rec[c]
                        for c in (
                            "module",
                            "M",
                            "K",
                            "n",
                            "impl",
                            "applies",
                            "reach",
                            "status",
                            "graph_hot",
                            "graph_cold",
                            "event_write",
                            "wall",
                            "cpu",
                            "mb",
                            "rel_err",
                        )
                    ]
                )
                fcsv.flush()
                if not rec["graph_hot"] and not rec["wall"]:
                    print(f"  n={n:>2}  {impl.name:<20} -- {rec['status']}")
                else:
                    print(
                        f"  n={n:>2}  {impl.name:<20}"
                        f" hot {rec['graph_hot']:>8} cold {rec['graph_cold']:>8}"
                        f" evtW {rec['event_write']:>8} wall {rec['wall']:>8}"
                        f" cpu {rec['cpu']:>6}"
                        f"{'  SHIPPED' if rec['applies'] else ''}"
                        f"{'  err=' + rec['rel_err'] if rec['rel_err'] else ''}"
                        f"{'  ' + rec['status'] if rec['status'] else ''}"
                    )
            del x, ref
            torch.cuda.empty_cache()
        del w
        torch.cuda.empty_cache()

    fcsv.close()
    print(f"\nwrote {csv_path}")
    print(f"total runtime {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
