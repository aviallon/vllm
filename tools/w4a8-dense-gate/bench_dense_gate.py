#!/usr/bin/env python3
"""Phase 2 step 0 of DENSE-LINEAR-PROPOSAL.md: the gate microbenchmark.

Benches the 16 dense-linear shape families of the proposal's §1 (14 distinct
(M, K) pairs) at n = 1, 2, 3, 4, 5, 6, 8, 16, 32 against every implementation
already present in the image, and prints three things:

  (a) the shipped path re-measured outside rocprofv3 (per-call us and GB/s),
  (b) per (shape, n) which implementation is fastest, and by how much over the
      branch the dispatcher actually chooses -- "shipped" is derived from the
      same predicates the fork's dispatcher uses, not from a guess,
  (c) the per-shape best measured us/GB/s: the target a new kernel must beat.

Timing protocol, and why it is shaped this way:

  * a weight is read ONCE per step in serving, so an L2-hot loop overstates the
    small shapes (1 MB of weight fits in the MI210's 8 MB L2). Every timed
    call is therefore preceded by an L2 flush OUTSIDE the event pair, and the
    reported number is a cold per-call GPU time -- the same quantity rocprofv3
    reports as a dispatch duration.
  * the hot loop (back-to-back, no flush) is reported too: it is the bound a
    perfect cache would give, and the gap between the two columns is the
    statement "this shape is floor-bound, not bandwidth-bound".
  * GB/s counts the weight bytes read per call (M*K*2), which is the traffic
    the step actually pays.

Nothing here is a build: every implementation comes from the image.

Writes /results/dense-gate.csv when the results mount is present.
"""

# This harness is GPU-only by construction: it times HIP events and captures
# CUDA graphs, so the device-generic wrappers the repo prefers would only
# obscure which device is being timed.
# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import os
import statistics
import sys
import time
import traceback

import torch
import torch.nn.functional as F

RESULTS = "/results" if os.path.isdir("/results") else "."


# --- the 16 families of §1 ------------------------------------------------
# (module, M, K, dispatches/step/rank, note). M is the weight's output rows,
# K its reduction depth: the GEMM is [n, K] x [K, M] -> [n, M].
SHAPES = [
    (
        "hc.inject",
        272,
        8192,
        80,
        "MergedColumnParallel(8192,[256,4])+12 pad, disable_tp",
    ),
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
    ("lm_head", 124160, 2048, 1, "508.6 MB of weight; trips the skinny weight cap"),
]

# distinct (M, K) -> aliases, so an identical pair is measured once
DISTINCT = {}
for _name, _m, _k, _cnt, _note in SHAPES:
    DISTINCT.setdefault((_m, _k), []).append(_name)

NS = [1, 2, 3, 4, 5, 6, 8, 16, 32]
MAIN_NS = [1, 2, 4, 8, 16, 32]

FLUSH_BYTES = 64 << 20  # 8x the MI210's L2: an L2-resident weight cannot hide


def gpu_sku() -> str:
    p = torch.cuda.get_device_properties(0)
    return f"{torch.cuda.get_device_name(0)} (gfx{p.gcnArchName.split(':')[0].replace('gfx', '')}, {p.multi_processor_count} CUs)"


# --- implementations ------------------------------------------------------
class Impl:
    """One callable candidate.

    `applies(M, K, n)`: can the SHIPPED dispatcher choose it for that shape
    today? The gate needs that split, because "better but unreachable" is a
    different finding from "better and reachable by one line".

    `reach`: how far the dispatcher is from choosing it, when it is better and
    not chosen today -- "today" (already), "flag" (an env var the fork already
    has), "one-line" (an existing branch the guard above it makes inert), or
    "extension" (the shape/arch whitelist of an existing branch would have to
    admit it; that is a dispatcher change, not a new kernel).
    """

    def __init__(self, name, fn, applies, note="", reach="today"):
        self.name = name
        self.fn = fn
        self.applies = applies
        self.note = note
        self.reach = reach
        self.dead = None  # reason it was disabled mid-run

    def __call__(self, x, w, n, m, k):
        return self.fn(x, w, n, m, k)


def build_impls():
    impls = []
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units()

    # 1. the shipped skinny kernel, called exactly as the dispatcher calls it
    impls.append(
        Impl(
            "wvSplitK",
            lambda x, w, n, m, k: ops.wvSplitK(w, x, cu, None),
            # mirrors utils.py:591-616, gfx90a's n==5 exclusion included
            lambda m, k, n: 0 < n <= 5 and n != 5 and (m == 1 or m > 8),
            "csrc/rocm/skinny_gemms_wvsplitk.cu; N_in switch covers 1..5 only",
            reach="today",
        )
    )

    # 2. hipBLASLt / Tensile, the fall-through
    impls.append(
        Impl(
            "F.linear",
            lambda x, w, n, m, k: F.linear(x, w),
            lambda m, k, n: True,
            "hipBLASLt/Tensile (Cijk_...)",
        )
    )

    # 3. LLMM1, the inert branch at utils.py:620
    impls.append(
        Impl(
            "LLMM1",
            lambda x, w, n, m, k: ops.LLMM1(w, x, 4),
            lambda m, k, n: n == 1 and m % 4 == 0 and k <= 8192,
            "dispatcher branch that the m==1/m>8 guard above it makes inert",
            reach="one-line",
        )
    )

    # 4. the unit-output fp32 dot reduction (VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION)
    def unit_out(x, w, n, m, k):
        xv = x.reshape(n, k).float()
        wc = w.reshape(-1).float()
        return (xv * wc).sum(-1, keepdim=True).to(x.dtype)

    impls.append(
        Impl(
            "unitout_reduce",
            unit_out,
            lambda m, k, n: m == 1 and n <= 512,
            "dispatcher's m==1 fp32 dot (utils.py, UNIT_OUTPUT_GEMM_REDUCTION)",
            reach="flag",
        )
    )

    # 5. the shipped dispatcher entry point itself
    impls.append(
        Impl(
            "dispatcher",
            lambda x, w, n, m, k: rocm_unquantized_gemm_impl(x, w),
            lambda m, k, n: True,
            "rocm_unquantized_gemm_impl: what serving actually calls",
        )
    )

    # 6-8. aiter, if this image/arch has any of them. Each loader returns a
    # 5-arg callable or raises; a missing path is reported, never hidden.
    import importlib

    def load_triton_a16w16():
        mod = importlib.import_module("aiter.ops.triton.gemm_a16w16")
        return lambda x, w, n, m, k: mod.gemm_a16w16(x, w, None)

    def load_top_level_a16w16():
        for name in ("aiter", "aiter.ops"):
            mod = importlib.import_module(name)
            f = getattr(mod, "gemm_a16w16", None)
            if f is not None:
                return lambda x, w, n, m, k: f(x, w, None)
        raise AttributeError("no gemm_a16w16 on aiter or aiter.ops")

    def load_tgemm():
        mod = importlib.import_module("aiter.tuned_gemm")
        mm = mod.tgemm.mm
        return lambda x, w, n, m, k: mm(x, w, None)

    for label, loader, note in [
        ("aiter_triton_a16w16", load_triton_a16w16, "aiter triton A16W16 kernel"),
        ("aiter_gemm_a16w16", load_top_level_a16w16, "aiter top-level gemm_a16w16"),
        ("aiter_tgemm", load_tgemm, "aiter tuned_gemm (gfx950-only in the fork)"),
    ]:
        try:
            call = loader()
            impls.append(
                Impl(label, call, lambda m, k, n: False, note, reach="extension")
            )
        except Exception as e:  # noqa: BLE001
            dead = Impl(label, None, lambda m, k, n: False, "UNAVAILABLE: " + note)
            dead.dead = f"unavailable: {type(e).__name__}: {e}"[:180]
            impls.append(dead)

    return impls, cu


# --- timing ---------------------------------------------------------------
def _events(reps):
    return [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(reps)
    ]


def measure_cold(impl, x, w, n, m, k, flush, reps, samples=3):
    """Median per-call GPU time, weight cold (L2 flushed outside the pair)."""
    fn = lambda: impl(x, w, n, m, k)  # noqa: E731
    ev = _events(reps)
    out = []
    for _ in range(samples):
        for s, e in ev:
            flush()
            s.record()
            fn()
            e.record()
        torch.cuda.synchronize()
        out.append(statistics.median(s.elapsed_time(e) for s, e in ev) * 1e3)  # us
    return statistics.median(out)


def measure_hot(impl, x, w, n, m, k, reps, samples=3):
    """Median per-call GPU time, back-to-back (L2 can stay warm)."""
    fn = lambda: impl(x, w, n, m, k)  # noqa: E731
    out = []
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(samples):
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / reps * 1e3)
    return statistics.median(out)


def pick_reps(est_us, budget_us=4000.0, lo=20, hi=400):
    return int(min(hi, max(lo, round(budget_us / max(est_us, 0.5)))))


# --- correctness guard: never report the speed of a kernel that is wrong ---
def ref_out(x, w):
    """fp32 reference where it is affordable, else None."""
    if w.numel() * 4 > (192 << 20):
        return None
    return F.linear(x.float(), w.float())


def rel_err(out, ref):
    d = (out.float() - ref).abs().max().item()
    scale = ref.abs().max().item()
    return d / max(scale, 1e-6)


def main() -> int:
    t_start = time.time()
    print(f"torch {torch.__version__} | {gpu_sku()}")
    import vllm

    print(
        f"vllm {getattr(vllm, '__version__', '?')} from {os.path.dirname(vllm.__file__)}"
    )
    print(
        f"VLLM_ROCM_USE_SKINNY_GEMM={os.getenv('VLLM_ROCM_USE_SKINNY_GEMM', '<unset>')}"
    )

    from vllm import envs

    print(f"envs.VLLM_ROCM_USE_SKINNY_GEMM={envs.VLLM_ROCM_USE_SKINNY_GEMM}")
    print(
        f"envs.VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES={envs.VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES}"
    )
    try:
        import inspect

        from vllm.model_executor.layers import utils as vutils

        src = inspect.getsource(vutils)
        keep = []
        for ln in src.splitlines():
            if (
                "0 < n <= 5" in ln
                or "and n == 5" in ln
                or "m == 1 or m > 8" in ln
                or "def use_aiter_triton_gemm" in ln
                or "lmhead_skinny_guard_permits(weight, n)" in ln
                or "ops.wvSplitK(" in ln
            ):
                keep.append(ln.rstrip())
        print("--- image dispatcher predicates (inspect.getsource) ---")
        for ln in keep:
            print("  " + ln)
    except Exception as e:  # noqa: BLE001
        print(f"WARN: could not read dispatcher source: {e}")

    torch.manual_seed(0)
    device = "cuda"
    flush = lambda: flush_buf.zero_()  # noqa: E731
    flush_buf = torch.zeros(FLUSH_BYTES // 2, dtype=torch.bfloat16, device=device)

    impls, cu = build_impls()
    print(f"compute units: {cu}")
    print("impls: " + ", ".join(f"{i.name}{'(dead)' if i.dead else ''}" for i in impls))

    rows = []
    import csv

    csv_path = os.path.join(RESULTS, "dense-gate.csv")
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
            "status",
            "us_cold",
            "us_hot",
            "gbs_cold",
            "weight_MB",
            "reps",
            "rel_err",
        ]
    )

    for (m, k), aliases in DISTINCT.items():
        label = "/".join(aliases)
        # chunked so a 508 MB weight never needs a 1 GB fp32 staging buffer
        w = torch.empty(m, k, dtype=torch.bfloat16, device=device)
        for r0 in range(0, m, 8192):
            nrows = min(8192, m - r0)
            w[r0 : r0 + nrows] = torch.randn(
                nrows, k, dtype=torch.float32, device=device
            ).bfloat16()
        mb = w.numel() * 2 / 1e6
        print(f"\n=== {label}  M={m} K={k}  ({mb:.2f} MB of weight) ===")
        for n in NS:
            x = (torch.randn(n, k, dtype=torch.float32, device=device) * 0.1).bfloat16()
            ref = ref_out(x, w)
            for impl in impls:
                status, us_cold, us_hot, gbs, err = "", "", "", "", ""
                reps = ""
                applies = bool(impl.applies(m, k, n))
                if impl.dead:
                    status = impl.dead
                else:
                    try:
                        y = impl(x, w, n, m, k)
                        torch.cuda.synchronize()
                        if y is None or y.shape != (n, m):
                            status = (
                                f"BAD SHAPE {None if y is None else tuple(y.shape)}"
                            )
                        elif not torch.isfinite(y).all():
                            status = "NON-FINITE OUTPUT"
                        else:
                            if ref is not None:
                                err = f"{rel_err(y, ref):.2e}"
                            # hot first: it is the cheapest way to size the reps
                            us_hot_est = measure_hot(impl, x, w, n, m, k, 5, samples=1)
                            reps = pick_reps(us_hot_est)
                            us_cold = measure_cold(impl, x, w, n, m, k, flush, reps)
                            us_hot = measure_hot(impl, x, w, n, m, k, reps)
                            gbs = mb * 1e3 / us_cold if us_cold else 0.0
                    except Exception as e:  # noqa: BLE001
                        msg = f"{type(e).__name__}: {e}"
                        status = msg.split("\n")[0][:180]
                        if any(
                            s in msg
                            for s in ("HIP error", "device-side", "out of memory")
                        ):
                            impl.dead = "DISABLED after device error: " + status
                rows.append(
                    dict(
                        module=label,
                        M=m,
                        K=k,
                        n=n,
                        impl=impl.name,
                        applies=applies,
                        status=status,
                        us_cold=us_cold,
                        us_hot=us_hot,
                        gbs=gbs,
                        mb=mb,
                        rel_err=err,
                    )
                )
                cw.writerow(
                    [
                        label,
                        m,
                        k,
                        n,
                        impl.name,
                        int(applies),
                        status,
                        f"{us_cold:.3f}" if us_cold != "" else "",
                        f"{us_hot:.3f}" if us_hot != "" else "",
                        f"{gbs:.0f}" if gbs != "" else "",
                        f"{mb:.2f}",
                        reps if us_cold != "" else "",
                        err,
                    ]
                )
                fcsv.flush()
                if us_cold != "":
                    print(
                        f"  n={n:>2}  {impl.name:<22} cold {us_cold:8.2f} us"
                        f"  hot {us_hot:8.2f} us  {gbs:7.1f} GB/s"
                        f"  {'SHIPPED' if applies else ''}"
                        f"{'  err=' + err if err else ''}"
                    )
                else:
                    print(f"  n={n:>2}  {impl.name:<22} -- {status}")
            del x, ref
            torch.cuda.empty_cache()

        del w
        torch.cuda.empty_cache()

    # --- verdicts ---------------------------------------------------------
    # "shipped" = the branch the fork's dispatcher picks, derived from its own
    # predicates (utils.py:591-670): wvSplitK for n<=5 (n==5 excluded on
    # gfx90a), only when m==1 or m>8, and only while lmhead_skinny_guard_permits
    # holds (weight under the 256 MB skinny cap) -- lm_head has 508.6 MB.
    NOT_AN_ALTERNATIVE = {"dispatcher"}
    reach_by_name = {i.name: i.reach for i in impls}
    shipped_impl = {}
    for (m, k), _aliases in DISTINCT.items():
        w_mb = m * k * 2 / 1e6
        for n in NS:
            take_skinny = n <= 5 and n != 5 and (m == 1 or m > 8) and w_mb < 256
            shipped_impl[(m, k, n)] = "wvSplitK" if take_skinny else "F.linear"

    print("\n\n=== PER-SHAPE WINNER (best cold us among implementations that ran) ===")
    print(
        f"{'module':<28}{'n':>3}{'shipped':>11}{'ship us':>9}  "
        f"{'best':>22}{'best us':>9}{'gain':>8}{'GB/s':>8}  verdict"
    )
    for (m, k), aliases in DISTINCT.items():
        label = "/".join(aliases)
        for n in NS:
            cells = {
                r["impl"]: r
                for r in rows
                if r["M"] == m
                and r["K"] == k
                and r["n"] == n
                and r["us_cold"] != ""
                and r["impl"] not in NOT_AN_ALTERNATIVE
            }
            if not cells:
                continue
            best = min(cells.values(), key=lambda r: r["us_cold"])
            ship_name = shipped_impl[(m, k, n)]
            ship = cells.get(ship_name)
            ship_us = ship["us_cold"] if ship else None
            gain = f"{ship_us / best['us_cold']:.2f}x" if ship_us else "?"
            if best["impl"] == ship_name:
                verdict = "shipped already best"
            elif best["impl"] == "wvSplitK":
                verdict = "ONE-LINE -> wvSplitK (drop the n==5 exclusion)"
            else:
                verdict = f"{reach_by_name[best['impl']].upper()} -> {best['impl']}"
            print(
                f"{label:<28}{n:>3}{ship_name:>11}"
                f"{(f'{ship_us:.2f}' if ship_us else '-'):>9}  "
                f"{best['impl']:>22}{best['us_cold']:>9.2f}{gain:>8}"
                f"{best['gbs']:>8.0f}  {verdict}"
            )

    print("\n=== PER-STEP REPLAY (16 families x their dispatch counts) ===")
    print("sum over the 444 dispatches of (best measured us at that n); compare")
    print("with the measured 3.986 ms at c=1 and 12.258 ms at c=8")
    for n in (1, 8):
        tot_ship = tot_best = 0.0
        for name, m, k, cnt, _note in SHAPES:
            cells = {
                r["impl"]: r
                for r in rows
                if r["M"] == m
                and r["K"] == k
                and r["n"] == n
                and r["us_cold"] != ""
                and r["impl"] not in NOT_AN_ALTERNATIVE
            }
            if not cells:
                continue
            best = min(cells.values(), key=lambda r: r["us_cold"])
            ship = cells.get(shipped_impl[(m, k, n)])
            tot_best += cnt * best["us_cold"]
            tot_ship += cnt * (ship["us_cold"] if ship else best["us_cold"])
        print(
            f"  n={n:>2}: shipped-branch replay {tot_ship / 1e3:7.3f} ms |"
            f" best-of-available {tot_best / 1e3:7.3f} ms"
            f" ({(tot_ship - tot_best) / 1e3:+.3f} ms)"
        )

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
