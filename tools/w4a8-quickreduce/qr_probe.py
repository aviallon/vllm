# SPDX-License-Identifier: Apache-2.0
"""QuickReduce vs CUSTOM all-reduce, at the payload sizes Qwen4-35B-A3B emits.

Both communicators are the engine's own classes
(`vllm.distributed.device_communicators.{custom_all_reduce,quick_all_reduce}`),
constructed on a gloo group exactly as `CudaCommunicator` does, so what is
timed is the code the server runs -- not a re-implementation.

Arms differ only by environment (vLLM reads these at import):
  A  unset                     -> VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE (the
                                  engine default, i.e. what the serve ran)
  B  INT8 + MIN_SIZE_BYTES_MB=0
  C  FP   + MIN_SIZE_BYTES_MB=0

Payloads are the model's real RowParallel all-reduce sizes (hidden_size 2048,
bf16): c1 = 1x2048x2 = 4096 B, c8 = 8x2048x2 = 32768 B. 81920 B is added as the
DeepSeek-V4.1 c8 reference point (8x5120x2) so the two models' numbers can be
compared without a unit change.

Writes /results/qr-probe-<arm>.json and prints a table. Any measurement that
cannot run is recorded as an error string, never silently skipped.
"""

import json
import os
import time
import traceback

import torch
import torch.distributed as dist

ARM = os.environ.get("QR_ARM", "A")
SIZES = (4096, 32768, 81920)
CALLS_PER_STEP = 82  # 2 per layer x 40 layers + tail (trace: 81.8 / 82.4)


def bench(fn, iters=300, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def bench_graph(make_graph, replay_iters=80, rounds=20, warmup=5):
    """Replay an 80-call CUDA graph -- the regime the server actually runs."""
    g = make_graph()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rounds):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / rounds / replay_iters * 1e6


def capture(n_calls, fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n_calls):
            fn()
    return g


def child(rank, world, outq):
    rec = {"rank": rank}
    try:
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")

        import vllm
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.quick_all_reduce import (
            QuickAllReduce,
        )

        props = torch.cuda.get_device_properties(rank)
        rec["arch"] = getattr(props, "gcnArchName", "?")
        rec["device"] = props.name
        if rank == 0:
            rec["vllm_version"] = vllm.__version__
            rec["torch_version"] = torch.__version__
            rec["env"] = {
                k: os.environ.get(k)
                for k in (
                    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION",
                    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB",
                    "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB",
                    "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16",
                    "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB",
                    "VLLM_BATCH_INVARIANT",
                )
            }
            rec["qr_max_size_bytes"] = int(vllm._custom_ops.qr_max_size())

        ca = CustomAllreduce(group=dist.group.WORLD, device=dev)
        qr = QuickAllReduce(group=dist.group.WORLD, device=dev)
        rec["custom_ar_disabled"] = bool(ca.disabled)
        rec["qr_disabled"] = bool(qr.disabled)
        rec["custom_fully_connected"] = bool(getattr(ca, "fully_connected", None))
        if not qr.disabled:
            rec["qr_min_size_bytes"] = int(qr.qr_min_size) if qr.qr_min_size else None
            rec["qr_quant_level"] = qr.qr_quant_level.name
            rec["qr_use_fp16_kernels"] = bool(qr.use_fp16_kernels)
            rec["qr_table_min_size_bytes"] = int(
                qr._QR_MIN_SIZE[(torch.float16, qr.world_size)][qr.qr_quant_level.value]
            )

        torch.manual_seed(1234 + rank)
        rows = {}
        for size_bytes in SIZES:
            numel = size_bytes // 2  # bf16
            inp = torch.randn(numel, dtype=torch.bfloat16, device=dev)
            out_ca = torch.empty_like(inp)
            row = {"size_bytes": size_bytes, "numel": numel}

            # ---- eligibility, as the dispatch chain asks it
            row["custom_should"] = bool(ca.should_custom_ar(inp))
            row["qr_should"] = bool(qr.should_quick_allreduce(inp)) if not qr.disabled else None
            row["qr_quant_level_for_size"] = (
                None if qr.disabled else qr._get_qr_quant_level(inp)
            )

            # ---- reference: the CUSTOM one-shot kernel (what runs today)
            ca.all_reduce(inp, out=out_ca)
            torch.cuda.synchronize()
            ref = out_ca.clone()

            row["custom_us_eager"] = bench(lambda: ca.all_reduce(inp, out=out_ca))
            try:
                g = capture(
                    CALLS_PER_STEP, lambda: ca.all_reduce(inp, out=out_ca)
                )
                row["custom_us_graph"] = bench_graph(lambda: g)
            except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                row["custom_us_graph"] = None
                row["custom_graph_error"] = f"{type(exc).__name__}: {exc}"

            if not qr.disabled:
                out_qr = torch.empty_like(inp)
                qr.quick_all_reduce(inp, out=out_qr)
                torch.cuda.synchronize()
                got = out_qr.clone()
                diff = (got.float() - ref.float()).abs()
                row["diff_max_abs"] = float(diff.max())
                row["diff_max_rel"] = float(
                    (diff / ref.float().abs().clamp_min(1e-6)).max()
                )
                row["identical"] = bool(torch.equal(got, ref))
                row["qr_us_eager"] = bench(
                    lambda: qr.quick_all_reduce(inp, out=out_qr)
                )
                try:
                    gq = capture(
                        CALLS_PER_STEP, lambda: qr.quick_all_reduce(inp, out=out_qr)
                    )
                    row["qr_us_graph"] = bench_graph(lambda: gq)
                except Exception as exc:  # noqa: BLE001
                    row["qr_us_graph"] = None
                    row["qr_graph_error"] = f"{type(exc).__name__}: {exc}"
            rows[size_bytes] = row

        rec["rows"] = rows
        ca.close()
        qr.close()
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
    outq.put(rec)


def main():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    procs = [ctx.Process(target=child, args=(r, 2, outq)) for r in (0, 1)]
    for p in procs:
        p.start()
    recs = []
    for _ in range(2):
        recs.append(outq.get(timeout=900))
    for p in procs:
        p.join(timeout=120)
    alive = [p.is_alive() for p in procs]

    recs.sort(key=lambda r: r["rank"])
    payload = {"arm": ARM, "records": recs, "procs_alive": alive}

    def first(key, default=None):
        for r in recs:
            if key in r:
                return r[key]
        return default

    print(f"===== ARM {ARM} =====")
    print(f"arch              : {first('arch')}")
    print(f"device            : {first('device')}")
    print(f"vllm / torch      : {first('vllm_version')} / {first('torch_version')}")
    print(f"env               : {json.dumps(first('env'))}")
    print(f"qr_max_size       : {first('qr_max_size_bytes')}")
    print(f"custom disabled   : {first('custom_ar_disabled')}")
    print(f"fully_connected   : {first('custom_fully_connected')}")
    print(f"qr disabled       : {first('qr_disabled')}")
    print(f"qr min/table/level: {first('qr_min_size_bytes')} / "
          f"{first('qr_table_min_size_bytes')} / {first('qr_quant_level')}")
    for r in recs:
        if "error" in r:
            print(f"!! rank {r['rank']} error: {r['error']}")
            print(r["traceback"])
    rows = first("rows", {}) or {}
    print(f"{'bytes':>7} {'ca_should':>9} {'qr_should':>9} "
          f"{'CA us(eag)':>10} {'QR us(eag)':>10} {'CA us(gr)':>9} {'QR us(gr)':>9} "
          f"{'QR/CA':>6} {'max|d|':>9} {'ident':>6}")
    for size in SIZES:
        row = rows.get(str(size)) or rows.get(size)
        if not row:
            continue
        ca_g = row.get("custom_us_graph")
        qr_g = row.get("qr_us_graph")
        ratio = (qr_g / ca_g) if (ca_g and qr_g) else None
        print(
            f"{size:>7} {str(row.get('custom_should')):>9} "
            f"{str(row.get('qr_should')):>9} "
            f"{row.get('custom_us_eager', float('nan')):>10.2f} "
            f"{row.get('qr_us_eager') if row.get('qr_us_eager') is None else format(row['qr_us_eager'], '.2f'):>10} "
            f"{'-' if ca_g is None else format(ca_g, '.2f'):>9} "
            f"{'-' if qr_g is None else format(qr_g, '.2f'):>9} "
            f"{'-' if ratio is None else format(ratio, '.2f'):>6} "
            f"{'-' if row.get('diff_max_abs') is None else format(row['diff_max_abs'], '.5f'):>9} "
            f"{str(row.get('identical')):>6}"
        )
        for k in ("custom_graph_error", "qr_graph_error"):
            if row.get(k):
                print(f"        {k}: {row[k]}")

    os.makedirs("/results", exist_ok=True)
    path = f"/results/qr-probe-{ARM}.json"
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
