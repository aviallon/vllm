# SPDX-License-Identifier: Apache-2.0
"""QuickReduce vs CUSTOM all-reduce, at the payload sizes Qwen4-35B-A3B emits.

Both communicators are the engine's own classes
(`vllm.distributed.device_communicators.{custom_all_reduce,quick_all_reduce}`)
constructed on a gloo group exactly as `CudaCommunicator` does, and timed
through the entry points the engine calls (`custom_all_reduce` under
`CustomAllreduce.capture()` for graphs, `quick_all_reduce` after its own
predicate) -- not through the kernels' lower-level `all_reduce`.

Arms differ only by environment (vLLM reads these at import):
  A  unset                     -> VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE, the
                                  engine default, i.e. what the serve ran
  D  INT8                        the flag alone
  B  INT8 + MIN_SIZE_BYTES_MB=0  the flag made reachable
  C  FP   + MIN_SIZE_BYTES_MB=0  same, lossless codec

Payloads are the model's real RowParallel all-reduce sizes (hidden_size 2048,
bf16, from /srv/models/Qwen4-35B-A3B-W4A8/config.json): c1 = 1x2048x2 = 4096 B,
c8 = 8x2048x2 = 32768 B. 81920 B is the DeepSeek-V4.1 c8 reference point
(8x5120x2), so the two models' numbers compare without a unit change.

Every measurement is STREAMED (stdout + /results/qr-<arm>-rank<r>.jsonl) as
soon as it is taken: a GPU fault kills the process, and a run whose numbers
only exist in a final summary loses all of them (measured, first attempt).
"""

import contextlib
import json
import os
import time
import traceback

import torch
import torch.distributed as dist

ARM = os.environ.get("QR_ARM", "A")
SIZES = (4096, 32768, 81920)
CALLS_PER_STEP = 82  # 2 per layer x 40 layers + tail (trace: 81.8 / 82.4)


def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def bench_graph(g, replay_iters=CALLS_PER_STEP, rounds=20, warmup=5):
    """Replay an 82-call CUDA graph -- the regime the server actually runs."""
    for _ in range(warmup):
        g.replay()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(rounds):
        g.replay()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) / rounds / replay_iters * 1e6


def capture(n_calls, fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n_calls):
            fn()
    return g


def child(rank, world, outq):
    rec = {"rank": rank}
    path = f"/results/qr-{ARM}-rank{rank}.jsonl"

    def emit(kind, **fields):
        line = json.dumps({"arm": ARM, "rank": rank, "kind": kind, **fields})
        with open(path, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    try:
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.accelerator.set_device_index(rank)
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
        rec["vllm_version"] = vllm.__version__
        rec["torch_version"] = torch.__version__
        rec["ipc_legacy"] = os.environ.get("HSA_ENABLE_IPC_MODE_LEGACY")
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
        rec["custom_fully_connected"] = bool(getattr(ca, "fully_connected", None))
        rec["qr_disabled"] = bool(qr.disabled)
        if not qr.disabled:
            rec["qr_min_size_bytes"] = int(qr.qr_min_size) if qr.qr_min_size else None
            rec["qr_quant_level"] = qr.qr_quant_level.name
            rec["qr_use_fp16_kernels"] = bool(qr.use_fp16_kernels)
            rec["qr_table_min_size_bytes"] = int(
                qr._QR_MIN_SIZE[(torch.float16, qr.world_size)][qr.qr_quant_level.value]
            )
        if rank == 0:
            emit("init", **{k: v for k, v in rec.items() if k != "rank"})

        torch.manual_seed(1234 + rank)
        for size_bytes in SIZES:
            numel = size_bytes // 2  # bf16
            inp = torch.randn(numel, dtype=torch.bfloat16, device=dev)
            row = {"size_bytes": size_bytes, "numel": numel}
            row["custom_should"] = bool(ca.should_custom_ar(inp))
            row["qr_should"] = (
                bool(qr.should_quick_allreduce(inp)) if not qr.disabled else None
            )
            if not qr.disabled:
                row["qr_quant_level_for_size"] = qr._get_qr_quant_level(inp)

            # reference: the CUSTOM one-shot kernel, through the engine's entry
            ref = ca.custom_all_reduce(inp)
            torch.accelerator.synchronize()
            row["custom_us_eager"] = bench(lambda t=inp: ca.custom_all_reduce(t))
            emit("row", **row)

            if not qr.disabled:
                got = qr.quick_all_reduce(inp)
                torch.accelerator.synchronize()
                diff = (got.float() - ref.float()).abs()
                qrow = {
                    "size_bytes": size_bytes,
                    "diff_max_abs": float(diff.max()),
                    "diff_max_rel": float(
                        (diff / ref.float().abs().clamp_min(1e-6)).max()
                    ),
                    "identical": bool(torch.equal(got, ref)),
                    "qr_us_eager": bench(lambda t=inp: qr.quick_all_reduce(t)),
                }
                emit("qrrow", **qrow)

            try:
                with ca.capture():
                    g = capture(CALLS_PER_STEP, lambda t=inp: ca.custom_all_reduce(t))
                emit("custom_graph", size_bytes=size_bytes, us=bench_graph(g))
            except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                emit(
                    "custom_graph_error",
                    size_bytes=size_bytes,
                    error=f"{type(exc).__name__}: {exc}",
                )
            if not qr.disabled:
                try:
                    g = capture(CALLS_PER_STEP, lambda t=inp: qr.quick_all_reduce(t))
                    emit("qr_graph", size_bytes=size_bytes, us=bench_graph(g))
                except Exception as exc:  # noqa: BLE001
                    emit(
                        "qr_graph_error",
                        size_bytes=size_bytes,
                        error=f"{type(exc).__name__}: {exc}",
                    )

        ca.close()
        qr.close()
        dist.destroy_process_group()
        rec["done"] = True
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        print(rec["traceback"], flush=True)
        with contextlib.suppress(Exception):
            emit("error", error=rec["error"])
    finally:
        outq.put(rec)


def main():
    import socket

    import torch.multiprocessing as mp

    os.makedirs("/results", exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    procs = [ctx.Process(target=child, args=(r, 2, outq)) for r in (0, 1)]
    for p in procs:
        p.start()

    recs = []
    deadline = time.time() + 240
    while len(recs) < 2 and time.time() < deadline:
        with contextlib.suppress(Exception):  # empty queue: keep waiting
            recs.append(outq.get(timeout=5))
    for p in procs:
        p.join(timeout=30)

    print(f"===== ARM {ARM} summary =====", flush=True)
    for r in sorted(recs, key=lambda r: r["rank"]):
        status = "done" if r.get("done") else r.get("error", "no record")
        print(f"  rank {r['rank']}: {status}", flush=True)
    if len(recs) < 2:
        print(f"  MISSING records: got {len(recs)}/2 (see the jsonl above)", flush=True)


if __name__ == "__main__":
    main()
