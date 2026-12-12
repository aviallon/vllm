#!/usr/bin/env python3
"""Does a TP=2 collective of this model's shape return the right bytes at n >= 5?

Why this shape: with TP=2 the engine's per-decode-step messages are the only
things whose SIZE depends on the number of sequences, and only one of them grows
the way the observed threshold does. The vocab-parallel logits gather moves
num_tokens x (vocab/tp) x 4 bytes; with vocab 124160 and TP 2 that is 248320 B
per row, so:

    n = 4 ->   993 280 B   (just UNDER 1 MiB)
    n = 5 -> 1 241 600 B   (just OVER  1 MiB)

and n = 5 is exactly where the served TP=2 engine stops answering, while TP=1
(same model, no gather at all) stays on the model's floor. A collective whose
protocol or algorithm changes at 1 MiB is the natural suspect, and this measures
it directly: no model, no engine, two ranks, the exact shape, every n.

What is checked, per n:
  gather   all_gather of [n, vocab/2] fp32 along the last dim, reassembled, must
           equal the concatenation of the two ranks' own inputs BITWISE
  reduce   all_reduce of [n, hidden] bf16 (the row-parallel residual), bitwise
           against the exact sum of the two ranks' inputs
Each is repeated, and the number of WRONG ROWS is reported, because a partial
corruption is what the served engine shows.

  allgather_check.py --vocab 124160 --hidden 2048 --reps 20
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist


def worker(rank: int, world: int, a) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(a.port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    half = a.vocab // world
    if rank == 0:
        print(f"device={torch.cuda.get_device_name(0)} world={world} "
              f"vocab={a.vocab} half={half} per_row_bytes={half * 4}", flush=True)
        for n in range(1, 9):
            print(f"   n={n} logits-gather bytes={n * half * 4}"
                  f"{'  <-- just over 1 MiB' if n * half * 4 > 1 << 20 and (n - 1) * half * 4 <= 1 << 20 else ''}",
                  flush=True)
    for n in a.ns:
        bad_rows = 0
        bad_runs = 0
        worst = 0.0
        rows_total = 0
        for _ in range(a.reps):
            # ---- the logits gather, fp32, [n, vocab/world] along -1 ----------
            x = torch.randn(n, half, dtype=torch.float32, device=dev)
            out = torch.empty(n, half * world, dtype=torch.float32, device=dev)
            dist.all_gather_into_tensor(out, x.contiguous())
            mine = out[:, rank * half : (rank + 1) * half]
            if not torch.equal(mine, x):
                bad_runs += 1
            rows_total += n
            rows_bad = (~torch.isclose(
                mine, x, rtol=0, atol=0, equal_nan=True
            ).all(dim=1)).sum().item()
            bad_rows += int(rows_bad)
            worst = max(worst, (mine - x).abs().max().item())
            dist.barrier()

            # ---- the row-parallel all_reduce, bf16, [n, hidden] --------------
            y = torch.randn(n, a.hidden, dtype=torch.bfloat16, device=dev)
            yref = y.clone().float()
            yr = y.clone()
            dist.all_reduce(yr)
            dist.barrier()
            expect = yref.clone()
            dist.all_reduce(expect)
            if not torch.equal(yr.float(), expect):
                bad_runs += 1
                rows_bad = (~torch.isclose(
                    yr.float(), expect, rtol=0, atol=0
                ).all(dim=1)).sum().item()
                bad_rows += int(rows_bad)
                worst = max(worst, (yr.float() - expect).abs().max().item())
        if rank == 0:
            print(f"n={n} reps={a.reps} bad_runs={bad_runs} bad_rows={bad_rows}"
                  f"/{rows_total} worst_abs={worst:.3e}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=124160)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--ns", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--port", type=int, default=29511)
    a = ap.parse_args()
    a.ns = [int(v) for v in a.ns.split(",")]
    print(f"torch={torch.__version__} nccl={torch.cuda.nccl.version()}", flush=True)
    torch.multiprocessing.spawn(
        worker, args=(a.world, a), nprocs=a.world, join=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
