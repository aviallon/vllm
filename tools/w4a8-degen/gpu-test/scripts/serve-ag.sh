#!/usr/bin/env bash
# The per-row TP=2 collectives of this model's own shape, model-free, two ranks.
# vocab 248320 / TP 2 = 124160 rows of fp32 per token (496640 B per row), so
# the all-gather is 1.99 MB at n=4 and 2.48 MB at n=5: the boundary crossed
# between the last clean size and the first broken one.
# 1 MiB between 4 and 5 sequences — the same place the served engine breaks and
# the same place TP=1 (no gather) does not.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
for proto in "" "LL" "Simple"; do
  echo "=== collective check, NCCL_PROTO=${proto:-default} ==="
  if [ -n "$proto" ]; then export NCCL_PROTO="$proto"; else unset NCCL_PROTO; fi
  timeout -k 30 900 python3 /work/allgather_check.py --vocab 248320 --hidden 2048 \
    --reps 20 --ns 1,2,3,4,5,6,8,16 2>&1 | tail -40
done
echo "=== SESSION END ==="
