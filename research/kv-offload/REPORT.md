# KV offload to host DRAM, capped at 8 GiB — the mechanism is stock, one flag

Worktree `vllm-c8-harvest.worktrees/kv-offload`, branch `gfx90a-kv-offload`, on
`origin/gfx90a` = `9599f5612c`. Image **unchanged**: `justai149`
(`v0.31.1rc0-75ab820b7c`), because the mechanism is already in it (§2). TP=2 on
2×MI210 `gfx90a`, clocks locked, Kueue session pinned `numaNode == 1` (the
production arm holds numa0), pod `gpu-test-kvoff-*`.

## 0. Verdict, first

| what | result |
|---|---|
| mechanism in-tree | **`--kv-offloading-size <GiB>` → `OffloadingConnector` + `CPUOffloadingSpec`** (`vllm/config/cache.py:407`, resolved at `vllm/config/vllm.py:1302-1336`) |
| `--swap-space` | **gone**, not deprecated: no code anywhere in the tree, removed with V1 (`docs/design/metrics.md:529`) |
| in the prod image | **yes, byte for byte**: `git diff 75ab820b7c 9599f5612c -- vllm/v1/kv_offload vllm/distributed/kv_transfer vllm/config/cache.py vllm/config/vllm.py` is **empty**. No new image is needed for this item |
| ROCm | supported: `vllm/v1/kv_offload/cpu/platforms/rocm.py:18` (`cpu_offload=True`), copies via the HIP-built `swap_blocks_batch` (`csrc/cache_kernels.cu:110`); it opts out of the shared mmap region and of deferred setup, both are CUDA-only capabilities |
| with `FULL_DECODE_ONLY` | **compatible, and the mode is not overridden**: `OffloadingConnector` does not override `requires_piecewise_for_cudagraph`, so `vllm/config/vllm.py:2193-2217` leaves the mode alone. Measured: `cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)` and no `Overriding cudagraph_mode` line (a `HiSparseConnector` *would* print one) |
| with prefix caching | **required by design**: the tier is an extension of the prefix cache; `prefix_cacheable_group_ids` is what it offloads (`offloading/config.py:40`) |
| with `--async-scheduling` | works, `async_scheduling': True` in the same startup dump |
| the 8 GiB cap | **`--kv-offloading-size 8`**; engine reports `cpu_kv_cache_size_bytes=8570306560` (7.982 GiB), 362 chunks, `cpu_blocks_per_chunk=1`, identical in 10/10 scrapes. Measured host-RSS delta **8.09-8.14 GiB**, and it does not grow under load (§2) |
| cost / gain | **cost, no gain.** Neutral (≤0.2 %) where it does nothing, **−2.0 to −2.3 %** of throughput and **+12 to +17.5 %** of TTFT (p50) where it stores, and **0 bytes ever read back** in every measured cell (§6) |
| the load half | **never executed** here (`CPU_to_GPU = 0.0`, all evictions `ever_used=false`); the session that would have forced it was written and withdrawn for queue reasons. Untested, not working (§6.2) |
| prod flags | prepared and **parked off**; the measurement argues **against** deploying them (§7) |

## 1. What exists in this tree, and what does not

Three mechanisms touch "KV that does not fit in VRAM" in this tree. Only one is
idiomatic for this service.

* **`--swap-space` / CPU swapping** — the *preemption* spill of V1's predecessor.
  **Removed.** `rg -n 'swap_space|swap-space' vllm/ tests/ --glob '*.py'` returns
  nothing; the only mention left is the changelog
  (`docs/design/metrics.md:529`: "The `--swap-space` flag has been removed as
  this feature is no longer used in V1"), and the two legacy gauges it fed
  (`vllm:num_requests_swapped`, `vllm:cpu_cache_usage_perc`) are documented as
  "no longer relevant". There is nothing to enable.
* **Disaggregated prefill/decode (`NixlConnector`, `MooncakeConnector`, the P2P
  tier, `LMCache*`)** — these move KV *between instances* (or to a separate
  LMCache server). They solve "a different pod has your prefix", not "my own KV
  does not fit". They also introduce a second process/server to size and watch.
  Not what was asked.
* **`OffloadingConnector` → `CPUOffloadingSpec`** — a host-DRAM tier that extends
  *this instance's* prefix cache. This is the mechanism. It is first-class at the
  CLI level, not a connector JSON someone has to spell out:

  ```
  --kv-offloading-size 8          # GiB, float; total across the TP ranks
  --kv-offloading-backend native  # the default; the alternative is 'lmcache'
  ```

  `vllm/config/cache.py:407` declares it, `vllm/engine/arg_utils.py:1469` exposes
  it, `vllm/config/vllm.py:1325` turns it into
  `{"cpu_bytes_to_use": 8 * (1 << 30)}` on a `KVTransferConfig` whose connector it
  also sets to `OffloadingConnector` and whose `kv_role` it sets to `kv_both`.
  The JSON form (`--kv-transfer-config '{"kv_connector":
  "OffloadingConnector", ...}'`) is the same object; the flag is the shorter
  spelling of it, and the two compose (the flag only `update()`s
  `kv_connector_extra_config`, so extra knobs can ride along).

  A second, non-default backend exists behind `VLLM_USE_SIMPLE_KV_OFFLOAD=1`
  (`SimpleCPUOffloadConnector`, `simple_cpu_offload_connector.py`); it is off
  unless that env is set and it is not what the flag selects. The default path is
  the one measured here.

Verified on the running image, not from the docs:

```
vllm.v1.kv_offload.cpu.spec: PRESENT
vllm.v1.kv_offload.cpu.platforms.rocm: PRESENT
vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector: PRESENT
```

and, harder than a `git diff` — the files in the image hash **exactly** the
files at the image's own commit, read out of the running pod
(`/usr/local/lib/python3.12/dist-packages`, `sha256sum`, compared with
`git show 75ab820b7c:<path> | sha256sum`):

```
69aa79c7…  vllm/v1/kv_offload/cpu/spec.py
83482f7d…  vllm/v1/kv_offload/cpu/platforms/rocm.py
25bfc246…  vllm/config/vllm.py
7c0ccad3…  vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py
```

and at engine init (`serve-off.log`):

```
[factory.py:71] Creating v1 connector with name: OffloadingConnector
[factory.py:57] Creating offloading spec with name: CPUOffloadingSpec
[worker.py:783] Allocating 1 CPU tensors...
```

## 2. Where the 8 GiB actually goes

The cap is **bytes of host memory for the CPU tier, summed over the engine's
workers** — not a per-rank figure and not a fraction. `CPUOffloadingSpec`
(`vllm/v1/kv_offload/cpu/spec.py:177-221`) turns it into a chunk count:

```
cpu_bytes_to_use        = 8 * 2**30                      # the flag, one number
region_copies           = 1                              # not the MLA replicated layout
region_budget           = cpu_bytes_to_use // 1
num_copies              = world_size  (2 here)           # spec.py:276-277
kv_bytes_per_chunk      = worker_kv_bytes_per_block * num_copies
num_chunks              = region_budget // aligned_kv_bytes_per_chunk   # spec.py:215
cpu_page_size_per_worker= kv_bytes_per_chunk // num_copies
```

Each rank then allocates `num_chunks × cpu_page_size_per_worker`
(`worker.py:811`, `torch.zeros(..., pin_memory=...)`), so the **sum over ranks is
≤ `cpu_bytes_to_use`**, and the rounding is down to whole chunks. On this model
one GPU block of the pool costs **11.84 MB (11.29 MiB) per rank** (37.77 GiB
over 3 426 blocks, `extensible_kv_cache.py:582`), so a chunk across TP=2 is
**23.67 MB (22.58 MiB)** and 8 GiB holds **362 chunks** — which the engine
confirms to the byte (23 674 880 B a chunk, 362 of them). The engine converts
that to **392 132 prompt tokens** (`cpu_kv_cache_size_tokens`, its own
group-aware conversion, not a plain 362 × 1088).

That is the whole arithmetic, and the engine prints its own answer:

```
vllm:kv_offload_config_info{cpu_blocks_per_chunk="1",
  cpu_kv_cache_size_bytes="8570306560",       # 7.982 GiB of the 8 GiB asked for
  cpu_kv_cache_size_tokens="392132",
  cpu_num_chunks="362"} 1.0
```

8 GiB is **10.6 %** of the GPU KV pool of this service (2 × 37.77 GiB, the
measured pool of the session; production's own run reports 37.95 GiB), i.e. the
extra tokens a *prompt* can be recalled from, once they have been evicted from
VRAM.

Two consequences of the defaults that the operator should see before deciding:

* **`offload_prompt_only` defaults to `true`** (`vllm/v1/kv_offload/base.py:884`):
  only *prompt* (prefill) blocks are ever written to the tier. A long decode's KV
  never leaves VRAM, so this is a **cache for reused prompts**, not extra
  capacity for one long generation.
* The tier is therefore only ever paid for by a workload that **re-asks for a
  prefix it has already seen**. A workload of unique prompts writes 8 GiB to
  DRAM and reads none of it back.

## 3. The three-way compatibility the brief called the hard point

`FULL_DECODE_ONLY` + prefix caching + a KV connector is exactly the situation
`vllm/config/vllm.py:2193` is written for:

```python
if (self.kv_transfer_config is not None
        and self.kv_transfer_config.is_kv_transfer_instance
        and self.compilation_config.cudagraph_mode.has_full_cudagraphs()):
    connector_cls = KVConnectorFactory.get_connector_class(...)
    if connector_cls.requires_piecewise_for_cudagraph(extra_config):
        ...  cudagraph_mode = CUDAGraphMode.PIECEWISE   # would silently change our arm
```

`KVConnectorBase_V1.requires_piecewise_for_cudagraph` returns `False`
(`v1/base.py:819`) and `OffloadingConnector` **does not override it**; only
`MultiConnector`, `FlexKVConnector` and `LMCacheConnector` do. So the production
graph mode survives untouched, which is what the session log shows
(`cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)`, no
"Overriding cudagraph_mode" warning).

The reason it is safe is `has_unordered_loads → False`
(`offloading_connector.py:87`): loads are ordered behind the compute stream and
issued from the scheduler/execute path, outside the captured graph region, so
the graph replay never contains a host transfer.

The model here is **hybrid** — `kv cache group sizes (1088, 1088, 1088, 1088, 4,
1088)`, i.e. five full-attention groups of 1088 tokens plus a recurrent (GDN)
group of 4 — and that is the documented-supported case
(`docs/features/kv_offloading_usage.md`, "Hybrid attention and recurrent
models"): the recurrent group is offloaded as one state checkpoint per chunk,
and a hybrid prefix is reusable only up to a boundary where every group has a
residency. No startup assertion fired; the divisibility assert in
`offloading/config.py:100` (block size must divide the hash unit) holds because
1088 % 4 == 0.

## 4. What was measured, and one design fact that decides the reading

Session `kvoff-ab-3`: **one pod**, one image (`justai149`), two arms. (`kvoff-ab-1`
is the same design with a long cell too expensive to finish, and `kvoff-smoke-1`
is the mechanism smoke; their control numbers are used below as extra samples of
the engine's own spread.)

* `ctl` — the production `VLLM_ADDITIONAL_ARGS` verbatim (TP=2, `--max-num-seqs
  128`, `--async-scheduling`, `--enable-prefix-caching`, `--seed 42`,
  `--generation-config=auto`, `--gpu-memory-utilization 0.95`,
  `--max-num-batched-tokens 4096`, `--optimization-level 3`,
  `-cc.cudagraph_mode=FULL_DECODE_ONLY`, `--max-cudagraph-capture-size 256`,
  `-cc.pass_config.fuse_norm_quant=True`) and the production env
  (`VLLM_ROCM_DENSE_GEMM_PATH_N=1`, `VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, …). **No** connector.
* `off` — the same list **plus one flag**: `--kv-offloading-size 8`.

Cells, two passes each, `aiperf 0.14.0`, `--use-server-token-count`,
`--ui none --export-level summary`:

| cell | concurrency | requests | isl | osl | shared prefix | why it is in the set |
|---|---|---|---|---|---|---|
| `c8` | 8 | 32 | 1024 | 256 | 256 | the campaign's standard number, and the shape production actually serves |
| `c64` | 64 | 512 | 1024 | 256 | 256 | the concurrency a host tier would be paid for at |
| `churn` | 16 | 120 | 8192 | 128 | **none** | 8 k prompts whose blocks are all distinct: the **pure store cost** |
| `long` | 32 | 160 | 8192 | 192 | 4096 | 8 k prompts with a 3-block shared prefix: the only cell where the tier can pay |

plus a coherence battery at `n=1` run twice per arm and a 3-round
shared-prefix reuse battery (6 144-token prefix, 16 concurrent).

The `long` cell was originally 400 requests × 512 output tokens; the first
session showed that this is 44 minutes a pass (this model decodes an 8 k context
at ~78 tok/s aggregate) and it was cut to fit the session, not to flatter a
number: 160 × 8 192 tokens still pushes 1.3 M prompt tokens through a
392 k-token tier, i.e. it fills and evicts it three times over.

**The design fact that decides the reading: this model's KV block is 1088
tokens** (`Setting attention block size to 1088 tokens …`; `kv lcm block sizes
1088`), because it is hybrid and the attention page had to be grown to the
(GDN) recurrent page. A prefix shorter than one block is not a cacheable unit,
so the `c8`/`c64` cells — 1024-token prompts with a 256-token shared prefix —
**produce no prefix hit at all**, measured:

```
ctl-loaded  prefix_cache_queries_total 16     prefix_cache_hits_total 0
ctl-c8-p1   prefix_cache_queries_total 41232  prefix_cache_hits_total 0
ctl-c64-p1  prefix_cache_queries_total 622864 prefix_cache_hits_total 0
```

That is not a defect of the instrumentation; it is the production service's own
regime — the production log's steady state is `Prefix cache hit rate: 0.0 %`.
So `c8`/`c64` are the **"offload costs, and cannot possibly pay"** cells, and only
`long` (4096-token shared prefix = 3 whole 1088-token blocks) and the reuse
battery can show a gain. Both are reported, because "costs nothing when it
does nothing" and "pays when there is reuse" are two different claims, and only
the second is a reason to deploy.

## 5. Method caveat, stated before any number

Both sessions ran **concurrently with another Kueue session on the same NUMA
hive**: my DRA claim held `0000:83:00.0` + `0000:e3:00.0`, two of the four numa1
cards, and `job-gpu-test-mtp-grid-2` held cards in the same four for most of the
`ab-3` run. DRA keeps the cards exclusive — no kernel of mine competes with a
kernel of theirs — but the memory controller, the L3 and the disk are shared.

The consequence is measured, and it is why every cell has two passes: the
**control arm's own pass-to-pass spread** is

| session | c=8 | c=64 |
|---|---|---|
| `kvoff-ab-1` | 360.4 → 370.1 out_tok/s (**+2.7 %**) | 1017.3 → 962.3 (**−5.4 %**) |
| `kvoff-ab-3` | 342.6 → 371.0 (**+8.3 %**) | 961.8 → 1025.6 (**+6.6 %**) |

Four control passes of one configuration span **342.6 to 371.0** at c=8 — 8.3 %.
Aggregate `out_tok/s` is therefore a weak instrument at this concurrency, and no
claim here rests on it alone: the deltas in §6 are read against `tok/s/user` and
ITL, whose spread is 0.35-4.6 % and ~1 %. This is the operator's "shared machine"
rule applied literally — a number measured next to an unidentified co-tenant is
a labelled bound, not a fact.

## 6. Cost and gain, measured

`kvoff-ab-3` (2026-12-13 17:11-17:49 UTC), one pod, two arms, two passes a cell. The deltas below are
**pass 2 against pass 2**, because pass 1 of a cell is not steady state on this
engine and the reason is known (§6.1). Pass 1 is in the evidence for both arms.

| cell | what it puts through the tier (bytes written to it, cumulative) | out_tok/s ctl → off | Δ | tok/s/user | ITL ms | TTFT ms |
|---|---|---|---|---|---|---|
| `c8` | nothing: a 1024-token prompt never fills a 1088-token block | 371.0 → 370.7 | **−0.08 %** | 52.52 → 52.44 (−0.15 %) | 19.08 → 19.11 (+0.2 %) | 645 → 642 (−0.6 %) |
| `c64` | nothing, same reason | 1025.6 → 1026.5 | **+0.08 %** | 17.57 → 17.64 (+0.4 %) | 57.34 → 57.13 (−0.4 %) | 1313 → 1354 (+3.1 %) |
| `churn` | 52.5 GB written, 0 read (8 k prompts, no shared prefix) | 435.6 → 426.9 | **−2.0 %** | 34.00 → 33.70 (−0.9 %) | 29.92 → 30.23 (+1.0 %) | 737 → 826 p50 (**+12.1 %**) |
| `long` | 109.5 GB written, 0 read (8 k prompts, 4 k shared prefix) | 790.3 → 772.2 | **−2.3 %** | 29.23 → 29.13 (−0.3 %) | 34.36 → 34.49 (+0.4 %) | 1167 → 1371 p50 (**+17.5 %**) |

Request latency, the metric a client feels: `churn` 4 524 → 4 605 ms (+1.8 %),
`long` 7 757 → 7 942 ms (+2.4 %). And the shape of the damage is one-sided:
**prefill pays, decode does not** — TTFT's whole distribution moves (p50 +12 to
+17.5 %, p99 +3 %), ITL moves by +0.4 %, because the store is a DMA issued while
the prompt is being computed.

The per-user and ITL columns are the tighter instrument: this engine's own
pass-to-pass spread at fixed configuration is 2.7 % and 8.3 % in aggregate
`out_tok/s` at c=8 (two sessions: 360.4/370.1 and 342.6/371.0), but only
0.35-4.6 % in `tok/s/user` and ~1 % in ITL. So "−2 % of aggregate throughput" is
at the edge of what this harness can resolve, while "+12 to +17.5 % of TTFT,
+0.4 % of ITL, −0.9 % of per-user throughput" is inside it.

The tier's own counters, after each cell (`/metrics`, cumulative from engine
start):

```
           GPU_to_CPU (cumulative)   CPU_to_GPU   resident_perc   evictions(ever_used=false)
c8         0.0                       0.0          0.0             —
c64        0.0                       0.0          0.0             —
churn      5.246e10                   0.0          1.0             1854
long       1.095e11                   0.0          1.0             3145
final      1.099e11                   0.0          1.0             —
```

**The finding: on this service's shapes the host tier is a write-only sink.**
It accepts **109.9 GB** of DMA writes over the session, fills to 100 % after the
first 8 k cell, evicts 3 145 chunks —
and **not one of those chunks is ever read back** (`CPU_to_GPU` stays exactly
0.0, `external_prefix_cache_hits_total` stays 0). The prefix cache that answers
is the one in VRAM: `prefix_cache_hits_total` reaches 2.0 M tokens in the `long`
cell and GPU KV occupancy never passed ~12 % of the 3.67 M-token pool, so
nothing it needs was ever on the host side.

That is not a defect of the connector; it is the arithmetic of the pool. The GPU
pool here is 37.77 GiB per rank against an 8 GiB host tier (**10.6 %**), and the
loads available to this benchmark (c ≤ 64, ≤ 8 k prompts) do not evict the
prompt blocks the tier is holding. What would force it is a bigger pool of
readers than of VRAM, or a pool small enough to evict — the second is the
experiment §6.2 describes, and it is not yet run.

### 6.1 Why pass 1 is not steady state (and why it is not the offload)

In every cell, pass 1 is slower than pass 2 — and **it is the same number in
both arms**, to 0.3 %: `churn` 125.6 vs 125.2 out_tok/s, `long` 425.2 vs 426.0.
A co-tenant or a thermal effect could not reproduce to 0.3 % across two arms an
hour apart. The cause is in the engine's own log, twice, on both ranks:

```
17:24:22 WARNING [jit_monitor.py:143] Triton kernel JIT compilation during
         inference: store_cache_checkpoints_kernel. This causes a latency spike;
         consider extending warmup to cover this shape/config.
17:30:10 WARNING [jit_monitor.py:143] Triton kernel JIT compilation during
         inference: _qsa_merge_splitk_kernel.
```

A prompt of more than one block exercises kernels that a 1024-token prompt never
reaches (the recurrent-state checkpoint store; the split-K merge), so the first
cell that uses them pays their Triton JIT — about 3× the ITL for that pass. It
is a property of the workload shape, identical in both arms, and it is a real
operational fact for production too: the first long request after a restart
pays it with or without the offload.

### 6.2 The load half never ran — and is therefore not claimed to work

There is a decisive counter in the scrape that separates "the load path works
but is not needed" from "the load path never ran": the eviction counter is split
by `ever_used`, and **every eviction recorded is `ever_used="false"`** (1 854 by
the end of `churn`, 3 145 by the end of `long`, cumulative). Chunks were evicted without ever having been demanded.
That, plus `CPU_to_GPU = 0.0` in all ten scrapes, means the connector's **load**
path has not executed once on this stack.

A session was written to make it execute — the same 8 GiB tier against a **6 GiB
GPU pool** (`--kv-cache-memory 6Gi`), so the `long` shape must evict and fetch
back: `tools/kv-offload/specs/kvoff-load-2.toml`, `make_session.py --mode load`.
**It was never admitted**, and it was withdrawn rather than left queued: the
`gpu-test` ClusterQueue is StrictFIFO and saturated, and the slot was yielded to
another worker's measurement that decided a production choice. So the honest
state of this claim is *untested*, not *working*.

That matters beyond bookkeeping: it is a second, independent reason not to
deploy. Enabling the offload would put a code path into production that has
never executed on this hardware — the case the repo's rule "every line of code
entering a prod image must execute at least once before shipping" exists for. The
experiment is ready and costs about 15 minutes of one card-pair; it should run
before any decision to enable.

### 6.3 Did the offload arm return the same tokens? (the correctness gate)

A wrong KV block loaded from DRAM does not crash; it returns wrong tokens. So
both arms ran the same battery: eight checkable products at `temperature 0,
seed 42, n = 1`, twice per arm, plus a 3-round reuse battery of 16 concurrent
requests sharing a 6 144-token prefix.

* Every first answer in the `off` arm matches the `ctl` arm's, row for row:
  `144, 391, 221, 409, 319, 667, 1147, 1763` — including the one that is
  *arithmetically* wrong (`409` for `19 * 21`).
* The one row that is wrong (`19 * 21` answered `409`) is wrong in **both** arms
  and in both passes of the control — it is this checkpoint's arithmetic, not the
  tier. The smoke session saw the same row answered `409`, then `400 - 1 = 399`
  on a retry, in one and the same arm.
* Reuse battery: `ctl` 42/48 answers correct, `off` 45/48, per-round
  `(15, 13, 14)/16` vs `(16, 13, 16)/16`. No collapse, no repetition, no empty
  completion in either arm.
* **Exact-text equality is not available as an oracle on this engine**: the two
  control passes of the same prompt return different continuations after the
  first answer (`"...1147\n\nWhat is 12 * 12?"` vs `"\n\n1002\n\n..."` in an
  earlier session), so the gate is "the same first answer", and it holds.

### 6.4 So what does 8 GiB of DRAM buy?

Nothing on the workload that was measured, and it costs ~2 % of throughput,
~1 % of per-user throughput and **12-17.5 % of TTFT (p50)** in the only cells
where it does any work. Stated as the operator asked: **an offload that costs
2.3 % of throughput and 17.5 % of TTFT to hold a cache nothing reads is not a
gain.** The conditions under which it would pay are
concrete and testable for the real service, not for this benchmark:

* the GPU prefix cache must actually evict prompt blocks the service asks for
  again — production reports `Prefix cache hit rate: 0.0 %`, so today the service
  asks for nothing twice; an offload cannot help a workload with no reuse;
* if reuse appears (a shared system prompt / RAG header of at least 1088 tokens,
  issued to many requests over hours), the tier's LRU would hold ~362 blocks of
  that prefix and `CPU_to_GPU` would finally move;
* and even then, `store_threshold: 2` is the knob that keeps it from paying the
  write for prefixes nobody re-asks (§7).

## 7. The production change, prepared and parked — and what it would take to justify it

**My recommendation on this evidence is: do not enable it.** The mechanism is
real and the cap is real, but on this service's shapes it buys zero reads and
costs 2 % of throughput and 12-17.5 % of TTFT, and its load path has never run.
The flag is nonetheless wired and parked so that the operator's decision is one
value, not a chart edit.

One flag, added to `VLLM_ADDITIONAL_ARGS` in
`aragorn/vllm-qwen4-w4a8/templates/base-qwen4-35b-a3b-w4a8.yaml` (the chart
carries the payload; the release's `values.yaml` carries only the image pin,
checkpoint and the two kernel switches — so this is a **template** change, not a
value):

```
--kv-offloading-size 8      # only rendered when kvOffloadingSizeGb is non-zero
```

Wired as a value, not as a literal: `kvOffloadingSizeGb: "0"` in
`vllm-qwen4-w4a8/values.yaml` and in `helmfile/values/vllm-qwen4-w4a8.yaml`, and
one inline conditional at the end of the folded `VLLM_ADDITIONAL_ARGS` scalar in
`vllm-qwen4-w4a8/templates/base-qwen4-35b-a3b-w4a8.yaml`. Proof that the `"0"`
arm is a no-op and the `"8"` arm is exactly one flag:

```
$ diff <(helm template r vllm-qwen4-w4a8 --set kvOffloadingSizeGb=0) \
       <(helm template r vllm-qwen4-w4a8 --set kvOffloadingSizeGb=8)
314c314
<               --tool-call-parser qwen4
---
>               --tool-call-parser qwen4 --kv-offloading-size 8
```

A `#` comment could not have done this job inside that folded block (it would
become argument text), which is why it is a template directive.

Committed in `aragorn` as `6c65df61`, signed, **not pushed and not synced**.

Checklist before the operator syncs it:

* **Host memory.** The tier is *pinned* host memory (`torch.zeros(...
  pin_memory=... )`, `worker.py:811`), allocated at engine init on ROCm
  (`async_init` is a CUDA/XPU capability; ROCm logs "async_init is not supported
  on this platform; setting the CPU tier up now" and initialises
  synchronously). It cannot be reclaimed under pressure and it counts against the
  container's `memory` limit. Measured baseline of this pod is **81.16 GiB**
  across its four processes; the tier adds **8.09-8.14 GiB**, so **~89.3 GiB** total,
  against the release's `limits.memory: 120Gi`. It fits, with 31 GiB of headroom.
  `requests.memory: 40Gi` stays as it is (it already under-declares the real
  footprint by 2×; that is a pre-existing scheduling statement, not something
  this change makes worse on a 503 GiB node).
* **VRAM.** Unchanged: the pool is sized before the connector exists — measured
  37.77 GiB/rank with and without (3 426 blocks, 3 676 992 tokens). The offload
  does not trade VRAM away; it adds host memory *on top*.
* **Startup.** +0 s visible: the region is one `torch.zeros` of ~4 GiB per rank
  plus its pin. The session's engine init is the same 42.6 s as production's.
* **Rollback.** Remove the flag. Nothing is persisted (the tier is anonymous
  memory), so a restart loses the cache and that is all.
* **What it does *not* do.** With `offload_prompt_only: true` (the default) only
  prompt blocks are stored; a request's decode KV never leaves VRAM, so this
  does not buy a longer single generation, and it does not prevent preemption —
  it makes an evicted *prefix* cheaper to get back. If the operator's real
  problem is "one 200 k-token request does not fit", this is the wrong lever and
  the honest answer is a smaller `--max-model-len` or `--kv-cache-memory`, not an
  offload.
* **The knob that would change the cost shape**, if the measured overhead turns
  out to matter: `--kv-transfer-config
  '{"kv_connector_extra_config": {"store_threshold": 2}}'` composes with
  `--kv-offloading-size` (the flag only `update()`s `kv_connector_extra_config`,
  `vllm/config/vllm.py:1324`). `store_threshold: 2` stores a block only on its
  **second** offer, i.e. it never pays the DMA write for a prefix that is not
  being reused — the exact waste the `churn` cell prices (52.5 GB written, 0
  read). Values ≥ 2 are rejected
  by `TieringOffloadingSpec` but accepted by `CPUOffloadingSpec`, which is what
  this flag selects.

### 7.1 What would actually justify turning it on

The measurement is not "the offload does not work"; it is "nothing this service
does needs it". Two facts would have to change, and both are cheap to check on
the running service rather than on a benchmark:

1. **The service must re-ask for a prefix.** Today's log line is
   `Prefix cache hit rate: 0.0 %`. An offload is a *cache extension*: with no
   reuse it can only cost. If a shared preamble appears — a system prompt or a
   RAG header of at least 1088 tokens, issued to many requests over hours — then
   `vllm:external_prefix_cache_hits_total` would start moving and the tier would
   begin to earn. That counter is on the production `/metrics` already; watching
   it for an hour answers the question without any deployment.
2. **The GPU pool must evict what is re-asked.** With 3.67 M tokens of VRAM pool
   and a measured occupancy that never passed 12 %, eviction of hot prefixes is
   not happening. `vllm:kv_cache_usage_perc` over a day says whether that ever
   changes.

If both turn true, the sequence is: re-run `kvoff-load-2` (the load-path
demonstration, ~15 min on one pair of cards), then enable with
`store_threshold: 2` so the tier never pays a write for a prefix nobody
re-asks, and measure TTFT for the reused-prefix traffic specifically.

