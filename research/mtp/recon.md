# MTP recon for Qwen4-35B-A3B-W4A8 on gfx90a (TP=2, FULL_DECODE_ONLY, async sched)

Worktree `vllm-c8-harvest.worktrees/mtp-1`, branch `gfx90a-mtp-1`, commit
`9599f5612c`, in-house vLLM fork `v0.31.1rc0`. Everything below is read from this
tree; every claim carries `file:line`. Where something is absent it is written
**absent** together with what was searched.

Model facts used throughout (checkpoint `config.json`, `text_config`):
`hidden_size=2048`, `hc_count=4`, `hidden_size*hc_count=8192`, `num_hidden_layers=40`,
`mtp_num_hidden_layers=1`, `tie_word_embeddings=false`, `vocab_size=248320`,
`num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`,
`mtp.layer_types=["full_attention"]`, `mtp_use_dedicated_embeddings=false`,
`mtp_use_hidden_state_from_layer=null`.

Checkpoint facts about the weights themselves are **not** re-derived here (the
W4A8 checkpoint is not on this workstation); they are taken from
`research/mtp/REPORT.md` §1, which read `/srv/models/Qwen4-35B-A3B-W4A8`:
33 `mtp.*` tensors, `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` int4
packed exactly like the target's experts, no `mtp.shared_head`, `lm_head` supplied
by the top-level tensor.

---

## 1. MECHANISM — what the engine accepts, and what runs the drafts

### 1.1 Config resolution for a Qwen4 target

`method="mtp"` is a first-class method (`vllm/config/speculative.py:96` `"mtp"` in
`MTPModelTypes`). The draft checkpoint is the **target checkpoint itself**:

`vllm/v1/worker/gpu/spec_decode/mtp/config.py:44-57`
```python
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        target = spec.target_model_config
        if target is None:
            raise ValueError("target_model_config must be present for mtp")
        if not spec.quantization:
            spec.quantization = target.quantization
        return target.model_weights or target.model
```

So `{"method": "mtp"}` alone is enough; `model` is not a key one has to pass
(`--speculative-config '{"method":"mtp",...}'`, `vllm/engine/arg_utils.py:1938`
shows `--spec-tokens` is a shortcut for `num_speculative_tokens`).

The HF-config rewrite that turns the target's config into the draft's
(`SpeculativeConfig.hf_config_override`, used as the draft's `hf_overrides` via
`compose_draft_hf_overrides`, `vllm/config/speculative.py:1440-1466`):

`vllm/config/speculative.py:1088-1108`
```python
        if hf_config.model_type in {"qwen4_exp", "qwen4_exp_text"}:
            hf_config.model_type = "qwen4_exp_mtp"
        if hf_config.model_type == "qwen4_exp_mtp":
            text_config = get_hf_text_config(hf_config)
            n_predict = getattr(
                text_config, "mtp_num_hidden_layers",
                getattr(text_config, "num_nextn_predict_layers", None),
            )
            share_mtp_indices = getattr(
                text_config, "index_share_for_mtp_iteration", False
            )
```
and the same block sets `hc_mult = int(text_config.hc_count)` (4),
`architectures: ["Qwen4ExpMTP"]`, `index_share_for_mtp_iteration` (default
**False** — our checkpoint has no such key, so the resolved value is `False`),
lines 1100-1108.

`model_type="qwen4_exp"` is what the loader hands over for this checkpoint: the
vLLM config adapter rewrites `qwen4_moe` → `qwen4_exp` / `qwen4_exp_text`
(`vllm/transformers_utils/config.py:447-456`), which is why the branch above fires.
The draft architecture is registered (`vllm/model_executor/models/registry.py:790`)
and on ROCm resolves to `vllm/models/qwen4_exp/amd/mtp.py::Qwen4ExpMTP`
(`vllm/models/qwen4_exp/__init__.py:43`).

`mtp_num_hidden_layers` → `n_predict`. **No `num_nextn_predict_layers` and no
`index_share_for_mtp_iteration` in this checkpoint is fine**: both reads are
`getattr(..., default)` (`speculative.py:1092-1099`), and `num_nextn_predict_layers`
is only the *fallback* for `mtp_num_hidden_layers`, not a requirement.

### 1.2 What `num_speculative_tokens` means with exactly ONE MTP layer

`vllm/v1/worker/gpu/spec_decode/speculator_config.py:343-360`
```python
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        n_predict = getattr(spec.draft_model_config.hf_config, "n_predict", None)
        if n_predict is None:
            return
        if spec.num_speculative_tokens is None:
            # Default to max value defined in draft model config.
            spec.num_speculative_tokens = n_predict
        elif (spec.num_speculative_tokens > n_predict
              and spec.num_speculative_tokens % n_predict != 0):
            raise ValueError(... " must be divisible by {n_predict=}" ...)
```

With `n_predict = 1`:

* omit the key → K = 1 (one draft token per step);
* any positive K is accepted (K % 1 == 0), and K > 1 means **the same single MTP
  layer is applied K times**, which the engine says out loud:

`vllm/v1/worker/gpu/spec_decode/mtp/config.py:85-105`
```python
        if (
            spec.num_speculative_tokens > 1
            and spec.draft_model_config.hf_config.model_type
            not in ("step3p5_mtp", "step5_mtp", "inkling_mtp")
        ):
            logger.warning(
                "Enabling num_speculative_tokens > 1 will run "
                "multiple times of forward on same MTP layer"
                ",which may result in lower acceptance rate"
            )
```
(The execution confirms it: the per-step module selector is
`current_step_idx = spec_step_idx % self.num_mtp_layers`
(`vllm/models/qwen4_exp/amd/mtp.py:338`) and the single-module speculator never
passes `spec_step_idx` — only `multi_module_mtp/speculator.py:320,468` does.)

### 1.3 The exact CLI JSON

Baseline (validated to load; K=1 is the shape the checkpoint was trained for):

```bash
--speculative-config '{"method":"mtp"}'
# identical, explicit:
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Multi-token (K drafts per step from one module — expect the warning above):

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

Concurrency-conditioned (see §4; ranges are 1-based, inclusive, non-overlapping,
first must start at 1, capped at `max_num_seqs`):

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3,
                       "num_speculative_tokens_per_batch_size":[[1,32,3],[33,128,1]]}'
```

Accepted option keys for this speculator are `EagleSpeculatorConfig.supported_options`
+ `index_share_for_mtp_iteration` (`mtp/config.py:22-25`), i.e.
`draft_temperature_scale`, `draft_lm_head_quantization`,
`index_share_for_mtp_iteration`; anything else in `_METHOD_SPECIFIC_OPTIONS`
raises (`vllm/config/speculative.py:125-132, 1560-1567`). `index_share_for_mtp_iteration`
is settable **from the CLI even though the checkpoint omits it**
(`mtp/config.py:115-124` writes it onto the draft hf_config), but it is an
approximation (steps 1+ reuse step 0's QSA top-k) that this checkpoint never
declared — leave it at the default `false` unless benchmarking it explicitly.

### 1.4 Which class runs the draft steps

Resolution chain: `get_method_config_class` → `MTPSpeculatorConfig`
(`vllm/v1/worker/gpu/spec_decode/speculator_config.py:375` maps `"mtp"` to
`vllm.v1.worker.gpu.spec_decode.mtp.config.MTPSpeculatorConfig`), then
`.specialize()` → same class because `use_multi_module_mtp()` is False:

`vllm/config/speculative.py:2137-2145`
```python
    def use_multi_module_mtp(self) -> bool:
        if self.method != "mtp" or self.draft_model_config is None:
            return False
        hf_config = self.draft_model_config.hf_config
        if min(self.num_mtp_modules(), self.num_speculative_tokens) <= 1:
            return False
```
(`num_mtp_modules()` = `n_predict` = 1 → False even at K=3.)

Speculator class: `vllm/v1/worker/gpu/spec_decode/mtp/speculator.py:12`
`MTPSpeculator(TargetDependentARSpeculator)` →
`target_dependent_ar/speculator.py:22` → `AutoRegressiveSpeculator`
(`autoregressive/speculator.py:24`). `speculator_class` is named at
`mtp/config.py:21`.

`MTPSpeculator.on_prefill_begin/end`, `on_multi_step_decode_*`
(`mtp/speculator.py:42-63`) only drive the optional top-k reuse; with
`index_share_for_mtp_iteration=false`, `share_mtp_topk_indices` stays False
(`mtp/speculator.py:34-40`) and every draft step computes its own sparse index.

### 1.5 Where the drafter gets the target hidden states

The target exposes a **pre-final-mixer multi-stream** residual, not the collapsed
hidden state:

`vllm/models/qwen4_exp/amd/model.py:932-933` (text model), delegated by the VL
wrapper at `1116-1117`:
```python
    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer
```
The buffer is allocated **only** when `speculative_config.method == "mtp"` and the
rank is the last PP rank (`amd/model.py:493-510`):
```python
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
```
and it is filled at the end of every target forward (`amd/model.py:660-665`,
`self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)`).

The drafter consumes it through
`vllm/v1/worker/gpu/spec_decode/utils.py:25-38 get_drafter_hidden_states` (falls
back to the plain hidden states only when the hook is absent or returns None), and
the speculator widens its own `hidden_size` by `hc_mult` exactly because that hook
exists (`speculator.py:198-210`, keyed on `_target_feeds_hc_residual`,
`speculator.py:62-72`).

Step 0 vs steps 1+: `Qwen4ExpMTP.forward` returns
`(sample_hidden_states, multi_hidden)` (`amd/mtp.py:327-373`, docstring
"scheme A" at `amd/mtp.py:6-12`); the speculator feeds the multi stream back into
its own buffer for the next step
(`target_dependent_ar/speculator.py:377-390` and `425-460`; tuple unpacking at
`328-334`).

### 1.6 Drafter VRAM cost sources

(a) **The MTP hidden buffer on the target** — `max_num_batched_tokens × hc_count*H`
× dtype (`amd/model.py:504-509`). With the serve arguments (`--max-num-batched-tokens
4096`) and this checkpoint: `4096 × 8192 × 2 B = 67.1 MB` **per rank**.

(b) **The drafter's own input hidden buffer** — same shape
(`target_dependent_ar/speculator.py:29-33`, `self.hidden_states =
torch.zeros(self.max_num_tokens, self.hidden_size ...)`, `hidden_size` already
multiplied by `hc_mult`) → another 67.1 MB per rank.

(c) **`embed_tokens`: NOT a second copy.** `Qwen4ExpMultiTokenPredictor` does
build one (`amd/mtp.py:210 self.embed_tokens = VocabParallelEmbedding(...)`) and
`_remap_mtp_weight_name` deliberately feeds it from the checkpoint
(`amd/mtp.py:91-118`: `embed_tokens.` → `model.embed_tokens.`,
`model.embed_tokens.` passes through), but before the drafter is used
`load_eagle_model` calls `maybe_share_target_embed`, which **deletes the draft copy
and installs the target's** (`vllm/v1/worker/gpu/spec_decode/eagle/utils.py:88-119`,
called at `:144`): `Qwen4ExpMTP` declares neither `has_own_embed_tokens` nor
`has_own_lm_head`, and `_should_share` returns True when the flag is absent
(`utils.py:20-22`). Net: the copy is transient at load, not resident.

`maybe_share_target_embed` early-returns only under `in_single_pp_stage()` and
without `has_own_embed_tokens` (`utils.py:102-103`); `in_single_pp_stage()` is
false for TP=2/PP=1 (`vllm/distributed/parallel_state.py:1689-1692`), so the share
does happen.

(d) **`lm_head`: NOT a second copy** either, and no `shared_head` is needed.
`Qwen4ExpMTP.__init__` builds `ParallelLMHead` when
`tie_word_embeddings=false` (`amd/mtp.py:427-436`), fed by
`_remap_mtp_weight_name`'s `model.lm_head.` → `lm_head.` (or
`mtp.shared_head.head.` → `lm_head.`, unused here, `amd/mtp.py:105-110`); then
`share_target_lm_head` deletes it and installs the target's head
(`eagle/utils.py:45-86`, `:145-147`). With `draft_lm_head_quantization` set, what
gets installed is a quantized copy of the target head
(`eagle/utils.py:70-79`), which is the AMD recipe's choice (`recipes/models/Qwen/Qwen4-35B-A3B.yaml:79-85`).

(e) **The MTP layer weights themselves** — one `Qwen4ExpDecoderLayer`
(`layer_type="indexed_attention"`, `amd/mtp.py:236-246`) + `fc_embedding` /
`fc_hidden` (2 × `2048×2048`, `amd/mtp.py:221-239`) + HC final mixer
(`GatedResidual`, `hc_lowrank=256`, `amd/mtp.py:259-276`) + two pre-norms. The
layer's MoE carries the full 256 experts of one layer, int4 like the target's
(REPORT.md §1): `256 × (2·512·2048 + 2048·512) = 806.4 M` int4 weights ≈ 0.4 GB
of packed weights plus ~25 MB of fp32 group scales at group 128, sharded by TP=2
→ **~0.2 GB packed per rank**, ≈ 0.25 GB with scales. Everything else in the
drafter is bf16 (~25 M params ≈ 50 MB, ÷2 for TP) plus the fc pair. Order of
magnitude: **≤ 0.35 GB per rank of drafter weights** (estimate from the config
numbers above; the exact byte count is in the checkpoint's index, not readable
here).

(f) **Draft KV cache**: the draft layer joins the target's KV pool with a
full-attention/indexed-attention spec (`amd/mtp.py:236-246`), and the scheduler
reserves draft-step blocks from the **static** `num_spec_tokens`
(`vllm/v1/core/sched/scheduler.py:406-415`), so KV for `K` verify positions is
paid whether or not K is used at a given batch size.

(g) Optional, **not** default: `draft_sample_method="probabilistic"`
allocates a `[max_num_reqs, num_speculative_tokens, vocab_size]` draft-logits
cache (`vllm/v1/worker/gpu/spec_decode/draft_logits.py:98-118`, sized from
`speculator.py:357-371`): at 128 × 3 × 248320 × 4 B ≈ **381 MB per rank**
(÷TP only with batch-sharded sampling). Greedy drafting — the default — allocates
none.

---

## 2. BLOCKERS on ROCm/gfx90a at this commit

Searched for platform gates: `rg -n "is_rocm|rocm|gfx90" vllm/v1/worker/gpu/spec_decode/`
→ only `dspark/config.py`, `dspark/speculator.py`, `xpress/kernels.py` match (none
on the MTP/Eagle/autoregressive path); `rg -n "is_rocm|current_platform" vllm/config/speculative.py`
→ **no match**. `rg -n "specul|spec_decode" vllm/platforms/rocm.py` → **no match**.
So **there is no ROCm gate on MTP itself**; the blockers below are the ones the
code actually raises.

### 2.1 Will fail at load (explicit raise, before serving a token)

**(B1) `--monokernel` with TP=2 and/or gfx90a — raises, even with no MTP.**
`vllm/models/qwen4_exp/amd/specialized_decode/runtime.py:93-126` lists refusals
(`not current_platform.is_rocm()`, `"gfx950" not in arch`, `tensor parallel size != 1`,
…, `spec.num_speculative_tokens + 1 > C.MAX_L` with `MAX_L = 4`,
`vllm/models/qwen4_exp/amd/specialized_decode/mono/config.py:31`), and
`build_specialized_decode` turns them into a hard error
(`runtime.py:1499-1511`):
```python
    reasons = unsupported(vllm_config)
    if reasons:
        raise ValueError(
            "--monokernel (Qwen4-35B specialized decode) does not support: "
            + "; ".join(reasons)
        )
```
called unguarded from the model's `__init__` (`amd/model.py:513`) → engine dies at
load. On MI210 (`gfx90a`) this fires on the arch check alone. If the AMD recipe's
`--monokernel` (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`, `hardware_overrides.amd`)
is in the command line, it must be dropped here. With it gone, the MTP drafter's
`--monokernel` path (`MonoDraft`, `runtime.py:1286-1330`) is simply never built —
no partial interaction to worry about.

**(B2) `use_local_argmax_reduction=true` — raises, the drafter lacks the hook.**
`vllm/v1/worker/gpu/spec_decode/speculator.py:585-599`:
```python
        if not hasattr(self.model, "get_top_tokens"):
            raise ValueError(
                "use_local_argmax_reduction is enabled but draft model "
                f"{self.model.__class__.__name__} does not implement "
                "get_top_tokens()."
            )
```
`Qwen4ExpMTP` has no `get_top_tokens` (`rg -n "def get_top_tokens" vllm/` →
inkling, gemma4, nemotron_h_mtp, qwen3_5{amd,nvidia}/mtp, deepseek_v4/amd; **absent**
for `qwen4_exp`). So the cheap all-reduce-argmax draft sampling is *not* available
for this drafter at this commit: the drafter must materialize full logits.

**(B3) `enable_adaptive_verification=true` — raises with the QSA backend.**
The manager is created from the speculator flag
(`vllm/v1/worker/gpu/model_runner.py:752-765`) and rejects any attention builder
that is not `AttentionCGSupport.ALWAYS` (`vllm/v1/worker/gpu/attn_utils.py:363-394`
→ `get_varlen_cudagraph_max_query_len` default returns None,
`vllm/v1/attention/backend.py:661-679`). The QSA builder is
`AttentionCGSupport.UNIFORM_BATCH` (`vllm/models/qwen4_exp/common/qsa.py:28-30`),
so `maybe_create_adaptive_verification_manager` raises
(`adaptive_verification.py:620-650`). Its own docstring says DSpark-only
(`adaptive_verification.py:2-4`) and the config docstring says the same
(`vllm/config/speculative.py:629-632`). Leave it false.

### 2.2 Not a blocker, but must be known (ranked "may be slow" / "changes shape")

**(C1) `-cc.cudagraph_mode=FULL_DECODE_ONLY` is the right mode, and the drafter
does capture its own graphs.** `CUDAGraphMode.FULL_DECODE_ONLY = (FULL, NONE)`,
`decode_mode()` → FULL (`vllm/config/compilation.py:163-179`). The speculator gets
the resolved mode (`model_runner.py:808-846`), and builds:
* draft-prefill graphs from `get_decode_cudagraph_query_lens(uniform_decode_query_len)`
  (`target_dependent_ar/speculator.py:42-53`);
* one-token draft-decode graphs only when `num_spec_tokens_for_verification > 1`
  (`autoregressive/speculator.py:37-50` and the early return at `148-150`), with
  the request-size grid from `get_draft_decode_cudagraph_request_sizes`
  (`vllm/config/vllm.py:849-870`, enabled by `one_token_draft_decodes=True`,
  `eagle/config.py:41`), and only if `decode_cudagraph_capture_request_sizes` is
  non-empty.
Consequence to check at startup: with **K=1 there are no draft-decode graphs at
all** (prefill graph only); K≥2 adds `K-1` eager-or-graphed 1-token steps per
request. No `--enforce-eager` is required anywhere for spec decode on ROCm —
`rg -n "enforce_eager" vllm/config/speculative.py` shows only the pass-through
override field (`:445-446`).

**(C2) `--async-scheduling` composes, including with a per-step K.** The async
scheduler lays down exactly `num_spec_tokens_to_schedule` placeholders per request
(`vllm/v1/core/sched/async_scheduler.py:20-24`), i.e. that step's K, so a dynamic
schedule does not desync placeholders. No `is_rocm` gate on this path; the only
ROCm async-scheduling refusal is the DeepEP high-throughput DBO combination
(`vllm/config/vllm.py:1881-1896`), unrelated (all2all backend is unchanged by MTP).

**(C3) `--max-num-seqs 128` / `--max-num-batched-tokens 4096`.** Nothing refuses;
MTP reports `max_num_draft_seqs() = None` (`speculator_config.py:171-175`, not
overridden by `MTPSpeculatorConfig`) and `max_num_new_slots_for_drafting = 0`
(`:167-169`), so the drafter's own batch is `num_reqs*(1+K)` = ≤ 512 tokens at
K=3, and the widest verify batch is 128×4 = 512 ≪ 4096.

**(C4) Pipeline parallelism.** The draft's `ParallelConfig` is forced to
`pipeline_parallel_size=1` (`vllm/config/speculative.py:1771-1795`), and the MTP
hidden buffer only exists on the last PP rank (`amd/model.py:498-502`). PP=1 here,
so no issue; PP>1 with MTP is not a path to take at this commit.

**(C5) Sparse QSA indexer with `index_share_for_mtp_iteration = false`.** The MTP
layer is built as `indexed_attention` unconditionally (`amd/mtp.py:236-246`); with
the flag false, `share_mtp_topk_indices` is false (`mtp/speculator.py:34-40`) and
each draft step re-runs its own top-k selection — correct, but it is `K`
indexer launches instead of 1. Enabling the flag is a speed/quality trade this
checkpoint did not declare.

**(C6) `--optimization-level 3` + `-cc.pass_config.fuse_norm_quant=True`.**
Compile passes apply to the drafter's own graph too; the draft vLLM config is
derived with `compile_factors` including `speculator_config.hash_factors()`
(`vllm/config/speculative.py:736-800`, `mtp/config.py:127-131`), so a K/option
change forces a recompile rather than silently reusing the wrong graph. No
refusal found.

**(C7) `VLLM_USE_BREAKABLE_CUDAGRAPH` / `--enable-prefix-caching`.** On ROCm the
breakable-graph default set does **not** include Qwen4 (`vllm/config/vllm.py:146-182`;
`Qwen4ExpMTP` appears only in the CUDA/XPU default set at `:138`), unless the env
var forces it — and if it is forced, the speculator takes the breakable branch
(`autoregressive/speculator.py:127-128`). Verify which one the deployment's env
sets. Prefix caching is orthogonal (`num_hash_lookahead_tokens` for MTP =
`num_speculative_tokens`, `eagle/config.py:41,65-66`).

**Ranking.** B1, B2, B3 = *fail at load* (B1 guaranteed on gfx90a/TP2 if
`--monokernel` is passed; B2/B3 only if requested). Nothing found that fails *at
draft*: no ROCm gate, no K-dependent refusal, the drafter's MoE/attention are the
same int4 + QSA code the target already runs at decode widths. C1–C7 = cost or
shape, not correctness.

---

## 3. ACCEPTANCE MEASUREMENT

### 3.1 Where it is computed

Scheduler side, from the sampled output vs the drafts it scheduled
(`vllm/v1/core/sched/scheduler.py:2666-2696`):
```python
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                ...
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_verified_tokens=num_verified,
                )
```
Accumulator: `vllm/v1/spec_decode/metrics.py:19-61` (`SpecDecodingStats`,
per-position lists allocated with `num_spec_tokens` length).

### 3.2 Prometheus names — exactly what to `curl /metrics`

Counters declared at `vllm/v1/spec_decode/metrics.py:251-256` and `287-295`
(`prometheus_client.Counter` appends `_total` on exposition; confirmed by the
repo's own scraper, `tests/evals/gsm8k/test_gsm8k_correctness.py:74-84`):

| exposition name | type | meaning |
|---|---|---|
| `vllm:spec_decode_num_drafts_total` | counter | verify steps (= draft rounds) |
| `vllm:spec_decode_num_draft_tokens_total` | counter | draft tokens proposed |
| `vllm:spec_decode_num_accepted_tokens_total` | counter | draft tokens accepted |
| `vllm:spec_decode_num_verified_tokens_total` | counter | draft tokens the target ran a forward on |
| `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"…"K-1"}` | counter | accepted at draft position i |
| `vllm:spec_decode_num_verified_tokens_per_pos_total{position="0"…"K-1"}` | counter | verified at position i |

Derived quantities the code itself documents (`metrics.py:196-214`):

```
acceptance rate        = rate(accepted_tokens_total[5m]) / rate(draft_tokens_total[5m])
mean acceptance length = 1 + rate(accepted_tokens_total[5m]) / rate(drafts_total[5m])
per-position rate      = accepted_tokens_per_pos_total / drafts_total
```

`num_verified_tokens` < `num_draft_tokens` whenever the scheduler trimmed drafts
(grammar rejection / `K` reduced at runtime `model_runner.py:2468-2469`), which is
the counter that tells a trimmed batch from an unlucky one.

Metric names **absent** from this commit: `vllm:spec_decode_draft_acceptance_rate`,
`vllm:spec_decode_efficiency`, `vllm:spec_decode_num_emitted_tokens` exist only in
`docs/design/metrics.md:579-583` (stale doc); checked
`vllm/v1/spec_decode/metrics.py` — they are not created.

### 3.3 Periodic log line

`logger.info` from `SpecDecodingLogging.log`
(`vllm/v1/spec_decode/metrics.py:96,137-160`), emitted by the stats logger on its
interval (`vllm/v1/metrics/loggers.py:352`, `_reset`/log cadence driven by
`VLLM_LOG_STATS_INTERVAL`, default 10 s, `vllm/envs.py:53`), prefixed
`Engine 000: ` (`loggers.py:179-181`). Exact text prefix:
`"SpecDecoding metrics: Mean acceptance length: %.2f, Accepted throughput: ... Per-position acceptance rate: %s, Avg Draft acceptance rate: %.1f%%"`
It is suppressed when `--disable-log-stats` is used
(`scheduler.collect_stats` gates `make_spec_decoding_stats`,
`scheduler.py:3825-3834`).

### 3.4 Per-request / response side

* Per-request accumulation: `RequestSpecDecodeMetrics`
  (`vllm/v1/metrics/stats.py:366-445`), created per request when
  `--per-request-spec-decode-metrics != none`
  (`scheduler.py:129-131, 3409-3411`), attached to the output
  (`vllm/v1/engine/output_processor.py:863`, `vllm/outputs.py:243`).
* Response field: `metrics.speculative_decoding` →
  `SpeculativeDecodingMetrics{mean_acceptance_length, draft_acceptance_rate,
  acceptance_histogram, num_spec_steps, num_accepted_draft_tokens,
  num_draft_tokens, num_spec_tokens, num_verified_draft_tokens, per_step_*}`
  (`vllm/entrypoints/generate/base/protocol.py:117-146`, filled at
  `vllm/entrypoints/generate/base/serving.py:107-121`,
  `vllm/entrypoints/openai/completion/serving.py:890-905`).
* It is a standalone switch: `--per-request-spec-decode-metrics {none,summary,detailed}`
  (`vllm/engine/arg_utils.py:749-751, 1718-1720`), which *requires* speculative
  decoding (`vllm/config/vllm.py:1953-1960`); `--enable-per-request-metrics` only
  adds the *timing* fields.
* `usage` carries no accepted-token counts: **absent** in `vllm/v1/outputs.py`
  (grep `num_accepted|spec_decode` → no match) and in the usage models.

---

## 4. CONDITIONING — can MTP be active only when concurrency < N?

### 4.1 The mechanism that exists: `num_speculative_tokens_per_batch_size`

`vllm/config/speculative.py:566-571`
```python
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None
    """Batch-size schedule used to dynamically choose speculative-token count.
    Each entry is `(range_start, range_end, num_speculative_tokens)` with an
    inclusive batch-size range."""
```
Semantics, from the docs (`docs/features/speculative_decoding/dynamic_speculative_decoding.md:14-40`)
and the validator (`vllm/v1/spec_decode/dynamic/utils.py:7-148`):
* entries are `[start_bs, end_bs, K]`, inclusive, 1-based, non-overlapping,
  sorted, **first must start at 1**, `K ≥ 0` allowed (0 = no drafts);
* expanded to a dense `batch_size → K` table, each K clamped to
  `min(num_speculative_tokens, K)` (`utils.py:111-124, 136-142`), gaps and the
  tail carry the previous entry forward;
* the lookup key is the **number of requests scheduled in the step**:

`vllm/v1/core/sched/scheduler.py:1858-1862`
```python
        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
```
built once at startup (`scheduler.py:371-380`), shipped in the step
(`scheduler.py:1891`, field at `vllm/v1/core/sched/output.py:338`) and consumed by
the worker as the `num_speculative_tokens` argument of `propose`
(`vllm/v1/worker/gpu/model_runner.py:2268-2269, 2306, 2448-2461`).
K=0 is explicitly handled: `propose` fills `-1` and returns
(`target_dependent_ar/speculator.py:246-250`), and a reduced K truncates the
draft row (`model_runner.py:2468-2469`).

Is it *only* a batch-size switch? Yes — three properties worth knowing:
1. the key counts every request scheduled in that step, including ones being
   prefilled (chunked prefill), so "concurrency" includes prefill requests;
2. **the scheduler stops padding decode requests to a uniform `1+K` width when
   the schedule is active** (`scheduler.py:1414-1432`, the `self.dynamic_sd_lookup
   is None` condition) — the graph planner compensates by capturing per-K query
   lengths and mapping each to the largest batch that uses it
   (`vllm/config/vllm.py:825-846`), and by specializing draft-decode graphs per K
   (`autoregressive/cudagraph_utils.py:59-74`, `specialize_spec_tokens`);
3. KV for draft positions is still reserved from the **static**
   `num_speculative_tokens` (`scheduler.py:406-415`), so K=0 saves compute, not KV.

Compatibility of the mechanism with `method="mtp"`: nothing in the config path
rejects it. The only automatic disable is MoE + `--data-parallel-size > 1`
(`vllm/config/vllm.py:1259-1281`) and P/D prefill roles
(`vllm/config/speculative.py:1570-1581`). Both are inapplicable here (TP=2, DP=1).
The docs' own caveat is honest: *"Tested with Eagle, Eagle-3, and DFlash. Other SD
methods may or may not work out of the box"* (`doc`, "Limitations").

**Consequence for the measurement you want:** "MTP only below N concurrent
requests" is exactly
`--speculative-config '{"method":"mtp","num_speculative_tokens":K,
"num_speculative_tokens_per_batch_size":[[1,N-1,K],[N,128,0]]}'`
(`max_num_seqs=128` bounds the table; ranges need not reach it).

### 4.2 Everything else: absent

* **Per-request fields**: `rg -ni "spec" vllm/sampling_params.py` → only
  `msgspec`/`spec`-as-in-json-schema hits; **absent**: no `spec_decode`,
  `num_speculative_tokens`, `use_spec` field exists on `SamplingParams`. A request
  cannot opt in or out, and `max_tokens == 1` changes nothing (nothing in the
  scheduler reads `max_tokens` for drafts; drafts are scheduled per step from
  `spec_token_ids`, `scheduler.py:1048-1063`).
* **Worker→scheduler draft channel** is internal only: `request.spec_token_ids`
  is written by `AsyncScheduler._update_after_schedule` as `-1` placeholders
  (`async_scheduler.py:20-40`) and by the model runner's `DraftTokensHandler`
  (`spec_decode/utils.py:52-133`). Not user-reachable.
* **Per-instance switches**, all restart-level: `prefill_skip_draft_verification`,
  `prefill_context_kv_only`, `enable_adaptive_verification`,
  `num_speculative_tokens_per_batch_size` (`speculative.py:566, 629, 645-655`).
* **Adaptive verification** (`enable_adaptive_verification`) is a *per-request,
  per-position* budget trimmer: it predicts per-position survival from draft
  logits with an online logistic regression (`acceptance_estimator.py:1-30`,
  `speculator.py:663-694`, verdicts folded in at `:675-694`) and assigns a `draft_budget` on device
  (`adaptive_verification.py:60-124`), bounded by the captured decode width
  `num_speculative_steps + num_bonus_tokens` (`adaptive_verification.py:627`).
  It is **not usable here**: DSpark-only in the docs
  (`speculative.py:629-632`, `adaptive_verification.py:2-4`) and it raises with the
  QSA backend at init (§2.1 B3). It also cannot be combined with
  `use_local_argmax_reduction` (`speculative.py:1590-1599`).
* **Env vars**: `rg -ni "specul|spec_decode|draft" vllm/envs.py` → only a
  DFlash hidden-state numerics flag; no `VLLM_*SPEC*` switch exists.
* **Runtime mutation of K**: no assignment to `num_speculative_tokens` outside
  config construction (`rg -n "num_speculative_tokens\s*=" vllm/` → only model
  locals reading it). No endpoint, no RPC, no `collective_rpc` hook.

**Verdict**: the only runtime conditioning is the **batch-size schedule**
(`num_speculative_tokens_per_batch_size`, evaluated per scheduler step, K=0
allowed). Everything else — per-request opt-out, per-batch external control, env
toggles — is absent; changing `num_speculative_tokens` itself needs a restart.

---

## 5. NUMERICS / VALIDITY — why greedy MTP cannot change the served tokens

Defaults: `rejection_sample_method="standard"` and `draft_sample_method="greedy"`
(`vllm/config/speculative.py:606-613, 692-700`). Greedy drafting takes the
drafter's argmax (`speculator.py:626-659`, `sampled = greedy_argmax(logits)` when
no draft-logits cache is kept), so the draft distribution is one-hot and the
"probability ratio test" collapses to an equality test.

The verifier is a Triton kernel that, per request, walks the drafts, computes the
**target's global argmax** (across TP shards, `_compute_global_target_argmax`,
`rejection_sampler_utils.py:104-130`) and commits a draft only on equality:

`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:605, 633-651`
```python
    is_greedy = temp == 0.0
            ...
            if is_greedy:
                # Greedy sampling. Accept IFF draft matches target argmax.
                target_argmax = _compute_global_target_argmax(...)
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
```
and on rejection the emitted token is the target's argmax, not the draft:

`rejection_sampler_utils.py:770-772`
```python
                    tl.store(
                        sampled_ptr + req_idx * sampled_stride + i,
                        target_argmax if is_greedy and not accepted else draft_sampled,
                    )
```
plus the bonus token beyond the last accepted draft, which the target samples
itself (`num_sampled = accepted_length + 1`, and
`num_accepted = len(generated) - num_sampled`, `scheduler.py:2671-2673`).

Therefore at **temperature 0** every committed token is either a draft that *is*
the target argmax or the target argmax itself, at the same position and in the
same order — the emitted sequence equals the target-only greedy sequence by
construction, for any K, any MTP accept rate, and any rejection sampler setting
that does not fabricate acceptance (`"standard"` and `"block"` only change *how*
acceptance is decided; `"synthetic"` — `synthetic_acceptance_rates`, used only
when explicitly configured — is the one mode that accepts with a synthetic
probability and is **not** output-preserving; `"fly"` defers rejections,
`speculative.py:606-620`). `draft_temperature_scale` (default unset) and
`draft_lm_head_quantization` change only the drafts, hence only the accept rate
(`speculative.py:702-712`).

Caveats to state next to any measurement:
* the guarantee is *token-exactness at temp 0*, not bit-exactness of logits, and
  not exactness for `temperature > 0` in a degenerate sense — probabilistic
  rejection sampling preserves the target distribution
  (`draft_sample_method="probabilistic"`, `rejection_sampler.py` +
  `gumbel_sample`) but needs the 381 MB draft-logits cache (§1.6g);
* a different accept rate changes the verify batch *shape*, which the repo's own
  tests confirm can flip a near-tied greedy token across runs
  (`tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py:437-441`: "Not bit-exact: a
  different acceptance length changes the target's verify batch shapes, which can
  flip a near-tied greedy token") — so "same outputs" is expected to hold
  token-for-token except where the target's own compute is shape-sensitive; the
  acceptance test in that file tolerates 80 % exact match. Treat "identical
  output" as a *measurement* to be reported, not as a theorem for near-ties.

---

## 6. What to run first (evidence order)

1. Baseline with `--speculative-config '{"method":"mtp"}'` (K=1) and
   `--per-request-spec-decode-metrics summary`; scrape
   `vllm:spec_decode_num_drafts_total`, `…draft_tokens_total`,
   `…accepted_tokens_total`, `…verified_tokens_total`, plus the per-position
   counters, and read the `Engine 000: SpecDecoding metrics: …` line.
2. K=3 in the same shape, to price the "same layer applied 3×" warning
   (`mtp/config.py:100-104`).
3. Then the concurrency gate:
   `"num_speculative_tokens_per_batch_size":[[1,N-1,3],[N,128,0]]`, and confirm K
   really became 0 above N: `vllm:spec_decode_num_draft_tokens_total` stops
   growing while generated tokens keep growing, and
   `vllm:spec_decode_num_verified_tokens_total` follows it (no verify rows).
4. If `--monokernel` is present in the deployed command line, it must come out
   before any MTP run (§2.1 B1); check the log for
   `--monokernel (Qwen4-35B specialized decode) does not support:` to be sure.
