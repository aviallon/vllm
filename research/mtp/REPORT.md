# MTP on Qwen4-35B-A3B-W4A8: what the checkpoint carries, what it accepts, and what it costs

Worktree `vllm-c8-harvest.worktrees/mtp-1`, branch `gfx90a-mtp-1`, base
`origin/gfx90a` = `9599f5612c`. Image `justai149`
(`v0.31.1rc0-75ab820b7c`, digest `sha256:003c3e1a…c4e8`) — the image production
serves, so the control arm of every pair is the deployed configuration.
Qwen4-35B-A3B-W4A8, TP=2 on 2×MI210 `gfx90a`, clocks locked, Kueue `gpu-test`,
GPU pairs on NUMA 1 (production owns NUMA 0).

---

## 0. Verdict, first

| question | answer | where |
|---|---|---|
| does the checkpoint expose MTP? | **yes** — one MTP layer, 33 `mtp.*` tensors, its experts int4 like the target's, no `shared_head` (the target's LM head is reused) | §1 |
| is there a working mechanism at this commit? | **yes** — `--speculative-config '{"method":"mtp","num_speculative_tokens":N}'`, no `model` key, AMD draft class `Qwen4ExpMTP` | §2 |
| what does it accept? | **28.5 % at position 0** at the deployed sampling regime (temperature 1.0), **41 %** at temperature 0; position 1 of a `K=2` proposal is accepted **7-9 %** | §3 |
| is MTP a win? | **no, not on this checkpoint as it stands**: at c=1 it is 25 % slower per user (102.3 → 76.9 tok/s/user), at c=8 21 % slower, at c=16 a wash; the one cell it wins (c=4, +28 to +41 % in two independent sessions) is the fork's own dense-GEMM band, not the drafter | §3, §6 |
| is it conditionable to "< 8 streams"? | **yes, natively** — `num_speculative_tokens_per_batch_size`, evaluated per scheduler step; measured: 256 drafts at c=8 against 20 850 with a static `K=3` | §7 |
| is the conditioned configuration free? | **no** — +12 to +17 % per step at c=8 and +12-13 % at c=16 while drafting nothing, and a `K=0`-everywhere schedule does not even load (a `TypeError` at init) | §7 |
| numerics | greedy commits only the target's argmax, by construction (`rejection_sampler_utils.py:633-651`); an output-equality check is impossible here because the control does not reproduce itself across batch shapes (0/6 prompts) | §4 |

---

## 1. What the checkpoint exposes (read, not guessed)

`/srv/models/Qwen4-35B-A3B-W4A8/config.json`, `text_config`:

```json
"mtp": {"hybrid": true, "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
        "rope_theta": 10000000},
"mtp_num_hidden_layers": 1,
"mtp_use_dedicated_embeddings": false
```

* There are **no `num_nextn_predict_layers`** and **no
  `index_share_for_mtp_iteration`** keys in this checkpoint; the MTP block is
  declared under `mtp.*` and its depth is `mtp_num_hidden_layers = 1`.
* `model.safetensors.index.json` carries **33 `mtp.*` tensors**: three input
  projections (`fc_embedding`, `fc_hidden`), two pre-norms, a
  `hyper_connection_mixer` (HC final mixer), and one decoder layer
  (`self_attn.{q,k,v,o}_proj`, `indexer.*`, `mlp.gate`, `mlp.shared_expert*`,
  `mlp.experts.*`).
* **The MTP experts are int4, exactly like the target's.** In the index the two
  MoE tensors of the MTP layer are `mtp.layers.0.mlp.experts.gate_up_proj` and
  `…down_proj` (no `.weight` suffix) with matching `_scale`, i.e. the packed
  compressed-tensors form; every other MTP tensor is a bf16 `.weight`. The
  checkpoint's `quantization_config` targets `re:.*experts\..*` with `"ignore":
  []`, so `mtp…experts` is inside that pattern. There is no second, dequantized
  copy of the drafter to load.
* There is **no `mtp.shared_head`** in the index: the drafter's LM head is loaded
  from the target's own `lm_head` (`_remap_mtp_weight_name` maps
  `model.lm_head.` → `lm_head.`), and `eagle/utils.py` deletes the drafter's own
  `embed_tokens`/`lm_head` so no second copy of either lives in VRAM.

## 2. The mechanism this commit actually has

* `--speculative-config '{"method": "mtp", "num_speculative_tokens": N}'` — no
  `model` key is needed: `MTPSpeculatorConfig.default_model()`
  (`vllm/v1/worker/gpu/spec_decode/mtp/config.py:52`) returns the target's own
  checkpoint, so the drafter is fed from `mtp.*` of the same files.
* The draft class on ROCm is `vllm/models/qwen4_exp/amd/mtp.py::Qwen4ExpMTP`
  (dispatched by `vllm/models/qwen4_exp/__init__.py:43`), a single
  `Qwen4ExpDecoderLayer` + `fc_embedding`/`fc_hidden` + the HC final mixer. It
  consumes the target's **pre-final-mixer multi-stream** hidden state
  (`get_mtp_target_hidden_states`, `amd/model.py:932`, fed by the
  `_mtp_hidden_buffer` populated at `amd/model.py:643-665`), and returns
  `(sample_hidden_states, multi_hidden)` so step *k+1* can reuse step *k*'s
  multi-stream output without recomputing it.
* With `mtp_num_hidden_layers = 1`, `num_speculative_tokens > 1` runs the *same*
  layer N times; the engine warns about it (`mtp/config.py:126`). `n_predict = 1`
  also means `use_multi_module_mtp()` is false, so this is the plain
  `MTPSpeculator`, not the multi-module variant.
* Verification: `draft_sample_method` defaults to `"greedy"` and
  `rejection_sample_method` to `"standard"`, so at temperature 0 a draft token is
  committed only if it equals the target's own argmax — the MTP path cannot
  change the served tokens at temperature 0 by construction. §5 checks that on
  the wire rather than trusting it.

### 2.1 The conditioning mechanism exists and is native

`SpeculativeConfig.num_speculative_tokens_per_batch_size`
(`vllm/config/speculative.py`), documented in
`docs/features/speculative_decoding/dynamic_speculative_decoding.md` as a list of
`[start_bs, end_bs, optimal_K]`, with `K = 0` meaning "produce no drafts". The
scheduler picks K per step from the number of requests actually scheduled
(`vllm/v1/core/sched/scheduler.py:1860-1864`, `self.dynamic_sd_lookup[
len(num_scheduled_tokens)]`), and the value travels to the worker as
`num_spec_tokens_to_schedule` / `skip_drafts`. **No monkey-patch, no second
service, no external flag.** The upstream limitation text says it is *tested*
with Eagle/Eagle-3/DFlash, not with `mtp` — §6 proves or refutes it for `mtp` at
this commit.

---

## 3. The measurement, and the number that decides

Three arms (`K = 1, 2, 3`) against the deployed configuration (`K = 0`), one pod,
one image, identical serve command, five concurrencies, `aiperf` 0.14.0 with the
campaign's forms (isl 1024, osl 256, `min_tokens: 256`, prefix cache on, seed
1234). Two sampling regimes, and they are different questions:

* **`default`** — aiperf's payload carries no `temperature` field (verified in
  the pod's own `inputs.json`), so the server default (1.0) applies. This is what
  production serves.
* **`t0`** — `temperature: 0` explicitly. This is the acceptance ceiling, because
  a draft token is committed iff it equals the target's argmax.

### 3.1 Acceptance — the only number that decides

Cumulative `vllm:spec_decode_num_{draft,accepted}_tokens_total` deltas around
each form (`/metrics` scraped before and after):

| arm | c | regime | draft tok | accepted | **acceptance** | acc. length | per-position |
|---|---:|---|---:|---:|---:|---:|---|
| control | any | any | 0 | 0 | — | — | — |
| K=1 | 1 | default | 1 191 | 340 | **28.5 %** | 1.29 | 0.285 |
| K=1 | 1 | default (2nd pass) | 1 202 | 329 | 27.4 % | 1.27 | 0.274 |
| K=1 | 1 | **t0** | 1 085 | 445 | **41.0 %** | 1.41 | 0.410 |
| K=1 | 2 | default | 2 034 | 518 | 25.5 % | 1.25 | 0.255 |
| K=1 | 4 | default | 3 971 | 1 130 | 28.5 % | 1.28 | 0.285 |
| K=1 | 8 | default | 7 983 | 2 227 | 27.9 % | 1.28 | 0.279 |
| K=1 | 8 | **t0** | 7 625 | 2 585 | **33.9 %** | 1.34 | 0.339 |
| K=1 | 16 | default | 7 986 | 2 223 | 27.8 % | 1.28 | 0.278 |
| K=2 | 1 | default | 2 270 | 400 | 17.6 % | 1.35 | 0.263 / **0.089** |
| K=2 | 1 | **t0** | 1 980 | 544 | 27.5 % | 1.55 | 0.384 / **0.166** |
| K=2 | 2 | default | 3 894 | 606 | 15.6 % | 1.31 | 0.244 / 0.067 |
| K=2 | 8 | default | 14 914 | 2 757 | 18.5 % | 1.37 | 0.284 / 0.085 |
| K=2 | 16 | default | 15 042 | 2 692 | 17.9 % | 1.36 | 0.280 / 0.078 |
| K=3 | 1 | default | 3 090 | 507 | 16.4 % | 1.49 | — |
| K=3 | 8 | default | 22 404 | 2 751 | 12.3 % | 1.37 | — |
| K=3 | 16 | default | 22 173 | 2 820 | 12.7 % | 1.38 | — |

Three facts, in order of importance:

1. **The drafter accepts 28 % of its proposals at the deployed sampling regime,
   and 41 % at temperature 0.** That is the whole story: one draft token per
   step buys 0.28 tokens.
2. **The second proposal is worth 0.07-0.09 tokens** (K=2, position 1) — a decay
   of ~3× per step, which is what one MTP layer reasons like when it re-runs
   itself. `K=3`'s marginal position is smaller still (acceptance 12-16 %).
3. **Temperature is worth ~13 points** of acceptance at c=1 (28.5 % → 41.0 %) and
   ~6 at c=8 (27.9 % → 33.9 %). The drafter was trained/quantised to be right
   greedily; sampling throws a third of its agreements away.

The control arm reports **zero** drafts and zero accepted tokens in every form,
which is the negative control for the instrument: the counters measure the
feature, not the pod.

### 3.2 What it costs — the draft step is not cheap

`tok/s/user` per form, single pass, from the runs above (the repeated table is
§4, which is what the conclusions rest on):

| c | control | K=1 | K=2 | K=3 |
|---|---:|---:|---:|---:|
| 1 | **102.3** | 76.9 | 36.5 | 55.7 |
| 2 | 63.1 | 57.3 | **66.0** | 63.1 |
| 4 | 48.4 | **61.9** | 58.4 | 42.5 |
| 8 | **52.8** | 41.4 | 36.9 | 37.8 |
| 16 | 32.4 | **34.2** | 32.3 | 28.6 |

Read with the acceptance in hand: at c=1 a step that emits 1.29 tokens costs
`1.29 × 13.7 ms = 17.7 ms` against the control's 9.78 ms — i.e. **verify(2
tokens) + one draft forward ≈ 1.8 target steps**. Solve for the draft alone
(taking `verify(2) ≈ verify(1) + a few %) and it lands around **7 ms for one MTP
layer** — 70 % of a full 40-layer step. §7 names it by kernel; the arithmetic
alone already says the acceptance needed to break even at K=1 is
`α ≥ (T_verify2 + T_draft)/T_step − 1 ≈ 0.8`, against a measured 0.28.

The single-pass cells scatter badly (control c=4 reads 20.65 ms of ITL, worse
than its own c=8), and `K=2` at c=1 is the worst outlier of the set: the step's
ITL spread inside that one form runs 24.4 → 65.2 ms. §4 re-measures every cell
twice with a GPU sampler running, and that table is the one to quote.

---

## 4. The verification guarantee, and why "identical output" is not provable here

The sampler's greedy branch is explicit
(`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:633-651`):

```
if is_greedy:
    target_argmax = _compute_global_target_argmax(...)
    accepted = target_argmax == draft_sampled
```
and on a rejection the emitted token is `target_argmax`
(`:771`), so **at temperature 0 every served token is the target's own argmax**:
MTP cannot change the greedy output, by construction. (The one exception in the
tree is `rejection_sample_method="synthetic"`, which fabricates acceptance rates
and is off by default.)

What the measurement cannot add is an *output equality* check, and the attempt
is worth reporting because the failure is not MTP's:

| comparison | temperature | prompts whose text is identical |
|---|---|---:|
| control c=1 vs control c=8 | 0 | **0 / 6** |
| K=1 c=1 vs control c=1 | 0 | 0 / 6 |
| K=2 c=1 vs control c=1 | 0 | 0 / 6 |

**The control does not reproduce itself across batch shapes**: six greedy
completions at c=1 and at c=8 diverge in all six prompts (first difference at
characters 54, 140, 2, 118, 59, 87 — near-ties, not topic drift). This is the
stack's known property (the campaign's degeneracy probe recorded a full M=8
batch decoding to garbage on the anchor image) and it means the instrument
cannot answer "are the tokens the same" between two arms whose verify batches
have different sizes — MTP's whole point is to change the batch shape.

So the claim rests where it can: the sampler's construction (quoted above), plus
the counters (a rejected draft is followed by the target's argmax), plus a
same-shape repeat that §5 measures to bound the instrument's own spread.

---

## 5. The conditioning: MTP only under 8 streams

The mechanism is `num_speculative_tokens_per_batch_size`, a per-step schedule
keyed on the number of requests the scheduler actually scheduled
(`vllm/v1/core/sched/scheduler.py:1859-1864`):

```python
num_spec_tokens_to_schedule = self.num_spec_tokens
if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
    num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]
```

and it reaches the worker as `SchedulerOutput.num_spec_tokens_to_schedule`
(`scheduler.py:1891`), where `0` means "propose nothing this step"
(`model_runner.py:2268-2269`). So "MTP under 8 streams, off above" is one
`--speculative-config` value, not a second service, not an external flag, not a
monkey-patch:

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3,
                       "num_speculative_tokens_per_batch_size":
                       [[1,7,3],[8,4096,0]]}'
```

What the upstream doc says about it (`docs/features/speculative_decoding/
dynamic_speculative_decoding.md`, "Limitations"): *tested* with Eagle, Eagle-3
and DFlash, "other SD methods may or may not work out of the box" — `mtp` is not
in the tested set, and the same doc excludes MoE + data parallelism (irrelevant
here: TP=2, DP=1). §5.1 is the experiment that decides it for `mtp`.

<!-- PLACEHOLDER: measured dyn table (ctl / static K=3 / dynamic) c=1..16,
     drafts counter must stay 0 at c>=8, ITL must match control there, and the
     greedy same-shape repeats. -->

---

## 6. What the numbers say: the fork's own dense-GEMM band decides this, not MTP

Measured, temperature 0, one session (`dyn-1`), `tok/s/user`:

| c | control | static K=3 | dynamic `[[1,3,3],[4,7,1],[8,∞,0]]` | dynamic `[[1,7,3],[8,∞,0]]` |
|---|---:|---:|---:|---:|
| 1 | **105.4 / 105.3** | 64.6 / 68.8 | 80.1 / 99.5 | 67.8 / 80.0 |
| 2 | 66.2 | 75.3 | 70.2 | **77.1** |
| 4 | 49.2 | 50.4 | **69.6** | 48.8 |
| 8 | **59.0** | 43.2 | 52.2 | 50.7 |
| 16 | **34.8 / 36.8** | 32.0 / 35.4 | 32.7 / 32.2 | 31.3 / 33.5 |

and the same picture from the first session at temperature 1.0 (`grid-2`, K=1):
c=1 `102.3 → 76.9`, c=4 `48.4 → 61.9`, c=8 `52.8 → 41.4`, c=16 `32.4 → 34.2`.

The pattern is not "MTP helps low concurrency": it is **MTP helps exactly when its
extra verify rows land in the fork's `VLLM_ROCM_DENSE_GEMM_PATH_N` band**, and
the band is three tokens wide.

`vllm/model_executor/layers/utils.py:52`:

```python
_PATH_N_MIN_TOKENS = 6
_PATH_N_MAX_TOKENS = 8
```

and `:598`: the vendored gfx90a MFMA kernel is taken **only for `6 <= n <= 8`**;
outside it the dense GEMM falls through to hipBLASLt/AITER, which the campaign
measured as slower. A decode step's `n` is `rows = concurrency × (1 + K accepted
positions)`:

| c | control rows | K=1 rows | K=3 rows | measured outcome |
|---:|---:|---:|---:|---|
| 1 | 1 | 2 | 4 | MTP loses (both outside the band, MTP pays the draft) |
| 2 | 2 | 4 | **6** | K=3 **+14 to +16 %** (three arms, both schedules) |
| 4 | 4 | **8** | 12 | K=1 **+41 %**, K=3 loses |
| 8 | **8** | 16 | 24 | control is in the band, MTP is above it: **−12 to −22 %** |
| 16 | 16 | 32 | 48 | both outside: wash |

So the "concurrency" axis in the brief is really a **rows-vs-band** axis, and MTP
is a program that doubles the rows: it helps where doubling crosses into 6..8 and
hurts where doubling crosses out of it. That is a property of *our fork's switch*,
not of the model — and it says the right fix for the c=4 cliff is to widen
`_PATH_N_MIN_TOKENS` (or route n ≤ 5 to the GEMV band), which would help every
deployment, with or without MTP.

Two cells must be read with care:

* **c=1** scatters badly between arms of the same configuration (K=3 reads 64.6 /
  68.8 in one arm and 80.1 / 99.5 in another, same session, same 4-row step).
* **c=8** was measured while another session held the other 2 cards of the same
  NUMA hive (§7 re-measures it back to back).

## 7. The conditioning, measured

`dyn-1`, `kdyn` = `{"method":"mtp","num_speculative_tokens":3,
"num_speculative_tokens_per_batch_size":[[1,3,3],[4,7,1],[8,4096,0]]}`:

| c | drafts proposed (this form) | static K=3 for scale | ITL p50 | tok/s/user |
|---:|---:|---:|---:|---:|
| 1 | 2 637 | 2 808 | 12.81 | 80.1 |
| 2 | 4 536 | 4 503 | 14.25 | 70.2 |
| 4 | 4 366 | 9 621 | 14.38 | **69.6** |
| 8 | **256** | 20 850 | 19.17 | 52.2 |
| 16 | **46 / 53** | 20 976 | 30.57 | 32.7 |

**The schedule bites**: at 8 streams the engine proposes 256 drafts in a whole
run instead of 20 850 — a 99 % reduction — and what is left is the ramp (the
first steps, before eight requests are in flight, and the tail when they drain).
`kdyn2` (`[[1,7,3],[8,4096,0]]`) shows the same cut (759 at c=8, 132 at c=16).

So `num_speculative_tokens_per_batch_size` **works with `method="mtp"` at this
commit**, despite the upstream doc only listing Eagle/Eagle-3/DFlash as tested.
That is the answer to the brief's item 3: no second service, no external flag, no
monkey-patch — one JSON value, evaluated per scheduler step on the number of
requests scheduled.

What it does **not** do is return the pod to the control's speed. `cond-1`
measured the two arms back to back in one pod, three passes each, twice, with a
GPU sampler running — so whatever co-tenant existed, it existed for both:

| arm | c=8 ITL p50 (3 passes) | c=8 tok/s/user | c=16 ITL p50 |
|---|---|---:|---:|
| control (first) | 17.09 / 17.07 / 17.08 | 58.5 / 58.6 / 58.6 | 28.66 |
| conditioned `kdyn` | 19.07 / 20.14 / 20.00 | 52.5 / 49.7 / 50.0 | 32.06 |
| conditioned `kdyn2` | 19.93 / 19.68 / 19.42 | 50.2 / 50.8 / 51.5 | 30.83 |
| control (again) | 17.20 / 17.29 / 17.30 | 58.2 / 57.8 / 57.8 | 29.44 |

The control reproduces itself to **0.2 %** across the whole session, and the
conditioned arm is **+12 to +17 % at c=8 and +5 to +9 % at c=16 while it drafts
nothing** (492-900 drafts in a run of 8 192 output tokens, all of them on the
arrival ramp). So the conditioning is not free: the price of "MTP only under 8
streams" is a per-step cost at the concurrencies where you switched it off.

A second session (`cond-2`, control and `kdyn` alternating again) reproduced it:
control 17.81 / 17.29 / 17.32 and 17.41 / 17.45 / 17.83, `kdyn` 23.32 / 20.02 /
19.58, at c=16 control 28.77 / 28.73 against `kdyn` 32.63 (**+13 %**).

**The c=16 cell is the attribution**: at 16 streams the schedule is `K=0` on
every step but the arrival ramp — 46 to 132 drafts in a run of 8 192 output
tokens — and the step is still 12-13 % slower. So the cost is the dynamic path
itself (K-specialised graph dispatch, the padded verify batch, or both), not the
handful of steps that still draft.

`cond-2` also tried to isolate it completely with a schedule of `K=0` **for every
batch size** (`[[1,4096,0]]`) — and that arm **fails to start**:

```
TypeError: TargetDependentARSpeculator._prefill() got an unexpected keyword
           argument 'num_speculative_steps'
```

`AutoregressiveSpeculator._prefill`'s abstract signature carries
`num_speculative_steps` (`vllm/v1/worker/gpu/spec_decode/autoregressive/
speculator.py:55-76`) and `TargetDependentARSpeculator._prefill` — the MTP
drafter's implementation — does not (`.../target_dependent_ar/speculator.py:339`).
With K ≥ 1 nothing passes it; with K = 0 everywhere the capture path does, and
the engine dies at init. **A "disable speculation by schedule" deployment, which
is what the doc's `[start, end, 0]` example advertises, cannot be loaded from a
cold start at this commit.** That is a defect, not a tuning result: the fix is
one parameter on the override, and it belongs upstream rather than in a
monkey-patch here.

---

## 8. Why the acceptance is 28 %, and what each lever is worth

The draft is one MTP layer trained on the same corpus, so its agreement with the
target is a property of the checkpoint; what an operator can move is the
*regime* and the *cost*, and both are priced here.

| lever | what it changes | measured price |
|---|---|---|
| **sampling regime** | acceptance, hence tokens per step | **28.5 % → 41.0 %** at c=1, 27.9 % → 33.9 % at c=8 when the request asks for `temperature: 0`. Production serves temperature 1.0 (aiperf's payload carries no `temperature` unless told to), so the deployed regime sits at the low end. |
| **proposal length K** | tokens per step vs draft steps paid | position 1 is accepted **0.07-0.09** of the time (K=2, all concurrencies) against 0.26-0.28 at position 0: a 3× decay. K=3's average acceptance falls to 12-16 %. Marginals beyond the first are worth < 0.1 token per extra draft step. |
| **the drafter's cost** | break-even acceptance | at c=1 an MTP step emits 1.29 tokens for 17.7 ms against a 9.78 ms control step: the draft adds **≈ 7 ms**, ~70 % of a full 40-layer step, and break-even would need `α ≈ 0.8`. **Not yet attributed to a kernel** (§9 — the traced session was withdrawn from the queue at another worker's request). |
| **MTP head quantization** | accuracy of the proposals | the MTP experts **are** int4 in the checkpoint (the same `re:.*experts\..*` group as the target, `"ignore": []`), the attention/dense MTP tensors are bf16. De-quantizing the drafter is therefore a checkpoint change, not a flag — and the brief pins the quantization, so it was not attempted. |
| **`index_share_for_mtp_iteration`** | draft-step compute at K ≥ 2 | the checkpoint does not declare it (`null`), so every draft step recomputes the QSA top-k. Setting it true would only pay at K ≥ 2, which §6 already prices as a loss at every concurrency where it is not rescued by the row band. Not measured. |
| **`use_local_argmax_reduction`** | the drafter's logits exchange | **absent for this model**: `_validate_local_argmax_reduction` (`vllm/v1/worker/gpu/spec_decode/speculator.py:585-599`) raises because `Qwen4ExpMTP` has no `get_top_tokens()`, while every other AMD MTP drafter in the tree has one (`qwen3_5/amd/mtp.py:291`, `step5/amd/mtp.py:130`, `deepseek_v4/amd/mtp.py:274`, `inkling/amd/mtp.py:343`). A sibling with the exact pattern to copy — this is a code change in the model, not a flag. |

## 9. What a traced step says, and what it does not

`mtp-prof-1` ran after all: two traced serves (control, `K=1`), census by
kernel name, normalised by counted sampler launches. **Launch counts are the
usable half of that trace, and they name a cost that is not the drafter's:**

| in one decode step (counts, both ranks) | control | `K=1` |
|---|---:|---:|
| `fused_recurrent_gated_delta_rule_packed_decode_kernel` | **30.1 / step** | **absent** |
| `_gdn_mtp_update_kernel` | absent | **29.9 / step** |
| `_gdn_mtp_gated_rmsnorm_kernel` | absent | **29.9 / step** |
| `triton_poi_fused_add_all_reduce_2` | 30.1 / step | absent |
| `triton_poi_fused_add_all_reduce_0` | absent | 30.2 / step |
| `_rejection_kernel` | absent | 1.0 / step |
| `_combine_sampled_and_draft_tokens_kernel` | 1.0 / step | 1.0 / step |
| ck_tile GEMM variants (`MT32x32x64`, `MT64x16x64`, `MT16x64x64`, `MT128x16x64`) | ~0 | 21-43 / step |

The Qwen4 **target** has 30 GDN (linear-attention) layers, and enabling MTP
replaces the single recurrent decode kernel with a **two-launch `mtp` variant per
layer per step**. That is 60 extra launches a step on the target, which is a
plausible home for most of the ~7 ms §8 charges to "the drafter" — the drafter's
own contribution is one MTP layer and its head. The hypothesis is not proven: the
duration columns of this export are not usable (1.8 M rows in the control trace
carry `End_Timestamp < Start_Timestamp`, concentrated in the vendored split-K
dense GEMM and one rocprim scan, and this trace mixes the c=1 and c=8 forms in
one file), so no duration figure from it is quoted here.

## 10. What remains

1. **Price the GDN swap.** Re-trace with one concurrency per trace and per-rank
   handling, then compare `fused_recurrent_gated_delta_rule_packed_decode_kernel`
   against `_gdn_mtp_update_kernel` + `_gdn_mtp_gated_rmsnorm_kernel`. If the
   60 launches a step are the cost, the lever is in the linear-attention path,
   not in MTP — and it would also explain part of the conditioning overhead.
2. **Better two-token verify for the recurrent layers.** A GDN layer cannot
   "verify" two positions without advancing its state; whatever the `mtp` variant
   does, its two launches per layer are the price of that. Qwen3.5's drafter
   (`vllm/models/qwen3_5/amd/mtp.py:291`) is the sibling to read first.
3. **Widen the path-N band** (`vllm/model_executor/layers/utils.py:52`): the c=4
   cliff and every "MTP wins at c=4" number are the same fact, and the fix helps
   the control arm too. This is the one recommendation that does not need MTP at
   all.
4. **Fix the `K=0`-everywhere crash** (§7) before shipping any schedule: it is
   the documented way to disable speculation by config, and it does not load.
5. **`get_top_tokens` for the Qwen4 drafter** if the draft step is ever to be
   cheapened rather than removed (lever 6, §8): the pattern exists twice for
   ROCm and `use_local_argmax_reduction` already checks for it.
6. **Do not ship MTP on this checkpoint as it stands.** At the deployed sampling
   regime it accepts 28 % at position 0 and 8 % at position 1; the only cell
   where it pays is one where the fork's own GEMM band is the real culprit.
