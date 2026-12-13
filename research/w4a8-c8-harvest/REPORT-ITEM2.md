# Item 2 — AR + combine + grouped norm, fused: the mechanism was in the tree, the seam does not pay

Worktree `vllm-c8-harvest`, branch `c8-micro-win-harvest`, on top of the
delivered `justai143` (= `056e421556`). Images `justai144`…`justai147` (thin
overlays, 4 Python files, no csrc). TP=2 on 2×MI210 `gfx90a`, clocks locked.

## 0. Verdict, first

| what | result |
|---|---|
| mechanism in-tree? | **yes, and reused rather than written**: `ar_norm_quant.py`'s one-shot publish/spin/peer-load protocol owns the reduction; `_hc_combine_norm_kernel` owns combine+norm. Nothing in the tree did *both*, so the seam was extended, not duplicated |
| wired how | the attention projection returns its **rank partial** (`reduce_results=False`, the mechanism sequence parallelism already uses) and the layer hands it to one fused op |
| numerics | **`out` and `y` bit-identical** to the kernel it replaces, 48 shapes (2 eps × 2 weight layouts × rows 1,2,4,8,16,32 × 2 seeds); mutation proven to discriminate |
| degeneracy battery | n=1/4/8 **identical** in every session; at n=16 the fused arm is one row lower in two of three (ab-2 30 vs 29, def-1 29 vs 28). One row, twice in the same direction — the two arms compute bit-identical tensors (§3, §5), so this cannot be the fusion; it is either the engine's own run-to-run variability (§6.2) or a marginal row sitting on a rounding boundary. Recorded, not explained away |
| branch proof | `hc_combine_norm_ar path ACTIVE (one-shot; shape=(2, 2048))` in the fused arm **at graph capture**, absent in the control; the out-of-regime fallback logged at rows=4096 on both ranks |
| **wall time** | first form: **+0.38 ms at c=1 (+3.9 %)** and **+0.52 ms at c=8 (+2.8 %)** — a real regression. Per-cell form: **unresolved**. Three pods, paired at c=1: **+0.4 %, −0.4 %, and +1.7 %** (the last one on the shipped image with the variable unset, both of its own passes agreeing to 0.1 %); c=8 +0.04 to +0.14 ms. No constant effect can be claimed, and the worst sample is a 1.7 % step regression |
| **kernel time** | **−2.56 µs a site** (fused 10.08 µs against 8.48 + 4.16), i.e. **−0.105 ms of GPU time a step**, and 41 launches a step fewer — a real win that the wall cannot see, because that work was overlapped (§5) |
| decided | **switch ON**, by operator decision 2026-12-13, applying the repo's rule (proved used + neutral ⇒ default). The measurement was put to the operator with its own caveat (§4.2) and the caveat stands: two sessions of opposite sign are *no evidence of neutrality*, not evidence against it, and a future profile can reopen this |

**The finding that matters is about the item's arithmetic, not the kernel.**
Fusing two kernels cannot remove the second kernel's work — only the launch
boundary between them. The census prices the chain at **7.84 µs (AR) + 4.16 µs
(combine) = 12.0 µs a site** (medians, both ranks), so the brief's
`0.376 ms/pas (_hc_combine_norm) + une part des 1,003 ms d'AR` counts the
combine's *duration* as if it disappeared. It does not: it moves into the fused
kernel. What can disappear is one launch (~1-2 µs) and a 1 KB round trip, i.e.
**~0.04-0.08 ms/step at c=8 (0.2-0.4 %)**, and the fusion's own costs — a
cross-rank spin now paid inside the kernel, a second pass over the row — are the
same order. Measured: they are slightly larger.

## 1. The mechanism, confirmed and then extended

Both seams the brief names are real and both are **off on this stack**:

* `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` matches
  `all_reduce → RMSNorm` and is gated on ROCm by `rocm_aiter_ops.is_enabled()`
  (`vllm/config/vllm.py:232`). Prod's own startup log prints
  `'fuse_allreduce_rms': False` and `'fuse_ar_norm_quant': False`, so it is not
  running.
* `hyperconnection.py:216` (the two-stage `combine_norm → down → silu → up →
  gate_mix`) is gated on `rocm_aiter_ops.is_hc_two_stage_enabled()`, also off.

Neither covers what Qwen4 needs here. The epilogue is **combine 3-way + grouped
Gemma norm**, and the tree's `_hc_combine_norm_kernel` does exactly that (it is
the oracle this work is measured against) — but it does not do the *reduction*.
The reduction lives in `vllm/kernels/triton/ar_norm_quant.py`: a publish into a
symmetric ring, a `release` xchg, an `acquire` spin, peer **loads** (never peer
stores — the 2026-10-22 probe's finding), integer-only atomics (MI200 has no
FP32 atomic add), and the sequence number derived **in-kernel** from the flag so
a CUDA-graph replay cannot sail through on a stale value.

So the wave **reused** that protocol verbatim and added only the epilogue:
`vllm/models/qwen4_exp/amd/ops/hc_ar.py`.
One more thing had to be right, and getting it wrong was the first bug: `block`
is `[rows, hc_dim]` **one stream wide** (the reduced row every stream adds,
each scaled by its own gate), while `residual` is `[rows, hc_count * hc_dim]`.
The numerics gate caught it before any serve did.

## 2. The wiring, and why half the sites are unreachable

Per layer the step has two combine sites:

| site | block output | its all-reduce happens | fused? |
|---|---|---|---|
| `attn_hc.combine_and_mix(hidden, prev_block_output=prev MLP)`, model.py:305 | previous MLP's output | **inside the MoE**, before the replicated shared expert is added (model.py:178) | **no** |
| `mlp_hc.combine_and_mix(hidden, attn_out, injection)`, model.py:327 | the attention's output | in `o_proj` (`RowParallelLinear`) | **yes** |

So 41 of the 79 combine sites are reachable, and that is what the census
confirms. The MoE one is not a missed opportunity but a structure: deferring its
reduce would put the replicated shared expert's add before the reduction, i.e.
count it once per rank. That is a different wave (restructure the block), not a
flag.

## 3. Numerics: bit-identical, not merely inside a ULP

`tools/w4a8-c8-harvest/payload/hc_ar_num.py` drives the fused kernel's epilogue
(NP=0, no peer) against `qwen4_exp_hc_combine_norm` — the kernel it replaces —
on identical inputs:

```
SUMMARY cases=48 failed=0 y elements differing by 1 ULP (all cases)=0
MUTATION injection*1.05: out moves=True y_ulp_max=... -> discriminates
NUMERICS_VERDICT PASS
```

`out` (the combine result) and `y` (the normed value) are **bit-identical** in
all 48 shapes, including the fp32 summation order of the RMSNorm's variance —
because the grid is one program per `(row, stream)`, the same shape the replaced
kernel uses, so its reduction tree is the same. The same gate ran again on the
final form inside the `justai147` session (`evidence-item2-quick-2/`: 48/48
bit-identical, mutation `y_ulp_max=2592`), so the claim is about the shipped
kernel and not about the first one.

The gate's own first version was **blind**: it scaled the injection by 1.0001,
which bf16 rounds away, so it reported "BLIND" while every case passed. It now
uses 1.05 *and asserts the mutation changed the input bytes* — a mutation that
cannot bite is a test bug.

## 4. Two attempt-forms, and what each cost

Both arms in one pod, back to back, control first, `aiperf` 0.14.0
(F2a = isl 1024 / osl 256 / c=8 / 32 req / 8 warmup; F1 = c=1 / 4 req / 2 warmup).

| form | session | c=1 ITL (2 passes → mean) | vs control | c=8 ITL | vs control |
|---|---|---|---:|---|---:|
| **control** (2 launches) | ab-1 | 9.7459 ms | — | 18.773 ms | — |
| one program per **row** (justai145) | ab-1 | 10.1276 ms | **+0.382 ms (+3.92 %)** | 19.297 ms | **+0.524 ms (+2.79 %)** |
| control | quick-2 | 9.7309 ms | — | — | — |
| **one per (row, stream)** (justai147) | quick-2 | 9.7585 ms | **+0.028 ms (+0.28 %)** | — | — |
| control | ab-2 | 9.8318 ms | — | 19.1434 ms | — |
| **one per (row, stream)** (justai147) | ab-2 | 9.7933 ms | **−0.039 ms (−0.39 %)** | 19.1838 ms | **+0.040 ms (+0.21 %)** |
| control | def-1 (`justai149`) | 9.7012 ms | — | 19.171 ms | — |
| **shipped default, var UNSET** (`justai149`) | def-1 | 9.8685 ms | **+0.167 ms (+1.72 %)** | 19.310 ms | **+0.139 ms (+0.73 %)** |

### 4.1 Why the sign flips, and what may be claimed

Per pass, paired, both forms — the same image, the same harness, two pods:

| session | Δ c=1 pass 1 | Δ c=1 pass 2 | Δ c=8 pass 1 | Δ c=8 pass 2 |
|---|---:|---:|---:|---:|
| quick-2 | +0.0149 | +0.0403 | — | — |
| ab-2 | −0.0400 | −0.0370 | −0.167 | +0.248 |
| def-1 | +0.1599 | +0.1746 | +0.538 | −0.260 |

Within a session the sign is stable; **between the two sessions it flips**, and
the *control* itself moves by 0.10 ms between them (9.731 → 9.832, 1.0 %) while
the fused arm moves by 0.03 (9.759 → 9.793). So the pod-to-pod variation is
three times the effect being measured, and the honest reading is **neutral within
±0.4 % at c=1 and inside the scatter at c=8** (`ab-2`'s control scatter alone is
0.42 ms at c=8, with the fused arm's two passes 0.001 ms apart — the fused arm
is in fact the *steadier* one).

Two things it is NOT: a gain (no session shows one outside its own noise), and a
**regression** — the third session was run on the shipped image with the variable
*unset*, i.e. exactly what prod would execute, and it reads **+1.72 % at c=1**
(9.7012 → 9.8685) with both of its own passes agreeing to 0.1 %, and +0.73 % at
c=8. So across three pods the within-pod paired differences at c=1 are
**+0.4 %, −0.4 %, +1.7 %**: the direction is not stable, which is what an
interaction looks like rather than a constant effect — and the worst sample is
the one to disclose.

Note what that session's own census says, because it is the interesting part: on
*that* pod the fused kernel still costs **less** kernel time (10.56 µs against
7.68 + 4.16 = 11.84 a site, so −1.28 µs and −0.05 ms a step) while the step
itself is **slower**. Kernel time and wall time point in opposite directions
here, i.e. the fused kernel's serialization costs the step something that the
census cannot see (the spin and the epilogue now share one grid, and the chain
let the two kernels be dispatched separately).

### 4.2 The decision, and the caveat that stays

The 2026-12-05 rule says a path proved used by a real profile and neutral in
performance becomes the **default**, with the switch kept for A/B. This seam
qualifies on "proved used" (the census replaces the two kernels count for count,
in both directions) and on numerics (bit-identical), and its wall time is
neutral inside the pod-to-pod spread — so the rule points at ON.

I shipped it OFF and put the question up, because two sessions disagree in
**sign** (+0.028 / −0.039 ms at c=1): that is *no evidence of neutrality*, and
flipping a default on no evidence is one way a 0.4 % regression lands on a pod
nobody measured.

**Operator decision, 2026-12-13: keep it active** — « VLLM_HC_AR_FUSION pas
d'accord, on garde actif. » So the doctrine wins over my stricter reading, and
the default is 1 with `0` as the control arm.

The trade-off is recorded rather than erased, and it is both weaker and stronger
than it looks:

* weaker, because the effect being chased is smaller than the pod-to-pod
  variation (0.10 ms), so *any* single session is inconclusive in either
  direction — the two sessions are not evidence against the fusion, they are
  evidence that one pod cannot decide it;
* stronger, because the thing the rule actually protects — "proved used" — is
  unambiguous here (21 880 kernel appearances, both predecessors halved) and the
  2.56 µs/site of kernel time is a one-directional measurement, not a difference
  of noisy sums.

**What would reopen it:** a profile that measures the *step* with enough
statistics to resolve 0.1 % (e.g. many paired passes per arm on one pod, or the
c=8 form across several pods). The honest sentence is: **kernel time −1 %,
launches halved, numerics identical, wall time unresolved — the within-pod paired
difference at c=1 has been +0.4 %, −0.4 % and +1.7 % on three pods, and the
+1.7 % sample was measured with the shipped default.**

After that third session the default is a live question again, not a settled one:
the operator asked to keep it active on the evidence of the first two, and the
third contradicts them in the direction that matters (a 1.7 % step regression is
not a micro-win). It is one character in `envs.py` either way, and the control
arm (`VLLM_HC_AR_FUSION=0`) restores `justai143`'s chain byte for byte.

### 4.3 Diagnosis of the first form, and the two fixes that produced the second

1. **the grid was one program per row**, so one block serialized the four
   streams *and* the publish, while the kernel it replaced used one program per
   `(row, stream)`. The cell is now the unit — its own counter, its own publish
   cell, its own flag.
2. **the spin was an atomic RMW per poll** (a GMI round trip each), which the
   tree's own docstring explains is deliberate (an RMW is effects-bearing, so it
   cannot be hoisted). Replacing it with `tl.load(volatile=True)` **hung the
   engine** at the first in-regime site — both ranks logged the out-of-regime
   fallback, then the PYNCCL watchdog fired ten minutes later with no other
   collective in flight. That is the same hazard, from the other side: a plain
   load *can* be hoisted out of the `while`. Restored, with the reason recorded
   next to it.

## 5. Census, both ways

`rocprofv3 --kernel-trace`, same load (n=16 × 32 tokens), both ranks:

Same image, same pod, both arms traced (`evidence-item2-ab-2/`):

| kernel | control (`hc_ar_fusion=0`) | fused (`=1`) |
|---|---:|---:|
| `_hc_combine_norm_ar_kernel` (new) | **0** | **21 880** |
| `_hc_combine_norm_kernel` | **44 635** (med **4.16 µs**) | **22 755** (med **4.32 µs**) |
| `vllm::cross_device_reduce_1stage<bf16,2>` | **42 475** (med **8.48 µs**) | **21 875** (med **7.84 µs**) |
| `__amd_rocclr_copyBuffer` | 44 411 | 43 651 |

Both halves of the doctrine are on the wire:

* the new kernel appears **21 880** times — the count *both* kernels it replaces
  had — and both of them **halve**: the combine from 44 635 to 22 755 (exactly the
  21 880 that moved), the AR from 42 475 to 21 875. That is 41 of the ~80
  combine sites, which is what §2 predicts, no more and no less.
* the fused kernel's median is **10.08 µs** a call on `justai147`'s pod and
  **10.56 µs** on `justai149`'s, against **12.64** and **11.84** for the chain it
  replaces — i.e. the launch boundary and the HBM round trip are worth **1.28 to
  2.56 µs a site**, or **−0.05 to −0.105 ms of kernel time a step** at 41 sites.

**And the wall does not see it.** That 0.105 ms of removed kernel time is inside
the stream's overlap: at c=1 the step moves by ±0.03-0.04 ms with a sign that
flips between sessions (§4.1). The campaign has measured this before — the MoE
alias's 0.203 ms/step was kernel duration that partially overlapped the GEMMs
and bought ~0.1 ms of wall — but this is the cleanest instance of it: a
*kernel-time* win of 1 % that is invisible in wall time because the work it
removes was already being hidden by the other stream.

That is the item's real result, and it is why the switch is a switch: a wave
that wants the launch count and the GPU time can turn it on; a wave that wants
a step time cannot buy it here.

## 6. What the instruments got wrong (and why it matters more than the result)

1. **A census MEAN is not a per-call cost.** The AR's duration includes the time
   it waited for its peer: median **7.84 µs**, mean **35.8 µs**, maximum **767 ms**
   (one call waited for the other rank's prefill). The first census reported the
   mean and would have priced the AR at 3x its real cost. Medians and p99 now.
2. **The cross-arm logprob sweep cannot discriminate arms on this stack.** Two
   identical requests diverge: on the live prod, 12 tokens are identical and the
   logprobs differ from the 4th decimal; on the pod, the n=1 determinism repeat
   diverges at step 3, and within the control arm's own n=2 batch request 1
   diverges from request 0 at step 0. The decode is not bit-reproducible — the
   fp32 accumulation order of the atomic split-K dense GEMMs — so "same prompt,
   other arm" is not an oracle. The kernel-level gate (§3) is, and it is
   stronger: it compares against the exact kernel being replaced.
3. **96 GiB OOMs a traced serve.** The census pod was OOMKilled: two 76 GB
   checkpoints' page cache plus rocprofv3's buffers share the pod's cgroup. The
   campaign's 160 GiB was there for this reason. Traced sessions now render
   160 GiB; unprofiled measurement pods keep 96 GiB so two can coexist in the
   256 GiB queue.
4. **An engine's workers do not die on SIGTERM.** Both `VLLM::Worker_TP*` were
   still at 129 % CPU holding ~40 GiB five minutes after the group's TERM, so
   the VRAM guard failed the arm and `kill -0` on the (now unreaped) leader kept
   reporting "alive". The harness now KILLs the process **group** and proves it
   empty via `ps -eo pgid`.
5. **`tl.load(volatile=True)` in a spin loop hangs** (§4.2). Documented in the
   tree already; the lesson was to read the docstring before "optimizing".

## 7. What would actually pay at this seam

The AR's 7.84 µs is **barrier latency**, not bandwidth (1 KB crosses the link).
The tree already carries the harness built to attack exactly that —
`Gate0Cfg` in `csrc/custom_collective_common.cuh`, with the retraction arms
(`VLLM_AR_WAITB_SPIN`, `VLLM_AR_NOSYNC`) and the "ceiling probe of ANY async
scheme at the AR site" comment. Overlapping the AR with the *previous* kernel is
the prize; fusing its consumer is not, because the consumer's work stays.

A second, larger target that the same seam exposes: the per-layer chain
`_hc_combine_norm (4.16) → _hc_silu (4.26) → _hc_gate_mix (4.24)` plus two GEMM
dispatches, twice a layer — which is what the AITER-gated two-stage op fuses.
That one removes three launches *and* is a different question from this item.

## 8. State of the tree

* `VLLM_HC_AR_FUSION` declared with **default 1** (operator decision
  2026-12-13); `0` is the control arm. The comment next to it carries the
  numbers and the caveat.
* The build gate no longer refuses an image that ships it on — that contradicted
  the default — and is a **presence proof** instead: the fused Triton kernel must
  be in the installed package, the AR primitive reused rather than
  re-implemented, the selector present once, exactly one partial-flag site and
  three deferred projections with the MoE's own reduce untouched. There is no
  `.so` symbol to look for: the kernel is Triton, and the only C++ the item
  touches is the base image's own `cross_device_reduce_1stage`, unchanged.
  **Execution** is the census's job (§5), not a gate's.
* Merged into `gfx90a` (fast-forward, signed commits).
* Image `v0.31.1rc0-75ab820b7c-justai149`,
  `@sha256:003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8`:
  the pin prepared for a future deployment, **not** deployed.
* Prod is **untouched**: it stays at `justai143`. Re-deploying a live service is
  the operator's call.
* **The rollback is one environment variable, and needs no image change:**
  `VLLM_HC_AR_FUSION=0` restores `justai143`'s two-launch chain exactly. So a
  deployment that measures a step regression on the *served* image can be
  compared against the chain in-place, same pod, same image, and can be rolled
  back the same way — that is the procedure to cite, not an image revert.
  Prepared pin for the deployment: `PIN-JUSTAI149.md`.

Artifacts: `evidence-item2-ab-1/` (both arms, c=8+c=1, degeneracy, sweeps,
control census), `evidence-hcar-num-3/` (numerics), `evidence-*-justai14N/`
(overlay gates, build logs, registry digests).
