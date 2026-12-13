# REBASE-CHECKPOINT-RECON — vLLM Qwen4 prod-test path (2026-12-08 recon)

Read-only recon. Repo: `~/Programing/Pro/vllm-meta/vllm-qwen4` (fork `aviallon/vllm`,
worktree on branch `gfx90a-qwen4`; all fork-branch claims are `git show`/`git ls-tree`
on `gfx90a-rebase-2026-12-01` unless stated). Web claims carry URLs.

---

## Q1 — THE REBASE QUESTION

### Q1.1 — `qwen4_exp` is UPSTREAM code, not fork-only

`git ls-tree -r --name-only upstream/main | grep -i qwen4` → **70 qwen4 files on
upstream main** (local ref `08c86d2733`, 2026-12-01), including every file of the
fork's `vllm/models/qwen4_exp/` (58 files) **plus** files the fork lacks
(`amd/qsa_indexer.py`, `amd/ops/sequence_parallel.py`, `tests/models/qwen4_exp/test_mega_moe.py`,
`test_tpsp.py`, `csrc/qwen4_exp/*.cu`).

Origin: upstream PR **#53896 "[Model] Support Qwen3.8-Flash-Next"** (2026-08-31,
`e126687a9a`), with continued upstream commits through Sept 2026 (#54513, #54517,
#54687, #54722, #54882…). First upstream tag containing it: **v0.29.0rc1**
(`git describe --contains e126687a9a` → `v0.29.0rc1~45`).

**Zero campaign commits touch it**: `git log fe4df3df0e..gfx90a-rebase-2026-12-01 -- vllm/models/qwen4_exp/`
is empty. The fork's qwen4_exp is an unmodified snapshot of the Oct-12 upstream base.

Why `main` has zero qwen4 files: the fork's local `main` is **stale** — it sits at
`980796cd07` dated **2026-06-08** (`git describe main` = `v0.13.0rc1-5261-g980796cd07`),
pre-dating Qwen4-Exp entirely. The merge-base of `gfx90a-rebase-2026-12-01` and
`main` is `980796cd07` itself (main is an ancestor), but the rebase branch is
**not based on main** — it is based on upstream nightly `fe4df3df0e` (2026-10-12),
the same base AGENTS.md records for the deployed overlay
(`nightly-rocm100-fe4df3df0`). `main` is simply an old, unused fork branch.

### Q1.2 — Versions

- **Qwen4-Exp module support** (Qwen3.8-Flash-Next family, `Qwen4ExpForCausalLM` /
  `Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP`): first released upstream in
  **v0.29.0rc1** (PR #53896, 2026-08-31). Registered in
  `vllm/model_executor/models/registry.py:112-114, 598-600, 694` on the fork branch.
- **Qwen4-35B-A3B itself** is a *different, newer* architecture: its HF config
  declares `"architectures": ["Qwen4MoeForConditionalGeneration"]`,
  `"model_type": "qwen4_moe"` (see Q2). Upstream PR **#71659 "[Model] Add Qwen4 MoE"
  (merged 2026-12-03)** adds it, mapping
  `"Qwen4MoeForConditionalGeneration"` → `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration`
  (verified on live upstream main:
  https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/registry.py
  lines 651-653). This mapping exists on **neither** the fork branch **nor** the local
  upstream ref (2026-12-01) — it landed after both.
  Inference: #71659 merged 12-03, v0.34.0 was released 2026-11-16, so Qwen4-MoE
  support first ships in **v0.35.0** (released 2026-12-08; releases API:
  https://api.github.com/repos/vllm-project/vllm/releases — v0.35.0 2026-12-08,
  v0.34.0 2026-11-16). The operator's "0.34.0 ou master à jour" ≈ right era, but
  **Qwen4-35B-A3B specifically needs ≥ #71659 ⇒ v0.35.0**, not v0.34.0.
- Dependency ride-along: **#71824 "[CI] Bump Transformers version to 5.26.0"
  (2026-12-04)**. The fork branch pins `transformers >= 5.16.1, < 5.20.0`
  (`requirements/common.txt`), while the Qwen4-35B-A3B config declares
  `transformers_version: 5.26.0.dev0` — the checkpoint's config is not parseable
  by the fork's pinned transformers generation.

### Q1.3 — Divergence and rebase risk

- The fork's qwen4_exp **tracks but lags** upstream: `git diff --stat upstream/main
  gfx90a-rebase-2026-12-01 -- vllm/models/qwen4_exp/` → 38 files changed,
  **+1,253 / −6,284** — the fork copy is the older, smaller snapshot; upstream added
  ~6.3k lines between Oct 12 and Dec 1 (QSA indexer split, sequence parallel,
  mega-moe tests). No fork-local divergence (0 campaign commits).
- Drift to rebase onto current master: **3,731 upstream commits** between the fork
  base (`fe4df3df0e`, 2026-10-12) and the local upstream ref (2026-12-01) alone —
  live main is even further (v0.35.0+). Campaign state to replay: **163 commits**
  (`git rev-list --count upstream/main..gfx90a-rebase-2026-12-01` = 163) — the
  dsv41 engram/mHC/megakernel merges, gfx90a custom all-reduce, int8 W8A8 fused MoE,
  ROCm barriers, etc. This is a full fork-replay problem (see skill
  `replaying-a-fork-onto-upstream-in-clusters`): 163 commits over ~4k upstream commits,
  with conflicts concentrated exactly in `vllm/models/qwen4_exp/` (upstream rewrote
  ~6k lines there) and the quantization stack.
- ⚠ Unverified even after rebase: the qwen4_exp **AMD path on gfx90a**. Upstream ROCm
  tuning work targets newer parts (e.g. PR #72659 "Tune Qwen4 sparse GQA tile width on
  gfx1100"); no evidence found that Qwen4 QSA/hyper-connection/MTP run correctly on
  CDNA2/gfx90a. Serving is also multimodal (vision_config present, see Q2).

### Q1.4 — VERDICT

**The rebase instinct is partly right, but not for the reason stated.**

1. **The fork ALREADY has working Qwen4-Exp support on its current base** —
   `qwen4_exp` is upstream code (since v0.29.0rc1), present unmodified in
   `gfx90a-rebase-2026-12-01` with a registered AMD path. It is NOT fork-only, so a
   rebase cannot "lose our custom Qwen4 support" — there is none to lose. The Qwen4-Exp
   model family (Qwen3.8-Flash-Next et al.) can be served **today** on this branch,
   subject only to the gfx90a-runtime question above.
2. **But the official Qwen4-35B-A3B checkpoint is NOT servable on this branch**: it
   declares `Qwen4MoeForConditionalGeneration`/`qwen4_moe`, an architecture upstream
   only added 2026-12-03 (#71659) with transformers 5.26 (#71824), both after the
   fork's Oct-12 base. Options, cheapest first:
   - **Cherry-pick/port #71659 + the qwen4_moe config mapping + transformers 5.26 bump
     onto `gfx90a-rebase-2026-12-01`** — moderate risk: #71659 builds on the 70-file
     December qwen4_exp, so expect conflicts in `vllm/models/qwen4_exp/` and a
     transformers bump that touches the whole stack;
   - **Full replay onto upstream v0.35.0/master** — 163 campaign commits over ~4k+
     upstream commits; correct long-term (keeps dsv41 work on the mandated
     `gfx90a` consolidation path) but the largest effort;
   - **Use a Qwen4-Exp-family checkpoint the branch already supports** (e.g.
     Qwen3.8-Flash-Next) — zero rebase, but it is not Qwen4-35B-A3B.
3. Whichever path: gfx90a execution of the Qwen4 AMD path (QSA indexer, hyper-connection,
   MTP) is **unproven** and must be smoke-tested before any perf claim.

---

## Q2 — WEIGHTS SOURCE

Fetched live 2026-12-08:

- **Repo id**: `Qwen/Qwen4-35B-A3B` — https://huggingface.co/Qwen/Qwen4-35B-A3B
- **Format**: BF16 safetensors — `"dtype": "bfloat16"` in text_config;
  config: https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json
- **Size / shards**: **33 safetensors shards, 113.6 GB total**
  (HF API `?blobs=true`, sum of sibling sizes; index: `model.safetensors.index.json`).
- **Shape**: 40 layers (3 linear_attention : 1 full_attention, `full_attention_interval: 4`),
  hidden 2048, MoE intermediate 512, **256 experts, top-8**, vocab 248,320,
  max_position_embeddings 1,048,576; `hc_count: 4`, `indexer_budget: 2048`
  (hyper-connection + sparse indexer = the Qwen4-Exp feature set).
  **Multimodal**: `pipeline_tag: image-text-to-text`, `vision_config` present,
  `"language_model_only": false` — text-only serving needs the flag or vision path.
- **Quantization state**: **`quantization_config` is ABSENT** — the checkpoint is raw
  BF16. The operator's "probablement le quantifier nous-même" is **confirmed**: an
  offline quant pass (or the online framework, see Q3) is required for any int4/int8
  target. Note an official **FP8 variant exists** (`Qwen4-35B-A3B-FP8`, referenced by
  upstream issue https://github.com/vllm-project/vllm/issues/72714) — but FP8 is
  excluded on gfx90a by the operator's 2026-12-02 decision (no FP8 unit; INT8 ceiling).
- **Download behavior**: `hf download Qwen/Qwen4-35B-A3B --local-dir <dir>` — the HF
  hub client downloads shard-by-shard and is **resumable** (per-file etag/range resume).
  ⚠ `--local-dir /srv/models` would scatter 33+ files **flat into /srv/models**;
  use `--local-dir /srv/models/Qwen4-35B-A3B` instead (repo convention: subdir per
  model under `/srv/models`).
- **Space (measured on aragorn, 2026-12-08)**: `/srv/models` = 1.4 TB, **284 GB
  available** (80 % used) → 113.6 GB fits with ~170 GB headroom. Caveat from AGENTS.md:
  nvme1 has the standing AER zero-write fault; treat the download as re-downloadable
  and checksum-verify before serving.

---

## Q3 — ONLINE REQUANT (DS4.1 pattern)

Mechanism lives in the fork branch at
`vllm/model_executor/layers/quantization/online/` (campaign-merged, see
`research/deepseek-v41-flash-int4-2026-12-02/int8-merge-2026-12-04/RAPPORT.md:81-83`):

- **Dispatch**: `online/base.py:93-107` — `_ONLINE_LINEAR_METHODS` /
  `_ONLINE_MOE_METHODS` keyed by `QuantSpec.weight`, selected per layer from the
  online quantization config (`online/base.py:296-316`: `self.args.linear` /
  `self.args.moe`; shorthand `int8_per_channel_per_token` at
  `config/quantization.py:230`).
- **The DS4.1 class**: `Int8PtpcOnlineLinearMethod` (`online/int8.py:68`, campaign
  addition) — per-channel int8 weight + dynamic per-token int8 activation;
  `process_weights_after_loading` (`online/int8.py:110-131`) amax → scale → quantize
  → `init_int8_linear_kernel` → release source weights. Docstring: *"a pre-quantized
  checkpoint can be requantized in place at load time (`set_requantization_source`
  supplies the checkpoint method, whose weights are dequantized before this method
  quantizes them)"*. On DS4.1 the source format was FP8 E4M3 block-32×32.
- **Checkpoint format consumed**: BOTH.
  - With a requantization source (DS4.1 case): the checkpoint's declared quant
    format (fp8 tensor/block/ptpc, mxfp8, mxfp4, int8) — dequantized then requantized.
  - **Without a source: raw bf16 works** — `OnlineLinearBase.get_weight_for_quantization`
    returns `layer.weight` when `requantization_source is None` (`online/fp8.py:195-199`),
    and `Fp8PerTensorOnlineLinearMethod`'s docstring states it plainly: *"Loads
    fp16/bf16 weights and quantizes them per-tensor during loading"* (`online/fp8.py:203-204`).
- **Applicability to BF16 Qwen4-35B**:
  - **int8 target: yes, directly.** A bf16 Qwen4 checkpoint + an online quant config
    (`int8_per_channel_per_token`) selects `Int8PtpcOnlineLinearMethod`/
    `Int8OnlineMoEMethod` (`online/base.py:107`, `online/int8.py:34`), which quantizes
    the bf16 weights at load — same machinery as DS4.1 minus the requant source.
    Known gfx90a kernel facts apply: INT8 = bandwidth lever only (peak = FP16 on MI210);
    the observed dense kernel was `TritonInt8ScaledMMLinearKernel`
    (`research/.../far-fix-2026-12-07/window/logs/lecture-tr.md:132`).
  - **W4A8-int4 target: NO — offline pass required.** The online tables have **no
    int4 linear target** (`kMxfp4Static` appears only for shared-expert quantization,
    `online/base.py:113-117`; int4/nvfp4 only in MoE). The CT W4A8 path consumes a
    pre-quantized compressed-tensors checkpoint — the fork branch carries the schemes
    `compressed_tensors/schemes/compressed_tensors_w4a8_int.py`,
    `compressed_tensors_moe_w4a8_int8.py`, `..._w4a8_fp8.py`,
    `..._w4a4_mxfp4.py` — all offline-format consumers. So CT W4A8-int4 needs an
    **offline quantization pass** (llmcompressor/CT tooling producing int4 weights +
    scales), not the DS4.1 online pattern. (Extending online to bf16→int4 would be new
    code, not the DS4.1 pattern.)

---

## Recommended prod-test path

1. **Do not full-rebase yet.** The branch already serves the Qwen4-**Exp** family;
   the gap for Qwen4-35B-A3B is one architecture mapping (#71659, Dec 3) + transformers
   5.26. Cheapest credible route: port #71659's `qwen4_moe` mapping + the transformers
   bump onto `gfx90a-rebase-2026-12-01` in a dedicated worktree, expecting conflicts in
   `vllm/models/qwen4_exp/` (upstream +6.3k lines since the base). Keep the full replay
   onto v0.35.0 as the strategic follow-up (163 campaign commits; same replay that the
   gfx90a consolidation rule already requires).
2. **Download**: `hf download Qwen/Qwen4-35B-A3B --local-dir /srv/models/Qwen4-35B-A3B`
   (113.6 GB, 33 shards, resumable; 284 GB free on aragorn — verified 2026-12-08).
   Checksum-verify (nvme1 AER fault).
3. **Quant strategy**: for a first prod-test, **int8 via the DS4.1 online path**
   (`int8_per_channel_per_token`, bf16 weights requantized at load — no offline pass,
   no new quant artifacts) is the fastest instrumented route. **CT W4A8-int4 needs an
   offline quant pass** — schedule it as its own step, after the int8 baseline proves
   the model runs on gfx90a at all.
4. **Gate before any perf claim**: gfx90a execution of the Qwen4 AMD path (QSA, HC,
   MTP) is unproven — smoke test (full log read by subagent per repo rule) first.
