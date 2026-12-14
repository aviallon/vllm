# Fine-tuning the MTP head of Qwen4-35B-A3B: mechanics, published practice, cost, and whether it pays

Worktree `vllm-gfx90a.worktrees/mtp-finetune-research`, branch
`gfx90a-mtp-finetune-research`, base `origin/gfx90a` = `9599f5612c`. Documentary
mission: **no GPU, no session, no measurement of its own.** Every external claim
carries the URL that was consulted; every internal claim carries `file:line`.
The numbers from `research/mtp/REPORT.md` (read-only) are used as-is.

Arithmetic is reproducible: `python3 research/mtp/finetune_math.py`
(output archived as `research/mtp/finetune_math.json` in this worktree).

---

## 0. Verdict, first

| question | answer |
|---|---|
| can an MTP head be fine-tuned on a frozen base? | **yes — it is the published method**, not a hack: NVIDIA calls it "MTP boosting" and has released boosted MTP modules for five models including a 671B-class MoE (§2) |
| is it cheap? | **yes, at the scale that matters**: a 300M-token / 3-epoch run with cached hidden states ≈ **73 MI210-GPU-hours** (9 h on an 8-card node, 37 h on our 2-card box). A 20B-token run (the NVIDIA recipe) is **3 100 MI210-GPU-hours** and cannot use the cache (§3) |
| what does it buy? | best published frozen-backbone result is **+10.8 % to +52.2 % relative acceptance length**; nothing published takes a single-step MTP head from 28 % to 69 % first-position acceptance (§2, §4) |
| does MTP pay here afterwards? | **not at c=1.** Break-even needs **α ≥ 0.69** at c=1 against a measured 0.285; a +50 % head gets to ~0.43, which still loses 15 % at c=1 (§4) |
| does a borrowed machine change that? | **no — the machine is not the binding constraint.** The binding constraint is the 7 ms draft step: at α = 0.285 MTP turns profitable at c=1 the moment the draft costs **≤ 2.9 ms**, and `REPORT.md` §9 already names the GDN launch swap (one launch becomes two, per linear-attention layer) as the likely home of that 7 ms (§4, §6) |

---

## 1. How an MTP head is trained, mechanically

### 1.1 DeepSeek-V3: D sequential modules, shared embedding and shared output head

- status: CONFIRMED
- source: <https://arxiv.org/abs/2412.19437> (DeepSeek-V3 Technical Report, v2, §2.2)
- quote: "our MTP implementation uses 𝐷 sequential modules to predict 𝐷 additional tokens. The 𝑘-th MTP module consists of a shared embedding layer Emb(·), a shared output head OutHead(·), a Transformer block TRM𝑘 (·), and a projection matrix 𝑀𝑘 ∈ R^{d×2d}"; and "h′ᵏᵢ = Mₖ[RMSNorm(hᵏ⁻¹ᵢ); RMSNorm(Emb(t_{i+k}))]"; and "for each MTP module, its output head is shared with the main model"
- quote (objective): "𝐿_MTP = (λ/D) Σ_k 𝐿ᵏ_MTP" (eq. 25), i.e. joint training, one cross-entropy per depth, averaged and down-weighted
- quote (depth and weight, §5 pre-training hyper-parameters): "**The multi-token prediction depth D is set to 1**" and "**The MTP loss weight λ is set to 0.3 for the first 10T tokens, and to 0.1 for the remaining 4.8T tokens**"
- **D = 1 is our configuration exactly** (one extra token per position). DeepSeek-V3's 85–90 % acceptance is therefore an *apples-to-apples* datapoint for a single-step MTP head — the difference is that theirs was trained jointly over 14.8T tokens, and ours was not trained at all beyond the base recipe.
- version/relevance: 671B/37B MoE, trained from scratch. It is the architecture our checkpoint mirrors: `mtp_num_hidden_layers: 1`, no `shared_head`, the target's `lm_head` reused.

The important structural point for us: **DeepSeek shares the embedding and the output
head with the main model**, so "fine-tune the MTP head" can never mean "fine-tune the
whole head" — the 508.6M-parameter `lm_head` (248 320 × 2 048) is the target's
(`research/mtp/REPORT.md` §1, `_remap_mtp_weight_name`).

### 1.2 Meta (Gloeckle et al.): n *independent* heads on a shared trunk

- status: CONFIRMED
- source: <https://arxiv.org/abs/2404.19737> (Better & Faster LLMs via Multi-token Prediction, v1, §2)
- quote: "we assume that our large language model P_θ employs a shared trunk to produce a latent representation z_{t:1} … then fed into n independent heads to predict in parallel each of the [n future tokens]"; inference: "the additional output heads can be leveraged to speed up decoding … with self-speculative decoding methods such as blockwise parallel decoding"
- quote (their measured self-speculation): "a speedup of 3.0× on code with an average of 2.5 accepted tokens out of 3 suggestions on code, and of 2.7× on text" (§3.2); Table S2 gives tokens/forward = **1.94** at 2 heads on code, i.e. position-0 acceptance ≈ 0.94
- version/relevance: 300M–13B models trained from scratch, greedy self-speculation, batch 42. Different from our one-shared-recurrent-layer design; useful as the ceiling of what a *co-trained* MTP head accepts (0.94 vs our 0.285).

And the sentence that decides half of this report:

- quote (§3.6, "Finetuning multi-token predictors"): "Pretraining with multi-token prediction allows the additional heads to be much more accurate than a simple finetuning of a next-token prediction model, thus allowing our models to unlock self-speculative decoding's full potential." (§3.2, same page, on the 3× result)

Read it carefully: Meta says the **opposite direction** works well (pretrain with MTP,
then fine-tune next-token); they state plainly that *adding/repairing heads by
fine-tuning a next-token-trained model is less accurate*. That is the single most
relevant external judgement on the operator's idea, and it is about co-training a
layer, not about boosting an existing head — §2 has the case where boosting does work.

### 1.3 Qwen: `mtp_num_hidden_layers`, one layer, no dedicated embeddings

- status: CONFIRMED (primary: the published checkpoint's own config)
- source: <https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/main/config.json> — text_config contains `"mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000}`, `"mtp_num_hidden_layers": 1`, `"mtp_use_dedicated_embeddings": false`, `"num_experts": 256`, `"num_experts_per_tok": 8`, `"hc_count": 4`, `"hidden_size": 2048`, `"vocab_size": 248320`, `"tie_word_embeddings": false`
- source (card): <https://huggingface.co/Qwen/Qwen3.5-35B-A3B> — model card, architecture list: "**MTP: trained with multi-steps**"; serving recipe: `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'` (vLLM) and `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (SGLang)
- version/relevance: **this is the public checkpoint that our Qwen4-35B-A3B is derived from** — identical expert count, hidden size, hc_count, vocab, and identical MTP declaration (`/srv/models/Qwen4-35B-A3B/config.json` on `aragorn`, read in this session).
- **No Qwen paper or blog was found that describes the MTP training objective, its loss weight, or its data.** Searched: the Qwen3.5 model card (no mention beyond "trained with multi-steps"), arXiv search for a Qwen3.5/4 technical report, vLLM's MTP page. "trained with multi-steps" is all Qwen says — see **Could not determine**.

Two consequences that matter and are CONFIRMED in code:

* one MTP layer means `num_speculative_tokens > 1` re-runs the *same* layer
  (the engine warns at `vllm/v1/worker/gpu/spec_decode/mtp/config.py:126`, quoted in
  `research/mtp/REPORT.md` §2), and the checkpoint declares no
  `index_share_for_mtp_iteration`;
* the drafter is a full-attention block (`Qwen4ExpDecoderLayer(layer_type="indexed_attention")`,
  `vllm/models/qwen4_exp/amd/mtp.py:239-246`), fed by the target's *pre-final-mixer
  multi-stream* hidden (`amd/mtp.py:318-337`) — **it models no recurrence at all** (§5).

---

## 2. Fine-tuning only the head, base frozen: this is what the field does

### 2.1 Medusa: frozen backbone, heads only, five hours on one A100

- status: CONFIRMED
- source: <https://arxiv.org/abs/2401.10774> (Medusa, v1, §2.1)
- quote: "Mᴇᴅᴜsᴀ-1: Mᴇᴅᴜsᴀ is directly fine-tuned on top of a frozen backbone LLM, enabling lossless inference acceleration. Mᴇᴅᴜsᴀ-2: Mᴇᴅᴜsᴀ is fine-tuned together with the backbone LLM"
- quote (cost): "5 hours for Mᴇᴅᴜsᴀ-1 on Vicuna 7B model with a single NVIDIA A100 PCIE GPU to train on 60k ShareGPT samples" (§2.1.2)
- quote (speedup): 2.18× (Medusa-1) vs 2.83× (Medusa-2) on Vicuna-7B, §4
- relevance: the frozen-backbone variant is *published and weaker* — 2.18× vs 2.83×. That gap (frozen vs joint) is the price of not touching the base, and it reappears in §2.3 at large scale.

### 2.2 EAGLE: the target is literally fixed, the drafter reads its hidden states

- status: CONFIRMED
- source: <https://arxiv.org/abs/2401.15077> (EAGLE, v1, §3.3/§4)
- quote: "**We fixed the target LLMs.** EAGLE was trained on the ShareGPT dataset, utilizing 68,000 dialogue iterations with a learning rate set at 3e-5." "The trainable parameters of EAGLE corresponding to the 7B, 13B, 33B, and 70B models are 0.24B, 0.37B, 0.56B, and 0.99B, respectively. The trainable parameters of EAGLE for MoE model Mixtral 8x7B is 0.28B."
- quote (cost): "For the LLaMA2-Chat 70B model, EAGLE trains a decoder layer with fewer than 1B parameters using no more than 70k dialogues from the ShareGPT dataset. The training is completed in **1-2 days on 4x A100 (40G) GPUs**. The training of EAGLE on 7B, 13B and 33B models can even be conducted on a RTX 3090 node in 1-2 days."
- quote (data choice): Table 6, MT-bench T=0, target LLaMA2-Chat 7B — "Fixed dataset" 2.78× / τ 3.62 vs "**Data generated by target LLM**" 2.88× / τ 3.75
- relevance: EAGLE is a *1-layer* drafter (0.24B for 7B) — structurally the closest published object to our MTP layer — trained against a frozen target, on data **generated by the target**, in 1-2 days on 4 A100.

### 2.3 NVIDIA, Nov 2026: "MTP boosting" — the exact operation the operator is asking about

- status: CONFIRMED
- source: <https://arxiv.org/abs/2611.34092> (Galron et al., *Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach*, v1, 25 Nov 2026)
- definition (§6.4): "We use MTP boosting to denote continued training, i.e. finetuning, of an existing MTP module with **all target/backbone-model parameters frozen, including the shared token embeddings and LM head**. In this setting, we use **logit-level knowledge distillation from backbone logits**."
- result (abstract): "across four Nemotron models and DeepSeek-V4-Pro, HSM-based MTP boosting with a frozen backbone improves mean acceptance length by up to **52.2 %** over the co-trained MTP"
- result (Table 4, SPEED-Bench qualitative, draft length 7): DeepSeek-V4-Pro mean AL **2.66 → 4.05 at T=1** (2.77 → 4.20 at T=0); Nemotron 3 Super 3.10 → 4.20 at T=1; Nemotron 3.5 Super 3.79 → 4.61
- result (per-position, T=0): Nemotron 3 Super AR@1 **0.81 → 0.83**, AR@7 0.41 → 0.75; Nemotron 3.5 Super AR@7 0.63 → 0.79 at T=0 and 0.51 → 0.78 at T=1 (Appendix A.6)
- recipe (Appendix A.4, Table 19): *frozen backbone, AdamW, global batch 64 sequences × 8 192 tokens, microbatch 1, BF16, 5–7 recurrent MTP steps inside each iteration*; DeepSeek-V4-Pro: LK distillation, 5 MTP steps, **39 000 iterations**, peak LR 1e-4 linear to zero → ≈ **20.4B trained tokens**; Nemotron 3 Super: KL (temperature 2), 7 steps, 30 000 iterations. Loss-only-on-assistant-tokens, sequences capped at 8K.
- quote (data): "we generated on-policy rollouts with the corresponding backbone at generation temperature τ = 1" from Nemotron-Post-Training-Dataset-v2 / RL-Super-Training-Blends prompt sets; "1.4 million seed prompts"
- quote (cache choice, Appendix A.13): "**Backbone hidden states are recomputed on each iteration rather than cached.**" — their frozen runs pay a full forward pass every iteration
- quote (CE vs distillation, §6.3.2): "Both distillation objectives outperform CE on both models, with small AL gains at T=0 (at most 0.04 tokens) and larger gains at T=1 (5.2–9.7 %)."

**This single paper answers items 2 and 3 of the brief**: the operation is standard,
it is distillation (not cross-entropy), the data are the target's own on-policy
rollouts, everything including the LM head is frozen, and it is done at 5–7 recurrent
steps over ~2B–20B tokens — not by caching hidden states at the large scale.

Caveat on comparability, stated plainly: their models are Nemotron-3-class hybrid
MoE (54 blocks: 23 Mamba-2, 8 GQA, 23 MoE; 128 experts, top-6, ≈30B total/3B active,
§6.2) — **hybrid linear-attention MoE, i.e. our exact class of model** — plus one
671B-class DeepSeek-V4-Pro.

### 2.4 HASS / EAGLE-2 / EAGLE-3 / Draft-OPD / TTS: all of them train against a frozen target

- status: CONFIRMED
- HASS: <https://arxiv.org/abs/2408.15766> — "HArmonized Speculative Sampling (HASS) that learns harmonized representations … harmonized objective distillation and harmonized context alignment. Experiments on four LLaMA models demonstrate that HASS achieves 2.81x-4.05x wall-clock time speedup … surpassing EAGLE-2 by 8%-20%"
- EAGLE-3: <https://arxiv.org/abs/2503.01840> — training-time test replacing feature prediction; "EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2"; on **LLaMA-Instruct 3.3 70B** (Table 3): per-task 3.27×–4.79× with τ 5.02–6.52 at T=0, 3.11×–4.36× with τ 4.88–6.16 at T=1, averages 4.12×/τ 5.88 and 3.95×/τ 5.66. And the constraint that matters: "**Due to the GPU constraint, we are unable to test EAGLE-3 on the 405B and 671B models.**"
- Draft-OPD: <https://arxiv.org/abs/2605.29343> — "SFT quickly plateaus: the draft model's acceptance length on test data stops improving … we propose Draft-OPD, which … replays drafting from the verification-exposed error positions … improving over EAGLE-3 and DFlash by 23 % and 13 %"
- TTS: <https://arxiv.org/abs/2605.09329> — "the acceptance length of even state-of-the-art speculators, like DFlash, EAGLE-3 and PARD, degrades with generation length, reaching values close to 1 (i.e. no speedup) within a few thousand output tokens"; TTS adapts the drafter *at test time* from the verification signal

### 2.5 Can acceptance be optimised directly, instead of perplexity?

**Yes, and that is the modern objective.** The evidence, in the order that makes it
clearest:

- DistillSpec, <https://arxiv.org/abs/2310.08461> — "Each SD step takes a constant amount of time, so the [speedup] crucially depends on the acceptance rate of the draft model … This motivates us to use the **acceptance rate as a surrogate efficiency measure**" (§4), giving "10 − 45 % speedups over standard SD"
- RCSD, <https://arxiv.org/abs/2610.29527> — "aligns draft model optimization with **the system-level objective of maximizing acceptance length**"; "improves average acceptance length by 35 % over HASS"; the motivation it gives is exactly the failure mode of plain distillation: "soft-label distillation … forces the draft model to mimic the target's full output distribution—including high-entropy regions that degrade acceptance rates"
- NVIDIA §2.3 above: logit-level KD on the *generated* trajectory, +5.2–9.7 % AL over CE at T=1
- EAGLE Table 6 above: target-generated data beats a fixed corpus

So the honest formulation: you cannot optimise the acceptance *counter* directly
(it is the outcome of rejection sampling at serving temperature), but every 2026
recipe optimises a **proxy of it** — the draft's agreement with the target on the
states the draft itself will encounter, under the serving temperature — rather than
next-token perplexity on a corpus. **Our measurement says the same thing loudly**:
acceptance is 28.5 % at T=1 and 41.0 % at T=0 for the same weights
(`REPORT.md` §3.1), so a head trained on the corpus at T=0-argmax agreement is
optimised for a regime production does not serve.

---

## 3. Cost, in GPU-hours, for `mtp_num_hidden_layers: 1` on a 35B-A3B

### 3.1 What is being trained (counted from the checkpoint's own config, not estimated)

`/srv/models/Qwen4-35B-A3B/config.json` (`hidden_size` 2048, `hc_count` 4,
`num_experts` 256, top-8, `moe_intermediate_size` 512, `vocab_size` 248320) plus
`vllm/models/qwen4_exp/amd/mtp.py:221-272` give the drafter:

| component | parameters |
|---|---:|
| `fc_embedding` (2048×2048) | 4.2 M |
| `fc_hidden` (2048×2048, applied to all 4 HC branches) | 4.2 M |
| one decoder layer: q/k/v/o (16 heads × 256) | 18.9 M |
| QSA indexer (4 heads × 128, 1 KV head) | ≈2 M |
| `mlp.gate` (256×2048) | 0.5 M |
| shared expert (512 intermediate) | 3.1 M |
| **256 routed experts** | **805 M** |
| HC final mixer (`hc_lowrank` 256) | ≈4 M |
| **MTP module total / activated per token** | **842 M / 61.9 M** |
| shared `lm_head`, **frozen** (248320×2048) | 508.6 M |

96 % of the drafter's parameters are the int4 routed experts; only 7.3 % of them
(8 of 256) fire per token. The consequence for training cost is not the obvious one:

| FLOPs per trained token | GFLOP |
|---|---:|
| drafter forward (2 × 61.9 M) | 0.124 |
| **frozen LM head forward (2 × 508.6 M)** | **1.017** |
| drafter backward (4 × 61.9 M) | 0.248 |
| backward *through* the frozen LM head (input only) | 1.017 |
| **total, regime (a)** | **2.41** |

**85 % of the drafter's training cost is the vocabulary projection, and that
projection is the target's own head — which you may not train.** This is the same
fact vLLM documents from the serving side (`docs/features/speculative_decoding/mtp.md`:
"...the MTP head shares the target's unquantized lm_head (most MTP models) …
`draft_lm_head_quantization`"), and it means "fine-tune a small head" is really
"run a 248k-vocabulary softmax over the whole corpus, forward and backward".

### 3.2 The three regimes

Regime (a) frozen base + **cached** backbone hidden states; (b) frozen base, full
forward every iteration, no cache; (c) joint training. Calibration, stated as a
number rather than hidden: FLOP arithmetic at 25 % MFU on an H100 (247 TFLOP/s
effective), × 3 for real MoE efficiency. The × 3 is derived from the two published
anchors and not guessed: Medusa's dense 7B run (60M token-passes in 5 h on one A100)
sits at **1.25×** the raw arithmetic, while NVIDIA's measured MoE training throughput
— "648 TFLOP/s" aggregate over 16 GB200 (Table 1), i.e. ≈ 40 TFLOP/s per GPU, ≈ 2 %
of a GB200's bf16 peak — sits at **~5–6×**. The MoE expert all-to-all, not the FLOPs,
is what hurts.

MI210 = H100 × 5.5 on bf16 peak: **181 TFLOPs** (AMD Instinct MI210 product page,
<https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html>, "Peak
bfloat16: 181 TFLOPs") against 989 TFLOPs for an H100 SXM. MI210 has no FP8, so no
part of this budget can be bought back with fp8 matmuls.

| regime | H100-GPU-h per 1B token-passes | MI210-GPU-h per 1B token-passes |
|---|---:|---:|
| (a) cache build, one forward pass | 20 | **110** |
| (a) training on the cache, per epoch | 8 | **44** |
| (b) frozen base, forward every epoch | 28 | **155** |
| (c) joint (backbone + head) | 69 | **376** |

Read the first two lines together: **at one epoch, (a) and (b) cost the same**
(110 + 44 ≈ 155). The cache only pays from the second epoch onwards — and that is
exactly why it is worth having.

Anchors that bound the estimate, all published:

* Medusa-1, 7B dense, 60k samples, 2 epochs: **5 A100-hours** (measured, §2.1)
* EAGLE, 70B dense, 0.99B drafter, 68k dialogues: **96–192 A100-hours** (measured, §2.2)
* NVIDIA frozen-backbone ablation, ≈30B/3B MoE: 4 000 iterations × 64 × 8k = **2.1B tokens**; production boosting runs: 12k–48k iterations = **6.3B–25B tokens** (Appendix A.4/A.13/A.14); iteration time on GB300 at batch 64×8k, frozen backbone, 2 MTP steps — Table 29's baseline, × (1.0/1.078/1.226/1.452) for 2/3/5/7 steps

### 3.3 What a run would cost us, and the storage wall

Cache size is `hc_count × hidden_size × 2 bytes = 16 384 B/token` — **four times**
EAGLE's single-stream cache, because our drafter consumes the multi-stream
(pre-final-mixer) hidden state (`amd/mtp.py:318-337`).

| training tokens | epochs | cache (TB) | (a) MI210-GPU-h | (a) wall, 2×MI210 | (a) wall, 8×MI210 |
|---:|---:|---:|---:|---:|---:|
| 100 M (EAGLE/Medusa scale) | 3 | 1.6 | 24 | 12 h | 3 h |
| 300 M | 3 | 4.9 | 73 | 37 h | 9 h |
| 1 B | 3 | 16.4 | 243 | 122 h | 30 h |
| 20 B (NVIDIA recipe, 1 epoch) | 1 | **328** | 3 096 | 1 548 h | 387 h |
| 20 B | 3 | **328** | 4 868 | 2 434 h | 609 h |

The 20B rows are the honest ones: **regime (a) does not exist at NVIDIA's token
budget** — 328 TB of hidden states, which is why they write "backbone hidden states
are recomputed on each iteration rather than cached" (§2.3). Regime (a) is a
1e8–1e9-token tool; above that you are in regime (b) and paying a forward pass per
epoch.

**So: the cheapest useful regime is (a) at 100–300M tokens, 3 epochs, 24–73
MI210-GPU-hours — 3 to 9 hours on a borrowed 8×MI210 node, or a day and a half on
our own two cards.** At those numbers the machine is not the question; the question
is whether the acceptance can move enough (§4).

---

## 4. The acceptance rate: what is reachable, and what buys MTP here

### 4.1 Published acceptance on comparable (large / MoE) models

| model | head trained how | position-0 acceptance / AL | speedup | source |
|---|---|---|---|---|
| DeepSeek-V3, 671B/37B MoE, **D=1** | co-trained MTP over 14.8T tokens | "the acceptance rate of the second token prediction ranges between **85 % and 90 %**" | 1.8× TPS | <https://arxiv.org/abs/2412.19437> §5.4.3 |
| Meta 7B dense | co-trained (4-token model), 2 heads used at inference | **1.94 tokens/forward** ⇒ ≈0.94 at position 0 | 1.85× (code) | <https://arxiv.org/abs/2404.19737> Table S2 |
| Mixtral 8x7B, 47B MoE | EAGLE drafter, frozen target | τ **3.25**, per-position α **0.61–0.67** | **1.50×** ("shorter average acceptance length and the complexity of accelerating MoE models") | <https://arxiv.org/abs/2401.15077> Table 3 |
| LLaMA-3.3 70B dense | EAGLE-3 | τ 5.02–6.52, **avg 5.88** (T=0); 4.88–6.16, avg 5.66 (T=1) | 4.12× / 3.95× avg (3.11–4.79× per task) | <https://arxiv.org/abs/2503.01840> Table 3 |
| Nemotron 3 Super 120B-A12B MoE | co-trained MTP | AR@1 **0.81** (T=0) | — | <https://arxiv.org/abs/2611.34092> A.6 |
| same, after **frozen-backbone boosting** | logit-KD, 7 steps, 30k iters | AR@1 **0.83**, AR@7 0.41 → **0.75** | — | same, Table 4 / A.6 |
| DeepSeek-V4-Pro | boosted | mean AL 2.66 → **4.05** (T=1), i.e. **+52 %** | — | same, Table 4 |

**Our checkpoint's 0.285 (T=1) / 0.410 (T=0) sits 2× below the *pre-boosting* AR@1 of
every published MTP head, and 2.1× below DeepSeek-V3's 85–90 %.** The single best
published *frozen-base* intervention moves a head by +10.8 % to +52.2 % **relative**.
Applied to us: 0.285 → **0.32–0.43**.

### 4.2 The break-even arithmetic (with our own step cost)

Speculative decoding with K=1 emits `1 + α` tokens per step, at a step cost of
`T_verify(2) + T_draft`. Verify of two rows costs essentially one row's step at these
shapes (both are bandwidth-bound; `REPORT.md` §3.2 makes the same approximation).
With `T_verify ≈ T_step`, break-even is

```
(1 + α) / (T_step + T_draft) >= 1 / T_step        ⟺        α >= T_draft / T_step
```

Numerically, with `T_draft = 7.0 ms` (`REPORT.md` §3.2/§8) and the measured control
ITLs (`REPORT.md` §3.2, `grid-2`, T=1.0):

| c | control tok/s/user | T_step | **α_min = T_draft/T_step** | measured α | need/have | predicted tok/s with measured α | measured tok/s (K=1) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 102.3 | 9.78 ms (10.17 in the brief) | **0.72** (0.69) | 0.285 | **2.5×** | 76.6 | 76.9 |
| 2 | 63.1 | 15.85 ms | 0.44 | 0.255 | 1.7× | 54.9 | 57.3 |
| 4 | 48.4 | 20.66 ms | 0.34 | 0.285 | 1.2× | 46.5 | **61.9** ← band artefact |
| 8 | 52.8 | 18.94 ms | 0.37 | 0.279 | 1.3× | 49.3 | 41.4 |
| 16 | 32.4 | 30.86 ms | **0.23** | 0.278 | **0.8× ✅** | 33.8 | **34.2 ✅** |

The model reproduces the campaign's own numbers without fitting anything: c=1
predicted 76.6 vs measured 76.9, c=16 predicted +4.3 % vs measured +5.5 %. The two
cells where it disagrees are the two the campaign already explained as the fork's
`VLLM_ROCM_DENSE_GEMM_PATH_N` band (`REPORT.md` §6): c=4 (verify of 8 rows lands in
the 6–8 band, so verify gets *cheaper*) and c=8 (verify of 16 rows leaves it, so
verify gets *more expensive* than the model assumes).

**So the arithmetic says: at the current 7 ms draft, MTP pays only where the verifier
is already paying 30 ms a step (c=16), and needs α ≥ 0.69 at c=1 — 2.4× what the head
delivers.** No published frozen-base result closes a 2.4× gap; the best closes 1.5×.

### 4.3 The lever that actually moves the threshold

`α_min = T_draft / T_step` has `T_draft` in the numerator. Same table, solved the
other way — **everything in this table on one basis, the brief's `T_step(c=1) =
10.17 ms` (98.3 tok/s/user)**; §4.2 above quotes the grid's own 102.3 tok/s
(9.78 ms), and the 4 % between the two figures changes none of the conclusions:

| T_draft | α_min at c=1 | α_min at c=4 | α_min at c=8 | tok/s at c=1 if α = 0.43 |
|---:|---:|---:|---:|---:|
| 7 ms (today) | 0.69 | 0.34 | 0.37 | 83.3 (**−15.3 %**) |
| 4 ms | 0.39 | 0.19 | 0.21 | 100.9 (+2.6 %) |
| 3 ms | 0.30 | 0.15 | 0.16 | 108.6 (+10.4 %) |
| 2.5 ms | 0.25 | 0.12 | 0.13 | **112.9 (+14.8 %)** |
| 2 ms | 0.20 | 0.10 | 0.11 | 117.5 (+19.5 %) |

Three readings, in order of importance:

1. **With the acceptance we already have (0.285), MTP turns profitable at c=1 as
   soon as the draft step costs ≤ 2.9 ms** (0.285 × 10.17; 2.8 ms on the grid's ITL)
   — i.e. 4.1 ms of the 7 ms must go.
   `REPORT.md` §9 puts a plausible home for most of it: enabling MTP *replaces* the
   target's one `fused_recurrent_gated_delta_rule_packed_decode_kernel` per GDN layer
   with **two** MTP-variant launches (`_gdn_mtp_update_kernel` +
   `_gdn_mtp_gated_rmsnorm_kernel`) per layer per step — a **net +30 launches a step**
   across the 30 linear-attention layers (29.9 + 29.9 replacing 30.1, in that report's
   own counts; its prose rounds this to "60 extra", counting both new launches rather
   than the net).
2. **A head worth +50 % relative (0.285 → 0.43) still loses 15 % at c=1 at 7 ms**;
   it needs the draft at ≤ 4.4 ms to break even, ≤ 2.5 ms to be worth +15 %.
3. The prize, at best (α = 0.43 and a 2.5 ms draft): **+15 % at c=1, +27 % at c=4,
   +26 % at c=8, +32 % at c=16.** Not +100 %; the whole exercise is a 15–30 % prize,
   and it is gated on the kernel fix, not on the training run.

Adding a second drafter step (K=2) does not change the ranking: at c=1 the step
becomes `10.17 + 2×7 = 24.2 ms` for `1 + α₁ + α₁α₂` tokens; even at the boosted
α₁ = 0.43 and a generous α₂ = 0.40 that is 1.60 tokens ⇒ 66 tok/s, still −33 %.

---

## 5. The blockers that are specific to our checkpoint

### 5.1 The head is int4 — you must train bf16 and re-quantise

- the W4A8 checkpoint's experts (including the MTP layer's) are int4 codes + group-128 fp32 scales in the fused rank-3 layout: `research/mtp/REPORT.md` §1; the contract is `tools/rebase-prep/w4a8-qwen4/FORMAT.md`, which states "`safetensors` names carry no `.weight` suffix for these (verified against the model's own headers, **41 tensors: 40 layers + the MTP layer**)" (:26), and whose target pattern is "`"targets": ["re:.*experts\\..*"]`" with `"ignore": []` (:105)
- the quantiser exists and covers the MTP experts by regex, not by name: `EXPERT_RE = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")` (`tools/rebase-prep/w4a8-qwen4/quantize_qwen4_w4a8.py:51`, applied with `.search` at :170) — so `mtp.layers.0.mlp.experts.gate_up_proj` is quantised by the same pass. Its docstring notes it runs with **numpy only, no torch, no GPU**.
- V5 is the *kernel-side* block layout (`_W4A8_LAYOUT_IDS = {"v1": 0, "v2": 1, "v5": 4}`, `_W4A8_LAYOUT_DEFAULT = "v5"`, `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py:41-42`), reproduced by the loader from the codes; "keep V5 intact" therefore means *re-run the same quantiser on the fine-tuned bf16 module*, not "preserve a file".
- **What no source tells us:** how much acceptance is lost by re-quantising a *fine-tuned* MTP head back to int4 experts. EAGLE reports int4 only for the *target* under gpt-fast (100.2 → 160.4 tok/s, Table 4), never for the drafter. **UNCONFIRMED** — and it is the one risk that could eat the whole gain, because 805 M of the head's 842 M parameters are exactly those int4 expert tensors.

### 5.2 The LM head is shared and cannot be trained

`REPORT.md` §1 (no `mtp.shared_head`; `_remap_mtp_weight_name` maps `model.lm_head.` →
`lm_head.`), `vllm/models/qwen4_exp/amd/mtp.py:427-435`, checkpoint config
`"tie_word_embeddings": false` but the drafter reuses the target's head. NVIDIA's
boosting freezes exactly this ("including the shared token embeddings and LM head"),
so the constraint is the same in the published method — but it is also 85 % of the
training FLOPs (§3.1), which is why a head-only run is not as cheap as "0.06B
activated parameters" suggests.

### 5.3 The backbone router must not move; the drafter has its own

Frozen backbone ⇒ the 256-expert router is untouched by construction. The MTP block
carries its **own** `mlp.gate` (0.5 M, `REPORT.md` §1) and its own 256 experts, and
*those* are trained — which is where the 805 M trainable parameters live. Two
distinct MoE's: only the drafter's may move.

### 5.4 GDN: the head models no recurrence, and cannot fix the verify path

The checkpoint declares `"mtp": {"hybrid": true, "layer_types": ["full_attention"]}`
(config.json) and vLLM builds exactly one `Qwen4ExpDecoderLayer(layer_type="indexed_attention")`
(`amd/mtp.py:239-246`). The drafter consumes the target's post-mixer multi-stream
hidden and keeps no recurrent state. So:

- **no**, the head does not need to model the recurrent layers — it already doesn't,
  and it inherits 30 GDN layers' worth of context through the target's hidden state;
- the GDN price is on the **target's** side of the verify (two positions on a
  recurrent layer cannot be verified without advancing its state — `REPORT.md` §9/§10),
  and **fine-tuning the head cannot reduce it**. That price is the `T_draft`
  numerator of §4.2, i.e. the thing that keeps MTP from paying.

### 5.5 Where the data come from

Published practice, and it is not a corpus of documents:

- EAGLE: ShareGPT prompts, answers **generated by the target** (Table 6: better than fixed answers)
- NVIDIA: public seed prompts + **on-policy rollouts at τ = 1 from the backbone**, loss only on assistant tokens, sequences ≤ 8K
- Medusa: ShareGPT, 60k samples

For us that is the same vLLM engine that already serves production: generating the
rollouts is a serving job on our own traffic distribution, and `REPORT.md` §3 gives
the acceptance measurement hooks (`vllm:spec_decode_num_{draft,accepted}_tokens_total`)
to score a candidate head without a second instrument.

---

## 6. What makes this not worth a borrowed machine

Stated plainly, as asked:

1. **The machine is not the constraint.** 300M tokens × 3 epochs with a hidden-state
   cache is 73 MI210-GPU-hours — nine hours on an 8-card node, and the cache is
   4.9 TB. If the question is "is it worth an expensive machine", the answer is that
   the run does not need one. It needs a 2.5–3 ms draft step.
2. **The acceptance target is out of reach of the published lever.** c=1 needs
   α ≥ 0.69; the best published frozen-base boosting is +52 % relative ⇒ 0.43.
   The literature's 85–90 % (DeepSeek-V3) is a head **co-trained from scratch**
   (λ = 0.3 for the first 10T tokens, then 0.1) over a 14.8T-token pretraining — not
   a head bolted onto a finished model.
   Meta says so explicitly (§3.6 quote in §1.2 of this report).
3. **The only cell where MTP already pays is c=16**, where the prize is +5 %. At c=4
   and c=8 the measurements that showed a win were the fork's dense-GEMM band, not
   the drafter (`REPORT.md` §6).
4. **Even the best case is +15 to +32 %**, and it is conditioned on a kernel fix that
   helps the control arm too.

If the operator wants one concrete order of operations, it is not a training run:

| order | action | cost | why |
|---|---|---|---|
| 1 | re-trace one concurrency per file and price the GDN `mtp` swap (`REPORT.md` §10.1) | one traced serve | decides whether `T_draft` can be 2.5 ms; without it every acceptance number is moot |
| 2 | widen `_PATH_N_MIN_TOKENS` / route n ≤ 5 to the GEMV band (`vllm/model_executor/layers/utils.py:52`) | a patch | the c=4 "MTP win" and its cliff are the same fact, and it helps the control arm |
| 3 | *then*, if `T_draft ≤ 3 ms`: a 100–300M-token frozen-backbone boosting run with logit-KD on on-policy rollouts, 5–7 recurrent steps, 3 epochs, cached 4-stream hidden states | 24–73 MI210-GPU-h, 1.6–4.9 TB | at α 0.285 already break-even at c=1, and the run would target 0.43 |

What must **not** be attempted: joint training (regime c). It needs the 35B bf16
weights plus Adam states (≈ 70 + 140 + 140 GB) across the box, it costs 5× the
frozen run per token, and the frozen variant is the published method anyway.

---

## Could not determine

- **Qwen's own MTP training recipe** — loss weight, number of training steps, data mix, whether the head is trained jointly or appended. Qwen's card says only "MTP: trained with multi-steps" and no technical report was found. Searched: the Qwen3.5-35B-A3B and Qwen3-Next-80B-A3B model cards, arXiv (Qwen3.5/4 technical report), the vLLM MTP and speculators docs. Without it, the question "how does Qwen train it" is answered only structurally (one full-attention layer, shared head/embedding, no dedicated embeddings), not procedurally.
- **Acceptance lost by re-quantising a boosted MTP head to int4 experts** — no source. NVIDIA boosts in bf16 and releases bf16 MTP modules (`nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2`); nobody reports an acceptance delta for an int4 drafter, and our head is 96 % experts.
- **Whether our 28.5 %/41 % AR@1 is the checkpoint's own number or an artefact of the int4 quantisation of the MTP experts** — the same int4 group (`re:.*experts\..*`, `ignore: []`) hits the drafter, and the campaign never measured a bf16-head control (`REPORT.md` §8 pins quantisation and therefore never ran it). This is the cheapest unexplained 2× in the whole picture and it is **NON VÉRIFIÉ**.
- **Per-iteration wall time for frozen-backbone boosting on GB300 in absolute terms** — Appendix A.13 reports only *relative* increases (2/3/5/7 steps → 0/7.8/22.6/45.2 %), so the §3.2 GPU-hour figures for regime (b) are arithmetic + calibration, not a quoted measurement.

---

## Sources

1. <https://arxiv.org/abs/2412.19437> — DeepSeek-V3 Technical Report (v2), §2.2 MTP modules/objective, §5.4.3 acceptance 85–90 %, 1.8× TPS
2. <https://arxiv.org/abs/2404.19737> — Gloeckle et al., Better & Faster LLMs via Multi-token Prediction (v1), §2 independent heads, §3.2 3.0×, §3.6 finetuning heads, Table S2
3. <https://arxiv.org/abs/2401.15077> — EAGLE (v1), §3.3 "We fixed the target LLMs", 68k dialogues, 1–2 days on 4×A100-40G, Table 3 (Mixtral 8x7B 1.50×/τ 3.25), Table 6 (target-generated data)
4. <https://arxiv.org/abs/2401.10774> — Medusa (v1), §2.1 Medusa-1 frozen backbone / Medusa-2 joint, 5 h on one A100, 2.18× vs 2.83×
5. <https://arxiv.org/abs/2611.34092> — Galron et al. (NVIDIA), *Improving Tail-Augmented Speculative Drafting with HSM and HSGD* (v1, 25 Nov 2026): §6.4 MTP boosting definition, Table 4 (+52.2 %), A.4 recipes, A.6 ARs, A.13 recompute-not-cache, Table 1 throughput
6. <https://arxiv.org/abs/2503.01840> — EAGLE-3 (v1), 70B τ/table, "unable to test 405B and 671B due to the GPU constraint"
7. <https://arxiv.org/abs/2408.15766> — HASS (ICLR 2025), harmonized objective distillation, 2.81–4.05×
8. <https://arxiv.org/abs/2310.08461> — DistillSpec, acceptance rate as the surrogate efficiency measure, 10–45 %
9. <https://arxiv.org/abs/2610.29527> — RCSD, acceptance-length objective, +35 % AL over HASS
10. <https://arxiv.org/abs/2605.29343> — Draft-OPD, SFT plateaus, on-policy distillation, +23 % over EAGLE-3
11. <https://arxiv.org/abs/2605.09329> — Test-Time Speculation, acceptance decay with output length
12. <https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/main/config.json> — `mtp_num_hidden_layers: 1`, `mtp` block, expert/hidden geometry
13. <https://huggingface.co/Qwen/Qwen3.5-35B-A3B> — model card, "MTP: trained with multi-steps", vLLM/SGLang MTP commands
14. `docs/features/speculative_decoding/mtp.md`, `docs/features/speculative_decoding/extract_hidden_states.md` (this tree) — shared-unquantized-`lm_head` note; hidden-state extraction for drafter training
15. `research/mtp/REPORT.md` (read-only, `vllm-gfx90a.worktrees/mtp-weight-update`) — acceptance 28.5 %/41 %/8-9 %, tok/s/user grid, band artefact, GDN launch census
16. `tools/rebase-prep/w4a8-qwen4/FORMAT.md` and `quantize_qwen4_w4a8.py`; `vllm/model_executor/layers/fused_moe/oracle/w4a8_int8.py` — 41 tensor headers incl. MTP layer, quantiser regex, V5 layout id
