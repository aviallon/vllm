# The small-M decode degeneracy: n >= 5 in flight, from the first token

Relevé de faits. Worktree `vllm-degen-fix`, branch `gfx90a-degen-fix-v1`, base
`745d9f5c30` (tip of `gfx90a`, i.e. WITHOUT the fuse chain — the defect is
pre-existing and is being diagnosed in isolation). Model Qwen4-35B-A3B-W4A8
(hidden 2048, MoE intermediate 512, 256 experts, top-8, 40 layers, head_dim 256,
2 KV heads, 30 GDN + 10 QSA layers), TP=2 on 2x MI210, Kueue `gpu-test`.

This file is written while the first session is queued: the protocol and the
questions are settled, the results are filled in as they land.

---

## 1. What is established, and by whom

From `research/w4a8-fuse-chain/REPORT-REPAIR.md` §6 (session `fix-4`), NOT
re-established here:

* with `n` requests in flight (`probe.py --mode bracket`, temperature 0, one
  checkable answer `17*23 -> 391`): `n = 1, 2, 4` correct (`1/1, 2/2, 4/4`);
  `n = 5` and `n = 8` wrong (`0/5`, `1/5`, `1/8`, `0/8`), with and without the
  `logprobs` field, with the same prompt and with eight *different* prompts;
* it reproduces on the production anchor image (`justai127`, `42b3d6bea7`) and
  on the repaired chain image (`justai130`), so it is neither the fuse chain nor
  the wrapper repair;
* prefill at 1274 tokens is bit-identical across arms and images (Δlogprob 0
  over 7081 entries), so the large-M GEMM bands are not obviously implicated;
* the threshold lands on the W4A8 seam's own band switch (`use_gemv` needs
  `M <= 4 && total <= 32`), which is the *hypothesis* — several other
  dispatches also key on the same number (§3).

## 2. Why the numbers, not the text

The checkpoint's `generation_config.json` is `do_sample: true, temperature 1.0,
top_k 20, top_p 0.95`, and `--generation-config=auto` puts it in force, so two
identical requests sample different text even on a healthy arm. Text equality is
therefore not an oracle here.

What IS an oracle: every request of a batch carries the same prompt and greedy
sampling, and the rows of a batch are independent sequences. So, within one
batch, the top-k `(token, logprob)` stream must be the SAME for every request,
and equal to the `n = 1` stream of the same arm. `decprobe.py` records that
stream per request; a difference is the corruption, wherever it comes from, and
it names the first step at which the forward pass stopped being the same
function.

The `ppl` mode asks the other half of the question before any decode question:
does a batch of 5 identical prompts return the same `prompt_logprobs` as a batch
of 1? If not, the batched *prefill* is already corrupted and the decode step is
not the subject.

## 3. The suspects, and the arm that separates them

Everything that switches between 4 and 5 sequences in this stack:

| # | what switches | where | arm that removes it |
|---|---|---|---|
| 1 | the W4A8 seam's GEMV band (`use_gemv`: `M <= 4 && total <= 32`) | `csrc/rocm/moe_w4a8_gfx90a.cu:349` | `chunk4` — the same op called in <= 4-row slices (exact: the seam's rows are independent) |
| 2 | the vendored path-N dense bf16 kernel, band `n = 6..8` | `vllm/model_executor/layers/utils.py:585` | `pathn0` (`VLLM_ROCM_DENSE_GEMM_PATH_N=0`) |
| 3 | dense decode: `wvSplitK` for `n <= 5` (and never `n == 5` on gfx90a) vs the fall-through | `utils.py:692` | covered by 2 + `gnone` |
| 4 | the CUDA-graph batch is PADDED to the next capture size (`[1,2,4,8,16,...]`), so a 5-sequence step runs 8 rows while `n = 8` runs 8 | `vllm/v1/worker/gpu/input_batch.py` | `gnone` (`cudagraph_mode=NONE`) |
| 5 | every reduction that depends on batch composition | whole model | `bi` (`VLLM_BATCH_INVARIANT=1`) |
| 6 | the TP=2 custom all-reduce (message = 4 KB per row) | `cuda_communicator` | `noar` (`--disable-custom-all-reduce`) |

The arms are one pod, one image (`justai127`), one client, one variable each:
`base`, `pathn0`, `gnone`, `pathn0gnone`, `bi`, `noar`, `chunk4` — session
`degen-diag-4`.

## 4. Results

### 4.1 One authorized shot on a THIRD deployment (sub-405's pod, not mine)

Before my own session was admitted, sub-405 (owner of
`gpu-test-qwen4w4a8-deepswe-11`, same checkpoint `/srv/models/Qwen4-35B-A3B-W4A8`,
their own flags: `--max-num-seqs 32`, a different image build) authorized ONE
probe on their endpoint (`127.0.0.1:18765`): 5 identical requests in flight,
`temperature 0`, `max_tokens 12`, `logprobs 5`. Recorded at
`~/.local/share/w4a8-degen-evidence/oneshot-sub405/probe5-n5-18765.json`.

What it shows:

* the defect is **not mine and not this image**: their deployment produces the
  same collapse (`'\n3 = -dr = wg,s ='`, `'\nStep::::=Question: 17'`);
* the **first two steps are still sane and on-answer**: step 0's raw top-2 is
  `('\n', ~-0.7)` / `('\n\n', ~-1.1)` for every row, and step 1's top-1 is `'3'`
  (the first digit of `391`) or `'Step'` at -0.9..-1.8 — a *sharp, plausible*
  distribution;
* by step 4-6 the top-5 has collapsed to single characters and fragments
  (`'-dr'`, `'钻'`, `'n'`, `'-'`, `'t'`) at -1 to -3, i.e. the model has lost the
  context rather than "gone random" from the start;
* the rows of the batch are **close but not identical at step 0** (top-1
  logprob spreads 0.18-0.22 nats) — measured on *their* pod, where the five
  prompts may have been prefilled in different shapes, so this is a hint rather
  than a result: no arm of that shot controlled the prefill batching.

So "the first token is already wrong" is approximate: the first *one or two*
tokens are right and the decode then loses the thread. That reorders the
suspects (see §5) but does not yet name one.

### 4.2 My session (`degen-diag-4`)

(to be filled: one table per arm, from `analyze.py`)

## 5. Verdict and fix

(to be filled)

## 6. Evidence

(to be filled: session names, node result paths, out-of-repo evidence dir)
