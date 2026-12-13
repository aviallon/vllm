# The "Update MTP weights (1207)" is already in our checkpoint

Worktree `vllm-gfx90a.worktrees/mtp-weight-update`, branch `gfx90a-mtp-weight-update`,
base `origin/gfx90a-mtp-1` = `af6a7bae9e` (its own base is `origin/gfx90a` =
`9599f5612c`, the revision the MTP report was written on). Instruments:
`tools/w4a8-mtp/{hf_revisions,hf_paths_info,hf_mtp_provenance,hf_tensor_hash,
local_tensor_hashes,verify_mtp_provenance}.py`. Nothing was written to the node
outside `~/.cache` scratch on the workstation; no GPU job was submitted.

---

## 0. Verdict, first

| question | answer | where |
| --- | --- | --- |
| has Qwen published an MTP weight update? | **yes** — commit `e45bb9529f2e` **2026-12-07T12:22:50Z** « Update MTP weights (1207) » on `Qwen/Qwen4-35B-A3B`, and the same commit pair on the FP8 sibling | §1 |
| *what* changed on `mtp.*`? | **the values of all 31 tensors**, nothing else: same names, same shapes, same dtypes, same shard assignments, same index file, and `config.json` untouched on any MTP key (only `transformers_version` moved). The three safetensors that carry `mtp.*` were replaced in place, at **identical byte sizes** | §2, §3 |
| is our BF16 copy the updated one? | **yes** — `/srv/models/Qwen4-35B-A3B` is revision `c93e56b88723`, and its three MTP shards are **whole-file sha256-identical** to the blobs of the 12-07 revision | §4 |
| is our W4A8 checkpoint's MTP stale? | **no.** All 31 `mtp.*` tensors are exactly what the quantiser produces from those (updated) bf16 bytes — 0 differing int4 codes out of 805 306 368, bit-identical fp32 group scales, and 29/29 bf16 tensors byte-identical | §5 |
| does the 28.5 % acceptance rate come from stale MTP weights? | **no.** It cannot: the weights measured by `research/mtp/REPORT.md` are the 12-07 ones. That report's recommendation ("do not enable MTP") is unchanged by this update | §6 |
| re-quantisation / new acceptance measurement? | **not performed — none is warranted**; there is no second, newer MTP to quantise. Re-measuring the same bytes would produce the same 28.5 % | §7 |

The 12-08 commit (`c93e56b88723`, « Update MTP weights (1207) ») touches **only
`README.md`** — no weight file. The weights moved at 12-07 and have not moved
since; `main` today is still `c93e56b8`, `lastModified 2026-12-08T06:25:25Z`.

---

## 1. The authority, and two API traps that cost a false answer

Sources, all consulted on 2026-12-13 between 20:45 and 21:05
(Europe/Paris; 19:45-20:05 UTC):

* `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B` — `sha =
  c93e56b88723044caa5fb44d752795e41f7a0cc8`, `lastModified 2026-12-08T06:25:25Z`,
  `createdAt 2026-12-03T02:45:46Z`, 55 files.
* `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/commits/main?limit=25`
* `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/refs` — one branch
  (`main`), no tag: there is no `mtp`/`nextn` branch to miss.
* `https://huggingface.co/api/models?author=Qwen&search=Qwen4` — exactly two
  repositories: `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`. No dedicated MTP
  repository exists.
* `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B-FP8/commits/main?limit=5`
  — same pair, `aeea6b313e3c` 2026-12-07T12:20:51Z and `96ea0a8503ca`
  2026-12-08T06:26:25Z, both titled « Update MTP weights and model card (1207) ».

The commits, in order:

| date (UTC) | sha | title | weight files touched |
| --- | --- | --- | --- |
| 2026-12-03T15:29:25Z | `42b50dc5d504` | init commit | — (baseline) |
| … tokenizer / README / transformers_version commits | | | none |
| **2026-12-07T12:22:50Z** | **`e45bb9529f2e`** | **Update MTP weights (1207)** | `model-00031`, `-00032`, `-00033` |
| 2026-12-08T06:25:25Z | `c93e56b88723` | Update MTP weights (1207) | **`README.md` only** |

**Trap 1 — `/api/models/<repo>/tree/main?revision=<sha>` silently ignores
`revision`.** Asked for the init sha it answers `main`: the first pass of this
check concluded "49 files identical across all 4 revisions", which is not a
finding but a broken instrument. The revision has to be pinned per file.

**Trap 2 — the `ETag` of `/resolve/<rev>/<file>` is not the file's sha256.** For
this xet-backed repo the resolve `ETag` (and the tree entry's `xetHash`) is a
**xet** hash; the content sha256 is `lfs.oid`. Comparing a downloaded file's
sha256 against the resolve ETag reports a "difference" that does not exist — the
first pass hit exactly that on `model-00033` (`15419d01…` vs `2d1211f2…`) before
reading both fields side by side:

```text
POST https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/paths-info/e45bb9529f2e
  {"paths": ["model-00033-of-00033.safetensors"], "expand": true}
  lfs.oid   2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e   <- content sha256
  xetHash   15419d0136d9ace150d971ae88c341f541feeaca745b84d9e7f23b546c53d496   <- what ETag returns
  oid       208b97cfe6241324312f929e078ac4cc136ff3d9                          <- git blob sha1
```

`lfs.oid` is what a hash comparison must use. `hf_paths_info.py` exists only to
return that pair per revision, and both traps are written in its header so the
next agent does not repeat them. A plain git file has no `lfs.oid` at all — its
`oid` is a git blob **sha1**, a different digest again; `hf_paths_info.py` labels
it `git-oid` rather than handing it out as a sha256.

---

## 2. What actually changed, per tensor

The 31 `mtp.*` tensors live in `model-00031/32/33-of-00033.safetensors` (8 + 9 +
14). Whole-file identity, from `paths-info` at the init and at the 12-07
revision — the shards were replaced **in place, same sizes**:

| shard | size (B) | init `lfs.oid` | **12-07 `lfs.oid`** |
| --- | ---: | --- | --- |
| model-00031 | 3 990 681 344 | `9e8e75e7…` | `666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3` |
| model-00032 | 3 983 571 640 | `8b1e94ae…` | `38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24` |
| model-00033 | 1 775 812 056 | `f0a4425c…` | `2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e` |

Within those shards, **every one of the 31 tensors changed** — sha256 of each
tensor's byte range at the init revision versus the same range in our copy
(`hf_tensor_hash.py` vs `local_tensor_hashes.py`): **0 identical / 31 different**.
The first five, as illustration:

| tensor | init sha256 | 12-07 sha256 |
| --- | --- | --- |
| `mtp.fc_embedding.weight` [2048,2048] | `70f96a03…` | `568a6547…` |
| `mtp.fc_hidden.weight` [2048,2048] | `ce2ea092…` | `d9f58999…` |
| `mtp.layers.0.mlp.experts.gate_up_proj` [256,1024,2048] | `a47dff67…` | `8ccb949c…` |
| `mtp.layers.0.mlp.experts.down_proj` [256,2048,512] | `77297856…` | `e58f7a94…` |
| `mtp.layers.0.self_attn.q_proj.weight` [8192,2048] | `6ceb7208…` | `a889bfdf…` |

31 tensor byte ranges, 1 717 249 536 B total (1.72 GB): the update is a
re-export of the whole drafter block, not a patch of a few tensors.

## 3. The format did not move

* **Names, shapes, dtypes**: identical, read from the safetensors headers of both
  revisions with HTTP Range requests (a header is ~23-45 KB, not 4 GB):
  8 + 9 + 14 tensors at both, every `BF16`, every shape equal. The experts are
  the fused rank-3 `[256,1024,2048]` / `[256,2048,512]` layout the gfx90a W4A8
  seam expects (`tools/rebase-prep/w4a8-qwen4/FORMAT.md`).
* **`model.safetensors.index.json` is byte-identical** at both revisions
  (`sha256 0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`),
  and equals our local copy: same weight map, same shard assignment.
* **No new file, no removed file**: 55 files at every revision; the 12-07 commit
  changed the 3 shards, the READMEs, `config.json`, `encoding_qwen4.py`,
  `tokenization_qwen4.py`, and added `LICENSE`/`README-tokenizer.md`.
* **`config.json` has no MTP change**: the only key that differs between init and
  `c93e56b8` is `transformers_version` (`5.8.0.dev0` → `5.26.0.dev0`).
  `text_config.mtp_num_hidden_layers = 1`, `text_config.mtp.num_hidden_layers = 1`,
  `mtp_use_dedicated_embeddings = false`, `mtp.mtp_use_hidden_state_from_layer =
  null` — unchanged, and there is still **no `num_nextn_predict_layers`** key.
  So `Qwen4ExpMTP`, the int4 expert path and the loader mapping in this fork need
  **no** change.

## 4. Our BF16 copy is the updated revision

`/srv/models/Qwen4-35B-A3B` on `aragorn`. Its download metadata
(`.cache/huggingface/download/*.metadata`) records `c93e56b88723044caa5fb44d752795e41f7a0cc8`
for **every** file, with download timestamps `1796778792…1796779637` = 2026-12-09
02:13-02:27 (Europe/Paris) — i.e. after both commits.

Whole-file sha256 of the local shards, versus `lfs.oid` at each revision:

| shard | local sha256 | = 12-07 `lfs.oid`? | = init `lfs.oid`? |
| --- | --- | --- | --- |
| model-00031 | `666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3` | **yes** | no |
| model-00032 | `38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24` | **yes** | no |
| model-00033 | `2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e` | **yes** | no |

`config.json` (`14f1a743…`), `generation_config.json` (`fd7aeda4…`) and
`model.safetensors.index.json` (`0e83dee4…`) match `c93e56b8`'s content sha256 too.
Byte ranges sampled straight from `huggingface.co` at offsets 0 / 200 MB / 800 MB /
last MB of `model-00033` are identical to ours, and the last MB is exactly where
the init revision differs — that is the cheap discriminator that first pointed
the right way (`2c62…` in a first, wrong `dd` invocation was a bad offset, not a
difference; the corrected read is what the table above states).

## 5. Our W4A8 checkpoint's MTP is derived from those bytes

`/srv/models/Qwen4-35B-A3B-W4A8` (33 shards, built 2026-12-09 13:57-13:58, after
the 02:27 download; the campaign command line is
`session_harness.py --model /srv/models/Qwen4-35B-A3B-W4A8 --src /srv/models/Qwen4-35B-A3B`,
and `--src` defaults to that path, `session_harness.py:327`). Its index carries **33** `mtp.*` names = the 31
bf16 names **+** `mtp.layers.0.mlp.experts.{gate_up,down}_proj_scale`.

Two independent instruments:

**(a) per-tensor sha256, shell-side, no Python on the node**
(`local_tensor_hashes.py`): of the 31 shared names, **29 are byte-identical
between the BF16 checkpoint and the W4A8 checkpoint** (the bf16 passthrough
tensors), and the 2 that differ are exactly the two experts, which are `I8` in
the W4A8.

**(b) exact re-quantisation** (`verify_mtp_provenance.py`, which imports
`quantize_qwen4_w4a8.py`'s own `f32_to_i8_codes` — deterministic numpy: group-128,
`scale = max|w|/7`, clamp ±7, one int8 byte per code):

| tensor | codes | differing codes | scales | dequant max abs diff |
| --- | ---: | ---: | --- | ---: |
| `mtp.layers.0.mlp.experts.down_proj` | 268 435 456 | **0** | bit-identical (max rel diff 0.0) | **0.0** |
| `mtp.layers.0.mlp.experts.gate_up_proj` | 536 870 912 | **0** | bit-identical (max rel diff 0.0) | **0.0** |

805 306 368 codes, zero differences; codes in `[-7, 7]` on both sides, so no
clamping asymmetry either. **The W4A8 MTP block *is* the 12-07 update,
quantised.**

## 6. Controls — the instrument was shown to be able to say "no"

| control | result | what it rules out |
| --- | --- | --- |
| our W4A8's 31 `mtp.*` vs the **init** revision's tensor sha256 | **0 identical / 31 different** | the comparison is not vacuous: the same names, compared the same way, do differ when the bytes differ |
| the same 29 bf16 tensors, BF16-copy vs W4A8 | 29/29 identical, two instruments (byte compare + sha256) | a passthrough claim that hinges on one code path |
| W4A8-V2's 29 bf16 `mtp.*` vs the same BF16 | 29/29 identical (`V2`'s index file is byte-identical to `W4A8`'s; its `config.json` adds only `w4a8_weight_layout: "v2"`) | the two checkpoints on the node do not disagree about the MTP block's bf16 part |
| experts, codes vs a *different* quantisation layout | `V2`'s experts: **scales bit-identical**, but 232 854 493 / 268 435 456 codes differ (86.8 %) on `down_proj` and 466 478 888 / 536 870 912 (86.9 %) on `gate_up_proj` — i.e. coherent with the tile-transposed packing its `config.json` declares (13 % match ≈ the 1-in-8 chance level for reordered nibbles; the group max is packing-invariant, so the scales survive), while v1's own codes match at **100 %** | the code comparison discriminates: same source, same instrument, a re-ordered layout is caught, and the verdict on v1 is not a tautology |

## 7. What this does not say

* It does **not** re-measure acceptance, and it should not: the 28.5 % at
  temperature 1.0 (41 % at temperature 0, 7-9 % at position 1 of K=2) in
  `research/mtp/REPORT.md` §3 was measured on `/srv/models/Qwen4-35B-A3B-W4A8`
  whose `mtp.*` we have just shown to be the 12-07 bytes. A new run would measure
  the same weights.
* It does **not** claim the rest of the checkpoint is current: only the three
  shards that carry `mtp.*` (plus `config.json`, `generation_config.json`,
  `index.json`) were hashed against HF. Shards 1-30 were not verified here, so
  "the target model's weights are up to date" is **NON VÉRIFIÉ** in this report.
* It does **not** say the update was useless. It says the update is *in*, so the
  acceptance we measured is the acceptance of the new drafter — which is the
  useful statement for whoever reads the MTP report next, and it moves the
  explanation to the places that report already names (the 6..8-row dense-GEMM
  band, `get_top_tokens`, the cost of a draft step), not to the weights.

## 8. Reproducing

```bash
# revision history and head
uv run --no-project python tools/w4a8-mtp/hf_revisions.py Qwen/Qwen4-35B-A3B --commits 25
# per-file content sha256 at each revision (trap 2: lfs.oid, never the ETag)
uv run --no-project python tools/w4a8-mtp/hf_paths_info.py Qwen/Qwen4-35B-A3B \
  --revs 42b50dc5d504,e45bb9529f2e,c93e56b88723 --all
# the mtp tensor names, shapes and dtypes at a revision (header Range reads only)
uv run --no-project python tools/w4a8-mtp/hf_mtp_provenance.py headers Qwen/Qwen4-35B-A3B c93e56b88723
# per-tensor hashes at a revision (~1.7 GB streamed, nothing written)
uv run --no-project python tools/w4a8-mtp/hf_tensor_hash.py Qwen/Qwen4-35B-A3B 42b50dc5d504
# per-tensor hashes of a checkpoint on the node (hashes run on the node)
uv run --no-project python tools/w4a8-mtp/local_tensor_hashes.py /srv/models/Qwen4-35B-A3B
# provenance of a W4A8 checkpoint against a bf16 source (streams ~2.4 GB over ssh)
uv run --no-project --with numpy python tools/w4a8-mtp/verify_mtp_provenance.py \
  --src /srv/models/Qwen4-35B-A3B --cand /srv/models/Qwen4-35B-A3B-W4A8-V2 --skip-experts
```

The unmodified JSON behind every number above is committed in
`research/mtp/weight-update-digests/` (32 KB), one file per run, with the command
that produced it.
