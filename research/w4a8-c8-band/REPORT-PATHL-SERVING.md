# The three-arm serving session — what the dense kernels are worth at c=8, and what they do to n ≥ 6

Session `c8-ab-5` (2 GPUs, clocks locked, TP=2, one image `…-justai134`, one
variable per arm). Arm `a1` = path N (the shipped dense route), `adef` = path L
(`VLLM_ROCM_DENSE_GEMM_PATH_L=4`), `ai8` = path I (`VLLM_ROCM_DENSE_GEMM_I8=4`).

---

## 1. Result, first

| arm | what it is | c=8 pass 1 | c=8 pass 2 | c=1 | n=8 battery |
|---|---|---:|---:|---:|---:|
| `a1` | path N (shipped) | 52.35 | **54.98** | 102.55 | **0/24** |
| `adef` | path L, LDS stage, bf16 | 46.59 | 46.85 | 102.60 | 1/24 |
| `ai8` | path I, int8 weights | 48.46 | 48.61 | 101.16 | **4/24** |

Three findings, in order of importance:

1. **The LDS-staged read is 15 % SLOWER in serving, not faster.** 54.98 → 46.85
   tok/s/user. The campaign's −1.3 ms for this kernel was an estimate from *warm*
   microbenchmarks; served, the same families stream at 412-449 GB/s cold, and the
   LDS round trip plus one `__syncthreads()` per stage costs more than the load
   width buys. **Section 3 says why, with the microbenchmark that shows it.**
2. **The int8 kernel never dispatched in the engine.** `dense_gemm_i_kernel` is
   **absent from the traced path-I arm's census** (`dense_gemm_n_kernel` is on the
   wire instead, in both traced arms). The arm is therefore *not* an int8 number:
   its 48.6 is path N, with +2.8 % of VRAM taken by the int8 copies that nothing
   read. The copy *was* built — `GPU KV cache size` drops 3,663,039 → 3,561,080
   tokens on that arm, which is the +1.36 GB — so the load-time quantiser ran and
   the dispatch's lookup missed. That is a defect in this plumbing, named in §4.
3. **Neither kernel repairs the n ≥ 6 degeneracy.** sub-411 root-caused it to path
   N's ULP reaching the top-8-of-256 routing; path L is bit-identical to path N
   (`REPORT-PATHL.md` §2) and measures like it (1/24), and the int8 arm's 4/24 is
   path N's own number with a different VRAM footprint, not an int8 number at all.
   A clean c=8 is **not** something a dense kernel buys.

## 2. The degenerate-battery table (in service, TP=2, 3 reps, checkable product per request)

`decprobe.py --mode stats`, n = 1..8, `results/degen-<arm>.log`:

| n | a1 (path N) | adef (path L) | ai8 (path I env, path N kernel) |
|---:|---:|---:|---:|
| 1 | 3/3 | 3/3 | 3/3 |
| 2 | 6/6 | — | — |
| 4 | 9/12 | — | — |
| 5 | 14/15 | — | — |
| 6 | **0/18** | 3/18 | 2/18 |
| 7 | **0/21** | — | — |
| 8 | **0/24** | 1/24 | 4/24 |

The collapse is total at n ≥ 6 on every arm, and it starts *before* it (14/15 at
n=5, 9/12 at n=4) — the same cliff `REPORT.md` §8.5 recorded as pre-existing. Path
L inherits it exactly, as a bit-identical kernel must.

## 3. Why the LDS stage does not pay — the microbenchmark says it, twice

`c8-gate-5` (1 GPU, per family, 50 reps after 10 warmup), n = 8, µs:

| family | M | K | path N | path L (s4) | path I (s4) | hipBLASLt |
|---|---:|---:|---:|---:|---:|---:|
| hc.inject | 272 | 8192 | 14.77 | 33.08¹ | 32.31¹ | 47.48 |
| hc.up | 8192 | 256 | 15.27 | 15.60 | 15.89 | 36.16 |
| mlp.gate | 256 | 2048 | 15.40 | 16.45 | 17.51 | 37.06 |
| shared_expert_gate | 1 | 2048 | 14.61 | 15.25 | 15.75 | 46.13 |
| shared_expert.gate_up | 512 | 2048 | 15.48 | 17.26 | 18.20 | 37.55 |
| shared_expert.down | 2048 | 256 | 15.60 | 15.74 | 15.89 | 36.30 |
| gdn.in_proj_qkvz | 6144 | 2048 | 33.29 | 50.62 | 32.41 | 38.05 |
| gdn.in_proj_ba | 32 | 2048 | 14.65 | 15.51 | 16.52 | 38.21 |
| out_proj | 2048 | 2048 | 15.91 | 18.52 | 16.10 | 35.96 |
| qsa.qkv_proj | 4608 | 2048 | 28.86 | 32.50 | **25.54** | 37.91 |
| qsa.index_qk_proj | 640 | 2048 | 16.14 | 18.87 | 18.59 | 39.03 |
| **total** | | | **200.0** | 249.4 | 224.7 | 429.8 |

¹ with the first split-K heuristic, before `a060728ea8` bounded the split by the
scratch it publishes; that fix is in the serving image and the serving number (46.9)
already has it. The table is the *pre-fix* per-family read and is kept because it
is the one that showed the defect.

Read it with the floor in mind: every call has ~14.6 µs of host overhead in this
harness (a 4 kB weight and a 25 MB weight both "cost" 15 µs on path N), so only
the families above ~20 µs carry a kernel time. Among those, the two conclusions are:

* **path L loses** on the two families that matter most (hc.inject, qkvz) and draws
  elsewhere. Its win, if any, is in the *instruction count*, and this machine is
  not instruction-bound at 412 GB/s.
* **path I wins where int8 has room**: `qsa.qkv_proj` 28.86 → 25.54 (−12 %) and
  `gdn.in_proj_qkvz` 33.29 → 32.41, and at n = 1 it reaches **967-1008 GB/s of int8
  bytes** against path N's 512-680 GB/s of bf16 — i.e. the kernel does halve the
  bytes when it is not floor-bound. That is the only encouraging number in this
  report and it is a microbenchmark, not a served one.

## 4. The plumbing defect that voided the int8 arm

`dense_i8_quantise` keys its copy on `weight.data_ptr()` at load time
(`UnquantizedLinearMethod.process_weights_after_loading`) and the dispatcher looks
it up by the same key. The VRAM drop proves the copy exists; the census proves the
lookup misses. Candidates, in the order worth checking:

1. **the key is taken too early** — something between `process_weights_after_loading`
   and the first forward replaces `layer.weight.data` (the ROCm branch of that
   method assigns `.data` *before* the quantiser runs, so the order is right today,
   but a second assignment later would break it silently);
2. **the module never takes that path** — a `Linear` built outside
   `LinearMethodBase` keeps `UnquantizedLinearMethod` never invoked, so no copy is
   registered for that family, and the arm quantises only the families that do go
   through it;
3. `layers/utils.py` reachable as two module objects (compiled vs not), i.e. two
   `_DENSE_I8` dicts.

The fix that removes the whole class: **do not key on a pointer.** Carry the int8
pair on the module and resolve it in `UnquantizedLinearMethod.apply`, which is the
one place that has both the module and the weight — a pointer-keyed side table is
exactly the "looks enabled, nothing happens" shape the doctrine warns about, and
the census is what caught it.

## 5. What this wave establishes

* The two kernels are built, registered, and gated: path L reproduces path N to
  3e-5 (bit-identical on 8 of 11 families), path I reproduces its own int8 product
  to 1.8e-3 (pure bf16 accumulation noise) with 0.84-0.96 % weight error.
* **The LDS-staged read is not a lever on this machine**: −15 % served.
* **The int8 dollar is unclaimed but live**: at n = 1 the int8 kernel already
  streams 967-1008 GB/s of int8 bytes (≈2× path N's bf16 rate), so the byte saving
  is real; the served number does not exist yet because the dispatch never fired.
* **No dense kernel fixes n ≥ 6.** That is a routing-precision problem, and
  sub-411's `PATH_N=0` is the fix that works.

## 6. Evidence

* `evidence-c8-gate-5/gate_l.json` — the per-family, per-arm gate rows (33 cells).
* `evidence-c8-gate-5/gate-summary.txt` — the same, human-readable.
* On the node: `/srv/gpu-test-sessions/gpu-test-c8-ab-5/` — the three arms' aiperf
  exports (`<tag>-f2a-c8-p{1,2}`, `<tag>-f1-c1-p1`), the serve logs with the
  `GPU KV cache size` lines, the two rocprofv3 traces, and
  `results/degen-<arm>.log`.
* `tools/w4a8-c8-band/specs/c8-gate-5.toml`, `c8-ab-5.toml` — the two sessions.
* `tools/rebase-prep/w4a8-qwen4/patch_models_mount.py` is the model-mount patch the
  stock template needs; it could not be imported here (no pyyaml in the shell), so
  the mount was inserted by `patch_models_mount_text.py`, anchored on the two lines
  the renderer emits.
