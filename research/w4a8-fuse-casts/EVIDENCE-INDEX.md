# Evidence index — W4A8 c=1 fp32 accounting (session `qwen4-w4a8-c1f32-12`)

One session, 2026-12-11 18:18–18:35 UTC, image `justai127`, TP=2 on 2×MI210.
Report: `REPORT.md`, beside this file.

## In this directory (small, committed)

| file | what it backs |
|---|---|
| `gpu-test/specs/qwen4-w4a8-c1f32-12.toml` | the exact session that ran (flags, env, phases, host mounts) |
| `gpu-test/specs/done/qwen4-w4a8-c1f32-12-20261211T183550Z.toml` | the renderer's own archive of what was applied |
| `gpu-test/payload/profile_client.py` | the phased client, with the **A2** accounting phase added (isl 64, osl 256) |
| `gpu-test/payload/kernel_census.py` | the census, with the 4-phase tail labelling |
| `gpu-test/make_session.py` | renders the TOML; documents the dropped F3 prefill and the env decision |
| `evidence/step-budget-c1.json` | the per-family table of `REPORT.md` §3.1, machine-readable |
| `evidence/session/kernel-census.json`, `.txt`, `census.txt` | the census's own per-segment per-kernel calls + µs (7 segments) |
| `evidence/session/client-w4a8.log` | the client's per-request token counts and decode/ITL — the step count (510) and the profiled ITL (19.21 ms) come from here |
| `evidence/session/f1-c1.json`, `f2-c8.json` | the **unprofiled** aiperf exports: 89.59 tok/s/user at ITL 11.162 ms (the real step), 45.00 at c=8 |
| `evidence/session/serve-w4a8-plain.log` | the unprofiled serve's log: `moe | 40 | Gfx90aW4A8Int8Experts` (l.101), `dense GEMM path N ACTIVE … n=6..8` (l.133-136), KV cache, JIT-during-inference warnings |
| `evidence/session/session.log` | the whole session script's output (identity, canary, rocprofv3 format discovery, greedy battery, forms, census, summary) |
| `evidence/session/greedy.json` | 8/8 non-empty coherent completions (the arm is not broken) |
| `evidence/session/rocprof-canary.txt` | which rocprofv3 output formats this image accepts (`-f csv rocpd`), and that `-%p` yields no CSVs → one trace file for both ranks |
| `evidence/session/clocks-prof-loaded.txt`, `clocks-after.txt` | rocm-smi before/after, clock lock held (sclk 1700 / mclk 1600) |
| `evidence/step_budget.py`, `analyze_full.py` | how §3.1 was computed from the raw trace (re-runnable in ~3 min) |

## Outside the repo (bulky)

Home: **`~/.local/share/w4a8-fuse-casts-evidence/`**

| file | size | what it backs |
|---|---|---|
| `trace-kernel.csv.xz` | 26 MB | the full rocprofv3 kernel trace, 1 893 200 dispatches (498 MB uncompressed), xz -1. Regenerate: `xz -dc` into `evidence/results/prof-w4a8/serve-w4a8_kernel_trace.csv`, then run `evidence/step_budget.py`. |
| `step-budget-c1.json` | 4 KB | copy of the analysis output |

Still on the node, **not** pulled: `/srv/gpu-test-sessions/gpu-test-qwen4-w4a8-c1f32-12/`
— kept there by `gpu-test-session.sh done`. It holds the 4.2 GB
`serve-w4a8-prof.log`: rocprofv3's own tool output went to the serve's log file
because the harness launches the profiler around `vllm serve` with a single
redirect, so the profiled serve's *vLLM* log is buried inside 4.2 GB of profiler
text. The unprofiled log (`serve-w4a8-plain.log`, 69 KB) is what this evidence
uses for engine-side facts. If the profiled log is ever needed, it must be
filtered on the node, not transferred.

## What is NOT in this evidence set

* no trace from `justai124`, so the `gemms 16.5 % → 10.0 %` reconciliation of
  `REPORT.md` §7 stays a hypothesis;
* no unprofiled kernel-level counter, so the per-kernel µs are shares rescaled to
  the real step, not direct measurements (see §3);
* no kernel microbench: this mission changed no kernel code and none was compiled.
