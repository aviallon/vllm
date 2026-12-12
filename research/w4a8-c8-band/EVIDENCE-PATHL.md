# Evidence index — path L / path I (2026-12-12)

| item | where |
|---|---|
| gate rows, 11 families x n=1/4/8 x 5 arms, fp32 oracle | `evidence-c8-gate-5/gate_l.json` |
| the same, readable | `evidence-c8-gate-5/gate-summary.txt` |
| the gate session | `tools/w4a8-c8-band/specs/c8-gate-5.toml` (session `c8-gate-5`) |
| the three-arm serving session | `tools/w4a8-c8-band/specs/c8-ab-5.toml` (session `c8-ab-5`) |
| per-arm aiperf exports, serve logs (KV cache lines), 2 rocprofv3 traces, decprobe logs | node: `/srv/gpu-test-sessions/gpu-test-c8-ab-5/` |
| image | `…/vllm-gfx90a:v0.31.1rc0-a060728ea8-justai134` (manifest `sha256:ff3a7e4f…`) |
| artifact proof | `_rocm_C` carries `dense_gemm_l_kernel` (20 refs) and `dense_gemm_i_kernel` (20); image gates 1L/1I |
| int8 format research | `REPORT-PATHL-INT8.md` |
| the split-K defect and its fix | `REPORT-PATHL.md` §3, commit `a060728ea8` |

Not kept in the repo: the rocprofv3 traces (tens to hundreds of MB) and the
aiperf artifact trees, both regenerable from the two specs above.
