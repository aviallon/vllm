# Prod `justai149`, revision 5 — applied and coherent

Applied 2026-12-13 16:36:38 Europe/Paris (helmfile `sync`, `--wait=false`),
release `vllm-qwen4-w4a8`, namespace `vllm`, **revision 5** (was 4 on
`justai143`). The `diff` before applying showed exactly one changed line — the
container image.

## 1. What is running

pod `qwen4-35b-a3b-w4a8-kserve-7d96575bd4-z7bfm`, `1/1 Running`, ready.

```
image: y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:
       v0.31.1rc0-75ab820b7c-justai149
       @sha256:003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8
```

The version string in the log is `0.31.1rc0+6842863e69` — the **base** commit,
because the release is a thin overlay. The identity is therefore the files.

## 2. The seven files, inside the running pod

`kubectl exec … sha256sum`, compared against `git cat-file blob 75ab820b7c:<path>`:

| file | sha256 in the pod | = the blob at `75ab820b7c`? |
|---|---|---|
| `vllm/envs.py` | `3ad34ac2f081…` | yes |
| `kernels/triton/fused_sigmoid_gate_mul.py` | `3c8faaa40ad0…` | yes |
| `model_executor/models/qwen3_moe.py` | `13824cc487fc…` | yes |
| `model_executor/layers/fused_moe/modular_kernel.py` | `99dff12add01…` | yes |
| `models/qwen4_exp/amd/model.py` | `68c3b82b7016…` | yes |
| `models/qwen4_exp/amd/hyperconnection.py` | `333ebf6e6701…` | yes |
| `models/qwen4_exp/amd/ops/hc_ar.py` | `3b914418d8ff…` | yes |

## 3. The fused seam is on the wire, and it falls back where it should

```
(Worker_TP0 pid=971) INFO 12-13 15:38:48 [hc_ar.py:323] hc_combine_norm_ar
  two-launch chain above the fused regime (one-shot; shape=(4096, 2048)):
  cells 16384 > comm cells 128 (fused regime)
(Worker_TP1 pid=970)  … same on rank 1
(Worker_TP0 pid=971) INFO 12-13 15:38:52 [hc_ar.py:323] hc_combine_norm_ar
  path ACTIVE (one-shot; shape=(2, 2048))
(Worker_TP1 pid=970)  … same on rank 1
(EngineCore pid=722) INFO 12-13 15:39:03 GPU KV cache size: 3,694,164 tokens,
  Maximum concurrency for 1,048,576 tokens per request: 3.52x
```

i.e. the decode path (2 rows) uses the fused kernel and the 4 096-row chunked
prefill takes the documented fallback — the same two lines the benchmark
sessions printed.

## 4. Coherence on the deployed service

Port-forward to `svc/qwen4-35b-a3b-w4a8-kserve-workload-svc:8000`,
`decprobe --mode stats` (greedy, 12 tokens, the campaign's eight products):

| n | correct |
|---|---|
| 1 | 1/1 |
| 4 | 3/4 |
| 8 | **7/8** |
| 16 | 14/16 |

Every miss is the same single product (`19*21 → 409`), the deterministic slip
§5 of `BENCH-THREE-IMAGES.md` documents in every arm; nothing collapsed and no
answer was charabia. (One rep each, so these are one draw per n, not the
two-rep battery.)

`longgen` (500 tokens, prose task): `distinct_4grams=0.990`, longest repeated
tail 0 chars, per-window distinct 1.0/1.0, `LONGGEN_VERDICT COHERENT`; a
synthetic loop built from that text flags at 0.247, so the instrument
discriminates. `determinism: two identical requests -> same=False` is expected:
prod serves with `--generation-config=auto`, i.e. not greedy.

Artifacts: `probe/*.json` in this directory (the full battery, every answer).
