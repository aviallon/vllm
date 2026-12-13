# Prod pin for the fused AR seam — prepared, NOT applied

`justai149` is the image the item-2 wave produced. It is **not deployed**: a live
service re-deploy is the operator's decision, and prod stays on `justai143`
until that go.

## The exact pin

```yaml
# aragorn/helmfile/values/vllm-qwen4-w4a8.yaml, `image:`
  tag: "v0.31.1rc0-75ab820b7c-justai149"
  digest: "sha256:003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8"
```

* vllm commit: `75ab820b7c` on `gfx90a` (fast-forward from `056e421556`)
* registry: `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a`
* the digest is the **manifest** digest, proved by pulling it back **by
  reference** in the build (`evidence-hcar-75ab820b7c/registry-digest-*.txt`);
  the image ID `sha256:48d2ddba8afb…` is NOT a reference and must not be used
  (that mistake cost a session: see REPORT-ITEM2 §6)
* overlay: 4 Python files on `justai143`'s digest — `envs.py`,
  `models/qwen4_exp/amd/{model,hyperconnection}.py`, and a new
  `models/qwen4_exp/amd/ops/hc_ar.py`. No csrc, no wheel.

## What changes in the step, and what does not

| | justai143 (now) | justai149 |
|---|---|---|
| `_hc_combine_norm` + `cross_device_reduce_1stage` per decode step | 2 launches a site, 41 sites | **1 launch**, the fused `_hc_combine_norm_ar_kernel` |
| kernel time, per site | 12.64 µs (8.48 AR + 4.16 combine) | **10.08 µs** |
| wall time | — | neutral within ±0.4 % (see REPORT-ITEM2 §4) |
| numerics | — | bit-identical (`out` and `y`) on 48 shapes |
| switch | — | `VLLM_HC_AR_FUSION` default 1; **`0` restores `justai143`'s chain exactly** |

The last line is the rollback: the control arm is one environment variable, no
image change needed. If the step regresses on prod, set
`VLLM_HC_AR_FUSION=0` in the service env before rolling back the image.
