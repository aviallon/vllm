# Wave-15 (BM=1) kernel: integration record

Branch `w4a8-bm1-integration-v1` → `gfx90a`. Every number below is quoted from
the session log named beside it, archived in `tools/w4a8-bm1/evidence/`.

## 1. What was vendored

| | |
|---|---|
| source | `w4a8-moe-gfx90a` branch `m1-target-v1` @ `6ba26cea161ef30bd7bf8d6624eacf208380b1ba` (wave 15) |
| file | `kernel/moe_w4a8.hip` |
| sha256 | `8ae2e285723de8cbad3b6a7298effe6a89e9334711f36f1401aa87fbd907215a` |
| landed as | `csrc/rocm/moe_w4a8_gfx90a_kernel.hip` (verbatim; the copy's sha256 is the same number, and the image build re-checks it — `evidence/session-art-8.log:20`, and the build log's `kernel gates OK`) |
| replaced | wave 12 @ `9276edf8d9`, sha256 `2168d5db…` |

The file changed by 1026 lines (wave 13 split-K, wave 14 the two GEMV kernels,
wave 15 the crossover measurement). Everything the wrapper calls
(`pick_block_m`, `pick_pipeline_separate`, `pick_bmode_auto`, `pick_waves`,
`gemm_combo_valid`, `dispatch_gemm`) is byte-identical between the two
revisions; the GEMM kernel gained two trailing parameters
(`int ksplit = 1, int* ks_done = nullptr`).

## 2. Who decides GEMV vs GEMM: the harness's `main()`, so the wrapper mirrors it

Read from the source, not assumed:

* the eligibility expression is inside `main()` of the standalone harness
  (`moe_w4a8.hip`, wave-15 §15.1): `MOE_GEMV_M1 && cfg.gemv && (M == 1) &&
  (total <= 8) && !separate && !reduce_bf16 && gemv_shape && !<any ablation>`;
* `main()` is dead code in a shared object (the file is `#include`d by the
  wrapper, which never calls it), and the expression is not factored into a
  helper the wrapper could call — so **the wrapper reproduces it** and launches
  `moe_gemv_up_kernel<GMAX>` / `moe_gemv_down_kernel` itself, exactly as the
  harness does (same grid, same 512-thread block, same arguments, same
  `sh_up = K + 64·(K/128+1)·4` shared-memory size);
* the Python seam needed **no change**: it already routes every M to the one op
  (`test_apply_routes_all_M_to_op`), and the op's signature is unchanged.

The band implemented is the **shipped** one (`M == 1 && total <= 8`), not
wave 15's recommendation. The report's own §15.7 says the `M <= 4` widening
"changes production behaviour on the M=2…4 rows" and "is left to the operator";
it is a three-line change to the eligibility expression, in the kernel
repository, not a side effect of vendoring. **M ≥ 2 therefore keeps the GEMM
path byte-for-byte**, and the M=8 row cannot regress by construction — the
trace below confirms which code ran.

## 3. Gates

### 3.1 CPU seam suite — `17 passed`

`tests/quantization/test_w4a8_int8_gfx90a_seam.py`, the same count sub-380 had
(packing parity, backend selection, routing, layout ids, packing shapes,
fallback config, CT scale registration).

### 3.2 The artifact, rebuilt in-pod (`evidence/session-art-8.log`)

* `BUILD_RC=0` — the vendored `.hip` compiles for gfx90a with the image's own
  hipcc (`AMD clang 23.0.0git`), not just syntax-checked;
* the harness prints its own decision:
  `gemv (M=1 streaming): ON (gate_up+silu+quant and down+reduce, 2 launches) —
  shape ok, gate_up batch 8 groups` at M=1, and `off (shape/band)` at M=8;
* **external fp64 reference** (`tools/verify_numeric_bf16.py`, `--rel-tol 1e-4`):
  * M=1 (GEMV): `VERDICT: PASS` — `G2 yq` 2048/2048 codes bit-identical (0 LSB),
    `G3 out vs R_exact` 5.82e-07 × rms (gate 1e-4), `G1 ys` 2.78e-07 (gate 1e-6);
  * M=8 (GEMM): `VERDICT: PASS` — `G2` 16384/16384 identical, `G3` 6.80e-07 × rms.

### 3.3 The seam, on the serving shape (`evidence/session-seam-12.log`)

* **op vs the seam's own reference, M=1 (GEMV band) and M=8 (control), at
  E=4/hidden=2048/inter=256/topk=8**: `rel_dev` 3.888e-07 and 4.142e-07 against
  the test file's own 1e-3 gate → `SERVE_SHAPE_VERDICT PASS`;
* **which kernel ran** (`rocprofv3 --kernel-trace`, external, both arms):
  * M=1: `moe_gemv_up_kernel<8>` n=23, `moe_gemv_down_kernel` n=23,
    `gemv_dispatches=46 gemm_dispatches=0`;
  * M=8: `moe_gemm_w4a8_kernel<16,2,4,…>` n=23 and `<16,1,4,…>` n=23,
    `gemv_dispatches=0 gemm_dispatches=46`.

### 3.4 Finding: the GPU integration suite cannot run at the default layout

Pre-existing, not introduced here (the V5-default commit `071af9df38` did not
touch this file, and the file skips without a gfx90a op, so CI never saw it):

* `run_op` called the op without `weight_layout`/`wpad`, i.e. with (v1, 0),
  while `pack_for_op` had packed the layout `w4a8_weight_layout()` selects — v5
  by default. Every call was refused: `w13 packed buffer is 557056 bytes but
  layout 0 with wpad=0 needs 524288`. Fixed here (assertions untouched) by
  handing the op the loader's own id and pad, as `Gfx90aW4A8Int8Experts` does;
* **still open**: with the call fixed, the suite's reference cannot read a v5
  buffer — `dequant_packed` assumes the V1 row-major shape (`[E, N, K/2]`) and
  the V1 shape assertions are hard-coded (`assert torch.Size([16, 4, 8704]) ==
  (16, 256, 128)`). `PYTEST_V5_RC=1`, six failures, all of that shape;
* the same assertions on a buffer the reference *can* read are green:
  `VLLM_W4A8_WEIGHT_LAYOUT=v1 → PYTEST_V1_RC=0` (6/6 pass at the same
  tolerances), and §3.3's serving-shape check passes at v1 for the same reason.
  So the arithmetic is right and the gap is the reference's de-tiler.

What is *not* covered anywhere above is the wrapper driving the v5 buffer
through the GEMV — it is covered end-to-end by the serving run (§4) and at the
kernel level by §3.2, which runs v5 throughout. Closing it properly means
implementing the layout's inverse in the test reference (the loader's own
`_to_w4a8_tiled` inverted), which is a change to the campaign's test, not to
the shipped path.

### 3.5 Finding: a session body travels as one argv element

A 154 KB session body never starts: `exec /bin/bash: argument list too long`
(MAX_ARG_STRLEN = 128 KiB), and with `ttlSecondsAfterFinished: 0` the pod is
deleted before its log can be read — the failure leaves **no evidence at all**.
The sessions therefore unpack their payloads from xz+base64 and the gates are
split in three (`make_sessions.py`).

## 4. Serving, TP=2, 2×MI210 (`evidence/session-serve-4.log`)

Image `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:
v0.31.1rc0-a95c896262-justai125@sha256:7a8f31d6b30c2da30873d1057a6793e74d538d9700b3fdec5a7b98096cd214e8`
(`vllm 0.31.1rc0+a95c896262`, `gfx90a:sramecc+:xnack-`, op schema with
`weight_layout`/`wpad`, `W4A8_LAYOUT: ('v5', 4, 512)`).

* engine healthy, KV cache 3,661,966 tokens;
* 5 greedy completions, all coherent: Paris / 17·23 / first primes / Au /
  ocean sentence; 0 empty;
* a 6,214-token prompt (chunked at 4,096, i.e. the separate pipeline) answered;
* latency, same protocol both arms (24 or 48 requests, 96 tokens, `ignore_eos`,
  one warm-up discarded): **c=1 (M=1 → GEMV) 63.83 out-tok/s, mean 15.67 ms per
  token, p50 12.58 ms; c=8 (GEMM) 315.68 out-tok/s, mean 25.25 ms per token.**

The c=1 figure is the row the wave-14 kernel is for. It is NOT compared
same-session against `justai124`: the earlier image's serving numbers come from
another day and protocol, so quoting a ratio would be an inter-session
comparison dressed as a measurement. What is proven here is that the M=1 row is
served by the GEMV (§3.3) and that the served generations are coherent.

## 5. Image

* tag `v0.31.1rc0-a95c896262-justai125`, descriptor tag `w4a8-bm1-e2e-a95c896262`;
* manifest digest `sha256:7a8f31d6b30c2da30873d1057a6793e74d538d9700b3fdec5a7b98096cd214e8`,
  config digest = local image id `sha256:866cf2f7b23e1e42ac03eac896bef443cf8b4726153d1e4d8d586cc40661d8a7`,
  47 layers / 16.93 GB;
* the registry proof checks that the `Docker-Content-Digest` header equals the
  sha256 of the manifest body it served and that both tags resolve to it;
* `justai122` (broken) and `justai124` untouched; `justai123` never existed.

Built on the workstation from `a95c896262`. The later commit `6dcc55a307`
touches `tests/` only, which is not packaged in the wheel, so the shipped
runtime is byte-identical and the image was not rebuilt.

## 6. Serving-behaviour notes

* the GEMV band requires `inter == 256`, `hidden % (128·GMAX) == 0`,
  `hidden % 128 == 0`, `hidden/32 <= 64`, `N % 64 == 0` and the fused atomic
  pipeline: at TP=1 Qwen4-35B-A3B (`inter` 512) the band is not reachable and
  the GEMM path runs, as before;
* `MOE_GEMV_M1=0` in the kernel or a build without the GEMV restores the
  wave-13 path; the wrapper reads `MOE_GEMV_M1` from the vendored file, so the
  switch and the code cannot disagree.

## 7. Reproducing

```bash
# image (workstation; context = git archive of the branch, wheel built at -O3)
cd tools/w4a8-wave12 && NN=125 PUSH=1 ./build-wave12.sh

# sessions (payloads are xz+base64; `render_patch.py` adds the /srv/models
# hostPath the stock template does not carry — without it the serving session
# dies on "config.json absent", which is what happened on the first attempt)
IMG=y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:\
v0.31.1rc0-a95c896262-justai125@sha256:7a8f31d6b30c2da30873d1057a6793e74d538d9700b3fdec5a7b98096cd214e8
python3 tools/w4a8-bm1/make_sessions.py --image "$IMG" --only art   # + seam, serve
cd ~/Programing/Pro/aragorn
scripts/gpu-test-session.sh render <spec.toml> > /tmp/s.yaml
uv run --with pyyaml python \
  ~/Programing/Pro/vllm-meta/vllm-w4a8-bm1/tools/rebase-prep/evidence/gpu-validation/render_patch.py \
  < /tmp/s.yaml | kubectl --kubeconfig kubeconfig.yaml -n microbench apply -f -
scripts/gpu-test-session.sh done <name>     # archive + release the cards
```

The `art` spec is 120 KB because it carries the kernel itself; it is not
committed (only the generator is) — regenerate it from
`git -C ~/Programing/Pro/w4a8-moe-gfx90a show m1-target-v1:kernel/moe_w4a8.hip`
and the sha256 above. The `seam` and `serve` specs are committed beside this
file.
