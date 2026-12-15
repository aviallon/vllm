# `justai6` (nixl stub) and `justai7` (ROCr named socket) — build and proof

**Both are built, verified, pushed and in use: `justai6` proved the `nixl` stub and
`justai7` is what production runs since 2026-12-16, P/D, with `rocm_ipc`.**

## `justai6` — the `nixl` stub

`npm`-style problem, python packaging: the ROCm wheels of NIXL install the package as
`nixl_rocm`, the CUDA ones as `nixl`. vLLM does not care (it looks the name up
itself), but KServe's prefill/decode templates only inject `--kv-transfer-config`
when `python -c "import nixl"` succeeds — so a P/D pair on an image without it boots
with "P/D KV transfer stays disabled" and transfers nothing, silently.

    ./Dockerfile.stub   # FROM the release image + COPY nixl/
    ./nixl/__init__.py  # re-exports nixl_rocm, aliases nixl._api / nixl._bindings
    ./verify-stub.sh    # base vs stub: same version, same python surfaces, import works

Pushed as
`y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-c35e338b18-justai6`
`@sha256:331b6a7d6ec22db3d78f81067380790e99a4364aa2449d4d87f7c596c6d9442d`.

## `justai7` — the ROCr named-socket runtime

The KV transfer's dmabuf path publishes each HSA IPC server on an ABSTRACT unix
socket (`sun_path[0] = 0`). Abstract sockets live in the NETWORK namespace, which two
pods do not share, so cross-pod import cannot work and the transfer falls back to host
staging (0.8 GB/s measured). Naming the socket `/dev/shm/xhsa<pid>` puts it on the
filesystem the pair already shares (its dedicated `/dev/shm` hostPath), and `hostPID`
makes the pid mean the same thing on both sides.

**THE SOURCE IS THE WHOLE PROBLEM, and the library names it itself:**

    $ strings .../_rocm_sdk_devel/lib/libhsa-runtime64.so.1.21.0 | grep 'ROCR BUILD ID'
    ROCR BUILD ID: "1.21.0-local-build-4baa067"

`4baa067` = `ROCm/rocm-systems` **`4baa0670543683461635633d59c1f665c82a9fd8`**
(`projects/rocr-runtime`, `get_version("1.21.0")`). The published tags
`therock-10.1`/`therock-10.2` call the same `get_version("1.21.0")` but **predate
`hsa_amd_signal_create_v2`** — an image built from a tag dies on `import torch` with
`undefined symbol: hsa_amd_signal_create_v2, version ROCR_1`. Do not "fix" that by
patching the symbol table: take the commit.

    ./build-rocr.sh     # fetch $COMMIT (sparse, blobless), apply the patch, build ~4 min
    ./Dockerfile.rocr   # FROM justai6 + the patched .so in BOTH _rocm_sdk_{devel,core}

`build-rocr.sh` refuses to build a source tree that is not 1.21.0 or that lacks
`hsa_amd_signal_create_v2`, and its last three checks are the ones that matter:
`/dev/shm/xhsa%i` present, the build id naming the commit (`-dirty` = our patch), and
`hsa_amd_signal_create_v2@@ROCR_1` exported. `Dockerfile.rocr` repeats them at build
time **inside the image**, so a COPY that landed in the wrong directory fails the build
instead of shipping.

Provenance of the shipped library:

| | |
|---|---|
| build id | `1.21.0-local-build-4baa067054-dirty` |
| sha256 | `78f24f5c97b9cd0e025ab98b040e076feef995bf5c2948b647218bfa047e9f9b` |
| exported symbols | **283 — identical set to the wheel's runtime, zero difference** |
| image | `v0.35.0-c35e338b18-justai7` `@sha256:b9b535d1cace39906b9dee1cbd13aa89e4ed42beb22f85c7d71b1affcbfcfa80` |

Proof it is the file that RUNS (Kueue session `abi-justai7b`, 1 GPU, log in
`aragorn/research/qwen4-dpd-2026-12-15/evidence-abi-justai7b/session.log`):

    torch 2.14.0+rocm10.1.0   cuda available: True   MATMUL_OK
    MAPPED (_rocm_sdk_devel) sha256 78f24f5c…   has_named_socket True
    hipIpcGetMemHandle rc = 0
    /dev/shm/xhsa18   srwxr-xr-x   ← a socket FILE, not an abstract socket

What it buys, measured on a real P/D pair, same pair, only `UCX_TLS` changed
(`aragorn/research/qwen4-dpd-2026-12-15/RAPPORT-ROCM-IPC.md` §5):

| KV | `rocm_ipc` | host staging |
|---|---:|---:|
| 0.073 GiB | 87 ms | 421 ms |
| 2.25 GiB | 248 ms | 4 058 ms |
| 4.59 GiB | 429 ms | 6 560 ms |
| 9.40 GiB (500 k tokens) | 703 ms | (≈ 9.5 s) |

Fit: **14.3 GB/s** vs **0.8 GB/s**. UCX's own lane dump says why it is not 30 GB/s:
`rocm_ipc/rocm_ipc` is admitted on the **AM** lane intra-node, while `rma_am` — the
zero-copy bulk `put`/`get` — stays `tcp/eth0`. Requires `UCX_ROCM_IPC_MIN_ZCOPY=0`
(the wheel's NIXL 1.5.0 does not set it; our NIXL commit `9b33e38e` does).
