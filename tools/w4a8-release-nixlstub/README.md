# `justai6` (nixl stub) and `justai7` (ROCr named socket) — build and proof

**`justai6` is built, verified, pushed and usable today. `justai7` is NOT: the
source it was built from has the wrong ABI — see "the blocker" below.**

## `justai6` — the `nixl` stub

`npm`-style problem, python packaging: the ROCm wheels of NIXL install the package as
`nixl_rocm`, the CUDA ones as `nixl`. vLLM does not care (it looks the name up
itself), but KServe's prefill/decode templates only inject `--kv-transfer-config`
when `python -c "import nixl"` succeeds — so a P/D pair on this image boots with
"P/D KV transfer stays disabled" and transfers nothing, silently.

    ./Dockerfile.stub   # FROM the release image + COPY nixl/
    ./nixl/__init__.py  # re-exports nixl_rocm, aliases nixl._api / nixl._bindings
    ./verify-stub.sh    # base vs stub: same version, same python surfaces, import works

Pushed as
`y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-c35e338b18-justai6`
`@sha256:331b6a7d6ec22db3d78f81067380790e99a4364aa2449d4d87f7c596c6d9442d`.

Proven in cluster (2026-12-15, trial `vllm-qwen4-w4a8-pd`): with the flag removed from
`VLLM_ADDITIONAL_ARGS`, the decode engine logged

    [kv-transfer] NIXL available, enabling NixlConnector (kv_consumer)

and `kv_transfer_config` came from KServe, not from us.

## `justai7` — the ROCr named-socket runtime (BLOCKED)

The KV transfer's dmabuf path publishes each HSA IPC server on an ABSTRACT unix
socket (`sun_path[0] = 0`). Abstract sockets are per network namespace, so two PODS
cannot reach each other; the transfer falls back to host staging (~1 GB/s measured).
Naming it `/dev/shm/xhsa<pid>` — on the /dev/shm the pair shares, with `hostPID` so
the pid means the same thing on both sides — is what `justai13` shipped for the
ROCm-7.2.3 stack and what takes the transfer to ~30 GB/s.

The 7.2.3 patch had to be adapted: in ROCr 1.21.0 the abstract-socket detail moved
from `runtime.cpp` into `util/lnx/os_linux.cpp`. `patches/rocr-named-socket-1.21.0.patch`
(vllm-meta) is that adaptation, and `build-rocr.sh` builds it — the result does
contain `/dev/shm/xhsa%i`.

**The blocker:** the image's ROCr is NEWER than any published tag. Its
`libhsa-runtime64.so` exports `hsa_amd_signal_create_v2`, which neither
`therock-10.1` nor `therock-10.2` defines (both still say `get_version("1.21.0")`),
and the image's `libamdhip64.so.7` needs it:

    OSError: .../_rocm_sdk_core/lib/libamdhip64.so.7:
      undefined symbol: hsa_amd_signal_create_v2, version ROCR_1

So a library built from those tags crashes torch at import and was NOT shipped.
Next step: take TheRock's PINNED commit for `rocm-sdk-core 10.1.0` (not the release
tag), re-run `build-rocr.sh` with `SRC`/`TAG` pointing at it, and only then build
`Dockerfile.rocr`.
