# `docker/justai/` — the release image, buildable from the release

Everything the production image contains is here, or in the tree this directory
is in. A checkout **at an annotated release tag**, a machine with podman and the
network are enough. The tag must point at the exact tip of the official
`origin/release/vX.Y.Z+justaiN`, and `origin/justai/ci:branches.yaml` must
validate every fold:

```sh
git switch --detach v0.35.0+justai1.29        # an annotated tag, not a branch name
docker/justai/build.sh                        # build + the identity gates
COMPARE_TO=<existing-image> docker/justai/build.sh   # + diff the two images
```

`RELEASE_BRANCH`, `RELEASE_SHA` and `BASE_VERSION` no longer exist as inputs;
there is no feature-branch override. A push is only accepted from the protected
`release-image.yml` workflow, which also emits the keyless in-toto attestation
of the pushed digest. That workflow requires four operator-reviewed evidence
digests (`numeric`, `census`, `degeneracy`, `aiperf`) plus the measured
candidate's digest and commit (which must equal the release tag commit), and
binds them into the predicate; `identityGates=pass` only means the image's own
technical identity gates passed, never that those four release validations were
skipped. `DRY_RUN=1` assembles and validates the context without building
anything.

The image is `v$BASE_VERSION-<sha10>-justai$NN`, `NN` free: the script asks the
registry (or the local store) and moves to the next numero instead of
overwriting a pushed tag. Evidence — the build log, the complete source
manifest, the installed-Python manifest, the attestation predicate, the gate
output, the censuses and the digest proof — goes to
`$EVIDENCE_ROOT/<sha10>-<tag>` (default `~/.local/share/justai-image-evidence`),
never to `/tmp`.

## What each piece is, and why it exists

| file | what it is |
|---|---|
| `Dockerfile` | five stages: `rocrbuilder`, `mooncakebuilder`, `rustbuilder`, `builder`, `final` |
| `build.sh` | attribution, context, a free tag, the build, the gates, the push |
| `verify_image.py` | the gates, run against the INSTALLED package (`identity`, `stub`, `rocr`, `mooncake`, `all`, `census`) |
| `compare_census.py` | diffs two censuses and names every difference that is not the commit moving |
| `ROCR-PIN` | the ROCr source pin: repo, commit, why not a tag, and what the build checks |
| `patches/rocr-named-socket-1.21.0.patch` | the named-socket fix, verbatim |
| `MOONCAKE-PIN` | the Mooncake source pin: repo, tag, the two costs each patch pays for, and what the build checks |
| `patches/mooncake-0001-hip-ipc-relocate-from-allocation-base.patch` | the HIP IPC allocation-base fix, verbatim |
| `patches/mooncake-0002-hip-ipc-across-pods-shared-shm.patch` | the shared-`/dev/shm` opt-in, verbatim |
| `nixl/__init__.py` | the stub module that makes `import nixl` work on ROCm |
| `check_cmake_nesting.py`, `check_sources_nesting.py` | the two source gates the build runs before `cmake` |

### `builder` — the tree's vLLM, compiled

`setup.py bdist_wheel` on the ROCm nightly the tree pins (`torch == 2.14.0`), with
`PYTORCH_ROCM_ARCH=gfx90a`, `VLLM_VERSION_OVERRIDE=0.35.0+<sha10>`. Six gates
run before the wheel, each for a defect a green build did not catch: the two
gfx90a kernel artifacts by sha256; the python surface of every integrated
feature; the gfx90a build wiring; the `CMakeLists.txt` nesting (two `endif()`
were lost when two features were folded beside each other, and `cmake` names a
line 300 away); the same defect class in `csrc/`; and `ruff --select F821`
(a `set_kernel_parameter(...)` call without its import built fine and died at
model load).

### `rustbuilder` — `vllm-rs` against the runtime image's glibc

The nightly carries no cargo, and the Rust frontend must run in the runtime image
(glibc 2.35), so it is built in `ubuntu:22.04` and the gate refuses a binary
whose highest `GLIBC_` requirement is above 2.35.

### `rocrbuilder` — the named-socket ROCr runtime

ROCr 1.21.0 from `ROCm/rocm-systems@4baa067054`, with
`patches/rocr-named-socket-1.21.0.patch` applied, built with `cmake`/`ninja`.
`ROCR-PIN` carries the reasoning; the short version is that HSA IPC published on
an ABSTRACT unix socket, two pods do not share a network namespace, so cross-pod
dmabuf import cannot connect and KV transfer falls back to host staging
(0.8 GB/s measured, 14.3 GB/s with the socket named). The built `.so` is gated on
its sha256 — byte equality with the library production runs — which is a real
gate because the build is reproducible.

### `mooncakebuilder` — the Mooncake HIP transport wheel

`kvcache-ai/Mooncake` at tag `v0.3.14` (which the two patches are cut against)
with `patches/mooncake-0001-*.patch` and `-0002-*.patch` applied, built by the
tree's own `scripts/build_wheel.sh` under `HIP_BUILD=1` after the `dependencies.sh`
upstream's release workflow runs. `MOONCAKE-PIN` carries the reasoning; the short
version is that stock `v0.3.14` transfers a KV block to the wrong GPU address and
still reports success (a HIP IPC handle covers the whole `hipMalloc` allocation,
not the sub-buffer `registerLocalMemory` was handed — which is exactly what
vLLM's caching allocator produces), and its locality gate compares hostnames, so
two pods of one machine that share `/dev/shm` fall back to TCP. `engine.so` is
gated on its sha256 — byte equality with the library the two-pod run proved —
which is a real gate because the build is reproducible.

The stage runs in `rocm/dev-ubuntu-22.04:7.2.3-complete` (pinned by digest), the
image upstream's ROCm release workflow builds the official wheel in and the one
the measured wheel came from, **not** in the runtime image: a wheel built against
ROCm 10.1 headers would be a binary nothing has proven, and the cross-ROCm
library resolves at run time (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, both
present in the runtime).

### `final` — the nightly, our wheel, our binary, the stub, the patched runtime

`dist-packages/vllm` is replaced by our wheel; `vllm-rs` is installed where
`envs._resolve_rust_cli_path()` looks; `nixl/__init__.py` is copied into
`dist-packages/nixl/`; the patched `libhsa-runtime64.so.1.21.0` is copied into
BOTH `_rocm_sdk_devel/lib/` (what the workers map) and `_rocm_sdk_core/lib/`
(what other tools load); the PyPI `mooncake-transfer-engine-rocm` is uninstalled
and our wheel installed in its place, and the layer refuses to finish if the
package ends up with more than one `engine*.so` — the two distributions share a
name, a version and a file name, so a pip that considered the requirement
satisfied would leave the stock library and every later gate would still read
plausible. Five gates run in order, each after the layer it judges — `identity`,
`stub`, `rocr`, `mooncake`, then `all` — so a broken layer fails the build at the
step that added it, not in a pod.

### The `nixl` stub

The ROCm wheels of NIXL install the package as `nixl_rocm`, the CUDA ones as
`nixl`. vLLM does not care (it looks the name up itself), but KServe's stock
prefill/decode templates inject `--kv-transfer-config` only when
`python -c "import nixl"` succeeds — a P/D pair without it boots, answers HTTP
200 on every request, and transfers nothing. `nixl/__init__.py` re-exports
`nixl_rocm` and aliases `nixl._api` / `nixl._bindings`; it carries no code of its
own, so it cannot drift, and the gate asserts
`nixl.nixl_agent is nixl_rocm.nixl_agent` — identity, not equality of copies.

## The gates, and what they can fail on

`verify_image.py` is run twice with the same source: inside the build (the
`COPY`ed copy) and by `build.sh` **from the checkout**, fed on stdin to
`python3 -` in a fresh container. The second run is the one that counts, because
it is not the image's own copy.

* `identity` — `vllm.__version__` is the version asked for; **every tracked
  `vllm/*.py` file** matches `manifest.sha256`, and `/opt/source-manifest.sha256`
  covers **every git blob**, including C++, Rust, the Dockerfile and tests. Both
  are generated from the git object store by the CI combinator's guard, never
  from a hand-maintained list on the branch being built; the compiled ops are
  registered with their schemas; the path-N
  routing table is the measured one (eleven shapes, three exclusions absent, band
  6..8); the hc-ar fused seam and the row gate exist and the row gate defaults ON;
  the qwen4 model is in the registry and its tool parser imports; and the rebuilt
  `vllm-rs` resolves and runs.
* `stub` — `import nixl`, `nixl._api`, `nixl._bindings` work, from the image's own
  site directory, and the re-export is the same object.
* `rocr` — both copies hash to the pinned sha256, carry `/dev/shm/xhsa%i`,
  the pinned build id and `hsa_amd_signal_create_v2@@ROCR_1`, with 283 exported
  symbols.
* `mooncake` — exactly one `mooncake/engine.so`, hashing to the pinned sha256,
  carrying both patch markers (`MC_HIP_SHARED_SHM_IPC` and the refusal of host
  memory), with `mooncake.engine` reporting `SUPPORT_HIP=True` and
  `SUPPORT_MULTI_PROTOCOL=True`, the installed distribution being
  `mooncake-transfer-engine-rocm==0.3.14`, and no CUDA
  `mooncake-transfer-engine` beside it.

`census` asserts nothing: it records what the image contains, and
`compare_census.py` diffs two of them. Two images built from the same tree differ
in exactly one thing — `vllm_version`, because the release commit moved when this
directory landed in it — and anything else is a real difference, which is why the
script has an allowlist instead of an opinion.

## Candidate before the release tag

The four release gates precede the tag, so they must not require a release
image that cannot exist yet. `build.sh candidate` accepts the exact tip of the
official release branch, with or without a tag already present, and produces
`brio/vllm-gfx90a-candidate` with `imageClass=candidate`. Its separate
`candidate-image.yml` workflow attests it. Qwen4 admits candidates only on B@0,
never on A or a serving slot.

After the four validations, tag that same commit with the candidate manifest
and config digests plus the four evidence digests. `release-image.yml` then calls
`promote_release.sh`, which **copies** the candidate rather than rebuilding:
manifest digests are recorded on both sides, while the image config must be
byte-identical. Inputs that disagree with the annotated tag are refused. A
candidate predicate never satisfies the release predicate.

## Research images

```sh
docker/justai/build.sh research capture-hidden-states
```

The trace id is mandatory. Research images use the separate
`brio/vllm-gfx90a-research` repository, a `research-<id>` tag segment and
`imageClass=research` in their predicate. Only `research-image.yml` may push and
attest them. They cannot accidentally acquire release provenance: release and
research have different repositories, workflows, OIDC identities and admission
rules. Qwen4 admits research only on slot B at weight zero, never on A or on a
serving slot.

## What is NOT in here

* no plugin wheel: the release image carries none (`research/release-0335-plugin-gates`
  in `aragorn`: the plugin's +4.8 % did not reproduce on the release image).
* no CI overlay: `branches.yaml`, `scripts/`, `docs/BRANCHING.md` live on
  `justai/ci` and never enter a release.
* no harness state: the build context is `git archive <release-sha>` plus this
  directory, so an image can be rebuilt from a clone of the fork alone.
