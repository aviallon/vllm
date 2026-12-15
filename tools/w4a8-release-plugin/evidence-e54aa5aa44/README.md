# Image of `release/v0.35.0+justai1` (e54aa5aa44) WITH `vllm-gfx90a-plugin`

Built and pushed 2026-12-15 by `tools/w4a8-release-plugin/build-release.sh`
(`PUSH=1 MUT=1`), on the workstation with podman. **Not deployed**: the prod
ISVC/values on aragorn were not touched.

## Identity

| fact | value |
| --- | --- |
| tag (main) | `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-e54aa5aa44-justai4` |
| tag (alias) | `…:release-e54aa5aa44-justai4` |
| **registry manifest digest** | `sha256:02c1a70fbf7f8a0e706dda09a6aa31ae5a2a0bc54f5d1012ade454900ba17ef7` |
| config digest (= local image id) | `sha256:ee11c227e861054f4c4873932fd940c055c70678efa799d393b9dc87800533e1` |
| local image id / size | `ee11c227e861…` / 30 365 270 814 bytes (43 layers, 11 811 908 262 bytes) |
| release | `release/v0.35.0+justai1` @ `e54aa5aa449a43010c635ac9c2f8ee8862e277ea` |
| `VLLM_VERSION` | `0.35.0+e54aa5aa44` |
| base | `docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce…` (2026-12-13 nightly) |
| plugin | `vllm-gfx90a-plugin` 0.1.0 from `14fe5779af0fc4bfad0243fe1b081dcd40d86f92` |
| plugin wheel | `vllm_gfx90a_plugin-0.1.0-py3-none-any.whl`, sha256 `76f6063ff50276d8ee85ba3cf11348e1d521c0b6ce4e1d463dc2680128deb9a6` |
| NN | `justai4` (next free: `justai1..3` were `v0.35.0-a9df98d830-justai1/2`, `v0.35.0-c83edda7dc-justai3`) |
| build window | 11:25:06 → 11:36:37 (Europe/Paris), 11 min |

Both tags resolve to the same manifest, and that manifest's config digest is the
local image id — so the registry holds this image and not a namesake. Read
independently after the push: `registry-digest-independent.txt`. For comparison,
`v0.35.0-c83edda7dc-justai3` (the same tree, without the plugin) is
`sha256:edb12508…`, a different manifest.

## What the release commit changes

`e54aa5aa44` is `c83edda7dc` (the `justai3` image) plus two documentation files
(`AGENTS.justai.md`, `branches.yaml`, `2 files changed, 61 insertions(+), 1
deletion(-)`). No python surface differs, which is why the twenty-file manifest
still hashes to what the identity gate hashed for `justai3`.

## The plugin, and why it was rebuilt

The plugin repo's `dist/` wheel predated `14fe5779af`: its `gate_linear.py`
differed by one docstring (`plugin-provenance.txt` carries the diff). The build
therefore rebuilds from an archive of the plugin's HEAD and refuses to proceed if
any of the four modules is not HEAD's, before the compile rather than after it.
Installed with `python3 -m pip install --no-deps` — the plugin declares no
dependency because vLLM and torch come from the environment it plugs into — into
`/usr/local/lib/python3.14/dist-packages` of `/usr/bin/python3` 3.14, the
interpreter that owns `vllm` in that image.

## The gates

`identity-gate-e54aa5aa44.txt` — `verify_release_identity.py`, run twice (inside
the Dockerfile, and again on the built image from a fresh process):

- `vllm.__version__ == 0.35.0+e54aa5aa44`;
- 20 files match `git show HEAD:<path>` byte for byte (the thirteen features);
- the W4A8 MoE op and the path-N trio are registered with their schemas; the
  path-N table is the measured 11 shapes, band 6..8, exclusions absent; the hc-ar
  seam and the row-gate fusion exist; qwen4 model + parser present; the rebuilt
  `vllm-rs` resolves and runs;
- **plugin**: 4 modules installed byte-identical to the plugin's HEAD;
  `importlib.metadata.entry_points(group="vllm.general_plugins")` carries
  `gfx90a -> vllm_gfx90a_plugin:register`, version `0.1.0`;
  `vllm.plugins.load_general_plugins()` — vLLM's own loader — substitutes
  `GateLinear -> vllm_gfx90a_plugin.gate_linear`, defines
  `torch.ops.vllm.gfx90a_router_gemv_dispatch`, and closes the AITER
  `topk_routing` gate. Registration alone would not have proven this: the gate
  asserts those three effects, and separately asserts the registries are EMPTY
  before the loader runs.

`plugin-load-e54aa5aa44.txt` — `check_plugin_load.py`, `podman run --rm` on the
built image, GPU-less: `PLUGIN LOAD PASS`.

`mutation-no-plugin-e54aa5aa44.txt` and `mutation-twin-e54aa5aa44.txt` — the same
two scripts run against `vllm-gfx90a:release-c83edda7dc` (the same release tree,
built without the plugin). Every tree assertion still passes, then
`import vllm_gfx90a_plugin` raises `ModuleNotFoundError` and both exit 1. That is
the mutation the gate needs: it fails on the plugin specifically, not on
something incidental.

`gate-rehearsal-e54aa5aa44.txt` — the extended gate run on that same image with
the plugin wheel pip-installed by hand, to validate the gate before spending the
build. `GATE RC=0`.

## Limits (facts, not gaps to paper over)

- The image is pushed but **not deployed**; nothing on aragorn/ISVC changed, so
  nothing about serving behaviour is proven here.
- The plugin's GPU path is proven **as far as registration and loading**: the
  layer substitution, the op definition and the AITER gate are asserted on the
  installed copy. **The bf16 router kernel actually launching on gfx90a was NOT
  verified by this evidence** — it needed a GPU run, which now exists:
  `research/release-0335-plugin-gates/REPORT.md` (§6 here, and §5 on the numerics,
  §7 on degeneration, §8 on aiperf). On five `gpu-test` sessions
  `_gfx90a_router_gemv_kernel` dispatches **960 times per rank** on the 8-row
  probe, exactly as often as `topkGating`, and the two families the router used
  to occupy lose exactly those 960 calls (600 off `wvSplitK_hf_sml_`, 360 off
  path N, both ranks agreeing). Production was not touched by that run either.
- `numa_wrapper.sh` is not shipped by this base's `package_data`, as in `justai3`:
  `--numa-bind` stays unusable.
- The `Mooncake EP was not built` traceback in the gate logs comes from the base
  image's own `import_utils._has_module` probe, is caught, and is present in
  `justai3` too; it is not caused by this image.

## Files in this directory

| file | what it is |
| --- | --- |
| `provenance-e54aa5aa44.txt` | the build's own provenance block |
| `plugin-provenance.txt` | plugin HEAD, commits, pyproject surfaces, dist→HEAD diff |
| `plugin-wheel-e54aa5aa44.txt`, `plugin-wheel-0.1.0.sha256` | the wheel the build installed |
| `plugin-manifest.sha256` | the four plugin modules, hashed from the plugin's HEAD |
| `plugin-wheel-build-e54aa5aa44.log` | `uv build --wheel` from an archive of the plugin HEAD |
| `build-start/…/build-done`, `build-e54aa5aa44.log` | the build, 11 min, and its full log |
| `identity-gate-e54aa5aa44.txt` | the gate's output on the built image |
| `plugin-load-e54aa5aa44.txt` | the cold plugin load on the built image |
| `mutation-no-plugin-e54aa5aa44.txt`, `mutation-twin-e54aa5aa44.txt` | the gates failing without the plugin |
| `gate-rehearsal-e54aa5aa44.txt` | the gate passing before the build |
| `push-e54aa5aa44.txt`, `registry-digest-e54aa5aa44.txt` | the push and the digest proof |
| `registry-digest-independent.txt` | the tags re-read from the registry afterwards |
| `tag-e54aa5aa44.txt` | the tag name |
