#!/usr/bin/env bash
# build-release.sh -- build the image of `release/v0.35.0+justai1` (e54aa5aa44)
# WITH the out-of-tree `vllm-gfx90a-plugin` (router bf16) installed, on the
# WORKSTATION (podman), optionally push it to Harbor, and prove the registry
# digest and the plugin's load path.
#
# HARNESS ADAPTATION of tools/w4a8-release-0335/build-release.sh: same
# context-by-git-archive, same tag allocation, same digest proof, same manifest
# taken from `git cat-file blob`. Two differences:
#
#   * the tree is the plain release worktree (`release/v0.35.0+justai1` @
#     e54aa5aa44), not the fix branch: e54aa5aa44 is c83edda7dc (the justai3
#     image) plus `AGENTS.justai.md` + `branches.yaml`, documentation only, so
#     the twenty python surfaces the identity gate hashes are the ones that image
#     was built from. Nothing is restored or repaired here.
#   * the PLUGIN. `vllm-gfx90a-plugin` is rebuilt from ITS OWN HEAD
#     (14fe5779af) -- the repo's `dist/` wheel predates that commit, its
#     `gate_linear.py` differing by a docstring -- hashed from the plugin repo's
#     object store into `plugin-manifest.sha256`, and installed into the image's
#     runtime interpreter with `--no-deps` (the plugin declares none). The build
#     refuses a wheel whose modules are not the HEAD's, before the nine-minute
#     compile rather than after it.
#
# Usage:
#   ./build-release.sh              # prepare + build + the in-image identity gate
#                                   # + the cold plugin-load proof
#   PUSH=1 ./build-release.sh       # also push to Harbor + prove the digest
#   MUT=1 ./build-release.sh        # also run the gate against the justai3 image,
#                                   # which has the same tree but no plugin: the
#                                   # gate must FAIL there (mutation twin)
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$HOME/Programing/Pro/vllm-meta/vllm.worktrees/release-justai1}"
BRANCH="${BRANCH:-release/v0.35.0+justai1}"
RELEASE_SHA="${RELEASE_SHA:-e54aa5aa44}"
PLUGIN_DIR="${PLUGIN_DIR:-$HOME/Programing/Pro/vllm-gfx90a-plugin}"
PLUGIN_SHA="${PLUGIN_SHA:-14fe5779af}"
PLUGIN_VERSION="${PLUGIN_VERSION:-0.1.0}"
NN="${NN:-4}"
PUSH="${PUSH:-0}"
MUT="${MUT:-0}"
PODMAN="${PODMAN:-podman}"
MAX_JOBS="${MAX_JOBS:-8}"
BASE_VERSION="${BASE_VERSION:-0.35.0}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"
REGVERIFY="$ARAGORN_REPO/research/deepseek-v41-flash-int4-2026-12-02/engram-clean-2026-12-07/verify_registry_digest.sh"

die() { echo "FATAL: $*" >&2; exit 1; }

# --- attribution ---------------------------------------------------------------
[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=all)" ] \
  || { git -C "$WT" status --short --untracked-files=all; die "$WT is not clean"; }
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "wrong branch"
git -C "$WT" fetch --quiet origin "$BRANCH" || die "cannot fetch origin/$BRANCH"
git -C "$WT" reset --hard "origin/$BRANCH" >/dev/null || die "cannot reset to origin/$BRANCH"
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
[ "$SHA10" = "$RELEASE_SHA" ] || die "tip is $SHA10, the release is $RELEASE_SHA"
PLUGIN_HEAD="$(git -C "$PLUGIN_DIR" rev-parse HEAD)"
[ "${PLUGIN_HEAD:0:10}" = "$PLUGIN_SHA" ] || die "plugin HEAD is ${PLUGIN_HEAD:0:10}, not $PLUGIN_SHA"
[ -z "$(git -C "$PLUGIN_DIR" status --porcelain=v1 --untracked-files=no)" ] \
  || die "$PLUGIN_DIR has tracked modifications; the wheel would not be HEAD"
echo "# attribution OK ($BRANCH @ $SHA10, plugin $PLUGIN_SHA)"

# --- context (git archive, no .git) ---------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-release$SHA10-plugin"; EVID="$HERE/evidence-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX/vllm" "$CTX/plugin"
cp "$HERE/Dockerfile.release" "$CTX/Dockerfile"
cp "$HERE/verify_release_identity.py" "$CTX/"
cp "$HERE/check_cmake_nesting.py" "$CTX/"
cp "$HERE/check_sources_nesting.py" "$CTX/"
git -C "$WT" archive HEAD | tar -x -C "$CTX/vllm"
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

# --- the plugin wheel, from the plugin's HEAD ----------------------------------
# `dist/` in that repo is stale (built at 09:06, before 14fe5779af): rebuilding
# is not hygiene here, it is the difference between shipping the bf16 router and
# shipping the previous docstring.
mkdir -p "$CTX/plugin-src"
git -C "$PLUGIN_DIR" archive HEAD | tar -x -C "$CTX/plugin-src"
test -f "$CTX/plugin-src/pyproject.toml" || die "the plugin archive does not look like the repo"
( cd "$CTX/plugin-src" \
    && timeout -k 5 600 uv build --wheel --out-dir "$CTX/plugin" ) \
    > "$EVID/plugin-wheel-build-$SHA10.log" 2>&1 \
  || { tail -20 "$EVID/plugin-wheel-build-$SHA10.log"; die "plugin wheel build failed"; }
WHEEL="$(ls "$CTX/plugin"/vllm_gfx90a_plugin-"$PLUGIN_VERSION"-py3-none-any.whl)"
test -f "$WHEEL" || die "no wheel at $WHEEL"
WHEEL_SHA="$(sha256sum "$WHEEL" | cut -d' ' -f1)"
echo "wheel sha256 $WHEEL_SHA  $(basename "$WHEEL")" | tee "$EVID/plugin-wheel-$SHA10.txt"

# The wheel's modules must BE the HEAD's, before the image spends nine minutes
# learning it: the identity gate inside the image checks the same thing again on
# the installed copy, and a stale wheel fails there too.
PLUGIN_MODULES=(__init__ gate_linear router_gemv topk_routing)
: > "$CTX/plugin-manifest.sha256"
for m in "${PLUGIN_MODULES[@]}"; do
  want="$(git -C "$PLUGIN_DIR" show "HEAD:vllm_gfx90a_plugin/$m.py" | sha256sum | cut -d' ' -f1)"
  got="$(unzip -p "$WHEEL" "vllm_gfx90a_plugin/$m.py" | sha256sum | cut -d' ' -f1)"
  [ "$want" = "$got" ] || die "the wheel's $m.py is not HEAD's ($got != $want); rebuild it"
  printf '%s  %s\n' "$want" "vllm_gfx90a_plugin/$m.py" >> "$CTX/plugin-manifest.sha256"
done
grep -qx 'gfx90a = vllm_gfx90a_plugin:register' \
  <(unzip -p "$WHEEL" vllm_gfx90a_plugin-"$PLUGIN_VERSION".dist-info/entry_points.txt) \
  || die "the wheel does not register the gfx90a entry point"
echo "# plugin wheel: ${#PLUGIN_MODULES[@]} modules match HEAD $PLUGIN_SHA, entry point gfx90a"
rm -rf "$CTX/plugin-src"

# --- the release manifest, as in the 0335 harness -------------------------------
# The twenty python surfaces of the thirteen integrated features, hashed from the
# git object store (not from the working tree), verified in-image.
MANIFEST_FILES=(
  vllm/envs.py
  vllm/_custom_ops.py
  vllm/model_executor/layers/utils.py
  vllm/model_executor/layers/mhc.py
  vllm/model_executor/layers/fused_moe/modular_kernel.py
  vllm/model_executor/layers/fused_moe/router/fused_topk_router.py
  vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py
  vllm/model_executor/kernels/mhc/fused_seam.py
  vllm/model_executor/kernels/mhc/branch_stats.py
  vllm/model_executor/models/qwen3_moe.py
  vllm/model_executor/models/registry.py
  vllm/models/qwen4_exp/amd/model.py
  vllm/models/qwen4_exp/amd/hyperconnection.py
  vllm/models/qwen4_exp/amd/ops/hc_ar.py
  vllm/kernels/triton/ar_norm_quant.py
  vllm/kernels/triton/fused_sigmoid_gate_mul.py
  vllm/tool_parsers/qwen4_engine_tool_parser.py
  vllm/distributed/device_communicators/quick_all_reduce.py
  vllm/platforms/rocm.py
  vllm/v1/engine/__init__.py
)
: > "$CTX/manifest.sha256"
for f in "${MANIFEST_FILES[@]}"; do
  git -C "$WT" cat-file -e "HEAD:$f" || die "manifest file $f is not in the tree"
  printf '%s  %s\n' \
    "$(git -C "$WT" show "HEAD:$f" | sha256sum | cut -d' ' -f1)" "$f" >> "$CTX/manifest.sha256"
done
echo "# manifest: ${#MANIFEST_FILES[@]} files hashed from git cat-file"

VLLM_VERSION="$BASE_VERSION+$RELEASE_SHA"
TAG_MAIN="v$BASE_VERSION-$RELEASE_SHA-justai$NN"
TAG_DESC="release-$RELEASE_SHA-justai$NN"
LOCAL="vllm-gfx90a:release-$SHA10-plugin"

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  export REGISTRY_PASSWORD_FILE
  # Both tags of the pair must be free: a push to an existing tag is an
  # overwrite, and a digest proof that overwrote something proves nothing.
  for _ in $(seq 1 30); do
    TAG_MAIN="v$BASE_VERSION-$RELEASE_SHA-justai$NN"
    TAG_DESC="release-$RELEASE_SHA-justai$NN"
    taken=0
    for t in "$TAG_MAIN" "$TAG_DESC"; do
      timeout -k 5 120 "$REGVERIFY" --exists-only "$t" >/dev/null 2>&1 && taken=1
    done
    [ "$taken" = 1 ] || break
    echo "# justai$NN is taken in the registry; next numero"
    NN=$((NN + 1))
  done
  echo "# free on the registry: $TAG_MAIN + $TAG_DESC"
fi

{
  echo "image:        $REPO:$TAG_MAIN   (= $TAG_DESC, local $LOCAL)"
  echo "release:      release/v0.35.0+justai1 @ $RELEASE_SHA (v0.35.0 + 13 features)"
  echo "tree built:   $BRANCH @ $HEAD_COMMIT (the release tip; c83edda7dc + docs)"
  echo "docs only:    $(git -C "$WT" diff --stat "$RELEASE_SHA~2" "$RELEASE_SHA" | tail -1 | tr -s ' ')"
  echo "kernels:      moe_w4a8_gfx90a_kernel.hip  sha256 6fe54103... (W4A8 MoE gfx90a)"
  echo "              dense_gemm_bf16_gfx90a_kernel.hip sha256 07050040... (dense path N)"
  echo "rust:         vllm-rs rebuilt from this tree in ubuntu:22.04 (glibc 2.35)"
  echo "plugin:       vllm-gfx90a-plugin $PLUGIN_VERSION from $PLUGIN_SHA (wheel $WHEEL_SHA)"
  echo "              installed with pip --no-deps into /usr/bin/python3 3.14; entry point"
  echo "              [vllm.general_plugins] gfx90a = vllm_gfx90a_plugin:register"
  echo "base image:   $NIGHTLY"
  echo "VLLM_VERSION $VLLM_VERSION   MAX_JOBS $MAX_JOBS   PYTORCH_ROCM_ARCH=gfx90a"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 120 ] || die "need ~120 GiB free"
$PODMAN image exists "$NIGHTLY" || timeout -k 5 3600 $PODMAN pull "$NIGHTLY"

date -Is | tee "$EVID/build-start-$SHA10.txt"
timeout -k 5 14400 $PODMAN build --build-arg "NIGHTLY=$NIGHTLY" \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" --build-arg "MAX_JOBS=$MAX_JOBS" \
  --build-arg "VLLM_RS_BUILD_VERSION=$VLLM_VERSION" \
  -t "$LOCAL" -f "$CTX/Dockerfile" "$CTX" > "$EVID/build-$SHA10.log" 2>&1
BUILD_RC=$?
tail -40 "$EVID/build-$SHA10.log"
[ "$BUILD_RC" = 0 ] || die "image build failed (rc=$BUILD_RC), see $EVID/build-$SHA10.log"
date -Is | tee "$EVID/build-done-$SHA10.txt"
$PODMAN image inspect --format '{{.Id}} {{.Size}}' "$LOCAL" | tee "$EVID/image-$SHA10.txt"

# --- the gate's OWN output, from a fresh process on the built image ------------
# Same script the Dockerfile ran, re-run outside the build so the evidence holds
# the text rather than a "the build passed" claim.
timeout -k 5 900 $PODMAN run --rm -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  --entrypoint python3 "$LOCAL" /opt/verify_release_identity.py "$VLLM_VERSION" \
  > "$EVID/identity-gate-$SHA10.txt" 2>&1
GATE_RC=$?
cat "$EVID/identity-gate-$SHA10.txt"
[ "$GATE_RC" = 0 ] || die "the identity gate failed on the built image (rc=$GATE_RC)"

# --- the cold plugin load, from the final image --------------------------------
timeout -k 5 900 $PODMAN run --rm -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
  --mount "type=bind,src=$HERE/check_plugin_load.py,dst=/opt/check_plugin_load.py,ro" \
  --entrypoint python3 "$LOCAL" /opt/check_plugin_load.py \
  > "$EVID/plugin-load-$SHA10.txt" 2>&1
LOAD_RC=$?
cat "$EVID/plugin-load-$SHA10.txt"
[ "$LOAD_RC" = 0 ] || die "the cold plugin-load proof failed (rc=$LOAD_RC)"

if [ "$MUT" = "1" ]; then
  # The mutation twin: the justai3 image carries the SAME tree (e54aa5aa44 is
  # c83edda7dc plus two docs files) and no plugin. The gate must fail there, on
  # the plugin steps, or it is not checking the plugin.
  TWIN="vllm-gfx90a:release-c83edda7dc"
  if $PODMAN image exists "$TWIN"; then
    timeout -k 5 900 $PODMAN run --rm -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= \
      --mount "type=bind,src=$HERE/verify_release_identity.py,dst=/tmp/gate.py,ro" \
      --mount "type=bind,src=$HERE/check_plugin_load.py,dst=/tmp/load.py,ro" \
      --entrypoint bash "$TWIN" -c \
        "python3 /tmp/load.py; echo \"load rc=\$?\"; python3 /tmp/gate.py 0.35.0+c83edda7dc; echo \"gate rc=\$?\"" \
      > "$EVID/mutation-twin-$SHA10.txt" 2>&1
    tail -20 "$EVID/mutation-twin-$SHA10.txt"
    grep -q 'ModuleNotFoundError.*vllm_gfx90a_plugin' "$EVID/mutation-twin-$SHA10.txt" \
      || echo "# WARNING: the twin did not fail on the import; read the file"
    grep -q 'gate rc=1' "$EVID/mutation-twin-$SHA10.txt" \
      || echo "# WARNING: the twin's gate did not exit 1; read the file"
  else
    echo "# MUT=1 but $TWIN is not present locally; mutation not run"
  fi
fi

if [ "$PUSH" = "1" ]; then
  cat "$REGISTRY_PASSWORD_FILE" | timeout -k 5 120 $PODMAN login \
    y3992984.c1.gra9.container-registry.ovh.net --username 'robot$aragorn' --password-stdin \
    || die "registry login failed"
  $PODMAN tag "$LOCAL" "$REPO:$TAG_MAIN"; $PODMAN tag "$LOCAL" "$REPO:$TAG_DESC"
  timeout -k 5 5400 $PODMAN push "$REPO:$TAG_MAIN" > "$EVID/push-$SHA10.txt" 2>&1
  PUSH_RC=$?; tail -3 "$EVID/push-$SHA10.txt"
  [ "$PUSH_RC" = 0 ] || die "push of $TAG_MAIN failed (rc=$PUSH_RC)"
  timeout -k 5 5400 $PODMAN push "$REPO:$TAG_DESC" >> "$EVID/push-$SHA10.txt" 2>&1 \
    || die "push of $TAG_DESC failed"
  "$REGVERIFY" "$LOCAL" "$TAG_MAIN" "$TAG_DESC" | tee "$EVID/registry-digest-$SHA10.txt"
  echo "$TAG_MAIN" > "$EVID/tag-$SHA10.txt"
fi
echo "# BUILD GATE DONE: $LOCAL (push=$PUSH)"
