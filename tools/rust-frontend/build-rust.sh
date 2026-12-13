#!/usr/bin/env bash
# build-rust.sh -- run the Rust wire tests, then build `vllm-rs` against the
# IMAGE's glibc, in an Ubuntu 22.04 container.
#
# Copied from tools/w4a8-prefill-small/build_rust_glibc235.sh (the c8-harvest
# worktree), which produced
# `brio/vllm-gfx90a:v0.31.1rc0-75ab820b7c-justai149-rust`. Why it exists at all
# is stated there and still holds: the campaign image is Ubuntu 22.04 (glibc
# 2.35) and a frontend built on this NixOS host links against 2.44, so the
# binary refuses to start inside the image (`GLIBC_2.43 not found`). The image's
# own Dockerfile deliberately does not build the Rust frontend.
#
# Two changes from that copy: the wire tests run first, in the same container,
# because `python_compat.py` executes there (`#!/usr/bin/env -S uv run`) and the
# toolchain of rust-toolchain.toml (1.95) is honoured; and the cargo caches are
# this worktree's own, so a concurrent campaign build cannot invalidate them.
#
# Usage:
#   build-rust.sh               # tests, then the release binary
#   build-rust.sh --tests-only  # just the tests (stop on the first failure)
#   UPDATE_EXPECT=1 build-rust.sh --tests-only   # regenerate inline snapshots
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/vllm-rs-rustfrontend"
mkdir -p "$CACHE/target" "$CACHE/cargo" "$CACHE/rustup" "$CACHE/uv"

RUN_TESTS=1
BUILD_BIN=1
case "${1:-}" in
  --tests-only) BUILD_BIN=0 ;;
  --bin-only) RUN_TESTS=0 ;;
  "") ;;
  *) echo "usage: $0 [--tests-only|--bin-only]" >&2; exit 2 ;;
esac

exec timeout -k 30 5400 podman run --rm --network host \
  -v "$REPO_ROOT/rust":/src:ro \
  -v "$CACHE/target":/target \
  -v "$CACHE/cargo":/cargo \
  -v "$CACHE/rustup":/rustup \
  -v "$CACHE/uv":/uvcache \
  -w /src \
  -e CARGO_TARGET_DIR=/target \
  -e CARGO_HOME=/cargo \
  -e RUSTUP_HOME=/rustup \
  -e UV_CACHE_DIR=/uvcache \
  -e UPDATE_EXPECT="${UPDATE_EXPECT:-}" \
  -e VLLM_RS_BUILD_VERSION="${VLLM_RS_BUILD_VERSION:-0.31.1rc0}" \
  -e RUN_TESTS="$RUN_TESTS" \
  -e BUILD_BIN="$BUILD_BIN" \
  docker.io/library/ubuntu:22.04 bash -c '
set -euo pipefail
export PATH=/cargo/bin:/root/.local/bin:$PATH
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates gcc g++ libc6-dev make perl pkg-config > /dev/null
if [ ! -x /cargo/bin/cargo ]; then
  curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain 1.95.0 --profile minimal > /dev/null
fi
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh > /dev/null
fi
rustc --version
uv --version
rm -rf /worktmp && cp -r /src /worktmp && cd /worktmp
if [ "$RUN_TESTS" = 1 ]; then
  echo "=== cargo test -p vllm-engine-core-client ==="
  # An EMPTY UPDATE_EXPECT still puts expect_test in update mode, which turns
  # the snapshot assertion into a writer; pass it only when it is meant.
  if [ -n "$UPDATE_EXPECT" ]; then
    cargo test -p vllm-engine-core-client
  else
    unset UPDATE_EXPECT
    cargo test -p vllm-engine-core-client
  fi
fi
if [ "$BUILD_BIN" = 1 ]; then
  echo "=== cargo build --release --bin vllm-rs ==="
  cargo build --release --bin vllm-rs --features native-tls-vendored
  ls -la /target/release/vllm-rs
  /target/release/vllm-rs --version
  echo "--- glibc requirements of the produced binary (must be <= 2.35):"
  readelf --dyn-syms --wide /target/release/vllm-rs | grep -o "GLIBC_[0-9.]*" | sort -Vu | tail -4
  sha256sum /target/release/vllm-rs
fi
'
