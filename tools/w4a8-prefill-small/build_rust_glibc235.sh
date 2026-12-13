#!/usr/bin/env bash
# Build `vllm-rs` against the IMAGE's glibc, in an Ubuntu 22.04 container.
#
# Why this exists: the campaign image is Ubuntu 22.04 (glibc 2.35) and the
# frontend the tree builds on a NixOS host links against glibc 2.44, so that
# binary refuses to start inside the image (`GLIBC_2.43 not found`). The
# campaign's Dockerfile deliberately does not build the Rust frontend ("no
# cargo in the nightly"), so the delivered image has no `vllm/vllm-rs` at all.
# This script produces a binary linked against 2.35 and nothing newer, which is
# what the overlay image then ships.
#
# Everything heavy is cached in host directories, so a rebuild is minutes:
#   $HOME/.cache/vllm-rs-docker/{target,cargo,rustup}
#
# Usage: build_rust_glibc235.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/vllm-rs-docker"
mkdir -p "$CACHE"

exec timeout -k 30 3000 podman run --rm --network host \
  -v "$REPO_ROOT/rust":/src:ro \
  -v "$CACHE/target":/target \
  -v "$CACHE/cargo":/cargo \
  -v "$CACHE/rustup":/rustup \
  -w /src \
  -e CARGO_TARGET_DIR=/target \
  -e CARGO_HOME=/cargo \
  -e RUSTUP_HOME=/rustup \
  -e VLLM_RS_BUILD_VERSION=0.31.1rc0+6842863e69 \
  docker.io/library/ubuntu:22.04 bash -c '
set -euo pipefail
export PATH=/cargo/bin:$PATH
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates gcc g++ libc6-dev make perl pkg-config > /dev/null
if [ ! -x /cargo/bin/cargo ]; then
  curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain 1.95.0 --profile minimal > /dev/null
fi
rustc --version
rm -rf /worktmp && cp -r /src /worktmp && cd /worktmp
cargo build --release --bin vllm-rs --features native-tls-vendored
ls -la /target/release/vllm-rs
/target/release/vllm-rs --version
echo "--- glibc requirements of the produced binary (must be <= 2.35):"
readelf --dyn-syms --wide /target/release/vllm-rs | grep -o "GLIBC_[0-9.]*" | sort -Vu | tail -4
'
