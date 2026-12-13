#!/usr/bin/env bash
# Fetch one gpu-test session's evidence from the node into the repo.
#
# The session runs as root in the pod, so its aiperf directories are root-owned
# and some files are 0600: a plain `scp` fails on `.aiperf_results_ready.json`.
# Reading over an ssh tar stream as root changes nothing on the node, and the
# files land owned by the caller.
#
# Usage: fetch_session.sh <session-name-without-gpu-test-prefix> <dest-dir>
set -euo pipefail

name="${1:?session name, e.g. ps-pf-tp2}"
dest="${2:?destination directory}"

mkdir -p "$dest"
timeout -k 10 600 ssh "${ARAGORN_HOST:-root@aragorn}" \
  "tar -C /srv/gpu-test-sessions -c 'gpu-test-$name'" | tar -x -C "$dest" --strip-components=1
echo "fetched gpu-test-$name -> $dest"
du -sh "$dest"
