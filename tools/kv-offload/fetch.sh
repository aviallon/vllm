#!/usr/bin/env bash
# Copy one session's results off the node into the repo (durable evidence).
set -euo pipefail
name="${1:?session name, e.g. kvoff-ab-1}"
dest="${2:-tools/kv-offload/evidence/$name}"
mkdir -p "$dest"
scp -q -r "aragorn:/srv/gpu-test-sessions/gpu-test-$name/." "$dest/"
echo "+ evidence in $dest ($(du -sh "$dest" | cut -f1))"
