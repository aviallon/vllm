#!/usr/bin/env bash
# Opt in once per clone/worktree. Server CI remains the required gate.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
git config core.hooksPath "$ROOT/hooks"
chmod +x "$ROOT/hooks/pre-commit" "$ROOT/hooks/pre-push"
printf 'hooks enabled: %s\n' "$(git config core.hooksPath)"
