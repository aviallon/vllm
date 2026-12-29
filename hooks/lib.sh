# shellcheck shell=bash
run_python() {
  if command -v uv >/dev/null 2>&1; then
    uv run --quiet --no-project --with pyyaml --with pytest --with ruff==0.17.2 python3 "$@"
  elif python3 -c 'import yaml, pytest, ruff' >/dev/null 2>&1; then
    python3 "$@"
  elif command -v nix >/dev/null 2>&1; then
    nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in [ (p.python3.withPackages (ps: [ ps.pyyaml ps.pytest ps.ruff ])) ]' -c python3 "$@"
  else
    echo "hooks need uv, nix, or a Python with yaml/pytest/ruff" >&2
    return 2
  fi
}

scratch_dir() {
  local base="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"
  mkdir -p "$base"
  [ "$(stat -f -c %T "$base")" != tmpfs ] || {
    echo "hook scratch must be on disk, not tmpfs: $base" >&2
    return 1
  }
  mktemp -d "$base/justai-ci-hook.XXXXXX"
}
