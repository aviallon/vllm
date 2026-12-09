# vllm-gfx90a campaign — image build + Harbor push conventions

Extracted 2026-12-08 from aragorn AGENTS.md, ROADMAP.md, and the dsv41 campaign scripts.
Paths below: `A` = `~/Programing/Pro/aragorn`, `R` = `A/research/deepseek-v41-flash-int4-2026-12-02`,
`M` = `~/Programing/Pro/vllm-meta`.

## Where the build runs

- **Workstation only, never the aragorn node.** Operator 2026-12-04: « pas de pull sur
  aragorn » ⇒ « pas de build sur aragorn » (`~/.pi/agent/AGENTS.md`, section "Une image ne se
  construit pas sur le nœud"). The canonical script says it: `R/engram-clean-2026-12-07/build-engram-clean.sh:3`
  "on the WORKSTATION (podman)". (`A/AGENTS.md:395` "Build on aragorn → push" is the older
  registry-only rule; the 2026-12-04 workstation rule wins.)
- **Registry-only delivery**: `k3s ctr images import` and `imagePullPolicy: Never` forbidden
  (`A/AGENTS.md:388-394`). Pod pulls with `regcred`, pinned **tag + digest** (`A/AGENTS.md:396-398,431-432`).
- **TMPDIR on disk**: `export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"` and a tmpfs check
  that dies (`build-engram-clean.sh:133-134`); `/tmp` is RAM on this box (global AGENTS.md).
- Podman store needs **≥120 GiB free** before build (`build-engram-clean.sh:182`).

## Two build routes

### 1. Campaign route (dsv41, the one actually used): thin wheel-only overlay on a vLLM nightly

Reference recipe: `R/engram-clean-2026-12-07/{Dockerfile,Dockerfile.table,build-engram-clean.sh}`
(latest arm, produced `justai119`). Any checkout at `$WT` builds the same way:

- **Base image, pinned by digest** (`Dockerfile:23`):
  `docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e8237e21877efb70c8a33485557c051eac892cdee425483a7f5c0257f`
  (nightly stack `0.31.1rc1.dev296+gfe4df3df0`, ROCm 10.0 — `R/image/verify_indexer.py:115-116`).
- **Context = `git archive`, no `.git`** (`build-engram-clean.sh:135-145`):
  ```bash
  CTX="$TMPDIR/ctx-<arm>-$SHA10"; mkdir -p "$CTX/vllm"
  cp Dockerfile Dockerfile.table <verify/test scripts> "$CTX/"
  git -C "$WT" archive HEAD | tar -x -C "$CTX/vllm"
  test ! -e "$CTX/vllm/.git"   # context must not carry .git
  ```
  Worktree must be clean, on the right branch, HEAD signed (`build-engram-clean.sh:60-74`).
- **Version injection** (no git tags in fork): `VLLM_VERSION=0.31.1rc0+$SHA10` passed as
  build-arg → `ENV VLLM_VERSION_OVERRIDE` → SETUPTOOLS_SCM_PRETEND_VERSION
  (`Dockerfile:32-35`, `build-engram-clean.sh:151`).
- **One arch**: `ENV PYTORCH_ROCM_ARCH=gfx90a` (`Dockerfile:38`); `MAX_JOBS=8` (`Dockerfile:42`).
  Rust frontend skipped (no cargo in nightly, `Dockerfile:39-41`).
- **Wheel-only builder**: `python3 setup.py bdist_wheel --dist-dir /out/wheels` (`Dockerfile:139`),
  then final stage = same nightly + `pip uninstall -y vllm` + `pip install --no-deps` of the
  wheel (`Dockerfile:164-165`) — explicit uninstall, never `--force-reinstall` (`Dockerfile:161-163`).
  Content gates grep the tree BEFORE the ~8 min compile; installed-package gates run with
  `HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` (GPU-less build).
- **Exact commands** (`build-engram-clean.sh:186-197`), two stages (wheel, then MoE-table layer):
  ```bash
  timeout -k 5 7200 podman build --build-arg NIGHTLY="$NIGHTLY" \
    --build-arg VLLM_VERSION="0.31.1rc0+$SHA10" --build-arg MAX_JOBS=8 \
    -t "$LOCAL_WHEEL" -f "$CTX/Dockerfile" "$CTX"
  WHEEL_ID=$(podman image inspect --format '{{.Id}}' "$LOCAL_WHEEL")
  timeout -k 5 3600 podman build --build-arg WHEEL_IMAGE="$WHEEL_ID" \
    --build-arg VLLM_VERSION="0.31.1rc0+$SHA10" -t "$LOCAL" -f "$CTX/Dockerfile.table" "$CTX"
  ```
  `Dockerfile.table` adds the E=48 int4 MoE tuning table
  (`R/splitk-mla-2026-12-03/E=48,N=2304,device_name=AMD_Instinct_MI210,dtype=int4_w4a16.json`)
  + numactl; a plain vLLM-checkout image can stop after stage 1's final target.

### 2. Full mono-repo route (base stack from scratch): `M/Containerfile`

`M/Containerfile:3`: `docker build -f Containerfile -t <registry>/brio/vllm-gfx90a:<tag> .`
(context = mono-repo with submodules `aiter/ ucx/ nixl/ vllm/ tuning/`). SDK base
`rocm/dev-ubuntu-24.04:7.2.3-complete` (`Containerfile:89`); ROCm 7.14 route documented but
BLOCKED by an LLVM CommandLine clash (`Containerfile:14-46`). vLLM stage: same
`VLLM_VERSION_OVERRIDE` mechanism (`Containerfile:503-507`), aiter CK bundled via
`git archive` (`Containerfile:425-429`). `M/Makefile` has **no image target** — it is the
native (non-container) build; `M/scripts/env.sh` / `vllm-base.sh` are runtime env for that
native route, not image build inputs.

## Registry, tags, counter

- **Registry/repo**: `y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a`
  (`A/AGENTS.md:370,402`; `build-engram-clean.sh:46`). OVH Harbor, user **`robot$aragorn`**.
- **Tag convention `vX.Y.Z-SHA-justaiNN`** (`A/AGENTS.md:416-432`):
  - `X.Y.Z` + suffix read **from the image** (`python -c "import vllm; print(vllm.__version__)"`), never memory;
  - `SHA` = 10-char commit read from the image's declared version string (`0.31.1rc0+aaa1e69dc2` → `aaa1e69dc2`), not the base stack's SHA;
  - `justaiNN` = build counter: **list registry tags, take the next; never guess, never reuse,
    never overwrite an existing tag** (`A/AGENTS.md:428-430`).
  - Two tags per push: rule-compliant `TAG_MAIN` + descriptive `TAG_DESC`
    (`build-engram-clean.sh:152-153`, `R/image/push-indexer-image.sh:10-11`).
- **Highest existing counter: `justai119`** — live `skopeo list-tags` 2026-12-08 (169 tags):
  `v0.31.1rc0-c22e8f340d-justai119` (engram-clean arm). **Next free: `justai120`.**
  Corroborated by `A/docs/ROADMAP.md:225` (`justai109` ancre, `justai117` collectif, `justai119` Engram).
  Re-verify at push time: the script itself loops `--exists-only` and increments
  (`build-engram-clean.sh:158-166`).
- Tag→commit table must be regenerated after any history rewrite (`A/docs/ROADMAP.md:256-257`).

## Push + auth (no secret values)

- **Password file**: `A/helmfile/secrets/ovh-registry-password.txt` (git-crypt'd),
  `build-engram-clean.sh:47`. Never on argv, never printed.
- **Login** (`R/image/push-indexer-image.sh:28-30`):
  ```bash
  cat "$ARAGORN/helmfile/secrets/ovh-registry-password.txt" \
    | podman login y3992984.c1.gra9.container-registry.ovh.net \
        --username 'robot$aragorn' --password-stdin
  ```
  (script used `docker login`; same credential store — workstation `~/.docker/config.json`
  already holds an auth entry for this registry, verified present 2026-12-08).
- **Push** (`build-engram-clean.sh:204-209`):
  ```bash
  podman tag "$LOCAL" "$REPO:$TAG_MAIN"; podman tag "$LOCAL" "$REPO:$TAG_DESC"
  timeout -k 5 5400 podman push "$REPO:$TAG_MAIN"
  timeout -k 5 5400 podman push "$REPO:$TAG_DESC"
  ```
- **Post-push proof** (`R/engram-clean-2026-12-07/verify_registry_digest.sh`): local podman
  digest ≠ registry digest (docker→OCI re-serialisation, header lines 5-10). The script curls
  `/v2/brio/vllm-gfx90a/manifests/<tag>` with credentials via a temp curl config file
  (`user = "robot$aragorn:$(cat $PASSWORD_FILE)"`, line 43), asserts Docker-Content-Digest ==
  sha256(manifest body) and manifest `config.digest` == local image id, and that both tags
  resolve to one digest. `--exists-only <tag>` is the tag-allocation probe.
- Listing tags without podman: `nix shell nixpkgs#skopeo -c skopeo list-tags
  --authfile ~/.docker/config.json docker://y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a`
  (worked 2026-12-08; plain `skopeo` not on PATH).
