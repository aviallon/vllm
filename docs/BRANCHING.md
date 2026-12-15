# Branching, integration and the fusion gate

Fork-specific document. It describes how `aviallon/vllm` is organised, not how
upstream `vllm-project/vllm` works, and it is deliberately absent from
`docs/.nav.yml`: it must not appear in the published upstream docs.

## The shape

```
v0.35.0                        upstream tag: the trunk of truth
release/v0.35.0+justai1        integration branch, created from that tag
feat/<domain>/<subject>        one feature, one branch, pushed, never deployed
parking/<subject>              a branch we stopped; kept with an epitaph
```

* `release/<tag>+justai1` is created **from the upstream tag**, never from a
  previous fork branch. A new upstream tag means a new release branch; the old
  one is not rebased, it is closed. The `justai1` counter only moves if the
  release branch itself has to be recreated (bad merge, wrong base).
* A feature branch is based on the release branch. That is the same thing as
  "based on upstream" until the first feature lands, and afterwards it is what
  makes a feature compile against the integrated code.
* **A feature enters the release by `git merge --squash`** (or a cherry-pick of
  its final commit): one feature = one commit, linear history. The feature
  branch itself stays alive, untouched, as the record of how the change was
  built. Nothing is deployed from a feature branch, ever.
* `<domain>` is one of `moe`, `quant`, `ar`, `attn`, `build`, `ci`, `docs`,
  `perf`. It is the **only** thing about the branch that lives in its name,
  because it is stable for the whole life of the branch and it is the key the
  tests are selected by. Order and status live in `branches.yaml`: encoding them
  in the name means renaming a branch to move it, which breaks the manifest, the
  gate, and every note referring to it.

## `branches.yaml`

At the repository root, and identical on every fork branch: it is read from the
ref the gate runs on, so a branch that adds a manifest field can be tested
before it is integrated. The schema is documented in the header of the file.
Short version:

```yaml
branches:
  - name: feat/moe/moe-mk        # feat/<domain>/<slug> or parking/<slug>
    domain: moe                  # must match the name
    status: active               # active ready merged parked blocked
    order: 20                    # integration order in the release
    depends_on: []               # branches this one is stacked on
    tests:                       # optional; pytest selections
      - {repo: fork, path: tests/kernels/moe/test_moe.py, k: "mk and not gpu"}
    notes: one line for humans
```

Status decides what the gate does with the branch:

| status | gate | meaning |
|---|---|---|
| `active` | fatal | being developed, pushed, must still merge |
| `ready` | fatal | finished, waiting for its squash |
| `merged` | skipped | already squashed into the release; `rebase=no` in the layout |
| `parked` | skipped | abandoned; needs an `epitaph`; `rebase=no` in the layout |
| `blocked` | reported | known broken, does not paint the gate red |

`depends_on` is the only way to express a stack. The gate tests every edge, and
it also tests the whole set folded in `order` — two features that each merge
cleanly can still conflict with each other, and that is exactly what the release
will hit.

## `.git/machete`: generated, never versioned

git-machete reads a branch layout from **one** hard-coded path,
`<git-common-dir>/machete` — there is no configuration key to point it elsewhere
(`machete.worktree.useTopLevelMacheteFile` only chooses between the main and the
linked worktree's git dir, and it already defaults to `true`). So the layout
cannot be the versioned file: it is generated.

```sh
# write the layout where git-machete will read it
python3 scripts/branches_machete.py

# the layout it just wrote, and the branches git-machete now manages
git machete file
git machete list managed
```

`scripts/branches_machete.py` reads `branches.yaml`, and writes one line per
branch with indentation derived from `depends_on`, plus an annotation carrying
the domain and the status:

```
release/v0.35.0+justai1
    feat/ci/branches-manifest  ci merged rebase=no
    feat/moe/moe-mk  moe active tests=1
        feat/quant/w4a8-bm1  quant active tests=2
    parking/ar/rms-quant-v2  ar parked rebase=no
```

Notes that cost someone an hour otherwise:

* Two parents cannot be drawn: a git-machete layout is a **forest**. The branch
  is drawn under the first entry of `depends_on`, and the other parents survive
  in the annotation as `merge=<other>`. This repository is a submodule, so its
  git dir is `<superproject>/.git/modules/vllm`. For a linked worktree of it,
  that path does not match the `.git/worktrees/...` pattern git-machete strips,
  so **each worktree gets its own layout file** — that is what `git machete
  file` reports. The generator prints the path it wrote and where it got it
  from; `--check` fails if the file on disk disagrees with the manifest, which
  is the guard against editing one worktree and reading another.
* `--stdout` prints the layout instead of writing it, which is how to review a
  manifest change in a diff.

### Using git-machete locally

`git-machete` is not installed on the machines; it is in nixpkgs, so it is
reached through `nix shell` and never installed globally:

```sh
nix shell nixpkgs#git-machete -c git machete status
nix shell nixpkgs#git-machete -c git machete traverse -y --no-push
```

* `status` prints the tree, colours each edge (green: the child descends
  directly from its parent; yellow: it descends but the fork point is off; red:
  the parent has moved), and with
  `--squash-merge-detection=exact` it also flags a branch whose content is
  already in its parent — which `git cherry` cannot do, because after a squash
  the individual patch ids are gone.
* `traverse` rebases the cascade: for each branch whose parent moved, it rebases
  it, one branch at a time, and stops on a conflict so the conflict can be
  resolved once (`git rerere` helps it stay resolved). It does not fetch unless
  `-F`/`--fetch` is given; `--no-push` keeps it local, without it traverse pushes
  as it goes.
* `traverse` starts at the **current** branch. Use `-w`/`--whole` to walk the
  full layout from the root.
* A rebase means re-committing, so with `commit.gpgsign=true` traverse stops on
  a pinentry prompt it cannot answer outside a terminal, and the rebase is left
  half-done (`git rebase --abort` gets out). Run it as
  `nix shell nixpkgs#git-machete -c git -c commit.gpgsign=false machete
  traverse …` from a script; the `-c` reaches the rebase it spawns.

## The gate

One script, `scripts/check_branch_fusion.py`, and one workflow,
`.github/workflows/branch-fusion.yml`, which is a shell around that script —
nothing in the workflow is logic, so a red or green run can be reproduced on a
laptop, which is the only way to trust it. (The same workflow's second job
builds the release candidate; see "Building a release" at the end.)

```sh
NP='let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem};
    in [ (p.python3.withPackages (ps: [ ps.pyyaml ps.pytest ])) ]'
nix shell --impure --expr "$NP" -c python3 scripts/check_branch_fusion.py --no-fetch
```

What it does, in order:

1. **Resolve the target.** `--tag` wins; otherwise the latest final upstream tag
   (`vX.Y.Z`, pre-releases excluded) is read from `upstream` — with
   `ls-remote` when `--no-fetch` is not given, so a run never downloads every
   tag of a multi-gigabyte repository, and only the tag it is about to test is
   fetched. Use `--remote <url>` when the remote is not called `upstream`.
2. **Merge each declared branch into that tag** with
   `git merge-tree --write-tree --stdin --name-only`: one process for all of
   them, no commit, no index, no working tree touched. A conflict is fatal for
   `active`/`ready` and lists the conflicted files.
3. **Merge each stack edge** the same way.
4. **Fold the release**, in `order`, by materialising each intermediate merge
   as an unreferenced commit (`git commit-tree`): this is the only check that
   can see two independent features conflicting with each other.
5. **Run the declared pytest selections**, if `--tests` is given. An entry that
   selects nothing (`pytest` exit 5) is a failure, not a pass: a test path that
   silently stops existing is the usual way a gate rots.

Exit status 0 green, 1 red, 2 unusable manifest or repository. `--json` writes
the full report, `--summary-markdown` a table for `$GITHUB_STEP_SUMMARY`.

### What the workflow does

Triggers, and why each one exists:

* `push: tags: ["v*"]` — a new upstream release is the moment our branches stop
  applying; the run tests the tag that was pushed.
* `workflow_dispatch` — run it on demand against any tag (`tag` input), with
  `strict` and `run_tests` toggles.
* `schedule` (weekly) — upstream drift also happens without a tag, and two
  weeks of silence is not a signal.

It uses `actions/checkout` (pinned by commit, as the other workflows in this
repository do) and the runner's own `python3` in a throwaway venv. No third-party
service, no SaaS, no secret: everything else is `git`, a container build and
`pytest`.

Both jobs build the integration image (`docker/integration/Dockerfile`, tagged
with the manifest's `integration_image`) before they run any selection, and the
tools then execute the selections **inside** it: `docker run`, not a job-level
`container:`, because a `container:` job replaces the runner environment for
every step and `actions/checkout` needs a Node runtime the image does not carry.
The image is not cached across runs — a cold build is a few minutes of `pip` —
and a hosted runner has the disk for it (about 3 GB). Move the build to a
cache/registry step before the suite grows, not before it fits.

The ref it checks out is the one carrying `branches.yaml` and the gate, and that
is the release branch: the plumbing was squashed into it, so the manifest is the
release's. A release created from a tag carries nothing else, so a brand new
`release/<tag>+justaiN` needs that squash before the run has a manifest to read
— the only thing the default costs. `GATE_REF` overrides the ref, which is how a
branch changing the gate itself is tested before its integration. Getting this
wrong is not subtle — the run fails on a missing script.

Two limits, and they are structural rather than temporary:

* `needs_gpu: true` selections need a ROCm device. They are reported as skipped
  on `ubuntu-latest`; point `FUSION_RUNNER` (repository variable) at a
  self-hosted runner and they run there.
* `repo: plugin` selections live in `vllm-gfx90a-plugin`, on the private Forgejo
  at `git.justai.co`. GitHub cannot clone it anonymously. Three ways out, in
  order of preference:
  1. run the gate on a self-hosted runner that already has the plugin checkout,
     and set `PLUGIN_PATH` to it (no credential anywhere);
  2. mirror the plugin to GitHub and clone it here (a second source of truth —
     only if the mirror is one-way and automated);
  3. give the workflow a read-only Forgejo token. This is a secret decision and
     needs the operator; the gate does not implement it.

### Pushing a branch that carries a workflow

GitHub refuses an HTTPS push that creates or updates anything under
`.github/workflows/` unless the OAuth token carries the `workflow` scope, so
every fork branch that touches a workflow is rejected with a message naming some
other workflow file (`refusing to allow an OAuth App to … without workflow
scope`). Pushing over SSH is not subject to that scope:

```sh
git push git@github.com:aviallon/vllm.git HEAD:refs/heads/<branch>
```

Never drop the workflow file to get the push through: the gate is the workflow.

### Known state

`feat/ci/branches-manifest` was the first branch declared in the manifest, and
the first one squashed into the release: it carries this document, the manifest
and the gate, and the release is where they live now. The feature branch stays
as the record of how they were built, `status: merged` so the gate skips it.

The five `feat/*` branches already pushed to `origin` are **not** in the
manifest yet: the gate prints them as a warning (`--strict` makes them fatal)
and they enter it as they are ported.

The release branch is `v0.35.0` plus that one squash. On the shipped manifest
the gate reports nothing to check, and those five warnings.

## Building a release (procedural)

The gate asks "is each branch still mergeable?". A release asks the next
question: **what exactly would the next release be, and does that thing work?**
`scripts/integrate_release.py` answers both in one pass:

```text
branches.yaml -> fold in `order` -> candidate (linear squashes)
              -> its declared selections, on the candidate tree
              -> fast-forward, or nothing
```

1. **Fold.** Every `active`/`ready` branch is folded in `order` onto the
   release's tip: `git merge-tree` decides each step and `git commit-tree`
   materialises it as a commit with **one** parent, message
   `squash <name>: <notes>` (a note longer than a subject line goes in the body
   instead of being mangled into one). That is the linear history `git merge
   --squash` + `git commit` leaves behind, written with no index and no working
   tree, so building a candidate cannot disturb the checkout you are in.
2. **Test, on the candidate.** The declared `tests:` run in a throwaway worktree
   detached at the candidate commit (`git worktree add --detach`), inside the
   integration image the manifest names (`integration_image`), which mounts the
   worktree **read-only** and imports it through `PYTHONPATH`. This is the
   point of the whole thing: a selection that passes on the release proves
   nothing about the candidate, and a candidate proven as a tree is not proven
   as a checkout. The run removes the worktree and the container's scratch dir,
   and reports what it measured (`cleanup:` line).

   Three checks run there **before** any selection, whatever the manifest
   declares, with the tool's own copies of them rather than the candidate's, so
   that a candidate cannot weaken the gate that judges it:

   * `scripts/check_conditionals.py` — every `#if/#ifdef/#ifndef` of `csrc/`
     and every `if()/endif()` of the cmake files closes (413 files, 0.1 s);
   * `scripts/check_missing_modules.py` — every `from vllm.<pkg> import <name>`
     of the `.py` files the range touches names a module or a re-export the tree
     has;
   * `ruff check --select F821` over `vllm/` — no path calls a name that is
     never imported. Without ruff it reports SKIP with that reason rather than
     passing silently.

   They exist because a green candidate carried all three: the integration image
   imports vllm without its compiled extensions and never runs cmake, so a build
   file whose conditionals do not balance passes it, and a model module that
   imports a file the tree does not ship is only reached from a model, which
   needs a device. They run outside the image because the import scan reads the
   range's own diff, and the candidate is a linked worktree mounted alone, so
   its `.git` file points outside the mount; none of them imports vllm.
3. **Decide.** Every step clean and every selection green -> the release
   fast-forwards to the candidate. A conflict, a failing selection, or a
   non-fast-forward -> the release does not move, the conflicted paths and the
   failing selections are printed, and the candidate ref is left behind for
   inspection.

The image is built once per machine and per CI job
(`docker/integration/Dockerfile`); it carries vllm's declared Python
requirements and torch, and **no vllm**, so the tree under test is always the
candidate commit rather than an installed copy:

```sh
podman build -f docker/integration/Dockerfile -t vllm-integration:0.35-py312 .
```

The Dockerfile pins its base image by digest and torch by version, so it is the
pin: a candidate is reproducible from that file plus its requirements, and the
manifest's tag is only a name for what it built. The container runs with
`--network none` — a selection that needs the network is not a selection about
this candidate.

Options that move the runner: `--container IMAGE` names another image (this
also works with no entry in the manifest), `--no-container` forces the venv
fallback — a venv under `<git-common-dir>/integration-venv`, created once and
reused — and `--container-engine podman|docker` picks the CLI when both are on
PATH. The venv form still works and is what the tool falls back to when the
manifest declares no image; it is enough only for selections that import
neither `torch` nor the tests' own conftest.

The three commands:

```sh
NP='let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem};
    in [ (p.python3.withPackages (ps: [ ps.pyyaml ps.pytest ])) ]'

# 1. what would the next release be?  (default is --dry-run: nothing is written)
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py --no-fetch

# 2. prove it and advance the release (no --force; a non-FF is refused)
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py --apply --no-push

# 3. one validated feature, before it is written into branches.yaml
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py \
    --branch feat/moe/<slug> --apply
```

Rules that are not obvious:

* **The fold starts from the release's tip, not from the upstream tag.** A
  release is the tag *plus* the squashes already accepted into it; folding only
  the still-active branches onto the tag would rebuild a history that diverges
  from the release and could never fast-forward. `--base` names the tag and the
  tool checks it: when the tag is an ancestor of the release the fold starts at
  the release tip (the report says so: `fold base: <sha> (the release tip, which
  <tag> is an ancestor of)`), and when it is not — a base given by hand, a
  release that was rebuilt — the fold starts at the base and the advance is
  refused as a non-fast-forward instead of rewriting the release.
* **`--dry-run` writes no ref.** It builds the fold, runs the selections in the
  worktree, then prints `would apply <release> <old> -> <new>`. No
  `integration/` ref is created and the release sha is untouched, which is the
  property to check (`git for-each-ref refs/heads/release/` before and after).
* **`--apply` creates `integration/<release>-<utc>` first**, so a red candidate
  has a name to look at, and moves the release only on green, only by
  fast-forward (`git update-ref` with the old value, so a concurrent move is
  refused), then pushes with `git push origin <ref>` — never `--force`;
  `--no-push` keeps it local. If the release is the branch checked out where you
  run it, the working tree is now behind the moved ref: `git reset --keep
  <old-sha>` puts it back.
* **`needs_gpu: true` selections are skipped** unless `--gpu` is given, and the
  report says so. The smoke is graded too: `import vllm` in a venv that carries
  only pytest and pyyaml fails on `torch`, and that is reported as SKIP naming
  the missing module, not as a candidate defect. `--no-smoke` skips the smoke
  *and* the three default checks above, which is the one way to build a
  candidate without them. A green whose smoke was skipped
  prints `proven by 0/1 declared selections ... nothing else was proven`, which
  is a far weaker claim than a green with a real import — read that line.
* **The image has no compiled extensions.** `import vllm` tolerates the absence
  of `vllm._C`, but a selection that needs a real kernel does not: it declares
  `needs_gpu: true` and is skipped, which is why the image can be a CPU one.
* A `--branch` proposal the manifest does not declare is folded last (highest
  order + 10) and declares no tests until it is written into `branches.yaml`.
* The tool needs `pyyaml` for the manifest, like the gate: run it from the same
  `nix shell` expression, or from a venv that has it.

In CI the workflow's second job (`candidate`) runs this in **dry run** only,
after the gate, on the tag that was pushed. The release never moves from a
workflow, on purpose: advancing it is a maintainer's act on a checkout with a
push credential, and a release ref rewritten by CI is a change nobody reviewed.
