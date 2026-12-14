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
laptop, which is the only way to trust it:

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
service, no SaaS, no secret: everything else is `git` and `pytest`.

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
