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
justai/ci                      the CI overlay, orphan, no shared history
```

* `release/<tag>+justai1` is created **from the upstream tag**, never from a
  previous fork branch. A new upstream tag means a new release branch; the old
  one is not rebased, it is closed. The `justai1` counter only moves if the
  release branch itself has to be recreated (bad merge, wrong base).
* **`justai/ci` is an orphan branch.** It carries the CI overlay and nothing
  else -- `branches.yaml`, `scripts/`, `docs/BRANCHING.md`,
  `docker/integration/Dockerfile`, `.github/workflows/branch-fusion.yml` -- at
  the repository root, and it shares no history with upstream. The release
  carries none of those paths, so `git log` of a release reads like upstream's
  with one subject per feature in it and nothing else: `v0.35.0+justai1` carried
  sixteen squashes and twenty `ci(branches): ...` commits, and those twenty were
  bookkeeping, not changes. The overlay is rebased or re-created on its own
  schedule; nothing about a release depends on where its branch sits.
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

At the repository root **of `justai/ci`**: it is the CI branch's file, not the
release's. The tools are run from a checkout of that branch and read the refs of
the same object database -- the release, the feature branches, the tags -- so
nothing about a release has to carry the manifest. The schema is documented in
the header of the file. Short version:

```yaml
release: release/v0.35.0+justai1  # the branch the fold advances
overlay:                         # paths the release never carries
  - branches.yaml
  - scripts/
branches:
  - name: feat/moe/moe-mk        # feat/<domain>/<slug> or parking/<slug>
    domain: moe                  # must match the name
    status: ready                # active ready merged parked blocked
    commit: "[Perf][MoE][ROCm] Route the router through one GEMM (JUSTAI)"
    body: >-                     # optional; what the diff cannot say
      One paragraph, wrapped.
    order: 20                    # integration order in the release
    depends_on: []               # branches this one is stacked on
    tests:                       # optional; pytest selections
      - {repo: fork, path: tests/kernels/moe/test_moe.py, k: "mk and not gpu"}
    notes: the long form, for humans reading the YAML
```

`commit:` is the subject of the one commit the branch becomes, and the fold uses
it **verbatim**: the manifest writes the release's history, not the tool. The
format is upstream's (`docs/contributing/README.md`, "PR Title and
Classification"): stacked `[Tag]`s with no space between them, one space, the
description -- and the fork's ` (JUSTAI)` marker at the end, so our subjects are
recognisable in a log that otherwise reads like upstream's:

```
[Perf][ROCm][Kernel] Optimize fused MoE                      upstream
[Perf][MoE][ROCm] Add row-wise router top-k and row gate (JUSTAI)   ours
```

No `(#NNNN)`: that number is the upstream PR a subject came from, and our commit
is not that PR; the manifest refuses one that is written. The subject is capped
at 72 characters (what `git log --oneline` shows) and a `ready`/`active` entry
without a `commit:` is refused by the loader, so an entry cannot reach the
release with a message nobody wrote. `body:` is the rest of the message, also
verbatim, and `notes:` stays what it was: the long description a human reads.

The release `v0.35.0+justai1` was built before this field existed: its subjects
were `squash <branch>: <the first line of notes>`, which named neither the kind
of change nor the area it touched.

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

`overlay:` names the paths that belong to the CI branch and to no release. A
feature branch cut from an older release carries an older copy of those files;
the fold removes them from the branch's tree before merging it (`git
read-tree` / `update-index --force-remove` / `git write-tree` on a temporary
index, no checkout),
reports how many it kept out, and a conflict between two older copies of
`branches.yaml` — a file no feature touches — cannot stop a fold.

### The fold's own marker: the manifest does not have to be up to date

`status:` is what a branch **is for**, not what the release holds. What decides
that is a git trailer, written into the commit the branch becomes:

```
[Doc] Add the fork-local agent file (JUSTAI)

`AGENTS.justai.md`, beside upstream's untouched `AGENTS.md`: the five rules our
agents work under, each with its pointer.

Justai-Branch: feat/docs/agents-justai
```

`integrate_release.py` appends that line with `git interpret-trailers`, so it
lands in the message's **trailer block** — beside an `Assisted-by:` if the body
already ends with one, never glued onto the prose — and reads it back with
`git log --format='%(trailers:key=Justai-Branch,valueonly)'`, which looks at the
trailer block and nowhere else: a body paragraph that happens to mention
`Justai-Branch: feat/x` is not a claim (a `grep` over `%B` would say it was).

A branch whose name appears there **is in the release**, so the fold skips it —
no merge attempt, no commit — whatever the manifest still says about it, `ready`
included. That is the whole point: `branches.yaml` stays declarative (order,
subjects, selections), nothing writes a status back to it, and folding the same
manifest twice folds nothing the second time. The gate skips those branches the
same way, from the same trailer.

Two consequences worth knowing:

* a commit made by hand, or by a build older than this mechanism, carries no
  marker: the fold re-attempts that branch, and the empty-diff guard reports it
  `already applied` when its content is there. Re-attempting is not free — a
  rebuilt release re-merges against the branches' own bases and can conflict on
  content it already has (measured: `feat/perf/dense-path-n`, 5 files) — which
  is exactly why the marker, not the diff, is what makes the fold idempotent.
* the marker lives in the release's history, so it survives only as long as
  that history does. A release rewritten from the tag carries no markers and
  everything is folded again.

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
   `active`/`ready` and lists the conflicted files. A branch the release's
   history carries a `Justai-Branch` trailer for is not merged at all: it is in
   the release, and the report says so instead of re-checking it.
3. **Merge each stack edge** the same way.
4. **Fold the release**, in `order`, by materialising each intermediate merge
   as an unreferenced commit (`git commit-tree`): this is the only check that
   can see two independent features conflicting with each other. Each branch is
   merged as it lands — its tree without the `overlay:` paths — so an older copy
   of the manifest a branch inherited cannot conflict with the next branch's.
5. **Run the declared pytest selections**, if `--tests` is given. An entry that
   selects nothing (`pytest` exit 5) is a failure, not a pass: a test path that
   silently stops existing is the usual way a gate rots.

Exit status 0 green, 1 red, 2 unusable manifest or repository. `--json` writes
the full report, `--summary-markdown` a table for `$GITHUB_STEP_SUMMARY`.

### What the workflow does

Triggers, and why each one exists:

* `push: branches: ["justai/ci"]` — the overlay's own branch. This is the arm
  that fires whatever the repository's default branch is, and it is how a change
  to the gate is tested.
* `push: tags: ["v*"]` — a new upstream release is the moment our branches stop
  applying; the run tests the tag that was pushed.
* `workflow_dispatch` — run it on demand against any tag (`tag` input), with
  `strict` and `run_tests` toggles.
* `schedule` (weekly) — upstream drift also happens without a tag, and two
  weeks of silence is not a signal.

**The tag and `schedule` arms do not fire today, and that is structural**:
GitHub reads `schedule` and `workflow_dispatch` from the repository's *default
branch*, and a tag push runs the workflow of the tagged commit — which is the
release, and the release does not carry this file. `justai/ci` is an orphan
branch, so until the fork's default branch is `justai/ci` (a repository
setting, and an operator decision) the only trigger that works is a push to
`justai/ci`. The tag run is then a `workflow_dispatch`-equivalent a maintainer
starts on a checkout; the script is the same one, which is why nothing is lost
but the automation.

It uses `actions/checkout` (pinned by commit, as the other workflows in this
repository do) and the runner's own `python3` in a throwaway venv. No third-party
service, no SaaS, no secret: everything else is `git`, a container and `pytest`.

The tools execute the selections **inside** the integration image: `docker run`,
not a job-level `container:`, because a `container:` job replaces the runner
environment for every step and `actions/checkout` needs a Node runtime the image
does not carry. That image is now the ROCm image the release itself is built in
(30 GB, see below), so the workflow does **not** build it: a hosted runner has
neither the disk nor the bandwidth. It is built once on a machine that has both
and named by the `FUSION_INTEGRATION_IMAGE` repository variable; when the
variable is unset the run says so in the step summary, the selections run in a
bare venv (where a `torch` import is a SKIP, not a verdict) and the compile
check reports SKIP. A check that cannot run states that instead of passing.

The ref it checks out is `justai/ci`, the branch carrying `branches.yaml` and
the gate. `GATE_REF` overrides it, which is how a change to the gate is tested
before it is pushed there. Getting this wrong is not subtle — the run fails on a
missing script.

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

The overlay used to be squashed into the release: `feat/ci/branches-manifest`
(the manifest, this document, the gate) then `feat/ci/release-checks` (the three
default candidate checks). Both are retired: the overlay lives on `justai/ci`,
and neither branch is declared in the manifest any more, so the gate prints them
among the pushed-but-unlisted branches it warns about (`--strict` makes those
fatal). They stay as the record of how the overlay was built.

Several `feat/*` branches pushed to `origin` (the plugin docs, the port-map, the
weight-contract work) are not declared either; they are archives, not work in
progress, and they warn the same way.

After a fold, every folded entry is `status: merged`, so the gate reports
nothing to check and the fold has nothing to do until the next release branch
re-declares its features.

## Building a release (procedural)

The gate asks "is each branch still mergeable?". A release asks the next
question: **what exactly would the next release be, and does that thing work?**
`scripts/integrate_release.py` answers both in one pass:

```text
branches.yaml -> fold in `order` -> candidate (one commit per feature,
                                    each with its `Justai-Branch` trailer)
              -> its declared selections, on the candidate tree
              -> fast-forward, or nothing
              -> nothing is written back: the markers say what is in it
```

It is run **from a checkout of `justai/ci`**: that is where the manifest and the
tools are, and the refs it folds (the release, the feature branches, the tag)
are read from the same object database.

1. **Fold.** Every `active`/`ready` branch is folded in `order` onto the
   release's tip: `git merge-tree` decides each step and `git commit-tree`
   materialises it as a commit with **one** parent and the message the manifest
   declares for that branch (`commit:`, then `body:`). That is the linear
   history `git merge --squash` + `git commit` leaves behind, written with no
   index and no working tree, so building a candidate cannot disturb the
   checkout you are in. Two guards on that history:

   * a branch whose merge changes no path creates **no commit** — reported
     `already applied` and not counted. A branch folded twice, or one whose
     change already landed under another branch, leaves one subject for one
     feature, not two; `v0.35.0+justai1` carried `6b8a7e5381`, an empty
     `squash feat/moe/qwen4-moe`, for exactly that.
   * a branch whose name is already a `Justai-Branch` trailer of the history
     being folded onto is skipped, without a merge and without a commit: it is
     in the release, and the manifest saying `ready` does not change that.
   * the `overlay:` paths are removed from each branch's tree before the merge,
     so a branch cut from an older release does not put the manifest and the
     gate back into a release that carries neither.
2. **Test, on the candidate.** The declared `tests:` run in a throwaway worktree
   detached at the candidate commit (`git worktree add --detach`), inside the
   integration image the manifest names (`integration_image`), which mounts the
   worktree **read-only** and imports it through `PYTHONPATH`. This is the
   point of the whole thing: a selection that passes on the release proves
   nothing about the candidate, and a candidate proven as a tree is not proven
   as a checkout. The run removes the worktree and the container's scratch dir,
   and reports what it measured (`cleanup:` line).

   Four checks run there **before** any selection, whatever the manifest
   declares, with the tool's own copies of them rather than the candidate's, so
   that a candidate cannot weaken the gate that judges it:

   * `scripts/check_conditionals.py` — every `#if/#ifdef/#ifndef` of `csrc/`
     and every `if()/endif()` of the cmake files closes (413 files, 0.1 s);
   * `scripts/check_missing_modules.py` — every `from vllm.<pkg> import <name>`
     of the `.py` files the range touches names a module or a re-export the tree
     has;
   * `ruff check --select F821` over `vllm/` — no path calls a name that is
     never imported. Without ruff it reports SKIP with that reason rather than
     passing silently;
   * `scripts/check_compiles.py` — the real build: `cmake` configure, then the
     object files of the translation units the range touches, built with the
     compiler command `cmake` generated for each. It runs **inside** the ROCm
     integration image (below), because it needs `hipcc`, `ninja` and a HIP
     torch; without them it exits 3 and the report says SKIP with the missing
     tool named.

   The first three exist because a green candidate carried all five defects
   `--select F821` (F5) and the balance (F2, F3) can see, and it could see none
   of them: the image imports vllm without its compiled extensions. The compile
   check is what sees the class the balance cannot — a lost brace, a signature
   that no longer matches its registration — which is why it compiles the units
   the range touches rather than trusting a heuristic. The first three run
   outside the image because the import scan reads the range's own diff, and
   the candidate is a linked worktree mounted alone, so its `.git` file points
   outside the mount; none of them imports vllm.
3. **Decide.** Every step clean and every selection green -> the release
   fast-forwards to the candidate. A conflict, a failing selection, or a
   non-fast-forward -> the release does not move, the conflicted paths and the
   failing selections are printed, and the candidate ref is left behind for
   inspection.
4. **Nothing is written back.** The release's history records itself: every
   commit the fold wrote carries `Justai-Branch: <branch>`, so the next run
   reads what is in the release from the release rather than from a file that
   has to be kept current. A second `--apply` on the same manifest therefore
   writes no commit, and no `[CI] Mark the folded branches merged (JUSTAI)`
   commit exists to write: the manifest stays declarative, and its `status:`
   lines are a human's bookkeeping (`merged` is still read by the gate and the
   layout, and is still skipped).

The image is built once per machine (`docker/integration/Dockerfile`) and is
**the image the release itself is built in**: `vllm/vllm-openai-rocm`, pinned by
digest, with torch 2.14.0+rocm10.1.0, `hipcc`, `cmake` and `ninja`. So "the
candidate configures and compiles here" means "it compiles where the serving
image is built". It is deliberately large (29.7 GB of base):

```sh
# the context is a vllm tree, not this branch: the recipe takes
# requirements/common.txt from there and this branch carries no vllm source.
podman build -f <ci-checkout>/docker/integration/Dockerfile \
             -t vllm-integration:0.35-rocm <a-vllm-tree>
```

What it changes about the base, and nothing else: its own `vllm` is uninstalled
(the candidate is bind-mounted at `/src` and imported through `PYTHONPATH`, so
what runs is always the candidate commit), the triton kernels source `cmake`
fetches is baked in (the container runs with `--network none`), the tree's
declared `requirements/common.txt` and `tblib` are installed, and `ENTRYPOINT`
is cleared. The requirement list is not optional: the serving image carries what
a *server* needs, and `orjson` is not in it, so `tests/models/test_registry.py`
errors in collection through `tests/utils.py` → `vllm.entrypoints.cli.serve` —
which reads as a candidate defect. Its
`VLLM_TARGET_DEVICE=cpu` says which *platform* the selections run on — this
container has no device, and `vllm/platforms/rocm.py` raises at import time
without one — while the *build* target is explicit in the compile check, which
configures `-DVLLM_TARGET_DEVICE=rocm -DPYTORCH_ROCM_ARCH=gfx90a`.

The container runs with `--network none` — a selection that needs the network is
not a selection about this candidate.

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
    in [ (p.python3.withPackages (ps: [ ps.pyyaml ps.pytest ps.ruff ])) ]'

# 1. what would the next release be?  (default is --dry-run: nothing is written)
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py --no-fetch

# 2. prove it and advance the release (no --force; a non-FF is refused)
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py --apply --no-push

# 3. one validated feature, before it is written into branches.yaml
nix shell --impure --expr "$NP" -c python3 scripts/integrate_release.py \
    --branch feat/moe/<slug> --apply
```

`--branch` proposes a branch the manifest does not declare; it is folded last
and carries **no** `commit:` — the manifest is where the message is written, so
the tool refuses to fold a branch whose entry declares no subject rather than
inventing one. Declare it first.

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
* **The candidate has no compiled extensions inside the container.** `import
  vllm` tolerates the absence of `vllm._C`, but a selection that needs a real
  kernel does not: it declares `needs_gpu: true` and is skipped. That is why
  the selections stay CPU-only in a ROCm image — the container has no device,
  and the *build* is what the compile check proves.
* A `--branch` proposal the manifest does not declare is folded last (highest
  order + 10) and declares no tests until it is written into `branches.yaml`.
* The tool needs `pyyaml` for the manifest, like the gate: run it from the same
  `nix shell` expression, or from a venv that has it.

In CI the workflow's second job (`candidate`) runs this in **dry run** only,
after the gate, on the tag that was pushed. The release never moves from a
workflow, on purpose: advancing it is a maintainer's act on a checkout with a
push credential, and a release ref rewritten by CI is a change nobody reviewed.
