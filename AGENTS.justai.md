# JustAI fork — agent instructions

This is the **fork-local** file. `AGENTS.md` is **upstream's** and applies to
this tree as it stands: its design principles, contribution policy and tooling
(`uv`, `.venv/bin/python`, `pre-commit`) are not restated here. Do not edit it —
an edit to `AGENTS.md` is a conflict at the next upstream pass. Where the two
disagree on how our code is structured or shipped, this file wins.

Pointers: `docs/BRANCHING.md` (the branch and integration model, in-tree) and
`~/Programing/INTEGRATION-PROTOCOL.md` (the full protocol).

## 1. A gfx90a specialisation is a hook plus the plugin

- Put a **minimal registration point** in the shared file (`register_oot`, an
  OoT/platform hook): a few lines, and **no gfx90a code in them**.
- Implement the specialisation in the plugin, out of this tree:
  `~/Programing/Pro/vllm-gfx90a-plugin` (Forgejo `Antoine-VIALLON/vllm-gfx90a-plugin`).
- Reuse an existing hook (`GateLinear.register_oot`, `custom_op.py`) before
  adding one; when you add one, shape it upstream and give it a test plus a
  mutation that fails without it.

## 2. Our kernels first; upstream is the fallback

- The kernels in this tree are tuned for gfx90a (MI210); upstream's are tuned
  for H100/CUDA. The same file name, or a `git cherry` at `+`, proves no
  equivalence.
- An upstream patch replaces ours only after an A/B **on gfx90a** showing it is
  at least as fast on the served path.
- A conflict between our kernel and upstream code is resolved by **keeping
  both**, never by dropping ours.

## 3. Upstream enters by merge; a deployed commit is never rebased

- Sync with `git merge upstream/main` (or the next upstream tag), never
  `git rebase`, and never rebase a commit already built, deployed or pinned.
- A new upstream tag means a new `release/<tag>+justai1` cut from that tag; the
  previous release is closed, not rewritten.

## 4. `gfx90a` is development only; production builds a tag of a release

- `gfx90a` takes the churn and is rewritten at will: no tag is placed on it, and
  no release is cut from its tip.
- Production builds a tag `v<tag>+justaiX.Y` set on `release/<tag>+justaiX`
  (`git describe --tags --exact-match` answers from it) — never a branch, never
  a hand-picked sha.
- The `vllm-meta` pin is that tag's commit: `git merge-base --is-ancestor <pin>
  release/<tag>+justaiX` must answer yes, or the pin is a flow defect.

## 5. The pipeline carries the work; the gate proves it

- Declare every branch in `branches.yaml` (`status`, `order`, `tests`; the
  layout is generated into `.git/machete` by `scripts/branches_machete.py`) and
  integrate with `scripts/integrate_release.py --apply` — the release moves by
  fast-forward only, on a green candidate, never by `--force`.
- **One feature, one branch, one commit in the release.** A feature lives on a
  single `feat/<domain>/<slug>` branch and that branch may carry as many commits
  as it takes: it is never deployed, so it is amended or force-pushed freely.
  The **fold** is what makes it one commit — `integrate_release.py` squashes the
  branch into one, with the `commit:`/`body:` the manifest writes, and its name
  in a `Justai-Branch` trailer. What is forbidden is splitting one feature
  across several branches and folding each in turn: every one of those folds
  becomes its own commit of the release, and the release then carries as many
  subjects as the feature took corrections. Measured on 2026-12-16: the W4A8
  runtime LoRA arrived as seven scratch branches (`feat/moe/w4a8-lora`,
  `-routing2`, `-hbuf`, `-3d`, …) and therefore seven commits
  (`a6485c8bd9..aa8984e2a2`), with the tags `v0.35.0+justai1.10`–`.16` sitting
  on those test folds, so the tree that was measured and the tree that shipped
  had to be compared file by file to be told apart. It was folded once more,
  from one branch, and the seven are now archives.
- The gate is fatal and runs three checks no declaration can skip, and it does
  not prove a build. Before shipping, run the four image gates (numerics,
  rocprofv3 census, degenerescence n=1..16, aiperf c=1/8/64/prefill) **against
  the previous production image**.
- A fix lives on its own branch and is pushed; a correction that exists only
  inside the test that tests it is not a fix.
