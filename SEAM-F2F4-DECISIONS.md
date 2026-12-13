# SEAM F2–F4 — Decision briefs for the operator

Status: analysis only, nothing patched. All citations verified against git refs
`b6dde7d128` (HEAD at analysis time), campaign base `11903fab15`, upstream
`b624cae81f`, and the int-gpu1 session log
`tools/rebase-prep/evidence/gpu-validation/evidence-3c66771cd6/int-gpu1-attempt2-session.log`.
Note: a follow-up merge (sub-351, Option A) is in flight in the working tree; HEAD
moves when it lands. Every finding below is pinned to the refs above, not the tree.

---

## F2 — numa: campaign hardening vs upstream tests (3 failures)

### Premise correction (verified)
The task brief said "the merge took upstream's numa_utils.py (78 lines less than the
campaign base)". **That is not what git shows.** HEAD `vllm/utils/numa_utils.py` is
762 lines = upstream (691) **plus** the campaign additions (HEAD vs upstream: +85/−7;
HEAD vs campaign base: +289/−… net superset). The failing tests are the **upstream**
tests (absent from the campaign base), not campaign tests; the campaign's own NUMA
tests all pass (117 passed in the gate-4 run). The clash is: campaign *module
hardening* vs upstream *test expectations*.

### 1. What the merge changed
Both hardening mechanisms are campaign commit `8ec92d1761`
("fix(numa): refuse the bindings that would silently do nothing", 2026-12-05,
parallel.py +37 / numa_utils.py +62 / tests +165); both are absent upstream and
kept by the merge:

- **Per-rank list count** — HEAD `vllm/config/parallel.py:732-743` (validator) and
  `:1032-1051` (`numa_bind_entries_expected`). Campaign base: `:554-558`. Upstream:
  absent (only the basic non-negative/empty checks at `:654-662`, identical both sides).
- **Node-existence validation** — HEAD `vllm/utils/numa_utils.py:365-382`
  (`_validate_requested_numa_nodes`), called from `_get_numa_node` at `:397`.
  Campaign base: `:266` / `:298`. Upstream: absent entirely (numactl is the judge;
  a rejected binding drops the wrapper and the engine runs unbound with one warning —
  the exact failure the campaign docstring says it refuses).

The failing upstream tests come from `4d95f222e6` (PR #61258, "best-effort NUMA
binding by default", 2026-10-27): `tests/utils_/test_numa_utils.py:573`
(`…numa_lists_imply_numa_bind[nodes]`), `:887`
(`test_auto_numa_multi_node_topology_is_local`), `:987`
(`test_explicit_numa_nodes_bypass_auto_eligibility`).

### 2. What the tests assert (the contracts)
- `[nodes]` param: `ParallelConfig(numa_bind_nodes=[0,1])` with default TP=1 must be
  accepted and imply `numa_bind is True`. HEAD refuses at construction:
  `ValidationError: numa_bind_nodes has 2 entries but this launch has 1 local rank(s)`
  (log :6051-6066). The `[cpus]` param passes (the count check is nodes-only).
- The two topology tests fabricate nodes [2,3] / [7] without mocking sysfs; the
  campaign validator reads real sysfs (nodes 0,1 on this machine) and refuses:
  `ValueError: numa_bind_nodes requests NUMA node(s) [2, 3], which this machine does
  not have (available: [0, 1])…` (log :6121, :6170).
  Note the auto path can never contradict itself in production (auto-detected nodes
  also come from sysfs), so these two failures are **test-fixture** collisions, not
  runtime defects. UNVERIFIED: whether these tests pass on upstream CI (upstream has
  no validator, so trivially yes there; on a CI runner with different sysfs, unclear).

### 3. What each side provides
- Campaign: refuses a binding that would silently no-op (numactl rejects absent
  nodes → wrapper dropped → engine unbound; a list length ≠ rank count is an indexing
  bug caught at construction). Backed by 14 passing campaign tests incl.
  `test_parallel_config_accepts_one_node_entry_per_local_rank` and
  `test_validate_requested_numa_nodes_*` (test file :1240-1261 at HEAD).
- Upstream: permissive config; numactl decides at runtime. No machine-side check.

### 4. Options
- **(a) Keep campaign hardening, port the 3 upstream tests to its contract.**
  Port cost is small and mechanical: `[nodes]` param → a shape where 2 entries are
  legal (e.g. `tensor_parallel_size=2`, or `[0,0]`); the two topology tests → one
  added monkeypatch of `get_available_numa_nodes` (the campaign's own tests already
  use exactly this pattern at :1251/:1256; `_patch_auto_numa` at :634 patches
  `get_auto_numa_nodes` only). Breaks: nothing. Cost: ~15 test lines. Risk: a ported
  test asserts slightly less "raw" behavior — acceptable, the intent (lists imply
  bind; explicit nodes bypass eligibility) survives with a mocked sysfs.
- **(b) Restore upstream semantics (drop/relax the validators).** Breaks the ~14
  campaign tests from 8ec92d1761 and reintroduces the silent-unbound failure mode
  that commit exists to fix. Cost: campaign hardening gone + test rewrite. Risk:
  high — this is the "looks enabled, silently does nothing" class.
- **(c) Keep both via a config gate** (validator warn-only or env-gated). Possible,
  but adds config surface for a failure the docstring calls unacceptable; the
  guarantee becomes opt-out. Only if the operator wants upstream's permissive
  default.
- **(d) Drop the failing tests.** Not advisable: they test real upstream behaviors
  (implication, topology, eligibility bypass); porting keeps that coverage.

### 5. Recommendation (for operator confirmation, not decided)
**(a)** — the hardening is incident-motivated, its own tests are green, and the port
is a fixture fix on 3 upstream tests, not a semantic compromise. The production
behavior of the campaign module is unchanged either way on this cluster (nodes 0,1).

---

## F3 — branch_stats: module gained a 5th branch, campaign test kept verbatim (1 failure)

### 1. What the merge changed
Merge commit `a89afad9a6` extended
`vllm/model_executor/kernels/mhc/branch_stats.py:22-28`:
`BRANCHES = ("fused_seam", "aiter_delayed", "tilelang", "native")` → a 5-tuple with
`"aiter_fused_seam"` inserted second. The campaign base had the 4-tuple
(`11903fab15:…branch_stats.py:22`); **upstream has no branch_stats.py at all** (the
change is a merge-resolution edit on the campaign side, motivated by the new
dispatch branch it instruments). That branch: HEAD
`vllm/model_executor/layers/mhc.py:482-522` — aiter's fused delayed seam (gfx950):
`rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm` when `fn_packed` + bf16, else
`torch.ops.vllm.mhc_fused_post_pre_delayed_rms_norm_aiter`; records
`_record_seam_branch("aiter_fused_seam")` at `:521`. The module's own comment
(:19-21): "A new branch must be named here: an unnamed one is refused."

### 2. What the test asserts
`tests/kernels/mhc/test_mhc_branch_stats.py:22-37`
`test_counts_every_branch_and_reports_once` compares `branch_stats.counts()` to a
**hardcoded 4-key dict** (`fused_seam: 79, aiter_delayed: 0, tilelang: 0, native: 0`).
`counts()` returns every branch, zeros included (`branch_stats.py` counts():
`{branch: _counts.get(branch, 0) for branch in BRANCHES}`), so HEAD's dict has one
extra key. Failure text (log :3853-3875): "Left contains 1 more item:
{'aiter_fused_seam': 0}". The second test in the same file (`test_an_unnamed_branch_
is_refused`, :53-58) already uses the adaptive `dict.fromkeys(branch_stats.BRANCHES, 0)`
pattern and passes — the file is internally inconsistent about staleness.

### 3. What the module provides
The contract ("counts every branch, logs once per backbone pass of 80 seams") is
**preserved**; only the enumeration changed, deliberately, because a fifth dispatch
branch exists. On gfx90a the new branch is inert (`HAS_AITER_MHC_FUSED_POST_PRE_
DELAYED_RMS_NORM` is False in the nightly's aiter — the same symbol absence that
fails the 2 gfx942 tests in F4), but the counter is static and must name it.

### 4. Options
- **(a) Update the test expectation**: add `"aiter_fused_seam": 0` to the dict, or
  adopt the sibling test's adaptive pattern. One-line edit, CPU-only, no GPU run.
  Risk: none — it encodes exactly the new module contract.
- **(b) Remove the branch from the module**: deletes instrumentation of a real
  dispatch path and would make `record("aiter_fused_seam")` raise at runtime the
  moment the branch is taken. Wrong direction.
- **(c) Keep both / (d) drop the test**: not applicable — the test's guarantee
  (count-all + once-per-pass logging) still matters and the module is the newer truth.

### 5. Recommendation (for operator confirmation)
**(a)** — stale expectation against an intentional module change; the fix is to make
the test match the new BRANCHES (ideally adaptive, like its sibling). No decision
content beyond confirming the 5th branch is wanted — and it is: it is the only
counter for the aiter fused seam the merge itself added.

---

## F4 — dsv41 AMD model: campaign `mhc_pre_delayed` unpack sites gone (1 failure + 2 env)

### 1. What the merge changed
- Campaign base `vllm/models/deepseek_v41/amd/model.py`: **5 unpacked**
  `self.mhc_pre_delayed(...)` calls (:302, :316, :353, :367, :392), each into
  `residual, post_mix, res_mix, x, <attn|ffn>_pre` (5 names).
- Upstream `b624cae81f` same path: **0 unpacked `.mhc_pre_delayed(...)` calls**.
  The op is built at `:353` (`self.mhc_pre_delayed = MHCPreDelayedOp()`) and invoked
  via `partial` helpers from `vllm/models/deepseek_v41/amd/mhc.py`
  (`mhc_pre_delayed_seam:282`, `mhc_pre_delayed_overlap:84`,
  `mhc_pre_delayed_mxfp8:178`), wired at model.py :381/:477-482/:730-732. model.py
  still unpacks 5 names, but from `attn_pre_fn(`/`mhc_pre(` (:522, :536, :574, :589) —
  not from an attribute named `mhc_pre_delayed`.
- HEAD = upstream's machinery + a campaign adaptation at model.py :36-37 and
  :360-366: `self.fuse_seam_norm = HAS_MHC_FUSED_SEAM_NORM or
  HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM` — i.e. the merge **kept** the
  campaign Triton seam as a first-class fused path. `fused_seam.py` is byte-identical
  campaign→HEAD (empty diff), and the layer's fused branch is intact at HEAD
  `vllm/model_executor/layers/mhc.py:449-476` (`return residual, *rest` — 5 values,
  post folded into `residual_out`).

### 2. What the campaign test asserts
`tests/kernels/mhc/test_mhc_kernels.py:2847`
`test_mhc_fused_seam_return_contract_matches_consumer` — the regression guard for the
**justai108 load crash** (docstring): `MHCPreDelayedOp.forward_hip`'s fused branch
must return exactly `1 + seam_arity` (=5) values whichever branch serves. Method:
AST-scan `fused_seam.py` for `mhc_fused_seam_triton`'s return arity
(`_return_arity`, :2759) and AST-scan `models/deepseek_v41/amd/model.py` for
`.mhc_pre_delayed(...)` unpack arities (`_consumer_arities`, :2739-2756, which
**asserts the list is non-empty**), then call `forward_hip` for real and unpack the
5 names. Failure (log :5787-5830): the scan finds zero `.mhc_pre_delayed(...)`
unpacks in upstream's model.py → `AssertionError: no .mhc_pre_delayed(...) result is
unpacked in …/model.py`.

### 3. What upstream provides instead — equivalent or different?
**Behaviorally equivalent for the op's contract, relocated for the consumer.** The
5-value contract itself is unchanged and still the default dispatch on this platform:
HEAD's `forward_hip` tries the campaign Triton seam first (:449-476), then aiter
fused (:482-522, inert on gfx90a), then tilelang/native. Upstream's model reaches
the op through helper partials, so the tuple crosses files without ever being
unpacked as `.mhc_pre_delayed(...)`. **But the static pin is gone**: nothing today
checks that the helper return shape (`amd/mhc.py:300` annotates a 5-tuple; the
aiter branch returns `mhc_fused_post_pre_delayed(...)` unannotated) matches what
`forward_hip`'s branches produce — exactly the class of drift the justai108 incident
and this test exist for. The test is stale in *scan location*, not in the contract.
UNVERIFIED: whether upstream's machinery *supersedes* the campaign seam on
gfx950-class hardware — the DSv4.1 smoke was skipped in the gate-4 run; deciding
that is a separate (GPU) question and does not gate this test fix.
The 2 companion failures (`test_deepseek_v41_gfx942_seam_keeps_pre_delayed[no_post|
packed_fn]`, :2706, monkeypatching `aiter.ops.mhc.mhc_fused_post_pre_delayed` at
:2715) are an **environment gap** (nightly's aiter lacks the symbol), same family as
F5/F6 — not a merge-provenance decision.

### 4. Options
- **(a) Port the test to the new consumer shape.** Extend the scan to the real
  consumer sites: model.py's `= attn_pre_fn(…)` / `= mhc_pre(…)` unpacks (4 sites,
  all arity 5) and/or `amd/mhc.py`'s helper return annotations. Cost: moderate test
  surgery (~30-50 lines; the AST helpers exist). Risk: low; keeps the justai108
  guard. Caveat: a partial-based consumer is harder to scan statically than an
  attribute call — the port should scan for the helper *names* the model binds, not
  re-derive partials.
- **(b) Restore campaign model.py consumers.** Reverts upstream's whole dsv41 AMD
  machinery (akr, overlap stream, mxfp8 seams, mono decode) which is built on the
  helper wiring. Clearly wrong; listed for completeness.
- **(c) Keep both.** Not possible in one file: model.py has a single consumer shape
  post-merge. The only "both" is what the merge already did (keep the op's fused
  branch + wire `fuse_seam_norm`), which is done.
- **(d) Drop the test.** Loses the regression guard for a real production incident
  (model load died at a 6-vs-5 return). The fused branch is still the default dispatch
  path at HEAD, so the contract is still load-bearing. Not recommended.

### 5. Recommendation (for operator confirmation)
**(a)** — port the scan to the relocated consumer (model.py `attn_pre_fn`/`mhc_pre`
unpack sites, plus optionally the `amd/mhc.py` helper annotation). The contract is
unchanged and still exercised; only the test's search pattern is stale. The 2 gfx942
failures are **not** part of this decision — they close with the F5/F6 wheel-route
fix (install the image's real aiter), no operator choice needed beyond that track.

---

## Cross-cutting note
All three findings are **test-side staleness against intentionally-changed modules**;
no finding shows a production code defect on either side. None requires a GPU run to
decide (F3 is pure Python; F2's port is fixture-level; F4's port is a CPU-runnable
contract test). The one genuinely GPU-shaped question — whether upstream's AITER seam
should displace the campaign Triton seam on future hardware — is explicitly out of
scope of these three fixes and is flagged UNVERIFIED above.

---

## Postscript (after deliverable was written)
The Option-A seam merge landed as `05ebd35c43` (parents `b6dde7d128` + `5fbc04c1bf`),
touching none of the files cited above (w4a8 MoE seam only). All findings and line
citations in this brief remain valid against the new HEAD; `b6dde7d128` is its first
parent.
