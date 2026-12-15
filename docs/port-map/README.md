# docs/port-map — the measurement behind `docs/PORT-MAP.md`

Inputs and scripts, so every number in `PORT-MAP.md` can be re-derived instead of
trusted. Nothing here runs in CI; `PORT-MAP.md` is the document.

| file | what it is |
|---|---|
| `classify.py` | the commit → feature rule table (subject cue, then changed-line vote). Reads `../$.cache/portmap/ours_numstat.txt` by default; see "Regenerate". |
| `probe.py` | the cherry-pick probe: `python3 probe.py stack` or `… standalone`. Writes `measure-<mode>.json`. |
| `report.py` | the per-feature table and the per-feature conflict lists. |
| `fill_doc.py` | fills `PORT-MAP.md`'s three generated blocks (`<!--TABLE-->`, `<!--STACK-->`, `<!--APPENDIX-->`). Re-running it on an already-filled document does nothing (the markers are gone) — restore them from `git show HEAD~1:docs/PORT-MAP.md` first. |
| `features.json` | the partition actually used: feature → commits → code files. |
| `measure-stack.json` | per-commit cherry-pick outcome, features applied in integration order. |
| `measure-standalone.json` | same, each feature on a fresh `v0.35.0`. |
| `measure-gfx90a-custom-ar.json` | the `feat/ar/gfx90a-custom-ar` split, measured separately (4 commits, 1 empty). |
| `numstat.txt` | `git diff --numstat --no-renames b624cae81f...gfx90a`. |
| `file_status.json` | per changed path: does it exist in `v0.35.0`, did upstream change it between `v0.35.0` and `b624cae81f`, `+/-`. |

## Regenerate

```
cd <repo>
git log --no-merges --format='COMMIT %h %s' --numstat \
    b624cae81f..gfx90a > /tmp/ours_numstat.txt        # classify.py reads this path
git diff --numstat --no-renames b624cae81f...gfx90a > docs/port-map/numstat.txt
python3 docs/port-map/classify.py                     # writes features.json
git worktree add /home/aviallon/Programing/Pro/vllm-meta/vllm.worktrees/probe-portmap v0.35.0
python3 docs/port-map/probe.py stack
python3 docs/port-map/probe.py standalone
python3 docs/port-map/report.py
python3 docs/port-map/fill_doc.py                     # after restoring the markers
git worktree remove /home/aviallon/Programing/Pro/vllm-meta/vllm.worktrees/probe-portmap
```

`probe.py` hardcodes the probe worktree path (`WT` at the top of the file) and
the `STACK` order; both are meant to be edited, not parameterised — the map is a
snapshot of one integration order.

## What the numbers do *not* say

The probe resolves a conflicted pick with `git checkout --theirs`, which keeps our
lineage's version of the file and drops the `v0.35.0` side. It keeps the next
feature measurable; it is not a port. `--theirs` also means a file already
rewritten by an earlier feature cannot conflict a second time: the stacked column
is a lower bound, and the `standalone` column exists to bound that bias.

`report.py` prints the **raw** partition — the feature names as `classify.py`
labels them (`feat/mhc/fused-seam`, `feat/serve/rust-frontend`, …).
`PORT-MAP.md` shows the renamed view of the same measurements, because two of
those names are split or misnamed once the Qwen4 path is decided (`fused-ar-norm-quant`
→ `gfx90a-custom-ar` + `ar-norm-quant-3way`, `aiter-gfx90a-paths` →
`gfx90a-enablement`). `fill_doc.py` carries the mapping.
