"""Measure, per candidate feature, what a cherry-pick onto v0.35.0 costs.

standalone : fresh v0.35.0 tree, then the feature's commits in order.
stack      : fresh v0.35.0 tree, then every feature in stack order (the Qwen4
             lineage first), so a feature that depends on another is measured
             on top of its parent.

Conflict policy: a conflicted cherry-pick is resolved with `git checkout
--theirs` on the conflicted paths (keep OUR lineage's version of the file) and
the pick continues, so the next feature is measurable. That resolution is
mechanical: it also discards the v0.35.0-side content of those files, so a
stacked number is a lower bound for any file an earlier feature already
rewrote (the overlap set is reported separately).
"""
import json, subprocess, sys, os, collections

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('PORTMAP_CACHE') or _HERE

WT = os.environ.get('PORTMAP_WT') or '/home/aviallon/Programing/Pro/vllm-meta/vllm.worktrees/probe-portmap'
V035 = 'v0.35.0'

STACK = [
    # --- the Qwen4 W4A8 path, in integration order ---
    'feat/moe/plugin-hooks',
    'feat/moe/w4a8-hip-gfx90a',
    'feat/quant/w4a8-oracle',
    'feat/perf/dense-path-n',
    'feat/mhc/fused-seam',
    'feat/perf/moe-triton-chain',
    'feat/moe/mi210-config-tables',
    'feat/ar/fused-ar-norm-quant',
    'feat/serve/rust-frontend',
    'feat/serve/prompt-progress',
    'feat/docs/qwen4-parser',
    'feat/serve/overload-retry-after',
    'feat/perf/numa-worker',
    'feat/moe/aiter-gfx90a-paths',
    # --- explicitly out of the Qwen4 release: parked in dedicated plugins ---
    'feat/perf/moe-megakernel',
    'feat/perf/moe-finalize-ar',
    'feat/quant/w8a8-inductor-fusions',
    'feat/attn/triton-unified-int8',
    'feat/attn/dsv41-indexer',
    'feat/quant/dsv41-requant',
]

def git(*a, check=True):
    r = subprocess.run(['git', '-C', WT, *a], capture_output=True, text=True)
    if check and r.returncode not in (0, 1):
        raise RuntimeError(f'git {" ".join(a)} -> {r.returncode}\n{r.stderr[:800]}')
    return r

def reset():
    git('reset', '--hard', V035, check=True)
    git('clean', '-fdq')

def apply_one(h):
    """Returns ('clean'|'conflict'|'empty', [conflicted paths])."""
    r = git('cherry-pick', '--allow-empty', '-x', h)
    if r.returncode == 0:
        return 'clean', []
    out = r.stdout + r.stderr
    if 'nothing to commit' in out or 'empty' in out.lower() and 'CONFLICT' not in out:
        git('cherry-pick', '--abort', check=False)
        return 'empty', []
    conf = git('diff', '--name-only', '--diff-filter=U').stdout.split()
    # mechanical resolution: keep our lineage's version of every conflicted path
    for p in conf:
        subprocess.run(['git', '-C', WT, 'checkout', '--theirs', '--', p],
                       capture_output=True, text=True)
        subprocess.run(['git', '-C', WT, 'add', '--', p], capture_output=True, text=True)
    # a pick can also conflict on a path that no longer exists (rename/delete)
    still = git('diff', '--name-only', '--diff-filter=U').stdout.split()
    for p in still:
        subprocess.run(['git', '-C', WT, 'rm', '-q', '--ignore-unmatch', '--', p],
                       capture_output=True, text=True)
    git('add', '-A', check=False)
    cont = subprocess.run(['git', '-C', WT, '-c', 'core.editor=true', 'cherry-pick',
                           '--continue'], capture_output=True, text=True)
    if cont.returncode != 0:
        git('cherry-pick', '--abort', check=False)
        reset()
        return 'broken', conf
    return 'conflict', conf

def measure(features, only=None, mode='stack'):
    reset()
    res = collections.OrderedDict()
    for feat in features:
        if only and feat != only:
            # still apply it in stack mode, silently
            pass
        entries = []
        for h in features[feat]['commits']:
            state, conf = apply_one(h)
            entries.append({'commit': h, 'state': state, 'conflicts': conf})
            if state == 'broken':
                break
        res[feat] = entries
        if mode == 'standalone':
            reset()
    return res

def show(res, features):
    print(f"{'feature':40s} {'picks':>5s} {'clean':>5s} {'conf':>5s} {'broken':>6s}  conflicted files")
    for feat, entries in res.items():
        c = sum(1 for e in entries if e['state'] == 'clean')
        k = sum(1 for e in entries if e['state'] == 'conflict')
        b = sum(1 for e in entries if e['state'] == 'broken')
        files = sorted({f for e in entries for f in e['conflicts']})
        print(f'{feat:40s} {len(entries):5d} {c:5d} {k:5d} {b:6d}  {len(files)}')
        for f in files:
            print(f'      - {f}')

def main():
    features = json.load(open(f'{CACHE}/features.json'))
    # env-only commits that matched no rank rule: VLLM_MHC_FUSED_SEAM / HC_AR
    features['feat/mhc/fused-seam']['commits'] += ['75ab820b7c', 'ce2e662a96', 'c717f7c6ea']
    mode = sys.argv[1] if len(sys.argv) > 1 else 'stack'
    order = [f for f in STACK if f in features]
    missing = [f for f in features if f not in order]
    if missing:
        print('WARNING: features not in STACK:', missing, file=sys.stderr)
    # commits must be applied oldest-first: they are listed newest-first in json
    for feat in order:
        features[feat]['commits'] = list(reversed(features[feat]['commits']))
    res = measure(features, mode=mode)
    json.dump(res, open(f'{CACHE}/measure-{mode}.json', 'w'), indent=1)
    show(res, features)

if __name__ == '__main__':
    main()
