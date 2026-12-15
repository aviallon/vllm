"""Build the per-feature table for PORT-MAP.md from the probe measurements."""
import json, re, collections

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('PORTMAP_CACHE') or _HERE

CODE = re.compile(r'^(vllm/|csrc/|cmake/|rust/)|^(CMakeLists\.txt|setup\.py|pyproject\.toml|rust-toolchain\.toml)')

features = json.load(open(f'{CACHE}/features.json'))
features['feat/mhc/fused-seam']['commits'] += ['75ab820b7c', 'ce2e662a96', 'c717f7c6ea']

numstat = {}
for line in open(f'{CACHE}/numstat.txt'):
    a, d, p = line.rstrip('\n').split('\t')
    numstat[p] = (int(a) if a != '-' else 0, int(d) if d != '-' else 0)

stack = json.load(open(f'{CACHE}/measure-stack.json'))
stand = json.load(open(f'{CACHE}/measure-standalone.json'))

ORDER = ['feat/moe/plugin-hooks', 'feat/moe/w4a8-hip-gfx90a', 'feat/quant/w4a8-oracle',
         'feat/perf/dense-path-n', 'feat/mhc/fused-seam', 'feat/perf/moe-triton-chain',
         'feat/moe/mi210-config-tables', 'feat/ar/fused-ar-norm-quant',
         'feat/serve/rust-frontend', 'feat/serve/prompt-progress', 'feat/docs/qwen4-parser',
         'feat/serve/overload-retry-after', 'feat/perf/numa-worker',
         'feat/moe/aiter-gfx90a-paths',

         'feat/perf/moe-megakernel', 'feat/perf/moe-finalize-ar',
         'feat/quant/w8a8-inductor-fusions', 'feat/attn/triton-unified-int8',
         'feat/attn/dsv41-indexer', 'feat/quant/dsv41-requant']

def summ(res, feat):
    e = res.get(feat, [])
    clean = sum(1 for x in e if x['state'] == 'clean')
    conf = sum(1 for x in e if x['state'] == 'conflict')
    files = sorted({f for x in e for f in x['conflicts'] if CODE.match(f)})
    allfiles = sorted({f for x in e for f in x['conflicts']})
    return len(e), clean, conf, files, allfiles

rows = []
for feat in ORDER:
    n, c, k, files, allf = summ(stack, feat)
    n2, c2, k2, files2, _ = summ(stand, feat)
    own = [f for f in features[feat]['files'] if CODE.match(f)]
    add = sum(numstat.get(f, (0, 0))[0] for f in own)
    dele = sum(numstat.get(f, (0, 0))[1] for f in own)
    shared = [f for f in own if sum(1 for g in features if f in features[g]['files']) > 1]
    rows.append(dict(feat=feat, picks=n, clean=c, conf=k, conf_files=files,
                     picks_s=n2, clean_s=c2, conf_s=k2, conf_files_s=files2,
                     nfiles=len(own), add=add, dele=dele, shared=shared))

print('| feature | commits | appliqués propres | en conflit (empilé) | fichiers en conflit (code) | fichiers | +/- | conflit (seul) |')
print('|---|---|---|---|---|---|---|---|')
for r in rows:
    print(f"| `{r['feat']}` | {r['picks']} | {r['clean']} | {r['conf']} | {len(r['conf_files'])} | {r['nfiles']} | +{r['add']}/-{r['dele']} | {r['conf_s']} ({len(r['conf_files_s'])}) |")

print('\n\n### conflicted code files per feature (stacked)')
for r in rows:
    if not r['conf_files']:
        continue
    print(f"\n**{r['feat']}** ({r['conf']} conflits)")
    for f in r['conf_files']:
        print(f'  - `{f}`')

print('\n\n### totals')
tot_files = set()
tot_add = tot_dele = 0
for r in rows:
    own = [f for f in features[r['feat']]['files'] if CODE.match(f)]
    tot_files.update(own)
print('distinct code files across all features:', len(tot_files))
qwen4 = ORDER[:14]
qfiles = set()
for feat in qwen4:
    qfiles.update(f for f in features[feat]['files'] if CODE.match(f))
print('distinct code files in the 14 Qwen4 features:', len(qfiles))
essential = ['feat/moe/plugin-hooks', 'feat/moe/w4a8-hip-gfx90a', 'feat/quant/w4a8-oracle',
             'feat/perf/dense-path-n', 'feat/mhc/fused-seam', 'feat/perf/moe-triton-chain']
efiles = set()
for feat in essential:
    efiles.update(f for f in features[feat]['files'] if CODE.match(f))
print('distinct code files in the 6 essential features:', len(efiles))
a = sum(numstat.get(f, (0, 0))[0] for f in efiles)
d = sum(numstat.get(f, (0, 0))[1] for f in efiles)
print(f'  their +/- : +{a}/-{d}')

# conflicted files across the whole Qwen4 stack
qconf = sorted({f for feat in ORDER[:14] for f in summ(stack, feat)[3]})
print(f'\nconflicted code files over the whole Qwen4 stack: {len(qconf)}')
for f in qconf:
    print('  -', f)
json.dump({'rows': rows, 'qwen4_files': sorted(qfiles), 'essential_files': sorted(efiles),
           'qconf': qconf}, open(f'{CACHE}/report.json', 'w'), indent=1)
