"""Fill PORT-MAP.md's three generated blocks from the probe measurements."""
import json, re

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('PORTMAP_CACHE') or _HERE

DOC = os.path.join(_HERE, '..', 'PORT-MAP.md')

features = json.load(open(f'{CACHE}/features.json'))
features['feat/mhc/fused-seam']['commits'] += ['75ab820b7c', 'ce2e662a96', 'c717f7c6ea']
numstat = {}
for line in open(f'{CACHE}/numstat.txt'):
    a, d, p = line.rstrip('\n').split('\t')
    numstat[p] = (int(a) if a != '-' else 0, int(d) if d != '-' else 0)
STACKM = json.load(open(f'{CACHE}/measure-stack.json'))
STANDM = json.load(open(f'{CACHE}/measure-standalone.json'))
CAR_M = json.load(open(f'{CACHE}/measure-gfx90a-custom-ar.json'))
CODE = re.compile(r'^(vllm/|csrc/|cmake/|rust/|tests/)|^(CMakeLists\.txt|setup\.py|pyproject\.toml|rust-toolchain\.toml)$')

CAR_FILES = ['vllm/distributed/device_communicators/quick_all_reduce.py',
             'vllm/platforms/rocm.py',
             'vllm/distributed/device_communicators/custom_all_reduce.py',
             'csrc/custom_all_reduce.cu', 'csrc/custom_all_reduce.cuh',
             'csrc/custom_collective_common.cuh']

# (display name, json key, order, depends_on, in-M1, committed description)
ORDER = [
 ('feat/moe/w4a8-hip-gfx90a', 40, [], True,
  "the gfx90a W4A8 int8 MoE: vendored HIP kernel (`moe_w4a8_gfx90a.cu` 648 l. + `_kernel.hip` 6 625 l.), `Gfx90aW4A8Int8Experts`, the C++ bindings and the build hook. Carries W1 (fused casts/schedule in the seam) and the batch-8 MoE prep."),
 ('feat/quant/w4a8-oracle', 50, ['feat/moe/w4a8-hip-gfx90a'], True,
  "the oracle side of the same kernel: `w4a8_weight_layout()` (v1/v2/v5 + pad, `VLLM_W4A8_WEIGHT_LAYOUT`), the gfx90a selection, and the compressed-tensors method that loads the packed buffer."),
 ('feat/perf/dense-path-n', 60, [], True,
  "vendored dense bf16 MFMA kernel for n=6..8 (`dense_gemm_bf16_gfx90a*`, 2 283 l.), `VLLM_ROCM_DENSE_GEMM_PATH_N`, the per-stream split-K workspace (the race at c≥6), the unit-output reduction and the `lm_head` guard."),
 ('feat/perf/hc-ar-fused-seam', 70, [], True,
  "Qwen4's hyperconnection seam: `hc_ar.py` (488 l.), `kernels/mhc/fused_seam.py` (526 l.), `layers/mhc.py` — fuses the attention projection's all-reduce into the HC combine + grouped RMSNorm (`VLLM_HC_AR_FUSION`, default on)."),
 ('feat/perf/moe-triton-chain', 80, ['feat/moe/w4a8-hip-gfx90a'], True,
  "the Triton MoE chain around the kernel: W2 shared-expert row gate (`_fused_rowgate_sigmoid_mul_kernel`, `VLLM_ROWGATE_FUSION`), W3 row-wise router top-k (`csrc/moe/topk_softmax_kernels.cu` `selectTopkRow`), the router files `qwen3_moe.py` reaches."),
 ('feat/ar/gfx90a-custom-ar', 85, ['feat/build/gfx90a-enablement'], True,
  "the custom all-reduce on gfx90a: allowlist, CDNA2 system-scope release/acquire barriers, `VLLM_CUSTOM_ALLREDUCE_ALGO=2stage` reaching the C++ dispatch. Split out of `feat/ar/fused-ar-norm-quant` — this half is on the prod step (SERVING-PROFILE §4), the int8 3-way kernel is not."),
 ('feat/build/gfx90a-enablement', 90, [], True,
  "boot-path enablement of the other gfx90a accelerators: safer AITER paths (`_aiter_ops.py`, GDN `fused_recurrent` num_warps), quick-reduce fp16-overflow register."),
 ('feat/build/rust-frontend', 100, [], True,
  "the Rust OpenAI frontend: the two appended `EngineCoreOutput` fields and the `vllm-rs` wire (`VLLM_USE_RUST_FRONTEND=1`). Every pick conflicts: the Rust tree moved under `v0.35.0`."),
 ('feat/build/prompt-progress', 110, [], True,
  "`prompt_progress` streaming + `--enable-prompt-tokens-details` (upstream PR #40371 hardened): the billing-visible cached-token count."),
 ('feat/build/qwen4-parser', 120, [], True,
  "`--reasoning-parser qwen4` / `--tool-call-parser qwen4` agreement between the serving paths (`parser/abstract_parser.py`, `parser/engine/parser_engine.py`)."),
 ('feat/build/overload-retry-after', 130, [], True,
  "`--retry-after-on-overload`, admission control (`v1/engine/admission_control.py`, 148 l.) and the 429/Retry-After surface."),

 ('feat/moe/plugin-hooks', 140, [], False,
  "the three registration hooks the out-of-tree plugin needs: `register_oot_moe_backend` (`platforms/interface.py`), `register_oot_aiter_gate` (`_aiter_ops.py`), `weight_contract.py` + the router files that ask the gate. Inert without the plugin."),
 ('feat/moe/mi210-config-tables', 150, [], False,
  "six tuned `AMD_Instinct_MI210` fused-MoE tables (int8 w8a8 + bf16, E=128/N=512, E=256/N=256, E=256/N=512) and the int8-oracle opening to the AITER CK grouped backend."),
 ('feat/perf/moe-megakernel', 200, [], False,
  "the megakernel line: `moe_megakernel*.py` (5 046 l.), INC-A..D, the M-indexed tile tables — `VLLM_MOE_MEGAKERNEL` default off, never enabled by the prod arm."),
 ('feat/perf/moe-finalize-ar', 210, [], False,
  "`moe_finalize_ar` + kernels (1 387 l.): one collective for the routed and shared all-reduces instead of two."),
 ('feat/quant/w8a8-inductor-fusions', 220, [], False,
  "Inductor int8 norm→quant / act-quant motif fusion, `matcher_utils`, `normalize_auto_functionalized`, `triton_scaled_mm` (586 l.), `int8_utils` — the W8A8 lineage; `VLLM_FUSE_INT8_QUANT` ships off."),
 ('feat/ar/ar-norm-quant-3way', 230, [], False,
  "the 3-way Triton AR+add-RMSNorm+per-token-int8-quant kernel (1 021 l.) and its Inductor pass, plus the `VLLM_AR_*` spin/duty probes. Measured as the **unsplit** `feat/ar/fused-ar-norm-quant`; the gfx90a custom-AR commits belong to the row above."),
 ('feat/attn/triton-unified-int8', 240, [], False,
  "int8 KV / int8 QK^T Triton attention (`triton_unified_attention.py`, `triton_attn.py`): DSV4.1 decode/prefill."),
 ('feat/attn/dsv41-indexer', 250, [], False,
  "DSV4.1/GLM5.2 sparse indexer: streaming prefill top-k, `dsv41_int8_wo_a_bmm`, AITER MLA sparse split-K."),
 ('feat/quant/dsv41-requant', 260, [], False,
  "load-time requantisation (mxfp4→int4 W4A16, fp8→int8 PTPC), `quantization/online/int8`, DSV4.1 engram/quant config."),
]

# display name -> key in features.json (the map keeps the measured partition)
KEY = {
 'feat/perf/hc-ar-fused-seam': 'feat/mhc/fused-seam',
 'feat/build/gfx90a-enablement': 'feat/moe/aiter-gfx90a-paths',
 'feat/build/rust-frontend': 'feat/serve/rust-frontend',
 'feat/build/prompt-progress': 'feat/serve/prompt-progress',
 'feat/build/qwen4-parser': 'feat/docs/qwen4-parser',
 'feat/build/overload-retry-after': 'feat/serve/overload-retry-after',
 'feat/ar/ar-norm-quant-3way': 'feat/ar/fused-ar-norm-quant',
}

def key(display):
    return KEY.get(display, display)

def conflicts(meas, display):
    e = meas.get(key(display) if display != 'feat/ar/gfx90a-custom-ar' else 'gfx90a-custom-ar', [])
    if display == 'feat/ar/gfx90a-custom-ar':
        e = CAR_M
    clean = sum(1 for x in e if x['state'] == 'clean')
    conf = sum(1 for x in e if x['state'] == 'conflict')
    empty = sum(1 for x in e if x['state'] == 'empty')
    files = sorted({f for x in e for f in x['conflicts'] if CODE.match(f)})
    return len(e), clean, conf, empty, files

def files_of(display):
    if display == 'feat/ar/gfx90a-custom-ar':
        return [p for p in CAR_FILES if p in numstat]
    return [p for p in features[key(display)]['files'] if CODE.match(p)]

def table():
    out = ['| feature | commits | files | +/- | what it does (one line) | order | depends_on | stopped picks (stacked) | stopped picks (alone) |',
           '|---|---|---|---|---|---|---|---|---|']
    for feat, order, deps, qwen4, desc in ORDER:
        own = files_of(feat)
        a = sum(numstat.get(p, (0, 0))[0] for p in own)
        d = sum(numstat.get(p, (0, 0))[1] for p in own)
        n, c, k, _, files = conflicts(STACKM, feat)
        n2, c2, k2, _, files2 = conflicts(STANDM, feat)
        dep = ', '.join(f'`{x}`' for x in deps) if deps else '—'
        mark = '' if qwen4 else ' **(plugin)**'
        alone = f'{k2} / {n2} ({len(files2)} files)' if feat != 'feat/ar/gfx90a-custom-ar' else 'same'
        out.append(f"| `{feat}`{mark} | {n} | {len(own)} | +{a}/−{d} | {desc} | {order} | {dep} | "
                   f"{k} / {n} ({len(files)} files) | {alone} |")
    out.append("| `feat/moe/qwen4-model-registration` **(parked)** | 1 | 3 | +0/−0 | Qwen4 MoE registry + config adapter — net zero, upstream `937ab3837e` has it | — | — | 1 / 1 | 1 / 1 |")
    return '\n'.join(out)

def stack():
    out = ['```']
    out.append('--- the Qwen4 path, in integration order ---')
    for feat, order, deps, qwen4, desc in ORDER:
        if qwen4:
            out.append(f'{order:3d}  {feat}')
    out.append('--- out of the Qwen4 release: dedicated plugins ---')
    for feat, order, deps, qwen4, desc in ORDER:
        if not qwen4:
            out.append(f'{order:3d}  {feat}')
    out.append('```')
    out += ['',
            'Dependency edges inside M1: `w4a8-oracle → w4a8-hip-gfx90a` (the oracle names the '
            'experts class), `moe-triton-chain → w4a8-hip-gfx90a` (the chain dispatches into the '
            'modular kernel the experts class fills), `gfx90a-custom-ar → gfx90a-enablement` '
            '(both edit `vllm/platforms/rocm.py` and `_aiter_ops.py`/`quick_all_reduce.py`). '
            'Everything else merges on `v0.35.0` alone.']
    return '\n'.join(out)

def appendix():
    out, seen_all = [], set()
    for feat, order, deps, qwen4, desc in ORDER:
        n, c, k, _, files = conflicts(STACKM, feat)
        n2, c2, k2, _, files2 = conflicts(STANDM, feat)
        if not files and not files2:
            continue
        seen_all.update(files)
        out.append(f'### `{feat}` — {k} stopped pick(s) of {n}, {len(files)} conflicted code file(s)')
        out.append('')
        for f in files:
            out.append(f'* `{f}`' + ('' if f not in files2 else ' *(also alone)*'))
        out.append('')
    out.append(f'**{len(seen_all)} distinct conflicted code files over the whole M1 stack.** '
               'Cells outside `vllm/`, `csrc/`, `rust/`, `tests/` and the build files (reports, '
               '`tools/`, session TOMLs) are not listed: they ride along inside mixed commits and '
               'are not release content.')
    return '\n'.join(out)

text = open(DOC).read()
text = text.replace('<!--TABLE-->', table())
text = text.replace('<!--STACK-->', stack())
text = text.replace('<!--APPENDIX-->', appendix())
open(DOC, 'w').write(text)
print('filled; conflicted code files overall:', len({f for f, *_ in ORDER for f in conflicts(STACKM, f)[4]}))
