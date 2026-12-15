"""Assign every fork commit (b624cae81f..gfx90a) to a candidate release feature.

A feature = an ordered list of commits. Files are derived from the commits, so
a file touched by two features shows up in both (that overlap is a fact to
report, not an artefact to hide)."""
import json, re, collections

import os
_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('PORTMAP_CACHE') or _HERE


RULES = [
 # plumbing / plugin mechanism
 ('feat/moe/plugin-hooks', [
    r'^vllm/platforms/interface\.py$',
    r'^vllm/_aiter_ops\.py$',
    r'^vllm/model_executor/layers/fused_moe/weight_contract\.py$',
    r'^vllm/model_executor/layers/fused_moe/router/(fused_topk_router|aiter_shared_routed_fused_moe_router|gate_linear|rocm_fp32_router_gemm)\.py$',
 ]),
 # W4A8 quantisation method + oracle
 ('feat/quant/w4a8-oracle', [
    r'^vllm/model_executor/layers/fused_moe/oracle/.*\.py$',
    r'^vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a8_int8\.py$',
    r'^vllm/model_executor/layers/quantization/utils/quant_utils\.py$',
    r'^vllm/config/quantization\.py$',
 ]),
 # the gfx90a W4A8 HIP kernel + its experts class + the csrc build
 ('feat/moe/w4a8-hip-gfx90a', [
    r'^csrc/rocm/moe_w4a8_gfx90a',
    r'^csrc/rocm/(ops\.h|torch_bindings\.cpp)$',
    r'^csrc/(ops\.h|torch_bindings\.cpp)$',
    r'^CMakeLists\.txt$', r'^setup\.py$', r'^pyproject\.toml$',
    r'^vllm/_custom_ops\.py$',
    r'^vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe\.py$',
    r'^vllm/model_executor/layers/fused_moe/(__init__|fused_moe|config|modular_kernel)\.py$',
 ]),
 ('feat/moe/mi210-config-tables', [
    r'^vllm/model_executor/layers/fused_moe/configs/.*MI210.*\.json$',
    r'^benchmarks/kernels/benchmark_moe\.py$',
 ]),
 ('feat/perf/moe-megakernel', [
    r'^vllm/model_executor/layers/fused_moe/moe_megakernel.*\.py$',
    r'^vllm/v1/sample/ops/topk_topp_sampler\.py$',
    r'^csrc/rocm/moe_megakernel',
 ]),
 ('feat/perf/moe-finalize-ar', [
    r'^vllm/model_executor/layers/fused_moe/moe_finalize_ar.*\.py$',
    r'^vllm/model_executor/layers/fused_moe/experts/triton_moe_finalize_ar\.py$',
 ]),
 # Triton experts path: W3 router row-select, prep fusion, shared-expert rowgate
 ('feat/perf/moe-triton-chain', [
    r'^vllm/model_executor/layers/fused_moe/experts/triton_moe\.py$',
    r'^vllm/model_executor/layers/fused_moe/runner/moe_runner\.py$',
    r'^csrc/moe/topk_softmax_kernels\.cu$',
    r'^vllm/kernels/triton/fused_sigmoid_gate_mul\.py$',
 ]),
 ('feat/perf/dense-path-n', [
    r'^csrc/rocm/dense_gemm_bf16_gfx90a',
    r'^vllm/model_executor/layers/utils\.py$',
    r'^vllm/model_executor/layers/logits_processor\.py$',
 ]),
 ('feat/quant/w8a8-inductor-fusions', [
    r'^vllm/compilation/passes/fusion/(act_quant_fusion|rms_quant_fusion|matcher_utils)\.py$',
    r'^vllm/compilation/passes/utility/.*\.py$',
    r'^vllm/compilation/passes/vllm_inductor_pass\.py$',
    r'^vllm/compilation/passes/pass_manager\.py$',
    r'^vllm/model_executor/layers/fusion/fused_act_quant\.py$',
    r'^vllm/model_executor/layers/quantization/utils/int8_utils\.py$',
    r'^vllm/model_executor/layers/quantization/compressed_tensors/triton_scaled_mm\.py$',
    r'^vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8\.py$',
    r'^vllm/model_executor/kernels/linear/.*\.py$',
    r'^vllm/config/compilation\.py$',
    r'^csrc/libtorch_stable/quantization/.*',
 ]),
 ('feat/ar/fused-ar-norm-quant', [
    r'^vllm/kernels/triton/ar_norm_quant\.py$',
    r'^vllm/compilation/passes/fusion/(ar_norm_quant_fusion|allreduce_rms_fusion)\.py$',
    r'^csrc/(custom_all_reduce\.(cu|cuh)|custom_collective_common\.cuh)$',
    r'^csrc/libtorch_stable/custom_all_reduce\.cu$',
    r'^vllm/distributed/device_communicators/custom_all_reduce\.py$',
 ]),
 ('feat/mhc/fused-seam', [
    r'^vllm/models/qwen4_exp/.*\.py$',
    r'^vllm/model_executor/kernels/mhc/.*\.py$',
    r'^vllm/model_executor/layers/mhc\.py$',
    r'^vllm/model_executor/layers/mamba/.*\.py$',
    r'^vllm/third_party/flash_linear_attention/.*\.py$',
 ]),
 ('feat/attn/triton-unified-int8', [
    r'^vllm/v1/attention/ops/triton_unified_attention\.py$',
    r'^vllm/v1/attention/backends/triton_attn\.py$',
 ]),
 ('feat/attn/dsv41-indexer', [
    r'^vllm/v1/attention/backends/mla/.*\.py$',
    r'^vllm/v1/attention/ops/(rocm_aiter_mla_sparse|indexer_prefill_topk|dsv41_int8_wo_a_bmm)\.py$',
    r'^vllm/models/glm5next/.*\.py$',
    r'^vllm/model_executor/layers/sparse_attn_indexer\.py$',
 ]),
 ('feat/quant/dsv41-requant', [
    r'^vllm/models/deepseek_v41/.*\.py$',
    r'^vllm/models/deepseek_v4/.*\.py$',
    r'^vllm/model_executor/layers/quantization/mxfp4.*\.py$',
    r'^vllm/model_executor/layers/quantization/online/.*\.py$',
    r'^vllm/config/kernel\.py$',
 ]),
 ('feat/moe/aiter-gfx90a-paths', [
    r'^vllm/platforms/rocm\.py$',
    r'^vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe\.py$',
    r'^vllm/distributed/device_communicators/quick_all_reduce\.py$',
    r'^csrc/quickreduce/base\.h$',
    r'^csrc/libtorch_stable/(ops\.h|torch_bindings\.cpp)$',
 ]),
 ('feat/perf/numa-worker', [
    r'^vllm/utils/numa_utils\.py$',
    r'^vllm/v1/worker/gpu/(async_utils|model_runner)\.py$',
    r'^vllm/config/parallel\.py$', r'^vllm/config/vllm\.py$',
 ]),
 ('feat/serve/rust-frontend', [
    r'^rust/', r'^rust-toolchain\.toml$',
    r'^vllm/v1/engine/(__init__|async_llm)\.py$',
    r'^vllm/outputs\.py$',
    r'^vllm/entrypoints/serve/engine/protocol\.py$',
 ]),
 ('feat/serve/prompt-progress', [
    r'^vllm/entrypoints/generate/base/protocol\.py$',
    r'^vllm/v1/engine/output_processor\.py$',
    r'^vllm/sampling_params\.py$',
 ]),
 ('feat/serve/overload-retry-after', [
    r'^vllm/entrypoints/serve/exception_handling/.*\.py$',
    r'^vllm/entrypoints/serve/__init__\.py$',
    r'^vllm/entrypoints/(openai|generate)/.*_router\.py$',
    r'^vllm/entrypoints/openai/(chat_completion|completion)/.*\.py$',
    r'^vllm/v1/engine/admission_control\.py$',
    r'^vllm/exceptions\.py$',
    r'^vllm/config/scheduler\.py$', r'^vllm/v1/core/sched/scheduler\.py$',
    r'^vllm/v1/metrics/stats\.py$', r'^vllm/engine/arg_utils\.py$',
 ]),
 ('feat/docs/qwen4-parser', [r'^vllm/parser/.*\.py$']),
 ('feat/moe/qwen4-model-registration', [
    r'^vllm/model_executor/models/(registry|config|qwen3_moe)\.py$',
    r'^vllm/transformers_utils/config\.py$',
 ]),

 # ---- tests, routed to the feature they exercise ----
 ('feat/perf/moe-megakernel', [r'^tests/kernels/moe/test_(moe_megakernel|mfma_dense_gemm|moe_mk_gdn|moe_mk_persistent|moe_mk_sampling)\.py$']),
 ('feat/ar/fused-ar-norm-quant', [r'^tests/kernels/triton/test_ar_norm_quant\.py$']),
 ('feat/quant/w8a8-inductor-fusions', [r'^tests/kernels/quantization/test_scaled_mm_fused_quant\.py$']),
 ('feat/moe/w4a8-hip-gfx90a', [r'^tests/kernels/moe/test_moe_w4a8_gfx90a_integration\.py$', r'^tests/quantization/test_w4a8_int8_gfx90a_seam\.py$', r'^tests/kernels/core/test_fused_sigmoid_gate_mul\.py$', r'^tests/model_executor/layers/test_lmhead_skinny_gemm_guard\.py$', r'^tests/model_executor/test_enabled_custom_ops\.py$']),
 ('feat/moe/plugin-hooks', [r'^tests/kernels/moe/test_oot_moe_backend_hook\.py$', r'^tests/model_executor/layers/test_oot_aiter_topk_gate\.py$', r'^tests/quantization/test_w4a8_int8_weight_contract\.py$']),
 ('feat/mhc/fused-seam', [r'^tests/kernels/mhc/test_mhc_(kernels|branch_stats)\.py$']),
 ('feat/perf/moe-finalize-ar', [r'^tests/model_executor/test_moe_finalize_ar\.py$']),
 ('feat/perf/numa-worker', [r'^tests/utils_/test_numa_utils\.py$']),
 ('feat/attn/dsv41-indexer', [r'^tests/v1/attention/test_sparse_mla_backends\.py$', r'^tests/kernels/test_(indexer_prefill_topk|indexer_prefill_logits_blocks|sparse_indexer_rocm_ref|paged_mqa_logits_compiles|paged_mqa_logits_tiled|dsv41_int8_wo_a_bmm_interpreted)\.py$']),
 ('feat/quant/dsv41-requant', [r'^tests/models/test_(deepseek_v41_compile_support|dsv41_engram_diagnostics)\.py$', r'^tests/quantization/test_(mxfp4_int4_requant|online_int8_dense)\.py$', r'^tests/config/test_mode3_breakable_override\.py$']),
 ('feat/serve/prompt-progress', [r'^tests/entrypoints/openai/test_return_progress\.py$']),
 ('feat/serve/overload-retry-after', [r'^tests/v1/engine/test_admission_control\.py$', r'^tests/entrypoints/openai/test_tool_calls_serialization\.py$']),
 ('feat/serve/rust-frontend', [r'^tests/v1/engine/test_engine_core_output_fields\.py$']),
 ('feat/docs/qwen4-parser', [r'^tests/parser/.*\.py$']),
 ('feat/moe/plugin-hooks', [r'^tests/kernels/test_router_gemv_kernel_interpreted\.py$']),
]


SUBJECT_RULES = [
 (r'megakernel', 'feat/perf/moe-megakernel'),
 (r'moe-finalize-ar', 'feat/perf/moe-finalize-ar'),
 (r'ar_norm_quant|ar-norm|fused AR|AR\+norm|AR\+add-RMSNorm|gate-0|AR-vol|AR retraction|AR\+HC', 'feat/ar/fused-ar-norm-quant'),
 (r'mhc|fused seam|HC combine|hyperconnection', 'feat/mhc/fused-seam'),
 (r'path N|unit-output|per-stream workspace|split-K workspace', 'feat/perf/dense-path-n'),
 (r'rowgate|shared-expert gate|shared expert gate|MoE prep|moe prep|routing top-k|selectTopkRow|router', 'feat/perf/moe-triton-chain'),
 (r'plugin|out-of-tree|oot ', 'feat/moe/plugin-hooks'),
]

def subject_feature(subj):
    for pat, feat in SUBJECT_RULES:
        if re.search(pat, subj, re.I):
            return feat
    return None

CODE = re.compile(r'^(vllm/|csrc/|cmake/|rust/|tests/)|^(CMakeLists\.txt|setup\.py|pyproject\.toml|rust-toolchain\.toml)$')

def feature_of(path):
    for feat, pats in RULES:
        for p in pats:
            if re.search(p, path):
                return feat
    return None

def read_commits():
    # numstat form: COMMIT <hash> <subject>, blank line, then "add\tdel\tpath"
    commits, cur = [], None
    for line in open(f'{CACHE}/ours_numstat.txt'):
        line = line.rstrip('\n')
        if line.startswith('COMMIT '):
            if cur: commits.append(cur)
            _, h, s = line.split(' ', 2)
            cur = {'hash': h, 'subj': s, 'files': [], 'weight': __import__('collections').Counter()}
        elif line.strip():
            a, d, p = line.split('\t')
            cur['files'].append(p)
            cur['weight'][p] = (int(a) if a != '-' else 0) + (int(d) if d != '-' else 0)
    if cur: commits.append(cur)
    return commits

def main():
    commits = read_commits()
    numstat = {}
    for line in open(f'{CACHE}/numstat.txt'):
        a, d, p = line.rstrip('\n').split('\t')
        numstat[p] = (int(a) if a != '-' else 0, int(d) if d != '-' else 0)

    unassigned_commit = []
    feats = collections.defaultdict(lambda: {'commits': [], 'files': collections.Counter()})
    for c in commits:
        votes = collections.Counter()
        for f in c['files']:
            ft = feature_of(f)
            if ft: votes[ft] += max(1, c['weight'].get(f, 0))
        code = [f for f in c['files'] if CODE.match(f)]
        subj_feat = subject_feature(c['subj'])
        if subj_feat and code:
            feats[subj_feat]['commits'].append(c['hash'])
            for f in code:
                feats[subj_feat]['files'][f] += 1
            continue
        if not votes:
            if code: unassigned_commit.append(c)
            continue
        dom = votes.most_common(1)[0][0]
        feats[dom]['commits'].append(c['hash'])
        for f in c['files']:
            if CODE.match(f):
                feats[dom]['files'][f] += 1

    print('== features (code commits only; docs/tools artefacts excluded) ==')
    out = {}
    for feat, d in sorted(feats.items()):
        add = sum(numstat.get(f, (0, 0))[0] for f in d['files'])
        dele = sum(numstat.get(f, (0, 0))[1] for f in d['files'])
        print(f"{feat:38s} commits={len(d['commits']):3d} files={len(d['files']):3d} +{add}/-{dele}")
        out[feat] = {'commits': d['commits'], 'files': dict(d['files'])}
    print('\n== commits touching code but matching no feature ==')
    for c in unassigned_commit:
        print(c['hash'], c['subj'], [f for f in c['files'] if CODE.match(f)][:4])

    # files touched by more than one feature
    owner = collections.defaultdict(list)
    for feat, d in feats.items():
        for f in d['files']:
            owner[f].append(feat)
    shared = {f: v for f, v in owner.items() if len(v) > 1}
    print(f'\n== {len(shared)} code files owned by >1 feature ==')
    for f, v in sorted(shared.items(), key=lambda kv: -len(kv[1])):
        print(f'{f}  <- {v}')
    json.dump(out, open(f'{CACHE}/features.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
