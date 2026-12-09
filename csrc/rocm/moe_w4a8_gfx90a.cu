// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// vLLM-facing wrapper for the hardware-verified standalone W4A8 MoE kernel
// (w4a8-moe-gfx90a @ bdc00f0, kernel/moe_w4a8.hip vendored verbatim next to
// this file as moe_w4a8_gfx90a_kernel.hip). gfx90a / MI210 only.
//
// The vendored file is the campaign artifact: its device kernels, its M-aware
// rule helpers (pick_pipeline_separate / pick_bmode_auto / pick_block_m /
// pick_waves / dispatch_gemm / gemm_combo_valid) and its CPU reference are
// what the correctness and perf gates ran against. NOTHING in it is modified
// here; this TU only supplies the host orchestration that the standalone
// harness carries inside main(), with the integrations the seam requires:
//
//   * routing comes from vLLM (topk_ids int32 [M, topk], topk_weights fp32
//     [M, topk]) — moe_topk_kernel is NOT launched; the align/schedule/scatter
//     chain consumes the incoming ids exactly as it consumes the router's;
//   * the kernel's OWN M-aware rule resolves the configuration for ANY M
//     (operator decision B, 2026-12-08: the HIP kernel serves ALL M; the
//     kernel's internal fused/separate + MODE + BM rule is the scaling
//     mechanism, so this wrapper drives it through the vendored pick_* and
//     dispatch_gemm rather than pinning one band). For M <= 512 (total <=
//     4096 slots) that rule resolves to the fused pipeline / MODE 0 / BM 16 /
//     WAVES 4 / BK 64 — byte-identical instantiations to the configuration
//     the M=1 (2.62x) and M=8 (1.47x) wins were measured in
//     (PERF-P2B-REPORT.md §6/§8.1); beyond it the separate pipeline takes
//     over exactly as the harness runs it.
//
// Layout contract (the kernel's public format, unchanged):
//   x          [M, K]           fp32 (the wrapper casts bf16/fp16 input up)
//   w13        [E, 2I, K/2]     uint8, 2 int4 codes/byte ALONG K, low nibble
//                               = even k, KERNEL nibble convention (code>=0 ?
//                               code : code+16, moe_w4a8.hip:1934; decoded by
//                               moe_dq4 (nib^8)-8, :179). Rows are in the
//                               kernel's INTERNAL interleaved order
//                               (w13_phys_row: gate j at row 2j, up j at
//                               2j+1) — the seam's packing branch applies that
//                               permutation at load time.
//   w13_scale  [E, 2I, K/128]   fp32, same row order as w13
//   w2         [E, K, I/2]      uint8, same nibble convention, NOT permuted
//   w2_scale   [E, K, I/128]    fp32
//   topk_ids   [M, topk]        int32, topk_weights [M, topk] fp32
//   out        [M, K]           any float dtype (gemm2 accumulates fp32,
//                               the wrapper casts down)
//
// Checksums: checksum_expert = -1 — the kernel's diagnostic int32 pre-scale
// checksums stay OFF (they exist for the standalone harness's run-to-run
// determinism checks, not for serving). The 8-byte buffers are still passed
// because the kernel type-checks the pointer.

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>

// Feature gate for the HOST function. NOT __gfx90a__: that macro exists
// only in the device compilation pass (the vendored file says so at its
// line 696), and a host function is compiled once — in the host pass — so
// a __gfx90a__-gated body would ship the refusal branch (measured in
// session w4a8-int-gpu2). The CMake define is set exactly when gfx90a is
// one of the target arches, and the vendored kernel's own #error guards the
// device pass against any other target.
#if defined(__HIPCC__) && defined(VLLM_ROCM_W4A8_GFX90A)
#define __HIP__MOE_W4A8_GFX90A__
#endif

// Error-checked HIP call. NOT named HIP_CHECK: the build's hipify step
// rewrites that token to CUDA_CHECK in this translation unit (measured in
// the w4a8-int wheel build), which the vendored file's own #define does not
// cover after rewriting.
#define W4A8_GFX90A_CHECK(call)                                                 \
  do {                                                                          \
    hipError_t _e = (call);                                                     \
    TORCH_CHECK(_e == hipSuccess,                                               \
                "moe_w4a8_moe_gfx90a: HIP error at ", __FILE__, ":", __LINE__,  \
                ": ", hipGetErrorString(_e));                                   \
  } while (0)

// The vendored campaign kernel: device kernels + the host-side M-aware rule
// helpers (pick_block_m / pick_pipeline_separate / pick_bmode_auto /
// pick_waves / dispatch_gemm / gemm_combo_valid) + the standalone harness
// (its main() is dead code in a shared object and is never called). Included
// verbatim — no edit, no -D surgery.
#include "moe_w4a8_gfx90a_kernel.hip"

namespace vllm {
namespace gfx90a_w4a8 {

constexpr int kBlockN = BLOCK_N; // 64, from the vendored file
constexpr int kGroupK = GROUP_K; // 128, from the vendored file

static inline int64_t align256(int64_t x) {
  return (x + 255) & ~static_cast<int64_t>(255);
}

// Byte offsets of the scratch regions inside the single workspace tensor.
// The workspace always carries the COMMON regions plus the fused pipeline's
// per-32 y scales; the SEPARATE pipeline's three large fp32 buffers (inter,
// per-row y scales, expert partials) are allocated separately by the caller
// only when the resolved rule selects it, so the decode band stays lean.
struct Offsets {
  int64_t xq;       // [M, K] int8
  int64_t xs;       // [M] fp32
  int64_t sorted;   // [total] int32
  int64_t inv;      // [total] int32
  int64_t counts;   // [E] int32
  int64_t cursor;   // [E] int32
  int64_t offsets;  // [E] int32
  int64_t bexpert;  // [nblocks_max] int32
  int64_t brow0;    // [nblocks_max] int32
  int64_t bnrows;   // [nblocks_max] int32
  int64_t nblocks;  // [1] int32
  int64_t yq;       // [total, I] int8 (written by gemm1 fused OR silu_mul_quant)
  int64_t ys32;     // [total, I/32] fp32 (fused per-32 y scales)
  int64_t ck1;      // [2] u64 (unused: checksum_expert = -1)
  int64_t ck2;      // [2] u64 (unused)
  // Workspace size in BYTES (the end offset). Not the slot count: the
  // allocation below is sized from this field, and a slot-count value here
  // under-allocates by ~3 orders of magnitude (the OOB corruption this
  // rename exists to prevent).
  int64_t ws_bytes;
};

static Offsets compute_offsets(int M, int E, int K, int I, int topk, int BM) {
  const int64_t total = static_cast<int64_t>(M) * topk;
  const int nblocks_max = (total + BM - 1) / BM + E;
  Offsets o;
  int64_t p = 0;
  o.xq = p;      p += align256(static_cast<int64_t>(M) * K);
  o.xs = p;      p += align256(static_cast<int64_t>(M) * 4);
  o.sorted = p;  p += align256(total * 4);
  o.inv = p;     p += align256(total * 4);
  o.counts = p;  p += align256(static_cast<int64_t>(E) * 4);
  o.cursor = p;  p += align256(static_cast<int64_t>(E) * 4);
  o.offsets = p; p += align256(static_cast<int64_t>(E) * 4);
  o.bexpert = p; p += align256(static_cast<int64_t>(nblocks_max) * 4);
  o.brow0 = p;   p += align256(static_cast<int64_t>(nblocks_max) * 4);
  o.bnrows = p;  p += align256(static_cast<int64_t>(nblocks_max) * 4);
  o.nblocks = p; p += align256(4);
  o.yq = p;      p += align256(total * I);
  o.ys32 = p;    p += align256(total * (I / 32) * 4);
  o.ck1 = p;     p += align256(8);
  o.ck2 = p;     p += align256(8);
  o.ws_bytes = p;
  return o;
}

} // namespace gfx90a_w4a8
} // namespace vllm

void moe_w4a8_moe_gfx90a(
    at::Tensor& out,       // [M, K] any float dtype
    const at::Tensor& x,   // [M, K] bf16/fp16/fp32
    const at::Tensor& topk_ids,    // [M, topk] int32
    const at::Tensor& topk_weights, // [M, topk] fp32
    const at::Tensor& w13,   // [E, 2I, K/2] uint8, interleaved rows, KERNEL
                             //            nibble convention (see header)
    const at::Tensor& w13_scale, // [E, 2I, K/128] fp32, interleaved rows
    const at::Tensor& w2,    // [E, K, I/2] uint8, KERNEL nibble convention
    const at::Tensor& w2_scale, // [E, K, I/128] fp32
    int64_t topk) {
#ifndef __HIP__MOE_W4A8_GFX90A__
  TORCH_CHECK(false, "moe_w4a8_moe_gfx90a: this build has no gfx90a W4A8 "
                     "MoE kernel (compiled without __gfx90a__)");
#else
  const at::cuda::OptionalCUDAGuard guard(x.device());

  // Runtime device check: the build gate admits the TU per arch, but the
  // DEVICE must be the one the kernel was verified on.
  const auto *props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props != nullptr && props->gcnArchName != nullptr &&
              strstr(props->gcnArchName, "gfx90a") != nullptr,
              "moe_w4a8_moe_gfx90a: device is not gfx90a (gcnArchName='",
              props ? props->gcnArchName : "?", "')");

  TORCH_CHECK(out.dim() == 2 && x.dim() == 2, "out/x must be 2-D");
  TORCH_CHECK(out.scalar_type() == x.scalar_type(),
              "out must match x dtype");
  TORCH_CHECK(out.size(1) == x.size(1), "out/x column mismatch");
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous(),
              "x/out must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 ||
              x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
              "x must be bf16/fp16/fp32");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.scalar_type() == at::kInt,
              "topk_ids must be int32 [M, topk]");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
              topk_weights.sizes() == topk_ids.sizes(),
              "topk_weights must be fp32 with topk_ids' shape");
  TORCH_CHECK(topk_ids.size(1) == topk, "topk mismatch");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous(),
              "topk_ids/topk_weights must be contiguous");
  TORCH_CHECK(w13.scalar_type() == at::kByte && w2.scalar_type() == at::kByte,
              "packed weights must be uint8");
  TORCH_CHECK(w13_scale.scalar_type() == at::kFloat &&
              w2_scale.scalar_type() == at::kFloat,
              "weight scales must be fp32");
  TORCH_CHECK(w13.is_contiguous() && w2.is_contiguous() &&
              w13_scale.is_contiguous() && w2_scale.is_contiguous(),
              "weight tensors must be contiguous");

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w13.size(0));
  const int N1 = static_cast<int>(w13.size(1)); // 2I
  const int I = N1 / 2;
  const int N2 = static_cast<int>(w2.size(1)); // K (hidden)
  const int topk_i = static_cast<int>(topk);
  TORCH_CHECK(w13.size(2) * 2 == K, "w13 packed K mismatch");
  TORCH_CHECK(N2 == K, "w2 output dim must equal hidden K");
  TORCH_CHECK(w2.size(2) * 2 == I, "w2 packed I mismatch");
  TORCH_CHECK(w13_scale.size(2) == K / vllm::gfx90a_w4a8::kGroupK &&
              w2_scale.size(2) == I / vllm::gfx90a_w4a8::kGroupK,
              "weight scale group count mismatch (group 128)");
  TORCH_CHECK(K % vllm::gfx90a_w4a8::kGroupK == 0 &&
              I % vllm::gfx90a_w4a8::kGroupK == 0,
              "K and I must be multiples of the 128 group size");
  TORCH_CHECK(N1 % vllm::gfx90a_w4a8::kBlockN == 0 &&
              N2 % vllm::gfx90a_w4a8::kBlockN == 0,
              "N must be a multiple of BLOCK_N=64");
  TORCH_CHECK(M > 0, "M must be positive");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const long total_l = static_cast<long>(M) * topk_i;
  const int total = static_cast<int>(total_l);

  // ---- the kernel's OWN M-aware rule, verbatim (PERF-P2B-REPORT.md §6) ----
  // These are the vendored file's static helpers, reachable because this TU
  // #includes it. resolve: pipeline (fused/separate), bmode (MODE), BM, WAVES,
  // BK=64 — exactly what the harness main() resolves before running.
  const bool separate = pick_pipeline_separate(M, total_l, E);
  const int bmode = pick_bmode_auto(total_l, separate, /*reduce_bf16=*/false);
  int BM = (separate && bmode == 2 && total_l > 8192)
               ? 64
               : pick_block_m(total, E);
  const int WAVES = pick_waves(BM, /*override_waves=*/0);
  const int block_k = 64; // the harness default (wave-3 tile)
  const int nblocks_max = (total + BM - 1) / BM + E;
  const int Ng1 = K / vllm::gfx90a_w4a8::kGroupK;
  const int Ng2 = I / vllm::gfx90a_w4a8::kGroupK;

  // Belt-and-suspenders: every instantiation this run will dispatch is
  // validated with the kernel's own matrix gate BEFORE launch, so a bad
  // resolve throws (TORCH_CHECK) instead of reaching dispatch_gemm's exit(2)
  // (which would kill the server process).
  {
    const int g1_epi = separate ? 0 : 1;
    const int g2_epi = separate ? 0 : 2; // reduce_bf16=false -> variant A
    TORCH_CHECK(gemm_combo_valid(BM, WAVES, block_k, bmode, g1_epi),
                "moe_w4a8_moe_gfx90a: no gemm1 instantiation for (BM=", BM,
                ", WAVES=", WAVES, ", BK=", block_k, ", MODE=", bmode,
                ", EPI=", g1_epi, ")");
    TORCH_CHECK(gemm_combo_valid(BM, WAVES, block_k, bmode, g2_epi),
                "moe_w4a8_moe_gfx90a: no gemm2 instantiation for (BM=", BM,
                ", WAVES=", WAVES, ", BK=", block_k, ", MODE=", bmode,
                ", EPI=", g2_epi, ")");
  }

  using namespace vllm::gfx90a_w4a8;
  const Offsets o = compute_offsets(M, E, K, I, topk_i, BM);
  auto ws = at::empty({o.ws_bytes}, x.options().dtype(at::kByte));
  uint8_t* base = ws.data_ptr<uint8_t>();
  auto f32 = [&](int64_t off) {
    return reinterpret_cast<float*>(base + off);
  };
  auto i32 = [&](int64_t off) {
    return reinterpret_cast<int32_t*>(base + off);
  };

  int8_t* d_xq = reinterpret_cast<int8_t*>(base + o.xq);
  float* d_xscale = f32(o.xs);
  int32_t* d_sorted = i32(o.sorted);
  int32_t* d_inv = i32(o.inv);
  int* d_counts = i32(o.counts);
  int* d_cursor = i32(o.cursor);
  int* d_offsets = i32(o.offsets);
  int* d_bexpert = i32(o.bexpert);
  int* d_brow0 = i32(o.brow0);
  int* d_bnrows = i32(o.bnrows);
  int* d_nblocks = i32(o.nblocks);
  int8_t* d_yq = reinterpret_cast<int8_t*>(base + o.yq);
  float* d_ys32 = f32(o.ys32);
  unsigned long long* d_ck1 =
      reinterpret_cast<unsigned long long*>(base + o.ck1);
  unsigned long long* d_ck2 =
      reinterpret_cast<unsigned long long*>(base + o.ck2);

  auto out_f32 = at::empty({M, K}, x.options().dtype(at::kFloat));
  float* d_out = out_f32.data_ptr<float>();

  // Separate-pipeline buffers (allocated ONLY when the rule selects it):
  //   inter  [total, N1] fp32  — gemm1 EPI0 output
  //   d_ys   [total]     fp32  — silu_mul_quant per-ROW y scales
  //   eout   [total, N2] fp32  — gemm2 EPI0 output (expert partials)
  at::Tensor t_inter, t_ys, t_eout;
  float *d_inter = nullptr, *d_ys = nullptr, *d_eout = nullptr;
  if (separate) {
    t_inter = at::empty({total_l, N1}, x.options().dtype(at::kFloat));
    t_ys = at::empty({total_l}, x.options().dtype(at::kFloat));
    t_eout = at::empty({total_l, N2}, x.options().dtype(at::kFloat));
    d_inter = t_inter.data_ptr<float>();
    d_ys = t_ys.data_ptr<float>();
    d_eout = t_eout.data_ptr<float>();
  }

  // Inputs: the act_quant kernel reads fp32 x; widening bf16/fp16 -> fp32 is
  // exact, done by torch's dtype-converting copy (one extra tensor only when
  // the input is not already fp32). Route tensors go in as-is.
  at::Tensor x32;
  const float* d_x;
  if (x.scalar_type() == at::kFloat) {
    d_x = x.data_ptr<float>();
  } else {
    x32 = at::empty({M, K}, x.options().dtype(at::kFloat));
    x32.copy_(x);
    d_x = x32.data_ptr<float>();
  }
  const int32_t* d_topk = topk_ids.data_ptr<int32_t>();
  const float* d_topkw = topk_weights.data_ptr<float>();
  const uint8_t* d_w13 = w13.data_ptr<uint8_t>();
  const float* d_w13s = w13_scale.data_ptr<float>();
  const uint8_t* d_w2 = w2.data_ptr<uint8_t>();
  const float* d_w2s = w2_scale.data_ptr<float>();

  // Dummy C for a GEMM instantiation that does not write C (the harness's
  // d_c_unused = the yq pointer; hipLaunchKernelGGL type-checks every arg).
  void* d_c_unused = d_yq;

  // ---- align: ragged schedule, fully device-side (no host sync) ----
  const int hist_blocks = (total + 255) / 256;
  const size_t sched_sh = (static_cast<size_t>(E) + 2048) * sizeof(int);
  W4A8_GFX90A_CHECK(
      hipMemsetAsync(d_counts, 0, static_cast<size_t>(E) * 4, stream));
  hipLaunchKernelGGL(moe_hist_kernel, dim3(hist_blocks), dim3(256), 0, stream,
                     d_topk, d_counts, total);
  hipLaunchKernelGGL(moe_schedule_kernel, dim3(1), dim3(1024), sched_sh,
                     stream, d_counts, d_offsets, d_cursor, d_bexpert,
                     d_brow0, d_bnrows, d_nblocks, E, BM);
  hipLaunchKernelGGL(moe_scatter_kernel, dim3(hist_blocks), dim3(256), 0,
                     stream, d_topk, d_cursor, d_sorted, d_inv, total);

  // ---- act quant: per-token dynamic symmetric int8, scale = max|x|/127 ----
  hipLaunchKernelGGL(moe_act_quant_kernel, dim3(M), dim3(64), 0, stream, d_x,
                     d_xq, d_xscale, K);

  // ---- gemm1 (gate_up). Template-argument launches go through dispatch_gemm
  // (the kernel's own instantiation dispatcher) via a (kern, blk) lambda —
  // hipLaunchKernelGGL is variadic and the template commas would split it.
  //   fused    (EPI 1): epilogue emits y_q + per-32 y_scale; C unused.
  //   separate (EPI 0): writes the fp32 intermediate to C=inter; y_scale unused.
  {
    dim3 grid(nblocks_max, N1 / kBlockN);
    void* c1 = separate ? static_cast<void*>(d_inter) : d_c_unused;
    float* ys1 = separate ? nullptr : d_ys32;
    auto L = [&](auto kern, dim3 blk) {
      hipLaunchKernelGGL(kern, grid, blk, 0, stream, d_xq, d_xscale, 1, d_w13,
                         d_w13s, d_sorted, d_bexpert, d_brow0, d_bnrows,
                         d_nblocks, c1, K, N1, Ng1, topk_i, 0, -1, d_ck1, d_yq,
                         ys1, nullptr, nullptr, nullptr);
    };
    if (separate)
      dispatch_gemm<0>(L, BM, WAVES, block_k, bmode);
    else
      dispatch_gemm<1>(L, BM, WAVES, block_k, bmode);
  }

  // ---- silu-mul + quant: SEPARATE pipeline only. Reads the interleaved
  // fp32 intermediate, emits y_q + PER-ROW y scales (the old quantization).
  if (separate) {
    size_t sh = (static_cast<size_t>(I) + 256) * sizeof(float);
    hipLaunchKernelGGL(moe_silu_mul_quant_kernel, dim3(total), dim3(256), sh,
                       stream, d_inter, d_yq, d_ys, I);
  }

  // ---- gemm2 (down).
  //   fused    (EPI 2): per-32 A scales (stride I/32), atomic-add the
  //            topk-weighted result into out (zeroed here).
  //   separate (EPI 0): per-ROW A scales (stride 1), writes fp32 expert
  //            partials to C=eout (out is filled by the reduce below).
  {
    dim3 grid(nblocks_max, N2 / kBlockN);
    if (!separate)
      W4A8_GFX90A_CHECK(hipMemsetAsync(
          d_out, 0, static_cast<size_t>(M) * K * 4, stream));
    void* c2 = separate ? static_cast<void*>(d_eout) : d_c_unused;
    const float* as2 = separate ? d_ys : d_ys32;
    const int as_stride = separate ? 1 : (I / 32);
    auto L = [&](auto kern, dim3 blk) {
      hipLaunchKernelGGL(kern, grid, blk, 0, stream, d_yq, as2, as_stride,
                         d_w2, d_w2s, d_sorted, d_bexpert, d_brow0, d_bnrows,
                         d_nblocks, c2, I, N2, Ng2, topk_i, 1, -1, d_ck2,
                         nullptr, nullptr, d_out, d_topkw, d_inv);
    };
    if (separate)
      dispatch_gemm<0>(L, BM, WAVES, block_k, bmode);
    else
      dispatch_gemm<2>(L, BM, WAVES, block_k, bmode);
  }

  // ---- weighted reduction: SEPARATE pipeline only (fp32 expert partials ->
  // out). Fused variant A: the reduction IS the gemm2 epilogue; nothing here.
  if (separate) {
    dim3 grid(M, (K + 255) / 256);
    hipLaunchKernelGGL(moe_reduce_kernel<float>, grid, dim3(256), 0, stream,
                       d_eout, d_topkw, d_inv, d_out, K, topk_i);
  }

  // ---- cast fp32 accumulator down to the output dtype ----
  out.copy_(out_f32);

  auto err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "moe_w4a8_moe_gfx90a: device error: ",
              hipGetErrorString(err));
#endif // __HIP__MOE_W4A8_GFX90A__
}