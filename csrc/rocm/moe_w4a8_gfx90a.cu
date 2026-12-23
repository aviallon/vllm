// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// vLLM-facing wrapper for the hardware-verified standalone W4A8 MoE kernel
// (w4a8-moe-gfx90a branch m1-target-v1 @ 6ba26cea16, wave 15,
// kernel/moe_w4a8.hip vendored verbatim next to this file as
// moe_w4a8_gfx90a_kernel.hip, sha256 8ae2e285...). gfx90a / MI210 only.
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
//   * the wave-14/15 GEMV band. Inside it the kernel's shipped rule replaces
//     BOTH GEMMs with the dedicated streaming GEMV (moe_gemv_up_kernel does
//     gate_up + silu-mul + the per-32 quantize in one launch;
//     moe_gemv_down_kernel does down + the weighted atomic add). The band lives
//     in the harness's main(), which is dead code in a shared object, so this
//     TU mirrors the expression and the two launches (TARGETS-PROGRESS.md
//     §14/§15.1). The band is M <= 4 (total <= 32 slots), wave 15's measured
//     crossover (§15.3/§15.7: the GEMV wins by 15-52 % up to M=4, M=5-7 is a
//     tie band whose sign follows the routing draw, the GEMM wins from M=8).
//     Every other M keeps the GEMM path verbatim.
//
// Layout contract (the kernel's public format):
//   x          [M, K]           bf16 (quantized in-register) or fp32; fp16 is
//                               widened by the wrapper
//   w13        uint8, 2 int4 codes/byte ALONG K, low nibble = even k, KERNEL
//                               nibble convention (code>=0 ? code : code+16,
//                               moe_w4a8.hip:3001-3005; decoded by moe_dq4
//                               (nib^8)-8, :179). Rows are in the kernel's
//                               INTERNAL interleaved order (w13_phys_row: gate
//                               j at row 2j, up j at 2j+1) — the seam's packing
//                               branch applies that permutation at load time.
//                               SHAPE DEPENDS ON THE LAYOUT (weight_layout, the
//                               kernel's --wlayout):
//                                 V1 [E, 2I, K/2]              row-major
//                                 V2 [E, (2I)/RB, nkt*RB*KBB]  tile-transposed
//                                 V5 [E, (2I)/RB, region + wpad]  V2 + a hole
//                               (FORMAT-V2.md §2.1, FORMAT-V5.md §1). The
//                               buffer is validated by NUMEL against the
//                               layout's own size, so a wrong layout is a
//                               loud throw, not a silent wrong-row read.
//   w13_scale  [E, 2I, K/128]   fp32, same row order as w13, IN EVERY LAYOUT —
//                               the scales are the shape source below, because
//                               the packed buffer's shape is layout-dependent.
//   w2         uint8, same nibble convention, NOT permuted: V1 [E, K, I/2],
//                               V2/V5 [E, K/RB, nkt*RB*KBB (+ wpad)]
//   w2_scale   [E, K, I/128]    fp32
//   topk_ids   [M, topk]        int32, topk_weights [M, topk] fp32
//   out        [M, K]           bf16 written by the down GEMV's last block, or
//                               any float dtype via the fp32 accumulator
//
// Checksums: checksum_expert = -1 — the kernel's diagnostic int32 pre-scale
// checksums stay OFF (they exist for the standalone harness's run-to-run
// determinism checks, not for serving). The 8-byte buffers are still passed
// because the kernel type-checks the pointer.

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdlib>
#include <optional>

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

// The decode seam's three fusions, one runtime switch so a single image can
// measure them as separate arms (the same mechanism VLLM_ROCM_DENSE_GEMM_PATH_N
// uses for the path-N linears). Bits:
//   1  W1  the kernels read x in its own dtype and write the caller's dtype:
//          no bf16->fp32 widening copy, no fp32 accumulator copy-down.
//   2  W2  one prep launch (align + input quantize + accumulator zeroing)
//          replaces memset + histogram + schedule + scatter + act_quant +
//          memset. Bounded by (E <= 256, total <= 64), i.e. M <= 8.
//   4  W3  the router (see csrc/moe/topk_softmax_kernels.cu).
// The DEFAULT is the whole chain: a path that is proved to run and is neutral
// still becomes the default, or it dies unexercised. 0 restores the pre-chain
// path verbatim.
static inline int fuse_chain_flags() {
  static const int flags = [] {
    const char* e = std::getenv("VLLM_W4A8_FUSE_CHAIN");
    if (e == nullptr || *e == '\0') return 7;
    const int v = std::atoi(e);
    return (v < 0 || v > 7) ? 7 : v;
  }();
  return flags;
}

constexpr int kBlockN = BLOCK_N; // 64, from the vendored file
constexpr int kGroupK = GROUP_K; // 128, from the vendored file

// Weight-layout ids: the vendored kernel's own --wlayout argument values
// (0 = V1 row-major, every wave up to 7; 1 = V2 tile-transposed; 4 = V5, V2's
// bytes plus a per-row-block-region pad). One binary reads all three: the
// layout is a kernel argument, so an A/B differs only by address arithmetic.
constexpr int64_t kLayoutV1 = 0;
constexpr int64_t kLayoutV2 = 1;
constexpr int64_t kLayoutV5 = 4;

// Bytes the packed buffer must hold under a layout: V1 keeps one row of K/2
// bytes per output row; the tiled layouts group rows into (RB x KBB) blocks,
// and V5 adds `wpad` writable-but-never-read bytes to every (expert, row-block)
// region (FORMAT-V5.md §4).
static inline int64_t w_buffer_numel(int64_t layout, int64_t E, int64_t N,
                                     int64_t K, int64_t wpad) {
  const int64_t row_bytes = K / 2;
  if (layout == kLayoutV1) return E * N * row_bytes;
  constexpr int64_t RB = W_V2_RB, KBB = W_V2_KB / 2;
  const int64_t nrb = N / RB, region = (row_bytes / KBB) * RB * KBB;
  return E * nrb * (region + (layout == kLayoutV5 ? wpad : 0));
}

static inline int64_t align256(int64_t x) {
  return (x + 255) & ~static_cast<int64_t>(255);
}

// LoRA seam: hand the intermediate activation h = silu(gate)*up back to the
// caller in the model dtype and in (token, topk) pair order, so a rank-r
// down_proj delta (h . A^T) . B^T can be applied on top of this kernel's
// output. It reads the int8 yq the down GEMM consumes (with its own scales),
// NOT a second bf16 copy of h: the delta is then computed from exactly the
// activation the base product used, which is the only h this kernel has.
// The row stride is the caller's (workspace2 is [M, topk, max(N, K)] and the
// first I columns are the h it wants); `slot_pair` maps a slot to its pair
// index, so the export lands in (token, topk) order whatever the kernel's
// intra-expert scatter order was.
template <typename T>
__global__ void moe_export_h_kernel(const int8_t* __restrict__ yq,
                                    const float* __restrict__ ys, int ys_stride,
                                    const int32_t* __restrict__ slot_pair,
                                    T* __restrict__ h, int h_stride, int I,
                                    int total) {
  const int p = blockIdx.x; // one block per routed slot
  if (p >= total)
    return;
  const int8_t* src = yq + static_cast<size_t>(p) * I;
  T* dst = h + static_cast<size_t>(slot_pair[p]) * h_stride;
  // per-row (separate pipeline) or per-32-column-group (fused pipeline) scale
  const float* srow = ys + static_cast<size_t>(p) * ys_stride;
  const float s0 = srow[0];
  for (int j = threadIdx.x; j < I; j += blockDim.x) {
    const float s = (ys_stride == 1) ? s0 : srow[j >> 5];
    dst[j] = static_cast<T>(static_cast<float>(src[j]) * s);
  }
}

template <typename T>
static void export_h_launch(const int8_t* yq, const float* ys, int ys_stride,
                            const int32_t* slot_pair, T* h, int h_stride,
                            int I, int total, hipStream_t stream) {
  hipLaunchKernelGGL(moe_export_h_kernel<T>, dim3(total), dim3(128), 0, stream,
                     yq, ys, ys_stride, slot_pair, h, h_stride, I, total);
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

// LoRA down_proj delta, computed INSIDE this op.
//
// The delta is (h . A_e^T) . B_e^T per routed (token, expert) pair, h being the
// activation the down GEMM consumed -- kept here as the int8 yq and its scales.
// Inside the op is the only place that survives a replayed graph: a consumer
// reading these workspace regions from outside (HIP kernel, Triton kernel, plain
// torch ops -- all three measured) dies on the first replayed request, and the
// fault class follows the consumer (MEMORY_FAULT for HIP/Triton,
// HSA_STATUS_ERROR_EXCEPTION for torch).
//
// Punica's tensors are used as they are: add_lora_w2 applies no alpha (alpha/rank
// is merged into lora_b by LoRALayerWeights.optimize()), and lora_id indexes the
// stacked tensors directly, 0-based, base rows carrying -1
// (fused_moe_lora_op.py:187-194,258).
template <typename T>
__global__ void moe_w2_lora_delta_kernel(
    const int8_t* __restrict__ yq, const float* __restrict__ ys, int ys_stride,
    const int32_t* __restrict__ inv, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const T* __restrict__ lora_a,
    const T* __restrict__ lora_b, const int32_t* __restrict__ lora_slot,
    float* __restrict__ acc, int I, int K, int E, int r, int L, int topk_num,
    int32_t* __restrict__ lora_probe) {   // diagnostic: [applied, first_lid, L, total]
  const int p = blockIdx.x;
  const int token = p / topk_num;
  // `lora_slot` is PER TOKEN (token_mapping_meta.token_lora_mapping[:num_tokens]),
  // exactly what Punica's w2 is handed; -1 is the base, adapters are 0-based.
  const int lid = lora_slot[token];
  if (lora_probe != nullptr && threadIdx.x == 0) {
    atomicAdd(&lora_probe[0], 1);
    if (lora_probe[1] == 0) lora_probe[1] = lid + 1;   // 0 means "not set"
  }
  if (lid < 0 || lid >= L) return;
  if (lora_probe != nullptr && threadIdx.x == 0) {
    atomicAdd(&lora_probe[2], 1);   // how many pairs actually applied the delta
  }
  const int slot = inv[p];
  const int expert = topk_ids[p];
  if (expert < 0 || expert >= E) return;
  const float w = topk_w[p];
  const T* A = lora_a + (static_cast<size_t>(lid) * E + expert) * r * I;
  const T* B = lora_b + (static_cast<size_t>(lid) * E + expert) * K * r;
  extern __shared__ float sh[];
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  float c[8];
  for (int rr = 0; rr < r; ++rr) c[rr] = 0.f;
  for (int i = tid; i < I; i += nt) {
    const float scale =
        (ys_stride == 1) ? ys[slot] : ys[slot * ys_stride + (i >> 5)];
    const float h =
        static_cast<float>(yq[static_cast<size_t>(slot) * I + i]) * scale;
    for (int rr = 0; rr < r; ++rr) c[rr] += h * static_cast<float>(A[rr * I + i]);
  }
  for (int rr = 0; rr < r; ++rr) {
    sh[tid] = c[rr];
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
      if (tid < s) sh[tid] += sh[tid + s];
      __syncthreads();
    }
    c[rr] = sh[0];
    __syncthreads();
  }
  float* dst = acc + static_cast<size_t>(token) * K;
  for (int k = tid; k < K; k += nt) {
    float v = 0.f;
    for (int rr = 0; rr < r; ++rr)
      v += c[rr] * static_cast<float>(B[static_cast<size_t>(k) * r + rr]);
    // gfx90a's native f32 atomic add, not `atomicAdd(float*)`: that one lowers
    // to a cmpswap retry loop here, and every pair of a token targets the same
    // K row, so the retries collide. Same arithmetic (an exact fp32 add).
    moe_atomic_add_f32(dst + k, w * v);
  }
}

std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>,
           c10::optional<at::Tensor>, int64_t>
moe_w4a8_moe_gfx90a(
    at::Tensor& out,       // [M, K] any float dtype
    const at::Tensor& x,   // [M, K] bf16/fp16/fp32
    const at::Tensor& topk_ids,    // [M, topk] int32
    const at::Tensor& topk_weights, // [M, topk] fp32
    const at::Tensor& w13,   // [E, 2I, K/2] uint8, interleaved rows, KERNEL
                             //            nibble convention (see header)
    const at::Tensor& w13_scale, // [E, 2I, K/128] fp32, interleaved rows
    const at::Tensor& w2,    // [E, K, I/2] uint8, KERNEL nibble convention
    const at::Tensor& w2_scale, // [E, K, I/128] fp32
    int64_t topk, int64_t weight_layout, int64_t wpad,
    const std::optional<at::Tensor>& rot_signs, bool export_h,
    const std::optional<at::Tensor>& lora_a = std::nullopt,
    const std::optional<at::Tensor>& lora_b = std::nullopt,
    const std::optional<at::Tensor>& lora_slot = std::nullopt,
    const std::optional<at::Tensor>& lora_probe = std::nullopt) {
  // With export_h set the call also RETURNS the three regions a down_proj LoRA
  // delta needs: the int8 activation the down GEMM consumes (`yq`), its scales
  // (`ys`: one per row under the SEPARATE pipeline, one per 32 columns under the
  // FUSED one) and the slot -> (token, topk) pair map (`sorted`). They are views
  // of this call's own workspace -- and, in the SEPARATE pipeline, the scale
  // tensor itself -- so the extra return copies nothing and keeps that storage
  // alive. Dequantising `yq` into h is the caller's job, in Triton: on this
  // stack a HIP extension-kernel node that writes a graph-visible buffer faults
  // on replay, while a Triton kernel doing the same write replays (measured
  // 2026-12-17, both arms under FULL_AND_PIECEWISE with an adapter loaded).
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

  const int chain = vllm::gfx90a_w4a8::fuse_chain_flags();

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
  TORCH_CHECK(weight_layout == vllm::gfx90a_w4a8::kLayoutV1 ||
              weight_layout == vllm::gfx90a_w4a8::kLayoutV2 ||
              weight_layout == vllm::gfx90a_w4a8::kLayoutV5,
              "weight_layout must be 0 (V1), 1 (V2) or 4 (V5), got ",
              weight_layout);
  TORCH_CHECK(wpad >= 0 && wpad % 128 == 0,
              "wpad must be a non-negative multiple of 128 B, got ", wpad);
  TORCH_CHECK(w13_scale.dim() == 3 && w2_scale.dim() == 3,
              "weight scales must be 3-D [E, N, K/group]");

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  // The scales carry the logical shape in every layout (see the header).
  const int E = static_cast<int>(w13_scale.size(0));
  const int N1 = static_cast<int>(w13_scale.size(1)); // 2I
  const int I = N1 / 2;
  const int N2 = static_cast<int>(w2_scale.size(1)); // K (hidden)
  const int topk_i = static_cast<int>(topk);
  TORCH_CHECK(N1 == 2 * I && N1 > 0, "w13 scale rows must be 2*I > 0");
  TORCH_CHECK(w2_scale.size(0) == E, "w2 scale expert count mismatch");
  TORCH_CHECK(N2 == K, "w2 output dim must equal hidden K");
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
  {
    // The tiled layouts' divisibility contracts (FORMAT-V2.md §2.3): checked,
    // never assumed — a non-tiling shape would be an out-of-range offset.
    using namespace vllm::gfx90a_w4a8;
    if (weight_layout != kLayoutV1) {
      TORCH_CHECK(N1 % W_V2_RB == 0 && N2 % W_V2_RB == 0 &&
                      K % W_V2_KB == 0 && I % W_V2_KB == 0,
                  "layout v2/v5 needs N % ", W_V2_RB, " == 0 (N1=", N1,
                  ", N2=", N2, ") and K % ", W_V2_KB, " == 0 (K=", K,
                  ", I=", I, ")");
    }
    const int64_t pad = (weight_layout == kLayoutV5) ? wpad : 0;
    TORCH_CHECK(w13.numel() == w_buffer_numel(weight_layout, E, N1, K, pad),
                "w13 packed buffer is ", w13.numel(), " bytes but layout ",
                weight_layout, " with wpad=", pad, " needs ",
                w_buffer_numel(weight_layout, E, N1, K, pad));
    TORCH_CHECK(w2.numel() == w_buffer_numel(weight_layout, E, N2, I, pad),
                "w2 packed buffer is ", w2.numel(), " bytes but layout ",
                weight_layout, " with wpad=", pad, " needs ",
                w_buffer_numel(weight_layout, E, N2, I, pad));
  }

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
               ? (pick_block_m(total, E) > 64 ? 128 : 64)
               : pick_block_m(total, E);
  const int WAVES = pick_waves(BM, /*override_waves=*/0);
  const int block_k = 64; // the harness default (wave-3 tile)
  // The wave-6/8/10 shipped prefetch depth, keyed on the layout: PF=6 at the
  // 8-slot decode, else PF=1 under the tiled layouts and PF=2 under V1 — the
  // tiled layouts make the block's K-loop ONE sequential stream, so the deep
  // ring stops paying and costs resident blocks (FORMAT-V2.md §5, measured
  // 15-18 % under V2).
  const int pf =
      (total <= 8) ? 6 : (weight_layout != vllm::gfx90a_w4a8::kLayoutV1 ? 1 : 2);
  // The wave-7/9/10 shipped tile widths, per GEMM: the down GEMM's 128-col
  // tile pays from 256 slots (a 256-col tile is BEATEN by 128 there), and the
  // gate_up 128-col tile only exists under V5 and starts at 512 slots (§10).
  const bool wide_down = (BM == 16) && (total >= 256) && !separate;
  const bool wide_up = (BM == 16) &&
                       (weight_layout == vllm::gfx90a_w4a8::kLayoutV5) &&
                       (total >= 512);
  const int bn1 = wide_up ? 128 : 64;
  const int bn2 = wide_down ? 128 : 64;
  const int nblocks_max = (total + BM - 1) / BM + E;
  // WAVE 16 (prefill A-reuse): the N tile rides blockIdx.x in the separate
  // prefill band, so the column tiles of ONE row block are dispatched
  // adjacently and the blocks of that row group share the A tile out of L2.
  // Measured at M=32768: expert path −12.9 %, gemm1 −13.7 %, gemm2 −16.9 %
  // (RAPPORT-MOE-TILE.md). The band is where the row sweep is long enough for
  // a column tile to return to A rows the cache has already dropped.
  const bool gnmajor = separate && total_l > 8192;
  const int Ng1 = K / vllm::gfx90a_w4a8::kGroupK;
  const int Ng2 = I / vllm::gfx90a_w4a8::kGroupK;
  const int wlayout_i = static_cast<int>(weight_layout);
  const int wpad_i = static_cast<int>(
      weight_layout == vllm::gfx90a_w4a8::kLayoutV5 ? wpad : 0);

  // ---- the GEMV band: wave 15's crossover, not the harness's default ----
  // (TARGETS-PROGRESS.md §14/§15.1, §15.7). Every clause but M is a HARD
  // requirement of the kernels: the shape clauses are the divisibility the
  // in-flight batch (a compile-time GMAX) and the GEMV's per-32 folds are built
  // on; the fused atomic pipeline is the one whose epilogue the down GEMV
  // replaces. The M clause is the only tuning one, and the harness's main()
  // still defaults to the narrower template band; both kernel bodies loop over
  // the rows their schedule block owns, so M <= 4 is a measured threshold.
  constexpr int kGemvGmax = MOE_GEMV_GMAX_DFLT;
  const bool gemv_shape = (N1 % W_V2_RB == 0) && (N2 % W_V2_RB == 0) &&
                          (K % (128 * kGemvGmax) == 0) && (K % 128 == 0) &&
                          (I == 256) && (I % 32 == 0) && ((K >> 5) <= 64);
  const bool use_gemv = (MOE_GEMV_M1 != 0) && (M <= 4) && (total <= 32) &&
                        !separate && gemv_shape;

  // The prefill fast path: fp16 (scaled) gemm2 partials, the warp-per-slot
  // silu_mul_quant and the vectorised half reduce — the measured band only
  // (separate pipeline, BM=128, MODE 2, BK=64, one value per lane). Every other
  // geometry keeps the shipped path bit for bit.
  const bool fp16_vec = separate && (BM == 128) && (bmode == 2) &&
                        (block_k == 64) && ((I & 31) == 0) &&
                        ((I >> 5) <= 32);

  // Belt-and-suspenders: every instantiation this run will dispatch is
  // validated with the kernel's own matrix gate BEFORE launch, so a bad
  // resolve throws (TORCH_CHECK) instead of reaching dispatch_gemm's exit(2)
  // (which would kill the server process).
  {
    const int g1_epi = separate ? 0 : 1;
    const int g2_epi = separate ? (fp16_vec ? 5 : 0) : 2; // variant A
    TORCH_CHECK(gemm_combo_valid(BM, WAVES, block_k, bmode, g1_epi, bn1),
                "moe_w4a8_moe_gfx90a: no gemm1 instantiation for (BM=", BM,
                ", WAVES=", WAVES, ", BK=", block_k, ", MODE=", bmode,
                ", EPI=", g1_epi, ", BN=", bn1, ")");
    TORCH_CHECK(gemm_combo_valid(BM, WAVES, block_k, bmode, g2_epi, bn2),
                "moe_w4a8_moe_gfx90a: no gemm2 instantiation for (BM=", BM,
                ", WAVES=", WAVES, ", BK=", block_k, ", MODE=", bmode,
                ", EPI=", g2_epi, ", BN=", bn2, ")");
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

  // W1b: when the caller's dtype is bf16 and the down GEMV serves this shape,
  // the last block rounds the fp32 accumulator in its own launch and the
  // fp32->out copy node disappears. The arrival counter rides in the same
  // allocation, so the accumulator zeroing already covers it.
  const bool direct_out =
      (out.scalar_type() == at::kBFloat16) && (chain & 1) && use_gemv;
  // Flat on purpose: the arrival counter takes a slot past the tile, so a
  // consumer that needs 2-D must view it rather than lean on broadcasting.
  auto acc = at::empty({static_cast<int64_t>(M) * K + (direct_out ? 8 : 0)},
                       x.options().dtype(at::kFloat));
  float* d_out = acc.data_ptr<float>();
  int* d_ctr = direct_out ? reinterpret_cast<int*>(d_out + (size_t)M * K) : nullptr;
  const int n_zero = direct_out ? (M * K + 8) : (M * K);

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

  // Inputs: W1 lets the quantizer read the caller's own dtype — the widening
  // bf16->fp32 is exact, so doing it in-register computes the same maximum,
  // the same scale and the same codes as the widened copy did. fp16 and fp32
  // keep the old path: only bf16 is instantiated in the kernel, and only bf16
  // is what serving feeds it.
  at::Tensor x32;
  const float* d_x = nullptr;
  const __hip_bfloat16* d_xb = nullptr;
  if (x.scalar_type() == at::kFloat) {
    d_x = x.data_ptr<float>();
  } else if (x.scalar_type() == at::kBFloat16 && (chain & 1)) {
    d_xb = reinterpret_cast<const __hip_bfloat16*>(x.data_ptr());
  } else {
    x32 = at::empty({M, K}, x.options().dtype(at::kFloat));
    x32.copy_(x);
    d_x = x32.data_ptr<float>();
  }

  // ---- act rotation (QuaRot/ConvRot-like), launch-time switch -------------
  // A checkpoint quantised with the routed experts' weights rotated by a
  // block-diagonal signed Hadamard requires the SAME rotation on the
  // activation; without it the layer computes garbage. `rot_signs` is that
  // sign pattern (128 bits, 4 int32 words) and the quantizer applies it
  // in-register, so the layer pays no extra launch. The divisibility below is
  // the register layout's premise: one 128-element block is 128/CV CONSECUTIVE
  // threads of a single j-slice, and every thread's register chunk must be
  // fully owned (no partial j-slice), for BOTH launch sites' blockDim — the
  // fused prep quantizer runs 256 threads, the standalone one 64.
  const uint32_t* d_rot = nullptr;
  if (rot_signs.has_value()) {
    const at::Tensor& r = *rot_signs;
    TORCH_CHECK(r.scalar_type() == at::kInt && r.numel() == 4 && r.is_cuda() &&
                    r.is_contiguous(),
                "rot_signs must be a contiguous int32 CUDA tensor of 4 words "
                "(128 sign bits, bit k = sign of column k)");
    const int cv = (d_xb != nullptr) ? 8 : 4; // values per 16-byte load
    const int nb = vllm::gfx90a_w4a8::kGroupK / cv; // threads per rotation block
    const int nch = K / cv;                        // chunks in the row
    // A rotation block is `nb` CONSECUTIVE threads of one j-slice, and the
    // shuffle partners must stay inside a warp: nb <= 32, nb divides the
    // blockDim of each launch site, the row is a whole number of blocks, and
    // the chunks of one j-slice either fill the block's own window or are
    // fewer than one blockDim (the tail threads then own nothing).
    auto tiles = [&](int nt) {
      return nb <= 32 && nt % nb == 0 && nch % nb == 0 &&
             (nch <= nt || nch % nt == 0);
    };
    TORCH_CHECK(K % vllm::gfx90a_w4a8::kGroupK == 0,
                "act rotation needs K % 128 == 0, got K=", K);
    TORCH_CHECK(tiles(64) && tiles(256),
                "act rotation: K=", K, " (CV=", cv, ", nb=", nb, ", nch=", nch,
                ") does not tile into 128-element blocks over the quantizer's "
                "64- and 256-thread layouts");
    d_rot = reinterpret_cast<const uint32_t*>(r.data_ptr<int32_t>());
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

  // ---- align + act quant -------------------------------------------------
  // W2: at the decode band the whole prep is ONE launch — the ragged schedule
  // (histogram, prefixes, block table, slot scatter) and the input quantizer
  // run as sibling blocks, and the atomic target is zeroed on the way. That
  // replaces memset + hist + schedule + scatter + act_quant + memset, i.e. six
  // dependent launches for a few KiB of data each.
  //
  // The band covers the whole decode range, M <= 8 (total <= 64 slots): the
  // lean align keys on the slot count, not the token count — with
  // E <= blockDim every slot's position is `offsets[expert]` plus its rank
  // among the earlier slots of that expert, at most `total - 1` compares in
  // ONE workgroup. Above it the multi-block form stays, because one
  // workgroup would serialise a prefill.
  const bool prep_fused = (chain & 2) && (E <= 256) && (total <= 64) &&
                          !separate;
  if (prep_fused) {
    // shared: 4*E + 64 ints of tables/scan scratch + the prefetched ids.
    const size_t sh = (static_cast<size_t>(4) * E + 64 + total) * sizeof(int);
    if (d_xb != nullptr) {
      hipLaunchKernelGGL(moe_prep_decode_kernel<__hip_bfloat16>, dim3(1 + M),
                         dim3(256), sh, stream, d_xb, d_xq, d_xscale, K, d_topk,
                         d_offsets, d_sorted, d_inv, d_bexpert, d_brow0,
                         d_bnrows, d_nblocks, E, total, BM, d_out, n_zero,
                         nullptr, 0, d_rot);
    } else {
      hipLaunchKernelGGL(moe_prep_decode_kernel<float>, dim3(1 + M), dim3(256),
                         sh, stream, d_x, d_xq, d_xscale, K, d_topk, d_offsets,
                         d_sorted, d_inv, d_bexpert, d_brow0, d_bnrows,
                         d_nblocks, E, total, BM, d_out, n_zero, nullptr, 0,
                         d_rot);
    }
  } else {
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
    // act quant: per-token dynamic symmetric int8, scale = max|x|/127
    if (d_xb != nullptr) {
      hipLaunchKernelGGL(moe_act_quant_kernel<__hip_bfloat16>, dim3(M),
                         dim3(64), 0, stream, d_xb, d_xq, d_xscale, K, d_rot);
    } else {
      hipLaunchKernelGGL(moe_act_quant_kernel<float>, dim3(M), dim3(64), 0,
                         stream, d_x, d_xq, d_xscale, K, d_rot);
    }
  }

  // ---- gemm1 (gate_up). Template-argument launches go through dispatch_gemm
  // (the kernel's own instantiation dispatcher) via a (kern, blk) lambda —
  // hipLaunchKernelGGL is variadic and the template commas would split it.
  //   fused    (EPI 1): epilogue emits y_q + per-32 y_scale; C unused.
  //   separate (EPI 0): writes the fp32 intermediate to C=inter; y_scale unused.
  if (use_gemv) {
    // gate_up + silu-mul + per-32 quantize in ONE launch: one block per
    // (expert, 64-physical-row region), and a 64-row region is exactly one
    // 32-j quantization group (the w13 interleave puts gate j on row 2j).
    const size_t sh_up = static_cast<size_t>(K) +
                         static_cast<size_t>(W_V2_RB) *
                             static_cast<size_t>(K / 128 + 1) * 4;
    dim3 grid(nblocks_max, N1 / W_V2_RB, 1);
    auto UP = [&](auto kern) {
      hipLaunchKernelGGL(kern, grid, dim3(512), sh_up, stream, d_xq, d_xscale,
                         d_w13, d_w13s, wlayout_i, wpad_i, d_sorted, d_nblocks,
                         d_bexpert, d_brow0, d_bnrows, K, N1, Ng1, topk_i, d_yq,
                         d_ys32, -1, d_ck1);
    };
    UP(moe_gemv_up_kernel<kGemvGmax>);
  } else {
    dim3 grid(gnmajor ? N1 / bn1 : nblocks_max, gnmajor ? nblocks_max : N1 / bn1);
    void* c1 = separate ? static_cast<void*>(d_inter) : d_c_unused;
    float* ys1 = separate ? nullptr : d_ys32;
    auto L = [&](auto kern, dim3 blk) {
      // The wave-13/14 kernel's last two parameters are the split-K degree and
      // its completion flag. Default arguments do not exist in a kernel launch
      // expression, so they are passed explicitly: no split-K here (ksplit = 1),
      // which is the unsplit path this wrapper has always driven.
      hipLaunchKernelGGL(kern, grid, blk, 0, stream, d_xq, d_xscale, 1, d_w13,
                         d_w13s, wlayout_i, wpad_i, d_sorted, d_bexpert, d_brow0,
                         d_bnrows, d_nblocks, c1, K, N1, Ng1, topk_i, 0, -1,
                         d_ck1, d_yq, ys1, nullptr, nullptr, nullptr, 1, nullptr,
                         gnmajor ? 1 : 0);
    };
    if (separate)
      dispatch_gemm<0>(L, BM, WAVES, block_k, bmode, pf, bn1);
    else
      dispatch_gemm<1>(L, BM, WAVES, block_k, bmode, pf, bn1);
  }

  // ---- silu-mul + quant: SEPARATE pipeline only. Reads the interleaved
  // fp32 intermediate, emits y_q + PER-ROW y scales (the old quantization).
  if (separate) {
    if (fp16_vec) {
      // 8 slots per block, one warp each, no LDS and no barrier.
      hipLaunchKernelGGL(moe_silu_mul_quant_warp_kernel, dim3((total + 7) / 8),
                         dim3(256), 0, stream, d_inter, d_yq, d_ys, I, total);
    } else {
      size_t sh = (static_cast<size_t>(I) + 256) * sizeof(float);
      hipLaunchKernelGGL(moe_silu_mul_quant_kernel, dim3(total), dim3(256), sh,
                         stream, d_inter, d_yq, d_ys, I);
    }
  }

  // ---- gemm2 (down).
  //   fused    (EPI 2): per-32 A scales (stride I/32), atomic-add the
  //            topk-weighted result into out (zeroed here).
  //   separate (EPI 0): per-ROW A scales (stride 1), writes fp32 expert
  //            partials to C=eout (out is filled by the reduce below).
  {
    // The atomic target must be zeroed; W2's prep launch already did it (and
    // it also zeroed the arrival counter that follows it).
    if (!separate && !prep_fused)
      W4A8_GFX90A_CHECK(hipMemsetAsync(
          d_out, 0, static_cast<size_t>(n_zero) * 4, stream));
    if (use_gemv && direct_out) {
      // W1b: same arithmetic as the plain GEMV — fp32 atomics — with the
      // rounding to bf16 done by the last arriving block.
      dim3 grid(nblocks_max, N2 / W_V2_RB, 1);
      hipLaunchKernelGGL(moe_gemv_down_out_kernel, grid, dim3(512), 0, stream,
                         d_yq, d_ys32, I / 32, d_w2, d_w2s, wlayout_i, wpad_i,
                         d_sorted, d_nblocks, d_bexpert, d_brow0, d_bnrows, I,
                         N2, Ng2, topk_i, 1, d_out, d_topkw,
                         reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
                         d_ctr, M, -1, d_ck2);
    } else if (use_gemv) {
      // down as a GEMV: one block per (expert, 64-row region), thread = one
      // 32-k subgroup, so the thread's int32 IS the reference's flush unit.
      dim3 grid(nblocks_max, N2 / W_V2_RB, 1);
      hipLaunchKernelGGL(moe_gemv_down_kernel, grid, dim3(512), 0, stream, d_yq,
                         d_ys32, I / 32, d_w2, d_w2s, wlayout_i, wpad_i,
                         d_sorted, d_nblocks, d_bexpert, d_brow0, d_bnrows, I,
                         N2, Ng2, topk_i, 1, d_out, d_topkw, -1, d_ck2);
    } else {
      dim3 grid(gnmajor ? N2 / bn2 : nblocks_max, gnmajor ? nblocks_max : N2 / bn2);
      void* c2 = separate ? static_cast<void*>(d_eout) : d_c_unused;
      const float* as2 = separate ? d_ys : d_ys32;
      const int as_stride = separate ? 1 : (I / 32);
      auto L = [&](auto kern, dim3 blk) {
        hipLaunchKernelGGL(kern, grid, blk, 0, stream, d_yq, as2, as_stride,
                           d_w2, d_w2s, wlayout_i, wpad_i, d_sorted, d_bexpert,
                           d_brow0, d_bnrows, d_nblocks, c2, I, N2, Ng2,
                           topk_i, 1, -1, d_ck2, nullptr, nullptr, d_out,
                           d_topkw, d_inv, 1, nullptr, gnmajor ? 1 : 0);
      };
      if (separate) {
        // EPI 5 = the scaled fp16 partials; eout stays the same over-sized
        // fp32 buffer, written at half width.
        if (fp16_vec)
          dispatch_gemm<5>(L, BM, WAVES, block_k, bmode, pf, bn2);
        else
          dispatch_gemm<0>(L, BM, WAVES, block_k, bmode, pf, bn2);
      } else
        dispatch_gemm<2>(L, BM, WAVES, block_k, bmode, pf, bn2);
    }
  }

  // ---- weighted reduction: SEPARATE pipeline only (fp32 expert partials ->
  // out). Fused variant A: the reduction IS the gemm2 epilogue; nothing here.
  if (separate) {
    if (fp16_vec) {
      // Half the traffic, one routing lookup per thread, 16 B loads.
      dim3 grid(M, (K + 2047) / 2048);
      hipLaunchKernelGGL(moe_reduce_half_vec_kernel, grid, dim3(256), 0, stream,
                         reinterpret_cast<const __half*>(d_eout), d_topkw, d_inv,
                         d_out, K, topk_i);
    } else {
      dim3 grid(M, (K + 255) / 256);
      hipLaunchKernelGGL(moe_reduce_kernel<float>, grid, dim3(256), 0, stream,
                         d_eout, d_topkw, d_inv, d_out, K, topk_i);
    }
  }

  // ---- cast fp32 accumulator down to the output dtype ----
  // W1b folded this into the down GEMV for the decode band; everywhere else
  // (the GEMM band, fp16/fp32 callers) the copy stays.
  // ---- LoRA down_proj delta, in this same execution ----------------------
  // Launched on the same stream after gemm2's atomics, so it lands in the fp32
  // accumulator BEFORE the bf16 rounding below. yq/ys/inv are this call's own
  // regions -- reading them here is what cannot fail (see the kernel's header).
  if (lora_a.has_value() && lora_b.has_value() && lora_slot.has_value()) {
    const int L = static_cast<int>(lora_a->size(0));
    const int lr = static_cast<int>(lora_a->size(2));
    TORCH_CHECK(lr > 0 && lr <= 8, "in-op LoRA delta: rank in 1..8, got ", lr);
    TORCH_CHECK(lora_a->size(1) == E && lora_a->size(3) == I &&
                    lora_b->size(0) == L && lora_b->size(1) == E &&
                    lora_b->size(2) == K && lora_b->size(3) == lr,
                "in-op LoRA delta: unexpected A/B shapes");
    TORCH_CHECK(lora_slot->scalar_type() == at::kInt &&
                    lora_slot->numel() >= M && lora_slot->is_contiguous(),
                "in-op LoRA delta: lora_slot must be contiguous int32[M] "
                "(one entry per TOKEN, as Punica's w2 takes it)");
    const size_t shmem = static_cast<size_t>(256) * sizeof(float);
    int32_t* d_lprobe = nullptr;
    if (lora_probe.has_value()) {
      TORCH_CHECK(lora_probe->scalar_type() == at::kInt &&
                      lora_probe->numel() >= 4 && lora_probe->is_contiguous(),
                  "lora_probe must be a contiguous int32[4] buffer");
      d_lprobe = lora_probe->data_ptr<int32_t>();
      W4A8_GFX90A_CHECK(
          hipMemsetAsync(d_lprobe, 0, 4 * sizeof(int32_t), stream));
      W4A8_GFX90A_CHECK(hipMemsetAsync(d_lprobe + 3, total,
                                       1 * sizeof(int32_t), stream));
    }
    if (lora_a->scalar_type() == at::kBFloat16) {
      hipLaunchKernelGGL(
          (moe_w2_lora_delta_kernel<__hip_bfloat16>), dim3(total), dim3(256),
          shmem, stream, d_yq, separate ? d_ys : d_ys32,
          separate ? 1 : (I / 32), d_inv, d_topk, d_topkw,
          reinterpret_cast<const __hip_bfloat16*>(
              lora_a->data_ptr<at::BFloat16>()),
          reinterpret_cast<const __hip_bfloat16*>(
              lora_b->data_ptr<at::BFloat16>()),
          lora_slot->data_ptr<int32_t>(),
          d_out, I, K, E, lr, L, topk_i, d_lprobe);
    } else {
      TORCH_CHECK(lora_a->scalar_type() == at::kHalf,
                  "in-op LoRA delta: A/B must be bf16 or fp16");
      hipLaunchKernelGGL((moe_w2_lora_delta_kernel<__half>), dim3(total),
                         dim3(256), shmem, stream, d_yq, separate ? d_ys : d_ys32,
                         separate ? 1 : (I / 32), d_inv,
                         d_topk, d_topkw,
                         reinterpret_cast<const __half*>(
                             lora_a->data_ptr<at::Half>()),
                         reinterpret_cast<const __half*>(
                             lora_b->data_ptr<at::Half>()),
                         lora_slot->data_ptr<int32_t>(), d_out, I, K, E, lr, L,
                         topk_i, d_lprobe);
    }
    W4A8_GFX90A_CHECK(hipGetLastError());
  }

  if (!direct_out)
    out.copy_(acc.view({M, K}));

  auto err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "moe_w4a8_moe_gfx90a: device error: ",
              hipGetErrorString(err));

  if (!export_h)
    return {c10::nullopt, c10::nullopt, c10::nullopt, int64_t{0}};
  // Views, not copies: `yq`, `ys32` and `sorted` are regions of `ws`; under the
  // SEPARATE pipeline the per-row scales are their own tensor (`t_ys`).
  auto yq_view = ws.narrow(0, o.yq, static_cast<int64_t>(total) * I)
                     .view(at::kChar)
                     .view({total, I});
  auto sorted_view = ws.narrow(0, o.sorted, static_cast<int64_t>(total) * 4)
                         .view(at::kInt)
                         .view({total});
  const int64_t ys_stride = separate ? 1 : (I / 32);
  at::Tensor ys_view;
  if (separate) {
    ys_view = t_ys;
  } else {
    ys_view = ws.narrow(0, o.ys32, static_cast<int64_t>(total) * (I / 32) * 4)
                  .view(at::kFloat)
                  .view({total, I / 32});
  }
  return {yq_view, ys_view, sorted_view, ys_stride};
#endif // __HIP__MOE_W4A8_GFX90A__
}