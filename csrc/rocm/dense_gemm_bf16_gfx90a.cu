// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// vLLM-facing wrapper for the hardware-verified standalone dense bf16 GEMM
// (w4a8-moe-gfx90a branch dense-mfma-nopad-v1 @ a1d5692 + 5 commits,
// kernel/dense_gemm_bf16.hip vendored verbatim next to this file as
// dense_gemm_bf16_gfx90a_kernel.hip, sha256 e7b39c00...). gfx90a / MI210 only.
//
// The vendored file is the campaign artifact: its two kernels (path V, VALU,
// n <= 8; path M, MFMA, n > 8), its third one — path N, the MFMA path that
// fills the machine (§1.2-§1.4 of DENSE-MFMA-NOPAD-REPORT.md) — its measured
// plan table (kPlanN), its self-test and its CPU reference are what the
// numerics and perf gates ran against. NOTHING in it is modified here; this TU
// supplies only the host orchestration the standalone harness carries inside
// main(), plus the two integrations the seam requires:
//
//   * the workspace. Path N's split-K writes partials to scratch and reduces
//     them through a per-row-block counter; the harness keeps both in
//     process-global statics grown on demand by ensure_scratch() (hipMalloc +
//     hipMemset). vLLM cannot tolerate a hipMalloc inside a graph capture, so
//     prewarm() sizes that workspace for a shape BEFORE any capture — called
//     from the dispatch seam at weight-load time — and the per-call path then
//     finds it grown and never allocates. The kernel's own scratch protocol
//     (zeroed once, self-resetting, one launch at a time) is untouched.
//
//   * proof of use. stats() reports what the LAST launch chose (MT, split-K,
//     burst depth, grid) by reading the vendored file's own g_last_* reporting
//     variables, so an integration that "enabled" the path without running it
//     is visible instead of inferred from a PASS line.
//
// Contract (the kernel's): x [n, K] bf16, w [M, K] bf16, out [n, M] bf16, all
// 16-byte aligned and contiguous; K % 16 == 0; n in 1..32; no bias (the 444
// dense linears of the target model are bias-free); rounding on the store is
// RNE. Shapes are dispatched by the caller (layers/utils.py), which owns the
// routing table; this TU refuses anything outside the kernel's own contract
// rather than silently falling back to another path.

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

// Feature gate for the HOST functions. NOT __gfx90a__: that macro exists only
// in the device compilation pass, and a host function is compiled once, in the
// host pass, so a __gfx90a__-gated body would ship the refusal branch. The
// CMake define is set exactly when gfx90a is one of the target arches, and the
// vendored kernel's own #error guards the device pass against any other target.
#if defined(__HIPCC__) && defined(VLLM_ROCM_DENSE_GEMM_GFX90A)
#define __HIP__DENSE_GEMM_GFX90A__
#endif

// The vendored campaign kernel: device kernels + the host-side planner
// (plan_n / launch_n / ensure_scratch / kPlanN) + the standalone harness. The
// harness is dead code in a shared object (nothing calls it), but its entry
// point is a GLOBAL `main`, and this extension already carries one — the W4A8
// MoE wrapper #includes a second vendored campaign kernel with a harness of its
// own. Two global `main`s is a link error (ld.lld: duplicate symbol: main), so
// the entry point is renamed for the duration of the include. Nothing in the
// file changes: the sha256 the image build gates is the campaign's, and the
// rename only touches a symbol nothing in the wheel can call.
#define main dense_gemm_bf16_standalone_main
#include "dense_gemm_bf16_gfx90a_kernel.hip"
#undef main

namespace vllm {
namespace gfx90a_dense {

// The largest scratch a routed call can ask for, as a fraction of the KV budget
// it is worth arguing about: the measured table's grids are 16..288 workgroups
// (lm_head's 3880 is one of the three families the dispatcher does NOT route),
// so the real totals are 8..300 kB. This ceiling is belt and suspenders — the
// prewarm below sizes the workspace from the plan itself, not from this number.
constexpr size_t kPrewarmScratchBytes = 8u * 1024u * 1024u;

// What prewarm reserves for (M, K, n): the same arithmetic launch_n does, run
// through the same plan_n, so the two cannot disagree about how much scratch a
// call will need.
struct Need {
  size_t bytes;
  size_t slots;
};

inline Need workspace_need(int M, int K, int n) {
  const NPlan p = plan_n(M, K, n, 0, 0, 0);
  const int rwg = 16 * p.mt;
  const int gm = (M + rwg - 1) / rwg;
  if (p.nks <= 1) return Need{0, 0};
  return Need{(size_t)gm * p.nks * (size_t)n * (size_t)rwg * sizeof(float) + 4096,
              (size_t)gm + 1};
}

} // namespace gfx90a_dense
} // namespace vllm

// Sizes (and if needed grows) the split-K workspace for one shape, on the
// caller's stream-free host side. Returns {bytes the plan needs, counters it
// needs}; {0, 0} when the shape is outside the kernel's contract or the plan
// needs no scratch at all.
std::vector<int64_t> dense_gemm_bf16_gfx90a_prewarm(const at::Tensor& w,
                                                    int64_t n) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense;
  const at::cuda::OptionalCUDAGuard guard(w.device());
  if (w.dim() != 2) return {0, 0};
  const int64_t m = w.size(0);
  const int64_t k = w.size(1);
  if (k % 16 != 0 || m <= 0 || n < 1 || n > 32) return {0, 0};
  const Need need = workspace_need((int)m, (int)k, (int)n);
  // The plan's own need, floored at the ceiling: a shape whose plan comes from
  // the analytic fallback (not from kPlanN) then still lands inside a buffer
  // that is already large enough for it.
  const size_t bytes =
      need.bytes > kPrewarmScratchBytes ? need.bytes : kPrewarmScratchBytes;
  const size_t slots = need.slots > 4096 ? need.slots : 4096;
  TORCH_CHECK(ensure_scratch(bytes, slots),
              "dense_gemm_bf16_gfx90a_prewarm: the split-K workspace (", bytes,
              " B, ", slots, " counters) could not be allocated");
  return {(int64_t)need.bytes, (int64_t)need.slots};
#else
  (void)w;
  (void)n;
  return {0, 0};
#endif
}

void dense_gemm_bf16_gfx90a(at::Tensor& out, const at::Tensor& x,
                            const at::Tensor& w) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense;
  const at::cuda::OptionalCUDAGuard guard(x.device());

  TORCH_CHECK(x.is_cuda() && w.is_cuda(),
              "dense_gemm_bf16_gfx90a: operands must be on the GPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "dense_gemm_bf16_gfx90a: bf16 operands only");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "dense_gemm_bf16_gfx90a: contiguous operands only");
  TORCH_CHECK(w.dim() == 2 && x.dim() == 2, "dense_gemm_bf16_gfx90a: 2-D only");

  const int64_t M = w.size(0);
  const int64_t K = w.size(1);
  const int64_t n = x.size(0);
  TORCH_CHECK(x.size(1) == K, "dense_gemm_bf16_gfx90a: x is [", n, ", ",
              x.size(1), "] against a weight of K=", K);
  TORCH_CHECK(K % 16 == 0, "dense_gemm_bf16_gfx90a: K % 16 != 0 (K=", K, ")");
  TORCH_CHECK(n >= 1 && n <= 32, "dense_gemm_bf16_gfx90a: n=", n,
              " outside 1..32");

  const auto* xp = reinterpret_cast<const bfu16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const bfu16*>(w.data_ptr());
  auto* yp = reinterpret_cast<bfu16*>(out.data_ptr());
  TORCH_CHECK(out.numel() == n * M, "dense_gemm_bf16_gfx90a: out has ",
              out.numel(), " elements, expected ", n * M);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(wp) |
               reinterpret_cast<uintptr_t>(yp)) % 16 == 0,
              "dense_gemm_bf16_gfx90a: a 16-byte-aligned operand is required");

  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  // The kernel's own launcher, verbatim: it resolves the plan from its measured
  // table (kPlanN) and returns false only for a K % 16 or an n the mapping
  // cannot cover — both refused above, so a false here is a bug, not a shape.
  const bool ok = launch_n(xp, wp, yp, (int)n, (int)M, (int)K, /*mt=*/0,
                           /*u=*/0, /*ks=*/0, stream);
  TORCH_CHECK(ok, "dense_gemm_bf16_gfx90a: the kernel refused (n=", n,
              ", M=", M, ", K=", K, ")");
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "dense_gemm_bf16_gfx90a: device error: ",
              hipGetErrorString(err));
#else
  (void)out;
  (void)x;
  (void)w;
  TORCH_CHECK(false, "dense_gemm_bf16_gfx90a: not built for this target");
#endif
}

// What the LAST launch chose, straight from the vendored file's own reporting
// variables: {MT, split-K, burst depth, grid}. Zeroes before the first launch.
std::vector<int64_t> dense_gemm_bf16_gfx90a_stats() {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  return {g_last_nmt, g_last_nks, g_last_nu, g_last_ngm};
#else
  return {0, 0, 0, 0};
#endif
}
