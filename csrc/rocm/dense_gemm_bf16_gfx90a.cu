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

// ===========================================================================
// PATH L — path N's grid, plan and split-K protocol, with the weight read
// fully coalesced through a padded LDS stage.
// ===========================================================================
//
// Path N reads a 16x16 weight tile with lane l holding row l%16 and k-group
// l/16: eight bytes per lane, so one instruction touches 16 distinct 128-byte
// lines and uses 32 bytes of each. The campaign measured that pattern at
// 926-1100 GB/s in a pure-load probe against 1426 for a fully coalesced one, and
// the kernel at 703 GB/s of the 1100 — the loss is the load width and the
// pipeline, not the MFMA (DENSE-MFMA-NOPAD-REPORT.md §5.2-5.3).
//
// This path keeps everything the campaign proved — the grid, the split-K scratch
// and its last-workgroup reduction, the MFMA and its operand mapping — and
// changes only how the weight reaches the MFMA:
//
//   * the load is 32 contiguous bytes per lane, so four lanes cover one whole
//     128-byte line and 256 lanes cover 64 rows x 4 k-steps in two instructions;
//   * the panel is staged in LDS with a +8-element row pad, which puts row r at
//     bank 4r mod 32: 16 distinct banks for the 16 rows one MFMA reads, i.e. the
//     4-cycle floor of a 512-byte wavefront read, and the same pad makes a
//     16-byte store land on 8 lanes per bank group — balanced on both sides;
//   * the MFMA reads its 8 bytes per lane from LDS instead of from global.
//
// The workgroup is 64 rows wide (four 16-row tiles) and each wave owns one
// tile, so unlike path N no four-way LDS reduction is needed at the end: a
// wave's accumulators are its own rows. K is split across workgroups only.
//
// Two stage buffers, S k-steps each, one __syncthreads per stage: stage i+1 is
// written to the other buffer while stage i is consumed.
namespace vllm {
namespace gfx90a_dense_l {

constexpr int RW = 16;   // one MFMA weight tile
constexpr int MT = 4;    // tiles per workgroup = waves per workgroup
constexpr int RWG = RW * MT;

inline int l_ceil16(int v) { return ((v + 15) / 16) * 16; }

// The k-split for path L: workgroups of 64 rows leave the M axis short for every
// family but lm_head, so K is split until the grid can fill the machine — bounded
// twice, and the second bound is the one that matters:
//
//   * each workgroup still gets two stages (KC = ceil16(K/nks) >= 2*LS);
//   * the split-K scratch stays a small fraction of the weight. Each additional
//     split writes and reads RWG*n*4 bytes per row block, so a grid chased to
//     208 workgroups on a 2.2 MB weight publishes 29 % of that weight in
//     partials — measured: hc.inject went from 13.8 us to 32.3 us at nks = 64
//     with nothing else changed. A sixth of the weight is the ceiling.
constexpr int kLTargetGrid = 208;
constexpr int kLScratchInv = 8;              // scratch <= weight / 8
constexpr int kLSlotsBytes = RWG * 8 * 4;    // one workgroup's partials, n = 8
template <int S>
inline int l_split(int M, int K) {
  const int gm = (M + RWG - 1) / RWG;
  const int max_grid = (int)(((long long)M * K) / (kLScratchInv * kLSlotsBytes));
  int nks = 1;
  while (nks < 64 && gm * nks < kLTargetGrid && gm * nks <= max_grid &&
         (K / nks) >= 32 * S)
    nks <<= 1;
  return nks;
}

template <int S>
inline int l_kc(int K, int nks) {
  return l_ceil16((K + nks - 1) / nks);
}

struct LNeed {
  size_t bytes;
  size_t slots;
};

template <int S>
inline LNeed l_need(int M, int K, int n) {
  const int nks = l_split<S>(M, K);
  const int gm = (M + RWG - 1) / RWG;
  if (nks <= 1) return LNeed{0, 0};
  return LNeed{(size_t)gm * nks * (size_t)n * RWG * sizeof(float) + 4096,
               (size_t)gm + 1};
}

// S k-steps staged per buffer. LSP is the LDS row stride in bf16: 16*S elements
// plus an 8-element pad, which is 4 mod 32 banks for S = 4 and S = 8 — the pad
// that makes both the 16-byte store and the 8-byte MFMA read conflict-free at
// the wavefront floor.
template <int NT, int S>
__global__ void __launch_bounds__(256) dense_gemm_l_kernel(
    const bfu16* __restrict__ X, const bfu16* __restrict__ W,
    bfu16* __restrict__ Y, float* __restrict__ scratch,
    unsigned* __restrict__ cnt, int M, int K, int NTOK, int KC) {
  constexpr int LS = 16 * S;      // k-elements staged per row
  constexpr int LSP = LS + 8;     // padded row stride, in bf16
  __shared__ __align__(16) bfu16 sx[2][RWG][LSP];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;   // A: row (m);  D: token (n)
  const int kq = lane >> 4;     // 4 consecutive k elements per lane
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;
  const int nks = gridDim.y;
  const int m0 = rb * RWG;

  int klo = ks * KC;
  int khi = klo + KC;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  const int nst = (khi > klo) ? ((khi - klo + LS - 1) / LS) : 0;

  f4e d[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
  }

  // Clamped activation pointers: tokens past NTOK read the last real one, so the
  // k-loop carries no bounds check and the garbage never reaches the store.
  const bfu16* __restrict__ xrow[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = X + (size_t)t * K + 4 * kq;
  }

  // One stage: 256 lanes x 32 bytes = 64 rows x 4 k-steps. Lane tid covers row
  // tid>>2 and k-step tid&3, so four consecutive lanes are one 128-byte line.
  // Stages are always S = 4 k-steps wide here; a template S > 4 issues more
  // than one pass over the row.
  const int lrow = tid >> 2;
  const int lsub = tid & 3;
  int lrw = m0 + lrow;
  if (lrw > M - 1) lrw = M - 1;
  const bfu16* __restrict__ lsrc = W + (size_t)lrw * K;

  auto stage_load = [&](int buf, int k0, int nsteps) {
    for (int pas = 0; pas < S / 4; ++pas) {
      const int sub = lsub + 4 * pas;
      if (sub >= nsteps) continue;
      const uint4* src = (const uint4*)(lsrc + (k0 + 16 * sub));
      uint4* dst = (uint4*)(&sx[buf][lrow][16 * sub]);
      dst[0] = src[0];
      dst[1] = src[1];
    }
  };

  // The activation operand is 8 bytes per lane per k-step and is not staged: it
  // is 8 tokens against 64 rows of weight, so it is an L1 hit at worst. It is
  // NOT double-buffered: the weight is where the bytes are, and its stage is the
  // one that has to be in flight while the other is consumed. The compiler issues
  // these loads ahead of the first MFMA that needs them because they depend on
  // nothing but k0.
  s4e b[NT][S];
  auto b_load = [&](int k0, int nsteps) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (s >= nsteps) break;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        b[nt][s] = *(const s4e*)(xrow[nt] + (k0 + s * 16));
    }
  };

  if (nst > 0) stage_load(0, klo, (nst == 1) ? ((khi - klo) >> 4) : S);
  __syncthreads();

  for (int st = 0; st < nst; ++st) {
    const int buf = st & 1;
    const int k0 = klo + st * LS;
    int ns = (khi - k0) >> 4;
    if (ns > S) ns = S;
    if (st + 1 < nst) {
      const int k1 = klo + (st + 1) * LS;
      int ns1 = (khi - k1) >> 4;
      if (ns1 > S) ns1 = S;
      stage_load(buf ^ 1, k1, ns1);
    }
    b_load(k0, ns);
    const bfu16* __restrict__ arow = &sx[buf][wave * RW + mrow][4 * kq];
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (s >= ns) break;
      const s4e a = *(const s4e*)(arow + 16 * s);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            a, b[nt][s], d[nt], 0, 0, 0);
    }
    if (st + 1 < nst) __syncthreads();
  }

  // D: lane holds four consecutive rows of one token (path N's mapping). A wave
  // owns its 16 rows, so there is no cross-wave sum — only the split-K one.
  const int rbase = m0 + wave * RW + 4 * kq;
  for (int nt = 0; nt < NT; ++nt) {
    const int t = 16 * nt + mrow;
    if (t >= NTOK) continue;
    for (int i = 0; i < 4; ++i) {
      const int r = rbase + i;
      if (r >= M) continue;
      if (nks == 1) Y[(size_t)t * M + r] = f2bf(d[nt][i]);
      else
        scratch[((size_t)(rb * nks + ks) * NTOK + t) * RWG + (r - m0)] =
            d[nt][i];
    }
  }

  if (nks == 1) return;

  // Same protocol as path N, same invariant: one launch at a time on one
  // stream. The fence before the counter is load-bearing.
  __threadfence();
  __syncthreads();
  __shared__ unsigned s_last;
  if (tid == 0) {
    const unsigned old = atomicAdd(&cnt[rb], 1u);
    s_last = (old == (unsigned)(nks - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();

  for (int o = tid; o < NTOK * RWG; o += 256) {
    const int t = o / RWG;
    const int m_loc = o - t * RWG;
    const int r = m0 + m_loc;
    if (r >= M) continue;
    const float* src = scratch + ((size_t)(rb * nks) * NTOK + t) * RWG + m_loc;
    float sum = 0.f;
    for (int q = 0; q < nks; ++q) sum += src[(size_t)q * NTOK * RWG];
    Y[(size_t)t * M + r] = f2bf(sum);
  }
  if (tid == 0) cnt[rb] = 0;
}

static int g_last_l_s = 4, g_last_l_nks = 0, g_last_l_gm = 0, g_last_l_kc = 0;

// ===========================================================================
// PATH I — the same staged read, with the weight held in int8.
// ===========================================================================
//
// The dense linears are 34.6 % of a c=8 step and 2.728 GB of its bytes, all of
// them bf16. Halving that is worth ~3.3 ms; the campaign's price sheet assumed an
// int8 kernel that streams as well as path N, and on gfx90a none exists
// (triton_scaled_mm is 3.4x slower than hipBLASLt at these shapes, and aiter has
// no gfx90a int8 asm). This path is that kernel.
//
// It is NOT W8A8, and it does not use v_mfma_i32_16x16x16i8 — deliberately:
//
//   * the integer MFMA takes int8 on BOTH sides, so W8A8 needs the activations
//     quantised, i.e. one more kernel launch per Linear. At c=8 the step has 428
//     of them and a launch in this graph costs ~8 us (measured: removing six
//     from the MoE prep bought 2.0 ms over 40 layers), so 428 x 8 us = 3.4 ms
//     would exactly cancel the 3.3 ms the bytes are worth.
//   * quantising the activations inside this kernel cannot work either: split-K
//     gives each workgroup one quarter of K, so every workgroup would re-read
//     and re-quantise all of x (42 MB per Linear against 2.2 MB of weight).
//
// So the weights are int8 and the activations stay bf16. int8 -> bf16 is EXACT
// (every int8 is an integer of magnitude <= 127, and bf16 carries 8 mantissa
// bits, so 2^k * m with m < 256 is exact), the MFMA is the bf16 one path L
// already runs, and the per-output-channel scale is applied to the ACCUMULATOR
// on the store rather than inside the k loop — four multiplies per lane per
// tile, and nothing in the inner loop but a load and a convert.
//
// The convert is the whole added cost and it is cheap: four bytes to four bf16
// is ~10 VALU ops per MFMA for 256 bytes of weight the wave consumes, i.e. 2.5
// lane-ops per byte. At the rate this path aims for (824 GB/s of int8 bytes) that
// is 11.7 lane-ops per cycle per CU against 256 available.

__device__ __forceinline__ s4e i8x4_to_bf16(uint32_t q) {
  const float f0 = (float)(int)(int8_t)(q & 0xFFu);
  const float f1 = (float)(int)(int8_t)((q >> 8) & 0xFFu);
  const float f2 = (float)(int)(int8_t)((q >> 16) & 0xFFu);
  const float f3 = (float)(int)(int8_t)((q >> 24) & 0xFFu);
  s4e a;
  a[0] = f2bf(f0);
  a[1] = f2bf(f1);
  a[2] = f2bf(f2);
  a[3] = f2bf(f3);
  return a;
}

template <int NT, int S>
__global__ void __launch_bounds__(256) dense_gemm_i_kernel(
    const bfu16* __restrict__ X, const int8_t* __restrict__ WQ,
    const float* __restrict__ WSC, bfu16* __restrict__ Y,
    float* __restrict__ scratch, unsigned* __restrict__ cnt, int M, int K,
    int NTOK, int KC) {
  constexpr int LS = 16 * S;    // k-elements staged per row
  constexpr int ISP = LS + 8;   // padded row stride, in BYTES (int8)
  __shared__ __align__(16) int8_t sq[2][RWG][ISP];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;
  const int kq = lane >> 4;
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;
  const int nks = gridDim.y;
  const int m0 = rb * RWG;

  int klo = ks * KC;
  int khi = klo + KC;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  const int nst = (khi > klo) ? ((khi - klo + LS - 1) / LS) : 0;

  f4e d[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
  }

  const bfu16* __restrict__ xrow[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = X + (size_t)t * K + 4 * kq;
  }

  // Half of path L's: the same 64 rows x S k-steps in one byte per element.
  const int lrow = tid >> 2;
  const int lsub = tid & 3;
  int lrw = m0 + lrow;
  if (lrw > M - 1) lrw = M - 1;
  const int8_t* __restrict__ lsrc = WQ + (size_t)lrw * K;

  auto stage_load = [&](int buf, int k0, int nsteps) {
    for (int pas = 0; pas < S / 4; ++pas) {
      const int sub = lsub + 4 * pas;
      if (sub >= nsteps) continue;
      const uint4 src = *(const uint4*)(lsrc + (k0 + 16 * sub));
      // The row pad is 8 bytes and not 16, so the store is two 8-byte halves.
      uint2* dst = (uint2*)(&sq[buf][lrow][16 * sub]);
      dst[0] = make_uint2(src.x, src.y);
      dst[1] = make_uint2(src.z, src.w);
    }
  };

  s4e b[NT][S];
  auto b_load = [&](int k0, int nsteps) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (s >= nsteps) break;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        b[nt][s] = *(const s4e*)(xrow[nt] + (k0 + s * 16));
    }
  };

  if (nst > 0) stage_load(0, klo, (nst == 1) ? ((khi - klo) >> 4) : S);
  __syncthreads();

  for (int st = 0; st < nst; ++st) {
    const int buf = st & 1;
    const int k0 = klo + st * LS;
    int ns = (khi - k0) >> 4;
    if (ns > S) ns = S;
    if (st + 1 < nst) {
      const int k1 = klo + (st + 1) * LS;
      int ns1 = (khi - k1) >> 4;
      if (ns1 > S) ns1 = S;
      stage_load(buf ^ 1, k1, ns1);
    }
    b_load(k0, ns);
    const int8_t* __restrict__ arow = &sq[buf][wave * RW + mrow][4 * kq];
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (s >= ns) break;
      const s4e a = i8x4_to_bf16(*(const uint32_t*)(arow + 16 * s));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            a, b[nt][s], d[nt], 0, 0, 0);
    }
    if (st + 1 < nst) __syncthreads();
  }

  // The per-output-channel scale, on the accumulator: a lane's four values are
  // four consecutive rows of one token, so this is four multiplies and four
  // scalar loads whatever the k depth was.
  const int rbase = m0 + wave * RW + 4 * kq;
  float sc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = rbase + i;
    sc[i] = (r < M) ? WSC[r] : 0.f;
  }
  for (int nt = 0; nt < NT; ++nt) {
    const int t = 16 * nt + mrow;
    if (t >= NTOK) continue;
    for (int i = 0; i < 4; ++i) {
      const int r = rbase + i;
      if (r >= M) continue;
      const float v = d[nt][i] * sc[i];
      if (nks == 1) Y[(size_t)t * M + r] = f2bf(v);
      else scratch[((size_t)(rb * nks + ks) * NTOK + t) * RWG + (r - m0)] = v;
    }
  }

  if (nks == 1) return;

  __threadfence();
  __syncthreads();
  __shared__ unsigned s_last;
  if (tid == 0) {
    const unsigned old = atomicAdd(&cnt[rb], 1u);
    s_last = (old == (unsigned)(nks - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();

  for (int o = tid; o < NTOK * RWG; o += 256) {
    const int t = o / RWG;
    const int m_loc = o - t * RWG;
    const int r = m0 + m_loc;
    if (r >= M) continue;
    const float* src = scratch + ((size_t)(rb * nks) * NTOK + t) * RWG + m_loc;
    float sum = 0.f;
    for (int q = 0; q < nks; ++q) sum += src[(size_t)q * NTOK * RWG];
    Y[(size_t)t * M + r] = f2bf(sum);
  }
  if (tid == 0) cnt[rb] = 0;
}

static int g_last_i_s = 4, g_last_i_nks = 0, g_last_i_gm = 0;

template <int NT, int S>
static bool launch_i_t(const bfu16* X, const int8_t* WQ, const float* WSC,
                       bfu16* Y, int n, int M, int K, hipStream_t s) {
  int nks = l_split<S>(M, K);
  const int gm = (M + RWG - 1) / RWG;
  int kc = l_kc<S>(K, nks);
  if (nks > 1) {
    const size_t bytes =
        (size_t)gm * nks * (size_t)n * RWG * sizeof(float) + 4096;
    if (!ensure_scratch(bytes, (size_t)gm + 1)) {
      nks = 1;
      kc = l_ceil16(K);
    }
  }
  g_last_i_s = S;
  g_last_i_nks = nks;
  g_last_i_gm = gm;
  dense_gemm_i_kernel<NT, S><<<dim3(gm, nks), 256, 0, s>>>(
      X, WQ, WSC, Y, (nks > 1) ? g_scratch : nullptr,
      (nks > 1) ? g_cnt : nullptr, M, K, n, kc);
  return true;
}

static bool launch_i(const bfu16* X, const int8_t* WQ, const float* WSC,
                     bfu16* Y, int n, int M, int K, int s_override,
                     hipStream_t s) {
  if ((K & 15) != 0 || n < 1 || n > 32) return false;
  const int nt = (n <= 16) ? 1 : 2;
  const int S = (s_override == 8) ? 8 : 4;
  if (nt == 1 && S == 4) return launch_i_t<1, 4>(X, WQ, WSC, Y, n, M, K, s);
  if (nt == 1) return launch_i_t<1, 8>(X, WQ, WSC, Y, n, M, K, s);
  if (S == 4) return launch_i_t<2, 4>(X, WQ, WSC, Y, n, M, K, s);
  return launch_i_t<2, 8>(X, WQ, WSC, Y, n, M, K, s);
}

template <int NT, int S>
static bool launch_l_t(const bfu16* X, const bfu16* W, bfu16* Y, int n, int M,
                       int K, hipStream_t s) {
  int nks = l_split<S>(M, K);
  const int gm = (M + RWG - 1) / RWG;
  int kc = l_kc<S>(K, nks);
  if (nks > 1) {
    const size_t bytes =
        (size_t)gm * nks * (size_t)n * RWG * sizeof(float) + 4096;
    if (!ensure_scratch(bytes, (size_t)gm + 1)) {
      nks = 1;
      kc = l_ceil16(K);
    }
  }
  g_last_l_s = S;
  g_last_l_nks = nks;
  g_last_l_gm = gm;
  g_last_l_kc = kc;
  dense_gemm_l_kernel<NT, S><<<dim3(gm, nks), 256, 0, s>>>(
      X, W, Y, (nks > 1) ? g_scratch : nullptr, (nks > 1) ? g_cnt : nullptr, M,
      K, n, kc);
  return true;
}

static bool launch_l(const bfu16* X, const bfu16* W, bfu16* Y, int n, int M,
                     int K, int s_override, hipStream_t s) {
  if ((K & 15) != 0 || n < 1 || n > 32) return false;
  const int nt = (n <= 16) ? 1 : 2;
  const int S = (s_override == 8) ? 8 : 4;
  if (nt == 1 && S == 4) return launch_l_t<1, 4>(X, W, Y, n, M, K, s);
  if (nt == 1) return launch_l_t<1, 8>(X, W, Y, n, M, K, s);
  if (S == 4) return launch_l_t<2, 4>(X, W, Y, n, M, K, s);
  return launch_l_t<2, 8>(X, W, Y, n, M, K, s);
}

} // namespace gfx90a_dense_l
} // namespace vllm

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

// -----------------------------------------------------------------------------
// Path L (LDS-staged weight read). Same contract as the path-N entry point, same
// `stage` = 4 or 8 k-steps per LDS buffer; exposed as its own op so an A/B is
// one env var in the dispatcher and one argument in a bench, never a rebuild.
// -----------------------------------------------------------------------------
std::vector<int64_t> dense_gemm_bf16_gfx90a_l_prewarm(const at::Tensor& w,
                                                      int64_t n) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense_l;
  const at::cuda::OptionalCUDAGuard guard(w.device());
  if (w.dim() != 2) return {0, 0};
  const int64_t m = w.size(0);
  const int64_t k = w.size(1);
  if (k % 16 != 0 || m <= 0 || n < 1 || n > 32) return {0, 0};
  // Sized for the deepest stage the kernel is instantiated with, so one sizing
  // serves either arm of the sweep.
  const LNeed need = l_need<4>((int)m, (int)k, (int)n);
  const size_t bytes =
      need.bytes > vllm::gfx90a_dense::kPrewarmScratchBytes
          ? need.bytes
          : vllm::gfx90a_dense::kPrewarmScratchBytes;
  const size_t slots = need.slots > 4096 ? need.slots : 4096;
  TORCH_CHECK(ensure_scratch(bytes, slots),
              "dense_gemm_bf16_gfx90a_l_prewarm: the split-K workspace (",
              bytes, " B, ", slots, " counters) could not be allocated");
  return {(int64_t)need.bytes, (int64_t)need.slots};
#else
  (void)w;
  (void)n;
  return {0, 0};
#endif
}

void dense_gemm_bf16_gfx90a_l(at::Tensor& out, const at::Tensor& x,
                              const at::Tensor& w, int64_t stage) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense_l;
  const at::cuda::OptionalCUDAGuard guard(x.device());

  TORCH_CHECK(x.is_cuda() && w.is_cuda(),
              "dense_gemm_bf16_gfx90a_l: operands must be on the GPU");
  TORCH_CHECK(
      x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
      "dense_gemm_bf16_gfx90a_l: bf16 operands only");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "dense_gemm_bf16_gfx90a_l: contiguous operands only");
  TORCH_CHECK(w.dim() == 2 && x.dim() == 2,
              "dense_gemm_bf16_gfx90a_l: 2-D only");

  const int64_t M = w.size(0);
  const int64_t K = w.size(1);
  const int64_t n = x.size(0);
  TORCH_CHECK(x.size(1) == K, "dense_gemm_bf16_gfx90a_l: x is [", n, ", ",
              x.size(1), "] against a weight of K=", K);
  TORCH_CHECK(K % 16 == 0, "dense_gemm_bf16_gfx90a_l: K % 16 != 0 (K=", K, ")");
  TORCH_CHECK(n >= 1 && n <= 32, "dense_gemm_bf16_gfx90a_l: n=", n,
              " outside 1..32");
  TORCH_CHECK(out.numel() == n * M, "dense_gemm_bf16_gfx90a_l: out has ",
              out.numel(), " elements, expected ", n * M);

  const auto* xp = reinterpret_cast<const bfu16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const bfu16*>(w.data_ptr());
  auto* yp = reinterpret_cast<bfu16*>(out.data_ptr());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(wp) |
               reinterpret_cast<uintptr_t>(yp)) % 16 == 0,
              "dense_gemm_bf16_gfx90a_l: a 16-byte-aligned operand is required");

  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool ok = launch_l(xp, wp, yp, (int)n, (int)M, (int)K, (int)stage,
                           stream);
  TORCH_CHECK(ok, "dense_gemm_bf16_gfx90a_l: the kernel refused (n=", n,
              ", M=", M, ", K=", K, ")");
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "dense_gemm_bf16_gfx90a_l: device error: ",
              hipGetErrorString(err));
#else
  (void)out;
  (void)x;
  (void)w;
  (void)stage;
  TORCH_CHECK(false, "dense_gemm_bf16_gfx90a_l: not built for this target");
#endif
}

std::vector<int64_t> dense_gemm_bf16_gfx90a_l_stats() {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  return {vllm::gfx90a_dense_l::g_last_l_s,
          vllm::gfx90a_dense_l::g_last_l_nks,
          vllm::gfx90a_dense_l::g_last_l_gm,
          vllm::gfx90a_dense_l::g_last_l_kc};
#else
  return {0, 0, 0, 0};
#endif
}

// -----------------------------------------------------------------------------
// Path I (int8 weights, bf16 activations). Same plan and same workspace as path
// L, so one sizing serves both; exposed as its own op for the same reason.
// -----------------------------------------------------------------------------
std::vector<int64_t> dense_gemm_bf16_gfx90a_i8_prewarm(const at::Tensor& w,
                                                       int64_t n) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense_l;
  const at::cuda::OptionalCUDAGuard guard(w.device());
  if (w.dim() != 2) return {0, 0};
  const int64_t m = w.size(0);
  const int64_t k = w.size(1);
  if (k % 16 != 0 || m <= 0 || n < 1 || n > 32) return {0, 0};
  const LNeed need = l_need<4>((int)m, (int)k, (int)n);
  const size_t bytes =
      need.bytes > vllm::gfx90a_dense::kPrewarmScratchBytes
          ? need.bytes
          : vllm::gfx90a_dense::kPrewarmScratchBytes;
  const size_t slots = need.slots > 4096 ? need.slots : 4096;
  TORCH_CHECK(ensure_scratch(bytes, slots),
              "dense_gemm_bf16_gfx90a_i8_prewarm: the split-K workspace (",
              bytes, " B, ", slots, " counters) could not be allocated");
  return {(int64_t)need.bytes, (int64_t)need.slots};
#else
  (void)w;
  (void)n;
  return {0, 0};
#endif
}

void dense_gemm_bf16_gfx90a_i8(at::Tensor& out, const at::Tensor& x,
                               const at::Tensor& wq, const at::Tensor& wsc,
                               int64_t stage) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense_l;
  const at::cuda::OptionalCUDAGuard guard(x.device());

  TORCH_CHECK(x.is_cuda() && wq.is_cuda() && wsc.is_cuda(),
              "dense_gemm_bf16_gfx90a_i8: operands must be on the GPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16,
              "dense_gemm_bf16_gfx90a_i8: bf16 activations only");
  TORCH_CHECK(wq.scalar_type() == at::kChar,
              "dense_gemm_bf16_gfx90a_i8: an int8 weight is required");
  TORCH_CHECK(wsc.scalar_type() == at::kFloat,
              "dense_gemm_bf16_gfx90a_i8: an fp32 weight scale is required");
  TORCH_CHECK(x.is_contiguous() && wq.is_contiguous() && wsc.is_contiguous(),
              "dense_gemm_bf16_gfx90a_i8: contiguous operands only");
  TORCH_CHECK(wq.dim() == 2 && x.dim() == 2,
              "dense_gemm_bf16_gfx90a_i8: 2-D only");

  const int64_t M = wq.size(0);
  const int64_t K = wq.size(1);
  const int64_t n = x.size(0);
  TORCH_CHECK(x.size(1) == K, "dense_gemm_bf16_gfx90a_i8: x is [", n, ", ",
              x.size(1), "] against a weight of K=", K);
  TORCH_CHECK(wsc.numel() == M, "dense_gemm_bf16_gfx90a_i8: the weight scale "
                                "must hold one value per output row");
  TORCH_CHECK(K % 16 == 0,
              "dense_gemm_bf16_gfx90a_i8: K % 16 != 0 (K=", K, ")");
  TORCH_CHECK(n >= 1 && n <= 32, "dense_gemm_bf16_gfx90a_i8: n=", n,
              " outside 1..32");
  TORCH_CHECK(out.numel() == n * M, "dense_gemm_bf16_gfx90a_i8: out has ",
              out.numel(), " elements, expected ", n * M);

  const auto* xp = reinterpret_cast<const bfu16*>(x.data_ptr());
  const auto* qp = reinterpret_cast<const int8_t*>(wq.data_ptr());
  const auto* sp = reinterpret_cast<const float*>(wsc.data_ptr());
  auto* yp = reinterpret_cast<bfu16*>(out.data_ptr());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(qp) |
               reinterpret_cast<uintptr_t>(yp)) % 16 == 0,
              "dense_gemm_bf16_gfx90a_i8: a 16-byte-aligned operand is required");

  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool ok =
      launch_i(xp, qp, sp, yp, (int)n, (int)M, (int)K, (int)stage, stream);
  TORCH_CHECK(ok, "dense_gemm_bf16_gfx90a_i8: the kernel refused (n=", n,
              ", M=", M, ", K=", K, ")");
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "dense_gemm_bf16_gfx90a_i8: device error: ",
              hipGetErrorString(err));
#else
  (void)out;
  (void)x;
  (void)wq;
  (void)wsc;
  (void)stage;
  TORCH_CHECK(false, "dense_gemm_bf16_gfx90a_i8: not built for this target");
#endif
}

std::vector<int64_t> dense_gemm_bf16_gfx90a_i8_stats() {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  return {vllm::gfx90a_dense_l::g_last_i_s,
          vllm::gfx90a_dense_l::g_last_i_nks,
          vllm::gfx90a_dense_l::g_last_i_gm, 0};
#else
  return {0, 0, 0, 0};
#endif
}
