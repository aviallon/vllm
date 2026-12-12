// =============================================================================
// dense_gemm_bf16.hip — standalone weight-streamed dense bf16 GEMM for AMD
// CDNA2 (gfx90a / MI210). Single file: device kernels + host dispatcher +
// CPU/FP64 reference + GPU self-test + protocol-B microbenchmark.
//
// WHY THIS KERNEL EXISTS (DENSE-LINEAR-PROPOSAL.md §1/§5.1, DENSE-LINEAR-GATE-
// REPORT.md §3/§6): the Qwen4-35B-A3B step issues 444 *dense* (non-MoE) linears
// per step per rank, 2.728 GB of bf16 weight per step. They are not compute
// bound and not dispatch bound — they are *weight streamed*: 1 FLOP/byte at
// c=1, 8 at c=8. At n = 1 vLLM's in-tree wvSplitK streams them at 33-1403 GB/s
// (per-family, measured), but wvSplitK stops at n = 5 and from n = 6 the
// dispatcher falls through to hipBLASLt/Tensile, which streams the SAME bytes at
// 67-918 GB/s — 190 GB/s over 443 of the 444 dispatches. That is the cliff this
// file attacks: n = 6…64, where no skinny path exists at all.
//
// The target set for the kernel is not the 1.6 TB/s roofline: it is each
// family's own n = 1 rate, which a weight-streamed kernel demonstrably reaches
// (gate report §6), plus a per-dispatch fixed cost below ~2 µs (the current
// floor is 3.75 µs GPU-side on a 4 kB weight — measured, not a launch artifact).
//
// TWO PATHS, chosen by (M, K, n):
//
//  Path V — VALU, n = 1…8. The money path: c=6,7,8 is where the cliff is.
//    A workgroup is 4 waves (256 threads). The M axis is split so that one wave
//    owns 64/LPR output rows (LPR lanes per row), and each row's K is split
//    across those LPR lanes AND across the 4 LPR-groups of the wave. Every lane
//    keeps N (= n) fp32 accumulators, reads the weight as 16-byte vectors
//    (8 bf16) and does N FMAs per element — so the weight is read exactly ONCE
//    per call no matter what n is. The x operand is staged in LDS as bf16 and
//    read by broadcast, so it is read once per workgroup and not once per row.
//    Reduction: log2(LPR) shuffles inside the wave (no LDS round trip, no
//    cross-wave reduction, no second kernel).
//    Why not v_dot2_f32_bf16: it does NOT exist on gfx90a (probed, compile
//    error "instruction not supported on this GPU (gfx90a)"), so the inner loop
//    is unpack + V_FMA.
//
//  Path M — MFMA, n = 9…64. A wave owns a 16·MT -row block and a quarter of K
//    (the workgroup's 4 waves are the K split, reduced through LDS once at the
//    end), and computes NT 16-wide token tiles with
//    v_mfma_f32_16x16x16bf16_1k. Operand layouts are the AMD Matrix
//    Instruction Calculator's gfx90a tables, not folklore: A[m][k] at lane
//    l,e = A[l%16][4*(l/16)+e]; B[k][n] at lane l,e = B[4*(l/16)+e][l%16];
//    D[m][n] at lane l,i = D[4*(l/16)+i][l%16]. A and B are loaded straight
//    from global in that layout (8 B per lane per k-step) — no LDS staging, no
//    swizzle, no double buffering: at these shapes the L1 holds the 2 kB of
//    lines a wave cycles through, and one fewer synchronisation is worth more
//    than a textbook pipeline here.
//
// Correctness contract: K % 8 == 0, x/w/y 16-byte aligned, y is [n][M] bf16,
// bias is absent (the 444 dense linears of §1 are bias-free). Rounding on the
// store is RNE, the same as __float2bfloat16_rn.
//
// Build (gfx90a only, in the ROCm dev container):
//   scripts/build.sh
// Run:
//   ./dense_gemm_bf16 --selftest            numeric check vs the fp64 reference
//   ./dense_gemm_bf16 --bench               protocol-B sweep, CSV on stdout
//   ./dense_gemm_bf16 --bench-bl            same protocol for hipBLASLt
//   ./dense_gemm_bf16 --grid               GB/s vs workgroup count (MLP probe)
//   ./dense_gemm_bf16 --dump PREFIX        dump x/w/y of a cell for fp64 verify
// =============================================================================

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx90a__)
#error "dense_gemm_bf16: gfx90a (CDNA2 / MI210) only — LDS budget, wave64 \
shuffles and v_mfma_f32_16x16x16bf16_1k are all arch-specific here."
#endif

// -----------------------------------------------------------------------------
// bf16 as raw bits. x/W/y are bf16; the kernels never need the type system,
// only the bit pattern, and the bit pattern is what makes the store rounding
// explicit (RNE) instead of "whatever the header does today".
// -----------------------------------------------------------------------------
typedef unsigned short bfu16;

__device__ __forceinline__ float bf2f(bfu16 v) {
  return __uint_as_float((uint32_t)v << 16);
}
static inline float bf2f_host(bfu16 v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
// round-to-nearest-even, matching __float2bfloat16_rn
__device__ __forceinline__ bfu16 f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  return (bfu16)r;
}

// Path N's store, extended with the HyperConnection seam's fused activation.
//
// `lo` is the fork's own epilogue: when it is non-null, an output row r below
// `silu_cols` is written as silu(v / silu_inv) into `lo` ([n, silu_cols] bf16,
// contiguous) instead of into Y, which is what the Qwen4 decoder's
// `input_mix_weight_down_block_inject` projection feeds to `hc_silu` today.
// The projection output is rounded to bf16 BEFORE the activation, exactly as
// the two-step chain rounds it, so the fused value is the same arithmetic.
// A null `lo` reproduces the pre-existing store byte for byte.
struct DgEpi {
  bfu16* lo;
  int silu_cols;
  float silu_inv;
};

// `DgEpi` travels BY VALUE: a kernel argument is copied into the kernarg segment,
// while the address of a host local would be a host pointer the device cannot
// dereference (the op gate's first run took exactly that memory fault).
__device__ __forceinline__ void dg_store(const DgEpi& e, bfu16* Y, int M, int tok,
                                         int r, float v) {
  if (e.lo != nullptr && r < e.silu_cols) {
    const float x = bf2f(f2bf(v)) * e.silu_inv;
    e.lo[(size_t)tok * e.silu_cols + r] =
        f2bf(x * (1.f / (1.f + expf(-x))));
    return;
  }
  Y[(size_t)tok * M + r] = f2bf(v);
}

// unpack the two bf16 of a dword into two fp32 (low half = element 0)
__device__ __forceinline__ void unpack2(uint32_t d, float& lo, float& hi) {
  lo = __uint_as_float(d << 16);
  hi = __uint_as_float(d & 0xFFFF0000u);
}

// clang ext_vector_type — the MFMA builtin takes _ExtVector, not HIP_vector_type
typedef short s4e __attribute__((ext_vector_type(4)));
typedef float f4e __attribute__((ext_vector_type(4)));

#define DG_MAXK_STAGE 512  // LDS x-block ceiling, k-elements per stage

// =============================================================================
// PATH V — VALU, n <= 8.  The weight is read once per call, whatever n is.
//
//   LPR  : lanes per output row inside a wave (K split within the wave)
//   N    : token count (compile-time, so all N accumulators live in registers)
//   KMAX : LDS x-block size in elements
//
// Wave layout: lane = row_group * LPR + j, row_group = 0..64/LPR-1, j = 0..LPR-1.
// Consecutive lanes are consecutive 16-byte chunks of the same row -> coalesced.
// K is split 4 more ways across the workgroup's four waves' independent row
// blocks; each wave's rows are complete at the end of the loop (no cross-wave
// reduction, no __syncthreads after the loop).
// =============================================================================
// The weight is consumed 128 bytes at a time per lane (8 x uint4). That number
// is measured, not aesthetic: the session-3 bandwidth probe shows a workgroup
// with one 16-byte load in flight per lane sustains 10.5 GB/s, and 1.6 TB/s
// needs ~208 of them. Eight loads in flight per lane is what turns "one burst
// then compute" into a stream. It also makes every 128-byte weight line be
// consumed in a single visit, so nothing depends on the L1 holding it.
constexpr int DG_WE = 64;          // elements per lane per iteration (= 128 B)
constexpr int DG_KMAX = 256;       // x-stage depth (one uint4 per thread per token)
// The LDS x tile is padded by 4 floats per token. Without the pad the token
// stride is 2048 bytes, i.e. bank 0 for every token, so the eight tokens of one
// k-position collide eight ways: n=8 measured 1657 us on lm_head against 567 us
// at n=1 for the same bytes (session dense-6). 4 floats = 16 bytes moves each
// token four banks along, so eight tokens cover all 32 banks exactly.
constexpr int DG_SXP = DG_KMAX + 4;

// Split-K: when the M axis alone cannot fill the machine (272 rows of hc.inject
// is 68 workgroups at four rows each, and 68 workgroups is 600 GB/s at best),
// the K axis is split across workgroups and the partials meet in a scratch
// buffer. The last workgroup of a row block sums them, writes bf16 and resets
// the counter, so the buffers are reusable without a per-call memset.
template <int LPR, int N>
__global__ void __launch_bounds__(256) dense_gemm_v_kernel(
    const bfu16* __restrict__ X, const bfu16* __restrict__ W,
    bfu16* __restrict__ Y, float* __restrict__ scratch,
    unsigned* __restrict__ cnt, int M, int K, int KC) {
  constexpr int RW = 64 / LPR;      // output rows per wave
  constexpr int RWG = 4 * RW;       // output rows per workgroup
  constexpr int STEP = 8 * LPR;     // elements per iteration for the tail loop
  constexpr int WSTEP = DG_WE * LPR;

  __shared__ float sx[2][N][DG_SXP];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int rg = lane / LPR;        // row slot inside the wave
  const int j = lane % LPR;         // K sub-lane
  const int rb = blockIdx.x;        // row block
  const int ks = blockIdx.y;        // K split
  const int nks = gridDim.y;
  const int m = rb * RWG + wave * RW + rg;
  const bool active = (m < M);

  const int k_lo = ks * KC;
  int k_hi = k_lo + KC;
  if (k_hi > K) k_hi = K;

  float acc[N];
#pragma unroll
  for (int t = 0; t < N; ++t) acc[t] = 0.f;

  const bfu16* __restrict__ wrow = W + (size_t)m * K;

  uint4 pre[N];
  int bi = 0;
  for (int k0 = k_lo; k0 < k_hi; k0 += DG_KMAX) {
    int kend = k_hi - k0;
    if (kend > DG_KMAX) kend = DG_KMAX;
    const int nvec = kend >> 3;
    const bool stage = (tid < nvec);

    // At n >= 5 the eight prefetched x vectors are 32 registers, and they are
    // what decides whether a second workgroup fits on the CU: 158 registers is
    // one workgroup, 126 is two, and two workgroups per CU is the difference
    // between one wave per SIMD (every latency exposed) and two.
    constexpr bool XPF = (N <= 4);
    if ((XPF && k0 == k_lo && stage) || (!XPF && stage)) {
#pragma unroll
      for (int t = 0; t < N; ++t)
        pre[t] = *(const uint4*)&X[(size_t)t * K + k0 + tid * 8];
    }
    if (stage) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        float lo[4], hi[4];
        unpack2(pre[t].x, lo[0], hi[0]);
        unpack2(pre[t].y, lo[1], hi[1]);
        unpack2(pre[t].z, lo[2], hi[2]);
        unpack2(pre[t].w, lo[3], hi[3]);
        // unpack2 gives (element 2i, element 2i+1) from dword i: the two float4s
        // must be interleaved back into k order (session dense-2 had them
        // even-then-odd and the self-test caught it).
        *(float4*)&sx[bi][t][tid * 8] = make_float4(lo[0], hi[0], lo[1], hi[1]);
        *(float4*)&sx[bi][t][tid * 8 + 4] = make_float4(lo[2], hi[2], lo[3], hi[3]);
      }
    }
    __syncthreads();

    if (XPF && k0 + DG_KMAX < k_hi) {
      const int k1 = k0 + DG_KMAX;
      int k1end = k_hi - k1;
      if (k1end > DG_KMAX) k1end = DG_KMAX;
      const int nv1 = k1end >> 3;
      if (tid < nv1) {
#pragma unroll
        for (int t = 0; t < N; ++t)
          pre[t] = *(const uint4*)&X[(size_t)t * K + k1 + tid * 8];
      }
    }

    if (active) {
      // One iteration = DG_NP pieces of 8 elements per lane, the pieces spaced
      // STEP = 8*LPR apart. Two constraints meet here and this is the only
      // arrangement that satisfies both:
      //   * the eight loads are issued as a burst, so eight are in flight (the
      //     streaming probe says one in flight is 10.5 GB/s);
      //   * inside one instruction a row group's eight lanes read eight
      //     consecutive 16-byte pieces, i.e. exactly one 128-byte line per row,
      //     so the weight's lines are read once and in full.
      // Reading the chunk as one contiguous 64-element block instead put the
      // eight lane addresses 256 bytes apart — the same LDS bank group, an
      // eight-way conflict, and lm_head at n=8 measured 3301 us (session
      // dense-5) against 567 us at n=1 on identical bytes.
      // Burst depth is a register/occupancy trade too: at n = 8 the eight
      // piece registers are what keeps a second workgroup off the CU, and two
      // workgroups per CU is what gives a SIMD a second wave to hide the LDS
      // and memory latency behind.
      constexpr int DG_NP = (N <= 4) ? 8 : 4;
      constexpr int BURST = DG_NP * STEP;
      int i = j * 8;
      for (; i + BURST <= kend; i += BURST) {
        uint4 wv[DG_NP];
#pragma unroll
        for (int q = 0; q < DG_NP; ++q)
          wv[q] = *(const uint4*)&wrow[k0 + i + q * STEP];
#pragma unroll
        for (int q = 0; q < DG_NP; ++q) {
          const int kk = i + q * STEP;
          float wf[8];
          unpack2(wv[q].x, wf[0], wf[1]);
          unpack2(wv[q].y, wf[2], wf[3]);
          unpack2(wv[q].z, wf[4], wf[5]);
          unpack2(wv[q].w, wf[6], wf[7]);
          // Gather the x values for TG tokens BEFORE any FMA. Written the other
          // way round (two LDS reads then eight dependent FMAs, per token) the
          // compiler emits s_waitcnt after every read pair — the ISA shows it —
          // and the LDS latency is paid 2N times per piece: that is the ~730
          // GB/s ceiling both paths sat at. TG is capped so the gather never
          // costs more than 32 registers.
          // TG must divide N: the unrolled body indexes acc[t0 + u] without a
          // bound check, so a partial group at n = 5, 6, 7 wrote past the
          // accumulator array (session dense-8: 42 FAILs, all at n = 5..7, and
          // timings that looked faster than the hardware).
          constexpr int TG = (N <= 4) ? N
                            : ((N % 4 == 0) ? 4 : ((N % 2 == 0) ? 2 : 1));
#pragma unroll
          for (int t0 = 0; t0 < N; t0 += TG) {
            float4 xa[TG], xc[TG];
#pragma unroll
            for (int u = 0; u < TG; ++u) {
              xa[u] = *(const float4*)&sx[bi][t0 + u][kk];
              xc[u] = *(const float4*)&sx[bi][t0 + u][kk + 4];
            }
#pragma unroll
            for (int u = 0; u < TG; ++u) {
              acc[t0 + u] = __builtin_fmaf(xa[u].x, wf[0], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xa[u].y, wf[1], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xa[u].z, wf[2], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xa[u].w, wf[3], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xc[u].x, wf[4], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xc[u].y, wf[5], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xc[u].z, wf[6], acc[t0 + u]);
              acc[t0 + u] = __builtin_fmaf(xc[u].w, wf[7], acc[t0 + u]);
            }
          }
        }
      }
      // tail: fewer than DG_NP pieces left
      for (; i + 8 <= kend; i += STEP) {
        const uint4 w1 = *(const uint4*)&wrow[k0 + i];
        float wf[8];
        unpack2(w1.x, wf[0], wf[1]);
        unpack2(w1.y, wf[2], wf[3]);
        unpack2(w1.z, wf[4], wf[5]);
        unpack2(w1.w, wf[6], wf[7]);
#pragma unroll
        for (int t = 0; t < N; ++t) {
          const float4 xa = *(const float4*)&sx[bi][t][i];
          const float4 xc = *(const float4*)&sx[bi][t][i + 4];
          acc[t] = __builtin_fmaf(xa.x, wf[0], acc[t]);
          acc[t] = __builtin_fmaf(xa.y, wf[1], acc[t]);
          acc[t] = __builtin_fmaf(xa.z, wf[2], acc[t]);
          acc[t] = __builtin_fmaf(xa.w, wf[3], acc[t]);
          acc[t] = __builtin_fmaf(xc.x, wf[4], acc[t]);
          acc[t] = __builtin_fmaf(xc.y, wf[5], acc[t]);
          acc[t] = __builtin_fmaf(xc.z, wf[6], acc[t]);
          acc[t] = __builtin_fmaf(xc.w, wf[7], acc[t]);
        }
      }
    }
    bi ^= 1;
  }

  // reduce over the LPR lanes of each row (lane ^ s keeps rg)
#pragma unroll
  for (int s = LPR >> 1; s > 0; s >>= 1) {
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] += __shfl_xor(acc[t], s);
  }

  const bool writer = (j == 0 && active);

  if (nks == 1) {
    if (writer) {
#pragma unroll
      for (int t = 0; t < N; ++t) Y[(size_t)t * M + m] = f2bf(acc[t]);
    }
    return;
  }

  // split-K: publish this workgroup's partial, then let the last one finish.
  // The barrier before the counter is load-bearing twice: every partial write
  // must be fenced before the increment (otherwise tid 0 can increment before
  // its peers have written), and __syncthreads() cannot be called by a subset
  // of the block — so nobody returns early here.
  const int rl = wave * RW + rg;
  if (writer) {
    float* dst = scratch + ((size_t)(rb * nks + ks) * N + 0) * RWG + rl;
#pragma unroll
    for (int t = 0; t < N; ++t) dst[(size_t)t * RWG] = acc[t];
  }
  __threadfence();
  __syncthreads();
  __shared__ unsigned s_last;
  if (tid == 0) {
    unsigned old = atomicAdd(&cnt[rb], 1u);
    s_last = (old == (unsigned)(nks - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();

#pragma unroll
  for (int t = 0; t < N; ++t) {
    for (int r2 = tid; r2 < RWG; r2 += 256) {
      const int mm = rb * RWG + r2;
      if (mm >= M) continue;
      const float* src = scratch + ((size_t)(rb * nks) * N + t) * RWG + r2;
      float sum = 0.f;
      for (int q = 0; q < nks; ++q) sum += src[(size_t)q * N * RWG];
      Y[(size_t)t * M + mm] = f2bf(sum);
    }
  }
  if (tid == 0) cnt[rb] = 0;
}

// =============================================================================
// PATH M — MFMA, 9 <= n <= 64.
//
//   NT : token tiles of 16 (n <= 16*NT)
//   MT : 16-row weight tiles per wave (16*MT output rows per wave)
//
// Workgroup = 4 waves = the K split (each wave a contiguous, 16-aligned quarter
// of K). Partial tiles are summed through LDS once at the end. Rows and tokens
// past M / n are CLAMPED (not skipped) so the load addresses stay in bounds and
// the garbage never reaches the store.
// =============================================================================
template <int NT, int MT>
__global__ void __launch_bounds__(256) dense_gemm_m_kernel(
    const bfu16* __restrict__ X, const bfu16* __restrict__ W,
    bfu16* __restrict__ Y, int M, int K, int NTOK) {
  __shared__ __align__(16) float red[4][16 * NT][16 * MT];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;        // A: row = l%16 ; D: token = l%16
  const int kq = lane >> 4;          // 4 consecutive k elements per lane
  const int m0 = blockIdx.x * 16 * MT;

  // K quarter for this wave, 16-aligned
  const int kc = ((K + 63) / 64) * 16;  // ceil(K/4) rounded up to 16
  int kbegin = wave * kc;
  int kend = kbegin + kc;
  if (kend > K) kend = K;
  if (kbegin > K) kbegin = K;

  f4e d[MT][NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      d[mt][nt][0] = 0.f; d[mt][nt][1] = 0.f;
      d[mt][nt][2] = 0.f; d[mt][nt][3] = 0.f;
    }

  // clamped base pointers, so the k-loop has no per-step bounds checks
  const bfu16* __restrict__ wrow[MT];
  const bfu16* __restrict__ xrow[NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = m0 + 16 * mt + mrow;
    if (r > M - 1) r = M - 1;
    wrow[mt] = W + (size_t)r * K + 4 * kq;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = X + (size_t)t * K + 4 * kq;
  }

  for (int k0 = kbegin; k0 + 16 <= kend; k0 += 16) {
    s4e b[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      b[nt] = *(const s4e*)(xrow[nt] + k0);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const s4e a = *(const s4e*)(wrow[mt] + k0);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            a, b[nt], d[mt][nt], 0, 0, 0);
    }
  }

  // partial tiles -> LDS (D row = 4*kq + i, column = mrow) : contiguous in m
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      *(float4*)&red[wave][16 * nt + mrow][16 * mt + 4 * kq] =
          make_float4(d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3]);

  __syncthreads();

  constexpr int NOUT = 16 * NT * 16 * MT;
  for (int o = tid; o < NOUT; o += 256) {
    const int t_loc = o / (16 * MT);
    const int m_loc = o - t_loc * (16 * MT);
    const int t = 16 * (t_loc >> 4) + (t_loc & 15);
    const int r = m0 + m_loc;
    if (r >= M || t >= NTOK) continue;
    float s = red[0][t_loc][m_loc] + red[1][t_loc][m_loc] +
              red[2][t_loc][m_loc] + red[3][t_loc][m_loc];
    Y[(size_t)t * M + r] = f2bf(s);
  }
}

// =============================================================================
// PATH N — MFMA with the machine filled: the n = 6…8 answer.
//
// Path M's two losses at n < 16 are NOT the token padding. One MFMA per 16
// k-elements per 16 rows is 32 cycles of matrix pipe; at the memory time of
// these shapes that is 13 % of the budget at n = 8 even with the tile padded
// to the full 16 tokens (measured, not argued: at n = 8 and n = 16 this kernel
// costs the same, §N.3 of DENSE-MFMA-NOPAD-REPORT.md). The losses are the two
// things path M never fixed:
//
//   * the grid. A wave owns 16·MT rows and the workgroup's four waves split K,
//     so the grid is M/(16·MT) workgroups — 17 for hc.inject (272 rows) — and
//     the streaming probe (§3.2) says 17 workgroups reach 150 GB/s of 1478.
//   * the loads. Path M's k-loop is not unrolled, so every iteration waits for
//     its own A and B loads: one 8-byte load in flight per lane sustains
//     10.5 GB/s per workgroup.
//
// So this path keeps path M's operand mapping and its MFMA (both proven by the
// self-test on every cell) and changes the two things that cost:
//
//   1. U k-steps per burst: every load of the U steps is issued before the
//      first MFMA, so U·(MT+NT) 8-byte loads are in flight per lane.
//   2. blockIdx.y splits K across workgroups when the M axis alone cannot fill
//      the machine, with path V's scratch + last-counter reduction. The four
//      waves of a workgroup still split K four ways, so the number of partials
//      to reduce is nks, not 4·nks.
//
// TOKENS ARE EXACT where it costs anything: the store is masked to t < n, and no
// token past n is read — the B rows are clamped to token n-1, so the padding
// re-reads the same 8 bytes out of L1 rather than from HBM. What is still
// padded is matrix-core arithmetic, 16/n, which the measurement says is free.
// It is also unavoidable: gfx90a's MFMA shapes are 4, 16 and 32 wide, the 4x4x4
// form computes 64 MACs per instruction against 4096 for the 16×16×16 one, and
// 4×4×4 does not use the whole wave — so an exact token tile would cost ~16×
// the matrix instructions for 1/16 the MACs each.
// =============================================================================
//
//   MT : 16-row weight tiles per wave (16·MT rows per wave)
//   NT : 16-wide token tiles (NT = 1 for n <= 16, 2 for n <= 32)
//   U  : k-steps per burst (loads in flight = U·(MT+NT))
//
// Requires K % 16 == 0 (every shape in the table is; the launcher refuses
// otherwise so a K the mapping cannot cover is never silently truncated).
template <int MT, int NT, int U>
__global__ void __launch_bounds__(256) dense_gemm_n_kernel(
    const bfu16* __restrict__ X, const bfu16* __restrict__ W,
    bfu16* __restrict__ Y, float* __restrict__ scratch,
    unsigned* __restrict__ cnt, int M, int K, int NTOK, int KCW,
    DgEpi epi = DgEpi{nullptr, 0, 0.f}) {
  // The reduce buffer is ONE 16-row tile, reused for each of the MT tiles. That
  // is a static-budget decision, not tidiness: a full [4][16·NT][16·MT] block
  // is 5.1 kB at MT = 1 but 17.4 kB at MT = 4, and 17.4 kB is 3 workgroups per
  // CU against 8 (measured by hipcc's kernel-resource-usage pass, --kernels).
  __shared__ __align__(16) float red[4][16 * NT][16 + 4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;   // A: row (m);  D: token (n)
  const int kq = lane >> 4;     // 4 consecutive k elements per lane
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;
  const int nks = gridDim.y;
  const int m0 = rb * 16 * MT;

  // This wave's k-range. The workgroup covers 4·KCW elements at ks·4·KCW and
  // the four waves take one KCW each, so the coverage has no gap and no
  // overlap whatever KCW the planner rounded to.
  int klo = (ks * 4 + wave) * KCW;
  int khi = klo + KCW;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  const int nsteps = (khi > klo) ? ((khi - klo) >> 4) : 0;

  f4e d[MT][NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      d[mt][nt][0] = 0.f; d[mt][nt][1] = 0.f;
      d[mt][nt][2] = 0.f; d[mt][nt][3] = 0.f;
    }

  // Clamped base pointers: rows/tokens past the end read the last real one, so
  // the k-loop carries no bounds check and the garbage never reaches the store.
  const bfu16* __restrict__ wrow[MT];
  const bfu16* __restrict__ xrow[NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = m0 + 16 * mt + mrow;
    if (r > M - 1) r = M - 1;
    wrow[mt] = W + (size_t)r * K + 4 * kq;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = X + (size_t)t * K + 4 * kq;
  }

  int s = 0;
  //
  // Two bursts in flight. One burst is not a pipeline: measured at n = 1 this
  // path reached 660 GB/s (lm_head 683, in_proj_qkvz 660) whatever the grid,
  // i.e. exactly the rate of "wait for burst i, then compute it" — the loads of
  // the run under way were the only ones outstanding. Issuing burst i+1 before
  // consuming burst i is what keeps U·(MT+NT) loads in flight *while* the MFMAs
  // run. The swap is done by unrolling the loop in pairs because a register
  // array indexed by a rotating counter would not stay in registers.
  auto load_burst = [&](s4e (&A)[U][MT], s4e (&B)[U][NT], int s0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        A[u][mt] = *(const s4e*)(wrow[mt] + (klo + (s0 + u) * 16));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        B[u][nt] = *(const s4e*)(xrow[nt] + (klo + (s0 + u) * 16));
    }
  };
  auto mfma_burst = [&](s4e (&A)[U][MT], s4e (&B)[U][NT]) {
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          d[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
              A[u][mt], B[u][nt], d[mt][nt], 0, 0, 0);
  };

  const int nburst = nsteps / U;
  if (nburst > 0) {
    s4e a0[U][MT], b0[U][NT], a1[U][MT], b1[U][NT];
    load_burst(a0, b0, 0);
    int b = 0;
    for (;;) {
      if (b + 1 < nburst) load_burst(a1, b1, (b + 1) * U);
      mfma_burst(a0, b0);
      if (++b >= nburst) break;
      if (b + 1 < nburst) load_burst(a0, b0, (b + 1) * U);
      mfma_burst(a1, b1);
      if (++b >= nburst) break;
    }
    s = nburst * U;
  }
  for (; s < nsteps; ++s) {
    s4e pb[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      pb[nt] = *(const s4e*)(xrow[nt] + (klo + s * 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const s4e a = *(const s4e*)(wrow[mt] + (klo + s * 16));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            a, pb[nt], d[mt][nt], 0, 0, 0);
    }
  }

  // Partial tiles -> LDS (D row = 4·kq + i, column = mrow), then the four waves
  // of the workgroup sum their k-quarters. The +4 padding on the row stride
  // moves each token 4 banks along; without it 16 tokens land on 2 bank groups
  // and the write conflicts 8 ways (the §6.2 LDS trait).
  constexpr int RWG = 16 * MT;
  constexpr int NOUT_T = 16 * NT * 16;   // one 16-row tile
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      *(float4*)&red[wave][16 * nt + mrow][4 * kq] =
          make_float4(d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3]);
    __syncthreads();
    for (int o = tid; o < NOUT_T; o += 256) {
      const int t_loc = o >> 4;
      const int m_loc = o & 15;
      const int r = m0 + 16 * mt + m_loc;
      if (r >= M) continue;   // rows past M are never written, split-K or not
      const float v = red[0][t_loc][m_loc] + red[1][t_loc][m_loc] +
                      red[2][t_loc][m_loc] + red[3][t_loc][m_loc];
      if (nks == 1) {
        if (t_loc < NTOK) dg_store(epi, Y, M, t_loc, r, v);
      } else if (t_loc < NTOK) {
        // The token dimension of the scratch is NTOK, not the 16-wide tile: at
        // n = 6 a 16-slot stride publishes 2.67x the partials that exist, and
        // the round trip is charged twice (write + read). On qsa.index_qk_proj
        // that alone was 0.65 MB of scratch for 2.6 MB of weight.
        scratch[((size_t)(rb * nks + ks) * NTOK + t_loc) * RWG + 16 * mt +
                m_loc] = v;
      }
    }
    __syncthreads();
  }

  if (nks == 1) return;

  // split-K across workgroups: publish this workgroup's partial (already summed
  // over its four waves), then let the last one finish. The fence before the
  // counter is load-bearing: every partial write must be visible before the
  // increment, and __syncthreads() cannot be called by a subset of the block.
  //
  // INVARIANT: the counters this launch uses are not shared with any launch it
  // can overlap. Two split-K launches on the same `cnt` interleave their
  // atomicAdds — the "last workgroup" fires early and reduces partials nobody
  // has written — so the caller hands in a workspace per serialization domain
  // (per stream), and one stream's launches are ordered with each other. The
  // standalone harness hands in process-globals and is serialized; see the
  // vLLM wrapper's per-stream pool for the two-stream case.
  //
  // The protocol leaves every counter it used at 0, which is what lets a
  // workspace be reused by the next launch on the same stream without a memset.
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
    const int t_loc = o / RWG;
    const int m_loc = o - t_loc * RWG;
    const int r = m0 + m_loc;
    if (r >= M) continue;
    const float* src = scratch + ((size_t)(rb * nks) * NTOK + t_loc) * RWG + m_loc;
    float sum = 0.f;
    for (int q = 0; q < nks; ++q) sum += src[(size_t)q * NTOK * RWG];
    dg_store(epi, Y, M, t_loc, r, sum);
  }
  if (tid == 0) cnt[rb] = 0;
}

// -----------------------------------------------------------------------------
// The A-load probe: path N's weight load pattern and nothing else.
//
// A 16×16 MFMA weight tile is read with lane bit 0-3 = row and bit 4-5 = k
// group, so ONE 64-lane 8-byte load touches 16 different rows, i.e. 16 distinct
// 128-byte lines, 32 bytes of each. That is the same 16 sectors a coalesced
// 512-byte load produces, and over a burst of four k-steps the 16 lines are
// consumed completely — so on paper it costs nothing. This probe is how that is
// checked instead of assumed: same geometry, same scatter, same bytes, no
// arithmetic and no LDS. The gap to the coalesced streaming probe (`--bw`,
// 1426 GB/s at 208 workgroups) is what the operand layout itself costs.
// -----------------------------------------------------------------------------
template <int U>
__global__ void __launch_bounds__(256) probe_a_kernel(
    const bfu16* __restrict__ W, float* __restrict__ sink, int M, int K,
    int KCW) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;
  const int kq = lane >> 4;
  int r = blockIdx.x * 16 + mrow;
  if (r > M - 1) r = M - 1;
  const bfu16* __restrict__ p = W + (size_t)r * K + 4 * kq;
  int klo = (blockIdx.y * 4 + wave) * KCW;
  int khi = klo + KCW;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  const int nsteps = (khi > klo) ? ((khi - klo) >> 4) : 0;
  uint32_t acc = 0;
  int s = 0;
  for (; s + U <= nsteps; s += U) {
    s4e v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = *(const s4e*)(p + (klo + (s + u) * 16));
#pragma unroll
    for (int u = 0; u < U; ++u)
      acc ^= ((uint32_t)v[u][0] + (uint32_t)v[u][1]) ^
             (((uint32_t)v[u][2] + (uint32_t)v[u][3]) << 3);
  }
  for (; s < nsteps; ++s) {
    const s4e v = *(const s4e*)(p + (klo + s * 16));
    acc ^= (uint32_t)v[0] ^ (uint32_t)v[3];
  }
  if (acc == 0xDEADBEEFu) sink[0] = __uint_as_float(acc);  // blocks DCE, never taken
}

// =============================================================================
// shape table — DENSE-LINEAR-GATE-REPORT.md §6, verbatim (14 distinct (M, K)
// pairs covering the proposal's 16 module families; `per_step` is dispatches
// per decode step per rank at c=1, summing to 444).
// =============================================================================
struct Shape {
  const char* name;
  int M;
  int K;
  int per_step;
  int lpr;         // path-V lanes-per-row the host picks
  float target_n1; // GB/s the family reaches at n=1 (gate §6) — the thing to hold
  float gbs_current; // GB/s the shipped dispatcher reaches at n>=6 (gate §3)
  float us_current;  // µs/call the shipped dispatcher costs at n>=6 (gate §3)
};

// lpr / (M,K) start from the rule in pick_lpr() and are expected to be tuned by
// the sweep; the table is the fallback when the sweep has not run.
static const Shape kShapes[] = {
    {"hc.inject", 272, 8192, 80, 64, 603.f, 281.f, 15.88f},
    {"hc.up", 8192, 256, 81, 4, 517.f, 388.f, 10.80f},
    {"mixer.down", 256, 8192, 1, 64, 555.f, 343.f, 12.24f},
    {"mlp.gate", 256, 2048, 40, 64, 275.f, 67.f, 15.69f},
    {"shared_expert_gate", 1, 2048, 40, 64, 0.f, 0.f, 12.76f},  // floor family
    {"shared_expert.gate_up", 512, 2048, 40, 64, 422.f, 121.f, 17.28f},
    {"shared_expert.down", 2048, 256, 40, 8, 203.f, 145.f, 7.24f},
    {"gdn.in_proj_qkvz", 6144, 2048, 30, 8, 1391.f, 651.f, 38.64f},
    {"gdn.in_proj_ba", 32, 2048, 30, 64, 0.f, 0.f, 18.91f},  // floor family
    {"out_proj", 2048, 2048, 40, 32, 985.f, 459.f, 18.28f},
    {"qsa.qkv_proj", 4608, 2048, 10, 8, 1403.f, 578.f, 32.64f},
    {"qsa.index_qk_proj", 640, 2048, 10, 64, 464.f, 168.f, 15.62f},
    {"ple.kv_proj", 10240, 2048, 1, 4, 1316.f, 752.f, 55.80f},
    {"lm_head", 124160, 2048, 1, 1, 1295.f, 918.f, 553.97f},
};
static const int kNumShapes = (int)(sizeof(kShapes) / sizeof(kShapes[0]));

// -----------------------------------------------------------------------------
// host dispatch
// -----------------------------------------------------------------------------
// V kernel instantiations: (LPR, N). Exact N (n = 8 is the c = 8 money case).
#define DG_ONE_V(LPR, NN)                                                     \
  dense_gemm_v_kernel<LPR, NN><<<dim3(g, ks), 256, 0, s>>>(                   \
      X, W, Y, sc, cp, M, K, KC)
#define DG_N_SWITCH(LPR)                                                      \
  switch (n) {                                                                \
    case 1: DG_ONE_V(LPR, 1); break;                                          \
    case 2: DG_ONE_V(LPR, 2); break;                                          \
    case 3: DG_ONE_V(LPR, 3); break;                                          \
    case 4: DG_ONE_V(LPR, 4); break;                                          \
    case 5: DG_ONE_V(LPR, 5); break;                                          \
    case 6: DG_ONE_V(LPR, 6); break;                                          \
    case 7: DG_ONE_V(LPR, 7); break;                                          \
    default: DG_ONE_V(LPR, 8); break;                                         \
  }

// The split-K workspace a launch runs on. `scratch_bytes` and `cnt_slots` are
// the region's capacity, not the plan's need: the caller decides what to hand
// in, the launch below decides whether it covers the plan.
struct DgWorkspace {
  float* scratch;
  unsigned* cnt;
  size_t scratch_bytes;
  size_t cnt_slots;
};

// split-K / scratch state for the standalone harness, allocated once. The
// dispatcher hands a workspace in instead (vLLM cannot tolerate a static here),
// and the allocation sits before any capture because hipMalloc inside a
// captured stream is illegal.
static int g_last_ksplit = 1;   // what the last launch chose (reporting only)
static int g_last_lpr = 0;

static float* g_scratch = nullptr;
static size_t g_scratch_bytes = 0;
static unsigned* g_cnt = nullptr;
static size_t g_cnt_slots = 0;

// Every failure path must leave the workspace in a state that is *correct*, not
// merely unusable-by-this-call: freeing the old buffer and then failing to
// allocate a new one left g_scratch dangling while g_scratch_bytes still
// reported the freed size, so the next, smaller request passed the size check
// and wrote through a freed pointer. And a counter buffer whose memset failed
// must never be handed out: the whole split-K protocol assumes cnt starts at 0,
// and a counter that starts wherever it likes makes the "last workgroup" fire
// early — a wrong answer, not a fault.
static bool ensure_scratch(size_t bytes, size_t slots) {
  if (bytes > g_scratch_bytes) {
    if (g_scratch) { hipFree(g_scratch); g_scratch = nullptr; g_scratch_bytes = 0; }
    if (hipMalloc(&g_scratch, bytes) != hipSuccess) {
      g_scratch = nullptr;
      g_scratch_bytes = 0;
      return false;
    }
    g_scratch_bytes = bytes;
  }
  if (slots > g_cnt_slots) {
    if (g_cnt) { hipFree(g_cnt); g_cnt = nullptr; g_cnt_slots = 0; }
    if (hipMalloc(&g_cnt, slots * sizeof(unsigned)) != hipSuccess) {
      g_cnt = nullptr;
      g_cnt_slots = 0;
      return false;
    }
    if (hipMemset(g_cnt, 0, slots * sizeof(unsigned)) != hipSuccess) {
      hipFree(g_cnt);
      g_cnt = nullptr;
      g_cnt_slots = 0;
      return false;
    }
    g_cnt_slots = slots;
  }
  return true;
}

// ---------------------------------------------------------------------------
// The measured streaming curve of this part (session dense-3, --bw: a 64 MB
// read with G workgroups). It is the whole reason split-K exists, and the
// scheduler below interpolates it instead of guessing.
// ---------------------------------------------------------------------------
struct BwPoint { int g; double gbs; };
static const BwPoint kBw[] = {
    {1, 10.5},  {2, 18.6},  {4, 38.4},   {8, 73.2},   {13, 126.8},
    {26, 263.1}, {52, 528.4}, {104, 1034.3}, {208, 1426.6}, {416, 1478.2},
    {832, 1464.3},
};
static double bw_at(int g) {
  if (g <= kBw[0].g) return kBw[0].gbs;
  const int n = (int)(sizeof(kBw) / sizeof(kBw[0]));
  for (int i = 1; i < n; ++i) {
    if (g <= kBw[i].g) {
      double t = (double)(g - kBw[i - 1].g) / (double)(kBw[i].g - kBw[i - 1].g);
      return kBw[i - 1].gbs + t * (kBw[i].gbs - kBw[i - 1].gbs);
    }
  }
  return kBw[n - 1].gbs;
}

// Rows per workgroup = 256/LPR, and LPR is capped at 8 because the inner loop
// consumes DG_WE = 64 elements per lane per iteration out of a DG_KMAX = 512
// element x-stage: LPR > 8 would leave lanes idle inside every stage.
static int pick_lpr(int M, int K) {
  (void)M; (void)K;
  return 8;
}

// Choose (LPR, split-K) by minimising the modelled time on the measured curve:
//   bytes = padded weight + x re-read once per row block + the scratch round trip
// and the rate is the one a grid of that size actually reaches. Anything above
// ~208 workgroups buys nothing, which is why the model prefers the coarsest row
// block that still fills the machine and only then spends bytes on split-K.
struct VPlan { int lpr; int ks; int kc; double pred_us; };

static VPlan plan_v(int M, int K, int n, int lpr_override, int ks_override) {
  VPlan best{8, 1, K, 1e30};
  const int lprs[4] = {8, 4, 2, 1};
  for (int li = 0; li < 4; ++li) {
    const int lpr = (lpr_override > 0) ? lpr_override : lprs[li];
    if (lpr_override > 0 && li > 0) break;
    const int rows = 256 / lpr;
    const int grid_m = (M + rows - 1) / rows;
    const int wstep = DG_WE * lpr;
    const int maxks = K / wstep;
    for (int ks = 1;; ks <<= 1) {
      if (ks_override > 0 && ks != ks_override) {
        if (ks >= 512) break;
        continue;
      }
      if (ks > maxks) break;
      if ((double)M * n * ks * 4.0 > (8.0 * 1024 * 1024)) break;
      const int kc_raw = (K + ks - 1) / ks;
      const int kc = ((kc_raw + wstep - 1) / wstep) * wstep;
      const int ks_eff = (K + kc - 1) / kc;
      const int grid = grid_m * ks_eff;
      // Only real rows are read (inactive lanes are skipped), so padding costs
      // no bytes — it only idles lanes, which the static grid already pays for.
      const double bytes = (double)M * K * 2.0                 // weight
                           + (double)grid_m * n * K * 2.0      // x, once per row block
                           + (double)M * n * ks_eff * 4.0 * 2; // scratch write + read
      const double t = bytes / (bw_at(grid) * 1e3);            // GB/s -> bytes/µs
      if (t < best.pred_us) best = VPlan{lpr, ks_eff, kc, t};
      if (ks_override > 0) break;
      if (ks >= 512) break;
    }
    if (lpr_override > 0) break;
  }
  if (best.ks < 1) { best.ks = 1; best.kc = K; }
  if (best.ks < 2) { best.kc = K; }
  return best;
}

static int launch_v(const bfu16* X, const bfu16* W, bfu16* Y, int n, int M,
                    int K, int lpr, int ks_override, hipStream_t s) {
  VPlan p = plan_v(M, K, n, lpr, ks_override);
  int lpr_use = p.lpr;
  if (lpr_use > 8) lpr_use = 8;
  if (lpr_use < 2) lpr_use = 1;
  else if (lpr_use < 4) lpr_use = 2;
  else if (lpr_use < 8) lpr_use = 4;
  else lpr_use = 8;
  const int rows = 256 / lpr_use;
  const int g = (M + rows - 1) / rows;
  int ks = p.ks;
  int KC = p.kc;
  if (ks > 1 && !ensure_scratch((size_t)M * n * ks * sizeof(float) + 4096,
                                (size_t)g + 1)) {
    ks = 1;
  }
  if (ks < 2) { ks = 1; KC = K; }
  g_last_ksplit = ks;
  g_last_lpr = lpr_use;
  float* sc = (ks > 1) ? g_scratch : nullptr;
  unsigned* cp = (ks > 1) ? g_cnt : nullptr;
  switch (lpr_use) {
    case 1: DG_N_SWITCH(1) break;
    case 2: DG_N_SWITCH(2) break;
    case 4: DG_N_SWITCH(4) break;
    default: DG_N_SWITCH(8) break;
  }
  return ks;
}

static int pick_mt(int M, int nt) {
  // MT doubles the rows a wave owns (fewer workgroups, x read fewer times). For
  // grid = M/(16*MT) to reach ~104 workgroups MT must shrink; the nt-size also
  // bounds MT through the LDS reduce buffer (MT*NT <= 8 -> <= 32 kB).
  int mtmax = 8 / nt;
  if (mtmax < 1) mtmax = 1;
  if (mtmax > 4) mtmax = 4;
  int mt = 1;
  for (int c = 1; c <= mtmax; c *= 2)
    if ((long)M / (16 * c) >= 96) mt = c;
  return mt;
}

static void launch_m(const bfu16* X, const bfu16* W, bfu16* Y, int n, int M,
                     int K, int mt, hipStream_t s) {
  int nt = (n + 15) / 16;
  if (nt < 1) nt = 1;
  if (nt > 4) nt = 4;
  int g = (M + 16 * mt - 1) / (16 * mt);
#define DG_LAUNCH_M(NT, MT) \
  dense_gemm_m_kernel<NT, MT><<<g, 256, 0, s>>>(X, W, Y, M, K, n)
  if (nt == 1) {
    if (mt == 1) DG_LAUNCH_M(1, 1);
    else if (mt == 2) DG_LAUNCH_M(1, 2);
    else DG_LAUNCH_M(1, 4);
  } else if (nt == 2) {
    if (mt == 1) DG_LAUNCH_M(2, 1);
    else if (mt == 2) DG_LAUNCH_M(2, 2);
    else DG_LAUNCH_M(2, 4);
  } else {
    if (mt == 1) DG_LAUNCH_M(4, 1);
    else DG_LAUNCH_M(4, 2);
  }
#undef DG_LAUNCH_M
}

// -----------------------------------------------------------------------------
// Path N: plan and launch.
//
// The plan minimises the modelled time on the streaming curve of §3.2 subject
// to "at least one burst per wave", i.e. KCW/16 >= U. The curve was measured
// with ONE load in flight per lane, so it understates this kernel by roughly U;
// it is used to rank plans (weight once + x per row block + the scratch round
// trip, at the rate a grid of that size actually reaches), and `--tune-n`
// replaces whatever it gets wrong with a measurement.
// -----------------------------------------------------------------------------
struct NPlan { int mt; int nt; int u; int nks; int kcw; double pred_us; };
static int g_last_nmt = 0, g_last_nks = 0, g_last_nu = 0, g_last_ngm = 0;
// Fault injection for the split-K fallback (`--no-scratch`): forces the path
// taken when the workspace cannot be allocated. It is the only way to run that
// branch, and it once computed 1/nks of the reduction because KCW was left
// rounded for the original split — a wrong answer with no error anywhere.
static bool g_dbg_no_scratch = false;

// which path a call actually took, for the CSV column
static const char* path_label(int path, int n) {
  if (path == 1) return "V";
  if (path == 2) return "M";
  if (path == 3) return "N";
  return (n <= 8) ? "V" : "M";
}

static int n_ceil16(int v) { return ((v + 15) / 16) * 16; }

// -----------------------------------------------------------------------------
// The path-N plan table, measured. Each row is (MT, burst depth, split-K) for
// that family; the comment is the median of the three n = 6/7/8 cells of the
// --tune-n sweep it came from. n = 6, 7 and 8 execute the SAME kernel (NT = 1),
// so the three are three measurements of one plan and the median is the score —
// the raw argmin picked a 4.2 us cell for hc.inject against an 11-14 us
// distribution for the same configuration, which is a flush-subtraction
// outlier on a 4 us call behind a 45 us flush.
//
// Regenerate with: tools/bake_nplan.py EVIDENCE_DIR
// -----------------------------------------------------------------------------
struct NPlanRow {
  int M, K;
  unsigned char mt, u, ks;
};
static const NPlanRow kPlanN[] = {
    {272, 8192, 1, 2, 4},  // hc.inject: n=6/7/8 11.1/13.5/13.8 us, grid 68, next best (1, 4, 4) at 13.9 us
    {8192, 256, 2, 2, 1},  // hc.up: n=6/7/8 9.8/10.8/10.1 us, grid 256, next best (4, 2, 1) at 10.6 us
    {256, 8192, 1, 4, 4},  // mixer.down: n=6/7/8 11.8/11.9/11.1 us, grid 64, next best (1, 2, 4) at 11.9 us
    {256, 2048, 1, 4, 4},  // mlp.gate: n=6/7/8 5.8/5.3/5.2 us, grid 64, next best (1, 2, 8) at 5.4 us
    {1, 2048, 1, 4, 1},  // shared_expert_gate: n=6/7/8 5.0/4.9/6.0 us, grid 1, next best (1, 4, 4) at 5.1 us
    {512, 2048, 2, 4, 4},  // shared_expert.gate_up: n=6/7/8 10.9/8.5/7.4 us, grid 64, next best (1, 2, 8) at 8.5 us
    {2048, 256, 1, 2, 1},  // shared_expert.down: n=6/7/8 4.0/5.3/5.2 us, grid 128, next best (2, 2, 1) at 5.6 us
    {6144, 2048, 2, 8, 1},  // gdn.in_proj_qkvz: n=6/7/8 34.1/35.6/35.3 us, grid 192, next best (2, 4, 1) at 36.2 us
    {32, 2048, 1, 2, 8},  // gdn.in_proj_ba: n=6/7/8 5.8/5.3/6.2 us, grid 16, next best (1, 4, 4) at 6.2 us
    {2048, 2048, 2, 4, 4},  // out_proj: n=6/7/8 15.3/15.9/16.0 us, grid 256, next best (1, 4, 4) at 15.9 us
    {4608, 2048, 2, 8, 2},  // qsa.qkv_proj: n=6/7/8 16.9/28.2/29.1 us, grid 288, next best (1, 4, 1) at 28.8 us
    {640, 2048, 1, 8, 2},  // qsa.index_qk_proj: n=6/7/8 8.0/8.5/8.1 us, grid 80, next best (1, 4, 2) at 8.2 us
    {10240, 2048, 2, 8, 2},  // ple.kv_proj: n=6/7/8 57.9/59.1/61.0 us, grid 640, next best (2, 8, 1) at 60.7 us
    {124160, 2048, 2, 8, 1},  // lm_head: n=6/7/8 598.3/600.1/603.0 us, grid 3880, next best (2, 4, 1) at 621.4 us
};
static const int kPlanNN = (int)(sizeof(kPlanN) / sizeof(kPlanN[0]));

static NPlan make_plan(int K, int n, int mt, int u, int nks) {
  // The kernel is instantiated for MT in {1, 2, 4} and U in {2, 4, 8}, and
  // launch_n's dispatch maps anything that is not 1 or 2 to MT = 4. Applying
  // the same rule to the plan is not tidiness: gm, RWG and the scratch size are
  // all computed from MT, so a plan of 3 beside a kernel of 4 would size the
  // scratch for 48 rows and write 64.
  if (mt <= 0) mt = 1;
  else if (mt != 1 && mt != 2) mt = 4;
  if (u != 2 && u != 4 && u != 8) u = (u <= 2) ? 2 : (u >= 8) ? 8 : 4;
  if (nks < 1) nks = 1;
  if (nks > 64) nks = 64;   // the model's ceiling; more is idle workgroups
  return NPlan{mt, (n <= 16) ? 1 : 2, u, nks,
               n_ceil16((K + 4 * nks - 1) / (4 * nks)), 0.0};
}

// The analytic fallback: minimise the modelled time on the streaming curve of
// §3.2 (weight once + x per row block + the scratch round trip, at the rate a
// grid of that size actually reaches). It gets the *shape* of the trade right
// and is the only thing that answers for a (M, K, n) nobody swept — but it
// cannot rank plans, because the curve it interpolates was measured with one
// load in flight per lane and says nothing about the burst depth. Measured, the
// plan space is worth 2x, which is why the table below is the default.
static NPlan plan_model(int M, int K, int n) {
  const int nt = (n <= 16) ? 1 : 2;
  NPlan best{1, nt, 4, 1, n_ceil16((K + 3) / 4), 1e30};
  const int mts[3] = {4, 2, 1};
  const int us[3] = {4, 8, 2};
  const int mt_override = 0, u_override = 0, ks_override = 0;
  for (int mi = 0; mi < 3; ++mi) {
    const int mt = mt_override > 0 ? mt_override : mts[mi];
    if (mt != 1 && mt != 2 && mt != 4) continue;
    const int rwg = 16 * mt;
    const int gm = (M + rwg - 1) / rwg;
    for (int ui = 0; ui < 3; ++ui) {
      const int u = u_override > 0 ? u_override : us[ui];
      for (int nks = 1; nks <= 64; nks <<= 1) {
        if (ks_override > 0 && nks != ks_override) continue;
        const int kcw = n_ceil16((K + 4 * nks - 1) / (4 * nks));
        // Two bursts per wave, because one burst is not a pipeline: the whole
        // point of the double buffer is that burst i+1's loads are outstanding
        // while burst i computes.
        if (kcw / 16 < 2 * u) break;
        const int grid = gm * nks;
        if (grid > 4096) break;
        const double scratch_bytes =
            (nks > 1) ? (double)gm * nks * (double)n * rwg * 4.0 * 2.0 : 0.0;
        if (nks > 1 && scratch_bytes > 8.0 * 1024 * 1024) break;
        const double bytes = (double)M * K * 2.0              // weight, once
                             + (double)gm * n * K * 2.0       // x per row block
                             + scratch_bytes;
        const double t = bytes / (bw_at(grid) * 1e3);
        if (t < best.pred_us) best = NPlan{mt, nt, u, nks, kcw, t};
        if (ks_override > 0) break;
        if (grid >= 416) break;
      }
      if (u_override > 0) break;
    }
    if (mt_override > 0) break;
  }
  return best;
}

// Default plan: the measured table for the 14 families, the model otherwise.
// Overrides are taken literally (a sweep must measure what it asked for); only
// the token count is left to the kernel, since n decides NT, not the plan.
static NPlan plan_n(int M, int K, int n, int mt_override, int u_override,
                    int ks_override) {
  NPlan p;
  bool tabled = false;
  if (n >= 6 && n <= 16) {
    for (int i = 0; i < kPlanNN; ++i) {
      if (kPlanN[i].M == M && kPlanN[i].K == K) {
        p = make_plan(K, n, kPlanN[i].mt, kPlanN[i].u, kPlanN[i].ks);
        tabled = true;
        break;
      }
    }
  }
  if (!tabled) p = plan_model(M, K, n);
  const int mt = (mt_override > 0) ? mt_override : p.mt;
  const int u = (u_override > 0) ? u_override : p.u;
  const int ks = (ks_override > 0) ? ks_override : p.nks;
  return make_plan(K, n, mt, u, ks);
}

static bool launch_n(const bfu16* X, const bfu16* W, bfu16* Y, int n, int M,
                     int K, int mt_override, int u_override, int ks_override,
                     hipStream_t s, const DgWorkspace* ws = nullptr,
                     DgEpi epi = DgEpi{nullptr, 0, 0.f}) {
  if ((K & 15) != 0 || n < 1 || n > 32) return false;
  NPlan p = plan_n(M, K, n, mt_override, u_override, ks_override);
  const int gm = (M + 16 * p.mt - 1) / (16 * p.mt);
  const int rwg = 16 * p.mt;
  if (p.nks > 1) {
    const size_t bytes =
        (size_t)gm * p.nks * (size_t)n * rwg * sizeof(float) + 4096;
    // A workspace handed in must already cover this plan, and it cannot be
    // grown here: the region a captured graph holds must keep its address.
    const bool ready =
        ws ? (ws->scratch_bytes >= bytes && ws->cnt_slots >= (size_t)gm + 1)
           : (!g_dbg_no_scratch && ensure_scratch(bytes, (size_t)gm + 1));
    if (!ready) {
      // Demoting to no split-K is only correct if the k-range goes back to the
      // whole of K. p.kcw was rounded for the original nks; keeping it would
      // run one workgroup over 4·kcw ≈ K/nks of the reduction and write that
      // partial sum straight to Y — a wrong answer with no error anywhere.
      // (path V repairs the same fallback the same way: `KC = K`.)
      p = make_plan(K, n, p.mt, p.u, 1);
    }
  }
  float* sc = (p.nks > 1 && ws) ? ws->scratch : (p.nks > 1) ? g_scratch : nullptr;
  unsigned* cp = (p.nks > 1 && ws) ? ws->cnt : (p.nks > 1) ? g_cnt : nullptr;
  g_last_nmt = p.mt;
  g_last_nks = p.nks;
  g_last_nu = p.u;
  g_last_ngm = gm;
  const dim3 g(gm, p.nks);
#define DG_ONE_N(MTV, NTV, UV)                                                \
  dense_gemm_n_kernel<MTV, NTV, UV>                                           \
      <<<g, 256, 0, s>>>(X, W, Y, sc, cp, M, K, n, p.kcw, epi)
#define DG_N_U(MTV, NTV)                                                      \
  do {                                                                        \
    if (p.u == 2) DG_ONE_N(MTV, NTV, 2);                                      \
    else if (p.u == 8) DG_ONE_N(MTV, NTV, 8);                                 \
    else DG_ONE_N(MTV, NTV, 4);                                               \
  } while (0)
#define DG_N_MT(NTV)                                                          \
  do {                                                                        \
    if (p.mt == 1) DG_N_U(1, NTV);                                            \
    else if (p.mt == 2) DG_N_U(2, NTV);                                       \
    else DG_N_U(4, NTV);                                                      \
  } while (0)
  if (p.nt == 1) DG_N_MT(1);
  else DG_N_MT(2);
#undef DG_N_MT
#undef DG_N_U
#undef DG_ONE_N
  return true;
}

// path: 0 = auto, 1 = force V, 2 = force M, 3 = force N
void dense_gemm_bf16_launch(bfu16* Y, const bfu16* X, const bfu16* W, int n,
                            int M, int K, int path, int lpr_override,
                            int mt_override, hipStream_t s, int ks_override = 0,
                            int u_override = 0) {
  if (path == 3) {
    if (launch_n(X, W, Y, n, M, K, mt_override, u_override, ks_override, s))
      return;
    // K not a multiple of 16, or n > 32: fall back rather than truncate k
    path = 0;
  }
  if (n <= 8 && path != 2) {
    int lpr = lpr_override > 0 ? lpr_override : pick_lpr(M, K);
    g_last_ksplit = launch_v(X, W, Y, n, M, K, lpr, ks_override, s);
    g_last_lpr = lpr;
    return;
  }
  if (n > 64) {
    // not this kernel's regime (§1: 6..64 is the routing target)
    return;
  }
  int mt = mt_override > 0 ? mt_override : pick_mt(M, (n + 15) / 16);
  launch_m(X, W, Y, n, M, K, mt, s);
}

// The fused-epilogue entry: path N only, and it REFUSES rather than falling
// through to a path that would ignore `epi` and write an unactivated row.
bool dense_gemm_bf16_launch_n_epi(bfu16* Y, bfu16* Ylow, const bfu16* X,
                                  const bfu16* W, int n, int M, int K,
                                  int silu_cols, float silu_inv, hipStream_t s,
                                  const DgWorkspace* ws) {
  const DgEpi epi{Ylow, silu_cols, silu_inv};
  return launch_n(X, W, Y, n, M, K, 0, 0, 0, s, ws, epi);
}

// =============================================================================
// host harness
// =============================================================================
static uint32_t g_rng = 0x12345678u;
static uint32_t rnd_u32() {
  g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
  return g_rng;
}
static float rnd_bf16_val() {
  // uniform in [-1, 1), then rounded to bf16 so x/W are exact bf16 values
  float f = (float)((int32_t)(rnd_u32() & 0xFFFFFF) - 0x800000) / 8388608.0f;
  uint32_t u; memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  u <<= 16;
  memcpy(&f, &u, 4);
  return f;
}

#define HIPCK(x)                                                              \
  do {                                                                        \
    hipError_t e_ = (x);                                                      \
    if (e_ != hipSuccess) {                                                   \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),       \
              __FILE__, __LINE__);                                            \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// 64 MB read-flush: leaves the L2 full of CLEAN lines, so the next kernel's
// evictions cost nothing (the write flush of gate §1 charges write-back to the
// call that evicts — that is why protocol A was 31 µs wrong).
__global__ void flush_read_kernel(const uint4* __restrict__ p, size_t n4,
                                  float* __restrict__ sink) {
  uint32_t a = 0, b = 0, c = 0, d = 0;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    uint4 v = p[i];
    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;
  }
  uint32_t r = a ^ b ^ c ^ d;
  if (r == 0xDEADBEEFu) sink[0] = __uint_as_float(r);  // never taken, blocks DCE
}

struct Bench {
  double us;    // per-call GPU µs, flush subtracted
  double gbs;   // weight GB/s
  int reps;
};

// Protocol B: capture [flush ; call] x R, replay, subtract [flush] x R.
class GraphTimer {
 public:
  void init(hipStream_t s, const uint4* flush, size_t n4, float* sink) {
    s_ = s; flush_ = flush; n4_ = n4; sink_ = sink;
  }

  template <typename Launch>
  Bench time(Launch&& launch, double weight_bytes, int reps_hint) {
    int R = reps_hint;
    if (R < 4) R = 4;
    if (R > 1024) R = 1024;

    hipGraphExec_t g_call = nullptr, g_base = nullptr;
    // --- capture [flush; call] x R
    HIPCK(hipStreamBeginCapture(s_, hipStreamCaptureModeGlobal));
    for (int r = 0; r < R; ++r) {
      flush_read_kernel<<<208, 256, 0, s_>>>(flush_, n4_, sink_);
      launch(s_);
    }
    hipGraph_t gr;
    HIPCK(hipStreamEndCapture(s_, &gr));
    HIPCK(hipGraphInstantiate(&g_call, gr, nullptr, nullptr, 0));
    HIPCK(hipGraphDestroy(gr));
    // --- capture [flush] x R
    HIPCK(hipStreamBeginCapture(s_, hipStreamCaptureModeGlobal));
    for (int r = 0; r < R; ++r) flush_read_kernel<<<208, 256, 0, s_>>>(flush_, n4_, sink_);
    HIPCK(hipStreamEndCapture(s_, &gr));
    HIPCK(hipGraphInstantiate(&g_base, gr, nullptr, nullptr, 0));
    HIPCK(hipGraphDestroy(gr));

    auto measure = [&](hipGraphExec_t g) -> double {
      hipEvent_t e0, e1;
      HIPCK(hipEventCreate(&e0));
      HIPCK(hipEventCreate(&e1));
      double best = 1e30;
      for (int it = 0; it < 5; ++it) {
        HIPCK(hipGraphLaunch(g, s_));
        HIPCK(hipStreamSynchronize(s_));
        HIPCK(hipEventRecord(e0, s_));
        HIPCK(hipGraphLaunch(g, s_));
        HIPCK(hipEventRecord(e1, s_));
        HIPCK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIPCK(hipEventElapsedTime(&ms, e0, e1));
        if (ms < best) best = ms;
      }
      HIPCK(hipEventDestroy(e0));
      HIPCK(hipEventDestroy(e1));
      return best * 1000.0;  // µs
    };
    double tot = measure(g_call);
    double base = measure(g_base);
    HIPCK(hipGraphExecDestroy(g_call));
    HIPCK(hipGraphExecDestroy(g_base));
    Bench b;
    b.reps = R;
    b.us = (tot - base) / (double)R;
    b.gbs = (b.us > 0.0) ? weight_bytes / b.us / 1e3 : 0.0;  // bytes/µs -> GB/s
    return b;
  }

 private:
  hipStream_t s_{};
  const uint4* flush_{};
  size_t n4_{};
  float* sink_{};
};

// -----------------------------------------------------------------------------
// fp64 CPU reference (sampled)
// -----------------------------------------------------------------------------
struct Nums { double max_abs, mean_abs, max_y, cosine; int samples; };

static Nums check_sample(const bfu16* x, const bfu16* w, const bfu16* y, int n,
                         int M, int K, int want_samples, uint32_t seed) {
  // deterministic sample of (t, m) pairs; every 997th row of the first tile is
  // forced in, so a layout permutation cannot hide between two random picks.
  std::vector<std::pair<int, int>> picks;
  for (int t = 0; t < n; ++t) picks.push_back({t, 0});
  for (int t = 0; t < n; t += (n > 4 ? n / 4 : 1))
    for (int m = 0; m < M && m < 8; ++m) picks.push_back({t, m});
  for (int m = 0; m < M; m += (M > 64 ? M / 16 : 1))
    for (int t = 0; t < n && t < 4; ++t) picks.push_back({t, m});
  uint32_t st = seed ? seed : 1u;
  while ((int)picks.size() < want_samples) {
    st ^= st << 13; st ^= st >> 17; st ^= st << 5;
    picks.push_back({(int)(st % (uint32_t)n), (int)((st >> 8) % (uint32_t)M)});
  }
  Nums r{0.0, 0.0, 0.0, 0.0, 0};
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (auto& p : picks) {
    const int t = p.first, m = p.second;
    double s = 0.0;
    const bfu16* xr = x + (size_t)t * K;
    const bfu16* wr = w + (size_t)m * K;
    for (int k = 0; k < K; ++k) s += (double)bf2f_host(xr[k]) * (double)bf2f_host(wr[k]);
    double g = (double)bf2f_host(y[(size_t)t * M + m]);
    double e = fabs(g - s);
    if (e > r.max_abs) r.max_abs = e;
    r.mean_abs += e;
    if (fabs(s) > r.max_y) r.max_y = fabs(s);
    dot += g * s; na += g * g; nb += s * s;
    r.samples++;
  }
  r.mean_abs /= (double)r.samples;
  r.cosine = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 1.0;
  return r;
}

// -----------------------------------------------------------------------------
// hipBLASLt — the comparison arm. From n = 6 the shipped dispatcher falls
// through to nn.functional.linear, which on ROCm is hipBLASLt (that is what the
// gate measured as "F.linear"); so measuring hipBLASLt here is measuring the
// path this kernel has to beat, under the same protocol.
// -----------------------------------------------------------------------------
#ifdef DG_HAVE_HIPBLASLT
#include <hipblaslt/hipblaslt.h>

class BlasArm {
 public:
  bool ok = false;
  void init() {
    if (hipblasLtCreate(&h_) != HIPBLAS_STATUS_SUCCESS) return;
    ok = true;
  }
  ~BlasArm() { if (ok) hipblasLtDestroy(h_); }

  // lays out D[n][M] = A[n][K] * B[K][M] with B given as W[M][K] (op = T),
  // i.e. exactly F.linear's (n,K)x(M,K)^T — lerp-free, algo from heuristic
  void prepare(int n, int M, int K) {
    if (!ok) return;
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatmulDesc_t d;
    hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, n, K, K);
    hipblasLtMatrixLayoutCreate(&lb, HIP_R_16BF, K, M, K);
    hipblasLtMatrixLayoutCreate(&lc, HIP_R_16BF, n, M, M);
    hipblasLtMatmulDescCreate(&d, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT));
    int ws = 0;
    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                          &ws, sizeof(ws));
    hipblasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    if (hipblasLtMatmulAlgoGetHeuristic(h_, d, la, lb, lc, lc, pref, 1, &heur, &nres) !=
            HIPBLAS_STATUS_SUCCESS ||
        nres < 1)
      return;
    algo_ = heur.algo;
    la_ = la; lb_ = lb; lc_ = lc; d_ = d;
    ready_ = true;
  }

  void launch(bfu16* y, const bfu16* x, const bfu16* w, int n, int M, int K,
              hipStream_t s) {
    if (!ready_) return;
    float alpha = 1.f, beta = 0.f;
    hipblasLtMatmul(h_, d_, &alpha, x, la_, w, lb_, &beta, y, lc_, y, lc_, &algo_,
                    nullptr, 0, s);
  }
  bool ready_ = false;

 private:
  hipblasLtHandle_t h_{};
  hipblasLtMatmulAlgo_t algo_{};
  hipblasLtMatrixLayout_t la_{}, lb_{}, lc_{};
  hipblasLtMatmulDesc_t d_{};
};
#endif

// -----------------------------------------------------------------------------
static void usage(const char* p) {
  fprintf(stderr,
          "usage: %s MODE [options]\n"
          "  --selftest            numeric check vs the fp64 CPU reference\n"
          "  --bench               protocol-B sweep (CSV)\n"
          "  --bench-bl            hipBLASLt under the same protocol (CSV)\n"
          "  --bw                  pure streaming read: GB/s vs workgroup count\n"
          "  --probe-a             path N's weight load pattern with no arithmetic\n"
          "  --grid                weight GB/s vs workgroup count, fixed LPR\n"
          "  --tune                every instantiated config on every cell\n"
          "  --tune-n              path-N (MT, U, split-K) sweep at the given n\n"
          "  --kernels             register/LDS budget of every path-N instantiation\n"
          "  --dump PREFIX         write x/w/y of a cell for the external fp64 check\n"
          "options:\n"
          "  --n LIST              token counts, default 1,2,3,4,6,8,16,32,64\n"
          "  --shapes LIST         shape indices or 'all' (default all)\n"
          "  --path v|m|n|auto     force a path\n"
          "  --lpr N               force path-V lanes-per-row\n"
          "  --mt N                force path-M / path-N row tiles\n"
          "  --nu N                force path-N k-steps per burst (2, 4 or 8)\n"
          "  --no-scratch          fault injection: make split-K fall back to nks=1\n"
          "  --ksplit N            force the split-K factor (V: ks, N: nks)\n"
          "  --reps N              reps floor for the graph loop\n"
          "  --dump-shape I --dump-n N --dump-dir DIR\n",
          p);
}

static void fill_dev(bfu16* p, size_t n) {
  std::vector<bfu16> h(n);
  for (size_t i = 0; i < n; ++i) {
    float f = rnd_bf16_val();
    uint32_t u; memcpy(&u, &f, 4);
    h[i] = (bfu16)(u >> 16);
  }
  HIPCK(hipMemcpy(p, h.data(), n * sizeof(bfu16), hipMemcpyHostToDevice));
}

int main(int argc, char** argv) {
  if (argc < 2) { usage(argv[0]); return 1; }
  std::string mode = argv[1];
  // 5 and 7 are in the default list because they are the cells this brief is
  // about: the gate harness sweeps 1,2,3,4,5,6,8,16,32 and n = 7 has never been
  // measured anywhere in this campaign.
  std::vector<int> ns = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
  std::vector<int> shapes;
  int path = 0, lpr = 0, mt = 0, ksplit = 0, nu = 0, reps = 64;
  int dump_shape = -1, dump_n = 8;
  std::string dump_dir = ".";
  std::string dump_prefix;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--n") {
      ns.clear();
      std::string s = next();
      size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        ns.push_back(atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
      }
    } else if (a == "--shapes") {
      std::string s = next();
      shapes.clear();
      if (s != "all") {
        size_t p = 0;
        while (p < s.size()) {
          size_t q = s.find(',', p);
          if (q == std::string::npos) q = s.size();
          shapes.push_back(atoi(s.substr(p, q - p).c_str()));
          p = q + 1;
        }
      }
    } else if (a == "--path") {
      std::string v = next();
      path = (v == "v") ? 1 : (v == "m") ? 2 : (v == "n") ? 3 : 0;
    } else if (a == "--nu") {
      nu = atoi(next().c_str());
    } else if (a == "--no-scratch") {
      g_dbg_no_scratch = true;
    } else if (a == "--lpr") {
      lpr = atoi(next().c_str());
    } else if (a == "--mt") {
      mt = atoi(next().c_str());
    } else if (a == "--ksplit") {
      ksplit = atoi(next().c_str());
    } else if (a == "--reps") {
      reps = atoi(next().c_str());
    } else if (a == "--dump") {
      dump_prefix = next();
    } else if (a == "--dump-shape") {
      dump_shape = atoi(next().c_str());
    } else if (a == "--dump-n") {
      dump_n = atoi(next().c_str());
    } else if (a == "--dump-dir") {
      dump_dir = next();
    } else {
      fprintf(stderr, "unknown option %s\n", a.c_str());
      usage(argv[0]);
      return 1;
    }
  }
  if (shapes.empty())
    for (int i = 0; i < kNumShapes; ++i) shapes.push_back(i);

  int dev = 0;
  HIPCK(hipGetDevice(&dev));
  hipDeviceProp_t prop{};
  HIPCK(hipGetDeviceProperties(&prop, dev));
  fprintf(stderr, "# device: %s (%d CUs, %d Hz)\n", prop.name, prop.multiProcessorCount,
          prop.clockRate);

  hipStream_t stream;
  HIPCK(hipStreamCreate(&stream));

  // Workspaces, allocated BEFORE any graph capture: a hipMalloc inside a
  // captured stream is illegal, and the first launch happens inside one.
  if (!ensure_scratch((size_t)64 << 20, 200000))
    fprintf(stderr, "# WARNING: split-K workspace unavailable, K will not be split\n");

  // 64 MB read-flush buffer + sink
  const size_t kFlushBytes = 64ull << 20;
  uint4* flush = nullptr;
  HIPCK(hipMalloc(&flush, kFlushBytes));
  float* sink = nullptr;
  HIPCK(hipMalloc(&sink, sizeof(float)));
  HIPCK(hipMemset(flush, 1, kFlushBytes));
  GraphTimer gt;
  gt.init(stream, flush, kFlushBytes / sizeof(uint4), sink);

  // sample budget: enough pairs to catch any layout/permutation error, but
  // never more than the cell actually has outputs
  int sample_cap = 4000;

  if (mode == "--selftest") {
    int fails = 0;
    printf("CSV,shape,M,K,n,path,lpr,mt,samples,max_abs,rel_of_maxy,mean_abs,cosine,verdict\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16 *dx, *dw, *dy;
      HIPCK(hipMalloc(&dx, (size_t)64 * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dy, (size_t)64 * sh.M * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      fill_dev(dx, (size_t)64 * sh.K);
      std::vector<bfu16> hx((size_t)64 * sh.K, 0), hy((size_t)64 * sh.M, 0);
      HIPCK(hipMemcpy(hx.data(), dx, (size_t)64 * sh.K * sizeof(bfu16),
                      hipMemcpyDeviceToHost));
      std::vector<bfu16> hw((size_t)sh.M * sh.K);
      HIPCK(hipMemcpy(hw.data(), dw, (size_t)sh.M * sh.K * sizeof(bfu16),
                      hipMemcpyDeviceToHost));
      for (int n : ns) {
        if (n > 64) continue;
        // path N covers n <= 32 and whole 16-element k steps; anything else
        // falls back, so a cell it cannot take is skipped rather than
        // mislabelled.
        if (path == 3 && (n > 32 || (sh.K & 15))) continue;
        int use_lpr = lpr > 0 ? lpr : pick_lpr(sh.M, sh.K);
        int use_mt = mt > 0 ? mt : pick_mt(sh.M, (n + 15) / 16);
        HIPCK(hipMemset(dy, 0, (size_t)n * sh.M * sizeof(bfu16)));
        // Twice, on purpose: split-K publishes partials into a scratch buffer and
        // lets the last workgroup of each row block publish, reset its counter
        // and return, so the buffers are reusable with no per-call memset. The
        // second launch is the only test of that — a counter left standing makes
        // the next call's "last" fire early, which is a wrong answer, not a
        // crash, and every other mode launches a cell once.
        for (int rep = 0; rep < 2; ++rep)
          dense_gemm_bf16_launch(dy, dx, dw, n, sh.M, sh.K, path, lpr, mt,
                                 stream, ksplit, nu);
        HIPCK(hipStreamSynchronize(stream));
        HIPCK(hipGetLastError());
        HIPCK(hipMemcpy(hy.data(), dy, (size_t)n * sh.M * sizeof(bfu16),
                        hipMemcpyDeviceToHost));
        int want = sample_cap;
        if ((long)n * sh.M < want) want = (int)((long)n * sh.M);
        if (want < 16) want = 16;
        Nums r = check_sample(hx.data(), hw.data(), hy.data(), n, sh.M, sh.K,
                              want, (uint32_t)(si * 131 + n));
        double rel = r.max_y > 0 ? r.max_abs / r.max_y : 0.0;
        bool ok = (rel < 6e-3) && (r.cosine > 0.9999) && (r.max_abs < 1e-2 * (r.max_y + 1e-30));
        if (!ok) fails++;
        // With the fault injection on, say which plan the cell actually ran: a
        // passing cell proves nothing if the switch did not take, and every plan
        // in the table that uses split-K must show nks = 1 here.
        if (g_dbg_no_scratch)
          fprintf(stderr, "# no-scratch %s n=%d plan mt=%d u=%d nks=%d gm=%d\n",
                  sh.name, n, g_last_nmt, g_last_nu, g_last_nks, g_last_ngm);
        printf("CSV,%s,%d,%d,%d,%s,%d,%d,%d,%.4e,%.4e,%.4e,%.9f,%s\n", sh.name,
               sh.M, sh.K, n, path_label(path, n), use_lpr, use_mt, r.samples,
               r.max_abs, rel, r.mean_abs, r.cosine, ok ? "PASS" : "FAIL");
        fflush(stdout);
      }
      hipFree(dx); hipFree(dw); hipFree(dy);
    }
    printf("# selftest: %d FAIL\n", fails);
    return fails ? 2 : 0;
  }

  if (mode == "--bw") {
    // MLP probe: pure streaming read of a 64 MB buffer with G workgroups. This
    // is the number the whole design rests on: aggregate GB/s is outstanding
    // bytes / latency, so it scales with workgroups until HBM saturates.
    printf("CSV,g,threads,us,gbs\n");
    const size_t n4 = kFlushBytes / sizeof(uint4);
    for (int g : {1, 2, 4, 8, 13, 26, 52, 104, 208, 416, 832}) {
      Bench b = gt.time([&](hipStream_t s) {
        flush_read_kernel<<<g, 256, 0, s>>>(flush, n4, sink);
      }, (double)kFlushBytes, 16);
      printf("CSV,%d,%d,%.3f,%.1f\n", g, 256, b.us, b.gbs);
      fflush(stdout);
    }
    return 0;
  }

  if (mode == "--grid") {
    // weight GB/s vs workgroup count, at fixed LPR: separates "few CUs" from
    // "per-CU bandwidth" in the shape's own numbers.
    printf("CSV,shape,M,K,lpr,g,us,gbs\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16 *dx, *dw, *dy;
      HIPCK(hipMalloc(&dx, (size_t)64 * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dy, (size_t)64 * sh.M * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      fill_dev(dx, (size_t)64 * sh.K);
      double bytes = (double)sh.M * sh.K * 2.0;
      for (int l : {1, 2, 4, 8, 32, 64}) {
        int g = (int)(((long)sh.M * l + 255) / 256);
        Bench b = gt.time([&](hipStream_t s) {
          dense_gemm_bf16_launch(dy, dx, dw, 8, sh.M, sh.K, 1, l, 0, s, ksplit, nu);
        }, bytes, 32);
        printf("CSV,%s,%d,%d,%d,%d,%.3f,%.1f\n", sh.name, sh.M, sh.K, l, g, b.us, b.gbs);
        fflush(stdout);
      }
      hipFree(dw); hipFree(dx); hipFree(dy);
    }
    return 0;
  }

  if (mode == "--tune") {
    // Every instantiated config on every cell: LPR x split-K for path V, row
    // tiles for path M. This is what turns the design decision into a
    // measurement instead of an argument.
    printf("CSV,shape,M,K,n,path,lpr,ksplit,mt,us,gbs\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16 *dx, *dw, *dy;
      HIPCK(hipMalloc(&dx, (size_t)64 * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dy, (size_t)64 * sh.M * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      fill_dev(dx, (size_t)64 * sh.K);
      double bytes = (double)sh.M * sh.K * 2.0;
      for (int nn : ns) {
        if (nn > 64) continue;
        if (nn <= 8) {
          for (int l : {1, 2, 4, 8}) {
            for (int kk : {1, 2, 4, 8, 16, 32}) {
              g_last_ksplit = 0;
              Bench b = gt.time([&](hipStream_t ss) {
                dense_gemm_bf16_launch(dy, dx, dw, nn, sh.M, sh.K, 1, l, 0, ss, kk, nu);
              }, bytes, 24);
              printf("CSV,%s,%d,%d,%d,V,%d,%d,0,%.3f,%.1f\n", sh.name, sh.M, sh.K,
                     nn, l, g_last_ksplit, b.us, b.gbs);
              fflush(stdout);
            }
          }
        }
        for (int mtv : {1, 2, 4}) {
          Bench b = gt.time([&](hipStream_t ss) {
            dense_gemm_bf16_launch(dy, dx, dw, nn, sh.M, sh.K, 2, 0, mtv, ss, 0, nu);
          }, bytes, 24);
          printf("CSV,%s,%d,%d,%d,M,0,1,%d,%.3f,%.1f\n", sh.name, sh.M, sh.K, nn,
                 mtv, b.us, b.gbs);
          fflush(stdout);
        }
      }
      hipFree(dw); hipFree(dx); hipFree(dy);
    }
    return 0;
  }

  if (mode == "--probe-a") {
    // What the MFMA weight layout costs, in GB/s of weight read, with no
    // arithmetic in the way. Compare the best cell here against --bw's 1426
    // GB/s (coalesced 16 B per lane, 208 workgroups) and against the same
    // shape's path-N number: it separates "the operand layout is the wall"
    // from "the kernel around it is".
    printf("CSV,shape,M,K,u,nks,kcw,gm,grid,us,gbs\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16* dw = nullptr;
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      const double bytes = (double)sh.M * sh.K * 2.0;
      const int gm = (sh.M + 15) / 16;
      for (int uv : {1, 2, 4, 8}) {
        for (int kv : {1, 2, 4, 8, 16, 32}) {
          const int kcw = n_ceil16((sh.K + 4 * kv - 1) / (4 * kv));
          if (kcw / 16 < uv) continue;
          if ((long)gm * kv > 4096) continue;
          const dim3 g(gm, kv);
#define DG_PROBE(UV)                                                         \
  probe_a_kernel<UV><<<g, 256, 0, s>>>(dw, sink, sh.M, sh.K, kcw)
          Bench b = gt.time(
              [&](hipStream_t s) {
                if (uv == 1) DG_PROBE(1);
                else if (uv == 2) DG_PROBE(2);
                else if (uv == 4) DG_PROBE(4);
                else DG_PROBE(8);
              },
              bytes, 32);
#undef DG_PROBE
          printf("CSV,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.1f\n", sh.name, sh.M, sh.K,
                 uv, kv, kcw, gm, gm * kv, b.us, b.gbs);
          fflush(stdout);
        }
      }
      hipFree(dw);
    }
    return 0;
  }

  if (mode == "--tune-n") {
    // The path-N plan space, measured instead of argued: MT x burst depth x
    // split-K. This is what replaces plan_n()'s model wherever the model is
    // wrong, and it is what the report's "what the planner picks" table cites.
    printf("CSV,shape,M,K,n,mt,u,nks,kcw,gm,grid,us,gbs\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16 *dx, *dw, *dy;
      HIPCK(hipMalloc(&dx, (size_t)64 * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dy, (size_t)64 * sh.M * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      fill_dev(dx, (size_t)64 * sh.K);
      double bytes = (double)sh.M * sh.K * 2.0;
      for (int nn : ns) {
        if (nn > 32) continue;
        for (int mtv : {1, 2, 4}) {
          for (int uv : {2, 4, 8}) {
            for (int kv : {1, 2, 4, 8, 16, 32}) {
              const int kcw = n_ceil16((sh.K + 4 * kv - 1) / (4 * kv));
              if (kcw / 16 < 2 * uv) continue;
              const int gm = (sh.M + 16 * mtv - 1) / (16 * mtv);
              if ((long)gm * kv > 4096) continue;
              g_last_nks = 0;
              Bench b = gt.time([&](hipStream_t ss) {
                dense_gemm_bf16_launch(dy, dx, dw, nn, sh.M, sh.K, 3, 0, mtv, ss,
                                       kv, uv);
              }, bytes, 24);
              if (g_last_nks == 0) continue;   // plan_n overrode the request
              printf("CSV,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.1f\n", sh.name,
                     sh.M, sh.K, nn, g_last_nmt, g_last_nu, g_last_nks, kcw, gm,
                     gm * g_last_nks, b.us, b.gbs);
              fflush(stdout);
            }
          }
        }
      }
      hipFree(dw); hipFree(dx); hipFree(dy);
    }
    return 0;
  }

  if (mode == "--kernels") {
    // Static budget of every path-N instantiation: registers decide how many
    // workgroups fit on a CU (65 536 VGPRs / (64 lanes * N waves)), and LDS
    // decides it again at 64 kB. Two workgroups per CU is the difference
    // between one wave per SIMD (every latency exposed) and two.
    printf("CSV,kernel,mt,nt,u,regs,lds_bytes,lds_per_cu\n");
    hipFuncAttributes a{};
#define DG_ATTR(MTV, NTV, UV)                                                 \
  do {                                                                        \
    if (hipFuncGetAttributes(&a, (const void*)&dense_gemm_n_kernel<MTV, NTV, UV>) \
        == hipSuccess)                                                        \
      printf("CSV,N,%d,%d,%d,%d,%d,%d\n", MTV, NTV, UV, a.numRegs,             \
             (int)a.sharedSizeBytes, (int)(65536 / (a.sharedSizeBytes ? a.sharedSizeBytes : 1))); \
  } while (0)
    DG_ATTR(1, 1, 2); DG_ATTR(1, 1, 4); DG_ATTR(1, 1, 8);
    DG_ATTR(2, 1, 2); DG_ATTR(2, 1, 4); DG_ATTR(2, 1, 8);
    DG_ATTR(4, 1, 2); DG_ATTR(4, 1, 4); DG_ATTR(4, 1, 8);
    DG_ATTR(1, 2, 4); DG_ATTR(2, 2, 4); DG_ATTR(4, 2, 4);
#undef DG_ATTR
    return 0;
  }

  if (mode == "--dump") {
    if (dump_shape < 0) { fprintf(stderr, "--dump needs --dump-shape\n"); return 1; }
    const Shape& sh = kShapes[dump_shape];
    const int n = dump_n;
    bfu16 *dx, *dw, *dy;
    HIPCK(hipMalloc(&dx, (size_t)n * sh.K * sizeof(bfu16)));
    HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
    HIPCK(hipMalloc(&dy, (size_t)n * sh.M * sizeof(bfu16)));
    fill_dev(dw, (size_t)sh.M * sh.K);
    fill_dev(dx, (size_t)n * sh.K);
    HIPCK(hipMemset(dy, 0, (size_t)n * sh.M * sizeof(bfu16)));
    dense_gemm_bf16_launch(dy, dx, dw, n, sh.M, sh.K, path, lpr, mt, stream, ksplit, nu);
    HIPCK(hipStreamSynchronize(stream));
    auto save = [&](const char* what, bfu16* d, size_t cnt) {
      std::vector<bfu16> h(cnt);
      HIPCK(hipMemcpy(h.data(), d, cnt * sizeof(bfu16), hipMemcpyDeviceToHost));
      char fn[512];
      snprintf(fn, sizeof(fn), "%s/%s.%s.u16", dump_dir.c_str(), dump_prefix.c_str(), what);
      FILE* f = fopen(fn, "wb");
      if (!f) { fprintf(stderr, "cannot open %s\n", fn); exit(1); }
      fwrite(h.data(), sizeof(bfu16), cnt, f);
      fclose(f);
    };
    save("x", dx, (size_t)n * sh.K);
    save("w", dw, (size_t)sh.M * sh.K);
    save("y", dy, (size_t)n * sh.M);
    char fn[512];
    snprintf(fn, sizeof(fn), "%s/%s.meta", dump_dir.c_str(), dump_prefix.c_str());
    FILE* f = fopen(fn, "w");
    // the plan this cell actually took: MT and split-K for path N, LPR and
    // split-K for path V, MT for path M — the meta is what the fp64 check and
    // a later reader see, so it must not report a planner's output instead
    const int m1 = (path_label(path, n)[0] == 'N') ? g_last_nmt
                   : (path_label(path, n)[0] == 'V') ? g_last_lpr
                                                     : pick_mt(sh.M, (n + 15) / 16);
    const int m2 = (path_label(path, n)[0] == 'N') ? g_last_nks : g_last_ksplit;
    fprintf(f, "{\"name\":\"%s\",\"M\":%d,\"K\":%d,\"n\":%d,\"path\":\"%s\",\"lpr\":%d,\"mt\":%d}\n",
            sh.name, sh.M, sh.K, n, path_label(path, n), m1, m2);
    fclose(f);
    printf("dumped %s/%s.{x,w,y}.u16 + .meta\n", dump_dir.c_str(), dump_prefix.c_str());
    return 0;
  }

  if (mode == "--bench" || mode == "--bench-bl") {
    const bool use_bl = (mode == "--bench-bl");
#ifdef DG_HAVE_HIPBLASLT
    BlasArm blas;
    if (use_bl) { blas.init(); if (!blas.ok) { fprintf(stderr, "hipBLASLt unavailable\n"); return 1; } }
#else
    if (use_bl) { fprintf(stderr, "built without DG_HAVE_HIPBLASLT\n"); return 1; }
#endif
    printf("CSV,shape,M,K,n,path,lpr,mt,reps,us,gbs,per_step_us\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      bfu16 *dx, *dw, *dy;
      HIPCK(hipMalloc(&dx, (size_t)64 * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dw, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dy, (size_t)64 * sh.M * sizeof(bfu16)));
      fill_dev(dw, (size_t)sh.M * sh.K);
      fill_dev(dx, (size_t)64 * sh.K);
      double bytes = (double)sh.M * sh.K * 2.0;
      for (int n : ns) {
        if (n > 64) continue;
        if (!use_bl && path == 3 && (n > 32 || (sh.K & 15))) continue;
        int use_lpr = lpr > 0 ? lpr : pick_lpr(sh.M, sh.K);
        int use_mt = mt > 0 ? mt : pick_mt(sh.M, (n + 15) / 16);
#ifdef DG_HAVE_HIPBLASLT
        if (use_bl) blas.prepare(n, sh.M, sh.K);
#endif
        Bench b = gt.time([&](hipStream_t s) {
#ifdef DG_HAVE_HIPBLASLT
          if (use_bl) blas.launch(dy, dx, dw, n, sh.M, sh.K, s);
          else
#endif
            dense_gemm_bf16_launch(dy, dx, dw, n, sh.M, sh.K, path, lpr, mt, s, ksplit, nu);
        }, bytes, reps);
        double per_step = b.us * (double)sh.per_step;
        const char* pth = use_bl ? "BLAS" : path_label(path, n);
        // For path N the two config columns carry (MT, split-K) rather than
        // (LPR, split-K); the authoritative plan is the stderr line below.
        int pl = use_bl ? 0 : ((path == 3) ? g_last_nmt
                                          : (n <= 8 ? g_last_lpr : use_lpr));
        int pk = use_bl ? 0 : ((path == 3) ? g_last_nks
                                          : (n <= 8 ? g_last_ksplit : 0));
        if (!use_bl && path == 3)
          fprintf(stderr,
                  "# path N plan %s n=%d mt=%d nt=%d u=%d nks=%d kcw=%d gm=%d "
                  "grid=%d\n",
                  sh.name, n, g_last_nmt, (n <= 16) ? 1 : 2, g_last_nu,
                  g_last_nks, plan_n(sh.M, sh.K, n, mt, nu, ksplit).kcw,
                  g_last_ngm, g_last_ngm * g_last_nks);
        printf("CSV,%s,%d,%d,%d,%s,%d,%d,%d,%.3f,%.1f,%.1f\n", sh.name, sh.M, sh.K,
               n, pth, pl, pk, b.reps, b.us, b.gbs, per_step);
        fflush(stdout);
      }
      hipFree(dx); hipFree(dw); hipFree(dy);
    }
    return 0;
  }

  usage(argv[0]);
  return 1;
}
