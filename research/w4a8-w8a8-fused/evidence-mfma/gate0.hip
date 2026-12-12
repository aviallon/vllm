// SPDX-License-Identifier: Apache-2.0
//
// PHASE 0 GO/NO-GO for the W8A8-fused campaign — one question, measured:
//
//   if the int8 activation arrived for FREE, would the int8 MAC kernel beat
//   path N (bf16) at the decode band (n = 1..8), family by family?
//
// Each path is the SAME kernel (path N's grid, plan space, burst pipeline,
// cross-wave LDS reduction and split-K protocol) with exactly one thing changed,
// so a difference between two arms is the thing that changed and nothing else:
//
//   N  bf16 weight,   bf16 activation, f32 MFMA ....... production (path N)
//   I  int8 weight -> bf16 in-register, bf16 act, f32 MFMA   (W8A16, path I's
//      arithmetic on path N's read scheme: isolates the dequant term at half
//      the bytes. The served path I used path L's LDS staging, which measured
//      15 % slower on its own, so it is not the reference here.)
//   Q  int8 weight,   int8 activation, int8 MFMA ...... W8A8-fused (path Q)
//
// The activation is PRE-QUANTISED and read outside the timed region: that is the
// premise of the gate, not a cheat. A separate quantisation launch costs ~8 us
// and the step has 428 dense calls, so 3.4 ms of launches would cancel the
// ~3.3 ms the bytes are worth. Path Q's whole claim is that the producer writes
// the int8 and the scale in a store it already makes.
//
// N, I and Q compute the SAME product here, exactly: x and w are int8 codes
// (uniform in [-127, 127]) and the scales are powers of two, so every code and
// every dequantised weight is exact in bf16. `--qcheck` therefore has an exact
// int64 reference and can hold each arm to bf16 rounding alone — a wrong MFMA
// operand mapping or a lost scale would be an error of order 1, not of order
// 1e-3. The timing does not depend on the values: an int8 MFMA reads every
// weight byte once whatever it holds.
//
// Protocol B (the campaign's): capture [flush ; call] x R, replay, subtract
// [flush] x R, 5 shots, best. 8 GB/s figures are weight bytes only, as the
// campaign reports them.

#define main dense_gemm_bf16_standalone_main
#include "dense_gemm_bf16_gfx90a_kernel.hip"
#undef main

// ---------------------------------------------------------------------------
// shared fragments
// ---------------------------------------------------------------------------
typedef int i4e __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ int ld_i8x4(const void* p) {
  return *(const int*)p;
}

// Four int8 -> four bf16. Exact: |code| <= 127 is an integer that bf16 carries
// with its 8 mantissa bits (path I's conversion, verbatim).
static __device__ __forceinline__ s4e i8x4_to_bf16(unsigned q) {
  s4e a;
  a[0] = f2bf((float)(int)(int8_t)(q & 0xFFu));
  a[1] = f2bf((float)(int)(int8_t)((q >> 8) & 0xFFu));
  a[2] = f2bf((float)(int)(int8_t)((q >> 16) & 0xFFu));
  a[3] = f2bf((float)(int)(int8_t)((q >> 24) & 0xFFu));
  return a;
}

// ===========================================================================
// PATH I — int8 weight, bf16 activation, bf16 MFMA. Path N's kernel, with the
// weight read as bytes and converted per fragment; the per-row scale lands on
// the accumulator at the store (it is a constant of the output element).
// ===========================================================================
template <int MT, int NT, int U>
__global__ void __launch_bounds__(256) dense_gemm_w8a16_kernel(
    const bfu16* __restrict__ X, const int8_t* __restrict__ WQ,
    const float* __restrict__ WSC, bfu16* __restrict__ Y,
    float* __restrict__ scratch, unsigned* __restrict__ cnt, int M, int K,
    int NTOK, int KCW) {
  __shared__ __align__(16) float red[4][16 * NT][16 + 4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;
  const int kq = lane >> 4;
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;
  const int nks = gridDim.y;
  const int m0 = rb * 16 * MT;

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

  const int8_t* __restrict__ wrow[MT];
  const bfu16* __restrict__ xrow[NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = m0 + 16 * mt + mrow;
    if (r > M - 1) r = M - 1;
    wrow[mt] = WQ + (size_t)r * K + 4 * kq;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = X + (size_t)t * K + 4 * kq;
  }

  auto load_burst = [&](s4e (&A)[U][MT], s4e (&B)[U][NT], int s0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        A[u][mt] =
            i8x4_to_bf16((unsigned)ld_i8x4(wrow[mt] + (klo + (s0 + u) * 16)));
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
  }
  for (int s = nburst * U; s < nsteps; ++s) {
    s4e pb[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      pb[nt] = *(const s4e*)(xrow[nt] + (klo + s * 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const s4e a = i8x4_to_bf16((unsigned)ld_i8x4(wrow[mt] + (klo + s * 16)));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            a, pb[nt], d[mt][nt], 0, 0, 0);
    }
  }

  constexpr int RWG = 16 * MT;
  constexpr int NOUT_T = 16 * NT * 16;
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
      if (r >= M) continue;
      const float v = (red[0][t_loc][m_loc] + red[1][t_loc][m_loc] +
                       red[2][t_loc][m_loc] + red[3][t_loc][m_loc]) *
                      WSC[r];
      if (nks == 1) {
        if (t_loc < NTOK) Y[(size_t)t_loc * M + r] = f2bf(v);
      } else if (t_loc < NTOK) {
        scratch[((size_t)(rb * nks + ks) * NTOK + t_loc) * RWG + 16 * mt + m_loc] =
            v;
      }
    }
    __syncthreads();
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
    const int t_loc = o / RWG;
    const int m_loc = o - t_loc * RWG;
    const int r = m0 + m_loc;
    if (r >= M) continue;
    const float* src = scratch + ((size_t)(rb * nks) * NTOK + t_loc) * RWG + m_loc;
    float sum = 0.f;
    for (int q = 0; q < nks; ++q) sum += src[(size_t)q * NTOK * RWG];
    Y[(size_t)t_loc * M + r] = f2bf(sum);
  }
  if (tid == 0) cnt[rb] = 0;
}

// ===========================================================================
// PATH Q — int8 weight AND int8 activation through v_mfma_i32_16x16x16i8.
//
// The integer product is exact (the worst full-K sum here is 127*127*8192 =
// 1.3e8, and a four-way split's per-wave partial reaches 3.3e7, both inside
// int32), and the split-K partials are summed as integers too, so the ONLY
// rounding in this path is the one at the store. Scales land there, once per
// output element: the two constants of that element, so the k-loop pays for
// neither.
//
// Lane fragments are 4 bytes where path N's are 8 and cover the SAME four
// k-elements at the same offsets, so the operand mapping is path N's — which is
// what `--qcheck` is here to prove rather than argue.
// ===========================================================================
template <int MT, int NT, int U>
__global__ void __launch_bounds__(256) dense_gemm_w8a8_kernel(
    const int8_t* __restrict__ XQ, const float* __restrict__ XSC,
    const int8_t* __restrict__ WQ, const float* __restrict__ WSC,
    bfu16* __restrict__ Y, int* __restrict__ scratch,
    unsigned* __restrict__ cnt, int M, int K, int NTOK, int KCW) {
  __shared__ __align__(16) int red[4][16 * NT][16 + 4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;
  const int kq = lane >> 4;
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;
  const int nks = gridDim.y;
  const int m0 = rb * 16 * MT;

  int klo = (ks * 4 + wave) * KCW;
  int khi = klo + KCW;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  const int nsteps = (khi > klo) ? ((khi - klo) >> 4) : 0;

  i4e d[MT][NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[mt][nt] = i4e{0, 0, 0, 0};

  const int8_t* __restrict__ wrow[MT];
  const int8_t* __restrict__ xrow[NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r = m0 + 16 * mt + mrow;
    if (r > M - 1) r = M - 1;
    wrow[mt] = WQ + (size_t)r * K + 4 * kq;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int t = 16 * nt + mrow;
    if (t > NTOK - 1) t = NTOK - 1;
    xrow[nt] = XQ + (size_t)t * K + 4 * kq;
  }

  auto load_burst = [&](int (&A)[U][MT], int (&B)[U][NT], int s0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        A[u][mt] = ld_i8x4(wrow[mt] + (klo + (s0 + u) * 16));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        B[u][nt] = ld_i8x4(xrow[nt] + (klo + (s0 + u) * 16));
    }
  };
  auto mfma_burst = [&](int (&A)[U][MT], int (&B)[U][NT]) {
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          d[mt][nt] = __builtin_amdgcn_mfma_i32_16x16x16i8(
              A[u][mt], B[u][nt], d[mt][nt], 0, 0, 0);
  };

  const int nburst = nsteps / U;
  if (nburst > 0) {
    int a0[U][MT], b0[U][NT], a1[U][MT], b1[U][NT];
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
  }
  for (int s = nburst * U; s < nsteps; ++s) {
    int pb[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      pb[nt] = ld_i8x4(xrow[nt] + (klo + s * 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int a = ld_i8x4(wrow[mt] + (klo + s * 16));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        d[mt][nt] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, pb[nt], d[mt][nt],
                                                        0, 0, 0);
    }
  }

  constexpr int RWG = 16 * MT;
  constexpr int NOUT_T = 16 * NT * 16;
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      *(int4*)&red[wave][16 * nt + mrow][4 * kq] = make_int4(
          d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3]);
    __syncthreads();
    for (int o = tid; o < NOUT_T; o += 256) {
      const int t_loc = o >> 4;
      const int m_loc = o & 15;
      const int r = m0 + 16 * mt + m_loc;
      if (r >= M) continue;
      const int isum = red[0][t_loc][m_loc] + red[1][t_loc][m_loc] +
                       red[2][t_loc][m_loc] + red[3][t_loc][m_loc];
      if (nks == 1) {
        if (t_loc < NTOK)
          Y[(size_t)t_loc * M + r] = f2bf((float)isum * WSC[r] * XSC[t_loc]);
      } else if (t_loc < NTOK) {
        scratch[((size_t)(rb * nks + ks) * NTOK + t_loc) * RWG + 16 * mt + m_loc] =
            isum;
      }
    }
    __syncthreads();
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
    const int t_loc = o / RWG;
    const int m_loc = o - t_loc * RWG;
    const int r = m0 + m_loc;
    if (r >= M) continue;
    const int* src = scratch + ((size_t)(rb * nks) * NTOK + t_loc) * RWG + m_loc;
    int isum = 0;
    for (int q = 0; q < nks; ++q) isum += src[(size_t)q * NTOK * RWG];
    Y[(size_t)t_loc * M + r] = f2bf((float)isum * WSC[r] * XSC[t_loc]);
  }
  if (tid == 0) cnt[rb] = 0;
}

// ---------------------------------------------------------------------------
// host launchers, path N's plan space and workspace protocol
// ---------------------------------------------------------------------------
static int g0_qmt = 0, g0_qnks = 0, g0_qu = 0;

// Size the split-K region exactly as launch_n does, so an arm never quietly
// demotes where another arm splits.
static bool g0_scratch_for(int gm, int nks, int n, int rwg) {
  if (nks <= 1) return true;
  const size_t bytes = (size_t)gm * nks * (size_t)n * rwg * sizeof(float) + 4096;
  return ensure_scratch(bytes, (size_t)gm + 1);
}

static bool launch_w8a16(const bfu16* X, const int8_t* WQ, const float* WSC,
                         bfu16* Y, int n, int M, int K, int mtv, int uv,
                         int kv, hipStream_t s) {
  NPlan p = make_plan(K, n, mtv, uv, kv);
  const int gm = (M + 16 * p.mt - 1) / (16 * p.mt);
  const int rwg = 16 * p.mt;
  if (p.nks > 1 && !g0_scratch_for(gm, p.nks, n, rwg))
    p = make_plan(K, n, p.mt, p.u, 1);
  float* sc = (p.nks > 1) ? g_scratch : nullptr;
  unsigned* cp = (p.nks > 1) ? g_cnt : nullptr;
  const dim3 g(gm, p.nks);
#define G0_I_ONE(MTV, NTV, UV)                                              \
  dense_gemm_w8a16_kernel<MTV, NTV, UV><<<g, 256, 0, s>>>(                   \
      X, WQ, WSC, Y, sc, cp, M, K, n, p.kcw)
#define G0_I_U(MTV, NTV)                                                    \
  do {                                                                      \
    if (p.u == 2) G0_I_ONE(MTV, NTV, 2);                                     \
    else if (p.u == 8) G0_I_ONE(MTV, NTV, 8);                                \
    else G0_I_ONE(MTV, NTV, 4);                                              \
  } while (0)
#define G0_I_MT(NTV)                                                        \
  do {                                                                      \
    if (p.mt == 1) G0_I_U(1, NTV);                                            \
    else if (p.mt == 2) G0_I_U(2, NTV);                                       \
    else G0_I_U(4, NTV);                                                      \
  } while (0)
  if (p.nt == 1) G0_I_MT(1);
  else G0_I_MT(2);
#undef G0_I_MT
#undef G0_I_U
#undef G0_I_ONE
  return true;
}

static bool launch_w8a8(const int8_t* XQ, const float* XSC, const int8_t* WQ,
                        const float* WSC, bfu16* Y, int n, int M, int K,
                        int mtv, int uv, int kv, hipStream_t s) {
  NPlan p = make_plan(K, n, mtv, uv, kv);
  const int gm = (M + 16 * p.mt - 1) / (16 * p.mt);
  const int rwg = 16 * p.mt;
  if (p.nks > 1 && !g0_scratch_for(gm, p.nks, n, rwg))
    p = make_plan(K, n, p.mt, p.u, 1);
  int* sc = (p.nks > 1) ? reinterpret_cast<int*>(g_scratch) : nullptr;
  unsigned* cp = (p.nks > 1) ? g_cnt : nullptr;
  g0_qmt = p.mt;
  g0_qnks = p.nks;
  g0_qu = p.u;
  const dim3 g(gm, p.nks);
#define G0_Q_ONE(MTV, NTV, UV)                                              \
  dense_gemm_w8a8_kernel<MTV, NTV, UV><<<g, 256, 0, s>>>(                    \
      XQ, XSC, WQ, WSC, Y, sc, cp, M, K, n, p.kcw)
#define G0_Q_U(MTV, NTV)                                                    \
  do {                                                                      \
    if (p.u == 2) G0_Q_ONE(MTV, NTV, 2);                                     \
    else if (p.u == 8) G0_Q_ONE(MTV, NTV, 8);                                \
    else G0_Q_ONE(MTV, NTV, 4);                                              \
  } while (0)
#define G0_Q_MT(NTV)                                                        \
  do {                                                                      \
    if (p.mt == 1) G0_Q_U(1, NTV);                                            \
    else if (p.mt == 2) G0_Q_U(2, NTV);                                       \
    else G0_Q_U(4, NTV);                                                      \
  } while (0)
  if (p.nt == 1) G0_Q_MT(1);
  else G0_Q_MT(2);
#undef G0_Q_MT
#undef G0_Q_U
#undef G0_Q_ONE
  return true;
}

// ---------------------------------------------------------------------------
// host-side operand construction: int8 codes and pow2 scales, so every arm
// computes the same product exactly
// ---------------------------------------------------------------------------
static bfu16 host_f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  return (bfu16)r;
}

struct Operands {
  std::vector<int8_t> wq;   // [M, K]
  std::vector<int8_t> xq;   // [64, K]
  std::vector<float> wsc;   // [M]
  std::vector<float> xsc;   // [64]
  std::vector<bfu16> wb;    // [M, K] exact dequant of wq * wsc
  std::vector<bfu16> xb;    // [64, K] exact bf16 of xq
};

static Operands build_operands(int M, int K, int ncap) {
  Operands o;
  o.wq.resize((size_t)M * K);
  o.wsc.resize(M);
  for (size_t i = 0; i < o.wq.size(); ++i)
    o.wq[i] = (int8_t)((int)(rnd_u32() % 255u) - 127);
  // pow2 per-row scale in [2^-7, 2^0]: keeps q * sc exact in bf16 (so arm N is
  // arm Q's product, bit for bit, up to the store) and costs what a real scale
  // costs — one float read per output row.
  for (int r = 0; r < M; ++r) o.wsc[r] = ldexpf(1.f, -(int)(rnd_u32() % 8u));
  o.xq.resize((size_t)ncap * K);
  o.xsc.resize(ncap);
  for (size_t i = 0; i < o.xq.size(); ++i)
    o.xq[i] = (int8_t)((int)(rnd_u32() % 255u) - 127);
  for (int t = 0; t < ncap; ++t) o.xsc[t] = ldexpf(1.f, -(int)(rnd_u32() % 8u));
  o.wb.resize(o.wq.size());
  for (size_t i = 0; i < o.wq.size(); ++i) {
    const int r = (int)(i / (size_t)K);
    o.wb[i] = host_f2bf((float)o.wq[i] * o.wsc[r]);
  }
  o.xb.resize(o.xq.size());
  for (size_t i = 0; i < o.xq.size(); ++i) o.xb[i] = host_f2bf((float)o.xq[i]);
  return o;
}

// int64 dot product of one (token, row) pair, from the int8 codes
static long long q_ref(const std::vector<int8_t>& xq, const std::vector<int8_t>& wq,
                       int K, int t, int r) {
  long long acc = 0;
  const int8_t* x = xq.data() + (size_t)t * K;
  const int8_t* w = wq.data() + (size_t)r * K;
  for (int k = 0; k < K; ++k) acc += (long long)x[k] * (long long)w[k];
  return acc;
}

// ===========================================================================
// MECHANISM PROBE — what a lane's load width does when the grid is small.
//
// Path Q and path N issue the SAME number of load instructions per k-step
// (four MFMA lanes per 16-element step is the fragment layout, not a choice);
// the int8 load just carries half the bytes. If the kernel is latency-bound
// rather than byte-bound, the two take the SAME time and the width only halves
// how much data a call can move — which is the whole finding of the gate, so it
// is worth pinning at the hardware rather than arguing from the two kernels.
// ===========================================================================
template <int BW>
__global__ void __launch_bounds__(256) width_probe_kernel(
    const int8_t* __restrict__ W, int M, int K, int KCW,
    float* __restrict__ sink) {
  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;
  const int kq = lane >> 4;
  const int rb = blockIdx.x;
  const int ks = blockIdx.y;

  int klo = (ks * 4 + wave) * KCW;
  int khi = klo + KCW;
  if (khi > K) khi = K;
  if (klo > K) klo = K;
  int r = rb * 16 + mrow;
  if (r > M - 1) r = M - 1;
  const int8_t* p = W + (size_t)r * K + 4 * kq;

  uint32_t a = 0;
  for (int s = klo; s < khi; s += 16) {
    a ^= (uint32_t)ld_i8x4(p + s);
    if (BW == 8) a ^= (uint32_t)ld_i8x4(p + s + 4);
  }
  if (a == 0xDEADBEEFu) sink[0] = 1.0f;   // blocks DCE, never taken
}

// ===========================================================================
// MFMA RATE PROBE — is the int8 16x16x16 instruction as cheap as the bf16 one?
//
// Both do 4096 MACs per instruction, and MI210's published int8 and fp16 peaks
// are equal (181), so the campaign assumed the int8 MAC itself is free and only
// the bytes change. That equality is reached by the 32x32x8 int8 variant (8192
// MACs/instr); the 16x16x16 variant is the only one whose fragment layout fits
// this kernel, and if it issues at half rate, then path Q pays MORE arithmetic
// per k-step than path N does — a second, independent reason it cannot win.
//
// Operands live in registers: no memory at all, so the number is the pipe's.
// ===========================================================================
template <int NACC, int I8>
__global__ void __launch_bounds__(256) mfma_rate_kernel(int iters,
                                                        float* __restrict__ sink) {
  const int seed = threadIdx.x & 63;
  if (I8) {
    const int a = 0x01020408 ^ seed;
    const int b = 0x04030201 ^ seed;
    i4e d[NACC];
#pragma unroll
    for (int n = 0; n < NACC; ++n) d[n] = i4e{0, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int n = 0; n < NACC; ++n)
        d[n] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, d[n], 0, 0, 0);
    }
    int s = 0;
#pragma unroll
    for (int n = 0; n < NACC; ++n) s ^= d[n][0] ^ d[n][3];
    if (s == 0x7FFFFFFF) sink[0] = 1.0f;   // blocks DCE, never taken
  } else {
    const unsigned ua = 0x3f803f80u ^ (unsigned)seed;
    const unsigned ub = 0x3f003f00u ^ (unsigned)seed;
    s4e a, b;
    memcpy(&a, &ua, 4);
    memcpy(&b, &ub, 4);
    f4e d[NACC];
#pragma unroll
    for (int n = 0; n < NACC; ++n) {
      d[n][0] = 0.f; d[n][1] = 0.f; d[n][2] = 0.f; d[n][3] = 0.f;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int n = 0; n < NACC; ++n)
        d[n] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, d[n], 0, 0, 0);
    }
    float s = 0.f;
#pragma unroll
    for (int n = 0; n < NACC; ++n) s += d[n][0] + d[n][3];
    if (s == 1e30f) sink[0] = s;   // blocks DCE, never taken
  }
}

// ---------------------------------------------------------------------------
// the sweep
// ---------------------------------------------------------------------------
struct Cell {
  double us;
  int mt, u, nks, kcw, gm, grid;
};

struct Arm {
  const char* tag;
  double us;
  int mt, u, nks;
  double bytes;   // weight bytes read by a call
};

static void usage_g0(const char* p) {
  fprintf(stderr,
          "usage: %s --gate0|--qcheck [options]\n"
          "  --gate0   plan sweep of the three arms, CSV + per-(shape,n) best\n"
          "  --qcheck  exact int64 reference check of arms N, I and Q\n"
          "  --kernels0  VGPR/LDS of every new instantiation, side by side\n"
          "options:\n"
          "  --n LIST        tokens (default 1..8)\n"
          "  --shapes LIST   shape indices or 'all' (default all)\n"
          "  --nks LIST      split-K values to sweep (default 1,2,4,8)\n",
          p);
}

int main(int argc, char** argv) {
  std::vector<int> ns, shapes, nks_list = {1, 2, 4, 8};
  std::string mode;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    auto ints = [&](const std::string& s) {
      std::vector<int> v;
      size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        v.push_back(atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
      }
      return v;
    };
    if (a == "--gate0" || a == "--qcheck" || a == "--kernels0" ||
        a == "--stepwidth" || a == "--mfma-rate")
      mode = a;
    else if (a == "--n") ns = ints(next());
    else if (a == "--shapes") {
      std::string s = next();
      if (s != "all") shapes = ints(s);
    } else if (a == "--nks") nks_list = ints(next());
    else {
      fprintf(stderr, "unknown option %s\n", a.c_str());
      usage_g0(argv[0]);
      return 1;
    }
  }
  if (mode.empty()) {
    usage_g0(argv[0]);
    return 1;
  }
  if (ns.empty())
    for (int i = 1; i <= 8; ++i) ns.push_back(i);
  if (shapes.empty())
    for (int i = 0; i < kNumShapes; ++i) shapes.push_back(i);

  int dev = 0;
  HIPCK(hipGetDevice(&dev));
  hipDeviceProp_t prop{};
  HIPCK(hipGetDeviceProperties(&prop, dev));
  fprintf(stderr, "# device: %s (%d CUs, %d MHz)\n", prop.name,
          prop.multiProcessorCount, prop.clockRate / 1000);

  hipStream_t stream;
  HIPCK(hipStreamCreate(&stream));
  if (!ensure_scratch((size_t)64 << 20, 200000))
    fprintf(stderr, "# WARNING: split-K workspace unavailable\n");

  const size_t kFlushBytes = 64ull << 20;
  uint4* flush = nullptr;
  HIPCK(hipMalloc(&flush, kFlushBytes));
  float* sink = nullptr;
  HIPCK(hipMalloc(&sink, sizeof(float)));
  HIPCK(hipMemset(flush, 1, kFlushBytes));
  GraphTimer gt;
  gt.init(stream, flush, kFlushBytes / sizeof(uint4), sink);

  const int kNCap = 64;

  // -------------------------------------------------------------------------
  if (mode == "--kernels0") {
    // Registers decide how many workgroups fit on a CU and LDS decides it again
    // at 64 kB; two workgroups per CU is the difference between two waves per
    // SIMD and every latency exposed. Printed for the three arms so a timing
    // difference has a budget to be attributed to.
    printf("CSV,kernel,mt,nt,u,regs,lds_bytes,groups_per_cu\n");
    hipFuncAttributes a{};
#define G0_ATTR(TAG, FN, MTV, NTV, UV)                                       \
  do {                                                                       \
    if (hipFuncGetAttributes(&a, (const void*)&FN<MTV, NTV, UV>) ==           \
        hipSuccess)                                                          \
      printf("CSV,%s,%d,%d,%d,%d,%d,%d\n", TAG, MTV, NTV, UV, a.numRegs,       \
             (int)a.sharedSizeBytes,                                          \
             (int)(65536 / (a.sharedSizeBytes ? a.sharedSizeBytes : 1)));      \
  } while (0)
    G0_ATTR("I", dense_gemm_w8a16_kernel, 1, 1, 4);
    G0_ATTR("I", dense_gemm_w8a16_kernel, 2, 1, 4);
    G0_ATTR("I", dense_gemm_w8a16_kernel, 4, 1, 4);
    G0_ATTR("Q", dense_gemm_w8a8_kernel, 1, 1, 4);
    G0_ATTR("Q", dense_gemm_w8a8_kernel, 2, 1, 4);
    G0_ATTR("Q", dense_gemm_w8a8_kernel, 4, 1, 4);
    G0_ATTR("Q", dense_gemm_w8a8_kernel, 1, 1, 8);
    G0_ATTR("Q", dense_gemm_w8a8_kernel, 4, 1, 8);
#undef G0_ATTR
    return 0;
  }

  // -------------------------------------------------------------------------
  if (mode == "--mfma-rate") {
    // Same instruction count, same grid, same accumulators; only the pipe
    // differs. MACs = workgroups x 4 waves x iters x NACC x 4096.
    const int iters = 2048, nacc = 8;
    printf("CSV,dtype,macs_per_instr,nacc,iters,grid,us,tmacs,flops_T_s\n");
    for (int gw : {64, 416}) {
      for (int i8 : {0, 1}) {
        const double macs = (double)gw * 4.0 * iters * nacc * 4096.0;
        const dim3 g(gw);
        Bench b = gt.time(
            [&](hipStream_t s) {
              if (i8)
                mfma_rate_kernel<8, 1><<<g, 256, 0, s>>>(iters, sink);
              else
                mfma_rate_kernel<8, 0><<<g, 256, 0, s>>>(iters, sink);
            },
            macs, 16);
        printf("CSV,%s,4096,%d,%d,%d,%.3f,%.1f,%.1f\n", i8 ? "int8" : "bf16",
               nacc, iters, gw, b.us, macs / b.us / 1e6,
               2.0 * macs / b.us / 1e6);
        fflush(stdout);
      }
    }
    return 0;
  }

  // -------------------------------------------------------------------------
  if (mode == "--stepwidth") {
    printf("CSV,name,M,K,nks,gm,grid,steps_per_wave,width_B,us,gbs\n");
    struct P { const char* name; int M, K; };
    const P ps[] = {{"hc.inject", 272, 8192},
                    {"qsa.qkv_proj", 4608, 2048},
                    {"lm_head", 124160, 2048}};
    for (const P& sp : ps) {
      int8_t* w = nullptr;
      HIPCK(hipMalloc(&w, (size_t)sp.M * sp.K));
      HIPCK(hipMemset(w, 3, (size_t)sp.M * sp.K));
      const int gm = (sp.M + 15) / 16;
      for (int nks : {1, 4}) {
        if ((long long)gm * nks > 4096) continue;
        const int kcw = n_ceil16((sp.K + 4 * nks - 1) / (4 * nks));
        const int steps = kcw / 16;
        const dim3 g(gm, nks);
        for (int bw : {8, 4}) {
          const double bytes = (double)g.x * g.y * 256.0 * bw * steps;
          Bench b = gt.time(
              [&](hipStream_t s) {
                if (bw == 8)
                  width_probe_kernel<8><<<g, 256, 0, s>>>(w, sp.M, sp.K, kcw,
                                                          sink);
                else
                  width_probe_kernel<4><<<g, 256, 0, s>>>(w, sp.M, sp.K, kcw,
                                                          sink);
              },
              bytes, 24);
          // gbs here is bytes MOVED per microsecond, computed by the timer from
          // `bytes`; the width is the only variable between the two rows.
          printf("CSV,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.1f\n", sp.name, sp.M, sp.K,
                 nks, gm, gm * nks, steps, bw, b.us, b.gbs);
          fflush(stdout);
        }
      }
      hipFree(w);
    }
    return 0;
  }

  // -------------------------------------------------------------------------
  if (mode == "--qcheck") {
    // Every arm must reproduce the exact int64 product to bf16 rounding.
    printf("CSV,shape,M,K,n,arm,mt,u,nks,samples,max_rel,cosine,verdict\n");
    int fails = 0;
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      if (sh.M > 124160) continue;
      Operands o = build_operands(sh.M, sh.K, kNCap);
      bfu16 *dxb, *dwbi, *dy;
      int8_t *dxq, *dwq;
      float *dws, *dxs;
      HIPCK(hipMalloc(&dxb, (size_t)kNCap * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dwbi, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dxq, (size_t)kNCap * sh.K));
      HIPCK(hipMalloc(&dwq, (size_t)sh.M * sh.K));
      HIPCK(hipMalloc(&dws, (size_t)sh.M * sizeof(float)));
      HIPCK(hipMalloc(&dxs, (size_t)kNCap * sizeof(float)));
      HIPCK(hipMalloc(&dy, (size_t)kNCap * sh.M * sizeof(bfu16)));
      HIPCK(hipMemcpy(dxb, o.xb.data(), o.xb.size() * sizeof(bfu16),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dwbi, o.wb.data(), o.wb.size() * sizeof(bfu16),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dxq, o.xq.data(), o.xq.size(), hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dwq, o.wq.data(), o.wq.size(), hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dws, o.wsc.data(), o.wsc.size() * sizeof(float),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dxs, o.xsc.data(), o.xsc.size() * sizeof(float),
                      hipMemcpyHostToDevice));

      for (int n : ns) {
        for (int kv : {1, 4}) {
          for (int arm = 0; arm < 3; ++arm) {
            HIPCK(hipMemset(dy, 0, (size_t)n * sh.M * sizeof(bfu16)));
            if (arm == 0)
              dense_gemm_bf16_launch(dy, dxb, dwbi, n, sh.M, sh.K, 3, 0, 2,
                                     stream, kv, 4);
            else if (arm == 1)
              launch_w8a16(dxb, dwq, dws, dy, n, sh.M, sh.K, 2, 4, kv, stream);
            else
              launch_w8a8(dxq, dxs, dwq, dws, dy, n, sh.M, sh.K, 2, 4, kv,
                          stream);
            HIPCK(hipStreamSynchronize(stream));
            std::vector<bfu16> hy((size_t)n * sh.M);
            HIPCK(hipMemcpy(hy.data(), dy, hy.size() * sizeof(bfu16),
                            hipMemcpyDeviceToHost));

            // sample (token, row) pairs, spread over the matrix
            double max_rel = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            int samples = 0;
            for (int t = 0; t < n; ++t) {
              for (int r = 0; r < sh.M; r += (sh.M > 512 ? sh.M / 97 : 1)) {
                // The reference mirrors what each arm READS, and the arms do not
                // read the same operands: N and I take x as bf16 codes, so their
                // product carries the weight scale only; Q takes x as int8 plus
                // its per-token scale and folds that one in as well. A reference
                // that folded xsc into all three was wrong for N and I (and it
                // read as 127x at n = 8, the largest 1/xsc).
                const double ref =
                    (double)q_ref(o.xq, o.wq, sh.K, t, r) * (double)o.wsc[r] *
                    ((arm == 2) ? (double)o.xsc[t] : 1.0);
                const double got = (double)bf2f_host(hy[(size_t)t * sh.M + r]);
                const double den = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
                const double rel = fabs(got - ref) / den;
                if (rel > max_rel) max_rel = rel;
                dot += got * ref;
                na += got * got;
                nb += ref * ref;
                ++samples;
              }
            }
            const double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
            const char* verdict = (max_rel < 0.01 && cos > 0.9999) ? "PASS" : "FAIL";
            if (verdict[0] == 'F') ++fails;
            const char* tag = (arm == 0) ? "N" : (arm == 1) ? "I" : "Q";
            printf("CSV,%s,%d,%d,%d,%s,%d,%d,%d,%d,%.3e,%.6f,%s\n", sh.name, sh.M,
                   sh.K, n, tag, 2, 4, kv, samples, max_rel, cos, verdict);
            fflush(stdout);
          }
        }
      }
      hipFree(dxb); hipFree(dwbi); hipFree(dy);
      hipFree(dxq); hipFree(dwq); hipFree(dws); hipFree(dxs);
    }
    printf("# qcheck fails=%d\n", fails);
    return fails == 0 ? 0 : 1;
  }

  // -------------------------------------------------------------------------
  if (mode == "--gate0") {
    printf("CSV,shape,M,K,n,arm,mt,u,nks,kcw,gm,grid,us,gbs,useful_gbs,reps\n");
    printf("# best-of-plan-space per (shape, n, arm); BEST rows carry per_step\n");
    for (int si : shapes) {
      const Shape& sh = kShapes[si];
      Operands o = build_operands(sh.M, sh.K, kNCap);
      bfu16 *dxb, *dwbi, *dy;
      int8_t *dxq, *dwq;
      float *dws, *dxs;
      HIPCK(hipMalloc(&dxb, (size_t)kNCap * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dwbi, (size_t)sh.M * sh.K * sizeof(bfu16)));
      HIPCK(hipMalloc(&dxq, (size_t)kNCap * sh.K));
      HIPCK(hipMalloc(&dwq, (size_t)sh.M * sh.K));
      HIPCK(hipMalloc(&dws, (size_t)sh.M * sizeof(float)));
      HIPCK(hipMalloc(&dxs, (size_t)kNCap * sizeof(float)));
      HIPCK(hipMalloc(&dy, (size_t)kNCap * sh.M * sizeof(bfu16)));
      HIPCK(hipMemcpy(dxb, o.xb.data(), o.xb.size() * sizeof(bfu16),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dwbi, o.wb.data(), o.wb.size() * sizeof(bfu16),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dxq, o.xq.data(), o.xq.size(), hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dwq, o.wq.data(), o.wq.size(), hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dws, o.wsc.data(), o.wsc.size() * sizeof(float),
                      hipMemcpyHostToDevice));
      HIPCK(hipMemcpy(dxs, o.xsc.data(), o.xsc.size() * sizeof(float),
                      hipMemcpyHostToDevice));
      const long long mk = (long long)sh.M * sh.K;
      const int reps = (mk <= 8e6) ? 32 : (mk <= 32e6) ? 16 : 8;

      for (int n : ns) {
        if (n > 32) continue;
        Arm best[3];
        for (int a = 0; a < 3; ++a) {
          best[a] = Arm{(a == 0) ? "N" : (a == 1) ? "I" : "Q", 1e30, 0, 0, 0, 0.0};
        }
        for (int mtv : {1, 2, 4}) {
          for (int uv : {2, 4, 8}) {
            for (int kv : nks_list) {
              const NPlan p = make_plan(sh.K, n, mtv, uv, kv);
              if (p.kcw / 16 < p.u) continue;   // cannot fill one burst
              const int gm = (sh.M + 16 * p.mt - 1) / (16 * p.mt);
              if ((long long)gm * p.nks > 4096) continue;
              for (int arm = 0; arm < 3; ++arm) {
                const double wbytes =
                    (double)sh.M * sh.K * ((arm == 0) ? 2.0 : 1.0);
                const double xbytes =
                    (double)n * sh.K * ((arm == 0) ? 2.0 : 1.0);
                Bench b = gt.time(
                    [&](hipStream_t s) {
                      if (arm == 0)
                        dense_gemm_bf16_launch(dy, dxb, dwbi, n, sh.M, sh.K, 3,
                                               0, p.mt, s, p.nks, p.u);
                      else if (arm == 1)
                        launch_w8a16(dxb, dwq, dws, dy, n, sh.M, sh.K, p.mt,
                                     p.u, p.nks, s);
                      else
                        launch_w8a8(dxq, dxs, dwq, dws, dy, n, sh.M, sh.K, p.mt,
                                    p.u, p.nks, s);
                    },
                    wbytes, reps);
                printf("CSV,%s,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%.3f,%.1f,%.1f,%d\n",
                       sh.name, sh.M, sh.K, n,
                       (arm == 0) ? "N" : (arm == 1) ? "I" : "Q", p.mt, p.u,
                       p.nks, p.kcw, gm, gm * p.nks, b.us, b.gbs,
                       (wbytes + xbytes) / b.us / 1e3, b.reps);
                fflush(stdout);
                if (b.us < best[arm].us)
                  best[arm] = Arm{(arm == 0) ? "N" : (arm == 1) ? "I" : "Q",
                                  b.us, p.mt, p.u, p.nks, wbytes};
              }
            }
          }
        }
        for (int a = 0; a < 3; ++a)
          printf("BEST,%s,%d,%d,%d,%s,%d,%d,%d,%.3f,%.1f,%d\n", sh.name, sh.M,
                 sh.K, n, best[a].tag, best[a].mt, best[a].u, best[a].nks,
                 best[a].us, best[a].bytes / best[a].us / 1e3, sh.per_step);
        fflush(stdout);
      }
      hipFree(dxb); hipFree(dwbi); hipFree(dy);
      hipFree(dxq); hipFree(dwq); hipFree(dws); hipFree(dxs);
    }
    return 0;
  }
  return 1;
}
