// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// vLLM-facing wrapper for the hardware-verified standalone dense bf16 GEMM
// (w4a8-moe-gfx90a branch dense-mfma-nopad-v1 @ a1d5692 + 5 commits,
// kernel/dense_gemm_bf16.hip vendored next to this file as
// dense_gemm_bf16_gfx90a_kernel.hip). gfx90a / MI210 only.
//
// The vendored file is the campaign artifact: its two kernels (path V, VALU,
// n <= 8; path M, MFMA, n > 8), its third one — path N, the MFMA path that
// fills the machine (§1.2-§1.4 of DENSE-MFMA-NOPAD-REPORT.md) — its measured
// plan table (kPlanN), its self-test and its CPU reference are what the
// numerics and perf gates ran against. Its device kernels are unmodified; ONE
// host signature changed — `launch_n()` now takes the split-K workspace from its
// caller instead of handing out process-global statics (see below) — and the
// image build's sha256 gate pins the whole file, so the change is visible there.
// Apart from that the TU supplies the host orchestration the standalone harness
// carries inside main(), plus the two integrations the seam requires:
//
//   * the workspace. Path N's split-K writes partials to scratch and reduces
//     them through a per-row-block counter, and that protocol is only valid for
//     launches that cannot overlap: a shared counter lets two of them interleave
//     their arrivals, and one then reduces partials nobody wrote. The kernel
//     takes the workspace from its caller for exactly that reason; the pool here
//     is one region per stream, because a stream is the serialization domain.
//     It is allocated by prewarm(), at weight-load time and before any capture
//     (hipMalloc inside a captured stream is illegal) and sized from the plan
//     table so no address ever moves afterwards. Counters are zeroed once
//     for the whole pool: the kernel's own protocol leaves every counter it used
//     at 0, so a region stays zeroed between launches on its stream.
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
#include <mutex>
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

// What a call needs from the split-K workspace: the same arithmetic launch_n
// does, run through the same plan_n, so the two cannot disagree about how much
// scratch a call will need.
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

// The routed band's widest token count (layers/utils.py routes n = 6..8), so one
// region covers every routed shape.
constexpr int kBandTokens = 8;

// The split-K protocol is only valid for launches that cannot overlap each
// other: the "last workgroup" learns it is last by counting arrivals, so two
// launches sharing a counter interleave them and one of them reduces partials
// nobody has written. A stream IS that serialization domain — its launches are
// ordered, two streams' are not — so the pool holds one region per stream and a
// launch runs on its own stream's region. Slots are resolved here, on the host,
// where the per-stream launches are already ordered: no lock, no device lookup.
constexpr int kWorkspaceStreams = 8;

struct Slot {
  hipStream_t stream;
};
static Slot g_slots[kWorkspaceStreams];
static int g_streams = 0;

// The table and the pool are process state and this op is reachable from any
// host thread. One uncontended lock costs a few tens of nanoseconds against a
// launch that costs microseconds, and it is what stops two threads from handing
// the *same* region to two streams — the very corruption this pool exists to
// prevent, re-created silently behind a race.
static std::mutex g_pool_mutex;
// Bit per slot, so a demotion is reported once per stream rather than once per
// process: the demotion is permanent for that stream, and a single process-wide
// warning would hide every later one.
static unsigned g_warned = 0;

// One allocation per region rather than one per (stream, shape): the region
// covers the widest routed shape, so no launch can outgrow it and no address
// ever moves after a graph has captured it. The counters are zeroed once, for
// the whole pool — the kernel leaves every counter it used at 0, so a region is
// still zeroed for the next launch on its stream, and a per-launch memset would
// add a kernel to every routed call for no correctness gain.
static float* g_scratch = nullptr;
static unsigned* g_cnt = nullptr;
static size_t g_scratch_bytes = 0;
static size_t g_cnt_slots = 0;

// What one region must cover: the widest need over the kernel's whole measured
// table at the band's widest token count, rounded up so every region after the
// first starts 16-byte aligned. The table also holds the three families the
// dispatcher does not route (`lm_head`, `ple.kv_proj`, `mixer.down`, of which
// `ple.kv_proj` is the widest at 659 456 B); over-allocating by that factor is
// cheaper than coupling this file to the routing table in `layers/utils.py`.
inline Need pool_region() {
  Need widest{0, 0};
  for (int i = 0; i < kPlanNN; ++i) {
    const Need need = workspace_need(kPlanN[i].M, kPlanN[i].K, kBandTokens);
    if (need.bytes > widest.bytes) widest.bytes = need.bytes;
    if (need.slots > widest.slots) widest.slots = need.slots;
  }
  widest.bytes = (widest.bytes + 15) & ~(size_t)15;
  return widest;
}

// Allocated before any capture (hipMalloc inside a captured stream is illegal)
// and never re-allocated afterwards, so every pointer handed to a launch keeps
// its address for the life of the graph that captured it. A failure leaves the
// pool empty and self-consistent: `prewarm()` reports it, and every launch then
// demotes to no split-K rather than run on a shared region. Caller holds
// g_pool_mutex.
static bool ensure_pool_locked() {
  if (g_scratch) return true;
  const Need region = pool_region();
  if (region.bytes == 0 || region.slots == 0) return false;
  const size_t cnt_bytes = kWorkspaceStreams * region.slots * sizeof(unsigned);
  if (hipMalloc(&g_scratch, kWorkspaceStreams * region.bytes) != hipSuccess) {
    g_scratch = nullptr;
    return false;
  }
  if (hipMalloc(&g_cnt, cnt_bytes) != hipSuccess) {
    (void)hipFree(g_scratch);
    g_scratch = nullptr;
    return false;
  }
  if (hipMemset(g_cnt, 0, cnt_bytes) != hipSuccess) {
    (void)hipFree(g_scratch);
    (void)hipFree(g_cnt);
    g_scratch = nullptr;
    g_cnt = nullptr;
    return false;
  }
  g_scratch_bytes = region.bytes;
  g_cnt_slots = region.slots;
  return true;
}

static bool ensure_pool() {
  const std::lock_guard<std::mutex> lock(g_pool_mutex);
  return ensure_pool_locked();
}

// The slot a stream owns, claimed on first sight. -1 when every slot is taken:
// the caller demotes, because a demotion is a slower correct answer and a shared
// region is a wrong one. Caller holds g_pool_mutex.
static int slot_of(hipStream_t s) {
  for (int i = 0; i < g_streams; ++i)
    if (g_slots[i].stream == s) return i;
  if (g_streams == kWorkspaceStreams) return -1;
  g_slots[g_streams].stream = s;
  return g_streams++;
}

inline DgWorkspace region_of(int slot) {
  return DgWorkspace{g_scratch + (size_t)slot * (g_scratch_bytes / sizeof(float)),
                     g_cnt + (size_t)slot * g_cnt_slots, g_scratch_bytes,
                     g_cnt_slots};
}

// True while the stream is being captured, where an allocation would invalidate
// the capture instead of returning an error the caller could report.
inline bool capturing(hipStream_t s) {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(s, &status) == hipSuccess &&
         status != hipStreamCaptureStatusNone;
}

// The workspace `s`'s launches run on. False when this stream has to run without
// split-K (no slot left, pool not allocatable, or a first use inside a capture,
// where an allocation would invalidate the graph being recorded).
inline bool workspace_for(hipStream_t s, DgWorkspace* ws) {
  const std::lock_guard<std::mutex> lock(g_pool_mutex);
  const int slot = slot_of(s);
  const bool ok = slot >= 0 && (g_scratch || (!capturing(s) && ensure_pool_locked()));
  if (ok) {
    *ws = region_of(slot);
    return true;
  }
  const unsigned bit = slot < 0 ? 0x80000000u : (1u << slot);
  if (!(g_warned & bit)) {
    g_warned |= bit;
    TORCH_WARN("dense_gemm_bf16_gfx90a: no split-K region for stream slot ", slot,
               " of ", (int)kWorkspaceStreams,
               "; path N runs without split-K — correct, and slower");
  }
  return false;
}

// ===========================================================================
// PATH Q — int8 weights AND int8 activations, through the integer MFMA.
// ===========================================================================
//
// Path I (W8A16) took the weight to one byte and paid the whole saving back in
// the dequantisation: i8 -> bf16 is exact and cheap per element, but it is
// charged once per weight BYTE, so a stream that is half as wide does not
// amortise it and at n = 8 it became the critical path (measured -8.7 % served).
//
// This path removes that term instead of shrinking it: v_mfma_i32_16x16x16i8
// consumes int8 on both sides, so the weight needs no conversion at all and the
// inner loop is one 4-byte load, one 4-byte load, one MFMA. The integer product
// is EXACT (no rounding in int32 — the worst full-K sum here is 127*127*8192 =
// 1.3e8, and even the four-way split's per-wave partial reaches only 3.3e7), so
// the only floating-point rounding left is the one at the store, and the split-K
// partials are summed as integers rather than as floats.
//
// It needs int8 activations, which is the whole point of the fusion: quantising
// x per token costs a pass over x, and at c=8 the step has 428 dense calls, so a
// separate launch is ~8 us each = 3.4 ms, exactly the bytes the width saves.
// The producer this campaign fuses into writes x's int8 and its per-token scale
// in the same store it already makes.
//
// Nothing else changes against path N: same grid, same measured plan table, same
// burst pipeline, same cross-wave LDS reduction, same split-K protocol and the
// same per-stream workspace. That is deliberate — path L/I's LDS-staged read
// measured 15 % SLOWER served, and the only thing this path is allowed to claim
// is the byte width and the dequantisation it does not do. A lane's fragments
// are 4 bytes here where path N's are 8, and they are the SAME 4 k-elements at
// the same offsets, so the operand mapping is path N's and the MFMA's is the
// MoE's (proven on this card).

typedef int i4e __attribute__((ext_vector_type(4)));

// a lane's four int8 k-elements as one dword, and the integer accumulator the
// i8 MFMA writes (4 int32: four consecutive weight rows of one token, the same
// D mapping path N's f32 MFMA uses).
static __device__ __forceinline__ int ld_i8x4(const void* p) {
  return *(const int*)p;
}

static int g_last_qmt = 0, g_last_qnks = 0, g_last_qu = 0, g_last_qgm = 0;

template <int MT, int NT, int U>
__global__ void __launch_bounds__(256) dense_gemm_q_kernel(
    const int8_t* __restrict__ XQ, const float* __restrict__ XSC,
    const int8_t* __restrict__ WQ, const float* __restrict__ WSC,
    bfu16* __restrict__ Y, int* __restrict__ scratch,
    unsigned* __restrict__ cnt, int M, int K, int NTOK, int KCW) {
  // Same budget and the same reuse as path N: ONE 16-row tile, reused for each
  // of the MT tiles, because a full [4][16*NT][16*MT] block would cost resident
  // workgroups per CU (5.1 kB at MT=1 against 17.4 kB at MT=4).
  __shared__ __align__(16) int red[4][16 * NT][16 + 4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int mrow = lane & 15;   // A: row (m);  D: token (n)
  const int kq = lane >> 4;     // 4 consecutive k elements per lane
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
    for (int nt = 0; nt < NT; ++nt)
      d[mt][nt] = i4e{0, 0, 0, 0};

  // Clamped base pointers, as path N: the k-loop carries no bounds check and the
  // garbage a clamp reads never reaches the store.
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

  // The burst contract is path N's, in half the registers: one dword per lane
  // per fragment instead of a s4e, so a fragment is a scalar.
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
        d[mt][nt] = __builtin_amdgcn_mfma_i32_16x16x16i8(
            a, pb[nt], d[mt][nt], 0, 0, 0);
    }
  }

  // The per-row and per-token scales are applied ONCE, here: they are constants
  // of the output element, so nothing in the k-loop pays for them.
  //
  // Partial tiles -> LDS (D row = 4*kq + i, column = mrow), then the four waves
  // of the workgroup sum their k-quarters IN INT32: exact, so the only rounding
  // left in the whole GEMM is the one at the store.
  constexpr int RWG = 16 * MT;
  constexpr int NOUT_T = 16 * NT * 16;   // one 16-row tile
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      *(int4*)&red[wave][16 * nt + mrow][4 * kq] =
          make_int4(d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3]);
    __syncthreads();
    for (int o = tid; o < NOUT_T; o += 256) {
      const int t_loc = o >> 4;
      const int m_loc = o & 15;
      const int r = m0 + 16 * mt + m_loc;
      if (r >= M) continue;   // rows past M are never written, split-K or not
      const int isum = red[0][t_loc][m_loc] + red[1][t_loc][m_loc] +
                       red[2][t_loc][m_loc] + red[3][t_loc][m_loc];
      if (nks == 1) {
        if (t_loc < NTOK)
          Y[(size_t)t_loc * M + r] = f2bf((float)isum * WSC[r] * XSC[t_loc]);
      } else if (t_loc < NTOK) {
        scratch[((size_t)(rb * nks + ks) * NTOK + t_loc) * RWG + 16 * mt +
                m_loc] = isum;
      }
    }
    __syncthreads();
  }

  if (nks == 1) return;

  // Path N's split-K protocol verbatim: publish, fence, count, the last one
  // reduces. The counters are per stream (the workspace pool's invariant) and
  // this launch uses the same pool and the same per-shape sizing as path N.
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

template <int MTV, int NTV, int UV>
static void launch_q_one(const int8_t* XQ, const float* XSC, const int8_t* WQ,
                         const float* WSC, bfu16* Y, int* sc, unsigned* cp,
                         int gm, int nks, int M, int K, int n, int kcw,
                         hipStream_t s) {
  dense_gemm_q_kernel<MTV, NTV, UV>
      <<<dim3(gm, nks), 256, 0, s>>>(XQ, XSC, WQ, WSC, Y, sc, cp, M, K, n, kcw);
}

static bool launch_q(const int8_t* XQ, const float* XSC, const int8_t* WQ,
                     const float* WSC, bfu16* Y, int n, int M, int K,
                     int mt_override, int u_override, int ks_override,
                     hipStream_t s, const DgWorkspace* ws) {
  if ((K & 15) != 0 || n < 1 || n > 32) return false;
  NPlan p = plan_n(M, K, n, mt_override, u_override, ks_override);
  const int gm = (M + 16 * p.mt - 1) / (16 * p.mt);
  const int rwg = 16 * p.mt;
  int* sc = nullptr;
  unsigned* cp = nullptr;
  if (p.nks > 1) {
    // The partials are int32 where path N writes floats: the same four bytes per
    // output element, so the region the pool is sized for covers this launch
    // exactly and nothing here has to be sized separately.
    const size_t bytes =
        (size_t)gm * p.nks * (size_t)n * rwg * sizeof(float) + 4096;
    const bool ready = ws && ws->scratch_bytes >= bytes &&
                       ws->cnt_slots >= (size_t)gm + 1;
    if (ready) {
      sc = reinterpret_cast<int*>(ws->scratch);
      cp = ws->cnt;
    } else {
      // Demoting is only correct if the k-range goes back to the whole of K.
      p = make_plan(K, n, p.mt, p.u, 1);
    }
  }
  g_last_qmt = p.mt;
  g_last_qnks = p.nks;
  g_last_qu = p.u;
  g_last_qgm = gm;
#define DQ_ONE(MTV, NTV, UV)                                                  \
  launch_q_one<MTV, NTV, UV>(XQ, XSC, WQ, WSC, Y, sc, cp, gm, p.nks, M, K, n, \
                             p.kcw, s)
#define DQ_U(MTV, NTV)                                                        \
  do {                                                                        \
    if (p.u == 2) DQ_ONE(MTV, NTV, 2);                                        \
    else if (p.u == 8) DQ_ONE(MTV, NTV, 8);                                   \
    else DQ_ONE(MTV, NTV, 4);                                                 \
  } while (0)
#define DQ_MT(NTV)                                                            \
  do {                                                                        \
    if (p.mt == 1) DQ_U(1, NTV);                                              \
    else if (p.mt == 2) DQ_U(2, NTV);                                         \
    else DQ_U(4, NTV);                                                        \
  } while (0)
  if (p.nt == 1) DQ_MT(1);
  else DQ_MT(2);
#undef DQ_MT
#undef DQ_U
#undef DQ_ONE
  return true;
}

} // namespace gfx90a_dense
} // namespace vllm

// Allocates the per-stream split-K pool, on the caller's stream-free host side,
// and returns what this shape's plan needs from one region: {bytes, counters},
// {0, 0} when the shape is outside the kernel's contract or the plan needs no
// scratch at all.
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
  const Need region = pool_region();
  TORCH_CHECK(ensure_pool(), "dense_gemm_bf16_gfx90a_prewarm: the split-K pool (",
              region.bytes, " B x ", (int)kWorkspaceStreams, " streams, ",
              region.slots, " counters each) could not be allocated");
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
  // The workspace the launch runs on: this stream's own region. Never the
  // process-global buffer the harness uses — that is the shared state the
  // router and the shared expert were racing on. When the region cannot be
  // handed over (pool not allocatable, already capturing, out of slots) the
  // launch demotes to no split-K: slower, and still correct.
  DgWorkspace ws{nullptr, nullptr, 0, 0};
  workspace_for(stream, &ws);
  // The kernel's own launcher, verbatim: it resolves the plan from its measured
  // table (kPlanN) and returns false only for a K % 16 or an n the mapping
  // cannot cover — both refused above, so a false here is a bug, not a shape.
  const bool ok = launch_n(xp, wp, yp, (int)n, (int)M, (int)K, /*mt=*/0,
                           /*u=*/0, /*ks=*/0, stream, &ws);
  TORCH_CHECK(ok, "dense_gemm_bf16_gfx90a: the kernel refused (n=", n,
              ", M=", M, ", K=", K, ")");
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    // A split-K launch that did not complete leaves its counters non-zero, and
    // the protocol has no other reset: every later launch on this region would
    // take a non-zero count for arrivals and reduce partials nobody wrote.
    if (ws.cnt) {
      (void)hipMemsetAsync(ws.cnt, 0, ws.cnt_slots * sizeof(unsigned), stream);
    }
  }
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
// Path Q (int8 weights AND int8 activations). Same plan, same pool, same
// per-shape sizing as path N: a routed call of this path can reuse the region
// prewarm() already established, so there is nothing new to size and no second
// workspace to keep coherent with a captured graph.
// -----------------------------------------------------------------------------
std::vector<int64_t> dense_gemm_i8a8_gfx90a_prewarm(const at::Tensor& wq,
                                                    int64_t n) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense;
  const at::cuda::OptionalCUDAGuard guard(wq.device());
  if (wq.dim() != 2) return {0, 0};
  const int64_t m = wq.size(0);
  const int64_t k = wq.size(1);
  if (k % 16 != 0 || m <= 0 || n < 1 || n > 32) return {0, 0};
  const Need need = workspace_need((int)m, (int)k, (int)n);
  const Need region = pool_region();
  TORCH_CHECK(ensure_pool(), "dense_gemm_i8a8_gfx90a_prewarm: the split-K pool (",
              region.bytes, " B x ", (int)kWorkspaceStreams, " streams, ",
              region.slots, " counters each) could not be allocated");
  return {(int64_t)need.bytes, (int64_t)need.slots};
#else
  (void)wq;
  (void)n;
  return {0, 0};
#endif
}

void dense_gemm_i8a8_gfx90a(at::Tensor& out, const at::Tensor& xq,
                            const at::Tensor& xsc, const at::Tensor& wq,
                            const at::Tensor& wsc, int64_t mt, int64_t u,
                            int64_t ks) {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  using namespace vllm::gfx90a_dense;
  const at::cuda::OptionalCUDAGuard guard(xq.device());

  TORCH_CHECK(xq.is_cuda() && wq.is_cuda() && xsc.is_cuda() && wsc.is_cuda(),
              "dense_gemm_i8a8_gfx90a: operands must be on the GPU");
  TORCH_CHECK(xq.scalar_type() == at::kChar && wq.scalar_type() == at::kChar,
              "dense_gemm_i8a8_gfx90a: int8 activations and weights required");
  TORCH_CHECK(xsc.scalar_type() == at::kFloat && wsc.scalar_type() == at::kFloat,
              "dense_gemm_i8a8_gfx90a: fp32 scales required");
  TORCH_CHECK(xq.is_contiguous() && wq.is_contiguous() && xsc.is_contiguous() &&
                  wsc.is_contiguous(),
              "dense_gemm_i8a8_gfx90a: contiguous operands only");
  TORCH_CHECK(wq.dim() == 2 && xq.dim() == 2,
              "dense_gemm_i8a8_gfx90a: 2-D only");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16,
              "dense_gemm_i8a8_gfx90a: bf16 output only");

  const int64_t M = wq.size(0);
  const int64_t K = wq.size(1);
  const int64_t n = xq.size(0);
  TORCH_CHECK(xq.size(1) == K, "dense_gemm_i8a8_gfx90a: x is [", n, ", ",
              xq.size(1), "] against a weight of K=", K);
  TORCH_CHECK(wsc.numel() == M, "dense_gemm_i8a8_gfx90a: the weight scale must "
                                "hold one value per output row");
  TORCH_CHECK(xsc.numel() == n, "dense_gemm_i8a8_gfx90a: the activation scale "
                                "must hold one value per token");
  TORCH_CHECK(K % 16 == 0, "dense_gemm_i8a8_gfx90a: K % 16 != 0 (K=", K, ")");
  TORCH_CHECK(n >= 1 && n <= 32, "dense_gemm_i8a8_gfx90a: n=", n,
              " outside 1..32");
  TORCH_CHECK(out.numel() == n * M, "dense_gemm_i8a8_gfx90a: out has ",
              out.numel(), " elements, expected ", n * M);

  const auto* xp = reinterpret_cast<const int8_t*>(xq.data_ptr());
  const auto* qp = reinterpret_cast<const int8_t*>(wq.data_ptr());
  const auto* xs = reinterpret_cast<const float*>(xsc.data_ptr());
  const auto* sp = reinterpret_cast<const float*>(wsc.data_ptr());
  auto* yp = reinterpret_cast<bfu16*>(out.data_ptr());

  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  DgWorkspace ws{nullptr, nullptr, 0, 0};
  workspace_for(stream, &ws);
  const bool ok = launch_q(xp, xs, qp, sp, yp, (int)n, (int)M, (int)K, (int)mt,
                           (int)u, (int)ks, stream, &ws);
  TORCH_CHECK(ok, "dense_gemm_i8a8_gfx90a: the kernel refused (n=", n,
              ", M=", M, ", K=", K, ")");
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess && ws.cnt) {
    (void)hipMemsetAsync(ws.cnt, 0, ws.cnt_slots * sizeof(unsigned), stream);
  }
  TORCH_CHECK(err == hipSuccess, "dense_gemm_i8a8_gfx90a: device error: ",
              hipGetErrorString(err));
#else
  (void)out;
  (void)xq;
  (void)xsc;
  (void)wq;
  (void)wsc;
  (void)mt;
  (void)u;
  (void)ks;
  TORCH_CHECK(false, "dense_gemm_i8a8_gfx90a: not built for this target");
#endif
}

std::vector<int64_t> dense_gemm_i8a8_gfx90a_stats() {
#ifdef __HIP__DENSE_GEMM_GFX90A__
  return {vllm::gfx90a_dense::g_last_qmt, vllm::gfx90a_dense::g_last_qnks,
          vllm::gfx90a_dense::g_last_qu, vllm::gfx90a_dense::g_last_qgm};
#else
  return {0, 0, 0, 0};
#endif
}
