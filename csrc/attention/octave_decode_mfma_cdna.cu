// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Octave decode on MFMA for CDNA3 (gfx942) and CDNA2 (gfx90a). Same scheme as
// the WMMA decode
// (octave_decode_wmma_rdna3.cu): independent waves, one (split, 16-query row
// tile) per wave, transposed orientation, codebook bytes fed to fp16 as
// x + 1152 and debiased afterwards. With 16x16x16 MFMA on wave64 (lane l
// holds column l % 16 and rows 4 (l / 16) .. + 3 of the result):
//
//   QK  S^T[token][q] = K x Q^T. A lane owns one token (l % 16) and, in the
//       four k-steps of each 64-dim block, the 16 contiguous dims
//       16 (l / 16) .. + 15 of that block, so its codes are one contiguous
//       run of the slot. One accumulator per K scale.
//   PV  O^T[dim][q] = V^T x P^T. Output row r of fragment c is dim 16 r + c,
//       so a lane reads the 16 contiguous dims 16 (l % 16) .. + 15 of tokens
//       4 (l / 16) .. + 3. P^T is the S^T accumulator, one query per lane.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>

#if defined(USE_ROCM)
  #include <hip/hip_runtime.h>
  #include <hip/hip_bf16.h>
  #include <hip/hip_fp16.h>

  #include "octave_format.cuh"

  #if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx942__) && \
      !defined(__gfx90a__)
    #define OCTAVE_MFMA_STUB
  #endif

  // CDNA2 (gfx90a) multiplies int8 at 16x16x16, one dword per lane for each
  // of A and B; CDNA3 (gfx942) at 16x16x32, two dwords per lane.
  #if defined(__gfx90a__) && !defined(__gfx942__)
    #define OCTAVE_MFMA_K16 1
  #else
    #define OCTAVE_MFMA_K16 0
  #endif

namespace octave_mfma {

typedef _Float16 h4v __attribute__((ext_vector_type(4)));
typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef _Float16 h2v __attribute__((ext_vector_type(2)));
typedef float f4v __attribute__((ext_vector_type(4)));
typedef int i4v __attribute__((ext_vector_type(4)));
typedef const int __attribute__((address_space(4))) cint;

using octave::D;
using octave::Format;
using octave::LUT_ONE;
[[maybe_unused]] constexpr int QROW = D + 8;
[[maybe_unused]] constexpr float PSCALE = 256.0f;
[[maybe_unused]] constexpr float BIAS = 1152.0f;  // byte x fed as x + 1152
[[maybe_unused]] constexpr uint32_t X = 0x80808080u;
// Bytes of a 16-token tile (slot <= 256).
[[maybe_unused]] constexpr int TILE_MAX = 4096;

// Bytes b of a dword -> fp16 1024 + b, exact.
__device__ __forceinline__ h4v bytes_to_h4(uint32_t w) {
  const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, w, 0x07010700u);
  const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, w, 0x07030702u);
  return __builtin_bit_cast(h4v, (uint2){lo, hi});
}

template <bool BIASED>
__device__ __forceinline__ uint32_t lut4_fast(uint32_t codes) {
  constexpr uint32_t B = BIASED ? X : 0u;
  const uint32_t lo = __builtin_amdgcn_perm(
      octave::LUT4_1 ^ B, octave::LUT4_0 ^ B, codes & 0x07070707u);
  const uint32_t hi = __builtin_amdgcn_perm(
      octave::LUT4_3 ^ B, octave::LUT4_2 ^ B, codes & 0x07070707u);
  const uint32_t t = codes & 0x08080808u;
  const uint32_t m = (t << 5) - (t >> 3);
  return (hi & m) | (lo & ~m);
}

// 4 dwords of 4 tokens each (same 4 dims) -> 4 dwords of 4 dims each.
__device__ __forceinline__ void tr4(uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t o[4]) {
  const uint32_t lo01 = __builtin_amdgcn_perm(a1, a0, 0x05010400u);
  const uint32_t hi01 = __builtin_amdgcn_perm(a1, a0, 0x07030602u);
  const uint32_t lo23 = __builtin_amdgcn_perm(a3, a2, 0x05010400u);
  const uint32_t hi23 = __builtin_amdgcn_perm(a3, a2, 0x07030602u);
  o[0] = __builtin_amdgcn_perm(lo23, lo01, 0x05040100u);
  o[1] = __builtin_amdgcn_perm(lo23, lo01, 0x07060302u);
  o[2] = __builtin_amdgcn_perm(hi23, hi01, 0x05040100u);
  o[3] = __builtin_amdgcn_perm(hi23, hi01, 0x07060302u);
}

template <typename T>
__device__ __forceinline__ float to_f(T x) {
  return (float)x;
}
template <>
__device__ __forceinline__ float to_f<half>(half x) {
  return __half2float(x);
}
template <typename T>
__device__ __forceinline__ _Float16 to_h(T x) {
  return (_Float16)to_f<T>(x);
}
template <>
__device__ __forceinline__ _Float16 to_h<half>(half x) {
  return (_Float16)__half2float(x);
}
template <typename T>
__device__ __forceinline__ _Float16 bits_to_h(uint16_t b) {
  return (_Float16)__uint_as_float((uint32_t)b << 16);
}
template <>
__device__ __forceinline__ _Float16 bits_to_h<half>(uint16_t b) {
  return (_Float16)__ushort_as_half(b);
}
// Four consecutive values of T to fp16 (used by the window MFMA path).
template <typename T>
__device__ __forceinline__ h4v load_h4(const T* p) {
  const uint2 u = *(const uint2*)p;
  h4v r;
  r[0] = bits_to_h<T>((uint16_t)(u.x & 0xFFFF));
  r[1] = bits_to_h<T>((uint16_t)(u.x >> 16));
  r[2] = bits_to_h<T>((uint16_t)(u.y & 0xFFFF));
  r[3] = bits_to_h<T>((uint16_t)(u.y >> 16));
  return r;
}

__device__ __forceinline__ float sign_of(const int* bits, int i) {
  return ((bits[i >> 5] >> (i & 31)) & 1) ? -1.0f : 1.0f;
}
__device__ __forceinline__ float lo16(uint32_t x) {
  return __half2float(__ushort_as_half((unsigned short)(x & 0xFFFF)));
}
__device__ __forceinline__ float hi16(uint32_t x) {
  return __half2float(__ushort_as_half((unsigned short)(x >> 16)));
}
// Over the four lanes of a query (l, l ^ 16, l ^ 32, l ^ 48).
__device__ __forceinline__ float qmax4(float v) {
  v = fmaxf(v, __shfl_xor(v, 16));
  return fmaxf(v, __shfl_xor(v, 32));
}
__device__ __forceinline__ float qsum4(float v) {
  v += __shfl_xor(v, 16);
  return v + __shfl_xor(v, 32);
}

// QG: query tokens per block (4 for multi-token verification, else 1).
template <int VB, bool KC, int NW, int QG, typename QT>
__global__ __launch_bounds__(64 * NW) void decode_mfma(
    const QT* __restrict__ Q, const uint8_t* __restrict__ cache,
    const int* __restrict__ block_table, const int* __restrict__ q_to_req,
    const int* __restrict__ q_to_klen, float* __restrict__ mid_o,
    const int* __restrict__ k_signs, float sm_scale, int num_q, int num_q_heads,
    int num_kv_heads, int block_size, int max_blocks, int num_reqs,
    int num_phys_blocks, int num_splits, int min_tps, int num_row_tiles,
    int64_t sq0, int64_t sq1, int64_t scb, int64_t sch, int64_t sct,
    int64_t smo, int64_t smh, int64_t sms) {
  #ifndef OCTAVE_MFMA_STUB
  using F = Format<VB, KC>;
  constexpr int NG = KC ? 1 : 4;  // QK accumulators (one per K scale)
  const int grp = blockIdx.x;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
  const int col = lane & 15, gq = lane >> 4;
  const int rt = num_row_tiles == 2 ? (w & 1) : 0;
  const int splits_per_block = NW / num_row_tiles;
  const int si =
      blockIdx.z * splits_per_block + (num_row_tiles == 2 ? w >> 1 : w);
  const int hpk = num_q_heads / num_kv_heads;
  const int max_kv = max_blocks * block_size;
  const float sm_log2 = sm_scale * 1.4426950408889634f / LUT_ONE;

  // The staged queries, then (once they are in registers) one 4 KB tile
  // buffer per wave.
  constexpr int SMEM =
      32 * QROW * 2 > NW * TILE_MAX ? 32 * QROW * 2 : NW * TILE_MAX;
  __shared__ __attribute__((aligned(16))) uint8_t smem[SMEM];
  auto sQ = reinterpret_cast<_Float16 (*)[QROW]>(smem);

  // Stage the group's queries rotated like K: each 32-lane half owns one
  // query vector, 8 dims per lane.
  {
    const int l32 = lane & 31;
    for (int v = 2 * w + (lane >> 5); v < 32; v += 2 * NW) {
      const int r = v / hpk, g = v % hpk;
      const int qi = grp * QG + r;
      float x[8];
      const bool live = v < QG * hpk && qi < num_q;
    #pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = live ? to_f<QT>(Q[(int64_t)qi * sq0 +
                                 (int64_t)(kvh * hpk + g) * sq1 + l32 * 8 + i])
                    : 0.0f;
    #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= sign_of(k_signs, l32 * 8 + i);
    #pragma unroll
      for (int hh = 1; hh < 8; hh <<= 1) {
    #pragma unroll
        for (int i = 0; i < 8; ++i)
          if ((i & hh) == 0) {
            const float a = x[i], b = x[i + hh];
            x[i] = a + b;
            x[i + hh] = a - b;
          }
      }
    #pragma unroll
      for (int m = 1; m <= (KC ? 16 : 4); m <<= 1) {
        const bool hi = l32 & m;
    #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float o = __shfl_xor(x[i], m);
          x[i] = hi ? o - x[i] : x[i] + o;
        }
      }
    #pragma unroll
      for (int i = 0; i < 8; ++i)
        sQ[v][l32 * 8 + i] = (_Float16)(x[i] * (KC ? 0.0625f : 0.125f));
    }
  }
  __syncthreads();

  int rreq[QG], rlen[QG];
    #pragma unroll
  for (int r = 0; r < QG; ++r) {
    const int qi = grp * QG + r;
    int rq = -1, ln = 0;
    if (qi < num_q) {
      rq = q_to_req[qi];
      ln = q_to_klen[qi];
      if (rq < 0 || rq >= num_reqs) {
        rq = 0;
        ln = 0;
      }
      ln = min(max(ln, 0), max_kv);
    }
    rreq[r] = __builtin_amdgcn_readfirstlane(rq);
    rlen[r] = __builtin_amdgcn_readfirstlane(ln);
  }

  // This lane's query (column) as int8 B fragments for the i8 MFMA: step
  // 2 b + h holds dims 64 b + 16 gq + 8 h .. + 7 (the dot product does not
  // care how dims map to k, only that K uses the same map). Two int8 halves,
  // q ~ qsc (hi + lo / 256), keep ~16 bits of the query.
  const int qv = rt * 16 + col;
  // Same x[64] order on both MFMAs: a K step is one dword on CDNA2 and one
  // long on CDNA3, and the query packs the matching bytes.
  constexpr int QN = OCTAVE_MFMA_K16 ? 16 : 8;
  constexpr int QE = OCTAVE_MFMA_K16 ? 4 : 8;
  long Qh_l[QN], Ql_l[QN];
  int Qh_i[QN], Ql_i[QN];
  float qsc;
  {
    float x[64];
    float qmax = 1e-20f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
      x[i] = (float)sQ[qv][64 * (i >> 4) + 16 * gq + (i & 15)];
      qmax = fmaxf(qmax, fabsf(x[i]));
    }
    qmax = qmax4(qmax);
    const float inv = 127.0f / qmax;
    qsc = qmax * (1.0f / 127.0f);
    #pragma unroll
    for (int st = 0; st < QN; ++st) {
      uint64_t wh = 0, wl = 0;
    #pragma unroll
      for (int e = 0; e < QE; ++e) {
        const float y = x[QE * st + e] * inv;
        const float h = rintf(y);
        const int lo = max(-127, min(127, (int)rintf((y - h) * 256.0f)));
        wh |= (uint64_t)(uint8_t)(int8_t)(int)h << (8 * e);
        wl |= (uint64_t)(uint8_t)(int8_t)lo << (8 * e);
      }
      if constexpr (OCTAVE_MFMA_K16) {
        Qh_i[st] = (int)(uint32_t)wh;
        Ql_i[st] = (int)(uint32_t)wl;
      } else {
        Qh_l[st] = (long)wh;
        Ql_l[st] = (long)wl;
      }
    }
  }
  const float sm_q = sm_log2 * qsc * (1.0f / 256.0f);
  __syncthreads();
  uint8_t* lt = smem + w * TILE_MAX;

  // rreq/rlen are only ever indexed by constants (unrolled selections): a
  // dynamic index would put them in scratch memory.
  auto pick = [&](const int* a, int i) {
    int x = a[0];
    #pragma unroll
    for (int r = 1; r < QG; ++r) x = i == r ? a[r] : x;
    return x;
  };
  int seg0 = 0;
  while (seg0 < QG && pick(rreq, seg0) >= 0) {
    const int req = pick(rreq, seg0);
    int seg1 = seg0 + 1;
    while (seg1 < QG && pick(rreq, seg1) == req) ++seg1;
    int Lmax = 0;
    #pragma unroll
    for (int r = 0; r < QG; ++r)
      if (r >= seg0 && r < seg1) Lmax = max(Lmax, rlen[r]);
    const int qv_lo = seg0 * hpk, qv_hi = seg1 * hpk;
    int tps = (Lmax + num_splits - 1) / num_splits;
    if (tps < min_tps) tps = min_tps;
    tps = (tps + 15) & ~15;

    const bool tile_live = qv_hi > rt * 16 && qv_lo < rt * 16 + 16;
    const bool qlive = qv >= qv_lo && qv < qv_hi;
    if (blockIdx.z * splits_per_block * tps >= Lmax) {
      if (tile_live && si < num_splits && gq == 0 && qlive) {
        float* op = mid_o + (int64_t)(grp * QG + qv / hpk) * smo +
                    (int64_t)(kvh * hpk + qv % hpk) * smh + (int64_t)si * sms;
        op[D] = -INFINITY;
        op[D + 1] = 0.0f;
      }
      seg0 = seg1;
      continue;
    }

    if (tile_live && si < num_splits) {
      int qlen = 0;
    #pragma unroll
      for (int r = 0; r < QG; ++r)
        if (qlive && qv / hpk == r) qlen = rlen[r];

      const int start = si * tps;
      const int end = min(start + tps, Lmax);
      float m = -INFINITY, l = 0.0f, cp = 0.0f;
      f4v O[16];
    #pragma unroll
      for (int c = 0; c < 16; ++c) O[c] = (f4v){0, 0, 0, 0};

      const uint8_t* cache_h = cache + (int64_t)kvh * sch;
      auto tile_ptr = [&](int pos) {
        const int lb = pos / block_size;
        int pb = ((cint*)block_table)[req * max_blocks + lb];
        if (pb < 0 || pb >= num_phys_blocks) pb = 0;
        return cache_h + (int64_t)pb * scb +
               (int64_t)(pos - lb * block_size) * sct;
      };

      // Raw K of token col: per 64-dim block, the codes of dims
      // 16 gq .. + 15. 4-bit: 8 bytes. 3-bit: 2-bit plane word gq and the
      // 16 bits of the 1-bit plane. Scales of tokens 4 gq .. + 3.
      constexpr int NB3 = KC ? 4 : 3;  // 3-bit blocks
      uint2 kr = {0, 0};
      uint2 kn[NB3];
      uint32_t sa[4], sb[4], sv[4];
      // A 16-token tile is one contiguous run of a block: each lane fetches
      // four 16-byte chunks of the next tile into registers, then stores
      // them to its wave's LDS buffer, where the fragments are read.
      constexpr int tb = 16 * F::SLOT;
      uint4 raw[TILE_MAX / 1024], raw2[TILE_MAX / 1024];
      auto fetch = [&](uint4* dst, const uint8_t* tile) {
    #pragma unroll
        for (int j = 0; j < TILE_MAX / 1024; ++j) {
          const int o = 16 * (lane + 64 * j);
          dst[j] = o < tb ? *(const uint4*)(tile + o) : make_uint4(0, 0, 0, 0);
        }
      };
      auto stash = [&]() {
    #pragma unroll
        for (int j = 0; j < TILE_MAX / 1024; ++j) {
          const int o = 16 * (lane + 64 * j);
          if (o < tb) *(uint4*)(lt + o) = raw[j];
        }
      };
      auto load_k = [&](const uint8_t* tile) {
        const uint8_t* pk = tile + (int64_t)col * F::SLOT;
        if constexpr (!KC) kr = *(const uint2*)(pk + 8 * gq);
    #pragma unroll
        for (int b = 0; b < NB3; ++b) {
          kn[b].x = *(const uint32_t*)(pk + F::OFF_KN + 16 * b + 4 * gq);
          kn[b].y = *(const uint32_t*)(pk + F::OFF_KN + F::KN / 4 + 8 * b +
                                       4 * (gq >> 1)) >>
                    (4 * (gq & 1));
        }
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint8_t* ps =
              tile + (int64_t)(4 * gq + e) * F::SLOT + F::OFF_SC;
          if constexpr (KC) {
            sa[e] = *(const uint32_t*)ps;
            sv[e] = sa[e] >> 16;
          } else {
            const uint2 u = *(const uint2*)ps;
            sa[e] = u.x;
            sb[e] = u.y;
            sv[e] = *(const uint16_t*)(ps + 8);
          }
        }
      };
      // Raw V of tokens 4 gq .. + 3, dims 16 col .. + 15.
      uint2 vr[4];
      auto load_v = [&](const uint8_t* tile) {
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint8_t* p = tile + (int64_t)(4 * gq + e) * F::SLOT + F::OFF_V;
          if constexpr (VB == 4) {
            vr[e] = *(const uint2*)(p + 8 * col);
          } else {
            vr[e].x = *(const uint32_t*)(p + 4 * col);
            vr[e].y = *(const uint32_t*)(p + D / 4 + 4 * (col >> 1)) >>
                      (4 * (col & 1));
          }
        }
      };
      // Codebook bytes of dims 4 s .. + 3 of a 16-dim run: int8 for K, biased
      // (x + 128, the bias folded into the tables) for V.
      auto codes4 = [&](uint2 raw, int s) -> uint32_t {
        const uint32_t wd = s < 2 ? raw.x : raw.y;
        return (wd >> (4 * (s & 1))) & 0x0F0F0F0Fu;
      };
      auto codes3 = [&](uint2 raw, int s) -> uint32_t {
        return ((raw.x >> (2 * s)) & 0x03030303u) |
               (((raw.y >> s) & 0x01010101u) << 2);
      };
      auto k_bytes = [&](int b, int s) -> uint32_t {
        return (!KC && b == 0) ? lut4_fast<false>(codes4(kr, s))
                               : octave::lut3(codes3(kn[KC ? b : b - 1], s));
      };
      auto v_bytes = [&](uint2 raw, int s) -> uint32_t {
        if constexpr (VB == 4)
          return lut4_fast<true>(codes4(raw, s));
        else
          return __builtin_amdgcn_perm(octave::LUT3_HI ^ X, octave::LUT3_LO ^ X,
                                       codes3(raw, s));
      };

      if (start < end) fetch(raw, tile_ptr(start));
      if (start + 16 < end) fetch(raw2, tile_ptr(start + 16));

      for (int base = start; base < end; base += 16) {
        stash();
        load_k(lt);
    #pragma unroll
        for (int j = 0; j < TILE_MAX / 1024; ++j) raw[j] = raw2[j];
        if (base + 32 < end) fetch(raw2, tile_ptr(base + 32));

        i4v Sh[NG], Sl[NG];
    #pragma unroll
        for (int g = 0; g < NG; ++g) Sh[g] = Sl[g] = (i4v){0, 0, 0, 0};
    #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int g = KC ? 0 : b;
          if constexpr (OCTAVE_MFMA_K16) {
    #pragma unroll
            for (int h = 0; h < 4; ++h) {
              const int a = (int)k_bytes(b, h);
              Sh[g] = __builtin_amdgcn_mfma_i32_16x16x16i8(
                  a, Qh_i[4 * b + h], Sh[g], 0, 0, 0);
              Sl[g] = __builtin_amdgcn_mfma_i32_16x16x16i8(
                  a, Ql_i[4 * b + h], Sl[g], 0, 0, 0);
            }
          } else {
    #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const long a = (long)(((uint64_t)k_bytes(b, 2 * h + 1) << 32) |
                                    k_bytes(b, 2 * h));
              Sh[g] = __builtin_amdgcn_mfma_i32_16x16x32_i8(
                  a, Qh_l[2 * b + h], Sh[g], 0, 0, 0);
              Sl[g] = __builtin_amdgcn_mfma_i32_16x16x32_i8(
                  a, Ql_l[2 * b + h], Sl[g], 0, 0, 0);
            }
          }
        }
        auto dot = [&](int g, int e) {
          return (float)(Sh[g][e] * 256 + Sl[g][e]);
        };

        load_v(lt);

        float sc[4];
        float mloc = -INFINITY;
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = base + 4 * gq + e;
          const bool ok = t < end && t < qlen;
          float v;
          if constexpr (KC) {
            v = lo16(sa[e]) * dot(0, e);
          } else {
            v = lo16(sa[e]) * dot(0, e) + hi16(sa[e]) * dot(1, e) +
                lo16(sb[e]) * dot(2, e) + hi16(sb[e]) * dot(3, e);
          }
          sc[e] = ok ? v * sm_q : -INFINITY;
          mloc = fmaxf(mloc, sc[e]);
        }
        const float mn = fmaxf(m, qmax4(mloc));
        float alpha = 1.0f;
        if (mn > m)
          alpha = (m == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
        m = mn;
        h4v pb;
        float psum = 0.0f, lsum = 0.0f;
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float p =
              sc[e] == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(sc[e] - mn);
          lsum += p;
          const _Float16 hp = (_Float16)(p * lo16(sv[e]) * PSCALE);
          psum += (float)hp;
          pb[e] = hp;
        }
        l = l * alpha + lsum;
        cp = cp * alpha + psum;
        if (__ballot(alpha != 1.0f)) {
    #pragma unroll
          for (int c = 0; c < 16; ++c) O[c] *= alpha;
        }

          // A of fragment 4 s + d: dim 16 col + 4 s + d of tokens 4 gq .. + 3.
          // tr4 gathers the four tokens of one dim into a dword, then
          // bytes_to_h4 widens each biased byte to fp16 1024 + b (normal and
          // exact). A [b, 0x00] denormal encoding is flushed to zero by CDNA2
          // MFMA, which would wipe the PV product.
    #pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a[4], t[4];
    #pragma unroll
          for (int e = 0; e < 4; ++e) a[e] = v_bytes(vr[e], s);
          tr4(a[0], a[1], a[2], a[3], t);
    #pragma unroll
          for (int d = 0; d < 4; ++d) {
            const h4v A = bytes_to_h4(t[d]);
            O[4 * s + d] = __builtin_amdgcn_mfma_f32_16x16x16f16(
                A, pb, O[4 * s + d], 0, 0, 0);
          }
        }
      }

      l = qsum4(l);
      cp = qsum4(cp);
      if (qlive) {
        float* op = mid_o + (int64_t)(grp * QG + qv / hpk) * smo +
                    (int64_t)(kvh * hpk + qv % hpk) * smh + (int64_t)si * sms;
        const bool any = m != -INFINITY;
        // O holds sum hp (x + 1152) (biased byte u fed as fp16 1024 + u).
        const float corr = 1152.0f * cp;
        constexpr float kOut = 1.0f / (PSCALE * LUT_ONE);
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          float* dp = op + 16 * (4 * gq + e);
    #pragma unroll
          for (int c = 0; c < 16; c += 4) {
            float4 v;
            v.x = any ? (O[c][e] - corr) * kOut : 0.0f;
            v.y = any ? (O[c + 1][e] - corr) * kOut : 0.0f;
            v.z = any ? (O[c + 2][e] - corr) * kOut : 0.0f;
            v.w = any ? (O[c + 3][e] - corr) * kOut : 0.0f;
            *(float4*)(dp + c) = v;
          }
        }
        if (gq == 0) {
          op[D] = m;
          op[D + 1] = l;
        }
      }
    }
    seg0 = seg1;
  }
  #endif  // OCTAVE_MFMA_STUB
}


// ===========================================================================
// Sparse QSA decode/prefill on MFMA (CDNA2/CDNA3): each wave owns one
// (query token, KV head, split) work unit and stages its 8 query heads as
// columns of the 16x16 MFMA, so the selected K/V slots are read once and
// shared by the whole GQA group. One selected index list per query token;
// entries in the exact window are masked out and handled by window_attn.
// ===========================================================================
constexpr int kWindow = 64;
constexpr int kSinks = 4;

constexpr int kWinMaxHits = 128;
typedef unsigned short bf4v __attribute__((ext_vector_type(4)));
template <typename T>
struct WinTraits;
template <>
struct WinTraits<__hip_bfloat16> {
  using H4 = bf4v;
  static __device__ __forceinline__ H4 load4(const __hip_bfloat16* p) {
    return *(const H4*)p;
  }
  static __device__ __forceinline__ H4 make4(uint16_t a, uint16_t b,
                                             uint16_t c, uint16_t d) {
    H4 r;
    r[0] = a;
    r[1] = b;
    r[2] = c;
    r[3] = d;
    return r;
  }
  static __device__ __forceinline__ f4v mma(H4 a, H4 b, f4v c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
  }
};
template <>
struct WinTraits<half> {
  using H4 = h4v;
  static __device__ __forceinline__ H4 load4(const half* p) {
    return load_h4<half>(p);
  }
  static __device__ __forceinline__ H4 make4(uint16_t a, uint16_t b,
                                             uint16_t c, uint16_t d) {
    H4 r;
    r[0] = bits_to_h<half>(a);
    r[1] = bits_to_h<half>(b);
    r[2] = bits_to_h<half>(c);
    r[3] = bits_to_h<half>(d);
    return r;
  }
  static __device__ __forceinline__ f4v mma(H4 a, H4 b, f4v c) {
    return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
  }
};

template <typename T>
__device__ __forceinline__ void window_mfma_block(
    const T* __restrict__ query, const int* __restrict__ positions,
    const int* __restrict__ q_to_req, const int* __restrict__ block_table,
    const int* __restrict__ indices, const T* __restrict__ wtab,
    const int* __restrict__ wtags, int wmask, const T* __restrict__ stab,
    const int* __restrict__ stags, int smask, float* __restrict__ mid_o,
    const int* __restrict__ v_signs, float sm_scale, int split, int topk,
    int64_t sidx, int block_size, int bshift, int max_blocks, int num_reqs,
    int num_phys_blocks, int hq, int hkv, int64_t sq0, int64_t sq1,
    int64_t smo, int64_t smh, int64_t sms, int qi, int kvh) {
  #ifndef OCTAVE_MFMA_STUB
  constexpr int kOStride = D + 4;
  __shared__ int s_entry[kWinMaxHits];
  __shared__ int s_count;
  __shared__ __attribute__((aligned(16))) float sO[4 * kOStride];
  const int lane = threadIdx.x;
  const int col = lane & 15, gq = lane >> 4;
  const int hpk = hq / hkv;
  if (lane == 0) s_count = 0;
  __syncthreads();
  const int req = q_to_req[qi];
  const int p = positions[qi];
  if (req >= 0 && req < num_reqs) {
    const int* irow = indices + (int64_t)qi * sidx;
    const int* btrow = block_table + (int64_t)req * max_blocks;
    // Every lane walks its own strided slice of the selected indices; the
    // cheap in-window test runs branch-free over eight loads in flight, and
    // only the few candidates pay the block-table and tag lookups, appending
    // with one shared atomic (no per-chunk ballot/shuffle round trip).
    for (int basej = 0; basej < topk; basej += 512) {
      const int j = basej + lane;
      int ts[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k)
        ts[k] = (j + 64 * k < topk) ? irow[j + 64 * k] : -1;
      unsigned cmask = 0;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int t = ts[k];
        const int d = p - t;
        if (t >= 0 && ((d >= 0 && d < kWindow) || t < kSinks))
          cmask |= 1u << k;
      }
      if (cmask == 0) continue;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (!(cmask & (1u << k))) continue;
        const int t = ts[k];
        const int d = p - t;
        const int lb = (bshift >= 2) ? (t >> bshift) : (t / block_size);
        if (lb >= max_blocks) continue;
        const int pb = btrow[lb];
        if (pb < 0 || pb >= num_phys_blocks) continue;
        const int slot = pb * block_size + (t - lb * block_size);
        int e = -1;
        if (d < kWindow && wtags[slot & wmask] == slot)
          e = slot & wmask;
        else if (t < kSinks && stags[slot & smask] == slot)
          e = (slot & smask) | (1 << 30);
        if (e >= 0) {
          const int pos = atomicAdd(&s_count, 1);
          if (pos < kWinMaxHits) s_entry[pos] = e;
        }
      }
    }
  }
  __syncthreads();
  const int n = min(s_count, kWinMaxHits);

  using WT = WinTraits<T>;
  using H4 = typename WT::H4;
  // Query fragments: 16 k-steps of 4 values for each lane's head column.
  H4 Qh[16];
  const bool qlive = col < hpk;
  {
    const int head = kvh * hpk + (qlive ? col : 0);
    const T* qrow = query + (int64_t)qi * sq0 + (int64_t)head * sq1;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (qlive) {
        Qh[s] = WT::load4(qrow + 16 * s + 4 * gq);
      } else {
        H4 z = {};
        Qh[s] = z;
      }
    }
  }
  const float c2 = sm_scale * 1.4426950408889634f;
  float m = -INFINITY, l = 0.0f;
  f4v O[16];
  #pragma unroll
  for (int c = 0; c < 16; ++c) O[c] = (f4v){0, 0, 0, 0};
  auto row_ptr = [&](int e) -> const T* {
    const T* tab = (e >> 30) ? stab : wtab;
    return tab + ((int64_t)(e & ((1 << 30) - 1)) * hkv + kvh) * (2 * D);
  };

  for (int t0 = 0; t0 < n; t0 += 16) {
    // A of QK: lane l supplies row m = col (token t0 + col).
    const int kt = t0 + col;
    const T* kp = row_ptr(s_entry[kt < n ? kt : 0]);
    H4 Kt[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s)
      Kt[s] = WT::load4(kp + 16 * s + 4 * gq);
    f4v sacc = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < 16; ++s) sacc = WT::mma(Kt[s], Qh[s], sacc);
    float sc[4];
    float mloc = -INFINITY;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int tok = t0 + 4 * gq + e;
      sc[e] = (qlive && tok < n) ? (float)sacc[e] * c2 : -INFINITY;
      mloc = fmaxf(mloc, sc[e]);
    }
    const float mn = fmaxf(m, qmax4(mloc));
    float alpha = 1.0f;
    if (mn > m) alpha = (m == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
    m = mn;
    H4 pb = {};
    float pbits[4];
    float lsum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float p =
          sc[e] == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(sc[e] - mn);
      lsum += p;
      pbits[e] = p;
    }
    if constexpr (sizeof(T) == 2) {
      // Matrix input keeps BF16's exponent: store p as fp16 bit pattern only
      // for the half path; BF16 path rounds through __float2bfloat16.
    }
    if constexpr (std::is_same_v<T, __hip_bfloat16>) {
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const __hip_bfloat16 hb = __float2bfloat16(pbits[e]);
        pb[e] = __builtin_bit_cast(uint16_t, hb);
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 4; ++e) pb[e] = (_Float16)pbits[e];
    }
    l = l * alpha + lsum;
    #pragma unroll
    for (int c = 0; c < 16; ++c) O[c] *= alpha;
    // A of PV: lane l needs V of tokens 4gq..+3 at dims 16*col + c.
    const T* vp[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int tok = t0 + 4 * gq + e;
      vp[e] = row_ptr(s_entry[tok < n ? tok : 0]) + D + 16 * col;
    }
    uint32_t vw[4][8];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint4 u = *(const uint4*)(vp[e] + 8 * k);
        vw[e][4 * k + 0] = u.x;
        vw[e][4 * k + 1] = u.y;
        vw[e][4 * k + 2] = u.z;
        vw[e][4 * k + 3] = u.w;
      }
    }
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      uint16_t bb[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint32_t w = vw[e][c >> 1];
        bb[e] = (uint16_t)((c & 1) ? (w >> 16) : (w & 0xFFFF));
      }
      const H4 A = WT::make4(bb[0], bb[1], bb[2], bb[3]);
      O[c] = WT::mma(A, pb, O[c]);
    }
  }
  l = qsum4(l);

  // Write and rotate 4 heads at a time through shared memory (4 KB). The read
  // side takes dim l32 + 32 d per lane (conflict-free shared loads, coalesced
  // global stores); signs for those dims are one word per d, bit l32.
  float vsg[8];
  #pragma unroll
  for (int d = 0; d < 8; ++d)
    vsg[d] = ((v_signs[d] >> (lane & 31)) & 1) ? -1.0f : 1.0f;
  #pragma unroll
  for (int phase = 0; phase < 2; ++phase) {
    const int hbase = phase * 4;
    if (col >= hbase && col < hbase + 4 && col < hpk) {
      float* dst = sO + (col - hbase) * kOStride + 64 * gq;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        #pragma unroll
        for (int c = 0; c < 16; c += 4) {
          float4 v;
          v.x = O[c][e];
          v.y = O[c + 1][e];
          v.z = O[c + 2][e];
          v.w = O[c + 3][e];
          *(float4*)(dst + 16 * e + c) = v;
        }
      }
    }
    __syncthreads();
    const int w = lane >> 5, l32 = lane & 31;
    for (int hh = w; hh < 4; hh += 2) {
      const int head = hbase + hh;
      if (head >= hpk) continue;
      float o[8];
      #pragma unroll
      for (int d = 0; d < 8; ++d) o[d] = sO[hh * kOStride + l32 + 32 * d];
      #pragma unroll
      for (int d = 0; d < 8; ++d) o[d] *= vsg[d];
      #pragma unroll
      for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int d = 0; d < 8; ++d)
          if ((d & h) == 0) {
            const float a = o[d], b = o[d + h];
            o[d] = a + b;
            o[d + h] = a - b;
          }
      }
      #pragma unroll
      for (int mm = 1; mm <= 16; mm <<= 1) {
        const bool hi = (l32 & mm) != 0;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
          const float p = __shfl_xor(o[d], mm);
          o[d] = hi ? p - o[d] : o[d] + p;
        }
      }
      #pragma unroll
      for (int d = 0; d < 8; ++d) o[d] *= 0.0625f;
      float* op = mid_o + qi * smo + (kvh * hpk + head) * smh +
                  (int64_t)split * sms;
      #pragma unroll
      for (int d = 0; d < 8; ++d) op[l32 + 32 * d] = o[d];
    }
    __syncthreads();
  }
  if (col < hpk && gq == 0) {
    float* op = mid_o + qi * smo + (kvh * hpk + col) * smh +
                (int64_t)split * sms;
    op[D] = m;
    op[D + 1] = l;
  }
  #endif  // OCTAVE_MFMA_STUB
}


// Compact exact-window block for the fused sparse decode. Same math as
// window_attn_kernel (two 32-lane halves walk two query heads per pass
// through a shared staging buffer) but sized for the 64-thread decode block.
// The MFMA window block is ~16 KB of unrolled fragments and its instruction
// fetch alone set the whole kernel's duration at c1.
template <typename T>
__device__ __forceinline__ void window_compact_block(
    const T* __restrict__ query, const int* __restrict__ positions,
    const int* __restrict__ q_to_req, const int* __restrict__ block_table,
    const int* __restrict__ indices, const T* __restrict__ wtab,
    const int* __restrict__ wtags, int wmask, const T* __restrict__ stab,
    const int* __restrict__ stags, int smask, float* __restrict__ mid_o,
    const int* __restrict__ v_signs, float sm_scale, int split, int topk,
    int64_t sidx, int block_size, int bshift, int max_blocks, int num_reqs,
    int num_phys_blocks, int hq, int hkv, int64_t sq0, int64_t sq1,
    int64_t smo, int64_t smh, int64_t sms, int qi, int kvh) {
  #ifndef OCTAVE_MFMA_STUB
  constexpr int CH = 16;
  constexpr int DPL = 8;
  __shared__ int s_entry[kWinMaxHits];
  __shared__ int s_count;
  __shared__ __attribute__((aligned(16))) T srow[CH * 2 * D];
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int hpk = hq / hkv;
  if (tid == 0) s_count = 0;
  __syncthreads();
  const int req = q_to_req[qi];
  const int p = positions[qi];
  if (req >= 0 && req < num_reqs) {
    const int* irow = indices + (int64_t)qi * sidx;
    const int* btrow = block_table + (int64_t)req * max_blocks;
    for (int basej = 0; basej < topk; basej += 512) {
      const int j = basej + tid;
      int ts[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k)
        ts[k] = (j + 64 * k < topk) ? irow[j + 64 * k] : -1;
      unsigned cmask = 0;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int t = ts[k];
        const int d = p - t;
        if (t >= 0 && ((d >= 0 && d < kWindow) || t < kSinks))
          cmask |= 1u << k;
      }
      if (cmask == 0) continue;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (!(cmask & (1u << k))) continue;
        const int t = ts[k];
        const int d = p - t;
        const int lb = (bshift >= 2) ? (t >> bshift) : (t / block_size);
        if (lb >= max_blocks) continue;
        const int pb = btrow[lb];
        if (pb < 0 || pb >= num_phys_blocks) continue;
        const int slot = pb * block_size + (t - lb * block_size);
        int e = -1;
        if (d < kWindow && wtags[slot & wmask] == slot)
          e = slot & wmask;
        else if (t < kSinks && stags[slot & smask] == slot)
          e = (slot & smask) | (1 << 30);
        if (e >= 0) {
          const int pos = atomicAdd(&s_count, 1);
          if (pos < kWinMaxHits) s_entry[pos] = e;
        }
      }
    }
  }
  __syncthreads();
  const int n = min(s_count, kWinMaxHits);
  const float sl2 = sm_scale * 1.4426950408889634f;
  auto row_of = [&](int e) -> const T* {
    const T* tab = (e >> 30) ? stab : wtab;
    return tab + ((int64_t)(e & ((1 << 30) - 1)) * hkv + kvh) * (2 * D);
  };
  for (int g0 = 0; g0 < hpk; g0 += 2) {
    const int g = g0 + w;
    const bool active = g < hpk;
    const int head = kvh * hpk + (active ? g : 0);
    float q[DPL];
    #pragma unroll
    for (int d = 0; d < DPL; ++d)
      q[d] = active ? to_f<T>(query[(int64_t)qi * sq0 +
                                   (int64_t)head * sq1 + lane * DPL + d])
                    : 0.0f;
    float m = -INFINITY, l = 0.0f;
    float o[DPL] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += CH) {
      const int cnt = min(CH, n - c0);
      const int nvec = cnt * (2 * D / 8);
      for (int c = tid; c < nvec; c += 64) {
        const int t = c / (2 * D / 8);
        const int oo = (c % (2 * D / 8)) * 8;
        const T* r = row_of(s_entry[c0 + t]);
        *(uint4*)&srow[t * (2 * D) + oo] = *(const uint4*)(r + oo);
      }
      __syncthreads();
      if (active) {
        #pragma unroll 1
        for (int t = 0; t < cnt; ++t) {
          const T* r = &srow[t * (2 * D)];
          float acc = 0.f;
          #pragma unroll
          for (int d = 0; d < DPL; ++d)
            acc += q[d] * to_f<T>(r[lane * DPL + d]);
          #pragma unroll
          for (int mm = 1; mm <= 16; mm <<= 1) acc += __shfl_xor(acc, mm);
          acc *= sl2;
          const float mn = fmaxf(m, acc);
          const float alpha =
              m == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
          const float pr = __builtin_amdgcn_exp2f(acc - mn);
          m = mn;
          l = l * alpha + pr;
          #pragma unroll
          for (int d = 0; d < DPL; ++d)
            o[d] = o[d] * alpha + pr * to_f<T>(r[D + lane * DPL + d]);
        }
      }
      __syncthreads();
    }
    if (active) {
      #pragma unroll
      for (int d = 0; d < DPL; ++d)
        o[d] *= sign_of(v_signs, lane * DPL + d);
      #pragma unroll
      for (int h = 1; h < DPL; h <<= 1) {
        #pragma unroll
        for (int d = 0; d < DPL; ++d) {
          if ((d & h) == 0) {
            const float a = o[d], b = o[d + h];
            o[d] = a + b;
            o[d + h] = a - b;
          }
        }
      }
      #pragma clang loop unroll(disable)
      for (int mm = 1; mm <= 16; mm <<= 1) {
        const bool hi = (lane & mm) != 0;
        #pragma unroll
        for (int d = 0; d < DPL; ++d) {
          const float pp = __shfl_xor(o[d], mm);
          o[d] = hi ? pp - o[d] : o[d] + pp;
        }
      }
      #pragma unroll
      for (int d = 0; d < DPL; ++d) o[d] *= 0.0625f;
      float* op = mid_o + (int64_t)qi * smo + (int64_t)head * smh +
                  (int64_t)split * sms;
      #pragma unroll
      for (int d = 0; d < DPL; ++d) op[lane * DPL + d] = o[d];
      if (lane == 0) {
        op[D] = n > 0 ? m : -INFINITY;
        op[D + 1] = l;
      }
    }
    __syncthreads();
  }
  #endif
}

template <typename T>
__global__ __launch_bounds__(64) void window_mfma_kernel(
    const T* __restrict__ query, const int* __restrict__ positions,
    const int* __restrict__ q_to_req, const int* __restrict__ block_table,
    const int* __restrict__ indices, const T* __restrict__ wtab,
    const int* __restrict__ wtags, int wmask, const T* __restrict__ stab,
    const int* __restrict__ stags, int smask, float* __restrict__ mid_o,
    const int* __restrict__ v_signs, float sm_scale, int split, int topk,
    int64_t sidx, int block_size, int bshift, int max_blocks, int num_reqs,
    int num_phys_blocks, int hq, int hkv, int64_t sq0, int64_t sq1,
    int64_t smo, int64_t smh, int64_t sms) {
  window_mfma_block<T>(
      query, positions, q_to_req, block_table, indices, wtab, wtags, wmask,
      stab, stags, smask, mid_o, v_signs, sm_scale, split, topk, sidx,
      block_size, bshift, max_blocks, num_reqs, num_phys_blocks, hq, hkv, sq0,
      sq1, smo, smh, sms, (int)blockIdx.x, (int)blockIdx.y);
}

template <int VB, bool KC, bool LOQ, typename QT>
__global__ __launch_bounds__(64) void decode_mfma_sparse(
    const QT* __restrict__ Q, const uint8_t* __restrict__ cache,
    const int* __restrict__ block_table, const int* __restrict__ q_to_req,
    const int* __restrict__ indices, float* __restrict__ mid_o,
    const int* __restrict__ k_signs, const int* __restrict__ qpos,
    const int* __restrict__ wtags, int wmask, const int* __restrict__ stags,
    int smask, float sm_scale, int num_q, int num_q_heads, int num_kv_heads,
    int block_size, int bshift, int max_blocks, int num_reqs,
    int num_phys_blocks, int ns,
    int tps, int64_t sidx, int topk, int64_t sq0, int64_t sq1, int64_t scb,
    int64_t sch, int64_t sct, int64_t smo, int64_t smh, int64_t sms,
    const QT* __restrict__ wtab, const QT* __restrict__ stab,
    const int* __restrict__ v_signs, int win_blocks) {
  #ifndef OCTAVE_MFMA_STUB
  // Exact-window blocks ride along only in the hi+lo 4/3-bit-K decode
  // instantiations; the single-int8 prefill and compact-K kernels keep their
  // own register budget and launch window_mfma_kernel separately.
  if constexpr (LOQ && !KC) {
    if (win_blocks > 0 && (int)blockIdx.x < win_blocks) {
      const int wq = (int)blockIdx.x % num_q;
      const int wkv = (int)blockIdx.x / num_q;
      window_compact_block<QT>(
          Q, qpos, q_to_req, block_table, indices, wtab, wtags, wmask, stab,
          stags, smask, mid_o, v_signs, sm_scale, ns, topk, sidx, block_size,
          bshift, max_blocks, num_reqs, num_phys_blocks, num_q_heads,
          num_kv_heads, sq0, sq1, smo, smh, sms, wq, wkv);
      return;
    }
  }
  using F = Format<VB, KC>;
  constexpr int NG = KC ? 1 : 4;
  constexpr int kMaxTlist = 512;
  __shared__ int s_ntiles;
  __shared__ int s_tlist[kMaxTlist];
  const int lane = threadIdx.x & 63;
  const int col = lane & 15, gq = lane >> 4;
  const int unit = (int)blockIdx.x - win_blocks;
  const int si = unit % ns;
  const int tmp = unit / ns;
  const int kvh = tmp % num_kv_heads;
  const int qi = tmp / num_kv_heads;
  if (qi >= num_q) return;
  const int hpk = num_q_heads / num_kv_heads;
  const int qv = col;
  const bool qlive = col < hpk;
  const float sm_log2 = sm_scale * 1.4426950408889634f / LUT_ONE;

  const int req_raw = q_to_req[qi];
  const bool req_ok = req_raw >= 0 && req_raw < num_reqs;
  const int req = req_ok ? req_raw : 0;
  const int qpos_i = wtags ? qpos[qi] : 0;
  const int* irow = indices + (int64_t)qi * sidx;
  const uint8_t* cache_h = cache + (int64_t)kvh * sch;
  const int* btrow = block_table + (int64_t)req * max_blocks;
  const int start = si * tps;
  const int end = min(start + tps, topk);
  auto write_empty = [&]() {
    if (qlive && gq == 0) {
      float* op = mid_o + (int64_t)qi * smo +
                  (int64_t)(kvh * hpk + qv) * smh + (int64_t)si * sms;
      op[D] = -INFINITY;
      op[D + 1] = 0.0f;
    }
  };
  if (start >= end) {
    write_empty();
    return;
  }
  // A short sequence often pads the selected-index row with -1; skip a split
  // that has no selected position before staging its query at all.
  if (wtags && qpos_i + 1 < topk) {
    bool any = false;
    for (int p = start + lane; p < end; p += 64)
      if (irow[p] >= 0) any = true;
    if (__ballot(any) == 0) {
      write_empty();
      return;
    }
  }
  // Compact the non-empty 16-token tiles of this split (indices >= 0) so the
  // tile loop never pays a serialised index load on a -1-padded tile.
  const int mt = (end - start + 15) / 16;
  if (lane == 0) s_ntiles = 0;
  __syncthreads();
  for (int t0 = 0; t0 < mt; t0 += 16) {
    int v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tile = t0 + 4 * k + (lane >> 4);
      const int pos = start + tile * 16 + (lane & 15);
      v[k] = (tile < mt && pos < end) ? irow[pos] : -1;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tile = t0 + 4 * k + (lane >> 4);
      const bool in = tile < mt;
      const int t = in ? v[k] : -1;
      const bool hit = t >= 0;
      const int d = qpos_i - t;
      const bool cand =
          hit && ((d >= 0 && d < kWindow) || (t >= 0 && t < kSinks));
      const unsigned long long m = __ballot(hit);
      const unsigned long long mc = __ballot(cand);
      unsigned long long mtg = 0;
      bool need = false;
      if (wtags) {
        #pragma unroll
        for (int q = 0; q < 4; ++q)
          if (((mc >> (16 * q)) & 0xFFFFull) == 0xFFFFull) need = true;
      }
      if (need) {
        bool tg = false;
        if (cand) {
          const int lb = (bshift >= 2) ? (t >> bshift) : (t / block_size);
          if (lb < max_blocks) {
            const int pb = btrow[lb];
            if (pb >= 0 && pb < num_phys_blocks) {
              const int slot = pb * block_size + (t - lb * block_size);
              if (d >= 0 && d < kWindow && wtags[slot & wmask] == slot)
                tg = true;
              else if (t < kSinks && stags[slot & smask] == slot)
                tg = true;
            }
          }
        }
        mtg = __ballot(tg);
      }
      if (in && (lane & 15) == 0) {
        const int shift = 16 * (lane >> 4);
        const unsigned long long gm = (m >> shift) & 0xFFFFull;
        if (gm) {
          bool skip = false;
          if (need && ((mc >> shift) & 0xFFFFull) == 0xFFFFull &&
              ((mtg >> shift) & 0xFFFFull) == 0xFFFFull)
            skip = true;
          if (!skip) {
            const int p = atomicAdd(&s_ntiles, 1);
            if (p < kMaxTlist) s_tlist[p] = tile;
          }
        }
      }
    }
  }
  __syncthreads();

  // Load this lane's 64 query values: dims 64 b + 16 gq .. + 15 of the
  // rotated query, then rotate in place (64-dim blocks for block K, one
  // 256-dim block for compact K). The 4 gq lanes of a query share the
  // transform through xor 16 / 32; col is invariant under those shuffles.
  float x[64];
  {
    const int qhead = kvh * hpk + (qlive ? col : 0);
    const QT* qrow =
        Q + (int64_t)qi * sq0 + (int64_t)qhead * sq1;
    // dim = 64 b + 16 gq + e (e < 16): the two sign words a lane needs for a
    // block are 2 b + (gq >> 1), and the 16 dims load as two uint4.
    int ksw[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) ksw[b] = k_signs[2 * b + (gq >> 1)];
    const int sbit = 16 * (gq & 1);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      if (qlive) {
        const QT* qb = qrow + 64 * b + 16 * gq;
        const uint4 u0 = *(const uint4*)qb;
        const uint4 u1 = *(const uint4*)(qb + 8);
        const uint32_t ws[8] = {u0.x, u0.y, u0.z, u0.w,
                                u1.x, u1.y, u1.z, u1.w};
        const int word = ksw[b];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float f0, f1;
          if constexpr (std::is_same_v<QT, __hip_bfloat16>) {
            f0 = __uint_as_float(ws[k] << 16);
            f1 = __uint_as_float(ws[k] & 0xFFFF0000u);
          } else {
            f0 = __half2float(
                __ushort_as_half((unsigned short)(ws[k] & 0xFFFFu)));
            f1 = __half2float(
                __ushort_as_half((unsigned short)(ws[k] >> 16)));
          }
          const int bit = sbit + 2 * k;
          x[16 * b + 2 * k] = ((word >> bit) & 1) ? -f0 : f0;
          x[16 * b + 2 * k + 1] = ((word >> (bit + 1)) & 1) ? -f1 : f1;
        }
      } else {
        #pragma unroll
        for (int e = 0; e < 16; ++e) x[16 * b + e] = 0.0f;
      }
    }
    if constexpr (!KC) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int hh = 1; hh < 16; hh <<= 1) {
          #pragma unroll
          for (int e = 0; e < 16; ++e)
            if ((e & hh) == 0) {
              const float a = x[16 * b + e];
              const float c = x[16 * b + e + hh];
              x[16 * b + e] = a + c;
              x[16 * b + e + hh] = a - c;
            }
        }
      }
      #pragma unroll
      for (int mm = 16; mm <= 32; mm <<= 1) {
        const bool hi = lane & mm;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          const float o = __shfl_xor(x[i], mm);
          x[i] = hi ? o - x[i] : x[i] + o;
        }
      }
      #pragma unroll
      for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
    } else {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int hh = 1; hh < 16; hh <<= 1) {
          #pragma unroll
          for (int e = 0; e < 16; ++e)
            if ((e & hh) == 0) {
              const float a = x[16 * b + e];
              const float c = x[16 * b + e + hh];
              x[16 * b + e] = a + c;
              x[16 * b + e + hh] = a - c;
            }
        }
      }
      #pragma unroll
      for (int e = 0; e < 16; ++e) {
        #pragma unroll
        for (int hh = 1; hh < 4; hh <<= 1) {
          #pragma unroll
          for (int b = 0; b < 4; ++b)
            if ((b & hh) == 0) {
              const float a = x[16 * b + e];
              const float c = x[16 * (b + hh) + e];
              x[16 * b + e] = a + c;
              x[16 * (b + hh) + e] = a - c;
            }
        }
      }
      #pragma unroll
      for (int mm = 16; mm <= 32; mm <<= 1) {
        const bool hi = lane & mm;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          const float o = __shfl_xor(x[i], mm);
          x[i] = hi ? o - x[i] : x[i] + o;
        }
      }
      #pragma unroll
      for (int i = 0; i < 64; ++i) x[i] *= 0.0625f;
    }
  }

  const int qv_live = qv;
  constexpr int QN = OCTAVE_MFMA_K16 ? 16 : 8;
  constexpr int QE = OCTAVE_MFMA_K16 ? 4 : 8;
  long Qh_l[QN], Ql_l[LOQ ? QN : 1];
  int Qh_i[QN], Ql_i[LOQ ? QN : 1];
  float qsc;
  float qscb[4] = {0.f, 0.f, 0.f, 0.f};
  {
    // LOQ keeps the hi+lo query split for decode accuracy; the prefill path
    // drops the low byte and scales each 64-dim K block on its own.
    if constexpr (LOQ) {
      float qmax = 1e-20f;
      #pragma unroll
      for (int i = 0; i < 64; ++i) qmax = fmaxf(qmax, fabsf(x[i]));
      qmax = qmax4(qmax);
      const float inv = 127.0f / qmax;
      qsc = qmax * (1.0f / 127.0f);
      #pragma unroll
      for (int st = 0; st < QN; ++st) {
        uint64_t wh = 0, wl = 0;
        #pragma unroll
        for (int e = 0; e < QE; ++e) {
          const float y = x[QE * st + e] * inv;
          const float h = rintf(y);
          const int lo = max(-127, min(127, (int)rintf((y - h) * 256.0f)));
          wh |= (uint64_t)(uint8_t)(int8_t)(int)h << (8 * e);
          wl |= (uint64_t)(uint8_t)(int8_t)lo << (8 * e);
        }
        if constexpr (OCTAVE_MFMA_K16) {
          Qh_i[st] = (int)(uint32_t)wh;
          Ql_i[st] = (int)(uint32_t)wl;
        } else {
          Qh_l[st] = (long)wh;
          Ql_l[st] = (long)wl;
        }
      }
    } else {
      if constexpr (!KC) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          float qmax = 1e-20f;
          #pragma unroll
          for (int e = 0; e < 16; ++e)
            qmax = fmaxf(qmax, fabsf(x[16 * b + e]));
          qmax = qmax4(qmax);
          qscb[b] = qmax * (1.0f / 127.0f);
          const float inv = 127.0f / qmax;
          #pragma unroll
          for (int st = 4 * b; st < 4 * b + 4; ++st) {
            uint64_t wh = 0;
            #pragma unroll
            for (int e = 0; e < QE; ++e) {
              const float h = rintf(x[QE * st + e] * inv);
              wh |= (uint64_t)(uint8_t)(int8_t)(int)h << (8 * e);
            }
            if constexpr (OCTAVE_MFMA_K16)
              Qh_i[st] = (int)(uint32_t)wh;
            else
              Qh_l[st] = (long)wh;
          }
        }
      } else {
        float qmax = 1e-20f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) qmax = fmaxf(qmax, fabsf(x[i]));
        qmax = qmax4(qmax);
        qsc = qmax * (1.0f / 127.0f);
        const float inv = 127.0f / qmax;
        #pragma unroll
        for (int st = 0; st < QN; ++st) {
          uint64_t wh = 0;
          #pragma unroll
          for (int e = 0; e < QE; ++e) {
            const float h = rintf(x[QE * st + e] * inv);
            wh |= (uint64_t)(uint8_t)(int8_t)(int)h << (8 * e);
          }
          if constexpr (OCTAVE_MFMA_K16)
            Qh_i[st] = (int)(uint32_t)wh;
          else
            Qh_l[st] = (long)wh;
        }
      }
    }
  }
  const float smq = sm_log2 * qsc * (1.0f / 256.0f);

  float m = -INFINITY, l = 0.0f, cp = 0.0f;
  f4v O[16];
  #pragma unroll
  for (int c = 0; c < 16; ++c) O[c] = (f4v){0, 0, 0, 0};

  auto lookup = [&](int pos, bool& ok) {
    ok = false;
    if (!req_ok || pos < 0 || pos >= end) return (const uint8_t*)cache_h;
    const int t = irow[pos];
    if (t < 0) return (const uint8_t*)cache_h;
    const int lb = (bshift >= 2) ? (t >> bshift) : (t / block_size);
    if (lb >= max_blocks) return (const uint8_t*)cache_h;
    const int pb = btrow[lb];
    if (pb < 0 || pb >= num_phys_blocks) return (const uint8_t*)cache_h;
    const int off = t - lb * block_size;
    if (wtags) {
      const int d = qpos_i - t;
      if (d >= 0 && d < kWindow) {
        const int slot = pb * block_size + off;
        if (wtags[slot & wmask] == slot) return (const uint8_t*)cache_h;
      }
      if (t < kSinks) {
        const int slot = pb * block_size + off;
        if (stags[slot & smask] == slot) return (const uint8_t*)cache_h;
      }
    }
    ok = true;
    return (const uint8_t*)(cache_h + (int64_t)pb * scb +
                            (int64_t)off * sct);
  };

  if (start < end) {
    constexpr int NB3 = KC ? 4 : 3;
    uint2 kr = {0, 0};
    uint2 kn[NB3];
    uint2 vr[4];
    uint32_t sa[4], sb[4], sv[4];
    const uint8_t* tok_ptr;
    unsigned rowmask;
    auto shfl64 = [&](const uint8_t* p, int src) {
      const uint64_t u = (uint64_t)p;
      const uint32_t lo = __shfl((uint32_t)u, src, 64);
      const uint32_t hi = __shfl((uint32_t)(u >> 32), src, 64);
      return (const uint8_t*)(((uint64_t)hi << 32) | lo);
    };
    // One metadata lookup for the 16 token positions (lane & 15), then the
    // pointers travel through wave shuffles: 1 lookup per tile instead of 5.
    auto lookup_tile = [&](int base, const uint8_t*& tp, bool& ok) {
      tp = lookup(base + (lane & 15), ok);
    };
    auto load_tile_from = [&](const uint8_t* tp, bool t_ok) {
      tok_ptr = tp;
      const uint8_t* pk = shfl64(tok_ptr, col);
      const bool kok = __shfl((int)t_ok, col, 64) != 0;
      if constexpr (!KC)
        kr = kok ? *(const uint2*)(pk + 8 * gq) : (uint2){0, 0};
      else
        kr = (uint2){0, 0};
      #pragma unroll
      for (int b = 0; b < NB3; ++b) {
        kn[b].x = kok
                      ? *(const uint32_t*)(pk + F::OFF_KN + 16 * b + 4 * gq)
                      : 0u;
        kn[b].y =
            kok ? (*(const uint32_t*)(pk + F::OFF_KN + F::KN / 4 + 8 * b +
                                     4 * (gq >> 1)) >>
                   (4 * (gq & 1)))
                : 0u;
      }
      rowmask = 0;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int si = 4 * gq + e;
        const uint8_t* pr = shfl64(tok_ptr, si);
        const bool ok = __shfl((int)t_ok, si, 64) != 0;
        if (!ok) {
          sa[e] = sb[e] = sv[e] = 0u;
          continue;
        }
        rowmask |= 1u << e;
        const uint8_t* ps = pr + F::OFF_SC;
        if constexpr (KC) {
          sa[e] = *(const uint32_t*)ps;
          sb[e] = 0;
          sv[e] = sa[e] >> 16;
        } else {
          const uint2 u = *(const uint2*)ps;
          sa[e] = u.x;
          sb[e] = u.y;
          sv[e] = *(const uint16_t*)(ps + 8);
        }
      }
    };
    auto load_v = [&]() {
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        // The shuffle must be executed by all lanes (a divergent shuffle
        // leaves lanes reading undefined sources). The pointer is always a
        // valid slot (cache_h fallback) even when the token is masked.
        const uint8_t* p = shfl64(tok_ptr, 4 * gq + e) + F::OFF_V;
        uint2 rawv;
        if constexpr (VB == 4) {
          rawv = *(const uint2*)(p + 8 * col);
        } else {
          rawv.x = *(const uint32_t*)(p + 4 * col);
          rawv.y = *(const uint32_t*)(p + D / 4 + 4 * (col >> 1)) >>
                   (4 * (col & 1));
        }
        vr[e] = (rowmask & (1u << e)) ? rawv : (uint2){0, 0};
      }
    };
    auto codes4 = [&](uint2 raw, int s) -> uint32_t {
      const uint32_t wd = s < 2 ? raw.x : raw.y;
      return (wd >> (4 * (s & 1))) & 0x0F0F0F0Fu;
    };
    auto codes3 = [&](uint2 raw, int s) -> uint32_t {
      return ((raw.x >> (2 * s)) & 0x03030303u) |
             (((raw.y >> s) & 0x01010101u) << 2);
    };
    auto k_bytes = [&](int b, int s) -> uint32_t {
      return (!KC && b == 0) ? lut4_fast<false>(codes4(kr, s))
                             : octave::lut3(codes3(kn[KC ? b : b - 1], s));
    };
    auto v_bytes = [&](uint2 raw, int s) -> uint32_t {
      if constexpr (VB == 4)
        return lut4_fast<true>(codes4(raw, s));
      else
        return __builtin_amdgcn_perm(octave::LUT3_HI ^ X, octave::LUT3_LO ^ X,
                                     codes3(raw, s));
    };

    const int ntiles = min(s_ntiles, mt);
    if (ntiles > 0) {
      const uint8_t* cur_tp = nullptr;
      bool cur_ok = false;
      lookup_tile(start + s_tlist[0] * 16, cur_tp, cur_ok);
      load_tile_from(cur_tp, cur_ok);
    }
    for (int ti = 0; ti < ntiles; ++ti) {
      const bool next = ti + 1 < ntiles;
      const uint8_t* nxt_tp = nullptr;
      bool nxt_ok = false;
      if (next) lookup_tile(start + s_tlist[ti + 1] * 16, nxt_tp, nxt_ok);
      i4v Sh[NG], Sl[LOQ ? NG : 1];
      #pragma unroll
      for (int g = 0; g < NG; ++g) Sh[g] = (i4v){0, 0, 0, 0};
      if constexpr (LOQ) {
        #pragma unroll
        for (int g = 0; g < NG; ++g) Sl[g] = (i4v){0, 0, 0, 0};
      }
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int g = KC ? 0 : b;
        if constexpr (OCTAVE_MFMA_K16) {
          #pragma unroll
          for (int h = 0; h < 4; ++h) {
            const int a = (int)k_bytes(b, h);
            Sh[g] = __builtin_amdgcn_mfma_i32_16x16x16i8(
                a, Qh_i[4 * b + h], Sh[g], 0, 0, 0);
            if constexpr (LOQ)
              Sl[g] = __builtin_amdgcn_mfma_i32_16x16x16i8(
                  a, Ql_i[4 * b + h], Sl[g], 0, 0, 0);
          }
        } else {
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const long a = (long)(((uint64_t)k_bytes(b, 2 * h + 1) << 32) |
                                  k_bytes(b, 2 * h));
            Sh[g] = __builtin_amdgcn_mfma_i32_16x16x32_i8(
                a, Qh_l[2 * b + h], Sh[g], 0, 0, 0);
            if constexpr (LOQ)
              Sl[g] = __builtin_amdgcn_mfma_i32_16x16x32_i8(
                  a, Ql_l[2 * b + h], Sl[g], 0, 0, 0);
          }
        }
      }
      auto dot = [&](int g, int e) {
        if constexpr (LOQ)
          return (float)(Sh[g][e] * 256 + Sl[g][e]);
        else
          return (float)Sh[g][e];
      };
      load_v();
      float sc[4];
      float mloc = -INFINITY;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = (rowmask & (1u << e)) != 0;
        float v;
        if constexpr (LOQ) {
          if constexpr (KC) {
            v = lo16(sa[e]) * dot(0, e);
          } else {
            v = lo16(sa[e]) * dot(0, e) + hi16(sa[e]) * dot(1, e) +
                lo16(sb[e]) * dot(2, e) + hi16(sb[e]) * dot(3, e);
          }
          v *= smq;
        } else {
          if constexpr (KC) {
            v = lo16(sa[e]) * (qsc * dot(0, e));
          } else {
            v = lo16(sa[e]) * (qscb[0] * dot(0, e)) +
                hi16(sa[e]) * (qscb[1] * dot(1, e)) +
                lo16(sb[e]) * (qscb[2] * dot(2, e)) +
                hi16(sb[e]) * (qscb[3] * dot(3, e));
          }
          v *= sm_log2;
        }
        sc[e] = ok ? v : -INFINITY;
        mloc = fmaxf(mloc, sc[e]);
      }
      const float mn = fmaxf(m, qmax4(mloc));
      float alpha = 1.0f;
      if (mn > m)
        alpha = (m == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f(m - mn);
      m = mn;
      h4v pb;
      float psum = 0.0f, lsum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float p =
            sc[e] == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(sc[e] - mn);
        lsum += p;
        const _Float16 hp = (_Float16)(p * lo16(sv[e]) * PSCALE);
        psum += (float)hp;
        pb[e] = hp;
      }
      l = l * alpha + lsum;
      cp = cp * alpha + psum;
      #pragma unroll
      for (int c = 0; c < 16; ++c) O[c] *= alpha;
      if (next) load_tile_from(nxt_tp, nxt_ok);
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4], t[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) a[e] = v_bytes(vr[e], s);
        tr4(a[0], a[1], a[2], a[3], t);
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          const h4v A = bytes_to_h4(t[d]);
          O[4 * s + d] = __builtin_amdgcn_mfma_f32_16x16x16f16(
              A, pb, O[4 * s + d], 0, 0, 0);
        }
      }
    }
  }

  l = qsum4(l);
  cp = qsum4(cp);
  if (qlive) {
    float* op = mid_o + (int64_t)(qi) * smo +
                (int64_t)(kvh * hpk + qv_live) * smh + (int64_t)si * sms;
    const bool any = m != -INFINITY;
    const float corr = 1152.0f * cp;
    constexpr float kOut = 1.0f / (PSCALE * LUT_ONE);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      float* dp = op + 16 * (4 * gq + e);
      #pragma unroll
      for (int c = 0; c < 16; c += 4) {
        float4 v;
        v.x = any ? (O[c][e] - corr) * kOut : 0.0f;
        v.y = any ? (O[c + 1][e] - corr) * kOut : 0.0f;
        v.z = any ? (O[c + 2][e] - corr) * kOut : 0.0f;
        v.w = any ? (O[c + 3][e] - corr) * kOut : 0.0f;
        *(float4*)(dp + c) = v;
      }
    }
    if (gq == 0) {
      op[D] = m;
      op[D + 1] = l;
    }
  }
  #endif  // OCTAVE_MFMA_STUB
}

// ===========================================================================
// Exact window (recent 64 + 4 sinks, BF16/fp16 shadow tables) on MFMA fp16.
// One wave per (query row, KV head): the 8 query heads ride the 16 MFMA
// columns, the up-to-128 selected window tokens are gathered by a block scan
// and processed 16 tokens per tile. Output is written in the rotated V space
// like the portable window kernel, so the shared reduce undoes the rotation.
// ===========================================================================
// Split combine for gfx942: grid (num_q, num_q_heads), 16 waves. Thread t
// weighs split t; wave w sums splits w, w + 16, ... four at a time over
// dims 4 lane .. + 3; wave 0 adds the 16 partials and undoes the 256-dim V
// rotation in registers (two in-lane stages, six shuffle stages).
template <typename OutT>
__global__ __launch_bounds__(1024) void reduce_mfma(
    const float* __restrict__ mid_o, OutT* __restrict__ out,
    const int* __restrict__ v_signs, int num_splits, int64_t smo, int64_t smh,
    int64_t sms, int64_t soo, int64_t soh) {
  #ifndef OCTAVE_MFMA_STUB
  __shared__ float sw[1024], swm[16], swl[16];
  __shared__ __attribute__((aligned(16))) float so[16][D];
  const int qi = blockIdx.x, hi = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
  const float* base = mid_o + qi * smo + hi * smh;

  const float ms = tid < num_splits ? base[tid * sms + D] : -INFINITY;
  const float ls = tid < num_splits ? base[tid * sms + D + 1] : 0.0f;
  float m = ms;
    #pragma unroll
  for (int k = 1; k < 64; k <<= 1) m = fmaxf(m, __shfl_xor(m, k));
  if (lane == 0) swm[w] = m;
  __syncthreads();
  float mg = swm[0];
    #pragma unroll
  for (int i = 1; i < 16; ++i) mg = fmaxf(mg, swm[i]);
  const float a = ms == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(ms - mg);
  sw[tid] = a;
  float l = ls * a;
    #pragma unroll
  for (int k = 1; k < 64; k <<= 1) l += __shfl_xor(l, k);
  if (lane == 0) swl[w] = l;
  __syncthreads();

  float4 o = {0, 0, 0, 0};
  for (int s0 = w; s0 < num_splits; s0 += 64) {
    float4 x[4];
    float as[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int s = s0 + 16 * u;
      as[u] = s < num_splits ? sw[s] : 0.0f;
      x[u] = s < num_splits ? *(const float4*)(base + s * sms + 4 * lane)
                            : make_float4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      // Splits without tokens weigh zero; their O was never written.
      o.x += as[u] == 0.0f ? 0.0f : x[u].x * as[u];
      o.y += as[u] == 0.0f ? 0.0f : x[u].y * as[u];
      o.z += as[u] == 0.0f ? 0.0f : x[u].z * as[u];
      o.w += as[u] == 0.0f ? 0.0f : x[u].w * as[u];
    }
  }
  *(float4*)&so[w][4 * lane] = o;
  __syncthreads();
  if (w != 0) return;
  float x[4] = {0, 0, 0, 0};
    #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float4 v = *(const float4*)&so[i][4 * lane];
    x[0] += v.x;
    x[1] += v.y;
    x[2] += v.z;
    x[3] += v.w;
  }
  float lg = 0.0f;
    #pragma unroll
  for (int i = 0; i < 16; ++i) lg += swl[i];
  {
    const float a0 = x[0] + x[1], a1 = x[0] - x[1];
    const float a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2;
    x[1] = a1 + a3;
    x[2] = a0 - a2;
    x[3] = a1 - a3;
  }
    #pragma unroll
  for (int mk = 1; mk < 64; mk <<= 1) {
    const bool hi_lane = lane & mk;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor(x[i], mk);
      x[i] = hi_lane ? p - x[i] : x[i] + p;
    }
  }
  const float inv_l = lg > 0.f ? 0.0625f / lg : 0.f;
  OutT* op = out + qi * soo + hi * soh + 4 * lane;
    #pragma unroll
  for (int i = 0; i < 4; ++i)
    op[i] = (OutT)(x[i] * sign_of(v_signs, 4 * lane + i) * inv_l);
  #endif  // OCTAVE_MFMA_STUB
}

}  // namespace octave_mfma

// Split combine on gfx942; false when the shape is not covered.
bool octave_reduce_mfma(torch::Tensor out, torch::Tensor mid_o,
                        torch::Tensor v_signs, int num_splits,
                        cudaStream_t stream) {
  using namespace octave_mfma;
  // 1024 threads per (query, head) pay off while those blocks alone cannot
  // fill the GPU; big batches keep the 256-thread kernel.
  static const int max_blocks =
      2 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  if (num_splits > 1024 || out.size(0) * out.size(1) > max_blocks ||
      out.size(2) != D || out.stride(2) != 1 || mid_o.stride(3) != 1)
    return false;
  dim3 grid(out.size(0), out.size(1));
  if (out.dtype() == at::kBFloat16)
    reduce_mfma<__hip_bfloat16><<<grid, 1024, 0, stream>>>(
        mid_o.data_ptr<float>(), (__hip_bfloat16*)out.data_ptr(),
        v_signs.data_ptr<int>(), num_splits, mid_o.stride(0), mid_o.stride(1),
        mid_o.stride(2), out.stride(0), out.stride(1));
  else
    reduce_mfma<half><<<grid, 1024, 0, stream>>>(
        mid_o.data_ptr<float>(), (half*)out.data_ptr(), v_signs.data_ptr<int>(),
        num_splits, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        out.stride(0), out.stride(1));
  return true;
}

constexpr int kMfmaSplits = 256;
constexpr int kMfmaMinTps = 32;
constexpr int kMfmaNw = 4;

// Launches the MFMA decode when the shape is covered; returns the number of
// splits it wrote, or 0 when the caller must use its own kernel. Dense only.
int octave_decode_mfma(torch::Tensor query, torch::Tensor cache,
                       torch::Tensor block_table, torch::Tensor q_to_req,
                       torch::Tensor q_to_klen, torch::Tensor mid_o,
                       torch::Tensor k_signs, double sm_scale,
                       int64_t num_kv_splits, int64_t fmt,
                       int64_t query_group) {
  using namespace octave_mfma;
  const int num_q = query.size(0);
  const int num_q_heads = query.size(1);
  const int num_kv_heads = cache.size(1);
  const int hpk = num_q_heads / num_kv_heads;
  const int QG = query_group > 1 ? 4 : 1;
  const int slot = fmt == 4   ? octave::Format<4, false>::SLOT
                   : fmt == 3 ? octave::Format<3, false>::SLOT
                              : octave::Format<3, true>::SLOT;
  // The head stride is only read for kv head > 0; a single KV head tolerates
  // the BLNHC layout, where the head axis sits next to the slot (stride 248).
  const bool eligible =
      query.size(2) == D && query.stride(2) == 1 && hpk * QG <= 32 &&
      cache.size(2) % 16 == 0 &&
      cache.stride(2) % (fmt & octave::kCompactFlag ? 4 : 8) == 0 &&
      cache.stride(2) == slot &&
      (num_kv_heads == 1 || cache.stride(1) % 16 == 0) &&
      cache.stride(0) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0 &&
      num_kv_splits >= 1;
  if (!eligible) return 0;
  const int nrt = std::min(num_q, QG) * hpk > 16 ? 2 : 1;
  // Enough splits for ~two resident waves per SIMD, no more: every extra
  // split is another partial for the reduction to read.
  static const int target_waves =
      8 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int groups = std::max(1, (num_q + QG - 1) / QG) * num_kv_heads * nrt;
  const int ns =
      std::min<int>({kMfmaSplits, (int)num_kv_splits,
                     std::max(1, (target_waves + groups - 1) / groups)});
  if (num_q == 0) return ns;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int spb = kMfmaNw / nrt;
  dim3 grid((num_q + QG - 1) / QG, num_kv_heads, (ns + spb - 1) / spb);
  #define SQM_G(B, KC, G, T)                                                   \
    decode_mfma<B, KC, kMfmaNw, G, T><<<grid, 64 * kMfmaNw, 0, stream>>>(      \
        (const T*)query.data_ptr(), (const uint8_t*)cache.data_ptr(),          \
        block_table.data_ptr<int>(), q_to_req.data_ptr<int>(),                 \
        q_to_klen.data_ptr<int>(), mid_o.data_ptr<float>(),                    \
        k_signs.data_ptr<int>(), (float)sm_scale, num_q, num_q_heads,          \
        num_kv_heads, cache.size(2), block_table.size(1), block_table.size(0), \
        cache.size(0), ns, kMfmaMinTps, nrt, query.stride(0), query.stride(1), \
        cache.stride(0), cache.stride(1), cache.stride(2), mid_o.stride(0),    \
        mid_o.stride(1), mid_o.stride(2))
  #define SQM(B, KC, T)     \
    do {                    \
      if (QG == 4)          \
        SQM_G(B, KC, 4, T); \
      else                  \
        SQM_G(B, KC, 1, T); \
    } while (0)
  const bool bf = query.dtype() == at::kBFloat16;
  if (fmt == 4) {
    if (bf)
      SQM(4, false, __hip_bfloat16);
    else
      SQM(4, false, half);
  } else if (fmt == 3) {
    if (bf)
      SQM(3, false, __hip_bfloat16);
    else
      SQM(3, false, half);
  } else {
    if (bf)
      SQM(3, true, __hip_bfloat16);
    else
      SQM(3, true, half);
  }
  #undef SQM
  #undef SQM_G
  return ns;
}


// Sparse QSA decode/prefill on MFMA (gfx90a CDNA2 and gfx942 CDNA3).
// Returns the number of packed splits written, or 0 if the shape is not
// covered (caller then falls back to the portable tier).
int octave_decode_mfma_sparse(torch::Tensor query, torch::Tensor cache,
                              torch::Tensor block_table,
                              torch::Tensor q_to_req, torch::Tensor indices,
                              torch::Tensor mid_o, torch::Tensor k_signs,
                              double sm_scale, int64_t num_kv_splits,
                              int64_t fmt, const int* qpos, const int* wtags,
                              int wmask, const int* stags, int smask,
                              bool single_q, const void* wtab,
                              const void* stab, const int* v_signs,
                              bool fuse_window, bool* fused_out) {
  using namespace octave_mfma;
  if (fused_out) *fused_out = false;
  const int num_q = query.size(0);
  const int num_q_heads = query.size(1);
  const int num_kv_heads = cache.size(1);
  const int hpk = num_q_heads / num_kv_heads;
  const int slot = fmt == 4   ? octave::Format<4, false>::SLOT
                   : fmt == 3 ? octave::Format<3, false>::SLOT
                              : octave::Format<3, true>::SLOT;
  // This kernel reads the pack with 8-byte loads (uint2/uint32) and only
  // touches the KV head it serves; the BLNHC layout keeps the slot stride at
  // C and puts the (unused for one KV head) head stride at 248, so requiring
  // a 16-byte head stride would reject every serving cache there.
  const int vec_align = (fmt & octave::kCompactFlag) ? 4 : 8;
  const bool eligible =
      query.size(2) == D && query.stride(2) == 1 && hpk <= 16 &&
      num_kv_heads >= 1 && num_kv_splits >= 1 && indices.dim() == 2 &&
      indices.size(1) >= 1 &&
      cache.size(2) % 16 == 0 &&
      cache.stride(2) % vec_align == 0 &&
      cache.stride(2) == slot && cache.stride(1) % vec_align == 0 &&
      cache.stride(0) % vec_align == 0 &&
      reinterpret_cast<uintptr_t>(cache.data_ptr()) % vec_align == 0;
  if (!eligible || num_q == 0) return 0;
  const int topk = (int)indices.size(1);
  // One wave per (query row, KV head, split). Each additional split costs
  // query staging per wave and mid_o traffic for every split, so only pick
  // more splits while they genuinely improve the wave work or fill the
  // machine; cost is in tile-time units on the worst SIMD.
  const int simd = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int groups = std::max(1, num_q * num_kv_heads);
  // 129 splits give one 16-token tile per wave at topk 2051; the previous
  // 128 cap kept the cost model at 65 splits and two tiles for n=1.
  const int max_cand = (int)std::min<int64_t>(num_kv_splits, 256);
  constexpr float kStage = 0.5f;
  const float kSplit = single_q ? 0.007f : 0.005f;
  int ns = 1, tps = (topk + 15) & ~15;
  float best_cost = 1e30f;
  int best_fill = 0;
  for (int cand = 1; cand <= max_cand; ++cand) {
    int tp = (topk + cand - 1) / cand;
    tp = (tp + 15) & ~15;
    const int used = (topk + tp - 1) / tp;
    const int nsa = std::min(cand, used);
    if (nsa < 1) continue;
    const long grid = (long)groups * nsa;
    const long batches = (grid + simd - 1) / simd;
    const long tiles = (tp + 15) / 16;
    // Under two waves per SIMD one wave cannot hide the gather latency.
    const int fill = (int)std::min<long>(grid, 2L * simd);
    const float lat = 1.0f + 0.5f * (1.0f - (float)fill / (float)(2 * simd));
    const float cost = (float)batches * ((float)tiles + kStage) * lat +
                       (float)grid * kSplit;
    if (cost < best_cost - 1e-4f ||
        (cost < best_cost + 1e-4f && fill > best_fill) ||
        (cost < best_cost + 1e-4f && fill == best_fill && nsa < ns)) {
      best_cost = cost;
      best_fill = fill;
      ns = nsa;
      tps = tp;
    }
  }
  if (ns < 1) return 0;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int block_size = (int)cache.size(2);
  const int bshift =
      ((block_size & (block_size - 1)) == 0)
          ? __builtin_ctzll((unsigned long long)block_size)
          : -1;
  static const bool cdna2 = [] {
    const std::string n =
        at::cuda::getCurrentDeviceProperties()->gcnArchName;
    return n.rfind("gfx90a", 0) == 0;
  }();
  bool use_single = cdna2 && single_q;
  const bool compact_k = (fmt & octave::kCompactFlag) != 0;
  const int win_blocks =
      (fuse_window && cdna2 && !use_single && !compact_k && wtab && stab &&
       v_signs)
          ? num_q * num_kv_heads
          : 0;
  if (fused_out) *fused_out = (win_blocks > 0);
  static bool logged[2] = {false, false};
  const int lg = use_single ? 1 : 0;
  if (!logged[lg]) {
    logged[lg] = true;
    fprintf(stderr,
            "[octave] sparse QSA: MFMA CDNA tier decode_mfma_sparse "
            "(arch=%s, ns=%d, tps=%d, topk=%d, %s, win_fused=%d)\n",
            at::cuda::getCurrentDeviceProperties()->gcnArchName, ns,
            tps, topk, use_single ? "single_int8" : "hi_lo",
            win_blocks > 0 ? 1 : 0);
  }
  const dim3 grid((unsigned)(num_q * num_kv_heads * ns + win_blocks));
  #define SQS(B, KC, LQ, T)                                                 \
    decode_mfma_sparse<B, KC, LQ, T><<<grid, 64, 0, stream>>>(             \
        (const T*)query.data_ptr(), (const uint8_t*)cache.data_ptr(),       \
        block_table.data_ptr<int>(), q_to_req.data_ptr<int>(),              \
        indices.data_ptr<int>(), mid_o.data_ptr<float>(),                   \
        k_signs.data_ptr<int>(), qpos, wtags, wmask, stags, smask,          \
        (float)sm_scale, num_q, num_q_heads, num_kv_heads, cache.size(2),   \
        bshift, block_table.size(1), block_table.size(0), cache.size(0),    \
        ns, tps,                                                             \
        indices.stride(0), topk, query.stride(0), query.stride(1),          \
        cache.stride(0), cache.stride(1), cache.stride(2), mid_o.stride(0), \
        mid_o.stride(1), mid_o.stride(2), (const T*)wtab, (const T*)stab,   \
        v_signs, win_blocks)
  #define SQS_D(B, KC, T)                \
    do {                                 \
      if (use_single)                    \
        SQS(B, KC, false, T);            \
      else                               \
        SQS(B, KC, true, T);             \
    } while (0)
  const bool bf = query.dtype() == at::kBFloat16;
  if (fmt == 4) {
    if (bf)
      SQS_D(4, false, __hip_bfloat16);
    else
      SQS_D(4, false, half);
  } else if (fmt == 3) {
    if (bf)
      SQS_D(3, false, __hip_bfloat16);
    else
      SQS_D(3, false, half);
  } else {
    if (bf)
      SQS_D(3, true, __hip_bfloat16);
    else
      SQS_D(3, true, half);
  }
  #undef SQS_D
  #undef SQS
  return ns;
}

// Exact-window attention on MFMA fp16, gfx90a only (the portable window
// kernel stays the path on gfx942/gfx1100). Returns false when not covered.
// True when the exact-window attention can run on the CDNA2 MFMA path. The
// same kernel is either launched on its own (window_mfma_kernel) or fused as
// extra blocks of the sparse decode kernel.
bool octave_window_mfma_eligible(torch::Tensor query, torch::Tensor positions,
                                 torch::Tensor q_to_req,
                                 torch::Tensor block_table,
                                 torch::Tensor indices, torch::Tensor mid_o,
                                 torch::Tensor wtab, torch::Tensor wtags,
                                 torch::Tensor stab, torch::Tensor stags,
                                 torch::Tensor v_signs) {
  using octave::D;
  static const bool cdna2 = [] {
    const std::string name =
        at::cuda::getCurrentDeviceProperties()->gcnArchName;
    return name.rfind("gfx90a", 0) == 0;
  }();
  if (!cdna2) return false;
  const int num_q = query.size(0);
  const int hq = query.size(1);
  const int hkv = wtab.size(1);
  if (num_q == 0 || hkv < 1 || hq % hkv != 0 || hq / hkv > 8) return false;
  return query.dim() == 3 && query.size(2) == D && query.stride(2) == 1 &&
         positions.dtype() == at::kInt && q_to_req.dtype() == at::kInt &&
         indices.dim() == 2 && indices.dtype() == at::kInt &&
         indices.stride(1) == 1 && block_table.dtype() == at::kInt &&
         positions.size(0) >= num_q && q_to_req.size(0) >= num_q &&
         mid_o.dtype() == at::kFloat && mid_o.stride(3) == 1 &&
         mid_o.size(3) >= D + 2 &&
         (query.dtype() == at::kBFloat16 || query.dtype() == at::kHalf) &&
         wtab.dtype() == query.dtype() && stab.dtype() == query.dtype() &&
         wtags.dtype() == at::kInt && stags.dtype() == at::kInt &&
         wtab.size(1) == hkv && wtab.size(2) == 2 * D &&
         wtab.stride(2) == 1 && wtab.stride(1) == 2 * D &&
         wtab.stride(0) == (int64_t)hkv * 2 * D && stab.size(1) == hkv &&
         stab.size(2) == 2 * D && stab.stride(2) == 1 &&
         stab.stride(1) == 2 * D && stab.stride(0) == (int64_t)hkv * 2 * D &&
         v_signs.dtype() == at::kInt;
}

bool octave_window_mfma(torch::Tensor query, torch::Tensor positions,
                        torch::Tensor q_to_req, torch::Tensor block_table,
                        torch::Tensor indices, torch::Tensor mid_o,
                        torch::Tensor wtab, torch::Tensor wtags, int wmask,
                        torch::Tensor stab, torch::Tensor stags, int smask,
                        torch::Tensor v_signs, double sm_scale, int64_t split,
                        int64_t block_size, int64_t num_phys_blocks) {
  using namespace octave_mfma;
  if (!octave_window_mfma_eligible(query, positions, q_to_req, block_table,
                                   indices, mid_o, wtab, wtags, stab, stags,
                                   v_signs))
    return false;
  if (mid_o.size(2) <= split) return false;
  const int num_q = query.size(0);
  const int hq = query.size(1);
  const int hkv = wtab.size(1);
  static bool logged = false;
  if (!logged) {
    logged = true;
    fprintf(stderr,
            "[octave] sparse QSA: MFMA CDNA tier window_mfma (arch=%s, "
            "hq=%d, hkv=%d)\n",
            at::cuda::getCurrentDeviceProperties()->gcnArchName, hq,
            hkv);
  }
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(num_q, hkv);
  const int topk = (int)indices.size(1);
  const int bshift =
      ((block_size & (block_size - 1)) == 0)
          ? __builtin_ctzll((unsigned long long)block_size)
          : -1;
  #define SQW(T)                                                            \
    window_mfma_kernel<T><<<grid, 64, 0, stream>>>(                         \
        (const T*)query.data_ptr(), positions.data_ptr<int>(),              \
        q_to_req.data_ptr<int>(), block_table.data_ptr<int>(),              \
        indices.data_ptr<int>(), (const T*)wtab.data_ptr(),                 \
        wtags.data_ptr<int>(), wmask, (const T*)stab.data_ptr(),            \
        stags.data_ptr<int>(), smask, mid_o.data_ptr<float>(),              \
        v_signs.data_ptr<int>(), (float)sm_scale, (int)split, topk,         \
        indices.stride(0), (int)block_size, bshift, (int)block_table.size(1),       \
        (int)block_table.size(0), (int)num_phys_blocks, hq, hkv,            \
        query.stride(0), query.stride(1), mid_o.stride(0), mid_o.stride(1), \
        mid_o.stride(2))
  if (query.dtype() == at::kBFloat16)
    SQW(__hip_bfloat16);
  else
    SQW(half);
  #undef SQW
  return true;
}

#endif  // USE_ROCM
