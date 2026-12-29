#pragma once
// C352 Softmax-Selector Strict-Additive Per-qt Residual Top-Up & C352 Mask-Diff Diagnostics
// (AF3_FL_SP_PERQT=0|1, AF3_FL_SP_QT_FLOOR_PCT=90, AF3_FL_SP_STATS=0|1).
// Operates directly on C352's exact streamRows_spSoftK softmax weights sW[hf][qt][lane]:
//   - mBase = C352's exact pooled mask (shKeyBase / shAllBase, floorTarget=0)
//   - mNew  = active pooled mask (shKeyNew / shAllNew) + strict-additive per-qt top-up
//             (adds key tiles only for query tiles whose retained softmax mass < floorTarget;
//              never removes any tile from mNew, and when NOFULL=0 never removes any tile from C352).
//   - STATS=true: accumulates exact avgKeep / avgAdded_vs_C352 / avgRemoved_vs_C352 and
//                 per-(qTile, kTile) newly attended tile counts mapped to chain pairs at fold end.
// Zero edits to streamRows_spSoftK or any consumer kernel; STACK:0 LOCAL:0 LDL=0 STL=0 QGMMA=0 IGMMA=0.
#include "common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>

namespace spsoft_perqt_detail {

struct SpwLayPQ { int tiles; bool fit; int pitch, kb, qb, total; };
__host__ __device__ inline SpwLayPQ spwLayPQ(int n) {
  SpwLayPQ l;
  l.tiles = (n + 63) / 64;
  l.fit = l.tiles <= 26;
  l.pitch = (l.fit ? l.tiles * 64 : 512) + 8;
  l.kb = ((l.fit ? l.tiles * 2 : 64) * l.pitch * 2 + 1023) & ~1023;
  l.qb = l.kb + 32768;
  l.total = l.qb + 4096;
  return l;
}

constexpr size_t kStatsWords = 8u + 32u * 32u;  // [0..7] scalar stats + [8..1031] tilePairAdded[qt][kt]

inline unsigned long long* spStatsDev(cudaStream_t stream = STREAM) {
  static LF_TLS unsigned long long* d = nullptr;
  if (!d) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
      return nullptr;
    }
    CK(cudaMalloc(&d, kStatsWords * sizeof(unsigned long long)));
    CK(cudaMemset(d, 0, kStatsWords * sizeof(unsigned long long)));
  }
  return d;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t suPQ(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wgFencePQ() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommitPQ() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0PQ() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void mmaS_SS_PQ(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
#endif

template <bool STATS>
__global__ void __launch_bounds__(512) streamRows_spSoftPerQtK(
    uint32_t* __restrict__ buf,
    const float* __restrict__ qBiasSmp,
    const void* __restrict__ qPtr,
    const void* __restrict__ kPtr,
    int n, int heads, int tailE, int tailHA, int tailHB,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale,
    uint32_t shKeyNew, uint32_t shAllNew,
    uint32_t shKeyBase, uint32_t shAllBase,
    float perQtFloor,
    unsigned long long* __restrict__ statsG) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = tid >> 7;
  const int h = (int)blockIdx.y, tiles = (n + 63) / 64;
  const int kT = kInfo >> 4, itemKind = kInfo & 15;
  const bool qPacked = (qLayout & 2) != 0, qCompact = (qLayout & 64) != 0, kSpec = (qLayout & 8) != 0, is8 = (qLayout & 32) != 0;
  uint32_t* itemMaskG = buf + 16;
  const uint32_t* biasBadG = buf + 65568u + 4096u;
  const SpwLayPQ L = spwLayPQ(n);
  const int rowsQ = tiles * 2;
  extern __shared__ __align__(1024) uint8_t dyn[];
  half* sB = reinterpret_cast<half*>(dyn);
  uint8_t* sK = dyn + L.kb;
  uint8_t* sQ = dyn + L.qb;
  __shared__ float sL[64][33];
  __shared__ float sW[2][32][32];
  __shared__ uint32_t sBad;
  __shared__ uint32_t sBadH[2];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  auto warpMax = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  auto cvt8 = [](uint2 u) -> uint4 {
    uint4 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.x) : "h"((uint16_t)(u.x & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.y) : "h"((uint16_t)(u.x >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.z) : "h"((uint16_t)(u.y & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.w) : "h"((uint16_t)(u.y >> 16)));
    return r;
  };
  const uint8_t* biasG = reinterpret_cast<const uint8_t*>(qBiasSmp);
  auto loadBias = [&](int k0, int cnt) {
    const int per = cnt >> 3, tot = rowsQ * per;
    for (int i = tid; i < tot; i += 512) {
      const int r = i / per, c = i - r * per;
      const int smpRow = (h * 32 + (r >> 1)) * 4 + (r & 1) * 2;
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sB) + ((size_t)r * (size_t)L.pitch + (size_t)(c * 8)) * 2u) =
          *reinterpret_cast<const uint4*>(biasG + ((size_t)smpRow * 2048u + (size_t)(k0 + c * 8)) * 2u);
    }
  };
  if (L.fit) loadBias(0, tiles * 64);
  if (tid == 0) sBadH[0] = 0u;
  __syncthreads();
  {
    uint32_t bb = 0u;
    for (int q = tid; q < tiles; q += 512) bb |= biasBadG[h * 32 + q];
    if (bb) atomicOr(&sBadH[0], 1u);
  }
  const uint8_t* qU8 = static_cast<const uint8_t*>(qPtr);
  const uint8_t* kU8 = static_cast<const uint8_t*>(kPtr);
  const size_t qPosStride = qPacked ? 32u : (qCompact ? 128u : 1024u);
  const int g8Cnt = (n + 7) / 8;
  auto descN = [](uint32_t a) -> uint64_t {
    return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32);
  };
  const uint64_t dA = descN(suPQ(sQ)), dK = descN(suPQ(sK));

  for (int g8 = (int)blockIdx.x; g8 < g8Cnt; g8 += (int)gridDim.x) {
    __syncthreads();
    if (tid == 0) sBad = sBadH[0];
    const int nLiveHf = (8 * g8 + 4 < n) ? 2 : 1;
    for (int hf = 0; hf < nLiveHf; ++hf) {
      const int rg = 2 * g8 + hf, row = rg * 4;
      const uint8_t* qRow = qPacked ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * 32u)
                                    : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * 32u);
      for (int i = tid; i < 64 * 4; i += 512) {
        const int r = i >> 2, c = i & 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < rowsQ) {
          const int q0 = (r >> 1) * 64, qc = (q0 + 64 <= n) ? 64 : (n - q0), ql = (r & 1) * 32 + 8;
          v = cvt8(*reinterpret_cast<const uint2*>(qRow + (size_t)(q0 + (ql < qc ? ql : qc - 1)) * qPosStride + (size_t)(c * 8)));
        }
        *reinterpret_cast<uint4*>(sQ + (r >> 3) * 512 + c * 128 + (r & 7) * 16) = v;
      }
      for (int t0 = 0; t0 < tiles; t0 += 8) {
        const int tc = (tiles - t0 < 8) ? tiles - t0 : 8;
        if (!L.fit) loadBias(t0 * 64, tc * 64);
        for (int i = tid; i < tc * 256; i += 512) {
          const int kk = i >> 2, c = i & 3, pos = t0 * 64 + kk, t = pos >> 6, ks = pos & 63;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (pos < n) {
            if (is8 && kSpec) {
              const uint8_t* k8Row = kU8 + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)t) * 16384u;
              v = cvt8(*reinterpret_cast<const uint2*>(k8Row + ks * 32 + ((c * 8) ^ (((ks >> 2) & 1) << 4))));
            } else if (!is8 && kSpec) {
              v = *reinterpret_cast<const uint4*>(kU8 + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)t) * 8u) * 4096u + (size_t)(ks * 64 + c * 16));
            } else if (!is8) {
              v = *reinterpret_cast<const uint4*>(kU8 + ((size_t)row * (size_t)n * 512u + 128u + (size_t)h * 32u + (size_t)pos * 512u) * 2u + (size_t)(c * 16));
            }
          }
          *reinterpret_cast<uint4*>(sK + (kk >> 3) * 512 + c * 128 + (kk & 7) * 16) = v;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        const int r0 = (warp & 3) * 16 + (lane >> 2), c0 = (lane & 3) * 2;
        for (int j = wg; j < 8; j += 4) {
          uint32_t d[16];
#pragma unroll
          for (int x = 0; x < 16; ++x) d[x] = 0u;
          wgFencePQ();
          mmaS_SS_PQ(d, dA, dK + (uint64_t)((j * 4096) >> 4));
          mmaS_SS_PQ(d, dA + (uint64_t)(256 >> 4), dK + (uint64_t)((j * 4096 + 256) >> 4));
          wgCommitPQ(); wgWait0PQ();
          if (j >= tc) continue;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int r = r0 + u * 8;
            const half* bR = sB + r * L.pitch + (L.fit ? (t0 + j) * 64 : j * 64) + c0;
            const int kA = (t0 + j) * 64 + c0;
            float lg[16], mx = -1e30f; bool bad = false;
            const bool liveR = r < rowsQ;
#pragma unroll
            for (int x = 0; x < 8; ++x) {
              const half2 v = *reinterpret_cast<const half2*>(&d[2 * x + u]);
              half2 b = make_half2(__ushort_as_half(0xfc00u), __ushort_as_half(0xfc00u));
              if (liveR) b = *reinterpret_cast<const half2*>(bR + x * 8);
              const int k = kA + x * 8;
              const float a0 = (liveR && k < n) ? qkScale * __half2float(v.x) + __half2float(b.x) : -INFINITY;
              const float a1 = (liveR && k + 1 < n) ? qkScale * __half2float(v.y) + __half2float(b.y) : -INFINITY;
              bad |= !(a0 < 1e30f) || !(a1 < 1e30f);
              lg[2 * x] = a0; lg[2 * x + 1] = a1; mx = fmaxf(mx, fmaxf(a0, a1));
            }
            if (bad) atomicOr(&sBad, 1u);
            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
            float z = 0.f;
#pragma unroll
            for (int x = 0; x < 16; ++x) z += exp2f(lg[x] - mx);
            z += __shfl_xor_sync(~0u, z, 1); z += __shfl_xor_sync(~0u, z, 2);
            if ((lane & 3) == 0 && liveR) sL[r][t0 + j] = (mx > -1e29f && z > 0.f) ? mx + log2f(z) : -1e30f;
          }
        }
        __syncthreads();
      }
      for (int qt = warp; qt < tiles; qt += 16) {
        float w = 0.f; bool bad = false;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float v = (lane < tiles) ? sL[qt * 2 + q][lane] : -1e30f;
          const float mx = warpMax(v);
          const float e = (lane < tiles && v > -1e29f && mx > -1e29f) ? exp2f(v - mx) : 0.f;
          const float z = warpSum(e);
          if (!(z > 0.f) || !(z < 1e30f)) bad = true; else w += e / z;
        }
        if (bad && lane == 0) atomicOr(&sBad, 1u);
        sW[hf][qt][lane] = 0.5f * w;
      }
      __syncthreads();
    }
    if (nLiveHf == 2 && pStep > 0) {
      const float a = 0.01f * (float)pStep;
      for (int qt = warp; qt < tiles; qt += 16) {
        const float x = sW[0][qt][lane], y = sW[1][qt][lane];
        sW[0][qt][lane] = a * x + (1.f - a) * y; sW[1][qt][lane] = a * y + (1.f - a) * x;
      }
      __syncthreads();
    }

    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    const int spDiag = tailHB;
    const int minKeep = (tailHA > 3) ? tailHA : 3;
    const bool forceLast = (((n - 1) % 64) + 1) <= 48;
    const bool forceDense = (sBad != 0u) || (massTarget >= 1.f) || (tailE == 9);

    auto pickMask = [&](float myP, uint32_t fMask, bool all) -> uint32_t {
      if (forceDense || all) return fullM;
      const float pSum = warpSum(myP);
      myP = (pSum > 0.f) ? (myP / pSum) : ((lane < tiles) ? (1.f / (float)tiles) : 0.f);
      uint32_t m = fMask & fullM;
      float kept = warpSum(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? myP : 0.f);
      const float thr = 0.01f * (float)rStep;
      while ((kept < massTarget || __popc(m) < minKeep || rStep > 0) && m != fullM) {
        const float cand = (lane < tiles && (((m >> lane) & 1u) == 0u)) ? myP : -1.f;
        const float bestV = warpMax(cand);
        const uint32_t tie = __ballot_sync(~0u, lane < tiles && (((m >> lane) & 1u) == 0u) && cand == bestV);
        if (tie == 0u) break;
        if (rStep > 0 && kept >= massTarget && __popc(m) >= minKeep && bestV * (float)tiles < thr) break;
        const int bestT = __ffs((int)tie) - 1;
        m |= (1u << bestT);
        if (bestV > 0.f) kept += bestV;
      }
      if (__popc(m) < 3) m = (m | 7u) & fullM;
      return m & fullM;
    };

    auto topUpQt = [&](uint32_t m, int hfStart, int hfEnd, int qt0, int nq) -> uint32_t {
      if (perQtFloor <= 0.f || forceDense || m == fullM) return m;
      for (int hf = hfStart; hf < hfEnd; ++hf) {
        for (int q = qt0; q < qt0 + nq && q < tiles && m != fullM; ++q) {
          float qP = (lane < tiles) ? sW[hf][q][lane] : 0.f;
          const float qSum = warpSum(qP);
          if (!(qSum > 0.f)) continue;
          qP /= qSum;
          float keptQ = warpSum(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? qP : 0.f);
          while (keptQ < perQtFloor && m != fullM) {
            const float cand = (lane < tiles && (((m >> lane) & 1u) == 0u)) ? qP : -1.f;
            const float bestV = warpMax(cand);
            const uint32_t tie = __ballot_sync(~0u, lane < tiles && (((m >> lane) & 1u) == 0u) && cand == bestV);
            if (tie == 0u) break;
            const int bestT = __ffs((int)tie) - 1;
            m |= (1u << bestT);
            if (bestV > 0.f) keptQ += bestV;
          }
        }
      }
      return m & fullM;
    };

    int nItems = 0, nTrip = 0, nPair = 0;
    if (itemKind == 0) {
      nPair = (3 - (tiles % 3)) % 3;
      nTrip = (tiles - 2 * nPair) / 3;
      nItems = nTrip + nPair;
    } else if (itemKind == 1) {
      nPair = (4 - (tiles % 4)) % 4;
      nTrip = (tiles - 3 * nPair) / 4;
      nItems = nTrip + nPair;
    } else {
      nTrip = tiles / 4;
      nItems = nTrip + 1;
    }

    for (int it = warp; it < nItems; it += 16) {
      int qt0 = 0, nq = 0;
      bool isP8 = false;
      if (itemKind == 0) {
        if (it < nTrip) { qt0 = it * 3; nq = 3; }
        else            { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
      } else if (itemKind == 1) {
        if (it < nTrip) { qt0 = it * 4; nq = 4; }
        else            { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
      } else if (itemKind == 2) {
        if (it < nTrip) { qt0 = it * 4; nq = 4; }
        else            { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; }
      } else {
        if (it < nTrip - 1)      { qt0 = it * 4; nq = 4; }
        else if (it == nTrip - 1){ qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; }
        else                     { qt0 = tiles - 3; nq = 3; }
      }
      uint32_t fDiag = 0u, qBits = 0u;
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) qBits |= 1u << q;
      const uint32_t rBits = (1u << ((8 * g8) >> 6)) | ((8 * g8 + 4 < n) ? (1u << ((8 * g8 + 4) >> 6)) : 0u);
      const bool allNew = ((qBits | rBits) & shAllNew) != 0u;
      const bool allBase = ((qBits | rBits) & shAllBase) != 0u;
      if (spDiag & 1) {
        for (int q = qt0; q < qt0 + nq && q < tiles; ++q) fDiag |= (1u << q);
      }
      if (spDiag & 4) {
        for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
          if (q > 0) fDiag |= (1u << (q - 1));
          if (q + 1 < tiles) fDiag |= (1u << (q + 1));
        }
      }
      if (forceLast) fDiag |= (1u << (tiles - 1));

      auto recordStats = [&](uint32_t mNew, uint32_t mBase, int nRgItem) {
        if constexpr (STATS) {
          if (!statsG) return;
          const uint32_t addM = mNew & ~mBase;
          const uint32_t remM = mBase & ~mNew;
          if (lane == 0) {
            atomicAdd(&statsG[0], (unsigned long long)nRgItem);
            atomicAdd(&statsG[1], (unsigned long long)(__popc(mNew) * nRgItem));
            atomicAdd(&statsG[2], (unsigned long long)(__popc(addM) * nRgItem));
            atomicAdd(&statsG[3], (unsigned long long)(__popc(remM) * nRgItem));
            atomicAdd(&statsG[4], (unsigned long long)(tiles * nRgItem));
          }
          if (addM && lane < tiles && (((addM >> lane) & 1u) != 0u)) {
            for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
              atomicAdd(&statsG[8u + (size_t)q * 32u + (size_t)lane], (unsigned long long)nRgItem);
            }
          }
        }
      };

      const int nSub = isP8 ? 1 : nLiveHf;
      for (int sub = 0; sub < nSub; ++sub) {
        const int hfStart = isP8 ? 0 : sub;
        const int hfEnd   = isP8 ? nLiveHf : (sub + 1);
        float myP = 0.f;
        if (lane < tiles) {
          for (int hf = hfStart; hf < hfEnd; ++hf)
            for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
              myP += sW[hf][q][lane];
        }
        uint32_t fRow = fDiag;
        if (spDiag & 2) {
          for (int hf = hfStart; hf < hfEnd; ++hf) {
            const int rt = ((2 * g8 + hf) * 4) >> 6;
            if (rt < tiles) fRow |= (1u << rt);
            if (spDiag & 8) { if (rt > 0) fRow |= (1u << (rt - 1)); if (rt + 1 < tiles) fRow |= (1u << (rt + 1)); }
          }
        }
        uint32_t m = pickMask(myP, fRow | shKeyNew, allNew);
        m = topUpQt(m, hfStart, hfEnd, qt0, nq);
        if constexpr (STATS) {
          const uint32_t mBase = pickMask(myP, fRow | shKeyBase, allBase);
          recordStats(m, mBase, hfEnd - hfStart);
        }
        if (lane == 0) {
          for (int hf = hfStart; hf < hfEnd; ++hf) {
            const int rg = 2 * g8 + hf;
            uint32_t* dst = itemMaskG + (rg * heads + h) * 32;
            for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
          }
        }
      }
    }
  }
  if (blockIdx.x == 0 && h == 0 && tid == 0) {
    buf[0] = 2u; buf[1] = (uint32_t)tailHB; buf[2] = (uint32_t)tiles; buf[3] = (uint32_t)heads; buf[4] = 0u; buf[5] = 0u; buf[6] = 0u;
  }
#else
  (void)buf; (void)qBiasSmp; (void)qPtr; (void)kPtr; (void)n; (void)heads; (void)tailE; (void)tailHA; (void)tailHB;
  (void)qLayout; (void)kInfo; (void)kvRg4; (void)pStep; (void)rStep; (void)massTarget; (void)qkScale;
  (void)shKeyNew; (void)shAllNew; (void)shKeyBase; (void)shAllBase; (void)perQtFloor; (void)statsG;
#endif
}

template <bool STATS>
inline void dispatchSpSoftPerQt(
    cudaStream_t stream, int usePdl, int g8Cnt, int heads,
    uint32_t* buf, const float* qBiasSmp, const void* qPtr, const void* kPtr,
    int n, int tailE, int tailHA, int tailHB,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale,
    uint32_t shKeyNew, uint32_t shAllNew, uint32_t shKeyBase, uint32_t shAllBase,
    float perQtFloor, unsigned long long* statsPtr) {
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(streamRows_spSoftPerQtK<STATS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 215040));
    ready = true;
  }
  const SpwLayPQ sl = spwLayPQ(n);
  const dim3 grid((unsigned)(g8Cnt < 33 ? g8Cnt : 33), (unsigned)heads);
  const dim3 block(512);
  if (usePdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = (size_t)sl.total;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CK(cudaLaunchKernelEx(
        &cfg, streamRows_spSoftPerQtK<STATS>,
        buf, qBiasSmp, qPtr, kPtr, n, heads, tailE, tailHA, tailHB,
        qLayout, kInfo, kvRg4, pStep, rStep, massTarget, qkScale,
        shKeyNew, shAllNew, shKeyBase, shAllBase, perQtFloor, statsPtr));
  } else {
    streamRows_spSoftPerQtK<STATS><<<grid, block, (size_t)sl.total, stream>>>(
        buf, qBiasSmp, qPtr, kPtr, n, heads, tailE, tailHA, tailHB,
        qLayout, kInfo, kvRg4, pStep, rStep, massTarget, qkScale,
        shKeyNew, shAllNew, shKeyBase, shAllBase, perQtFloor, statsPtr);
  }
}

}  // namespace spsoft_perqt_detail

inline void fl90_resetSpSoftStats(cudaStream_t stream) {
  unsigned long long* d = spsoft_perqt_detail::spStatsDev(stream);
  if (d) (void)cudaMemsetAsync(d, 0, spsoft_perqt_detail::kStatsWords * sizeof(unsigned long long), stream);
}

inline void fl90_dumpSpSoftStats(cudaStream_t stream, int n, const int* asym, int noFull, int perQt, int floorPct) {
  unsigned long long* d = spsoft_perqt_detail::spStatsDev(stream);
  if (!d) return;
  std::vector<unsigned long long> h(spsoft_perqt_detail::kStatsWords, 0ull);
  (void)cudaStreamSynchronize(stream);
  if (cudaMemcpy(h.data(), d, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess || h[0] == 0ull) {
    return;
  }
  const double inv = 1.0 / (double)h[0];
  const double avgKeep = (double)h[1] * inv;
  const double avgAdd  = (double)h[2] * inv;
  const double avgRem  = (double)h[3] * inv;
  const double avgTot  = (double)h[4] * inv;
  fprintf(stderr,
          "[FL_SP_STATS] n=%d noFull=%d perqt=%d floorPct=%d items=%llu avgKeep=%.2f/%.2f (keep=%.1f%%) avgAdded_vs_C352=%.3f avgRemoved_vs_C352=%.3f\n",
          n, noFull, perQt, floorPct, h[0], avgKeep, avgTot, avgTot > 0.0 ? (100.0 * avgKeep / avgTot) : 0.0, avgAdd, avgRem);
  if (asym && n > 0 && n <= 2048) {
    const int nT = (n + 63) / 64;
    std::map<int, int> cLen, cMaxInTile;
    std::vector<std::map<int, int>> tileChains(nT);
    for (int tl = 0; tl < nT && tl < 32; ++tl) {
      const int p0 = tl * 64, p1 = (p0 + 64 < n) ? (p0 + 64) : n;
      for (int i = p0; i < p1; ++i) {
        ++cLen[asym[i]];
        ++tileChains[tl][asym[i]];
      }
      for (const auto& kv : tileChains[tl]) {
        if (kv.second > cMaxInTile[kv.first]) cMaxInTile[kv.first] = kv.second;
      }
    }
    // Attribute each newly attended (qt, kt) tile-item count to the chain pair(s) occupying (qt, kt)
    // weighted by token share in qt and kt (exact sum equals total added tile-items).
    std::map<std::pair<int, int>, double> pairAdded;
    double totPairAdded = 0.0;
    for (int qt = 0; qt < nT && qt < 32; ++qt) {
      const int qLen = ((qt + 1) * 64 <= n) ? 64 : (n - qt * 64);
      for (int kt = 0; kt < nT && kt < 32; ++kt) {
        const unsigned long long cnt = h[8u + (size_t)qt * 32u + (size_t)kt];
        if (!cnt) continue;
        const int kLen = ((kt + 1) * 64 <= n) ? 64 : (n - kt * 64);
        totPairAdded += (double)cnt;
        for (const auto& qkv : tileChains[qt]) {
          const double qw = (double)qkv.second / (double)qLen;
          for (const auto& kkv : tileChains[kt]) {
            const double kw = (double)kkv.second / (double)kLen;
            pairAdded[{qkv.first, kkv.first}] += (double)cnt * qw * kw;
          }
        }
      }
    }
    if (totPairAdded > 0.0) {
      std::vector<std::pair<double, std::pair<int, int>>> ranked;
      ranked.reserve(pairAdded.size());
      for (const auto& kv : pairAdded) ranked.push_back({kv.second, kv.first});
      std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      fprintf(stderr, "[FL_SP_CHAIN_PAIRS] n=%d total_added_qtk_items=%.0f (top chain pairs):\n", n, totPairAdded);
      const size_t lim = ranked.size() < 12u ? ranked.size() : 12u;
      for (size_t idx = 0; idx < lim; ++idx) {
        const int cq = ranked[idx].second.first, ck = ranked[idx].second.second;
        const double val = ranked[idx].first;
        fprintf(stderr, "  pair(c%d[len=%d,%s] -> c%d[len=%d,%s]): added=%.1f (%.1f%%)\n",
                cq, cLen[cq], cMaxInTile[cq] < 64 ? "noFull" : "full",
                ck, cLen[ck], cMaxInTile[ck] < 64 ? "noFull" : "full",
                val, 100.0 * val / totPairAdded);
      }
    }
  }
}

inline void fl90_launchSpSoftPerQt(
    cudaStream_t stream, int usePdl, int g8Cnt, int heads,
    uint32_t* buf, const float* qBiasSmp, const void* qPtr, const void* kPtr,
    int n, int tailE, int tailHA, int tailHB,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale,
    uint32_t shKeyNew, uint32_t shAllNew, uint32_t shKeyBase, uint32_t shAllBase,
    float perQtFloor, int doStats) {
  unsigned long long* statsPtr = doStats ? spsoft_perqt_detail::spStatsDev(stream) : nullptr;
  if (doStats) {
    spsoft_perqt_detail::dispatchSpSoftPerQt<true>(
        stream, usePdl, g8Cnt, heads, buf, qBiasSmp, qPtr, kPtr,
        n, tailE, tailHA, tailHB, qLayout, kInfo, kvRg4,
        pStep, rStep, massTarget, qkScale,
        shKeyNew, shAllNew, shKeyBase, shAllBase, perQtFloor, statsPtr);
  } else {
    spsoft_perqt_detail::dispatchSpSoftPerQt<false>(
        stream, usePdl, g8Cnt, heads, buf, qBiasSmp, qPtr, kPtr,
        n, tailE, tailHA, tailHB, qLayout, kInfo, kvRg4,
        pStep, rStep, massTarget, qkScale,
        shKeyNew, shAllNew, shKeyBase, shAllBase, perQtFloor, statsPtr);
  }
}
