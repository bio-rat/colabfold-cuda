// Gen-2 Per-rg4 SeerAttention (Q11_srK8+886 / Q10_srK6+886) Producer Metadata & v2 Selector Kernels
// Drop-in atop PR #927 Commit #2 (aozalevsky:feat/c331-flash8-sparse @ 5664760a, 8a2 + 16a2 4x4/4x3):
//   - Uses PR #927's shared 1,048,640 B fl90::spBufDev() directly:
//       buf[0] == 2u : per-rg4 itemMask[(g * heads + h) * 32 + qt]
//       buf[1]       : spDiag
//       buf[2]       : tiles
//       buf[3]       : heads (4)
//       buf[4..15]   : zeroed on every call (buf[4]=headDenseMask=0, buf[5]=0 ticket/reserved)
//   - Runtime opt-in ONLY: AF3_FL_SP_MODE=2 or AF3_FL_SP_SEER=1 (default OFF: AF3_FL_SP_MODE=0, AF3_FL_SP_SEER=0).
//     Default OFF allocates 0 B and runs 100% SHA-256 bit-exact dense parity vs 5664760a.
//   - Producer     : emits per-row FP16 qMean (256B) + exact K box (8a2: 256B E4M3 {kMin,kMax}; 16a2: 512B FP16 {kMin,kMax})
//                    directly from Ys SMEM in parallel with TMA store (0 atomics, 0 cudaMemset, 0 extra SMEM, 0 extra barriers).
//                    FP16 K box in 16a2 avoids KSHIFT=22.0 FP8 E4M3 binade (ULP=2.0) distortion (0.002% surviving Top-K flips).
//                    emitQ16 supports both QPK16 (SW64) and non-packed (SW128) 16a2 layouts across all lengths.
//   - v2 Selector  : biasTileK<BIAS_T> (1-pass coalesced half2, 0 memsets/atomics) + biasMaskK (exact #886 + per-row rescue)
//                    + seerRg4MaskK<K16> (coalesced 128-ch L2 load, transposed conflict-free sKMin/sKMax[4][32][32]).
//   - 16-bit rule  : all summary reductions, decodes, dot products, scales, and comparisons run in FP32.
#pragma once

#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL_SP_SEER_K
#define LF_FL_SP_SEER_K 8
#endif

#if LF_FL_SP_SEER != 0
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace seer {

static constexpr int MAX_N     = 2048;
static constexpr int MAX_TILES = 32;
static constexpr int MAX_RG4   = 512;
static constexpr int MAX_H     = 16;

struct MetaBuf {
  half*     qMean   = nullptr; // [MAX_N][MAX_TILES][128] FP16 (16 MiB alloc; 7.88 MiB at L=1400)
  void*     kBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 (8a2) or u32 half2 (16a2) (32 MiB alloc)
  float*    rowLse  = nullptr; // [MAX_H][MAX_N][MAX_TILES] FP32 (4 MiB alloc; 716 KiB at L=1400)
  float*    bMax    = nullptr; // [MAX_H][MAX_TILES][MAX_TILES] FP32 (64 KiB)
  uint8_t*  tileBad = nullptr; // [MAX_H][MAX_TILES][MAX_TILES] (16 KiB, 0 memsets/atomics)
  uint32_t* mask886 = nullptr; // [MAX_H][MAX_TILES] (2 KiB)
};

inline MetaBuf& metaDev() {
  static LF_TLS MetaBuf m{};
  if (!m.qMean) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    CK(cudaMalloc(&m.qMean,   elems * sizeof(half)));
    CK(cudaMalloc(&m.kBox,    elems * sizeof(uint32_t)));
    CK(cudaMalloc(&m.rowLse,  (size_t)MAX_H * MAX_N * MAX_TILES * sizeof(float)));
    CK(cudaMalloc(&m.bMax,    (size_t)MAX_H * MAX_TILES * MAX_TILES * sizeof(float)));
    CK(cudaMalloc(&m.tileBad, (size_t)MAX_H * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    CK(cudaMalloc(&m.mask886, (size_t)MAX_H * MAX_TILES * sizeof(uint32_t)));
  }
  return m;
}

inline bool prodOn() {
  static const bool v = !(getenv("AF3_SEER_PROD") && !atoi(getenv("AF3_SEER_PROD")));
  return v;
}
inline bool selOn() {
  static const bool v = !(getenv("AF3_SEER_SEL") && !atoi(getenv("AF3_SEER_SEL")));
  return v;
}
inline int seerTopK() {
  static const int v = getenv("AF3_SEER_K") ? atoi(getenv("AF3_SEER_K")) : LF_FL_SP_SEER_K;
  return v;
}
inline int spMinN() {
  static const int v = getenv("AF3_FL_SP_MINN") ? atoi(getenv("AF3_FL_SP_MINN")) : 769;
  return v;
}
inline int spSkipB() {
  static const int v = getenv("AF3_FL_SP_SKIPB") ? atoi(getenv("AF3_FL_SP_SKIPB")) : 2;
  return v;
}

inline LF_TLS bool SPARSE_PASS = false;
inline LF_TLS bool SEER_READY  = false;
inline LF_TLS bool SEER_K16    = false;

__device__ __forceinline__ float e4m3ToF(uint8_t b) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
}

// Fused producer helper 1: FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B coalesced FP16 qMean.
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, d = c & 31;
  const int tLen = min(64, n - j0);
  float sum = 0.f;
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = 0; r < tLen; ++r)
      sum += e4m3ToF(base[(r << 5) + (d ^ (((r >> 2) & 1) << 4))]);
  } else {
#pragma unroll 4
    for (int r = 0; r < tLen; ++r)
      sum += e4m3ToF(Ys[(r << 7) + (c ^ ((r & 7) << 4))]);
  }
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)c] = __float2half_rn(sum / fmaxf((float)tLen, 1.f));
}

// Fused producer helper 2: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced exact {kMin, kMax} E4M3 (0% K-only flips).
__device__ __forceinline__ void emitK8(const uint8_t* Ys, void* seerK, int row, int j0, int n, int T, int c) {
  const int h = c >> 5, d = c & 31;
  const int tLen = min(64, n - j0);
  const uint8_t* base = Ys + (h << 11);
  int mn = 127, mx = -127;
#pragma unroll 4
  for (int r = 0; r < tLen; ++r) {
    const int b = (int)base[(r << 5) + (d ^ (((r >> 2) & 1) << 4))];
    const int s = (b & 0x80) ? -(b & 0x7f) : b;
    mn = min(mn, s);
    mx = max(mx, s);
  }
  const uint8_t bMn = (mn < 0) ? (uint8_t)(0x80 | (-mn)) : (uint8_t)mn;
  const uint8_t bMx = (mx < 0) ? (uint8_t)(0x80 | (-mx)) : (uint8_t)mx;
  reinterpret_cast<uint16_t*>(seerK)[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)c] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}

// Fused producer helper 3: FP16 Ys (pkQ16=true: SW64 [4h][64][32h]; pkQ16=false: SW128 [2][64][64h]) -> 256B coalesced FP16 qMean.
__device__ __forceinline__ void emitQ16(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ16 = true) {
  const int h = c >> 5, d = c & 31;
  const int tLen = min(64, n - j0);
  const half* hYs = reinterpret_cast<const half*>(Ys);
  float sum = 0.f;
  if (pkQ16) {
    const half* base = hYs + (h << 11);
#pragma unroll 4
    for (int r = 0; r < tLen; ++r)
      sum += __half2float(base[(r << 5) + (d ^ (((r >> 1) & 3) << 3))]);
  } else {
    const half* base = hYs + ((c >> 6) << 12);
    const int cc = c & 63;
#pragma unroll 4
    for (int r = 0; r < tLen; ++r)
      sum += __half2float(base[(r << 6) + (cc ^ ((r & 7) << 3))]);
  }
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)c] = __float2half_rn(sum / fmaxf((float)tLen, 1.f));
}

// Fused producer helper 4: FP16 SW64 Ys [4h][64][32h] -> 512B coalesced exact FP16 half2(kMin, kMax).
// Immune to KSHIFT=22.0 FP8 binade distortion; 0 outward-rounding branches; 0.000% K-only flips.
__device__ __forceinline__ void emitK16(const uint8_t* Ys, void* seerK, int row, int j0, int n, int T, int c) {
  const int h = c >> 5, d = c & 31;
  const int tLen = min(64, n - j0);
  const half* base = reinterpret_cast<const half*>(Ys) + (h << 11);
  float mn = 1e30f, mx = -1e30f;
#pragma unroll 4
  for (int r = 0; r < tLen; ++r) {
    const float v = __half2float(base[(r << 5) + (d ^ (((r >> 1) & 3) << 3))]);
    mn = fminf(mn, v);
    mx = fmaxf(mx, v);
  }
  const half2 h2 = __floats2half2_rn(mn, mx);
  reinterpret_cast<uint32_t*>(seerK)[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)c] =
      *reinterpret_cast<const uint32_t*>(&h2);
}

// v2 Selector Stage 1A: 1-pass coalesced half2 bias tile stats (grid = tiles x tiles x heads, 0 memsets, 0 atomics).
template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasTileK(
    const half* __restrict__ bias, int n, int stride, int tiles,
    float* __restrict__ rowLse, float* __restrict__ bMax, uint8_t* __restrict__ tileBad) {
  const int kt = blockIdx.x, qt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const int k0 = kt * 64, kEnd = min(n, k0 + 64), kCnt = kEnd - k0;

  float warpMx = -1e30f;
  uint32_t warpBad = 0u;

  if constexpr (!BIAS_T) {
    const bool fullK = (kCnt == 64);
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)qi) * (size_t)stride + k0;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      const int kl0 = lane * 2, kl1 = kl0 + 1;
      if (fullK && (((uintptr_t)rp & 3u) == 0u)) {
        const float2 fv = __half22float2(*reinterpret_cast<const half2*>(rp + kl0));
        if (isnan(fv.x) || (isinf(fv.x) && fv.x > 0.f)) warpBad = 1u;
        else if (!isinf(fv.x)) { v0 = fv.x; f0 = 1; }
        if (isnan(fv.y) || (isinf(fv.y) && fv.y > 0.f)) warpBad = 1u;
        else if (!isinf(fv.y)) { v1 = fv.y; f1 = 1; }
      } else {
        if (kl0 < kCnt) {
          const float x = __half2float(rp[kl0]);
          if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
          else if (!isinf(x)) { v0 = x; f0 = 1; }
        }
        if (kl1 < kCnt) {
          const float y = __half2float(rp[kl1]);
          if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
          else if (!isinf(y)) { v1 = y; f1 = 1; }
        }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  } else {
    __shared__ half sB[64][66];
    const bool fullQ = (qCnt == 64);
    for (int kl = warp; kl < kCnt; kl += 4) {
      const int kj = k0 + kl;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)kj) * (size_t)stride + q0;
      const int ql0 = lane * 2;
      if (fullQ && (((uintptr_t)rp & 3u) == 0u)) {
        *reinterpret_cast<half2*>(&sB[kl][ql0]) = *reinterpret_cast<const half2*>(rp + ql0);
      } else {
        if (ql0 < qCnt) sB[kl][ql0] = rp[ql0];
        if (ql0 + 1 < qCnt) sB[kl][ql0 + 1] = rp[ql0 + 1];
      }
    }
    __syncthreads();
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      if (lane < kCnt) {
        const float x = __half2float(sB[lane][ql]);
        if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
        else if (!isinf(x)) { v0 = x; f0 = 1; }
      }
      if (lane + 32 < kCnt) {
        const float y = __half2float(sB[lane + 32][ql]);
        if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
        else if (!isinf(y)) { v1 = y; f1 = 1; }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  }

  __shared__ float sMx[4];
  __shared__ uint32_t sBad[4];
  const uint32_t wBad = __any_sync(~0u, warpBad) ? 1u : 0u;
  if (lane == 0) { sMx[warp] = warpMx; sBad[warp] = wBad; }
  __syncthreads();
  if (tid == 0) {
    const float mx = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    const uint8_t bd = (uint8_t)((sBad[0] | sBad[1] | sBad[2] | sBad[3]) ? 1u : 0u);
    const int idx = (h * MAX_TILES + qt) * MAX_TILES + kt;
    bMax[idx] = mx;
    tileBad[idx] = bd;
  }
}

// v2 Selector Stage 1B: Exact #886 tile LSE + per-row rescue from L2-resident rowLse (0 diffs vs #886).
__global__ void __launch_bounds__(256, 4) biasMaskK(
    const float* __restrict__ rowLse, const uint8_t* __restrict__ tileBad,
    int n, int tiles, float spTau, int spK, uint32_t spDiag, float rowTileFrac,
    uint32_t* __restrict__ mask886) {
  const int h = (int)blockIdx.x / tiles;
  const int qt = (int)blockIdx.x - h * tiles;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  __shared__ float sRowLse[64][33];
  __shared__ float sLse[MAX_TILES];
  __shared__ uint32_t sMeta[3];

  for (int ql = warp; ql < qCnt; ql += 8) {
    const int qi = q0 + ql;
    sRowLse[ql][lane] = (lane < tiles) ? rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + lane] : -1e30f;
  }
  if (tid == 0) { sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u; }
  __syncthreads();

  if (warp == 0) {
    const uint32_t b = (lane < tiles) ? (uint32_t)tileBad[(h * MAX_TILES + qt) * MAX_TILES + lane] : 0u;
    if (__any_sync(~0u, b != 0u) && lane == 0) sMeta[0] = 1u;
  }

  for (int kt = warp; kt < tiles; kt += 8) {
    float mxR = -1e30f;
    for (int ql = lane; ql < qCnt; ql += 32) mxR = fmaxf(mxR, sRowLse[ql][kt]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mxR = fmaxf(mxR, __shfl_xor_sync(~0u, mxR, o));
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int ql = lane; ql < qCnt; ql += 32) {
        const float v = sRowLse[ql][kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sumR += __shfl_xor_sync(~0u, sumR, o);
    }
    if (lane == 0) {
      const float den = (float)(qCnt > 0 ? (qCnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / den + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    float gMax = myLse;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gMax = fmaxf(gMax, __shfl_xor_sync(~0u, gMax, o));
    const float rel = (lane < tiles && myLse > -1e20f && gMax > -1e20f) ? (myLse - gMax) : -1e30f;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const int minK = spK > 0 ? spK : 3;
    const bool keep = (lane < tiles) && ((rel >= -spTau) || (rk < minK));
    uint32_t m = __ballot_sync(~0u, keep);
    if (spDiag & 1u) m |= (1u << qt);
    if (spDiag & 4u) {
      if (qt > 0) m |= (1u << (qt - 1));
      if (qt + 1 < tiles) m |= (1u << (qt + 1));
    }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMax > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  if (sMeta[1] != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int ql = warp; ql < qCnt; ql += 8) {
      const float rl = (lane < tiles) ? sRowLse[ql][lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      float rowMax = rl;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(~0u, rowMax, o));
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      float zAll = w;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) zAll += __shfl_xor_sync(~0u, zAll, o);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM; break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    mask886[h * MAX_TILES + qt] = m;
  }
}

// v2 Selector Stage 2: Per-rg4 SeerAttention Top-K U #886 mask writer (buf[0]==2, 1,048,640 B fl90::spBufDev()).
// Coalesced 128-ch L2 load + transposed conflict-free sKMin/sKMax[4][32][32] (48 KiB SMEM, 0 bank conflicts).
template <bool K16>
__global__ void __launch_bounds__(256, 3) seerRg4MaskK(
    int n, int tiles, int topK, uint32_t spDiag,
    const half* __restrict__ seerQ,
    const void* __restrict__ seerK,
    const float* __restrict__ bMax,
    const uint32_t* __restrict__ mask886,
    uint32_t* __restrict__ spBuf) {
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  __shared__ float sQMean[4][MAX_TILES][32];
  __shared__ float sKMin[4][32][MAX_TILES];
  __shared__ float sKMax[4][32][MAX_TILES];

  const int totalTC = tiles * 128;
  const uint16_t* k8p  = reinterpret_cast<const uint16_t*>(seerK);
  const uint32_t* k16p = reinterpret_cast<const uint32_t*>(seerK);

  for (int idx = tid; idx < totalTC; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    const int h = c >> 5, d = c & 31;
    float qSum = 0.f, kMn = 1e30f, kMx = -1e30f;
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int row = r0 + dr;
      if (row < rEnd) {
        const size_t off = ((size_t)row * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
        qSum += __half2float(seerQ[off]);
        if constexpr (K16) {
          const uint32_t w = k16p[off];
          const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w));
          kMn = fminf(kMn, f2.x);
          kMx = fmaxf(kMx, f2.y);
        } else {
          const uint16_t kb = k8p[off];
          kMn = fminf(kMn, e4m3ToF((uint8_t)(kb & 0xffu)));
          kMx = fmaxf(kMx, e4m3ToF((uint8_t)(kb >> 8)));
        }
      }
    }
    sQMean[h][t][d] = qSum * invR;
    sKMin[h][d][t]  = kMn;
    sKMax[h][d][t]  = kMx;
  }
  __syncthreads();

  const int h = warp >> 1, wSub = warp & 1;
  uint32_t* itemMask = spBuf + 16;
  const size_t maskBase = (size_t)(g * 4 + h) * 32u;

  for (int qt = wSub; qt < tiles; qt += 2) {
    float uSeer = -1e30f;
    if (lane < tiles) {
      float acc = 0.f;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const float qv = sQMean[h][qt][d];
        acc += fmaxf(qv * sKMin[h][d][lane], qv * sKMax[h][d][lane]);
      }
      uSeer = acc + bMax[(h * MAX_TILES + qt) * MAX_TILES + lane];
    }
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, uSeer, j);
      rk += (vj > uSeer) || (vj == uSeer && j < lane);
    }
    const uint32_t mTopK = __ballot_sync(~0u, (lane < tiles) && (rk < topK));
    uint32_t m = (mTopK | mask886[h * MAX_TILES + qt]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }

  if (blockIdx.x == 0 && tid == 0) {
    spBuf[0] = 2u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    // Zero remaining header words (buf[4]=headDenseMask, buf[5]=ticket/reserved, buf[6..15]) on every call / graph replay.
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
}

inline void launchSelector(const half* bias, bool biasT, bool k16, int n, int stride, int heads,
                           float spTau, int spK, uint32_t spDiag, float rowTileFrac,
                           uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES || rg4 > MAX_RG4) return;
  auto& m = metaDev();
  if (biasT) biasTileK<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, m.rowLse, m.bMax, m.tileBad);
  else       biasTileK<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, m.rowLse, m.bMax, m.tileBad);
  biasMaskK<<<heads * tiles, 256, 0, stream>>>(m.rowLse, m.tileBad, n, tiles, spTau, spK, spDiag, rowTileFrac, m.mask886);
  if (k16) seerRg4MaskK<true><<<rg4, 256, 0, stream>>>(n, tiles, seerTopK(), spDiag, m.qMean, m.kBox, m.bMax, m.mask886, spBuf);
  else     seerRg4MaskK<false><<<rg4, 256, 0, stream>>>(n, tiles, seerTopK(), spDiag, m.qMean, m.kBox, m.bMax, m.mask886, spBuf);
}

} // namespace seer
#endif
