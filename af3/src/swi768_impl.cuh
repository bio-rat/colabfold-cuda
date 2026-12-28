#pragma once
// Zero-Sidecar 2-Point Dual-Ridge Diffusion SwiGLU Width Compression (I: 1536 -> 768, AF3_SWI768=0 default OFF).
// Header-included implementation: pure-CUDA rank-4 blocked 256x256 batched Cholesky (zero cuSOLVER dependency) + cuBLAS batched
// GEMM/TRSM + fused W1_S / W2_tilde / db2 packing + monotonic fitGenId GPU verification + Hopper SM90 biased K=768
// DownProj (+ FuseRes) & 1-wave BM=64 short-L UpSwiGLU.
// 16a2/exact16 paths execute 100% FP16/FP32 math (QGMMA=0, zero FP8/INT8 instructions).
#include "swi768.h"
#include "swi768_kernels.cuh"
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>

namespace swi768 {
namespace detail {

#define S7_CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
  fprintf(stderr, "[SWI768] CUDA err %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); std::exit(1); } } while(0)
#define S7_CB(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "[SWI768] cuBLAS err %d at %s:%d\n", (int)_s, __FILE__, __LINE__); std::exit(1); } } while(0)

constexpr int NB = 24;
constexpr int C_DIM = 768;
constexpr int I_FULL = 1536;
constexpr int I_NAR = 768;
constexpr int P_PRUNE = I_FULL - I_NAR;
constexpr int M_CAL = 256;
constexpr int M_VAL = 64;

__device__ __forceinline__ half swiWRoundH(half h, int rnd) {
  int t = rnd & 15;
  if (t <= 0) return h;
  const unsigned u = __half_as_ushort(h);
  if ((u & 0x7c00u) == 0x7c00u) return h;
  if (const int amax = (rnd >> 4) & 3) {
    const int e = (int)((u >> 10) & 31u) - 15, eref = ((rnd >> 6) & 15) - 8;
    t += min(max(eref - e, 0), amax);
  }
  const unsigned r = (u + ((1u << (t - 1)) - 1u) + ((u >> t) & 1u)) & ~((1u << t) - 1u) & 0xffffu;
  return ((r & 0x7c00u) == 0x7c00u || ((r & 0x7fffu) == 0 && (u & 0x7fffu) != 0)) ? h : __ushort_as_half((unsigned short)r);
}

template <bool IS_E4M3>
__global__ void __launch_bounds__(256)
sampleCenterSwiSingleK(const void* __restrict__ gatedVoid,
                       float* __restrict__ Hcal,
                       float* __restrict__ muOut,
                       float* __restrict__ varOut,
                       int krows, float invDownScale) {
  // 48 CTAs x 256 threads (8 warps): each CTA owns 32 contiguous cols, each warp owns 32 rows.
  // 100% coalesced reads & writes, single Hcal write (zero Hcal readback!), 0 B stack (32 KiB SMEM).
  __shared__ float sVals[M_CAL][32];
  __shared__ float sm[8][32];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 32 + lane;
  const int rBase = w * 32;
  float sum = 0.f;
  if constexpr (IS_E4M3) {
    const uint8_t* gated = reinterpret_cast<const uint8_t*>(gatedVoid);
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const int r = rBase + j;
      const int sr = (int)(((int64_t)r * krows) / M_CAL);
      __nv_fp8_e4m3 q;
      *reinterpret_cast<uint8_t*>(&q) = gated[(size_t)sr * I_FULL + col];
      const float v = float(q) * invDownScale;
      sVals[r][lane] = v;
      sum += v;
    }
  } else {
    const half* gated = reinterpret_cast<const half*>(gatedVoid);
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const int r = rBase + j;
      const int sr = (int)(((int64_t)r * krows) / M_CAL);
      const float v = __half2float(gated[(size_t)sr * I_FULL + col]);
      sVals[r][lane] = v;
      sum += v;
    }
  }
  sm[w][lane] = sum;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) tot += sm[k][lane];
  const float m = tot * (1.f / (float)M_CAL);
  float vsum = 0.f;
#pragma unroll 4
  for (int j = 0; j < 32; ++j) {
    const int r = rBase + j;
    const float d = sVals[r][lane] - m;
    Hcal[(size_t)r * I_FULL + col] = d;
    vsum = fmaf(d, d, vsum);
  }
  __syncthreads();
  sm[w][lane] = vsum;
  __syncthreads();
  if (w == 0) {
    float vtot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) vtot += sm[k][lane];
    muOut[col] = m;
    varOut[col] = vtot * (1.f / (float)M_CAL);
  }
}

// Disjoint M_VAL=64 held-out uncentered validation rows across krows (= 5 * n).
// Offset off = krows / 512 (half a calibration stride) places sr strictly between sr_cal(4*r) and sr_cal(4*r + 1)
// for every krows >= 512 (L >= 103), guaranteeing zero overlap with the M_CAL=256 training rows.
template <bool IS_E4M3>
__global__ void __launch_bounds__(256)
sampleValSwiSingleK(const void* __restrict__ gatedVoid,
                    float* __restrict__ Hval,
                    int krows, float invDownScale) {
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * 32 + lane;
  const int rBase = w * 8;
  const int off = (krows >= 512) ? (krows / 512) : 1;
  if constexpr (IS_E4M3) {
    const uint8_t* gated = reinterpret_cast<const uint8_t*>(gatedVoid);
#pragma unroll 4
    for (int j = 0; j < 8; ++j) {
      const int r = rBase + j;
      const int sr = (int)((((int64_t)r * krows) / M_VAL + off) % krows);
      __nv_fp8_e4m3 q;
      *reinterpret_cast<uint8_t*>(&q) = gated[(size_t)sr * I_FULL + col];
      Hval[(size_t)r * I_FULL + col] = float(q) * invDownScale;
    }
  } else {
    const half* gated = reinterpret_cast<const half*>(gatedVoid);
#pragma unroll 4
    for (int j = 0; j < 8; ++j) {
      const int r = rBase + j;
      const int sr = (int)((((int64_t)r * krows) / M_VAL + off) % krows);
      Hval[(size_t)r * I_FULL + col] = __half2float(gated[(size_t)sr * I_FULL + col]);
    }
  }
}

__global__ void __launch_bounds__(256)
gatherHvalSubBatchedK(const float* __restrict__ HvalAll,
                      const int* __restrict__ keptAll,
                      const int* __restrict__ prunedAll,
                      float* __restrict__ HvalSAll,
                      float* __restrict__ HvalScAll) {
  const int b = blockIdx.y;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr size_t N_SUB = (size_t)M_VAL * I_NAR;
  if (idx >= N_SUB) return;
  const int k = (int)(idx % I_NAR);
  const int r = (int)(idx / I_NAR);
  const float* Hval = HvalAll + (size_t)b * M_VAL * I_FULL + (size_t)r * I_FULL;
  HvalSAll[(size_t)b * N_SUB + idx]  = Hval[keptAll[(size_t)b * I_NAR + k]];
  HvalScAll[(size_t)b * N_SUB + idx] = Hval[prunedAll[(size_t)b * P_PRUNE + k]];
}

// Compute per-block held-out relative Frobenius error:
//   Y_full = Hval_S * W2_S + Hval_Sc * W2_Sc = Ts + Tsc
//   Y_hat - Y_full = Hval_S * dW2_S - Hval_Sc * W2_Sc + 1 * db2^T = Tdw - Tsc + db2
//   relErr[b] = ||Y_hat - Y_full||_F / max(||Y_full||_F, 1e-6f)
__global__ void __launch_bounds__(256)
computeValRelErrBatchedK(const float* __restrict__ TsAll,
                         const float* __restrict__ TscAll,
                         const float* __restrict__ TdwAll,
                         const half* __restrict__ db2HalfAll,
                         float* __restrict__ relErrOut) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr size_t N_EL = (size_t)M_VAL * C_DIM;
  const float* Ts  = TsAll  + (size_t)b * N_EL;
  const float* Tsc = TscAll + (size_t)b * N_EL;
  const float* Tdw = TdwAll + (size_t)b * N_EL;
  const half* db2  = db2HalfAll + (size_t)b * C_DIM;
  float e2 = 0.f, r2 = 0.f;
  for (size_t idx = (size_t)tid; idx < N_EL; idx += 256u) {
    const int c = (int)(idx % C_DIM);
    const float tsc = Tsc[idx];
    const float yf = Ts[idx] + tsc;
    const float er = (Tdw[idx] - tsc) + __half2float(db2[c]);
    e2 = fmaf(er, er, e2);
    r2 = fmaf(yf, yf, r2);
  }
  for (int o = 16; o; o >>= 1) {
    e2 += __shfl_xor_sync(~0u, e2, o);
    r2 += __shfl_xor_sync(~0u, r2, o);
  }
  __shared__ float sE2[8], sR2[8];
  if (lane == 0) { sE2[warp] = e2; sR2[warp] = r2; }
  __syncthreads();
  if (tid == 0) {
    float totE = 0.f, totR = 0.f;
    for (int w = 0; w < 8; ++w) { totE += sE2[w]; totR += sR2[w]; }
    relErrOut[b] = sqrtf(totE) / fmaxf(sqrtf(totR), 1e-6f);
  }
}

__global__ void __launch_bounds__(256)
w2RowNorm2BatchedK(const half* const* __restrict__ W2s, float* __restrict__ w2Norm2All) {
  const int b = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I_FULL) return;
  const half* row = W2s[b] + (size_t)i * C_DIM;
  float s = 0.f;
  for (int c = 0; c < C_DIM; ++c) {
    const float w = __half2float(row[c]);
    s = fmaf(w, w, s);
  }
  w2Norm2All[(size_t)b * I_FULL + i] = s;
}

// Compute static full-W1 absMax once per checkpoint weight set (read-only, cached on host -> 0 sync at s=55 / warm s=1!)
__global__ void __launch_bounds__(256)
maxAbsW1FullBatchedK(const half* const* __restrict__ W1s, uint32_t* __restrict__ maxBits) {
  const int b = blockIdx.y;
  const half* W1 = W1s[b];
  constexpr size_t TOT = (size_t)C_DIM * 2 * I_FULL;
  float mx = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < TOT; i += (size_t)gridDim.x * blockDim.x) {
    mx = fmaxf(mx, fabsf(__half2float(W1[i])));
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) atomicMax(maxBits + b, __float_as_uint(mx));
}

__global__ void __launch_bounds__(256)
scoreFromVarBatchedK(const float* __restrict__ varAll,
                     const float* __restrict__ w2Norm2All,
                     float* __restrict__ scoreAll) {
  const int b = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I_FULL) return;
  const size_t idx = (size_t)b * I_FULL + i;
  scoreAll[idx] = fmaxf(varAll[idx], 0.f) * w2Norm2All[idx];
}

__global__ void __launch_bounds__(1024)
topKBitonicBatchedK(const float* __restrict__ scoreAll,
                    int* __restrict__ keptAll,
                    int* __restrict__ prunedAll) {
  const int b = blockIdx.x;
  const float* score = scoreAll + (size_t)b * I_FULL;
  __shared__ float sVal[2048];
  __shared__ int sIdx[2048];
  const int tid = threadIdx.x;
  for (int p = tid; p < 2048; p += blockDim.x) {
    sVal[p] = (p < I_FULL) ? score[p] : -1e30f;
    sIdx[p] = p;
  }
  __syncthreads();
  for (int k = 2; k <= 2048; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int lo = (tid & ~(j - 1)) * 2 + (tid & (j - 1));
      const int hi = lo | j;
      const bool asc = ((lo & k) != 0);
      const float a = sVal[lo], bv = sVal[hi];
      if (asc ? (a > bv) : (a < bv)) {
        sVal[lo] = bv; sVal[hi] = a;
        const int ia = sIdx[lo], ib = sIdx[hi];
        sIdx[lo] = ib; sIdx[hi] = ia;
      }
      __syncthreads();
    }
  }
  int* kept = keptAll + (size_t)b * I_NAR;
  int* pruned = prunedAll + (size_t)b * P_PRUNE;
  if (tid < I_NAR) kept[tid] = sIdx[tid];
  if (tid < P_PRUNE) pruned[tid] = sIdx[I_NAR + tid];
}

__global__ void __launch_bounds__(256)
computeLamFromVarBatchedK(const float* __restrict__ varAll,
                          const int* __restrict__ keptAll,
                          float* __restrict__ lamAll, float lamRel) {
  const int b = blockIdx.x;
  const float* vr = varAll + (size_t)b * I_FULL;
  const int* kept = keptAll + (size_t)b * I_NAR;
  __shared__ float red[8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float tr = 0.f;
  for (int k = tid; k < I_NAR; k += 256) tr += fmaxf(vr[kept[k]], 0.f);
  for (int o = 16; o; o >>= 1) tr += __shfl_xor_sync(~0u, tr, o);
  if (lane == 0) red[warp] = tr;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    lamAll[b] = fmaxf(lamRel * (tot * (1.f / (float)I_NAR)), 1e-8f);
  }
}

__global__ void __launch_bounds__(256)
gatherHSubBatchedK(const float* __restrict__ HcalAll,
                   const int* __restrict__ keptAll,
                   const int* __restrict__ prunedAll,
                   float* __restrict__ HSAll,
                   float* __restrict__ HScAll) {
  const int b = blockIdx.y;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr size_t N_SUB = (size_t)M_CAL * I_NAR;
  if (idx >= N_SUB) return;
  const int k = (int)(idx % I_NAR);
  const int r = (int)(idx / I_NAR);
  const float* Hcal = HcalAll + (size_t)b * M_CAL * I_FULL + (size_t)r * I_FULL;
  HSAll[(size_t)b * N_SUB + idx]  = Hcal[keptAll[(size_t)b * I_NAR + k]];
  HScAll[(size_t)b * N_SUB + idx] = Hcal[prunedAll[(size_t)b * P_PRUNE + k]];
}

__global__ void __launch_bounds__(256)
gatherW2BatchedK(const half* const* __restrict__ W2s,
                 const int* __restrict__ keptAll,
                 const int* __restrict__ prunedAll,
                 float* __restrict__ W2SAll,
                 float* __restrict__ W2ScAll) {
  const int b = blockIdx.y;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr size_t N_W2 = (size_t)I_NAR * C_DIM;
  if (idx >= N_W2) return;
  const int c = (int)(idx % C_DIM);
  const int k = (int)(idx / C_DIM);
  const half* W2 = W2s[b];
  W2SAll[(size_t)b * N_W2 + idx]  = __half2float(W2[(size_t)keptAll[(size_t)b * I_NAR + k] * C_DIM + c]);
  W2ScAll[(size_t)b * N_W2 + idx] = __half2float(W2[(size_t)prunedAll[(size_t)b * P_PRUNE + k] * C_DIM + c]);
}

__global__ void __launch_bounds__(256)
addDiagKsBatchedK(float* __restrict__ KsAll, const float* __restrict__ lamAll) {
  const int b = blockIdx.y;
  const int r = threadIdx.x;
  KsAll[(size_t)b * M_CAL * M_CAL + (size_t)r * M_CAL + r] += lamAll[b];
}

__global__ void __launch_bounds__(256)
spotrfBatched256K(float* __restrict__ KsAll,
                  uint32_t* __restrict__ pivErrBlk,
                  uint32_t* __restrict__ foldPivErr,
                  uint32_t* __restrict__ abortErr) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  float* A = KsAll + (size_t)b * M_CAL * M_CAL;
  __shared__ float sCol[4][M_CAL];
  __shared__ float sInv;

  for (int k0 = 0; k0 < M_CAL; k0 += 4) {
    for (int c = 0; c < 4; ++c) {
      const int k = k0 + c;
      if (tid == 0) {
        const float d = A[k + k * M_CAL];
        if (d > 1e-12f) {
          const float sq = sqrtf(d);
          A[k + k * M_CAL] = sq;
          sInv = 1.f / sq;
        } else {
          A[k + k * M_CAL] = 1e-6f;
          sInv = 0.f;
          if (pivErrBlk) atomicAdd(pivErrBlk + b, 1u);
          if (foldPivErr) atomicAdd(foldPivErr, 1u);
          if (abortErr) atomicAdd(abortErr, 1u);
        }
      }
      __syncthreads();
      float v = 0.f;
      if (tid > k) {
        v = A[tid + k * M_CAL] * sInv;
        A[tid + k * M_CAL] = v;
      }
      sCol[c][tid] = v;
      __syncthreads();
      for (int j = k + 1; j < k0 + 4; ++j) {
        if (tid >= j) A[tid + j * M_CAL] = fmaf(-v, sCol[c][j], A[tid + j * M_CAL]);
      }
      __syncthreads();
    }
    const float u0 = sCol[0][tid], u1 = sCol[1][tid], u2 = sCol[2][tid], u3 = sCol[3][tid];
    for (int j = k0 + 4; j < M_CAL; ++j) {
      if (tid >= j) {
        float a = A[tid + j * M_CAL];
        a = fmaf(-u0, sCol[0][j], a);
        a = fmaf(-u1, sCol[1][j], a);
        a = fmaf(-u2, sCol[2][j], a);
        a = fmaf(-u3, sCol[3][j], a);
        A[tid + j * M_CAL] = a;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
computeDb2DualBatchedK(const float* __restrict__ muAll,
                       const int* __restrict__ keptAll,
                       const int* __restrict__ prunedAll,
                       const float* __restrict__ W2ScAll,
                       const float* __restrict__ dW2SAll,
                       half* __restrict__ db2HalfAll) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C_DIM) return;
  const float* mu = muAll + (size_t)b * I_FULL;
  const int* kept = keptAll + (size_t)b * I_NAR;
  const int* pruned = prunedAll + (size_t)b * P_PRUNE;
  const float* W2Sc = W2ScAll + (size_t)b * P_PRUNE * C_DIM;
  const float* dW2S = dW2SAll + (size_t)b * I_NAR * C_DIM;
  float s = 0.f;
  for (int j = 0; j < P_PRUNE; ++j) s = fmaf(mu[pruned[j]], W2Sc[(size_t)j * C_DIM + c], s);
  for (int k = 0; k < I_NAR; ++k)   s = fmaf(-mu[kept[k]],  dW2S[(size_t)k * C_DIM + c], s);
  db2HalfAll[(size_t)b * C_DIM + c] = __float2half_rn(s);
}

__global__ void __launch_bounds__(256)
addAndMaxW2BatchedK(float* __restrict__ W2SAll,
                    const float* __restrict__ dW2SAll,
                    uint32_t* __restrict__ maxBits) {
  const int b = blockIdx.y;
  constexpr size_t N_W2_4 = ((size_t)I_NAR * C_DIM) >> 2;
  float4* W2S = reinterpret_cast<float4*>(W2SAll + (size_t)b * I_NAR * C_DIM);
  const float4* dW2S = reinterpret_cast<const float4*>(dW2SAll + (size_t)b * I_NAR * C_DIM);
  float mx = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N_W2_4; i += (size_t)gridDim.x * blockDim.x) {
    float4 a = W2S[i];
    const float4 d = dW2S[i];
    a.x += d.x; a.y += d.y; a.z += d.z; a.w += d.w;
    W2S[i] = a;
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) atomicMax(maxBits + b, __float_as_uint(mx));
}

// =========================================================================
// 16a2 / exact16 pure FP16 packing kernels (ZERO FP8/INT8 instructions!)
// =========================================================================

__global__ void __launch_bounds__(256)
packW1KeptF16BatchedK(const half* const* __restrict__ W1s,
                      const int* __restrict__ keptAll,
                      half* __restrict__ dstW1All,
                      bool perm32, int rnd) {
  // 32x32 SMEM tile transpose: grid(48 rowTiles, 24 kTiles, NB), block(32, 8).
  // All 32 warp lanes read from the SAME 6KB k-row (L1/L2 hit) and write coalesced along k!
  __shared__ int sOrigCol[32];
  __shared__ unsigned short sm[32][33];
  const int row0 = blockIdx.x * 32;
  const int k0   = blockIdx.y * 32;
  const int b    = blockIdx.z;
  const int tx = threadIdx.x, ty = threadIdx.y;
  if (ty == 0) {
    const int row = row0 + tx;
    const int t = row >> 6, sub = row & 63, isVal = sub >> 5, r32 = sub & 31;
    const int p32 = perm32 ? (((r32 & 6) << 2) | ((r32 >> 3) << 1) | (r32 & 1)) : r32;
    sOrigCol[tx] = isVal * I_FULL + keptAll[(size_t)b * I_NAR + (t * 32 + p32)];
  }
  __syncthreads();
  const half* W1 = W1s[b];
  const int col = sOrigCol[tx];
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    sm[r][tx] = __half_as_ushort(W1[(size_t)(k0 + r) * (2 * I_FULL) + col]);
  }
  __syncthreads();
  half* dst = dstW1All + (size_t)b * 2 * I_NAR * C_DIM;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    dst[(size_t)(row0 + r) * C_DIM + (k0 + tx)] = swiWRoundH(__ushort_as_half(sm[tx][r]), rnd);
  }
}

// Fused W2_tilde = W2_S + dW2_S directly into perm32 (32x32 SMEM coalesced transpose) or row-major FP16
__global__ void __launch_bounds__(256)
finalizeW2F16FusedBatchedK(const float* __restrict__ W2SAll,
                           const float* __restrict__ dW2SAll,
                           half* __restrict__ dstW2All,
                           bool usePerm32, int rnd) {
  const int b = blockIdx.z;
  constexpr size_t N_W2 = (size_t)I_NAR * C_DIM;
  const float* W2S = W2SAll + (size_t)b * N_W2;
  const float* dW2S = dW2SAll + (size_t)b * N_W2;
  half* dst = dstW2All + (size_t)b * N_W2;
  const int n0 = blockIdx.x * 32;
  const int k0 = blockIdx.y * 32;
  const int tx = threadIdx.x, ty = threadIdx.y;
  if (!usePerm32) {
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
      const size_t idx = (size_t)(k0 + ty + j) * C_DIM + (n0 + tx);
      dst[idx] = swiWRoundH(__float2half_rn(W2S[idx] + dW2S[idx]), rnd);
    }
    return;
  }
  __shared__ float sm[32][33];
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    const size_t idx = (size_t)(k0 + r) * C_DIM + (n0 + tx);
    sm[r][tx] = W2S[idx] + dW2S[idx];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const unsigned r32 = (unsigned)(ty + j);
    const unsigned srcC = ((r32 & 6u) << 2) | ((r32 >> 3) << 1) | (r32 & 1u);
    dst[(size_t)(n0 + r32) * I_NAR + (k0 + tx)] = swiWRoundH(__float2half_rn(sm[tx][srcC]), rnd);
  }
}

// =========================================================================
// 8a2 E4M3 packing kernels (power-of-2 scales matching diffusion.cuh:5241)
// =========================================================================

__global__ void __launch_bounds__(64)
computeW2Pow2ScaleK(const uint32_t* __restrict__ maxBitsW2,
                    float* __restrict__ w2Sc,
                    float* __restrict__ invW2Sc,
                    float topD) {
  const int b = threadIdx.x;
  if (b >= NB) return;
  const float mx2 = __uint_as_float(maxBitsW2[b]);
  const float sc = (mx2 > 0.f) ? exp2f(floorf(log2f(topD / mx2))) : 1.f;
  w2Sc[b] = sc;
  invW2Sc[b] = 1.f / sc;
}

__global__ void __launch_bounds__(256)
packW1KeptE8BatchedK(const half* const* __restrict__ W1s,
                     const int* __restrict__ keptAll,
                     const float* __restrict__ w1Sc,
                     uint8_t* __restrict__ dstW1All,
                     int mode) {
  // 32x32 SMEM tile transpose: grid(48 rowTiles, 24 kTiles, NB), block(32, 8).
  __shared__ int sOrigCol[32];
  __shared__ unsigned short sm[32][33];
  const int row0 = blockIdx.x * 32;
  const int k0   = blockIdx.y * 32;
  const int b    = blockIdx.z;
  const int tx = threadIdx.x, ty = threadIdx.y;
  if (ty == 0) {
    const int row = row0 + tx;
    int isVal, ch;
    if (mode == 3) {
      const int tileN = row / 192, sub192 = row - tileN * 192;
      if (sub192 < 128) {
        const int j = sub192 >> 4, tig = (sub192 & 7) >> 1, bit = sub192 & 1;
        isVal = (sub192 >> 3) & 1;
        ch = tileN * 96 + tig * 16 + j * 2 + bit;
      } else {
        const int s64 = sub192 - 128;
        const int j = s64 >> 4, tig = (s64 & 7) >> 1, bit = s64 & 1;
        isVal = (s64 >> 3) & 1;
        ch = tileN * 96 + 64 + tig * 8 + j * 2 + bit;
      }
    } else if (mode == 2) {
      const int t64 = row >> 7, sub128 = row & 127;
      const int gg = sub128 >> 6, r32 = sub128 & 31;
      const int q = (r32 >> 1) & 3, j = r32 >> 3, bit = r32 & 1;
      isVal = (sub128 >> 5) & 1;
      ch = t64 * 64 + 16 * q + 8 * gg + 2 * j + bit;
    } else {
      const int t = row >> 6, sub = row & 63;
      isVal = sub >> 5;
      ch = t * 32 + (sub & 31);
    }
    sOrigCol[tx] = isVal * I_FULL + keptAll[(size_t)b * I_NAR + ch];
  }
  __syncthreads();
  const half* W1 = W1s[b];
  const int col = sOrigCol[tx];
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    sm[r][tx] = __half_as_ushort(W1[(size_t)(k0 + r) * (2 * I_FULL) + col]);
  }
  __syncthreads();
  const float sc = w1Sc[b];
  uint8_t* dst = dstW1All + (size_t)b * 2 * I_NAR * C_DIM;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    const float v = __half2float(__ushort_as_half(sm[tx][r])) * sc;
    const __nv_fp8_e4m3 q(v);
    dst[(size_t)(row0 + r) * C_DIM + (k0 + tx)] = *reinterpret_cast<const uint8_t*>(&q);
  }
}

__global__ void __launch_bounds__(256)
finalizeW2E8BatchedK(const float* __restrict__ W2SAll,
                     const float* __restrict__ w2Sc,
                     uint8_t* __restrict__ dstW2All,
                     bool usePerm32) {
  // 32x32 SMEM coalesced transpose: grid(24 nTiles, 24 kTiles, NB), block(32, 8).
  __shared__ float sm[32][33];
  const int n0 = blockIdx.x * 32;
  const int k0 = blockIdx.y * 32;
  const int b  = blockIdx.z;
  const int tx = threadIdx.x, ty = threadIdx.y;
  constexpr size_t N_W2 = (size_t)I_NAR * C_DIM;
  const float* W2S = W2SAll + (size_t)b * N_W2;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = ty + j;
    sm[r][tx] = W2S[(size_t)(k0 + r) * C_DIM + (n0 + tx)];
  }
  __syncthreads();
  const float sc = w2Sc[b];
  uint8_t* dst = dstW2All + (size_t)b * N_W2;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const unsigned r32 = (unsigned)(ty + j);
    const unsigned srcC = usePerm32 ? (((r32 & 6u) << 2) | ((r32 >> 3) << 1) | (r32 & 1u)) : r32;
    const float v = sm[tx][srcC] * sc;
    const __nv_fp8_e4m3 q(v);
    dst[(size_t)(n0 + r32) * I_NAR + (k0 + tx)] = *reinterpret_cast<const uint8_t*>(&q);
  }
}

template <bool USE_PDL>
__global__ void __launch_bounds__(192)
addDb2HalfK(half* __restrict__ proj, const half* __restrict__ db2, int krows) {
  const int tid = threadIdx.x;
  const int subRow = (tid >= 96) ? 1 : 0;
  const int col8 = subRow ? (tid - 96) : tid;
  const int row = (int)blockIdx.x * 2 + subRow;
  const uint4 bv = __ldg(reinterpret_cast<const uint4*>(db2) + col8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (USE_PDL) { asm volatile("griddepcontrol.wait;\n"); }
#endif
  if (row < krows) {
    uint4* dst = reinterpret_cast<uint4*>(proj + (size_t)row * C_DIM) + col8;
    uint4 pv = *dst;
    __half2* ph = reinterpret_cast<__half2*>(&pv);
    const __half2* bh = reinterpret_cast<const __half2*>(&bv);
    ph[0] = __hadd2(ph[0], bh[0]);
    ph[1] = __hadd2(ph[1], bh[1]);
    ph[2] = __hadd2(ph[2], bh[2]);
    ph[3] = __hadd2(ph[3], bh[3]);
    *dst = pv;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (USE_PDL) { asm volatile("griddepcontrol.launch_dependents;\n"); }
#endif
}

__global__ void __launch_bounds__(32)
swi768StampGenIdK(uint64_t* __restrict__ d_gen, uint64_t val) {
  if (threadIdx.x == 0) *d_gen = val;
}

__global__ void __launch_bounds__(32)
swi768CheckGenIdK(const uint64_t* __restrict__ d_gen, uint64_t expected, uint32_t* __restrict__ d_err) {
  if (threadIdx.x == 0) {
    if (*d_gen != expected) atomicAdd(d_err, 1u);
  }
}

template <class Fn, class P>
inline void launchSmem(Fn k, dim3 grid, dim3 block, int smem, bool usePdl, cudaStream_t stream, const P& p) {
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    S7_CK(cudaLaunchKernelEx(&cfg, k, p));
  } else {
    k<<<grid, block, (size_t)smem, stream>>>(p);
  }
}

struct State {
  bool allocated = false;
  bool warmed = false;
  bool w2NormReady = false;
  bool w1ScaleReady = false;
  float w1ScaleTopU = 0.f;
  int smCount = 132;
  cublasHandle_t blas = nullptr;

  float lamRel = 0.10f;
  uint64_t genCounter = 0;
  uint64_t lastGenId = 0;
  uint32_t lastNarrowMask = 0xFFFFFFu;
  uint64_t foldId = 0;
  uint64_t foldFitGens[4] = {};
  int foldFitSteps[4] = {};
  int foldFitFallbacks[4] = {};
  int foldFitCount = 0;
  uint32_t h_genErr = 0;
  uint32_t h_foldPivErr = 0;
  float h_fitRelErr[4 * NB] = {};
  uint32_t h_fitPivErr[4 * NB] = {};

  float* d_HcalAll = nullptr;
  float* d_HvalAll = nullptr;     // lazy allocated only when STATS / MAX_ERR / DBG is active
  float* d_muAll = nullptr;
  float* d_varAll = nullptr;
  float* d_w2Norm2All = nullptr;
  float* d_scoreAll = nullptr;
  int* d_keptAll = nullptr;
  int* d_prunedAll = nullptr;
  float* d_lamAll = nullptr;
  float* d_HSAll = nullptr;
  float* d_HScAll = nullptr;
  float* d_KsAll = nullptr;
  float* d_ZAll = nullptr;
  float* d_W2SAll = nullptr;
  float* d_dW2SAll = nullptr;
  float* d_W2ScAll = nullptr;
  uint32_t* d_maxBitsW1 = nullptr;
  uint32_t* d_maxBitsW2 = nullptr;
  float* d_w1Sc = nullptr;        // [24] static checkpoint W1 power-of-2 scales
  float* d_w2Sc = nullptr;        // [24] per-fit W2_tilde power-of-2 scales
  float* d_invW2Sc = nullptr;     // [24] 1 / w2Sc (read directly by swiFp8Down768BiasK!)
  uint32_t* d_pivErrBlk = nullptr;   // [24] per-block failed Cholesky pivot count for current fit
  uint32_t* d_foldPivErr = nullptr;  // [1] cumulative failed Cholesky pivots across this fold
  float* d_relErrBlk = nullptr;      // [24] per-block held-out 64-row relErr for current fit
  float* d_fitRelErr = nullptr;      // [4 * 24] async-downloaded at fold end for AF3_SWI768_STATS=1
  uint32_t* d_fitPivErr = nullptr;   // [4 * 24] async-downloaded at fold end for AF3_SWI768_STATS=1

  const half** d_W1Ptrs = nullptr;
  const half** d_W2Ptrs = nullptr;
  float** d_HSPtrs = nullptr;
  float** d_HScPtrs = nullptr;
  float** d_KsPtrs = nullptr;
  float** d_ZPtrs = nullptr;
  float** d_W2SPtrs = nullptr;
  float** d_dW2SPtrs = nullptr;
  float** d_W2ScPtrs = nullptr;
  float** d_HvalSPtrs = nullptr;
  float** d_HvalScPtrs = nullptr;
  float** d_TsPtrs = nullptr;
  float** d_TscPtrs = nullptr;
  float** d_TdwPtrs = nullptr;

  half* d_W1f16All = nullptr;
  half* d_W2f16All = nullptr;
  uint8_t* d_W1e8All = nullptr;
  uint8_t* d_W2e8All = nullptr;
  half* d_db2HalfAll = nullptr;

  uint64_t* d_genId = nullptr;
  uint32_t* d_genErr = nullptr;

  const half* h_W1orig[NB] = {};
  const half* h_W2orig[NB] = {};
  const half* h_W1key[NB] = {};
  const half* h_W2normKey[NB] = {};
  float h_w1Max[NB] = {};
  float h_w1Sc[NB] = {};

  void ensureAlloc() {
    if (allocated) return;
    allocated = true;
    lamRel = getenv("AF3_SWI768_LAM") ? (float)atof(getenv("AF3_SWI768_LAM")) : 0.10f;
    int dev = 0;
    S7_CK(cudaGetDevice(&dev));
    S7_CK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev));
    S7_CB(cublasCreate(&blas));

    S7_CK(cudaMalloc(&d_HcalAll,    (size_t)NB * M_CAL * I_FULL * sizeof(float)));
    S7_CK(cudaMalloc(&d_muAll,      (size_t)NB * I_FULL * sizeof(float)));
    S7_CK(cudaMalloc(&d_varAll,     (size_t)NB * I_FULL * sizeof(float)));
    S7_CK(cudaMalloc(&d_w2Norm2All, (size_t)NB * I_FULL * sizeof(float)));
    S7_CK(cudaMalloc(&d_scoreAll,   (size_t)NB * I_FULL * sizeof(float)));
    S7_CK(cudaMalloc(&d_keptAll,    (size_t)NB * I_NAR * sizeof(int)));
    S7_CK(cudaMalloc(&d_prunedAll,  (size_t)NB * P_PRUNE * sizeof(int)));
    S7_CK(cudaMalloc(&d_lamAll,     (size_t)NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_HSAll,      (size_t)NB * M_CAL * I_NAR * sizeof(float)));
    S7_CK(cudaMalloc(&d_HScAll,     (size_t)NB * M_CAL * P_PRUNE * sizeof(float)));
    S7_CK(cudaMalloc(&d_KsAll,      (size_t)NB * M_CAL * M_CAL * sizeof(float)));
    S7_CK(cudaMalloc(&d_ZAll,       (size_t)NB * M_CAL * C_DIM * sizeof(float)));
    S7_CK(cudaMalloc(&d_W2SAll,     (size_t)NB * I_NAR * C_DIM * sizeof(float)));
    S7_CK(cudaMalloc(&d_dW2SAll,    (size_t)NB * I_NAR * C_DIM * sizeof(float)));
    S7_CK(cudaMalloc(&d_W2ScAll,    (size_t)NB * P_PRUNE * C_DIM * sizeof(float)));
    S7_CK(cudaMalloc(&d_maxBitsW1,  (size_t)NB * sizeof(uint32_t)));
    S7_CK(cudaMalloc(&d_maxBitsW2,  (size_t)NB * sizeof(uint32_t)));
    S7_CK(cudaMalloc(&d_w1Sc,       (size_t)NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_w2Sc,       (size_t)NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_invW2Sc,    (size_t)NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_pivErrBlk,  (size_t)NB * sizeof(uint32_t)));
    S7_CK(cudaMalloc(&d_foldPivErr, sizeof(uint32_t)));
    S7_CK(cudaMalloc(&d_relErrBlk,  (size_t)NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_fitRelErr,  (size_t)4 * NB * sizeof(float)));
    S7_CK(cudaMalloc(&d_fitPivErr,  (size_t)4 * NB * sizeof(uint32_t)));
    S7_CK(cudaMalloc(&d_db2HalfAll, (size_t)NB * C_DIM * sizeof(half)));
    S7_CK(cudaMalloc(&d_genId,      sizeof(uint64_t)));
    S7_CK(cudaMalloc(&d_genErr,     sizeof(uint32_t)));

    S7_CK(cudaMalloc(&d_W1Ptrs,     NB * sizeof(half*)));
    S7_CK(cudaMalloc(&d_W2Ptrs,     NB * sizeof(half*)));
    S7_CK(cudaMalloc(&d_HSPtrs,     NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_HScPtrs,    NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_KsPtrs,     NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_ZPtrs,      NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_W2SPtrs,    NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_dW2SPtrs,   NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_W2ScPtrs,   NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_HvalSPtrs,  NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_HvalScPtrs, NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_TsPtrs,     NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_TscPtrs,    NB * sizeof(float*)));
    S7_CK(cudaMalloc(&d_TdwPtrs,    NB * sizeof(float*)));

    float *hHS[NB], *hHSc[NB], *hKs[NB], *hZ[NB], *hW2S[NB], *hdW2S[NB], *hW2Sc[NB];
    float *hHvS[NB], *hHvSc[NB], *hTs[NB], *hTsc[NB], *hTdw[NB];
    constexpr size_t VAL_SLICE = (size_t)NB * M_VAL * C_DIM; // 4 slices fit inside d_ZAll (NB * 256 * 768)
    for (int b = 0; b < NB; ++b) {
      hHS[b]   = d_HSAll   + (size_t)b * M_CAL * I_NAR;
      hHSc[b]  = d_HScAll  + (size_t)b * M_CAL * P_PRUNE;
      hKs[b]   = d_KsAll   + (size_t)b * M_CAL * M_CAL;
      hZ[b]    = d_ZAll    + (size_t)b * M_CAL * C_DIM;
      hW2S[b]  = d_W2SAll  + (size_t)b * I_NAR * C_DIM;
      hdW2S[b] = d_dW2SAll + (size_t)b * I_NAR * C_DIM;
      hW2Sc[b] = d_W2ScAll + (size_t)b * P_PRUNE * C_DIM;
      hHvS[b]  = d_HSAll   + (size_t)b * M_VAL * I_NAR;
      hHvSc[b] = d_HScAll  + (size_t)b * M_VAL * P_PRUNE;
      hTs[b]   = d_ZAll + 0 * VAL_SLICE + (size_t)b * M_VAL * C_DIM;
      hTsc[b]  = d_ZAll + 1 * VAL_SLICE + (size_t)b * M_VAL * C_DIM;
      hTdw[b]  = d_ZAll + 2 * VAL_SLICE + (size_t)b * M_VAL * C_DIM;
    }
    S7_CK(cudaMemcpy(d_HSPtrs,     hHS,   sizeof(hHS),   cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_HScPtrs,    hHSc,  sizeof(hHSc),  cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_KsPtrs,     hKs,   sizeof(hKs),   cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_ZPtrs,      hZ,    sizeof(hZ),    cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_W2SPtrs,    hW2S,  sizeof(hW2S),  cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_dW2SPtrs,   hdW2S, sizeof(hdW2S), cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_W2ScPtrs,   hW2Sc, sizeof(hW2Sc), cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_HvalSPtrs,  hHvS,  sizeof(hHvS),  cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_HvalScPtrs, hHvSc, sizeof(hHvSc), cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_TsPtrs,     hTs,   sizeof(hTs),   cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_TscPtrs,    hTsc,  sizeof(hTsc),  cudaMemcpyHostToDevice));
    S7_CK(cudaMemcpy(d_TdwPtrs,    hTdw,  sizeof(hTdw),  cudaMemcpyHostToDevice));
  }

  void ensureValBuf() {
    if (!d_HvalAll) S7_CK(cudaMalloc(&d_HvalAll, (size_t)NB * M_VAL * I_FULL * sizeof(float)));
  }

  void ensureF16Weights() {
    if (!d_W1f16All) S7_CK(cudaMalloc(&d_W1f16All, (size_t)NB * 2 * I_NAR * C_DIM * sizeof(half)));
    if (!d_W2f16All) S7_CK(cudaMalloc(&d_W2f16All, (size_t)NB * I_NAR * C_DIM * sizeof(half)));
  }

  void ensureE8Weights() {
    if (!d_W1e8All) S7_CK(cudaMalloc(&d_W1e8All, (size_t)NB * 2 * I_NAR * C_DIM * sizeof(uint8_t)));
    if (!d_W2e8All) S7_CK(cudaMalloc(&d_W2e8All, (size_t)NB * I_NAR * C_DIM * sizeof(uint8_t)));
  }

  void warmup() {
    if (warmed) return;
    ensureAlloc();
    warmed = true;
    std::vector<float> hEye((size_t)M_CAL * M_CAL, 0.f);
    for (int i = 0; i < M_CAL; ++i) hEye[(size_t)i * M_CAL + i] = 1.f;
    for (int b = 0; b < NB; ++b)
      S7_CK(cudaMemcpy(d_KsAll + (size_t)b * M_CAL * M_CAL, hEye.data(),
                       (size_t)M_CAL * M_CAL * sizeof(float), cudaMemcpyHostToDevice));
    S7_CK(cudaMemset(d_HSAll, 0, (size_t)NB * M_CAL * I_NAR * sizeof(float)));
    S7_CK(cudaMemset(d_HScAll, 0, (size_t)NB * M_CAL * P_PRUNE * sizeof(float)));
    S7_CK(cudaMemset(d_W2ScAll, 0, (size_t)NB * P_PRUNE * C_DIM * sizeof(float)));
    S7_CK(cudaMemset(d_ZAll, 0, (size_t)NB * M_CAL * C_DIM * sizeof(float)));
    const float one = 1.f, zero = 0.f;
    S7_CB(cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M_CAL, M_CAL, I_NAR,
                              &one, (const void* const*)d_HSPtrs, CUDA_R_32F, I_NAR,
                              (const void* const*)d_HSPtrs, CUDA_R_32F, I_NAR,
                              &zero, (void* const*)d_KsPtrs, CUDA_R_32F, M_CAL,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    for (int b = 0; b < NB; ++b)
      S7_CK(cudaMemcpy(d_KsAll + (size_t)b * M_CAL * M_CAL, hEye.data(),
                       (size_t)M_CAL * M_CAL * sizeof(float), cudaMemcpyHostToDevice));
    S7_CB(cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_T, M_CAL, C_DIM, P_PRUNE,
                              &one, (const void* const*)d_HScPtrs, CUDA_R_32F, P_PRUNE,
                              (const void* const*)d_W2ScPtrs, CUDA_R_32F, C_DIM,
                              &zero, (void* const*)d_ZPtrs, CUDA_R_32F, M_CAL,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    spotrfBatched256K<<<NB, 256>>>(d_KsAll, nullptr, nullptr, nullptr);
    S7_CB(cublasStrsmBatched(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                             M_CAL, C_DIM, &one, (const float* const*)d_KsPtrs, M_CAL, d_ZPtrs, M_CAL, NB));
    S7_CB(cublasStrsmBatched(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                             M_CAL, C_DIM, &one, (const float* const*)d_KsPtrs, M_CAL, d_ZPtrs, M_CAL, NB));
    S7_CB(cublasGemmBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_T, C_DIM, I_NAR, M_CAL,
                              &one, (const void* const*)d_ZPtrs, CUDA_R_32F, M_CAL,
                              (const void* const*)d_HSPtrs, CUDA_R_32F, I_NAR,
                              &zero, (void* const*)d_dW2SPtrs, CUDA_R_32F, C_DIM,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    S7_CB(cublasGemmBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, C_DIM, M_VAL, I_NAR,
                              &one, (const void* const*)d_W2SPtrs, CUDA_R_32F, C_DIM,
                              (const void* const*)d_HvalSPtrs, CUDA_R_32F, I_NAR,
                              &zero, (void* const*)d_TsPtrs, CUDA_R_32F, C_DIM,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    S7_CK(cudaDeviceSynchronize());
  }

  ~State() {
    if (!allocated) return;
    cudaFree(d_HcalAll); if (d_HvalAll) cudaFree(d_HvalAll);
    cudaFree(d_muAll); cudaFree(d_varAll); cudaFree(d_w2Norm2All);
    cudaFree(d_scoreAll); cudaFree(d_keptAll); cudaFree(d_prunedAll); cudaFree(d_lamAll);
    cudaFree(d_HSAll); cudaFree(d_HScAll); cudaFree(d_KsAll); cudaFree(d_ZAll);
    cudaFree(d_W2SAll); cudaFree(d_dW2SAll); cudaFree(d_W2ScAll);
    cudaFree(d_maxBitsW1); cudaFree(d_maxBitsW2);
    cudaFree(d_w1Sc); cudaFree(d_w2Sc); cudaFree(d_invW2Sc);
    cudaFree(d_pivErrBlk); cudaFree(d_foldPivErr); cudaFree(d_relErrBlk);
    cudaFree(d_fitRelErr); cudaFree(d_fitPivErr);
    cudaFree(d_db2HalfAll); cudaFree(d_genId); cudaFree(d_genErr);
    cudaFree(d_W1Ptrs); cudaFree(d_W2Ptrs);
    cudaFree(d_HSPtrs); cudaFree(d_HScPtrs); cudaFree(d_KsPtrs); cudaFree(d_ZPtrs);
    cudaFree(d_W2SPtrs); cudaFree(d_dW2SPtrs); cudaFree(d_W2ScPtrs);
    cudaFree(d_HvalSPtrs); cudaFree(d_HvalScPtrs);
    cudaFree(d_TsPtrs); cudaFree(d_TscPtrs); cudaFree(d_TdwPtrs);
    if (d_W1f16All) cudaFree(d_W1f16All);
    if (d_W2f16All) cudaFree(d_W2f16All);
    if (d_W1e8All) cudaFree(d_W1e8All);
    if (d_W2e8All) cudaFree(d_W2e8All);
    if (blas) cublasDestroy(blas);
  }
};

thread_local State G;
thread_local ActiveCtx CTX;

} // namespace detail
using namespace detail;

int mode()      { static const int v = getenv("AF3_SWI768")       ? atoi(getenv("AF3_SWI768"))       : 0;  return v; }
int startStep() { static const int v = getenv("AF3_SWI768_START") ? atoi(getenv("AF3_SWI768_START")) : -1; return v; }
int refStep()   { static const int v = getenv("AF3_SWI768_REF")   ? atoi(getenv("AF3_SWI768_REF"))   : -1; return v; }
int endStep()   { static const int v = getenv("AF3_SWI768_END")   ? atoi(getenv("AF3_SWI768_END"))   : 99; return v; }
int minN(bool isFp8) {
  static const int env = getenv("AF3_SWI768_MINN") ? atoi(getenv("AF3_SWI768_MINN")) : -1;
  return (env >= 0) ? env : (isFp8 ? 512 : 192);
}
int statsLevel() { static const int v = getenv("AF3_SWI768_STATS") ? atoi(getenv("AF3_SWI768_STATS")) : 0; return v; }
float maxErr()   { static const float v = getenv("AF3_SWI768_MAX_ERR") ? (float)atof(getenv("AF3_SWI768_MAX_ERR")) : 0.f; return v; }
int dbgLevel()   { static const int v = getenv("AF3_SWI768_DBG")   ? atoi(getenv("AF3_SWI768_DBG"))   : 0;  return v; }
inline bool needValCheck() { return statsLevel() > 0 || maxErr() > 0.f || dbgLevel() > 0; }
ActiveCtx& ctx() { return CTX; }

void warmupOnce() {
  if (!enabled()) return;
  G.warmup();
}

void beginFold(cudaStream_t stream) {
  if (!enabled()) return;
  G.ensureAlloc();
  if (needValCheck()) G.ensureValBuf();
  if (!G.warmed) G.warmup();
  G.foldId++;
  G.foldFitCount = 0;
  G.lastGenId = 0;
  G.lastNarrowMask = 0xFFFFFFu;
  CTX.narrowMask = 0xFFFFFFu;
  std::memset(G.foldFitSteps, 0, sizeof(G.foldFitSteps));
  std::memset(G.foldFitFallbacks, 0, sizeof(G.foldFitFallbacks));
  swi768StampGenIdK<<<1, 1, 0, stream>>>(G.d_genId, 0ull);
  S7_CK(cudaMemsetAsync(G.d_genErr, 0, sizeof(uint32_t), stream));
  S7_CK(cudaMemsetAsync(G.d_foldPivErr, 0, sizeof(uint32_t), stream));
}

void finishFoldAsync(cudaStream_t stream) {
  if (!enabled() || !G.allocated) return;
  G.h_genErr = 0u;
  G.h_foldPivErr = 0u;
  swi768StampGenIdK<<<1, 1, 0, stream>>>(G.d_genId, 0ull);
  S7_CK(cudaMemcpyAsync(&G.h_genErr, G.d_genErr, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  S7_CK(cudaMemcpyAsync(&G.h_foldPivErr, G.d_foldPivErr, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  const int nRec = std::min(G.foldFitCount, 4);
  if (statsLevel() > 0 && nRec > 0) {
    S7_CK(cudaMemcpyAsync(G.h_fitRelErr, G.d_fitRelErr, (size_t)nRec * NB * sizeof(float), cudaMemcpyDeviceToHost, stream));
    S7_CK(cudaMemcpyAsync(G.h_fitPivErr, G.d_fitPivErr, (size_t)nRec * NB * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  }
}

uint32_t checkFoldErr() {
  if (!enabled() || !G.allocated) return 0u;
  const uint32_t err = G.h_genErr;
  const uint32_t pivTot = G.h_foldPivErr;
  if (statsLevel() > 0) {
    const int nRec = std::min(G.foldFitCount, 4);
    for (int f = 0; f < nRec; ++f) {
      float sumR = 0.f, maxR = 0.f, minR = 1e30f;
      int maxB = 0;
      uint32_t pivF = 0u;
      for (int b = 0; b < NB; ++b) {
        const float r = G.h_fitRelErr[f * NB + b];
        sumR += r;
        if (r > maxR) { maxR = r; maxB = b; }
        if (r < minR) minR = r;
        pivF += G.h_fitPivErr[f * NB + b];
      }
      fprintf(stderr,
              "[SWI768_STATS] fold=%llu fit=%d step=%d meanRelErr=%.5f maxRelErr=%.5f(b%02d) minRelErr=%.5f pivErr=%u fallback=%d/24 cutoff=%.4f\n",
              (unsigned long long)G.foldId, f + 1, G.foldFitSteps[f],
              sumR / (float)NB, maxR, maxB, minR, pivF, G.foldFitFallbacks[f], maxErr());
    }
  }
  if (dbgLevel() > 0) {
    if (G.foldFitCount > 2) {
      fprintf(stderr, "[SWI768_GEN] fold=%llu fits=%d fit1=%llu fit2=%llu fit3=%llu genErr=%u pivErr=%u\n",
              (unsigned long long)G.foldId, G.foldFitCount,
              (unsigned long long)G.foldFitGens[0],
              (unsigned long long)G.foldFitGens[1],
              (unsigned long long)G.foldFitGens[2],
              err, pivTot);
    } else {
      fprintf(stderr, "[SWI768_GEN] fold=%llu fits=%d fit1=%llu fit2=%llu genErr=%u pivErr=%u\n",
              (unsigned long long)G.foldId, G.foldFitCount,
              (unsigned long long)(G.foldFitCount > 0 ? G.foldFitGens[0] : 0ull),
              (unsigned long long)(G.foldFitCount > 1 ? G.foldFitGens[1] : 0ull),
              err, pivTot);
    }
  }
  G.lastGenId = 0;
  G.lastNarrowMask = 0xFFFFFFu;
  if (pivTot > 0u && maxErr() <= 0.f) {
    fprintf(stderr, "AF3_SWI768: Cholesky pivot failure (%u failed pivots; rerun with AF3_SWI768_MAX_ERR>0 for per-block I=1536 fallback)\n", pivTot);
  }
  return err;
}

uint32_t endFold(cudaStream_t stream) {
  if (!enabled() || !G.allocated) return 0u;
  finishFoldAsync(stream);
  S7_CK(cudaStreamSynchronize(stream));
  return checkFoldErr();
}

void forget() {
  G.w2NormReady = false;
  G.w1ScaleReady = false;
  G.w1ScaleTopU = 0.f;
  std::memset(G.h_W1key, 0, sizeof(G.h_W1key));
  std::memset(G.h_W2normKey, 0, sizeof(G.h_W2normKey));
  G.lastGenId = 0;
}

void sampleBlock(int b, int krows, const void* gated, bool isE4M3, float downScale,
                 const half* w1, const half* w2, cudaStream_t stream) {
  G.ensureAlloc();
  const bool doVal = needValCheck();
  if (doVal) G.ensureValBuf();
  G.h_W1orig[b] = w1;
  G.h_W2orig[b] = w2;
  constexpr unsigned grid = (unsigned)(I_FULL / 32);
  float* hcal = G.d_HcalAll + (size_t)b * M_CAL * I_FULL;
  float* mu   = G.d_muAll   + (size_t)b * I_FULL;
  float* var  = G.d_varAll  + (size_t)b * I_FULL;
  if (isE4M3) {
    const float invDs = 1.f / downScale;
    sampleCenterSwiSingleK<true><<<grid, 256, 0, stream>>>(gated, hcal, mu, var, krows, invDs);
    if (doVal) {
      float* hval = G.d_HvalAll + (size_t)b * M_VAL * I_FULL;
      sampleValSwiSingleK<true><<<grid, 256, 0, stream>>>(gated, hval, krows, invDs);
    }
  } else {
    sampleCenterSwiSingleK<false><<<grid, 256, 0, stream>>>(gated, hcal, mu, var, krows, 1.f);
    if (doVal) {
      float* hval = G.d_HvalAll + (size_t)b * M_VAL * I_FULL;
      sampleValSwiSingleK<false><<<grid, 256, 0, stream>>>(gated, hval, krows, 1.f);
    }
  }
}

uint64_t fitAndPackAll24(bool isFp8, int packMode8, float topU, float topD,
                         bool f16Perm32, int w1Rnd, int w2Rnd, bool w2UsePerm32,
                         int stepNum, cudaStream_t stream) {
  G.ensureAlloc();
  if (isFp8) G.ensureE8Weights();
  else       G.ensureF16Weights();

  S7_CB(cublasSetStream(G.blas, stream));

  const bool dbg = dbgLevel() > 0;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (dbg) { S7_CK(cudaEventCreate(&ev0)); S7_CK(cudaEventCreate(&ev1)); S7_CK(cudaEventRecord(ev0, stream)); }

  S7_CK(cudaMemcpyAsync(G.d_W1Ptrs, G.h_W1orig, NB * sizeof(half*), cudaMemcpyHostToDevice, stream));
  S7_CK(cudaMemcpyAsync(G.d_W2Ptrs, G.h_W2orig, NB * sizeof(half*), cudaMemcpyHostToDevice, stream));

  bool sameW2 = G.w2NormReady;
  if (sameW2) {
    for (int b = 0; b < NB; ++b) if (G.h_W2orig[b] != G.h_W2normKey[b]) { sameW2 = false; break; }
  }
  if (!sameW2) {
    w2RowNorm2BatchedK<<<dim3((unsigned)((I_FULL + 255) / 256), NB), 256, 0, stream>>>(G.d_W2Ptrs, G.d_w2Norm2All);
    std::memcpy(G.h_W2normKey, G.h_W2orig, sizeof(G.h_W2normKey));
    G.w2NormReady = true;
  }

  // Static full-W1 absMax cached once per checkpoint; topU changes rescale on host with ZERO stream sync!
  if (isFp8) {
    bool sameW1Ptrs = G.w1ScaleReady;
    if (sameW1Ptrs) {
      for (int b = 0; b < NB; ++b) if (G.h_W1orig[b] != G.h_W1key[b]) { sameW1Ptrs = false; break; }
    }
    if (!sameW1Ptrs) {
      S7_CK(cudaMemsetAsync(G.d_maxBitsW1, 0, NB * sizeof(uint32_t), stream));
      maxAbsW1FullBatchedK<<<dim3(32, NB), 256, 0, stream>>>(G.d_W1Ptrs, G.d_maxBitsW1);
      uint32_t hMx1[NB];
      S7_CK(cudaMemcpyAsync(hMx1, G.d_maxBitsW1, sizeof(hMx1), cudaMemcpyDeviceToHost, stream));
      S7_CK(cudaStreamSynchronize(stream));
      for (int b = 0; b < NB; ++b) std::memcpy(&G.h_w1Max[b], &hMx1[b], 4);
      std::memcpy(G.h_W1key, G.h_W1orig, sizeof(G.h_W1key));
      G.w1ScaleReady = true;
      G.w1ScaleTopU = -1.f;
    }
    if (G.w1ScaleTopU != topU) {
      for (int b = 0; b < NB; ++b) {
        const float mx = G.h_w1Max[b];
        G.h_w1Sc[b] = (mx > 0.f) ? exp2f(floorf(log2f(topU / mx))) : 1.f;
      }
      S7_CK(cudaMemcpyAsync(G.d_w1Sc, G.h_w1Sc, sizeof(G.h_w1Sc), cudaMemcpyHostToDevice, stream));
      G.w1ScaleTopU = topU;
    }
  }

  // 1) Score, top-K bitonic sort, gather W2_S/W2_Sc, compute lambda, gather H_S/H_Sc
  scoreFromVarBatchedK<<<dim3((unsigned)((I_FULL + 255) / 256), NB), 256, 0, stream>>>(
      G.d_varAll, G.d_w2Norm2All, G.d_scoreAll);
  topKBitonicBatchedK<<<NB, 1024, 0, stream>>>(G.d_scoreAll, G.d_keptAll, G.d_prunedAll);
  gatherW2BatchedK<<<dim3((unsigned)(((size_t)I_NAR * C_DIM + 255) / 256), NB), 256, 0, stream>>>(
      G.d_W2Ptrs, G.d_keptAll, G.d_prunedAll, G.d_W2SAll, G.d_W2ScAll);
  computeLamFromVarBatchedK<<<NB, 256, 0, stream>>>(G.d_varAll, G.d_keptAll, G.d_lamAll, G.lamRel);
  gatherHSubBatchedK<<<dim3((unsigned)(((size_t)M_CAL * I_NAR + 255) / 256), NB), 256, 0, stream>>>(
      G.d_HcalAll, G.d_keptAll, G.d_prunedAll, G.d_HSAll, G.d_HScAll);

  // 2) Batched 256x256 Dual-Ridge (Woodbury push-through)
  const float maxErrCut = maxErr();
  const bool doVal = needValCheck();
  S7_CK(cudaMemsetAsync(G.d_pivErrBlk, 0, NB * sizeof(uint32_t), stream));
  const float one = 1.f, zero = 0.f, invM = 1.f / (float)M_CAL;
  S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_N, M_CAL, M_CAL, I_NAR,
                            &invM, (const void* const*)G.d_HSPtrs, CUDA_R_32F, I_NAR,
                            (const void* const*)G.d_HSPtrs, CUDA_R_32F, I_NAR,
                            &zero, (void* const*)G.d_KsPtrs, CUDA_R_32F, M_CAL,
                            NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_T, M_CAL, C_DIM, P_PRUNE,
                            &one, (const void* const*)G.d_HScPtrs, CUDA_R_32F, P_PRUNE,
                            (const void* const*)G.d_W2ScPtrs, CUDA_R_32F, C_DIM,
                            &zero, (void* const*)G.d_ZPtrs, CUDA_R_32F, M_CAL,
                            NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  addDiagKsBatchedK<<<dim3(1, NB), M_CAL, 0, stream>>>(G.d_KsAll, G.d_lamAll);
  // Pivot safety: always count failed pivots (d <= 1e-12) per-block and per-fold; on the default no-sync path
  // (maxErrCut <= 0) also flag d_genErr so a failed pivot is never silent (when maxErrCut > 0, failing blocks
  // are masked out below and fall back cleanly to full I=1536).
  spotrfBatched256K<<<NB, 256, 0, stream>>>(G.d_KsAll, G.d_pivErrBlk, G.d_foldPivErr,
                                            (maxErrCut <= 0.f) ? G.d_genErr : nullptr);
  S7_CB(cublasStrsmBatched(G.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                           M_CAL, C_DIM, &one, (const float* const*)G.d_KsPtrs, M_CAL, G.d_ZPtrs, M_CAL, NB));
  S7_CB(cublasStrsmBatched(G.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                           M_CAL, C_DIM, &one, (const float* const*)G.d_KsPtrs, M_CAL, G.d_ZPtrs, M_CAL, NB));
  S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_T, CUBLAS_OP_T, C_DIM, I_NAR, M_CAL,
                            &invM, (const void* const*)G.d_ZPtrs, CUDA_R_32F, M_CAL,
                            (const void* const*)G.d_HSPtrs, CUDA_R_32F, I_NAR,
                            &zero, (void* const*)G.d_dW2SPtrs, CUDA_R_32F, C_DIM,
                            NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

  // 3) Compute db2 (must precede held-out check and in-place W2S += dW2S)
  computeDb2DualBatchedK<<<dim3((unsigned)((C_DIM + 255) / 256), NB), 256, 0, stream>>>(
      G.d_muAll, G.d_keptAll, G.d_prunedAll, G.d_W2ScAll, G.d_dW2SAll, G.d_db2HalfAll);

  // 3b) Optional held-out 64-row relative Frobenius error check (reuses dead d_HSAll/d_HScAll/d_ZAll -> 0 extra scratch!)
  const int fitIdx = G.foldFitCount;
  if (doVal) {
    G.ensureValBuf();
    gatherHvalSubBatchedK<<<dim3((unsigned)(((size_t)M_VAL * I_NAR + 255) / 256), NB), 256, 0, stream>>>(
        G.d_HvalAll, G.d_keptAll, G.d_prunedAll, G.d_HSAll, G.d_HScAll);
    S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_N, CUBLAS_OP_N, C_DIM, M_VAL, I_NAR,
                              &one, (const void* const*)G.d_W2SPtrs, CUDA_R_32F, C_DIM,
                              (const void* const*)G.d_HvalSPtrs, CUDA_R_32F, I_NAR,
                              &zero, (void* const*)G.d_TsPtrs, CUDA_R_32F, C_DIM,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_N, CUBLAS_OP_N, C_DIM, M_VAL, P_PRUNE,
                              &one, (const void* const*)G.d_W2ScPtrs, CUDA_R_32F, C_DIM,
                              (const void* const*)G.d_HvalScPtrs, CUDA_R_32F, P_PRUNE,
                              &zero, (void* const*)G.d_TscPtrs, CUDA_R_32F, C_DIM,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    S7_CB(cublasGemmBatchedEx(G.blas, CUBLAS_OP_N, CUBLAS_OP_N, C_DIM, M_VAL, I_NAR,
                              &one, (const void* const*)G.d_dW2SPtrs, CUDA_R_32F, C_DIM,
                              (const void* const*)G.d_HvalSPtrs, CUDA_R_32F, I_NAR,
                              &zero, (void* const*)G.d_TdwPtrs, CUDA_R_32F, C_DIM,
                              NB, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    constexpr size_t VAL_SLICE = (size_t)NB * M_VAL * C_DIM;
    computeValRelErrBatchedK<<<NB, 256, 0, stream>>>(
        G.d_ZAll + 0 * VAL_SLICE, G.d_ZAll + 1 * VAL_SLICE, G.d_ZAll + 2 * VAL_SLICE,
        G.d_db2HalfAll, G.d_relErrBlk);
    if (fitIdx < 4) {
      S7_CK(cudaMemcpyAsync(G.d_fitRelErr + fitIdx * NB, G.d_relErrBlk, NB * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      S7_CK(cudaMemcpyAsync(G.d_fitPivErr + fitIdx * NB, G.d_pivErrBlk, NB * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
    }
  }

  // 3c) Pack compact narrow weights into dedicated dynamic buffers
  const dim3 gridW1(48u, 24u, (unsigned)NB);
  const dim3 gridW2(24u, 24u, (unsigned)NB);
  const dim3 blkT(32u, 8u);
  if (isFp8) {
    S7_CK(cudaMemsetAsync(G.d_maxBitsW2, 0, NB * sizeof(uint32_t), stream));
    addAndMaxW2BatchedK<<<dim3(32, NB), 256, 0, stream>>>(G.d_W2SAll, G.d_dW2SAll, G.d_maxBitsW2);
    computeW2Pow2ScaleK<<<1, 64, 0, stream>>>(G.d_maxBitsW2, G.d_w2Sc, G.d_invW2Sc, topD);
    const int mode8 = (packMode8 == 2 || packMode8 == 4) ? 2 : (packMode8 == 3) ? 3 : 0;
    packW1KeptE8BatchedK<<<gridW1, blkT, 0, stream>>>(G.d_W1Ptrs, G.d_keptAll, G.d_w1Sc, G.d_W1e8All, mode8);
    finalizeW2E8BatchedK<<<gridW2, blkT, 0, stream>>>(G.d_W2SAll, G.d_w2Sc, G.d_W2e8All, w2UsePerm32);
  } else {
    packW1KeptF16BatchedK<<<gridW1, blkT, 0, stream>>>(G.d_W1Ptrs, G.d_keptAll, G.d_W1f16All, f16Perm32, w1Rnd);
    finalizeW2F16FusedBatchedK<<<gridW2, blkT, 0, stream>>>(G.d_W2SAll, G.d_dW2SAll, G.d_W2f16All, w2UsePerm32, w2Rnd);
    if (dbg) {
      S7_CK(cudaMemsetAsync(G.d_maxBitsW2, 0, NB * sizeof(uint32_t), stream));
      addAndMaxW2BatchedK<<<dim3(32, NB), 256, 0, stream>>>(G.d_W2SAll, G.d_dW2SAll, G.d_maxBitsW2);
    }
  }

  // 4) Stamp monotonic generation ID on GPU AFTER all dynamic packs finish (0 sync when maxErrCut <= 0)
  const uint64_t newGen = ++G.genCounter;
  G.lastGenId = newGen;
  if (fitIdx < 4) {
    G.foldFitGens[fitIdx] = newGen;
    G.foldFitSteps[fitIdx] = stepNum;
    G.foldFitFallbacks[fitIdx] = 0;
  }
  G.foldFitCount++;
  swi768StampGenIdK<<<1, 1, 0, stream>>>(G.d_genId, newGen);

  if (maxErrCut > 0.f) {
    float hRel[NB];
    uint32_t hPiv[NB];
    S7_CK(cudaMemcpyAsync(hRel, G.d_relErrBlk, sizeof(hRel), cudaMemcpyDeviceToHost, stream));
    S7_CK(cudaMemcpyAsync(hPiv, G.d_pivErrBlk, sizeof(hPiv), cudaMemcpyDeviceToHost, stream));
    S7_CK(cudaStreamSynchronize(stream));
    uint32_t mask = 0u;
    int nFb = 0;
    float maxR = 0.f;
    uint32_t sumPiv = 0u;
    for (int b = 0; b < NB; ++b) {
      sumPiv += hPiv[b];
      if (std::isfinite(hRel[b]) && hRel[b] > maxR) maxR = hRel[b];
      if (hPiv[b] == 0u && std::isfinite(hRel[b]) && hRel[b] <= maxErrCut) {
        mask |= (1u << b);
      } else {
        ++nFb;
      }
    }
    G.lastNarrowMask = mask;
    CTX.narrowMask = mask;
    if (fitIdx < 4) G.foldFitFallbacks[fitIdx] = nFb;
    if (nFb > 0) {
      fprintf(stderr, "[SWI768_FALLBACK] fold=%llu step=%d fallback=%d/24 blocks to full I=1536 (maxRelErr=%.5f cutoff=%.4f pivErr=%u)\n",
              (unsigned long long)G.foldId, stepNum, nFb, maxR, maxErrCut, sumPiv);
    }
  } else {
    G.lastNarrowMask = 0xFFFFFFu;
    CTX.narrowMask = 0xFFFFFFu;
  }

  if (dbg) {
    S7_CK(cudaEventRecord(ev1, stream));
    S7_CK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    S7_CK(cudaEventElapsedTime(&ms, ev0, ev1));
    uint32_t hMx[NB];
    S7_CK(cudaMemcpy(hMx, G.d_maxBitsW2, sizeof(hMx), cudaMemcpyDeviceToHost));
    float mxAll = 0.f;
    for (int b = 0; b < NB; ++b) { float v; std::memcpy(&v, &hMx[b], 4); mxAll = std::max(mxAll, v); }
    fprintf(stderr, "[SWI768_FIT] fold=%llu step=%d gen=%llu fp8=%d pm=%d p32=%d fit_ms=%.3f maxW2_tilde=%.3f\n",
            (unsigned long long)G.foldId, stepNum, (unsigned long long)newGen,
            isFp8 ? 1 : 0, packMode8, f16Perm32 ? 1 : 0, ms, mxAll);
    S7_CK(cudaEventDestroy(ev0));
    S7_CK(cudaEventDestroy(ev1));
  }
  return newGen;
}

void checkGenId(uint64_t expectedGen, cudaStream_t stream) {
  swi768CheckGenIdK<<<1, 1, 0, stream>>>(G.d_genId, expectedGen, G.d_genErr);
}

void addDb2Half(int b, half* proj, int krows, bool usePdl, cudaStream_t stream) {
  const unsigned grid = (unsigned)((krows + 1) >> 1);
  const half* db2 = G.d_db2HalfAll + (size_t)b * C_DIM;
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(192); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    S7_CK(cudaLaunchKernelEx(&cfg, addDb2HalfK<true>, proj, db2, krows));
  } else {
    addDb2HalfK<false><<<grid, 192, 0, stream>>>(proj, db2, krows);
  }
}

void launchUpE8_64x192(int b, const uint8_t* x8, uint8_t* out8, int T, float x8ScU, float downScale,
                       bool usePdl, cudaStream_t stream) {
  constexpr int smem = 6 * (64 + 192) * 128 + 256;
  static thread_local bool attrSet = false;
  if (!attrSet) {
    S7_CK(cudaFuncSetAttribute(swi768k::swiUpE8_64x192K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  swi768k::Up64P p{};
  swi768k::makeMap2D128(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, 768, T, 768, 128, 64);
  swi768k::makeMap2D128(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w1E8(b), 768, 1536, 768, 128, 192);
  p.out = out8; p.T = T; p.scIn = 1.f / (x8ScU * G.h_w1Sc[b]); p.scOut = downScale;
  const dim3 grid((unsigned)((T + 63) / 64), 8u);
  launchSmem(swi768k::swiUpE8_64x192K, grid, dim3(128), smem, usePdl, stream, p);
}

void launchUpF16_64x192(int b, const half* x, half* out, int T, bool usePdl, cudaStream_t stream) {
  constexpr int smem = 6 * (64 + 192) * 128 + 256;
  static thread_local bool attrSet = false;
  if (!attrSet) {
    S7_CK(cudaFuncSetAttribute(swi768k::swiUpF16_64x192K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  swi768k::Up64P p{};
  swi768k::makeMap2D128(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, 768, T, 768 * 2, 64, 64);
  swi768k::makeMap2D128(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1F16(b), 768, 1536, 768 * 2, 64, 96);
  p.out = out; p.T = T; p.scIn = 1.f; p.scOut = 1.f;
  const dim3 grid((unsigned)((T + 63) / 64), 8u);
  launchSmem(swi768k::swiUpF16_64x192K, grid, dim3(128), smem, usePdl, stream, p);
}

template <int NW, int BN, int ST, bool HACC8>
inline void goDownFp8(const uint8_t* x8, const uint8_t* w8, half* out, const half* db2,
                      const float* invW2Ptr, unsigned* pvOvf, int M, int liveM, float invDownScale,
                      bool usePdl, cudaStream_t stream) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 256;
  static thread_local bool attrSet = false;
  if (!attrSet) {
    S7_CK(cudaFuncSetAttribute(swi768k::swiFp8Down768BiasK<NW, BN, ST, HACC8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  swi768k::DownFp8P p{};
  const int boxX = (NW == 3) ? 96 : BM;
  const int boxW = (BN == 256) ? 256 : 96;
  swi768k::makeMap2D128(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, 768, M, 768, BK, boxX);
  swi768k::makeMap2D128(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, 768, 768, 768, BK, boxW);
  p.out = out; p.db2 = db2; p.invW2ScalePtr = invW2Ptr; p.pvOvf = pvOvf;
  p.M = M; p.liveM = liveM; p.invDownScale = invDownScale;
  const unsigned mt = (unsigned)((M + BM - 1) / BM), nt = (unsigned)(768 / BN);
  const dim3 grid = (NW > 1) ? dim3(nt, mt) : dim3(mt, nt);
  launchSmem(swi768k::swiFp8Down768BiasK<NW, BN, ST, HACC8>, grid, dim3(128 * NW), smem, usePdl, stream, p);
}

bool launchDownFp8Bias(int b, const uint8_t* x8, half* out, int M, int liveM, float invDownScale,
                       bool allowHacc8, unsigned* pvOvf, bool usePdl, cudaStream_t stream) {
  if ((((uintptr_t)x8 | (uintptr_t)out) & 15u) != 0 || M < 64) return false;
  const uint8_t* w8 = w2E8(b);
  const half* db2 = db2Half(b);
  const float* invPtr = G.d_invW2Sc + b;
  const int sms = G.smCount;
  if (((M + 63) / 64) * 8 <= sms) {
    goDownFp8<1, 96, 6, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else if (((M + 127) / 128) * 8 <= sms) {
    goDownFp8<2, 96, 5, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else if (((M + 191) / 192) * 8 <= sms) {
    goDownFp8<3, 96, 6, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else if (((M + 127) / 128) * 4 <= sms) {
    goDownFp8<2, 192, 5, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else if (((M + 127) / 128) * 3 <= sms) {
    if (allowHacc8) goDownFp8<2, 256, 4, true>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
    else            goDownFp8<2, 256, 4, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else if (((M + 191) / 192) * 4 <= sms) {
    if (allowHacc8) goDownFp8<3, 192, 4, true>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
    else            goDownFp8<3, 192, 4, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  } else {
    goDownFp8<3, 256, 4, false>(x8, w8, out, db2, invPtr, pvOvf, M, liveM, invDownScale, usePdl, stream);
  }
  return true;
}

template <int NW, int BN, int ST, bool HACC, bool FUSE_RES>
inline void goDownF16(const half* x, const half* w, half* out, const half* db2,
                      const FuseResArg* fr, unsigned* pvOvf, int M, int liveM,
                      bool usePdl, cudaStream_t stream) {
  constexpr int BM = 64 * NW, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 256;
  static thread_local bool attrSet = false;
  if (!attrSet) {
    S7_CK(cudaFuncSetAttribute(swi768k::swiF16Down768BiasK<NW, BN, ST, HACC, FUSE_RES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  swi768k::DownF16P p{};
  const int boxX = (NW == 3) ? 96 : BM;
  const int boxW = (BN == 256) ? 256 : 96;
  swi768k::makeMap2D128(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, 768, M, 768 * 2, BK, boxX);
  swi768k::makeMap2D128(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, 768, 768, 768 * 2, BK, boxW);
  p.out = out; p.db2 = db2; p.pvOvf = pvOvf; p.M = M; p.liveM = liveM;
  if constexpr (FUSE_RES) {
    p.act = fr->act; p.gate = fr->gate; p.dtOff = fr->dtOff; p.aProp = fr->aProp;
    p.ldg = fr->ldg; p.period = fr->period;
  }
  const unsigned mt = (unsigned)((M + BM - 1) / BM), nt = (unsigned)(768 / BN);
  const dim3 grid = (NW > 1) ? dim3(nt, mt) : dim3(mt, nt);
  launchSmem(swi768k::swiF16Down768BiasK<NW, BN, ST, HACC, FUSE_RES>, grid, dim3(128 * NW), smem, usePdl, stream, p);
}

bool launchDownF16Bias(int b, const half* x, half* out, int M, int liveM, bool allowHacc,
                       bool allowFuseRes, const FuseResArg* fr, unsigned* pvOvf,
                       bool usePdl, cudaStream_t stream, bool& resFusedOut) {
  resFusedOut = false;
  if ((((uintptr_t)x | (uintptr_t)out) & 15u) != 0 || M < 64) return false;
  const half* w = w2F16(b);
  const half* db2 = db2Half(b);
  const int sms = G.smCount;
  const bool doFuse = allowHacc && allowFuseRes && fr && fr->act && fr->gate;
  if (((M + 63) / 64) * 8 <= sms) {
    if (allowHacc) goDownF16<1, 96, 8, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
    else           goDownF16<1, 96, 8, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
  } else if (((M + 127) / 128) * 8 <= sms) {
    if (allowHacc) goDownF16<2, 96, 6, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
    else           goDownF16<2, 96, 6, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
  } else if (((M + 191) / 192) * 8 <= sms) {
    if (allowHacc) goDownF16<3, 96, 6, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
    else           goDownF16<3, 96, 6, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
  } else if (((M + 127) / 128) * 4 <= sms) {
    if (allowHacc) goDownF16<2, 192, 5, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
    else           goDownF16<2, 192, 5, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream);
  } else if (((M + 127) / 128) * 3 <= sms) {
    if (doFuse)         { goDownF16<2, 256, 4, true, true>(x, w, out, db2, fr, pvOvf, M, liveM, usePdl, stream); resFusedOut = true; }
    else if (allowHacc) { goDownF16<2, 256, 4, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
    else                { goDownF16<2, 256, 4, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
  } else if (((M + 191) / 192) * 4 <= sms) {
    if (doFuse)         { goDownF16<3, 192, 4, true, true>(x, w, out, db2, fr, pvOvf, M, liveM, usePdl, stream); resFusedOut = true; }
    else if (allowHacc) { goDownF16<3, 192, 4, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
    else                { goDownF16<3, 192, 4, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
  } else {
    if (doFuse)         { goDownF16<3, 256, 4, true, true>(x, w, out, db2, fr, pvOvf, M, liveM, usePdl, stream); resFusedOut = true; }
    else if (allowHacc) { goDownF16<3, 256, 4, true, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
    else                { goDownF16<3, 192, 4, false, false>(x, w, out, db2, nullptr, pvOvf, M, liveM, usePdl, stream); }
  }
  return true;
}

const half* w1F16(int b)   { return G.d_W1f16All + (size_t)b * 2 * I_NAR * C_DIM; }
const half* w2F16(int b)   { return G.d_W2f16All + (size_t)b * I_NAR * C_DIM; }
const uint8_t* w1E8(int b) { return G.d_W1e8All  + (size_t)b * 2 * I_NAR * C_DIM; }
const uint8_t* w2E8(int b) { return G.d_W2e8All  + (size_t)b * I_NAR * C_DIM; }
float w1Scale(int b)       { return G.h_w1Sc[b]; }
const half* db2Half(int b) { return G.d_db2HalfAll + (size_t)b * C_DIM; }
uint64_t currentGenId()       { return G.lastGenId; }
uint32_t currentNarrowMask()  { return G.lastNarrowMask; }
uint32_t lastFoldPivErr()     { return G.h_foldPivErr; }

#undef S7_CK
#undef S7_CB

} // namespace swi768
