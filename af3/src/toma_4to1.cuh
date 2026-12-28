#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace toma4 {

struct BiasPack24 {
  const half* src[24];
  half* dst[24];
};

namespace detail {

__global__ void __launch_bounds__(256)
tomaPoolBias24K4(BiasPack24 bp, const int* __restrict__ m0, const int* __restrict__ mlen,
                 int n, int srcStride, int nm, int dstStride, int bmode) {
  const int mi = (int)blockIdx.x;
  const int h  = (int)blockIdx.y;
  const int b  = (int)blockIdx.z;
  const int i0 = m0[mi], li = mlen[mi];
  const half* shBase = bp.src[b] + ((size_t)h * n + i0) * srcStride;
  half* dh = bp.dst[b] + ((size_t)h * nm + mi) * dstStride;
  for (int mj = (int)threadIdx.x; mj < dstStride; mj += (int)blockDim.x) {
    if (mj >= nm) { dh[mj] = __float2half(0.f); continue; }
    const int j0 = m0[mj], lj = mlen[mj];
    auto lseRow = [&](const half* row) -> float {
      const float b0 = __half2float(row[j0]);
      if (lj == 1) return b0;
      if (lj == 2) {
        const float b1 = __half2float(row[j0 + 1]);
        if (bmode == 0) return 0.5f * (b0 + b1);
        if (bmode == 2) return 0.5f * (b0 + b1) + 1.0f;
        const float hi = fmaxf(b0, b1), lo = fminf(b0, b1);
        if (!isfinite(hi)) return hi;
        return hi + log2f(1.0f + exp2f(lo - hi));
      }
      if (bmode == 0) {
        float s = b0;
        for (int d = 1; d < lj; ++d) s += __half2float(row[j0 + d]);
        return s / (float)lj;
      }
      if (bmode == 2) {
        float s = b0;
        for (int d = 1; d < lj; ++d) s += __half2float(row[j0 + d]);
        return s / (float)lj + log2f((float)lj);
      }
      float hi = b0;
      for (int d = 1; d < lj; ++d) hi = fmaxf(hi, __half2float(row[j0 + d]));
      if (!isfinite(hi)) return hi;
      float es = 0.f;
      for (int d = 0; d < lj; ++d) es += exp2f(__half2float(row[j0 + d]) - hi);
      return hi + log2f(es);
    };
    float out;
    if (li == 1) {
      out = lseRow(shBase);
    } else if (li == 2) {
      out = 0.5f * (lseRow(shBase) + lseRow(shBase + srcStride));
    } else {
      float acc = lseRow(shBase);
      for (int r = 1; r < li; ++r) acc += lseRow(shBase + (size_t)r * srcStride);
      out = acc * (1.0f / (float)li);
    }
    dh[mj] = __float2half(out);
  }
}

__global__ void __launch_bounds__(256)
tomaMergeTokensK4(const float* __restrict__ src, float* __restrict__ dst,
                  const int* __restrict__ m0, const int* __restrict__ mlen,
                  int n, int nm, int batches, int D) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)batches * nm * D;
  if (idx >= total) return;
  const int c = (int)(idx % D);
  const size_t row = idx / D;
  const int m = (int)(row % nm);
  const int b = (int)(row / nm);
  const int i0 = m0[m], len = mlen[m];
  const float* base = src + ((size_t)b * n + i0) * D + c;
  float v = base[0];
  if (len == 2) {
    v = 0.5f * (v + base[D]);
  } else if (len > 2) {
    for (int d = 1; d < len; ++d) v += base[(size_t)d * D];
    v /= (float)len;
  }
  dst[idx] = v;
}

__global__ void __launch_bounds__(256)
tomaMergeMaskK4(const float* __restrict__ src, float* __restrict__ dst,
                const int* __restrict__ m0, const int* __restrict__ mlen, int nm) {
  const int m = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= nm) return;
  const int i0 = m0[m], len = mlen[m];
  float mx = src[i0];
  for (int d = 1; d < len; ++d) mx = fmaxf(mx, src[i0 + d]);
  dst[m] = mx;
}

template <bool ACT_BF16, bool ACT_F16>
__global__ void __launch_bounds__(192)
tomaMergeAct768K4(const float* __restrict__ src, float* __restrict__ dst0,
                  float* __restrict__ dst32, __nv_bfloat16* __restrict__ dst16,
                  const int* __restrict__ m0, const int* __restrict__ mlen, int n, int nm) {
  const int m = (int)blockIdx.x;
  const int s = (int)blockIdx.y;
  const int c = (int)threadIdx.x * 4;
  const int i0 = m0[m], len = mlen[m];
  const float* base = src + ((size_t)s * n + i0) * 768 + c;
  float4 v = *reinterpret_cast<const float4*>(base);
  if (len == 2) {
    const float4 v1 = *reinterpret_cast<const float4*>(base + 768);
    v.x = 0.5f * (v.x + v1.x); v.y = 0.5f * (v.y + v1.y);
    v.z = 0.5f * (v.z + v1.z); v.w = 0.5f * (v.w + v1.w);
  } else if (len > 2) {
    for (int d = 1; d < len; ++d) {
      const float4 vd = *reinterpret_cast<const float4*>(base + (size_t)d * 768);
      v.x += vd.x; v.y += vd.y; v.z += vd.z; v.w += vd.w;
    }
    const float inv = 1.0f / (float)len;
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
  }
  const size_t dstOff = ((size_t)s * nm + m) * 768 + c;
  *reinterpret_cast<float4*>(dst0 + dstOff) = v;
  *reinterpret_cast<float4*>(dst32 + dstOff) = v;
  if constexpr (ACT_F16) {
    const __half2 h0 = __floats2half2_rn(v.x * 0.015625f, v.y * 0.015625f);
    const __half2 h1 = __floats2half2_rn(v.z * 0.015625f, v.w * 0.015625f);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(dst16) + dstOff) = u;
  } else if constexpr (ACT_BF16) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(dst16 + dstOff) = u;
  }
}

}  // namespace detail

// Generalized k:1 (k in 1..4) contiguous token-group pooling & merging kernels for ToMA 4:1 + 2:1.
// Exact LSE_k key bias pooling (bmode=1), mean query bias pooling, zero local arrays / zero spills.
inline void launchPoolBias24(const BiasPack24& bp, const int* d_m0, const int* d_mlen,
                             int n, int srcStride, int nm, int dstStride,
                             int heads, int nb, int bmode, cudaStream_t stream) {
  detail::tomaPoolBias24K4<<<dim3((unsigned)nm, (unsigned)heads, (unsigned)nb), 256, 0, stream>>>(
      bp, d_m0, d_mlen, n, srcStride, nm, dstStride, bmode);
}

inline void launchMergeTokens(const float* src, float* dst, const int* d_m0, const int* d_mlen,
                              int n, int nm, int batches, int D, cudaStream_t stream) {
  const size_t total = (size_t)batches * nm * D;
  const unsigned gr = (unsigned)((total + 255) / 256);
  detail::tomaMergeTokensK4<<<gr, 256, 0, stream>>>(src, dst, d_m0, d_mlen, n, nm, batches, D);
}

inline void launchMergeMask(const float* src, float* dst, const int* d_m0, const int* d_mlen,
                            int nm, cudaStream_t stream) {
  const unsigned gr = (unsigned)((nm + 255) / 256);
  detail::tomaMergeMaskK4<<<gr, 256, 0, stream>>>(src, dst, d_m0, d_mlen, nm);
}

// Always populates BOTH dst0 and dst32 (FP32) unconditionally, plus dst16 (FP16 x1/64 or BF16) when armed.
inline void launchMergeAct768(const float* src, float* dst0, float* dst32, __nv_bfloat16* dst16,
                              const int* d_m0, const int* d_mlen, int n, int nm, int ns,
                              bool actBf16, bool actF16, cudaStream_t stream) {
  const dim3 gr((unsigned)nm, (unsigned)ns);
  if (actF16)
    detail::tomaMergeAct768K4<true, true><<<gr, 192, 0, stream>>>(src, dst0, dst32, dst16, d_m0, d_mlen, n, nm);
  else if (actBf16)
    detail::tomaMergeAct768K4<true, false><<<gr, 192, 0, stream>>>(src, dst0, dst32, dst16, d_m0, d_mlen, n, nm);
  else
    detail::tomaMergeAct768K4<false, false><<<gr, 192, 0, stream>>>(src, dst0, dst32, nullptr, d_m0, d_mlen, n, nm);
}

}  // namespace toma4
