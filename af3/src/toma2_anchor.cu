// Production ToMA 2.0 cross-chain bias anchor scoring kernel (STACK:0 LDL=0 STL=0 QGMMA=0).
// Computes per-token max cross-chain pair attention bias across all diffusion transformer blocks and heads.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace toma2_anchor {

struct BiasSrc24 {
  const __half* src[24];
};

__global__ void __launch_bounds__(256)
crossChainMax24K(BiasSrc24 bp, int nb, int heads, int n, int stride,
                 const int* __restrict__ dAsym, float* __restrict__ dScores, int firstChunk) {
  const int i = (int)blockIdx.x;
  if (i >= n) return;
  const int ai = __ldg(dAsym + i);
  const size_t headStride = (size_t)n * (size_t)stride;
  float best = -1e30f;
  for (int j = (int)threadIdx.x; j < n; j += 256) {
    if (__ldg(dAsym + j) == ai) continue;
    const size_t ij = (size_t)i * (size_t)stride + (size_t)j;
    const size_t ji = (size_t)j * (size_t)stride + (size_t)i;
    for (int b = 0; b < nb; ++b) {
      const __half* bh = bp.src[b];
      if (!bh) continue;
      for (int h = 0; h < heads; ++h) {
        const size_t hOff = (size_t)h * headStride;
        const float b1 = __half2float(__ldg(bh + hOff + ij));
        const float b2 = __half2float(__ldg(bh + hOff + ji));
        best = fmaxf(best, fmaxf(b1, b2));
      }
    }
  }
  const int lane = (int)(threadIdx.x & 31);
  const int warp = (int)(threadIdx.x >> 5);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
  }
  __shared__ float sBest[8];
  if (lane == 0) sBest[warp] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float g = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) g = fmaxf(g, sBest[w]);
    dScores[i] = firstChunk ? g : fmaxf(dScores[i], g);
  }
}

}  // namespace toma2_anchor

extern "C" void toma2_cross_chain_scores(const void* const* biasHalfPtrs, int nblocks, int heads, int n, int stride,
                                         const int* dAsym, float* dScores, cudaStream_t stream) {
  if (n <= 0 || nblocks <= 0 || heads <= 0) return;
  for (int b0 = 0; b0 < nblocks; b0 += 24) {
    const int nb = (nblocks - b0 < 24) ? (nblocks - b0) : 24;
    toma2_anchor::BiasSrc24 bp{};
    for (int k = 0; k < nb; ++k) bp.src[k] = reinterpret_cast<const __half*>(biasHalfPtrs[b0 + k]);
    toma2_anchor::crossChainMax24K<<<(unsigned)n, 256, 0, stream>>>(
        bp, nb, heads, n, stride, dAsym, dScores, b0 == 0 ? 1 : 0);
  }
}
