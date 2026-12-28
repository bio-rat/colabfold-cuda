// AF3's EDM sampler around the denoiser, and the PDB the fold writes.
// Transcribed from cpu/af3/diffusion/diffusion-sampler.js.
#pragma once
#include <charconv>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include "matrixjson.cuh"
#include "diffusion.cuh"
#include "../../cpp/af3/src/rigid.cuh"
#include "../../af3/src/rigidpolar.cuh"   // rigidAlignPolarK: the same alignment without the float64 per-atom sums and the serial Jacobi
#include "frames.cuh"
#include <random>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

struct Normal {                 // seeded Gaussian deviates
  std::mt19937_64 gen; std::normal_distribution<double> dist{0.0, 1.0};
  explicit Normal(uint64_t seed) : gen(seed) {}
  double operator()() { return dist(gen); }
};

inline double noiseSchedule(double t, double sigmaData = 16, double sigmaMin = 0.0004, double sigmaMax = 160,
                            double rho = 7) {
  double lo = std::pow(sigmaMin, 1 / rho), hi = std::pow(sigmaMax, 1 / rho);
  return sigmaData * std::pow(hi + t * (lo - hi), rho);
}

// AF3's sampler, every step on the device: each step centres the real atoms, rotates by a random
// rotation, translates by a unit normal, injects noise and takes the Euler step. The per-atom
// Gaussians (the start and every step's injected noise) are a counter-based hash of (seed, step,
// element) evaluated where they are used - drawing them on the host was 7.5 million deviates and
// ~200 ms a fold at 522 tokens - and the augmentation's twelve per step come from the host's
// seeded stream. Nothing synchronises until the end. The samples run as one batch (NS), each with
// its own seed: sample k of seed s draws from sampleSeed(s, k) = s + k 2^32 - sample 0 is what a
// single-sample run with that seed draws, and no two (seed, sample) pairs of distinct seeds below
// 2^32 share a stream (AF3's seeds are small integers, and five samples of seeds 1 and 2 would
// overlap under s + k).
__device__ __forceinline__ uint64_t mix64(uint64_t z) {        // splitmix64's finaliser
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
// a standard normal from (seed, step, index): Box-Muller on two 32-bit uniforms
__device__ __forceinline__ float gaussian(uint64_t seed, uint32_t step, uint64_t index) {
  uint64_t h = mix64(seed * 0x2545f4914f6cdd1dull ^ mix64(((uint64_t)step << 40) ^ index));
  float u1 = ((uint32_t)h + 1.f) * 2.3283064e-10f, u2 = (uint32_t)(h >> 32) * 2.3283064e-10f;
  return sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
}
inline uint64_t sampleSeed(uint64_t seed, int k) { return seed + ((uint64_t)k << 32); }
__global__ void initialNoiseK(float* x, size_t n3, const uint64_t* seeds, float scale, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) x[i] = scale * gaussian(seeds[i / n3], 0, i % n3);
}
// one block of 1024 a sample (256 left a 1044-token fold's 25k atoms at 85 us a step), a fixed
// reduction order so the centre is the same every run
__global__ void __launch_bounds__(1024) centroidK(const float* x, const float* mask, size_t atoms, float* c) {
  __shared__ float s[4][32];
  const float* xs = x + (size_t)blockIdx.x * atoms * 3;         // one block a sample
  float a[4] = {0, 0, 0, 0};
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (mask[i]) { a[0] += xs[i * 3]; a[1] += xs[i * 3 + 1]; a[2] += xs[i * 3 + 2]; a[3] += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int k = 0; k < 4; ++k) {
    for (int o = 16; o; o >>= 1) a[k] += __shfl_xor_sync(~0u, a[k], o);
    if (lane == 0) s[k][warp] = a[k];
  }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    for (int k = 0; k < 4; ++k) {
      float v = lane < nw ? s[k][lane] : 0.f;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      a[k] = v;
    }
    if (lane < 3) c[blockIdx.x * 3 + lane] = (lane == 0 ? a[0] : lane == 1 ? a[1] : a[2]) / (a[3] + 1e-6f);
  }
}
__global__ void __launch_bounds__(1024) centroidAugmentNoiseK(float* __restrict__ x, float* __restrict__ noisy,
                                                              const float* __restrict__ mask, float* __restrict__ c,
                                                              const float* __restrict__ rot, const uint64_t* __restrict__ seeds,
                                                              uint32_t step, float injected, size_t atoms,
                                                              float* __restrict__ noisyKeep = nullptr) {
  __shared__ float s[4][32];
  __shared__ float ck[3];
  size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
      ck[lane] = cv;
    }
  }
  __syncthreads();
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = ck[0], c1 = ck[1], c2 = ck[2];
  uint64_t seed = __ldg(seeds + k);
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
// The same step as two launches, for a sample of many atoms (the kernel above is ONE block a sample: 8,000 atoms' Gaussians on 1,024
// threads): the centroid by that block's reduction (the same sums in the same order: the same bits), then the augmentation and the
// noise an atom a thread over as many blocks as the atoms ask for.
__global__ void __launch_bounds__(1024) centroidStepK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ c, size_t atoms) {
  __shared__ float s[4][32];
  size_t k = blockIdx.x;
  const float* xs = x + k * atoms * 3;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
    }
  }
}
__global__ void __launch_bounds__(256) augmentNoiseK(float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                                                     const float* __restrict__ c, const float* __restrict__ rot,
                                                     const uint64_t* __restrict__ seeds, uint32_t step, float injected, size_t atoms,
                                                     float* __restrict__ noisyKeep = nullptr) {
  const size_t k = blockIdx.y;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = __ldg(c + k * 3), c1 = __ldg(c + k * 3 + 1), c2 = __ldg(c + k * 3 + 2);
  uint64_t seed = __ldg(seeds + k);
  {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms) return;
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
inline void centroidAugmentNoise(float* x, float* noisy, const float* mask, float* c, const float* rot, const uint64_t* seeds,
                                 int ns, uint32_t step, float injected, size_t atoms, float* noisyKeep = nullptr) {
  // (a GH200, the diffusion's 200 steps: 211.6 -> 210.7 ms at 256 tokens / ~2,000 atoms, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at
  // 1,024 / ~8,000 atoms; the structures the same to the bit)
  if (atoms >= 1536) {
    centroidStepK<<<ns, 1024, 0, STREAM>>>(x, mask, c, atoms);
    augmentNoiseK<<<dim3((unsigned)((atoms + 255) / 256), ns), 256, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
  } else centroidAugmentNoiseK<<<ns, 1024, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
}
__global__ void eulerK(float* x, const float* noisy, const float* denoised, float scale, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + scale * (noisy[i] - denoised[i]);
}
struct StepScalar { float injected; float coef; };
// Fused Euler update + next-step centroid (identical summation order to centroidStepK: bit-exact).
// With WITH_COND, the last block increments dStepIdx and updates the CUDA conditional while handle.
template <bool WITH_COND>
__global__ void __launch_bounds__(1024)
eulerCentroidStepK(float* __restrict__ x, const float* __restrict__ noisy, const float* __restrict__ denoised,
                   const float* __restrict__ mask, float* __restrict__ c, const StepScalar* __restrict__ stepTab,
                   int* __restrict__ dStepIdx, int* __restrict__ dDone, int steps, size_t atoms, float fixedCoef,
#if CUDART_VERSION >= 12040
                   cudaGraphConditionalHandle condH
#else
                   unsigned long long condH
#endif
) {
  __shared__ float s[4][32];
  const int sIdx = WITH_COND ? *dStepIdx : 0;
  const float scale = WITH_COND ? stepTab[sIdx].coef : fixedCoef;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* ns = noisy + k * atoms * 3;
  const float* ds = denoised + k * atoms * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    const float n0 = ns[i * 3], n1 = ns[i * 3 + 1], n2 = ns[i * 3 + 2];
    const float x0 = n0 + scale * (n0 - ds[i * 3]);
    const float x1 = n1 + scale * (n1 - ds[i * 3 + 1]);
    const float x2 = n2 + scale * (n2 - ds[i * 3 + 2]);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(mask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  if constexpr (WITH_COND) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
        *dDone = 0;
        const int next = sIdx + 1;
        *dStepIdx = next;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    }
  }
}
// Multi-CTA-per-sample PDL kernel fusing maskLnProject3K + convertK + denoiseOutK + eulerCentroidStepK (AF3_DIFF_BND=1):
// 128 dense atom slots/CTA, 256 threads (8 warps):
//   - Pre-PDL: loads step-invariant lnScale/lnOffset/Wp + compacts active (q2tMask!=0) slots in SMEM (~42/128 active).
//   - Post-PDL: 8 warps process ONLY active slots (~5 iters/warp, 128B coalesced float4 loads of act) -> sU[128][3],
//     then warps 0..3 execute Euler update + centroid at 1 thread/slot (0 loops), followed by warp-parallel __ldcg reduction.
template <bool BRIDGE = false>
__global__ void __launch_bounds__(256, 4)
eulerMaskLnStepK(float* __restrict__ x, const float* __restrict__ noisy,
                 const float* __restrict__ act, const float* __restrict__ qMask,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const float* __restrict__ Wp,
                 const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                 const float* __restrict__ predMask, const float* __restrict__ cMask,
                 float* __restrict__ c, float4* __restrict__ partial,
                 const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                 int* __restrict__ dStepIdx, int* __restrict__ dDone, int* __restrict__ dDoneSample,
                 int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                 cudaGraphConditionalHandle condH
#else
                 unsigned long long condH
#endif
) {
  __shared__ uint8_t sActSlot[128];
  __shared__ int sActQi[128];
  __shared__ float sU[128][3];
  __shared__ int sWarpCnt[4];
  __shared__ int sNAct;
  __shared__ float sRed[4][4];
  __shared__ int sIsLast;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c0 = lane * 4;
  const float sc0 = __ldg(lnScale + c0),     sc1 = __ldg(lnScale + c0 + 1),
              sc2 = __ldg(lnScale + c0 + 2), sc3 = __ldg(lnScale + c0 + 3);
  const float of0 = lnOffset ? __ldg(lnOffset + c0)     : 0.f,
              of1 = lnOffset ? __ldg(lnOffset + c0 + 1) : 0.f,
              of2 = lnOffset ? __ldg(lnOffset + c0 + 2) : 0.f,
              of3 = lnOffset ? __ldg(lnOffset + c0 + 3) : 0.f;
  float wp0[4], wp1[4], wp2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int ch = c0 + j;
    wp0[j] = __ldg(Wp + ch * 3);
    wp1[j] = __ldg(Wp + ch * 3 + 1);
    wp2[j] = __ldg(Wp + ch * 3 + 2);
  }
  const int sIdx = BRIDGE ? dStepIdx[2] : *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const unsigned b = blockIdx.x, k = blockIdx.y;
  const size_t aBeg = (size_t)b * 128;
  const int nSlots = aBeg < atoms ? (int)(aBeg + 128 <= atoms ? 128 : (atoms - aBeg)) : 0;

  // Compact active (q2tMask != 0) slots among this CTA's 128 dense slots BEFORE PDL_WAIT() (step-invariant!).
  bool actSlot = false;
  int myQi = 0;
  unsigned bm = 0u;
  if (warp < 4) {
    sU[tid][0] = 0.f; sU[tid][1] = 0.f; sU[tid][2] = 0.f;
    if (tid < nSlots) {
      const size_t idxSlot = aBeg + (size_t)tid;
      if (__ldg(q2tMask + idxSlot) != 0.f) {
        actSlot = true;
        myQi = __ldg(q2tIdx + idxSlot);
      }
    }
    bm = __ballot_sync(0xffffffffu, actSlot);
    if (lane == 0) sWarpCnt[warp] = __popc(bm);
  }
  __syncthreads();
  if (warp < 4 && actSlot) {
    int base = 0;
#pragma unroll
    for (int pw = 0; pw < 4; ++pw) if (pw < warp) base += sWarpCnt[pw];
    const int pos = base + __popc(bm & ((1u << lane) - 1u));
    sActSlot[pos] = (uint8_t)tid;
    sActQi[pos] = myQi;
  }
  if (tid == 0) sNAct = sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
  __syncthreads();

  float* xs = x + (size_t)k * atoms * 3;
  const float* nsPtr = noisy + (size_t)k * atoms * 3;
  const float* actS = act + (size_t)k * q1 * 128;

  PDL_WAIT();

  const int nAct = sNAct;
  for (int a = warp; a < nAct; a += 8) {
    const int qi = sActQi[a];
    const float qm = __ldg(qMask + qi);
    float4 xv = __ldg(reinterpret_cast<const float4*>(actS + (size_t)qi * 128) + lane);
    xv.x *= qm; xv.y *= qm; xv.z *= qm; xv.w *= qm;
    float s = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / 128.f);
    const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
    float v = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
    const float l0 = fmaf(d0 * inv, sc0, of0);
    const float l1 = fmaf(d1 * inv, sc1, of1);
    const float l2 = fmaf(d2 * inv, sc2, of2);
    const float l3 = fmaf(d3 * inv, sc3, of3);
    float u0 = fmaf(l0, wp0[0], fmaf(l1, wp0[1], fmaf(l2, wp0[2], l3 * wp0[3])));
    float u1 = fmaf(l0, wp1[0], fmaf(l1, wp1[1], fmaf(l2, wp1[2], l3 * wp1[3])));
    float u2 = fmaf(l0, wp2[0], fmaf(l1, wp2[1], fmaf(l2, wp2[2], l3 * wp2[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      u0 += __shfl_xor_sync(0xffffffffu, u0, o);
      u1 += __shfl_xor_sync(0xffffffffu, u1, o);
      u2 += __shfl_xor_sync(0xffffffffu, u2, o);
    }
    if (lane == 0) {
      const int sl = (int)sActSlot[a];
      sU[sl][0] = u0; sU[sl][1] = u1; sU[sl][2] = u2;
    }
  }
  __syncthreads();

  if (warp < 4) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (tid < nSlots) {
      const size_t i = aBeg + (size_t)tid;
      const float u0 = sU[tid][0], u1 = sU[tid][1], u2 = sU[tid][2];
      const float am = __ldg(predMask + i);
      const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
      const float d0 = (skip * n0 + outS * u0) * am;
      const float d1 = (skip * n1 + outS * u1) * am;
      const float d2 = (skip * n2 + outS * u2) * am;
      const float x0 = n0 + scale * (n0 - d0);
      const float x1 = n1 + scale * (n1 - d1);
      const float x2 = n2 + scale * (n2 - d2);
      xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
      if (__ldg(cMask + i) != 0.f) { a0 = x0; a1 = x1; a2 = x2; a3 = 1.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
      a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) { sRed[warp][0] = a0; sRed[warp][1] = a1; sRed[warp][2] = a2; sRed[warp][3] = a3; }
  }
  __syncthreads();
  if (tid == 0) {
    const float p0 = sRed[0][0] + sRed[1][0] + sRed[2][0] + sRed[3][0];
    const float p1 = sRed[0][1] + sRed[1][1] + sRed[2][1] + sRed[3][1];
    const float p2 = sRed[0][2] + sRed[1][2] + sRed[2][2] + sRed[3][2];
    const float p3 = sRed[0][3] + sRed[1][3] + sRed[2][3] + sRed[3][3];
    partial[(size_t)k * gridDim.x + b] = make_float4(p0, p1, p2, p3);
    if constexpr (BRIDGE) {
      if (b == 0 && k == 0) {
        const int next = sIdx + 1;
        dStepIdx[0] = next;
        dStepIdx[3] = 1;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    } else {
      __threadfence();
      sIsLast = (atomicAdd(dDoneSample + k, 1) == (int)gridDim.x - 1) ? 1 : 0;
    }
  }
  if constexpr (!BRIDGE) {
    __syncthreads();
    if (sIsLast && warp == 0) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = (unsigned)lane; j < gridDim.x; j += 32u) {
        const float4 pv = __ldcg(partial + (size_t)k * gridDim.x + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (lane == 0) {
        dDoneSample[k] = 0;
        const float invC = 1.f / (s3 + 1e-6f);
        c[k * 3] = s0 * invC; c[k * 3 + 1] = s1 * invC; c[k * 3 + 2] = s2 * invC;
        if (atomicAdd(dDone, 1) == (int)gridDim.y - 1) {
          *dDone = 0;
          const int next = sIdx + 1;
          *dStepIdx = next;
#if CUDART_VERSION >= 12040
          cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
        }
      }
    }
  }
}

// Single-CTA-per-sample fused convertK + denoiseOutK + eulerCentroidStepK (AF3_STEP_FUSE=1):
// replaces 3 serial kernels (convertK + denoiseOutK + eulerCentroidStepK) with ns CTAs x 1024 threads,
// eliminating dec.out & dn.out round-trips while keeping exact bit-identical centroid reduction order.
__global__ void __launch_bounds__(1024)
eulerConvertDenoiseStepK(float* __restrict__ x, const float* __restrict__ noisy,
                         const float* __restrict__ decUpd, const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                         const float* __restrict__ predMask, const float* __restrict__ cMask,
                         float* __restrict__ c,
                         const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                         int* __restrict__ dStepIdx, int* __restrict__ dDone,
                         int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                         cudaGraphConditionalHandle condH
#else
                         unsigned long long condH
#endif
) {
  __shared__ float s[4][32];
  const int sIdx = *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* nsPtr = noisy + k * atoms * 3;
  const float* updBase = decUpd + k * q1 * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    float u0 = 0.f, u1 = 0.f, u2 = 0.f;
    if (__ldg(q2tMask + i) != 0.f) {
      const size_t qi = (size_t)__ldg(q2tIdx + i) * 3;
      u0 = __ldg(updBase + qi);
      u1 = __ldg(updBase + qi + 1);
      u2 = __ldg(updBase + qi + 2);
    }
    const float am = __ldg(predMask + i);
    const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
    const float d0 = (skip * n0 + outS * u0) * am;
    const float d1 = (skip * n1 + outS * u1) * am;
    const float d2 = (skip * n2 + outS * u2) * am;
    const float x0 = n0 + scale * (n0 - d0);
    const float x1 = n1 + scale * (n1 - d1);
    const float x2 = n2 + scale * (n2 - d2);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(cMask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    const int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
      *dDone = 0;
      const int next = sIdx + 1;
      *dStepIdx = next;
#if CUDART_VERSION >= 12040
      cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
    }
  }
}
// Fused augmentNoiseK + stepPreCopyK (+ optional scalePositionsK) reading the current step index from device memory.
__global__ void __launch_bounds__(256)
augmentAndPreCopyStepK(const float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                       const float* __restrict__ c, const float* __restrict__ rotBase,
                       const uint64_t* __restrict__ seeds, const StepScalar* __restrict__ stepTab,
                       int* __restrict__ dStepIdx, int ns, size_t atoms,
                       unsigned augPerSample, unsigned augBlocks,
                       float* __restrict__ dstNoise, const float* __restrict__ srcLevels,
                       float4* __restrict__ dstSingle, const float4* __restrict__ preSingleBase, size_t nSingle4,
                       float4* __restrict__ dstSnProj, const float4* __restrict__ preSnProjBase, size_t nSnProj4,
                       unsigned long long stepOffN, unsigned long long stepOffR,
                       float* __restrict__ scaled = nullptr, const float* __restrict__ predMask = nullptr,
                       const float4* __restrict__ partial = nullptr, unsigned ctasPerSample = 0, int preSlot = -1,
                       size_t dtBaseRow = 0, int dtBaseStep = 0, int dtRowStride = 0) {
  PDL_WAIT();   // (in a body of several steps this kernel follows the step before's last kernel, which writes the step index)
  const int s = dStepIdx[0];
  if (partial && blockIdx.x == 0 && threadIdx.x == 0) dStepIdx[2] = s;
  PDL_TRIGGER();
  if (blockIdx.x >= augBlocks) {
    const size_t t = (size_t)(blockIdx.x - augBlocks) * blockDim.x + threadIdx.x;
    if (t == 0 && srcLevels) *dstNoise = srcLevels[s];
    // (preSlot >= 0: the conditioning products are a window the body refilled - this step's slot in it, not its level)
    if (t == 0) {
      if (dtRowStride > 0) {
        const unsigned long long rowOff = preSlot >= 0
            ? (unsigned long long)preSlot * (unsigned long long)dtRowStride
            : (unsigned long long)dtBaseRow + (unsigned long long)(s >= dtBaseStep ? (s - dtBaseStep) : 0) * (unsigned long long)dtRowStride;
        LF_DT_OFF[0] = rowOff * stepOffN;
        LF_DT_OFF[1] = rowOff * stepOffR;
      } else {
        const unsigned long long g = preSlot >= 0 ? preSlot : s;
        LF_DT_OFF[0] = g * stepOffN;
        LF_DT_OFF[1] = g * stepOffR;
      }
    }
    if (t < nSingle4) dstSingle[t] = preSingleBase[(size_t)s * nSingle4 + t];
    if (t < nSnProj4) dstSnProj[t] = preSnProjBase[(size_t)s * nSnProj4 + t];
    return;
  }
  const size_t k = blockIdx.x / augPerSample;
  const size_t i = (size_t)(blockIdx.x - k * augPerSample) * blockDim.x + threadIdx.x;
  __shared__ float sC[3];
  if (partial && dStepIdx[3]) {
    if (threadIdx.x < 32) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = threadIdx.x; j < ctasPerSample; j += 32u) {
        const float4 pv = __ldg(partial + (size_t)k * ctasPerSample + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (threadIdx.x == 0) {
        const float invC = 1.f / (s3 + 1e-6f);
        sC[0] = s0 * invC; sC[1] = s1 * invC; sC[2] = s2 * invC;
      }
    }
  } else if (threadIdx.x == 0) {
    sC[0] = __ldg(c + k * 3); sC[1] = __ldg(c + k * 3 + 1); sC[2] = __ldg(c + k * 3 + 2);
  }
  __syncthreads();
  if (i >= atoms) return;
  const float* xs = x + k * atoms * 3;
  float* nsPtr = noisy + k * atoms * 3;
  const float* r = rotBase + ((size_t)s * ns + k) * 12;
  const float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  const float c0 = sC[0], c1 = sC[1], c2 = sC[2];
  const uint64_t seed = __ldg(seeds + k);
  const float injected = stepTab[s].injected;
  const uint32_t step = (uint32_t)(s + 1);
  const bool live = __ldg(mask + i) != 0;
  float v0 = 0.f, v1 = 0.f, v2 = 0.f;
  if (live) {
    const float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
    v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
    v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
    v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
  }
  const float n0 = v0 + injected * gaussian(seed, step, i * 3);
  const float n1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
  const float n2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
  nsPtr[i * 3]     = n0;
  nsPtr[i * 3 + 1] = n1;
  nsPtr[i * 3 + 2] = n2;
  if (scaled) {
    const float sv = srcLevels[s], inS = rsqrtf(sv * sv + 256.f);
    const float am = __ldg(predMask + i);
    float* scPtr = scaled + k * atoms * 3;
    scPtr[i * 3]     = n0 * am * inS;
    scPtr[i * 3 + 1] = n1 * am * inS;
    scPtr[i * 3 + 2] = n2 * am * inS;
  }
}
// the multistep update: the previous prediction moved into this step's frame (the rotation and shift augmentNoiseK
// gave x, about x's centroid), extrapolated with this one, x' = noisy + scale (noisy - D) for
// D = (1 + w) d - w previous; then this prediction kept as the next step's previous
__global__ void multistepK(float* x, const float* noisy, const float* denoised, float* previous, const float* mask,
                           const float* c, const float* rot, float scale, float w, size_t atoms, size_t total) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  size_t k = a / atoms; const float* r = rot + k * 12; const float* ck = c + k * 3;
  float p[3] = {previous[a * 3] - ck[0], previous[a * 3 + 1] - ck[1], previous[a * 3 + 2] - ck[2]};
  bool live = mask[a % atoms] != 0;
  for (int d = 0; d < 3; ++d) {
    float moved = live ? p[0] * r[d] + p[1] * r[3 + d] + p[2] * r[6 + d] + r[9 + d] : 0.f;
    float now = denoised[a * 3 + d], blend = (1 + w) * now - w * moved;
    x[a * 3 + d] = noisy[a * 3 + d] + scale * (noisy[a * 3 + d] - blend);
    previous[a * 3 + d] = now;
  }
}
// --sigma-max=X: where the diffusion schedule starts, in sigma_data units (AF3's own is 160); 0 is the model's
// own. A probe's knob - the page's short schedule that used it is gone (docs/AF3.md, "The default sampler").
inline LF_TLS double SAMPLER_SIGMA_MAX = 0;
// what a sampler step's prediction is handed to (FrameStreamer, below): the denoised positions on the device
// and the step, called on the host between steps - it must not wait on the GPU
inline std::function<void(const float*, int, int)> FRAME_HOOK;
// x' = noisy + dt g1 (g1 = (noisy - D1) / tHat, kept), and the second call's input is x'
__global__ void chaiEulerK(float* x, float* g1, const float* noisy, const float* d1, float tHat, float dt, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  float g = (noisy[i] - d1[i]) / tHat;
  g1[i] = g; x[i] = noisy[i] + dt * g;
}
// x += dt ((x - D2) / level + g1) / 2 - the averaged correction ADDED to the Euler-updated point
__global__ void chaiCorrectK(float* x, const float* d2, const float* g1, float level, float dt, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] += dt * ((x[i] - d2[i]) / level + g1[i]) * 0.5f;
}
// the exponential Heun step (chai-1's --chai-second-order on its default update): x' = noisy + (r - 1) (noisy - D1) - a point
// at the step's own level, where the second call evaluates it (S 1, as chai-lab's first stage is plain Euler) - D1 kept, and
// after the second call x = noisy + c (noisy - (D1 + D2) / 2), c = r^S - 1: with D2 = D1 the one-call exponential step
__global__ void expHeun1K(float* x, float* keep, const float* noisy, const float* d1, float c, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  keep[i] = d1[i]; x[i] = noisy[i] + c * (noisy[i] - d1[i]);
}
__global__ void expHeun2K(float* x, const float* noisy, const float* d1, const float* d2, float c, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + c * (noisy[i] - 0.5f * (d1[i] + d2[i]));
}
// chai-1's sampler (af3-any-model diffusion_head.py, chai1.py's): its schedule (sigma_max 80, rho 7, sigma_min 4e-4)
// at the N MIDPOINTS t = (2k + 1) / 2N; per transition the augmentation, churn min(80 / N, sqrt 2 - 1) only
// where 4e-4 <= sigma_prev <= 80 (the scaled sigma against chai's raw thresholds - the weights were sampled so),
// noise 1.003 sqrt(max(1e-6, tHat^2 - sigma_prev^2)), and its second-order step:
//   x' = noisy + dt g1;  x = x' + dt ((x' - D(x', sigma)) / sigma + g1) / 2      (dt = sigma - tHat)
// (two denoiser calls a step, both on one input buffer so one captured graph serves them), the correction
// ADDED to the Euler point rather than replacing it - so the walk overshoots, as AF3's step scale 1.5 does.
// 🔴 BY DEFAULT IT IS ONE CALL A STEP: taking the second call's denoised structure as the first's,
// D(x', sigma) = D(noisy, tHat), makes its slope EXACTLY g1 (x' - D is (noisy - D) sigma / tHat), so the step is
// x = noisy + 2 dt g1. Same seed, same steps, the two land 0.02-0.07 A apart at 200 steps (6MRR, 5CAJ) with
// the same bond geometry on protein, glycerol, ATP, a phosphoserine and DNA - for half the diffusion
// (5CAJ, 5 x 200: 1805 -> 917 ms) - and at equal calls one-call 50 beats two-call 25 (backbone bonds 0.042
// against 0.054 A). --chai-second-order is chai-lab's sampler as written.
inline LF_TLS bool CHAI_SECOND_ORDER = false;
// 🔴 AND ITS DEFAULT STEP IS THE EXPONENTIAL ONE (2026-10-17): x' = r^S noisy + (1 - r^S) D, r = sigma / tHat, S = 2 - its
// one-call step above is Euler at that scale (x = noisy + 2 dt g1) - on its own schedule. Measured with the AF3 lineage's
// decision run (seven systems x two seeds of bonds, six crystal targets x three seeds) at the page's 25 steps: mainchain
// 0.063 -> 0.034 A, peptide 0.052 -> 0.019, side chain 0.075 -> 0.052, nucleic 0.075 -> 0.048, ligand mean 0.092 -> 0.058
// (1/6 torn -> 0/6) - its own 200 steps' bonds - crystals level (1.294 -> 1.285 A), clashes as before. The geometric
// schedule bought the same bonds and one to three more clashes a fold (docs/AF3.md, "chai-1's sampler").
//   --update=euler         its own step (the sampler before), --step-scale= another S
//   --schedule=geometric   its endpoints (80, 4e-4) at the same midpoints, evenly spaced in log sigma
//   --no-churn             its churn off
//   --chai-second-order    two calls a step: on the exponential update the exponential Heun step (expHeun1K/2K), with
//                          --update=euler chai-lab's sampler as written
inline std::vector<float> sampleChai(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                     const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                     const std::function<void(const std::vector<float>&)>& onLevels,
                                     bool geometric = false, bool exponential = true, bool churnOn = true,
                                     double stepScale = 0) {
  int ns = (int)seeds.size(), N = steps;
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  std::vector<double> levels(N);
  for (int k = 0; k < N; ++k) {
    const double t = (2.0 * k + 1) / (2.0 * N);
    levels[k] = geometric ? 16 * std::exp(std::log(80.0) + t * (std::log(0.0004) - std::log(80.0)))
                          : noiseSchedule(t, 16, 0.0004, 80, 7);
  }
  const double churn = churnOn ? std::min(80.0 / N, std::sqrt(2.0) - 1.0) : 0.0;
  const double S = stepScale > 0 ? stepScale : 2.0;
  int T = N - 1;                       // transitions
  std::vector<float> rot((size_t)std::max(T, 1) * ns * 12), at;     // [tHat, sigma] a transition
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < T; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  std::vector<double> tHats(T);
  for (int s = 0; s < T; ++s) {
    double prev = levels[s];
    tHats[s] = prev * (1 + (prev >= 4e-4 && prev <= 80 ? churn : 0));
    at.push_back((float)tHats[s]); at.push_back((float)levels[s + 1]);
  }
  if (onLevels) onLevels(at);
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dIn = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dG = scratch<float>("sample.grad", all3); float* dNoisy = scratch<float>("sample.noisyKeep", all3);
  float* dLevels = scratch<float>("sample.levels", at.size());
  CK(cudaMemcpyAsync(dLevels, at.data(), at.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  for (int s = 1; s <= T; ++s) {
    double prev = levels[s - 1], level = levels[s], tHat = tHats[s - 1], dt = level - tHat;
    double injected = 1.003 * std::sqrt(std::max(1e-6, tHat * tHat - prev * prev));
    centroidAugmentNoise(dX, dIn, dMask, dC, dRot + (size_t)(s - 1) * ns * 12, dSeeds, ns, (uint32_t)s, (float)injected, atoms, dNoisy);
    const float* d1 = denoiseFn(dIn, (float)tHat, dLevels + 2 * (s - 1));
    if (s == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (FRAME_HOOK) FRAME_HOOK(d1, s, T);
    if (!CHAI_SECOND_ORDER) {                    // one call: the correction's D taken as this step's (see above)
      if (exponential) eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, (float)(std::pow(level / tHat, S) - 1), all3);
      else chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)(S * dt), all3);
      continue;
    }
    if (exponential) {                         // the exponential Heun step (dG keeps D1 across the second call)
      const float c = (float)(std::pow(level / tHat, S) - 1);
      expHeun1K<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)(level / tHat - 1), all3);
      CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
      const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
      expHeun2K<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, dG, d2, c, all3);
      continue;
    }
    chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)dt, all3);
    CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
    const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
    chaiCorrectK<<<blocks(all3), 256, 0, STREAM>>>(dX, d2, dG, (float)level, (float)dt, all3);
  }
  return download(dX, all3);
}
// The diffusion's discretisation, after Blitz (Blitz: accelerating the diffusion modules of AlphaFold3 and Boltz-2,
// under review at ICLR 2027) - none of it trained, all of it the teacher's own denoiser:
//   geometric:   the noise levels evenly spaced in log sigma (rho -> infinity in Karras's schedule), the same endpoints
//   exponential: x' = r^S x + (1 - r^S) D, r = sigma' / sigma, where the Euler step is x' = x + S (r - 1) (x - D) -
//                at a large step (r < 1/3 with S 1.5) Euler's coefficient on x goes negative and the walk overshoots
//   churn:       AlphaFold 3's noise injection (gamma0); off, the walk is deterministic past its first draw
//   multistep:   the exponential step on DPM-Solver++ 2M's extrapolation from the previous prediction; with
//                --multistep-below=<A> only at steps under that noise level. Measured, NOT a default: everywhere it
//                moves chains (af3's crystals 1.106 -> 1.344 A at 12 steps), below 4 A it keeps them and helps
//                ligands a little (docs/AF3.md, "A multistep update")
//   --schedule-split=<A>:<K>: the geometric schedule in two segments, K steps down to that level and the rest
//                below - measured, NOT a default: steps above ~4 A place assemblies and steps below settle ligands,
//                and every reallocation of the default's 25 cost one or the other (docs/AF3.md)
// The defaults are the exponential update on the geometric schedule with churn - every fold's, the page's too
// (webgpu/af3/fold.js DIFFUSION_DEFAULTS): 200 Euler steps' ligand geometry at 25, level elsewhere (docs/AF3.md).
// --update=euler --schedule=karras is AlphaFold 3's own sampler, for an oracle comparison.
struct DiffusionOptions {
  bool geometric = true, exponential = true, churn = true;
  bool multistep = false;      // exponential with DPM-Solver++ 2M's extrapolation from the previous prediction
  double multistepBelow = 1e30;  // ...only at steps whose noise level (A) is below this; plain exponential above
  double splitAt = 0; int splitAbove = 0;  // geometric in two segments: splitAbove steps down to splitAt (A), the rest below
  double stepScale = 0;        // --step-scale=S: the step's scale (0: the model's own - AF3's 1.5, chai-1's 2)
  bool scheduleGiven = false;  // --schedule= said (chai-1's default schedule is its own, not the geometric one)
  bool given = false;          // a flag set one
  // 🔴 MOTIF INPAINTING ON THE ANSWER (--motif=<file>, 2026-10-30): each step's denoised estimate has the listed atoms
  // replaced by their target coordinates, the target rigidly fitted onto the estimate's own atoms first (so the motif
  // keeps its internal geometry and the fold chooses where it sits); the noisy walk then steps toward that. Lines of
  // the file are "<token> <atom name> <x> <y> <z>", resolved to dense slots by the caller (motifSlots/motifXyz).
  // --motif-until=<A>: only while the step's noise level is above A, so the last steps are the model's own
  std::string motifFile; double motifUntil = 0;
  std::vector<int> motifSlots; std::vector<float> motifXyz;
};
// a DiffusionOptions flag, read into `o`: 1 taken, 0 not one of these, -1 refused (its value named on stderr) - the
// caller fails the fold, or on a server the job, never the process
inline int diffusionFlag(const char* f, DiffusionOptions& o) {
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (!strcmp(f, "--update=multistep")) { o.exponential = o.multistep = true; o.given = true; return 1; }
  if (value("--schedule=", "karras", "geometric", o.geometric)) { o.scheduleGiven = o.given = true; return bad ? -1 : 1; }
  if (value("--update=", "euler", "exponential", o.exponential)) { o.multistep = false; o.given = true; return bad ? -1 : 1; }
  if (!strcmp(f, "--no-churn")) { o.churn = false; o.given = true; return 1; }
  if (!strncmp(f, "--step-scale=", 13)) {
    o.stepScale = atof(f + 13);
    if (o.stepScale <= 0) { fprintf(stderr, "--step-scale takes a positive number, not %s\n", f + 13); return -1; }
    o.given = true; return 1;
  }
  if (!strncmp(f, "--motif=", 8)) { o.motifFile = f + 8; return 1; }
  if (!strncmp(f, "--motif-until=", 14)) { o.motifUntil = atof(f + 14); return 1; }
  if (!strncmp(f, "--multistep-below=", 18)) { o.multistepBelow = atof(f + 18); o.given = true; return 1; }
  if (!strncmp(f, "--schedule-split=", 17)) {
    if (sscanf(f + 17, "%lf:%d", &o.splitAt, &o.splitAbove) != 2 || o.splitAt <= 0 || o.splitAbove < 1) {
      fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", f + 17); return -1;
    }
    o.geometric = true; o.given = true; return 1;
  }
  return 0;
}
// The denoised estimate with the motif's atoms replaced (DiffusionOptions::motifFile): per sample, the target fitted
// onto the estimate's own motif atoms (Kabsch, rigid.cuh) and written over them. A copy - `d` is the denoiser's.
inline const float* inpaintMotif(const float* d, const DiffusionOptions& opt, size_t atoms) {
  const size_t k = opt.motifSlots.size(), all3 = atoms * 3 * NS;
  float* g = scratch<float>("sample.inpainted", all3);
  CK(cudaMemcpyAsync(g, d, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
  std::vector<float> host(all3);
  CK(cudaMemcpyAsync(host.data(), g, all3 * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  std::vector<float> pred(k * 3), fit(k * 3), w(k, 1.f);
  for (int s = 0; s < NS; ++s) {
    float* x = host.data() + (size_t)s * atoms * 3;
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) pred[a * 3 + c] = x[(size_t)opt.motifSlots[a] * 3 + c];
    fit = opt.motifXyz;
    rigidAlign(fit.data(), pred.data(), w.data(), (int)k);
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) x[(size_t)opt.motifSlots[a] * 3 + c] = fit[a * 3 + c];
  }
  CK(cudaMemcpyAsync(g, host.data(), all3 * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return g;
}
// Returns every sample's positions, sample-major [ns][atoms][3].
// (fable #712) The samples' random frames - a rotation and a shift for every step of every sample - are drawn on the
// host from the seeds alone: 9,000 Gaussian deviates for five samples of 200 steps, 0.2 ms at any length, and they were
// drawn at the sampler's start, where the card - synchronised at the end of the preparation - has nothing to do.
// sampleFramesAhead draws them on a worker while the preparation's launches are made; sample() takes them if they are
// of its seeds and its step count, and draws them itself otherwise (a later batch, dealt samples, a schedule that adds a
// step). The same numbers either way: one function. AF3_FRAMES_AHEAD=0: always in sample().
inline std::vector<float> sampleFrames(int steps, const std::vector<uint64_t>& seeds) {
  const int ns = (int)seeds.size();
  std::vector<float> rot((size_t)steps * ns * 12);
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < steps; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  return rot;
}
struct FramesAhead { std::vector<uint64_t> seeds; int steps = -1; std::future<std::vector<float>> made; };
inline LF_TLS FramesAhead FRAMES_AHEAD;
inline void sampleFramesAhead(int steps, const std::vector<uint64_t>& seeds) {
  static const bool on = !(getenv("AF3_FRAMES_AHEAD") && atoi(getenv("AF3_FRAMES_AHEAD")) == 0);
  if (!on || steps <= 0 || seeds.empty()) return;
  FramesAhead& ahead = FRAMES_AHEAD;
  if (ahead.made.valid()) ahead.made.wait();          // (one never taken: a fold that ended before its sampler)
  ahead.seeds = seeds; ahead.steps = steps;
  ahead.made = matrixjson::spawn([steps, seeds] { return sampleFrames(steps, seeds); });
}
inline std::vector<float> sample(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                 const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                 double gamma0 = 0.8, double gammaMin = 1.0, double noiseScale = 1.003,
                                 double stepScale = 1.5,
                                 const std::function<void(const std::vector<float>&)>& onLevels = {},
                                 const DiffusionOptions& opt = {},
                                 DiffusionFold* dfOpt = nullptr) {
  int ns = (int)seeds.size();
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  // a model's own EDM constants where its dialect carries them (boltz2)
  double sigmaMin = 0.0004, sigmaMax = 160, rho = 7;
  const std::string S = "trunk.dialect.sampler.";
  if (M.has(S + "gamma0")) {
    gamma0 = M.meta(S + "gamma0"); gammaMin = M.meta(S + "gammaMin"); noiseScale = M.meta(S + "noiseScale");
    stepScale = M.meta(S + "stepScale"); rho = M.meta(S + "rho"); sigmaMin = M.meta(S + "sigmaMin"); sigmaMax = M.meta(S + "sigmaMax");
  }
  // how the schedule ends (cpu/af3/diffusion/diffusion-sampler.js noiseLevels): 0 AF3's N + 1 endpoints, 1 N points
  // then a 0 (boltz), 2 AF3's with the last 0 (protenix, OpenDDE), 3 AF3's then a 0 (IntelliFold, one more step)
  const int tail = M.has(S + "scheduleTail") ? (int)M.meta(S + "scheduleTail") : 0;
  const bool realign = M.flag("trunk.dialect.realignSampler");
  std::vector<double> levels(steps + 1);
  if (SAMPLER_SIGMA_MAX > 0) sigmaMax = SAMPLER_SIGMA_MAX;
  if (M.flag("trunk.dialect.chaiSampler")) {
    if (opt.multistep || opt.splitAt > 0) {
      fprintf(stderr, "chai-1's sampler takes --schedule, --update, --no-churn and --step-scale, not --update=multistep or --schedule-split\n"); lfExit(1);
    }
    auto inpainted = [&](const float* noisy, float tHat, const float* level) {
      const float* d = denoiseFn(noisy, tHat, level);
      return !opt.motifSlots.empty() && tHat > opt.motifUntil ? inpaintMotif(d, opt, atoms) : d;
    };
    // (its own schedule unless --schedule said otherwise - DiffusionOptions' default schedule is the AF3 lineage's)
    return sampleChai(steps, seeds, mask, inpainted, onLevels, opt.scheduleGiven && opt.geometric, opt.exponential, opt.churn,
                      opt.stepScale);
  }
  if (opt.stepScale > 0) stepScale = opt.stepScale;
  for (int k = 0; k <= steps; ++k)
    levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + (double)k / steps * (std::log(sigmaMin) - std::log(sigmaMax)))
                              : noiseSchedule((double)k / steps, 16, sigmaMin, sigmaMax, rho);
  if (opt.splitAt > 0) {      // two geometric segments, in A: 16 sigmaMax -> splitAt in splitAbove steps, then -> 16 sigmaMin
    if (opt.splitAbove >= steps) { fprintf(stderr, "--schedule-split: %d steps above, of %d\n", opt.splitAbove, steps); lfExit(1); }
    const double top = std::log(16 * sigmaMax), mid = std::log(opt.splitAt), bottom = std::log(16 * sigmaMin);
    for (int k = 0; k <= steps; ++k)
      levels[k] = std::exp(k <= opt.splitAbove ? top + (double)k / opt.splitAbove * (mid - top)
                                               : mid + (double)(k - opt.splitAbove) / (steps - opt.splitAbove) * (bottom - mid));
  }
  if (tail != 0) {
    if (opt.splitAt > 0) {
      fprintf(stderr, "this model's schedule ends its own way (scheduleTail %d): --schedule-split counts AlphaFold 3's "
                      "endpoints\n", tail); lfExit(1);
    }
    // (its points on whichever schedule the fold runs - Karras, or the geometric default - then its own ending)
    const int points = tail == 1 ? steps : steps + 1;
    levels.assign(points + (tail == 1 || tail == 3 ? 1 : 0), 0.0);
    for (int k = 0; k < points; ++k) {
      const double t = points == 1 ? 0.0 : (double)k / (points - 1);
      levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + t * (std::log(sigmaMin) - std::log(sigmaMax)))
                                : noiseSchedule(t, 16, sigmaMin, sigmaMax, rho);
    }
    if (tail == 2) levels[points - 1] = 0;
    steps = (int)levels.size() - 1;
  }
  if (!opt.churn) gamma0 = 0;
  std::vector<float> rot, tHats(steps);
  {                                   // (fable #712: the frames drawn ahead, if they are this call's)
    FramesAhead& ahead = FRAMES_AHEAD;
    const bool mine = ahead.made.valid() && ahead.steps == steps && ahead.seeds == seeds;
    if (ahead.made.valid()) { std::vector<float> got = ahead.made.get(); if (mine) rot = std::move(got); }
    ahead.steps = -1; ahead.seeds.clear();
    if (!mine) rot = sampleFrames(steps, seeds);
  }
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dNoisy = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dPrev = opt.multistep ? scratch<float>("sample.prev", all3) : nullptr;
  if (dPrev) CK(cudaMemsetAsync(dPrev, 0, all3 * 4, STREAM));
  for (int s = 0; s < steps; ++s) {
    double previous = levels[s], level = levels[s + 1];
    tHats[s] = (float)(previous * (1 + (level > gammaMin ? gamma0 : 0)));
  }
  // (#405 / #1114: fine-sigma phase from the first step ending below AF3_ATOM_LATE_SIGMA (default 0.08 A on levels[step]):
  //  switches #405 FP8 atom attention and atom FFN (AF3_ATOM_FFN_LATE1A=1 default; =0 off) back to f16 (160+40 on default
  //  geometric T=200: levels[160]=0.0844 A, levels[161]=0.0792 A, 3 captures; Fable 12/12 bond SDs <=0.81%; non-default
  //  --schedule=karras is untested for bonds at 0.08 A). Always reset on exit.)
  struct Late1AReset {
    ~Late1AReset() {
      lfmath::DIFF_LATE_1A = false; lfmath::DTRIM_LATE = false; lfmath::DIFF_QKVG8_WIN = false; TOMA_ACTIVE = false; ATOM_TOMA_ACTIVE = false;
      if (swi768::enabled()) { swi768::ctx().stepMode = swi768::STEP_FULL; swi768::ctx().checkGenNow = false; }
    }
  } late1AReset;
  static const double lateSigma = getenv("AF3_ATOM_LATE_SIGMA") ? atof(getenv("AF3_ATOM_LATE_SIGMA")) : 0.08;
  const bool lateEligible = lateSigma > 0.0 && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                            ((fp8TriHopper() && (atomAttE8Env() || affn90::atomFfnLate1AOn())) ||
                             (!fp8TriHopper() && atomAttE8_16a2Env() && atomAttE8_16a2LateEnv()));
  auto isLate = [&](int step) -> bool {
    return lateEligible && levels[step] < lateSigma;
  };
  // ToMA (2:1 high-noise within-step diffusion token merge): steps with levels[step-1] >= tomaSigma (default 256 A -> steps 1..36).
  // Latch tomaEnabled() once at sample() entry so all prepare/capture/dispatch paths share one fold-consistent decision.
  const bool tomaWant = dfOpt && tomaEnabled();
  int tomaCut = 1;
  bool monoToma = true;
  if (tomaWant) {
    const double tSig = tomaSigma();
    tomaCut = steps + 1;
    for (int step = 1; step <= steps; ++step) {
      if (levels[step - 1] < tSig) { tomaCut = step; break; }
    }
    for (int step = tomaCut; step <= steps; ++step) {
      if (levels[step - 1] >= tSig) { monoToma = false; break; }
    }
    const int tomaStepsWant = tomaCut - 1;
    if (!monoToma || tomaStepsWant <= 0 || !prepareToma(*dfOpt, tomaStepsWant, tomaWant)) {
      tomaCut = 1;
      dfOpt->toma = TomaPlan{};
    }
  } else if (dfOpt) {
    dfOpt->toma = TomaPlan{};
  }
  const bool tomaReady = dfOpt && dfOpt->toma.ready && tomaCut > 1;
  auto isToma = [&](int step) -> bool { return tomaReady && step < tomaCut; };
  // Independent Atom-ToMA step cut on levels[step-1] >= atom_toma::sigma() (does NOT assume ToMA is active or shares sigma).
  int atomTomaCut = 1;
  bool monoAtomToma = true;
  if (dfOpt && dfOpt->atoma.ready) {
    const double aSig = atom_toma::sigma();
    atomTomaCut = steps + 1;
    for (int step = 1; step <= steps; ++step) {
      if (levels[step - 1] < aSig) { atomTomaCut = step; break; }
    }
    for (int step = atomTomaCut; step <= steps; ++step) {
      if (levels[step - 1] >= aSig) { monoAtomToma = false; break; }
    }
    if (!monoAtomToma || atomTomaCut <= 1) atomTomaCut = 1;
  }
  const bool atomTomaReady = dfOpt && dfOpt->atoma.ready && atomTomaCut > 1;
  auto isAtomToma = [&](int step) -> bool { return atomTomaReady && step < atomTomaCut; };
  // AF3_SWI768=1 (default OFF): 2-point dual-ridge diffusion SwiGLU I: 1536 -> 768.
  // Composes orthogonally with ToMA 2:1 by default (swiStart = tomaCut = 37, calSteps = {37, 68}, narrow s=38..99);
  // when ToMA is inactive, uses {1, 55} narrow s=2..99; AF3_SWI768_START=1 also supports stacked ToMA+Swi768 ({1, 37[, 68]}).
  // Gated by AF3_SWI768_MINN (default 512 for 8a2 --fp8, 192 for 16a2 --no-fp8) so short 8a2 lengths are a bit-exact 0.00 ms no-op.
  const int swiEnd = swi768::endStep();
  const int swiStartAsk = swi768::startStep();
  const int swiRefAsk = swi768::refStep();
  const int swiStart = (swiStartAsk > 0) ? swiStartAsk : (tomaReady ? tomaCut : 1);
  const int swiN = dfOpt ? dfOpt->n : (M.has("batch.tokens") ? (int)M.meta("batch.tokens") : 0);
  const bool swi768On = swi768::enabled() && DIFF_HALF && !splitTokens() && !ADA_RAW &&
                        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                        !M.flag("diffusion.transformer.noResidual") &&
                        M.has("diffusion.transformer.channels") && (int)M.meta("diffusion.transformer.channels") == 768 &&
                        swiN >= swi768::minN(fp8TriHopper()) &&
                        steps >= swiEnd + 2 && swiStart >= 1 && swiEnd >= swiStart + 4;
  std::vector<int> swiCals;
  if (swi768On) {
    swiCals.push_back(swiStart);
    if (tomaReady && swiStart < tomaCut && tomaCut < swiEnd) swiCals.push_back(tomaCut);
    const int lastBase = swiCals.back();
    const int autoRef = (!tomaReady && swiStart == 1) ? 55 : ((lastBase + swiEnd) / 2);
    const int effRef = (swiRefAsk >= 0) ? swiRefAsk : autoRef;
    if (effRef > lastBase + 2 && effRef < swiEnd - 1) swiCals.push_back(effRef);
    swi768::beginFold(STREAM);
  }
  auto isSwiCal = [&](int step) -> bool {
    return swi768On && std::find(swiCals.begin(), swiCals.end(), step) != swiCals.end();
  };
  auto setEagerSwiMode = [&](int step) {
    if (!swi768On) return;
    if (isSwiCal(step)) {
      swi768::ctx().stepMode = swi768::STEP_CALIBRATE;
      swi768::ctx().stepNum = step;
      swi768::ctx().checkGenNow = false;
    } else if (step > swiStart && step <= swiEnd && swi768::currentGenId() > 0ull && swi768::currentNarrowMask() != 0u) {
      swi768::ctx().stepMode = swi768::STEP_NARROW;
      swi768::ctx().expectedGen = swi768::currentGenId();
      swi768::ctx().narrowMask = swi768::currentNarrowMask();
      swi768::ctx().checkGenNow = isSwiCal(step - 1);
    } else {
      swi768::ctx().stepMode = swi768::STEP_FULL;
      swi768::ctx().checkGenNow = false;
    }
  };
  auto finishSwi768 = [&]() {
    if (!swi768On) return;
    swi768::ctx().stepMode = swi768::STEP_FULL;
    swi768::ctx().checkGenNow = false;
    const uint32_t gerr = swi768::endFold(STREAM);
    if (gerr != 0u) {
      fprintf(stderr, "AF3_SWI768: generation-ID / Cholesky-pivot check failed (%u errors, pivErr=%u)\n", gerr, swi768::lastFoldPivErr());
      lfExit(1);
    }
  };
  int *dTomaTrace = nullptr, *dTomaNm = nullptr;
  const bool anyTrace = tomaTraceOn() || atom_toma::traceOn();
  if (anyTrace) {
    dTomaTrace = scratch<int>("toma.trace", steps);
    dTomaNm = scratch<int>("toma.traceNm", steps);
    CK(cudaMemsetAsync(dTomaTrace, 0, (size_t)steps * sizeof(int), STREAM));
    CK(cudaMemsetAsync(dTomaNm, 0, (size_t)steps * sizeof(int), STREAM));
  }
  auto traceModeId = [&]() -> int { return (TOMA_ACTIVE ? 2 : 1) | (lfmath::DIFF_LATE_1A ? 4 : 0) | (ATOM_TOMA_ACTIVE ? 8 : 0); };
  auto dumpTomaTrace = [&](int usedLoop, int usedUnroll) {
    if (!dTomaTrace) return;
    std::vector<int> hM(steps, 0), hNm(steps, 0);
    CK(cudaMemcpy(hM.data(), dTomaTrace, (size_t)steps * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hNm.data(), dTomaNm, (size_t)steps * sizeof(int), cudaMemcpyDeviceToHost));
    int nMerged = 0, nLate = 0, nAtomC = 0;
    for (int i = 0; i < steps; ++i) {
      if ((hM[i] & 3) == 2) ++nMerged;
      if (hM[i] & 4) ++nLate;
      if (hM[i] & 8) ++nAtomC;
    }
    auto atM = [&](int st) { return (st >= 1 && st <= steps) ? (hM[st - 1] & 3) : -1; };
    auto atL = [&](int st) { return (st >= 1 && st <= steps) ? ((hM[st - 1] >> 2) & 1) : -1; };
    auto atA = [&](int st) { return (st >= 1 && st <= steps) ? ((hM[st - 1] >> 3) & 1) : -1; };
    auto atN = [&](int st) { return (st >= 1 && st <= steps) ? hNm[st - 1] : -1; };
    fprintf(stderr,
            "[TOMA_TRACE] loop=%d unroll=%d steps=%d n=%d nm=%d tomaCut=%d atomCut=%d merged=%d/%d atomCoarse=%d/%d late=%d/%d "
            "s1=%d(%d,a%d) s2=%d(%d,a%d) s36=%d(%d,a%d) s37=%d(%d,a%d) s200=%d(%d,a%d) "
            "ml160=%d/%d ml172=%d/%d ml173=%d/%d\n",
            usedLoop, usedUnroll, steps, dfOpt ? dfOpt->n : 0, tomaReady ? dfOpt->toma.nm : (dfOpt ? dfOpt->n : 0),
            tomaCut, atomTomaCut, nMerged, steps, nAtomC, steps, nLate, steps,
            atM(1), atN(1), atA(1), atM(2), atN(2), atA(2),
            atM(36), atN(36), atA(36), atM(37), atN(37), atA(37), atM(200), atN(200), atA(200),
            atM(160), atL(160), atM(172), atL(172), atM(173), atL(173));
  };
  // (#1131: the first step of the finer operand rounding; levels fall, so the first below the bound is the cut)
  int trimCut = steps + 1;
  if (dTrim16(31) > dTrimLateT() || (wRound16(8) && wRoundEarlyT(0)) || (w8TrimDiffEarly() != w8TrimDiffLate()) ||
      (diffX8ShEarly() != diffX8ShLate()) || (diffH8ShEarly() != diffH8ShLate()) || (diffO8ShEarly() != diffO8ShLate()))
    for (int step = 1; step <= steps; ++step) if (levels[step] < dTrimSigma()) { trimCut = step; break; }
  int cutStep = steps + 1;
  for (int step = 1; step <= steps; ++step) {
    if (isLate(step)) { cutStep = step; break; }
  }
  bool monoLate = true;
  for (int step = cutStep; step <= steps; ++step) {
    if (!isLate(step)) { monoLate = false; break; }
  }
#if CUDART_VERSION >= 12040
  static const bool diffLoopOn = !(getenv("AF3_DIFF_LOOP") && !atoi(getenv("AF3_DIFF_LOOP")));
  const bool loopPath = diffLoopOn && dfOpt && GRAPHS && !STAGES && !FRAME_HOOK && opt.motifSlots.empty() &&
                        !realign && !opt.multistep && steps >= 2 && monoLate;
  // (a body of the loop takes `unroll` steps; the conditioning products are made a body's levels at a time - preGFill -
  // so the precompute, which onLevels can start, is told before it)
  static const int unrollAsked = getenv("AF3_LOOP_UNROLL") ? std::max(1, atoi(getenv("AF3_LOOP_UNROLL"))) : 4;
  const int loopSteps = steps - 1;
  const int unroll = unrollAsked <= loopSteps / 4 ? unrollAsked : 1;      // (at least four bodies' worth of steps)
  if (atomTomaReady && atom_toma::align4() && !atom_toma::identity() && unroll > 1 && atomTomaCut > 2 && atomTomaCut <= steps) {
    const int c0 = (tomaReady && tomaCut > 1) ? std::min(tomaCut, steps + 1) : 1;
    const int c2 = (lateEligible && cutStep > 2 && cutStep <= steps) ? cutStep : (steps + 1);
    const int c1Raw = (trimCut < c2) ? (c2 - (c2 - trimCut) / unroll * unroll) : c2;
    const int c1 = (c1Raw < c2 && c1Raw > 1) ? c1Raw : ((trimCut > 1 && trimCut <= steps) ? trimCut : (steps + 1));
    int prevCut = 0, nextCut = steps + 1;
    for (int c : {c0, c1, c2, steps + 1}) {
      if (c > 2 && c < atomTomaCut) prevCut = std::max(prevCut, c);
      if (c >= atomTomaCut && c <= steps + 1) nextCut = std::min(nextCut, c);
    }
    const bool gridOk = (prevCut > 0) ? (((nextCut - prevCut) % unroll) == 0) : true;
    if (gridOk) {
      const int rem = (atomTomaCut - (prevCut > 0 ? prevCut : nextCut)) % unroll;
      const int remPos = (rem + unroll) % unroll;
      if (remPos > 0) {
        const int aligned = atomTomaCut - remPos;
        if (aligned > 1 && (prevCut == 0 || aligned >= prevCut)) atomTomaCut = aligned;
      }
    }
  }
  if (dfOpt) dfOpt->preWinWant = loopPath ? unroll : 0;
#else
  if (dfOpt) dfOpt->preWinWant = 0;
#endif
  // Default on in 8-bit --approx=2, by noise level and so at any step count or schedule: from the first step that ends below 8.2 A
  // (AF3_DTRIM16_SIGMA; moved up to whole loop bodies, as c1 below) to the first step that ends below .08 A; steps 93..160 of
  // the default 200. AF3_QKVG8_WIN=0 = off, a:b = steps a <= step < b. The blocks: AF3_QKVG8_WIN_BLK (6..11).
  static const std::pair<int, int> qkvgWinEnv = []() -> std::pair<int, int> {
    int a = -1, b = 0;
    if (const char* s = getenv("AF3_QKVG8_WIN")) { if (sscanf(s, "%d:%d", &a, &b) != 2) a = b = 0; }
    return {a, b};
  }();
  std::pair<int, int> qkvgWinParsed = qkvgWinEnv;
  if (qkvgWinEnv.first < 0) {
    int a = steps + 1, b = steps + 1;
    for (int step = steps; step >= 1; --step) { if (levels[step] < dTrimSigma()) a = step; if (levels[step] < 0.08) b = step; }
#if CUDART_VERSION >= 12040
    a = b - (b - a) / unroll * unroll;
#endif
    qkvgWinParsed = {a, b};
  }
  const int qkWinA = std::max(2, qkvgWinParsed.first), qkWinB = std::min(steps + 1, qkvgWinParsed.second);
  const bool qkWinOn = dfOpt && qkWinB > qkWinA && fp8TriHopper() && lfmath::allowApprox2() &&
                       !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV_TRUNK_REDONE;
  auto isQkWin = [&](int step) -> bool { return qkWinOn && step >= qkWinA && step < qkWinB; };
  if (onLevels) onLevels(tHats);       // every step's noise level, before the first step
  float* dLevels = scratch<float>("sample.levels", steps);
  CK(cudaMemcpyAsync(dLevels, tHats.data(), steps * sizeof(float), cudaMemcpyHostToDevice, STREAM));
#if CUDART_VERSION >= 12040
  if (loopPath) {
    std::vector<StepScalar> stepTab(steps);
    for (int step = 1; step <= steps; ++step) {
      double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
      double injected = (level > gammaMin && gamma0 != 0)
          ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
      double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
      stepTab[step - 1] = { (float)injected, (float)coef };
    }
    // Step 1 eagerly (allocates every denoiser buffer).
    DT_LN_PLAN = DtLnPlan{}; DT_LN_USED = DtLnPlan{}; DT_LN_BY_AGG = false; DT_LN_CAPTURE = false;   // (#516: no plan crosses folds)
    lfmath::DIFF_LATE_1A = isLate(1);
    lfmath::DTRIM_LATE = trimCut <= 1;
    TOMA_ACTIVE = isToma(1);
    ATOM_TOMA_ACTIVE = isAtomToma(1);
    lfmath::ATOM_E8_USED = false;
    lfmath::ATOM_FFN_E8_USED = false;
    const bool calStep1 = isSwiCal(1);
    if (calStep1) {
      swi768::ctx().stepMode = swi768::STEP_CALIBRATE;
      swi768::ctx().stepNum = 1;
      swi768::ctx().checkGenNow = false;
    }
    if (dTomaTrace) tomaTraceStepK<<<1, 1, 0, STREAM>>>(nullptr, 0, dTomaTrace, dTomaNm, traceModeId(), TOMA_ACTIVE ? dfOpt->toma.nm : dfOpt->n, steps);
    centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot, dSeeds, ns, 1u, stepTab[0].injected, atoms);
    const float* d1 = denoiseFn(dNoisy, tHats[0], dLevels);
    TOMA_ACTIVE = false;
    ATOM_TOMA_ACTIVE = false;
    uint64_t curSwiGen = calStep1 ? swi768::currentGenId() : 0ull;
    uint32_t curSwiMask = calStep1 ? swi768::currentNarrowMask() : 0xFFFFFFu;
    if (swi768On) swi768::ctx().stepMode = swi768::STEP_FULL;
    if (!dfOpt->preWanted.empty() && dfOpt->calls >= 1) {
      std::vector<float> l; l.swap(dfOpt->preWanted); precomputeNow(*dfOpt, l);
    }
    const size_t fn = (size_t)dfOpt->n;
    const size_t nSingle = fn * (size_t)M.meta("diffusion.conditioning.seqChannels");
    const size_t nSnProj = fn * (size_t)M.meta("diffusion.perTokenChannels");
    if (dfOpt->usePre && dfOpt->preLevels.size() == (size_t)steps && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(tHats[1]);
      float* dcSingle = scratch<float>("dc.single", nSingle);
      float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
      StepScalar* dStepTab = scratch<StepScalar>("sample.stepTab", steps);
      CK(cudaMemcpyAsync(dStepTab, stepTab.data(), (size_t)steps * sizeof(StepScalar), cudaMemcpyHostToDevice, STREAM));
      int* dLoopState = scratch<int>("sample.loopState", 4 + (size_t)ns);
      std::vector<int> initState(4 + (size_t)ns, 0);
      initState[0] = 1;
      CK(cudaMemcpyAsync(dLoopState, initState.data(), initState.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      // Finish step 1 Euler update + compute step 2 centroid in one fused pass.
      eulerCentroidStepK<false><<<ns, 1024, 0, STREAM>>>(
          dX, dNoisy, d1, dMask, dC, nullptr, nullptr, nullptr, steps, atoms, stepTab[0].coef,
          cudaGraphConditionalHandle{});
      // (#1114: one eager pass in the window's mode, its result unused: weight packs, scratch and tile tables of that mode
      //  cannot be made during a capture. Scratch may move between folds, so the key holds SCRATCH_RELEASES)
      if (qkWinOn) {
        static LF_TLS std::tuple<uint64_t, int, int> warmedQkWin{};
        static const bool hookWarmedQkWin = (FORGET_HOOKS.push_back([] { warmedQkWin = {}; }), true);
        (void)hookWarmedQkWin;
        const auto warmKey = std::make_tuple(SCRATCH_RELEASES + 1, dfOpt->n, ns);
        if (warmedQkWin != warmKey) {
          const DtLnPlan svPlan = DT_LN_PLAN, svUsed = DT_LN_USED;
          const bool svByAgg = DT_LN_BY_AGG, svCap = DT_LN_CAPTURE, svPre = DT_PRE_ON, svTrim = lfmath::DTRIM_LATE;
          const DtLastRes svLast = DT_LAST_RES;
          DT_LN_PLAN = DtLnPlan{}; DT_LN_USED = DtLnPlan{}; DT_LN_BY_AGG = false; DT_LN_CAPTURE = false;
          DT_PRE_ON = dfOpt->usePre && dfOpt->preG;
          if (dfOpt->usePre && dfOpt->preG && dfOpt->preWin) preGFill(*dfOpt, nullptr, std::max(1, dfOpt->preTomaSteps), 1);
          dtCondOffZero();
          TOMA_ACTIVE = false; lfmath::DIFF_LATE_1A = false; lfmath::DTRIM_LATE = qkWinA >= trimCut; lfmath::DIFF_QKVG8_WIN = true;
          static const bool warmBlkOn = !(getenv("AF3_QKVG8_WIN_WARM_BLK") && !atoi(getenv("AF3_QKVG8_WIN_WARM_BLK")));
          DT_QKWIN_WARM = warmBlkOn && !tomaReady && !atomTomaReady;   // (with merging the pass also makes the full-row forms)
          denoiseCore(*dfOpt, dNoisy, tHats[1]);
          DT_QKWIN_WARM = false;
          lfmath::DIFF_QKVG8_WIN = false; lfmath::DTRIM_LATE = svTrim;
          DT_LN_PLAN = svPlan; DT_LN_USED = svUsed; DT_LN_BY_AGG = svByAgg; DT_LN_CAPTURE = svCap;
          DT_PRE_ON = svPre; DT_LAST_RES = svLast;
          warmedQkWin = warmKey;
        }
      }
      // Capture steps 2..steps into CUDA conditional while-loop graphs.
      // A turn of the while loop costs ~3.5 us more than an edge between two kernels of one graph (GH200, globaltimer from
      // the step's last kernel setting the condition to the next step's first block: 7.7-9.7 us at 200-600 tokens against
      // 2.2 inside a body). So the body holds AF3_LOOP_UNROLL steps (default 4; 1 = one step a turn, the form before):
      // three of four step boundaries are then ordinary edges. The steps that do not fill a body, and two bodies' worth more,
      // run first through a one-step loop that is launched before the long body is captured, so the capture of the long
      // body (~2.3 ms of host time at 4 steps) hides behind them as the one-step capture hides behind step 1.
      // When Step 1 ran Atom-ToMA coarse, pre-size full-resolution atom scratch buffers AND warm full-res AtomEnc+Dec
      // weight packs / cudaFuncSetAttribute / ATOM_E8_USED flags ONCE per max fullQ1 outside graph capture (0 ms on warm folds!).
      if (atomTomaReady && isAtomToma(1) && atomTomaCut <= steps) {
        const size_t fullQ1 = (size_t)atomShape().subsets * (size_t)atomShape().queries;
        const size_t fqR = fullQ1 * (size_t)ns;
        const int Cenc = dfOpt->enc.C, Cpt = dfOpt->enc.perToken, Wd = dfOpt->enc.heads * dfOpt->enc.D;
        (void)scratch<float>("diffusion.encoder.act", fqR * Cenc);
        (void)scratch<half>("enc.aggr.x16", fqR * Cenc);
        (void)scratch<half>("enc.aggr16", fqR * Cpt);
        (void)scratch<float>("dec.act", fqR * Cenc);
        (void)scratch<float>("dec.upd", fqR * 3);
        (void)scratch<float>("dec.out", atoms * (size_t)ns * 3);
        (void)scratch<half>("ab.xqk", 2 * fqR * Cenc);
        (void)scratch<half>("ab.qgkv", 2 * fqR * 2 * Wd);
        (void)scratch<half>("ab.projected", fqR * Cenc);
        (void)scratch<half>("ab.gathered", fqR * Wd);
        (void)scratch<__nv_bfloat16>("ab.act16", fqR * Cenc);
        (void)scratch<float>("atoma.scaledC", atoms * (size_t)ns * 3);
        // (once per (atom rows, samples), not per new maximum: a smaller job can take an atom feed-forward / attention form whose weights
        //  no larger job has packed, and a pack inside the capture allocates: "operation not permitted when stream is capturing")
        struct AtomFullWarm { std::set<std::pair<size_t, int>> rows; bool e8 = false, ffnE8 = false; };
        static LF_TLS AtomFullWarm afw;
        static LF_TLS bool afwHooked = false;
        if (!afwHooked) {
          FORGET_HOOKS.push_back([] { afw = AtomFullWarm{}; });
          afwHooked = true;
        }
        if (!afw.rows.count({ fullQ1, ns })) {
          const bool savedLate = lfmath::DIFF_LATE_1A;
          lfmath::DIFF_LATE_1A = false;
          float* warmScaled = scratch<float>("dn.scaled", (size_t)ns * atoms * 3);
          ENC_ACT16_ARM = false; ENC_ACT16_F16_ARM = false; ENC_ACT32_SKIP_ARM = false;
          ENC_AGG_LN = nullptr; ENC_AGG_PROJ = nullptr;
          DEC_RAW_UPD = false; DEC_FUSE_LN = DecFuseLnInfo{};
          encoderStep("diffusion.encoder", dfOpt->enc, warmScaled, dnSnProj);
          (void)atomDecoder(dfOpt->enc.tokenAct, dfOpt->enc, dfOpt->dec, nullptr);
          ENC_ACT16 = nullptr; ENC_ACT16_N = 0; ENC_ACT16_IS_F16 = false; ENC_ACT32_SKIPPED = false;
          lfmath::DIFF_LATE_1A = savedLate;
          afw.rows.insert({ fullQ1, ns });
          afw.e8 = afw.e8 || lfmath::ATOM_E8_USED;
          afw.ffnE8 = afw.ffnE8 || lfmath::ATOM_FFN_E8_USED;
        }
        if (afw.e8) lfmath::ATOM_E8_USED = true;
        if (afw.ffnE8) lfmath::ATOM_FFN_E8_USED = true;
      }
      dfOpt->destroyGraphs();
      const int headSteps = unroll > 1 ? loopSteps % unroll + 2 * unroll : 0;   // (the rest is a multiple of unroll, >= unroll)
      auto captureBody = [&](cudaGraph_t bodyGraph, cudaGraphConditionalHandle condH, int stopAt, int bodySteps, bool tomaActive = false, bool atomaActive = false) {
      const size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      const unsigned augPerSample = (unsigned)((atoms + 255) / 256);
      const unsigned augBlocks = augPerSample * (unsigned)ns;
      const unsigned preBlocks = (unsigned)((mx4 + 255) / 256);
      const bool packedTomaG = dfOpt->preG && dfOpt->preTomaSteps > 0;
      const bool useTomaRow = packedTomaG && tomaActive;
      const unsigned long long stepOffN = dfOpt->preG ? (packedTomaG ? (unsigned long long)dfOpt->preLdn : (unsigned long long)fn * dfOpt->preLdn) : 0ull;
      const unsigned long long stepOffR = dfOpt->preG ? (packedTomaG ? (unsigned long long)dfOpt->preLdr : (unsigned long long)fn * dfOpt->preLdr) : 0ull;
      const size_t dtBaseRow = (packedTomaG && !useTomaRow) ? dfOpt->preTomaBaseRow : 0u;
      const int dtBaseStep = (packedTomaG && !useTomaRow) ? dfOpt->preTomaSteps : 0;
      const int dtRowStride = packedTomaG ? (useTomaRow ? dfOpt->preTomaNm : dfOpt->n) : 0;
      static const bool stepFuse = !(getenv("AF3_STEP_FUSE") && !atoi(getenv("AF3_STEP_FUSE")));
      static const bool diffBndOn = !(getenv("AF3_DIFF_BND") && !atoi(getenv("AF3_DIFF_BND")));
      const Gather q2t = gatherOf("batch.queriesToTokenAtoms");
      const bool fuseStep = stepFuse && !splitTokens() && !STAGES && noiseParams != nullptr &&
                            !M.has("oracle.stages.stages.decoder.update") &&
                            !M.has("oracle.stages.stages.encoder.tokenAct") &&
                            !M.has("oracle.stages.stages.transformer.out") &&
                            (size_t)q2t.count == atoms;
      const float* predMask = fuseStep ? Fdev("batch.predDenseAtomMask") : nullptr;
      float* dnScaled = fuseStep ? scratch<float>("dn.scaled", (size_t)ns * atoms * 3) : nullptr;
      const unsigned ctasPerSample = std::max<unsigned>(1u, (unsigned)((atoms + 127) / 128));
      float4* dPartial = (fuseStep && diffBndOn) ? scratch<float4>("sample.partial", (size_t)ns * ctasPerSample) : nullptr;
      const size_t q1 = (size_t)atomShape().subsets * atomShape().queries;
      DT_PRE_ON = dfOpt->usePre && dfOpt->preG;
      TOMA_ACTIVE = tomaActive && tomaReady;
      ATOM_TOMA_ACTIVE = atomaActive && atomTomaReady;
      const Gather q2tUse = ATOM_TOMA_ACTIVE ? dfOpt->atoma.ovr.q2tBcast : q2t;
      const size_t q1Use = ATOM_TOMA_ACTIVE ? dfOpt->atoma.q1C : q1;
      CK(cudaStreamBeginCaptureToGraph(STREAM, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
      DT_LN_CAPTURE = true;
      for (int bodyStep = 0; bodyStep < bodySteps; ++bodyStep) {
      static const bool bridgeOn = !(getenv("AF3_CENTROID_BRIDGE") && !atoi(getenv("AF3_CENTROID_BRIDGE")));
      const float4* bridgePartial = (bridgeOn && fuseStep && diffBndOn) ? dPartial : nullptr;
      const int preSlot = (dfOpt->preG && dfOpt->preWin) ? bodyStep : -1;
      if (preSlot == 0) preGFill(*dfOpt, dLoopState, 0, bodySteps, false, TOMA_ACTIVE);     // (the body's levels, before its first step)
      if (diffBndOn) {
        pdlLaunch(augmentAndPreCopyStepK, dim3(augBlocks + preBlocks), dim3(256), 0,
            (const float*)dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, bridgePartial, ctasPerSample, preSlot, dtBaseRow, dtBaseStep, dtRowStride);
      } else {
        augmentAndPreCopyStepK<<<augBlocks + preBlocks, 256, 0, STREAM>>>(
            dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, nullptr, 0u, preSlot, dtBaseRow, dtBaseStep, dtRowStride);
      }
      if (dTomaTrace) {
        tomaTraceStepK<<<1, 1, 0, STREAM>>>(dLoopState, 0, dTomaTrace, dTomaNm,
            traceModeId(), TOMA_ACTIVE ? dfOpt->toma.nm : dfOpt->n, steps);
      }
      DEC_FUSE_LN = DecFuseLnInfo{};
      if (fuseStep) { DN_SCALED_GIVEN = dnScaled; DEC_RAW_UPD = true; DEC_FUSE_LN.request = diffBndOn; }
      const float* dOut = denoiseCore(*dfOpt, dNoisy, tHats[1]);
      DN_SCALED_GIVEN = nullptr; DEC_RAW_UPD = false;
      const DecFuseLnInfo fuseLn = DEC_FUSE_LN;
      DEC_FUSE_LN = DecFuseLnInfo{};
      if (fuseStep && fuseLn.fused) {
        if (bridgeOn) {
          pdlLaunch(eulerMaskLnStepK<true>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2tUse.idx, q2tUse.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1Use, condH);
        } else {
          pdlLaunch(eulerMaskLnStepK<false>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2tUse.idx, q2tUse.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1Use, condH);
        }
      } else if (fuseStep) {
        eulerConvertDenoiseStepK<<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, q2tUse.idx, q2tUse.mask, predMask, dMask, dC,
            noiseParams, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, q1Use, condH);
      } else {
        eulerCentroidStepK<true><<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, dMask, dC, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, 0.f, condH);
      }
      }
      DT_LN_CAPTURE = false;
      TOMA_ACTIVE = false;
      ATOM_TOMA_ACTIVE = false;
      static const int forceOvfPhase = getenv("AF3_LOOP_FORCE_OVF_PHASE") ? atoi(getenv("AF3_LOOP_FORCE_OVF_PHASE")) : 0;
      if (forceOvfPhase && !fl90::PV_HACC_OFF && forceOvfPhase == (lfmath::DIFF_LATE_1A ? 2 : 1)) {
        fl90::PV_HACC_USED = true;
        CK(cudaMemsetAsync(fl90::pvOvfPtr(), 1, 1, STREAM));
      }
      CK(cudaStreamEndCapture(STREAM, &bodyGraph));
      };
      auto buildLoop = [&](int stopAt, int bodySteps, bool tomaActive = false, bool atomaActive = false) -> cudaGraphExec_t {
        cudaGraph_t outer = nullptr;
        CK(cudaGraphCreate(&outer, 0));
        cudaGraphConditionalHandle condH{};
        CK(cudaGraphConditionalHandleCreate(&condH, outer, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = condH;
        np.conditional.type = cudaGraphCondTypeWhile;
        np.conditional.size = 1;
        cudaGraphNode_t condNode = nullptr;
#if CUDART_VERSION >= 13000
        CK(cudaGraphAddNode(&condNode, outer, nullptr, nullptr, 0, &np));
#else
        CK(cudaGraphAddNode(&condNode, outer, nullptr, 0, &np));
#endif
        captureBody(np.conditional.phGraph_out[0], condH, stopAt, bodySteps, tomaActive, atomaActive);
        cudaGraphExec_t exec = nullptr;
        CK(cudaGraphInstantiate(&exec, outer, 0));
        CK(cudaGraphDestroy(outer));
        return exec;
      };
      // (ChatGPT #405 follow-up: join both long WHILE nodes in one outer graph with a dependency edge so there is
      //  only one instantiate, one launch, zero mid-run stall between step p0End and step p0End+1, and one exec to destroy)
      auto buildJoinedLoop = [&](int p0StopAt, int p0BodySteps, int p1StopAt, int p1BodySteps) -> cudaGraphExec_t {
        cudaGraph_t outer = nullptr;
        CK(cudaGraphCreate(&outer, 0));
        cudaGraphConditionalHandle condH0{}, condH1{};
        CK(cudaGraphConditionalHandleCreate(&condH0, outer, 1, cudaGraphCondAssignDefault));
        CK(cudaGraphConditionalHandleCreate(&condH1, outer, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams np0{}, np1{};
        np0.type = cudaGraphNodeTypeConditional;
        np0.conditional.handle = condH0;
        np0.conditional.type = cudaGraphCondTypeWhile;
        np0.conditional.size = 1;
        np1.type = cudaGraphNodeTypeConditional;
        np1.conditional.handle = condH1;
        np1.conditional.type = cudaGraphCondTypeWhile;
        np1.conditional.size = 1;
        cudaGraphNode_t condNode0 = nullptr, condNode1 = nullptr;
#if CUDART_VERSION >= 13000
        CK(cudaGraphAddNode(&condNode0, outer, nullptr, nullptr, 0, &np0));
        CK(cudaGraphAddNode(&condNode1, outer, &condNode0, nullptr, 1, &np1));
#else
        CK(cudaGraphAddNode(&condNode0, outer, nullptr, 0, &np0));
        CK(cudaGraphAddNode(&condNode1, outer, &condNode0, 1, &np1));
#endif
        lfmath::DIFF_LATE_1A = false;
        captureBody(np0.conditional.phGraph_out[0], condH0, p0StopAt, p0BodySteps);
        lfmath::DIFF_LATE_1A = true;
        captureBody(np1.conditional.phGraph_out[0], condH1, p1StopAt, p1BodySteps);
        lfmath::DIFF_LATE_1A = false;
        cudaGraphExec_t exec = nullptr;
        CK(cudaGraphInstantiate(&exec, outer, 0));
        CK(cudaGraphDestroy(outer));
        return exec;
      };
      // (each step's last kernel sets the condition to "step index < stopAt": the head loop stops after headSteps steps and
      // leaves the index where the long loop takes over; within a long body only the last step can reach `steps`)
      const bool wantSplit = lateEligible && cutStep > 2 && cutStep <= steps &&
                             (lfmath::ATOM_E8_USED || (affn90::atomFfnLate1AOn() && lfmath::ATOM_FFN_E8_USED));
      // Unified multi-phase WHILE graph for AF3_SWI768=1 (composes cleanly with ToMA 2:1, Atom-ToMA, and DIFF_QKVG8_WIN):
      // - Eager calibration steps (e.g. {37, 68} post-ToMA, {1, 55} without ToMA, or {1, 37[, 68]} stacked)
      //   run full I=1536 + batched 256x256 dual-ridge fit & pack (one host sync on first fit per checkpoint;
      //   zero per-step / subsequent-fit sync when AF3_SWI768_MAX_ERR=0).
      // - Every narrow segment starts with a 1-kernel GPU fitGenId verification child node.
      // - All graphExecDestroy calls are deferred to fold teardown via dfOpt->extraGraphs (graphInput=nullptr -> never reused).
      if (swi768On && (!calStep1 || curSwiGen > 0ull)) {
        const int c2 = wantSplit ? cutStep : (steps + 1);
        const int c1Raw = (trimCut < c2 && unroll > 1) ? (c2 - ((c2 - trimCut) / unroll) * unroll) : trimCut;
        const int trimAt = (c1Raw < c2 && c1Raw > 1) ? c1Raw : trimCut;
        auto primeFullAct16 = [&]() {
          DT_LN_PLAN = DtLnPlan{}; DT_LN_USED = DtLnPlan{}; DT_LN_BY_AGG = false;
          const int Cdt = (int)M.meta("diffusion.transformer.channels");
          const int ldnDt = TCACHE.nblocks * 4 * Cdt, ldrDt = TCACHE.nblocks * 2 * Cdt;
          const bool noResDt = M.flag("diffusion.transformer.noResidual");
          DT_DEFER_LAST = DIFF_HALF && !splitTokens() && Cdt == 768 && dec16On();
          DT_ACT16_WANT = actBf16Eligible(dfOpt->n, ns * dfOpt->n, Cdt, ldrDt, ldnDt, false, noResDt);
          DT_ACT16_F16_WANT = DT_ACT16_WANT && TCACHE.nblocks <= 24 && actF16Eligible(dfOpt->n, ns * dfOpt->n, Cdt, ldrDt, ldnDt, false, noResDt);
          DT_DEFER_LAST = false;
        };
        struct SwiRun { int sBeg, sEnd; bool toma, atoma, narrow, fine, late, win; };
        struct SwiNode { int stopAt, bodySteps; bool toma, atoma, narrow, fine, late, win; };
        auto buildJoinedSwi = [&](const std::vector<SwiNode>& nodes, bool emitGenChk, uint64_t expGen, uint32_t narMask,
                                  bool& prevWasToma, bool& prevWin) -> cudaGraphExec_t {
          cudaGraph_t outer = nullptr;
          CK(cudaGraphCreate(&outer, 0));
          cudaGraphNode_t prev = nullptr;
          if (emitGenChk && expGen > 0ull && narMask != 0u) {
            cudaGraph_t chkG = nullptr;
            CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
            swi768::checkGenId(expGen, STREAM);
            CK(cudaStreamEndCapture(STREAM, &chkG));
            cudaGraphNode_t chkNode = nullptr;
            CK(cudaGraphAddChildGraphNode(&chkNode, outer, nullptr, 0, chkG));
            CK(cudaGraphDestroy(chkG));
            prev = chkNode;
          }
          std::vector<cudaGraphConditionalHandle> hs(nodes.size());
          std::vector<cudaGraph_t> bodies(nodes.size());
          for (auto& h : hs) CK(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault));
          for (size_t i = 0; i < nodes.size(); ++i) {
            cudaGraphNodeParams np{};
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = hs[i];
            np.conditional.type = cudaGraphCondTypeWhile;
            np.conditional.size = 1;
            cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
            CK(cudaGraphAddNode(&node, outer, prev ? &prev : nullptr, nullptr, prev ? 1 : 0, &np));
#else
            CK(cudaGraphAddNode(&node, outer, prev ? &prev : nullptr, prev ? 1 : 0, &np));
#endif
            bodies[i] = np.conditional.phGraph_out[0]; prev = node;
          }
          for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& nd = nodes[i];
            lfmath::DIFF_LATE_1A = nd.late; lfmath::DTRIM_LATE = nd.fine; lfmath::DIFF_QKVG8_WIN = nd.win;
            if (nd.win != prevWin) DT_LN_PLAN = DtLnPlan{};
            prevWin = nd.win;
            if (prevWasToma && !nd.toma) primeFullAct16();
            swi768::ctx().stepMode = (nd.narrow && narMask != 0u) ? swi768::STEP_NARROW : swi768::STEP_FULL;
            swi768::ctx().expectedGen = expGen;
            swi768::ctx().narrowMask = narMask;
            swi768::ctx().checkGenNow = false;
            captureBody(bodies[i], hs[i], nd.stopAt, nd.bodySteps, nd.toma, nd.atoma);
            prevWasToma = nd.toma;
          }
          lfmath::DIFF_LATE_1A = false; lfmath::DTRIM_LATE = false; lfmath::DIFF_QKVG8_WIN = false; TOMA_ACTIVE = false; ATOM_TOMA_ACTIVE = false;
          swi768::ctx().stepMode = swi768::STEP_FULL; swi768::ctx().checkGenNow = false;
          cudaGraphExec_t exec = nullptr;
          CK(cudaGraphInstantiate(&exec, outer, 0));
          CK(cudaGraphDestroy(outer));
          return exec;
        };
        auto runEagerCalStep = [&](int calS) -> uint64_t {
          static const bool stepFuse = !(getenv("AF3_STEP_FUSE") && !atoi(getenv("AF3_STEP_FUSE")));
          static const bool diffBndOn = !(getenv("AF3_DIFF_BND") && !atoi(getenv("AF3_DIFF_BND")));
          static const bool bridgeOn = !(getenv("AF3_CENTROID_BRIDGE") && !atoi(getenv("AF3_CENTROID_BRIDGE")));
          const Gather q2t = gatherOf("batch.queriesToTokenAtoms");
          const bool fuseStep = stepFuse && !splitTokens() && !STAGES && noiseParams != nullptr &&
                                !M.has("oracle.stages.stages.decoder.update") &&
                                !M.has("oracle.stages.stages.encoder.tokenAct") &&
                                !M.has("oracle.stages.stages.transformer.out") &&
                                (size_t)q2t.count == atoms;
          const float* predMask = fuseStep ? Fdev("batch.predDenseAtomMask") : nullptr;
          float* dnScaled = fuseStep ? scratch<float>("dn.scaled", (size_t)ns * atoms * 3) : nullptr;
          const unsigned ctasPerSample = std::max<unsigned>(1u, (unsigned)((atoms + 127) / 128));
          float4* dPartial = (fuseStep && diffBndOn) ? scratch<float4>("sample.partial", (size_t)ns * ctasPerSample) : nullptr;
          const float4* bridgePartial = (bridgeOn && fuseStep && diffBndOn) ? dPartial : nullptr;
          const size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
          const unsigned augPerSample = (unsigned)((atoms + 255) / 256);
          const unsigned augBlocks = augPerSample * (unsigned)ns;
          const unsigned preBlocks = (unsigned)((mx4 + 255) / 256);
          const bool calToma = isToma(calS);
          const bool calAtoma = isAtomToma(calS);
          const bool packedTomaG = dfOpt->preG && dfOpt->preTomaSteps > 0;
          const bool useTomaRow = packedTomaG && calToma;
          const unsigned long long stepOffN = dfOpt->preG ? (packedTomaG ? (unsigned long long)dfOpt->preLdn : (unsigned long long)fn * dfOpt->preLdn) : 0ull;
          const unsigned long long stepOffR = dfOpt->preG ? (packedTomaG ? (unsigned long long)dfOpt->preLdr : (unsigned long long)fn * dfOpt->preLdr) : 0ull;
          const size_t dtBaseRow = (packedTomaG && !useTomaRow) ? dfOpt->preTomaBaseRow : 0u;
          const int dtBaseStep = (packedTomaG && !useTomaRow) ? dfOpt->preTomaSteps : 0;
          const int dtRowStride = packedTomaG ? (useTomaRow ? dfOpt->preTomaNm : dfOpt->n) : 0;
          const int preSlot = (dfOpt->preG && dfOpt->preWin) ? 0 : -1;
          DT_PRE_ON = dfOpt->usePre && dfOpt->preG;
          DT_LN_CAPTURE = false; DT_LN_BY_AGG = false; DT_LN_USED = DtLnPlan{}; DT_LN_PLAN = DtLnPlan{};
          DT_ACT16_WANT = false; DT_ACT16_F16_WANT = false;
          lfmath::DIFF_LATE_1A = isLate(calS);
          lfmath::DTRIM_LATE = (trimAt <= calS);
          lfmath::DIFF_QKVG8_WIN = isQkWin(calS);
          TOMA_ACTIVE = calToma && tomaReady;
          ATOM_TOMA_ACTIVE = calAtoma && atomTomaReady;
          if (swi768::dbgLevel() >= 2)
            fprintf(stderr, "[SWI768_PHASE] cal step=%d toma=%d atoma=%d fine=%d win=%d late=%d trimCut=%d trimAt=%d\n",
                    calS, calToma ? 1 : 0, calAtoma ? 1 : 0, lfmath::DTRIM_LATE ? 1 : 0,
                    lfmath::DIFF_QKVG8_WIN ? 1 : 0, lfmath::DIFF_LATE_1A ? 1 : 0, trimCut, trimAt);
          if (preSlot == 0) preGFill(*dfOpt, dLoopState, 0, 1, false, TOMA_ACTIVE);
          augmentAndPreCopyStepK<<<augBlocks + preBlocks, 256, 0, STREAM>>>(
              dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
              noiseParams, dLevels,
              reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
              reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
              stepOffN, stepOffR, dnScaled, predMask, bridgePartial, ctasPerSample, preSlot,
              dtBaseRow, dtBaseStep, dtRowStride);
          if (dTomaTrace) {
            tomaTraceStepK<<<1, 1, 0, STREAM>>>(dLoopState, 0, dTomaTrace, dTomaNm,
                traceModeId(), TOMA_ACTIVE ? dfOpt->toma.nm : dfOpt->n, steps);
          }
          DN_SCALED_GIVEN = dnScaled; DEC_RAW_UPD = false; DEC_FUSE_LN = DecFuseLnInfo{};
          swi768::ctx().stepMode = swi768::STEP_CALIBRATE;
          swi768::ctx().stepNum = calS;
          swi768::ctx().checkGenNow = false;
          const float* dRef = denoiseCore(*dfOpt, dNoisy, tHats[calS - 1]);
          DN_SCALED_GIVEN = nullptr;
          TOMA_ACTIVE = false;
          ATOM_TOMA_ACTIVE = false;
          lfmath::DIFF_QKVG8_WIN = false;
          const uint64_t newGen = swi768::currentGenId();
          swi768::ctx().stepMode = swi768::STEP_FULL;
          eulerCentroidStepK<false><<<ns, 1024, 0, STREAM>>>(
              dX, dNoisy, dRef, dMask, dC, nullptr, nullptr, nullptr, steps, atoms, stepTab[calS - 1].coef,
              cudaGraphConditionalHandle{});
          int nextState[4] = { calS, 0, 0, 0 };
          CK(cudaMemcpyAsync(dLoopState, nextState, sizeof(nextState), cudaMemcpyHostToDevice, STREAM));
          return newGen;
        };
        std::vector<int> eagerCals;
        for (int c : swiCals) if (c >= 2 && c <= steps) eagerCals.push_back(c);
        std::vector<cudaGraphExec_t> swiExecs;
        bool prevWasToma = isToma(1);
        bool prevWin = isQkWin(1);
        int segBeg = 2;
        size_t ecIdx = 0;
        while (segBeg <= steps) {
          const bool hasNextCal = (ecIdx < eagerCals.size());
          const int segEnd = hasNextCal ? (eagerCals[ecIdx] - 1) : steps;
          if (segBeg <= segEnd) {
            std::vector<SwiRun> runs;
            for (int s = segBeg; s <= segEnd; ++s) {
              const bool tm = isToma(s);
              const bool at = isAtomToma(s);
              const bool nr = (s > swiStart && s <= swiEnd && curSwiGen > 0ull && curSwiMask != 0u);
              const bool fnS = (s >= trimAt);
              const bool lt = (wantSplit && s >= c2) || (lateEligible && cutStep <= 2);
              const bool wn = isQkWin(s);
              if (runs.empty() || runs.back().toma != tm || runs.back().atoma != at || runs.back().narrow != nr ||
                  runs.back().fine != fnS || runs.back().late != lt || runs.back().win != wn)
                runs.push_back({ s, s, tm, at, nr, fnS, lt, wn });
              else
                runs.back().sEnd = s;
            }
            if (swi768::dbgLevel() >= 2) {
              for (const auto& r : runs)
                fprintf(stderr, "[SWI768_PHASE] run steps=%d..%d toma=%d atoma=%d narrow=%d mask=0x%x fine=%d win=%d late=%d\n",
                        r.sBeg, r.sEnd, r.toma ? 1 : 0, r.atoma ? 1 : 0, r.narrow ? 1 : 0,
                        r.narrow ? curSwiMask : 0u, r.fine ? 1 : 0, r.win ? 1 : 0, r.late ? 1 : 0);
            }
            const int span0 = runs[0].sEnd - runs[0].sBeg + 1;
            const bool splitHead = (segBeg == 2 && runs.size() == 1 && unroll > 1 && span0 >= 3 * unroll);
            if (splitHead) {
              const auto& r = runs[0];
              static const int maxREnv = getenv("AF3_TOMA_HEAD_MAXR") ? atoi(getenv("AF3_TOMA_HEAD_MAXR")) : -1;
              const size_t maxR = (maxREnv >= 0) ? (size_t)maxREnv : 7040u;
              const size_t tomaRows = (size_t)std::max(5, ns) * (size_t)dfOpt->n;
              const bool finishToma = (r.toma || r.atoma) && !r.narrow && span0 <= 36 && tomaRows <= maxR;
              const int headN = finishToma ? span0 : (span0 % unroll + 2 * unroll);
              cudaGraphExec_t headExec = buildJoinedSwi({ { r.sBeg + headN - 1, 1, r.toma, r.atoma, r.narrow, r.fine, r.late, r.win } },
                                                        r.narrow, curSwiGen, curSwiMask, prevWasToma, prevWin);
              CK(cudaGraphLaunch(headExec, STREAM));
              swiExecs.push_back(headExec);
              if (!finishToma) {
                cudaGraphExec_t mainExec = buildJoinedSwi({ { r.sEnd, unroll, r.toma, r.atoma, r.narrow, r.fine, r.late, r.win } },
                                                          false, curSwiGen, curSwiMask, prevWasToma, prevWin);
                CK(cudaGraphLaunch(mainExec, STREAM));
                swiExecs.push_back(mainExec);
              }
            } else {
              std::vector<SwiNode> nodes;
              for (const auto& r : runs) {
                const int len = r.sEnd - r.sBeg + 1;
                if (unroll > 1 && len >= unroll) {
                  const int pre1 = len % unroll;
                  if (pre1 > 0) nodes.push_back({ r.sBeg + pre1 - 1, 1, r.toma, r.atoma, r.narrow, r.fine, r.late, r.win });
                  nodes.push_back({ r.sEnd, unroll, r.toma, r.atoma, r.narrow, r.fine, r.late, r.win });
                } else {
                  nodes.push_back({ r.sEnd, 1, r.toma, r.atoma, r.narrow, r.fine, r.late, r.win });
                }
              }
              cudaGraphExec_t segExec = buildJoinedSwi(nodes, !nodes.empty() && nodes[0].narrow, curSwiGen, curSwiMask, prevWasToma, prevWin);
              CK(cudaGraphLaunch(segExec, STREAM));
              swiExecs.push_back(segExec);
            }
          }
          if (hasNextCal) {
            const int calS = eagerCals[ecIdx++];
            curSwiGen = runEagerCalStep(calS);
            curSwiMask = swi768::currentNarrowMask();
            prevWasToma = isToma(calS);
            prevWin = isQkWin(calS);
            segBeg = calS + 1;
          } else {
            break;
          }
        }
        swi768::finishFoldAsync(STREAM);
        std::vector<float> positions = download(dX, all3);
        dumpTomaTrace(1, unroll);
        if (!swiExecs.empty()) {
          dfOpt->graph = swiExecs.back();
          swiExecs.pop_back();
          dfOpt->extraGraphs = std::move(swiExecs);
        }
        dfOpt->graphInput = nullptr;
        swi768::ctx().stepMode = swi768::STEP_FULL;
        swi768::ctx().checkGenNow = false;
        const uint32_t gerr = swi768::checkFoldErr();
        if (gerr != 0u) {
          fprintf(stderr, "AF3_SWI768: generation-ID / Cholesky-pivot check failed (%u errors, pivErr=%u)\n", gerr, swi768::lastFoldPivErr());
          lfExit(1);
        }
        return positions;
      }
      // Multi-phase joined WHILE graph for ToMA (explicit tomaActive per phase, zero mid-run stall):
      // Splits [2..steps] at the sorted union of active boundaries {tomaCut, trimCut, cutStep} so
      // nondefault AF3_TOMA_SIGMA values overlapping DIFF_LATE_1A or trimCut match eager step-for-step.
      // Default AF3_TOMA_SIGMA=256 (tomaCut=37): step 1 eager; for workloads up to AF3_TOMA_HEAD_MAXR (default rows <= 7040),
      // finish steps 2..36 in the one-step prefix head while the host captures the remaining phases (#839).
      if ((tomaReady && tomaCut > 1) || (atomTomaReady && atomTomaCut > 1) || qkWinOn) {
        const int c0 = (tomaReady && tomaCut > 1) ? std::min(tomaCut, steps + 1) : 1;
        const int cAtom = (atomTomaReady && atomTomaCut > 1) ? std::min(atomTomaCut, steps + 1) : 1;
        const int c2 = wantSplit ? cutStep : (steps + 1);
        const int c1Raw = (trimCut < c2) ? (c2 - (c2 - trimCut) / unroll * unroll) : c2;
        const int c1 = (c1Raw < c2 && c1Raw > 1) ? c1Raw : ((trimCut > 1 && trimCut <= steps) ? trimCut : (steps + 1));
        struct TPh { int stopAt, bodySteps; bool toma, atoma, late, fine, win; };
        std::vector<TPh> ph;
        auto pushSpan = [&](int start, int end, bool toma, bool atoma, bool late, bool fine, bool win) {
          if (start > end) return;
          const int len = end - start + 1;
          if (unroll > 1 && len >= unroll) {
            const int rem = len % unroll;
            if (rem > 0) ph.push_back({ start + rem - 1, 1, toma, atoma, late, fine, win });
            ph.push_back({ end, unroll, toma, atoma, late, fine, win });
          } else {
            ph.push_back({ end, 1, toma, atoma, late, fine, win });
          }
        };
        std::vector<int> cuts;
        auto addCut = [&](int c) { if (c > 2 && c <= steps) cuts.push_back(c); };
        addCut(c0); addCut(cAtom); addCut(c1); addCut(c2);
        if (qkWinOn) { addCut(qkWinA); addCut(qkWinB); }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        cuts.push_back(steps + 1);

        cudaGraphExec_t headExec = nullptr;
        int st = 2;
        for (size_t ci = 0; ci < cuts.size(); ++ci) {
          const int en = cuts[ci] - 1;
          if (st > en) { st = cuts[ci]; continue; }
          const bool phToma = (c0 > 1) && (st < c0);
          const bool phAtoma = (cAtom > 1) && (st < cAtom);
          const bool phLate = wantSplit ? (st >= cutStep) : (lateEligible && cutStep <= 2);
          const bool phFine = (c1 <= steps) ? (st >= c1) : (trimCut <= steps);
          const bool phWin = isQkWin(st);
          if (ci == 0 && unroll > 1 && (en - st + 1) >= 3 * unroll) {
            const int spanLen = en - st + 1;
            // (#839, Danial Gharaie) Finish a short ToMA prefix in the 1-step head while the host captures
            // the unmerged tail, saving one 4-step graph capture; gated by workload rows so long lengths keep
            // the 4-step unrolled ToMA loop (AF3_TOMA_HEAD_MAXR=0 disables, default 7040 for both precisions).
            static const int maxREnv = getenv("AF3_TOMA_HEAD_MAXR") ? atoi(getenv("AF3_TOMA_HEAD_MAXR")) : -1;
            const size_t maxR = (maxREnv >= 0) ? (size_t)maxREnv : 7040u;
            const size_t tomaRows = (size_t)std::max(5, ns) * (size_t)dfOpt->n;
            const bool finishToma = ((phToma && cuts[ci] == c0) || (!phToma && phAtoma && cuts[ci] == cAtom)) &&
                                    cuts[ci] <= steps && spanLen <= 36 && tomaRows <= maxR;
            // (#1114: with the Q / K window a short job runs its whole first phase in the one-step head: 12 steps are over before the
            //  host has captured the phases behind it. H100 SXM, diffusion: -2.9 ms at 200 tokens, +.6 to 1.6 at 400-1,400 where the
            //  extra loop turn a step costs more, so up to 1,500 rows (300 tokens x 5 samples). AF3_QKVG8_WIN_HEAD=0 / 1 forces it)
            static const int winHeadEnv = getenv("AF3_QKVG8_WIN_HEAD") ? atoi(getenv("AF3_QKVG8_WIN_HEAD")) : -1;
            const bool winHeadOn = winHeadEnv >= 0 ? winHeadEnv != 0 : tomaRows <= 1500;
            const bool finishFirst = finishToma || (winHeadOn && qkWinOn && cuts[ci] <= steps);
            const int headN = finishFirst ? spanLen : (spanLen % unroll + 2 * unroll);
            lfmath::DIFF_LATE_1A = phLate; lfmath::DTRIM_LATE = phFine; lfmath::DIFF_QKVG8_WIN = phWin;
            headExec = buildLoop(st - 1 + headN, 1, phToma, phAtoma);
            CK(cudaGraphLaunch(headExec, STREAM));
            if (!finishFirst) ph.push_back({ en, unroll, phToma, phAtoma, phLate, phFine, phWin });
          } else {
            pushSpan(st, en, phToma, phAtoma, phLate, phFine, phWin);
          }
          st = cuts[ci];
        }
        if (atom_toma::traceOn()) {
          fprintf(stderr, "[ATOM_TOMA_PHASES] captures=%d (head=%d outer=%zu) align4=%d preG=%d noRes=%d:",
                  (headExec ? 1 : 0) + (int)ph.size(), headExec ? 1 : 0, ph.size(),
                  atom_toma::align4() ? 1 : 0, dfOpt->preG ? 1 : 0, M.flag("diffusion.transformer.noResidual") ? 1 : 0);
          for (const auto& p : ph) {
            fprintf(stderr, " [stop=%d b=%d t=%d a=%d l=%d f=%d]",
                    p.stopAt, p.bodySteps, p.toma ? 1 : 0, p.atoma ? 1 : 0, p.late ? 1 : 0, p.fine ? 1 : 0);
          }
          fprintf(stderr, "\n");
        }
        cudaGraph_t outer = nullptr;
        CK(cudaGraphCreate(&outer, 0));
        std::vector<cudaGraphConditionalHandle> hs(ph.size());
        std::vector<cudaGraph_t> bodies(ph.size());
        for (auto& h : hs) CK(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault));
        cudaGraphNode_t prev = nullptr;
        for (size_t i = 0; i < ph.size(); ++i) {
          cudaGraphNodeParams np{};
          np.type = cudaGraphNodeTypeConditional;
          np.conditional.handle = hs[i];
          np.conditional.type = cudaGraphCondTypeWhile;
          np.conditional.size = 1;
          cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
          CK(cudaGraphAddNode(&node, outer, i ? &prev : nullptr, nullptr, i ? 1 : 0, &np));
#else
          CK(cudaGraphAddNode(&node, outer, i ? &prev : nullptr, i ? 1 : 0, &np));
#endif
          bodies[i] = np.conditional.phGraph_out[0]; prev = node;
        }
        bool prevWasToma = (c0 > 1), prevWin = isQkWin(2);
        for (size_t i = 0; i < ph.size(); ++i) {
          lfmath::DIFF_LATE_1A = ph[i].late;
          lfmath::DTRIM_LATE = ph[i].fine;
          lfmath::DIFF_QKVG8_WIN = ph[i].win;
          if (ph[i].win != prevWin) DT_LN_PLAN = DtLnPlan{};       // (the plan's block-0 row is of the other mode)
          prevWin = ph[i].win;
          if (prevWasToma && !ph[i].toma) {
            // Transitioning from merged Phase 1 to full-resolution Phase 2: prime full-n act16 eligibility and reset block-0 LN plan.
            DT_LN_PLAN = DtLnPlan{}; DT_LN_USED = DtLnPlan{}; DT_LN_BY_AGG = false;
            const int Cdt = (int)M.meta("diffusion.transformer.channels");
            const int ldnDt = TCACHE.nblocks * 4 * Cdt, ldrDt = TCACHE.nblocks * 2 * Cdt;
            const bool noResDt = M.flag("diffusion.transformer.noResidual");
            DT_DEFER_LAST = DIFF_HALF && !splitTokens() && Cdt == 768 && dec16On();
            DT_ACT16_WANT = actBf16Eligible(dfOpt->n, ns * dfOpt->n, Cdt, ldrDt, ldnDt, false, noResDt);
            DT_ACT16_F16_WANT = DT_ACT16_WANT && TCACHE.nblocks <= 24 && actF16Eligible(dfOpt->n, ns * dfOpt->n, Cdt, ldrDt, ldnDt, false, noResDt);
            DT_DEFER_LAST = false;
          }
          captureBody(bodies[i], hs[i], ph[i].stopAt, ph[i].bodySteps, ph[i].toma, ph[i].atoma);
          prevWasToma = ph[i].toma;
        }
        lfmath::DIFF_LATE_1A = false; lfmath::DTRIM_LATE = false; lfmath::DIFF_QKVG8_WIN = false; TOMA_ACTIVE = false; ATOM_TOMA_ACTIVE = false;
        cudaGraphExec_t exec = nullptr;
        CK(cudaGraphInstantiate(&exec, outer, 0));
        CK(cudaGraphDestroy(outer));
        dfOpt->graph = exec; dfOpt->graphInput = nullptr;
        CK(cudaGraphLaunch(exec, STREAM));
        std::vector<float> positions = download(dX, all3);
        dumpTomaTrace(1, unroll);
        if (headExec) CK(cudaGraphExecDestroy(headExec));
        return positions;
      }
      // (#1131: one more phase boundary, at trimCut. Every phase is a WHILE node of one joined graph and a whole number of bodies;
      // the one-step head loop absorbs the first phase's remainder and hides the captures, as below)
      {
        const int c2 = wantSplit ? cutStep : steps + 1;
        const int c1 = c2 - (c2 - trimCut) / unroll * unroll;                      // (at or just after trimCut, whole bodies to c2)
        const int headN = (c1 - 2) % unroll + 4 * unroll;
        if (trimCut < c2 && c1 < c2 && (steps + 1 - c2) % unroll == 0 && c1 - 2 >= headN + unroll) {
          lfmath::DIFF_LATE_1A = lateEligible && cutStep <= 2; lfmath::DTRIM_LATE = false;
          cudaGraphExec_t headExec = buildLoop(1 + headN, 1);
          CK(cudaGraphLaunch(headExec, STREAM));
          struct Ph { int stopAt; bool late, fine; };
          std::vector<Ph> ph = { { c1 - 1, false, false }, { c2 - 1, false, true } };
          if (c2 <= steps) ph.push_back({ steps, true, true });
          cudaGraph_t outer = nullptr;
          CK(cudaGraphCreate(&outer, 0));
          std::vector<cudaGraphConditionalHandle> hs(ph.size());
          std::vector<cudaGraph_t> bodies(ph.size());
          for (auto& h : hs) CK(cudaGraphConditionalHandleCreate(&h, outer, 1, cudaGraphCondAssignDefault));
          cudaGraphNode_t prev = nullptr;
          for (size_t i = 0; i < ph.size(); ++i) {
            cudaGraphNodeParams np{};
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = hs[i];
            np.conditional.type = cudaGraphCondTypeWhile;
            np.conditional.size = 1;
            cudaGraphNode_t node = nullptr;
#if CUDART_VERSION >= 13000
            CK(cudaGraphAddNode(&node, outer, i ? &prev : nullptr, nullptr, i ? 1 : 0, &np));
#else
            CK(cudaGraphAddNode(&node, outer, i ? &prev : nullptr, i ? 1 : 0, &np));
#endif
            bodies[i] = np.conditional.phGraph_out[0]; prev = node;
          }
          for (size_t i = 0; i < ph.size(); ++i) {
            lfmath::DIFF_LATE_1A = ph[i].late || (lateEligible && cutStep <= 2); lfmath::DTRIM_LATE = ph[i].fine;
            captureBody(bodies[i], hs[i], ph[i].stopAt, unroll);
          }
          lfmath::DIFF_LATE_1A = false; lfmath::DTRIM_LATE = false;
          cudaGraphExec_t exec = nullptr;
          CK(cudaGraphInstantiate(&exec, outer, 0));
          CK(cudaGraphDestroy(outer));
          dfOpt->graph = exec; dfOpt->graphInput = nullptr;
          CK(cudaGraphLaunch(exec, STREAM));
          std::vector<float> positions = download(dX, all3);
          CK(cudaGraphExecDestroy(headExec));
          return positions;
        }
        lfmath::DTRIM_LATE = trimCut <= steps;                                     // (no room for the phases: the finer rounding throughout)
      }
      if (!wantSplit) {
        lfmath::DIFF_LATE_1A = (lateEligible && cutStep <= 2);
        cudaGraphExec_t headExec = nullptr;
        if (headSteps) { headExec = buildLoop(1 + headSteps, 1); CK(cudaGraphLaunch(headExec, STREAM)); }
        dfOpt->graph = buildLoop(steps, unroll);
        dfOpt->graphInput = nullptr;
        CK(cudaGraphLaunch(dfOpt->graph, STREAM));
        lfmath::DIFF_LATE_1A = false;
        std::vector<float> positions = download(dX, all3);
        // (freed here, with the stream idle: destroying it at the next fold's build made the host wait for the stream to drain)
        if (headExec) CK(cudaGraphExecDestroy(headExec));
        return positions;
      }
      // Two-phase captured loop: Phase 0 (steps 2..cutStep-1, sigma >= lateSigma) then Phase 1 (steps cutStep..steps, sigma < lateSigma).
      // Every body is whole-body aligned (never stops mid-body, never launches a 0-step WHILE).
      const int p0End = cutStep - 1;
      const int p0N = p0End - 1;       // >= 1
      const int p1N = steps - p0End;   // >= 1
      const int p1Rem = (unroll > 1 && p1N >= unroll) ? (p1N % unroll) : p1N;
      const int p1Main = p1N - p1Rem;
      static const bool join2On = !(getenv("AF3_LOOP_JOIN2") && !atoi(getenv("AF3_LOOP_JOIN2")));
      static const int join2HeadExtra = getenv("AF3_LOOP_JOIN2_HEAD") ? std::clamp(atoi(getenv("AF3_LOOP_JOIN2_HEAD")), 0, 4) : 0;
      if (join2On && p1Rem == 0 && p1Main > 0) {
        cudaGraphExec_t p0HeadExec = nullptr;
        int p0BodySteps = 1;
        const int headMult = 2 + join2HeadExtra;
        if (unroll > 1 && p0N >= (headMult + 1) * unroll) {
          const int p0Head = p0N % unroll + headMult * unroll;
          lfmath::DIFF_LATE_1A = false;
          p0HeadExec = buildLoop(1 + p0Head, 1);
          CK(cudaGraphLaunch(p0HeadExec, STREAM));
          p0BodySteps = unroll;
        }
        dfOpt->graph = buildJoinedLoop(p0End, p0BodySteps, steps, unroll);
        dfOpt->graphInput = nullptr;
        CK(cudaGraphLaunch(dfOpt->graph, STREAM));
        std::vector<float> positions = download(dX, all3);
        if (p0HeadExec) CK(cudaGraphExecDestroy(p0HeadExec));
        return positions;
      }
      cudaGraphExec_t p0HeadExec = nullptr, p0MainExec = nullptr, p1HeadExec = nullptr, p1MainExec = nullptr;
      lfmath::DIFF_LATE_1A = false;
      if (unroll > 1 && p0N >= 3 * unroll) {
        const int p0Head = p0N % unroll + 2 * unroll;
        p0HeadExec = buildLoop(1 + p0Head, 1);
        CK(cudaGraphLaunch(p0HeadExec, STREAM));
        p0MainExec = buildLoop(p0End, unroll);
        CK(cudaGraphLaunch(p0MainExec, STREAM));
      } else {
        p0MainExec = buildLoop(p0End, 1);
        CK(cudaGraphLaunch(p0MainExec, STREAM));
      }
      lfmath::DIFF_LATE_1A = true;
      if (p1Rem > 0) {
        p1HeadExec = buildLoop(p0End + p1Rem, 1);
        CK(cudaGraphLaunch(p1HeadExec, STREAM));
      }
      if (p1Main > 0) {
        p1MainExec = buildLoop(steps, unroll);
        CK(cudaGraphLaunch(p1MainExec, STREAM));
      }
      lfmath::DIFF_LATE_1A = false;
      dfOpt->graph = p1MainExec ? p1MainExec : p1HeadExec;
      dfOpt->graphInput = nullptr;
      std::vector<float> positions = download(dX, all3);
      if (p0HeadExec) CK(cudaGraphExecDestroy(p0HeadExec));
      if (p0MainExec) CK(cudaGraphExecDestroy(p0MainExec));
      if (p1MainExec && p1HeadExec) CK(cudaGraphExecDestroy(p1HeadExec));
      return positions;
    }
    // Fallback if precompute did not fit: finish step 1 and run steps 2..steps via normal loop.
    eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, stepTab[0].coef, all3);
    for (int step = 2; step <= steps; ++step) {
      lfmath::DIFF_LATE_1A = isLate(step);
      lfmath::DTRIM_LATE = step >= trimCut;
      lfmath::DIFF_QKVG8_WIN = isQkWin(step);
      TOMA_ACTIVE = isToma(step);
      ATOM_TOMA_ACTIVE = isAtomToma(step);
      setEagerSwiMode(step);
      if (dTomaTrace) tomaTraceStepK<<<1, 1, 0, STREAM>>>(nullptr, step - 1, dTomaTrace, dTomaNm, traceModeId(), TOMA_ACTIVE ? dfOpt->toma.nm : dfOpt->n, steps);
      centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12, dSeeds, ns, (uint32_t)step, stepTab[step - 1].injected, atoms);
      const float* d = denoiseFn(dNoisy, tHats[step - 1], dLevels + step - 1);
      TOMA_ACTIVE = false;
      ATOM_TOMA_ACTIVE = false;
      eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, stepTab[step - 1].coef, all3);
    }
    std::vector<float> positions = download(dX, all3);
    dumpTomaTrace(0, 1);
    finishSwi768();
    return positions;
  }
#endif
  for (int step = 1; step <= steps; ++step) {
    lfmath::DIFF_LATE_1A = isLate(step);
    lfmath::DTRIM_LATE = step >= trimCut;
    lfmath::DIFF_QKVG8_WIN = isQkWin(step);
    TOMA_ACTIVE = isToma(step);
    ATOM_TOMA_ACTIVE = isAtomToma(step);
    setEagerSwiMode(step);
    if (dTomaTrace) tomaTraceStepK<<<1, 1, 0, STREAM>>>(nullptr, step - 1, dTomaTrace, dTomaNm, traceModeId(), TOMA_ACTIVE ? dfOpt->toma.nm : (dfOpt ? dfOpt->n : 0), steps);
    double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
    // Zero nominal churn stays zero after tHat is rounded to float32.
    double injected = (level > gammaMin && gamma0 != 0)
        ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
    centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12, dSeeds, ns, (uint32_t)step, (float)injected, atoms);
    const float* d = denoiseFn(dNoisy, (float)tHat, dLevels + step - 1);
    TOMA_ACTIVE = false;
    ATOM_TOMA_ACTIVE = false;
    if (step == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (!opt.motifSlots.empty() && tHat > opt.motifUntil) d = inpaintMotif(d, opt, atoms);
    if (FRAME_HOOK) FRAME_HOOK(d, step, steps);
    // (boltz2: the noisy copy rigid-aligned onto the answer, each sample, before the step - rigid.cuh)
    if (realign) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
    const double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
    // the multistep weight w = 1 / (2 rho), rho the previous gap between evaluated levels over this step's, both in
    // log sigma; the first step, and any whose levels do not fall, is the plain exponential step (w 0)
    double w = 0;
    if (opt.multistep && step > 1 && tHat < opt.multistepBelow) {
      const double h = std::log(tHat / level), hPrev = std::log(tHats[step - 2] / tHat);
      // (so is any whose w would reach 1: churn makes it 5 at 200 steps, which diverges, and a last step to 0 infinite)
      if (h > 0 && h < 2 * hPrev) w = h / (2 * hPrev);
    }
    if (opt.multistep)
      multistepK<<<blocks(atoms * ns), 256, 0, STREAM>>>(dX, dNoisy, d, dPrev, dMask, dC,
                                                          dRot + (size_t)(step - 1) * ns * 12, (float)coef, (float)w,
                                                          atoms, atoms * ns);
    else
      eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, (float)coef, all3);
  }
  std::vector<float> positions = download(dX, all3);
  dumpTomaTrace(0, 1);
  finishSwi768();
  return positions;
}


// The PDB: through the exporter's template.pdb when there is one (the page's own records, the
// slot in the x column), else one residue per token named here. `bfactors` per atom slot.
inline LF_TLS std::string DATA_DIR;
// how far a template record's slot (its x column) runs past the column's 8 characters: past 99,999 - 4,167 tokens at
// 24 slots a token - the slot is wider and pushes the rest of the record right, so its tail is read that far along
inline size_t templateSpill(const std::string& line) {
  size_t at = 30; while (at < line.size() && line[at] == ' ') ++at;
  while (at < line.size() && (isdigit((unsigned char)line[at]) || line[at] == '.')) ++at;
  return at > 38 ? at - 38 : 0;
}
// Cached template.pdb parsed once per fold (keyed by PDB_TPL_GEN + DATA_DIR) so multi-sample folds
// do not reopen/reparse template.pdb 6 times per fold. Must be built on main thread before parallel writers.
inline LF_TLS int PDB_TPL_GEN = 0;
struct PdbTemplateLine {
  bool isAtom = false;
  size_t slot = 0;
  std::string pre, suf;
};
struct PdbTemplate {
  bool has = false;
  std::vector<PdbTemplateLine> lines;
  std::vector<size_t> order;
};
inline const PdbTemplate& pdbTemplate() {
  static LF_TLS PdbTemplate cached;
  static LF_TLS int gen = -1;
  static LF_TLS std::string dir;
  if (gen == PDB_TPL_GEN && dir == DATA_DIR) return cached;
  cached = PdbTemplate{};
  std::ifstream tf(DATA_DIR + "/template.pdb");
  if (tf) {
    cached.has = true;
    std::string line;
    while (std::getline(tf, line)) {
      if (line.size() >= 66 && (!line.compare(0, 4, "ATOM") || !line.compare(0, 6, "HETATM"))) {
        const size_t spill = templateSpill(line);
        size_t slot = (size_t)std::lround(std::stod(line.substr(30, 8 + spill)));
        cached.order.push_back(slot);
        PdbTemplateLine tl;
        tl.isAtom = true;
        tl.slot = slot;
        tl.pre = line.substr(0, 30);
        if (line.size() > 66 + spill) tl.suf = line.substr(66 + spill);
        tl.suf += '\n';
        cached.lines.push_back(std::move(tl));
      } else {
        PdbTemplateLine tl;
        tl.pre = std::move(line);
        tl.pre += '\n';
        cached.lines.push_back(std::move(tl));
      }
    }
  }
  gen = PDB_TPL_GEN;
  dir = DATA_DIR;
  return cached;
}

// The mmCIF writer's atom lines as a template, as PdbTemplate is the PDB's: of a fold's samples' structures only three
// coordinates and a B-factor on each _atom_site line differ, and the block's name. cpp/structure.h's writeCif prints
// a line with one fprintf an atom and its temporaries (14 ms at 1,400 tokens, and the last sample's is on the fold's
// clock), so a structure it has written for this fold (af3.cu's foldCifTemplate: one of placeholder numbers, into
// memory, while the diffusion runs) is cut at those numbers - every other byte of every line, the tables before and
// the links after are kept as it wrote them - and the fold's samples are formatted from that, their lines by ranges
// on a few threads. The numbers go through the same "%.3f" / "%.2f", so a templated file is the bytes writeCif would
// have written. A file that does not cut cleanly (a writer that changed): no template, and writeCif writes every
// sample as before. AF3_CIF_VERIFY=1: each templated file is also written by writeCif and compared.
struct CifTemplateLine { std::string pre, suf; size_t slot = 0; };
struct CifTemplate {
  bool ok = false, withB = false;
  std::string head, tail;                 // after the block's two name lines; after the last atom line
  std::vector<CifTemplateLine> lines;
  std::vector<size_t> order;              // the records' slots, as writeCif returned them
};
// (the block's name lines, as writeCif makes them of the path)
inline std::string cifNameLines(const std::string& path) {
  std::string name = path.substr(path.find_last_of('/') + 1);
  name = name.substr(0, name.find_last_of('.'));
  for (char& c : name) if (c <= ' ' || c > '~') c = '_';
  return "data_" + name + "\n#\n_entry.id '" + name + "'\n";
}
// (an atom line's numbers, "%.3f %.3f %.3f 1.00[ %.2f]" as writeCif prints them, into b - 160 bytes hold any. A finite
// number through std::to_chars, whose fixed precision is defined as printf's conversion and is several times faster
// (the PAE's text relies on the same); any other through snprintf itself)
// (fable #705: `parts` 1 = the coordinates and occupancy alone, 2 = the B-factor's " %.2f" alone, 3 = the line's numbers.
// 1 then 2 are 3's bytes: the same puts in the same order)
inline int cifNumbers(char* b, size_t cap, const float* x, size_t slot, const float* bfactors, int parts = 3) {
  char* p = b; char* const end = b + cap;
  auto put = [&](float v, int precision) {
    if (std::isfinite(v)) {
      const auto r = std::to_chars(p, end, v, std::chars_format::fixed, precision);
      if (r.ec == std::errc()) { p = r.ptr; return; }
    }
    const int k = snprintf(p, (size_t)(end - p), precision == 3 ? "%.3f" : "%.2f", v);
    p += std::max(0, std::min(k, (int)(end - p) - 1));
  };
  auto text = [&](const char* t, size_t len) { if ((size_t)(end - p) > len) { memcpy(p, t, len); p += len; } };
  if (parts & 1) { put(x[slot * 3], 3); text(" ", 1); put(x[slot * 3 + 1], 3); text(" ", 1); put(x[slot * 3 + 2], 3); text(" 1.00", 5); }
  if ((parts & 2) && bfactors) { text(" ", 1); put(bfactors[slot], 2); }
  if (p < end) *p = 0;
  return (int)(p - b);
}
// path: a structure writeCif has just written from x and bfactors, its records in `order`
inline CifTemplate cifTemplateFrom(const std::string& path, const std::vector<float>& x, const float* bfactors,
                                   const std::vector<size_t>& order) {
  CifTemplate t;
  std::string text;
  {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return t;
    char buf[65536]; size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, got);
    fclose(f);
  }
  const std::string names = cifNameLines(path);
  if (order.empty() || text.compare(0, names.size(), names) != 0) return t;
  auto atomLine = [&](size_t p) { return !text.compare(p, 5, "ATOM ") || !text.compare(p, 7, "HETATM "); };
  size_t p = names.size();
  while (p < text.size() && !atomLine(p)) { size_t e = text.find('\n', p); if (e == std::string::npos) return t; p = e + 1; }
  const size_t first = p;
  t.lines.reserve(order.size());
  char num[160];
  for (size_t k = 0; k < order.size(); ++k) {
    if (p >= text.size() || !atomLine(p) || order[k] * 3 + 2 >= x.size()) return t;
    const size_t e = text.find('\n', p);
    if (e == std::string::npos) return t;
    const int nn = cifNumbers(num, sizeof num, x.data(), order[k], bfactors);
    if (nn <= 0 || (size_t)nn >= sizeof num) return t;
    // (the numbers once in THIS line, as whole fields)
    const char* l0 = text.data() + p; const char* l1 = text.data() + e;
    const char* hit = std::search(l0, l1, num, num + nn);
    if (hit == l1 || hit == l0 || hit[-1] != ' ' || hit[nn] != ' ' || std::search(hit + 1, l1, num, num + nn) != l1) return t;
    const size_t at = (size_t)(hit - text.data());
    CifTemplateLine l;
    l.pre.assign(text, p, at - p); l.suf.assign(text, at + nn, e + 1 - (at + nn)); l.slot = order[k];
    t.lines.push_back(std::move(l));
    p = e + 1;
  }
  if (p < text.size() && atomLine(p)) return t;            // (more records than the order holds)
  t.head.assign(text, names.size(), first - names.size());
  t.tail.assign(text, p, std::string::npos);
  t.withB = bfactors != nullptr;
  t.order = order;
  t.ok = true;
  return t;
}
inline void writeCifTemplated(const std::string& path, const CifTemplate& tpl, const std::vector<float>& x, const float* bfactors) {
  const size_t nl = tpl.lines.size();
  for (const auto& l : tpl.lines)
    if (l.slot * 3 + 2 >= x.size()) throw std::runtime_error("the structure to write has fewer coordinates than its atoms: " + path);
  const int parts = matrixjson::hostThreads(nl, 1024);
  std::vector<std::string> piece(parts);
  auto fmt = [&](int k) {
    const size_t l0 = nl * k / parts, l1 = nl * (k + 1) / parts;
    std::string& out = piece[k];
    out.reserve((l1 - l0) * 96);
    char num[160];
    for (size_t li = l0; li < l1; ++li) {
      const CifTemplateLine& l = tpl.lines[li];
      const int nn = cifNumbers(num, sizeof num, x.data(), l.slot, bfactors);
      out += l.pre; out.append(num, nn > 0 ? (size_t)nn : 0); out += l.suf;
    }
  };
  matrixjson::forRanges(parts, parts, [&](int k, int, int) { fmt(k); });
  FILE* f = fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
  const std::string names = cifNameLines(path);
  fwrite(names.data(), 1, names.size(), f);
  fwrite(tpl.head.data(), 1, tpl.head.size(), f);
  for (const auto& out : piece) fwrite(out.data(), 1, out.size(), f);
  fwrite(tpl.tail.data(), 1, tpl.tail.size(), f);
  fclose(f);
}
// (fable #705) writeCifTemplated in two steps, for a sample whose coordinates are known before its B-factors (the
// per-atom pLDDT waits for the confidence head; on the last sample that wait is on the fold's clock). cifPrerender: every
// atom line up to its B-factor - the template's text and the coordinates, 9/10 of the formatting - while the head runs.
// writeCifPrerendered: the B-factors and line ends put in, and the file written - the bytes writeCifTemplated writes
struct CifPrerender {
  bool ok = false;
  std::string text;               // the lines' first parts, one after another
  std::vector<size_t> end;        // where line i's part ends in text
};
inline CifPrerender cifPrerender(const CifTemplate& tpl, const std::vector<float>& x) {
  CifPrerender pre;
  const size_t nl = tpl.lines.size();
  for (const auto& l : tpl.lines) if (l.slot * 3 + 2 >= x.size()) return pre;      // (writeCifTemplated reports it)
  pre.text.reserve(nl * 72);
  pre.end.resize(nl);
  char num[160];
  for (size_t li = 0; li < nl; ++li) {
    const CifTemplateLine& l = tpl.lines[li];
    const int nn = cifNumbers(num, sizeof num, x.data(), l.slot, nullptr, 1);
    pre.text += l.pre; pre.text.append(num, nn > 0 ? (size_t)nn : 0);
    pre.end[li] = pre.text.size();
  }
  pre.ok = true;
  return pre;
}
inline void writeCifPrerendered(const std::string& path, const CifTemplate& tpl, const CifPrerender& pre, const float* bfactors) {
  const size_t nl = tpl.lines.size();
  std::string out;
  out.reserve(pre.text.size() + nl * 24);
  char num[160];
  size_t at = 0;
  for (size_t li = 0; li < nl; ++li) {
    const CifTemplateLine& l = tpl.lines[li];
    out.append(pre.text, at, pre.end[li] - at); at = pre.end[li];
    const int nn = cifNumbers(num, sizeof num, nullptr, l.slot, bfactors, 2);
    out.append(num, nn > 0 ? (size_t)nn : 0); out += l.suf;
  }
  FILE* f = fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
  const std::string names = cifNameLines(path);
  fwrite(names.data(), 1, names.size(), f);
  fwrite(tpl.head.data(), 1, tpl.head.size(), f);
  fwrite(out.data(), 1, out.size(), f);
  fwrite(tpl.tail.data(), 1, tpl.tail.size(), f);
  fclose(f);
}

// %<W>.<P>f of a float, byte for byte: v * 10^P is exact in double (24 + 10 bits), so rint's round-half-even is printf's
// rounding of the exact value; -0.000 keeps its sign. Out of range or not finite: snprintf. Returns the bytes written.
template <int W, int P>
inline int pdbFixed(char* o, float v) {
  constexpr int S = P == 3 ? 1000 : 100;
  static_assert(P == 2 || P == 3, "pdbFixed: two or three decimals");
  if (!(std::fabs(v) < 1e6f)) return snprintf(o, 56, "%*.*f", W, P, (double)v);
  const bool neg = std::signbit(v);
  uint32_t u = (uint32_t)std::nearbyint(std::fabs((double)v) * S);
  char t[16]; int k = 16;
  for (int i = 0; i < P; ++i) { t[--k] = (char)('0' + u % 10); u /= 10; }
  t[--k] = '.';
  do { t[--k] = (char)('0' + u % 10); u /= 10; } while (u);
  if (neg) t[--k] = '-';
  const int len = 16 - k, pad = len < W ? W - len : 0;
  for (int i = 0; i < pad; ++i) o[i] = ' ';
  memcpy(o + pad, t + k, len);
  return pad + len;
}

// Returns the dense slot of every ATOM/HETATM record, in file order.
inline std::vector<size_t> writePdb(const std::string& path, const std::vector<float>& x, const float* bfactors = nullptr) {
  const PdbTemplate& tpl = pdbTemplate();
  if (tpl.has) {
    FILE* f = openOut(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s: %s\n", path.c_str(), strerror(errno)); lfExit(1); }
    // (the lines formatted by ranges on a few threads and written in order - the same bytes: a sample's structure is on
    // the fold's clock, and snprintf was ~0.7 us an atom: pdbFixed. AF3_HOST_PAR=0: one thread)
    const size_t nl = tpl.lines.size();
    const int parts = matrixjson::hostThreads(nl, 2048);
    std::vector<std::string> piece(parts);
    auto fmt = [&](int k) {
      const size_t l0 = nl * k / parts, l1 = nl * (k + 1) / parts;
      std::string& out = piece[k];
      out.reserve((l1 - l0) * 82);
      char coords[256];     // (four fields of at most 56 bytes)
      for (size_t li = l0; li < l1; ++li) {
        const auto& tl = tpl.lines[li];
        if (tl.isAtom) {
          out += tl.pre;
          int nch = 0;
          for (int d = 0; d < 3; ++d) nch += pdbFixed<8, 3>(coords + nch, x[tl.slot * 3 + d]);
          memcpy(coords + nch, "  1.00", 6); nch += 6;
          nch += pdbFixed<6, 2>(coords + nch, bfactors ? bfactors[tl.slot] : 0.f);
          out.append(coords, (size_t)nch);
          out += tl.suf;
        } else {
          out += tl.pre;
        }
      }
    };
    matrixjson::forRanges(parts, parts, [&](int k, int, int) { fmt(k); });
    for (const auto& out : piece) fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    return tpl.order;
  }
  std::vector<size_t> order;
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* ELEM[] = {"X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
                               "P", "S", "Cl"};
  int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const int* aatype = M.i("batch.aatype"); const int* names = M.i("batch.refAtomNameChars");
  const int* elem = M.i("batch.refElement"); const float* mask = M.f("batch.predDenseAtomMask");
  const int* chain = M.i("batch.asymId"); const int* resIdx = M.i("batch.residueIndex");
  FILE* f = openOut(path, "w");
  if (!f) { fprintf(stderr, "cannot write %s: %s\n", path.c_str(), strerror(errno)); lfExit(1); }
  int serial = 1;
  // (PDB's fields: a serial of five digits and a chain of one letter - past 99,999 atoms the serial wraps, as the
  // chain letter already does past 26 chains, so the columns stay where every reader looks; mmCIF holds either)
  size_t live = 0; int chains = 0;
  for (size_t i = 0; i < (size_t)n * dense; ++i) live += mask[i] != 0;
  for (int t = 0; t < n; ++t) chains = std::max(chains, chain[t]);
  if (live > 99999 || chains > 26)
    fprintf(stderr, "%s: %zu atoms in %d chains is past PDB's serials or chain letters (they wrap) - --out=<name>.cif keeps them\n",
            path.c_str(), live, chains);
  for (int t = 0; t < n; ++t) for (int a = 0; a < dense; ++a) {
    size_t i = (size_t)t * dense + a;
    if (!mask[i]) continue;
    order.push_back(i);
    char name[5] = {0};
    for (int k = 0; k < 4; ++k) { int c = names[i * 4 + k]; name[k] = c > 0 ? (char)(c + 32) : 0; }
    int z = elem[i]; const char* el = z >= 0 && z < 18 ? ELEM[z] : "X";
    const char* res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK";
    fprintf(f, "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n", serial++ % 100000,
            strlen(name) < 4 ? (std::string(" ") + name).c_str() : name, res,
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[(chain[t] - 1) % 62],     // (pdb.js's: not A again at 27)
            resIdx[t], x[i * 3], x[i * 3 + 1], x[i * 3 + 2], 1.0, bfactors ? bfactors[i] : 0.0, el);
  }
  fprintf(f, "END\n");
  fclose(f);
  return order;
}

// --frames=DIR: each sampler step's prediction (the denoised positions, the picture the page draws) written to
// DIR/frame-NNNN.pdb WITHOUT the fold waiting for it. The compute stream only snapshots the positions into a
// free slot of a small device ring (a device-to-device copy of a few hundred KB at most) and records an
// event; a second stream - the copy engine - waits on that event and copies the slot to pinned host memory;
// a host thread waits for THAT copy, writes the PDB through the input's template and frees the slot. When
// no slot is free (the writer has fallen behind) the frame is DROPPED: a frame is a picture, and the fold
// never waits for one. Frames are written whole (a temporary file renamed into place).
struct FrameStreamer {
  // 🔴 THE FRAMES ARE PLANNED, NOT CAUGHT: the host queues a fold's steps far ahead of the GPU (a 25-step
  // diffusion is enqueued in a few ms and runs for 50), so a slot cannot free before the next step is
  // offered - a ring of three caught 4 frames of 25. So at most MAX frames, evenly spaced and always the
  // last step, each with its own slot of the tap (common.cuh's AsyncTap, reserved before the fold).
  static constexpr int MAX = 25;
  std::string dir; size_t n3 = 0; int stride = 1, steps = 0, written = 0;
  std::vector<std::string> lines; std::vector<size_t> slots;     // the input's template.pdb, read once
  // OpenDDE: a residue slot's structural atom (residueAtomGather, host; -1 none) - its sampler walks the structural atoms
  // and its PDB gathers the residues' from them, so each frame must too, or every frame is scrambled (metal/af3's 4d26277)
  const int* gather = nullptr;
  std::vector<double> reference; double refCentre[3] = {};
  static bool isAtom(const std::string& l) { return l.size() >= 66 && (!l.compare(0, 4, "ATOM") || !l.compare(0, 6, "HETATM")); }
  static int planned(int steps) { return std::min(steps, MAX) + 1; }
  bool start(const std::string& d, size_t atoms3, int totalSteps, const int* residueAtomGather = nullptr) {
    gather = residueAtomGather;
    std::ifstream tf(DATA_DIR + "/template.pdb");
    if (!tf) { fprintf(stderr, "frames: no %s/template.pdb, none written\n", DATA_DIR.c_str()); return false; }
    for (std::string l; std::getline(tf, l);) {
      lines.push_back(l);
      if (isAtom(l)) slots.push_back((size_t)std::lround(std::stod(l.substr(30, 8))));
    }
    dir = d; n3 = atoms3; steps = totalSteps;
    stride = std::max(1, (steps + MAX - 1) / MAX);
    FRAME_HOOK = [this](const float* p, int step, int) {
      if (step % stride == 0 || step == steps)
        TAP().offer({{p, n3 * 4}}, [this, step](const char* host, const std::vector<size_t>&) { write((const float*)host, step); });
    };
    return true;
  }
  // (the tap's thread) the template's atoms, superposed onto the first frame's - the page draws its own
  // sampler frames fitted to the first: the prediction moves as it settles, not as the walk rotates it
  void write(const float* x, int step) {
    std::vector<double> pts(slots.size() * 3);
    double c[3] = {};
    for (size_t a = 0; a < slots.size(); ++a) {
      const long at = gather ? gather[slots[a]] : (long)slots[a];
      for (int d = 0; d < 3; ++d) { pts[a * 3 + d] = at < 0 ? 0 : x[(size_t)at * 3 + d]; c[d] += pts[a * 3 + d] / slots.size(); }
    }
    for (size_t a = 0; a < slots.size(); ++a) for (int d = 0; d < 3; ++d) pts[a * 3 + d] -= c[d];
    if (reference.empty()) { reference = pts; for (int d = 0; d < 3; ++d) refCentre[d] = c[d]; }
    double R[9]; bestRotation(pts, reference, R);
    std::string out; out.reserve(lines.size() * 82);
    size_t a = 0; char buf[32];
    for (auto& line : lines) {
      if (a < slots.size() && isAtom(line)) {
        const double* p = &pts[a * 3];
        out += line.substr(0, 30);
        for (int d = 0; d < 3; ++d) {
          snprintf(buf, sizeof buf, "%8.3f", R[d * 3] * p[0] + R[d * 3 + 1] * p[1] + R[d * 3 + 2] * p[2] + refCentre[d]);
          out += buf;
        }
        out += line.substr(54 + templateSpill(line)); out += '\n'; ++a;
      } else { out += line; out += '\n'; }
    }
    char name[64]; snprintf(name, sizeof name, "/frame-%04d.pdb", step);
    writeWhole(dir + name, out.data(), out.size());
    ++written;
  }
  void finish() { FRAME_HOOK = nullptr; TAP().drain(); }
};

// an n x n matrix as writeConfidences renders it ("%.2f" numbers, a row a line)
inline std::string renderMatrix2(const std::vector<float>& m, int n) {
  std::string j; j.reserve((size_t)n * n * 7 + 64);
  matrixjson::append(j, m, n);
  return j;
}
// AlphaFold 3's confidence files beside a structure: <stem>_confidences.json (atom_plddts in the
// PDB's atom order, pae, token_chain_ids, token_res_ids) and <stem>_summary_confidences.json
// (ptm, iptm, ranking_score with AF3's disorder and clash terms - src/scores.cuh).
// <stem>_confidences.json and <stem>_summary_confidences.json, as the page's archive writes them
// (web/fold-archive.js): the per-atom pLDDTs in the PDB's atom order, the distogram's contact
// probabilities, the PAE; and the scalar scores with their per-chain and per-chain-pair forms, the
// TM ones reduced from the head's per-pair TM term (shared/heads/tm-score.js)
inline std::string confidencesStem(const std::string& pdbPath) {
  return pdbPath.size() > 4 && (pdbPath.substr(pdbPath.size() - 4) == ".pdb" || pdbPath.substr(pdbPath.size() - 4) == ".cif")
    ? pdbPath.substr(0, pdbPath.size() - 4) : pdbPath;
}
inline std::string confidencesChainId(int a) {
  std::string id; for (a = a - 1; ; a = a / 26 - 1) { id.insert(id.begin(), (char)('A' + a % 26)); if (a < 26) break; }
  return id;
}
// (fable #711) A confidences file whose pages exist before its bytes do. On a host with 4 KB pages a file's first write
// costs 2 to 3 times a write onto pages that are there (ext4, x86: 2.2 ms against 0.9 for 4.5 MB, 14 against 8 for 27),
// and the last sample's file is the end of the fold's clock. Half of the file - the contact matrix's text - is the
// trunk's, known before a sample's head has run; what precedes it is the atoms' chain ids and their pLDDT, and a pLDDT
// prints as five characters unless it is below 10 or 100. So, while the head runs and where no file of that name exists:
// a temporary beside it (created exclusively, this sample's own) gets the contact text where it will stand if every
// pLDDT is of five, and zeros up to the size the PAE's text is expected to take. When the head is in, its text goes onto
// those pages, the contact text is written again only if the head came out another length, the temporary is cut to its
// length and renamed to the file's name. A name that exists already - a rerun's file, a link, anything - is written the
// plain way, as it was (replacing a file by a rename frees its blocks at the very end: 100 ms for 27 MB on that host).
// The temporary is removed on every way out and a file's bytes are what they were. Any failure: the plain way.
// AF3_FILE_AHEAD=0: every file the plain way.
struct ConfidencesAhead {
  int fd = -1;                               // the temporary
  std::string path, temp;
  size_t ctAt = 0, ctSize = 0;               // where the contact text stands in it, and how long it is
  char* map = nullptr;                       // optional MAP_SHARED view of [mapOff, mapOff + mapLen)
  size_t mapOff = 0, mapLen = 0;
  ConfidencesAhead() = default;
  ConfidencesAhead(const ConfidencesAhead&) = delete;
  ConfidencesAhead& operator=(const ConfidencesAhead&) = delete;
  ~ConfidencesAhead() { drop(); }
  void unmap() {
    if (map) { ::munmap(map, mapLen); map = nullptr; mapOff = 0; mapLen = 0; }
  }
  void drop() {
    unmap();
    if (fd >= 0) { ::close(fd); fd = -1; }
    if (!temp.empty()) { ::unlink(temp.c_str()); temp.clear(); }       // (only ever this sample's temporary)
    ctSize = 0;
  }
  static bool put(int fd, const char* p, size_t len, size_t at) {
    while (len) {
      const ssize_t w = ::pwrite(fd, p, len, (off_t)at);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w; at += (size_t)w; len -= (size_t)w;
    }
    return true;
  }
};
inline bool confidencesMmapOn() {
  static const bool on = !(getenv("AF3_HOST_MMAP") && !atoi(getenv("AF3_HOST_MMAP")));
  return on;
}
// 1 (default) on, 0 off; for tests: 2 / 4 = the head guessed three bytes long / short (the contact text is put twice),
// 3 = the last step fails (dropped, and the file written the plain way)
inline int confidencesAheadMode() {
  static const int m = getenv("AF3_FILE_AHEAD") ? atoi(getenv("AF3_FILE_AHEAD")) : 1;
  return m;
}
inline bool confidencesAheadOn() { return confidencesAheadMode() != 0; }
// how long a confidences file's head is - the atoms' chain ids and pLDDT, as writeConfidencesFile writes them - if every
// pLDDT prints as five characters
inline size_t confidencesHeadGuess(const std::vector<size_t>& order, int n, int dense, bool contacts) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  std::vector<size_t> idLen(n);
  for (int i = 0; i < n; ++i) idLen[i] = i > 0 && asym[i] == asym[i - 1] ? idLen[i - 1] : confidencesChainId(asym[i]).size() + 2;
  size_t len = strlen("{\"atom_chain_ids\": [") + strlen("],\n \"atom_plddts\": [") + strlen("],\n");
  for (size_t k = 0; k < order.size(); ++k) len += (k ? 4 : 0) + idLen[order[k] / dense] + 5;
  if (contacts) len += strlen(" \"contact_probs\": ");
  return len;
}
// while the sample's head runs (contactText: the contact matrix's text, or null where the file's is rendered late)
inline void confidencesAhead(ConfidencesAhead& a, const std::string& pdbPath, const std::vector<size_t>& order, int n,
                             int dense, bool contacts, const std::string* contactText) {
  try {
    a.path = confidencesStem(pdbPath) + "_confidences.json";
    struct stat st;
    if (::lstat(a.path.c_str(), &st) == 0 || errno != ENOENT) return;       // (a name that exists: the plain way)
    size_t head = confidencesHeadGuess(order, n, dense, contacts);
    if (confidencesAheadMode() == 2) head += 3;
    if (confidencesAheadMode() == 4 && head > 3) head -= 3;
    const size_t rest = (size_t)n * n * 7 + (size_t)n * 16 + 256;         // (the PAE's text and the tail, expected)
    // (the pages made ahead reach past the file's end by a little: under a file-size limit that the file itself would
    // meet, the zeros would not - and a write over the limit is a signal, not an error to fall back from. The plain way)
    struct rlimit lim;
    if (::getrlimit(RLIMIT_FSIZE, &lim) != 0) return;
    if (lim.rlim_cur != RLIM_INFINITY && (rlim_t)(head + (contactText ? contactText->size() : 0) + rest) > lim.rlim_cur) return;
    static std::atomic<unsigned> serial{0};
    a.temp = a.path + ".part" + std::to_string((long)getpid()) + "-" + std::to_string(serial.fetch_add(1));
    const bool useMmap = confidencesMmapOn() && rest >= (2u << 20);
    a.fd = ::open(a.temp.c_str(), (useMmap ? O_RDWR : O_WRONLY) | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (a.fd < 0) { a.temp.clear(); return; }
    static const std::vector<char> zeros((size_t)1 << 20, 0);
    auto fill = [&](size_t at, size_t len) {
      for (; len; ) {
        const size_t w = std::min(len, zeros.size());
        if (!ConfidencesAhead::put(a.fd, zeros.data(), w, at)) return false;
        at += w; len -= w;
      }
      return true;
    };
    bool ok = fill(0, head);
    if (ok && contactText) { ok = ConfidencesAhead::put(a.fd, contactText->data(), contactText->size(), head); a.ctAt = head; a.ctSize = contactText->size(); }
    ok = ok && fill(head + a.ctSize, rest);
    if (!ok) { a.drop(); return; }
    if (useMmap) {
      const long pgL = ::sysconf(_SC_PAGESIZE);
      const size_t pg = pgL > 0 ? (size_t)pgL : 4096;
      const size_t paeStart = head + a.ctSize;
      const size_t mapOff = paeStart & ~(pg - 1);
      const size_t fileEnd = paeStart + rest;
      const size_t mapLen = fileEnd - mapOff;
      void* p = ::mmap(nullptr, mapLen, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, (off_t)mapOff);
      if (p != MAP_FAILED) {
        a.map = (char*)p; a.mapOff = mapOff; a.mapLen = mapLen;
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
        (void)::madvise(a.map, a.mapLen, MADV_POPULATE_WRITE);
      }
    }
  } catch (...) { a.drop(); }
}
// <stem>_confidences.json. paeText(): the PAE's text in pieces (matrixjson::renderParts, or append's in one), asked for
// once the head and the contact matrix are written - af3.cu's sample thread starts this file as soon as the sample's
// pLDDT is on the host, while its PAE is still being rendered.
// contactText: the contact matrix already rendered (renderMatrix2 above) - the distogram's, the same for every sample
// of a trunk, so af3.cu renders it once a fold rather than once a sample (opus-55-opt-h100: the same bytes)
template <class PaeText>
inline void writeConfidencesFile(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                 const std::vector<float>& plddt, const std::vector<float>& contact,
                                 const std::string* contactText, PaeText&& paeText, ConfidencesAhead* ahead = nullptr) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  std::vector<std::string> tokChainQuoted(n);
  for (int i = 0; i < n; ++i) {
    if (i > 0 && asym[i] == asym[i - 1]) tokChainQuoted[i] = tokChainQuoted[i - 1];
    else tokChainQuoted[i] = "\"" + confidencesChainId(asym[i]) + "\"";
  }
  // into one buffer and out in one write: a fprintf a number was 27 ms of every sample's file (two 261 x 261
  // matrices); std::to_chars's fixed precision rounds exactly as "%.2f" does, so the bytes are the same
  // The file in segments, written in order - head | contact matrix | PAE | tail - so the two n x n texts (13.7 MB each at
  // 1,400 tokens) are written from where they were rendered and never copied into one buffer. The bytes are the file's
  // as before.
  std::string j;
  j.reserve(order.size() * 16 + 4096);
  static const matrixjson::Fields flds;
  auto fixed2 = [&](float v) {
    if (v >= 0 && v < 99.99f && !std::signbit(v)) {
      double x = (double)v * 100;
      unsigned q = (unsigned)(x + 0.5);
      q -= (q - x == 0.5) & (q & 1);
      unsigned skip = q < 1000;
      j.append(flds.text[q] + skip, 5 - skip);
    } else {
      char b[64]; auto r = std::to_chars(b, b + sizeof b, v, std::chars_format::fixed, 2); j.append(b, r.ptr);
    }
  };
  j += "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; j += tokChainQuoted[order[k] / dense]; }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; fixed2(plddt[order[k]]); }
  j += "],\n";
  std::string contactOwn; const std::string* ct = nullptr;
  if (!contact.empty()) {
    j += " \"contact_probs\": ";
    if (contactText) ct = contactText;
    else { matrixjson::append(contactOwn, contact, n); ct = &contactOwn; }
  }
  std::string mid = ct ? ",\n \"pae\": " : " \"pae\": ";
  std::string tail = ",\n \"token_chain_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += tokChainQuoted[i]; }
  tail += "],\n \"token_res_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += std::to_string(res[i]); }
  tail += "]}\n";
  // (the PAE's text is asked for once the head and the contact matrix are out, as it was)
  std::vector<std::string> parts;
  bool haveParts = false;
  auto pae = [&]() -> const std::vector<std::string>& {
    if (!haveParts) { parts = paeText(); haveParts = true; }
    return parts;
  };
  if (ahead && ahead->fd >= 0) {               // (fable #711) onto pages that exist
    size_t at = 0;
    bool ok = true;
    auto put = [&](const std::string& t) { ok = ok && ConfidencesAhead::put(ahead->fd, t.data(), t.size(), at); at += t.size(); };
    put(j);
    if (ct) { if (ahead->ctSize && ahead->ctAt == at && ahead->ctSize == ct->size()) at += ct->size(); else put(*ct); }
    const auto& ps = pae();
    size_t paeTotal = 0;
    for (const auto& part : ps) paeTotal += part.size();
    const size_t endAt = at + mid.size() + paeTotal + tail.size();
    if (ok && ahead->map && at >= ahead->mapOff && endAt <= ahead->mapOff + ahead->mapLen) {
      char* const base = ahead->map;
      const size_t moff = ahead->mapOff;
      std::memcpy(base + (at - moff), mid.data(), mid.size());
      at += mid.size();
      const int np = (int)ps.size();
      std::vector<size_t> off(np);
      for (int k = 0; k < np; ++k) { off[k] = at; at += ps[k].size(); }
      matrixjson::forRanges(np, np, [&](int k, int, int) {
        if (!ps[k].empty()) std::memcpy(base + (off[k] - moff), ps[k].data(), ps[k].size());
      });
      std::memcpy(base + (at - moff), tail.data(), tail.size());
      at += tail.size();
      ahead->unmap();
    } else {
      ahead->unmap();
      put(mid);
      for (const auto& part : ps) put(part);
      put(tail);
    }
    ok = ok && ::ftruncate(ahead->fd, (off_t)at) == 0 && confidencesAheadMode() != 3;
    const int fd = ahead->fd;
    ahead->fd = -1;
    ok = ::close(fd) == 0 && ok;
    if (ok) { ok = ::rename(ahead->temp.c_str(), ahead->path.c_str()) == 0; if (ok) ahead->temp.clear(); }
    if (ok) return;
    ahead->drop();                             // (and the file the plain way)
  }
  struct Out { FILE* f; ~Out() { if (f) fclose(f); } } o{ openOut(stem + "_confidences.json", "w") };
  fwrite(j.data(), 1, j.size(), o.f);
  if (ct) fwrite(ct->data(), 1, ct->size(), o.f);
  fwrite(mid.data(), 1, mid.size(), o.f);
  for (const auto& part : pae()) fwrite(part.data(), 1, part.size(), o.f);
  fwrite(tail.data(), 1, tail.size(), o.f);
}
// The summary's two n x n reductions, apart from its writing, so that af3.cu's sample thread can run them ahead, from
// the head's planes where they land on the host: the chains' TM scores (tmTerm: confidence.cuh's tmChainK term, or
// null for none), and the minimum PAE over ordered chain pairs, [nc][nc], INFINITY where a pair has none
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline void confidencesChainScoresRows(const float* tmTerm, const int* of, int n, int nc, int i0, int i1,
                                       bool singleAllLive, double* rows) {
  if (singleAllLive && nc == 1) {
    for (int i = i0; i < i1; ++i) {
      double s = 0.0;
      const float* row = tmTerm + (size_t)i * n;
      for (int j = 0; j < n; ++j) s += row[j];
      rows[i] = s;
    }
    return;
  }
  for (int i = i0; i < i1; ++i) {
    if (of[i] < 0) continue;
    double* r = rows + (size_t)i * nc;
    const float* row = tmTerm + (size_t)i * n;
    for (int j = 0; j < n; ++j) if (of[j] >= 0) r[of[j]] += row[j];
  }
}
inline ptm::Chains confidencesChainScores(const float* tmTerm, int n) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
  const int nc = L.nc();
  ptm::Chains cs;
  if (tmTerm) {
    const std::vector<char> frame = tokenFrameMask(n);
    const int parts = matrixjson::hostThreads((size_t)n, 128);
    if (parts == 1) return ptm::chainScores(tmTerm, n, L, frame.data());
    bool singleAllLive = (nc == 1);
    for (int j = 0; j < n && singleAllLive; ++j) if (L.of[j] != 0) singleAllLive = false;
    // ptm::chainScores is ptm::rowSums then ptm::reduceRows. The row sums - each anchor's row summed per chain in j
    // order, no row touching another's - by row ranges on a few threads: the same doubles, then the same reduction
    std::vector<double> rows((size_t)n * nc, 0.0);
    matrixjson::forRanges(n, parts, [&](int, int i0, int i1) {
      confidencesChainScoresRows(tmTerm, L.of.data(), n, nc, i0, i1, singleAllLive, rows.data());
    });
    cs = ptm::reduceRows(rows.data(), n, L, frame.data());
  } else {
    cs.pair.assign((size_t)nc * nc, NAN); cs.ptm.assign(nc, NAN); cs.iptm.assign(nc, NAN);
  }
  return cs;
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline void confidencesPaeMinRows(const float* pae, const char* frame, const int* asymToChain, int n, int nc,
                                  int i0, int i1, bool singleAllLive, double* mpart) {
  if (singleAllLive && nc == 1) {
    float mn = INFINITY;
    for (int i = i0; i < i1; ++i) {
      if (!frame[i]) continue;
      const float* row = pae + (size_t)i * n;
      for (int j = 0; j < n; ++j) if (row[j] < mn) mn = row[j];
    }
    mpart[0] = (double)mn;
    return;
  }
  for (int i = i0; i < i1; ++i) {
    if (!frame[i]) continue;
    int a = asymToChain[i];
    if (a >= nc) continue;
    const float* row = pae + (size_t)i * n;
    double* mrow = mpart + (size_t)a * nc;
    for (int j = 0; j < n; ++j) {
      int b = asymToChain[j];
      if (b < nc) { double v = (double)row[j]; if (v < mrow[b]) mrow[b] = v; }
    }
  }
}
inline std::vector<double> confidencesPaeMin(const float* pae, int n) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
  const std::vector<int>& chains = L.ids;
  const int nc = L.nc();
  const std::vector<char> frame = tokenFrameMask(n);
  std::vector<int> asymToChain(n, nc);
  bool singleAllLive = (nc == 1);
  for (int i = 0; i < n; ++i) {
    asymToChain[i] = (int)(std::find(chains.begin(), chains.end(), asym[i]) - chains.begin());
    if (asymToChain[i] != 0) singleAllLive = false;
  }
  // only a token with a frame has a row. By row ranges on a few threads, each range's minima then merged in row order
  // with the scan's own '<' - the first of equal minima stays, as in one pass
  const int parts = matrixjson::hostThreads((size_t)n, 128);
  std::vector<std::vector<double>> part(parts, std::vector<double>((size_t)nc * nc, INFINITY));
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    confidencesPaeMinRows(pae, frame.data(), asymToChain.data(), n, nc, i0, i1, singleAllLive, part[k].data());
  });
  std::vector<double> mn = std::move(part[0]);
  for (int k = 1; k < parts; ++k)
    for (size_t q = 0; q < mn.size(); ++q) if (part[k][q] < mn[q]) mn[q] = part[k][q];
  return mn;
}
// <stem>_summary_confidences.json. csPre, paeMinPre: confidencesChainScores' and confidencesPaeMin's, when the caller
// has them already
inline void writeConfidencesSummary(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                    const std::vector<float>& plddt, const std::vector<float>& pae,
                                    const std::vector<float>& tmTerm, const std::vector<float>& contact,
                                    double ptm, double iptm, double ranking, double meanPlddt,
                                    bool hasClash, double fractionDisordered, const std::vector<double>* maxContactPre = nullptr,
                                    const ptm::Chains* csPre = nullptr, const std::vector<double>* paeMinPre = nullptr,
                                    bool forceTmTerm = false) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  const float* seq = M.f("batch.seqMask");
  auto chainId = [](int a) { return confidencesChainId(a); };
  // the chains, by asym id; chain_pair_iptm, chain_ptm and chain_iptm as AlphaFold 3 defines them (cpp/featurise/ptm.h,
  // every port's): tmTerm the INTERFACE term (confidence.cuh's tmChainK), anchored on the tokens with frames
  const ptm::Layout L = ptm::layout(asym, seq, n);
  const std::vector<int>& chains = L.ids; const std::vector<int>& chainOf = L.of;
  const int nc = L.nc();
  ptm::Chains csOwn;
  if (!csPre) { csOwn = confidencesChainScores(tmTerm.empty() ? nullptr : tmTerm.data(), n); csPre = &csOwn; }
  const ptm::Chains& cs = *csPre;
  const std::vector<double>& chainPtm = cs.ptm; const std::vector<double>& chainIptm = cs.iptm; const std::vector<double>& pairIptm = cs.pair;
  auto num = [](FILE* f, double v) { if (std::isfinite(v)) fprintf(f, "%.2f", v); else fprintf(f, "null"); };
  FILE* f = openOut(stem + "_summary_confidences.json", "w");
  // chain_ids: one entry per CHAIN, in the order of chain_pair_iptm and chain_ptm (AlphaFold 3 since
  // google-deepmind/alphafold3 97de3b2; one per token before it) - token_chain_ids is the per-token list
  fprintf(f, "{\n  \"chain_ids\": [");
  for (int a = 0; a < nc; ++a) fprintf(f, "%s\"%s\"", a ? ", " : "", chainId(chains[a]).c_str());
  fprintf(f, "],\n");
  if (!tmTerm.empty() || forceTmTerm) {
    fprintf(f, "  \"chain_pair_iptm\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) {
        if (b) fprintf(f, ", ");
        num(f, pairIptm[(size_t)a * nc + b]);
      }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  if (!contact.empty()) {      // the strongest predicted contact within and between chains, sequence neighbours out
    std::vector<double> mxLocal;
    const std::vector<double>* mxPtr = maxContactPre && maxContactPre->size() == (size_t)nc * nc ? maxContactPre : nullptr;
    if (!mxPtr) {
      mxLocal.assign((size_t)nc * nc, -1);
      for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
        int a = chainOf[i], b = chainOf[j];
        if (a < 0 || b < 0 || (a == b && std::abs(res[i] - res[j]) <= 6)) continue;
        double v = contact[(size_t)i * n + j];
        if (v > mxLocal[(size_t)a * nc + b]) mxLocal[(size_t)a * nc + b] = mxLocal[(size_t)b * nc + a] = v;
      }
      mxPtr = &mxLocal;
    }
    const std::vector<double>& mx = *mxPtr;
    fprintf(f, "  \"chain_pair_max_contact\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mx[(size_t)a * nc + b] < 0 ? NAN : mx[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  {   // mean atom pLDDT per chain, over the structure's atoms
    std::vector<int> asymToChain(n, nc);
    for (int i = 0; i < n; ++i)
      asymToChain[i] = (int)(std::find(chains.begin(), chains.end(), asym[i]) - chains.begin());
    std::vector<double> sum(nc, 0), cnt(nc, 0);
    for (size_t k = 0; k < order.size(); ++k) {
      int a = asymToChain[order[k] / dense];
      float v = plddt[order[k]];
      if (a < nc) { sum[a] += v; cnt[a] += 1; }
    }
    fprintf(f, "  \"chain_plddt\": [");
    for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, cnt[a] ? sum[a] / cnt[a] : NAN); }
    fprintf(f, "],\n");
    if (!tmTerm.empty() || forceTmTerm) {
      fprintf(f, "  \"chain_ptm\": [");
      for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainPtm[a]); }
      fprintf(f, "],\n");
      if (nc > 1) {
        fprintf(f, "  \"chain_iptm\": [");
        for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainIptm[a]); }
        fprintf(f, "],\n");
      }
    }
    // the minimum PAE over ordered pairs, row in one chain and column in the other; only a token with a frame has a row
    std::vector<double> mnOwn;
    if (!paeMinPre) { mnOwn = confidencesPaeMin(pae.data(), n); paeMinPre = &mnOwn; }
    const std::vector<double>& mn = *paeMinPre;
    fprintf(f, "  \"chain_pair_pae_min\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mn[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
    if (std::isfinite(iptm)) fprintf(f, "  \"iptm\": %.2f,\n", iptm);
    fprintf(f, "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n", ptm, ranking);
    fprintf(f, "  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
            fractionDisordered, hasClash ? 1.0 : 0.0, meanPlddt);
  }
  fclose(f);
}
inline void writeConfidencesRaw(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                const std::vector<float>& plddt, const float* paePtr, const float* tmTermPtr,
                                const std::vector<float>& contact,
                                double ptm, double iptm, double ranking, double meanPlddt,
                                bool hasClash, double fractionDisordered, const std::string* contactText = nullptr,
                                const std::vector<double>* maxContactPre = nullptr) {
  writeConfidencesFile(pdbPath, order, n, dense, plddt, contact, contactText, [&] {
    std::vector<std::string> text(1);
    text[0].reserve((size_t)n * n * 7 + 64);
    text[0] += '[';
    matrixjson::appendRows(text[0], paePtr, n, 0, n);
    text[0] += ']';
    return text;
  });
  const ptm::Chains cs = confidencesChainScores(tmTermPtr, n);
  const std::vector<double> mn = confidencesPaeMin(paePtr, n);
  static const std::vector<float> emptyF;
  writeConfidencesSummary(pdbPath, order, n, dense, plddt, emptyF, emptyF, contact, ptm, iptm, ranking, meanPlddt, hasClash,
                          fractionDisordered, maxContactPre, &cs, &mn, tmTermPtr != nullptr);
}
inline void writeConfidences(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                             const std::vector<float>& plddt, const std::vector<float>& pae,
                             const std::vector<float>& tmTerm, const std::vector<float>& contact,
                             double ptm, double iptm, double ranking, double meanPlddt,
                             bool hasClash, double fractionDisordered, const std::string* contactText = nullptr,
                             const std::vector<double>* maxContactPre = nullptr) {
  writeConfidencesFile(pdbPath, order, n, dense, plddt, contact, contactText, [&] {
    std::vector<std::string> text(1);
    text[0].reserve((size_t)n * n * 7 + 64);
    matrixjson::append(text[0], pae, n);
    return text;
  });
  writeConfidencesSummary(pdbPath, order, n, dense, plddt, pae, tmTerm, contact, ptm, iptm, ranking, meanPlddt, hasClash,
                          fractionDisordered, maxContactPre);
}
