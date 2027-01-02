// AF3's unit of the pair track's e4m3 kernels (fp8kern.cuh): gridIn8K, triIn8K without biases, pairTransition8K's SwiGLU
// form - a translation unit of its own (a kernel's code depends on the size of the unit it is compiled in: dev/af2.md).
// The host side (fp8host.cuh, in af3.cu's unit) prepares the weights and calls the launchers below.
// (#875: AF3's pair stream is f16, zstream.cuh. The same line in af3.cu and fp8pair.cu: the two units share the pair. -DAF3_Z_F16=0: bf16)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "fp8kern.cuh"
#include "fp8pair.h"
namespace f8a {
using namespace f8k;
static thread_local bool PAIR_BF16 = false;                 // (#875: the 16-bit pair is bf16 in an f16 build - fusedtriangle.cuh's BF16_PAIR)
void pairIsBf16(bool on) { PAIR_BF16 = on; }
template <class K> static void smemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream) {
  const size_t smem = gridIn8Smem(warps);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WARPS = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(gridIn8K<WARPS, PT>, done, smem);
    gridIn8K<WARPS, PT><<<(unsigned)((rows + 16 * WARPS - 1) / (16 * WARPS)), 32 * WARPS, smem, stream>>>(
      pair, lnScale, lnOffset, W8, alpha, out, n, q0, rows, tr, Wb8, alphaB, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (warps == 8) { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 8>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 4>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm,
                  cudaStream_t stream) {
  const size_t smem = triIn8Smem();
  f8k::Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  auto go = [&](auto ptag, auto ttag) {
    using PT = typename decltype(ptag)::type; using T2 = typename decltype(ttag)::type;
    static thread_local bool done = false;
    smemOnce(triIn8K<PT, T2, false>, done, smem);
    triIn8K<PT, T2, false><<<(unsigned)((cs + 127) / 128), 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, (T2*)t2, n, np, cs, nullptr, r);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; }; struct TH { using type = half; }; struct T8 { using type = F8; };
  if (pairBf16 && zs::F16 && PAIR_BF16) { if (t2e4m3) go(BO{}, T8{}); else go(BO{}, TH{}); }
  else if (pairBf16) { if (t2e4m3) go(BF{}, T8{}); else go(BF{}, TH{}); }
  else { if (t2e4m3) go(FL{}, T8{}); else go(FL{}, TH{}); }
}
size_t transition8Smem(int wm) {
  const size_t R = (size_t)16 * wm, hs = (size_t)2 * R * PT8_NC * 2, xs = R * 128 > hs ? R * 128 : hs;
  const size_t stage = (size_t)2 * PT8_NC * 128 + (size_t)PT8_NC * 128 * 2;      // a's and b's e4m3 tiles, W2's f16 chunk
  const size_t ys = (size_t)2 * wm * 16 * (32 + 4) * 4;        // the residual's staging, a warp 16 rows of 32 columns
  return xs + 2 * stage > ys ? xs + 2 * stage : ys;
}
void launchTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                       const half* W2h, size_t rows, int I, float s1, cudaStream_t stream) {
  const void* W2t = W2h; const float s2 = 1.f;
  const size_t smem = transition8Smem(wm);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WM = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(pairTransition8K<WM, PT, true>, done, smem);
    pairTransition8K<WM, PT, true><<<(unsigned)((rows + 16 * WM - 1) / (16 * WM)), 64 * WM, smem, stream>>>(x, lnScale, lnOffset, W1t, W2t, rows, I, nullptr, nullptr, s1, s2);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (wm == 8) { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 8>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 4>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
}  // namespace f8a

// === BEGIN SP_SOFT_WGMMA_C354 (AF3_FL_SP_SOFT_WGMMA, default 1; =0 reverts byte-exact to scalar soft selector) ===
// Fast Hopper WGMMA-V2 2-WG fused drop-in for C354's #1247 true-softmax sparse TriAttn selector (streamRows_spSoftK):
//   - Implements the exact C354 algorithm: 2 queries/tile (8, 40) from Stage-1 spSmpDev(), AF3_FL_SP_POOL=50
//     row-pair mixing, floor=70% + single mass*tiles >= thr cut (50% 8a2 / 40% 16a2), #1245 shKey/shAll,
//     #1248 MSA stacks, #1155 confidence + 16a2 577..768, C353 DIAG=0/3, and biasBadG/Q*K^T overflow fallback.
//   - Two kernels total (repackSmpToBiasWgK + spSoftWgmma2WgFusedK):
//       * 256 threads = 2 independent warpgroups/CTA (hf=0 & hf=1 in parallel), per-WG bar.sync (no cross-WG stalls)
//       * Native 8a2 E4M3 wgmma (m64n64k32.f16.e4m3.e4m3) and 16a2 reg-A x SMEM-B wgmma (m64n64k16) for blk32k & qkvg
//       * 63-64 regs, 0 spills, 0 stack frame, 26-34 KB SMEM -> 4 CTAs/SM = 8 WGs/SM (vs 1 CTA/SM at 215 KB)
//       * Dual-pipe f16x2 exp2 + zero-masked HFMA2 + redux.sync.max.u32 greedy selection; zero dProbBuf HBM roundtrip
//       * Non-Hopper safe (#if defined(__CUDA_ARCH_FEAT_SM90_ALL) + runtime sm_90 check + OOM fallback).
#include <cuda.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace spsw {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SPSW_SM90 1
#else
#define SPSW_SM90 0
#endif

#if SPSW_SM90
__device__ __forceinline__ void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ uint32_t smemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cpAsync16Z(void* dstSmem, const void* srcGlob, int srcBytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smemAddr(dstSmem)), "l"(srcGlob), "r"(srcBytes) : "memory");
}
__device__ __forceinline__ void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cpAsyncWait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cpAsyncWait1()  { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

__device__ __forceinline__ uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
__device__ __forceinline__ void mmaS16(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
__device__ __forceinline__ __half2 ex2h2Sfu(__half2 x) {
  uint32_t u = *reinterpret_cast<uint32_t*>(&x), y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(u));
  return *reinterpret_cast<__half2*>(&y);
}
__device__ __forceinline__ __half2 ex2h2FmaFast(__half2 x) {
  const __half2 cut = __float2half2_rn(-15.0f);
  const __half2 live = __hgt2(x, cut);
  const __half2 hx = __hmax2(x, cut);
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  uint32_t pu = *reinterpret_cast<uint32_t*>(&p);
  uint32_t zu = *reinterpret_cast<const uint32_t*>(&z);
  uint32_t ru = pu + (zu << 10) - 0x3D903C00u;
  return __hmul2(*reinterpret_cast<__half2*>(&ru), live);
}
__device__ __forceinline__ float wmax4(float v) {
  v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
__device__ __forceinline__ float wsum4(float v) {
  v += __shfl_xor_sync(~0u, v, 1);
  return v + __shfl_xor_sync(~0u, v, 2);
}
__device__ __forceinline__ float wmax32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  return v;
}
__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
__device__ __forceinline__ uint32_t isBadH2(uint32_t u, uint32_t m2) {
  const uint32_t lo = u & 0xffffu, hi = u >> 16;
  return ((lo & 0x7fffu) > 0x7c00u) | (lo == 0x7c00u) | ((lo == 0xfc00u) & ((m2 & 1u) == 0u)) |
         ((hi & 0x7fffu) > 0x7c00u) | (hi == 0x7c00u) | ((hi == 0xfc00u) & ((m2 & 2u) == 0u));
}
#endif  // SPSW_SM90

// Kernel 1: Repack Stage-1 sampled bias rows (spSmpDev, 2 rows/tile) into WGMMA d[0..15] layout + reduce biasBadG -> badHead[h],
// plus exact per-thread 32-bit negInfMask for OOB padding & live -Inf bias cells (prevents large finite Q*K^T from reviving -Inf).
__global__ void __launch_bounds__(128, 6) repackSmpToBiasWgK(
    const half* __restrict__ smp,
    const uint32_t* __restrict__ biasBadG,
    uint32_t* __restrict__ biasWgU32A,
    uint32_t* __restrict__ negInfMaskA,
    uint32_t* __restrict__ badHead,
    int N, int tiles,
    uint32_t* __restrict__ biasWgU32B = nullptr, uint32_t* __restrict__ negInfMaskB = nullptr) {     // (#1269 TEST: grid.z = 2 packs phase 1 into the B buffers)
#if SPSW_SM90
  const int kt = (int)blockIdx.x, h = (int)blockIdx.y, ph = (int)blockIdx.z;
  uint32_t* const biasWgU32 = ph ? biasWgU32B : biasWgU32A;
  uint32_t* const negInfMask = ph ? negInfMaskB : negInfMaskA;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rowsQ = 2 * tiles;
  const int kcnt = (kt * 64 + 64 <= N) ? 64 : (N - kt * 64);
  const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;

  __shared__ uint32_t sNegInf[128];
  sNegInf[tid] = 0u;
  if (kt == 0 && ph == 0) {
    __shared__ uint32_t sBH;
    if (tid == 0) sBH = 0u;
    __syncthreads();
    if (tid < tiles && biasBadG[h * 32 + tid] != 0u) atomicOr(&sBH, 1u);
    __syncthreads();
    if (tid == 0) badHead[h] = sBH;
  } else {
    __syncthreads();
  }

  const int n8 = lane >> 2;
  const int tid4 = lane & 3;
  const int c = n8 >> 1;
  const int halfC = n8 & 1;
  const int kLoc0 = n8 * 8 + tid4 * 2;
  const int kLoc1 = kLoc0 + 1;

  for (int rm = warp; rm < rowsQ; rm += 4) {
    const int qt = rm >> 1;
    const int q = (rm & 1) * 2 + ph;     // (fable #1269 TEST: ph 1 = positions 24 / 56)
    const half* rowSmp = smp + ((size_t)((h * 32 + qt) * 4 + q)) * 2048u + (size_t)(kt * 64);
    half h0 = __ushort_as_half(0x0000u), h1 = __ushort_as_half(0x0000u);
    uint32_t mask0 = 0u, mask1 = 0u;
    if (kLoc0 < kcnt) {
      const half raw = rowSmp[kLoc0];
      const uint16_t u = *reinterpret_cast<const uint16_t*>(&raw);
      if (u == 0xfc00u) mask0 = 1u;                                // exact -Inf -> mask post-WGMMA
      else if (!(((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u))) h0 = raw; // exact finite FP16 [-65504, +65504], zero clamping!
    } else {
      mask0 = 1u;
    }
    if (kLoc1 < kcnt) {
      const half raw = rowSmp[kLoc1];
      const uint16_t u = *reinterpret_cast<const uint16_t*>(&raw);
      if (u == 0xfc00u) mask1 = 1u;
      else if (!(((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u))) h1 = raw;
    } else {
      mask1 = 1u;
    }
    const __half2 h2 = __halves2half2(h0, h1);
    const uint32_t u32 = *reinterpret_cast<const uint32_t*>(&h2);
    const int wDst  = rm >> 4;
    const int isHi8 = (rm >> 3) & 1;
    const int gDst  = rm & 7;
    const int tidW  = wDst * 32 + gDst * 4 + tid4;
    const int xyzw  = halfC * 2 + isHi8;
    biasWgU32[((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw] = u32;
    if (mask0 | mask1) {
      const int regIdx = 4 * c + xyzw;
      const uint32_t bits = (mask0 << (2 * regIdx)) | (mask1 << (2 * regIdx + 1));
      atomicOr(&sNegInf[tidW], bits);
    }
  }
  __syncthreads();
  negInfMask[blkB * 128u + (size_t)tid] = sNegInf[tid];
#else
  (void)smp; (void)biasBadG; (void)biasWgU32A; (void)negInfMaskA; (void)badHead; (void)N; (void)tiles; (void)biasWgU32B; (void)negInfMaskB;
#endif
}

// Kernel 2: 2-WG Fused WGMMA-V2 true-softmax selector (256 threads = 2 independent WGs for hf=0 & hf=1 + fused Pool + Mask).
struct SpXcTable {
  uint32_t cross[32];
  uint32_t inter[32];
  uint32_t tileChains[32];
  uint32_t polyTiles[16];
  uint8_t  rgChain[512];
  uint8_t  nPoly;
  uint8_t  wppFlags;
  uint8_t  wppPfPct;
  uint8_t  wppMinP;
};     // (inter[t]: tiles holding a token of another chain than SOME token of t - a tile of two chains counts)
static thread_local SpXcTable gXcTbl = {};
static thread_local int gXcKeep = 0;
static thread_local int gXcActive = 0;

template <bool IS8, bool KSPEC, bool OPT = false>
__global__ void __launch_bounds__(256, 4) spSoftWgmma2WgFusedK(
    const uint8_t* __restrict__ qU8,
    const void* __restrict__ kPtr,
    const uint4* __restrict__ biasWg,
    const uint32_t* __restrict__ negInfMask,
    const uint32_t* __restrict__ badHead,
    uint32_t* __restrict__ spBuf,
    int qLayout, int kT, int kvRg4, int H, int N, int tiles,
    int itemKind, int spDiag, int minKeep,
    uint32_t shKey, uint32_t shAll, int poolPct, int thrPct, float massFloor,
    const uint4* __restrict__ biasWg2 = nullptr, const uint32_t* __restrict__ negInfMask2 = nullptr, int nr = 1,
    SpXcTable xcTbl = {}, int xcArg = 0) {
#if SPSW_SM90
  const int tid  = (int)threadIdx.x;
  const int wg   = tid >> 7;      // 0 = hf0, 1 = hf1
  const int ltid = tid & 127;     // 0..127 inside WG
  const int lwarp = ltid >> 5, lane = ltid & 31, gid = lane >> 2, tid4 = lane & 3;
  const int warp = tid >> 5;      // 0..7 across CTA
  const int g8   = (int)blockIdx.x, h = (int)blockIdx.y;
  const int nLiveHf = (8 * g8 + 4 < N) ? 2 : 1;
  const int rowsQ = 2 * tiles;
  const bool qPacked  = (qLayout & 2) != 0;
  const bool qCompact = (qLayout & 64) != 0;
  const size_t qPosStride = qPacked ? 32u : (qCompact ? 128u : 1024u);
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const bool forceLast = (((N - 1) % 64) + 1) <= 48 && !(spDiag & 32);     // (#1270: tail optional)
  uint32_t* itemMaskG = spBuf + 16;

  constexpr int KST = (OPT && IS8) ? 3 : 2;
  union SmemU {
    struct {
      alignas(1024) uint8_t sK8[2][IS8 ? KST : 1][IS8 ? 2048 : 16];
      alignas(1024) half    sK16[2][IS8 ? 1 : KST][IS8 ? 8 : 2048];
    } k;
    float sW[2][32][32];
  };
  __shared__ alignas(1024) SmemU su;
  __shared__ float sLse[2][64][33];
  __shared__ float sTl[2][32];     // (#1270 guard)
  __shared__ float sAcc[2][32][32];     // (#1269 TEST: tile masses of the sampled rows of each half, summed)
  __shared__ uint32_t sBad;

  if (tid == 0) sBad = badHead[h];
  __syncthreads();

  auto wgSync = [&]() {
    if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
    else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
  };

  if (wg < nLiveHf) {
    const int rg = 2 * g8 + wg;
    uint32_t badBits = 0u;
   for (int si = 0; si < nr; ++si) {
    const int srw = 2 * si;
    if (rg * 4 + srw >= N) break;
    const int row = rg * 4 + srw;
    const int ph = (biasWg2 != nullptr) ? ((wg ^ si) & 1) : 0;
    const uint4* biasUse = ph ? biasWg2 : biasWg;
    const uint32_t* negUse = ph ? negInfMask2 : negInfMask;
    const uint8_t* qRowBase = qPacked
        ? (qU8 + ((size_t)h * (size_t)N + (size_t)row) * (size_t)N * 32u)
        : (qU8 + (size_t)row * (size_t)N * qPosStride + (size_t)h * 32u);
    const half* k16Qkvg = (!IS8 && !KSPEC)
        ? (reinterpret_cast<const half*>(kPtr) + (size_t)row * (size_t)N * 512u + 128u + (size_t)h * 32u)
        : nullptr;

    auto queryPos = [&](int m) -> int {
      if (m >= rowsQ) return N;
      const int q0 = (m >> 1) * 64;
      const int qc = (q0 + 64 <= N) ? 64 : (N - q0);
      const int ql = ((m & 1) * 2 + ph) * 16 + 8;
      return q0 + (ql < qc ? ql : (qc - 1));
    };

    uint32_t qa[IS8 ? 4 : 8];
    const int m0 = lwarp * 16 + gid;
    const int m1 = m0 + 8;
    const int qp0 = queryPos(m0);
    const int qp1 = queryPos(m1);
    if constexpr (IS8) {
      qa[0] = qa[1] = qa[2] = qa[3] = 0u;
      if (qp0 < N) { const uint32_t* p0 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp0 * qPosStride); qa[0] = p0[tid4]; qa[2] = p0[4 + tid4]; }
      if (qp1 < N) { const uint32_t* p1 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp1 * qPosStride); qa[1] = p1[tid4]; qa[3] = p1[4 + tid4]; }
    } else {
      auto cvt2 = [](uint16_t p2) -> uint32_t { uint32_t h2; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p2)); return h2; };
#pragma unroll
      for (int j = 0; j < 8; ++j) qa[j] = 0u;
      if (qp0 < N) {
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(qRowBase + (size_t)qp0 * qPosStride);
        qa[0] = cvt2(p0[tid4]); qa[2] = cvt2(p0[4+tid4]); qa[4] = cvt2(p0[8+tid4]); qa[6] = cvt2(p0[12+tid4]);
      }
      if (qp1 < N) {
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(qRowBase + (size_t)qp1 * qPosStride);
        qa[1] = cvt2(p1[tid4]); qa[3] = cvt2(p1[4+tid4]); qa[5] = cvt2(p1[8+tid4]); qa[7] = cvt2(p1[12+tid4]);
      }
    }

    auto loadKAsync = [&](int kt, int buf) {
      if constexpr (IS8) {
        const uint4* src = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(kPtr) + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)kt) * 16384u + (size_t)srw * 2048u);
        const int ks = ltid >> 1;
        const bool valid = (kt * 64 + ks < N);
        cpAsync16Z(&reinterpret_cast<uint4*>(su.k.sK8[wg][buf])[ltid], &src[ltid], valid ? 16 : 0);
      } else if constexpr (KSPEC) {
        const uint4* src = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(kPtr) + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)kt) * 8u + (size_t)(2 * srw)) * 4096u);
        uint4* dst = reinterpret_cast<uint4*>(su.k.sK16[wg][buf]);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid;
          const int ks = idx >> 2, c4 = idx & 3;
          const bool valid = (kt * 64 + ks < N);
          cpAsync16Z(&dst[ks * 4 + (c4 ^ ((ks >> 1) & 3))], &src[idx], valid ? 16 : 0);
        }
      } else {
        uint4* dst = reinterpret_cast<uint4*>(su.k.sK16[wg][buf]);
        const uint4* safeSrc = reinterpret_cast<const uint4*>(k16Qkvg);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid;
          const int ks = idx >> 2, c4 = idx & 3;
          const int pos = kt * 64 + ks;
          const bool valid = (pos < N);
          const uint4* src = valid ? (reinterpret_cast<const uint4*>(k16Qkvg + (size_t)pos * 512u) + c4) : safeSrc;
          cpAsync16Z(&dst[ks * 4 + (c4 ^ ((ks >> 1) & 3))], src, valid ? 16 : 0);
        }
      }
      cpAsyncCommit();
    };

    loadKAsync(0, 0);

    for (int kt = 0; kt < tiles; ++kt) {
      const int cur = (KST == 3) ? (kt % 3) : (kt & 1);
      const int nxt = (KST == 3) ? ((kt + 1) % 3) : (cur ^ 1);
      const size_t blkB = (size_t)h * (size_t)tiles + (size_t)kt;
      const uint4* bPtr = biasUse + blkB * 4u * 128u;
      uint32_t mInf = 0u;
      uint32_t d[16];
      if constexpr (OPT) {
        if (kt + 1 < tiles) loadKAsync(kt + 1, nxt);
        mInf = __ldg(&negUse[blkB * 128u + (size_t)ltid]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v = __ldg(&bPtr[c * 128 + ltid]);
          d[4*c + 0] = v.x; d[4*c + 1] = v.y; d[4*c + 2] = v.z; d[4*c + 3] = v.w;
        }
        if (kt + 1 < tiles) cpAsyncWait1();
        else                cpAsyncWait0();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wgSync();
      } else {
        if (kt + 1 < tiles) { loadKAsync(kt + 1, nxt); cpAsyncWait1(); }
        else                { cpAsyncWait0(); }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wgSync();
        mInf = __ldg(&negUse[blkB * 128u + (size_t)ltid]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v = __ldg(&bPtr[c * 128 + ltid]);
          d[4*c + 0] = v.x; d[4*c + 1] = v.y; d[4*c + 2] = v.z; d[4*c + 3] = v.w;
        }
      }

      const uint32_t kAddr = IS8 ? smemAddr(su.k.sK8[wg][cur]) : smemAddr(su.k.sK16[wg][cur]);
      const uint64_t bDesc0 = IS8 ? desc32(kAddr) : desc64(kAddr);
      const uint64_t bDesc1 = IS8 ? 0ull : desc64(kAddr + 32u);

      fenceR16(d);
      wgFence();
      if constexpr (IS8) {
        mmaS8(d, qa, bDesc0);
      } else {
        mmaS16(d, &qa[0], bDesc0);
        mmaS16(d, &qa[4], bDesc1);
      }
      wgCommit();
      wgWait0();
      fenceR16(d);

      __half2 hmx0 = *reinterpret_cast<__half2*>(&d[0]);
      __half2 hmx1 = *reinterpret_cast<__half2*>(&d[1]);
      bool live0, live1;
      if constexpr (OPT) {
        if (__all_sync(~0u, mInf == 0u)) {
          uint32_t bad0 = (d[0] & 0x7c007c00u) + 0x04000400u;
          uint32_t bad1 = (d[1] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
          for (int n8 = 1; n8 < 8; ++n8) {
            bad0 |= (d[2 * n8]     & 0x7c007c00u) + 0x04000400u;
            bad1 |= (d[2 * n8 + 1] & 0x7c007c00u) + 0x04000400u;
            hmx0 = __hmax2(hmx0, *reinterpret_cast<__half2*>(&d[2 * n8]));
            hmx1 = __hmax2(hmx1, *reinterpret_cast<__half2*>(&d[2 * n8 + 1]));
          }
          if ((m0 < rowsQ && (bad0 & 0x80008000u)) || (m1 < rowsQ && (bad1 & 0x80008000u))) badBits = 1u;
          live0 = true;
          live1 = true;
        } else {
          if (mInf != 0u) {
            constexpr uint32_t kNegInfH = 0xfc00u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const bool liveRow = ((i & 1) == 0) ? (m0 < rowsQ) : (m1 < rowsQ);
              const uint32_t b0 = (mInf >> (2 * i)) & 1u;
              const uint32_t b1 = (mInf >> (2 * i + 1)) & 1u;
              if (liveRow && (b0 | b1)) {
                if (b0) {
                  const uint32_t lo = d[i] & 0xffffu;
                  if (((lo & 0x7fffu) > 0x7c00u) || (lo == 0x7c00u)) badBits = 1u;
                  d[i] = (d[i] & 0xffff0000u) | kNegInfH;
                }
                if (b1) {
                  const uint32_t hi = d[i] >> 16;
                  if (((hi & 0x7fffu) > 0x7c00u) || (hi == 0x7c00u)) badBits = 1u;
                  d[i] = (d[i] & 0x0000ffffu) | (kNegInfH << 16);
                }
              }
            }
          }
          hmx0 = *reinterpret_cast<__half2*>(&d[0]);
          hmx1 = *reinterpret_cast<__half2*>(&d[1]);
          if (m0 < rowsQ) badBits |= isBadH2(d[0], mInf & 3u);
          if (m1 < rowsQ) badBits |= isBadH2(d[1], (mInf >> 2) & 3u);
#pragma unroll
          for (int n8 = 1; n8 < 8; ++n8) {
            if (m0 < rowsQ) badBits |= isBadH2(d[2 * n8],     (mInf >> (4 * n8)) & 3u);
            if (m1 < rowsQ) badBits |= isBadH2(d[2 * n8 + 1], (mInf >> (4 * n8 + 2)) & 3u);
            hmx0 = __hmax2(hmx0, *reinterpret_cast<__half2*>(&d[2 * n8]));
            hmx1 = __hmax2(hmx1, *reinterpret_cast<__half2*>(&d[2 * n8 + 1]));
          }
          live0 = wmax4(((~mInf) & 0x33333333u) ? 1.f : 0.f) > 0.f;
          live1 = wmax4(((~mInf) & 0xccccccccu) ? 1.f : 0.f) > 0.f;
        }
      } else {
        if (mInf != 0u) {
          constexpr uint32_t kNegInfH = 0xfc00u;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const bool liveRow = ((i & 1) == 0) ? (m0 < rowsQ) : (m1 < rowsQ);
            const uint32_t b0 = (mInf >> (2 * i)) & 1u;
            const uint32_t b1 = (mInf >> (2 * i + 1)) & 1u;
            if (liveRow && (b0 | b1)) {
              if (b0) {
                const uint32_t lo = d[i] & 0xffffu;
                if (((lo & 0x7fffu) > 0x7c00u) || (lo == 0x7c00u)) badBits = 1u;
                d[i] = (d[i] & 0xffff0000u) | kNegInfH;
              }
              if (b1) {
                const uint32_t hi = d[i] >> 16;
                if (((hi & 0x7fffu) > 0x7c00u) || (hi == 0x7c00u)) badBits = 1u;
                d[i] = (d[i] & 0x0000ffffu) | (kNegInfH << 16);
              }
            }
          }
        }
        hmx0 = *reinterpret_cast<__half2*>(&d[0]);
        hmx1 = *reinterpret_cast<__half2*>(&d[1]);
        if (m0 < rowsQ) badBits |= isBadH2(d[0], mInf & 3u);
        if (m1 < rowsQ) badBits |= isBadH2(d[1], (mInf >> 2) & 3u);
#pragma unroll
        for (int n8 = 1; n8 < 8; ++n8) {
          if (m0 < rowsQ) badBits |= isBadH2(d[2 * n8],     (mInf >> (4 * n8)) & 3u);
          if (m1 < rowsQ) badBits |= isBadH2(d[2 * n8 + 1], (mInf >> (4 * n8 + 2)) & 3u);
          hmx0 = __hmax2(hmx0, *reinterpret_cast<__half2*>(&d[2 * n8]));
          hmx1 = __hmax2(hmx1, *reinterpret_cast<__half2*>(&d[2 * n8 + 1]));
        }
        live0 = wmax4(((~mInf) & 0x33333333u) ? 1.f : 0.f) > 0.f;
        live1 = wmax4(((~mInf) & 0xccccccccu) ? 1.f : 0.f) > 0.f;
      }
      float2 fm0 = __half22float2(hmx0), fm1 = __half22float2(hmx1);
      float mx0 = wmax4(fmaxf(fm0.x, fm0.y));
      float mx1 = wmax4(fmaxf(fm1.x, fm1.y));
      const bool ok0 = live0 && !isnan(mx0) && !isinf(mx0);
      const bool ok1 = live1 && !isnan(mx1) && !isinf(mx1);
      if ((m0 < rowsQ && live0 && !ok0) || (m1 < rowsQ && live1 && !ok1)) badBits = 1u;
      __half2 hMx0 = __float2half2_rn(ok0 ? mx0 : 0.f);
      __half2 hMx1 = __float2half2_rn(ok1 ? mx1 : 0.f);

      __half2 hs0 = __float2half2_rn(0.f), hs1 = __float2half2_rn(0.f);
#pragma unroll
      for (int n8 = 0; n8 < 8; ++n8) {
        __half2 x0 = __hsub2(*reinterpret_cast<__half2*>(&d[2 * n8]),     hMx0);
        __half2 x1 = __hsub2(*reinterpret_cast<__half2*>(&d[2 * n8 + 1]), hMx1);
        if ((n8 & 1) == 0) {
          hs0 = __hadd2(hs0, ex2h2Sfu(x0));
          hs1 = __hadd2(hs1, ex2h2Sfu(x1));
        } else {
          hs0 = __hadd2(hs0, ex2h2FmaFast(x0));
          hs1 = __hadd2(hs1, ex2h2FmaFast(x1));
        }
      }
      float2 fs0 = __half22float2(hs0), fs1 = __half22float2(hs1);
      float s0 = wsum4(fs0.x + fs0.y);
      float s1 = wsum4(fs1.x + fs1.y);
      if (tid4 == 0) {
        sLse[wg][m0][kt] = (ok0 && s0 > 0.f) ? (mx0 + log2f(s0)) : -1e30f;
        sLse[wg][m1][kt] = (ok1 && s1 > 0.f) ? (mx1 + log2f(s1)) : -1e30f;
      }
      if constexpr (KST != 3) wgSync();
    }
    if constexpr (KST == 3) wgSync();
    for (int qt = lwarp; qt < tiles; qt += 4) {     // this row's tile masses, by the half's own four warps
      float myP = 0.f, tlm = 0.f;
      bool bad = false;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float lse = (lane < tiles) ? sLse[wg][qt * 2 + q][lane] : -1e30f;
        const float gmx = wmax32(lse);
        const float w = (lane < tiles && lse > -1e20f && gmx > -1e20f) ? exp2f(lse - gmx) : 0.f;
        const float z = wsum32(w);
        if (!(z > 0.f) || !(z < 1e30f)) bad = true;
        else { myP += w / z; tlm = fmaxf(tlm, __shfl_sync(~0u, w / z, tiles - 1)); }
      }
      if (bad) badBits = 1u;
      if (lane == 0) sTl[wg][qt] = si ? fmaxf(sTl[wg][qt], tlm) : tlm;     // (#1270 guard: largest tail share of any sample)
      const float acc = (si ? sAcc[wg][qt][lane] : 0.f) + myP;
      const bool lastRow = (si + 1 >= nr) || (rg * 4 + 2 * (si + 1) >= N);     // (AZ-AGY: scale the completed sum here, pool from sAcc)
      sAcc[wg][qt][lane] = lastRow ? ((si ? 0.25f : 0.5f) * acc) : acc;
    }
    wgSync();
   }
    if (badBits) atomicOr(&sBad, 1u);
  }
  __syncthreads();

  if (nLiveHf == 2 && poolPct > 0) {
    const float a = 0.01f * (float)poolPct;
    for (int qt = warp; qt < tiles; qt += 8) {
      const float x = sAcc[0][qt][lane], y = sAcc[1][qt][lane];
      sAcc[0][qt][lane] = a * x + (1.f - a) * y;
      sAcc[1][qt][lane] = a * y + (1.f - a) * x;
    }
    __syncthreads();
  }

  const float thr = 0.01f * (float)thrPct;
  const bool forceDense = (sBad != 0u) || (massFloor >= 1.f);
  // (bits 8..15 of xcArg, AF3_FL_SP_INTER_F: floor in pct for items whose queries lie in another chain than the row; bit 16 = WPP active)
  const int xcKeep = xcArg & 255;
  const float interFloor = 0.01f * (float)((xcArg >> 8) & 255);
  const uint8_t wppFlags = ((xcArg & 0x10000) != 0) ? xcTbl.wppFlags : 0u;
  auto calcInterQ = [&](int rg) -> uint32_t {
    const uint8_t rc = xcTbl.rgChain[rg];
    const bool cross = (lane < tiles) && (rc >= 31u || xcTbl.tileChains[lane] != (1u << rc));
    return __ballot_sync(~0u, cross);
  };
  auto pickMask = [&](float myP, uint32_t fMask, bool all, uint32_t xcMask, uint32_t interM, int start, int width, int halfId) -> uint32_t {
    const uint32_t itemQ = ((1u << width) - 1u) << start;
    const uint32_t interQ = (interFloor > massFloor) ? (interM & itemQ & fullM) : 0u;
    const bool wppBit0 = (wppFlags & 1u) != 0u;
    const float massFloorI = (!wppBit0 && interQ != 0u) ? interFloor : massFloor;
    if (forceDense || all || (interFloor >= 1.f && interQ != 0u)) return fullM;
    const float pSum = wsum32(myP);
    myP = (pSum > 0.f) ? (myP / pSum) : ((lane < tiles) ? (1.f / (float)tiles) : 0.f);
    uint32_t m = fMask & fullM;
    float kept = wsum32(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? myP : 0.f);
    const uint32_t xcAvail = (xcKeep > 0) ? (xcMask & ~fMask & fullM) : 0u;
    const float xcMul = (xcKeep > 0 && ((xcAvail >> lane) & 1u) != 0u) ? (1.f + 0.5f * (float)xcKeep) : 1.f;
    const float rankP = myP * xcMul;
    const bool custom = IS8 && ((minKeep >> 16) & 15) == 5;
    const int flex = custom ? (minKeep >> 20) - 1 : -1;
    const bool allowTwo = custom && spDiag == (2 | 96 | 128);
    const uint32_t physicalLast = 1u << (tiles - 1);
    while ((kept < massFloorI || __popc(m) < minKeep || thrPct > 0) && m != fullM) {
      const bool tryTwo = allowTwo && __popc(m) == 2 && !(m & physicalLast);
      bool covered = false;
      if (custom && (tryTwo || __popc(m) >= 3)) {
        if (!tryTwo && __popc(m) >= (minKeep & 255)) break;
        // Check each represented query tile, including both halves of a P8 item.
        float worst = 1.f;
        for (int q = start; q < start + width && q < tiles; ++q) {
          const float p = sAcc[halfId < 0 ? 0 : halfId][q][lane];
          worst = fminf(worst, wsum32(((m >> lane) & 1u) ? p : 0.f));
          if (flex >= 0 && halfId < 0 && nLiveHf == 2)
            worst = fminf(worst, wsum32(((m >> lane) & 1u) ? sAcc[1][q][lane] : 0.f));
        }
        if (tryTwo) {
          if (worst >= 0.01f * float((minKeep >> 8) & 127)) break;
        } else {
          covered = worst >= massFloor;
          if (covered && flex <= 0) break;
        }
      }
      const bool av = (lane < tiles) && (((m >> lane) & 1u) == 0u);
      // The cross-chain boost affects ranking only, not normalized mass.
      if (covered && !__any_sync(~0u, av && myP * (float)tiles >= 0.01f * (float)flex)) break;
      const uint32_t cu = (av && rankP > 0.f) ? __float_as_uint(rankP) : 0u;
      uint32_t bu;
      asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(bu) : "r"(cu));
      const uint32_t tie = __ballot_sync(~0u, av && cu == bu);
      if (!tie) break;
      const int pick = __ffs((int)tie) - 1;
      const float bestRankV = (bu > 0u) ? __uint_as_float(bu) : 0.f;
      const float trueV = __shfl_sync(~0u, myP, pick);
      if (thrPct > 0 && kept >= massFloorI && __popc(m) >= minKeep && bestRankV * (float)tiles < thr) break;
      m |= (1u << pick);
      if (trueV > 0.f) kept += trueV;
    }
    if (wppBit0 && interQ != 0u && m != fullM) {
      const int qEnd = (start + width < tiles) ? (start + width) : tiles;
      for (int q = start; q < qEnd && m != fullM; ++q) {
        if (!((interQ >> q) & 1u)) continue;
        float pq = (lane < tiles) ? sAcc[halfId < 0 ? 0 : halfId][q][lane] : 0.f;
        if (halfId < 0 && nLiveHf == 2 && lane < tiles) pq += sAcc[1][q][lane];
        const float pqSum = wsum32(pq);
        if (!(pqSum > 0.f)) continue;
        pq /= pqSum;
        float kq = wsum32((((m >> lane) & 1u) != 0u) ? pq : 0.f);
        while (kq < interFloor && m != fullM) {
          const bool av = (lane < tiles) && (((m >> lane) & 1u) == 0u);
          const float rq = pq * xcMul;
          const uint32_t cu = (av && rq > 0.f) ? __float_as_uint(rq) : 0u;
          uint32_t bu;
          asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(bu) : "r"(cu));
          if (bu == 0u) break;
          const uint32_t tie = __ballot_sync(~0u, av && cu == bu);
          if (!tie) break;
          const int pick = __ffs((int)tie) - 1;
          m |= (1u << pick);
          const float tv = __shfl_sync(~0u, pq, pick);
          if (tv > 0.f) kq += tv;
        }
      }
    }
    if ((wppFlags & 2u) && xcTbl.nPoly >= 2u && m != fullM) {
      const int nPoly = (int)xcTbl.nPoly;
      const float minPThr = 0.01f * (float)xcTbl.wppMinP;
      const float pfFrac = 0.01f * (float)xcTbl.wppPfPct;
      for (int c = 0; c < nPoly && m != fullM; ++c) {
        const uint32_t cMask = xcTbl.polyTiles[c] & fullM;
        if (!cMask) continue;
        const bool inC = ((cMask >> lane) & 1u) != 0u;
        const float cP = inC ? myP : 0.f;
        if ((m & cMask) == 0u) {
          const uint32_t cu = (inC && myP > 0.f) ? __float_as_uint(myP) : 0u;
          uint32_t bu;
          asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(bu) : "r"(cu));
          const float bestV = (bu > 0u) ? __uint_as_float(bu) : 0.f;
          if (xcTbl.wppMinP == 0u || bestV * (float)tiles >= minPThr) {
            const int pick = (bu > 0u) ? (__ffs((int)__ballot_sync(~0u, inC && cu == bu)) - 1)
                                       : (__ffs((int)cMask) - 1);
            m |= (1u << pick);
          }
        }
        if (xcTbl.wppPfPct > 0u) {
          const float cSum = wsum32(cP);
          if (cSum >= 0.015f) {
            float cKept = wsum32((((m & cMask) >> lane) & 1u) ? myP : 0.f);
            const float cTarget = pfFrac * cSum;
            while (cKept < cTarget && (m & cMask) != cMask) {
              const bool avC = inC && (((m >> lane) & 1u) == 0u);
              const uint32_t cu = (avC && myP > 0.f) ? __float_as_uint(myP) : 0u;
              uint32_t bu;
              asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(bu) : "r"(cu));
              if (bu == 0u) break;
              const uint32_t tie = __ballot_sync(~0u, avC && cu == bu);
              if (!tie) break;
              const int pick = __ffs((int)tie) - 1;
              m |= (1u << pick);
              const float tv = __shfl_sync(~0u, myP, pick);
              if (tv > 0.f) cKept += tv;
            }
          }
        }
      }
    }
    if (__popc(m) < 3 && !(allowTwo && __popc(m) == 2 && !(m & physicalLast)))
      m = (m | 7u) & fullM;
    return m & fullM;
  };

  int nItems = 0, nTrip = 0, nPair = 0;
  if (itemKind == 0) { nPair = (3 - (tiles % 3)) % 3; nTrip = (tiles - 2 * nPair) / 3; nItems = nTrip + nPair; }
  else if (itemKind == 1) { nPair = (4 - (tiles % 4)) % 4; nTrip = (tiles - 3 * nPair) / 4; nItems = nTrip + nPair; }
  else { nTrip = tiles / 4; nItems = nTrip + 1; }

  for (int it = warp; it < nItems; it += 8) {
    int qt0 = 0, nq = 0; bool isP8 = false;
    if (itemKind == 0) { if (it < nTrip) { qt0 = it * 3; nq = 3; } else { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; } }
    else if (itemKind == 1) { if (it < nTrip) { qt0 = it * 4; nq = 4; } else { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; } }
    else if (itemKind == 2) { if (it < nTrip) { qt0 = it * 4; nq = 4; } else { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; } }
    else { if (it < nTrip - 1) { qt0 = it * 4; nq = 4; } else if (it == nTrip - 1) { qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; } else { qt0 = tiles - 3; nq = 3; } }

    uint32_t fBase = shKey, qBits = 0u;
    for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
      qBits |= (1u << q);
      if (spDiag & 1) fBase |= (1u << q);
      if (spDiag & 4) { if (q > 0) fBase |= (1u << (q - 1)); if (q + 1 < tiles) fBase |= (1u << (q + 1)); }
    }
    const uint32_t rBits = (1u << ((8 * g8) >> 6)) | ((8 * g8 + 4 < N) ? (1u << ((8 * g8 + 4) >> 6)) : 0u);
    const bool all = ((qBits | rBits) & shAll) != 0u;
    if (forceLast) fBase |= (1u << (tiles - 1));
    if ((((N - 1) % 64) + 1) <= 48 && (spDiag & 96) == 96) {     // (#1270 guard, ChatGPT)
      float tlI = 0.f;
      for (int hf2 = 0; hf2 < nLiveHf; ++hf2) for (int q = qt0; q < qt0 + nq && q < tiles; ++q) tlI = fmaxf(tlI, sTl[hf2][q]);
      if (tlI * (float)tiles >= 0.5f * thr) fBase |= (1u << (tiles - 1));
    }

    const int nSub = isP8 ? 1 : nLiveHf;
    for (int sub = 0; sub < nSub; ++sub) {
      const int halfId = isP8 ? -1 : sub;
      float myP = 0.f;
      if (lane < tiles) {
        if (isP8) {
          for (int hf = 0; hf < nLiveHf; ++hf)
            for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
              myP += sAcc[hf][q][lane];
        } else {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
            myP += sAcc[sub][q][lane];
        }
      }
      uint32_t fMask = fBase;
      if (spDiag & 2) {
        if (isP8) {
          const int rt0 = (8 * g8) >> 6;
          if (rt0 < tiles) fMask |= (1u << rt0);
          if (spDiag & 8) { if (rt0 > 0) fMask |= (1u << (rt0 - 1)); if (rt0 + 1 < tiles) fMask |= (1u << (rt0 + 1)); }
          if (8 * g8 + 4 < N) {
            const int rt1 = (8 * g8 + 4) >> 6;
            if (rt1 < tiles) fMask |= (1u << rt1);
            if (spDiag & 8) { if (rt1 > 0) fMask |= (1u << (rt1 - 1)); if (rt1 + 1 < tiles) fMask |= (1u << (rt1 + 1)); }
          }
        } else {
          const int rt = ((2 * g8 + sub) * 4) >> 6;
          if (rt < tiles) fMask |= (1u << rt);
          if (spDiag & 8) { if (rt > 0) fMask |= (1u << (rt - 1)); if (rt + 1 < tiles) fMask |= (1u << (rt + 1)); }
        }
      }
      uint32_t xcM = 0u, interM = 0u;
      if (xcKeep > 0) {
        xcM = isP8 ? (xcTbl.cross[(8 * g8) >> 6] | ((8 * g8 + 4 < N) ? xcTbl.cross[(8 * g8 + 4) >> 6] : 0u))
                   : xcTbl.cross[((2 * g8 + sub) * 4) >> 6];
      }
      if (interFloor > 0.f) {
        if (wppFlags & 1u) {
          interM = isP8 ? (calcInterQ(2 * g8) | ((nLiveHf == 2) ? calcInterQ(2 * g8 + 1) : 0u))
                        : calcInterQ(2 * g8 + sub);
        } else {
          interM = isP8 ? (xcTbl.inter[(8 * g8) >> 6] | ((8 * g8 + 4 < N) ? xcTbl.inter[(8 * g8 + 4) >> 6] : 0u))
                        : xcTbl.inter[((2 * g8 + sub) * 4) >> 6];
        }
      }
      const uint32_t m = pickMask(myP, fMask, all, xcM, interM, qt0, nq, halfId);
      if (lane == 0) {
        if (isP8) {
          for (int hf = 0; hf < nLiveHf; ++hf) {
            uint32_t* dst = itemMaskG + ((2 * g8 + hf) * H + h) * 32;
            for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
          }
        } else {
          uint32_t* dst = itemMaskG + ((2 * g8 + sub) * H + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    spBuf[0] = 2u; spBuf[1] = (uint32_t)spDiag; spBuf[2] = (uint32_t)tiles; spBuf[3] = (uint32_t)H;
    spBuf[4] = 0u; spBuf[5] = 0u; spBuf[6] = 0u;
  }
#else
  (void)qU8; (void)kPtr; (void)biasWg; (void)negInfMask; (void)badHead; (void)spBuf;
  (void)qLayout; (void)kT; (void)kvRg4; (void)H; (void)N; (void)tiles;
  (void)itemKind; (void)spDiag; (void)minKeep; (void)shKey; (void)shAll;
  (void)poolPct; (void)thrPct; (void)massFloor;
#endif
}

struct SoftWgState {
  bool inited = false;
  uint4* dBiasWg = nullptr;
  uint32_t* dNegInfMask = nullptr;
  uint4* dBiasWg2 = nullptr;
  uint32_t* dNegInfMask2 = nullptr;
  uint32_t* dBadHead = nullptr;

  bool ensureAlloc(cudaStream_t stream) {
    if (inited) return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return false;
    }
    const size_t biasBytes = 4u * 32u * 4u * 128u * 16u;  // 1 MiB
    const size_t maskBytes = 4u * 32u * 128u * sizeof(uint32_t);  // 64 KiB
    auto fail = [&]() {
      if (dBiasWg) { (void)cudaFree(dBiasWg); dBiasWg = nullptr; }
      if (dNegInfMask) { (void)cudaFree(dNegInfMask); dNegInfMask = nullptr; }
      if (dBadHead) { (void)cudaFree(dBadHead); dBadHead = nullptr; }
      if (dBiasWg2) { (void)cudaFree(dBiasWg2); dBiasWg2 = nullptr; }
      if (dNegInfMask2) { (void)cudaFree(dNegInfMask2); dNegInfMask2 = nullptr; }
      (void)cudaGetLastError();
      return false;
    };
    if (cudaMalloc(&dBiasWg, biasBytes) != cudaSuccess) return fail();
    if (cudaMemsetAsync(dBiasWg, 0, biasBytes, stream) != cudaSuccess) return fail();
    if (cudaMalloc(&dNegInfMask, maskBytes) != cudaSuccess) return fail();
    if (cudaMemsetAsync(dNegInfMask, 0, maskBytes, stream) != cudaSuccess) return fail();
    if (cudaMalloc(&dBadHead, 4 * sizeof(uint32_t)) != cudaSuccess) return fail();
    if (cudaMalloc(&dBiasWg2, biasBytes) != cudaSuccess) return fail();
    if (cudaMemsetAsync(dBiasWg2, 0, biasBytes, stream) != cudaSuccess) return fail();
    if (cudaMalloc(&dNegInfMask2, maskBytes) != cudaSuccess) return fail();
    if (cudaMemsetAsync(dNegInfMask2, 0, maskBytes, stream) != cudaSuccess) return fail();
    inited = true;
    return true;
  }
};

}  // namespace spsw

extern "C" void spSoftSetInterMasks(const uint32_t* m) { for (int i = 0; i < 32; ++i) spsw::gXcTbl.inter[i] = m[i]; }
extern "C" void spSoftSetWppTable(
    const uint32_t* tileChains, const uint32_t* polyTiles, int nPoly,
    const uint8_t* rgChain, int nRg, uint8_t wppFlags, uint8_t wppPfPct, uint8_t wppMinP) {
  for (int i = 0; i < 32; ++i) spsw::gXcTbl.tileChains[i] = tileChains ? tileChains[i] : 0u;
  const int np = (polyTiles && nPoly > 0) ? (nPoly < 16 ? nPoly : 16) : 0;
  for (int i = 0; i < 16; ++i) spsw::gXcTbl.polyTiles[i] = (i < np) ? polyTiles[i] : 0u;
  const int nr = (rgChain && nRg > 0) ? (nRg < 512 ? nRg : 512) : 0;
  for (int i = 0; i < 512; ++i) spsw::gXcTbl.rgChain[i] = (i < nr) ? rgChain[i] : 0xFFu;
  spsw::gXcTbl.nPoly = (uint8_t)np;
  spsw::gXcTbl.wppFlags = wppFlags;
  spsw::gXcTbl.wppPfPct = wppPfPct;
  spsw::gXcTbl.wppMinP = wppMinP;
}
extern "C" void spSoftSetXcMasks(const uint32_t* crossMasks, int xcKeep) {
  if (crossMasks) {
    for (int i = 0; i < 32; ++i) spsw::gXcTbl.cross[i] = crossMasks[i];
  } else {
    for (int i = 0; i < 32; ++i) spsw::gXcTbl.cross[i] = 0u;
  }
  spsw::gXcKeep = xcKeep;
}

extern "C" void spSoftSetXcActive(int xcKeep) {
  spsw::gXcActive = xcKeep;
}

extern "C" bool spSoftWgmmaSelect(
    const void* smpPtr,
    const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4,
    uint32_t* spBuf,
    int n, int heads, int spDiag, int minKeep,
    uint32_t shKey, uint32_t shAll,
    int poolPct, int thrPct, float massFloor, float qkScale,
    bool is8, cudaStream_t stream, int nr, int stag) {
  static const int mode = getenv("AF3_FL_SP_SOFT_WGMMA") ? atoi(getenv("AF3_FL_SP_SOFT_WGMMA")) : 1;
  if (mode <= 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> devOk[16];
  int okState = devOk[dev].load(std::memory_order_relaxed);
  if (okState == 0) {
    int maj = 0, min = 0;
    cudaFuncAttributes attr{};
    const bool ok =
        (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
        (maj == 9 && min == 0) &&
        (cudaFuncGetAttributes(&attr, spsw::spSoftWgmma2WgFusedK<true, true>) == cudaSuccess) &&
        (attr.binaryVersion == 90) &&
        (attr.sharedSizeBytes >= 16384);
    if (!ok) (void)cudaGetLastError();
    okState = ok ? 1 : -1;
    devOk[dev].store(okState, std::memory_order_relaxed);
  }
  if (okState <= 0) return false;

  const int tiles = (n + 63) / 64;
  const bool kSpec = (qLayout & 8) != 0;
  const bool layoutOk = is8 ? kSpec : (((qLayout & 4) != 0) && ((qLayout & 16) != 0));
  const bool eligible = (smpPtr && qPtr && kPtr && spBuf &&
                         heads == 4 && tiles >= 4 && tiles <= 32 && n <= 2048 &&
                         fabsf(qkScale - 1.0f) < 1e-6f && layoutOk);
  if (!eligible) return false;

  static thread_local spsw::SoftWgState st[16];
  if (!st[dev].ensureAlloc(stream)) return false;

  const int g8Cnt = (n + 7) / 8;
  const int kT = kInfo >> 4;
  const int itemKind = kInfo & 15;
  const uint32_t* biasBadG = spBuf + 65568u + 4096u;
  const int effMinKeep = (minKeep > 3) ? minKeep : 3;

  const bool two = nr == 2, stg = two && stag != 0;     // (fable #1269 TEST)
  spsw::repackSmpToBiasWgK<<<dim3((unsigned)tiles, (unsigned)heads, stg ? 2u : 1u), 128, 0, stream>>>(
      static_cast<const half*>(smpPtr), biasBadG,
      reinterpret_cast<uint32_t*>(st[dev].dBiasWg), st[dev].dNegInfMask, st[dev].dBadHead, n, tiles,
      reinterpret_cast<uint32_t*>(st[dev].dBiasWg2), st[dev].dNegInfMask2);
  const uint4* b2 = stg ? st[dev].dBiasWg2 : nullptr; const uint32_t* m2 = stg ? st[dev].dNegInfMask2 : nullptr; const int nrK = two ? 2 : 1;

  static const bool spswOpt = !(getenv("AF3_SPSW_OPT") && !atoi(getenv("AF3_SPSW_OPT")));
  const uint8_t* qU8 = static_cast<const uint8_t*>(qPtr);
  const spsw::SpXcTable xcT = (is8 && spsw::gXcKeep > 0 && spsw::gXcActive > 0) ? spsw::gXcTbl : spsw::SpXcTable{};
  const int xcK = (is8 && spsw::gXcKeep > 0 && spsw::gXcActive > 0) ? spsw::gXcActive : 0;
  if (is8) {
    if (spswOpt) {
      spsw::spSoftWgmma2WgFusedK<true, true, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qU8, kPtr, st[dev].dBiasWg, st[dev].dNegInfMask, st[dev].dBadHead, spBuf, qLayout, kT, kvRg4, heads, n, tiles,
          itemKind, spDiag, effMinKeep, shKey, shAll, poolPct, thrPct, massFloor, b2, m2, nrK, xcT, xcK);
    } else {
      spsw::spSoftWgmma2WgFusedK<true, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qU8, kPtr, st[dev].dBiasWg, st[dev].dNegInfMask, st[dev].dBadHead, spBuf, qLayout, kT, kvRg4, heads, n, tiles,
          itemKind, spDiag, effMinKeep, shKey, shAll, poolPct, thrPct, massFloor, b2, m2, nrK, xcT, xcK);
    }
  } else if (kSpec) {
    if (spswOpt) {
      spsw::spSoftWgmma2WgFusedK<false, true, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qU8, kPtr, st[dev].dBiasWg, st[dev].dNegInfMask, st[dev].dBadHead, spBuf, qLayout, kT, kvRg4, heads, n, tiles,
          itemKind, spDiag, effMinKeep, shKey, shAll, poolPct, thrPct, massFloor, b2, m2, nrK, spsw::SpXcTable{}, 0);
    } else {
      spsw::spSoftWgmma2WgFusedK<false, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qU8, kPtr, st[dev].dBiasWg, st[dev].dNegInfMask, st[dev].dBadHead, spBuf, qLayout, kT, kvRg4, heads, n, tiles,
          itemKind, spDiag, effMinKeep, shKey, shAll, poolPct, thrPct, massFloor, b2, m2, nrK, spsw::SpXcTable{}, 0);
    }
  } else {
    spsw::spSoftWgmma2WgFusedK<false, false><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qU8, kPtr, st[dev].dBiasWg, st[dev].dNegInfMask, st[dev].dBadHead, spBuf, qLayout, kT, kvRg4, heads, n, tiles,
        itemKind, spDiag, effMinKeep, shKey, shAll, poolPct, thrPct, massFloor, b2, m2, nrK, spsw::SpXcTable{}, 0);
  }
  return true;
}
// === END SP_SOFT_WGMMA_C354 ===
#include "toma2_anchor.cuh"
