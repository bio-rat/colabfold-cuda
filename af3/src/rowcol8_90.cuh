// rowcol8_90.cuh — 8a2 Same-Copy Parallel Row + Col TriAttn (AF3_ROWCOL8=1, default OFF)
// K1-col: ginColOnly90K8     - 4-WG (512 thr, 181.4 KiB SMEM, 0 CTA syncthreads in loop),
//                              reads Z_2 once in native col-major (j, i0..i0+63) order via double-buffered
//                              sP[4][2] (reused as sY), resident int8 Q/K/V/Bias weights (50 KiB),
//                              100% coalesced TMA Q8 + KV8P K8/V8T + coalesced biasT + optional LM64.
// K2a: goutTrans3K8Both      - 3-CWG + 1-PWG (512 thr), +0 B extra SMEM (LayT3W2: colO+rowO in 16 KiB XY_O,
//                              Wg_row/Wout_row prepended to 32 KiB WR_O ring), single zero-sum folded LN(Z_2),
//                              Z_3 = Z_2 + dZ_row + dZ_col -> LN_trans + W1 + resident W2 -> Z_4.
// K2b: goutTrans3TinE8KBoth  - Same +0 B extra SMEM on LayT3W2Tin with FUSE_TIN8 100% preserved
//                              (7-step WR_O ring: [Wg_row,Wout_row] -> 4x W1 -> 2x W_tin + inline LNH).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "zstream.cuh"

#ifndef AF3_GT3_GSC
#define AF3_GT3_GSC 0.03125f
#endif
#ifndef AF3_GT3_TSC
#define AF3_GT3_TSC 0.03125f
#endif

namespace rowcol8_90 {

constexpr int C = 128;
constexpr int KS = 8;

struct ParamsGC8 {
  CUtensorMap mp;       // pair Z_2 bf16/f16 [n][n][128]: box {64, 1, 64}, SWIZZLE_128B
  CUtensorMap mwqkv;    // int8 [384][128] (Q, K, V): box {128, 128, 1}, SWIZZLE_128B
  CUtensorMap mo8;      // col Q8: qPk ? map4 {32,64,1,4} SW32 : map3 {128,64,1} SW128
  CUtensorMap mk8t;     // col KV8P K: map3 uint32 {128, 32*RT, 4} box {128, 4, 4} SW_NONE
  CUtensorMap mv8t;     // col KV8P V^T: map3 uint32 {512, 8*RT, 4} box {128, 4, 4} SW_NONE
  const int8_t* wbKm;   // [4][128] int8 bias weights (permuted)
  const float* dSc;     // [16] float group scales (0..3 Q, 4..7 K, 8..11 V, 12..15 Bias)
  half* bias;           // [4][n][stride] half
  uint8_t* lmKvDst;     // optional SPARSE_PASS landmark KV buffer [4][lmRg4][16384]
  unsigned* pvOvf;      // overflow flag pointer
  uint64_t qkvProp;     // L2 cache hint property for Q8 store
  int n, T, tiles, stride, lmRg4;
  float q8s;            // 0.25f * qs
  uint8_t kvrnd8;       // #1163 analytic truncation mode
  bool qPk, swap;       // qPk: packed 4D Q8; swap: true => [h][i][j], false (biasT) => [h][j][i] coalesced
};

struct ParamsGT3B8 {
  CUtensorMap mx, mp, mw, mwg, m1p, m2e;
  CUtensorMap m2, mwRow, mwgRow;
  CUtensorMap mxEdge, mpEdge, m2Edge;
  const float *gmT, *btT;
  unsigned *pvOvf;
  uint64_t xProp, pOutProp;
  int n, a0, tilesRow, tiles, pairs, narrow;
  int bodyTiles, er, esub;
  float eps, inv1, inv2;
  float e8hgCol, e8ioCol, e8hgRow, e8ioRow;
  float pOutFrac;
  bool prePair;
};

struct ParamsGT3TinB8 {
  CUtensorMap mx, mp, mw, mwg, m1p, m2e;
  CUtensorMap m2, mwRow, mwgRow;
  CUtensorMap mwtin, ma, mb;
  CUtensorMap mxEdge, mpEdge, m2Edge, maEdge, mbEdge;
  const float *gmT, *btT;
  const float *mask, *i8A, *i8B;
  const uint4 *lnhW;
  float *lnhOut;
  unsigned *pvOvf;
  long long lnhStride;
  uint64_t xProp, pOutProp;
  int n, a0, tilesRow, tiles, pairs, narrow;
  int bodyTiles, er, esub;
  int lnhHalf, Lp, i8t;
  float eps, inv1, inv2;
  float e8hgCol, e8ioCol, e8hgRow, e8ioRow;
  bool prePair;
};

inline bool genieOn() {
  static const bool on = !(getenv("AF3_ROWCOL8_GENIE") && atoi(getenv("AF3_ROWCOL8_GENIE")) == 0);
  return on;
}

#if defined(AF3_ROWCOL8_COMPILE_TU) || !__has_include("rowcol8_90_ext.flag")

#if defined(AF3_ROWCOL8_COMPILE_TU)
#define RC8_LINK
#else
#define RC8_LINK inline
#endif

namespace detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define RC8_SM90 1
#else
#define RC8_SM90 0
#endif

#if RC8_SM90
#define RC8_PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define RC8_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define RC8_PDL_WAIT()
#define RC8_PDL_TRIGGER()
#endif

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t packH(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float bflo(uint32_t u) {
  __nv_bfloat16 b = __low2bfloat16(*reinterpret_cast<const __nv_bfloat162*>(&u));
  return __bfloat162float(b);
}
__device__ __forceinline__ float bfhi(uint32_t u) {
  __nv_bfloat16 b = __high2bfloat16(*reinterpret_cast<const __nv_bfloat162*>(&u));
  return __bfloat162float(b);
}
__device__ __forceinline__ uint64_t desc128(uint32_t sAddr) {
  return (uint64_t)((sAddr >> 4) & 0x3FFF) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t expCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

#if RC8_SM90
__device__ __forceinline__ uint64_t l2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
__device__ __forceinline__ uint64_t pairOutPol(uint64_t prop, float frac) {
  uint64_t pol = l2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
__device__ __forceinline__ void barInit(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nL_rc8_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra L_rc8_%=;\n}\n"
               :: "r"(su(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void barSync(int id) {
  asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma3Hint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma3Store(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma4Store(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void tma5Store(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, int c3, int c4) {
  asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5, %6}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4) : "memory");
}
__device__ __forceinline__ void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma4StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, int c3, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}
__device__ __forceinline__ void stGlobalWbV4(void* dst, uint4 v) {
  asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stGlobalWbU8(void* dst, uint32_t v) {
  asm volatile("st.global.wb.u8 [%0], %1;\n" :: "l"(dst), "r"(v) : "memory");
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

__device__ __forceinline__ void fenceR4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
__device__ __forceinline__ void fenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void fenceS64(int32_t (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void fenceS4(int32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
__device__ __forceinline__ uint32_t e8x2f(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t e8x2h(uint32_t h2) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t packS8x4(float a, float b, float c, float d, float rS, float mS) {
  constexpr float MAGIC = 12582912.f;
  const uint32_t u0 = __float_as_uint(fmaf(a, rS, mS) + MAGIC);
  const uint32_t u1 = __float_as_uint(fmaf(b, rS, mS) + MAGIC);
  const uint32_t u2 = __float_as_uint(fmaf(c, rS, mS) + MAGIC);
  const uint32_t u3 = __float_as_uint(fmaf(d, rS, mS) + MAGIC);
  return __byte_perm(__byte_perm(u0, u1, 0x0040u), __byte_perm(u2, u3, 0x0040u), 0x5410u);
}

// GENIE #8175981180 wgmma-arbitration-friendly moments: on f16 stream (zs::F16), pairs 2x f16x2
// via HADD2 (max 2*10.8k = 21.6k << 65504, exact no-overflow) cutting FP32 FADD arbitration by 2x
// with zero fallback branch; on bf16 stream, #433 bf16x2 HADD2/HFMA2.
template <bool GENIE>
__device__ __forceinline__ void tileMoments16(const uint32_t (&x0)[16], const uint32_t (&x1)[16],
                                              float& s0, float& s1, float& q0, float& q1) {
  if constexpr (GENIE && zs::F16) {
    s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; nb += 2) {
      const __half2 h0a = *reinterpret_cast<const __half2*>(&x0[nb]);
      const __half2 h0b = *reinterpret_cast<const __half2*>(&x0[nb + 1]);
      const __half2 h1a = *reinterpret_cast<const __half2*>(&x1[nb]);
      const __half2 h1b = *reinterpret_cast<const __half2*>(&x1[nb + 1]);
      const float2 ps0 = __half22float2(__hadd2(h0a, h0b));
      const float2 ps1 = __half22float2(__hadd2(h1a, h1b));
      s0 += ps0.x + ps0.y;
      s1 += ps1.x + ps1.y;
      const float2 f0a = __half22float2(h0a), f0b = __half22float2(h0b);
      const float2 f1a = __half22float2(h1a), f1b = __half22float2(h1b);
      q0 = fmaf(f0a.x, f0a.x, fmaf(f0a.y, f0a.y, fmaf(f0b.x, f0b.x, fmaf(f0b.y, f0b.y, q0))));
      q1 = fmaf(f1a.x, f1a.x, fmaf(f1a.y, f1a.y, fmaf(f1b.x, f1b.x, fmaf(f1b.y, f1b.y, q1))));
    }
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
    q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  } else if constexpr (GENIE && !zs::F16) {
    __nv_bfloat162 sa0 = __float2bfloat162_rn(0.f), qa0 = sa0;
    __nv_bfloat162 sa1 = sa0, qa1 = sa0;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(&x0[nb]);
      const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(&x1[nb]);
      sa0 = __hadd2(sa0, u0); qa0 = __hfma2(u0, u0, qa0);
      sa1 = __hadd2(sa1, u1); qa1 = __hfma2(u1, u1, qa1);
    }
    const float2 fs0 = __bfloat1622float2(sa0), fq0 = __bfloat1622float2(qa0);
    const float2 fs1 = __bfloat1622float2(sa1), fq1 = __bfloat1622float2(qa1);
    s0 = fs0.x + fs0.y; q0 = fq0.x + fq0.y;
    s1 = fs1.x + fs1.y; q1 = fq1.x + fq1.y;
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
    q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  } else {
    s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float a = zs::lo(x0[nb]), b = zs::hi(x0[nb]), c = zs::lo(x1[nb]), d = zs::hi(x1[nb]);
      s0 += a + b; s1 += c + d;
      q0 = fmaf(a, a, fmaf(b, b, q0)); q1 = fmaf(c, c, fmaf(d, d, q1));
    }
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
    q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  }
}

template <int OFF, int SD>
__device__ __forceinline__ void mma128e8h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void chainE8_128h(uint32_t (&d)[32], const uint32_t (&a)[4][4], uint32_t lo, uint32_t hi) {
  mma128e8h<0, 0>(d, a[0], lo, hi);  mma128e8h<32, 1>(d, a[1], lo, hi);
  mma128e8h<64, 1>(d, a[2], lo, hi); mma128e8h<96, 1>(d, a[3], lo, hi);
}
__device__ __forceinline__ void downFirstE8h0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %38, 0;\n.reg .b64 ds;\nmov.b64 ds, {%36, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, keep, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(j));
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaS8_128(int32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void chainS8_128(int32_t (&acc)[64], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  mmaS8_128<0, 0>(acc, a8[0], lo, hi);  mmaS8_128<32, 1>(acc, a8[1], lo, hi);
  mmaS8_128<64, 1>(acc, a8[2], lo, hi); mmaS8_128<96, 1>(acc, a8[3], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaS8_8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void chainS8_8(int32_t (&acc)[4], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  mmaS8_8<0, 0>(acc, a8[0], lo, hi);  mmaS8_8<32, 1>(acc, a8[1], lo, hi);
  mmaS8_8<64, 1>(acc, a8[2], lo, hi); mmaS8_8<96, 1>(acc, a8[3], lo, hi);
}

__device__ __forceinline__ void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
__device__ __forceinline__ void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
__device__ __forceinline__ void ldTile128E8Raw(uint32_t (&e0)[8], uint32_t (&e1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ch = (uint32_t)(2 * k) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(e0[2 * k]), "=r"(e1[2 * k]), "=r"(e0[2 * k + 1]), "=r"(e1[2 * k + 1])
                 : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
  }
}
__device__ __forceinline__ uint32_t cvtE8Pair(uint32_t w, int hi) {
  uint32_t r;
  if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(r) : "r"(w));
  else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ uint32_t lds32(const uint32_t* p) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(p))); return v;
}
__device__ __forceinline__ float2 e4x2ToF2(uint16_t e2) {
  uint32_t h2; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
__device__ __forceinline__ void lm64EmitK8(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
  if (row >= L) return;
  const int h     = tw >> 5;
  const int lane  = tw & 31;
  const int dQuad = lane & 7;
  const int d4    = dQuad << 2;
  const int halfK = (lane >> 3) & 1;
  const int split = (lane >> 4) & 1;
  const int s     = (t << 1) | halfK;
  const int kStart = s * 32;
  const int cnt   = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (cnt > 0) {
    const uint8_t* srcH = Ys + (size_t)h * 2048u;
    const int kLo = (halfK << 5) + (split << 4);
    const int kLim = (halfK << 5) + cnt;
    const int kHi = (kLo + 16 < kLim) ? (kLo + 16) : kLim;
    for (int ks = kLo; ks < kHi; ++ks) {
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(srcH + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4)));
      uint32_t h01, h23;
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
          : "=r"(h01), "=r"(h23) : "r"(e4));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
    }
  }
  a0 += __shfl_xor_sync(0xffffffffu, a0, 16);
  a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
  a2 += __shfl_xor_sync(0xffffffffu, a2, 16);
  a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
  if (split == 0) {
    uint8_t* dstRow = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u + (size_t)(row & 3) * 2048u;
    const int dstKOff = s * 32 + (d4 ^ (((s >> 2) & 1) << 4));
    if (cnt <= 0) {
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = 0u;
    } else {
      const float inv = 1.f / (float)cnt;
      uint16_t o01, o23;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(a0 * inv), "f"(a1 * inv));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(a2 * inv), "f"(a3 * inv));
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
    }
    if (t == T - 1 && halfK == 0) {
      for (int sp = 2 * T; sp < 64; ++sp) {
        *reinterpret_cast<uint32_t*>(dstRow + sp * 32 + (d4 ^ (((sp >> 2) & 1) << 4))) = 0u;
      }
    }
  }
}

__device__ __forceinline__ void lm64EmitV8T(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
  if (row >= L) return;
  const int h = tw >> 5;
  const int d = tw & 31;
  const int sw = (d >> 1) & 3;
  const uint8_t* srcV = Ys + (size_t)tw * 64u;
  uint8_t* dstV = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u
                  + 8192u + (size_t)(d >> 3) * 2048u + (size_t)(row & 3) * 512u + (size_t)(d & 7) * 64u;
  auto sumU32E4 = [](uint32_t w) __attribute__((always_inline)) -> float {
    uint32_t h01, h23;
    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
        : "=r"(h01), "=r"(h23) : "r"(w));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return (f01.x + f01.y) + (f23.x + f23.y);
  };
#pragma unroll
  for (int halfK = 0; halfK < 2; ++halfK) {
    const int s = (t << 1) | halfK;
    const int dstCol = (((s >> 4) ^ sw) << 4) | (((s & 7) << 1) | ((s >> 3) & 1));
    const int kStart = s * 32;
    const int cnt = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
    if (cnt <= 0) {
      dstV[dstCol] = 0u;
    } else if (cnt == 32) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 0) ^ sw) << 4));
      const uint4 v1 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 1) ^ sw) << 4));
      const float sum = ((sumU32E4(v0.x) + sumU32E4(v0.y)) + (sumU32E4(v0.z) + sumU32E4(v0.w))) +
                        ((sumU32E4(v1.x) + sumU32E4(v1.y)) + (sumU32E4(v1.z) + sumU32E4(v1.w)));
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum * 0.03125f));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    } else {
      float sum = 0.f;
      const int k0 = halfK << 5;
      for (int k = 0; k < cnt; ++k) {
        const int ks = k0 + k;
        const int colS = (((ks >> 4) ^ sw) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)srcV[colS]));
        sum += __low2float(*reinterpret_cast<const __half2*>(&h2));
      }
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum / (float)cnt));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    }
  }
  if (t == T - 1) {
    for (int sp = 2 * T; sp < 64; ++sp) {
      const int dstCol = (((sp >> 4) ^ sw) << 4) | (((sp & 7) << 1) | ((sp >> 3) & 1));
      dstV[dstCol] = 0u;
    }
  }
}
__device__ __forceinline__ void pnorm16(uint32_t (&o)[4][4], const uint32_t (&x0)[16], const uint32_t (&x1)[16],
                                        float m0, float m1, float i0, float i1,
                                        const float* gmS, const float* btS, int q, float& nMax) {
  const uint32_t i0h = packH(i0, i0), i1h = packH(i1, i1);
  const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&i0h));
  const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&i1h));
  const float n0f = -m0 * r0.x, n1f = -m1 * r1.x;
  const uint32_t n0h = packH(n0f, n0f), n1h = packH(n1f, n1f);
  nMax = fmaxf(nMax, fmaxf(fabsf(n0f), fabsf(n1f)));
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    const uint32_t gm = lds32(reinterpret_cast<const uint32_t*>(gmS) + 4 * nb + q);
    const uint32_t bt = lds32(reinterpret_cast<const uint32_t*>(btS) + 4 * nb + q);
    uint32_t a, c;
    if constexpr (zs::F16) {
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(x0[nb]), "r"(i0h), "r"(n0h));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(a), "r"(gm), "r"(bt));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(x1[nb]), "r"(i1h), "r"(n1h));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(c), "r"(gm), "r"(bt));
    } else {
      a = packH(fmaf(zs::lo(x0[nb]), i0, -m0 * i0), fmaf(zs::hi(x0[nb]), i0, -m0 * i0));
      c = packH(fmaf(zs::lo(x1[nb]), i1, -m1 * i1), fmaf(zs::hi(x1[nb]), i1, -m1 * i1));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(a), "r"(gm), "r"(bt));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(c), "r"(gm), "r"(bt));
    }
    const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
    o[st][2 * hh]     |= e8x2h(a) << sh;
    o[st][2 * hh + 1] |= e8x2h(c) << sh;
  }
}
__device__ __forceinline__ void pnormFoldGate16(uint32_t (&o)[4][4], const uint32_t (&x0)[16], const uint32_t (&x1)[16],
                                                float m0, float m1, float i0, float i1, float& nMax) {
  const uint32_t i0h = packH(i0, i0), i1h = packH(i1, i1);
  const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&i0h));
  const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&i1h));
  const float n0f = -m0 * r0.x, n1f = -m1 * r1.x;
  nMax = fmaxf(nMax, fmaxf(fabsf(n0f), fabsf(n1f)));
  const uint32_t n0h = packH(n0f + 0.25f, n0f + 0.25f), n1h = packH(n1f + 0.25f, n1f + 0.25f);
  const uint32_t gscH = packH(AF3_GT3_GSC, AF3_GT3_GSC);
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    uint32_t a, c;
    if constexpr (zs::F16) {
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a) : "r"(x0[nb]), "r"(i0h), "r"(n0h));
      asm("mul.rn.f16x2 %0, %1, %2;\n"     : "=r"(a) : "r"(a), "r"(gscH));
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c) : "r"(x1[nb]), "r"(i1h), "r"(n1h));
      asm("mul.rn.f16x2 %0, %1, %2;\n"     : "=r"(c) : "r"(c), "r"(gscH));
    } else {
      a = packH(AF3_GT3_GSC * fmaf(zs::lo(x0[nb]), i0, -m0 * i0 + 0.25f),
                AF3_GT3_GSC * fmaf(zs::hi(x0[nb]), i0, -m0 * i0 + 0.25f));
      c = packH(AF3_GT3_GSC * fmaf(zs::lo(x1[nb]), i1, -m1 * i1 + 0.25f),
                AF3_GT3_GSC * fmaf(zs::hi(x1[nb]), i1, -m1 * i1 + 0.25f));
    }
    const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
    o[st][2 * hh]     |= e8x2h(a) << sh;
    o[st][2 * hh + 1] |= e8x2h(c) << sh;
  }
}
#endif

// ============================================================================
// K1-col: ginColOnly90K8<LM, GENIE> — 4-WG (512 thr), 181.4 KiB SMEM, 0 CTA sync!
// Reads Z_2 once in native col-major (j, i0..i0+63) order via double-buffered
// sP[4][2] (reused as sY0/sY1 for Q8/K8/V8T), resident INT8 Q/K/V/Bias (50 KiB),
// 100% coalesced TMA stores (mo8, mk8t, mv8t) + coalesced biasT + optional LM64.
// ============================================================================
struct LayGC8 {
  static constexpr int RW = 4, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WQKV_O = 0;                       // 49,152 B (Q, K, V int8 128B swizzle)
  static constexpr int WB_O   = WQKV_O + 49152;          //  1,024 B (8x128 int8 128B swizzle)
  static constexpr int P_O    = WB_O + 1024;             // 50,176 B (49 KiB, 1024B-aligned)
  static constexpr int SC_O   = P_O + RW * 2 * HTILE;    // 181,248 B (4 * 2 * 16 KiB = 131,072 B)
  static constexpr int BAR_O  = SC_O + 64;               // 181,312 B
  static constexpr int SMEM   = BAR_O + (RW * 2 + 1) * 8 + 56; // 181,440 B <= 232,448 B
  static_assert((P_O & 1023) == 0 && SMEM <= 232448, "LayGC8 SMEM");
};

__global__ void __launch_bounds__(512, 1) ginColOnly90K8(const __grid_constant__ ParamsGC8 p) {
#if RC8_SM90
  using LY = LayGC8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWqkv  = smem + LY::WQKV_O;
  uint8_t* sWb    = smem + LY::WB_O;
  uint8_t* sPAll  = smem + LY::P_O;
  float*   sSc    = reinterpret_cast<float*>(smem + LY::SC_O);
  uint64_t* pFull = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);  // [4][2]
  uint64_t* wBar  = pFull + LY::RW * 2;

  const int tid = (int)threadIdx.x;
  const int wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0) && (lane == 0);

  if (tid == 0) {
    barInit(wBar, 1);
#pragma unroll
    for (int i = 0; i < LY::RW * 2; ++i) barInit(pFull + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 49152);
    tma3(su(sWqkv),          &p.mwqkv, wBar, 0,   0);
    tma3(su(sWqkv) + 16384u, &p.mwqkv, wBar, 0, 128);
    tma3(su(sWqkv) + 32768u, &p.mwqkv, wBar, 0, 256);
  }
  if (tid < 32) {
    const uint4 val = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
    const int h = tid >> 3, v = tid & 7;
    const int r0 = 2 * h, r1 = r0 + 1;
    *reinterpret_cast<uint4*>(sWb + (uint32_t)r0 * 128u + (uint32_t)((v ^ r0) << 4)) = val;
    *reinterpret_cast<uint4*>(sWb + (uint32_t)r1 * 128u + (uint32_t)((v ^ r1) << 4)) = val;
  }
  if (tid < 16) sSc[tid] = p.dSc[tid];
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  const int stride = (int)gridDim.x * LY::RW;
  const int first  = (int)blockIdx.x * LY::RW + wg;
  const int nIter  = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

  auto issueP = [&](int t, int st) __attribute__((always_inline)) {
    const int b0 = (t / p.n) * 64, ar = t % p.n;
    const uint32_t dst = su(sPAll + (wg * 2 + st) * LY::HTILE);
    uint64_t* bar = pFull + wg * 2 + st;
    barExpect(bar, LY::HTILE);
    tma3(dst,         &p.mp, bar,  0, ar, b0);
    tma3(dst + 8192u, &p.mp, bar, 64, ar, b0);
  };

  // Preload tile 0 of Z_2 while Row Flash drains (Row Flash does not touch Z_2)
  if (issuer && nIter > 0) issueP(first, 0);
  barWait(wBar, 0);
  // Guarantee Row Flash has finished reading tg.qkvg / V8T_BUF / tg.bias before any store
  RC8_PDL_WAIT();
  RC8_PDL_TRIGGER();

  const uint64_t dwq = desc128(su(sWqkv));
  const uint32_t dhi = (uint32_t)(dwq >> 32);
  const uint32_t wqlo = (uint32_t)dwq;
  const uint32_t rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int st = k & 1;
    const int t  = first + k * stride;
    const int b0 = (t / p.n) * 64, ar = t % p.n;
    uint8_t* sP  = sPAll + (wg * 2 + st) * LY::HTILE;
    const uint32_t sPu = su(sP);

    barWait(pFull + wg * 2 + st, (uint32_t)((k >> 1) & 1));
    uint32_t p0[16], p1[16];
    ldTile128(p0, p1, sPu, wiw, lane);
    barSync(1 + wg);

    // LN(Z_2) -> INT8 ax8[4][4] (always FP32 moments for exact parity with goutgGin90K)
    float s0, s1, v0, v1;
    tileMoments16<false>(p0, p1, s0, s1, v0, v1);
    uint32_t mnA = p0[0], mxA_b = p0[0], mnB = p1[0], mxB_b = p1[0];
#pragma unroll
    for (int nb = 1; nb < 16; ++nb) {
      asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnA)   : "r"(p0[nb]));
      asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxA_b) : "r"(p0[nb]));
      asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnB)   : "r"(p1[nb]));
      asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxB_b) : "r"(p1[nb]));
    }
    const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
    const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
    const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
    const float mi0 = fmaf(-m0, i0, 0.25f), mi1 = fmaf(-m1, i1, 0.25f);
    float xMinA = fminf(zs::lo(mnA), zs::hi(mnA)), xMaxA = fmaxf(zs::lo(mxA_b), zs::hi(mxA_b));
    float xMinB = fminf(zs::lo(mnB), zs::hi(mnB)), xMaxB = fmaxf(zs::lo(mxB_b), zs::hi(mxB_b));
    xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 1)); xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 2));
    xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 1)); xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 2));
    xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 1)); xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 2));
    xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 1)); xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 2));
    const bool eqA = (xMinA == xMaxA), eqB = (xMinB == xMaxB);
    const float mxA = eqA ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxA, i0, mi0)), fabsf(fmaf(xMinA, i0, mi0))), 1e-6f);
    const float mxB = eqB ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxB, i1, mi1)), fabsf(fmaf(xMinB, i1, mi1))), 1e-6f);
    const float scA = 127.f / mxA, scB = 127.f / mxB;
    const float invA = mxA * (1.f / 127.f), invB = mxB * (1.f / 127.f);
    if (p.kvrnd8 && q == 0 && p.pvOvf) {
      const bool liveA = (b0 + (int)rl < p.n), liveB = (b0 + (int)rl + 8 < p.n);
      if ((liveA && (!isfinite(s0) || !isfinite(v0) || !isfinite(invA))) ||
          (liveB && (!isfinite(s1) || !isfinite(v1) || !isfinite(invB))))
        atomicExch(p.pvOvf, 1u);
    }
    const float rAs = eqA ? 0.f : (i0 * scA), mAs = eqA ? 127.f : (mi0 * scA);
    const float rBs = eqB ? 0.f : (i1 * scB), mBs = eqB ? 127.f : (mi1 * scB);
    uint32_t ax8[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ax8[j][0] = packS8x4(zs::lo(p0[4 * j]),     zs::hi(p0[4 * j]),     zs::lo(p0[4 * j + 1]), zs::hi(p0[4 * j + 1]), rAs, mAs);
      ax8[j][1] = packS8x4(zs::lo(p1[4 * j]),     zs::hi(p1[4 * j]),     zs::lo(p1[4 * j + 1]), zs::hi(p1[4 * j + 1]), rBs, mBs);
      ax8[j][2] = packS8x4(zs::lo(p0[4 * j + 2]), zs::hi(p0[4 * j + 2]), zs::lo(p0[4 * j + 3]), zs::hi(p0[4 * j + 3]), rAs, mAs);
      ax8[j][3] = packS8x4(zs::lo(p1[4 * j + 2]), zs::hi(p1[4 * j + 2]), zs::lo(p1[4 * j + 3]), zs::hi(p1[4 * j + 3]), rBs, mBs);
      fenceR4(ax8[j]);
    }

    int32_t acc[64], abS[4];

    // ---- 1) Q IGMMA + overlap next-tile Z_2 TMA load into opposite stage (st^1)
    wgFence();
    chainS8_128(acc, ax8, wqlo, dhi);
    wgCommit();
    if (issuer && k + 1 < nIter) {
      if (k > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      issueP(first + (k + 1) * stride, st ^ 1);
    }
    wgWait0();
    fenceS64(acc);
    {
      const uint8_t kr = p.kvrnd8;
      const float qMult = p.q8s * ((kr == 0u) ? 1.f : (kr == 4u || kr == 5u ? 1.045f : 1.14f));
      const uint16_t krMaskQ = (kr == 0u) ? (uint16_t)0xffffu : (kr == 4u || kr == 5u ? (uint16_t)0xfefeu : (uint16_t)0xfcfcu);
      const uint32_t sw = rl & 7u, swP = (rl >> 2) & 1u;
      const uint32_t rowB = p.qPk ? 32u : 128u;
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const float sA = invA * (sSc[grp] * qMult), sB = invB * (sSc[grp] * qMult);
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          const int nb = 4 * grp + ii;
          const uint32_t off = p.qPk
              ? ((uint32_t)grp * 2048u + ((((uint32_t)(ii >> 1)) ^ swP) << 4) + ((uint32_t)(ii & 1) << 3) + 2u * q)
              : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
          uint16_t e0, e1;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
          e0 &= krMaskQ; e1 &= krMaskQ;
          *reinterpret_cast<uint16_t*>(sP + rl * rowB + off)       = e0;
          *reinterpret_cast<uint16_t*>(sP + (rl + 8u) * rowB + off) = e1;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        const uint64_t qkvPol = l2Pol(p.qkvProp);
        if (p.qPk) tma4StoreHint(&p.mo8, sPu, 0, b0, ar, 0, qkvPol);
        else       tma3StoreHint(&p.mo8, sPu, 0, b0, ar, qkvPol);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }

    // ---- 2) K IGMMA -> sP + 8192 (disjoint from sP + 0, zero wait needed!)
    wgFence();
    chainS8_128(acc, ax8, wqlo + (16384u >> 4), dhi);
    wgCommit();
    wgWait0();
    fenceS64(acc);
    {
      const uint8_t kr = p.kvrnd8;
      const float kMult = 4.f * ((kr == 0u || kr == 6u) ? 1.f : (kr == 3u ? 1.14f : 1.045f));
      const uint16_t krMaskK = (kr == 0u || kr == 6u) ? (uint16_t)0xffffu : (kr == 3u ? (uint16_t)0xfcfcu : (uint16_t)0xfefeu);
      uint8_t* sK = sP + 8192u;
      const uint32_t swK = ((rl >> 2) & 1u) << 4;
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const float sA = invA * (sSc[4 + grp] * kMult), sB = invB * (sSc[4 + grp] * kMult);
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          const int nb = 4 * grp + ii;
          const uint32_t off = ((uint32_t)grp * 2048u + ((uint32_t)ii << 3) + 2u * q) ^ swK;
          uint16_t e0, e1;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
          e0 &= krMaskK; e1 &= krMaskK;
          *reinterpret_cast<uint16_t*>(sK + rl * 32u + off)       = e0;
          *reinterpret_cast<uint16_t*>(sK + (rl + 8u) * 32u + off) = e1;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        const int z = (ar >> 2) * p.T + (b0 >> 6), r = ar & 3;
        tma3Store(&p.mk8t, sPu + 8192u, 0, 32 * z + 4 * r, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      if (p.lmKvDst) { lm64EmitK8(sK, p.lmKvDst, ar, b0 >> 6, p.n, p.lmRg4, p.T, tid & 127); barSync(1 + wg); }
    }

    // ---- 3) V + Bias IGMMAs, overlap wait_group.read 1 (drains mo8 on sP+0)
    wgFence();
    chainS8_128(acc, ax8, wqlo + (32768u >> 4), dhi);
    wgCommit();
    chainS8_8(abS, ax8, wqlo + (49152u >> 4), dhi);
    wgCommit();
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    wgWait1();
    fenceS64(acc);
    {
      const uint8_t kr = p.kvrnd8;
      const float vSc = 0.0625f * ((kr == 0u) ? 1.f : (kr == 1u || kr == 5u ? 1.33f : 1.14f));
      const uint32_t vMask = (kr == 0u) ? 0xffffffffu : (kr == 1u || kr == 5u ? 0xf8f8f8f8u : 0xfcfcfcfcu);
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const float sA = invA * (sSc[8 + grp] * vSc);
        const float sB = invB * (sSc[8 + grp] * vSc);
        uint32_t rg[4];
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          const int nb = 4 * grp + ii;
          uint16_t eA, eB;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
          rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
        }
        const uint32_t c = (uint32_t)(32 * grp + lane);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                     :: "r"(sPu + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))),
                        "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        const int z = (ar >> 2) * p.T + (b0 >> 6), r = ar & 3;
        tma3Store(&p.mv8t, sPu, 128 * r, 8 * z + 4, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      if (p.lmKvDst) { lm64EmitV8T(sP, p.lmKvDst, ar, b0 >> 6, p.n, p.lmRg4, p.T, tid & 127); barSync(1 + wg); }
    }

    // ---- 4) Bias write-out (coalesced + inline zero-pad when !p.swap)
    wgWait0();
#pragma unroll
    for (int j = 0; j < 4; ++j) fenceR4(ax8[j]);
    fenceS4(abS);
    {
      const float bSc = sSc[12 + q] * 1.4426950408889634f;
      const int bbA = b0 + (int)rl, bbB = bbA + 8;
      if (!p.swap) {
        half* bRow = p.bias + ((size_t)q * (size_t)p.n + (size_t)ar) * (size_t)p.stride;
        if (bbA < p.stride) bRow[bbA] = (bbA < p.n) ? __float2half((float)abS[0] * (invA * bSc)) : __float2half(0.f);
        if (bbB < p.stride) bRow[bbB] = (bbB < p.n) ? __float2half((float)abS[2] * (invB * bSc)) : __float2half(0.f);
      } else {
        half* bHead = p.bias + (size_t)q * (size_t)p.n * (size_t)p.stride;
        if (bbA < p.n) bHead[(size_t)bbA * (size_t)p.stride + (size_t)ar] = __float2half((float)abS[0] * (invA * bSc));
        if (bbB < p.n) bHead[(size_t)bbB * (size_t)p.stride + (size_t)ar] = __float2half((float)abS[2] * (invB * bSc));
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ============================================================================
// K2a: goutTrans3K8Both<EDGE, GENIE> — LayT3W2 (+0 B extra SMEM, STACK:0!)
// ============================================================================
struct LayGT3B8 {
  static constexpr int NCWG = 3, NTHR = 512, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "LayGT3B8 SMEM");
};

template <class P>
__device__ __forceinline__ void edgeAtRc(const P& p, int e, int& ar, int& b0) {
  if (p.esub == 3) { const int g = e / 3; ar = g * 4; b0 = p.tilesRow * 64 + 16 * (e - 3 * g); return; }
  ar = e * p.er; b0 = p.tilesRow * 64;
}

template <bool EDGE, bool GENIE>
__global__ void __launch_bounds__(512, 1) goutTrans3K8Both(const __grid_constant__ ParamsGT3B8 p) {
#if RC8_SM90
  using L = LayGT3B8;
  constexpr int NHW = 4;
  constexpr int RING_STEPS = NHW + 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  float* sGmT    = reinterpret_cast<float*>(smem + L::F_O) + 2 * C;
  float* sBtT    = sGmT + C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const bool nar = p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAtRc(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (tid < C) {
    reinterpret_cast<__half*>(sGmT)[tid] = __float2half_rn(AF3_GT3_TSC * p.gmT[tid]);
    reinterpret_cast<__half*>(sBtT)[tid] = __float2half_rn(AF3_GT3_TSC * p.btT[tid]);
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1); barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 32768);
    tma3(su(sWout), &p.mw,  wRes, 0, 0);
    tma3(su(sWg),   &p.mwg, wRes, 0, 0);
  }
  __syncthreads();
  if (!p.prePair) { RC8_PDL_WAIT(); RC8_PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(pt[c], isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (isEdge) {
              const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (r >= p.er) break;
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  tma3(dst + sl * 8192u + (uint32_t)r * rStride, &p.mpEdge, pFull, 64 * sl, p.a0 + ar + r, b0);
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3(dst + sl * 8192u, &p.mp, pFull, 64 * sl, p.a0 + ar, b0);
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { RC8_PDL_WAIT(); RC8_PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t totalU = (uint32_t)nIter * RING_STEPS;
      const uint32_t wr0 = su(smem + L::WR_O);
      for (uint32_t u = 0; u < totalU; ++u) {
        const int st = (int)(u % RING_STEPS);
        const uint32_t phE = (u - 1u) & 1u;
        if (u > 0) barWait(wEmpty + 0, phE);
        barExpect(wFull + 0, 16384);
        if (st == 0) tma3(wr0, &p.mwgRow, wFull + 0, 0, 0);
        else         tma3(wr0, &p.m1p,    wFull + 0, 0, 256 * (st - 1));
        if (u > 0) barWait(wEmpty + 1, phE);
        barExpect(wFull + 1, 16384);
        if (st == 0) tma3(wr0 + 16384u, &p.mwRow, wFull + 1, 0, 0);
        else         tma3(wr0 + 16384u, &p.m1p,   wFull + 1, 0, 256 * (st - 1) + 128);
      }
    } else if (warp == 3 && lane == 0 && nIter > 0) {
      barExpect(readyW2, 65536);
      const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
      for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  if (elect && p.prePair) RC8_PDL_WAIT();
  barWait(wRes, 0);

  auto absH2g = [](uint32_t u) __attribute__((always_inline)) { return __habs2(*reinterpret_cast<const __half2*>(&u)); };

  uint32_t wStep = 0u;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp(); if (lane == 0) barArrive(pEmpty);
      barWait(wFull + 0, wStep & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(wFull + 1, wStep & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      ++wStep;
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t ph = wStep & 1u;
        barWait(wFull + 0, ph);
        if (it == 0 && j == 0) barWait(readyW2, 0);
        barWait(wFull + 1, ph);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        ++wStep;
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE);
    const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);

    if (elect) {
      const uint64_t xPol = l2Pol(p.xProp);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, 16384);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          tma3Hint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
          const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            if (r >= p.er) break;
            tma3Hint(uXw + 8192u + (uint32_t)r * rStride, &p.m2Edge, xFull + cw, 0, p.a0 + ar + r, b0, xPol);
          }
          done = true;
        }
      }
      if (!done) {
        tma3Hint(uXw,         &p.mx, xFull + cw, 0, ar * p.n + b0, 0,  xPol);
        tma3Hint(uXw + 8192u, &p.m2, xFull + cw, 0, p.a0 + ar,     b0, xPol);
      }
    }

    // ---- Phase 1a: LN(Z_2) -> go8 (x0/x1 die immediately -> saves 32 regs = STACK:0!)
    barWait(pFull, it & 1);
    uint32_t go8[4][4] = {};
    uint32_t accH[32];
    __half2 mxAll0 = __float2half2_rn(0.f), mxAll1 = __float2half2_rn(0.f);
    float nMax = 0.f;
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      tileMoments16<GENIE>(x0, x1, s0, s1, q0, q1);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / 128.f, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / 128.f, -m1 * m1), 0.f) + p.eps);
      pnormFoldGate16(go8, x0, x1, m0, m1, i0, i1, nMax);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(go8[e]);

    // ---- Phase 1b: Rolled side=0 (Wg_row + rowO -> go8Row) / side=1 (Wg_col + colO -> go8) + Wout_row -> accH
    const uint32_t phG = wStep & 1u;
    {
      uint32_t go8Row[4][4];
      const uint32_t rowE8 = (uint32_t)(16 * wiw + (ln & 15));
      const uint32_t rswE8 = rowE8 & 7u, hiE8 = (uint32_t)(ln >> 4);
#pragma unroll 1
      for (int side = 0; side < 2; ++side) {
        if (side == 0) barWait(wFull + 0, phG);
        const uint64_t dw = desc128(side == 0 ? su(smem + L::WR_O) : su(sWg));
        wgFence();
        chainE8_128h(accH, go8, (uint32_t)dw, (uint32_t)(dw >> 32));
        wgCommit();
        wgWait0(); fenceR32(accH);
        if (side == 0) {
          __syncwarp(); if (ln == 0) barArrive(wEmpty + 0);
          barWait(xFull + cw, it & 1);
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        }
        const float e8hgV = side == 0 ? p.e8hgRow : p.e8hgCol;
        const float e8ioV = side == 0 ? p.e8ioRow : p.e8ioCol;
        const __half2 e8hgH2 = __float2half2_rn((4.f / AF3_GT3_GSC) * e8hgV);
        const uint32_t e8hgU = *reinterpret_cast<const uint32_t*>(&e8hgH2);
        const __half2 qH2 = __float2half2_rn(fminf(0.25f, 32.f * e8ioV));
        const uint32_t qU = *reinterpret_cast<const uint32_t*>(&qH2);
        const uint32_t rbE8 = (side == 0 ? (uXw + 8192u) : uXw) + rowE8 * 128u;
        auto gatePair = [&](uint32_t ew, int nb0, int rowOff) __attribute__((always_inline)) -> uint32_t {
          uint32_t r = 0u;
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const uint32_t a = accH[2 * (nb0 + b) + rowOff];
            if (rowOff == 0) mxAll0 = __hmax2_nan(mxAll0, absH2g(a));
            else             mxAll1 = __hmax2_nan(mxAll1, absH2g(a));
            uint32_t v, t, xw = cvtE8Pair(ew, b), g;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(a), "r"(e8hgU));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(v));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xw) : "r"(xw), "r"(qU));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g) : "r"(xw), "r"(t));
            r |= e8x2h(g) << (16 * b);
          }
          return r;
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t e0a, e1a, e0b, e1b;
          const uint32_t ch = (uint32_t)(2 * k) + hiE8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(e0a), "=r"(e1a), "=r"(e0b), "=r"(e1b)
                       : "r"(rbE8 + ((ch ^ rswE8) << 4)) : "memory");
          const uint32_t r0 = gatePair(e0a, 4 * k,     0);
          const uint32_t r1 = gatePair(e1a, 4 * k,     1);
          const uint32_t r2 = gatePair(e0b, 4 * k + 2, 0);
          const uint32_t r3 = gatePair(e1b, 4 * k + 2, 1);
          if (side == 0) { go8Row[k][0] = r0; go8Row[k][1] = r1; go8Row[k][2] = r2; go8Row[k][3] = r3; }
          else           { go8[k][0]    = r0; go8[k][1]    = r1; go8[k][2]    = r2; go8[k][3]    = r3; }
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8Row[e]);
      const uint64_t dw = desc128(su(smem + L::WR_O) + 16384u);
      barWait(wFull + 1, phG);
      wgFence();
      chainE8_128h(accH, go8Row, (uint32_t)dw, (uint32_t)(dw >> 32));
      wgCommit();
      wgWait0(); fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8Row[e]);
      __syncwarp(); if (ln == 0) barArrive(wEmpty + 1);
      ++wStep;
    }

    // ---- Phase 1c: Reload x0/x1 from uPw (release pEmpty!), add dZ_row, run Wout_col, add dZ_col -> uXw + LN2 -> af8
    uint32_t af8[4][4] = {};
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp(); if (ln == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int side = 0; side < 2; ++side) {
        if (side == 1) {
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
          const uint64_t dw = desc128(su(sWout));
          wgFence();
          chainE8_128h(accH, go8, (uint32_t)dw, (uint32_t)(dw >> 32));
          wgCommit();
          wgWait0(); fenceR32(accH);
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        }
        const float e8ioV = side == 0 ? p.e8ioRow : p.e8ioCol;
        const float e8ioEff = e8ioV / fminf(0.25f, 32.f * e8ioV);
        const __half2 e8ioH2 = __float2half2_rn(e8ioEff);
        const uint32_t e8ioU = *reinterpret_cast<const uint32_t*>(&e8ioH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
          mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
          if constexpr (zs::F16) {
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb]) : "r"(accH[2 * nb]),     "r"(e8ioU));
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb]) : "r"(accH[2 * nb + 1]), "r"(e8ioU));
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            x0[nb] = zs::pk(fmaf(f0.x, e8ioEff, zs::lo(x0[nb])), fmaf(f0.y, e8ioEff, zs::hi(x0[nb])));
            x1[nb] = zs::pk(fmaf(f1.x, e8ioEff, zs::lo(x1[nb])), fmaf(f1.y, e8ioEff, zs::hi(x1[nb])));
          }
        }
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      float s20 = 0.f, s21 = 0.f, q20 = 0.f, q21 = 0.f;
      tileMoments16<GENIE>(x0, x1, s20, s21, q20, q21);
      const float m20 = s20 * (1.f / 128.f), m21 = s21 * (1.f / 128.f);
      const float i20 = rsqrtf(fmaxf(fmaf(q20, 1.f / 128.f, -m20 * m20), 0.f) + p.eps);
      const float i21 = rsqrtf(fmaxf(fmaf(q21, 1.f / 128.f, -m21 * m21), 0.f) + p.eps);
      pnorm16(af8, x0, x1, m20, m21, i20, i21, sGmT, sBtT, q, nMax);
    }

    // ---- Phase 2: PairTransition (W1 from WR_O + resident W2 -> accH[32])
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      const float inv1Eff = (16.f / AF3_GT3_TSC) * p.inv1;
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const __half2 hinv1H2 = __float2half2_rn(0.5f * inv1Eff);
      const __half2 inv14H2 = __float2half2_rn(w2Sc * inv1Eff);
      const uint32_t hinv1U = *reinterpret_cast<const uint32_t*>(&hinv1H2);
      const uint32_t inv14U = *reinterpret_cast<const uint32_t*>(&inv14H2);
      if (!(nMax <= 8.f)) mxAll0 = __float2half2_rn(__int_as_float(0x7f800000));
      __half2 mxPv0 = mxAll0, mxPv1 = mxAll1;
      uint32_t wide[32], hfA[4] = {0u, 0u, 0u, 0u}, hfB[4] = {0u, 0u, 0u, 0u};
      const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
      auto act4 = [&](const uint32_t* ab, uint32_t (&out)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            uint32_t r = 0u;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int e = 4 * hh + 2 * c + side;
              uint32_t qv, uv, th, rv, pv;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(ab[e]), "r"(hinv1U));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(ab[8 + e]), "r"(inv14U));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
              const __half2 av = absH2g(pv);
              if (hh == 0) mxPv0 = __hmax2_nan(mxPv0, av); else mxPv1 = __hmax2_nan(mxPv1, av);
              r |= e8x2h(pv) << (16 * c);
            }
            out[2 * hh + side] = r;
          }
        }
      };
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t ph = wStep & 1u;
        const uint64_t d3 = desc128(sW2 + (uint32_t)j * 16384u);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll 1
        for (int H = 0; H < 2; ++H) {
          barWait(wFull + H, ph);
          const uint64_t dw = desc128(sW1 + (uint32_t)H * 16384u);
          wgFence();
          chainE8_128h(wide, af8, (uint32_t)dw, (uint32_t)(dw >> 32));
          wgCommit();
          wgWait0(); fenceR32(wide); fenceR4(hfA); fenceR4(hfB);
          __syncwarp(); if (ln == 0) barArrive(wEmpty + H);
          act4(wide, hfA); fenceR4(hfA);
          if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
          const uint32_t loH = lo3 + ((uint32_t)H << 2);
          wgFence();
          downFirstE8h0(accH, hfA, loH, hi3, j | H);
          wgCommit();
          act4(wide + 16, hfB); fenceR4(hfB);
          wgFence();
          mma128e8h<32, 1>(accH, hfB, loH, hi3);
          wgCommit();
        }
        ++wStep;
      }
      wgWait0(); fenceR32(accH); fenceR4(hfA); fenceR4(hfB);
      // Force all 16 af8 regs genuinely live past the rolled j/H loop (guards CUDA 13.0 ptxas WGMMA A-reg liveness bug)
      if (p.n < 0 && p.pvOvf) {
        uint32_t k = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) k ^= af8[e][0] ^ af8[e][1] ^ af8[e][2] ^ af8[e][3];
        atomicOr(p.pvOvf, k);
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        mxPv0 = __hmax2_nan(mxPv0, absH2g(accH[2 * nb]));
        mxPv1 = __hmax2_nan(mxPv1, absH2g(accH[2 * nb + 1]));
      }
      const __half2 finPv = __hmax2_nan(mxPv0, mxPv1);
      const bool ovfPv = (expCarry2(*reinterpret_cast<const uint32_t*>(&finPv)) & 0x80008000u) != 0u;
      if (__any_sync(~0u, ovfPv) && ln == 0 && p.pvOvf) atomicOr(p.pvOvf, 4u);
    }

    // ---- Phase 3: Residual Z_4 = Z_3 + inv2Eff * accH -> stTile128(uXw) -> TMA store pair
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiw, ln);
      __syncwarp();
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const float inv2Eff = (4.f * p.inv2) / w2Sc;
      const __half2 inv2H2 = __float2half2_rn(inv2Eff);
      const uint32_t inv2U = *reinterpret_cast<const uint32_t*>(&inv2H2);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (zs::F16) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb]) : "r"(accH[2 * nb]),     "r"(inv2U));
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb]) : "r"(accH[2 * nb + 1]), "r"(inv2U));
        } else {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = zs::pk(fmaf(f0.x, inv2Eff, zs::lo(x0[nb])), fmaf(f0.y, inv2Eff, zs::hi(x0[nb])));
          x1[nb] = zs::pk(fmaf(f1.x, inv2Eff, zs::lo(x1[nb])), fmaf(f1.y, inv2Eff, zs::hi(x1[nb])));
        }
      }
      stTile128(uXw, x0, x1, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        bool isEdge; int ar = 0, b0 = 0;
        tileOf(tIdx, isEdge, ar, b0);
        const uint64_t pOutPol = pairOutPol(p.pOutProp, p.pOutFrac);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192u + (uint32_t)r * rStride, 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
            done = true;
          }
        }
        if (!done) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, uXw + sl * 8192u, 64 * sl, p.a0 + ar, b0, pOutPol);
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ============================================================================
// K2b: goutTrans3TinE8KBoth<I8, EDGE, GENIE> — LayT3W2Tin (+0 B SMEM, STACK:0!)
// ============================================================================
struct LayGT3TinB8 {
  static constexpr int NCWG = 3, NTHR = 512, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536;
  static constexpr int I8_O = F_O + 4 * C * 4;
  static constexpr int BAR_O = I8_O + C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "LayGT3TinB8 SMEM");
};

template <bool I8, bool EDGE, bool GENIE>
__global__ void __launch_bounds__(512, 1) goutTrans3TinE8KBoth(const __grid_constant__ ParamsGT3TinB8 p) {
#if RC8_SM90
  using L = LayGT3TinB8;
  constexpr int NHW = 4;
  constexpr int TIN_STEP = NHW + 2 + 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  float* sGmT    = reinterpret_cast<float*>(smem + L::F_O) + 2 * C;
  float* sBtT    = sGmT + C;
  uint32_t* sHs  = reinterpret_cast<uint32_t*>(smem + L::I8_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const bool nar = p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAtRc(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (tid < C) {
    reinterpret_cast<__half*>(sGmT)[tid] = __float2half_rn(AF3_GT3_TSC * p.gmT[tid]);
    reinterpret_cast<__half*>(sBtT)[tid] = __float2half_rn(AF3_GT3_TSC * p.btT[tid]);
    if constexpr (I8) sHs[tid] = packH((0.5f / 252.875f) * p.i8A[tid], (0.5f / 252.875f) * p.i8B[tid]);
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1); barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 32768);
    tma3(su(sWout), &p.mw,  wRes, 0, 0);
    tma3(su(sWg),   &p.mwg, wRes, 0, 0);
  }
  __syncthreads();
  if (!p.prePair) { RC8_PDL_WAIT(); RC8_PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        int nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { bool v; tileAt(it, c, v); nv += (!nar || v) ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll 1
        for (int c = 0; c < L::NCWG; ++c) {
          bool v; const int ptc = tileAt(it, c, v);
          if (nar && !v) continue;
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(ptc, isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          const CUtensorMap* mpUse = &p.mp;
          if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3(dst + sl * 8192u, mpUse, pFull, 64 * sl, b0, p.a0 + ar);
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { RC8_PDL_WAIT(); RC8_PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t totalU = (uint32_t)nIter * TIN_STEP;
      const uint32_t wr0 = su(smem + L::WR_O);
      for (uint32_t u = 0; u < totalU; ++u) {
        const int st = (int)(u % TIN_STEP);
        const uint32_t phE = (u - 1u) & 1u;
        if (u > 0) barWait(wEmpty + 0, phE);
        barExpect(wFull + 0, 16384);
        if (st == 0)        tma3(wr0, &p.mwgRow, wFull + 0, 0, 0);
        else if (st <= NHW) tma3(wr0, &p.m1p,    wFull + 0, 0, 256 * (st - 1));
        else                tma3(wr0, &p.mwtin,  wFull + 0, 0, 256 * (st - 1 - NHW));
        if (u > 0) barWait(wEmpty + 1, phE);
        barExpect(wFull + 1, 16384);
        if (st == 0)        tma3(wr0 + 16384u, &p.mwRow, wFull + 1, 0, 0);
        else if (st <= NHW) tma3(wr0 + 16384u, &p.m1p,   wFull + 1, 0, 256 * (st - 1) + 128);
        else                tma3(wr0 + 16384u, &p.mwtin, wFull + 1, 0, 256 * (st - 1 - NHW) + 128);
      }
    } else if (warp == 3 && lane == 0 && nIter > 0) {
      barExpect(readyW2, 65536);
      const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
      for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  if (elect && p.prePair) RC8_PDL_WAIT();
  barWait(wRes, 0);

  auto absH2g = [](uint32_t u) __attribute__((always_inline)) { return __habs2(*reinterpret_cast<const __half2*>(&u)); };

  uint32_t wStep = 0u;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp(); if (lane == 0) barArrive(pEmpty);
      barWait(wFull + 0, wStep & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(wFull + 1, wStep & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      ++wStep;
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t ph = wStep & 1u;
        barWait(wFull + 0, ph);
        if (it == 0 && j == 0) barWait(readyW2, 0);
        barWait(wFull + 1, ph);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        ++wStep;
      }
#pragma unroll 1
      for (int tp = 0; tp < 2; ++tp) {
        const uint32_t ph = wStep & 1u;
        barWait(wFull + 0, ph);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        barWait(wFull + 1, ph);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        ++wStep;
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE);
    const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);

    if (elect) {
      const uint64_t xPol = l2Pol(p.xProp);
      if (it > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      bool ie; int arL = 0, b0L = 0;
      tileOf(tIdx, ie, arL, b0L);
      barExpect(xFull + cw, 16384);
      bool done = false;
      if constexpr (EDGE) {
        if (ie) {
          const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll 1
          for (int r = 0; r < p.er; ++r) {
            tma3Hint(uXw + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 0, arL + r, b0L, xPol);
          }
          tma3Hint(uXw + 8192u, &p.m2Edge, xFull + cw, 0, b0L, arL, xPol);
          done = true;
        }
      }
      if (!done) {
        tma3Hint(uXw,         &p.mx, xFull + cw, 0, arL, b0L, xPol);
        tma3Hint(uXw + 8192u, &p.m2, xFull + cw, 0, b0L, arL, xPol);
      }
    }

    // ---- Phase 1a: LN(Z_2) -> go8 (x0/x1 die immediately -> STACK:0!)
    barWait(pFull, it & 1);
    uint32_t go8[4][4] = {};
    uint32_t accH[32];
    __half2 mxAll0 = __float2half2_rn(0.f), mxAll1 = __float2half2_rn(0.f);
    float nMax = 0.f;
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      tileMoments16<GENIE>(x0, x1, s0, s1, q0, q1);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / 128.f, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / 128.f, -m1 * m1), 0.f) + p.eps);
      pnormFoldGate16(go8, x0, x1, m0, m1, i0, i1, nMax);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(go8[e]);

    // ---- Phase 1b: Rolled side=0 (Wg_row + rowO -> go8Row) / side=1 (Wg_col + colO -> go8) + Wout_row -> accH
    const uint32_t phG = wStep & 1u;
    {
      uint32_t go8Row[4][4];
      const uint32_t rowE8 = (uint32_t)(16 * wiw + (ln & 15));
      const uint32_t rswE8 = rowE8 & 7u, hiE8 = (uint32_t)(ln >> 4);
#pragma unroll 1
      for (int side = 0; side < 2; ++side) {
        if (side == 0) barWait(wFull + 0, phG);
        const uint64_t dw = desc128(side == 0 ? su(smem + L::WR_O) : su(sWg));
        wgFence();
        chainE8_128h(accH, go8, (uint32_t)dw, (uint32_t)(dw >> 32));
        wgCommit();
        wgWait0(); fenceR32(accH);
        if (side == 0) {
          __syncwarp(); if (ln == 0) barArrive(wEmpty + 0);
          barWait(xFull + cw, it & 1);
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        }
        const float e8hgV = side == 0 ? p.e8hgRow : p.e8hgCol;
        const float e8ioV = side == 0 ? p.e8ioRow : p.e8ioCol;
        const __half2 e8hgH2 = __float2half2_rn((4.f / AF3_GT3_GSC) * e8hgV);
        const uint32_t e8hgU = *reinterpret_cast<const uint32_t*>(&e8hgH2);
        const __half2 qH2 = __float2half2_rn(fminf(0.25f, 32.f * e8ioV));
        const uint32_t qU = *reinterpret_cast<const uint32_t*>(&qH2);
        const uint32_t rbE8 = (side == 0 ? (uXw + 8192u) : uXw) + rowE8 * 128u;
        auto gatePair = [&](uint32_t ew, int nb0, int rowOff) __attribute__((always_inline)) -> uint32_t {
          uint32_t r = 0u;
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const uint32_t a = accH[2 * (nb0 + b) + rowOff];
            if (rowOff == 0) mxAll0 = __hmax2_nan(mxAll0, absH2g(a));
            else             mxAll1 = __hmax2_nan(mxAll1, absH2g(a));
            uint32_t v, t, xw = cvtE8Pair(ew, b), g;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(a), "r"(e8hgU));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(v));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xw) : "r"(xw), "r"(qU));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g) : "r"(xw), "r"(t));
            r |= e8x2h(g) << (16 * b);
          }
          return r;
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t e0a, e1a, e0b, e1b;
          const uint32_t ch = (uint32_t)(2 * k) + hiE8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(e0a), "=r"(e1a), "=r"(e0b), "=r"(e1b)
                       : "r"(rbE8 + ((ch ^ rswE8) << 4)) : "memory");
          const uint32_t r0 = gatePair(e0a, 4 * k,     0);
          const uint32_t r1 = gatePair(e1a, 4 * k,     1);
          const uint32_t r2 = gatePair(e0b, 4 * k + 2, 0);
          const uint32_t r3 = gatePair(e1b, 4 * k + 2, 1);
          if (side == 0) { go8Row[k][0] = r0; go8Row[k][1] = r1; go8Row[k][2] = r2; go8Row[k][3] = r3; }
          else           { go8[k][0]    = r0; go8[k][1]    = r1; go8[k][2]    = r2; go8[k][3]    = r3; }
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8Row[e]);
      const uint64_t dw = desc128(su(smem + L::WR_O) + 16384u);
      barWait(wFull + 1, phG);
      wgFence();
      chainE8_128h(accH, go8Row, (uint32_t)dw, (uint32_t)(dw >> 32));
      wgCommit();
      wgWait0(); fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8Row[e]);
      __syncwarp(); if (ln == 0) barArrive(wEmpty + 1);
      ++wStep;
    }

    // ---- Phase 1c: Reload x0/x1 from uPw -> release pEmpty -> add dZ_row -> Wout_col -> add dZ_col -> LN2 -> af8
    uint32_t af8[4][4] = {};
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp(); if (ln == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int side = 0; side < 2; ++side) {
        if (side == 1) {
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
          const uint64_t dw = desc128(su(sWout));
          wgFence();
          chainE8_128h(accH, go8, (uint32_t)dw, (uint32_t)(dw >> 32));
          wgCommit();
          wgWait0(); fenceR32(accH);
#pragma unroll
          for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        }
        const float e8ioV = side == 0 ? p.e8ioRow : p.e8ioCol;
        const float e8ioEff = e8ioV / fminf(0.25f, 32.f * e8ioV);
        const __half2 e8ioH2 = __float2half2_rn(e8ioEff);
        const uint32_t e8ioU = *reinterpret_cast<const uint32_t*>(&e8ioH2);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          mxAll0 = __hmax2_nan(mxAll0, absH2g(accH[2 * nb]));
          mxAll1 = __hmax2_nan(mxAll1, absH2g(accH[2 * nb + 1]));
          if constexpr (zs::F16) {
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb]) : "r"(accH[2 * nb]),     "r"(e8ioU));
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb]) : "r"(accH[2 * nb + 1]), "r"(e8ioU));
          } else {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            x0[nb] = zs::pk(fmaf(f0.x, e8ioEff, zs::lo(x0[nb])), fmaf(f0.y, e8ioEff, zs::hi(x0[nb])));
            x1[nb] = zs::pk(fmaf(f1.x, e8ioEff, zs::lo(x1[nb])), fmaf(f1.y, e8ioEff, zs::hi(x1[nb])));
          }
        }
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      float s20 = 0.f, s21 = 0.f, q20 = 0.f, q21 = 0.f;
      tileMoments16<GENIE>(x0, x1, s20, s21, q20, q21);
      const float m20 = s20 * (1.f / 128.f), m21 = s21 * (1.f / 128.f);
      const float i20 = rsqrtf(fmaxf(fmaf(q20, 1.f / 128.f, -m20 * m20), 0.f) + p.eps);
      const float i21 = rsqrtf(fmaxf(fmaf(q21, 1.f / 128.f, -m21 * m21), 0.f) + p.eps);
      pnorm16(af8, x0, x1, m20, m21, i20, i21, sGmT, sBtT, q, nMax);
      const __half2 finAll = __hmax2_nan(mxAll0, mxAll1);
      const bool ovf1 = !(nMax <= 8.f);
      const bool ovf2 = (expCarry2(*reinterpret_cast<const uint32_t*>(&finAll)) & 0x80008000u) != 0u;
      if (__any_sync(~0u, ovf1) && ln == 0 && p.pvOvf) atomicOr(p.pvOvf, 8u);
      if (__any_sync(~0u, ovf2) && ln == 0 && p.pvOvf) atomicOr(p.pvOvf, 16u);
    }

    // ---- Phase 2: PairTransition (W1 from WR_O + resident W2 -> accH[32])
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      const float inv1Eff = (16.f / AF3_GT3_TSC) * p.inv1;
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const __half2 hinv1H2 = __float2half2_rn(0.5f * inv1Eff);
      const __half2 inv14H2 = __float2half2_rn(w2Sc * inv1Eff);
      const uint32_t hinv1U = *reinterpret_cast<const uint32_t*>(&hinv1H2);
      const uint32_t inv14U = *reinterpret_cast<const uint32_t*>(&inv14H2);
      __half2 mxPv0 = __float2half2_rn(0.f), mxPv1 = __float2half2_rn(0.f);
      uint32_t wide[32], hfA[4] = {0u, 0u, 0u, 0u}, hfB[4] = {0u, 0u, 0u, 0u};
      const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
      auto act4 = [&](const uint32_t* ab, uint32_t (&out)[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            uint32_t r = 0u;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int e = 4 * hh + 2 * c + side;
              uint32_t qv, uv, th, rv, pv;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(ab[e]), "r"(hinv1U));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(ab[8 + e]), "r"(inv14U));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
              const __half2 av = absH2g(pv);
              if (hh == 0) mxPv0 = __hmax2_nan(mxPv0, av); else mxPv1 = __hmax2_nan(mxPv1, av);
              r |= e8x2h(pv) << (16 * c);
            }
            out[2 * hh + side] = r;
          }
        }
      };
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t ph = wStep & 1u;
        const uint64_t d3 = desc128(sW2 + (uint32_t)j * 16384u);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll 1
        for (int H = 0; H < 2; ++H) {
          barWait(wFull + H, ph);
          const uint64_t dw = desc128(sW1 + (uint32_t)H * 16384u);
          wgFence();
          chainE8_128h(wide, af8, (uint32_t)dw, (uint32_t)(dw >> 32));
          wgCommit();
          wgWait0(); fenceR32(wide); fenceR4(hfA); fenceR4(hfB);
          __syncwarp(); if (ln == 0) barArrive(wEmpty + H);
          act4(wide, hfA); fenceR4(hfA);
          if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
          const uint32_t loH = lo3 + ((uint32_t)H << 2);
          wgFence();
          downFirstE8h0(accH, hfA, loH, hi3, j | H);
          wgCommit();
          act4(wide + 16, hfB); fenceR4(hfB);
          wgFence();
          mma128e8h<32, 1>(accH, hfB, loH, hi3);
          wgCommit();
        }
        ++wStep;
      }
      wgWait0(); fenceR32(accH); fenceR4(hfA); fenceR4(hfB);
      // Force all 16 af8 regs genuinely live past the rolled j/H loop (guards CUDA 13.0 ptxas WGMMA A-reg liveness bug)
      if (p.n < 0 && p.pvOvf) {
        uint32_t k = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) k ^= af8[e][0] ^ af8[e][1] ^ af8[e][2] ^ af8[e][3];
        atomicOr(p.pvOvf, k);
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        mxPv0 = __hmax2_nan(mxPv0, absH2g(accH[2 * nb]));
        mxPv1 = __hmax2_nan(mxPv1, absH2g(accH[2 * nb + 1]));
      }
      const __half2 finPv = __hmax2_nan(mxPv0, mxPv1);
      const bool ovfPv = (expCarry2(*reinterpret_cast<const uint32_t*>(&finPv)) & 0x80008000u) != 0u;
      if (__any_sync(~0u, ovfPv) && ln == 0 && p.pvOvf) atomicOr(p.pvOvf, 32u);
    }

    // ---- Phase 3: Residual Z_4 -> pair TMA store + LN_tin + inline LNH -> fa8
    int wiwE = warp & 3, lnE = lane;
    asm volatile("" : "+r"(wiwE), "+r"(lnE));
    const int gE = lnE >> 2, qE = lnE & 3;
    bool isEdge; int ar = 0, b0 = 0;
    tileOf(tIdx, isEdge, ar, b0);
    const int rowI0 = p.a0 + ar;
    int rowI = rowI0, jA = b0 + 16 * wiwE + gE;
    if constexpr (EDGE) {
      if (isEdge) {
        rowI = rowI0 + (p.er == 2 ? (wiwE >> 1) : wiwE);
        jA   = b0 + (p.er == 2 ? 16 * (wiwE & 1) : 0) + gE;
      }
    }
    const int jB = jA + 8;
    uint32_t fa8[4][4];
    float la[2][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      const float w2Sc = fminf(0.125f, 8.f * p.inv2);
      const float inv2Eff = (4.f * p.inv2) / w2Sc;
      const __half2 inv2H2 = __float2half2_rn(inv2Eff);
      const uint32_t inv2U = *reinterpret_cast<const uint32_t*>(&inv2H2);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (zs::F16) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x0[nb]) : "r"(accH[2 * nb]),     "r"(inv2U));
          asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(x1[nb]) : "r"(accH[2 * nb + 1]), "r"(inv2U));
        } else {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = zs::pk(fmaf(f0.x, inv2Eff, zs::lo(x0[nb])), fmaf(f0.y, inv2Eff, zs::hi(x0[nb])));
          x1[nb] = zs::pk(fmaf(f1.x, inv2Eff, zs::lo(x1[nb])), fmaf(f1.y, inv2Eff, zs::hi(x1[nb])));
        }
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        const uint64_t pOutPol = l2Pol(p.pOutProp);
        const CUtensorMap* mpStore = &p.mp;
        if constexpr (EDGE) { if (isEdge) mpStore = &p.mpEdge; }
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(mpStore, uXw + sl * 8192u, 64 * sl, b0, rowI0, pOutPol);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }

      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
      tileMoments16<GENIE>(x0, x1, sa, sb, va, vb);
      const float meanA = sa * (1.f / 128.f), meanB = sb * (1.f / 128.f);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / 128.f)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / 128.f)), 0.f) + 1e-5f);
      const uint32_t rAh = packH(rA, rA), rBh = packH(rB, rB);
      const float2 rAf = __half22float2(*reinterpret_cast<const __half2*>(&rAh));
      const float2 rBf = __half22float2(*reinterpret_cast<const __half2*>(&rBh));
      const float shA = -meanA * rAf.x, shB = -meanB * rBf.x;
      const bool ovfSh = !(fmaxf(fabsf(shA), fabsf(shB)) <= 8.f);
      if (__any_sync(~0u, ovfSh) && lnE == 0 && p.pvOvf) atomicOr(p.pvOvf, 64u);
      const uint32_t mArAh = packH(shA + 0.25f, shA + 0.25f), mBrBh = packH(shB + 0.25f, shB + 0.25f);
      uint32_t fa[8][4];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        if constexpr (zs::F16) {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][0]) : "r"(x0[2 * ks]),     "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][1]) : "r"(x1[2 * ks]),     "r"(rBh), "r"(mBrBh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][2]) : "r"(x0[2 * ks + 1]), "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(fa[ks][3]) : "r"(x1[2 * ks + 1]), "r"(rBh), "r"(mBrBh));
        } else {
          const float mArAf = fmaf(-meanA, rA, 0.25f), mBrBf = fmaf(-meanB, rB, 0.25f);
          fa[ks][0] = packH(fmaf(zs::lo(x0[2 * ks]),     rA, mArAf), fmaf(zs::hi(x0[2 * ks]),     rA, mArAf));
          fa[ks][1] = packH(fmaf(zs::lo(x1[2 * ks]),     rB, mBrBf), fmaf(zs::hi(x1[2 * ks]),     rB, mBrBf));
          fa[ks][2] = packH(fmaf(zs::lo(x0[2 * ks + 1]), rA, mArAf), fmaf(zs::hi(x0[2 * ks + 1]), rA, mArAf));
          fa[ks][3] = packH(fmaf(zs::lo(x1[2 * ks + 1]), rB, mBrBf), fmaf(zs::hi(x1[2 * ks + 1]), rB, mBrBf));
        }
      }
      if (p.lnhW) {
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t w[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4* ptr = p.lnhW + ((nb * 8 + gE) * 4 + qE) * 4 + u;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(w[4 * u + 0]), "=r"(w[4 * u + 1]), "=r"(w[4 * u + 2]), "=r"(w[4 * u + 3]) : "l"(ptr) : "memory");
          }
          la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                         : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
        }
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = e8x2h(fa[2 * jj][0])     | (e8x2h(fa[2 * jj][2])     << 16);
        fa8[jj][1] = e8x2h(fa[2 * jj][1])     | (e8x2h(fa[2 * jj][3])     << 16);
        fa8[jj][2] = e8x2h(fa[2 * jj + 1][0]) | (e8x2h(fa[2 * jj + 1][2]) << 16);
        fa8[jj][3] = e8x2h(fa[2 * jj + 1][1]) | (e8x2h(fa[2 * jj + 1][3]) << 16);
      }
    }

    // ---- Phase 4: Next-block outgoing tin90 (2x WR_O passes, rolled tp=0..1 for < 64 KiB SASS!)
    float mA = 0.f, mB = 0.f;
    if (!p.mask) {
      mA = (rowI < p.n && jA < p.n) ? 1.f : 0.f;
      mB = (rowI < p.n && jB < p.n) ? 1.f : 0.f;
    } else if (rowI < p.n) {
      if (jA < p.n) mA = p.mask[(size_t)rowI * p.n + jA];
      if (jB < p.n) mB = p.mask[(size_t)rowI * p.n + jB];
    }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
    uint32_t dK[4] = {0u, 0u, 0u, 0u};
    const uint32_t i8SL   = (p.i8t == 2) ? 0x5bc05bc0u : (p.i8t == 3) ? 0x5b805b80u : (p.i8t == 4) ? 0x5b005b00u : 0x5be75be7u;
    const uint32_t i8Mask = (p.i8t == 2) ? 0xfcfcfcfcu : (p.i8t == 3) ? 0xf8f8f8f8u : (p.i8t == 4) ? 0xf0f0f0f0u : 0xffffffffu;
    const uint32_t i8Add  = (p.i8t == 0) ? 0x66006600u : 0u;
    if constexpr (I8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = mA > 0.f ? fa8[jj][0] : 0u; fa8[jj][2] = mA > 0.f ? fa8[jj][2] : 0u;
        fa8[jj][1] = mB > 0.f ? fa8[jj][1] : 0u; fa8[jj][3] = mB > 0.f ? fa8[jj][3] : 0u;
      }
      uint32_t dS = ((uint32_t)rowI * 0x9E3779B1u) ^ ((uint32_t)jA * 0x85EBCA77u) ^ ((uint32_t)lnE * 0xC2B2AE3Du);
      dS ^= (fa8[0][0] ^ fa8[2][1]) * 0x27D4EB2Fu;
      dS ^= dS >> 15; dS *= 0x2C1B3C6Du; dS ^= dS >> 12; dS *= 0x297A2D39u; dS ^= dS >> 15;
      const uint32_t kNM = (p.i8t == 2) ? 0x00030003u : (p.i8t == 3) ? 0x00070007u : 0x000f000fu;
      const uint32_t kBS = (p.i8t == 2) ? 0x65846584u : (p.i8t == 3) ? 0x65886588u : 0x65906590u;
      if (p.i8t > 0) {
#pragma unroll
        for (int m = 0; m < 4; ++m) dK[m] = ((dS >> (4 * m)) & kNM) | kBS;
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t u = ((dS * (0x9E3779B1u + 0x3C6EF372u * (uint32_t)m)) & 0x03ff03ffu) | 0x64006400u;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(dK[m]) : "r"(u), "r"(0x142b142bu), "r"(0xd800d800u));
        }
      }
    }

    auto emitPlane = [&](int pc, const uint32_t* hacc, uint32_t uDst) __attribute__((always_inline)) {
      const int Gp = pc >> 1, n4 = (pc & 1) * 4;
      const uint32_t mrow = (uint32_t)(lnE & 7), mch = mrow >> 1;
      uint32_t wAB[4];
      if constexpr (I8) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t hs = sHs[16 * pc + 4 * m + qE];
          uint32_t tvA, rA2, tvB, rB2;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tvA) : "r"(hacc[2 * (m + 4)]));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tvA) : "r"(tvA), "r"(hs));
          asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(rA2) : "r"(hacc[2 * m]), "r"(tvA), "r"(0x38003800u));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(rA2) : "r"(rA2), "r"(i8SL), "r"(dK[m]));
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(rA2) : "r"(rA2), "r"(i8Add));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tvB) : "r"(hacc[2 * (m + 4) + 1]));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tvB) : "r"(tvB), "r"(hs));
          asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(rB2) : "r"(hacc[2 * m + 1]), "r"(tvB), "r"(0x38003800u));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(rB2) : "r"(rB2), "r"(i8SL), "r"(dK[m ^ 1]));
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(rB2) : "r"(rB2), "r"(i8Add));
          wAB[m] = __byte_perm(rA2, rB2, 0x6420u) & i8Mask;
        }
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          uint32_t tvA, rA2, tvB, rB2; uint16_t eA, eB;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tvA) : "r"(hacc[2 * (m + 4)]));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tvA) : "r"(tvA), "r"(hmA));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(rA2) : "r"(hacc[2 * m]), "r"(tvA));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(rA2));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tvB) : "r"(hacc[2 * (m + 4) + 1]));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tvB) : "r"(tvB), "r"(hmB));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(rB2) : "r"(hacc[2 * m + 1]), "r"(tvB));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(rB2));
          wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
        }
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lnE >> 3) + mch) ^ (4u * (mrow & 1));
      uint32_t col16 = (uint32_t)wiwE ^ ((ch >> 1) & 3u);
      if constexpr (EDGE) { if (isEdge) col16 = (uint32_t)wiwE; }
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * col16 + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uDst + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
    };

    const uint64_t dw0 = desc128(su(smem + L::WR_O)), dw1 = desc128(su(smem + L::WR_O) + 16384u);
    const uint32_t lo0 = (uint32_t)dw0, hi0 = (uint32_t)(dw0 >> 32);
    const uint32_t lo1 = (uint32_t)dw1, hi1 = (uint32_t)(dw1 >> 32);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);

    // Rolled tp=0..1, H=0..1: uses ONE accH[32] (no accBH[32] -> -32 regs, STACK:0!) and 4x smaller SASS (< 4,096 insns!)
#pragma unroll 1
    for (int tp = 0; tp < 2; ++tp) {
      const uint32_t phT = wStep & 1u;
#pragma unroll 1
      for (int H = 0; H < 2; ++H) {
        barWait(wFull + H, phT);
        wgFence();
        chainE8_128h(accH, fa8, H ? lo1 : lo0, H ? hi1 : hi0);
        wgCommit();
        if (tp == 0 && H == 0 && p.lnhW && valid && rowI < p.n) {
          const size_t posA = (size_t)rowI * p.n + jA, posB = (size_t)rowI * p.n + jB;
          if (p.lnhHalf) {
            half* o0 = reinterpret_cast<half*>(p.lnhOut) + (size_t)(2 * qE) * (size_t)p.lnhStride;
            half* o1 = o0 + 8 * (size_t)p.lnhStride;
            if (jA < p.n) {
              o0[posA] = __float2half_rn(la[0][0]); o0[(size_t)p.lnhStride + posA] = __float2half_rn(la[0][1]);
              o1[posA] = __float2half_rn(la[1][0]); o1[(size_t)p.lnhStride + posA] = __float2half_rn(la[1][1]);
            }
            if (jB < p.n) {
              o0[posB] = __float2half_rn(la[0][2]); o0[(size_t)p.lnhStride + posB] = __float2half_rn(la[0][3]);
              o1[posB] = __float2half_rn(la[1][2]); o1[(size_t)p.lnhStride + posB] = __float2half_rn(la[1][3]);
            }
          } else {
            float* o0 = p.lnhOut + (size_t)(2 * qE) * (size_t)p.lnhStride;
            float* o1 = o0 + 8 * (size_t)p.lnhStride;
            if (jA < p.n) {
              o0[posA] = la[0][0]; o0[(size_t)p.lnhStride + posA] = la[0][1];
              o1[posA] = la[1][0]; o1[(size_t)p.lnhStride + posA] = la[1][1];
            }
            if (jB < p.n) {
              o0[posB] = la[0][2]; o0[(size_t)p.lnhStride + posB] = la[0][3];
              o1[posB] = la[1][2]; o1[(size_t)p.lnhStride + posB] = la[1][3];
            }
          }
        }
        if (H == 0) {
          if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        wgWait0(); fenceR32(accH);
        __syncwarp(); if (lnE == 0) barArrive(wEmpty + H);
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t h16[16];
#pragma unroll
          for (int k = 0; k < 16; ++k) h16[k] = sub ? accH[16 + k] : accH[k];
          emitPlane(4 * tp + 2 * H + sub, h16, uXw + 8192u);
        }
      }
      ++wStep;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        const CUtensorMap *maUse = &p.ma, *mbUse = &p.mb;
        if constexpr (EDGE) { if (isEdge) { maUse = &p.maEdge; mbUse = &p.mbEdge; } }
        tma3Store(maUse, uXw + 8192u,          b0, rowI0, 64 * tp);
        tma3Store(mbUse, uXw + 8192u + 4096u,  b0, rowI0, 64 * tp);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <typename F>
inline void setSmemAttr(F fn, size_t smemBytes) {
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes);
}

template <typename F, typename P>
inline void launchPdl(F fn, unsigned grid, unsigned block, size_t smemBytes, const P& p, cudaStream_t stream, bool pdl) {
  if (!pdl) {
    fn<<<dim3(grid), dim3(block), smemBytes, stream>>>(p);
    return;
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fn, p);
}

} // namespace detail

RC8_LINK void launch_ginColOnly90K8(const ParamsGC8& p, bool useLm, int sms, cudaStream_t stream, bool pdl) {
  (void)useLm;
  const int need = (p.tiles + detail::LayGC8::RW - 1) / detail::LayGC8::RW;
  const unsigned grid = (unsigned)(need < sms ? need : sms);
  constexpr size_t SM = (size_t)detail::LayGC8::SMEM;
  static thread_local bool attr = false;
  if (!attr) { detail::setSmemAttr(detail::ginColOnly90K8, SM); attr = true; }
  detail::launchPdl(detail::ginColOnly90K8, grid, 512u, SM, p, stream, pdl);
}

RC8_LINK void launch_goutTrans3K8Both(const ParamsGT3B8& p, bool edge, int sms, cudaStream_t stream, bool pdl) {
  const unsigned grid = (unsigned)(p.pairs < sms ? p.pairs : sms);
  const bool gn = genieOn();
  constexpr size_t SM = (size_t)detail::LayGT3B8::SMEM;
  auto go = [&](auto eTag, auto gnTag) {
    constexpr bool E = decltype(eTag)::value, GN = decltype(gnTag)::value;
    static thread_local bool attr = false;
    if (!attr) { detail::setSmemAttr(detail::goutTrans3K8Both<E, GN>, SM); attr = true; }
    detail::launchPdl(detail::goutTrans3K8Both<E, GN>, grid, 512u, SM, p, stream, pdl);
  };
  if (gn) {
    if (edge) go(std::true_type{}, std::true_type{});
    else      go(std::false_type{}, std::true_type{});
  } else {
    if (edge) go(std::true_type{}, std::false_type{});
    else      go(std::false_type{}, std::false_type{});
  }
}

RC8_LINK void launch_goutTrans3TinE8KBoth(const ParamsGT3TinB8& p, bool useI8, bool edge, int sms, cudaStream_t stream, bool pdl) {
  const unsigned grid = (unsigned)(p.pairs < sms ? p.pairs : sms);
  const bool gn = genieOn();
  constexpr size_t SM = (size_t)detail::LayGT3TinB8::SMEM;
  auto go = [&](auto iTag, auto eTag, auto gnTag) {
    constexpr bool I = decltype(iTag)::value, E = decltype(eTag)::value, GN = decltype(gnTag)::value;
    static thread_local bool attr = false;
    if (!attr) { detail::setSmemAttr(detail::goutTrans3TinE8KBoth<I, E, GN>, SM); attr = true; }
    detail::launchPdl(detail::goutTrans3TinE8KBoth<I, E, GN>, grid, 512u, SM, p, stream, pdl);
  };
  if (gn) {
    if (useI8) { if (edge) go(std::true_type{}, std::true_type{}, std::true_type{});  else go(std::true_type{}, std::false_type{}, std::true_type{}); }
    else       { if (edge) go(std::false_type{}, std::true_type{}, std::true_type{}); else go(std::false_type{}, std::false_type{}, std::true_type{}); }
  } else {
    if (useI8) { if (edge) go(std::true_type{}, std::true_type{}, std::false_type{});  else go(std::true_type{}, std::false_type{}, std::false_type{}); }
    else       { if (edge) go(std::false_type{}, std::true_type{}, std::false_type{}); else go(std::false_type{}, std::false_type{}, std::false_type{}); }
  }
}

#else
void launch_ginColOnly90K8(const ParamsGC8& p, bool useLm, int sms, cudaStream_t stream, bool pdl);
void launch_goutTrans3K8Both(const ParamsGT3B8& p, bool edge, int sms, cudaStream_t stream, bool pdl);
void launch_goutTrans3TinE8KBoth(const ParamsGT3TinB8& p, bool useI8, bool edge, int sms, cudaStream_t stream, bool pdl);
#endif

} // namespace rowcol8_90
