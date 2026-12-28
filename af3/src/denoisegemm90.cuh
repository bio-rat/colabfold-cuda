// denoisegemm90.cuh - Hopper (sm_90a) TMA + wgmma denoiser GEMM stages that beat cuBLASLt under
// real-fold L2-cold weights (24 rotating blocks >> 50 MB L2):
//   1) FP8 e4m3 outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768])
//   2) FP8 e4m3 downProj (M x 1536 @ 768  x 1536^T -> f16[M, 768])
//   3) FP16     q/k/v/g  (M x 768  @ 3072 x 768^T  -> f16[M, 3072]) via C^T = W @ X^T (96 CTAs = 1 wave)
//   4) FP16     outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768]) for ESMFold2 (attOut8 off)
// FP32-accum paths are bit-exact vs cuBLASLt FP32-accum; optional FP16-accum (DG_HACC, M>=2500, AF3_DG_HACC=0 off)
// uses liveM nonfinite guards feeding fl90::LF_FL_PVOVF for automatic FP32 retry. 0 ptxas C751x warnings.
// Modular device phase helpers (fp8TilePhase, fp8CtPhase, f16CtPhase) can also be composed inside a
// persistent/cooperative denoiser kernel.
// Shared by af3/src/diffusion.cuh and ef2/src/diffusion.cuh. AF3_DGEMM90=0 disables; AF3_DGEMM90_MASK
// bitmask (1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out, default 15) selects individual stages.
#pragma once
#include "toma_short90.cuh"

namespace dgemm90 {

struct Fp8P {
  CUtensorMap tmX, tmW, tmOut;
  int M, K;
  float alpha;
};

struct CtP {
  CUtensorMap tmW, tmX, tmOut64, tmOutTail;
  int M, N, K;
  float alpha;
};

struct F16N256P {
  CUtensorMap tmX, tmW;
  half* out;
  int M, N, K, mTiles, liveM;
  int ld;                // (f16Tile192_3WgWsPersistK<.., LD = true>: the output's row stride, where it is wider than N)
  const void* warm;      // (#643: any byte of this kernel's weights, read once before the PDL wait to warm the constant bank; may be null)
  int qLast;             // (#806, f16Tile256WsPersistK: 1 = the Q|K|V|gate projection's tiles in column order gate, V, K, Q)
  half* act;             // (FUSE_RES: DT_ACT_BF16 as half*, updated in-place: act += y * sigmH2c(gate, 0.5/64))
  const half* gate;      // (FUSE_RES: base gate pointer before LF_DT_OFF[1])
  const unsigned long long* dtOff; // (FUSE_RES: &LF_DT_OFF[0], read dtOff[1] for CUDA-graph-safe gate offset)
  int ldg;               // (FUSE_RES: gate row stride in halfs)
  int period;            // (FUSE_RES: tokens per sample, row % period -> token)
  uint64_t aProp;        // (FUSE_RES: L2::cache_hint persisting property for act)
  int nFast;             // (#885: 1 = N-fastest dim3(nTiles, mTiles) when M > N and nTiles is odd so CL12 cannot run)
};

struct ZeroYP {
  CUtensorMap tmX, tmW;
  half* out;
  int M, N, K;
  float alpha;
  int liveM;
  float alphaBlk[4];     // (fp8ZeroYTileK<.., BLK = true>: the output scale of column block n0 / blkN - QKVG's four matrices each packed at its own power of two)
  int blkN;
  int ldOut;             // (BLK: the output's row stride)
  uint8_t* qk8;          // (QK8: [row][2048] e4m3 Q/K with qBias & logit scale folded in, layout at MixP::qk8)
  uint8_t* g8;           // (#815 / #1119b: [row][blkN] u8 round_even(255 * sigmoid(gate)) for n0 >= 3 * blkN, nullptr = f16)
  const float* qBias;
  float qkS;
  const void* warm;      // (#643: any byte of this kernel's weights, read once before the PDL wait to warm the constant bank; may be null)
  half* act;             // (FUSE_RES: DT_ACT_BF16 as half*, updated in-place: act += y * sigmH2c(gate, 0.5/64))
  const half* gate;      // (FUSE_RES: base gate pointer before LF_DT_OFF[1])
  const unsigned long long* dtOff; // (FUSE_RES: &LF_DT_OFF[0], read dtOff[1] for CUDA-graph-safe gate offset)
  int ldg;               // (FUSE_RES: gate row stride in halfs)
  int period;            // (FUSE_RES: tokens per sample, row % period -> token)
  uint64_t aProp;        // (FUSE_RES: L2::cache_hint persisting property for act)
  int nFast;             // (#885: 1 = N-fastest dim3(nTiles, mTiles) when M > N and nTiles is odd so CL12 cannot run)
  unsigned* pvOvf;       // (#1109 v3: fl90::pvOvfPtr() when HACC8=true)
  unsigned* pvDiag;      // (#1109 v3: fl90::diffHacc8OvfPtr() dedicated per-path mask)
  unsigned forceInf;     // (#1109 v3: AF3_DIFF_HACC8_FORCE_OVF path bitmask)
};

inline bool zyCl12On() {
  static const bool on = !(getenv("AF3_ZY_CL12") && !atoi(getenv("AF3_ZY_CL12")));
  return on;
}

inline bool zyNFastOn() {
  static const bool on = !(getenv("AF3_ZY_NFAST") && !atoi(getenv("AF3_ZY_NFAST")));
  return on;
}

struct FuseResP {
  half* act;
  const half* gate;
  const unsigned long long* dtOff;
  int ldg, period, liveM;
  uint64_t aProp;
};

// (fable, AF3_QKVG8=3) fp8VtTileK: the token attention's V made in the other orientation, e4m3, for an e4m3 P x V in tok90
struct VtP {
  CUtensorMap tmA, tmB;      // A = the V weight e4m3 [768 channels][K], natural order; B = x e4m3 [sample * ntok + token][K]
  uint8_t* vt;               // out: [sample * heads + head][64-token tile][3072 B] (layout at the kernel)
  int ntok, nT64, heads;     // tokens a sample, 64-token tiles a sample
  int nTile;                 // BN-token tiles a sample (grid y = samples * nTile)
  float alpha;               // accumulator -> stored value
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint64_t* b, uint32_t c) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

// --- FP8 e4m3 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_fp8_n32(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n96_h(uint32_t (&d)[24], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, %26, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n128_h(uint32_t (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n192_h(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
__device__ __forceinline__ uint32_t dg90_exp_carry2(uint32_t h2) {
  return (h2 & 0x7c007c00u) + 0x04000400u;
}
__device__ __forceinline__ uint32_t dg90_cvt_e4m3x2_h2(uint32_t h2) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
  return (uint32_t)out;
}
__device__ __forceinline__ uint32_t dg90_hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t dg90_hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

// --- FP16 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_f16_n48(float (&d)[24], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, %26, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n104(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n104k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51}, %52, %53, %54, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, %68, %69, %70, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(da), "l"(db), "n"(SD));
}

__device__ __forceinline__ uint32_t dgExpCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
// (#1131 follow-up) the check of a trimmed store, read from the RAW max-abs m: bit 15 of a lane is set when the raw value is
// NaN/Inf or when trimming rounds it up to Inf ((m + add) >= 0x7c00). With add = 0 this is dgExpCarry2. Each lane tops out at
// 0x7fff + 0x0400 + 0x0040 = 0x843f (legacy t=7; FXQ E<=10 tops at 0x842f), so nothing carries between lanes. (KITE, BIO-RAT)
__device__ __forceinline__ uint32_t dgTrimCarry2(uint32_t m, uint32_t add) { return (m & 0x7fff7fffu) + 0x04000400u + add; }
__device__ __forceinline__ void dgMarkOvf(uint32_t bad) {
#ifdef LF_FL90
  if (bad & 0x80008000u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
#else
  (void)bad;
#endif
}
// ChatGPT #219b: 3-chain HMNMX2.NAN |a|,|b| + VHMNMX.NAN |a|,|b|,acc reduces 24/32 packed half words per row
// in 13/17 Unit-L ops (+ 3 expCarry2) vs 59/79 ops, bit-identical overflow/NaN detection with zero output change.
__device__ __forceinline__ __half2 dgLeafMaxAbs(uint32_t a, uint32_t b) {
  return __hmax2_nan(__habs2(*reinterpret_cast<const __half2*>(&a)), __habs2(*reinterpret_cast<const __half2*>(&b)));
}
__device__ __forceinline__ __half2 dgStepMaxAbs(__half2 acc, uint32_t a, uint32_t b) {
  return __hmax2_nan(__hmax2_nan(__habs2(*reinterpret_cast<const __half2*>(&a)), __habs2(*reinterpret_cast<const __half2*>(&b))), acc);
}
template <int NG>
__device__ __forceinline__ void dgStoreAndCheck(half* dst, const uint32_t* acc, int o, int row, int liveM, uint32_t trim = 0u, bool v256 = false) {
  const DTrim16 xt(trim, v256);                  // (#1131/#1179; checks read raw words, dgTrimCarry2 adds conservative carry)
  static_assert(NG == 3 || NG == 6 || NG == 8, "dgStoreAndCheck supports NG=3 (N=96), NG=6 (N=192), or NG=8 (N=256)");
  __half2 m0{}, m1{}, m2{};
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 8;
    const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
    *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(xt(w0), xt(w1), xt(w2), xt(w3));
    if constexpr (NG == 3) {
      // 4 + 4 + 4 packed words = 6 ops + 2 final HMNMX2.NAN (depth 3)
      if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 1) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else              { m2 = dgLeafMaxAbs(w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
    } else if constexpr (NG == 6) {
      // 8 + 8 + 8 packed words = 13 ops (depth 5)
      if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 1) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 2) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 3) { m1 = dgStepMaxAbs(m1, w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 4) { m2 = dgLeafMaxAbs(w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
      else              { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
    } else {
      // 12 + 10 + 10 packed words = 17 ops (depth 7)
      if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 1) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 2) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 3) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 4) { m1 = dgStepMaxAbs(m1, w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 5) { m1 = dgStepMaxAbs(m1, w0, w1); m2 = dgLeafMaxAbs(w2, w3); }
      else if (gg == 6) { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
      else              { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
    }
  }
  if (row < liveM) {
    const __half2 fin = __hmax2_nan(__hmax2_nan(m0, m1), m2);
    dgMarkOvf(dgTrimCarry2(*reinterpret_cast<const uint32_t*>(&fin), xt.add));
  }
}

// (#1129, credit @bio-rat) 16a2 diffusion read-once Q8 (E4M3 x4) & G8 (u8 round_even(255*sigmoid(g))) stores from HACC f16x2.
// Q8 checks max(|q|) < 112.0 (4*112 = 448 E4M3 max) + Inf/NaN -> LF_FL_PVOVF; G8 checks pre-tanh expCarry2 -> LF_FL_PVOVF.
__device__ __forceinline__ uint32_t dgPack4Q8H2(uint32_t w0, uint32_t w1) {
  const __half2 sc = __float2half2_rn(4.0f);
  const __half2 a = __hmul2(*reinterpret_cast<const __half2*>(&w0), sc);
  const __half2 b = __hmul2(*reinterpret_cast<const __half2*>(&w1), sc);
  uint16_t e0, e1;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(*reinterpret_cast<const uint32_t*>(&a)));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
  return (uint32_t)e0 | ((uint32_t)e1 << 16);
}
__device__ __forceinline__ uint32_t dgPack4G8H2(uint32_t w0, uint32_t w1) {
  constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
  uint32_t h0, h1, t0, t1, s0, s1, u0, u1, r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(w0), "r"(kHalf));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(w1), "r"(kHalf));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(s0) : "r"(t0), "r"(kHalf));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(s1) : "r"(t1), "r"(kHalf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(s0), "r"(k255), "r"(k1024));
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(s1), "r"(k255), "r"(k1024));
  asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(r) : "r"(u0), "r"(u1));
  return r;
}
template <int NG, bool IS_G8>
__device__ __forceinline__ void dgStoreQg8AndCheck(uint8_t* dst, const uint32_t* acc, int o, int row, int liveM) {
  static_assert(NG == 6 || NG == 8, "dgStoreQg8AndCheck supports NG=6 (N=192) or NG=8 (N=256)");
  __half2 m0{}, m1{}, m2{};
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 8;
    const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
    uint2 p8;
    if constexpr (IS_G8) {
      p8.x = dgPack4G8H2(w0, w1);
      p8.y = dgPack4G8H2(w2, w3);
    } else {
      p8.x = dgPack4Q8H2(w0, w1);
      p8.y = dgPack4Q8H2(w2, w3);
    }
    *reinterpret_cast<uint2*>(dst + gg * 32) = p8;
    if constexpr (NG == 6) {
      if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 1) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 2) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 3) { m1 = dgStepMaxAbs(m1, w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 4) { m2 = dgLeafMaxAbs(w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
      else              { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
    } else {
      if (gg == 0)      { m0 = dgLeafMaxAbs(w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 1) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 2) { m0 = dgStepMaxAbs(m0, w0, w1); m0 = dgStepMaxAbs(m0, w2, w3); }
      else if (gg == 3) { m1 = dgLeafMaxAbs(w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 4) { m1 = dgStepMaxAbs(m1, w0, w1); m1 = dgStepMaxAbs(m1, w2, w3); }
      else if (gg == 5) { m1 = dgStepMaxAbs(m1, w0, w1); m2 = dgLeafMaxAbs(w2, w3); }
      else if (gg == 6) { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
      else              { m2 = dgStepMaxAbs(m2, w0, w1); m2 = dgStepMaxAbs(m2, w2, w3); }
    }
  }
  if (row < liveM) {
    const __half2 fin = __hmax2_nan(__hmax2_nan(m0, m1), m2);
    const uint32_t fu = *reinterpret_cast<const uint32_t*>(&fin);
    if constexpr (IS_G8) {
      dgMarkOvf(dgExpCarry2(fu));
    } else {
      if (((fu & 0x7fffu) >= 0x5700u) || (((fu >> 16) & 0x7fffu) >= 0x5700u)) dgMarkOvf(0x80008000u);
    }
  }
}

// (claude #1070) one column slice of a tile: 32 * NG columns stored and checked like dgStoreAndCheck
template <int NG>
__device__ __forceinline__ void dgStoreSlice(half* dst, const uint32_t* acc, int o, int row, int liveM, uint32_t trim = 0u, bool v256 = false) {
  const DTrim16 xt(trim, v256);
  __half2 m{};
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 8;
    const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
    *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(xt(w0), xt(w1), xt(w2), xt(w3));
    m = gg == 0 ? dgLeafMaxAbs(w0, w1) : dgStepMaxAbs(m, w0, w1);
    m = dgStepMaxAbs(m, w2, w3);
  }
  if (row < liveM) dgMarkOvf(dgTrimCarry2(*reinterpret_cast<const uint32_t*>(&m), xt.add));
}

__device__ __forceinline__ uint32_t dgFuseSigmU32(uint32_t raw, __half2 h05, __half2 h05_64) {
  __half2 hx = __hmul2(*reinterpret_cast<const __half2*>(&raw), h05);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
  __half2 r = __hfma2(h05_64, *reinterpret_cast<const __half2*>(&t), h05_64);
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t dgFuseHfmaU32(uint32_t y, uint32_t gv, uint32_t a) {
  __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&y),
                      *reinterpret_cast<const __half2*>(&gv),
                      *reinterpret_cast<const __half2*>(&a));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint4 dgFuseLdAct(const half* ap, uint64_t aPol) {
  uint4 u;
  asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ap), "l"(aPol) : "memory");
  return u;
}
__device__ __forceinline__ void dgFuseStAct(half* ap, uint4 u, uint64_t aPol) {
  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(ap), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "l"(aPol) : "memory");
}
__device__ __forceinline__ int dgFuseRowTok(int row, int period) {
  int tok = row;
  const int p2 = period << 1;
  if (tok >= p2) tok -= p2;
  if (tok >= p2) tok -= p2;
  if (tok >= period) tok -= period;
  return tok;
}
__device__ __forceinline__ void dgFuseHaccOne(const uint32_t* acc, int gg, int o, half* aRow,
                                              uint4 a, uint4 gv, __half2& mx, bool first,
                                              __half2 h05, __half2 h05_64, uint64_t aPol) {
  const int b = gg * 8;
  const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
  if (first) { mx = dgLeafMaxAbs(w0, w1); mx = dgStepMaxAbs(mx, w2, w3); }
  else       { mx = dgStepMaxAbs(mx, w0, w1); mx = dgStepMaxAbs(mx, w2, w3); }
  a.x = dgFuseHfmaU32(w0, dgFuseSigmU32(gv.x, h05, h05_64), a.x);
  a.y = dgFuseHfmaU32(w1, dgFuseSigmU32(gv.y, h05, h05_64), a.y);
  a.z = dgFuseHfmaU32(w2, dgFuseSigmU32(gv.z, h05, h05_64), a.z);
  a.w = dgFuseHfmaU32(w3, dgFuseSigmU32(gv.w, h05, h05_64), a.w);
  dgFuseStAct(aRow + gg * 32, a, aPol);
}
// High-MLP chunk-pipelined FUSE_RES epilogue for FP16 HACC ZeroY tiles (zero lambdas -> 0 B stack at -O1):
// - 256-thread tiles (255-reg cap): MLP=4 (half row, BN=256).
// - 384-thread tiles (168-reg cap): MLP=2 (128B cache-line pairs, BN=192 or BN=256).
template <int BN, int MLP, class P>
__device__ __forceinline__ void dgFuseResF16Hacc(const uint32_t* acc, const P& p,
                                                 int m0, int n0, int wg, int wiw, int lane) {
  static_assert(BN == 128 || BN == 192 || BN == 256, "dgFuseResF16Hacc supports BN=128 (d320), 192 or 256");
  static_assert(MLP == 2 || MLP == 4, "dgFuseResF16Hacc MLP");
  constexpr int NC = (BN / 32) / MLP;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  uint64_t aPol = 0;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp));
  const half* gateBase = p.gate + (p.dtOff ? p.dtOff[1] : 0ull);
  const __half2 h05 = __float2half2_rn(0.5f), h05_64 = __float2half2_rn(0.5f / 64.f);
  const bool ok0 = r0 < p.liveM, ok1 = r1 < p.liveM;
  half* act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
  half* act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
  const half* gate0 = ok0 ? gateBase + (size_t)dgFuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
  const half* gate1 = ok1 ? gateBase + (size_t)dgFuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;

  uint4 pa[MLP], pg[MLP];
  if (ok0) {
#pragma unroll
    for (int k = 0; k < MLP; ++k) {
      pa[k] = dgFuseLdAct(act0 + k * 32, aPol);
      pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
    }
  }
  wgmma_wait<0>();
  if (ok0) {
    __half2 mx0{};
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act0 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + off + k * 32));
        }
      } else if (ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k)
        dgFuseHaccOne(acc, c * MLP + k, 0, act0, pa[k], pg[k], mx0, (c == 0 && k == 0), h05, h05_64, aPol);
      if (c + 1 < NC || ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
    dgMarkOvf(dgExpCarry2(*reinterpret_cast<const uint32_t*>(&mx0)));
  } else if (ok1) {
#pragma unroll
    for (int k = 0; k < MLP; ++k) {
      pa[k] = dgFuseLdAct(act1 + k * 32, aPol);
      pg[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
    }
  }
  if (ok1) {
    __half2 mx1{};
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + off + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k)
        dgFuseHaccOne(acc, c * MLP + k, 1, act1, pa[k], pg[k], mx1, (c == 0 && k == 0), h05, h05_64, aPol);
      if (c + 1 < NC) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
    dgMarkOvf(dgExpCarry2(*reinterpret_cast<const uint32_t*>(&mx1)));
  }
}
// High-MLP FUSE_RES epilogue for FP8 3-WG 192/256-column ZeroY tiles (168-reg cap).
// Packs float acc -> packed f16x2 yH0+yH1 right after wgmma_wait<0>() (bit-identical), halving accumulator
// registers before global act/gate RMW. On BN=256 (168-reg cap), defers act/gate loads until after packing
// to guarantee 0 B stack spills (REG=155..156, STK=0).
template <int NW, int BN, bool WAIT = true, class P>
__device__ __forceinline__ void dgFuseResFp8(const float* acc, const float* acc1, const P& p,
                                             int m0, int n0, int wg, int wiw, int lane) {
  static_assert(NW == 3 && (BN == 128 || BN == 192 || BN == 256),
                "dgFuseResFp8 supports 3-WG BN=128, 192 or 256");
  constexpr int MLP = 2, NG = BN / 32, NC = NG / MLP;
  static_assert(BN % (32 * MLP) == 0 && NC >= 1 && NC * MLP == NG, "dgFuseResFp8 NC");
  constexpr bool PRELOAD = (BN == 192);
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  const float alpha = p.alpha;
  const bool ok0 = r0 < p.liveM, ok1 = r1 < p.liveM;
  uint64_t aPol = 0;
  half* act0 = nullptr;
  half* act1 = nullptr;
  const half* gate0 = nullptr;
  const half* gate1 = nullptr;
  uint4 pa[MLP], pg[MLP];
  if constexpr (PRELOAD) {
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp));
    const half* gateBase = p.gate + (p.dtOff ? p.dtOff[1] : 0ull);
    act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
    act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
    gate0 = ok0 ? gateBase + (size_t)dgFuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    gate1 = ok1 ? gateBase + (size_t)dgFuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    if (ok0) {
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        pa[k] = dgFuseLdAct(act0 + k * 32, aPol);
        pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
      }
    }
  }
  if constexpr (WAIT) wgmma_wait<0>();
  uint32_t yH0[NG * 4];
  uint32_t yH1[NG * 4];
  if constexpr (BN == 256) {
#pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
      const int b = gg * 16;
      yH0[gg*4+0] = pack_h2(acc[b+0]  * alpha, acc[b+1]  * alpha);
      yH0[gg*4+1] = pack_h2(acc[b+4]  * alpha, acc[b+5]  * alpha);
      yH0[gg*4+2] = pack_h2(acc[b+8]  * alpha, acc[b+9]  * alpha);
      yH0[gg*4+3] = pack_h2(acc[b+12] * alpha, acc[b+13] * alpha);
      yH1[gg*4+0] = pack_h2(acc[b+2]  * alpha, acc[b+3]  * alpha);
      yH1[gg*4+1] = pack_h2(acc[b+6]  * alpha, acc[b+7]  * alpha);
      yH1[gg*4+2] = pack_h2(acc[b+10] * alpha, acc[b+11] * alpha);
      yH1[gg*4+3] = pack_h2(acc[b+14] * alpha, acc[b+15] * alpha);
    }
#pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
      const int b = gg * 16, g2 = gg + 4;
      yH0[g2*4+0] = pack_h2(acc1[b+0]  * alpha, acc1[b+1]  * alpha);
      yH0[g2*4+1] = pack_h2(acc1[b+4]  * alpha, acc1[b+5]  * alpha);
      yH0[g2*4+2] = pack_h2(acc1[b+8]  * alpha, acc1[b+9]  * alpha);
      yH0[g2*4+3] = pack_h2(acc1[b+12] * alpha, acc1[b+13] * alpha);
      yH1[g2*4+0] = pack_h2(acc1[b+2]  * alpha, acc1[b+3]  * alpha);
      yH1[g2*4+1] = pack_h2(acc1[b+6]  * alpha, acc1[b+7]  * alpha);
      yH1[g2*4+2] = pack_h2(acc1[b+10] * alpha, acc1[b+11] * alpha);
      yH1[g2*4+3] = pack_h2(acc1[b+14] * alpha, acc1[b+15] * alpha);
    }
  } else {
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 16;
      yH0[gg*4+0] = pack_h2(acc[b+0]  * alpha, acc[b+1]  * alpha);
      yH0[gg*4+1] = pack_h2(acc[b+4]  * alpha, acc[b+5]  * alpha);
      yH0[gg*4+2] = pack_h2(acc[b+8]  * alpha, acc[b+9]  * alpha);
      yH0[gg*4+3] = pack_h2(acc[b+12] * alpha, acc[b+13] * alpha);
      yH1[gg*4+0] = pack_h2(acc[b+2]  * alpha, acc[b+3]  * alpha);
      yH1[gg*4+1] = pack_h2(acc[b+6]  * alpha, acc[b+7]  * alpha);
      yH1[gg*4+2] = pack_h2(acc[b+10] * alpha, acc[b+11] * alpha);
      yH1[gg*4+3] = pack_h2(acc[b+14] * alpha, acc[b+15] * alpha);
    }
  }
  if constexpr (!PRELOAD) {
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp));
    const half* gateBase = p.gate + (p.dtOff ? p.dtOff[1] : 0ull);
    act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
    act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
    gate0 = ok0 ? gateBase + (size_t)dgFuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    gate1 = ok1 ? gateBase + (size_t)dgFuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    if (ok0) {
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        pa[k] = dgFuseLdAct(act0 + k * 32, aPol);
        pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
      }
    }
  }
  const __half2 h05 = __float2half2_rn(0.5f), h05_64 = __float2half2_rn(0.5f / 64.f);
  if (ok0) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act0 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + off + k * 32));
        }
      } else if (ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        const int gg = c * MLP + k;
        uint4 a = pa[k], gv = pg[k];
        a.x = dgFuseHfmaU32(yH0[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
        a.y = dgFuseHfmaU32(yH0[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
        a.z = dgFuseHfmaU32(yH0[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
        a.w = dgFuseHfmaU32(yH0[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
        dgFuseStAct(act0 + gg * 32, a, aPol);
      }
      if (c + 1 < NC || ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
  } else if (ok1) {
#pragma unroll
    for (int k = 0; k < MLP; ++k) {
      pa[k] = dgFuseLdAct(act1 + k * 32, aPol);
      pg[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
    }
  }
  if (ok1) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + off + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        const int gg = c * MLP + k;
        uint4 a = pa[k], gv = pg[k];
        a.x = dgFuseHfmaU32(yH1[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
        a.y = dgFuseHfmaU32(yH1[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
        a.z = dgFuseHfmaU32(yH1[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
        a.w = dgFuseHfmaU32(yH1[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
        dgFuseStAct(act1 + gg * 32, a, aPol);
      }
      if (c + 1 < NC) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
  }
}
// (#1109 v2: FP16-accum fused residual epilogue; freed 64 acc regs unlock PRELOAD=true on BOTH BN=192 and BN=256!)
template <int NW, int BN>
__device__ __forceinline__ void dgFuseResFp8H(uint32_t* accH, const uint32_t* acc1H, const ZeroYP& p,
                                              int m0, int n0, int wg, int wiw, int lane) {
  static_assert(NW == 3 && (BN == 192 || BN == 256), "dgFuseResFp8H supports 3-WG BN=192 or 256");
  constexpr int MLP = 2, NG = BN / 32, NC = NG / MLP;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  const uint32_t alphaH2 = pack_h2(p.alpha, p.alpha);
  const bool ok0 = r0 < p.liveM, ok1 = r1 < p.liveM;
  uint64_t aPol = 0;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp));
  const half* gateBase = p.gate + (p.dtOff ? p.dtOff[1] : 0ull);
  half* act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
  half* act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
  const half* gate0 = ok0 ? gateBase + (size_t)dgFuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
  const half* gate1 = ok1 ? gateBase + (size_t)dgFuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
  uint4 pa[MLP], pg[MLP];
  if (ok0) {
#pragma unroll
    for (int k = 0; k < MLP; ++k) {
      pa[k] = dgFuseLdAct(act0 + k * 32, aPol);
      pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
    }
  }
  wgmma_wait<0>();
  if (__builtin_expect((p.forceInf & 0x04u) != 0u && blockIdx.x == 0 && blockIdx.y == 0 && wg == 0 && wiw == 0 && lane == 0, 0)) {
    accH[0] = 0x7c000000u;
  }
  uint32_t yH0[NG * 4];
  uint32_t yH1[NG * 4];
  if constexpr (BN == 256) {
#pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
      const int bh = gg * 8;
      yH0[gg*4+0] = dg90_hmul2(accH[bh+0], alphaH2);
      yH0[gg*4+1] = dg90_hmul2(accH[bh+2], alphaH2);
      yH0[gg*4+2] = dg90_hmul2(accH[bh+4], alphaH2);
      yH0[gg*4+3] = dg90_hmul2(accH[bh+6], alphaH2);
      yH1[gg*4+0] = dg90_hmul2(accH[bh+1], alphaH2);
      yH1[gg*4+1] = dg90_hmul2(accH[bh+3], alphaH2);
      yH1[gg*4+2] = dg90_hmul2(accH[bh+5], alphaH2);
      yH1[gg*4+3] = dg90_hmul2(accH[bh+7], alphaH2);
    }
#pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
      const int bh = gg * 8, g2 = gg + 4;
      yH0[g2*4+0] = dg90_hmul2(acc1H[bh+0], alphaH2);
      yH0[g2*4+1] = dg90_hmul2(acc1H[bh+2], alphaH2);
      yH0[g2*4+2] = dg90_hmul2(acc1H[bh+4], alphaH2);
      yH0[g2*4+3] = dg90_hmul2(acc1H[bh+6], alphaH2);
      yH1[g2*4+0] = dg90_hmul2(acc1H[bh+1], alphaH2);
      yH1[g2*4+1] = dg90_hmul2(acc1H[bh+3], alphaH2);
      yH1[g2*4+2] = dg90_hmul2(acc1H[bh+5], alphaH2);
      yH1[g2*4+3] = dg90_hmul2(acc1H[bh+7], alphaH2);
    }
  } else {
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int bh = gg * 8;
      yH0[gg*4+0] = dg90_hmul2(accH[bh+0], alphaH2);
      yH0[gg*4+1] = dg90_hmul2(accH[bh+2], alphaH2);
      yH0[gg*4+2] = dg90_hmul2(accH[bh+4], alphaH2);
      yH0[gg*4+3] = dg90_hmul2(accH[bh+6], alphaH2);
      yH1[gg*4+0] = dg90_hmul2(accH[bh+1], alphaH2);
      yH1[gg*4+1] = dg90_hmul2(accH[bh+3], alphaH2);
      yH1[gg*4+2] = dg90_hmul2(accH[bh+5], alphaH2);
      yH1[gg*4+3] = dg90_hmul2(accH[bh+7], alphaH2);
    }
  }
  uint32_t ovfBits = 0u;
  if (ok0) {
#pragma unroll
    for (int j = 0; j < NG * 4; ++j) ovfBits |= dg90_exp_carry2(yH0[j]);
  }
  if (ok1) {
#pragma unroll
    for (int j = 0; j < NG * 4; ++j) ovfBits |= dg90_exp_carry2(yH1[j]);
  }
  if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
    if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    if (p.pvDiag) atomicOr(p.pvDiag, 0x04u);
  }
  const __half2 h05 = __float2half2_rn(0.5f), h05_64 = __float2half2_rn(0.5f / 64.f);
  if (ok0) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act0 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + off + k * 32));
        }
      } else if (ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        const int gg = c * MLP + k;
        uint4 a = pa[k], gv = pg[k];
        a.x = dgFuseHfmaU32(yH0[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
        a.y = dgFuseHfmaU32(yH0[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
        a.z = dgFuseHfmaU32(yH0[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
        a.w = dgFuseHfmaU32(yH0[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
        dgFuseStAct(act0 + gg * 32, a, aPol);
      }
      if (c + 1 < NC || ok1) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
  } else if (ok1) {
#pragma unroll
    for (int k = 0; k < MLP; ++k) {
      pa[k] = dgFuseLdAct(act1 + k * 32, aPol);
      pg[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
    }
  }
  if (ok1) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      uint4 na[MLP], ng[MLP];
      if (c + 1 < NC) {
        const int off = (c + 1) * MLP * 32;
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          na[k] = dgFuseLdAct(act1 + off + k * 32, aPol);
          ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + off + k * 32));
        }
      }
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        const int gg = c * MLP + k;
        uint4 a = pa[k], gv = pg[k];
        a.x = dgFuseHfmaU32(yH1[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
        a.y = dgFuseHfmaU32(yH1[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
        a.z = dgFuseHfmaU32(yH1[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
        a.w = dgFuseHfmaU32(yH1[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
        dgFuseStAct(act1 + gg * 32, a, aPol);
      }
      if (c + 1 < NC) {
#pragma unroll
        for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
      }
    }
  }
}
template <int SD>
__device__ __forceinline__ void wgmma_f16h_n96(uint32_t (&d)[24], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23])
      : "l"(da), "l"(db));
  }
}
template <int SD>
__device__ __forceinline__ void wgmma_f16h_n192(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47])
      : "l"(da), "l"(db));
  }
}

__device__ __forceinline__ void wgmma_f16h_part96(uint32_t* d, uint64_t da, uint64_t db) {   // (#1070)
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_f16h_part128(uint32_t* d, uint64_t da, uint64_t db) {   // (#1070)
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "l"(da), "l"(db));
}
template <int SD>
__device__ __forceinline__ void wgmma_f16h_n256(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "l"(da), "l"(db));
  }
}

template <int BN, int SD>
__device__ __forceinline__ void stepFp8(float (&acc)[BN / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 32) {
    wgmma_fp8_n32<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n32<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_fp8_n32<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_fp8_n32<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BN == 64) {
    wgmma_fp8_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n64<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_fp8_n64<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_fp8_n64<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BN == 96) {
    wgmma_fp8_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n96<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_fp8_n96<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_fp8_n96<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BN == 128) {
    wgmma_fp8_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n128<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_fp8_n128<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_fp8_n128<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else {
    wgmma_fp8_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n192<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_fp8_n192<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_fp8_n192<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  }
  wgmma_commit();
}

template <int BM, int SD>
__device__ __forceinline__ void stepF16(float (&acc)[BM / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BM == 48) {
    wgmma_f16_n48<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n48<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n48<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n48<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 64) {
    wgmma_f16_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n64<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n64<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n64<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 96) {
    wgmma_f16_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n96<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n96<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n96<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 104) {
    wgmma_f16_n104<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n104<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n104<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n104<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 152) {
    wgmma_f16_n152<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n152<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n152<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n152<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 128) {
    wgmma_f16_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n128<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n128<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n128<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 136) {
    wgmma_f16_n136<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n136<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n136<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n136<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else if constexpr (BM == 192) {
    wgmma_f16_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n192<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n192<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n192<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  } else {
    wgmma_f16_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n256<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_f16_n256<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_f16_n256<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
  }
  wgmma_commit();
}

// =========================================================================
// Modular device phase 1: FP8 C = X @ W^T (BN=32 or 64, NW=1 or 2, ST=6 or 12)
// =========================================================================
template <int NW, int BN, int ST>
__device__ __forceinline__ void fp8TilePhase(uint8_t* sm, const Fp8P& p, int m0, int n0) {
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = p.K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  float acc[BN / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BN, 0>(acc, sA_u, sB_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BN, 1>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sA + rslot * AB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        tma_load_2d(sB + rslot * BB, &p.tmW, bars + rslot, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  const float alpha = p.alpha;
  const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
  if constexpr (BN == 64) {
    uint8_t* sOut = sm + wg * 8192;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[8], hB[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  } else {
    uint8_t* sOut = sm + wg * 4096;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[4], hB[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 64u + ((gran ^ (uint32_t)((srow >> 1) & 3)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  }
}

// =========================================================================
// Modular device phase 2: FP8 C^T = W @ X^T (BW=64, BM=96/128/192) -> row-major [M, N]
// =========================================================================
template <int BM, int ST, int KFIX = 0>
__device__ __forceinline__ void fp8CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        if constexpr (BM <= 128) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK, &p.tmX, bars + s, s * BK, m0 + H);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<2>();
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 128) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  constexpr int NBLK = (BM + 63) / 64;
  const float alpha = p.alpha;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
    const uint32_t sO_u = smem_u32(sm + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * alpha, acc[4 * (g0 + 1) + 1] * alpha);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * alpha, acc[4 * (g0 + 1) + 3] * alpha);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
    if constexpr (BM == 128) {
      tma_store_2d(&p.tmOut64, sm, n0, m0);
    } else {
#pragma unroll
      for (int rb = 0; rb < NBLK; ++rb) {
        const int rOff = rb * 64;
        const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
        tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sm + rb * 8192, n0, m0 + rOff);
      }
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

// =========================================================================
// Modular device phase 3: FP16 C^T = W @ X^T (BW=64*NW, BM=64..256) -> row-major [M, N]
// =========================================================================
#ifndef DG_LEAD
#define DG_LEAD 1
#endif
template <int NW, int BM, int ST, int KFIX = 0>
__device__ __forceinline__ void f16CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64 * NW, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX / BK) : (p.K / BK);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
    // the weights first - they do not depend on the previous kernel, so a programmatic launch asks for them before its wait
#pragma unroll
    for (int s = 0; s < ST; ++s)
      if (s < nch) { mbar_expect(bars + s, SB); tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0); }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        if constexpr (BM <= 160) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK * 2, &p.tmX, bars + s, s * BK, m0 + H);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t uwg = (NW == 1) ? 0u : (uint32_t)__shfl_sync(~0u, wg, 0);
  const uint32_t sW_u = smem_u32(sW) + uwg * (uint32_t)(64 * BK * 2), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepF16<BM, 0>(acc, sW_u, sX_u);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    // (DG_LEAD: a stage handed back as soon as the chunk before this one retires - three chunks of lead for its refill, not two)
    const int oldCh = ch - (DG_LEAD ? 1 : 2), nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<DG_LEAD ? 1 : 2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 160) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK * 2, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX / BK); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  constexpr int NBLK = (BM + 63) / 64;
  constexpr int WG_OUT_BYTES = NBLK * 8192;
  uint8_t* sOutBase = sm + wg * WG_OUT_BYTES;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
    if constexpr (BM == 128) {
      tma_store_2d(&p.tmOut64, sOutBase, n0 + wg * 64, m0);
    } else {
#pragma unroll
      for (int rb = 0; rb < NBLK; ++rb) {
        const int rOff = rb * 64;
        const int rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
        tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
      }
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}
#endif

template <int NW, int BN, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
fp8TileK(const __grid_constant__ Fp8P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int BM = 64 * NW;
  const int mTiles = (p.M + BM - 1) / BM;
  const int mt = blockIdx.x % mTiles, nt = blockIdx.x / mTiles;
  fp8TilePhase<NW, BN, ST>(sm, p, mt * BM, nt * BN);
#endif
}

template <int BM, int ST, int KFIX = 0>
__global__ void __launch_bounds__(128, 1)
fp8CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  fp8CtPhase<BM, ST, KFIX>(sm, p, blockIdx.x * 64, blockIdx.y * BM);
#endif
}

// 2-WG FP8 C^T = W @ X^T (BW=128, BM=128, BK=128, ST=5/6, 160/192 KB SMEM, CTA_SM=1) with PDL weight preload.
// Gives 6 x 21 = 126 CTAs (exact 1 wave on 132-SM Hopper) for 522-tok outProj and downProj.
template <int ST, int KFIX = 0>
__global__ void __launch_bounds__(256, 1)
fp8Ct2WgK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BW = 128, BM = 128, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK), sX_u = smem_u32(sX);
  float acc[64];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sW + rs * WB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sX + rs * XB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX == 768) {
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) stepCh(ch);
  } else if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();
  __syncthreads();

  uint8_t* sOutBase = sm + wg * (2 * 8192);
  const float alpha = p.alpha;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      const int g0 = rb * 8 + 2 * c2;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
      const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * alpha, acc[4 * (g0 + 1) + 1] * alpha);
      const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * alpha, acc[4 * (g0 + 1) + 3] * alpha);
      const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
      stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
    tma_store_2d(&p.tmOut64, sOutBase, n0 + wg * 64, m0);
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

template <int NW, int BM, int ST, int CTA_SM, int KFIX = 0>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
f16CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  f16CtPhase<NW, BM, ST, KFIX>(sm, p, blockIdx.x * (64 * NW), blockIdx.y * BM);
#endif
}

// 2-WG FP8 X @ W^T (BM=128, BN=128, BK=128, ST=5, 164 KB SMEM, 256 thr) with PERM32 weights -> ZeroY direct uint4 STG.128.
// Eliminates SMEM epilogue, stsm_x4_t, fence.proxy.async, epilogue __syncthreads(), TMA store, and tmOut64 descriptor at 522.
template <int ST, int KFIX = 0>
__global__ void __launch_bounds__(256, 1)
fp8ZeroY2WgK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 128, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_fp8_n128<SD>(acc, dA,        dB);
    wgmma_fp8_n128<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_fp8_n128<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_fp8_n128<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX == 768) {
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) stepCh(ch);
  } else if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const float alpha = p.alpha;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const int b = gg * 16;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        const uint32_t w0 = pack_h2(acc[b+o+0]  * alpha, acc[b+o+1]  * alpha);
        const uint32_t w1 = pack_h2(acc[b+o+4]  * alpha, acc[b+o+5]  * alpha);
        const uint32_t w2 = pack_h2(acc[b+o+8]  * alpha, acc[b+o+9]  * alpha);
        const uint32_t w3 = pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha);
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.N + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// 2-WG FP16 X @ W^T (BM=128, BN=128, BK=64, ST=5, 164 KB SMEM, 256 thr) with PERM32 weights -> ZeroY direct uint4 STG.128.
template <int ST, int KFIX = 0>
__global__ void __launch_bounds__(256, 1)
f16ZeroY2WgK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 128, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_f16_n128<SD>(acc, dA,        dB);
    wgmma_f16_n128<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_f16_n128<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_f16_n128<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int b = gg * 16;
        const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
        const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
        const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
        const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// 1-WG FP8 X @ W^T (BM=64, BN=128, BK=128, 128 thr, REG:90 STACK:0, zero __syncthreads() in K-loop) with PERM32 weights
// -> ZeroY direct uint4 STG.128 (eliminates SMEM + stmatrix + TMA store of fp8CtK on 1-wave 261-tok M=1305: 6x21 = 126 CTAs).
template <int ST, int KFIX = 0>
__global__ void __launch_bounds__(128, 1)
fp8ZeroY1WgK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 128, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_fp8_n128<SD>(acc, dA,        dB);
    wgmma_fp8_n128<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_fp8_n128<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_fp8_n128<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX == 768) {
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) stepCh(ch);
  } else if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const float alpha = p.alpha;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const int b = gg * 16;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        const uint32_t w0 = pack_h2(acc[b+o+0]  * alpha, acc[b+o+1]  * alpha);
        const uint32_t w1 = pack_h2(acc[b+o+4]  * alpha, acc[b+o+5]  * alpha);
        const uint32_t w2 = pack_h2(acc[b+o+8]  * alpha, acc[b+o+9]  * alpha);
        const uint32_t w3 = pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha);
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.N + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// 1-WG FP16 X @ W^T (BM=64, BN=128, BK=64, 128 thr, REG:90 STACK:0, zero __syncthreads() in K-loop) with PERM32 weights
// -> ZeroY direct uint4 STG.128 (eliminates SMEM + stmatrix + TMA store of f16CtK on 1-wave 261-tok M=1305: 21x6 = 126 CTAs).
// MT_FAST=true uses (mTiles, nTiles) grid so clusterDim=(1, 2, 1) pairs adjacent nTiles sharing X rows (zero cluster barriers).
template <int ST, int KFIX = 0, bool MT_FAST = false>
__global__ void __launch_bounds__(128, 1)
f16ZeroY1WgK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 128, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)(MT_FAST ? blockIdx.y : blockIdx.x) * BN;
  const int m0 = (int)(MT_FAST ? blockIdx.x : blockIdx.y) * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_f16_n128<SD>(acc, dA,        dB);
    wgmma_f16_n128<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_f16_n128<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_f16_n128<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int b = gg * 16;
        const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
        const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
        const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
        const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// 2-WG FP8 X @ W^T (BM=128, BN=64, BK=128, ST=6, 256 thr, REG:58 STACK:0, zero refills for K=768) with PERM32 weights
// -> ZeroY direct uint4 STG.128. Exact 1 wave at 261-tok M=1305: 11 x 12 = 132 CTAs (mt-fastest), halving cold-W reads vs 21x6.
template <int ST, int KFIX = 0>
__global__ void __launch_bounds__(256, 1)
fp8ZeroY2WgN64K(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 64, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[32];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_fp8_n64<SD>(acc, dA,        dB);
    wgmma_fp8_n64<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_fp8_n64<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_fp8_n64<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX == 768) {
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) stepCh(ch);
  } else if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const float alpha = p.alpha;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int gg = 0; gg < 2; ++gg) {
    const int b = gg * 16;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        const uint32_t w0 = pack_h2(acc[b+o+0]  * alpha, acc[b+o+1]  * alpha);
        const uint32_t w1 = pack_h2(acc[b+o+4]  * alpha, acc[b+o+5]  * alpha);
        const uint32_t w2 = pack_h2(acc[b+o+8]  * alpha, acc[b+o+9]  * alpha);
        const uint32_t w3 = pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha);
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.N + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// Wide-N 2-WG FP16 C = X @ W^T (BM=128, BN=256, BK=64, ST=4, CTA_SM=1, 192 KB SMEM) with PDL weight preload,
// early PDL_TRIGGER() for downstream attention, and ZeroY direct STG.128 epilogue (zero-shuffle when PERM32=true).
template <int ST, int KFIX = 0, bool PERM32 = false, int PRE_W = ST, bool HACC = false, bool FUSE_RES = false>
__global__ void __launch_bounds__(256, 1)
f16Tile256ZeroYK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 256, BK = 64;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int mt = (int)(p.nFast ? blockIdx.y : blockIdx.x), nt = (int)(p.nFast ? blockIdx.x : blockIdx.y);
  const int m0 = mt * BM, n0 = nt * BN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
      }
    }
  }
  __syncthreads();

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  using AccT = std::conditional_t<HACC, uint32_t[64], float[128]>;
  AccT acc;
  auto stepA = [&](auto sdTag, uint32_t a0, uint32_t b0) {
    constexpr int SD = decltype(sdTag)::value;
    if constexpr (HACC) {
      wgmma_fence();
      const uint64_t dA = desc_sw128(a0), dB = desc_sw128(b0);
      wgmma_f16h_n256<SD>(acc, dA, dB);
      wgmma_f16h_n256<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n256<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n256<1> (acc, dA + 6ull, dB + 6ull);
      wgmma_commit();
    } else {
      stepF16<256, SD>(acc, a0, b0);
    }
  };

  mbar_wait(full + 0, 0);
  stepA(std::integral_constant<int, 0>{}, sA_u, sB_u);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    stepA(std::integral_constant<int, 1>{}, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, full + prev, nxtCh * BK, n0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  if constexpr (FUSE_RES && PERM32 && HACC) {
    dgFuseResF16Hacc<256, 4>(acc, p, m0, n0, wg, wiw, lane);
    return;
  }
  wgmma_wait<0>();

  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if constexpr (PERM32) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
        if constexpr (HACC) {
          dgStoreAndCheck<8>(dst, acc, side ? 1 : 0, row, p.liveM);
        } else {
          const int o = side ? 2 : 0;
#pragma unroll
          for (int gg = 0; gg < 8; ++gg) {
            const int b = gg * 16;
            const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
            const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
            const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
            const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
          }
        }
      }
    }
  } else if constexpr (!HACC) {
#pragma unroll
    for (int gg = 0; gg < 8; ++gg) {
      const int b = gg * 16;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
        const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
        const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
        const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
        const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
        const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
        if (row < p.M) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.N + n0 + gg * 32 + tig * 8) = out4;
        }
      }
    }
  }
#endif
}

// Persistent warp-specialized 384-thread (no setmaxnreg, 154-reg static budget -> 0 spills, 192 KB SMEM <= 196 KiB carveout)
// FP16 128x256 ZeroY GEMM for multi-wave (522 tok, 1400 tok) with PDL weight preload, elect.sync producer, and nt-outer tile order.
template <int ST, int KFIX = 0, bool PERM32 = false, bool PP = false, bool HACC = false>
__global__ void __launch_bounds__(384, 1)
f16Tile256WsPersistK(const __grid_constant__ F16N256P p) {
  static_assert(!HACC || (PERM32 && PP), "f16Tile256WsPersistK HACC requires PERM32 && PP");
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 256, BK = 64;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int nTilesN = p.N >> 8;
  const int totalTiles = p.mTiles * nTilesN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg_all == 0) {
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        // nt-outer: Wave 1 reads only ~6 weight columns shared 21-way across SMs (halves cold DRAM B reads vs mt-outer!).
        const bool rmo = p.N == 3072 && p.K == 768; int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;
      if (p.qLast) { const int slot = tile / p.mTiles, ks = slot / (768 / BN); nt = (3 - ks) * (768 / BN) + (slot - ks * (768 / BN)); mt = tile - slot * p.mTiles; }   // (#806: gate, V, K, Q)
         // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          // PRE_W=1: preload 1 W stage before PDL_WAIT (4.1 vs 16.5 MiB burst)
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB + 0 * BB, &p.tmW, full + 0, 0 * BK, n0);
          }
          PDL_WAIT();
          PDL_TRIGGER();
          if (nch > 0) { tma_load_2d(sA + 0 * AB, &p.tmX, full + 0, 0 * BK, m0); ++u; }
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            if (s < nch) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
              tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
              ++u;
            }
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
          }
        }
      }
    }
    return;
  }

  const int wg = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);

  auto storeZeroY = [&](float (&acc)[128], int m0, int n0) {
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
    if constexpr (PERM32) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.M) {
          half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
          for (int gg = 0; gg < 8; ++gg) {
            const int b = gg * 16;
            const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
            const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
            const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
            const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
          }
        }
      }
    } else {
#pragma unroll
    for (int gg = 0; gg < 8; ++gg) {
      const int b = gg * 16;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
        const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
        const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
        const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
        const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
        const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
        if (row < p.M) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.N + n0 + gg * 32 + tig * 8) = out4;
        }
      }
    }
    }
  };

  auto storeZeroYH = [&](const uint32_t (&acc)[64], int m0, int n0) {
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
        dgStoreAndCheck<8>(dst, acc, side ? 1 : 0, row, p.liveM);
      }
    }
  };

  if constexpr (PP && ST >= 4) {
    if ((int)blockIdx.x >= totalTiles) return;
    const int myBar = 1 + wg, nxtBar = 1 + (wg ^ 1);
    auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
    auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
    if (wg == 1) barSync256(myBar);
    int u = 0;
    const int nPairs = nch >> 1;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
      const bool rmo = p.N == 3072 && p.K == 768; int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;
      if (p.qLast) { const int slot = tile / p.mTiles, ks = slot / (768 / BN); nt = (3 - ks) * (768 / BN) + (slot - ks * (768 / BN)); mt = tile - slot * p.mTiles; }   // (#806: gate, V, K, Q)
         // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
      const int m0 = mt * BM, n0 = nt * BN;
      if constexpr (HACC) {
        uint32_t acc[64];
        auto stepH = [&](auto sdTag, uint32_t a0, uint32_t b0) {
          constexpr int SD = decltype(sdTag)::value;
          wgmma_fence();
          const uint64_t dA = desc_sw128(a0), dB = desc_sw128(b0);
          wgmma_f16h_n256<SD>(acc, dA, dB);
          wgmma_f16h_n256<1> (acc, dA + 2ull, dB + 2ull);
          wgmma_f16h_n256<1> (acc, dA + 4ull, dB + 4ull);
          wgmma_f16h_n256<1> (acc, dA + 6ull, dB + 6ull);
          wgmma_commit();
        };
        auto pairBodyH = [&](auto sdTag, const int pr) {
          const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
          mbar_wait(full + s0, p0);
          stepH(sdTag, sA_u + (uint32_t)(s0 * AB), sB_u + (uint32_t)(s0 * BB));
          const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
          mbar_wait(full + s1, p1);
          stepH(std::integral_constant<int, 1>{}, sA_u + (uint32_t)(s1 * AB), sB_u + (uint32_t)(s1 * BB));
          wgmma_wait<1>();
          if (lane == 0) mbar_arrive(empty + s0);
          if (pr + 1 < nPairs) {
            barArr256(nxtBar);
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(empty + s1);
            barSync256(myBar);
          } else {
            if (wg == 0 || hasNext) barArr256(nxtBar);
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(empty + s1);
            storeZeroYH(acc, m0, n0);
            if (hasNext) barSync256(myBar);
          }
        };
        if (nPairs > 0) pairBodyH(std::integral_constant<int, 0>{}, 0);
        for (int pr = 1; pr < nPairs; ++pr) pairBodyH(std::integral_constant<int, 1>{}, pr);
      } else {
      float acc[128];
      // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
      // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
      auto pairBody = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        stepF16<256, decltype(sdTag)::value>(acc, sA_u + (uint32_t)(s0 * AB), sB_u + (uint32_t)(s0 * BB));
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        stepF16<256, 1>(acc, sA_u + (uint32_t)(s1 * AB), sB_u + (uint32_t)(s1 * BB));
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          barSync256(myBar);
        } else {
          if (wg == 0 || hasNext) barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          storeZeroY(acc, m0, n0);
          if (hasNext) barSync256(myBar);
        }
      };
      if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
      }
    }
    return;
  }
  if constexpr (KFIX > 0 && ((KFIX >> 6) % ST == 0) && (((KFIX >> 6) / ST) & 1) == 1) {
    static_assert(ST >= 3, "f16Tile256WsPersistK wgmma_wait<2> requires ST >= 3");
    // Specialized KFIX=768, ST=4 (12 chunks -> phase flips each tile): unroll 4 with wgmma_wait<2> keeping 2-3 groups in flight.
    int phase = 0;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool rmo = p.N == 3072 && p.K == 768; int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;
      if (p.qLast) { const int slot = tile / p.mTiles, ks = slot / (768 / BN); nt = (3 - ks) * (768 / BN) + (slot - ks * (768 / BN)); mt = tile - slot * p.mTiles; }   // (#806: gate, V, K, Q)
         // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
      const int m0 = mt * BM, n0 = nt * BN;
      float acc[128];
      mbar_wait(full + 0, phase);
      stepF16<256, 0>(acc, sA_u, sB_u);
      mbar_wait(full + 1, phase);
      stepF16<256, 1>(acc, sA_u + (uint32_t)AB, sB_u + (uint32_t)BB);
#pragma unroll 4
      for (int ch = 2; ch < (KFIX >> 6); ++ch) {
        const int cur = ch % ST, prev2 = (ch - 2) % ST;
        mbar_wait(full + cur, phase ^ ((ch / ST) & 1));
        stepF16<256, 1>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
        wgmma_wait<2>();
        if (lane == 0) mbar_arrive(empty + prev2);
      }
      wgmma_wait<1>();
      if (lane == 0) mbar_arrive(empty + (ST - 2));
      wgmma_wait<0>();
      if (lane == 0) mbar_arrive(empty + (ST - 1));
      phase ^= 1;
      storeZeroY(acc, m0, n0);
    }
  } else {
    static_assert(ST >= 3, "f16Tile256WsPersistK wgmma_wait<2> requires ST >= 3");
    int u = 0;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool rmo = p.N == 3072 && p.K == 768; int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;
      if (p.qLast) { const int slot = tile / p.mTiles, ks = slot / (768 / BN); nt = (3 - ks) * (768 / BN) + (slot - ks * (768 / BN)); mt = tile - slot * p.mTiles; }   // (#806: gate, V, K, Q)
         // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
      const int m0 = mt * BM, n0 = nt * BN;
      float acc[128];
      {
        const int cur = u % ST;
        mbar_wait(full + cur, (u / ST) & 1);
        stepF16<256, 0>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
        ++u;
      }
      for (int ch = 1; ch < nch; ++ch, ++u) {
        const int cur = u % ST;
        mbar_wait(full + cur, (u / ST) & 1);
        stepF16<256, 1>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
        if (ch >= 2) {
          wgmma_wait<2>();
          if (lane == 0) mbar_arrive(empty + ((u - 2) % ST));
        }
      }
      if (nch >= 2) {
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + ((u - 2) % ST));
      }
      wgmma_wait<0>();
      if (lane == 0) mbar_arrive(empty + ((u - 1) % ST));
      storeZeroY(acc, m0, n0);
    }
  }
#endif
}

inline void makeMap2D(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                      int cols, int rows, size_t rowBytes, int boxC, int boxR,
                      CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "dgemm90: cuTensorMapEncodeTiled err %d (box %dx%d)\n", (int)r, boxC, boxR); lfExit(1); }
}

inline int stageMask() {
  static const int m = [] {
    if (!hopperKernels()) return 0;
    if (const char* e = getenv("AF3_DGEMM90"); e && !atoi(e)) return 0;
    if (const char* e = getenv("AF3_DGEMM90_MASK")) return atoi(e);
    return 15;
  }();
  return m;
}

template <int NW, int BN, int ST, int CTA_SM>
inline void launchFp8Tile(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8TileK<NW, BN, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  Fp8P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BN);
  makeMap2D(&p.tmOut, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, BN, 64,
            BN == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
  p.M = M; p.K = K; p.alpha = alpha;
  const unsigned grid = (unsigned)(((M + BM - 1) / BM) * (N / BN));
  fp8TileK<NW, BN, ST, CTA_SM><<<grid, 128 * NW, smem, STREAM>>>(p);
}

template <int BM, int ST, int KFIX = 0>
inline void launchFp8Ct(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 64, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8CtK<BM, ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int boxX = (BM <= 128) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, boxX);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, BM == 128 ? 128 : 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(fp8CtK<BM, ST, KFIX>, gr, dim3(128), smem, p);
  else fp8CtK<BM, ST, KFIX><<<gr, 128, smem, STREAM>>>(p);
}

template <int ST, int KFIX = 0>
inline void launchFp8Ct2Wg(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 128, BM = 128, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8Ct2WgK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 128);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(fp8Ct2WgK<ST, KFIX>, gr, dim3(256), smem, p);
  else fp8Ct2WgK<ST, KFIX><<<gr, 256, smem, STREAM>>>(p);
}

template <int NW, int BM, int ST, int CTA_SM, int KFIX = 0>
inline void launchF16Ct(const half* x, const half* wKMajor, half* out, int M, int N, int K) {
  constexpr int BW = 64 * NW, BK = 64;
  constexpr int smem = ST * (BW + BM) * BK * 2 + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16CtK<NW, BM, ST, CTA_SM, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int boxX = (BM <= 160) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, boxX);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, BM == 128 ? 128 : 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  pdlLaunch(f16CtK<NW, BM, ST, CTA_SM, KFIX>, gr, dim3(128 * NW), smem, p);
}

// Output-channel 32-row permutation (j*8 + 2*q + b -> 8*q + 2*j + b): K-order exact, lets each lane
// emit 8 contiguous output halves directly via uint4 STG.128 with zero shuffles in f16Tile256* kernels.
__global__ void kMajorPerm32K(const half* __restrict__ w, half* __restrict__ t, int K, int N, int rnd = 0) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (unsigned)K * (unsigned)N) return;
  const unsigned row = e / (unsigned)K, k = e - row * (unsigned)K;
  const unsigned r32 = row & 31u;
  const unsigned src = (row & ~31u) | (((r32 & 6u) << 2) | ((r32 >> 3) << 1) | (r32 & 1u));
  t[e] = wRoundH(w[(size_t)k * N + src], rnd);
}
inline bool perm32On() {
  static const bool on = !(getenv("AF3_PERM32") && !atoi(getenv("AF3_PERM32")));
  return on;
}
inline bool dgHaccEligible(int M, int N = 0) {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  static const bool on = !(getenv("AF3_DG_HACC") && !atoi(getenv("AF3_DG_HACC")));
  static const bool shortQkv = !(getenv("AF3_DG_HACC_QKV_SHORT") && !atoi(getenv("AF3_DG_HACC_QKV_SHORT")));
  const int minM = (shortQkv && N == 3072) ? 1000 : 2500;
  return on && hopperKernels() && M >= minM && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  (void)M; (void)N;
  return false;
#endif
}
inline bool dgHaccShortN96Eligible(int M, int N = 0) {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  static const bool on = !(getenv("AF3_DG_HACC") && !atoi(getenv("AF3_DG_HACC")));
  static const bool shortOut = !(getenv("AF3_DG_HACC_SHORT") && !atoi(getenv("AF3_DG_HACC_SHORT")));
  return on && shortOut && N == 768 && M >= 1000 && hopperKernels() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  (void)M; (void)N;
  return false;
#endif
}
inline bool dgHaccShortN96On(int M, int N = 0) {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (!dgHaccShortN96Eligible(M, N)) return false;
  fl90::PV_HACC_USED = true;
  return true;
#else
  (void)M; (void)N;
  return false;
#endif
}
inline bool dgHaccShort512On(int M, int N) {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  static const bool on = !(getenv("AF3_DG_HACC") && !atoi(getenv("AF3_DG_HACC")));
  static const bool shortOut = !(getenv("AF3_DG_HACC_SHORT") && !atoi(getenv("AF3_DG_HACC_SHORT")));
  static const bool short512 = getenv("AF3_SHORT_HACC") && atoi(getenv("AF3_SHORT_HACC")) != 0;
  if (!(on && shortOut && short512 && (N == 768 || N == 3072) && M <= 528 && hopperKernels() && lfmath::allowApprox2() &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD))
    return false;
  fl90::PV_HACC_USED = true;
  return true;
#else
  (void)M; (void)N;
  return false;
#endif
}
inline bool dgHaccOn(int M, int N = 0) {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (!dgHaccEligible(M, N)) return false;
  fl90::PV_HACC_USED = true;
  return true;
#else
  (void)M; (void)N;
  return false;
#endif
}
inline const half* kMajorPerm32(const half* w, int K, int N, int rnd = 0) {   // (rnd: wRound16's t, part of the key)
  if (const int r2 = wRoundPrimeLate(rnd)) (void)kMajorPerm32(w, K, N, r2);
  static LF_TLS std::map<std::pair<const half*, int>, half*> made;
  static LF_TLS std::vector<half*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS cudaStream_t side = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : slabs) CK(cudaFreeAsync(p, STREAM)); slabs.clear(); slabUsed = slabSize = 0; made.clear(); });
    hooked = true;
  }
  auto it = made.find({ w, rnd });
  if (it != made.end()) return it->second;
  PackStreamScope ps;
  const size_t need = ((size_t)K * N + 127) / 128 * 128;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl; slabSize = std::max(need, (size_t)1 << 20);
    CK(cudaMalloc(&sl, slabSize * 2)); slabs.push_back(sl); slabUsed = 0;
  }
  half* d = slabs.back() + slabUsed; slabUsed += need;
  const unsigned blocksN = (unsigned)(((size_t)K * N + 255) / 256);
  packMark();
  kMajorPerm32K<<<blocksN, 256, 0, ps.st>>>(w, d, K, N, rnd);
  made[{ w, rnd }] = d;
  return d;
}

template <int ST, int KFIX = 0>
inline void launchF16Tile256(const half* x, const half* wKMajor, half* out, int M, int N, int K, bool perm32 = false, int liveM = -1) {
  constexpr int BM = 128, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  const bool nf = zyNFastOn() && N == 768 && M > N && ((N / BN) & 1);
  p.nFast = nf ? 1 : 0;
  const dim3 grid = nf ? dim3((unsigned)(N / BN), (unsigned)p.mTiles) : dim3((unsigned)p.mTiles, (unsigned)(N / BN));
  if (perm32) {
    // (after Astra dfe95c76: preloading 1 W stage instead of all 4 before PDL_WAIT trims initial burst 16.5 -> 4.1 MiB -> -2.4 ms 16b / -1.85 ms 8b diff)
    static const int preW = getenv("AF3_PREW_N") ? atoi(getenv("AF3_PREW_N")) : 1;
    if constexpr (ST == 4) {
      if (preW == 1) {
        if (dgHaccOn(M, N)) {
          static LF_TLS bool a1H = false;
          if (!a1H) { CK(cudaFuncSetAttribute(f16Tile256ZeroYK<ST, KFIX, true, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1H = true; }
          pdlLaunch(f16Tile256ZeroYK<ST, KFIX, true, 1, true>, grid, dim3(256), smem, p);
          return;
        }
        static LF_TLS bool a1 = false;
        if (!a1) { CK(cudaFuncSetAttribute(f16Tile256ZeroYK<ST, KFIX, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
        pdlLaunch(f16Tile256ZeroYK<ST, KFIX, true, 1>, grid, dim3(256), smem, p);
        return;
      } else if (preW == 2) {
        static LF_TLS bool a2 = false;
        if (!a2) { CK(cudaFuncSetAttribute(f16Tile256ZeroYK<ST, KFIX, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a2 = true; }
        pdlLaunch(f16Tile256ZeroYK<ST, KFIX, true, 2>, grid, dim3(256), smem, p);
        return;
      }
    }
    static LF_TLS bool attrP = false;
    if (!attrP) { CK(cudaFuncSetAttribute(f16Tile256ZeroYK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrP = true; }
    pdlLaunch(f16Tile256ZeroYK<ST, KFIX, true>, grid, dim3(256), smem, p);
  } else {
    static LF_TLS bool attrSet = false;
    if (!attrSet) { CK(cudaFuncSetAttribute(f16Tile256ZeroYK<ST, KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSet = true; }
    pdlLaunch(f16Tile256ZeroYK<ST, KFIX, false>, grid, dim3(256), smem, p);
  }
}

template <int ST, int KFIX = 0>
inline void launchF16Tile256FuseRes(const half* x, const half* wKMajor, half* out, int M, int N, int K, const FuseResP& fr) {
  constexpr int BM = 128, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  using KFn = decltype(&f16Tile256ZeroYK<ST, KFIX, true, 1, true, true>);
  KFn fn = f16Tile256ZeroYK<ST, KFIX, true, 1, true, true>;
  static LF_TLS bool a1H = false;
  if (!a1H) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1H = true; }
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = fr.liveM;
  p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff; p.ldg = fr.ldg; p.period = fr.period; p.aProp = fr.aProp;
  const bool nf = zyNFastOn() && N == 768 && M > N && ((N / BN) & 1);
  p.nFast = nf ? 1 : 0;
  pdlLaunch(fn, nf ? dim3((unsigned)(N / BN), (unsigned)p.mTiles) : dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(256), smem, p);
}

// #854: 4-round uniform-work strict Q-last persistent FP16 QKVG (132 SMs: M in 6721..7040 = L=1345..1408 at 5 samples,
// N=3072, K=768). At 1383..1408 replaces 5x128 (660 tiles) with 4 rounds of 132 tiles (528 tiles: 2x192 + 2x128 = 640 rows/CTA;
// 1345..1382 elides trailing empty 128 tiles) in strict
// G -> V -> K -> Q order (Group A b<66: G192, V192, K128, Q128; Group B b>=66: G128, V128, K192, Q192), giving 44x W L2 reuse
// per round, 2x X reuse (G->V, K->Q), and 100% of Q written strictly last (preserving #806 L2 hit win for tok90_5s3q).
// Zero-lambda unified 2-phase loop (0 stack / 0 CALL / 0 LDL / 0 STL at -O1 split), 100% bit-exact to f16Tile256WsPersistK.
// Opt-out AF3_QKV16_1400=0.
struct QkvStrip16P {
  CUtensorMap tmX96, tmX64, tmW;
  half* out;
  int M, N, K, liveM;
};
struct QkvStrip16Qg8P {
  CUtensorMap tmX96, tmX64, tmW;
  half* out;
  int M, N, K, liveM;
  uint8_t* q8;
  uint8_t* g8;
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD>
__device__ __forceinline__ void qkvStripIssueH(uint32_t (&acc)[64], uint32_t sA_u, uint32_t sB_u, int s) {
  constexpr int AB = 192 * 64 * 2, BB = 256 * 64 * 2;
  const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB));
  const uint64_t db = desc_sw128(sB_u + (uint32_t)(s * BB));
  wgmma_fence();
  wgmma_f16h_n256<SD>(acc, da,        db);
  wgmma_f16h_n256<1> (acc, da + 2ull, db + 2ull);
  wgmma_f16h_n256<1> (acc, da + 4ull, db + 4ull);
  wgmma_f16h_n256<1> (acc, da + 6ull, db + 6ull);
  wgmma_commit();
}
template <bool QG8 = false, typename P>
__device__ __forceinline__ void qkvStripStoreH(const P& p, const uint32_t (&acc)[64],
                                               int m0, int n0, int ph, int ti, int cw, int wiw, int g, int tig) {
  const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
  const bool isG = (ph == 0 && ti == 0);
  const bool isQ = (ph == 1 && ti == 1);
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.M) {
      if constexpr (QG8) {
        if (isG) {
          dgStoreQg8AndCheck<8, true>(p.g8 + (size_t)row * 768 + (n0 - 2304) + tig * 8, acc, o, row, p.liveM);
          continue;
        }
        if (isQ) {
          dgStoreQg8AndCheck<8, false>(p.q8 + (size_t)row * 768 + n0 + tig * 8, acc, o, row, p.liveM);
          continue;
        }
      }
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      dgStoreAndCheck<8>(dst, acc, o, row, p.liveM, isG ? 0u : ((uint32_t)p.K >> 16), n0 >= 1536 && n0 < 2304);   // (#1131/#1179)
    }
  }
}
__device__ __forceinline__ void qkvBarSync256(int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ void qkvBarArr256(int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); }
#endif
template <int ST, int KFIX = 768, bool QG8 = false>
__global__ void __launch_bounds__(512, 1)
f16TileStrip192_128WsPersistK(const __grid_constant__ std::conditional_t<QG8, QkvStrip16Qg8P, QkvStrip16P> p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int AB = BM * BK * 2, AB128 = 128 * BK * 2, BB = BN * BK * 2;
  constexpr int SB192 = AB + BB, SB128 = AB128 + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB192);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int b = (int)blockIdx.x;
  const bool grpA = (b < 66);
  const int bi = grpA ? b : (b - 66);
  const int col3 = bi / 22, sl = bi - col3 * 22;
  const int m192 = sl * 192, m128 = 4224 + sl * 128;
  const int nG = (11 - col3) * BN, nV = (8 - col3) * BN, nK = (5 - col3) * BN, nQ = (2 - col3) * BN;
  const bool has128 = (m128 < p.M);

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tmX96), "l"(&p.tmX64), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg_all == 0) {
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      const int nT = has128 ? 4 : 2;
#pragma unroll 1
      for (int ti = 0; ti < nT; ++ti) {
        const bool is192 = grpA ? (ti < 2) : (!has128 || ti >= 2);
        const int m0 = is192 ? m192 : m128;
        const int n0 = has128 ? ((ti == 0) ? nG : (ti == 1) ? nV : (ti == 2) ? nK : nQ)
                              : (grpA ? (ti == 0 ? nG : nV) : (ti == 0 ? nK : nQ));
        const int sb = is192 ? SB192 : SB128;
        if (ti == 0) {
          mbar_expect(full + 0, sb);
          tma_load_2d(sB,                &p.tmW, full + 0, 0, n0);
          tma_load_2d(sB + 128 * BK * 2, &p.tmW, full + 0, 0, n0 + 128);
          PDL_WAIT();
          PDL_TRIGGER();
          if (is192) {
            tma_load_2d(sA,               &p.tmX96, full + 0, 0, m0);
            tma_load_2d(sA + 96 * BK * 2, &p.tmX96, full + 0, 0, m0 + 96);
          } else {
            tma_load_2d(sA,               &p.tmX64, full + 0, 0, m0);
            tma_load_2d(sA + 64 * BK * 2, &p.tmX64, full + 0, 0, m0 + 64);
          }
          ++u;
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            mbar_expect(full + s, sb);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
            if (is192) {
              tma_load_2d(sA + s * AB,               &p.tmX96, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX96, full + s, s * BK, m0 + 96);
            } else {
              tma_load_2d(sA + s * AB,               &p.tmX64, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 64 * BK * 2, &p.tmX64, full + s, s * BK, m0 + 64);
            }
            ++u;
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            if (is192) {
              tma_load_2d(sA + s * AB,               &p.tmX96, full + s, ch * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX96, full + s, ch * BK, m0 + 96);
            } else {
              tma_load_2d(sA + s * AB,               &p.tmX64, full + s, ch * BK, m0);
              tma_load_2d(sA + s * AB + 64 * BK * 2, &p.tmX64, full + s, ch * BK, m0 + 64);
            }
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            if (is192) {
              tma_load_2d(sA + s * AB,               &p.tmX96, full + s, ch * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX96, full + s, ch * BK, m0 + 96);
            } else {
              tma_load_2d(sA + s * AB,               &p.tmX64, full + s, ch * BK, m0);
              tma_load_2d(sA + s * AB + 64 * BK * 2, &p.tmX64, full + s, ch * BK, m0 + 64);
            }
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        }
      }
    }
    return;
  }

  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);

  const int myBar = 1 + cw, nxtBar3 = 1 + (cw == 2 ? 0 : cw + 1);
  const int nxtBar2 = (cw == 0) ? 2 : 1;
  if (cw != 0) qkvBarSync256(myBar);
  int u = 0;
  const int nPairs = nch >> 1;
  uint32_t accH[64];

#pragma unroll 1
  for (int ph = 0; ph < 2; ++ph) {
    const bool do192 = (ph == 0) ? grpA : !grpA;
    const int nA = (ph == 0) ? nG : nK;
    const int nB = (ph == 0) ? nV : nQ;
    if (do192) {
#pragma unroll 1
      for (int ti = 0; ti < 2; ++ti) {
        const int nCol = ti ? nB : nA;
        const bool hasNext = (ti == 0) ? true : (grpA && has128);
        const bool waitCw2 = (ti == 0);
        {
          const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
          mbar_wait(full + s0, p0);
          qkvStripIssueH<0>(accH, sA_u, sB_u, s0);
          const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
          mbar_wait(full + s1, p1);
          qkvStripIssueH<1>(accH, sA_u, sB_u, s1);
          wgmma_wait<1>();
          if (lane == 0) mbar_arrive(empty + s0);
          qkvBarArr256(nxtBar3);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          qkvBarSync256(myBar);
        }
#pragma unroll 1
        for (int pr = 1; pr < nPairs; ++pr) {
          const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
          mbar_wait(full + s0, p0);
          qkvStripIssueH<1>(accH, sA_u, sB_u, s0);
          const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
          mbar_wait(full + s1, p1);
          qkvStripIssueH<1>(accH, sA_u, sB_u, s1);
          wgmma_wait<1>();
          if (lane == 0) mbar_arrive(empty + s0);
          if (pr + 1 < nPairs) {
            qkvBarArr256(nxtBar3);
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(empty + s1);
            qkvBarSync256(myBar);
          } else {
            if (cw < 2 || hasNext) qkvBarArr256(nxtBar3);
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(empty + s1);
            qkvStripStoreH<QG8>(p, accH, m192, nCol, ph, ti, cw, wiw, g, tig);
            if (hasNext && (waitCw2 || cw < 2)) qkvBarSync256(myBar);
          }
        }
      }
    } else if (has128) {
      if (cw == 2) {
        if (grpA) return;
        u += 2 * nch;
      } else {
#pragma unroll 1
        for (int ti = 0; ti < 2; ++ti) {
          const int nCol = ti ? nB : nA;
          const bool hasNext = (ti == 0) ? true : !grpA;
          {
            const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
            mbar_wait(full + s0, p0);
            qkvStripIssueH<0>(accH, sA_u, sB_u, s0);
            const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
            mbar_wait(full + s1, p1);
            qkvStripIssueH<1>(accH, sA_u, sB_u, s1);
            wgmma_wait<1>();
            if (lane == 0) { if (cw == 0) mbar_arrive_cnt(empty + s0, 2); else mbar_arrive(empty + s0); }
            qkvBarArr256(nxtBar2);
            wgmma_wait<0>();
            if (lane == 0) { if (cw == 0) mbar_arrive_cnt(empty + s1, 2); else mbar_arrive(empty + s1); }
            qkvBarSync256(myBar);
          }
#pragma unroll 1
          for (int pr = 1; pr < nPairs; ++pr) {
            const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
            mbar_wait(full + s0, p0);
            qkvStripIssueH<1>(accH, sA_u, sB_u, s0);
            const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
            mbar_wait(full + s1, p1);
            qkvStripIssueH<1>(accH, sA_u, sB_u, s1);
            wgmma_wait<1>();
            if (lane == 0) { if (cw == 0) mbar_arrive_cnt(empty + s0, 2); else mbar_arrive(empty + s0); }
            if (pr + 1 < nPairs) {
              qkvBarArr256(nxtBar2);
              wgmma_wait<0>();
              if (lane == 0) { if (cw == 0) mbar_arrive_cnt(empty + s1, 2); else mbar_arrive(empty + s1); }
              qkvBarSync256(myBar);
            } else {
              if (cw == 0 || hasNext) qkvBarArr256(nxtBar2);
              wgmma_wait<0>();
              if (lane == 0) { if (cw == 0) mbar_arrive_cnt(empty + s1, 2); else mbar_arrive(empty + s1); }
              qkvStripStoreH<QG8>(p, accH, m128, nCol, ph, ti, cw, wiw, g, tig);
              if (hasNext) qkvBarSync256(myBar);
            }
          }
        }
      }
    }
  }
#endif
}

template <int ST, int KFIX = 0>
inline void launchF16Tile256Persist(const half* x, const half* wKMajor, half* out, int M, int N, int K, bool perm32 = false, int liveM = -1, uint8_t* q8 = nullptr, uint8_t* g8 = nullptr, bool* didQg8 = nullptr) {
  constexpr int BM = 128, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  // (#806, fable; the question was ChatGPT's) The token attention asks for ALL of Q at launch and then reads K / V a key tile at
  // a time. Row-major order (#475) leaves the last sample's rows of all four kinds as the newest lines in L2; with the tiles
  // in column order gate, V, K, Q the last rounds write Q and K. At 1,400 tokens (five rounds on 132 SMs) the attention
  // launch then reads 95.8 MB from DRAM, not 100.1 (natural-state ncu), and takes 88.5 us, not 90.0: 16a2 diffusion -8.7 / -9.4 /
  // -7.3 ms (-0.6 %) in three GH200 screens; Q written in the middle rounds is +4..+6 ms. Level or worse at 600-1,200, where
  // other forms run: those keep their order. Same tiles, same arithmetic, same bytes. AF3_QKVG16_QLAST=0: row-major as before.
  static const bool qLastEnv = !(getenv("AF3_QKVG16_QLAST") && !atoi(getenv("AF3_QKVG16_QLAST")));
  p.qLast = (qLastEnv && N == 3072 && K == 768 && M >= 5 * 1344 && M <= 5 * 1408) ? 1 : 0;
  const int total = p.mTiles * (N / BN);
  static const bool f16Pp = !(getenv("AF3_F16_PP") && !atoi(getenv("AF3_F16_PP")));
  static const bool p256Hacc = !(getenv("AF3_F16_P256_HACC") && !atoi(getenv("AF3_F16_P256_HACC")));
  static const bool qkv1400Strip = !(getenv("AF3_QKV16_1400") && !atoi(getenv("AF3_QKV16_1400")));
  if constexpr (ST == 4 && KFIX == 768) {
    if (qkv1400Strip && p256Hacc && f16Pp && qLastEnv && sms >= 132 && perm32 && N == 3072 && K == 768 && M > 6720 && M <= 7040 && dgHaccOn(M, N)) {
      constexpr int smem3 = 4 * (192 * BK * 2 + 256 * BK * 2) + 128;
      static_assert(smem3 <= 232448, "f16TileStrip192_128WsPersistK smem");
      QkvStrip16P ps{};
      makeMap2D(&ps.tmX96, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x,       K, M, (size_t)K * 2, BK, 96);
      makeMap2D(&ps.tmX64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x,       K, M, (size_t)K * 2, BK, 64);
      makeMap2D(&ps.tmW,   CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, 128);
      ps.out = out; ps.M = M; ps.N = N; ps.K = K | (dTrim16(2) << 16); ps.liveM = p.liveM;
      if (q8 && g8) {
        QkvStrip16Qg8P psq{};
        psq.tmX96 = ps.tmX96; psq.tmX64 = ps.tmX64; psq.tmW = ps.tmW;
        psq.out = ps.out; psq.M = ps.M; psq.N = ps.N; psq.K = ps.K; psq.liveM = ps.liveM;
        psq.q8 = q8; psq.g8 = g8;
        static LF_TLS bool asQg = false;
        if (!asQg) { CK(cudaFuncSetAttribute(f16TileStrip192_128WsPersistK<4, 768, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); asQg = true; }
        pdlLaunch(f16TileStrip192_128WsPersistK<4, 768, true>, dim3(132), dim3(512), smem3, psq);
        if (didQg8) *didQg8 = true;
        return;
      }
      static LF_TLS bool as = false;
      if (!as) { CK(cudaFuncSetAttribute(f16TileStrip192_128WsPersistK<4, 768>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); as = true; }
      pdlLaunch(f16TileStrip192_128WsPersistK<4, 768>, dim3(132), dim3(512), smem3, ps);
      return;
    }
  }
  auto goWs = [&](auto permTag, auto ppTag) {
    constexpr bool PM = decltype(permTag)::value, PP = decltype(ppTag)::value;
    if constexpr (PM && PP && ST >= 4) {
      if (p256Hacc && dgHaccOn(M, N)) {
        static LF_TLS bool attrH = false;
        if (!attrH) { CK(cudaFuncSetAttribute(f16Tile256WsPersistK<ST, KFIX, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
        pdlLaunch(f16Tile256WsPersistK<ST, KFIX, true, true, true>, dim3((unsigned)std::min(total, sms)), dim3(384), smem, p);
        return;
      }
    }
    static LF_TLS bool attrSet = false;
    if (!attrSet) { CK(cudaFuncSetAttribute(f16Tile256WsPersistK<ST, KFIX, PM, PP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSet = true; }
    pdlLaunch(f16Tile256WsPersistK<ST, KFIX, PM, PP>, dim3((unsigned)std::min(total, sms)), dim3(384), smem, p);
  };
  if (f16Pp && ST >= 4 && ((K >> 6) & 1) == 0) {
    if (perm32) goWs(std::true_type{}, std::true_type{});
    else        goWs(std::false_type{}, std::true_type{});
  } else {
    if (perm32) goWs(std::true_type{}, std::false_type{});
    else        goWs(std::false_type{}, std::false_type{});
  }
}

inline int smCount() {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return sms;
}
inline bool useBm128() {
  static const bool on = getenv("AF3_BM128") ? (atoi(getenv("AF3_BM128")) != 0) : (smCount() >= 132);
  return on;
}
inline bool use522Ct(int M) {
  static const bool on = !(getenv("AF3_522_CT") && !atoi(getenv("AF3_522_CT")));
  return on && M > 1536 && ((M + 127) / 128) * 6 <= smCount();
}
// (#831 Part A: close the 8-bit Out/Down dead gap at M in 1,409..1,536 = 282..307 tokens x 5, where
//  useZy261 stops at 1408 and use522Ct starts at 1537. 128x96 (96 CTAs) beats fp8CtK<192,6> by -1.6..-2.5%
//  diffusion (Fable y960, md5 equal in every arm; f32 sums). AF3_522_LO8=0 off; AF3_522_CT=0 also off.)
inline bool use522Ct8(int M) {
  static const bool on522 = !(getenv("AF3_522_CT") && !atoi(getenv("AF3_522_CT")));
  static const bool lo8 = !(getenv("AF3_522_LO8") && !atoi(getenv("AF3_522_LO8")));
  return use522Ct(M) || (on522 && lo8 && M > 1408 && M <= 1536 && ((M + 127) / 128) * 6 <= smCount());
}
inline bool zy522On();
inline bool zy2N96On() {
  static const bool on = !(getenv("AF3_ZY2_N96") && !atoi(getenv("AF3_ZY2_N96")));
  return on;
}
// (#831 Part B: close the 16a2 Out/Down dead gap at M in 1,409..1,536 = 282..307 tokens x 5, where
//  useZy261 stops at 1408 and use522Ct starts at 1537. Isolated to the 4 F16 ZeroY sites; strictly
//  requires level-2 16a2 + HACC short N96 eligible (preserving PV_HACC_HOLD/retry) + 128x96 1-wave
//  (96 <= smCount(), never falling back to 72-CTA 128x128). AF3_522_LO16=0 off; AF3_522_CT=0 also off.)
inline bool use522Ct16(int M) {
  if (use522Ct(M)) return true;
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  static const bool on522 = !(getenv("AF3_522_CT") && !atoi(getenv("AF3_522_CT")));
  static const bool lo16 = !(getenv("AF3_522_LO16") && !atoi(getenv("AF3_522_LO16")));
  return on522 && lo16 && M > 1408 && M <= 1536 && zy2N96On() && ((M + 127) / 128) * 8 <= smCount()
         && lfmath::allowApprox2() && dgHaccShortN96Eligible(M, 768);
#else
  return false;
#endif
}
inline bool useCt400(int M) {
  static const bool on = !(getenv("AF3_CT400") && !atoi(getenv("AF3_CT400")));
  // Transposed BM=96, BW=128 (21 x 6 = 126 CTAs at M=2000, 1 wave through M=2112 on 132 SMs): -5.3% outProj, -9.9% downProj bit-exact vs 96-CTA ZY2WG.
  if (!on || M <= 1536 || ((M + 95) / 96) * 6 > smCount()) return false;
  // When 1-wave 128x96 HACC ZeroY fits (<=2048 on 132 SMs) and ZeroY path is enabled, it beats FP32 f16CtK (-7.1 ms diffusion at L=400).
  // Keep f16CtK when HACC is off/held, AF3_DG_HACC_SHORT=0, AF3_ZY2_N96=0, AF3_PERM32=0, AF3_ZY522=0, AF3_522_CT=0, or M in (2048, 2112].
  if (zy522On() && use522Ct(M) && zy2N96On() && ((M + 127) / 128) * 8 <= smCount() && dgHaccShortN96Eligible(M, 768)) return false;
  return true;
}

template <int ST, int KFIX = 0>
inline void launchFp8ZeroY2Wg(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 128, BN = 128, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8ZeroY2WgK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BN), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(fp8ZeroY2WgK<ST, KFIX>, gr, dim3(256), smem, p);
  else fp8ZeroY2WgK<ST, KFIX><<<gr, 256, smem, STREAM>>>(p);
}

template <int ST, int KFIX = 0>
inline void launchF16ZeroY2Wg(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16ZeroY2WgK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  dim3 gr((unsigned)(N / BN), (unsigned)((M + BM - 1) / BM));
  pdlLaunch(f16ZeroY2WgK<ST, KFIX>, gr, dim3(256), smem, p);
}

template <typename K, typename... A>
inline void pdlLaunchCl2D(K k, dim3 grid, dim3 cl, dim3 block, size_t smem, A&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = STREAM;
  cudaLaunchAttribute at[2]{};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl.x; at[0].val.clusterDim.y = cl.y; at[0].val.clusterDim.z = cl.z;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdlNow() ? 2 : 1;
  CK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

template <int ST, int KFIX = 0>
inline void launchFp8ZeroY1Wg(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 64, BN = 128, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8ZeroY1WgK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BN), (unsigned)((M + BM - 1) / BM));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  static const bool down8Cl2 = !(getenv("AF3_DOWN8_CL2") && !atoi(getenv("AF3_DOWN8_CL2")));
  if constexpr (KFIX == 1536) {
    if (down8Cl2 && pdl8 && (gr.x & 1u) == 0u) {
      pdlLaunchCl2D(fp8ZeroY1WgK<ST, KFIX>, gr, dim3(2, 1, 1), dim3(128), smem, p);
      return;
    }
  }
  if (pdl8) pdlLaunch(fp8ZeroY1WgK<ST, KFIX>, gr, dim3(128), smem, p);
  else fp8ZeroY1WgK<ST, KFIX><<<gr, 128, smem, STREAM>>>(p);
}

template <int ST, int KFIX = 0>
inline void launchFp8ZeroY2WgN64(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 128, BN = 64, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8ZeroY2WgN64K<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(fp8ZeroY2WgN64K<ST, KFIX>, gr, dim3(256), smem, p);
  else fp8ZeroY2WgN64K<ST, KFIX><<<gr, 256, smem, STREAM>>>(p);
}

template <int ST, int KFIX = 0>
inline void launchF16ZeroY1Wg(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K) {
  constexpr int BM = 64, BN = 128, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  const int nTiles = N / BN, mTiles = (M + BM - 1) / BM;
  static const bool out16Cl2 = !(getenv("AF3_OUT16_CL2") && !atoi(getenv("AF3_OUT16_CL2")));
  static const bool down16Cl2 = !(getenv("AF3_DOWN16_CL2") && !atoi(getenv("AF3_DOWN16_CL2")));
  if constexpr (KFIX == 768 || KFIX == 1536) {
    const bool useCl2 = (KFIX == 768) ? out16Cl2 : down16Cl2;
    if (useCl2 && (nTiles & 1) == 0) {
      static LF_TLS bool attrCl = false;
      if (!attrCl) {
        CK(cudaFuncSetAttribute(f16ZeroY1WgK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attrCl = true;
      }
      pdlLaunchCl2D(f16ZeroY1WgK<ST, KFIX, true>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(128), smem, p);
      return;
    }
  }
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16ZeroY1WgK<ST, KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  dim3 gr((unsigned)nTiles, (unsigned)mTiles);
  pdlLaunch(f16ZeroY1WgK<ST, KFIX, false>, gr, dim3(128), smem, p);
}

// 3-WG FP16 X @ W^T (BM=192, BN=96, BK=64, ST=6, 384 thr, 221 KiB SMEM) with PERM32 weights + ZeroY direct STG.128 + PDL.
// Exact 1 wave (128 CTAs) at L=600 (M=3008) and exact 2 waves (256 CTAs) at L=1200 (M=6000) for N=768 OUT & DOWN!
template <int ST, int KFIX = 0, bool HACC = false>
__global__ void __launch_bounds__(384, 1)
f16ZeroY192x96K(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 96, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
    }
  }
  __syncthreads();
  if (tid == 32) {
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        tma_load_2d(sA + s * AB,               &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, bars + s, s * BK, m0 + 96);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[HACC ? 1 : 48];
  uint32_t accH[HACC ? 24 : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n96<SD>(accH, dA,        dB);
      wgmma_f16h_n96<1> (accH, dA + 2ull, dB + 2ull);
      wgmma_f16h_n96<1> (accH, dA + 4ull, dB + 4ull);
      wgmma_f16h_n96<1> (accH, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n96<SD>(acc, dA,        dB);
      wgmma_f16_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n96<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,               &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB,               &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 96 * BK * 2, &p.tmX, bars + rs, nxtCh * BK, m0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<3>(dst, accH, side, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 3; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

template <int ST, int KFIX = 0>
inline void launchF16ZeroY192x96(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 192, BN = 96, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16ZeroY192x96K smem");
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  dim3 gr((unsigned)(N / BN), (unsigned)((M + BM - 1) / BM));
  static const bool hacc192x96 = !(getenv("AF3_DG_HACC_192X96") && !atoi(getenv("AF3_DG_HACC_192X96")));
  const bool useCl = zyCl12On() && (gr.x % 2) == 0;
  if (hacc192x96 && dgHaccOn(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16ZeroY192x96K<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    if (useCl) pdlLaunchCl2D(f16ZeroY192x96K<ST, KFIX, true>, gr, dim3(2, 1, 1), dim3(384), smem, p);
    else       pdlLaunch(f16ZeroY192x96K<ST, KFIX, true>, gr, dim3(384), smem, p);
    return;
  }
  static LF_TLS bool attrSet = false;
  if (!attrSet) { CK(cudaFuncSetAttribute(f16ZeroY192x96K<ST, KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSet = true; }
  if (useCl) pdlLaunchCl2D(f16ZeroY192x96K<ST, KFIX, false>, gr, dim3(2, 1, 1), dim3(384), smem, p);
  else       pdlLaunch(f16ZeroY192x96K<ST, KFIX, false>, gr, dim3(384), smem, p);
}

// 1-WG FP16 X @ W^T (BM=64, BN=96, BK=64, ST=8, 128 thr, 164 KiB SMEM) with PERM32 weights + ZeroY direct STG.128 + PRE_W + PDL + HACC.
// At L=200 (M=1008, N=768): 16 x 8 = 128 CTAs (97% SM fill on 132 SMs vs 96 CTAs = 73% for 64x128; -25% per-CTA work, Claude ncu).
template <int ST, int KFIX = 0, bool MT_FAST = true, bool HACC = false, int PRE_W = ST>
__global__ void __launch_bounds__(128, 1)
f16ZeroY1WgN96K(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 96, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)(MT_FAST ? blockIdx.y : blockIdx.x) * BN;
  const int m0 = (int)(MT_FAST ? blockIdx.x : blockIdx.y) * BM;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  // (#643: this kernel's first global access is its output store, so its epilogue used to miss two constant-bank lines -
  //  the global-memory descriptor and the out / M / N / alpha line of the params - with the products done or in flight.
  //  One lane of the last warp, never a TMA issuer, fetches both before the PDL wait, while the previous kernel runs:
  //  it reads p.M and one byte of this kernel's own weights (static during a fold) and parks the xor in a private spare
  //  word behind the barriers that nothing reads. Byte-identical)
  static_assert(ST * 8 <= 96, "#643 spare word");
  if (tid == 128 - 1) {
    uint32_t t643 = (uint32_t)p.M;
    if (p.warm != nullptr) {
      uint32_t w643;
      asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
      t643 ^= w643;
    }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[HACC ? 1 : 48];
  uint32_t accH[HACC ? 24 : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n96<SD>(accH, dA,        dB);
      wgmma_f16h_n96<1> (accH, dA + 2ull, dB + 2ull);
      wgmma_f16h_n96<1> (accH, dA + 4ull, dB + 4ull);
      wgmma_f16h_n96<1> (accH, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n96<SD>(acc, dA,        dB);
      wgmma_f16_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n96<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<3>(dst, accH, side, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 3; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

// 2-WG FP16 X @ W^T (BM=128, BN=96, BK=64, ST=6, 256 thr, 172 KiB SMEM) with PERM32 + ZeroY STG.128 + PRE_W=3 + PDL + HACC.
// At L=400 (M=2000, N=768): 16 x 8 = 128 CTAs (97% SM fill in 1 wave), replacing FP32 SMEM-epilogue f16CtK.
template <int ST, int KFIX = 0, bool HACC = false, int PRE_W = 3>
__global__ void __launch_bounds__(256, 1)
f16ZeroY2WgN96K(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 96, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  // (#643: this kernel's first global access is its output store, so its epilogue used to miss two constant-bank lines -
  //  the global-memory descriptor and the out / M / N / alpha line of the params - with the products done or in flight.
  //  One lane of the last warp, never a TMA issuer, fetches both before the PDL wait, while the previous kernel runs:
  //  it reads p.M and one byte of this kernel's own weights (static during a fold) and parks the xor in a private spare
  //  word behind the barriers that nothing reads. Byte-identical)
  static_assert(ST * 8 <= 96, "#643 spare word");
  if (tid == 256 - 1) {
    uint32_t t643 = (uint32_t)p.M;
    if (p.warm != nullptr) {
      uint32_t w643;
      asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
      t643 ^= w643;
    }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[HACC ? 1 : 48];
  uint32_t accH[HACC ? 24 : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n96<SD>(accH, dA,        dB);
      wgmma_f16h_n96<1> (accH, dA + 2ull, dB + 2ull);
      wgmma_f16h_n96<1> (accH, dA + 4ull, dB + 4ull);
      wgmma_f16h_n96<1> (accH, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n96<SD>(acc, dA,        dB);
      wgmma_f16_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n96<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<3>(dst, accH, side, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 3; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

// 2-WG FP16 X @ W^T (BM=128, BN=192, BK=64, ST=4, 256 thr, 164 KiB SMEM) with PERM32 + ZeroY STG.128 + PRE_W=1 + PDL.
// At L=200 QKVG (M=1008, N=3072): 8 x 16 = 128 CTAs (97% SM fill vs 96 CTAs for 128x256; -25% per-CTA work, Claude ncu).
template <int ST, int KFIX = 0, bool HACC = false>
__global__ void __launch_bounds__(256, 1)
f16Tile192ZeroYK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 192, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,               &p.tmW, bars + 0, 0, n0);
      tma_load_2d(sB + 96 * BK * 2, &p.tmW, bars + 0, 0, n0 + 96);
    }
  }
  __syncthreads();
  // (#643: this kernel's first global access is its output store, so its epilogue used to miss two constant-bank lines -
  //  the global-memory descriptor and the out / M / N / alpha line of the params - with the products done or in flight.
  //  One lane of the last warp, never a TMA issuer, fetches both before the PDL wait, while the previous kernel runs:
  //  it reads p.M and one byte of this kernel's own weights (static during a fold) and parks the xor in a private spare
  //  word behind the barriers that nothing reads. Byte-identical)
  static_assert(ST * 8 <= 96, "#643 spare word");
  if (tid == 256 - 1) {
    uint32_t t643 = (uint32_t)p.M;
    if (p.warm != nullptr) {
      uint32_t w643;
      asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
      t643 ^= w643;
    }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) tma_load_2d(sA, &p.tmX, bars + 0, 0, m0);
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,               &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
        tma_load_2d(sA + s * AB,               &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[48], float[96]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n192<SD>(acc, dA,        dB);
      wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n192<SD>(acc, dA,        dB);
      wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,               &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sB + rs * BB + 96 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 96);
        tma_load_2d(sA + rs * AB,               &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<6>(dst, acc, side ? 1 : 0, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 6; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}


// 3-WG FP16 X @ W^T (BM=192, BN=192, BK=64, ST=4, 384 thr, 192 KiB SMEM <= 196 KiB) with PERM32 + ZeroY STG.128 + PRE_W=1 + PDL.
// ChatGPT #46: drops QKVG waves 3->2 at L=600 (256 vs 288 tiles) and 5->4 at L=1200 (512 vs 564 tiles).
template <int ST, int KFIX = 0, bool HACC = false, bool FUSE_RES = false>
__global__ void __launch_bounds__(384, 1)
f16Tile192_3WgZeroYK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,               &p.tmW, bars + 0, 0, n0);
      tma_load_2d(sB + 96 * BK * 2, &p.tmW, bars + 0, 0, n0 + 96);
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
    }
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,               &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
        tma_load_2d(sA + s * AB,               &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, bars + s, s * BK, m0 + 96);
      }
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[48], float[96]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n192<SD>(acc, dA,        dB);
      wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n192<SD>(acc, dA,        dB);
      wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,               &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sB + rs * BB + 96 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 96);
        tma_load_2d(sA + rs * AB,               &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 96 * BK * 2, &p.tmX, bars + rs, nxtCh * BK, m0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  if constexpr (FUSE_RES && HACC) {
    dgFuseResF16Hacc<192, 2>(acc, p, m0, n0, wg, wiw, lane);
    return;
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<6>(dst, acc, side ? 1 : 0, row, p.liveM);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 6; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}


template <int ST, int KFIX = 0>
inline void launchF16Tile192_3Wg(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static LF_TLS bool attr = false;
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  const bool useCl = zyCl12On() && N == 768 && (gr.y % 2) == 0;
  if (dgHaccOn(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16Tile192_3WgZeroYK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    F16N256P p{};
    makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
    makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
    p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
    if (useCl) pdlLaunchCl2D(f16Tile192_3WgZeroYK<ST, KFIX, true>, gr, dim3(1, 2, 1), dim3(384), smem, p);
    else       pdlLaunch(f16Tile192_3WgZeroYK<ST, KFIX, true>, gr, dim3(384), smem, p);
    return;
  }
  if (!attr) { CK(cudaFuncSetAttribute(f16Tile192_3WgZeroYK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM;
  if (useCl) pdlLaunchCl2D(f16Tile192_3WgZeroYK<ST, KFIX>, gr, dim3(1, 2, 1), dim3(384), smem, p);
  else       pdlLaunch(f16Tile192_3WgZeroYK<ST, KFIX>, gr, dim3(384), smem, p);
}

template <int ST, int KFIX = 0>
inline void launchF16Tile192_3WgFuseRes(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, const FuseResP& fr) {
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  using KFn = decltype(&f16Tile192_3WgZeroYK<ST, KFIX, true, true>);
  KFn fn = f16Tile192_3WgZeroYK<ST, KFIX, true, true>;
  static LF_TLS bool attrH = false;
  if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = fr.liveM;
  p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff; p.ldg = fr.ldg; p.period = fr.period; p.aProp = fr.aProp;
  const dim3 gr((unsigned)p.mTiles, (unsigned)(N / BN));
  const bool useCl = zyCl12On() && N == 768 && (gr.y % 2) == 0;
  if (useCl) pdlLaunchCl2D(fn, gr, dim3(1, 2, 1), dim3(384), smem, p);
  else       pdlLaunch(fn, gr, dim3(384), smem, p);
}

// 3-WG FP16 X @ W^T (BM=192, BN=256, BK=64, 384 thr) with PERM32 + ZeroY STG.128 + PRE_W=1 + PDL.
// Fable 1-wave QKVG at L=400 (M=2000, N=3072 -> 11 x 12 = 132 CTAs = 100% 1-wave fill on 132 SMs vs 192 CTAs / 2 waves).
template <int ST, int KFIX = 0, bool HACC = false, bool FUSE_RES = false>
__global__ void __launch_bounds__(384, 1)
f16Tile192x256_3WgZeroYK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)(p.nFast ? blockIdx.y : blockIdx.x) * BM, n0 = (int)(p.nFast ? blockIdx.x : blockIdx.y) * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,                &p.tmW, bars + 0, 0, n0);
      tma_load_2d(sB + 128 * BK * 2, &p.tmW, bars + 0, 0, n0 + 128);
    }
  }
  __syncthreads();
  static_assert(ST * 8 <= 96, "#643 spare word");
  if (tid == 384 - 1) {
    uint32_t t643 = (uint32_t)p.M;
    if (p.warm != nullptr) {
      uint32_t w643;
      asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
      t643 ^= w643;
    }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
    }
  }
  if (tid == 32) {
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,                &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 128);
        tma_load_2d(sA + s * AB,                &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, bars + s, s * BK, m0 + 96);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[64], float[128]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n256<SD>(acc, dA,        dB);
      wgmma_f16h_n256<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n256<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n256<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n256<SD>(acc, dA,        dB);
      wgmma_f16_n256<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n256<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n256<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,                &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sB + rs * BB + 128 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 128);
        tma_load_2d(sA + rs * AB,                &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 96 * BK * 2,  &p.tmX, bars + rs, nxtCh * BK, m0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  if constexpr (FUSE_RES && HACC) {
    dgFuseResF16Hacc<256, 2>(acc, p, m0, n0, wg, wiw, lane);
    return;
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      if constexpr (HACC) {
        dgStoreAndCheck<8>(dst, acc, side ? 1 : 0, row, p.liveM, n0 >= 2304 ? 0u : (uint32_t)p.ld, n0 >= 1536 && n0 < 2304);
      } else {
        const int o = side ? 2 : 0;
#pragma unroll
        for (int gg = 0; gg < 8; ++gg) {
          const int b = gg * 16;
          const uint32_t w0 = pack_h2(acc[b+o+0],  acc[b+o+1]);
          const uint32_t w1 = pack_h2(acc[b+o+4],  acc[b+o+5]);
          const uint32_t w2 = pack_h2(acc[b+o+8],  acc[b+o+9]);
          const uint32_t w3 = pack_h2(acc[b+o+12], acc[b+o+13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

template <int ST, int KFIX>
__global__ void __launch_bounds__(384, 1)
f16Tile192x256_3WgZeroYFinK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)(p.nFast ? blockIdx.y : blockIdx.x) * BM, n0 = (int)(p.nFast ? blockIdx.x : blockIdx.y) * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,                &p.tmW, bars + 0, 0, n0);
      tma_load_2d(sB + 128 * BK * 2, &p.tmW, bars + 0, 0, n0 + 128);
    }
  }
  __syncthreads();
  static_assert(ST * 8 <= 96, "#643 spare word");
  if (tid == 384 - 1) {
    uint32_t t643 = (uint32_t)p.M;
    if (p.warm != nullptr) {
      uint32_t w643;
      asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
      t643 ^= w643;
    }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) {
      tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
      tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
    }
  }
  if (tid == 32) {
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,                &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 128);
        tma_load_2d(sA + s * AB,                &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, bars + s, s * BK, m0 + 96);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  uint32_t acc[64];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
      wgmma_f16h_n256<SD>(acc, dA,        dB);
      wgmma_f16h_n256<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n256<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n256<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB,                &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sB + rs * BB + 128 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 128);
        tma_load_2d(sA + rs * AB,                &p.tmX, bars + rs, nxtCh * BK, m0);
        tma_load_2d(sA + rs * AB + 96 * BK * 2,  &p.tmX, bars + rs, nxtCh * BK, m0 + 96);
      }
    }
  };
  // (claude #1070, ChatGPT's form: the last three panels need no refill, so their products run in two column slices, N1 then N2, and the
  //  N1 columns are stored while the N2 products run. Same products in the same order for every column: byte-identical.)
  static_assert(ST == 4 && (KFIX >> 6) == 12, "last three panels resident");
  constexpr int N1 = 128, N2 = 128;
#pragma unroll 4
  for (int ch = 1; ch < 9; ++ch) stepCh(ch);
  wgmma_wait<0>();
  uint32_t s1[N1 / 4], s2[N2 / 4];
#pragma unroll
  for (int i = 0; i < N1 / 4; ++i) asm volatile("mov.b32 %0, %1;\n" : "=r"(s1[i]) : "r"(acc[i]));
#pragma unroll
  for (int i = 0; i < N2 / 4; ++i) asm volatile("mov.b32 %0, %1;\n" : "=r"(s2[i]) : "r"(acc[N1 / 4 + i]));
  auto slice = [&](int s, auto second) {
    const uint64_t dA = dA0 + (uint64_t)(s * (AB >> 4)), dB = dB0 + (uint64_t)(s * (BB >> 4));
    wgmma_fence();
#pragma unroll
    for (int q = 0; q < 8; q += 2) {
      if constexpr (decltype(second)::value) wgmma_f16h_part128(s2, dA + (uint64_t)q, dB + (uint64_t)(N1 * 8 + q));
      else                                   wgmma_f16h_part128(s1, dA + (uint64_t)q, dB + (uint64_t)q);
    }
    wgmma_commit();
  };
#pragma unroll
  for (int ch = 9; ch < 12; ++ch) { mbar_wait(bars + (ch & 3), (ch >> 2) & 1); slice(ch & 3, std::false_type{}); }
#pragma unroll
  for (int ch = 9; ch < 12; ++ch) slice(ch & 3, std::true_type{});
  asm volatile("wgmma.wait_group.sync.aligned 3;\n" ::: "memory");

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      dgStoreSlice<4>(dst + 0, s1, side ? 1 : 0, row, p.liveM, n0 >= 2304 ? 0u : (uint32_t)p.ld, n0 >= 1536 && n0 < 2304);
    }
  }
  wgmma_wait<0>();
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      dgStoreSlice<4>(dst + 128, s2, side ? 1 : 0, row, p.liveM, n0 >= 2304 ? 0u : (uint32_t)p.ld, n0 >= 1536 && n0 < 2304);
    }
  }
#endif
}

template <int ST, int KFIX = 0>
inline void launchF16Tile192x256_3Wg(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile192x256_3WgZeroYK smem");
  if (dgHaccOn(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16Tile192x256_3WgZeroYK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    F16N256P p{};
    p.warm = wKMajorPerm32;
    makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
    makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
    p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = N == 3072 ? dTrim16(2) : 0;
    const bool nf = zyNFastOn() && N == 768 && M > N && ((N / BN) & 1); p.nFast = nf ? 1 : 0;
    if constexpr (ST == 4 && KFIX == 768) {
      static const bool fin = !(getenv("AF3_FIN_Q") && !atoi(getenv("AF3_FIN_Q")));     // (#1070: default on, =0 off)
      static LF_TLS bool attrF = false;
      if (fin && !nf && N == 3072) {     // (QKVG only)
        if (!attrF) { CK(cudaFuncSetAttribute(f16Tile192x256_3WgZeroYFinK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrF = true; }
        pdlLaunch(f16Tile192x256_3WgZeroYFinK<ST, KFIX>, dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(384), smem, p); return;
      }
    }
    pdlLaunch(f16Tile192x256_3WgZeroYK<ST, KFIX, true>, nf ? dim3((unsigned)(N / BN), (unsigned)p.mTiles) : dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(384), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(f16Tile192x256_3WgZeroYK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  F16N256P p{};
  p.warm = wKMajorPerm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM;
  const bool nf = zyNFastOn() && N == 768 && M > N && ((N / BN) & 1); p.nFast = nf ? 1 : 0;
  pdlLaunch(f16Tile192x256_3WgZeroYK<ST, KFIX>, nf ? dim3((unsigned)(N / BN), (unsigned)p.mTiles) : dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(384), smem, p);
}

template <int ST, int KFIX = 0>
inline void launchF16Tile192x256_3WgFuseRes(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, const FuseResP& fr) {
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile192x256_3WgZeroYK smem");
  using KFn = decltype(&f16Tile192x256_3WgZeroYK<ST, KFIX, true, true>);
  KFn fn = f16Tile192x256_3WgZeroYK<ST, KFIX, true, true>;
  static LF_TLS bool attrH = false;
  if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
  F16N256P p{};
  p.warm = wKMajorPerm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = fr.liveM;
  p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff; p.ldg = fr.ldg; p.period = fr.period; p.aProp = fr.aProp;
  const bool nf = zyNFastOn() && N == 768 && M > N && ((N / BN) & 1); p.nFast = nf ? 1 : 0;
  pdlLaunch(fn, nf ? dim3((unsigned)(N / BN), (unsigned)p.mTiles) : dim3((unsigned)p.mTiles, (unsigned)(N / BN)), dim3(384), smem, p);
}

#include "d320_90.cuh"   // 320x128 5-WG tile, 22 x 6 = 132 CTAs at M=7000 (--d320)

// Persistent warp-specialized 3-math-WG + 1-TMA-WG FP16 192x256 ZeroY GEMM (512 thr, setmaxnreg 32/160, ST=4 = 224.125 KiB).
// Splits m64n256k16 into 2 x m64n128k16 so ptxas passes the 128-reg entry check and applies USETMAXREG 0x20/0xa0 with 0 spills!
template <int ST, int KFIX = 0, bool PP = true, bool HACC = false, bool LD = false, bool QG8 = false>
__global__ void __launch_bounds__(512, 1)
f16Tile192x256WsPersistK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int nTilesN = p.N >> 8;
  const int totalTiles = p.mTiles * nTilesN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    if constexpr (!HACC) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const bool rmo = p.N == 3072 && p.K == 768; const int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;   // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB,                &p.tmW, full + 0, 0, n0);
            tma_load_2d(sB + 128 * BK * 2, &p.tmW, full + 0, 0, n0 + 128);
          }
          PDL_WAIT();
          if constexpr (LD) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }   // (the [v | gate] grid reads the LN's x8 with no wait of its own: release what this wait acquired, before the trigger)
          PDL_TRIGGER();
          if (nch > 0) {
            tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
            tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
            ++u;
          }
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            if (s < nch) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
              tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
              tma_load_2d(sA + s * AB,                &p.tmX, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, s * BK, m0 + 96);
              ++u;
            }
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,                &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,                &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        }
      }
    }
    return;
  }

  if constexpr (!HACC) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);

  if constexpr (HACC && PP && ST >= 4) {
    if ((int)blockIdx.x >= totalTiles) return;
    const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
    auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
    auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
    if (cw != 0) barSync256(myBar);
    auto step256H = [&](auto sdTag, uint32_t (&accH)[64], int st) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
      const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB));
      wgmma_fence();
      wgmma_f16h_n256<SD>(accH, dA,        dB);
      wgmma_f16h_n256<1> (accH, dA + 2ull, dB + 2ull);
      wgmma_f16h_n256<1> (accH, dA + 4ull, dB + 4ull);
      wgmma_f16h_n256<1> (accH, dA + 6ull, dB + 6ull);
      wgmma_commit();
    };
    int u = 0;
    const int nPairs = nch >> 1;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
      const bool rmo = p.N == 3072 && p.K == 768; const int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;   // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
      const int m0 = mt * BM, n0 = nt * BN;
      uint32_t accH[64];
      auto pairBodyH = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        step256H(sdTag, accH, s0);
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        step256H(std::integral_constant<int, 1>{}, accH, s1);
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          barSync256(myBar);
        } else {
          if (cw < 2 || hasNext) barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
          const bool isQ = (n0 < 768), isG = (n0 >= 2304);
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 1 : 0;
            if (row < p.M) {
              if constexpr (QG8 && !LD) {
                if (isQ) {
                  dgStoreQg8AndCheck<8, false>(reinterpret_cast<uint8_t*>(p.act) + (size_t)row * 768 + n0 + tig * 8, accH, o, row, p.liveM);
                  continue;
                }
                if (isG) {
                  dgStoreQg8AndCheck<8, true>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(p.gate)) + (size_t)row * 768 + (n0 - 2304) + tig * 8, accH, o, row, p.liveM);
                  continue;
                }
              }
              half* dst = p.out + (size_t)row * (LD ? p.ld : p.N) + n0 + tig * 8;
              dgStoreAndCheck<8>(dst, accH, o, row, p.liveM, (LD || isG) ? 0u : (uint32_t)p.ld, n0 >= 1536 && n0 < 2304);   // (#1131/#1179)
            }
          }
          if (hasNext) barSync256(myBar);
        }
      };
      if (nPairs > 0) pairBodyH(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBodyH(std::integral_constant<int, 1>{}, pr);
    }
    return;
  }

  auto step2x128 = [&](auto sdTag, float (&a0)[64], float (&a1)[64], int st) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
    const uint64_t dB0 = desc_sw128(sB_u + (uint32_t)(st * BB));
    const uint64_t dB1 = dB0 + (uint64_t)((128u * BK * 2u) >> 4);
    wgmma_fence();
    wgmma_f16_n128<SD>(a0, dA,        dB0);
    wgmma_f16_n128<SD>(a1, dA,        dB1);
    wgmma_f16_n128<1> (a0, dA + 2ull, dB0 + 2ull);
    wgmma_f16_n128<1> (a1, dA + 2ull, dB1 + 2ull);
    wgmma_f16_n128<1> (a0, dA + 4ull, dB0 + 4ull);
    wgmma_f16_n128<1> (a1, dA + 4ull, dB1 + 4ull);
    wgmma_f16_n128<1> (a0, dA + 6ull, dB0 + 6ull);
    wgmma_f16_n128<1> (a1, dA + 6ull, dB1 + 6ull);
    wgmma_commit();
  };

  auto storeZeroY = [&](float (&a0)[64], float (&a1)[64], int m0, int n0) {
    const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * (LD ? p.ld : p.N) + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(a0[b+o+0], a0[b+o+1]), pack_h2(a0[b+o+4], a0[b+o+5]),
            pack_h2(a0[b+o+8], a0[b+o+9]), pack_h2(a0[b+o+12], a0[b+o+13]));
          *reinterpret_cast<uint4*>(dst + 128 + gg * 32) = make_uint4(
            pack_h2(a1[b+o+0], a1[b+o+1]), pack_h2(a1[b+o+4], a1[b+o+5]),
            pack_h2(a1[b+o+8], a1[b+o+9]), pack_h2(a1[b+o+12], a1[b+o+13]));
        }
      }
    }
  };

  if constexpr (PP && ST >= 4) {
    if ((int)blockIdx.x >= totalTiles) return;
    const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
    auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
    auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
    if (cw != 0) barSync256(myBar);
    int u = 0;
    const int nPairs = nch >> 1;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
      const bool rmo = p.N == 3072 && p.K == 768; const int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;   // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
      const int m0 = mt * BM, n0 = nt * BN;
      float a0[64], a1[64];
      // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
      // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
      auto pairBody = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        step2x128(sdTag, a0, a1, s0);
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        step2x128(std::integral_constant<int, 1>{}, a0, a1, s1);
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          barSync256(myBar);
        } else {
          if (cw < 2 || hasNext) barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          storeZeroY(a0, a1, m0, n0);
          if (hasNext) barSync256(myBar);
        }
      };
      if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
    }
    return;
  }
  int phase = 0;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const bool rmo = p.N == 3072 && p.K == 768; const int nt = rmo ? tile % (3072 / BN) : tile / p.mTiles, mt = rmo ? tile / (3072 / BN) : tile - nt * p.mTiles;   // (claude #475, after ASTRA: the 16-bit QKVG tiles row-major - one X row block's 3,072 columns together. Same tiles, same bytes; q435 GH200 warm diffusion -0.56% at 800, -0.71% at 1,200, -0.24% at 1,400; the kernel alone is level)
    const int m0 = mt * BM, n0 = nt * BN;
    float a0[64], a1[64];
    mbar_wait(full + 0, phase);
    step2x128(std::integral_constant<int, 0>{}, a0, a1, 0);
    mbar_wait(full + 1, phase);
    step2x128(std::integral_constant<int, 1>{}, a0, a1, 1);
#pragma unroll 4
    for (int ch = 2; ch < (KFIX >> 6); ++ch) {
      const int cur = ch % ST, prev2 = (ch - 2) % ST;
      mbar_wait(full + cur, phase ^ ((ch / ST) & 1));
      step2x128(std::integral_constant<int, 1>{}, a0, a1, cur);
      wgmma_wait<2>();
      if (lane == 0) mbar_arrive(empty + prev2);
    }
    wgmma_wait<1>();
    if (lane == 0) mbar_arrive(empty + (ST - 2));
    wgmma_wait<0>();
    if (lane == 0) mbar_arrive(empty + (ST - 1));
    phase ^= 1;
    storeZeroY(a0, a1, m0, n0);
  }
#endif
}

template <int ST, int KFIX = 768>
inline void launchF16Tile192x256WsPersist(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1, uint8_t* q8 = nullptr, uint8_t* g8 = nullptr, bool* didQg8 = nullptr) {
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile192x256WsPersistK smem");
  const int sms = smCount();
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = N == 3072 ? dTrim16(2) : 0;
  const int total = p.mTiles * (N / BN);
  if (dgHaccOn(M)) {
    if (q8 && g8 && N == 3072) {
      p.act = reinterpret_cast<half*>(q8);
      p.gate = reinterpret_cast<const half*>(g8);
      static LF_TLS bool aHQg = false;
      if (!aHQg) { CK(cudaFuncSetAttribute(f16Tile192x256WsPersistK<ST, KFIX, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aHQg = true; }
      pdlLaunch(f16Tile192x256WsPersistK<ST, KFIX, true, true, false, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
      if (didQg8) *didQg8 = true;
      return;
    }
    static LF_TLS bool aH = false;
    if (!aH) { CK(cudaFuncSetAttribute(f16Tile192x256WsPersistK<ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aH = true; }
    pdlLaunch(f16Tile192x256WsPersistK<ST, KFIX, true, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
    return;
  }
  static LF_TLS bool a1 = false;
  if (!a1) { CK(cudaFuncSetAttribute(f16Tile192x256WsPersistK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
  pdlLaunch(f16Tile192x256WsPersistK<ST, KFIX, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
}

// (fable, AF3_QKVG8=1) the same kernel writing N columns of rows `ld` wide
template <int ST, int KFIX = 768>
inline void launchF16Tile192x256WsPersistLd(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM, int ld) {
  constexpr int BM = 192, BN = 256, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  const int sms = smCount();
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = ld;
  const int total = p.mTiles * (N / BN);
  if (dgHaccOn(M, ld)) {
    static LF_TLS bool aH = false;
    if (!aH) { CK(cudaFuncSetAttribute(f16Tile192x256WsPersistK<ST, KFIX, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aH = true; }
    pdlLaunch(f16Tile192x256WsPersistK<ST, KFIX, true, true, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
    return;
  }
  static LF_TLS bool a1 = false;
  if (!a1) { CK(cudaFuncSetAttribute(f16Tile192x256WsPersistK<ST, KFIX, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
  pdlLaunch(f16Tile192x256WsPersistK<ST, KFIX, true, false, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
}

// Persistent warp-specialized 3-math-WG + 1-TMA-WG FP16 192x192 ZeroY GEMM (512 thr, setmaxnreg 32/160, ST=4 = 192.125 KiB).
// Targets L=600 (256 tiles = 2 rounds): eliminates 2nd-wave launch ramp and per-chunk __syncthreads with 3-way ring ping-pong.
template <int ST, int KFIX = 768, bool HACC = false, bool LD = false>
__global__ void __launch_bounds__(512, 1)
f16Tile192_3WgWsPersistK(const __grid_constant__ F16N256P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int nTilesN = p.N / BN;
  const int totalTiles = p.mTiles * nTilesN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    if constexpr (!HACC) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB,               &p.tmW, full + 0, 0, n0);
            tma_load_2d(sB + 96 * BK * 2, &p.tmW, full + 0, 0, n0 + 96);
          }
          PDL_WAIT();
          if constexpr (LD) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }   // (the [v | gate] grid reads the LN's x8 with no wait of its own: release what this wait acquired, before the trigger)
          PDL_TRIGGER();
          if (nch > 0) {
            tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
            tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
            ++u;
          }
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            if (s < nch) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB,               &p.tmW, full + s, s * BK, n0);
              tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
              tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
              ++u;
            }
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,               &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 96);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,               &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 96);
          }
        }
      }
    }
    return;
  }

  if constexpr (!HACC) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if ((int)blockIdx.x >= totalTiles) return;
  const int cw = wg - 1, g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
  auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
  if (cw != 0) barSync256(myBar);

  auto step192 = [&](auto sdTag, auto& acc, int st) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
    const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB));
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n192<SD>(acc, dA,        dB);
      wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n192<SD>(acc, dA,        dB);
      wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };

  int u = 0;
  const int nPairs = nch >> 1;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
    const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
    const int m0 = mt * BM, n0 = nt * BN;
    std::conditional_t<HACC, uint32_t[48], float[96]> acc;
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      step192(sdTag, acc, s0);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      step192(std::integral_constant<int, 1>{}, acc, s1);
      wgmma_wait<1>();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        barSync256(myBar);
      } else {
        if (cw < 2 || hasNext) barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row < p.M) {
            half* dst = p.out + (size_t)row * (LD ? p.ld : p.N) + n0 + tig * 8;
            if constexpr (HACC) {
              dgStoreAndCheck<6>(dst, acc, side ? 1 : 0, row, p.liveM, (LD || n0 >= 2304) ? 0u : (uint32_t)p.ld, n0 >= 1536 && n0 < 2304);   // (#1131/#1179)
            } else {
              const int o = side ? 2 : 0;
#pragma unroll
              for (int gg = 0; gg < 6; ++gg) {
                const int b = gg * 16;
                *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                  pack_h2(acc[b+o+0], acc[b+o+1]), pack_h2(acc[b+o+4], acc[b+o+5]),
                  pack_h2(acc[b+o+8], acc[b+o+9]), pack_h2(acc[b+o+12], acc[b+o+13]));
              }
            }
          }
        }
        if (hasNext) barSync256(myBar);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}

template <int ST, int KFIX = 768>
inline void launchF16Tile192_3WgWsPersist(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16Tile192_3WgWsPersistK smem");
  const int sms = smCount();
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = N == 3072 ? dTrim16(2) : 0;
  const int total = p.mTiles * (N / BN);
  if (dgHaccOn(M)) {
    static LF_TLS bool aH = false;
    if (!aH) { CK(cudaFuncSetAttribute(f16Tile192_3WgWsPersistK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aH = true; }
    pdlLaunch(f16Tile192_3WgWsPersistK<ST, KFIX, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
    return;
  }
  static LF_TLS bool a1 = false;
  if (!a1) { CK(cudaFuncSetAttribute(f16Tile192_3WgWsPersistK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
  pdlLaunch(f16Tile192_3WgWsPersistK<ST, KFIX>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
}

// (fable, AF3_QKVG8=1) the same kernel writing N columns of rows `ld` wide: the token attention's [q | k] half, f16
template <int ST, int KFIX = 768>
inline void launchF16Tile192_3WgWsPersistLd(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM, int ld) {
  constexpr int BM = 192, BN = 192, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  const int sms = smCount();
  F16N256P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = ld;
  const int total = p.mTiles * (N / BN);
  if (dgHaccOn(M, ld)) {
    static LF_TLS bool aH = false;
    if (!aH) { CK(cudaFuncSetAttribute(f16Tile192_3WgWsPersistK<ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aH = true; }
    pdlLaunch(f16Tile192_3WgWsPersistK<ST, KFIX, true, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
    return;
  }
  static LF_TLS bool a1 = false;
  if (!a1) { CK(cudaFuncSetAttribute(f16Tile192_3WgWsPersistK<ST, KFIX, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
  pdlLaunch(f16Tile192_3WgWsPersistK<ST, KFIX, false, true>, dim3((unsigned)std::min(total, sms)), dim3(512), smem, p);
}

// Hybrid persistent 192x256 + 192x192 FP16 ZeroY GEMM (ChatGPT 17:19: at L=1000 M=5000, 9 wide rows = 108 tiles + 18 narrow rows = 288 tiles = exact 396 = 3x132!).
struct F16HybP {
  CUtensorMap tmX, tmW256, tmW192;
  half* out;
  int M, N, K, wideRows, narRows, liveM;
};
struct F16HybQg8P {
  CUtensorMap tmX, tmW256, tmW192;
  half* out;
  int M, N, K, wideRows, narRows, liveM;
  uint8_t* q8;
  uint8_t* g8;
};
template <int ST, int KFIX = 768, bool HACC = false, bool QG8 = false>
__global__ void __launch_bounds__(512, 1)
f16TileHyb192_256WsPersistK(const __grid_constant__ std::conditional_t<QG8, F16HybQg8P, F16HybP> p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BK = 64, AB = BM * BK * 2, BB256 = 256 * BK * 2, BB192 = 192 * BK * 2;
  constexpr int SB256 = AB + BB256, SB192 = AB + BB192;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB256);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int b = (int)blockIdx.x, sms = (int)gridDim.x;
  const int nWide = p.wideRows * 12, nNar = p.narRows * 16;
  const bool doWide = (b < nWide);
  const int narStart = doWide ? (sms - nWide + b) : (b - nWide);
  if (!doWide && narStart >= nNar) return;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n" :: "l"(&p.tmX), "l"(&p.tmW256), "l"(&p.tmW192));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    if constexpr (!HACC) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      auto produceTile = [&](bool isWide, int m0, int n0) {
        const int sb = isWide ? SB256 : SB192;
        auto loadB = [&](int s, int ch) {
          if (isWide) {
            tma_load_2d(sB + s * BB256,                &p.tmW256, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB256 + 128 * BK * 2, &p.tmW256, full + s, ch * BK, n0 + 128);
          } else {
            tma_load_2d(sB + s * BB256,               &p.tmW192, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB256 + 96 * BK * 2, &p.tmW192, full + s, ch * BK, n0 + 96);
          }
        };
        if (u == 0) {
          mbar_expect(full + 0, sb);
          loadB(0, 0);
          PDL_WAIT();
          PDL_TRIGGER();
          tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
          tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
          ++u;
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            mbar_expect(full + s, sb);
            loadB(s, s);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
            ++u;
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            loadB(s, ch);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, ch * BK, m0 + 96);
            loadB(s, ch);
          }
        }
      };
      if (doWide) {
        const int nt = b / p.wideRows, mt = b - nt * p.wideRows;
        produceTile(true, mt * BM, nt * 256);
      }
      for (int idx = narStart; idx < nNar; idx += sms) {
        const int nt = idx / p.narRows, mt = p.wideRows + (idx - nt * p.narRows);
        produceTile(false, mt * BM, nt * 192);
      }
    }
    return;
  }

  if constexpr (!HACC) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1, g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  auto barSync256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(id) : "memory"); };
  auto barArr256 = [](int id) { __syncwarp(); asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(id) : "memory"); };
  if (cw != 0) barSync256(myBar);

  int u = 0;
  const int nPairs = nch >> 1;
  if (doWide) {
    const bool hasNext = (narStart < nNar);
    const int nt = b / p.wideRows, mt = b - nt * p.wideRows;
    const int m0 = mt * BM, n0 = nt * 256;
    if constexpr (HACC) {
      uint32_t accH[64];
      auto step256H = [&](auto sdTag, int st) {
        constexpr int SD = decltype(sdTag)::value;
        const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
        const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB256));
        wgmma_fence();
        wgmma_f16h_n256<SD>(accH, dA,        dB);
        wgmma_f16h_n256<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_f16h_n256<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_f16h_n256<1> (accH, dA + 6ull, dB + 6ull);
        wgmma_commit();
      };
      auto pairBodyH = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        step256H(sdTag, s0);
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        step256H(std::integral_constant<int, 1>{}, s1);
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          barArr256(nxtBar); wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          barSync256(myBar);
        } else {
          if (cw < 2 || hasNext) barArr256(nxtBar);
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
          const bool isQ = (n0 < 768), isG = (n0 >= 2304);
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 1 : 0;
            if (row < p.M) {
              if constexpr (QG8) {
                if (isQ) {
                  dgStoreQg8AndCheck<8, false>(p.q8 + (size_t)row * 768 + n0 + tig * 8, accH, o, row, p.liveM);
                  continue;
                }
                if (isG) {
                  dgStoreQg8AndCheck<8, true>(p.g8 + (size_t)row * 768 + (n0 - 2304) + tig * 8, accH, o, row, p.liveM);
                  continue;
                }
              }
              half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
              dgStoreAndCheck<8>(dst, accH, o, row, p.liveM, isG ? 0u : ((uint32_t)p.K >> 16), n0 >= 1536 && n0 < 2304);   // (#1131/#1179)
            }
          }
          if (hasNext) barSync256(myBar);
        }
      };
      if (nPairs > 0) pairBodyH(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBodyH(std::integral_constant<int, 1>{}, pr);
    } else {
    float a0[64], a1[64];
    auto step2x128 = [&](auto sdTag, int st) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
      const uint64_t dB0 = desc_sw128(sB_u + (uint32_t)(st * BB256));
      const uint64_t dB1 = dB0 + (uint64_t)((128u * BK * 2u) >> 4);
      wgmma_fence();
      wgmma_f16_n128<SD>(a0, dA,        dB0);
      wgmma_f16_n128<SD>(a1, dA,        dB1);
      wgmma_f16_n128<1> (a0, dA + 2ull, dB0 + 2ull);
      wgmma_f16_n128<1> (a1, dA + 2ull, dB1 + 2ull);
      wgmma_f16_n128<1> (a0, dA + 4ull, dB0 + 4ull);
      wgmma_f16_n128<1> (a1, dA + 4ull, dB1 + 4ull);
      wgmma_f16_n128<1> (a0, dA + 6ull, dB0 + 6ull);
      wgmma_f16_n128<1> (a1, dA + 6ull, dB1 + 6ull);
      wgmma_commit();
    };
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      step2x128(sdTag, s0);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      step2x128(std::integral_constant<int, 1>{}, s1);
      wgmma_wait<1>();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        barArr256(nxtBar); wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        barSync256(myBar);
      } else {
        if (cw < 2 || hasNext) barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 2 : 0;
          if (row < p.M) {
            half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
              const int bb = gg * 16;
              *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                pack_h2(a0[bb+o+0], a0[bb+o+1]), pack_h2(a0[bb+o+4], a0[bb+o+5]),
                pack_h2(a0[bb+o+8], a0[bb+o+9]), pack_h2(a0[bb+o+12], a0[bb+o+13]));
              *reinterpret_cast<uint4*>(dst + 128 + gg * 32) = make_uint4(
                pack_h2(a1[bb+o+0], a1[bb+o+1]), pack_h2(a1[bb+o+4], a1[bb+o+5]),
                pack_h2(a1[bb+o+8], a1[bb+o+9]), pack_h2(a1[bb+o+12], a1[bb+o+13]));
            }
          }
        }
        if (hasNext) barSync256(myBar);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
    }
  }
  for (int idx = narStart; idx < nNar; idx += sms) {
    const bool hasNext = (idx + sms) < nNar;
    const int nt = idx / p.narRows, mt = p.wideRows + (idx - nt * p.narRows);
    const int m0 = mt * BM, n0 = nt * 192;
    std::conditional_t<HACC, uint32_t[48], float[96]> acc;
    auto step192 = [&](auto sdTag, int st) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
      const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB256));
      wgmma_fence();
      if constexpr (HACC) {
        wgmma_f16h_n192<SD>(acc, dA,        dB);
        wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16_n192<SD>(acc, dA,        dB);
        wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
      }
      wgmma_commit();
    };
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      step192(sdTag, s0);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      step192(std::integral_constant<int, 1>{}, s1);
      wgmma_wait<1>();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        barArr256(nxtBar); wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        barSync256(myBar);
      } else {
        if (cw < 2 || hasNext) barArr256(nxtBar);
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
        const bool isQ = (n0 < 768), isG = (n0 >= 2304);
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row < p.M) {
            if constexpr (HACC && QG8) {
              if (isQ) {
                dgStoreQg8AndCheck<6, false>(p.q8 + (size_t)row * 768 + n0 + tig * 8, acc, side ? 1 : 0, row, p.liveM);
                continue;
              }
              if (isG) {
                dgStoreQg8AndCheck<6, true>(p.g8 + (size_t)row * 768 + (n0 - 2304) + tig * 8, acc, side ? 1 : 0, row, p.liveM);
                continue;
              }
            }
            half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
            if constexpr (HACC) {
              dgStoreAndCheck<6>(dst, acc, side ? 1 : 0, row, p.liveM, isG ? 0u : ((uint32_t)p.K >> 16), n0 >= 1536 && n0 < 2304);   // (#1131/#1179)
            } else {
              const int o = side ? 2 : 0;
#pragma unroll
              for (int gg = 0; gg < 6; ++gg) {
                const int bb = gg * 16;
                *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                  pack_h2(acc[bb+o+0], acc[bb+o+1]), pack_h2(acc[bb+o+4], acc[bb+o+5]),
                  pack_h2(acc[bb+o+8], acc[bb+o+9]), pack_h2(acc[bb+o+12], acc[bb+o+13]));
              }
            }
          }
        }
        if (hasNext) barSync256(myBar);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}

template <int ST, int KFIX = 768>
inline void launchF16TileHyb192_256(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int wideRows, int narRows, int liveM = -1, uint8_t* q8 = nullptr, uint8_t* g8 = nullptr, bool* didQg8 = nullptr) {
  constexpr int BM = 192, BK = 64;
  constexpr int smem = ST * (BM + 256) * BK * 2 + 128;
  static_assert(smem <= 232448, "f16TileHyb192_256WsPersistK smem");
  const int sms = smCount();
  F16HybP p{};
  makeMap2D(&p.tmX,    CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  makeMap2D(&p.tmW256, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 128);
  makeMap2D(&p.tmW192, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K | (N == 3072 && KFIX > 0 ? dTrim16(2) << 16 : 0); p.wideRows = wideRows; p.narRows = narRows; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  if (dgHaccOn(M)) {
    if (q8 && g8 && N == 3072) {
      F16HybQg8P pq{};
      pq.tmX = p.tmX; pq.tmW256 = p.tmW256; pq.tmW192 = p.tmW192;
      pq.out = p.out; pq.M = p.M; pq.N = p.N; pq.K = p.K;
      pq.wideRows = p.wideRows; pq.narRows = p.narRows; pq.liveM = p.liveM;
      pq.q8 = q8; pq.g8 = g8;
      static LF_TLS bool attrHQg = false;
      if (!attrHQg) { CK(cudaFuncSetAttribute(f16TileHyb192_256WsPersistK<ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrHQg = true; }
      pdlLaunch(f16TileHyb192_256WsPersistK<ST, KFIX, true, true>, dim3((unsigned)sms), dim3(512), smem, pq);
      if (didQg8) *didQg8 = true;
      return;
    }
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16TileHyb192_256WsPersistK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(f16TileHyb192_256WsPersistK<ST, KFIX, true>, dim3((unsigned)sms), dim3(512), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(f16TileHyb192_256WsPersistK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(f16TileHyb192_256WsPersistK<ST, KFIX>, dim3((unsigned)sms), dim3(512), smem, p);
}
// Weight stages the 16-bit-accumulating 64x96 form issues before its PDL wait. All eight (the ring depth) made the
// burst land on the kernel before it (token attention for the output projection, the up-SwiGLU for the down projection),
// which runs on the same SMs; four of eight, the other four right after the wait, finished the 200-token diffusion 3 ms
// sooner (H100 SXM, OpenBind-0 R10 S5 200 steps, 3, 4 and 5 level, 0 and 2 slower). Same bytes: only the TMA issue order.
// --n96-prew=8 restores eight.
inline int N96_PREW = 4;

template <int ST, int KFIX = 0>
inline void launchF16ZeroY1WgN96(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 64, BN = 96, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  ZeroYP p{};
  p.warm = wKMajorPerm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = 1.f; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  const int nTiles = N / BN, mTiles = (M + BM - 1) / BM;
  if (dgHaccShortN96On(M, N)) {
    if constexpr (ST == 8) {
      if (N96_PREW == 4) {
        static LF_TLS bool attr4 = false;
        if (!attr4) { CK(cudaFuncSetAttribute(f16ZeroY1WgN96K<ST, KFIX, true, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr4 = true; }
        pdlLaunchCl2D(f16ZeroY1WgN96K<ST, KFIX, true, true, 4>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(128), smem, p);
        return;
      }
    }
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16ZeroY1WgN96K<ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunchCl2D(f16ZeroY1WgN96K<ST, KFIX, true, true>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(128), smem, p);
    return;
  }
  static LF_TLS bool attrCl = false;
  if (!attrCl) { CK(cudaFuncSetAttribute(f16ZeroY1WgN96K<ST, KFIX, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrCl = true; }
  pdlLaunchCl2D(f16ZeroY1WgN96K<ST, KFIX, true, false>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(128), smem, p);
}

template <int ST, int KFIX = 0>
inline void launchF16ZeroY2WgN96(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 128, BN = 96, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  ZeroYP p{};
  p.warm = wKMajorPerm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, BN);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = 1.f; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  const int nTiles = N / BN, mTiles = (M + BM - 1) / BM;
  if (dgHaccShortN96On(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16ZeroY2WgN96K<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunchCl2D(f16ZeroY2WgN96K<ST, KFIX, true>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(256), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(f16ZeroY2WgN96K<ST, KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunchCl2D(f16ZeroY2WgN96K<ST, KFIX, false>, dim3((unsigned)mTiles, (unsigned)nTiles), dim3(1, 2, 1), dim3(256), smem, p);
}

template <int ST, int KFIX = 0>
inline void launchF16Tile192(const half* x, const half* wKMajorPerm32, half* out, int M, int N, int K, int liveM = -1) {
  constexpr int BM = 128, BN = 192, BK = 64;
  constexpr int smem = ST * (BM + BN) * BK * 2 + 128;
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  const bool useCl = zyCl12On() && N == 768 && (gr.y % 2) == 0;
  if (dgHaccOn(M, N)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(f16Tile192ZeroYK<ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    F16N256P p{};
    p.warm = wKMajorPerm32;
    makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
    makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
    p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
    if (useCl) pdlLaunchCl2D(f16Tile192ZeroYK<ST, KFIX, true>, gr, dim3(1, 2, 1), dim3(256), smem, p);
    else       pdlLaunch(f16Tile192ZeroYK<ST, KFIX, true>, gr, dim3(256), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(f16Tile192ZeroYK<ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  F16N256P p{};
  p.warm = wKMajorPerm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajorPerm32, K, N, (size_t)K * 2, BK, 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM;
  if (useCl) pdlLaunchCl2D(f16Tile192ZeroYK<ST, KFIX>, gr, dim3(1, 2, 1), dim3(256), smem, p);
  else       pdlLaunch(f16Tile192ZeroYK<ST, KFIX>, gr, dim3(256), smem, p);
}

// 1-wave FP8 X @ W^T (BM=64*NW, BN=96/192/256, BK=128) with PERM32 + ZeroY STG.128 + PRE_W=1 + PDL.
// Replaces non-PDL cuBLASLt for outProj (K=768) and downProj (K=1536) at L=600..1400 (M > 2816, N = 768).
// (LATE: the kernel before this one does not make this one's input - that is complete when this grid is launched, its maker
//  being the kernel two back, which the one before waited for before letting dependents start. So nothing waits at the start and
//  this grid's blocks run beside that kernel's on whatever SMs it leaves free; each block waits for it at its END instead, so
//  that the kernel after this one, which waits for this grid alone, still finds both finished)
template <int NW, int BN, int ST, int KFIX = 0, bool BLK = false, bool LATE = false, bool QK8 = false, bool FUSE_RES = false, bool HACC8 = false>
__global__ void __launch_bounds__(128 * NW, 1)
fp8ZeroYTileK(const __grid_constant__ ZeroYP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(NW == 1 || NW == 2 || NW == 3 || NW == 4, "fp8ZeroYTileK NW");
  static_assert(BN == 96 || BN == 192 || BN == 256, "fp8ZeroYTileK BN");
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)(p.nFast ? blockIdx.y : blockIdx.x) * BM, n0 = (int)(p.nFast ? blockIdx.x : blockIdx.y) * BN;
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);

  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else if constexpr (BN == 192) {
      tma_load_2d(sB + s * BB,           &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK, &p.tmW, bars + s, ch * BK, n0 + 96);
    } else {
      tma_load_2d(sB + s * BB,            &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK, &p.tmW, bars + s, ch * BK, n0 + 128);
    }
  };
  auto loadA = [&](int s, int ch) {
    if constexpr (NW <= 2) {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    } else if constexpr (NW == 3) {
      tma_load_2d(sA + s * AB,           &p.tmX, bars + s, ch * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK, &p.tmX, bars + s, ch * BK, m0 + 96);
    } else {
      tma_load_2d(sA + s * AB,            &p.tmX, bars + s, ch * BK, m0);
      tma_load_2d(sA + s * AB + 128 * BK, &p.tmX, bars + s, ch * BK, m0 + 128);
    }
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));   // (#646: the X map's descriptor used to be fetched at the first X request, after the PDL wait)
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    if constexpr (NW > 1) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(bars + ST + s, 4 * NW);
    }
    fence_barrier_init();
    // (#1167: pre-stage more W chunks before PDL_WAIT for L=200 NW==1 OUT/DOWN (4) and NW==2 BLK QKV (2); bit-exact)
    constexpr int PRE_W = (NW == 1) ? ((ST < 4) ? ST : 4) : ((NW == 2 && BLK && ST >= 2) ? 2 : 1);
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
      }
    }
  }
  // (claude #540: QK8's q bias is a fold constant: the Q column tiles stage their BN floats in smem behind the barriers
  //  BEFORE the wait, so the epilogue reads smem instead of exposing an L2 load after the main loop; byte-identical)
  float* sQb = reinterpret_cast<float*>(sm + ST * SB + 128);
  float2 qbPre = make_float2(0.f, 0.f);   // (float2: the original loads assume only 8-byte alignment of qBias)
  const bool qbStage = QK8 && p.qBias != nullptr && n0 < p.blkN && tid < BN / 2;
  if constexpr (QK8) {
    if (qbStage) {
      qbPre = __ldg(reinterpret_cast<const float2*>(p.qBias + n0) + tid);
      if constexpr (!LATE)
        reinterpret_cast<float2*>(sQb)[tid] = make_float2(__fmul_rn(qbPre.x, p.qkS), __fmul_rn(qbPre.y, p.qkS));
    }
  }
  if constexpr (!LATE) {
    // (#643: this kernel's first global access is its output store, so its epilogue used to miss two constant-bank lines -
    //  the global-memory descriptor and the out / M / N / alpha line of the params - with the products done or in flight.
    //  One lane of the last warp, never a TMA issuer, fetches both before the PDL wait, while the previous kernel runs:
    //  it reads p.M and one byte of this kernel's own weights (static during a fold) and parks the xor in a private spare
    //  word behind the barriers that nothing reads. Byte-identical)
    static_assert((NW > 1 ? 2 : 1) * ST * 8 <= 96, "#643 spare word");
    if (tid == 128 * NW - 1) {
      uint32_t t643 = (uint32_t)p.M;
      if (p.warm != nullptr) {
        uint32_t w643;
        asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w643) : "l"(p.warm) : "memory");
        t643 ^= w643;
      }
      asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t643) : "memory");
    }
  }
  if constexpr (QK8 && !LATE) { __syncthreads(); }
  if constexpr (!LATE) { PDL_WAIT(); }
  PDL_TRIGGER();
  if constexpr (QK8 && LATE) {
    if (qbStage) reinterpret_cast<float2*>(sQb)[tid] = make_float2(__fmul_rn(qbPre.x, p.qkS), __fmul_rn(qbPre.y, p.qkS));
  }
  if (tid == 0) {
    constexpr int PRE_W = (NW == 1) ? ((ST < 4) ? ST : 4) : ((NW == 2 && BLK && ST >= 2) ? 2 : 1);
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < nch) loadA(s, s);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
        loadA(s, s);
      }
    }
  }
  if constexpr (!(QK8 && !LATE)) { __syncthreads(); }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  constexpr int ACCN = (BN == 256) ? 64 : (BN / 2);
  float acc[HACC8 ? 1 : ACCN];
  float acc1[(HACC8 || BN != 256) ? 1 : 64];
  uint32_t accH[HACC8 ? (ACCN / 2) : 1];
  uint32_t acc1H[(HACC8 && BN == 256) ? 32 : 1];

  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC8) {
      if constexpr (BN == 96) {
        wgmma_fp8_n96_h<SD>(accH, dA,        dB);
        wgmma_fp8_n96_h<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_fp8_n96_h<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_fp8_n96_h<1> (accH, dA + 6ull, dB + 6ull);
      } else if constexpr (BN == 192) {
        wgmma_fp8_n192_h<SD>(accH, dA,        dB);
        wgmma_fp8_n192_h<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_fp8_n192_h<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_fp8_n192_h<1> (accH, dA + 6ull, dB + 6ull);
      } else {
        const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
        wgmma_fp8_n128_h<SD>(accH,  dA,        dB);
        wgmma_fp8_n128_h<SD>(acc1H, dA,        dB1);
        wgmma_fp8_n128_h<1> (accH,  dA + 2ull, dB  + 2ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 2ull, dB1 + 2ull);
        wgmma_fp8_n128_h<1> (accH,  dA + 4ull, dB  + 4ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 4ull, dB1 + 4ull);
        wgmma_fp8_n128_h<1> (accH,  dA + 6ull, dB  + 6ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 6ull, dB1 + 6ull);
      }
    } else {
      if constexpr (BN == 96) {
        wgmma_fp8_n96<SD>(acc, dA,        dB);
        wgmma_fp8_n96<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_fp8_n96<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_fp8_n96<1> (acc, dA + 6ull, dB + 6ull);
      } else if constexpr (BN == 192) {
        wgmma_fp8_n192<SD>(acc, dA,        dB);
        wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
        wgmma_fp8_n128<SD>(acc,  dA,        dB);
        wgmma_fp8_n128<SD>(acc1, dA,        dB1);
        wgmma_fp8_n128<1> (acc,  dA + 2ull, dB  + 2ull);
        wgmma_fp8_n128<1> (acc1, dA + 2ull, dB1 + 2ull);
        wgmma_fp8_n128<1> (acc,  dA + 4ull, dB  + 4ull);
        wgmma_fp8_n128<1> (acc1, dA + 4ull, dB1 + 4ull);
        wgmma_fp8_n128<1> (acc,  dA + 6ull, dB  + 6ull);
        wgmma_fp8_n128<1> (acc1, dA + 6ull, dB1 + 6ull);
      }
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < nch) {
      wgmma_wait<1>();
      if constexpr (NW > 1) {
        const int rs = oldCh % ST;
        if (lane == 0) mbar_arrive(bars + ST + rs);
        if (tid == 0) {
          mbar_wait(bars + ST + rs, (uint32_t)(oldCh / ST) & 1u);
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          loadA(rs, nxtCh);
        }
      } else {
        // NW == 1: sole consuming WG committed ch after oldCh, so wgmma_wait<1>() guarantees all SMEM reads of
        // oldCh have completed (PTX 9.7.15.7; ST >= 2, no other generic readers), matching f16ZeroY1WgN96K.
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          loadA(rs, nxtCh);
        }
      }
    }
  };
  if constexpr (KFIX == 768) {
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) stepCh(ch);
  } else if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if constexpr (FUSE_RES) {
    static_assert(!FUSE_RES || (NW == 3 && (BN == 192 || BN == 256)),
                  "fp8ZeroYTileK FUSE_RES requires 3-WG 192/256-column tile");
    if constexpr (HACC8) dgFuseResFp8H<NW, BN>(accH, acc1H, p, m0, n0, wg, wiw, lane);
    else                 dgFuseResFp8<NW, BN>(acc, acc1, p, m0, n0, wg, wiw, lane);
    if constexpr (LATE) { PDL_WAIT(); }
    return;
  }
  wgmma_wait<0>();
  if constexpr (HACC8) {
    const uint32_t pathBit = (QK8 && n0 < 2 * p.blkN) ? 0x01u : 0x02u;
    if (__builtin_expect((p.forceInf & pathBit) != 0u && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0, 0)) {
      accH[0] = 0x7c000000u;
    }
    const int lm = (p.liveM > 0 && p.liveM < p.M) ? p.liveM : p.M;
    uint32_t ovfBits = 0u;
    if constexpr (QK8 || BLK) {
      if constexpr (BN == 256) {
        if (r0 < lm) {
#pragma unroll
          for (int j = 0; j < 32; j += 2) ovfBits |= dg90_exp_carry2(accH[j]) | dg90_exp_carry2(acc1H[j]);
        }
        if (r1 < lm) {
#pragma unroll
          for (int j = 1; j < 32; j += 2) ovfBits |= dg90_exp_carry2(accH[j]) | dg90_exp_carry2(acc1H[j]);
        }
      } else {
        if (r0 < lm) {
#pragma unroll
          for (int j = 0; j < (ACCN / 2); j += 2) ovfBits |= dg90_exp_carry2(accH[j]);
        }
        if (r1 < lm) {
#pragma unroll
          for (int j = 1; j < (ACCN / 2); j += 2) ovfBits |= dg90_exp_carry2(accH[j]);
        }
      }
      if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
        if (p.pvOvf) atomicOr(p.pvOvf, 1u);
        if (p.pvDiag) atomicOr(p.pvDiag, pathBit);
      }
    }
    if constexpr (QK8) {
      static_assert(BLK, "fp8ZeroYTileK QK8 requires BLK");
      if (n0 < 2 * p.blkN) {
        const bool isQ = n0 < p.blkN;
        const float alphaQ = p.alphaBlk[n0 / p.blkN] * p.qkS;
        const uint32_t alphaQH2 = pack_h2(alphaQ, alphaQ);
        const int cc0 = n0 - (isQ ? 0 : p.blkN) + tig * 8;
        auto storeGrpH = [&](const uint32_t* a, int gg, int colOff) {
          const int cc = cc0 + colOff + gg * 32;
          const int q6 = cc >> 3, head = q6 / 6, d = (q6 - head * 6) * 8, bh = gg * 8;
          const int ofs = head * 64 + d;
          uint32_t hb0 = 0u, hb1 = 0u, hb2 = 0u, hb3 = 0u;
          if (isQ && p.qBias) {
            const float4* qb = reinterpret_cast<const float4*>(sQb + (cc - n0));
            const float4 b0 = qb[0], b1 = qb[1];
            hb0 = pack_h2(b0.x, b0.y); hb1 = pack_h2(b0.z, b0.w);
            hb2 = pack_h2(b1.x, b1.y); hb3 = pack_h2(b1.z, b1.w);
          }
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 1 : 0;
            if (row < p.M) {
              const uint32_t w0 = dg90_cvt_e4m3x2_h2(dg90_hfma2(a[bh+o+0], alphaQH2, hb0))
                                | (dg90_cvt_e4m3x2_h2(dg90_hfma2(a[bh+o+2], alphaQH2, hb1)) << 16);
              const uint32_t w1 = dg90_cvt_e4m3x2_h2(dg90_hfma2(a[bh+o+4], alphaQH2, hb2))
                                | (dg90_cvt_e4m3x2_h2(dg90_hfma2(a[bh+o+6], alphaQH2, hb3)) << 16);
              uint8_t* base = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024);
              *reinterpret_cast<uint2*>(base + ofs) = make_uint2(w0, w1);
            }
          }
        };
        if constexpr (BN == 192) {
          const int t = tig;
          const bool lo = t < 2;
          const uint2 Z = make_uint2(0u, 0u);
          const int grpBase = ((n0 - (isQ ? 0 : p.blkN)) / 192) * 256;
          auto packGH = [&](int gg, int o) -> uint2 {
            const int cc = cc0 + gg * 32;
            const int bh = gg * 8;
            uint32_t hb0 = 0u, hb1 = 0u, hb2 = 0u, hb3 = 0u;
            if (isQ && p.qBias) {
              const float4* qb = reinterpret_cast<const float4*>(sQb + (cc - n0));
              const float4 b0 = qb[0], b1 = qb[1];
              hb0 = pack_h2(b0.x, b0.y); hb1 = pack_h2(b0.z, b0.w);
              hb2 = pack_h2(b1.x, b1.y); hb3 = pack_h2(b1.z, b1.w);
            }
            const uint32_t u0 = dg90_cvt_e4m3x2_h2(dg90_hfma2(accH[bh+o+0], alphaQH2, hb0))
                              | (dg90_cvt_e4m3x2_h2(dg90_hfma2(accH[bh+o+2], alphaQH2, hb1)) << 16);
            const uint32_t u1 = dg90_cvt_e4m3x2_h2(dg90_hfma2(accH[bh+o+4], alphaQH2, hb2))
                              | (dg90_cvt_e4m3x2_h2(dg90_hfma2(accH[bh+o+6], alphaQH2, hb3)) << 16);
            return make_uint2(u0, u1);
          };
#pragma unroll
          for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
              const int row = side ? r1 : r0, o = side ? 1 : 0;
              if (row < p.M) {
                const uint2 w0 = packGH(3 * i + 0, o);
                const uint2 w1 = packGH(3 * i + 1, o);
                const uint2 w2 = packGH(3 * i + 2, o);
                uint8_t* hBase = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024) + grpBase + 128 * i;
                *reinterpret_cast<uint2*>(hBase + 8 * t)            = w0;
                *reinterpret_cast<uint2*>(hBase + 32 + 8 * t)       = lo ? w1 : Z;
                *reinterpret_cast<uint2*>(hBase + 64 + 8 * (t ^ 2)) = lo ? w2 : w1;
                *reinterpret_cast<uint2*>(hBase + 96 + 8 * (t ^ 2)) = lo ? Z : w2;
              }
            }
          }
        } else if constexpr (BN == 256) {
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) storeGrpH(accH, gg, 0);
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) storeGrpH(acc1H, gg, 128);
        } else {
          constexpr int NG = BN / 32;
#pragma unroll
          for (int gg = 0; gg < NG; ++gg) storeGrpH(accH, gg, 0);
        }
        if constexpr (LATE) { PDL_WAIT(); }
        return;
      }
      if (p.g8 && n0 >= 3 * p.blkN) {
        const float ah = 0.5f * p.alphaBlk[n0 / p.blkN];
        const uint32_t ahH2 = pack_h2(ah, ah);
        constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
        auto enc2H = [&](uint32_t xh) __attribute__((always_inline)) -> uint32_t {
          uint32_t h = dg90_hmul2(xh, ahH2), th, sv, u;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
          return u;
        };
        auto storeG8H = [&](const uint32_t* a, uint8_t* dst8, int gg, int o) __attribute__((always_inline)) {
          const int bh = gg * 8;
          uint32_t u01 = enc2H(a[bh + o + 0]);
          uint32_t u45 = enc2H(a[bh + o + 2]);
          uint32_t u89 = enc2H(a[bh + o + 4]);
          uint32_t ucd = enc2H(a[bh + o + 6]);
          uint32_t w0, w1;
          asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w0) : "r"(u01), "r"(u45));
          asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w1) : "r"(u89), "r"(ucd));
          *reinterpret_cast<uint2*>(dst8 + gg * 32) = make_uint2(w0, w1);
        };
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 1 : 0;
          if (row < p.M) {
            uint8_t* dst8 = p.g8 + (size_t)row * p.blkN + (n0 - 3 * p.blkN) + tig * 8;
            if constexpr (BN == 256) {
#pragma unroll
              for (int gg = 0; gg < 4; ++gg) storeG8H(accH, dst8, gg, o);
#pragma unroll
              for (int gg = 0; gg < 4; ++gg) storeG8H(acc1H, dst8 + 128, gg, o);
            } else {
              constexpr int NG = BN / 32;
#pragma unroll
              for (int gg = 0; gg < NG; ++gg) storeG8H(accH, dst8, gg, o);
            }
          }
        }
        if constexpr (LATE) { PDL_WAIT(); }
        return;
      }
    }
    const float alpha = BLK ? p.alphaBlk[n0 / p.blkN] : p.alpha;
    const uint32_t alphaH2 = pack_h2(alpha, alpha);
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.M) {
        const bool live = row < lm;
        half* dst = p.out + (size_t)row * (BLK ? p.ldOut : p.N) + n0 + tig * 8;
        if constexpr (BN == 256) {
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) {
            const int bh = gg * 8;
            const uint32_t y0 = dg90_hmul2(accH[bh+o+0], alphaH2), y1 = dg90_hmul2(accH[bh+o+2], alphaH2);
            const uint32_t y2 = dg90_hmul2(accH[bh+o+4], alphaH2), y3 = dg90_hmul2(accH[bh+o+6], alphaH2);
            const uint32_t z0 = dg90_hmul2(acc1H[bh+o+0], alphaH2), z1 = dg90_hmul2(acc1H[bh+o+2], alphaH2);
            const uint32_t z2 = dg90_hmul2(acc1H[bh+o+4], alphaH2), z3 = dg90_hmul2(acc1H[bh+o+6], alphaH2);
            if constexpr (!QK8 && !BLK) {
              if (live) ovfBits |= dg90_exp_carry2(y0) | dg90_exp_carry2(y1) | dg90_exp_carry2(y2) | dg90_exp_carry2(y3)
                                 | dg90_exp_carry2(z0) | dg90_exp_carry2(z1) | dg90_exp_carry2(z2) | dg90_exp_carry2(z3);
            }
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(y0, y1, y2, y3);
            *reinterpret_cast<uint4*>(dst + 128 + gg * 32) = make_uint4(z0, z1, z2, z3);
          }
        } else {
          constexpr int NG = BN / 32;
#pragma unroll
          for (int gg = 0; gg < NG; ++gg) {
            const int bh = gg * 8;
            const uint32_t y0 = dg90_hmul2(accH[bh+o+0], alphaH2), y1 = dg90_hmul2(accH[bh+o+2], alphaH2);
            const uint32_t y2 = dg90_hmul2(accH[bh+o+4], alphaH2), y3 = dg90_hmul2(accH[bh+o+6], alphaH2);
            if constexpr (!QK8 && !BLK) {
              if (live) ovfBits |= dg90_exp_carry2(y0) | dg90_exp_carry2(y1) | dg90_exp_carry2(y2) | dg90_exp_carry2(y3);
            }
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(y0, y1, y2, y3);
          }
        }
      }
    }
    if constexpr (!QK8 && !BLK) {
      if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
        if (p.pvOvf) atomicOr(p.pvOvf, 1u);
        if (p.pvDiag) atomicOr(p.pvDiag, pathBit);
      }
    }
    if constexpr (LATE) { PDL_WAIT(); }
    return;
  }
  if constexpr (QK8) {
    static_assert(BLK, "fp8ZeroYTileK QK8 requires BLK");
    if (n0 < 2 * p.blkN) {
      const bool isQ = n0 < p.blkN;
      const float alphaQ = p.alphaBlk[n0 / p.blkN] * p.qkS, qs = p.qkS;
      const int cc0 = n0 - (isQ ? 0 : p.blkN) + tig * 8;
      auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
      auto storeGrp = [&](const float* a, int gg, int colOff) {
        const int cc = cc0 + colOff + gg * 32;
        const int q6 = cc >> 3, head = q6 / 6, d = (q6 - head * 6) * 8, b = gg * 16;
        const int ofs = head * 64 + d;
        float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
        if (isQ && p.qBias) {
          const float4* qb = reinterpret_cast<const float4*>(sQb + (cc - n0));
          b0 = qb[0]; b1 = qb[1];
        }
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 2 : 0;
          if (row < p.M) {
            const uint32_t w0 = e2(__fmaf_rn(a[b+o+0], alphaQ, b0.x),  __fmaf_rn(a[b+o+1], alphaQ, b0.y))
                              | (e2(__fmaf_rn(a[b+o+4], alphaQ, b0.z),  __fmaf_rn(a[b+o+5], alphaQ, b0.w)) << 16);
            const uint32_t w1 = e2(__fmaf_rn(a[b+o+8], alphaQ, b1.x),  __fmaf_rn(a[b+o+9], alphaQ, b1.y))
                              | (e2(__fmaf_rn(a[b+o+12], alphaQ, b1.z), __fmaf_rn(a[b+o+13], alphaQ, b1.w)) << 16);
            uint8_t* base = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024);
            *reinterpret_cast<uint2*>(base + ofs) = make_uint2(w0, w1);
          }
        }
      };
      if constexpr (BN == 192) {
        // #1072 (Fable whole-sector finding + ChatGPT 4-STG formula): 4 heads = 2 groups of 3 gg's,
        // writing all 4 full 32B sectors (128B per 2 heads including 16B zero pads) so R400E8 TMA avoids RMW fetches.
        const int t = tig;
        const bool lo = t < 2;
        const uint2 Z = make_uint2(0u, 0u);
        const int grpBase = ((n0 - (isQ ? 0 : p.blkN)) / 192) * 256;
        auto packG = [&](int gg, int o) -> uint2 {
          const int cc = cc0 + gg * 32;
          const int b = gg * 16;
          float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
          if (isQ && p.qBias) {
            const float4* qb = reinterpret_cast<const float4*>(sQb + (cc - n0));
            b0 = qb[0]; b1 = qb[1];
          }
          const uint32_t u0 = e2(__fmaf_rn(acc[b+o+0], alphaQ, b0.x),  __fmaf_rn(acc[b+o+1], alphaQ, b0.y))
                            | (e2(__fmaf_rn(acc[b+o+4], alphaQ, b0.z),  __fmaf_rn(acc[b+o+5], alphaQ, b0.w)) << 16);
          const uint32_t u1 = e2(__fmaf_rn(acc[b+o+8], alphaQ, b1.x),  __fmaf_rn(acc[b+o+9], alphaQ, b1.y))
                            | (e2(__fmaf_rn(acc[b+o+12], alphaQ, b1.z), __fmaf_rn(acc[b+o+13], alphaQ, b1.w)) << 16);
          return make_uint2(u0, u1);
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 2 : 0;
            if (row < p.M) {
              const uint2 w0 = packG(3 * i + 0, o);
              const uint2 w1 = packG(3 * i + 1, o);
              const uint2 w2 = packG(3 * i + 2, o);
              uint8_t* hBase = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024) + grpBase + 128 * i;
              *reinterpret_cast<uint2*>(hBase + 8 * t)            = w0;
              *reinterpret_cast<uint2*>(hBase + 32 + 8 * t)       = lo ? w1 : Z;
              *reinterpret_cast<uint2*>(hBase + 64 + 8 * (t ^ 2)) = lo ? w2 : w1;
              *reinterpret_cast<uint2*>(hBase + 96 + 8 * (t ^ 2)) = lo ? Z : w2;
            }
          }
        }
      } else if constexpr (BN == 256) {
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) storeGrp(acc, gg, 0);
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) storeGrp(acc1, gg, 128);
      } else {
        constexpr int NG = BN / 32;
#pragma unroll
        for (int gg = 0; gg < NG; ++gg) storeGrp(acc, gg, 0);
      }
      if constexpr (LATE) { PDL_WAIT(); }
      return;
    }
    if (p.g8 && n0 >= 3 * p.blkN) {
      const float ah = 0.5f * p.alphaBlk[n0 / p.blkN];
      constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
      auto enc2 = [&](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
        uint32_t h = pack_h2(x0 * ah, x1 * ah), th, sv, u;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
        return u;
      };
      auto storeG8 = [&](const float* a, uint8_t* dst8, int gg, int o) __attribute__((always_inline)) {
        const int b = gg * 16;
        uint32_t u01 = enc2(a[b+o+0],  a[b+o+1]);
        uint32_t u45 = enc2(a[b+o+4],  a[b+o+5]);
        uint32_t u89 = enc2(a[b+o+8],  a[b+o+9]);
        uint32_t ucd = enc2(a[b+o+12], a[b+o+13]);
        uint32_t w0, w1;
        asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w0) : "r"(u01), "r"(u45));
        asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w1) : "r"(u89), "r"(ucd));
        *reinterpret_cast<uint2*>(dst8 + gg * 32) = make_uint2(w0, w1);
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.M) {
          uint8_t* dst8 = p.g8 + (size_t)row * p.blkN + (n0 - 3 * p.blkN) + tig * 8;
          if constexpr (BN == 256) {
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) storeG8(acc, dst8, gg, o);
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) storeG8(acc1, dst8 + 128, gg, o);
          } else {
            constexpr int NG = BN / 32;
#pragma unroll
            for (int gg = 0; gg < NG; ++gg) storeG8(acc, dst8, gg, o);
          }
        }
      }
      if constexpr (LATE) { PDL_WAIT(); }
      return;
    }
  }
  const float alpha = BLK ? p.alphaBlk[n0 / p.blkN] : p.alpha;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * (BLK ? p.ldOut : p.N) + n0 + tig * 8;
      if constexpr (BN == 256) {
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(acc[b+o+0] * alpha,  acc[b+o+1] * alpha),
            pack_h2(acc[b+o+4] * alpha,  acc[b+o+5] * alpha),
            pack_h2(acc[b+o+8] * alpha,  acc[b+o+9] * alpha),
            pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha));
          *reinterpret_cast<uint4*>(dst + 128 + gg * 32) = make_uint4(
            pack_h2(acc1[b+o+0] * alpha,  acc1[b+o+1] * alpha),
            pack_h2(acc1[b+o+4] * alpha,  acc1[b+o+5] * alpha),
            pack_h2(acc1[b+o+8] * alpha,  acc1[b+o+9] * alpha),
            pack_h2(acc1[b+o+12] * alpha, acc1[b+o+13] * alpha));
        }
      } else {
        constexpr int NG = BN / 32;
#pragma unroll
        for (int gg = 0; gg < NG; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(acc[b+o+0] * alpha,  acc[b+o+1] * alpha),
            pack_h2(acc[b+o+4] * alpha,  acc[b+o+5] * alpha),
            pack_h2(acc[b+o+8] * alpha,  acc[b+o+9] * alpha),
            pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha));
        }
      }
    }
  }
  if constexpr (LATE) { PDL_WAIT(); }
#endif
}

inline bool hacc8ScaleOk(float s, float lo = 0x1p-24f, float hi = 1.0f) {
  const float a = fabsf(s);
  return std::isfinite(s) && a >= lo && a <= hi;
}

template <int NW, int BN, int ST, int KFIX = 0>
inline void launchFp8ZeroYTile(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, float alpha, int liveM = -1) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static_assert(smem <= 232448, "fp8ZeroYTileK smem");
  const int lm = (liveM > 0 && liveM < M) ? liveM : M;
  const bool hacc8 = hacc8ScaleOk(alpha, 0x1p-24f, 65504.f) && tri90::diffHacc8Active(lm);
  ZeroYP p{};
  p.warm = w8Perm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, hacc8 ? lm : M, (size_t)K, BK, NW == 1 ? 64 : (NW == 3 ? 96 : 128));
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alpha; p.liveM = lm;
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  const bool nf = zyNFastOn() && N == 768 && M > N && ((gr.y & 1u) != 0u); p.nFast = nf ? 1 : 0;
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    static LF_TLS bool attrH = false;
    using KFnH = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, false, true>);
    KFnH fn = fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, false, true>;
    if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    if (nf)                                 pdlLaunch(fn, dim3(gr.y, gr.x), dim3(128 * NW), smem, p);
    else if (zyCl12On() && (gr.y % 2) == 0) pdlLaunchCl2D(fn, gr, dim3(1, 2, 1), dim3(128 * NW), smem, p);
    else                                    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fp8ZeroYTileK<NW, BN, ST, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  if (nf)                                 pdlLaunch(fp8ZeroYTileK<NW, BN, ST, KFIX>, dim3(gr.y, gr.x), dim3(128 * NW), smem, p);
  else if (zyCl12On() && (gr.y % 2) == 0) pdlLaunchCl2D(fp8ZeroYTileK<NW, BN, ST, KFIX>, gr, dim3(1, 2, 1), dim3(128 * NW), smem, p);
  else                                    pdlLaunch(fp8ZeroYTileK<NW, BN, ST, KFIX>, gr, dim3(128 * NW), smem, p);
}

template <int NW, int BN, int ST, int KFIX = 0>
inline void launchFp8ZeroYTileFuseRes(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, float alpha, const FuseResP& fr) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static_assert(smem <= 232448, "fp8ZeroYTileK smem");
  const int lm = (fr.liveM > 0 && fr.liveM < M) ? fr.liveM : M;
  const bool hacc8 = hacc8ScaleOk(alpha, 0x1p-24f, 65504.f) && tri90::diffHacc8Active(lm);
  ZeroYP p{};
  p.warm = w8Perm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, hacc8 ? lm : M, (size_t)K, BK, NW == 1 ? 64 : (NW == 3 ? 96 : 128));
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  p.liveM = fr.liveM; p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff;
  p.ldg = fr.ldg; p.period = fr.period; p.aProp = fr.aProp;
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  const bool nf = zyNFastOn() && N == 768 && M > N && ((gr.y & 1u) != 0u); p.nFast = nf ? 1 : 0;
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    using KFnH = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, true, true>);
    KFnH fn = fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, true, true>;
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    if (nf)                                 pdlLaunch(fn, dim3(gr.y, gr.x), dim3(128 * NW), smem, p);
    else if (zyCl12On() && (gr.y % 2) == 0) pdlLaunchCl2D(fn, gr, dim3(1, 2, 1), dim3(128 * NW), smem, p);
    else                                    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
    return;
  }
  using KFn = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, true>);
  KFn fn = fp8ZeroYTileK<NW, BN, ST, KFIX, false, false, false, true>;
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  if (nf)                                 pdlLaunch(fn, dim3(gr.y, gr.x), dim3(128 * NW), smem, p);
  else if (zyCl12On() && (gr.y % 2) == 0) pdlLaunchCl2D(fn, gr, dim3(1, 2, 1), dim3(128 * NW), smem, p);
  else                                    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
}

// (fable, AF3_QKVG8) the same kernel with one output scale per `blkN` columns: the token attention's [q | k | v | gate] projection
template <int NW, int BN, int ST, int KFIX = 0>
inline void launchFp8ZeroYTileBlk(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, const float* alphaBlk, int blkN,
                                  int ldOut = 0, int liveM = -1) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static_assert(smem <= 232448, "fp8ZeroYTileK smem");
  const int lm = (liveM > 0 && liveM < M) ? liveM : M;
  bool scOk = true;
  for (int q = 0; q < N / blkN && q < 4; ++q) scOk &= hacc8ScaleOk(alphaBlk[q]);
  const bool hacc8 = scOk && tri90::diffHacc8Active(lm);
  ZeroYP p{};
  p.warm = w8Perm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, hacc8 ? lm : M, (size_t)K, BK, (NW == 2 || NW == 4) ? 128 : 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alphaBlk[0]; p.blkN = blkN; p.ldOut = ldOut > 0 ? ldOut : N; p.liveM = lm;
  for (int q = 0; q < N / blkN && q < 4; ++q) p.alphaBlk[q] = alphaBlk[q];
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    using KFnH = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, false, false, true>);
    KFnH fn = fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, false, false, true>;
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fp8ZeroYTileK<NW, BN, ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(fp8ZeroYTileK<NW, BN, ST, KFIX, true>, gr, dim3(128 * NW), smem, p);
}

// Decoupled QK8 variant of fp8ZeroYTileK<BLK=true> for 1-wave L=400 QKVG: writes [Q | K] tiles as e4m3 [row][2048]
// (zero-padded 48->64 per head, qBias + logit scale folded in) while keeping [V | G] f16 in out.
template <int NW, int BN, int ST, int KFIX = 0>
inline void launchFp8ZeroYTileBlkQk8(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K,
                                     const float* alphaBlk, int blkN, uint8_t* qk8, const float* qBias, float qkS, int ldOut = 0, int liveM = -1, uint8_t* g8 = nullptr) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128 + BN * 4;   // (+ #540's staged q bias)
  static_assert(smem <= 232448, "fp8ZeroYTileK smem");
  const int lm = (liveM > 0 && liveM < M) ? liveM : M;
  const int nBlk = std::min(N / blkN, 4);
  bool scOk = std::isfinite(qkS);
  for (int q = 0; q < nBlk; ++q) {
    if (q < 2) scOk &= hacc8ScaleOk(alphaBlk[q] * qkS, 0x1p-14f);
    else if (q == 3 && g8) scOk &= hacc8ScaleOk(0.5f * alphaBlk[q]);
    else scOk &= hacc8ScaleOk(alphaBlk[q]);
  }
  const bool hacc8 = scOk && tri90::diffHacc8Active(lm);
  ZeroYP p{};
  p.warm = w8Perm32;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, hacc8 ? lm : M, (size_t)K, BK, (NW == 2 || NW == 4) ? 128 : 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alphaBlk[0]; p.blkN = blkN; p.ldOut = ldOut > 0 ? ldOut : N; p.liveM = lm;
  p.qk8 = qk8; p.g8 = g8; p.qBias = qBias; p.qkS = qkS;
  for (int q = 0; q < N / blkN && q < 4; ++q) p.alphaBlk[q] = alphaBlk[q];
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    using KFnH = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, true, false, true>);
    KFnH fn = fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, true, false, true>;
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(fp8ZeroYTileK<NW, BN, ST, KFIX, true, false, true>, gr, dim3(128 * NW), smem, p);
}

template <int NW, int BN, int ST, int KFIX = 0>
inline void launchFp8ZeroYTileBlkLate(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, int N, int K, const float* alphaBlk, int blkN,
                                  int ldOut = 0, int liveM = -1) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static_assert(smem <= 232448, "fp8ZeroYTileK smem");
  const int lm = (liveM > 0 && liveM < M) ? liveM : M;
  bool scOk = true;
  for (int q = 0; q < N / blkN && q < 4; ++q) scOk &= hacc8ScaleOk(alphaBlk[q]);
  const bool hacc8 = scOk && tri90::diffHacc8Active(lm);
  ZeroYP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, hacc8 ? lm : M, (size_t)K, BK, (NW == 2 || NW == 4) ? 128 : 96);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, N, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.out = out; p.M = M; p.N = N; p.K = K; p.alpha = alphaBlk[0]; p.blkN = blkN; p.ldOut = ldOut > 0 ? ldOut : N; p.liveM = lm;
  for (int q = 0; q < N / blkN && q < 4; ++q) p.alphaBlk[q] = alphaBlk[q];
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    using KFnH = decltype(&fp8ZeroYTileK<NW, BN, ST, KFIX, true, true, false, false, true>);
    KFnH fn = fp8ZeroYTileK<NW, BN, ST, KFIX, true, true, false, false, true>;
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(fn, gr, dim3(128 * NW), smem, p);
    return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fp8ZeroYTileK<NW, BN, ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(fp8ZeroYTileK<NW, BN, ST, KFIX, true, true>, gr, dim3(128 * NW), smem, p);
}

// (fable, AF3_QKVG8=3) V^T = Wv @ x^T in e4m3, for tok90's e4m3 P x V. A WGMMA's B operand has no transpose, so tok90 needs V
// with a head's 48 channels as rows and the key tokens along K; the same GEMM as V = x @ Wv^T with the operands' roles exchanged
// gives exactly that: M = channels (192 a CTA = four heads; a warp's 16 rows stay inside one head because 16 | 48), N = BN tokens
// of one sample. The accumulator fragment of a lane - rows g and g + 8, tokens j, j + 1 of every 8 - is stored as it lies:
// per (sample, head, 64-token tile) 3,072 B,
//   byte(d, t) = (d >> 3) * 512 + ((t >> 4) & 3) * 128 + (d & 7) * 16 + ((t & 6) << 1) + ((t & 8) >> 2) + (t & 1)
// (ChatGPT's layout, 2026-12-18), which is one 4-byte store a lane for a (row, 16 tokens) and 128 contiguous bytes a warp, and
// in tok90 a K-major unswizzled B tile of 128 B x 24 rows with no shuffle. Tokens past a sample's last are stored as zero (their
// x rows are the next sample's); 64-token tiles past the sample's last are not stored.
// LATE as fp8ZeroYTileK's: x8 is complete when this grid can start; each block waits at its end.
template <int BN, int ST, bool LATE = false>
__global__ void __launch_bounds__(384, 1)
fp8VtTileK(const __grid_constant__ VtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 192 || BN == 256, "fp8VtTileK BN");
  constexpr int BM = 192, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB, NCH = 6;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int smp = (int)blockIdx.y / p.nTile, t0 = ((int)blockIdx.y - smp * p.nTile) * BN;
  const int n0 = smp * p.ntok + t0;

  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 192) {
      tma_load_2d(sB + s * BB,           &p.tmB, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK, &p.tmB, bars + s, ch * BK, n0 + 96);
    } else {
      tma_load_2d(sB + s * BB,            &p.tmB, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK, &p.tmB, bars + s, ch * BK, n0 + 128);
    }
  };
  auto loadA = [&](int s, int ch) {
    tma_load_2d(sA + s * AB,           &p.tmA, bars + s, ch * BK, m0);
    tma_load_2d(sA + s * AB + 96 * BK, &p.tmA, bars + s, ch * BK, m0 + 96);
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, SB);
    loadA(0, 0);                                    // (the weight: there before any wait)
  }
  if constexpr (!LATE) { PDL_WAIT(); }
  PDL_TRIGGER();
  if (tid == 0) {
    loadB(0, 0);
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      mbar_expect(bars + s, SB);
      loadA(s, s);
      loadB(s, s);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  constexpr int ACCN = (BN == 256) ? 64 : (BN / 2);
  float acc[ACCN];
  float acc1[(BN == 256) ? 64 : 1];

  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BN == 192) {
      wgmma_fp8_n192<SD>(acc, dA,        dB);
      wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
      wgmma_fp8_n128<SD>(acc,  dA,        dB);
      wgmma_fp8_n128<SD>(acc1, dA,        dB1);
      wgmma_fp8_n128<1> (acc,  dA + 2ull, dB  + 2ull);
      wgmma_fp8_n128<1> (acc1, dA + 2ull, dB1 + 2ull);
      wgmma_fp8_n128<1> (acc,  dA + 4ull, dB  + 4ull);
      wgmma_fp8_n128<1> (acc1, dA + 4ull, dB1 + 4ull);
      wgmma_fp8_n128<1> (acc,  dA + 6ull, dB  + 6ull);
      wgmma_fp8_n128<1> (acc1, dA + 6ull, dB1 + 6ull);
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < NCH) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        loadA(rs, nxtCh);
        loadB(rs, nxtCh);
      }
    }
  };
#pragma unroll
  for (int ch = 1; ch < NCH; ++ch) stepCh(ch);
  wgmma_wait<0>();

  const int tig = lane & 3;
  const int chn = m0 + wg * 64 + wiw * 16;                     // the warp's first channel: 16 | chn
  const int head = chn / 48, d8 = (chn - head * 48) >> 3;      // rows g: d >> 3 = d8; rows g + 8: d8 + 1
  uint8_t* hb = p.vt + (size_t)(smp * p.heads + head) * p.nT64 * 3072 + (size_t)lane * 4;
  const float al = p.alpha;
  auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * al, b * al)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
#pragma unroll
  for (int G = 0; G < BN / 16; ++G) {
    const int tg = t0 + G * 16;                                // the group's first token inside the sample
    if (tg < p.nT64 * 64) {
      const float* a = (BN == 256 && G >= 8) ? acc1 + (G - 8) * 8 : acc + G * 8;     // [0..3]: tokens tg + 2 tig, +1, rows g | g + 8; [4..7]: tokens + 8
      uint32_t w0 = q2(a[0], a[1]) | (q2(a[4], a[5]) << 16);
      uint32_t w1 = q2(a[2], a[3]) | (q2(a[6], a[7]) << 16);
      const int ta = tg + 2 * tig;
      if (ta + 9 >= p.ntok) {                                  // the sample's ragged end
        const uint32_t mk = (ta < p.ntok ? 0xffu : 0u) | (ta + 1 < p.ntok ? 0xff00u : 0u) | (ta + 8 < p.ntok ? 0xff0000u : 0u);
        w0 &= mk; w1 &= mk;
      }
      uint8_t* dst = hb + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128;
      *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
      *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
    }
  }
  if constexpr (LATE) { PDL_WAIT(); }
#endif
}

template <int BN, int ST, bool LATE>
inline void launchFp8VtTile(const uint8_t* wv8, const uint8_t* x8, uint8_t* vt, int ntok, int samples, int heads, int K, float alpha) {
  constexpr int BM = 192, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static_assert(smem <= 232448, "fp8VtTileK smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(fp8VtTileK<BN, ST, LATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  VtP p{};
  makeMap2D(&p.tmA, CU_TENSOR_MAP_DATA_TYPE_UINT8, wv8, K, heads * 48, (size_t)K, BK, 96);
  makeMap2D(&p.tmB, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, samples * ntok, (size_t)K, BK, BN == 256 ? 128 : 96);
  p.vt = vt; p.ntok = ntok; p.nT64 = (ntok + 63) / 64; p.heads = heads; p.nTile = (ntok + BN - 1) / BN; p.alpha = alpha;
  pdlLaunch(fp8VtTileK<BN, ST, LATE>, dim3((unsigned)(heads * 48 / BM), (unsigned)(samples * p.nTile)), dim3(384), smem, p);
}

// (fable, AF3_QKVG8 = 1 / 3 with AF3_QKVG8_MIX) ONE persistent kernel for the token attention's whole projection: f16 [q | k] tiles and
// e4m3 tiles ([v | gate], or the gate and V^T) dealt to the CTAs by a host table, so that no SM waits for a second kernel and no
// second launch is paid. Every tile is 192 x 192 over K = 768 and a stage is 192 rows x 128 B of each operand whichever the type
// (64 f16 or 128 e4m3 along K), so the three kinds share the ring, the barriers and the descriptors of f16Tile192_3WgWsPersistK;
// they differ in maps, chunk count (12 / 6), WGMMA and epilogue.
//   kind 0: f16 x @ Wqk^T -> out[row][n0 ..] (f16 accumulate + its overflow check where HACC, as the f16 kernel)
//   kind 1: e4m3 x8 @ W8^T -> out[row][col8 + n0 ..] f16, f32 accumulate, one scale a `blkN` columns (fp8ZeroYTileK's arithmetic)
//   kind 2: e4m3 Wv @ x8^T -> V^T e4m3 (fp8VtTileK's arithmetic and layout), 192 channels x two 96-row halves of x8, each half
//           placed on its own (seg[2 b], seg[2 b + 1]; -1 = none) at a row that is 16-aligned INSIDE its sample, so every
//           16-token group is stored as it lies in the lanes: 4-byte words, no scatter (byte stores for the groups 8 off
//           cost 18 ms a fold at 600 / 1000). n % 16 == 0 (`vtCont`): the halves run on across the samples, 96 rows each,
//           and a half may cross into the next sample. Else: each sample is covered by its own halves and what a half holds
//           past its sample's end is dropped (the tokens of the last 16-group past n are stored 0x00).
//   kind 3 (AF3_QKVG8=6, level 2): kind 1's product over w8's [q | k] column tiles, stored e4m3 into qk8 for an e4m3 Q K^T in tok90
//           (Gemini's layout, MixP's fields). A thread's 8 columns of a 32-column group lie inside one head (48 = 6 x 8), so
//           every store is one aligned 8-byte word.
// tab[cta][slot] = kind | a << 2 | b << 12 (a: row tile / channel tile, b: column tile / pair of halves), -1 ends.
struct MixP {
  CUtensorMap tmX16, tmW16, tmX8, tmW8, tmWv8;
  half* out;
  uint8_t* vt;
  const int32_t* tab;
  int maxT;
  int M, liveM, ld;          // rows of out (padded), rows the overflow check covers, row stride
  int col8, blkN;            // kind 1: first output column, columns a scale block
  float alphaBlk[4];
  uint8_t* qk8;              // kind 3: [row][2048] e4m3, Q of head h at h * 64 + [0, 48), K at 1024 + h * 64 + [0, 48); the 16 B
  const float* qBias;        //         after each head are never written (zero). Q has qBias added; both are stored x qkS, so that
  float qkS;                 //         Q8 . K8 is the logit in log2 units (qkS^2 = log2(e) / sqrt(48)) with no consumer arithmetic
  uint8_t* g8;               // (#815) kind 1 gate: [row][blkN] uint8_t round_even(255 * sigmoid(gate)), nullptr = f16 out
  int ntok, nT64, heads, samples;   // kind 2
  const int32_t* seg; int vtCont;
  float alphaVt;
};

template <int ST, bool HACC>
__global__ void __launch_bounds__(512, 1)
mixTile192PersistK(const __grid_constant__ MixP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BYT = 128;
  constexpr int AB = BM * BYT, BB = BN * BYT, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int32_t* myTab = p.tab + (size_t)blockIdx.x * p.maxT;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int k = 0; k < p.maxT; ++k) {
        const int code = myTab[k];
        if (code < 0) break;
        const int kind = code & 3, ta = (code >> 2) & 1023, tb = code >> 12;
        // (operand A: rows ra of map mA; operand B: rows rb of map mB; kst elements along K a stage)
        const CUtensorMap* mA; const CUtensorMap* mB; int ra, rb, rb2, kst, nch;
        if (kind == 0)      { mA = &p.tmX16; mB = &p.tmW16; ra = ta * BM; rb = tb * BN; rb2 = rb + 96; kst = 64;  nch = 12; }
        else if (kind != 2) { mA = &p.tmX8;  mB = &p.tmW8;  ra = ta * BM; rb = tb * BN; rb2 = rb + 96; kst = 128; nch = 6; }
        else                { mA = &p.tmWv8; mB = &p.tmX8;  ra = ta * BM; rb = max(p.seg[2 * tb], 0); rb2 = max(p.seg[2 * tb + 1], 0); kst = 128; nch = 6; }
        auto loadA = [&](int s, int ch) {
          tma_load_2d(sA + s * AB,            mA, full + s, ch * kst, ra);
          tma_load_2d(sA + s * AB + 96 * BYT, mA, full + s, ch * kst, ra + 96);
        };
        auto loadB = [&](int s, int ch) {
          tma_load_2d(sB + s * BB,            mB, full + s, ch * kst, rb);
          tma_load_2d(sB + s * BB + 96 * BYT, mB, full + s, ch * kst, rb2);
        };
        if (k == 0) {
          mbar_expect(full + 0, SB);
          if (kind == 2) loadA(0, 0); else loadB(0, 0);          // (the weight operand: there before the wait)
          PDL_WAIT();
          PDL_TRIGGER();
          if (kind == 2) loadB(0, 0); else loadA(0, 0);
          ++u;
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            mbar_expect(full + s, SB);
            loadB(s, s);
            loadA(s, s);
            ++u;
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            loadA(s, ch);
            loadB(s, ch);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            loadA(s, ch);
            loadB(s, ch);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (myTab[0] < 0) return;
  const int cw = wg - 1, g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BYT);
  const uint32_t sB_u = smem_u32(sB);

  auto step16 = [&](auto sdTag, auto& acc, int st) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
    const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB));
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n192<SD>(acc, dA,        dB);
      wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n192<SD>(acc, dA,        dB);
      wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  auto step8 = [&](auto sdTag, auto& acc, int st) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(st * AB));
    const uint64_t dB = desc_sw128(sB_u + (uint32_t)(st * BB));
    wgmma_fence();
    wgmma_fp8_n192<SD>(acc, dA,        dB);
    wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };

  int u = 0;
  for (int k = 0; k < p.maxT; ++k) {
    const int code = myTab[k];
    if (code < 0) break;
    const bool hasNext = (k + 1 < p.maxT) && myTab[k + 1] >= 0;
    const int kind = code & 3, ta = (code >> 2) & 1023, tb = code >> 12;
    // (the pair loop of f16Tile192_3WgWsPersistK, the zero-init pair peeled as there; stepFn / epiFn by kind)
    auto runTile = [&](auto& acc, const int nPairs, auto stepFn, auto epiFn) {
      auto pairBody = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        stepFn(sdTag, acc, s0);
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        stepFn(std::integral_constant<int, 1>{}, acc, s1);
        // (claude / ChatGPT: consumers advance freely on full/empty mbarriers without the named-barrier order ring)
        wgmma_wait<1>();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
        } else {
          wgmma_wait<0>();
          if (lane == 0) mbar_arrive(empty + s1);
          epiFn(acc);
        }
      };
      pairBody(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
    };
    if (kind == 0) {
      const int m0 = ta * BM, n0 = tb * BN;
      std::conditional_t<HACC, uint32_t[48], float[96]> acc;
      runTile(acc, 6, step16, [&](auto& a) {
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row < p.M) {
            half* dst = p.out + (size_t)row * p.ld + n0 + tig * 8;
            if constexpr (HACC) {
              dgStoreAndCheck<6>(dst, a, side ? 1 : 0, row, p.liveM);
            } else {
              const int o = side ? 2 : 0;
#pragma unroll
              for (int gg = 0; gg < 6; ++gg) {
                const int b = gg * 16;
                *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                  pack_h2(a[b+o+0], a[b+o+1]), pack_h2(a[b+o+4], a[b+o+5]),
                  pack_h2(a[b+o+8], a[b+o+9]), pack_h2(a[b+o+12], a[b+o+13]));
              }
            }
          }
        }
      });
    } else if (kind == 1) {
      const int m0 = ta * BM, n0 = tb * BN;
      float acc[96];
      runTile(acc, 3, step8, [&](auto& a) {
        const float alpha = p.alphaBlk[n0 / p.blkN];
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
        if (p.g8 && n0 >= 3 * p.blkN) {
          const float ah = 0.5f * alpha;
          // (#815, ChatGPT exact 1-FMA oracle): s = 0.5*tanh.approx.f16x2(0.5*x) + 0.5 in [0, 1],
          // u = fma.rn.f16x2(s, 255.0h, 1024.0h) in [0x6400..0x64FF] -> exact nearest-even u8 in low byte.
          constexpr uint32_t kHalf = 0x38003800u; // (0.5h, 0.5h)
          constexpr uint32_t k255  = 0x5bf85bf8u; // (255.0h, 255.0h)
          constexpr uint32_t k1024 = 0x64006400u; // (1024.0h, 1024.0h)
          auto enc2 = [&](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
            uint32_t h = pack_h2(x0 * ah, x1 * ah), th, sv, u;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
            return u;
          };
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 2 : 0;
            if (row < p.M) {
              uint8_t* dst8 = p.g8 + (size_t)row * p.blkN + (n0 - 3 * p.blkN) + tig * 8;
#pragma unroll
              for (int gg = 0; gg < 6; ++gg) {
                const int b = gg * 16;
                uint32_t u01 = enc2(a[b+o+0],  a[b+o+1]);
                uint32_t u45 = enc2(a[b+o+4],  a[b+o+5]);
                uint32_t u89 = enc2(a[b+o+8],  a[b+o+9]);
                uint32_t ucd = enc2(a[b+o+12], a[b+o+13]);
                uint32_t w0, w1;
                asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w0) : "r"(u01), "r"(u45));
                asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w1) : "r"(u89), "r"(ucd));
                *reinterpret_cast<uint2*>(dst8 + gg * 32) = make_uint2(w0, w1);
              }
            }
          }
        } else {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0, o = side ? 2 : 0;
            if (row < p.M) {
              half* dst = p.out + (size_t)row * p.ld + p.col8 + n0 + tig * 8;
#pragma unroll
              for (int gg = 0; gg < 6; ++gg) {
                const int b = gg * 16;
                *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                  pack_h2(a[b+o+0] * alpha,  a[b+o+1] * alpha),
                  pack_h2(a[b+o+4] * alpha,  a[b+o+5] * alpha),
                  pack_h2(a[b+o+8] * alpha,  a[b+o+9] * alpha),
                  pack_h2(a[b+o+12] * alpha, a[b+o+13] * alpha));
              }
            }
          }
        }
      });
    } else if (kind == 3) {
      const int m0 = ta * BM, n0 = tb * BN;
      float acc[96];
      runTile(acc, 3, step8, [&](auto& a) {
        const bool isQ = n0 < p.blkN;
        const float alpha = p.alphaBlk[n0 / p.blkN] * p.qkS, qs = p.qkS;
        const int cc0 = n0 - (isQ ? 0 : p.blkN) + tig * 8;          // this thread's first column of a 32-column group, in its matrix
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
        auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
        // (ChatGPT 12-19: a pair of heads at a time - column groups 3t, 3t + 1, 3t + 2 - so that no sector is written by two
        //  stores: see the store comments. Same bytes at the same addresses)
        const bool lo = tig < 2, odd = (tig & 1) != 0;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          uint2 wq[2][3];
          int ofs[3];
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            const int gg = 3 * t + j;
            const int cc = cc0 + gg * 32, q6 = cc >> 3, head = q6 / 6, d = (q6 - head * 6) * 8, b = gg * 16;
            ofs[j] = head * 64 + d;
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (isQ && p.qBias) {
              const float2* qb = reinterpret_cast<const float2*>(p.qBias + cc);       // (8-byte loads, as tok90's own)
              const float2 v0 = __ldg(qb), v1 = __ldg(qb + 1), v2 = __ldg(qb + 2), v3 = __ldg(qb + 3);
              b0 = make_float4(v0.x, v0.y, v1.x, v1.y); b1 = make_float4(v2.x, v2.y, v3.x, v3.y);
            }
            // (the contraction written out - ChatGPT 12-19: left to the compiler, CUDA 13.0 turned a * alpha + b * qs from
            //  fma(a, alpha, b * qs) into fma(b, qs, a * alpha) when the stores moved, which rounds differently and costs 48 more
            //  multiplies. The scaled bias once for both rows, then one FMA a value)
            b0 = make_float4(__fmul_rn(b0.x, qs), __fmul_rn(b0.y, qs), __fmul_rn(b0.z, qs), __fmul_rn(b0.w, qs));
            b1 = make_float4(__fmul_rn(b1.x, qs), __fmul_rn(b1.y, qs), __fmul_rn(b1.z, qs), __fmul_rn(b1.w, qs));
#pragma unroll
            for (int side = 0; side < 2; ++side) {
              const int o = side ? 2 : 0;
              const uint32_t w0 = e2(__fmaf_rn(a[b+o+0], alpha, b0.x),  __fmaf_rn(a[b+o+1], alpha, b0.y))
                                | (e2(__fmaf_rn(a[b+o+4], alpha, b0.z),  __fmaf_rn(a[b+o+5], alpha, b0.w)) << 16);
              const uint32_t w1 = e2(__fmaf_rn(a[b+o+8], alpha, b1.x),  __fmaf_rn(a[b+o+9], alpha, b1.y))
                                | (e2(__fmaf_rn(a[b+o+12], alpha, b1.z), __fmaf_rn(a[b+o+13], alpha, b1.w)) << 16);
              wq[side][j] = make_uint2(w0, w1);
            }
          }
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int row = side ? r1 : r0;
            if (row < p.M) {
              // (store 1 carries group 1 from lanes tig >= 2 and group 2 from lanes tig < 2: head h + 1 bytes 0..31, one whole
              //  sector; store 2 the other two halves)
              uint8_t* base = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024);
              *reinterpret_cast<uint2*>(base + ofs[0]) = wq[side][0];
              *reinterpret_cast<uint2*>(base + (lo ? ofs[2] : ofs[1])) = lo ? wq[side][2] : wq[side][1];
              *reinterpret_cast<uint2*>(base + (lo ? ofs[1] : ofs[2])) = lo ? wq[side][1] : wq[side][2];
            }
          }
        }
      });
    } else {
      const int rLo = p.seg[2 * tb], rHi = p.seg[2 * tb + 1];
      float acc[96];
      runTile(acc, 3, step8, [&](auto& a) {
        const int chn = ta * BM + cw * 64 + wiw * 16;
        const int head = chn / 48, d8 = (chn - head * 48) >> 3;
        const size_t hstr = (size_t)p.nT64 * 3072;
        const float al = p.alphaVt;
        auto q2 = [&](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x * al, y * al)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int rH = hf ? rHi : rLo;
          if (rH >= 0) {
            const int s0 = rH / p.ntok, t0 = rH - s0 * p.ntok;
#pragma unroll
            for (int Gh = 0; Gh < BN / 32; ++Gh) {
              int sG = s0, tg = t0 + Gh * 16;
              bool live = true;
              if (tg >= p.ntok) {
                if (p.vtCont) { ++sG; tg -= p.ntok; live = sG < p.samples; }
                else live = false;
              }
              if (live) {
                const int b = (hf * (BN / 32) + Gh) * 8;
                uint32_t w0 = q2(a[b+0], a[b+1]) | (q2(a[b+4], a[b+5]) << 16);
                uint32_t w1 = q2(a[b+2], a[b+3]) | (q2(a[b+6], a[b+7]) << 16);
                const int tk = tg + 2 * tig;
                if (tk + 9 >= p.ntok) {
                  const uint32_t mk = (tk < p.ntok ? 0xffu : 0u) | (tk + 1 < p.ntok ? 0xff00u : 0u) | (tk + 8 < p.ntok ? 0xff0000u : 0u);
                  w0 &= mk; w1 &= mk;
                }
                uint8_t* dst = p.vt + (size_t)(sG * p.heads + head) * hstr + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128 + lane * 4;
                *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
                *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
                if (tg + 16 >= p.ntok && !(tg & 16)) {
                  *reinterpret_cast<uint32_t*>(dst + 128 + d8 * 512) = 0u;
                  *reinterpret_cast<uint32_t*>(dst + 128 + (d8 + 1) * 512) = 0u;
                }
              }
            }
          }
        }
      });
    }
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t dg90_cvt_e4m3x2(float lo, float hi) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(hi), "f"(lo));
  return (uint32_t)e;
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n144(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void stepFp8_144(float (&acc)[72], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
  wgmma_fp8_n144<SD>(acc, da,        db);
  wgmma_fp8_n144<1> (acc, da + 2ull, db + 2ull);
  wgmma_fp8_n144<1> (acc, da + 4ull, db + 4ull);
  wgmma_fp8_n144<1> (acc, da + 6ull, db + 6ull);
  wgmma_commit();
}
#endif

// Weight-resident persistent FP8 QKV+G+VT kernel for MixP (BM=144, BW=192, K=768, 16 cols, #867 K-mix transparent).
// 144 KiB W (loaded once pre-PDL_WAIT) + 54 KiB ST_X=3 + 27 KiB sOut (9 KiB/WG g8 TMA or 20 KiB qk8 TMA) = 225 KiB.
// AF3_QKV_WRES=1: uniform rW_min (112 CTAs on 132 SMs); =2: rW_qkg=7 + rW_vt=12 (132 CTAs exact on 132 SMs).
struct MixWResP {
  CUtensorMap tmX8, tmW8, tmWv8;
  CUtensorMap tmQk8_64, tmQk8_Tail;
  CUtensorMap tmG8_144;
  uint8_t* vt;
  uint8_t* qk8;
  const float* qBias;
  uint8_t* g8;
  float alphaBlk[4];
  float alphaVt;
  float qkS;
  int M, krows, ntok, nT64, samples, nGRows, nVtPerSmp, nVtRows, vtCont, rWg, rWvt;
};

template <int BM = 144>
__global__ void __launch_bounds__(512, 1)
mixWRes144K(const __grid_constant__ MixWResP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 144, "mixWRes144K BM=144");
  constexpr int BW = 192, ST_X = 3;
  constexpr int WB = 192 * 128, XB = 144 * 128; // 24 KiB, 18 KiB
  constexpr int W_TOTAL = 6 * WB;               // 144 KiB
  constexpr int X_TOTAL = ST_X * XB;            // 54 KiB
  constexpr int OUT_TOTAL = 3 * 9216;           // 27 KiB (9 KiB/WG for 144x64 g8 TMA; 20 KiB for qk8 TMA)
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + W_TOTAL;
  uint8_t* sOut = sX + X_TOTAL;
  uint64_t* wFull = reinterpret_cast<uint64_t*>(sOut + OUT_TOTAL);
  uint64_t* xFull = wFull + 6;
  uint64_t* xEmpty = xFull + ST_X;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int bid = (int)blockIdx.x;
  const int nQ = 8 * p.rWg, nQG = 12 * p.rWg;
  const bool isQk8 = (bid < nQ);
  const bool isVt  = (bid >= nQG);
  int col, rBase, rW;
  if (isQk8) {
    col = bid / p.rWg; rBase = bid - col * p.rWg; rW = p.rWg;
  } else if (!isVt) {
    const int gb = bid - nQ;
    const int gc = gb / p.rWg;
    col = 12 + gc; rBase = gb - gc * p.rWg; rW = p.rWg;
  } else {
    const int vb = bid - nQG;
    const int vc = vb / p.rWvt;
    col = 8 + vc; rBase = vb - vc * p.rWvt; rW = p.rWvt;
  }
  const int n0 = col * BW;
  const int wRow = isVt ? ((col - 8) * BW) : n0;
  const CUtensorMap* tmW = isVt ? &p.tmWv8 : &p.tmW8;
  const bool vtCont = (p.vtCont & 1) != 0;
  const int rLimit = isVt ? p.nVtRows : p.nGRows;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX8), "l"(tmW));
#pragma unroll
    for (int ch = 0; ch < 6; ++ch) mbar_init(wFull + ch, 1);
#pragma unroll
    for (int s = 0; s < ST_X; ++s) { mbar_init(xFull + s, 1); mbar_init(xEmpty + s, 3); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid != 384) return;
    // (fable/gemini #1052: keep first two X boxes ahead of cold W3..5 on the same issuer thread; 100% byte-identical)
    if (rBase < rLimit) {
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        mbar_expect(wFull + ch, WB);
        tma_load_2d(sW + ch * WB, tmW, wFull + ch, ch * 128, wRow);
      }
    }
    PDL_WAIT(); PDL_TRIGGER();
    bool firstTile = true;
    for (int rTile = rBase; rTile < rLimit; rTile += rW) {
      int m0;
      if (isVt && !vtCont) {
        const int vtSmp = rTile / p.nVtPerSmp;
        m0 = vtSmp * p.ntok + (rTile - vtSmp * p.nVtPerSmp) * BM;
      } else {
        m0 = rTile * BM;
      }
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        if (!firstTile) mbar_wait(xEmpty + s, 1u);
        mbar_expect(xFull + s, XB);
        tma_load_2d(sX + s * XB, &p.tmX8, xFull + s, s * 128, m0);
        if (firstTile && s == 1) {
#pragma unroll
          for (int w = 3; w < 6; ++w) {
            mbar_expect(wFull + w, WB);
            tma_load_2d(sW + w * WB, tmW, wFull + w, w * 128, wRow);
          }
        }
      }
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        mbar_wait(xEmpty + s, 0u);
        mbar_expect(xFull + s, XB);
        tma_load_2d(sX + s * XB, &p.tmX8, xFull + s, (s + 3) * 128, m0);
      }
      firstTile = false;
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * 128);
  const uint32_t sX_u = smem_u32(sX);
  uint8_t* sOutBase = sOut + wg * 9216;
  auto wgSync = [&]() __attribute__((always_inline)) {
    if (wg == 0)      asm volatile("barrier.cta.sync 1, 128;\n" ::: "memory");
    else if (wg == 1) asm volatile("barrier.cta.sync 2, 128;\n" ::: "memory");
    else              asm volatile("barrier.cta.sync 3, 128;\n" ::: "memory");
  };
  auto consSync = [&]() __attribute__((always_inline)) { asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory"); };

  const int base32 = wg * 64 + (wiw & ~1) * 16;
  const int b4 = wiw & 1;
  // w8.w is packed from kMajorPerm32(wqh): row r32 = (b4<<4)|(b3<<3)|((g>>1)<<1)|(g&1) maps to natural channel
  // src = base32 + (g>>1)*8 + b4*4 + b3*2 + (g&1). So eA/eB hold (c, c+2) and ONE shfl_xor(4) produces 4 contiguous channels.
  const int ch0 = base32 + (g >> 1) * 8 + b4 * 4;
  const int nA = n0 + ch0 + (g & 1), nB = nA + 2;
  const float alQk = p.alphaBlk[n0 / 768] * p.qkS;
  const float qbA = (isQk8 && n0 < 768 && p.qBias) ? __fmul_rn(__ldg(p.qBias + nA), p.qkS) : 0.f;
  const float qbB = (isQk8 && n0 < 768 && p.qBias) ? __fmul_rn(__ldg(p.qBias + nB), p.qkS) : 0.f;
  const float ahG = 0.5f * p.alphaBlk[3];
  const float alVt = p.alphaVt;
  bool firstTile = true;
  bool hasPendingStore = false;

  for (int rTile = rBase; rTile < rLimit; rTile += rW) {
    int m0, vtSmp = 0, vtT0 = 0;
    if (isVt && !vtCont) {
      vtSmp = rTile / p.nVtPerSmp;
      vtT0 = (rTile - vtSmp * p.nVtPerSmp) * BM;
      m0 = vtSmp * p.ntok + vtT0;
    } else {
      m0 = rTile * BM;
    }
    float acc[72];
    if (firstTile) mbar_wait(wFull + 0, 0u);
    mbar_wait(xFull + 0, 0u);
    stepFp8_144<0>(acc, sW_u, sX_u);
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) {
      if (firstTile) mbar_wait(wFull + ch, 0u);
      const int s = (ch < 3) ? ch : (ch - 3);
      const int prev = (ch - 1 < 3) ? (ch - 1) : (ch - 4);
      const uint32_t ph = (ch < 3) ? 0u : 1u;
      mbar_wait(xFull + s, ph);
      stepFp8_144<1>(acc, sW_u + (uint32_t)(ch * WB), sX_u + (uint32_t)(s * XB));
      wgmma_wait<1>();
      if (wiw == 0 && lane == 0) mbar_arrive(xEmpty + prev);
    }
    wgmma_wait<0>();
    if (wiw == 0 && lane == 0) mbar_arrive(xEmpty + 2);
    firstTile = false;

    if (isVt) {
      const int chn = (col - 8) * BW + wg * 64 + wiw * 16;
      const int head = chn / 48, d8 = (chn - head * 48) >> 3;
      if (vtCont) {
        const size_t headStride = (size_t)p.nT64 * 3072;
        uint8_t* vtBase = p.vt + (size_t)head * headStride + (size_t)lane * 4;
        int smp0 = m0 / p.ntok, t0 = m0 - smp0 * p.ntok;
#pragma unroll
        for (int Gg = 0; Gg < 9; ++Gg) {
          if (m0 + 16 * Gg < p.krows) {
            const int g0 = 2 * Gg;
            const uint32_t w0 = dg90_cvt_e4m3x2(acc[4 * g0] * alVt, acc[4 * g0 + 1] * alVt)
                              | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1)] * alVt, acc[4 * (g0 + 1) + 1] * alVt) << 16);
            const uint32_t w1 = dg90_cvt_e4m3x2(acc[4 * g0 + 2] * alVt, acc[4 * g0 + 3] * alVt)
                              | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1) + 2] * alVt, acc[4 * (g0 + 1) + 3] * alVt) << 16);
            uint8_t* dst = vtBase + (size_t)(smp0 * 16) * headStride + (size_t)(t0 >> 6) * 3072 + ((t0 >> 4) & 3) * 128;
            *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
            *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
            if (t0 + 16 >= p.ntok && !(t0 & 16)) {
              *reinterpret_cast<uint32_t*>(dst + 128 + d8 * 512) = 0u;
              *reinterpret_cast<uint32_t*>(dst + 128 + (d8 + 1) * 512) = 0u;
            }
          }
          t0 += 16;
          if (t0 >= p.ntok) { t0 -= p.ntok; ++smp0; }
        }
      } else {
        uint8_t* hb = p.vt + (size_t)(vtSmp * 16 + head) * p.nT64 * 3072 + (size_t)lane * 4;
#pragma unroll
        for (int Gg = 0; Gg < 9; ++Gg) {
          const int tg = vtT0 + 16 * Gg;
          if (tg < p.ntok) {
            const int g0 = 2 * Gg;
            uint32_t w0 = dg90_cvt_e4m3x2(acc[4 * g0] * alVt, acc[4 * g0 + 1] * alVt)
                        | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1)] * alVt, acc[4 * (g0 + 1) + 1] * alVt) << 16);
            uint32_t w1 = dg90_cvt_e4m3x2(acc[4 * g0 + 2] * alVt, acc[4 * g0 + 3] * alVt)
                        | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1) + 2] * alVt, acc[4 * (g0 + 1) + 3] * alVt) << 16);
            const int ta = tg + 2 * q;
            if (ta + 9 >= p.ntok) {
              const uint32_t mk = (ta < p.ntok ? 0xffu : 0u) | (ta + 1 < p.ntok ? 0xff00u : 0u)
                                | (ta + 8 < p.ntok ? 0xff0000u : 0u);
              w0 &= mk; w1 &= mk;
            }
            uint8_t* dst = hb + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128;
            *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
            *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
            if (tg + 16 >= p.ntok && !(tg & 16)) {
              *reinterpret_cast<uint32_t*>(dst + 128 + d8 * 512) = 0u;
              *reinterpret_cast<uint32_t*>(dst + 128 + (d8 + 1) * 512) = 0u;
            }
          }
        }
      }
      continue;
    }

    if (isQk8) {
      const int lh = ch0 / 48, d4 = ch0 - lh * 48;
      const int slab = lh >> 1;
      const int chunk = ((lh & 1) << 2) + (d4 >> 4);
      const int rowOff = 2 * q + (g & 1);
      const int wordOff = d4 & 12;
      const uint32_t swCol = (uint32_t)(((chunk ^ rowOff) << 4) + wordOff);
      const int colOff = (n0 >= 768 ? 1024 : 0) + (((n0 >= 768 ? (n0 - 768) : n0) / 192) * 4) * 64;
      auto writeQk8Block = [&](int rb, uint8_t* sBlock, int slabStride) {
        const int gStart = rb * 8, gCnt = (rb < 2) ? 8 : 2, rRows = (rb < 2) ? 64 : 16;
        uint8_t* sSlab = sBlock + slab * slabStride;
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
          if (gi < gCnt) {
            const int g0 = gStart + gi;
            const uint32_t eA = dg90_cvt_e4m3x2(__fmaf_rn(acc[4 * g0 + 0], alQk, qbA), __fmaf_rn(acc[4 * g0 + 1], alQk, qbA));
            const uint32_t eB = dg90_cvt_e4m3x2(__fmaf_rn(acc[4 * g0 + 2], alQk, qbB), __fmaf_rn(acc[4 * g0 + 3], alQk, qbB));
            const uint32_t p32 = eA | (eB << 16);
            const uint32_t p1 = __shfl_xor_sync(~0u, p32, 4);
            const uint32_t out32 = (g & 1) ? __byte_perm(p1, p32, 0x7351) : __byte_perm(p32, p1, 0x6240);
            *reinterpret_cast<uint32_t*>(sSlab + (8 * gi + rowOff) * 128 + swCol) = out32;
          }
        }
        if (wg == 0) {
          const int zSlab = wiw >> 1, zChunk = ((wiw & 1) << 2) + 3;
          uint8_t* zs = sBlock + zSlab * slabStride;
          for (int r = lane; r < rRows; r += 32)
            *reinterpret_cast<uint4*>(zs + r * 128 + ((zChunk ^ (r & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        }
      };
      if (hasPendingStore) {
        if (wg == 0 && wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        consSync();
      }
      writeQk8Block(0, sOut, 8192);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_64, sOut,        colOff,       m0);
        tma_store_2d(&p.tmQk8_64, sOut + 8192, colOff + 128, m0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      writeQk8Block(2, sOut + 16384, 2048);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_Tail, sOut + 16384, colOff,       m0 + 128);
        tma_store_2d(&p.tmQk8_Tail, sOut + 18432, colOff + 128, m0 + 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      }
      consSync();
      writeQk8Block(1, sOut, 8192);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_64, sOut,        colOff,       m0 + 64);
        tma_store_2d(&p.tmQk8_64, sOut + 8192, colOff + 128, m0 + 64);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      hasPendingStore = true;
      continue;
    }

    // isG8 (col 12..15): #815 exact 1-FMA tanh.approx.f16x2 uint8 sigmoid, per-WG 144x64 (9 KiB) TMA store (0 cross-WG sync).
    {
      constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
      auto enc2 = [&](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
        uint32_t h = pack_h2(x0 * ahG, x1 * ahG), th, sv, u;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
        return u;
      };
      const int rowOff = 2 * q + (g & 1);
      const int localGOff = (wiw & ~1) * 16 + (g >> 1) * 8 + b4 * 4;
      const int gCol = (col - 12) * BW + wg * 64;
      if (hasPendingStore) {
        if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        wgSync();
      }
#pragma unroll
      for (int gi = 0; gi < 18; ++gi) {
        const uint32_t uA = enc2(acc[4 * gi + 0], acc[4 * gi + 1]);
        const uint32_t uB = enc2(acc[4 * gi + 2], acc[4 * gi + 3]);
        uint32_t p32;
        asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(p32) : "r"(uA), "r"(uB));
        const uint32_t p1 = __shfl_xor_sync(~0u, p32, 4);
        const uint32_t out32 = (g & 1) ? __byte_perm(p1, p32, 0x7351) : __byte_perm(p32, p1, 0x6240);
        *reinterpret_cast<uint32_t*>(sOutBase + (8 * gi + rowOff) * 64 + localGOff) = out32;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wgSync();
      if (wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmG8_144, sOutBase, gCol, m0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      hasPendingStore = true;
    }
  }
  if (hasPendingStore) {
    if (isQk8) {
      if (wg == 0 && wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    } else if (!isVt) {
      if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD> __device__ __forceinline__ void stepFp8_192(float (&acc)[96], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
  wgmma_fp8_n192<SD>(acc, da,        db);
  wgmma_fp8_n192<1> (acc, da + 2ull, db + 2ull);
  wgmma_fp8_n192<1> (acc, da + 4ull, db + 4ull);
  wgmma_fp8_n192<1> (acc, da + 6ull, db + 6ull);
  wgmma_commit();
}
#endif

// Weight-resident persistent FP8 QKV+G+VT kernel (BM=192, BW=192, ST_X=2, K=768, 16 cols, #867 K-mix transparent).
// 144 KiB resident W (loaded once pre-PDL_WAIT) + 48 KiB ST_X=2 X ring + 32 KiB double-buffered sOut + 256 B mbars = 229,632 B.
// Matches stock mixTile192PersistK's exact 192-row + 96-row V^T half-pair wave count (0 extra waves at L=200..1400).
struct MixWRes192P {
  CUtensorMap tmX8, tmW8, tmWv8;
  CUtensorMap tmQk8_64, tmG8_64;
  uint8_t* vt;
  uint8_t* qk8;
  const float* qBias;
  uint8_t* g8;
  float alphaBlk[4];
  float alphaVt;
  float qkS;
  int M, krows, ntok, nT64, samples, nGRows, nHalfPerSmp, nHalfTot, nVtRows, vtCont, rWg, rWvt;
};

template <int BM = 192>
__global__ void __launch_bounds__(512, 1)
mixWRes192K(const __grid_constant__ MixWRes192P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 192, "mixWRes192K BM=192");
  constexpr int BW = 192, ST_X = 2;
  constexpr int WB = 192 * 128, XB = 192 * 128; // 24 KiB, 24 KiB
  constexpr int W_TOTAL = 6 * WB;               // 144 KiB
  constexpr int X_TOTAL = ST_X * XB;            // 48 KiB
  constexpr int OUT_TOTAL = 32768;              // 32 KiB (2x16 KiB qk8 double-buf; 3x8 KiB = 24 KiB g8 double-buf)
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + W_TOTAL;
  uint8_t* sOut = sX + X_TOTAL;
  uint64_t* wFull = reinterpret_cast<uint64_t*>(sOut + OUT_TOTAL);
  uint64_t* xFull = wFull + 6;
  uint64_t* xEmpty = xFull + ST_X;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int bid = (int)blockIdx.x;
  const int nQ = 8 * p.rWg, nQG = 12 * p.rWg;
  const bool isQk8 = (bid < nQ);
  const bool isVt  = (bid >= nQG);
  int col, rBase, rW;
  if (isQk8) {
    col = bid / p.rWg; rBase = bid - col * p.rWg; rW = p.rWg;
  } else if (!isVt) {
    const int gb = bid - nQ;
    const int gc = gb / p.rWg;
    col = 12 + gc; rBase = gb - gc * p.rWg; rW = p.rWg;
  } else {
    const int vb = bid - nQG;
    const int vc = vb / p.rWvt;
    col = 8 + vc; rBase = vb - vc * p.rWvt; rW = p.rWvt;
  }
  const int n0 = col * BW;
  const int wRow = isVt ? ((col - 8) * BW) : n0;
  const CUtensorMap* tmW = isVt ? &p.tmWv8 : &p.tmW8;
  const bool vtCont = (p.vtCont & 1) != 0;
  const int rLimit = isVt ? p.nVtRows : p.nGRows;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX8), "l"(tmW));
#pragma unroll
    for (int ch = 0; ch < 6; ++ch) mbar_init(wFull + ch, 1);
#pragma unroll
    for (int s = 0; s < ST_X; ++s) { mbar_init(xFull + s, 1); mbar_init(xEmpty + s, 3); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid != 384) return;
    // (fable/gemini #1052: keep first two X boxes ahead of cold W3..5 on the same issuer thread; 100% byte-identical)
    if (rBase < rLimit) {
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        mbar_expect(wFull + ch, WB);
        tma_load_2d(sW + ch * WB, tmW, wFull + ch, ch * 128, wRow);
      }
    }
    PDL_WAIT(); PDL_TRIGGER();
    // ST_X=2 over 6 K-chunks flips each slot 3 times (ODD) per rTile: track running u across persistent rTiles.
    uint32_t u = 0u;
    bool firstT = true;
    for (int rTile = rBase; rTile < rLimit; rTile += rW) {
      int rLo, rHi;
      if (isVt && !vtCont) {
        const int h0 = 2 * rTile, h1 = h0 + 1;
        const int s0 = h0 / p.nHalfPerSmp, t0 = (h0 - s0 * p.nHalfPerSmp) * 96;
        rLo = s0 * p.ntok + t0;
        if (h1 < p.nHalfTot) {
          const int s1 = h1 / p.nHalfPerSmp, t1 = (h1 - s1 * p.nHalfPerSmp) * 96;
          rHi = s1 * p.ntok + t1;
        } else {
          rHi = 0;
        }
      } else {
        rLo = rTile * BM;
        rHi = rLo + 96;
      }
#pragma unroll
      for (int ch = 0; ch < 6; ++ch, ++u) {
        const int s = ch & 1;
        if (u >= 2u) mbar_wait(xEmpty + s, ((u >> 1) - 1u) & 1u);
        mbar_expect(xFull + s, XB);
        tma_load_2d(sX + s * XB,           &p.tmX8, xFull + s, ch * 128, rLo);
        tma_load_2d(sX + s * XB + 96 * 128, &p.tmX8, xFull + s, ch * 128, rHi);
        if (firstT && ch == 1) {
#pragma unroll
          for (int w = 3; w < 6; ++w) {
            mbar_expect(wFull + w, WB);
            tma_load_2d(sW + w * WB, tmW, wFull + w, w * 128, wRow);
          }
        }
      }
      firstT = false;
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * 128);
  const uint32_t sX_u = smem_u32(sX);
  uint8_t* sOutBase = sOut + wg * 8192;
  auto wgSync = [&]() __attribute__((always_inline)) {
    if (wg == 0)      asm volatile("barrier.cta.sync 1, 128;\n" ::: "memory");
    else if (wg == 1) asm volatile("barrier.cta.sync 2, 128;\n" ::: "memory");
    else              asm volatile("barrier.cta.sync 3, 128;\n" ::: "memory");
  };
  auto consSync = [&]() __attribute__((always_inline)) { asm volatile("barrier.cta.sync 4, 384;\n" ::: "memory"); };

  const int base32 = wg * 64 + (wiw & ~1) * 16;
  const int b4 = wiw & 1;
  const int ch0 = base32 + (g >> 1) * 8 + b4 * 4;
  const int nA = n0 + ch0 + (g & 1), nB = nA + 2;
  const float alQk = (n0 < 768 ? p.alphaBlk[0] : p.alphaBlk[1]) * p.qkS;
  const float qbA = (isQk8 && n0 < 768 && p.qBias) ? __fmul_rn(__ldg(p.qBias + nA), p.qkS) : 0.f;
  const float qbB = (isQk8 && n0 < 768 && p.qBias) ? __fmul_rn(__ldg(p.qBias + nB), p.qkS) : 0.f;
  const float ahG = 0.5f * p.alphaBlk[3];
  const float alVt = p.alphaVt;
  bool firstTile = true;
  bool hasPendingStore = false;
  uint32_t u = 0u;

  for (int rTile = rBase; rTile < rLimit; rTile += rW) {
    const int m0 = rTile * BM;
    float acc[96];
    if (firstTile) mbar_wait(wFull + 0, 0u);
    mbar_wait(xFull + 0, (u >> 1) & 1u); ++u;
    stepFp8_192<0>(acc, sW_u, sX_u);
#pragma unroll
    for (int ch = 1; ch < 6; ++ch, ++u) {
      if (firstTile) mbar_wait(wFull + ch, 0u);
      const int s = ch & 1;
      const int prev = s ^ 1;
      mbar_wait(xFull + s, (u >> 1) & 1u);
      stepFp8_192<1>(acc, sW_u + (uint32_t)(ch * WB), sX_u + (uint32_t)(s * XB));
      wgmma_wait<1>();
      if (wiw == 0 && lane == 0) mbar_arrive(xEmpty + prev);
    }
    wgmma_wait<0>();
    if (wiw == 0 && lane == 0) mbar_arrive(xEmpty + 1);
    firstTile = false;

    if (isVt) {
      const int chn = (col - 8) * BW + wg * 64 + wiw * 16;
      const int head = chn / 48, d8 = (chn - head * 48) >> 3;
      if (vtCont) {
        const size_t headStride = (size_t)p.nT64 * 3072;
        uint8_t* vtBase = p.vt + (size_t)head * headStride + (size_t)lane * 4;
        int smp0 = m0 / p.ntok, t0 = m0 - smp0 * p.ntok;
#pragma unroll
        for (int Gg = 0; Gg < 12; ++Gg) {
          if (m0 + 16 * Gg < p.krows) {
            const int g0 = 2 * Gg;
            const uint32_t w0 = dg90_cvt_e4m3x2(acc[4 * g0] * alVt, acc[4 * g0 + 1] * alVt)
                              | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1)] * alVt, acc[4 * (g0 + 1) + 1] * alVt) << 16);
            const uint32_t w1 = dg90_cvt_e4m3x2(acc[4 * g0 + 2] * alVt, acc[4 * g0 + 3] * alVt)
                              | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1) + 2] * alVt, acc[4 * (g0 + 1) + 3] * alVt) << 16);
            uint8_t* dst = vtBase + (size_t)(smp0 * 16) * headStride + (size_t)(t0 >> 6) * 3072 + ((t0 >> 4) & 3) * 128;
            *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
            *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
            if (t0 + 16 >= p.ntok && !(t0 & 16)) {
              *reinterpret_cast<uint32_t*>(dst + 128 + d8 * 512) = 0u;
              *reinterpret_cast<uint32_t*>(dst + 128 + (d8 + 1) * 512) = 0u;
            }
          }
          t0 += 16;
          if (t0 >= p.ntok) { t0 -= p.ntok; ++smp0; }
        }
      } else {
        const size_t headStride = (size_t)p.nT64 * 3072;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int hIdx = 2 * rTile + hf;
          if (hIdx < p.nHalfTot) {
            const int vtSmp = hIdx / p.nHalfPerSmp;
            const int vtT0 = (hIdx - vtSmp * p.nHalfPerSmp) * 96;
            uint8_t* hb = p.vt + (size_t)(vtSmp * 16 + head) * headStride + (size_t)lane * 4;
#pragma unroll
            for (int Gh = 0; Gh < 6; ++Gh) {
              const int tg = vtT0 + 16 * Gh;
              if (tg < p.ntok) {
                const int g0 = 2 * (hf * 6 + Gh);
                uint32_t w0 = dg90_cvt_e4m3x2(acc[4 * g0] * alVt, acc[4 * g0 + 1] * alVt)
                            | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1)] * alVt, acc[4 * (g0 + 1) + 1] * alVt) << 16);
                uint32_t w1 = dg90_cvt_e4m3x2(acc[4 * g0 + 2] * alVt, acc[4 * g0 + 3] * alVt)
                            | (dg90_cvt_e4m3x2(acc[4 * (g0 + 1) + 2] * alVt, acc[4 * (g0 + 1) + 3] * alVt) << 16);
                const int ta = tg + 2 * q;
                if (ta + 9 >= p.ntok) {
                  const uint32_t mk = (ta < p.ntok ? 0xffu : 0u) | (ta + 1 < p.ntok ? 0xff00u : 0u)
                                    | (ta + 8 < p.ntok ? 0xff0000u : 0u);
                  w0 &= mk; w1 &= mk;
                }
                uint8_t* dst = hb + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128;
                *reinterpret_cast<uint32_t*>(dst + d8 * 512) = w0;
                *reinterpret_cast<uint32_t*>(dst + (d8 + 1) * 512) = w1;
                if (tg + 16 >= p.ntok && !(tg & 16)) {
                  *reinterpret_cast<uint32_t*>(dst + 128 + d8 * 512) = 0u;
                  *reinterpret_cast<uint32_t*>(dst + 128 + (d8 + 1) * 512) = 0u;
                }
              }
            }
          }
        }
      }
      continue;
    }

    if (isQk8) {
      const int lh = ch0 / 48, d4 = ch0 - lh * 48;
      const int slab = lh >> 1;
      const int chunk = ((lh & 1) << 2) + (d4 >> 4);
      const int rowOff = 2 * q + (g & 1);
      const int wordOff = d4 & 12;
      const uint32_t swCol = (uint32_t)(((chunk ^ rowOff) << 4) + wordOff);
      const int colOff = (n0 >= 768 ? 1024 : 0) + (((n0 >= 768 ? (n0 - 768) : n0) / 192) * 4) * 64;
      auto writeQk8Block = [&](int rb, uint8_t* sBlock) {
        const int gStart = rb * 8;
        uint8_t* sSlab = sBlock + slab * 8192;
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
          const int g0 = gStart + gi;
          const uint32_t eA = dg90_cvt_e4m3x2(__fmaf_rn(acc[4 * g0 + 0], alQk, qbA), __fmaf_rn(acc[4 * g0 + 1], alQk, qbA));
          const uint32_t eB = dg90_cvt_e4m3x2(__fmaf_rn(acc[4 * g0 + 2], alQk, qbB), __fmaf_rn(acc[4 * g0 + 3], alQk, qbB));
          const uint32_t p32 = eA | (eB << 16);
          const uint32_t p1 = __shfl_xor_sync(~0u, p32, 4);
          const uint32_t out32 = (g & 1) ? __byte_perm(p1, p32, 0x7351) : __byte_perm(p32, p1, 0x6240);
          *reinterpret_cast<uint32_t*>(sSlab + (8 * gi + rowOff) * 128 + swCol) = out32;
        }
        if (wg == 0) {
          const int zSlab = wiw >> 1, zChunk = ((wiw & 1) << 2) + 3;
          uint8_t* zs = sBlock + zSlab * 8192;
          for (int r = lane; r < 64; r += 32)
            *reinterpret_cast<uint4*>(zs + r * 128 + ((zChunk ^ (r & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        }
      };
      if (hasPendingStore) {
        if (wg == 0 && wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        consSync();
      }
      writeQk8Block(0, sOut);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_64, sOut,        colOff,       m0);
        tma_store_2d(&p.tmQk8_64, sOut + 8192, colOff + 128, m0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      writeQk8Block(1, sOut + 16384);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_64, sOut + 16384, colOff,       m0 + 64);
        tma_store_2d(&p.tmQk8_64, sOut + 24576, colOff + 128, m0 + 64);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      }
      consSync();
      writeQk8Block(2, sOut);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      consSync();
      if (wg == 0 && wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmQk8_64, sOut,        colOff,       m0 + 128);
        tma_store_2d(&p.tmQk8_64, sOut + 8192, colOff + 128, m0 + 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      hasPendingStore = true;
      continue;
    }

    // isG8 (col 12..15): #815 exact 1-FMA tanh.approx.f16x2 uint8 sigmoid, per-WG double-buffered 64x64 (2x4 KiB) TMA stores.
    {
      constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
      auto enc2 = [&](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
        uint32_t h = pack_h2(x0 * ahG, x1 * ahG), th, sv, u;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
        return u;
      };
      const int rowOff = 2 * q + (g & 1);
      const int localGOff = (wiw & ~1) * 16 + (g >> 1) * 8 + b4 * 4;
      const int gCol = (col - 12) * BW + wg * 64;
      auto packG8Block = [&](int rb, uint8_t* sBuf) {
        const int gStart = rb * 8;
#pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
          const int g0 = gStart + gi;
          const uint32_t uA = enc2(acc[4 * g0 + 0], acc[4 * g0 + 1]);
          const uint32_t uB = enc2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
          uint32_t p32;
          asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(p32) : "r"(uA), "r"(uB));
          const uint32_t p1 = __shfl_xor_sync(~0u, p32, 4);
          const uint32_t out32 = (g & 1) ? __byte_perm(p1, p32, 0x7351) : __byte_perm(p32, p1, 0x6240);
          *reinterpret_cast<uint32_t*>(sBuf + (8 * gi + rowOff) * 64 + localGOff) = out32;
        }
      };
      if (hasPendingStore) {
        if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        wgSync();
      }
      packG8Block(0, sOutBase);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wgSync();
      if (wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmG8_64, sOutBase, gCol, m0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      packG8Block(1, sOutBase + 4096);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wgSync();
      if (wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmG8_64, sOutBase + 4096, gCol, m0 + 64);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      }
      wgSync();
      packG8Block(2, sOutBase);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wgSync();
      if (wiw == 0 && lane == 0) {
        tma_store_2d(&p.tmG8_64, sOutBase, gCol, m0 + 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      hasPendingStore = true;
    }
  }
  if (hasPendingStore) {
    if (isQk8) {
      if (wg == 0 && wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    } else if (!isVt) {
      if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
  }
#endif
}

inline bool launchMixWRes192(const uint8_t* x8, int xRows, const uint8_t* w8, int n8,
                              const float* alpha8, int blkN, int M, int K,
                              const uint8_t* wv8, uint8_t* vt, int ntok, int samples, int heads, float alphaVt,
                              uint8_t* qk8, const float* qBias, float qkS, uint8_t* g8, int mode) {
  if (mode == 0 || K != 768 || n8 != 3072 || blkN != 768 || heads != 16 || !perm32On()) return false;
  if (!qk8 || !g8 || !wv8 || !vt || M <= 0 || xRows <= 0 || samples <= 0 || ntok < 96) return false;
  if ((((uintptr_t)qk8 | (uintptr_t)g8 | (uintptr_t)x8 | (uintptr_t)w8 | (uintptr_t)wv8) & 15) != 0) return false;
  const int sms = smCount();
  if (sms < 112) return false;
  const bool vtCont = (ntok % 16) == 0;
  const int krows = samples * ntok;
  const int nGRows = (M + 191) / 192;
  const int nHalfPerSmp = (ntok + 95) / 96;
  const int nHalfTot = samples * nHalfPerSmp;
  const int nVtRows = vtCont ? ((krows + 191) / 192) : ((nHalfTot + 1) / 2);
  if (nGRows <= 0 || nVtRows <= 0) return false;
  const int stockTotal192 = 12 * nGRows + 4 * nVtRows;
  const int stockWaves = (stockTotal192 + sms - 1) / sms;
  const int stockRem192 = stockTotal192 % sms;
  const bool is144Bubble = (M >= 4200 && M <= 5600 && stockRem192 > 0 && stockRem192 <= 64);
  if (mode < 0 && (is144Bubble || nGRows < 16)) return false;
  int rWg = 0, rWvt = 0, peakSel = 0x7fffffff;
  if (mode == 1) {
    const int maxRows = (nVtRows > nGRows) ? nVtRows : nGRows;
    const int rMax = sms / 16;
    const int rounds = (maxRows + rMax - 1) / rMax;
    const int rU = (maxRows + rounds - 1) / rounds;
    rWg = std::min(nGRows, rU);
    rWvt = std::min(nVtRows, rU);
    const int rndG = (nGRows + rWg - 1) / rWg;
    const int rndV = (nVtRows + rWvt - 1) / rWvt;
    peakSel = (rndG > rndV) ? rndG : rndV;
  } else {
    int bestSum = 0x7fffffff, bestNegGrid = 0x7fffffff;
    const int maxRg = std::min(nGRows, sms / 12);
    for (int rg = 1; rg <= maxRg; ++rg) {
      const int rvMax = std::min(nVtRows, (sms - 12 * rg) / 4);
      if (rvMax < 1) continue;
      const int rndG = (nGRows + rg - 1) / rg;
      const int rndV = (nVtRows + rvMax - 1) / rvMax;
      const int peak = (rndG > rndV) ? rndG : rndV;
      const int sumR = rndG + rndV;
      int rv = rvMax;
      if (mode < 0) {
        const int rvMin = (nVtRows + rndV - 1) / rndV;
        if (!((nVtRows % rg) == 0 || rndV < rndG))
          rv = std::min(rvMax, std::max(rg, rvMin));
      }
      const int negGrid = -(12 * rg + 4 * rv);
      if (peak < peakSel || (peak == peakSel && (sumR < bestSum || (sumR == bestSum && negGrid < bestNegGrid)))) {
        peakSel = peak; bestSum = sumR; bestNegGrid = negGrid;
        rWg = rg; rWvt = rv;
      }
    }
  }
  if (mode < 0 && (peakSel < 2 || peakSel > stockWaves)) return false;
  const int gridW = 12 * rWg + 4 * rWvt;
  if (rWg < 1 || rWvt < 1 || gridW > sms) return false;
  constexpr int smemWRes = 6 * 192 * 128 + 2 * 192 * 128 + 32768 + 256;
  static_assert(smemWRes <= 232448, "mixWRes192K smem");
  MixWRes192P pw{};
  makeMap2D(&pw.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, 96);
  makeMap2D(&pw.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 192);
  makeMap2D(&pw.tmWv8, CU_TENSOR_MAP_DATA_TYPE_UINT8, wv8, K, heads * 48, (size_t)K, 128, 192);
  makeMap2D(&pw.tmQk8_64, CU_TENSOR_MAP_DATA_TYPE_UINT8, qk8, 2048, M, 2048, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&pw.tmG8_64, CU_TENSOR_MAP_DATA_TYPE_UINT8, g8, 768, M, 768, 64, 64, CU_TENSOR_MAP_SWIZZLE_NONE);
  pw.vt = vt; pw.qk8 = qk8; pw.qBias = qBias; pw.g8 = g8;
  for (int q = 0; q < 4; ++q) pw.alphaBlk[q] = alpha8[std::min(q, n8 / blkN - 1)];
  pw.alphaVt = alphaVt; pw.qkS = qkS;
  pw.M = M; pw.krows = krows; pw.ntok = ntok; pw.nT64 = (ntok + 63) / 64; pw.samples = samples;
  pw.nGRows = nGRows; pw.nHalfPerSmp = nHalfPerSmp; pw.nHalfTot = nHalfTot; pw.nVtRows = nVtRows; pw.vtCont = vtCont ? 1 : 0;
  pw.rWg = rWg; pw.rWvt = rWvt;
  static LF_TLS bool aWRes192 = false;
  if (!aWRes192) { CK(cudaFuncSetAttribute(mixWRes192K<192>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemWRes)); aWRes192 = true; }
  pdlLaunch(mixWRes192K<192>, dim3((unsigned)gridW), dim3(512), smemWRes, pw);
  return true;
}

// Weight-resident FP8 QKV + gate + V^T projection with the rows of X as the A operand and whole-unit turns (fable #1062-Q; the
// weight-resident strip is BIO-RAT's mixWRes192K, the 64-row unit deal and the request order are those of
// upsw90::upSwigluE8WResK, the V^T word permutation is ChatGPT's and KITE's).
//  - mixWRes192K holds the weights as A (64 weight rows a warpgroup) and feeds all three warpgroups from one ring of 192-row X
//    chunks: they take the six chunks in step, wait for the last product together and store together, with the tensor pipe
//    idle. Here a warpgroup owns 64 rows of X and multiplies them with all 192 weight rows of its block's strip, and the
//    warpgroups take turns of a whole unit (six chunks): one multiplies, the one before it stores, so a unit's stores have the
//    other two warpgroups' products as cover. (Turns of a pair of chunks, the Up kernel's ring, cover only a third of that:
//    enough for Up's stores, not for these, which are three to six times as many.)
//    Same products in the same K order as mixWRes192K, the operands' roles swapped: same bytes.
//  - One ring of six 8 KiB X slots for all three warpgroups, slot = chunk. A warpgroup's six boxes are loaded while the
//    warpgroup before it multiplies (each slot as soon as that one has finished the slot's chunk), so a turn starts with its
//    inputs in place and one warpgroup alone keeps the pipe busy. Three issuing threads, one a warpgroup.
//  - Work is dealt in 64-row units: unit u goes to slot u % (3 x per), slot = (warpgroup, block) with the warpgroup in the high
//    part, per = blocks a strip. Columns 0..7 are [q | k] (e4m3 into qk8), 12..15 the gate (u8 into g8), 8..11 V^T.
//  - [q | k] and gate: w8's rows are in perm32 order, which puts a thread's eight values of a 32-column group side by side:
//    one 8-byte store a group a row, the epilogues of mixTile192PersistK's kinds 3 and 1.
//  - V^T: a warp's 16 rows are one 16-key group when its first row is a multiple of 16 inside its sample. Lane (g, tig) holds
//    [V(key g, dim 2 tig), V(g, 2 tig + 1), V(g + 8, 2 tig), V(g + 8, 2 tig + 1)] of a column group of 8; one exchange with
//    lane g ^ 1 gives the stored word [k, k + 1, k + 8, k + 9] of one dim, and the warp's 32 words are one 128-byte line.
//    Token counts that are no multiple of 16 deal V in units that start at a sample's 64-token tiles (rows past the sample's
//    end are masked to zero before the exchange); multiples of 16 use the packed rows.
//  - 6 x 24 KiB + 6 x 8 KiB + barriers = 196,864 B.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void xa_bar_sync(int id, int n)   { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void xa_bar_arrive(int id, int n) { __syncwarp(); asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
#endif
struct MixXaP {
  CUtensorMap tmX64, tmW8, tmWv8;
  uint8_t* vt;
  uint8_t* qk8;
  const float* qBias;
  uint8_t* g8;
  float alphaBlk[4];
  float alphaVt;
  float qkS;
  int M, krows, ntok, nT64, samples, vtCont, per, perV, U, UV;
};

__global__ void __launch_bounds__(512, 1)
mixXaWResK(const __grid_constant__ MixXaP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BN = 192, BK = 128, NCH = 6;
  constexpr int BB = BN * BK, XB = 64 * BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + NCH * BB;
  uint64_t* wfull = reinterpret_cast<uint64_t*>(sX + NCH * XB);
  uint64_t* xfull = wfull + NCH;
  uint64_t* xempty = xfull + NCH;   // [warpgroup][slot]: that warpgroup has finished the slot's chunk
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int bid = (int)blockIdx.x, nQG = 12 * p.per;
  const bool isVt = bid >= nQG;
  int col, sj, per, U;
  if (!isVt) {
    const int c12 = bid / p.per;
    col = c12 < 8 ? c12 : c12 + 4; sj = bid - c12 * p.per; per = p.per; U = p.U;
  } else {
    const int vb = bid - nQG, vc = vb / p.perV;
    col = 8 + vc; sj = vb - vc * p.perV; per = p.perV; U = p.UV;
  }
  const bool isQk8 = col < 8;
  const int n0 = col * BN;
  const int wRow = isVt ? (col - 8) * BN : n0;
  const CUtensorMap* tmW = isVt ? &p.tmWv8 : &p.tmW8;
  const bool smpUnits = isVt && p.vtCont == 0;   // V units are the 64-token tiles of a sample
  const int ring = 3 * per;                      // warpgroup v of this block: units sj + v * per + ring * k
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX64), "l"(tmW));
#pragma unroll
    for (int s = 0; s < NCH; ++s) { mbar_init(wfull + s, 1); }
#pragma unroll
    for (int s = 0; s < NCH; ++s) { mbar_init(xfull + s, 1); mbar_init(xempty + s, 1); mbar_init(xempty + NCH + s, 1); mbar_init(xempty + 2 * NCH + s, 1); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (lane != 0 || wiw == 3) return;
    const int w = wiw;   // issuer of warpgroup w's units and of weight chunks w and w + 3
    const bool any = sj < U;
    const int u0 = sj + w * per;
    if (any) {
      mbar_expect(wfull + w, BB);
      tma_load_2d(sW + w * BB, tmW, wfull + w, w * BK, wRow);
    }
    PDL_WAIT();
    if (w == 0) { PDL_TRIGGER(); }
    // Second weight chunk: issuers 1 and 2 have nothing else to ask for until the first turn releases slots, so at once;
    // issuer 0 behind its first two input boxes.
    if (any && (w != 0 || u0 >= U)) {
      mbar_expect(wfull + w + 3, BB);
      tma_load_2d(sW + (w + 3) * BB, tmW, wfull + w + 3, (w + 3) * BK, wRow);
    }
    // Turns go round the warpgroups, so slot c is free for warpgroup w's round k when the warpgroup before it in the ring has
    // finished its chunk c: w - 1 in round k, or for w = 0 warpgroup 2 in round k - 1 (a round before another one is full).
    // One release barrier a (warpgroup, slot): the wait's parity then names exactly one release. (A shared barrier a slot
    // would not: turns advance by three a round and a parity cannot tell turn n - 1 from turn n - 3.)
    uint64_t* xeP = xempty + NCH * (w == 0 ? 2 : w - 1);
    int rk = 0;
    for (int u = u0; u < U; u += ring, ++rk) {
      int r0 = 64 * u;   // (rows of the box past the last row are zero-filled by the TMA and never stored)
      if (smpUnits) { const int s = u / p.nT64; r0 = s * p.ntok + 64 * (u - s * p.nT64); }
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch) {
        if (w == 0 && ch == 2 && u == u0) {
          mbar_expect(wfull + 3, BB);
          tma_load_2d(sW + 3 * BB, tmW, wfull + 3, 3 * BK, wRow);
        }
        if (w != 0)      { mbar_wait(xeP + ch, (uint32_t)rk & 1u); }
        else if (rk > 0) { mbar_wait(xeP + ch, (uint32_t)(rk - 1) & 1u); }
        mbar_expect(xfull + ch, XB);
        tma_load_2d(sX + ch * XB, &p.tmX64, xfull + ch, ch * BK, r0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (sj + wg * per >= U) return;   // no unit for this warpgroup (then none for the higher ones either)
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  uint64_t* xeM = xempty + NCH * wg;
  int turn = wg;
  const int myBar = 1 + wg;
  const bool rel = (wiw == 0 && lane == 0);
  if (wg != 0) xa_bar_sync(myBar, 256);
  for (int ub = sj; ub + wg * per < U; ub += ring, turn += 3) {   // ub: warpgroup 0's unit of this round
    // Warpgroups 0..na-1 have a unit in this round (na < 3 only in the last one); the ring closes over those.
    const int na = 1 + (ub + per < U ? 1 : 0) + (ub + 2 * per < U ? 1 : 0);
    const bool lastWg = (wg + 1 == na);
    const bool hasNext = (ub + wg * per + ring) < U;   // this warpgroup has another round
    const bool next0 = (ub + ring) < U;                // warpgroup 0 has
    const int nxtBar = 1 + (lastWg ? 0 : wg + 1);
    const int un = ub + wg * per;                      // this warpgroup's unit
    float acc[96];
    auto runChunk = [&](auto tag) {
      constexpr int CH = decltype(tag)::value;
      mbar_wait(wfull + CH, 0);
      mbar_wait(xfull + CH, (uint32_t)turn & 1u);
      const uint64_t da = desc_sw128(sX_u + (uint32_t)(CH * XB)), db = desc_sw128(sW_u + (uint32_t)(CH * BB));
      wgmma_fence();
      if constexpr (CH == 0) { wgmma_fp8_n192<0>(acc, da, db); }
      else                   { wgmma_fp8_n192<1>(acc, da, db); }
      wgmma_fp8_n192<1>(acc, da + 2ull, db + 2ull);
      wgmma_fp8_n192<1>(acc, da + 4ull, db + 4ull);
      wgmma_fp8_n192<1>(acc, da + 6ull, db + 6ull);
      wgmma_commit();
    };
    // A turn is a whole unit: this warpgroup's six chunks are in the ring when its turn starts (they were loaded while the
    // warpgroup before it multiplied), and its stores have the other two warpgroups' units as cover.
    runChunk(std::integral_constant<int, 0>{});
    runChunk(std::integral_constant<int, 1>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive(xeM + 0);
    runChunk(std::integral_constant<int, 2>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive(xeM + 1);
    runChunk(std::integral_constant<int, 3>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive(xeM + 2);
    runChunk(std::integral_constant<int, 4>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive(xeM + 3);
    runChunk(std::integral_constant<int, 5>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive(xeM + 4);
    // The last warpgroup of the round hands the turn back to warpgroup 0 only if that one has another round; a warpgroup
    // waits for its turn only if it has another round itself.
    if (!lastWg || next0) xa_bar_arrive(nxtBar, 256);
    wgmma_wait<0>();
    if (rel) mbar_arrive(xeM + 5);

    if (isVt) {
      // This warp's 16 rows: sample smp, tokens tg .. tg + 15 (one 16-key group).
      int smp, tg;
      if (smpUnits) { smp = un / p.nT64; tg = 64 * (un - smp * p.nT64) + 16 * wiw; }
      else          { const int row = 64 * un + 16 * wiw; smp = row / p.ntok; tg = row - smp * p.ntok; }
      if (smp < p.samples && tg < p.ntok) {
        const float alVt = p.alphaVt;
        const uint32_t mk = (tg + g < p.ntok ? 0xffffu : 0u) | (tg + g + 8 < p.ntok ? 0xffff0000u : 0u);
        const uint32_t sel = (g & 1) ? 0x3715u : 0x6240u;
        const bool pad = (tg + 16 >= p.ntok) && !(tg & 16);   // (the group after the last one of a 32-key pair: zeros)
        const size_t hstr = (size_t)p.nT64 * 3072;
        uint8_t* base = p.vt + (size_t)(smp * 16 + (col - 8) * 4) * hstr + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128
                      + (4 * (2 * tig + (g & 1)) + (g >> 1)) * 4;
#pragma unroll
        for (int j = 0; j < 24; ++j) {
          const int head = j / 6, d8 = j - 6 * head;
          uint32_t x = dg90_cvt_e4m3x2(acc[4 * j] * alVt, acc[4 * j + 1] * alVt)
                     | (dg90_cvt_e4m3x2(acc[4 * j + 2] * alVt, acc[4 * j + 3] * alVt) << 16);
          x &= mk;
          const uint32_t y = __shfl_xor_sync(~0u, x, 4);
          uint8_t* dst = base + (size_t)head * hstr + d8 * 512;
          *reinterpret_cast<uint32_t*>(dst) = __byte_perm(x, y, sel);
          if (pad) *reinterpret_cast<uint32_t*>(dst + 128) = 0u;
        }
      }
    } else if (isQk8) {
      const bool isQ = n0 < 768;
      const float alpha = (isQ ? p.alphaBlk[0] : p.alphaBlk[1]) * p.qkS, qs = p.qkS;
      const int cc0 = n0 - (isQ ? 0 : 768) + tig * 8;   // this thread's first column of a 32-column group, in its matrix
      const int r0 = 64 * un + wiw * 16 + g, r1 = r0 + 8;
      const bool lo = tig < 2;
#pragma unroll
      for (int t = 0; t < 2; ++t) {   // (a pair of heads at a time, so that no sector is written by two stores)
        uint2 wq[2][3];
        int ofs[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int gg = 3 * t + j;
          const int cc = cc0 + gg * 32, q6 = cc >> 3, head = q6 / 6, d = (q6 - head * 6) * 8, b = gg * 16;
          ofs[j] = head * 64 + d;
          float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
          if (isQ && p.qBias) {
            const float2* qb = reinterpret_cast<const float2*>(p.qBias + cc);
            const float2 v0 = __ldg(qb), v1 = __ldg(qb + 1), v2 = __ldg(qb + 2), v3 = __ldg(qb + 3);
            b0 = make_float4(__fmul_rn(v0.x, qs), __fmul_rn(v0.y, qs), __fmul_rn(v1.x, qs), __fmul_rn(v1.y, qs));
            b1 = make_float4(__fmul_rn(v2.x, qs), __fmul_rn(v2.y, qs), __fmul_rn(v3.x, qs), __fmul_rn(v3.y, qs));
          }
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int o = side ? 2 : 0;
            const uint32_t w0 = dg90_cvt_e4m3x2(__fmaf_rn(acc[b+o+0], alpha, b0.x),  __fmaf_rn(acc[b+o+1], alpha, b0.y))
                              | (dg90_cvt_e4m3x2(__fmaf_rn(acc[b+o+4], alpha, b0.z),  __fmaf_rn(acc[b+o+5], alpha, b0.w)) << 16);
            const uint32_t w1 = dg90_cvt_e4m3x2(__fmaf_rn(acc[b+o+8], alpha, b1.x),  __fmaf_rn(acc[b+o+9], alpha, b1.y))
                              | (dg90_cvt_e4m3x2(__fmaf_rn(acc[b+o+12], alpha, b1.z), __fmaf_rn(acc[b+o+13], alpha, b1.w)) << 16);
            wq[side][j] = make_uint2(w0, w1);
          }
        }
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row < p.M) {
            uint8_t* base = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024);
            // Whole 32-byte sectors a store instruction (ChatGPT's 12-19 order, plus the pads): a head is 48 bytes and 16 of
            // zeros. Of a pair of heads A, B the four lanes hold A[0, 32) (group 0), then the low lanes A[32, 48) and the
            // high lanes B[0, 16) (group 1), then B[16, 48) (group 2). The zeros after a head go out with the 16 data bytes
            // before them, from the lanes that have none there. (The plane's pads are zero from its first use on; written
            // again, no sector is left half-written, which the kernel that reads the plane pays for.)
            const int hA = ofs[0] - tig * 8, hB = ofs[2] - 16 - tig * 8;
            const uint2 z = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(base + ofs[0]) = wq[side][0];
            *reinterpret_cast<uint2*>(base + (lo ? ofs[2] : ofs[1])) = lo ? wq[side][2] : wq[side][1];
            *reinterpret_cast<uint2*>(base + (lo ? ofs[1] : hA + 48 + (tig - 2) * 8)) = lo ? wq[side][1] : z;
            *reinterpret_cast<uint2*>(base + (lo ? hB + 48 + tig * 8 : ofs[2])) = lo ? z : wq[side][2];
          }
        }
      }
    } else {
      // gate: s = 0.5 * tanh.approx.f16x2(0.5 * x) + 0.5, u = fma.rn.f16x2(s, 255, 1024): the u8 is the low byte (#815)
      constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
      const float ah = 0.5f * p.alphaBlk[3];
      auto enc2 = [&](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
        uint32_t h = pack_h2(x0 * ah, x1 * ah), th, sv, u;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
        return u;
      };
      const int r0 = 64 * un + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.M) {
          uint8_t* dst8 = p.g8 + (size_t)row * 768 + (n0 - 2304) + tig * 8;
#pragma unroll
          for (int gg = 0; gg < 6; ++gg) {
            const int b = gg * 16;
            uint32_t u01 = enc2(acc[b+o+0],  acc[b+o+1]);
            uint32_t u45 = enc2(acc[b+o+4],  acc[b+o+5]);
            uint32_t u89 = enc2(acc[b+o+8],  acc[b+o+9]);
            uint32_t ucd = enc2(acc[b+o+12], acc[b+o+13]);
            uint32_t w0, w1;
            asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w0) : "r"(u01), "r"(u45));
            asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(w1) : "r"(u89), "r"(ucd));
            *reinterpret_cast<uint2*>(dst8 + gg * 32) = make_uint2(w0, w1);
          }
        }
      }
    }
    if (hasNext) xa_bar_sync(myBar, 256);
  }
#endif
}

// mode: -1 auto (the rule below), 1 the same rule asked for by name, 2 wherever the kernel is valid.
// Rule: at least 16 row tiles of 192 (the range of the weight-resident forms).
inline bool launchMixXaWRes(const uint8_t* x8, int xRows, const uint8_t* w8, int n8,
                            const float* alpha8, int blkN, int M, int K,
                            const uint8_t* wv8, uint8_t* vt, int ntok, int samples, int heads, float alphaVt,
                            uint8_t* qk8, const float* qBias, float qkS, uint8_t* g8, int mode) {
  if (mode == 0 || K != 768 || n8 != 3072 || blkN != 768 || heads != 16 || !perm32On()) return false;
  if (!qk8 || !g8 || !wv8 || !vt || M <= 0 || xRows <= 0 || samples <= 0 || ntok < 96) return false;
  if ((((uintptr_t)qk8 | (uintptr_t)g8 | (uintptr_t)x8 | (uintptr_t)w8 | (uintptr_t)wv8) & 15) != 0) return false;
  const int sms = smCount();
  if (sms < 112) return false;
  if (mode < 2 && (M + 191) / 192 < 16) return false;
  const int krows = samples * ntok, nT64 = (ntok + 63) / 64;
  const bool vtCont = (ntok % 16) == 0;
  const int U = (M + 63) / 64, UV = vtCont ? (krows + 63) / 64 : samples * nT64;
  // Blocks a strip: all the card has. With whole-unit turns a block's time is its unit count, ceil(units / blocks a strip),
  // so a fuller grid ends sooner even where it does not save a round (800 tokens x 5: 132 blocks -2.9 pct diffusion, 112
  // blocks -1.4 pct, against mixWRes192K). The four V^T strips take the SMs that 16 equal strips would leave over.
  const int per = std::min(sms / 16, (U + 2) / 3);
  const int perV = std::min((sms - 12 * per) / 4, (UV + 2) / 3);
  if (per < 1 || perV < 1) return false;
  const int gridW = 12 * per + 4 * perV;
  if (gridW > sms) return false;
  constexpr int smemXa = 6 * 192 * 128 + 6 * 64 * 128 + 256;
  static_assert(smemXa <= 232448, "mixXaWResK smem");
  MixXaP pw{};
  makeMap2D(&pw.tmX64, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, 64);
  makeMap2D(&pw.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 192);
  makeMap2D(&pw.tmWv8, CU_TENSOR_MAP_DATA_TYPE_UINT8, wv8, K, heads * 48, (size_t)K, 128, 192);
  pw.vt = vt; pw.qk8 = qk8; pw.qBias = qBias; pw.g8 = g8;
  for (int q = 0; q < 4; ++q) pw.alphaBlk[q] = alpha8[std::min(q, n8 / blkN - 1)];
  pw.alphaVt = alphaVt; pw.qkS = qkS;
  pw.M = M; pw.krows = krows; pw.ntok = ntok; pw.nT64 = nT64; pw.samples = samples; pw.vtCont = vtCont ? 1 : 0;
  pw.per = per; pw.perV = perV; pw.U = U; pw.UV = UV;
  static LF_TLS bool aXa = false;
  if (!aXa) { CK(cudaFuncSetAttribute(mixXaWResK, cudaFuncAttributeMaxDynamicSharedMemorySize, smemXa)); aXa = true; }
  pdlLaunch(mixXaWResK, dim3((unsigned)gridW), dim3(512), smemXa, pw);
  return true;
}

inline bool launchMixWRes144(const uint8_t* x8, int xRows, const uint8_t* w8, int n8,
                              const float* alpha8, int blkN, int M, int K,
                              const uint8_t* wv8, uint8_t* vt, int ntok, int samples, int heads, float alphaVt,
                              uint8_t* qk8, const float* qBias, float qkS, uint8_t* g8) {
  // (#1062-Q: the X-as-A form first. AF3_QKV_XA=0 off, 2 wherever valid; a named AF3_QKV_WRES192 / AF3_QKV_WRES choice wins
  //  over the automatic rule)
  static const int qkvXa = []() {
    const char* e = getenv("AF3_QKV_XA");
    if (!e || !*e || strcmp(e, "auto") == 0) return -1;
    return atoi(e);
  }();
  static const bool xaFree = []() {
    const char* a = getenv("AF3_QKV_WRES192");
    const char* b = getenv("AF3_QKV_WRES");
    return !(a && *a && strcmp(a, "auto") != 0) && !(b && *b && strcmp(b, "auto") != 0);
  }();
  if (qkvXa > 0 || (qkvXa < 0 && xaFree)) {
    if (launchMixXaWRes(x8, xRows, w8, n8, alpha8, blkN, M, K, wv8, vt, ntok, samples, heads, alphaVt, qk8, qBias, qkS, g8,
                        qkvXa > 1 ? 2 : (qkvXa > 0 ? 1 : -1)))
      return true;
  }
  static const int qkvWRes192 = []() {
    const char* e = getenv("AF3_QKV_WRES192");
    if (!e || !*e || strcmp(e, "auto") == 0) return -1;
    return atoi(e);
  }();
  if (qkvWRes192 == 1 || qkvWRes192 == 2) {
    if (launchMixWRes192(x8, xRows, w8, n8, alpha8, blkN, M, K, wv8, vt, ntok, samples, heads, alphaVt, qk8, qBias, qkS, g8, qkvWRes192))
      return true;
  }
  static const int qkvWRes = []() {
    const char* e = getenv("AF3_QKV_WRES");
    if (!e || !*e || strcmp(e, "auto") == 0) return -1;
    return atoi(e);
  }();
  if (qkvWRes == 0) {
    if (qkvWRes192 < 0)
      return launchMixWRes192(x8, xRows, w8, n8, alpha8, blkN, M, K, wv8, vt, ntok, samples, heads, alphaVt, qk8, qBias, qkS, g8, -1);
    return false;
  }
  if (K != 768 || n8 != 3072 || blkN != 768 || heads != 16 || !perm32On()) return false;
  if (!qk8 || !g8 || !wv8 || !vt || M <= 0 || xRows <= 0 || samples <= 0 || ntok < 96) return false;
  if ((((uintptr_t)qk8 | (uintptr_t)g8 | (uintptr_t)x8 | (uintptr_t)w8 | (uintptr_t)wv8) & 15) != 0) return false;
  const int sms = smCount();
  if (sms < 112) return false;
  const bool vtCont = (ntok % 16) == 0;
  const int krows = samples * ntok;
  const int stockNHalf = vtCont ? (krows + 95) / 96 : samples * ((ntok + 95) / 96);
  const int stockTotal192 = 12 * ((M + 191) / 192) + 4 * ((stockNHalf + 1) / 2);
  const int stockRem192 = stockTotal192 % sms;
  if (qkvWRes < 0 && !(M >= 4200 && M <= 5600 && stockRem192 > 0 && stockRem192 <= 64)) {
    if (qkvWRes192 != 0)
      return launchMixWRes192(x8, xRows, w8, n8, alpha8, blkN, M, K, wv8, vt, ntok, samples, heads, alphaVt, qk8, qBias, qkS, g8, -1);
    return false;
  }
  const int nGRows = (M + 143) / 144;
  const int nVtPerSmp = (ntok + 143) / 144;
  const int nVtRows = vtCont ? ((krows + 143) / 144) : (samples * nVtPerSmp);
  const int maxRows = (nVtRows > nGRows) ? nVtRows : nGRows;
  if (maxRows <= 0) return false;
  const int rMax = sms / 16;
  int rWg = 0, rWvt = 0;
  if (qkvWRes >= 2) {
    const int roundsG = (nGRows + rMax - 1) / rMax;
    rWg = (nGRows + roundsG - 1) / roundsG;
    const int rem = (sms - 12 * rWg) / 4;
    rWvt = (rem > rWg) ? std::min(nVtRows, rem) : rWg;
  } else {
    const int rounds = (maxRows + rMax - 1) / rMax;
    rWg = rWvt = (maxRows + rounds - 1) / rounds;
  }
  const int gridW = 12 * rWg + 4 * rWvt;
  if (rWg < 1 || rWvt < 1 || gridW > sms) return false;
  constexpr int smemWRes = 6 * 192 * 128 + 3 * 144 * 128 + 3 * 9216 + 256;
  static_assert(smemWRes <= 232448, "mixWRes144K smem");
  MixWResP pw{};
  makeMap2D(&pw.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, 144);
  makeMap2D(&pw.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 192);
  makeMap2D(&pw.tmWv8, CU_TENSOR_MAP_DATA_TYPE_UINT8, wv8, K, heads * 48, (size_t)K, 128, 192);
  makeMap2D(&pw.tmQk8_64, CU_TENSOR_MAP_DATA_TYPE_UINT8, qk8, 2048, M, 2048, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&pw.tmQk8_Tail, CU_TENSOR_MAP_DATA_TYPE_UINT8, qk8, 2048, M, 2048, 128, 16, CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&pw.tmG8_144, CU_TENSOR_MAP_DATA_TYPE_UINT8, g8, 768, M, 768, 64, 144, CU_TENSOR_MAP_SWIZZLE_NONE);
  pw.vt = vt; pw.qk8 = qk8; pw.qBias = qBias; pw.g8 = g8;
  for (int q = 0; q < 4; ++q) pw.alphaBlk[q] = alpha8[std::min(q, n8 / blkN - 1)];
  pw.alphaVt = alphaVt; pw.qkS = qkS;
  pw.M = M; pw.krows = krows; pw.ntok = ntok; pw.nT64 = (ntok + 63) / 64; pw.samples = samples;
  pw.nGRows = nGRows; pw.nVtPerSmp = nVtPerSmp; pw.nVtRows = nVtRows; pw.vtCont = vtCont ? 1 : 0;
  pw.rWg = rWg; pw.rWvt = rWvt;
  static LF_TLS bool aWRes = false;
  if (!aWRes) { CK(cudaFuncSetAttribute(mixWRes144K<144>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemWRes)); aWRes = true; }
  pdlLaunch(mixWRes144K<144>, dim3((unsigned)gridW), dim3(512), smemWRes, pw);
  return true;
}

// (the deal: longest tile first to the CTA with the least so far. c8 = an e4m3 tile's time in f16 tiles, AF3_QKVG8_C8)
template <int ST>
inline bool launchMixTile192Persist(const half* x16, const half* wqk16, int n16, const uint8_t* x8, int xRows, const uint8_t* w8, int n8, int col8,
                                    const float* alpha8, int blkN, half* out, int M, int ld, int K, int liveM,
                                    const uint8_t* wv8, uint8_t* vt, int ntok, int samples, int heads, float alphaVt,
                                    int skipLo = 0, int skipHi = 0, uint8_t* qk8 = nullptr, const float* qBias = nullptr, float qkS = 1.f, uint8_t* g8 = nullptr) {
  // (qk8: w8's column tiles below 2 blkN - [q | k] - become kind 3 tiles, stored e4m3 into qk8 instead of f16 into out)
  // (skipLo, skipHi: column tiles of w8 that get no kind 1 tile - AF3_QKVG8=4, where w8 is [q | k | v | gate] and V is made
  //  as V^T by the kind 2 tiles. n16 = 0: no f16 tile at all)
  constexpr int BM = 192, BN = 192;
  constexpr int smem = ST * (BM + BN) * 128 + 128;
  static_assert(smem <= 232448, "mixTile192PersistK smem");
  const int sms = smCount();
  const int mTiles = (M + BM - 1) / BM, t16 = mTiles * (n16 / BN), t8 = mTiles * (n8 / BN - (skipHi - skipLo));
  // (kind 2's halves: 96 rows of x8 each, 16-aligned inside their sample - see the kernel's head)
  const bool vtCont = (ntok % 16) == 0;
  const int nHalf = !wv8 ? 0 : vtCont ? (samples * ntok + 95) / 96 : samples * ((ntok + 95) / 96);
  const int rTiles = (nHalf + 1) / 2, tvt = wv8 ? (heads * 48 / BM) * rTiles : 0;
  if (wv8 && ntok < 96) return false;
  const int total = t16 + t8 + tvt, grid = std::min(total, sms);
  if (mTiles > 1023 || grid <= 0) return false;
  static const float c8 = getenv("AF3_QKVG8_C8") ? (float)atof(getenv("AF3_QKVG8_C8")) : 0.6f;
  struct Tab { int32_t* dev = nullptr; int maxT = 0; };
  static LF_TLS std::map<std::array<int, 8>, Tab> tabs;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& t : tabs) if (t.second.dev) CK(cudaFreeAsync(t.second.dev, STREAM)); tabs.clear(); }); hooked = true; }
  Tab& tb = tabs[{ M, n16, n8 + (skipLo << 20) + (skipHi << 25) + (qk8 ? 1 << 30 : 0), tvt, ntok, sms, (int)(c8 * 1000), samples }];
  if (!tb.dev) {
    PackStreamScope ps;
    std::vector<std::vector<int32_t>> lst(grid);
    std::vector<float> load(grid, 0.f);
    std::vector<int32_t> fT, eT;
    for (int nt = 0; nt < n16 / BN; ++nt) for (int mt = 0; mt < mTiles; ++mt) fT.push_back(0 | (mt << 2) | (nt << 12));
    for (int nt = 0; nt < n8 / BN; ++nt) {
      if (nt >= skipLo && nt < skipHi) continue;
      for (int mt = 0; mt < mTiles; ++mt) eT.push_back(((qk8 && nt * BN < 2 * blkN) ? 3 : 1) | (mt << 2) | (nt << 12));
    }
    for (int b = 0; b < rTiles && wv8; ++b) for (int ct = 0; ct < heads * 48 / BM; ++ct) eT.push_back(2 | (ct << 2) | (b << 12));
    const int F = (int)fT.size(), E = (int)eT.size();
    // The least peak load (ChatGPT's DP, 2026-12-18): under a budget B a CTA holding j f16 tiles takes floor((B - j) / c8) e4m3
    // tiles; dp[i][f] = the most e4m3 tiles i CTAs take beside f f16 tiles. The smallest B = a + b c8 that fits wins.
    // AF3_QKVG8_DEAL=0: longest tile first to the least loaded CTA instead.
    static const bool dealDp = !(getenv("AF3_QKVG8_DEAL") && !atoi(getenv("AF3_QKVG8_DEAL")));
    std::vector<int> js;
    float budget = 0.f;
    if (dealDp) {
      auto fits = [&](float B, std::vector<int>* out) {
        const int jm = (int)floorf(B + 1e-4f);
        std::vector<std::vector<int>> dp(grid + 1, std::vector<int>(F + 1, -1)), bk(grid + 1, std::vector<int>(F + 1, 0));
        dp[0][0] = 0;
        for (int i = 1; i <= grid; ++i)
          for (int f = 0; f <= F; ++f)
            for (int j = 0; j <= jm && j <= f; ++j) {
              if (dp[i - 1][f - j] < 0) continue;
              const int v = dp[i - 1][f - j] + (int)floorf((B - (float)j) / c8 + 1e-4f);
              if (v > dp[i][f]) { dp[i][f] = v; bk[i][f] = j; }
            }
        if (dp[grid][F] < E) return false;
        if (out) { out->assign(grid, 0); int f = F; for (int i = grid; i >= 1; --i) { (*out)[i - 1] = bk[i][f]; f -= bk[i][f]; } }
        return true;
      };
      std::vector<float> cand;
      for (int a = 0; a <= F / grid + 2; ++a) for (int b = 0; b <= E / grid + 4; ++b) cand.push_back((float)a + (float)b * c8);
      std::sort(cand.begin(), cand.end());
      for (float B : cand) if (B > 0.f && fits(B, &js)) { budget = B; break; }
    }
    static const bool vtShortEnv = !(getenv("AF3_QKVG8_VTSHORT") && !atoi(getenv("AF3_QKVG8_VTSHORT")));
    const int tShort = E / grid, hLong = E % grid;
    const bool useVtShort = vtShortEnv && F == 0 && qk8 && tvt > 0 && grid == 132 && hLong > 0 &&
                            tShort >= 4 && (grid - hLong) * tShort >= tvt;
    if (useVtShort) {
      // ChatGPT #400: bucket eT by {1 (gate), 3 (qk8), 2 (V^T)} and deal long CTAs [0, hLong) first
      // so all expensive V^T tiles land on short CTAs [hLong, grid), trimming the 1400 8a2 critical tail.
      std::vector<int32_t> ord;
      ord.reserve(E);
      for (int k : {1, 3, 2}) for (int32_t c : eT) if ((c & 3) == k) ord.push_back(c);
      int pos = 0;
      for (int r = 0; r < tShort + 1; ++r)
        for (int i = 0; i < hLong; ++i) { lst[i].push_back(ord[pos++]); load[i] += c8; }
      for (int r = 0; r < tShort; ++r)
        for (int i = hLong; i < grid; ++i) { lst[i].push_back(ord[pos++]); load[i] += c8; }
    } else if (budget > 0.f) {
      int fi = 0;
      for (int i = 0; i < grid; ++i) for (int j = 0; j < js[i]; ++j) { lst[i].push_back(fT[fi++]); load[i] += 1.f; }
      for (int e = 0; e < E; ++e) {              // (an e4m3 tile to the least loaded CTA that still has room under the budget)
        int best = -1;
        for (int i = 0; i < grid; ++i) if (load[i] + c8 <= budget + 1e-4f && (best < 0 || load[i] < load[best] - 1e-6f)) best = i;
        if (best < 0) { best = 0; for (int i = 1; i < grid; ++i) if (load[i] < load[best]) best = i; }
        lst[best].push_back(eT[e]); load[best] += c8;
      }
    } else {
      auto give = [&](int32_t code, float c) {
        int best = 0;
        for (int i = 1; i < grid; ++i) if (load[i] < load[best] - 1e-6f) best = i;
        lst[best].push_back(code); load[best] += c;
      };
      for (int32_t c : fT) give(c, 1.f);
      for (int32_t c : eT) give(c, c8);
    }
    if (getenv("AF3_QKVG8_SHOW")) {
      float pk = 0.f; int idle = 0;
      for (int i = 0; i < grid; ++i) { pk = std::max(pk, load[i]); idle += lst[i].empty(); }
      fprintf(stderr, "mixTile: M %d f16 %d e4m3 %d (V^T %d) on %d CTAs, c8 %.2f: peak %.2f, mean %.2f, idle %d, %s\n", M, F, E, tvt, grid, c8, pk,
              ((float)F + (float)E * c8) / (float)grid, idle, budget > 0.f ? "dp" : "greedy");
    }
    static const int rotVt = getenv("AF3_QKVG8_ROTVT") ? atoi(getenv("AF3_QKVG8_ROTVT")) : 2;
    if (rotVt > 0 && tvt > 0) {
      for (auto& l : lst) {
        if (rotVt == 2) {
          std::stable_partition(l.begin(), l.end(), [](int32_t c) { return (c & 3) == 2; });
        } else if (l.size() >= 3 && (l.back() & 3) == 2) {
          int k = (int)l.size() - 2;
          while (k >= 1 && (l[k] & 3) == 2) --k;
          if (k >= 1) { int32_t tmp = l[k]; l.erase(l.begin() + k); l.push_back(tmp); }
        }
      }
    }
    size_t mx = 0;
    for (auto& l : lst) mx = std::max(mx, l.size());
    tb.maxT = (int)mx + 1;
    std::vector<int32_t> flat((size_t)grid * tb.maxT + 2 * (size_t)rTiles + 2, -1);       // (the table, then the halves' rows)
    for (int i = 0; i < grid; ++i) for (size_t j = 0; j < lst[i].size(); ++j) flat[(size_t)i * tb.maxT + j] = lst[i][j];
    {
      int32_t* seg = flat.data() + (size_t)grid * tb.maxT;
      const int perS = (ntok + 95) / 96;
      for (int h = 0; h < nHalf; ++h) seg[h] = vtCont ? h * 96 : (h / perS) * ntok + (h % perS) * 96;
    }
    CK(cudaMalloc(&tb.dev, flat.size() * sizeof(int32_t)));
    if (!ps.relaxed) {
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(tb.dev, flat.data(), flat.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    } else {
      CK(cudaMemcpyAsync(tb.dev, flat.data(), flat.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ps.st));
    }
  }
  MixP p{};
  makeMap2D(&p.tmX16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, K, M, (size_t)K * 2, 64, 96);
  makeMap2D(&p.tmW16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqk16, K, n16 > 0 ? n16 : BN, (size_t)K * 2, 64, 96);      // (n16 = 0: never loaded)
  makeMap2D(&p.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, 96);
  makeMap2D(&p.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 96);
  makeMap2D(&p.tmWv8, CU_TENSOR_MAP_DATA_TYPE_UINT8, wv8 ? wv8 : w8, K, wv8 ? heads * 48 : n8, (size_t)K, 128, 96);
  p.out = out; p.vt = vt; p.tab = tb.dev; p.maxT = tb.maxT; p.M = M; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = ld;
  p.col8 = col8; p.blkN = blkN;
  for (int q = 0; q < 4; ++q) p.alphaBlk[q] = alpha8[std::min(q, n8 / blkN - 1)];
  p.qk8 = qk8; p.qBias = qBias; p.qkS = qkS; p.g8 = g8;
  p.ntok = ntok; p.nT64 = (ntok + 63) / 64; p.heads = heads; p.samples = samples; p.alphaVt = alphaVt;
  p.seg = tb.dev + (size_t)grid * tb.maxT; p.vtCont = vtCont ? 1 : 0;
  if (dgHaccOn(M, ld)) {
    static LF_TLS bool aH = false;
    if (!aH) { CK(cudaFuncSetAttribute(mixTile192PersistK<ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); aH = true; }
    pdlLaunch(mixTile192PersistK<ST, true>, dim3((unsigned)grid), dim3(512), smem, p);
  } else {
    static LF_TLS bool a1 = false;
    if (!a1) { CK(cudaFuncSetAttribute(mixTile192PersistK<ST, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
    pdlLaunch(mixTile192PersistK<ST, false>, dim3((unsigned)grid), dim3(512), smem, p);
  }
  return true;
}

template <int SD>
__device__ __forceinline__ void wgmma_f16h_n160(uint32_t (&d)[40], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39])
      : "l"(da), "l"(db));
  }
}
// (fable) the one-wave mixture with the work levelled across the SMs (ChatGPT 12-18 23:59): an e4m3 tile runs at twice an f16
// tile's rate, so equal tiles leave the f16 ones setting the kernel's time. Here [q | k] is 10 column tiles of 160 (the last one's
// columns past n16 are zero-weight products, not stored) and [v | gate] 6 of 256: grid (mTiles, 16) = 128 CTAs at 1,008 rows,
// 31 M f16 flops against 50 M e4m3 flops a tile. f16 accumulators only (the caller falls back to the even form without them).
struct MixOWSP {
  CUtensorMap tmX16, tmW16, tmX8, tmW8;
  half* out;
  int M, liveM, ld, n16, col8, blkN;
  float alphaBlk[4];
};
template <int ST>
__global__ void __launch_bounds__(256, 1)
mixOneWaveSplitK(const __grid_constant__ MixOWSP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, NT16 = 10, AB = BM * 128, BB16 = 160 * 128, BB8 = 256 * 128;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * (AB + BB8));
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if ((int)blockIdx.y < NT16) {
    // ---- f16 [q | k], 128 x 160, f16 accumulators
    constexpr int BK = 64, nch = 768 / BK, BB = BB16, SB = AB + BB;
    const int n0 = (int)blockIdx.y * 160;
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
      fence_barrier_init();
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB, &p.tmW16, bars + 0, 0, n0);
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (tid == 0) {
      tma_load_2d(sA, &p.tmX16, bars + 0, 0, m0);
#pragma unroll
      for (int s = 1; s < ST; ++s) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW16, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX16, bars + s, s * BK, m0);
      }
    }
    __syncthreads();
    const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
    const uint64_t dB0 = desc_sw128(smem_u32(sB));
    uint32_t acc[40];
    auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
      constexpr int SD = decltype(sdTag)::value;
      wgmma_fence();
      wgmma_f16h_n160<SD>(acc, dA,        dB);
      wgmma_f16h_n160<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16h_n160<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16h_n160<1> (acc, dA + 6ull, dB + 6ull);
      wgmma_commit();
    };
    mbar_wait(bars + 0, 0);
    mma4(std::integral_constant<int, 0>{}, dA0, dB0);
    auto stepCh = [&](int ch) {
      const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
      mbar_wait(bars + cur, (ch / ST) & 1);
      mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
      if (nxtCh < nch) {
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sB + rs * BB, &p.tmW16, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sA + rs * AB, &p.tmX16, bars + rs, nxtCh * BK, m0);
        }
      }
    };
#pragma unroll 4
    for (int ch = 1; ch < nch; ++ch) { stepCh(ch); }
    wgmma_wait<0>();
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.ld + n0 + tig * 8;
        __half2 mx{};
#pragma unroll
        for (int gg = 0; gg < 5; ++gg) {
          const int b = gg * 8;
          const uint32_t w0 = acc[b + o + 0], w1 = acc[b + o + 2], w2 = acc[b + o + 4], w3 = acc[b + o + 6];
          if (n0 + gg * 32 < p.n16) {          // (whole 32-column groups: n16 is a multiple of 32)
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
            mx = dgStepMaxAbs(mx, w0, w1); mx = dgStepMaxAbs(mx, w2, w3);
          }
        }
        if (row < p.liveM) { dgMarkOvf(dgExpCarry2(*reinterpret_cast<const uint32_t*>(&mx))); }
      }
    }
  } else {
    // ---- e4m3 [v | gate] from x8, 128 x 256: fp8ZeroYTileK<2, 256, ST, 768, BLK>
    constexpr int BK = 128, nch = 768 / BK, BB = BB8, SB = AB + BB;
    const int n0 = ((int)blockIdx.y - NT16) * 256;
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
      fence_barrier_init();
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,            &p.tmW8, bars + 0, 0, n0);
      tma_load_2d(sB + 128 * BK, &p.tmW8, bars + 0, 0, n0 + 128);
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (tid == 0) {
      tma_load_2d(sA, &p.tmX8, bars + 0, 0, m0);
#pragma unroll
      for (int s = 1; s < ST; ++s) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,            &p.tmW8, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 128 * BK, &p.tmW8, bars + s, s * BK, n0 + 128);
        tma_load_2d(sA + s * AB,            &p.tmX8, bars + s, s * BK, m0);
      }
    }
    __syncthreads();
    const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
    const uint64_t dB0 = desc_sw128(smem_u32(sB));
    float acc[64], acc1[64];
    auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
      wgmma_fence();
      wgmma_fp8_n128<SD>(acc,  dA,        dB);
      wgmma_fp8_n128<SD>(acc1, dA,        dB1);
      wgmma_fp8_n128<1> (acc,  dA + 2ull, dB  + 2ull);
      wgmma_fp8_n128<1> (acc1, dA + 2ull, dB1 + 2ull);
      wgmma_fp8_n128<1> (acc,  dA + 4ull, dB  + 4ull);
      wgmma_fp8_n128<1> (acc1, dA + 4ull, dB1 + 4ull);
      wgmma_fp8_n128<1> (acc,  dA + 6ull, dB  + 6ull);
      wgmma_fp8_n128<1> (acc1, dA + 6ull, dB1 + 6ull);
      wgmma_commit();
    };
    mbar_wait(bars + 0, 0);
    mma4(std::integral_constant<int, 0>{}, dA0, dB0);
    auto stepCh = [&](int ch) {
      const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
      mbar_wait(bars + cur, (ch / ST) & 1);
      mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
      if (nxtCh < nch) {
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sB + rs * BB,            &p.tmW8, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sB + rs * BB + 128 * BK, &p.tmW8, bars + rs, nxtCh * BK, n0 + 128);
          tma_load_2d(sA + rs * AB,            &p.tmX8, bars + rs, nxtCh * BK, m0);
        }
      }
    };
#pragma unroll
    for (int ch = 1; ch < nch; ++ch) { stepCh(ch); }
    wgmma_wait<0>();
    const float alpha = p.alphaBlk[n0 / p.blkN];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.ld + p.col8 + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(acc[b+o+0] * alpha,  acc[b+o+1] * alpha),
            pack_h2(acc[b+o+4] * alpha,  acc[b+o+5] * alpha),
            pack_h2(acc[b+o+8] * alpha,  acc[b+o+9] * alpha),
            pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha));
          *reinterpret_cast<uint4*>(dst + 128 + gg * 32) = make_uint4(
            pack_h2(acc1[b+o+0] * alpha,  acc1[b+o+1] * alpha),
            pack_h2(acc1[b+o+4] * alpha,  acc1[b+o+5] * alpha),
            pack_h2(acc1[b+o+8] * alpha,  acc1[b+o+9] * alpha),
            pack_h2(acc1[b+o+12] * alpha, acc1[b+o+13] * alpha));
        }
      }
    }
  }
#endif
}
template <int ST>
inline bool launchMixOneWaveSplit(const half* x16, const half* wqk16, int n16, const uint8_t* x8, int xRows, const uint8_t* w8, int n8, int col8,
                                  const float* alpha8, int blkN, half* out, int M, int ld, int K, int liveM) {
  constexpr int BM = 128;
  constexpr int smem = ST * (BM + 256) * 128 + 128;
  static_assert(smem <= 232448, "mixOneWaveSplitK smem");
  static const int ow = getenv("AF3_QKVG8_OW") ? atoi(getenv("AF3_QKVG8_OW")) : 2;        // (0: neither one-wave form; 1: the even one; 2: this)
  const int mTiles = (M + BM - 1) / BM;
  if (ow != 2 || K != 768 || n16 != 1536 || n8 != 1536 || (blkN % 256) || n8 / blkN > 4 || mTiles * 16 > smCount() || !dgHaccEligible(M, 3072))
    return false;
  dgHaccOn(M, 3072);
  MixOWSP p{};
  makeMap2D(&p.tmX16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, K, M, (size_t)K * 2, 64, BM);
  makeMap2D(&p.tmW16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqk16, K, n16, (size_t)K * 2, 64, 160);
  makeMap2D(&p.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, BM);
  makeMap2D(&p.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 128);
  p.out = out; p.M = M; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = ld; p.n16 = n16; p.col8 = col8; p.blkN = blkN;
  for (int q = 0; q < n8 / blkN; ++q) p.alphaBlk[q] = alpha8[q];
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(mixOneWaveSplitK<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(mixOneWaveSplitK<ST>, dim3((unsigned)mTiles, 16u), dim3(256), smem, p);
  return true;
}

// (fable) ONE WAVE of the same mixture, for row counts where every tile has its own SM: QKVG at up to 1,024 rows (200 tokens x 5).
// The persistent 192 x 192 form above pays from two waves up; inside one wave it loses to f16Tile192ZeroYK (+2.6 us a call at
// 1,000 rows: 96 larger tiles on 96 SMs against 128 smaller ones on 128). This is that kernel's grid, 128 x 192 tiles, with the
// columns past n16 run as e4m3 products of x8 (fp8ZeroYTileK<2, 192, .., BLK>'s body): grid (mTiles, (n16 + n8) / 192), column
// tile y < n16 / 192 is f16 [q | k], the rest e4m3 [v | gate]. Both bodies stage 128 x 64 f16 = 128 x 128 e4m3 bytes a chunk, so
// the shared memory layout is one. AF3_QKVG8_OW=0: off.
struct MixOWP {
  CUtensorMap tmX16, tmW16, tmX8, tmW8;
  half* out;
  int M, liveM, ld, nt16, col8, blkN;
  float alphaBlk[4];
};
template <int ST, bool HACC>
__global__ void __launch_bounds__(256, 1)
mixOneWave128x192K(const __grid_constant__ MixOWP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 192, AB = BM * 128, BB = BN * 128, SB = AB + BB;      // (bytes a stage: 64 k of f16 or 128 k of e4m3)
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if ((int)blockIdx.y < p.nt16) {
    // ---- f16 [q | k]: f16Tile192ZeroYK<ST, 768, HACC>
    constexpr int BK = 64, nch = 768 / BK;
    const int n0 = (int)blockIdx.y * BN;
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
      fence_barrier_init();
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,               &p.tmW16, bars + 0, 0, n0);
      tma_load_2d(sB + 96 * BK * 2, &p.tmW16, bars + 0, 0, n0 + 96);
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (tid == 0) {
      tma_load_2d(sA, &p.tmX16, bars + 0, 0, m0);
#pragma unroll
      for (int s = 1; s < ST; ++s) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,               &p.tmW16, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW16, bars + s, s * BK, n0 + 96);
        tma_load_2d(sA + s * AB,               &p.tmX16, bars + s, s * BK, m0);
      }
    }
    __syncthreads();
    const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
    const uint64_t dB0 = desc_sw128(smem_u32(sB));
    std::conditional_t<HACC, uint32_t[48], float[96]> acc;
    auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
      constexpr int SD = decltype(sdTag)::value;
      wgmma_fence();
      if constexpr (HACC) {
        wgmma_f16h_n192<SD>(acc, dA,        dB);
        wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16_n192<SD>(acc, dA,        dB);
        wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
      }
      wgmma_commit();
    };
    mbar_wait(bars + 0, 0);
    mma4(std::integral_constant<int, 0>{}, dA0, dB0);
    auto stepCh = [&](int ch) {
      const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
      mbar_wait(bars + cur, (ch / ST) & 1);
      mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
      if (nxtCh < nch) {
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sB + rs * BB,               &p.tmW16, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sB + rs * BB + 96 * BK * 2, &p.tmW16, bars + rs, nxtCh * BK, n0 + 96);
          tma_load_2d(sA + rs * AB,               &p.tmX16, bars + rs, nxtCh * BK, m0);
        }
      }
    };
#pragma unroll 4
    for (int ch = 1; ch < nch; ++ch) { stepCh(ch); }
    wgmma_wait<0>();
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.ld + n0 + tig * 8;
        if constexpr (HACC) {
          dgStoreAndCheck<6>(dst, acc, side ? 1 : 0, row, p.liveM);
        } else {
          const int o = side ? 2 : 0;
#pragma unroll
          for (int gg = 0; gg < 6; ++gg) {
            const int b = gg * 16;
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(pack_h2(acc[b+o+0], acc[b+o+1]), pack_h2(acc[b+o+4], acc[b+o+5]),
                                                                  pack_h2(acc[b+o+8], acc[b+o+9]), pack_h2(acc[b+o+12], acc[b+o+13]));
          }
        }
      }
    }
  } else {
    // ---- e4m3 [v | gate] from x8: fp8ZeroYTileK<2, 192, ST, 768, BLK>
    constexpr int BK = 128, nch = 768 / BK;
    const int n0 = ((int)blockIdx.y - p.nt16) * BN;
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
      fence_barrier_init();
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB,           &p.tmW8, bars + 0, 0, n0);
      tma_load_2d(sB + 96 * BK, &p.tmW8, bars + 0, 0, n0 + 96);
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (tid == 0) {
      tma_load_2d(sA, &p.tmX8, bars + 0, 0, m0);
#pragma unroll
      for (int s = 1; s < ST; ++s) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,           &p.tmW8, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK, &p.tmW8, bars + s, s * BK, n0 + 96);
        tma_load_2d(sA + s * AB,           &p.tmX8, bars + s, s * BK, m0);
      }
    }
    __syncthreads();
    const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK));
    const uint64_t dB0 = desc_sw128(smem_u32(sB));
    float acc[96];
    auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
      constexpr int SD = decltype(sdTag)::value;
      wgmma_fence();
      wgmma_fp8_n192<SD>(acc, dA,        dB);
      wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
      wgmma_commit();
    };
    mbar_wait(bars + 0, 0);
    mma4(std::integral_constant<int, 0>{}, dA0, dB0);
    auto stepCh = [&](int ch) {
      const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
      mbar_wait(bars + cur, (ch / ST) & 1);
      mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
      if (nxtCh < nch) {
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sB + rs * BB,           &p.tmW8, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sB + rs * BB + 96 * BK, &p.tmW8, bars + rs, nxtCh * BK, n0 + 96);
          tma_load_2d(sA + rs * AB,           &p.tmX8, bars + rs, nxtCh * BK, m0);
        }
      }
    };
#pragma unroll
    for (int ch = 1; ch < nch; ++ch) { stepCh(ch); }
    wgmma_wait<0>();
    const float alpha = p.alphaBlk[n0 / p.blkN];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * p.ld + p.col8 + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 6; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(acc[b+o+0] * alpha,  acc[b+o+1] * alpha),
            pack_h2(acc[b+o+4] * alpha,  acc[b+o+5] * alpha),
            pack_h2(acc[b+o+8] * alpha,  acc[b+o+9] * alpha),
            pack_h2(acc[b+o+12] * alpha, acc[b+o+13] * alpha));
        }
      }
    }
  }
#endif
}
// (false: not this shape - the caller's other forms. x16 [M][K] f16, x8 [xRows][K] e4m3; wqk16 the k-major perm32 weight's first
//  n16 rows, w8 [n8][K] e4m3 perm32; out rows of ld, the f16 part at column 0, the e4m3 part at col8 with alpha8[n0 / blkN])
template <int ST>
inline bool launchMixOneWave128(const half* x16, const half* wqk16, int n16, const uint8_t* x8, int xRows, const uint8_t* w8, int n8, int col8,
                                const float* alpha8, int blkN, half* out, int M, int ld, int K, int liveM) {
  constexpr int BM = 128, BN = 192;
  constexpr int smem = ST * (BM + BN) * 128 + 128;
  static_assert(smem <= 232448, "mixOneWave128x192K smem");
  static const bool on = !(getenv("AF3_QKVG8_OW") && !atoi(getenv("AF3_QKVG8_OW")));     // (0 off; 1 this; 2, the default: the levelled form first)
  const int mTiles = (M + BM - 1) / BM, nt16 = n16 / BN, nt8 = n8 / BN;
  if (!on || K != 768 || (n16 % BN) || (n8 % BN) || (blkN % BN) || n8 / blkN > 4 || mTiles * (nt16 + nt8) > smCount()) return false;
  MixOWP p{};
  makeMap2D(&p.tmX16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, K, M, (size_t)K * 2, 64, BM);
  makeMap2D(&p.tmW16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqk16, K, n16, (size_t)K * 2, 64, 96);
  makeMap2D(&p.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, xRows, (size_t)K, 128, BM);
  makeMap2D(&p.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, n8, (size_t)K, 128, 96);
  p.out = out; p.M = M; p.liveM = (liveM > 0 && liveM < M) ? liveM : M; p.ld = ld; p.nt16 = nt16; p.col8 = col8; p.blkN = blkN;
  for (int q = 0; q < n8 / blkN; ++q) p.alphaBlk[q] = alpha8[q];
  const dim3 gr((unsigned)mTiles, (unsigned)(nt16 + nt8));
  if (dgHaccOn(M, 3072)) {
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(mixOneWave128x192K<ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(mixOneWave128x192K<ST, true>, gr, dim3(256), smem, p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute(mixOneWave128x192K<ST, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
    pdlLaunch(mixOneWave128x192K<ST, false>, gr, dim3(256), smem, p);
  }
  return true;
}

// (fable, off-grid 12-19) ZY_LO: the lower row bound of the 64-row ZeroY OUT / DOWN forms. It was 896 (180 tokens x 5 samples), set
// where the forms were measured; below it 100..179-token jobs ran fp8TileK / fp8CtK / f16CtK and spent MORE diffusion time than a
// 200-token job. From 240 rows the forms give the same bytes as those and 4-12% less diffusion (GH200, 48..176 tokens, both arms)
constexpr int ZY_LO = 240;
inline bool useZy64x96(int M) {
  static const bool on = !(getenv("AF3_ZY64X96") && !atoi(getenv("AF3_ZY64X96")));
  return on && M >= ZY_LO && M <= 1024 && ((M + 63) / 64) * 8 <= smCount();
}

inline bool useZy192(int M) {
  static const bool on = !(getenv("AF3_ZY192") && !atoi(getenv("AF3_ZY192")));
  // Exact 1-wave only (M <= 3072 on 132 SMs: L=600 -> 128 CTAs -> -10.0 ms byte-exact; multi-wave regresses vs cuBLASLt)
  return on && M > 1536 && !use522Ct(M) && ((M + 191) / 192) * 8 <= smCount();
}

inline bool useZy261(int M) {
  static const bool on = !(getenv("AF3_ZY261") && !atoi(getenv("AF3_ZY261")));
  return on && M >= ZY_LO && M <= 1408 && ((M + 63) / 64) * 6 <= smCount();
}

inline bool useZy1wLong(int M) {
  static const bool on = !(getenv("AF3_OUT1W") && !atoi(getenv("AF3_OUT1W")));
  return on && M > 3072 && ((M + 191) / 192) * 3 <= smCount();
}
inline bool useZy1wLongDown(int M) {
  // With DG_HACC active on 192x192 (M=6000 at L=1200), 192x192 beats cuBLASLt FP32-accum (-4.85/-4.38 ms diff);
  // keep the FP32 fallback to cuBLASLt when HACC is off or on overflow retry (AF3_DOWN_1200_HACC=0 opt-out).
  static const bool down1200Hacc = !(getenv("AF3_DOWN_1200_HACC") && !atoi(getenv("AF3_DOWN_1200_HACC")));
  const int sms = smCount();
  const bool is192x192 = (((M + 127) / 128) * 3 > sms) && (((M + 191) / 192) * 4 <= sms);
  return useZy1wLong(M) && (!is192x192 || (down1200Hacc && dgHaccEligible(M, 768)));
}
inline bool useZy1wLong8(int M) {
  static const bool on = !(getenv("AF3_OUT1W8") && !atoi(getenv("AF3_OUT1W8")));
  return on && M > 1536 && !use522Ct(M) && ((M + 191) / 192) * 3 <= smCount();
}

inline bool zy522On() {
  static const bool on = !(getenv("AF3_ZY522") && !atoi(getenv("AF3_ZY522")));
  return on && perm32On();
}
inline bool useFp8OutZy(int M, int K, int N, const half* out) {
  return fp8TriHopper() && (stageMask() & 1) && K == 768 && N == 768 && (((uintptr_t)out & 15) == 0) && (use522Ct8(M) || useZy261(M) || useZy1wLong8(M)) && zy522On();
}
// (96-column tiles where they put one tile on more SMs than the forms below: 64 x 96 through 1,024 rows (16 x 8 = 128 CTAs at 200
//  tokens, where the 128 x 64 / 64 x 128 forms have 96), 128 x 96 for 1,537..2,048 rows (128 CTAs at 400, 128 x 128 has 96).
//  The same products in the same order, f32 sums: bytes unchanged. AF3_ZY8_N96: bit 1 = the 64-row window, bit 2 = the 128-row one)
inline int zy8N96(int M) {
  static const int on = getenv("AF3_ZY8_N96") ? atoi(getenv("AF3_ZY8_N96")) : 3;
  if ((on & 1) && M >= ZY_LO && M <= 1408 && ((M + 63) / 64) * 8 <= smCount()) return 1;
  if ((on & 2) && M > 1408 && use522Ct8(M) && ((M + 127) / 128) * 8 <= smCount()) return 2;
  return 0;
}
inline void runFp8OutZy(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, float alpha, int liveM = -1) {
  if (toma_short90::short132On() && M >= ZY_LO && M <= 528 && smCount() >= 132) {
    toma_short90::launchFp8OutDown64x48(x8, w8Perm32, out, M, 768, alpha, pdlNow(), STREAM);
    return;
  }
  static const bool out8N64 = !(getenv("AF3_OUT8_N64") && !atoi(getenv("AF3_OUT8_N64")));
  if (const int n96 = zy8N96(M)) {
    // (seven stages for six K chunks: the seventh is never filled, but at 143,488 B of shared memory the call is ~0.3 us shorter
    //  than at 123,008 B on a 200-token fold - measured, GH200 12-19, stages 6 | 7 | 8 = 190.1 | 188.7 | 190.3 ms of diffusion)
    if (n96 == 1) launchFp8ZeroYTile<1, 96, 7, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
    else          launchFp8ZeroYTile<2, 96, 5, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  }
  else if (M <= 1408 && out8N64 && ((M + 127) / 128) * 12 <= smCount())
    launchFp8ZeroY2WgN64<6, 768>(x8, w8Perm32, out, M, 768, 768, alpha);
  else if (M <= 1408) launchFp8ZeroY1Wg<6, 768>(x8, w8Perm32, out, M, 768, 768, alpha);
  else if (use522Ct8(M)) launchFp8ZeroY2Wg<5, 768>(x8, w8Perm32, out, M, 768, 768, alpha);
  else if (((M + 191) / 192) * 8 <= smCount()) launchFp8ZeroYTile<3, 96,  6, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  else if (((M + 127) / 128) * 4 <= smCount()) launchFp8ZeroYTile<2, 192, 5, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  else if (((M + 127) / 128) * 3 <= smCount()) launchFp8ZeroYTile<2, 256, 4, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  else if (((M + 191) / 192) * 4 <= smCount()) launchFp8ZeroYTile<3, 192, 4, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  else {
    static const bool z8_4192 = !(getenv("AF3_ZY8_4X192") && !atoi(getenv("AF3_ZY8_4X192")));
    if (z8_4192 && ((M + 255) / 256) * 4 <= smCount()) launchFp8ZeroYTile<4, 192, 4, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
    else                                               launchFp8ZeroYTile<3, 256, 4, 768>(x8, w8Perm32, out, M, 768, 768, alpha, liveM);
  }
}
inline bool useFp8DownZy(int M, int K, int N, const half* out) {
  return fp8TriHopper() && (stageMask() & 2) && K == 1536 && N == 768 && (((uintptr_t)out & 15) == 0) && (use522Ct8(M) || useZy261(M) || useZy1wLong8(M)) && zy522On();
}
inline void runFp8DownZy(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, float alpha, int liveM = -1) {
  if (toma_short90::short132On() && M >= ZY_LO && M <= 528 && smCount() >= 132) {
    toma_short90::launchFp8OutDown64x48(x8, w8Perm32, out, M, 1536, alpha, pdlNow(), STREAM);
    return;
  }
  if (const int n96 = zy8N96(M)) {
    // (six stages = half of the twelve K chunks in flight: stages 4 | 6 | 7 | 8 | 11 = 196.3 | 189.9 | 190.3 | 192.3 | 194.8 ms)
    if (n96 == 1) launchFp8ZeroYTile<1, 96, 6, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
    else          launchFp8ZeroYTile<2, 96, 5, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  }
  else if (M <= 1408) launchFp8ZeroY1Wg<8, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha);
  else if (use522Ct8(M)) launchFp8ZeroY2Wg<5, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha);
  else if (((M + 191) / 192) * 8 <= smCount()) launchFp8ZeroYTile<3, 96,  6, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  else if (((M + 127) / 128) * 4 <= smCount()) launchFp8ZeroYTile<2, 192, 5, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  else if (((M + 127) / 128) * 3 <= smCount()) launchFp8ZeroYTile<2, 256, 4, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  else if (((M + 191) / 192) * 4 <= smCount()) launchFp8ZeroYTile<3, 192, 4, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  else {
    static const bool z8_4192 = !(getenv("AF3_ZY8_4X192") && !atoi(getenv("AF3_ZY8_4X192")));
    if (z8_4192 && ((M + 255) / 256) * 4 <= smCount()) launchFp8ZeroYTile<4, 192, 4, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
    else                                               launchFp8ZeroYTile<3, 256, 4, 1536>(x8, w8Perm32, out, M, 768, 1536, alpha, liveM);
  }
}
// Weight-resident X-as-A whole-unit-turn persistent strip GEMM + FUSE_RES for FP8 (8a2) diffusion Out (K=768, N=768)
// and Down (K=1536, N=768) at BN=128 (6x22=132 CTAs on 132 SMs, replacing the 111-CTA dark-SM 3-WG BN=256 grid at M>=6400):
// - Out (K=768, NCH=6): NSX=6 full-unit sX ring (147,712 B SMEM), fully unrolled CH=0..5.
// - Down (K=1536, NCH=12): 1-warp ordered monotonic 4-slot sX FIFO (229,632 B <= 232,448 B), peeled ch==0 + #pragma unroll 1.
// Default-ON (AF3_OUTDOWN_XA=3: bit 0=Out, bit 1=Down; AF3_OUTDOWN_XA=0 restores stock BN=256).
struct OutDownXaP {
  CUtensorMap tmX, tmW;
  half* act;
  const half* gate;
  const unsigned long long* dtOff;
  uint64_t aProp;
  float alpha;
  int M, liveM, ldg, period, per, U;
  unsigned* pvOvf;       // (#1112: FP16-accum overflow flag -> fl90::pvOvfPtr())
  unsigned* pvDiag;      // (#1112: dedicated diagnostic mask -> fl90::diffHacc8OvfPtr(), bit 0x40)
  unsigned forceInf;     // (#1112: AF3_DIFF_HACC8_FORCE_OVF path bitmask)
};

template <int KFIX, bool HACC8 = false>
__global__ void __launch_bounds__(512, 1)
outDownXaFp8K(const __grid_constant__ OutDownXaP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(KFIX == 768 || KFIX == 1536, "outDownXaFp8K KFIX");
  constexpr int BN = 128, BK = 128, NCH = KFIX / BK;
  constexpr int NSX = (NCH == 6) ? 6 : 4;
  constexpr int BB = BN * BK, XB = 64 * BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sW + NCH * BB;
  uint64_t* wfull = reinterpret_cast<uint64_t*>(sX + NSX * XB);
  uint64_t* xfull = wfull + NCH;
  uint64_t* xempty = xfull + NSX;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int bid = (int)blockIdx.x;
  const int col = bid / p.per, sj = bid - col * p.per;
  const int n0 = col * BN;
  const int ring = 3 * p.per;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < NCH; ++s) mbar_init(wfull + s, 1);
#pragma unroll
    for (int s = 0; s < NSX; ++s) { mbar_init(xfull + s, 1); mbar_init(xempty + s, 1); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (wiw != 0 || lane != 0) return;
    const bool any = sj < p.U;
    if (any) {
#pragma unroll
      for (int wc = 0; wc < 4; ++wc) {
        mbar_expect(wfull + wc, BB);
        tma_load_2d(sW + wc * BB, &p.tmW, wfull + wc, wc * BK, n0);
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (!any) return;
    if constexpr (NSX == NCH) {
      int t = 0;
      for (int u = sj; u < p.U; u += p.per, ++t) {
        const int r0 = u * 64;
        const uint32_t ph = (uint32_t)t & 1u;
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch) {
          if (t > 0) mbar_wait(xempty + ch, ph ^ 1u);
          mbar_expect(xfull + ch, XB);
          tma_load_2d(sX + ch * XB, &p.tmX, xfull + ch, ch * BK, r0);
          if (t == 0 && ch + 4 < NCH) {
            const int wc = ch + 4;
            mbar_expect(wfull + wc, BB);
            tma_load_2d(sW + wc * BB, &p.tmW, wfull + wc, wc * BK, n0);
          }
        }
      }
    } else {
      int step = 0;
      for (int u = sj; u < p.U; u += p.per) {
        const int r0 = u * 64;
#pragma unroll 1
        for (int ch = 0; ch < NCH; ++ch, ++step) {
          const int slot = step & 3;
          const uint32_t ph = (uint32_t)(step >> 2) & 1u;
          if (step >= 4) mbar_wait(xempty + slot, ph ^ 1u);
          mbar_expect(xfull + slot, XB);
          tma_load_2d(sX + slot * XB, &p.tmX, xfull + slot, ch * BK, r0);
          if (u == sj && ch + 4 < NCH) {
            const int wc = ch + 4;
            mbar_expect(wfull + wc, BB);
            tma_load_2d(sW + wc * BB, &p.tmW, wfull + wc, wc * BK, n0);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (sj + wg * p.per >= p.U) return;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  int turn = wg;
  const int myBar = 1 + wg;
  const bool rel = (wiw == 0 && lane == 0);
  uint32_t ovfBits = 0u;
  const uint32_t alphaH2 = HACC8 ? pack_h2(p.alpha, p.alpha) : 0u;
  const __half2 h05 = __float2half2_rn(0.5f), h05_64 = __float2half2_rn(0.5f / 64.f);
  uint64_t aPol = 0;
  if constexpr (HACC8) { asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp)); }
  const half* gateBase = HACC8 ? (p.gate + (p.dtOff ? p.dtOff[1] : 0ull)) : nullptr;
  const int g = lane >> 2, tig = lane & 3;
  if (wg != 0) xa_bar_sync(myBar, 256);
  for (int ub = sj; ub + wg * p.per < p.U; ub += ring, turn += 3) {
    const int na = 1 + (ub + p.per < p.U ? 1 : 0) + (ub + 2 * p.per < p.U ? 1 : 0);
    const bool lastWg = (wg + 1 == na);
    const bool hasNext = (ub + wg * p.per + ring) < p.U;
    const bool next0 = (ub + ring) < p.U;
    const int nxtBar = 1 + (lastWg ? 0 : wg + 1);
    const int un = ub + wg * p.per;
    float acc[HACC8 ? 1 : 64];
    uint32_t accH[HACC8 ? 32 : 1];
    auto issue4 = [&](auto sdTag, uint64_t da, uint64_t db) __attribute__((always_inline)) {
      constexpr int SD = decltype(sdTag)::value;
      wgmma_fence();
      if constexpr (HACC8) {
        wgmma_fp8_n128_h<SD>(accH, da,        db);
        wgmma_fp8_n128_h<1> (accH, da + 2ull, db + 2ull);
        wgmma_fp8_n128_h<1> (accH, da + 4ull, db + 4ull);
        wgmma_fp8_n128_h<1> (accH, da + 6ull, db + 6ull);
      } else {
        wgmma_fp8_n128<SD>(acc, da,        db);
        wgmma_fp8_n128<1> (acc, da + 2ull, db + 2ull);
        wgmma_fp8_n128<1> (acc, da + 4ull, db + 4ull);
        wgmma_fp8_n128<1> (acc, da + 6ull, db + 6ull);
      }
      wgmma_commit();
    };
    if constexpr (NSX == NCH) {
      const uint32_t ph = (uint32_t)turn & 1u;
      auto runCh = [&](auto tag) __attribute__((always_inline)) {
        constexpr int CH = decltype(tag)::value;
        if (turn < 3) mbar_wait(wfull + CH, 0);
        mbar_wait(xfull + CH, ph);
        const uint64_t da = desc_sw128(sX_u + (uint32_t)(CH * XB));
        const uint64_t db = desc_sw128(sW_u + (uint32_t)(CH * BB));
        issue4(std::integral_constant<int, CH == 0 ? 0 : 1>{}, da, db);
      };
      runCh(std::integral_constant<int, 0>{});
      runCh(std::integral_constant<int, 1>{});
      wgmma_wait<1>();
      if (rel) mbar_arrive(xempty + 0);
      runCh(std::integral_constant<int, 2>{});
      wgmma_wait<1>();
      if (rel) mbar_arrive(xempty + 1);
      runCh(std::integral_constant<int, 3>{});
      wgmma_wait<1>();
      if (rel) mbar_arrive(xempty + 2);
      runCh(std::integral_constant<int, 4>{});
      wgmma_wait<1>();
      if (rel) mbar_arrive(xempty + 3);
      runCh(std::integral_constant<int, 5>{});
      wgmma_wait<1>();
      if (rel) mbar_arrive(xempty + 4);
      if (!lastWg || next0) xa_bar_arrive(nxtBar, 256);
      wgmma_wait<0>();
      if (rel) mbar_arrive(xempty + 5);
    } else {
      const int baseStep = turn * NCH;
      {
        const int slot = baseStep & 3;
        const uint32_t ph = (uint32_t)(baseStep >> 2) & 1u;
        if (turn < 3) mbar_wait(wfull + 0, 0);
        mbar_wait(xfull + slot, ph);
        const uint64_t da = desc_sw128(sX_u + (uint32_t)(slot * XB));
        const uint64_t db = desc_sw128(sW_u);
        issue4(std::integral_constant<int, 0>{}, da, db);
      }
#pragma unroll 1
      for (int ch = 1; ch < NCH; ++ch) {
        const int step = baseStep + ch;
        const int slot = step & 3;
        const uint32_t ph = (uint32_t)(step >> 2) & 1u;
        if (turn < 3) mbar_wait(wfull + ch, 0);
        mbar_wait(xfull + slot, ph);
        const uint64_t da = desc_sw128(sX_u + (uint32_t)(slot * XB));
        const uint64_t db = desc_sw128(sW_u + (uint32_t)(ch * BB));
        issue4(std::integral_constant<int, 1>{}, da, db);
        wgmma_wait<1>();
        if (rel) mbar_arrive(xempty + ((step - 1) & 3));
      }
      if (!lastWg || next0) xa_bar_arrive(nxtBar, 256);
      wgmma_wait<0>();
      if (rel) mbar_arrive(xempty + ((baseStep + NCH - 1) & 3));
    }

    if constexpr (HACC8) {
      if (__builtin_expect((p.forceInf & 0x40u) != 0u && blockIdx.x == 0 && wg == 0 && wiw == 0 && lane == 0 && ub == sj, 0)) {
        accH[0] = 0x7c000000u;
      }
      const int r0 = 64 * un + wiw * 16 + g, r1 = r0 + 8;
      const bool ok0 = r0 < p.liveM, ok1 = r1 < p.liveM;
      half* act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
      half* act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
      const half* gate0 = ok0 ? gateBase + (size_t)dgFuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
      const half* gate1 = ok1 ? gateBase + (size_t)dgFuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
      uint4 pa[2], pg[2];
      if (ok0) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          pa[k] = dgFuseLdAct(act0 + k * 32, aPol);
          pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
        }
      }
      uint32_t yH0[16], yH1[16];
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int bh = gg * 8;
        yH0[gg*4+0] = dg90_hmul2(accH[bh+0], alphaH2);
        yH0[gg*4+1] = dg90_hmul2(accH[bh+2], alphaH2);
        yH0[gg*4+2] = dg90_hmul2(accH[bh+4], alphaH2);
        yH0[gg*4+3] = dg90_hmul2(accH[bh+6], alphaH2);
        yH1[gg*4+0] = dg90_hmul2(accH[bh+1], alphaH2);
        yH1[gg*4+1] = dg90_hmul2(accH[bh+3], alphaH2);
        yH1[gg*4+2] = dg90_hmul2(accH[bh+5], alphaH2);
        yH1[gg*4+3] = dg90_hmul2(accH[bh+7], alphaH2);
      }
      if (ok0) {
#pragma unroll
        for (int j = 0; j < 16; ++j) ovfBits |= dg90_exp_carry2(yH0[j]);
      }
      if (ok1) {
#pragma unroll
        for (int j = 0; j < 16; ++j) ovfBits |= dg90_exp_carry2(yH1[j]);
      }
      if (ok0) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          uint4 na[2], ng[2];
          if (c == 0) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              na[k] = dgFuseLdAct(act0 + 64 + k * 32, aPol);
              ng[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + 64 + k * 32));
            }
          } else if (ok1) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              na[k] = dgFuseLdAct(act1 + k * 32, aPol);
              ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
            }
          }
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int gg = c * 2 + k;
            uint4 a = pa[k], gv = pg[k];
            a.x = dgFuseHfmaU32(yH0[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
            a.y = dgFuseHfmaU32(yH0[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
            a.z = dgFuseHfmaU32(yH0[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
            a.w = dgFuseHfmaU32(yH0[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
            dgFuseStAct(act0 + gg * 32, a, aPol);
          }
          if (c == 0 || ok1) {
            pa[0] = na[0]; pa[1] = na[1]; pg[0] = ng[0]; pg[1] = ng[1];
          }
        }
      } else if (ok1) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          pa[k] = dgFuseLdAct(act1 + k * 32, aPol);
          pg[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
        }
      }
      if (ok1) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          uint4 na[2], ng[2];
          if (c == 0) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              na[k] = dgFuseLdAct(act1 + 64 + k * 32, aPol);
              ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + 64 + k * 32));
            }
          }
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int gg = c * 2 + k;
            uint4 a = pa[k], gv = pg[k];
            a.x = dgFuseHfmaU32(yH1[gg*4+0], dgFuseSigmU32(gv.x, h05, h05_64), a.x);
            a.y = dgFuseHfmaU32(yH1[gg*4+1], dgFuseSigmU32(gv.y, h05, h05_64), a.y);
            a.z = dgFuseHfmaU32(yH1[gg*4+2], dgFuseSigmU32(gv.z, h05, h05_64), a.z);
            a.w = dgFuseHfmaU32(yH1[gg*4+3], dgFuseSigmU32(gv.w, h05, h05_64), a.w);
            dgFuseStAct(act1 + gg * 32, a, aPol);
          }
          if (c == 0) {
            pa[0] = na[0]; pa[1] = na[1]; pg[0] = ng[0]; pg[1] = ng[1];
          }
        }
      }
    } else {
      dgFuseResFp8<3, BN, false>(acc, nullptr, p, 64 * un, n0, 0, wiw, lane);
    }
    if (hasNext) xa_bar_sync(myBar, 256);
  }
  if constexpr (HACC8) {
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
      if (p.pvDiag) atomicOr(p.pvDiag, 0x40u);
    }
  }
#endif
}

template <int KFIX>
inline bool launchOutDownXaFp8(const uint8_t* x8, const uint8_t* w8Perm32, int M, float alpha, const FuseResP& fr, bool allowHighU = false) {
  static_assert(KFIX == 768 || KFIX == 1536, "launchOutDownXaFp8 KFIX");
  constexpr int BN = 128, BK = 128, NCH = KFIX / BK, NSX = (NCH == 6) ? 6 : 4, nStrips = 768 / BN;
  constexpr int smem = NCH * BN * BK + NSX * 64 * BK + 256;
  static_assert(smem <= 232448, "outDownXaFp8K smem");
  static const int minM = getenv("AF3_OUTDOWN_XA_MINM") ? atoi(getenv("AF3_OUTDOWN_XA_MINM")) : 6400;
  if (!perm32On() || M < minM) return false;
  if (fr.liveM <= 0 || fr.liveM > M || fr.period <= 0 || fr.liveM > 5 * fr.period) return false;
  if (!fr.act || !fr.gate || (fr.ldg & 7) != 0) return false;
  if ((((uintptr_t)x8 | (uintptr_t)w8Perm32 | (uintptr_t)fr.act | (uintptr_t)fr.gate) & 15u) != 0) return false;
  const int sms = smCount();
  if (sms < 60) return false;
  const int U = (fr.liveM + 63) / 64;
  const int per = std::min(sms / nStrips, (U + 2) / 3);
  if (per < 1) return false;
  // Upper-edge cliff guard (U=110->111 at L=1408->1409 on 132 SMs jumps 5->6 turns, dropping coverage 100%->84.1%).
  if (!allowHighU && U > 5 * per) return false;
  const int grid = nStrips * per;
  static const bool xaHaccOn = !(getenv("AF3_OUTDOWN_XA_HACC8") && !atoi(getenv("AF3_OUTDOWN_XA_HACC8")));
  const bool hacc8 = xaHaccOn && hacc8ScaleOk(alpha, 0x1p-24f, 65504.f) && tri90::diffHacc8Active(fr.liveM);
  OutDownXaP p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, KFIX, hacc8 ? fr.liveM : M, (size_t)KFIX, BK, 64);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, KFIX, 768, (size_t)KFIX, BK, BN);
  p.act = fr.act; p.gate = fr.gate; p.dtOff = fr.dtOff; p.aProp = fr.aProp;
  p.alpha = alpha; p.M = M; p.liveM = fr.liveM; p.ldg = fr.ldg; p.period = fr.period; p.per = per; p.U = U;
  if (hacc8) {
    fl90::PV_HACC_USED = true; p.pvOvf = fl90::pvOvfPtr(); p.pvDiag = fl90::diffHacc8OvfPtr(); p.forceInf = tri90::diffHacc8ForceMask();
    static LF_TLS bool attrH = false;
    if (!attrH) { CK(cudaFuncSetAttribute(outDownXaFp8K<KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrH = true; }
    pdlLaunch(outDownXaFp8K<KFIX, true>, dim3((unsigned)grid), dim3(512), smem, p);
    return true;
  }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(outDownXaFp8K<KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  pdlLaunch(outDownXaFp8K<KFIX, false>, dim3((unsigned)grid), dim3(512), smem, p);
  return true;
}

template <int KFIX>
inline bool runFp8ZyFuseRes(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, float alpha, const FuseResP& fr) {
  if (zy8N96(M) || M <= 1408 || use522Ct8(M)) return false;
  const int sms = smCount();
  if (((M + 191) / 192) * 8 <= sms) return false;
  if (((M + 127) / 128) * 4 <= sms) return false;
  if (((M + 127) / 128) * 3 <= sms) return false;
  static const int mask = getenv("AF3_FUSE_ZY_MASK8") ? (int)strtol(getenv("AF3_FUSE_ZY_MASK8"), nullptr, 0) : 0xA0;
  static const int z8_4192 = getenv("AF3_ZY8_4X192") ? atoi(getenv("AF3_ZY8_4X192")) : -1;
  if (((M + 191) / 192) * 4 <= sms) {
    if (!(mask & 0x20)) return false;
    launchFp8ZeroYTileFuseRes<3, 192, 4, KFIX>(x8, w8Perm32, out, M, 768, KFIX, alpha, fr);
    return true;
  }
  if (z8_4192 > 0 && ((M + 255) / 256) * 4 <= sms) return false;
  if (!(mask & 0x80)) return false;
  static const int outDownXa = getenv("AF3_OUTDOWN_XA") ? (int)strtol(getenv("AF3_OUTDOWN_XA"), nullptr, 0) : 3;
  if ((outDownXa & (KFIX == 768 ? 1 : 2)) &&
      launchOutDownXaFp8<KFIX>(x8, w8Perm32, M, alpha, fr, (outDownXa & 4) != 0))
    return true;
  if (!(mask & 0x100) && ((M + 191) / 192) * 3 > sms) return false;
  launchFp8ZeroYTileFuseRes<3, 256, 4, KFIX>(x8, w8Perm32, out, M, 768, KFIX, alpha, fr);
  return true;
}
inline bool runFp8OutZyFuseRes(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, float alpha, const FuseResP& fr) {
  return runFp8ZyFuseRes<768>(x8, w8Perm32, out, M, alpha, fr);
}
inline bool runFp8DownZyFuseRes(const uint8_t* x8, const uint8_t* w8Perm32, half* out, int M, float alpha, const FuseResP& fr) {
  return runFp8ZyFuseRes<1536>(x8, w8Perm32, out, M, alpha, fr);
}
template <int KFIX>
inline bool runF16ZyFuseRes(const half* x, const half* wPerm32, half* out, int M, const FuseResP& fr) {
  if (!dgHaccOn(M, 768) || useZy64x96(M) || M <= 1408 || use522Ct16(M) || useZy192(M)) return false;
  static const int mask = getenv("AF3_FUSE_ZY_MASK16") ? (int)strtol(getenv("AF3_FUSE_ZY_MASK16"), nullptr, 0) : 0x70;
  static const int preW = getenv("AF3_PREW_N") ? atoi(getenv("AF3_PREW_N")) : 1;
  const int sms = smCount();
  if (((M + 127) / 128) * 4 <= sms) return false;
  if (((M + 127) / 128) * 3 <= sms) {
    if (!(mask & 0x10) || preW != 1) return false;
    launchF16Tile256FuseRes<4, KFIX>(x, wPerm32, out, M, 768, KFIX, fr);
    return true;
  }
  if (((M + 191) / 192) * 4 <= sms) {
    if (!(mask & 0x20)) return false;
    launchF16Tile192_3WgFuseRes<4, KFIX>(x, wPerm32, out, M, 768, KFIX, fr);
    return true;
  }
  if (!(mask & 0x40)) return false;
  if (useD320(M)) { launchF16Tile320x128_5WgFuseRes<4, KFIX>(x, wPerm32, out, M, 768, KFIX, fr); return true; }   // (d320)
  launchF16Tile192x256_3WgFuseRes<4, KFIX>(x, wPerm32, out, M, 768, KFIX, fr);
  return true;
}
inline bool runF16OutZyFuseRes(const half* x, const half* wPerm32, half* out, int M, const FuseResP& fr) {
  return runF16ZyFuseRes<768>(x, wPerm32, out, M, fr);
}
inline bool runF16DownZyFuseRes(const half* x, const half* wPerm32, half* out, int M, const FuseResP& fr) {
  return runF16ZyFuseRes<1536>(x, wPerm32, out, M, fr);
}
inline bool useF16OutZy(int M, int K, int N, const half* out) {
  return (stageMask() & 8) && K == 768 && N == 768 && (((uintptr_t)out & 15) == 0) && (use522Ct16(M) || useZy261(M) || useZy192(M) || useZy1wLong(M)) && zy522On();
}
inline void runF16OutZy(const half* x, const half* wPerm32, half* out, int M, int liveM = -1) {
  if (toma_short90::short132On() && M >= ZY_LO && M <= 528 && smCount() >= 132) {
    const bool hacc = dgHaccShort512On(M, 768);
    toma_short90::launchF16OutDown64x48(x, wPerm32, out, M, 768, liveM, hacc,
                                        hacc ? fl90::pvOvfPtr() : nullptr, pdlNow(), STREAM);
    return;
  }
  if (useZy64x96(M))      launchF16ZeroY1WgN96<8, 768>(x, wPerm32, out, M, 768, 768, liveM);
  else if (M <= 1408)     launchF16ZeroY1Wg<8, 768>(x, wPerm32, out, M, 768, 768);
  else if (use522Ct16(M)) {
    if (zy2N96On() && ((M + 127) / 128) * 8 <= smCount()) launchF16ZeroY2WgN96<6, 768>(x, wPerm32, out, M, 768, 768, liveM);
    else                                                  launchF16ZeroY2Wg<5, 768>(x, wPerm32, out, M, 768, 768);
  }
  else if (useZy192(M))   launchF16ZeroY192x96<6, 768>(x, wPerm32, out, M, 768, 768, liveM);
  else if (((M + 127) / 128) * 4 <= smCount()) launchF16Tile192<5, 768>(x, wPerm32, out, M, 768, 768, liveM);
  else if (((M + 127) / 128) * 3 <= smCount()) launchF16Tile256<4, 768>(x, wPerm32, out, M, 768, 768, true, liveM);
  else if (((M + 191) / 192) * 4 <= smCount()) launchF16Tile192_3Wg<4, 768>(x, wPerm32, out, M, 768, 768, liveM);
  else if (useD320(M))                         launchF16Tile320x128_5Wg<4, 768>(x, wPerm32, out, M, 768, 768, liveM);   // (d320)
  else                                         launchF16Tile192x256_3Wg<4, 768>(x, wPerm32, out, M, 768, 768, liveM);
}
inline bool useF16DownZy(int M, int K, int N, const half* out) {
  return K == 1536 && N == 768 && (((uintptr_t)out & 15) == 0) && (use522Ct16(M) || useZy261(M) || useZy192(M) || useZy1wLongDown(M)) && zy522On();
}
inline void runF16DownZy(const half* x, const half* wPerm32, half* out, int M, int liveM = -1) {
  if (toma_short90::short132On() && M >= ZY_LO && M <= 528 && smCount() >= 132) {
    const bool hacc = dgHaccShort512On(M, 768);
    toma_short90::launchF16OutDown64x48(x, wPerm32, out, M, 1536, liveM, hacc,
                                        hacc ? fl90::pvOvfPtr() : nullptr, pdlNow(), STREAM);
    return;
  }
  if (useZy64x96(M))      launchF16ZeroY1WgN96<8, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
  else if (M <= 1408)     launchF16ZeroY1Wg<8, 1536>(x, wPerm32, out, M, 768, 1536);
  else if (use522Ct16(M)) {
    if (zy2N96On() && ((M + 127) / 128) * 8 <= smCount()) launchF16ZeroY2WgN96<6, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
    else                                                  launchF16ZeroY2Wg<5, 1536>(x, wPerm32, out, M, 768, 1536);
  }
  else if (useZy192(M))   launchF16ZeroY192x96<6, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
  else if (((M + 127) / 128) * 4 <= smCount()) launchF16Tile192<5, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
  else if (((M + 127) / 128) * 3 <= smCount()) launchF16Tile256<4, 1536>(x, wPerm32, out, M, 768, 1536, true, liveM);
  else if (((M + 191) / 192) * 4 <= smCount()) launchF16Tile192_3Wg<4, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
  else if (useD320(M))                         launchF16Tile320x128_5Wg<4, 1536>(x, wPerm32, out, M, 768, 1536, liveM);   // (d320)
  else                                         launchF16Tile192x256_3Wg<4, 1536>(x, wPerm32, out, M, 768, 1536, liveM);
}

// --- Stage 1: FP8 outProj (M x 768 @ 768 x 768^T -> f16[M, 768]) ---
inline bool useFp8Out(int M, int K, int N) {
  return fp8TriHopper() && (stageMask() & 1) && K == 768 && N == 768 && ((M >= 64 && M <= 1536) || use522Ct(M));
}
inline void runFp8Out(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  if (M <= 128)       launchFp8Tile<1, 32, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 512)  launchFp8Tile<1, 64, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1024) launchFp8Tile<2, 64, 6, 1>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1408 && useBm128()) launchFp8Ct<128, 6, 768>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1536) launchFp8Ct<192, 6>(x8, w8, out, M, 768, 768, alpha);
  else                launchFp8Ct2Wg<5, 768>(x8, w8, out, M, 768, 768, alpha);
}

// --- Stage 2: FP8 downProj (M x 1536 @ 768 x 1536^T -> f16[M, 768]) ---
inline bool useFp8Down(int M, int K, int N) {
  return fp8TriHopper() && (stageMask() & 2) && K == 1536 && N == 768 && ((M >= 192 && M <= 1536) || use522Ct(M));
}
inline void runFp8Down(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  if (M <= 512)       launchFp8Tile<1, 64, 12, 1>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 768)  launchFp8Ct<96, 9>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1024) launchFp8Ct<128, 8, 1536>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1408 && useBm128()) launchFp8Ct<128, 8, 1536>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1536) launchFp8Ct<192, 6>(x8, w8, out, M, 768, 1536, alpha);
  else                launchFp8Ct2Wg<5, 1536>(x8, w8, out, M, 768, 1536, alpha);
}

// --- Stage 3: FP16 q/k/v/g (M x 768 @ 3072 x 768^T -> f16[M, 3072]) ---
inline bool useF16Qkv(int M, int K, int N) {
  return (stageMask() & 4) && K == 768 && N == 3072 && M >= 64 && M <= 1024;
}
inline void runF16Qkv(const half* x, const half* wKMajor, half* out, int M) {
  if (M <= 128)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 208)  launchF16Ct<1, 104,  9, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 272)  launchF16Ct<1, 136,  8, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 384)  launchF16Ct<2,  96,  7, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 512)  launchF16Ct<2, 128,  6, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 768)  launchF16Ct<2, 192,  5, 1>(x, wKMajor, out, M, 3072, 768);
  else                launchF16Ct<2, 256,  4, 1>(x, wKMajor, out, M, 3072, 768);
}

// --- Stage 4: FP16 outProj (M x 768 @ 768 x 768^T -> f16[M, 768], ESMFold2 & AF3 --no-fp8) ---
inline bool useF16Out(int M, int K, int N) {
  return (stageMask() & 8) && K == 768 && N == 768 && ((M >= 160 && M <= 512) || (M > 768 && M <= 1536) || use522Ct(M));
}
inline const bool OUT152 = !(getenv("AF3_OUT152") && !atoi(getenv("AF3_OUT152")));
inline void runF16Out(const half* x, const half* wKMajor, half* out, int M) {
  if (M <= 512)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 768, 768);
  else if (M <= 1024) launchF16Ct<1, 128,  6, 1>(x, wKMajor, out, M, 768, 768);
  else if (M <= 1408 && useBm128()) launchF16Ct<1, 128,  6, 1, 768>(x, wKMajor, out, M, 768, 768);   // (11 x 12 = 132 CTAs, exact 1 wave on 132 SMs)
  else if (M > 1216 && M <= 1368 && OUT152) launchF16Ct<1, 152,  5, 1>(x, wKMajor, out, M, 768, 768);   // (9 row tiles: 108 CTAs, one wave on 114 SMs)
  else if (M <= 1536) launchF16Ct<1, 192,  5, 1>(x, wKMajor, out, M, 768, 768);
  else                launchF16Ct<2, 128,  5, 1, 768>(x, wKMajor, out, M, 768, 768);   // (6 x 21 = 126 CTAs, exact 1 wave on 132 SMs at 522 tok)
}

} // namespace dgemm90
