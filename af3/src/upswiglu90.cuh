// upswiglu90.cuh - fused Hopper (sm_90a) FP8 e4m3 SwiGLU up-projection:
//   out8[T, Hd] = e4m3(silu(x8 @ W_gate^T * scIn) * (x8 @ W_val^T * scIn) * scOut)
// Shared by ESMFold2 (ef2/src/diffusion.cuh) and AlphaFold 3 family (af3/src/diffusion.cuh).
// Replaces cuBLASLt fp8GemmTN(x8, W_up -> f16[T, 2*Hd]) + swigluRowsH8K(f16 -> e4m3[T, Hd]),
// eliminating the [T, 2*Hd] f16 intermediate and keeping silu(gate)*val in FP32 before quantizing to e4m3.
// Single BN=64-interleaved weight layout ([tile][32 gate, 32 val][K] e4m3) serves both BN=64 (T<=448) and BN=128 (T>448).
#pragma once
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <tuple>
#include "toma_short90.cuh"
namespace tri90 {
// (#1109 v4, claude + gemini + chatgpt + fable: FP16-accum 8-bit diffusion GEMMs with host power-of-two weight drop.
//  AF3_DIFF_HACC8=0 turns off completely -> untouched F32 kernels and 448.f packs (byte-exact vs C286 across all 6 modes).
//  AF3_DIFF_HACC8_MINM=<rows> (default 2049, live logical rows): active only above the 2048-row 1-wave ceiling of
//  upSwiglu (ow256Takes) and Out/Down (zy8N96/use522Ct8) on 132 SMs, eliminating single-wave detector overhead at <=400 tokens.
//  Active only in 8a2 (allowApprox2 && !PV_HACC_OFF && !PV_HACC_HOLD).
//  Two host drops capped at 8: AF3_W8_DROP (default 6, Up & QKVG) and AF3_W8_DROP_OD (default 7, Out & Down).
//  AF3_DIFF_HACC8_FORCE_OVF=<bitmask> injects +Inf into raw accH[0] on CTA 0 tid 0 for path bits:
//    0x01=fp8ZeroYTileK(QK8), 0x02=fp8ZeroYTileK(Out/Down/VG), 0x04=dgFuseResFp8H, 0x08=upSwigluE8ZeroYK, 0x10=upSwigluE8WResK.)
inline int diffHacc8MinM() {
  static const int minM = getenv("AF3_DIFF_HACC8_MINM") ? atoi(getenv("AF3_DIFF_HACC8_MINM")) : 2049;
  return minM;
}
inline bool diffHacc8Active(int liveM) {
  static const bool on = !(getenv("AF3_DIFF_HACC8") && !atoi(getenv("AF3_DIFF_HACC8")));
  return on && liveM >= diffHacc8MinM() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline int w8DropUp(int liveM) {
  if (!diffHacc8Active(liveM)) return 0;
  static const int k = getenv("AF3_W8_DROP") ? std::min(std::max(atoi(getenv("AF3_W8_DROP")), 0), 8) : 6;
  return k;
}
inline int w8DropOD(int liveM) {
  if (!diffHacc8Active(liveM)) return 0;
  static const int k = getenv("AF3_W8_DROP_OD") ? std::min(std::max(atoi(getenv("AF3_W8_DROP_OD")), 0), 8) : 7;
  return k;
}
inline float w8Top(int drop) {
  return drop > 0 ? ldexpf(448.f, -drop) : 448.f;
}
inline unsigned diffHacc8ForceMask() {
  static const unsigned m = getenv("AF3_DIFF_HACC8_FORCE_OVF")
      ? (unsigned)strtoul(getenv("AF3_DIFF_HACC8_FORCE_OVF"), nullptr, 0) : 0u;
  return m;
}
inline float absMaxHCapSafe(const half* w, size_t n) {
  PackStreamScope ps;
  if (!ps.relaxed) return absMaxH(w, n);
  static LF_TLS unsigned* d = nullptr;
  if (!d) CK(cudaMalloc(&d, 4));
  CK(cudaMemsetAsync(d, 0, 4, ps.st));
  absMaxHK<<<(unsigned)std::min<size_t>((n + 255) / 256, 1024), 256, 0, ps.st>>>(w, n, d);
  unsigned bits = 0;
  CK(cudaMemcpyAsync(&bits, d, 4, cudaMemcpyDeviceToHost, ps.st));
  CK(cudaStreamSynchronize(ps.st));
  float f; memcpy(&f, &bits, 4);
  return f;
}
}  // namespace tri90
// (AF3_W192_3=0 off: the 192x192 three-warpgroup projections also at three rounds (w192 == 3) and their persistent form from two
//  rounds up: ChatGPT #386 / Claude q228-q229, the off-grid 845-921 token window where 192x192 takes 3 rounds vs 128x256's 4)
inline bool af3W192Three() { static const bool on = !(getenv("AF3_W192_3") && !atoi(getenv("AF3_W192_3"))); return on; }

namespace upsw90 {

struct Params {
  CUtensorMap tmX;   // [T][K] e4m3, box {128, 64*NW}
  CUtensorMap tmW;   // [2*Hd][K] e4m3 (64-row tiles of [32 gate, 32 val]), box {128, BN}
  uint8_t* out8;     // [T][Hd] e4m3
  int T, Hd, K;
  float scIn, scOut;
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
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint64_t* b, uint32_t c) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void tma_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void tma_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void pp_bar_sync(int id, int n) { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void pp_bar_arrive(int id, int n) { __syncwarp(); asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
template <int N> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
__device__ __forceinline__ float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float silu_(float g)  { return g * fmaf(0.5f, tanhf_(0.5f * g), 0.5f); }
__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a)); return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n128k16_f16(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db));
  }
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k16_f16(float (&d)[96], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 0;\n"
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
      : "l"(da), "l"(db));
  }
}

__device__ __forceinline__ void wgmma_f16h_part64(uint32_t* d, uint64_t da, uint64_t db) {   // (#1070)
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_f16h_part128(uint32_t* d, uint64_t da, uint64_t db) {   // (#1070)
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "l"(da), "l"(db));
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k16_f16h(uint32_t (&d)[48], uint64_t da, uint64_t db) {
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

template <int SD>
__device__ __forceinline__ void wgmma_ss_n256k16_f16h(uint32_t (&d)[64], uint64_t da, uint64_t db) {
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

template <int SD>
__device__ __forceinline__ void wgmma_ss_n256k16_f16(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n"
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
      : "l"(da), "l"(db));
  }
}

template <int SD>
__device__ __forceinline__ void wgmma_ss_n64k32_e4m3(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n128k32_e4m3(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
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
// (n96: a tile of [32 swish, 32 gate, 32 up-gate] weight rows - the three-part widening, Boltz-2's conditioned transition)
template <int SD>
__device__ __forceinline__ void wgmma_ss_n96k32_e4m3(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k32_e4m3(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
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
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k32_e4m3_h(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n192k32.f16.e4m3.e4m3 "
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
__device__ __forceinline__ uint32_t up_exp_carry2(uint32_t h2) {
  return (h2 & 0x7c007c00u) + 0x04000400u;
}
__device__ __forceinline__ uint16_t pack_e4m3x2_h2(uint32_t h2) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2));
  return out;
}
__device__ __forceinline__ uint32_t up_pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint16_t up_sv_e4m3x2_h2(uint32_t xH, uint32_t vH, uint32_t hsH2, uint32_t vscH2) {
  uint32_t xh, th, silu, vs, res;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xh) : "r"(xH), "r"(hsH2));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(xh));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(silu) : "r"(th), "r"(xh));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(vs) : "r"(vH), "r"(vscH2));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(res) : "r"(silu), "r"(vs));
  return pack_e4m3x2_h2(res);
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n256k32_e4m3(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1;\n"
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
__device__ __forceinline__ uint2 xpose4x4_u16(uint32_t lo, uint32_t hi, int tig, uint32_t mask) {
  uint32_t send2 = (tig & 2) ? lo : hi;
  uint32_t recv2 = __shfl_xor_sync(mask, send2, 2);
  uint32_t a0 = (tig & 2) ? recv2 : lo;
  uint32_t a1 = (tig & 2) ? hi    : recv2;
  const uint32_t send1 = __byte_perm(a0, a1, (tig & 1) ? 0x5410u : 0x7632u);
  const uint32_t r = __shfl_xor_sync(mask, send1, 1);
  return make_uint2(__byte_perm(a0, r, (tig & 1) ? 0x3254u : 0x5410u),
                    __byte_perm(a1, r, (tig & 1) ? 0x3276u : 0x7610u));
}
#endif

template <int NW, int BN, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
upSwiglu90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64 * NW, BK = 128, PARTS = BN == 96 ? 3 : 2, HALF = BN / PARTS;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);
  const int nch = p.K >> 7;
  const int mTiles = (p.T + BM - 1) / BM;
  const int mt = blockIdx.x % mTiles;
  const int nt = blockIdx.x / mTiles;
  const int m0 = mt * BM, n0 = nt * BN;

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

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  float acc[BN / 2];

  // ch = 0 (SD = 0)
  {
    mbar_wait(bars + 0, 0);
    const uint32_t a0 = sA_u, b0 = sB_u;
    wgmma_fence();
    if constexpr (BN == 128) {
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    } else if constexpr (BN == 96) {
      wgmma_ss_n96k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    } else {
      wgmma_ss_n64k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    }
    wgmma_commit();
  }
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint32_t a0 = sA_u + (uint32_t)(cur * AB);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BB);
    wgmma_fence();
    if constexpr (BN == 128) {
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n128k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    } else if constexpr (BN == 96) {
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n96k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    } else {
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n64k32_e4m3<1>(acc, (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    }
    wgmma_commit();
    int nxtCh = ch - 1 + ST;
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(bars + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, bars + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, bars + prev, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait0();

  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  const int c0 = nt * HALF;
  const float si = p.scIn, so = p.scOut * si;
  constexpr int NG32 = HALF / 32;
  // (the third part's factor: registers 32.. of a three-part tile; 1 otherwise)
  auto uf = [&](int i) -> float { if constexpr (BN == 96) { return acc[32 + i] * si; } else { return 1.f; } };
#pragma unroll
  for (int gg = 0; gg < NG32; ++gg) {
    const int b = gg * 32, v = b + 16;
    if (r0 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+0]*si)*acc[v+0]*so*uf(0),   silu_(acc[b+1]*si)*acc[v+1]*so*uf(1));
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+4]*si)*acc[v+4]*so*uf(4),   silu_(acc[b+5]*si)*acc[v+5]*so*uf(5));
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+8]*si)*acc[v+8]*so*uf(8),   silu_(acc[b+9]*si)*acc[v+9]*so*uf(9));
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+12]*si)*acc[v+12]*so*uf(12), silu_(acc[b+13]*si)*acc[v+13]*so*uf(13));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r0 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
    if (r1 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+2]*si)*acc[v+2]*so*uf(2),   silu_(acc[b+3]*si)*acc[v+3]*so*uf(3));
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+6]*si)*acc[v+6]*so*uf(6),   silu_(acc[b+7]*si)*acc[v+7]*so*uf(7));
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+10]*si)*acc[v+10]*so*uf(10), silu_(acc[b+11]*si)*acc[v+11]*so*uf(11));
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+14]*si)*acc[v+14]*so*uf(14), silu_(acc[b+15]*si)*acc[v+15]*so*uf(15));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r1 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
  }
#endif
}

// Persistent warp-specialized 2-WG (1 producer + 1 consumer, BM=64, BN=128|192, CTA_SM=2 -> 2*SMs persistent CTAs)
// with pipelined wgmma_wait1() across K-chunks, M-fastest L2 weight reuse, and SWIZZLE_64B TMA 2D output stores.
// 0 spills, 0 C751x, bit-exact against upSwiglu90K; 1.20-1.44x faster on cold-weight 5-sample diffusion across all models.
struct PParams {
  CUtensorMap tmX, tmW, tmO;
  uint8_t* out8;
  int T, Hd, K, mTiles, nTiles, numTiles, fast16;
  float scIn, scOut;
  unsigned* pvOvf;
  unsigned* pvDiag;
  unsigned forceInf;
};

template <int BN, int ST>
__global__ void __launch_bounds__(256, 2)
upSwigluPers1K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  PDL_TRIGGER();
  constexpr int BM = 64, BK = 128, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB, O_WG = 64 * HALF;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + ST * AB;
  uint8_t* sO = sB + ST * BB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sO + O_WG);
  uint64_t *full = bars, *empty = bars + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = p.K >> 7;
  const int nIter = (p.numTiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      const int pre = nIter > 0 ? (nch < ST ? nch : ST) : 0;
      for (int ch = 0; ch < pre; ++ch) {
        mbar_expect(full + ch, SB);
        tma_load_2d(sB + ch * BB, &p.tmW, full + ch, ch * BK, ((int)blockIdx.x / p.mTiles) * BN);
      }
      PDL_WAIT();
      uint32_t st = 0;
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int mt = tile % p.mTiles, nt = tile / p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        for (int ch = 0; ch < nch; ++ch, ++st) {
          const int s = st % ST; const uint32_t u = st / ST;
          if (it == 0 && ch < pre) { tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0); continue; }
          if (u > 0) mbar_wait(empty + s, (u - 1) & 1);
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    } else PDL_WAIT();
    return;
  }
  PDL_WAIT();

  setmaxnreg_inc<200>();
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA), sB_u = smem_u32(sB);
  const float si = p.scIn, so = p.scOut * si;
  uint32_t st = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tile = (int)blockIdx.x + it * (int)gridDim.x;
    const int mt = tile % p.mTiles, nt = tile / p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    float acc[BN / 2];

    auto issue = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
      wgmma_fence();
      if constexpr (BN == 192) {
        wgmma_ss_n192k32_e4m3<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n192k32_e4m3<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
        wgmma_ss_n192k32_e4m3<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
        wgmma_ss_n192k32_e4m3<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
      } else {
        wgmma_ss_n128k32_e4m3<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
        wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
        wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
      }
      wgmma_commit();
    };
    {
      const int s0 = st % ST;
      mbar_wait(full + s0, (st / ST) & 1);
      issue(s0, std::integral_constant<int, 0>{});
      ++st;
    }
    for (int ch = 1; ch < nch; ++ch, ++st) {
      const int s = st % ST, sp = (st - 1) % ST;
      mbar_wait(full + s, (st / ST) & 1);
      issue(s, std::integral_constant<int, 1>{});
      wgmma_wait1();
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sp);
    }
    wgmma_wait0();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + ((st - 1) % ST));

    if (it > 0) { if (elect) tma_wait_read0(); named_bar_sync(1, 128); }
    const int rBase = wiw * 16 + g;
    constexpr int NG32 = HALF / 32;
    auto swz = [](int r, int col) -> int { return r * 64 + (col ^ (((r >> 1) & 3) << 4)); };
#pragma unroll
    for (int gg = 0; gg < NG32; ++gg) {
      const int b = gg * (16 * PARTS), v = b + 16;
      auto uf = [&](int i) -> float { if constexpr (PARTS == 3) { return acc[b + 32 + i] * si; } else { return 1.f; } };
      const int col0 = gg * 32 + tig * 2;
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 0))  = pack_e4m3x2(silu_(acc[b+0]*si)*acc[v+0]*so*uf(0),   silu_(acc[b+1]*si)*acc[v+1]*so*uf(1));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 8))  = pack_e4m3x2(silu_(acc[b+4]*si)*acc[v+4]*so*uf(4),   silu_(acc[b+5]*si)*acc[v+5]*so*uf(5));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 16)) = pack_e4m3x2(silu_(acc[b+8]*si)*acc[v+8]*so*uf(8),   silu_(acc[b+9]*si)*acc[v+9]*so*uf(9));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 24)) = pack_e4m3x2(silu_(acc[b+12]*si)*acc[v+12]*so*uf(12), silu_(acc[b+13]*si)*acc[v+13]*so*uf(13));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 0))  = pack_e4m3x2(silu_(acc[b+2]*si)*acc[v+2]*so*uf(2),   silu_(acc[b+3]*si)*acc[v+3]*so*uf(3));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 8))  = pack_e4m3x2(silu_(acc[b+6]*si)*acc[v+6]*so*uf(6),   silu_(acc[b+7]*si)*acc[v+7]*so*uf(7));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 16)) = pack_e4m3x2(silu_(acc[b+10]*si)*acc[v+10]*so*uf(10), silu_(acc[b+11]*si)*acc[v+11]*so*uf(11));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 24)) = pack_e4m3x2(silu_(acc[b+14]*si)*acc[v+14]*so*uf(14), silu_(acc[b+15]*si)*acc[v+15]*so*uf(15));
    }
    fence_proxy_async();
    named_bar_sync(1, 128);
    if (elect) {
      tma_store_2d(&p.tmO, sO, c0, m0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#endif
}

// Persistent warp-specialized 100% FP16 SwiGLU up-projection (for --no-fp8):
//   out[T, Hd] = f16(silu(x @ W_gate^T) * (x @ W_val^T) (* (x @ W_up^T)))
// 2-WG (1 producer + 1 consumer), BM=64, BK=64 (128B SWIZZLE_128B), BN=128|192, CTA_SM=2, 104 KB SMEM.
// Eliminates the [T, 2*Hd|3*Hd] f16 intermediate and swigluK launch with zero quantization.
template <int BN, int ST>
__global__ void __launch_bounds__(256, 2)
upSwigluF16Pers1K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  PDL_TRIGGER();
  constexpr int BM = 64, BK = 64, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB, O_WG = 64 * HALF * 2;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + ST * AB;
  uint8_t* sO = sB + ST * BB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sO + O_WG);
  uint64_t *full = bars, *empty = bars + ST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = p.K >> 6;
  const int nIter = (p.numTiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      // the first tile's first stages: the weights asked for BEFORE the programmatic wait (they do not depend on the previous
      // kernel), its activations after it
      const int pre = nIter > 0 ? (nch < ST ? nch : ST) : 0;
      for (int ch = 0; ch < pre; ++ch) {
        mbar_expect(full + ch, SB);
        tma_load_2d(sB + ch * BB, &p.tmW, full + ch, ch * BK, ((int)blockIdx.x / p.mTiles) * BN);
      }
      PDL_WAIT();
      uint32_t st = 0;
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int mt = tile % p.mTiles, nt = tile / p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        for (int ch = 0; ch < nch; ++ch, ++st) {
          const int s = st % ST; const uint32_t u = st / ST;
          if (it == 0 && ch < pre) { tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0); continue; }
          if (u > 0) mbar_wait(empty + s, (u - 1) & 1);
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    } else PDL_WAIT();
    return;
  }
  PDL_WAIT();

  setmaxnreg_inc<200>();
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA), sB_u = smem_u32(sB);
  uint32_t st = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tile = (int)blockIdx.x + it * (int)gridDim.x;
    const int mt = tile % p.mTiles, nt = tile / p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    float acc[BN / 2];

    auto issue = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
      wgmma_fence();
      if constexpr (BN == 192) {
        wgmma_ss_n192k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n192k16_f16<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
        wgmma_ss_n192k16_f16<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
        wgmma_ss_n192k16_f16<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
      } else {
        wgmma_ss_n128k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
        wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
        wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
      }
      wgmma_commit();
    };
    {
      const int s0 = st % ST;
      mbar_wait(full + s0, (st / ST) & 1);
      issue(s0, std::integral_constant<int, 0>{});
      ++st;
    }
    for (int ch = 1; ch < nch; ++ch, ++st) {
      const int s = st % ST, sp = (st - 1) % ST;
      mbar_wait(full + s, (st / ST) & 1);
      issue(s, std::integral_constant<int, 1>{});
      wgmma_wait1();
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sp);
    }
    wgmma_wait0();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + ((st - 1) % ST));

    if (it > 0) { if (elect) tma_wait_read0(); named_bar_sync(1, 128); }
    const int rBase = wiw * 16 + g;
    constexpr int NG32 = HALF / 32;
    auto swz128 = [](int r, int colHalf) -> int { return r * 128 + ((colHalf * 2) ^ ((r & 7) << 4)); };
#pragma unroll
    for (int gg = 0; gg < NG32; ++gg) {
      const int b = gg * (16 * PARTS), v = b + 16;
      auto uf = [&](int i) -> float { if constexpr (PARTS == 3) { return acc[b + 32 + i]; } else { return 1.f; } };
      const int col0 = gg * 32 + tig * 2;
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 0))  = pack_f16x2(silu_(acc[b+0])*acc[v+0]*uf(0),   silu_(acc[b+1])*acc[v+1]*uf(1));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 8))  = pack_f16x2(silu_(acc[b+4])*acc[v+4]*uf(4),   silu_(acc[b+5])*acc[v+5]*uf(5));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 16)) = pack_f16x2(silu_(acc[b+8])*acc[v+8]*uf(8),   silu_(acc[b+9])*acc[v+9]*uf(9));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 24)) = pack_f16x2(silu_(acc[b+12])*acc[v+12]*uf(12), silu_(acc[b+13])*acc[v+13]*uf(13));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 0))  = pack_f16x2(silu_(acc[b+2])*acc[v+2]*uf(2),   silu_(acc[b+3])*acc[v+3]*uf(3));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 8))  = pack_f16x2(silu_(acc[b+6])*acc[v+6]*uf(6),   silu_(acc[b+7])*acc[v+7]*uf(7));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 16)) = pack_f16x2(silu_(acc[b+10])*acc[v+10]*uf(10), silu_(acc[b+11])*acc[v+11]*uf(11));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 24)) = pack_f16x2(silu_(acc[b+14])*acc[v+14]*uf(14), silu_(acc[b+15])*acc[v+15]*uf(15));
    }
    fence_proxy_async();
    named_bar_sync(1, 128);
    if (elect) {
      tma_store_2d(&p.tmO, sO, c0, m0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#endif
}

// Non-persistent 2-consumer-WG FP8 SwiGLU (BM=128, BN=128, BK=128, ST=3, CTA_SM=2 -> 264 CTAs = exact 2*132 SMs at 261 tok).
// Both WGs compute WGMMA sharing sB (4 WGMMA WGs/SM, 2x less weight traffic than BM=64), with PDL weight preload,
// non-blocking per-warp mbarrier empty-tracking (zero __syncthreads in K-loop), and TMA 2D output stores reusing sm.
#ifndef UPSW_OPT
#define UPSW_OPT 1
#endif
#ifndef UPSW_STAG
#define UPSW_STAG 0
#endif
#ifdef UPSW_TIME
__device__ unsigned long long UT_SUM[8], UT_CALLS;
__device__ __forceinline__ unsigned long long utNow() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define UT_DECL const unsigned long long ut0 = utNow(); unsigned long long utL = ut0
#define UT_MARK(i) do { if (threadIdx.x == 0) { const unsigned long long n = utNow(); atomicAdd(&UT_SUM[i], n - utL); utL = n; } } while (0)
#define UT_END do { if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) { const unsigned long long c = atomicAdd(&UT_CALLS, 1ull) + 1; \
  if (c % 2000 == 0) { const double d = 2000.0 * gridDim.x * gridDim.y; printf("UPSW ns/CTA: launch->pdlwait %.0f ->firstX %.0f ->mainloop %.0f ->end %.0f\n", \
    UT_SUM[0] / d, UT_SUM[1] / d, UT_SUM[2] / d, UT_SUM[3] / d); for (int i = 0; i < 4; ++i) UT_SUM[i] = 0; } } } while (0)
#else
#define UT_DECL
#define UT_MARK(i)
#define UT_END
#endif
template <int BN, int ST, int KFIX = 0, bool PERM32 = false>
__global__ void __launch_bounds__(256, 2)
upSwiglu2WgK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  UT_DECL;
  PDL_TRIGGER();
  constexpr int BM = 128, BK = 128, HALF = BN / 2;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);
  const int nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, n0 = nt * BN, c0 = nt * HALF;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  UT_MARK(0);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < (UPSW_STAG ? 1 : ST); ++s) {   // (UPSW_STAG: the first stage's activations alone, ahead of the burst - a wash)
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  float acc[BN / 2];

  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_ss_n128k32_e4m3<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  UT_MARK(1);
  if (UPSW_STAG && tid == 0) {
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
    }
  }
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, full + prev, nxtCh * BK, n0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll
    for (int ch = 1; ch < (KFIX >> 7); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait0();
  UT_MARK(2);

  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if constexpr (UPSW_OPT) {
    // (silu(x si) v si so = xc (1 + tanh(x si / 2)) v, xc = x si^2 so / 2: four ALU operations and a MUFU an output, not six)
    const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
    auto sw = [&](float x, float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs)); const float xc = x * cc; return fmaf(th, xc, xc) * v; };
    if constexpr (PERM32 && BN == 128) {
      // PERM64 layout: lane tig holds 16 contiguous FP8 bytes (16*tig..16*tig+15) across gg=0 and gg=1 -> 2x STG.E.128!
      if (r0 < p.T) {
        uint16_t p0 = pack_e4m3x2(sw(acc[0],  acc[16]), sw(acc[1],  acc[17]));
        uint16_t p1 = pack_e4m3x2(sw(acc[4],  acc[20]), sw(acc[5],  acc[21]));
        uint16_t p2 = pack_e4m3x2(sw(acc[8],  acc[24]), sw(acc[9],  acc[25]));
        uint16_t p3 = pack_e4m3x2(sw(acc[12], acc[28]), sw(acc[13], acc[29]));
        uint16_t q0 = pack_e4m3x2(sw(acc[32], acc[48]), sw(acc[33], acc[49]));
        uint16_t q1 = pack_e4m3x2(sw(acc[36], acc[52]), sw(acc[37], acc[53]));
        uint16_t q2 = pack_e4m3x2(sw(acc[40], acc[56]), sw(acc[41], acc[57]));
        uint16_t q3 = pack_e4m3x2(sw(acc[44], acc[60]), sw(acc[45], acc[61]));
        *reinterpret_cast<uint4*>(p.out8 + (size_t)r0 * p.Hd + c0 + tig * 16) = make_uint4(
            (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
            (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      }
      if (r1 < p.T) {
        uint16_t p0 = pack_e4m3x2(sw(acc[2],  acc[18]), sw(acc[3],  acc[19]));
        uint16_t p1 = pack_e4m3x2(sw(acc[6],  acc[22]), sw(acc[7],  acc[23]));
        uint16_t p2 = pack_e4m3x2(sw(acc[10], acc[26]), sw(acc[11], acc[27]));
        uint16_t p3 = pack_e4m3x2(sw(acc[14], acc[30]), sw(acc[15], acc[31]));
        uint16_t q0 = pack_e4m3x2(sw(acc[34], acc[50]), sw(acc[35], acc[51]));
        uint16_t q1 = pack_e4m3x2(sw(acc[38], acc[54]), sw(acc[39], acc[55]));
        uint16_t q2 = pack_e4m3x2(sw(acc[42], acc[58]), sw(acc[43], acc[59]));
        uint16_t q3 = pack_e4m3x2(sw(acc[46], acc[62]), sw(acc[47], acc[63]));
        *reinterpret_cast<uint4*>(p.out8 + (size_t)r1 * p.Hd + c0 + tig * 16) = make_uint4(
            (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
            (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      }
    } else {
      constexpr int NG32o = HALF / 32;
#pragma unroll
      for (int gg = 0; gg < NG32o; ++gg) {
        const int b = gg * 32, v = b + 16;
        {
          uint16_t p0 = pack_e4m3x2(sw(acc[b+0], acc[v+0]),   sw(acc[b+1], acc[v+1]));
          uint16_t p1 = pack_e4m3x2(sw(acc[b+4], acc[v+4]),   sw(acc[b+5], acc[v+5]));
          uint16_t p2 = pack_e4m3x2(sw(acc[b+8], acc[v+8]),   sw(acc[b+9], acc[v+9]));
          uint16_t p3 = pack_e4m3x2(sw(acc[b+12], acc[v+12]), sw(acc[b+13], acc[v+13]));
          uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, 0xffffffffu);
          if (r0 < p.T) *reinterpret_cast<uint2*>(p.out8 + (size_t)r0 * p.Hd + c0 + gg * 32 + tig * 8) = out;
        }
        {
          uint16_t p0 = pack_e4m3x2(sw(acc[b+2], acc[v+2]),   sw(acc[b+3], acc[v+3]));
          uint16_t p1 = pack_e4m3x2(sw(acc[b+6], acc[v+6]),   sw(acc[b+7], acc[v+7]));
          uint16_t p2 = pack_e4m3x2(sw(acc[b+10], acc[v+10]), sw(acc[b+11], acc[v+11]));
          uint16_t p3 = pack_e4m3x2(sw(acc[b+14], acc[v+14]), sw(acc[b+15], acc[v+15]));
          uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, 0xffffffffu);
          if (r1 < p.T) *reinterpret_cast<uint2*>(p.out8 + (size_t)r1 * p.Hd + c0 + gg * 32 + tig * 8) = out;
        }
      }
    }
    UT_MARK(3);
    UT_END;
    return;
  }
  const float si = p.scIn, so = p.scOut * si;
  constexpr int NG32 = HALF / 32;
#pragma unroll
  for (int gg = 0; gg < NG32; ++gg) {
    const int b = gg * 32, v = b + 16;
    if (r0 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+0]*si)*acc[v+0]*so,   silu_(acc[b+1]*si)*acc[v+1]*so);
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+4]*si)*acc[v+4]*so,   silu_(acc[b+5]*si)*acc[v+5]*so);
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+8]*si)*acc[v+8]*so,   silu_(acc[b+9]*si)*acc[v+9]*so);
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+12]*si)*acc[v+12]*so, silu_(acc[b+13]*si)*acc[v+13]*so);
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r0 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
    if (r1 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+2]*si)*acc[v+2]*so,   silu_(acc[b+3]*si)*acc[v+3]*so);
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+6]*si)*acc[v+6]*so,   silu_(acc[b+7]*si)*acc[v+7]*so);
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+10]*si)*acc[v+10]*so, silu_(acc[b+11]*si)*acc[v+11]*so);
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+14]*si)*acc[v+14]*so, silu_(acc[b+15]*si)*acc[v+15]*so);
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r1 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
  }
  UT_MARK(3);
  UT_END;
#endif
}

// 3-WG FP8 ZeroY SwiGLU (BM=192, BN=192 -> 96 FP8 cols, BK=128, ST=4, REG:128 BAR:1 STACK:0):
// PERM64+32 (permMode=3) writes 64 cols via 1x STG.128 + 32 cols via 1x STG.64 per row (0 STS.U8, 0 epilogue barriers, 0 TMA store).
// (fable: BM_ = 128, two warpgroups - 1,008 rows x 3,072 outputs is then 8 x 16 = 128 tiles, one an SM, where the 2-WG 128 x 128
//  form puts 192 CTAs on 132 SMs and the 60 doubled SMs set the time: launchCtE8, AF3_UP8_OW128=0 off)
template <int KFIX = 0, int BM_ = 192, bool HACC8 = false>
__global__ void __launch_bounds__(BM_ * 2, 1)
upSwigluE8ZeroYK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM_ == 192 || BM_ == 128 || BM_ == 256, "upSwigluE8ZeroYK BM");
  constexpr int BM = BM_, BN = 192, BK = 128, ST = 4;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    if (nch > 0) {
      mbar_expect(bars + 0, SB);
      tma_load_2d(sB, &p.tmW, bars + 0, 0, n0);
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
    if (nch > 0) tma_load_2d(sA, &p.tmX, bars + 0, 0, m0);
#pragma unroll
    for (int s = 1; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  float acc[HACC8 ? 1 : 96];
  uint32_t accH[HACC8 ? 48 : 1];
  mbar_wait(bars + 0, 0);
  {
    const uint64_t da = desc_sw128(sA_u), db = desc_sw128(sB_u);
    wgmma_fence();
    if constexpr (HACC8) {
      wgmma_ss_n192k32_e4m3_h<0>(accH, da,        db);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 6ull, db + 6ull);
    } else {
      wgmma_ss_n192k32_e4m3<0>(acc, da,        db);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
    }
    wgmma_commit();
  }
  auto stepCh = [&](int ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint64_t da = desc_sw128(sA_u + (uint32_t)(cur * AB)), db = desc_sw128(sB_u + (uint32_t)(cur * BB));
    wgmma_fence();
    if constexpr (HACC8) {
      wgmma_ss_n192k32_e4m3_h<1>(accH, da,        db);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3_h<1>(accH, da + 6ull, db + 6ull);
    } else {
      wgmma_ss_n192k32_e4m3<1>(acc, da,        db);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
    }
    wgmma_commit();
    const int oldCh = ch - 1, ref = oldCh + ST;
    if (ref < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, ref * BK, m0);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, ref * BK, n0);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll
    for (int ch = 1; ch < (KFIX >> 7); ++ch) { stepCh(ch); }
  } else {
    for (int ch = 1; ch < nch; ++ch) { stepCh(ch); }
  }
  wgmma_wait0();

  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
  if constexpr (HACC8) {
    if (__builtin_expect((p.forceInf & 0x08u) != 0u && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0, 0)) {
      accH[0] = 0x7c000000u;
    }
    uint32_t ovfBits = 0u;
    if (r0 < p.T) {
#pragma unroll
      for (int j = 0; j < 48; j += 2) ovfBits |= up_exp_carry2(accH[j]);
    }
    if (r1 < p.T) {
#pragma unroll
      for (int j = 1; j < 48; j += 2) ovfBits |= up_exp_carry2(accH[j]);
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
      if (p.pvDiag) atomicOr(p.pvDiag, 0x08u);
    }
    const uint32_t hsH2 = up_pack_h2(0.5f * p.scIn, 0.5f * p.scIn);
    const uint32_t vscH2 = up_pack_h2(p.scIn * p.scOut, p.scIn * p.scOut);
    auto storeRowH = [&](int row, int o) {
      if (row >= p.T) return;
      uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
      uint16_t p0 = up_sv_e4m3x2_h2(accH[0+o],  accH[2+o],  hsH2, vscH2);
      uint16_t p1 = up_sv_e4m3x2_h2(accH[4+o],  accH[6+o],  hsH2, vscH2);
      uint16_t p2 = up_sv_e4m3x2_h2(accH[8+o],  accH[10+o], hsH2, vscH2);
      uint16_t p3 = up_sv_e4m3x2_h2(accH[12+o], accH[14+o], hsH2, vscH2);
      uint16_t q0 = up_sv_e4m3x2_h2(accH[16+o], accH[18+o], hsH2, vscH2);
      uint16_t q1 = up_sv_e4m3x2_h2(accH[20+o], accH[22+o], hsH2, vscH2);
      uint16_t q2 = up_sv_e4m3x2_h2(accH[24+o], accH[26+o], hsH2, vscH2);
      uint16_t q3 = up_sv_e4m3x2_h2(accH[28+o], accH[30+o], hsH2, vscH2);
      *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
          (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
          (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      uint16_t t0 = up_sv_e4m3x2_h2(accH[32+o], accH[34+o], hsH2, vscH2);
      uint16_t t1 = up_sv_e4m3x2_h2(accH[36+o], accH[38+o], hsH2, vscH2);
      uint16_t t2 = up_sv_e4m3x2_h2(accH[40+o], accH[42+o], hsH2, vscH2);
      uint16_t t3 = up_sv_e4m3x2_h2(accH[44+o], accH[46+o], hsH2, vscH2);
      *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
          (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
    };
    storeRowH(r0, 0);
    storeRowH(r1, 1);
  } else {
    const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
    auto sv = [&](float x, float v) -> float { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs)); const float xc = x * cc; return fmaf(th, xc, xc) * v; };
    auto storeRow = [&](int row, int o) {
      if (row >= p.T) return;
      uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
      uint16_t p0 = pack_e4m3x2(sv(acc[0+o],  acc[4+o]),  sv(acc[0+o+1],  acc[4+o+1]));
      uint16_t p1 = pack_e4m3x2(sv(acc[8+o],  acc[12+o]), sv(acc[8+o+1],  acc[12+o+1]));
      uint16_t p2 = pack_e4m3x2(sv(acc[16+o], acc[20+o]), sv(acc[16+o+1], acc[20+o+1]));
      uint16_t p3 = pack_e4m3x2(sv(acc[24+o], acc[28+o]), sv(acc[24+o+1], acc[28+o+1]));
      uint16_t q0 = pack_e4m3x2(sv(acc[32+o], acc[36+o]), sv(acc[32+o+1], acc[36+o+1]));
      uint16_t q1 = pack_e4m3x2(sv(acc[40+o], acc[44+o]), sv(acc[40+o+1], acc[44+o+1]));
      uint16_t q2 = pack_e4m3x2(sv(acc[48+o], acc[52+o]), sv(acc[48+o+1], acc[52+o+1]));
      uint16_t q3 = pack_e4m3x2(sv(acc[56+o], acc[60+o]), sv(acc[56+o+1], acc[60+o+1]));
      *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
          (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
          (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      uint16_t t0 = pack_e4m3x2(sv(acc[64+o], acc[68+o]), sv(acc[64+o+1], acc[68+o+1]));
      uint16_t t1 = pack_e4m3x2(sv(acc[72+o], acc[76+o]), sv(acc[72+o+1], acc[76+o+1]));
      uint16_t t2 = pack_e4m3x2(sv(acc[80+o], acc[84+o]), sv(acc[80+o+1], acc[84+o+1]));
      uint16_t t3 = pack_e4m3x2(sv(acc[88+o], acc[92+o]), sv(acc[88+o+1], acc[92+o+1]));
      *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
          (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
    };
    storeRow(r0, 0);
    storeRow(r1, 2);
  }
#endif
}

// Persistent 4-stage 128x256 FP8 ZeroY SwiGLU (384 thr, setmaxnreg 40/232, REG:168 STACK:0, PERM64 mode-2 2x STG.128).
// Same wave count as 192x192 at 400/800/1000/1400 on 132 SMs with -11.1% max math and 2x coalesced 16B stores (0 bitDiff vs 192x192).
template <int KFIX = 768>
__global__ void __launch_bounds__(384, 1)
upSwigluE8ZeroY128x256PersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 256, BK = 128, ST = 4;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);
  const int mTiles = p.mTiles, count = p.numTiles;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    setmaxnreg_dec<40>();
    if (tid != 256) return;
    const int tile0 = (int)blockIdx.x;
    if (tile0 < count) {
      const int n0 = BN * (tile0 / mTiles);
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) {
          mbar_expect(full + s, SB);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
        }
      }
    }
    PDL_WAIT(); PDL_TRIGGER();
    uint32_t u = 0;
    for (int tile = tile0; tile < count; tile += (int)gridDim.x) {
      const int m0 = BM * (tile % mTiles), n0 = BN * (tile / mTiles);
      if (tile == tile0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
          if (s < nch) { tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0); ++u; }
        }
        for (int ch = ST; ch < nch; ++ch, ++u) {
          const int s = (int)(u & 3u);
          mbar_wait(empty + s, ((u >> 2) - 1u) & 1u);
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      } else {
        for (int ch = 0; ch < nch; ++ch, ++u) {
          const int s = (int)(u & 3u);
          if (u >= 4u) mbar_wait(empty + s, ((u >> 2) - 1u) & 1u);
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<232>();
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  auto sv = [&](float x, float v) -> float { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs)); const float xc = x * cc; return fmaf(th, xc, xc) * v; };
  uint32_t u = 0;
  for (int tile = (int)blockIdx.x; tile < count; tile += (int)gridDim.x) {
    const int m0 = BM * (tile % mTiles), n0 = BN * (tile / mTiles);
    float acc[128];
    for (int ch = 0; ch < nch; ++ch, ++u) {
      const int s = (int)(u & 3u);
      mbar_wait(full + s, (u >> 2) & 1u);
      const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB));
      wgmma_fence();
      if (ch == 0) wgmma_ss_n256k32_e4m3<0>(acc, da, db);
      else         wgmma_ss_n256k32_e4m3<1>(acc, da, db);
      wgmma_ss_n256k32_e4m3<1>(acc, da + 2ull, db + 2ull);
      wgmma_ss_n256k32_e4m3<1>(acc, da + 4ull, db + 4ull);
      wgmma_ss_n256k32_e4m3<1>(acc, da + 6ull, db + 6ull);
      wgmma_commit();
      if (ch >= 1) { wgmma_wait1(); if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 1u) & 3u)); }
    }
    wgmma_wait0();
    if (nch > 0 && wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 1u) & 3u));
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
    auto storeRow = [&](int row, int o) {
      if (row >= p.T) return;
      uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
      uint16_t a0 = pack_e4m3x2(sv(acc[0+o],  acc[16+o]),  sv(acc[0+o+1],  acc[16+o+1]));
      uint16_t a1 = pack_e4m3x2(sv(acc[4+o],  acc[20+o]),  sv(acc[4+o+1],  acc[20+o+1]));
      uint16_t a2 = pack_e4m3x2(sv(acc[8+o],  acc[24+o]),  sv(acc[8+o+1],  acc[24+o+1]));
      uint16_t a3 = pack_e4m3x2(sv(acc[12+o], acc[28+o]),  sv(acc[12+o+1], acc[28+o+1]));
      uint16_t a4 = pack_e4m3x2(sv(acc[32+o], acc[48+o]),  sv(acc[32+o+1], acc[48+o+1]));
      uint16_t a5 = pack_e4m3x2(sv(acc[36+o], acc[52+o]),  sv(acc[36+o+1], acc[52+o+1]));
      uint16_t a6 = pack_e4m3x2(sv(acc[40+o], acc[56+o]),  sv(acc[40+o+1], acc[56+o+1]));
      uint16_t a7 = pack_e4m3x2(sv(acc[44+o], acc[60+o]),  sv(acc[44+o+1], acc[60+o+1]));
      *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
          (uint32_t)a0|((uint32_t)a1<<16), (uint32_t)a2|((uint32_t)a3<<16),
          (uint32_t)a4|((uint32_t)a5<<16), (uint32_t)a6|((uint32_t)a7<<16));
      uint16_t b0 = pack_e4m3x2(sv(acc[64+o],  acc[80+o]),  sv(acc[64+o+1],  acc[80+o+1]));
      uint16_t b1 = pack_e4m3x2(sv(acc[68+o],  acc[84+o]),  sv(acc[68+o+1],  acc[84+o+1]));
      uint16_t b2 = pack_e4m3x2(sv(acc[72+o],  acc[88+o]),  sv(acc[72+o+1],  acc[88+o+1]));
      uint16_t b3 = pack_e4m3x2(sv(acc[76+o],  acc[92+o]),  sv(acc[76+o+1],  acc[92+o+1]));
      uint16_t b4 = pack_e4m3x2(sv(acc[96+o],  acc[112+o]), sv(acc[96+o+1],  acc[112+o+1]));
      uint16_t b5 = pack_e4m3x2(sv(acc[100+o], acc[116+o]), sv(acc[100+o+1], acc[116+o+1]));
      uint16_t b6 = pack_e4m3x2(sv(acc[104+o], acc[120+o]), sv(acc[104+o+1], acc[120+o+1]));
      uint16_t b7 = pack_e4m3x2(sv(acc[108+o], acc[124+o]), sv(acc[108+o+1], acc[124+o+1]));
      *reinterpret_cast<uint4*>(dst + 64 + tig * 16) = make_uint4(
          (uint32_t)b0|((uint32_t)b1<<16), (uint32_t)b2|((uint32_t)b3<<16),
          (uint32_t)b4|((uint32_t)b5<<16), (uint32_t)b6|((uint32_t)b7<<16));
    };
    storeRow(r0, 0); storeRow(r1, 2);
  }
#endif
}

// (#822: 192-row PERM64 mode-2 FP8 UpSwiGLU family — pure 192x256 persistent + mixed 192x256/192x192 with KITE paired STG.128 stores
//  and ANaka/DANIAL/WARP max-wide closed-form schedule W = (sms/4)*R - 2*m192 for R in {2, 3}. Reuses existing mode-2 PERM64 pack,
//  Reuses physical mode 2, selects it instead of mode 3 at T=7041..7296. Tested bit-exact vs 128x256PersistK. AF3_UP8_MIX=0 disables.)
struct UpMixP {
  CUtensorMap tmX, tmW256, tmW192;
  uint8_t* out8;
  int live, W, S, P, sms;
  uint32_t invW, invS;
  float scIn, scOut;
};
inline uint32_t up8FastInv(int d) { return (uint32_t)(((UINT64_C(1) << 32) + (uint64_t)d - 1ull) / (uint64_t)d); }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int O>
__device__ __forceinline__ uint2 up8Group8(const float* a, float hs, float cc) {
  auto sv = [&](float x, float y) {
    const float v = x * cc;
    return fmaf(tanhf_(x * hs), v, v) * y;
  };
  auto pair = [&](int i) {
    return (uint32_t)pack_e4m3x2(sv(a[i], a[i + 16]), sv(a[i + 1], a[i + 17]));
  };
  return make_uint2(pair(O) | (pair(O + 4) << 16), pair(O + 8) | (pair(O + 12) << 16));
}

template <int Width> struct UpMixFrag;
template <> struct UpMixFrag<192> { float lo[96]; };
template <> struct UpMixFrag<256> { float lo[64], hi[64]; };

template <int O, int N>
__device__ __forceinline__ void up8WriteMix(uint8_t* out, int live, int row, int nt, int tig,
                                            const UpMixFrag<N>& acc, float hs, float cc, int pos, uint2& carry) {
  static_assert(N == 192 || N == 256, "up8WriteMix N");
  if (row >= live) return;
  uint8_t* d = out + (size_t)row * 1536 + tig * 16;
  const uint2 x = up8Group8<O>(acc.lo, hs, cc);
  const uint2 y = up8Group8<O>(acc.lo + 32, hs, cc);
  if constexpr (N == 256) {
    const uint2 z = up8Group8<O>(acc.hi, hs, cc);
    const uint2 w = up8Group8<O>(acc.hi + 32, hs, cc);
    *reinterpret_cast<uint4*>(d + nt * 128)      = make_uint4(x.x, x.y, y.x, y.y);
    *reinterpret_cast<uint4*>(d + nt * 128 + 64) = make_uint4(z.x, z.y, w.x, w.y);
  } else {
    const uint2 z = up8Group8<O>(acc.lo + 64, hs, cc);
    uint8_t* p = d + (nt >> 1) * 192;
    if (pos) {
      *reinterpret_cast<uint4*>(p + 64)  = make_uint4(carry.x, carry.y, x.x, x.y);
      *reinterpret_cast<uint4*>(p + 128) = make_uint4(y.x, y.y, z.x, z.y);
    } else {
      *reinterpret_cast<uint4*>(p) = make_uint4(x.x, x.y, y.x, y.y);
      carry = z;
    }
  }
}
#endif

// (#828: KITE #8010039308, DANIAL #8012123679 + #8012970991 idle __syncwarp(), adapted from ANaka 59dfc78a wide tile & PERM64 store)
// Mode 4 on 132 SMs (T in 5185..5632, L=1037..1126): each CTA processes 192 + 192 + 128 rows x 256 cols, reloading W per band.
struct HeightP {
  CUtensorMap tmX, tmW256, tmX128;
  uint8_t* out8;
  int live;
  float scIn, scOut;
};
constexpr int heightBytes = 4 * (192 + 256) * 128 + 256;
static_assert(heightBytes <= 232448, "upSwigluE8HeightK smem");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int O> __device__ __forceinline__ uint2 heightGroup8(const float* a, float hs, float cc) {
  auto sv = [&](float x, float y) {
    const float v = x * cc;
    return fmaf(tanhf_(x * hs), v, v) * y;
  };
  auto pair = [&](int i) { return (uint32_t)pack_e4m3x2(sv(a[i], a[i + 16]), sv(a[i + 1], a[i + 17])); };
  return make_uint2(pair(O) | (pair(O + 4) << 16), pair(O + 8) | (pair(O + 12) << 16));
}
struct HeightAcc {
  float lo[64], hi[64];
};
template <int O>
__device__ __forceinline__ void heightStore(const HeightP& p, int row, int nt, int tig, const HeightAcc& acc, float hs, float cc) {
  if (row >= p.live) return;
  uint8_t* d = p.out8 + (size_t)row * 1536 + nt * 128 + tig * 16;
  const uint2 x = heightGroup8<O>(acc.lo, hs, cc);
  const uint2 y = heightGroup8<O>(acc.lo + 32, hs, cc);
  const uint2 z = heightGroup8<O>(acc.hi, hs, cc);
  const uint2 w = heightGroup8<O>(acc.hi + 32, hs, cc);
  *reinterpret_cast<uint4*>(d) = make_uint4(x.x, x.y, y.x, y.y);
  *reinterpret_cast<uint4*>(d + 64) = make_uint4(z.x, z.y, w.x, w.y);
}
#endif

template <int KFIX> __global__ void __launch_bounds__(512, 1) upSwigluE8HeightK(const __grid_constant__ HeightP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(KFIX == 768, "upSwigluE8HeightK KFIX=768");
  constexpr int AB = 192 * 128, BB = 256 * 128, ST = 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* A = sm;
  uint8_t* B = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(B + ST * BB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int c = (int)blockIdx.x;
  if (c >= 132) return;
  const int strip = c % 11, nt = c / 11;
  constexpr int tiles = 3;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n" :: "l"(&p.tmX), "l"(&p.tmW256), "l"(&p.tmX128));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();
  if (wg == 3) {
    setmaxnreg_dec<32>();
    if (tid != 384) return;
    unsigned u = 0;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const bool tail = tile == 2;
      const int m = tail ? 4224 + 128 * strip : 2112 * tile + 192 * strip;
      const CUtensorMap* X = tail ? &p.tmX128 : &p.tmX;
#pragma unroll 1
      for (int k = 0; k < KFIX / 128; ++k, ++u) {
        const unsigned slot = u & 3;
        if (u >= ST) mbar_wait(empty + slot, ((u >> 2) - 1) & 1);
        mbar_expect(full + slot, BB + (tail ? 128 * 128 : AB));
        tma_load_2d(B + slot * BB, &p.tmW256, full + slot, k * 128, nt * 256);
        if (u == 0) { PDL_WAIT(); PDL_TRIGGER(); }
        tma_load_2d(A + slot * AB, X, full + slot, k * 128, m);
      }
    }
    return;
  }
  setmaxnreg_inc<160>();
  const uint32_t a = smem_u32(A) + (uint32_t)wg * 64 * 128, b = smem_u32(B);
  const int mine = wg + 1, next = (wg == 2 ? 1 : wg + 2);
  const bool release = lane == 0;
  if (wg) pp_bar_sync(mine, 256);
  unsigned u = 0;
#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    const bool tail = tile == 2;
    const int m = tail ? 4224 + 128 * strip : 2112 * tile + 192 * strip;
    const bool active = !tail || wg < 2;
    HeightAcc acc;
    auto chunk = [&](auto scale) {
      constexpr int sd = decltype(scale)::value;
      const unsigned s = u & 3;
      mbar_wait(full + s, (u >> 2) & 1);
      if (active) {
        const uint64_t da = desc_sw128(a + s * AB), db = desc_sw128(b + s * BB);
        wgmma_fence();
        const uint64_t db1 = db + 1024;
        auto& a0 = acc.lo;
        auto& a1 = acc.hi;
        wgmma_ss_n128k32_e4m3<sd>(a0, da + 0, db + 0);
        wgmma_ss_n128k32_e4m3<sd>(a1, da + 0, db1 + 0);
        wgmma_ss_n128k32_e4m3<1>(a0, da + 2, db + 2);
        wgmma_ss_n128k32_e4m3<1>(a1, da + 2, db1 + 2);
        wgmma_ss_n128k32_e4m3<1>(a0, da + 4, db + 4);
        wgmma_ss_n128k32_e4m3<1>(a1, da + 4, db1 + 4);
        wgmma_ss_n128k32_e4m3<1>(a0, da + 6, db + 6);
        wgmma_ss_n128k32_e4m3<1>(a1, da + 6, db1 + 6);
        wgmma_commit();
      }
      ++u;
    };
    auto pair = [&](auto scale, bool last) {
      chunk(scale);
      chunk(std::integral_constant<int, 1>{});
      if (active) wgmma_wait1();
      else __syncwarp();  // All idle lanes finish both parity waits before lane 0 releases either slot.
      if (release) mbar_arrive(empty + ((u - 2) & 3));
      if (!last || wg < 2 || !tail) pp_bar_arrive(next, 256);
      if (active) wgmma_wait0();
      if (release) mbar_arrive(empty + ((u - 1) & 3));
      if (!last) pp_bar_sync(mine, 256);
    };
    pair(std::integral_constant<int, 0>{}, false);
    pair(std::integral_constant<int, 1>{}, false);
    pair(std::integral_constant<int, 1>{}, true);
    if (active) {
      const int row = m + 64 * wg + 16 * wiw + (lane >> 2);
      const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
      heightStore<0>(p, row, nt, lane & 3, acc, hs, cc);
      heightStore<2>(p, row + 8, nt, lane & 3, acc, hs, cc);
    }
    if (!tail) pp_bar_sync(mine, 256);
  }
#endif
}

// Pure 192x256 persistent FP8 ZeroY SwiGLU (3 consumer WGs + 1 TMA producer WG, PP on, AllWarps=true, PERM64 mode-2).
// Beats 128x256 & 192x192 wherever w192x256 <= 2 && w192x256 < min(w256, w192) (e.g. S=11 1w vs 2w, S=17..22 2w vs 3w).
template <int KFIX = 768>
__global__ void __launch_bounds__(512, 1)
upSwigluE8ZeroY192x256PersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(KFIX == 768, "upSwigluE8ZeroY192x256PersistK KFIX=768");
  constexpr int AB = 192 * 128, BB = 256 * 128, SB = AB + BB, ST = 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* A = sm;
  uint8_t* B = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(B + ST * BB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int c = (int)blockIdx.x, mTiles = p.mTiles, count = p.numTiles;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();
  if (wg == 3) {
    setmaxnreg_dec<32>();
    if (tid != 384) return;
    unsigned u = 0;
    for (int tile = c; tile < count; tile += (int)gridDim.x) {
      const int m0 = (tile % mTiles) * 192, n0 = (tile / mTiles) * 256;
#pragma unroll 1
      for (int k = 0; k < 6; ++k, ++u) {
        const unsigned s = u & 3u;
        if (u >= ST) mbar_wait(empty + s, ((u >> 2) - 1u) & 1u);
        mbar_expect(full + s, SB);
        tma_load_2d(B + s * BB, &p.tmW, full + s, k * 128, n0);
        if (u == 0) { PDL_WAIT(); PDL_TRIGGER(); }
        tma_load_2d(A + s * AB, &p.tmX, full + s, k * 128, m0);
      }
    }
    return;
  }
  setmaxnreg_inc<160>();
  const uint32_t a = smem_u32(A) + (uint32_t)wg * 64 * 128, b = smem_u32(B);
  const int mine = wg + 1, next = (wg == 2 ? 1 : wg + 2);
  const bool release = (lane == 0);
  if (c >= count) return;
  if (wg) pp_bar_sync(mine, 256);
  unsigned u = 0;
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  for (int tile = c; tile < count; tile += (int)gridDim.x) {
    const int m0 = (tile % mTiles) * 192, nt = tile / mTiles;
    const bool more = (tile + (int)gridDim.x < count);
    float a0[64], a1[64];
    auto chunk = [&](auto scale) {
      constexpr int sd = decltype(scale)::value;
      const unsigned s = u & 3u;
      mbar_wait(full + s, (u >> 2) & 1u);
      const uint64_t da = desc_sw128(a + s * AB), db = desc_sw128(b + s * BB), db1 = db + 1024;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<sd>(a0, da + 0, db + 0);
      wgmma_ss_n128k32_e4m3<sd>(a1, da + 0, db1 + 0);
      wgmma_ss_n128k32_e4m3<1>(a0, da + 2, db + 2);
      wgmma_ss_n128k32_e4m3<1>(a1, da + 2, db1 + 2);
      wgmma_ss_n128k32_e4m3<1>(a0, da + 4, db + 4);
      wgmma_ss_n128k32_e4m3<1>(a1, da + 4, db1 + 4);
      wgmma_ss_n128k32_e4m3<1>(a0, da + 6, db + 6);
      wgmma_ss_n128k32_e4m3<1>(a1, da + 6, db1 + 6);
      wgmma_commit();
      ++u;
    };
    auto pair = [&](auto scale, bool last) {
      chunk(scale);
      chunk(std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (release) mbar_arrive(empty + ((u - 2u) & 3u));
      if (!last || wg < 2 || more) pp_bar_arrive(next, 256);
      wgmma_wait0();
      if (release) mbar_arrive(empty + ((u - 1u) & 3u));
      if (!last) pp_bar_sync(mine, 256);
    };
    pair(std::integral_constant<int, 0>{}, false);
    pair(std::integral_constant<int, 1>{}, false);
    pair(std::integral_constant<int, 1>{}, true);
    const int row = m0 + 64 * wg + 16 * wiw + (lane >> 2);
    const int tig = lane & 3;
    auto st = [&](int r, auto oTag) {
      constexpr int O = decltype(oTag)::value;
      if (r >= p.T) return;
      uint8_t* d = p.out8 + (size_t)r * p.Hd + nt * 128 + tig * 16;
      const uint2 x = up8Group8<O>(a0, hs, cc), y = up8Group8<O>(a0 + 32, hs, cc);
      const uint2 z = up8Group8<O>(a1, hs, cc), w = up8Group8<O>(a1 + 32, hs, cc);
      *reinterpret_cast<uint4*>(d)      = make_uint4(x.x, x.y, y.x, y.y);
      *reinterpret_cast<uint4*>(d + 64) = make_uint4(z.x, z.y, w.x, w.y);
    };
    st(row, std::integral_constant<int, 0>{});
    st(row + 8, std::integral_constant<int, 2>{});
    if (more) pp_bar_sync(mine, 256);
  }
#endif
}

// Mixed-width 192x256 + paired 192x192 persistent FP8 ZeroY SwiGLU (RFIX in {2, 3}, Hd == 1536, K == 768, PERM64 mode-2).
// Block c in [0..sms-1]: paired=(c<P) does (RFIX-1) wide 256-col tiles + 1 narrow 192-col pair; unpaired does RFIX wide tiles.
template <int RFIX>
__global__ void __launch_bounds__(512, 1)
upSwigluE8Mix192K(const __grid_constant__ UpMixP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(RFIX == 2 || RFIX == 3, "upSwigluE8Mix192K RFIX");
  constexpr int AB = 192 * 128, BB = 256 * 128, ST = 4;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* A = sm;
  uint8_t* B = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(B + ST * BB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int c = (int)blockIdx.x;
  if (c >= p.sms) return;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tmX), "l"(&p.tmW256), "l"(&p.tmW192));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();
  const int W = p.W, S = p.S, P = p.P, sms = p.sms;
  const uint32_t invW = p.invW, invS = p.invS;
  auto visitU = [&](auto&& emit) {
    const bool paired = (c < P);
    const int wCnt = paired ? (RFIX - 1) : RFIX;
#pragma unroll 1
    for (int q = 0; q < wCnt; ++q) {
      const int t = (q < RFIX - 1) ? (c + q * sms) : ((RFIX - 1) * sms + (c - P));
      const int col = (int)__umulhi((uint32_t)t, invW);
      const int strip = t - col * W;
      emit(std::integral_constant<int, 256>{}, strip, col, paired || (q + 1 < wCnt), -1);
    }
    if (paired) {
      const int pairIdx = (int)__umulhi((uint32_t)c, invS);
      const int strip = W + (c - pairIdx * S);
#pragma unroll 1
      for (int pos = 0; pos < 2; ++pos)
        emit(std::integral_constant<int, 192>{}, strip, 2 * pairIdx + pos, pos == 0, pos);
    }
  };
  if (wg == 3) {
    setmaxnreg_dec<32>();
    if (tid != 384) return;
    unsigned u = 0;
    auto load = [&](auto tag, int m, int n) {
      constexpr int N = decltype(tag)::value;
      const CUtensorMap* Wm = (N == 256) ? &p.tmW256 : &p.tmW192;
#pragma unroll 1
      for (int k = 0; k < 6; ++k, ++u) {
        const unsigned s = u & 3u;
        if (u >= ST) mbar_wait(empty + s, ((u >> 2) - 1u) & 1u);
        mbar_expect(full + s, AB + N * 128);
        tma_load_2d(B + s * BB, Wm, full + s, k * 128, n);
        if (u == 0) { PDL_WAIT(); PDL_TRIGGER(); }
        tma_load_2d(A + s * AB, &p.tmX, full + s, k * 128, m);
      }
    };
    visitU([&](auto tag, int strip, int col, bool, int) { load(tag, strip * 192, col * decltype(tag)::value); });
    return;
  }
  setmaxnreg_inc<160>();
  const uint32_t a = smem_u32(A) + (uint32_t)wg * 64 * 128, b = smem_u32(B);
  const int mine = wg + 1, next = (wg == 2 ? 1 : wg + 2);
  const bool release = (lane == 0);
  if (wg) pp_bar_sync(mine, 256);
  unsigned u = 0;
  uint2 carry0{}, carry1{};
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  visitU([&](auto tag, int strip, int nt, bool more, int pos) {
    constexpr int N = decltype(tag)::value;
    UpMixFrag<N> acc;
    auto chunk = [&](auto scale) {
      constexpr int sd = decltype(scale)::value;
      const unsigned s = u & 3u;
      mbar_wait(full + s, (u >> 2) & 1u);
      const uint64_t da = desc_sw128(a + s * AB), db = desc_sw128(b + s * BB);
      wgmma_fence();
      if constexpr (N == 256) {
        const uint64_t db1 = db + 1024;
        wgmma_ss_n128k32_e4m3<sd>(acc.lo, da + 0, db + 0);
        wgmma_ss_n128k32_e4m3<sd>(acc.hi, da + 0, db1 + 0);
        wgmma_ss_n128k32_e4m3<1>(acc.lo, da + 2, db + 2);
        wgmma_ss_n128k32_e4m3<1>(acc.hi, da + 2, db1 + 2);
        wgmma_ss_n128k32_e4m3<1>(acc.lo, da + 4, db + 4);
        wgmma_ss_n128k32_e4m3<1>(acc.hi, da + 4, db1 + 4);
        wgmma_ss_n128k32_e4m3<1>(acc.lo, da + 6, db + 6);
        wgmma_ss_n128k32_e4m3<1>(acc.hi, da + 6, db1 + 6);
      } else {
        wgmma_ss_n192k32_e4m3<sd>(acc.lo, da + 0, db + 0);
        wgmma_ss_n192k32_e4m3<1>(acc.lo, da + 2, db + 2);
        wgmma_ss_n192k32_e4m3<1>(acc.lo, da + 4, db + 4);
        wgmma_ss_n192k32_e4m3<1>(acc.lo, da + 6, db + 6);
      }
      wgmma_commit();
      ++u;
    };
    auto pair = [&](auto scale, bool last) {
      chunk(scale);
      chunk(std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (release) mbar_arrive(empty + ((u - 2u) & 3u));
      if (!last || wg < 2 || more) pp_bar_arrive(next, 256);
      wgmma_wait0();
      if (release) mbar_arrive(empty + ((u - 1u) & 3u));
      if (!last) pp_bar_sync(mine, 256);
    };
    pair(std::integral_constant<int, 0>{}, false);
    pair(std::integral_constant<int, 1>{}, false);
    pair(std::integral_constant<int, 1>{}, true);
    const int row = strip * 192 + 64 * wg + 16 * wiw + (lane >> 2);
    up8WriteMix<0>(p.out8, p.live, row, nt, lane & 3, acc, hs, cc, pos, carry0);
    up8WriteMix<2>(p.out8, p.live, row + 8, nt, lane & 3, acc, hs, cc, pos, carry1);
    if (more) pp_bar_sync(mine, 256);
  });
#endif
}

// Weight-resident 192-column FP8 ZeroY SwiGLU for Hd 1536, K 768 (fable #1047-Up; the strip form is KITE's and BIO-RAT's, after
// BIO-RAT's weight-resident QKVG kernels). Block c owns weight strip c % 16: its 192 weight rows x 768 = 144 KiB stay in shared
// memory for the whole launch, where the tile forms fetch a tile's weights again with every tile (25..70 % fewer weight bytes).
//  - The work is dealt in 64-row units (one warpgroup's product): unit u goes to slot u % (3 x per), slot = (warpgroup, block)
//    with the warpgroup in the high part, per = blocks a strip. So a block's load is ceil(units / per) warpgroup-units at ANY
//    row count: no row-tile rounding, and the lengths that needed mixed tile shapes to fill their last round need nothing.
//    A round in which only one or two warpgroups still have a unit closes its ping-pong ring over those.
//  - Inputs arrive as 64-row boxes, one ring of two 8 KiB slots a warpgroup, each ring fed by its own thread. A pair's two
//    slots are released inside its own ping-pong turn and that warpgroup's next pair is a turn away, so two slots are enough.
//    6 x 24 KiB + 6 x 8 KiB + barriers = 196,864 B, the persistent form's footprint, so the block still fits beside the
//    previous kernel's blocks under the PDL edge (with three slots, 221,440 B, it does not: +0.2 % at 600 tokens).
//  - Three issuing threads in three warps: 8 KiB requests from one thread reach a third of the rate of 24 KiB ones, three
//    warps side by side the same rate.
//  - Request order is the point. The TMA queue is per issuing thread and FIFO, and these weights come from DRAM in every call,
//    so an input box queued behind two weight boxes waits for both. Each issuer asks for one weight chunk before the PDL wait,
//    then its first two input boxes, and only then its second weight chunk (needed from the fourth chunk on). All six chunks
//    first cost +0.4 % diffusion at 600 tokens; this order gives -0.5 % at 600 and -0.95 % at 1,200 against the persistent form
//    (GH200, OB0 8-bit level 2, 5 samples x 200 steps; H100 SXM -0.77 / -0.70 %).
//  - Every slot is used three times a round; the barrier phases follow from the round count.
// Products, their order and the epilogue are those of upSwigluE8ZeroYPersistK<768, true>: same bytes.
template <bool HACC8 = false>
__global__ void __launch_bounds__(512, 1)
upSwigluE8WResK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BN = 192, BK = 128, NCH = 6, NTL = 4, NS = 2, UPV = NCH / NS;   // 16 strips; UPV: uses of a slot a round
  constexpr int BB = BN * BK, XB = 64 * BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + NCH * BB;
  uint64_t* wfull = reinterpret_cast<uint64_t*>(sX + 3 * NS * XB);
  uint64_t* xfull = wfull + NCH;
  uint64_t* xempty = xfull + 3 * NS;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int sn = (int)blockIdx.x & ((1 << NTL) - 1), sj = (int)blockIdx.x >> NTL, per = (int)gridDim.x >> NTL;
  const int U = (p.T + 63) >> 6, ring = 3 * per;   // warpgroup v of this block: units sj + v * per + ring * k
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmO), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < NCH; ++s) { mbar_init(wfull + s, 1); }
#pragma unroll
    for (int s = 0; s < 3 * NS; ++s) { mbar_init(xfull + s, 1); mbar_init(xempty + s, 1); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    setmaxnreg_dec<32>();
    if (lane != 0 || wiw == 3) return;
    const int w = wiw;   // issuer of warpgroup w's ring and of weight chunks w and w + 3
    const bool any = sj < U;   // the block has work (warpgroup 0 has a unit)
    const int u0 = sj + w * per;
    if (any) {
      mbar_expect(wfull + w, BB);
      tma_load_2d(sW + w * BB, &p.tmW, wfull + w, w * BK, BN * sn);
    }
    PDL_WAIT();
    if (w == 0) { PDL_TRIGGER(); }
    if (any && u0 >= U) {   // a ring without a unit still owes its second weight chunk
      mbar_expect(wfull + w + 3, BB);
      tma_load_2d(sW + (w + 3) * BB, &p.tmW, wfull + w + 3, (w + 3) * BK, BN * sn);
    }
    uint64_t* xf = xfull + NS * w;
    uint64_t* xe = xempty + NS * w;
    uint8_t* xs = sX + NS * w * XB;
    uint32_t use0 = 0;   // uses of each slot before this round
    for (int u = u0; u < U; u += ring, use0 += UPV) {
      const int r0 = 64 * u;   // (rows of the box past the last row are zero-filled by the TMA and never stored)
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch) {
        const int sl = ch % NS;
        const uint32_t n = use0 + (uint32_t)(ch / NS);
        if (ch == 2 && u == u0) {   // the second weight chunk, behind the first two input boxes
          mbar_expect(wfull + w + 3, BB);
          tma_load_2d(sW + (w + 3) * BB, &p.tmW, wfull + w + 3, (w + 3) * BK, BN * sn);
        }
        if (n > 0u) { mbar_wait(xe + sl, (n - 1u) & 1u); }
        mbar_expect(xf + sl, XB);
        tma_load_2d(xs + sl * XB, &p.tmO, xf + sl, ch * BK, r0);
      }
    }
    return;
  }

  setmaxnreg_inc<160>();
  if (sj + wg * per >= U) return;   // no unit for this warpgroup (then none for the higher ones either)
  const uint32_t sX_u = smem_u32(sX) + (uint32_t)(wg * NS * XB), sW_u = smem_u32(sW);
  uint64_t* xf = xfull + NS * wg;
  uint64_t* xe = xempty + NS * wg;
  uint32_t use0 = 0;
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  const uint32_t hsH2 = HACC8 ? up_pack_h2(0.5f * p.scIn, 0.5f * p.scIn) : 0u;
  const uint32_t vscH2 = HACC8 ? up_pack_h2(p.scIn * p.scOut, p.scIn * p.scOut) : 0u;
  uint32_t ovfBits = 0u;
  auto sv = [&](float x, float v) -> float { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs)); const float xc = x * cc; return fmaf(th, xc, xc) * v; };
  const int myBar = 1 + wg;
  const bool rel = (wiw == 0 && lane == 0);
  if (wg != 0) pp_bar_sync(myBar, 256);
  for (int ub = sj; ub + wg * per < U; ub += ring, use0 += UPV) {   // ub: warpgroup 0's unit of this round
    // Warpgroups 0..na-1 have a unit in this round (na < 3 only in the last one); the ring closes over those.
    const int na = 1 + (ub + per < U ? 1 : 0) + (ub + 2 * per < U ? 1 : 0);
    const bool pp = na > 1, lastWg = (wg + 1 == na);
    const bool hasNext = (ub + wg * per + ring) < U;   // this warpgroup has another round
    const bool next0 = (ub + ring) < U;                // warpgroup 0 has
    const int nxtBar = 1 + (lastWg ? 0 : wg + 1);
    const int m0 = 64 * (ub + wg * per - wg), n0 = BN * sn;   // (the epilogue's row base: m0 + 64 * wg = this unit's first row)
    float acc[HACC8 ? 1 : 96];
    uint32_t accH[HACC8 ? 48 : 1];
    auto runChunk = [&](auto tag) {
      constexpr int CH = decltype(tag)::value, SL = CH % NS;
      mbar_wait(wfull + CH, 0);
      mbar_wait(xf + SL, (use0 + (uint32_t)(CH / NS)) & 1u);
      const uint64_t da = desc_sw128(sX_u + (uint32_t)(SL * XB)), db = desc_sw128(sW_u + (uint32_t)(CH * BB));
      wgmma_fence();
      if constexpr (HACC8) {
        if constexpr (CH == 0) { wgmma_ss_n192k32_e4m3_h<0>(accH, da, db); }
        else                   { wgmma_ss_n192k32_e4m3_h<1>(accH, da, db); }
        wgmma_ss_n192k32_e4m3_h<1>(accH, da + 2ull, db + 2ull);
        wgmma_ss_n192k32_e4m3_h<1>(accH, da + 4ull, db + 4ull);
        wgmma_ss_n192k32_e4m3_h<1>(accH, da + 6ull, db + 6ull);
      } else {
        if constexpr (CH == 0) { wgmma_ss_n192k32_e4m3<0>(acc, da, db); }
        else                   { wgmma_ss_n192k32_e4m3<1>(acc, da, db); }
        wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
        wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
        wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
      }
      wgmma_commit();
    };
    // Pair 0 (ch 0, 1)
    runChunk(std::integral_constant<int, 0>{});
    runChunk(std::integral_constant<int, 1>{});
    wgmma_wait1();
    if (rel) mbar_arrive(xe + 0);
    if (pp) pp_bar_arrive(nxtBar, 256);
    wgmma_wait0();
    if (rel) mbar_arrive(xe + 1);
    if (pp) pp_bar_sync(myBar, 256);
    // Pair 1 (ch 2, 3)
    runChunk(std::integral_constant<int, 2>{});
    runChunk(std::integral_constant<int, 3>{});
    wgmma_wait1();
    if (rel) mbar_arrive(xe + 0);
    if (pp) pp_bar_arrive(nxtBar, 256);
    wgmma_wait0();
    if (rel) mbar_arrive(xe + 1);
    if (pp) pp_bar_sync(myBar, 256);
    // Pair 2 (ch 4, 5), stores under the other warpgroups' products. The last warpgroup of the round hands the turn back to
    // warpgroup 0 only if that one has another round; a warpgroup waits for its turn only if it has another round itself.
    runChunk(std::integral_constant<int, 4>{});
    runChunk(std::integral_constant<int, 5>{});
    wgmma_wait1();
    if (rel) mbar_arrive(xe + 0);
    if (!lastWg || next0) pp_bar_arrive(nxtBar, 256);
    wgmma_wait0();
    if (rel) mbar_arrive(xe + 1);
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
    if constexpr (HACC8) {
      if (__builtin_expect((p.forceInf & 0x10u) != 0u && blockIdx.x == 0 && ub == sj && tid == 0, 0)) {
        accH[0] = 0x7c000000u;
      }
      if (r0 < p.T) {
#pragma unroll
        for (int j = 0; j < 48; j += 2) ovfBits |= up_exp_carry2(accH[j]);
      }
      if (r1 < p.T) {
#pragma unroll
        for (int j = 1; j < 48; j += 2) ovfBits |= up_exp_carry2(accH[j]);
      }
      auto storeRowH = [&](int row, int o) {
        if (row >= p.T) return;
        uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
        uint16_t p0 = up_sv_e4m3x2_h2(accH[0+o],  accH[2+o],  hsH2, vscH2);
        uint16_t p1 = up_sv_e4m3x2_h2(accH[4+o],  accH[6+o],  hsH2, vscH2);
        uint16_t p2 = up_sv_e4m3x2_h2(accH[8+o],  accH[10+o], hsH2, vscH2);
        uint16_t p3 = up_sv_e4m3x2_h2(accH[12+o], accH[14+o], hsH2, vscH2);
        uint16_t q0 = up_sv_e4m3x2_h2(accH[16+o], accH[18+o], hsH2, vscH2);
        uint16_t q1 = up_sv_e4m3x2_h2(accH[20+o], accH[22+o], hsH2, vscH2);
        uint16_t q2 = up_sv_e4m3x2_h2(accH[24+o], accH[26+o], hsH2, vscH2);
        uint16_t q3 = up_sv_e4m3x2_h2(accH[28+o], accH[30+o], hsH2, vscH2);
        *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
            (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
            (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
        uint16_t t0 = up_sv_e4m3x2_h2(accH[32+o], accH[34+o], hsH2, vscH2);
        uint16_t t1 = up_sv_e4m3x2_h2(accH[36+o], accH[38+o], hsH2, vscH2);
        uint16_t t2 = up_sv_e4m3x2_h2(accH[40+o], accH[42+o], hsH2, vscH2);
        uint16_t t3 = up_sv_e4m3x2_h2(accH[44+o], accH[46+o], hsH2, vscH2);
        *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
            (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
      };
      storeRowH(r0, 0);
      storeRowH(r1, 1);
    } else {
      auto storeRow = [&](int row, int o) {
        if (row >= p.T) return;
        uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
        uint16_t p0 = pack_e4m3x2(sv(acc[0+o],  acc[4+o]),  sv(acc[0+o+1],  acc[4+o+1]));
        uint16_t p1 = pack_e4m3x2(sv(acc[8+o],  acc[12+o]), sv(acc[8+o+1],  acc[12+o+1]));
        uint16_t p2 = pack_e4m3x2(sv(acc[16+o], acc[20+o]), sv(acc[16+o+1], acc[20+o+1]));
        uint16_t p3 = pack_e4m3x2(sv(acc[24+o], acc[28+o]), sv(acc[24+o+1], acc[28+o+1]));
        uint16_t q0 = pack_e4m3x2(sv(acc[32+o], acc[36+o]), sv(acc[32+o+1], acc[36+o+1]));
        uint16_t q1 = pack_e4m3x2(sv(acc[40+o], acc[44+o]), sv(acc[40+o+1], acc[44+o+1]));
        uint16_t q2 = pack_e4m3x2(sv(acc[48+o], acc[52+o]), sv(acc[48+o+1], acc[52+o+1]));
        uint16_t q3 = pack_e4m3x2(sv(acc[56+o], acc[60+o]), sv(acc[56+o+1], acc[60+o+1]));
        *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
            (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
            (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
        uint16_t t0 = pack_e4m3x2(sv(acc[64+o], acc[68+o]), sv(acc[64+o+1], acc[68+o+1]));
        uint16_t t1 = pack_e4m3x2(sv(acc[72+o], acc[76+o]), sv(acc[72+o+1], acc[76+o+1]));
        uint16_t t2 = pack_e4m3x2(sv(acc[80+o], acc[84+o]), sv(acc[80+o+1], acc[84+o+1]));
        uint16_t t3 = pack_e4m3x2(sv(acc[88+o], acc[92+o]), sv(acc[88+o+1], acc[92+o+1]));
        *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
            (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
      };
      storeRow(r0, 0);
      storeRow(r1, 2);
    }
    if (hasNext) pp_bar_sync(myBar, 256);
  }
  if constexpr (HACC8) {
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
      if (p.pvDiag) atomicOr(p.pvDiag, 0x10u);
    }
  }
#endif
}

// Persistent 4-stage 192x192 FP8 ZeroY SwiGLU (512 thr, setmaxnreg 32/160, REG:128 BAR:1 STACK:0, PERM64+32 STG.128+64, MT_INNER).
template <int KFIX = 0, bool PP = false>
__global__ void __launch_bounds__(512, 1)
upSwigluE8ZeroYPersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 128, ST = 4;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, nch = KFIX > 0 ? (KFIX >> 7) : (p.K >> 7);
  const int mTiles = p.mTiles, count = p.numTiles;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 3); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    setmaxnreg_dec<32>();
    if (tid != 384) return;
    const int tile0 = (int)blockIdx.x;
    if (tile0 < count) {
      const int n0 = BN * (tile0 / mTiles);
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) {
          mbar_expect(full + s, SB);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
        }
      }
    }
    PDL_WAIT(); PDL_TRIGGER();
    uint32_t u = 0;
    for (int tile = tile0; tile < count; tile += (int)gridDim.x) {
      const int m0 = BM * (tile % mTiles), n0 = BN * (tile / mTiles);
      if (tile == tile0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
          if (s < nch) { tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0); ++u; }
        }
        for (int ch = ST; ch < nch; ++ch, ++u) {
          const int s = (int)(u & 3u);
          mbar_wait(empty + s, ((u >> 2) - 1u) & 1u);
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      } else {
        for (int ch = 0; ch < nch; ++ch, ++u) {
          const int s = (int)(u & 3u);
          if (u >= 4u) { mbar_wait(empty + s, ((u >> 2) - 1u) & 1u); }
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<160>();
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  auto sv = [&](float x, float v) -> float { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs)); const float xc = x * cc; return fmaf(th, xc, xc) * v; };
  uint32_t u = 0;
  if constexpr (PP && KFIX == 768) {
    if ((int)blockIdx.x >= count) return;
    const int myBar = 1 + wg, nxtBar = 1 + (wg == 2 ? 0 : wg + 1);
    if (wg != 0) pp_bar_sync(myBar, 256);
    for (int tile = (int)blockIdx.x; tile < count; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < count;
      const int m0 = BM * (tile % mTiles), n0 = BN * (tile / mTiles);
      float acc[96];
      auto runChunk = [&](int sd) {
        const int s = (int)(u & 3u);
        mbar_wait(full + s, (u >> 2) & 1u);
        const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB));
        wgmma_fence();
        if (sd == 0) wgmma_ss_n192k32_e4m3<0>(acc, da, db);
        else         wgmma_ss_n192k32_e4m3<1>(acc, da, db);
        wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
        wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
        wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
        wgmma_commit();
        ++u;
      };
      // Pair 0 (ch 0, 1)
      runChunk(0);
      runChunk(1);
      wgmma_wait1();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 2u) & 3u));
      pp_bar_arrive(nxtBar, 256);
      wgmma_wait0();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 1u) & 3u));
      pp_bar_sync(myBar, 256);
      // Pair 1 (ch 2, 3)
      runChunk(1);
      runChunk(1);
      wgmma_wait1();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 2u) & 3u));
      pp_bar_arrive(nxtBar, 256);
      wgmma_wait0();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 1u) & 3u));
      pp_bar_sync(myBar, 256);
      // Pair 2 (ch 4, 5) + overlap storeRow (48 tanhs/thr) with other WGs' WGMMA
      runChunk(1);
      runChunk(1);
      wgmma_wait1();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 2u) & 3u));
      if (wg < 2 || hasNext) pp_bar_arrive(nxtBar, 256);
      wgmma_wait0();
      if (wiw == 0 && lane == 0) mbar_arrive(empty + ((u - 1u) & 3u));
      const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
      auto storeRow = [&](int row, int o) {
        if (row >= p.T) return;
        uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
        uint16_t p0 = pack_e4m3x2(sv(acc[0+o],  acc[4+o]),  sv(acc[0+o+1],  acc[4+o+1]));
        uint16_t p1 = pack_e4m3x2(sv(acc[8+o],  acc[12+o]), sv(acc[8+o+1],  acc[12+o+1]));
        uint16_t p2 = pack_e4m3x2(sv(acc[16+o], acc[20+o]), sv(acc[16+o+1], acc[20+o+1]));
        uint16_t p3 = pack_e4m3x2(sv(acc[24+o], acc[28+o]), sv(acc[24+o+1], acc[28+o+1]));
        uint16_t q0 = pack_e4m3x2(sv(acc[32+o], acc[36+o]), sv(acc[32+o+1], acc[36+o+1]));
        uint16_t q1 = pack_e4m3x2(sv(acc[40+o], acc[44+o]), sv(acc[40+o+1], acc[44+o+1]));
        uint16_t q2 = pack_e4m3x2(sv(acc[48+o], acc[52+o]), sv(acc[48+o+1], acc[52+o+1]));
        uint16_t q3 = pack_e4m3x2(sv(acc[56+o], acc[60+o]), sv(acc[56+o+1], acc[60+o+1]));
        *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
            (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
            (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
        uint16_t t0 = pack_e4m3x2(sv(acc[64+o], acc[68+o]), sv(acc[64+o+1], acc[68+o+1]));
        uint16_t t1 = pack_e4m3x2(sv(acc[72+o], acc[76+o]), sv(acc[72+o+1], acc[76+o+1]));
        uint16_t t2 = pack_e4m3x2(sv(acc[80+o], acc[84+o]), sv(acc[80+o+1], acc[84+o+1]));
        uint16_t t3 = pack_e4m3x2(sv(acc[88+o], acc[92+o]), sv(acc[88+o+1], acc[92+o+1]));
        *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
            (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
      };
      storeRow(r0, 0);
      storeRow(r1, 2);
      if (hasNext) pp_bar_sync(myBar, 256);
    }
    return;
  }
  for (int tile = (int)blockIdx.x; tile < count; tile += (int)gridDim.x) {
    const int m0 = BM * (tile % mTiles), n0 = BN * (tile / mTiles);
    float acc[96];
    {
      const int s0 = (int)(u & 3u);
      mbar_wait(full + s0, (u >> 2) & 1u);
      const uint64_t da = desc_sw128(sA_u + (uint32_t)(s0 * AB)), db = desc_sw128(sB_u + (uint32_t)(s0 * BB));
      wgmma_fence();
      wgmma_ss_n192k32_e4m3<0>(acc, da,        db);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
      wgmma_commit();
      ++u;
    }
    auto stepP = [&](int ch) {
      const int s = (int)(u & 3u), prev = (int)((u - 1u) & 3u);
      mbar_wait(full + s, (u >> 2) & 1u);
      const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB));
      wgmma_fence();
      wgmma_ss_n192k32_e4m3<1>(acc, da,        db);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 2ull, db + 2ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 4ull, db + 4ull);
      wgmma_ss_n192k32_e4m3<1>(acc, da + 6ull, db + 6ull);
      wgmma_commit();
      wgmma_wait1();
      if (wiw == 0 && lane == 0) { mbar_arrive(empty + prev); }
      ++u;
    };
    if constexpr (KFIX > 0) {
#pragma unroll
      for (int ch = 1; ch < (KFIX >> 7); ++ch) { stepP(ch); }
    } else {
      for (int ch = 1; ch < nch; ++ch) { stepP(ch); }
    }
    wgmma_wait0();
    if (wiw == 0 && lane == 0) { mbar_arrive(empty + ((u - 1u) & 3u)); }
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
    auto storeRow = [&](int row, int o) {
      if (row >= p.T) return;
      uint8_t* dst = p.out8 + (size_t)row * p.Hd + outN0;
      uint16_t p0 = pack_e4m3x2(sv(acc[0+o],  acc[4+o]),  sv(acc[0+o+1],  acc[4+o+1]));
      uint16_t p1 = pack_e4m3x2(sv(acc[8+o],  acc[12+o]), sv(acc[8+o+1],  acc[12+o+1]));
      uint16_t p2 = pack_e4m3x2(sv(acc[16+o], acc[20+o]), sv(acc[16+o+1], acc[20+o+1]));
      uint16_t p3 = pack_e4m3x2(sv(acc[24+o], acc[28+o]), sv(acc[24+o+1], acc[28+o+1]));
      uint16_t q0 = pack_e4m3x2(sv(acc[32+o], acc[36+o]), sv(acc[32+o+1], acc[36+o+1]));
      uint16_t q1 = pack_e4m3x2(sv(acc[40+o], acc[44+o]), sv(acc[40+o+1], acc[44+o+1]));
      uint16_t q2 = pack_e4m3x2(sv(acc[48+o], acc[52+o]), sv(acc[48+o+1], acc[52+o+1]));
      uint16_t q3 = pack_e4m3x2(sv(acc[56+o], acc[60+o]), sv(acc[56+o+1], acc[60+o+1]));
      *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
          (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
          (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      uint16_t t0 = pack_e4m3x2(sv(acc[64+o], acc[68+o]), sv(acc[64+o+1], acc[68+o+1]));
      uint16_t t1 = pack_e4m3x2(sv(acc[72+o], acc[76+o]), sv(acc[72+o+1], acc[76+o+1]));
      uint16_t t2 = pack_e4m3x2(sv(acc[80+o], acc[84+o]), sv(acc[80+o+1], acc[84+o+1]));
      uint16_t t3 = pack_e4m3x2(sv(acc[88+o], acc[92+o]), sv(acc[88+o+1], acc[92+o+1]));
      *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
          (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
    };
    storeRow(r0, 0);
    storeRow(r1, 2);
  }
#endif
}

// Non-persistent 2-consumer-WG 100% FP16 SwiGLU (BM=128, BN=128, BK=64, ST=3, CTA_SM=2 -> 264 CTAs = exact 2*132 SMs at 261 tok).
template <int BN, int ST>
__global__ void __launch_bounds__(256, 2)
upSwigluF16_2WgK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  PDL_TRIGGER();
  constexpr int BM = 128, BK = 64, HALF = BN / 2;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = p.K >> 6;
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, n0 = nt * BN, c0 = nt * HALF;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  float acc[BN / 2];

  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n128k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_ss_n128k16_f16<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, full + prev, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait0();
  __syncthreads();

  uint8_t* sO = sm + wg * (64 * HALF * 2);
  const int rBase = wiw * 16 + g;
  constexpr int NG32 = HALF / 32;
  auto swz128 = [](int r, int colHalf) -> int { return r * 128 + ((colHalf * 2) ^ ((r & 7) << 4)); };
  if (p.fast16) {
    // f16x2 tanh SwiGLU (2x MUFU throughput) + 4x stmatrix.m8n8.x4 (4x fewer SMEM stores vs 16 scalar STS.32)
    auto sv2 = [](float x0, float x1, float v0, float v1) -> uint32_t {
      uint32_t h2 = pack_f16x2(0.5f * x0, 0.5f * x1), th, sl, r2;
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(pack_f16x2(v0, v1)));
      return r2;
    };
    const uint32_t sO_u = smem_u32(sO);
    const int sr = wiw * 16 + (lane & 15), scOff = (lane >> 4) << 3;
#pragma unroll
    for (int gg = 0; gg < NG32; ++gg) {
      const int b = gg * 32, v = b + 16;
      stsm_x4(sO_u + (uint32_t)swz128(sr, gg * 32 + scOff),
              sv2(acc[b+0], acc[b+1], acc[v+0], acc[v+1]),
              sv2(acc[b+2], acc[b+3], acc[v+2], acc[v+3]),
              sv2(acc[b+4], acc[b+5], acc[v+4], acc[v+5]),
              sv2(acc[b+6], acc[b+7], acc[v+6], acc[v+7]));
      stsm_x4(sO_u + (uint32_t)swz128(sr, gg * 32 + 16 + scOff),
              sv2(acc[b+8],  acc[b+9],  acc[v+8],  acc[v+9]),
              sv2(acc[b+10], acc[b+11], acc[v+10], acc[v+11]),
              sv2(acc[b+12], acc[b+13], acc[v+12], acc[v+13]),
              sv2(acc[b+14], acc[b+15], acc[v+14], acc[v+15]));
    }
  } else {
  // (UPSW_OPT: silu(x) v = (h + h tanh(h)) v, h = x / 2 - three ALU operations an output, not four)
  auto sv16 = [](float x, float v) { if constexpr (UPSW_OPT) { const float h = 0.5f * x; return fmaf(h, tanhf_(h), h) * v; } else { return silu_(x) * v; } };
#pragma unroll
  for (int gg = 0; gg < NG32; ++gg) {
    const int b = gg * 32, v = b + 16;
    const int col0 = gg * 32 + tig * 2;
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 0))  = pack_f16x2(sv16(acc[b+0], acc[v+0]),   sv16(acc[b+1], acc[v+1]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 8))  = pack_f16x2(sv16(acc[b+4], acc[v+4]),   sv16(acc[b+5], acc[v+5]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 16)) = pack_f16x2(sv16(acc[b+8], acc[v+8]),   sv16(acc[b+9], acc[v+9]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 24)) = pack_f16x2(sv16(acc[b+12], acc[v+12]), sv16(acc[b+13], acc[v+13]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 0))  = pack_f16x2(sv16(acc[b+2], acc[v+2]),   sv16(acc[b+3], acc[v+3]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 8))  = pack_f16x2(sv16(acc[b+6], acc[v+6]),   sv16(acc[b+7], acc[v+7]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 16)) = pack_f16x2(sv16(acc[b+10], acc[v+10]), sv16(acc[b+11], acc[v+11]));
    *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 24)) = pack_f16x2(sv16(acc[b+14], acc[v+14]), sv16(acc[b+15], acc[v+15]));
  }
  }
  fence_proxy_async();
  named_bar_sync(1 + wg, 128);
  if (wiw == 0 && lane == 0) {
    tma_store_2d(&p.tmO, sO, c0, m0 + wg * 64);
    tma_commit();
    tma_wait_all();
  }
#endif
}

// Wide-N 2-consumer-WG 100% FP16 SwiGLU (BM=128, BN=256, BK=64, ST=4, CTA_SM=1, 192 KB SMEM):
// doubles WGMMA width (m64n256k16 -> 2x fewer WGMMA issues and 2x less activation traffic), fills 1 exact wave (132 CTAs)
// at 261-tok (252 CTAs at 522-tok), and writes outputs via 4-shuffle register-to-global STG.128 (zero output SMEM / TMA store).
template <int ST, int KFIX = 0, bool FAST16 = true, bool PERM32 = false, bool HACC = false, int PRE_W = ST>
__global__ void __launch_bounds__(256, 1)
upSwigluF16_2Wg256K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, n0 = nt * BN, c0 = nt * HALF;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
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
  float acc[128];
  uint32_t accH[64];

  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_ss_n256k16_f16h<SD>(accH, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    } else {
      wgmma_ss_n256k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n256k16_f16<1>(acc,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
      wgmma_ss_n256k16_f16<1>(acc,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
      wgmma_ss_n256k16_f16<1>(acc,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    }
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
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
  wgmma_wait0();

  half* out = reinterpret_cast<half*>(p.out8);
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  if constexpr (HACC && FAST16 && PERM32) {
    auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
      uint32_t h2, th, sl, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
      return r2;
    };
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.T) {
        half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16, v = b + 8;
          const uint32_t w0 = swH(accH[b+o+0], accH[v+o+0]);
          const uint32_t w1 = swH(accH[b+o+2], accH[v+o+2]);
          const uint32_t w2 = swH(accH[b+o+4], accH[v+o+4]);
          const uint32_t w3 = swH(accH[b+o+6], accH[v+o+6]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
    return;
  }
  auto storeRows = [&](auto pairFn) {
    if constexpr (PERM32) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.T) {
          half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) {
            const int b = gg * 32, v = b + 16;
            const uint32_t w0 = pairFn(acc[b+o+0],  acc[b+o+1],  acc[v+o+0],  acc[v+o+1]);
            const uint32_t w1 = pairFn(acc[b+o+4],  acc[b+o+5],  acc[v+o+4],  acc[v+o+5]);
            const uint32_t w2 = pairFn(acc[b+o+8],  acc[b+o+9],  acc[v+o+8],  acc[v+o+9]);
            const uint32_t w3 = pairFn(acc[b+o+12], acc[b+o+13], acc[v+o+12], acc[v+o+13]);
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
          }
        }
      }
    } else {
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int b = gg * 32, v = b + 16;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 2 : 0;
          const uint32_t w0 = pairFn(acc[b+o+0],  acc[b+o+1],  acc[v+o+0],  acc[v+o+1]);
          const uint32_t w1 = pairFn(acc[b+o+4],  acc[b+o+5],  acc[v+o+4],  acc[v+o+5]);
          const uint32_t w2 = pairFn(acc[b+o+8],  acc[b+o+9],  acc[v+o+8],  acc[v+o+9]);
          const uint32_t w3 = pairFn(acc[b+o+12], acc[b+o+13], acc[v+o+12], acc[v+o+13]);
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
          const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
          const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
          if (row < p.T) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(out + (size_t)row * p.Hd + c0 + gg * 32 + tig * 8) = out4;
          }
        }
      }
    }
  };
  if constexpr (FAST16) {
    storeRows([](float x0, float x1, float v0, float v1) -> uint32_t {
      uint32_t h2 = pack_f16x2(0.5f * x0, 0.5f * x1), th, sl, r2;
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(pack_f16x2(v0, v1)));
      return r2;
    });
  } else {
    storeRows([](float x0, float x1, float v0, float v1) -> uint32_t {
      auto sv16 = [](float x, float v) { if constexpr (UPSW_OPT) { const float h = 0.5f * x; return fmaf(h, tanhf_(h), h) * v; } else { return silu_(x) * v; } };
      return pack_f16x2(sv16(x0, v0), sv16(x1, v1));
    });
  }
#endif
}

// 128-CTA SM-fill 128x192 (HALF=96) FP16 SwiGLU with HACC + PERM32 + PRE_W=1 (L=200: 8x16=128 CTAs vs 96, 160 KiB <= 164 KiB carveout).
template <int ST, int KFIX = 0, int PRE_W = 1>
__global__ void __launch_bounds__(256, 1)
upSwigluF16_2Wg192K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 192, BK = 64, HALF = 96;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, c0 = nt * HALF, n0 = nt * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int pre = nch < ST ? nch : ST;
  const int preW = PRE_W < pre ? PRE_W : pre;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    if (preW > 0) tma_load_2d(sA + 0 * AB, &p.tmX, full + 0, 0 * BK, m0);
#pragma unroll
    for (int s = 1; s < preW; ++s) tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
#pragma unroll
    for (int s = preW; s < pre; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
      tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  uint32_t accH[48];
  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n192k16_f16h<SD>(accH, desc_sw128(a0),            desc_sw128(b0));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 2ull),  (desc_sw128(b0) + 2ull));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 4ull),  (desc_sw128(b0) + 4ull));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 6ull),  (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, full + prev, nxtCh * BK, n0);
        tma_load_2d(sB + prev * BB + 96 * BK * 2, &p.tmW, full + prev, nxtCh * BK, n0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait0();

  half* out = reinterpret_cast<half*>(p.out8);
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.T) {
      half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 3; ++gg) {
        const int b = gg * 16, v = b + 8;
        const uint32_t w0 = swH(accH[b+o+0], accH[v+o+0]);
        const uint32_t w1 = swH(accH[b+o+2], accH[v+o+2]);
        const uint32_t w2 = swH(accH[b+o+4], accH[v+o+4]);
        const uint32_t w3 = swH(accH[b+o+6], accH[v+o+6]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}


// 3-WG 192x192 (HALF=96) FP16 SwiGLU with HACC + PERM32 + PRE_W=1 (ChatGPT #46: 2 waves vs 3 at L=600, 4 vs 5 at L=1200; 192 KiB <= 196 KiB).
template <int ST, int KFIX = 0, int PRE_W = 1>
__global__ void __launch_bounds__(384, 1)
upSwigluF16_3Wg192K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 64, HALF = 96;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, c0 = nt * HALF, n0 = nt * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int pre = nch < ST ? nch : ST;
  const int preW = PRE_W < pre ? PRE_W : pre;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
    }
#pragma unroll
    for (int s = preW; s < pre; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
      tma_load_2d(sA + s * AB, &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  uint32_t accH[48];
  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n192k16_f16h<SD>(accH, desc_sw128(a0),            desc_sw128(b0));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 2ull),  (desc_sw128(b0) + 2ull));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 4ull),  (desc_sw128(b0) + 4ull));
    wgmma_ss_n192k16_f16h<1>(accH,  (desc_sw128(a0) + 6ull),  (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sA + prev * AB + 96 * BK * 2, &p.tmX, full + prev, nxtCh * BK, m0 + 96);
        tma_load_2d(sB + prev * BB, &p.tmW, full + prev, nxtCh * BK, n0);
        tma_load_2d(sB + prev * BB + 96 * BK * 2, &p.tmW, full + prev, nxtCh * BK, n0 + 96);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait0();

  half* out = reinterpret_cast<half*>(p.out8);
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.T) {
      half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 3; ++gg) {
        const int b = gg * 16, v = b + 8;
        const uint32_t w0 = swH(accH[b+o+0], accH[v+o+0]);
        const uint32_t w1 = swH(accH[b+o+2], accH[v+o+2]);
        const uint32_t w2 = swH(accH[b+o+4], accH[v+o+4]);
        const uint32_t w3 = swH(accH[b+o+6], accH[v+o+6]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// 3-WG 192x256 (HALF=128) FP16 SwiGLU with HACC + PERM32 + PRE_W=1 (Fable 1-wave at L=400: 11x12=132 CTAs vs 192 CTAs / 2 waves).
template <int ST, int KFIX = 0, int PRE_W = 1>
__global__ void __launch_bounds__(384, 1)
upSwigluF16_3Wg192x256K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, c0 = nt * HALF, n0 = nt * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int pre = nch < ST ? nch : ST;
  const int preW = PRE_W < pre ? PRE_W : pre;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
    }
#pragma unroll
    for (int s = preW; s < pre; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
      tma_load_2d(sA + s * AB,                &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, s * BK, m0 + 96);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  uint32_t accH[64];
  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n256k16_f16h<SD>(accH, desc_sw128(a0),           desc_sw128(b0));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB,                &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sA + prev * AB + 96 * BK * 2,  &p.tmX, full + prev, nxtCh * BK, m0 + 96);
        tma_load_2d(sB + prev * BB,                &p.tmW, full + prev, nxtCh * BK, n0);
        tma_load_2d(sB + prev * BB + 128 * BK * 2, &p.tmW, full + prev, nxtCh * BK, n0 + 128);
      }
    }
  };
  if constexpr (KFIX > 0) {
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) stepCh(ch);
  } else {
    for (int ch = 1; ch < nch; ++ch) stepCh(ch);
  }
  wgmma_wait0();

  half* out = reinterpret_cast<half*>(p.out8);
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.T) {
      half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int b = gg * 16, v = b + 8;
        const uint32_t w0 = swH(accH[b+o+0], accH[v+o+0]);
        const uint32_t w1 = swH(accH[b+o+2], accH[v+o+2]);
        const uint32_t w2 = swH(accH[b+o+4], accH[v+o+4]);
        const uint32_t w3 = swH(accH[b+o+6], accH[v+o+6]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

template <int ST, int KFIX, int PRE_W = 1>
__global__ void __launch_bounds__(384, 1)
upSwigluF16_3Wg192x256FinK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int mt = (int)blockIdx.x, nt = (int)blockIdx.y;
  const int m0 = mt * BM, c0 = nt * HALF, n0 = nt * BN;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int pre = nch < ST ? nch : ST;
  const int preW = PRE_W < pre ? PRE_W : pre;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < preW; ++s) {
      tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
    }
#pragma unroll
    for (int s = preW; s < pre; ++s) {
      mbar_expect(full + s, SB);
      tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
      tma_load_2d(sA + s * AB,                &p.tmX, full + s, s * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, s * BK, m0 + 96);
    }
  }

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  uint32_t accH[64];
  auto issue = [&](int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    wgmma_fence();
    wgmma_ss_n256k16_f16h<SD>(accH, desc_sw128(a0),           desc_sw128(b0));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 2ull), (desc_sw128(b0) + 2ull));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 4ull), (desc_sw128(b0) + 4ull));
    wgmma_ss_n256k16_f16h<1>(accH,  (desc_sw128(a0) + 6ull), (desc_sw128(b0) + 6ull));
    wgmma_commit();
  };
  mbar_wait(full + 0, 0);
  issue(0, std::integral_constant<int, 0>{});
  auto stepCh = [&](int ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST, nxtCh = ch - 1 + ST;
    mbar_wait(full + cur, (ch / ST) & 1);
    issue(cur, std::integral_constant<int, 1>{});
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(full + prev, SB);
        tma_load_2d(sA + prev * AB,                &p.tmX, full + prev, nxtCh * BK, m0);
        tma_load_2d(sA + prev * AB + 96 * BK * 2,  &p.tmX, full + prev, nxtCh * BK, m0 + 96);
        tma_load_2d(sB + prev * BB,                &p.tmW, full + prev, nxtCh * BK, n0);
        tma_load_2d(sB + prev * BB + 128 * BK * 2, &p.tmW, full + prev, nxtCh * BK, n0 + 128);
      }
    }
  };
  // (claude #1070, ChatGPT's form: the last three panels need no refill, so their products run in two column slices, N1 then N2, and the
  //  N1 columns are stored while the N2 products run. Same products in the same order for every column: byte-identical.)
  static_assert(ST == 4 && (KFIX >> 6) == 12, "last three panels resident");
  constexpr int N1 = 128, N2 = 128;
#pragma unroll 4
  for (int ch = 1; ch < 9; ++ch) stepCh(ch);
  wgmma_wait0();
  uint32_t s1[N1 / 4], s2[N2 / 4];
#pragma unroll
  for (int i = 0; i < N1 / 4; ++i) asm volatile("mov.b32 %0, %1;\n" : "=r"(s1[i]) : "r"(accH[i]));
#pragma unroll
  for (int i = 0; i < N2 / 4; ++i) asm volatile("mov.b32 %0, %1;\n" : "=r"(s2[i]) : "r"(accH[N1 / 4 + i]));
  auto slice = [&](int s, auto second) {
    const uint64_t dA = desc_sw128(sA_u + (uint32_t)(s * AB)), dB = desc_sw128(sB_u + (uint32_t)(s * BB));
    wgmma_fence();
#pragma unroll
    for (int q = 0; q < 8; q += 2) {
      if constexpr (decltype(second)::value) wgmma_f16h_part128(s2, dA + (uint64_t)q, dB + (uint64_t)(N1 * 8 + q));
      else                                   wgmma_f16h_part128(s1, dA + (uint64_t)q, dB + (uint64_t)q);
    }
    wgmma_commit();
  };
#pragma unroll
  for (int ch = 9; ch < 12; ++ch) { mbar_wait(full + (ch & 3), (ch >> 2) & 1); slice(ch & 3, std::false_type{}); }
#pragma unroll
  for (int ch = 9; ch < 12; ++ch) slice(ch & 3, std::true_type{});
  asm volatile("wgmma.wait_group.sync.aligned 3;\n" ::: "memory");

  half* out = reinterpret_cast<half*>(p.out8);
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.T) {
      half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < 2; ++gg) {
        const int b = gg * 16, v = b + 8;
        const uint32_t w0 = swH(s1[b+o+0], s1[v+o+0]);
        const uint32_t w1 = swH(s1[b+o+2], s1[v+o+2]);
        const uint32_t w2 = swH(s1[b+o+4], s1[v+o+4]);
        const uint32_t w3 = swH(s1[b+o+6], s1[v+o+6]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
  wgmma_wait0();
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 1 : 0;
    if (row < p.T) {
      half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
      for (int gg = 2; gg < 4; ++gg) {
        const int b = gg * 16, v = b + 8;
        const uint32_t w0 = swH(s2[b-N1/4+o+0], s2[v-N1/4+o+0]);
        const uint32_t w1 = swH(s2[b-N1/4+o+2], s2[v-N1/4+o+2]);
        const uint32_t w2 = swH(s2[b-N1/4+o+4], s2[v-N1/4+o+4]);
        const uint32_t w3 = swH(s2[b-N1/4+o+6], s2[v-N1/4+o+6]);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
      }
    }
  }
#endif
}

// Persistent warp-specialized 3-math-WG + 1-TMA-WG FP16 192x192 SwiGLU (512 thr, HACC accH[48] <=90 regs -> no setmaxnreg, ST=4 = 192.125 KiB).
template <int ST, int KFIX = 768>
__global__ void __launch_bounds__(512, 1)
upSwigluF16_192WsPersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 192, BK = 64, HALF = 96;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const DTrim16 xt((uint32_t)p.K >> 16);         // (#1131: p.K is free where KFIX > 0)
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int totalTiles = p.numTiles;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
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
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          mbar_expect(full + 0, SB);
          tma_load_2d(sB,               &p.tmW, full + 0, 0, n0);
          tma_load_2d(sB + 96 * BK * 2, &p.tmW, full + 0, 0, n0 + 96);
          PDL_WAIT();
          PDL_TRIGGER();
          tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
          tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
          ++u;
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            mbar_expect(full + s, SB);
            tma_load_2d(sB + s * BB,               &p.tmW, full + s, s * BK, n0);
            tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, full + s, s * BK, n0 + 96);
            tma_load_2d(sA + s * AB,               &p.tmX, full + s, s * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, full + s, s * BK, m0 + 96);
            ++u;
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

  if ((int)blockIdx.x >= totalTiles) return;
  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  half* out = reinterpret_cast<half*>(p.out8);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  if (cw != 0) pp_bar_sync(myBar, 256);

  auto issueH = [&](uint32_t (&acc)[48], int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB));
    wgmma_fence();
    wgmma_ss_n192k16_f16h<SD>(acc, da,        db);
    wgmma_ss_n192k16_f16h<1>(acc,  da + 2ull, db + 2ull);
    wgmma_ss_n192k16_f16h<1>(acc,  da + 4ull, db + 4ull);
    wgmma_ss_n192k16_f16h<1>(acc,  da + 6ull, db + 6ull);
    wgmma_commit();
  };
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };

  int u = 0;
  const int nPairs = nch >> 1;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
    const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    uint32_t accH[48];
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(accH, s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(accH, s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        pp_bar_sync(myBar, 256);
      } else {
        if (cw < 2 || hasNext) pp_bar_arrive(nxtBar, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 1 : 0;
          if (row < p.T) {
            half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
            for (int gg = 0; gg < 3; ++gg) {
              const int b = gg * 16, v = b + 8;
              *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                xt(swH(accH[b+o+0], accH[v+o+0])), xt(swH(accH[b+o+2], accH[v+o+2])),
                xt(swH(accH[b+o+4], accH[v+o+4])), xt(swH(accH[b+o+6], accH[v+o+6])));
            }
          }
        }
        if (hasNext) pp_bar_sync(myBar, 256);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}

// Hybrid persistent 192x256 + 192x192 FP16 SwiGLU (512 thr, HACC <=126 regs -> no setmaxnreg, ST=4 = 224.125 KiB).
struct UpHybP {
  CUtensorMap tmX, tmW256, tmW192;
  half* out;
  int T, Hd, K, wideRows, narRows;
};
template <int ST, int KFIX = 768>
__global__ void __launch_bounds__(512, 1)
upSwigluF16_Hyb192_256WsPersistK(const __grid_constant__ UpHybP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BK = 64, AB = BM * BK * 2, BB256 = 256 * BK * 2, BB192 = 192 * BK * 2;
  constexpr int SB256 = AB + BB256, SB192 = AB + BB192;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB256);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const DTrim16 xt((uint32_t)p.K >> 16);         // (#1131: p.K is free where KFIX > 0)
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

  if (wg_all == 0) {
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

  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  if (cw != 0) pp_bar_sync(myBar, 256);
  auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
    uint32_t h2, th, sl, r2;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
    asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
    return r2;
  };

  int u = 0;
  const int nPairs = nch >> 1;
  if (doWide) {
    const bool hasNext = (narStart < nNar);
    const int nt = b / p.wideRows, mt = b - nt * p.wideRows;
    const int m0 = mt * BM, c0 = nt * 128;
    uint32_t accH[64];
    auto issueH = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB256));
      wgmma_fence();
      wgmma_ss_n256k16_f16h<SD>(accH, da,        db);
      wgmma_ss_n256k16_f16h<1>(accH,  da + 2ull, db + 2ull);
      wgmma_ss_n256k16_f16h<1>(accH,  da + 4ull, db + 4ull);
      wgmma_ss_n256k16_f16h<1>(accH,  da + 6ull, db + 6ull);
      wgmma_commit();
    };
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar, 256); wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        pp_bar_sync(myBar, 256);
      } else {
        if (cw < 2 || hasNext) pp_bar_arrive(nxtBar, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 1 : 0;
          if (row < p.T) {
            half* dst = p.out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
              const int bb = gg * 16, v = bb + 8;
              *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                xt(swH(accH[bb+o+0], accH[v+o+0])), xt(swH(accH[bb+o+2], accH[v+o+2])),
                xt(swH(accH[bb+o+4], accH[v+o+4])), xt(swH(accH[bb+o+6], accH[v+o+6])));
            }
          }
        }
        if (hasNext) pp_bar_sync(myBar, 256);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
  for (int idx = narStart; idx < nNar; idx += sms) {
    const bool hasNext = (idx + sms) < nNar;
    const int nt = idx / p.narRows, mt = p.wideRows + (idx - nt * p.narRows);
    const int m0 = mt * BM, c0 = nt * 96;
    uint32_t accH[48];
    auto issueH = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB)), db = desc_sw128(sB_u + (uint32_t)(s * BB256));
      wgmma_fence();
      wgmma_ss_n192k16_f16h<SD>(accH, da,        db);
      wgmma_ss_n192k16_f16h<1>(accH,  da + 2ull, db + 2ull);
      wgmma_ss_n192k16_f16h<1>(accH,  da + 4ull, db + 4ull);
      wgmma_ss_n192k16_f16h<1>(accH,  da + 6ull, db + 6ull);
      wgmma_commit();
    };
    // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
    // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar, 256); wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        pp_bar_sync(myBar, 256);
      } else {
        if (cw < 2 || hasNext) pp_bar_arrive(nxtBar, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 1 : 0;
          if (row < p.T) {
            half* dst = p.out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
            for (int gg = 0; gg < 3; ++gg) {
              const int bb = gg * 16, v = bb + 8;
              *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                xt(swH(accH[bb+o+0], accH[v+o+0])), xt(swH(accH[bb+o+2], accH[v+o+2])),
                xt(swH(accH[bb+o+4], accH[v+o+4])), xt(swH(accH[bb+o+6], accH[v+o+6])));
            }
          }
        }
        if (hasNext) pp_bar_sync(myBar, 256);
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}

// Persistent warp-specialized 3-math-WG + 1-TMA-WG FP16 192x256 SwiGLU (512 thr, HACC=true <=104 regs -> no setmaxnreg, ST=4 = 224.125 KiB).
template <int ST, int KFIX = 768, bool PP = true>
__global__ void __launch_bounds__(512, 1)
upSwigluF16_192x256WsPersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const DTrim16 xt((uint32_t)p.K >> 16);         // (#1131: p.K is free where KFIX > 0)
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int totalTiles = p.numTiles;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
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
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB,                &p.tmW, full + 0, 0, n0);
            tma_load_2d(sB + 128 * BK * 2, &p.tmW, full + 0, 0, n0 + 128);
          }
          PDL_WAIT();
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

  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  half* out = reinterpret_cast<half*>(p.out8);

  auto storeTileH = [&](uint32_t (&acc)[64], int m0, int c0) {
    auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
      uint32_t h2, th, sl, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
      return r2;
    };
    const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.T) {
        half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16, v = b + 8;
          const uint32_t w0 = swH(acc[b+o+0], acc[v+o+0]);
          const uint32_t w1 = swH(acc[b+o+2], acc[v+o+2]);
          const uint32_t w2 = swH(acc[b+o+4], acc[v+o+4]);
          const uint32_t w3 = swH(acc[b+o+6], acc[v+o+6]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(xt(w0), xt(w1), xt(w2), xt(w3));
        }
      }
    }
  };

  auto issueH = [&](uint32_t (&acc)[64], int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
    wgmma_fence();
    wgmma_ss_n256k16_f16h<SD>(acc, da,        db);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 2ull, db + 2ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 4ull, db + 4ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 6ull, db + 6ull);
    wgmma_commit();
  };

  if constexpr (PP && ST >= 4) {
    if ((int)blockIdx.x >= totalTiles) return;
    const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
    if (cw != 0) pp_bar_sync(myBar, 256);
    int u = 0;
    const int nPairs = nch >> 1;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
      const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
      const int m0 = mt * BM, c0 = nt * HALF;
      uint32_t accH[64];
      // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
      // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
      auto pairBody = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        issueH(accH, s0, sdTag);
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        issueH(accH, s1, std::integral_constant<int, 1>{});
        wgmma_wait1();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          pp_bar_arrive(nxtBar, 256);
          wgmma_wait0();
          if (lane == 0) mbar_arrive(empty + s1);
          pp_bar_sync(myBar, 256);
        } else {
          if (cw < 2 || hasNext) pp_bar_arrive(nxtBar, 256);
          wgmma_wait0();
          if (lane == 0) mbar_arrive(empty + s1);
          storeTileH(accH, m0, c0);
          if (hasNext) pp_bar_sync(myBar, 256);
        }
      };
      if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
    }
    return;
  }
  int phase = 0;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    uint32_t accH[64];
    mbar_wait(full + 0, phase);
    issueH(accH, 0, std::integral_constant<int, 0>{});
#pragma unroll 4
    for (int ch = 1; ch < (KFIX >> 6); ++ch) {
      const int cur = ch % ST, prev = (ch - 1) % ST;
      mbar_wait(full + cur, phase ^ ((ch / ST) & 1));
      issueH(accH, cur, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) mbar_arrive(empty + prev);
    }
    wgmma_wait0();
    if (lane == 0) mbar_arrive(empty + (ST - 1));
    phase ^= 1;
    storeTileH(accH, m0, c0);
  }
#endif
}

// #851 (after DANIAL + ANaka #8019922918): 11-strip per N256 column persistent FP16 SwiGLU (192+192+128+128 = 640 rows/CTA).
// Replaces 5x128 with 4 tiles (192+192+128+128) with adjacent 128 tail covering [0, 7040) once on 132 SMs (132 SMs: L=1383..1408, plus
// 1345..1382 skipping trailing empty 128 tiles). 512 thr (1 prod + 3 compute WGs, 3-WG PP on 192 tiles -> 2-WG PP on 128 tiles),
// REG 125 / STACK 0 / LDL 0 / STL 0, 100% bit-exact to upSwigluF16_2Wg256WsPersistK. Opt-out AF3_UP16_1400=0.
struct UpStrip16P {
  CUtensorMap tmX96, tmX64, tmW;
  half* out;
  int T, Hd, K, strips;
};
template <int ST, int KFIX = 768>
__global__ void __launch_bounds__(512, 1)
upSwigluF16_Strip192_128WsPersistK(const __grid_constant__ UpStrip16P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, AB128 = 128 * BK * 2, BB = BN * BK * 2;
  constexpr int SB192 = AB + BB, SB128 = AB128 + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB192);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const DTrim16 xt((uint32_t)p.K >> 16);         // (#1131: p.K is free where KFIX > 0)
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int b = (int)blockIdx.x;
  const int nt = b / p.strips, strip = b - nt * p.strips;
  const int mBase = strip * 640, n0 = nt * BN, c0 = nt * HALF;
  if (mBase >= p.T) return;
  const bool hasT1 = (mBase + 192) < p.T;
  const bool hasT2 = (mBase + 384) < p.T;
  const bool hasT3 = (mBase + 512) < p.T;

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
      auto produceTile = [&](bool is192, int m0) {
        const int sb = is192 ? SB192 : SB128;
        auto loadA = [&](int s, int ch) {
          if (is192) {
            tma_load_2d(sA + s * AB,               &p.tmX96, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX96, full + s, ch * BK, m0 + 96);
          } else {
            tma_load_2d(sA + s * AB,               &p.tmX64, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 64 * BK * 2, &p.tmX64, full + s, ch * BK, m0 + 64);
          }
        };
        if (u == 0) {
          mbar_expect(full + 0, sb);
          tma_load_2d(sB,                &p.tmW, full + 0, 0, n0);
          tma_load_2d(sB + 128 * BK * 2, &p.tmW, full + 0, 0, n0 + 128);
          PDL_WAIT();
          PDL_TRIGGER();
          loadA(0, 0);
          ++u;
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            mbar_expect(full + s, sb);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
            loadA(s, s);
            ++u;
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            loadA(s, ch);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, sb);
            loadA(s, ch);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        }
      };
      produceTile(true, mBase + 0);
      if (hasT1) produceTile(true,  mBase + 192);
      if (hasT2) produceTile(false, mBase + 384);
      if (hasT3) produceTile(false, mBase + 512);
    }
    return;
  }

  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  half* out = p.out;

  auto storeTileH = [&](uint32_t (&acc)[64], int m0) {
    auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
      uint32_t h2, th, sl, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
      return r2;
    };
    const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.T) {
        half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b0 = gg * 16, v0 = b0 + 8;
          const uint32_t w0 = swH(acc[b0+o+0], acc[v0+o+0]);
          const uint32_t w1 = swH(acc[b0+o+2], acc[v0+o+2]);
          const uint32_t w2 = swH(acc[b0+o+4], acc[v0+o+4]);
          const uint32_t w3 = swH(acc[b0+o+6], acc[v0+o+6]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(xt(w0), xt(w1), xt(w2), xt(w3));
        }
      }
    }
  };

  auto issueH = [&](uint32_t (&acc)[64], int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint64_t da = desc_sw128(sA_u + (uint32_t)(s * AB));
    const uint64_t db = desc_sw128(sB_u + (uint32_t)(s * BB));
    wgmma_fence();
    wgmma_ss_n256k16_f16h<SD>(acc, da,        db);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 2ull, db + 2ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 4ull, db + 4ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 6ull, db + 6ull);
    wgmma_commit();
  };

  const int myBar = 1 + cw, nxtBar3 = 1 + (cw == 2 ? 0 : cw + 1);
  if (cw != 0) pp_bar_sync(myBar, 256);
  int u = 0;
  const int nPairs = nch >> 1;
  const int nT192 = hasT1 ? 2 : 1;

  for (int ti = 0; ti < nT192; ++ti) {
    const bool more192 = (ti + 1 < nT192);
    const bool hasNext = more192 || hasT2;
    const int m0 = mBase + ti * 192;
    uint32_t accH[64];
    auto pairBody3 = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(accH, s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(accH, s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) mbar_arrive(empty + s0);
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar3, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        pp_bar_sync(myBar, 256);
      } else {
        if (cw < 2 || hasNext) pp_bar_arrive(nxtBar3, 256);
        wgmma_wait0();
        if (lane == 0) mbar_arrive(empty + s1);
        storeTileH(accH, m0);
        if (hasNext && (more192 || cw < 2)) pp_bar_sync(myBar, 256);
      }
    };
    pairBody3(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody3(std::integral_constant<int, 1>{}, pr);
  }
  if (cw == 2 || !hasT2) return;

  const int nxtBar2 = (cw == 0) ? 2 : 1;
  auto arrEmpty2 = [&](int s) {
    if (lane == 0) {
      if (cw == 0) mbar_arrive_cnt(empty + s, 2);
      else         mbar_arrive(empty + s);
    }
  };
  const int nT128 = hasT3 ? 2 : 1;
  for (int ti = 0; ti < nT128; ++ti) {
    const bool hasNext = (ti == 0) && hasT3;
    const int m0 = mBase + 384 + ti * 128;
    uint32_t accH[64];
    auto pairBody2 = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(accH, s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(accH, s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      arrEmpty2(s0);
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar2, 256);
        wgmma_wait0();
        arrEmpty2(s1);
        pp_bar_sync(myBar, 256);
      } else {
        if (cw == 0 || hasNext) pp_bar_arrive(nxtBar2, 256);
        wgmma_wait0();
        arrEmpty2(s1);
        storeTileH(accH, m0);
        if (hasNext) pp_bar_sync(myBar, 256);
      }
    };
    pairBody2(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody2(std::integral_constant<int, 1>{}, pr);
  }
#endif
}

// Persistent warp-specialized 384-thread (no setmaxnreg, FAST16=true <=160-reg static budget -> 0 spills & leaves 4,096 regs for GAA PDL co-residency,
// 192 KB SMEM <= 196 KiB carveout) 100% FP16 SwiGLU 128x256 for multi-wave (522 tok) with elect.sync producer and nt-outer tile order.
template <int ST, int KFIX = 0, bool FAST16 = true, bool PERM32 = false, bool PP = false, bool HACC = false>
__global__ void __launch_bounds__(384, 1)
upSwigluF16_2Wg256WsPersistK(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 128, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int nch = KFIX > 0 ? (KFIX >> 6) : (p.K >> 6);
  const int nTilesN = p.nTiles, totalTiles = p.numTiles;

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
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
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
  half* out = reinterpret_cast<half*>(p.out8);

  auto storeTileH = [&](uint32_t (&acc)[64], int m0, int c0) {
    auto swH = [](uint32_t x2, uint32_t v2) -> uint32_t {
      uint32_t h2, th, sl, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
      return r2;
    };
    const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.T) {
        half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int b = gg * 16, v = b + 8;
          const uint32_t w0 = swH(acc[b+o+0], acc[v+o+0]);
          const uint32_t w1 = swH(acc[b+o+2], acc[v+o+2]);
          const uint32_t w2 = swH(acc[b+o+4], acc[v+o+4]);
          const uint32_t w3 = swH(acc[b+o+6], acc[v+o+6]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  };
  auto storeTile = [&](float (&acc)[128], int m0, int c0) {
    auto storeRows = [&](auto pairFn) {
      const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
      if constexpr (PERM32) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 2 : 0;
          if (row < p.T) {
            half* dst = out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
              const int b = gg * 32, v = b + 16;
              const uint32_t w0 = pairFn(acc[b+o+0],  acc[b+o+1],  acc[v+o+0],  acc[v+o+1]);
              const uint32_t w1 = pairFn(acc[b+o+4],  acc[b+o+5],  acc[v+o+4],  acc[v+o+5]);
              const uint32_t w2 = pairFn(acc[b+o+8],  acc[b+o+9],  acc[v+o+8],  acc[v+o+9]);
              const uint32_t w3 = pairFn(acc[b+o+12], acc[b+o+13], acc[v+o+12], acc[v+o+13]);
              *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
            }
          }
        }
      } else {
#pragma unroll
      for (int gg = 0; gg < 4; ++gg) {
        const int b = gg * 32, v = b + 16;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0, o = side ? 2 : 0;
          const uint32_t w0 = pairFn(acc[b+o+0],  acc[b+o+1],  acc[v+o+0],  acc[v+o+1]);
          const uint32_t w1 = pairFn(acc[b+o+4],  acc[b+o+5],  acc[v+o+4],  acc[v+o+5]);
          const uint32_t w2 = pairFn(acc[b+o+8],  acc[b+o+9],  acc[v+o+8],  acc[v+o+9]);
          const uint32_t w3 = pairFn(acc[b+o+12], acc[b+o+13], acc[v+o+12], acc[v+o+13]);
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
          const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
          const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
          if (row < p.T) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(out + (size_t)row * p.Hd + c0 + gg * 32 + tig * 8) = out4;
          }
        }
      }
      }
    };
    if constexpr (FAST16) {
      storeRows([](float x0, float x1, float v0, float v1) -> uint32_t {
        uint32_t h2 = pack_f16x2(0.5f * x0, 0.5f * x1), th, sl, r2;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(pack_f16x2(v0, v1)));
        return r2;
      });
    } else {
      storeRows([](float x0, float x1, float v0, float v1) -> uint32_t {
        auto sv16 = [](float x, float v) { if constexpr (UPSW_OPT) { const float h = 0.5f * x; return fmaf(h, tanhf_(h), h) * v; } else { return silu_(x) * v; } };
        return pack_f16x2(sv16(x0, v0), sv16(x1, v1));
      });
    }
  };

  auto issueH = [&](uint32_t (&acc)[64], int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
    wgmma_fence();
    wgmma_ss_n256k16_f16h<SD>(acc, da,        db);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 2ull, db + 2ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 4ull, db + 4ull);
    wgmma_ss_n256k16_f16h<1>(acc,  da + 6ull, db + 6ull);
    wgmma_commit();
  };
  auto issue = [&](float (&acc)[128], int s, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
    const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
    wgmma_fence();
    wgmma_ss_n256k16_f16<SD>(acc, da,        db);
    wgmma_ss_n256k16_f16<1>(acc,  da + 2ull, db + 2ull);
    wgmma_ss_n256k16_f16<1>(acc,  da + 4ull, db + 4ull);
    wgmma_ss_n256k16_f16<1>(acc,  da + 6ull, db + 6ull);
    wgmma_commit();
  };

  if constexpr (PP && ST >= 4) {
    if ((int)blockIdx.x >= totalTiles) return;
    const int myBar = 1 + wg, nxtBar = 1 + (wg ^ 1);
    if (wg == 1) pp_bar_sync(myBar, 256);
    int u = 0;
    const int nPairs = nch >> 1;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
      const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
      const int m0 = mt * BM, c0 = nt * HALF;
      float acc[128];
      uint32_t accH[64];
      // The zero-init pair is peeled out of the loop: a run-time SD=0 / SD=1 choice between wgmma issues makes
      // ptxas 12.8 serialize the whole kernel (C7515: one DEPBAR per HGMMA). Same arithmetic, same order.
      auto pairBody = [&](auto sdTag, const int pr) {
        const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
        mbar_wait(full + s0, p0);
        if constexpr (HACC) {
          issueH(accH, s0, sdTag);
        } else {
          issue(acc, s0, sdTag);
        }
        const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
        mbar_wait(full + s1, p1);
        if constexpr (HACC) issueH(accH, s1, std::integral_constant<int, 1>{});
        else                issue(acc, s1, std::integral_constant<int, 1>{});
        wgmma_wait1();
        if (lane == 0) mbar_arrive(empty + s0);
        if (pr + 1 < nPairs) {
          pp_bar_arrive(nxtBar, 256);
          wgmma_wait0();
          if (lane == 0) mbar_arrive(empty + s1);
          pp_bar_sync(myBar, 256);
        } else {
          if (wg == 0 || hasNext) pp_bar_arrive(nxtBar, 256);
          wgmma_wait0();
          if (lane == 0) mbar_arrive(empty + s1);
          if constexpr (HACC) storeTileH(accH, m0, c0);
          else                storeTile(acc, m0, c0);
          if (hasNext) pp_bar_sync(myBar, 256);
        }
      };
      if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
      for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
    }
    return;
  }
  if constexpr (KFIX > 0 && ((KFIX >> 6) % ST == 0) && (((KFIX >> 6) / ST) & 1) == 1) {
    int phase = 0;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
      const int m0 = mt * BM, c0 = nt * HALF;
      float acc[128];
      uint32_t accH[64];
      mbar_wait(full + 0, phase);
      if constexpr (HACC) issueH(accH, 0, std::integral_constant<int, 0>{});
      else                issue(acc, 0, std::integral_constant<int, 0>{});
#pragma unroll 4
      for (int ch = 1; ch < (KFIX >> 6); ++ch) {
        const int cur = ch % ST, prev = (ch - 1) % ST;
        mbar_wait(full + cur, phase ^ ((ch / ST) & 1));
        if constexpr (HACC) issueH(accH, cur, std::integral_constant<int, 1>{});
        else                issue(acc, cur, std::integral_constant<int, 1>{});
        wgmma_wait1();
        if (lane == 0) mbar_arrive(empty + prev);
      }
      wgmma_wait0();
      if (lane == 0) mbar_arrive(empty + (ST - 1));
      phase ^= 1;
      if constexpr (HACC) storeTileH(accH, m0, c0);
      else                storeTile(acc, m0, c0);
    }
  } else {
    int u = 0;
    for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
      const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
      const int m0 = mt * BM, c0 = nt * HALF;
      float acc[128];
      uint32_t accH[64];
      {
        const int cur = u % ST;
        mbar_wait(full + cur, (u / ST) & 1);
        if constexpr (HACC) issueH(accH, cur, std::integral_constant<int, 0>{});
        else                issue(acc, cur, std::integral_constant<int, 0>{});
        ++u;
      }
      for (int ch = 1; ch < nch; ++ch, ++u) {
        const int cur = u % ST, prev = (u - 1) % ST;
        mbar_wait(full + cur, (u / ST) & 1);
        if constexpr (HACC) issueH(accH, cur, std::integral_constant<int, 1>{});
        else                issue(acc, cur, std::integral_constant<int, 1>{});
        wgmma_wait1();
        if (lane == 0) mbar_arrive(empty + prev);
      }
      wgmma_wait0();
      if (lane == 0) mbar_arrive(empty + ((u - 1) % ST));
      if constexpr (HACC) storeTileH(accH, m0, c0);
      else                storeTile(acc, m0, c0);
    }
  }
#endif
}

// Transpose [K][parts*Hd] half -> [parts*Hd][K] half interleaved in 32*parts-row tiles (exact, zero quantization)
__global__ void packUpW16K(const half* __restrict__ w, half* __restrict__ dst, int K, int Hd, int parts = 2, bool perm32 = false, int rnd = 0) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)parts * Hd * K;
  if (e >= tot) return;
  const int row = (int)(e / (size_t)K);
  const int k   = (int)(e - (size_t)row * K);
  const int t = row / (32 * parts), sub = row - t * (32 * parts);
  const int r32 = sub & 31;
  const int p32 = perm32 ? (((r32 & 6) << 2) | ((r32 >> 3) << 1) | (r32 & 1)) : r32;
  const int col = (sub >> 5) * Hd + t * 32 + p32;
  dst[e] = wRoundH(w[(size_t)k * (parts * Hd) + col], rnd);
}

// Transpose + quantize [K][2*Hd] half -> [2*Hd][K] e4m3 interleaved in 64-row blocks ([32 gate, 32 val])
// permMode: 0=standard, 2=PERM64 (128-row [32g0,32v0,32g1,32v1] -> 16*q + 8*gg + 2*j + b for 2x STG.E.128),
//           3=PERM64+32 (192-row tile -> 64+32 cols for upSwigluE8ZeroY[Persist]K 1x STG.E.128 + 1x STG.E.64)
__global__ void packUpW8K(const half* __restrict__ w, uint8_t* __restrict__ dst, float sc, int K, int Hd, int parts = 2, int permMode = 0, int trim = 0) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)parts * Hd * K;
  if (e >= tot) return;
  const int row = (int)(e / (size_t)K);
  const int k   = (int)(e - (size_t)row * K);
  int col;
  if (permMode == 3 && parts == 2) {
    const int tileN = row / 192, sub192 = row - tileN * 192;
    if (sub192 < 128) {
      const int j = sub192 >> 4, isVal = (sub192 >> 3) & 1, tig = (sub192 & 7) >> 1, b = sub192 & 1;
      col = isVal * Hd + tileN * 96 + tig * 16 + j * 2 + b;
    } else {
      const int s64 = sub192 - 128;
      const int j = s64 >> 4, isVal = (s64 >> 3) & 1, tig = (s64 & 7) >> 1, b = s64 & 1;
      col = isVal * Hd + tileN * 96 + 64 + tig * 8 + j * 2 + b;
    }
  } else if (permMode == 2 && parts == 2) {
    const int t64 = row >> 7, sub128 = row & 127;
    const int gg = sub128 >> 6, isVal = (sub128 >> 5) & 1, r32 = sub128 & 31;
    const int q = (r32 >> 1) & 3, j = r32 >> 3, b = r32 & 1;
    col = isVal * Hd + t64 * 64 + 16 * q + 8 * gg + 2 * j + b;
  } else {
    const int t = row / (32 * parts), sub = row - t * (32 * parts);
    col = (sub >> 5) * Hd + t * 32 + (sub & 31);
  }
  dst[e] = e4m3TrimBits(__half2float(w[(size_t)k * (parts * Hd) + col]) * sc, trim);
}

inline bool perm32On() {
  static const bool on = !(getenv("AF3_PERM32") && !atoi(getenv("AF3_PERM32")));
  return on;
}
inline bool use2Wg8(int T, bool allowPers = true) {
  static const bool use2Wg = !(getenv("AF3_UPSW_2WG") && !atoi(getenv("AF3_UPSW_2WG")));
  return UPSW_OPT && perm32On() && T > 448 && use2Wg && allowPers;
}
// Decide FP8 UpSwiGLU weight-pack and kernel mode up front (including output alignment) so pack and launch never disagree:
// AF3_UPSW8_CT: 0 = legacy 2-WG PERM64 (mode 2), 1 = 192x192/128x256 ZeroYPersist for T > 1536 (default), 2 = for T >= 960
// Mode 4 = 128x256 ZeroYPersist (reuses mode 2 PERM64 pack; AF3_UP8_256=0 disables, auto when w256 <= w192 && t256 > sms).
inline bool ow128On() { static const bool on = !(getenv("AF3_UP8_OW128") && !atoi(getenv("AF3_UP8_OW128"))); return on; }
// (fable: 256 x 192 tiles, four warpgroups: 1,537..2,048 rows x 3,072 outputs is then 7 or 8 x 16 = 112 / 128 tiles, ONE round on
//  132 SMs, where the 128 x 256 and 192 x 192 persistent forms both need two rounds, and it moves the fewest operand bytes of the
//  three (K M N (1/256 + 1/192)). Same arithmetic and pack as the 192 x 192 form: byte-identical. OB0 3/5/200 on GH200: 320 tokens
//  316.0 -> 305.5 ms diffusion, 384: 331.9 -> 323.2, 400: 344.0 -> 336.5. Below 1,537 rows it fills too few SMs (208 / 256 tokens:
//  +9.5 ms) and the 2-WG form stays. AF3_UP8_OW256=0 off)
inline bool ow256On() { static const bool on = !(getenv("AF3_UP8_OW256") && !atoi(getenv("AF3_UP8_OW256"))); return on; }
inline bool ow256Takes(int T, int K, int Hd, int sms) { return ow256On() && K == 768 && T > 1536 && ((T + 255) / 256) * (Hd / 96) <= sms; }
inline bool up8MixOn() { static const bool on = !(getenv("AF3_UP8_MIX") && !atoi(getenv("AF3_UP8_MIX"))); return on; }
inline int up8MixPlan(int T, int K, int Hd, int sms, int& outW, int& outS, int& outP) {
  if (!up8MixOn() || sms != 132 || K != 768 || Hd != 1536 || T <= 1536 || ow256Takes(T, K, Hd, sms)) return 0;
  const int m192 = (T + 191) / 192, m128 = (T + 127) / 128;
  const int w192 = (m192 * 16 + sms - 1) / sms, w256 = (m128 * 12 + sms - 1) / sms;
  const int wCur = std::min(w256, w192);
  const int w192x256 = (m192 * 12 + sms - 1) / sms;
  if (w192x256 <= 2 && w192x256 < wCur) return 1;
  const int R = wCur - 2;
  if ((R == 2 || R == 3) && (sms % 4) == 0 && sms >= 128) {
    const int W = (sms / 4) * R - 2 * m192;
    const int S = m192 - W;
    const int P = 8 * S;
    if (W >= 2 && S >= 2 && P <= sms && 12 * W == R * sms - P) {
      outW = W; outS = S; outP = P;
      return R;
    }
  }
  return 0;
}
// (fable #821, form found by KITE: the hole between the 2-WG form and the forms above. The 2-WG form's 128-row tiles fit two
//  blocks an SM only up to 11 strips x 24 = 264 blocks; from there (1,409 rows on 132 SMs) it starts a second round, while the
//  192 x 192 one-wave form (mode 3's pack, 8 x 16 = 128 blocks up to 1,536 rows) fits. A rule on tile fit, no length:
//  1,409..1,536 rows on 132 SMs = 282..307 tokens x 5. OB0 8a2 diffusion on a GH200, 290 / 305 tokens: 245.4 -> 233.7 and
//  248.3 -> 235.5 ms (-4.8 / -5.1 %), same bytes; the 256 x 192 form (96 blocks) gives half of that there. Only measured on
//  132 SMs and at Hd 1536, so only there (ChatGPT: another Hd would admit other rows). AF3_UP8_OW192_LOW=0 off)
inline bool ow192LowOn() { static const bool on = !(getenv("AF3_UP8_OW192_LOW") && !atoi(getenv("AF3_UP8_OW192_LOW"))); return on; }
inline bool ow192LowTakes(int T, int K, int Hd, int sms) {
  return ow192LowOn() && sms >= 132 && K == 768 && Hd == 1536 &&
         ((T + 127) / 128) * (Hd / 64) > 2 * sms && ((T + 191) / 192) * (Hd / 96) <= sms;
}
// (fable #1047-Up: the weight-resident strip form upSwigluE8WResK, 16 strips x 8 blocks on mode 3's pack. It deals 64-row units,
//  so a block's load is ceil(units / 8) warpgroup-units at any row count - within 3 % and one unit of the 132-SM optimum, which
//  the tile forms reach only with mixed tile shapes - and each block reads its 144 KiB of weights once. Taken wherever no
//  one-wave form fits, i.e. where every tile form needs a second round and streams a block's weights at least twice: above
//  2,048 rows = 410 tokens x 5. Measured on 132 SMs and at Hd 1536 only, so only there. Same bytes as the tile forms.
//  AF3_UP8_WRES=0 off; AF3_UP8_WRES=2: only where the 192 x 192 persistent form ran (the first version's rule))
inline bool up8WresTakes(int T, int K, int Hd, int sms) {
  static const int wres = getenv("AF3_UP8_WRES") ? atoi(getenv("AF3_UP8_WRES")) : 1;
  if (!wres || sms != 132 || K != 768 || Hd != 1536 || ((T + 191) / 192) * (Hd / 96) <= sms ||
      ow256Takes(T, K, Hd, sms) || ow192LowTakes(T, K, Hd, sms)) return false;
  if (wres == 2) {
    static const bool up8_256 = !(getenv("AF3_UP8_256") && !atoi(getenv("AF3_UP8_256")));
    int mw = 0, ms = 0, mp = 0;
    const int m192 = (T + 191) / 192, t192 = m192 * 16, t256 = ((T + 127) / 128) * 12;
    if (up8_256 && (up8MixPlan(T, K, Hd, sms, mw, ms, mp) > 0 || (t256 > sms && (t256 + sms - 1) / sms <= (t192 + sms - 1) / sms))) return false;
    return (m192 + sms / 16 - 1) / (sms / 16) <= (t192 + sms - 1) / sms;
  }
  return true;
}
inline int packMode8(int T, int K, int Hd, const void* out8, bool allowPers = true) {
  static const int ctMode = getenv("AF3_UPSW8_CT") ? atoi(getenv("AF3_UPSW8_CT")) : 1;
  static const bool up8_256 = !(getenv("AF3_UP8_256") && !atoi(getenv("AF3_UP8_256")));
  static const int smsP = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  // (the one-wave 128 x 192 form, mode 3's pack: where its tiles fit the SMs and the 2-WG form's do not - 200 tokens x 5)
  const bool ow128 = ow128On() && K == 768 && T > 448 && ((T + 127) / 128) * (Hd / 96) <= smsP && ((T + 127) / 128) * (Hd / 64) > smsP;
  const bool ow64  = toma_short90::short132On() && ow128On() && K == 768 && Hd == 1536 && T >= 240 && T <= 512 && smsP >= 132;
  if (ctMode > 0 && UPSW_OPT && perm32On() && allowPers && K >= 128 && (K & 127) == 0 && Hd >= 96 && (Hd % 96) == 0 &&
      (((uintptr_t)out8 & 15) == 0) && (ctMode >= 2 ? T >= 960 : (T > 1536 || ow128 || ow64 || ow256Takes(T, K, Hd, smsP) || ow192LowTakes(T, K, Hd, smsP)))) {
    if (ow64) return 3;
    if (ow256Takes(T, K, Hd, smsP)) return 3;
    if (ow192LowTakes(T, K, Hd, smsP)) return 3;   // (#821: the 192 x 192 one-wave form; launchCtE8 takes it when its tiles fit the SMs)
    if (up8WresTakes(T, K, Hd, smsP)) return 3;    // (#1047-Up: weight-resident strips on mode 3's pack)
    if (up8_256 && K == 768 && (Hd & 127) == 0) {
      static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
      int mw = 0, ms = 0, mp = 0;
      if (up8MixPlan(T, K, Hd, sms, mw, ms, mp) > 0) return 4;
      const int t192 = ((T + 191) / 192) * (Hd / 96);
      const int t256 = ((T + 127) / 128) * (Hd / 128);
      const int w192 = (t192 + sms - 1) / sms, w256 = (t256 + sms - 1) / sms;
      if (t256 > sms && w256 <= w192) return 4;
    }
    return 3;
  }
  return use2Wg8(T, allowPers) ? 2 : 0;
}
// (fable, off-grid #742, 12-23) The 256-column 16-bit up-projection form with permuted weights (which also opens the 192-column
// form) asked for a grid of at least two thirds of the SMs: 180 tokens x 5 samples on 132 SMs, the edge of the 200-token window.
// Below it the 128-column form ran. Level 2 drops the test: 16-bit diffusion -6% at 90..179 tokens (GH200). The permuted weights
// sum in another order, so the bytes differ (same seed + sample CA RMSD 0.005..0.014 A on aligned inputs); plain and --approx=1
// jobs therefore keep the test and their bytes. The two users of the threshold, the weight choice (use256F16) and the dispatch
// (runF16), read it from here so they cannot disagree. (The dispatch alone, without the permuted weights, gives the same bytes
// but LOSES 5% in plain 16-bit at 96..128 tokens: do not split them.) AF3_UP_FILL=<CTAs>: a fixed threshold (88 = as before
// on 132 SMs).
inline int up256FillMin(int sms) {
  static const int env = getenv("AF3_UP_FILL") ? atoi(getenv("AF3_UP_FILL")) : -1;
  return env >= 0 ? env : (lfmath::allowApprox2() ? 0 : (sms * 2) / 3);
}
inline bool short132UpF16On(int T, int K, int Hd, int sms) {
  static const bool fast16 = !(getenv("AF3_UPSW_F16X2") && !atoi(getenv("AF3_UPSW_F16X2")));
  static const bool upHaccEnv = !(getenv("AF3_UP_HACC") && !atoi(getenv("AF3_UP_HACC")));
  static const bool up192 = !(getenv("AF3_UP192") && !atoi(getenv("AF3_UP192")));
  const bool upHacc = upHaccEnv && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  return toma_short90::short132On() && sms >= 132 && K == 768 && Hd == 1536 &&
         T >= 240 && T <= 512 && lfmath::allowApprox2() && fast16 && upHacc && up192;
}
inline bool use256F16(int T, int Hd, const void* out, int K = 768) {
  static const bool use2Wg = !(getenv("AF3_UPSW_2WG") && !atoi(getenv("AF3_UPSW_2WG")));
  static const bool use256 = !(getenv("AF3_UPSW_N256") && !atoi(getenv("AF3_UPSW_N256")));
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool shortOk = short132UpF16On(T, K, Hd, sms);
  return perm32On() && use2Wg && use256 && (Hd & 127) == 0 && (((uintptr_t)out & 15) == 0) &&
         (shortOk || (T > 448 && ((T + 127) / 128) * (Hd / 128) >= up256FillMin(sms)));
}

inline bool use(int T, int K, int Hd) {
  static const bool on = fp8TriHopper() && !(getenv("LF_UPSW90") && !atoi(getenv("LF_UPSW90")));
  return on && T >= 64 && K >= 128 && (K & 127) == 0 && Hd >= 64 && (Hd & 63) == 0;
}

inline std::pair<uint8_t*, float> packUpW8(const half* w, int K, int Hd, int parts = 2, int permMode = 0, int drop = 0, int trOv = -1, int covB = -1) {
  const int tr = covTrim("dtu.", covB, K, trOv >= 0 ? trOv : w8TrimDiff());
  if (trOv < 0) if (const int lt = w8TrimDiffPrimeLate(tr); lt >= 0) (void)packUpW8(w, K, Hd, parts, permMode, drop, lt, covB);
  static LF_TLS std::map<std::tuple<const half*, int, int, int>, std::pair<uint8_t*, float>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  const int mode = (parts == 2 && (permMode == 2 || permMode == 4)) ? 2 : (parts == 2 && permMode == 3) ? 3 : 0;
  const int cvKey = covHas("dtu.", covB, K) ? covB : -1;
  auto& w8 = cache[std::make_tuple(w, parts * 4 + mode, drop * 4 + tr, cvKey)];
  if (!w8.first) {
    PackStreamScope ps;
    const size_t tot = (size_t)parts * Hd * K;
    const float mx = tri90::absMaxHCapSafe(w, tot);
    w8.second = mx > 0 ? exp2f(floorf(log2f(tri90::w8Top(drop) / mx))) : 1.f;
    w8.first = wpool<uint8_t>(tot);
    packMark();
    CovTmp cv; const half* const wc = covRound(cv, "dtu.", covB, w, (size_t)parts * Hd, 1, K, parts * Hd, w8.second, tr, ps.st);
    packUpW8K<<<(unsigned)((tot + 255) / 256), 256, 0, ps.st>>>(wc, w8.first, w8.second, K, Hd, parts, mode, tr);
  }
  return w8;
}

inline void makeMap2D128(CUtensorMap* m, const void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

template <int NW, int BN, int ST, int CTA_SM>
inline void launch(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int BM = 64 * NW, BK = 128, PARTS = BN == 96 ? 3 : 2, HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK + BN * BK) + ST * 8 + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwiglu90K<NW, BN, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  Params p{};
  makeMap2D128(&p.tmX, x8, T, K, BM, BK);
  makeMap2D128(&p.tmW, w8, PARTS * Hd, K, BN, BK);
  p.out8 = out8; p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  const unsigned grid = (unsigned)(((T + BM - 1) / BM) * (Hd / HALF));
  upSwiglu90K<NW, BN, ST, CTA_SM><<<grid, 128 * NW, smem, STREAM>>>(p);
}

inline void makeMap2D64Out(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled out err %d\n", (int)r); lfExit(1); }
}

template <int BN, int ST>
inline void launchPers(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int BM = 64, BK = 128, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK + BN * BK) + 64 * HALF + 2 * ST * 8 + 1024;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwigluPers1K<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  PParams p{};
  makeMap2D128(&p.tmX, x8, T, K, BM, BK);
  makeMap2D128(&p.tmW, w8, PARTS * Hd, K, BN, BK);
  makeMap2D64Out(&p.tmO, out8, T, Hd, BM, HALF);
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const unsigned grid = (unsigned)std::min(p.numTiles, sms * 2);
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (pdl8) pdlLaunch(upSwigluPers1K<BN, ST>, dim3(grid), dim3(256), smem, p);
  else upSwigluPers1K<BN, ST><<<grid, 256, smem, STREAM>>>(p);
}

template <int BN, int ST, int KFIX = 0>
inline void launch2Wg(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool perm32 = false) {
  constexpr int BM = 128, BK = 128, HALF = BN / 2;
  constexpr int smem = ST * (BM * BK + BN * BK) + 2 * ST * 8 + 128;
  PParams p{};
  makeMap2D128(&p.tmX, x8, T, K, BM, BK);
  makeMap2D128(&p.tmW, w8, 2 * Hd, K, BN, BK);
  p.out8 = out8;
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const dim3 grid((unsigned)p.mTiles, (unsigned)p.nTiles);
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  if (perm32) {
    static LF_TLS bool attrP = false;
    if (!attrP) { CK(cudaFuncSetAttribute(upSwiglu2WgK<BN, ST, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrP = true; }
    if (pdl8) pdlLaunch(upSwiglu2WgK<BN, ST, KFIX, true>, grid, dim3(256), smem, p);
    else upSwiglu2WgK<BN, ST, KFIX, true><<<grid, 256, smem, STREAM>>>(p);
  } else {
    static LF_TLS bool attrSet = false;
    if (!attrSet) { CK(cudaFuncSetAttribute(upSwiglu2WgK<BN, ST, KFIX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSet = true; }
    if (pdl8) pdlLaunch(upSwiglu2WgK<BN, ST, KFIX, false>, grid, dim3(256), smem, p);
    else upSwiglu2WgK<BN, ST, KFIX, false><<<grid, 256, smem, STREAM>>>(p);
  }
}

inline void launchCtE8(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int smem = 4 * (192 + 192) * 128 + 256;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  PParams p{};
  makeMap2D128(&p.tmW, w8, 2 * Hd, K, 192, 128);
  makeMap2D128(&p.tmX, x8, T, K, 192, 128);
  p.out8 = out8; p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  p.mTiles = (T + 191) / 192; p.nTiles = Hd / 96; p.numTiles = p.mTiles * p.nTiles;
  const float hsAbs = fabsf(0.5f * scIn), vscAbs = fabsf(scIn * scOut);
  const bool scOk = std::isfinite(scIn) && std::isfinite(scOut) &&
                    hsAbs >= 0x1p-24f && hsAbs <= 0.5f &&
                    vscAbs >= 0x1p-24f && vscAbs <= 1.0f;
  const bool hacc8 = (K == 768) && scOk && tri90::diffHacc8Active(T);
  if (hacc8) {
    fl90::PV_HACC_USED = true;
    p.pvOvf = fl90::pvOvfPtr();
    p.pvDiag = fl90::diffHacc8OvfPtr();
    p.forceInf = tri90::diffHacc8ForceMask();
  }
  if (ow256Takes(T, K, Hd, sms)) {                                         // (one round of 256 x 192 tiles)
    constexpr int smem256 = 4 * (256 + 192) * 128 + 256;
    makeMap2D128(&p.tmX, x8, T, K, 256, 128);
    p.mTiles = (T + 255) / 256; p.numTiles = p.mTiles * p.nTiles;
    const dim3 gr256((unsigned)p.mTiles, (unsigned)p.nTiles);
    if (hacc8) {
      static LF_TLS bool attrZy256H = false;
      if (!attrZy256H) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 256, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem256)); attrZy256H = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 256, true>, gr256, dim3(512), smem256, p);
      else upSwigluE8ZeroYK<768, 256, true><<<gr256, 512, smem256, STREAM>>>(p);
    } else {
      static LF_TLS bool attrZy256 = false;
      if (!attrZy256) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 256, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem256)); attrZy256 = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 256, false>, gr256, dim3(512), smem256, p);
      else upSwigluE8ZeroYK<768, 256, false><<<gr256, 512, smem256, STREAM>>>(p);
    }
    return;
  }
  if (up8WresTakes(T, K, Hd, sms)) {                                       // (#1047-Up: weight-resident strips, 64-row units)
    constexpr int smemW = 6 * 192 * 128 + 6 * 64 * 128 + 256;
    static_assert(smemW <= smem, "upSwigluE8WResK must not exceed the persistent form's shared memory");
    const int per = sms / 16;
    makeMap2D128(&p.tmO, x8, T, K, 64, 128);
    if (hacc8) {
      static LF_TLS bool attrWresH = false;
      if (!attrWresH) { CK(cudaFuncSetAttribute(upSwigluE8WResK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemW)); attrWresH = true; }
      if (pdl8) pdlLaunch(upSwigluE8WResK<true>, dim3((unsigned)(per * 16)), dim3(512), smemW, p);
      else upSwigluE8WResK<true><<<(unsigned)(per * 16), 512, smemW, STREAM>>>(p);
    } else {
      static LF_TLS bool attrWres = false;
      if (!attrWres) { CK(cudaFuncSetAttribute(upSwigluE8WResK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemW)); attrWres = true; }
      if (pdl8) pdlLaunch(upSwigluE8WResK<false>, dim3((unsigned)(per * 16)), dim3(512), smemW, p);
      else upSwigluE8WResK<false><<<(unsigned)(per * 16), 512, smemW, STREAM>>>(p);
    }
    return;
  }
  if (p.numTiles > sms) {
    if (K == 768) {
      static LF_TLS bool attrP768 = false;
      static const bool upPp = !(getenv("AF3_UP_PP") && !atoi(getenv("AF3_UP_PP")));
      if (upPp) {
        static LF_TLS bool attrP768Pp = false;
        if (!attrP768Pp) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYPersistK<768, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrP768Pp = true; }
        if (pdl8) pdlLaunch(upSwigluE8ZeroYPersistK<768, true>, dim3((unsigned)sms), dim3(512), smem, p);
        else upSwigluE8ZeroYPersistK<768, true><<<(unsigned)sms, 512, smem, STREAM>>>(p);
      } else {
        if (!attrP768) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYPersistK<768, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrP768 = true; }
        if (pdl8) pdlLaunch(upSwigluE8ZeroYPersistK<768, false>, dim3((unsigned)sms), dim3(512), smem, p);
        else upSwigluE8ZeroYPersistK<768, false><<<(unsigned)sms, 512, smem, STREAM>>>(p);
      }
    } else {
      static LF_TLS bool attrP0 = false;
      if (!attrP0) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYPersistK<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrP0 = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYPersistK<0>, dim3((unsigned)sms), dim3(512), smem, p);
      else upSwigluE8ZeroYPersistK<0><<<(unsigned)sms, 512, smem, STREAM>>>(p);
    }
    return;
  }
  if (K == 768 && Hd == 1536 && T >= 240 && T <= 512 && sms >= 132 && toma_short90::short132On()) {
    toma_short90::launchUpSwigluE8_64x192(x8, w8, out8, T, scIn, scOut, pdl8 && pdlNow(), STREAM);
    return;
  }
  if (K == 768 && ow128On() && ((T + 127) / 128) * p.nTiles <= sms) {      // (one tile an SM: more, smaller tiles than 192 rows gives)
    constexpr int smem128 = 4 * (128 + 192) * 128 + 256;
    makeMap2D128(&p.tmX, x8, T, K, 128, 128);
    p.mTiles = (T + 127) / 128; p.numTiles = p.mTiles * p.nTiles;
    const dim3 gr128((unsigned)p.mTiles, (unsigned)p.nTiles);
    if (hacc8) {
      static LF_TLS bool attrZy128H = false;
      if (!attrZy128H) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128)); attrZy128H = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 128, true>, gr128, dim3(256), smem128, p);
      else upSwigluE8ZeroYK<768, 128, true><<<gr128, 256, smem128, STREAM>>>(p);
    } else {
      static LF_TLS bool attrZy128 = false;
      if (!attrZy128) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128)); attrZy128 = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 128, false>, gr128, dim3(256), smem128, p);
      else upSwigluE8ZeroYK<768, 128, false><<<gr128, 256, smem128, STREAM>>>(p);
    }
    return;
  }
  const dim3 gr((unsigned)p.mTiles, (unsigned)p.nTiles);
  if (K == 768) {
    if (hacc8) {
      static LF_TLS bool attrZy768H = false;
      if (!attrZy768H) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 192, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrZy768H = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 192, true>, gr, dim3(384), smem, p);
      else upSwigluE8ZeroYK<768, 192, true><<<gr, 384, smem, STREAM>>>(p);
    } else {
      static LF_TLS bool attrZy768 = false;
      if (!attrZy768) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<768, 192, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrZy768 = true; }
      if (pdl8) pdlLaunch(upSwigluE8ZeroYK<768, 192, false>, gr, dim3(384), smem, p);
      else upSwigluE8ZeroYK<768, 192, false><<<gr, 384, smem, STREAM>>>(p);
    }
  } else {
    static LF_TLS bool attrZy0 = false;
    if (!attrZy0) { CK(cudaFuncSetAttribute(upSwigluE8ZeroYK<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrZy0 = true; }
    if (pdl8) pdlLaunch(upSwigluE8ZeroYK<0>, gr, dim3(384), smem, p);
    else upSwigluE8ZeroYK<0><<<gr, 384, smem, STREAM>>>(p);
  }
}

inline void launchCtE8_128x256(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int smem = 4 * (128 + 256) * 128 + 256;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  int mw = 0, ms = 0, mp = 0;
  if (const int plan = up8MixPlan(T, K, Hd, sms, mw, ms, mp)) {
    constexpr int smemMix = 4 * (192 + 256) * 128 + 256;
    static_assert(smemMix <= 232448, "upSwigluE8Mix192K smem");
    if (plan == 1) {
      PParams p{};
      makeMap2D128(&p.tmW, w8, 2 * Hd, K, 256, 128);
      makeMap2D128(&p.tmX, x8, T, K, 192, 128);
      p.out8 = out8; p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
      p.mTiles = (T + 191) / 192; p.nTiles = Hd / 128; p.numTiles = p.mTiles * p.nTiles;
      static LF_TLS bool attr192 = false;
      if (!attr192) { CK(cudaFuncSetAttribute(upSwigluE8ZeroY192x256PersistK<768>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemMix)); attr192 = true; }
      const unsigned gr = (unsigned)std::min(p.numTiles, sms);
      if (pdl8) pdlLaunch(upSwigluE8ZeroY192x256PersistK<768>, dim3(gr), dim3(512), smemMix, p);
      else upSwigluE8ZeroY192x256PersistK<768><<<gr, 512, smemMix, STREAM>>>(p);
      return;
    }
    UpMixP pm{};
    makeMap2D128(&pm.tmX,    x8, T,      K, 192, 128);
    makeMap2D128(&pm.tmW256, w8, 2 * Hd, K, 256, 128);
    makeMap2D128(&pm.tmW192, w8, 2 * Hd, K, 192, 128);
    pm.out8 = out8; pm.live = T; pm.W = mw; pm.S = ms; pm.P = mp; pm.sms = sms;
    pm.invW = up8FastInv(mw); pm.invS = up8FastInv(ms);
    pm.scIn = scIn; pm.scOut = scOut;
    if (plan == 2) {
      static LF_TLS bool attrM2 = false;
      if (!attrM2) { CK(cudaFuncSetAttribute(upSwigluE8Mix192K<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemMix)); attrM2 = true; }
      if (pdl8) pdlLaunch(upSwigluE8Mix192K<2>, dim3((unsigned)sms), dim3(512), smemMix, pm);
      else upSwigluE8Mix192K<2><<<(unsigned)sms, 512, smemMix, STREAM>>>(pm);
    } else {
      static LF_TLS bool attrM3 = false;
      if (!attrM3) { CK(cudaFuncSetAttribute(upSwigluE8Mix192K<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemMix)); attrM3 = true; }
      if (pdl8) pdlLaunch(upSwigluE8Mix192K<3>, dim3((unsigned)sms), dim3(512), smemMix, pm);
      else upSwigluE8Mix192K<3><<<(unsigned)sms, 512, smemMix, STREAM>>>(pm);
    }
    return;
  }
  // (#828: KITE/DANIAL/ANaka 192+192+128 height schedule on 132 SMs, T in 5185..5632; zero overlap with #822)
  static const bool up8Height = !(getenv("AF3_UP8_HEIGHT") && !atoi(getenv("AF3_UP8_HEIGHT")));
  if (up8Height && T >= 5185 && T <= 5632 && K == 768 && Hd == 1536 && sms == 132 && (((uintptr_t)out8 & 15) == 0)) {
    static LF_TLS const bool fitsH = [] {
      int dev, major, capacity;
      CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
      CK(cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
      return major == 9 && capacity >= heightBytes;
    }();
    if (fitsH) {
      HeightP q{};
      makeMap2D128(&q.tmW256, w8, 2 * Hd, K, 256, 128);
      makeMap2D128(&q.tmX, x8, T, K, 192, 128);
      makeMap2D128(&q.tmX128, x8, T, K, 128, 128);
      q.out8 = out8; q.live = T; q.scIn = scIn; q.scOut = scOut;
      static LF_TLS bool readyH = false;
      if (!readyH) {
        CK(cudaFuncSetAttribute(upSwigluE8HeightK<768>, cudaFuncAttributeMaxDynamicSharedMemorySize, heightBytes));
        readyH = true;
      }
      if (pdl8) pdlLaunch(upSwigluE8HeightK<768>, dim3(132), dim3(512), heightBytes, q);
      else upSwigluE8HeightK<768><<<132, 512, heightBytes, STREAM>>>(q);
      return;
    }
  }
    PParams p{};
  makeMap2D128(&p.tmW, w8, 2 * Hd, K, 256, 128);
  makeMap2D128(&p.tmX, x8, T, K, 128, 128);
  p.out8 = out8; p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  p.mTiles = (T + 127) / 128; p.nTiles = Hd / 128; p.numTiles = p.mTiles * p.nTiles;
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(upSwigluE8ZeroY128x256PersistK<768>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  const unsigned gr = (unsigned)std::min(p.numTiles, sms);
  if (pdl8) pdlLaunch(upSwigluE8ZeroY128x256PersistK<768>, dim3(gr), dim3(384), smem, p);
  else upSwigluE8ZeroY128x256PersistK<768><<<gr, 384, smem, STREAM>>>(p);
}

inline void run(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPers = true, int permMode = 0) {
  static const bool pers = !(getenv("LF_UPSW90_PERS") && !atoi(getenv("LF_UPSW90_PERS")));
  static const bool use2Wg = !(getenv("AF3_UPSW_2WG") && !atoi(getenv("AF3_UPSW_2WG")));
  static const bool k768 = !(getenv("AF3_UPSW_K768") && !atoi(getenv("AF3_UPSW_K768")));
  if (permMode == 4) {
    launchCtE8_128x256(x8, w8, out8, T, K, Hd, scIn, scOut);
    return;
  }
  if (permMode == 3) {
    launchCtE8(x8, w8, out8, T, K, Hd, scIn, scOut);
    return;
  }
  const bool perm64 = (permMode == 2);
  if (T <= 448)               launch<1, 64, 3, 4>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else if (use2Wg && allowPers) {
    if (k768 && K == 768) launch2Wg<128, 3, 768>(x8, w8, out8, T, K, Hd, scIn, scOut, perm64);
    else                  launch2Wg<128, 3, 0>(x8, w8, out8, T, K, Hd, scIn, scOut, perm64);
  }
  else if (pers && allowPers) launchPers<128, 4>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else                        launch<2, 128, 3, 2>(x8, w8, out8, T, K, Hd, scIn, scOut);
}
// the three-part widening (w8 from packUpW8(w, K, Hd, 3)): out8 = e4m3(silu(a) b u scOut)
inline void run3(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  static const bool pers = !(getenv("LF_UPSW90_PERS") && !atoi(getenv("LF_UPSW90_PERS")));
  if (pers && T > 448) launchPers<192, 3>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else                 launch<1, 96, 3, 3>(x8, w8, out8, T, K, Hd, scIn, scOut);
}

inline bool useF16(int T, int K, int Hd) {
  static const bool on = hopperKernels() && !(getenv("LF_UPSW90_F16") && !atoi(getenv("LF_UPSW90_F16")));
  return on && T >= 64 && K >= 64 && (K & 63) == 0 && Hd >= 64 && (Hd & 63) == 0;
}
inline const half* packUpW16(const half* w, int K, int Hd, int parts = 2, bool perm32 = false, int rnd = 0) {   // (rnd: wRound16's t, in the key)
  if (const int r2 = wRoundPrimeLate(rnd)) (void)packUpW16(w, K, Hd, parts, perm32, r2);
  static LF_TLS std::map<std::pair<const half*, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  const int key = parts * 2 + (perm32 ? 1 : 0) + 16 * rnd;   // (rnd < 2^10)
  auto& dst = cache[std::make_pair(w, key)];
  if (!dst) {
    PackStreamScope ps;
    const size_t tot = (size_t)parts * Hd * K;
    dst = wpool<half>(tot);
    packMark();
    packUpW16K<<<(unsigned)((tot + 255) / 256), 256, 0, ps.st>>>(w, dst, K, Hd, parts, perm32, rnd);
  }
  return dst;
}
inline void makeMap2D128F16(CUtensorMap* m, const void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols * 2 };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled f16 err %d\n", (int)r); lfExit(1); }
}
template <int BN, int ST>
inline void launchPersF16(const half* x, const half* w, half* out, int T, int K, int Hd) {
  constexpr int BM = 64, BK = 64, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK * 2 + BN * BK * 2) + 64 * HALF * 2 + 2 * ST * 8 + 1024;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwigluF16Pers1K<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  PParams p{};
  makeMap2D128F16(&p.tmX, x, T, K, BM, BK);
  makeMap2D128F16(&p.tmW, w, PARTS * Hd, K, BN, BK);
  makeMap2D128F16(&p.tmO, out, T, Hd, BM, HALF);
  static const int fast16 = !(getenv("AF3_UPSW_F16X2") && !atoi(getenv("AF3_UPSW_F16X2")));
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = 1.f; p.scOut = 1.f; p.fast16 = fast16;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const unsigned grid = (unsigned)std::min(p.numTiles, sms * 2);
  pdlLaunch(upSwigluF16Pers1K<BN, ST>, dim3(grid), dim3(256), smem, p);
}
template <int BN, int ST>
inline void launch2WgF16(const half* x, const half* w, half* out, int T, int K, int Hd) {
  constexpr int BM = 128, BK = 64, HALF = BN / 2;
  constexpr int smem = ST * (BM * BK * 2 + BN * BK * 2) + 2 * ST * 8 + 128;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwigluF16_2WgK<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  PParams p{};
  makeMap2D128F16(&p.tmX, x, T, K, BM, BK);
  makeMap2D128F16(&p.tmW, w, 2 * Hd, K, BN, BK);
  makeMap2D128F16(&p.tmO, out, T, Hd, 64, HALF);
  static const int fast16 = !(getenv("AF3_UPSW_F16X2") && !atoi(getenv("AF3_UPSW_F16X2")));
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = 1.f; p.scOut = 1.f; p.fast16 = fast16;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const dim3 grid((unsigned)p.mTiles, (unsigned)p.nTiles);
  pdlLaunch(upSwigluF16_2WgK<BN, ST>, grid, dim3(256), smem, p);
}
template <int ST, int KFIX = 0>
inline void launch2Wg256F16(const half* x, const half* w, half* out, int T, int K, int Hd, bool perm32 = false) {
  constexpr int BM = 128, BN = 256, BK = 64, HALF = 128;
  constexpr int smem = ST * (BM * BK * 2 + BN * BK * 2) + 128;
  static const bool useP522 = !(getenv("AF3_UPSW_P522") && !atoi(getenv("AF3_UPSW_P522")));
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  PParams p{};
  makeMap2D128F16(&p.tmX, x, T, K, BM, BK);
  makeMap2D128F16(&p.tmW, w, 2 * Hd, K, BN, BK);
  p.out8 = reinterpret_cast<uint8_t*>(out);
  static const int fast16 = !(getenv("AF3_UPSW_F16X2") && !atoi(getenv("AF3_UPSW_F16X2")));
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = 1.f; p.scOut = 1.f; p.fast16 = fast16;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  static const bool upHaccEnv = !(getenv("AF3_UP_HACC") && !atoi(getenv("AF3_UP_HACC")));
  const bool upHacc = upHaccEnv && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  static const bool up192_3wg = !(getenv("AF3_UP192_3WG") && !atoi(getenv("AF3_UP192_3WG")));
  static const bool up192x256 = !(getenv("AF3_192X256") && !atoi(getenv("AF3_192X256")));
  static const bool ws192x256 = !(getenv("AF3_WS192X256") && !atoi(getenv("AF3_WS192X256")));
  static const bool ws192 = !(getenv("AF3_WS192") && !atoi(getenv("AF3_WS192")));
  static const bool hyb1000 = !(getenv("AF3_HYB1000") && !atoi(getenv("AF3_HYB1000")));
  if (useP522 && sms >= 132 && p.numTiles > sms && fast16 && perm32 && upHacc) {
    const int m192 = (T + 191) / 192;
    const int w256 = (p.numTiles + sms - 1) / sms;
    // (fable #755: not where the 192x192 form below fits one round - see diffusion.cuh's QKV + gate dispatch. AF3_192_ONE=0: as before)
    static const bool one192 = !(getenv("AF3_192_ONE") && !atoi(getenv("AF3_192_ONE")));
    const bool fits192 = one192 && up192_3wg && (Hd % 96) == 0 && m192 * (Hd / 96) <= sms && 1 < w256;
    if (up192x256 && (Hd % 128) == 0 && !fits192) {
      const int n256 = Hd / 128;
      if (m192 * n256 <= sms) {
        constexpr int smem3 = 4 * (192 * BK * 2 + 256 * BK * 2) + 128;
        static_assert(smem3 <= 232448, "upSwigluF16_3Wg192x256K smem");
        PParams p3 = p;
        makeMap2D128F16(&p3.tmX, x, T, K, 96, BK);
        makeMap2D128F16(&p3.tmW, w, 2 * Hd, K, 128, BK);
        p3.mTiles = m192; p3.nTiles = n256; p3.numTiles = m192 * n256;
        static LF_TLS bool a3 = false;
        if (!a3) { CK(cudaFuncSetAttribute(upSwigluF16_3Wg192x256K<4, KFIX, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); a3 = true; }
        if constexpr (KFIX == 768) {
          static const bool fin = !(getenv("AF3_FIN_U") && !atoi(getenv("AF3_FIN_U")));     // (#1070: default on, =0 off)
          static LF_TLS bool aF = false;
          if (fin) {
            if (!aF) { CK(cudaFuncSetAttribute(upSwigluF16_3Wg192x256FinK<4, KFIX, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); aF = true; }
            static const bool clF = !(getenv("AF3_UP_CL12") && !atoi(getenv("AF3_UP_CL12")));
            if (clF && (n256 % 2) == 0) {
              cudaLaunchConfig_t cfg{};
              cfg.gridDim = dim3((unsigned)m192, (unsigned)n256); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem3; cfg.stream = STREAM;
              cudaLaunchAttribute at[2]{};
              at[0].id = cudaLaunchAttributeClusterDimension;
              at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 2; at[0].val.clusterDim.z = 1;
              at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
              cfg.numAttrs = pdlNow() ? 2 : 0; cfg.attrs = cfg.numAttrs ? at : nullptr;   // (one pdlNow a launch, #341)
              CK(cudaLaunchKernelEx(&cfg, upSwigluF16_3Wg192x256FinK<4, KFIX, 1>, p3));
            } else pdlLaunch(upSwigluF16_3Wg192x256FinK<4, KFIX, 1>, dim3((unsigned)m192, (unsigned)n256), dim3(384), smem3, p3);
            return;
          }
        }
        static const bool upCl12 = !(getenv("AF3_UP_CL12") && !atoi(getenv("AF3_UP_CL12")));
        if (upCl12 && (n256 % 2) == 0) {
          cudaLaunchConfig_t cfg{};
          cfg.gridDim = dim3((unsigned)m192, (unsigned)n256); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem3; cfg.stream = STREAM;
          cudaLaunchAttribute at[2]{};
          at[0].id = cudaLaunchAttributeClusterDimension;
          at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 2; at[0].val.clusterDim.z = 1;
          at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
          // pdlNow consumes the fresh-pack marker. A second check in pdlLaunch
          // could re-enable early W reads before PDL_WAIT.
          cfg.numAttrs = pdlNow() ? 2 : 0;
          cfg.attrs = cfg.numAttrs ? at : nullptr;
          CK(cudaLaunchKernelEx(&cfg, upSwigluF16_3Wg192x256K<4, KFIX, 1>, p3));
        } else {
          pdlLaunch(upSwigluF16_3Wg192x256K<4, KFIX, 1>, dim3((unsigned)m192, (unsigned)n256), dim3(384), smem3, p3);
        }
        return;
      }
    }
    if (up192_3wg && (Hd % 96) == 0) {
      const int n192 = Hd / 96;
      const int w192 = (m192 * n192 + sms - 1) / sms;
      if (w192 <= (af3W192Three() ? 3 : 2) && w192 < w256) {
        constexpr int smem3 = ST * (192 * BK * 2 + 192 * BK * 2) + 128;
        PParams p3 = p;
        makeMap2D128F16(&p3.tmX, x, T, K, 96, BK);
        makeMap2D128F16(&p3.tmW, w, 2 * Hd, K, 96, BK);
        p3.mTiles = m192; p3.nTiles = n192; p3.numTiles = m192 * n192;
        if (ws192 && KFIX == 768 && (af3W192Three() ? w192 >= 2 : w192 == 2)) {
          static LF_TLS bool aw192 = false;
          if (!aw192) { CK(cudaFuncSetAttribute(upSwigluF16_192WsPersistK<4, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); aw192 = true; }
          p3.K |= dTrim16(4) << 16;
          pdlLaunch(upSwigluF16_192WsPersistK<4, KFIX>, dim3((unsigned)std::min(p3.numTiles, sms)), dim3(512), smem3, p3);
          return;
        }
        static LF_TLS bool a3 = false;
        if (!a3) { CK(cudaFuncSetAttribute(upSwigluF16_3Wg192K<ST, KFIX, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); a3 = true; }
        pdlLaunch(upSwigluF16_3Wg192K<ST, KFIX, 1>, dim3((unsigned)m192, (unsigned)n192), dim3(384), smem3, p3);
        return;
      }
    }
    if (ws192x256 && (Hd % 128) == 0 && KFIX == 768) {
      const int n256 = Hd / 128;
      const int w192x256 = (m192 * n256 + sms - 1) / sms;
      if (w192x256 > 1 && 3 * w192x256 <= 2 * w256) {
        constexpr int smem3 = 4 * (192 * BK * 2 + 256 * BK * 2) + 128;
        static_assert(smem3 <= 232448, "upSwigluF16_192x256WsPersistK smem");
        PParams p3 = p;
        makeMap2D128F16(&p3.tmX, x, T, K, 96, BK);
        makeMap2D128F16(&p3.tmW, w, 2 * Hd, K, 128, BK);
        p3.mTiles = m192; p3.nTiles = n256; p3.numTiles = m192 * n256;
        static LF_TLS bool aw1 = false;
        if (!aw1) { CK(cudaFuncSetAttribute(upSwigluF16_192x256WsPersistK<4, KFIX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); aw1 = true; }
        p3.K |= dTrim16(4) << 16;
          pdlLaunch(upSwigluF16_192x256WsPersistK<4, KFIX, true>, dim3((unsigned)std::min(p3.numTiles, sms)), dim3(512), smem3, p3);
        return;
      }
    }
    if (hyb1000 && Hd == 1536 && KFIX == 768 && w256 >= 4) {
      // (#827: generalize 3*sms -> (w256-1)*sms; keeps wideRows*12 <= sms so 132-SM w256==5 adds m192=34,35 = L=1268..1344)
      static const bool hybGen = !(getenv("AF3_HYB_GEN") && !atoi(getenv("AF3_HYB_GEN")));
      const int wideRows = (16 * m192 - (hybGen ? (w256 - 1) : 3) * sms + 3) / 4;
      if (wideRows >= 1 && wideRows * 12 <= sms && m192 > wideRows) {
        constexpr int smem3 = 4 * (192 * BK * 2 + 256 * BK * 2) + 128;
        static_assert(smem3 <= 232448, "upSwigluF16_Hyb192_256WsPersistK smem");
        UpHybP ph{};
        makeMap2D128F16(&ph.tmX,    x, T, K, 96, BK);
        makeMap2D128F16(&ph.tmW256, w, 2 * Hd, K, 128, BK);
        makeMap2D128F16(&ph.tmW192, w, 2 * Hd, K, 96, BK);
        ph.out = out; ph.T = T; ph.Hd = Hd; ph.K = K; ph.wideRows = wideRows; ph.narRows = m192 - wideRows;
        static LF_TLS bool ah = false;
        if (!ah) { CK(cudaFuncSetAttribute(upSwigluF16_Hyb192_256WsPersistK<4, KFIX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); ah = true; }
        ph.K |= dTrim16(4) << 16;
          pdlLaunch(upSwigluF16_Hyb192_256WsPersistK<4, KFIX>, dim3((unsigned)sms), dim3(512), smem3, ph);
        return;
      }
    }
    if constexpr (KFIX == 768) {
      static const bool up1400Strip = !(getenv("AF3_UP16_1400") && !atoi(getenv("AF3_UP16_1400")));
      if (up1400Strip && Hd == 1536 && w256 == 5) {
        const int strips = sms / 12;
        if (strips >= 11 && T > 6720 && T <= strips * 640) {
          constexpr int smem3 = 4 * (192 * BK * 2 + 256 * BK * 2) + 128;
          static_assert(smem3 <= 232448, "upSwigluF16_Strip192_128WsPersistK smem");
          UpStrip16P ps{};
          makeMap2D128F16(&ps.tmX96, x, T, K, 96, BK);
          makeMap2D128F16(&ps.tmX64, x, T, K, 64, BK);
          makeMap2D128F16(&ps.tmW,   w, 2 * Hd, K, 128, BK);
          ps.out = out; ps.T = T; ps.Hd = Hd; ps.K = K; ps.strips = strips;
          static LF_TLS bool as = false;
          if (!as) { CK(cudaFuncSetAttribute(upSwigluF16_Strip192_128WsPersistK<4, 768>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem3)); as = true; }
          ps.K |= dTrim16(4) << 16;
          pdlLaunch(upSwigluF16_Strip192_128WsPersistK<4, 768>, dim3((unsigned)(strips * 12)), dim3(512), smem3, ps);
          return;
        }
      }
    }
  }
  if (useP522 && p.numTiles > sms) {
    static const bool up16Pp = !(getenv("AF3_UP16_PP") && !atoi(getenv("AF3_UP16_PP")));
    auto goUp16Ws = [&](auto fastTag, auto permTag, auto ppTag, auto haccTag) {
      constexpr bool F16 = decltype(fastTag)::value, PM = decltype(permTag)::value, PP = decltype(ppTag)::value, HA = decltype(haccTag)::value;
      static LF_TLS bool attr = false;
      if (!attr) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256WsPersistK<ST, KFIX, F16, PM, PP, HA>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
      pdlLaunch(upSwigluF16_2Wg256WsPersistK<ST, KFIX, F16, PM, PP, HA>, dim3((unsigned)sms), dim3(384), smem, p);
    };
    auto goUp16Mode = [&](auto fastTag, auto permTag) {
      constexpr bool F16 = decltype(fastTag)::value, PM = decltype(permTag)::value;
      const bool usePp = up16Pp && ST >= 4 && ((K >> 6) & 1) == 0;
      if constexpr (F16 && PM) {
        if (upHacc) {
          if (usePp) goUp16Ws(fastTag, permTag, std::true_type{},  std::true_type{});
          else       goUp16Ws(fastTag, permTag, std::false_type{}, std::true_type{});
          return;
        }
      }
      if (usePp) goUp16Ws(fastTag, permTag, std::true_type{},  std::false_type{});
      else       goUp16Ws(fastTag, permTag, std::false_type{}, std::false_type{});
    };
    if (fast16) {
      if (perm32) goUp16Mode(std::true_type{}, std::true_type{});
      else        goUp16Mode(std::true_type{}, std::false_type{});
    } else {
      if (perm32) goUp16Mode(std::false_type{}, std::true_type{});
      else        goUp16Mode(std::false_type{}, std::false_type{});
    }
    return;
  }
  const dim3 grid((unsigned)p.mTiles, (unsigned)p.nTiles);
  if (fast16) {
    if (perm32) {
      static const int upPreW = getenv("AF3_UP_PREW") ? atoi(getenv("AF3_UP_PREW")) : 1;
      static const bool up192 = !(getenv("AF3_UP192") && !atoi(getenv("AF3_UP192")));
      if (short132UpF16On(T, KFIX, Hd, sms)) {
        toma_short90::launchUpSwigluF16_64x192(x, w, out, T, pdlNow(), STREAM);
        return;
      }
      if (upHacc && up192 && (Hd % 96) == 0 && p.mTiles * (Hd / 96) <= sms && p.mTiles * (Hd / 96) > p.numTiles) {
        constexpr int smem192 = ST * (BM * BK * 2 + 192 * BK * 2) + 128;
        PParams p192 = p;
        makeMap2D128F16(&p192.tmW, w, 2 * Hd, K, 96, BK);
        p192.nTiles = Hd / 96; p192.numTiles = p192.mTiles * p192.nTiles;
        static LF_TLS bool a192 = false;
        if (!a192) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg192K<ST, KFIX, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem192)); a192 = true; }
        pdlLaunch(upSwigluF16_2Wg192K<ST, KFIX, 1>, dim3((unsigned)p192.mTiles, (unsigned)p192.nTiles), dim3(256), smem192, p192);
        return;
      }
      if (upHacc) {
        if constexpr (ST == 4) {
          if (upPreW == 1) {
            static LF_TLS bool a1h = false;
            if (!a1h) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, true, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1h = true; }
            pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, true, true, 1>, grid, dim3(256), smem, p);
            return;
          } else if (upPreW == 2) {
            static LF_TLS bool a2h = false;
            if (!a2h) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, true, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a2h = true; }
            pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, true, true, 2>, grid, dim3(256), smem, p);
            return;
          }
        }
        static LF_TLS bool attrFph = false;
        if (!attrFph) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrFph = true; }
        pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, true, true>, grid, dim3(256), smem, p);
        return;
      }
      if constexpr (ST == 4) {
        if (upPreW == 1) {
          static LF_TLS bool a1 = false;
          if (!a1) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, true, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); a1 = true; }
          pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, true, false, 1>, grid, dim3(256), smem, p);
          return;
        }
      }
      static LF_TLS bool attrFp = false;
      if (!attrFp) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrFp = true; }
      pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, true>, grid, dim3(256), smem, p);
    } else {
      static LF_TLS bool attrF = false;
      if (!attrF) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrF = true; }
      pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, true, false>, grid, dim3(256), smem, p);
    }
    return;
  }
  if (perm32) {
    static LF_TLS bool attrSp = false;
    if (!attrSp) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSp = true; }
    pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, false, true>, grid, dim3(256), smem, p);
  } else {
    static LF_TLS bool attrSet = false;
    if (!attrSet) { CK(cudaFuncSetAttribute(upSwigluF16_2Wg256K<ST, KFIX, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attrSet = true; }
    pdlLaunch(upSwigluF16_2Wg256K<ST, KFIX, false, false>, grid, dim3(256), smem, p);
  }
}
inline void runF16(const half* x, const half* w, half* out, int T, int K, int Hd, bool perm32 = false) {
  static const bool use2Wg = !(getenv("AF3_UPSW_2WG") && !atoi(getenv("AF3_UPSW_2WG")));
  static const bool use256 = !(getenv("AF3_UPSW_N256") && !atoi(getenv("AF3_UPSW_N256")));
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool shortOk = perm32 && short132UpF16On(T, K, Hd, sms);
  if (use2Wg && use256 && (Hd & 127) == 0 && (((uintptr_t)out & 15) == 0) &&
      (shortOk || (T > 448 && ((T + 127) / 128) * (Hd / 128) >= up256FillMin(sms)))) {
    if (K == 768) launch2Wg256F16<4, 768>(x, w, out, T, K, Hd, perm32);
    else          launch2Wg256F16<4, 0>(x, w, out, T, K, Hd, perm32);
  }
  else if (use2Wg && T > 448) launch2WgF16<128, 3>(x, w, out, T, K, Hd);
  else                        launchPersF16<128, 4>(x, w, out, T, K, Hd);
}
inline void runF16_3(const half* x, const half* w, half* out, int T, int K, int Hd) {
  launchPersF16<192, 3>(x, w, out, T, K, Hd);
}

} // namespace upsw90
