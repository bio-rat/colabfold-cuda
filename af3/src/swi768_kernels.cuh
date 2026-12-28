// Hopper SM90 specialized K=768 / Hd=768 kernels for AF3_SWI768=1 (included via swi768_impl.cuh into af3.cu TU).
// - swiUpE8_64x192K: 1-WG BM=64 BN=192 BK=128 ST=6 FP8 UpSwiGLU (128 CTAs at L=200, 0 K-refills)
// - swiUpF16_64x192K: 1-WG BM=64 BN=192 BK=64 ST=6 FP16 UpSwiGLU (128 CTAs at L=200, QGMMA=0)
// - swiFp8Down768BiasK: FP8 K=768 DownProj with device-side alpha + fused db2 bias (0 host sync, 0 addDb2 launch)
// - swiF16Down768BiasK: FP16 K=768 DownProj (QGMMA=0) with fused db2 bias + optional FUSE_RES into DT_ACT_BF16
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace swi768k {

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                              const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                              CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeFn tmaEncoder() {
  static thread_local EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || !p || q != cudaDriverEntryPointSuccess) {
      fprintf(stderr, "[SWI768] cuTensorMapEncodeTiled lookup failed\n");
      std::exit(1);
    }
    fn = (EncodeFn)p;
  }
  return fn;
}

inline void makeMap2D128(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                         int cols, int rows, size_t strideBytes, int boxC, int boxR) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)strideBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tmaEncoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "[SWI768] cuTensorMapEncodeTiled err %d\n", (int)r);
    std::exit(1);
  }
}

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
__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ uint32_t hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t hadd2_u32(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t exp_carry2(uint32_t h2) {
  return (h2 & 0x7c007c00u) + 0x04000400u;
}
__device__ __forceinline__ void pdl_wait()    { asm volatile("griddepcontrol.wait;\n"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n"); }

// --- FP8 WGMMA atoms ---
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

// --- FP16 WGMMA atoms (QGMMA=0!) ---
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
template <int SD> __device__ __forceinline__ void wgmma_f16h_n96(uint32_t (&d)[24], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23])
      : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23])
      : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16h_n192(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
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
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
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
template <int SD> __device__ __forceinline__ void wgmma_f16h_n256(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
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
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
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

__device__ __forceinline__ int fuseRowTok(int row, int period) {
  int tok = row;
  const int p2 = period << 1;
  if (tok >= p2) tok -= p2;
  if (tok >= p2) tok -= p2;
  if (tok >= period) tok -= period;
  return tok;
}
__device__ __forceinline__ uint4 fuseLdAct(const half* ap, uint64_t aPol) {
  uint4 u;
  asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ap), "l"(aPol) : "memory");
  return u;
}
__device__ __forceinline__ void fuseStAct(half* ap, uint4 u, uint64_t aPol) {
  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(ap), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "l"(aPol) : "memory");
}
__device__ __forceinline__ __half2 leafMaxAbs2(uint32_t a, uint32_t b) {
  __half2 r;
  asm("max.xorsign.abs.f16x2 %0, %1, %2;\n" : "=r"(*reinterpret_cast<uint32_t*>(&r)) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ __half2 stepMaxAbs2(__half2 m, uint32_t a, uint32_t b) {
  __half2 t = leafMaxAbs2(a, b);
  __half2 r;
  asm("max.xorsign.abs.f16x2 %0, %1, %2;\n" : "=r"(*reinterpret_cast<uint32_t*>(&r))
      : "r"(*reinterpret_cast<const uint32_t*>(&m)), "r"(*reinterpret_cast<const uint32_t*>(&t)));
  return r;
}
__device__ __forceinline__ uint32_t fuseSigmU32(uint32_t raw, __half2 h05, __half2 h05_64) {
  __half2 hx = __hmul2(*reinterpret_cast<const __half2*>(&raw), h05);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
  __half2 r = __hfma2(h05_64, *reinterpret_cast<const __half2*>(&t), h05_64);
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void swiFuseBiasOne(const uint32_t* acc, int gg, int o, half* aRow,
                                               uint4 a, uint4 gv, uint4 bv, __half2& mx, bool first,
                                               __half2 h05, __half2 h05_64, uint64_t aPol) {
  const int b = gg * 8;
  const uint32_t w0 = hadd2_u32(acc[b + o + 0], bv.x);
  const uint32_t w1 = hadd2_u32(acc[b + o + 2], bv.y);
  const uint32_t w2 = hadd2_u32(acc[b + o + 4], bv.z);
  const uint32_t w3 = hadd2_u32(acc[b + o + 6], bv.w);
  if (first) { mx = leafMaxAbs2(w0, w1); mx = stepMaxAbs2(mx, w2, w3); }
  else       { mx = stepMaxAbs2(mx, w0, w1); mx = stepMaxAbs2(mx, w2, w3); }
  a.x = hfma2_u32(w0, fuseSigmU32(gv.x, h05, h05_64), a.x);
  a.y = hfma2_u32(w1, fuseSigmU32(gv.y, h05, h05_64), a.y);
  a.z = hfma2_u32(w2, fuseSigmU32(gv.z, h05, h05_64), a.z);
  a.w = hfma2_u32(w3, fuseSigmU32(gv.w, h05, h05_64), a.w);
  fuseStAct(aRow + gg * 32, a, aPol);
}
#endif

// =========================================================================
// 1) Short-L 1-WG BM=64 BN=192 FP8 UpSwiGLU (K=768, Hd=768, ST=6 -> 0 refills!)
//    16 x 8 = 128 CTAs at L=200 (T=1000) -> 97% SM fill, halves work/SM vs BM=128
// =========================================================================
struct Up64P {
  CUtensorMap tmX, tmW;
  void* out;
  int T;
  float scIn, scOut;
};

__global__ void __launch_bounds__(128, 1)
swiUpE8_64x192K(const __grid_constant__ Up64P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 192, BK = 128, ST = 6;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(bars + s, 1);
    }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mbar_expect(bars + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
    }
  }
  __syncthreads();
  pdl_wait();
  pdl_trigger();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = 4; s < ST; ++s) {
      mbar_expect(bars + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[96];
#pragma unroll
  for (int ch = 0; ch < 6; ++ch) {
    mbar_wait(bars + ch, 0);
    const uint64_t da = dA0 + (uint64_t)(ch * (AB >> 4));
    const uint64_t db = dB0 + (uint64_t)(ch * (BB >> 4));
    wgmma_fence();
    if (ch == 0) wgmma_fp8_n192<0>(acc, da, db);
    else         wgmma_fp8_n192<1>(acc, da, db);
    wgmma_fp8_n192<1>(acc, da + 2ull, db + 2ull);
    wgmma_fp8_n192<1>(acc, da + 4ull, db + 4ull);
    wgmma_fp8_n192<1>(acc, da + 6ull, db + 6ull);
    wgmma_commit();
  }
  wgmma_wait<0>();

  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
  const float hs = 0.5f * p.scIn, cc = 0.5f * p.scIn * p.scIn * p.scOut;
  auto sv = [&](float x, float v) -> float {
    float th;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs));
    const float xc = x * cc;
    return fmaf(th, xc, xc) * v;
  };
  uint8_t* out8 = reinterpret_cast<uint8_t*>(p.out);
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.T) {
      uint8_t* dst = out8 + (size_t)row * 768 + outN0;
      const uint16_t p0 = pack_e4m3x2(sv(acc[0+o],  acc[4+o]),  sv(acc[0+o+1],  acc[4+o+1]));
      const uint16_t p1 = pack_e4m3x2(sv(acc[8+o],  acc[12+o]), sv(acc[8+o+1],  acc[12+o+1]));
      const uint16_t p2 = pack_e4m3x2(sv(acc[16+o], acc[20+o]), sv(acc[16+o+1], acc[20+o+1]));
      const uint16_t p3 = pack_e4m3x2(sv(acc[24+o], acc[28+o]), sv(acc[24+o+1], acc[28+o+1]));
      const uint16_t q0 = pack_e4m3x2(sv(acc[32+o], acc[36+o]), sv(acc[32+o+1], acc[36+o+1]));
      const uint16_t q1 = pack_e4m3x2(sv(acc[40+o], acc[44+o]), sv(acc[40+o+1], acc[44+o+1]));
      const uint16_t q2 = pack_e4m3x2(sv(acc[48+o], acc[52+o]), sv(acc[48+o+1], acc[52+o+1]));
      const uint16_t q3 = pack_e4m3x2(sv(acc[56+o], acc[60+o]), sv(acc[56+o+1], acc[60+o+1]));
      *reinterpret_cast<uint4*>(dst + tig * 16) = make_uint4(
          (uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16),
          (uint32_t)q0 | ((uint32_t)q1 << 16), (uint32_t)q2 | ((uint32_t)q3 << 16));
      const uint16_t t0 = pack_e4m3x2(sv(acc[64+o], acc[68+o]), sv(acc[64+o+1], acc[68+o+1]));
      const uint16_t t1 = pack_e4m3x2(sv(acc[72+o], acc[76+o]), sv(acc[72+o+1], acc[76+o+1]));
      const uint16_t t2 = pack_e4m3x2(sv(acc[80+o], acc[84+o]), sv(acc[80+o+1], acc[84+o+1]));
      const uint16_t t3 = pack_e4m3x2(sv(acc[88+o], acc[92+o]), sv(acc[88+o+1], acc[92+o+1]));
      *reinterpret_cast<uint2*>(dst + 64 + tig * 8) = make_uint2(
          (uint32_t)t0 | ((uint32_t)t1 << 16), (uint32_t)t2 | ((uint32_t)t3 << 16));
    }
  }
#endif
}

// =========================================================================
// 2) Short-L 1-WG BM=64 BN=192 FP16 UpSwiGLU (K=768, Hd=768, ST=6, QGMMA=0!)
//    16 x 8 = 128 CTAs at L=200 (T=1008) -> 97% SM fill, halves work/SM vs 2Wg192
// =========================================================================
__global__ void __launch_bounds__(128, 1)
swiUpF16_64x192K(const __grid_constant__ Up64P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 192, BK = 64, ST = 6, HALF = 96;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = (int)blockIdx.x * BM, c0 = (int)blockIdx.y * HALF, n0 = (int)blockIdx.y * BN;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mbar_expect(bars + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
    }
  }
  __syncthreads();
  pdl_wait();
  pdl_trigger();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
#pragma unroll
    for (int s = 4; s < ST; ++s) {
      mbar_expect(bars + s, SB);
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
  }
  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  uint32_t accH[48];
  mbar_wait(bars + 0, 0);
  wgmma_fence();
  wgmma_f16h_n192<0>(accH, dA0, dB0);
  wgmma_f16h_n192<1>(accH, dA0 + 2ull, dB0 + 2ull);
  wgmma_f16h_n192<1>(accH, dA0 + 4ull, dB0 + 4ull);
  wgmma_f16h_n192<1>(accH, dA0 + 6ull, dB0 + 6ull);
  wgmma_commit();
#pragma unroll 4
  for (int ch = 1; ch < 12; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint64_t da = dA0 + (uint64_t)(cur * (AB >> 4));
    const uint64_t db = dB0 + (uint64_t)(cur * (BB >> 4));
    wgmma_fence();
    wgmma_f16h_n192<1>(accH, da, db);
    wgmma_f16h_n192<1>(accH, da + 2ull, db + 2ull);
    wgmma_f16h_n192<1>(accH, da + 4ull, db + 4ull);
    wgmma_f16h_n192<1>(accH, da + 6ull, db + 6ull);
    wgmma_commit();
    if (nxtCh < 12) {
      wgmma_wait<1>();
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        tma_load_2d(sB + rs * BB + 96 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 96);
        tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
      }
    }
  }
  wgmma_wait<0>();

  half* out = reinterpret_cast<half*>(p.out);
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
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
      half* dst = out + (size_t)row * 768 + c0 + tig * 8;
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

// =========================================================================
// 3) Fused Biased FP8 K=768 DownProj (device-side invW2Scale + fused db2!)
// =========================================================================
struct DownFp8P {
  CUtensorMap tmX, tmW;
  half* out;
  const half* db2;
  const float* invW2ScalePtr;
  unsigned* pvOvf;
  int M, liveM;
  float invDownScale;
};

template <int NW, int BN, int ST, bool HACC8 = false>
__global__ void __launch_bounds__(128 * NW, 1)
swiFp8Down768BiasK(const __grid_constant__ DownFp8P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(NW == 1 || NW == 2 || NW == 3, "swiFp8Down768BiasK NW");
  static_assert(BN == 96 || BN == 192 || BN == 256, "swiFp8Down768BiasK BN");
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (NW > 1 ? (int)blockIdx.y : (int)blockIdx.x) * BM;
  const int n0 = (NW > 1 ? (int)blockIdx.x : (int)blockIdx.y) * BN;
  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96 || BN == 256) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK, &p.tmW, bars + s, ch * BK, n0 + 96);
    }
  };
  auto loadA = [&](int s, int ch) {
    if constexpr (NW <= 2) {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    } else {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK, &p.tmX, bars + s, ch * BK, m0 + 96);
    }
  };
  constexpr int PRE_W = (NW == 1) ? 4 : 1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      mbar_expect(bars + s, SB);
      loadB(s, s);
    }
  }
  pdl_wait();
  pdl_trigger();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < 6) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
        loadA(s, s);
      }
    }
  }
  __syncthreads();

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
      if constexpr (BN == 192) {
        wgmma_fp8_n192_h<SD>(accH, dA, dB);
        wgmma_fp8_n192_h<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_fp8_n192_h<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_fp8_n192_h<1> (accH, dA + 6ull, dB + 6ull);
      } else {
        const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
        wgmma_fp8_n128_h<SD>(accH,  dA, dB);
        wgmma_fp8_n128_h<SD>(acc1H, dA, dB1);
        wgmma_fp8_n128_h<1> (accH,  dA + 2ull, dB  + 2ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 2ull, dB1 + 2ull);
        wgmma_fp8_n128_h<1> (accH,  dA + 4ull, dB  + 4ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 4ull, dB1 + 4ull);
        wgmma_fp8_n128_h<1> (accH,  dA + 6ull, dB  + 6ull);
        wgmma_fp8_n128_h<1> (acc1H, dA + 6ull, dB1 + 6ull);
      }
    } else {
      if constexpr (BN == 96) {
        wgmma_fp8_n96<SD>(acc, dA, dB);
        wgmma_fp8_n96<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_fp8_n96<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_fp8_n96<1> (acc, dA + 6ull, dB + 6ull);
      } else if constexpr (BN == 192) {
        wgmma_fp8_n192<SD>(acc, dA, dB);
        wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
        wgmma_fp8_n128<SD>(acc,  dA, dB);
        wgmma_fp8_n128<SD>(acc1, dA, dB1);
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
#pragma unroll
  for (int ch = 1; ch < 6; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if constexpr (ST < 6) {
      if (nxtCh < 6) {
        wgmma_wait<1>();
        if constexpr (NW > 1) { __syncthreads(); }
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          loadA(rs, nxtCh);
        }
      }
    }
  }
  wgmma_wait<0>();

  const float alpha = p.invDownScale * __ldg(p.invW2ScalePtr);
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  constexpr int NG = BN / 32;

  if constexpr (HACC8) {
    const int lm = (p.liveM > 0 && p.liveM < p.M) ? p.liveM : p.M;
    uint32_t ovfBits = 0u;
    if constexpr (BN == 256) {
      if (r0 < lm) {
#pragma unroll
        for (int j = 0; j < 32; j += 2) ovfBits |= exp_carry2(accH[j]) | exp_carry2(acc1H[j]);
      }
      if (r1 < lm) {
#pragma unroll
        for (int j = 1; j < 32; j += 2) ovfBits |= exp_carry2(accH[j]) | exp_carry2(acc1H[j]);
      }
    } else {
      if (r0 < lm) {
#pragma unroll
        for (int j = 0; j < (ACCN / 2); j += 2) ovfBits |= exp_carry2(accH[j]);
      }
      if (r1 < lm) {
#pragma unroll
        for (int j = 1; j < (ACCN / 2); j += 2) ovfBits |= exp_carry2(accH[j]);
      }
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    }
    const uint32_t aH2 = pack_h2(alpha, alpha);
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(p.db2 + n0 + gg * 32 + tig * 8));
      const uint32_t* srcA = (BN == 256 && gg >= 4) ? acc1H : accH;
      const int bh = ((BN == 256 && gg >= 4) ? (gg - 4) : gg) * 8;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 1 : 0;
        if (row < p.M) {
          const uint32_t w0 = hfma2_u32(srcA[bh+o+0], aH2, bv.x);
          const uint32_t w1 = hfma2_u32(srcA[bh+o+2], aH2, bv.y);
          const uint32_t w2 = hfma2_u32(srcA[bh+o+4], aH2, bv.z);
          const uint32_t w3 = hfma2_u32(srcA[bh+o+6], aH2, bv.w);
          *reinterpret_cast<uint4*>(p.out + (size_t)row * 768 + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  } else {
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(p.db2 + n0 + gg * 32 + tig * 8));
      const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bv.x));
      const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bv.y));
      const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&bv.z));
      const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&bv.w));
      const float* srcA = (BN == 256 && gg >= 4) ? acc1 : acc;
      const int b = ((BN == 256 && gg >= 4) ? (gg - 4) : gg) * 16;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.M) {
          const uint32_t w0 = pack_h2(fmaf(srcA[b+o+0],  alpha, b0.x), fmaf(srcA[b+o+1],  alpha, b0.y));
          const uint32_t w1 = pack_h2(fmaf(srcA[b+o+4],  alpha, b1.x), fmaf(srcA[b+o+5],  alpha, b1.y));
          const uint32_t w2 = pack_h2(fmaf(srcA[b+o+8],  alpha, b2.x), fmaf(srcA[b+o+9],  alpha, b2.y));
          const uint32_t w3 = pack_h2(fmaf(srcA[b+o+12], alpha, b3.x), fmaf(srcA[b+o+13], alpha, b3.y));
          *reinterpret_cast<uint4*>(p.out + (size_t)row * 768 + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

// =========================================================================
// 4) Fused Biased FP16 K=768 DownProj (QGMMA=0!, optional FUSE_RES!)
// =========================================================================
struct DownF16P {
  CUtensorMap tmX, tmW;
  half* out;
  const half* db2;
  unsigned* pvOvf;
  // FuseRes fields (used only when FUSE_RES=true)
  half* act;
  const half* gate;
  const unsigned long long* dtOff;
  uint64_t aProp;
  int M, liveM, ldg, period;
};

template <int NW, int BN, int ST, bool HACC, bool FUSE_RES = false>
__global__ void __launch_bounds__(128 * NW, 1)
swiF16Down768BiasK(const __grid_constant__ DownF16P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(NW == 1 || NW == 2 || NW == 3, "swiF16Down768BiasK NW");
  static_assert(BN == 96 || BN == 192 || BN == 256, "swiF16Down768BiasK BN");
  static_assert(!FUSE_RES || HACC, "FUSE_RES requires HACC");
  constexpr int BM = 64 * NW, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (NW > 1 ? (int)blockIdx.y : (int)blockIdx.x) * BM;
  const int n0 = (NW > 1 ? (int)blockIdx.x : (int)blockIdx.y) * BN;
  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96 || BN == 256) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, ch * BK, n0 + 96);
    }
  };
  auto loadA = [&](int s, int ch) {
    if constexpr (NW <= 2) {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    } else {
      tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
      tma_load_2d(sA + s * AB + 96 * BK * 2, &p.tmX, bars + s, ch * BK, m0 + 96);
    }
  };
  constexpr int PRE_W = (NW == 1) ? 4 : (BN == 96 ? 3 : 1);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      mbar_expect(bars + s, SB);
      loadB(s, s);
    }
  }
  pdl_wait();
  pdl_trigger();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      mbar_expect(bars + s, SB);
      loadB(s, s);
      loadA(s, s);
    }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)__shfl_sync(~0u, wg, 0) * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  constexpr int ACCN = BN / 2;
  using AccT = std::conditional_t<HACC, uint32_t[ACCN / 2], float[ACCN]>;
  AccT acc;

  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      if constexpr (BN == 96) {
        wgmma_f16h_n96<SD>(acc, dA, dB);
        wgmma_f16h_n96<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16h_n96<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16h_n96<1> (acc, dA + 6ull, dB + 6ull);
      } else if constexpr (BN == 192) {
        wgmma_f16h_n192<SD>(acc, dA, dB);
        wgmma_f16h_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16h_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16h_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16h_n256<SD>(acc, dA, dB);
        wgmma_f16h_n256<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16h_n256<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16h_n256<1> (acc, dA + 6ull, dB + 6ull);
      }
    } else {
      if constexpr (BN == 96) {
        wgmma_f16_n96<SD>(acc, dA, dB);
        wgmma_f16_n96<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n96<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n96<1> (acc, dA + 6ull, dB + 6ull);
      } else if constexpr (BN == 192) {
        wgmma_f16_n192<SD>(acc, dA, dB);
        wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16_n256<SD>(acc, dA, dB);
        wgmma_f16_n256<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n256<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n256<1> (acc, dA + 6ull, dB + 6ull);
      }
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
#pragma unroll 4
  for (int ch = 1; ch < 12; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxtCh < 12) {
      wgmma_wait<1>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rs = oldCh % ST;
        mbar_expect(bars + rs, SB);
        loadB(rs, nxtCh);
        loadA(rs, nxtCh);
      }
    }
  }

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  constexpr int NG = BN / 32;

  if constexpr (FUSE_RES && HACC) {
    constexpr int MLP = (NW == 2 && BN == 256) ? 4 : 2;
    constexpr int NC = NG / MLP;
    uint64_t aPol = 0;
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(p.aProp));
    const half* gateBase = p.gate + (p.dtOff ? p.dtOff[1] : 0ull);
    const __half2 h05 = __float2half2_rn(0.5f), h05_64 = __float2half2_rn(0.5f / 64.f);
    const bool ok0 = r0 < p.liveM, ok1 = r1 < p.liveM;
    half* act0 = ok0 ? p.act + (size_t)r0 * 768 + n0 + tig * 8 : nullptr;
    half* act1 = ok1 ? p.act + (size_t)r1 * 768 + n0 + tig * 8 : nullptr;
    const half* gate0 = ok0 ? gateBase + (size_t)fuseRowTok(r0, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    const half* gate1 = ok1 ? gateBase + (size_t)fuseRowTok(r1, p.period) * (unsigned)p.ldg + n0 + tig * 8 : nullptr;
    const half* dbBase = p.db2 + n0 + tig * 8;

    uint4 pa[MLP], pg[MLP];
    if (ok0) {
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        pa[k] = fuseLdAct(act0 + k * 32, aPol);
        pg[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + k * 32));
      }
    }
    wgmma_wait<0>();
    uint32_t ovfBits = 0u;
    if (ok0) {
      __half2 mx0{};
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        uint4 na[MLP], ng[MLP];
        if (c + 1 < NC) {
          const int off = (c + 1) * MLP * 32;
#pragma unroll
          for (int k = 0; k < MLP; ++k) {
            na[k] = fuseLdAct(act0 + off + k * 32, aPol);
            ng[k] = __ldca(reinterpret_cast<const uint4*>(gate0 + off + k * 32));
          }
        } else if (ok1) {
#pragma unroll
          for (int k = 0; k < MLP; ++k) {
            na[k] = fuseLdAct(act1 + k * 32, aPol);
            ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + k * 32));
          }
        }
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          const int gg = c * MLP + k;
          const uint4 bv = __ldg(reinterpret_cast<const uint4*>(dbBase + gg * 32));
          swiFuseBiasOne(acc, gg, 0, act0, pa[k], pg[k], bv, mx0, (c == 0 && k == 0), h05, h05_64, aPol);
        }
        if (c + 1 < NC || ok1) {
#pragma unroll
          for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
        }
      }
      ovfBits |= exp_carry2(*reinterpret_cast<const uint32_t*>(&mx0));
    } else if (ok1) {
#pragma unroll
      for (int k = 0; k < MLP; ++k) {
        pa[k] = fuseLdAct(act1 + k * 32, aPol);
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
            na[k] = fuseLdAct(act1 + off + k * 32, aPol);
            ng[k] = __ldca(reinterpret_cast<const uint4*>(gate1 + off + k * 32));
          }
        }
#pragma unroll
        for (int k = 0; k < MLP; ++k) {
          const int gg = c * MLP + k;
          const uint4 bv = __ldg(reinterpret_cast<const uint4*>(dbBase + gg * 32));
          swiFuseBiasOne(acc, gg, 1, act1, pa[k], pg[k], bv, mx1, (c == 0 && k == 0), h05, h05_64, aPol);
        }
        if (c + 1 < NC) {
#pragma unroll
          for (int k = 0; k < MLP; ++k) { pa[k] = na[k]; pg[k] = ng[k]; }
        }
      }
      ovfBits |= exp_carry2(*reinterpret_cast<const uint32_t*>(&mx1));
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    }
  } else if constexpr (HACC) {
    wgmma_wait<0>();
    uint32_t ovfBits = 0u;
    const int lm = (p.liveM > 0 && p.liveM < p.M) ? p.liveM : p.M;
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(p.db2 + n0 + gg * 32 + tig * 8));
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 1 : 0;
        if (row < p.M) {
          const uint32_t w0 = hadd2_u32(acc[b+o+0], bv.x);
          const uint32_t w1 = hadd2_u32(acc[b+o+2], bv.y);
          const uint32_t w2 = hadd2_u32(acc[b+o+4], bv.z);
          const uint32_t w3 = hadd2_u32(acc[b+o+6], bv.w);
          if (row < lm) ovfBits |= exp_carry2(w0) | exp_carry2(w1) | exp_carry2(w2) | exp_carry2(w3);
          *reinterpret_cast<uint4*>(p.out + (size_t)row * 768 + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    }
  } else {
    wgmma_wait<0>();
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 16;
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(p.db2 + n0 + gg * 32 + tig * 8));
      const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bv.x));
      const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bv.y));
      const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&bv.z));
      const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&bv.w));
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        if (row < p.M) {
          const uint32_t w0 = pack_h2(acc[b+o+0] + b0.x,  acc[b+o+1] + b0.y);
          const uint32_t w1 = pack_h2(acc[b+o+4] + b1.x,  acc[b+o+5] + b1.y);
          const uint32_t w2 = pack_h2(acc[b+o+8] + b2.x,  acc[b+o+9] + b2.y);
          const uint32_t w3 = pack_h2(acc[b+o+12] + b3.x, acc[b+o+13] + b3.y);
          *reinterpret_cast<uint4*>(p.out + (size_t)row * 768 + n0 + gg * 32 + tig * 8) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

} // namespace swi768k
