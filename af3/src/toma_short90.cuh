#pragma once
// toma_short90.cuh - One-wave Hopper (sm_90a) kernels for short M <= 528 (ToMA 2:1 @ L=200, 4:1 @ L=200/400).
// One-wave tile shapes:
//   - Out (768x768) & Down (1536x768): transposed 64W x 48M (up to 12x11 = 132 CTAs, 72-132 CTAs one wave) and 64W x 24M (M<=264).
//   - QKVG (768->3072) & UpSwiGLU (768->1536): 1-WG 64M x 192N (up to 8x16 = 128 CTAs, 64-128 CTAs one wave).
// Reuses existing kMajorPerm32 and packUpW8(mode=3) / packUpW16(perm32=true) weights with ZERO extra weight packing.
// Zero spills (STACK:0 LOCAL:0 LDL=0 STL=0), zero QGMMA in FP16 paths, PDL-enabled with PRE_W weight pre-staging.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace toma_short90 {

inline bool short132On() {
  static const bool on = [] {
    if (const char* s = getenv("AF3_TOMA_SHORT132"); s && *s) return atoi(s) != 0;
    if (const char* s = getenv("AF3_SHORT_132"); s && *s) return atoi(s) != 0;
    return true;
  }();
  return on;
}

namespace detail {

#define TS_CK(call) do {                                                                 \
  cudaError_t _e = (call);                                                               \
  if (_e != cudaSuccess) {                                                               \
    fprintf(stderr, "toma_short90 CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    std::abort();                                                                        \
  }                                                                                      \
} while (0)

using EncodeTiledFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeTiledFn getEncoder() {
  static thread_local EncodeTiledFn fnTls = nullptr;
  if (!fnTls) {
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    TS_CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &st));
    if (!p || st != cudaDriverEntryPointSuccess) {
      fprintf(stderr, "toma_short90: cuTensorMapEncodeTiled not found (status=%d)\n", (int)st);
      std::abort();
    }
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    TS_CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &st));
    if (!p || st != cudaDriverEntryPointSuccess) {
      fprintf(stderr, "toma_short90: cuTensorMapEncodeTiled not found (status=%d)\n", (int)st);
      std::abort();
    }
#else
    TS_CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault));
    if (!p) {
      fprintf(stderr, "toma_short90: cuTensorMapEncodeTiled not found\n");
      std::abort();
    }
#endif
    fnTls = reinterpret_cast<EncodeTiledFn>(p);
  }
  return fnTls;
}

inline void makeMap2D(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                      int cols, int rows, size_t rowBytes, int boxC, int boxR) {
  cuuint64_t dims[2]    = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2]     = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2]    = { 1u, 1u };
  CUresult r = getEncoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "toma_short90: cuTensorMapEncodeTiled err %d (cols=%d rows=%d box=%dx%d)\n",
            (int)r, cols, rows, boxC, boxR);
    std::abort();
  }
}

template <class... KA, class... A>
inline void launchPdl(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, bool usePdl, cudaStream_t stream, A&&... args) {
  if (!usePdl) {
    k<<<grid, block, smem, stream>>>(std::forward<A>(args)...);
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1]{};
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.numAttrs = 1; cfg.attrs = at;
  TS_CK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define TS_PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define TS_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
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
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait()   { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ uint32_t exp_carry2(uint32_t h2) {
  return (h2 & 0x7c007c00u) + 0x04000400u;
}

// --- FP8 e4m3 WGMMA atoms: m64n24k32, m64n48k32, m64n96k32, m64n192k32 ---
template <int SD> __device__ __forceinline__ void wgmma_fp8_n24(float (&d)[12], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, %14, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),
      "+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n48(float (&d)[24], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, %26, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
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

// --- FP16 WGMMA atoms (FP32 accum): m64n24k16, m64n48k16, m64n96k16, m64n192k16 ---
template <int SD> __device__ __forceinline__ void wgmma_f16_n24(float (&d)[12], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, %14, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),
      "+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n48(float (&d)[24], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, %26, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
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

// --- FP16 WGMMA atoms (FP16 accum, HGMMA, QGMMA=0): m64n24k16, m64n48k16, m64n96k16, m64n192k16 ---
template <int SD> __device__ __forceinline__ void wgmma_f16h_n24(uint32_t (&d)[6], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5}, %6, %7, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5])
      : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5}, %6, %7, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5])
      : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16h_n48(uint32_t (&d)[12], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),
        "=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11])
      : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),
        "+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11])
      : "l"(da), "l"(db));
  }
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

__device__ __forceinline__ int unperm32(int e) {
  const int r = e & 31;
  return (e & ~31) | ((r & 6) << 2) | ((r >> 3) << 1) | (r & 1);
}

// Shuffle+prmt transpose store of one pair (mA, mB) across adjacent (even/odd g) lanes into sOut[BM][72] (32-bit aligned).
__device__ __forceinline__ void storePairSmem(half* sOut, int mA, int cEven, uint32_t h_mAmB, int oddG) {
  const uint32_t other = __shfl_xor_sync(~0u, h_mAmB, 4);
  uint32_t packed;
  if (!oddG) asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(packed) : "r"(h_mAmB), "r"(other));
  else       asm("prmt.b32 %0, %1, %2, 0x7632;\n" : "=r"(packed) : "r"(other), "r"(h_mAmB));
  *reinterpret_cast<uint32_t*>(sOut + (mA + oddG) * 72 + cEven) = packed;
}
#endif

// =========================================================================
// Kernel 1: Transposed 64W x BM (BM=48 or 24) FP8 Out/Down (12 x 11 = 132 CTAs @ M<=528)
// =========================================================================
struct ShortOutDownP {
  CUtensorMap tmW, tmX;
  const void* warm;
  half* out;
  unsigned* pvOvf;
  float alpha;
  int M, N, K, liveM;
};

template <int BM, int KFIX, int ST, int PRE_W>
__global__ void __launch_bounds__(128, 1)
fp8Short64xBMK(const __grid_constant__ ShortOutDownP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 48 || BM == 24, "BM must be 48 or 24");
  constexpr int BW = 64, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  constexpr int NCH = KFIX >> 7;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW;
  const int m0 = (int)blockIdx.y * BM;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmX));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  if (tid == 127) {
    uint32_t t = (uint32_t)p.M;
    if (p.warm) { uint32_t w; asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory"); t ^= w; }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 112)), "r"(t) : "memory");
  }
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dW0 = desc_sw128(smem_u32(sW));
  const uint64_t dX0 = desc_sw128(smem_u32(sX));
  float acc[BM / 2];
  auto mma4 = [&](auto sdTag, uint64_t dW, uint64_t dX) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BM == 48) {
      wgmma_fp8_n48<SD>(acc, dW,        dX);
      wgmma_fp8_n48<1> (acc, dW + 2ull, dX + 2ull);
      wgmma_fp8_n48<1> (acc, dW + 4ull, dX + 4ull);
      wgmma_fp8_n48<1> (acc, dW + 6ull, dX + 6ull);
    } else {
      wgmma_fp8_n24<SD>(acc, dW,        dX);
      wgmma_fp8_n24<1> (acc, dW + 2ull, dX + 2ull);
      wgmma_fp8_n24<1> (acc, dW + 4ull, dX + 4ull);
      wgmma_fp8_n24<1> (acc, dW + 6ull, dX + 6ull);
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dW0, dX0);
#pragma unroll
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dW0 + (uint64_t)(cur * (WB >> 4)),
         dX0 + (uint64_t)(cur * (XB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sW + rs * WB, &p.tmW, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sX + rs * XB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  half* sOut = reinterpret_cast<half*>(sm);
  const int g = lane >> 2, tig = lane & 3, oddG = g & 1;
  const int c0Even = unperm32(wiw * 16 + (g & ~1));
  const int c1Even = c0Even + 2;
  const float alpha = p.alpha;
#pragma unroll
  for (int gg = 0; gg < BM / 8; ++gg) {
    const int mA = gg * 8 + tig * 2;
    const uint32_t h0 = pack_h2(acc[4 * gg + 0] * alpha, acc[4 * gg + 1] * alpha);
    const uint32_t h1 = pack_h2(acc[4 * gg + 2] * alpha, acc[4 * gg + 3] * alpha);
    storePairSmem(sOut, mA, c0Even, h0, oddG);
    storePairSmem(sOut, mA, c1Even, h1, oddG);
  }
  __syncthreads();

  const int col8 = (tid & 7) * 8;
  const int r0 = tid >> 3;
  if constexpr (BM == 48) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int r = r0 + k * 16;
      if (m0 + r < p.M)
        *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r) * p.N + n0 + col8) =
            *reinterpret_cast<const uint4*>(sOut + r * 72 + col8);
    }
  } else {
    if (m0 + r0 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + r0 * 72 + col8);
    if (r0 < 8 && m0 + r0 + 16 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0 + 16) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + (r0 + 16) * 72 + col8);
  }
#endif
}

// =========================================================================
// Kernel 2: Transposed 64W x BM (BM=48 or 24) FP16 Out/Down (HACC or FP32)
// =========================================================================
template <int BM, int KFIX, int ST, int PRE_W, bool HACC>
__global__ void __launch_bounds__(128, 1)
f16Short64xBMK(const __grid_constant__ ShortOutDownP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 48 || BM == 24, "BM must be 48 or 24");
  constexpr int BW = 64, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  constexpr int NCH = KFIX >> 6;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW;
  const int m0 = (int)blockIdx.y * BM;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmX));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  if (tid == 127) {
    uint32_t t = (uint32_t)p.M;
    if (p.warm) { uint32_t w; asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory"); t ^= w; }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 112)), "r"(t) : "memory");
  }
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dW0 = desc_sw128(smem_u32(sW));
  const uint64_t dX0 = desc_sw128(smem_u32(sX));
  float acc[HACC ? 1 : (BM / 2)];
  uint32_t accH[HACC ? (BM / 4) : 1];
  auto mma4 = [&](auto sdTag, uint64_t dW, uint64_t dX) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      if constexpr (BM == 48) {
        wgmma_f16h_n48<SD>(accH, dW,        dX);
        wgmma_f16h_n48<1> (accH, dW + 2ull, dX + 2ull);
        wgmma_f16h_n48<1> (accH, dW + 4ull, dX + 4ull);
        wgmma_f16h_n48<1> (accH, dW + 6ull, dX + 6ull);
      } else {
        wgmma_f16h_n24<SD>(accH, dW,        dX);
        wgmma_f16h_n24<1> (accH, dW + 2ull, dX + 2ull);
        wgmma_f16h_n24<1> (accH, dW + 4ull, dX + 4ull);
        wgmma_f16h_n24<1> (accH, dW + 6ull, dX + 6ull);
      }
    } else {
      if constexpr (BM == 48) {
        wgmma_f16_n48<SD>(acc, dW,        dX);
        wgmma_f16_n48<1> (acc, dW + 2ull, dX + 2ull);
        wgmma_f16_n48<1> (acc, dW + 4ull, dX + 4ull);
        wgmma_f16_n48<1> (acc, dW + 6ull, dX + 6ull);
      } else {
        wgmma_f16_n24<SD>(acc, dW,        dX);
        wgmma_f16_n24<1> (acc, dW + 2ull, dX + 2ull);
        wgmma_f16_n24<1> (acc, dW + 4ull, dX + 4ull);
        wgmma_f16_n24<1> (acc, dW + 6ull, dX + 6ull);
      }
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dW0, dX0);
#pragma unroll 4
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dW0 + (uint64_t)(cur * (WB >> 4)),
         dX0 + (uint64_t)(cur * (XB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sW + rs * WB, &p.tmW, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sX + rs * XB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  half* sOut = reinterpret_cast<half*>(sm);
  const int g = lane >> 2, tig = lane & 3, oddG = g & 1;
  const int c0Even = unperm32(wiw * 16 + (g & ~1));
  const int c1Even = c0Even + 2;
  if constexpr (HACC) {
    uint32_t ovfBits = 0u;
    const int lm = p.liveM;
#pragma unroll
    for (int gg = 0; gg < BM / 8; ++gg) {
      const int mA = gg * 8 + tig * 2;
      const uint32_t h0 = accH[2 * gg + 0];
      const uint32_t h1 = accH[2 * gg + 1];
      if (m0 + mA + 1 < lm) {
        ovfBits |= exp_carry2(h0) | exp_carry2(h1);
      } else if (m0 + mA < lm) {
        ovfBits |= exp_carry2(h0 & 0x0000FFFFu) | exp_carry2(h1 & 0x0000FFFFu);
      }
      storePairSmem(sOut, mA, c0Even, h0, oddG);
      storePairSmem(sOut, mA, c1Even, h1, oddG);
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    }
  } else {
#pragma unroll
    for (int gg = 0; gg < BM / 8; ++gg) {
      const int mA = gg * 8 + tig * 2;
      const uint32_t h0 = pack_h2(acc[4 * gg + 0], acc[4 * gg + 1]);
      const uint32_t h1 = pack_h2(acc[4 * gg + 2], acc[4 * gg + 3]);
      storePairSmem(sOut, mA, c0Even, h0, oddG);
      storePairSmem(sOut, mA, c1Even, h1, oddG);
    }
  }
  __syncthreads();

  const int col8 = (tid & 7) * 8;
  const int r0 = tid >> 3;
  if constexpr (BM == 48) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int r = r0 + k * 16;
      if (m0 + r < p.M)
        *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r) * p.N + n0 + col8) =
            *reinterpret_cast<const uint4*>(sOut + r * 72 + col8);
    }
  } else {
    if (m0 + r0 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + r0 * 72 + col8);
    if (r0 < 8 && m0 + r0 + 16 < p.M)
      *reinterpret_cast<uint4*>(p.out + (size_t)(m0 + r0 + 16) * p.N + n0 + col8) =
          *reinterpret_cast<const uint4*>(sOut + (r0 + 16) * 72 + col8);
  }
#endif
}

// =========================================================================
// Kernel 3: 1-WG 64 x BN (BN=192 or 96) FP8 QKVG (N=3072, K=768, blkN=768)
// =========================================================================
struct ShortQkvP {
  CUtensorMap tmX, tmW;
  const void* warm;
  half* out;
  unsigned* pvOvf;
  float alpha[4];
  int M, liveM;
};

template <int BN, int ST, int PRE_W>
__global__ void __launch_bounds__(128, 1)
fp8ShortQkv64K(const __grid_constant__ ShortQkvP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 192 || BN == 96, "BN must be 192 or 96");
  constexpr int BM = 64, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  constexpr int NCH = 6;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int n0 = (int)blockIdx.y * BN;

  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else {
      tma_load_2d(sB + s * BB,           &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK, &p.tmW, bars + s, ch * BK, n0 + 96);
    }
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
      }
    }
  }
  __syncthreads();
  if (tid == 127) {
    uint32_t t = (uint32_t)p.M;
    if (p.warm) { uint32_t w; asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory"); t ^= w; }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 112)), "r"(t) : "memory");
  }
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[BN / 2];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BN == 192) {
      wgmma_fp8_n192<SD>(acc, dA,        dB);
      wgmma_fp8_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_fp8_n192<1> (acc, dA + 6ull, dB + 6ull);
    } else {
      wgmma_fp8_n96<SD>(acc, dA,        dB);
      wgmma_fp8_n96<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n96<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_fp8_n96<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
#pragma unroll
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();

  const float alpha = p.alpha[n0 / 768];
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
  constexpr int NG = BN / 32;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = side ? r1 : r0, o = side ? 2 : 0;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * 3072 + n0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < NG; ++gg) {
        const int b = gg * 16;
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
            pack_h2(acc[b + o + 0] * alpha,  acc[b + o + 1] * alpha),
            pack_h2(acc[b + o + 4] * alpha,  acc[b + o + 5] * alpha),
            pack_h2(acc[b + o + 8] * alpha,  acc[b + o + 9] * alpha),
            pack_h2(acc[b + o + 12] * alpha, acc[b + o + 13] * alpha));
      }
    }
  }
#endif
}

// =========================================================================
// Kernel 4: 1-WG 64 x BN (BN=192 or 96) FP16 QKVG (N=3072, K=768, HACC or FP32)
// =========================================================================
template <int BN, int ST, int PRE_W, bool HACC>
__global__ void __launch_bounds__(128, 1)
f16ShortQkv64K(const __grid_constant__ ShortQkvP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 192 || BN == 96, "BN must be 192 or 96");
  constexpr int BM = 64, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  constexpr int NCH = 12;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM;
  const int n0 = (int)blockIdx.y * BN;

  auto loadB = [&](int s, int ch) {
    if constexpr (BN == 96) {
      tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    } else {
      tma_load_2d(sB + s * BB,               &p.tmW, bars + s, ch * BK, n0);
      tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, ch * BK, n0 + 96);
    }
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
      }
    }
  }
  __syncthreads();
  if (tid == 127) {
    uint32_t t = (uint32_t)p.M;
    if (p.warm) { uint32_t w; asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory"); t ^= w; }
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 112)), "r"(t) : "memory");
  }
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        loadB(s, s);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[HACC ? 1 : (BN / 2)];
  uint32_t accH[HACC ? (BN / 4) : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      if constexpr (BN == 192) {
        wgmma_f16h_n192<SD>(accH, dA,        dB);
        wgmma_f16h_n192<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_f16h_n192<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_f16h_n192<1> (accH, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16h_n96<SD>(accH, dA,        dB);
        wgmma_f16h_n96<1> (accH, dA + 2ull, dB + 2ull);
        wgmma_f16h_n96<1> (accH, dA + 4ull, dB + 4ull);
        wgmma_f16h_n96<1> (accH, dA + 6ull, dB + 6ull);
      }
    } else {
      if constexpr (BN == 192) {
        wgmma_f16_n192<SD>(acc, dA,        dB);
        wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
      } else {
        wgmma_f16_n96<SD>(acc, dA,        dB);
        wgmma_f16_n96<1> (acc, dA + 2ull, dB + 2ull);
        wgmma_f16_n96<1> (acc, dA + 4ull, dB + 4ull);
        wgmma_f16_n96<1> (acc, dA + 6ull, dB + 6ull);
      }
    }
    wgmma_commit();
  };

  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
#pragma unroll 4
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{},
         dA0 + (uint64_t)(cur * (AB >> 4)),
         dB0 + (uint64_t)(cur * (BB >> 4)));
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          loadB(rs, nxtCh);
          tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
        }
      }
    }
  }
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3;
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
  constexpr int NG = BN / 32;
  if constexpr (HACC) {
    uint32_t ovfBits = 0u;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 1 : 0;
      if (row < p.M) {
        const bool live = row < p.liveM;
        half* dst = p.out + (size_t)row * 3072 + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < NG; ++gg) {
          const int b = gg * 8;
          const uint32_t w0 = accH[b + o + 0], w1 = accH[b + o + 2], w2 = accH[b + o + 4], w3 = accH[b + o + 6];
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
          if (live) ovfBits |= exp_carry2(w0) | exp_carry2(w1) | exp_carry2(w2) | exp_carry2(w3);
        }
      }
    }
    if (__builtin_expect((ovfBits & 0x80008000u) != 0u, 0)) {
      if (p.pvOvf) atomicOr(p.pvOvf, 1u);
    }
  } else {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.M) {
        half* dst = p.out + (size_t)row * 3072 + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < NG; ++gg) {
          const int b = gg * 16;
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
              pack_h2(acc[b + o + 0],  acc[b + o + 1]),
              pack_h2(acc[b + o + 4],  acc[b + o + 5]),
              pack_h2(acc[b + o + 8],  acc[b + o + 9]),
              pack_h2(acc[b + o + 12], acc[b + o + 13]));
        }
      }
    }
  }
#endif
}

// =========================================================================
// Kernel 5A: 1-WG 64 x 192 FP8 UpSwiGLU (K=768, Hd=1536, packUpW8 mode=3)
// =========================================================================
struct ShortUpP {
  CUtensorMap tmX, tmW;
  void* out;
  float scIn, scOut;
  int T;
};

template <int ST, int PRE_W>
__global__ void __launch_bounds__(128, 1)
upSwigluShortE8_64x192K(const __grid_constant__ ShortUpP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 192, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  constexpr int NCH = 6;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = (int)blockIdx.x * BM;
  const int n0 = (int)blockIdx.y * BN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[96];
  mbar_wait(bars + 0, 0);
  {
    wgmma_fence();
    wgmma_fp8_n192<0>(acc, dA0,        dB0);
    wgmma_fp8_n192<1>(acc, dA0 + 2ull, dB0 + 2ull);
    wgmma_fp8_n192<1>(acc, dA0 + 4ull, dB0 + 4ull);
    wgmma_fp8_n192<1>(acc, dA0 + 6ull, dB0 + 6ull);
    wgmma_commit();
  }
#pragma unroll
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint64_t dA = dA0 + (uint64_t)(cur * (AB >> 4));
    const uint64_t dB = dB0 + (uint64_t)(cur * (BB >> 4));
    wgmma_fence();
    wgmma_fp8_n192<1>(acc, dA,        dB);
    wgmma_fp8_n192<1>(acc, dA + 2ull, dB + 2ull);
    wgmma_fp8_n192<1>(acc, dA + 4ull, dB + 4ull);
    wgmma_fp8_n192<1>(acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sA + rs * AB, &p.tmX, bars + rs, nxtCh * BK, m0);
          tma_load_2d(sB + rs * BB, &p.tmW, bars + rs, nxtCh * BK, n0);
        }
      }
    }
  }
  wgmma_wait<0>();

  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8, outN0 = n0 >> 1;
  const float si = p.scIn, so = p.scOut * si;
  const float hs = 0.5f * si, cc = 0.5f * si * so;
  const bool persEpi = (p.T <= 448);
  auto sv = [&](float x, float v) -> float {
    if (persEpi) {
      const float gVal = x * si;
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * gVal));
      return gVal * fmaf(0.5f, th, 0.5f) * v * so;
    }
    float th;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(x * hs));
    const float xc = x * cc;
    return fmaf(th, xc, xc) * v;
  };
  uint8_t* out8 = reinterpret_cast<uint8_t*>(p.out);
  auto storeRow = [&](int row, int o) {
    if (row >= p.T) return;
    uint8_t* dst = out8 + (size_t)row * 1536 + outN0;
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
#endif
}

// =========================================================================
// Kernel 5B: 1-WG 64 x 192 FP16 UpSwiGLU (K=768, Hd=1536, perm32=true, HACC for T>448 / FP32 for T<=448)
// =========================================================================
template <int ST, int PRE_W, bool HACC = true>
__global__ void __launch_bounds__(128, 1)
upSwigluShortF16_64x192K(const __grid_constant__ ShortUpP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BN = 192, BK = 64, HALF = 96;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  constexpr int NCH = 12;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = (int)blockIdx.x * BM;
  const int c0 = (int)blockIdx.y * HALF;
  const int n0 = (int)blockIdx.y * BN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,               &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
      }
    }
  }
  __syncthreads();
  TS_PDL_WAIT();
  TS_PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE_W; ++s) {
      if (s < NCH) tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
    }
#pragma unroll
    for (int s = PRE_W; s < ST; ++s) {
      if (s < NCH) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sB + s * BB,               &p.tmW, bars + s, s * BK, n0);
        tma_load_2d(sB + s * BB + 96 * BK * 2, &p.tmW, bars + s, s * BK, n0 + 96);
        tma_load_2d(sA + s * AB,               &p.tmX, bars + s, s * BK, m0);
      }
    }
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  uint32_t accH[HACC ? 48 : 1];
  float    acc[HACC ? 1 : 96];
  auto issue4 = [&](uint64_t dA, uint64_t dB, auto sdTag) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (HACC) {
      wgmma_f16h_n192<SD>(accH, dA,        dB);
      wgmma_f16h_n192<1> (accH, dA + 2ull, dB + 2ull);
      wgmma_f16h_n192<1> (accH, dA + 4ull, dB + 4ull);
      wgmma_f16h_n192<1> (accH, dA + 6ull, dB + 6ull);
    } else {
      wgmma_f16_n192<SD>(acc, dA,        dB);
      wgmma_f16_n192<1> (acc, dA + 2ull, dB + 2ull);
      wgmma_f16_n192<1> (acc, dA + 4ull, dB + 4ull);
      wgmma_f16_n192<1> (acc, dA + 6ull, dB + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  issue4(dA0, dB0, std::integral_constant<int, 0>{});
#pragma unroll 4
  for (int ch = 1; ch < NCH; ++ch) {
    const int cur = ch % ST, oldCh = ch - 1, nxtCh = oldCh + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint64_t dA = dA0 + (uint64_t)(cur * (AB >> 4));
    const uint64_t dB = dB0 + (uint64_t)(cur * (BB >> 4));
    issue4(dA, dB, std::integral_constant<int, 1>{});
    if constexpr (ST < NCH) {
      if (nxtCh < NCH) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rs = oldCh % ST;
          mbar_expect(bars + rs, SB);
          tma_load_2d(sA + rs * AB,               &p.tmX, bars + rs, nxtCh * BK, m0);
          tma_load_2d(sB + rs * BB,               &p.tmW, bars + rs, nxtCh * BK, n0);
          tma_load_2d(sB + rs * BB + 96 * BK * 2, &p.tmW, bars + rs, nxtCh * BK, n0 + 96);
        }
      }
    }
  }
  wgmma_wait<0>();

  half* out = reinterpret_cast<half*>(p.out);
  const int r0 = m0 + wiw * 16 + g, r1 = r0 + 8;
  if constexpr (HACC) {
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
        half* dst = out + (size_t)row * 1536 + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 3; ++gg) {
          const int b = gg * 16, v = b + 8;
          const uint32_t w0 = swH(accH[b + o + 0], accH[v + o + 0]);
          const uint32_t w1 = swH(accH[b + o + 2], accH[v + o + 2]);
          const uint32_t w2 = swH(accH[b + o + 4], accH[v + o + 4]);
          const uint32_t w3 = swH(accH[b + o + 6], accH[v + o + 6]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  } else {
    auto siluF = [](float x) -> float {
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * x));
      return x * fmaf(0.5f, th, 0.5f);
    };
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0, o = side ? 2 : 0;
      if (row < p.T) {
        half* dst = out + (size_t)row * 1536 + c0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 3; ++gg) {
          const int b = gg * 32, v = b + 16;
          const uint32_t w0 = pack_h2(siluF(acc[b + o + 0])  * acc[v + o + 0],  siluF(acc[b + o + 1])  * acc[v + o + 1]);
          const uint32_t w1 = pack_h2(siluF(acc[b + o + 4])  * acc[v + o + 4],  siluF(acc[b + o + 5])  * acc[v + o + 5]);
          const uint32_t w2 = pack_h2(siluF(acc[b + o + 8])  * acc[v + o + 8],  siluF(acc[b + o + 9])  * acc[v + o + 9]);
          const uint32_t w3 = pack_h2(siluF(acc[b + o + 12]) * acc[v + o + 12], siluF(acc[b + o + 13]) * acc[v + o + 13]);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(w0, w1, w2, w3);
        }
      }
    }
  }
#endif
}

template <class KFn>
inline void setSmemOnce(KFn fn, int smem, bool& flag) {
  if (!flag) {
    TS_CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    flag = true;
  }
}

}  // namespace detail

// Transposed 64W x BM (BM=48 for M<=528 -> 12x11=132 CTAs; BM=24 for M<=264 -> 12x11=132 CTAs)
// FP8 (8a2) Out (K=768, N=768) and Down (K=1536, N=768) using existing kMajorPerm32 w8 weights.
inline void launchFp8OutDown64x48(const uint8_t* x8, const uint8_t* w8Perm32, half* out,
                                  int M, int K, float alpha, bool usePdl, cudaStream_t stream) {
  const bool use24 = (M <= 264);
  const int BM = use24 ? 24 : 48;
  detail::ShortOutDownP p{};
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, K, 768, (size_t)K, 128, 64);
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8,       K, M,   (size_t)K, 128, BM);
  p.warm = w8Perm32; p.out = out; p.alpha = alpha; p.M = M; p.N = 768; p.K = K; p.liveM = M;
  const dim3 gr(12u, (unsigned)((M + BM - 1) / BM));
  if (use24) {
    if (K == 768) {
      constexpr int smem = 6 * (64 + 24) * 128 + 128;
      static thread_local bool a = false;
      detail::setSmemOnce(detail::fp8Short64xBMK<24, 768, 6, 4>, smem, a);
      detail::launchPdl(detail::fp8Short64xBMK<24, 768, 6, 4>, gr, dim3(128), smem, usePdl, stream, p);
    } else {
      constexpr int smem = 12 * (64 + 24) * 128 + 128;
      static thread_local bool a = false;
      detail::setSmemOnce(detail::fp8Short64xBMK<24, 1536, 12, 4>, smem, a);
      detail::launchPdl(detail::fp8Short64xBMK<24, 1536, 12, 4>, gr, dim3(128), smem, usePdl, stream, p);
    }
  } else {
    if (K == 768) {
      static const bool step196 = !(getenv("AF3_SHORT_OUT_STEP196") && !atoi(getenv("AF3_SHORT_OUT_STEP196")));
      const int smem = step196 ? (12 * (64 + 48) * 128 + 128) : (6 * (64 + 48) * 128 + 128);
      static thread_local bool a = false;
      detail::setSmemOnce(detail::fp8Short64xBMK<48, 768, 6, 4>, 12 * (64 + 48) * 128 + 128, a);
      detail::launchPdl(detail::fp8Short64xBMK<48, 768, 6, 4>, gr, dim3(128), smem, usePdl, stream, p);
    } else {
      constexpr int smem = 12 * (64 + 48) * 128 + 128;
      static thread_local bool a = false;
      detail::setSmemOnce(detail::fp8Short64xBMK<48, 1536, 12, 4>, smem, a);
      detail::launchPdl(detail::fp8Short64xBMK<48, 1536, 12, 4>, gr, dim3(128), smem, usePdl, stream, p);
    }
  }
}

// Transposed 64W x BM (BM=48 or 24) FP16 Out (K=768) and Down (K=1536) using existing kMajorPerm32 w16 weights.
// When hacc=true (16a2), accumulates in FP16 (HGMMA, QGMMA=0) and checks live rows < liveM into pvOvf.
inline void launchF16OutDown64x48(const half* x, const half* wPerm32, half* out,
                                  int M, int K, int liveM, bool hacc, unsigned* pvOvf,
                                  bool usePdl, cudaStream_t stream) {
  const bool use24 = (M <= 264);
  const int BM = use24 ? 24 : 48;
  detail::ShortOutDownP p{};
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wPerm32, K, 768, (size_t)K * 2, 64, 64);
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x,       K, M,   (size_t)K * 2, 64, BM);
  p.warm = wPerm32; p.out = out; p.pvOvf = pvOvf; p.alpha = 1.f;
  p.M = M; p.N = 768; p.K = K; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  const dim3 gr(12u, (unsigned)((M + BM - 1) / BM));
  if (use24) {
    if (K == 768) {
      constexpr int smem = 12 * (64 + 24) * 64 * 2 + 128;
      if (hacc) {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<24, 768, 12, 4, true>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<24, 768, 12, 4, true>, gr, dim3(128), smem, usePdl, stream, p);
      } else {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<24, 768, 12, 4, false>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<24, 768, 12, 4, false>, gr, dim3(128), smem, usePdl, stream, p);
      }
    } else {
      constexpr int smem = 10 * (64 + 24) * 64 * 2 + 128;
      if (hacc) {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<24, 1536, 10, 4, true>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<24, 1536, 10, 4, true>, gr, dim3(128), smem, usePdl, stream, p);
      } else {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<24, 1536, 10, 4, false>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<24, 1536, 10, 4, false>, gr, dim3(128), smem, usePdl, stream, p);
      }
    }
  } else {
    if (K == 768) {
      constexpr int smem = 12 * (64 + 48) * 64 * 2 + 128;
      if (hacc) {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<48, 768, 12, 4, true>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<48, 768, 12, 4, true>, gr, dim3(128), smem, usePdl, stream, p);
      } else {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<48, 768, 12, 4, false>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<48, 768, 12, 4, false>, gr, dim3(128), smem, usePdl, stream, p);
      }
    } else {
      constexpr int smem = 10 * (64 + 48) * 64 * 2 + 128;
      if (hacc) {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<48, 1536, 10, 4, true>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<48, 1536, 10, 4, true>, gr, dim3(128), smem, usePdl, stream, p);
      } else {
        static thread_local bool a = false;
        detail::setSmemOnce(detail::f16Short64xBMK<48, 1536, 10, 4, false>, smem, a);
        detail::launchPdl(detail::f16Short64xBMK<48, 1536, 10, 4, false>, gr, dim3(128), smem, usePdl, stream, p);
      }
    }
  }
}

// 1-WG 64 x 192 (or 64 x 96 for M<=256) FP8 QKVG (N=3072, K=768, blkN=768) -> 8x16=128 CTAs at M=505..512.
inline void launchFp8Qkv64x192(const uint8_t* x8, const uint8_t* w8Perm32, half* out,
                               int M, const float* alpha4, bool usePdl, cudaStream_t stream) {
  const bool use96 = (M <= 256);
  const int mTiles = (M + 63) / 64;
  detail::ShortQkvP p{};
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8,       768, M,    768, 128, 64);
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Perm32, 768, 3072, 768, 128, 96);
  p.warm = w8Perm32; p.out = out; p.M = M; p.liveM = M;
  for (int i = 0; i < 4; ++i) p.alpha[i] = alpha4[i];
  if (use96) {
    constexpr int smem = 6 * (64 + 96) * 128 + 128;
    static thread_local bool a = false;
    detail::setSmemOnce(detail::fp8ShortQkv64K<96, 6, 4>, smem, a);
    detail::launchPdl(detail::fp8ShortQkv64K<96, 6, 4>, dim3((unsigned)mTiles, 32u), dim3(128), smem, usePdl, stream, p);
  } else {
    constexpr int smem = 6 * (64 + 192) * 128 + 128;
    static thread_local bool a = false;
    detail::setSmemOnce(detail::fp8ShortQkv64K<192, 6, 4>, smem, a);
    detail::launchPdl(detail::fp8ShortQkv64K<192, 6, 4>, dim3((unsigned)mTiles, 16u), dim3(128), smem, usePdl, stream, p);
  }
}

// 1-WG 64 x 192 (or 64 x 96 for M<=256) FP16 QKVG (N=3072, K=768) -> 8x16=128 CTAs at M=505..512.
// When hacc=true (16a2), accumulates in FP16 (HGMMA, QGMMA=0) and checks live rows < liveM into pvOvf.
inline void launchF16Qkv64x192(const half* x, const half* wPerm32, half* out,
                               int M, int liveM, bool hacc, unsigned* pvOvf,
                               bool usePdl, cudaStream_t stream) {
  const bool use96 = (M <= 256);
  const int mTiles = (M + 63) / 64;
  detail::ShortQkvP p{};
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x,       768, M,    768 * 2, 64, 64);
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wPerm32, 768, 3072, 768 * 2, 64, 96);
  p.warm = wPerm32; p.out = out; p.pvOvf = pvOvf; p.M = M; p.liveM = (liveM > 0 && liveM < M) ? liveM : M;
  if (use96) {
    constexpr int smem = 6 * (64 + 96) * 64 * 2 + 128;
    if (hacc) {
      static thread_local bool a = false;
      detail::setSmemOnce(detail::f16ShortQkv64K<96, 6, 4, true>, smem, a);
      detail::launchPdl(detail::f16ShortQkv64K<96, 6, 4, true>, dim3((unsigned)mTiles, 32u), dim3(128), smem, usePdl, stream, p);
    } else {
      static thread_local bool a = false;
      detail::setSmemOnce(detail::f16ShortQkv64K<96, 6, 4, false>, smem, a);
      detail::launchPdl(detail::f16ShortQkv64K<96, 6, 4, false>, dim3((unsigned)mTiles, 32u), dim3(128), smem, usePdl, stream, p);
    }
  } else {
    constexpr int smem = 6 * (64 + 192) * 64 * 2 + 128;
    if (hacc) {
      static thread_local bool a = false;
      detail::setSmemOnce(detail::f16ShortQkv64K<192, 6, 4, true>, smem, a);
      detail::launchPdl(detail::f16ShortQkv64K<192, 6, 4, true>, dim3((unsigned)mTiles, 16u), dim3(128), smem, usePdl, stream, p);
    } else {
      static thread_local bool a = false;
      detail::setSmemOnce(detail::f16ShortQkv64K<192, 6, 4, false>, smem, a);
      detail::launchPdl(detail::f16ShortQkv64K<192, 6, 4, false>, dim3((unsigned)mTiles, 16u), dim3(128), smem, usePdl, stream, p);
    }
  }
}

// 1-WG 64 x 192 FP8 UpSwiGLU (K=768, Hd=1536, packUpW8 mode=3) -> 8x16=128 CTAs at T=505..512.
inline void launchUpSwigluE8_64x192(const uint8_t* x8, const uint8_t* w8Mode3, uint8_t* out8,
                                    int T, float scIn, float scOut, bool usePdl, cudaStream_t stream) {
  constexpr int smem = 6 * (64 + 192) * 128 + 128;
  detail::ShortUpP p{};
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8,      768, T,    768, 128, 64);
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8Mode3, 768, 3072, 768, 128, 192);
  p.out = out8; p.scIn = scIn; p.scOut = scOut; p.T = T;
  static thread_local bool a = false;
  detail::setSmemOnce(detail::upSwigluShortE8_64x192K<6, 4>, smem, a);
  detail::launchPdl(detail::upSwigluShortE8_64x192K<6, 4>, dim3((unsigned)((T + 63) / 64), 16u), dim3(128), smem, usePdl, stream, p);
}

// 1-WG 64 x 192 FP16 UpSwiGLU (K=768, Hd=1536, packUpW16 perm32=true) -> 8x16=128 CTAs at T=505..512.
// Uses HACC+swH for T>448 (matching upSwigluF16_2Wg192K bit-exact) and FP32+silu for T<=448 (matching upSwigluF16Pers1K bit-exact).
inline void launchUpSwigluF16_64x192(const half* x, const half* wPerm32, half* out,
                                     int T, bool usePdl, cudaStream_t stream) {
  constexpr int smem = 6 * (64 + 192) * 64 * 2 + 128;
  detail::ShortUpP p{};
  detail::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x,       768, T,    768 * 2, 64, 64);
  detail::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wPerm32, 768, 3072, 768 * 2, 64, 96);
  p.out = out; p.scIn = 1.f; p.scOut = 1.f; p.T = T;
  if (T > 448) {
    static thread_local bool a = false;
    detail::setSmemOnce(detail::upSwigluShortF16_64x192K<6, 4, true>, smem, a);
    detail::launchPdl(detail::upSwigluShortF16_64x192K<6, 4, true>, dim3((unsigned)((T + 63) / 64), 16u), dim3(128), smem, usePdl, stream, p);
  } else {
    static thread_local bool a = false;
    detail::setSmemOnce(detail::upSwigluShortF16_64x192K<6, 4, false>, smem, a);
    detail::launchPdl(detail::upSwigluShortF16_64x192K<6, 4, false>, dim3((unsigned)((T + 63) / 64), 16u), dim3(128), smem, usePdl, stream, p);
  }
}

#undef TS_CK
#if defined(TS_PDL_WAIT)
#undef TS_PDL_WAIT
#undef TS_PDL_TRIGGER
#endif

}  // namespace toma_short90
