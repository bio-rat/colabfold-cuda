// tc8_90.cuh - (opus) the triangle multiplication's e4m3 contraction on Hopper, in place of cuBLASLt's batched GEMM:
//   p[c][r][s] = alpha sum_k a[c][r][k] b[c][s][k]  (a, b e4m3 [C][np][np], K contiguous; p bf16 [C][np][np]; f32 accumulation)
// One block a channel (np <= 288): b's whole plane resident in shared memory - K in tiles of 128, 128 and 32 bytes (the last
// under the 32-byte swizzle, so the products cover K = 288, not 384) - and a streamed in 64-row blocks, one two-stage ring for
// each pair of consumer warpgroups: each warpgroup one half of a block's columns (m64n144k32), its product staged in its own
// buffer and stored by TMA while the next block's product runs. Every plane byte is read from memory once and p written
// once (cuBLASLt's 288x64 tiles read b again for each column tile), and it overlaps tin90 before it and tout90 after it by PDL.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include "flash_tc5.cuh"   // tc5a::map3

// (opus: the kernel's tensor maps fetched into the TMA unit's descriptor cache while the barriers are made - the first copy
// then no longer waits on the descriptor's load. A hint: sm_90 only)
#ifndef OPUS_PF_TMAPS
#define OPUS_PF_TMAPS
template <class... M> __device__ __forceinline__ void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* const ms[] = { static_cast<const void*>(m)... };
#pragma unroll
  for (const void* x : ms) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory"); }
#endif
}
#endif
// (fable) WHEN THE CONTRACTIONS LET THE NEXT KERNEL IN (griddepcontrol.launch_dependents). They triggered at once, so the output
// kernel's blocks were launched as soon as every block of the contraction was running: they take each SM a contraction block
// leaves, load their weights and then sit in griddepcontrol.wait while the contraction's last blocks still stream their planes
// and store their products. Not triggering - the dependents launched when the contraction's grid is done - is faster on a GH200
// (132 SMs): trunk -4.7 ms at 261 tokens 8-bit (tc8::contractK), -3.9 ms at 522 8-bit (contract544K), -3.9 ms at 261 16-bit
// (tc16::contractK), four alternating rounds each. Scheduling only: the bytes are the same. neon-opt-h100 found it first, on its
// split-tail contract528K. (It is these kernels' own: with EVERY kernel's trigger compiled out the trunk is 4 ms slower at 261
// tokens 8-bit and the diffusion 10 ms.)
// AF3_TC8_TRIG / AF3_TC544_TRIG / AF3_TC16_TRIG: 0 never (the default), 1 at once (as before), 2 late - at the last row block's
// stores (tc16: as its last row block starts, before that block's products).
inline int pdlTrigMode(const char* name) { const char* e = getenv(name); return e ? atoi(e) : 0; }
namespace tc8 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TC8 1
#else
#define LF_TC8 0
#endif
// (fable) tc5a::map3 with the L2 promotion given: 0 none, 1 64 B, 2 128 B, else 256 B (tc5a::map3's own)
inline CUtensorMap map3p(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                         std::array<uint32_t, 3> box, CUtensorMapSwizzle sw, int l2p) {
  if (l2p < 0 || l2p >= 3) return tc5a::map3(t, p, dims, strides, box, sw);
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  const CUtensorMapL2promotion pro = l2p == 0 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : l2p == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               sw, pro, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "tc8 map3p: cuTensorMapEncodeTiled failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
constexpr int NPMAX = 288, BROWS = 144, NWG = 4, NTHR = 128 * NWG;
constexpr int B_T = NPMAX * 128, B_T2 = NPMAX * 32, B_ALL = 2 * B_T + B_T2;       // b: two 128-byte K tiles and the 32-byte one
constexpr int A_T = 64 * 128, A_T2 = 64 * 32, A_STAGE = 2 * A_T + A_T2;           // one 64-row block of a
constexpr int C_BUF = 64 * BROWS * 2;                                              // a warpgroup's staged product
constexpr int SMEM = B_ALL + 4 * A_STAGE + NWG * C_BUF + 16 * 8 + 1024;
static_assert(SMEM <= 232448, "tc8 shared memory");
struct Params { CUtensorMap ma, ma2, mb, mb2, mp; int np; float alpha; int trig, k3; };
#define TC8_DEVI __device__ __forceinline__
#if LF_TC8
// (the warpgroup barriers are barrier.cta.sync, not bar.sync - which is the .aligned form, for a barrier every thread of the block
// reaches alike: here the warpgroup pairs run different numbers of row blocks, and tc16's sits in two instantiations. ChatGPT's
// review. Level on a GH200: trunk 220.38 -> 220.58 ms at 261 tokens 8-bit, 267.10 -> 267.38 16-bit, four rounds; same bytes)
TC8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TC8_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TC8_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TC8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TC8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TC8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// K-major descriptors: 128-byte rows under the 128B swizzle (8-row groups 1,024 B apart), 32-byte rows under the 32B one (256 B)
TC8_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
TC8_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
TC8_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TC8_DEVI void mma0(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 0, 1, 1;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71])
    : "l"(da), "l"(db));
}
TC8_DEVI void mma1(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "l"(da), "l"(db));
}
template <int SD>
TC8_DEVI void mma192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
TC8_DEVI void mma136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, %70, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
TC8_DEVI uint16_t packE8(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
template <int SD>
TC8_DEVI void mma208(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, %106, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;                                        // [tile0 288 x 128][tile1 288 x 128][tile2 288 x 32]
  uint8_t* sA = sB + B_ALL;                                  // [2 pairs][2 stages][A_STAGE]
  uint8_t* sC = sA + 4 * A_STAGE;                            // [NWG][C_BUF]
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sC + NWG * C_BUF);   // [3]
  uint64_t* aFull = bFull + 4;                               // [2 pairs][2 stages]
  uint64_t* aEmpty = aFull + 4;                              // [2 pairs][2 stages], one arrive a warpgroup of the pair
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.np + 63) / 64;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma2, &p.mb, &p.mb2, &p.mp);
    for (int i = 0; i < 3; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 4; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  // (thread 0 the producer as well: every block of a whose stage is free at the start, b, then - after warpgroup 0's first
  // block - the fifth block into the stage the first one freed)
  auto issueA = [&](int rb) {
    const int pr = rb & 1, idx = rb >> 1, st = idx & 1;
    if (idx >= 2) barWait(aEmpty + 2 * pr + st, ((idx >> 1) - 1) & 1);
    uint64_t* bar = aFull + 2 * pr + st;
    barExpect(bar, (uint32_t)(p.k3 ? A_STAGE : 2 * A_T));
    const uint32_t dst = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    tma3(dst, &p.ma, bar, 0, rb * 64, c);
    tma3(dst + A_T, &p.ma, bar, 128, rb * 64, c);
    if (p.k3) tma3(dst + 2 * A_T, &p.ma2, bar, 256, rb * 64, c);
  };
  if (tid == 0) {
    for (int rb = 0; rb < R && rb < 2; ++rb) issueA(rb);
    for (int kt = 0; kt < (p.k3 ? 3 : 2); ++kt) {      // (claude, k3 = 0 where np <= 256: the 32-byte k tile at 256 is zeros)
      const uint32_t tb = kt < 2 ? (uint32_t)B_T : (uint32_t)B_T2, rowB = kt < 2 ? 128u : 32u;
      barExpect(bFull + kt, tb);
      const CUtensorMap* m = kt < 2 ? &p.mb : &p.mb2;
      tma3(su(sB) + kt * B_T, m, bFull + kt, kt * 128, 0, c);
      tma3(su(sB) + kt * B_T + BROWS * rowB, m, bFull + kt, kt * 128, BROWS, c);
    }
    for (int rb = 2; rb < R && rb < 4; ++rb) issueA(rb);
  }
  const int pr = wg >> 1, h = wg & 1, lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  uint8_t* myC = sC + wg * C_BUF;
  const uint32_t bh = su(sB) + (uint32_t)(h * BROWS * 128), bh2 = su(sB) + (uint32_t)(2 * B_T + h * BROWS * 32);
  const int colOk = p.np - h * BROWS;               // (the columns this half has: the rest is not stored)
  for (int idx = 0, rb = pr; rb < R; ++idx, rb += 2) {
    const int st = idx & 1;
    barWait(aFull + 2 * pr + st, (idx >> 1) & 1);
    const uint32_t a0 = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    float d[72];
    if (idx == 0) barWait(bFull, 0);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma0(d, desc128(a0), desc128(bh));
#pragma unroll
    for (int ks = 1; ks < 4; ++ks) mma1(d, desc128(a0 + ks * 32), desc128(bh + ks * 32));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (idx == 0) barWait(bFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma1(d, desc128(a0 + A_T + ks * 32), desc128(bh + B_T + ks * 32));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (p.k3) {
      if (idx == 0) barWait(bFull + 2, 0);
      mma1(d, desc32(a0 + 2 * A_T), desc32(bh2));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    // (the previous block's store has read the staging buffer by now - waited while the products ran)
    if (idx > 0) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 72; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");    // (the stage read by every warp's products; the staging free)
    if (issuer) barArrive(aEmpty + 2 * pr + st);
    if (p.trig == 2 && rb + 1 == R) { PDL_TRIGGER(); }       // (the pair that has the last row block: the first call counts)
    if (tid == 0 && idx == 0 && R > 4) issueA(4);
    const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
    for (int j = 0; j < 18; ++j) {
      *reinterpret_cast<uint32_t*>(myC + rr * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
      *reinterpret_cast<uint32_t*>(myC + (rr + 8) * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) {
      if (colOk > 0)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(h * BROWS), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// (np in (512, 544]: 544 is 522 tokens' plane, AF3_LP32) neon-opt-h100's contract528K at BN=192 (3 x 192 = 576 >= 544), the 16-column tail
// dropped, B padded to a 1 KB multiple; reviewed by the reviewer agent. As neon wrote it, for np in (384, 528]:
// BN=176 (3 x 176 = 528), BM=192 (3 consumer WGs + 1 producer WG = 512 thr, setmaxnreg 40/152, REG:128 STACK:0),
// B[kt] combined onto aFull[slot] on rb==rb0 so WGMMA starts after chunk 0 (46 KB), ZeroY direct STG.128/STG.64 BF16,
// fullItems = ((3*C)/sms)*sms run rb=0..2 (0 idle SMs in main waves) while remainder splits 3-way into 1-rb CTAs, PDL both sides.
struct Params544 {
  CUtensorMap ma128, ma32, mb128, mb32;
  CUtensorMap mp;                // (contract544NK: the product bf16 [C][np][np], box {136, 64, 1}, unswizzled)
  __nv_bfloat16* out;
  int np, ldC, fullItems;
  int items;                     // (contract544NK: IPC C - 4 C at 544, 3 C at 400)
  size_t csC;
  float alpha;
  int trig;
};
constexpr int BN544 = 192, BM544 = 192, ST544 = 4;
constexpr int BT128_6 = BN544 * 128, BT32_6 = BN544 * 32, B_ALL6 = (4 * BT128_6 + BT32_6 + 1023) & ~1023;
constexpr int AT128_6 = BM544 * 128, AT32_6 = BM544 * 32;
constexpr int SMEM544 = B_ALL6 + ST544 * AT128_6 + 16 * 8 + 1024;
static_assert(SMEM544 <= 232448, "tc8::contract544K shared memory");

__global__ void __launch_bounds__(512, 1) contract544K(const __grid_constant__ Params544 p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL6;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sA + ST544 * AT128_6);
  uint64_t* aEmpty = aFull + ST544;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int bid = (int)blockIdx.x;
  int item, rb0, rbEnd;
  if (bid < p.fullItems) {
    item = bid; rb0 = 0; rbEnd = 3;
  } else {
    const int sid = bid - p.fullItems;
    item = p.fullItems + sid / 3;
    rb0 = sid % 3; rbEnd = rb0 + 1;
  }
  const int c = item / 3, nb = item - c * 3;
  const int n0 = nb * BN544;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma32, &p.mb128, &p.mb32);
#pragma unroll
    for (int s = 0; s < ST544; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }

  constexpr int NKT = 5;
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      int seq = 0;
      for (int rb = rb0; rb < rbEnd; ++rb) {
        const bool firstRb = (rb == rb0);
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= ST544) { barWait(aEmpty + slot, ((seq - ST544) >> 2) & 1); }
          if (kt < 4) {
            barExpect(aFull + slot, (uint32_t)(AT128_6 + (firstRb ? BT128_6 : 0)));
            tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma128, aFull + slot, kt * 128, rb * BM544, c);
            if (firstRb) { tma3(su(sB) + (uint32_t)(kt * BT128_6), &p.mb128, aFull + slot, kt * 128, n0, c); }
          } else {
            barExpect(aFull + slot, (uint32_t)(AT32_6 + (firstRb ? BT32_6 : 0)));
            tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma32, aFull + slot, 512, rb * BM544, c);
            if (firstRb) { tma3(su(sB) + (uint32_t)(4 * BT128_6), &p.mb32, aFull + slot, 512, n0, c); }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const uint32_t sA_wg = su(sA) + (uint32_t)(wg * 64 * 128);
  const uint32_t sA_wg32 = su(sA) + (uint32_t)(wg * 64 * 32);
  const uint32_t sB_u = su(sB);
  const float al = p.alpha;
  const bool wgLead = (wiw == 0 && lane == 0);
  const bool fullN = (n0 + BN544 <= p.np);
  __nv_bfloat16* cBase = p.out + (size_t)c * p.csC + n0;

  int seq = 0;
  for (int rb = rb0; rb < rbEnd; ++rb) {
    float acc[96]{};
#pragma unroll
    for (int kt = 0; kt < NKT; ++kt, ++seq) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(aFull + slot, ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (kt < 4) {
        const uint32_t a0 = sA_wg + (uint32_t)(slot * AT128_6);
        const uint32_t b0 = sB_u + (uint32_t)(kt * BT128_6);
        if (kt == 0) { mma192<0>(acc, desc128(a0), desc128(b0)); }
        else         { mma192<1>(acc, desc128(a0), desc128(b0)); }
        mma192<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
        mma192<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
        mma192<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
      } else {
        const uint32_t a0 = sA_wg32 + (uint32_t)(slot * AT128_6);
        const uint32_t b0 = sB_u + (uint32_t)(4 * BT128_6);
        mma192<1>(acc, desc32(a0), desc32(b0));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
    if (p.trig == 2 && rb + 1 == rbEnd) { PDL_TRIGGER(); }
    const int r0 = rb * BM544 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int gg = 0; gg < 6; ++gg) {
      const int b = gg * 16;
      const int cOff = gg * 32 + tig * 8;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        const uint32_t w0 = packB(acc[b+o+0]*al,  acc[b+o+1]*al);
        const uint32_t w1 = packB(acc[b+o+4]*al,  acc[b+o+5]*al);
        const uint32_t w2 = packB(acc[b+o+8]*al,  acc[b+o+9]*al);
        const uint32_t w3 = packB(acc[b+o+12]*al, acc[b+o+13]*al);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
        const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
        const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
        if (row < p.np && (fullN || n0 + cOff < p.np)) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(cBase + (size_t)row * p.ldC + cOff) = out4;
        }
      }
    }
  }
#endif
}

// (fable) contract544NK: contract544K in items of 136 columns of b - four a channel, 4 x 136 = 544, so none of the columns
// computed is padding (three of 192 make 576) - on persistent blocks, with the store off the tensor cores' path:
//  - b's block is 74 KB (104), which leaves room beside the four stages of a for the row block's product staged in shared
//    memory, [64][136] bf16 a warpgroup, stored by TMA while the next row block's products run (tc8::contractK's epilogue).
//    contract544K's goes to global memory in 12 16-byte stores a thread behind two rounds of shuffles, some 370
//    instructions a thread and 1.9 us a row block in which its tensor cores wait. Row-major at 68 words a row a warp's
//    32 stores land in 32 banks ((4 rr + 4 j + tig) mod 32 over the eight rows and four threads of a store);
//  - grid = min(items, SMs) and a block takes the items bid, bid + grid, ...: the loads run on across them, so the
//    next item's planes come in under this one's last products and store, where a block an item starts with ~5 us
//    of nothing but loads.
// The sums are the same sums in the same order (a row of a against a row of b over K, four k-32 steps a tile): the same
// bytes as contract544K. On a 132-SM GH200, 128 channels at np 544: 62.5 -> 56.6 us a call back to back, where every
// plane comes from DRAM; in the trunk, behind the kernel that wrote the planes, -1.4 ms at 522 tokens in 8-bit (four
// alternating rounds: -0.9, -0.2, -1.4, -3.0). The kernel moves 151.6 MB a call at ~2.7 TB/s on a card that streams
// 3.4-3.8: what is left is bytes, not instructions. AF3_TC544_N=0: contract544K.
constexpr int BN5N = 136, BT128_N = BN5N * 128, BT32_N = BN5N * 32, B_ALLN = (4 * BT128_N + BT32_N + 1023) & ~1023;
constexpr int CBN = 64 * BN5N * 2;
constexpr int SMEM544N = B_ALLN + ST544 * AT128_6 + 3 * CBN + 16 * 8 + 1024;
static_assert(SMEM544N <= 232448 && (BT128_N % 1024) == 0 && (CBN % 128) == 0, "tc8::contract544NK shared memory");

// (claude) NK128: K's 128-byte tiles before the 32-byte one - 4 at np 544 (K to 544), 3 at np in (384, 416] (K to 416: the
// tile at 384 is 32 bytes). Rows: three 192-row blocks either way; a 64-row store that would start past np is not issued
template <int NK128>
__global__ void __launch_bounds__(512, 1) contract544NK(const __grid_constant__ Params544 p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;                                           // [4 tiles 136 x 128][136 x 32], 128B / 32B swizzle
  uint8_t* sA = sB + B_ALLN;                                    // [4 stages][192 x 128]
  uint8_t* sC = sA + ST544 * AT128_6;                           // [3 warpgroups][64][136] bf16
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sC + 3 * CBN);
  uint64_t* aEmpty = aFull + ST544;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma32, &p.mb128, &p.mb32, &p.mp);
#pragma unroll
    for (int s = 0; s < ST544; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }

  constexpr int NKT = NK128 + 1, IPC = NK128 == 4 ? 4 : 3;     // (136-column items a channel: 4 x 136 = 544, 3 x 136 = 408)
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      // (seq runs on across the items. A stage is refilled once the three warpgroups' products on it are done; with it, on an
      // item's first row block, goes b's tile kt - four loads after the last products on that tile, tile kt of the item
      // before's last row block: the stage this load waited for held the tile after it)
      int seq = 0;
      for (int it = 0; it < nItems; ++it) {
        const int item = bid + it * gridN, c = item / IPC, n0 = (item % IPC) * BN5N;
        for (int rb = 0; rb < 3; ++rb) {
#pragma unroll
          for (int kt = 0; kt < NKT; ++kt, ++seq) {
            const int slot = seq & 3;
            if (seq >= ST544) { barWait(aEmpty + slot, ((seq - ST544) >> 2) & 1); }
            if (kt < NK128) {
              barExpect(aFull + slot, (uint32_t)(AT128_6 + (rb == 0 ? BT128_N : 0)));
              tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma128, aFull + slot, kt * 128, rb * BM544, c);
              if (rb == 0) { tma3(su(sB) + (uint32_t)(kt * BT128_N), &p.mb128, aFull + slot, kt * 128, n0, c); }
            } else {
              barExpect(aFull + slot, (uint32_t)(AT32_6 + (rb == 0 ? BT32_N : 0)));
              tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma32, aFull + slot, NK128 * 128, rb * BM544, c);
              if (rb == 0) { tma3(su(sB) + (uint32_t)(4 * BT128_N), &p.mb32, aFull + slot, NK128 * 128, n0, c); }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const uint32_t sA_wg = su(sA) + (uint32_t)(wg * 64 * 128);
  const uint32_t sA_wg32 = su(sA) + (uint32_t)(wg * 64 * 32);
  const uint32_t sB_u = su(sB);
  const float al = p.alpha;
  const bool wgLead = (wiw == 0 && lane == 0);
  uint8_t* myC = sC + wg * CBN;
  const uint32_t rr = (uint32_t)(16 * wiw + g);
  bool stored = false;

  int seq = 0;
  for (int it = 0; it < nItems; ++it) {
    const int item = bid + it * gridN, c = item / IPC, n0 = (item % IPC) * BN5N;
    for (int rb = 0; rb < 3; ++rb) {
      float acc[68]{};
#pragma unroll
      for (int kt = 0; kt < NKT; ++kt, ++seq) {
        const int slot = seq & 3, ph = (seq >> 2) & 1;
        barWait(aFull + slot, ph);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if (kt < NK128) {
          const uint32_t a0 = sA_wg + (uint32_t)(slot * AT128_6);
          const uint32_t b0 = sB_u + (uint32_t)(kt * BT128_N);
          if (kt == 0) { mma136<0>(acc, desc128(a0), desc128(b0)); }
          else         { mma136<1>(acc, desc128(a0), desc128(b0)); }
          mma136<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
          mma136<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
          mma136<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
        } else {
          const uint32_t a0 = sA_wg32 + (uint32_t)(slot * AT128_6);
          const uint32_t b0 = sB_u + (uint32_t)(4 * BT128_N);
          mma136<1>(acc, desc32(a0), desc32(b0));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
      if (p.trig == 2 && rb == 2 && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < 68; ++i) { asm volatile("" : "+f"(acc[i]) :: "memory"); }
      // (the row block before's store has read the staging - it had this block's products to do it in; the barrier holds the
      // warpgroup's other warps to that)
      if (stored) {
        if (wgLead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      // (alpha 1 - AF3's - is no multiply: x * 1 is x, the same bytes)
      auto stage = [&](auto sc) {
#pragma unroll
        for (int j = 0; j < 17; ++j) {
          *reinterpret_cast<uint32_t*>(myC + rr * (BN5N * 2) + (8 * j + 2 * tig) * 2) = packB(sc(acc[4 * j]), sc(acc[4 * j + 1]));
          *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (BN5N * 2) + (8 * j + 2 * tig) * 2) = packB(sc(acc[4 * j + 2]), sc(acc[4 * j + 3]));
        }
      };
      if (al == 1.f) { stage([](float x) { return x; }); }
      else { stage([al](float x) { return x * al; }); }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      // (rows and columns past np: the map clips them)
      if (wgLead) {
        if (rb * BM544 + wg * 64 < p.np) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(myC)), "r"(n0), "r"(rb * BM544 + wg * 64), "r"(c) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (wgLead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

// (rows: the plane's rows that are read - past them a load is zeros and no traffic. K is np whatever the rows are)
inline CUtensorMap map3L544(const void* ptr, int np, int ldA, size_t csA, int C,
                            uint32_t boxC, uint32_t boxR, CUtensorMapSwizzle sw, int rows) {
  return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr,
                    { (uint64_t)np, (uint64_t)rows, (uint64_t)C },
                    { (uint64_t)ldA, (uint64_t)csA },
                    { boxC, boxR, 1u }, sw);
}

inline bool contract400_1ctaLaunch(int np, size_t cs, int C, float alpha, const void* a, const void* b,
                                   void* p, int L, bool outE4M3, const float* dScale, bool warmOnly = false);

// p = alpha a b^T per channel, as triContractTN(fp8) - false where it does not apply (then cuBLASLt)
// (L: the tokens, where the caller knows that rows of a and b from L up are padding - 0: every row is read)
inline bool contract(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, int L = 0) {
  static const int env = getenv("AF3_TC8") ? atoi(getenv("AF3_TC8")) : 1;
  static const bool hopper = hopperKernels();
  if (!env || !hopper || np % 16 || cs != (size_t)np * np) return false;
  // (np in (512, 544]: contract544K - else past 288 cuBLASLt. AF3_TC8_544=0: cuBLASLt)
  static const int env544 = getenv("AF3_TC8_544") ? atoi(getenv("AF3_TC8_544")) : 1;
  if (np > NPMAX) {
    // (claude) np in (384, 416] - 400 tokens' plane (AF3_LP32: np 416, L 400): contract544NK<3>, whose three 136-column items
    // cover columns 0..407 only. So only where the product's store map ends by 408: np <= 408, or L known in (384, 400] with
    // the L/LS trimming on (the map's columns are L rounded up to 16: 400 -> 400, 401 -> 416). Else cuBLASLt. AF3_TC400=0: off
    static const int env400 = getenv("AF3_TC400") ? atoi(getenv("AF3_TC400")) : 1;
    static const int envL4 = getenv("AF3_TC544_L") ? atoi(getenv("AF3_TC544_L")) : 1;
    static const int envLS4 = getenv("AF3_TC544_LS") ? atoi(getenv("AF3_TC544_LS")) : 1;
    const bool at400 = env400 && np > 384 && np <= 416 && (np <= 408 || (envL4 && envLS4 && L > 384 && L <= 400));
    if (!env544 || !(at400 || (np > 512 && np <= 544)) || (((uintptr_t)p & 15) != 0)) return false;
    static const int sms = [] { int dev = 0, s = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
    // (fable) contract544NK, above: 136-column items on persistent blocks. AF3_TC544_N=0: contract544K
    static const int envN = getenv("AF3_TC544_N") ? atoi(getenv("AF3_TC544_N")) : 1;
    const uint32_t bn = (envN || at400) ? (uint32_t)BN5N : (uint32_t)BN544;
    // (fable) The planes' rows from L up are padding (np 544 for 522 tokens: 4% of each plane): the maps end at L, so a
    // load there is zeros without the traffic, and the product's padding rows and columns are zeros. K stays np - every
    // term of every sum. AF3_TC544_L=0: the rows to np, as before
    static const int envL = getenv("AF3_TC544_L") ? atoi(getenv("AF3_TC544_L")) : 1;
    const int rows = (envL && L > (at400 ? 384 : 512) && L < np) ? L : np;    // (L > 512: every load and store box starts inside the map)
    Params544 pr{};
    pr.ma128 = map3L544(a, np, np, cs, C, 128u, (uint32_t)BM544, CU_TENSOR_MAP_SWIZZLE_128B, rows);
    pr.ma32  = map3L544(a, np, np, cs, C, 32u,  (uint32_t)BM544, CU_TENSOR_MAP_SWIZZLE_32B, rows);
    pr.mb128 = map3L544(b, np, np, cs, C, 128u, bn, CU_TENSOR_MAP_SWIZZLE_128B, rows);
    pr.mb32  = map3L544(b, np, np, cs, C, 32u,  bn, CU_TENSOR_MAP_SWIZZLE_32B, rows);
    pr.out = p; pr.np = np; pr.ldC = np; pr.csC = cs; pr.alpha = alpha;
    static const int trig544 = pdlTrigMode("AF3_TC544_TRIG");
    pr.trig = trig544;
    if (envN || at400) {
      // (np > 512: each of the 64-row stores has rows inside the plane, each item columns)
      // (AF3_TC544_LS=1: the product's rows from L up and columns from L's sector up - zeros - are not stored: as AF3_TC8_LS below)
      static const int envLS5 = getenv("AF3_TC544_LS") ? atoi(getenv("AF3_TC544_LS")) : 1;
      const int pdr = (envLS5 && rows < np) ? rows : np, pdc = std::min(np, (pdr + 15) / 16 * 16);
      pr.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, { (uint64_t)pdc, (uint64_t)pdr, (uint64_t)C }, { (uint64_t)np * 2, (uint64_t)cs * 2 },
                         { (uint32_t)BN5N, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
      pr.items = (at400 ? 3 : 4) * C;
      const unsigned gridN = (unsigned)std::min(pr.items, sms);
      static LF_TLS bool attrN = false;
      if (!attrN) {
        smemAttrNamed(contract544NK<4>, (size_t)SMEM544N, "tc8::contract544NK");
        smemAttrNamed(contract544NK<3>, (size_t)SMEM544N, "tc8::contract544NK<3>");
        attrN = true;
      }
      static const int envMaster = getenv("AF3_TC400_1CTA") ? atoi(getenv("AF3_TC400_1CTA")) : 1;
      static const int env400_1 = getenv("AF3_TC8_400_1CTA") ? atoi(getenv("AF3_TC8_400_1CTA")) : envMaster;
      if (at400 && envMaster && env400_1 && (np <= 400 || (L > 320 && L <= 400))) {
        return contract400_1ctaLaunch(np, cs, C, alpha, a, b, p, L, false, nullptr, false);
      }
      if (at400) {
        if (env == 2 || env544 == 2) contract544NK<3><<<gridN, 512, (size_t)SMEM544N, STREAM>>>(pr);
        else pdlLaunch(contract544NK<3>, dim3(gridN), dim3(512), (size_t)SMEM544N, pr);
      } else {
        if (env == 2 || env544 == 2) contract544NK<4><<<gridN, 512, (size_t)SMEM544N, STREAM>>>(pr);
        else pdlLaunch(contract544NK<4>, dim3(gridN), dim3(512), (size_t)SMEM544N, pr);
      }
      return true;
    }
    const int totalItems = C * 3;
    // (the remainder split three ways only where that saves a row-block wave - not at 128 channels on 132 SMs; AF3_TC8_544_SPLIT=1: always)
    static const int splitEnv = getenv("AF3_TC8_544_SPLIT") ? atoi(getenv("AF3_TC8_544_SPLIT")) : 0;
    const int rem = totalItems % sms;
    const int wSplit = 3 * (totalItems / sms) + (3 * rem + sms - 1) / sms, wWhole = 3 * ((totalItems + sms - 1) / sms);
    pr.fullItems = (splitEnv || wSplit < wWhole) ? (totalItems / sms) * sms : totalItems;
    const unsigned grid = (unsigned)(pr.fullItems + (totalItems - pr.fullItems) * 3);
    static LF_TLS bool attr6 = false;
    if (!attr6) { smemAttrNamed(contract544K, (size_t)SMEM544, "tc8::contract544K"); attr6 = true; }
    if (env == 2 || env544 == 2) contract544K<<<grid, 512, (size_t)SMEM544, STREAM>>>(pr);
    else pdlLaunch(contract544K, dim3(grid), dim3(512), (size_t)SMEM544, pr);
    return true;
  }
  if (np < 160) return false;
  Params pr;
  // (fable) As at 544: the planes' rows from L up are padding (np 288 for 261 tokens: 9% of each plane), so the load maps
  // end at L - a load there is zeros without the traffic - and K stays np. AF3_TC8_L=0: the rows to np, as before
  static const int envL8 = getenv("AF3_TC8_L") ? atoi(getenv("AF3_TC8_L")) : 1;
  // (only where every box of a's and b's rows and of the product still starts inside its map: b's second half at row
  // BROWS, the last 64-row block of a. The K boxes are as they were)
  const int rows = (envL8 && L < np && L > BROWS && L > 64 * ((np + 63) / 64 - 1)) ? L : np;
  // (fable) AF3_TC8_LS=1: the product's rows from L up and its columns from L's 32-byte sector up (zeros, by the above) are
  // not stored either - 14% of the product at 261 tokens, and a write is the dear half of the traffic (a row cut inside a
  // sector costs what it saves: measured). Only where no reader of the product goes past L
  static const int envLS = getenv("AF3_TC8_LS") ? atoi(getenv("AF3_TC8_LS")) : 1;
  const int pdr = (envLS && rows < np) ? rows : np, pdc = std::min(np, (pdr + 15) / 16 * 16);
  const std::array<uint64_t, 3> dims = { (uint64_t)np, (uint64_t)rows, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)np, (uint64_t)cs };
  // (fable) contractK's five tensor maps without L2 promotion (tc5a::map3 asks for 256 B): the same bytes, trunk -0.28 ms at 200
  // tokens 8-bit --approx (8 of 10 rounds), -0.32 ms plain (6 of 6) on a GH200; on an H100 SXM the same switch on these planes
  // was -0.40 ms of kernel time. contract544NK's maps, where it measured flat, stay at 256 B. AF3_TC8_L2P=3: 256 B here too.
  static const int l2p = getenv("AF3_TC8_L2P") ? atoi(getenv("AF3_TC8_L2P")) : 0;
  pr.ma = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.ma2 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, l2p);
  pr.mb = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 128, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.mb2 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, { 32, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, l2p);
  pr.mp = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, { (uint64_t)pdc, (uint64_t)pdr, (uint64_t)C }, { (uint64_t)np * 2, (uint64_t)cs * 2 },
                     { (uint32_t)BROWS, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
  pr.np = np; pr.alpha = alpha;
  static const int envK3 = getenv("AF3_TC8_K3") ? atoi(getenv("AF3_TC8_K3")) : 0;
  pr.k3 = (envK3 || np > 256) ? 1 : 0;
  static const int trigEnv = pdlTrigMode("AF3_TC8_TRIG");
  pr.trig = trigEnv;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc8::contractK"); attr = true; }
  if (env == 2) contractK<<<(unsigned)C, NTHR, (size_t)SMEM, STREAM>>>(pr);
  else pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}

// 1-CTA/channel resident-B E4M3 contraction for np in (384, 416], rows <= 400 (128 CTAs = 1 wave on 132 SMs).
// Keeps full 400x416 B resident in SMEM (166.4 KB), streams 64x128 A through a 4-stage ring (32 KB), splits 400 N-cols as
// 208 (wg=0) + 192 (wg=1) with 384 threads (168 regs/thr native, 0 spills). Reads A 1x, B 1x, writes P 1x.
// OUT_E4M3=false: BF16 output (2-pass 32-row TMA store); OUT_E4M3=true: E4M3 scaled output via dScale (1-pass 64-row TMA store).
constexpr int BN4_0 = 208, BN4_1 = 192, ST4_1 = 4;
constexpr int BT128_4 = 400 * 128, BT32_4 = 400 * 32, B_USED4 = 3 * BT128_4 + BT32_4;
constexpr int B_ALL4 = (B_USED4 + 2 * ST4_1 * 8 + 1023) & ~1023;
constexpr int AT128_4 = 64 * 128, AT32_4 = 64 * 32;
constexpr int C4_0 = 64 * BN4_0, C4_1 = 64 * BN4_1;   // 13,312 + 12,288 = 25,600 B (32 rows bf16 OR 64 rows e4m3)
constexpr int SMEM400_1 = B_ALL4 + ST4_1 * AT128_4 + C4_0 + C4_1;
static_assert(SMEM400_1 <= 232448 && (BN4_0 * 128) % 1024 == 0 && (BN4_1 * 128) % 1024 == 0 &&
              (BN4_0 * 32) % 256 == 0 && (BN4_1 * 32) % 256 == 0 && (C4_0 % 128) == 0 && (C4_1 % 128) == 0,
              "tc8::contract400_1ctaK shared memory");

struct Params400_1 {
  CUtensorMap ma128, ma32, mb128_0, mb128_1, mb32_0, mb32_1, mp0, mp1;
  const float* dScale;
  int items, R, rows, trig;
  float alpha;
};

#if LF_TC8
template <int BN, bool OUT_E4M3>
TC8_DEVI void wg400_1cta(const Params400_1& p, uint32_t sA_u, uint32_t sB128_u, uint32_t sB32_u,
                         uint64_t* aFull, uint64_t* aEmpty, uint8_t* myC, const CUtensorMap* mp,
                         int wg, int col0, int wiw, int g, int q, bool wgLead) {
  constexpr int NR = BN / 2;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  const float sc = OUT_E4M3 ? (p.alpha * (*p.dScale)) : p.alpha;
  const uint32_t rrHalf = (uint32_t)(16 * (wiw & 1) + g);
  const uint32_t rrFull = (uint32_t)(16 * wiw + g);
  bool stored = false;
  int seq = 0;
  for (int it = 0; it < nItems; ++it) {
    const int c = bid + it * gridN;
    for (int rb = 0; rb < p.R; ++rb) {
      float acc[NR];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt, ++seq) {
        const int slot = seq & 3, ph = (seq >> 2) & 1;
        barWait(aFull + slot, (uint32_t)ph);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA_u + (uint32_t)(slot * AT128_4);
        if (kt < 3) {
          const uint32_t b0 = sB128_u + (uint32_t)(kt * BT128_4);
          if constexpr (BN == 208) {
            if (kt == 0) { mma208<0>(acc, desc128(a0), desc128(b0)); }
            else         { mma208<1>(acc, desc128(a0), desc128(b0)); }
            mma208<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
            mma208<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
            mma208<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
          } else {
            if (kt == 0) { mma192<0>(acc, desc128(a0), desc128(b0)); }
            else         { mma192<1>(acc, desc128(a0), desc128(b0)); }
            mma192<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
            mma192<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
            mma192<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
          }
        } else {
          if constexpr (BN == 208) { mma208<1>(acc, desc32(a0), desc32(sB32_u)); }
          else                     { mma192<1>(acc, desc32(a0), desc32(sB32_u)); }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
      if (p.trig == 2 && rb + 1 == p.R && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(acc[i]) :: "memory"); }
      const int rBase = rb * 64;
      if constexpr (OUT_E4M3) {
        if (stored && wgLead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
#pragma unroll
        for (int j = 0; j < NR / 4; ++j) {
          *reinterpret_cast<uint16_t*>(myC + rrFull * BN + (8 * j + 2 * q)) = packE8(sc * acc[4 * j], sc * acc[4 * j + 1]);
          *reinterpret_cast<uint16_t*>(myC + (rrFull + 8) * BN + (8 * j + 2 * q)) = packE8(sc * acc[4 * j + 2], sc * acc[4 * j + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
        if (wgLead) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(mp), "r"(su(myC)), "r"(col0), "r"(rBase), "r"(c) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        stored = true;
      } else {
        auto stageHalf = [&](auto fn) {
#pragma unroll
          for (int j = 0; j < NR / 4; ++j) {
            *reinterpret_cast<uint32_t*>(myC + rrHalf * (BN * 2) + (8 * j + 2 * q) * 2) = packB(fn(acc[4 * j]), fn(acc[4 * j + 1]));
            *reinterpret_cast<uint32_t*>(myC + (rrHalf + 8) * (BN * 2) + (8 * j + 2 * q) * 2) = packB(fn(acc[4 * j + 2]), fn(acc[4 * j + 3]));
          }
        };
        if (stored && wgLead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
        if (wiw < 2) {
          if (sc == 1.f) { stageHalf([](float x) { return x; }); }
          else           { stageHalf([sc](float x) { return sc * x; }); }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
        if (wgLead) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(mp), "r"(su(myC)), "r"(col0), "r"(rBase), "r"(c) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        stored = true;
        if (rBase + 32 < p.rows) {
          if (wgLead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
          if (wiw >= 2) {
            if (sc == 1.f) { stageHalf([](float x) { return x; }); }
            else           { stageHalf([sc](float x) { return sc * x; }); }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
          if (wgLead) {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(mp), "r"(su(myC)), "r"(col0), "r"(rBase + 32), "r"(c) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          stored = true;
        }
      }
    }
  }
  if (wgLead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif

template <bool OUT_E4M3>
__global__ void __launch_bounds__(384, 1) contract400_1ctaK(const __grid_constant__ Params400_1 p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL4;
  uint8_t* sC = sA + ST4_1 * AT128_4;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sB + B_USED4);
  uint64_t* aEmpty = aFull + ST4_1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma32, &p.mb128_0, &p.mb128_1, &p.mb32_0, &p.mb32_1, &p.mp0, &p.mp1);
#pragma unroll
    for (int s = 0; s < ST4_1; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  if (wg == 2) {
    if (tid == 256) {
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const int nItems = (p.items - bid + gridN - 1) / gridN;
      int seq = 0;
      for (int it = 0; it < nItems; ++it) {
        const int c = bid + it * gridN;
        for (int rb = 0; rb < p.R; ++rb) {
#pragma unroll
          for (int kt = 0; kt < 4; ++kt, ++seq) {
            const int slot = seq & 3;
            if (seq >= ST4_1) { barWait(aEmpty + slot, (uint32_t)(((seq - ST4_1) >> 2) & 1)); }
            const uint32_t dstA = su(sA) + (uint32_t)(slot * AT128_4);
            if (kt < 3) {
              barExpect(aFull + slot, (uint32_t)(AT128_4 + (rb == 0 ? BT128_4 : 0)));
              tma3(dstA, &p.ma128, aFull + slot, kt * 128, rb * 64, c);
              if (rb == 0) {
                tma3(su(sB) + (uint32_t)(kt * BT128_4), &p.mb128_0, aFull + slot, kt * 128, 0, c);
                tma3(su(sB) + (uint32_t)(kt * BT128_4 + BN4_0 * 128), &p.mb128_1, aFull + slot, kt * 128, BN4_0, c);
              }
            } else {
              barExpect(aFull + slot, (uint32_t)(AT32_4 + (rb == 0 ? BT32_4 : 0)));
              tma3(dstA, &p.ma32, aFull + slot, 384, rb * 64, c);
              if (rb == 0) {
                tma3(su(sB) + (uint32_t)(3 * BT128_4), &p.mb32_0, aFull + slot, 384, 0, c);
                tma3(su(sB) + (uint32_t)(3 * BT128_4 + BN4_0 * 32), &p.mb32_1, aFull + slot, 384, BN4_0, c);
              }
            }
          }
        }
      }
    }
    return;
  }
  const bool wgLead = (wiw == 0 && lane == 0);
  if (wg == 0) {
    wg400_1cta<BN4_0, OUT_E4M3>(p, su(sA), su(sB), su(sB) + (uint32_t)(3 * BT128_4), aFull, aEmpty,
                                sC, &p.mp0, 0, 0, wiw, lane >> 2, lane & 3, wgLead);
  } else {
    wg400_1cta<BN4_1, OUT_E4M3>(p, su(sA), su(sB) + (uint32_t)(BN4_0 * 128), su(sB) + (uint32_t)(3 * BT128_4 + BN4_0 * 32),
                                aFull, aEmpty, sC + C4_0, &p.mp1, 1, BN4_0, wiw, lane >> 2, lane & 3, wgLead);
  }
#endif
}

inline bool contract400_1ctaLaunch(int np, size_t cs, int C, float alpha, const void* a, const void* b,
                                   void* p, int L, bool outE4M3, const float* dScale, bool warmOnly) {
  static const int sms = [] { int dev = 0, s = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr400 = false;
  if (!attr400) {
    smemAttrNamed(contract400_1ctaK<false>, (size_t)SMEM400_1, "tc8::contract400_1ctaK<bf16>");
    smemAttrNamed(contract400_1ctaK<true>,  (size_t)SMEM400_1, "tc8::contract400_1ctaK<e4m3>");
    attr400 = true;
  }
  if (warmOnly) return true;
  const int rows = (L > 320 && L < np) ? L : np;
  const int pdc = std::min(400, (rows + 15) / 16 * 16);
  static const int l2p = getenv("AF3_TC8_400_L2P") ? atoi(getenv("AF3_TC8_400_L2P")) : 0;
  const std::array<uint64_t, 3> dimsAB = { (uint64_t)np, (uint64_t)rows, (uint64_t)C };
  const std::array<uint64_t, 2> strAB  = { (uint64_t)np, (uint64_t)cs };
  Params400_1 pr{};
  pr.ma128   = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsAB, strAB, { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.ma32    = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsAB, strAB, { 32u,  64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);
  pr.mb128_0 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, { 128u, (uint32_t)BN4_0, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.mb128_1 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, { 128u, (uint32_t)BN4_1, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p);
  pr.mb32_0  = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, { 32u,  (uint32_t)BN4_0, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);
  pr.mb32_1  = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsAB, strAB, { 32u,  (uint32_t)BN4_1, 1u }, CU_TENSOR_MAP_SWIZZLE_32B,  l2p);
  if (outE4M3) {
    pr.mp0 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, p, { (uint64_t)pdc, (uint64_t)rows, (uint64_t)C },
                   { (uint64_t)np, (uint64_t)cs }, { (uint32_t)BN4_0, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
    pr.mp1 = map3p(CU_TENSOR_MAP_DATA_TYPE_UINT8, p, { (uint64_t)pdc, (uint64_t)rows, (uint64_t)C },
                   { (uint64_t)np, (uint64_t)cs }, { (uint32_t)BN4_1, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
  } else {
    pr.mp0 = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, { (uint64_t)pdc, (uint64_t)rows, (uint64_t)C },
                   { (uint64_t)np * 2, (uint64_t)cs * 2 }, { (uint32_t)BN4_0, 32u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
    pr.mp1 = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, { (uint64_t)pdc, (uint64_t)rows, (uint64_t)C },
                   { (uint64_t)np * 2, (uint64_t)cs * 2 }, { (uint32_t)BN4_1, 32u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
  }
  pr.dScale = dScale; pr.items = C; pr.R = (rows + 63) / 64; pr.rows = rows; pr.alpha = alpha;
  static const int trig400 = pdlTrigMode("AF3_TC8_400_TRIG");
  pr.trig = trig400;
  const unsigned grid = (unsigned)std::min(C, sms);
  if (outE4M3) { pdlLaunch(contract400_1ctaK<true>,  dim3(grid), dim3(384), (size_t)SMEM400_1, pr); }
  else         { pdlLaunch(contract400_1ctaK<false>, dim3(grid), dim3(384), (size_t)SMEM400_1, pr); }
  return true;
}

inline bool contract400P8(int np, size_t cs, int C, float alpha, const void* a, const void* b,
                          uint8_t* p, int L, const float* dScale, bool withAmax, bool warmOnly = false) {
  static const int envMaster = getenv("AF3_TC400_1CTA") ? atoi(getenv("AF3_TC400_1CTA")) : 1;
  static const int env = getenv("AF3_TC8_400_P8") ? atoi(getenv("AF3_TC8_400_P8")) : envMaster;
  static const bool hopper = hopperKernels();
  if (!envMaster || !env || !hopper || withAmax || (np % 16) != 0 || cs != (size_t)np * np) return false;
  if (np <= 384 || np > 416 || (((uintptr_t)p & 15) != 0)) return false;
  const bool okRows = (np <= 400) || (L > 320 && L <= 400);
  if (!okRows) return false;
  return contract400_1ctaLaunch(np, cs, C, alpha, a, b, p, L, true, dScale, warmOnly);
}
}  // namespace tc8

// (opus) tc16: the same contraction for the bf16 planes (the 16-bit path), ne <= 272 rows, columns and K, rows ld apart: b resident
// (K in four 128-byte tiles and a 32-byte one, rows padded to 288: 153 KB), a through two 64-row stages; three consumer warpgroups
// split a block's columns 96 | 96 | 80 (every half's rows start on a 32-byte sector), and the block's product is staged back into the
// stage it came through ([64][96] [64][96] [64][80] bf16 is the stage's 34,816 B) and stored by TMA while the other stage's block
// runs. Rows, columns and K past ne: TMA's bounds (zeros in, clipped out).
namespace tc16 {
using namespace tc8;
constexpr int NEMAX = 272, BRP = 288, NWG = 3, NTHR = 128 * NWG;
constexpr int B_T = BRP * 128, B_T4 = BRP * 32, B_ALL = 4 * B_T + B_T4;
constexpr int A_T = 64 * 128, A_T4 = 64 * 32, A_STAGE = 4 * A_T + A_T4;
constexpr int SMEM = B_ALL + 2 * A_STAGE + 8 * 8 + 1024;
static_assert(SMEM <= 232448 && 64 * (96 + 96 + 80) * 2 == A_STAGE, "tc16 shared memory");
struct Params { CUtensorMap ma, ma4, mb, mb4, mp96, mp80; int ne; float alpha; int trig; };
#if LF_TC8
TC8_DEVI void m96a(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m96b(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80a(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80b(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "l"(da), "l"(db));
}
// ...and with f16 operands (the planes a producer keeps in half: the product is bf16 either way)
TC8_DEVI void m96aH(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m96bH(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80aH(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80bH(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "l"(da), "l"(db));
}

// a block's product for one warpgroup's N columns, staged at myC as [64][N] bf16
template <int N>
TC8_DEVI void unit16(const Params& p, uint32_t a0, uint32_t bw, uint32_t bw4, uint64_t* bFull, int idx, uint8_t* myC, int wiw, int g, int q) {
  constexpr int NR = N / 2;
  float d[NR];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint64_t da = desc128(a0 + kt * A_T + ks * 32), db = desc128(bw + kt * B_T + ks * 32);
      if constexpr (N == 96) { if (kt == 0 && ks == 0) m96a(d, da, db); else m96b(d, da, db); }
      else { if (kt == 0 && ks == 0) m80a(d, da, db); else m80b(d, da, db); }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  }
  if constexpr (N == 96) m96b(d, desc32(a0 + 4 * A_T), desc32(bw4)); else m80b(d, desc32(a0 + 4 * A_T), desc32(bw4));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
  asm volatile("barrier.cta.sync 1, 384;\n" ::: "memory");     // (every warpgroup's products have read the stage)
  const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
  for (int j = 0; j < NR / 4; ++j) {
    *reinterpret_cast<uint32_t*>(myC + rr * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
    *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
  }
}
#endif
__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL;                                  // [2 stages][A_STAGE]
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sA + 2 * A_STAGE);   // [5]
  uint64_t* aFull = bFull + 5;                               // [2]
  uint64_t* aEmpty = aFull + 2;                              // [1]: (stage reuse is serialised through thread 0)
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.ne + 63) / 64;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma4, &p.mb, &p.mb4, &p.mp96, &p.mp80);
    for (int i = 0; i < 5; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 2; ++i) barInit(aFull + i, 1);
    barInit(aEmpty, NWG);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  auto issueA = [&](int rb) {
    const int st = rb & 1;
    barExpect(aFull + st, (uint32_t)A_STAGE);
    const uint32_t dst = su(sA) + (uint32_t)(st * A_STAGE);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) tma3(dst + kt * A_T, &p.ma, aFull + st, kt * 64, rb * 64, c);
    tma3(dst + 4 * A_T, &p.ma4, aFull + st, 256, rb * 64, c);
  };
  if (tid == 0) {
    issueA(0);
    for (int kt = 0; kt < 5; ++kt) {
      const uint32_t tb = kt < 4 ? (uint32_t)B_T : (uint32_t)B_T4, rowB = kt < 4 ? 128u : 32u;
      barExpect(bFull + kt, tb);
#pragma unroll
      for (int w = 0; w < 3; ++w) tma3(su(sB) + kt * B_T + w * 96 * rowB, kt < 4 ? &p.mb : &p.mb4, bFull + kt, kt * 64, 96 * w, c);
    }
    if (R > 1) issueA(1);
  }
  const int col0 = 96 * wg;
  const uint32_t bw = su(sB) + (uint32_t)(col0 * 128), bw4 = su(sB) + (uint32_t)(4 * B_T + col0 * 32);
  // (b waited for here, not between the products under rb == 0: that made ptxas serialise every wgmma, C7520 - ChatGPT;
  // -1.7 ms 16-bit trunk on a GH200. tc8's own hoist lost 0.95 ms 8-bit: its first product waits for less of b)
  for (int kt = 0; kt < 5; ++kt) barWait(bFull + kt, 0);
  for (int rb = 0; rb < R; ++rb) {
    const int st = rb & 1;
    barWait(aFull + st, (rb >> 1) & 1);
    if (p.trig == 2 && rb + 1 == R) { PDL_TRIGGER(); }
    uint8_t* stg = sA + st * A_STAGE;
    uint8_t* myC = stg + 64 * col0 * 2;
    if (wg < 2) unit16<96>(p, su(stg), bw, bw4, bFull, rb, myC, wiw, g, q);
    else unit16<80>(p, su(stg), bw, bw4, bFull, rb, myC, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    if (issuer) {
      if (col0 < p.ne)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(wg < 2 ? &p.mp96 : &p.mp80), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (rb + 2 < R) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barArrive(aEmpty);
      }
    }
    if (tid == 0 && rb + 2 < R) {          // (all three stores have read the stage: the block after next into it)
      barWait(aEmpty, rb & 1);
      issueA(rb + 2);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
// (fable) contractRK: contractK's products - the same instructions on the same operands in the same order, so the same bytes -
// with the loads on a ring and the store off it. contractK loads a 64-row block of a into one of two stages, multiplies,
// packs the product into that stage and stores it from there: a block's reload waits for the store to have read the
// stage, behind a b that had to arrive whole (157 KB) before the first product - 3.05 us a row block and 16 us a
// channel on a GH200 even with every plane in L2 and nothing else running. Here:
//  - a comes in tiles of 64 rows x 128 bytes of k (8 KB) through a ring of stages, a fourth warpgroup loading, each tile
//    released by the three warpgroups' products on it (tc8::contract544NK's ring);
//  - b's tile kt (272 rows, two boxes of 136) comes with a's first tile kt, so the first product waits for 43 KB;
//  - the product is staged beside the ring and stored by TMA under the next row block's products.
//  - the staging is swizzled (AF3_TC16_SW=0: plain rows): a warpgroup's 96 columns are a 64-column box under the 128B
//    swizzle and a 32-column one under the 64B (its 80: 64 and 16 under the 32B), which the store's maps undo. In plain
//    192-byte rows a warp's eight rows of a column group share two banks of four words, so each of its 24 stores went four
//    lanes at a time; under the swizzle the eight rows' 16-byte groups fall in eight different places, and stmatrix writes
//    four of the accumulator's 8 x 8 pieces at once: six instructions a thread a row block for 24. The same values to
//    the same elements: the same bytes.
//  - the ring is six stages deep (AF3_TC16_NST=4: the four it had). A stage is asked for again when the tile nst - 1
//    before it is done with, and a tile takes over a microsecond from its request to its barrier: with four stages
//    the products waited 0.3 us for the first tile of each later row block and 0.19 us for every other (a product on
//    a tile is 0.3 us), with six 0.11 and 0.17. Six fill the block's shared memory to the byte: the barriers sit in
//    b's padding and the block trusts the 1,024-byte alignment it declares.
// b stays resident for the item; a is read once. AF3_TC16_R=0: contractK.
constexpr int RA_T = 64 * 128, RST = 6;                                                             // a [6 stages][64 x 128]
constexpr int RB_T = NEMAX * 128, RB_T4 = NEMAX * 32, RB_USED = 4 * RB_T + RB_T4;                   // b [4 tiles 272 x 128][272 x 32]
constexpr int RB_ALL = (RB_USED + 2 * RST * 8 + 1023) & ~1023;                                      // ... and the barriers after it
constexpr int RC = 64 * NEMAX * 2;                                                                  // [64][96 | 96 | 80] bf16
constexpr int SMEMR = RB_ALL + RST * RA_T + RC;
static_assert(SMEMR <= 232448 && (RB_T % 1024) == 0 && ((NEMAX / 2 * 128) % 1024) == 0 && ((NEMAX / 2 * 32) % 256) == 0,
              "tc16::contractRK shared memory");
#if LF_TC8
// (#747: the third warpgroup's narrow forms - 16 or 32 columns where the plane ends by 208 / 224)
TC8_DEVI void m16a(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
    : "l"(da), "l"(db));
}
TC8_DEVI void m16b(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db));
}
TC8_DEVI void m16aH(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
    : "l"(da), "l"(db));
}
TC8_DEVI void m16bH(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db));
}
TC8_DEVI void m32a(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
    : "l"(da), "l"(db));
}
TC8_DEVI void m32b(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db));
}
TC8_DEVI void m32aH(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
    : "l"(da), "l"(db));
}
TC8_DEVI void m32bH(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db));
}
#endif
struct ParamsR { CUtensorMap ma, ma4, mb, mb4, mp96, mp80, mpA, mpB, mpC; int items, R; float alpha; int trig, sw, nst, ne; };
#if LF_TC8
// one warpgroup's N columns of every item of its block (H: the operands f16)
// (KT: K tiles a row block - 5 where ne > 256, 4 for 192 < ne <= 256 (claude, AF3_TC16_RS): the 32-byte k tile at 256 is all
// zeros there and its products add exact zeros, so it is neither loaded nor multiplied)
template <int N, bool H, int KT>
TC8_DEVI void ringWg(const ParamsR& p, uint32_t sA_u, uint32_t bw, uint32_t bw4, uint64_t* aFull, uint64_t* aEmpty, uint8_t* myC,
                     int wg, int col0, int wiw, int g, int q, bool lead) {
  constexpr int NR = N / 2;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  const float al = p.alpha;
  const uint32_t rr = (uint32_t)(16 * wiw + g);
  bool stored = false;
  const int nst = p.nst;
  int seq = 0, slot = 0, lap = 0, prev = 0;
  for (int it = 0; it < nItems; ++it) {
    const int c = bid + it * gridN;
    for (int rb = 0; rb < p.R; ++rb) {
      float d[NR];
#pragma unroll
      for (int kt = 0; kt < KT; ++kt, ++seq, prev = slot, slot = (slot + 1 == nst ? 0 : slot + 1), lap += (slot == 0)) {
        barWait(aFull + slot, lap & 1);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA_u + (uint32_t)(slot * RA_T);
        if (kt < 4) {
          const uint32_t b0 = bw + (uint32_t)(kt * RB_T);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint64_t da = desc128(a0 + ks * 32), db = desc128(b0 + ks * 32);
            if constexpr (H) {
              if constexpr (N == 96) { if (kt == 0 && ks == 0) { m96aH(d, da, db); } else { m96bH(d, da, db); } }
              else if constexpr (N == 80) { if (kt == 0 && ks == 0) { m80aH(d, da, db); } else { m80bH(d, da, db); } }
              else if constexpr (N == 32) { if (kt == 0 && ks == 0) { m32aH(d, da, db); } else { m32bH(d, da, db); } }
              else { if (kt == 0 && ks == 0) { m16aH(d, da, db); } else { m16bH(d, da, db); } }
            } else {
              if constexpr (N == 96) { if (kt == 0 && ks == 0) { m96a(d, da, db); } else { m96b(d, da, db); } }
              else if constexpr (N == 80) { if (kt == 0 && ks == 0) { m80a(d, da, db); } else { m80b(d, da, db); } }
              else if constexpr (N == 32) { if (kt == 0 && ks == 0) { m32a(d, da, db); } else { m32b(d, da, db); } }
              else { if (kt == 0 && ks == 0) { m16a(d, da, db); } else { m16b(d, da, db); } }
            }
          }
        } else {
          if constexpr (N >= 80) {      // (the narrow forms run with KT 4 only: no fifth k tile)
            if constexpr (H) { if constexpr (N == 96) { m96bH(d, desc32(a0), desc32(bw4)); } else { m80bH(d, desc32(a0), desc32(bw4)); } }
            else { if constexpr (N == 96) { m96b(d, desc32(a0), desc32(bw4)); } else { m80b(d, desc32(a0), desc32(bw4)); } }
          }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lead) { barArrive(aEmpty + prev); }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lead) { barArrive(aEmpty + prev); }
      if (p.trig == 2 && rb + 1 == p.R && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
      // (the row block before's store has read the staging - it had this block's products to do it in; the barrier holds the
      // warpgroup's other warps to that)
      if (stored) {
        if (lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      // (alpha 1 - AF3's - is no multiply: x * 1 is x, the same bytes)
      auto stage = [&](auto sc) {
#pragma unroll
        for (int j = 0; j < NR / 4; ++j) {
          *reinterpret_cast<uint32_t*>(myC + rr * (N * 2) + (8 * j + 2 * q) * 2) = packB(sc(d[4 * j]), sc(d[4 * j + 1]));
          *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (N * 2) + (8 * j + 2 * q) * 2) = packB(sc(d[4 * j + 2]), sc(d[4 * j + 3]));
        }
      };
      // (stmatrix: lane L names row (L & 7) of piece (L >> 3); pieces 0, 1 are rows g, g + 8 of column group j and 2, 3
      // those of j + 1. Group j's 16 bytes of row r sit at chunk (j ^ r) & 7 of the 128B box, (j ^ (r >> 1)) & 3 of the
      // 64B one and (j ^ (r >> 2)) & 1 of the 32B one)
      auto stageSw = [&](auto sc) {
        const int L = 4 * g + q, mi = L & 7, mj = L >> 4;
        const uint32_t row = (uint32_t)(16 * wiw + 8 * ((L >> 3) & 1) + mi);
        const uint32_t rowA = su(myC) + row * 128u, rowB = su(myC) + 8192u + row * (N == 96 ? 64u : 32u);
#pragma unroll
        for (int j = 0; j < NR / 4; j += 2) {
          const int jj = j + mj;
          uint32_t addr;
          if constexpr (N == 16) { addr = su(myC) + row * 32u + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4); }      // (one 32B box)
          else if constexpr (N == 32) { addr = su(myC) + row * 64u + (uint32_t)(((jj & 3) ^ (mi >> 1)) << 4); } // (one 64B box)
          else if (j < 8) { addr = rowA + (uint32_t)(((jj & 7) ^ mi) << 4); }
          else {
            if constexpr (N == 96) { addr = rowB + (uint32_t)(((jj & 3) ^ (mi >> 1)) << 4); }
            else { addr = rowB + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4); }
          }
          const uint32_t r0 = packB(sc(d[4 * j]), sc(d[4 * j + 1])), r1 = packB(sc(d[4 * j + 2]), sc(d[4 * j + 3]));
          const uint32_t r2 = packB(sc(d[4 * j + 4]), sc(d[4 * j + 5])), r3 = packB(sc(d[4 * j + 6]), sc(d[4 * j + 7]));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      };
      if (N < 80 || p.sw) {
        if (al == 1.f) { stageSw([](float x) { return x; }); }
        else { stageSw([al](float x) { return al * x; }); }
      } else {
        if (al == 1.f) { stage([](float x) { return x; }); }
        else { stage([al](float x) { return al * x; }); }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      // (rows past ne: the map clips them. Every box starts inside it - ne > 256 for KT 5; for KT 4 (192 < ne <= 256) all but
      // WG2's second, at column 256, which is not stored)
      if (lead) {
        if constexpr (N < 80) {      // (#747: the narrow forms' one box - 16 columns by mpC, 32 by mpB; always swizzled)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(N == 32 ? &p.mpB : &p.mpC), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
        } else if (p.sw) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpA), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
          if (KT == 5 || col0 + 64 < p.ne) {    // (KT 4: WG2's second box would start at column 256, past the plane)
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(N == 96 ? &p.mpB : &p.mpC), "r"(su(myC) + 8192u), "r"(col0 + 64), "r"(rb * 64), "r"(c) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(N == 96 ? &p.mp96 : &p.mp80), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif
// (N2, #747: the third warpgroup's columns - 80; 16 or 32 where the plane ends by column 208 / 224 (KT 4), so that it multiplies
// the live columns only: at a 208 plane 64 of its 80 were zeros, 23% of the kernel's products)
template <bool H, int KT, int N2 = 80>
__global__ void __launch_bounds__(512, 1) contractRK(const __grid_constant__ ParamsR p) {
  static_assert(N2 == 80 || ((N2 == 16 || N2 == 32) && KT == 4), "tc16::contractRK: narrow third warpgroup with KT 4 only");
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sB = smem;
  uint8_t* sA = sB + RB_ALL;
  uint8_t* sC = sA + RST * RA_T;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sB + RB_USED);
  uint64_t* aEmpty = aFull + RST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma4, &p.mb, &p.mb4, &p.mp96, &p.mp80, &p.mpA, &p.mpB, &p.mpC);
#pragma unroll
    for (int s = 0; s < RST; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      // (seq runs on across the items. A stage is refilled once the three warpgroups' products on it are done; b's tile kt of
      // the next item comes with that item's first tile kt of a, and not before the tile five back - the last products on
      // b's tile kt - is done with: the stage's own wait says so up to five stages, the wait before it at six)
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const int nItems = (p.items - bid + gridN - 1) / gridN;
      const int nst = p.nst;
      int seq = 0, slot = 0, lap = 0;
      for (int it = 0; it < nItems; ++it) {
        const int c = bid + it * gridN;
        for (int rb = 0; rb < p.R; ++rb) {
#pragma unroll
          for (int kt = 0; kt < KT; ++kt, ++seq, slot = (slot + 1 == nst ? 0 : slot + 1), lap += (slot == 0)) {
            if (it > 0 && rb == 0 && nst > KT) { const int t = seq - KT; barWait(aEmpty + t % nst, (uint32_t)((t / nst) & 1)); }
            if (seq >= nst) { barWait(aEmpty + slot, (uint32_t)((lap - 1) & 1)); }
            const uint32_t dst = su(sA) + (uint32_t)(slot * RA_T);
            if (kt < 4) {
              barExpect(aFull + slot, (uint32_t)(RA_T + (rb == 0 ? RB_T : 0)));
              tma3(dst, &p.ma, aFull + slot, kt * 64, rb * 64, c);
              if (rb == 0) {
                tma3(su(sB) + (uint32_t)(kt * RB_T), &p.mb, aFull + slot, kt * 64, 0, c);
                tma3(su(sB) + (uint32_t)(kt * RB_T + NEMAX / 2 * 128), &p.mb, aFull + slot, kt * 64, NEMAX / 2, c);
              }
            } else {
              barExpect(aFull + slot, (uint32_t)(64 * 32 + (rb == 0 ? RB_T4 : 0)));
              tma3(dst, &p.ma4, aFull + slot, 256, rb * 64, c);
              if (rb == 0) {
                tma3(su(sB) + (uint32_t)(4 * RB_T), &p.mb4, aFull + slot, 256, 0, c);
                tma3(su(sB) + (uint32_t)(4 * RB_T + NEMAX / 2 * 32), &p.mb4, aFull + slot, 256, NEMAX / 2, c);
              }
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const int col0 = 96 * wg;
  const uint32_t bw = su(sB) + (uint32_t)(col0 * 128), bw4 = su(sB) + (uint32_t)(4 * RB_T + col0 * 32);
  uint8_t* myC = sC + 64 * col0 * 2;
  const bool lead = (wiw == 0 && lane == 0);
  if (wg < 2) { ringWg<96, H, KT>(p, su(sA), bw, bw4, aFull, aEmpty, myC, wg, col0, wiw, lane >> 2, lane & 3, lead); }
  else { ringWg<N2, H, KT>(p, su(sA), bw, bw4, aFull, aEmpty, myC, wg, col0, wiw, lane >> 2, lane & 3, lead); }
#endif
}
// where contract() applies, and where it runs contractRK (every box of it starts inside the planes: at ne > 256 (KT 5) the k tile
// at 256, the row block at 256, b's second box at 136, the columns at 192; at 192 < ne <= 256 (KT 4, AF3_TC16_RS) the k tile and
// row block at 192, b's second box at 136, the columns at 192, the store box at 256 skipped)
// (#744, fable 12-23: from 193, where the ring forms start (ringApplies). Planes of 160..192 ran contractK until now; the
// library's batched bf16 GEMM the caller falls back to (nvjet_tst_192x192_64x4_1x1 with cuBLAS 12.8) does that contraction in
// 3.5 ms where contractK took 8.3 (192 tokens, four passes) and returned the SAME BYTES in every case measured - 150 / 160 /
// 176 / 192 tokens, level 2, plain and --approx=1 16-bit: 16-bit trunk -9..-12% at 145..192 tokens. contractK stays for
// the ring's off switches (AF3_TC16_R / AF3_TC16_RS = 0). AF3_TC16_LO=160: as before)
inline int contractLo() {
  static const int lo = getenv("AF3_TC16_LO") ? std::max(atoi(getenv("AF3_TC16_LO")), 160) : 193;
  return lo;
}
inline bool applies(int ne, int ld) {
  static const int env = getenv("AF3_TC16") ? atoi(getenv("AF3_TC16")) : 1;
  static const bool hopper = hopperKernels();
  return env && hopper && ne <= NEMAX && ne >= contractLo() && ld % 8 == 0 && ld >= ne;
}
inline bool ringApplies(int ne, int ld) {
  static const int envR = getenv("AF3_TC16_R") ? atoi(getenv("AF3_TC16_R")) : 1;
  static const int envRS = getenv("AF3_TC16_RS") ? atoi(getenv("AF3_TC16_RS")) : 1;
  return applies(ne, ld) && envR && (ne > 256 || (envRS && ne > 192));
}
// The caller's question before it passes p == x - the product stored over the row operand, a plane less in the cache: true
// where contract() will run contractRK, which reads a row block of x whole (its KT tiles, into shared memory) before it
// stores that row block's product, asks for tiles no further ahead than the row blocks after it, and whose blocks each
// keep to their own channels. False: give contract() a product of its own (contractK and the library forms are not held
// to this).
inline bool inPlaceOk(int ne, int ld) { return ringApplies(ne, ld); }
// The producer's question before it writes x and y in f16 rather than bf16 (contract()'s `half`): true where contract() will run
// contractRK, whose products then read them as f16 - the planes' elements are 16 bits either way, the product stays bf16 and
// may still go over x. Ask with the ne and ld contract() will get; a producer that got true must pass half = true, and
// contract() stops the run if it is ever asked for half planes where this said no.
inline bool halfOk(int ne, int ld) {
  static const int envH = getenv("AF3_TC16_HALF") ? atoi(getenv("AF3_TC16_HALF")) : 1;
  return envH && ringApplies(ne, ld);
}
// P[r][s] = alpha sum_k x[r][k] y[s][k] per channel, r, s, k < ne, every row ld apart (bf16, f32 accumulation) - false where it
// does not apply. half: x and y hold f16 bits (halfOk() said yes); p is bf16
inline bool contract(int ne, int ld, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p,
                     bool half = false) {
  if (half && !halfOk(ne, ld)) { fprintf(stderr, "tc16::contract: f16 planes where halfOk(%d, %d) is false\n", ne, ld); lfExit(1); }
  if (!applies(ne, ld)) return false;
  Params pr;
  const std::array<uint64_t, 3> dims = { (uint64_t)ne, (uint64_t)ne, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)ld * 2, (uint64_t)cs * 2 };
  pr.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.ma4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mp96 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 96, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.mp80 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 80, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.ne = ne; pr.alpha = alpha;
  static const int trigEnv = pdlTrigMode("AF3_TC16_TRIG");
  pr.trig = trigEnv;
  if (ringApplies(ne, ld)) {
    static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
    ParamsR q;
    q.ma = pr.ma; q.ma4 = pr.ma4; q.mp96 = pr.mp96; q.mp80 = pr.mp80;
    static const int envSw = getenv("AF3_TC16_SW") ? atoi(getenv("AF3_TC16_SW")) : 1;
    q.mpA = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mpB = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
    q.mpC = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    q.sw = envSw;
    static const int envNst = getenv("AF3_TC16_NST") ? std::min(RST, std::max(4, atoi(getenv("AF3_TC16_NST")))) : RST;
    q.nst = envNst;
    q.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 64, (uint32_t)(NEMAX / 2), 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mb4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 16, (uint32_t)(NEMAX / 2), 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    q.items = C; q.R = (ne + 63) / 64; q.alpha = alpha; q.trig = trigEnv; q.ne = ne;
    static LF_TLS bool attrR = false;
    if (!attrR) {
      smemAttrNamed(contractRK<false, 5>, (size_t)SMEMR, "tc16::contractRK"); smemAttrNamed(contractRK<true, 5>, (size_t)SMEMR, "tc16::contractRK<half>");
      smemAttrNamed(contractRK<false, 4>, (size_t)SMEMR, "tc16::contractRK4"); smemAttrNamed(contractRK<true, 4>, (size_t)SMEMR, "tc16::contractRK4<half>");
      attrR = true;
    }
    const dim3 gr((unsigned)std::min(C, sms));
    if (ne > 256) {
      if (half) { pdlLaunch(contractRK<true, 5>, gr, dim3(512), (size_t)SMEMR, q); }
      else { pdlLaunch(contractRK<false, 5>, gr, dim3(512), (size_t)SMEMR, q); }
    } else {
      // (#747: planes ending by column 208 / 224 - jobs of 193..208 / 209..224 tokens - with the narrow third warpgroup; the
      // same products of the live columns in the same order: same bytes. AF3_TC16_N2=0: off)
      static const int envN2 = getenv("AF3_TC16_N2") ? atoi(getenv("AF3_TC16_N2")) : 1;
      static LF_TLS bool attrN = false;
      if (envN2 && ne <= 224 && !attrN) {
        smemAttrNamed(contractRK<false, 4, 16>, (size_t)SMEMR, "tc16::contractRK4n16"); smemAttrNamed(contractRK<true, 4, 16>, (size_t)SMEMR, "tc16::contractRK4n16<half>");
        smemAttrNamed(contractRK<false, 4, 32>, (size_t)SMEMR, "tc16::contractRK4n32"); smemAttrNamed(contractRK<true, 4, 32>, (size_t)SMEMR, "tc16::contractRK4n32<half>");
        attrN = true;
      }
      if (envN2 && ne <= 208) {
        if (half) { pdlLaunch(contractRK<true, 4, 16>, gr, dim3(512), (size_t)SMEMR, q); }
        else { pdlLaunch(contractRK<false, 4, 16>, gr, dim3(512), (size_t)SMEMR, q); }
      } else if (envN2 && ne <= 224) {
        if (half) { pdlLaunch(contractRK<true, 4, 32>, gr, dim3(512), (size_t)SMEMR, q); }
        else { pdlLaunch(contractRK<false, 4, 32>, gr, dim3(512), (size_t)SMEMR, q); }
      } else if (half) { pdlLaunch(contractRK<true, 4>, gr, dim3(512), (size_t)SMEMR, q); }
      else { pdlLaunch(contractRK<false, 4>, gr, dim3(512), (size_t)SMEMR, q); }
    }
    return true;
  }
  pr.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 64, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str, { 16, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc16::contractK"); attr = true; }
  pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}
}  // namespace tc16
