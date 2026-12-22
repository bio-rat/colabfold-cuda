// opm16fused90.cuh - Hopper (sm_90a) 16-bit 128-pair (16 i x 8 j) fully-fused OuterProductMean (#261):
// Replaces Bi-chunked cublasGemmEx (GEMM1) + opm.Pt HBM round-trip + opmOut90 (GEMM2 + pair RMW) with one persistent
// warp-specialized WGMMA kernel (1 producer WG @ 40 regs + 2 consumer WGs @ 232 regs = 168 avg regs, 0 spills, 208 KiB SMEM).
// - 100% FP32 accumulation for both Phase 1 (m64n256k16 over S) and Phase 3 (m64n128k16 over 1024 cd -> 128 pair ch).
// - Conflict-free [8c][8i] L layout (produced by gopm::inK16TiledTrans) + pairRow = 8*jLocal + iLocal -> 0 Phase-2 bank conflicts.
// - 2-slab sP (32 KiB) enables NST=3 full 128B-swizzled TMA stages for L+R (144 KiB) + 2 full 128B stages for W (32 KiB).
// - Exact opmOut90 epilogue semantics (both after=true/false bias placement, 1/norm rounding, bf16 residual add).
// - Controlled by AF3_OPM16_FUSED=0 (opt-out) and AF3_OPM16_FUSED_MINN (default 385).
#pragma once
#include "opmout90.cuh"

namespace opm16Fused90 {
constexpr int O = 32, C = 128, BK_S = 64, BK_W = 64, NST = 3, NST_W = 2, SLABS_P = 2, G_SWZ = 8;

struct Params {
  CUtensorMap mL;      // Lcg half [4][nPad8*8][Sp]: dims {Sp, nPad8*8, 4}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mR;      // Rt  half [n*32][Sp]:       dims {Sp, n*32, 1},    box {64, 128, 1}, 128B swizzle
  CUtensorMap mW;      // kMajor(Wout) [128][1024]:  dims {1024, 128, 1},   box {64, 128, 1}, 128B swizzle
  const float* bias;
  const float* norm;
  __nv_bfloat16* pair;
  int n, Sp, tilesI, tilesJ, tiles;
  float down, up;
  bool after;
  uint8_t twoProd = 0, wHint = 0, pdl = 0;
};

struct Lay {
  static constexpr int LB = 128 * BK_S * 2;          // 16 KiB (2 WGs x 64 rows x 64 halfs)
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB (256 rows x 64 halfs)
  static constexpr int LRB = LB + RB;                // 48 KiB / stage
  static constexpr int WB = C * BK_W * 2;            // 16 KiB / stage
  static constexpr int PB_WG = SLABS_P * 8192;       // 16 KiB / WG (2 slabs of [64][64] half)
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 144 KiB
  static constexpr int W_O = P_O + 2 * PB_WG;        // +32 KiB = 176 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 208 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 SMEM exceeds H100 227 KiB limit");
};

// 3-consumer-WG (24 i x 8 j = 192 pairs/CTA) layout for --approx (16a):
// 1 producer WG @ 32 regs + 3 consumer WGs @ 160 regs (128 avg regs, 0 spills, 224 KiB SMEM).
// Phase 1 uses f16 accum (64 regs, L/R pre-scaled by exact pow2 sqrt(down)), Phase 3 stays 100% f32 accum (64 regs).
struct Lay3 {
  static constexpr int NC = 3, SLABS_P3 = 1;
  static constexpr int LB = NC * 64 * BK_S * 2;      // 24 KiB (3 WGs x 64 rows x 64 halfs)
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB
  static constexpr int LRB = LB + RB;                // 56 KiB / stage
  static constexpr int WB = C * BK_W * 2;            // 16 KiB / stage
  static constexpr int PB_WG = SLABS_P3 * 8192;      // 8 KiB / WG
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 168 KiB
  static constexpr int W_O = P_O + NC * PB_WG;       // +24 KiB = 192 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 224 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 Lay3 SMEM exceeds H100 227 KiB limit");
};

#if LF_GIN90
TR90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#ifndef AF3_OPM16_STM
#define AF3_OPM16_STM 1      // (claude: the P slab written by stmatrix.x4; 0 = the scalar half2 stores)
#endif
TR90_DEVI void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
TR90_DEVI void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
TR90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TR90_DEVI void barWait(uint64_t* b, uint32_t ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
TR90_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(z), "r"(su(b)) : "memory");
}
TR90_DEVI void tma3EvictLast(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
               " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
               :: "r"(su(dst)), "l"(m), "r"(su(b)), "r"(x), "r"(y), "r"(z) : "memory");
}
TR90_DEVI uint64_t desc128(uint32_t addr) {
  return ((uint64_t)((addr >> 4) & 0x3fffu)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
TR90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> TR90_DEVI void wgWait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

template <int SD>
TR90_DEVI void mmaN256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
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

template <int SD>
TR90_DEVI void mmaN256_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
TR90_DEVI void mmaN128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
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

TR90_DEVI void decodeTile(int tile, int tilesI, int tilesJ, int& ti, int& tj) {
  const int tilesPerBand = G_SWZ * tilesJ;
  const int band = tile / tilesPerBand;
  const int rem = tile - band * tilesPerBand;
  const int firstI = band * G_SWZ;
  const int bandI = min(G_SWZ, tilesI - firstI);
  tj = rem / bandI;
  ti = firstI + (rem - tj * bandI);
}
#endif

// Omit minBlocks=1 so ptxas honors setmaxnreg 40/232 with 0 spills (168 CTA-avg regs).
__global__ void __launch_bounds__(384) opm16FusedK(const __grid_constant__ Params p) {
#if LF_GIN90
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay::LR_O;
  uint8_t* sP  = sm + Lay::P_O;
  uint8_t* sW  = sm + Lay::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nStepsS = p.Sp >> 6;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 16, j0 = tj * 8;
        for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay::LRB;
            barExpect(lrFull + sl, Lay::LRB);
            tma3(dst,         &p.mL, lrFull + sl, ks * 64, i0 * 8,       cg);
            tma3(dst + 8192,  &p.mL, lrFull + sl, ks * 64, (i0 + 8) * 8, cg);
            tma3(dst + 16384, &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
            tma3(dst + 32768, &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
            ++lrStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 1;
            const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
            if (wStep >= NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * Lay::WB;
            barExpect(wFull + sl, Lay::WB);
            tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + 16384);
  const uint32_t wBase0 = su(sW);
  const int sw = g;

  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 16 + cw * 8, jBase = tj * 8;
    float accOut[64];   // (claude: zeroed, though the first wgmma ignores it (scale-d 0): undefined accumulators make ptxas 12.8
                        // serialize every wgmma of this kernel - C7515, a DEPBAR 0 after each; 13.0 does not)
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
    for (int cg = 0; cg < 4; ++cg) {
      float accP[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) accP[i] = 0.f;
      int prevSl = 0;
      for (int ks = 0; ks < nStepsS; ++ks) {
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay::LRB));
        wgFence();
        if (ks == 0) {
          mmaN256<0>(accP, dA, dB);
          mmaN256<1>(accP, dA + 2ull, dB + 2ull);
          mmaN256<1>(accP, dA + 4ull, dB + 4ull);
          mmaN256<1>(accP, dA + 6ull, dB + 6ull);
        } else {
          mmaN256<1>(accP, dA, dB);
          mmaN256<1>(accP, dA + 2ull, dB + 2ull);
          mmaN256<1>(accP, dA + 4ull, dB + 4ull);
          mmaN256<1>(accP, dA + 6ull, dB + 6ull);
        }
        wgCommit();
        if (ks > 0) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      }
      wgWait<0>();
      if (wlead) barArrive(lrEmpty + prevSl);

      // Phase 2 + Phase 3 in 2 batches of SLABS_P=2 slabs (16 KiB/WG):
      // L tile rows are [8c][8i] => r0=16*wiw+g -> c0=2*wiw, iLocal=g; r1=r0+8 -> c1=2*wiw+1, iLocal=g.
      // pairRow = 8*jl + g -> swizzle ^= g hits 32/32 banks (0 conflicts).
      const float dn = p.down;
#if AF3_OPM16_STM
      // (claude + chatgpt: every warp rounds its P once, here, into 64 packed half2 - lo[jl*8+db] chunk db, hi[jl*8+4+db] chunk
      // db+4 - so 64 registers rather than 128 floats cross the two batch branches)
      uint32_t pk[64];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl)
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int cb = jl * 4 + db;
          const __half2 h0 = __floats2half2_rn(accP[cb * 4 + 0] * dn, accP[cb * 4 + 1] * dn);
          const __half2 h1 = __floats2half2_rn(accP[cb * 4 + 2] * dn, accP[cb * 4 + 3] * dn);
          pk[jl * 8 + db] = *reinterpret_cast<const uint32_t*>(&h0);
          pk[jl * 8 + 4 + db] = *reinterpret_cast<const uint32_t*>(&h1);
        }
#endif
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cg > 0 || b > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        const int sLo = b * SLABS_P, sHi = sLo + SLABS_P;
        if (wiw >= sLo && wiw < sHi) {
          uint8_t* slabBase = myP + (wiw - sLo) * 8192;
#if AF3_OPM16_STM
          // (claude: the P slab through stmatrix - per jl the 8 [8 rows x 16 B] blocks of the accumulator fragment, chunks 0-3
          // then 4-7, two stmatrix.x4 where there were 8 scalar STS; lane l addresses row l&7 of matrix l>>3 at chunk c ^ row
          // (the swizzle ^= g). Same rounding, same bytes, same places)
          {
            const int r = lane & 7, mq = lane >> 3;
            const uint32_t aLo = su(slabBase) + (uint32_t)(r * 128 + ((mq ^ r) << 4));
            const uint32_t aHi = su(slabBase) + (uint32_t)(r * 128 + (((mq + 4) ^ r) << 4));
#pragma unroll
            for (int jl = 0; jl < 8; ++jl) {
              const uint32_t* lo = pk + jl * 8;
              const uint32_t* hi = pk + jl * 8 + 4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(aLo + (uint32_t)(jl * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(aHi + (uint32_t)(jl * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
            }
          }
#else
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const int pr = jl * 8 + g;
            const int rowOff = pr * 128;
#pragma unroll
            for (int db = 0; db < 4; ++db) {
              const int cb = jl * 4 + db;
              const int dl = db * 8 + tig * 2;
              const int chunk0 = dl >> 3;
              const int chunk1 = chunk0 + 4;
              const int sub = (dl & 7) << 1;
              const uint32_t off0 = (uint32_t)(rowOff + ((chunk0 ^ sw) << 4) + sub);
              const uint32_t off1 = (uint32_t)(rowOff + ((chunk1 ^ sw) << 4) + sub);
              *reinterpret_cast<__half2*>(slabBase + off0) = __floats2half2_rn(accP[cb * 4 + 0] * dn, accP[cb * 4 + 1] * dn);
              *reinterpret_cast<__half2*>(slabBase + off1) = __floats2half2_rn(accP[cb * 4 + 2] * dn, accP[cb * 4 + 3] * dn);
            }
          }
#endif
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        int prevW = 0;
        for (int kw = 0; kw < SLABS_P; ++kw) {
          const int sl = wStep & 1;
          const uint32_t ph = (wStep >> 1) & 1;
          barWait(wFull + sl, ph);
          const uint64_t dA = desc128(myP_u + (uint32_t)(kw * 8192));
          const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay::WB));
          wgFence();
          if (cg == 0 && b == 0 && kw == 0) {
            mmaN128<0>(accOut, dA, dB);
            mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
            mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
            mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
          } else {
            mmaN128<1>(accOut, dA, dB);
            mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
            mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
            mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
          }
          wgCommit();
          if (kw > 0) {
            wgWait<1>();
            if (wlead) barArrive(wEmpty + prevW);
          }
          prevW = sl;
          ++wStep;
        }
        wgWait<0>();
        if (wlead) barArrive(wEmpty + prevW);
      }
    }

    // Epilogue: inverse pair mapping iLocal = pr & 7, jLocal = pr >> 3; exact opmOut90 bias/norm/bf16 RMW semantics
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int i0 = iBase + (pr0 & 7), j0 = jBase + (pr0 >> 3);
    const int i1 = iBase + (pr1 & 7), j1 = jBase + (pr1 >> 3);
    const bool ok0 = (i0 < p.n && j0 < p.n);
    const bool ok1 = (i1 < p.n && j1 < p.n);
    const float n0 = ok0 ? __ldg(p.norm + (size_t)i0 * p.n + j0) : 0.f;
    const float n1 = ok1 ? __ldg(p.norm + (size_t)i1 * p.n + j1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    if (ok0) {
      __nv_bfloat16* dst = p.pair + ((size_t)i0 * p.n + j0) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v0, v1;
        if (p.after) {
          v0 = p.up * accOut[nb * 4 + 0] * inv0 + bv.x;
          v1 = p.up * accOut[nb * 4 + 1] * inv0 + bv.y;
        } else {
          v0 = (bv.x + p.up * accOut[nb * 4 + 0]) * inv0;
          v1 = (bv.y + p.up * accOut[nb * 4 + 1]) * inv0;
        }
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
      }
    }
    if (ok1) {
      __nv_bfloat16* dst = p.pair + ((size_t)i1 * p.n + j1) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v2, v3;
        if (p.after) {
          v2 = p.up * accOut[nb * 4 + 2] * inv1 + bv.x;
          v3 = p.up * accOut[nb * 4 + 3] * inv1 + bv.y;
        } else {
          v2 = (bv.x + p.up * accOut[nb * 4 + 2]) * inv1;
          v3 = (bv.y + p.up * accOut[nb * 4 + 3]) * inv1;
        }
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool canRun3Wg();
inline bool canRun(bool pair16, int n, int S, int cm, int oCh, int cCh) {
  static const bool hopper = hopperKernels();
  static const bool on = !(getenv("AF3_OPM16_FUSED") && !atoi(getenv("AF3_OPM16_FUSED")));
  // (claude, OB0 12-19 GH200 #1 q135/q136: 385 for plain 16-bit; gemini + claude q733t 12-22: 200 for the 3-warpgroup approx form -
  //  H100 SXM 16a2 R10 n=6 ABBA 24/24 TRK wins: 200 -2.70/-1.15 ms (6/6), 256 -1.50/-1.50 (6/6 TRK), 320 -2.75/-1.35 (6/6 TRK),
  //  384 -7.15/-6.60 (6/6 TRK), q733t natural chains -.0000 +- .0000, 0 redos. Explicit AF3_OPM16_FUSED_MINN overrides)
  static const char* minNEnv = getenv("AF3_OPM16_FUSED_MINN");
  const int minN = minNEnv ? atoi(minNEnv) : (canRun3Wg() ? 200 : 385);
  return on && hopper && pair16 && n >= minN && S >= 256 && cm == 64 && oCh == O && cCh == C;
}

inline void run(const half* Lcg, const half* Rt, const half* Wout, const float* bias, const float* norm,
                float* pair, int n, int nPad8, int Sp, float down, float up, bool after) {
  Params p{};
  p.mL = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Lcg,
                    { (uint64_t)Sp, (uint64_t)(nPad8 * 8), 4 },
                    { (uint64_t)Sp * 2, (uint64_t)nPad8 * 8 * Sp * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mR = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rt,
                    { (uint64_t)Sp, (uint64_t)(n * O), 1 },
                    { (uint64_t)Sp * 2, (uint64_t)n * O * Sp * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mW = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, O * O, C, wRound16(16)),
                    { (uint64_t)(O * O), (uint64_t)C, 1 },
                    { (uint64_t)(O * O) * 2, (uint64_t)C * O * O * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias;
  p.norm = norm;
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.n = n;
  p.Sp = Sp;
  p.tilesI = (n + 15) / 16;
  p.tilesJ = (n + 7) / 8;
  p.tiles = p.tilesI * p.tilesJ;
  p.down = down;
  p.up = up;
  p.after = after;

  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(opm16FusedK, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay::SMEM));
    attr = true;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int grid = std::min(sms, p.tiles);
  opm16FusedK<<<dim3((unsigned)grid), dim3(384), Lay::SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
}

// 3-consumer-WG (192x256 tile, f16 Phase-1 accum + f32 Phase-3 accum, 0 spills, NST=3, W=2, SLABS_P=1) for 16a --approx.
__global__ void __launch_bounds__(512) opm16Fused3WgK(const __grid_constant__ Params p) {
#if LF_GIN90
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay3::LR_O;
  uint8_t* sP  = sm + Lay3::P_O;
  uint8_t* sW  = sm + Lay3::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay3::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay3::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
    if (p.pdl) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mL), "l"(&p.mR), "l"(&p.mW));
    }
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, Lay3::NC * 4); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, Lay3::NC * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (p.pdl) {
    PDL_WAIT();
    if (p.pdl >= 2) { PDL_TRIGGER(); }
  }

  const int nStepsS = p.Sp >> 6;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (p.twoProd) {
      if (warp == 0 && lane == 0) {
        int lrStep = 0;
        for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
          int ti, tj;
          decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
          const int i0 = ti * 24, j0 = tj * 8;
          for (int cg = 0; cg < 4; ++cg) {
            for (int ks = 0; ks < nStepsS; ++ks) {
              const int sl = lrStep % NST;
              const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
              if (lrStep >= NST) barWait(lrEmpty + sl, ph);
              uint8_t* dst = sLR + sl * Lay3::LRB;
              barExpect(lrFull + sl, Lay3::LRB);
              tma3(dst,          &p.mL, lrFull + sl, ks * 64, i0 * 8,        cg);
              tma3(dst + 8192,   &p.mL, lrFull + sl, ks * 64, (i0 + 8) * 8,  cg);
              tma3(dst + 16384,  &p.mL, lrFull + sl, ks * 64, (i0 + 16) * 8, cg);
              tma3(dst + 24576,  &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
              tma3(dst + 40960,  &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
              ++lrStep;
            }
          }
        }
      } else if (warp == 1 && lane == 0) {
        auto runW = [&](auto hintTag) {
          constexpr bool WHINT = decltype(hintTag)::value;
          int wStep = 0;
          for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
            for (int kw = 0; kw < 16; ++kw) {
              const int sl = wStep & 1;
              const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
              if (wStep >= NST_W) barWait(wEmpty + sl, ph);
              uint8_t* dst = sW + sl * Lay3::WB;
              barExpect(wFull + sl, Lay3::WB);
              if constexpr (WHINT) tma3EvictLast(dst, &p.mW, wFull + sl, kw * 64, 0, 0);
              else                 tma3(dst, &p.mW, wFull + sl, kw * 64, 0, 0);
              ++wStep;
            }
          }
        };
        if (p.wHint) runW(std::true_type{});
        else         runW(std::false_type{});
      }
      return;
    }
    if (warp == 0 && lane == 0) {
      int lrStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 24, j0 = tj * 8;
        for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay3::LRB;
            barExpect(lrFull + sl, Lay3::LRB);
            tma3(dst,          &p.mL, lrFull + sl, ks * 64, i0 * 8,        cg);
            tma3(dst + 8192,   &p.mL, lrFull + sl, ks * 64, (i0 + 8) * 8,  cg);
            tma3(dst + 16384,  &p.mL, lrFull + sl, ks * 64, (i0 + 16) * 8, cg);
            tma3(dst + 24576,  &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
            tma3(dst + 40960,  &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
            ++lrStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 1;
            const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
            if (wStep >= NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * Lay3::WB;
            barExpect(wFull + sl, Lay3::WB);
            if (p.wHint) tma3EvictLast(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            else         tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay3::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + Lay3::LB);
  const uint32_t wBase0 = su(sW);

  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 24 + cw * 8, jBase = tj * 8;
    float accOut[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
    for (int cg = 0; cg < 4; ++cg) {
      uint32_t accP[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) accP[i] = 0u;
      int prevSl = 0;
      auto stepKs = [&](auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay3::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay3::LRB));
        wgFence();
        mmaN256_f16<SD>(accP, dA, dB);
        mmaN256_f16<1>(accP, dA + 2ull, dB + 2ull);
        mmaN256_f16<1>(accP, dA + 4ull, dB + 4ull);
        mmaN256_f16<1>(accP, dA + 6ull, dB + 6ull);
        wgCommit();
        if constexpr (SD == 1) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      };
      if (nStepsS > 0) {
        stepKs(std::integral_constant<int, 0>{});
        for (int ks = 1; ks < nStepsS; ++ks) stepKs(std::integral_constant<int, 1>{});
        wgWait<0>();
        if (wlead) barArrive(lrEmpty + prevSl);
      }

      uint32_t pk[64];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl)
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int cb = jl * 4 + db;
          pk[jl * 8 + db]     = accP[cb * 2 + 0];
          pk[jl * 8 + 4 + db] = accP[cb * 2 + 1];
        }

      auto stepB = [&](int b, auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        if constexpr (SD == 1) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == b) {
          const int r = lane & 7, mq = lane >> 3;
          const uint32_t aLo = myP_u + (uint32_t)(r * 128 + ((mq ^ r) << 4));
          const uint32_t aHi = myP_u + (uint32_t)(r * 128 + (((mq + 4) ^ r) << 4));
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const uint32_t* lo = pk + jl * 8;
            const uint32_t* hi = pk + jl * 8 + 4;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aLo + (uint32_t)(jl * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aHi + (uint32_t)(jl * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        const int sl = wStep & 1;
        const uint32_t ph = (wStep >> 1) & 1;
        barWait(wFull + sl, ph);
        const uint64_t dA = desc128(myP_u);
        const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay3::WB));
        wgFence();
        mmaN128<SD>(accOut, dA, dB);
        mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
        mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
        mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
        wgCommit();
        wgWait<0>();
        if (wlead) barArrive(wEmpty + sl);
        ++wStep;
      };
      if (cg == 0) {
        stepB(0, std::integral_constant<int, 0>{});
        stepB(1, std::integral_constant<int, 1>{});
        stepB(2, std::integral_constant<int, 1>{});
        stepB(3, std::integral_constant<int, 1>{});
      } else {
        stepB(0, std::integral_constant<int, 1>{});
        stepB(1, std::integral_constant<int, 1>{});
        stepB(2, std::integral_constant<int, 1>{});
        stepB(3, std::integral_constant<int, 1>{});
      }
    }

    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int i0 = iBase + (pr0 & 7), j0 = jBase + (pr0 >> 3);
    const int i1 = iBase + (pr1 & 7), j1 = jBase + (pr1 >> 3);
    const bool ok0 = (i0 < p.n && j0 < p.n);
    const bool ok1 = (i1 < p.n && j1 < p.n);
    const float n0 = ok0 ? __ldg(p.norm + (size_t)i0 * p.n + j0) : 0.f;
    const float n1 = ok1 ? __ldg(p.norm + (size_t)i1 * p.n + j1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    uint32_t ovf = 0u;
    if (ok0) {
      __nv_bfloat16* dst = p.pair + ((size_t)i0 * p.n + j0) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v0 = p.after ? (p.up * accOut[nb * 4 + 0] * inv0 + bv.x) : ((bv.x + p.up * accOut[nb * 4 + 0]) * inv0);
        float v1 = p.after ? (p.up * accOut[nb * 4 + 1] * inv0 + bv.y) : ((bv.y + p.up * accOut[nb * 4 + 1]) * inv0);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
        ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = res;
      }
    }
    if (ok1) {
      __nv_bfloat16* dst = p.pair + ((size_t)i1 * p.n + j1) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v2 = p.after ? (p.up * accOut[nb * 4 + 2] * inv1 + bv.x) : ((bv.x + p.up * accOut[nb * 4 + 2]) * inv1);
        float v3 = p.after ? (p.up * accOut[nb * 4 + 3] * inv1 + bv.y) : ((bv.y + p.up * accOut[nb * 4 + 3]) * inv1);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
        ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = res;
      }
    }
    if (ovf & 0x80008000u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool canRun3Wg() {
  static const bool on = !(getenv("AF3_OPM16_3WG") && !atoi(getenv("AF3_OPM16_3WG")));
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return on && sms >= 132 && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}

inline void run3Wg(const half* Lcg, const half* Rt, const half* Wout, const float* bias, const float* norm,
                   float* pair, int n, int nPad8, int Sp, float up, bool after) {
  Params p{};
  p.mL = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Lcg,
                    { (uint64_t)Sp, (uint64_t)(nPad8 * 8), 4 },
                    { (uint64_t)Sp * 2, (uint64_t)nPad8 * 8 * Sp * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mR = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rt,
                    { (uint64_t)Sp, (uint64_t)(n * O), 1 },
                    { (uint64_t)Sp * 2, (uint64_t)n * O * Sp * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mW = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, O * O, C, wRound16(16)),
                    { (uint64_t)(O * O), (uint64_t)C, 1 },
                    { (uint64_t)(O * O) * 2, (uint64_t)C * O * O * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias;
  p.norm = norm;
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.n = n;
  p.Sp = Sp;
  p.tilesI = (n + 23) / 24;
  p.tilesJ = (n + 7) / 8;
  p.tiles = p.tilesI * p.tilesJ;
  p.down = 1.f;
  p.up = up;
  p.after = after;
  static const int twoProdEnv = getenv("AF3_OPM16_2PROD") ? atoi(getenv("AF3_OPM16_2PROD")) : 0;
  static const int wHintEnv   = getenv("AF3_OPM16_WHINT") ? atoi(getenv("AF3_OPM16_WHINT")) : 0;
  static const int pdlEnv     = getenv("AF3_OPM16_PDL")   ? atoi(getenv("AF3_OPM16_PDL"))   : 0;
  p.twoProd = (uint8_t)(twoProdEnv != 0);
  p.wHint   = (uint8_t)(wHintEnv != 0);
  p.pdl     = (uint8_t)(pdlEnv > 0 ? pdlEnv : 0);

  static LF_TLS bool attr3 = false;
  if (!attr3) {
    CK(cudaFuncSetAttribute(opm16Fused3WgK, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay3::SMEM));
    attr3 = true;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int grid = std::min(sms, p.tiles);
  fl90::PV_HACC_USED = true;
  if (p.pdl) pdlLaunch(opm16Fused3WgK, dim3((unsigned)grid), dim3(512), (size_t)Lay3::SMEM, p);
  else       opm16Fused3WgK<<<dim3((unsigned)grid), dim3(512), Lay3::SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
}

// #568: 8-bit e4m3 3-consumer-WG (24 i x 8 j = 192 pairs/CTA) fully-fused OuterProductMean for --approx:
// Replaces fp8GemmTN + opm.Pt HBM round-trip + opmOut90E8K with one persistent WGMMA kernel
// (1 producer WG @ 32 regs with decoupled L/R & W warps + 3 consumer WGs @ 160 regs, 0 spills, 224 KiB SMEM).
// Phase 1: m64n256k32.f16.e4m3.e4m3 over Sp (BK_S=128); Phase 2: e4m3 quant + stmatrix.m8n8.x4.b16 into 8 KiB/WG SW128
// (R columns inverse-scattered in gopm::inK8TiledTrans so Wout8 stays natural); Phase 3: m64n128k32.f32.e4m3.e4m3.
// Checks raw f16 Inf/NaN AND pre-saturation |scaled| > 448 -> sticky LF_FL_PVOVF redo flag.
struct Params8 {
  CUtensorMap mL;      // Lcg8 e4m3 [4][nPad8*8][Sp]: dims {Sp, nPad8*8, 4}, box {128, 64, 1}, SW128
  CUtensorMap mR;      // Rt8  e4m3 [n*32][Sp]:       dims {Sp, n*32, 1},    box {128, 128, 1}, SW128
  CUtensorMap mW;      // opmW8.w e4m3 [128][1024]:   dims {1024, 128, 1},   box {128, 128, 1}, SW128
  const float* bias;
  const float* norm;
  const float* wScaleInv;
  __nv_bfloat16* pair;
  unsigned* ovf;
  int n, Sp, tilesI, tilesJ, tiles;
  float pScale, up;
  bool after;
};

struct Lay8_3 {
  static constexpr int NC = 3, BK_S8 = 128, BK_W8 = 128;
  static constexpr int LB = NC * 64 * BK_S8;         // 24 KiB
  static constexpr int RB = 256 * BK_S8;             // 32 KiB
  static constexpr int LRB = LB + RB;                // 56 KiB / stage
  static constexpr int PB_WG = 64 * 128;             // 8 KiB / WG (64 pairs x 128 e4m3, SW128)
  static constexpr int WB = C * BK_W8;               // 16 KiB / stage
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 168 KiB
  static constexpr int W_O = P_O + NC * PB_WG;       // +24 KiB = 192 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 224 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 Lay8_3 SMEM exceeds H100 227 KiB limit");
};

#if LF_GIN90
template <int SD>
TR90_DEVI void mmaN256_e8h(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
TR90_DEVI void mmaN128_e8f(float (&d)[64], uint64_t da, uint64_t db) {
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

TR90_DEVI uint32_t pack4_e4m3_ovf(uint32_t hLo, uint32_t hHi, uint32_t sc2, uint32_t& rawInf, uint32_t& scMax) {
  rawInf |= ((hLo & 0x7c007c00u) + 0x04000400u) | ((hHi & 0x7c007c00u) + 0x04000400u);
  uint32_t sLo, sHi;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(sLo) : "r"(hLo), "r"(sc2));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(sHi) : "r"(hHi), "r"(sc2));
  uint32_t aLo = sLo & 0x7fff7fffu, aHi = sHi & 0x7fff7fffu;
  asm("max.NaN.f16x2 %0, %0, %1;\n" : "+r"(scMax) : "r"(aLo));
  asm("max.NaN.f16x2 %0, %0, %1;\n" : "+r"(scMax) : "r"(aHi));
  uint16_t eLo, eHi;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eLo) : "r"(sLo));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eHi) : "r"(sHi));
  return (uint32_t)eLo | ((uint32_t)eHi << 16);
}
#endif

__global__ void __launch_bounds__(512) opm8Fused3WgK(const __grid_constant__ Params8 p) {
#if LF_GIN90
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay8_3::LR_O;
  uint8_t* sP  = sm + Lay8_3::P_O;
  uint8_t* sW  = sm + Lay8_3::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay8_3::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay8_3::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, Lay8_3::NC * 4); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, Lay8_3::NC * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nStepsS = p.Sp >> 7;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 24, j0 = tj * 8;
        for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay8_3::LRB;
            barExpect(lrFull + sl, Lay8_3::LRB);
            tma3(dst,         &p.mL, lrFull + sl, ks * 128, i0 * 8,        cg);
            tma3(dst + 8192,  &p.mL, lrFull + sl, ks * 128, (i0 + 8) * 8,  cg);
            tma3(dst + 16384, &p.mL, lrFull + sl, ks * 128, (i0 + 16) * 8, cg);
            tma3(dst + 24576, &p.mR, lrFull + sl, ks * 128, j0 * 32,       0);
            tma3(dst + 40960, &p.mR, lrFull + sl, ks * 128, (j0 + 4) * 32, 0);
            ++lrStep;
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      int wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        for (int kw = 0; kw < 8; ++kw) {
          const int sl = wStep & 1;
          const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
          if (wStep >= NST_W) barWait(wEmpty + sl, ph);
          uint8_t* dst = sW + sl * Lay8_3::WB;
          barExpect(wFull + sl, Lay8_3::WB);
          tma3(dst, &p.mW, wFull + sl, kw * 128, 0, 0);
          ++wStep;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay8_3::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + Lay8_3::LB);
  const uint32_t wBase0 = su(sW);
  const __half2 scH = __float2half2_rn(p.pScale);
  const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH);
  const float outScale = p.up * (*p.wScaleInv);
  const int stR = lane & 7, stMq = (wiw & 1) * 4 + (lane >> 3);
  const uint32_t stBase = myP_u + (uint32_t)(stR * 128 + ((stMq ^ stR) << 4));

  uint32_t rawInf = 0u, scMax = 0u, bfOvf = 0u;
  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 24 + cw * 8, jBase = tj * 8;
    float accOut[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accOut[i] = 0.f;
    for (int cg = 0; cg < 4; ++cg) {
      uint32_t accP[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) accP[i] = 0u;
      int prevSl = 0;
      auto stepKs = [&](auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay8_3::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay8_3::LRB));
        wgFence();
        mmaN256_e8h<SD>(accP, dA, dB);
        mmaN256_e8h<1>(accP, dA + 2ull, dB + 2ull);
        mmaN256_e8h<1>(accP, dA + 4ull, dB + 4ull);
        mmaN256_e8h<1>(accP, dA + 6ull, dB + 6ull);
        wgCommit();
        if constexpr (SD == 1) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      };
      if (nStepsS > 0) {
        stepKs(std::integral_constant<int, 0>{});
        for (int ks = 1; ks < nStepsS; ++ks) stepKs(std::integral_constant<int, 1>{});
        wgWait<0>();
        if (wlead) barArrive(lrEmpty + prevSl);
      }

      uint32_t pk[32];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl) {
        const int b = jl * 8;
        pk[jl * 4 + 0] = pack4_e4m3_ovf(accP[b + 0], accP[b + 2], sc2, rawInf, scMax);
        pk[jl * 4 + 1] = pack4_e4m3_ovf(accP[b + 4], accP[b + 6], sc2, rawInf, scMax);
        pk[jl * 4 + 2] = pack4_e4m3_ovf(accP[b + 1], accP[b + 3], sc2, rawInf, scMax);
        pk[jl * 4 + 3] = pack4_e4m3_ovf(accP[b + 5], accP[b + 7], sc2, rawInf, scMax);
      }

      auto stepHalf = [&](int halfIdx, auto sdTag) {
        constexpr int SD = decltype(sdTag)::value;
        if constexpr (SD == 1) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if ((wiw >> 1) == halfIdx) {
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(stBase + (uint32_t)(jl * 1024)),
                            "r"(pk[jl * 4 + 0]), "r"(pk[jl * 4 + 1]),
                            "r"(pk[jl * 4 + 2]), "r"(pk[jl * 4 + 3]) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        const int sl = wStep & 1;
        const uint32_t ph = (wStep >> 1) & 1;
        barWait(wFull + sl, ph);
        const uint64_t dA = desc128(myP_u);
        const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay8_3::WB));
        wgFence();
        mmaN128_e8f<SD>(accOut, dA, dB);
        mmaN128_e8f<1>(accOut, dA + 2ull, dB + 2ull);
        mmaN128_e8f<1>(accOut, dA + 4ull, dB + 4ull);
        mmaN128_e8f<1>(accOut, dA + 6ull, dB + 6ull);
        wgCommit();
        wgWait<0>();
        if (wlead) barArrive(wEmpty + sl);
        ++wStep;
      };
      if (cg == 0) {
        stepHalf(0, std::integral_constant<int, 0>{});
        stepHalf(1, std::integral_constant<int, 1>{});
      } else {
        stepHalf(0, std::integral_constant<int, 1>{});
        stepHalf(1, std::integral_constant<int, 1>{});
      }
    }

    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int i0 = iBase + (pr0 & 7), j0 = jBase + (pr0 >> 3);
    const int i1 = iBase + (pr1 & 7), j1 = jBase + (pr1 >> 3);
    const bool ok0 = (i0 < p.n && j0 < p.n);
    const bool ok1 = (i1 < p.n && j1 < p.n);
    const float n0 = ok0 ? __ldg(p.norm + (size_t)i0 * p.n + j0) : 0.f;
    const float n1 = ok1 ? __ldg(p.norm + (size_t)i1 * p.n + j1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    if (ok0) {
      __nv_bfloat16* dst = p.pair + ((size_t)i0 * p.n + j0) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v0 = p.after ? (outScale * accOut[nb * 4 + 0] * inv0 + bv.x) : ((bv.x + outScale * accOut[nb * 4 + 0]) * inv0);
        float v1 = p.after ? (outScale * accOut[nb * 4 + 1] * inv0 + bv.y) : ((bv.y + outScale * accOut[nb * 4 + 1]) * inv0);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
        bfOvf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = res;
      }
    }
    if (ok1) {
      __nv_bfloat16* dst = p.pair + ((size_t)i1 * p.n + j1) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v2 = p.after ? (outScale * accOut[nb * 4 + 2] * inv1 + bv.x) : ((bv.x + outScale * accOut[nb * 4 + 2]) * inv1);
        float v3 = p.after ? (outScale * accOut[nb * 4 + 3] * inv1 + bv.y) : ((bv.y + outScale * accOut[nb * 4 + 3]) * inv1);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
        bfOvf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = res;
      }
    }
  }
  const __half2 hm = *reinterpret_cast<const __half2*>(&scMax);
  const float mx = fmaxf(__half2float(hm.x), __half2float(hm.y));
  if (((rawInf | bfOvf) & 0x80008000u) || !(mx <= 448.f)) atomicExch(p.ovf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool canRun8(bool pair16, int n, int S, int cm, int oCh, int cCh) {
  static const bool hopper = hopperKernels();
  static const bool on = !(getenv("AF3_OPM8_FUSED") && !atoi(getenv("AF3_OPM8_FUSED")));
  static const int minN = getenv("AF3_OPM8_FUSED_MINN") ? atoi(getenv("AF3_OPM8_FUSED_MINN")) : 128;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return on && hopper && sms >= 132 && pair16 && n >= minN && S >= 128 && cm == 64 && oCh == O && cCh == C
      && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}

inline void run8(const uint8_t* Lcg8, const uint8_t* Rt8, const opmOut90::E8W& w8, const float* bias, const float* norm,
                 float* pair, int n, int nPad8, int Sp, float pScale, float up, bool after, unsigned* ovf) {
  Params8 p{};
  p.mL = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, Lcg8,
                    { (uint64_t)Sp, (uint64_t)(nPad8 * 8), 4 },
                    { (uint64_t)Sp, (uint64_t)nPad8 * 8 * Sp },
                    { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mR = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, Rt8,
                    { (uint64_t)Sp, (uint64_t)(n * O), 1 },
                    { (uint64_t)Sp, (uint64_t)n * O * Sp },
                    { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mW = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w,
                    { (uint64_t)(O * O), (uint64_t)C, 1 },
                    { (uint64_t)(O * O), (uint64_t)C * O * O },
                    { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias;
  p.norm = norm;
  p.wScaleInv = w8.inv;
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.ovf = ovf;
  p.n = n;
  p.Sp = Sp;
  p.tilesI = (n + 23) / 24;
  p.tilesJ = (n + 7) / 8;
  p.tiles = p.tilesI * p.tilesJ;
  p.pScale = pScale;
  p.up = up;
  p.after = after;

  static LF_TLS bool attr8 = false;
  if (!attr8) {
    smemAttrNamed(opm8Fused3WgK, (size_t)Lay8_3::SMEM, "opm16Fused90::opm8Fused3WgK");
    attr8 = true;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int grid = std::min(sms, p.tiles);
  fl90::PV_HACC_USED = true;
  opm8Fused3WgK<<<dim3((unsigned)grid), dim3(512), Lay8_3::SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
}
}  // namespace opm16Fused90
