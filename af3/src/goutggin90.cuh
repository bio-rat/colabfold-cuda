// goutggin90.cuh - fused row goutg90K + column gin90K on Hopper (sm_90a), included inside namespace gout90 (gout90.cuh).
// Eliminates the full bf16 pair write->strided-transposed-read round trip (and 592 kernel launches + bias memsets) between
// pairAttention1 (row, tr=false) and pairAttention2 (col, tr=true):
//   - 100%-resident weights (zero weight reloads): sWout (32 KB) + sWg (32 KB) + sWqkv (96 KB) + sWb[4][128] (1 KB) = 161 KB.
//   - 2 warpgroups (256 threads, up to 255 regs/thread), each owning 16 KB sP + 16 KB sXY (sX gathered, reused as sY for Q/K/V).
//   - Double-pipelined with 1 stage via split pFull/xFull barriers: next tile's sP loads during Q/K/V WGMMAs; next tile's sX loads
//     during next tile's Phase 1a (gate LN + Wg WGMMA).
//   - EDGE mode (1 <= n % 64 <= 16, e.g. 261 tail=5, 522 tail=10): packs 4 consecutive rows of the short tail into one 64-row tile
//     ({64, 16, 4} loads/pair store, 4x {128, 1, 16}/{64, 1, 16} transposed qkvgOut stores), cutting 261-tok tiles 1305 -> 1110 (-15%).
#pragma once

struct FuseGin {
  bool want = false, done = false, swapBias = false, k8 = false, q8 = false;
  const float *gmQ = nullptr, *btQ = nullptr;
  const half *WqCol = nullptr, *WbCol = nullptr;
  half *out = nullptr, *bias = nullptr;
  int stride = 0;
  float qs = 0.f;
  float vScale = 1.f;
  bool qh = false;   // (QH: the f16 queries were written times qs)
  float vShift = 0.f;   // (V shift: the V this producer wrote is V + vShift, flash90 subtracts it - set only where the folded q|k|v rows carried it)
};
inline LF_TLS FuseGin FUSE_GIN;

template <int RW_ = 2>
struct LayGG_ {
  static constexpr int RW = RW_, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0;
  static constexpr int WG_O   = (RW == 3) ? 16384 : 32768;
  static constexpr int WQKV_O = (RW == 3) ? 32768 : 65536;
  static constexpr int P_O = WQKV_O + 3 * 32768;             // RW=2: 163,840
  static constexpr int XY_O = P_O + RW * HTILE;              // RW=2: 196,608
  static constexpr int WB_O = XY_O + RW * HTILE;             // RW=2: 229,376
  static constexpr int BAR_O = WB_O + 1024;                  // RW=2: 230,400: wBar + pFull[2] + xFull[2] = 40 B
  static constexpr int AF_O = BAR_O + (RW == 3 ? 128 : 64);  // RW=2: 230,464: sGmG + sBtG + sGmQ = 3 * 512 = 1,536 B
  static constexpr int SMEM = AF_O + 3 * 512;                // RW=2: 232,000 <= 232,448
  // #304 K136 (FOLD=true only, no sWb/sGm): Q=(0,16384), K=(32768,50176), B=(49152,66560), V=(67584,83968)
  static constexpr int K136_P_O = WQKV_O + 100352;           // RW=2: 165,888; RW=3 (GO_E8): 133,120
  static constexpr int K136_XY_O = K136_P_O + RW * HTILE;    // RW=2: 198,656; RW=3 (GO_E8): 182,272
  static constexpr int K136_BAR_O = K136_XY_O + RW * HTILE;  // RW=2: 231,424; RW=3 (GO_E8): 231,424
  static constexpr int K136_SMEM = K136_BAR_O + (RW == 3 ? 128 : 64); // RW=2: 231,488; RW=3: 231,552 <= 232,448
  static_assert((RW == 3 || SMEM <= 232448) && K136_SMEM <= 232448, "goutgGin90K shared memory");
};
using LayGG = LayGG_<2>;
struct LayGG3F16 {
  static constexpr int RW = 3, NTHR = 384, HTILE = 16384;
  static constexpr int WOUT_O = 0, WG_O = 32768, WQKV_O = 65536;
  static constexpr int K136_P_O = WQKV_O + 100352;              // 165,888
  static constexpr int K136_XY_O = K136_P_O;                    // 165,888 (shared per-WG 16 KiB buffer for P, X, Y!)
  static constexpr int K136_BAR_O = K136_P_O + RW * HTILE;      // 215,040
  static constexpr int K136_SMEM = K136_BAR_O + 128;            // 215,168 <= 232,448
  static_assert(K136_SMEM <= 232448, "LayGG3F16 shared memory");
};

struct ParamsGG {
  CUtensorMap mx;       // gathered f16 [pairs][C]: dims {C, pairs, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;       // pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;       // Wout_row K-major f16 [C][C]: box {64, 128, 1}, 128B swizzle
  CUtensorMap mwg;      // Wq_row K-major f16 [512][C]: gate at row 384, box {64, 128, 1}, 128B swizzle
  CUtensorMap mwqkv;    // Wq_col K-major f16 [512][C]: Q/K/V at rows 0/128/256, box {64, 128, 1}, 128B swizzle
  CUtensorMap mo;       // col qkvgOut f16 [n (b)][n (a)][512]: dims {512, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mo8;      // col qkvgOut bytes [n (b)][n (a)][1024]: dims {1024, n, n}, box {128, 1, 64}, 128B swizzle
  const half* wbKm;     // kMajor(Wb_col, 128, 16): first 4 rows are [4][128] f16
  const float *gmG, *btG, *gmQ, *btQ;
  half* bias;
  int n, tilesRow, tiles, stride;
  bool swap;
  float q8s;
  float qhs = 0.f;   // QH: the f16 queries' scale (0 = unscaled; flash90.cuh's QH)
  float vs = 1.f;
  bool prePair = false;
  uint64_t xProp = 0, pOutProp = 0, qkvProp = 0;
  float pOutFrac = 0.f;
  bool evenDeal = true;   // (AF3_GG_EVEN, default on: see the deal in goutgGin90K)
  int pf = 0;   // (AF3_GG_PF: the next tile's gathered x loaded as soon as this one's is in registers, and into registers before the
                // q / k / v epilogues take its buffer - as toutGin90K's product)
  uint32_t* dynCtr = nullptr;
  float e8hg = 0.5f, e8io = 1.f; // (AF3_GOUT_E8: 0.5/swg for folded gate tanh, 1/(4*swo) for Wout residual)
  // (claude, PV8T column / AF3_PV8=4) TT: transposed tiles - a tile is 64 consecutive a at one b (ar = b, b0 = a0), through boxes
  // {.., 1, 64} / {.., 64, 1} and swapped coordinates, so the tile's V is 64 consecutive KEYS of column-attention row b and goes
  // out once more as e4m3 V^T (mv8t, toutGin90K's row layout). The bias's (i, j) roles flip with p.swap on the host
  bool tt = false, v8t = false, tto = false, v8only = false;   // (tto: TT tiles b-fastest - concurrent tiles share an a-block: AF3_GG_TTO)
  CUtensorMap mk8t;     // (K8T: e4m3 K; Blk32K when !K8: f16 [rg4*4+h][8*T][64][32] SW64)
  int k8tT = 0; bool k8tOn = false, kv8p = false, qPk = false;
  bool blk32kOn = false, blk32kOnly = false;
  uint32_t v8sc = 0x4c004c00u;
  int x8 = 0;           // (#438B: gathered input is e4m3 [rows][n][128], 8 KiB SW128 TMA, 16B private LDSM order)
  CUtensorMap mv8t;
  bool q8_16 = false;   // (#1122 BIO-RAT Q8E4: store pre-scaled 16a2 Q in E4M3, decoded to FP16 in flash90)
  uint8_t kvrnd8 = 0;   // (#1163: 8a2 QKV8 analytic scaled truncation: 0=off, 1=q1k2v0, 2=q1k2v1, 3=q1k1v1)
  unsigned* pvOvf = nullptr;
  // (#1223b Stage 2: fused XOR4/XOR8 4:1 K/V store for regular interior tiles)
  const int* tkTileSlot = nullptr;
  uint8_t* tkKvDst = nullptr;
  int tkTilesM = 0, tkRg4 = 0, tkG = 0;
  CUtensorMap mtkK;
  uint8_t* lmKvDst = nullptr;
  int lmRg4 = 0;
};

struct ParamsGGE : ParamsGG {
  CUtensorMap mxEdge;   // gathered f16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap mpEdge;   // pair bf16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap moEdge;   // col qkvgOut f16 [n][n][512]: box {64, 1, 16}, 128B swizzle
  CUtensorMap mo8Edge;  // col qkvgOut bytes [n][n][1024]: box {128, 1, 16}, 128B swizzle
  int bodyTiles;
};

#if LF_GIN90
TR90_DEVI void chainRS128(float (&acc)[64], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRS0<0>(acc, af[0], lo, hi);         tr90::mmaRS<32>(acc, af[1], lo, hi);
  tr90::mmaRS<64>(acc, af[2], lo, hi);         tr90::mmaRS<96>(acc, af[3], lo, hi);
  tr90::mmaRS<16384>(acc, af[4], lo, hi);      tr90::mmaRS<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRS<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRS<16384 + 96>(acc, af[7], lo, hi);
}
template <int OFF>
TR90_DEVI void mmaRS136_0(float (&d)[64], float (&ab)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
      "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
      "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
      "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
      "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
      "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
      "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
      "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
      "=f"(ab[0]),"=f"(ab[1]),"=f"(ab[2]),"=f"(ab[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS136(float (&d)[64], float (&ab)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(ab[0]),"+f"(ab[1]),"+f"(ab[2]),"+f"(ab[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
TR90_DEVI void chainRS136(float (&acc)[64], float (&ab)[4], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mmaRS136_0<0>(acc, ab, af[0], lo, hi);        mmaRS136<32>(acc, ab, af[1], lo, hi);
  mmaRS136<64>(acc, ab, af[2], lo, hi);         mmaRS136<96>(acc, ab, af[3], lo, hi);
  mmaRS136<17408>(acc, ab, af[4], lo, hi);      mmaRS136<17408 + 32>(acc, ab, af[5], lo, hi);
  mmaRS136<17408 + 64>(acc, ab, af[6], lo, hi); mmaRS136<17408 + 96>(acc, ab, af[7], lo, hi);
}
// (#535a/#535b: f16-accumulated WGMMA helpers for goutgGin90K<..., HACC=true> under --approx=2)
template <int OFF, int SD>
TR90_DEVI void ggMmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI void ggChainRS128h(uint32_t (&acc)[32], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  ggMmaRS128h<0, 0>(acc, af[0], lo, hi);         ggMmaRS128h<32, 1>(acc, af[1], lo, hi);
  ggMmaRS128h<64, 1>(acc, af[2], lo, hi);        ggMmaRS128h<96, 1>(acc, af[3], lo, hi);
  ggMmaRS128h<16384, 1>(acc, af[4], lo, hi);     ggMmaRS128h<16384 + 32, 1>(acc, af[5], lo, hi);
  ggMmaRS128h<16384 + 64, 1>(acc, af[6], lo, hi); ggMmaRS128h<16384 + 96, 1>(acc, af[7], lo, hi);
}
template <int OFF, int SD>
TR90_DEVI void ggMmaRS136h(uint32_t (&d)[32], uint32_t (&ab)[2], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(ab[0]),"=r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(ab[0]),"+r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI void ggFenceR32(uint32_t (&a)[32]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]),
                    "+r"(a[16]),"+r"(a[17]),"+r"(a[18]),"+r"(a[19]),"+r"(a[20]),"+r"(a[21]),"+r"(a[22]),"+r"(a[23]),
                    "+r"(a[24]),"+r"(a[25]),"+r"(a[26]),"+r"(a[27]),"+r"(a[28]),"+r"(a[29]),"+r"(a[30]),"+r"(a[31]) :: "memory");
}
TR90_DEVI void ggChainRS136h(uint32_t (&acc)[32], uint32_t (&ab)[2], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  ggMmaRS136h<0, 0>(acc, ab, af[0], lo, hi);         ggMmaRS136h<32, 1>(acc, ab, af[1], lo, hi);
  ggMmaRS136h<64, 1>(acc, ab, af[2], lo, hi);        ggMmaRS136h<96, 1>(acc, ab, af[3], lo, hi);
  ggMmaRS136h<17408, 1>(acc, ab, af[4], lo, hi);     ggMmaRS136h<17408 + 32, 1>(acc, ab, af[5], lo, hi);
  ggMmaRS136h<17408 + 64, 1>(acc, ab, af[6], lo, hi); ggMmaRS136h<17408 + 96, 1>(acc, ab, af[7], lo, hi);
}
#endif

template <bool K8, bool Q8, typename PT = ParamsGG, bool SM = false, bool FOLD = false, bool DYN = false, bool GO_E8 = false, bool K136 = false, int RW = 2, bool KVRND = false, bool HACC = false, bool QPK16 = false, bool TK = false, int CF = 0>   // (#1229) TK: the fused merged-key store (level 3 only) compiled in
__global__ void __launch_bounds__(LayGG_<RW>::NTHR, 1) goutgGin90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  // (#1230) CF = 1: the layout switches of a plain-tile launch as literals (200 tokens, 8-bit: trunk -.33 pct; the transposed forms of
  // 400-1,400 tokens and the 16-bit forms gained nothing and keep reading p). Same arithmetic, same bytes; ggCf() is the host's test
  const bool cf_swap = CF ? false : p.swap;
  const bool cf_prePair = CF ? true : p.prePair;
  const bool cf_evenDeal = CF ? true : p.evenDeal;
  const bool cf_tt = CF ? false : p.tt;
  const bool cf_tto = CF ? false : p.tto;
  const bool cf_v8t = CF ? false : p.v8t;
  const bool cf_v8only = CF ? false : p.v8only;
  const bool cf_kv8p = CF ? false : p.kv8p;
  const bool cf_k8tOn = CF ? false : p.k8tOn;
  const bool cf_blk32kOn = CF ? false : p.blk32kOn;
  const bool cf_blk32kOnly = CF ? false : p.blk32kOnly;

  constexpr bool SHARED_P = (!GO_E8 && RW == 3);
  constexpr bool QKV8 = K8 && Q8 && GO_E8 && K136 && HACC && KVRND;
  // Reclaim 50 KB unused FP16-K136 weight space in QKV8 RW==3: give each WG disjoint 16 KB sP, sY, sX inside 231,552 B!
  constexpr bool SEP_X = QKV8 && (RW == 3);
  using L = std::conditional_t<SHARED_P, LayGG3F16, LayGG_<RW>>;
  static_assert(RW == 2 || (K136 && FOLD && (GO_E8 || HACC)), "3-WG goutgGin90K requires K136 + FOLD + (GO_E8 || HACC)");
  constexpr bool EDGE = std::is_same_v<PT, ParamsGGE>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint8_t* sWqkv = smem + L::WQKV_O;
  float*   sQkvSc = reinterpret_cast<float*>(sWqkv + 50176u);
  uint8_t* sPAll  = smem + (SEP_X ? 83968  : (K136 ? L::K136_P_O  : LayGG_<RW>::P_O));
  uint8_t* sXYAll = smem + (SEP_X ? 133120 : (K136 ? L::K136_XY_O : LayGG_<RW>::XY_O));
  half*    sWb   = reinterpret_cast<half*>(smem + LayGG_<RW>::WB_O);
  float*   sGmG  = reinterpret_cast<float*>(smem + LayGG_<RW>::AF_O);
  float*   sBtG  = sGmG + 128;
  float*   sGmQ  = sBtG + 128;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + (K136 ? L::K136_BAR_O : LayGG_<RW>::BAR_O));
  uint64_t* wBar = bars;
  uint64_t* pFull = bars + 1;
  uint64_t* xFull = bars + 1 + L::RW;
  int* sTile = reinterpret_cast<int*>(smem + (K136 ? L::K136_BAR_O : LayGG_<RW>::BAR_O) + (RW == 3 ? 64 : 40));

  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0 && lane == 0);

  if (tid == 128) {
    barInit(wBar, 1);
    for (int w = 0; w < L::RW; ++w) { barInit(pFull + w, 1); barInit(xFull + w, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wBar, QKV8 ? (32768 + 49152) : (32768 + 3 * 32768));
      tma3(su(sWout), &p.mw, wBar, 0, 0);
      tma3(su(sWg),   &p.mwg, wBar, 0, 0);
    } else {
      barExpect(wBar, 5 * 32768);
      tma3(su(sWout), &p.mw, wBar, 0, 0);         tma3(su(sWout) + 16384, &p.mw, wBar, 64, 0);
      tma3(su(sWg),   &p.mwg, wBar, 0, FOLD ? 0 : 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, FOLD ? 0 : 384);
    }
    if constexpr (QKV8) {
      tma3(su(sWqkv),          &p.mwqkv, wBar, 0,   0);
      tma3(su(sWqkv) + 16384u, &p.mwqkv, wBar, 0, 128);
      tma3(su(sWqkv) + 32768u, &p.mwqkv, wBar, 0, 256);
    } else if constexpr (K136) {
      tma3(su(sWqkv),          &p.mwqkv, wBar,  0,   0);
      tma3(su(sWqkv) + 16384u, &p.mwqkv, wBar, 64,   0);
      tma3(su(sWqkv) + 32768u, &p.mwqkv, wBar,  0, 128);
      tma3(su(sWqkv) + 50176u, &p.mwqkv, wBar, 64, 128);
      tma3(su(sWqkv) + 67584u, &p.mwqkv, wBar,  0, 256);
      tma3(su(sWqkv) + 83968u, &p.mwqkv, wBar, 64, 256);
    } else {
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        tma3(su(sWqkv) + b * 32768,         &p.mwqkv, wBar,  0, 128 * b);
        tma3(su(sWqkv) + b * 32768 + 16384, &p.mwqkv, wBar, 64, 128 * b);
      }
    }
  }
  if (tid < 64) {
    if constexpr (QKV8) {
      if (tid < 32) {
        const uint4 val = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
        const int h = tid >> 3, v = tid & 7;
        uint8_t* bDst = sWqkv + 49152u;
        const int r0 = 2 * h, r1 = r0 + 1;
        *reinterpret_cast<uint4*>(bDst + (uint32_t)r0 * 128u + (uint32_t)((v ^ r0) << 4)) = val;
        *reinterpret_cast<uint4*>(bDst + (uint32_t)r1 * 128u + (uint32_t)((v ^ r1) << 4)) = val;
      }
      if (tid < 16) sQkvSc[tid] = p.gmQ[tid];
    } else if constexpr (K136) {
      // ChatGPT #304: write each bias head h twice at rows r=2h, 2h+1 under 128B swizzle into B[kc] behind K[kc]
      const uint4 val = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
      const int h = tid >> 4, kc = (tid >> 3) & 1, v = tid & 7;
      uint8_t* bDst = sWqkv + (kc ? 66560u : 49152u);
      const int r0 = 2 * h, r1 = r0 + 1;
      *reinterpret_cast<uint4*>(bDst + (uint32_t)r0 * 128u + (uint32_t)((v ^ r0) << 4)) = val;
      *reinterpret_cast<uint4*>(bDst + (uint32_t)r1 * 128u + (uint32_t)((v ^ r1) << 4)) = val;
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      if constexpr (SM) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.wbKm) + tid;
        reinterpret_cast<uint4*>(sWb)[tid] = make_uint4(src[0], src[64], src[128], src[192]);
      } else {
        reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
      }
#else
      reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
#endif
    }
  }
  if constexpr (K136) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if constexpr (SM && !FOLD) {
    if (tid < 128) {
      sGmG[tid] = p.gmG[tid];
      sBtG[tid] = p.btG[tid];
      sGmQ[tid] = p.gmQ[tid];
    }
  }
  __syncthreads();
  if (!cf_prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  constexpr bool HACC8  = HACC && (K8 && Q8 && GO_E8 && K136);
  constexpr bool HACC16 = HACC && (!K8 && !Q8 && !GO_E8);
  uint8_t* sP  = sPAll + cw * L::HTILE;
  uint8_t* sXY = sXYAll + cw * L::HTILE;
  const uint32_t sPu = su(sP), sXYu = su(sXY);
  constexpr uint32_t SX_OFF = SEP_X ? 49152u : 0u;
  // (fable, even deal - tin90K's: launches of at most three rounds start warpgroup cw of block b at tile b + cw * grid, block counts differ
  // by at most one; 16-bit form at 200: 17.4 -> 16.1 ms a fold. AF3_GG_EVEN=0 keeps the block-major deal, which longer launches always use.
  // Three rounds, not two, since 12-20: the 16-bit form at 200 is 650 tiles (edge tiles in) on 264 slots = 2.46 rounds, where the
  // block-major deal gave 61 blocks six tiles and 71 blocks four; even, 122 blocks run one warpgroup alone in the third round. Same
  // tiles and arithmetic. GH200 16a2 200 warm trunk R10 136.66 -> 135.63 ms, 190 / 203 -0.9 / -1.2 ms, 216..320 level at 3, 4 or 6)
  constexpr int EVEN_ROUNDS = 3;
  const int stride = (int)gridDim.x * L::RW;
  const int first = (cf_evenDeal && p.tiles <= EVEN_ROUNDS * stride) ? (int)blockIdx.x + cw * (int)gridDim.x : (int)blockIdx.x * L::RW + cw;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

  const uint32_t tcDiv = (!EDGE && cf_tto) ? (uint32_t)p.n : (uint32_t)p.tilesRow;
  const uint32_t tcMul = (!GO_E8) ? (0xffffffffu / tcDiv) : 0u;
  auto tileCoordsById = [&](int t, int& ar, int& b0, bool& isEdge) {
    if constexpr (EDGE) {
      if (t < p.bodyTiles) { isEdge = true; ar = t * 4; b0 = p.tilesRow * 64; return; }
      const uint32_t tb = (uint32_t)(t - p.bodyTiles);
      uint32_t q, r;
      if constexpr (!GO_E8) {
        q = __umulhi(tb, tcMul); r = tb - q * tcDiv;
        if (r >= tcDiv) { ++q; r -= tcDiv; }
      } else {
        q = tb / tcDiv; r = tb - q * tcDiv;
      }
      isEdge = false; ar = (int)q; b0 = (int)r * 64; return;
    }
    const uint32_t ut = (uint32_t)t;
    uint32_t q, r;
    if constexpr (!GO_E8) {
      q = __umulhi(ut, tcMul); r = ut - q * tcDiv;
      if (r >= tcDiv) { ++q; r -= tcDiv; }
    } else {
      q = ut / tcDiv; r = ut - q * tcDiv;
    }
    isEdge = false;
    if (cf_tto) { ar = (int)r; b0 = (int)q * 64; }
    else { ar = (int)q; b0 = (int)r * 64; }
  };
  auto tileCoords = [&](int k, int& ar, int& b0, bool& isEdge) {
    tileCoordsById(first + k * stride, ar, b0, isEdge);
  };

  auto issuePId = [&](int t) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    barExpect(pFull + cw, L::HTILE);
    const CUtensorMap* mpMap = &p.mp;
    if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(sPu + sl * 8192u), "l"(mpMap), "r"(su(pFull + cw)), "r"(64 * sl), "r"(cf_tt ? ar : b0), "r"(cf_tt ? b0 : ar) : "memory");
  };
  auto issueP = [&](int k) { issuePId(first + k * stride); };
  const uint64_t xPol = goutL2Pol(p.xProp), pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac), qkvPol = goutL2Pol(p.qkvProp);
  auto issueXId = [&](int t) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    if (p.x8) {
      barExpect(xFull + cw, 8192);
      if constexpr (EDGE) {
        if (isEdge) {
          tma3LoadHint(sXYu + SX_OFF, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
          return;
        }
      }
      tma3LoadHint(sXYu + SX_OFF, &p.mx, xFull + cw, 0, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
      return;
    }
    barExpect(xFull + cw, L::HTILE);
    if constexpr (EDGE) {
      if (isEdge) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3LoadHint(sXYu + SX_OFF + sl * 8192u, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
        return;
      }
    }
    tma3LoadHint(sXYu + SX_OFF,         &p.mx, xFull + cw,  0, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
    tma3LoadHint(sXYu + SX_OFF + 8192u, &p.mx, xFull + cw, 64, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
  };
  auto issueX = [&](int k) { issueXId(first + k * stride); };

  auto claimTile = [&](int slot) -> int {
    if (issuer) {
      const uint32_t raw = atomicInc(p.dynCtr, (uint32_t)(p.tiles + stride - 1));
      sTile[slot] = (int)raw;
    }
    barSync(1 + cw);
    return sTile[slot];
  };

  int tCur = 0;
  if constexpr (DYN) {
    tCur = claimTile(cw);
    if (issuer && tCur < p.tiles) { issuePId(tCur); if (!cf_prePair && !SHARED_P) issueXId(tCur); }
    if (cf_prePair && tCur >= p.tiles) { PDL_WAIT(); PDL_TRIGGER(); }
  } else {
    if (issuer && nIter > 0) { issueP(0); if (!cf_prePair && !SHARED_P) issueX(0); }
    if (cf_prePair && nIter == 0) { PDL_WAIT(); PDL_TRIGGER(); }
  }
  barWait(wBar, 0);

  const uint64_t dwOut = desc(su(sWout)), dwG = desc(su(sWg));
  const uint64_t dwQ = desc(su(sWqkv));
  const uint64_t dwK = desc(su(sWqkv) + (QKV8 ? 16384u : 32768u));
  const uint64_t dwV = desc(su(sWqkv) + (QKV8 ? 32768u : (K136 ? 67584u : 65536u)));
  const uint64_t dwB = desc(su(sWqkv) + 49152u);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t xr0[16], xr1[16];   // the gathered tile's words, as phase 1b reads them (only 0..7 used when GO_E8 && p.x8)
  auto loadX = [&] {
    if (p.x8) {
      uint32_t e0[8], e1[8];
      ldTile128E8Raw(e0, e1, sXYu, wiw, lane);
      if constexpr (GO_E8) {
#pragma unroll
        for (int c = 0; c < 8; ++c) { xr0[c] = e0[c]; xr1[c] = e1[c]; }
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          xr0[2 * c]     = cvtE8Pair(e0[c], 0);
          xr0[2 * c + 1] = cvtE8Pair(e0[c], 1);
          xr1[2 * c]     = cvtE8Pair(e1[c], 0);
          xr1[2 * c + 1] = cvtE8Pair(e1[c], 1);
        }
      }
    } else {
      ldTile128(xr0, xr1, sXYu, wiw, lane);
    }
  };
  const bool pf = (RW == 2) && (p.pf != 0);
  for (int k = 0; DYN ? (tCur < p.tiles) : (k < nIter); ++k) {
    int ar, b0; bool isEdge;
    if constexpr (DYN) tileCoordsById(tCur, ar, b0, isEdge);
    else tileCoords(k, ar, b0, isEdge);
    const int ph = k & 1;

    // ---- Phase 1a: wait for sP, quad-lane LN1(pair) -> af[8][4] -> Wg WGMMA (sX still arriving!)
    barWait(pFull + cw, ph);
    uint32_t af[8][4];
    uint32_t go8[4][4] = {};
    uint32_t x0[16], x1[16];      // (astra e32a628: the pair fragments kept across both products for the residual)
    {
      float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      ldTile128(x0, x1, sPu, wiw, lane);
      if constexpr (SHARED_P) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer && !(cf_prePair && k == 0)) {
          if constexpr (DYN) issueXId(tCur); else issueX(k);
        }
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a0 = zs::lo(x0[nb]), a1 = zs::hi(x0[nb]), b0 = zs::lo(x1[nb]), b1 = zs::hi(x1[nb]);
        s0 += a0 + a1; v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
        s1 += b0 + b1; v1 = fmaf(b0, b0, fmaf(b1, b1, v1));
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      if constexpr (FOLD) {
        const float mi0 = fmaf(-m0, i0, 0.25f), mi1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          if constexpr (GO_E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hh]     |= e8x2(fmaf(zs::lo(x0[nb]), i0, mi0), fmaf(zs::hi(x0[nb]), i0, mi0)) << sh;
            go8[st][2 * hh + 1] |= e8x2(fmaf(zs::lo(x1[nb]), i1, mi1), fmaf(zs::hi(x1[nb]), i1, mi1)) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2]     = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(x0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0)), fmaf(zs::hi(x0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0))));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(x1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1)), fmaf(zs::hi(x1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1))));
          }
        }
      } else {
      const float mi0 = -m0 * i0, mi1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
        const float2 bt = SM ? *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(zs::lo(x0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(zs::hi(x0[nb]), i0, mi0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(zs::lo(x1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(zs::hi(x1[nb]), i1, mi1), gm.y, bt.y));
      }
      }
#else
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += zs::lo(x0[nb]) + zs::hi(x0[nb]); s1 += zs::lo(x1[nb]) + zs::hi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(x0[nb]) - m0, b = zs::hi(x0[nb]) - m0, c = zs::lo(x1[nb]) - m1, d = zs::hi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf((zs::lo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((zs::lo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
#endif
    }
    float accA[HACC16 ? 1 : 64];
    uint32_t accAH[(HACC16 || HACC8) ? 32 : 1];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwG);
    } else if constexpr (HACC16) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      ggChainRS128h(accAH, af, dwG);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      chainRS128(accA, af, dwG);
    }
    wgCommit();
    if (cf_prePair && k == 0) { PDL_WAIT(); PDL_TRIGGER(); if (issuer) { if constexpr (DYN) issueXId(tCur); else issueX(0); } }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if (pf && k > 0) {
      if constexpr (!GO_E8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr0[nb]) : "r"(xr0[nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr1[nb]) : "r"(xr1[nb]), "r"(0x38003800u));
        }
      }
      // Pin xr0/xr1 before wgWait0 so ptxas finishes loads/scales inside Wg's empty latency window.
      if (GO_E8 && p.x8) {
        asm volatile("" :: "r"(xr0[0]), "r"(xr0[1]), "r"(xr0[2]), "r"(xr0[3]), "r"(xr0[4]), "r"(xr0[5]), "r"(xr0[6]), "r"(xr0[7]),
                           "r"(xr1[0]), "r"(xr1[1]), "r"(xr1[2]), "r"(xr1[3]), "r"(xr1[4]), "r"(xr1[5]), "r"(xr1[6]), "r"(xr1[7]) : "memory");
      } else {
        asm volatile("" :: "r"(xr0[0]), "r"(xr0[1]), "r"(xr0[2]), "r"(xr0[3]), "r"(xr0[4]), "r"(xr0[5]), "r"(xr0[6]), "r"(xr0[7]),
                           "r"(xr0[8]), "r"(xr0[9]), "r"(xr0[10]), "r"(xr0[11]), "r"(xr0[12]), "r"(xr0[13]), "r"(xr0[14]), "r"(xr0[15]),
                           "r"(xr1[0]), "r"(xr1[1]), "r"(xr1[2]), "r"(xr1[3]), "r"(xr1[4]), "r"(xr1[5]), "r"(xr1[6]), "r"(xr1[7]),
                           "r"(xr1[8]), "r"(xr1[9]), "r"(xr1[10]), "r"(xr1[11]), "r"(xr1[12]), "r"(xr1[13]), "r"(xr1[14]), "r"(xr1[15]) : "memory");
      }
    }
#endif
    wgWait0();
    if constexpr (HACC16) ggFenceR32(accAH); else fenceF(accA);
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Phase 1b: wait for sX (gathered), gate into af[8][4]/go8[4][4], run Wout WGMMA
    uint32_t th0[GO_E8 ? 16 : 1], th1[GO_E8 ? 16 : 1];
    if constexpr (GO_E8) {
      // Pack + tanh 64 f32 gate accumulators -> 32 f16x2 BEFORE barWait(xFull) (-32 live regs across load).
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t ga = packH(accA[4 * nb] * p.e8hg,     accA[4 * nb + 1] * p.e8hg);
        const uint32_t gb = packH(accA[4 * nb + 2] * p.e8hg, accA[4 * nb + 3] * p.e8hg);
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th0[nb]) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th1[nb]) : "r"(gb));
      }
    }
    if (!pf || k == 0) {
      barWait(xFull + cw, ph);
      if constexpr (GO_E8 && RW == 3) {
        // RW == 3 never prefetches (pf == false): load directly into local registers below to minimize live regs.
      } else {
        loadX();
        if constexpr (SHARED_P) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
        }
      }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      if constexpr (!GO_E8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr0[nb]) : "r"(xr0[nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr1[nb]) : "r"(xr1[nb]), "r"(0x38003800u));
        }
      }
#endif
    }
    int tNxt = 0;
    if constexpr (DYN) {
      if (pf && k == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
      tNxt = claimTile(L::RW + cw);
      if (pf && issuer) {
        if (k > 0 || tNxt < p.tiles)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (tNxt < p.tiles) issueXId(tNxt);
      }
    } else if (pf) {
      if (k == 0 && k + 1 < nIter) {                                          // (the buffer free: every warp's words read, and those
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");        // generic reads ordered before the TMA's write - later
        barSync(1 + cw);                                                      // the epilogues' last barrier and the issuer's read
      }                                                                       // wait do both)
      if (issuer) {
        if (k > 0 || k + 1 < nIter)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueX(k + 1);
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
      if (p.x8) {
        uint32_t e0[8], e1[8];
        if constexpr (RW == 3) {
          ldTile128E8Raw(e0, e1, sXYu + SX_OFF, wiw, lane);
          if constexpr (SEP_X) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
        } else {
#pragma unroll
          for (int c = 0; c < 8; ++c) { e0[c] = xr0[c]; e1[c] = xr1[c]; }
        }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1);
          const uint32_t x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          uint32_t outA, outB;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(x0w), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(x1w), "r"(th1[nb]));
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2h(outA) << sh;
          go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
        }
      } else {
        uint32_t x0l[16], x1l[16];
        if constexpr (RW == 3) {
          ldTile128(x0l, x1l, sXYu + SX_OFF, wiw, lane);
          if constexpr (SEP_X) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
        } else {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) { x0l[nb] = xr0[nb]; x1l[nb] = xr1[nb]; }
        }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t outA, outB;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(x0l[nb]), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(x1l[nb]), "r"(th1[nb]));
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2h(outA) << sh;
          go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
        }
      }
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t ga, gb, ta, tb, outA, outB;
        const uint32_t g0 = HACC16 ? accAH[2 * nb]     : packH(accA[4 * nb],     accA[4 * nb + 1]);
        const uint32_t g1 = HACC16 ? accAH[2 * nb + 1] : packH(accA[4 * nb + 2], accA[4 * nb + 3]);
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ga) : "r"(g0), "r"(0x38003800u));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(gb) : "r"(g1), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(xr0[nb]), "r"(ta));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(xr1[nb]), "r"(tb));
        af[nb >> 1][(nb & 1) * 2]     = outA;
        af[nb >> 1][(nb & 1) * 2 + 1] = outB;
      }
    }
#else
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xr0[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&xr1[nb]));
      af[nb >> 1][(nb & 1) * 2]     = packH(a.x * sg(accA[4 * nb]),     a.y * sg(accA[4 * nb + 1]));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(accA[4 * nb + 2]), b.y * sg(accA[4 * nb + 3]));
    }
#endif
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwOut);
      wgCommit();
      if constexpr (SEP_X) {
        if (k + 1 < nIter) {
          barSync(1 + cw);
          if (issuer) issueX(k + 1);
        }
      }
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else if constexpr (HACC16) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      ggChainRS128h(accAH, af, dwOut);
      wgCommit();
      wgWait0();
      ggFenceR32(accAH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      chainRS128(accA, af, dwOut);
      wgCommit();
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Update pair in sP + keep exact bf16-rounded values in p0/p1 for col LN2
    uint32_t p0[16], p1[16];
    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
    uint32_t mnA = 0u, mxA_b = 0u, mnB = 0u, mxB_b = 0u;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t n0, n1;
      if constexpr (GO_E8) {
        n0 = zs::pk(fmaf(accA[4 * nb], p.e8io, zs::lo(x0[nb])),     fmaf(accA[4 * nb + 1], p.e8io, zs::hi(x0[nb])));
        n1 = zs::pk(fmaf(accA[4 * nb + 2], p.e8io, zs::lo(x1[nb])), fmaf(accA[4 * nb + 3], p.e8io, zs::hi(x1[nb])));
      } else if constexpr (HACC16) {
        if constexpr (zs::F16) {
          const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
          n0 = *reinterpret_cast<const uint32_t*>(&h0);
          n1 = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
          const float2 o0 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          const float2 o1 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
          n0 = zs::pk(zs::lo(x0[nb]) + o0.x, zs::hi(x0[nb]) + o0.y);
          n1 = zs::pk(zs::lo(x1[nb]) + o1.x, zs::hi(x1[nb]) + o1.y);
        }
      } else {
        n0 = zs::pk(zs::lo(x0[nb]) + accA[4 * nb],     zs::hi(x0[nb]) + accA[4 * nb + 1]);
        n1 = zs::pk(zs::lo(x1[nb]) + accA[4 * nb + 2], zs::hi(x1[nb]) + accA[4 * nb + 3]);
      }
      p0[nb] = n0; p1[nb] = n1;
      if constexpr (QKV8) {
        if (nb == 0) { mnA = n0; mxA_b = n0; mnB = n1; mxB_b = n1; }
        else {
          mnA = zs::min2(mnA, n0);
          mxA_b = zs::max2(mxA_b, n0);
          mnB = zs::min2(mnB, n1);
          mxB_b = zs::max2(mxB_b, n1);
        }
      }
      const float a0 = zs::lo(n0), a1 = zs::hi(n0), b0v = zs::lo(n1), b1v = zs::hi(n1);
      s0 += a0 + a1; s1 += b0v + b1v;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
      v1 = fmaf(b0v, b0v, fmaf(b1v, b1v, v1));
#endif
    }
    stTile128(sPu, p0, p1, wiw, lane);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
      const CUtensorMap* mpMap = &p.mp;
      if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        tma3StoreHint(mpMap, sPu + sl * 8192u, 64 * sl, cf_tt ? ar : b0, cf_tt ? b0 : ar, pOutPol);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // ---- Phase 2a: col LN2 straight from bf16-rounded p0/p1 -> af[8][4] + 4-head bias dot (store overlapped behind Q/K!)
    if constexpr (QKV8) {
      auto ggFenceS64 = [](int32_t (&a)[64]) {
#pragma unroll
        for (int i = 0; i < 64; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
      };
      auto ggFenceS4 = [](int32_t (&a)[4]) {
        asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
      };
      auto ggPackS8x4 = [](float a, float b, float c, float d, float rS, float mS) -> uint32_t {
        constexpr float MAGIC = 12582912.f;
        const uint32_t u0 = __float_as_uint(fmaf(a, rS, mS) + MAGIC);
        const uint32_t u1 = __float_as_uint(fmaf(b, rS, mS) + MAGIC);
        const uint32_t u2 = __float_as_uint(fmaf(c, rS, mS) + MAGIC);
        const uint32_t u3 = __float_as_uint(fmaf(d, rS, mS) + MAGIC);
        return __byte_perm(__byte_perm(u0, u1, 0x0040u), __byte_perm(u2, u3, 0x0040u), 0x5410u);
      };
      auto ggMmaS8_128 = [](auto offTag, auto sdTag, int32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
        constexpr int OFF = decltype(offTag)::value;
        constexpr int SD = decltype(sdTag)::value;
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
      };
      auto ggChainS8_128 = [&](int32_t (&acc)[64], const uint32_t (&a8)[4][4], uint64_t dw) {
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        ggMmaS8_128(std::integral_constant<int, 0>{},  std::integral_constant<int, 0>{}, acc, a8[0], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, acc, a8[1], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, acc, a8[2], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 96>{}, std::integral_constant<int, 1>{}, acc, a8[3], lo, hi);
      };
      auto ggMmaS8_8 = [](auto offTag, auto sdTag, int32_t (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
        constexpr int OFF = decltype(offTag)::value;
        constexpr int SD = decltype(sdTag)::value;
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
      };
      auto ggChainS8_8 = [&](int32_t (&acc)[4], const uint32_t (&a8)[4][4], uint64_t dw) {
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        ggMmaS8_8(std::integral_constant<int, 0>{},  std::integral_constant<int, 0>{}, acc, a8[0], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, acc, a8[1], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, acc, a8[2], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 96>{}, std::integral_constant<int, 1>{}, acc, a8[3], lo, hi);
      };
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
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
      // (Alex Naka / ChatGPT / Gemini: guard equal-extrema constant BF16 rows so 0.25 -> +127 without +128 -> -128 wrap)
      const bool eqA = (xMinA == xMaxA), eqB = (xMinB == xMaxB);
      const float mxA = eqA ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxA, i0, mi0)), fabsf(fmaf(xMinA, i0, mi0))), 1e-6f);
      const float mxB = eqB ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxB, i1, mi1)), fabsf(fmaf(xMinB, i1, mi1))), 1e-6f);
      const float scA = 127.f / mxA, scB = 127.f / mxB;
      const float invA = mxA * (1.f / 127.f), invB = mxB * (1.f / 127.f);
      if (p.kvrnd8 && q == 0 && p.pvOvf) {
        const bool liveA = (EDGE && isEdge) ? (ar + (rl >> 4) < p.n && b0 + (rl & 15) < p.n) : (b0 + rl < p.n);
        const bool liveB = (EDGE && isEdge) ? (ar + ((rl + 8) >> 4) < p.n && b0 + ((rl + 8) & 15) < p.n) : (b0 + rl + 8 < p.n);
        if ((liveA && (!isfinite(s0) || !isfinite(v0) || !isfinite(invA))) ||
            (liveB && (!isfinite(s1) || !isfinite(v1) || !isfinite(invB))))
          atomicExch(p.pvOvf, 1u);
      }
      const float rAs = eqA ? 0.f : (i0 * scA), mAs = eqA ? 127.f : (mi0 * scA);
      const float rBs = eqB ? 0.f : (i1 * scB), mBs = eqB ? 127.f : (mi1 * scB);
      uint32_t ax8[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ax8[j][0] = ggPackS8x4(zs::lo(p0[4 * j]),     zs::hi(p0[4 * j]),     zs::lo(p0[4 * j + 1]), zs::hi(p0[4 * j + 1]), rAs, mAs);
        ax8[j][1] = ggPackS8x4(zs::lo(p1[4 * j]),     zs::hi(p1[4 * j]),     zs::lo(p1[4 * j + 1]), zs::hi(p1[4 * j + 1]), rBs, mBs);
        ax8[j][2] = ggPackS8x4(zs::lo(p0[4 * j + 2]), zs::hi(p0[4 * j + 2]), zs::lo(p0[4 * j + 3]), zs::hi(p0[4 * j + 3]), rAs, mAs);
        ax8[j][3] = ggPackS8x4(zs::lo(p1[4 * j + 2]), zs::hi(p1[4 * j + 2]), zs::lo(p1[4 * j + 3]), zs::hi(p1[4 * j + 3]), rBs, mBs);
        fenceR4(ax8[j]);
      }
      auto epiStoreS8 = [&](auto blkTag, int32_t (&acc)[64], bool needWait, bool startNextP) {
        constexpr int blk = decltype(blkTag)::value;
        ggFenceS64(acc);
        uint8_t* Ys = (blk == 1) ? (sXY + 8192) : sXY;
        if (needWait) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        if constexpr (blk == 0 || blk == 1) {
          const uint8_t kr = p.kvrnd8;
          const float krSc = (kr == 0u || (blk == 1 && kr == 6u)) ? 1.f
                             : (blk == 0) ? (kr == 4u || kr == 5u ? 1.045f : 1.14f)
                                          : (kr == 3u ? 1.14f : 1.045f);
          const uint16_t krMask = (kr == 0u || (blk == 1 && kr == 6u)) ? (uint16_t)0xffffu
                                  : (blk == 0) ? (kr == 4u || kr == 5u ? (uint16_t)0xfefeu : (uint16_t)0xfcfcu)
                                             : (kr == 3u ? (uint16_t)0xfcfcu : (uint16_t)0xfefeu);
          const float mSc = ((blk == 1) ? 4.f : p.q8s) * krSc;
          const float sA0 = invA * (sQkvSc[4 * blk + 0] * mSc), sB0 = invB * (sQkvSc[4 * blk + 0] * mSc);
          const float sA1 = invA * (sQkvSc[4 * blk + 1] * mSc), sB1 = invB * (sQkvSc[4 * blk + 1] * mSc);
          const float sA2 = invA * (sQkvSc[4 * blk + 2] * mSc), sB2 = invB * (sQkvSc[4 * blk + 2] * mSc);
          const float sA3 = invA * (sQkvSc[4 * blk + 3] * mSc), sB3 = invB * (sQkvSc[4 * blk + 3] * mSc);
          const uint32_t sw = (uint32_t)(rl & 7);
          const bool pkQ = (blk == 0) && p.qPk;
          const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
          const bool k8t = (blk == 1) && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
          if (!skipOld) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
              const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
              const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                       : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
              uint16_t e0, e1;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
              e0 &= krMask; e1 &= krMask;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer && !skipOld) {
            if constexpr (EDGE) {
              if (isEdge) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (ar + r < p.n)
                    tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
                }
              } else {
                if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                           :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
            } else {
              if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if constexpr (DYN) {
              if (startNextP && tNxt < p.tiles) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issuePId(tNxt);
              }
            } else if (startNextP && k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
          if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if (k8t) {
            if (!skipOld) {
              barSync(1 + cw);
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + cw);
            }
            const int tkSlot = (TK && (cf_kv8p && p.tkTileSlot)) ? p.tkTileSlot[b0 / 64] : -1000000;
            if (tkSlot >= 0 && p.tkG == 8) {
              const uint32_t sw8 = (uint32_t)(tkSlot & 1) << 4;
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
                b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
                if ((lane & 28) == 0) {
                  uint16_t e0, e1;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0v * 0.125f), "f"(b1v * 0.125f));
                  e0 &= krMask; e1 &= krMask;
                  const uint32_t baseH = (uint32_t)(nb >> 2) * 256u + ((((uint32_t)(nb & 3) << 3) + 2u * q) ^ sw8);
                  *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)wiw * 32u)       = e0;
                  *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)(4 + wiw) * 32u) = e1;
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, sub = tw & 31;
                const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 3), r = ar & 3, kChunk = (tkSlot >> 1) & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + (size_t)r * 2048u + (size_t)kChunk * 512u
                                    + (size_t)(sub >= 16 ? 256 : 0) + (size_t)(tkSlot & 1) * 128u + (size_t)(sub & 15) * 8u;
                *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
              }
              barSync(1 + cw);
            } else if (tkSlot >= 0) {
              const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
              const uint32_t swLo = (((uint32_t)kLo >> 2) & 1u) << 4;
              const uint32_t swHi = (((uint32_t)kHi >> 2) & 1u) << 4;
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
                b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
                if ((lane & 12) == 0) {
                  uint16_t e0, e1;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0v * 0.25f), "f"(b1v * 0.25f));
                  e0 &= krMask; e1 &= krMask;
                  const uint32_t baseH = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 3) + 2u * q;
                  *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kLo * 32u + (baseH ^ swLo)) = e0;
                  *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kHi * 32u + (baseH ^ swHi)) = e1;
                }
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 2), r = ar & 3;
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r + (tkSlot & 3)), "r"(0) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            } else {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                uint16_t e0, e1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
                e0 &= krMask; e1 &= krMask;
                *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (b0 / 64);
                  const int z = (ar >> 2) * p.k8tT + tOut, r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
          }
        } else {
          // blk == 2 (V): v8Direct 1-PRMT 0x5140 + stmatrix.x4.trans; else f16 V fallback
          const bool v8Direct = !EDGE && (cf_v8t && cf_v8only);
          if (v8Direct) {
            const uint8_t kr = p.kvrnd8;
            const float vSc = 0.0625f * ((kr == 0u) ? 1.f : (kr == 1u || kr == 5u ? 1.33f : 1.14f));
            const uint32_t vMask = (kr == 0u) ? 0xffffffffu : (kr == 1u || kr == 5u ? 0xf8f8f8f8u : 0xfcfcfcfcu);
            const uint32_t ysA = su(Ys);
            const int tkSlot = (TK && (cf_kv8p && p.tkTileSlot)) ? p.tkTileSlot[b0 / 64] : -1000000;
            if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                  const int nb = 4 * grp + ii;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                  b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
                  b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
                  if ((lane & 28) == 0) {
                    uint16_t eA, eB;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0v * 0.125f), "f"(b1v * 0.125f));
                    const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                    const int d0 = (ii << 3) + (q << 1);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 8 + 2 * wiw)     = (uint16_t)(pair & 0xffffu);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 8 + 2 * wiw) = (uint16_t)(pair >> 16);
                  }
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 3), r = ar & 3, kChunk = (tkSlot >> 1) & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                    + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4) + (size_t)(tkSlot & 1) * 8u;
                *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
              }
              barSync(1 + cw);
            } else if (tkSlot >= 0) {
              const int kLo = 2 * wiw + (lane >> 4);
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                  const int nb = 4 * grp + ii;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                  b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
                  b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
                  if ((lane & 12) == 0) {
                    uint16_t eA, eB;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0v * 0.25f), "f"(b1v * 0.25f));
                    const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                    const int d0 = (ii << 3) + (q << 1);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 16 + 2 * kLo)     = (uint16_t)(pair & 0xffffu);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 16 + 2 * kLo) = (uint16_t)(pair >> 16);
                  }
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 2), r = ar & 3, kChunk = tkSlot & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                    + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4);
                *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
              }
              barSync(1 + cw);
            } else {
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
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
                             :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (b0 / 64);
                  const int z = (ar >> 2) * p.k8tT + tOut, r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
          } else {
            const float vMult = p.vs;
            const float sA0 = invA * (sQkvSc[8] * vMult),  sB0 = invB * (sQkvSc[8] * vMult);
            const float sA1 = invA * (sQkvSc[9] * vMult),  sB1 = invB * (sQkvSc[9] * vMult);
            const float sA2 = invA * (sQkvSc[10] * vMult), sB2 = invB * (sQkvSc[10] * vMult);
            const float sA3 = invA * (sQkvSc[11] * vMult), sB3 = invB * (sQkvSc[11] * vMult);
            uint32_t e0[16], e1[16];
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
              const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
              e0[nb] = packH((float)acc[4 * nb] * sA,     (float)acc[4 * nb + 1] * sA);
              e1[nb] = packH((float)acc[4 * nb + 2] * sB, (float)acc[4 * nb + 3] * sB);
            }
            stTile128(su(Ys), e0, e1, wiw, lane);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n) {
                      tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         256, ar + r, b0, qkvPol);
                      tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), 320, ar + r, b0, qkvPol);
                    }
                  }
                } else {
                  tma3StoreHint(&p.mo, su(Ys),         256, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                  tma3StoreHint(&p.mo, su(Ys) + 8192u, 320, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                }
              } else {
                tma3StoreHint(&p.mo, su(Ys),         256, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                tma3StoreHint(&p.mo, su(Ys) + 8192u, 320, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
        }
      };
      int32_t abS[4];
      if constexpr (RW == 3) {
        int32_t accS[64];
        wgFence();
        ggChainS8_128(accS, ax8, dwQ); wgCommit();
        if constexpr (SEP_X) {
          if (issuer) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            if (k + 1 < nIter) issueP(k + 1);
          }
          barSync(1 + cw);
        }
        wgWait0();
        epiStoreS8(std::integral_constant<int, 0>{}, accS, false, !SEP_X);
        wgFence();
        ggChainS8_128(accS, ax8, dwK); wgCommit();
        wgWait0();
        epiStoreS8(std::integral_constant<int, 1>{}, accS, false, false);
        wgFence();
        ggChainS8_128(accS, ax8, dwV); wgCommit();
        ggChainS8_8(abS, ax8, dwB); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 2>{}, accS, true, false);
        wgWait0();
      } else {
        int32_t accSA[64], accSB[64];
        wgFence();
        ggChainS8_128(accSA, ax8, dwQ); wgCommit();
        ggChainS8_128(accSB, ax8, dwK); wgCommit();
        if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
          barWait(xFull + cw, (k + 1) & 1);
          loadX();
          barSync(1 + cw);
        }
        wgWait1();
        epiStoreS8(std::integral_constant<int, 0>{}, accSA, false, true);
        wgFence();
        ggChainS8_128(accSA, ax8, dwV); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 1>{}, accSB, false, false);
        wgFence();
        ggChainS8_8(abS, ax8, dwB); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 2>{}, accSA, true, false);
        wgWait0();
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) fenceR4(ax8[j]);
      ggFenceS4(abS);
      {
        const float bSc = sQkvSc[12 + q] * LOG2E;
        const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
        const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
        const int bbB  = bbA + 8;
        if (rowA < p.n) {
          if (bbA < p.n) {
            const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half((float)abS[0] * (invA * bSc));
          }
          if (bbB < p.n) {
            const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half((float)abS[2] * (invB * bSc));
          }
        }
      }
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    uint32_t bA2[4] = {}, bB2[4] = {};
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mi0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), mi1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        uint32_t h0, h1;
        if constexpr (FOLD) {
          h0 = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(p0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0)), fmaf(zs::hi(p0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0))));
          h1 = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(p1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1)), fmaf(zs::hi(p1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1))));
        } else {
          const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmQ + c) : __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
          const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
          h0 = packH(fmaf(fmaf(zs::lo(p0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(zs::hi(p0[nb]), i0, mi0), gm.y, bt.y));
          h1 = packH(fmaf(fmaf(zs::lo(p1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(zs::hi(p1[nb]), i1, mi1), gm.y, bt.y));
        }
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        if constexpr (!K136) {
          if constexpr (SM) {
            const uint4 wv = reinterpret_cast<const uint4*>(sWb)[c >> 1];
            const uint32_t ws[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(ws[h]));
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(ws[h]));
            }
          } else {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const uint32_t w2 = *reinterpret_cast<const uint32_t*>(sWb + h * 128 + c);
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(w2));
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(w2));
            }
          }
        }
      }
    }
#else
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(p0[nb]) - m0, b = zs::hi(p0[nb]) - m0, c = zs::lo(p1[nb]) - m1, d = zs::hi(p1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
      float bA[4] = {}, bB[4] = {};
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
        const uint32_t h0 = packH(fmaf((zs::lo(p0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(p0[nb]) - m0) * i0, gm.y, bt.y));
        const uint32_t h1 = packH(fmaf((zs::lo(p1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(p1[nb]) - m1) * i1, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float2 w = __half22float2(*reinterpret_cast<const __half2*>(sWb + h * 128 + c));
          bA[h] = fmaf(f0.x, w.x, fmaf(f0.y, w.y, bA[h]));
          bB[h] = fmaf(f1.x, w.x, fmaf(f1.y, w.y, bB[h]));
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 1); bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 2);
        bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 1); bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 2);
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    // ---- Phase 2b: col Q, K, V WGMMAs, 3D TMA transposed scatter into col qkvgOut
    constexpr bool HACC_QKV = HACC8 || HACC16;
    float ab[HACC_QKV ? 1 : 4];
    float accB[(!HACC_QKV && RW == 2) ? 64 : 1];
    uint32_t accBH[HACC_QKV ? 32 : 1], abH[HACC_QKV ? 2 : 1];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    if constexpr (HACC_QKV) {
      ggChainRS128h(accAH, af, dwQ); wgCommit();
      if constexpr (K136) { ggChainRS136h(accBH, abH, af, dwK); wgCommit(); }
      else                { ggChainRS128h(accBH, af, dwK); wgCommit(); }
    } else {
      chainRS128(accA, af, dwQ); wgCommit();
      if constexpr (RW == 2) {
        if constexpr (K136) { chainRS136(accB, ab, af, dwK); wgCommit(); }
        else                { chainRS128(accB, af, dwK); wgCommit(); }
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (!K136) {
      // Overlap bias shuffle + global scatter behind Q + K WGMMAs!
      float bA[4], bB[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&bA2[h]));
        const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&bB2[h]));
        float sA = fa2.x + fa2.y, sB = fb2.x + fb2.y;
        sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        bA[h] = sA; bB[h] = sB;
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    auto epiStore = [&](auto blkTag, float (&acc)[64], bool needWait, bool startNextP) {
      constexpr int blk = decltype(blkTag)::value;
      fenceF(acc);
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
      if (needWait) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        const float sc8 = blk ? 4.f : p.q8s;
        const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
        const bool k8t = blk == 1 && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
        if (!skipOld) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
          const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb],     sc8 * acc[4 * nb + 1])),
                                e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = *reinterpret_cast<const uint16_t*>(&e0);
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = *reinterpret_cast<const uint16_t*>(&e1);
        }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer && !skipOld) {
          if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (ar + r < p.n)
                  tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
              }
            } else {
              { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
            }
          } else {
            { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (DYN) {
            if (startNextP && tNxt < p.tiles) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issuePId(tNxt);
            }
          } else if (startNextP && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
        }
        if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (k8t) {   // (claude, K8T / ChatGPT #332: the e4m3 K tile once more as 4 heads x [64 keys][32 B], 2 KB row chunks
                     // ((rg * 4 + h) * T + t) * 4 + r after the V^T region - the PV8T flash loads a 4-row group's K in one 8 KB box)
          if (!skipOld) {
            barSync(1 + cw);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + cw);
          }
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);   // (SW32)
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off) = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            if (cf_kv8p) {
              const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
            } else {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"   // (ChatGPT: one 4D box)
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
        }
        return;
      }
      const float vs = blk == 2 ? p.vs : 1.f;
      auto rndW = [](uint32_t w) -> uint32_t {
        if constexpr (KVRND && !K8 && blk == 1) return kvRndConst<7>(w);   // (#1162: Q8/K_RNE7/V8, compile-time zero-branch)
        else if constexpr (KVRND && !K8 && blk == 2) return kvRndConst<8>(w);
        else if constexpr (KVRND && !K8 && blk == 0) return kvRndConst<8>(w);
        else return w;
      };
      const bool qh = blk == 0 && p.qhs > 0.f;   // (QH: the queries rounded to f16, then times the attention's scale and rounded again - flash90's own arithmetic)
      auto qhw = [&](uint32_t w) -> uint32_t { if (qh) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w)); w = packH(f.x * p.qhs, f.y * p.qhs); } return w; };
      const bool b32k = !K8 && (blk == 1 || blk == 2) && cf_blk32kOn && !(EDGE && isEdge);
      const bool v8Direct = !EDGE && (blk == 2 && cf_v8t && cf_v8only);
      const bool skipOld16 = (b32k && cf_blk32kOnly) || v8Direct;
      if (!skipOld16) {
        if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
          const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u)       = rndW(qhw(packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1])));
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
          }
        } else {
          uint32_t e0[16], e1[16];
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            e0[nb] = rndW(qhw(packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1])));
            e1[nb] = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
          }
          stTile128(su(Ys), e0, e1, wiw, lane);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0) : "memory");
          } else if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (ar + r < p.n) {
                  tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         blk * 128,      ar + r, b0, qkvPol);
                  tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), blk * 128 + 64, ar + r, b0, qkvPol);
                }
              }
            } else {
              if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
          } else {
            if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (DYN) {
            if (startNextP && tNxt < p.tiles) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issuePId(tNxt);
            }
          } else if (startNextP && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
        }
      }
      if (b32k) {
        if (!skipOld16) {
          barSync(1 + cw);
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        const int tkSlot = (TK && p.tkTileSlot) ? p.tkTileSlot[b0 / 64] : -1000000;
        if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0v = vs * acc[4 * nb + 2], b1v = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
            b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
            b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
            if ((lane & 28) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = rndW(packH(a0 * 0.125f, a1 * 0.125f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = rndW(packH(b0v * 0.125f, b1v * 0.125f));
            }
          }
          barSync(1 + cw);
          {
            const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
            const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
            const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
            const size_t rgh = (size_t)((ar & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
            const size_t sub8 = 8u * tDst + 2u * (size_t)(ar & 3) + (size_t)(blk == 2 ? 1 : 0);
            const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
            *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
          }
          barSync(1 + cw);
        } else if (tkSlot >= 0) {
          const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
          const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0v = vs * acc[4 * nb + 2], b1v = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
            b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
            b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
            if ((lane & 12) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = rndW(packH(a0 * 0.25f, a1 * 0.25f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = rndW(packH(b0v * 0.25f, b1v * 0.25f));
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                            "r"(8 * (tkSlot >> 2) + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        } else {
          const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u) = rndW(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1]));
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]));
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((b0) / 64);
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                            "r"(8 * tOut + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          if (p.lmKvDst) { fl90::lm64EmitBlk32K(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, blk == 2 ? 1 : 0, tid & 127); barSync(1 + cw); }
        }
      }
      // (claude / ChatGPT / gemini #411: PV8T column, keys in 0 8 1 9 2 10 .. order matching flash prmt 0x6240.
      //  V8ONLY: packed straight from accumulators via 4 STSM.x4.trans per warp — no Ys f16 fill, no ldmatrix, no second read wait.)
      if (v8Direct) {
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
          uint32_t rg[4];
#pragma unroll
          for (int ii = 0; ii < 4; ++ii) {
            const int nb = 4 * grp + ii;
            uint32_t h0 = packH(vs * acc[4 * nb], vs * acc[4 * nb + 2]), h1 = packH(vs * acc[4 * nb + 1], vs * acc[4 * nb + 3]);
            uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h0) : "r"(h0), "r"(p.v8sc));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h1) : "r"(h1), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e0) : "r"(h0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e1) : "r"(h1));
            rg[ii] = (uint32_t)e0 | ((uint32_t)e1 << 16);
          }
          const uint32_t c = (uint32_t)(32 * grp + lane);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if (cf_kv8p) {
            const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
      } else if (!EDGE && blk == 2 && cf_v8t) {
        uint32_t vr[32];
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int pos = 8 * (4 * j + (lane >> 3)) + (lane & 7);
            const uint32_t cc = (uint32_t)((wiw & 1) * 4 + dg);
            const uint32_t a = ysA + (uint32_t)(wiw >> 1) * 8192u + (uint32_t)pos * 128u + ((cc ^ (uint32_t)(pos & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vr[8 * dg + 4 * j]), "=r"(vr[8 * dg + 4 * j + 1]), "=r"(vr[8 * dg + 4 * j + 2]), "=r"(vr[8 * dg + 4 * j + 3])
                         : "r"(a) : "memory");
          }
        }
        barSync(1 + cw);
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          uint32_t e[8];
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            uint32_t h; uint16_t e16;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(vr[8 * dg + kb]), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
            e[kb] = e16;
          }
          const int c = 32 * wiw + 8 * dg + g;
          const uint32_t swz = (uint32_t)((c >> 1) & 3) << 4;
#pragma unroll
          for (int qq = 0; qq < 4; ++qq)
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(ysA + (uint32_t)c * 64u + ((uint32_t)(16 * qq + 4 * q) ^ swz)), "r"(__byte_perm(e[2 * qq] | (e[2 * qq + 1] << 16), 0u, 0x3120)) : "memory");   // (#411 key order 0 8 1 9 ..: the flash P uses prmt 0x6240; ChatGPT 0x3120 one-input form)
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if (cf_kv8p) {
            const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
      }
    };

    if constexpr (HACC_QKV) {
      auto epiStoreH = [&](auto blkTag, uint32_t (&accH)[32], bool needWait, bool startNextP) {
        constexpr int blk = decltype(blkTag)::value;
        ggFenceR32(accH);
        uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
        if (needWait) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        if constexpr (K8) {
          if (blk == 1 || (Q8 && blk == 0)) {
            const float sc8 = blk ? 4.f : p.q8s;
            const uint32_t scH = packH(sc8, sc8);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
            const bool k8t = blk == 1 && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
            if (!skipOld) {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
                uint32_t h0, h1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer && !skipOld) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n)
                      tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
                  }
                } else {
                  { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
                }
              } else {
                { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              if constexpr (DYN) {
                if (startNextP && tNxt < p.tiles) {
                  asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                  issuePId(tNxt);
                }
              } else if (startNextP && k + 1 < nIter) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issueP(k + 1);
              }
            }
            if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if (k8t) {
              if (!skipOld) {
                barSync(1 + cw);
                if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                barSync(1 + cw);
              }
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                uint32_t h0, h1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
            return;
          }
          // blk == 2 (V in 8a2): v8Direct uses ChatGPT's 1-PRMT 0x5140 shortcut with exact 1/16 scale (0x2c002c00u under v8onlySafe)
          const bool v8Direct = !EDGE && (blk == 2 && cf_v8t && cf_v8only);
          if (v8Direct) {
            const uint32_t ysA = su(Ys);
            constexpr uint32_t vsc = 0x2c002c00u;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
              uint32_t rg[4];
#pragma unroll
              for (int ii = 0; ii < 4; ++ii) {
                const int nb = 4 * grp + ii;
                uint32_t hA, hB; uint16_t eA, eB;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hA) : "r"(accH[2 * nb]),     "r"(vsc));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hB) : "r"(accH[2 * nb + 1]), "r"(vsc));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(hA));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(hB));
                rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u);
              }
              const uint32_t c = (uint32_t)(32 * grp + lane);
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if (cf_kv8p) {
                const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
              } else {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            return;
          }
          // Non-v8Direct in 8a2 (EDGE or !cf_v8t): fall through to half2 stTile128 store (untrimmed)
        }
        if constexpr (!K8 && blk == 0) {
          if (p.q8_16) {
            const float q8s16 = (KVRND ? (p.qhs * 1.1377f) : p.qhs);
            const uint32_t scH = packH(q8s16, q8s16);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = p.qPk && !(EDGE && isEdge);
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
            uint32_t ov0 = 0u, ov1 = 0u;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                       : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
              uint32_t h0, h1; uint16_t e0, e1;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
              ov0 |= (h0 & 0x7c007c00u) + 0x04000400u;
              ov1 |= (h1 & 0x7c007c00u) + 0x04000400u;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
              if constexpr (KVRND) { e0 &= (uint16_t)0xfcfcu; e1 &= (uint16_t)0xfcfcu; }
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
            }
            const bool live0 = (EDGE && isEdge) ? (ar + (rl >> 4) < p.n && b0 + (rl & 15) < p.n) : (b0 + rl < p.n);
            const bool live1 = (EDGE && isEdge) ? (ar + ((rl + 8) >> 4) < p.n && b0 + ((rl + 8) & 15) < p.n) : (b0 + rl + 8 < p.n);
            if ((((live0 ? ov0 : 0u) | (live1 ? ov1 : 0u)) & 0x80008000u) && p.pvOvf)
              atomicExch(p.pvOvf, 1u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n)
                      tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 0, ar + r, b0, qkvPol);
                  }
                } else if (pkQ) {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                               :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                } else {
                  tma3StoreHint(&p.mo8, su(Ys), 0, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                }
              } else {
                if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                                      :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                else tma3StoreHint(&p.mo8, su(Ys), 0, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              if constexpr (DYN) {
                if (startNextP && tNxt < p.tiles) {
                  asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                  issuePId(tNxt);
                }
              } else if (startNextP && k + 1 < nIter) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issueP(k + 1);
              }
            }
            return;
          }
        }
        // !K8 (16a2 HACC16) or K8 EDGE/!v8t fallback for blk == 2
        // (#1170: 1-op scaled truncation for KVRND16: K6 & 0xffc0ffc0 with KSHIFT=21.5 (step 1, a cell centred on K = 0; 7 bits at 21 lost .0025 lDDT at natural 1,400), V8/Q8 & 0xff00ff00 with 1.09039x)
        const bool qh = !K8 && blk == 0 && p.qhs > 0.f;
        const float qhsEff = (!K8 && KVRND) ? (p.qhs * 1.09039f) : p.qhs;
        const uint32_t qhsH = qh ? packH(qhsEff, qhsEff) : 0x3c003c00u;
        const float vsEff = (blk == 2) ? (p.vs * ((!K8 && KVRND) ? 1.09039f : 1.f)) : 1.f;
        const bool vsOn = blk == 2 && vsEff != 1.f;
        const uint32_t vsH = vsOn ? packH(vsEff, vsEff) : 0x3c003c00u;
        auto xformH = [&](uint32_t w) -> uint32_t {
          if constexpr (blk == 0) {
            if (qh) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(qhsH));
            if constexpr (!K8 && KVRND) return w & 0xff00ff00u;
            return w;
          } else if constexpr (blk == 1) {
            if constexpr (!K8 && KVRND) return w & 0xffc0ffc0u;
            else return w;
          } else {
            if (vsOn) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(vsH));
            if constexpr (!K8 && KVRND) return w & 0xff00ff00u;
            else return w;
          }
        };
        const bool b32k = !K8 && (blk == 1 || blk == 2) && cf_blk32kOn && !(EDGE && isEdge);
        const bool skipOld16 = (b32k && cf_blk32kOnly);
        if (!skipOld16) {
          if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
            const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
            const uint32_t sSw = (sRow >> 1) & 3u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 64u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const uint32_t ch = (uint32_t)(2 * (k & 1)) + sHi;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(sRb + (uint32_t)(k >> 1) * 4096u + ((ch ^ sSw) << 4)),
                              "r"(xformH(accH[4 * k + 0])), "r"(xformH(accH[4 * k + 1])),
                              "r"(xformH(accH[4 * k + 2])), "r"(xformH(accH[4 * k + 3])) : "memory");
            }
          } else {
            uint32_t e0[16], e1[16];
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              e0[nb] = xformH(accH[2 * nb]);
              e1[nb] = xformH(accH[2 * nb + 1]);
            }
            stTile128(su(Ys), e0, e1, wiw, lane);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0) : "memory");
            } else if constexpr (EDGE) {
              if (isEdge) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (ar + r < p.n) {
                    tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         blk * 128,      ar + r, b0, qkvPol);
                    tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), blk * 128 + 64, ar + r, b0, qkvPol);
                  }
                }
              } else {
                tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
            } else {
              tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if constexpr (DYN) {
              if (startNextP && tNxt < p.tiles) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issuePId(tNxt);
              }
            } else if (startNextP && k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
        if (b32k) {
          if (!skipOld16) {
            barSync(1 + cw);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + cw);
          }
          const int tkSlot = (TK && p.tkTileSlot) ? p.tkTileSlot[b0 / 64] : -1000000;
          if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vsEff * fa.x, a1 = vsEff * fa.y, b0v = vsEff * fb.x, b1v = vsEff * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
              if ((lane & 28) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
                uint32_t wLo = packH(a0 * 0.125f, a1 * 0.125f);
                uint32_t wHi = packH(b0v * 0.125f, b1v * 0.125f);
                if constexpr (!K8 && KVRND) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = wHi;
              }
            }
            barSync(1 + cw);
            {
              const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
              const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
              const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
              const size_t rgh = (size_t)((ar & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
              const size_t sub8 = 8u * tDst + 2u * (size_t)(ar & 3) + (size_t)(blk == 2 ? 1 : 0);
              const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
              *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
            }
            barSync(1 + cw);
          } else if (tkSlot >= 0) {
            const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
            const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vsEff * fa.x, a1 = vsEff * fa.y, b0v = vsEff * fb.x, b1v = vsEff * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
              if ((lane & 12) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
                uint32_t wLo = packH(a0 * 0.25f, a1 * 0.25f);
                uint32_t wHi = packH(b0v * 0.25f, b1v * 0.25f);
                if constexpr (!K8 && KVRND) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = wHi;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                              "r"(8 * (tkSlot >> 2) + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          } else {
            const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
            const uint32_t sSw = (sRow >> 1) & 3u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 64u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const uint32_t ch = (uint32_t)(2 * (k & 1)) + sHi;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(sRb + (uint32_t)(k >> 1) * 4096u + ((ch ^ sSw) << 4)),
                              "r"(xformH(accH[4 * k + 0])), "r"(xformH(accH[4 * k + 1])),
                              "r"(xformH(accH[4 * k + 2])), "r"(xformH(accH[4 * k + 3])) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((b0) / 64);
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                              "r"(8 * tOut + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            if (p.lmKvDst) { fl90::lm64EmitBlk32K(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, blk == 2 ? 1 : 0, tid & 127); barSync(1 + cw); }
          }
        }
      };

      if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
        barWait(xFull + cw, (k + 1) & 1);
        loadX();
        barSync(1 + cw);
      }
      wgWait1();
      epiStoreH(std::integral_constant<int, 0>{}, accAH, SHARED_P, !SHARED_P);

      wgFence();
      ggChainRS128h(accAH, af, dwV); wgCommit();

      wgWait1();
      if constexpr (K136) {
        asm volatile("" : "+r"(abH[0]), "+r"(abH[1]) :: "memory");
        const float ab0 = __half2float(__low2half(*reinterpret_cast<const __half2*>(&abH[0])));
        const float ab2 = __half2float(__low2half(*reinterpret_cast<const __half2*>(&abH[1])));
        const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
        const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
        const int bbB  = bbA + 8;
        if (rowA < p.n) {
          if (bbA < p.n) {
            const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab0);
          }
          if (bbB < p.n) {
            const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab2);
          }
        }
      }
      epiStoreH(std::integral_constant<int, 1>{}, accBH, !(K8 && Q8), false);

      wgWait0();
      epiStoreH(std::integral_constant<int, 2>{}, accAH, true, false);
    } else if constexpr (RW == 3) {
      wgWait0();
      epiStore(std::integral_constant<int, 0>{}, accA, false, true);

      wgFence();
      chainRS136(accA, ab, af, dwK); wgCommit();
      wgWait0();
      asm volatile("" : "+f"(ab[0]), "+f"(ab[1]), "+f"(ab[2]), "+f"(ab[3]) :: "memory");
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[0]);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[2]);
        }
      }
      epiStore(std::integral_constant<int, 1>{}, accA, !(K8 && Q8), false);

      wgFence();
      chainRS128(accA, af, dwV); wgCommit();
      wgWait0();
      epiStore(std::integral_constant<int, 2>{}, accA, true, false);
    } else {
    if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {                   // (the next tile's x into registers, its buffer then the epilogues')
      barWait(xFull + cw, (k + 1) & 1);
      loadX();
      barSync(1 + cw);
    }
    wgWait1();
    epiStore(std::integral_constant<int, 0>{}, accA, false, true);

    wgFence();
    chainRS128(accA, af, dwV); wgCommit();

    wgWait1();
    if constexpr (K136) {
      asm volatile("" : "+f"(ab[0]), "+f"(ab[1]), "+f"(ab[2]), "+f"(ab[3]) :: "memory");
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[0]);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[2]);
        }
      }
    }
    epiStore(std::integral_constant<int, 1>{}, accB, !(K8 && Q8), false);

    wgWait0();
    epiStore(std::integral_constant<int, 2>{}, accA, true, false);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    if (!pf && !SEP_X && issuer && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (SHARED_P) {
        if constexpr (DYN) issuePId(tNxt); else issueP(k + 1);
      } else {
        if constexpr (DYN) issueXId(tNxt); else issueX(k + 1);
      }
    }
    if constexpr (DYN) tCur = tNxt;
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// Zero-sum LayerNorm fold (c = 0.25): folds gamma and beta into K-major [N][C] half weight rows n0..n0+N-1.
__global__ void foldZeroSumRowsK(const half* __restrict__ src, int ldN, int n0,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst, float kshift, float vshift, int rnd = 0) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(src[(size_t)k * ldN + (size_t)(n0 + n)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  const float sh = n0 + n >= 128 && n0 + n < 256 ? kshift : n0 + n >= 256 && n0 + n < 384 ? vshift : 0.f;
  dst[(size_t)n * C + k] = wRoundH(__float2half_rn(a + delta + sh), sh != 0.f ? min(rnd & 15, 5) : rnd);   // (#1192: a shifted row's step is the shift's: at most t = 5, amax = 0 there)
}
// K shift (level 2): the attention's K channels of a folded q|k|v (rows 128..255) raised by c / 32 a weight, which raises every K
// by c (the folded input sums to 32). Each query's logits move by the one constant q.c, so the softmax is unchanged in exact
// arithmetic; the K operand of the flash's QK product is then positive and in a narrow range (|K| ~ 0.5-0.7 sd), which lowers its
// switching energy, and under the 700 W cap that energy is time. Measured (GH200, 1,400 tokens, R10): trunk -0.73% 8-bit, -0.32%
// 16-bit; top-ranked sample's mean CA pLDDT over seeds 11-14, 8-bit: 1,400 90.04 -> 90.02 (seed range 89.91-90.13), 600 90.56 ->
// 90.53 (90.47-90.71). K leans positive after the shift, it is not guaranteed positive. The mode is the process's precision
// (fp8TriHopper), c = AF3_KSHIFT8 / AF3_KSHIFT16 (0: off; outside 0..16 / 0..32 ignored), and a replay with the half-accumulator plans
// off (PV_HACC_OFF / HOLD) runs unshifted (its own folded rows: the shift is in the key).
// 16-bit K, 1,000-1,408 tokens with the half-accumulator plan: c = 22 (1,400 16a2 trunk: -0.41% GH200 / -0.24% vs K=11 on SXM;
// 12-seed 5-sample all-atom mean pLDDT 86.05 vs K4 86.00; 0 redos across 900..1,408; larger shifts >= 42.67 trigger flash90's
// integer peak range check at flash90.cuh:849-852, leaving ~1.9x headroom). AF3_KSHIFT16 = c everywhere (0..32, 0 honoured), or
// AF3_KSHIFT16_BIG (c, default 22) from AF3_KSHIFT16_BIGN tokens (default 577), per call.
inline float kshiftEnv(const char* name, float unset = 4.f, float cmax = 16.f) {
  const char* e = getenv(name);
  if (!e) return unset;
  const float c = (float)atof(e);
  return std::isfinite(c) && c >= 0.f && c <= cmax ? c : 0.f;
}
inline bool kShiftBigWindow(int n) {     // (#836: the 16-bit K shift is above its small value for this fold's n)
  static const bool set16 = getenv("AF3_KSHIFT16") != nullptr;
  static const int bigN = getenv("AF3_KSHIFT16_BIGN") ? atoi(getenv("AF3_KSHIFT16_BIGN")) : 577;
  return !set16 && lfmath::allowApprox2() && !fp8TriHopper() && n >= bigN && n <= 1408 && !fl90::KSHIFT_SMALL;
}
inline float qkvKShift(int n, bool haccPlan) {
  static const bool set16 = getenv("AF3_KSHIFT16") != nullptr;
  static const float c16 = kshiftEnv("AF3_KSHIFT16", 4.f, 32.f), c8 = kshiftEnv("AF3_KSHIFT8");
  static const bool setBig = getenv("AF3_KSHIFT16_BIG") != nullptr;
  static const float big = kshiftEnv("AF3_KSHIFT16_BIG", 22.f, 32.f);
  static const int bigN = getenv("AF3_KSHIFT16_BIGN") ? atoi(getenv("AF3_KSHIFT16_BIGN")) : 577;
  if (!lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return 0.f;
  if (fp8TriHopper()) return c8 * (1.f / 32.f);
  // (the automatic larger shift only inside the measured window: the half-accumulator plan active and n <= 1,408)
  // (claude #836) ...and only for jobs of standard protein: c = 22 leaves the range guard ~1.9x of room and a ligand's logits use it up - all
  // five ligand complexes of 1,136..1,327 tokens tried ran their first pass AND then the whole trunk again (GH200 16a2, one seed, R10 S5,
  // total 8.7..17.5 s -> 6.0..8.6 s with c = 4, 0 redos; the shift itself is worth ~0.4% of the trunk). fl90::KSHIFT_SMALL, by the driver
  // (#1170, ChatGPT: with 1-AND K7 truncation, c=21 gives identical centered values up to a softmax-cancelling -2 offset with 27% fewer bit toggles)
  const float bigEff = setBig ? big : (kvRnd16On(n) ? 21.5f : 22.f);
  return (set16 ? c16 : (n >= bigN && n <= 1408 && haccPlan && !fl90::KSHIFT_SMALL ? bigEff : c16)) * (1.f / 32.f);
}
// V shift (level 2, fable): the V channels (rows 256..383) raised the same way, so the producers store (V + c) x vScale and the
// flash's larger product, P [V | 1], sees a positive narrow-range B operand too. The softmax weights sum to 1, so the output is
// O / l + c and flash90's half-accumulator write-outs subtract c (PVAcc::packOut, Params::vsub): exact algebra, the numeric
// change is the half accumulators' rounding (16-bit) or e4m3 V^T quantization (8-bit: V8T is stored at 1/16, so c = 3 maps to
// 0.1875 = E4M3 0x24, midpoint of [0.125, 0.25)). Measured (GH200 16a2 1,400): trunk -0.83% alone, -1.35% with K shift; SXM 8a2
// 600..1,400 V=3 vs V=0: -0.22/-0.44/-0.75/-0.50/-0.40% trunk, 0 redos. Returns c in V's own units (the fold takes c / 32);
// zero unless the caller's plan has the half-accumulator consumer (vScale != 1), and in 8-bit automatic c = 3 is further limited
// to the measured V8T window (v8tPlan && 577..1,408) so 16-bit V inside an 8-bit process or gaps stay unshifted.
// c = AF3_VSHIFT16 (default 4) / AF3_VSHIFT8 (explicit override 0..16, 0 honoured; unset defaults to AF3_VSHIFT8_BIG=3 in V8T window).
inline float qkvVShift(float vScalePlan, int n, bool v8tPlan) {
  static const bool set8 = getenv("AF3_VSHIFT8") != nullptr;
  static const float c16 = kshiftEnv("AF3_VSHIFT16", 5.375f), c8 = kshiftEnv("AF3_VSHIFT8", 0.f);
  static const float big8 = kshiftEnv("AF3_VSHIFT8_BIG", 3.f);
  static const int min8 = getenv("AF3_VSHIFT8_MINN") ? atoi(getenv("AF3_VSHIFT8_MINN")) : 577;
  if (!lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || vScalePlan == 1.f) return 0.f;
  // (#857, claude) 16-bit: not above 1,408 tokens either (as the 8-bit c = 3 below). The shift adds c x vScale to every term of the half P x V sums, and on
  // longer rows the last pairformer block's column attention ran out of the half range: Inf in the pair, the trunk thrown away and run again in
  // FP32 (4 of 8 protein-only mixtures of 1,461..1,857 tokens, 2 seeds R10: trunk 72 s for ~20). AF3_VSHIFT16 set: at every length, as before
  static const bool set16 = getenv("AF3_VSHIFT16") != nullptr;
  if (!fp8TriHopper()) return set16 || n <= 1408 ? c16 : 0.f;
  if (set8) return c8;
  return (v8tPlan && n >= min8 && n <= 1408) ? big8 : 0.f;
}
inline const half* foldZeroSumRows(const half* src, int ldN, int n0, int N, const float* g, const float* b, float kshift = 0.f, float vshift = 0.f, bool capMissNull = false) {
  struct Key {
    const half* w; int ldN, n0, N; const float *g, *b; float ks, vs; int rnd;   // (the K and V shifts and the rounding are part of the key)
    bool operator<(const Key& o) const { return std::tie(w, ldN, n0, N, g, b, ks, vs, rnd) < std::tie(o.w, o.ldN, o.n0, o.N, o.g, o.b, o.ks, o.vs, o.rnd); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const int rnd = wRound16(16);
  const Key key{ src, ldN, n0, N, g, b, kshift, vshift, rnd };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (capMissNull && cap != cudaStreamCaptureStatusNone) return nullptr;
  half* d; CK(cudaMalloc(&d, (size_t)N * C * 2));
  packMark();
  if (cap == cudaStreamCaptureStatusNone) foldZeroSumRowsK<<<N, C, 0, STREAM>>>(src, ldN, n0, g, b, d, kshift, vshift, rnd);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSumRowsK<<<N, C, 0, side>>>(src, ldN, n0, g, b, d, kshift, vshift, rnd);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}

inline const half* gtGateFold(const half* Wq, const float* g, const float* b, bool capMissNull) { return foldZeroSumRows(Wq, gin90::NQ, 384, 128, g, b, 0.f, 0.f, capMissNull); }
inline bool willGath8Gin(const half* Wout) {
  static const bool on = !(getenv("AF3_FUSE_GOUT_GIN") && !atoi(getenv("AF3_FUSE_GOUT_GIN"))) &&
                         !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));   // (runGateGin's own switch: off = nobody reads the E4M3 tile)
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  static const bool ggSm = !(getenv("AF3_GG_SMEM") && !atoi(getenv("AF3_GG_SMEM")));
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
  static const bool ggFoldEnv = !(getenv("AF3_GG_FOLD") && !atoi(getenv("AF3_GG_FOLD")));
#else
  constexpr bool ggFoldEnv = false;
#endif
  if (!(on && k8on && q8on && FUSE_GIN.qs > 0.f && ggSm && ggFoldEnv && goutE8On() && !fl90::GATE_OUT.qb)) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  auto wo8 = packGoE8(ptc::kMajor(Wout, C, C, wRound16(16)));
  auto wg8 = packGoE8(foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta));
  return wo8.first != nullptr && wg8.first != nullptr;
}
inline bool o8E4m3On() {
  static const bool on = !(getenv("AF3_O8_E4M3") && !atoi(getenv("AF3_O8_E4M3")));
  return on;
}
inline bool willGath8Gin16() {
  static const bool on = !(getenv("AF3_FUSE_GOUT_GIN") && !atoi(getenv("AF3_FUSE_GOUT_GIN"))) &&
                         !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));
  return on && !fp8TriHopper() && o8E4m3On() && !fl90::GATE_OUT.qb;
}
// (#1230: may goutgGin90K run with CF's literals? AF3_GG_CF=0 off)
inline int ggCf(const ParamsGG& p) {
  static const bool on = !(getenv("AF3_GG_CF") && !atoi(getenv("AF3_GG_CF")));
  if (!on || p.swap || !p.prePair || !p.evenDeal || p.tkTileSlot) return 0;
  if (!p.tt && !p.tto && !p.v8t && !p.v8only && !p.kv8p && !p.k8tOn && !p.blk32kOn && !p.blk32kOnly) return 1;
  return 0;
}
struct GgQkvS8W { const int8_t* wQkv = nullptr; const int8_t* wB = nullptr; const float* dSc = nullptr; };
inline GgQkvS8W ggQkvS8Pack(const half* dQkv, const half* dB) {
  static LF_TLS std::map<std::pair<const half*, const half*>, GgQkvS8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& e : made) if (e.second.wQkv) CK(cudaFreeAsync(const_cast<int8_t*>(e.second.wQkv), STREAM));
      made.clear();
    });
    hooked = true;
  }
  const std::pair<const half*, const half*> key{ dQkv, dB };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  static LF_TLS cudaStream_t side = nullptr;
  cudaStream_t strm = STREAM;
  if (cap != cudaStreamCaptureStatusNone) {
    if (!side) CK(cudaStreamCreate(&side));
    strm = side;
  } else {
    CK(cudaStreamSynchronize(STREAM));
  }
  std::vector<half> hQkv(384 * 128), hB(4 * 128);
  CK(cudaMemcpyAsync(hQkv.data(), dQkv, hQkv.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaMemcpyAsync(hB.data(), dB, hB.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaStreamSynchronize(strm));
  auto quantRowComp = [](const half* srcRow, double st, int8_t* dstPerm) {
    double v[128], dl[128], S = 0.0;
    int t[128];
    for (int k = 0; k < 128; ++k) {
      v[k] = (double)__half2float(srcRow[k]) / st;
      int qv = (int)std::nearbyint(v[k]);
      if (qv < -127) qv = -127;
      if (qv > 127) qv = 127;
      t[k] = qv;
      dl[k] = (double)qv - v[k];
      S += dl[k];
    }
    const double kD = 128.0 / 127.0, kS = 1.0 / 16.0 - 1.0 / 127.0;
    for (int iter = 0; iter < 512; ++iter) {
      const int dir = S > 0.0 ? -1 : 1;
      double best = 0.0;
      int bk = -1;
      for (int k = 0; k < 128; ++k) {
        const int u = t[k] + dir;
        if (u < -127 || u > 127) continue;
        const double d2 = (double)u - v[k];
        const double nS = S - dl[k] + d2;
        const double dJ = kD * (d2 * d2 - dl[k] * dl[k]) + kS * (nS * nS - S * S);
        if (dJ < best) { best = dJ; bk = k; }
      }
      if (bk < 0) break;
      t[bk] += dir;
      const double d2 = (double)t[bk] - v[bk];
      S += d2 - dl[bk];
      dl[bk] = d2;
    }
    for (int k = 0; k < 128; ++k) {
      const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
      dstPerm[k] = (int8_t)t[ch];
    }
  };
  std::vector<uint8_t> packed(384 * 128 + 4 * 128 + 16 * 4, 0);
  int8_t* pQkv = reinterpret_cast<int8_t*>(packed.data());
  int8_t* pB   = pQkv + 384 * 128;
  float*  pSc  = reinterpret_cast<float*>(packed.data() + 384 * 128 + 4 * 128);
  for (int grp = 0; grp < 12; ++grp) {
    double gmx = 0.0;
    for (int r = 0; r < 32; ++r) {
      const half* row = hQkv.data() + (size_t)(grp * 32 + r) * 128;
      for (int k = 0; k < 128; ++k) {
        const double av = std::fabs((double)__half2float(row[k]));
        if (!std::isfinite(av)) return made[key] = GgQkvS8W{};
        if (av > gmx) gmx = av;
      }
    }
    const double st = (gmx > 0.0) ? (gmx / 127.0) : 1.0;
    pSc[grp] = (gmx > 0.0) ? (float)st : 0.f;
    for (int r = 0; r < 32; ++r) {
      const int n = grp * 32 + r;
      if (gmx > 0.0) quantRowComp(hQkv.data() + (size_t)n * 128, st, pQkv + (size_t)n * 128);
    }
  }
  for (int r = 0; r < 4; ++r) {
    double rmx = 0.0;
    const half* row = hB.data() + (size_t)r * 128;
    for (int k = 0; k < 128; ++k) {
      const double av = std::fabs((double)__half2float(row[k]));
      if (!std::isfinite(av)) return made[key] = GgQkvS8W{};
      if (av > rmx) rmx = av;
    }
    const double st = (rmx > 0.0) ? (rmx / 127.0) : 1.0;
    pSc[12 + r] = (rmx > 0.0) ? (float)st : 0.f;
    if (rmx > 0.0) quantRowComp(row, st, pB + (size_t)r * 128);
  }
  uint8_t* dev = nullptr;
  CK(cudaMalloc(&dev, packed.size()));
  CK(cudaMemcpyAsync(dev, packed.data(), packed.size(), cudaMemcpyHostToDevice, strm));
  CK(cudaStreamSynchronize(strm));
  GgQkvS8W out{ reinterpret_cast<const int8_t*>(dev),
                reinterpret_cast<const int8_t*>(dev + 384 * 128),
                reinterpret_cast<const float*>(dev + 384 * 128 + 4 * 128) };
  return made[key] = out;
}

inline bool runGinColOnly8(const float* pair, const float* gmQ, const float* btQ,
                           const half* WqCol, const half* WbCol, half* out, half* bias,
                           int n, int stride, bool swapBias, float qs) {
  fl90::V8T_BUF = nullptr; fl90::V8T_L = 0; fl90::V8T_T = 0; fl90::V8T_ONLY = false; fl90::V8T_BIAST = false;
  fl90::BLK32K_BUF = nullptr; fl90::BLK32K_L = 0; fl90::BLK32K_T = 0; fl90::BLK32K_ONLY = false;
  fl90::LM64_KV_BUF = nullptr; fl90::LM64_KV_L = 0;
  fl90::LM64_BLK32K_BUF = nullptr; fl90::LM64_BLK32K_L = 0;
  fl90::TRI_KEY_FUSED_IRREG = nullptr; fl90::TRI_KEY_FUSED_NIRREG = 0;
  fl90::Q_COMPACT = false; fl90::Q_PACKED = false; fl90::Q8_16_ARMED = false; fl90::BIAST16 = false;
  if (!pair || !gmQ || !btQ || !WqCol || !WbCol || !out || !bias || qs <= 0.f || n < fl90::qkv8MinL()) return false;
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  if (!k8on || !q8on) return false;
  static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  const float vs = fl90::pvHaccVScale(n, 4, 32, true, true);
  if (!(pv8 >= 4 && fl90::v8tWindow(n, pv8) && fl90::kv8pOn(n) && fl90::compactQEnv() > 0 &&
        fl90::v8onlyEnv() && fl90::v8onlySafe(vs) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  const float vShiftC = qkvVShift(vs, n, true);
  const half* wqF = foldZeroSumRows(WqCol, gin90::NQ, 0, 384, gmQ, btQ, qkvKShift(n, vs != 1.f), vShiftC * (1.f / 32.f));
  const half* wbF = foldZeroSumRows(WbCol, 16, 0, 4, gmQ, btQ);
  const GgQkvS8W qs8 = ggQkvS8Pack(wqF, wbF);
  if (!qs8.wQkv || !qs8.wB || !qs8.dSc) return false;
  const int T = (n + 63) / 64;
  const int n4 = fl90::kv8pRows(n);
  const uint64_t RT = (uint64_t)(n4 >> 2) * (uint64_t)T;
  if (fl90::compactQEnv() >= 2) fl90::kv8pRoom(n, T);
  uint8_t* buf = (fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(out) + (size_t)128 * n * n
               : fl90::v8tScratch(0, (size_t)2 * n4 * T * 8192u);
  if (!buf) return false;
  fl90::kv8pPadFill(buf, n, T);
  rowcol8_90::ParamsGC8 p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                    { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                    { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv,
                       { (uint64_t)C, 384, 1 },
                       { (uint64_t)C, (uint64_t)384 * C },
                       { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                      { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                      { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                      { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                      { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  const bool qPk = fl90::qPackedOn(n);
  if (qPk) {
    p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                       { 32, (uint64_t)n, (uint64_t)n, 4 },
                       { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 },
                       { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
  } else {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                       { 128, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 },
                       { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.wbKm = qs8.wB; p.dSc = qs8.dSc; p.bias = bias;
  p.n = n; p.T = T; p.tiles = n * T; p.stride = stride;
  p.q8s = 0.25f * qs; p.qPk = qPk;
  p.kvrnd8 = kvRnd8Mode(n);
  if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
  p.qkvProp = goutL2Prop((goutL2Mask() & 8) ? 2 : 0);
  const bool biasT = fl90::biasTEnv() && !swapBias &&
      ((n >= 769 && (T == 13 || (n >= 961 && (T % 4) != 1))) ||
       fl90::s8New4(n) || fl90::s8Q4(n) || fl90::flS8_400(n) ||
       (fl90::flS8_4x4_600() && n >= 577 && n <= 640));
  p.swap = biasT ? false : !swapBias;
  if (p.swap) CK(cudaMemsetAsync(bias, 0, (size_t)4 * n * stride * 2, STREAM));
  if (fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
      (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
    const int rg4Lm = n4 >> 2;
    uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)4 * (size_t)rg4Lm * 16384u);
    fl90::lm64PadZero(lmBuf, n);
    p.lmKvDst = lmBuf; p.lmRg4 = rg4Lm;
    fl90::LM64_KV_BUF = lmBuf; fl90::LM64_KV_L = n;
  }
  fl90::V8T_BUF = buf; fl90::V8T_L = n; fl90::V8T_T = T;
  fl90::V8T_ONLY = true; fl90::V8T_BIAST = biasT;
  fl90::Q_COMPACT = true; fl90::Q_PACKED = qPk;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool pdl = (trunkPdlMask(true, n) & (1 << 4)) && pdlNow();
  rowcol8_90::launch_ginColOnly90K8(p, p.lmKvDst != nullptr, sms, STREAM, pdl);
  fl90::GATE_OUT.in = true;
  fl90::GATE_OUT.k8 = true;
  fl90::GATE_OUT.q8 = true;
  fl90::GATE_OUT.qh = false;
  fl90::GATE_OUT.vScale = vs;
  fl90::GATE_OUT.vShift = vShiftC;
  fl90::GATE_OUT.Wq = WqCol;
  fl90::GATE_OUT.gamma = gmQ;
  fl90::GATE_OUT.beta = btQ;
  fl90::GATE_OUT.qb = nullptr;
  return true;
}

inline bool runGateGin(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool on = !(getenv("AF3_FUSE_GOUTG_GIN") && !atoi(getenv("AF3_FUSE_GOUTG_GIN")));
  const fl90::GateOut& go = fl90::GATE_OUT;
  fl90::V8T_BUF = nullptr;   // (PV8T: only this call's own V^T reaches the column flash)
  fl90::LM64_KV_BUF = nullptr; fl90::LM64_KV_L = 0;
  fl90::LM64_BLK32K_BUF = nullptr; fl90::LM64_BLK32K_L = 0;
  fl90::TRI_KEY_FUSED_IRREG = nullptr;
  fl90::TRI_KEY_FUSED_NIRREG = 0;
  fl90::Q_COMPACT = false;   // (#342: likewise its own dense Q)
  fl90::Q_PACKED = false;
  fl90::Q8_16_ARMED = false;
  fl90::V8T_ONLY = false;
  fl90::V8T_BIAST = false;
  fl90::BIAST16 = false;
  if (!on || tr || ob || go.qb || q0 != 0 || rows != (size_t)n * n || !FUSE_GIN.out || !FUSE_GIN.bias) return false;
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  const bool k8 = k8on;
  const bool q8 = k8 && q8on && FUSE_GIN.qs > 0.f;
  const int tail = n & 63;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int wavesPlain = (n * ((n + 63) / 64) + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const int wavesEdge  = (n * (n / 64) + (n + 3) / 4 + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  static const int pv8_e = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  // (#721: whole tiles only where the attention behind takes the tiles they allow: the transposed-tile items on, a mode-3 plan)
  static const bool ttOff_e = getenv("AF3_GG_TT") && atoi(getenv("AF3_GG_TT")) == 0;
  const bool whole721 = !ttOff_e && ((k8 && q8 && pv8_e >= 4 && fl90::edgeV8T(n) && fl90::pvHaccPlan(n, 4, 32, true, true).mode == 3) ||
                                     (!k8 && !q8 && fl90::edgeB32(n) && fl90::pvHaccPlan(n, 4, 32, false, false).mode == 3));
  const bool useEdge = (tail >= 1 && tail <= 16 && n >= 64 && wavesEdge < wavesPlain) && !(pv8_e >= 4 && k8 && q8 && fl90::flS8_400(n)) && !whole721;
  static const bool ggSm = !(getenv("AF3_GG_SMEM") && !atoi(getenv("AF3_GG_SMEM")));
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
  static const bool ggFoldEnv = !(getenv("AF3_GG_FOLD") && !atoi(getenv("AF3_GG_FOLD")));
#else
  constexpr bool ggFoldEnv = false;
#endif
  const bool ggFold = ggFoldEnv && ggSm && (!k8 || q8);

  bool goE8 = false;
  const half* wqFoldPtr = nullptr;
  const half* wbFoldPtr = nullptr;
  static const int ggQkv8Env = getenv("AF3_GG_QKV8") ? atoi(getenv("AF3_GG_QKV8")) : 1;
  auto armGgQkv8 = [&](ParamsGG& p) -> bool {
    if (!wqFoldPtr || !wbFoldPtr) return false;
    if (!((ggQkv8Env == 1 && lfmath::allowApprox2() && n >= fl90::qkv8MinL()) || ggQkv8Env >= 2)) return false;
    const GgQkvS8W qs8 = ggQkvS8Pack(wqFoldPtr, wbFoldPtr);
    if (!qs8.wQkv || !qs8.wB || !qs8.dSc) return false;
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv, { (uint64_t)C, 384, 1 },
                         { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.wbKm = reinterpret_cast<const half*>(qs8.wB);
    p.gmQ  = qs8.dSc;
    p.kvrnd8 = kvRnd8Mode(n);
    if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
    return true;
  };
  auto fillBase = [&](ParamsGG& p, int tilesRow, int tiles) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                      { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                      { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const half* woutKm = ptc::kMajor(Wout, C, C, wRound16(16));
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutKm,
                      { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    float vShiftC = 0.f;
    if (ggFold) {
      const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
      static const int pv8V = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
      static const int ttEnvV = getenv("AF3_GG_TT") ? atoi(getenv("AF3_GG_TT")) : -1;
      const bool v8tPlan = !useEdge && ttEnvV != 0 && pv8V >= 4 && fl90::v8tWindow(n, pv8V) && k8 && q8;
      const float vScalePlan = fl90::pvHaccVScale(n, 4, 32, k8, q8);
      vShiftC = qkvVShift(vScalePlan, n, v8tPlan);   // (the folded 384-row path only)
      const half* wqF = foldZeroSumRows(FUSE_GIN.WqCol, gin90::NQ, 0, 384, FUSE_GIN.gmQ, FUSE_GIN.btQ, qkvKShift(n, vScalePlan != 1.f), vShiftC * (1.f / 32.f));
      if (k8 && q8 && goutE8On()) {
        auto wo8 = packGoE8(woutKm);
        auto wg8 = packGoE8(wgF);
        if (wo8.first && wg8.first) {
          p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first,
                            { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first,
                             { (uint64_t)C, 128, 1 }, { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / wg8.second;
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
        }
      }
      if (!goE8) {
        p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgF,
                           { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqF,
                           { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.wbKm = foldZeroSumRows(FUSE_GIN.WbCol, 16, 0, 4, FUSE_GIN.gmQ, FUSE_GIN.btQ);
      wqFoldPtr = wqF;
      wbFoldPtr = p.wbKm;
    } else {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)),
                         { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.WqCol, C, gin90::NQ, wRound16(16)),
                           { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.wbKm = ptc::kMajor(FUSE_GIN.WbCol, C, 16);
    }
    p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                      { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                      { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                         { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.gmG = go.gamma; p.btG = go.beta; p.gmQ = FUSE_GIN.gmQ; p.btQ = FUSE_GIN.btQ;
    p.bias = FUSE_GIN.bias;
    p.n = n; p.tilesRow = tilesRow; p.tiles = tiles; p.stride = FUSE_GIN.stride;
    p.swap = FUSE_GIN.swapBias; p.q8s = q8 ? (0.25f * FUSE_GIN.qs) : 0.f;
    FUSE_GIN.qh = false;
    if (fl90::qhOn() && !k8 && FUSE_GIN.qs > 0.f) { p.qhs = FUSE_GIN.qs; FUSE_GIN.qh = true; }   // (QH: the f16 queries at the caller's scale)
    p.vs = fl90::pvHaccVScale(n, 4, 32, k8, q8);
    FUSE_GIN.vScale = p.vs;
    FUSE_GIN.vShift = vShiftC;
    static const bool prePairOn = !(getenv("AF3_PRE_PAIR") && !atoi(getenv("AF3_PRE_PAIR")));
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.qkvProp = goutL2Prop((goutL2Mask() & 8) ? 2 : 0);
    p.pOutFrac = goutPairOutFrac();
    static const int pf = getenv("AF3_GG_PF") ? atoi(getenv("AF3_GG_PF")) : 1;
    p.pf = pf;
    static const bool ggEven = !getenv("AF3_GG_EVEN") || atoi(getenv("AF3_GG_EVEN"));
    p.evenDeal = ggEven;
    fl90::BLK32K_BUF = nullptr;
    fl90::BLK32K_ONLY = false;
  };

  if (useEdge) {
    ParamsGGE p{};
    const int bodyTilesRow = n / 64, bodyTiles = n * bodyTilesRow, edgeTiles = (n + 3) / 4;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    p.bodyTiles = edgeTiles;   // edge tiles run first (t < edgeTiles) so they never sit in the tail wave
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.moEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                          { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                          { 64, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                             { 128, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
    const unsigned grid3 = (unsigned)std::min((p.tiles + LayGG_<3>::RW - 1) / LayGG_<3>::RW, sms);
    const int waves2E = (p.tiles + LayGG::RW * sms - 1) / (LayGG::RW * sms);
    const int waves3E = (p.tiles + LayGG_<3>::RW * sms - 1) / (LayGG_<3>::RW * sms);
    static const int gg3WgEdgeEnv = getenv("AF3_GG_3WG_EDGE") ? atoi(getenv("AF3_GG_3WG_EDGE")) : 1;
    const bool gg3WgEdge = (gg3WgEdgeEnv >= 2) || (gg3WgEdgeEnv == 1 && waves3E < waves2E);
    static const bool ggDyn522 = !(getenv("AF3_GG_DYN522") && !atoi(getenv("AF3_GG_DYN522")));
    static const bool ggK136Env = !(getenv("AF3_GG_K136") && !atoi(getenv("AF3_GG_K136")));
    const bool ggK136 = ggK136Env && ggFold && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
    static const bool ggHaccEnv = !(getenv("AF3_GG_HACC") && !atoi(getenv("AF3_GG_HACC")));
    const bool ggHacc = ggHaccEnv && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(k8 && p.v8t && !p.v8only);
    const bool useDyn = ggDyn522 && ggFold && (n >= 384) && (p.tiles >= 6 * sms);
    if (useDyn) {
      static LF_TLS uint32_t* ctrRing = nullptr;
      static LF_TLS uint32_t ctrIdx = 0;
      static LF_TLS bool hooked = false;
      if (!hooked) { FORGET_HOOKS.push_back([] { if (ctrRing) { CK(cudaFreeAsync(ctrRing, STREAM)); ctrRing = nullptr; } ctrIdx = 0; }); hooked = true; }
      if (!ctrRing) { CK(cudaMalloc(&ctrRing, 64 * sizeof(uint32_t))); CK(cudaMemsetAsync(ctrRing, 0, 64 * sizeof(uint32_t), STREAM)); }
      p.dynCtr = ctrRing + (ctrIdx++ & 63u);
    }
    if (k8 && q8) {
      if (goE8 && (useDyn || ggFold) && go.out8) {
        p.x8 = 1;
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                              { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C },
                              { 128, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::GATE_OUT.out8 = false;
      }
      if (useDyn) {
        if (goE8 && ggK136 && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,D,E8,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8 && ggK136) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,D,E8,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D,E8>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        }
      } else if (ggFold) {
        if (goE8 && ggK136 && gg3WgEdge && ggHacc) {
          if (armGgQkv8(p)) {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          } else {
            bool cfDone = false;
            if (ggCf(p)) {   // (#1230)
              static LF_TLS bool attrCf = false;
              if (!attrCf) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 1>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG,H,CF>"); attrCf = true; }
              trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 1>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
              cfDone = true;
            }
            if (!cfDone) {
              static LF_TLS bool attr = false;
              if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG,H>"); attr = true; }
              trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
            }
          }
        } else if (goE8 && ggK136 && gg3WgEdge) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,3WG>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 3>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
        } else if (goE8 && ggK136 && ggHacc) {
          if (armGgQkv8(p)) {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          } else {
            static LF_TLS bool attr = false;
            if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136,H>"); attr = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
          }
        } else if (goE8 && ggK136) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,E,S,F,E8,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (goE8) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,E8>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGGE, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
        }
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,E,S>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    } else if (k8) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,0,E>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
    } else {
      if (go.out8) {
        p.x8 = 1;
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                              { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C, (uint64_t)n * C },
                              { 128, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::GATE_OUT.out8 = false;
      }
      const bool kvR = kvRnd16On(n);
      if (ggFold && ggK136 && ggHacc && p.qhs > 0.f && fl90::q8On16(n)) {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                           { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                               { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                               { 128, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.q8_16 = true;
        p.pvOvf = fl90::pvOvfPtr();
        fl90::Q8_16_ARMED = true;
      }
      static const int gg3Wg16EnvE = getenv("AF3_GG_3WG16") ? atoi(getenv("AF3_GG_3WG16")) : 1;
      const bool gg3Edge16 = (gg3Wg16EnvE >= 2) || (gg3Wg16EnvE == 1 && waves2E == 3 && waves3E == 2);
      if (ggFold && ggK136 && ggHacc && gg3Edge16) {
        if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, true, true>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,3WG,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, true, true>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, false, true>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,3WG,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 3, false, true>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        }
      } else if (useDyn && ggK136) {
        if (kvR && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,D,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (useDyn) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F,D>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold && ggK136) {
        if (kvR && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvR) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,E,S,F,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGGE, true, true, false, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (ggFold) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,E,S>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    }
    FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
    return true;
  }

  ParamsGG p{};
  const int tilesRow = (n + 63) / 64;
  fillBase(p, tilesRow, n * tilesRow);
  {   // (claude, PV8T column: AF3_PV8=4 - transposed tiles + e4m3 V^T for the column flash; AF3_GG_TT=1/0 forces the tiles alone)
    static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    static const int ttEnv = getenv("AF3_GG_TT") ? atoi(getenv("AF3_GG_TT")) : -1;
    const bool want8t = pv8 >= 4 && fl90::v8tWindow(n, pv8) && k8 && q8 && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
    const bool wantBlk32k = !k8 && !q8 && fl90::blk32kOn(n) && !fl90::PV_HACC_OFF;
    const bool tt = ttEnv >= 0 ? (ttEnv > 0) : (want8t || wantBlk32k);
    if (tt) {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (k8)
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      // (#333: with the column's 4x4 PV8T flash certain to read it - the runR guard redoes the group if not - the bias is kept in
      // the tile's own order, [h][key][query], coalesced; else the swap flips back to the stock [h][query][key])
      const int qt = (n + 63) / 64;
      const bool biasT = want8t && fl90::biasTEnv() && !FUSE_GIN.swapBias && ((n >= 769 && (qt == 13 || (n >= 961 && (qt % 4) != 1))) || fl90::s8New4(n) || fl90::s8Q4(n) || fl90::flS8_400(n) || (fl90::flS8_4x4_600() && n >= 577 && n <= 640)) && fl90::v8onlySafe(p.vs);
      p.tt = true;
      static const bool tto = !(getenv("AF3_GG_TTO") && !atoi(getenv("AF3_GG_TTO")));
      p.tto = tto;
      if (want8t) {
        const int T = (n + 63) / 64;
        const bool kv8p = fl90::kv8pOn(n);
        const bool k8t = kv8p || fl90::k8tOn(n);
        // (#342: only the e4m3 Q is left in the qkvg rows under KV8P + V^T-only - write it dense, 128 B a pair)
        const bool cq = fl90::compactQEnv() > 0 && kv8p && fl90::v8onlyEnv() && fl90::v8onlySafe(p.vs) && n >= 256;
        const int n4 = kv8p ? fl90::kv8pRows(n) : n;      // (#722: the packed boxes are counted over whole groups of four rows)
        if (kv8p && cq && fl90::compactQEnv() >= 2) fl90::kv8pRoom(n, T);
        uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)128 * n * n
                     : fl90::v8tScratch(0, (size_t)(1 + (int)k8t) * n4 * T * 8192u);   // (V^T, plus K8T when AF3_K8T=1 or AF3_KV8P=1)
        if (buf) {
          if (kv8p) {
            const uint64_t RT = (uint64_t)(n4 >> 2) * (uint64_t)T;
            fl90::kv8pPadFill(buf, n, T);
            p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                                { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                                { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            p.kv8p = true;
            if (!useEdge && fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
                (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
              const int rg4Lm = n4 >> 2;
              uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)4 * (size_t)rg4Lm * 16384u);
              fl90::lm64PadZero(lmBuf, n);
              p.lmKvDst = lmBuf; p.lmRg4 = rg4Lm;
              fl90::LM64_KV_BUF = lmBuf; fl90::LM64_KV_L = n;
            }
          } else {
            p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)n }, { 64, (uint64_t)T * 8192 },
                                { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
            if (k8t)
              p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf + (size_t)n * T * 8192u, { 32, 64, (uint64_t)4 * T, (uint64_t)n }, { 32, 2048, (uint64_t)8192 * T },
                                  { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          const __half2 sc = __float2half2_rn(0.0625f / p.vs);
          p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
          p.v8t = true;
          p.k8tT = T; p.k8tOn = k8t;
          fl90::V8T_BUF = buf; fl90::V8T_L = n; fl90::V8T_T = T;
          p.v8only = fl90::v8onlyEnv() && fl90::v8onlySafe(p.vs);
          fl90::V8T_ONLY = p.v8only;
          if (cq && p.v8only) {
            p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                               { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            fl90::Q_COMPACT = true;
            if (fl90::qPackedOn(n) && !useEdge) {   // (fable #664b)
              p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                                 { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
              p.qPk = true; fl90::Q_PACKED = true;
            }
          }
        }
      } else if (wantBlk32k) {
        const int T = (n + 63) / 64;
        // (#342, 16-bit: only the f16 Q is left in the qkvg rows under Blk32K-only - write it dense, 256 B a pair)
        const bool cq = fl90::compactQEnv() >= 3 && fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD && n >= 256;
        uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)256 * n * n
                     : fl90::v8tScratch(0, (size_t)n * (size_t)T * 32768u);
        if (buf) {
          p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, buf,
                              { 32, 64, (uint64_t)8 * T, (uint64_t)n },
                              { 64, 4096, (uint64_t)32768 * T },
                              { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.blk32kOn = true;
          p.blk32kOnly = fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD;
          fl90::BLK32K_BUF = buf; fl90::BLK32K_L = n; fl90::BLK32K_T = T; fl90::BLK32K_ONLY = p.blk32kOnly;
          if (!useEdge && fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
              (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && n >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
            const int n4b = (n + 3) & ~3;
            uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)n4b * 32768u);
            fl90::lm64Blk32kPadZero(lmBuf, n);
            p.lmKvDst = lmBuf; p.lmRg4 = T;
            fl90::LM64_BLK32K_BUF = lmBuf; fl90::LM64_BLK32K_L = n;
          }
          if (cq && p.blk32kOnly) {
            if (ggFold && fl90::q16PackedOn(n)) {
              p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                                { 64, (uint64_t)n * 64, (uint64_t)n * n * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
              p.qPk = true; fl90::Q_PACKED = true;
            } else {
              p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                                { 256, (uint64_t)n * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            }
            fl90::Q_COMPACT = true;
          }
        }
      }
      // (fable, #333 for 16-bit: the Blk32K column's transposed tiles scatter the stock bias 2 B at a time, 2.8 KB apart - 8% of
      // this kernel at 1,400; kept in the tile's own order when the 16-bit BT flash is certain to read it. ChatGPT: only when
      // the caller's swapBias is false - with true the stock flip below already is the tile's order)
      const bool biasT16 = !want8t && wantBlk32k && p.blk32kOn && ttEnv < 0 && !FUSE_GIN.swapBias && fl90::biasT16Takes(n, 4);
      if (!(biasT && p.v8t) && !biasT16) p.swap = !p.swap;   // (#333 only with the V^T armed; the stock TT flip otherwise)
      fl90::V8T_BIAST = biasT && p.v8t;
      fl90::BIAST16 = biasT16;
    }
  }
  const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
  const unsigned grid3 = (unsigned)std::min((p.tiles + LayGG_<3>::RW - 1) / LayGG_<3>::RW, sms);
  static const int gg3WgEnv = getenv("AF3_GG_3WG") ? atoi(getenv("AF3_GG_3WG")) : 1;
  static const int gg3MinL = getenv("AF3_GG_3WG_MINL") ? atoi(getenv("AF3_GG_3WG_MINL")) : 193;
  static const bool ggK136Env = !(getenv("AF3_GG_K136") && !atoi(getenv("AF3_GG_K136")));
  const bool ggK136 = ggK136Env && ggFold && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
  static const bool ggHaccEnv = !(getenv("AF3_GG_HACC") && !atoi(getenv("AF3_GG_HACC")));
  const bool ggHacc = ggHaccEnv && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(k8 && p.v8t && !p.v8only);
  if (k8 && q8) {
    if (ggFold) {
      if (goE8 && go.out8) {
        p.x8 = 1;
        if (p.tt) {
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                            { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                            { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        fl90::GATE_OUT.out8 = false;
      }
      if (goE8 && ggK136 && ggHacc && (gg3WgEnv >= 2 || (gg3WgEnv == 1 && n >= gg3MinL))) {      // (claude #938: 512 before, same bytes)
        if (armGgQkv8(p)) {
          if (p.tt && p.kv8p && p.v8t && p.v8only && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == n) {
            const auto& pl = fl90::TRI_KEY_PLAN;
            const int n4 = fl90::kv8pRows(n), rg4 = n4 >> 2;
            const uint64_t RT_dst = (uint64_t)rg4 * (uint64_t)pl.tM;
            const uint64_t RT_irr = (uint64_t)rg4 * (uint64_t)pl.nIrreg;
            uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)4 * (size_t)RT_dst * 16384u);
            uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)4 * (size_t)RT_irr * 16384u);
            if (bufDst && irrBuf) {
              fl90::kv8pPadFill(bufDst, n, pl.tM);
              p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 128, 32 * RT_irr, 4 }, { 512, 16384 * RT_irr },
                                  { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 512, 8 * RT_irr, 4 }, { 2048, 16384 * RT_irr },
                                  { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.mtkK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, bufDst, { 128, 32 * RT_dst, 4 }, { 512, 16384 * RT_dst },
                                  { 128, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.k8tT = pl.nIrreg;
              p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = rg4; p.tkG = pl.kg;
              fl90::V8T_BUF = bufDst; fl90::V8T_L = n; fl90::V8T_T = pl.tM;
              fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
            }
          }
          if (p.tkTileSlot) {      // (#1229: level 3, the fused merged-key store)
            static LF_TLS bool attrTk = false;
            if (!attrTk) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,Q8,H,TK>"); attrTk = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
          } else {
            static LF_TLS bool attrQ = false;
            if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,Q8,H>"); attrQ = true; }
            trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, true, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
          }
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, false, true>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3, false, true>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
        }
      } else if (goE8 && ggK136 && (gg3WgEnv >= 2 || (gg3WgEnv == 1 && n >= 768))) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3>), (size_t)LayGG_<3>::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,3WG>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 3>), dim3(grid3), dim3(LayGG_<3>::NTHR), (size_t)LayGG_<3>::K136_SMEM, p);
      } else if (goE8 && ggK136 && ggHacc) {
        if (armGgQkv8(p)) {
          static LF_TLS bool attrQ = false;
          if (!attrQ) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,Q8,H>"); attrQ = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, false, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true, 2, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      } else if (goE8 && ggK136) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true, true>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<1,1,S,F,E8,K136>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
      } else if (goE8) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F,E8>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), (goutgGin90K<true, true, ParamsGG, true, true, false, true>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      }
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, true, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  } else if (k8) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,0>"); attr = true; }
    trunkPdlLaunchMask<4>(trunkPdlMask(true, n), goutgGin90K<true, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
  } else {
    if (go.out8) {
      p.x8 = 1;
      if (p.tt) {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      } else {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                          { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      fl90::GATE_OUT.out8 = false;
    }
    if (ggFold && ggK136) {
      if (p.tt && p.blk32kOn && p.blk32kOnly && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == n) {
        const auto& pl = fl90::TRI_KEY_PLAN;
        const int n4 = (n + 3) & ~3;
        uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)n4 * (size_t)pl.tM * 32768u);
        uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)n4 * (size_t)pl.nIrreg * 32768u);
        if (bufDst && irrBuf) {
          p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, irrBuf,
                              { 32, 64, (uint64_t)(8 * pl.nIrreg), (uint64_t)n },
                              { 64, 4096, (uint64_t)(32768 * pl.nIrreg) },
                              { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.mtkK = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bufDst,
                              { 32, 64, (uint64_t)(8 * pl.tM), (uint64_t)n },
                              { 64, 4096, (uint64_t)(32768 * pl.tM) },
                              { 32, 16, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = n4 >> 2; p.tkG = pl.kg;
          fl90::BLK32K_BUF = bufDst; fl90::BLK32K_L = n; fl90::BLK32K_T = pl.tM;
          fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
        }
      }
      if (ggHacc && p.qhs > 0.f && fl90::q8On16(n)) {
        if (p.qPk) {
          p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                             { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
        } else if (fl90::Q_COMPACT) {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                             { 128, (uint64_t)n * 128 }, { 128, p.tt ? 64u : 1u, p.tt ? 1u : 64u }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 128, p.tt ? 64u : 1u, p.tt ? 1u : 64u }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        p.q8_16 = true;
        p.pvOvf = fl90::pvOvfPtr();
        fl90::Q8_16_ARMED = true;
      }
      static const int gg3Wg16Env = getenv("AF3_GG_3WG16") ? atoi(getenv("AF3_GG_3WG16")) : 0;   // (SXM 8-fold ABBA BAAB: 2-WG beats 3-WG at 1200 -8.0/-3.0 trk and 1400 -13.0/-11.9 trk; 200 edge gate at :2309 preserved)
      auto goGgK136 = [&](auto qpkTag, auto tkTag) {
        constexpr bool QPK = decltype(qpkTag)::value, TK = decltype(tkTag)::value;
        if (kvRnd16On(n) && ggHacc && (gg3Wg16Env >= 2 || (gg3Wg16Env == 1 && n >= 1152))) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 3, true, true, QPK, TK>), (size_t)LayGG3F16::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,3WG,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 3, true, true, QPK, TK>), dim3(grid3), dim3(LayGG3F16::NTHR), (size_t)LayGG3F16::K136_SMEM, p);
        } else if (kvRnd16On(n) && ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, true, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,KV,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, true, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (kvRnd16On(n)) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, false, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,KV>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, true, false, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else if (ggHacc) {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, true, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136,H>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, true, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        } else {
          static LF_TLS bool attr = false;
          if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, false, QPK, TK>), (size_t)LayGG::K136_SMEM, "gout90::goutgGin90K<0,0,S,F,K136>"); attr = true; }
          trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, true, 2, false, false, QPK, TK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::K136_SMEM, p);
        }
      };
      if (p.tkTileSlot) {      // (#1229: level 3, the fused merged-key store)
        if (p.qPk) goGgK136(std::true_type{}, std::true_type{});
        else       goGgK136(std::false_type{}, std::true_type{});
      } else if (p.qPk) goGgK136(std::true_type{}, std::false_type{});
      else       goGgK136(std::false_type{}, std::false_type{});
    } else if (ggFold) {
      auto goGgFold = [&](auto qpkTag) {
        constexpr bool QPK = decltype(qpkTag)::value;
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, false, false, 2, false, false, QPK>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S,F>"); attr = true; }
        trunkPdlLaunchMask<4>(trunkPdlMask(false, n), (goutgGin90K<false, false, ParamsGG, true, true, false, false, false, 2, false, false, QPK>), dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      };
      if (p.qPk) goGgFold(std::true_type{});
      else       goGgFold(std::false_type{});
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0>"); attr = true; }
      trunkPdlLaunchMask<4>(trunkPdlMask(false, n), goutgGin90K<false, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  }
  FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
  return true;
}
