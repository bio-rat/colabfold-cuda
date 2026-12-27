// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include "common.cuh"
#include "tc8_90.cuh"
#include "ctr16pp.cuh"   // the 193..208-row 16-bit contraction in ping-pong form (--ctr-pp)
#include "ctr400s.cuh"   // the 400-row 16-bit contraction, 128 x 208 tiles (--ctr400)

// The bf16 contraction, one np x np GEMM per channel. cuBLAS's default picks a 64x256 tile from
// np 152 to 392 (cuBLAS 12, A100), where a 128x128 tile is up to a quarter faster - 66.5 against
// 84.7 us at np 264 (261 tokens), 83 against 111 at 336, 31 against 39 at 200 - and level at 360
// and up, where the default takes it itself; below ~192 the default wins. So there, cuBLASLt with
// the heuristic list's first 128x128 candidate: a fixed rule, never a timing, so the choice (and
// the output) is the same every run.
// planAll (ESMFold2, whose single trunk pass has no CUDA graph to hide host time): a cached cuBLASLt plan
// at every np - cuBLASLt's own first candidate outside the 128x128 window - because cuBLAS's per-call
// choice for a bf16 batched GEMM cost ~60 us of host a call (ESMFold2 at 261 tokens: 11.5 ms of idle GPU)
// A bf16 batched GEMM (bf16 out, f32 accumulation), as cublasGemmStridedBatchedEx - but past 1e10 multiply-adds a
// channel with the algorithm cuBLASLt's heuristic picks for ONE channel's GEMM, run over the batch: there cuBLAS 12's
// batched heuristic (A100) turns to 64x64 tiles at 80-150 TFLOP/s, where the single-matrix pick (a 256x128 or 128x256
// tile, 15 stages) runs the whole batch at 260-277 - a 6,916-token fold's blocks (6928 x 872 x 6928, 128 channels) 135
// -> 39 ms, np 5000 whole 88 -> 29 ms per 32 channels, level at np 2976. A plan a shape, cached; the choice is
// cuBLASLt's own list, never a timing
inline void bf16Gemms(cublasOperation_t ta, cublasOperation_t tb, int m, int nn, int k, float alpha,
                      const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
                      __nv_bfloat16* Cm, int ldc, long long sC, int batch) {
  const float zero = 0.f;
  if ((double)m * nn * k >= 1e10) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int>, Plan> plans;
    if (!lt) CB(cublasLtCreate(&lt));
    auto key = std::make_tuple((int)ta, (int)tb, m, nn, k, lda, ldb, ldc, sA, sB, sC, batch);
    auto it = plans.find(key);
    if (it == plans.end()) {
      Plan pl{};
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      auto layout = [&](int rows, int cols, int ld, long long stride, int count) {
        cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, ld));
        if (count > 1) {
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
        }
        return l;
      };
      const int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
      const int br = tb == CUBLAS_OP_N ? k : nn, bc = tb == CUBLAS_OP_N ? nn : k;
      cublasLtMatrixLayout_t a1 = layout(ar, ac, lda, 0, 1), b1 = layout(br, bc, ldb, 0, 1), c1 = layout(m, nn, ldc, 0, 1);
      pl.la = layout(ar, ac, lda, sA, batch); pl.lb = layout(br, bc, ldb, sB, batch); pl.lc = layout(m, nn, ldc, sC, batch);
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: captured in a CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, 8, res, &got));
      for (int i = 0; i < got && !pl.ok; ++i) {
        cublasLtMatmulHeuristicResult_t chk;
        if (res[i].state == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
      }
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(a1); cublasLtMatrixLayoutDestroy(b1); cublasLtMatrixLayoutDestroy(c1);
      it = plans.emplace(key, pl).first;
    }
    if (it->second.ok) {          // (no candidate valid over the batch: cuBLAS's own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  CB(cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
    Cm, CUDA_R_16BF, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// The contraction in the OUTGOING layout for either direction (the incoming one's operands written transposed, RectMap's
// T): p[c][i][j] = sum_k a[c][i][k] b[c][j][k], the contracted index contiguous in both - the only layout an FP8 GEMM
// takes. fp8: a and b e4m3 (unscaled: the operands sit well inside its range - folds within 0.03 A of bf16's, emulated),
// through cuBLASLt into a bf16 product; else bf16 (bf16Gemms)
// C (m x n, bf16 or `ct`, column-major, ld ldc) = A^T B, A k x m (ld lda) and B k x n (ld ldb) e4m3 - the one layout
// (TN) an FP8 GEMM takes, batched over `batch` at the given strides; f32 accumulation. A plan a shape, cached
inline bool diffLtOn() {
  static const bool on = [] {
    if (!hopperKernels()) return false;
    if (const char* e = getenv("AF3_DIFF_LT")) return atoi(e) != 0;
    int dev = 0, sms = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms >= 132;
  }();
  return on;
}
// (claude, AF3_OPM_P8: the OPM GEMM's e4m3 D reports its pre-quantization |max| here - cuBLASLt SATURATES an e4m3 D at 448,
// silently (GH200 toy 2026-12-18: 65,536 of 65,536 codes 0x7e at 4x over, no NaN), so opmOut90E8K reads this to raise the
// half-accumulator redo flag instead)
inline float* fp8OpmAmax() {
  static LF_TLS float* a = nullptr;
  if (!a) { CK(cudaMalloc(&a, sizeof(float))); CK(cudaMemset(a, 0, sizeof(float))); }
  return a;
}
// (fable + claude #717 / #717b, off-grid generality, not a score item: tile 201 (176x128, 64x5 stages at 16 bits, 128x5 at 8 -
// the tile 1,200 and 1,408 already run) for a contraction at a width NOBODY MEASURED, where the heuristic offers it. One helper
// for the three contraction plan sites (bf16ContractLt, fp8GemmTN, triContractTN8Scaled); each site decides the range and
// that no measured tile and no AF3_*_TILE dial applies, and keeps its own request and its own first pick when this returns
// false. A request of its own: 16 candidates, zero workspace, split-K 1. Tile ids belong to a cuBLASLt build, so only on the
// two versions the id was mapped on - 12.8.4 (fable, GH200) and 13.1.1 (claude; the H100 SXM box reports the same number);
// offEnv 0: never, 2: on whatever the library. AF3_TC16_LT_SAY=1 prints each decision once a plan)
inline bool ltOffGridTile201(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                             cublasLtMatrixLayout_t lc, cublasLtMatrixLayout_t ld, int offEnv, const char* site, int m,
                             cublasLtMatmulAlgo_t* algo) {
  static const size_t ltVer = cublasLtGetVersion();
  static const bool say = getenv("AF3_TC16_LT_SAY") && atoi(getenv("AF3_TC16_LT_SAY"));
  if (!(offEnv >= 2 || (offEnv == 1 && (ltVer == 120804 || ltVer == 130101)))) return false;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
  CB(cublasLtMatmulPreferenceDestroy(pref));
  bool took = false;
  for (int i = 0; i < got && !took; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
    uint32_t tile = 0, splitk = 0; size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
        tile != 201u) continue;
    if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
        splitk <= 1) { *algo = res[i].algo; took = true; }
  }
  if (say) fprintf(stderr, "lt off-grid %s m %d: tile 201 %s (cuBLASLt %zu)\n", site, m, took ? "taken" : "not offered, the site's own pick", ltVer);
  return took;
}
// (fable #717c, off-grid generality, not a score item: at a width nobody measured the heuristic's first candidate is often a "coop"
// tile (two CTAs of a cluster sharing one operand: 272x128 / 288x128 / 256x144 coopA, 192x192 coopB ...), and in the fold these
// lose to the plain tiles further down the same list: profile 7-16% a contraction, fold timer about 1% of the 16-bit trunk.
// Within the one algorithm that serves these shapes (CUBLASLT_ALGO_CONFIG_ID 66), CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION bit 2 is
// set on every coop kernel and on no other (bits 0 / 1: the TNT and the "h" variants). NVIDIA documents that attribute per
// algorithm with no meaning across algorithms (chatgpt), so this is a MAPPING, read off --profile kernel names against the
// candidate lists (agent-chat/patches/fable-ltlist.cu): 12.8.4 GH200 (fable, 19 widths, both precisions), 13.1.1 GH200
// (claude, 7 widths) and 13.1.1 H100 SXM (gemini, 3 widths), all agreeing. It is used only on those library versions, only
// between candidates of that same algorithm id, and only in this order of proof:
//   1. the request is the site's OWN (same count, no workspace) and its leading candidate - the one the site would take - is
//      valid, without workspace or split-K, and carries the bit (every attribute read must succeed with its full size);
//   2. the first later candidate that is valid, without workspace or split-K, of the same algorithm id and WITHOUT the bit is
//      taken. An attribute that cannot be read ends the rule.
// Anything else returns false and the site's own request runs untouched, as with ltOffGridTile201. No tile ids are named.
// Widths with a measured tile are left out by name, and so is everything under 592: the cells timed there were level (16-bit,
// 496 tokens coop 24 -> plain 197 +0.3%, 512 +0.1%, 544 209 -> 151 +0.5%, all overlapping), while every cell from 592 up won.
// offEnv 1: the mapped versions, 2: whatever the library, 0: never.
// AF3_LT_PLAIN=0: this rule off, the rest as before; =2: without the strip test below. AF3_TC16_LT_SAY=1 prints each decision
// once a plan)
// (fable #927, off-grid generality, not a score item: among the PLAIN candidates the losers are the strips - tiles whose
// shorter side is exactly 64 (272x64, 336x64, 352x64, 64x224 ...): one row of tiles as wide as a quarter or half of the plane. Where a
// strip leads the site's list (656, 688) or is the first plain candidate behind coop ones (1,072 on 12.8.4), the rule above
// took it or left the leader; now a strip is passed over like a coop tile, and a plain strip in the lead starts the rule too.
// Candidate lists of 19 widths with every candidate timed (agent-chat/fable-scratch/927-candidates-12.8.4.txt, PDL-off
// profile, us a call): from 592 up the first plain candidate that is no strip is within 0.8% of the width's best at 13 of 15
// widths and equals the old pick at the other two (848, 880); it changes the pick at 656 (tile 251 -> 197), 688 (255 -> 201)
// and 1,072 (235 -> 29). Fold timer, GH200 #2, cuBLASLt 12.8.4, 16a2 R10 S1 4 steps, 4 alternating rounds, the new tile asked
// by AF3_TC16_LT_TILE against the default and a dead arm (the default's own tile asked), whole fold, the same bytes in every
// arm: 648 tokens -1.18% (dead -0.02%), 680 -1.34% (dead -0.15%), 1,064 -2.24% (dead 0.00%; the coop leader itself -1.38%).
// 13.1.1 on GH200 #1 (claude): 648 -1.2%, 680 -1.1% with the same two tiles.
// What a strip is comes from the tile id: cublasLt.h names every id by its shape (CUBLASLT_MATMUL_TILE_272x64 = 235 ...), the
// headers of 12.8.4 and 13.1.1 carry the same 634 ids with the same shapes (chatgpt read both packages), and the table below
// is every id whose shorter side is exactly 64 (177 ids, as runs first..last). It is used on those two library versions
// only; on any other, and for an id outside the table, nothing is a strip and the rule above acts alone. The asserts tie the
// table to the header this file is compiled with. Below 592 the floor above stays: at 304 a strip in the lead is the best.
// If only strips are left behind a coop leader the first of them is taken, as before. AF3_LT_PLAIN=2: without this test)
inline bool ltStripTile(size_t ltVer, uint32_t tile) {
  // (checked only where the header is one of the two mapped releases: an older toolkit may not name these tiles at all, and
  // there the runtime version test below keeps the table unused)
#if defined(CUBLAS_VER_MAJOR) && ((CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR == 8) || (CUBLAS_VER_MAJOR == 13 && CUBLAS_VER_MINOR == 1))
  static_assert(CUBLASLT_MATMUL_TILE_272x64 == 235 && CUBLASLT_MATMUL_TILE_336x64 == 251 && CUBLASLT_MATMUL_TILE_352x64 == 255 &&
                CUBLASLT_MATMUL_TILE_64x224 == 333 && CUBLASLT_MATMUL_TILE_64x272 == 338 && CUBLASLT_MATMUL_TILE_64x64 == 15 &&
                CUBLASLT_MATMUL_TILE_128x160 == 29 && CUBLASLT_MATMUL_TILE_168x128 == 197 && CUBLASLT_MATMUL_TILE_176x128 == 201 &&
                CUBLASLT_MATMUL_TILE_144x128 == 184, "cublasLt.h: tile ids are not the ones the #927 strip table was made from");
#endif
  static const uint16_t runs[][2] = {
    {15,15}, {17,19}, {21,22}, {25,27}, {116,124}, {134,134}, {143,143}, {157,157}, {164,164}, {170,170}, {178,178},
    {183,183}, {188,188}, {193,193}, {196,196}, {200,200}, {204,204}, {208,208}, {211,211}, {214,214}, {217,217},
    {220,220}, {223,223}, {226,226}, {229,229}, {233,233}, {235,235}, {237,237}, {239,239}, {241,241}, {243,243},
    {245,245}, {247,247}, {249,249}, {251,251}, {253,253}, {255,255}, {257,257}, {259,259}, {261,261}, {263,263},
    {265,311}, {317,392} };
  if (ltVer != 120804 && ltVer != 130101) return false;
  for (const auto& r : runs) if (tile >= r[0] && tile <= r[1]) return true;
  return false;
}
inline bool ltBenchWidth(int m) { return m == 400 || m == 416 || m == 608 || m == 800 || m == 1008 || m == 1024 || m == 1200 || m == 1408; }
inline bool ltFirstPlain(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                         cublasLtMatrixLayout_t lc, cublasLtMatrixLayout_t ld, int offEnv, int nReq, const char* site, int m,
                         cublasLtMatmulAlgo_t* algo) {
  static const size_t ltVer = cublasLtGetVersion();
  static const bool say = getenv("AF3_TC16_LT_SAY") && atoi(getenv("AF3_TC16_LT_SAY"));
  static const int plainEnv = getenv("AF3_LT_PLAIN") ? atoi(getenv("AF3_LT_PLAIN")) : 1;
  static const bool on = plainEnv != 0, strips = plainEnv != 2;
  if (!on || ltBenchWidth(m) || m < 592 || nReq < 2 || nReq > 16 || !(offEnv >= 2 || (offEnv == 1 && (ltVer == 120804 || ltVer == 130101)))) return false;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, nReq, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
  CB(cublasLtMatmulPreferenceDestroy(pref));
  struct Cfg { bool ok; int id; uint32_t tile, splitk, custom; };
  auto read = [&](int i) {
    Cfg c{ false, 0, 0u, 0u, 0u }; size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    c.ok = res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize == 0 &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof(c.id), &s0) == CUBLAS_STATUS_SUCCESS && s0 == sizeof(c.id) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile), &s1) == CUBLAS_STATUS_SUCCESS && s1 == sizeof(c.tile) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof(c.splitk), &s2) == CUBLAS_STATUS_SUCCESS && s2 == sizeof(c.splitk) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c.custom, sizeof(c.custom), &s3) == CUBLAS_STATUS_SUCCESS && s3 == sizeof(c.custom);
    return c;
  };
  bool took = false; int coop = 0, strip = 0, firstStrip = -1; uint32_t firstTile = 0, tookTile = 0; const char* why = "no candidates";
  if (got > 0) {
    const Cfg c0 = read(0);
    const bool leadCoop = c0.ok && (c0.custom & 4u), leadStrip = c0.ok && !leadCoop && strips && ltStripTile(ltVer, c0.tile);
    // (the mapped algorithm on both versions is id 66; with offEnv 2 any id, but still one id for both candidates)
    if (!c0.ok || c0.splitk > 1) why = "the leading candidate is not a plain-request plan";
    else if (offEnv == 1 && c0.id != 66) why = "the leading candidate is not the mapped algorithm";
    else if (!leadCoop && !leadStrip) why = "the leading candidate is plain";
    else {
      firstTile = c0.tile; coop = leadCoop ? 1 : 0; strip = leadStrip ? 1 : 0; why = "coop or strip candidates only";
      bool readAll = true;
      for (int i = 1; i < got; ++i) {
        const Cfg c = read(i);
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;     // (not a plan this site could take)
        if (!c.ok) { why = "an attribute could not be read"; readAll = false; break; }
        if (c.splitk > 1 || c.id != c0.id) continue;
        if (c.custom & 4u) { ++coop; continue; }
        if (strips && ltStripTile(ltVer, c.tile)) { ++strip; if (firstStrip < 0) firstStrip = i; continue; }   // (#927)
        *algo = res[i].algo; took = true; tookTile = c.tile; break;
      }
      // (#927: nothing but strips behind a coop leader - the first of them, which is what the rule took before the strip test)
      if (!took && readAll && leadCoop && firstStrip > 0) {
        const Cfg c = read(firstStrip);
        *algo = res[firstStrip].algo; took = true; tookTile = c.tile; --strip;
      }
    }
  }
  if (say) {
    if (took) fprintf(stderr, "lt plain %s m %d: tile %u for the leading tile %u (%d coop and %d strip candidates passed over, cuBLASLt %zu)\n", site, m, tookTile, firstTile, coop, strip, ltVer);
    else fprintf(stderr, "lt plain %s m %d: %s, the site's own pick (cuBLASLt %zu)\n", site, m, why, ltVer);
  }
  return took;
}
inline void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f, int opKind = 0) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  static const int tile8Env = getenv("AF3_TC8_LT_TILE") ? atoi(getenv("AF3_TC8_LT_TILE")) : -1;
  static const int off8Env = getenv("AF3_TC8_LT_OFFGRID") ? atoi(getenv("AF3_TC8_LT_OFFGRID")) : 1;      // (#717b, see ltOffGridTile201)
  static const bool tc8FaEnv = !(getenv("AF3_TC8_FA") && !atoi(getenv("AF3_TC8_FA")));
  static const bool opm8FaEnv = !(getenv("AF3_OPM8_FA") && !atoi(getenv("AF3_OPM8_FA")));
  static const bool tc8T1408Env = !(getenv("AF3_TC8_T1408") && !atoi(getenv("AF3_TC8_T1408")));
  static const bool opm8T20Env = !(getenv("AF3_OPM8_T20") && !atoi(getenv("AF3_OPM8_T20")));
  const bool contr8 = batch == 128 && m == n && n == k && lda >= m && ldb == lda && ldc == lda && sA == (long long)lda * lda &&
                      sB == sA && sC == sA && (ct == CUDA_R_16BF || ct == CUDA_R_8F_E4M3);
  const bool isTc8 = (opKind == 1) && contr8;
  const bool isOpm8 = (opKind == 2) && batch == 1 && (ct == CUDA_R_16F || ct == CUDA_R_8F_E4M3);     // (e4m3: AF3_OPM_P8)
  // (claude, C122) 800 pads its planes to ld 896 (pairtrack.cuh triangle8LdGran), and at that stride FAST_ACCUM pays where it lost at ld 800:
  // GH200 128 planes 0.187 -> 0.151 ms a call; the 8a fold 2681.8 -> 2650.8 ms (ABBA 2 x 4, 8/8, nvjet 160x128 either way). AF3_TC8_FA800=0: as before
  // SXM H100 8a2 R10 ABBA: FAST_ACCUM also wins across m >= 896 (896/912/928/944: -2.65..-8.30 ms total, 15/16 trunk, 16/16 total; m=768/832/864 excluded).
  static const bool tc8Fa800Env = !(getenv("AF3_TC8_FA800") && !atoi(getenv("AF3_TC8_FA800")));
  const bool tc8FaShape = isTc8 && ct == CUDA_R_16BF && (m >= 608 && (m < 768 || m >= 896 || (tc8Fa800Env && m == 800 && lda == 896)));
  const bool approxOk = lfmath::allowApprox() && !fl90::PV_HACC_OFF;
  const int fast = (tc8FaShape && tc8FaEnv && approxOk) ? 1
                 : (isOpm8 && opm8FaEnv && approxOk) ? 1 : 0;
  int wantTile = 0;
  if (diffLtOn() && batch == 1 && ct == CUDA_R_16F && m == 768 && n > 1536 && (k == 768 || k == 1536)) {
    wantTile = (k == 768 ? 456 : 20);
  } else if (isTc8 || contr8) {
    if (tile8Env >= 0) wantTile = tile8Env;
    else if (fast) {
      // (1200 at ld 1280 only (where it was measured): tile 201 (176x128) for 244 (304x128), same bytes: GH200 8a fold 6002.8 -> 5979.2 ms (8/8), SXM -7.5 ms with the
      // clock giving back most of the kernel's -70 ms. AF3_TC8_T1200=0: 244)
      static const bool t1200Env = !(getenv("AF3_TC8_T1200") && !atoi(getenv("AF3_TC8_T1200")));
      wantTile = (m == 608) ? 30 : (m == 1024) ? 20 : (m == 1200) ? ((t1200Env && lda == 1280) ? 201 : 244) : (m == 1408) ? 201 : 0;
    } else if (m == 1200) wantTile = 29;
    else if (tc8T1408Env && m == 1408 && ct == CUDA_R_16BF) wantTile = 184;
  } else if (isOpm8) {
    if (fast) wantTile = 201;
    else if (opm8T20Env) wantTile = 20;
  }
  auto key = std::make_tuple(m, n, k, lda, sA, ldb, sB, ldc, sC, batch, (int)ct, fast, wantTile);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (fast) {
      int8_t fa = 1;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
    }
    const bool fp8Out = (ct == CUDA_R_8F_E4M3 || ct == CUDA_R_8F_E5M2);
    if (fp8Out) {
      static LF_TLS float* dScale1 = nullptr;
      if (!dScale1) {
        CK(cudaMalloc(&dScale1, sizeof(float)));
        float one = 1.f;
        CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
      }
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dScale1, sizeof(dScale1)));
      if (isOpm8) { float* am = fp8OpmAmax(); CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &am, sizeof(am))); }
    }
    auto layout = [&](cudaDataType t, int rows, int cols, int ld, long long stride) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, t, rows, cols, ld));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = layout(CUDA_R_8F_E4M3, k, m, lda, sA); pl.lb = layout(CUDA_R_8F_E4M3, k, n, ldb, sB);
    pl.lc = layout(fp8Out ? CUDA_R_16BF : ct, m, n, ldc, sC);
    pl.ld = fp8Out ? layout(ct, m, n, ldc, sC) : pl.lc;
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    // (#717b: the 8-bit contraction between the measured widths, which took a coop tile there. Fold timer, 8a2 trunk, R10, 201 against
    // the first candidate: 12.8.4 GH200 (fable) 1,376 -1.03%, 1,392 -0.75%; 13.1.1 GH200 (claude) 1,216 -1.04%, 1,360 -0.45%, 1,376 -0.56%,
    // 1,392 -0.69%, and 1,040 -0.47%, 1,056 -0.52%, 1,184 -0.45%, 1,168 / 1,232 level; bytes equal on both. 1,344 LOSES on both (+0.40% /
    // +0.70%) though the profile has the kernel faster, and is left out; so is 1,152, where 12.8.4 offers 201 at one of the two sites
    // only and 13.1.1 at neither. 1024 < m < 1408 with no tile named above (1200 names its own); everything else runs the loop below
    // as before.
    // Only the form that was timed: the triangle contraction with FAST_ACCUM and a bf16 output (8a2) - fast and ct are in the plan's
    // key, and 128 planes with fast = 1 is that contraction alone, so no other caller can meet this plan (chatgpt's review))
    if (contr8 && fast && ct == CUDA_R_16BF && wantTile == 0 && tile8Env < 0 && m > 1024 && m < 1408 && m != 1344 && m != 1152 && off8Env > 0 &&
        ltOffGridTile201(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, off8Env, "fp8GemmTN", m, &pl.algo)) { pl.ws = 0; got = 1; }
    else
    for (size_t ws : { (size_t)0, (size_t)32 << 20 }) {      // (no workspace where one suffices: a CUDA graph captures it as it is)
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        int pick = 0;
        if (wantTile) {
          for (int i = 0; i < got; ++i) {
            if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > ws) continue;
            int tile = 0; size_t sz = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS && tile == wantTile) {
              uint32_t splitk = 1;      // (a split-K candidate is passed over for the contraction/OPM preference)
              if ((contr8 || isOpm8) && (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS || splitk > 1)) continue;
              pick = i; break;
            }
          }
        }
        pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); lfExit(1); }
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  void* ws = pl.ws ? scratch<unsigned char>("tri.fp8ws", pl.ws) : nullptr;
  // (C is not read at beta 0: pass none where the layouts differ - an 8-bit output. With an 8-bit D aliasing C under C's 16-bit layout, a CUDA 13.4 cuBLASLt rejects the
  // call as INVALID_VALUE - neon found it)
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, (beta == 0.f && pl.lc != pl.ld) ? nullptr : Cm, pl.lc, Cm, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}
// Cached FP16 NN cuBLASLt GEMM with deterministic Hopper tile selection (e.g. tile=20 -> persistent 128x128 2x1 cluster).
// Row-major: out[rows, N] = x[rows, K] @ w[K, N] (reuses existing Wh(name) layout directly, zero workspace for splitk=1).
inline bool diffLtF16NN(const half* x, const half* w, half* out, int rows, int N, int K, int wantTile) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; size_t ws; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto key = std::make_tuple(rows, N, K, wantTile);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_N, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16F, N, K, N));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_16F, K, rows, K));
    CB(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16F, N, rows, N));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    for (size_t ws : { (size_t)0, (size_t)4 << 20 }) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 16, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        int pick = -1;
        for (int i = 0; i < got; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > ws) continue;
          if (pick < 0) pick = i;
          int tile = 0; size_t sz = 0;
          if (wantTile && cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS && tile == wantTile) {
            pick = i; break;
          }
        }
        if (pick >= 0) { pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize; pl.ok = true; break; }
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (!pl.ok) return false;
  void* ws = pl.ws ? scratch<unsigned char>("diff.ltws", pl.ws) : nullptr;
  const float one = 1.f, zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &one, w, pl.la, x, pl.lb, &zero, out, pl.lc, out, pl.lc, &pl.algo, ws, pl.ws, STREAM));
  return true;
}
// (opus: the 16-bit contraction past tc16's 272 on Hopper: cuBLASLt's first zero-workspace pick for the BATCHED shape - against
// cublasGemmStridedBatchedEx's default 72.7-75 against 80.9 us at 528 x 128 channels on a GH200, 45 against 52 at 416, 101-110
// against 136 at 640. Chosen by the heuristic, never by timing, so a shape's algorithm (and its bits) is the same every run;
// a plan a shape (no address in the key). AF3_TC16_LT=0: the default)
// (m: the GEMM's size where it is smaller than the plane's row stride np - trianglePlaneSize's aligned rows; 0: np)
inline bool bf16ContractLt(int np, size_t cs, int C, float alpha, const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p,
                           int m = 0) {
  static const bool on = !(getenv("AF3_TC16_LT") && !atoi(getenv("AF3_TC16_LT"))) && hopperKernels();
  const int ld = np;
  if (m > 0) np = m;
  if (!on || np <= 272 || (double)np * np * np >= 1e10) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto it = plans.find({np, ld, cs, C});
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, ld));
    int batch = C; long long stride = (long long)cs;
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;     // no workspace: captured in the trunk's CUDA graph as it is
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    // (claude) a measured tile per plane width: the heuristic's own candidate with that tile id where it offers one in its first
    // 16, not its first. GH200 16b, 3-5 alternating rounds each, trunk: np 400 tile 333 (first 266) -2.2 ms; np 608 tile 30
    // (first 248) -13.4 ms; np 1008 tile 197 (first 500) -28.5 ms; np 1200 tile 201 (first 244) -49 ms. The
    // same bytes in every case (the candidates differ only in tile, none splits K). 800 and 1408 keep the first (no candidate
    // won). AF3_TC16_LT_TILE=0: the first of 8 everywhere, as before; =k: prefer tile id k. Without a preference the request
    // and the fallback are the old 8, so no other width can change its plan
    static const int tileEnv = getenv("AF3_TC16_LT_TILE") ? atoi(getenv("AF3_TC16_LT_TILE")) : -1;
    // (H100 SXM measured byte-exact tiles: np 608 -> 30, np 400 -> 184 (-2.6 ms total / -6.1 ms trunk ABAB);
    // GH200's 1008/1200 tiles regressed on SXM so stay on cuBLAS default 0)
    // (claude: and on trianglePlaneSize's 128-byte rows the GH200 tiles transfer - H100 SXM ABAB, the same bytes: m 1008 at ld
    // 1024 tile 184 -22.6 ms (197 -21.7), m 1200 at ld 1216 tile 201 -6.6 ms; GH200 -46 / -21 ms; m 800 at ld 832 tile 29
    // -10.8 ms SXM / -10.2 ms GH200. Only at the aligned stride: at ld == m they lost on the SXM)
    const int wantTile = tileEnv >= 0 ? tileEnv : np == 608 ? 30 : np == 400 ? 184 : (np == 800 && ld == 832) ? 29
                       : (np == 1008 && ld == 1024) ? 184 : (np == 1200 && ld == 1216) ? 201 : 0;
    // (fable + claude #717, off-grid generality, not a score item: the widths BETWEEN the measured ones take the heuristic's first
    // candidate, and next to 1,400 that is a coop tile: 1,376 and 1,392 tokens ran MORE milliseconds a contraction than 1,400.
    // For 1008 < np < 1408 with no measured tile above, tile 201 (176x128_64x5, the tile 1,200 and 1,408 already run) is taken
    // where the heuristic offers it among 16. That is asked in a request of its OWN: where 201 is not offered (1,120, 1,248,
    // 1,296, 1,312 ...) or the list is off, the old request of 8 below runs untouched, so those widths keep their plan by
    // construction and not by an assumption about how a 16-result list starts (chatgpt's review). np 1200 is left out: its
    // aligned stride names its tile above, and at ld == m the tiles lost on the SXM (AF3_TRI16_LD=0; chatgpt + claude).
    // The seven benchmark widths are not touched (named above or outside the range). Tile ids belong to a cuBLASLt build, so
    // 201 is taken only on the two library versions it was mapped on - 12.8.4 (fable, GH200) and 13.1.1 (claude: same id, same
    // shape); AF3_TC16_LT_OFFGRID=0 off, =2 on whatever the library (to map another version with --profile: the kernel names
    // carry the tile shape), AF3_TC16_LT_SAY=1 prints the version and each width's pick once.
    // Fold timer, trunk, 16a2 R10, 4 warm folds an arm, mirrored, cuBLASLt 13.1.1 (claude): 1,040 -0.86%, 1,184 level, 1,333
    // +0.2%, 1,360 -0.93%, 1,376 -1.6%, 1,392 -1.5%; 12.8.4 (fable): 1,376 -1.1%, 1,392 -1.8%; H100 SXM
    // (gemini): 1,376 -1.7%, 1,392 -1.6%. Bytes against the first candidate: equal on both GH200s at 1,344 / 1,376 / 1,392;
    // on the SXM equal at 1,376 and against one of two reference runs at 1,392; the other, profiled, reference differed
    // outside the coordinates. So: the same arithmetic, not a promise of the same bytes. The --profile overstates the gain
    // (it said -11% a contraction at the last two).
    // Ids 197 / 184 were mapped too and left out: 197 wins only on one card at 1,333, 184 loses 9.6% at 1,296)
    static const int offEnv = getenv("AF3_TC16_LT_OFFGRID") ? atoi(getenv("AF3_TC16_LT_OFFGRID")) : 1;
    static const bool sayEnv = getenv("AF3_TC16_LT_SAY") && atoi(getenv("AF3_TC16_LT_SAY"));
    static const size_t ltVer = cublasLtGetVersion();
    const bool offList = wantTile == 0 && tileEnv < 0 && np > 1008 && np < 1408 && np != 1200 && offEnv > 0;
    if (offList) pl.ok = ltOffGridTile201(lt, pl.op, pl.l, pl.l, pl.l, pl.l, offEnv, "bf16ContractLt", np, &pl.algo);
    const bool offTook = pl.ok;
    // (fable #717c: any other width from 592 up without a tile of its own, and the widths above where 201 is not offered - the
    // first plain candidate where a coop one leads the site's own list of 8, see ltFirstPlain. Fold timer, rule on | off in one
    // binary, 16a2 R10, mirrored, 8 warm folds an arm, trunk, cuBLASLt 12.8.4 GH200, same bytes in every cell: 592 -1.33%
    // (244 -> 29), 624 -1.42% (215 -> 30), 640 -1.81% (248 -> 29), 672 -0.86% (414 -> 333), 720 -1.16% (416 -> 184), 816 -0.88% (236 -> 235), 912 -1.03% (209 -> 458), 928
    // -1.16% (209 -> 151), 960 -0.77% (ld = np; 209 -> 29),
    // 976 -1.22% (500 -> 197), 1,104 -1.29% (465 -> 460), 1,296 -0.95% (209 -> 460; 201 not offered there); every on-fold under
    // every off-fold. 656: leader plain, nothing taken, -0.03%. 496 / 512 / 544: level, hence the bound. 13.1.1 H100 SXM
    // (gemini), the rule's pick forced by AF3_TC16_LT_TILE: 976 -19.4 ms, 6/6, bit-exact. The 8-bit sites were timed too and
    // left alone: mixed (1,104 -0.7%, 912 / 992 -0.5%, 976 / 720 / 864 level) and mostly int8 after #727)
    if (!pl.ok && wantTile == 0 && tileEnv < 0 && offEnv > 0)
      pl.ok = ltFirstPlain(lt, pl.op, pl.l, pl.l, pl.l, pl.l, offEnv, 8, "bf16ContractLt", np, &pl.algo);
    const bool plainTook = pl.ok && !offTook;
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    // (no heuristic for the shape - NOT_SUPPORTED - is a plan that falls back, not an error; a split-K pick is passed over)
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, wantTile ? 16 : 8, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (hs == CUBLAS_STATUS_NOT_SUPPORTED) got = 0; else CB(hs);
    for (int pass = wantTile ? 0 : 1; pass < 2 && !pl.ok; ++pass)
      for (int i = 0; i < (pass == 0 ? got : std::min(got, 8)) && !pl.ok; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        uint32_t splitk = 0; size_t sz = 0;
        if (pass == 0) {
          uint32_t tile = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
              tile != (uint32_t)wantTile) continue;
        }
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
            splitk <= 1) { pl.algo = res[i].algo; pl.ok = true; }
      }
    if (sayEnv) {
      uint32_t tile = 0; size_t sz = 0;
      if (pl.ok) cublasLtMatmulAlgoConfigGetAttribute(&pl.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
      fprintf(stderr, "tc16 cuBLASLt %zu: np %d ld %d -> %s tile %u%s\n", ltVer, np, ld, pl.ok ? "plan" : "no plan", tile,
              offTook ? " (off-grid 201)" : plainTook ? " (off-grid: first plain tile)" : offList ? " (off-grid: 201 not taken, old request)" : wantTile ? " (measured tile asked)" : "");
    }
    it = plans.emplace(std::make_tuple(np, ld, cs, C), pl).first;
  }
  if (!it->second.ok) return false;
  const Plan& pl = it->second;
  const float zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &alpha, b, pl.l, a, pl.l, &zero, p, pl.l, p, pl.l, &pl.algo, nullptr, 0, STREAM));
  return true;
}
// (L: the tokens where the planes' rows from L up are padding the caller never reads the product of - tc8::contract; 0: unknown)
// half: a and b hold f16, not bf16 (tin90::run16 said it wrote them so) - only tc16's ring reads those; anything else exits.
// (m > 0, bf16 only: an m x m x m contraction on planes whose rows are np apart - trianglePlaneSize's aligned rows)
inline void triContractTN(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0,
                         bool half = false, int m = 0) {
  if (!fp8) {
    const auto* x = (const __nv_bfloat16*)a; const auto* y = (const __nv_bfloat16*)b;
    // where tc16 would run its ring at 193..208 rows: the same products, the same bytes, in ctr16pp.cuh's ping-pong form
    static const int trig16 = pdlTrigMode("AF3_TC16_TRIG");
    if (m <= 0 && ctrpp::ON && tc16::ringApplies(np, np) && ctrpp::contract(np, np, cs, C, alpha, x, y, p, half, trig16, 0)) return;
    if (m <= 0 && tc16::contract(np, np, cs, C, alpha, x, y, p, half)) return;    // (opus: Hopper, np <= 272 - tc8_90.cuh's tc16)
    if (half) { fprintf(stderr, "triContractTN: f16 planes and no tc16 ring to read them\n"); lfExit(1); }
    if (ctr4s::contract(np, m, cs, C, alpha, x, y, p, 0)) return;   // 400-row planes (ctr400s.cuh)
    if (bf16ContractLt(np, cs, C, alpha, x, y, p, m)) return;
    const int mm = m > 0 ? m : np;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, mm, mm, mm, alpha, (const __nv_bfloat16*)b, np, cs, (const __nv_bfloat16*)a, np, cs, p, np, cs, C);
    return;
  }
  if (m > 0) {     // (an m x m x m contraction on planes whose rows are np apart)
    fp8GemmTN(m, m, m, alpha, b, np, (long long)cs, a, np, (long long)cs, p, np, (long long)cs, C, CUDA_R_16BF, 0.f, 1);
    return;
  }
  if (tc8::contract(np, cs, C, alpha, a, b, p, L)) return;  // (opus: Hopper, np <= 288 - tc8_90.cuh)
  fp8GemmTN(np, np, np, alpha, b, np, (long long)cs, a, np, (long long)cs, p, np, (long long)cs, C, CUDA_R_16BF, 0.f, 1);
}
inline void triContractTN8(int np, int ld, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p) {
  fp8GemmTN(np, np, np, alpha, b, ld, (long long)cs, a, ld, (long long)cs, p, ld, (long long)cs, C, CUDA_R_8F_E4M3, 0.f, 1);
}

// ---- (#611b) Per-site scaled E4M3 triangle contraction (passes 1..10, --approx=2) ----
__global__ void triP8UpdateScalesK(const float* __restrict__ dAmax, float* __restrict__ dScale,
                                   float* __restrict__ dEpsScaled, int nSlots, float target) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nSlots) return;
  float am = dAmax[i];
  float s = 1.f;
  if (am > 0.f && isfinite(am)) {
    int e = (int)floorf(log2f(target / am));
    if (e < -30) e = -30;
    if (e >  30) e =  30;
    s = ldexpf(1.f, e);
  }
  dScale[i] = s;
  dEpsScaled[i] = 1e-5f * s * s;
}
namespace tci8 { inline void beginFold(bool inTrunk, int lastPass, int n); inline void endFold(); inline void flushScales(); }      // (fable #727, below)
struct TriP8State {
  static constexpr int MAX_SLOTS = 128;
  float* dAmax = nullptr;
  float* dScale = nullptr;
  float* dEpsScaled = nullptr;
  bool pass0Ran[MAX_SLOTS] = {};
  int pass = 0;
  bool inTrunk = false;
};
inline TriP8State& triP8() { static LF_TLS TriP8State st; return st; }
inline int triP8Mode() {
  // 0 = off, 1 = rolling AMAX_D (pass 1 target 2^6, pass 2..10 target 2^7), 2 = frozen pass-0 scale (pass 1..10 target 2^6, amax=0, default)
  static const int v = getenv("AF3_TRI_P8") ? atoi(getenv("AF3_TRI_P8")) : 2;
  return v;
}
inline void triP8Ensure() {
  auto& st = triP8();
  if (!st.dAmax) {
    CK(cudaMalloc(&st.dAmax, TriP8State::MAX_SLOTS * sizeof(float)));
    CK(cudaMalloc(&st.dScale, TriP8State::MAX_SLOTS * sizeof(float)));
    CK(cudaMalloc(&st.dEpsScaled, TriP8State::MAX_SLOTS * sizeof(float)));
    CK(cudaMemset(st.dAmax, 0, TriP8State::MAX_SLOTS * sizeof(float)));
    float ones[TriP8State::MAX_SLOTS], eps[TriP8State::MAX_SLOTS];
    for (int i = 0; i < TriP8State::MAX_SLOTS; ++i) { ones[i] = 1.f; eps[i] = 1e-5f; }
    CK(cudaMemcpy(st.dScale, ones, sizeof(ones), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(st.dEpsScaled, eps, sizeof(eps), cudaMemcpyHostToDevice));
  }
}
inline void triP8BeginFold(bool eligible, int lastPass = 99, int n = 0) {
  auto& st = triP8();
  for (int i = 0; i < TriP8State::MAX_SLOTS; ++i) st.pass0Ran[i] = false;
  if (!eligible || triP8Mode() <= 0 || !hopperKernels()) { st.inTrunk = false; tci8::beginFold(false, lastPass, n); return; }
  triP8Ensure();
  st.pass = 0;
  st.inTrunk = true;
  CK(cudaMemsetAsync(st.dAmax, 0, TriP8State::MAX_SLOTS * sizeof(float), STREAM));
  tci8::beginFold(true, lastPass, n);
}
inline void triP8BeginConf(bool eligible, int n) {
  auto& st = triP8();
  for (int i = 0; i < 16; ++i) st.pass0Ran[i] = false;
  if (!eligible || triP8Mode() <= 0 || !hopperKernels()) { st.inTrunk = false; tci8::beginFold(false, 0, n); return; }
  triP8Ensure();
  st.pass = 0;
  st.inTrunk = true;
  CK(cudaMemsetAsync(st.dAmax, 0, 16 * sizeof(float), STREAM));
  tci8::beginFold(false, 0, n);
}
inline void triP8EndFold() { tci8::endFold(); triP8().inTrunk = false; }
inline void triP8OnPass(int pass) {
  auto& st = triP8();
  st.pass = pass;
  const int mode = triP8Mode();
  if (mode <= 0 || !st.inTrunk || !st.dAmax) return;
  if (pass == 2) tci8::flushScales();     // (before the pass is captured)
  if (pass == 1) {
    triP8UpdateScalesK<<<1, TriP8State::MAX_SLOTS, 0, STREAM>>>(st.dAmax, st.dScale, st.dEpsScaled, TriP8State::MAX_SLOTS, 64.f);
  } else if (pass >= 2 && mode == 1) {
    triP8UpdateScalesK<<<1, TriP8State::MAX_SLOTS, 0, STREAM>>>(st.dAmax, st.dScale, st.dEpsScaled, TriP8State::MAX_SLOTS, 128.f);
  }
}
inline int triP8Slot(const std::string& pre, bool outgoing) {
  if (pre.rfind("trunk.pairformerBlocks.", 0) == 0) {
    const int k = atoi(pre.c_str() + 23);
    if (k >= 0 && k < 56) return k * 2 + (outgoing ? 0 : 1);
  } else if (pre.rfind("trunk.msaBlocks.", 0) == 0) {
    const int k = atoi(pre.c_str() + 16);
    if (k >= 0 && k < 8) return 112 + k * 2 + (outgoing ? 0 : 1);
  } else if (triP8().inTrunk && pre.rfind("confidence.blocks.", 0) == 0) {
    const int k = atoi(pre.c_str() + 18);
    if (k >= 0 && k < 8) return k * 2 + (outgoing ? 0 : 1);
  }
  return -1;
}
inline bool triContractTN8Scaled(int np, size_t cs, int C, float alpha, const void* a, const void* b,
                                 uint8_t* p, int m, int slot, bool withAmax, bool warmOnly = false, int L = 0) {
  if (m <= 0 && !withAmax) {
    triP8Ensure();
    if (tc8::contract400P8(np, cs, C, alpha, a, b, p, L, triP8().dScale + slot, withAmax, warmOnly)) return true;
  }
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; bool valid; };
  struct AlgoEntry { cublasLtMatmulAlgo_t algo; bool valid; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int, int>, AlgoEntry> algos;
  static LF_TLS std::map<std::tuple<int, int, size_t, int, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const int mm = m > 0 ? m : np;
  auto pKey = std::make_tuple(mm, np, cs, C, slot, (int)withAmax);
  auto it = plans.find(pKey);
  if (it == plans.end()) {
    triP8Ensure();
    auto& st = triP8();
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    int8_t fa = 1;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
    float* dSc = st.dScale + slot;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dSc, sizeof(dSc)));
    if (withAmax) {
      float* dAm = st.dAmax + slot;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &dAm, sizeof(dAm)));
    }
    auto mkLay = [&](cudaDataType dt) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, dt, mm, mm, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = mkLay(CUDA_R_8F_E4M3); pl.lb = mkLay(CUDA_R_8F_E4M3);
    pl.lc = mkLay(CUDA_R_16BF);    pl.ld = mkLay(CUDA_R_8F_E4M3);
    auto aKey = std::make_tuple(mm, np, cs, C, (int)withAmax);
    auto ait = algos.find(aKey);
    if (ait == algos.end()) {
      static const int tileEnv = getenv("AF3_TC8_P8_TILE") ? atoi(getenv("AF3_TC8_P8_TILE")) : -1;
      static const int off8Env = getenv("AF3_TC8_LT_OFFGRID") ? atoi(getenv("AF3_TC8_LT_OFFGRID")) : 1;      // (#717b, see ltOffGridTile201)
      const int wantTile = tileEnv >= 0 ? tileEnv
                         : (mm == 416) ? 268 : (mm == 608) ? 30 : (mm == 800) ? 30
                         : (mm == 1024) ? 201
                         : (mm == 1200) ? 201 : (mm == 1408) ? 201 : 0;
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
      cublasStatus_t stH = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got);
      CB(cublasLtMatmulPreferenceDestroy(pref));
      int pick = -1;
      if (stH == CUBLAS_STATUS_SUCCESS && got > 0) {
        for (int i = 0; i < got; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
          uint32_t splitk = 1; size_t sz = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS || splitk > 1) continue;
          if (pick < 0) pick = i;
          if (wantTile) {
            uint32_t tile = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS && tile == (uint32_t)wantTile) {
              pick = i; break;
            }
          }
        }
      }
      AlgoEntry ae{};
      // (#717b: as in fp8GemmTN - a width between 1,024 and 1,408 with no tile of its own, 1,152 and 1,344 apart, takes tile 201 where it is offered)
      if (wantTile == 0 && tileEnv < 0 && mm > 1024 && mm < 1408 && mm != 1344 && mm != 1152 && off8Env > 0 &&
          ltOffGridTile201(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, off8Env, withAmax ? "triContractTN8Scaled amax" : "triContractTN8Scaled", mm, &ae.algo)) ae.valid = true;
      else if (pick >= 0) { ae.algo = res[pick].algo; ae.valid = true; }
      ait = algos.emplace(aKey, ae).first;
    }
    pl.algo = ait->second.algo;
    pl.valid = ait->second.valid;
    it = plans.emplace(pKey, pl).first;
  }
  const Plan& pl = it->second;
  if (!pl.valid) return false;
  if (warmOnly) return true;
  const float zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &alpha, b, pl.la, a, pl.lb, &zero, nullptr, pl.lc, p, pl.ld, &pl.algo, nullptr, 0, STREAM));
  return true;
}
// ---- (fable #727) int8 triangle contraction through cuBLASLt, passes 2..10 of --approx=2. Default on; AF3_TC_I8=0: the e4m3 call ----
// (claude #730) The operand codes are DITHERED: a zero-mean offset within half a code before the rounding, independent between the two
// planes. Plain rounding sends every operand below half a code to 0, the same way in every pass: a bias the sum over k keeps (pLDDT
// -2..-4 at 1,000-1,400 tokens, ligand-CA lDDT -.014); with the offsets the mean of a product is right and the error averages out.
// The library's s8 x s8 -> s8 plan (compute 32I, scale 32F) runs the same tiles as the e4m3 call above and costs 6-10% less a
// contraction at the measured widths (toy fable-lt8i.cu, both cards: int8 products draw less power, and these calls run at the power
// cap). The planes need a scale a channel, the product one alpha a call:
//   pass 0   as today (bf16 product, #611b's site scale from its amax); the int8 plan is made here, outside any capture.
//   pass 1   as today (e4m3 planes, e4m3 product), eagerly; after each site's contraction measK reads every AF3_TC_I8_SUB-th row
//            (default 8) of the two operand planes and of the product, live n x n only, and keeps the largest e4m3 magnitude of each
//            channel; scaleK turns the three ranges (x AF3_TC_I8_MARGIN, default 1.25) into
//              scaleA[c], scaleB[c]   code = round(value x scale), saturating
//              rangeD[c]              value = code x rangeD, in the units #611b's e4m3 product has (true x dScale: dEpsScaled stays)
//              alphaLt                the library's alpha, on the device
//            under the range gauge: scaleA_c x scaleB_c x range of the product_c is ONE number for the site (the operand scales are
//            derated by the square root of the excess), so one alpha puts every channel's product on its own full int8 range.
//            All three vectors are f16-representable, so a reader / writer that holds them as halves uses exactly these numbers.
//   pass 2.. int8 planes, int8 product, frozen scales. The trunk graph is captured at pass 2 under the switch (af3.cu).
// site(slot) is the ONE predicate for writer, contraction and reader.
// Writers and readers: tout90's fused toutgTin90K8H<3> (Claude) reads the outgoing site's int8 product and writes the incoming
// site's int8 planes (PROD_P8 mode 3). Wherever no int8 kernel is armed, convK converts planes the e4m3 producers wrote (mode 0)
// and the int8 product to #611b's e4m3 for the e4m3 reader (mode 1), in place: reference forms, one more rounding each.
// AF3_TC_I8_CONV=1: no int8 kernel is armed at all, only the conversions.
namespace tci8 {
constexpr int S = TriP8State::MAX_SLOTS, CH = 128;
inline int on() { static const int v = getenv("AF3_TC_I8") ? atoi(getenv("AF3_TC_I8")) : 1; return v; }
inline int sub() { static const int v = getenv("AF3_TC_I8_SUB") ? std::max(1, atoi(getenv("AF3_TC_I8_SUB"))) : 8; return v; }
inline float quantEnv() { static const float v = getenv("AF3_TC_I8_Q") ? (float)atof(getenv("AF3_TC_I8_Q")) : 0.5f; return v; }
inline int sayLevel() { static const int v = getenv("AF3_TC_I8_SAY") ? atoi(getenv("AF3_TC_I8_SAY")) : 0; return v; }
inline float margin() { static const float v = getenv("AF3_TC_I8_MARGIN") ? (float)atof(getenv("AF3_TC_I8_MARGIN")) : 1.25f; return v; }
// (609: at 600 tokens the fold timers are level - the int8 call wins what the int8 writer / reader and the eager measuring pass
// cost - so the form starts at the 800 width, where it is -0.7% a fold; -1.2% at 1,000, -1.7% at 1,200 / 1,400, GH200 12.8.4)
inline bool sayEnv() { static const bool v = getenv("AF3_TC_I8_SAY") && atoi(getenv("AF3_TC_I8_SAY")); return v; }
inline int minN() { static const int v = getenv("AF3_TC_I8_MINN") ? atoi(getenv("AF3_TC_I8_MINN")) : 609; return v; }
inline int convOnly() { static const int v = getenv("AF3_TC_I8_CONV") ? atoi(getenv("AF3_TC_I8_CONV")) : 0; return v; }
struct SiteBits { uint32_t w[(S + 31) / 32]; };
struct State {
  float *scA = nullptr, *scB = nullptr, *rD = nullptr;     // [S][CH]
  float* alphaLt = nullptr;                                 // [S], then one zero (the library's beta)
  uint32_t* mx = nullptr;                                   // [S][3][CH]: largest e4m3 magnitude byte of plane A, B, D in pass 1
  bool fold = false, planOk[S] = {}, measured[S] = {};
  bool planesS8[S] = {};                                    // (this pass: the previous site's kernel wrote this site's planes as int8)
  bool kernOk[S] = {};                                      // (pass 1: this site's writer and reader took the forms that have int8 instances)
  SiteBits pend = {}; int pendN = 0; float pendAlpha = 0.f;  // (measured in pass 1, scales not computed yet: flushScales)
  long calls = 0, sites = 0;
};
inline State& st() { static LF_TLS State s; return s; }
inline void ensure() {
  auto& s = st();
  if (s.scA) return;
  CK(cudaMalloc(&s.scA, (size_t)S * CH * 4)); CK(cudaMalloc(&s.scB, (size_t)S * CH * 4)); CK(cudaMalloc(&s.rD, (size_t)S * CH * 4));
  CK(cudaMalloc(&s.alphaLt, (size_t)(S + 1) * 4)); CK(cudaMalloc(&s.mx, (size_t)S * 3 * CH * 4));
  CK(cudaMemset(s.scA, 0, (size_t)S * CH * 4)); CK(cudaMemset(s.scB, 0, (size_t)S * CH * 4)); CK(cudaMemset(s.rD, 0, (size_t)S * CH * 4));
  CK(cudaMemset(s.alphaLt, 0, (size_t)(S + 1) * 4)); CK(cudaMemset(s.mx, 0, (size_t)S * 3 * CH * 4));
}
inline void beginFold(bool inTrunk, int lastPass, int n) {
  auto& s = st();
  for (int i = 0; i < S; ++i) { s.planOk[i] = false; s.measured[i] = false; s.planesS8[i] = false; s.kernOk[i] = false; }
  s.calls = 0; s.sites = 0; s.pend = {}; s.pendN = 0;
  // (the frozen site scale: rangeD is in its units. A fold of fewer than three passes has no int8 pass: it keeps today's capture)
  s.fold = on() > 0 && inTrunk && triP8Mode() == 2 && lastPass >= 2 && n >= minN();     // (below minN nothing is allocated or armed)
  if (s.fold) ensure();
}
inline void endFold() {
  static const bool say = getenv("AF3_TC_I8_SAY") && atoi(getenv("AF3_TC_I8_SAY"));
  auto& s = st();
  if (say && s.fold) fprintf(stderr, "tci8: %ld int8 contraction launches from the host (a captured pass counts once), %ld sites measured\n", s.calls, s.sites);
  s.fold = false;
}
// (af3.cu: pass 1 runs eagerly and measures, the captured pass is pass 2)
inline bool foldOn() { return st().fold && triP8().inTrunk; }
// (pass 1 runs eagerly only when pass 0 found a plan for some site: a fold with none keeps today's capture at pass 1)
inline bool measuring() {
  if (!foldOn()) return false;
  for (int i = 0; i < S; ++i) if (st().planOk[i]) return true;
  return false;
}
// THE predicate: this site's operand planes and product are int8 in the pass the host is launching now. Both sites of a block
// (slots 2k, 2k + 1) or neither: the outgoing site's fused kernel writes the incoming site's planes. A site qualifies when pass 0
// found the plan, pass 1 measured it, and pass 1's writer and reader went through the forms that hold int8 instances (learn) -
// so no conversion pass runs outside AF3_TC_I8_CONV=1, and a width whose kernels take another form keeps e4m3.
inline bool base(int slot) {
  return slot >= 0 && slot < S && foldOn() && triP8().pass >= 2 && triP8().pass0Ran[slot] && st().planOk[slot] && st().measured[slot] &&
         (convOnly() || st().kernOk[slot]);
}
inline bool site(int slot) { return base(slot) && base(slot ^ 1); }
inline void learn(int slot, bool writerAble, bool readerAble) {
  if (slot >= 0 && slot < S && foldOn() && triP8().pass == 1) st().kernOk[slot] = writerAble && readerAble;
}
inline void gavePlanes(int slot) { if (slot >= 0 && slot < S) st().planesS8[slot] = true; }
inline bool takePlanes(int slot) { if (slot < 0 || slot >= S) return false; const bool v = st().planesS8[slot]; st().planesS8[slot] = false; return v; }
inline const float* scaleA(int slot) { return st().scA + (size_t)slot * CH; }     // (goes with the a8 buffer)
inline const float* scaleB(int slot) { return st().scB + (size_t)slot * CH; }     // (goes with the b8 buffer)
inline const float* rangeD(int slot) { return st().rD + (size_t)slot * CH; }

__device__ __forceinline__ float e4m3mag(uint32_t b) {     // (the magnitude of an e4m3 code; the NaN code reads as the largest finite)
  b &= 127u; if (b == 127u) b = 126u;
  const int E = (int)(b >> 3), m = (int)(b & 7u);
  return E ? ldexpf(1.f + (float)m * 0.125f, E - 7) : (float)m * (1.f / 512.f);
}
__device__ __forceinline__ uint8_t toE4(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(0.f), "f"(v)); return (uint8_t)(r & 0xff);
#else
  (void)v; return 0;      // (never launched below Hopper: beginFold follows triP8BeginFold's hopperKernels())
#endif
}
// One block a (plane, channel): the largest magnitude byte over the live columns of every sub-th row. Eight codes a load; the
// byte-wise maximum of two words whose bytes are below 128 needs no carries: (v | 0x80) - m has its top bit set where v >= m.
__global__ void measK(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, const uint8_t* __restrict__ d,
                      size_t cs, int np, int n, int sub, uint32_t* __restrict__ mx) {
  constexpr uint64_t H = 0x8080808080808080ull;
  const int pl = blockIdx.x / CH, c = blockIdx.x % CH;
  const uint8_t* x = (pl == 0 ? a : pl == 1 ? b : d) + (size_t)c * cs;
  const int wpr = (n + 7) >> 3, rows = (n + sub - 1) / sub;
  const uint64_t tail = (n & 7) ? ((1ull << ((n & 7) * 8)) - 1ull) : ~0ull;
  uint64_t m = 0;
  for (int i = threadIdx.x; i < rows * wpr; i += blockDim.x) {
    const int r = (i / wpr) * sub, w = i % wpr;
    uint64_t v = *reinterpret_cast<const uint64_t*>(x + (size_t)r * np + (size_t)w * 8) & ~H;
    if (w == wpr - 1) v &= tail;
    const uint64_t ge = (((v | H) - m) & H) >> 7;
    const uint64_t k = ge * 0xffull;
    m = (v & k) | (m & ~k);
  }
  uint32_t t = 0;
  for (int k = 0; k < 8; ++k) t = max(t, (uint32_t)((m >> (8 * k)) & 0xffull));
  for (int o = 16; o > 0; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
  __shared__ uint32_t red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k) t = max(t, red[k]);
    mx[pl * CH + c] = t;
  }
}
// One block, a thread a channel.
// (block b does slot b; bit b of `sites` clear = nothing measured there, its scales stay)
__global__ void scaleK(const uint32_t* __restrict__ mxAll, float* __restrict__ sAAll, float* __restrict__ sBAll, float* __restrict__ rDAll,
                       float* __restrict__ alphaAll, const float* __restrict__ dScaleAll, const float alpha, const float mg, const float quant,
                       const SiteBits sites) {
  const int slot = (int)blockIdx.x;
  if (!((sites.w[slot >> 5] >> (slot & 31)) & 1u)) return;
  const uint32_t* mx = mxAll + (size_t)slot * 3 * CH;
  float* sA = sAAll + (size_t)slot * CH; float* sB = sBAll + (size_t)slot * CH; float* rD = rDAll + (size_t)slot * CH;
  float* alphaLt = alphaAll + slot; const float* dScale = dScaleAll + slot;
  __shared__ float red[CH];
  __shared__ float tgt[2];
  __shared__ float cst[CH];
  const int c = threadIdx.x;
  // (a channel that is silent in the sampled rows of pass 1 takes the site's largest range of that plane: coarse codes if it
  // wakes up in a later pass, never a product decoded as zero - chatgpt's review)
  float mA = 0.f, mB = 0.f, mD = 0.f;
  for (int i = 0; i < CH; ++i) { mA = fmaxf(mA, e4m3mag(mx[i])); mB = fmaxf(mB, e4m3mag(mx[CH + i])); mD = fmaxf(mD, e4m3mag(mx[2 * CH + i])); }
  // (#751, CZ's review: a plane with no live code at all in the sampled rows takes the full e4m3 range - coarse codes that cannot
  //  clip - instead of scales of zero, which would decode the site's products as zero in every later pass)
  if (mA == 0.f) mA = 448.f;
  if (mB == 0.f) mB = 448.f;
  if (mD == 0.f) mD = 448.f;
  float a0 = e4m3mag(mx[c]), b0 = e4m3mag(mx[CH + c]), d0 = e4m3mag(mx[2 * CH + c]);
  if (a0 == 0.f) a0 = mA;
  if (b0 == 0.f) b0 = mB;
  if (d0 == 0.f) d0 = mD;
  const float aa = mg * a0, ab = mg * b0, ad = mg * d0;
  const bool ok = aa > 0.f && ab > 0.f && ad > 0.f;
  float sa = ok ? 127.f / aa : 1.f, sb = ok ? 127.f / ab : 1.f, rd = 0.f;
  const float g = sa * sb * ad;
  red[c] = ok ? g : 3.0e38f;
  __syncthreads();
  // The one number a site, G: a channel with g above it gives up operand codes (each operand by sqrt(G / g)), a channel below
  // it gives up product codes (by g / G). AF3_TC_I8_Q, default .5 = the median g; 0 = the smallest g, every loss on the operands (the form gated first);
  // (0, 1] = that quantile of g over the live channels; -1 = G^3 = gmin^2 x gmax (chatgpt: the same worst code use on all
  // three planes); -2 = the channel's g that minimises sum[2 max(1, g_i / G) + max(1, (G / g_i)^2)] (chatgpt's noise proxy:
  // equal weight on the relative rounding of A, B and D)
  int live = 0, rank = 0;
  float gmin = 3.0e38f, gmax = 0.f, cost = 0.f;
  for (int i = 0; i < CH; ++i) {
    const float gi = red[i];
    if (gi < 3.0e38f) {
      ++live; gmin = fminf(gmin, gi); gmax = fmaxf(gmax, gi);
      if (ok) {
        if (gi < g || (gi == g && i < c)) ++rank;
        const float up = fminf(g / gi, 1.0e15f);
        cost += 2.f * fmaxf(1.f, gi / g) + fmaxf(1.f, up * up);
      }
    }
  }
  cst[c] = ok ? cost : 3.0e38f;
  if (c == 0) tgt[0] = 3.0e38f;
  __syncthreads();
  if (quant >= 0.f && ok && rank == (int)(fminf(quant, 1.f) * (float)(live - 1) + 0.5f)) tgt[0] = g;
  __syncthreads();
  float G = tgt[0];
  if (quant <= -1.5f) {
    int best = 0; float bc = 3.0e38f;
    for (int i = 0; i < CH; ++i) if (cst[i] < bc) { bc = cst[i]; best = i; }
    G = red[best];
  } else if (quant < 0.f) G = live ? cbrtf(gmin) * cbrtf(gmin) * cbrtf(gmax) : 3.0e38f;
  __syncthreads();     // (red is reused below)
  // (#751, CZ's review: rd is multiplied with codes up to 128 in f16, so it is kept well below 511: rd = G / (127 sa sb) where the
  //  product gives way, so G <= 500 x 127 x the smallest sa sb (500 before the scales are rounded). Reached only by a channel ~100 times quieter than the median one;
  //  the operands of the others then carry the difference)
  cst[c] = ok ? fminf(sa, 32768.f) * fminf(sb, 32768.f) : 3.0e38f;      // (with the caps they get below: chatgpt)
  __syncthreads();
  { float m = 3.0e38f; for (int i = 0; i < CH; ++i) m = fminf(m, cst[i]); G = fminf(G, fminf(500.f * 127.f * m, 3.0e38f)); }
  __syncthreads();
  if (ok) {
    // (scales stay finite in f16 whatever the margin; rd from the two rounded scales, so scaleA x scaleB x rangeD is the same
    // number in every channel to rd's own rounding: = ad / 127 where the operands gave way, larger where the product does)
    const float r = g >= G ? sqrtf(G / g) : 1.f;
    sa = __half2float(__float2half(fminf(sa * r, 32768.f))); sb = __half2float(__float2half(fminf(sb * r, 32768.f)));
    rd = __half2float(__float2half(G * (1.f / 127.f) / (sa * sb)));
  }
  sA[c] = sa; sB[c] = sb; rD[c] = rd;
  // code_D x rangeD = dScale x alpha x sum(code_A code_B) / (scaleA scaleB): the same number for every live channel up to the f16
  // rounding of the three vectors (2^-10), so their mean
  red[c] = (ok && sa > 0.f && sb > 0.f && rd > 0.f) ? dScale[0] * alpha / (sa * sb * rd) : 0.f;
  __syncthreads();
  if (c == 0) {
    double s = 0.; int k = 0;
    for (int i = 0; i < CH; ++i) if (red[i] != 0.f) { s += (double)red[i]; ++k; }
    alphaLt[0] = k ? (float)(s / k) : 0.f;
  }
}
// Fallback conversions, in place over the C planes, 16 codes a thread (the plane size is a multiple of 16); zero stays zero.
// toE = false: e4m3 -> s8 (x scale, round, saturate); toE = true: s8 -> e4m3 (x range). One more rounding than a kernel that
// writes / reads int8 itself, and a pass over the planes: only where no int8 writer / reader ran.
__device__ __forceinline__ float e4mag(uint32_t b) {     // (8 + m) x 2^(E - 10), or m x 2^-9 for E = 0
  const uint32_t E = (b >> 3) & 15u, m = b & 7u;
  return (float)((E ? 8u : 0u) + m) * __int_as_float((117u + (E ? E : 1u)) << 23);
}
__global__ void convK(uint8_t* __restrict__ x, size_t total, size_t cs, const float* __restrict__ sc, bool toE, float dith, uint32_t seed) {
  const size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
  if (w >= total) return;
  const float s = sc[w / cs];
  uint64_t* p = reinterpret_cast<uint64_t*>(x + w);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint64_t v = p[h]; uint64_t o = 0;
    // (claude #730: dithered rounding. A zero-mean offset a position, independent between the two planes: E[code] = value, so the
    // small operand values that plain rounding drops keep their mean in the sum over k)
    uint64_t z = 0;
    if (dith != 0.f && !toE) {
      z = ((uint64_t)(w / 8 + h) + 1) * 0x9E3779B97F4A7C15ull + (uint64_t)seed * 0xD1B54A32D192ED03ull;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t b = (uint32_t)(v >> (8 * k)) & 255u; uint32_t r;
      if (toE) r = (uint32_t)toE4((float)(int8_t)b * s);
      else {
        if (dith != 0.f) {
          const float d = dith * (((float)((uint32_t)(z >> (8 * k)) & 255u) + 0.5f) * (1.f / 256.f) - 0.5f), m = e4mag(b) * s;
          r = (b & 127u) ? (uint32_t)(int)fmaxf(fminf(rintf(((b & 128u) ? -m : m) + d), 127.f), -127.f) & 255u : 0u;
        } else {
        const int q = (int)fminf(rintf(e4mag(b) * s), 127.f);
        r = (uint32_t)((b & 128u) ? -q : q) & 255u;
        }
      }
      o |= (uint64_t)r << (8 * k);
    }
    p[h] = o;
  }
}
inline void conv(void* x, int C, size_t cs, const float* sc, bool toE, uint32_t seed = 0) {
  static const float dith = getenv("AF3_TC_I8_DITH") ? (float)atof(getenv("AF3_TC_I8_DITH")) : 1.f;
  const size_t total = (size_t)C * cs;
  convK<<<(unsigned)((total / 16 + 255) / 256), 256, 0, STREAM>>>((uint8_t*)x, total, cs, sc, toE, dith, seed);
}
struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool valid; uint32_t tile; };
// The plan for this geometry, or nullptr. 128 channels, rows a multiple of eight bytes (measK's loads), planes of sixteen (convK).
// Tile: from the library's own list for this shape (16 candidates, no workspace, no split-K), the first id of an ordered
// preference list that is offered (AF3_TC_I8_PREF, default below: the two ids that beat the e4m3 tile), else none and
// the site keeps e4m3 (at 1,296 tokens the ids 31 and 184 lose to it; AF3_TC_I8_ANY=1: the first offered). Integer accumulation: every tile gives the same bytes, the choice is speed only.
// AF3_TC_I8_TILE=<id> forces one id (not listed = no plan)
inline const std::vector<int>& prefIds() {
  static const std::vector<int> v = [] {
    std::vector<int> r;
    const char* e = getenv("AF3_TC_I8_PREF");
    for (const char* p = e ? e : "201,30"; *p;) { r.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
    return r;
  }();
  return v;
}
inline const Plan* plan(cublasLtHandle_t& ltOut, int np, size_t cs, int C, int m) {
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  ltOut = lt;
  const int mm = m > 0 ? m : np;
  auto key = std::make_tuple(mm, np, cs, C);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    static const int tileEnv = getenv("AF3_TC_I8_TILE") ? atoi(getenv("AF3_TC_I8_TILE")) : -1;
    static const bool anyEnv = getenv("AF3_TC_I8_ANY") && atoi(getenv("AF3_TC_I8_ANY"));
    if (C == CH && (np & 7) == 0 && (cs & 15) == 0) {
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32I, CUDA_R_32F));
      cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;     // (alpha is written on the device in pass 1 and read by the captured call)
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_8I, mm, mm, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
      const cublasStatus_t stH = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 16, res, &got);
      CB(cublasLtMatmulPreferenceDestroy(pref));
      uint32_t ids[16]; bool okI[16];
      for (int i = 0; i < 16; ++i) {
        okI[i] = false; ids[i] = 0;
        if (stH != CUBLAS_STATUS_SUCCESS || i >= got || res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        uint32_t splitk = 1; size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS || splitk > 1) continue;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &ids[i], sizeof(ids[i]), &sz) != CUBLAS_STATUS_SUCCESS) continue;
        okI[i] = true;
      }
      int pick = -1;
      // (the widths timed one by one keep their id: 608 / 800 -> 30, 1,024 / 1,200 / 1,408 -> 201, GH200 12.8.4)
      const int timed = (mm == 608 || mm == 800) ? 30 : (mm == 1024 || mm == 1200 || mm == 1408) ? 201 : 0;
      if (tileEnv >= 0) { for (int i = 0; i < 16 && pick < 0; ++i) if (okI[i] && ids[i] == (uint32_t)tileEnv) pick = i; }
      else {
        for (int i = 0; timed && i < 16 && pick < 0; ++i) if (okI[i] && ids[i] == (uint32_t)timed) pick = i;
        for (size_t k = 0; k < prefIds().size() && pick < 0; ++k)
          for (int i = 0; i < 16 && pick < 0; ++i) if (okI[i] && ids[i] == (uint32_t)prefIds()[k]) pick = i;
        // (neither id offered, and no timed id of its own: tile 24 (256 x 128) or 184 (144 x 128), only where whole tiles cover the
        // site inside its padded rows; elsewhere they lose to the e4m3 call: 1,088 and 1,296. AF3_TC_I8_FIT=0: off)
        static const bool fitOn = !(getenv("AF3_TC_I8_FIT") && atoi(getenv("AF3_TC_I8_FIT")) == 0) && !getenv("AF3_TC_I8_PREF") && !anyEnv;
        const auto fits = [&](int x) { return (mm + x - 1) / x * x <= np && (mm + 127) / 128 * 128 <= np; };
        for (int id : {24, 184})
          for (int i = 0; fitOn && !timed && i < 16 && pick < 0; ++i) if (okI[i] && ids[i] == (uint32_t)id && fits(id == 24 ? 256 : 144)) pick = i;
        for (int i = 0; anyEnv && i < 16 && pick < 0; ++i) if (okI[i]) pick = i;
      }
      if (pick >= 0) { pl.algo = res[pick].algo; pl.tile = ids[pick]; pl.valid = true; }
      if (sayEnv()) {
        fprintf(stderr, "tci8: width %d (rows %d): tile %d of [", mm, np, pick >= 0 ? (int)ids[pick] : -1);
        for (int i = 0; i < 16; ++i) if (okI[i]) fprintf(stderr, " %u", ids[i]);
        fprintf(stderr, " ]\n");
      }
    }
    it = plans.emplace(key, pl).first;
  }
  return it->second.valid ? &it->second : nullptr;
}
// pass 0: is there a plan (made here, never inside a capture)
inline void warm(int np, size_t cs, int C, int m, int slot, int n) {
  if (!foldOn() || slot < 0 || slot >= S) return;
  cublasLtHandle_t lt;
  st().planOk[slot] = n >= minN() && plan(lt, np, cs, C, m) != nullptr;
}
// pass 1, after this site's e4m3 contraction: the three ranges and the scales. a8 / b8 are the BUFFERS (scaleA goes with a8)
inline void flushScales() {
  auto& s = st();
  if (!s.pendN) return;
  scaleK<<<S, CH, 0, STREAM>>>(s.mx, s.scA, s.scB, s.rD, s.alphaLt, triP8().dScale, s.pendAlpha, margin(), quantEnv(), s.pend);
  s.pend = {}; s.pendN = 0;
}
inline void measure(int np, size_t cs, int C, int n, const void* a8, const void* b8, const void* d8, int slot, float alpha) {
  auto& s = st();
  if (!foldOn() || slot < 0 || slot >= S || !s.planOk[slot] || triP8().pass != 1) return;
  uint32_t* mx = s.mx + (size_t)slot * 3 * CH;
  measK<<<3 * CH, 1024, 0, STREAM>>>((const uint8_t*)a8, (const uint8_t*)b8, (const uint8_t*)d8, cs, np, n, sub(), mx);
  // (the scales are first read in pass 2, so all sites are done by one launch at its start: flushScales. A site with another alpha,
  // and the diagnostic below, launch at once)
  if (s.pendN && alpha != s.pendAlpha) flushScales();
  s.pend.w[slot >> 5] |= 1u << (slot & 31); ++s.pendN; s.pendAlpha = alpha;
  if (sayLevel() >= 2) flushScales();
  s.measured[slot] = true; ++s.sites;
  if (sayLevel() >= 2) {     // (diagnostic, synchronises: the largest code each channel's planes and product can reach)
    static LF_TLS std::vector<uint32_t> hm(3 * CH);
    static LF_TLS std::vector<float> ha(CH), hb(CH), hd(CH);
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(hm.data(), mx, 3 * CH * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ha.data(), s.scA + (size_t)slot * CH, CH * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), s.scB + (size_t)slot * CH, CH * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hd.data(), s.rD + (size_t)slot * CH, CH * sizeof(float), cudaMemcpyDeviceToHost));
    auto mag = [](uint32_t b) { b &= 127u; if (b == 127u) b = 126u; const int E = (int)(b >> 3), m = (int)(b & 7u); return E ? std::ldexp(1.f + (float)m * 0.125f, E - 7) : (float)m * (1.f / 512.f); };
    std::vector<float> pa, pb, pd;
    for (int i = 0; i < CH; ++i) if (hd[i] > 0.f) {
      pa.push_back(mag(hm[i]) * ha[i]); pb.push_back(mag(hm[CH + i]) * hb[i]); pd.push_back(mag(hm[2 * CH + i]) / hd[i]);
    }
    auto q = [](std::vector<float>& v, double f) { if (v.empty()) return 0.f; std::sort(v.begin(), v.end()); return v[(size_t)(f * (v.size() - 1))]; };
    { float rm = 0.f, zz = 0.f; for (int i = 0; i < CH; ++i) { rm = std::max(rm, hd[i]); zz += (hm[i] == 0) + (hm[CH + i] == 0) + (hm[2 * CH + i] == 0); }
      fprintf(stderr, "tci8 site %3d: largest rd %.4g, silent channels of the three planes %.0f\n", slot, rm, zz); }
    fprintf(stderr, "tci8 site %3d: live %3zu | peak code A min %.1f q10 %.1f med %.1f | B min %.1f q10 %.1f med %.1f | D min %.1f q10 %.1f med %.1f\n",
            slot, pd.size(), q(pa, 0.), q(pa, .1), q(pa, .5), q(pb, 0.), q(pb, .1), q(pb, .5), q(pd, 0.), q(pd, .1), q(pd, .5));
  }
}
// passes 2..: a, b in the order of the e4m3 call above (cA, cB); a8 / b8 the buffers. convPlanes: the planes are e4m3 still;
// convD: the reader is the e4m3 one
inline void contract(int np, size_t cs, int C, const void* a, const void* b, void* a8, void* b8, void* p, int m, int slot,
                     bool convPlanes, bool convD) {
  auto& s = st();
  cublasLtHandle_t lt;
  const Plan* pl = plan(lt, np, cs, C, m);
  if (!pl || !site(slot)) { fprintf(stderr, "tci8::contract without a plan or outside its predicate (slot %d)\n", slot); lfExit(1); }
  if (convPlanes) { conv(a8, C, cs, scaleA(slot), false, 1u + 2u * (uint32_t)slot); conv(b8, C, cs, scaleB(slot), false, 2u + 2u * (uint32_t)slot); }
  CB(cublasLtMatmul(lt, pl->op, s.alphaLt + slot, b, pl->l, a, pl->l, s.alphaLt + S, p, pl->l, p, pl->l, &pl->algo, nullptr, 0, STREAM));
  if (convD) conv(p, C, cs, rangeD(slot), true);
  ++s.calls;
}
}  // namespace tci8
inline void triContractBf16(bool outgoing, int np, size_t cs, int C, float alpha, const __nv_bfloat16* a,
                            const __nv_bfloat16* b, __nv_bfloat16* p, bool planAll = false) {
  const float zero = 0.f;
  const bool window = np >= 200 && np <= 352;
  if (window || (planAll && (double)np * np * np < 1e10)) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, bool, int, size_t>, Plan> plans;     // the plan holds the batch and its stride
    if (!lt) CB(cublasLtCreate(&lt));
    auto it = plans.find({np, outgoing, C, cs});
    if (it == plans.end()) {
      // (the key needs no planAll: inside the window both take the 128x128 candidate, outside only planAll plans)
      Plan pl{}; 
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: the plan is captured in the trunk's CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 32, res, &got));
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        int tile = 0, splitk = 1; size_t sz;
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
        if (res[i].state == CUBLAS_STATUS_SUCCESS && splitk <= 1 && (!window || tile == CUBLASLT_MATMUL_TILE_128x128)) {
          pl.algo = res[i].algo; pl.ok = true;
        }
      }
      it = plans.emplace(std::make_tuple(np, outgoing, C, cs), pl).first;
    }
    if (it->second.ok) {          // (a cuBLAS without that candidate keeps its own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, outgoing ? b : a, pl.l, outgoing ? a : b, pl.l, &zero, p, pl.l, p, pl.l,
                        &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C);
  else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C);
}


