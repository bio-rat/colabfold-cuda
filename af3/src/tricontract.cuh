// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include "common.cuh"
#include "tc8_90.cuh"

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
inline void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f, int opKind = 0) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  static const int tile8Env = getenv("AF3_TC8_LT_TILE") ? atoi(getenv("AF3_TC8_LT_TILE")) : -1;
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
  static const bool tc8Fa800Env = !(getenv("AF3_TC8_FA800") && !atoi(getenv("AF3_TC8_FA800")));
  const bool tc8FaShape = isTc8 && ct == CUDA_R_16BF && (m >= 608 && (m < 768 || m >= 960 || (tc8Fa800Env && m == 800 && lda == 896)));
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
    const bool offList = wantTile == 0 && tileEnv < 0 && np > 1008 && np < 1408 && np != 1200 &&
                         (offEnv >= 2 || (offEnv == 1 && (ltVer == 120804 || ltVer == 130101)));
    if (offList) {
      cublasLtMatmulHeuristicResult_t res16[16]; int got16 = 0;
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 16, res16, &got16) != CUBLAS_STATUS_SUCCESS) got16 = 0;
      for (int i = 0; i < got16 && !pl.ok; ++i) {
        if (res16[i].state != CUBLAS_STATUS_SUCCESS || res16[i].workspaceSize != 0) continue;
        uint32_t tile = 0, splitk = 0; size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res16[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
            tile != 201u) continue;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res16[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
            splitk <= 1) { pl.algo = res16[i].algo; pl.ok = true; }
      }
    }
    const bool offTook = pl.ok;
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
              offTook ? " (off-grid 201)" : offList ? " (off-grid: 201 not offered, old request)" : wantTile ? " (measured tile asked)" : "");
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
    if (m <= 0 && tc16::contract(np, np, cs, C, alpha, x, y, p, half)) return;    // (opus: Hopper, np <= 272 - tc8_90.cuh's tc16)
    if (half) { fprintf(stderr, "triContractTN: f16 planes and no tc16 ring to read them\n"); lfExit(1); }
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
inline void triP8BeginFold(bool eligible) {
  auto& st = triP8();
  for (int i = 0; i < TriP8State::MAX_SLOTS; ++i) st.pass0Ran[i] = false;
  if (!eligible || triP8Mode() <= 0 || !hopperKernels()) { st.inTrunk = false; return; }
  triP8Ensure();
  st.pass = 0;
  st.inTrunk = true;
  CK(cudaMemsetAsync(st.dAmax, 0, TriP8State::MAX_SLOTS * sizeof(float), STREAM));
}
inline void triP8EndFold() { triP8().inTrunk = false; }
inline void triP8OnPass(int pass) {
  auto& st = triP8();
  st.pass = pass;
  const int mode = triP8Mode();
  if (mode <= 0 || !st.inTrunk || !st.dAmax) return;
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
      if (pick >= 0) { ae.algo = res[pick].algo; ae.valid = true; }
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


