// flash90.cuh - flash90's launchers, host state, and the kernels that are not compiled apart
#pragma once
#include "flash90_dev.cuh"
#ifndef LF_FL90_STREAM_TU_SPLIT     // a port without units of its own for these kernels compiles them here
#include "flash90_stream16.cuh"
#include "flash90_stream8.cuh"
#endif
// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#ifndef LF_FL90_CORE_TU_SPLIT       // (the same for flash90K, its q6 form and the 16-wide heads' streamRows)
#include "flash90_core.cuh"
#endif
namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif

// The gate taken OUT of the attention, for a chunk whose three kernels are all Hopper's: the caller arms `want`; gin90 then writes no
// gate quarter (a quarter of qkvg's bytes, and of its own products) and says so (`in`, leaving what the gate is made of); flash90
// then reads no gate tiles and leaves O ungated (`att`); and gout90 makes the gate itself - LN(pair) Wg from the pair tile it
// already loads for the residual - and applies it to its gathered tile before the output product (`out`). A kernel that did not
// run its Hopper form leaves its flag down: the caller checks the chain is whole.
// QH (Fable): the producer writes the f16 queries already times the attention's score scale (as it does the e4m3 ones), and
// flash90 takes them as they are: no per-item rescale of the query tiles in shared memory (two conversions and a multiply an
// element, a fence and a barrier an item; 716-767 clocks of a 30,000-60,000 clock item at 600-1,400 tokens) and no q2() in the
// short kernel. The producer rounds q to f16 FIRST and then scales and rounds again, which is exactly what flash90 did: the bytes
// are the same (GH200, C112 + QH, 45 of 45 folds at 200-1,400 tokens, plain and --approx). AF3_QH=0: flash90 scales, as before.
// KV-first (ASTRA's idea; Fable's form): when a block's producer has issued an item's last stage it issues the NEXT item's first
// stage into its ordinary slot before it waits for the query slot, so the consumers' first softmax step of an item does not wait
// for a load that could not start. Same loads, same slots, same order: byte-identical (GH200 #1 and #2, every process).
// In the 4x3 / 4x4 stream kernels only (16-bit and 8-bit); 4x2, D16 and the short forms are untouched.
// Warm folds, 0 -> 1 stage: 8-bit plain 800 / 1000 / 1400 -0.2 / -0.36 / -0.26% of the fold (GH200 #1), 1400 -0.42% of the trunk
// (GH200 #2); 8-bit --approx -0.15..-0.33%; 16-bit plain -0.14% (#1) / -0.86% (#2) at 1000; 16-bit --approx 0 (+0.07% at 1400 on #1).
// So: one stage by default except 16-bit --approx. AF3_KVF=<stages> overrides everywhere (0 = off).
inline int kvFirst(bool k8, bool approx) {
  static const int env = getenv("AF3_KVF") ? atoi(getenv("AF3_KVF")) : -1;
  return env >= 0 ? env : ((k8 || !approx) ? 1 : 0);
}
inline bool qhOn() { static const bool on = !(getenv("AF3_QH") && !atoi(getenv("AF3_QH"))); return on; }
inline LF_TLS GateOut GATE_OUT;
// Hopper block-sparse pair attention (needs --spatt; under it AF3_FL_SP_MODE=2 is the default at --approx=2 / 3; 0=off; 1=adaptive smooth b_lse; 9=all-ones diagnostic control).
inline bool spPassesSetEnv() { static const bool v = getenv("AF3_FL_SP_PASSES") != nullptr; return v; }
inline int spPassesEnv() { static const int v = getenv("AF3_FL_SP_PASSES") ? atoi(getenv("AF3_FL_SP_PASSES")) : -1; return v; }
// (claude) The trunk's first two blocks in 8-bit --spatt: key tiles are chosen there too, on a loose budget of their own. AF3_FL_SP_EARLY_F = floor pct
// (default 90; 0 = off, blocks 0 and 1 dense as before), AF3_FL_SP_EARLY_T = cut pct (default 25). 16-bit keeps both blocks dense.
inline int spEarly8FEnv() { static const int v = getenv("AF3_FL_SP_EARLY_F") ? atoi(getenv("AF3_FL_SP_EARLY_F")) : 90; return v; }
inline int spEarly8TEnv() { static const int v = getenv("AF3_FL_SP_EARLY_T") ? atoi(getenv("AF3_FL_SP_EARLY_T")) : 25; return v; }
inline int spSkipB() {
  static const int v = getenv("AF3_FL_SP_SKIPB") ? atoi(getenv("AF3_FL_SP_SKIPB")) : -1;
  return v >= 0 ? v : (fp8TriHopper() && spEarly8FEnv() > 0 ? 0 : 2);
}
inline int spKEnv() { static const int v = getenv("AF3_FL_SP_K") ? atoi(getenv("AF3_FL_SP_K")) : 3; return v; }
inline float spTauEnv() { static const float v = getenv("AF3_FL_SP_TAU") ? (float)atof(getenv("AF3_FL_SP_TAU")) : 2.6f; return v; }
inline int spRowTilePctEnv() { static const int v = getenv("AF3_FL_SP_ROW_TILE_PCT") ? atoi(getenv("AF3_FL_SP_ROW_TILE_PCT")) : 20; return v; }
inline int spMassPctEnv(bool is8 = false) {
  static const int env = getenv("AF3_FL_SP_MASS_PCT") ? atoi(getenv("AF3_FL_SP_MASS_PCT")) : -1;
  return (env >= 0) ? env : (is8 ? 94 : 96);
}
inline int spPStepEnv() { static const int v = [] { int x = getenv("AF3_FL_SP_PSTEP") ? atoi(getenv("AF3_FL_SP_PSTEP")) : 8; return x < 1 ? 1 : (x > 64 ? 64 : x); }(); return v; }
inline int spRStepEnv() { static const int v = [] { int x = getenv("AF3_FL_SP_RSTEP") ? atoi(getenv("AF3_FL_SP_RSTEP")) : 4; return x < 1 ? 1 : (x > 4 ? 4 : x); }(); return v; }
// (claude #1247, AF3_FL_SP_SOFT=1, default off: stage 2 picks the key tiles from true softmax rows - 2 sampled queries a query tile against
//  EVERY key, bias included - instead of tile means. One cut for all rows and both directions (ChatGPT): past the floor AF3_FL_SP_FLOOR pct
//  a tile stays while mass x tiles >= AF3_FL_SP_THR pct; the two groups of 4 rows a block loads share their samples)
inline int spSoftEnv() { static const int v = getenv("AF3_FL_SP_SOFT") ? atoi(getenv("AF3_FL_SP_SOFT")) : 1; return v; }
inline int spS1FastEnv() { static const int v = getenv("AF3_FL_SP_S1_FAST") ? atoi(getenv("AF3_FL_SP_S1_FAST")) : 1; return v; }
// (#1262, fable/claude: soft selector already picks diagonal tiles by mass, so default DIAG=0 in mode 2 soft; confidence slots 96..103 keep 3 unless AF3_FL_SP_DIAG is set)
inline bool spDiagSetEnv() { static const bool v = getenv("AF3_FL_SP_DIAG") != nullptr; return v; }
inline int spDiagEnv() { static const int v = getenv("AF3_FL_SP_DIAG") ? atoi(getenv("AF3_FL_SP_DIAG")) : ((spModeEnvRaw() == 2 && spSoftEnv()) ? 0 : (spModeEnvRaw() == 2 ? 3 : 7)); return v; }
// (ChatGPT replay 12-30, fable/claude: force the row's own 64-key tile in trunk launches; AF3_FL_SP_OWN bit 0 = 8-bit trunk, bit 1 = 16-bit trunk; confidence slots untouched)
inline int spOwnEnv() { static const int v = getenv("AF3_FL_SP_OWN") ? atoi(getenv("AF3_FL_SP_OWN")) : 3; return v; }
// (fable: the narrow last key tile is optional in the 16-bit sparse consumers, default 1; 0 = rollback to forced tail; 2 = with ChatGPT's guard)
inline int spTailEnv() { static const int v = getenv("AF3_FL_SP_TAIL") ? atoi(getenv("AF3_FL_SP_TAIL")) : 1; return v; }
// (claude 2027-01-01, --spatt, 8-bit, AF3_FL_SP_CX, default 1; =0: the same masks for every job, as before) The masks are tuned on single chains. Contacts between molecules need more:
//  1 = a job with two or more POLYMER chains (protein, DNA, RNA): milder masks without the block ramp, the last selection from two rows a group,
//      the first AF3_FL_SP_CX_LO passes dense, and items whose row and query chains differ keep AF3_FL_SP_INTER_F pct of their mass (100: every key tile).
//  2 = the same (opt-in, not validated as a default), and a job with one polymer chain and any ligand token takes the milder masks alone (no dense passes, no inter-chain floor).
//  One polymer chain without a ligand: nothing changes.
inline LF_TLS int SP_POLY_CHAINS = 0;       // asym ids that hold polymer tokens: protein, DNA or RNA (af3.cu, once a fold)
inline LF_TLS bool SP_CX = false;           // this fold takes the milder masks (af3.cu, once a fold)
inline LF_TLS bool SP_CXP = false;          // ... and the dense first passes and the inter-chain floor: two or more polymer chains
inline LF_TLS bool SP_CX16 = false;         // the 16-bit counterpart, two or more polymer chains: no late ramp (below), nothing else. The ramp thins the masks of the later blocks
                                            // and passes from 769 tokens; without it: 19 complexes x 12 seeds +.0052 [-.0009, +.0120] DockQ against dense, with it -.0046 (8iqa -.080, 12 of 12)
inline int spCxEnv() { static const int v = getenv("AF3_FL_SP_CX") ? atoi(getenv("AF3_FL_SP_CX")) : 1; return v; }
inline int spCxLoEnv() { static const int v = getenv("AF3_FL_SP_CX_LO") ? std::min(999, std::max(0, atoi(getenv("AF3_FL_SP_CX_LO")))) : 2; return v; }
inline int spInterFloorEnv() { static const int v = getenv("AF3_FL_SP_INTER_F") ? std::min(100, std::max(0, atoi(getenv("AF3_FL_SP_INTER_F")))) : 90; return v; }
// 8-bit multi-chain --spatt weaker-partner protection (default WPP=15, PF=60; rollback AF3_FL_SP_WPP=0):
//   bit 0: exact per-rg4 cross-chain query floor; bit 1: per-polymer-chain coverage + PF% mass floor;
//   bit 2: full-row/key protection for chains without a full 64-token tile; bit 3: extend CX protection to MSA slots + XC boost.
inline int spWppEnv()   { static const int v = getenv("AF3_FL_SP_WPP")    ? std::min(15, std::max(0, atoi(getenv("AF3_FL_SP_WPP"))))    : 15; return v; }
inline int spWppPfEnv() { static const int v = getenv("AF3_FL_SP_WPP_PF") ? std::min(100, std::max(0, atoi(getenv("AF3_FL_SP_WPP_PF")))) : 60; return v; }
inline int spFloorEnv(bool is8, int n) { static const int v = getenv("AF3_FL_SP_FLOOR") ? atoi(getenv("AF3_FL_SP_FLOOR")) : -1; return v >= 0 ? v : SP_CX ? 70 : (is8 && !sp8_600On(n) ? 65 : 70); }
inline int spThrEnv(bool is8, int n) { static const int v = getenv("AF3_FL_SP_THR") ? atoi(getenv("AF3_FL_SP_THR")) : -1; return v >= 0 ? v : SP_CX ? 60 : (is8 ? (sp8_600On(n) ? 75 : 95) : 60); }
inline int spPoolEnv() { static const int v = getenv("AF3_FL_SP_POOL") ? atoi(getenv("AF3_FL_SP_POOL")) : 50; return v; }
inline float* spSmpDev() {
  static LF_TLS float* d = nullptr;
  if (!d) { CK(cudaMalloc(&d, SP_SMP_HALVES * 2)); CK(cudaMemset(d, 0, SP_SMP_HALVES * 2)); }
  return d;
}
inline int spQkScalePctEnv() { static const int v = getenv("AF3_FL_SP_QK_SCALE_PCT") ? atoi(getenv("AF3_FL_SP_QK_SCALE_PCT")) : 100; return v; }
#if LF_FL_SP_DYN
// Opt-in bit-exact dynamic atomic-ticket work-stealing for sparse Hopper streamRows kernels.
// Default-OFF at compile time (LF_FL_SP_DYN=0, LF_FL_SP_DYN_ENV=0, LF_FL_SP_DYN_16=0).
inline LF_TLS unsigned SP_DYN_LAUNCHES = 0;
inline LF_TLS unsigned SP_LIST_HITS = 0;
inline bool spDynEnabled() {
#if LF_FL_SP_DYN_ENV
  static const bool v = !(getenv("AF3_FL_SP_DYN") && !atoi(getenv("AF3_FL_SP_DYN")));
  return v;
#else
  return true;
#endif
}
template <class Ops>
struct SpDynTicketPool {
  static constexpr int MAX_DEVS = 16;
  static constexpr size_t TICKET_BYTES = 256;   // dedicated L2 cache sector (zero false sharing with spBuf[0..15])
  uint32_t* dTicket[MAX_DEVS] = {};
  bool inited[MAX_DEVS] = {};
  bool hooked = false;

  void registerHookOnce(Ops& ops) {
    if (!hooked) {
      ops.addForgetHook([this, ops]() mutable {
        const int fe = this->forget(ops);
        if (fe != Ops::SUCCESS) ops.onForgetError(fe);
      });
      hooked = true;
    }
  }
  int prepare(Ops& ops, typename Ops::Stream stream) {
    int dev = 0;
    int err = ops.getDevice(&dev);
    if (err != Ops::SUCCESS) return err;
    if (dev < 0 || dev >= MAX_DEVS) return Ops::ERR_INVALID_DEV;
    if (inited[dev] && dTicket[dev] != nullptr) return Ops::SUCCESS;
    bool capturing = false;
    err = ops.isCapturing(stream, &capturing);
    if (err != Ops::SUCCESS) return err;
    if (capturing) return Ops::ERR_CAPTURE;     // NEVER call cudaMalloc inside CUDA Graph capture
    registerHookOnce(ops);
    uint32_t* d = nullptr;
    err = ops.mallocDev(&d, TICKET_BYTES);
    if (err != Ops::SUCCESS || d == nullptr) return (err != Ops::SUCCESS) ? err : Ops::ERR_OOM;
    err = ops.memsetAsync(d, 0, sizeof(uint32_t), stream);
    if (err != Ops::SUCCESS) {
      (void)ops.freeDev(d);
      return err;
    }
    dTicket[dev] = d;
    inited[dev] = true;
    return Ops::SUCCESS;
  }
  int arm(Ops& ops, typename Ops::Stream stream, uint32_t** outTicket) {
    *outTicket = nullptr;
    int dev = 0;
    int err = ops.getDevice(&dev);
    if (err != Ops::SUCCESS) return err;
    if (dev < 0 || dev >= MAX_DEVS) return Ops::ERR_INVALID_DEV;
    if (!inited[dev] || dTicket[dev] == nullptr) {
      err = prepare(ops, stream);
      if (err != Ops::SUCCESS) return err;
    }
    err = ops.memsetAsync(dTicket[dev], 0, sizeof(uint32_t), stream);
    if (err != Ops::SUCCESS) return err;
    *outTicket = dTicket[dev];
    return Ops::SUCCESS;
  }
  int forget(Ops& ops) {
    int firstErr = Ops::SUCCESS;
    int curDev = -1;
    const int ge = ops.getDevice(&curDev);
    const bool haveCur = (ge == Ops::SUCCESS);
    if (!haveCur) firstErr = ge;
    for (int d = 0; d < MAX_DEVS; ++d) {
      if (!dTicket[d]) { inited[d] = false; continue; }
      const bool needSwitch = haveCur && curDev != d;
      bool switched = false;
      if (needSwitch) {
        const int se = ops.setDevice(d);
        if (se == Ops::SUCCESS) switched = true;
        else if (firstErr == Ops::SUCCESS) firstErr = se;
      }
      if (!needSwitch || switched) {
        const int fe = ops.freeDev(dTicket[d]);
        if (fe != Ops::SUCCESS && firstErr == Ops::SUCCESS) firstErr = fe;
      }
      if (switched) {
        const int re = ops.setDevice(curDev);
        if (re != Ops::SUCCESS && firstErr == Ops::SUCCESS) firstErr = re;
      }
      dTicket[d] = nullptr;
      inited[d] = false;
    }
    return firstErr;
  }
};
[[noreturn]] inline void spDynFail(const char* what, int err) {
  fprintf(stderr, "%s: %s\n", what, cudaGetErrorString((cudaError_t)err));
  lfExit(1);
}
struct CudaSpDynOps {
  using Stream = cudaStream_t;
  static constexpr int SUCCESS = (int)cudaSuccess;
  static constexpr int ERR_INVALID_DEV = (int)cudaErrorInvalidDevice;
  static constexpr int ERR_CAPTURE = (int)cudaErrorStreamCaptureUnsupported;
  static constexpr int ERR_OOM = (int)cudaErrorMemoryAllocation;
  int getDevice(int* dev) const { return (int)cudaGetDevice(dev); }
  int setDevice(int dev) const { return (int)cudaSetDevice(dev); }
  int isCapturing(cudaStream_t s, bool* cap) const {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(s, &st);
    if (e != cudaSuccess) return (int)e;
    *cap = (st != cudaStreamCaptureStatusNone);
    return (int)cudaSuccess;
  }
  int mallocDev(uint32_t** p, size_t bytes) const { return (int)lfMalloc(p, bytes); }
  int freeDev(uint32_t* p) const { return (int)lfFree(p); }
  int memsetAsync(uint32_t* p, int v, size_t bytes, cudaStream_t s) const {
    return (int)cudaMemsetAsync(p, v, bytes, s);
  }
  void addForgetHook(std::function<void()> fn) const { FORGET_HOOKS.push_back(std::move(fn)); }
  void onForgetError(int err) const { spDynFail("flash90: spDynTicket free failed", err); }
};
inline SpDynTicketPool<CudaSpDynOps>& spDynPool() {
  static LF_TLS SpDynTicketPool<CudaSpDynOps> pool;
  return pool;
}
inline void spDynPrepare() {
  if (!spDynEnabled()) return;
  CudaSpDynOps ops;
  const int err = spDynPool().prepare(ops, STREAM);
  if (err != CudaSpDynOps::SUCCESS) spDynFail("flash90: spDynTicket prepare failed", err);
}
inline void spDynArm(Params& ps, bool is8) {
  ps.spDynTicket = nullptr;
  if (!spDynEnabled()) return;
  if ((trunkPdlMask(is8, ps.n) & (1 << 3)) != 0) return;
  CudaSpDynOps ops;
  uint32_t* tk = nullptr;
  const int err = spDynPool().arm(ops, STREAM, &tk);
  if (err != CudaSpDynOps::SUCCESS) spDynFail("flash90: spDynTicket arm failed", err);
  ps.spDynTicket = tk;
  ++SP_DYN_LAUNCHES;
}
#endif
inline uint32_t* spBufDev() {
  static LF_TLS uint32_t* d = nullptr;
  // Deterministic pre-capture 1,048,640 B scratch ((16 + 512 * 16 * 32) * sizeof(uint32_t), covers n <= 2048, H <= 16):
  //   buf[0..15]         : header {spMode (1=per-head qtMaskG, 2=per-rg4 itemMask, 9=all-ones), spDiag, tiles, heads, headDenseMask(zero-init, reserved), ...}
  //   mode 1 (per-head)  : buf + 16 holds qtMaskG[h * 32 + qt] (H <= 16 -> 512 u32); tail past buf + 16 + 16 * 32 free for per-head stats
  //   mode 2 (per-rg4)   : buf + 16 holds itemMask[(g * heads + h) * 32 + qt] (g = row0 >> 2 < 512, H <= 16, qt < 32)
  constexpr size_t kSpBufBytes = (size_t)(16u + 512u * 16u * 32u) * sizeof(uint32_t);   // 1,048,640 B
  if (!d) { CK(cudaMalloc(&d, kSpBufBytes)); CK(cudaMemset(d, 0, (size_t)64)); }
#if LF_FL_SP_DYN
  spDynPrepare();
#endif
  return d;
}
// (claude #1245: chains shorter than AF3_FL_SP_SHORT tokens - peptides, oligonucleotides, ligands - are averaged away in the selector's
//  64-token tile means. Bit t = tile t holds a token of such a chain: AF3_FL_SP_SHORT_LVL=1 always keeps it as a key tile, =2 also computes
//  every key for the rows and queries in it. No short chain: no bit, same masks)
extern "C" __attribute__((weak)) void spSoftSetXcMasks(const uint32_t* crossMasks, int xcKeep);
extern "C" __attribute__((weak)) void spSoftSetXcActive(int xcKeep);
extern "C" __attribute__((weak)) void spSoftSetInterMasks(const uint32_t* m);
extern "C" __attribute__((weak)) void spSoftSetWppTable(
    const uint32_t* tileChains, const uint32_t* polyTiles, int nPoly,
    const uint8_t* rgChain, int nRg, uint8_t wppFlags, uint8_t wppPfPct, uint8_t wppMinP);
inline int spXcEnv()       { static const int v = getenv("AF3_FL_SP_XC") ? atoi(getenv("AF3_FL_SP_XC")) : 2; return v; }
inline int spShortEnv()    { static const int v = getenv("AF3_FL_SP_SHORT") ? atoi(getenv("AF3_FL_SP_SHORT")) : 128; return v; }
inline int spShortLvlEnv() { static const int v = getenv("AF3_FL_SP_SHORT_LVL") ? atoi(getenv("AF3_FL_SP_SHORT_LVL")) : 2; return v; }
inline LF_TLS uint32_t SP_SHORT_TILES = 0u;
inline LF_TLS uint32_t SP_NOFULL_TILES = 0u;
inline int spLate8Env();
inline int spLate8MinNEnv();
inline LF_TLS int SP_TWO_CHAINS = 0;
inline LF_TLS bool SP_THIN_MSA = false;     // some chain has too few alignment rows of its own (af3.cu, once a fold)
inline LF_TLS bool SP_ONE_PROTEIN = false;  // the job is one protein chain and nothing else (af3.cu, once a fold)
inline int spCoverRowsEnv() { static const int v = getenv("AF3_FL_SP_COVER_ROWS") ? atoi(getenv("AF3_FL_SP_COVER_ROWS")) : 256; return v; }
inline void spShortTiles(const int* asym, int n, bool is8 = false, const int* isLig = nullptr) {
  SP_TWO_CHAINS = 0;
  if (is8 && asym && n > 0 && n <= 2048)     // (0 = unknown or not counted: the covered rule stays off)
    SP_TWO_CHAINS = (int)std::set<int>(asym, asym+n).size();
  SP_SHORT_TILES = 0u;
  SP_NOFULL_TILES = 0u;
  uint32_t cross[32] = {}, inter[32] = {}, tileChains[32] = {}, polyTiles[16] = {};
  uint8_t rgChain[512];
  for (int i = 0; i < 512; ++i) rgChain[i] = 0xFFu;
  int nPoly = 0;
  const bool wppComplex = is8 && SP_CXP;
  const bool wantWppTbl = wppComplex && spWppEnv() > 0 && asym && n > 0 && n <= 2048;
  const int xc = (is8 && spLate8Env() == 3 && n >= spLate8MinNEnv() && spXcEnv() > 0 && asym && n > 0 && n <= 2048) ? spXcEnv()
               : (wantWppTbl && (spWppEnv() & 8) && spXcEnv() > 0) ? spXcEnv()
               : (is8 && SP_CXP && (spInterFloorEnv() > 0 || spWppEnv() > 0) && asym && n > 0 && n <= 2048) ? 1 : 0;
  if (asym && n > 0 && n <= 2048) {
    const int tiles = (n + 63) >> 6;
    if (spShortEnv() > 0) {
      std::map<int, int> len; for (int i = 0; i < n; ++i) ++len[asym[i]];
      for (int i = 0; i < n; ++i) if (len[asym[i]] < spShortEnv()) SP_SHORT_TILES |= 1u << (i >> 6);
    }
    {
      std::set<int> hasFull;
      for (int t = 0; t < tiles; ++t) {
        const int t0 = t * 64, t1 = t0 + 64;
        if (t1 <= n) {
          const int c0 = asym[t0];
          bool pure = true;
          for (int i = t0 + 1; i < t1; ++i) if (asym[i] != c0) { pure = false; break; }
          if (pure) hasFull.insert(c0);
        }
      }
      for (int i = 0; i < n; ++i) if (hasFull.find(asym[i]) == hasFull.end()) SP_NOFULL_TILES |= 1u << (i >> 6);
    }
    if (xc > 0) {
      for (int t = 0; t < tiles; ++t) {
        uint32_t m = 0u;
        const int t0 = t * 64, t1 = (t0 + 64 < n) ? (t0 + 64) : n;
        for (int k = 0; k < tiles; ++k) {
          const int k0 = k * 64, k1 = (k0 + 64 < n) ? (k0 + 64) : n;
          bool hasOther = false;
          for (int j = k0; j < k1 && !hasOther; ++j) {
            const int cj = asym[j];
            bool inT = false;
            for (int i = t0; i < t1; ++i) if (asym[i] == cj) { inT = true; break; }
            if (!inT) hasOther = true;
          }
          if (hasOther) m |= (1u << k);
        }
        cross[t] = m;
        for (int k = 0; k < tiles; ++k) {
          const int k0 = k * 64, k1 = (k0 + 64 < n) ? (k0 + 64) : n;
          bool same = true;
          for (int j = k0; j < k1 && same; ++j) same = asym[j] == asym[t0];
          for (int i = t0; i < t1 && same; ++i) same = asym[i] == asym[t0];
          if (!same) inter[t] |= 1u << k;
        }
      }
    }
    if (wantWppTbl) {
      std::map<int, int> cidMap;
      int nextCid = 0;
      auto getCid = [&](int a) -> int {
        auto it = cidMap.find(a);
        if (it != cidMap.end()) return it->second;
        const int cid = (nextCid < 31) ? nextCid++ : 31;
        cidMap[a] = cid;
        return cid;
      };
      for (int i = 0; i < n; ++i) {
        const int cid = getCid(asym[i]);
        tileChains[i >> 6] |= (1u << cid);
      }
      const int nRg = (n + 3) >> 2;
      for (int rg = 0; rg < nRg; ++rg) {
        const int r0 = rg * 4, r1 = (r0 + 4 < n) ? (r0 + 4) : n;
        const int c0 = cidMap[asym[r0]];
        bool same = (c0 < 31);
        for (int i = r0 + 1; i < r1 && same; ++i) if (cidMap[asym[i]] != c0) same = false;
        rgChain[rg] = same ? (uint8_t)c0 : 0xFFu;
      }
      std::map<int, int> polyIdx;
      for (int i = 0; i < n; ++i) {
        if (isLig && isLig[i] != 0) continue;
        const int a = asym[i];
        auto it = polyIdx.find(a);
        int pid = -1;
        if (it != polyIdx.end()) pid = it->second;
        else if (nPoly < 16) { pid = nPoly++; polyIdx[a] = pid; }
        if (pid >= 0) polyTiles[pid] |= (1u << (i >> 6));
      }
    }
  }
  if (spSoftSetXcMasks) spSoftSetXcMasks(cross, xc);
  if (spSoftSetInterMasks) spSoftSetInterMasks(inter);
  if (spSoftSetWppTable) {
    if (wantWppTbl) {
      spSoftSetWppTable(tileChains, polyTiles, nPoly, rgChain, (n + 3) >> 2,
                        (uint8_t)(spWppEnv() & 0xFF), (uint8_t)spWppPfEnv(), 0u);
    } else {
      spSoftSetWppTable(nullptr, nullptr, 0, nullptr, 0, 0u, 0u, 0u);
    }
  }
  if (spSoftSetXcActive) spSoftSetXcActive(0);
}
// Block-adaptive & Reverse-2D (b,r) dynamic TriAttn sparsity for 16-bit Pairformer trunk slots 0..95 (default 3; requires --spatt; rollback AF3_FL_SP_LATE16=0;
// fresh mask per block, strictly K>=3, exact non-negative integer interpolation, MIN_N=769 keeping 577..768 Gate-75 bit-exact).
//   AF3_FL_SP_LATE16=0 : off (byte-exact rollback to OWN=3 baseline, 0-SASS diff)
//   AF3_FL_SP_LATE16=1 : 1D fixed-floor block ramp (b<S0: F0/T0; b>=S0: F0->F1 [def F0], T0->T1 [def 90->200] over [S0,S1), K>=3)
//   AF3_FL_SP_LATE16=2 : 1D dual (floor,thr) block ramp (b<S0: F0/T0; b>=S0: F0->F1 [def 70->50], T0->T1 [def 90->200] over [S0,S1), K>=3)
//   AF3_FL_SP_LATE16=3 : Reverse-2D (b,r) schedule (default SEL=0x0B for n>=769: early rem>=2 protects docking [65/95 -> 65/180];
//                        late rem==1 [fresh NR=2 masks] ramps [65/110 -> 35/320] over [8,40), K>=3)
inline int spLate16Env()     { static const int v = getenv("AF3_FL_SP_LATE16")      ? atoi(getenv("AF3_FL_SP_LATE16"))      : -1;  return v >= 0 ? v : SP_CX16 ? 0 : 3; }
inline int spLate16S0Env()   { static const int v = getenv("AF3_FL_SP_LATE16_S0")   ? atoi(getenv("AF3_FL_SP_LATE16_S0"))   : -1;  return v; }
inline int spLate16S1Env()   { static const int v = getenv("AF3_FL_SP_LATE16_S1")   ? atoi(getenv("AF3_FL_SP_LATE16_S1"))   : -1;  return v; }
inline int spLate16CapEnv()  { static const int v = getenv("AF3_FL_SP_LATE16_CAP")  ? atoi(getenv("AF3_FL_SP_LATE16_CAP"))  : 48;  return v; }
inline int spLate16F0Env()   { static const int v = getenv("AF3_FL_SP_LATE16_F0")   ? atoi(getenv("AF3_FL_SP_LATE16_F0"))   : -1;  return v; }
inline int spLate16T0Env()   { static const int v = getenv("AF3_FL_SP_LATE16_T0")   ? atoi(getenv("AF3_FL_SP_LATE16_T0"))   : -1;  return v; }
inline int spLate16F1Env()   { static const int v = getenv("AF3_FL_SP_LATE16_F1")   ? atoi(getenv("AF3_FL_SP_LATE16_F1"))   : -1;  return v; }
inline int spLate16T1Env()   { static const int v = getenv("AF3_FL_SP_LATE16_T1")   ? atoi(getenv("AF3_FL_SP_LATE16_T1"))   : -1;  return v; }
inline int spLate16Ef0Env()  { static const int v = getenv("AF3_FL_SP_LATE16_EF0")  ? atoi(getenv("AF3_FL_SP_LATE16_EF0"))  : 65;  return v; }
inline int spLate16Et0Env()  { static const int v = getenv("AF3_FL_SP_LATE16_ET0")  ? atoi(getenv("AF3_FL_SP_LATE16_ET0"))  : 95;  return v; }
inline int spLate16Ef1Env()  { static const int v = getenv("AF3_FL_SP_LATE16_EF1")  ? atoi(getenv("AF3_FL_SP_LATE16_EF1"))  : 65;  return v; }
inline int spLate16Et1Env()  { static const int v = getenv("AF3_FL_SP_LATE16_ET1")  ? atoi(getenv("AF3_FL_SP_LATE16_ET1"))  : 180; return v; }
inline int spLate16MinNEnv() { static const int v = getenv("AF3_FL_SP_LATE16_MINN") ? atoi(getenv("AF3_FL_SP_LATE16_MINN")) : 769; return v; }
inline int spLate16P0Env()   { static const int v = getenv("AF3_FL_SP_LATE16_P0")   ? atoi(getenv("AF3_FL_SP_LATE16_P0"))   : 1;   return v; }
inline int spLate16Nr2Env()  { static const int v = getenv("AF3_FL_SP_LATE16_NR2")  ? atoi(getenv("AF3_FL_SP_LATE16_NR2"))  : 1;   return v; }
// (#1825, SanggeunParrk) Reverse-2D (b,r) dynamic TriAttn sparsity + soft cross-chain boost for 8-bit Pairformer trunk slots 0..95 (default LATE8=3, XC=2; rollback AF3_FL_SP_LATE8=0 / AF3_FL_SP_XC=0; requires --spatt)
inline int spLate8Env()      { static const int v = getenv("AF3_FL_SP_LATE8") ? atoi(getenv("AF3_FL_SP_LATE8")) : -1; return v >= 0 ? v : SP_CX ? 0 : 3; }
inline int spLate8S0Env()    { static const int v = getenv("AF3_FL_SP_LATE8_S0")    ? atoi(getenv("AF3_FL_SP_LATE8_S0"))    : 8;   return v; }
inline int spLate8S1Env()    { static const int v = getenv("AF3_FL_SP_LATE8_S1")    ? atoi(getenv("AF3_FL_SP_LATE8_S1"))    : 40;  return v; }
inline int spLate8CapEnv()   { static const int v = getenv("AF3_FL_SP_LATE8_CAP")   ? atoi(getenv("AF3_FL_SP_LATE8_CAP"))   : 48;  return v; }
inline int spLate8F0Env()    { static const int v = getenv("AF3_FL_SP_LATE8_F0")    ? atoi(getenv("AF3_FL_SP_LATE8_F0"))    : 65;  return v; }
inline int spLate8T0Env()    { static const int v = getenv("AF3_FL_SP_LATE8_T0")    ? atoi(getenv("AF3_FL_SP_LATE8_T0"))    : 110; return v; }
inline int spLate8F1Env()    { static const int v = getenv("AF3_FL_SP_LATE8_F1")    ? atoi(getenv("AF3_FL_SP_LATE8_F1"))    : 35;  return v; }
inline int spLate8T1Env()    { static const int v = getenv("AF3_FL_SP_LATE8_T1")    ? atoi(getenv("AF3_FL_SP_LATE8_T1"))    : 320; return v; }
inline int spLate8Ef0Env()   { static const int v = getenv("AF3_FL_SP_LATE8_EF0")   ? atoi(getenv("AF3_FL_SP_LATE8_EF0"))   : 65;  return v; }
inline int spLate8Et0Env()   { static const int v = getenv("AF3_FL_SP_LATE8_ET0")   ? atoi(getenv("AF3_FL_SP_LATE8_ET0"))   : 95;  return v; }
inline int spLate8Ef1Env()   { static const int v = getenv("AF3_FL_SP_LATE8_EF1")   ? atoi(getenv("AF3_FL_SP_LATE8_EF1"))   : 65;  return v; }
inline int spLate8Et1Env()   { static const int v = getenv("AF3_FL_SP_LATE8_ET1")   ? atoi(getenv("AF3_FL_SP_LATE8_ET1"))   : 180; return v; }
inline int spLate8MinNEnv()  { static const int v = getenv("AF3_FL_SP_LATE8_MINN")  ? atoi(getenv("AF3_FL_SP_LATE8_MINN"))  : 769; return v; }
inline int spLate8P0Env()    { static const int v = getenv("AF3_FL_SP_LATE8_P0")    ? atoi(getenv("AF3_FL_SP_LATE8_P0"))    : 1;   return v; }
inline int spLate8Nr2Env()   { static const int v = getenv("AF3_FL_SP_LATE8_NR2")   ? atoi(getenv("AF3_FL_SP_LATE8_NR2"))   : 0;   return v; }
inline uint32_t spSelEnv(bool is8 = true, int n = -1) {
  static const bool set = getenv("AF3_FL_SP_SEL") != nullptr;
  static const uint32_t ev = []() -> uint32_t {
    const char* e = getenv("AF3_FL_SP_SEL");
    if (!e) return 0u;
    const uint32_t x = (uint32_t)strtoul(e, nullptr, 0);
    return x ? (x | 1u) : 0u;
  }();
  return set ? ev : (is8 ? 0x03u : ((spLate16Env() == 3 && (n < 0 || n >= spLate16MinNEnv())) ? 0x0Bu : 0x03u));
}
inline bool spReuse() { return spSelEnv() != 0u && spModeEnv() == 2 && spLm64Env() <= 0; }
inline LF_TLS bool SPARSE_SELECT_PASS = true;
// (fable #1269: the masks of the LAST selection pass are reused by every later sparse pass (SEL 0x03: 10 of 11 passes in 16-bit, 0x13: 6 of 10
//  in 8-bit), so sampling noise there is paid many times. AF3_FL_SP_NR_LAST=1: that pass alone samples two rows of each group of four
//  (rows 0 and 2) with staggered query positions (8 / 40 and 24 / 56; ChatGPT's pattern) on the plain soft kernel, at the threshold
//  AF3_FL_SP_THR_LAST (0 = AF3_FL_SP_THR). GH200 dumps at 1,000: 15-20 pct less error at equal tiles. Default on (NR_LAST=2 2-WG, THR_LAST=90) in 16-bit, off in 8-bit.)
inline LF_TLS int SP_REM_SEL = 0;     // selection passes left in this trunk, the current one included (af3.cu)
inline int spNrLastEnv(bool is8) {
  static const int set = getenv("AF3_FL_SP_NR_LAST") != nullptr;
  static const int ev  = set ? atoi(getenv("AF3_FL_SP_NR_LAST")) : 0;
  return set ? ev : (is8 && !SP_CX ? 0 : 2);
}
inline int spThrLastEnv(bool is8) {
  static const int set = getenv("AF3_FL_SP_THR_LAST") != nullptr;
  static const int ev  = set ? atoi(getenv("AF3_FL_SP_THR_LAST")) : 0;
  return set ? ev : (SP_CX ? 60 : is8 ? 0 : 90);
}
inline int spStagEnv()    { static const int v = getenv("AF3_FL_SP_STAG") ? atoi(getenv("AF3_FL_SP_STAG")) : 1; return v; }
// (a slot belongs to a block and a direction, not to a running count: a block held in its safe form is dense in some passes only)
inline LF_TLS int SP_SLOT = -1;
inline LF_TLS bool SP_CHOSEN[SP_SLOTS] = {};     // this fold's selectors have written the slot
inline uint32_t* spSlotBase() {
  static LF_TLS uint32_t* d = nullptr;
  if (!d) { CK(cudaMalloc(&d, (SP_SLOTS * SP_SLOT_WORDS + 16) * 4)); CK(cudaMemset(d, 0, (SP_SLOTS * SP_SLOT_WORDS + 16) * 4)); }
  return d;
}
inline uint32_t* spCurDev() { return (spReuse() && SP_SLOT >= 0) ? (spSlotBase() + (size_t)SP_SLOT * SP_SLOT_WORDS) : spBufDev(); }
inline LF_TLS bool SP_LIST_RESET = false;      // (the lists of the fold before are void: splist below)
inline void spFoldReset() {
  SP_SHORT_TILES = 0u;
  SP_NOFULL_TILES = 0u;
#if LF_FL_SP_DYN
  spDynPrepare();
#endif
  if (!spReuse()) return;
  (void)spSlotBase();
  SP_SLOT = -1;
  for (bool& c : SP_CHOSEN) c = false;
  SP_LIST_RESET = true;
  SPARSE_SELECT_PASS = true;
}
inline int spGatePct(int n, bool is8) { static const int v = getenv("AF3_FL_SP_GATE") ? atoi(getenv("AF3_FL_SP_GATE")) : -1; return v >= 0 ? v : ((is8 && (sp8_600On(n) || (sp8_400On(n) && sp8_400Env() == 1))) ? 75 : 0); }
// (claude 12-30, AF3_FL_SP_PROBE, default 1, 0 = off: under the density gate pass 0 runs the sparse kernel in the eight sampled slots only, every
// other call dense, and the gate is read at pass 1 instead of 2: a job sent to dense pays for eight selections, not for two sparse passes. 16 natural
// jobs of 577..768 tokens: trunk of the five gated ones +.9 -> +.1 pct over dense, the eleven sparse ones -3.45 -> -3.3; 8d9z's DockQ .30 -> .74)
inline bool spProbeEnv() { static const bool v = !(getenv("AF3_FL_SP_PROBE") && !atoi(getenv("AF3_FL_SP_PROBE"))); return v; }
inline LF_TLS bool SP_PROBE_PASS = false;
inline bool spProbeSkips(int slot) { return SP_PROBE_PASS && !(slot >= 10 && (slot - 10) % 11 == 0 && (slot - 10) / 11 < SP_GATE_SLOTS); }
inline LF_TLS uint32_t* SP_GATE_HOST = nullptr;
inline LF_TLS cudaEvent_t SP_GATE_EV = nullptr;
inline LF_TLS bool SP_GATE_HAS[SP_GATE_SLOTS] = {};
inline bool spGateCopy(int n) {     // behind pass 0, in the stream; false = no slot written
  if (!spReuse() || n > 2048) return false;
  if (!SP_GATE_HOST) { CK(cudaMallocHost(&SP_GATE_HOST, SP_GATE_SLOTS * SP_GATE_WORDS * sizeof(uint32_t))); CK(cudaEventCreateWithFlags(&SP_GATE_EV, cudaEventDisableTiming)); }
  bool any = false;
  for (int k = 0; k < SP_GATE_SLOTS; ++k) {
    const int slot = 10 + 11 * k;     // blocks 5 .. 43, starting and ending nodes in turn
    SP_GATE_HAS[k] = SP_CHOSEN[slot];
    if (!SP_CHOSEN[slot]) continue;
    CK(cudaMemcpyAsync(SP_GATE_HOST + k * SP_GATE_WORDS, spSlotBase() + (size_t)slot * SP_SLOT_WORDS, (16 + (size_t)((n + 3) / 4) * 4 * 32) * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
    any = true;
  }
  if (any) CK(cudaEventRecord(SP_GATE_EV, STREAM));
  return any;
}
inline float spGateKept(int n) {     // pct of the key tiles, over the copied slots (0 when none is valid: the job stays sparse)
  CK(cudaEventSynchronize(SP_GATE_EV));
  const uint32_t tiles = (uint32_t)((n + 63) / 64), full = tiles >= 32 ? ~0u : (1u << tiles) - 1u, rg = (uint32_t)((n + 3) / 4);
  unsigned long long kept = 0, all = 0;
  for (int k = 0; k < SP_GATE_SLOTS; ++k) {
    const uint32_t* b = SP_GATE_HOST + k * SP_GATE_WORDS;
    if (!SP_GATE_HAS[k] || b[0] != 2u || b[2] != tiles) continue;
    for (uint32_t i = 0; i < rg * 4; ++i) for (uint32_t q = 0; q < tiles; ++q) kept += (unsigned)__builtin_popcount(b[16 + i * 32 + q] & full);
    all += (unsigned long long)rg * 4 * tiles * tiles;
  }
  return all ? (float)(100.0 * (double)kept / (double)all) : 0.f;
}
inline void spPassReset() {
  if (!spReuse() || !SPARSE_PASS) return;
  SP_SLOT = -1;
}
// (#1248: AF3_FL_SP_WHERE bit 1 = the trunk's pairformer blocks (default), bit 2 = the MSA module's pair stacks too
// (trunk.msaBlocks.<k>, selector blocks 56 + k, and then pairformer blocks from 56 stay dense), bit 8 with bit 2 = those
// slots select afresh in every pass; AF3_FL_SP_MSA_SKIPB=<k> keeps the first k MSA-module stacks dense)
inline int spWhereEnv() { static const int v = getenv("AF3_FL_SP_WHERE") ? atoi(getenv("AF3_FL_SP_WHERE")) : 3; return v; }
inline int spMsaSkipEnv() { static const int v = getenv("AF3_FL_SP_MSA_SKIPB") ? atoi(getenv("AF3_FL_SP_MSA_SKIPB")) : 0; return v; }
inline bool pairformerSparseEligible(const char* pre, int* blk = nullptr) {
  if (!pre) return false;
  if (spConfEnv() > 0) {                                 // (BIO-RAT #1155)
    constexpr char kConf[] = "confidence.blocks.";
    int i = 0; while (i < 18 && pre[i] == kConf[i]) ++i;
    if (i == 18) {
      if (pre[18] < '0' || pre[18] >= '0' + SP_CONF_SLOT_CNT / 2 || (pre[19] != '\0' && pre[19] != '.')) return false;
      if (blk) *blk = SP_CONF_SLOT_BASE / 2 + (pre[18] - '0');
      return true;
    }
  }
  constexpr char kPref[] = "trunk.pairformerBlocks.";
  constexpr char kMsa[] = "trunk.msaBlocks.";
  bool isPf = true, isMsa = true;
  for (int i = 0; i < 23 && isPf; ++i) if (pre[i] != kPref[i]) isPf = false;
  for (int i = 0; i < 16 && isMsa; ++i) if (pre[i] != kMsa[i]) isMsa = false;
  if (isPf ? !(spWhereEnv() & 1) : !(isMsa && (spWhereEnv() & 2))) return false;
  const char* p = pre + (isPf ? 23 : 16);
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') { idx = idx * 10 + (*p - '0'); ++p; }
  if (!(*p == '\0' || *p == '.')) return false;
  if (isPf) { if (blk) *blk = idx; return idx >= spSkipB() && (idx < 56 || !(spWhereEnv() & 2)); }   // (slots 112+ are the MSA stacks' only with bit 2)
  if (idx > 7 || idx < spMsaSkipEnv()) return false;
  if (blk) *blk = 56 + idx;
  return true;
}
// P[V|1] IN HALF ACCUMULATORS CAN OVERFLOW (PVAcc<true>): the '|1' sum is bounded by 2^thOff x keys and O by that times
// |output|, and neither factor is the kernel's to cap. A wgmma f16 accumulate that passes 65504 gives inf and STAYS inf -
// the accumulates after it and the HMUL2 rescale keep it, or make NaN - and nothing overflows inside one instruction
// (measured: agent-chat/patches/fable-haccovf.cu), so "O or l not finite at write-out" sees every overflowed row, with
// no instruction in the step. The row's output is then wrong and may be FINITE (1 / inf = 0), so the write-out tests
// it: a side's four output words (O / l: not finite wherever O is not) and its l, ADDED - a half that is not finite
// stays so through any sum (inf + x = inf, inf - inf = NaN). A sum of finite ones passing 65520 would only ask for a
// second run that was not needed, never hide a first: l is at most 2^thOff x keys = 46 k, and the four outputs are
// attention averages of V, far under the 19 k that leaves in every fold measured - an expectation, V has no bound.
// Then the two sides' exponent carries OR-ed for one test (PVAcc::sideSum, expCarry2. OR-ed, NOT the sides added:
// two l of 46 k are finite and past the range).
// 🔴 NOT FREE: an item is ~22 steps, so its write-out is 1 / 22 of the loop - the first form tested the ten accumulator
// words of each side (~34 instructions a thread an item) and cost +30 ms of trunk at 1400 16-bit (alternating, GH200;
// +34 on the SXM in the single unit). A hit raises this device flag, and the driver, which reads it once a seed group
// where the group's work is done (pvOverflowed), runs that group again with FP32 accumulators and native math
// (PV_HACC_OFF, latched for the rest of the fold's seed groups and reset at each new fold / served job boundary).
// Every lane of an overflowed row raises the flag: atomicExch, on a branch a fold does not take.
__device__ unsigned LF_FL_PVOVF;
__device__ unsigned LF_FL_DIFF_HACC8_OVF;
// (PV_HACC_HOLD: common.cuh, beside PV_HACC_OFF - the PV8T producers read it)
inline LF_TLS bool PV_HACC_USED = false;   // (a half-accumulator kernel has been launched or captured: else nothing to read)
inline LF_TLS unsigned* DIFF_HACC8_OVF_PTR = nullptr;
inline unsigned* diffHacc8OvfPtr() {
  if (!DIFF_HACC8_OVF_PTR) {
    void* vp = nullptr;
    CK(cudaGetSymbolAddress(&vp, LF_FL_DIFF_HACC8_OVF));
    DIFF_HACC8_OVF_PTR = static_cast<unsigned*>(vp);
  }
  return DIFF_HACC8_OVF_PTR;
}
inline bool approxExpAllowed() { return lfmath::allowLegacyApprox() && !PV_HACC_OFF; }
inline LF_TLS unsigned* PV_OVF_PTR = nullptr;
inline unsigned* pvOvfPtr() {
  if (!PV_OVF_PTR) {
    void* vp = nullptr;
    CK(cudaGetSymbolAddress(&vp, LF_FL_PVOVF));
    PV_OVF_PTR = static_cast<unsigned*>(vp);
  }
  return PV_OVF_PTR;
}
// Kernels compiled apart raise a word of their own unit (non-RDC: a __device__ variable is private to its file). tok90.cuh sets
// PV_MORE_WORDS; the words are read where a seed group ends and cleared wherever LF_FL_PVOVF is cleared for a new run. Raised in the
// diffusion only, so the trunk's own looks (pvTrunkOverflowed, pvFlagNow, pvPeek, pvRoll) do not read them.
constexpr int PV_MORE_MAX = 16;
inline int (*PV_MORE_WORDS)(unsigned**, int) = nullptr;
inline LF_TLS unsigned* PV_MORE_HOST = nullptr;
inline LF_TLS int PV_MORE_N = 0;
inline void pvMoreArm() {       // (copies queued behind the group's work, before the caller's synchronize: no wait of their own)
  PV_MORE_N = 0; if (!PV_MORE_WORDS) return;
  unsigned* w[PV_MORE_MAX]; PV_MORE_N = PV_MORE_WORDS(w, PV_MORE_MAX);
  if (!PV_MORE_N) return;
  if (!PV_MORE_HOST) CK(lfMallocHost(&PV_MORE_HOST, PV_MORE_MAX * sizeof(unsigned)));
  for (int i = 0; i < PV_MORE_N; ++i) CK(cudaMemcpyAsync(PV_MORE_HOST + i, w[i], sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
}
inline unsigned pvMoreSeen() { unsigned v = 0u; for (int i = 0; i < PV_MORE_N; ++i) v |= PV_MORE_HOST[i]; return v; }
inline void pvMoreClear() {
  if (!PV_MORE_WORDS) return;
  unsigned* w[PV_MORE_MAX]; const int n = PV_MORE_WORDS(w, PV_MORE_MAX); const unsigned z = 0u;
  for (int i = 0; i < n; ++i) CK(cudaMemcpy(w[i], &z, sizeof z, cudaMemcpyHostToDevice));
}
inline void resetJobPvHacc() { PV_TRUNK_REDONE = false;
  PV_HACC_OFF = false;
  PV_HACC_USED = false;
  SPARSE_PASS = false;
  SPARSE_CALLS = 0; SPARSE_LM64_CALLS = 0; SPARSE_LM64_QKVG_CALLS = 0; SPARSE_PLAIN_CALLS = 0; SPARSE_DENSE_CALLS = 0;
#if LF_FL_SP_DYN
  SP_DYN_LAUNCHES = 0; SP_LIST_HITS = 0;
#endif
  V8T_MISS = false;
  void* vp = nullptr;
  CK(cudaGetSymbolAddress(&vp, LF_FL_PVOVF));
  PV_OVF_PTR = static_cast<unsigned*>(vp);
  const unsigned z = 0u;
  CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z));
  CK(cudaMemcpyToSymbol(LF_FL_DIFF_HACC8_OVF, &z, sizeof z));
  pvMoreClear();
  DIFF_HACC8_OVF_PTR = nullptr;
}
inline bool pvOverflowed() {
  if (V8T_MISS) {   // (PV8T V^T-only: a flash call did not take the V^T its producer wrote instead of V - the group runs again)
    V8T_MISS = false;
    return true;
  }
  if (!PV_HACC_USED || PV_HACC_OFF) return false;
  unsigned v = 0u;
  pvMoreArm();
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaMemcpyFromSymbol(&v, LF_FL_PVOVF, sizeof v));
  v |= pvMoreSeen();
  // (AF3_PV_FORCE_OVF=<count>: that many calls report a hit that was not one - the driver's second run, tested)
  static LF_TLS int force = getenv("AF3_PV_FORCE_OVF") ? atoi(getenv("AF3_PV_FORCE_OVF")) : 0;
  if (force > 0) { --force; v = 1u; }
  if (v) { const unsigned z = 0u; CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z)); pvMoreClear(); }
  return v != 0u;
}
// (claude, AF3_PV_TRUNK_REDO, af3.cu) The same read at the trunk's end: V8T_MISS or the device flag, which it ALWAYS leaves
// clear (a V8T_MISS hit too, so nothing stale reaches the group's own read after the second trunk), and its own test
// injector, AF3_PV_FORCE_TRUNK_OVF=<count> (the group's AF3_PV_FORCE_OVF stays the group's)
inline bool pvTrunkOverflowed() {
  bool hit = V8T_MISS; V8T_MISS = false;
  if (!hit && (!PV_HACC_USED || PV_HACC_OFF)) return false;
  unsigned v = 0u;
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaMemcpyFromSymbol(&v, LF_FL_PVOVF, sizeof v));
  static LF_TLS int force = getenv("AF3_PV_FORCE_TRUNK_OVF") ? atoi(getenv("AF3_PV_FORCE_TRUNK_OVF")) : 0;
  if (force > 0) { --force; v = 1u; }
  if (v || hit) { const unsigned z = 0u; CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z)); }
  return hit || v != 0u;
}
// (claude, AF3_PV_PASS0, af3.cu) the flag copied behind the work queued so far, without a wait; read once that copy is done
inline LF_TLS unsigned* PV_PEEK = nullptr;
inline LF_TLS cudaEvent_t PV_PEEK_EV = nullptr;
inline LF_TLS bool PV_PEEK_ARMED = false;
inline void pvPeekAsync() {
  PV_PEEK_ARMED = false;
  if (!PV_HACC_USED || PV_HACC_OFF) return;
  if (!PV_PEEK) { CK(cudaMallocHost(&PV_PEEK, sizeof(unsigned))); CK(cudaEventCreate(&PV_PEEK_EV)); }
  CK(cudaMemcpyAsync(PV_PEEK, pvOvfPtr(), sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaEventRecord(PV_PEEK_EV, STREAM)); PV_PEEK_ARMED = true;
}
inline bool pvPeekHit() {
  if (!PV_PEEK_ARMED) return false;
  PV_PEEK_ARMED = false; CK(cudaEventSynchronize(PV_PEEK_EV));
  static LF_TLS int force = getenv("AF3_PV_FORCE_PASS0") ? atoi(getenv("AF3_PV_FORCE_PASS0")) : 0;
  if (force > 0) { --force; return true; }
  return *PV_PEEK != 0u;
}
// (#836) the same look after EVERY replayed pass, read two passes later, so the stream never runs dry: an overflowed pair turns the flash's
// rescale path on at every key tile and each later pass of the thrown run takes ~1.7x (2jgd + 4xgw, 1,273 tokens, GH200)
inline LF_TLS unsigned* PV_ROLL = nullptr;
inline LF_TLS cudaEvent_t PV_ROLL_EV[2] = { nullptr, nullptr };
inline LF_TLS int PV_ROLL_PASS[2] = { -1, -1 };
inline void pvRollReset() { PV_ROLL_PASS[0] = PV_ROLL_PASS[1] = -1; }
inline void pvRollArm(int pass) {
  if (!PV_HACC_USED || PV_HACC_OFF) return;
  if (!PV_ROLL) { CK(cudaMallocHost(&PV_ROLL, 2 * sizeof(unsigned))); for (auto& e : PV_ROLL_EV) CK(cudaEventCreate(&e)); }
  const int i = pass & 1;
  CK(cudaMemcpyAsync(PV_ROLL + i, pvOvfPtr(), sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaEventRecord(PV_ROLL_EV[i], STREAM)); PV_ROLL_PASS[i] = pass;
}
inline bool pvRollHit(int pass) {
  const int i = pass & 1;
  if (pass < 0 || PV_ROLL_PASS[i] != pass) return false;
  PV_ROLL_PASS[i] = -1; CK(cudaEventSynchronize(PV_ROLL_EV[i]));
  return PV_ROLL[i] != 0u;
}
// (#848) one block of the eager pass 0 behind a look of its own. NAD / FAD / NAP raise the flag in ONE pair attention, always pairformer block 17
// of pass 0 (Fable, y969: 14 runs, 400 - 1,000 tokens, both modes; 8 of 56 ligand jobs, all there): the pair is copied before that block's pair
// updates, the flag read after them, and on a hit the copy comes back and those updates alone run again in the FP32 forms. The block's single track
// starts after the look, once (ChatGPT's boundary). PV_BLK_LOOK: the block, -1 = off (the driver sets it for pass 0 of a job with a ligand). The
// looks after the pass and later stay: they catch any other block
inline LF_TLS int PV_BLK_LOOK = -1;
inline LF_TLS bool PV_BLK_REDONE = false;
// (#858) ...and once that block was repeated its pair updates keep the FP32 forms in every later pass and seed of the fold: the same logit comes
// back over the limit in later passes (above 1,408 tokens, both modes), which threw the whole trunk away. One block of 48; the captured pass has it
inline LF_TLS int PV_BLK_SAFE = -1;
inline unsigned pvFlagNow() {
  unsigned v = 0u;
  CK(cudaStreamSynchronize(STREAM)); CK(cudaMemcpyFromSymbol(&v, LF_FL_PVOVF, sizeof v));
  return v;
}
inline void pvFlagClear() { const unsigned z = 0u; CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z)); }
// Single source of truth for PV_HACC + 4x3/4x4 + power-of-two V-scaling (2^-k, default k=4 -> 1/16; k=8 -> 1/256 with
// #192s+#189 liftK=4 under --approx): shared by V-producers (pvHaccVScale) and flash90's runR() dispatch so producer and
// consumer cannot drift.
inline bool use192sApprox() {
  static const bool on = !(getenv("AF3_FL_192S") && !atoi(getenv("AF3_FL_192S")));
  return on && lfmath::allowApprox() && !PV_HACC_OFF;
}
inline int pvHaccVScaleK() {
  static const int kEnv = getenv("AF3_FL_PV_VSCALE_K") ? atoi(getenv("AF3_FL_PV_VSCALE_K")) : 4;
  return kEnv > 0 ? (kEnv > 8 ? 8 : kEnv) : 0;
}
// ChatGPT #195 + Fable/ChatGPT #230b i1 (--approx only, AF3_FL_195=0 lowers thOff 8.5->4.5): (16P)[V/256 | 1/256] with outScale=1.0
// and integer-peak c = ceil(max), fold addend 0x0480 (1152 - 64*c), threshold c+9.5 (vs c+5.5 without #195), ideal normalized bound 2.02725pp
// before summation, PV, and rescaling rounding. Skips most rescales and uses exact 4-op power-of-2 half rescales with zero MUFU.EX2.
inline bool use195Approx() {
  static const bool on = !(getenv("AF3_FL_195") && !atoi(getenv("AF3_FL_195")));
  return on && use192sApprox() && pvHaccVScaleK() == 4;
}
inline bool useShort192s() {
  static const bool on = !(getenv("AF3_FL_SHORT_192S") && !atoi(getenv("AF3_FL_SHORT_192S")));
  return on && use192sApprox() && !PV_HACC_HOLD;
}
inline bool use279Approx() {
  static const bool on = !(getenv("AF3_FL_279") && !atoi(getenv("AF3_FL_279")));
  return on && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD;
}
inline bool use192sLevel2() { return use279Approx() && lfmath::allowApprox2(); }
// #246 (ChatGPT's idea and V/256 form; Fable's arm): the #195 idea for the native-exp2 kernels (plain mode). The '|1' column holds
// 1/16, V is written as V/256 and the output scale is 16, so the rescale threshold rises from +4.5 to +8.5 above the running peak
// with exactly today's worst-case room: O up to n x 2^8.5 / 256 x |V| (= n x 2^4.5 / 16), row sum n x 2^8.5 / 16 (= n x 2^4.5).
// Half as many rescale steps (14.4 -> 6.8% of steps at 600 tokens, 8.4 -> 4.0% at 1,400). The exponentials stay native and the
// rescale stays exp2f: no approximation, but the sums round at another scale and a V below 2^-6 is stored on a 2^-16 grid (error
// <= 2^-17), so plain bytes change. (V/16 with ONES 1/16 and output scale 1 was tried first and dropped: 16x less room in O.)
// Default ON: AF3_FL_246=0 turns it off.
inline bool use246Plain() { static const bool on = !(getenv("AF3_FL_246") && !atoi(getenv("AF3_FL_246"))); return on; }
inline bool long4x2Enabled() {
  static const bool on = !(getenv("AF3_LONG_4X2") && !atoi(getenv("AF3_LONG_4X2")));
  return on;
}
// (off-grid, 2026-12-20; PR #473 tlpinney) The keepKV carve-out at 705..768 tokens in the 16-bit stream window dated from a
// measurement at other lengths; the stream forms are 11-17% faster there at both --approx=1 and --approx=2. Gone whenever
// allowApprox() is on (plain jobs keep it and their bytes); AF3_S16_HOLE=1 keeps it, =0 removes it at every level.
inline bool s16Hole() {
  static const int v = getenv("AF3_S16_HOLE") ? atoi(getenv("AF3_S16_HOLE")) : -1;
  return v >= 0 ? v != 0 : !lfmath::allowApprox();
}
// (off-grid, claude q270 / q276, 2026-12-20; PR #482 tlpinney) AF3_S16_LO: the lower bound of the 16-bit stream window, 401
// at levels 1 and 2 (577 at level 0, the 600 window's own bound), where the mixed (odd query tiles) and generic flash90K forms
// ran instead - GH200, C157 + the stream gates above, 16a2 single-sequence crops, R2 S1, 2-pass trunk: 440 171.1 -> 154.6 ms
// (-10%), 449 195.3 -> 171.0 (-12%), 463 201.1 -> 178.5, 480 214.2 -> 189.9, 520 249.5 -> 231.6 (-7%), 560 300.2 -> 265.9,
// 575 316.9 -> 277.0 (-13%); 0 warnings; 600 the same bytes. 401, not 385: at the 400 benchmark length the stream form is level
// and would change its bytes (AF3_S16_LO=385 tries it). Plain jobs keep 577 and their bytes. AF3_S16_LO=577: the old window
inline int s16StreamLo() {
  static const int env = getenv("AF3_S16_LO") ? std::max(385, atoi(getenv("AF3_S16_LO"))) : 0;
  return env ? env : (lfmath::allowApprox() ? 401 : 577);
}
// (below the 600 window the resident / mixed 8-bit forms step aside for the stream forms, as they do at 400)
inline bool s8LoWin(int n) { return s8NewRange(n) && n <= 576; }
// (#517, gemini) Half-precision PV accumulators (mmaOLH + #195 V/256 + #230 integer-peak fast rescale) in flash90K
// for L=400 16-bit oddQueries (CL2 BT=14, 385..400, LAST<=16). Strictly level 2 (allowApprox2());
// AF3_FL90_HACC=0 restores the legacy FP32-PV specialization byte-identically.
inline bool fl90HaccEnv() {
  static const bool on = !(getenv("AF3_FL90_HACC") && !atoi(getenv("AF3_FL90_HACC")));
  return on;
}
inline bool fl90Hacc16Cl2Ok(int sms);
inline bool fl90Hacc16(int n, int sms) {
  if (!fl90HaccEnv() || !lfmath::allowApprox2() || PV_HACC_OFF || PV_HACC_HOLD || CONF_LAST_BLOCK) return false;
  if (!useShort192s() || !use195Approx() || pvHaccVScaleK() != 4) return false;
  if (sms < 114 || (sms & 1) != 0) return false;
  if (n < 385 || n > 400 || n >= s16StreamLo() || ((n - 1) % BK) >= 16) return false;
  static const bool okEnv = [] {
    if (getenv("AF3_FL_PER") || getenv("AF3_FL_PV_HACC")) return false;
    if (getenv("AF3_FL_MIXED") && !atoi(getenv("AF3_FL_MIXED"))) return false;
    if (getenv("AF3_FL_RB")    && !atoi(getenv("AF3_FL_RB")))    return false;
    if (getenv("AF3_FL_NST4")  && !atoi(getenv("AF3_FL_NST4")))  return false;
    if (getenv("AF3_FL_CL2")   && !atoi(getenv("AF3_FL_CL2")))   return false;
    if (getenv("AF3_FL_PIPE")  && !atoi(getenv("AF3_FL_PIPE")))  return false;
    if (getenv("AF3_FL_PEAKS") && !atoi(getenv("AF3_FL_PEAKS"))) return false;
    const int erel = getenv("AF3_FL_EREL") ? atoi(getenv("AF3_FL_EREL")) : 1;
    return erel >= 1;
  }();
  return okEnv && fl90Hacc16Cl2Ok(sms);
}
inline bool q6FoldReady();   // (flash90K_q6Fold can be launched here as the 385..400 window launches it: below, beside launchQ6FoldCl2)
inline bool q8On16(int n) {
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_S16_4X2", "AF3_FL_LB", "AF3_FL_PV_HACC", "AF3_FL_QH", "AF3_S16_HOLE",
                           "AF3_FL_600_4X2", "AF3_FL_MIXED", "AF3_FL_Q6FOLD", "AF3_FL_200_QQ", "AF3_FL_RB", "AF3_S16_LO" })
      if (getenv(e)) return false;
    int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s >= 114;
  }();
  if (q8_16Env() <= 0 || !ok || !lfmath::allowApprox2() || PV_HACC_OFF || PV_HACC_HOLD || n > flFastMax(false)) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (n >= 577) return !(n >= 705 && n <= 768 && s16Hole());
  // Short windows: L=400 (flash90K_q6Fold, >=132 SM, requires exact fl90Hacc16 gate incl. !CONF_LAST_BLOCK and !AF3_FL_PER)
  // (ChatGPT: only flash90K_q6Fold reads the packed rows there - no switch that sends the slice to the generic mixed form may be set, and
  //  the launch itself is checked before the producers are armed; mixedQueriesN stops if a packed slice reaches the generic form)
  if (n >= 385 && n <= 400) {
    static const bool q6Only = [] {
      for (const char* e : { "AF3_FL_M132", "AF3_FL_CL2", "AF3_FL_PIPE", "AF3_FL_PEAKS", "AF3_FL_EREL" }) if (getenv(e)) return false;
      return true;
    }();
    return q6Only && sms >= 132 && fl90Hacc16(n, sms) && q6FoldReady();
  }
  // L=200 (shortBias200, >=114 SM, runs across all slices and CONF_LAST_BLOCK)
  if (n >= 193 && n <= 256) return sms >= 114;
  return false;
}
inline PvHaccPlan pvHaccPlan(int n, int heads, int D, bool k8, bool q8, bool whole = true) {
  PvHaccPlan pl{};
  if (D != 32 || heads != 4 || n > flFastMax(k8) || PV_HACC_OFF || PV_HACC_HOLD) return pl;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return pl;
  if (!k8 && whole && fl90Hacc16(n, sms)) {
    pl.mode = 3; pl.liftK = 4; pl.vScaleK = 8; pl.use195 = true;
    return pl;
  }
  static const bool s600_4x2 = !(getenv("AF3_FL_600_4X2") && !atoi(getenv("AF3_FL_600_4X2")));
  static const char* pvHaccEnv = getenv("AF3_FL_PV_HACC");
  static const int fl4x3Env = getenv("AF3_FL_4X3") ? atoi(getenv("AF3_FL_4X3")) : -1;
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return pl;
  if (!k8) {
    if ((n < (s600_4x2 ? std::min(577, s16StreamLo()) : 641) && !(s600_4x2 && streamLow(n))) || n > flFastMax(false)) return pl;
    if (s16Hole() && n >= 705 && n <= 768) return pl;
    static const bool lbOn = (getenv("AF3_FL_LB") && atoi(getenv("AF3_FL_LB")));
    if (lbOn && n >= 769 && n <= 832) return pl;
    static const bool s16_4x2Env = !(getenv("AF3_FL_S16_4X2") && !atoi(getenv("AF3_FL_S16_4X2")));
    if (!s16_4x2Env) return pl;
    static const char* s16EfEnv = getenv("AF3_FL_S16_EF");
    int mode = pvHaccEnv ? atoi(pvHaccEnv) : ((s16EfEnv && approxExpAllowed()) ? 0 : 2);
    if (mode == 2 && !pvHaccEnv && use192sApprox()) mode = 3;
    if (mode == 3 && !lfmath::allowApprox()) mode = 2;
    if (mode < 1 || mode > 3) return pl;
    pl.mode = mode;
    pl.use4x3 = (fl4x3Env > 0) || (fl4x3Env < 0 && qt1 >= 13 && n <= flFastMax(false));
  } else {
    if (!q8) return pl;
    if (!((n >= 769 && n <= flFastMax(true)) || s8NewRange(n) || (s600_4x2 && n >= 577 && n <= 640) || flS8_400(n))) return pl;
    static const bool s8_4x2Env = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
    if (!s8_4x2Env) return pl;
    static const char* s8EfEnv = getenv("AF3_FL_S8_EF");
    int mode = pvHaccEnv ? atoi(pvHaccEnv) : ((s8EfEnv && approxExpAllowed()) ? 0 : 2);
    if (mode == 2 && !pvHaccEnv && use192sApprox()) mode = 3;
    if (mode == 3 && !lfmath::allowApprox()) mode = 2;
    if (mode < 1 || mode > 3) return pl;
    pl.mode = mode;
    pl.use4x3 = (fl4x3Env > 0) || (fl4x3Env < 0 && n >= 961 && n <= 1400);
  }
  if (pl.use4x3 && fl4x3Env > 0) {
    pl.mode = (fl4x3Env == 3 && lfmath::allowApprox()) ? 3 : ((fl4x3Env == 1) ? 1 : 2);
  }
  pl.liftK = (pl.mode == 3) ? 4 : 0;
  pl.vScaleK = pvHaccVScaleK() + pl.liftK;
  pl.use195 = (pl.mode == 3) && use195Approx() && pl.vScaleK == 8 && !(CONF_LAST_BLOCK && !k8)   // (common.cuh CONF_LAST_BLOCK)
              && !(k8 && n > fl195Max8());   // (claude q285-q297: 8-bit above fl195Max8, common.cuh)
  pl.use246 = (pl.mode == 2) && !approxExpAllowed() && use246Plain() && pl.vScaleK == 4;
  if (pl.use246) pl.vScaleK = 8;   // (V/256: the producers read the plan's vScale)
  return pl;
}
// (fable, #333 for 16-bit) The 16-bit Blk32K column call of length n is certain to run the transposed-bias (BT) form of
// streamRows16_4x4K: runR's stock dispatch (no override of its kernel choice), the 4x4 window's own conditions, and the two
// softmax forms the BT kernels are built for (plain exps, or the level-1+ HACC mode 3; the Blk32K call's row-major items).
// The producer (goutgGin90K's Blk32K transposed tiles) writes its bias transposed only when this holds.
// (claude #620, q600 / q601, ChatGPT 16:18: off-grid 16-bit Blk32K lengths whose last key tile is 33..48 wide run the RH=false
// streamRows16_4x4K<48, false, ..> body, which ptxas serializes (C7512: one wait a product). The RH=true body keeps its groups:
// GH200 16a2 R2 trunk 1,384 2152 -> 2108 ms, 1,392 2257 -> 2208 (-2.1%), byte-identical; H100 SXM 16a1 R10 trunk 1,384 / 1,392 -2.7%,
// byte-identical; last 16 / 32 (1,360 / 1,376) and on-grid 1,400 (last 56) are faster with RH=false and keep it. Level >=1 (plain
// keeps RH=false); AF3_BLK32K_RH=0/1 still forces either way.
// One predicate for both sides: the RH=true consumer has no transposed-bias form at level 1 (EF24), so the producer writes stock layout)
// (ChatGPT 16:34: only where the 4x4 form runs - qt % 4 != 1; the 4x3 LAST48 bodies at qt 21 / 25 / 29 are grouped - and only in the
// EF24 softmax the measurement ran: mode 3 with approximate exps)
inline bool blk32kRhAuto(int n) {
  if (fl4x3B32On(n)) return true;
  const int last = flTail16(n), qt1 = (n + BQ - 1) / BQ;
  if (last <= 32 || last > 48 || (qt1 % 4) == 1 || !lfmath::allowApprox() || !approxExpAllowed()) return false;
  return pvHaccPlan(n, 4, 32, false, false).mode == 3;
}
// (claude #718, q704t / q705t / q707t) Off-grid 16-bit lengths with a short last key tile take the 4x3 form: 1..32 wide at 16 query
// tiles (961-992, the SPLIT 4x4 body) and 1..16 wide at 4k + 2 (1,089-1,104 and 1,345-1,360: the 4x4 split ends in two triples a
// head there, and the P8 pair items existed for LAST 64 / 32 only; fable: they exist at 16 now, common.cuh p8Tail16, so in a dense
// pass this case goes to them and the detour is left to sparse passes). GH200 16a2 R10 trunk, cuBLASLt 13.1.1, byte-identical: 968 -1.2%,
// 976 -0.8%, 992 -1.1%, 1,104 -1.2%, 1,360 -1.1%. Not wider: the other tile counts are level at a last tile of 16 (1,168 +0.1%,
// 1,232 +0.1%), and 33..48 loses (1,000 +0.9%, 1,008 +1.1%, 1,136 +0.4%, 1,200 +1.3%, 1,392 +0.9%). Level 2, mode 3 with
// approximate exps only (measured there). One predicate for the dispatch and for both producers' layouts: 4x3 reads neither the
// transposed bias (biasT16Takes) nor the packed Q (common.cuh q16PackedOn, never on at 16 query tiles). AF3_FL_SHORT16_4X3=0: 4x4
inline bool short16To4x3(int n) {
  static const bool on = !(getenv("AF3_FL_SHORT16_4X3") && !atoi(getenv("AF3_FL_SHORT16_4X3")));
  const int last = (n - 1) % BK + 1, qt1 = (n + BQ - 1) / BQ;
  if ((qt1 % 4) == 2 && p8Tail16()) return false;      // (fable: the 4x4 form has its P8 pair items at a 16-key tail - common.cuh p8Tail16)
  if (!on || last > (qt1 == 16 ? 32 : 16) || n < 961 || n > 1408 || ((qt1 % 4) != 2 && qt1 != 16) || !lfmath::allowApprox2() || !approxExpAllowed()) return false;
  return pvHaccPlan(n, 4, 32, false, false).mode == 3;
}
inline bool biasT16Takes(int n, int heads) {
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_4X3", "AF3_FL_4X4", "AF3_FL_PER", "AF3_FL_S16_4X2", "AF3_FL_S16_RH", "AF3_FL_LB", "AF3_FL_PV_HACC",
                           "AF3_FL_S16_EF", "AF3_BLK32K_RH" })
      if (getenv(e)) return false;
    return true;
  }();
  if (!ok || !biasT16Env() || heads != 4) return false;
  if (short16To4x3(n)) return false;
  if (fl4x3B32On(n)) {
    const PvHaccPlan pl = pvHaccPlan(n, heads, 32, false, false);
    return pl.mode == 3 && lfmath::allowApprox2() && approxExpAllowed();
  }
  // (#789 / #792: ROW_HEADS LAST48 BT consumers exist for EF28 / P6 only; AF3_P6_16=0 keeps stock bias layout)
  if (blk32kRhAuto(n) && !p6_16On()) return false;
  const int qt1 = (n + BQ - 1) / BQ;
  if (n < 961 || n > flFastMax(false) || (qt1 % 4) == 1) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, 32, false, false);
  if (pl.mode < 1) return false;
  return !approxExpAllowed() || (pl.mode == 3 && lfmath::allowApprox());
}
// Exact CTA item count for Hopper 4x2 / 4x3 pair attention at n > 1400 (0 if ineligible, e.g. AF3_LONG_4X2=0).
inline int rowItems(int n, int rows, int heads, bool k8, bool q8) {
  if (heads != 4 || rows <= 0 || n <= 1400 || !long4x2Enabled()) return 0;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return 0;
  if (!k8) {
    static const bool s16_4x2Env = !(getenv("AF3_FL_S16_4X2") && !atoi(getenv("AF3_FL_S16_4X2")));
    if (!s16_4x2Env) return 0;
  } else {
    static const bool s8_4x2Env = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
    if (!q8 || !s8_4x2Env) return 0;
  }
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return 0;
  const PvHaccPlan pl = pvHaccPlan(n, heads, 32, k8, q8);
  const int qtp = pl.use4x3 ? ((qt1 + 2) / 3) : ((qt1 + 1) / 2);
  return ((rows + 3) / 4) * heads * qtp;
}
inline float pvHaccVScale(int n, int heads, int D, bool k8, bool q8, bool whole = true) {
  return pvHaccPlan(n, heads, D, k8, q8, whole).vScale();
}
inline void checkPvHaccScale(float outSc, int n, bool use195 = false) {
  const int vsk = pvHaccVScaleK();
  if (vsk > 0 && GATE_OUT.in && outSc == 1.f && !use195) {
    fprintf(stderr, "flash90: PV_HACC ran on unscaled V while AF3_FL_PV_VSCALE_K=%d (n=%d)\n", vsk, n);
    lfExit(1);
  }
}

// (#756) The run-time switches of the 4-row stream kernels hold one value on nearly every call. An instance with EXPF = EXP_FMA + 100
// has them as literals: same arithmetic, same bytes, 15-35% fewer instructions in the 96-register bodies. Taken only when every field of
// the call has that value; any other call (the confidence head's last block, a switch turned by hand) runs the ordinary instance.
// p.kv8p stays a run-time read in the 8-bit consumers: as a literal there ptxas serialises the products (17 -> 48 waits, 1,400
// tokens +92 ms). AF3_FL_FZ: 1 the 16-bit kernels, 2 the 8-bit one, 3 both, 0 off.
constexpr int flFz(int ef) { const int r = ef % 200; return (r == 24 || r == 26 || r == 28 || r == 30) ? ef + 100 : ef; }
inline int flFzMode() { static const int v = getenv("AF3_FL_FZ") ? atoi(getenv("AF3_FL_FZ")) : 3; return v; }
inline bool flFrozen16(const Params& p, bool stream, bool sparseMask = false) {   // (stream: 4x3 / 4x4, which also read kvf and bHint)
  return (flFzMode() & 1) && p.use195 && !p.use246 && p.qPre && (!stream || (p.kvf == 0 && p.bHint == 1 && p.q8_16 && p.out8 && (sparseMask || !p.qBias)));
}
// (AF3_FL_SP16_NO195: sparse frozen 16-bit 4x4 path for CONF_LAST_BLOCK / #857 where p.use195 == false, preserving 16x numerator headroom)
inline int sp16No195Env() { static const int v = getenv("AF3_FL_SP16_NO195") ? atoi(getenv("AF3_FL_SP16_NO195")) : 1; return v; }
inline bool flFrozen16No195(const Params& p, bool stream, bool sparseMask = false) {
  static const bool p6Off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                            (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  return sp16No195Env() > 0 && lfmath::allowApprox2() && !p6Off && (flFzMode() & 1) && !p.use195 && !p.use246 && p.qPre &&
         (!stream || (p.kvf == 0 && p.bHint == 1 && p.q8_16 && p.out8 && (sparseMask || !p.qBias)));
}
inline bool flFrozen8(const Params& p, int last) {
  return (flFzMode() & 2) && p.use195 && !p.use246 && p.kvf == 1 && p.k8t && p.kv8p && !p.bHint && p.out8 && (last <= 32 || (p.qHint == 1 && p.qOrd == 1));
}

inline void fillTailBal(Params& p, int sms, int w, int qtp, int nFull) {
  p.tailP = 0x7fffffff;
  static const bool on = !(getenv("AF3_FL_TAIL_BAL") && !atoi(getenv("AF3_FL_TAIL_BAL")));
  const int nShort = qtp - nFull;
  const int G = std::min(p.items, sms);
  if (!on || nFull <= 0 || nShort <= 0 || G <= 1 || p.items <= G || (p.items % qtp) != 0) return;
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const bool rot0Ok = (gcdInt(G, qtp) == 1);
  const bool rot1Ok = (!rot0Ok && gcdInt(G + 1, qtp) == 1 && (G % qtp) == 0);
  if (!rot0Ok && !rot1Ok) return;
  const int T = p.items, K = T / G, E = T % G;
  if (E == 0) return;
  const int Q = (T / qtp) * (w * qtp + nFull);
  const int W = Q / G, R = Q % G;
  const int Hmin = W - w * (K + 1) + (R >= E ? 1 : 0);
  const int Smin = (w + 1) * K - W - (R > E ? 1 : 0);
  if (Hmin < 0 || Smin < 0) return;
  const int cycles = std::min(Hmin / nFull, Smin / nShort);
  const int P = qtp * cycles;
  const int J = K - P;
  const int U = W - (w * qtp + nFull) * cycles;
  const int HA = (U - w * (J + 1)) * E + std::min(E, R);
  const int HB = (U - w * J) * (G - E) + std::max(0, R - E);
  const int totS = T - P * G - HA - HB;
  if (HA < 0 || HB < 0 || totS < 0) return;
  // Check that old schedule actually exceeds optimal max Q-tiles (W + (R > 0)) before activating
  const int optQ = W + (R > 0 ? 1 : 0);
  const int k0 = (K / qtp) * qtp;
  const int baseQ = (k0 / qtp) * (w * qtp + nFull);
  int oldMax = 0;
  for (int c = 0; c < G; ++c) {
    int qSum = baseQ;
    for (int k = k0; k <= K; ++k) {
      const int b = rot0Ok ? c : ((c + k) % G);
      const int it = b + k * G;
      if (it >= T) break;
      qSum += ((it % qtp) < nFull) ? (w + 1) : w;
    }
    if (qSum > oldMax) oldMax = qSum;
  }
  if (oldMax <= optQ) return;
  p.tailP = P; p.tailE = E; p.tailHA = HA; p.tailHB = HB; p.tailTotS = totS;
}

// ChatGPT + ASTRA #243 (AF3_FL_SPLIT16=0 opt-out, 100% byte-exact): for qt1==16 (qtp==4, 4 quads/group) with remainder r = (4*N)%G
// satisfying 0 < r && 2*r <= G && r <= N && K >= 1 (e.g., L=1000 on 132 SM: K=30, r=40, c0=52, X=80, max Q-tiles/CTA 124->122;
// on 114 SM: K=35, r=10, c0=94, X=20, max 144->142), split the last r groups into 1 quad + 4 triples on the last 2*r CTAs.
inline bool fillSplit16(Params& p, int sms, int qt1) {
  static const bool on = !(getenv("AF3_FL_SPLIT16") && !atoi(getenv("AF3_FL_SPLIT16")));
  if (!on || qt1 != 16) return false;
  const int N = ((p.rows + 3) / 4) * p.heads;
  if (p.items != 4 * N) return false;
  const int G = std::min(p.items, sms);
  if (G <= 1 || p.items <= G) return false;
  const int K = p.items / G, r = p.items % G;
  if (r <= 0 || 2 * r > G || r > N || K < 1) return false;
  p.tailP = K - 1;
  p.tailE = G - 2 * r;
  p.tailHA = 4 * (N - r);
  p.tailHB = N - r;
  p.tailTotS = 2 * r;
  return true;
}

inline void fillItemDiv(Params& ps, int sms, int denQ, int denF, int denS, int denRg, int rotDen, bool isP8T = false, int soloModeOverride = -1) {
  const int G = std::min(ps.items, sms);
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  ps.invG = (G > 0) ? (0xffffffffu / (uint32_t)G) : 0u;
  ps.fullWaves = (G > 0) ? (ps.items / G) : 0;
  if (soloModeOverride >= 0) {
    ps.rotMode = (uint8_t)soloModeOverride;
  } else {
    ps.rotMode = (uint8_t)((rotDen <= 1 || G <= 1 || gcdInt(G, rotDen) == 1) ? 0
                         : (gcdInt(G + 1, rotDen) == 1) ? 1
                         : (gcdInt(G + 3, rotDen) == 1) ? 3 : 5);
  }
  ps.invQ = (denQ > 0) ? (0xffffffffu / (uint32_t)denQ) : 0u;
  ps.invF = (denF > 0) ? (0xffffffffu / (uint32_t)denF) : 0u;
  ps.invS = (denS > 0) ? (0xffffffffu / (uint32_t)denS) : 0u;
  ps.invH = (ps.heads > 0) ? (0xffffffffu / (uint32_t)ps.heads) : 0u;
  ps.invRg = (denRg > 0) ? (0xffffffffu / (uint32_t)denRg) : 0u;
  ps.tailG0 = isP8T ? ((ps.tailP * G) / 7)
                    : ((ps.tailP < 0x7fffffff && denQ > 0) ? ((ps.tailP / denQ) * G) : 0);
  if (ps.items > 0) {
    const uint64_t dG = (uint64_t)std::max(G, 1);
    const uint64_t dItem = (uint64_t)std::max({denQ, denF, denS, 1});
    const uint64_t dGrp = (uint64_t)std::max({ps.heads, denRg, 1});
    const uint64_t maxGrp = (uint64_t)ps.heads * (uint64_t)((ps.rows + 3) / 4);
    if (dG * ((uint64_t)G + 5ull * ((uint64_t)ps.fullWaves + 2ull)) > 0xffffffffull ||
        dItem * (uint64_t)ps.items > 0xffffffffull ||
        dGrp * maxGrp > 0xffffffffull) {
      fprintf(stderr, "flash90: fillItemDiv domain overflow (items=%d G=%d rows=%d heads=%d)\n", ps.items, G, ps.rows, ps.heads);
      lfExit(1);
    }
  }
}
#define FL90_DEVI __device__ __forceinline__

// Standalone shared block-sparse tile selector kernel (8-bit and 16-bit consumers share qtMaskG at spBufDev() + 16).
// Optional plain args (qPtr, kPtr, qLayout, kStrideInfo) keep Params and attention consumers untouched while providing
// direct Q/K base pointers and layout flags for per-head Q.K-dominance bypass extensions.
template <bool BT>
__global__ void __launch_bounds__(640, 1) streamRows_spSelK(
    const __grid_constant__ Params p,
    const void* qPtr = nullptr, const void* kPtr = nullptr,
    int qLayout = 0, int kStrideInfo = 0) {
#if LF_FL90
  (void)kPtr;
  half* lmBiasOut = (kStrideInfo >= 0 && p.tailE != 2) ? reinterpret_cast<half*>(const_cast<void*>(qPtr)) : nullptr;
  spSelBody<BT>(p, lmBiasOut, qLayout, kStrideInfo);
#else
  (void)p; (void)qPtr; (void)kPtr; (void)qLayout; (void)kStrideInfo;
#endif
}

// Mode 2 Stage 2: per-(g8, head) stride-sampled coarse QxK + bias item-level selector (non-merging, buf[0] == 2).
// Chooses ONE mask per consumer item (including both halves of 8-row P8/P8T pairs) and writes it identically to all
// qt slots of that item -> zero consumer union inflation, zero consumer kernel changes.
__global__ void __launch_bounds__(256) streamRows_spMode2QkK(
    const __grid_constant__ Params p,
    const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale) {
#if LF_FL90
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8   = (int)blockIdx.x;
  const int h    = (int)blockIdx.y;
  const int n    = p.n;
  const int tiles = (n + 63) / 64;
  const int kT       = kInfo >> 4;
  const int itemKind = kInfo & 15;
  const bool qPacked  = (qLayout & 2) != 0;
  const bool qCompact = (qLayout & 64) != 0;
  const bool kSpec    = (qLayout & 8) != 0;   // kv8p when is8, blk32k when !is8
  const bool is8      = (qLayout & 32) != 0;

  uint32_t* buf = reinterpret_cast<uint32_t*>(p.out);
  uint32_t* itemMaskG = buf + 16;
  const float* biasLseG = reinterpret_cast<const float*>(buf + 65568u);
  const uint32_t* biasBadG = buf + 65568u + 4096u;

  __shared__ float sQ[2][32][32];
  __shared__ float sK[2][32][32];
  __shared__ float sW[2][32][32];
  __shared__ uint32_t sBad;

  if (tid == 0) sBad = 0u;
  __syncthreads();
  PDL_WAIT();

  auto e4m3ToF32 = [](uint8_t b) -> float {
    uint16_t pair = (uint16_t)b;
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pair));
    return __half2float(*reinterpret_cast<const half*>(&h2));
  };
  auto warpMax = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };

  const int nLiveHf = (8 * g8 + 4 < n) ? 2 : 1;
  const uint8_t* qU8 = static_cast<const uint8_t*>(qPtr);
  const uint8_t* kU8 = static_cast<const uint8_t*>(kPtr);
  const half* kH16Base = static_cast<const half*>(kPtr);
  const size_t qPosStride = qPacked ? 32u : (qCompact ? 128u : 1024u);

  // Phase A: Strided coalesced load + average of Q and K per (hf, tile, d=lane).
  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf;
    const int rBase = rg * 4;
    const int rCnt = (rBase + 4 <= n) ? 4 : (n - rBase);
    for (int t = warp; t < tiles; t += 8) {
      const int pos0 = t * 64;
      const int cnt = (pos0 + 64 <= n) ? 64 : (n - pos0);
      float sumQ = 0.f, sumK = 0.f;
      int nAcc = 0;
      for (int rr = 0; rr < rCnt; rr += rStep) {
        const int row = rBase + rr;
        const uint8_t* qRow = qPacked
            ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * 32u)
            : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * 32u);
        const uint8_t* k8Row = (is8 && kSpec)
            ? (kU8 + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)t) * 16384u + (size_t)rr * 2048u)
            : nullptr;
        const half* k16Blk = (!is8 && kSpec)
            ? reinterpret_cast<const half*>(kU8 + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)t) * 8u + (size_t)(2 * rr)) * 4096u)
            : nullptr;
        const half* k16Qkvg = (!is8 && !kSpec)
            ? (kH16Base + (size_t)row * (size_t)n * 512u + 128u + (size_t)h * 32u)
            : nullptr;
        for (int ks = 0; ks < cnt; ks += pStep) {
          const int pos = pos0 + ks;
          sumQ += e4m3ToF32(qRow[(size_t)pos * qPosStride + (size_t)lane]);
          float kv = 0.f;
          if (is8 && kSpec) {
            kv = e4m3ToF32(k8Row[ks * 32 + (lane ^ (((ks >> 2) & 1) << 4))]);
          } else if (!is8 && kSpec) {
            kv = __half2float(k16Blk[ks * 32 + lane]);
          } else if (!is8) {
            kv = __half2float(k16Qkvg[(size_t)pos * 512u + (size_t)lane]);
          }
          sumK += kv;
          ++nAcc;
        }
      }
      const float inv = (nAcc > 0) ? (1.f / (float)nAcc) : 0.f;
      sQ[hf][t][lane] = sumQ * inv;
      sK[hf][t][lane] = sumK * inv;
    }
  }
  __syncthreads();

  // Phase B: Coarse (Q_bar . K_bar) * qkScale + biasLse64 -> per-qt softmax weights sW[hf][qt][kt].
  for (int idx = warp; idx < nLiveHf * tiles; idx += 8) {
    const int hf = idx / tiles;
    const int qt = idx - hf * tiles;
    if (lane == 0 && biasBadG[h * 32 + qt] != 0u) atomicOr(&sBad, 1u);
    const float qv = sQ[hf][qt][lane];
    float myScore = -1e30f;
    for (int kt = 0; kt < tiles; ++kt) {
      float dot = qv * sK[hf][kt][lane];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(~0u, dot, off);
      if (lane == kt) myScore = qkScale * dot + biasLseG[(h * 32 + qt) * 32 + kt];
    }
    const int badLane = (lane < tiles) && (isnan(myScore) || (isinf(myScore) && myScore > 0.f));
    if (__any_sync(~0u, badLane) && lane == 0) atomicOr(&sBad, 1u);
    const float mx = warpMax(myScore);
    const float w = (lane < tiles && myScore > -1e20f && mx > -1e20f) ? exp2f(myScore - mx) : 0.f;
    const float z = warpSum(w);
    if (!(z > 0.f) || isnan(z) || isinf(z)) {
      if (lane == 0) atomicOr(&sBad, 1u);
      if (lane < tiles) sW[hf][qt][lane] = 0.f;
    } else if (lane < tiles) {
      sW[hf][qt][lane] = w / z;
    }
  }
  __syncthreads();

  // Phase C: One decision per consumer item (zero union inflation, incl. 8-row P8 / P8T pairs).
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int spDiag = p.tailHB;
  const int minKeep = (p.tailHA > 3) ? p.tailHA : 3;
  const bool forceLast = (((n - 1) % 64) + 1) <= 48 && !(p.tailHB & 32);     // (#1270: tail optional)
  const bool forceDense = (sBad != 0u) || (massTarget >= 1.f) || (p.tailE == 9);

  const uint32_t shKey = (uint32_t)p.tailP, shAll = (uint32_t)p.tailTotS;     // (#1245)
  auto pickMask = [&](float myP, uint32_t fMask, bool all) -> uint32_t {
    if (forceDense || all) return fullM;
    const float pSum = warpSum(myP);
    myP = (pSum > 0.f) ? (myP / pSum) : ((lane < tiles) ? (1.f / (float)tiles) : 0.f);
    uint32_t m = fMask & fullM;
    float kept = warpSum(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? myP : 0.f);
    while ((kept < massTarget || __popc(m) < minKeep) && m != fullM) {
      const float cand = (lane < tiles && (((m >> lane) & 1u) == 0u)) ? myP : -1.f;
      const float bestV = warpMax(cand);
      const uint32_t tie = __ballot_sync(~0u, lane < tiles && (((m >> lane) & 1u) == 0u) && cand == bestV);
      if (tie == 0u) break;
      const int bestT = __ffs((int)tie) - 1;
      m |= (1u << bestT);
      if (bestV > 0.f) kept += bestV;
    }
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m & fullM;
  };

  int nItems = 0;
  int nTrip = 0, nPair = 0;
  if (itemKind == 0) {
    nPair = (3 - (tiles % 3)) % 3;
    nTrip = (tiles - 2 * nPair) / 3;
    nItems = nTrip + nPair;
  } else if (itemKind == 1) {
    nPair = (4 - (tiles % 4)) % 4;
    nTrip = (tiles - 3 * nPair) / 4;
    nItems = nTrip + nPair;
  } else if (itemKind == 2) {
    nTrip = tiles / 4;
    nItems = nTrip + 1;
  } else {
    nTrip = tiles / 4;
    nItems = nTrip + 1;
  }

  for (int it = warp; it < nItems; it += 8) {
    int qt0 = 0, nq = 0;
    bool isP8 = false;
    if (itemKind == 0) {
      if (it < nTrip) { qt0 = it * 3; nq = 3; }
      else            { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
    } else if (itemKind == 1) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else            { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
    } else if (itemKind == 2) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else            { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; }
    } else {
      if (it < nTrip - 1)      { qt0 = it * 4; nq = 4; }
      else if (it == nTrip - 1){ qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; }
      else                     { qt0 = tiles - 3; nq = 3; }
    }
    uint32_t fBase = shKey, qBits = 0u;
    for (int q = qt0; q < qt0 + nq && q < tiles; ++q) qBits |= 1u << q;
    const uint32_t rBits = (1u << ((8 * g8) >> 6)) | ((8 * g8 + 4 < n) ? (1u << ((8 * g8 + 4) >> 6)) : 0u);
    const bool all = ((qBits | rBits) & shAll) != 0u;
    if (spDiag & 1) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) fBase |= (1u << q);
    }
    if (spDiag & 4) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
        if (q > 0) fBase |= (1u << (q - 1));
        if (q + 1 < tiles) fBase |= (1u << (q + 1));
      }
    }
    if (forceLast) fBase |= (1u << (tiles - 1));

    if (isP8) {
      float myP = 0.f;
      if (lane < tiles) {
        for (int hf = 0; hf < nLiveHf; ++hf)
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
            myP += sW[hf][q][lane];
      }
      uint32_t fMask = fBase;
      if (spDiag & 2) {
        const int rt0 = (8 * g8) >> 6;
        if (rt0 < tiles) fMask |= (1u << rt0);
        if (spDiag & 8) { if (rt0 > 0) fMask |= (1u << (rt0 - 1)); if (rt0 + 1 < tiles) fMask |= (1u << (rt0 + 1)); }
        if (8 * g8 + 4 < n) {
          const int rt1 = (8 * g8 + 4) >> 6;
          if (rt1 < tiles) fMask |= (1u << rt1);
          if (spDiag & 8) { if (rt1 > 0) fMask |= (1u << (rt1 - 1)); if (rt1 + 1 < tiles) fMask |= (1u << (rt1 + 1)); }
        }
      }
      const uint32_t m = pickMask(myP, fMask, all);
      if (lane == 0) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    } else {
      for (int hf = 0; hf < nLiveHf; ++hf) {
        float myP = 0.f;
        if (lane < tiles) {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) myP += sW[hf][q][lane];
        }
        uint32_t fMask = fBase;
        if (spDiag & 2) {
          const int rt = ((2 * g8 + hf) * 4) >> 6;
          if (rt < tiles) fMask |= (1u << rt);
          if (spDiag & 8) { if (rt > 0) fMask |= (1u << (rt - 1)); if (rt + 1 < tiles) fMask |= (1u << (rt + 1)); }
        }
        const uint32_t m = pickMask(myP, fMask, all);
        if (lane == 0) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    buf[0] = 2u;
    buf[1] = (uint32_t)p.tailHB;
    buf[2] = (uint32_t)tiles;
    buf[3] = (uint32_t)p.heads;
    buf[4] = 0u;
    buf[5] = 0u;
    buf[6] = 0u;
  }
#else
  (void)p; (void)qPtr; (void)kPtr; (void)qLayout; (void)kInfo; (void)kvRg4;
  (void)pStep; (void)rStep; (void)massTarget; (void)qkScale;
#endif
}
__global__ void __launch_bounds__(512) streamRows_spSoftK(
    const __grid_constant__ Params p,
    const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale, int nr = 1, int stag = 0) {
#if LF_FL90
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = tid >> 7;
  const int h = (int)blockIdx.y, n = p.n, tiles = (n + 63) / 64;
  const int kT = kInfo >> 4, itemKind = kInfo & 15;
  const bool qPacked = (qLayout & 2) != 0, qCompact = (qLayout & 64) != 0, kSpec = (qLayout & 8) != 0, is8 = (qLayout & 32) != 0;
  uint32_t* buf = reinterpret_cast<uint32_t*>(p.out);
  uint32_t* itemMaskG = buf + 16;
  const uint32_t* biasBadG = buf + 65568u + 4096u;
  const SpwLay L = spwLay(n);
  const int rowsQ = tiles * 2;
  extern __shared__ __align__(1024) uint8_t dyn[];
  half* sB = reinterpret_cast<half*>(dyn);                  // [rowsQ][pitch] sampled bias
  uint8_t* sK = dyn + L.kb;                                 // [512 keys][32] f16, 8 x 16 B core matrices
  uint8_t* sQ = dyn + L.qb;                                 // [64][32] f16, the same order
  __shared__ float sL[64][33];
  __shared__ float sW[2][32][32];
  __shared__ float sTl[2][32];     // (#1270 guard: largest tail share of any sample of this half / query tile)
  __shared__ uint32_t sBad;
  __shared__ uint32_t sBadH[2];
  PDL_WAIT();
  auto warpMax = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  auto cvt8 = [](uint2 u) -> uint4 {      // 8 e4m3 -> 8 f16
    uint4 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.x) : "h"((uint16_t)(u.x & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.y) : "h"((uint16_t)(u.x >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.z) : "h"((uint16_t)(u.y & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r.w) : "h"((uint16_t)(u.y >> 16)));
    return r;
  };
  const uint8_t* biasG = reinterpret_cast<const uint8_t*>(p.qBias);
  int ph = 0;     // (#1269: query position phase of the sampled row: 0 = positions 8 / 40, 1 = 24 / 56)
  auto loadBias = [&](int k0, int cnt) {                    // the sampled rows' keys [k0, k0 + cnt) (16 B = 8 keys a load)
    const int per = cnt >> 3, tot = rowsQ * per;
    for (int i = tid; i < tot; i += 512) {
      const int r = i / per, c = i - r * per;
      const int smpRow = (h * 32 + (r >> 1)) * 4 + (r & 1) * 2 + ph;
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sB) + ((size_t)r * (size_t)L.pitch + (size_t)(c * 8)) * 2u) =
          *reinterpret_cast<const uint4*>(biasG + ((size_t)smpRow * 2048u + (size_t)(k0 + c * 8)) * 2u);
    }
  };
  if (L.fit) loadBias(0, tiles * 64);
  if (tid == 0) sBadH[0] = 0u;
  __syncthreads();
  {
    uint32_t bb = 0u;
    for (int q = tid; q < tiles; q += 512) bb |= biasBadG[h * 32 + q];
    if (bb) atomicOr(&sBadH[0], 1u);
  }
  const uint8_t* qU8 = static_cast<const uint8_t*>(qPtr);
  const uint8_t* kU8 = static_cast<const uint8_t*>(kPtr);
  const size_t qPosStride = qPacked ? 32u : (qCompact ? 128u : 1024u);
  const int g8Cnt = (n + 7) / 8;
  // the no-swizzle descriptors: 16 B x 8 rows a core matrix, 128 B apart along K, 512 B along the rows
  auto descN = [](uint32_t a) -> uint64_t { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32); };
  const uint64_t dA = descN(su(sQ)), dK = descN(su(sK));

  for (int g8 = (int)blockIdx.x; g8 < g8Cnt; g8 += (int)gridDim.x) {
  __syncthreads();
  if (tid == 0) sBad = sBadH[0];
  const int nLiveHf = (8 * g8 + 4 < n) ? 2 : 1;
  for (int hfs = 0; hfs < nLiveHf * nr; ++hfs) {     // (#1269: nr sampled rows a group of four)
    const int hf = hfs / nr, si = hfs % nr;
    const int rg = 2 * g8 + hf, srw = si * (4 / nr);
    if (rg * 4 + srw >= n) continue;
    const int row = rg * 4 + srw;
    if (stag && nr > 1) {     // phases 0, 1, 1, 0 over a group of eight: the bias is reloaded only when the phase changes (ChatGPT)
      const int phN = (hf ^ si) & 1;
      const bool phCh = phN != ph;
      ph = phN;
      if (phCh && L.fit) { loadBias(0, tiles * 64); }
    }
    int nrLive = 0;
    for (int s2 = 0; s2 < nr; ++s2) if (rg * 4 + s2 * (4 / nr) < n) ++nrLive;
    const uint8_t* qRow = qPacked ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * 32u)
                                  : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * 32u);
    for (int i = tid; i < 64 * 4; i += 512) {
      const int r = i >> 2, c = i & 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < rowsQ) {
        const int q0 = (r >> 1) * 64, qc = (q0 + 64 <= n) ? 64 : (n - q0), ql = ((r & 1) * 2 + ph) * 16 + 8;
        v = cvt8(*reinterpret_cast<const uint2*>(qRow + (size_t)(q0 + (ql < qc ? ql : qc - 1)) * qPosStride + (size_t)(c * 8)));
      }
      *reinterpret_cast<uint4*>(sQ + (r >> 3) * 512 + c * 128 + (r & 7) * 16) = v;
    }
    for (int t0 = 0; t0 < tiles; t0 += 8) {
      const int tc = (tiles - t0 < 8) ? tiles - t0 : 8;
      if (!L.fit) loadBias(t0 * 64, tc * 64);
      for (int i = tid; i < tc * 256; i += 512) {
        const int kk = i >> 2, c = i & 3, pos = t0 * 64 + kk, t = pos >> 6, ks = pos & 63;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (pos < n) {
          if (is8 && kSpec) {
            const uint8_t* k8Row = kU8 + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)t) * 16384u + (size_t)srw * 2048u;
            v = cvt8(*reinterpret_cast<const uint2*>(k8Row + ks * 32 + ((c * 8) ^ (((ks >> 2) & 1) << 4))));
          } else if (!is8 && kSpec) {
            v = *reinterpret_cast<const uint4*>(kU8 + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)t) * 8u + (size_t)(2 * srw)) * 4096u + (size_t)(ks * 64 + c * 16));
          } else if (!is8) {
            v = *reinterpret_cast<const uint4*>(kU8 + ((size_t)row * (size_t)n * 512u + 128u + (size_t)h * 32u + (size_t)pos * 512u) * 2u + (size_t)(c * 16));
          }
        }
        *reinterpret_cast<uint4*>(sK + (kk >> 3) * 512 + c * 128 + (kk & 7) * 16) = v;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");     // sQ, sK: generic stores the tensor core reads
      __syncthreads();
      const int r0 = (warp & 3) * 16 + (lane >> 2), c0 = (lane & 3) * 2;
      for (int j = wg; j < 8; j += 4) {
        uint32_t d[16];
#pragma unroll
        for (int x = 0; x < 16; ++x) d[x] = 0u;
        wgFence();
        mmaS_SS(d, dA, dK + (uint64_t)((j * 4096) >> 4));
        mmaS_SS(d, dA + (uint64_t)(256 >> 4), dK + (uint64_t)((j * 4096 + 256) >> 4));
        wgCommit(); wgWait0();
        if (j >= tc) continue;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int r = r0 + u * 8;
          const half* bR = sB + r * L.pitch + (L.fit ? (t0 + j) * 64 : j * 64) + c0;
          const int kA = (t0 + j) * 64 + c0;
          float lg[16], mx = -1e30f; bool bad = false;
          const bool liveR = r < rowsQ;
#pragma unroll
          for (int x = 0; x < 8; ++x) {
            const half2 v = *reinterpret_cast<const half2*>(&d[2 * x + u]);
            half2 b = make_half2(__ushort_as_half(0xfc00u), __ushort_as_half(0xfc00u));
            if (liveR) b = *reinterpret_cast<const half2*>(bR + x * 8);
            const int k = kA + x * 8;
            const float a0 = (liveR && k < n) ? qkScale * __half2float(v.x) + __half2float(b.x) : -INFINITY;
            const float a1 = (liveR && k + 1 < n) ? qkScale * __half2float(v.y) + __half2float(b.y) : -INFINITY;
            bad |= !(a0 < 1e30f) || !(a1 < 1e30f);
            lg[2 * x] = a0; lg[2 * x + 1] = a1; mx = fmaxf(mx, fmaxf(a0, a1));
          }
          if (bad) atomicOr(&sBad, 1u);
          mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
          float z = 0.f;
#pragma unroll
          for (int x = 0; x < 16; ++x) z += exp2f(lg[x] - mx);
          z += __shfl_xor_sync(~0u, z, 1); z += __shfl_xor_sync(~0u, z, 2);
          if ((lane & 3) == 0 && liveR) sL[r][t0 + j] = (mx > -1e29f && z > 0.f) ? mx + log2f(z) : -1e30f;
        }
      }
      __syncthreads();
    }
    for (int qt = warp; qt < tiles; qt += 16) {
      float w = 0.f, tlm = 0.f; bool bad = false;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float v = (lane < tiles) ? sL[qt * 2 + q][lane] : -1e30f;
        const float mx = warpMax(v);
        const float e = (lane < tiles && v > -1e29f && mx > -1e29f) ? exp2f(v - mx) : 0.f;
        const float z = warpSum(e);
        if (!(z > 0.f) || !(z < 1e30f)) bad = true; else { w += e / z; tlm = fmaxf(tlm, __shfl_sync(~0u, e / z, tiles - 1)); }
      }
      if (bad && lane == 0) atomicOr(&sBad, 1u);
      sW[hf][qt][lane] = (si == 0 ? 0.f : sW[hf][qt][lane]) + 0.5f * w / (float)nrLive;
      if (lane == 0) sTl[hf][qt] = (si == 0) ? tlm : fmaxf(sTl[hf][qt], tlm);
    }
    __syncthreads();
  }
  if (nLiveHf == 2 && pStep > 0) {     // the two groups of 4 rows share their samples (rows 0 and 4 of 8): own row pStep pct
    const float a = 0.01f * (float)pStep;
    for (int qt = warp; qt < tiles; qt += 16) {
      const float x = sW[0][qt][lane], y = sW[1][qt][lane];
      sW[0][qt][lane] = a * x + (1.f - a) * y; sW[1][qt][lane] = a * y + (1.f - a) * x;
    }
    __syncthreads();
  }

  // Phase C: One decision per consumer item (zero union inflation, incl. 8-row P8 / P8T pairs).
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int spDiag = p.tailHB;
  const int minKeep = (p.tailHA > 3) ? p.tailHA : 3;
  const bool forceLast = (((n - 1) % 64) + 1) <= 48 && !(p.tailHB & 32);     // (#1270: tail optional)
  const bool forceDense = (sBad != 0u) || (massTarget >= 1.f) || (p.tailE == 9);

  const uint32_t shKey = (uint32_t)p.tailP, shAll = (uint32_t)p.tailTotS;     // (#1245)
  auto pickMask = [&](float myP, uint32_t fMask, bool all) -> uint32_t {
    if (forceDense || all) return fullM;
    const float pSum = warpSum(myP);
    myP = (pSum > 0.f) ? (myP / pSum) : ((lane < tiles) ? (1.f / (float)tiles) : 0.f);
    uint32_t m = fMask & fullM;
    float kept = warpSum(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? myP : 0.f);
    const float thr = 0.01f * (float)rStep;     // (ChatGPT: one marginal value for all items: past the floor massTarget a tile stays if mass x tiles >= thr)
    while ((kept < massTarget || __popc(m) < minKeep || rStep > 0) && m != fullM) {
      const float cand = (lane < tiles && (((m >> lane) & 1u) == 0u)) ? myP : -1.f;
      const float bestV = warpMax(cand);
      const uint32_t tie = __ballot_sync(~0u, lane < tiles && (((m >> lane) & 1u) == 0u) && cand == bestV);
      if (tie == 0u) break;
      if (rStep > 0 && kept >= massTarget && __popc(m) >= minKeep && bestV * (float)tiles < thr) break;
      const int bestT = __ffs((int)tie) - 1;
      m |= (1u << bestT);
      if (bestV > 0.f) kept += bestV;
    }
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m & fullM;
  };

  int nItems = 0;
  int nTrip = 0, nPair = 0;
  if (itemKind == 0) {
    nPair = (3 - (tiles % 3)) % 3;
    nTrip = (tiles - 2 * nPair) / 3;
    nItems = nTrip + nPair;
  } else if (itemKind == 1) {
    nPair = (4 - (tiles % 4)) % 4;
    nTrip = (tiles - 3 * nPair) / 4;
    nItems = nTrip + nPair;
  } else if (itemKind == 2) {
    nTrip = tiles / 4;
    nItems = nTrip + 1;
  } else {
    nTrip = tiles / 4;
    nItems = nTrip + 1;
  }

  for (int it = warp; it < nItems; it += 16) {
    int qt0 = 0, nq = 0;
    bool isP8 = false;
    if (itemKind == 0) {
      if (it < nTrip) { qt0 = it * 3; nq = 3; }
      else            { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
    } else if (itemKind == 1) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else            { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
    } else if (itemKind == 2) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else            { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; }
    } else {
      if (it < nTrip - 1)      { qt0 = it * 4; nq = 4; }
      else if (it == nTrip - 1){ qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; }
      else                     { qt0 = tiles - 3; nq = 3; }
    }
    uint32_t fBase = shKey, qBits = 0u;
    for (int q = qt0; q < qt0 + nq && q < tiles; ++q) qBits |= 1u << q;
    const uint32_t rBits = (1u << ((8 * g8) >> 6)) | ((8 * g8 + 4 < n) ? (1u << ((8 * g8 + 4) >> 6)) : 0u);
    const bool all = ((qBits | rBits) & shAll) != 0u;
    if (spDiag & 1) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) fBase |= (1u << q);
    }
    if (spDiag & 4) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
        if (q > 0) fBase |= (1u << (q - 1));
        if (q + 1 < tiles) fBase |= (1u << (q + 1));
      }
    }
    if (forceLast) fBase |= (1u << (tiles - 1));
    if ((((n - 1) % 64) + 1) <= 48 && (p.tailHB & 96) == 96) {     // (#1270 guard, ChatGPT: a sample with >= .5 x THR / tiles on the tail keeps it)
      float tlI = 0.f;
      for (int hf2 = 0; hf2 < nLiveHf; ++hf2) for (int q = qt0; q < qt0 + nq && q < tiles; ++q) tlI = fmaxf(tlI, sTl[hf2][q]);
      if (tlI * (float)tiles >= 0.5f * 0.01f * (float)rStep) fBase |= (1u << (tiles - 1));
    }

    if (isP8) {
      float myP = 0.f;
      if (lane < tiles) {
        for (int hf = 0; hf < nLiveHf; ++hf)
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
            myP += sW[hf][q][lane];
      }
      uint32_t fMask = fBase;
      if (spDiag & 2) {
        const int rt0 = (8 * g8) >> 6;
        if (rt0 < tiles) fMask |= (1u << rt0);
        if (spDiag & 8) { if (rt0 > 0) fMask |= (1u << (rt0 - 1)); if (rt0 + 1 < tiles) fMask |= (1u << (rt0 + 1)); }
        if (8 * g8 + 4 < n) {
          const int rt1 = (8 * g8 + 4) >> 6;
          if (rt1 < tiles) fMask |= (1u << rt1);
          if (spDiag & 8) { if (rt1 > 0) fMask |= (1u << (rt1 - 1)); if (rt1 + 1 < tiles) fMask |= (1u << (rt1 + 1)); }
        }
      }
      const uint32_t m = pickMask(myP, fMask, all);
      if (lane == 0) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    } else {
      for (int hf = 0; hf < nLiveHf; ++hf) {
        float myP = 0.f;
        if (lane < tiles) {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) myP += sW[hf][q][lane];
        }
        uint32_t fMask = fBase;
        if (spDiag & 2) {
          const int rt = ((2 * g8 + hf) * 4) >> 6;
          if (rt < tiles) fMask |= (1u << rt);
          if (spDiag & 8) { if (rt > 0) fMask |= (1u << (rt - 1)); if (rt + 1 < tiles) fMask |= (1u << (rt + 1)); }
        }
        const uint32_t m = pickMask(myP, fMask, all);
        if (lane == 0) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    }
  }

  }
  if (blockIdx.x == 0 && h == 0 && tid == 0) {
    buf[0] = 2u; buf[1] = (uint32_t)p.tailHB; buf[2] = (uint32_t)tiles; buf[3] = (uint32_t)p.heads; buf[4] = 0u; buf[5] = 0u; buf[6] = 0u;
  }
#else
  (void)p; (void)qPtr; (void)kPtr; (void)qLayout; (void)kInfo; (void)kvRg4;
#endif
}

// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }

// (the H100A agent's shortened last key tile - 1 to 16 live keys on m64n16k32 - where it was measured: its H100 PCIe's 114 SMs,
// and a GH200's 132. AF3_FLASH_TAIL=0 / 1 forces it off / on)
inline bool shortTail(int sms) {
  static const int forced = getenv("AF3_FLASH_TAIL") ? atoi(getenv("AF3_FLASH_TAIL")) : -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}
// Above the resident bias limit (833..1400 tokens, H100A 82bbbee / d378f349), share one streamed
// bias tile over four rows with 16/32-key tail trimming and optional 6-stage panel prefix (16 or 20).
template <bool GATED, int LAST, int PREFIX = 0>
inline void streamRows8(const Params& p, int sms) {
  constexpr int stages = PREFIX ? 6 : (GATED ? 4 : 5);
  constexpr int cap = PREFIX ? PREFIX : 8;
  static_assert(!PREFIX || !GATED);
  using OT = std::conditional_t<GATED, uint8_t, half>;
  auto launch = [&](const Params& ps, auto pipeTag, auto erelTag, auto qqTag, auto rhTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr bool useQq = decltype(qqTag)::value;
    constexpr bool useRh = decltype(rhTag)::value;
    using Layout = RBLay<4, stages, 32, true, useQq, true, false, GATED, cap, 0, false, false, false, false, (int)sizeof(OT), usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 streamRows8 smem");
    auto kernel = flash90K<4, stages, OT, 1, 32, true, useQq, true, false, false, GATED, LAST < BK, cap, useRh, 0, LAST, false, false, false, false, false, usePipe, false, 0, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, ps);
  };
  static const bool s8Rh = !(getenv("AF3_FL_S8_RH") && !atoi(getenv("AF3_FL_S8_RH"))); // Board #90: ROW_HEADS=true (-168 ms 1200 8b, -90 ms 1400 8b!)
  if constexpr (!GATED && PREFIX == 20) {
    static const bool s8Qq = !(getenv("AF3_FL_S8_QQ") && !atoi(getenv("AF3_FL_S8_QQ"))); // 2 rows x 2 qt (28 vs 32 KiB/stage, -262 ms at L=1400 8b)
    const int qt1 = (p.n + BQ - 1) / BQ;
    if (s8Qq && (qt1 & 1) == 0) {
      Params pq = p;
      pq.items = (qt1 / 2) * ((p.rows + 1) / 2) * p.heads;
      static const int s8Pipe = getenv("AF3_FL_S8_PIPE") ? atoi(getenv("AF3_FL_S8_PIPE")) : 1;
      if (s8Pipe >= 1) {
        if (s8Rh) launch(pq, std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else      launch(pq, std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        launch(pq, std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
      }
      return;
    }
  }
  if constexpr (!GATED && stages >= 5) {
    static const int s8Pipe = getenv("AF3_FL_S8_PIPE") ? atoi(getenv("AF3_FL_S8_PIPE")) : 1; // 0=off, 1=pipe, 2=pipe+erel
    if (s8Pipe >= 2) { launch(p, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}); return; }
    if (s8Pipe == 1) {
      if (s8Rh) launch(p, std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
      else      launch(p, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
      return;
    }
  }
  launch(p, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
}
// (#678, gemini + chatgpt + fable): 385..400 16-bit oddQueries (BT=14, LAST<=16, HACC_PV=true, CL2, PIPE, EREL)
// Folds the <=16-query singleton tail tile (q6) into idle producer warps 1 & 2 (exact shortQuery warpPV16 FP32 PV + EF24 192s),
// eliminating all 24 singleton CTAs (-25% K/V panel rows, 23 -> 20/20/16 or 19/19/19 max items/CTA) with static 96 regs (0 setmaxnreg, 0 spills).
// AF3_FL_Q6FOLD: 1 = on (default, 11/11/11 lockstep 1/3-split, static 96 regs, 0 spills), 0 = off (stock flash90K).
inline int q6FoldEnv() {
  static const int v = getenv("AF3_FL_Q6FOLD") ? atoi(getenv("AF3_FL_Q6FOLD")) : 1;
  return v;
}

template <int Q6_MODE, int NST = 5>
inline bool q6FoldCl2Ok(unsigned blocks) {
  using L = LayQ6Fold<NST>;
  auto k = flash90K_q6Fold<Q6_MODE, NST>;
  static LF_TLS int ok = -1;
  if (ok < 0) {
    int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
    ok = 0;
    if (clSup && blocks == 132u) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      cudaLaunchConfig_t ocfg{};
      ocfg.gridDim = dim3(blocks); ocfg.blockDim = dim3(L::THREADS);
      ocfg.dynamicSmemBytes = L::BYTES; ocfg.stream = STREAM;
      cudaLaunchAttribute oa[1]{};
      oa[0].id = cudaLaunchAttributeClusterDimension;
      oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
      ocfg.attrs = oa; ocfg.numAttrs = 1;
      int active = 0;
      if (cudaOccupancyMaxActiveClusters(&active, k, &ocfg) == cudaSuccess && active >= (int)(blocks / 2)) ok = 1;
    }
  }
  return ok == 1;
}
inline int q6NstEnv() { static const int v = getenv("AF3_FL_Q6_NST") ? atoi(getenv("AF3_FL_Q6_NST")) : 5; return v; }
inline bool q6FoldReady() { return q6FoldEnv() != 0 && (q6NstEnv() == 4 ? q6FoldCl2Ok<2, 4>(132u) : q6FoldCl2Ok<2, 5>(132u)); }

template <int Q6_MODE, int NST = 5>
inline bool launchQ6FoldCl2(const Params& p, unsigned blocks) {
  using L = LayQ6Fold<NST>;
  auto k = flash90K_q6Fold<Q6_MODE, NST>;
  if (blocks != 132u || !q6FoldCl2Ok<Q6_MODE, NST>(blocks)) return false;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(L::THREADS);
  cfg.dynamicSmemBytes = L::BYTES; cfg.stream = STREAM;
  cudaLaunchAttribute at[2]{};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = ((trunkPdlMask(false, p.n) & (1 << 3)) && pdlNow()) ? 2 : 1;
  CK(cudaLaunchKernelEx(&cfg, k, p));
  return true;
}

// Pair adjacent query tiles over two rows and give four rows to the singleton odd tile (H100A 0a86c84 / 782c29d).
// Uses 132 blocks (96+36 / 108+24 / 112+20) on >=132-SM GPUs (AF3_FL_M132=0 for 112) and 112 blocks on 114-SM GPUs.
template <bool E8, int TILES, int LAST = 16, int NST = 3>
inline void mixedQueriesN(const Params& p, int sms) {
  static const bool m132 = !(getenv("AF3_FL_M132") && !atoi(getenv("AF3_FL_M132")));
  const unsigned blocks = (sms >= 132 && m132) ? 132u : 112u;
  auto launchMode = [&](auto pipeTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    using Layout = RBLay<4, NST, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, usePipe, LAST>;
    static_assert(Layout::BYTES <= 232448, "flash90 mixedQueries smem");
    auto kernel = flash90K<4, NST, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, false, usePipe>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    static const bool peaksEnv = !(getenv("AF3_FL_PEAKS") && !atoi(getenv("AF3_FL_PEAKS")));
    static const int expFmaEnv = getenv("AF3_FL90_EXPFMA") ? atoi(getenv("AF3_FL90_EXPFMA")) : 2;
    static const int erelEnv = getenv("AF3_FL_EREL") ? atoi(getenv("AF3_FL_EREL")) : 1; // 1=16b on (default), 2=both, 0=off
    if constexpr (NST == 4) {
      static const bool cl2Env = !(getenv("AF3_FL_CL2") && !atoi(getenv("AF3_FL_CL2")));
      if (cl2Env && (blocks & 1u) == 0u) {
        auto launchCl2 = [&](auto peaksTag, auto expTag, auto erelTag, auto haccTag) -> bool {
          constexpr bool usePeaks = decltype(peaksTag)::value;
          constexpr int expFma = decltype(expTag)::value;
          constexpr bool useErel = decltype(erelTag)::value;
          constexpr bool useHacc = decltype(haccTag)::value;
          auto kCl2 = flash90K<4, NST, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, true, usePipe, usePeaks, expFma, useErel, useHacc>;
          static LF_TLS int cl2Ok = -1;
          if (cl2Ok < 0) {
            int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
            cl2Ok = 0;
            if (clSup) {
              CK(cudaFuncSetAttribute(kCl2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
              cudaLaunchConfig_t ocfg{};
              ocfg.gridDim = dim3(blocks); ocfg.blockDim = dim3(Layout::THREADS);
              ocfg.dynamicSmemBytes = Layout::BYTES; ocfg.stream = STREAM;
              cudaLaunchAttribute oa[1]{};
              oa[0].id = cudaLaunchAttributeClusterDimension;
              oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
              ocfg.attrs = oa; ocfg.numAttrs = 1;
              int active = 0;
              if (cudaOccupancyMaxActiveClusters(&active, kCl2, &ocfg) == cudaSuccess && active >= (int)(blocks / 2))
                cl2Ok = 1;
            }
          }
          if (p.q8_16) { fprintf(stderr, "flash90: packed e4m3 queries reached the generic mixed form (n=%d)\n", p.n); lfExit(1); }
          if (cl2Ok != 1) return false;
          cudaLaunchConfig_t cfg{};
          cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(Layout::THREADS);
          cfg.dynamicSmemBytes = Layout::BYTES; cfg.stream = STREAM;
          cudaLaunchAttribute at[2]{};
          at[0].id = cudaLaunchAttributeClusterDimension;
          at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
          at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          at[1].val.programmaticStreamSerializationAllowed = 1;
          cfg.attrs = at;
          cfg.numAttrs = ((trunkPdlMask(E8, p.n) & (1 << 3)) && pdlNow()) ? 2 : 1;
          CK(cudaLaunchKernelEx(&cfg, kCl2, p));
          return true;
        };
        auto dispatchExp = [&](auto peaksTag) -> bool {
          const bool useErel = (erelEnv >= 2) || (erelEnv == 1 && !E8);
          if constexpr (E8 || TILES <= 7) {
            if (useShort192s()) {
              PV_HACC_USED = true;
              if constexpr (!E8 && TILES == 7 && LAST == 16 && usePipe) {
                if (p.use195 && useErel) {
                  if (blocks == 132u && p.noGate && p.heads == 4 && p.n >= 385 && p.n <= 400) {
                    if (q6FoldEnv() != 0 && (q6NstEnv() == 4 ? launchQ6FoldCl2<2, 4>(p, blocks) : launchQ6FoldCl2<2, 5>(p, blocks))) return true;
                  }
                  return launchCl2(peaksTag, std::integral_constant<int, 24>{}, std::true_type{}, std::true_type{});
                }
              }
              if (useErel) return launchCl2(peaksTag, std::integral_constant<int, 24>{}, std::true_type{}, std::false_type{});
              return launchCl2(peaksTag, std::integral_constant<int, 24>{}, std::false_type{}, std::false_type{});
            }
          }
          const int expFma = approxExpAllowed() ? expFmaEnv : 0;
          if (expFma >= 2) {
            if (useErel) return launchCl2(peaksTag, std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{});
            return launchCl2(peaksTag, std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
          }
          if (expFma == 1) return launchCl2(peaksTag, std::integral_constant<int, 1>{}, std::false_type{}, std::false_type{});
          if (useErel) return launchCl2(peaksTag, std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{});
          return launchCl2(peaksTag, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
        };
        if constexpr (LAST == 16 && usePipe) {
          if (peaksEnv ? dispatchExp(std::true_type{}) : launchCl2(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{})) return;
        } else {
          if (launchCl2(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{})) return;
        }
      }
    }
    if (p.q8_16) { fprintf(stderr, "flash90: packed e4m3 queries reached the generic mixed form (n=%d)\n", p.n); lfExit(1); }
    if (p.use195) {
      fprintf(stderr, "flash90: HACC_PV_T CL2 launch unavailable for scaled V (n=%d)\n", p.n);
      lfExit(1);
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(E8, p.n), kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (NST == 4 && LAST == 16 && TILES >= 5) {
    static const bool pipeEnv = (TILES >= 7) ? !(getenv("AF3_FL_PIPE") && !atoi(getenv("AF3_FL_PIPE")))
                                             : !(getenv("AF3_FL_PIPE5") && !atoi(getenv("AF3_FL_PIPE5")));
    if (pipeEnv) { launchMode(std::true_type{}); return; }
  }
  launchMode(std::false_type{});
}
inline bool fl90Hacc16Cl2Ok(int sms) {
  static LF_TLS int ok = -1;
  if (ok >= 0) return ok == 1;
  ok = 0;
  int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
  if (!clSup || (sms & 1) != 0) return false;
  using Layout = RBLay<4, 4, 32, false, false, false, true, false, 14, 0, true, false, false, true, 2, true, 16>;
  auto kCl2 = flash90K<4, 4, half, 1, 32, false, false, false, true, false, false, true, 14, false, 0, 16, true, false, false, true, true, true, true, 24, true, true>;
  CK(cudaFuncSetAttribute(kCl2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
  cudaLaunchConfig_t ocfg{};
  ocfg.gridDim = dim3((unsigned)sms); ocfg.blockDim = dim3(Layout::THREADS);
  ocfg.dynamicSmemBytes = Layout::BYTES; ocfg.stream = STREAM;
  cudaLaunchAttribute oa[1]{};
  oa[0].id = cudaLaunchAttributeClusterDimension;
  oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
  ocfg.attrs = oa; ocfg.numAttrs = 1;
  int active = 0;
  if (cudaOccupancyMaxActiveClusters(&active, kCl2, &ocfg) == cudaSuccess && active >= sms / 2) ok = 1;
  return ok == 1;
}
template <bool E8, int TILES, int LAST = 16>
inline void mixedQueries(const Params& p, int sms) {
  // 4 K/V ring stages wherever SMEM allows (TILES=5/7/9 both 8-bit & 16-bit with ZERO_Y; AF3_FL_NST4=0 for 3 stages)
  constexpr bool fits4 = RBLay<4, 4, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, false, LAST>::BYTES <= 232448;
  if constexpr (fits4) {
    static const bool nst4 = !(getenv("AF3_FL_NST4") && !atoi(getenv("AF3_FL_NST4")));
    if (nst4) { mixedQueriesN<E8, TILES, LAST, 4>(p, sms); return; }
  }
  mixedQueriesN<E8, TILES, LAST, 3>(p, sms);
}
template <bool E8>
inline void oddQueries(const Params& p, int tiles, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if (last > 48) mixedQueries<E8, 9, BK>(p, sms);
  else if (last > 32) mixedQueries<E8, 9, 48>(p, sms);
  else if (last > 16) mixedQueries<E8, 9, 32>(p, sms);
  else if (tiles == 5) mixedQueries<E8, 5>(p, sms);
  else if (tiles == 7) mixedQueries<E8, 7>(p, sms);
  else mixedQueries<E8, 9>(p, sms);
}
// Per-map L2 promotion helper local to flash90 (never touches flash_tc5::map3 so diffusion keeps its own L2 policy).
inline CUtensorMapL2promotion l2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap map3L2p(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "flash90 map3L2p failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
// 2Q Resident bias for 577..640 (10 tiles, e.g. L=600) in BOTH 16-bit (NST=3, 231,504 B) and 8-bit (NST=4, 223,328 B):
// halves K/V TMA/DRAM traffic vs 1Q medBias with 98.8% SM balance (120 main * 46 + 12 spare * 40 on 132 SMs), MASK_BIAS, BIG_PROD PIPE, PEAKS, PDL.
template <bool E8, int LAST>
inline void medBias2Q(const Params& p, int sms) {
  constexpr int NST_M = E8 ? 4 : 3;
  static const int medPipe16 = getenv("AF3_FL_MED_PIPE")  ? atoi(getenv("AF3_FL_MED_PIPE"))  : 2; // 0/1/2
  static const int medPipe8  = getenv("AF3_FL_MED8_PIPE") ? atoi(getenv("AF3_FL_MED8_PIPE")) : 1; // 0=off, 1=pipe (BIG_PROD STACK:0, -50 ms at L=600 8b)
  static const int s16EfEnv  = getenv("AF3_FL_S16_EF")    ? atoi(getenv("AF3_FL_S16_EF"))    : 14; // 0=SFU, 6=25% cubic, 14=37.5% quad8 (default under --approx)
  static const int s8EfEnv   = getenv("AF3_FL_S8_EF")     ? atoi(getenv("AF3_FL_S8_EF"))     : 14; // 0=SFU, 6=25% cubic, 14=37.5% quad8 (default under --approx)
  const int s16Ef = approxExpAllowed() ? s16EfEnv : 0;
  const int s8Ef  = approxExpAllowed() ? s8EfEnv  : 0;
  const int mp = E8 ? medPipe8 : medPipe16;
  auto go = [&](auto pipeTag, auto erelTag, auto efTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, NST_M, 32, E8, true, E8, true, false, 10, 0, !E8, false, true, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 medBias2Q smem");
    auto kernel = flash90K<4, NST_M, half, 1, 32, E8, true, E8, true, true, false, LAST < BK, 10, false, 0, LAST, !E8, false, true, false, false, usePipe, true, EF, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(E8, p.n), kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (!E8) {
    if (mp >= 2) {
      if (s16Ef == 14) { go(std::true_type{}, std::true_type{}, std::integral_constant<int, 14>{}); return; }
      if (s16Ef == 6)  { go(std::true_type{}, std::true_type{}, std::integral_constant<int, 6>{}); return; }
      go(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{}); return;
    }
    if (mp == 1) { go(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{}); return; }
    go(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  } else {
    if (mp >= 1) {
      if (s8Ef == 14) { go(std::true_type{}, std::false_type{}, std::integral_constant<int, 14>{}); return; }
      if (s8Ef == 6)  { go(std::true_type{}, std::false_type{}, std::integral_constant<int, 6>{}); return; }
      go(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
    } else go(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  }
}
inline int s200PipeMode() {
  static const int v = getenv("AF3_FL_200_PIPE") ? atoi(getenv("AF3_FL_200_PIPE")) : 2;
  return v;
}
// 2Q Resident bias for 193..256 16-bit (4 tiles, e.g. L=200): NO_GATE, NST=4, QSLOTS=2, BIG_PROD PIPE=2, PEAKS, MASK_BIAS, LAST=16/32/48/64, PDL.
template <int LAST>
inline void shortBias200(const Params& p, unsigned blocks) {
  const int s200Pipe = s200PipeMode(); // 0/1/2
  auto go = [&](auto pipeTag, auto erelTag, auto efTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, 4, 32, false, true, false, true, false, 4, 0, true, false, false, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 shortBias200 smem");
    auto kernel = flash90K<4, 4, half, 1, 32, false, true, false, true, false, false, LAST < BK, 4, false, 0, LAST, true, false, false, false, false, usePipe, true, EF, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (s200Pipe >= 2 && use192sLevel2()) { PV_HACC_USED = true; go(std::true_type{}, std::true_type{}, std::integral_constant<int, 24>{}); return; }
  if (s200Pipe >= 2 && use279Approx()) { PV_HACC_USED = true; go(std::true_type{}, std::true_type{}, std::integral_constant<int, 25>{}); return; }
  if (s200Pipe >= 2) go(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{});
  else if (s200Pipe == 1) go(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  else go(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
}
// 2Q Resident bias for 193..256 8-bit (4 tiles, e.g. L=200): K8+Q8, NST=4, BT=4, FIX4 unrolled t=0..3, BIG_PROD PIPE+EARLY_REL (100% bit-exact).
template <int LAST>
inline void shortBias200_8(const Params& p, unsigned blocks) {
  const int s200Pipe = s200PipeMode();
  auto go = [&](auto pipeTag, auto erelTag, auto efTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, 4, 32, true, true, true, true, false, 4, 0, false, false, false, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 shortBias200_8 smem");
    auto kernel = flash90K<4, 4, half, 1, 32, true, true, true, true, false, false, LAST < BK, 4, false, 0, LAST, false, false, false, false, false, usePipe, true, EF, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (s200Pipe >= 2 && use192sLevel2()) { PV_HACC_USED = true; go(std::true_type{}, std::true_type{}, std::integral_constant<int, 24>{}); return; }
  if (s200Pipe >= 2 && use279Approx())  { PV_HACC_USED = true; go(std::true_type{}, std::true_type{}, std::integral_constant<int, 25>{}); return; }
  if (s200Pipe >= 2) go(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{});
  else if (s200Pipe == 1) go(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  else go(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
}
// Resident bias for 577..640 (10 half tiles, e.g. L=600) with NO_GATE, doKk, PEAKS, LAST<=16/32/48/64, BIG_PROD stepPipe (NST=4 PIPE=2 default), and PDL.
template <int LAST>
inline void medBias(const Params& p, int sms) {
  static const int medNst  = getenv("AF3_FL_MED_NST")  ? atoi(getenv("AF3_FL_MED_NST"))  : 4; // 3 or 4
  static const int medPipe = getenv("AF3_FL_MED_PIPE") ? atoi(getenv("AF3_FL_MED_PIPE")) : 2; // 0=off, 1=pipe, 2=pipe+erel
  auto go = [&](auto nstTag, auto pipeTag, auto erelTag) {
    constexpr int NST_M = decltype(nstTag)::value;
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    using Layout = RBLay<4, NST_M, 32, false, false, false, true, false, 10, 0, true, false, true, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 medBias smem");
    auto kernel = flash90K<4, NST_M, half, 1, 32, false, false, false, true, true, false, LAST < BK, 10, false, 0, LAST, true, false, true, false, false, usePipe, true, 0, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  auto goPipe = [&](auto nstTag) {
    if (medPipe >= 2) go(nstTag, std::true_type{}, std::true_type{});
    else if (medPipe == 1) go(nstTag, std::true_type{}, std::false_type{});
    else go(nstTag, std::false_type{}, std::false_type{});
  };
  if (medNst == 4) goPipe(std::integral_constant<int, 4>{});
  else             goPipe(std::integral_constant<int, 3>{});
}
// Resident bias for 769..832 (13 half tiles) and 833..896 (14 E4M3 tiles) on 114 SMs (H100A 04f2748).
template <bool E8, int LAST>
inline void longBias(const Params& p, int sms) {
  constexpr int tiles = E8 ? 14 : 13;
  static const bool lbPeaks = !(getenv("AF3_FL_LB_PEAKS") && !atoi(getenv("AF3_FL_LB_PEAKS")));
  static const int lbPipe = getenv("AF3_FL_LB_PIPE") ? atoi(getenv("AF3_FL_LB_PIPE")) : 2; // 0=off, 1=pipe, 2=pipe+erel (WRAP13+4DKV default on 16b)
  static const int s16EfEnv = getenv("AF3_FL_S16_EF") ? atoi(getenv("AF3_FL_S16_EF")) : 14;
  const int s16Ef = approxExpAllowed() ? s16EfEnv : 0;
  auto go = [&](auto pipeTag, auto peaksTag, auto erelTag, auto efTag) {
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool PK = decltype(peaksTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, tiles, 0, !E8, false, true, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 longBias smem");
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, tiles, false, 0, LAST, !E8, false, true, false, false, usePipe, PK, EF, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(E8, p.n), kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (!E8) {
    if (lbPipe >= 2) {
      if (s16Ef == 14) { go(std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 14>{}); return; }
      if (s16Ef == 6)  { go(std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 6>{}); return; }
      go(std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{}); return;
    }
    if (lbPipe == 1) { go(std::true_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{}); return; }
  }
  if (lbPeaks) go(std::false_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  else         go(std::false_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
}
// Four query tiles per round. Keep the keys and values from the first
// round in shared memory and stream only the bias for later rounds (H100A 37ba35e).
template <bool E8, int LAST>
inline void keepKV(const Params& p) {
  constexpr int tiles = E8 ? 16 : 12;
  using Layout = RBLay<4, 3, 32, E8, false, E8, false, false, tiles, 0, !E8, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 keepKV smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, false, false, false, LAST < BK, tiles, false, 0, LAST, !E8, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunchMask<3>(trunkPdlMask(E8, p.n), kernel, dim3((unsigned)(4 * p.rows)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <int LAST>
inline void streamRows16_4x2(const Params& p, int sms, bool useRh, bool oddSolo = false, int useHacc = -1, int efOverride = -1) {
  static const char* s16EfEnv = getenv("AF3_FL_S16_EF");
  const bool approxOk = approxExpAllowed();
  const int s16Ef = approxOk ? (efOverride >= 0 ? efOverride : (s16EfEnv ? atoi(s16EfEnv) : 14)) : 0;
  if (useHacc < 0) {
    static const char* pvHaccEnv = getenv("AF3_FL_PV_HACC");
    const int pvHaccMode = pvHaccEnv ? atoi(pvHaccEnv) : ((s16EfEnv && approxOk) ? 0 : 2);
    useHacc = (p.n <= flFastMax(false) && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvHaccMode : 0;
  }
  if (useHacc >= 1) { PV_HACC_USED = true; checkPvHaccScale(p.outSc, p.n, p.use195); }
  else if (p.outSc != 1.f) { fprintf(stderr, "flash90: scaled V reached FP32 4x2 kernel (n=%d)\n", p.n); lfExit(1); }
  constexpr size_t SMEM = 215120;
  Params ps = p;
  {
    const int qt1 = (ps.n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (ps.rows + 3) / 4;
    const int G = std::min(ps.items, sms);
    auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
    const int sm = (!oddSolo || G <= 1 || gcdInt(G, qtp) == 1) ? 0
                 : (gcdInt(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
                 : (gcdInt(G + 1, qtp) == 1) ? 2 : 3;
    fillItemDiv(ps, sms, qtp, 0, 0, rg4, 1, false, sm);
  }
  auto go = [&](auto rhTag, auto efTag, auto soloTag, auto haccTag) {
    constexpr bool RH = decltype(rhTag)::value;
    constexpr int EF = decltype(efTag)::value;
    constexpr bool SOLO = decltype(soloTag)::value;
    constexpr bool HACC = decltype(haccTag)::value;
    auto kernel = streamRows16_4x2K<LAST, RH, EF, SOLO, HACC>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  static const bool p6Off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                            (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  auto goEf = [&](auto rhTag, auto soloTag) {
    if (useHacc == 3 && lfmath::allowApprox2() && !p6Off) go(rhTag, std::integral_constant<int, 28>{}, soloTag, std::true_type{});
    else if (useHacc == 3 && lfmath::allowApprox())       go(rhTag, std::integral_constant<int, 24>{}, soloTag, std::true_type{});
    else if (useHacc == 2)                     go(rhTag, std::integral_constant<int, 16>{}, soloTag, std::true_type{});
    else if (useHacc == 1)                     go(rhTag, std::integral_constant<int, 14>{}, soloTag, std::true_type{});
    else if (s16Ef == 14)  go(rhTag, std::integral_constant<int, 14>{}, soloTag, std::false_type{});
    else if (s16Ef == 6)   go(rhTag, std::integral_constant<int, 6>{},  soloTag, std::false_type{});
    else if (s16Ef == 2)   go(rhTag, std::integral_constant<int, 2>{},  soloTag, std::false_type{});
    else                   go(rhTag, std::integral_constant<int, 0>{},  soloTag, std::false_type{});
  };
  auto goPlain = [&](auto rhTag, auto soloTag) {
    if (useHacc >= 1) go(rhTag, std::integral_constant<int, 0>{}, soloTag, std::true_type{});
    else              go(rhTag, std::integral_constant<int, 0>{}, soloTag, std::false_type{});
  };
  if (oddSolo) {
    if (useRh) { if (approxOk) goEf(std::true_type{}, std::true_type{});  else goPlain(std::true_type{}, std::true_type{}); }
    else       { if (approxOk) goEf(std::false_type{}, std::true_type{}); else goPlain(std::false_type{}, std::true_type{}); }
  } else {
    if (useRh) { if (approxOk) goEf(std::true_type{}, std::false_type{});  else goPlain(std::true_type{}, std::false_type{}); }
    else       { if (approxOk) goEf(std::false_type{}, std::false_type{}); else goPlain(std::false_type{}, std::false_type{}); }
  }
}
template <int LAST>
inline void streamRows16_4x3(const Params& p, int sms, bool useRh, int mode) {
  checkPvHaccScale(p.outSc, p.n, p.use195);
  Params ps = p;
  ps.bHint = (uint8_t)(biasHintMode() & 1);   // (fable #673)
  const int qt1 = (ps.n + BQ - 1) / BQ, nPair = (3 - (qt1 % 3)) % 3, nTrip = (qt1 - 2 * nPair) / 3;
  fillTailBal(ps, sms, 2, nTrip + nPair, nTrip);
  fillItemDiv(ps, sms, nTrip + nPair, nTrip, nPair, (ps.rows + 3) / 4, nPair == 0 ? 1 : (nTrip + nPair));
  constexpr size_t SMEM = 223296;
  auto go = [&](auto rhTag, auto efTag) {
    constexpr int EF = decltype(efTag)::value;
    if constexpr (flFz(EF) >= 100) {
      if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
        auto kernel = streamRows16_4x3K<LAST, decltype(rhTag)::value, flFz(EF) + 2000>;
        constexpr size_t SMEM_SP = SMEM + 64;
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        spDynArm(ps, false);
#endif
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        if constexpr (((EF % 400) / 200) != 0) ++BIAST16_LAUNCHES;
        return;
      }
      if constexpr ((EF % 200) == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x3K<LAST, decltype(rhTag)::value, flFz(EF) + 4000>;
        constexpr size_t SMEM_SP = SMEM + 64;
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        spDynArm(ps, false);
#endif
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        if constexpr (((EF % 400) / 200) != 0) ++BIAST16_LAUNCHES;
        return;
      }
    }
    auto kernel = streamRows16_4x3K<LAST, decltype(rhTag)::value, EF>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
      auto frozen = streamRows16_4x3K<LAST, decltype(rhTag)::value, flFz(EF)>;
      static LF_TLS bool readyFz = false;
      if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
      kernel = frozen;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
    if constexpr (((EF % 400) / 200) != 0) ++BIAST16_LAUNCHES;
  };
  static const bool p6Off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                            (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  auto goEf = [&](auto rhTag) {
#if !defined(AF3_BS16) || AF3_BS16
    if constexpr (LAST == 32 && decltype(rhTag)::value) {
      if (approxExpAllowed() && mode == 3 && lfmath::allowApprox2() && !p6Off && (ps.biasT || ps.qHp)) {
        if (ps.biasT && ps.qHp) { go(rhTag, std::integral_constant<int, 628>{}); return; }
        if (ps.qHp)             { go(rhTag, std::integral_constant<int, 428>{}); return; }
        if (ps.biasT)           { go(rhTag, std::integral_constant<int, 228>{}); return; }
      }
    }
#endif
    if (!approxExpAllowed())                                go(rhTag, std::integral_constant<int, 0>{});
    else if (mode == 3 && lfmath::allowApprox2() && !p6Off) go(rhTag, std::integral_constant<int, 28>{});
    else if (mode == 3 && lfmath::allowApprox())            go(rhTag, std::integral_constant<int, 24>{});
    else if (mode == 1)                          go(rhTag, std::integral_constant<int, 14>{});
    else                                         go(rhTag, std::integral_constant<int, 16>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
}

// (#723) From how many tokens on the 16-bit 4x4 kernel with a tail of 33..48 keys splits its producer over three warps
inline bool flMultiProd48(int n) {
  static const int lo = getenv("AF3_FL_MP48_MIN") ? atoi(getenv("AF3_FL_MP48_MIN")) : 961;
  return n >= lo;
}
// --- balanced item lists for the reuse passes of the sparse attention (AF3_FL_SP_LIST: 0 = off, 1 = 8-bit, 2 = 16-bit, 3 = both [default]; idea ORBIT, Matthew Caponi) ---
// A selecting pass records each slot's launch (record); before a reuse pass, outside any graph, plan() lays out the lists of all recorded
// slots, one CTA a slot; the reuse launch reads its slot's list where its deal is still the recorded one, else it runs the ordinary kernel.
inline int spListEnv() { static const int v = getenv("AF3_FL_SP_LIST") ? atoi(getenv("AF3_FL_SP_LIST")) : 3; return v; }
namespace splist {
using Kern = void (*)(Params);
using TabFn = void (*)(Params, uint32_t*);
using PlanFn = void (*)(Params, const uint32_t*, uint32_t*, const uint32_t*, int);
#if LF_FL_SP_DYN
struct Fns { Kern list = nullptr; TabFn tab = nullptr; PlanFn plan = nullptr; Kern dyn = nullptr; };     // (dyn: #1907, the 2xx kernel's ticket instance)
#else
struct Fns { Kern list = nullptr; TabFn tab = nullptr; PlanFn plan = nullptr; };
#endif
template <int LAST, bool RHV, int EXPF, bool SPLIT, bool BTV> inline Fns fns() {
#if LF_FL_SP_DYN
  Fns f; f.dyn = streamRows8_4x4K<LAST, RHV, EXPF + 300, SPLIT, true, true, BTV, 2, true>;
  if (!(spListEnv() & 1)) return f;
#else
  Fns f; if (!(spListEnv() & 1)) return f;
#endif
  if constexpr (RHV) { f.list = streamRows8_4x4K<LAST, true, EXPF + 100, SPLIT, true, true, BTV, 2, true>; f.tab = itemTable8K<LAST, EXPF, SPLIT>; f.plan = itemPlan8K<LAST, EXPF>; }
  return f;
}
// The stock planner chooses the launch first. Only the output address
// calculation differs in the alternate kernel. The caller separately grants
// each axis and records the layout actually dispatched for its consumer.
template <int Last, int Exp, bool Split, bool Column, int Store>
inline Kern orbitMatchReader(Kern stock, size_t smem) {
  if (stock != streamRows8_4x4K<Last, true, Exp, Split, true, true, Column, 2, true>) return nullptr;
  Kern packed = streamRows8_4x4K<Last, true, Exp, Split, true, true, Column, 2, true, Store>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(packed, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    ready = true;
  }
  return packed;
}
template <int Exp100, bool Column, int Store> inline Kern orbitMatchForm(Kern stock, size_t smem) {
  Kern k = orbitMatchReader<48, Exp100 + 24, true, Column, Store>(stock, smem);
  if (!k) k = orbitMatchReader<48, Exp100 + 28, false, Column, Store>(stock, smem);
  if (!k) k = orbitMatchReader<64, Exp100 + 26, false, Column, Store>(stock, smem);
  if (!k) k = orbitMatchReader<32, Exp100 + 27, false, Column, Store>(stock, smem);
  return k;
}
// The packed twin of the reader the planner picked, or null. The dense (1xx), selecting (2xx) and list (3xx)
// forms store the same way, so the grid and the item map do not matter here.
inline Kern orbitPackedReader(const Params& p, Kern stock, size_t smem, int layout, bool col) {
  if (layout != 11 || !p.out || !p.out8 || !p.noGate || p.nk || p.heads != 4 ||
      p.rows != p.n || p.outRowStride != (size_t)p.n * 128 || p.outPosStride != 128 || p.biasT != col) return nullptr;
  if (p.qBias && (SP_SLOT < 0 || SP_SLOT != GATE_OUT.spKey || (SP_SLOT & 1) != int(col))) return nullptr;
  auto pick = [&](auto colTag) -> Kern {
    constexpr bool C = decltype(colTag)::value; constexpr int S = C ? 5 : 1;
    Kern k = nullptr;
    if (!p.qBias) {   // (the <16, 124> form is the 400..600 reader of the plain HalfW2 join)
      k = orbitMatchForm<100, C, S>(stock, smem);
      return k ? k : orbitMatchReader<16, 124, false, C, S>(stock, smem);
    }
    k = orbitMatchForm<300, C, S>(stock, smem);
    if (!k) k = orbitMatchReader<32, 326, false, C, S>(stock, smem);
    return k ? k : orbitMatchForm<200, C, S>(stock, smem);
  };
  return col ? pick(std::true_type{}) : pick(std::false_type{});
}
struct Key {   // everything the item map reads
  TabFn tab; int n, rows, heads, items, grid, tailP, tailE, tailHA, tailHB, tailTotS, tailG0, fullWaves, rotMode, qOrd, nk; uint32_t invG, invQ, invF, invS, invH, invRg;
  bool operator==(const Key& o) const {
    return tab == o.tab && n == o.n && rows == o.rows && heads == o.heads && items == o.items && grid == o.grid && tailP == o.tailP && tailE == o.tailE && tailHA == o.tailHA && tailHB == o.tailHB &&
           tailTotS == o.tailTotS && tailG0 == o.tailG0 && fullWaves == o.fullWaves && rotMode == o.rotMode && qOrd == o.qOrd && nk == o.nk && invG == o.invG && invQ == o.invQ && invF == o.invF &&
           invS == o.invS && invH == o.invH && invRg == o.invRg;
  }
};
struct Cfg { Key key; Params p; PlanFn plan; uint32_t* table; };
inline LF_TLS std::vector<Cfg>* CFGS = nullptr;     // (a table is a function of its key alone: kept from fold to fold)
inline LF_TLS int SLOT_CFG[SP_SLOTS] = {};          // 1 + index of the slot's Cfg, 0 = none
inline LF_TLS bool PLANNED[SP_SLOTS] = {};
inline LF_TLS bool DIRTY = false;                   // a selecting pass ran since the last plan
inline LF_TLS uint32_t* IDS = nullptr;
inline Key keyOf(const Params& p, TabFn tab, int grid) {
  return Key{tab, p.n, p.rows, p.heads, p.items, grid, p.tailP, p.tailE, p.tailHA, p.tailHB, p.tailTotS, p.tailG0, p.fullWaves, (int)p.rotMode, (int)p.qOrd, p.nk, p.invG, p.invQ, p.invF, p.invS, p.invH, p.invRg};
}
inline bool slotLaunch(const Params& p) {
  return spListEnv() > 0 && spReuse() && SP_SLOT >= 0 && SP_SLOT < SP_SLOTS && p.heads == 4 && p.qBias == reinterpret_cast<const float*>(spSlotBase() + (size_t)SP_SLOT * SP_SLOT_WORDS);
}
inline void foldReset() { SP_LIST_RESET = false; for (int s = 0; s < SP_SLOTS; ++s) { SLOT_CFG[s] = 0; PLANNED[s] = false; } }
inline void record(const Params& p, const Fns& f, int grid) {
  if (!slotLaunch(p)) return;
  if (SP_LIST_RESET) foldReset();
  SLOT_CFG[SP_SLOT] = 0; PLANNED[SP_SLOT] = false;
  if (!f.list || p.rows > SP_LIST_MAX_ROWS || grid > SP_LIST_MAX_G || (p.items + grid - 1) / grid > 60) return;
  if (!CFGS) CFGS = new std::vector<Cfg>();
  const Key k = keyOf(p, f.tab, grid);
  for (size_t i = 0; i < CFGS->size(); ++i) if ((*CFGS)[i].key == k) { SLOT_CFG[SP_SLOT] = (int)i + 1; return; }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return;   // (a new shape first seen inside a capture: that slot keeps the ordinary kernel)
  Cfg c{k, p, f.plan, nullptr};
  const size_t words = (size_t)64 * grid + 1;
  CK(cudaMalloc(&c.table, words * 4)); CK(cudaMemsetAsync(c.table, 0, words * 4, STREAM));
  f.tab<<<(unsigned)grid, 64, 0, STREAM>>>(p, c.table); CK(cudaGetLastError());
  CFGS->push_back(c); SLOT_CFG[SP_SLOT] = (int)CFGS->size();
}
inline void plan() {     // before a reuse pass, on STREAM, never inside a capture
  if (!spListEnv() || !DIRTY || !CFGS || SP_LIST_RESET) return;
  DIRTY = false;
  if (!IDS) CK(cudaMalloc(&IDS, SP_SLOTS * 4));
  uint32_t ids[SP_SLOTS]; int at = 0;
  struct Run { int cfg, from, cnt; }; std::vector<Run> runs;
  for (size_t i = 0; i < CFGS->size(); ++i) {
    const int from = at;
    for (int s = 0; s < SP_SLOTS; ++s) if (SLOT_CFG[s] == (int)i + 1 && SP_CHOSEN[s]) { ids[at++] = (uint32_t)s; PLANNED[s] = true; }
    if (at > from) runs.push_back({(int)i, from, at - from});
  }
  if (!at) return;
  CK(cudaMemcpyAsync(IDS, ids, (size_t)at * 4, cudaMemcpyHostToDevice, STREAM));     // (pageable, below 64 KiB: staged before the call returns)
  for (const Run& r : runs) {
    const Cfg& c = (*CFGS)[r.cfg];
    c.plan<<<(unsigned)r.cnt, 640, 0, STREAM>>>(c.p, c.table, spSlotBase(), IDS + r.from, c.key.grid); CK(cudaGetLastError());
  }
  static const bool say = getenv("AF3_FL_SP_TRACE") && atoi(getenv("AF3_FL_SP_TRACE"));
  if (say) fprintf(stderr, "[FL_SP_LIST] planned %d slots in %d deals\n", at, (int)runs.size());
}
inline Kern choose(const Params& p, const Fns& f, int grid) {     // the list kernel of a reuse launch, or nullptr
  if (SP_LIST_RESET || SPARSE_SELECT_PASS || !slotLaunch(p) || !f.list || !PLANNED[SP_SLOT] || !SLOT_CFG[SP_SLOT]) return nullptr;
  return (*CFGS)[SLOT_CFG[SP_SLOT] - 1].key == keyOf(p, f.tab, grid) ? f.list : nullptr;
}
// Included inside fl90::splist, after choose(). All state belongs to the
// current worker just like the balanced-list planner. Never mutate a reader.
namespace orbit {
constexpr int pitch = 1408, workers = 132;
static_assert(pitch <= SP_LIST_MAX_ROWS && (pitch & 3) == 0 && workers <= SP_LIST_MAX_G);
// (#2101, ANaka: lengths in 600..1,408 that are not a multiple of 8. Opt-in build LF_ORBIT_V2=1; there AF3_ORBIT_ANY_LEN=0 restores the
//  multiple-of-8 rule. The masks then cover the rows [0, L4), L4 = n rounded up to 4: the padding rows of the last group carry list items)
inline bool anyLen() {
#if defined(LF_ORBIT_V2) && LF_ORBIT_V2
  static const bool v = !(getenv("AF3_ORBIT_ANY_LEN") && atoi(getenv("AF3_ORBIT_ANY_LEN")) == 0);
  return v;
#else
  return false;
#endif
}
inline bool eligibleLen(int n) { return n >= 600 && n <= pitch && (anyLen() || (n & 7) == 0); }
inline bool enabled() {
  static const bool v = !(getenv("AF3_ORBIT_SELECTIVE") && atoi(getenv("AF3_ORBIT_SELECTIVE")) == 0);
  return v;
}
inline bool enabled16() {
  static const bool v = !(getenv("AF3_ORBIT_SELECTIVE16") && atoi(getenv("AF3_ORBIT_SELECTIVE16")) == 0);
  return v;
}
inline bool rowSkip16() {
  static const bool v = !(getenv("AF3_ORBIT16_ROW") && atoi(getenv("AF3_ORBIT16_ROW")) == 0);
  return v;
}
inline bool audit() {
  static const bool v = getenv("AF3_ORBIT_AUDIT") && atoi(getenv("AF3_ORBIT_AUDIT")) == 1;
  return v;
}
struct State {
  bool recording = false, stale = true, mismatch = false, is16 = false;
  int row = -1, pending = -1, pendingRow = -1, pendingCol = -1, n = 0;
  int config[SP_SLOTS] = {};
  bool matched[SP_SLOTS] = {};
};
inline LF_TLS State st;
inline LF_TLS uint32_t* masks = nullptr;
struct Selection { unsigned char use[SP_SLOTS]; };

// One CTA per direction/slot. Every output bit in [0, L4) is rewritten, including
// inactive slots, when a new generation of sparse lists is selected.
static __global__ void unionK(const uint32_t* slots, uint32_t* live, Selection use, int n, bool is16) {
  const int id = blockIdx.x, lane = threadIdx.x;
  const int L4 = (n + 3) & ~3, L8 = (n + 7) & ~7;     // (#2101: = n at a multiple of 8)
  if (n <= 0 || L4 > pitch) return;
  const auto* slot = slots + (size_t)id * SP_SLOT_WORDS;
  auto* out = live + id * pitch;
  const int tiles = (n+63)/64;
  const bool flagOk = (slot[1] & ~96u) == 2u || (!is16 && slot[1] == (2u | 96u | 128u));  // both widths use the tail bit from the consumed job mask
  if (!use.use[id] || slot[0] != 2 || !flagOk || slot[2] != (unsigned)tiles ||
      slot[3] != 4 || slot[6]) {
    for (int i = lane; i < L4; i += blockDim.x) out[i] = ~0u;
    return;
  }
  __shared__ unsigned bits[pitch], bad;
  if (!lane) bad = 0;
  for (int i = lane; i < L4; i += blockDim.x) bits[i] = 0;
  __syncthreads();
  for (int j = lane; j < workers*64; j += blockDim.x) {
    const auto* job = slot + SP_LIST_AT + (j >> 6)*128 + (j & 63);
    const unsigned d = job[0];
    if (!d) continue;
    const int w = d >> 16, off = (d & 65535u) - 16, task = off >> 5, qt0 = off & 31;
    const unsigned b = job[64];
    const bool qtBad = is16 ? (qt0 >= tiles || qt0 + w > tiles + (w == 2 ? 1 : 0)) : (qt0 + w > tiles);
    // (#2101: items of the padding row group [L4, L8) are legal and set no bit; a two-row item may end at L4. At a multiple of 8 this
    //  accepts and rejects exactly what the test on n did: a two-row item has (task & 4) == 0, so task + 4 < n there)
    if (off < 0 || task >= L8 || w < 2 || w > 4 || qtBad ||
        (w == 2 && ((task & 4) || task >= L4)) || !b || (b >> tiles)) {
      atomicExch(&bad, 1u);
      continue;
    }
    if (task < L4) {
      atomicOr(bits+task, b);
      if (w == 2 && task+4 < L4) atomicOr(bits+task+4, b);
    }
  }
  __syncthreads();
  for (int i = lane; i < L4; i += blockDim.x) if (!bits[i]) atomicExch(&bad, 1u);
  __syncthreads();
  for (int i = lane; i < L4; i += blockDim.x) out[i] = bad ? ~0u : bits[i];
}
inline bool ready(int slot, int n, bool is16 = false) {
  if (!CFGS || SP_LIST_RESET || !SPARSE_PASS || SPARSE_SELECT_PASS || SP_PROBE_PASS ||
      !spReuse() || !(spListEnv() & (is16 ? 2 : 1)) || PV_HACC_OFF || PV_HACC_HOLD || CONF_LAST_BLOCK ||
      TRI_KEY_PASS || slot < 0 || slot >= SP_SLOTS || (slot >= SP_CONF_SLOT_BASE && slot < 112) ||
      (slot >= 112 && (spWhereEnv() & 10) == 10) || !SP_CHOSEN[slot] ||
      !PLANNED[slot] || !SLOT_CFG[slot]) return false;
  const auto& k = (*CFGS)[SLOT_CFG[slot]-1].key;
  return k.n == n && k.rows == n && k.heads == 4 && k.grid == workers && !k.nk;
}
inline void begin(int n, bool is16 = false) {
  st = State{};
  if (!eligibleLen(n) || !spReuse() || !(spListEnv() & (is16 ? 2 : 1))) return;
  if (!masks) {
    const cudaError_t err = cudaMalloc(&masks, SP_SLOTS*pitch*sizeof(uint32_t));
    if (err == cudaErrorMemoryAllocation) { cudaGetLastError(); masks = nullptr; return; }
    CK(err);
  }
  st.recording = true;
  st.is16 = is16;
  st.n = n;
}
inline void armRow(const char* pre) {
  if (!st.recording) return;
  int blk = -1;
  st.row = pairformerSparseEligible(pre, &blk) ? 2*blk : -1;
}
inline const unsigned* bind(int n, bool col) {
  if (!st.recording || st.is16 || n != st.n) return nullptr;
  const int id = col ? GATE_OUT.spKey : st.row;
  if (id < 0 || (id & 1) != int(col) || !ready(id,n,false) || !ready(id^1,n,false)) return nullptr;
  if (st.pending >= 0 || st.config[id]) { st.mismatch = true; return nullptr; }
  st.config[id] = SLOT_CFG[id];
  st.pending = id;
  return masks + pitch*id;
}
inline void bindBoth16(int n, const unsigned*& rowMask, const unsigned*& colMask) {
  rowMask = nullptr; colMask = nullptr;
  if (!st.recording || !st.is16 || n != st.n) return;
  const int id = st.row;
  if (id < 0 || (id & 1) != 0 || !ready(id,n,true) || !ready(id^1,n,true)) return;
  if (st.pendingRow >= 0 || st.pendingCol >= 0 || st.config[id] || st.config[id^1]) { st.mismatch = true; return; }
  st.config[id] = SLOT_CFG[id];
  st.config[id^1] = SLOT_CFG[id^1];
  st.pendingRow = id;
  st.pendingCol = id^1;
  rowMask = masks + pitch*id;
  colMask = masks + pitch*(id^1);
}
// Only called once the existing 8-bit list dispatch has passed its full key
// comparison. No work in a graph runs before this handshake has completed.
inline void confirm(int id) {
  if (!st.recording || st.is16 || st.pending < 0) return;
  if (id != st.pending || st.config[id] != SLOT_CFG[id]) st.mismatch = true;
  else st.matched[id] = true;
  st.pending = -1;
}
inline void confirm16(int id) {
  if (!st.recording || !st.is16 || (st.pendingRow < 0 && st.pendingCol < 0)) return;
  if (id == st.pendingRow) {
    if (st.config[id] != SLOT_CFG[id]) st.mismatch = true;
    else st.matched[id] = true;
    st.pendingRow = -1;
  } else if (id == st.pendingCol) {
    if (st.config[id] != SLOT_CFG[id]) st.mismatch = true;
    else st.matched[id] = true;
    st.pendingCol = -1;
  } else {
    st.mismatch = true;
  }
}
inline void finish() {
  if (st.pending >= 0 || st.pendingRow >= 0 || st.pendingCol >= 0) st.mismatch = true;
  st.recording = false;
  st.row = -1;
}
inline void publish(int n, int pass) {
  if (!st.n || !masks) return;
  if (st.stale) {
    Selection use{};
    static const bool full = getenv("AF3_ORBIT_FORCE_FULL") && atoi(getenv("AF3_ORBIT_FORCE_FULL")) == 1;
    int count = 0;
    if (!full && !st.mismatch && n == st.n) {
      for (int s = 0; s < SP_SLOTS; s += 2) {
        if (st.matched[s] && st.matched[s+1] && ready(s,n,st.is16) && ready(s+1,n,st.is16) &&
            st.config[s] == SLOT_CFG[s] && st.config[s+1] == SLOT_CFG[s+1]) {
          use.use[s] = use.use[s+1] = 1;
          ++count;
        }
      }
    }
    unionK<<<SP_SLOTS, 256, 0, STREAM>>>(spSlotBase(), masks, use, st.n, st.is16);
    CK(cudaGetLastError());
    st.stale = false;
    if (audit()) {
      std::vector<uint32_t> check(SP_SLOTS*pitch);
      CK(cudaMemcpyAsync(check.data(), masks, check.size()*4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      unsigned kept = 0, total = 0, full4 = 0, pair2 = 0, evenZero = 0, evenGrp = 0, oddKept = 0, oddTot = 0, allZero = 0, allGrp = 0;
      const int aL4 = (st.n + 3) & ~3;     // (#2101: the audit covers the padded rows too)
      const unsigned all = (1u << ((st.n+63)/64))-1;
      const unsigned nTiles = (st.n+63)/64;
      for (int s = 0; s < SP_SLOTS; ++s) {
        for (int i = 0; i < aL4; ++i) {
          if (!use.use[s] && check[s*pitch+i] != ~0u) { fprintf(stderr, "invalid ORBIT fallback\n"); lfExit(1); }
          if (use.use[s]) { kept += __builtin_popcount(check[s*pitch+i] & all); total += nTiles; }
        }
        if (use.use[s]) {
          for (int i = 0; i < aL4; i += 4) {
            const unsigned a = check[s*pitch+i], b = check[s*pitch+i+1], c = check[s*pitch+i+2], d = check[s*pitch+i+3];
            const unsigned f4 = a & b & c & d & all;
            full4 += __builtin_popcount(f4);
            pair2 += __builtin_popcount((((a & b) | (b & c) | (c & d)) & ~f4) & all);
            allZero += __builtin_popcount((~(a | b | c | d)) & all); allGrp += nTiles;
            if (!(s & 1)) { evenZero += __builtin_popcount((~(a | b | c | d)) & all); evenGrp += nTiles; }
            else { oddKept += __builtin_popcount(a & all) + __builtin_popcount(b & all) + __builtin_popcount(c & all) + __builtin_popcount(d & all); oddTot += 4 * nTiles; }
          }
        }
      }
      fprintf(stderr, "[ORBIT_PLAN] n=%d pass=%d pairs=%d mismatch=%d kept=%u total=%u full=%d F=%u S=%u req2=%.4f evenZero=%u/%u oddKept=%u/%u allZero=%u/%u\n",
              n,pass,count,(int)st.mismatch,kept,total,(int)full,full4,pair2,
              (kept > 3*full4) ? double(pair2)/double(kept - 3*full4) : 0.0, evenZero, evenGrp, oddKept, oddTot, allZero, allGrp);
    }
  }
  if (audit()) fprintf(stderr, "[ORBIT_REUSE] n=%d pass=%d\n", n, pass);
}
} // namespace orbit
// The 16-bit sparse launch: true = the list kernel ran. A selecting pass is recorded, and runs the ordinary kernel.
template <int LAST, bool RHV, int EXPF, bool SPLIT, bool BTV, bool HPV, bool QPV> inline bool run16(const Params& ps, int sms, size_t smem) {
  if constexpr (EXPF == 2128 || EXPF == 2130 || EXPF == 2328) {
    if (!(spListEnv() & 2)) return false;
    const int grid = std::min(ps.items, sms);
    Fns f; f.list = streamRows16_4x4K<LAST, RHV, EXPF + 4000, SPLIT, BTV, HPV, QPV>; f.tab = itemTable16K<LAST, RHV, EXPF, SPLIT, HPV>; f.plan = itemPlan16K<LAST, EXPF>;
    if (SPARSE_SELECT_PASS) { record(ps, f, grid); return false; }
    Kern lk = choose(ps, f, grid);
    if (!lk) return false;
    orbit::confirm16(SP_SLOT);
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(lk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem + 512))); ready = true; }
#if LF_FL_SP_DYN
    ++SP_LIST_HITS;
#endif
    trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), lk, dim3((unsigned)grid), dim3(640), smem + 512, ps);
    return true;
  }
  return false;
}
}  // namespace splist
template <int LAST>
inline void streamRows16_4x4(const Params& p, int sms, bool useRh, int mode, bool hPair = false) {
  checkPvHaccScale(p.outSc, p.n, p.use195);
  Params ps = p;
  // (#2148 for the 16-bit readers, storage only: head planes, and the column output transposed. Strides are run-time values,
  //  so every form of this reader - dense, selecting, lists - takes it without a kernel of its own.)
  if (const int layout = orbitLayout(ps.n); layout == 11 && ps.out && ps.out8 && ps.noGate && ps.heads == 4 && ps.rows == ps.n &&
      ps.outRowStride == (size_t)ps.n * 128 && ps.outPosStride == 128) {
    ps.hPlane = true;
    ps.outRowStride = orbitIsColumn() ? 32 : (size_t)ps.n * 32;
    ps.outPosStride = orbitIsColumn() ? (size_t)ps.n * 32 : 32;
    orbitMark(layout);
  }
  ps.mProd = flMultiProd48(ps.n) ? 1 : 0;   // (#723)
  ps.bHint = (uint8_t)(biasHintMode() & 1);   // (fable #673)
  const int qt1 = (ps.n + BQ - 1) / BQ, nPair = (4 - (qt1 % 4)) % 4, nTrip = (qt1 - 3 * nPair) / 4;
  static const bool p6Off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                            (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  static const bool fl16HpairQ6 = !(getenv("AF3_FL16_HPAIR_Q6") && !atoi(getenv("AF3_FL16_HPAIR_Q6")));
  const bool useP6 = lfmath::allowApprox2() && !p6Off;
  constexpr size_t SMEM = 198656 + 6 * 8;
  auto goSplit = [&](auto efTag, auto btTag, auto qpkTag) {
    constexpr bool BTV = decltype(btTag)::value, QPV = decltype(qpkTag)::value;
#if !defined(AF3_BS16) || AF3_BS16
    constexpr size_t SMEM = decltype(efTag)::value == 0 ? 198656 + 6 * 8 : 231424 + 10 * 8;   // (#788: six query tiles in the bias-stationary body)
#else
    constexpr size_t SMEM = 198656 + 6 * 8;
#endif
    ps.mProd = 1;
    if constexpr (flFz(decltype(efTag)::value) >= 100) {
      if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, true, flFz(decltype(efTag)::value) + 2000, true, BTV, false, QPV>;
        constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        constexpr size_t SMEM_SP_DYN = SMEM + 96;
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
        if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
        if (splist::run16<LAST, true, flFz(decltype(efTag)::value) + 2000, true, BTV, false, QPV>(ps, sms, SMEM_SP)) return;
        spDynArm(ps, false);
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
        if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
        if (splist::run16<LAST, true, flFz(decltype(efTag)::value) + 2000, true, BTV, false, QPV>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
        return;
      }
      if constexpr (decltype(efTag)::value == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, true, flFz(decltype(efTag)::value) + 4000, true, BTV, false, QPV>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        constexpr size_t SMEM_SP = SMEM + 96;
#else
        constexpr size_t SMEM_SP = SMEM + 64;
#endif
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
        if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        spDynArm(ps, false);
#endif
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        return;
      }
    }
    auto kernel = streamRows16_4x4K<LAST, true, decltype(efTag)::value, true, BTV, false, QPV>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    if constexpr (flFz(decltype(efTag)::value) >= 100) if (flFrozen16(ps, true)) {
      auto frozen = streamRows16_4x4K<LAST, true, flFz(decltype(efTag)::value), true, BTV, false, QPV>;
      static LF_TLS bool readyFz = false;
      if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
      kernel = frozen;
    }
    if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
    trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  if constexpr (LAST == 48) {
    const bool plain = !ps.qHp && !ps.biasT, combo = approxExpAllowed() && useP6;   // (#792: EF 28 forms read BT / QPK)
    if ((plain || combo) && useRh && (!approxExpAllowed() || (mode == 3 && lfmath::allowApprox())) && fillSplit16(ps, sms, qt1)) {
      fillItemDiv(ps, sms, 4, 0, 0, (ps.rows + 3) / 4, 1);
      if (!approxExpAllowed()) goSplit(std::integral_constant<int, 0>{}, std::false_type{}, std::false_type{});
      else if (useP6) {
        constexpr auto E28 = std::integral_constant<int, 28>{};
        if (ps.biasT) { if (ps.qHp) goSplit(E28, std::true_type{}, std::true_type{}); else goSplit(E28, std::true_type{}, std::false_type{}); }
        else          { if (ps.qHp) goSplit(E28, std::false_type{}, std::true_type{}); else goSplit(E28, std::false_type{}, std::false_type{}); }
      }
      else                     goSplit(std::integral_constant<int, 24>{}, std::false_type{}, std::false_type{});
      return;
    }
  }
#if !defined(AF3_BS16) || AF3_BS16
  static const bool flP8 = !(getenv("AF3_FL_P8") && !atoi(getenv("AF3_FL_P8")));
  if constexpr (LAST == 64 || LAST == 32 || LAST == 16) {
    // (claude #825: any row count in the row-major form - its item map never reads the group count, rows past the end are zero-filled by the
    // TMA and never written (writeOutRow's live test) - where rows % 8 == 0 kept seven lengths in eight of 4q + 2 on the 4x4 + 4x3 mix.
    // The head-major form divides by rows / 8 in the kernel and keeps whole groups. AF3_FL_P8_ANY=0: as before)
    // (C367: p8Rg8 = (p.rows + 7) / 8 unlocks P8 for Blk32K/qHp/biasT on n%8 != 0 too; AF3_P8_BLK32K=0 rolls back to RH-only)
    static const bool p8AnyRows = !(getenv("AF3_FL_P8_ANY") && !atoi(getenv("AF3_FL_P8_ANY")));
    static const bool p8Blk32kEnv = !(getenv("AF3_P8_BLK32K") && !atoi(getenv("AF3_P8_BLK32K")));
    // (fable: LAST 16 in dense level-2 passes only, p8Tail16 - its unit holds no list forms, so a selection that reaches it stops here)
    if constexpr (LAST == 16) if (p8Tail16() && ps.qBias != nullptr) {
      fprintf(stderr, "flash90: P8 pair items at a 16-key tail have no list form (%d tokens, a selection in a dense pass)\n", ps.n);
      lfExit(1);
    }
    if (flP8 && (LAST != 16 || p8Tail16()) && (qt1 % 4) == 2 && ((ps.rows % 8) == 0 || (p8AnyRows && (p8Blk32kEnv || (useRh && !ps.qHp && !ps.biasT)))) && mode == 3 && lfmath::allowApprox() && approxExpAllowed()) {
      constexpr size_t SMEM_P8 = 231424 + 6 * 8;
      const int p8Per = 2 * (qt1 / 4) + 1;
      ps.items = ps.heads * ((ps.rows + 7) / 8) * p8Per;
      fillItemDiv(ps, sms, p8Per, 0, 0, (ps.rows + 7) / 8, p8Per);
      auto launchP8 = [&](auto rhTag, auto btTag) {
        constexpr bool RHV = decltype(rhTag)::value, BTV = decltype(btTag)::value;   // (GCC 11 rejects decltype(rhTag)::value inside the nested if constexpr below)
        auto goP8 = [&](auto efTag, auto qpkTag) {
          if constexpr (LAST != 16 && flFz(decltype(efTag)::value) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, RHV, flFz(decltype(efTag)::value) + 2000, false, BTV, false, decltype(qpkTag)::value>;
              constexpr size_t SMEM_SP = SMEM_P8 + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP_DYN = SMEM_P8 + 96;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
              if constexpr (BTV) ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, RHV, flFz(decltype(efTag)::value) + 2000, false, BTV, false, decltype(qpkTag)::value>(ps, sms, SMEM_SP)) return;
              spDynArm(ps, false);
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              if constexpr (BTV) ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, RHV, flFz(decltype(efTag)::value) + 2000, false, BTV, false, decltype(qpkTag)::value>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
              return;
            }
            if constexpr (decltype(efTag)::value == 30) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, RHV, flFz(decltype(efTag)::value) + 4000, false, BTV, false, decltype(qpkTag)::value>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP = SMEM_P8 + 96;
#else
              constexpr size_t SMEM_SP = SMEM_P8 + 64;
#endif
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              if constexpr (BTV) ++BIAST16_LAUNCHES;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              spDynArm(ps, false);
#endif
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
          }
          auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, decltype(efTag)::value, false, decltype(btTag)::value, false, decltype(qpkTag)::value>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_P8)); ready = true; }
          if constexpr (flFz(decltype(efTag)::value) >= 100) if (flFrozen16(ps, true)) {
            auto frozen = streamRows16_4x4K<LAST, RHV, flFz(decltype(efTag)::value), false, BTV, false, decltype(qpkTag)::value>;
            static LF_TLS bool readyFz = false;
            if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_P8)); readyFz = true; }
            kernel = frozen;
          }
          if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
          trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_P8, ps);
        };
        auto goP8Q = [&](auto efTag) {
          if (ps.qHp) goP8(efTag, std::true_type{});
          else        goP8(efTag, std::false_type{});
        };
        if (useP6) goP8Q(std::integral_constant<int, 30>{});
        else       goP8Q(std::integral_constant<int, 26>{});
      };
      if (useRh) launchP8(std::true_type{}, std::false_type{});
      else if (ps.biasT) launchP8(std::false_type{}, std::true_type{});
      else launchP8(std::false_type{}, std::false_type{});
      return;
    }
  }
#endif
  fillTailBal(ps, sms, 3, nTrip + nPair, nTrip);
  // (#1257, ChatGPT's rule + fable's test: with paired heads the (query group, head of the pair) pattern repeats every 2 qtp items, so a
  //  wave shift coprime to qtp alone can leave every CTA on one head of the pair for all its full waves; with sparse masks the two heads
  //  cost unequal work. Sparse launches ask for 2 qtp. Same items, same bytes, other owners; the tail plan and denQ are unchanged)
  fillItemDiv(ps, sms, nTrip + nPair, nTrip, nPair, (ps.rows + 3) / 4, nPair == 0 ? 1 : ((hPair && ps.qBias != nullptr) ? 2 : 1) * (nTrip + nPair));
  auto go = [&](auto rhTag, auto efTag) {
    constexpr int EF = decltype(efTag)::value;
    constexpr bool IS_EF24 = (EF == 24 || EF == 28);
    if constexpr (!decltype(rhTag)::value && (EF == 0 || IS_EF24)) {
      if (ps.biasT) {   // (fable, #333 for 16-bit: BT forms exist for the Blk32K call's row-major items + plain / mode-3 exps only - biasT16Takes)
        auto launchBT = [&](auto qpkTag) {
          if constexpr (flFz(EF) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, false, flFz(EF) + 2000, false, true, false, decltype(qpkTag)::value>;
              constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP_DYN = SMEM + 96;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
              ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, false, flFz(EF) + 2000, false, true, false, decltype(qpkTag)::value>(ps, sms, SMEM_SP)) return;
              spDynArm(ps, false);
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, false, flFz(EF) + 2000, false, true, false, decltype(qpkTag)::value>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
              return;
            }
            if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, false, flFz(EF) + 4000, false, true, false, decltype(qpkTag)::value>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP = SMEM + 96;
#else
              constexpr size_t SMEM_SP = SMEM + 64;
#endif
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              ++BIAST16_LAUNCHES;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              spDynArm(ps, false);
#endif
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
          }
          auto kernel = streamRows16_4x4K<LAST, false, EF, false, true, false, decltype(qpkTag)::value>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
          if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
            auto frozen = streamRows16_4x4K<LAST, false, flFz(EF), false, true, false, decltype(qpkTag)::value>;
            static LF_TLS bool readyFz = false;
            if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
            kernel = frozen;
          }
          ++BIAST16_LAUNCHES;
          trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        };
        if (ps.qHp) launchBT(std::true_type{});
        else        launchBT(std::false_type{});
        return;
      }
    }
    if constexpr (decltype(rhTag)::value && LAST == 48 && (EF == 28 || EF == 228)) {
      constexpr bool IS_Q6OPT = (EF == 228);
      constexpr size_t SMEM = IS_Q6OPT ? (231424 + 10 * 8) : (198656 + 6 * 8);
      if (ps.biasT) {   // (gemini #789: ROW_HEADS LAST48 EF28 BT forms, both HPAIR and stock order, both packed and unpacked Q)
        auto launchRhBT = [&](auto hpTag, auto qpkTag) {
          constexpr bool HPV = decltype(hpTag)::value, QPV = decltype(qpkTag)::value;
          if constexpr (flFz(EF) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 2000, false, true, HPV, QPV>;
              constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP_DYN = SMEM + 96;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
              ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, true, HPV, QPV>(ps, sms, SMEM_SP)) return;
              spDynArm(ps, false);
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              ++BIAST16_LAUNCHES;
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, true, HPV, QPV>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
              return;
            }
            if constexpr (EF == 28 || EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, true, HPV, QPV>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP = SMEM + 96;
#else
              constexpr size_t SMEM_SP = SMEM + 64;
#endif
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              ++BIAST16_LAUNCHES;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              spDynArm(ps, false);
#endif
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
          }
          auto kernel = streamRows16_4x4K<LAST, true, EF, false, true, HPV, QPV>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
          if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
            auto frozen = streamRows16_4x4K<LAST, true, flFz(EF), false, true, HPV, QPV>;
            static LF_TLS bool readyFz = false;
            if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
            kernel = frozen;
          }
          ++BIAST16_LAUNCHES;
          trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        };
        if constexpr (IS_Q6OPT) {
          if (hPair) launchRhBT(std::true_type{}, std::true_type{});
          else       launchRhBT(std::false_type{}, std::true_type{});
        } else {
          if (hPair) { if (ps.qHp) launchRhBT(std::true_type{}, std::true_type{}); else launchRhBT(std::true_type{}, std::false_type{}); }
          else       { if (ps.qHp) launchRhBT(std::false_type{}, std::true_type{}); else launchRhBT(std::false_type{}, std::false_type{}); }
        }
        return;
      }
      if constexpr (IS_Q6OPT) {
        if (hPair) {
          if constexpr (flFz(EF) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 2000, false, false, true, true>;
              constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP_DYN = SMEM + 96;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, true, true>(ps, sms, SMEM_SP)) return;
              spDynArm(ps, false);
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, true, true>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
              return;
            }
            if constexpr (EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, true, true>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP = SMEM + 96;
#else
              constexpr size_t SMEM_SP = SMEM + 64;
#endif
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              spDynArm(ps, false);
#endif
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
          }
          auto kernel = streamRows16_4x4K<LAST, true, EF, false, false, true, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
          if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
            auto frozen = streamRows16_4x4K<LAST, true, flFz(EF), false, false, true, true>;
            static LF_TLS bool readyFz = false;
            if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
            kernel = frozen;
          }
          trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        } else {
          if constexpr (flFz(EF) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 2000, false, false, false, true>;
              constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP_DYN = SMEM + 96;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, false, true>(ps, sms, SMEM_SP)) return;
              spDynArm(ps, false);
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, false, true>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
              return;
            }
            if constexpr (EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, false, true>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              constexpr size_t SMEM_SP = SMEM + 96;
#else
              constexpr size_t SMEM_SP = SMEM + 64;
#endif
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
              spDynArm(ps, false);
#endif
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
          }
          auto kernel = streamRows16_4x4K<LAST, true, EF, false, false, false, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
          if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
            auto frozen = streamRows16_4x4K<LAST, true, flFz(EF), false, false, false, true>;
            static LF_TLS bool readyFz = false;
            if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
            kernel = frozen;
          }
          trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        }
        return;
      }
    }
    if constexpr (decltype(rhTag)::value && IS_EF24) {
      if (hPair && !ps.qHp) {   // (fable, ChatGPT #676: the pair-order instance; anything else reached with hPair set runs the stock order)
        if constexpr (flFz(EF) >= 100) {
          if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 2000, false, false, true>;
            constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            constexpr size_t SMEM_SP_DYN = SMEM + 96;
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
            if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, true, false>(ps, sms, SMEM_SP)) return;
            spDynArm(ps, false);
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
            if (splist::run16<LAST, true, flFz(EF) + 2000, false, false, true, false>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
            return;
          }
          if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, true>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            constexpr size_t SMEM_SP = SMEM + 96;
#else
            constexpr size_t SMEM_SP = SMEM + 64;
#endif
            static LF_TLS bool readySpN = false;
            if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            spDynArm(ps, false);
#endif
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
            return;
          }
        }
        auto kernel = streamRows16_4x4K<LAST, true, EF, false, false, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
        if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
          auto frozen = streamRows16_4x4K<LAST, true, flFz(EF), false, false, true>;
          static LF_TLS bool readyFz = false;
          if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
          kernel = frozen;
        }
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        return;
      }
    }
    if constexpr (EF == 0 || IS_EF24) {
      if (ps.qHp) {
        if constexpr (flFz(EF) >= 100) {
          if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(EF) + 2000, false, false, false, true>;
            constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            constexpr size_t SMEM_SP_DYN = SMEM + 96;
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
            if (splist::run16<LAST, decltype(rhTag)::value, flFz(EF) + 2000, false, false, false, true>(ps, sms, SMEM_SP)) return;
            spDynArm(ps, false);
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
            if (splist::run16<LAST, decltype(rhTag)::value, flFz(EF) + 2000, false, false, false, true>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
            return;
          }
          if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(EF) + 4000, false, false, false, true>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            constexpr size_t SMEM_SP = SMEM + 96;
#else
            constexpr size_t SMEM_SP = SMEM + 64;
#endif
            static LF_TLS bool readySpN = false;
            if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
            spDynArm(ps, false);
#endif
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
            return;
          }
        }
        auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, EF, false, false, false, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
        if constexpr (flFz(EF) >= 100) if (flFrozen16(ps, true)) {
          auto frozen = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(EF), false, false, false, true>;
          static LF_TLS bool readyFz = false;
          if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
          kernel = frozen;
        }
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
        return;
      }
    }
    if (ps.qHp) { fprintf(stderr, "flash90: QPK16 unsupported ef=%d rh=%d\n", decltype(efTag)::value, (int)decltype(rhTag)::value); lfExit(1); }
    if constexpr (flFz(decltype(efTag)::value) >= 100) {
      if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value) + 2000>;
        constexpr size_t SMEM_SP = SMEM + 64;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        constexpr size_t SMEM_SP_DYN = SMEM + 96;
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP_DYN)); readySp = true; }
        if (splist::run16<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value) + 2000, false, false, false, false>(ps, sms, SMEM_SP)) return;
        spDynArm(ps, false);
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP_DYN, ps);
#else
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
        if (splist::run16<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value) + 2000, false, false, false, false>(ps, sms, SMEM_SP)) return;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
#endif
        return;
      }
      if constexpr (decltype(efTag)::value == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value) + 4000>;
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        constexpr size_t SMEM_SP = SMEM + 96;
#else
        constexpr size_t SMEM_SP = SMEM + 64;
#endif
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
#if LF_FL_SP_DYN && LF_FL_SP_DYN_16
        spDynArm(ps, false);
#endif
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        return;
      }
    }
    auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    if constexpr (flFz(decltype(efTag)::value) >= 100) if (flFrozen16(ps, true)) {
      auto frozen = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value)>;
      static LF_TLS bool readyFz = false;
      if (!readyFz) { CK(cudaFuncSetAttribute(frozen, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); readyFz = true; }
      kernel = frozen;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  auto goEf = [&](auto rhTag) {
    if (!approxExpAllowed())                     go(rhTag, std::integral_constant<int, 0>{});
    else if (mode == 3 && useP6) {
#if !defined(AF3_BS16) || AF3_BS16
      if constexpr (decltype(rhTag)::value && LAST == 48) {
        if (fl16HpairQ6 && ps.qHp && ps.mProd) { go(rhTag, std::integral_constant<int, 228>{}); return; }
      }
#endif
      go(rhTag, std::integral_constant<int, 28>{});
    }
    else if (mode == 3 && lfmath::allowApprox()) go(rhTag, std::integral_constant<int, 24>{});
    else if (mode == 1)                          go(rhTag, std::integral_constant<int, 14>{});
    else                                         go(rhTag, std::integral_constant<int, 16>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
}
// AF3_PV8: 0 off, 1 the 4x4 kernels (800-1400, incl. the 1000 split arm), 2 also 4x2 (600), 3 row PV8T, 4 row+col PV8T, 5 (default) also 4x2 PV8T
inline int pv8Level() { static const int v = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5; return v; }
inline bool pv8Env() { return pv8Level() >= 1; }
template <int LAST>
inline void streamRows8_4x2(const Params& p, int sms, bool useRh, bool oddSolo = false, int useHacc = -1, int efOverride = -1) {
  static const char* s8EfEnv = getenv("AF3_FL_S8_EF");
  const bool approxOk = approxExpAllowed();
  const int s8Ef = approxOk ? (efOverride >= 0 ? efOverride : (s8EfEnv ? atoi(s8EfEnv) : 14)) : 0;
  if (useHacc < 0) {
    static const char* pvHaccEnv = getenv("AF3_FL_PV_HACC");
    const int pvHaccMode = pvHaccEnv ? atoi(pvHaccEnv) : ((s8EfEnv && approxOk) ? 0 : 2);
    useHacc = (p.n <= flFastMax(true) && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvHaccMode : 0;
  }
  if (useHacc >= 1) { PV_HACC_USED = true; checkPvHaccScale(p.outSc, p.n, p.use195); }
  else if (p.outSc != 1.f) { fprintf(stderr, "flash90: scaled V reached FP32 4x2 kernel (n=%d)\n", p.n); lfExit(1); }
  constexpr size_t SMEM = 198752;
  auto go = [&](auto rhTag, auto efTag, auto soloTag, auto haccTag) {
    constexpr bool RH = decltype(rhTag)::value;
    constexpr int EF = decltype(efTag)::value;
    constexpr bool SOLO = decltype(soloTag)::value;
    constexpr bool HACC = decltype(haccTag)::value;
    auto kernel = streamRows8_4x2K<LAST, RH, EF, SOLO, HACC>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p);
  };
  auto goPv8 = [&](auto rhTag) {   // (PV8: 199680 + 8 x 2560 B)
    const bool useE5 = p.pv8Th > 6.5f;
    if (p.pv8t) {   // (V8T: 4 x 34816 + 2048 + 2 x 16384 + 12 x 8 = 174176 B)
      constexpr size_t SMEM8T = 174176;
      ++V8T_LAUNCHES;
      if (useE5) {
        auto kernel = streamRows8_4x2K<LAST, decltype(rhTag)::value, 24, false, true, true, true, true>;
        static LF_TLS bool readyE5 = false;
        if (!readyE5) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8T)); readyE5 = true; }
        trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM8T, p);
      } else {
        auto kernel = streamRows8_4x2K<LAST, decltype(rhTag)::value, 24, false, true, true, true, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8T)); ready = true; }
        trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM8T, p);
      }
      return;
    }
    constexpr size_t SMEM8 = 199680 + 8 * 2560;
    if (useE5) {
      auto kernel = streamRows8_4x2K<LAST, decltype(rhTag)::value, 24, false, true, true, false, true>;
      static LF_TLS bool readyE5 = false;
      if (!readyE5) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8)); readyE5 = true; }
      trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM8, p);
    } else {
      auto kernel = streamRows8_4x2K<LAST, decltype(rhTag)::value, 24, false, true, true, false, false>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8)); ready = true; }
      trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM8, p);
    }
  };
  auto goEf = [&](auto rhTag, auto soloTag) {
    if constexpr (!decltype(soloTag)::value) {
      if (useHacc == 3 && lfmath::allowApprox() && (pv8Level() == 2 || (pv8Level() >= 5 && p.pv8t)) && p.use195 && p.outSc == 1.f) { goPv8(rhTag); return; }
    }
    if (useHacc == 3 && lfmath::allowApprox()) go(rhTag, std::integral_constant<int, 24>{}, soloTag, std::true_type{});
    else if (useHacc == 2)                     go(rhTag, std::integral_constant<int, 16>{}, soloTag, std::true_type{});
    else if (useHacc == 1)                     go(rhTag, std::integral_constant<int, 14>{}, soloTag, std::true_type{});
    else if (s8Ef == 14)   go(rhTag, std::integral_constant<int, 14>{}, soloTag, std::false_type{});
    else if (s8Ef == 6)    go(rhTag, std::integral_constant<int, 6>{},  soloTag, std::false_type{});
    else                   go(rhTag, std::integral_constant<int, 0>{},  soloTag, std::false_type{});
  };
  auto goPlain = [&](auto rhTag, auto soloTag) {
    if (useHacc >= 1) go(rhTag, std::integral_constant<int, 0>{}, soloTag, std::true_type{});
    else              go(rhTag, std::integral_constant<int, 0>{}, soloTag, std::false_type{});
  };
  if (oddSolo) {
    if (useRh) { if (approxOk) goEf(std::true_type{}, std::true_type{});  else goPlain(std::true_type{}, std::true_type{}); }
    else       { if (approxOk) goEf(std::false_type{}, std::true_type{}); else goPlain(std::false_type{}, std::true_type{}); }
  } else {
    if (useRh) { if (approxOk) goEf(std::true_type{}, std::false_type{});  else goPlain(std::true_type{}, std::false_type{}); }
    else       { if (approxOk) goEf(std::false_type{}, std::false_type{}); else goPlain(std::false_type{}, std::false_type{}); }
  }
}
template <int LAST>
inline void streamRows8_4x3(const Params& p, int sms, bool useRh, int mode) {
  checkPvHaccScale(p.outSc, p.n, p.use195);
  Params ps = p;
  const int qt1 = (ps.n + BQ - 1) / BQ, nPair = (3 - (qt1 % 3)) % 3, nTrip = (qt1 - 2 * nPair) / 3;
  fillTailBal(ps, sms, 2, nTrip + nPair, nTrip);
  constexpr size_t SMEM = 223312;
  auto go = [&](auto rhTag, auto efTag) {
    auto kernel = streamRows8_4x3K<LAST, decltype(rhTag)::value, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  auto goEf = [&](auto rhTag) {
    if (!approxExpAllowed())                     go(rhTag, std::integral_constant<int, 0>{});
    else if (mode == 3 && lfmath::allowApprox()) go(rhTag, std::integral_constant<int, 24>{});
    else if (mode == 1)                          go(rhTag, std::integral_constant<int, 14>{});
    else                                         go(rhTag, std::integral_constant<int, 16>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
}

// (#720) Two Q slots in the 8-bit 4x4 V8T kernel: by default for a tail of 33..48 keys from 1,089 to 1,408 tokens (one producer
// warp; the 64-key tail has a warp for Q alone already). Same bytes. H100 SXM, R10 S5 T200, medians, warm folds: 1,200 tokens
// 4,677.6 -> 4,670.2 ms (-8.45 paired, 7/8); 600 -2.5 (4/6), 800 +1.1, 1,000 -0.65, 1,400 +2.25 (1/8). GH200: level at 1,200 / 1,400.
// AF3_FL8_QS2=1 every length, 0 never
// (#775: 16 query tiles only with the packed Q)
inline bool flQ8Slots2(int n, int lastKeys) {
  (void)lastKeys;
  static const int env = getenv("AF3_FL8_QS2") ? atoi(getenv("AF3_FL8_QS2")) : -1;
  const int qt1 = (n + BQ - 1) / BQ;
  // (fable 01-01, length generality: one range 385..1,408. 449..576 was a hole between the two measured windows; GH200 #2,
  // 8a2 warm R10 S5 T200 mirrored, trunk ms, bytes equal: 449 438.4 -> 431.1, 480 466.3 -> 465.5, 500 500.2 -> 496.8,
  // 512 505.1 -> 502.2, 544 613.2 -> 609.2; with the late fork from 449 (tin90.cuh stLateFor) together 449 -2.5 pct,
  // 480 -1.7, 512 -1.6, 544 -1.5. AF3_FL8_QS2_GAP=0 = the hole as before.)
  static const bool gap = !(getenv("AF3_FL8_QS2_GAP") && !atoi(getenv("AF3_FL8_QS2_GAP")));
  return env >= 0 ? env != 0 : ((n >= 385 && n <= 1408 && (gap || n <= 448 || n >= 577)) && (qt1 != 16 || qPackedOn(n) || n == 984 || n == 992));   // (Danial Gharaie: 984/992; claude: 385..448 -0.84ms 6/6 SXM, 11/12 GH200)
}

template <int LAST>
inline void streamRows8_4x4(const Params& p, int sms, bool useRh, int mode) {
  checkPvHaccScale(p.outSc, p.n, p.use195);
  Params ps = p;
  ps.bHint = (uint8_t)((((biasHintMode() >> 1) & 1) || (((biasHintMode() >> 2) & 1) && ps.n <= 1088)) ? 1 : 0);   // (fable #673, 8-bit: bit 2 only up to 1,088 keys)
  if (LAST <= 32 && ps.qHp) { fprintf(stderr, "flash90: packed Q (AF3_Q_PACKED) reached a last key tile of %d\n", LAST); lfExit(1); }
  const int qt1 = (ps.n + BQ - 1) / BQ, nPair = (4 - (qt1 % 4)) % 4, nTrip = (qt1 - 3 * nPair) / 4;
  constexpr size_t SMEM = 206848 + 8 * 8;
  constexpr size_t SMEM8T = 3 * 51200 + 2048 + 32768 + 8 * 8;   // (V8T: 188480)
  constexpr size_t QS2_MORE = 32768 + 2 * 8;                    // (#720: the second Q slot and its two barriers: 221,264, P8 227,408)
  const bool spRun = (ps.qBias != nullptr);
  auto launchQS = [&](auto oneSlot, auto twoSlots, auto oneFz, auto twoFz, size_t smem1, auto tag, auto twoFzSp, splist::Fns sl = splist::Fns{}) {   // (tag: one ready flag a kernel pair)
    const bool sp = spRun && twoFzSp != nullptr;
    const bool two = sp ? true : flQ8Slots2(ps.n, LAST);
    // (#770 / #763f, found and measured by Danial Gharaie: with two Q slots both the frozen and ordinary kernels run faster
    //  without the KV-first stage; explicit AF3_KVF=1 drops out of frozen so the override still forces kvf=1.)
    static const bool kvfSet = getenv("AF3_KVF") != nullptr;
    const bool fz = sp ? true : (flFrozen8(ps, LAST) && !(two && kvfSet && ps.kvf != 0));
    if (two && !fz && !kvfSet) ps.kvf = 0;
    if (sp) {
      static LF_TLS bool spReady = false;
      if (!spReady) {
        CK(cudaFuncSetAttribute(twoFzSp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem1 + QS2_MORE + 64)));
        CK(cudaFuncSetAttribute(twoFz, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem1 + QS2_MORE)));
        spReady = true;
      }
      twoFz = twoFzSp; smem1 += 64;
      if (sl.list) {
        const int grid = std::min(ps.items, sms);
        if (SPARSE_SELECT_PASS) splist::record(ps, sl, grid);
        else if (splist::Kern lk = splist::choose(ps, sl, grid)) {
          splist::orbit::confirm(SP_SLOT);
          const int layout = fl90::orbitLayout(ps.n);
          const auto packed = layout && splist::orbit::ready(SP_SLOT, ps.n) &&
              splist::orbit::ready(SP_SLOT ^ 1, ps.n) ? splist::orbitPackedReader(
              ps, lk, smem1 + QS2_MORE + 512, layout, fl90::orbitIsColumn()) : nullptr;
          if (packed) {
            lk = packed;
          } else {
            static LF_TLS bool lkReady = false;
            if (!lkReady) { CK(cudaFuncSetAttribute(lk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem1 + QS2_MORE + 512))); lkReady = true; }
          }
#if LF_FL_SP_DYN
          ++SP_LIST_HITS;
#endif
          trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), lk, dim3((unsigned)grid), dim3(640), smem1 + QS2_MORE + 512, ps);
          if (packed) fl90::orbitMark(layout);
          return;
        }
      }
#if LF_FL_SP_DYN
      // (#1907: with a ticket armed the launch goes to the ticket instance, 32 B more for its four turn barriers; else the stock kernel below)
      if (sl.dyn) {
        spDynArm(ps, true);
        if (ps.spDynTicket) {
          const size_t smemD = smem1 + QS2_MORE + 32;
          static LF_TLS bool dynReady = false;
          if (!dynReady) { CK(cudaFuncSetAttribute(sl.dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemD)); dynReady = true; }
          trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), sl.dyn, dim3((unsigned)std::min(ps.items, sms)), dim3(640), smemD, ps);
          return;
        }
      }
#endif
    }
    auto kernel = fz ? (two ? twoFz : oneFz) : (two ? twoSlots : oneSlot);
    const size_t smem = smem1 + (two ? QS2_MORE : 0);
    // (#2148 for the dense and the selecting passes: the same packed store)
    if (const int layout = two && fz ? fl90::orbitLayout(ps.n) : 0) {
      if (splist::Kern packed = splist::orbitPackedReader(ps, kernel, smem, layout, fl90::orbitIsColumn())) {
        trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), packed, dim3((unsigned)std::min(ps.items, sms)), dim3(640), smem, ps);
        fl90::orbitMark(layout);
        return;
      }
    }
    static LF_TLS bool ready[4] = {false, false, false, false};
    if (!ready[two + 2 * fz]) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); ready[two + 2 * fz] = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), smem, ps);
  };
  auto goSplit = [&](auto efTag) {
    auto kernel = streamRows8_4x4K<LAST, true, decltype(efTag)::value, true>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  if constexpr (LAST == 48) {
    if (useRh && (!approxExpAllowed() || (mode == 3 && lfmath::allowApprox())) && fillSplit16(ps, sms, qt1)) {
      fillItemDiv(ps, sms, 4, 0, 0, (ps.rows + 3) / 4, 1);
      if (!approxExpAllowed()) goSplit(std::integral_constant<int, 0>{});
      else if (mode == 3 && lfmath::allowApprox() && pv8Env() && ps.use195 && ps.outSc == 1.f) {   // (PV8, the split arm)
        const bool useE5 = ps.pv8Th > 6.5f;
        auto launchSplitE5 = [&](auto e5Tag) {
          constexpr bool E5 = decltype(e5Tag)::value;
          constexpr int tOff = E5 ? 100 : 0;
          if (ps.pv8t && ps.biasT) {
            ++V8T_LAUNCHES;
            launchQS(streamRows8_4x4K<LAST, true, 24, true, true, true, true, 1, E5>, streamRows8_4x4K<LAST, true, 24, true, true, true, true, 2, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, true, 1, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, true, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 0>{}, E5 ? streamRows8_4x4K<LAST, true, 224, true, true, true, true, 2, true> : nullptr, E5 ? splist::fns<LAST, true, 224, true, true>() : splist::Fns{});
          } else if (ps.pv8t) {
            ++V8T_LAUNCHES;
            launchQS(streamRows8_4x4K<LAST, true, 24, true, true, true, false, 1, E5>, streamRows8_4x4K<LAST, true, 24, true, true, true, false, 2, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, false, 1, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, false, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 4>{}, E5 ? streamRows8_4x4K<LAST, true, 224, true, true, true, false, 2, true> : nullptr, E5 ? splist::fns<LAST, true, 224, true, false>() : splist::Fns{});
          } else {
            constexpr size_t SMEM8 = 207872 + 8 * 2560;
            auto kernel = streamRows8_4x4K<LAST, true, 24, true, true, false, false, 1, E5>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8)); ready = true; }
            trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM8, ps);
          }
        };
        if (useE5) launchSplitE5(std::true_type{});
        else       launchSplitE5(std::false_type{});
      }
      else                     goSplit(std::integral_constant<int, 24>{});
      return;
    }
  }
#if !defined(AF3_BS8) || AF3_BS8
  // (fable, ChatGPT #477 / Gemini's 16-bit P8 mirrored: QT = 4q + 2 with whole 8-row groups runs quads + one 8 x 2 pair item, no triples.
  //  Same arithmetic, byte-identical. AF3_FL_P8_8=0: the 4x4 + 4x3 mix)
  static const int flP8 = getenv("AF3_FL_P8_8") ? atoi(getenv("AF3_FL_P8_8")) : 1;   // (#890: 2 = only where the last key tile is 64 or 32 wide, as before)
  {
    // (#890, as claude #825 on the 16-bit side: any row count - rows past the end of the last 8-row group are zero-filled by the TMA and
    //  never written (writeOut's live test); the kernel's head-major map counts the partial group too)
    if (flP8 && (flP8 != 2 || ((LAST == 64 || LAST == 32) && (ps.rows % 8) == 0)) && (qt1 % 4) == 2 && approxExpAllowed() && mode == 3 && lfmath::allowApprox() && pv8Env() && ps.use195 &&
        ps.outSc == 1.f && ps.pv8t && ps.kv8p) {
      constexpr size_t SMEM_P8 = 3 * 53248 + 2048 + 32768 + 8 * 8;   // (194,624)
      const int p8Per = 2 * (qt1 / 4) + 1;
      ps.items = ps.heads * ((ps.rows + 7) / 8) * p8Per;
      fillItemDiv(ps, sms, p8Per, 0, 0, (ps.rows + 7) / 8, p8Per);
      ++V8T_LAUNCHES;
      auto launchP8 = [&](auto rhTag, auto btTag, auto e5Tag) {
        constexpr bool RHV = decltype(rhTag)::value, BTV = decltype(btTag)::value, E5 = decltype(e5Tag)::value;
        launchQS(streamRows8_4x4K<LAST, RHV, 26, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 26, false, true, true, BTV, 2, E5>, streamRows8_4x4K<LAST, RHV, 126, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 126, false, true, true, BTV, 2, E5>, SMEM_P8, std::integral_constant<int, (E5 ? 100 : 0) + 8 + (RHV ? 1 : 0) + (BTV ? 2 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 226, false, true, true, BTV, 2, true> : nullptr, E5 ? splist::fns<LAST, RHV, 226, false, BTV>() : splist::Fns{});
      };
      auto goP8 = [&](auto e5Tag) {
        if (useRh) { if (ps.biasT) launchP8(std::true_type{}, std::true_type{}, e5Tag); else launchP8(std::true_type{}, std::false_type{}, e5Tag); }
        else       { if (ps.biasT) launchP8(std::false_type{}, std::true_type{}, e5Tag); else launchP8(std::false_type{}, std::false_type{}, e5Tag); }
      };
      if (ps.pv8Th > 6.5f) goP8(std::true_type{});
      else                 goP8(std::false_type{});
      return;
    }
  }
  // (#791) 785..800 tokens, 13 query tiles: seven items per eight rows where the 4x4 + 4x3 mix has eight (AF3_FL_P8T=0 off)
  // (#890: by rule - any 4 q + 1 query tiles with a last key tile of 16 or 32 takes the form (a partial last 8-row group included), 2 q + 1 items an (8-row group, head) for 2 q + 2.
  //  The hand-made deal of 800 rows on 132 SMs stays; every other case deals whole waves. AF3_FL_P8T: 0 off, 2 = only #791's two cases)
  static const int flP8T = getenv("AF3_FL_P8T") ? atoi(getenv("AF3_FL_P8T")) : 1;
  if constexpr (LAST <= 32) {   // (measured, in-build duel w187: with a 64-wide last key tile the form loses 1 pct of the trunk at 568 / 824 tokens, so those keep the mix)
    const bool deal800 = LAST == 32 && qt1 == 13 && ps.rows == 800 && ps.heads == 4 && sms == 132;
    const bool old791 = deal800 || (LAST == 32 && qt1 == 13 && ps.rows == 792 && ps.heads == 4 && sms == 132);
    if (flP8T && (old791 || (flP8T != 2 && (qt1 % 4) == 1 && qt1 >= 5)) && approxExpAllowed() && mode == 3 && lfmath::allowApprox() &&
        pv8Env() && ps.use195 && ps.outSc == 1.f && ps.pv8t && ps.kv8p) {
      constexpr size_t SMEM_P8 = 3 * 53248 + 2048 + 32768 + 8 * 8;
      const int p8tPer = 2 * (qt1 / 4) + 1;
      ps.items = ps.heads * ((ps.rows + 7) / 8) * p8tPer;
      if (deal800) { ps.tailP = 14; ps.tailHA = 76; ps.tailHB = 28; }
      else { ps.tailP = (ps.items + std::min(ps.items, sms) - 1) / std::min(ps.items, sms); ps.tailHA = ps.tailHB = 0; }
      fillItemDiv(ps, sms, p8tPer, 0, 0, (ps.rows + 7) / 8, p8tPer, true);
      ++V8T_LAUNCHES;
      auto launchT = [&](auto rhTag, auto btTag, auto e5Tag) {
        constexpr bool RHV = decltype(rhTag)::value, BTV = decltype(btTag)::value, E5 = decltype(e5Tag)::value;
        launchQS(streamRows8_4x4K<LAST, RHV, 27, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 27, false, true, true, BTV, 2, E5>, streamRows8_4x4K<LAST, RHV, 127, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 127, false, true, true, BTV, 2, E5>, SMEM_P8, std::integral_constant<int, (E5 ? 100 : 0) + 20 + (RHV ? 1 : 0) + (BTV ? 2 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 227, false, true, true, BTV, 2, true> : nullptr, E5 ? splist::fns<LAST, RHV, 227, false, BTV>() : splist::Fns{});
      };
      auto goT = [&](auto e5Tag) {
        if (useRh) { if (ps.biasT) launchT(std::true_type{}, std::true_type{}, e5Tag); else launchT(std::true_type{}, std::false_type{}, e5Tag); }
        else       { if (ps.biasT) launchT(std::false_type{}, std::true_type{}, e5Tag); else launchT(std::false_type{}, std::false_type{}, e5Tag); }
      };
      if (ps.pv8Th > 6.5f) goT(std::true_type{});
      else                 goT(std::false_type{});
      return;
    }
  }
#endif
  fillTailBal(ps, sms, 3, nTrip + nPair, nTrip);
  fillItemDiv(ps, sms, nTrip + nPair, nTrip, nPair, (ps.rows + 3) / 4, nPair == 0 ? 1 : (nTrip + nPair));
  auto go = [&](auto rhTag, auto efTag) {
    auto kernel = streamRows8_4x4K<LAST, decltype(rhTag)::value, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM, ps);
  };
  auto goPv8 = [&](auto rhTag) {   // (PV8: #195's output scale 1 and V/256 producer; 207872 + 8 x 2560 B)
    auto goPv8E5 = [&](auto e5Tag) {
      constexpr bool RHV = decltype(rhTag)::value, E5 = decltype(e5Tag)::value;
      constexpr int tOff = E5 ? 100 : 0;
      if constexpr (LAST == 48 && RHV && E5) {
        if (ps.pv8t && qt1 == 19 && ps.heads == 4 && std::min(ps.items, sms) % 5 != 0) {
          ++V8T_LAUNCHES;
          auto launch19 = [&](auto btTag) {
            constexpr bool BTV = decltype(btTag)::value;
            launchQS(streamRows8_4x4K<48, true, 24, false, true, true, BTV, 1, true>, streamRows8_4x4K<48, true, 24, false, true, true, BTV, 2, true>, streamRows8_4x4K<48, true, 124, false, true, true, BTV, 1, true>, streamRows8_4x4K<48, true, 128, false, true, true, BTV, 2, true>, SMEM8T, std::integral_constant<int, 118 + (BTV ? 1 : 0)>{}, streamRows8_4x4K<48, true, 228, false, true, true, BTV, 2, true>, splist::fns<48, true, 228, false, BTV>());
          };
          if (ps.biasT) launch19(std::true_type{}); else launch19(std::false_type{});
          return;
        }
      }
      if (ps.pv8t && ps.biasT) {
        ++V8T_LAUNCHES;
        launchQS(streamRows8_4x4K<LAST, RHV, 24, false, true, true, true, 1, E5>, streamRows8_4x4K<LAST, RHV, 24, false, true, true, true, 2, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, true, 1, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, true, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 12 + (RHV ? 1 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 224, false, true, true, true, 2, true> : nullptr, E5 ? splist::fns<LAST, RHV, 224, false, true>() : splist::Fns{});
        return;
      }
      if (ps.pv8t) {
        ++V8T_LAUNCHES;
        launchQS(streamRows8_4x4K<LAST, RHV, 24, false, true, true, false, 1, E5>, streamRows8_4x4K<LAST, RHV, 24, false, true, true, false, 2, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, false, 1, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, false, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 16 + (RHV ? 1 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 224, false, true, true, false, 2, true> : nullptr, E5 ? splist::fns<LAST, RHV, 224, false, false>() : splist::Fns{});
        return;
      }
      constexpr size_t SMEM8 = 207872 + 8 * 2560;
      auto kernel = streamRows8_4x4K<LAST, RHV, 24, false, true, false, false, 1, E5>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM8)); ready = true; }
      trunkPdlLaunchMask<3>(trunkPdlMask(true, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM8, ps);
    };
    if (ps.pv8Th > 6.5f) goPv8E5(std::true_type{});
    else                 goPv8E5(std::false_type{});
  };
  auto goEf = [&](auto rhTag) {
    if (!approxExpAllowed())                     go(rhTag, std::integral_constant<int, 0>{});
    else if (mode == 3 && lfmath::allowApprox() && pv8Env() && ps.use195 && ps.outSc == 1.f) goPv8(rhTag);
    else if (mode == 3 && lfmath::allowApprox()) go(rhTag, std::integral_constant<int, 24>{});
    else if (mode == 1)                          go(rhTag, std::integral_constant<int, 14>{});
    else                                         go(rhTag, std::integral_constant<int, 16>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
}

// Hopper LM64 32-token sub-tile K/V landmark pooler for native kv8p layout:
// pools [4h][rg4][T][16 KB] -> [4h][rg4][1][16 KB] (64 sub-tiles of 32 keys each, zero-padded past n).
__global__ void __launch_bounds__(256)
lm64PoolKV8PK(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int rg4, int T, int n) {
#if LF_FL90
  const int tid = threadIdx.x;
  const int rg = (int)blockIdx.x;
  const int h  = (int)blockIdx.y;
  const uint8_t* srcRg = src + ((size_t)h * (size_t)rg4 + (size_t)rg) * (size_t)T * 16384u;
  uint8_t* dstBox      = dst + ((size_t)h * (size_t)rg4 + (size_t)rg) * 16384u;

  // Phase 1: K8 [4 rows][64 keys][32 B, 32B swizzled] = 8192 B
  {
    const int dQuad = tid & 7;
    const int d4    = dQuad << 2;
    const int sBase = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int s = sBase + (it << 5);
      const int dstKOff = s * 32 + (d4 ^ (((s >> 2) & 1) << 4));
      const int kStart = s * 32;
      const int cnt = (kStart >= n) ? 0 : ((kStart + 32 <= n) ? 32 : (n - kStart));
      if (cnt <= 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = 0u;
      } else {
        const int t = s >> 1;
        const int k0 = (s & 1) * 32;
        const uint8_t* srcTile = srcRg + (size_t)t * 16384u;
        const float inv = 1.f / (float)cnt;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
          const uint8_t* sRow = srcTile + r * 2048;
          for (int k = 0; k < cnt; ++k) {
            const int ks = k0 + k;
            const uint32_t e4 = *reinterpret_cast<const uint32_t*>(sRow + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4)));
            uint32_t h01, h23;
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h01), "=r"(h23) : "r"(e4));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
          }
          uint16_t o01, o23;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(a0 * inv), "f"(a1 * inv));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(a2 * inv), "f"(a3 * inv));
          *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
        }
      }
    }
  }

  // Phase 2: V8T [8192 + (d>>3)*2048 + r*512 + (d&7)*64 + col] = 8192 B
  // 256 threads = 128 (r, d) pairs x 2 halves (halfIdx 0 -> k 0..31, halfIdx 1 -> k 32..63)
  {
    const int halfIdx = tid & 1;
    const int rd      = tid >> 1;
    const int r       = rd >> 5;
    const int d       = rd & 31;
    const int sw      = (d >> 1) & 3;
    const int vRowOff = 8192 + (d >> 3) * 2048 + r * 512 + (d & 7) * 64;
    auto sumU32E4 = [](uint32_t w) __attribute__((always_inline)) -> float {
      uint32_t h01, h23;
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h01), "=r"(h23) : "r"(w));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      return (f01.x + f01.y) + (f23.x + f23.y);
    };
    const int c0 = ((halfIdx * 2 + 0) ^ sw) << 4;
    const int c1 = ((halfIdx * 2 + 1) ^ sw) << 4;
#pragma unroll 1
    for (int t = 0; t < 32; ++t) {
      const int s = (t << 1) | halfIdx;
      const int dstCol = (((s >> 4) ^ sw) << 4) | (((s & 7) << 1) | ((s >> 3) & 1));
      const int kStart = s * 32;
      const int cnt = (kStart >= n) ? 0 : ((kStart + 32 <= n) ? 32 : (n - kStart));
      if (cnt <= 0) {
        dstBox[vRowOff + dstCol] = 0u;
      } else if (cnt == 32) {
        const uint8_t* srcV = srcRg + (size_t)t * 16384u + vRowOff;
        const uint4 v0 = *reinterpret_cast<const uint4*>(srcV + c0);
        const uint4 v1 = *reinterpret_cast<const uint4*>(srcV + c1);
        const float sum = ((sumU32E4(v0.x) + sumU32E4(v0.y)) + (sumU32E4(v0.z) + sumU32E4(v0.w))) +
                          ((sumU32E4(v1.x) + sumU32E4(v1.y)) + (sumU32E4(v1.z) + sumU32E4(v1.w)));
        uint16_t o2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum * 0.03125f));
        dstBox[vRowOff + dstCol] = (uint8_t)(o2 & 0xffu);
      } else {
        const uint8_t* srcV = srcRg + (size_t)t * 16384u + vRowOff;
        float sum = 0.f;
        const int k0 = halfIdx * 32;
        for (int k = 0; k < cnt; ++k) {
          const int ks = k0 + k;
          const int colS = (((ks >> 4) ^ sw) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
          const uint8_t b = srcV[colS];
          uint32_t h2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)b));
          sum += __low2float(*reinterpret_cast<const __half2*>(&h2));
        }
        uint16_t o2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum / (float)cnt));
        dstBox[vRowOff + dstCol] = (uint8_t)(o2 & 0xffu);
      }
    }
  }
#else
  (void)src; (void)dst; (void)rg4; (void)T; (void)n;
#endif
}
// Unfused fallback pooling kernel for 16a2 Blk32K [r4][8*T][64][32 half] -> lmBlkDst [r4][8][64][32 half] (AF3_FL_LM64_FUSE=0).
__global__ static void __launch_bounds__(256)
lm64PoolBlk32K(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int r4, int T, int n) {
#if LF_FL90
  const int slice = (int)blockIdx.x;   // 0 .. r4-1 (row_group*4 + h)
  const int tid   = (int)threadIdx.x;
  const int dPair = tid & 15;          // 16 FP16 pairs = 32 channels
  const int sub8  = tid >> 4;          // 0..15 -> 8 slabs x 2 halves? No: 8 slabs (0..7) x 2 sub-tile halves!
  const int slab  = sub8 & 7;          // 2*(row&3) + isV
  const int row   = (slice & ~3) + (slab >> 1);
  const int halfG = sub8 >> 3;         // 0 or 1 -> handles 32 sub-tiles each (s = halfG*32 .. halfG*32+31)
  uint8_t* dstSlab = dst + (size_t)slice * 32768u + (size_t)slab * 4096u;
  const uint8_t* srcSlice = src + (size_t)slice * (size_t)T * 32768u;
  for (int it = 0; it < 32; ++it) {
    const int s = halfG * 32 + it;
    const int kStart = s * 32;
    const int cnt = (row >= n || kStart >= n) ? 0 : ((kStart + 32 <= n) ? 32 : (n - kStart));
    if (cnt <= 0) {
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = 0u;
    } else {
      const int t = s >> 1;
      const int k0 = (s & 1) << 5;
      const uint8_t* srcSlab = srcSlice + ((size_t)t * 8u + (size_t)slab) * 4096u;
      float a0 = 0.f, a1 = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(srcSlab + (size_t)(k0 + k) * 64u + (size_t)dPair * 4u);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
        a0 += f.x; a1 += f.y;
      }
      const float inv = 1.f / (float)cnt;
      const __half2 outH = __floats2half2_rn(a0 * inv, a1 * inv);
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = *reinterpret_cast<const uint32_t*>(&outH);
    }
  }
#else
  (void)src; (void)dst; (void)r4; (void)T; (void)n;
#endif
}

// Unfused pooling kernel for non-Blk32K 16a2 qkvg [row][k][4 (Q,K,V,G)][4 heads][32 half]
// -> lmBlkDst [r4][8 (4 rows x K/V)][64 sub-tiles][32 half] (identical layout & rounding to lm64PoolBlk32K).
__global__ static void __launch_bounds__(256)
lm64PoolQkvg16K(const half* __restrict__ qkvg, uint8_t* __restrict__ dst, int n) {
#if LF_FL90
  const int slice = (int)blockIdx.x;   // 0 .. r4-1 (row_group*4 + h)
  const int tid   = (int)threadIdx.x;
  const int dPair = tid & 15;          // 16 FP16 pairs = 32 channels
  const int sub8  = tid >> 4;          // 0..15 -> 8 slabs x 2 halves of 32 sub-tiles
  const int slab  = sub8 & 7;          // 2*(row&3) + isV
  const int isV   = slab & 1;
  const int row   = (slice & ~3) + (slab >> 1);
  const int h     = slice & 3;
  const int halfG = sub8 >> 3;         // 0 or 1 -> 32 sub-tiles each (s = halfG*32 .. halfG*32+31)
  uint8_t* dstSlab = dst + (size_t)slice * 32768u + (size_t)slab * 4096u;
  const half* srcRow = (row < n)
      ? (qkvg + (size_t)row * (size_t)n * 512u + (size_t)(1 + isV) * 128u + (size_t)h * 32u + (size_t)dPair * 2u)
      : nullptr;
  for (int it = 0; it < 32; ++it) {
    const int s = halfG * 32 + it;
    const int kStart = s * 32;
    const int cnt = (row >= n || kStart >= n) ? 0 : ((kStart + 32 <= n) ? 32 : (n - kStart));
    if (cnt <= 0) {
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = 0u;
    } else {
      float a0 = 0.f, a1 = 0.f;
      const half* srcK = srcRow + (size_t)kStart * 512u;
      for (int k = 0; k < cnt; ++k) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(srcK + (size_t)k * 512u);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
        a0 += f.x; a1 += f.y;
      }
      const float inv = 1.f / (float)cnt;
      const __half2 outH = __floats2half2_rn(a0 * inv, a1 * inv);
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = *reinterpret_cast<const uint32_t*>(&outH);
    }
  }
#else
  (void)qkvg; (void)dst; (void)n;
#endif
}

inline bool sp8WillRun(const Params& p, int lastW, int mode) {
  constexpr bool spBs8Ok =
#if !defined(AF3_BS8) || AF3_BS8
    true;
#else
    false;
#endif
  const int spMode = spModeEnv();
  const int spTiles = (p.n + BQ - 1) / BQ;
  if (!spBs8Ok || (spMode != 1 && spMode != 2 && spMode != 9) || !SPARSE_PASS || !GATE_OUT.sparseOk || p.nk != 0) return false;
  if (spProbeSkips(GATE_OUT.spKey)) return false;
  if (spMode == 2 && spLm64Env() > 0) return false;
  if (!spLenOk(p.n, true) || spTiles < 4 || spTiles > 32) return false;
  if (p.heads != 4 || p.rows != p.n || !p.pv8t || !p.kv8p || !p.out8 || !(p.pv8Th > 6.5f) || p.qBias != nullptr) return false;
  if (!approxExpAllowed() || mode != 3 || !lfmath::allowApprox() || !pv8Env() || !p.use195 || p.outSc != 1.f) return false;
  Params ps = p;
  ps.bHint = (uint8_t)((((biasHintMode() >> 1) & 1) || (((biasHintMode() >> 2) & 1) && ps.n <= 1088)) ? 1 : 0);
  // Sparse consumer reads p.qOrd / p.qHint from __grid_constant__ p so arbitrary non-multiple-of-8 lengths (and N > 1408)
  // are covered without requiring qPackedOn(n). Require qHint <= 1 so bHintK stays compile-time false in FZ sparse kernels.
  return (flFzMode() & 2) && ps.use195 && !ps.use246 && ps.k8t && ps.kv8p && !ps.bHint && ps.qHint <= 1 && ps.out8;
}
inline bool sp16WillRun(const Params& p, int mode, bool allowNo195 = false) {
  constexpr bool spBs16Ok =
#if !defined(AF3_BS16) || AF3_BS16
    true;
#else
    false;
#endif
  const int spMode = spModeEnv();
  const int spTiles = (p.n + BQ - 1) / BQ;
  if (!spBs16Ok || (spMode != 1 && spMode != 2 && spMode != 9) || !SPARSE_PASS || !GATE_OUT.sparseOk || p.nk != 0) return false;
  if (spProbeSkips(GATE_OUT.spKey)) return false;
  if (spMode == 2 && spLm64Env() > 0) return false;
  if (!spLenOk(p.n, false) || spTiles < 4 || spTiles > 32) return false;
  if (p.heads != 4 || p.rows != p.n || p.qBias != nullptr) return false;
  if (!approxExpAllowed() || mode != 3 || !lfmath::allowApprox()) return false;
  Params ps = p;
  ps.bHint = (uint8_t)(biasHintMode() & 1);
  return flFrozen16(ps, true) || (allowNo195 && flFrozen16No195(ps, true));
}

namespace sprint {
inline LF_TLS int currentPass = -1;
struct Rule {
  int floor = -1, cap = 3, flex = -1, two = 0, trace = 0;
  static int number(const char* s, int def, int high) {
    if (!s) return def;
    char* end = nullptr;
    long x = strtol(s, &end, 10);
    if (end == s || *end || x < 0 || x > high) {
      fprintf(stderr,"Invalid AF3_FL_SP_COVER parameter '%s'\n", s); lfExit(1);
    }
    return int(x);
  }
  Rule() {
    const char* s = getenv("AF3_FL_SP_COVER");
    if (s && (!strcmp(s, "stock") || !strcmp(s, "0"))) return;
    if (!s) { floor = 25; two = 30; flex = 0; cap = 32; trace = number(getenv("AF3_FL_SP_COVER_TRACE"), 0, 1); return; }     // (default: worst25, two 30)
    flex = number(getenv("AF3_FL_SP_COVER_FLEX"), -1, 1000);
    two = number(getenv("AF3_FL_SP_COVER_TWO"), 0, 99);
    trace = number(getenv("AF3_FL_SP_COVER_TRACE"), 0, 1);
    if (!strcmp(s, "cap") && flex < 0) floor = 0;
    else if (!strncmp(s, "worst", 5)) {
      floor = number(s + 5, 0, 96);
      cap = flex >= 0 ? 32 : (floor >= 40 ? 5 : 4);
    } else { fprintf(stderr,"Expected AF3_FL_SP_COVER=0|stock|worstNN or cap without FLEX\n"); lfExit(1); }
  }
};
inline void select(int slot, int& diag, int& k, int& threshold, int& floor) {
  static const Rule rule;
  if (rule.floor < 0 || currentPass != 1 || slot < 4 || slot >= SP_CONF_SLOT_BASE) return;
  // (ONE protein chain only: on six assemblies of several chains the rule took DockQ from .260 to .216 over 12 seeds x 5 (ORBIT), one of
  //  them lower on 12 of 12. Every complex keeps the stock masks, whatever the environment asks for)
  // (a job with a short partner - any asym id below AF3_FL_SP_SHORT tokens: ligand, peptide, short chain - or a chain with
  //  fewer than AF3_FL_SP_COVER_ROWS alignment rows keeps the stock masks. AF3_FL_SP_COVER=0|stock: off everywhere)
  const bool active = SP_SHORT_TILES == 0u && !SP_THIN_MSA && SP_TWO_CHAINS == 1 && SP_ONE_PROTEIN &&
                      spSelEnv() == 3u && spPoolEnv() == 50 && diag == 2;
  if (rule.trace && slot == 4)
    fprintf(stderr,"[AF3_FL_SP_COVER] chains=%d short=%u thin=%d active=%d keep=2 floor=%d ratio=%d two=%d\n",
            SP_TWO_CHAINS, SP_SHORT_TILES, int(SP_THIN_MSA), int(active), rule.floor, rule.flex, rule.two);
  if (!active) return;
  diag |= 96 | (rule.two ? 128 : 0);
  floor = rule.floor;
  threshold = 6400;  // optional tail, peak threshold 32x uniform
  // Private WGMMA selector only. Low bytes encode the cap and two-key floor.
  // Bits 16..19 mark this rule, bits 20..29 encode the ratio in hundredths + 1.
  k = ((rule.flex + 1) << 20) | 0x50000 | (rule.two << 8) | rule.cap;
}
} // namespace sprint
inline void launchSpSel(const Params& pIn, const void* qPtr, const void* kPtr, int qLayout, int kStrideInfo, bool is8) {
  if (spReuse()) {
    SP_SLOT = GATE_OUT.spKey;
    if (SP_SLOT < 0 || SP_SLOT >= SP_SLOTS || pIn.heads != 4) { fprintf(stderr, "AF3_FL_SP_SEL: slot %d of %d, %d heads\n", SP_SLOT, SP_SLOTS, pIn.heads); lfExit(1); }
    const bool keep = !SPARSE_SELECT_PASS && SP_CHOSEN[SP_SLOT] && !(SP_SLOT >= 112 && (spWhereEnv() & 10) == 10);   // (#1248: bits 2 + 8 = MSA-module slots select in every pass)
    SP_CHOSEN[SP_SLOT] = true;
    if (keep) return;     // (#1244 zero-launch reuse: consumer reads cached slot via spCurDev())
  }
  constexpr size_t SEL_SMEM = 65536 + 9216;
  const int spTiles = (pIn.n + BQ - 1) / BQ;
  Params psSel = pIn;
  psSel.out = spCurDev();
  psSel.tailE = spModeEnv();
  psSel.qBias = spSoftEnv() ? spSmpDev() : nullptr;     // (#1247)
  psSel.tailHA = spKEnv();
  const bool isConfSlot = GATE_OUT.spKey >= SP_CONF_SLOT_BASE && GATE_OUT.spKey < SP_CONF_SLOT_BASE + SP_CONF_SLOT_CNT;
  const bool wppActive = is8 && SP_CXP && !isConfSlot && spWppEnv() > 0;
  const bool wppMsaOn = wppActive && ((spWppEnv() & 8) != 0);
  const bool isTrunkSlotSel = GATE_OUT.spKey >= 0 && (wppMsaOn ? !isConfSlot : (GATE_OUT.spKey < SP_CONF_SLOT_BASE));
  psSel.tailHB = ((!spDiagSetEnv() && isConfSlot && spModeEnv() == 2) ? 3 : ((spDiagEnv() | ((!isConfSlot && (spOwnEnv() & (is8 ? 1 : 2))) ? 2 : 0)) & ~96)) | ((!is8 && spTailEnv() > 0) ? (spTailEnv() >= 2 ? 96 : 32) : 0);     // (#1270)
  if (wppActive && (spWppEnv() & 4)) {
    psSel.tailP = (int)(SP_SHORT_TILES | SP_NOFULL_TILES);
    psSel.tailTotS = spShortLvlEnv() >= 2 ? (int)SP_NOFULL_TILES : 0;
  } else {
    psSel.tailP = (int)SP_SHORT_TILES; psSel.tailTotS = spShortLvlEnv() >= 2 ? (int)SP_SHORT_TILES : 0;     // (#1245)
  }
  psSel.pv8Th = spTauEnv();
  psSel.scale = (float)spRowTilePctEnv() * 0.01f;
  // (#1269) two staggered rows in the last selection pass of the pairformer slots (and pass 1 rem==2 under 16-bit Reverse-2D)
  const bool spEarlyNr2 = ((!is8 && spLate16Env() == 3 && spLate16Nr2Env() > 0 && spNrLastEnv(false) > 0 && pIn.n >= spLate16MinNEnv()) ||
                           (is8  && spLate8Env()  == 3 && spLate8Nr2Env()  > 0 && spNrLastEnv(true)  > 0 && pIn.n >= spLate8MinNEnv())) &&
                          spReuse() && SPARSE_SELECT_PASS && SP_REM_SEL == 2 &&
                          GATE_OUT.spKey >= 0 && GATE_OUT.spKey < SP_CONF_SLOT_BASE &&
                          spSoftEnv() && psSel.tailE == 2 && spLm64Env() <= 0;
  const bool spLast2 = (spNrLastEnv(is8) > 0 && spReuse() && SPARSE_SELECT_PASS && SP_REM_SEL == 1 &&
                        isTrunkSlotSel &&
                        spSoftEnv() && psSel.tailE == 2 && spLm64Env() <= 0) || spEarlyNr2;
  const bool spLastStag = spLast2 && spStagEnv() > 0;
  int spThrUse = (spLast2 && spThrLastEnv(is8) > 0) ? spThrLastEnv(is8) : spThrEnv(is8, pIn.n);
  int spFloorUse = spFloorEnv(is8, pIn.n);
  const int spLate16Mode = (!is8 && spSoftEnv() && psSel.tailE == 2 && spLm64Env() <= 0 &&
                            GATE_OUT.spKey >= 0 && GATE_OUT.spKey < SP_CONF_SLOT_BASE &&
                            pIn.n >= spLate16MinNEnv()) ? spLate16Env() : 0;
  if (spLate16Mode > 0) {
    const bool skipPass0 = (spLate16P0Env() <= 0 && spReuse() && SP_REM_SEL >= 2 && spLate16Mode != 3);
    if (!skipPass0) {
      const int spBlk = (int)GATE_OUT.spKey >> 1;
      const int s0 = spLate16S0Env() >= 0 ? spLate16S0Env() : (spLate16Mode == 3 ? 8 : 12);
      const int s1 = spLate16S1Env() > 0  ? spLate16S1Env() : (spLate16Mode == 3 ? 40 : 48);
      const int sCap = spLate16CapEnv();
      auto applyRamp16 = [&](int bF, int bT, int eF, int eT) {
        const int fStart = (bF > 0 && bF < spFloorUse) ? bF : spFloorUse;
        const int tStart = (bT > spThrUse) ? bT : spThrUse;
        spFloorUse = fStart;
        spThrUse = tStart;
        if (spBlk >= s0 && spBlk < sCap && s1 > s0) {
          const int den = (s1 - 1 > s0) ? (s1 - 1 - s0) : 1;
          const int num = (spBlk >= s1 - 1) ? den : (spBlk - s0);
          const int fEnd = (eF > 0 && eF < fStart) ? eF : fStart;
          const int tEnd = (eT > tStart) ? eT : tStart;
          const int thrL = (tStart * (den - num) + tEnd * num + den / 2) / den;
          const int flrL = (fStart * (den - num) + fEnd * num + den / 2) / den;
          if (thrL > spThrUse) spThrUse = thrL;
          if (flrL > 0 && flrL < spFloorUse) spFloorUse = flrL;
        }
      };
      const int baseF0 = spLate16F0Env() > 0 ? spLate16F0Env() : (spLate16Mode == 3 ? 65 : spFloorUse);
      const int baseT0 = spLate16T0Env() > 0 ? spLate16T0Env() : (spLate16Mode == 3 ? 110 : spThrUse);
      const int defT1  = spLate16T1Env() > 0 ? spLate16T1Env() : (spLate16Mode == 3 ? 320 : 200);
      if (spLate16Mode == 1) {
        const int f1 = spLate16F1Env() > 0 ? spLate16F1Env() : baseF0;
        applyRamp16(baseF0, baseT0, f1, defT1);
      } else if (spLate16Mode == 2) {
        const int f1 = spLate16F1Env() > 0 ? spLate16F1Env() : 50;
        applyRamp16(baseF0, baseT0, f1, defT1);
      } else if (spLate16Mode == 3) {
        if (SP_REM_SEL >= 2) {
          if (SP_REM_SEL == 2 || spLate16P0Env() > 0) {
            applyRamp16(spLate16Ef0Env(), spLate16Et0Env(), spLate16Ef1Env(), spLate16Et1Env());
          }
        } else {
          const int f1 = spLate16F1Env() > 0 ? spLate16F1Env() : 35;
          applyRamp16(baseF0, baseT0, f1, defT1);
        }
      }
    }
    if (psSel.tailHA < 3) psSel.tailHA = 3;
  }
  const int spLate8Mode = (is8 && spSoftEnv() && psSel.tailE == 2 && spLm64Env() <= 0 &&
                           GATE_OUT.spKey >= 0 && GATE_OUT.spKey < SP_CONF_SLOT_BASE &&
                           pIn.n >= spLate8MinNEnv()) ? spLate8Env() : 0;
  if (spLate8Mode == 3) {
    const int spBlk = (int)GATE_OUT.spKey >> 1;
    const int s0 = spLate8S0Env(), s1 = spLate8S1Env(), sCap = spLate8CapEnv();
    auto applyRamp8 = [&](int bF, int bT, int eF, int eT) {
      const int fStart = (bF > 0 && bF < spFloorUse) ? bF : spFloorUse;
      const int tStart = (bT > spThrUse) ? bT : spThrUse;
      spFloorUse = fStart;
      spThrUse = tStart;
      if (spBlk >= s0 && spBlk < sCap && s1 > s0) {
        const int den = (s1 - 1 > s0) ? (s1 - 1 - s0) : 1;
        const int num = (spBlk >= s1 - 1) ? den : (spBlk - s0);
        const int fEnd = (eF > 0 && eF < fStart) ? eF : fStart;
        const int tEnd = (eT > tStart) ? eT : tStart;
        const int thrL = (tStart * (den - num) + tEnd * num + den / 2) / den;
        const int flrL = (fStart * (den - num) + fEnd * num + den / 2) / den;
        if (thrL > spThrUse) spThrUse = thrL;
        if (flrL > 0 && flrL < spFloorUse) spFloorUse = flrL;
      }
    };
    if (SP_REM_SEL >= 2) {
      if (SP_REM_SEL == 2 || spLate8P0Env() > 0) {
        applyRamp8(spLate8Ef0Env(), spLate8Et0Env(), spLate8Ef1Env(), spLate8Et1Env());
      }
    } else {
      applyRamp8(spLate8F0Env(), spLate8T0Env(), spLate8F1Env(), spLate8T1Env());
    }
    if (psSel.tailHA < 3) psSel.tailHA = 3;
  }
  if (is8 && spEarly8FEnv() > 0 && GATE_OUT.spKey >= 0 && GATE_OUT.spKey < 4) { spFloorUse = spEarly8FEnv(); spThrUse = spEarly8TEnv(); }   // (blocks 0 and 1, after the ramps)
  if (getenv("AF3_FL_SP_NR_SHOW")) fprintf(stderr, "[SP_NR] slot %d rem %d last2 %d stag %d thr %d flr %d k %d\n", (int)GATE_OUT.spKey, SP_REM_SEL, (int)spLast2, (int)spLastStag, spThrUse, spFloorUse, psSel.tailHA);
  auto runSelK = [&](auto btTag) {
    constexpr bool BTV = decltype(btTag)::value;
    auto kernel = streamRows_spSelK<BTV>;
    static LF_TLS bool sReady = false;
    if (!sReady) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SEL_SMEM)); sReady = true; }
    // trunkPdlLaunchMask forwards (psSel, qPtr, kPtr, qLayout, kStrideInfo) identically to BOTH PDL and non-PDL launches.
    const bool s1Fast = (spLm64Env() <= 0 && psSel.tailE == 2 && psSel.qBias != nullptr && spS1FastEnv() > 0);
    const int selKInfo = (spLm64Env() > 0) ? kStrideInfo : (s1Fast ? (spLastStag ? -3 : -2) : (spLastStag ? -4 : -1));
    const unsigned selThr = s1Fast ? 256u : 640u;
    trunkPdlLaunchMask<3>(trunkPdlMask(is8, pIn.n), kernel, dim3((unsigned)(pIn.heads * spTiles)), dim3(selThr), SEL_SMEM,
                          psSel, qPtr, kPtr, qLayout, selKInfo);
  };
  if (pIn.biasT) runSelK(std::true_type{}); else runSelK(std::false_type{});
  if (psSel.tailE == 2 && spLm64Env() <= 0) {
    const int g8Cnt = (pIn.n + 7) / 8;
    const int kvRg4 = kv8pRows(pIn.n) >> 2;
    const float massTgt = (float)spMassPctEnv(is8) * 0.01f;
    const float qkSc = (float)spQkScalePctEnv() * 0.01f;
    if (spSoftEnv()) {
      const int spXcUse = ((is8 && spLate8Env() == 3 && pIn.n >= spLate8MinNEnv() && !isConfSlot && spXcEnv() > 0) ||
                           (wppMsaOn && spXcEnv() > 0)) ? spXcEnv() : 0;
      const bool wppSlotOn = wppActive && isTrunkSlotSel;
      const int spInterUse = (is8 && SP_CXP && !isConfSlot && isTrunkSlotSel) ? spInterFloorEnv() : 0;
      const int spXcArg = spXcUse | (spInterUse << 8) | (wppSlotOn ? 0x10000 : 0);
      if (spSoftSetXcActive) spSoftSetXcActive(spXcArg);
      int wgDiag = psSel.tailHB, wgMin = psSel.tailHA, wgThr = spThrUse, wgFloor = spFloorUse;
      if (is8 && spReuse() && SPARSE_SELECT_PASS && SP_SLOT == GATE_OUT.spKey)
        sprint::select(SP_SLOT, wgDiag, wgMin, wgThr, wgFloor);
      if ((!spLast2 || spNrLastEnv(is8) == 2) && spSoftWgmmaSelect && spSoftWgmmaSelect(
              psSel.qBias, qPtr, kPtr, qLayout, kStrideInfo, kvRg4,
              reinterpret_cast<uint32_t*>(psSel.out), pIn.n, pIn.heads,
              wgDiag, wgMin, (uint32_t)psSel.tailP, (uint32_t)psSel.tailTotS,
              spPoolEnv(), wgThr, (float)wgFloor * 0.01f, qkSc, is8, STREAM, spLast2 ? 2 : 1, spLastStag ? 1 : 0)) {
        if (spSoftSetXcActive) spSoftSetXcActive(0);
        return;
      }
      if (spSoftSetXcActive) spSoftSetXcActive(0);
      const SpwLay sl = spwLay(pIn.n);
      static LF_TLS bool wReady = false;
      if (!wReady) { CK(cudaFuncSetAttribute(streamRows_spSoftK, cudaFuncAttributeMaxDynamicSharedMemorySize, 215040)); wReady = true; }
      trunkPdlLaunchMask<3>(trunkPdlMask(is8, pIn.n), streamRows_spSoftK, dim3((unsigned)(g8Cnt < 33 ? g8Cnt : 33), (unsigned)pIn.heads), dim3(512), (size_t)sl.total,
                            psSel, qPtr, kPtr, qLayout, kStrideInfo, kvRg4, spPoolEnv(), spThrUse, (float)spFloorUse * 0.01f, qkSc,
                            spLast2 ? 2 : 1, spLastStag ? 1 : 0);
    } else trunkPdlLaunchMask<3>(trunkPdlMask(is8, pIn.n), streamRows_spMode2QkK,
                          dim3((unsigned)g8Cnt, (unsigned)pIn.heads), dim3(256), 0u,
                          psSel, qPtr, kPtr, qLayout, kStrideInfo, kvRg4,
                          spPStepEnv(), spRStepEnv(), massTgt, qkSc);
  }
}
template <int LAST>
inline void streamRows16_D16_4x2(const Params& p, int sms) {
  static const int d16EfEnv = getenv("AF3_FL_D16_EF") ? atoi(getenv("AF3_FL_D16_EF")) : 14;
  const int legEf = (d16EfEnv == 24 || d16EfEnv == 25 || d16EfEnv == 27) ? 0 : d16EfEnv;   // (27 is never an env choice)
  // #573: level 2 takes the 2-op fold of the main stream kernels (EF 27 = 25 with ex2h2Fold192s; AF3_FL_D16_FOLD2=0: 25)
  static const bool d16Fold2 = !(getenv("AF3_FL_D16_FOLD2") && !atoi(getenv("AF3_FL_D16_FOLD2")));
  const int d16Ef = use279Approx() ? ((d16Fold2 && use192sLevel2()) ? 27 : 25) : (approxExpAllowed() ? legEf : 0);
  if (d16Ef == 25 || d16Ef == 27) PV_HACC_USED = true;
  // (gemini + claude q733t 12-22: qt==13 added to >=19 - H100 SXM 800 16a2 R10 n=12 ABBA -5.05 TOT / -3.95 TRK 10/12,
  //  q733t natural chains +.0001 +- .0001, 0 redos; qt==16 / 1000 stays off (+1.90 ms 3/12 TRK); explicit MINQT overrides)
  static const int d16_4x4 = getenv("AF3_FL_D16_4X4") ? atoi(getenv("AF3_FL_D16_4X4")) : 1; // 0=off, 1=on (level 2, qt==13 or qt>=19)
  static const char* d16MinQtEnv = getenv("AF3_FL_D16_4X4_MINQT");
  static const int d16_4x4MinQt = d16MinQtEnv ? atoi(d16MinQtEnv) : 19;
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int nTrip = (4 - (qt1 & 3)) & 3;
  const int nQuad = (qt1 - 3 * nTrip) >> 2;
  const bool d16QtOk = d16MinQtEnv ? (qt1 >= d16_4x4MinQt) : (qt1 == 13 || qt1 >= d16_4x4MinQt);
  if (d16Ef == 27 && d16_4x4 > 0 && !PV_HACC_OFF && !PV_HACC_HOLD && d16QtOk && nQuad >= 0) {
    Params p4 = p;
    const int qtp = nQuad + nTrip;
    const int rg4 = (p.rows + 3) >> 2;
    p4.items = p.heads * rg4 * qtp;
    fillTailBal(p4, sms, 3, qtp, nQuad);
    constexpr size_t SMEM4 = 215120;
    auto kernel = streamRows16_D16_4x4K<LAST, 27>;
    static LF_TLS bool ready4 = false;
    if (!ready4) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM4)); ready4 = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)std::min(p4.items, sms)), dim3(640), SMEM4, p4);
    return;
  }
  constexpr size_t SMEM = 198752;
  auto go = [&](auto efTag) {
    auto kernel = streamRows16_D16_4x2K<LAST, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p);
  };
  if (d16Ef == 27)      go(std::integral_constant<int, 27>{});
  else if (d16Ef == 25) go(std::integral_constant<int, 25>{});
  else if (d16Ef == 16) go(std::integral_constant<int, 16>{});
  else if (d16Ef == 14) go(std::integral_constant<int, 14>{});
  else                  go(std::integral_constant<int, 0>{});
}
// The output projection owns the gate. Removing its shared memory
// reservation from both query buffers makes room for a fourth stage (H100A 663f837 / 31bcd0bd).
// Fable QQ=true (2 rows x 2 query tiles, 32 KiB/stage vs 40 KiB/stage) cuts traffic 20% at even QT (and odd QT via 2-call hybrid).
template <int LAST>
inline void streamRows16(const Params& p, int sms, bool useQq, bool useRh, int qt1) {
  static const bool s16Peaks = !(getenv("AF3_FL_S16_PEAKS") && !atoi(getenv("AF3_FL_S16_PEAKS")));
  static const int s16PipeEnv = getenv("AF3_FL_S16_PIPE") ? atoi(getenv("AF3_FL_S16_PIPE")) : -1; // -1=auto (2 for QQ, 1 for 4x1), 0/1/2
  const int s16Pipe = s16PipeEnv >= 0 ? s16PipeEnv : (useQq ? 2 : 1);
  static const int s16NstEnv = getenv("AF3_FL_S16_NST") ? atoi(getenv("AF3_FL_S16_NST")) : -1; // -1=auto (4 for QQ, 3 for 4x1), 3 or 4
  const int s16Nst = s16NstEnv >= 0 ? s16NstEnv : (useQq ? 4 : 3);
  static const bool s16Fixq = !(getenv("AF3_FL_S16_FIXQ") && !atoi(getenv("AF3_FL_S16_FIXQ")));
  static const int s16EfEnv = getenv("AF3_FL_S16_EF") ? atoi(getenv("AF3_FL_S16_EF")) : 6; // 0=SFU, 6=25% cubic ex2h2Mid (default under --approx)
  const int s16Ef = approxExpAllowed() ? s16EfEnv : 0;
  auto go = [&](auto nstTag, auto pipeTag, auto peaksTag, auto erelTag, auto qqTag, auto rhTag, auto btTag, auto efTag) {
    constexpr int NST_S = decltype(nstTag)::value;
    constexpr bool usePipe = decltype(pipeTag)::value;
    constexpr bool PK = decltype(peaksTag)::value;
    constexpr bool useErel = decltype(erelTag)::value;
    constexpr bool QQ_S = decltype(qqTag)::value;
    constexpr bool RH_S = decltype(rhTag)::value;
    constexpr int BT_S = decltype(btTag)::value;
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, NST_S, 32, false, QQ_S, false, false, false, BT_S, 0, true, false, false, false, 2, usePipe>;
    static_assert(Layout::BYTES <= 232448, "flash90 streamRows16 smem");
    auto kernel = flash90K<4, NST_S, half, 1, 32, false, QQ_S, false, false, false, false, LAST < BK, BT_S, RH_S, 0, LAST, true, false, false, false, false, usePipe, PK, EF, useErel>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  auto goEf = [&](auto nstTag, auto pipeTag, auto peaksTag, auto erelTag, auto qqTag, auto rhTag, auto btTag) {
    if (s16Ef == 6) go(nstTag, pipeTag, peaksTag, erelTag, qqTag, rhTag, btTag, std::integral_constant<int, 6>{});
    else go(nstTag, pipeTag, peaksTag, erelTag, qqTag, rhTag, btTag, std::integral_constant<int, 0>{});
  };
  constexpr auto BT8  = std::integral_constant<int, 8>{};
  constexpr auto EF0  = std::integral_constant<int, 0>{};
  if (useQq) {
    if (s16Nst == 4 && s16Pipe >= 2 && s16Fixq) {
      if (qt1 == 16 && useRh) {
        goEf(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 16>{});
        return;
      }
      if (qt1 == 22 && !useRh) {
        goEf(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 22>{});
        return;
      }
    }
    auto goQq = [&](auto nstTag) {
      if (s16Pipe >= 2) {
        if constexpr (decltype(nstTag)::value == 4) {
          if (useRh) goEf(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, BT8);
          else       goEf(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, BT8);
        } else {
          if (useRh) go(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, BT8, EF0);
          else       go(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, BT8, EF0);
        }
      } else if (s16Pipe == 1) go(nstTag, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{}, BT8, EF0);
      else go(nstTag, std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{}, BT8, EF0);
    };
    if (s16Nst == 4) goQq(std::integral_constant<int, 4>{});
    else             goQq(std::integral_constant<int, 3>{});
    return;
  }
  auto goPipe = [&](auto nstTag) {
    if (s16Pipe >= 2) {
      if (useRh) go(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, BT8, EF0);
      else       go(nstTag, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, BT8, EF0);
    } else if (s16Pipe == 1) {
      if constexpr (decltype(nstTag)::value == 3) {
        if (useRh) goEf(nstTag, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{}, BT8);
        else       goEf(nstTag, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, BT8);
      } else {
        if (useRh) go(nstTag, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{}, BT8, EF0);
        else       go(nstTag, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, BT8, EF0);
      }
    } else if (s16Peaks) go(nstTag, std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, BT8, EF0);
    else go(nstTag, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, BT8, EF0);
  };
  if (s16Nst == 4) goPipe(std::integral_constant<int, 4>{});
  else             goPipe(std::integral_constant<int, 3>{});
}
// (#1223b) Early-pass TRUNK_COARSE TriangleAttention key-axis pooling kernels (2:1 / 4:1 contiguous protein keys, 1:1 ends/ligands/NA/mod;
// KG=1 is a 1:1 bit-exact identity self-test). Bias uses base-2 logsumexp (matching LOG2E-scaled bias); padded keys get bias=-inf, K=V=0.
template <bool BIAS_T>
__global__ void triKeyPoolBiasK(const half* __restrict__ src, half* __restrict__ dst,
                                const int* __restrict__ d_m0, const int* __restrict__ d_m1,
                                int n, int stride, int km, int strideM, int heads) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (!BIAS_T) {
    const size_t tot = (size_t)heads * (size_t)n * (size_t)strideM;
    if (idx >= tot) return;
    const int g = (int)(idx % (size_t)strideM);
    const size_t tmp = idx / (size_t)strideM;
    const int q = (int)(tmp % (size_t)n);
    const int h = (int)(tmp / (size_t)n);
    if (g >= km) { dst[idx] = __ushort_as_half(0xfc00u); return; }
    const int m0 = d_m0[g], m1 = d_m1[g];
    const half* row = src + ((size_t)h * (size_t)n + (size_t)q) * (size_t)stride;
    if (m0 == m1) { dst[idx] = row[m0]; return; }
    float vals[8];
    const int cnt = m1 - m0 + 1;
    float mx = -1e30f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < cnt) {
        const float v = __half2float(row[m0 + c]);
        vals[c] = v;
        if (v > mx) mx = v;
      }
    }
    if (!isfinite(mx) || mx < -60000.f) { dst[idx] = __ushort_as_half(0xfc00u); return; }
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < cnt) s += exp2f(vals[c] - mx);
    }
    dst[idx] = __float2half_rn(mx + log2f(s));
  } else {
    const size_t tot = (size_t)heads * (size_t)strideM * (size_t)stride;
    if (idx >= tot) return;
    const int q = (int)(idx % (size_t)stride);
    const size_t tmp = idx / (size_t)stride;
    const int g = (int)(tmp % (size_t)strideM);
    const int h = (int)(tmp / (size_t)strideM);
    if (g >= km) { dst[idx] = __ushort_as_half(0xfc00u); return; }
    if (q >= n) { dst[idx] = __float2half_rn(0.f); return; }
    const int m0 = d_m0[g], m1 = d_m1[g];
    const half* head = src + (size_t)h * (size_t)n * (size_t)stride;
    if (m0 == m1) { dst[idx] = head[(size_t)m0 * (size_t)stride + (size_t)q]; return; }
    float vals[8];
    const int cnt = m1 - m0 + 1;
    float mx = -1e30f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < cnt) {
        const float v = __half2float(head[(size_t)(m0 + c) * (size_t)stride + (size_t)q]);
        vals[c] = v;
        if (v > mx) mx = v;
      }
    }
    if (!isfinite(mx) || mx < -60000.f) { dst[idx] = __ushort_as_half(0xfc00u); return; }
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < cnt) s += exp2f(vals[c] - mx);
    }
    dst[idx] = __float2half_rn(mx + log2f(s));
  }
}

__global__ void triKeyPoolKV8PK(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                const int* __restrict__ d_m0, const int* __restrict__ d_m1,
                                int rg4, int T, int tilesM, int km) {
#if LF_FL90
  __shared__ int s_m0[64], s_m1[64];
  __shared__ __align__(16) uint8_t s_v[5 * 2048];
  const int tid = threadIdx.x;
  const int h = blockIdx.y;
  const int rg = blockIdx.x / tilesM;
  const int tDst = blockIdx.x % tilesM;
  if (tid < 64) {
    const int g = tDst * 64 + tid;
    if (g < km) { s_m0[tid] = d_m0[g]; s_m1[tid] = d_m1[g]; }
    else { s_m0[tid] = -1; s_m1[tid] = -1; }
  }
  __syncthreads();
  const uint8_t* srcRg = src + ((size_t)h * (size_t)rg4 * (size_t)T + (size_t)rg * (size_t)T) * 16384u;
  uint8_t* dstBox = dst + ((size_t)h * (size_t)rg4 * (size_t)tilesM + (size_t)rg * (size_t)tilesM + (size_t)tDst) * 16384u;
  int tMin = 1000000, tMax = -1;
  if (s_m0[0] >= 0) tMin = s_m0[0] >> 6;
  for (int i = 63; i >= 0; --i) { if (s_m1[i] >= 0) { tMax = s_m1[i] >> 6; break; } }
  const int nSrcT = (tMax >= tMin) ? (tMax - tMin + 1) : 0;

  // Phase 1: K8 [4 rows][64 keys][32 B, 32B swizzled] via uint32 + half2 SIMD
  {
    const int dQuad = tid & 7;
    const int d4 = dQuad << 2;
    const int kBase = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kd = kBase + (it << 5);
      const int m0 = s_m0[kd], m1 = s_m1[kd];
      const int dstKOff = kd * 32 + (d4 ^ (((kd >> 2) & 1) << 4));
      if (m0 < 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = 0u;
      } else if (m0 == m1) {
        const int ts = m0 >> 6, ks = m0 & 63;
        const uint8_t* sb = srcRg + (size_t)ts * 16384u;
        const int srcKOff = ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4));
#pragma unroll
        for (int r = 0; r < 4; ++r)
          *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = *reinterpret_cast<const uint32_t*>(sb + r * 2048 + srcKOff);
      } else {
        const __half2 invH = __float2half2_rn(1.f / (float)(m1 - m0 + 1));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          __half2 s01 = __float2half2_rn(0.f), s23 = __float2half2_rn(0.f);
          for (int k = m0; k <= m1; ++k) {
            const int ts = k >> 6, ks = k & 63;
            const int srcKOff = r * 2048 + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4));
            const uint32_t e4 = *reinterpret_cast<const uint32_t*>(srcRg + (size_t)ts * 16384u + srcKOff);
            uint32_t h01, h23;
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h01), "=r"(h23) : "r"(e4));
            s01 = __hadd2(s01, *reinterpret_cast<const __half2*>(&h01));
            s23 = __hadd2(s23, *reinterpret_cast<const __half2*>(&h23));
          }
          s01 = __hmul2(s01, invH); s23 = __hmul2(s23, invH);
          const float2 f01 = __half22float2(s01), f23 = __half22float2(s23);
          uint16_t o01, o23;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(f01.x), "f"(f01.y));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(f23.x), "f"(f23.y));
          *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
        }
      }
    }
  }
  // Phase 2: V8T — stage each yr-chunk (2048B/src tile) via uint4 coalesced loads into s_v + half2 SIMD
  if (nSrcT <= 5) {
    const int kd = tid & 63;
    const int r = tid >> 6;
    const int m0 = s_m0[kd], m1 = s_m1[kd];
    const int kChunkD = kd >> 4;
    const int kInChunkD = ((kd & 7) << 1) | ((kd >> 3) & 1);
    const __half2 invH = (m0 >= 0 && m1 > m0) ? __float2half2_rn(1.f / (float)(m1 - m0 + 1)) : __float2half2_rn(1.f);
    for (int yr = 0; yr < 4; ++yr) {
      for (int st = 0; st < nSrcT; ++st) {
        if (tid < 128)
          reinterpret_cast<uint4*>(s_v + st * 2048)[tid] =
              reinterpret_cast<const uint4*>(srcRg + (size_t)(tMin + st) * 16384u + 8192 + yr * 2048)[tid];
      }
      __syncthreads();
      uint8_t* dstYrR = dstBox + 8192 + yr * 2048 + r * 512;
      if (m0 < 0) {
#pragma unroll
        for (int dl = 0; dl < 8; ++dl) {
          const int colD = ((kChunkD ^ ((dl >> 1) & 3)) << 4) | kInChunkD;
          dstYrR[dl * 64 + colD] = 0u;
        }
      } else if (m0 == m1) {
        const int st = (m0 >> 6) - tMin, ks = m0 & 63;
        const int kChunkS = ks >> 4, kInChunkS = ((ks & 7) << 1) | ((ks >> 3) & 1);
        const uint8_t* srcYrR = s_v + st * 2048 + r * 512;
#pragma unroll
        for (int dl = 0; dl < 8; ++dl) {
          const int sw = (dl >> 1) & 3;
          dstYrR[dl * 64 + (((kChunkD ^ sw) << 4) | kInChunkD)] = srcYrR[dl * 64 + (((kChunkS ^ sw) << 4) | kInChunkS)];
        }
      } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          __half2 acc = __float2half2_rn(0.f);
          for (int k = m0; k <= m1; ++k) {
            const int st = (k >> 6) - tMin, ks = k & 63;
            const int colS = (((ks >> 4) ^ p) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
            const uint8_t* base = s_v + st * 2048 + r * 512 + (2 * p) * 64 + colS;
            const uint16_t e2 = (uint16_t)base[0] | ((uint16_t)base[64] << 8);
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
            acc = __hadd2(acc, *reinterpret_cast<const __half2*>(&h2));
          }
          acc = __hmul2(acc, invH);
          const float2 f = __half22float2(acc);
          uint16_t o2;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o2) : "f"(f.x), "f"(f.y));
          const int colD = ((kChunkD ^ p) << 4) | kInChunkD;
          dstYrR[(2 * p) * 64 + colD] = (uint8_t)(o2 & 0xffu);
          dstYrR[(2 * p + 1) * 64 + colD] = (uint8_t)(o2 >> 8);
        }
      }
      __syncthreads();
    }
  } else {
    const int kd = tid & 63;
    const int dGrp = tid >> 6;
    const int m0 = s_m0[kd], m1 = s_m1[kd];
    if (m0 < 0) {
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int d = (dGrp << 3) + di;
#pragma unroll
        for (int r = 0; r < 4; ++r) dstBox[tkV8tOff(r, d, kd)] = 0u;
      }
    } else if (m0 == m1) {
      const int ts = m0 >> 6, ks = m0 & 63;
      const uint8_t* sb = srcRg + (size_t)ts * 16384u;
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int d = (dGrp << 3) + di;
#pragma unroll
        for (int r = 0; r < 4; ++r) dstBox[tkV8tOff(r, d, kd)] = sb[tkV8tOff(r, d, ks)];
      }
    } else {
      const float inv = 1.f / (float)(m1 - m0 + 1);
#pragma unroll
      for (int di = 0; di < 8; ++di) {
        const int d = (dGrp << 3) + di;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float acc = 0.f;
          for (int k = m0; k <= m1; ++k) {
            const uint8_t b = srcRg[(size_t)(k >> 6) * 16384u + tkV8tOff(r, d, k & 63)];
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)b));
            acc += __low2float(*reinterpret_cast<const __half2*>(&h2));
          }
          uint16_t out2;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out2) : "f"(0.f), "f"(acc * inv));
          dstBox[tkV8tOff(r, d, kd)] = (uint8_t)(out2 & 0xffu);
        }
      }
    }
  }
#endif
}

__global__ void triKeyPoolBlk32K(const half* __restrict__ src, half* __restrict__ dst,
                                 const int* __restrict__ d_m0, const int* __restrict__ d_m1,
                                 int T, int tilesM, int km) {
  __shared__ int s_m0[64], s_m1[64];
  const int tid = threadIdx.x;
  const int rgh = blockIdx.x / tilesM;
  const int tDst = blockIdx.x % tilesM;
  if (tid < 64) {
    const int g = tDst * 64 + tid;
    if (g < km) { s_m0[tid] = d_m0[g]; s_m1[tid] = d_m1[g]; }
    else { s_m0[tid] = -1; s_m1[tid] = -1; }
  }
  __syncthreads();
  const half* srcBase = src + (size_t)rgh * (size_t)T * 16384u;
  half* dstTile = dst + ((size_t)rgh * (size_t)tilesM + (size_t)tDst) * 16384u;
  const int dPair = tid & 15;
  const int kBase = tid >> 4;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int kd = kBase + (it << 4);
    const int m0 = s_m0[kd], m1 = s_m1[kd];
    if (m0 < 0) {
      const __half2 z = __float22half2_rn(make_float2(0.f, 0.f));
#pragma unroll
      for (int sub = 0; sub < 8; ++sub)
        reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] = z;
    } else if (m0 == m1) {
      const half* sb = srcBase + (size_t)(m0 >> 6) * 16384u + (m0 & 63) * 32;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub)
        reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] =
            reinterpret_cast<const __half2*>(sb + sub * 2048)[dPair];
    } else {
      const float inv = 1.f / (float)(m1 - m0 + 1);
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        float s0 = 0.f, s1 = 0.f;
        for (int k = m0; k <= m1; ++k) {
          const __half2 hv = reinterpret_cast<const __half2*>(srcBase + (size_t)(k >> 6) * 16384u + sub * 2048 + (k & 63) * 32)[dPair];
          const float2 fv = __half22float2(hv);
          s0 += fv.x; s1 += fv.y;
        }
        reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] = __float22half2_rn(make_float2(s0 * inv, s1 * inv));
      }
    }
  }
}

__global__ void triKeyPoolQkvgToBlk32K(const half* __restrict__ qkvg, half* __restrict__ dst,
                                       const int* __restrict__ d_m0, const int* __restrict__ d_m1,
                                       int n, int tilesM, int km) {
  __shared__ int s_m0[64], s_m1[64];
  const int tid = threadIdx.x;
  const int rgh = blockIdx.x / tilesM;
  const int rg = rgh >> 2, h = rgh & 3;
  const int tDst = blockIdx.x % tilesM;
  if (tid < 64) {
    const int g = tDst * 64 + tid;
    if (g < km) { s_m0[tid] = d_m0[g]; s_m1[tid] = d_m1[g]; }
    else { s_m0[tid] = -1; s_m1[tid] = -1; }
  }
  __syncthreads();
  half* dstTile = dst + ((size_t)rgh * (size_t)tilesM + (size_t)tDst) * 16384u;
  const int dPair = tid & 15;
  const int kBase = tid >> 4;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int kd = kBase + (it << 4);
    const int m0 = s_m0[kd], m1 = s_m1[kd];
#pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int r = sub >> 1, isV = sub & 1;
      const int row = (rg << 2) + r;
      __half2* outP = reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32) + dPair;
      if (m0 < 0 || row >= n) {
        *outP = __float22half2_rn(make_float2(0.f, 0.f));
      } else if (m0 == m1) {
        const half* sp = qkvg + ((size_t)row * (size_t)n + (size_t)m0) * 512u + (1 + isV) * 128 + h * 32;
        *outP = reinterpret_cast<const __half2*>(sp)[dPair];
      } else {
        const float inv = 1.f / (float)(m1 - m0 + 1);
        float s0 = 0.f, s1 = 0.f;
        for (int k = m0; k <= m1; ++k) {
          const half* sp = qkvg + ((size_t)row * (size_t)n + (size_t)k) * 512u + (1 + isV) * 128 + h * 32;
          const float2 fv = __half22float2(reinterpret_cast<const __half2*>(sp)[dPair]);
          s0 += fv.x; s1 += fv.y;
        }
        *outP = __float22half2_rn(make_float2(s0 * inv, s1 * inv));
      }
    }
  }
}

// (#1223b Stage 2) Tail-only boundary pooling kernels when toutGin90K / goutgGin90K fused regular interior 64->16 tiles.
// Only runs on destination tiles tDst in [firstTailTile .. tM - 1]; sentinel m0 == -2 skips producer-written slots.
__global__ void triKeyPoolTailKV8PK(const uint8_t* __restrict__ irregSrc, uint8_t* __restrict__ dst,
                                    const int* __restrict__ d_im0, const int* __restrict__ d_im1,
                                    int rg4, int nIrreg, int tilesM, int firstTailTile, int nTailTiles,
                                    int regKm, int kmFused) {
#if LF_FL90
  __shared__ int s_m0[64], s_m1[64];
  const int tid = threadIdx.x;
  const int h = blockIdx.y;
  const int rg = blockIdx.x / nTailTiles;
  const int tDst = firstTailTile + (blockIdx.x % nTailTiles);
  if (tid < 64) {
    const int g = tDst * 64 + tid;
    if (g < regKm) { s_m0[tid] = -2; s_m1[tid] = -2; }
    else if (g < kmFused) { s_m0[tid] = d_im0[g]; s_m1[tid] = d_im1[g]; }
    else { s_m0[tid] = -1; s_m1[tid] = -1; }
  }
  __syncthreads();
  const uint8_t* srcRg = irregSrc + ((size_t)h * (size_t)rg4 * (size_t)nIrreg + (size_t)rg * (size_t)nIrreg) * 16384u;
  uint8_t* dstBox = dst + ((size_t)h * (size_t)rg4 * (size_t)tilesM + (size_t)rg * (size_t)tilesM + (size_t)tDst) * 16384u;
  // Phase 1: K8
  {
    const int dQuad = tid & 7, d4 = dQuad << 2, kBase = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kd = kBase + (it << 5);
      const int m0 = s_m0[kd], m1 = s_m1[kd];
      if (m0 == -2) continue;
      const int dstKOff = kd * 32 + (d4 ^ (((kd >> 2) & 1) << 4));
      if (m0 < 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = 0u;
      } else if (m0 == m1) {
        const int ts = m0 >> 6, ks = m0 & 63;
        const uint8_t* sb = srcRg + (size_t)ts * 16384u;
        const int srcKOff = ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4));
#pragma unroll
        for (int r = 0; r < 4; ++r)
          *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = *reinterpret_cast<const uint32_t*>(sb + r * 2048 + srcKOff);
      } else {
        const __half2 invH = __float2half2_rn(1.f / (float)(m1 - m0 + 1));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          __half2 s01 = __float2half2_rn(0.f), s23 = __float2half2_rn(0.f);
          for (int k = m0; k <= m1; ++k) {
            const int ts = k >> 6, ks = k & 63;
            const int srcKOff = r * 2048 + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4));
            const uint32_t e4 = *reinterpret_cast<const uint32_t*>(srcRg + (size_t)ts * 16384u + srcKOff);
            uint32_t h01, h23;
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h01), "=r"(h23) : "r"(e4));
            s01 = __hadd2(s01, *reinterpret_cast<const __half2*>(&h01));
            s23 = __hadd2(s23, *reinterpret_cast<const __half2*>(&h23));
          }
          s01 = __hmul2(s01, invH); s23 = __hmul2(s23, invH);
          const float2 f01 = __half22float2(s01), f23 = __half22float2(s23);
          uint16_t o01, o23;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(f01.x), "f"(f01.y));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(f23.x), "f"(f23.y));
          *reinterpret_cast<uint32_t*>(dstBox + r * 2048 + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
        }
      }
    }
  }
  // Phase 2: V8T (m0>>6 == m1>>6 guaranteed inside single irregular tile)
  // Fast SMEM uint4 staging when nIrreg <= 4 (8 KiB SMEM); coalesced uint4 store when full tail tile (tDst*64 >= regKm)
  {
    __shared__ __align__(16) uint8_t sV[4][2048];
    __shared__ __align__(16) uint8_t sO[2048];
    const int kd = tid & 63, r = tid >> 6;
    const int m0 = s_m0[kd], m1 = s_m1[kd];
    const int kChunkD = kd >> 4, kInChunkD = ((kd & 7) << 1) | ((kd >> 3) & 1);
    const __half2 invH = (m0 >= 0 && m1 > m0) ? __float2half2_rn(1.f / (float)(m1 - m0 + 1)) : __float2half2_rn(1.f);
    const bool useSmem = (nIrreg <= 4);
    const bool fullTail = (tDst * 64 >= regKm);
    for (int yr = 0; yr < 4; ++yr) {
      if (useSmem) {
        if (tid < 128) {
          for (int ts = 0; ts < nIrreg; ++ts) {
            reinterpret_cast<uint4*>(sV[ts])[tid] =
                reinterpret_cast<const uint4*>(srcRg + (size_t)ts * 16384u + 8192 + yr * 2048)[tid];
          }
        }
        __syncthreads();
      }
      uint8_t* dstYrR = fullTail ? (sO + r * 512) : (dstBox + 8192 + yr * 2048 + r * 512);
      if (m0 != -2) {
        if (m0 < 0) {
#pragma unroll
          for (int dl = 0; dl < 8; ++dl) dstYrR[dl * 64 + (((kChunkD ^ ((dl >> 1) & 3)) << 4) | kInChunkD)] = 0u;
        } else if (m0 == m1) {
          const int ts = m0 >> 6;
          const uint8_t* srcYrR = useSmem ? (sV[ts] + r * 512) : (srcRg + (size_t)ts * 16384u + 8192 + yr * 2048 + r * 512);
          const int ks = m0 & 63, kChunkS = ks >> 4, kInChunkS = ((ks & 7) << 1) | ((ks >> 3) & 1);
#pragma unroll
          for (int dl = 0; dl < 8; ++dl) {
            const int sw = (dl >> 1) & 3;
            dstYrR[dl * 64 + (((kChunkD ^ sw) << 4) | kInChunkD)] = srcYrR[dl * 64 + (((kChunkS ^ sw) << 4) | kInChunkS)];
          }
        } else {
          const int ts = m0 >> 6;
          const uint8_t* srcYrR = useSmem ? (sV[ts] + r * 512) : (srcRg + (size_t)ts * 16384u + 8192 + yr * 2048 + r * 512);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            __half2 acc = __float2half2_rn(0.f);
            for (int k = m0; k <= m1; ++k) {
              const int ks = k & 63;
              const int colS = (((ks >> 4) ^ p) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
              const uint8_t* base = srcYrR + (2 * p) * 64 + colS;
              const uint16_t e2 = (uint16_t)base[0] | ((uint16_t)base[64] << 8);
              uint32_t h2;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
              acc = __hadd2(acc, *reinterpret_cast<const __half2*>(&h2));
            }
            acc = __hmul2(acc, invH);
            const float2 f = __half22float2(acc);
            uint16_t o2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o2) : "f"(f.x), "f"(f.y));
            const int colD = ((kChunkD ^ p) << 4) | kInChunkD;
            dstYrR[(2 * p) * 64 + colD] = (uint8_t)(o2 & 0xffu);
            dstYrR[(2 * p + 1) * 64 + colD] = (uint8_t)(o2 >> 8);
          }
        }
      }
      if (fullTail) {
        __syncthreads();
        if (tid < 128) {
          reinterpret_cast<uint4*>(dstBox + 8192 + yr * 2048)[tid] = reinterpret_cast<const uint4*>(sO)[tid];
        }
      }
      if (useSmem || fullTail) __syncthreads();
    }
  }
#endif
}

__global__ void triKeyPoolTailBlk32K(const half* __restrict__ irregSrc, half* __restrict__ dst,
                                     const int* __restrict__ d_im0, const int* __restrict__ d_im1,
                                     int nIrreg, int tilesM, int firstTailTile, int nTailTiles,
                                     int regKm, int kmFused) {
  __shared__ int s_m0[64], s_m1[64];
  const int tid = threadIdx.x;
  const int rgh = blockIdx.x / nTailTiles;
  const int tDst = firstTailTile + (blockIdx.x % nTailTiles);
  if (tid < 64) {
    const int g = tDst * 64 + tid;
    if (g < regKm) { s_m0[tid] = -2; s_m1[tid] = -2; }
    else if (g < kmFused) { s_m0[tid] = d_im0[g]; s_m1[tid] = d_im1[g]; }
    else { s_m0[tid] = -1; s_m1[tid] = -1; }
  }
  __syncthreads();
  const half* srcBase = irregSrc + (size_t)rgh * (size_t)nIrreg * 16384u;
  half* dstTile = dst + ((size_t)rgh * (size_t)tilesM + (size_t)tDst) * 16384u;
  const int dPair = tid & 15, kBase = tid >> 4;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int kd = kBase + (it << 4);
    const int m0 = s_m0[kd], m1 = s_m1[kd];
    if (m0 == -2) continue;
    if (m0 < 0) {
      const __half2 z = __float22half2_rn(make_float2(0.f, 0.f));
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] = z;
    } else if (m0 == m1) {
      const half* sb = srcBase + (size_t)(m0 >> 6) * 16384u + (m0 & 63) * 32;
#pragma unroll
      for (int sub = 0; sub < 8; ++sub)
        reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] = reinterpret_cast<const __half2*>(sb + sub * 2048)[dPair];
    } else {
      const float inv = 1.f / (float)(m1 - m0 + 1);
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        float s0 = 0.f, s1 = 0.f;
        for (int k = m0; k <= m1; ++k) {
          const float2 fv = __half22float2(reinterpret_cast<const __half2*>(srcBase + (size_t)(k >> 6) * 16384u + sub * 2048 + (k & 63) * 32)[dPair]);
          s0 += fv.x; s1 += fv.y;
        }
        reinterpret_cast<__half2*>(dstTile + sub * 2048 + kd * 32)[dPair] = __float22half2_rn(make_float2(s0 * inv, s1 * inv));
      }
    }
  }
}

// AF3_RC8_OVERLAP=1 (default on, 0 rollback). Fork only a captured dense row launch. Its input and
// ginColOnly's output occupy disjoint halves of the existing tg.qkvg slab.
struct Rc8Fork;
inline LF_TLS Rc8Fork* RC8_FORK8 = nullptr;
// (AF3_RC8_TOMA, default 1 = enable Rc8Fork on non-merged 8-bit --toma trunk passes; 0 = rollback)
inline bool rc8TomaEnv() { static const bool v = !(getenv("AF3_RC8_TOMA") && !atoi(getenv("AF3_RC8_TOMA"))); return v; }
// (AF3_RC8_SPATT_DENSE, default 1 = allow Rc8Fork on short dense passes under --spatt when !allowToma && n<=576 && !spLenOk; 0 = rollback)
inline bool rc8SpattDenseEnv() { static const bool v = !(getenv("AF3_RC8_SPATT_DENSE") && !atoi(getenv("AF3_RC8_SPATT_DENSE"))); return v; }

struct Rc8Fork {
  struct Lane { cudaStream_t row = nullptr; cudaEvent_t ready = nullptr, done = nullptr; };
  Lane* lane = nullptr;
  cudaStream_t main = nullptr;
  const half* base = nullptr;
  int col = 0;
  size_t halfBytes = 0, liveBytes = 0;

  static bool enabled() {
    static const bool on = !(getenv("AF3_RC8_OVERLAP") && atoi(getenv("AF3_RC8_OVERLAP")) <= 0);
    return on;
  }
  static int split(const Params& p, int sms, int last, int stride) {
    const int n = p.n, t = (n + 63) / 64;
    static const bool custom = getenv("AF3_FL_P8T") || getenv("AF3_KVF") || getenv("AF3_B_HINT");
    if (sms != 132 || n < 385 || n > 1408 || n % 8 || p.rows != n || p.heads != 4 ||
        custom || !p.out8 || !p.pv8t || !p.kv8p || !p.k8t || p.nk || p.qBias || p.biasT ||
        !p.use195 || p.outSc != 1.f || p.pv8Th != 12.5f || stride < n ||
        !flQ8Slots2(n, last) || !flFrozen8(p, last) || (trunkPdlMask(true, n) & 24)) return 0;
    // Fit to the 132-SM sweep. More key tiles need more row CTAs.
    int c = (712 + (t + 8) / 2) / (t + 8);
    // Conservative split lift for rows > 4 groups of 4 query tiles (t > 16, i.e. t=17..20 where (712+(t+8)/2)/(t+8)
    // falls into the c*(t+8)<=702 trough); keeps t<=16 and t>=21 identical, and steps past the t==19 LAST48 %5==0 ban.
    if (t > 16) {
      const int cAlt = (752 + (t + 9) / 2) / (t + 9);
      if (cAlt > c) c = cAlt;
    }
    // Keep the selected specialization when changing the scheduler grid.
    if (t == 16 && last == 48) {
      Params a = p, b = p;
      if (fillSplit16(a, sms, t) != fillSplit16(b, sms - c, t)) return 0;
    }
    if (t == 19 && last == 48 && (sms - c) % 5 == 0) ++c;
    if (t == 19 && last == 48 && (sms - c) % 5 == 0) return 0;
    return c;
  }
  int start(const Params& p, int sms, int last, int stride, const half* q, const uint8_t* kv) {
    const int c = split(p, sms, last, stride);
    if (!c || lane || !q || !kv) return sms;
    const size_t n = p.n, qBytes = 128 * n * n;
    halfBytes = 512 * n * n;
    liveBytes = qBytes + 16384 * size_t(kv8pRows(p.n)) * ((n + 63) / 64);
    if (kv != reinterpret_cast<const uint8_t*>(q) + qBytes ||
        liveBytes + 8 * n * stride > halfBytes) return sms;
    static LF_TLS std::map<int, Lane> lanes;
    int dev; CK(cudaGetDevice(&dev));
    Lane& x = lanes[dev];
    // Warm the stream and events in an eager pass. Never create resources
    // inside a capture or fork eager kernels onto an auxiliary stream.
    cudaStreamCaptureStatus status;
    CK(cudaStreamIsCapturing(STREAM, &status));
    if (status == cudaStreamCaptureStatusNone) {
      if (!x.row) {
        CK(cudaStreamCreateWithFlags(&x.row, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&x.ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&x.done, cudaEventDisableTiming));
      }
      return sms;
    }
    if (status != cudaStreamCaptureStatusActive || !x.row) return sms;
    lane = &x; main = STREAM; base = q; col = c;
    CK(cudaEventRecord(x.ready, main));
    CK(cudaStreamWaitEvent(x.row, x.ready, 0));
    STREAM = x.row;
    return sms - c;
  }
  void finishRow() {
    if (!lane) return;
    CK(cudaEventRecord(lane->done, STREAM));
    STREAM = main;
  }
  void join() {
    if (!lane) return;
    CK(cudaStreamWaitEvent(main, lane->done, 0));
    lane = nullptr; col = 0;
  }
  ~Rc8Fork() { join(); }
};

template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops) {
  const uint8_t* v8tBuf = V8T_BUF; const int v8tL = V8T_L; int v8tT = V8T_T;   // (PV8T: toutGin's V^T tiles, for THIS call only)
  V8T_BUF = nullptr;
  const uint8_t* lmKvFused = LM64_KV_BUF; const int lmKvFusedL = LM64_KV_L;
  LM64_KV_BUF = nullptr; LM64_KV_L = 0;
  const uint8_t* lmBlkFused = LM64_BLK32K_BUF; const int lmBlkFusedL = LM64_BLK32K_L;
  LM64_BLK32K_BUF = nullptr; LM64_BLK32K_L = 0;
  const uint8_t* tkFusedIrreg = TRI_KEY_FUSED_IRREG; const int tkFusedNIrreg = TRI_KEY_FUSED_NIRREG;
  TRI_KEY_FUSED_IRREG = nullptr; TRI_KEY_FUSED_NIRREG = 0;
  const uint8_t* blk32kBuf = BLK32K_BUF; const int blk32kL = BLK32K_L, blk32kT = BLK32K_T;
  BLK32K_BUF = nullptr;
  const bool blk32kOnly = BLK32K_ONLY && blk32kBuf != nullptr;
  BLK32K_ONLY = false;
  const bool qCompact = Q_COMPACT;   // (#342: the producer wrote the queries dense - only the KV8P / Blk32K kernels read them so;
  Q_COMPACT = false;                 //  every other kernel leaves the V^T-only / Blk32K-only guard untaken and the group runs again)
  const bool qPacked = Q_PACKED;     // (fable #664b)
  Q_PACKED = false;
  const bool q8_16 = Q8_16_ARMED;    // (#1122 BIO-RAT Q8E4)
  Q8_16_ARMED = false;
  struct Q8_16Guard {
    bool armed; unsigned slices = 0; unsigned taken = 0; int n;
    ~Q8_16Guard() {
      if (armed && taken != slices) {
        fprintf(stderr, "flash90: 16a2 Q8E4 reached a non-Q8E4 consumer (%u of %u slices, n=%d)\n", taken, slices, n); lfExit(1);
      }
    }
  } q8g{ q8_16, 0, 0, n };
  const bool biasTArmed = V8T_BIAST && v8tBuf;   // (#333: the column producer wrote its bias transposed - only a BT kernel reads it right)
  V8T_BIAST = false;
  // (fable, #333 for 16-bit: a transposed 16-bit column bias - every launch of this call must be a BT kernel)
  struct BiasT16Guard {
    bool armed; unsigned l0; unsigned slices; int n;
    ~BiasT16Guard() {
      if (armed && BIAST16_LAUNCHES - l0 != slices) {
        fprintf(stderr, "flash90: transposed 16-bit column bias reached a kernel that reads the stock layout (n=%d)\n", n); lfExit(1);
      }
    }
  } bt16G{ BIAST16, BIAST16_LAUNCHES, 0, n };
  BIAST16 = false;
  struct V8TGuard {   // (V^T-only / Blk32K-only producers wrote no f16 K/V: every slice must take the kernel, else redo)
    bool only; unsigned l0; unsigned slices = 0;
    bool b32Only; unsigned b32Taken = 0;
    ~V8TGuard() {
      if (only && V8T_LAUNCHES - l0 != slices) {
        V8T_MISS = true;
        fprintf(stderr, "flash90: PV8T V^T-only call not taken (%u of %u slices): the seed group runs again\n", V8T_LAUNCHES - l0, slices);
      }
      if (b32Only && b32Taken != slices) {
        V8T_MISS = true;
        fprintf(stderr, "flash90: Blk32K-only call not taken (%u of %u slices): the seed group runs again\n", b32Taken, slices);
      }
    }
  } v8tG{ (V8T_ONLY || biasTArmed) && v8tBuf != nullptr, V8T_LAUNCHES, 0, blk32kOnly, 0 };
  V8T_ONLY = false;
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, OT, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const long perEnv = getenv("AF3_FL_PER") ? atol(getenv("AF3_FL_PER")) : -1L; // -1=auto, 0=off, >0=override
  const bool autoSliceBase = (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half> &&
                              heads == 4 && rows == (size_t)n &&
                              GATE_OUT.in && (!GATE_OUT.k8 || GATE_OUT.q8) &&
                              ((sms >= 132 && n >= 1345 && n <= 1400) || n >= 3072));
  bool will4x3Rh = false;
  if (autoSliceBase) {
    const PvHaccPlan plA = pvHaccPlan(n, heads, D, GATE_OUT.k8, GATE_OUT.q8);
    if (plA.use4x3) {
      if (!GATE_OUT.k8) {
        static const int s16RhA = getenv("AF3_FL_S16_RH") ? atoi(getenv("AF3_FL_S16_RH")) : -1;
        will4x3Rh = (s16RhA < 0 || s16RhA != 0);
      } else {
        static const int s8RhA = getenv("AF3_FL_S8_4X2_RH") ? atoi(getenv("AF3_FL_S8_4X2_RH")) : -1;
        will4x3Rh = (s8RhA < 0 || s8RhA != 0);
      }
    }
  }
  const bool autoSlice = autoSliceBase && !will4x3Rh;
  const size_t autoPer = n >= 3072 ? (size_t)(2 * sms) : (size_t)360;
  const size_t per = perEnv > 0 ? (size_t)perEnv : (perEnv == 0 ? ((size_t)1 << 20) : (autoSlice ? autoPer : ((size_t)1 << 20)));
  // (#1223b) Optional early-pass TRUNK_COARSE key-axis merging (AF3_TRIA_KG=1 identity, 2=2:1, 4=4:1)
  int tkTiles = 0;
  const uint8_t* tkBlk32kBuf = nullptr;
  const half* biasUse = bias;
  int biasD0 = stride, biasD1 = n;
  if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half>) {
    const int tkG = triKeyGroupFor(n);
    if (tkFusedIrreg != nullptr && TRI_KEY_PASS && TRI_KEY_PLAN.ready && TRI_KEY_PLAN.fusedReady && TRI_KEY_PLAN.n == n && heads == 4 && rows == (size_t)n && GATE_OUT.in) {
      const int tM = TRI_KEY_PLAN.tM;
      const int regKm = (TRI_KEY_PLAN.kg == 8 ? 8 : 16) * TRI_KEY_PLAN.nReg;
      const int firstTail = regKm >> 6;
      const int nTail = tM - firstTail;
      const int strideM = tM * BK;
      const bool bT = GATE_OUT.k8 ? biasTArmed : bt16G.armed;
      const size_t bBytes = bT ? ((size_t)heads * (size_t)strideM * (size_t)stride * sizeof(half))
                               : ((size_t)heads * (size_t)n * (size_t)strideM * sizeof(half));
      half* bDst = reinterpret_cast<half*>(triKeyScratch(1, bBytes));
      if (bDst && nTail > 0) {
        if (GATE_OUT.k8 && v8tBuf && v8tL == n && v8tT == tM) {
          const int rg4All = kv8pRows(n) >> 2;
          triKeyPoolTailKV8PK<<<dim3((unsigned)(rg4All * nTail), 4u), 256, 0, STREAM>>>(
              tkFusedIrreg, const_cast<uint8_t*>(v8tBuf),
              TRI_KEY_PLAN.d_irregM0, TRI_KEY_PLAN.d_irregM1,
              rg4All, tkFusedNIrreg, tM, firstTail, nTail, regKm, TRI_KEY_PLAN.kmFused);
        } else if (!GATE_OUT.k8 && blk32kBuf && blk32kL == n && blk32kT == tM) {
          const int n4 = (n + 3) & ~3;
          triKeyPoolTailBlk32K<<<(unsigned)(n4 * nTail), 256, 0, STREAM>>>(
              reinterpret_cast<const half*>(tkFusedIrreg), const_cast<half*>(reinterpret_cast<const half*>(blk32kBuf)),
              TRI_KEY_PLAN.d_irregM0, TRI_KEY_PLAN.d_irregM1,
              tkFusedNIrreg, tM, firstTail, nTail, regKm, TRI_KEY_PLAN.kmFused);
          tkBlk32kBuf = blk32kBuf;
        } else {
          fprintf(stderr, "flash90: TriKey fused producer handoff mismatch (k8=%d n=%d tM=%d v8tT=%d b32T=%d)\n",
                  (int)GATE_OUT.k8, n, tM, v8tT, blk32kT);
          lfExit(1);
        }
        if (bT) {
          const size_t tot = (size_t)heads * (size_t)strideM * (size_t)stride;
          triKeyPoolBiasK<true><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
              bias, bDst, TRI_KEY_PLAN.d_fm0, TRI_KEY_PLAN.d_fm1, n, stride, TRI_KEY_PLAN.kmFused, strideM, heads);
          biasD0 = stride; biasD1 = strideM;
        } else {
          const size_t tot = (size_t)heads * (size_t)n * (size_t)strideM;
          triKeyPoolBiasK<false><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
              bias, bDst, TRI_KEY_PLAN.d_fm0, TRI_KEY_PLAN.d_fm1, n, stride, TRI_KEY_PLAN.kmFused, strideM, heads);
          biasD0 = strideM; biasD1 = n;
        }
        biasUse = bDst; tkTiles = tM;
        ++TRI_KEY_CALLS;
      }
    } else if (tkG > 0 && TRI_KEY_PASS && !CONF_LAST_BLOCK && heads == 4 && rows == (size_t)n &&
        GATE_OUT.in && TRI_KEY_PLAN.ready && TRI_KEY_PLAN.n == n && TRI_KEY_PLAN.km > 0 && sms >= 114) {
      const int qt1Check = (n + BQ - 1) / BQ;
      const int origTiles = (n + BK - 1) / BK;
      const int lastOrig = (n - 1) % BK + 1;
      const int lastW = (lastOrig <= 16) ? 16 : (lastOrig <= 32) ? 32 : (lastOrig <= 48) ? 48 : BK;
      const int tM = (tkG == 1) ? origTiles : (1 + (std::max(0, TRI_KEY_PLAN.km - lastW) + BK - 1) / BK);
      if (qt1Check >= 4 && tM >= 3 && (tkG == 1 || tM < origTiles)) {
        static const bool s600Check = !(getenv("AF3_FL_600_4X2") && !atoi(getenv("AF3_FL_600_4X2")));
        static const bool s8_4x2Check = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
        static const bool s16_4x2Check = !(getenv("AF3_FL_S16_4X2") && !atoi(getenv("AF3_FL_S16_4X2")));
        static const int fl4x3Check = getenv("AF3_FL_4X3") ? atoi(getenv("AF3_FL_4X3")) : -1;
        static const int fl4x4Check = getenv("AF3_FL_4X4") ? atoi(getenv("AF3_FL_4X4")) : -1;
        static const bool lbCheck = (getenv("AF3_FL_LB") && atoi(getenv("AF3_FL_LB")));
        if (GATE_OUT.k8 && GATE_OUT.q8) {
          const PvHaccPlan pl8c = pvHaccPlan(n, heads, D, true, true);
          const bool s8LowC = flS8_400(n);
          const bool use4x4C = (fl4x4Check > 0 || (fl4x4Check < 0 && fl4x3Check < 0 && (qt1Check == 13 || (n >= 961 && (qt1Check % 4) != 1) || s8LowC || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n) || s8Q4(n)))) &&
                               fl4x3Check <= 0 && pl8c.mode == 3 && pl8c.use195 && pl8c.outScale() == 1.f &&
                               (n >= 769 || s8LowC || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n)) && n <= flFastMax(true);
          if (s8_4x2Check && use4x4C && v8tBuf && v8tL == n && kv8pOn(n) && pv8Level() >= 3) {
            const int rg4All = kv8pRows(n) >> 2;
            const size_t kvBytes = (size_t)4 * (size_t)rg4All * (size_t)tM * 16384u;
            const int strideM = tM * BK;
            const size_t bBytes = biasTArmed ? ((size_t)heads * (size_t)strideM * (size_t)stride * sizeof(half))
                                             : ((size_t)heads * (size_t)n * (size_t)strideM * sizeof(half));
            uint8_t* kvDst = triKeyScratch(0, kvBytes);
            half* bDst = reinterpret_cast<half*>(triKeyScratch(1, bBytes));
            if (kvDst && bDst) {
              triKeyPoolKV8PK<<<dim3((unsigned)(rg4All * tM), 4u), 256, 0, STREAM>>>(
                  v8tBuf, kvDst, TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, rg4All, v8tT, tM, TRI_KEY_PLAN.km);
              if (biasTArmed) {
                const size_t tot = (size_t)heads * (size_t)strideM * (size_t)stride;
                triKeyPoolBiasK<true><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
                    bias, bDst, TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, n, stride, TRI_KEY_PLAN.km, strideM, heads);
                biasD0 = stride; biasD1 = strideM;
              } else {
                const size_t tot = (size_t)heads * (size_t)n * (size_t)strideM;
                triKeyPoolBiasK<false><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
                    bias, bDst, TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, n, stride, TRI_KEY_PLAN.km, strideM, heads);
                biasD0 = strideM; biasD1 = n;
              }
              v8tBuf = kvDst; v8tT = tM; biasUse = bDst; tkTiles = tM;
              ++TRI_KEY_CALLS;
            }
          }
        } else if (!GATE_OUT.k8) {
          const bool inWin16 = (n >= (s600Check ? std::min(577, s16StreamLo()) : 641) || (s600Check && streamLow(n))) &&
                               (n <= flFastMax(false) || (long4x2Enabled() && s16_4x2Check));
          const bool skipLb = lbCheck && n >= 769 && n <= 832;
          const bool skipHole = s16Hole() && n >= 705 && n <= 768;
          if (s16_4x2Check && inWin16 && !skipLb && !skipHole && (per % 4 == 0 || per >= (size_t)n)) {
            const int n4 = (n + 3) & ~3;
            const size_t kvBytes = (size_t)n4 * (size_t)tM * 32768u;
            const int strideM = tM * BK;
            const size_t bBytes = bt16G.armed ? ((size_t)heads * (size_t)strideM * (size_t)stride * sizeof(half))
                                              : ((size_t)heads * (size_t)n * (size_t)strideM * sizeof(half));
            uint8_t* kvDst = triKeyScratch(0, kvBytes);
            half* bDst = reinterpret_cast<half*>(triKeyScratch(1, bBytes));
            if (kvDst && bDst) {
              if (blk32kBuf && blk32kL == n) {
                triKeyPoolBlk32K<<<(unsigned)(n4 * tM), 256, 0, STREAM>>>(
                    reinterpret_cast<const half*>(blk32kBuf), reinterpret_cast<half*>(kvDst),
                    TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, blk32kT, tM, TRI_KEY_PLAN.km);
              } else {
                triKeyPoolQkvgToBlk32K<<<(unsigned)(n4 * tM), 256, 0, STREAM>>>(
                    qkvg, reinterpret_cast<half*>(kvDst),
                    TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, n, tM, TRI_KEY_PLAN.km);
              }
              if (bt16G.armed) {
                const size_t tot = (size_t)heads * (size_t)strideM * (size_t)stride;
                triKeyPoolBiasK<true><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
                    bias, bDst, TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, n, stride, TRI_KEY_PLAN.km, strideM, heads);
                biasD0 = stride; biasD1 = strideM;
              } else {
                const size_t tot = (size_t)heads * (size_t)n * (size_t)strideM;
                triKeyPoolBiasK<false><<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(
                    bias, bDst, TRI_KEY_PLAN.d_m0, TRI_KEY_PLAN.d_m1, n, stride, TRI_KEY_PLAN.km, strideM, heads);
                biasD0 = strideM; biasD1 = n;
              }
              tkBlk32kBuf = kvDst; biasUse = bDst; tkTiles = tM;
              ++TRI_KEY_CALLS;
            }
          }
        }
      }
    }
  }
  for (size_t at = 0; at < rows; at += per) {
    ++v8tG.slices;
    ++bt16G.slices;
    ++q8g.slices;
    const size_t r = std::min(per, rows - at);
    Params p;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    static const int flQL2pEnv = getenv("AF3_FL_Q_L2P") ? atoi(getenv("AF3_FL_Q_L2P")) : -1;
    static const int flBL2pEnv = getenv("AF3_FL_B_L2P") ? atoi(getenv("AF3_FL_B_L2P")) : -1;
    const bool s16L2Off = D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8 && approxExpAllowed() && sms >= 132 && n > 1344;
    const bool s16L2Mid = D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8 && approxExpAllowed() && sms >= 132 && n >= 960 && n <= 1280;
    const bool s16Q6L2Mid = D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8 && approxExpAllowed() && sms >= 132 && n >= 385 && n <= 400;
    const CUtensorMapL2promotion qL2pGlob = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (s16L2Off ? 0 : ((s16L2Mid || s16Q6L2Mid) ? 2 : 3)));
    const CUtensorMapL2promotion bL2pGlob = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv
        : ((D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8) ? (n > 1024 ? 0 : 2) : 3));
    p.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 },
                   D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B, qL2pGlob);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, biasUse, { (uint64_t)biasD0, (uint64_t)biasD1, (uint64_t)heads },
                   { (uint64_t)biasD0 * 2, (uint64_t)biasD1 * biasD0 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2pGlob);
    p.out = out + at * ors; p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = 1.f; p.pvOvf = pvOvfPtr();
    p.nk = tkTiles;
    p.noGate = false;
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    p.qPre = false;
    if (GATE_OUT.in && GATE_OUT.qh) {      // (QH: only this launcher's f16 kernels know the flag)
      if (D != 32 || !std::is_same_v<OT, half> || qBias || GATE_OUT.k8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
        fprintf(stderr, "flash90: scaled f16 queries written for another kernel, another scale or under a query bias\n"); lfExit(1);
      }
      p.qPre = true;
    }
    const float vScale = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in) ? GATE_OUT.vScale : 1.f;
    struct VScaleGuard {
      float vs; bool ok = false; int n;
      ~VScaleGuard() { if (vs != 1.f && !ok) { fprintf(stderr, "flash90: scaled V (%g) reached non-PV_HACC consumer (n=%d)\n", vs, n); lfExit(1); } }
    } vsg{vScale, false, n};
    // (the V shift likewise: only the half-accumulator kernels below subtract it)
    const float vShift = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in) ? GATE_OUT.vShift : 0.f;
    struct VShiftGuard {
      float c; bool ok = false; int n;
      ~VShiftGuard() { if (c != 0.f && !ok) { fprintf(stderr, "flash90: shifted V (+%g) reached a consumer that does not subtract it (n=%d)\n", c, n); lfExit(1); } }
    } vshg{vShift, false, n};
    p.vsub = 0.f;
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        const bool out8_16 = !fp8TriHopper() && GATE_OUT.out8Want && GATE_OUT.in && !GATE_OUT.out &&
                             rows == (size_t)n && heads == 4 && D == 32 && ors == (size_t)n * 128 && ops == 128;
        auto armOut8_16 = [&]() {
          if (out8_16) {
            p.out8 = true;
            p.out = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(out) + at * ors);
            if (at == 0) GATE_OUT.out8 = true;
          }
        };
        static const bool mixedOn = !(getenv("AF3_FL_MIXED") && !atoi(getenv("AF3_FL_MIXED")));
        const bool mixed = mixedOn && rb && sms >= 114 && heads == 4 && r == (size_t)n &&
                           (qt1 == 5 || qt1 == 7 || qt1 == 9);
        static const bool s600_4x2 = !(getenv("AF3_FL_600_4X2") && !atoi(getenv("AF3_FL_600_4X2")));
        // (the 16-bit use only steps aside for the stream window's low end: 'mixed' is read again by the 8-bit branch below)
        if (mixed && p.noGate && !GATE_OUT.k8 && !(s600_4x2 && ((n >= s16StreamLo() && n <= 576) || streamLow(n)))) {
          if ((qt1 == 9 || qt1 == 5) && (n - 1) % BK < 16) {
            // FIXED16 / FIXED5 (!K8 && !Q8): reuse unused mk8 (tail K/V {32,16,1} SW64) and mq8 (qt1==9 tail bias {16,64,1} SW32).
            p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
            if (qt1 == 9)
              p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          if (fl90Hacc16(n, sms) && r == (size_t)n) {
            const PvHaccPlan plM = pvHaccPlan(n, heads, D, false, false);
            if (fabsf(vScale - plM.vScale()) > 1e-12f) {
              fprintf(stderr, "flash90: V-scale mismatch 16b oddQueries (producer=%g expected=%g n=%d)\n", vScale, plM.vScale(), n);
              lfExit(1);
            }
            p.use195 = true; p.outSc = plM.outScale(); p.vsub = vShift;
            vsg.ok = true; vshg.ok = true;
            if (qt1 == 7 && sms >= 132 && n <= 400 && q6FoldEnv() != 0) {
              if (q8_16) {
                const uint8_t* q8Base = reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 4 * W * 2;
                p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8Base, { (uint64_t)4 * W * 2, (uint64_t)n, r },
                                { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 }, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2pGlob);
                p.mg  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8Base, { (uint64_t)4 * W * 2, (uint64_t)n, r },
                                { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 }, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2pGlob);
                p.q8_16 = true;
                ++q8g.taken;
              } else {
                p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2pGlob);
              }
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2pGlob);
              static const bool q6Tma4 = !(getenv("AF3_FL_Q6_TMA4") && !atoi(getenv("AF3_FL_Q6_TMA4")));
              if (q6Tma4) {
                const cuuint64_t shape4[] = { (cuuint64_t)W, (cuuint64_t)n, 4u, (cuuint64_t)r };
                const cuuint64_t pitch4[] = { (cuuint64_t)8 * W, (cuuint64_t)2 * W, (cuuint64_t)8 * W * n };
                const cuuint32_t boxK4[] = { (cuuint32_t)D, (cuuint32_t)BK, 2u, 2u };
                const cuuint32_t boxQ4[] = { (cuuint32_t)D, (cuuint32_t)BQ, 1u, 2u };
                const cuuint32_t step4[] = { 1u, 1u, 1u, 1u };
                const CUresult rK = tc5a::encoder()(&p.mk8t, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, boxK4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    qL2pGlob, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                CUresult rQ;
                if (q8_16) {
                  const cuuint64_t shapeQ8[] = { 128u, (cuuint64_t)n, 1u, (cuuint64_t)r };
                  const cuuint64_t pitchQ8[] = { (cuuint64_t)8 * W, (cuuint64_t)8 * W * n, (cuuint64_t)8 * W * n };
                  rQ = tc5a::encoder()(&p.mv8t, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4,
                      const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 4 * W * 2), shapeQ8, pitchQ8, boxQ4, step4,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                      qL2pGlob, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                } else {
                  rQ = tc5a::encoder()(&p.mv8t, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                      const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, boxQ4, step4,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                      qL2pGlob, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                }
                if (rK == CUDA_SUCCESS && rQ == CUDA_SUCCESS) p.k8t = true;
              }
            }
          }
          if (at == 0 && r == rows) armOut8_16();
          oddQueries<false>(p, qt1, sms);
          continue;
        }
        static const bool s200Qq = !(getenv("AF3_FL_200_QQ") && !atoi(getenv("AF3_FL_200_QQ")));
        if (s200Qq && rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 193 && n <= 256 && nc <= sms && rg2 >= 1) {
          const int last = (n - 1) % BK + 1;
          const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
          if (q8_16) {
            p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 4 * W * 2,
                           { (uint64_t)4 * W * 2, (uint64_t)n, r }, { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                           { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2pGlob);
            p.q8_16 = true;
            ++q8g.taken;
          }
          if (at == 0 && r == rows) armOut8_16();
          if (last <= 16) shortBias200<16>(p, blocks);
          else if (last <= 32) shortBias200<32>(p, blocks);
          else if (last <= 48) shortBias200<48>(p, blocks);
          else shortBias200<BK>(p, blocks);
          continue;
        }
        static const bool sOddSolo = !(getenv("AF3_FL_ODD_SOLO") && !atoi(getenv("AF3_FL_ODD_SOLO")));
        static const bool medOn = !(getenv("AF3_FL_MED") && !atoi(getenv("AF3_FL_MED")));
        static const bool medQq = !(getenv("AF3_FL_MED_QQ") && !atoi(getenv("AF3_FL_MED_QQ")));
        if (!s600_4x2 && medOn && rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 577 && n <= 640 && r >= 16) {
          const int last = (n - 1) % BK + 1;
          const bool okQq = medQq && (sms % 20 != 0 || rg2 % (sms / 20) == 0);
          const bool ok1q = (sms % 40 != 0 || rg4 % (sms / 40) == 0);
          if (okQq) {
            static const int medL2p = getenv("AF3_FL_MED_L2P") ? atoi(getenv("AF3_FL_MED_L2P")) : 3; // 3=256B wins at 600 (-1.1 ms vs +4.1 at 64B)
            const cuuint64_t shape4[] = {W, (cuuint64_t)n, 4, r};
            const cuuint64_t pitch4[] = {8 * W, 2 * W, 8 * W * n};
            const cuuint32_t box4[] = {32, (cuuint32_t)BK, 2, 2u}, step4[] = {1, 1, 1, 1};
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                l2pEnum(medL2p), CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 medBias2Q 4D K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16) medBias2Q<false, 16>(p, sms);
            else if (last <= 32) medBias2Q<false, 32>(p, sms);
            else if (last <= 48) medBias2Q<false, 48>(p, sms);
            else medBias2Q<false, BK>(p, sms);
            continue;
          } else if (ok1q) {
            if (last <= 16) medBias<16>(p, sms);
            else if (last <= 32) medBias<32>(p, sms);
            else if (last <= 48) medBias<48>(p, sms);
            else medBias<BK>(p, sms);
            continue;
          }
        }
        static const bool long4x2On = long4x2Enabled();
        static const int  longEfEnv = getenv("AF3_LONG_EF") ? atoi(getenv("AF3_LONG_EF")) : 0;
        static const bool s16_4x2Env = !(getenv("AF3_FL_S16_4X2") && !atoi(getenv("AF3_FL_S16_4X2")));
        if (sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 &&
            (n >= (s600_4x2 ? std::min(577, s16StreamLo()) : 641) || (s600_4x2 && streamLow(n))) && (n <= flFastMax(false) || (long4x2On && s16_4x2Env))) {
          const int last = (n - 1) % BK + 1;
          static const bool lbOn = (getenv("AF3_FL_LB") && atoi(getenv("AF3_FL_LB")));
          if (lbOn && n >= 769 && n <= 832 && (sms % 52 != 0 || rg4 % (sms / 52) == 0)) {
            // Astra 966e2dd1: 4D 4-row K/V TMA box for WRAP13 unrolled 12+1 ring
            static const int lbL2p = getenv("AF3_FL_LB_L2P") ? atoi(getenv("AF3_FL_LB_L2P")) : 1; // 0=NONE,1=64B,2=128B,3=256B
            const CUtensorMapL2promotion l2pLb = (lbL2p == 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                               : (lbL2p == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
                                               : (lbL2p == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                              : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
            const cuuint64_t shape4[] = {W, (cuuint64_t)n, 4, r};
            const cuuint64_t pitch4[] = {8 * W, 2 * W, 8 * W * n};
            const cuuint32_t box4[] = {32, (cuuint32_t)BK, 2, 4u}, step4[] = {1, 1, 1, 1};
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                l2pLb, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 longBias 4D K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16) longBias<false, 16>(p, sms);
            else if (last <= 32) longBias<false, 32>(p, sms);
            else if (last <= 48) longBias<false, 48>(p, sms);
            else longBias<false, BK>(p, sms);
            continue;
          }
          if (s16Hole() && n >= 705 && n <= 768) {
            if (last <= 16) keepKV<false, 16>(p);
            else if (last <= 32) keepKV<false, 32>(p);
            else if (last <= 48) keepKV<false, 48>(p);
            else keepKV<false, BK>(p);
            continue;
          }
          // H100A 31bcd0bd + Fable QQ + ChatGPT Board #90 (ROW_HEADS=true <=1280 for 256B K/V line reuse; L2_64B when !ROW_HEADS at 1400):
          static const bool s16QqEnv = !(getenv("AF3_FL_S16_QQ") && !atoi(getenv("AF3_FL_S16_QQ")));
          static const int s16RhEnv = getenv("AF3_FL_S16_RH") ? atoi(getenv("AF3_FL_S16_RH")) : -1; // -1=auto (1 for n<=1280, 0 for >1280)
          static const int s16L2pEnv = getenv("AF3_FL_S16_L2P") ? atoi(getenv("AF3_FL_S16_L2P")) : -1; // -1=auto (256B if RH, 64B if !RH)
          const bool useQq = s16QqEnv && qt1 >= 2 && (qt1 & 1) == 0;
          const bool use4x2 = s16_4x2Env && qt1 >= 4;
          static const int fl4x3Env = getenv("AF3_FL_4X3") ? atoi(getenv("AF3_FL_4X3")) : -1;
          const PvHaccPlan pl16 = pvHaccPlan(n, heads, D, false, false);
          const bool use4x3_16 = use4x2 && pl16.use4x3;
          const int pvHaccMode16 = pl16.mode;
          // (fable TEST AF3_BLK32K_PAD: a whole-tensor call may end in a partial row group; its box exists, see common.cuh blk32kPadOn)
          const bool b32Pad = blk32kPadOn(n) && at == 0 && (int)r == n;
          const bool useBlk32k = use4x2 && blk32kBuf && blk32kL == n && rows == (size_t)n && (at & 3u) == 0 && ((r & 3u) == 0 || b32Pad);
          static const int b32RhEnv = getenv("AF3_BLK32K_RH") ? atoi(getenv("AF3_BLK32K_RH")) : -1;
          static const int b32L2pEnv = getenv("AF3_BLK32K_L2P") ? atoi(getenv("AF3_BLK32K_L2P")) : 0;
          const bool useRh = useBlk32k ? (b32RhEnv >= 0 ? (b32RhEnv != 0) : blk32kRhAuto(n))
                                       : ((s16RhEnv >= 0) ? (s16RhEnv != 0) : (use4x3_16 || n <= 1280));
          const int s16L2p = (s16L2pEnv >= 0) ? s16L2pEnv : ((approxExpAllowed() && sms >= 132 && n > 1344) ? 0 : (s16L2Mid ? 2 : (useRh ? 2 : 1)));
          const CUtensorMapL2promotion l2p = l2pEnum(useBlk32k ? b32L2pEnv : s16L2p);
          if (use4x2) p.items = ((qt1 + 1) / 2) * rg4 * heads;
          else if (useQq) p.items = (qt1 / 2) * rg2 * heads;
          {
            if (tkBlk32kBuf) {
              const size_t r4 = (r + 3u) & ~3u;
              const cuuint64_t shape4[] = { 32, (cuuint64_t)BK, (cuuint64_t)(8 * tkTiles), (cuuint64_t)r4 };
              const cuuint64_t pitch4[] = { 64, 4096, (cuuint64_t)(32768 * tkTiles) };
              const cuuint32_t box4[] = { 32, (cuuint32_t)BK, 8u, 1u }, step4[] = { 1, 1, 1, 1 };
              const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                  const_cast<uint8_t*>(tkBlk32kBuf + (size_t)at * (size_t)tkTiles * 32768u), shape4, pitch4, box4, step4,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                  l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
              if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 TriKey Blk32K 4D K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
              p.blk32k = true;
              if (useBlk32k) ++v8tG.b32Taken;
            } else if (useBlk32k) {
              const cuuint64_t shape4[] = { 32, (cuuint64_t)BK, (cuuint64_t)(8 * blk32kT), (cuuint64_t)((r + 3u) & ~(size_t)3) };
              const cuuint64_t pitch4[] = { 64, 4096, (cuuint64_t)(32768 * blk32kT) };
              const cuuint32_t box4[] = { 32, (cuuint32_t)BK, 8u, 1u }, step4[] = { 1, 1, 1, 1 };
              const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                  const_cast<uint8_t*>(blk32kBuf + (size_t)at * (size_t)blk32kT * 32768u), shape4, pitch4, box4, step4,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                  l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
              if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 Blk32K 4D K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
              p.blk32k = true;
              ++v8tG.b32Taken;
            } else {
              const cuuint64_t shape4[] = {W, (cuuint64_t)n, 4, r};
              const cuuint64_t pitch4[] = {8 * W, 2 * W, 8 * W * n};
              const cuuint32_t rr4 = (use4x2 || !useQq) ? 4u : 2u;
              const cuuint32_t box4[] = {32, (cuuint32_t)BK, 2, rr4}, step4[] = {1, 1, 1, 1};
              const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                  const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, box4, step4,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                  l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
              if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16 4D K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
            }
            const cuuint32_t rr4 = (use4x2 || !useQq) ? 4u : 2u;
            const CUtensorMapL2promotion qL2pS16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv
                : (useRh ? ((approxExpAllowed() && sms >= 132 && n >= 577 && n <= 1280) ? 2 : 3) : 0));
            if (q8_16) {
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 4 * W * 2,
                              { (uint64_t)4 * W * 2, (uint64_t)n, r }, { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                              { 32, 64, rr4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2pS16);
            } else {
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                              dims, strides, {32, 64, rr4},
                              use4x2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE, qL2pS16);
            }
            p.qHp = 0;
            if (qCompact && useBlk32k) {
              if (qPacked) {
                const CUtensorMapL2promotion qL2Pk16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                if (q8_16) {
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                  { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                  { 32, 64, rr4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk16);
                } else {
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * (size_t)n * 32u,
                                  { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 64, (uint64_t)n * 64u },
                                  { 32, 64, rr4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2Pk16);
                }
                p.qHp = n;
              } else {
                if (q8_16) {
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u,
                                  { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128u },
                                  { 32, 64, rr4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2pS16);
                } else {
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 128, { 128, (uint64_t)n, r },
                                  { 256, (uint64_t)n * 256 }, { 32, 64, rr4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2pS16);
                }
              }
            }
          }
          if (use4x2) {
            if (q8_16) { p.q8_16 = true; ++q8g.taken; }
            if (fabsf(vScale - pl16.vScale()) > 1e-12f) {
              fprintf(stderr, "flash90: V-scale mismatch (producer=%g expected=%g n=%d mode=%d)\n", vScale, pl16.vScale(), n, pl16.mode);
              lfExit(1);
            }
            p.outSc = pl16.outScale();
            p.use195 = pl16.use195;
            p.use246 = pl16.use246;
            p.kvf = kvFirst(false, pl16.mode == 3);
            vsg.ok = true;
            p.vsub = vShift; vshg.ok = true;
            if (!(lbOn && n >= 769 && n <= 832)) armOut8_16();
            // (claude, ChatGPT #154: 4 rows x 4 query tiles, quads then triples, NST=2 - auto for 961..1400 when qt1 % 4 != 1;
            // SXM 16b ABAB byte-exact: 1000 -38.4 ms (-0.67%), 1200 -56.1 ms (-0.66%), 1400 -3.3 ms (trunk -11.1 ms);
            // after #230b integer-peak eliminated 16b 4x4 LAST64 EF24 RH=true spills (STACK 24->0), 4x4 also beats 4x3 byte-exact at n=1400 --approx
            // (SXM ABBA: -32.18 ms 16b / -41.48 ms 8b, 100% byte-exact).
            // AF3_FL_4X4=0 disables, =1 forces across 961..1400; explicit AF3_FL_4X3=0|1|2 keeps 4x2/4x3 when AF3_FL_4X4 unset)
            static const int fl4x4Env = getenv("AF3_FL_4X4") ? atoi(getenv("AF3_FL_4X4")) : -1;
            static const bool flP8_600 = getenv("AF3_FL_P8_600") && atoi(getenv("AF3_FL_P8_600"));
            const bool useP8_600 = flP8_600 && fl4x3Env <= 0 && pvHaccMode16 == 3 && lfmath::allowApprox() && approxExpAllowed() &&
                                   n >= 577 && n <= 640 && (qt1 % 4) == 2 && (r % 8) == 0;
            // (claude #621, Fable y350 / y351 + ChatGPT 16:18: the LAST64 4x3 body, streamRows16_4x3K<64, ..>, is the one ptxas serializes
            // (C7512); off-grid 16a2 lengths that land on it (last key tile > 48 at qt 13..15 and 17 / 21: 817-832, 881-896, 945-960,
            // 1,073-1,088, 1,329-1,344) take the grouped 4x4 form from 961 (even at qt % 4 == 1) and the 4x2 form below it. GH200 16a2
            // R2 S5 trunk, byte-identical: 1,088 -2.4%, 1,344 -3.1%, 960 -1.0%. Level 2 only, either env switch keeps the old choice)
            const bool avoid4x3L64 = last > 48 && fl4x3Env < 0 && fl4x4Env < 0 && use4x3_16 && pvHaccMode16 == 3 && approxExpAllowed() &&
                                     lfmath::allowApprox2();
            const bool short4x3 = fl4x3Env < 0 && fl4x4Env < 0 && use4x3_16 && heads == 4 && pvHaccMode16 == 3 && short16To4x3(n);   // (claude #718)
            // Opt-in 16-bit LM64 general-length routing (only during SPARSE_PASS with AF3_FL_LM64>0; stock dispatch unchanged when LM64=0).
            const bool lm64Force4x4 = SPARSE_PASS && spLm64Env() > 0 && (spModeEnv() == 1 || spModeEnv() == 9) &&
                                      fl4x3Env <= 0 && fl4x4Env != 0 &&
                                      pvHaccMode16 == 3 && approxExpAllowed() && lfmath::allowApprox() &&
                                      n >= spMinNEnv() && n <= 2048 && n <= flFastMax(false) &&
                                      at == 0 && (int)r == n && !tkBlk32kBuf && (useBlk32k || (!qCompact && !blk32kOnly));
            // (fable C366, AF3_FL_SP_HOLE16, default 1) 16-bit sparse passes at lengths whose last key tile holds 49..64 keys below 961
            // tokens (817-832, 881-896, 945-960) took the dense 4x2 form: the 4x3 LAST64 body is avoided and 4x2 has no sparse form.
            // Rule: on a sparse pass such a length takes the sparse 4x4 form (same layout conditions as the LM64 route above).
            static const int spHole16Env = getenv("AF3_FL_SP_HOLE16") ? atoi(getenv("AF3_FL_SP_HOLE16")) : 1;
            // (value 2 adds the same rule for 577..768: 625-640, 689-704, 753-768, the lengths sp16_600LenOk leaves out)
            const bool spHoleLo = spHole16EnvC() >= 2 && sp16_600Env() > 0 && n >= 577 && n <= 768 && last > 48 && fl4x3Env < 0 && fl4x4Env < 0;
            const bool spHole4x4 = SPARSE_PASS && spHole16Env > 0 && spModeEnv() == 2 && spLm64Env() <= 0 &&
                                   ((avoid4x3L64 && n >= spMinNEnv() && n < 961) || spHoleLo) &&
                                   n <= flFastMax(false) && fl4x3Env <= 0 && fl4x4Env != 0 &&
                                   pvHaccMode16 == 3 && approxExpAllowed() && lfmath::allowApprox2() &&
                                   at == 0 && (int)r == n && !tkBlk32kBuf && (useBlk32k || (!qCompact && !blk32kOnly));
            const bool use4x4_16 = lm64Force4x4 || spHole4x4 || (!short4x3 && (((fl4x4Env > 0 || (fl4x4Env < 0 && fl4x3Env < 0 && ((qt1 % 4) != 1 || avoid4x3L64))) &&
                                     fl4x3Env <= 0 && pvHaccMode16 >= 1 && n >= 961 && n <= flFastMax(false)) || useP8_600));
            const bool use4x3_qpk = !use4x4_16 && use4x3_16 && !avoid4x3L64 && fl4x3B32On(n);
            if (qPacked && ((!use4x4_16 && !use4x3_qpk) || !p.qHp)) {
              fprintf(stderr, "flash90: 16b packed Q (AF3_Q16_PACKED) not taken at %d tokens (use4x4=%d use4x3=%d qHp=%d)\n", n, (int)use4x4_16, (int)use4x3_qpk, p.qHp);
              lfExit(1);
            }
            if (use4x4_16) {
              // (AF3_TAIL48: only the 4x4 bodies mask a promoted tail's whole slack, padFirst; 4x3 / 4x2 / streamRows16 keep the real one. Gap found by ORBIT)
              const int last = heads == 4 && D == 32 ? flTail16(n) : (n - 1) % BK + 1;
              PV_HACC_USED = true;
              const int nTri = (4 - (qt1 % 4)) % 4;
              p.items = ((qt1 - 3 * nTri) / 4 + nTri) * rg4 * heads;
              p.biasT = bt16G.armed;   // (fable, #333 for 16-bit)
              const bool useRh4x4 = (lm64Force4x4 && fl4x3B32On(n) && p.biasT) ? false : useRh;
              // (ChatGPT #676, built by fable: head pairs in the plain row-major EF24 body - not P8 (qt1 % 4 == 2), not SPLIT (qt1 == 16),
              // not Blk32K, not a transposed bias. Q goes to 128 B promotion: two of the four heads of a 256 B line are live)
              // (claude #825: a short last row group runs too - rg4 rounds up and the pair order only moves whole (row group, head) items;
              // the r % 4 test kept three lengths in four of 1,153..1,280 on the stock order. AF3_H_PAIR_ANY=0: as before)
              static const bool hPairAnyRows = !(getenv("AF3_H_PAIR_ANY") && !atoi(getenv("AF3_H_PAIR_ANY")));
              static const bool fl16HpairQ6 = !(getenv("AF3_FL16_HPAIR_Q6") && !atoi(getenv("AF3_FL16_HPAIR_Q6")));
              const bool hPairRowOk = fl16HpairQ6 && flMultiProd48(n) && last > 32 && last <= 48 && p6_16On();
              const bool hPair = useRh4x4 && (!p.qHp || p.biasT || hPairRowOk) && (!useBlk32k || (last > 32 && last <= 48 && (p.biasT || hPairRowOk) && p6_16On())) &&
                                 heads == 4 && ((r & 3u) == 0 || hPairAnyRows) && (qt1 % 4) != 2 && qt1 != 16 &&
                                 pvHaccMode16 == 3 && lfmath::allowApprox() && approxExpAllowed() && (biasHintMode() & 1) && headPairOn(n);
              if (hPair && !useBlk32k && flQL2pEnv < 0) {
                if (q8_16)
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 4 * W * 2,
                                  { (uint64_t)4 * W * 2, (uint64_t)n, r }, { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                                  { 32, 64, 4u }, CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(2));
                else
                  p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, {32, 64, 4u},
                                  CU_TENSOR_MAP_SWIZZLE_64B, l2pEnum(2));
              }
              bool spRan16 = false;
              if (sp16WillRun(p, pvHaccMode16, true)) {
                if (spLm64Env() > 0) {
                  if ((useBlk32k || (!tkBlk32kBuf && !qCompact && !blk32kOnly)) && n <= 2048 && at == 0 && (int)r == n) {
                  const int r4All = (n + 3) & ~3;
                  const size_t lmBlkBytes = (size_t)r4All * 32768u;
                  const int biasD0 = p.biasT ? ((n + 7) & ~7) : 64;
                  const size_t lmBBytes = p.biasT ? ((size_t)heads * 64u * (size_t)biasD0 * 2u)
                                                  : ((size_t)heads * (size_t)n * 64u * 2u);
                  uint8_t* lmBlkBuf = nullptr;
                  if (useBlk32k && lmBlkFused && lmBlkFusedL == n && spLm64FuseEnv() > 0) {
                    lmBlkBuf = const_cast<uint8_t*>(lmBlkFused);
                  } else {
                    lmBlkBuf = lm64Scratch(0, lmBlkBytes);
                    if (useBlk32k)
                      lm64PoolBlk32K<<<(unsigned)r4All, 256, 0, STREAM>>>(blk32kBuf, lmBlkBuf, r4All, blk32kT, n);
                    else
                      lm64PoolQkvg16K<<<(unsigned)r4All, 256, 0, STREAM>>>(qkvg, lmBlkBuf, n);
                  }
                  half* lmBiasBuf = reinterpret_cast<half*>(lm64Scratch(1, lmBBytes));
                  const cuuint64_t lmShape4[] = { 32, (cuuint64_t)BK, 8u, (cuuint64_t)r4All };
                  const cuuint64_t lmPitch4[] = { 64, 4096, 32768u };
                  const cuuint32_t lmBox4[] = { 32, (cuuint32_t)BK, 8u, 1u }, lmStep4[] = { 1, 1, 1, 1 };
                  const CUresult rcLm = tc5a::encoder()(&p.mk8t, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                      lmBlkBuf, lmShape4, lmPitch4, lmBox4, lmStep4,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                      l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                  if (rcLm != CUDA_SUCCESS) { fprintf(stderr, "flash90 LM64 Blk32K 4D tensor map failed (%d)\n", (int)rcLm); lfExit(1); }
                  if (p.biasT) {
                    p.mv8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lmBiasBuf,
                                     { (uint64_t)biasD0, 64, (uint64_t)heads },
                                     { (uint64_t)biasD0 * 2, (uint64_t)64 * (uint64_t)biasD0 * 2 },
                                     { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2pGlob);
                  } else {
                    p.mv8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lmBiasBuf,
                                     { 64, (uint64_t)n, (uint64_t)heads },
                                     { 128, (uint64_t)n * 128 },
                                     { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2pGlob);
                  }
                    launchSpSel(p, static_cast<const void*>(lmBiasBuf), nullptr, biasD0, spLm64AlphaEnv(), false);
                    p.qBias = reinterpret_cast<const float*>(spCurDev());
                    ++SPARSE_CALLS; ++SPARSE_LM64_CALLS; if (!useBlk32k) ++SPARSE_LM64_QKVG_CALLS; spRan16 = true;
                  }
                } else {
                  static const bool flP8_16 = !(getenv("AF3_FL_P8") && !atoi(getenv("AF3_FL_P8")));
                  static const bool p8Any16 = !(getenv("AF3_FL_P8_ANY") && !atoi(getenv("AF3_FL_P8_ANY")));
                  static const bool p8Blk32k16 = !(getenv("AF3_P8_BLK32K") && !atoi(getenv("AF3_P8_BLK32K")));
                  const int lastW16 = (last <= 16) ? 16 : (last <= 32) ? 32 : (last <= 48) ? 48 : BK;
                  const bool isP8_16 = flP8_16 && (lastW16 == 64 || lastW16 == 32) && (qt1 % 4) == 2 &&
                                       ((n % 8) == 0 || (p8Any16 && (p8Blk32k16 || (useRh4x4 && !p.qHp && !p.biasT))));
                  const int itemKind16 = isP8_16 ? 2 : 1;
                  const int qLay16 = (p.biasT ? 1 : 0) | (p.qHp ? 2 : 0) | (p.qPre ? 4 : 0) | (useBlk32k ? 8 : 0) | (p.q8_16 ? 16 : 0) | ((qCompact && useBlk32k) ? 64 : 0);
                  launchSpSel(p, static_cast<const void*>(qkvg),
                              useBlk32k ? static_cast<const void*>(blk32kBuf) : static_cast<const void*>(qkvg),
                              qLay16, ((useBlk32k ? blk32kT : 0) << 4) | itemKind16, false);
                  p.qBias = reinterpret_cast<const float*>(spCurDev());
                  ++SPARSE_CALLS; ++SPARSE_PLAIN_CALLS; spRan16 = true;
                }
              }
              if (!spRan16 && SPARSE_PASS) ++SPARSE_DENSE_CALLS;
              if (last <= 16) streamRows16_4x4<16>(p, sms, useRh4x4, pvHaccMode16, hPair);
              else if (last <= 32) streamRows16_4x4<32>(p, sms, useRh4x4, pvHaccMode16, hPair);
              else if (last <= 48) streamRows16_4x4<48>(p, sms, useRh4x4, pvHaccMode16, hPair);
              else streamRows16_4x4<BK>(p, sms, useRh4x4, pvHaccMode16, hPair);
              continue;
            }
            const bool sp16_600 = SPARSE_PASS && sp16_600Env() > 0 && spModeEnv() == 2 && spLm64Env() <= 0 && pvHaccMode16 == 3 &&     // (BIO-RAT #1155)
                                  approxExpAllowed() && lfmath::allowApprox2() && sp16_600LenOk(n) && at == 0 && (int)r == n;
            if ((use4x3_16 || sp16_600) && !avoid4x3L64) {   // (three FP32 accumulators do not fit: else the 4x2 forms)
              PV_HACC_USED = true;
              const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
              const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
              p.items = qtp3 * rg4 * heads;
              p.biasT = bt16G.armed;
              bool spRan16_3 = false;
              if (sp16WillRun(p, pvHaccMode16, n >= 769 && sp16No195Env() >= 2) && spLm64Env() <= 0) {
                const int qLay16 = (p.biasT ? 1 : 0) | (p.qHp ? 2 : 0) | (p.qPre ? 4 : 0) | (useBlk32k ? 8 : 0) | (p.q8_16 ? 16 : 0) | ((qCompact && useBlk32k) ? 64 : 0);
                launchSpSel(p, static_cast<const void*>(qkvg),
                            useBlk32k ? static_cast<const void*>(blk32kBuf) : static_cast<const void*>(qkvg),
                            qLay16, ((useBlk32k ? blk32kT : 0) << 4) | 0, false);
                p.qBias = reinterpret_cast<const float*>(spCurDev());
                ++SPARSE_CALLS; ++SPARSE_PLAIN_CALLS; spRan16_3 = true;
              }
              if (!spRan16_3 && SPARSE_PASS) ++SPARSE_DENSE_CALLS;
              if (last <= 16) streamRows16_4x3<16>(p, sms, useRh, pvHaccMode16);
              else if (last <= 32) streamRows16_4x3<32>(p, sms, useRh, pvHaccMode16);
              else if (last <= 48) streamRows16_4x3<48>(p, sms, useRh, pvHaccMode16);
              else streamRows16_4x3<BK>(p, sms, useRh, pvHaccMode16);
              continue;
            }
            if (SPARSE_PASS) ++SPARSE_DENSE_CALLS;
            const bool oddSolo16 = sOddSolo && ((qt1 & 1) != 0);
            const int ef16Ovr = (n > flFastMax(false) && !getenv("AF3_FL_S16_EF")) ? longEfEnv : -1;
            if (last <= 16) streamRows16_4x2<16>(p, sms, useRh, oddSolo16, pvHaccMode16, ef16Ovr);
            else if (last <= 32) streamRows16_4x2<32>(p, sms, useRh, oddSolo16, pvHaccMode16, ef16Ovr);
            else if (last <= 48) streamRows16_4x2<48>(p, sms, useRh, oddSolo16, pvHaccMode16, ef16Ovr);
            else streamRows16_4x2<BK>(p, sms, useRh, oddSolo16, pvHaccMode16, ef16Ovr);
            continue;
          }
          if (last <= 16) streamRows16<16>(p, sms, useQq, useRh, qt1);
          else if (last <= 32) streamRows16<32>(p, sms, useQq, useRh, qt1);
          else if (last <= 48) streamRows16<48>(p, sms, useQq, useRh, qt1);
          else streamRows16<BK>(p, sms, useQq, useRh, qt1);
          continue;
        }
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
            const bool s8Low = flS8_400(n);
            static const bool s8_4x2Env = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
            // (the resident / mixed forms step aside only where the stream block below takes the length: its own conditions)
            const bool s8LoSkip = s8LoWin(n) && sms >= 114 && heads == 4 && s8_4x2Env;
            if (mixed && !s8Low && !s8LoSkip) {
              if (qt1 == 5 && (n - 1) % BK < 16) {
                // FIXED5 (K8 && Q8): MIXED Q uses p.mk8, so reuse unused p.mq8 (tail K {32,16,1} SW32) and p.mg (tail V {32,16,1} SW64).
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mg  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
              }
              oddQueries<true>(p, qt1, sms);
              continue;
            }
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (rb && n <= 512 && !s8Low && !s8LoSkip) {
              // Measured on H100 PCIe. Both schedules use the same TMA boxes for a short final
              // key tile. Keep a separate dynamic shared-memory attribute for each specialization.
              auto resident = [&](auto paired, unsigned blocks) {
                constexpr bool two = decltype(paired)::value;
                constexpr int stages = two ? 4 : 3;
                using Layout = RBLay<4, stages, 32, true, two, true, true>;
                auto launch = [&](auto shortKeys, auto efTag) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  constexpr int EF = decltype(efTag)::value;
                  auto kernel = flash90K<4, stages, OT, 1, 32, true, two, true, true, !two, false, tail, 8, false, 0, 16, false, false, false, false, false, false, (EF == 24 || EF == 25), EF>;
                  static LF_TLS bool ready = false;
                  if (!ready) {
                    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
                    ready = true;
                  }
                  trunkPdlLaunchMask<3>(trunkPdlMask(true, p.n), kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
                };
                const bool s192l2 = use192sLevel2();
                const bool s279 = !s192l2 && use279Approx();
                if (s192l2 || s279) PV_HACC_USED = true;
                if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) {
                  if (s192l2)    launch(std::true_type{}, std::integral_constant<int, 24>{});
                  else if (s279) launch(std::true_type{}, std::integral_constant<int, 25>{});
                  else           launch(std::true_type{}, std::integral_constant<int, 0>{});
                } else {
                  if (s192l2)    launch(std::false_type{}, std::integral_constant<int, 24>{});
                  else if (s279) launch(std::false_type{}, std::integral_constant<int, 25>{});
                  else           launch(std::false_type{}, std::integral_constant<int, 0>{});
                }
              };
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
                resident(std::false_type{}, (unsigned)(g1 * qt1));
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
                const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
                static const bool s200Qq8 = !(getenv("AF3_FL_200_8_QQ") && !atoi(getenv("AF3_FL_200_8_QQ")));
                if (s200Qq8 && sms >= 114 && heads == 4 && n >= 193 && n <= 256) {
                  const int last = (n - 1) % BK + 1;
                  // e4m3 gathered rows at 193..256 (128 B a pair instead of 256; requires PIPE=true via s200PipeMode() >= 1).
                  static const bool s200Out8 = !(getenv("AF3_FL_200_OUT8") && !atoi(getenv("AF3_FL_200_OUT8")));
                  p.out8 = s200Out8 && s200PipeMode() >= 1 && GATE_OUT.out8Want && GATE_OUT.in && !GATE_OUT.out &&
                           at == 0 && r == rows && rows == (size_t)n && heads == 4 && D == 32 &&
                           ors == (size_t)n * 128 && ops == 128 && p.pvOvf != nullptr;
                  if (p.out8) GATE_OUT.out8 = true;
                  if (last <= 16) shortBias200_8<16>(p, blocks);
                  else if (last <= 32) shortBias200_8<32>(p, blocks);
                  else if (last <= 48) shortBias200_8<48>(p, blocks);
                  else shortBias200_8<BK>(p, blocks);
                  continue;
                }
                resident(std::true_type{}, blocks);
                continue;
              }
            }
            // 8-bit 2Q medBias (577..640, BT=10, NST=4): replaces legacy 130-CTA rbLong (-42.6 ms at L=600).
            static const bool med8On = !(getenv("AF3_FL_MED8") && !atoi(getenv("AF3_FL_MED8")));
            if (!s600_4x2 && med8On && rb && sms >= 114 && heads == 4 && n >= 577 && n <= 640 && r >= 16 && (sms % 20 != 0 || rg2 % (sms / 20) == 0)) {
              const int last = (n - 1) % BK + 1;
              if (last <= 16) medBias2Q<true, 16>(p, sms);
              else if (last <= 32) medBias2Q<true, 32>(p, sms);
              else if (last <= 48) medBias2Q<true, 48>(p, sms);
              else medBias2Q<true, BK>(p, sms);
              continue;
            }
            // 8-bit R=4 x TQ=2 (5.0 KiB/unit, NST=4, zero Q scaling, single k32 SS-WGMMA) for n >= 769 (and 577..640 when s600_4x2):
            static const int  s8RhEnv   = getenv("AF3_FL_S8_4X2_RH") ? atoi(getenv("AF3_FL_S8_4X2_RH")) : -1;
            static const int  s8L2pEnv  = getenv("AF3_FL_S8_4X2_L2P") ? atoi(getenv("AF3_FL_S8_4X2_L2P")) : -1;
            if (s8_4x2Env && sms >= 114 && heads == 4 &&
                ((n >= 769 && (n <= flFastMax(true) || long4x2On)) || s8NewRange(n) || (s600_4x2 && n >= 577 && n <= 640) || s8Low) && qt1 >= 4) {
              const int last = (n - 1) % BK + 1;
              static const int fl4x3Env8 = getenv("AF3_FL_4X3") ? atoi(getenv("AF3_FL_4X3")) : -1;
              const PvHaccPlan pl8 = pvHaccPlan(n, heads, D, true, true);
              const bool use4x3_8 = pl8.use4x3;
              const int pvHaccMode8 = pl8.mode;
              const bool useRh8 = (s8RhEnv >= 0) ? (s8RhEnv != 0) : (use4x3_8 || n <= 1280);
              const auto kvL2 = l2pEnum(s8L2pEnv >= 0 ? s8L2pEnv : (useRh8 ? 3 : 0));
              const auto qL2  = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (useRh8 ? 3 : 0));
              const auto bL2  = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3));
              p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
              p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
              p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, biasUse, { (uint64_t)biasD0, (uint64_t)biasD1, (uint64_t)heads },
                              { (uint64_t)biasD0 * 2, (uint64_t)biasD1 * biasD0 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
              p.items = qtp * rg4 * heads;
              if (fabsf(vScale - pl8.vScale()) > 1e-12f) {
                fprintf(stderr, "flash90: V-scale mismatch 8b (producer=%g expected=%g n=%d mode=%d)\n", vScale, pl8.vScale(), n, pl8.mode);
                lfExit(1);
              }
              p.outSc = pl8.outScale();
              p.use195 = pl8.use195;
              static const bool pv8Th65 = !(getenv("AF3_PV8_65") && !atoi(getenv("AF3_PV8_65")));
              static const int pv8E5Env = getenv("AF3_PV8_E5") ? atoi(getenv("AF3_PV8_E5")) : 1;   // (#1103d: 1=unified e5m2 A32/12.5 in 8a2; 2=excl CONF_LAST_BLOCK; 0=e4m3 off)
              const bool pv8E5On = lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && (pv8E5Env == 1 || (pv8E5Env == 2 && !CONF_LAST_BLOCK));
              // values above 6.5 select the e5m2 instance (PV8_E5=true), whose code range allows up to 14.5 at A 32
              p.pv8Th = pv8E5On ? 12.5f : (CONF_LAST_BLOCK ? 2.5f : (p.n > 1400 ? 3.5f : ((lfmath::allowApprox2() && pv8Th65) ? 6.5f : 4.5f)));
              p.use246 = pl8.use246;
              p.kvf = kvFirst(true, pl8.mode == 3);
              vsg.ok = true;
              p.vsub = vShift; vshg.ok = true;
              static const int fl4x4Env8 = getenv("AF3_FL_4X4") ? atoi(getenv("AF3_FL_4X4")) : -1;
              auto armV8T = [&](int lvl) {   // (PV8T: the producer's e4m3 V^T tiles of this attention, if it wrote them)
                p.pv8t = false; p.biasT = false; p.kv8p = false; p.kv8pAtRg = 0;
                p.qHp = 0; p.qHint = 0; p.qOrd = 0;
                if (v8tBuf && v8tL == n && rows == (size_t)n && pv8Level() >= lvl && pvHaccMode8 == 3 && p.use195 && p.outSc == 1.f) {
                  if (kv8pOn(n)) {
                    if ((at & 3) != 0) return;
                    const uint64_t RT = (uint64_t)(kv8pRows(v8tL) >> 2) * (uint64_t)v8tT;      // (#722: a partial last group has its box)
                    p.k8t = true; p.kv8p = true; p.kv8pAtRg = (int)(at >> 2);
                    p.mk8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf, { 128, 128 * RT, 4 },
                                     { 128, 16384 * RT }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                    if (qCompact && qPacked) {   // (fable #664b: [head][row][pos][32]; this slice's rows of head h at row h * n + row)
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * n * 32,
                                      { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32 }, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                      p.qHp = n; p.qHint = (uint8_t)qHintMode(); p.qOrd = (uint8_t)qOrderMode();
                    } else
                    if (qCompact)
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * n * 128,
                                      { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128 }, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                  } else {
                    p.mv8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + at * (size_t)v8tT * 8192u,
                                     { 64, (uint64_t)v8tT * 128, (uint64_t)r }, { 64, (uint64_t)v8tT * 8192 }, { 64, 32, 1 },
                                     CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
                    p.k8t = k8tOn(n);
                    if (p.k8t)
                      p.mk8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + (size_t)(v8tL + at) * v8tT * 8192u,
                                       { 32, 256, (uint64_t)((r + 3) / 4) * 4 * v8tT }, { 32, 8192 }, { 32, 256, 1 },
                                       CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
                  }
                  p.biasT = biasTArmed && lvl == 3;
                  p.pv8t = true;
                }
              };
              const bool use4x4_8 = (fl4x4Env8 > 0 || (fl4x4Env8 < 0 && fl4x3Env8 < 0 && (qt1 == 13 || (n >= 961 && (qt1 % 4) != 1) || s8Low || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n) || s8Q4(n)))) &&
                                    fl4x3Env8 <= 0 && pvHaccMode8 >= 1 && (n >= 769 || s8Low || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n)) && n <= flFastMax(true);
              if (qPacked && !use4x4_8) { fprintf(stderr, "flash90: packed Q (AF3_Q_PACKED) has no reader for %d tokens\n", n); lfExit(1); }
              if (use4x4_8) {
                PV_HACC_USED = true;
                armV8T(3);
                if (qPacked && !p.qHp) { fprintf(stderr, "flash90: packed Q (AF3_Q_PACKED) not taken at %d tokens\n", n); lfExit(1); }
                p.out8 = GATE_OUT.out8Want && GATE_OUT.in && !GATE_OUT.out && at == 0 && r == rows && rows == (size_t)n && heads == 4 && D == 32;
                if (p.out8) GATE_OUT.out8 = true;
                const int last = heads == 4 && D == 32 ? flTail8(n) : (n - 1) % BK + 1;   // (only this body masks the whole slack)
                const int nTri = (4 - (qt1 % 4)) % 4;
                p.items = ((qt1 - 3 * nTri) / 4 + nTri) * rg4 * heads;
                const int lastW8 = (last <= 16) ? 16 : (last <= 32) ? 32 : (last <= 48) ? 48 : BK;
                bool spRan8 = false;
                if (sp8WillRun(p, lastW8, pvHaccMode8)) {
                  if (spLm64Env() > 0) {
                    if (n <= 2048 && at == 0 && (int)r == n) {
                    const int rg4All = kv8pRows(v8tL) >> 2;
                    const size_t lmKvBytes = (size_t)4 * (size_t)rg4All * 16384u;
                    const size_t lmBBytes = p.biasT ? ((size_t)heads * 64u * (size_t)biasD0 * sizeof(half))
                                                    : ((size_t)heads * (size_t)n * 64u * sizeof(half));
                    uint8_t* lmKvBuf = nullptr;
                    if (lmKvFused && lmKvFusedL == n && spLm64FuseEnv() > 0) {
                      lmKvBuf = const_cast<uint8_t*>(lmKvFused);
                    } else {
                      lmKvBuf = lm64Scratch(0, lmKvBytes);
                      lm64PoolKV8PK<<<dim3((unsigned)rg4All, 4u), 256, 0, STREAM>>>(v8tBuf, lmKvBuf, rg4All, v8tT, n);
                    }
                    half* lmBiasBuf = reinterpret_cast<half*>(lm64Scratch(1, lmBBytes));
                    p.mv8t = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, lmKvBuf,
                                     { 128, (uint64_t)128 * (uint64_t)rg4All, 4 },
                                     { 128, (uint64_t)16384 * (uint64_t)rg4All },
                                     { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                    if (p.biasT) {
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lmBiasBuf,
                                     { (uint64_t)biasD0, 64, (uint64_t)heads },
                                     { (uint64_t)biasD0 * 2, (uint64_t)64 * (uint64_t)biasD0 * 2 },
                                     { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
                    } else {
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lmBiasBuf,
                                     { 64, (uint64_t)n, (uint64_t)heads },
                                     { 128, (uint64_t)n * 128 },
                                     { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
                    }
                      launchSpSel(p, static_cast<const void*>(lmBiasBuf), nullptr, biasD0, spLm64AlphaEnv(), true);
                      p.qBias = reinterpret_cast<const float*>(spCurDev());
                      ++SPARSE_CALLS; ++SPARSE_LM64_CALLS; spRan8 = true;
                    }
                  } else {
                    static const int flP8_8  = getenv("AF3_FL_P8_8") ? atoi(getenv("AF3_FL_P8_8")) : 1;
                    static const int flP8T_8 = getenv("AF3_FL_P8T")  ? atoi(getenv("AF3_FL_P8T"))  : 1;
                    const bool isP8_8 = flP8_8 && (flP8_8 != 2 || ((lastW8 == 64 || lastW8 == 32) && (n % 8) == 0)) && (qt1 % 4) == 2;
                    const bool old791_8 = (lastW8 == 32 && qt1 == 13 && (n == 800 || n == 792) && heads == 4 && sms == 132);
                    const bool isP8T_8 = !isP8_8 && (lastW8 <= 32) && flP8T_8 && (old791_8 || (flP8T_8 != 2 && (qt1 % 4) == 1 && qt1 >= 5));
                    const int itemKind8 = isP8_8 ? 2 : (isP8T_8 ? 3 : 1);
                    const int qLay8 = (p.biasT ? 1 : 0) | (p.qHp ? 2 : 0) | (qCompact ? 4 : 0) | (p.kv8p ? 8 : 0) | (1 << 5) | (qCompact ? 64 : 0);
                    launchSpSel(p, static_cast<const void*>(qkvg), static_cast<const void*>(v8tBuf), qLay8, (v8tT << 4) | itemKind8, true);
                    p.qBias = reinterpret_cast<const float*>(spCurDev());
                    ++SPARSE_CALLS; ++SPARSE_PLAIN_CALLS; spRan8 = true;
                  }
                }
                if (!spRan8 && SPARSE_PASS) ++SPARSE_DENSE_CALLS;
                Rc8Fork* fork8 = RC8_FORK8; RC8_FORK8 = nullptr;
                const int grid = fork8 && useRh8 && pvHaccMode8 == 3 && qCompact && v8tG.only && v8tT == qt1 && !spRan8
                    ? fork8->start(p, sms, lastW8, stride, qkvg, v8tBuf) : sms;
                if (last <= 16) streamRows8_4x4<16>(p, grid, useRh8, pvHaccMode8);
                else if (last <= 32) streamRows8_4x4<32>(p, grid, useRh8, pvHaccMode8);
                else if (last <= 48) streamRows8_4x4<48>(p, grid, useRh8, pvHaccMode8);
                else streamRows8_4x4<BK>(p, grid, useRh8, pvHaccMode8);
                if (fork8) fork8->finishRow();
                continue;
              }
              if (use4x3_8) {   // (three FP32 accumulators do not fit: else the 4x2 forms)
                if (SPARSE_PASS) ++SPARSE_DENSE_CALLS;
                PV_HACC_USED = true;
                const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
                const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
                p.items = qtp3 * rg4 * heads;
                if (last <= 16) streamRows8_4x3<16>(p, sms, useRh8, pvHaccMode8);
                else if (last <= 32) streamRows8_4x3<32>(p, sms, useRh8, pvHaccMode8);
                else if (last <= 48) streamRows8_4x3<48>(p, sms, useRh8, pvHaccMode8);
                else streamRows8_4x3<BK>(p, sms, useRh8, pvHaccMode8);
                continue;
              }
              if (SPARSE_PASS) ++SPARSE_DENSE_CALLS;
              const bool oddSolo8 = sOddSolo && ((qt1 & 1) != 0);
              const int ef8Ovr = (n > flFastMax(true) && !getenv("AF3_FL_S8_EF")) ? longEfEnv : -1;
              p.pv8t = false;
              if (!oddSolo8 && !biasTArmed) armV8T(5);   // (a transposed bias has no 4x2 reader: left untaken, the guard redoes the group)   // (AF3_PV8=5: the 4x2 kernel's V^T too - 577..768)
              if (last <= 16) streamRows8_4x2<16>(p, sms, useRh8, oddSolo8, pvHaccMode8, ef8Ovr);
              else if (last <= 32) streamRows8_4x2<32>(p, sms, useRh8, oddSolo8, pvHaccMode8, ef8Ovr);
              else if (last <= 48) streamRows8_4x2<48>(p, sms, useRh8, oddSolo8, pvHaccMode8, ef8Ovr);
              else streamRows8_4x2<BK>(p, sms, useRh8, oddSolo8, pvHaccMode8, ef8Ovr);
              continue;
            }
            // Resident bias past 512 tokens to 832 (GH200 a46c225 / H100A 72d8ae5; AF3_FL_RBL=0 off)
            static const bool rbLong = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
            if (rb && rbLong && n > 512 && n <= 13 * BK) {
              const int g1 = std::min(heads * rg4, sms / qt1);
              if (g1 >= heads && heads * rg4 >= g1) {
                using LL = RBLay<4, 3, 32, true, false, true, true, false, 13>;
                static_assert(LL::BYTES <= 232448, "flash90 RB long smem");
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, false, tail, 13>;
                  static LF_TLS bool ready = false;
                  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
                  kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
                };
                if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
                continue;
              }
            }
            if (sms >= 114 && heads == 4 && n > 13 * BK && n <= 1400) {
              const int last = (n - 1) % BK + 1;
              if (n >= 833 && n <= 896) {
                if (last <= 16) longBias<true, 16>(p, sms);
                else if (last <= 32) longBias<true, 32>(p, sms);
                else longBias<true, BK>(p, sms);
                continue;
              }
              if (n >= 961 && n <= 1024) {
                if (last <= 16) keepKV<true, 16>(p);
                else if (last <= 32) keepKV<true, 32>(p);
                else keepKV<true, BK>(p);
                continue;
              }
              static const bool s8Panel = !(getenv("AF3_FL_S8_PANEL") && !atoi(getenv("AF3_FL_S8_PANEL")));
              auto stream8 = [&](auto prefix) {
                constexpr int full = decltype(prefix)::value;
                if (last <= 16) streamRows8<false, 16, full>(p, sms);
                else if (last <= 32) streamRows8<false, 32, full>(p, sms);
                else if (last <= 48) streamRows8<false, 48, full>(p, sms);
                else streamRows8<false, BK, full>(p, sms);
              };
              if (s8Panel && (qt1 == 17 || qt1 == 18)) stream8(std::integral_constant<int, 16>{});
              else if (s8Panel && (qt1 == 21 || qt1 == 22)) stream8(std::integral_constant<int, 20>{});
              else stream8(std::integral_constant<int, 0>{});
              continue;
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages, ROW_HEADS=true + shortTail (bit-exact)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            auto launchS = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, false, tail, 8, true>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchS(std::true_type{});
            else launchS(std::false_type{});
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, OT, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, OT, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (rb && n <= 512) {
          auto residentG = [&](auto paired, unsigned blocks) {
            constexpr bool two = decltype(paired)::value;
            using Layout = RBLay<4, 4, 32, true, two, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, OT, 1, 32, true, two, true, true, !two, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
              kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
          };
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            residentG(std::false_type{}, (unsigned)(g1 * qt1));
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            residentG(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
            continue;
          }
        }
        static const bool rbLongG = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
        if (rb && rbLongG && n > 512 && n <= 13 * BK) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if (g1 >= heads && heads * rg4 >= g1) {
            using LLG = RBLay<4, 3, 32, true, false, true, true, true, 13>;
            static_assert(LLG::BYTES <= 232448, "flash90 RB long gated smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, true, tail, 13>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LLG::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), LLG::THREADS, LLG::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        auto launchGS = [&](auto shortKeys) {
          constexpr bool tail = decltype(shortKeys)::value;
          auto kernel = flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true, tail, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
          kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        };
        if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchGS(std::true_type{});
        else launchGS(std::false_type{});
        continue;
      }
      // Gated f16 D=32 models (OpenDDE / Mol-1 / etc., both half and bf16 out): resident bias to 512 tokens at EVEN query-tile counts (GH200 f2d33b1)
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, OT, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      static const bool group64 = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
        // Share K8+V16 across 3 query tiles (qt=5,6,8,9,12,...) or 2 rows x 2 query tiles (qt=4,7,10,13,17,...) with ROW_HEADS=true.
        if (sms >= 114 && group64 && qt1 >= 4) {
          const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
          if (use3Q) {
            p.items = ((qt1 + 2) / 3) * (int)r * heads;
            using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3>;
            static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<3, 4, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          } else {
            p.items = ((qt1 + 1) / 2) * rg2 * heads;
            using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2>;
            static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, OT, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          }
          continue;
        }
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<2, 4, OT, 1, 64, true, false, true, true, true, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1, H100A f074383): share K/V across 3 query tiles when qt >= 6 (else 2R) with ROW_HEADS=true.
      if (sms >= 114 && group64 && n >= 193) {
        const bool shortKeys = (n - 1) % BK < 16;
        const bool triple = qt1 >= 6 && (qt1 % 3 != 1 || qt1 >= 12);
        if (triple) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3F = RBLay<3, 3, 64, false, true, false, false, false, 8, 3>;
          static_assert(L3F::BYTES <= 232448, "flash90 D=64 FP16 3Q smem");
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<3, 3, OT, 1, 64, false, true, false, false, false, false, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3F::THREADS, L3F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          using L2F = RBLay<2, 3, 64, false, false, false, false, false, 8>;
          auto launch = [&](auto shortTailTag) {
            constexpr bool tail = decltype(shortTailTag)::value;
            auto kernel = flash90K<2, 3, OT, 1, 64, false, false, false, false, false, false, tail, 8, true>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2F::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2F::THREADS, L2F::BYTES, STREAM>>>(p);
          };
          if (shortKeys) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
    }
    // (opus-55-opt-h100 ce54290) 16-bit D=32 resident bias at R=5 where 5 key tiles hold the bias (<= 320 tokens):
    // 21 warps/SM for 17 via setmaxnreg producer group (24 / 88 regs). AF3_FL_R5=0 for the 4-group form.
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && !std::is_same_v<OT, uint8_t>) {
      static const bool r5 = !(getenv("AF3_FL_R5") && !atoi(getenv("AF3_FL_R5")));
      static const bool rb5 = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + 4) / 5), sms / qt);
      if (r5 && rb5 && sms == 114 && r == (size_t)n && n >= 193 && qt <= 5 && groups >= heads) {
        p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + 4) / 5) * heads);
        auto launch = [&](auto tail) {
          using Layout = RBLay<5, 3, 32, false, false, false, true, false, 5>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 five-group shared memory");
          auto kernel = flash90K<5, 3, OT, 1, 32, false, false, false, true, true, false, decltype(tail)::value, 5>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if ((n - 1) % BK < 16) launch(std::true_type{});
        else launch(std::false_type{});
        continue;
      }
    }
    if constexpr ((D == 32 || D == 64) && R * D == 128 && NST == 3 && MB == 1) {
      // H100A 9f03227: pin up to 10 FP16 bias tiles for odd D=32 query counts and shorten
      // 1-16 key tails via m64n16k16 on D=32 & D=64 FP16 grid attention.
      constexpr bool resident = D == 32;
      constexpr int capacity = 10;
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + R - 1) / R), sms / qt);
      const bool shortKeys = (n - 1) % BK < 16;
      if (sms >= 114 && r == (size_t)n && n >= 193 && qt <= capacity &&
          (resident ? (rb && groups >= heads) : shortKeys)) {
        auto launch = [&](auto tail) {
          using Layout = RBLay<R, NST, D, false, false, false, resident, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 shared memory");
          auto kernel = flash90K<R, NST, OT, MB, D, false, false, false, resident, resident, false, decltype(tail)::value, capacity>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          const int blocks = resident ? groups * qt : std::min(p.items, sms);
          kernel<<<(unsigned)blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) launch(std::true_type{});
        else if constexpr (resident) launch(std::false_type{});
        continue;
      }
    }
    if constexpr (D == 16 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half>) {
      // Template-stack D=16 attention: LONG_BIAS resident bias up to 16 tiles (1024 tokens: BT=16 NST=4)
      // + fast streamed NST=4 fallback (>1024 tokens), with ZERO_Y, PEAKS, 4 tail widths, BIG_PROD stepPipe (EARLY_REL), MASK_BIAS, and PDL.
      // AF3_FL_D16_OPT=0 restores C86 dispatch; AF3_FL_D16_RB_MAX sets max RB tile count (default 16, 0=stream only); AF3_FL_D16_PIPE=0/1 (default 1).
      static const bool d16Opt = !(getenv("AF3_FL_D16_OPT") && !atoi(getenv("AF3_FL_D16_OPT")));
      static const int d16RbMax = getenv("AF3_FL_D16_RB_MAX") ? atoi(getenv("AF3_FL_D16_RB_MAX")) : 16;
      static const int d16Pipe = getenv("AF3_FL_D16_PIPE") ? atoi(getenv("AF3_FL_D16_PIPE")) : 1;
      static const bool d16Rb = !(getenv("AF3_FL_D16_RB") && !atoi(getenv("AF3_FL_D16_RB")));
      static const bool rb16 = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int last = (n - 1) % BK + 1;
      // (#653, claude q620) The 4x2 stream form from 4 query tiles (193 tokens) at level 2, where the resident forms ran below 16:
      // GH200 16a2 warm trunk R10: 200 -0.55 ms (8/8 pairs), 400 -1.2, 600 -2.2, 800 -10.5 (-0.5%). It takes the 2-op exp fold, so
      // the bytes change: other levels, a PV_HACC_OFF / HOLD replay and AF3_FL_D16_4X2=0/1 or AF3_FL_D16_PIPE=0 keep the old bound,
      // whatever AF3_FL_D16_4X2_MINQT (4..16 at level 2; 16: as before) says
      static const int d16_4x2 = getenv("AF3_FL_D16_4X2") ? atoi(getenv("AF3_FL_D16_4X2")) : 2; // 0=off, 1=QT16, 2=QT>=d16MinQt
      static const int d16MinQtEnv = getenv("AF3_FL_D16_4X2_MINQT") ? std::min(16, std::max(4, atoi(getenv("AF3_FL_D16_4X2_MINQT")))) : 4;
      const int d16MinQt = (use192sLevel2() && d16Pipe && d16_4x2 >= 2) ? d16MinQtEnv : 16;
      if (d16Opt && sms >= 114 && qt >= std::min(7, d16MinQt)) {
        const int pairs = heads * qt;
        const int sets = pairs > 0 ? (sms / pairs) : 0;
        const int spare = sms - sets * pairs;
        const int rg4 = (int)((r + 3) / 4);
        const bool canLongRb = rb16 && d16Rb && qt <= d16RbMax && sets >= 1 && rg4 >= sets && (spare > 0 || (rg4 % sets) == 0);
        auto launchLongRb = [&](auto btTag, auto nstTag, auto lastTag) {
          constexpr int BT_ = decltype(btTag)::value;
          constexpr int NST_ = decltype(nstTag)::value;
          constexpr int LAST_ = decltype(lastTag)::value;
          auto go = [&](auto pipeTag, auto efTag) {
            constexpr bool usePipe = decltype(pipeTag)::value;
            constexpr int EF = decltype(efTag)::value;
            using Layout = RBLay<4, NST_, 16, false, false, false, true, false, BT_, 0, false, false, true, false, (int)sizeof(OT), usePipe>;
            static_assert(Layout::BYTES <= 232448, "flash90 D=16 LONG_BIAS smem");
            auto kernel = flash90K<4, NST_, OT, 1, 16, false, false, false, true, true, false, LAST_ < BK, BT_, false, 0, LAST_, false, false, true, false, false, usePipe, true, EF, usePipe>;
            static LF_TLS bool ready = false;
            if (!ready) {
              CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
              ready = true;
            }
            trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
          };
          if (d16Pipe && useShort192s()) { PV_HACC_USED = true; go(std::true_type{}, std::integral_constant<int, 24>{}); }
          else if (d16Pipe) go(std::true_type{}, std::integral_constant<int, 0>{});
          else go(std::false_type{}, std::integral_constant<int, 0>{});
        };
        auto dispatchLongRb = [&](auto btTag, auto nstTag) {
          if (last <= 16) launchLongRb(btTag, nstTag, std::integral_constant<int, 16>{});
          else if (last <= 32) launchLongRb(btTag, nstTag, std::integral_constant<int, 32>{});
          else if (last <= 48) launchLongRb(btTag, nstTag, std::integral_constant<int, 48>{});
          else launchLongRb(btTag, nstTag, std::integral_constant<int, BK>{});
        };
        if (d16Pipe && ((d16_4x2 == 1 && qt == 16) || (d16_4x2 >= 2 && qt >= d16MinQt))) {
          static const int d16KvL2p = getenv("AF3_FL_D16_KVL2P") ? atoi(getenv("AF3_FL_D16_KVL2P")) : 3;
          const int qtp16 = (qt + 1) / 2;
          p.items = heads * rg4 * qtp16;
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 16u, 64u, 4u },
                          CU_TENSOR_MAP_SWIZZLE_NONE, qL2pGlob);
          const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
          const cuuint64_t pitch4[] = { 8 * W, 2 * W, 8 * W * n };
          const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
          const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * n * 4 * W), shape4, pitch4, box4, step4,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
              l2pEnum(d16KvL2p), CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16_D16_4x2 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
          if (last <= 16)      streamRows16_D16_4x2<16>(p, sms);
          else if (last <= 32) streamRows16_D16_4x2<32>(p, sms);
          else if (last <= 48) streamRows16_D16_4x2<48>(p, sms);
          else                 streamRows16_D16_4x2<BK>(p, sms);
          continue;
        }
        if (canLongRb && qt <= 16) { dispatchLongRb(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}); continue; }
        auto launchStream = [&](auto lastTag) {
          constexpr int LAST_ = decltype(lastTag)::value;
          auto go = [&](auto pipeTag) {
            constexpr bool usePipe = decltype(pipeTag)::value;
            using Layout = RBLay<4, 4, 16, false, false, false, false, false, 8, 0, false, false, false, false, (int)sizeof(OT), usePipe>;
            static_assert(Layout::BYTES <= 232448, "flash90 D=16 stream smem");
            auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, false, false, false, LAST_ < BK, 8, false, 0, LAST_, false, false, false, false, false, usePipe, true, 0, usePipe>;
            static LF_TLS bool ready = false;
            if (!ready) {
              CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
              ready = true;
            }
            trunkPdlLaunchMask<3>(trunkPdlMask(false, p.n), kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
          };
          if (d16Pipe) go(std::true_type{});
          else go(std::false_type{});
        };
        if (last <= 16) launchStream(std::integral_constant<int, 16>{});
        else if (last <= 32) launchStream(std::integral_constant<int, 32>{});
        else if (last <= 48) launchStream(std::integral_constant<int, 48>{});
        else launchStream(std::integral_constant<int, BK>{});
        continue;
      }
      constexpr int capacity = 10;
      const int groups = std::min(heads * (int)((r + 3) / 4), sms / qt);
      if (rb16 && d16Rb && sms >= 114 && n >= 128 && qt <= capacity && groups >= heads) {
        const bool shortKeys = (n - 1) % BK < 16;
        auto go = [&](auto tailTag) {
          constexpr bool tail = decltype(tailTag)::value;
          using Layout = RBLay<4, 4, 16, false, false, false, true, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 D=16 RB shared memory");
          auto kernel = flash90K<4, 4, OT, 1, 16, false, false, false, true, true, false, tail, capacity, false, 0, 16, false, false, false, false, false, false, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) go(std::true_type{}); else go(std::false_type{});
        continue;
      }
    }
    flash90K<R, NST, OT, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  static_assert(D == 32 || D == 64, "runGated8 expects D=32 or D=64");
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  if (!GATE_OUT.k8 || !GATE_OUT.q8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
    fprintf(stderr, "flash90: runGated8 requires gated Q8/K8/G8 from gin256/ginw90\n"); lfExit(1);
  }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
  constexpr int R = D == 64 ? 2 : 4;
  static const long perEnv8 = getenv("AF3_FL_PER") ? atol(getenv("AF3_FL_PER")) : -1L;
  const size_t per = perEnv8 > 0 ? (size_t)perEnv8 : ((size_t)1 << 20);
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p{};
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
    p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.out = out + at * ors; p.qBias = nullptr; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = outSc; p.noGate = false; p.pvOvf = pvOvfPtr();
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
    const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
    const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
    if constexpr (D == 32) {
      if (rb && n <= 512) {
        auto residentG8 = [&](auto paired, unsigned blocks) {
          constexpr bool two = decltype(paired)::value;
          using Layout = RBLay<4, 4, 32, true, two, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, two, true, true, !two, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        };
        const int g1 = std::min(heads * rg4, sms / qt1);
        if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
          residentG8(std::false_type{}, (unsigned)(g1 * qt1));
          continue;
        }
        if (nc <= sms && rg2 >= 1) {
          residentG8(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
          continue;
        }
      }
      static const bool rbLongG = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
      if (rb && rbLongG && n > 512 && n <= 13 * BK) {
        const int g1 = std::min(heads * rg4, sms / qt1);
        if (g1 >= heads && heads * rg4 >= g1) {
          using LL = RBLay<4, 3, 32, true, false, true, true, true, 13, 0, false, false, false, false, 1>;
          static_assert(LL::BYTES <= 232448, "flash90 RB long gated smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 32, true, false, true, true, true, true, tail, 13>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      if (sms >= 114 && heads == 12 && n > 13 * BK && n <= 1400 && (n - 1) % BK / 16 == 1) {
        streamRows8<true, 32>(p, sms);
        continue;
      }
      p.items = qtp * rg2 * heads;
      using LGS = RBLay<4, 4, 32, true, true, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, true, true, false, false, true, tail, 8, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    } else {
      static const bool group64 = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      if (sms >= 114 && group64 && qt1 >= 4) {
        const bool use3Q = (qt1 % 3 == 0) || (qt1 == 5) || (qt1 == 8);
        if (use3Q) {
          p.items = ((qt1 + 2) / 3) * (int)r * heads;
          using L3 = RBLay<3, 4, 64, true, true, true, false, true, 8, 3, false, false, false, false, 1>;
          static_assert(L3::BYTES <= 232448, "flash90 D=64 FP8 3Q smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<3, 4, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 3>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L3::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L3::THREADS, L3::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        } else {
          p.items = ((qt1 + 1) / 2) * rg2 * heads;
          using L2 = RBLay<4, 3, 64, true, true, true, false, true, 8, 2, false, false, false, false, 1>;
          static_assert(L2::BYTES <= 232448, "flash90 D=64 FP8 2x2 smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 64, true, true, true, false, false, true, tail, 8, true, 2>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L2::BYTES)); ready = true; }
            kernel<<<(unsigned)std::min(p.items, sms), L2::THREADS, L2::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        }
        continue;
      }
      if (rb && n <= 512) {
        const int g1 = std::min(heads * rg2, sms / qt1);
        if (g1 >= heads && heads * rg2 >= g1) {
          using L64R = RBLay<2, 4, 64, true, false, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, true, true, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      using L64S = RBLay<2, 4, 64, true, false, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    }
  }
}

// Exact host predicate mirroring 8-bit runR(n, heads=4, D=32, rows=n) with GATE_OUT.in && k8 && q8
// reaching the streamRows8_4x4 path that sets GATE_OUT.out8 = true.
inline bool willOut8_8(int n) {
  if (!use(n, (size_t)n) || n < 64 || !lfmath::allowApprox2() || PV_HACC_OFF || PV_HACC_HOLD) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return false;
  static const long perEnv = getenv("AF3_FL_PER") ? atol(getenv("AF3_FL_PER")) : -1L;
  const bool autoSliceBase = ((sms >= 132 && n >= 1345 && n <= 1400) || n >= 3072);
  bool will4x3Rh = false;
  if (autoSliceBase) {
    const PvHaccPlan plA = pvHaccPlan(n, 4, 32, true, true);
    if (plA.use4x3) {
      static const int s8RhA = getenv("AF3_FL_S8_4X2_RH") ? atoi(getenv("AF3_FL_S8_4X2_RH")) : -1;
      will4x3Rh = (s8RhA < 0 || s8RhA != 0);
    }
  }
  const bool autoSlice = autoSliceBase && !will4x3Rh;
  const size_t autoPer = n >= 3072 ? (size_t)(2 * sms) : (size_t)360;
  const size_t per = perEnv > 0 ? (size_t)perEnv : (perEnv == 0 ? ((size_t)1 << 20) : (autoSlice ? autoPer : ((size_t)1 << 20)));
  if (per < (size_t)n) return false;
  static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
  static const bool mixedOn = !(getenv("AF3_FL_MIXED") && !atoi(getenv("AF3_FL_MIXED")));
  static const bool s600_4x2 = !(getenv("AF3_FL_600_4X2") && !atoi(getenv("AF3_FL_600_4X2")));
  static const bool s8_4x2Env = !(getenv("AF3_FL_S8_4X2") && !atoi(getenv("AF3_FL_S8_4X2")));
  static const bool med8On = !(getenv("AF3_FL_MED8") && !atoi(getenv("AF3_FL_MED8")));
  static const bool long4x2On = long4x2Enabled();
  static const int fl4x3Env8 = getenv("AF3_FL_4X3") ? atoi(getenv("AF3_FL_4X3")) : -1;
  static const int fl4x4Env8 = getenv("AF3_FL_4X4") ? atoi(getenv("AF3_FL_4X4")) : -1;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = 4 * qtp;
  const int rg2 = (n + 1) / 2, rg4 = (n + 3) / 4;
  const bool mixed = mixedOn && rb && (qt1 == 5 || qt1 == 7 || qt1 == 9);
  const bool s8Low = flS8_400(n);
  const bool s8LoSkip = s8LoWin(n) && s8_4x2Env;
  if (mixed && !s8Low && !s8LoSkip) return false;
  if (rb && n <= 512 && !s8Low && !s8LoSkip) {
    const int g1 = std::min(4 * rg4, sms / qt1);
    if (((qt1 & 1) && qt1 >= 3 && g1 >= 4 && 4 * rg4 >= g1) || (nc <= sms && rg2 >= 1)) return false;
  }
  if (!s600_4x2 && med8On && rb && n >= 577 && n <= 640 && (sms % 20 != 0 || rg2 % (sms / 20) == 0)) return false;
  if (!(s8_4x2Env && ((n >= 769 && (n <= flFastMax(true) || long4x2On)) || s8NewRange(n) || (s600_4x2 && n >= 577 && n <= 640) || s8Low) && qt1 >= 4)) return false;
  const PvHaccPlan pl8 = pvHaccPlan(n, 4, 32, true, true);
  return (fl4x4Env8 > 0 || (fl4x4Env8 < 0 && fl4x3Env8 < 0 && (qt1 == 13 || (n >= 961 && (qt1 % 4) != 1) || s8Low || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n) || s8Q4(n)))) &&
         fl4x3Env8 <= 0 && pl8.mode >= 1 && (n >= 769 || s8Low || (flS8_4x4_600() && n >= 577 && n <= 640) || s8New4(n)) && n <= flFastMax(true);
}
}  // namespace fl90
