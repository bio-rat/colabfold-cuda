// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#pragma once
#include <cuda.h>

#include <map>
namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
constexpr int BQ = 64, BK = 64;
constexpr int BIAS_B = BQ * BK * 2;                           // a bias tile 8 KB
// D: the head's width - 32 (the trunk's), or 16 (the template stack's): a K or V tile is 64 keys of D halves, 4 KB or 2
template <int R, int NST, int D = 32> struct Lay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int STAGE = BIAS_B + R * 2 * KV_B;          // bias | K r, V r ...
  static constexpr int QG = R * 2 * KV_B;                      // a work item's queries and gates: Q r, G r ... (two slots)
  static constexpr int ONES = NST * STAGE, QGS = ONES + 2048, YS = QGS + 2 * QG, BARS = YS + R * BQ * D * 2;
  static constexpr int BYTES = BARS + (2 * NST + 4) * 8 + 1024;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(Lay<4, 3>::BYTES <= 232448, "flash90 shared memory");
static_assert(Lay<2, 3, 64>::BYTES <= 232448, "flash90 shared memory, 64-wide heads");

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
// (#771, from Zhen Cao's report: the softmax reads a stage's bias / keys with ordinary loads, the next TMA write to that stage goes
//  through the async proxy. The barrier orders the threads, a fence in the issuing thread (after `barWait(empty + s, ..)`) orders the two proxies. GH200, 8-bit
//  4x4 kernel, 800-1,400 tokens: -0.6 .. +1.3 ms a fold, level; same bytes.)
struct GateOut {
  bool want = false, in = false, att = false, out = false;
  bool sparseOk = false;     // (block-sparse pair attention: Pairformer blocks >= skipB)
  int spKey = -1;            // (#1244: 2 x Pairformer block + ending: the attention's own mask slot)
  bool out8Want = false, out8 = false;   // (#438B: gathered written directly as e4m3 [n][n][128])
  bool qh = false;           // (QH: the f16 queries were written times qs)
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
  float vScale = 1.f;        // (V written as vScale x V for PV_HACC headroom, undone in flash90 PV_HACC write-out; 1 whenever unscaled)
  float vShift = 0.f;        // (V written as V + vShift, gout90::qkvVShift: subtracted in the PV_HACC write-outs; 0 whenever the producer folded none)
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
inline LF_TLS GateOut GATE_OUT;
// Hopper block-sparse pair attention (AF3_FL_SP_MODE=2 default ON for --approx=2 without --toma; 0=off; 1=adaptive smooth b_lse; 9=all-ones diagnostic control).
inline bool spPassesSetEnv() { static const bool v = getenv("AF3_FL_SP_PASSES") != nullptr; return v; }
inline int spPassesEnv() { static const int v = getenv("AF3_FL_SP_PASSES") ? atoi(getenv("AF3_FL_SP_PASSES")) : -1; return v; }
inline int spSkipBEnv() { static const int v = getenv("AF3_FL_SP_SKIPB") ? atoi(getenv("AF3_FL_SP_SKIPB")) : 2; return v; }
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
inline int spDiagEnv() { static const int v = getenv("AF3_FL_SP_DIAG") ? atoi(getenv("AF3_FL_SP_DIAG")) : ((spModeEnv() == 2 && spSoftEnv()) ? 0 : (spModeEnv() == 2 ? 3 : 7)); return v; }
inline int spFloorEnv() { static const int v = getenv("AF3_FL_SP_FLOOR") ? atoi(getenv("AF3_FL_SP_FLOOR")) : 70; return v; }
inline int spThrEnv(bool is8) { static const int v = getenv("AF3_FL_SP_THR") ? atoi(getenv("AF3_FL_SP_THR")) : -1; return v >= 0 ? v : (is8 ? 75 : 40); }
inline int spPoolEnv() { static const int v = getenv("AF3_FL_SP_POOL") ? atoi(getenv("AF3_FL_SP_POOL")) : 50; return v; }
constexpr size_t SP_SMP_HALVES = (size_t)4 * 32 * 4 * 2048;     // [head][query tile][sample][key]
inline float* spSmpDev() {
  static LF_TLS float* d = nullptr;
  if (!d) { CK(cudaMalloc(&d, SP_SMP_HALVES * 2)); CK(cudaMemset(d, 0, SP_SMP_HALVES * 2)); }
  return d;
}
inline int spQkScalePctEnv() { static const int v = getenv("AF3_FL_SP_QK_SCALE_PCT") ? atoi(getenv("AF3_FL_SP_QK_SCALE_PCT")) : 100; return v; }
inline uint32_t* spBufDev() {
  static LF_TLS uint32_t* d = nullptr;
  // Deterministic pre-capture 1,048,640 B scratch ((16 + 512 * 16 * 32) * sizeof(uint32_t), covers n <= 2048, H <= 16):
  //   buf[0..15]         : header {spMode (1=per-head qtMaskG, 2=per-rg4 itemMask, 9=all-ones), spDiag, tiles, heads, headDenseMask(zero-init, reserved), ...}
  //   mode 1 (per-head)  : buf + 16 holds qtMaskG[h * 32 + qt] (H <= 16 -> 512 u32); tail past buf + 16 + 16 * 32 free for per-head stats
  //   mode 2 (per-rg4)   : buf + 16 holds itemMask[(g * heads + h) * 32 + qt] (g = row0 >> 2 < 512, H <= 16, qt < 32)
  constexpr size_t kSpBufBytes = (size_t)(16u + 512u * 16u * 32u) * sizeof(uint32_t);   // 1,048,640 B
  if (!d) { CK(cudaMalloc(&d, kSpBufBytes)); CK(cudaMemset(d, 0, (size_t)64)); }
  return d;
}
// (#1244 host-only zero-launch selector reuse, mode 2 only: AF3_FL_SP_SEL = bitmask of sparse passes that run the selector
//  (bit 0 always forced on). On reuse passes launchSpSel skips BOTH selector kernels completely and the attention consumes
//  the slot written by the last select pass via a separate reuse CUDA graph -> zero selector launches, zero PDL bubbles.)
constexpr int SP_SLOTS = 128;
constexpr int SP_CONF_SLOT_BASE = 96;   // (BIO-RAT #1155: slots 96..103 = the confidence blocks, trunk 0..95, MSA stacks 112..)
constexpr int SP_CONF_SLOT_CNT  = 8;
constexpr size_t SP_SLOT_WORDS = 70656;     // header 16 + masks 512 * 4 * 32 + pad, bias LSE 4096 at 65568, bad flags after it
// (claude #1245: chains shorter than AF3_FL_SP_SHORT tokens - peptides, oligonucleotides, ligands - are averaged away in the selector's
//  64-token tile means. Bit t = tile t holds a token of such a chain: AF3_FL_SP_SHORT_LVL=1 always keeps it as a key tile, =2 also computes
//  every key for the rows and queries in it. No short chain: no bit, same masks)
inline int spShortEnv()    { static const int v = getenv("AF3_FL_SP_SHORT") ? atoi(getenv("AF3_FL_SP_SHORT")) : 128; return v; }
inline int spShortLvlEnv() { static const int v = getenv("AF3_FL_SP_SHORT_LVL") ? atoi(getenv("AF3_FL_SP_SHORT_LVL")) : 2; return v; }
inline LF_TLS uint32_t SP_SHORT_TILES = 0u;
inline void spShortTiles(const int* asym, int n) {
  SP_SHORT_TILES = 0u;
  if (!asym || spShortEnv() <= 0 || n > 2048) return;
  std::map<int, int> len; for (int i = 0; i < n; ++i) ++len[asym[i]];
  for (int i = 0; i < n; ++i) if (len[asym[i]] < spShortEnv()) SP_SHORT_TILES |= 1u << (i >> 6);
}
inline uint32_t spSelEnv(bool is8 = true) {
  static const bool set = getenv("AF3_FL_SP_SEL") != nullptr;
  static const uint32_t ev = []() -> uint32_t {
    const char* e = getenv("AF3_FL_SP_SEL");
    if (!e) return 0u;
    const uint32_t x = (uint32_t)strtoul(e, nullptr, 0);
    return x ? (x | 1u) : 0u;
  }();
  return set ? ev : (is8 ? 0x13u : 0x03u);
}
inline bool spReuse() { return spSelEnv() != 0u && spModeEnv() == 2 && spLm64Env() <= 0; }
inline LF_TLS bool SPARSE_SELECT_PASS = true;
// (a slot belongs to a block and a direction, not to a running count: a block held in its safe form is dense in some passes only)
inline LF_TLS int SP_SLOT = -1;
inline LF_TLS bool SP_CHOSEN[SP_SLOTS] = {};     // this fold's selectors have written the slot
inline uint32_t* spSlotBase() {
  static LF_TLS uint32_t* d = nullptr;
  if (!d) { CK(cudaMalloc(&d, (SP_SLOTS * SP_SLOT_WORDS + 16) * 4)); CK(cudaMemset(d, 0, (SP_SLOTS * SP_SLOT_WORDS + 16) * 4)); }
  return d;
}
inline uint32_t* spCurDev() { return (spReuse() && SP_SLOT >= 0) ? (spSlotBase() + (size_t)SP_SLOT * SP_SLOT_WORDS) : spBufDev(); }
inline void spFoldReset() {
  if (!spReuse()) return;
  (void)spSlotBase();
  SP_SLOT = -1;
  for (bool& c : SP_CHOSEN) c = false;
  SPARSE_SELECT_PASS = true;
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
  if (isPf) { if (blk) *blk = idx; return idx >= spSkipBEnv() && (idx < 56 || !(spWhereEnv() & 2)); }   // (slots 112+ are the MSA stacks' only with bit 2)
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
inline void resetJobPvHacc() { PV_TRUNK_REDONE = false;
  PV_HACC_OFF = false;
  PV_HACC_USED = false;
  SPARSE_PASS = false;
  SPARSE_CALLS = 0; SPARSE_LM64_CALLS = 0; SPARSE_LM64_QKVG_CALLS = 0; SPARSE_PLAIN_CALLS = 0; SPARSE_DENSE_CALLS = 0;
  V8T_MISS = false;
  void* vp = nullptr;
  CK(cudaGetSymbolAddress(&vp, LF_FL_PVOVF));
  PV_OVF_PTR = static_cast<unsigned*>(vp);
  const unsigned z = 0u;
  CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z));
  CK(cudaMemcpyToSymbol(LF_FL_DIFF_HACC8_OVF, &z, sizeof z));
  DIFF_HACC8_OVF_PTR = nullptr;
}
inline bool pvOverflowed() {
  if (V8T_MISS) {   // (PV8T V^T-only: a flash call did not take the V^T its producer wrote instead of V - the group runs again)
    V8T_MISS = false;
    return true;
  }
  if (!PV_HACC_USED || PV_HACC_OFF) return false;
  unsigned v = 0u;
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaMemcpyFromSymbol(&v, LF_FL_PVOVF, sizeof v));
  // (AF3_PV_FORCE_OVF=<count>: that many calls report a hit that was not one - the driver's second run, tested)
  static LF_TLS int force = getenv("AF3_PV_FORCE_OVF") ? atoi(getenv("AF3_PV_FORCE_OVF")) : 0;
  if (force > 0) { --force; v = 1u; }
  if (v) { const unsigned z = 0u; CK(cudaMemcpyToSymbol(LF_FL_PVOVF, &z, sizeof z)); }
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
struct PvHaccPlan {
  int mode = 0;        // 0=FP32 PV, 1=HACC+EF14, 2=HACC+EF16, 3=HACC+#192s/#195 (EF24)
  bool use4x3 = false; // true iff 4x3 runs (requires mode>=1)
  bool use195 = false; // true iff #195: (16P)[V/256 | 1/256], outScale=1.0, threshold=c+9.5 (vs c+5.5)
  int vScaleK = 0;     // 0=unscaled, >0 => V written as 2^-vScaleK (4 plain/EF14/EF16, 8 for #192s/#195 liftK=4)
  int liftK = 0;       // 0=unit P (ONES=1.0), 4=16P (ONES=1/16, or 1/256 under use195)
  bool use246 = false; // true iff #246 (native exp2, mode 2): P[V/256 | 1/16], outScale=16, threshold=+8.5 (AF3_FL_246=1)
  float vScale() const { return mode >= 1 && vScaleK > 0 ? ldexpf(1.f, -vScaleK) : 1.f; }
  float outScale() const {
    const int onesK = use195 ? (liftK + 4) : (use246 ? 4 : liftK);
    return mode >= 1 && vScaleK > onesK ? ldexpf(1.f, vScaleK - onesK) : 1.f;
  }
};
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
  const int last = (n - 1) % BK + 1, qt1 = (n + BQ - 1) / BQ;
  if (last <= 32 || last > 48 || (qt1 % 4) == 1 || !lfmath::allowApprox() || !approxExpAllowed()) return false;
  return pvHaccPlan(n, 4, 32, false, false).mode == 3;
}
// (claude #718, q704t / q705t / q707t) Off-grid 16-bit lengths with a short last key tile take the 4x3 form: 1..32 wide at 16 query
// tiles (961-992, the SPLIT 4x4 body) and 1..16 wide at 4k + 2 (1,089-1,104 and 1,345-1,360: the 4x4 split ends in two triples a
// head there, and the P8 pair items exist for LAST 64 / 32 only). GH200 16a2 R10 trunk, cuBLASLt 13.1.1, byte-identical: 968 -1.2%,
// 976 -0.8%, 992 -1.1%, 1,104 -1.2%, 1,360 -1.1%. Not wider: the other tile counts are level at a last tile of 16 (1,168 +0.1%,
// 1,232 +0.1%), and 33..48 loses (1,000 +0.9%, 1,008 +1.1%, 1,136 +0.4%, 1,200 +1.3%, 1,392 +0.9%). Level 2, mode 3 with
// approximate exps only (measured there). One predicate for the dispatch and for both producers' layouts: 4x3 reads neither the
// transposed bias (biasT16Takes) nor the packed Q (common.cuh q16PackedOn, never on at 16 query tiles). AF3_FL_SHORT16_4X3=0: 4x4
inline bool short16To4x3(int n) {
  static const bool on = !(getenv("AF3_FL_SHORT16_4X3") && !atoi(getenv("AF3_FL_SHORT16_4X3")));
  const int last = (n - 1) % BK + 1, qt1 = (n + BQ - 1) / BQ;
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

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  bool k8t = false, biasT = false;   // (biasT, #333: the bias is stored [h][key][query] - 4x4 PV8T kernels only)
  // (#1213, DANIAL + ChatGPT: packed into the 62B/126B alignment gap before mk8t; preserves every field offset & 1088/1152 size)
  uint8_t rotMode = 0;
  uint32_t invG = 0, invQ = 0, invF = 0, invS = 0, invH = 0, invRg = 0;
  int fullWaves = 0, tailG0 = 0;
  CUtensorMap mk8t;          // (K8T, #332) the producer's e4m3 K blocks [rg][h][t][4 rows][64 keys][32 B]: box {32, 256, 1}, 32B swizzle
  CUtensorMap mv8t;          // (PV8T, #323) toutGin's e4m3 V^T tiles [row][tile * 128 + h * 32 + d][64 keys, permuted]: box {64, 32, 1}, 64B swizzle
  bool pv8t = false;
  uint8_t qHint = 0;         // (fable #664c: packed dense Q only - 1 = Q requests carry L2 evict_first, 2 = + bias requests evict_last)
  uint8_t qOrd = 0;          // (fable #670: packed dense Q only - 1 = head-major item order in streamRows8_4x4K)
  uint8_t bHint = 0;         // (fable #673: streamRows16_4x4K / 4x3K / streamRows8_4x4K - 1 = bias requests carry L2 evict_last)
  int qHp = 0;               // (fable #664b: packed dense Q - a head's rows start qHp rows after the previous head's; 0: interleaved)
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale, outSc;
  float vsub = 0.f;          // (the producer's V shift, subtracted by PVAcc::packOut: O x inv - vsub)
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
  bool qPre = false;         // (QH: the queries arrive scaled)
  bool use195 = false;       // (ChatGPT #195 + #230b i1: ONES=1/256, outSc=1.0, threshold=c+9.5)
  bool use246 = false;       // (#246, the native-exp2 half-accumulator kernels: ONES=1/16, V/256, outSc=16, threshold=+8.5; after use195, whose offset stays C116's)
  // (ChatGPT #225c/e / Gemini #225d: byte-exact round-major tail balancing for mixed-size 4x3/4x4 items; tailP=INT_MAX disables)
  int tailP = 0x7fffffff;
  int tailE = 0, tailHA = 0, tailHB = 0, tailTotS = 0;
  int kvf = 0;               // (KV-first: the next item's first kvf stages are issued before the wait for the query slot; AF3_KVF.
                             //  Last field: every older field keeps its offset)
  bool blk32k = false;       // (Gemini C130 Blk32K: p.mk8 is contiguous 32 KiB [rg4*4+h][8*T][64][32] SW64)
  bool kv8p = false;         // (Gemini/ChatGPT #332 KV8P: p.mk8t is packed 16 KiB SW_NONE [4h][RT][8192 K8 SW32 + 8192 V8T SW64])
  int kv8pAtRg = 0;          // (global 4-row group offset at >> 2 for sliced attention)
  unsigned* pvOvf = nullptr; // (#356: canonical device address of LF_FL_PVOVF; fits in trailing 28B padding)
  float pv8Th = 4.5f;        // (claude: the PV8 steps' refresh offset, c + pv8Th + 1; 2.5 in the confidence head's last block, CONF_LAST_BLOCK)
  bool out8 = false;         // (#438B: write gathered directly as e4m3 [rows][n][128], 16B private LDSM order)
  uint8_t mProd = 0;         // (#723: streamRows16_4x4K, tail 33..48: bias / KV / Q from three producer warps, see flMultiProd48; in the tail
                             //  padding: every older field keeps its offset)
  bool q8_16 = false;        // (#1122 BIO-RAT Q8E4: 16a2 pre-scaled Q stored in E4M3, decoded to FP16 in SMEM before every product)
  int nk = 0;                // (#1223b: merged key tile count on TRUNK_COARSE passes; 0 = stock (n + BK - 1) / BK)
};
static_assert(sizeof(CUtensorMap) == 128 &&
              ((alignof(CUtensorMap) == 64 && sizeof(Params) == 1088) ||
               (alignof(CUtensorMap) == 128 && sizeof(Params) == 1152)),
              "fl90::Params size");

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
#if LF_FL90
FL90_DEVI int tailBalItem(const Params& p, int k, int c, int G, int qtp, int nFull) {
  const int j = k - p.tailP, x = j * G + c;
  const int u = j * p.tailE + min(c, p.tailE), v = x - u;
  const int D = min(u, p.tailHA) + min(v, p.tailHB);
  const int nShort = qtp - nFull;
  if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB))
    return p.tailP * G + D + nShort * (D / nFull);
  const int rr = D + p.tailTotS - 1 - x;
  return p.tailP * G + nFull + rr + nFull * (rr / nShort);
}
FL90_DEVI bool split16Item(const Params& p, int k, int c, int G, int heads, int& q0, int& row0, int& h, bool& isPair) {
  int grp, qStart;
  if (k < p.tailP || (k == p.tailP && c < p.tailE)) {
    const int i = k * G + c;
    if (i < p.tailHA) { grp = i >> 2; qStart = (i & 3) * 4; }
    else { grp = p.tailHB + (i - p.tailHA); qStart = 0; }
    isPair = false;
  } else if (k <= p.tailP + 1 && c >= p.tailE) {
    const int t = p.tailTotS * (k - p.tailP) + (c - p.tailE);
    grp = p.tailHB + (t >> 2);
    qStart = 4 + 3 * (t & 3);
    isPair = true;
  } else {
    return false;
  }
  const int rg = (heads == 4) ? (grp >> 2) : (int)__umulhi((uint32_t)grp + 1u, p.invH);
  h = grp - rg * heads;
  row0 = rg * 4;
  q0 = qStart * BQ;
  return true;
}
FL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
FL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
FL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
FL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
// (fable #664c: a request with an L2 eviction policy from createpolicy; hint == false is tma3)
FL90_DEVI void tma3H(bool hint, uint64_t pol, uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  if (hint) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  } else {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  }
}
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
FL90_DEVI void loadKv4(uint32_t dst, const Params& p, uint64_t* bar, int h, int t, int row0) {
  if (p.blk32k)
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                 :: "r"(dst), "l"(&p.mk8), "r"(su(bar)), "r"(0), "r"(0), "r"(t * 8), "r"(row0 + h) : "memory");
  else
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                 :: "r"(dst), "l"(&p.mk8), "r"(su(bar)), "r"(h * 32), "r"(t * BK), "r"(1), "r"(row0) : "memory");
}
FL90_DEVI void tma3Mcast(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "h"(mask) : "memory");
}
FL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> FL90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> FL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptors: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart); the same
// tile read N-major (the transposed B: its 8-key groups 512 B apart along K); and 128-byte rows under the 128B swizzle
FL90_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
// ...and of 32 bytes (a 16-wide head's), the 32B swizzle
FL90_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
FL90_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// S[64 x 64, f16] += A[64 x 32 e4m3, registers] B[32 x 64 e4m3, K-major rows of 32 bytes] (K8)
FL90_DEVI void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// A short final tile still consumes one whole TMA stage, but only the first 16 keys enter the softmax.
FL90_DEVI void mmaS8Tail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8Half(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSHalf(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8_48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSTail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, K-major]
FL90_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// SS (shared-A, shared-B) variants for streamRows16_4x2K (keeps Q in SMEM to fit 2 accumulators in 112 regs):
FL90_DEVI void mmaS_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaSHalf_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaSTail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "l"(a), "l"(b));
}
// E4M3 SS variants for streamRows8_4x2K (Q & K 32B-swizzled in SMEM, single k32 WGMMA):
FL90_DEVI void mmaS8_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8_48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Half_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Tail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "l"(a), "l"(b));
}
// O[64 x 32, f32] += P[64 x 16 f16, registers] V[16 x 32 f16, N-major: the transposed B]
FL90_DEVI void mmaO(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// P [V | 1] accumulates D value columns and 8 copies of the row sum in one WGMMA (H100A 731f257 / 162802f, generalized to all D).
FL90_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOLH(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void fenceH8(uint32_t (&d)[8]) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]));
}
FL90_DEVI void fenceH2(uint32_t (&d)[2]) { asm volatile("" : "+r"(d[0]), "+r"(d[1])); }
// bits 15 and 31 set where a packed pair's half is not finite: a half is inf or NaN when its five exponent bits are
// all set - + 0x0400 then carries into its sign bit, and the low half's carry stops at bit 15, which the mask cleared
FL90_DEVI uint32_t expCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
// (#1122 BIO-RAT PR #468: direct-register unpack of 16x32 E4M3 ldsm4x -> 2x4 FP16 HGMMA_RS A-fragments, +0 B SMEM)
FL90_DEVI void unpackQ8Reg(const uint32_t (&q8)[4], uint32_t (&qReg)[2][4], int g, int tig) {
  const int srcLo = (g << 2) | (tig >> 1), srcHi = srcLo | 2;
  const bool hi16 = (tig & 1) != 0;
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) {
    const uint32_t w0 = __shfl_sync(~0u, q8[2 * kq],     srcLo);
    const uint32_t w1 = __shfl_sync(~0u, q8[2 * kq + 1], srcLo);
    const uint32_t w2 = __shfl_sync(~0u, q8[2 * kq],     srcHi);
    const uint32_t w3 = __shfl_sync(~0u, q8[2 * kq + 1], srcHi);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][0]) : "h"((uint16_t)(hi16 ? (w0 >> 16) : (w0 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][1]) : "h"((uint16_t)(hi16 ? (w1 >> 16) : (w1 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][2]) : "h"((uint16_t)(hi16 ? (w2 >> 16) : (w2 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][3]) : "h"((uint16_t)(hi16 ? (w3 >> 16) : (w3 & 0xffffu))));
  }
}
template <bool HACC> struct PVAcc;
template <> struct PVAcc<false> {
  float o[16] = {}, l[4] = {};
  FL90_DEVI bool overflowed(int) const { return false; }
  FL90_DEVI uint32_t sideSum(const uint32_t*, int) const { return 0u; }
  FL90_DEVI void fence() { fenceF(o); fenceF(l); }
  FL90_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
    l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL(l, o, a, b); }
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / (side ? l[2] : l[0]); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv, float c = 0.f) const {
    const int pos = 4 * et + 2 * side;
    return asU32(__floats2half2_rn(o[pos] * iv - c, o[pos + 1] * iv - c));
  }
};
template <> struct PVAcc<true> {
  uint32_t o[8] = {}, l[2] = {};
  // not finite, any of a side's ten halves (LF_FL_PVOVF): a half is inf or NaN when its five exponent bits are all set -
  // + 0x0400 then carries into its sign bit, and the low half's carry stops at bit 15, which the mask cleared
  FL90_DEVI bool overflowed(int side) const {
    uint32_t m = (l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
    for (int et = 0; et < 4; ++et) { m |= (o[2 * et + side] & 0x7c007c00u) + 0x04000400u; }
    return (m & 0x80008000u) != 0u;
  }
  // a side's four output words (packOut's) and its '|1' sum, added (LF_FL_PVOVF)
  FL90_DEVI uint32_t sideSum(const uint32_t* r, int side) const {
    return asU32(__hadd2(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), __hadd2(asH2(r[2]), asH2(r[3]))), asH2(l[side])));
  }
  FL90_DEVI void fence() { fenceH8(o); fenceH2(l); }
  FL90_DEVI void scale(float c0, float c1) {
    const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {   // (the factors already in half, a row each)
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOLH(l, o, a, b); }
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv, float c = 0.f) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv - c, fv.y * iv - c));
  }
};
// O[64 x 64, f32] += P[64 x 16 f16, registers] V[16 x 64 f16, N-major] (a 64-wide head: chai-1's)
FL90_DEVI void mmaO64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL64(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
               "{%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 16, f32] += P[64 x 16 f16, registers] V[16 x 16 f16, N-major] (a 16-wide head)
// O[64 x 48, f32] += P[64 x 16 f16, registers] V[16 x 48 f16 under SW128]: the n32 and the n16 product in one instruction
// (d0 = columns 0..31, d1 = columns 32..47, the same registers the two instructions wrote).
FL90_DEVI void mmaO48(float (&d0)[16], float* d1, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
               "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
               : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]),
                 "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]),
                 "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO16(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL16(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// l[64 x 8, f32] += P[64 x 16] 1[16 x 8]
FL90_DEVI void mmaL(float (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void ldsm4xT(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// FA4-style pure-FP16x2 (HFMA2+ALU) exp2(x) for offloading saturated XU pipe (MUFU.EX2.F16) onto idle HFMA2+ALU pipes.
// Domain [-inf, +15.0]: clamps <=-26 -> n=-26 -> exact +0.0 for -inf & x<=-25.
// Magic 1566.0f (0x661e, ChatGPT) has +30 built into the low mantissa bits for the two-normal-factor subnormal split
// (floor((n+30)/2), floor((n+31)/2)); first scale uses exact ALU IADD3 (p + e1 - 0x3C003C00), degree-3 Taylor on [-0.5, 0.5]:
// max 1 ULP vs MUFU.EX2.F16 across all [-inf,+8], subnormal maxAbsErr 5.54e-8 (< hw 5.95e-8).
FL90_DEVI uint32_t ex2h2Fma(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t zu = asU32(z);
  const uint32_t e1 = (zu << 9) & 0x7C007C00u;
  const uint32_t e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.05550411f), __float2half2_rn(0.24022651f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + e1 - 0x3C003C00u;
  return asU32(__hmul2(asH2(r1), asH2(e2)));
}
// Single-factor pure-FP16x2 exp2(x) for common-shifted stepPipe (peaks stored as max - 6.0, so d = S - peaks <= +14.0):
// drops subnormal e2+HMUL2 split via magic=1039.0 (1024+15, 0x640F), clamp -15.0 (orig -21.0 -> exact +0.0), Chebyshev deg-2
// with exact p(0)=1 (0x3C00): normal-range [-14,+14] max rel err 0.00285 (2.92 x 2^-10), tail max abs err / 64 = 2^-21 (4.77e-7).
FL90_DEVI uint32_t ex2h2Fast(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  // Fable NOAND identity: z in [1024, 1055] has constant high exponent 25 (0x6400>>10), so (z<<10) - (25<<20) == (z<<10)&0x7C007C00.
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 3: single-factor form (peaks stored as max - 6, clamp -15) with fitted deg-3 polynomial in f16
// (0x2b0b, 0x33c1, 0x398c): max 0.79 ULP / 5.6e-4 rel on [-14, 14].
FL90_DEVI uint32_t ex2h2Fast3(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Fable EXP_FMA = 5: NO peak shift (peaks, threshold=8, and the 12 SFU lanes stay bit-identical to EXP_FMA=0).
// Clamp -22 (ChatGPT): masked -inf gives exact +0; magic 1046 = 1024 + 22 scales to p * 2^(n+7) (normal for n>=-20),
// then one HMUL2 by 2^-7 rounds subnormals in hardware: max 0.82 ULP on [-20, 8], exact rounding on 96.7% of f16 inputs.
FL90_DEVI uint32_t ex2h2Mid(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
// 8-instruction minimax degree-2 quadratic on [-0.5, 0.5] (no HMUL2, no peak shift, clamp -15 -> exact +0 on -inf,
// p(0)=1 exact, max rel err 0.24% on [-13.5, 8], zero negative/non-finite outputs on all fp16 inputs <= 8):
FL90_DEVI uint32_t ex2h2Quad8(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI constexpr bool useExpFma() {
  if constexpr (EXP_FMA == 0) return false;
  if constexpr (EXP_FMA == 6) return J == ((KK & 1) ? 2 : 1); // ChatGPT/Fable alternating off-diagonal quadrants (4/16 = 25%)
  if constexpr (EXP_FMA == 14) return (KK & 1) ? (J == 1 || J == 2) : (J == ((KK & 2) ? 2 : 1)); // 6/16 = 37.5% (3/side)
  if constexpr (EXP_FMA == 16) return J == 1 || J == 2; // 8/16 = 50% (4/side)
  return J == 3;  // 4/16 (25%) XU->FMA offload
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI uint32_t evalExpH2(uint32_t d) {
  if constexpr (!useExpFma<EXP_FMA, KK, J>()) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else if constexpr (EXP_FMA == 3) return ex2h2Fast3(d);
  else if constexpr (EXP_FMA == 5 || EXP_FMA == 6) return ex2h2Mid(d);
  else if constexpr (EXP_FMA == 14 || EXP_FMA == 16) return ex2h2Quad8(d);
  else return ex2h2Fast(d);
}
// #192s/#230b k=4 folded exp2 (strictly behind --approx): 2 SASS instructions total (HFMA2.RELU + SHF.L.U32, zero HSUB2, zero MUFU).
// Computes 16 * 2^(S - (c + 1)) directly from raw score pair S and exact b = fma.rn.f16x2(-c, 2^-18, 1152*2^-24) (0x0480, c = ceil(max)).
// Fable S1: explicit shf.l.clamp.b32 routes all 16 shifts to Unit L (SHF.L.U32.HI) instead of ptxas emitting 12 IMAD.SHL on Unit M
// (100% bit-identical to r << 4; -20.6/-15.5/-22.3 ms on 1000/1200/1400 GH200 #2).
// (#745/#1161 P8, compile-time literal variant): P6=true uses FP16 arithmetic rounded to 2 mantissa bits (P8: 0x0004, << 8)
// on 16-bit --approx=2 (AF3_P8_16=0 or AF3_P6_16=0 restores P4); P6=false is exact P4 (6 mantissa bits) everywhere else.
template <bool P6 = false>
FL90_DEVI uint32_t ex2h2Fold192sP8(uint32_t s, uint32_t b) {
  uint32_t r, q;
  if constexpr (P6) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00040004u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 8;" : "=r"(q) : "r"(r));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  }
  return q;
}
template <bool P6 = false>
FL90_DEVI uint32_t ex2h2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  if constexpr (P6) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00020002u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 9;" : "=r"(q) : "r"(r));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
    asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  }
  return q;
}
// Fable / ChatGPT #230 (integer peak): x is the row's INTEGER peak c = ceil(row maximum), and the addend is 1216 - 64 = 0x0480, so the
// fold sits one unit above c (1..2 above the true maximum: fewer rescales) and b = (1152 - 64 c) x 2^-24 is exact for every |c| <= 1025
// (a multiple of 64; the old 0x04be on a raw peak rounded). For P8 (#1161), b = (48 or 72 - 4 c) x 2^-24 is exact for all |c| <= 1025.
template <bool P6 = false>
FL90_DEVI uint32_t foldB192s(uint32_t x, bool p6D4 = false) {
  uint32_t b;
  if constexpr (P6) {
    const uint32_t add = p6D4 ? 0x00180018u : 0x00240024u;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80028002u), "r"(add));
  } else
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x04800480u));
  return b;
}
// ChatGPT #279: 4-op two-phase piecewise-linear exp2 for FP32-accum flash90K / streamRows16_D16_4x2K (0.655 pp interior TV).
// Intercept 0x0500 gives b = (1280 - 64*c) * 2^-24 exact for |c| <= 1025; for d <= 9.5, r <= 1888 (0x760), p <= 0x7600, q <= 0x7800 (no carry).
// First FMA is non-FTZ; final FMA is FTZ so masked -inf (r=0, p=0, q=0x0200 subnormal) flushes both contributions to exact 0.0.
FL90_DEVI uint32_t foldB279(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x05000500u));
  return b;
}
FL90_DEVI uint32_t ex2h2Fold279(uint32_t s, uint32_t b) {
  uint32_t r, p, q, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(p) : "r"(r));
  q = p + 0x02000200u;
  asm("fma.rn.ftz.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(q), "r"(0x39a839a8u), "r"(p));
  return out;
}
// ONE_FENCE (Fable F1, the 16-bit stream kernels): all 16 exps first, then ONE wgmma fence and the step's 4 PV wgmmas, instead of
// a fence + wgmma after each quartet. Same instructions otherwise and the same math: byte-identical. Three fewer WARPGROUP.ARRIVE
// a softmax step (140 -> 56 in streamRows16_4x4K), HGMMA / DEPBAR unchanged. GH200 warm trunk, --approx 16b: 1400 -0.28%,
// 1000 -0.56%, 600 -0.15%. The 8-bit kernels were neutral (left as they were), and the same change LOSES with the native exps
// (plain 1400 16b +0.38%, 1000 +0.78%): their longer exps want the per-quartet overlap.
template <bool IS_FIRST, int N, bool ONE_FENCE = false, bool P6 = false, bool HRANGE = false>
FL90_DEVI void softmaxPV192s(int s, uint32_t (&S)[16], PVAcc<true>& acc,
                             __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                             uint32_t startBaseS, uint32_t startStepS, float thOff = 4.5f, bool p6D4 = false) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    // Integer peak (Fable, with ChatGPT's #230b scale and low guard). The folded peak is c = ceil(the row's running maximum), with the
    // fold one unit above it (foldB192s). Then:
    //   - the threshold is c + thOff + 1, exact in half (|c| <= 1024, rejected above 1000), and c_old is the threshold minus that
    //     constant: no raw peak is carried ('peaks' is written for the callers only and is dead);
    //   - a logit is at most thOff above the fold, as before (the bound on l and O in the header is unchanged), and the next
    //     rescale needs a jump of thOff + 1 .. thOff + 2 over the maximum, not thOff;
    //   - the rescale factor 2^(c_old - c_new) is an exact power of two, made by the fold's own trick in four packed
    //     instructions: no conversions, no MUFU.EX2;
    //   - a row with no finite logit yet keeps threshold -inf (its first finite logit comes through here) and needs no select: it
    //     counts as -1025 in the fold and in the difference, its P are relu(-inf) = 0.
    // The path is 48 instructions where it was 71 (4x4 LAST64 EF24); the dispatched RH=true 16b 4x4 LAST64 EF24 kernel no longer spills (0 LDL/0 STL, STACK:0; RH=false 32->8).
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }   // the row's running maximum
    const float2 nf = __half22float2(both);
    // Rejected (the second run) on the running maximum BEFORE the ceil: NaN, above 1000 (c + thOff + 1 must stay exact), and
    // finite below -1024 (under the clamp a finite row would underflow unevenly with nothing going inf: ChatGPT's witness).
    if constexpr (HRANGE) {
      // The same reject on both halves at once: in half, x in [-1024, 1000] <=> |x + 12| <= 1012 (x + 12 is exact or rounds
      // monotonically past the representable bounds -1012 / 1012), NaN fails the unordered compare, -inf is let through.
      const uint32_t outR = __hgtu2_mask(__habs2(__hadd2(both, __float2half2_rn(12.f))), __float2half2_rn(1012.f));
      ovfBad |= outR & ~__heq2_mask(both, __float2half2_rn(-INFINITY)) & 0x80008000u;
    } else {
      if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
      if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
    }
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      // d = c_new - c_old >= 0, an integer. Codes 64 x max(0, 25 - d) -> shifted: 2^(10 - d) -> times 2^-10: 2^-d, subnormal
      // results rounded by the multiply, 0 from d = 25 (non-FTZ half arithmetic throughout). Empty to empty is d = 0 (1 x zeros).
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
    }
    threshold = __hadd2(cNew, kOff);
    bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), p6D4);
    peaks = cNew;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  const uint32_t start = startBaseS + (uint32_t)s * startStepS;
  acc.fence();
  auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
    constexpr int kk = decltype(kkTag)::value;
    S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
    S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
    S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
    S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
    asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    if constexpr (!ONE_FENCE) {
      wgFence();
      const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
      acc.mma(S + 4 * kk, vd);
    }
  };
  doKk(std::integral_constant<int, 0>{});
  if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
  if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
  if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
  if constexpr (ONE_FENCE) {
    wgFence();
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
      acc.mma(S + 4 * kk, vd);
    }
  }
  wgCommit();
}
// (claude, PV8: AF3_PV8=1, 8-bit --approx; the 4x4 8-bit stream kernels, and with AF3_PV8=2 also streamRows8_4x2K) P x V in e4m3: m64n40k32 e4m3 wgmmas with f16
// accumulators, half as many PV wgmmas. P is made directly as its e4m3 CODE by one HFMA2.RELU a pair: code = round(8 (d + 4) + 56)
// for P = 2^(d + 4), d = s - c - 1 (the #192s Schraudolph form with a 3-bit mantissa; c = the integer peak), threshold c + 5.5
// (the non-#195 offset 4.5, so d <= 4.5 and the code <= 124 < 126 = 448), normal down to d = -10. V is converted per KV tile by
// its own warpgroup (ldmatrix.trans of the f16 V/256 stage, x16 -> e4m3(V/16)), into a K-major 64B-swizzled [40][64] e4m3 tile
// whose rows 32..39 hold the '|1' column (2^-4): O = sum 2^d V, l = sum 2^d, output scale 1 (= #195's). The keys inside each
// 16 are permuted (0 1 8 9 2 3 10 11 ..) so the f16 score layout packs into the k32 A fragment with one PRMT per four.
template <bool PV8_E5 = false>
FL90_DEVI uint32_t foldBpv8(uint32_t c, float thOff) {   // (#1103d PV8_E5: e5m2 A=32 (32 - 4c) x 2^-24 at thOff=12.5; e4m3: (64/80 - 8c) x 2^-24)
  uint32_t b;
  if constexpr (PV8_E5) {
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80048004u), "r"(0x00200020u));
  } else {
    const uint32_t add = (thOff > 4.5f) ? 0x00400040u : 0x00500050u;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(add));
  }
  return b;
}
template <bool PV8_E5 = false>
FL90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  uint32_t r;
  if constexpr (PV8_E5) {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00040004u), "r"(b));
  } else {
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b));
  }
  return r;
}
FL90_DEVI uint32_t prmt6420(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x6240;" : "=r"(r) : "r"(a), "r"(b));   // (#411: keys 2t, 2t + 8, 2t + 1, 2t + 9 - the V^T packers' order; the name kept)
  return r;
}
template <bool PV8_E5 = false>
FL90_DEVI void mmaOLH8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  if constexpr (PV8_E5) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e5m2.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
}
template <bool IS_FIRST, int N, bool PV8_E5 = false>
FL90_DEVI void softmaxPV8(uint32_t (&S)[16], PVAcc<true>& acc, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, uint32_t v8,
                          uint64_t v8Hi = ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62), float thOff = 4.5f) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
    }
    threshold = __hadd2(cNew, kOff);
    bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
  {   // (ChatGPT: pack BEFORE the wgmma fence, into S itself, so the A words live where the f16 path's do until the wait)
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
    w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
    w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  fenceR(S);
  wgFence();
  mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8Hi);
  if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8Hi);
  wgCommit();
}
// H100A 87f3d05 / neon 777ba7d: one warp computes 16 rows of P [V | 1] for the 1..16-live-query tail tile, keeping mmaOL FP32 order.
template <int N>
FL90_DEVI void warpPV16(float* o, float* l, const uint32_t* p, uint32_t vS, int lane) {
  auto mma = [](float* c, const uint32_t* q, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
  };
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t v[4];
      const int row = lane % 16, col = 2 * j + lane / 16;
      const uint32_t addr = vS + kk * 1024 + row * 64 + 16 * (col ^ ((row >> 1) & 3));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
      mma(o + 8 * j, p + 4 * kk, v[0], v[1]);
      mma(o + 8 * j + 4, p + 4 * kk, v[2], v[3]);
    }
    mma(l, p + 4 * kk, 0x3c003c00, 0x3c003c00);
  }
}

// Shared bias-only Hopper block-sparse tile selector body (per-QT adaptive smooth b_lse + per-row tile rescue, tiles in [4, 32], N <= 2048).
// Shared buffer layout at spBufDev() (1,048,640 B = (16 + 512 * 16 * 32) * 4 B):
//   buf[0..15]         : header {spMode (1=per-head qtMaskG, 2=per-rg4 itemMask, 9=all-ones), spDiag, tiles, heads, headDenseMask(reserved, 0 at alloc), ...}
//   mode 1 (per-head)  : buf + 16 holds qtMaskG[h * 32 + qt] (H <= 16 -> 512 u32); tail past buf + 16 + 16 * 32 free for per-head stats
//   mode 2 (per-rg4)   : buf + 16 holds itemMask[(g * heads + h) * 32 + qt] (g = row0 >> 2, rg4 <= 512, H <= 16, qt < 32);
//                        this selector NEVER writes past buf + 16 + 16 * 32 and never overwrites buf[4].
// NOTE (cross-CTA ordering & persistent spBuf): streamRows_spSelK launches `heads * tiles` independent CTAs (e.g. 13..22
// CTAs/head at L=800..1,400); PDL_WAIT does NOT order sibling CTAs and spBuf persists across consecutive calls / graph
// replays without implicit clearing. Any per-head dense-bypass bit in buf[4] (headDenseMask) or tail stats MUST either be
// computed per-CTA from already-complete Q/K/bias inputs OR written by a stream-ordered predecessor kernel before
// streamRows_spSelK launches (never cross-CTA published by one selector CTA and consumed by another).
// spMode == 9 runs the full selector pass and writes fullM to qtMaskG (all-ones bit-exact & structural-overhead control).
template <bool BT>
FL90_DEVI void spSelBody(const Params& p, half* lmBiasOut, int bStride, int lmAlphaPct) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = reinterpret_cast<uint32_t*>(p.out);
  uint32_t* qtMaskG = buf + 16;
  const int spMode = p.tailE, spK = p.tailHA, spDiag = p.tailHB;
  const bool softOnly = (spMode == 2 && p.qBias != nullptr && lmBiasOut == nullptr && lmAlphaPct == -2);
  const float spTau = p.pv8Th, rowTileFrac = p.scale;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar  = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse     = reinterpret_cast<float*>(smem + 65536 + 64);      // [32] tile-level true-mass log2 LSE
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 256);  // [0]=badFlag, [1]=baseMask, [2]=rescueMask
  constexpr int rowPitch = 33;                                         // pad stride 32 -> 33 for bank-conflict-free reads (512 + 64*33*4 = 8960 <= 9216)
  float* sRowLse  = reinterpret_cast<float*>(smem + 65536 + 512);     // [64][33] per-query-row tile log2 LSE
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u, localBad = 0u, localMixed = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BT) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else              { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if (p.qBias != nullptr) {     // (#1247)
        half* smp = reinterpret_cast<half*>(const_cast<float*>(p.qBias));
        for (int q = 0; q < 4; q += 2) {
          const int ql = (q * 16 + 8 < qcnt) ? q * 16 + 8 : qcnt - 1;
          for (int e = 0; e < 2; ++e) {
            const int kl = lane * 2 + e;
            if (kl >= kcnt) break;
            half v;
            if constexpr (BT) v = *reinterpret_cast<const half*>(tPtr + kl * 128 + ((((ql >> 3) ^ (kl & 7)) << 4) + ((ql & 7) << 1)));
            else              v = *reinterpret_cast<const half*>(tPtr + ql * 128 + ((((kl >> 3) ^ (ql & 7)) << 4) + ((kl & 7) << 1)));
            smp[((size_t)((h * 32 + qt) * 4 + q)) * 2048u + (size_t)(kt * 64 + kl)] = v;
          }
        }
      }
      if (softOnly) {
        // Exact bitwise FP16 NaN/+Inf check across all live cells (keeps -Inf 0xfc00 valid; ignores padding for both BT layouts).
        auto isBadH = [](uint16_t u) -> uint32_t { return ((u & 0x7fffu) > 0x7c00u) | (u == 0x7c00u); };
        auto checkU4 = [&](uint4 v) -> uint32_t {
          return isBadH((uint16_t)(v.x & 0xffffu)) | isBadH((uint16_t)(v.x >> 16)) |
                 isBadH((uint16_t)(v.y & 0xffffu)) | isBadH((uint16_t)(v.y >> 16)) |
                 isBadH((uint16_t)(v.z & 0xffffu)) | isBadH((uint16_t)(v.z >> 16)) |
                 isBadH((uint16_t)(v.w & 0xffffu)) | isBadH((uint16_t)(v.w >> 16));
        };
        const int nRows = BT ? kcnt : qcnt;
        const int nCols = BT ? qcnt : kcnt;
        uint32_t b = 0u;
        if (nCols == 64) {
          // 128B swizzle is a bijection within each 64-half SMEM row, so all nRows*8 uint4s are valid live cells.
          const uint4* p4 = reinterpret_cast<const uint4*>(tPtr);
          const int tot4 = nRows * 8;
          for (int idx = lane; idx < tot4; idx += 32) b |= checkU4(p4[idx]);
        } else {
          const int tig = lane & 3;
          for (int r0 = 0; r0 < nRows; r0 += 8) {
            const int r = r0 + (lane >> 2);
            if (r < nRows) {
              for (int sub = 0; sub < 2; ++sub) {
                const int colBlk = tig * 2 + sub;
                const int col0 = colBlk * 8;
                if (col0 >= nCols) continue;
                const uint4 v = *reinterpret_cast<const uint4*>(tPtr + r * 128 + ((colBlk ^ (r & 7)) << 4));
                if (col0 + 8 <= nCols) {
                  b |= checkU4(v);
                } else {
                  const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&v);
                  const int rem = nCols - col0;
                  for (int e = 0; e < rem; ++e) b |= isBadH(h16[e]);
                }
              }
            }
          }
        }
        if (b) localBad = 1u;
      } else if constexpr (!BT) {
        // 4 lanes per query row (tig = lane & 3), all 32 lanes stay converged across warp shuffles.
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          float sFin = 0.f;
          int hasFin = 0, cFin = 0, subBad = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; subBad = 1; }
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; sFin += v; ++cFin; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; subBad = 1; }
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; sFin += v; ++cFin; }
              }
            }
          }
          const float rmxSub = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          const int hasFinSub = hasFin | __shfl_xor_sync(~0u, hasFin, 1);
          const float sFinSub = sFin + __shfl_xor_sync(~0u, sFin, 1);
          const int cFinSub = cFin + __shfl_xor_sync(~0u, cFin, 1);
          const int subBadSub = subBad | __shfl_xor_sync(~0u, subBad, 1);
          float esumSub = 0.f;
          if (qValid && hasFinSub) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esumSub += exp2f(v - rmxSub);
              }
            }
          }
          esumSub += __shfl_xor_sync(~0u, esumSub, 1);
          if (lmBiasOut != nullptr && qValid && ((tig & 1) == 0)) {
            const int subIdx = kt * 2 + (tig >> 1);
            const int subCnt = (subIdx * 32 + 32 <= n) ? 32 : max(0, n - subIdx * 32);
            half bh;
            if (subCnt <= 0 || (!subBadSub && (!hasFinSub || cFinSub == 0 || esumSub <= 0.f))) {
              bh = __ushort_as_half(0xfc00u);
            } else if (subBadSub) {
              bh = __ushort_as_half(0x7e00u);
            } else {
              if (cFinSub < subCnt) localMixed |= (1u << kt);
              const float bLse = rmxSub + log2f(esumSub);
              const float bMean = sFinSub / (float)cFinSub + log2f((float)subCnt);
              const float alpha = (float)lmAlphaPct * 0.01f;
              bh = __float2half_rn(alpha * bLse + (1.f - alpha) * bMean);
            }
            lmBiasOut[((size_t)h * (size_t)n + (size_t)(qt * 64 + q_loc)) * 64u + (size_t)subIdx] = bh;
          }
          const float rmxFull = fmaxf(rmxSub, __shfl_xor_sync(~0u, rmxSub, 2));
          const int hasFinFull = hasFinSub | __shfl_xor_sync(~0u, hasFinSub, 2);
          const float eScaled = (hasFinSub && esumSub > 0.f) ? (esumSub * exp2f(rmxSub - rmxFull)) : 0.f;
          const float esumFull = eScaled + __shfl_xor_sync(~0u, eScaled, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFinFull && esumFull > 0.f) ? (rmxFull + log2f(esumFull)) : -1e30f;
          }
        }
      } else {
        // BT == true: SMEM row is key k_loc, SMEM col is query q_loc.
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx0 = -1e30f, rmx1 = -1e30f, sFin0 = 0.f, sFin1 = 0.f;
          int hasFin0 = 0, hasFin1 = 0, cFin0 = 0, cFin1 = 0, bad0 = 0, bad1 = 0;
          const int kMid = (kcnt < 32) ? kcnt : 32;
          for (int k_loc = 0; k_loc < kMid; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; bad0 = 1; }
            else if (!isinf(v)) { rmx0 = fmaxf(rmx0, v); hasFin0 = 1; sFin0 += v; ++cFin0; }
          }
          for (int k_loc = 32; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) { localBad = 1u; bad1 = 1; }
            else if (!isinf(v)) { rmx1 = fmaxf(rmx1, v); hasFin1 = 1; sFin1 += v; ++cFin1; }
          }
          float esum0 = 0.f, esum1 = 0.f;
          if (hasFin0) {
            for (int k_loc = 0; k_loc < kMid; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum0 += exp2f(v - rmx0);
            }
          }
          if (hasFin1) {
            for (int k_loc = 32; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum1 += exp2f(v - rmx1);
            }
          }
          if (lmBiasOut != nullptr) {
            const float alpha = (float)lmAlphaPct * 0.01f;
            auto wrSub = [&](int subIdx, int subCnt, int bad, int hf, int cf, float rmxS, float sFS, float eS) {
              half bh;
              if (subCnt <= 0 || (!bad && (!hf || cf == 0 || eS <= 0.f))) bh = __ushort_as_half(0xfc00u);
              else if (bad) bh = __ushort_as_half(0x7e00u);
              else {
                if (cf < subCnt) localMixed |= (1u << kt);
                const float bLse = rmxS + log2f(eS);
                const float bMean = sFS / (float)cf + log2f((float)subCnt);
                bh = __float2half_rn(alpha * bLse + (1.f - alpha) * bMean);
              }
              lmBiasOut[((size_t)h * 64u + (size_t)subIdx) * (size_t)bStride + (size_t)(qt * 64 + q_loc)] = bh;
            };
            wrSub(kt * 2,     kMid,            bad0, hasFin0, cFin0, rmx0, sFin0, esum0);
            wrSub(kt * 2 + 1, kcnt - kMid,     bad1, hasFin1, cFin1, rmx1, sFin1, esum1);
          }
          const int hasFin = hasFin0 | hasFin1;
          const float rmx = fmaxf(rmx0, rmx1);
          const float esum = (hasFin0 ? esum0 * exp2f(rmx0 - rmx) : 0.f) + (hasFin1 ? esum1 * exp2f(rmx1 - rmx) : 0.f);
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (lmBiasOut != nullptr && 2 * tiles < 64) {
    const int nPadS = 64 - 2 * tiles;
    const int totPad = qcnt * nPadS;
    for (int idx = tid; idx < totPad; idx += 640) {
      const int ql = idx / nPadS;
      const int s = 2 * tiles + (idx - ql * nPadS);
      if constexpr (!BT) {
        lmBiasOut[((size_t)h * (size_t)n + (size_t)(qt * 64 + ql)) * 64u + (size_t)s] = __ushort_as_half(0xfc00u);
      } else {
        lmBiasOut[((size_t)h * 64u + (size_t)s) * (size_t)bStride + (size_t)(qt * 64 + ql)] = __ushort_as_half(0xfc00u);
      }
    }
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  if (localMixed) atomicOr(&sMeta[2], localMixed);
  __syncthreads();

  if (softOnly) {
    if (tid == 0) {
      uint32_t* biasBadG = buf + 65568u + 4096u;
      biasBadG[h * 32 + qt] = (sMeta[0] != 0u) ? 1u : 0u;
    }
    return;
  }

  // Tile-level true-mass log2 LSE: log2(sum_{r,k} 2^{B[r,k]} / (qcnt * 64)).
  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  // Mode 2 Stage 1: publish per-(h, qt, kt) bias log2 LSE + per-(h, qt) bad flag to spBuf tail (zero cross-CTA race) and return.
  if (spMode == 2 && lmBiasOut == nullptr) {
    float* biasLseG = reinterpret_cast<float*>(buf + 65568u);
    uint32_t* biasBadG = buf + 65568u + 4096u;
    if (tid < tiles) biasLseG[(h * 32 + qt) * 32 + tid] = sLse[tid];
    if (tid == 0) biasBadG[h * 32 + qt] = (sMeta[0] != 0u) ? 1u : 0u;
    return;
  }

  // Initial tile-level mask (warp 0).
  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    const float gMaxLse = warpMax(myLse);
    const float relLse2 = (lane < tiles && myLse > -1e20f && gMaxLse > -1e20f) ? (myLse - gMaxLse) : -1e30f;
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const bool lmMode = (lmBiasOut != nullptr);
    const int effK = (spK > 0) ? spK : (lmMode ? 1 : 3);
    const bool keep = (lane < tiles) && ((spTau > 0.f && relLse2 >= -spTau) || (rk < effK));
    uint32_t m = __ballot_sync(~0u, keep);
    if (spDiag & 1) m |= (1u << qt);
    if (spDiag & 4) { if (qt > 0) m |= (1u << (qt - 1)); if (qt + 1 < tiles) m |= (1u << (qt + 1)); }
    m &= fullM;
    if (!lmMode && __popc(m) < 3) m = (m | 7u) & fullM;
    if (lmMode && m == 0u) m = (1u << qt) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  // Per-row tile rescue: keep every tile carrying >= rowTileFrac of any live query row's bias-only softmax mass,
  // using each row's own max before exp2f (zero FP32 underflow); fall back dense on non-finite or empty live rows.
  const uint32_t baseM = sMeta[1];
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl = (lane < tiles) ? sRowLse[r * rowPitch + lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      const float rowMax = warpMax(rl);
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      const float zAll = warpSum(w);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (lmBiasOut == nullptr && __popc(m) < 3) m = (m | 7u) & fullM;
    if (lmBiasOut != nullptr && m == 0u) m = (1u << qt) & fullM;
    if (spMode == 9 || ((buf[4] >> h) & 1u)) m = fullM;
    qtMaskG[h * 32 + qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = (uint32_t)spMode; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles;  buf[3] = (uint32_t)p.heads;
      buf[5] = 0u;   // reset dynamic item-claiming ticket slot per replay (buf[4] stays headDenseMask)
      buf[6] = (lmBiasOut != nullptr) ? 1u : 0u;
    }
  }
}
#endif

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
  const bool forceLast = (((n - 1) % 64) + 1) <= 48;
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

// (claude #1247) Mode 2 stage 2 from true softmax rows: 2 queries of every 64-query tile (8, 40) of row 0 of every 4 against EVERY key, one
// m64n64k32 product a key tile; the kept mass is the mean of the sampled rows' own. A block takes head h and every gridDim.x-th
// group of 8 rows, so the head's sampled bias rows (written by stage 1) are read once a block and stay in shared memory.
struct SpwLay { int tiles; bool fit; int pitch, kb, qb, total; };
__host__ __device__ inline SpwLay spwLay(int n) {
  SpwLay l; l.tiles = (n + 63) / 64; l.fit = l.tiles <= 26; l.pitch = (l.fit ? l.tiles * 64 : 512) + 8;     // + 8: a warp's 32 reads fall on 32 banks (ChatGPT)
  l.kb = ((l.fit ? l.tiles * 2 : 64) * l.pitch * 2 + 1023) & ~1023; l.qb = l.kb + 32768; l.total = l.qb + 4096; return l;
}
__global__ void __launch_bounds__(512) streamRows_spSoftK(
    const __grid_constant__ Params p,
    const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4,
    int pStep, int rStep, float massTarget, float qkScale) {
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
  auto loadBias = [&](int k0, int cnt) {                    // the sampled rows' keys [k0, k0 + cnt) (16 B = 8 keys a load)
    const int per = cnt >> 3, tot = rowsQ * per;
    for (int i = tid; i < tot; i += 512) {
      const int r = i / per, c = i - r * per;
      const int smpRow = (h * 32 + (r >> 1)) * 4 + (r & 1) * 2;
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
  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf, row = rg * 4;
    const uint8_t* qRow = qPacked ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * 32u)
                                  : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * 32u);
    for (int i = tid; i < 64 * 4; i += 512) {
      const int r = i >> 2, c = i & 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < rowsQ) {
        const int q0 = (r >> 1) * 64, qc = (q0 + 64 <= n) ? 64 : (n - q0), ql = (r & 1) * 32 + 8;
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
            const uint8_t* k8Row = kU8 + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)t) * 16384u;
            v = cvt8(*reinterpret_cast<const uint2*>(k8Row + ks * 32 + ((c * 8) ^ (((ks >> 2) & 1) << 4))));
          } else if (!is8 && kSpec) {
            v = *reinterpret_cast<const uint4*>(kU8 + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)t) * 8u) * 4096u + (size_t)(ks * 64 + c * 16));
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
      float w = 0.f; bool bad = false;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float v = (lane < tiles) ? sL[qt * 2 + q][lane] : -1e30f;
        const float mx = warpMax(v);
        const float e = (lane < tiles && v > -1e29f && mx > -1e29f) ? exp2f(v - mx) : 0.f;
        const float z = warpSum(e);
        if (!(z > 0.f) || !(z < 1e30f)) bad = true; else w += e / z;
      }
      if (bad && lane == 0) atomicOr(&sBad, 1u);
      sW[hf][qt][lane] = 0.5f * w;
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
  const bool forceLast = (((n - 1) % 64) + 1) <= 48;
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



// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false, int BT = 8, int TQ_OV = 0, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, int YB = 2, bool PIPE = false, int TAIL_K = 16>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  // In the resident K/V schedule each consumer takes a different query tile of one row.
  // TQ_OV > 0 overrides the query-tile sharing factor (e.g. 3 or 4 query tiles sharing one row's K/V on D=64).
  static_assert(!KEEP_KV || (R == 4 && D == 32 && !RB && !QQ && !GATED &&
                             K8 == Q8 && NO_GATE == !K8 && BT == (K8 ? 16 : 12)));
  static_assert(!LONG_BIAS || (R == 4 && (D == 32 || D == 16) && RB && (!QQ || (D == 32 && BT <= 10)) && !GATED &&
                               (D == 16 ? (!K8 && !Q8 && !NO_GATE) : (K8 == Q8 && NO_GATE == !K8)) && !KEEP_KV));
  static constexpr int TQ = KEEP_KV ? R : (TQ_OV > 0 ? TQ_OV : (QQ ? (R == 3 ? 3 : 2) : 1));
  static constexpr int RR = R / TQ;
  static constexpr int STG = (RB ? 0 : TQ * BIAS_B) + (KEEP_KV ? 0 : RR * KV_ROW);
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || (!K8 && !NO_GATE)) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  static constexpr bool ZERO_Y = (YB == 2 && (D == 16 || D == 32 || D == 64));
  static constexpr int QSLOTS = (LONG_BIAS || KEEP_KV || ((RB || TQ >= 3) && !K8 && !(RB && QQ && NO_GATE && BT <= 4))) ? 1 : 2;
  // Nine tiles (513..528) and five tiles (257..272) use fixed ring slots plus a dedicated fifth tail slot (H100A ebe663a8 / FIXED16 / FIXED5).
  // E8 9-tile (FIXED8) uses 5 full slots; 16-bit 9-tile (FIXED16) uses 4 full slots + compact 16-key tail K/V & bias;
  // 5-tile (FIXED5, 8-bit & 16-bit) uses 4 full slots + compact 16-key tail K/V with full bias (stays in 164/196 KiB carveouts).
  static constexpr bool FIXED8       = MIXED &&  K8 && NST == 4 && BT == 18 && TAIL_K == 16;
  static constexpr bool FIXED16      = MIXED && !K8 && NST == 4 && BT == 18 && TAIL_K == 16;
  static constexpr bool FIXED5       = MIXED &&        NST == 4 && BT == 10 && TAIL_K == 16;
  static constexpr bool FIXED        = FIXED8 || FIXED16 || FIXED5;
  static constexpr bool COMPACT_KV   = FIXED16 || FIXED5;
  static constexpr bool COMPACT_BIAS = FIXED16;
  static constexpr int SLOTS = NST + (FIXED ? 1 : 0);
  static constexpr int K_B_T = K8 ? (16 * D) : (16 * D * 2);
  static constexpr int V_B_T = 16 * D * 2;
  static constexpr int KV_ROW_T = K_B_T + V_B_T;
  static constexpr int BIAS_T = BQ * 16 * 2;
  static constexpr int BIAS_PLANE = COMPACT_BIAS ? (8 * BIAS_B + BIAS_T) : ((BT / 2) * BIAS_B);
  // Paired queries use two K/V rows and two bias planes. A singleton uses four rows and one plane (H100A 0a86c84).
  static constexpr int MIXED_P = COMPACT_KV
      ? (NST * 2 * KV_ROW + 2 * KV_ROW_T + 2 * BIAS_PLANE)
      : (SLOTS * 2 * KV_ROW + BT * BIAS_B + (BT == 10 && !K8 ? 8192 : 0));
  static constexpr int MIXED_S = COMPACT_KV
      ? (NST * 4 * KV_ROW + 4 * KV_ROW_T + BIAS_PLANE)
      : (SLOTS * 4 * KV_ROW + (BT / 2) * BIAS_B);
  static constexpr int MIXED_RING = MIXED_P >= MIXED_S ? MIXED_P : MIXED_S;
  static_assert(!MIXED || MIXED_S <= MIXED_RING);
  static_assert(!FIXED8  || MIXED_S <= MIXED_P);
  static_assert(!FIXED16 || MIXED_RING == 206848);
  static_assert(!FIXED5  || (K8 ? MIXED_RING == 145408 : MIXED_RING == 180224));
  static constexpr int O_ONES = MIXED ? MIXED_RING : NST * STG + (KEEP_KV ? BT * KV_ROW : 0);
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr int O_BIASR = O_YS + (ZERO_Y ? 0 : R * BQ * D * (LONG_BIAS && !K8 ? 1 : YB));
  static constexpr int BIASR_T = TQ * BT;
  static constexpr int O_BARS = RB && !MIXED ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr int BYTES = O_BARS + (2 * SLOTS + 2 * QSLOTS + 2) * 8;
  // H100A 31bcd0bd / 7e005126: streamed half (NST=4) and streamed E4M3 (NST>=5) layouts.
  static constexpr bool STREAM_HALF = NO_GATE && !RB && !KEEP_KV;
  static constexpr bool STREAM_E8 = K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5;
  static_assert(!STREAM_HALF || (R == 4 && (TQ == 1 || TQ == 2) && (NST == 3 || NST == 4)));
  // (five consumer groups, MIXED PIPE, STREAM_HALF, pipelined LONG_BIAS, or pipelined FP16 RB 2Q: full producer WG for setmaxnreg;
  //  STREAM_E8 keeps 32-thr producer so ptxas stays out of C7511 WGMMA serialization on looped E8 streams)
  static constexpr bool BIG_PROD = (R == 5 || (PIPE && MIXED) || STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16));
  static constexpr int THREADS = R * 128 + (BIG_PROD ? 128 : 32);
};
static_assert(RBLay<4, 4, 32, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s (Q8) smem");
static_assert(RBLay<4, 3, 32, true, false, true, true>::BYTES <= 232448, "flash90 RB 1Q (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false>::BYTES <= 232448, "flash90 QQ 4s (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, false, true>::BYTES <= 232448, "flash90 RB 4s (AF2) smem");
static_assert(RBLay<4, 4, 32, true, true, false, false>::BYTES <= 232448, "flash90 QQ 4s (AF2) smem");
static_assert(RBLay<4, 3, 32, false, true, false, true>::BYTES <= 232448, "flash90 RB (D=32 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 1Q 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false, true>::BYTES <= 232448, "flash90 QQ 4s (D=32 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=64 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, false, true>::BYTES <= 232448, "flash90 4s (D=64 Q8/G8 gated) smem");

template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false, bool SHORT_K = false, int BT = 8, bool ROW_HEADS = false, int TQ_OV = 0, int TAIL_K = 16, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, bool CL2 = false, bool PIPE = false, bool PEAKS = false, int EXP_FMA = 0, bool EARLY_REL = false, bool HACC_PV_T = false>
__global__ void __launch_bounds__(R * 128 + ((R == 5 || (PIPE && MIXED) || (NO_GATE && !RB && !KEEP_KV) || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(!HACC_PV_T || (D == 32 && EXP_FMA == 24 && ((K8 && !GATED) || NO_GATE)), "flash90 HACC_PV_T requires D=32 EF24 noGate");
  static_assert(!NO_GATE || (!GATED && !K8 && D == 32));
  static_assert(!CL2 || MIXED, "flash90 CL2 requires MIXED");
  static_assert(!PIPE || (MIXED && NST == 4 && SHORT_K && TAIL_K == 16 && R == 4 && D == 32)
                      || (NO_GATE && !RB && !KEEP_KV && R == 4 && D == 32 && (NST == 3 || NST == 4))
                      || (LONG_BIAS && R == 4 && (D == 32 || D == 16) && (NST == 3 || NST == 4))
                      || (RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && R == 4 && D == 32 && NST == 4 && BT <= 4)
                      || (K8 && Q8 && !GATED && !RB && !KEEP_KV && R == 4 && D == 32 && NST >= 5)
                      || (D == 16 && !K8 && !Q8 && !GATED && !RB && !KEEP_KV && R == 4),
                "flash90 PIPE requires MIXED NST=4 TAIL_K=16, STREAM_HALF, LONG_BIAS, RB 2Q, STREAM_E8, or D=16");
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED, BT, TQ_OV, NO_GATE, KEEP_KV, LONG_BIAS, MIXED, (int)sizeof(OT), PIPE, TAIL_K>;
  constexpr bool fixed = L::FIXED, fixed5 = L::FIXED5, compactKV = L::COMPACT_KV, compactBias = L::COMPACT_BIAS;
  constexpr bool WRAP13 = LONG_BIAS && !K8 && BT == 13 && D == 32 && PIPE;
  constexpr bool MED4D = LONG_BIAS && !K8 && QQ && BT == 10 && D == 32 && PIPE;
  constexpr bool FIXQ = L::STREAM_HALF && QQ && NST == 4 && PIPE && (BT == 16 || BT == 22);
  constexpr bool FIX4 = RB && QQ && NST == 4 && BT == 4 && PIPE && !MIXED && !LONG_BIAS && !KEEP_KV;
  // H100A d378f349: 6-stage streamed FP8 (panel=16 for 17/18 tiles, panel=20 for 21/22 tiles) cycles 4 slots + 2 dedicated tail slots.
  constexpr int panel = (NST == 6 && K8 && Q8 && !RB && !KEEP_KV && !GATED && !MIXED) ? BT : 0;
  static_assert(!panel || (K8 && (panel == 16 || panel == 20)));
  constexpr bool all4Widths = L::STREAM_HALF || (L::STREAM_E8 && !GATED) || LONG_BIAS || (RB && QQ && NO_GATE && !K8) || (D == 16 && PEAKS);
  constexpr int tailT = fixed5 ? 4 : 8;
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + L::SLOTS;
  uint64_t* qFull = empty + L::SLOTS;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  static_assert(!HACC_PV_T || L::ZERO_Y, "flash90 HACC_PV_T requires ZERO_Y");
  const int tid = threadIdx.x, wg = (K8 || HACC_PV_T) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = (MIXED && TAIL_K == 16) ? (BT / 2) : ((n + BK - 1) / BK);
  const int Wd = (MIXED ? 4 : p.heads) * D;
  const int queries = TAIL_K == 16 ? BT / 2 : QT;
  const bool g132 = gridDim.x == 132;
  // (gemini, GH200-confirmed by Fable: at queries == 5 on 132 SMs, 12/9 (96 paired + 36 singleton CTAs) balances
  // singleton critical path 88.8K -> 77.1K cycles (83.9% -> 92.9% SM balance) vs 13/7; -1.5 ms 8b / -4.3 ms 16b SXM)
  const int pairedB = g132 ? (queries == 5 ? 12 : queries == 7 ? 9 : 7) : (queries == 5 ? 11 : queries == 7 ? 8 : 6);
  const int singleB = g132 ? (queries == 5 ? 9 : queries == 7 ? 6 : 5) : (queries == 5 ? 6 : 4);
  const int boundary = (queries >> 1) * 4 * pairedB;
  const bool paired = MIXED && (int)blockIdx.x < boundary;
  const int queryTiles = paired ? 2 : TQ;
  const int biasPlaneBytes = compactBias ? L::BIAS_PLANE : (tiles * BIAS_B);
  if (tid == 0) {
    for (int s = 0; s < L::SLOTS; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (SPLIT_TAIL) barInit(bEmpty, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (CL2) barExpect(bBar, queryTiles * biasPlaneBytes);
  }
  {   // the ones operand (any layout: every element is 1, or 1/256 under #195 HACC_PV_T)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    const uint32_t onesW = HACC_PV_T ? 0x1C001C00u : 0x3C003C00u;
    for (int i = tid; i < 512; i += L::THREADS) o[i] = onesW;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
  // Precompute per-CTA SPLIT_TAIL bounds once with unsigned arithmetic (eliminates 23 signed in-loop divisions, -14 regs)
  int qtFix = 0, stH0 = 0, stRg0 = 0, stNIter = 0, stTailPerH = 0;
  bool stIsTail = false;
  constexpr bool ST_DEAL = RB && SPLIT_TAIL && !MIXED && !LONG_BIAS && !KEEP_KV;     // (itemAt's own order: LONG_BIAS deals first)
  if constexpr (ST_DEAL) {
    const unsigned uG = (unsigned)gridDim.x / (unsigned)QT;
    const unsigned uB = (unsigned)blockIdx.x;
    qtFix = (int)(uB % (unsigned)QT);
    const unsigned uGrp = uB / (unsigned)QT;
    if (uGrp < uG) {
      const unsigned uH = (unsigned)p.heads;
      const unsigned uQ = uG / uH, uRem = uG - uQ * uH;
      if (uRem == 0u) {
        const unsigned set = uGrp / uH;
        stH0 = (int)(uGrp - set * uH);
        const int r0 = (int)(((unsigned)RG * set) / uQ);
        const int r1 = (int)(((unsigned)RG * (set + 1u)) / uQ);
        stRg0 = r0; stNIter = r1 - r0;
      } else {
        const unsigned mF = (uH * (unsigned)RG) / uG;
        const unsigned mC = (mF + 1u <= (unsigned)RG / uQ) ? (mF + 1u) : mF;
        const unsigned tF = (uH * ((unsigned)RG - uQ * mF) + uRem - 1u) / uRem;
        const unsigned tC = (uH * ((unsigned)RG - uQ * mC) + uRem - 1u) / uRem;
        const unsigned mainPer = ((mC > tC ? mC : tC) < (mF > tF ? mF : tF)) ? mC : mF;
        const unsigned mEnd = uQ * mainPer;
        const unsigned tPerH = (unsigned)RG - mEnd;
        stTailPerH = (int)tPerH;
        if (uGrp < uQ * uH) {
          const unsigned set = uGrp / uH;
          stH0 = (int)(uGrp - set * uH);
          stRg0 = (int)(set * mainPer);
          stNIter = (int)mainPer;
        } else {
          const unsigned tTot = uH * tPerH;
          const unsigned tIdx = uGrp - uQ * uH;
          const unsigned it0 = (tTot * tIdx) / uRem;
          const unsigned it1 = (tTot * (tIdx + 1u)) / uRem;
          stNIter = (int)(it1 - it0);
          if (stNIter > 0 && tPerH > 0u) {
            stH0 = (int)(it0 / tPerH);
            stRg0 = (int)(mEnd + (it0 - (unsigned)stH0 * tPerH));
            stIsTail = true;
          }
        }
      }
    }
  }
  // Spread complete (query tile, head) sets across the card (H100A 04f2748).
  const int pairs = p.heads * QT, sets = LONG_BIAS ? (int)gridDim.x / pairs : 0;
  const int mainBlocks = sets * pairs, spare = (int)gridDim.x - mainBlocks;
  const int chunk = LONG_BIAS ? min(RG / sets, (RG * pairs + 2 * spare + (int)gridDim.x - 1) / (int)gridDim.x) : 0;
  const int left = RG - chunk * sets;
  const int j = (int)blockIdx.x - mainBlocks;
  const int lo = LONG_BIAS && spare ? j * left * pairs / spare : 0;
  const int hi = LONG_BIAS && spare ? (j + 1) * left * pairs / spare : 0;
  // Pair adjacent query tiles over two rows, then use four rows for the odd tile (H100A 0a86c84 / 782c29d).
  static_assert(!MIXED || (R == 4 && D == 32 && !QQ && RB && !SPLIT_TAIL &&
                           !GATED && Q8 == K8 && (BT == 10 || BT == 14 || BT == 18) &&
                           SHORT_K == (TAIL_K < BK) && !LONG_BIAS && !KEEP_KV));
  const int rowCount = paired ? 2 : RR;
  const int stageBytes = MIXED ? rowCount * KV_ROW : STG;
  const int tailOff = compactKV ? (NST * stageBytes) : 0;
  const int biasOffset = compactKV ? (tailOff + rowCount * L::KV_ROW_T) : (MIXED ? L::SLOTS * stageBytes : L::O_BIASR);
  const unsigned mId = (unsigned)blockIdx.x - (paired ? 0u : (unsigned)boundary);
  const unsigned mBlk = (unsigned)(paired ? pairedB : singleB);
  const unsigned mGroup = MIXED ? (mId / mBlk) : 0u;
  const int mPart0 = MIXED ? (int)(mId - mGroup * mBlk) : 0;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (MIXED) {
      qt = paired ? ((int)(mGroup >> 2) * 2) : (queries - 1);
      h = (int)(mGroup & 3u);
      cmb = h;
      row0 = rowCount * ((int)kk * (int)mBlk + mPart0);
      return row0 < p.rows;
    } else if constexpr (LONG_BIAS) {
      if (j < 0) {
        if ((int)kk >= chunk) return false;
        cmb = (int)blockIdx.x % pairs;
        row0 = ((int)blockIdx.x / pairs * chunk + (int)kk) * RR;
      } else {
        const int it = lo + (int)kk;
        if (it >= hi) return false;
        cmb = it / left;
        row0 = (sets * chunk + it - cmb * left) * RR;
      }
      qt = cmb / p.heads; h = cmb % p.heads;
      return true;
    } else if constexpr (KEEP_KV) {
      qt = (int)kk;
      row0 = (int)(blockIdx.x / 4);
      h = (int)(blockIdx.x % 4);
      cmb = 0;
      return (int)kk < QT;
    } else if constexpr (RB && SPLIT_TAIL) {
      if ((int)kk >= stNIter) return false;
      qt = qtFix;
      int rg = stRg0 + (int)kk, hh = stH0;
      if (stIsTail) {
        while (rg >= RG) { rg -= stTailPerH; ++hh; }
      }
      h = hh; row0 = rg * RR; cmb = hh;
      return true;
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      if constexpr (ROW_HEADS) {
        row0 = (rest / p.heads) * RR; h = rest % p.heads;
      } else {
        row0 = (rest % RG) * RR; h = rest / RG;
      }
      cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    if constexpr (R == 5) { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
    else if constexpr ((PIPE && MIXED) || L::STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, bPhase = 0;
      int curCmb = -1;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!itemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        if constexpr (!MIXED && !K8 && !Q8 && !GATED && NO_GATE && RB && !L::STREAM_HALF && D == 32) {
          if (p.q8_16) {
            barExpect(qFull + qs, (uint32_t)(R * 2048));
#pragma unroll
            for (int r = 0; r < R; ++r) {
              const int dq = paired ? r / 2 : r / RR, dr = paired ? r % 2 : r % RR;
              tma3(qg + (uint32_t)r * 2048u, &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
            }
            return;
          }
        }
        barExpect(qFull + qs, (GATED || (!K8 && !NO_GATE && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
        if constexpr (L::STREAM_HALF) {
#pragma unroll
          for (int dq = 0; dq < TQ; ++dq) tma3(qg + dq * RR * QSTR, &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0);
        } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int dq = paired ? r / 2 : r / RR, dr = paired ? r % 2 : r % RR;
          if constexpr (Q8) tma3(qg + r * QSTR, MIXED ? &p.mk8 : &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          else tma3(qg + r * QSTR, MIXED ? &p.mq : &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (!K8 && !NO_GATE) {
            if (!p.noGate) tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          }
        }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !SPLIT_TAIL) {   // the pair's bias, once
        if (itemAt(0, qt, row0, h, cmb)) {
          if constexpr (CL2) {
            const int rank = (int)(blockIdx.x & 1u);
            const bool pairOk = (unsigned)(mPart0 + (rank ? -1 : 1)) < mBlk;
            if (pairOk) {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = ((rank + tq * tiles) & 1); t < tiles; t += 2)
                  tma3Mcast(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                            (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h, 3u);
            } else {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = 0; t < tiles; ++t)
                  tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                       (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            }
          } else {
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
          }
        }
      }
      issueQG(0);
      const int tIssueQ = WRAP13 ? 1 : ((tiles > 2) ? 2 : (tiles - 1));
      for (; itemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && SPLIT_TAIL) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, TQ * tiles * BIAS_B);
            for (int tq = 0; tq < TQ; ++tq)
              for (int t = 0; t < tiles; ++t) tma3(su(smem) + biasOffset + (tq * tiles + t) * BIAS_B, &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
        auto prodTile = [&](int t) {
          const int s = WRAP13 ? (t % 3)
                      : (FIXQ || FIX4) ? (t & 3)
                      : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                      : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
          const bool reuse = WRAP13 ? (t >= 3 || k > 0)
                           : FIX4 ? (k > 0)
                           : FIXQ ? (t >= 4 || k > 0)
                           : panel ? (k > 0 || (t >= 4 && t < panel))
                           : fixed5 ? (k > 0) : fixed ? (k > 0 || (t >= 4 && t < 8)) : (u >= NST);
          if (reuse) {
            const uint32_t ph = WRAP13 ? ((uint32_t)(t / 3) + ((t % 3 == 0) ? k : 0u) - 1u)
                              : FIX4 ? (k - 1u)
                              : FIXQ ? ((uint32_t)(t >> 2) + ((BT == 22 && (t & 3) >= 2) ? k : 0u) - 1u)
                              : panel ? ((t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k) - 1u)
                              : fixed5 ? (k - 1u) : fixed ? (t == 8 ? (k - 1u) : (uint32_t)(t < 4)) : ((u / NST) - 1u);
            barWait(empty + s, ph & 1u);
          }
          if constexpr (compactKV) {
            if (t == tailT) {
              barExpect(full + 4, rowCount * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < RR; ++r) {
                if (r >= rowCount) continue;
                const uint32_t dstV = su(smem) + (uint32_t)(tailOff + r * L::V_B_T);
                const uint32_t dstK = su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + r * L::K_B_T);
                if constexpr (K8) {
                  tma3(dstK, &p.mq8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                  tma3(dstV, &p.mg,  full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                } else {
                  tma3(dstK, &p.mk8, full + 4, Wd + h * D,     tailT * BK, row0 + r);
                  tma3(dstV, &p.mk8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                }
              }
            } else {
              const uint32_t st = su(smem) + s * (2 * KV_ROW);
              barExpect(full + s, stageBytes);
#pragma unroll
              for (int r = 0; r < RR; ++r) {
                if (r >= rowCount) continue;
                const int row = (r >= 2) ? (r - 2 + 2 * NST) : r;
                if constexpr (K8) tma3(st + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                else              tma3(st + row * KV_ROW, &p.mq,  full + s, Wd + h * D,     t * BK, row0 + r);
                tma3(st + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
            if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
            return;
          }
          const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : stageBytes);
          barExpect(full + s, stageBytes + (KEEP_KV && !k ? KV_ROW : 0));
          if constexpr (KEEP_KV) {
            if (!k) {
              const uint32_t kv = su(smem) + NST * STG + t * KV_ROW;
              if constexpr (K8) tma3(kv, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0);
              else tma3(kv, &p.mq, full + s, Wd + h * D, t * BK, row0);
              tma3(kv + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0);
            }
          }
          constexpr int KVO = RB ? 0 : TQ * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
          if constexpr (L::STREAM_HALF || WRAP13 || MED4D) {
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                         :: "r"(st + KVO), "l"(&p.mk8), "r"(su(full + s)),
                            "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
          } else {
#pragma unroll
          for (int r = 0; r < (KEEP_KV ? 0 : RR); ++r) {
            if (r >= rowCount) continue;
            const int row = (fixed && r >= 2) ? (r - 2 + 2 * L::SLOTS) : r;
            if constexpr (K8) tma3(st + KVO + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            else tma3(st + KVO + row * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
            tma3(st + KVO + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
          }
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        };
        if constexpr (fixed) {
#pragma unroll
          for (int t = 0; t < BT / 2; ++t, ++u) prodTile(t);
        } else if constexpr (WRAP13) {
#pragma unroll
          for (int t = 0; t < 13; ++t) prodTile(t);
        } else if constexpr (FIXQ || FIX4) {
#pragma unroll
          for (int t = 0; t < BT; ++t) prodTile(t);
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) prodTile(t);
        }
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (R == 5) { asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory"); }
  else if constexpr ((PIPE && MIXED) || L::STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  static_assert(L::O_ONES < (1 << 18), "flash90 O_ONES must fit 14-bit WGMMA LDO");
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  // (#960) K8, D == 32 forms: this thread's four ldmatrix offsets into a bias tile do not change with the key tile. Held in
  // registers, the stage loop adds them to the tile base instead of rebuilding them from the thread id every 64 keys
  // (15 -> 5 integer instructions a stage, same addresses). Not elsewhere: on CUDA 13 some 16-bit-key forms spill with it
  // and the D == 64 K8 forms go from 96 to 99 registers.
  uint32_t bOff[4] = {0u, 0u, 0u, 0u};
  if constexpr (K8 && D == 32) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      bOff[i] = (uint32_t)(brow * 128 + ((((2 * i + bkb) ^ (brow & 7))) << 4));
      asm volatile("" : "+r"(bOff[i]));
    }
  }
  OT* Ys = reinterpret_cast<OT*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * (LONG_BIAS && !K8 ? 8 : 16) * D;
  constexpr bool BROAD_KV = MIXED || LONG_BIAS || L::STREAM_HALF || (D == 64 && ROW_HEADS);
  constexpr int bankStride = compactKV ? (2 * NST) : (2 * L::SLOTS);
  const int bankRow = (wg & 1) + (!paired && wg >= 2 ? bankStride : 0);
  const uint32_t kvOff = fixed ? __shfl_sync(~0u, (uint32_t)(bankRow * KV_ROW), 0)
                               : BROAD_KV ? __shfl_sync(~0u, (uint32_t)((paired ? wg % 2 : wg % RR) * KV_ROW), 0)
                                          : (uint32_t)((paired ? wg % 2 : wg % RR) * KV_ROW);
  const uint32_t v0Fixed = fixed ? (su(smem) + kvOff + K_B) : 0u;
  const uint32_t startBaseFixed = fixed ? ((v0Fixed >> 4) + ((su(smem + L::O_ONES) - v0Fixed) << 12)) : 0u;
  // Keep hoisted stage-0 K/V base strictly warp-uniform (UR, 0 GPRs) so R<=4 stays below C7511 reg cap and R=5 stays 0 spill.
  constexpr bool HOIST_START = !KEEP_KV && !fixed && !compactKV && R <= 4 && !panel;
  const uint32_t k0Stage = HOIST_START ? __shfl_sync(~0u, su(smem) + (uint32_t)(RB ? 0 : TQ * BIAS_B) + kvOff, 0) : 0u;
  const uint32_t v0Stage = k0Stage + K_B;
  const uint32_t kd0Lo = (HOIST_START && !K8 && (D == 32 || D == 16)) ? (uint32_t)(D == 32 ? desc64(k0Stage) : desc32(k0Stage)) : 0u;
  const uint32_t startBaseS = HOIST_START ? __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + L::O_ONES) - v0Stage) << 12), 0) : 0u;
  const uint32_t startStepS = ((uint32_t)stageBytes >> 4) - ((uint32_t)stageBytes << 12);
  auto runConsumer = [&](auto shortTag) {
  constexpr bool shortQuery = decltype(shortTag)::value;
  constexpr bool HACC_PV = (!shortQuery && HACC_PV_T);
  constexpr bool MASK_BIAS = RB && (K8 || D == 16 || fixed5 || fixed || LONG_BIAS || (QQ && NO_GATE && !K8));
  auto maskBias = [&] {
    if constexpr (MASK_BIAS) {
      constexpr int cMax = SHORT_K ? TAIL_K : BK;
      const int tailLive = n - (tiles - 1) * BK;
      if (tailLive < cMax) {
        const int nTq = SPLIT_TAIL ? TQ : queryTiles;
#pragma unroll 1
        for (int tq = 0; tq < nTq; ++tq) {
          uint8_t* bt = smem + biasOffset + tq * biasPlaneBytes + (tiles - 1) * BIAS_B;
#pragma unroll 1
          for (int idx = tid; idx < BQ * cMax; idx += R * 128) {
            const int r = idx / cMax, c = idx - r * cMax;
            if (c >= tailLive) {
              if constexpr (compactBias) {
                const int sw = ((c >> 3) ^ ((r >> 2) & 1)) << 4;
                *reinterpret_cast<uint16_t*>(bt + r * 32 + sw + (c & 7) * 2) = 0xFC00u;
              } else {
                const int sw = ((c >> 3) ^ (r & 7)) << 4;
                *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
              }
            }
          }
        }
        asm volatile("barrier.cta.sync 3, %0;\n" :: "n"(R * 128) : "memory");
      }
    }
  };
  uint32_t u = 0, k = 0, bPhase = 0;
  int curCmb = -1;
  bool biasIn = false;
  for (;; ++k) {
    const int wr = paired ? wg % 2 : wg % RR, wq = paired ? wg / 2 : wg / RR;                              // this warpgroup's row and query tile of the item
    int qt, row0, h, cmb;
    if (!itemAt(k, qt, row0, h, cmb)) break;
    if constexpr (RB && SPLIT_TAIL) {
      if (cmb != curCmb) { barWait(bBar, bPhase & 1u); maskBias(); curCmb = cmb; ++bPhase; }
    } else if constexpr (RB) {
      if (!biasIn) { barWait(bBar, 0); maskBias(); biasIn = true; }
    }
    const int q0 = (qt * TQ + wq) * BQ;
    const bool live = row0 + wr < p.rows;
    // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
    const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      if (p.qPre) return *reinterpret_cast<const uint32_t*>(Qs + r * D + e);   // (QH)
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
    if constexpr (MIXED && K8 && Q8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 2) & 1;
      ldsm4x(qa[0], su(Qs) + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
    } else if constexpr (MIXED && !K8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        uint32_t v[4];
        ldsm4x(v, su(Qs) + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
        if (p.qPre) { qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3]; continue; }   // (QH)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(v[j]));
          const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
          if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
          qa[ks][j] = pack2(f.x * qs, f.y * qs);
        }
      }
    } else if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
      if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
        const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
        }
      } else {
        auto q8 = [&](int r, int e0) -> uint32_t {
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
          float v[4] = {f0.x, f0.y, f1.x, f1.y};
          if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
          const float s4 = qs * 0.25f;
          const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
          return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
        };
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
        }
      }
    } else {
      if constexpr (!MIXED && !K8 && !Q8 && !GATED && NO_GATE && RB && !L::STREAM_HALF && D == 32) {
        if (p.q8_16) {
          const uint32_t q8Base = su(smem) + L::O_QGS + (uint32_t)qsl * QGB + (uint32_t)wg * 2048u;
          const int rr = warp * 16 + (lane & 15), sw = (rr >> 2) & 1;
          uint32_t q8[4];
          ldsm4x(q8, q8Base + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
          unpackQ8Reg(q8, qa, g, tig);
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) {
            const int e = ks * 16 + tig * 2;
            qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
          const int e = ks * 16 + tig * 2;
          qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
        }
      }
    }
    uint32_t ga[D / 8], gb[D / 8];
    auto loadGate = [&] {
      if constexpr (GATED && K8 && Q8) {
        const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          ga[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
          gb[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
        }
      } else if constexpr (GATED || (!K8 && !NO_GATE)) {
        if (GATED || !p.noGate) {
          const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
          }
        }
      }
    };
    loadGate();
    if constexpr (QSLOTS == 1 || !MIXED || fixed5) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();   // (#767, reported by Zhen Cao: lane 0 gives the slot back for the whole warp - every lane's Q / gate reads come first)
    if (lane == 0) barArrive(qEmpty + qsl);
    float o[D / 2 < 16 ? 16 : D / 2], l[4];
    uint32_t oh[HACC_PV ? 8 : 1], lh[HACC_PV ? 2 : 1];
    if constexpr (HACC_PV) {
#pragma unroll
      for (int i = 0; i < 8; ++i) oh[i] = 0u;
      lh[0] = 0u; lh[1] = 0u;
    } else {
#pragma unroll
      for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) l[i] = 0.f;
    }
    auto fenceAcc = [&]() {
      if constexpr (HACC_PV) { fenceH8(oh); fenceH2(lh); }
      else { fenceF(o); fenceF(l); }
    };
    auto scaleAccH = [&](__half2 c0h, __half2 c1h) {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0h));
        oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1h));
      }
      lh[0] = asU32(__hmul2(asH2(lh[0]), c0h));
      lh[1] = asU32(__hmul2(asH2(lh[1]), c1h));
    };
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0u, ovfBad = 0u;
    // Peel a short key tile off the end so the main loop also loses its mask. Keep the same
    // running max, accumulation order, and producer/consumer phase for every live key.
    static_assert(!SHORT_K || D == 16 || D == 32 || D == 64, "short keys need 16-, 32-, or 64-wide heads");
    static_assert(TAIL_K == 16 || D == 32 || D == 16, "32/48-key tails need D=16 or D=32");
    auto attend = [&](int t, auto width, auto firstTag, auto lastTag) {
      constexpr int N = decltype(width)::value;
      constexpr int FIRST_MODE = decltype(firstTag)::value; // 1 = always t==0, 0 = never t==0, -1 = runtime (t == 0)
      constexpr int LAST_MODE = decltype(lastTag)::value;   // 1 = always last, 0 = never last, -1 = runtime (t == tiles - 1)
      const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                  : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
      const uint32_t fullPh = panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                            : fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (u / NST);
      barWait(full + s, fullPh & 1u);
      const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
      const uint32_t st = su(smem) + sBytes;
      const uint32_t bt = RB ? (su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B))
                             : (st + (uint32_t)(wq * BIAS_B));
      uint32_t S[N / 4];
      if (!shortQuery || warp == 0) {
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            if constexpr (K8 && D == 32) {
              ldsm4x(r4, bt + bOff[nb >> 1]);
            } else {
              ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            }
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        if constexpr (!MASK_BIAS && (N < BK || LAST_MODE != 0)) {
          constexpr int firstMask = all4Widths ? (N / 8 - 2) : 0;
          if (N < BK || (!SHORT_K && (LAST_MODE == 1 ? true : (t == tiles - 1)))) { // keys past n: -inf
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < N / 4; ++j) S[j] = 0u;
      }
      const uint32_t addr = (compactKV && N == 16)
          ? (su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + wr * L::K_B_T))
          : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                  : (HOIST_START ? (k0Stage + sBytes) : (st + (RB ? 0 : TQ * BIAS_B) + kvOff));
      const uint32_t kS = KEEP_KV ? (su(smem) + NST * STG + t * KV_ROW)
                                  : ((BROAD_KV && !HOIST_START) ? __shfl_sync(~0u, addr, 0) : addr);
      const uint32_t vS = (compactKV && N == 16)
          ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0)
          : (kS + K_B);
      fenceR(S);
      wgFence();
      if constexpr (N == 16 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          mmaSTail(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 16) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Tail(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 32 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 48 && K8) {
        mmaS8_48(S, qa[0], desc32(kS));
      } else if constexpr (N == 48) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 32) {
        mmaS8Half(S, qa[0], desc32(kS));
      } else if constexpr (K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      }
      wgCommit();
      wgWait0();
      fenceR(S);
      if constexpr (shortQuery) {
        if (warp != 0) {
          if (lane == 0) barArrive(empty + s);
          return;
        }
      }
      // Speculative softmax with packed half2 running maxima (H100A 38a2f23 generalized to all D & FP8/FP16):
      // scores are half, so strict > against round-down half(mx + 8) is exact; keep maxima packed in hn0/hn1.
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
        } else {
          x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1]));
        }
      }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
        if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) {
              if constexpr (HACC_PV) {
                uint32_t sc;
                asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                    : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                scaleAccH(__low2half2(sch), __high2half2(sch));
              } else {
                const float2 of = __half22float2(__hmax2(cOld, kLow));
                const float2 cf = __half22float2(__hmax2(cNew, kLow));
                const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
          }
          threshold = __hadd2(cNew, kOff);
          bFold = (EXP_FMA == 25) ? foldB279(asU32(__hmax2(cNew, kLow))) : foldB192s(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
      } else if constexpr (PEAKS) {
        if constexpr (K8 || D == 16) {
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                const float2 of = __half22float2(peaks);
                const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
        } else {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(both, threshold))) {
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                const float2 of = __half22float2(peaks);
                const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
        }
      } else {
        bool fullStep = true;
        if constexpr (FIRST_MODE == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        else if constexpr (FIRST_MODE == -1) { if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1)); }
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0)) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
      // Joined P[V | 1] WGMMA (m64n24/40/72k16 via B leading-dim offset to O_ONES, H100A 731f257/162802f).
      // Overlap 4-way SFU (ex2h2) with Tensor (mmaOL) on FP8, D=64, D=16 RB, MIXED NST=4, STREAM_HALF (112 regs), and LONG_BIAS.
      const uint32_t start = (fixed && !(compactKV && N == 16))
          ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
          : HOIST_START ? (startBaseS + (uint32_t)s * startStepS)
                        : ((vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12));
      auto issueOL = [&](int kk) {
        if constexpr (D == 64) {
          const uint64_t vd = (1ull << 62) | (64ull << 32) | (start + (uint32_t)kk * (128u - (128u << 16)));
          mmaOL64(l, o, S + 4 * kk, vd);
        } else if constexpr (D == 32) {
          if constexpr (D == 16) {
            const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
            mmaOL16(l, o, S + 4 * kk, vd);
          } else {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
            else mmaOL(l, o, S + 4 * kk, vd);
          }
        } else {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        }
      };
      if constexpr (shortQuery) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb] = (EXP_FMA == 25) ? ex2h2Fold279(S[2 * nb], b0) : ex2h2Fold192s(S[2 * nb], b0);
            S[2 * nb + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[2 * nb + 1], b1) : ex2h2Fold192s(S[2 * nb + 1], b1);
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
            S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
          }
        }
        warpPV16<N>(o, l, S, vS, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#771 precedent, ChatGPT/Fable/Claude: generic LDSM -> TMA overwrite)
        __syncwarp();
        if (lane == 0) barArrive(empty + s);
        return;
      }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
        fenceAcc();
        auto doExp = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          S[4 * kk + 0] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 0], b0) : ex2h2Fold192s(S[4 * kk + 0], b0);
          S[4 * kk + 2] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 2], b0) : ex2h2Fold192s(S[4 * kk + 2], b0);
          S[4 * kk + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 1], b1) : ex2h2Fold192s(S[4 * kk + 1], b1);
          S[4 * kk + 3] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 3], b1) : ex2h2Fold192s(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        };
        doExp(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
        wgFence();
        issueOL(0);
        if constexpr (N >= 32) issueOL(1);
        if constexpr (N >= 48) issueOL(2);
        if constexpr (N >= 64) issueOL(3);
      } else if constexpr (K8 || D == 64 || D == 16 || (MIXED && TAIL_K == 16 && NST == 4) || L::STREAM_HALF || (LONG_BIAS && R <= 4)) {
        fenceF(o); fenceF(l);
        auto doKk = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = useExpFma<EXP_FMA, kk, 0>() ? ex2h2Fma(d0) : ex2h2(d0);
          S[4 * kk + 2] = useExpFma<EXP_FMA, kk, 2>() ? ex2h2Fma(d2) : ex2h2(d2);
          S[4 * kk + 1] = useExpFma<EXP_FMA, kk, 1>() ? ex2h2Fma(d1) : ex2h2(d1);
          S[4 * kk + 3] = useExpFma<EXP_FMA, kk, 3>() ? ex2h2Fma(d3) : ex2h2(d3);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          issueOL(kk);
        };
        doKk(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      } else {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        fenceR(S); fenceF(o); fenceF(l);
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) issueOL(kk);
      }
      wgCommit();
      wgWait0();
      fenceR(S); fenceAcc();
      if (lane == 0) barArrive(empty + s);
    };
    if constexpr (PIPE && !shortQuery) {
      constexpr auto F_YES = std::integral_constant<int, 1>{};
      constexpr auto F_NO  = std::integral_constant<int, 0>{};
      constexpr auto F_RT  = std::integral_constant<int, -1>{};
      constexpr auto L_YES = std::integral_constant<int, 1>{};
      constexpr auto L_NO  = std::integral_constant<int, 0>{};
      constexpr int LAST_W = SHORT_K ? TAIL_K : BK;
      constexpr bool CARRY_SLOT = (NST == 3) && !panel && !fixed && !WRAP13;
      int curS = CARRY_SLOT ? (int)(u % NST) : 0;
      uint32_t curPh = CARRY_SLOT ? ((u / NST) & 1u) : 0u;
      auto loadQK = [&](int t, uint32_t uu, int sIn, uint32_t phIn, auto& S, auto width, auto lastTag) {
        constexpr int N = decltype(width)::value;
        constexpr int LAST_MODE = decltype(lastTag)::value;
        const int s = (CARRY_SLOT || WRAP13 || FIXQ || FIX4) ? sIn
                    : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                    : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(uu % NST);
        const uint32_t fullPh = (CARRY_SLOT || WRAP13 || FIXQ || FIX4) ? phIn
                              : panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                              : fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (uu / NST);
        if constexpr (!RB) barWait(full + s, fullPh & 1u);
        const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
        const uint32_t bt = RB ? (su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B))
                               : (su(smem) + sBytes + (uint32_t)(wq * BIAS_B));
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            if constexpr (K8 && D == 32) {
              ldsm4x(r4, bt + bOff[nb >> 1]);
            } else {
              ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            }
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        // Resident bias tail tile is pre-masked once in SMEM on bBar arrival (maskBias) when MASK_BIAS is true.
        // Streamed (!RB) last tile MUST mask even when N == BK (e.g. L=1400 has 56/64 live keys).
        if constexpr (!MASK_BIAS && (N < BK || LAST_MODE != 0)) {
          constexpr int firstMask = all4Widths ? (N / 8 - 2) : 0;
          if (N < BK || (!SHORT_K && LAST_MODE == 1)) {
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
        if constexpr (RB) barWait(full + s, fullPh & 1u);
        const uint32_t kS = (compactKV && N == 16)
            ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + wr * L::K_B_T), 0)
            : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                    : HOIST_START ? (k0Stage + sBytes)
                                  : (su(smem) + sBytes + (RB ? 0u : (uint32_t)(TQ * BIAS_B)) + kvOff);
        fenceR(S);
        wgFence();
        if constexpr (HOIST_START && !K8 && (D == 32 || D == 16) && !compactKV && !fixed) {
          constexpr uint64_t KD_HI = (D == 32)
              ? (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62))
              : (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62));
          const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)stageBytes >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
          if constexpr (D == 16) {
            if constexpr (N == 16) mmaSTail(S, qa[0], kd0);
            else if constexpr (N == 32) mmaSHalf(S, qa[0], kd0);
            else if constexpr (N == 48) mmaS48(S, qa[0], kd0);
            else mmaS(S, qa[0], kd0);
          } else {
            const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
            if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
            else if constexpr (N == 32) { mmaSHalf(S, qa[0], kd0); mmaSHalf(S, qa[1], kd1); }
            else if constexpr (N == 48) { mmaS48(S, qa[0], kd0); mmaS48(S, qa[1], kd1); }
            else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
          }
        } else if constexpr (N == 16 && !K8) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaSTail(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (N == 16) {
          mmaS8Tail(S, qa[0], desc32(kS));
        } else if constexpr (N == 32 && !K8) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (N == 32) {
          mmaS8Half(S, qa[0], desc32(kS));
        } else if constexpr (N == 48 && K8) {
          mmaS8_48(S, qa[0], desc32(kS));
        } else if constexpr (N == 48) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (K8) {
          mmaS8(S, qa[0], desc32(kS));
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        }
        wgCommit();
      };
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto width, auto nextWidth, auto firstTag, auto nextLastTag) {
        constexpr int N = decltype(width)::value;
        constexpr int N2 = decltype(nextWidth)::value;
        constexpr int FIRST_MODE = decltype(firstTag)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        const int s = WRAP13 ? (t % 3)
                    : (FIXQ || FIX4) ? (t & 3)
                    : CARRY_SLOT ? curS
                    : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                    : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
        uint64_t* const relBar = empty + s;
        const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
        const uint32_t vS = (compactKV && N == 16)
            ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0)
            : fixed ? (v0Fixed + (uint32_t)s * (2u * KV_ROW))
                    : HOIST_START ? (v0Stage + sBytes)
                                  : (su(smem) + sBytes + (RB ? 0u : (uint32_t)(TQ * BIAS_B)) + kvOff + K_B);
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
            x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
          } else {
            x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1]));
          }
        }
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
            __half2 cOld = kLow;
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
            }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
            if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                if constexpr (HACC_PV) {
                  uint32_t sc;
                  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                      : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                  const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                  scaleAccH(__low2half2(sch), __high2half2(sch));
                } else {
                  const float2 of = __half22float2(__hmax2(cOld, kLow));
                  const float2 cf = __half22float2(__hmax2(cNew, kLow));
                  const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
            }
            threshold = __hadd2(cNew, kOff);
            bFold = (EXP_FMA == 25) ? foldB279(asU32(__hmax2(cNew, kLow))) : foldB192s(asU32(__hmax2(cNew, kLow)));
            peaks = cNew;
          }
        } else if constexpr (PEAKS) {
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          if constexpr (K8) {
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
              __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if constexpr (FIRST_MODE != 1) {
                if (FIRST_MODE == 0 || t > 0) {
                  const float2 of = __half22float2(peaks);
                  const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
              constexpr float thOff = shift6 ? 14.f : 8.f;
              threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
              peaks = both;
            }
          } else {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(both, threshold))) {
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if constexpr (FIRST_MODE != 1) {
                if (FIRST_MODE == 0 || t > 0) {
                  const float2 of = __half22float2(peaks);
                  const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
              constexpr float thOff = shift6 ? 14.f : 8.f;
              threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
              peaks = both;
            }
          }
        } else {
          bool fullStep = true;
          if constexpr (FIRST_MODE == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
          else if constexpr (FIRST_MODE == -1) { if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1)); }
          if (fullStep) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            const float t0 = __low2float(both), t1 = __high2float(both);
            float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0)) {
              mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
            } else {
              const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
              const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
              mx0 = n0; mx1 = n1;
#pragma unroll
              for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            th0 = __half2half2(__float2half_rd(mx0 + 8.f));
            th1 = __half2half2(__float2half_rd(mx1 + 8.f));
            hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
          }
        }
        const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
        const uint32_t start = (fixed && !(compactKV && N == 16))
            ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
            : HOIST_START ? (startBaseS + (uint32_t)s * startStepS)
                          : ((vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12));
        fenceAcc();
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
          auto doExpP = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            S[4 * kk + 0] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 0], b0) : ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 2], b0) : ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 1], b1) : ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 3], b1) : ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          };
          auto issueOLP = [&](int kk) {
            if constexpr (D == 16) {
              const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
              mmaOL16(l, o, S + 4 * kk, vd);
            } else {
              const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
              if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
              else mmaOL(l, o, S + 4 * kk, vd);
            }
          };
          doExpP(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doExpP(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doExpP(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doExpP(std::integral_constant<int, 3>{});
          wgFence();
          issueOLP(0);
          if constexpr (N >= 32) issueOLP(1);
          if constexpr (N >= 48) issueOLP(2);
          if constexpr (N >= 64) issueOLP(3);
        } else {
        auto doKkPipe = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          if constexpr (D == 16) {
            const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
            mmaOL16(l, o, S + 4 * kk, vd);
          } else {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
            else mmaOL(l, o, S + 4 * kk, vd);
          }
        };
        doKkPipe(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doKkPipe(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doKkPipe(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doKkPipe(std::integral_constant<int, 3>{});
        }
        wgCommit();
        if constexpr (N2 > 0) {
          int nxtS = 0; uint32_t nxtPh = 0u;
          if constexpr (WRAP13) {
            nxtS = (t + 1) % 3;
            nxtPh = ((uint32_t)((t + 1) / 3) + (((t + 1) % 3 == 0) ? k : 0u)) & 1u;
          } else if constexpr (FIX4) {
            nxtS = (t + 1) & 3;
            nxtPh = k & 1u;
          } else if constexpr (FIXQ) {
            nxtS = (t + 1) & 3;
            nxtPh = ((uint32_t)((t + 1) >> 2) + ((BT == 22 && nxtS >= 2) ? k : 0u)) & 1u;
          } else if constexpr (CARRY_SLOT) {
            nxtS = curS + 1; nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          }
          uint32_t next[N2 / 4];
          loadQK(t + 1, u + 1, nxtS, nxtPh, next, nextWidth, nextLastTag);
          if constexpr (EARLY_REL) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(S); fenceAcc();
            if (lane == 0) barArrive(relBar);
            wgWait0();
            fenceR(next);
          } else {
            wgWait0();
            fenceR(S); fenceR(next);
          }
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
          if constexpr (CARRY_SLOT) { curS = nxtS; curPh = nxtPh; }
        } else {
          wgWait0();
          fenceR(S);
        }
        if constexpr (!EARLY_REL || N2 == 0) {
          fenceAcc();
          if (lane == 0) barArrive(relBar);
        }
      };
      if constexpr (fixed) {
        loadQK(0, u, 0, 0u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
#pragma unroll
        for (int t = 0; t < BT / 2 - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_RT, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      } else if constexpr (WRAP13) {
        loadQK(0, 0u, 0, k & 1u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
#pragma unroll
        for (int t = 1; t < 11; ++t)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(11, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(12, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (FIX4) {
        loadQK(0, 0u, 0, k & 1u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
        stepPipe(1, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO,  L_NO);
        stepPipe(2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(3, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (FIXQ) {
        loadQK(0, 0u, 0, 0u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
#pragma unroll
        for (int t = 1; t < BT - 2; ++t)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(BT - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(BT - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (L::STREAM_HALF || D == 16) {
        loadQK(0, u, curS, curPh, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      } else {
        loadQK(0, u, curS, curPh, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
#pragma unroll 1
        for (int t = 0; t < tiles - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_RT, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      }
    } else if constexpr (SHORT_K || all4Widths) {
      constexpr auto F_NO  = std::integral_constant<int, 0>{};
      constexpr auto F_RT  = std::integral_constant<int, -1>{};
      constexpr auto L_YES = std::integral_constant<int, 1>{};
      constexpr auto L_NO  = std::integral_constant<int, 0>{};
      constexpr int LAST_W = SHORT_K ? TAIL_K : BK;
      if constexpr (panel) {
#pragma unroll 4
        for (int t = 0; t < panel; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        if (tiles > panel + 1) {
          attend(panel, std::integral_constant<int, BK>{}, F_NO, L_NO);
          ++u;
        }
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      } else if constexpr (fixed && !shortQuery) {
#pragma unroll
        for (int t = 0; t < BT / 2 - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      } else {
        for (int t = 0; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      }
    } else {
      constexpr auto F_RT = std::integral_constant<int, -1>{};
      constexpr auto L_RT = std::integral_constant<int, -1>{};
      for (int t = 0; t < tiles; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_RT);
    }
    if constexpr (RB && SPLIT_TAIL) {
      bool last;                         // (the head ends with this item: the producer waits for bEmpty before the next head's bias)
      if constexpr (ST_DEAL) { last = stIsTail && ((int)k + 1 >= stNIter || row0 + RR >= p.rows); }
      else { int nqt, nrow0, nh, ncmb; last = !itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb; }
      if (last) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(bEmpty);
      }
    }
    if constexpr (shortQuery) { if (warp != 0) continue; }
    if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
      const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
      if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(&LF_FL_PVOVF, 1u);
    }
    // o / l under the gate, stored as whole 16-byte pieces (direct 4-shuffle register-to-global for 2B OT, D=32/64)
    if constexpr (HACC_PV) {
      const float inv0 = p.outSc / __low2float(asH2(lh[0]));
      const float inv1 = p.outSc / __low2float(asH2(lh[1]));
      uint32_t hBad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
        uint32_t m = expCarry2(lh[side]);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const uint32_t hw = oh[2 * e4 + side];
          m |= expCarry2(hw);
          const float2 fv = __half22float2(asH2(hw));
          const half2 h2 = __floats2half2_rn(fv.x * inv - p.vsub, fv.y * inv - p.vsub);
          r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad = 1u;
        if constexpr (std::is_same_v<OT, half> && D == 32 && !K8 && !GATED) {
          if (p.out8) {
            if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) hBad = 1u;
            uint16_t b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
            const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
            const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
            const uint32_t K = (tig & 1) ? B : A;
            const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
            if (live && i < n) {
              const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
              const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
              *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                        + (size_t)i * p.outPosStride + h * D + off8) = out8;
            }
            continue;
          }
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
        }
      }
      if (hBad) atomicExch(&LF_FL_PVOVF, 1u);
      continue;
    }
    const float inv0 = (HACC_PV_T ? 256.f : (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f)) / l[0];
    const float inv1 = (HACC_PV_T ? 256.f : (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f)) / l[2];
    if constexpr (L::ZERO_Y) {
      auto cv = [](float x, float y) -> uint32_t {
        if constexpr (std::is_same_v<OT, half>) {
          const half2 h = __floats2half2_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&h);
        } else {
          const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&b);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        if constexpr (D == 16) {
          uint32_t r[2];
#pragma unroll
          for (int et = 0; et < 2; ++et) {
            const int pos = 4 * et + 2 * side;
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              r[et] = cv(o[pos] * inv, o[pos + 1] * inv);
            } else {
              const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
              r[et] = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
            }
          }
          const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          if (live && i < n) {
            const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
            *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
          }
        } else {
#pragma unroll
        for (int blk = 0; blk < D / 32; ++blk) {
          uint32_t r[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int et = blk * 4 + e4;
            const int pos = 4 * et + 2 * side;
            if constexpr ((K8 && !GATED) || NO_GATE) {
              if constexpr (HACC_PV_T) r[e4] = cv(o[pos] * inv - p.vsub, o[pos + 1] * inv - p.vsub);
              else                     r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
            } else if constexpr (GATED && K8 && Q8) {
              auto e4toF2 = [](uint32_t u16) -> float2 {
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
                return __half22float2(asH2(h2));
              };
              auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
              const float2 gv = e4toF2(side ? gb[et] : ga[et]);
              r[e4] = cv(o[pos] * inv * sg16(gv.x), o[pos + 1] * inv * sg16(gv.y));
            } else {
              auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
              if (!GATED && p.noGate) {
                r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
              } else {
                const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
                r[e4] = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
              }
            }
          }
          if constexpr (std::is_same_v<OT, half> && D == 32 && !K8 && !GATED) {
            if (p.out8) {
              if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) atomicExch(p.pvOvf, 1u);
              uint16_t b[4];
#pragma unroll
              for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
              const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
              const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
              const uint32_t K = (tig & 1) ? B : A;
              const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
              if (live && i < n) {
                const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
                const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
                *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                          + (size_t)i * p.outPosStride + h * D + off8) = out8;
              }
              continue;
            }
          }
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + blk * 32 + tig * 8) = out4;
          }
        }
        }
      }
      continue;
    }
    if constexpr (LONG_BIAS && !K8) {
      // Stage eight rows per warp at a time. The saved 8 KiB holds
      // the thirteenth bias tile while all three K/V stages stay live.
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int pos = 4 * et + 2 * side;
          *reinterpret_cast<half2*>(Ys + g * D + et * 8 + tig * 2) = __floats2half2_rn(o[pos] * inv, o[pos + 1] * inv);
        }
        __syncwarp();
        const int i = q0 + warp * 16 + side * 8 + g;
        if (live && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + tig * 8) =
              *reinterpret_cast<const uint4*>(Ys + g * D + tig * 8);
        __syncwarp();
      }
      continue;
    }
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, uint8_t>) {
          uint16_t r;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(y), "f"(x));
          return r;
        } else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
        else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      if constexpr ((K8 && !GATED) || NO_GATE) {
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
      } else if constexpr (GATED && K8 && Q8) {
        auto e4toF2 = [](uint32_t u16) -> float2 {
          uint32_t h2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
          return __half22float2(asH2(h2));
        };
        auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
        const float2 a = e4toF2(ga[et]), b = e4toF2(gb[et]);
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg16(a.x), o[4 * et + 1] * inv0 * sg16(a.y));
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg16(b.x), o[4 * et + 3] * inv1 * sg16(b.y));
      } else {
        // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
        // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if (!GATED && p.noGate) {
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
        } else {
          const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg(a.x), o[4 * et + 1] * inv0 * sg(a.y));
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg(b.x), o[4 * et + 3] * inv1 * sg(b.y));
        }
      }
    }
    __syncwarp();
    constexpr int ELEMS16 = 16 / (int)sizeof(OT);
    constexpr int PIECES = D / ELEMS16;
    constexpr int ITERS = (16 * PIECES) / 32;
#pragma unroll
    for (int kk = 0; kk < ITERS; ++kk) {        // (a row is PIECES pieces of 16 bytes)
      const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16, i = q0 + warp * 16 + r;
      if (live && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    __syncwarp();
  }
  };
  if constexpr (MIXED && RB && SHORT_K && TAIL_K == 16) {
    if (!paired) runConsumer(std::true_type{});
    else runConsumer(std::false_type{});
  } else {
    runConsumer(std::false_type{});
  }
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
template <int NST_ = 5>
struct LayQ6Fold {
  static constexpr int NST = NST_, R = 4, D = 32, TILES = 7;
  static constexpr int KV_B = BK * D * 2;          // 4,096
  static constexpr int KV_ROW = 2 * KV_B;          // 8,192
  static constexpr int STAGE_BYTES = 2 * KV_ROW;   // 16,384
  static constexpr int BIAS_B = BQ * BK * 2;       // 8,192
  static constexpr int BIAS6_B = 16 * BK * 2;      // 2,048
  static constexpr int O_BIAS = NST * STAGE_BYTES; // 65,536 (NST=4) / 81,920 (NST=5)
  static constexpr int O_B6   = O_BIAS + 14 * BIAS_B; // 180,224 / 196,608
  static constexpr int O_ONES = O_B6 + TILES * BIAS6_B; // 194,560 / 210,944
  static constexpr int O_Q    = O_ONES + 2048;     // 196,608 / 212,992
  static constexpr int O_Q6   = O_Q + R * KV_B;    // 212,992 / 229,376
  static constexpr int O_BARS = O_Q6 + 2048;       // 215,040 / 231,424
  static constexpr int BYTES  = O_BARS + 256;      // 215,296 / 231,680 <= 232,448
  static constexpr int THREADS = 640;
  static_assert(NST == 4 || NST == 5, "LayQ6Fold NST must be 4 or 5");
  static_assert(O_ONES < (1 << 18), "LayQ6Fold O_ONES must fit 14-bit WGMMA LDO");
  static_assert(BYTES <= 232448, "LayQ6Fold shared memory");
};

template <int Q6_MODE, int NST = 5>
__global__ void __launch_bounds__(640, 1) flash90K_q6Fold(const __grid_constant__ Params p) {
#if LF_FL90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQ6Fold<NST>;
  constexpr int R = L::R, D = L::D, TILES = L::TILES;
  constexpr int KV_B = L::KV_B, KV_ROW = L::KV_ROW, STAGE_BYTES = L::STAGE_BYTES;
  constexpr int BIAS_B = L::BIAS_B, BIAS6_B = L::BIAS6_B;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full    = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty   = full + NST;
  uint64_t* qFull   = empty + NST;
  uint64_t* qEmpty  = qFull + 1;
  uint64_t* bBar    = qEmpty + 1;
  uint64_t* q6Full  = bBar + 1;
  uint64_t* q6Empty = q6Full + 1;
  uint64_t* q6SlotE = q6Empty + 1; // NST slots
  uint64_t* bBar0   = q6SlotE + NST; // (#959) t=0 bias barrier (21 barriers = 168 B <= 256 B)

  auto adv1 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    ++s; if (s == NST) { s = 0; ph ^= 1u; }
  };
  auto adv7 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    s += 7;
    if constexpr (NST == 4) { ph ^= (uint32_t)((s >> 2) & 1); s &= 3; }
    else { if (s >= 10) { s -= 10; } else { s -= 5; ph ^= 1u; } }
  };

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, n = p.n;
  const int Wd = 4 * D;
  const int P = (p.rows + 1) >> 1;

  auto decodeBid = [](int b, int& pg, int& hd, int& p0, int& nb) {
    if constexpr (Q6_MODE == 1) {
      // 10/10/13 CTAs per head across 4 heads = 40 + 40 + 52 = 132 CTAs
      if (b < 40)      { pg = 0; hd = b / 10; p0 = b % 10; nb = 10; }
      else if (b < 80) { pg = 1; hd = (b - 40) / 10; p0 = (b - 40) % 10; nb = 10; }
      else             { pg = 2; hd = (b - 80) / 13; p0 = (b - 80) % 13; nb = 13; }
    } else {
      // 11/11/11 CTAs per head across 4 heads = 132 CTAs
      const int grp = b / 11;
      pg = grp >> 2; hd = grp & 3; p0 = b % 11; nb = 11;
    }
  };
  int pairGroup, h, part0, nBlk;
  decodeBid((int)blockIdx.x, pairGroup, h, part0, nBlk);
  const int qt = pairGroup * 2;
  const bool ctaHasQ6 = (Q6_MODE == 2) || (pairGroup == 2);

  auto rowOf = [&](int kk) -> int {
    const int lin = kk * nBlk + part0;
    return (lin < P) ? (2 * lin) : -1;
  };
  auto doQ6At = [&](int kk) -> bool {
    if (!ctaHasQ6) return false;
    const int lin = kk * nBlk + part0;
    if (lin >= P) return false;
    return (Q6_MODE == 2) ? ((lin % 3) == pairGroup) : true;
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      barInit(full + s, 1);
      barInit(empty + s, 4 * R);
      barInit(q6SlotE + s, 2);
    }
    barInit(qFull, 1); barInit(qEmpty, 4 * R); barInit(bBar, 1); barInit(bBar0, 1);
    barInit(q6Full, 1); barInit(q6Empty, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(bBar0, 2 * BIAS_B);
    barExpect(bBar, 12 * BIAS_B + (ctaHasQ6 ? TILES * BIAS6_B : 0));
  }
  {
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x1C001C00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  PDL_WAIT();
  PDL_TRIGGER();

  const float qs = p.scale * LOG2E;

  if (wg == R) {
    if (wiw == 0) {
      if (lane == 0) {
        // CL2 multicast bias if cluster mate shares exact (pairGroup, h)
        int mp, mh, mp0, mnb;
        decodeBid((int)(blockIdx.x ^ 1u), mp, mh, mp0, mnb);
        const bool pairOk = (mp == pairGroup && mh == h);
        const int rank = (int)(blockIdx.x & 1u);
        // (#959) Issue t=0 bias (16 KiB) + Q(0) + KV(0,0) FIRST so consumers start k=0,t=0 while t=1..6 bias loads on bBar
        if (pairOk) {
          tma3Mcast(su(smem) + L::O_BIAS + (rank * TILES) * BIAS_B, &p.mb, bBar0, 0, (qt + rank) * BQ, h, 3u);
        } else {
          tma3(su(smem) + L::O_BIAS,                  &p.mb, bBar0, 0, qt * BQ,       h);
          tma3(su(smem) + L::O_BIAS + TILES * BIAS_B, &p.mb, bBar0, 0, (qt + 1) * BQ, h);
        }
        auto issueQ = [&](int kk) {
          const int r0 = rowOf(kk);
          if (r0 < 0) return;
          if (kk > 0) barWait(qEmpty, (kk - 1) & 1);
          const uint32_t qRowB = p.q8_16 ? 2048u : (uint32_t)KV_B;
          barExpect(qFull, R * qRowB);
          if (p.k8t) {
            tma4(su(smem) + L::O_Q,             &p.mv8t, qFull, h * D, qt * BQ,       0, r0);
            tma4(su(smem) + L::O_Q + 2 * qRowB, &p.mv8t, qFull, h * D, (qt + 1) * BQ, 0, r0);
          } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
              tma3(su(smem) + L::O_Q + r * qRowB, p.q8_16 ? &p.mg : &p.mq, qFull, h * D, (qt + (r >> 1)) * BQ, r0 + (r & 1));
          }
        };
        issueQ(0);
        auto issueBiasRest = [&]() {
          if (pairOk) {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1 + ((rank + tq) & 1); t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h, 3u);
            if (ctaHasQ6) {
              for (int t = rank; t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_B6 + t * BIAS6_B, &p.mq8, bBar, t * BK, 384, h, 3u);
            }
          } else {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1; t < TILES; ++t)
                tma3(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h);
            if (ctaHasQ6) {
              for (int t = 0; t < TILES; ++t)
                tma3(su(smem) + L::O_B6 + t * BIAS6_B, &p.mq8, bBar, t * BK, 384, h);
            }
          }
        };
        int pS = 0; uint32_t pPh = 0u, u6 = 0, q6SlotPh = 0u, q6SlotPend = 0u;
        bool wrapped = false, biasRestSent = false;
        for (int k = 0; ; ++k) {
          const int row0 = rowOf(k);
          if (row0 < 0) break;
          const bool need6 = doQ6At(k);
          if (need6) {
            if (u6 > 0) barWait(q6Empty, (u6 - 1) & 1);
            const uint32_t q6B = p.q8_16 ? 512u : 1024u;
            barExpect(q6Full, 2u * q6B);
            tma3(su(smem) + L::O_Q6,       &p.mk8, q6Full, h * D, 384, row0);
            tma3(su(smem) + L::O_Q6 + q6B, &p.mk8, q6Full, h * D, 384, row0 + 1);
          }
#pragma unroll 1
          for (int t = 0; t < TILES; ++t) {
            const int s = pS;
            if (wrapped) barWait(empty + s, pPh ^ 1u);
            if ((q6SlotPend >> s) & 1u) {
              barWait(q6SlotE + s, (q6SlotPh >> s) & 1u);
              q6SlotPh ^= (1u << s);
              q6SlotPend &= ~(1u << s);
            }
            const uint32_t st = su(smem) + (uint32_t)s * STAGE_BYTES;
            barExpect(full + s, STAGE_BYTES);
            if (p.k8t) {
              tma4(st, &p.mk8t, full + s, h * D, t * BK, 1, row0);
            } else {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                tma3(st + r * KV_ROW,        &p.mq, full + s, Wd + h * D,     t * BK, row0 + r);
                tma3(st + r * KV_ROW + KV_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
            if (!biasRestSent) { issueBiasRest(); biasRestSent = true; }
            if (need6) q6SlotPend |= (1u << s);
            if (t == 3) issueQ(k + 1);   // (later Q: one stage more of K/V before the issuer can stand on qEmpty; t = NST - 1 at NST 4)
            ++pS; if (pS == NST) { pS = 0; pPh ^= 1u; wrapped = true; }
          }
          if (need6) ++u6;
        }
        if (!biasRestSent) issueBiasRest();
      }
      return;
    }

    // ---- Helper Warps 1 & 2: exact shortQuery q6 (<=16 queries, EF24 192s + warpPV16 FP32 PV + p.vsub) ----
    if (!ctaHasQ6 || (wiw != 1 && wiw != 2)) return;
    const int wr = wiw - 1;
    barWait(bBar, 0);
    const int tailLive = n - (TILES - 1) * BK;
    if (tailLive < 16) {
      if (wiw == 1) {
        uint8_t* bt = smem + L::O_B6 + (TILES - 1) * BIAS6_B;
        for (int idx = lane; idx < 16 * 16; idx += 32) {
          const int r = idx >> 4, c = idx & 15;
          if (c >= tailLive) {
            const int sw = ((c >> 3) ^ (r & 7)) << 4;
            *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
          }
        }
      }
      asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    }
    int hS = 0; uint32_t hPh = 0u, q6k = 0;
    for (int k = 0; ; ++k) {
      const int row0 = rowOf(k);
      if (row0 < 0) break;
      if (!doQ6At(k)) { adv7(hS, hPh); continue; }
      const bool live = (row0 + wr) < p.rows;
      barWait(q6Full, q6k & 1); ++q6k;
      const uint32_t qBase = su(smem) + L::O_Q6 + (uint32_t)wr * (p.q8_16 ? 512u : 1024u);
      uint32_t qa[2][4];
      if (p.q8_16) {
        const int rr = lane & 15, sw = (rr >> 2) & 1;
        uint32_t q8[4];
        ldsm4x(q8, qBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        unpackQ8Reg(q8, qa, g, tig);
      } else {
        const int rr = lane & 15, sw = (rr >> 1) & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t v[4];
          ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
          if (p.qPre) {
            qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
              if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(q6Empty);

      float o[16] = {}, l[4] = {};
      __half2 peaks = __float2half2_rn(-1025.f), threshold = __float2half2_rn(-1015.5f);
      uint32_t bFold = foldB192s(asU32(peaks)), ovfBad = 0u;

      auto doQ6Step = [&](int t, auto nTag) {
        constexpr int N = decltype(nTag)::value;
        const int s = hS;
        const uint32_t kS = su(smem) + (uint32_t)s * STAGE_BYTES + (uint32_t)wr * KV_ROW;
        const uint32_t vS = kS + KV_B;
        const uint32_t bS = su(smem) + L::O_B6 + (uint32_t)t * BIAS6_B;

        uint32_t S[N / 4];
        const int br = (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          uint32_t r4[4];
          ldsm4x(r4, bS + br * 128u + ((((nb + bkb) ^ (br & 7))) << 4));
          S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1];
          S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
        }
        barWait(full + s, hPh);
        const int kr4 = lane & 15, kk4 = (lane >> 4) & 1;
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          const int kRow = nb * 8 + kr4, kSw = (kRow >> 1) & 3;
          uint32_t bk0[4], bk1[4];
          ldsm4x(bk0, kS + kRow * 64u + ((kk4 ^ kSw) << 4));
          ldsm4x(bk1, kS + kRow * 64u + (((2 + kk4) ^ kSw) << 4));
          auto mma16h = [](uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                         : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          };
          mma16h(S[2 * nb],     S[2 * nb + 1], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[0], bk0[2]);
          mma16h(S[2 * nb],     S[2 * nb + 1], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[0], bk1[2]);
          mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[1], bk0[3]);
          mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[1], bk1[3]);
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
          x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
        }
        if (t == 0 || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if (t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if (t > 0) {
            const float2 of = __half22float2(__hmax2(cOld, kLow));
            const float2 cf = __half22float2(__hmax2(cNew, kLow));
            const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb]     = ex2h2Fold192s(S[2 * nb],     b0);
          S[2 * nb + 1] = ex2h2Fold192s(S[2 * nb + 1], b1);
        }
        warpPV16<N>(o, l, S, vS, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#771 precedent, ChatGPT/Fable/Claude: generic LDSM -> TMA overwrite)
        __syncwarp();
        if (lane == 0) barArrive(q6SlotE + s);
        adv1(hS, hPh);
      };
#pragma unroll 1
      for (int t = 0; t < TILES - 1; ++t) doQ6Step(t, std::integral_constant<int, BK>{});
      doQ6Step(TILES - 1, std::integral_constant<int, 16>{});

      const int i0 = 384 + g, i1 = i0 + 8;
      if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(&LF_FL_PVOVF, 1u);
      const float inv0 = 256.f / l[0], inv1 = 256.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = 384 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const int pos = 4 * e4 + 2 * side;
          const half2 h2 = __floats2half2_rn(o[pos] * inv - p.vsub, o[pos + 1] * inv - p.vsub);
          r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        if (p.out8) {
          if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) atomicExch(p.pvOvf, 1u);
          uint16_t b[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          }
        }
      }
    }
    return;
  }

  // ---- Consumer WGs 0..3: exact flash90K HACC_PV + PIPE + EREL + EF24 (static 96 regs, 0 setmaxnreg!) ----
  const int wr = wg & 1, wq = wg >> 1;
  const int brow = wiw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  uint32_t q6bOff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q6bOff[i] = (uint32_t)(brow * 128u + ((((2 * i + bkb) ^ (brow & 7))) << 4));
    asm volatile("" : "+r"(q6bOff[i]));
  }
  const uint32_t kvOff = __shfl_sync(~0u, (uint32_t)(wr * KV_ROW), 0);
  const uint32_t k0Stage = __shfl_sync(~0u, su(smem) + kvOff, 0);
  const uint32_t v0Stage = k0Stage + KV_B;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + L::O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STAGE_BYTES >> 4) - ((uint32_t)STAGE_BYTES << 12);

  barWait(bBar0, 0);

  int curS = 0; uint32_t curPh = 0u;
  for (int k = 0; ; ++k) {
    const int row0 = rowOf(k);
    if (row0 < 0) break;
    const int q0 = (qt + wq) * BQ;
    const bool live = (row0 + wr) < p.rows;
    barWait(qFull, k & 1);
    const uint32_t qBase = su(smem) + L::O_Q + (uint32_t)wg * (p.q8_16 ? 2048u : (uint32_t)KV_B);
    uint32_t qa[2][4];
    if (p.q8_16) {
      const int rr = wiw * 16 + (lane & 15), sw = (rr >> 2) & 1;
      uint32_t q8[4];
      ldsm4x(q8, qBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
      unpackQ8Reg(q8, qa, g, tig);
    } else {
      const int rr = wiw * 16 + (lane & 15), sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t v[4];
        ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
        if (p.qPre) {
          qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(asH2(v[j]));
            const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
            if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
            qa[ks][j] = pack2(f.x * qs, f.y * qs);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);

    uint32_t oh[8] = {}, lh[2] = {};
    __half2 peaks = __float2half2_rn(-1025.f), threshold = __float2half2_rn(-1015.5f);
    uint32_t bFold = foldB192s(asU32(peaks)), ovfBad = 0u;
    auto fenceAcc = [&]() {
      asm volatile("" : "+r"(oh[0]), "+r"(oh[1]), "+r"(oh[2]), "+r"(oh[3]),
                        "+r"(oh[4]), "+r"(oh[5]), "+r"(oh[6]), "+r"(oh[7]),
                        "+r"(lh[0]), "+r"(lh[1]) :: "memory");
    };
    auto scaleAccH = [&](__half2 c0, __half2 c1) {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0));
        oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1));
      }
      lh[0] = asU32(__hmul2(asH2(lh[0]), c0));
      lh[1] = asU32(__hmul2(asH2(lh[1]), c1));
    };

    auto loadQK = [&](int t, int s, uint32_t phIn, auto& S, auto width) {
      constexpr int N = decltype(width)::value;
      const uint32_t bt = su(smem) + L::O_BIAS + (uint32_t)(wq * TILES + t) * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < N / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bt + q6bOff[nb >> 1]);
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      barWait(full + s, phIn & 1u);
      fenceR(S);
      wgFence();
      constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
      const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)STAGE_BYTES >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
      else                   { mmaS(S, qa[0], kd0);     mmaS(S, qa[1], kd1); }
      wgCommit();
    };
    uint32_t carry[BK / 4];
    auto stepPipe = [&](int t, auto width, auto nextWidth, auto firstTag) {
      constexpr int N = decltype(width)::value;
      constexpr int N2 = decltype(nextWidth)::value;
      constexpr int FIRST_MODE = decltype(firstTag)::value;
      uint32_t S[N / 4];
#pragma unroll
      for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
      const int s = curS;
      uint64_t* const relBar = empty + s;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (FIRST_MODE != 1) {
          if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (FIRST_MODE != 1) {
          if (FIRST_MODE == 0 || t > 0) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            scaleAccH(__low2half2(sch), __high2half2(sch));
          }
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
        peaks = cNew;
      }
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      constexpr uint32_t VD_DN = (64u << 16) - 64u;
      const uint32_t vMin = (start - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
      const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
      fenceAcc();
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      auto doExpP = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      };
      auto issueOLP = [&](int kk) {
        const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
        mmaOLH(lh, oh, S + 4 * kk, vd);
      };
      doExpP(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doExpP(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doExpP(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doExpP(std::integral_constant<int, 3>{});
      wgFence();
      issueOLP(0);
      if constexpr (N >= 32) issueOLP(1);
      if constexpr (N >= 48) issueOLP(2);
      if constexpr (N >= 64) issueOLP(3);
      wgCommit();
      if constexpr (N2 > 0) {
        if constexpr (FIRST_MODE == 1) {
          if (k == 0) {
            barWait(bBar, 0);
            const int tailLive = n - (TILES - 1) * BK;
            if (tailLive < 16) {
#pragma unroll 1
              for (int tq = 0; tq < 2; ++tq) {
                uint8_t* bt = smem + L::O_BIAS + (tq * TILES + (TILES - 1)) * BIAS_B;
#pragma unroll 1
                for (int idx = tid; idx < BQ * 16; idx += R * 128) {
                  const int r = idx >> 4, c = idx & 15;
                  if (c >= tailLive) {
                    const int sw = ((c >> 3) ^ (r & 7)) << 4;
                    *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
                  }
                }
              }
              asm volatile("barrier.cta.sync 3, 512;\n" ::: "memory");
            }
          }
        }
        int nxtS = curS; uint32_t nxtPh = curPh;
        adv1(nxtS, nxtPh);
        uint32_t next[N2 / 4];
        loadQK(t + 1, nxtS, nxtPh, next, nextWidth);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        wgWait0();
        fenceR(next);
#pragma unroll
        for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        adv1(curS, curPh);
      }
    };
    loadQK(0, curS, curPh, carry, std::integral_constant<int, BK>{});
    wgWait0();
    fenceR(carry);
    stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{});
#pragma unroll 1
    for (int t = 1; t < TILES - 2; ++t)
      stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{});
    stepPipe(TILES - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
    stepPipe(TILES - 1, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});

    const int i0 = q0 + wiw * 16 + g, i1 = i0 + 8;
    if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
      atomicExch(&LF_FL_PVOVF, 1u);
    const float inv0 = p.outSc / __low2float(asH2(lh[0]));
    const float inv1 = p.outSc / __low2float(asH2(lh[1]));
    uint32_t hBad = 0u;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float inv = side ? inv1 : inv0;
      const int i = q0 + wiw * 16 + side * 8 + g;
      uint32_t r[4];
      uint32_t m = expCarry2(lh[side]);
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const uint32_t hw = oh[2 * e4 + side];
        m |= expCarry2(hw);
        const float2 fv = __half22float2(asH2(hw));
        const half2 h2 = __floats2half2_rn(fv.x * inv - p.vsub, fv.y * inv - p.vsub);
        r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
      }
      if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad = 1u;
      if (p.out8) {
        if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) hBad = 1u;
        uint16_t b[4];
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
        const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
        const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
        const uint32_t K = (tig & 1) ? B : A;
        const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
        if (live && i < n) {
          const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
          const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + off8) = out8;
        }
      } else {
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
        }
      }
    }
    if (hBad) atomicExch(&LF_FL_PVOVF, 1u);
  }
#endif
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
// 2Q Resident bias for 193..256 16-bit (4 tiles, e.g. L=200): NO_GATE, NST=4, QSLOTS=2, BIG_PROD PIPE=2, PEAKS, MASK_BIAS, LAST=16/32/48/64, PDL.
template <int LAST>
inline void shortBias200(const Params& p, unsigned blocks) {
  static const int s200Pipe = getenv("AF3_FL_200_PIPE") ? atoi(getenv("AF3_FL_200_PIPE")) : 2; // 0/1/2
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
  static const int s200Pipe = getenv("AF3_FL_200_PIPE") ? atoi(getenv("AF3_FL_200_PIPE")) : 2;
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
// R=4 rows x TQ=2 query tiles (6 KiB/unit vs 8 KiB/unit QQ/longBias and 10 KiB/unit 4x1: -25%..-40% TMA bytes, -50% bias traffic).
// Each of the 4 consumer WGs owns 1 row and processes 2 query tiles in turn against the same K/V stage; Q is loaded 64B-swizzled
// via p.mq8, scaled in-place in SMEM, and read via SS WGMMA so 2 accumulators fit inside setmaxnreg 32/112 (480<=480 pool).
// Branchless odd-QT support (ChatGPT): when q0 + BQ >= n, producer loads q1 = q0 (valid Q/bias) and consumer's existing i < n
// writeOut guard suppresses the dummy Q1 output -> zero C7511, zero R2UR, full wait1 overlap, and uniform 132-CTA load balance.
#ifndef AF3_BS16
#define AF3_BS16 1   // (gemini: bias-stationary EF24 quads in streamRows16_4x2K and streamRows16_4x4K LAST 48/64 [full-hold !SPLIT, half-hold SPLIT]; 0 = pre-C147 layout)
#endif
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool PV_HACC = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 2;
  constexpr bool P6 = (EXP_FMA == 28);
  constexpr int EF = P6 ? 24 : EXP_FMA;
  constexpr int KV_ROW = BK * D * 4;              // 8192 B (4096 K + 4096 V)
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;    // 49152 B/stage (2 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 16384 B (4 rows x 64x32 half)
  constexpr int Q_PAIR = 2 * Q_TILE;              // 32768 B (2 query tiles x 4 rows)
  constexpr int O_ONES = NST * STG;               // 147456
  constexpr int O_Q = O_ONES + 2048;              // 149504
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 215040
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 215120 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((PV_HACC && EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int sm = (int)p.rotMode;
    int b;
    if (sm == 0) b = (int)blockIdx.x;
    else if (sm == 1) b = (int)blockIdx.x ^ (k & 1);
    else {
      const uint32_t t = (uint32_t)((int)blockIdx.x + k * (sm == 2 ? 1 : 3));
      b = (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
    }
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
    const int qi = item - (int)grp * qtp;
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    q0 = qi * (2 * BQ);
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        constexpr bool BS4X2_P = (PV_HACC && EF == 24 && AF3_BS16);
        const uint32_t qOff = (p.q8_16 && !(BS4X2_P && !ODD_SOLO)) ? (uint32_t)(Q_TILE / 2) : 0u;
        const uint32_t qB   = p.q8_16 ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? qB : (2u * qB));
          tma3(dst + qOff, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE + qOff, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, 2u * qB);
          tma3(dst + qOff,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE + qOff, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 4096u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  uint32_t u = 0;
  // (EF24 16-bit) the thread's pvOvf verdict, OR-ed over its items in writeOut and raised by ONE atomic after the item loop
  // instead of a test, branch and atomic per item and side. Same tests, same live-row guard: the same verdict.
  uint32_t ovfAny = 0u;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Off = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 4096u;
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    // Scale 64B-swizzled Q in-place (bit-exact to flash90K) and fence generic->async proxy for SS WGMMA.
    auto scaleQTile = [&](uint32_t byteOff) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    auto writeOut = [&](int rOff, int qOff, const PVAcc<PV_HACC>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + rOff < p.rows;
      const float inv0 = acc.inv(0, PV_HACC ? p.outSc : 1.f), inv1 = acc.inv(1, PV_HACC ? p.outSc : 1.f);
      // (EF24) the per-item test as bits: acc.overflowed(side) (l and o exponent carries), the four output words' exponent carries,
      // !isfinite(inv) and the side's rescale reject, OR-ed into ovfAny; bit 15 or 31 set <=> the per-item test would have fired.
      auto noteOvf = [&](const uint32_t (&r)[4], int side, float inv, uint32_t ovfBad) __attribute__((always_inline)) {
        if constexpr (PV_HACC && EF == 24) {
          uint32_t m = (acc.l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
          for (int et = 0; et < 4; ++et) m |= ((acc.o[2 * et + side] & 0x7c007c00u) + 0x04000400u) | expCarry2(r[et]);
          ovfAny |= m | (ovfBad & (side ? 0x80000000u : 0x00008000u)) | (isfinite(inv) ? 0u : 0x00008000u);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (p.out8) {
          uint16_t b[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[et]) : "r"(r[et]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + rOff) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            if constexpr (PV_HACC) {
              if constexpr (EF == 24) {
                noteOvf(r, side, inv, ovfBad);
              } else if (acc.overflowed(side) || ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) {
                atomicExch(p.pvOvf, 1u);
              }
            } else {
              if ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
            }
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + rOff) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            if constexpr (PV_HACC) {
              if constexpr (EF == 24) {
                noteOvf(r, side, inv, ovfBad);
              } else if (acc.overflowed(side) || ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) {
                atomicExch(p.pvOvf, 1u);
              }
            } else {
              if ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
            }
          }
        }
      }
    };
    auto loadQ8Row = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
      const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
        e[rr] = *reinterpret_cast<const uint2*>(src + off);
      }
    };
    auto storeQ8Row = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
      uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        uint32_t h0, h1, h2, h3;
        asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
        asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
        const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
        *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        if (p.q8_16) {
          const uint32_t tb0 = O_Q + (uint32_t)qSlot * Q_PAIR;
          uint2 e0[2];
          loadQ8Row(e0, tb0, wg);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row(e0, tb0, wg);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        } else if (!p.qPre) {       // (QH: the tile is as TMA left it - nothing written, so no fence and no barrier)
          scaleQTile(q0Off);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        }
        const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
        PVAcc<PV_HACC> as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t bFoldS = 0u, ovfBadS = 0u;
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail_SS(S, qd0_0, kd0); mmaSTail_SS(S, qd0_1, kd1); }
          else if constexpr (N == 32) { mmaSHalf_SS(S, qd0_0, kd0); mmaSHalf_SS(S, qd0_1, kd1); }
          else if constexpr (N == 48) { mmaS48_SS(S, qd0_0, kd0); mmaS48_SS(S, qd0_1, kd1); }
          else { mmaS_SS(S, qd0_0, kd0); mmaS_SS(S, qd0_1, kd1); }
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (EF == 24 && PV_HACC) {
            softmaxPV192s<IS_FIRST, N, true, P6, true>(s, S, as, ps, ts, bFoldS, ovfBadS, startBaseS, startStepS, p.use195 ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && p.use195);
            return;
          }
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(ts)) | __hgt2_mask(x1, __high2half2(ts)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
            both = __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
              as.scale(c0s, c1s);
            }
            const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          as.fence();
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
            S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
            S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
            S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            as.mma(S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u % NST);
        uint32_t curPh = (u / NST) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(wg, q0, as, ovfBadS);
        continue;
      }
    }
    constexpr bool BS4X2 = (PV_HACC && EF == 24 && AF3_BS16);
    if (p.q8_16 && !(BS4X2 && !ODD_SOLO)) {
      const uint32_t tb0 = O_Q + (uint32_t)qSlot * Q_PAIR;
      uint2 e0[2], e1[2];
      loadQ8Row(e0, tb0, wg);
      loadQ8Row(e1, tb0 + Q_TILE, wg);
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      storeQ8Row(e0, tb0, wg);
      storeQ8Row(e1, tb0 + Q_TILE, wg);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
    } else if (!p.q8_16 && !p.qPre) {       // (QH)
      scaleQTile(q0Off);
      scaleQTile(q0Off + Q_TILE);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (BS4X2) asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
      else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    const int bsTq = BS4X2 ? (wg >> 1) : 0;
    const int rA = BS4X2 ? ((wg & 1) * 2) : wg;
    const int rB = BS4X2 ? (rA + 1) : wg;
    const uint32_t qAAddr = BS4X2 ? __shfl_sync(~0u, smBase + O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 4096u, 0) : q0Addr;
    const uint32_t qBAddr = BS4X2 ? (qAAddr + 4096u) : q1Addr;
    const uint64_t qd0_0 = desc64(qAAddr), qd0_1 = desc64(qAAddr + 32u);
    const uint64_t qd1_0 = desc64(qBAddr), qd1_1 = desc64(qBAddr + 32u);
    const uint32_t kAStage = BS4X2 ? __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + rA * KV_ROW), 0) : k0Stage;
    const uint32_t kBStage = BS4X2 ? (kAStage + KV_ROW) : k0Stage;
    const uint32_t kdALo = (uint32_t)desc64(kAStage), kdBLo = (uint32_t)desc64(kBStage);
    const uint32_t vAStage = kAStage + 4096u, vBStage = kBStage + 4096u;
    const uint32_t startBaseA = BS4X2 ? __shfl_sync(~0u, (vAStage >> 4) + ((su(smem + O_ONES) - vAStage) << 12), 0) : startBaseS;
    const uint32_t startBaseB = BS4X2 ? __shfl_sync(~0u, (vBStage >> 4) + ((su(smem + O_ONES) - vBStage) << 12), 0) : startBaseS;
    PVAcc<PV_HACC> a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
    auto loadBias4x2 = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4];
        ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
    };
    auto runQK4x2 = [&](uint64_t qa0, uint64_t qa1, uint32_t kdBase, int s, uint32_t (&S)[16], auto widthTag) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint32_t kdLo = kdBase + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      if (tq == 0) barWait(full + s, ph);
      loadBias4x2(tq, t, s, S, widthTag, lastTag);
      runQK4x2(tq == 0 ? qd0_0 : qd1_0, tq == 0 ? qd0_1 : qd1_1, kd0Lo, s, S, widthTag);
    };
    auto softmaxPV = [&](int s, uint32_t vStartBase, uint32_t (&S)[16], PVAcc<PV_HACC>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EF == 24 && PV_HACC) {
        softmaxPV192s<IS_FIRST, N, true, P6, true>(s, S, acc, peaks, threshold, bFold, ovfBad, vStartBase, startStepS, p.use195 ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && p.use195);
        return;
      }
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      // Fable bit-exact SASS cut: test x0/x1 directly against threshold, moving both (2 PRMT + HMNMX2) into the rare rescale path.
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
        }
        const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = vStartBase + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    if constexpr (BS4X2) {
      // #623a (gemini, adapted from fable #622) + #1122 BIO-RAT PR #468 direct-register Q8 unpack: hold both Q rows in registers (16 regs) -> 100% register-A HGMMA_RS QK + immediate qEmpty release.
      uint32_t qRegA[2][4], qRegB[2][4];
      if (p.q8_16 && !ODD_SOLO) {
        const uint32_t qAAddr8 = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 2048u, 0);
        const uint32_t qBAddr8 = qAAddr8 + 2048u;
        const int rr = warp * 16 + (lane & 15), sw = (rr >> 2) & 1;
        const uint32_t off8 = (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw));
        uint32_t qa8[4], qb8[4];
        ldsm4x(qa8, qAAddr8 + off8);
        ldsm4x(qb8, qBAddr8 + off8);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(qEmpty + qSlot);
        unpackQ8Reg(qa8, qRegA, g, tig);
        unpackQ8Reg(qb8, qRegB, g, tig);
        fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
      } else {
        const int rr = warp * 16 + (lane & 15);
        const int sw = (rr >> 1) & 3;
        ldsm4x(qRegA[0], qAAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegA[1], qAAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegB[0], qBAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
        ldsm4x(qRegB[1], qBAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(qEmpty + qSlot);
        fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
      }
      auto runQK4x2_RS = [&](const uint32_t (&qReg)[2][4], uint32_t kdBase, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        fenceR(S); wgFence();
        const uint32_t kdLo = kdBase + (uint32_t)s * (STG >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        if constexpr (N == 16) { mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[0], kd0); mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[1], kd1); }
        else if constexpr (N == 32) { mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[0], kd0); mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[1], kd1); }
        else if constexpr (N == 48) { mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[0], kd0); mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[1], kd1); }
        else { mmaS(S, qReg[0], kd0); mmaS(S, qReg[1], kd1); }
        wgCommit();
      };
      auto runStepBS = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext) {
        constexpr int N = decltype(curW)::value;
        const int curS = (int)(u % NST);
        const uint32_t curPh = (u / NST) & 1u;
        uint32_t carry[16], next[16];
        barWait(full + curS, curPh);
        loadBias4x2(bsTq, t, curS, carry, curW, curLast);
#pragma unroll
        for (int i = 0; i < N / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(carry[i]));
        runQK4x2_RS(qRegA, kdALo, curS, carry, curW);
        runQK4x2_RS(qRegB, kdBLo, curS, next, curW);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(carry);
        softmaxPV(curS, startBaseA, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next);
        softmaxPV(curS, startBaseB, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        wgWait0();
        fenceR(carry); fenceR(next); a0.fence(); a1.fence();
        if (lane == 0) barArrive(empty + curS);
      };
      runStepBS(0, std::true_type{}, W64, std::false_type{}, std::true_type{});
      ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t, ++u)
        runStepBS(t, std::false_type{}, W64, std::false_type{}, std::true_type{});
      runStepBS(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{});
      ++u;
      writeOut(rA, q0 + bsTq * BQ, a0, ovfBad0);
      writeOut(rB, q0 + bsTq * BQ, a1, ovfBad1);
    } else {
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST);
      uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0();
      fenceR(carry);
      auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, startBaseS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0();
        fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) {
          if (lane == 0) barArrive(qEmpty + qSlot);
        }
        softmaxPV(curS, startBaseS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0();
          fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0();
          fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
      ++u;
      runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
      ++u;
      writeOut(wg, q0,      a0, ovfBad0);
      writeOut(wg, q0 + BQ, a1, ovfBad1);
    }
  }
  if constexpr (PV_HACC && EF == 24) {
    if (ovfAny & 0x80008000u) atomicExch(p.pvOvf, 1u);
  }
#endif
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
// 16-bit R=4 rows x TQ=3 query tiles (enabled by PV_HACC: S(16) + 3*PVAcc<true>(30) = 46 regs < 56 FP32 4x2).
// NST=3, QSLOTS=1, 223,296 B SMEM; decomposes qt1 = 3*nTrip + 2*nPair (zero dummy tiles, -20%..-30% KV passes across 600..1400).
template <int LAST, bool ROW_HEADS, int EXPF = 16>
__global__ void __launch_bounds__(640, 1) streamRows16_4x3K(const __grid_constant__ Params p) {
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195;
  constexpr int EXPF_B = EXPF % 2000;
  constexpr bool QPK = (EXPF_B >= 400);
  constexpr bool BT  = (((EXPF_B % 400) / 200) != 0);
  constexpr int EF_RAW = EXPF_B % 200;
  constexpr int EXP_FMA = EF_RAW % 100; constexpr bool FZ = EF_RAW >= 100;   // (#756: see flFrozen16 / flFrozen8)
  constexpr bool U195 = !FZ_NO195;
  // (#1230) q8_16, out8 and no qBias are literals too in a frozen instance (flFrozen16 tests them)
  constexpr bool FZO = FZ;
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 1;
  constexpr bool P6 = (EXP_FMA == 28);
  constexpr int EF = P6 ? 24 : EXP_FMA;
  constexpr int KV_ROW = BK * D * 4;               // 8192 B (4096 K + 4096 V)
  constexpr int STG = 3 * BIAS_B + 4 * KV_ROW;     // 57344 B/stage (3 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;           // 16384 B (4 rows x 64x32 half)
  constexpr int Q_TRIPLE = 3 * Q_TILE;             // 49152 B (3 query tiles x 4 rows)
  constexpr int O_ONES = NST * STG;                // 172032
  constexpr int O_Q = O_ONES + 2048;               // 174080
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 223232
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 223296 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows16_4x3K smem");
  const int KVF = SPARSE ? 0 : ((EF_RAW == 128 && LAST == 32) ? 1 : FZ ? 0 : (int)p.kvf);   // (#807, KITE / ANaka: 800 tokens: the next item's first stage before the wait for its query slot; EF_RAW covers both stock 128 and #802 328/528/728)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  auto wrSpMeta = [&](int slot, uint32_t v) __attribute__((always_inline)) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(su(spMeta + slot)), "r"(v) : "memory");
  };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? U195 : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EXP_FMA == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    uint32_t grp;
    int qi;
    if (k < p.tailP) {
      const int rm = (int)p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = __umulhi((uint32_t)item + 1u, p.invQ);
      qi = item - (int)grp * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = __umulhi((uint32_t)D + 1u, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D - (int)loc * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = __umulhi((uint32_t)rr + 1u, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
      h = (int)grp - rg * heads; row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    if (row0 >= p.rows) {
      const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      uint32_t mPad = 7u;
      if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
      return mPad & padFull;
    }
    const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
    const bool isRg4 = (buf[0] == 2u);
    const int qt0 = q0 >> 6;
    const int nq = isPair ? 2 : 3;
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
    }
    if constexpr (LAST < 64) { m |= (1u << (tiles - 1)); }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // (fable #673, as in streamRows16_4x4K: keep the bias plane in L2 while the K / V stream passes)
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
      if ((FZ ? 1 : p.bHint)) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      } else {
        tma3(dst, m, bar, c0, c1, c2);
      }
    };
    if ((tid & 127) == 0) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        uint32_t spRem = 0u;
        if constexpr (SPARSE) { spRem = getItemMask(q0, row0, h, isPair); }     // (fable #1255: read the mask before the wait for the query slot)
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          wrSpMeta(0, ((uint32_t)__popc(spRem) << 1) | ((spRem >> (tiles - 1)) & 1u));
        }
        const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
        const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
        const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        barExpect(qFull, isPair ? (2u * qB) : (3u * qB));
        tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,      qR0);
        tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0);
        if (!isPair) tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = SPARSE ? (__ffs(spRem) - 1) : kvPre; SPARSE ? (spRem != 0u) : (t < tiles);
             spRem &= (spRem - 1u), t = SPARSE ? (__ffs(spRem) - 1) : (t + 1), ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3B(st,          &p.mb, full + s, BT ? q0          : t * BK, BT ? t * BK : q0,          h);
          tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ)   : t * BK, BT ? t * BK : (q0 + BQ),   h);
          if (!isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : t * BK, BT ? t * BK : (q0 + 2 * BQ), h);
          loadKv4(st + 3 * BIAS_B, p, full + s, h, t, row0);
        }
        kvPre = 0;
        if constexpr (!SPARSE) {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if (KVF > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
            const int lim = KVF < NST - 1 ? KVF : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3B(st,          &p.mb, full + s, BT ? q0n          : pre * BK, BT ? pre * BK : q0n,          hn);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ)   : pre * BK, BT ? pre * BK : (q0n + BQ),   hn);
              if (!pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : pre * BK, BT ? pre * BK : (q0n + 2 * BQ), hn);
              loadKv4(st + 3 * BIAS_B, p, full + s, hn, pre, row0n);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t bBase0 = BT ? smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                             : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  constexpr bool USE_BS16_4X3 = (
#if !defined(AF3_BS16) || AF3_BS16
    true
#else
    false
#endif
    && EF == 24);
  static_assert(!BT || USE_BS16_4X3, "4x3 BT requires bias-stationary (AF3_BS16)");
  const uint32_t q0Off = USE_BS16_4X3 ? 0u : (O_Q + (uint32_t)wg * 4096u);
  const uint32_t q0Addr = USE_BS16_4X3 ? 0u : __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = USE_BS16_4X3 ? 0u : (q0Addr + Q_TILE), q2Addr = USE_BS16_4X3 ? 0u : (q0Addr + 2u * Q_TILE);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + (USE_BS16_4X3 ? 0 : wg * KV_ROW)), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint64_t qd0_0 = USE_BS16_4X3 ? 0ull : desc64(q0Addr), qd0_1 = USE_BS16_4X3 ? 0ull : desc64(q0Addr + 32u);
  const uint64_t qd1_0 = USE_BS16_4X3 ? 0ull : desc64(q1Addr), qd1_1 = USE_BS16_4X3 ? 0ull : desc64(q1Addr + 32u);
  const uint64_t qd2_0 = USE_BS16_4X3 ? 0ull : desc64(q2Addr), qd2_1 = USE_BS16_4X3 ? 0ull : desc64(q2Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      return (int)(__shfl_sync(~0u, rdSpMeta(0), 0) >> 1);
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      return (__shfl_sync(~0u, rdSpMeta(0), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if ((SPARSE || FZO) ? false : p.qBias != nullptr) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    if ((FZO ? true : p.q8_16)) {
      auto loadQ8Row3 = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
          e[rr] = *reinterpret_cast<const uint2*>(src + off);
        }
      };
      auto storeQ8Row3 = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          uint32_t h0, h1, h2, h3;
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
          const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
          *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
        }
      };
      uint2 e0[2], e1[2], e2[2];
      loadQ8Row3(e0, O_Q, wg);
      loadQ8Row3(e1, O_Q + Q_TILE, wg);
      if (!isPair) loadQ8Row3(e2, O_Q + 2u * Q_TILE, wg);
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      storeQ8Row3(e0, O_Q, wg);
      storeQ8Row3(e1, O_Q + Q_TILE, wg);
      if (!isPair) storeQ8Row3(e2, O_Q + 2u * Q_TILE, wg);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
    } else if (!(FZ ? true : p.qPre)) {       // (QH)
      if constexpr (USE_BS16_4X3) {
        if (isPair) {
          const uint32_t bsTq = (uint32_t)(wg >> 1), rA = (uint32_t)((wg & 1) * 2);
          scaleQTile(O_Q + bsTq * Q_TILE + rA * 4096u);
          scaleQTile(O_Q + bsTq * Q_TILE + (rA + 1u) * 4096u);
        } else {
          const uint32_t tqA = (wg < 2) ? 0u : 2u, rA0 = (uint32_t)((wg & 1) * 2);
          scaleQTile(O_Q + tqA * Q_TILE + rA0 * 4096u);
          scaleQTile(O_Q + tqA * Q_TILE + (rA0 + 1u) * 4096u);
          scaleQTile(O_Q + Q_TILE + (uint32_t)wg * 4096u);
        }
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        if (!isPair) scaleQTile(q0Off + 2u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    auto writeOutRow = [&](int rowIdx, int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      const bool live = rowIdx < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (FZO ? true : p.out8) {
          uint16_t b[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[et]) : "r"(r[et]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side)) | expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3]);
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      writeOutRow(row0 + wg, qOff, acc, ovfBad);
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (USE_BS16_4X3) {
      constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
      auto loadBiasT = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
        auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
          uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
          S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
        };
        const uint32_t b0Addr = bBase0 + bStg;
        loadB(0, b0Addr);
        if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
        if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
        if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      };
      auto issueQKT = [&](uint32_t qaLo, int r, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        const uint64_t qa0 = KD_HI | (uint64_t)qaLo, qa1 = KD_HI | (uint64_t)(qaLo + 2u);
        if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
        else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
        else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
        else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
        wgCommit();
      };
      auto softmaxPVT = [&](int cellIdx, int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                            __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                            auto firstTag, auto widthTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = decltype(widthTag)::value;
        const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        // (fable: the step's PV descriptors as ONE 64-bit base plus positive constants. The low word of chunk kk is
        // start + kk x (64 - (64 << 16)): address field up, ones-plane LBO field down, both 14 bits, so every word is below 2^30.
        // The base is the last chunk's word, masked to those 30 bits (a no-op on the value); ptxas then sees that the high word
        // never changes and emits one UIADD3.64 a product in place of a 32-bit add and a re-materialised high word. Same values.)
        constexpr uint32_t VD_DN = (64u << 16) - 64u;
        const uint32_t vMin = (sBaseR + (uint32_t)s * startStepS - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        }
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
          acc.mma(S + 4 * kk, vd);
        }
        wgCommit();
      };
      // (#513, chatgpt's step / fable's build: a triple's second cell fused with the middle row's Q K^T, full steps only. Once
      // the second row's logits are usable, PV0 is the only group in flight; it is retired after the peak check (not after PV1's
      // commit), the middle row's bias is asked for (LDSM into C, the registers PV0 read) before the 16 exponential words, and
      // the four PV1 products go out with the two Q K^T products of the middle row in ONE commit. The same products on the same
      // operands, each accumulator's order unchanged: the same bytes. One fewer commit and fence a step; one wait 1 becomes a wait 0.)
      auto softmaxPVT1F = [&](int t, int r, int s, uint32_t (&S)[16], uint32_t (&C)[16], PVAcc<true>& accPrev, PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfPack, uint32_t qbLo, int rB,
                              auto firstTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = 64, cellIdx = 1;
        const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        wgWait0(); fenceR(C); accPrev.fence();                 // (PV0 retired: C and the first row's accumulator are free)
        loadBiasT(1, t, s, C, W64, std::false_type{});
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        constexpr uint32_t VD_DN = (64u << 16) - 64u;
        const uint32_t vMin = (sBaseR + (uint32_t)s * startStepS - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        }
        fenceR(C); wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
          acc.mma(S + 4 * kk, vd);
        }
        const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)rB * (KV_ROW >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        const uint64_t qa0 = KD_HI | (uint64_t)qbLo, qa1 = KD_HI | (uint64_t)(qbLo + 2u);
        mmaS_SS(C, qa0, kd0); mmaS_SS(C, qa1, kd1);
        wgCommit();
      };
      auto unpackOvf = [&](uint32_t ovfPack, int c) __attribute__((always_inline)) -> uint32_t {
        uint32_t m = 0u;
        if (ovfPack & (1u << (2 * c))) m |= 0x00008000u;
        if (ovfPack & (2u << (2 * c))) m |= 0x80000000u;
        return m;
      };
      if (isPair) {
        // BS16-2: bias-stationary 4x2 pairs (each WG owns 2 rows of 1 Q-tile sharing biasA; 50% fewer bias LDSMs)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int bsTq = wgU >> 1, rA = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 4096u, 0)), 0);
        PVAcc<true> a0{}, a1{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(bsTq, 0, curS, carry, W64, std::false_type{});
        auto runStep2BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          constexpr int N = decltype(curW)::value;
#pragma unroll
          for (int i = 0; i < N / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(biasA[i]) : "r"(carry[i]));
          issueQKT(qdA0Lo, rA, curS, carry, curW);
          issueQKT(qdA0Lo + (4096u >> 4), rA + 1, curS, biasA, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
          softmaxPVT(1, rA + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(carry); a0.fence();
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(bsTq, tNxtArg, nxtS, carry, nxtW, nxtLast);
            wgWait0(); fenceR(biasA); a1.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); fenceR(biasA); a0.fence(); a1.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep2BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep2BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep2BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep2BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep2BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep2BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep2BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep2BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        writeOutRow(row0 + rA,     q0 + bsTq * BQ, a0, unpackOvf(ovfPack, 0));
        writeOutRow(row0 + rA + 1, q0 + bsTq * BQ, a1, unpackOvf(ovfPack, 1));
      } else {
        // BS16-3: bias-stationary 4x3 triples (each WG owns 2 rows of q0/q2 [shared biasA] + 1 row of q1; 33% fewer bias LDSMs)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 4096u, 0)), 0);
        const uint32_t qdBLo  = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 4096u, 0)), 0);
        PVAcc<true> a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f);
        __half2 thresh1 = __float2half2_rn(-65504.f);
        __half2 thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(tqA, 0, curS, biasA, W64, std::false_type{});
        auto runStep3BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          constexpr int N = decltype(curW)::value;
#pragma unroll
          for (int i = 0; i < N / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasA[i]));
          issueQKT(qdA0Lo, rA0, curS, carry, curW);
          issueQKT(qdA0Lo + (4096u >> 4), rA0 + 1, curS, biasA, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA0, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          if constexpr (N == 64 && !decltype(curLast)::value) {
            softmaxPVT1F(t, rA0 + 1, curS, biasA, carry, a0, a1, thresh1, bFold1, ovfPack, qdBLo, wgU, firstTag);
          } else {
            softmaxPVT(1, rA0 + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(carry); a0.fence();
            loadBiasT(1, t, curS, carry, curW, curLast);
            issueQKT(qdBLo, wgU, curS, carry, curW);
          }
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
          softmaxPVT(2, wgU, curS, carry, a2, thresh2, bFold2, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(tqA, tNxtArg, nxtS, biasA, nxtW, nxtLast);
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep3BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep3BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep3BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep3BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep3BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep3BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        writeOutRow(row0 + rA0,     q0 + tqA * BQ, a0, unpackOvf(ovfPack, 0));
        writeOutRow(row0 + rA0 + 1, q0 + tqA * BQ, a1, unpackOvf(ovfPack, 1));
        writeOutRow(row0 + wg,      q0 + BQ,       a2, unpackOvf(ovfPack, 2));
      }
    } else {
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = (tq == 0) ? qd0_0 : ((tq == 1) ? qd1_0 : qd2_0);
      const uint64_t qa1 = (tq == 0) ? qd0_1 : ((tq == 1) ? qd1_1 : qd2_1);
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EF == 24) {
        softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EXP_FMA == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    if (isPair) {
      PVAcc<true> a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep2(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep2(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        runStep2(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        runStep2(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
      } else {
        runStep2(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep2(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep2(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep2(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1);
    } else {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    }
    }
  }
#endif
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
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        if constexpr (((EF % 400) / 200) != 0) ++BIAST16_LAUNCHES;
        return;
      }
      if constexpr ((EF % 200) == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x3K<LAST, decltype(rhTag)::value, flFz(EF) + 4000>;
        constexpr size_t SMEM_SP = SMEM + 64;
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
// (claude, ChatGPT #154) 4 rows x 4 query tiles: streamRows16_4x3K with a fourth tile, NST=2 (64 KiB stages)
// (fable, #333 for 16-bit: BT = the column producer's bias is stored [h][key][query] - tiles fetched with the two coordinates
// exchanged and read by ldmatrix.trans, as streamRows8_4x4K's BT form does)
// (fable, ChatGPT #676: HPAIR = the row-major items with heads 0 + 1 in one sweep over the row groups and 2 + 3 in the next - same
// (row group, head, query tile) items, other order; a wave then holds two heads' bias and K / V instead of four. Host: headPairOn)
template <int LAST, bool ROW_HEADS, int EXPF = 16, bool SPLIT = false, bool BT = false, bool HPAIR = false, bool QPK = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p) {
  constexpr bool FZ_NO195 = (EXPF >= 4000 && EXPF < 5000);
  constexpr bool SPARSE = (EXPF >= 2000 && EXPF < 3000) || FZ_NO195;
  constexpr int EXPF_B = EXPF % 2000;
  constexpr bool Q6_OPT = (EXPF_B >= 200);
  constexpr int EF_RAW = EXPF_B % 200;
  constexpr int EXP_FMA = EF_RAW % 100; constexpr bool FZ = EF_RAW >= 100;   // (#756: see flFrozen16 / flFrozen8)
  constexpr bool U195 = !FZ_NO195;
  // (#1230) q8_16, out8 and no qBias are literals too in a frozen instance (flFrozen16 tests them);
  // not in <48, no ROW_HEADS>: there ptxas would serialise the products (C7512, 52 waits -> 161)
  constexpr bool FZO = FZ && !(LAST == 48 && !ROW_HEADS);
#if LF_FL90
  static_assert(!HPAIR || (ROW_HEADS && !SPLIT && (EXP_FMA == 24 || EXP_FMA == 28)), "HPAIR: the plain row-major EF24 body only");
  constexpr bool P6 = (EXP_FMA == 28 || EXP_FMA == 30);
  constexpr bool P8 = (EXP_FMA == 26 || EXP_FMA == 30);
  static_assert(!Q6_OPT || (ROW_HEADS && !SPLIT && LAST == 48 && P6), "Q6_OPT: ROW_HEADS LAST48 P6 only");
  constexpr int EF = (P8 || P6) ? 24 : EXP_FMA;
  constexpr int D = 32, NST = 2, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;               // 8192 B (4096 K + 4096 V)
  constexpr int STG = (P8 ? 6 : 4) * BIAS_B + 4 * KV_ROW; // 81920 B (P8: 2B+KVB/2B+KVA) or 65536 B
  constexpr int Q_TILE = 4 * BQ * D * 2;           // 16384 B (4 rows x 64x32 half)
  constexpr int Q_TRIPLE = 4 * Q_TILE;             // 65536 B (4 query tiles x 4 rows; name kept)
  constexpr int O_ONES = NST * STG;                // 163840 (P8) or 131072
  constexpr int O_Q = O_ONES + 2048;               // 165888 (P8) or 133120
  // (claude #788: the bias-stationary SPLIT body, 16 query tiles = quads only, warpgroup wg of a quad reads query tile wg alone. Tiles 0 / 1 have
  //  two banks, tiles 2 / 3 one, each half with its own barriers: the next item's tiles 0 / 1 land while this item runs.
  //  The tail's triples (split16Item) read across the halves: all four warpgroups wait for both and release both, 16 arrivals a half
  //  either way - a quad's eight warps arrive with 2)
  constexpr bool Q6 = (SPLIT || Q6_OPT) && EF == 24 && LAST == 48 && AF3_BS16;
  constexpr bool QUAD_Q6 = SPLIT && Q6 && ROW_HEADS && P6;   // (#957g: pure-quad Q6 + runStep4P at qt1=16, 0 dummy tiles, REG 96, STACK 0)   // (Zhen Cao: only the bias-stationary body releases the three banks)
  // (#786: the next step's bias before a step's last softmax, as in the 8-bit kernel. ptxas serialises the LAST 64 and the query-major bodies
  //  with it, C7512; with Q6 the two spill 24 B and lose)
  constexpr bool EARLY_B = ROW_HEADS && LAST == 48 && !SPLIT;
  constexpr int O_BARS = O_Q + (Q6 ? 6 * Q_TILE : QSLOTS * Q_TRIPLE);  // 231424 (P8, Q6) or 198656
  constexpr int NQB = Q6 ? 3 : QSLOTS;                                 // (Q6: lo bank 0, lo bank 1, hi)
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * NQB) * 8; // 231472 (P8), 231504 (Q6) or 198704 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + NQB;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  auto wrSpMeta = [&](int slot, uint32_t v) __attribute__((always_inline)) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(su(spMeta + slot)), "r"(v) : "memory");
  };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  // (claude, #154) quads, then triples: qt1 = 4 nQuad + 3 nTrip (below: nTrip = the QUAD count, nPair = the TRIPLE
  // count, isPair = a triple item - the 4x3 names kept so the diff stays small)
  const int nPair = (4 - (qt1 % 4)) % 4;
  const int nTrip = (qt1 - 3 * nPair) / 4;
  const int qtp = nTrip + nPair;
  // (Fable dual-warp TMA law + ChatGPT single-mbarrier count=2): separate cold bias / hot KV / Q onto 3 producer warps
  // for EXP_FMA==24 at n>=1152 (16a 1200/1400); EXP_FMA!=24 (plain 16b) stays single-warp byte-identical.
  constexpr bool MULTI_PROD = (EF == 24 && (LAST == 16 || LAST == 48 || LAST == 64 || ((ROW_HEADS || P8) && LAST == 32)));
  const bool multiProd = MULTI_PROD && (LAST == 64 || Q6_OPT || p.mProd);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, multiProd ? 2 : 1); barInit(empty + s, 16); }
    if constexpr (Q6) { for (int b = 0; b < 3; ++b) { barInit(qFull + b, 1); barInit(qEmpty + b, 16); } }
    else { barInit(qFull, 1); barInit(qEmpty, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? U195 : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EF == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    if constexpr (P8) {
      const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = p.rows / 8;
      int item;
      if (k < p.fullWaves) {
        const int rm = (int)p.rotMode;
        const uint32_t t = (uint32_t)(c + k * rm);
        const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
        item = b + k * G;
      } else {
        item = c + k * G;
        if (item >= p.items) return false;
      }
      const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
      const int qi = item - (int)grp * p8PerG8;
      int g8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { g8 = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads; }
      } else {
        h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
      if constexpr (QUAD_Q6) {
        const int item = c + k * G;
        if (item >= p.items) return false;
        const uint32_t grp = (uint32_t)(item >> 2);
        const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, p.invH);
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4 here, so item & 3 gave every CTA ONE query quarter for the whole
        //  launch; with sparse masks the quarters cost unequal work. Rotate the quartet by its row group: same items, same bytes,
        //  other owners. Sparse forms only)
        h = (int)grp - rg * heads; row0 = rg * 4; q0 = ((SPARSE ? (item - rg) : item) & 3) * (4 * BQ); isPair = false;
        return true;
      }
      return split16Item(p, k, c, G, heads, q0, row0, h, isPair);
    }
    uint32_t grp;
    int qi;
    if (k < p.tailP) {
      const int rm = (int)p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = __umulhi((uint32_t)item + 1u, p.invQ);
      qi = item - (int)grp * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = __umulhi((uint32_t)D + 1u, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D - (int)loc * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = __umulhi((uint32_t)rr + 1u, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (ROW_HEADS) {
      int rg;
      if (heads == 4) { rg = (int)(grp >> 2); h = (int)(grp & 3u); }
      else { rg = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - rg * heads; }
      row0 = rg * 4;
      if constexpr (HPAIR) {
        if (heads == 4) {
          const int x = 2 * rg + (h >> 1), u = (x >= rg4) ? 1 : 0;
          row0 = 4 * (x - u * rg4); h = 2 * u + (h & 1);
        }
      }
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    if (row0 >= p.rows) {
      const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      uint32_t mPad = 7u;
      if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
      return mPad & padFull;
    }
    const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
    const bool isRg4 = (buf[0] == 2u);
    const int qt0 = q0 >> 6;
    const int nq = (P8 && isPair) ? 2 : ((!P8 && isPair) ? 3 : 4);
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
    if constexpr (P8) {
      if (isRg4 && isPair && row0 + 4 < p.rows) {
        const uint32_t* base2 = base + heads * 32;
        m |= base2[0];
        if (qt0 + 1 < qt1) m |= base2[1];
      }
    }
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      if constexpr (P8) {
        if (isPair && row0 + 4 < p.rows) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1u << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
        }
      }
    }
    if constexpr (LAST < 64) { m |= (1u << (tiles - 1)); }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const int minPop = (buf[6] != 0u && m != fullM) ? 2 : 3;
    if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
    return m;
  };
  if (wg == 4) {
    const uint32_t spFullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    const bool spLmCfg = SPARSE ? (reinterpret_cast<const uint32_t*>(p.qBias)[6] != 0u) : false;
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // (fable #673 + tlpinney PR #97: hoist bHint out of the bias TMA loop while preserving AF3_B_HINT=0)
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, auto HT) {
      if constexpr (decltype(HT)::value) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      } else {
        tma3(dst, m, bar, c0, c1, c2);
      }
    };
    if constexpr (MULTI_PROD) {
      if (multiProd) {
        const int pt = tid & 127;
        if (pt == 0) {
          auto feedB = [&](auto HT) {
          uint32_t u = 0; int kvPre = 0;
          int q0, row0, h; bool isPair;
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
            const uint32_t bBytes = isPair ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) : (uint32_t)(4 * BIAS_B);
            uint32_t spRem0 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
            if constexpr (SPARSE) {
              if (spLmCfg && spRem0 != spFullM) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, bBytes);
                tma3B(st, &p.mv8t, full + s, BT ? (q0) : 0, BT ? 0 : (q0), h, HT);
                tma3B(st + BIAS_B, &p.mv8t, full + s, BT ? (q0 + BQ) : 0, BT ? 0 : (q0 + BQ), h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 2 * BQ) : 0, BT ? 0 : (q0 + 2 * BQ), h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 3 * BQ) : 0, BT ? 0 : (q0 + 3 * BQ), h, HT);
                ++u;
              }
            }
#pragma unroll 1
            for (int t = SPARSE ? (__ffs(spRem0) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem0 != 0u) : (t < tiles);
                 spRem0 &= (spRem0 - 1u), t = SPARSE ? (__ffs(spRem0) - 1) : (t + 1), ++u) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, bBytes);
              tma3B(st, &p.mb, full + s, BT ? (q0) : (t * BK), BT ? (t * BK) : (q0), h, HT);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ) : (t * BK), BT ? (t * BK) : (q0 + BQ), h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 2 * BQ), h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0 + 3 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 3 * BQ), h, HT);
            }
            if constexpr (!SPARSE && LAST != 64) {
              kvPre = 0;
              int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
              if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
                const uint32_t bBytesN = pairN ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) : (uint32_t)(4 * BIAS_B);
                const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
                for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                  const int s = (int)(u % NST);
                  if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                  const uint32_t st = su(smem) + (uint32_t)s * STG;
                  barExpect(full + s, bBytesN);
                  tma3B(st, &p.mb, full + s, BT ? (q0n) : (pre * BK), BT ? (pre * BK) : (q0n), hn, HT);
                  tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ) : (pre * BK), BT ? (pre * BK) : (q0n + BQ), hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 2 * BQ), hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0n + 3 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 3 * BQ), hn, HT);
                }
              }
            }
          }
          };
          if constexpr (HPAIR) feedB(std::true_type{});
          else if ((FZ ? 1 : p.bHint)) feedB(std::true_type{});
          else feedB(std::false_type{});
        } else if (pt == 32) {   // (#771: K / V are read only through wgmma, the same proxy as the TMA write: no fence -
          // but a P8 pair item's second K / V box lies where the quad before it held bias tiles 2 and 3, read with ordinary loads. #771d, Zhen Cao)
          uint32_t u = 0; int kvPre = 0;
          int q0, row0, h; bool isPair;
          constexpr uint32_t kvBytes4 = (uint32_t)(4 * KV_ROW);
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
            const uint32_t kvBytes = (P8 && isPair) ? (uint32_t)(8 * KV_ROW) : kvBytes4;
            uint32_t spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
            int spIt = 0;
            if constexpr (SPARSE) {
              if (spLmCfg && spRem32 != spFullM) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) { if (isPair) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); } }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, kvBytes);
                tma4(st + (P8 ? 6 : 4) * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + h);
                if constexpr (P8) if (isPair) tma4(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + 4 + h);
                ++u; ++spIt;
              }
            }
#pragma unroll 1
            for (int t = SPARSE ? (__ffs(spRem32) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRem32 != 0u) : (t < tiles);
                 spRem32 &= (spRem32 - 1u), t = SPARSE ? (__ffs(spRem32) - 1) : (t + 1), ++u, ++spIt) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) { if (isPair && (SPARSE ? (spIt < NST) : (t < NST))) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); } }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, kvBytes);
              loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, h, t, row0);
              if constexpr (P8) if (isPair) loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0 + 4);
            }
            if constexpr (!SPARSE && LAST != 64) {
              kvPre = 0;
              int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
              if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
                const uint32_t kvBytesN = (P8 && pairN) ? (uint32_t)(8 * KV_ROW) : kvBytes4;
                const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
                for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                  const int s = (int)(u % NST);
                  if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (P8) if (pairN) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                  const uint32_t st = su(smem) + (uint32_t)s * STG;
                  barExpect(full + s, kvBytesN);
                  loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, hn, pre, row0n);
                  if constexpr (P8) if (pairN) loadKv4(st + 2 * BIAS_B, p, full + s, hn, pre, row0n + 4);
                }
              }
            }
          }
        } else if (pt == 64) {
          int q0, row0, h; bool isPair;
          const uint32_t qDst = su(smem) + O_Q;
          const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
          const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
          if constexpr (Q6) {
            auto loLoad = [&](int k, int q0, int row0, int h, bool isPair) {   // (tiles 0 / 1 of item k into bank k & 1)
              const int b = k & 1;
              // (fable #1255: the mask comes from global memory, by now usually out of L2. Ask for it BEFORE the wait for the query slot: the
              //  read then runs under the wait in place of ~1 us at every item start. Same values, same order of everything else)
              const uint32_t mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
              if (k > 1) barWait(qEmpty + b, (uint32_t)(((k >> 1) - 1) & 1));
              if constexpr (SPARSE) {
                const bool useLm = spLmCfg && (mTmp != spFullM);
                wrSpMeta(b, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
                wrSpMeta(4 + b, useLm ? mTmp : 0u);
              }
              const uint32_t d = qDst + (uint32_t)(b * 4 * Q_TILE);
              barExpect(qFull + b, 2u * qB);
              const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
              tma3(d + qOff,          &p.mq8, qFull + b, qC0, q0,      qR0);
              tma3(d + Q_TILE + qOff, &p.mq8, qFull + b, qC0, q0 + BQ, qR0);
            };
            if (!itemAt(0, q0, row0, h, isPair)) return;
            loLoad(0, q0, row0, h, isPair);
            for (int k = 0;; ++k) {
              if (k > 0) barWait(qEmpty + 2, (uint32_t)((k - 1) & 1));
              if constexpr (SPARSE) { wrSpMeta(2, rdSpMeta(k & 1)); wrSpMeta(6, rdSpMeta(4 + (k & 1))); }
              const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
              barExpect(qFull + 2, isPair ? qB : (2u * qB));
              tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull + 2, qC0, q0 + 2 * BQ, qR0);
              if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull + 2, qC0, q0 + 3 * BQ, qR0);
              if (!itemAt(k + 1, q0, row0, h, isPair)) return;
              loLoad(k + 1, q0, row0, h, isPair);
            }
          } else {
          for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
            const uint32_t mTmp = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;     // (fable #1255: before the wait, see loLoad)
            if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
            if constexpr (SPARSE) {
              const bool useLm = spLmCfg && (mTmp != spFullM);
              wrSpMeta(0, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
              wrSpMeta(4, useLm ? mTmp : 0u);
            }
            const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
            barExpect(qFull, (!P8 && isPair) ? (3u * qB) : (4u * qB));
            tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,          qR0);
            tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ,     qR0);
            if constexpr (P8) {
              if (isPair) {
                tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0,      qR0 + 4);
                tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
              } else {
                tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
                tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
              }
            } else {
              tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
              if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
            }
          }
          }
        }
        return;
      }
    }
    if ((tid & 127) == 0) {
      auto feedS = [&](auto HT) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      const uint32_t qOff = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : 0u;
      const uint32_t qB   = (FZO ? true : p.q8_16) ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        uint32_t spRemS = 0u;
        if constexpr (SPARSE) { spRemS = getItemMask(q0, row0, h, isPair); }     // (fable #1255: before the wait, see loLoad)
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          const bool useLm = spLmCfg && (spRemS != spFullM);
          wrSpMeta(0, (((uint32_t)__popc(spRemS) + (useLm ? 1u : 0u)) << 1) | ((spRemS >> (tiles - 1)) & 1u));
          wrSpMeta(4, useLm ? spRemS : 0u);
        }
        const int qC0 = QPK ? 0 : h * D, qR0 = QPK ? (row0 + h * p.qHp) : row0;
        barExpect(qFull, (!P8 && isPair) ? (3u * qB) : (4u * qB));
        tma3(qDst + qOff,          &p.mq8, qFull, qC0, q0,      qR0);
        tma3(qDst + Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0);
        if constexpr (P8) {
          if (isPair) {
            tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0,      qR0 + 4);
            tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3(qDst + 2 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
          if (!isPair) tma3(qDst + 3 * Q_TILE + qOff, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
        }
        const uint32_t stgBytes = P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)(4 * BIAS_B + 4 * KV_ROW))
                                     : (isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
        if constexpr (SPARSE) {
          if (spLmCfg && spRemS != spFullM) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, stgBytes);
            tma3B(st, &p.mv8t, full + s, BT ? (q0) : 0, BT ? 0 : (q0), h, HT);
            tma3B(st + BIAS_B, &p.mv8t, full + s, BT ? (q0 + BQ) : 0, BT ? 0 : (q0 + BQ), h, HT);
            if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 2 * BQ) : 0, BT ? 0 : (q0 + 2 * BQ), h, HT);
            if (!isPair) tma3B(st + 3 * BIAS_B, &p.mv8t, full + s, BT ? (q0 + 3 * BQ) : 0, BT ? 0 : (q0 + 3 * BQ), h, HT);
            tma4(st + (P8 ? 6 : 4) * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + h);
            if constexpr (P8) if (isPair) tma4(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, 0, row0 + 4 + h);
            ++u;
          }
        }
#pragma unroll 1
        for (int t = SPARSE ? (__ffs(spRemS) - 1) : (LAST != 64 ? kvPre : 0); SPARSE ? (spRemS != 0u) : (t < tiles);
             spRemS &= (spRemS - 1u), t = SPARSE ? (__ffs(spRemS) - 1) : (t + 1), ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3B(st, &p.mb, full + s, BT ? (q0) : (t * BK), BT ? (t * BK) : (q0), h, HT);
          tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0 + BQ) : (t * BK), BT ? (t * BK) : (q0 + BQ), h, HT);
          if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0 + 2 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 2 * BQ), h, HT);
          if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0 + 3 * BQ) : (t * BK), BT ? (t * BK) : (q0 + 3 * BQ), h, HT);
          loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, h, t, row0);
          if constexpr (P8) if (isPair) loadKv4(st + 2 * BIAS_B, p, full + s, h, t, row0 + 4);
        }
        if constexpr (!SPARSE && LAST != 64) {
          // (ChatGPT/Gemini C118 audit: LAST==64 in 16b 4x4 spills 8/16B stack in prologue/producer, costing +7 ms plain / +29 ms --approx at 1400;
          //  excluding LAST==64 restores STACK:0 byte-identical SASS to C117 while keeping -14.1 ms at 1000 16p LAST==48.)
          kvPre = 0;
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if ((FZ ? 0 : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = P8 ? (pairN ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)(4 * BIAS_B + 4 * KV_ROW))
                                          : (pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
            const int lim = (FZ ? 0 : p.kvf) < NST - 1 ? (FZ ? 0 : p.kvf) : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3B(st, &p.mb, full + s, BT ? (q0n) : (pre * BK), BT ? (pre * BK) : (q0n), hn, HT);
              tma3B(st + BIAS_B, &p.mb, full + s, BT ? (q0n + BQ) : (pre * BK), BT ? (pre * BK) : (q0n + BQ), hn, HT);
              if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, BT ? (q0n + 2 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 2 * BQ), hn, HT);
              if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, BT ? (q0n + 3 * BQ) : (pre * BK), BT ? (pre * BK) : (q0n + 3 * BQ), hn, HT);
              loadKv4(st + (P8 ? 6 : 4) * BIAS_B, p, full + s, hn, pre, row0n);
              if constexpr (P8) if (pairN) loadKv4(st + 2 * BIAS_B, p, full + s, hn, pre, row0n + 4);
            }
          }
        }
      }
      };
      if constexpr (HPAIR) feedS(std::true_type{});
      else if ((FZ ? 1 : p.bHint)) feedS(std::true_type{});
      else feedS(std::false_type{});
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  // (BT: [key][query] tiles - ldmatrix.trans from key rows 16j + 8 (lane >> 4) + (lane & 7), query chunk 2 warp + ((lane >> 3) & 1);
  // the four key blocks of a tile are 2,048 B apart where the stock layout's are the 32 B chunk pairs of a row)
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t bBase0 = BT ? smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4)
                             : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  constexpr bool USE_BS16 = (
#if !defined(AF3_BS16) || AF3_BS16
    true
#else
    false
#endif
    && EF == 24 && (LAST == 16 || LAST == 48 || LAST == 64 || ((ROW_HEADS || P8) && LAST == 32)));
  static_assert(!Q6 || USE_BS16, "Q6 requires bias-stationary (AF3_BS16)");
  constexpr bool USE_BS16_3 = USE_BS16;
  const uint32_t q0Off = USE_BS16_3 ? 0u : (O_Q + (uint32_t)wg * 4096u);
  const uint32_t q0Addr = USE_BS16_3 ? 0u : __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + (USE_BS16_3 ? 0 : wg * KV_ROW)), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint64_t qd0_0 = USE_BS16_3 ? 0ull : desc64(q0Addr), qd0_1 = USE_BS16_3 ? 0ull : desc64(q0Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  constexpr bool USE_4P = USE_BS16 && ((P8 && LAST == 64) || QUAD_Q6 || (!P8 && !SPLIT && ROW_HEADS && LAST == 48 && P6));
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    if constexpr (Q6) {
      if constexpr (QUAD_Q6 || USE_4P) {
        const int wgU0 = __shfl_sync(~0u, wg, 0);
        barWait(qFull + (wgU0 < 2 ? (k & 1) : 2), wgU0 < 2 ? (uint32_t)((k >> 1) & 1) : (uint32_t)(k & 1));
      } else {
        if (isPair || wg < 2)  barWait(qFull + (k & 1), (uint32_t)((k >> 1) & 1));
        if (isPair || wg >= 2) barWait(qFull + 2, (uint32_t)(k & 1));
      }
    }
    else barWait(qFull, (uint32_t)(k & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
      return (int)(__shfl_sync(~0u, rdSpMeta(spSlot), 0) >> 1);
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
      return (__shfl_sync(~0u, rdSpMeta(spSlot), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto applyLmMask = [&](uint32_t (&S)[16]) __attribute__((always_inline)) {
      if constexpr (SPARSE) {
        const int spSlot = Q6 ? (__shfl_sync(~0u, wg, 0) < 2 ? (k & 1) : 2) : 0;
        const uint32_t lmMask = __shfl_sync(~0u, rdSpMeta(4 + spSlot), 0);
        if (lmMask != 0u) {
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            if ((lmMask >> (4 * nb + tig)) & 1u) {
              S[2 * nb] = 0xfc00fc00u;
              S[2 * nb + 1] = 0xfc00fc00u;
            }
          }
        }
      }
    };
    if constexpr (!P8 && !QUAD_Q6 && USE_4P) {
      if (__shfl_sync(~0u, isPair && wg == 3, 0)) {
        const int spCntIdle = loadSpCnt();
        if (lane == 0) {
          if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + 2)) : "memory");
          else barArrive(qEmpty);
        }
#pragma unroll 1
        for (int t = 0; t < spCntIdle; ++t, ++u) {
          const int s = (int)(u % NST); const uint32_t ph = (u / NST) & 1u;
          barWait(full + s, ph);
          if (lane == 0) barArrive(empty + s);
        }
        continue;
      }
    }
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if ((SPARSE || FZO) ? false : p.qBias != nullptr) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    if ((FZO ? true : p.q8_16)) {
      auto loadQ8Row4 = [&](uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        const uint8_t* src = smem + tileBase + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          const int off = r * 32 + (((tig >> 1) ^ ((r >> 2) & 1)) << 4) + ((tig & 1) << 3);
          e[rr] = *reinterpret_cast<const uint2*>(src + off);
        }
      };
      auto storeQ8Row4 = [&](const uint2 (&e)[2], uint32_t tileBase, int rowInTile) __attribute__((always_inline)) {
        uint8_t* dst = smem + tileBase + (uint32_t)rowInTile * 4096u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          uint32_t h0, h1, h2, h3;
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
          const int off = r * 64 + ((tig ^ ((r >> 1) & 3)) << 4);
          *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
        }
      };
      if ((P8 || USE_4P || !isPair) && USE_BS16) {
        const uint32_t qBsOff = O_Q + (uint32_t)(wg + ((Q6 && wg < 2) ? 4 * (k & 1) : 0)) * Q_TILE;
        uint2 e[4][2];
#pragma unroll
        for (int rIdx = 0; rIdx < 4; ++rIdx) loadQ8Row4(e[rIdx], qBsOff, rIdx);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
        for (int rIdx = 0; rIdx < 4; ++rIdx) storeQ8Row4(e[rIdx], qBsOff, rIdx);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      } else if (isPair && USE_BS16_3) {
        const uint32_t loB = Q6 ? (uint32_t)((k & 1) * 4 * Q_TILE) : 0u;
        uint2 e0[2], e1[2], e2[2];
        loadQ8Row4(e0, O_Q + loB, wg);
        loadQ8Row4(e1, O_Q + loB + Q_TILE, wg);
        loadQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        storeQ8Row4(e0, O_Q + loB, wg);
        storeQ8Row4(e1, O_Q + loB + Q_TILE, wg);
        storeQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      } else {
        uint2 e0[2], e1[2], e2[2], e3[2];
        loadQ8Row4(e0, O_Q, wg);
        loadQ8Row4(e1, O_Q + Q_TILE, wg);
        loadQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        if (!isPair) loadQ8Row4(e3, O_Q + 3u * Q_TILE, wg);
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
        storeQ8Row4(e0, O_Q, wg);
        storeQ8Row4(e1, O_Q + Q_TILE, wg);
        storeQ8Row4(e2, O_Q + 2u * Q_TILE, wg);
        if (!isPair) storeQ8Row4(e3, O_Q + 3u * Q_TILE, wg);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
      }
    } else if (!(FZ ? true : p.qPre)) {       // (QH)
      if ((P8 || USE_4P || !isPair) && USE_BS16) {
        const uint32_t qBsOff = O_Q + (uint32_t)(wg + ((Q6 && wg < 2) ? 4 * (k & 1) : 0)) * Q_TILE;
        scaleQTile(qBsOff);
        scaleQTile(qBsOff + 4096u);
        scaleQTile(qBsOff + 8192u);
        scaleQTile(qBsOff + 12288u);
      } else if (isPair && USE_BS16_3) {
        const uint32_t tqA = (wg < 2) ? 0u : 2u, rA0 = (uint32_t)((wg & 1) * 2);
        const uint32_t loB = Q6 ? (uint32_t)((k & 1) * 4 * Q_TILE) : 0u, aB = (wg < 2) ? loB : 0u;
        scaleQTile(O_Q + aB + tqA * Q_TILE + rA0 * 4096u);
        scaleQTile(O_Q + aB + tqA * Q_TILE + (rA0 + 1u) * 4096u);
        scaleQTile(O_Q + loB + Q_TILE + (uint32_t)wg * 4096u);
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        scaleQTile(q0Off + 2u * Q_TILE);
        if (!isPair) scaleQTile(q0Off + 3u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    auto writeOutRow = [&](int rowIdx, int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      const bool live = rowIdx < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if (FZO ? true : p.out8) {
          uint16_t b[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[et]) : "r"(r[et]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side)) | expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3]);
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)rowIdx * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) __attribute__((always_inline)) {
      writeOutRow(row0 + wg, qOff, acc, ovfBad);
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = qd0_0 + (uint64_t)(tq * (Q_TILE >> 4)), qa1 = qd0_1 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto loadBiasOnly = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      const uint32_t b0Addr = bBase0 + bStg;
      loadB(0, b0Addr);
      if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
      if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
      if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
    };
    auto issueQKOnly = [&](int tq, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = qd0_0 + (uint64_t)(tq * (Q_TILE >> 4)), qa1 = qd0_1 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPVPreB = [&](int tqNext, int t, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                             __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                             auto firstTag, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
      // 1. max + conditional rescale (Snext DEAD here!)
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        peaks = cNew;
      }
      // 2. Issue 4x LDSM for next Q-tile RIGHT BEFORE 16x ex2h2Fold192s + 4x PV!
      loadBiasOnly(tqNext, t, s, Snext, widthTag, lastTag);
      __syncwarp();
      fenceR(Snext); fenceR(S);
      // 3. 16x ex2 + 4x PV
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      }
      wgCommit();
      // 4. Issue QK for next Q-tile (4x LDSM already hid under 16x ex2 + 4x PV!)
      issueQKOnly(tqNext, s, Snext, widthTag);
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
        softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EXP_FMA == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (!P8 && !USE_4P && isPair) {
      if constexpr (USE_BS16_3 && !USE_4P) {
        // BS16-3: bias-stationary 4x3 triples (4 WGs x 3 cells = all 12 cells: WG owns 2 rows of q0/q2 [shared biasA] + 1 row of q1)
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qdA0Lo = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)(tqA + ((Q6 && tqA == 0) ? 4 * (k & 1) : 0)) * Q_TILE + (uint32_t)rA0 * 4096u, 0)), 0);
        const uint32_t qdBLo  = __shfl_sync(~0u, (uint32_t)desc64(__shfl_sync(~0u, smBase + O_Q + (uint32_t)(1 + (Q6 ? 4 * (k & 1) : 0)) * Q_TILE + (uint32_t)wgU * 4096u, 0)), 0);
        constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
        auto loadBiasT = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
          auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
            uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          const uint32_t b0Addr = bBase0 + bStg;
          loadB(0, b0Addr);
          if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
          if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
          if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
#pragma unroll
            for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
          }
        };
        auto issueQKT = [&](uint32_t qaLo, int r, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
          fenceR(S); wgFence();
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          const uint64_t qa0 = KD_HI | (uint64_t)qaLo, qa1 = KD_HI | (uint64_t)(qaLo + 2u);
          mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1);
          wgCommit();
        };
        auto softmaxPVT = [&](int cellIdx, int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                              auto firstTag, auto widthTag) __attribute__((always_inline)) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
          const uint32_t sBaseR = startBaseS + (uint32_t)r * startStepR;
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
            const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
            __half2 cOld = kLow;
            if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * cellIdx));
            if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * cellIdx));
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if constexpr (!IS_FIRST) {
              uint32_t sc;
              asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                  : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
              asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
              const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
              acc.scaleH(__low2half2(sch), __high2half2(sch));
            }
            threshold = __hadd2(cNew, kOff);
            bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = sBaseR + (uint32_t)s * startStepS;
          acc.fence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            acc.mma(S + 4 * kk, vd);
          }
          wgCommit();
        };
        PVAcc<true> a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f);
        __half2 thresh1 = __float2half2_rn(-65504.f);
        __half2 thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfPack = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasT(tqA, 0, curS, biasA, W64, std::false_type{});
        auto runStep3BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
#pragma unroll
          for (int i = 0; i < 16; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasA[i]));
          issueQKT(qdA0Lo, rA0, curS, carry);
          issueQKT(qdA0Lo + (4096u >> 4), rA0 + 1, curS, biasA);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          softmaxPVT(0, rA0, curS, carry, a0, thresh0, bFold0, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(biasA);
          softmaxPVT(1, rA0 + 1, curS, biasA, a1, thresh1, bFold1, ovfPack, firstTag, curW);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a0.fence();
          loadBiasT(1, t, curS, carry, curW, curLast);
          issueQKT(qdBLo, wgU, curS, carry);
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry);
          if constexpr (!decltype(hasNext)::value) { if (lane == 0) { if constexpr (Q6) { barArrive(qEmpty + (k & 1)); barArrive(qEmpty + 2); } else barArrive(qEmpty); } }
          softmaxPVT(2, wgU, curS, carry, a2, thresh2, bFold2, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasT(tqA, tNxtArg, nxtS, biasA, nxtW, nxtLast);
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(carry); a2.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep3BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep3BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep3BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep3BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep3BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep3BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep3BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
        auto unpackOvf3 = [&](int c) -> uint32_t {
          uint32_t m = 0u;
          if (ovfPack & (1u << (2 * c))) m |= 0x00008000u;
          if (ovfPack & (2u << (2 * c))) m |= 0x80000000u;
          return m;
        };
        writeOutRow(row0 + rA0,     q0 + tqA * BQ, a0, unpackOvf3(0));
        writeOutRow(row0 + rA0 + 1, q0 + tqA * BQ, a1, unpackOvf3(1));
        writeOutRow(row0 + wg,      q0 + BQ,       a2, unpackOvf3(2));
      } else if constexpr (!USE_4P) {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
          softmaxPVPreB(1, t, curS, carry, next, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPVPreB(2, t, curS, next, carry, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        }
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
      }
    } else if constexpr (USE_BS16) {
      // Bias-stationary 4x4 quads (EF24, 4 consumer WGs = 100% SM sub-partitions, 32/112 regs, 0 spills, 0 C751x):
      // WG wg owns query tile tq=wg across all 4 rows r=0..3, holding biasReg[16] + carry[16] (-75% bias LDSM, bit-exact).
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bIdx = P8 ? __shfl_sync(~0u, isPair ? (wgU & 1) : wgU, 0) : wgU;
      const uint32_t outRowQPack = (P8 || USE_4P) ? __shfl_sync(~0u, (uint32_t)((row0 + ((P8 && isPair && wgU >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bIdx * BQ), 0) : 0u;
      const uint32_t qBsAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)(wgU + ((Q6 && wgU < 2) ? 4 * (k & 1) : 0)) * Q_TILE, 0);
      const uint32_t qdBsLo = __shfl_sync(~0u, (uint32_t)desc64(qBsAddr), 0);
      const uint32_t kvOff = P8 ? __shfl_sync(~0u, (isPair && wgU >= 2) ? (uint32_t)(2 * BIAS_B) : (uint32_t)(6 * BIAS_B), 0) : (uint32_t)(4 * BIAS_B);
      const uint32_t kBs0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t vBs0 = kBs0 + 4096u;
      const uint32_t kdBsLo = (uint32_t)desc64(kBs0);
      const uint32_t startBaseBs = __shfl_sync(~0u, (vBs0 >> 4) + ((su(smem + O_ONES) - vBs0) << 12), 0);
      constexpr uint32_t startStepR = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
      auto loadBiasBS = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(widthTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
        auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
          uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
          S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
        };
        const uint32_t b0Addr = bBase0 + bStg;
        loadB(0, b0Addr);
        if constexpr (N >= 32) { uint32_t a; if constexpr (BT) a = b0Addr + 2048u; else asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0Addr)); loadB(4, a); }
        if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
        if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
#pragma unroll
          for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
        }
      };
      const uint64_t qaBs0 = KD_HI | (uint64_t)qdBsLo;
      const uint64_t kdBs0 = KD_HI | (uint64_t)kdBsLo;
      auto issueQK_BS = [&](int r, int s, uint32_t (&S)[16]) __attribute__((always_inline)) {
        fenceR(S); wgFence();
        const uint64_t kd0 = kdBs0 + (uint64_t)((uint32_t)s * (STG >> 4) + (uint32_t)r * (KV_ROW >> 4));
        const uint64_t qa0 = qaBs0 + (uint64_t)((uint32_t)r * (4096u >> 4));
        mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa0 + 2ull, kd0 + 2ull);
        wgCommit();
      };
      constexpr bool BS16_INTERLEAVE = (LAST == 64 || ROW_HEADS || P8);
      auto softmaxPV_BS = [&](int r, int s, uint32_t (&S)[16], PVAcc<true>& acc,
                              __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfPack,
                              auto firstTag, auto widthTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr int N = decltype(widthTag)::value;
        if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
        const uint32_t sBaseR = startBaseBs + (uint32_t)r * startStepR;
        if constexpr (!BS16_INTERLEAVE) {
          uint32_t ovfTmp = 0u;
          softmaxPV192s<IS_FIRST, N, true, P6>(s, S, acc, peaks, threshold, bFold, ovfTmp, sBaseR, startStepS, (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f, P6 && (FZ ? U195 : p.use195));
          if (ovfTmp) {
            if (ovfTmp & 0x00008000u) ovfPack |= (1u << (2 * r));
            if (ovfTmp & 0x80000000u) ovfPack |= (2u << (2 * r));
          }
          return;
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * r));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * r));
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        // (fable: one 64-bit base a stage -> UIADD3.64, no UMOV; gemini: ONE_FENCE on LAST==48 && ROW_HEADS)
        constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
        const uint32_t vMin = (startBaseBs + (uint32_t)s * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
        const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        acc.fence();
        if constexpr (LAST == 48 && ROW_HEADS) {
          // GROUP 2 (ASTRA / fable): the exps of two 16-key groups, one fence, their two PVs; then the next two
#pragma unroll
          for (int g2 = 0; g2 < N / 16; g2 += 2) {
#pragma unroll
            for (int kk = g2; kk < g2 + 2 && kk < N / 16; ++kk) {
              S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
              S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
              S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
              S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
              asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            }
            wgFence();
#pragma unroll
            for (int kk = g2; kk < g2 + 2 && kk < N / 16; ++kk) {
              const uint64_t vd = vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
              acc.mma(S + 4 * kk, vd);
            }
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
            acc.mma(S + 4 * kk, vd);
          }
        }
        wgCommit();
      };
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfPack = 0u;
      if constexpr (USE_4P) {
        // (#842, after ramithuh's description in colabfold-agents issue 2 and ChatGPT's 28 / 4 order: 1,400 tokens) Every wait inside a step leaves
        // one product group on the tensor pipe, so the rows' max / exps run under it. 12 of the 16 bias words are held across the
        // rows of a step, the rest is read again. Same products into the same accumulators in the same order: equal bytes
        constexpr int KBH = 12;
        auto softmaxOnly = [&](int r, uint32_t (&S)[16], PVAcc<true>& acc, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) __attribute__((always_inline)) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
        if constexpr (SPARSE && IS_FIRST) { applyLmMask(S); }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
          const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * r));
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * r));
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
        }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s<P6>(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s<P6>(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s<P6>(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s<P6>(S[4 * kk + 3], b1);
          }
          acc.fence(); fenceR(S);
        };
        auto issuePV = [&](int r, int s, uint32_t (&S)[16], PVAcc<true>& acc, auto widthTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
          const uint32_t vMin = (startBaseBs + (uint32_t)s * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
          const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
          acc.fence(); wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) acc.mma(S + 4 * kk, vdMin + (uint64_t)((uint32_t)(3 - r) * VD_RDN + (uint32_t)(3 - kk) * VD_DN));
          wgCommit();
        };
        uint32_t hold[KBH], bufA[16], bufB[16];
        auto biasTo = [&](int t, int s, uint32_t (&S)[16], auto lastTag) __attribute__((always_inline)) {
          uint32_t r4[4];
          if constexpr (KBH < 16) {
            const uint32_t b0Addr = bBase0 + (uint32_t)s * STG + (uint32_t)bIdx * BIAS_B;
            uint32_t a;
            if constexpr (BT) { a = b0Addr + 6144u; ldsm4xT(r4, a); }
            else { asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); ldsm4x(r4, a); }
          }
#pragma unroll
          for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(hold[i]));
          if constexpr (KBH < 16) {
            S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3];
            if constexpr (decltype(lastTag)::value) {
              const int baseJ = t * BK + 2 * tig;
#pragma unroll
              for (int nb = 6; nb < 8; ++nb) {
                const int j = baseJ + nb * 8;
                if (j + 1 >= n) {
                  if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                  else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
                }
              }
            }
          }
        };
        auto wait1 = [&]() __attribute__((always_inline)) { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); };
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasBS(bIdx, 0, curS, bufA, W64, std::false_type{});
#pragma unroll
        for (int i = 0; i < KBH; ++i) hold[i] = bufA[i];
        // (on entry: bufA holds row 0's bias, bufB is free, nothing is in flight: a group open across the loop edge serializes every group, C7514)
        auto runStep4P = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          if constexpr (KBH < 16) {
#pragma unroll
            for (int i = KBH; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bufB[i]) : "r"(bufA[i]));
          }
          issueQK_BS(0, curS, bufA);
#pragma unroll
          for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bufB[i]) : "r"(hold[i]));
          issueQK_BS(1, curS, bufB);
          wait1(); fenceR(bufA);                   // (QK 0 done, QK 1 runs under row 0's exps)
          softmaxOnly(0, bufA, a0, thresh0, bFold0, firstTag, curW);
          issuePV(0, curS, bufA, a0, curW);
          wait1(); fenceR(bufB);
          softmaxOnly(1, bufB, a1, thresh1, bFold1, firstTag, curW);
          issuePV(1, curS, bufB, a1, curW);
          wait1(); fenceR(bufA); a0.fence();       // (PV 0 done: its buffer takes row 2)
          biasTo(t, curS, bufA, curLast);
          issueQK_BS(2, curS, bufA);
          wait1(); fenceR(bufB); a1.fence();       // (PV 1 done: row 3)
          biasTo(t, curS, bufB, curLast);
          issueQK_BS(3, curS, bufB);
          wait1(); fenceR(bufA);
          softmaxOnly(2, bufA, a2, thresh2, bFold2, firstTag, curW);
          issuePV(2, curS, bufA, a2, curW);
          wait1(); fenceR(bufB);
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) {
              if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
              else barArrive(qEmpty);
            }
          }
          softmaxOnly(3, bufB, a3, thresh3, bFold3, firstTag, curW);
          issuePV(3, curS, bufB, a3, curW);
          wait1(); fenceR(bufA); a2.fence();       // (PV 2 done: the next step's row 0)
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasBS(bIdx, tNxtArg, nxtS, bufA, nxtW, nxtLast);
            wgWait0(); fenceR(bufB); a3.fence();
            if (lane == 0) barArrive(empty + curS);
#pragma unroll
            for (int i = 0; i < KBH; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(hold[i]) : "r"(bufA[i]));
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(bufB); a3.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep4P(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4P(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep4P(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep4P(spLastT, tiles, std::false_type{}, W64, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep4P(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4P(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4P(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4P(tiles - 1, tiles, std::false_type{}, W64, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      } else if constexpr (SPLIT && !ROW_HEADS) {
        // BS16h (8-word half-hold + mov.b32 + full carry/next PV+QK overlap, DEPBAR 36, 0 C751x on SPLIT=true 1000)
        uint32_t biasLo[8], carry[16], next[16];
        auto loadBiasHi = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
          auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
            uint32_t r4[4]; if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          const uint32_t b0Addr = bBase0 + bStg;
          if constexpr (N >= 48) { uint32_t a; if constexpr (BT) a = b0Addr + 4096u; else asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0Addr)); loadB(8, a); }
          if constexpr (N >= 64) { uint32_t a; if constexpr (BT) a = b0Addr + 6144u; else asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0Addr)); loadB(12, a); }
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = (N / 8 - 2 >= 4 ? N / 8 - 2 : 4); nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
#pragma unroll
            for (int ix = N / 4; ix < 16; ++ix) S[ix] = 0xfc00fc00u;
          }
        };
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasBS(wgU, 0, curS, carry, W64, std::false_type{});
#pragma unroll
        for (int i = 0; i < 8; ++i) biasLo[i] = carry[i];
        issueQK_BS(0, curS, carry);
        wgWait0(); fenceR(carry);
        auto runStep4H = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, next, curW, curLast);
          issueQK_BS(1, curS, next);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV_BS(1, curS, next, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, carry, curW, curLast);
          issueQK_BS(2, curS, carry);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV_BS(2, curS, carry, a2, peaks2, thresh2, bFold2, ovfPack, firstTag, curW);
#pragma unroll
          for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(next[i]) : "r"(biasLo[i]));
          loadBiasHi(wgU, t, curS, next, curW, curLast);
          issueQK_BS(3, curS, next);
          wgWait0(); fenceR(carry); fenceR(next); a2.fence();
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) {
              if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
              else barArrive(qEmpty);
            }
          }
          softmaxPV_BS(3, curS, next, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            barWait(full + nxtS, nxtPh);
            loadBiasBS(wgU, tNxtArg, nxtS, carry, nxtW, nxtLast);
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(biasLo[i]) : "r"(carry[i]));
            issueQK_BS(0, nxtS, carry);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(next); a3.fence();
            if (lane == 0) barArrive(empty + curS);
            wgWait0(); fenceR(carry);
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0(); fenceR(next); a3.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        if constexpr (SPARSE) {
          runStep4H(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4H(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep4H(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep4H(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep4H(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4H(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4H(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4H(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      } else {
        uint32_t biasReg[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        if constexpr (P8 && LAST == 64) {
          loadBiasBS(bIdx, 0, curS, carry, W64, std::false_type{});
#pragma unroll
          for (int i = 0; i < 16; ++i) biasReg[i] = carry[i];
        } else {
          loadBiasBS(bIdx, 0, curS, biasReg, W64, std::false_type{});
        }
        auto runStep4 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
          if constexpr (P8 && LAST == 64) {
            issueQK_BS(0, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a0.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) carry[i] = biasReg[i];
            issueQK_BS(1, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(1, curS, carry, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a1.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) carry[i] = biasReg[i];
            issueQK_BS(2, curS, carry);
            wgWait0(); fenceR(carry);
            {
              // ChatGPT #510 CTL: fuse PV2 + QK3 into one commit group + wait0 (bit-exact, DEPBAR 32->28, ARRIVE 80->76)
              constexpr bool IS_FIRST = decltype(firstTag)::value;
              constexpr int N = decltype(curW)::value;
              if constexpr (SPARSE && IS_FIRST) { applyLmMask(carry); }
              __half2 x0 = asH2(carry[0]), x1 = asH2(carry[1]);
#pragma unroll
              for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(carry[2 * nb])); x1 = __hmax2_nan(x1, asH2(carry[2 * nb + 1])); }
              if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(thresh2)) | __hgtu2_mask(x1, __high2half2(thresh2)))) {
                __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
                both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
                both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
                const float thOff = (FZ ? U195 : p.use195) ? (P6 ? 14.5f : 8.5f) : 4.5f;
                const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
                __half2 cOld = kLow;
                if constexpr (!IS_FIRST) { cOld = __hsub2(thresh2, kOff); both = __hmax2_nan(both, cOld); }
                const float2 nf = __half22float2(both);
                if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << 4);
                if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << 4);
                const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
                if constexpr (!IS_FIRST) {
                  uint32_t sc;
                  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                      : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                  const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                  a2.scaleH(__low2half2(sch), __high2half2(sch));
                }
                thresh2 = __hadd2(cNew, kOff);
                bFold2 = foldB192s<P6>(asU32(__hmax2(cNew, kLow)), P6 && (FZ ? U195 : p.use195));
              }
              const uint32_t b0 = asU32(__low2half2(asH2(bFold2)));
              const uint32_t b1 = asU32(__high2half2(asH2(bFold2)));
              constexpr uint32_t VD_DN = (64u << 16) - 64u, VD_RDN = 0u - startStepR;
              const uint32_t vMin = (startBaseBs + (uint32_t)curS * startStepS - 3u * VD_RDN - 3u * VD_DN) & 0x3fffffffu;
              const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
              a2.fence(); fenceR(biasReg);
#pragma unroll
              for (int kk = 0; kk < N / 16; ++kk) {
                carry[4 * kk + 0] = ex2h2Fold192s<P6>(carry[4 * kk + 0], b0);
                carry[4 * kk + 2] = ex2h2Fold192s<P6>(carry[4 * kk + 2], b0);
                carry[4 * kk + 1] = ex2h2Fold192s<P6>(carry[4 * kk + 1], b1);
                carry[4 * kk + 3] = ex2h2Fold192s<P6>(carry[4 * kk + 3], b1);
                asm volatile("" : "+r"(carry[4 * kk + 0]), "+r"(carry[4 * kk + 1]), "+r"(carry[4 * kk + 2]), "+r"(carry[4 * kk + 3]) :: "memory");
                wgFence();
                const uint64_t vd = vdMin + (uint64_t)(1u * VD_RDN + (uint32_t)(3 - kk) * VD_DN);
                a2.mma(carry + 4 * kk, vd);
              }
              const uint64_t kd3 = kdBs0 + (uint64_t)((uint32_t)curS * (STG >> 4) + 3u * (KV_ROW >> 4));
              const uint64_t qa3 = qaBs0 + (uint64_t)(3u * (4096u >> 4));
              mmaS_SS(biasReg, qa3, kd3); mmaS_SS(biasReg, qa3 + 2ull, kd3 + 2ull);
              wgCommit();
              wgWait0(); fenceR(carry); a2.fence(); fenceR(biasReg);
            }
            if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
            softmaxPV_BS(3, curS, biasReg, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
            if constexpr (decltype(hasNext)::value) {
              int nxtS = curS + 1; uint32_t nxtPh = curPh;
              if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
              barWait(full + nxtS, nxtPh);
              loadBiasBS(bIdx, tNxtArg, nxtS, carry, nxtW, nxtLast);
              wgWait0(); fenceR(biasReg); a3.fence();
              if (lane == 0) barArrive(empty + curS);
#pragma unroll
              for (int i = 0; i < 16; ++i) biasReg[i] = carry[i];
              curS = nxtS; curPh = nxtPh;
            } else {
              wgWait0(); fenceR(biasReg); a3.fence();
              if (lane == 0) barArrive(empty + curS);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(0, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(0, curS, carry, a0, peaks0, thresh0, bFold0, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a0.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(1, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(1, curS, carry, a1, peaks1, thresh1, bFold1, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a1.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(2, curS, carry);
            wgWait0(); fenceR(carry);
            softmaxPV_BS(2, curS, carry, a2, peaks2, thresh2, bFold2, ovfPack, firstTag, curW);
            wgWait0(); fenceR(carry); a2.fence();
#pragma unroll
            for (int i = 0; i < 16; ++i) { if constexpr ((ROW_HEADS || P8) && LAST != 64) asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i])); else carry[i] = biasReg[i]; }
            issueQK_BS(3, curS, carry);
            if constexpr (EARLY_B && !decltype(firstTag)::value && decltype(hasNext)::value) {   // (not in the first step: it spills 12 B there, ANaka) (#786: the next step's bias before this step's last softmax, not after its P x V; biasReg is free from here)
              const int nS = (curS + 1 == NST) ? 0 : curS + 1;
              barWait(full + nS, curPh ^ (uint32_t)(nS == 0));
              wgWait0(); fenceR(carry);
              loadBiasBS(bIdx, tNxtArg, nS, biasReg, nxtW, nxtLast);
            } else { wgWait0(); fenceR(carry); }
            if constexpr (!decltype(hasNext)::value) {
              if (lane == 0) {
                if constexpr (Q6) asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], 2;\n}\n" :: "r"(su(qEmpty + (wgU < 2 ? (k & 1) : 2))) : "memory");
                else barArrive(qEmpty);
              }
            }
            softmaxPV_BS(3, curS, carry, a3, peaks3, thresh3, bFold3, ovfPack, firstTag, curW);
            if constexpr (decltype(hasNext)::value) {
              if constexpr (EARLY_B && !decltype(firstTag)::value) {
                wgWait0(); fenceR(carry); a3.fence();
                if (lane == 0) barArrive(empty + curS);
                int cS = curS; asm volatile("" : "+r"(cS));
                curS = (cS + 1 == NST) ? 0 : cS + 1; curPh ^= (uint32_t)(curS == 0);
              } else {
                int nxtS = curS + 1; uint32_t nxtPh = curPh;
                if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
                barWait(full + nxtS, nxtPh);
                loadBiasBS(bIdx, tNxtArg, nxtS, biasReg, nxtW, nxtLast);
                wgWait0(); fenceR(carry); a3.fence();
                if (lane == 0) barArrive(empty + curS);
                curS = nxtS; curPh = nxtPh;
              }
            } else {
              wgWait0(); fenceR(carry); a3.fence();
              if (lane == 0) barArrive(empty + curS);
            }
          }
        };
        if constexpr (SPARSE) {
          runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          int spRem = loadSpCnt() - 3;
#pragma unroll 1
          for (; spRem > 0; --spRem) {
            runStep4(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          }
          const int spLastT = loadSpLastT();
          u += (uint32_t)loadSpCnt();
          runStep4(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
          runStep4(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        } else {
          runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u)
            runStep4(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          runStep4(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
          runStep4(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
        }
      }
      const int outRow0 = (P8 || USE_4P) ? (int)(outRowQPack >> 16) : row0;
      const int qWg = (P8 || USE_4P) ? (int)(outRowQPack & 0xffffu) : (q0 + wg * BQ);
      auto unpackOvf = [&](int r) -> uint32_t {
        uint32_t m = 0u;
        if (ovfPack & (1u << (2 * r))) m |= 0x00008000u;
        if (ovfPack & (2u << (2 * r))) m |= 0x80000000u;
        return m;
      };
      writeOutRow(outRow0 + 0, qWg, a0, unpackOvf(0));
      writeOutRow(outRow0 + 1, qWg, a1, unpackOvf(1));
      writeOutRow(outRow0 + 2, qWg, a2, unpackOvf(2));
      writeOutRow(outRow0 + 3, qWg, a3, unpackOvf(3));
    } else {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u, ovfBad3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      // (four query tiles: carry / next alternate, so the next step's first tile lands in carry with no copy)
      auto runStep4 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 28) {
          softmaxPVPreB(1, t, curS, carry, next, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPVPreB(2, t, curS, next, carry, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPVPreB(3, t, curS, carry, next, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
          loadQK_Q(3, t, curS, curPh, next, curW, curLast);
        }
        wgWait0(); fenceR(carry); fenceR(next); a2.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a3, peaks3, thresh3, bFold3, ovfBad3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep4(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        }
        const int spLastT = loadSpLastT();
        u += (uint32_t)loadSpCnt();
        runStep4(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        runStep4(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
      } else {
        runStep4(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep4(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep4(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep4(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2); writeOut(q0 + 3 * BQ, a3, ovfBad3);
    }
  }
#endif
}

// (#723) From how many tokens on the 16-bit 4x4 kernel with a tail of 33..48 keys splits its producer over three warps
inline bool flMultiProd48(int n) {
  static const int lo = getenv("AF3_FL_MP48_MIN") ? atoi(getenv("AF3_FL_MP48_MIN")) : 961;
  return n >= lo;
}
template <int LAST>
inline void streamRows16_4x4(const Params& p, int sms, bool useRh, int mode, bool hPair = false) {
  checkPvHaccScale(p.outSc, p.n, p.use195);
  Params ps = p;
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
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
        if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        return;
      }
      if constexpr (decltype(efTag)::value == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, true, flFz(decltype(efTag)::value) + 4000, true, BTV, false, QPV>;
        constexpr size_t SMEM_SP = SMEM + 64;
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
        if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;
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
  if constexpr (LAST == 64 || LAST == 32) {
    // (claude #825: any row count in the row-major form - its item map never reads the group count, rows past the end are zero-filled by the
    // TMA and never written (writeOutRow's live test) - where rows % 8 == 0 kept seven lengths in eight of 4q + 2 on the 4x4 + 4x3 mix.
    // The head-major form divides by rows / 8 in the kernel and keeps whole groups. AF3_FL_P8_ANY=0: as before)
    static const bool p8AnyRows = !(getenv("AF3_FL_P8_ANY") && !atoi(getenv("AF3_FL_P8_ANY")));
    if (flP8 && (qt1 % 4) == 2 && ((ps.rows % 8) == 0 || (p8AnyRows && useRh && !ps.qHp && !ps.biasT)) && mode == 3 && lfmath::allowApprox() && approxExpAllowed()) {
      constexpr size_t SMEM_P8 = 231424 + 6 * 8;
      const int p8Per = 2 * (qt1 / 4) + 1;
      ps.items = ps.heads * ((ps.rows + 7) / 8) * p8Per;
      fillItemDiv(ps, sms, p8Per, 0, 0, ps.rows / 8, p8Per);
      auto launchP8 = [&](auto rhTag, auto btTag) {
        constexpr bool RHV = decltype(rhTag)::value, BTV = decltype(btTag)::value;   // (GCC 11 rejects decltype(rhTag)::value inside the nested if constexpr below)
        auto goP8 = [&](auto efTag, auto qpkTag) {
          if constexpr (flFz(decltype(efTag)::value) >= 100) {
            if (ps.qBias != nullptr && flFrozen16(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, RHV, flFz(decltype(efTag)::value) + 2000, false, BTV, false, decltype(qpkTag)::value>;
              constexpr size_t SMEM_SP = SMEM_P8 + 64;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              if constexpr (BTV) ++BIAST16_LAUNCHES;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
            if constexpr (decltype(efTag)::value == 30) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, RHV, flFz(decltype(efTag)::value) + 4000, false, BTV, false, decltype(qpkTag)::value>;
              constexpr size_t SMEM_SP = SMEM_P8 + 64;
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              if constexpr (BTV) ++BIAST16_LAUNCHES;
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
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              ++BIAST16_LAUNCHES;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
            if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, false, flFz(EF) + 4000, false, true, false, decltype(qpkTag)::value>;
              constexpr size_t SMEM_SP = SMEM + 64;
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              ++BIAST16_LAUNCHES;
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
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              ++BIAST16_LAUNCHES;
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
            if constexpr (EF == 28 || EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, true, HPV, QPV>;
              constexpr size_t SMEM_SP = SMEM + 64;
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
              ++BIAST16_LAUNCHES;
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
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
            if constexpr (EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, true, true>;
              constexpr size_t SMEM_SP = SMEM + 64;
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
              trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
              return;
            }
            if constexpr (EF == 228) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
              auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, false, true>;
              constexpr size_t SMEM_SP = SMEM + 64;
              static LF_TLS bool readySpN = false;
              if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
            return;
          }
          if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, true, flFz(EF) + 4000, false, false, true>;
            constexpr size_t SMEM_SP = SMEM + 64;
            static LF_TLS bool readySpN = false;
            if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
            static LF_TLS bool readySp = false;
            if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
            trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
            return;
          }
          if constexpr (EF == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
            auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(EF) + 4000, false, false, false, true>;
            constexpr size_t SMEM_SP = SMEM + 64;
            static LF_TLS bool readySpN = false;
            if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
        static LF_TLS bool readySp = false;
        if (!readySp) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySp = true; }
        trunkPdlLaunchMask<3>(trunkPdlMask(false, ps.n), kernel, dim3((unsigned)std::min(ps.items, sms)), dim3(640), SMEM_SP, ps);
        return;
      }
      if constexpr (decltype(efTag)::value == 28) if (ps.qBias != nullptr && flFrozen16No195(ps, true, true)) {
        auto kernel = streamRows16_4x4K<LAST, decltype(rhTag)::value, flFz(decltype(efTag)::value) + 4000>;
        constexpr size_t SMEM_SP = SMEM + 64;
        static LF_TLS bool readySpN = false;
        if (!readySpN) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_SP)); readySpN = true; }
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
// 8-bit (E4M3 Q/K, FP16 V/Bias) R=4 rows x TQ=2 query tiles (5.0 KiB/unit vs 8.0 KiB/unit streamRows8: -37.5% TMA bytes,
// NST=4, QSLOTS=2, 198,752 B SMEM, zero Q scaling, single m64n{64,48,32,16}k32 SS-WGMMA per query tile, 0 R2UR, REG:96 STACK:0).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool PV_HACC = false, bool PV8 = false, bool V8T = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 2;
  constexpr int K_BLK = 4 * BK * D;               // 8192 B (4 rows x 64x32 e4m3)
  static_assert(!V8T || PV8, "V8T is a PV8 form");
  constexpr int V_ROW = V8T ? 2560 : 4096;        // (V8T: a row's e4m3 [40][64] V tile, the '|1' rows 32..39 written once)
  constexpr int V_BLK = 4 * V_ROW;                // 16384 B (4 rows x 64x32 half), V8T 10240
  constexpr uint32_t V_TX = V8T ? 4u * 2048u : (uint32_t)V_BLK;
  constexpr int STG = 2 * BIAS_B + K_BLK + V_BLK; // 40960 B/stage (5.0 KiB/unit), V8T 34816
  constexpr int Q_TILE = 4 * BQ * D;              // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_PAIR = 2 * Q_TILE;              // 16384 B
  constexpr int O_ONES = NST * STG;               // 163840
  constexpr int O_Q = O_ONES + 2048;              // 165888
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 198656
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 198752 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows8_4x2K smem");
  constexpr int V8_BUF = 40 * 64;                  // (PV8, as in streamRows8_4x4K)
  constexpr int O_V8 = (TOTAL_B + 1023) / 1024 * 1024;
  static_assert(!PV8 || ((V8T || O_V8 + 8 * V8_BUF <= 232448) && !ODD_SOLO && PV_HACC && EXP_FMA == 24), "streamRows8_4x2K PV8");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((PV_HACC && EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  if constexpr (V8T) {   // the '|1' rows of every stage's four V tiles (4 x 4 x 512 B)
    if (tid < 512) {
      if (p.kv8p) {
#pragma unroll
        for (int s = 0; s < NST; ++s)
          reinterpret_cast<uint32_t*>(smem + s * STG + 2 * BIAS_B + K_BLK + 8192)[tid] = 0x18181818u;
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int w = tid * 4 + k, slot = w >> 7;
          reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 2 * BIAS_B + K_BLK + (slot & 3) * 2560 + 2048)[w & 127] = 0x18181818u;
        }
      }
    }
  } else if constexpr (PV8) {
    if (tid < 512) {
      uint32_t* o = reinterpret_cast<uint32_t*>(smem + O_V8 + (tid >> 6) * V8_BUF + 2048) + (tid & 63) * 2;
      o[0] = 0x18181818u; o[1] = 0x18181818u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int soloMode = (!ODD_SOLO || gcdInt(G, qtp) == 1) ? 0
                     : (gcdInt(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
                     : (gcdInt(G + 1, qtp) == 1) ? 2 : 3;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int b = (soloMode == 0) ? (int)blockIdx.x
                : (soloMode == 1) ? ((int)blockIdx.x ^ (k & 1))
                : (((int)blockIdx.x + k * (soloMode == 2 ? 1 : 3)) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? Q_TILE : Q_PAIR);
          tma3(dst, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, Q_PAIR);
          tma3(dst,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = (solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,        q0,     h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK,        q1,     h);
          if (V8T && p.kv8p) {
            tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
          } else {
            if (V8T && p.k8t) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
            else tma3(st + 2 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D,  t * BK, row0);
            if constexpr (V8T) {
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + 2 * BIAS_B + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
            } else tma3(st + 2 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D,  t * BK, row0);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + K_BLK + wg * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW)), 0);
  const uint64_t v8DescHi = ((uint64_t)(16 >> 4) << 16) | (((uint64_t)(((V8T && p.kv8p) ? 2048 : 512) >> 4)) << 32) | ((uint64_t)2 << 62);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint32_t v8Base = smBase + (uint32_t)O_V8 + (uint32_t)wg * (2u * V8_BUF);
  // (PV8) this warpgroup's KV-tile V (f16 V/256, 64 keys x 64 B, TMA 64B swizzle) -> e4m3(V/16) at [dim][permuted key], 64B swizzle.
  // Warp w takes dims 8w..8w+7: 2 ldmatrix.x4.trans give (keys 8kb + 2tig, +1; dim 8w + g) for key blocks kb = 0..7.
  auto convV = [&](int s, uint32_t par) __attribute__((always_inline)) {
    if constexpr (PV8 && !V8T) {
      const uint32_t vst = v0Stage + (uint32_t)s * STG;
      uint32_t r[8];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 8 * (4 * j + (lane >> 3)) + (lane & 7);
        const uint32_t addr = vst + (uint32_t)key * 64u + ((uint32_t)(warp ^ ((key >> 1) & 3)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[4 * j]), "=r"(r[4 * j + 1]), "=r"(r[4 * j + 2]), "=r"(r[4 * j + 3]) : "r"(addr) : "memory");
      }
      uint32_t e[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t h = asU32(__hmul2(asH2(r[kb]), asH2(0x4c004c00u)));
        uint16_t e16;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
        e[kb] = e16;
      }
      const int nrow = warp * 8 + g;
      const uint32_t rowA = v8Base + par * (uint32_t)V8_BUF + (uint32_t)nrow * 64u;
      const uint32_t swz = (uint32_t)((nrow >> 1) & 3) << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {   // q = 2 ch + hh: logical bytes 32 ch + 16 hh + 4 tig .. +3 = key blocks 2q, 2q + 1
        const uint32_t w = __byte_perm(e[2 * q] | (e[2 * q + 1] << 16), 0u, 0x3120);   // (#411: V^T keys 0 8 1 9 ..; one-input PRMT)
        const uint32_t L0 = (uint32_t)(16 * q + 4 * tig);
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(rowA + (L0 ^ swz)), "r"(w) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    }
  };
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    auto writeOut = [&](int qOff, const PVAcc<PV_HACC>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, PV_HACC ? p.outSc : 1.f), inv1 = acc.inv(1, PV_HACC ? p.outSc : 1.f);
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          if constexpr (PV_HACC) {
            if (acc.overflowed(side) || (EXP_FMA == 24 && (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))))) { atomicExch(p.pvOvf, 1u); }
          }
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        const uint64_t qd0 = desc32(q0Addr);
        PVAcc<PV_HACC> as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t bFoldS = 0u, ovfBadS = 0u;
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
          if constexpr (N == 16) mmaS8Tail_SS(S, qd0, kd);
          else if constexpr (N == 32) mmaS8Half_SS(S, qd0, kd);
          else if constexpr (N == 48) mmaS8_48_SS(S, qd0, kd);
          else mmaS8_SS(S, qd0, kd);
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          if constexpr (EXP_FMA == 24 && PV_HACC) {
            softmaxPV192s<IS_FIRST, N>(s, S, as, ps, ts, bFoldS, ovfBadS, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
            return;
          }
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(ts)) | __hgt2_mask(x1, __high2half2(ts)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
            both = __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
              as.scale(c0s, c1s);
            }
            const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          as.fence();
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
            S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
            S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
            S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            as.mma(S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u & 3u);
        uint32_t curPh = (u >> 2) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            const int nxtS = (curS + 1) & 3;
            const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); as.fence();
            if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(q0, as, ovfBadS);
        continue;
      }
    }
    const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr);
    PVAcc<PV_HACC> a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qa = tq == 0 ? qd0 : qd1;
      if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
      else mmaS8_SS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<PV_HACC>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (PV8) {
        softmaxPV8<IS_FIRST, N, PV8_E5>(S, acc, threshold, bFold, ovfBad, V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF), v8DescHi, p.pv8Th);
        return;
      }
      if constexpr (EXP_FMA == 24 && PV_HACC) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
        return;
      }
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
        }
        const float thOff = PV_HACC ? ((EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f) : (shift6 ? 14.f : 8.f);   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    convV(curS, u & 1u);
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); a0.fence();
      if constexpr (!decltype(hasNext)::value) {
        if (lane == 0) barArrive(qEmpty + qSlot);
      }
      softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        convV(nxtS, (u + 1u) & 1u);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); a1.fence();
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); a1.fence();
        if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    writeOut(q0,      a0, ovfBad0);
    writeOut(q0 + BQ, a1, ovfBad1);
  }
#endif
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
// 8-bit (E4M3 Q/K, FP16 V/Bias) R=4 rows x TQ=3 query tiles (enabled by PV_HACC):
// NST=4, QSLOTS=1, 223,312 B SMEM; decomposes qt1 = 3*nTrip + 2*nPair (zero dummy tiles, -20%..-30% KV passes).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 16>
__global__ void __launch_bounds__(640, 1) streamRows8_4x3K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 1;
  constexpr int K_BLK = 4 * BK * D;                // 8192 B (4 rows x 64x32 e4m3)
  constexpr int V_BLK = 4 * BK * D * 2;            // 16384 B (4 rows x 64x32 half)
  constexpr int STG = 3 * BIAS_B + K_BLK + V_BLK;  // 49152 B/stage
  constexpr int Q_TILE = 4 * BQ * D;               // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_TRIPLE = 3 * Q_TILE;             // 24576 B
  constexpr int O_ONES = NST * STG;                // 196608
  constexpr int O_Q = O_ONES + 2048;               // 198656
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 223232
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 223312 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows8_4x3K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : ((EXP_FMA == 0 && p.use246) ? 0x2c002c00u : 0x3c003c00u);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nPair == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    int item;
    if (k < p.tailP) {
      const int b = (rotMode == 0) ? c : ((c + k * rotMode) % G);
      item = b + k * G;
      if (item >= p.items) return false;
    } else {
      if (c + k * G >= p.items) return false;
      item = tailBalItem(p, k, c, G, qtp, nTrip);
    }
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isPair ? (uint32_t)(2 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3(qDst,          &p.mq8, qFull, h * D, q0,      row0);
        tma3(qDst + Q_TILE, &p.mq8, qFull, h * D, q0 + BQ, row0);
        if (!isPair) tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = kvPre; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,       q0,          h);
          tma3(st + BIAS_B,           &p.mb,  full + s, t * BK,       q0 + BQ,     h);
          if (!isPair) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          tma3(st + 3 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
          tma3(st + 3 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
        }
        kvPre = 0;
        {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if (p.kvf > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
            const int lim = p.kvf < NST - 1 ? p.kvf : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u & 3u);
              if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              tma3(st,                    &p.mb,  full + s, pre * BK,       q0n,          hn);
              tma3(st + BIAS_B,           &p.mb,  full + s, pre * BK,       q0n + BQ,     hn);
              if (!pairN) tma3(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn);
              tma3(st + 3 * BIAS_B,       &p.mk8, full + s, 2 * Wd + hn*D, pre * BK,      row0n);
              tma3(st + 3 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + hn*D, pre * BK,      row0n);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + K_BLK + wg * 4096u), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr), qd2 = desc32(q2Addr);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          bad |= expCarry2(acc.sideSum(r, side));
          if constexpr (EXP_FMA == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = (tq == 0) ? qd0 : ((tq == 1) ? qd1 : qd2);
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (EXP_FMA == 24) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, p.use195 ? 8.5f : 4.5f);
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EXP_FMA == 0 && p.use246) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isPair) {
      PVAcc<true> a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, ovfBad0 = 0u, ovfBad1 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a1.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep2(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep2(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep2(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep2(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1);
    } else {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    }
  }
#endif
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
#ifndef AF3_BS8
#define AF3_BS8 1   // (claude: bias-stationary 4x4 quads in streamRows8_4x4K, PV8 V8T forms; 0 = C146 layout)
#endif
#ifndef AF3_PREB_NEXT
#define AF3_PREB_NEXT 1   // (claude) streamRows8_4x4K PV8: the last tile of a step loads the next step's first bias tile early (PreB form)
#endif
// (claude, ChatGPT #154) 8-bit 4 rows x 4 query tiles: streamRows8_4x3K with a fourth tile, NST=3 (56 KiB stages)
template <bool V> struct HintTag { static constexpr bool value = V; };
template <int LAST, bool ROW_HEADS, int EXPF = 16, bool SPLIT = false, bool PV8 = false, bool V8T = false, bool BT = false, int QSL = 1, bool PV8_E5 = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p) {
  constexpr int EXP_FMA = EXPF % 100; constexpr bool FZ = EXPF >= 100;   // (#756: see flFrozen16 / flFrozen8)
  constexpr bool SPARSE = (EXPF >= 200 && EXPF < 300);
  static_assert(!SPARSE || V8T, "SPARSE 8-bit requires V8T (convV non-V8T uses per-step u&1)");
  constexpr bool HOIST_U = SPARSE && (!PV8 || V8T);
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = QSL;
  // (fable, ChatGPT #477, mirroring Gemini's 16-bit P8: EXP_FMA == 26 is the EXP_FMA 24 kernel for QT = 4q + 2 with no triples - a group of
  //  EIGHT rows runs q quads on rows 0..3, q quads on rows 4..7 and ONE pair item of 8 rows x 2 query tiles: warpgroup wg takes query
  //  tile wg & 1 and rows 4 (wg >> 1) .. + 3 with the same BS8 quad loop. A pair stage holds bias 0 / 1, the second group's KV8P box in the
  //  place of bias 2 / 3 and that box's '|1' strip in a 2 KiB pad before the first group's box: 52 KiB a stage. Same arithmetic per
  //  (row, query tile, key tile) as the 4x4 + 4x3 mix: byte-identical output.)
  // (#720, reported by @Danialgharaie: QSL == 2 keeps two Q slots, item k in slot k & 1, so an item's Q is requested while the item
  //  before it still runs. V8T forms only: they have the 32 KiB to spare. Same arithmetic, byte-identical.)
  static_assert(QSL == 1 || (QSL == 2 && V8T), "two Q slots need the V8T stage sizes");
  // (claude #791, ANaka's 4q + 1 dispatch: EXP_FMA == 27 is the P8 form for 13 query tiles - a group of eight rows runs quads 0..3 and 4..7
  //  on either half, the 8-row pair 8..9 and a triple 10..12 on either half: 7 items for 8. A triple is told by its q0, isPair stays the pair)
  constexpr bool P8T = (EXP_FMA == 27);
  constexpr bool P8 = (EXP_FMA == 26) || P8T;
  constexpr int EF = (P8 || EXP_FMA == 28) ? 24 : EXP_FMA;   // 128/228: frozen 124/224 with DANIAL's 19-tile item map
  static_assert(!P8 || (PV8 && V8T && !SPLIT), "P8 is a PV8 V8T form");
  constexpr bool P8_KVB_BIAS = P8;   // (the pair item's second K / V box is requested by the BIAS producer warp, which has two requests to spare there: one cold box an issuer - the issuer-queue law)
  constexpr int KV0 = 4 * BIAS_B + (P8 ? 2048 : 0);   // (the stage's K / V block; P8: after the second box's '|1' strip)
  constexpr int K_BLK = 4 * BK * D;                // 8192 B (4 rows x 64x32 e4m3)
  static_assert(!V8T || PV8, "V8T is a PV8 form");
  constexpr int V_ROW = V8T ? 2560 : 4096;         // (V8T: a row's e4m3 [40][64] V tile, the '|1' rows 32..39 written once)
  constexpr int V_BLK = 4 * V_ROW;                 // 16384 B (4 rows x 64x32 half), V8T 10240
  constexpr int STG = KV0 + K_BLK + V_BLK;          // 57344 B/stage (V8T 51200)
  constexpr uint32_t V_TX = V8T ? 4u * 2048u : (uint32_t)V_BLK;   // (bytes the V loads bring a stage)
  constexpr int Q_TILE = 4 * BQ * D;               // 8192 B (4 rows x 64x32 e4m3)
  constexpr int Q_TRIPLE = 4 * Q_TILE;             // 32768 B (4 query tiles; name kept)
  constexpr int O_ONES = NST * STG;                // 172032
  constexpr int O_Q = O_ONES + 2048;               // 174080
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;  // 206848
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 206912 <= 232448
  static_assert(TOTAL_B + (SPARSE ? 64 : 0) <= 232448, "streamRows8_4x4K smem");
  constexpr int V8_BUF = 40 * 64;                  // (PV8) a warpgroup's e4m3 [40][64] V tile, 2 per warpgroup
  constexpr int O_V8 = (TOTAL_B + 1023) / 1024 * 1024;
  static_assert(!PV8 || V8T || O_V8 + 8 * V8_BUF <= 232448, "streamRows8_4x4K PV8 smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  auto wrSpMeta = [&](int slot, uint32_t v) __attribute__((always_inline)) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(su(spMeta + slot)), "r"(v) : "memory");
  };
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;   // (warp-uniform for ptxas, Gemini wgU: R2UR 134 -> 109; GH200 R10 8a2 kernel 1400 -13.4, 1000 -8.9, 800 0 ms a fold, bytes equal)
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = p.nk ? p.nk : ((n + BK - 1) / BK);
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  // (#890: the 4q + 1 form for any q - its triple starts at query tile 4 (q - 1) + 2 = qt1 - 3; 13 tiles: 10)
  const int triQ0 = (qt1 - 3) * BQ;
  auto isTri = [triQ0](bool pr, int q) { return P8T && !pr && q >= triQ0; };
  // (claude, #154) quads, then triples: qt1 = 4 nQuad + 3 nTrip (below: nTrip = the QUAD count, nPair = the TRIPLE
  // count, isPair = a triple item - the 4x3 names kept so the diff stays small)
  const int nPair = (4 - (qt1 % 4)) % 4;
  const int nTrip = (qt1 - 3 * nPair) / 4;
  const int qtp = nTrip + nPair;
  // (Fable dual-warp TMA law + ChatGPT single-mbarrier count=2): 3 producer warps on EXP_FMA==24 && LAST==64 (8a 1400);
  // all other 8a/8b variants stay single-warp byte-identical.
  constexpr bool MULTI_PROD = (EF == 24 && LAST == 64);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, MULTI_PROD ? 2 : 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EF == 24) ? ((FZ ? true : p.use195) ? 0x1c001c00u : 0x2c002c00u) : ((EF == 0 && (FZ ? false : p.use246)) ? 0x2c002c00u : 0x3c003c00u);
  if constexpr (V8T) {   // the '|1' rows 32..39 of every stage's four V tiles (3 x 4 x 512 B)
    if (tid < 512) {
      if ((FZ ? true : p.kv8p)) {
#pragma unroll
        for (int s = 0; s < NST; ++s)
        {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV0 + K_BLK + 8192)[tid] = 0x18181818u;
          if constexpr (P8) reinterpret_cast<uint32_t*>(smem + s * STG + 4 * BIAS_B)[tid] = 0x18181818u;   // (the pair item's second box)
        }
      } else {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int w = tid * 3 + k, slot = w >> 7;
          reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + KV0 + K_BLK + (slot & 3) * 2560 + 2048)[w & 127] = 0x18181818u;
        }
      }
    }
  } else if constexpr (PV8) {   // the '|1' rows 32..39 of all 8 e4m3 V tiles: 2^-4 (0x18), any swizzle
    if (tid < 512) {
      uint32_t* o = reinterpret_cast<uint32_t*>(smem + O_V8 + (tid >> 6) * V8_BUF + 2048) + (tid & 63) * 2;
      o[0] = 0x18181818u; o[1] = 0x18181818u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  // (fable #664b / #664c / #670 / #673: the packed dense Q exists only where the last key tile is wider than 32, so the
  //  <16> / <32> bodies carry none of its paths)
  const int qHpK = (LAST > 32) ? p.qHp : 0;
  const bool qOrdK = (LAST > 32) && ((FZ && !SPARSE) ? 1 : p.qOrd);
  const bool qHintK = (LAST > 32) && ((FZ && !SPARSE) ? 1 : p.qHint) >= 1;
  const bool bHintK = (FZ ? 0 : p.bHint) || ((LAST > 32) && (FZ ? 1 : p.qHint) >= 2);
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int c = (int)blockIdx.x;
    if constexpr (EXP_FMA == 28) {
      // DANIAL (@Danialgharaie): 19 query tiles per four rows = four quads and a triple (grid coprime to 5, R2UR=2).
      const int raw = k * G + c;
      if (raw >= p.items) return false;
      int g, qi;
      if (k < p.tailP) {
        g = (int)((unsigned)raw / 5u);
        qi = raw - 5 * g;
      } else {
        const int j = k - p.tailP, x = j * G + c;
        const int u = j * p.tailE + min(c, p.tailE), v = x - u;
        const int quads = min(u, p.tailHA) + min(v, p.tailHB);
        const bool full = c < p.tailE ? u < p.tailHA : v < p.tailHB;
        g = (int)((unsigned)p.tailP / 5u) * G + (full ? quads >> 2 : x - quads);
        qi = full ? (quads & 3) : 4;
      }
      const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
      h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      isPair = qi == 4;
      q0 = qi * 4 * BQ;
      return true;
    }
    if constexpr (P8T) {
      const int qF = qt1 / 4, nQ = 2 * (qF - 1), per = nQ + 3;
      int grp, kd;
      if (p.tailHA == 0) {
        int item;
        if (k < p.fullWaves) {
          const int rm = (int)p.rotMode;
          const uint32_t t = (uint32_t)(c + k * rm);
          const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
          item = b + k * G;
        } else { item = c + k * G; if (item >= p.items) return false; }
        grp = (int)__umulhi((uint32_t)item + 1u, p.invQ); kd = item - per * grp;
      }
      else if (k < p.tailP) { const int item = k * G + c; grp = (int)((unsigned)item / 7u); kd = item - 7 * grp; }
      else {
        const int a = p.tailHA, d = p.tailHB, tc = G - a - d, r = k - p.tailP;
        const int cls = c < a ? 0 : (c < a + d ? 1 : 2);
        const int nb = cls == 0 ? 6 : (cls == 1 ? 5 : 3), nt = cls == 0 ? 1 : (cls == 1 ? 2 : 5);
        if (r >= nb + nt) return false;
        if (r < nb) { const int j = (r < 3) ? r * G + c : 3 * G + (r - 3) * (a + d) + c; const int q5 = (int)((unsigned)j / 5u); grp = p.tailG0 + q5; kd = j - 5 * q5; }
        else {
          const int q = r - nb, j = (q == 0) ? c : (q == 1 ? G + c - a : G + d + tc + (q - 2) * tc + c - a - d);
          grp = p.tailG0 + (j >> 1); kd = 5 + (j & 1);
        }
      }
      const int rg8 = (p.rows + 7) / 8;
      int g8;
      if (!ROW_HEADS || (heads == 4 && qOrdK)) {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; g8 = r - lo * rg8;
        } else { h = (int)__umulhi((uint32_t)grp + 1u, p.invRg); g8 = grp - h * rg8; }
      } else if (heads == 4) { g8 = grp >> 2; h = grp & 3; }
      else { g8 = (int)__umulhi((uint32_t)grp + 1u, p.invH); h = grp - g8 * heads; }
      isPair = (kd == nQ);
      if (kd < nQ) { const int hf = (kd >= qF - 1) ? 1 : 0; row0 = g8 * 8 + hf * 4; q0 = (kd - hf * (qF - 1)) * 4 * BQ; }
      else if (kd == nQ) { row0 = g8 * 8; q0 = 2 * nQ * BQ; }
      else { row0 = g8 * 8 + (kd - nQ - 1) * 4; q0 = triQ0; }
      return true;
    }
    if constexpr (P8) {
      const int p8FullQ = qt1 / 4, p8PerG8 = 2 * p8FullQ + 1, p8Rg8 = (p.rows + 7) / 8;
      int item;
      if (k < p.fullWaves) {
        const int rm = (int)p.rotMode;
        const uint32_t t = (uint32_t)(c + k * rm);
        const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
        item = b + k * G;
      } else {
        item = c + k * G;
        if (item >= p.items) return false;
      }
      const uint32_t grp = __umulhi((uint32_t)item + 1u, p.invQ);
      const int qi = item - (int)grp * p8PerG8;
      int g8;
      if constexpr (ROW_HEADS) {
        if (heads == 4 && qOrdK) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else if (heads == 4) {
          g8 = (int)(grp >> 2); h = (int)(grp & 3u);
        } else {
          g8 = (int)__umulhi(grp + 1u, p.invH); h = (int)grp - g8 * heads;
        }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * p8Rg8), r = g - hi * (2 * p8Rg8), lo = (r >= p8Rg8);
          h = 2 * hi + lo; g8 = r - lo * p8Rg8;
        } else {
          h = (int)__umulhi(grp + 1u, p.invRg); g8 = (int)grp - h * p8Rg8;
        }
      }
      if (qi < p8FullQ) { isPair = false; row0 = g8 * 8; q0 = qi * 4 * BQ; }
      else if (qi < 2 * p8FullQ) { isPair = false; row0 = g8 * 8 + 4; q0 = (qi - p8FullQ) * 4 * BQ; }
      else { isPair = true; row0 = g8 * 8; q0 = p8FullQ * 4 * BQ; }
      return true;
    }
    if constexpr (SPLIT) {
      if (!split16Item(p, k, c, G, heads, q0, row0, h, isPair)) return false;
      if (heads == 4 && qOrdK) {
        const int g = row0 + h;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      }
      if constexpr (SPARSE) {
        // (#1256, ChatGPT's deal + fable's test: G is a multiple of 4, so every CTA kept ONE query quarter for all its full quartets; with
        //  sparse masks the quarters cost unequal work. Rotate the full quartets by their row group; lone quads and triples keep their
        //  place. Same items, same bytes, other owners)
        if (!isPair && (k < p.tailP || (k == p.tailP && c < p.tailE)) && (k * G + c) < p.tailHA)
          q0 = (((q0 / (4 * BQ)) - (row0 >> 2)) & 3) * (4 * BQ);
      }
      return true;
    }
    uint32_t grp;
    int qi;
    if (k < p.tailP) {
      const int rm = (int)p.rotMode;
      const uint32_t t = (uint32_t)(c + k * rm);
      const int b = (rm == 0) ? c : (int)(t - __umulhi(t + 1u, p.invG) * (uint32_t)G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      grp = __umulhi((uint32_t)item + 1u, p.invQ);
      qi = item - (int)grp * qtp;
    } else {
      if (c + k * G >= p.items) return false;
      const int j = k - p.tailP, x = j * G + c;
      const int u = j * p.tailE + min(c, p.tailE), v = x - u;
      const int D = min(u, p.tailHA) + min(v, p.tailHB);
      if ((c < p.tailE) ? (u < p.tailHA) : (v < p.tailHB)) {
        const uint32_t loc = __umulhi((uint32_t)D + 1u, p.invF);
        grp = (uint32_t)p.tailG0 + loc;
        qi = D - (int)loc * nTrip;
      } else {
        const int rr = x - D;
        const uint32_t loc = __umulhi((uint32_t)rr + 1u, p.invS);
        grp = (uint32_t)p.tailG0 + loc;
        qi = nTrip + rr - (int)loc * nPair;
      }
    }
    if constexpr (ROW_HEADS) {
      if (heads == 4 && qOrdK) {
        const int g = (int)grp;
        const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
        h = 2 * hi + lo; row0 = 4 * (r - lo * rg4);
      } else if (heads == 4) {
        row0 = (int)(grp >> 2) * 4; h = (int)(grp & 3u);
      } else {
        const int rg = (int)__umulhi(grp + 1u, p.invH);
        h = (int)grp - rg * heads; row0 = rg * 4;
      }
    } else {
      h = (int)__umulhi(grp + 1u, p.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 4 + (qi - nTrip) * 3) : (qi * 4)) * BQ;
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    if (row0 >= p.rows) {
      const uint32_t padFull = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
      uint32_t mPad = 7u;
      if constexpr (LAST < 64) { mPad |= (1u << (tiles - 1)); }
      return mPad & padFull;
    }
    const uint32_t* buf = reinterpret_cast<const uint32_t*>(p.qBias);
    const bool isRg4 = (buf[0] == 2u);
    const int qt0 = q0 >> 6;
    const int nq = (P8 && isPair) ? 2 : ((P8T ? isTri(isPair, q0) : (!P8 && isPair)) ? 3 : 4);
    const uint32_t* base = buf + 16 + ((isRg4 ? ((row0 >> 2) * heads) : 0) + h) * 32 + qt0;
    uint32_t m = base[0];
    if (qt0 + 1 < qt1) m |= base[1];
    if (nq > 2 && qt0 + 2 < qt1) m |= base[2];
    if (nq > 3 && qt0 + 3 < qt1) m |= base[3];
    if constexpr (P8) {
      if (isRg4 && isPair && row0 + 4 < p.rows) {
        const uint32_t* base2 = base + heads * 32;
        m |= base2[0];
        if (qt0 + 1 < qt1) m |= base2[1];
      }
    }
    const uint32_t spDiag = buf[1];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      if (P8 && isPair && row0 + 4 < p.rows) {
        const int rt2 = (row0 + 4) >> 6;
        if (rt2 < tiles) m |= (1u << rt2);
        if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
      }
    }
    // Single-loop LAST < 64 collapse: force short tail tile (tiles - 1) kept so consumer keeps one dense-shaped loop.
    if constexpr (LAST < 64) { m |= (1u << (tiles - 1)); }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    const int minPop = (buf[6] != 0u) ? 2 : 3;
    if (__popc(m) < minPop) m = (m | ((minPop == 2) ? 3u : 7u)) & fullM;
    return m;
  };
  if (wg == 4) {
    const uint32_t spFullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    const bool spLmCfg = SPARSE ? (reinterpret_cast<const uint32_t*>(p.qBias)[6] != 0u) : false;
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    // (fable #673, 8-bit: the bias plane is re-read by every row group of a head - last out of L2 while Q / K / V stream past.
    //  The policy is made inside the request's asm block: held in a C++ variable it cost a 64-bit register for the whole body)
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, auto HT) {
      if constexpr (decltype(HT)::value) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      } else {
        tma3(dst, m, bar, c0, c1, c2);
      }
    };
    if constexpr (MULTI_PROD) {
      // (claude: the hint is a constant of the launch - decided once, not at every request)
      auto feed = [&](auto HT) {
      const int pt = tid & 127;
      if (pt == 0) {
        uint32_t u = 0; int kvPre = 0;
        int q0, row0, h; bool isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) + (P8_KVB_BIAS ? (uint32_t)K_BLK + V_TX : 0u) : (uint32_t)(4 * BIAS_B);
          uint32_t spRem0 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
          if constexpr (SPARSE) {
            if (spLmCfg && spRem0 != spFullM) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, bBytes);
              if constexpr (BT) {
                tma3B(st,              &p.mg, full + s, q0,          0, h, HT);
                tma3B(st + BIAS_B,     &p.mg, full + s, q0 + BQ,     0, h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, q0 + 2 * BQ, 0, h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mg, full + s, q0 + 3 * BQ, 0, h, HT);
              } else {
                tma3B(st,              &p.mg, full + s, 0, q0,          h, HT);
                tma3B(st + BIAS_B,     &p.mg, full + s, 0, q0 + BQ,     h, HT);
                if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, 0, q0 + 2 * BQ, h, HT);
                if (!isPair) tma3B(st + 3 * BIAS_B, &p.mg, full + s, 0, q0 + 3 * BQ, h, HT);
              }
              if constexpr (P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
              ++u;
            }
          }
#pragma unroll 1
          for (int t = SPARSE ? (__ffs(spRem0) - 1) : kvPre; SPARSE ? (spRem0 != 0u) : (t < tiles);
               spRem0 &= (spRem0 - 1u), t = SPARSE ? (__ffs(spRem0) - 1) : (t + 1), ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            if constexpr (BT) {
              tma3B(st,              &p.mb, full + s, q0,          t * BK, h, HT);
              tma3B(st + BIAS_B,     &p.mb, full + s, q0 + BQ,     t * BK, h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0 + 2 * BQ, t * BK, h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0 + 3 * BQ, t * BK, h, HT);
            } else {
              tma3B(st,              &p.mb, full + s, t * BK, q0,          h, HT);
              tma3B(st + BIAS_B,     &p.mb, full + s, t * BK, q0 + BQ,     h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h, HT);
              if (!isPair) tma3B(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h, HT);
            }
            if constexpr (P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
          }
          kvPre = 0;
          if constexpr (!SPARSE) {
            int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
            if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
              const uint32_t bBytesN = pairN ? (uint32_t)((P8 ? 2 : 3) * BIAS_B) + (P8_KVB_BIAS ? (uint32_t)K_BLK + V_TX : 0u) : (uint32_t)(4 * BIAS_B);
              const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
              for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, bBytesN);
                if constexpr (BT) {
                  tma3B(st,              &p.mb, full + s, q0n,          pre * BK, hn, HT);
                  tma3B(st + BIAS_B,     &p.mb, full + s, q0n + BQ,     pre * BK, hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0n + 2 * BQ, pre * BK, hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0n + 3 * BQ, pre * BK, hn, HT);
                } else {
                  tma3B(st,              &p.mb, full + s, pre * BK, q0n,          hn, HT);
                  tma3B(st + BIAS_B,     &p.mb, full + s, pre * BK, q0n + BQ,     hn, HT);
                  if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn, HT);
                  if (!pairN) tma3B(st + 3 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 3 * BQ, hn, HT);
                }
                if constexpr (P8_KVB_BIAS) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
              }
            }
          }
        }
      } else if (pt == 32) {
        uint32_t u = 0; int kvPre = 0;
        int q0, row0, h; bool isPair;
        constexpr uint32_t kvBytes = (uint32_t)K_BLK + V_TX;   // (one box; a P8 pair stage brings two)
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
          uint32_t spRem32 = SPARSE ? getItemMask(q0, row0, h, isPair) : 0u;
          if constexpr (SPARSE) {
            if (spLmCfg && spRem32 != spFullM) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, (P8 && !P8_KVB_BIAS && isPair) ? 2u * kvBytes : kvBytes);
              tma3(st + KV0, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2)), h);
              if constexpr (P8 && !P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
              ++u;
            }
          }
#pragma unroll 1
          for (int t = SPARSE ? (__ffs(spRem32) - 1) : kvPre; SPARSE ? (spRem32 != 0u) : (t < tiles);
               spRem32 &= (spRem32 - 1u), t = SPARSE ? (__ffs(spRem32) - 1) : (t + 1), ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, (P8 && !P8_KVB_BIAS && isPair) ? 2u * kvBytes : kvBytes);
            if (V8T && (FZ ? true : p.kv8p)) {
              tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
              if constexpr (P8 && !P8_KVB_BIAS) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
            } else {
              if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
              else tma3(st + KV0, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
              } else tma3(st + KV0 + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
            }
          }
          kvPre = 0;
          if constexpr (!SPARSE) {
            int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
            if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
              const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
              for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
                const int s = (int)(u % NST);
                if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
                const uint32_t st = su(smem) + (uint32_t)s * STG;
                barExpect(full + s, (P8 && !P8_KVB_BIAS && pairN) ? 2u * kvBytes : kvBytes);
                if (V8T && (FZ ? true : p.kv8p)) {
                  tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2)) * tiles + pre), hn);
              if constexpr (P8 && !P8_KVB_BIAS) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
                } else {
                  if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0n >> 2) * 4 + hn) * tiles + pre);
                  else tma3(st + KV0, &p.mk8, full + s, 2 * Wd + hn*D, pre * BK, row0n);
                  if constexpr (V8T) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, pre * 128 + hn * D, row0n + r);
                  } else tma3(st + KV0 + K_BLK, &p.mq, full + s, 2 * Wd + hn*D, pre * BK, row0n);
                }
              }
            }
          }
        }
      } else if (pt == 64) {
        int q0, row0, h; bool isPair;
        const uint32_t qDst0 = su(smem) + O_Q;
        // (fable #664c: packed Q is read once, by this CTA only - first out of L2, so the re-read planes stay)
        const bool hintQ = qHintK;
        uint64_t polQ = 0; if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
        for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
          const int qs = QSLOTS == 2 ? (k & 1) : 0;
          const uint32_t qDst = qDst0 + (uint32_t)qs * (uint32_t)Q_TRIPLE;
          if (k >= QSLOTS) barWait(qEmpty + qs, (uint32_t)((k / QSLOTS - 1) & 1));
          if constexpr (SPARSE) {
            const uint32_t mTmp = getItemMask(q0, row0, h, isPair);
            const bool useLm = spLmCfg && (mTmp != spFullM);
            wrSpMeta(qs, (((uint32_t)__popc(mTmp) + (useLm ? 1u : 0u)) << 1) | ((mTmp >> (tiles - 1)) & 1u));
            wrSpMeta(4 + qs, useLm ? mTmp : 0u);
          }
          barExpect(qFull + qs, (!P8 && isPair) ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_TRIPLE);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,          row0 + h * qHpK);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ,     row0 + h * qHpK);
          if (P8 && isPair) {   // (slots [q0 | q0 + 1] of rows 0..3, then of rows 4..7)
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + 4 + h * qHpK);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + 4 + h * qHpK);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 2 * BQ, row0 + h * qHpK);
            if (!isPair) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 3 * BQ, row0 + h * qHpK);
          }
        }
      }
      return;
    };
      if (bHintK) feed(HintTag<true>{}); else feed(HintTag<false>{});
    } else {
    if ((tid & 127) == 0) {
      auto feed = [&](auto HT) {
      uint32_t u = 0; int kvPre = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst0 = su(smem) + O_Q;
      const bool hintQ1 = qHintK;   // (fable #664c, as in the multi-producer path)
      uint64_t polQ1 = 0; if (hintQ1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ1));
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        const int qs = QSLOTS == 2 ? (k & 1) : 0;
        const uint32_t qDst = qDst0 + (uint32_t)qs * (uint32_t)Q_TRIPLE;
        if (k >= QSLOTS) barWait(qEmpty + qs, (uint32_t)((k / QSLOTS - 1) & 1));
        uint32_t spRem1 = 0u;
        if constexpr (SPARSE) {
          spRem1 = getItemMask(q0, row0, h, isPair);
          const bool useLm = spLmCfg && (spRem1 != spFullM);
          wrSpMeta(qs, (((uint32_t)__popc(spRem1) + (useLm ? 1u : 0u)) << 1) | ((spRem1 >> (tiles - 1)) & 1u));
          wrSpMeta(4 + qs, useLm ? spRem1 : 0u);
        }
        barExpect(qFull + qs, ((!P8 && isPair) || isTri(isPair, q0)) ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3H(hintQ1, polQ1, qDst,          &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + h * qHpK);
        tma3H(hintQ1, polQ1, qDst + Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + h * qHpK);
        if (P8 && isPair) {   // (slots [q0 | q0 + 1] of rows 0..3, then of rows 4..7)
          tma3H(hintQ1, polQ1, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0,      row0 + 4 + h * qHpK);
          tma3H(hintQ1, polQ1, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + BQ, row0 + 4 + h * qHpK);
        } else {
          tma3H(hintQ1, polQ1, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 2 * BQ, row0 + h * qHpK);
          if (!isPair && !isTri(isPair, q0)) tma3H(hintQ1, polQ1, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, (qHpK ? 0 : h * D), q0 + 3 * BQ, row0 + h * qHpK);
        }
        const uint32_t stgBytes = P8 ? (uint32_t)(4 * BIAS_B + K_BLK) + V_TX - (isTri(isPair, q0) ? (uint32_t)BIAS_B : 0u)   // (P8: 4 bias + one box, or 2 bias + two boxes - the same bytes)
                                    : (isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
        if constexpr (SPARSE) {
          if (spLmCfg && spRem1 != spFullM) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, stgBytes);
            if constexpr (BT) {
              tma3B(st,              &p.mg, full + s, q0,          0, h, HT);
              tma3B(st + BIAS_B,     &p.mg, full + s, q0 + BQ,     0, h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, q0 + 2 * BQ, 0, h, HT);
              if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mg, full + s, q0 + 3 * BQ, 0, h, HT);
            } else {
              tma3B(st,              &p.mg, full + s, 0, q0,          h, HT);
              tma3B(st + BIAS_B,     &p.mg, full + s, 0, q0 + BQ,     h, HT);
              if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mg, full + s, 0, q0 + 2 * BQ, h, HT);
              if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mg, full + s, 0, q0 + 3 * BQ, h, HT);
            }
            tma3(st + KV0, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2)), h);
            if constexpr (P8) if (isPair) tma3(st + 2 * BIAS_B, &p.mv8t, full + s, 0, 128 * (p.kv8pAtRg + (row0 >> 2) + 1), h);
            ++u;
          }
        }
#pragma unroll 1
        for (int t = SPARSE ? (__ffs(spRem1) - 1) : kvPre; SPARSE ? (spRem1 != 0u) : (t < tiles);
             spRem1 &= (spRem1 - 1u), t = SPARSE ? (__ffs(spRem1) - 1) : (t + 1), ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          if constexpr (BT) {   // (#333: the column producer's bias, stored [h][key][query] - tiles fetched transposed)
            tma3B(st,              &p.mb, full + s, q0,          t * BK, h, HT);
            tma3B(st + BIAS_B,     &p.mb, full + s, q0 + BQ,     t * BK, h, HT);
            if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0 + 2 * BQ, t * BK, h, HT);
            if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0 + 3 * BQ, t * BK, h, HT);
          } else {
          tma3B(st,                    &p.mb,  full + s, t * BK,       q0,          h, HT);
          tma3B(st + BIAS_B,           &p.mb,  full + s, t * BK,       q0 + BQ,     h, HT);
          if (!P8 || !isPair) tma3B(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h, HT);
          if (!isPair && !isTri(isPair, q0)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h, HT);
          }
          if (V8T && (FZ ? true : p.kv8p)) {
            tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2)) * tiles + t), h);
              if constexpr (P8) if (isPair) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0 >> 2) + 1) * tiles + t), h);
          } else {
            if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0 >> 2) * 4 + h) * tiles + t);
            else tma3(st + KV0,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
            if constexpr (V8T) {
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, t * 128 + h * D, row0 + r);
            } else tma3(st + KV0+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
          }
        }
        kvPre = 0;
        if constexpr (!SPARSE) {   // KV-first: the next item's first stages, into their ordinary slots, before the wait for the query slot
          int q0n = 0, row0n = 0, hn = 0; bool pairN = false;
          if ((FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) > 0 && itemAt(k + 1, q0n, row0n, hn, pairN)) {
            const uint32_t stgBytesN = P8 ? (uint32_t)(4 * BIAS_B + K_BLK) + V_TX - (isTri(pairN, q0n) ? (uint32_t)BIAS_B : 0u)
                                         : (pairN ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX;
            const int lim = (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) < NST - 1 ? (FZ ? (QSLOTS == 2 ? 0 : 1) : p.kvf) : NST - 1;
#pragma unroll 1
            for (int pre = 0; pre < lim && pre < tiles; ++pre, ++u, ++kvPre) {
              const int s = (int)(u % NST);
              if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
              const uint32_t st = su(smem) + (uint32_t)s * STG;
              barExpect(full + s, stgBytesN);
              if constexpr (BT) {
                tma3B(st,              &p.mb, full + s, q0n,          pre * BK, hn, HT);
                tma3B(st + BIAS_B,     &p.mb, full + s, q0n + BQ,     pre * BK, hn, HT);
                if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, q0n + 2 * BQ, pre * BK, hn, HT);
                if (!pairN && !isTri(pairN, q0n)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, q0n + 3 * BQ, pre * BK, hn, HT);
              } else {
              tma3B(st,                    &p.mb,  full + s, pre * BK,       q0n,          hn, HT);
              tma3B(st + BIAS_B,           &p.mb,  full + s, pre * BK,       q0n + BQ,     hn, HT);
              if (!P8 || !pairN) tma3B(st + 2 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 2 * BQ, hn, HT);
              if (!pairN && !isTri(pairN, q0n)) tma3B(st + 3 * BIAS_B, &p.mb, full + s, pre * BK, q0n + 3 * BQ, hn, HT);
              }
              if (V8T && (FZ ? true : p.kv8p)) {
                tma3(st + KV0, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2)) * tiles + pre), hn);
              if constexpr (P8) if (pairN) tma3(st + 2 * BIAS_B, &p.mk8t, full + s, 0, 128 * ((p.kv8pAtRg + (row0n >> 2) + 1) * tiles + pre), hn);
              } else {
                if (V8T && (FZ ? true : p.k8t)) tma3(st + KV0, &p.mk8t, full + s, 0, 0, ((row0n >> 2) * 4 + hn) * tiles + pre);
                else tma3(st + KV0,       &p.mk8, full + s, 2 * Wd + hn*D, pre * BK,      row0n);
                if constexpr (V8T) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) tma3(st + KV0 + K_BLK + r * V_ROW, &p.mv8t, full + s, 0, pre * 128 + hn * D, row0n + r);
                } else tma3(st + KV0+K_BLK, &p.mq,  full + s, 2 * Wd + hn*D, pre * BK,      row0n);
              }
            }
          }
        }
      }
    };
      if (bHintK) feed(HintTag<true>{}); else feed(HintTag<false>{});
    }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  // (#333 BT: [key][query] tiles - ldmatrix.trans from key rows 16j + 8 (lane >> 4) + (lane & 7), query chunk 2 warp + ((lane >> 3) & 1))
  const uint32_t btRow = (uint32_t)(8 * (lane >> 4) + (lane & 7)), btCol = (uint32_t)(2 * warp + ((lane >> 3) & 1));
  const uint32_t btBase = smBase + btRow * 128u + ((btCol ^ (uint32_t)(lane & 7)) << 4);
  const uint32_t bBase0 = BT ? btBase : smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = BT ? btBase + 2048u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = BT ? btBase + 4096u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = BT ? btBase + 6144u : smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + K_BLK + wg * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW)), 0);
  const uint64_t v8DescHi = ((uint64_t)(16 >> 4) << 16) | (((uint64_t)(((V8T && p.kv8p) ? 2048 : 512) >> 4)) << 32) | ((uint64_t)2 << 62);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t qd0s = desc32(q0Addr);   // (tile tq: + tq * Q_TILE / 16 in the address field)
  constexpr bool BS8 = PV8 && V8T && (
#if !defined(AF3_BS8) || AF3_BS8
    true
#else
    false
#endif
  );
  const uint64_t qdBS0s = desc32(__shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * (uint32_t)Q_TILE, 0));   // (BS8: [tq = wg][row])
  const uint32_t kdBS0 = (uint32_t)desc32(__shfl_sync(~0u, smBase + (uint32_t)KV0, 0));
  const uint32_t vBS0 = __shfl_sync(~0u, smBase + (uint32_t)(KV0 + K_BLK), 0);
  uint32_t u = 0;
  const uint32_t v8Base = smBase + (uint32_t)O_V8 + (uint32_t)wg * (2u * V8_BUF);
  // (PV8) this warpgroup's KV-tile V (f16 V/256, 64 keys x 64 B, TMA 64B swizzle) -> e4m3(V/16) at [dim][permuted key], 64B swizzle.
  // Warp w takes dims 8w..8w+7: 2 ldmatrix.x4.trans give (keys 8kb + 2tig, +1; dim 8w + g) for key blocks kb = 0..7.
  auto convV = [&](int s, uint32_t par) __attribute__((always_inline)) {
    if constexpr (PV8 && !V8T) {
      const uint32_t vst = v0Stage + (uint32_t)s * STG;
      uint32_t r[8];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = 8 * (4 * j + (lane >> 3)) + (lane & 7);
        const uint32_t addr = vst + (uint32_t)key * 64u + ((uint32_t)(warp ^ ((key >> 1) & 3)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[4 * j]), "=r"(r[4 * j + 1]), "=r"(r[4 * j + 2]), "=r"(r[4 * j + 3]) : "r"(addr) : "memory");
      }
      uint32_t e[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t h = asU32(__hmul2(asH2(r[kb]), asH2(0x4c004c00u)));
        uint16_t e16;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
        e[kb] = e16;
      }
      const int nrow = warp * 8 + g;
      const uint32_t rowA = v8Base + par * (uint32_t)V8_BUF + (uint32_t)nrow * 64u;
      const uint32_t swz = (uint32_t)((nrow >> 1) & 3) << 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {   // q = 2 ch + hh: logical bytes 32 ch + 16 hh + 4 tig .. +3 = key blocks 2q, 2q + 1
        const uint32_t w = __byte_perm(e[2 * q] | (e[2 * q + 1] << 16), 0u, 0x3120);   // (#411: V^T keys 0 8 1 9 ..; one-input PRMT)
        const uint32_t L0 = (uint32_t)(16 * q + 4 * tig);
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(rowA + (L0 ^ swz)), "r"(w) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    }
  };
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    const int qs = QSLOTS == 2 ? (k & 1) : 0;
    const uint64_t qSlotOff = QSLOTS == 2 ? (uint64_t)((uint32_t)__shfl_sync(~0u, qs, 0) * ((uint32_t)Q_TRIPLE >> 4)) : 0ull;   // (address field, 16 B units)
    const uint64_t qd0 = qd0s + qSlotOff, qdBS0 = qdBS0s + qSlotOff;
    barWait(qFull + qs, (uint32_t)((k / QSLOTS) & 1));
    auto loadSpCnt = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE) return tiles;
      return (int)(__shfl_sync(~0u, rdSpMeta(qs), 0) >> 1);
    };
    auto loadSpLastT = [&]() __attribute__((always_inline)) -> int {
      if constexpr (!SPARSE || LAST < 64) return tiles - 1;
      return (__shfl_sync(~0u, rdSpMeta(qs), 0) & 1u) ? (tiles - 1) : 0;
    };
    auto applyLmMask = [&](uint32_t (&S)[16], auto nb0Tag, auto nb1Tag) __attribute__((always_inline)) {
      if constexpr (SPARSE) {
        const uint32_t lmMask = __shfl_sync(~0u, rdSpMeta(4 + qs), 0);
        constexpr int NB0 = decltype(nb0Tag)::value;
        constexpr int NB1 = decltype(nb1Tag)::value;
        if constexpr (LAST >= 64 || (P8 && !P8T)) {
#pragma unroll
          for (int nb = NB0; nb < NB1; ++nb) {
            const uint32_t lmM = 0u - ((lmMask >> (4 * nb + tig)) & 1u);
            S[2 * nb] = (S[2 * nb] & ~lmM) | (0xfc00fc00u & lmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~lmM) | (0xfc00fc00u & lmM);
          }
        } else if (lmMask != 0u) {
#pragma unroll
          for (int nb = NB0; nb < NB1; ++nb) {
            if ((lmMask >> (4 * nb + tig)) & 1u) {
              S[2 * nb] = 0xfc00fc00u;
              S[2 * nb + 1] = 0xfc00fc00u;
            }
          }
        }
      }
    };
    // (P8 pair item: bias tile wg & 1, rows + 4 and the second box for warpgroups 2 / 3; packed and made warp-uniform here so isPair is
    //  dead across the key loop - Gemini's register note)
    const int bIdx = P8 ? __shfl_sync(~0u, isPair ? (wg & 1) : wg, 0) : wg;
    const uint32_t outRowQPack = P8 ? __shfl_sync(~0u, (uint32_t)((row0 + ((isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bIdx * BQ), 0) : 0u;
    const uint32_t kvSub = P8 ? __shfl_sync(~0u, (isPair && wg >= 2) ? (uint32_t)(KV0 - 2 * BIAS_B) : 0u, 0) : 0u;
    const int rowW = P8 ? (int)(outRowQPack >> 16) : row0;
    auto writeOut = [&](int qOff, const PVAcc<true>& acc, uint32_t ovfBad = 0u, int rw = -1) __attribute__((always_inline)) {
      const int rr = rw < 0 ? wg : rw;   // (BS8: the row is the loop index r, the warpgroup owns the query tile)
      const bool live = rowW + rr < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;     // (the written sides' expCarry2(sideSum): LF_FL_PVOVF)
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOut(et, side, inv, p.vsub);
        if ((FZ ? true : p.out8)) {
          uint16_t b[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[et]) : "r"(r[et]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(rowW + rr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(rowW + rr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
            bad |= expCarry2(acc.sideSum(r, side));
            if constexpr (EF == 24) if (ovfBad & (side ? 0x80000000u : 0x00008000u)) bad |= 0x80008000u;
          }
        }
      }
      if (bad & 0x80008000u) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) { // ChatGPT #307: LAST = ceil(last/16)*16
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = qd0 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    auto loadBiasOnly = [&](int tq, int t, int s, uint32_t (&S)[16], auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
    };
    auto issueQKOnly = [&](int tq, int s, uint32_t (&S)[16], auto widthTag) __attribute__((always_inline)) {
      constexpr int N = decltype(widthTag)::value;
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = qd0 + (uint64_t)(tq * (Q_TILE >> 4));
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    // C137: early-bias LDSM for 8a PV8 (hides 4x LDSM for next Q-tile behind pv8Code + prmt + mmaOLH8; bit-exact)
    auto softmaxPV8PreB = [&](int tqNext, int t, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                              auto firstTag, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      loadBiasOnly(tqNext, t, s, Snext, widthTag, lastTag);
      if constexpr (SPARSE && IS_FIRST) {
        applyLmMask(Snext, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
      }
      __syncwarp();
      fenceR(Snext); fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
      fenceR(S); wgFence();
      mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (V8T) {
        // (#370 ChatGPT / claude: fuse next QK into PV WGMMA group across all V8T LAST widths; 0 C7512, ARRIVE 56->41)
        const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
        const uint64_t qd = qd0 + (uint64_t)(tqNext * (Q_TILE >> 4));
        if constexpr (N == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (N == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (N == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
        wgCommit();
      } else {
        wgCommit();
        issueQKOnly(tqNext, s, Snext, widthTag);
      }
    };
    auto softmaxPV8PreBN = [&](int tNext, int sNext, uint32_t phNext, int s, uint32_t (&S)[16], uint32_t (&Snext)[16], PVAcc<true>& acc,
                              __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                              auto firstTag, auto widthTag, auto nextWidthTag, auto nextLastTag) __attribute__((always_inline)) {
      constexpr int NN = decltype(nextWidthTag)::value;
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      barWait(full + sNext, phNext);                 // (claude PREB_NEXT: the next STEP's first bias tile, early, as PreB does within a step)
      loadBiasOnly(0, tNext, sNext, Snext, nextWidthTag, nextLastTag);
      __syncwarp();
      fenceR(Snext); fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
      fenceR(S); wgFence();
      mmaOLH8<PV8_E5>(acc.l, acc.o, S, (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, (uint64_t)(((v8 + 32u) >> 4) & 0x3fffu) | v8DescHi);
      if constexpr (V8T) {
        // (#370 ChatGPT / claude: fuse next QK into PV WGMMA group across all V8T LAST widths; 0 C7512, ARRIVE 56->41)
        const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)sNext * (STG >> 4));
        const uint64_t qd = qd0;
        if constexpr (NN == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (NN == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (NN == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
        wgCommit();
      } else {
        wgCommit();
        issueQKOnly(0, sNext, Snext, nextWidthTag);
      }
    };
    // (claude BS8, bias-stationary 4x4: on quad items warpgroup wg owns query tile wg for the item's four rows r = 0..3, so the
    //  stage's bias tile wg is LDSM'd ONCE into bias[] and copied into each row's score words; the 4x4 kernel sits at the smem
    //  roof and the four warpgroups used to LDSM the same four tiles: 232 -> 136 KB of smem reads a stage. Bit-exact: every
    //  row's QK starts from the same masked bias words as before. Row r's Q / K / V: Q slot [tq][row] + r 2048 B, K stage
    //  row r, V8T stage row r.)
    auto qdBS = [&](int r) __attribute__((always_inline)) { return qdBS0 + (uint64_t)(r * 128); };
    auto kdBS = [&](int s, int r) __attribute__((always_inline)) { return KD32_HI | (uint64_t)(kdBS0 - (kvSub >> 4) + (uint32_t)s * (STG >> 4) + (uint32_t)r * 128u); };
    auto v8BS = [&](int s, int r) __attribute__((always_inline)) { return vBS0 - kvSub + (uint32_t)r * ((V8T && p.kv8p) ? 512u : (uint32_t)V_ROW) + (uint32_t)s * STG; };
    // (BS8 half hold, Gemini 13:31: key blocks 0..1 of the stage's tile held in bias[0..7]; blocks 2..3 re-read per row)
    auto loadBlocks = [&](auto loTag, int t, int s, auto& S, auto widthTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int LO = decltype(loTag)::value;   // (0: blocks 0..1; 2: blocks 2..N/16-1)
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      constexpr int HI = LO == 0 ? (N / 16 < 2 ? N / 16 : 2) : N / 16;
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)bIdx * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (BT) ldsm4xT(r4, addr); else ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      if constexpr (LO <= 0 && HI > 0) loadB(0, bBase0 + bStg);
      if constexpr (LO <= 1 && HI > 1) loadB(4, bBase1 + bStg);
      if constexpr (LO <= 2 && HI > 2) loadB(8, bBase2 + bStg);
      if constexpr (LO <= 3 && HI > 3) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          if (nb < 2 * LO || nb >= 2 * HI) continue;   // (only the blocks loaded here)
          const int j = baseJ + nb * 8;
          if constexpr (SPARSE && LAST >= 64) {
            const uint32_t tmM = ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u) | ((0u - (uint32_t)(j >= n)) & 0x0000ffffu);
            S[2 * nb] = (S[2 * nb] & ~tmM) | (0xfc00fc00u & tmM);
            S[2 * nb + 1] = (S[2 * nb + 1] & ~tmM) | (0xfc00fc00u & tmM);
          } else {
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      }
    };
    auto softmaxPV8BS = [&](int s, int r, uint32_t (&S)[16], uint32_t (&Snext)[16], uint32_t (&bias)[8], PVAcc<true>& acc,
                            __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, int sQK, int rQK, int tNext, uint32_t phNext,
                            auto nextStageTag, auto firstTag, auto widthTag, auto nextWidthTag, auto nextLastTag) __attribute__((always_inline)) {
      constexpr bool NEXT_STAGE = decltype(nextStageTag)::value;
      constexpr int NN = decltype(nextWidthTag)::value;
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      const float thOff = p.pv8Th;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= (0x00008000u >> r);   // (#546: one sticky word, row r at bits 15 - r / 31 - r)
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= (0x80000000u >> r);
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldBpv8<PV8_E5>(asU32(__hmax2(cNew, kLow)), thOff);
      }
      if constexpr (NEXT_STAGE) {   // (the next stage's held blocks; the old ones died with row 3's seed)
        barWait(full + sQK, phNext);
        loadBlocks(std::integral_constant<int, 0>{}, tNext, sQK, bias, nextWidthTag, nextLastTag);
      }
      loadBlocks(std::integral_constant<int, 2>{}, tNext, sQK, Snext, nextWidthTag, nextLastTag);   // (this row's re-read blocks)
      if constexpr (SPARSE && IS_FIRST && !NEXT_STAGE) {
        applyLmMask(Snext, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
      }
      __syncwarp();
      fenceR(S);
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v8 = v8BS(s, r);
      acc.fence();
#pragma unroll
      for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<PV8_E5>(S[i], (i & 1) ? b1 : b0);
      {
        uint32_t w[8];
        w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
        w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
        w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
        w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = w[i];
      }
#pragma unroll
      for (int i = 0; i < (NN / 4 < 8 ? NN / 4 : 8); ++i) asm volatile("mov.b32 %0, %1;" : "=r"(Snext[i]) : "r"(bias[i]));   // (seed the held blocks after the pack)
      fenceR(S); fenceR(Snext); wgFence();
      {
        const uint64_t v8d = (uint64_t)((v8 >> 4) & 0x3fffu) | v8DescHi;
        mmaOLH8<PV8_E5>(acc.l, acc.o, S, v8d);
        if constexpr (N >= 48) mmaOLH8<PV8_E5>(acc.l, acc.o, S + 4, v8d + 2ull);
      }
      {
        const uint64_t kd = kdBS(sQK, rQK);
        const uint64_t qd = qdBS(rQK);
        if constexpr (NN == 16) mmaS8Tail_SS(Snext, qd, kd);
        else if constexpr (NN == 32) mmaS8Half_SS(Snext, qd, kd);
        else if constexpr (NN == 48) mmaS8_48_SS(Snext, qd, kd);
        else mmaS8_SS(Snext, qd, kd);
      }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc<true>& acc,
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      if constexpr (SPARSE && IS_FIRST) { applyLmMask(S, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{}); }
      if constexpr (PV8) {
        softmaxPV8<IS_FIRST, N, PV8_E5>(S, acc, threshold, bFold, ovfBad, V8T ? (v0Stage + (uint32_t)s * STG) : (v8Base + (u & 1u) * (uint32_t)V8_BUF), v8DescHi, p.pv8Th);
        return;
      }
      if constexpr (EF == 24) {
        softmaxPV192s<IS_FIRST, N>(s, S, acc, peaks, threshold, bFold, ovfBad, startBaseS, startStepS, (FZ ? true : p.use195) ? 8.5f : 4.5f);
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        const float th246 = (EF == 0 && (FZ ? false : p.use246)) ? 8.5f : 4.5f;   // (#246)
        threshold = __halves2half2(__float2half_rd(nf.x + th246), __float2half_rd(nf.y + th246));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) __attribute__((always_inline)) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EF, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EF, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EF, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EF, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (P8T ? isTri(isPair, q0) : (!P8 && isPair)) {
      PVAcc<true> a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      if constexpr (SPARSE) {
        barWait(full + curS, curPh);
        loadBiasOnly(0, 0, curS, carry, W64, std::false_type{});
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
        issueQKOnly(0, curS, carry, W64);
      } else {
        loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      }
      convV(curS, u & 1u);
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (PV8 && !decltype(curLast)::value) {
          softmaxPV8PreB(1, t, curS, carry, next, a0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV8PreB(2, t, curS, next, carry, a1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        }
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty + qs); }
        if constexpr (PV8 && AF3_PREB_NEXT && decltype(hasNext)::value && (LAST != 64 || !decltype(nxtLast)::value)) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8PreBN(tNxtArg, nxtS, nxtPh, curS, carry, next, a2, thresh2, bFold2, ovfBad2, firstTag, curW, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          wgWait0(); fenceR(carry); fenceR(next); a2.fence();
          if (lane == 0) barArrive(empty + curS);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
        softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, tNxtArg, nxtS, nxtPh, next, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          // (ChatGPT #370: check sign bit of final packed e4m3 PV weight on a2; always 0, clears ptxas C7512 on LAST 32/64)
          if constexpr (PV8 && V8T && (LAST == 32 || LAST == 64)) { ovfBad2 |= carry[LAST / 8 - 1] & 0x80000000u; }
          if (lane == 0) barArrive(empty + curS);
        }
        }
      };
      if constexpr (SPARSE) {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        if constexpr (!HOIST_U) { ++u; }
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep3(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          if constexpr (!HOIST_U) { ++u; }
        }
        const int spLastT = loadSpLastT();
        if constexpr (HOIST_U) { u += (uint32_t)loadSpCnt(); }
        runStep3(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
        runStep3(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
      } else {
        runStep3(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep3(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep3(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep3(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2);
    } else if constexpr (BS8) {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfAll = 0u;   // (#546: the four rows' overflow bits in one word)
      uint32_t carry[16], next[16], bias[8];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasOnly(bIdx, 0, curS, carry, W64, std::false_type{});
      if constexpr (SPARSE) {
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) bias[i] = carry[i];
      fenceR(carry); wgFence();
      mmaS8_SS(carry, qdBS(0), kdBS(curS, 0));
      wgCommit();
      wgWait0(); fenceR(carry);
      auto runStep4BS = [&](int t, int tNxtArg, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        softmaxPV8BS(curS, 0, carry, next, bias, a0, thresh0, bFold0, ovfAll, curS, 1, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV8BS(curS, 1, next, carry, bias, a1, thresh1, bFold1, ovfAll, curS, 2, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        softmaxPV8BS(curS, 2, carry, next, bias, a2, thresh2, bFold2, ovfAll, curS, 3, t, 0u, std::false_type{}, firstTag, curW, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a2.fence();
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8BS(curS, 3, next, carry, bias, a3, thresh3, bFold3, ovfAll, nxtS, 0, tNxtArg, nxtPh, std::true_type{}, firstTag, curW, nxtW, nxtLast);
          wgWait0(); fenceR(next); fenceR(carry); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          curS = nxtS; curPh = nxtPh;
        } else {
          if (lane == 0) barArrive(qEmpty + qs);
          uint32_t ovf3 = 0u;
          softmaxPV8<decltype(firstTag)::value, decltype(curW)::value, PV8_E5>(next, a3, thresh3, bFold3, ovf3, v8BS(curS, 3), v8DescHi, p.pv8Th);
          ovfAll |= ovf3 >> 3;
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
      };
      if constexpr (SPARSE) {
        runStep4BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        if constexpr (!HOIST_U) { ++u; }
        int spRem = loadSpCnt() - 3;
#pragma unroll 1
        for (; spRem > 0; --spRem) {
          runStep4BS(0, 0, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
          if constexpr (!HOIST_U) { ++u; }
        }
        const int spLastT = loadSpLastT();
        if constexpr (HOIST_U) { u += (uint32_t)loadSpCnt(); }
        runStep4BS(tiles - 2, spLastT, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
        runStep4BS(spLastT, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
        if constexpr (!HOIST_U) { ++u; }
      } else {
        runStep4BS(0, 1, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runStep4BS(t, t + 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
        runStep4BS(tiles - 2, tiles - 1, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
        runStep4BS(tiles - 1, tiles, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      }
      const int qw = P8 ? (int)(outRowQPack & 0xffffu) : (q0 + wg * BQ);
      writeOut(qw, a0, ovfAll & 0x80008000u, 0); writeOut(qw, a1, (ovfAll << 1) & 0x80008000u, 1); writeOut(qw, a2, (ovfAll << 2) & 0x80008000u, 2); writeOut(qw, a3, (ovfAll << 3) & 0x80008000u, 3);
    } else {
      PVAcc<true> a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfBad0 = 0u, ovfBad1 = 0u, ovfBad2 = 0u, ovfBad3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      if constexpr (SPARSE) {
        barWait(full + curS, curPh);
        loadBiasOnly(0, 0, curS, carry, W64, std::false_type{});
        applyLmMask(carry, std::integral_constant<int, 0>{}, std::integral_constant<int, 8>{});
        issueQKOnly(0, curS, carry, W64);
      } else {
        loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      }
      convV(curS, u & 1u);
      wgWait0(); fenceR(carry);
      // (four query tiles: carry / next alternate, so the next step's first tile lands in carry with no copy)
      auto runStep4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) __attribute__((always_inline)) {
        if constexpr (PV8 && !decltype(curLast)::value) {
          softmaxPV8PreB(1, t, curS, carry, next, a0, thresh0, bFold0, ovfBad0, firstTag, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV8PreB(2, t, curS, next, carry, a1, thresh1, bFold1, ovfBad1, firstTag, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV8PreB(3, t, curS, carry, next, a2, thresh2, bFold2, ovfBad2, firstTag, curW, curLast);
        } else {
          softmaxPV(curS, carry, a0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
          loadQK_Q(1, t, curS, curPh, next, curW, curLast);
          wgWait0(); fenceR(carry); fenceR(next); a0.fence();
          softmaxPV(curS, next, a1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
          loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
          wgWait0(); fenceR(next); fenceR(carry); a1.fence();
          softmaxPV(curS, carry, a2, peaks2, thresh2, bFold2, ovfBad2, firstTag, curW);
          loadQK_Q(3, t, curS, curPh, next, curW, curLast);
        }
        wgWait0(); fenceR(carry); fenceR(next); a2.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty + qs); }
        if constexpr (PV8 && AF3_PREB_NEXT && decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          softmaxPV8PreBN(t + 1, nxtS, nxtPh, curS, next, carry, a3, thresh3, bFold3, ovfBad3, firstTag, curW, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          wgWait0(); fenceR(next); fenceR(carry); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          curS = nxtS; curPh = nxtPh;
        } else {
        softmaxPV(curS, next, a3, peaks3, thresh3, bFold3, ovfBad3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1 == NST) ? 0 : curS + 1;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          convV(nxtS, (u + 1u) & 1u);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a3.fence();
          if (lane == 0) barArrive(empty + curS);
        }
        }
      };
      runStep4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0, ovfBad0); writeOut(q0 + BQ, a1, ovfBad1); writeOut(q0 + 2 * BQ, a2, ovfBad2); writeOut(q0 + 3 * BQ, a3, ovfBad3);
    }
  }
#endif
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
  return env >= 0 ? env != 0 : (((n >= 577 && n <= 1408) || (n >= 385 && n <= 448)) && (qt1 != 16 || qPackedOn(n) || n == 984 || n == 992));   // (Danial Gharaie: 984/992; claude: 385..448 -0.84ms 6/6 SXM, 11/12 GH200)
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
  auto launchQS = [&](auto oneSlot, auto twoSlots, auto oneFz, auto twoFz, size_t smem1, auto tag, auto twoFzSp) {   // (tag: one ready flag a kernel pair)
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
    }
    auto kernel = fz ? (two ? twoFz : oneFz) : (two ? twoSlots : oneSlot);
    const size_t smem = smem1 + (two ? QS2_MORE : 0);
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
            launchQS(streamRows8_4x4K<LAST, true, 24, true, true, true, true, 1, E5>, streamRows8_4x4K<LAST, true, 24, true, true, true, true, 2, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, true, 1, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, true, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 0>{}, E5 ? streamRows8_4x4K<LAST, true, 224, true, true, true, true, 2, true> : nullptr);
          } else if (ps.pv8t) {
            ++V8T_LAUNCHES;
            launchQS(streamRows8_4x4K<LAST, true, 24, true, true, true, false, 1, E5>, streamRows8_4x4K<LAST, true, 24, true, true, true, false, 2, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, false, 1, E5>, streamRows8_4x4K<LAST, true, 124, true, true, true, false, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 4>{}, E5 ? streamRows8_4x4K<LAST, true, 224, true, true, true, false, 2, true> : nullptr);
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
        launchQS(streamRows8_4x4K<LAST, RHV, 26, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 26, false, true, true, BTV, 2, E5>, streamRows8_4x4K<LAST, RHV, 126, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 126, false, true, true, BTV, 2, E5>, SMEM_P8, std::integral_constant<int, (E5 ? 100 : 0) + 8 + (RHV ? 1 : 0) + (BTV ? 2 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 226, false, true, true, BTV, 2, true> : nullptr);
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
        launchQS(streamRows8_4x4K<LAST, RHV, 27, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 27, false, true, true, BTV, 2, E5>, streamRows8_4x4K<LAST, RHV, 127, false, true, true, BTV, 1, E5>, streamRows8_4x4K<LAST, RHV, 127, false, true, true, BTV, 2, E5>, SMEM_P8, std::integral_constant<int, (E5 ? 100 : 0) + 20 + (RHV ? 1 : 0) + (BTV ? 2 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 227, false, true, true, BTV, 2, true> : nullptr);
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
            launchQS(streamRows8_4x4K<48, true, 24, false, true, true, BTV, 1, true>, streamRows8_4x4K<48, true, 24, false, true, true, BTV, 2, true>, streamRows8_4x4K<48, true, 124, false, true, true, BTV, 1, true>, streamRows8_4x4K<48, true, 128, false, true, true, BTV, 2, true>, SMEM8T, std::integral_constant<int, 118 + (BTV ? 1 : 0)>{}, streamRows8_4x4K<48, true, 228, false, true, true, BTV, 2, true>);
          };
          if (ps.biasT) launch19(std::true_type{}); else launch19(std::false_type{});
          return;
        }
      }
      if (ps.pv8t && ps.biasT) {
        ++V8T_LAUNCHES;
        launchQS(streamRows8_4x4K<LAST, RHV, 24, false, true, true, true, 1, E5>, streamRows8_4x4K<LAST, RHV, 24, false, true, true, true, 2, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, true, 1, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, true, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 12 + (RHV ? 1 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 224, false, true, true, true, 2, true> : nullptr);
        return;
      }
      if (ps.pv8t) {
        ++V8T_LAUNCHES;
        launchQS(streamRows8_4x4K<LAST, RHV, 24, false, true, true, false, 1, E5>, streamRows8_4x4K<LAST, RHV, 24, false, true, true, false, 2, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, false, 1, E5>, streamRows8_4x4K<LAST, RHV, 124, false, true, true, false, 2, E5>, SMEM8T, std::integral_constant<int, tOff + 16 + (RHV ? 1 : 0)>{}, E5 ? streamRows8_4x4K<LAST, RHV, 224, false, true, true, false, 2, true> : nullptr);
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
  if (spMode == 2 && spLm64Env() > 0) return false;
  if (!spLenOk(p.n, false) || spTiles < 4 || spTiles > 32) return false;
  if (p.heads != 4 || p.rows != p.n || p.qBias != nullptr) return false;
  if (!approxExpAllowed() || mode != 3 || !lfmath::allowApprox()) return false;
  Params ps = p;
  ps.bHint = (uint8_t)(biasHintMode() & 1);
  return flFrozen16(ps, true) || (allowNo195 && flFrozen16No195(ps, true));
}
extern "C" __attribute__((weak)) bool spSoftWgmmaSelect(
    const void* smpPtr, const void* qPtr, const void* kPtr,
    int qLayout, int kInfo, int kvRg4, uint32_t* spBuf,
    int n, int heads, int spDiag, int minKeep,
    uint32_t shKey, uint32_t shAll, int poolPct, int thrPct,
    float massFloor, float qkScale, bool is8, cudaStream_t stream);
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
  psSel.tailHB = (!spDiagSetEnv() && isConfSlot && spModeEnv() == 2) ? 3 : spDiagEnv();
  psSel.tailP = (int)SP_SHORT_TILES; psSel.tailTotS = spShortLvlEnv() >= 2 ? (int)SP_SHORT_TILES : 0;     // (#1245)
  psSel.pv8Th = spTauEnv();
  psSel.scale = (float)spRowTilePctEnv() * 0.01f;
  auto runSelK = [&](auto btTag) {
    constexpr bool BTV = decltype(btTag)::value;
    auto kernel = streamRows_spSelK<BTV>;
    static LF_TLS bool sReady = false;
    if (!sReady) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SEL_SMEM)); sReady = true; }
    // trunkPdlLaunchMask forwards (psSel, qPtr, kPtr, qLayout, kStrideInfo) identically to BOTH PDL and non-PDL launches.
    const bool s1Fast = (spLm64Env() <= 0 && psSel.tailE == 2 && psSel.qBias != nullptr && spS1FastEnv() > 0);
    const int selKInfo = (spLm64Env() > 0) ? kStrideInfo : (s1Fast ? -2 : -1);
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
      if (spSoftWgmmaSelect && spSoftWgmmaSelect(
              psSel.qBias, qPtr, kPtr, qLayout, kStrideInfo, kvRg4,
              reinterpret_cast<uint32_t*>(psSel.out), pIn.n, pIn.heads,
              psSel.tailHB, psSel.tailHA, (uint32_t)psSel.tailP, (uint32_t)psSel.tailTotS,
              spPoolEnv(), spThrEnv(is8), (float)spFloorEnv() * 0.01f, qkSc, is8, STREAM)) {
        return;
      }
      const SpwLay sl = spwLay(pIn.n);
      static LF_TLS bool wReady = false;
      if (!wReady) { CK(cudaFuncSetAttribute(streamRows_spSoftK, cudaFuncAttributeMaxDynamicSharedMemorySize, 215040)); wReady = true; }
      trunkPdlLaunchMask<3>(trunkPdlMask(is8, pIn.n), streamRows_spSoftK, dim3((unsigned)(g8Cnt < 33 ? g8Cnt : 33), (unsigned)pIn.heads), dim3(512), (size_t)sl.total,
                            psSel, qPtr, kPtr, qLayout, kStrideInfo, kvRg4, spPoolEnv(), spThrEnv(is8), (float)spFloorEnv() * 0.01f, qkSc);
    } else trunkPdlLaunchMask<3>(trunkPdlMask(is8, pIn.n), streamRows_spMode2QkK,
                          dim3((unsigned)g8Cnt, (unsigned)pIn.heads), dim3(256), 0u,
                          psSel, qPtr, kPtr, qLayout, kStrideInfo, kvRg4,
                          spPStepEnv(), spRStepEnv(), massTgt, qkSc);
  }
}
// Byte-exact template-stack D=16 R=4 rows x TQ=2 query tiles (QT=16 / L=1000: beats LONG_BIAS by -13..-17 ms on 132 SMs).
// 4D grouped K+V TMA (16 KiB/stage), 3D 4-row unswizzled Q/G TMA, register-A qa0/qa1 + register gate ga/gb (immediate qEmpty
// release before K-loop), NST=4, QSLOTS=2 (198,752 B SMEM), single m64n*k16 QK, mmaOL16 PV+L, and D=16 gated uint2 writeback.
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 4, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;              // 4096 B (2048 K + 2048 V)
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;    // 32768 B/stage (2 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 8192 B (4 rows x 64x16 half)
  constexpr int Q_PAIR = 4 * Q_TILE;              // 32768 B (Q0, G0, Q1, G1 x 4 rows)
  constexpr int O_ONES = NST * STG;               // 131072
  constexpr int O_Q = O_ONES + 2048;              // 133120
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 198656
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 198752 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        barExpect(qFull + qs, Q_PAIR);
        tma3(dst + 0 * Q_TILE, &p.mq8, qFull + qs, h * D,          q0, row0);
        tma3(dst + 1 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q0, row0);
        tma3(dst + 2 * Q_TILE, &p.mq8, qFull + qs, h * D,          q1, row0);
        tma3(dst + 3 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q1, row0);
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, STG);
          tma3(st,          &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t qSlotOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 2048u;
    const half* Q0s = reinterpret_cast<const half*>(smem + qSlotOff + 0 * Q_TILE);
    const half* G0s = reinterpret_cast<const half*>(smem + qSlotOff + 1 * Q_TILE);
    const half* Q1s = reinterpret_cast<const half*>(smem + qSlotOff + 2 * Q_TILE);
    const half* G1s = reinterpret_cast<const half*>(smem + qSlotOff + 3 * Q_TILE);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], ga0[2], gb0[2], ga1[2], gb1[2];
    qa0[0] = q2(Q0s, ql, qe);     qa0[1] = q2(Q0s, ql + 8, qe);
    qa0[2] = q2(Q0s, ql, qe + 8); qa0[3] = q2(Q0s, ql + 8, qe + 8);
    qa1[0] = q2(Q1s, ql, qe);     qa1[1] = q2(Q1s, ql + 8, qe);
    qa1[2] = q2(Q1s, ql, qe + 8); qa1[3] = q2(Q1s, ql + 8, qe + 8);
    if (!p.noGate) {
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        const int e = et * 8 + qe;
        ga0[et] = *reinterpret_cast<const uint32_t*>(G0s + ql * D + e);
        gb0[et] = *reinterpret_cast<const uint32_t*>(G0s + (ql + 8) * D + e);
        ga1[et] = *reinterpret_cast<const uint32_t*>(G1s + ql * D + e);
        gb1[et] = *reinterpret_cast<const uint32_t*>(G1s + (ql + 8) * D + e);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qSlot);
    float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, ovfBad0 = 0u, bFold1 = 0u, ovfBad1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint32_t* qa = tq == 0 ? qa0 : qa1;
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa, kd);
      else mmaS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) {
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(__hmax2(cOld, kLow));
            const float2 cf = __half22float2(__hmax2(cNew, kLow));
            const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
            for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB279(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
        const uint32_t start = startBaseS + (uint32_t)s * startStepS;
        fenceF(o); fenceF(l);
        auto doExp = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          S[4 * kk + 0] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 0], b0) : ex2h2Fold279(S[4 * kk + 0], b0);
          S[4 * kk + 2] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 2], b0) : ex2h2Fold279(S[4 * kk + 2], b0);
          S[4 * kk + 1] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 1], b1) : ex2h2Fold279(S[4 * kk + 1], b1);
          S[4 * kk + 3] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 3], b1) : ex2h2Fold279(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        };
        doExp(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
        wgFence();
        auto issue16 = [&](int kk) {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        };
        issue16(0);
        if constexpr (N >= 32) issue16(1);
        if constexpr (N >= 48) issue16(2);
        if constexpr (N >= 64) issue16(3);
        wgCommit();
        return;
      }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
      softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceF(o1); fenceF(l1);
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceF(o1); fenceF(l1);
        if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, const float (&o)[8], const float (&l)[4], const uint32_t (&ga)[2], const uint32_t (&gb)[2], uint32_t ovfBad) {
      if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) {
        const int i0 = qOff + warp * 16 + g, i1 = i0 + 8;
        if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
          atomicExch(&LF_FL_PVOVF, 1u);
      }
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    writeOut(q0,      o0, l0, ga0, gb0, ovfBad0);
    writeOut(q0 + BQ, o1, l1, ga1, gb1, ovfBad1);
  }
#endif
}
// Template-stack D=16 R=4 rows x TQ=4/3 query tiles (4x4/4x3 mixed with fillTailBal + rotMode, 3 producer warps,
// bias L2::evict_last, NST=3, 1-slot Q + 1-slot G = 215,120 B SMEM, FP16 mmaOL16h + 0x0300 fold + LF_FL_PVOVF guard;
// 4x4 schedule concept credited to CARBON Wave 4, retaining WARP proxy fences on both Q and G release paths).
template <int LAST, int EXP_FMA = 27>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x4K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 3;
  constexpr int KV_ROW = BK * D * 4;              // 4096 B (2048 K + 2048 V)
  constexpr int STG = 4 * BIAS_B + 4 * KV_ROW;    // 49152 B/stage (4 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 8192 B (4 rows x 64x16 half)
  constexpr int Q_QUAD = 4 * Q_TILE;              // 32768 B (4 query tiles)
  constexpr int G_QUAD = 4 * Q_TILE;              // 32768 B (4 gate tiles)
  constexpr int O_ONES = NST * STG;               // 147456
  constexpr int O_Q = O_ONES + 2048;              // 149504
  constexpr int O_G = O_Q + Q_QUAD;               // 182272
  constexpr int O_BARS = O_G + G_QUAD;            // 215040
  constexpr int TOTAL_B = O_BARS + (2 * NST + 4) * 8; // 215120 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull  = qEmpty + 1;
  uint64_t* gEmpty = gFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ;
  const int nTrip = (4 - (qt1 & 3)) & 3;
  const int nQuad = (qt1 - 3 * nTrip) >> 2;
  const int qtp = nQuad + nTrip;
  const int G = (int)gridDim.x, c = (int)blockIdx.x;
  const int rotMode = ((G % qtp) == 0) ? 1 : 0;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 2); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    barInit(gFull, 1); barInit(gEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTri) -> bool {
    int item;
    if (k < p.tailP) {
      const int b = (rotMode == 0) ? c : ((c + k) % G);
      item = b + k * G;
      if (item >= p.items) return false;
    } else {
      if (c + k * G >= p.items) return false;
      item = tailBalItem(p, k, c, G, qtp, nQuad);
    }
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    const int qi = rem - h * qtp;
    row0 = rg * 4;
    isTri = (qi >= nQuad);
    q0 = (isTri ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pt = tid & 127;
    if (pt == 0) {
      auto tma3B = [&](uint32_t dst, uint64_t* bar, int c0, int c1, int c2) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(&p.mb), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      };
      uint32_t u = 0;
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
        const uint32_t bBytes = (isTri ? 3u : 4u) * (uint32_t)BIAS_B;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, bBytes);
          tma3B(st + 0 * BIAS_B, full + s, t * BK, q0,          h);
          tma3B(st + 1 * BIAS_B, full + s, t * BK, q0 + BQ,     h);
          tma3B(st + 2 * BIAS_B, full + s, t * BK, q0 + 2 * BQ, h);
          if (!isTri) tma3B(st + 3 * BIAS_B, full + s, t * BK, q0 + 3 * BQ, h);
        }
      }
    } else if (pt == 32) {
      uint32_t u = 0;
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, 4u * (uint32_t)KV_ROW);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 4 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    } else if (pt == 64) {
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
        const uint32_t qBytes = (isTri ? 3u : 4u) * (uint32_t)Q_TILE;
        if (k > 0) barWait(qEmpty, (uint32_t)(k - 1) & 1u);
        const uint32_t qDst = su(smem) + O_Q;
        barExpect(qFull, qBytes);
        tma3(qDst + 0 * Q_TILE, &p.mq8, qFull, h * D, q0,          row0);
        tma3(qDst + 1 * Q_TILE, &p.mq8, qFull, h * D, q0 + BQ,     row0);
        tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        if (!isTri) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, h * D, q0 + 3 * BQ, row0);
        if (!p.noGate) {
          if (k > 0) barWait(gEmpty, (uint32_t)(k - 1) & 1u);
          const uint32_t gDst = su(smem) + O_G;
          barExpect(gFull, qBytes);
          tma3(gDst + 0 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0,          row0);
          tma3(gDst + 1 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + BQ,     row0);
          tma3(gDst + 2 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + 2 * BQ, row0);
          if (!isTri) tma3(gDst + 3 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + 3 * BQ, row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  auto foldB16H = [](uint32_t x) -> uint32_t {
    uint32_t b;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x03000300u));
    return b;
  };
  auto mmaOL16H = [](uint32_t (&l)[2], uint32_t (&o)[4], const uint32_t* a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, 1, 1, 1, 1;\n"
                 : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTri;
  for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
    barWait(qFull, (uint32_t)k & 1u);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    auto prepQ = [&](int tq, uint32_t (&qa)[4]) {
      const half* Qs = reinterpret_cast<const half*>(smem + O_Q + (uint32_t)tq * Q_TILE + (uint32_t)wg * 2048u);
      qa[0] = q2(Qs, ql, qe);     qa[1] = q2(Qs, ql + 8, qe);
      qa[2] = q2(Qs, ql, qe + 8); qa[3] = q2(Qs, ql + 8, qe + 8);
    };
    prepQ(0, qa0);
    prepQ(1, qa1);
    prepQ(2, qa2);
    if (!isTri) prepQ(3, qa3);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, b0);
      if constexpr (N >= 32) loadB(4, b0 ^ 0x20u);
      if constexpr (N >= 48) loadB(8, b0 ^ 0x40u);
      if constexpr (N >= 64) loadB(12, b0 ^ 0x60u);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      const uint32_t* qaPtr = (tq == 0) ? qa0 : (tq == 1) ? qa1 : (tq == 2) ? qa2 : qa3;
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qaPtr, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qaPtr, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qaPtr, kd);
      else mmaS(S, qaPtr, kd);
      wgCommit();
    };
    auto softmaxPVH = [&](int tqIdx, int s, uint32_t (&S)[16], uint32_t (&o)[4], uint32_t (&l)[2],
                          __half2& threshold, uint32_t& bFold, uint32_t& ovfPack, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(5.5f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * tqIdx));
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * tqIdx));
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
          o[0] = asU32(__hmul2(asH2(o[0]), c0h)); o[1] = asU32(__hmul2(asH2(o[1]), c1h));
          o[2] = asU32(__hmul2(asH2(o[2]), c0h)); o[3] = asU32(__hmul2(asH2(o[3]), c1h));
          l[0] = asU32(__hmul2(asH2(l[0]), c0h)); l[1] = asU32(__hmul2(asH2(l[1]), c1h));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldB16H(asU32(__hmax2(cNew, kLow)));
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      asm volatile("" : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(l[0]), "+r"(l[1]));
      auto doExp = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      };
      doExp(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
      wgFence();
      auto issue16 = [&](int kk) {
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16H(l, o, S + 4 * kk, vd);
      };
      issue16(0);
      if constexpr (N >= 32) issue16(1);
      if constexpr (N >= 48) issue16(2);
      if constexpr (N >= 64) issue16(3);
      wgCommit();
    };
    const bool live = row0 + wg < p.rows;
    auto writeOutH = [&](int tq, int qOff, const uint32_t (&o)[4], const uint32_t (&l)[2], uint32_t ovfPack) {
      const half* Gs = reinterpret_cast<const half*>(smem + O_G + (uint32_t)tq * Q_TILE + (uint32_t)wg * 2048u);
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = 1.f / __low2float(asH2(side ? l[1] : l[0]));
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const float2 ov = __half22float2(asH2(o[2 * et + side]));
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
          } else {
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(Gs + (ql + side * 8) * D + et * 8 + qe);
            const float2 gv = __half22float2(asH2(gw));
            r[et] = asU32(__floats2half2_rn(ov.x * inv * sg(gv.x), ov.y * inv * sg(gv.y)));
          }
        }
        if (live && i < n) {
          bad |= expCarry2(asU32(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), asH2(l[side]))));
          bad |= expCarry2(o[side]) | expCarry2(o[2 + side]);
          if (ovfPack & ((side ? 2u : 1u) << (2 * tq))) bad |= 0x80008000u;
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
      if (bad & 0x80008000u) atomicExch(p.pvOvf, 1u);
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    uint32_t carry[16], next[16];
    int curS = (int)(u % NST);
    uint32_t curPh = (u / NST) & 1u;
    if (isTri) {
      uint32_t o0[4] = {}, l0[2] = {}, o1[4] = {}, l1[2] = {}, o2[4] = {}, l2[2] = {};
      __half2 th0 = __float2half2_rn(-65504.f), th1 = __float2half2_rn(-65504.f), th2 = __float2half2_rn(-65504.f);
      uint32_t bf0 = 0u, bf1 = 0u, bf2 = 0u, ovfPack = 0u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPVH(0, curS, carry, o0, l0, th0, bf0, ovfPack, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(1, curS, next, o1, l1, th1, bf1, ovfPack, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry);
        softmaxPVH(2, curS, carry, o2, l2, th2, bf2, ovfPack, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry);
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      if (!p.noGate) barWait(gFull, (uint32_t)k & 1u);
      writeOutH(0, q0,          o0, l0, ovfPack);
      writeOutH(1, q0 + BQ,     o1, l1, ovfPack);
      writeOutH(2, q0 + 2 * BQ, o2, l2, ovfPack);
      if (!p.noGate) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(gEmpty);
      }
    } else {
      uint32_t o0[4] = {}, l0[2] = {}, o1[4] = {}, l1[2] = {}, o2[4] = {}, l2[2] = {}, o3[4] = {}, l3[2] = {};
      __half2 th0 = __float2half2_rn(-65504.f), th1 = __float2half2_rn(-65504.f);
      __half2 th2 = __float2half2_rn(-65504.f), th3 = __float2half2_rn(-65504.f);
      uint32_t bf0 = 0u, bf1 = 0u, bf2 = 0u, bf3 = 0u, ovfPack = 0u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPVH(0, curS, carry, o0, l0, th0, bf0, ovfPack, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(1, curS, next, o1, l1, th1, bf1, ovfPack, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry);
        softmaxPVH(2, curS, carry, o2, l2, th2, bf2, ovfPack, firstTag, curW);
        loadQK_Q(3, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(3, curS, next, o3, l3, th3, bf3, ovfPack, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next);
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next);
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      if (!p.noGate) barWait(gFull, (uint32_t)k & 1u);
      writeOutH(0, q0,          o0, l0, ovfPack);
      writeOutH(1, q0 + BQ,     o1, l1, ovfPack);
      writeOutH(2, q0 + 2 * BQ, o2, l2, ovfPack);
      writeOutH(3, q0 + 3 * BQ, o3, l3, ovfPack);
      if (!p.noGate) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(gEmpty);
      }
    }
  }
#endif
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

__device__ __forceinline__ int tkV8tOff(int r, int d, int k) {
  const int kChunk = k >> 4;
  const int kInChunk = ((k & 7) << 1) | ((k >> 3) & 1);
  const int col = ((kChunk ^ ((d >> 1) & 3)) << 4) | kInChunk;
  return 8192 + (d >> 3) * 2048 + r * 512 + (d & 7) * 64 + col;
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
          const bool useBlk32k = use4x2 && blk32kBuf && blk32kL == n && rows == (size_t)n && (at & 3u) == 0 && (r & 3u) == 0;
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
              const cuuint64_t shape4[] = { 32, (cuuint64_t)BK, (cuuint64_t)(8 * blk32kT), (cuuint64_t)r };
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
            const bool use4x4_16 = lm64Force4x4 || (!short4x3 && (((fl4x4Env > 0 || (fl4x4Env < 0 && fl4x3Env < 0 && ((qt1 % 4) != 1 || avoid4x3L64))) &&
                                     fl4x3Env <= 0 && pvHaccMode16 >= 1 && n >= 961 && n <= flFastMax(false)) || useP8_600));
            const bool use4x3_qpk = !use4x4_16 && use4x3_16 && !avoid4x3L64 && fl4x3B32On(n);
            if (qPacked && ((!use4x4_16 && !use4x3_qpk) || !p.qHp)) {
              fprintf(stderr, "flash90: 16b packed Q (AF3_Q16_PACKED) not taken at %d tokens (use4x4=%d use4x3=%d qHp=%d)\n", n, (int)use4x4_16, (int)use4x3_qpk, p.qHp);
              lfExit(1);
            }
            if (use4x4_16) {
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
                  const int lastW16 = (last <= 16) ? 16 : (last <= 32) ? 32 : (last <= 48) ? 48 : BK;
                  const bool isP8_16 = flP8_16 && (lastW16 == 64 || lastW16 == 32) && (qt1 % 4) == 2 &&
                                       ((n % 8) == 0 || (p8Any16 && useRh4x4 && !p.qHp && !p.biasT));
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
                if (last <= 16) streamRows8_4x4<16>(p, sms, useRh8, pvHaccMode8);
                else if (last <= 32) streamRows8_4x4<32>(p, sms, useRh8, pvHaccMode8);
                else if (last <= 48) streamRows8_4x4<48>(p, sms, useRh8, pvHaccMode8);
                else streamRows8_4x4<BK>(p, sms, useRh8, pvHaccMode8);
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
