// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, P's row sums by the tensor cores, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). A 48-wide head splits as 32 + 16 channels (64B + 32B swizzles): 4 TMA loads per key tile
// instead of 6, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16 (half the wgmmas),
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.
#pragma once
#include "flash90.cuh"

namespace tk90 {
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;  // 32-ch plane 4 KB + 16-ch plane 2 KB = 6 KB
template <int R, int NST, bool QKV = false, bool SINGLE = false> struct Lay {
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;                       // bias r ... | K (32+16) | V (32+16)
  static constexpr int QG = R * (QKV ? 1 : 2) * KV_B;                                   // an item's queries and gates: Q r, G r ... (96-byte rows, two slots)
  // One work item per block needs no next query buffer. Each warp
  // stages its result over its own 16 query rows after consuming Q.
  static_assert(!SINGLE || R == 1);
  static constexpr int QGS = NST * STAGE, YS = QGS + (SINGLE ? 0 : 2 * QG);
  static constexpr int BARS = YS + (SINGLE ? QG : R * BQ * D * 2);
  static constexpr int BYTES = BARS + (4 * NST + 4) * 8 + 1024;   // (opus: + the V halves' full/empty, splitRel)
  static constexpr int THREADS = R * 128 + 32;
};

struct Params {
  CUtensorMap mq32;          // qkvg f16 [rows][n][4W]: box {32, 64, 1}, 64B swizzle (channels 0..31 of K or V)
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: box {16, 64, 1}, 32B swizzle (channels 32..47 of K or V)
  CUtensorMap mb;            // bias f16 [heads][n][stride]: box {64, 64, 1}, 128B swizzle
  CUtensorMap mg;            // qkvg again, box {48, 64, 1} unswizzled: an item's q and gate tiles
  half* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale;
  float e8;                  // > 0: the output e4m3 at that scale, a byte an element (the FP8 output projection's operand)
  bool splitRel = false;     // (opus, with Gemini: a stage's bias + K and its V on barriers of their own - the bias and K of tile
                             // t + 2 asked for once Q K^T(t) has read them, not after P V(t). AF3_TOK_SPLIT=0 off)
  bool biasPre = false;      // (opus, after Gemini: the bias is no kernel's output this step - made before the steps - so a
                             // one-item block's first stages ask for their bias tiles before the programmatic wait)
  bool headOuter = false;    // (ChatGPT: [head][sample][qg] order keeps KV contiguous while shrinking bias reuse distance 16x at long n)
  bool pack = false;         // (ChatGPT Board #72/#73/#74: pack odd-QT tail into 4x1 (+2H for QT%4==1) items to drop a wave on 132 SMs)
  int packFirst = 0;         // (nReg % gridDim.x: O(1) per-CTA NST=3 selector)
  // Flat fields for 6WG/7WG (occupy the 576..640 hole on CUDA 13 alignas(128) and grow 576->640 on CUDA 12.8 alignas(64);
  // avoids GCC PR103681 ABI-17 derived-struct tail-padding disagreement between host g++<=11 and nvcc device EDG).
  const half* qkvg = nullptr;
  int perH = 0, c6 = 0, rem = 0;
  bool halfEpi = false;
};
static_assert(offsetof(Params, qkvg) == 576 && sizeof(Params) == 640, "tk90::Params flat ABI");
struct R2TailParams : Params {
  CUtensorMap mq32T;         // qkvg f16 box {32, 16, 1}, 64B swizzle (1,024 B)
  CUtensorMap mqT;           // qkvg f16 box {16, 16, 1}, 32B swizzle (512 B)
  CUtensorMap mbT;           // bias f16 box {16, 64, 1}, 32B swizzle (2,048 B)
};
using SixWgParams = Params;
inline LF_TLS bool TOK90_BIASPRE = false;   // (set around a call by a caller whose bias is not rewritten in the step)
// (set around a call by the caller that wants e4m3 out; RAN says the kernel took it)
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
// (fable + gemini, AF3_QKVG8=3: TOK90_VT8 holds e4m3 V^T tiles; TOK90_VT8_SCALE maps stored e4m3 -> true V incl. tokV256;
//  TOK90_VT8_RAN is set ONLY by the tok90_*_pv8tK launch that reads TOK90_VT8.)
inline LF_TLS const uint8_t* TOK90_VT8 = nullptr;
// (fable, AF3_QKVG8=6, for Gemini's e4m3 Q K^T consumer: this block's [row][2048] e4m3 Q / K - layout at dgemm90::MixP::qk8 -
//  with qBias and the logit scale already in. A launch that reads it sets TOK90_QK8_RAN; qkvg's f16 q / k columns are then
//  NOT written. Null: f16 q / k as before)
inline LF_TLS const uint8_t* TOK90_QK8 = nullptr;
inline LF_TLS bool TOK90_QK8_RAN = false;
inline LF_TLS float TOK90_VT8_SCALE = 0.f;
inline LF_TLS bool TOK90_VT8_RAN = false;
struct VtParams : Params {
  CUtensorMap mvt;           // [samples * heads][nT64 * 24][128 B] e4m3 V^T, unswizzled
  float vtScale = 0.f;
  int qtEven = 0;
};
__device__ unsigned TOK_S192_OVF_MASK = 0u;
__device__ int TOK_S192_OVF_MAX = 0;

#if LF_FL90
FL90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
FL90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
FL90_DEVI __half2 tokSigH2(__half2 g) {
  const __half2 hHalf = __float2half2_rn(0.5f);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(asU32(__hmul2(g, hHalf))));
  return __hfma2(asH2(t), hHalf, hHalf);
}
FL90_DEVI uint16_t tokPackE8H2(__half2 y) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(asU32(y)));
  return e;
}
#endif
inline CUtensorMapL2promotion tokL2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap tokMap3(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "tok90 tokMap3 failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
inline bool tokMap4(CUtensorMap& m, CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 4> dims,
                    std::array<uint64_t, 3> strides, std::array<uint32_t, 4> box,
                    CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  const cuuint32_t es[4] = { 1, 1, 1, 1 };
  return tc5a::encoder()(&m, t, 4, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline CUtensorMapL2promotion tokKvL2p(int n) {
  static const int v = getenv("AF3_TOK_KV_L2P") ? atoi(getenv("AF3_TOK_KV_L2P")) : -1; // -1=auto (n>832 ? NONE : 256B)
  return tokL2pEnum(v >= 0 ? v : (n > 832 ? 0 : 3));
}
inline CUtensorMapL2promotion tokBL2p(int n) {
  static const int v = getenv("AF3_TOK_B_L2P") ? atoi(getenv("AF3_TOK_B_L2P")) : -1; // -1=auto (n>832 ? NONE : 256B)
  return tokL2pEnum(v >= 0 ? v : (n > 832 ? 0 : 3));
}
inline bool tokH2EpiOn() {
  static const bool on = !(getenv("AF3_TOK_H2EPI") && !atoi(getenv("AF3_TOK_H2EPI")));
  return on && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}

// (E8: the output e4m3 at p.e8 - a template parameter: tested at run time it cost every launch)
template <int R, int NST, int MB, bool E8 = false, bool QKV = false, bool PIPE = false, bool SHORT_K = false>
__global__ void __launch_bounds__(R * 128 + 32, MB) tok90K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr bool SINGLE = MB >= 3;
  using L = Lay<R, NST, QKV, SINGLE>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // (opus: pointer arithmetic keeps it SHARED - through uintptr_t every plain access was a generic LD/ST)
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* fullV = qEmpty + 2;
  uint64_t* emptyV = fullV + NST;
  const bool spl = p.splitRel;
  constexpr uint32_t KBB = R * BIAS_B + KV_B;     // (a stage's bias and K bytes; V is KV_B)
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + R - 1) / R;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < 2; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    for (int s = 0; s < NST; ++s) { barInit(fullV + s, 1); barInit(emptyV + s, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = SINGLE && p.biasPre && (int)blockIdx.x < p.items;
  if (bPre && wg == R && lane == 0) {     // (the first stages' bias tiles: the whole stage's bytes expected now, K and V after the wait)
    const int qg0 = ((int)blockIdx.x % QGN) * R, rest0 = (int)blockIdx.x / QGN;
    const int h = p.headOuter ? (rest0 / p.rows) : (rest0 % p.heads);
    for (int t = 0; t < NST && t < tiles; ++t) {
      barExpect(full + t, spl ? KBB : (uint32_t)L::STAGE);
#pragma unroll
      for (int r = 0; r < R; ++r) tma3(su(smem) + t * L::STAGE + r * BIAS_B, &p.mb, full + t, t * BK, (qg0 + r) * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (sample, head, query group), the query group fastest
  if (wg == R) {                          // ---- the loads
    if (lane == 0) {
      uint32_t u = 0, k = 0;
      auto issueQG = [&](int item, uint32_t kk) {
        const int qg0 = (item % QGN) * R, rest = item / QGN;
        const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
        const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
        if (kk >= 2) barWait(qEmpty + (kk & 1), ((kk >> 1) - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS + (kk & 1) * L::QG;
        barExpect(qFull + (kk & 1), L::QG);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          tma3(qg + r * (QKV ? 1 : 2) * KV_B, &p.mg, qFull + (kk & 1), h * D, (qg0 + r) * BQ, row);
          if constexpr (!QKV) tma3(qg + r * 2 * KV_B + KV_B, &p.mg, qFull + (kk & 1), 3 * Wd + h * D, (qg0 + r) * BQ, row);
        }
      };
      if ((int)blockIdx.x < p.items) issueQG(blockIdx.x, 0);
      for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
        const int qg0 = (item % QGN) * R, rest = item / QGN;
        const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
        const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
        if (!SINGLE && item + (int)gridDim.x < p.items) issueQG(item + gridDim.x, k + 1);
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = u % NST;
          if (u >= NST) barWait(empty + s, ((u / NST) - 1) & 1);
          const uint32_t st = su(smem) + s * L::STAGE;
          if (!(bPre && u < (uint32_t)NST)) {
            barExpect(full + s, spl ? KBB : (uint32_t)L::STAGE);
#pragma unroll
            for (int r = 0; r < R; ++r) tma3(st + r * BIAS_B, &p.mb, full + s, t * BK, (qg0 + r) * BQ, h);
          }
          tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
          tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
          uint64_t* vb = full + s;
          if (spl) {
            if (u >= NST) barWait(emptyV + s, ((u / NST) - 1) & 1);
            barExpect(fullV + s, KV_B);
            vb = fullV + s;
          }
          tma3(st + R * BIAS_B + KV_B,        &p.mq32, vb, 2 * Wd + h * D,      t * BK, row);
          tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   vb, 2 * Wd + h * D + 32, t * BK, row);
        }
        if constexpr (SINGLE) break;
      }
    }
    return;
  }
  // ---- query tile wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  // Loop-invariant ldmatrix offsets and stage-0 K/V WGMMA descriptors (deletes per-step S2R/LOP3/IMAD/shift ops).
  const uint32_t bOff[4] = {
    (uint32_t)(brow * 128 + (((0 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((2 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((4 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((6 + bkb) ^ (brow & 7)) << 4)),
  };
  const uint32_t btBase0 = su(smem) + (uint32_t)(wg * BIAS_B);
  const uint32_t kBase0 = su(smem) + (uint32_t)(R * BIAS_B);
  const uint32_t vBase0 = kBase0 + (uint32_t)KV_B;
  const uint64_t kDesc0 = desc64(kBase0), kDesc1 = kDesc0 + 2ull, kDesc2 = desc32(kBase0 + PL32);
  const uint64_t vDesc0 = desc64(vBase0), vDesc1 = desc32(vBase0 + PL32);
  half* Ys = reinterpret_cast<half*>(smem + L::YS) + (size_t)(wg * 4 + warp) * 16 * D;
  uint32_t u = 0, k = 0;
  for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
    const int qg0 = (item % QGN) * R, rest = item / QGN;
    const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
    const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
    const int q0 = (qg0 + wg) * BQ;
    barWait(qFull + (k & 1), (k >> 1) & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + (k & 1) * L::QG + wg * (QKV ? 1 : 2) * KV_B);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    uint32_t ga[6], gb[6];
    auto loadGate = [&] {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + ql * D + e);
        gb[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + (ql + 8) * D + e);
      }
    };
    if constexpr (!SINGLE) {
      loadGate();
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(qEmpty + (k & 1));
    }
    float o0[16], o1[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
    float l0 = 0.f, l1 = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};

    auto loadAndQK = [&](auto& S, uint32_t st, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint32_t stRel = st - su(smem);
      const uint32_t bS = btBase0 + stRel;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + bOff[nb >> 1]);
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if (keys < BK || (!SHORT_K && t == tiles - 1)) {                 // keys past n: -inf
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint64_t dStep = (uint64_t)(stRel >> 4);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], kDesc0 + dStep);
        mmaSTail(S, qa[1], kDesc1 + dStep);
        mmaSTail(S, qa[2], kDesc2 + dStep);
      } else {
        mmaS(S, qa[0], kDesc0 + dStep);
        mmaS(S, qa[1], kDesc1 + dStep);
        mmaS(S, qa[2], kDesc2 + dStep);
      }
      wgCommit();
    };
    auto softmaxAndScale = [&](auto& S, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      fenceR(S);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      bool fullStep = true;
      if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
      if (fullStep) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) {
          mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
        } else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        th0 = __half2half2(__float2half_rd(mx0 + 8.f));
        th1 = __half2half2(__float2half_rd(mx1 + 8.f));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
        S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
      }
    };
    auto issuePVAndSumL = [&](auto& S, uint32_t st) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint64_t dStep = (uint64_t)((st - su(smem)) >> 4);
      float p0, p1;
      if constexpr (keys == 16) {
        // The three omitted 16-key groups have zero probability.
        const float2 a = __half22float2(__hadd2(asH2(S[0]), asH2(S[2])));
        const float2 b = __half22float2(__hadd2(asH2(S[1]), asH2(S[3])));
        p0 = a.x + a.y;
        p1 = b.x + b.y;
      } else {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10])), a3 = __hadd2(asH2(S[12]), asH2(S[14]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11])), b3 = __hadd2(asH2(S[13]), asH2(S[15]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(__hadd2(a2, a3));
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(__hadd2(b2, b3));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y);
        p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      fenceR(S); fenceF(o0); fenceF(o1);
      wgFence();
      const uint64_t dv64 = vDesc0 + dStep, dv32 = vDesc1 + dStep;
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        mmaO(o0,   S + 4 * kk, dv64 + (uint64_t)(kk * 64));
        mmaO16(o1, S + 4 * kk, dv32 + (uint64_t)(kk * 32));
      }
      wgCommit();
      l0 += p0; l1 += p1;
    };

    const int fullTiles = tiles - int(SHORT_K);
    if constexpr (R == 1 || QKV || PIPE) {
      // Pipelined PV(t) + QK(t+1): overlaps tile t+1's bias ldmatrix + Q K^T with tile t's P V (zero C751x, zero spills)
      int sCur = u % NST;
      barWait(full + sCur, (u / NST) & 1);
      uint32_t stCur = su(smem) + sCur * L::STAGE;
      uint32_t Scur[16];
      loadAndQK(Scur, stCur, 0);
      wgWait0();
      if (spl && lane == 0) barArrive(empty + sCur);
      softmaxAndScale(Scur, 0);
      for (int t = 0; t < fullTiles; ++t, ++u) {
        if (spl) barWait(fullV + sCur, (u / NST) & 1);
        issuePVAndSumL(Scur, stCur);
        if (t + 1 < fullTiles) {
          const int sNxt = (u + 1) % NST;
          barWait(full + sNxt, ((u + 1) / NST) & 1);
          const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
          uint32_t Snxt[16];
          loadAndQK(Snxt, stNxt, t + 1);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
          wgWait0();
          if (spl && lane == 0) barArrive(empty + sNxt);
          softmaxAndScale(Snxt, t + 1);
#pragma unroll
          for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
          sCur = sNxt; stCur = stNxt;
        } else {
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
        }
      }
    } else {
      for (int t = 0; t < fullTiles; ++t, ++u) {
        const int s = u % NST;
        barWait(full + s, (u / NST) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        uint32_t S[16];
        loadAndQK(S, st, t);
        wgWait0();
        if (spl && lane == 0) barArrive(empty + s);
        softmaxAndScale(S, t);
        if (spl) barWait(fullV + s, (u / NST) & 1);
        issuePVAndSumL(S, st);
        wgWait0();
        fenceF(o0); fenceF(o1);
        if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      }
    }
    if constexpr (SHORT_K) {
      // Consume the same ring slot as a full tile. Only the first 16
      // columns reach the score, softmax, row sum and value products.
      const int s = u % NST;
      barWait(full + s, (u / NST) & 1);
      const uint32_t st = su(smem) + s * L::STAGE;
      uint32_t S[4];
      loadAndQK(S, st, fullTiles);
      wgWait0();
      if (spl && lane == 0) barArrive(empty + s);
      softmaxAndScale(S, fullTiles);
      if (spl) barWait(fullV + s, (u / NST) & 1);
      issuePVAndSumL(S, st);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      ++u;
    }
    if constexpr (SINGLE) loadGate();
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      auto sg = [](float v) { if constexpr (QKV) return 0.5f; float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {                    // (a row is three pieces of 16 bytes)
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {     // (a row is six pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
    if constexpr (SINGLE) break;
  }
#endif
}

// #215 short-shape 2-op non-FTZ exp2 for FP32-PV tok90 (R2/R3/R4, n <= 576, unshifted peak, RD +8 threshold):
// HFMA2.RELU(0x0040, d, 0x04f4) + S1 SHF.L.U32 4 -> ~29*2^d (f(0)=29, f(8)=7424; exact 29*2^d at integer d in normal range;
// factor 29 cancels in o/l; <= 4 terms in half partial <= 29,696 < 65,504).
#if LF_FL90
template <bool APPROX>
FL90_DEVI uint32_t tokEx2Short(uint32_t d) {
  if constexpr (!APPROX) return ex2h2(d);
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(d), "r"(0x00400040u), "r"(0x04f404f4u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  return q;
}
template <bool APPROX>
FL90_DEVI __half2 tokMax2(__half2 a, __half2 b) {
  if constexpr (APPROX) return __hmax2_nan(a, b);
  else return __hmax2(a, b);
}
template <bool APPROX>
FL90_DEVI void tokCheckApproxOvf(__half2 peaks, float l0, float l1, int i0, int i1, int n) {
  if constexpr (APPROX) {
    const uint32_t pc = fl90::expCarry2(asU32(peaks));
    const bool bad0 = (i0 < n) && ((pc & 0x00008000u) || !isfinite(l0) || !(l0 > 0.f));
    const bool bad1 = (i1 < n) && ((pc & 0x80000000u) || !isfinite(l1) || !(l1 > 0.f));
    if (bad0 || bad1) {
      atomicOr(&TOK_S192_OVF_MASK, 32u);
      atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
  }
}
#endif
inline bool useTokShortApprox() {
  static const bool envOn = !(getenv("AF3_TOK_192A_SHORT") && !atoi(getenv("AF3_TOK_192A_SHORT")));
  const bool on = envOn && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  if (on) fl90::PV_HACC_USED = true;
  return on;
}
inline LF_TLS bool TOK90_V256 = false;
inline int tokDeviceSms() {
  static LF_TLS int cachedDev = -1, cachedSms = 0;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (dev != cachedDev) {
    CK(cudaDeviceGetAttribute(&cachedSms, cudaDevAttrMultiProcessorCount, dev));
    cachedDev = dev;
  }
  return cachedSms;
}
inline bool tok2x2Env()     { static const bool v = !(getenv("AF3_TOK_2X2") && !atoi(getenv("AF3_TOK_2X2"))); return v; }
inline bool tokR3Env()      { static const bool v = !(getenv("AF3_TOK_R3") && !atoi(getenv("AF3_TOK_R3"))); return v; }
inline bool tokR3_400Env()  { static const bool v = !(getenv("AF3_TOK_R3_400") && !atoi(getenv("AF3_TOK_R3_400"))); return v; }
inline bool tokR4_200Env()  { static const bool v = !(getenv("AF3_TOK_R4_200") && !atoi(getenv("AF3_TOK_R4_200"))); return v; }
inline bool tokPvHaccEnv()  { static const bool v = !(getenv("AF3_TOK_PV_HACC") && !atoi(getenv("AF3_TOK_PV_HACC"))); return v; }
inline bool tok192aEnv()    { static const bool v = !(getenv("AF3_TOK_192A") && !atoi(getenv("AF3_TOK_192A"))); return v; }
inline int  tok2x2PipeEnv() { static const int  v = getenv("AF3_TOK_2X2_PIPE") ? atoi(getenv("AF3_TOK_2X2_PIPE")) : 1; return v; }
inline bool tokUse2x2(int n, int heads, size_t rows, int sms) {
  return tok2x2Env() && sms >= 114 && rows == 5 && heads == 16 && n >= 577;
}
inline bool tokUseR3_400(int n, int heads, size_t rows, int sms) {
  return tokR3Env() && tokR3_400Env() && sms >= 132 && rows == 5 && heads == 16 && n >= 385 && n <= 400;
}
inline bool tokUseR4_200(int n, int heads, size_t rows, int sms) {
  return tokR4_200Env() && sms >= 132 && rows == 5 && heads == 16 && n >= 193 && n <= 208;
}
inline bool tokS192On() {
  static const bool on = !(getenv("AF3_TOK_S192") && !atoi(getenv("AF3_TOK_S192")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool tokS192ShortOn() {
  static const bool shortOn = !(getenv("AF3_TOK_S192_SHORT") && !atoi(getenv("AF3_TOK_S192_SHORT")));
  static const bool apShort = !(getenv("AF3_TOK_192A_SHORT") && !atoi(getenv("AF3_TOK_192A_SHORT")));
  return tokS192On() && shortOn && apShort && tokPvHaccEnv();
}
// Single-owner predicate for V/256 pre-scaled qkvgWeightV256 <-> run2x2 / R4_200 / R3_400 AP_MODE == 2 (#192s + #230b ONES).
inline bool tokV256Eligible(int n, int heads, size_t rows) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads; (void)rows;
  return false;
#else
  if (!hopperKernels() || !tokS192On()) return false;
  const int sms = tokDeviceSms();
  if (tokUse2x2(n, heads, rows, sms) && n <= 1408)
    return tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if (tokUseR4_200(n, heads, rows, sms) || tokUseR3_400(n, heads, rows, sms))
    return tokS192ShortOn();
  return false;
#endif
}
// Single-owner eligibility for AF3_QKVG8=3 <-> tok90 PV8T consumers (ChatGPT 22:19 & 00:14 audits).
inline bool tok7wg600Env() {
  static const bool on = !(getenv("AF3_TOK_7WG_600") && !atoi(getenv("AF3_TOK_7WG_600")));
  return on;
}
inline bool vt8R3On() {
  static const bool on = !(getenv("AF3_TOK_R3_VT8") && !atoi(getenv("AF3_TOK_R3_VT8")));
  return on;
}
inline bool vt8_7wgOn() {
  static const bool on = !(getenv("AF3_TOK_7WG_VT8") && !atoi(getenv("AF3_TOK_7WG_VT8")));
  return on;
}
inline bool qk8R3On() {
  static const bool on = !(getenv("AF3_QK8_400") && !atoi(getenv("AF3_QK8_400")));
  return on;
}
inline bool qk8R3Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (!qk8R3On() || !hopperKernels()) return false;
  const int sms = tokDeviceSms();
  return tokUseR3_400(n, heads, (size_t)samples, sms) && tokS192ShortOn();
#endif
}
inline int tokR4_128Env() { static const int v = getenv("AF3_TOK_R4_128") ? atoi(getenv("AF3_TOK_R4_128")) : 1; return v; }
inline int tokW128Env()   { static const int v = getenv("AF3_TOK_W128") ? atoi(getenv("AF3_TOK_W128")) : 3; return v; }
inline bool qk8R4On()     { static const bool on = !(getenv("AF3_QK8_200") && !atoi(getenv("AF3_QK8_200"))); return on; }
inline bool qk8R4Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (!qk8R4On() || !hopperKernels()) return false;
  const int sms = tokDeviceSms();
  return tokUseR4_200(n, heads, (size_t)samples, sms) && tokS192ShortOn() && useTokShortApprox() &&
         tokR4_128Env() > 0 && (tokW128Env() & 2) != 0;
#endif
}
inline bool vt8Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (samples != 5 || heads != 16 || n > 1408) return false;
  if (!hopperKernels() || !tokS192On()) return false;
  const int sms = tokDeviceSms();
  if (sms < 114) return false;
  static const bool vt8On = !(getenv("AF3_TOK_VT8") && !atoi(getenv("AF3_TOK_VT8")));
  if (!vt8On) return false;
  if (n >= 641)
    return tokUse2x2(n, heads, (size_t)samples, sms) && tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if (n >= 577 && n <= 640)
    return vt8_7wgOn() && sms >= 128 && tok7wg600Env() && tokUse2x2(n, heads, (size_t)samples, sms) && tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if (n >= 385 && n <= 400 && (n % 16) == 0)
    return vt8R3On() && tokUseR3_400(n, heads, (size_t)samples, sms) && tokS192ShortOn();
  return false;
#endif
}
#if LF_FL90
FL90_DEVI void mmaO_H(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO16_H(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO24_H(uint32_t (&d)[4], uint32_t (&l)[2], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 48] and the row sums in ONE instruction: V tile under SW128, 96 B of values a row and the eight 1/256 "ones" in the
// spare chunk behind them (logical columns 48..55). d0 = columns 0..31, d1 = 32..47, l = the ones columns: the registers the
// n32 + n24 pair wrote.
FL90_DEVI void mmaO56_H(uint32_t (&d0)[8], uint32_t (&d1)[4], uint32_t (&l)[2], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
               : "+r"(d0[0]), "+r"(d0[1]), "+r"(d0[2]), "+r"(d0[3]), "+r"(d0[4]), "+r"(d0[5]), "+r"(d0[6]), "+r"(d0[7]),
                 "+r"(d1[0]), "+r"(d1[1]), "+r"(d1[2]), "+r"(d1[3]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void fenceH4(uint32_t (&d)[4]) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]));
}
template <bool PV_HACC, bool ONES = false> struct TokPvAcc {
  float o0[16], o1[8];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  }
  FL90_DEVI void fence() { fenceF(o0); fenceF(o1); }
  FL90_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
  }
  FL90_DEVI void scaleH(__half2, __half2) {}
  FL90_DEVI void mma(const uint32_t* z, uint64_t dv64, uint64_t dv32) { mmaO(o0, z, dv64); mmaO16(o1, z, dv32); }
  FL90_DEVI void mma48(const uint32_t* z, uint64_t dv128) { fl90::mmaO48(o0, o1, z, dv128); }   // (V tile under SW128: one wgmma)
  FL90_DEVI void checkOvf(uint32_t = 0u, int = 0, int = 0, int = 1) const {}
  FL90_DEVI void loadL(float&, float&) const {}
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    a0 = op[0]; a1 = op[1]; b0 = op[2]; b1 = op[3];
  }
};
template <> struct TokPvAcc<true, false> {
  uint32_t o0[8], o1[4];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 8; ++i) o0[i] = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) o1[i] = 0u;
  }
  FL90_DEVI void fence() { fl90::fenceH8(o0); fenceH4(o1); }
  FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[2 * et] = asU32(__hmul2(asH2(o0[2 * et]), c0h)); o0[2 * et + 1] = asU32(__hmul2(asH2(o0[2 * et + 1]), c1h)); }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[2 * et] = asU32(__hmul2(asH2(o1[2 * et]), c0h)); o1[2 * et + 1] = asU32(__hmul2(asH2(o1[2 * et + 1]), c1h)); }
  }
  FL90_DEVI void scale(float c0, float c1) { scaleH(__float2half2_rn(c0), __float2half2_rn(c1)); }
  FL90_DEVI void mma(const uint32_t* z, uint64_t dv64, uint64_t dv32) { mmaO_H(o0, z, dv64); mmaO16_H(o1, z, dv32); }
  FL90_DEVI void checkOvf(uint32_t ovfBad = 0u, int i0 = 0, int i1 = 0, int n = 1) const {
    auto leaf = [](uint32_t a, uint32_t b) { return __hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))); };
    auto step = [](__half2 acc, uint32_t a, uint32_t b) { return __hmax2_nan(__hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))), acc); };
    uint32_t oBad = 0u;
    if (i0 < n) {
      const __half2 m0 = __hmax2_nan(step(leaf(o0[0], o0[2]), o0[4], o0[6]), leaf(o1[0], o1[2]));
      oBad |= fl90::expCarry2(asU32(m0));
    }
    if (i1 < n) {
      const __half2 m1 = __hmax2_nan(step(leaf(o0[1], o0[3]), o0[5], o0[7]), leaf(o1[1], o1[3]));
      oBad |= fl90::expCarry2(asU32(m1));
    }
    if (oBad & 0x80008000u) atomicOr(&TOK_S192_OVF_MASK, 16u);
    if ((oBad | ovfBad) & 0x80008000u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
  }
  FL90_DEVI void loadL(float&, float&) const {}
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float2 p0 = __half22float2(asH2(et < 4 ? o0[2 * et]     : o1[2 * (et - 4)]));
    const float2 p1 = __half22float2(asH2(et < 4 ? o0[2 * et + 1] : o1[2 * (et - 4) + 1]));
    a0 = p0.x; a1 = p0.y; b0 = p1.x; b1 = p1.y;
  }
};
template <> struct TokPvAcc<true, true> {
  uint32_t o0[8], o1[4], ol[2];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 8; ++i) o0[i] = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) o1[i] = 0u;
    ol[0] = 0u; ol[1] = 0u;
  }
  FL90_DEVI void fence() { fl90::fenceH8(o0); fenceH4(o1); asm volatile("" : "+r"(ol[0]), "+r"(ol[1])); }
  FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[2 * et] = asU32(__hmul2(asH2(o0[2 * et]), c0h)); o0[2 * et + 1] = asU32(__hmul2(asH2(o0[2 * et + 1]), c1h)); }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[2 * et] = asU32(__hmul2(asH2(o1[2 * et]), c0h)); o1[2 * et + 1] = asU32(__hmul2(asH2(o1[2 * et + 1]), c1h)); }
    ol[0] = asU32(__hmul2(asH2(ol[0]), c0h));
    ol[1] = asU32(__hmul2(asH2(ol[1]), c1h));
  }
  FL90_DEVI void scale(float c0, float c1) { scaleH(__float2half2_rn(c0), __float2half2_rn(c1)); }
  FL90_DEVI void mma(const uint32_t* z, uint64_t dv64, uint64_t dv32) { mmaO_H(o0, z, dv64); mmaO24_H(o1, ol, z, dv32); }
  FL90_DEVI void mma56(const uint32_t* z, uint64_t dv128) { mmaO56_H(o0, o1, ol, z, dv128); }
  FL90_DEVI void checkOvf(uint32_t ovfBad = 0u, int i0 = 0, int i1 = 0, int n = 1) const {
    auto leaf = [](uint32_t a, uint32_t b) { return __hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))); };
    auto step = [](__half2 acc, uint32_t a, uint32_t b) { return __hmax2_nan(__hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))), acc); };
    uint32_t oBad = 0u;
    if (i0 < n) {
      const __half2 m0 = __hmax2_nan(__hmax2_nan(step(leaf(o0[0], o0[2]), o0[4], o0[6]), leaf(o1[0], o1[2])), __habs2(asH2(ol[0])));
      oBad |= fl90::expCarry2(asU32(m0));
    }
    if (i1 < n) {
      const __half2 m1 = __hmax2_nan(__hmax2_nan(step(leaf(o0[1], o0[3]), o0[5], o0[7]), leaf(o1[1], o1[3])), __habs2(asH2(ol[1])));
      oBad |= fl90::expCarry2(asU32(m1));
    }
    if (oBad & 0x80008000u) atomicOr(&TOK_S192_OVF_MASK, 16u);
    if ((oBad | ovfBad) & 0x80008000u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
  }
  FL90_DEVI void loadL(float& l0, float& l1) const {
    l0 = __low2float(asH2(ol[0]));
    l1 = __low2float(asH2(ol[1]));
  }
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float2 p0 = __half22float2(asH2(et < 4 ? o0[2 * et]     : o1[2 * (et - 4)]));
    const float2 p1 = __half22float2(asH2(et < 4 ? o0[2 * et + 1] : o1[2 * (et - 4) + 1]));
    a0 = p0.x; a1 = p0.y; b0 = p1.x; b1 = p1.y;
  }
};
// Unified #192s (2-op fold) + #230b (integer peak u=ceilHalf(ceil(s)-18), RD(u+22.5) threshold, 4-op rescale)
// + optional ChatGPT #282 shared 512 B 1/256 ONES plane (m64n24k16.f16 on SW32) for all HACC tok90 kernels (V pre-scaled by 1/256).
// ChatGPT exhaustive u-form proof across all 59,383 finite half scores [-8160, +32736]: finite uNew in [-8176, +32720].
template <int KEYS, int FIRST_M, bool ONES, bool W128 = false>
FL90_DEVI void tokSoftmaxPV192s(uint32_t* S, TokPvAcc<true, ONES>& acc,
                                __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                                float& l0, float& l1, uint32_t v64Lo, uint32_t v32Lo, int i0, int i1, int n) {
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < KEYS / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
  if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const float2 sf = __half22float2(both);
    const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
    const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
    const float2 uf = __half22float2(uNew);
    const bool b0 = (uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f);
    const bool b1 = (uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f);
    if (b0) {
      if (i0 < n) {
        ovfBad |= 0x00008000u;
        const unsigned m = !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u);
        atomicOr(&TOK_S192_OVF_MASK, m);
        if (isfinite(sf.x)) atomicMax(&TOK_S192_OVF_MAX, (int)fminf(fabsf(sf.x), 1e9f));
      } else atomicOr(&TOK_S192_OVF_MASK, 8u);
    }
    if (b1) {
      if (i1 < n) {
        ovfBad |= 0x80000000u;
        const unsigned m = !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u);
        atomicOr(&TOK_S192_OVF_MASK, m);
        if (isfinite(sf.y)) atomicMax(&TOK_S192_OVF_MAX, (int)fminf(fabsf(sf.y), 1e9f));
      } else atomicOr(&TOK_S192_OVF_MASK, 8u);
    }
    const __half2 kLow = __float2half2_rn(-8192.f);
    if constexpr (!FIRST_M) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
      if constexpr (!ONES) {
        const float2 scf = __half22float2(sch);
        l0 *= scf.x; l1 *= scf.y;
      }
    }
    threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
    peaks = uNew;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  __half2 a[KEYS / 16], b[KEYS / 16];
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < KEYS / 16; ++kk) {
    uint32_t* z = S + 4 * kk;
    z[0] = fl90::ex2h2Fold192s(z[0], b0);
    z[1] = fl90::ex2h2Fold192s(z[1], b1);
    z[2] = fl90::ex2h2Fold192s(z[2], b0);
    z[3] = fl90::ex2h2Fold192s(z[3], b1);
    if constexpr (!ONES) {
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
    }
    asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
    wgFence();
    if constexpr (W128) {
      // (V tile as one SW128 box, the ones in its spare chunk: v64Lo is the low word of desc128(V), 16 rows = 128 units a step)
      static_assert(ONES, "tokSoftmaxPV192s W128 is built for the ONES form");
      constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
      acc.mma56(z, D128_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 128)));
    } else {
    const uint64_t dv64 = D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64));
    const uint64_t dv32 = D32_HI | (uint64_t)(ONES ? (v32Lo + (uint32_t)kk * (32u - (32u << 16))) : (v32Lo + (uint32_t)(kk * 32)));
    acc.mma(z, dv64, dv32);
    }
  }
  wgCommit();
  if constexpr (!ONES) {
    float p0, p1;
    if constexpr (KEYS == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else if constexpr (KEYS == 32) {
      const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else if constexpr (KEYS == 48) {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    } else {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  }
}
#endif

// Single-item R=2, MB=2 Hopper token attention (AF3_TOK_R2=1): two 64-query warpgroups share K+V TMA tiles
// (halving K/V L2 traffic vs R=1), splits Q (qFull+0) from G (qFull+1, overlapped behind the K-loop), skips
// all OOB r=1 TMA loads and exits wg=1 early when (qg0+1)*BQ >= n, aliases Ys onto dead Q SMEM, and swizzles
// query groups outermost when multi-wave (SWZ=1) so tail 1-WG blocks pack cleanly into the final wave.
template <int NST, bool TAIL_SLOT = false> struct LayR2S {
  static constexpr int R = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;
  static constexpr int BIAS_T = BQ * 16 * 2;               // 2,048 B
  static constexpr int PL32_T = 16 * 32 * 2;               // 1,024 B
  static constexpr int PL_T   = 16 * 16 * 2;               //   512 B
  static constexpr int KV_T   = PL32_T + PL_T;             // 1,536 B
  static constexpr int TAIL_STAGE = TAIL_SLOT ? (R * BIAS_T + 2 * KV_T) : 0; // 7,168 B (1024B aligned)
  static constexpr int TAIL_O = NST * STAGE;
  static constexpr int QG = R * KV_B;                      // Q then Gate then Ys reuse the same R*KV_B slab -> 2 CTAs fit 196 KiB carveout!
  static constexpr int QGS = TAIL_O + TAIL_STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + (TAIL_SLOT ? 4 : 3)) * 8; // 76,864 B at NST=2 TAIL_SLOT=1 (x2 + 2KB <= 164 KiB!)
  static constexpr int THREADS = R * 128 + 32;
};

template <int NST, bool E8, bool SHORT_K, bool SWZ, class P = Params, bool APPROX = false>
__global__ void __launch_bounds__(2 * 128 + 32, 2) tok90R2SingleK(const __grid_constant__ P p) {
#if LF_FL90
  constexpr bool TAIL_SLOT = std::is_same_v<P, R2TailParams>;
  static_assert(!TAIL_SLOT || SHORT_K, "tok90R2SingleK TAIL_SLOT requires SHORT_K");
  using L = LayR2S<NST, TAIL_SLOT>;
  constexpr int R = L::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* fullTail = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int qg0 = 2 * (int)(SWZ ? blockIdx.z : blockIdx.x);
  const int h   = (int)(SWZ ? blockIdx.x : blockIdx.y);
  const int row = (int)(SWZ ? blockIdx.y : blockIdx.z);
  const bool live1 = (qg0 + 1) * BQ < n;
  const int nWg = live1 ? 2 : 1;
  const uint32_t stageBytes = (uint32_t)(nWg * BIAS_B + 2 * KV_B);
  const uint32_t tailBytes = (uint32_t)(nWg * L::BIAS_T + 2 * L::KV_T);
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  float2 qbb[6];
  if (wg < R && !(wg == 1 && !live1)) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    if constexpr (TAIL_SLOT) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
    }
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * nWg); }
    barInit(qFull, 1); barInit(qFull + 1, 1); barInit(qEmpty, 4 * nWg);
    if constexpr (TAIL_SLOT) barInit(fullTail, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int fullTiles = tiles - int(SHORT_K);
  const bool bPre = p.biasPre;
  if (bPre && wg == R && lane == 0) {
    for (int t = 0; t < NST && t < fullTiles; ++t) {
      barExpect(full + t, stageBytes);
      tma3(su(smem) + t * L::STAGE, &p.mb, full + t, t * BK, qg0 * BQ, h);
      if (live1) tma3(su(smem) + t * L::STAGE + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
    }
    if constexpr (TAIL_SLOT) {
      const uint32_t stT = su(smem) + L::TAIL_O;
      barExpect(fullTail, tailBytes);
      tma3(stT, &p.mbT, fullTail, fullTiles * BK, qg0 * BQ, h);
      if (live1) tma3(stT + L::BIAS_T, &p.mbT, fullTail, fullTiles * BK, (qg0 + 1) * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (wg == R) {
    if (lane == 0) {
      barExpect(qFull, (uint32_t)(nWg * KV_B));
      tma3(su(smem) + L::QGS, &p.mg, qFull, h * D, qg0 * BQ, row);
      if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
      const int prodTiles = TAIL_SLOT ? fullTiles : tiles;
      const int gateAt = prodTiles > NST ? (NST - 1) : (prodTiles - 1);
      for (int t = 0; t < prodTiles; ++t) {
        const int s = t % NST;
        if (t >= NST) barWait(empty + s, ((t / NST) - 1) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        if (!(bPre && t < NST)) {
          barExpect(full + s, stageBytes);
          tma3(st, &p.mb, full + s, t * BK, qg0 * BQ, h);
          if (live1) tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
        }
        tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
        tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
        tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
        tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
        if (t == gateAt) {
          barWait(qEmpty, 0);
          barExpect(qFull + 1, (uint32_t)(nWg * KV_B));
          tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ, row);
          if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
          if constexpr (TAIL_SLOT) {
            const uint32_t stT = su(smem) + L::TAIL_O;
            if (!bPre) {
              barExpect(fullTail, tailBytes);
              tma3(stT, &p.mbT, fullTail, fullTiles * BK, qg0 * BQ, h);
              if (live1) tma3(stT + L::BIAS_T, &p.mbT, fullTail, fullTiles * BK, (qg0 + 1) * BQ, h);
            }
            tma3(stT + R * L::BIAS_T,                      &p.mq32T, fullTail, Wd + h * D,          fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   fullTail, Wd + h * D + 32,     fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, fullTail, 2 * Wd + h * D,      fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   fullTail, 2 * Wd + h * D + 32, fullTiles * BK, row);
          }
        }
      }
    }
    return;
  }
  if (wg == 1 && !live1) return;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int q0 = (qg0 + wg) * BQ;
  barWait(qFull, 0);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * KV_B);
  const uint32_t qSu = su(Qs);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
  if (lane == 0) barArrive(qEmpty);
  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if (keys < BK || (!SHORT_K && t == tiles - 1)) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + (compactT ? L::PL32_T : PL32)));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold)))) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      if constexpr (APPROX) {
        const __half2 prev = __lows2half2(hn0, hn1);
        const __half2 merged = (t == 0) ? both : tokMax2<true>(prev, both);
        const float2 nf = __half22float2(merged);
        if (t != 0) {
          const float2 of = __half22float2(prev);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f)));
        hn0 = __low2half2(merged); hn1 = __high2half2(merged);
      } else {
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
        else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokEx2Short<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  int sCur = 0;
  barWait(full, 0);
  uint32_t stCur = su(smem);
  uint32_t Scur[16];
  loadAndQK(Scur, stCur, 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  for (int t = 0; t + 1 < fullTiles; ++t) {
    issuePVAndSumL(Scur, stCur);
    const int sNxt = (t + 1) % NST;
    barWait(full + sNxt, ((t + 1) / NST) & 1);
    const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
    uint32_t Snxt[16];
    loadAndQK(Snxt, stNxt, t + 1);
    wgWait1();
    fenceF(o0); fenceF(o1);
    if (lane == 0) barArrive(empty + sCur);
    wgWait0();
    softmaxAndScale(Snxt, t + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
    sCur = sNxt; stCur = stNxt;
  }
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  auto prepEpi = [&]() {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(qFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
  };
  issuePVAndSumL(Scur, stCur);
  if constexpr (SHORT_K) {
    uint32_t st;
    if constexpr (TAIL_SLOT) {
      barWait(fullTail, 0);
      st = su(smem) + L::TAIL_O;
    } else {
      const int s = fullTiles % NST;
      barWait(full + s, (fullTiles / NST) & 1);
      st = su(smem) + s * L::STAGE;
    }
    uint32_t S[4];
    loadAndQK(S, st, fullTiles);
    wgWait0();
    fenceF(o0); fenceF(o1);
    softmaxAndScale(S, fullTiles);
    issuePVAndSumL(S, st);
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else {
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

// One-wave R=3, MB=2 Hopper token attention for 513..528 tokens (AF3_TOK_R3=1): all 3 WGs (384 threads)
// are live consumers with no dedicated producer warp, giving 16 * 5 * 3 = 240 CTAs <= 264 slots (1 wave on 132 SMs)
// and cutting K/V TMA traffic by 40% vs R=2 (400 CTAs, 2 waves). 80 regs, 0 spills, 92,192 B SMEM.
struct LayR3W {
  static constexpr int R = 3, NST = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;      // 36,864 B
  static constexpr int BIAS_T = BQ * 16 * 2;               // 2,048 B
  static constexpr int PL32_T = 16 * 32 * 2;               // 1,024 B
  static constexpr int PL_T   = 16 * 16 * 2;               //   512 B
  static constexpr int KV_T   = PL32_T + PL_T;             // 1,536 B
  static constexpr int TAIL_BYTES = R * BIAS_T + 2 * KV_T; // 9,216 B (fits inside tile 6's dead bias [0,24576), disjoint from V6 [30720,36864))
  static constexpr int QG = R * KV_B;                      // 18,432 B (Q, then Gate, then Ys per-warp)
  static constexpr int QGS = NST * STAGE;                  // 73,728 B
  static constexpr int BARS = QGS + QG;                    // 92,160 B
  static constexpr int BYTES = BARS + 4 * 8;               // 92,192 B (x2 + 2 KB resv = 186,432 <= 200,704 B = 196 KiB carveout!)
  static constexpr int THREADS = R * 128;                  // 384
};

// 3-stage one-wave R=3, MB=2 layout (AF3_TOK_R3_N3=1, default on): parks Q in slot 2 [73728, 92160)
// (dead before QK0, immediately released for tile 2), and stages compact tile 8 [73728, 82944) + Gate/Ys
// [82944, 101376) side-by-side in slot 2 after PV5. 110,632 B x 2 + 2 KB <= 228 KiB carveout (still 2 CTAs/SM = 1 wave).
struct LayR3W3 {
  static constexpr int R = 3, NST = 3;
  static constexpr int STAGE = LayR3W::STAGE;              // 36,864 B
  static constexpr int BIAS_T = LayR3W::BIAS_T;            // 2,048 B
  static constexpr int PL32_T = LayR3W::PL32_T;            // 1,024 B
  static constexpr int PL_T   = LayR3W::PL_T;              //   512 B
  static constexpr int KV_T   = LayR3W::KV_T;              // 1,536 B
  static constexpr int TAIL_BYTES = LayR3W::TAIL_BYTES;    // 9,216 B
  static constexpr int QG = LayR3W::QG;                    // 18,432 B
  static constexpr int QGS = 2 * STAGE;                    // 73,728 B (Q in slot 2)
  static constexpr int GATE_OFF = 2 * STAGE + TAIL_BYTES;  // 82,944 B (Gate & Ys side-by-side with tile 8 in slot 2)
  static constexpr int ONES = NST * STAGE;                 // 110,592 B (512 B shared 1/256 ONES plane, disjoint from tiles/Gate)
  static constexpr int BARS = ONES + 512;                  // 111,104 B
  static constexpr int BYTES = BARS + 5 * 8;               // 111,144 B (x2 + 2 KB <= 228 KiB carveout, still 2 CTAs/SM = 1 wave)
  static constexpr int THREADS = R * 128;                  // 384
};

template <bool E8, class P = Params, bool N3 = false, int NTILES = 9, int AP_MODE = 0, bool QK8 = false>
__global__ void __launch_bounds__(384, 2) tok90R3OneWaveK(const __grid_constant__ P p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  constexpr bool PV_HACC = S192;
  static_assert(!S192 || (N3 && NTILES == 7), "tok90R3OneWaveK S192 requires N3 && NTILES == 7");
  static_assert(!QK8 || (E8 && S192 && N3 && NTILES == 7), "tok90R3OneWaveK QK8 requires E8 && S192 && N3 && NTILES == 7");
#if LF_FL90
  constexpr bool TAIL_SLOT = std::is_same_v<P, R2TailParams>;
  static_assert(!N3 || TAIL_SLOT, "tok90R3OneWaveK N3 requires TAIL_SLOT");
  static_assert(NTILES == 9 || (NTILES == 7 && N3), "tok90R3OneWaveK NTILES=7 requires N3");
  using L = std::conditional_t<N3, LayR3W3, LayR3W>;
  constexpr int R = L::R, NST = L::NST, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int qg0 = (NTILES == 7) ? (blockIdx.z == 0 ? 0 : (blockIdx.z == 1 ? 3 : 5)) : (3 * (int)blockIdx.z);
  const int actWgs = (NTILES == 7 && blockIdx.z > 0) ? 2 : 3;
  const bool wgActive = (NTILES == 9) || (wg < actWgs);
  const int q0 = (qg0 + wg) * BQ;
  const bool bPre = p.biasPre;
  if constexpr (QK8) {
    // W128 V in slots 0..2: [s * STAGE + 3 * BIAS_B + 4096, s * STAGE + STAGE) (64 rows x 128 B SW128).
    // Chunk 6 (cols 48..55) holds 1/256 ONES; Q8 in slot 2 occupies only [2*STAGE, 2*STAGE + 12288), disjoint from V128.
    if (tid < 192) {
      const int sl = tid >> 6, rr = tid & 63;
      *reinterpret_cast<uint4*>(smem + sl * L::STAGE + R * BIAS_B + 4096 + rr * 128 + ((6 ^ (rr & 7)) << 4)) =
          make_uint4(0x1c001c00u, 0x1c001c00u, 0x1c001c00u, 0x1c001c00u);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  } else if constexpr (ONES) {
    if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::ONES)[tid] = 0x1c001c00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }

  float2 qbb[QK8 ? 1 : 6];
  if constexpr (!QK8) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }

  const uint32_t stageTx = (uint32_t)(actWgs * BIAS_B + (QK8 ? (4096 + KV_B) : (2 * KV_B)));
  auto issueTileS = [&](int t, int s, bool needBias) {
    const uint32_t st = su(smem) + s * L::STAGE;
    if (needBias) {
      barExpect(full + s, stageTx);
      tma3(st,          &p.mb, full + s, t * BK, qg0 * BQ,       h);
      tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
      if (NTILES == 9 || actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, (qg0 + 2) * BQ, h);
    }
    if constexpr (QK8) {
      tma3(st + R * BIAS_B,        &p.mq32, full + s, 1024 + h * 64,  t * BK, row);
      tma3(st + R * BIAS_B + 4096, &p.mq,   full + s, 2 * Wd + h * D, t * BK, row);
    } else {
      tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
      tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
      tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
      tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
    }
  };
  auto issueTile = [&](int t, bool needBias) { issueTileS(t, t & 1, needBias); };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    if constexpr (TAIL_SLOT) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
    }
    barInit(full, 1); barInit(full + 1, 1);
    if constexpr (N3) barInit(full + 2, 1);
    barInit(qFull, 1); barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t st = su(smem) + t * L::STAGE;
        barExpect(full + t, stageTx);
        tma3(st,          &p.mb, full + t, t * BK, qg0 * BQ,       h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
        if (NTILES == 9 || actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, (qg0 + 2) * BQ, h);
      }
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if constexpr (NTILES == 7) { if (!wgActive) return; }
  if (tid == 0) {
    if constexpr (QK8) {
      barExpect(qFull, (uint32_t)(actWgs * 4096));
      tma3(su(smem) + L::QGS,        &p.mq32, qFull, h * 64, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + 4096, &p.mq32, qFull, h * 64, (qg0 + 1) * BQ, row);
      if (actWgs == 3) tma3(su(smem) + L::QGS + 8192, &p.mq32, qFull, h * 64, (qg0 + 2) * BQ, row);
    } else {
      barExpect(qFull, (uint32_t)(actWgs * KV_B));
      tma3(su(smem) + L::QGS,        &p.mg, qFull, h * D, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
      if (NTILES == 9 || actWgs == 3) tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 2) * BQ, row);
    }
    issueTile(0, !bPre);
    issueTile(1, !bPre);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  uint32_t qa[QK8 ? 2 : 3][4];
  if constexpr (QK8) {
    const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * 4096);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm4x(qa[ks], qSu + (uint32_t)(brow * 64 + (((2 * ks + bkb) ^ ((brow >> 1) & 3)) << 4)));
  } else {
    const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
      auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
        const float2 f = __half22float2(asH2(raw));
        return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
      };
      qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
      qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if constexpr (N3) {
    __syncthreads();
    if (tid == 0) issueTileS(2, 2, true);
  }

  TokPvAcc<PV_HACC, ONES> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), thresholdH{};
  uint32_t bFold = 0u, ovfBad = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (QK8) {
      if constexpr (keys == 16) {
        fl90::mmaS8Tail(S, qa[0], dk64); fl90::mmaS8Tail(S, qa[1], dk64 + 2ull);
      } else {
        fl90::mmaS8(S, qa[0], dk64); fl90::mmaS8(S, qa[1], dk64 + 2ull);
      }
    } else if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + (compactT ? L::PL32_T : PL32)));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold)))) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      if constexpr (APPROX) {
        const __half2 prev = __lows2half2(hn0, hn1);
        const __half2 merged = (t == 0) ? both : tokMax2<true>(prev, both);
        const float2 nf = __half22float2(merged);
        if (t != 0) {
          const float2 of = __half22float2(prev);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f)));
        hn0 = __low2half2(merged); hn1 = __high2half2(merged);
      } else {
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
        else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokEx2Short<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma(z, dv64 + (uint64_t)(kk * 64), dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };
  auto pvFromS192 = [&](auto& S, uint32_t st, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    if constexpr (S192) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      constexpr bool compactT = TAIL_SLOT && (keys == 16);
      fenceR(S);
      if constexpr (QK8) {
        const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? 1024u : 4096u);
        tokSoftmaxPV192s<keys, FIRST_M, ONES, true>(S, acc, peaks, thresholdH, bFold, ovfBad, l0, l1, (uint32_t)desc128(vS), 0u,
                                                    q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
        return;
      }
      const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
      const uint32_t v64Lo = (uint32_t)desc64(vS);
      const uint32_t v32 = vS + (compactT ? L::PL32_T : PL32);
      const uint32_t onesAddr = su(smem) + (uint32_t)L::ONES;
      const uint32_t v32Lo = ONES ? (((v32 >> 4) & 0x3fffu) | ((((onesAddr - v32) >> 4) & 0x3fffu) << 16)) : (uint32_t)desc32(v32);
      constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
      constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(thresholdH)) | __hgtu2_mask(x1, __high2half2(thresholdH)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float2 sf = __half22float2(both);
        const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
        const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
        const float2 uf = __half22float2(uNew);
        const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
        if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
          if (i0 < n) { ovfBad |= 0x00008000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); if (isfinite(sf.x)) atomicMax(&TOK_S192_OVF_MAX, (int)fminf(fabsf(sf.x), 1e9f)); }
          else atomicOr(&TOK_S192_OVF_MASK, 8u);
        }
        if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
          if (i1 < n) { ovfBad |= 0x80000000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); if (isfinite(sf.y)) atomicMax(&TOK_S192_OVF_MAX, (int)fminf(fabsf(sf.y), 1e9f)); }
          else atomicOr(&TOK_S192_OVF_MASK, 8u);
        }
        const __half2 kLow = __float2half2_rn(-8192.f);
        if constexpr (!FIRST_M) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        thresholdH = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
        peaks = uNew;
      }
      static_assert(ONES, "tok90R3OneWaveK S192 requires ONES");
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = fl90::ex2h2Fold192s(z[0], b0);
        z[1] = fl90::ex2h2Fold192s(z[1], b1);
        z[2] = fl90::ex2h2Fold192s(z[2], b0);
        z[3] = fl90::ex2h2Fold192s(z[3], b1);
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        const uint64_t dv64 = D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64));
        const uint64_t dv32 = D32_HI | (uint64_t)(v32Lo + (uint32_t)kk * (32u - (32u << 16)));
        acc.mma(z, dv64, dv32);
      }
      wgCommit();
    }
  };

  barWait(full, 0);
  uint32_t Scur[16];
  loadAndQK(Scur, su(smem), 0);
  wgWait0();
  if constexpr (!S192) softmaxAndScale(Scur, 0);
  uint32_t stCur = su(smem);
  if constexpr (N3 && NTILES == 7) {
    int s = 0, ph = 0;
    if constexpr (S192) {
      pvFromS192(Scur, stCur, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
      wgWait0();
      acc.fence();
      __syncthreads();
      s = 1;
      barWait(full + 1, 0);
      stCur = su(smem) + L::STAGE;
      loadAndQK(Scur, stCur, 1);
      if (tid == 0) issueTileS(3, 0, true);  // #624: behind the QK wait
      wgWait0();
#pragma unroll 1
      for (int t = 1; t < 5; ++t) {
        pvFromS192(Scur, stCur, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
        wgWait0();
        acc.fence();
        if (t <= 3) {
          __syncthreads();
          if constexpr (QK8) {
            if (t == 3) {
              // Slot 0's compact tail V128_T [7168, 9216) overlaps Bias[0..1] of tiles 0/3: re-seed chunk 6 (1/256 ONES) before tail TMA.
              if (tid < 16)
                *reinterpret_cast<uint4*>(smem + R * L::BIAS_T + 1024 + tid * 128 + ((6 ^ (tid & 7)) << 4)) =
                    make_uint4(0x1c001c00u, 0x1c001c00u, 0x1c001c00u, 0x1c001c00u);
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              __syncwarp();
            }
          }
        }
        const int sOld = s;
        if (++s == 3) { s = 0; ph ^= 1; }
        barWait(full + s, ph);
        stCur = su(smem) + s * L::STAGE;
        loadAndQK(Scur, stCur, t + 1);
        if (t <= 3 && tid == 0) {  // #624: behind the QK wait
          if (t < 3) {
            issueTileS(t + 3, sOld, true);
          } else {
            const uint32_t stT = su(smem);
            barExpect(full, (uint32_t)(actWgs * L::BIAS_T + (QK8 ? (1024 + L::KV_T) : (2 * L::KV_T))));
            tma3(stT,              &p.mbT, full, 6 * BK, qg0 * BQ,       h);
            tma3(stT + L::BIAS_T,  &p.mbT, full, 6 * BK, (qg0 + 1) * BQ, h);
            if (actWgs == 3) tma3(stT + 2 * L::BIAS_T, &p.mbT, full, 6 * BK, (qg0 + 2) * BQ, h);
            if constexpr (QK8) {
              tma3(stT + R * L::BIAS_T,        &p.mq32T, full, 1024 + h * 64,  6 * BK, row);
              tma3(stT + R * L::BIAS_T + 1024, &p.mqT,   full, 2 * Wd + h * D, 6 * BK, row);
            } else {
              tma3(stT + R * L::BIAS_T,                      &p.mq32T, full, Wd + h * D,        6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full, Wd + h * D + 32,   6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full, 2 * Wd + h * D,    6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full, 2 * Wd + h * D + 32, 6 * BK,       row);
            }
            barExpect(qFull + 1, (uint32_t)(actWgs * KV_B));
            tma3(su(smem) + LayR3W3::TAIL_BYTES,        &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
            tma3(su(smem) + LayR3W3::TAIL_BYTES + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
            if (actWgs == 3) tma3(su(smem) + LayR3W3::TAIL_BYTES + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
          }
        }
        wgWait0();
      }
      pvFromS192(Scur, stCur, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
      wgWait0();
      acc.fence();
    } else {
#pragma unroll 1
      for (int t = 0; t < 5; ++t) {
        issuePVAndSumL(Scur, stCur);
        wgWait0();
        acc.fence();
        if (t <= 3) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncthreads();
          if (tid == 0) {
            if (t < 3) {
              issueTileS(t + 3, s, true);
            } else {
              // t == 3 (s == 0, ph == 1 done): slot 0 holds compact tile 6 [0, 9216) + Gate [9216, 27648) <= 36864, disjoint from slots 1 & 2!
              const uint32_t stT = su(smem);
              barExpect(full, (uint32_t)(actWgs * L::BIAS_T + 2 * L::KV_T));
              tma3(stT,              &p.mbT, full, 6 * BK, qg0 * BQ,       h);
              tma3(stT + L::BIAS_T,  &p.mbT, full, 6 * BK, (qg0 + 1) * BQ, h);
              if (actWgs == 3) tma3(stT + 2 * L::BIAS_T, &p.mbT, full, 6 * BK, (qg0 + 2) * BQ, h);
              tma3(stT + R * L::BIAS_T,                      &p.mq32T, full, Wd + h * D,        6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full, Wd + h * D + 32,   6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full, 2 * Wd + h * D,    6 * BK,         row);
              tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full, 2 * Wd + h * D + 32, 6 * BK,       row);
              barExpect(qFull + 1, (uint32_t)(actWgs * KV_B));
              tma3(su(smem) + LayR3W3::TAIL_BYTES,        &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
              tma3(su(smem) + LayR3W3::TAIL_BYTES + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
              if (actWgs == 3) tma3(su(smem) + LayR3W3::TAIL_BYTES + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
            }
          }
        }
        if (++s == 3) { s = 0; ph ^= 1; }
        barWait(full + s, ph);
        stCur = su(smem) + s * L::STAGE;
        loadAndQK(Scur, stCur, t + 1);
        wgWait0();
        softmaxAndScale(Scur, t + 1);
      }
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      acc.fence();
    }
  } else if constexpr (N3) {
    int s = 0, ph = 0;
#pragma unroll 1
    for (int t = 0; t < 7; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      acc.fence();
      if (t <= 5) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid == 0) {
          if (t < 5) {
            issueTileS(t + 3, s, true);
          } else {
            const uint32_t stT = su(smem) + 2 * L::STAGE;
            barExpect(full + 2, L::TAIL_BYTES);
            tma3(stT,                                      &p.mbT,   full + 2, 8 * BK,            qg0 * BQ,       h);
            tma3(stT + L::BIAS_T,                          &p.mbT,   full + 2, 8 * BK,            (qg0 + 1) * BQ, h);
            tma3(stT + 2 * L::BIAS_T,                      &p.mbT,   full + 2, 8 * BK,            (qg0 + 2) * BQ, h);
            tma3(stT + R * L::BIAS_T,                      &p.mq32T, full + 2, Wd + h * D,        8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full + 2, Wd + h * D + 32,   8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full + 2, 2 * Wd + h * D,    8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full + 2, 2 * Wd + h * D + 32, 8 * BK,       row);
            barExpect(qFull + 1, (uint32_t)(R * KV_B));
            tma3(su(smem) + LayR3W3::GATE_OFF,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
            tma3(su(smem) + LayR3W3::GATE_OFF + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
            tma3(su(smem) + LayR3W3::GATE_OFF + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
          }
        }
      }
      if (++s == 3) { s = 0; ph ^= 1; }
      barWait(full + s, ph);
      stCur = su(smem) + s * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    acc.fence();
  } else if constexpr (TAIL_SLOT) {
#pragma unroll 1
    for (int t = 0; t < 6; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      acc.fence();
      __syncthreads();
      if (tid == 0) issueTile(t + 2, true);
      const int sNxt = (t + 1) & 1;
      barWait(full + sNxt, ((t + 1) >> 1) & 1);
      stCur = su(smem) + sNxt * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    // Tile 6 QK is done (bias [0,24576) dead) and Q is dead; compact tile 8 occupies only [0,9216),
    // completely disjoint from V6 [30720,36864), so issue both Gate and compact tile 8 BEFORE PV6!
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      barExpect(qFull + 1, (uint32_t)(R * KV_B));
      tma3(su(smem) + L::QGS,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
      const uint32_t stT = su(smem);
      barExpect(full, L::TAIL_BYTES);
      tma3(stT,                                      &p.mbT,   full, 8 * BK,            qg0 * BQ,       h);
      tma3(stT + L::BIAS_T,                          &p.mbT,   full, 8 * BK,            (qg0 + 1) * BQ, h);
      tma3(stT + 2 * L::BIAS_T,                      &p.mbT,   full, 8 * BK,            (qg0 + 2) * BQ, h);
      tma3(stT + R * L::BIAS_T,                      &p.mq32T, full, Wd + h * D,        8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full, Wd + h * D + 32,   8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full, 2 * Wd + h * D,    8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full, 2 * Wd + h * D + 32, 8 * BK,       row);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    acc.fence();
    barWait(full + 1, 1);
    stCur = su(smem) + L::STAGE;
    loadAndQK(Scur, stCur, 7);
    wgWait0();
    softmaxAndScale(Scur, 7);
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    acc.fence();
  } else {
#pragma unroll 1
    for (int t = 0; t < 7; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      acc.fence();
      __syncthreads();
      if (tid == 0) issueTile(t + 2, true);
      const int sNxt = (t + 1) & 1;
      barWait(full + sNxt, ((t + 1) >> 1) & 1);
      stCur = su(smem) + sNxt * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    if (tid == 0) {
      barExpect(qFull + 1, (uint32_t)(R * KV_B));
      tma3(su(smem) + L::QGS,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    acc.fence();
  }
  constexpr int TAIL_T = NTILES - 1;
  constexpr int TAIL_SLOT_IDX = (N3 && NTILES == 9) ? 2 : 0;
  constexpr int GATE_OFF = (N3 && NTILES == 7) ? LayR3W3::TAIL_BYTES : (N3 ? LayR3W3::GATE_OFF : LayR3W::QGS);
  barWait(full + TAIL_SLOT_IDX, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(GATE_OFF + wg * KV_B);
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  {
    const uint32_t stT = su(smem) + (TAIL_SLOT_IDX * L::STAGE);
    uint32_t S[4];
    loadAndQK(S, stT, TAIL_T);
    wgWait0();
    if constexpr (S192) {
      pvFromS192(S, stT, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
      barWait(qFull + 1, 0);
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t r4[4];
        ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
        ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
      }
      wgWait0();
      acc.fence();
      acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
      if constexpr (ONES) {
        acc.loadL(l0, l1);
      } else {
        l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
        l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
      }
      tokCheckApproxOvf<true>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
      const float invNum = (E8 ? p.e8 : 1.f) * (!ONES ? 256.f : 1.f);
      inv0 = invNum / l0; inv1 = invNum / l1;
    } else {
      softmaxAndScale(S, TAIL_T);
      issuePVAndSumL(S, stT);
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
      tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
      inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
      barWait(qFull + 1, 0);
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        uint32_t r4[4];
        ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
        ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
      }
      wgWait0();
      acc.fence();
    }
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + GATE_OFF + wg * KV_B) + (size_t)warp * 16 * D;
  { auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
  }; if constexpr (PV_HACC) { if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 sA = tokSigH2(asH2(ga[et])), sB = tokSigH2(asH2(gb[et]));
      const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
      const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
      const __half2 yA = __hmul2(__hmul2(opA, inv0h), sA), yB = __hmul2(__hmul2(opB, inv1h), sB);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = yB;
      }
    }
  } else epiF32(); } else epiF32(); }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

template <bool QK8 = false>
struct LayR400_128T {
  static constexpr int K_SZ   = QK8 ? 4096 : 8192;        // QK8: 64 rows x 64 B SW64 e4m3 K; f16: 64 rows x 128 B SW128 K
  static constexpr int V_SZ   = 8192;                     // 64 rows x 128 B (48-ch SW128 one-box V + chunk-6 1/256 ONES)
  static constexpr int KV_SZ  = K_SZ + V_SZ;              // 12,288 B (QK8) or 16,384 B (f16)
  static constexpr int STAGE  = QK8 ? (3 * BIAS_B + 2 * KV_SZ) : (5 * BIAS_B + KV_SZ); // 49,152 B (QK8) or 57,344 B (f16)
  static constexpr int BIAS_T = BQ * 16 * 2;              //  2,048 B
  static constexpr int K_T    = QK8 ? 1024 : 2048;        // QK8: 16 rows x 64 B SW64 tail K; f16: 16 rows x 128 B SW128 tail K
  static constexpr int V_T    = 2048;                     // 16 rows x 128 B (SW128 tail V + chunk-6 1/256 ONES)
  static constexpr int KV_T   = K_T + V_T;                //  3,072 B (QK8) or 4,096 B (f16)
  static constexpr int TAIL   = QK8 ? (3 * BIAS_T + 2 * KV_T) : (5 * BIAS_T + KV_T);   // 12,288 B (QK8) or 14,336 B (f16)
  static constexpr int OFF_T  = 3 * STAGE;                // 147,456 B (QK8) or 172,032 B (f16)
  static constexpr int QGS    = OFF_T + TAIL;             // 159,744 B (QK8) or 186,368 B (f16)
  static constexpr int GGS    = QK8 ? (QGS + 5 * 4096) : QGS; // 180,224 B (QK8 dedicated GGS) or 186,368 B (f16)
  static constexpr int BARS   = GGS + 5 * KV_B;           // 210,944 B (QK8) or 217,088 B (f16)
  static constexpr int BYTES  = BARS + 64;                // 211,008 B (QK8) or 217,152 B (f16) <= 232,448 B
  static constexpr int THREADS = 640;                     // 5 consumer WGs, 1 CTA/SM, 96 regs/t native
};
using LayR400_128 = LayR400_128T<false>;
static_assert(LayR400_128T<false>::BYTES <= 232448 && LayR400_128T<true>::BYTES <= 232448, "tok90R400_128ctaK smem");
static_assert(LayR400_128T<false>::STAGE % 1024 == 0 && LayR400_128T<false>::OFF_T % 1024 == 0 && LayR400_128T<false>::BIAS_T % 1024 == 0 &&
              LayR400_128T<true>::STAGE % 1024 == 0 && LayR400_128T<true>::OFF_T % 1024 == 0 && LayR400_128T<true>::KV_T % 1024 == 0 &&
              LayR400_128T<true>::QGS % 512 == 0,
              "tok90R400_128ctaK: SW128 K/V and SW64 Q bases must be aligned");

__host__ __device__ constexpr uint32_t r400PackA(int nB, int q0, int q1, int q2, int q3, int q4, int nS, int s0, int s1, int nAct) {
  return (uint32_t)nB | ((uint32_t)q0 << 3) | ((uint32_t)q1 << 6) | ((uint32_t)q2 << 9) |
         ((uint32_t)q3 << 12) | ((uint32_t)q4 << 15) | ((uint32_t)nS << 18) |
         ((uint32_t)s0 << 20) | ((uint32_t)s1 << 23) | ((uint32_t)nAct << 26);
}
__host__ __device__ constexpr uint32_t r400PackB(int s0, int s1, int s2, int s3, int s4, int b0, int b1, int b2, int b3, int b4) {
  return (uint32_t)(s0 | (s1 << 1) | (s2 << 2) | (s3 << 3) | (s4 << 4)) |
         ((uint32_t)b0 << 5) | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 11) | ((uint32_t)b3 << 14) | ((uint32_t)b4 << 17);
}

// #690 (Gemini + ChatGPT): 128-CTA (16 heads x 8 blocks, 1 CTA/SM, 640 threads, 96 regs/t native) L=385..400 f16 S192+ONES
// token attention with ChatGPT's bias-minimal 3;3+2;2+2 cover (21 bias, 15 K/V, -24% TMA bytes), one-box SW128 K & V
// (halving PV HGMMAs 8->4 and K/V TMAs 4->2), and S0/S1 ping-pong wgWait1() overlap.
template <bool E8 = false, bool QK8 = false>
__global__ void __launch_bounds__(LayR400_128T<QK8>::THREADS, 1) tok90R400_128ctaK(const __grid_constant__ R2TailParams p) {
#if LF_FL90
  using L = LayR400_128T<QK8>;
  constexpr int Wd = 16 * D;
  constexpr int KV_T_BYTES = 16 * D * 2; // 1,536 B transferred by {48, 16, 1} f16 TMA
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full  = reinterpret_cast<uint64_t*>(smem + L::BARS); // 0..2 full stages, 3 tail
  uint64_t* qFull = full + 4;                                    // 0: Q full, 1: G full
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, blk = (int)blockIdx.y;

  // ChatGPT bias-minimal 3;3+2;2+2 cover (5-WG blocks first)
  uint32_t pa, pb;
  switch (blk) {
    case 0: pa = r400PackA(3, 0,1,2,0,0, 2, 0,3, 5); pb = r400PackB(0,0,0,1,1, 0,1,2,1,2); break; // A012 / D12
    case 1: pa = r400PackA(3, 0,1,6,0,0, 2, 1,3, 5); pb = r400PackB(0,0,0,1,1, 0,1,2,0,2); break; // B016 / D06
    case 2: pa = r400PackA(3, 2,3,4,0,0, 2, 0,2, 5); pb = r400PackB(0,0,1,1,1, 1,2,0,1,2); break; // A34 / C234
    case 3: pa = r400PackA(3, 3,4,5,0,0, 2, 1,3, 5); pb = r400PackB(0,0,1,1,1, 1,2,0,1,2); break; // B45 / D345
    case 4: pa = r400PackA(2, 5,6,0,0,0, 2, 0,2, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // A56 / C56
    case 5: pa = r400PackA(2, 2,3,0,0,0, 2, 1,4, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // B23 / E23
    case 6: pa = r400PackA(2, 0,1,0,0,0, 2, 2,4, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // C01 / E01
    default:pa = r400PackA(3, 4,5,6,0,0, 1, 4,0, 3); pb = r400PackB(0,0,0,0,0, 0,1,2,0,0); break; // E456
  }
  const int nB   = (int)(pa & 7u);
  const int nS   = (int)((pa >> 18) & 3u);
  const int nAct = (int)((pa >> 26) & 7u);
  auto bQtOf  = [&](int i) { return (int)((pa >> (3 + 3 * i)) & 7u); };
  auto sRowOf = [&](int s) { return (int)((pa >> (20 + 3 * s)) & 7u); };
  auto wgSOf  = [&](int w) { return (int)((pb >> w) & 1u); };
  auto wgBOf  = [&](int w) { return (int)((pb >> (5 + 3 * w)) & 7u); };

  const int bOffFull = nB * BIAS_B;
  const int bOffTail = nB * L::BIAS_T;
  const int myS = (wg < nAct) ? wgSOf(wg) : 0;
  const int myB = (wg < nAct) ? wgBOf(wg) : 0;
  const int row = sRowOf(myS);
  const int qt  = bQtOf(myB);
  const int q0  = qt * BQ;
  const bool bPre = p.biasPre;

  // Seed chunk 6 (1/256 ONES) in all 3 full stages + 1 tail stage ONCE at startup
  for (int idx = tid; idx < nS * 208; idx += L::THREADS) {
    const int sv = idx / 208, rr = idx - sv * 208;
    int rowV; uint32_t base;
    if (rr < 192) { rowV = rr & 63; base = (uint32_t)((rr >> 6) * L::STAGE + bOffFull + sv * L::KV_SZ + L::K_SZ); }
    else          { rowV = rr - 192; base = (uint32_t)(L::OFF_T + bOffTail + sv * L::KV_T + L::K_T); }
    *reinterpret_cast<uint4*>(smem + base + rowV * 128 + ((6 ^ (rowV & 7)) << 4)) =
        make_uint4(0x1c001c00u, 0x1c001c00u, 0x1c001c00u, 0x1c001c00u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  const uint32_t fullTx = (uint32_t)(nB * BIAS_B + nS * ((QK8 ? 4096 : KV_B) + KV_B));
  const uint32_t tailTx = (uint32_t)(nB * L::BIAS_T + nS * ((QK8 ? 1024 : KV_T_BYTES) + KV_T_BYTES));

  auto issueFull = [&](int t, int sl, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(sl * L::STAGE);
    if (needBias) {
      barExpect(full + sl, fullTx);
      for (int i = 0; i < nB; ++i)
        tma3(st + (uint32_t)(i * BIAS_B), &p.mb, full + sl, t * BK, bQtOf(i) * BQ, h);
    }
    for (int s = 0; s < nS; ++s) {
      const uint32_t kv = st + (uint32_t)(bOffFull + s * L::KV_SZ);
      if constexpr (QK8) {
        tma3(kv,           &p.mq32, full + sl, 1024 + h * 64,  t * BK, sRowOf(s));
        tma3(kv + L::K_SZ, &p.mq,   full + sl, 2 * Wd + h * D, t * BK, sRowOf(s));
      } else {
        tma3(kv,           &p.mq32, full + sl, Wd + h * D,     t * BK, sRowOf(s));
        tma3(kv + L::K_SZ, &p.mq32, full + sl, 2 * Wd + h * D, t * BK, sRowOf(s));
      }
    }
  };
  auto issueTail = [&](bool needBias) {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T;
    if (needBias) {
      barExpect(full + 3, tailTx);
      for (int i = 0; i < nB; ++i)
        tma3(stT + (uint32_t)(i * L::BIAS_T), &p.mbT, full + 3, 6 * BK, bQtOf(i) * BQ, h);
    }
    for (int s = 0; s < nS; ++s) {
      const uint32_t kv = stT + (uint32_t)(bOffTail + s * L::KV_T);
      if constexpr (QK8) {
        tma3(kv,          &p.mq32T, full + 3, 1024 + h * 64,  6 * BK, sRowOf(s));
        tma3(kv + L::K_T, &p.mqT,   full + 3, 2 * Wd + h * D, 6 * BK, sRowOf(s));
      } else {
        tma3(kv,          &p.mq32T, full + 3, Wd + h * D,     6 * BK, sRowOf(s));
        tma3(kv + L::K_T, &p.mq32T, full + 3, 2 * Wd + h * D, 6 * BK, sRowOf(s));
      }
    }
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 "prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mbT), "l"(&p.mq32T));
    if constexpr (QK8) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mq), "l"(&p.mqT));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) barInit(full + i, 1);
    barInit(qFull + 0, 1);
    barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, fullTx);
        for (int i = 0; i < nB; ++i)
          tma3(st + (uint32_t)(i * BIAS_B), &p.mb, full + t, t * BK, bQtOf(i) * BQ, h);
      }
      const uint32_t stT = su(smem) + (uint32_t)L::OFF_T;
      barExpect(full + 3, tailTx);
      for (int i = 0; i < nB; ++i)
        tma3(stT + (uint32_t)(i * L::BIAS_T), &p.mbT, full + 3, 6 * BK, bQtOf(i) * BQ, h);
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (wg >= nAct) return;

  auto syncAct = [&]() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (nAct == 5) __syncthreads();
    else asm volatile("bar.sync 1, %0;\n" :: "r"(nAct * 128) : "memory");
  };
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  uint32_t qa[QK8 ? 1 : 3][QK8 ? 1 : 4];
  const uint32_t smBaseU = __shfl_sync(~0u, su(smem), 0);
  const uint64_t dq0 = QK8 ? desc64(smBaseU + (uint32_t)(L::QGS + wg * 4096)) : 0ull, dq1 = dq0 + 2ull;
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  if constexpr (QK8) {
    // Dedicated L::QGS (20 KB) and L::GGS (30 KB) never collide: warps 0..2 (always < nAct since nAct >= 3)
    // issue Q, stages 0..2, tail, and G immediately with zero startup syncAct() and zero RS-mode ldsm4x / qa regs.
    if (tid == 0) {
      barExpect(qFull, (uint32_t)(nAct * 4096));
      for (int w = 0; w < nAct; ++w)
        tma3(su(smem) + (uint32_t)(L::QGS + w * 4096), &p.mq32, qFull, h * 64, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
      issueTail(!bPre);
    }
    if (tid == 32) {
      issueFull(0, 0, !bPre);
      issueFull(2, 2, !bPre);
    }
    if (tid == 64) {
      issueFull(1, 1, !bPre);
      barExpect(qFull + 1, (uint32_t)(nAct * KV_B));
      for (int w = 0; w < nAct; ++w)
        tma3(su(smem) + (uint32_t)(L::GGS + w * KV_B), &p.mg, qFull + 1, 3 * Wd + h * D, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
    }
  } else {
    if (tid == 0) {
      barExpect(qFull, (uint32_t)(nAct * KV_B));
      for (int w = 0; w < nAct; ++w)
        tma3(su(smem) + (uint32_t)(L::QGS + w * KV_B), &p.mg, qFull, h * D, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
    }
    if (tid == 32) issueFull(0, 0, !bPre);
    if (tid == 64) issueFull(1, 1, !bPre);
    float2 qbb[6];
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
    const float qs = p.scale * LOG2E;
    barWait(qFull, 0);
    const uint32_t qSu = gSu;
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
      auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
        const float2 f = __half22float2(asH2(raw));
        return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
      };
      qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
      qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    syncAct();
    if (tid == 0) issueFull(2, 2, !bPre);
    if (tid == 32) {
      barExpect(qFull + 1, (uint32_t)(nAct * KV_B));
      for (int w = 0; w < nAct; ++w)
        tma3(su(smem) + (uint32_t)(L::QGS + w * KV_B), &p.mg, qFull + 1, 3 * Wd + h * D, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
    }
    if (tid == 64) issueTail(!bPre);
  }

  TokPvAcc<true, true> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), thresholdH{};
  uint32_t bFold = 0u, ovfBad = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t, auto waitQTag) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + (uint32_t)(myB * (compactT ? L::BIAS_T : BIAS_B));
    const uint32_t kS = st + (uint32_t)((compactT ? bOffTail : bOffFull) + myS * (compactT ? L::KV_T : L::KV_SZ));
    if constexpr (compactT) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S);
    if constexpr (QK8 && decltype(waitQTag)::value) barWait(qFull, 0);
    wgFence();
    if constexpr (QK8) {
      const uint64_t dk = desc64(kS);
      if constexpr (keys == 16) { fl90::mmaS8Tail_SS(S, dq0, dk); fl90::mmaS8Tail_SS(S, dq1, dk + 2ull); }
      else                      { fl90::mmaS8_SS(S, dq0, dk);     fl90::mmaS8_SS(S, dq1, dk + 2ull); }
    } else {
      const uint64_t dk = desc128(kS);
      if constexpr (keys == 16) { mmaSTail(S, qa[0], dk); mmaSTail(S, qa[1], dk + 2ull); mmaSTail(S, qa[2], dk + 4ull); }
      else                      { mmaS(S, qa[0], dk);     mmaS(S, qa[1], dk + 2ull);     mmaS(S, qa[2], dk + 4ull); }
    }
    wgCommit();
  };
  auto doPV = [&](auto& S, uint32_t st, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr bool compactT = (keys == 16);
    fenceR(S);
    const uint32_t vS = st + (uint32_t)((compactT ? bOffTail : bOffFull) + myS * (compactT ? L::KV_T : L::KV_SZ) + (compactT ? L::K_T : L::K_SZ));
    tokSoftmaxPV192s<keys, FIRST_M, true, true>(S, acc, peaks, thresholdH, bFold, ovfBad, l0, l1, (uint32_t)desc128(vS), 0u,
                                                q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
  };

  const uint32_t st0 = su(smem), st1 = st0 + (uint32_t)L::STAGE, st2 = st0 + (uint32_t)(2 * L::STAGE), stT = st0 + (uint32_t)L::OFF_T;
  uint32_t S0[16], S1[16];

  barWait(full + 0, 0); loadAndQK(S0, st0, 0, std::true_type{}); wgWait0();
  doPV(S0, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});

  barWait(full + 1, 0); loadAndQK(S1, st1, 1, std::false_type{}); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) issueFull(3, 0, true);
  wgWait0();
  doPV(S1, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 0); loadAndQK(S0, st2, 2, std::false_type{}); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) issueFull(4, 1, true);
  wgWait0();
  doPV(S0, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 0, 1); loadAndQK(S1, st0, 3, std::false_type{}); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) issueFull(5, 2, true);
  wgWait0();
  doPV(S1, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 1, 1); loadAndQK(S0, st1, 4, std::false_type{}); wgWait0(); acc.fence();
  doPV(S0, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 1); loadAndQK(S1, st2, 5, std::false_type{}); wgWait0(); acc.fence();
  doPV(S1, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 3, 0);
  uint32_t St[4];
  loadAndQK(St, stT, 6, std::false_type{}); wgWait0(); acc.fence();
  doPV(St, stT, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});

  barWait(qFull + 1, 0);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4]; ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0(); acc.fence();
  acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
  acc.loadL(l0, l1);
  tokCheckApproxOvf<true>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
  const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
  if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 sA = tokSigH2(asH2(ga[et])), sB = tokSigH2(asH2(gb[et]));
      const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
      const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
      const __half2 yA = __hmul2(__hmul2(opA, inv0h), sA), yB = __hmul2(__hmul2(opB, inv1h), sB);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex)       = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = yB;
      }
    }
  } else {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex)       = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid);

template <int NTILES = 9>
inline void runR3OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR3W;
  static_assert(L::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); TOK90_RAN = true;
  p.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
  static const bool r3t = !(getenv("AF3_TOK_R3T") && !atoi(getenv("AF3_TOK_R3T")));
  if (r3t || NTILES == 7) {
    R2TailParams pt{};
    static_cast<Params&>(pt) = p;
    pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
    pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
    pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
    static const bool r3n3 = !(getenv("AF3_TOK_R3_N3") && !atoi(getenv("AF3_TOK_R3_N3")));
    const bool useApprox = useTokShortApprox();
    const int apMode = !useApprox ? 0 : ((NTILES == 7 && TOK90_V256 && tokS192ShortOn()) ? 2 : 1);
    auto launchT = [&](auto e8Tag, auto n3Tag, auto apTag) {
      constexpr bool e8 = decltype(e8Tag)::value, n3 = decltype(n3Tag)::value;
      constexpr int ap = decltype(apTag)::value;
      using LT = std::conditional_t<n3, LayR3W3, LayR3W>;
      static_assert(LT::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
      auto k = tok90R3OneWaveK<e8, R2TailParams, n3, NTILES, ap>;
      static LF_TLS bool readyT = false;
      if (!readyT) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES));
        if constexpr (n3) CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        readyT = true;
      }
      pdlLaunch(k, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
    };
    if constexpr (NTILES == 7) {
      if (TOK90_VT8 && apMode == 2 && vt8Takes(n, (int)rows, heads)) {
        TOK90_VT8_RAN = true;
        launchR3Pv8t(pt, grid);
        return;
      }
      if (TOK90_QK8 && p.e8 > 0.f && apMode == 2) {
        pt.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                           { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                           { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
        pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                           { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                           { 64u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
        pt.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                           { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                           { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        TOK90_QK8_RAN = true;
        static const bool tokR400_8 = !(getenv("AF3_TOK_R400_8") && !atoi(getenv("AF3_TOK_R400_8")));
        if (tokR400_8 && !TOK90_VT8 && n > 384 && n <= 400 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
          using L8 = LayR400_128T<true>;
          auto k8 = tok90R400_128ctaK<true, true>;
          static LF_TLS bool ready400_8 = false;
          if (!ready400_8) {
            CK(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L8::BYTES));
            CK(cudaFuncSetAttribute(k8, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            ready400_8 = true;
          }
          pdlLaunch(k8, dim3(16u, 8u, 1u), dim3(L8::THREADS), (size_t)L8::BYTES, pt);
          return;
        }
        using LT = LayR3W3;
        static_assert(LT::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
        auto k = tok90R3OneWaveK<true, R2TailParams, true, 7, 2, true>;
        static LF_TLS bool readyQk8 = false;
        if (!readyQk8) {
          CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES));
          CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          readyQk8 = true;
        }
        pdlLaunch(k, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
        return;
      }
      static const bool tokR400 = !getenv("AF3_TOK_R400") || atoi(getenv("AF3_TOK_R400")) != 0;
      if (tokR400 && !(p.e8 > 0.f) && apMode == 2 && !TOK90_QK8 && !TOK90_VT8 &&
          n > 384 && n <= 400 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
        R2TailParams pw = pt;
        pw.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        pw.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        static LF_TLS bool ready400 = false;
        if (!ready400) {
          CK(cudaFuncSetAttribute(tok90R400_128ctaK<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR400_128::BYTES));
          ready400 = true;
        }
        pdlLaunch(tok90R400_128ctaK<false, false>, dim3(16u, 8u, 1u), dim3(LayR400_128::THREADS), (size_t)LayR400_128::BYTES, pw);
        return;
      }
      auto go7 = [&](auto e8Tag) {
        if (apMode == 2)      launchT(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
        else if (apMode == 1) launchT(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
        else                  launchT(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
      };
      if (p.e8 > 0.f) go7(std::true_type{});
      else            go7(std::false_type{});
    } else {
      auto go9 = [&](auto apTag) {
        if (p.e8 > 0.f) { if (r3n3) launchT(std::true_type{}, std::true_type{}, apTag); else launchT(std::true_type{}, std::false_type{}, apTag); }
        else            { if (r3n3) launchT(std::false_type{}, std::true_type{}, apTag); else launchT(std::false_type{}, std::false_type{}, apTag); }
      };
      if (useApprox) go9(std::integral_constant<int, 1>{});
      else           go9(std::integral_constant<int, 0>{});
    }
    return;
  }
  if constexpr (NTILES == 9) {
    if (p.e8 > 0.f) {
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(tok90R3OneWaveK<true>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    } else {
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(tok90R3OneWaveK<false>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    }
  }
}

struct LayR4W {
  static constexpr int R = 4, THREADS = R * 128;
  static constexpr int PL32_T = 16 * 32 * 2, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;           // 45,056 B per full 64-key tile
  static constexpr int TAIL_STAGE = R * BIAS_T + 2 * KV_T;      // 11,264 B for compact 16-key tile 3
  static constexpr int OFF_T3 = 3 * STAGE;                      // 135,168 B
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;               // 146,432 B: Q (4 * 6144 = 24,576 B)
  static constexpr int GGS = QGS + R * KV_B;                    // 171,008 B: G (4 * 6144 = 24,576 B, disjoint from Q!)
  static constexpr int ONES = GGS + R * KV_B;                   // 195,584 B: 512 B shared 1/256 ONES plane
  static constexpr int BARS = ONES + 512;                       // 196,096 B: 4 full + qFull + gFull = 6 bars
  static constexpr int BYTES = BARS + 64;                       // 196,160 B (191.6 KiB <= 196 KiB carveout)
};

// 1-wave 4-WG token attention for 4-tile lengths (193..208, e.g. L=200): 80 CTAs = 1 CTA/SM on 132 SMs,
// half the K/V traffic vs R=2 (160 CTAs), all 4 tiles + Q + G resident simultaneously with zero mid-kernel
// __syncthreads() and full QK(t+1)/PV(t) pipelining (512 thr -> REG128 budget).
template <bool E8, int AP_MODE = 0>
__global__ void __launch_bounds__(512, 1) tok90R4OneWaveK(const __grid_constant__ R2TailParams p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  constexpr bool PV_HACC = S192;
#if LF_FL90
  using L = LayR4W;
  constexpr int R = L::R, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int q0 = wg * BQ;
  const bool bPre = p.biasPre;
  if constexpr (ONES) {
    if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::ONES)[tid] = 0x1c001c00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  auto issueFullKV = [&](int t, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
    if (needBias) {
      barExpect(full + t, (uint32_t)L::STAGE);
      tma3(st,              &p.mb, full + t, t * BK, 0,      h);
      tma3(st + BIAS_B,     &p.mb, full + t, t * BK, BQ,     h);
      tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 2 * BQ, h);
      tma3(st + 3 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
    }
    tma3(st + R * BIAS_B,               &p.mq32, full + t, Wd + h * D,          t * BK, row);
    tma3(st + R * BIAS_B + PL32,        &p.mq,   full + t, Wd + h * D + 32,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + t, 2 * Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + t, 2 * Wd + h * D + 32, t * BK, row);
  };
  auto issueTailKV = [&](bool needBias) {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
    if (needBias) {
      barExpect(full + 3, (uint32_t)L::TAIL_STAGE);
      tma3(stT,                 &p.mbT, full + 3, 3 * BK, 0,      h);
      tma3(stT + L::BIAS_T,     &p.mbT, full + 3, 3 * BK, BQ,     h);
      tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      tma3(stT + 3 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
    }
    tma3(stT + R * L::BIAS_T,                       &p.mq32T, full + 3, Wd + h * D,          3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::PL32_T,           &p.mqT,   full + 3, Wd + h * D + 32,     3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::KV_T,             &p.mq32T, full + 3, 2 * Wd + h * D,      3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T, &p.mqT,   full + 3, 2 * Wd + h * D + 32, 3 * BK, row);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 "prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n prefetch.tensormap [%6];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq), "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)L::STAGE);
        tma3(st,              &p.mb, full + t, t * BK, 0,      h);
        tma3(st + BIAS_B,     &p.mb, full + t, t * BK, BQ,     h);
        tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 2 * BQ, h);
        tma3(st + 3 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
      }
      const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
      barExpect(full + 3, (uint32_t)L::TAIL_STAGE);
      tma3(stT,                 &p.mbT, full + 3, 3 * BK, 0,      h);
      tma3(stT + L::BIAS_T,     &p.mbT, full + 3, 3 * BK, BQ,     h);
      tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      tma3(stT + 3 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      tma3(su(smem) + L::QGS + r * KV_B, &p.mg, qFull, h * D, r * BQ, row);
    issueFullKV(0, !bPre);
    issueFullKV(1, !bPre);
    issueFullKV(2, !bPre);
    issueTailKV(!bPre);
    barExpect(gFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      tma3(su(smem) + L::GGS + r * KV_B, &p.mg, gFull, 3 * Wd + h * D, r * BQ, row);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }

  TokPvAcc<PV_HACC, ONES> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), thresholdH{};
  uint32_t bFold = 0u, ovfBad = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + L::PL32_T));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold)))) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      if constexpr (APPROX) {
        const __half2 prev = __lows2half2(hn0, hn1);
        const __half2 merged = (t == 0) ? both : tokMax2<true>(prev, both);
        const float2 nf = __half22float2(merged);
        if (t != 0) {
          const float2 of = __half22float2(prev);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f)));
        hn0 = __low2half2(merged); hn1 = __high2half2(merged);
      } else {
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
        else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokEx2Short<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma(z, dv64 + (uint64_t)(kk * 64), dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };
  auto pvFromS192 = [&](auto& S, uint32_t st, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    if constexpr (S192) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      constexpr bool compactT = (keys == 16);
      fenceR(S);
      const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
      const uint32_t v64Lo = (uint32_t)desc64(vS);
      const uint32_t v32 = vS + (compactT ? L::PL32_T : PL32);
      const uint32_t onesAddr = su(smem) + (uint32_t)L::ONES;
      const uint32_t v32Lo = ONES ? (((v32 >> 4) & 0x3fffu) | ((((onesAddr - v32) >> 4) & 0x3fffu) << 16)) : (uint32_t)desc32(v32);
      tokSoftmaxPV192s<keys, FIRST_M, ONES>(S, acc, peaks, thresholdH, bFold, ovfBad, l0, l1, v64Lo, v32Lo, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    }
  };

  const uint32_t st0 = su(smem);
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)L::OFF_T3;

  // Tile 0 QK -> overlapped PV0 + QK1 -> overlapped PV1 + QK2 -> overlapped PV2 + QK3 -> PV3 + Gate load!
  uint32_t S0[16], S1[16];
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0);
  wgWait0();
  if constexpr (S192) {
    pvFromS192(S0, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
  } else {
    softmaxAndScale(S0, 0);
    issuePVAndSumL(S0, st0);
  }
  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1);
  wgWait0();
  acc.fence();
  if constexpr (S192) {
    pvFromS192(S1, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  } else {
    softmaxAndScale(S1, 1);
    issuePVAndSumL(S1, st1);
  }
  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2);
  wgWait0();
  acc.fence();
  if constexpr (S192) {
    pvFromS192(S0, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  } else {
    softmaxAndScale(S0, 2);
    issuePVAndSumL(S0, st2);
  }
  barWait(full + 3, 0);
  uint32_t S3[4];
  loadAndQK(S3, st3, 3);
  wgWait0();
  acc.fence();
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  if constexpr (S192) {
    pvFromS192(S3, st3, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
    barWait(gFull, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    acc.fence();
    acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    const float invNum = (E8 ? p.e8 : 1.f) * (!ONES ? 256.f : 1.f);
    inv0 = invNum / l0; inv1 = invNum / l1;
  } else {
    softmaxAndScale(S3, 3);
    issuePVAndSumL(S3, st3);
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(gFull, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    acc.fence();
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
  { auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
  }; if constexpr (S192) { if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 sA = tokSigH2(asH2(ga[et])), sB = tokSigH2(asH2(gb[et]));
      const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
      const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
      const __half2 yA = __hmul2(__hmul2(opA, inv0h), sA), yB = __hmul2(__hmul2(opB, inv1h), sB);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = yB;
      }
    }
  } else epiF32(); } else epiF32(); }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

// (Gemini C130) 128-CTA 3-WG Hybrid one-wave kernel for L=193..208 (heads=16, rows=5, sms>=128):
//   blk 0..4: share K/V of sample=blk across 3 WGs (q0, q1, q3);
//   blk 5,6:  share bias[q2] across 2 WGs (samples 0,1 and 2,3);
//   blk 7:    1 WG (q2, sample 4).
// 100% bit-exact WGMMA across all 4 modes (8p/16p/8a/16a), REG:70 STACK:0, -2.3 ms standalone at L=200!
// (fable 12-19, W = true: a K or V tile is ONE 96-B-wide TMA box under the 128-B swizzle instead of a 64-B box + a 32-B box.
//  A request costs its issuing thread ~140 ns whatever it carries, so this halves the K / V requests; the box lands with 128 B
//  reserved a row, 16-B chunk c of row r at chunk c ^ (r & 7), the two spare chunks untouched (patches/fable-tma96.cu), which is
//  the layout an SW128 descriptor reads: QK takes the three K slices at +0 / +2 / +4, and PV is ONE m64n48 wgmma instead of
//  n32 + n16. A tile then holds 8,192 B (tail 2,048 B) of shared memory for 6,144 (1,536) B of data.)
template <bool W = false, bool QK8 = false> struct LayR4_128T {
  static constexpr int BIAS_T    = BQ * 16 * 2;                  // 2,048 B
  static constexpr int PL32_T    = 16 * 32 * 2;                  // 1,024 B
  static constexpr int PL16_T    = 16 * 16 * 2;                  //   512 B
  static constexpr int KV_T      = PL32_T + PL16_T;              // 1,536 B of data in a tail K or V tile
  static constexpr int K_SZ      = QK8 ? 4096 : (W ? 64 * 128 : KV_B);
  static constexpr int V_SZ      = W ? 64 * 128 : KV_B;
  static constexpr int KVP       = V_SZ;
  static constexpr int KV_PAIR   = K_SZ + V_SZ;                  // 12,288 B (W && QK8 or !W) / 16,384 B (W && !QK8)
  static constexpr int K_T       = QK8 ? 1024 : (W ? 16 * 128 : KV_T);
  static constexpr int V_T       = W ? 16 * 128 : KV_T;
  static constexpr int KVP_T     = V_T;
  static constexpr int KV_PAIR_T = K_T + V_T;                    //  3,072 B (W && QK8 or !W) /  4,096 B (W && !QK8)
  static constexpr int STAGE     = 3 * BIAS_B + KV_PAIR;         // 36,864 B (W && QK8 or !W); W && !QK8: 40,960 B
  static constexpr int TAIL      = 3 * BIAS_T + KV_PAIR_T;       //  9,216 B (W && QK8 or !W); W && !QK8: 10,240 B
  static constexpr int OFF_T3    = 3 * STAGE;                    // 110,592 B (W && QK8)
  static constexpr int Q_SLOT    = QK8 ? 4096 : KV_B;
  static constexpr int QGS       = OFF_T3 + TAIL;                // 119,808 B (W && QK8)
  static constexpr int GGS       = QGS + 3 * Q_SLOT;             // 132,096 B (QK8) / 138,240 B (!QK8)
  static constexpr int ONES      = GGS + 3 * KV_B;               // 150,528 B (QK8) / 156,672 B (!QK8)
  static constexpr int BARS      = ONES + 512;                   // 151,040 B (QK8) / 157,184 B (!QK8)
  static constexpr int BYTES     = BARS + 6 * 8;                 // 151,088 B (W && QK8) / 157,232 B (!W) / 170,544 B (W && !QK8)
  static constexpr int THREADS   = 384;
};
using LayR4_128 = LayR4_128T<false, false>;
static_assert(LayR4_128::BYTES <= 232448 && LayR4_128T<true>::BYTES <= 232448 && LayR4_128T<true, true>::BYTES <= 171008, "tok90R4_128ctaK smem");
static_assert(LayR4_128T<true>::STAGE % 1024 == 0 && LayR4_128T<true>::OFF_T3 % 1024 == 0 && (3 * LayR4_128T<true>::BIAS_T) % 1024 == 0 &&
              LayR4_128T<true, true>::STAGE % 1024 == 0 && LayR4_128T<true, true>::OFF_T3 % 1024 == 0 &&
              LayR4_128T<true, true>::KV_PAIR % 1024 == 0 && LayR4_128T<true, true>::KV_PAIR_T % 1024 == 0 &&
              LayR4_128T<true, true>::QGS % 512 == 0,
              "tok90R4_128ctaK: SW128 K / V tiles need 1,024-B aligned bases and SW64 Q/K need 512-B aligned bases");

template <bool E8, int AP_MODE = 0, bool W128 = false, bool QK8 = false>
__global__ void __launch_bounds__(LayR4_128::THREADS, 1) tok90R4_128ctaK(const __grid_constant__ R2TailParams p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  constexpr bool PV_HACC = S192;
#if LF_FL90
  static_assert(!W128 || AP_MODE == 0 || AP_MODE == 2, "tok90R4_128ctaK: the one-box K / V form is built for the plain and the S192 + ONES paths");
  static_assert(!QK8 || (W128 && AP_MODE == 2), "tok90R4_128ctaK: QK8 requires W128 && AP_MODE == 2");
  using L = LayR4_128T<W128, QK8>;
  constexpr int Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, blk = (int)blockIdx.y;
  const bool shareKV = (blk < 5);
  const int nAct = shareKV ? 3 : (blk == 7 ? 1 : 2);
  const int sBase = (blk == 5) ? 0 : (blk == 6 ? 2 : 4);
  const int qt = shareKV ? (wg < 2 ? wg : 3) : 2;
  const int row = shareKV ? blk : (sBase + wg);
  const int q0 = qt * BQ;
  const bool bPre = p.biasPre;
  if constexpr (ONES) {
    if constexpr (!W128) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::ONES)[tid] = 0x1c001c00u;
    }
    if constexpr (W128) {
      // the eight ones of every V row live in the row's spare chunk (logical chunk 6 -> chunk 6 ^ (row & 7)); TMA leaves it alone
      const int nV = shareKV ? 1 : nAct;
      for (int idx = tid; idx < nV * 208; idx += L::THREADS) {
        const int sv = idx / 208, rr = idx - sv * 208;
        int rowV; uint32_t base;
        if (rr < 192) {
          rowV = rr & 63;
          base = (uint32_t)((rr >> 6) * L::STAGE + (shareKV ? 3 * BIAS_B : BIAS_B + sv * L::KV_PAIR) + L::K_SZ);
        } else {
          rowV = rr - 192;
          base = (uint32_t)(L::OFF_T3 + (shareKV ? 3 * L::BIAS_T : L::BIAS_T + sv * L::KV_PAIR_T) + L::K_T);
        }
        *reinterpret_cast<uint4*>(smem + base + rowV * 128 + ((6 ^ (rowV & 7)) << 4)) = make_uint4(0x1c001c00u, 0x1c001c00u, 0x1c001c00u, 0x1c001c00u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }

  float2 qbb[QK8 ? 1 : 6];
  if constexpr (!QK8) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }

  constexpr int K_TX = QK8 ? 4096 : KV_B;
  constexpr int KT_TX = QK8 ? 1024 : L::KV_T;
  const uint32_t fullStageBytes = shareKV ? (uint32_t)(3 * BIAS_B + K_TX + KV_B) : (uint32_t)(BIAS_B + nAct * (K_TX + KV_B));
  const uint32_t tailStageBytes = shareKV ? (uint32_t)(3 * L::BIAS_T + KT_TX + L::KV_T) : (uint32_t)(L::BIAS_T + nAct * (KT_TX + L::KV_T));

  auto issueFullKV = [&](int t, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
    if (needBias) {
      barExpect(full + t, fullStageBytes);
      if (shareKV) {
        tma3(st + 0 * BIAS_B, &p.mb, full + t, t * BK, 0 * BQ, h);
        tma3(st + 1 * BIAS_B, &p.mb, full + t, t * BK, 1 * BQ, h);
        tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
      } else {
        tma3(st, &p.mb, full + t, t * BK, 2 * BQ, h);
      }
    }
    if (shareKV) {
      const uint32_t kv = st + 3 * BIAS_B;
      if constexpr (QK8) {
        tma3(kv,           &p.mq32, full + t, 1024 + h * 64,  t * BK, blk);
        tma3(kv + L::K_SZ, &p.mq,   full + t, 2 * Wd + h * D, t * BK, blk);
      } else if constexpr (W128) {
        tma3(kv,          &p.mq32, full + t, Wd + h * D,     t * BK, blk);
        tma3(kv + L::KVP, &p.mq32, full + t, 2 * Wd + h * D, t * BK, blk);
      } else {
      tma3(kv,               &p.mq32, full + t, Wd + h * D,          t * BK, blk);
      tma3(kv + PL32,        &p.mq,   full + t, Wd + h * D + 32,     t * BK, blk);
      tma3(kv + KV_B,        &p.mq32, full + t, 2 * Wd + h * D,      t * BK, blk);
      tma3(kv + KV_B + PL32, &p.mq,   full + t, 2 * Wd + h * D + 32, t * BK, blk);
      }
    } else {
      for (int s = 0; s < nAct; ++s) {
        const uint32_t kv = st + BIAS_B + (uint32_t)(s * L::KV_PAIR);
        if constexpr (QK8) {
          tma3(kv,           &p.mq32, full + t, 1024 + h * 64,  t * BK, sBase + s);
          tma3(kv + L::K_SZ, &p.mq,   full + t, 2 * Wd + h * D, t * BK, sBase + s);
        } else if constexpr (W128) {
          tma3(kv,          &p.mq32, full + t, Wd + h * D,     t * BK, sBase + s);
          tma3(kv + L::KVP, &p.mq32, full + t, 2 * Wd + h * D, t * BK, sBase + s);
        } else {
        tma3(kv,               &p.mq32, full + t, Wd + h * D,          t * BK, sBase + s);
        tma3(kv + PL32,        &p.mq,   full + t, Wd + h * D + 32,     t * BK, sBase + s);
        tma3(kv + KV_B,        &p.mq32, full + t, 2 * Wd + h * D,      t * BK, sBase + s);
        tma3(kv + KV_B + PL32, &p.mq,   full + t, 2 * Wd + h * D + 32, t * BK, sBase + s);
        }
      }
    }
  };
  auto issueTailKV = [&](bool needBias) {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
    if (needBias) {
      barExpect(full + 3, tailStageBytes);
      if (shareKV) {
        tma3(stT + 0 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 0 * BQ, h);
        tma3(stT + 1 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 1 * BQ, h);
        tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
      } else {
        tma3(stT, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      }
    }
    if (shareKV) {
      const uint32_t kv = stT + 3 * L::BIAS_T;
      if constexpr (QK8) {
        tma3(kv,          &p.mq32T, full + 3, 1024 + h * 64,  3 * BK, blk);
        tma3(kv + L::K_T, &p.mqT,   full + 3, 2 * Wd + h * D, 3 * BK, blk);
      } else if constexpr (W128) {
        tma3(kv,            &p.mq32T, full + 3, Wd + h * D,     3 * BK, blk);
        tma3(kv + L::KVP_T, &p.mq32T, full + 3, 2 * Wd + h * D, 3 * BK, blk);
      } else {
      tma3(kv,                       &p.mq32T, full + 3, Wd + h * D,          3 * BK, blk);
      tma3(kv + L::PL32_T,           &p.mqT,   full + 3, Wd + h * D + 32,     3 * BK, blk);
      tma3(kv + L::KV_T,             &p.mq32T, full + 3, 2 * Wd + h * D,      3 * BK, blk);
      tma3(kv + L::KV_T + L::PL32_T, &p.mqT,   full + 3, 2 * Wd + h * D + 32, 3 * BK, blk);
      }
    } else {
      for (int s = 0; s < nAct; ++s) {
        const uint32_t kv = stT + L::BIAS_T + (uint32_t)(s * L::KV_PAIR_T);
        if constexpr (QK8) {
          tma3(kv,          &p.mq32T, full + 3, 1024 + h * 64,  3 * BK, sBase + s);
          tma3(kv + L::K_T, &p.mqT,   full + 3, 2 * Wd + h * D, 3 * BK, sBase + s);
        } else if constexpr (W128) {
          tma3(kv,            &p.mq32T, full + 3, Wd + h * D,     3 * BK, sBase + s);
          tma3(kv + L::KVP_T, &p.mq32T, full + 3, 2 * Wd + h * D, 3 * BK, sBase + s);
        } else {
        tma3(kv,                       &p.mq32T, full + 3, Wd + h * D,          3 * BK, sBase + s);
        tma3(kv + L::PL32_T,           &p.mqT,   full + 3, Wd + h * D + 32,     3 * BK, sBase + s);
        tma3(kv + L::KV_T,             &p.mq32T, full + 3, 2 * Wd + h * D,      3 * BK, sBase + s);
        tma3(kv + L::KV_T + L::PL32_T, &p.mqT,   full + 3, 2 * Wd + h * D + 32, 3 * BK, sBase + s);
        }
      }
    }
  };

  uint64_t* qFullW = W128 ? reinterpret_cast<uint64_t*>(smem + L::ONES) : qFull;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 "prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n prefetch.tensormap [%6];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq), "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    if constexpr (W128) { barInit(qFullW + 0, 1); barInit(qFullW + 1, 1); barInit(qFullW + 2, 1); }
    else barInit(qFull, 1);
    barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, fullStageBytes);
        if (shareKV) {
          tma3(st + 0 * BIAS_B, &p.mb, full + t, t * BK, 0 * BQ, h);
          tma3(st + 1 * BIAS_B, &p.mb, full + t, t * BK, 1 * BQ, h);
          tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
        } else {
          tma3(st, &p.mb, full + t, t * BK, 2 * BQ, h);
        }
      }
      const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
      barExpect(full + 3, tailStageBytes);
      if (shareKV) {
        tma3(stT + 0 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 0 * BQ, h);
        tma3(stT + 1 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 1 * BQ, h);
        tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
      } else {
        tma3(stT, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      }
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if constexpr (QK8) {
    if (wg >= nAct) return;
    if ((tid & 127) == 0) {
      barExpect(qFullW + wg, 4096u);
      tma3(su(smem) + L::QGS + (uint32_t)(wg * 4096), &p.mq32, qFullW + wg, h * 64, q0, row);
    }
    if (tid == 32) {
      issueFullKV(0, !bPre);
      issueFullKV(1, !bPre);
    }
    if (tid == 64) {
      issueFullKV(2, !bPre);
      issueTailKV(!bPre);
    }
    if (tid == 96) {
      barExpect(gFull, (uint32_t)(nAct * KV_B));
      if (shareKV) {
        tma3(su(smem) + L::GGS + 0 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 0 * BQ, blk);
        tma3(su(smem) + L::GGS + 1 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 1 * BQ, blk);
        tma3(su(smem) + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 3 * BQ, blk);
      } else {
        for (int s = 0; s < nAct; ++s)
          tma3(su(smem) + L::GGS + s * KV_B, &p.mg, gFull, 3 * Wd + h * D, 2 * BQ, sBase + s);
      }
    }
  } else if constexpr (W128) {
    if (wg >= nAct) return;
    if ((tid & 127) == 0) {
      barExpect(qFullW + wg, (uint32_t)KV_B);
      tma3(su(smem) + L::QGS + (uint32_t)(wg * KV_B), &p.mg, qFullW + wg, h * D, q0, row);
    }
    if (tid == 32) {
      issueFullKV(0, !bPre);
    }
  } else {
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(nAct * KV_B));
    if (shareKV) {
      tma3(su(smem) + L::QGS + 0 * KV_B, &p.mg, qFull, h * D, 0 * BQ, blk);
      tma3(su(smem) + L::QGS + 1 * KV_B, &p.mg, qFull, h * D, 1 * BQ, blk);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, 3 * BQ, blk);
    } else {
      for (int s = 0; s < nAct; ++s)
        tma3(su(smem) + L::QGS + s * KV_B, &p.mg, qFull, h * D, 2 * BQ, sBase + s);
    }
    issueFullKV(0, !bPre);
    issueFullKV(1, !bPre);
    issueFullKV(2, !bPre);
    issueTailKV(!bPre);
    barExpect(gFull, (uint32_t)(nAct * KV_B));
    if (shareKV) {
      tma3(su(smem) + L::GGS + 0 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 0 * BQ, blk);
      tma3(su(smem) + L::GGS + 1 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 1 * BQ, blk);
      tma3(su(smem) + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 3 * BQ, blk);
    } else {
      for (int s = 0; s < nAct; ++s)
        tma3(su(smem) + L::GGS + s * KV_B, &p.mg, gFull, 3 * Wd + h * D, 2 * BQ, sBase + s);
    }
  }
  if (wg >= nAct) return;
  }

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const uint32_t smBaseU = __shfl_sync(~0u, su(smem), 0);
  const uint64_t dq0 = QK8 ? desc64(smBaseU + (uint32_t)(L::QGS + wg * 4096)) : 0ull, dq1 = dq0 + 2ull;
  uint32_t qa[QK8 ? 1 : 3][QK8 ? 1 : 4];
  if constexpr (!QK8) {
    const float qs = p.scale * LOG2E;
    barWait(W128 ? (qFullW + wg) : qFull, 0);
    const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
      auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
        const float2 f = __half22float2(asH2(raw));
        return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
      };
      qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
      qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
    }
  }

  TokPvAcc<PV_HACC, ONES> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), thresholdH{};
  uint32_t bFold = 0u, ovfBad = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t, auto waitQTag) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    constexpr int B_SZ = compactT ? L::BIAS_T : BIAS_B;
    constexpr int PAIR_SZ = compactT ? L::KV_PAIR_T : L::KV_PAIR;
    const uint32_t bS = shareKV ? (st + (uint32_t)(wg * B_SZ)) : st;
    const uint32_t kS = shareKV ? (st + (uint32_t)(3 * B_SZ)) : (st + (uint32_t)(B_SZ + wg * PAIR_SZ));
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S);
    if constexpr (QK8 && decltype(waitQTag)::value) barWait(qFullW + wg, 0);
    wgFence();
    if constexpr (QK8) {
      const uint64_t dk = desc64(kS);
      if constexpr (keys == 16) { fl90::mmaS8Tail_SS(S, dq0, dk); fl90::mmaS8Tail_SS(S, dq1, dk + 2ull); }
      else                      { fl90::mmaS8_SS(S, dq0, dk);     fl90::mmaS8_SS(S, dq1, dk + 2ull); }
    } else {
      const uint64_t dk64 = W128 ? desc128(kS) : desc64(kS);
      if constexpr (W128) {
        if constexpr (keys == 16) { mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], dk64 + 4ull); }
        else                      { mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], dk64 + 4ull); }
      } else if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + L::PL32_T));
      } else {
        mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
      }
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold)))) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      if constexpr (APPROX) {
        const __half2 prev = __lows2half2(hn0, hn1);
        const __half2 merged = (t == 0) ? both : tokMax2<true>(prev, both);
        const float2 nf = __half22float2(merged);
        if (t != 0) {
          const float2 of = __half22float2(prev);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f)));
        hn0 = __low2half2(merged); hn1 = __high2half2(merged);
      } else {
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
        else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    constexpr int B_SZ = compactT ? L::BIAS_T : BIAS_B;
    constexpr int KV_SZ = compactT ? L::KVP_T : L::KVP;
    const uint32_t kS = shareKV ? (st + (uint32_t)(3 * B_SZ)) : (st + (uint32_t)(B_SZ + wg * 2 * KV_SZ));
    const uint32_t vS = kS + (uint32_t)KV_SZ;
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokEx2Short<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      if constexpr (W128 && AP_MODE == 0) acc.mma48(z, desc128(vS) + (uint64_t)(kk * 128));
      else acc.mma(z, dv64 + (uint64_t)(kk * 64), dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };
  auto pvFromS192 = [&](auto& S, uint32_t st, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    if constexpr (S192) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      constexpr bool compactT = (keys == 16);
      constexpr int B_SZ = compactT ? L::BIAS_T : BIAS_B;
      constexpr int PAIR_SZ = compactT ? L::KV_PAIR_T : L::KV_PAIR;
      constexpr int K_CUR = compactT ? L::K_T : L::K_SZ;
      fenceR(S);
      const uint32_t kS = shareKV ? (st + (uint32_t)(3 * B_SZ)) : (st + (uint32_t)(B_SZ + wg * PAIR_SZ));
      const uint32_t vS = kS + (uint32_t)K_CUR;
      const uint32_t v64Lo = (uint32_t)desc64(vS);
      const uint32_t v32 = vS + (compactT ? L::PL32_T : PL32);
      const uint32_t onesAddr = su(smem) + (uint32_t)L::ONES;
      const uint32_t v32Lo = ONES ? (((v32 >> 4) & 0x3fffu) | ((((onesAddr - v32) >> 4) & 0x3fffu) << 16)) : (uint32_t)desc32(v32);
      if constexpr (W128)
        tokSoftmaxPV192s<keys, FIRST_M, ONES, true>(S, acc, peaks, thresholdH, bFold, ovfBad, l0, l1, (uint32_t)desc128(vS), 0u, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
      else
      tokSoftmaxPV192s<keys, FIRST_M, ONES>(S, acc, peaks, thresholdH, bFold, ovfBad, l0, l1, v64Lo, v32Lo, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    }
  };

  const uint32_t st0 = su(smem);
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)L::OFF_T3;

  uint32_t S0[16], S1[16];
  if constexpr (W128 && !QK8) {
    if (tid == 32) {
      issueFullKV(1, !bPre);
      issueFullKV(2, !bPre);
    }
  }
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0, std::true_type{});
  if constexpr (W128 && !QK8) {
    if (tid == 32) {
      issueTailKV(!bPre);
      barExpect(gFull, (uint32_t)(nAct * KV_B));
      if (shareKV) {
        tma3(su(smem) + L::GGS + 0 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 0 * BQ, blk);
        tma3(su(smem) + L::GGS + 1 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 1 * BQ, blk);
        tma3(su(smem) + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, 3 * BQ, blk);
      } else {
        for (int s = 0; s < nAct; ++s)
          tma3(su(smem) + L::GGS + s * KV_B, &p.mg, gFull, 3 * Wd + h * D, 2 * BQ, sBase + s);
      }
    }
  }
  wgWait0();
  if constexpr (S192) pvFromS192(S0, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
  else { softmaxAndScale(S0, 0); issuePVAndSumL(S0, st0); }
  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1, std::false_type{});
  wgWait0();
  acc.fence();
  if constexpr (S192) pvFromS192(S1, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  else { softmaxAndScale(S1, 1); issuePVAndSumL(S1, st1); }
  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2, std::false_type{});
  wgWait0();
  acc.fence();
  if constexpr (S192) pvFromS192(S0, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  else { softmaxAndScale(S0, 2); issuePVAndSumL(S0, st2); }
  barWait(full + 3, 0);
  uint32_t S3[4];
  loadAndQK(S3, st3, 3, std::false_type{});
  wgWait0();
  acc.fence();
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  if constexpr (S192) {
    pvFromS192(S3, st3, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
    barWait(gFull, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    acc.fence();
    acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    const float invNum = (E8 ? p.e8 : 1.f) * (!ONES ? 256.f : 1.f);
    inv0 = invNum / l0; inv1 = invNum / l1;
  } else {
    softmaxAndScale(S3, 3);
    issuePVAndSumL(S3, st3);
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(gFull, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    acc.fence();
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
  { auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
  }; if constexpr (S192) { if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 sA = tokSigH2(asH2(ga[et])), sB = tokSigH2(asH2(gb[et]));
      const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
      const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
      const __half2 yA = __hmul2(__hmul2(opA, inv0h), sA), yB = __hmul2(__hmul2(opB, inv1h), sB);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = yB;
      }
    }
  } else epiF32(); } else epiF32(); }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

inline void runR4OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR4W;
  static_assert(L::BYTES <= 232448, "tok90R4OneWave shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  R2TailParams pt{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  pt.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mg    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  pt.mb    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
  pt.out = out; pt.qBias = qBias; pt.outRowStride = (size_t)n * W; pt.outPosStride = W;
  pt.n = n; pt.heads = heads; pt.rows = (int)rows; pt.scale = scale; pt.e8 = TOK90_E8; pt.halfEpi = tokH2EpiOn(); TOK90_RAN = true;
  pt.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  pt.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 1u);
  const bool useApprox = useTokShortApprox();
  const int apMode = !useApprox ? 0 : ((TOK90_V256 && tokS192ShortOn()) ? 2 : 1);
  const int r4_128 = tokR4_128Env();
  if (r4_128 > 0 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
    const dim3 grid128((unsigned)heads, 8u, 1u);
    // (launched with 171,008 B although the kernel uses 157,232: that puts this one kernel of the 200-token block loop in the
    //  196 KiB shared-memory step. The projection kernels of the 16-bit and plain 8-bit modes fill the 164 KiB step to within
    //  3 KB, so beside the gated add's blocks they have no room and cannot start their weight loads early; with any one kernel
    //  of the loop at the next step they can. Measured, GH200, 200 tokens, diffusion: 16-bit approx -2.3 ms, 16-bit -1.0,
    //  8-bit -1.5, 8-bit approx level (its split QKVG is at that step already). Same bytes out. AF3_TOK_STEP196=0: off)
    static const bool step196 = !(getenv("AF3_TOK_STEP196") && !atoi(getenv("AF3_TOK_STEP196")));
    constexpr int smemStep196 = 167936 - 1024 + 4096;
    static_assert((int)LayR4_128::BYTES <= smemStep196 && smemStep196 <= 232448, "tok90R4_128ctaK launch smem");
    const size_t smem128 = step196 ? (size_t)smemStep196 : (size_t)LayR4_128::BYTES;
    const int tokW128 = tokW128Env();   // bit 0: plain path, bit 1: S192 + ONES path
    if (TOK90_QK8 && pt.e8 > 0.f && apMode == 2 && (tokW128 & 2)) {
      static_assert((int)LayR4_128T<true, true>::BYTES <= smemStep196, "tok90R4_128ctaK QK8 launch smem");
      R2TailParams pq = pt;
      pq.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                         { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                         { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      pq.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                         { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                         { 64u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      pq.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      pq.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      TOK90_QK8_RAN = true;
      auto kq = tok90R4_128ctaK<true, 2, true, true>;
      static LF_TLS bool readyQk8 = false;
      if (!readyQk8) {
        CK(cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
        readyQk8 = true;
      }
      pdlLaunch(kq, grid128, dim3(LayR4_128::THREADS), (size_t)smemStep196, pq);
      return;
    }
    auto go128 = [&](auto e8Tag, auto apTag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      constexpr int AP = decltype(apTag)::value;
      auto k = tok90R4_128ctaK<E8, AP>;
      static LF_TLS bool ready128 = false;
      if (!ready128) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
        ready128 = true;
      }
      pdlLaunch(k, grid128, dim3(LayR4_128::THREADS), smem128, pt);
    };
    // (plain softmax path: K / V tiles as one 96-B SW128 box each. AF3_TOK_W128=0: the two-box form)
    auto goW = [&](auto e8Tag, auto apTag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      constexpr int AP = decltype(apTag)::value;
      static_assert((int)LayR4_128T<true>::BYTES <= smemStep196, "tok90R4_128ctaK W128 launch smem");
      R2TailParams pw = pt;
      pw.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      pw.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      auto k = tok90R4_128ctaK<E8, AP, true>;
      static LF_TLS bool readyW = false;
      if (!readyW) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
        readyW = true;
      }
      pdlLaunch(k, grid128, dim3(LayR4_128::THREADS), (size_t)smemStep196, pw);
    };
    auto disp128 = [&](auto e8Tag) {
      if (apMode == 0 && (tokW128 & 1)) { goW(e8Tag, std::integral_constant<int, 0>{}); return; }
      if (apMode == 2 && (tokW128 & 2)) { goW(e8Tag, std::integral_constant<int, 2>{}); return; }
      if (apMode == 2)      go128(e8Tag, std::integral_constant<int, 2>{});
      else if (apMode == 1) go128(e8Tag, std::integral_constant<int, 1>{});
      else                  go128(e8Tag, std::integral_constant<int, 0>{});
    };
    if (pt.e8 > 0.f) disp128(std::true_type{});
    else             disp128(std::false_type{});
    return;
  }
  auto go = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    constexpr int AP = decltype(apTag)::value;
    auto k = tok90R4OneWaveK<E8, AP>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      ready = true;
    }
    pdlLaunch(k, grid, dim3(L::THREADS), (size_t)L::BYTES, pt);
  };
  auto disp = [&](auto e8Tag) {
    if (apMode == 2)      go(e8Tag, std::integral_constant<int, 2>{});
    else if (apMode == 1) go(e8Tag, std::integral_constant<int, 1>{});
    else                  go(e8Tag, std::integral_constant<int, 0>{});
  };
  if (pt.e8 > 0.f) disp(std::true_type{});
  else             disp(std::false_type{});
}

template <int NST, bool SWZ>
inline void runR2Single(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR2S<NST>;
  static_assert(L::BYTES * 2 <= 232448, "tok90R2Single shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); TOK90_RAN = true;
  p.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + 1) / 2;
  p.items = (int)((size_t)QGN * heads * rows);
  const dim3 grid = SWZ ? dim3((unsigned)heads, (unsigned)rows, (unsigned)QGN)
                        : dim3((unsigned)QGN, (unsigned)heads, (unsigned)rows);
  const bool useApprox = useTokShortApprox();
  auto launch = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
    auto go = [&](auto tail) {
      constexpr bool SK = decltype(tail)::value;
      if constexpr (NST == 2 && !SWZ && SK) {
        static const bool r2t = !(getenv("AF3_TOK_R2T") && !atoi(getenv("AF3_TOK_R2T")));
        if (r2t) {
          using LT = LayR2S<2, true>;
          static_assert(LT::BYTES * 2 <= 167936 - 2048, "tok90R2SingleK TAIL_SLOT fits 2 CTAs in 164 KiB");
          R2TailParams pt{};
          static_cast<Params&>(pt) = p;
          pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
          pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
          pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
          auto kt = tok90R2SingleK<NST, E8, true, SWZ, R2TailParams, AP>;
          static LF_TLS bool readyT = false;
          if (!readyT) { CK(cudaFuncSetAttribute(kt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES)); readyT = true; }
          pdlLaunch(kt, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
          return;
        }
      }
      auto kernel = tok90R2SingleK<NST, E8, SK, SWZ, Params, AP>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if (useApprox) { if (p.e8 > 0.f) launch(std::true_type{}, std::true_type{});  else launch(std::false_type{}, std::true_type{}); }
  else           { if (p.e8 > 0.f) launch(std::true_type{}, std::false_type{}); else launch(std::false_type{}, std::false_type{}); }
}

template <int R, int NST, int MB, bool QKV = false>
void runR(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  constexpr bool SINGLE = MB >= 3;
  using L = Lay<R, NST, QKV, SINGLE>;
  static_assert(L::BYTES * MB <= 232448, "tok90 shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  Params p;
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); TOK90_RAN = true;
  // (GH200 261: 8-bit diffusion -2.0 ms, 16-bit +0.75 - the e4m3 form only by default; 2: both, 0: neither)
  static const int splitRel = getenv("AF3_TOK_SPLIT") ? atoi(getenv("AF3_TOK_SPLIT")) : 1;
  p.splitRel = splitRel >= 2 || (splitRel == 1 && TOK90_E8 > 0.f);
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ;
  p.items = (int)((size_t)((QT + R - 1) / R) * heads * rows);
  const unsigned grid = SINGLE ? p.items : std::min(p.items, sms * MB);
  static const bool headOuter = !(getenv("AF3_TOK_HORDER") && !atoi(getenv("AF3_TOK_HORDER")));
  p.headOuter = headOuter && !SINGLE && rows > 1;
  auto launch = [&](auto e8Tag, auto pipeTag) {
    constexpr bool E8 = decltype(e8Tag)::value, PIPE = decltype(pipeTag)::value;
    auto go = [&](auto tail) {
      auto kernel = tok90K<R, NST, MB, E8, QKV, PIPE, decltype(tail)::value>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (sms >= 114 && n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if constexpr (R == 2 && !QKV) {
    static const bool pipeLong = !(getenv("AF3_TOK_PIPE_LONG") && !atoi(getenv("AF3_TOK_PIPE_LONG")));
    if (sms >= 114 && rows == 5 && (pipeLong || n <= 800)) {
      if (p.e8 > 0.f && n >= 321) return launch(std::true_type{}, std::true_type{});
      if (p.e8 <= 0.f && heads == 16 && n >= 385) return launch(std::false_type{}, std::true_type{});
    }
  }
  if (p.e8 > 0.f) launch(std::true_type{}, std::false_type{});
  else launch(std::false_type{}, std::false_type{});
}
// the shipped forms, by test_tok90 on a GH200 (us a call over 24 back to back, against flashGridHalf's 64-key form; one sample):
// one query tile a block and two blocks an SM - 256 tokens 6.0 / 9.1, 384 7.5 / 11.7, 512 8.8 / 13.9, 768 13.8 / 23.8,
// 1,024 17.9 / 30.1 - and from 896 tokens, or past four work items an SM, two query tiles a block (1,024: 17.0; five samples at
// 512 27.2 / 39.3, at 1,024 77.2 / 118.7). Four tiles a block were behind at every length (1,024: 26.9), one block an SM of one
// tile level to 512 and behind from 768 (20.1). relRMS from an f32 reference 5.5e-4 against 3.7e-4: the scores are f16 here.
// 4-WG Multi-Sample Shared-Bias Token Attention (AF3_TOK_2X2=1):
// Pairs samples (0,1) and (2,3) in 2 samples x 2 query tiles (sharing both bias across samples AND K/V across 2 qt: -28.6% bytes),
// and runs sample 4 in 1 sample x 4 query tiles (sharing K/V 4-way: -21.4% bytes), all head-outer in one launch with 4 consumer WGs
// + 32-thr producer (544 thr -> 120 regs/thr, 4 stages x 44 KiB + 48 KiB QG/YS reuse = 225 KiB <= 227 KiB).
template <bool PIPE = false>
struct Lay2x2 {
  static constexpr int NST = 4;
  static constexpr int STAGE = 4 * BIAS_B + 2 * KV_B;          // 44 KiB (holds either 2 bias + 2 KV = 40 KiB, or 4 bias + 1 KV = 44 KiB)
  static constexpr int QG = 4 * 2 * KV_B;                      // 48 KiB (1 slot; reused for YS = 24 KiB after barrier.cta.sync 1, 512)
  static constexpr int QGS = NST * STAGE;
  static constexpr int ONES = QGS + QG;                        // 512 B shared 1/256 ONES plane (ChatGPT #282)
  static constexpr int BARS = ONES + 512;
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024;
  static constexpr int THREADS = PIPE ? (4 * 128 + 128) : (4 * 128 + 32); // 640 thr (32/112 setmaxnreg) for PIPE, 544 thr otherwise
};
static_assert(Lay2x2<false>::BYTES <= 232448, "tok90_2x2K shared memory");
static_assert(Lay2x2<true>::BYTES <= 232448, "tok90_2x2K PIPE shared memory");

#if LF_FL90
// #206 (#192a) non-FTZ 3-op exp2 for HACC +4 tok90 (strictly behind --approx && PV_HACC && !PV_HACC_OFF, d <= +0.5):
// HFMA2.RELU(0x0040, d, 0x0675) + S1 SHF.L.U32 4 + HMUL2(0x1060). Exact f(-4)=1/16, f(0)=1, TV < 1.87% across 1400 terms.
template <bool APPROX>
FL90_DEVI uint32_t tokEx2h2(uint32_t d) {
  if constexpr (!APPROX) return ex2h2(d);
  uint32_t r, q, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(d), "r"(0x00400040u), "r"(0x06750675u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(q), "r"(0x10601060u));
  return out;
}
template <bool PV_HACC, int FIRST_M, bool APPROX = false, bool ONES = false>
FL90_DEVI void tokUpdatePeaks(const __half2& bothIn, __half2& peaks, __half2& threshold,
                              TokPvAcc<PV_HACC, ONES>& acc, float& l0, float& l1) {
  static_assert(!APPROX || PV_HACC, "tok90 #206 0x0675 requires PV_HACC +0.5 threshold");
  const bool need = (FIRST_M == 1) || __any_sync(~0u, APPROX ? __hgtu2_mask(bothIn, threshold) : __hgt2_mask(bothIn, threshold));
  if (need) {
    __half2 both = tokMax2<APPROX>(bothIn, __shfl_xor_sync(~0u, bothIn, 1));
    both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
    if constexpr (PV_HACC) {
      // Shift peaks by +4.f -> P_j = exp2(s_j - (m+4)) = 2^-4 * exp2(s_j - m) (6.6x FP16 accum headroom; 2^-4 cancels in o/l!)
      const float2 bf = __half22float2(both);
      const __half2 sh = __halves2half2(__float2half_rn(bf.x + 4.f), __float2half_rn(bf.y + 4.f));
      both = (FIRST_M == 1) ? sh : tokMax2<APPROX>(sh, peaks);
    } else {
      both = tokMax2<APPROX>(both, peaks);
    }
    const float2 nf = __half22float2(both);
    if constexpr (FIRST_M != 1) {
      const float2 of = __half22float2(peaks);
      const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
      acc.scale(c0, c1);
      l0 *= c0; l1 *= c1;
    }
    constexpr float thDelta = PV_HACC ? 0.5f : 8.f;
    threshold = __halves2half2(__float2half_rd(nf.x + thDelta), __float2half_rd(nf.y + thDelta));
    peaks = both;
  }
}
#endif

template <bool E8 = false, int LAST_W = 64, bool PEAKS = true, bool DOKK = true, bool PIPE = false, bool EREL = false, bool PV_HACC = false, int AP_MODE = 0>
__global__ void __launch_bounds__(Lay2x2<PIPE>::THREADS, 1) tok90_2x2K(const __grid_constant__ Params p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  static_assert(!APPROX || (PV_HACC && PEAKS && DOKK), "tok90_2x2K APPROX requires PV_HACC + PEAKS + DOKK");
#if LF_FL90
  using L = Lay2x2<PIPE>;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_2x2K LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int QGP = QT / 2;
  const bool has2H = p.pack && ((QT & 3) == 1);
  const int QGQ = p.pack ? (has2H ? (QT / 4) : QGN4) : QGN4;
  const int regPerH = p.pack ? (2 * QGP + QGQ) : (2 * QGN2 + QGN4);
  const int nReg = p.pack ? (p.heads * regPerH) : p.items;
  int pd = (int)blockIdx.x - p.packFirst;
  if (pd < 0) pd += (int)gridDim.x;
  const bool uses4x1 = p.pack && pd < p.heads;
  const int nst = uses4x1 ? 3 : NST;
  const uint32_t stageB = uses4x1 ? (uint32_t)(BIAS_B + 8 * KV_B) : (uint32_t)L::STAGE; // 56 KiB x 3 = 168 KiB <= 176 KiB = 4 x 44 KiB
  const uint32_t stageD = stageB >> 4;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if constexpr (ONES) {
    if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::ONES)[tid] = 0x1c001c00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 4) {
    if constexpr (PIPE) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      auto advP = [&]() {
        ++u;
        if (++ps == nst) { ps = 0; pph ^= 1u; pStOff = 0u; }
        else pStOff += stageB;
      };
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        if (item < nReg) {
          const int h = item / regPerH, loc = item - h * regPerH;
          const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
          const int qgn2 = p.pack ? QGP : QGN2;
          const bool isQuad = loc >= pairLim;
          barExpect(qFull, L::QG);
          if (!isQuad) {
            const int sp = loc / qgn2, qg0 = (loc - sp * qgn2) * 2;
            const int r0 = sp * 2, r1 = r0 + 1;
            tma3(qg + 0 * KV_B, &p.mg, qFull, h * D,          (qg0 + 0) * BQ, r0);
            tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r0);
            tma3(qg + 2 * KV_B, &p.mg, qFull, h * D,          (qg0 + 1) * BQ, r0);
            tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r0);
            tma3(qg + 4 * KV_B, &p.mg, qFull, h * D,          (qg0 + 0) * BQ, r1);
            tma3(qg + 5 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r1);
            tma3(qg + 6 * KV_B, &p.mg, qFull, h * D,          (qg0 + 1) * BQ, r1);
            tma3(qg + 7 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r1);
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 2 * BIAS_B + 4 * KV_B);
              tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qg0 + 0) * BQ, h);
              tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qg0 + 1) * BQ, h);
              tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,         r0);
              tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,         r0);
              tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,         r0);
              tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,         r0);
              tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,         r1);
              tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,         r1);
              tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,         r1);
              tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,         r1);
              advP();
            }
          } else {
            const int qg0 = (loc - pairLim) * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              tma3(qg + (2 * r + 0) * KV_B, &p.mg, qFull, h * D,          (qg0 + r) * BQ, 4);
              tma3(qg + (2 * r + 1) * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qg0 + r) * BQ, 4);
            }
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 4 * BIAS_B + 2 * KV_B);
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(st + r * BIAS_B, &p.mb, full + ps, t * BK, (qg0 + r) * BQ, h);
              tma3(st + 4 * BIAS_B,               &p.mq32, full + ps, Wd + h * D,      t * BK, 4);
              tma3(st + 4 * BIAS_B + PL32,        &p.mq,   full + ps, Wd + h * D + 32, t * BK, 4);
              tma3(st + 4 * BIAS_B + KV_B,        &p.mq32, full + ps, 2*Wd + h * D,    t * BK, 4);
              tma3(st + 4 * BIAS_B + KV_B + PL32, &p.mq,   full + ps, 2*Wd + h * D+32, t * BK, 4);
              advP();
            }
          }
        } else if (item < nReg + p.heads) {
          // Board #72/#73: 4 samples (0..3) x final query tile (QT-1), sharing 1 bias (56 KiB/stage, nst=3).
          const int h = item - nReg, qtLast = QT - 1;
          barExpect(qFull, L::QG);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            tma3(qg + (2 * r + 0) * KV_B, &p.mg, qFull, h * D,          qtLast * BQ, r);
            tma3(qg + (2 * r + 1) * KV_B, &p.mg, qFull, 3 * Wd + h * D, qtLast * BQ, r);
          }
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, BIAS_B + 8 * KV_B);
            tma3(st, &p.mb, full + ps, t * BK, qtLast * BQ, h);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              tma3(st + BIAS_B + (2 * r + 0) * KV_B,        &p.mq32, full + ps, Wd + h * D,      t * BK, r);
              tma3(st + BIAS_B + (2 * r + 0) * KV_B + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK, r);
              tma3(st + BIAS_B + (2 * r + 1) * KV_B,        &p.mq32, full + ps, 2*Wd + h * D,    t * BK, r);
              tma3(st + BIAS_B + (2 * r + 1) * KV_B + PL32, &p.mq,   full + ps, 2*Wd + h * D+32, t * BK, r);
            }
            advP();
          }
        } else {
          // Board #74: sample 4 x final query tile (QT-1) pairing adjacent heads (h0, h0+1) (40 KiB/stage, 2 live WGs).
          const int h0 = (item - nReg - p.heads) * 2, h1 = h0 + 1, qtLast = QT - 1;
          barExpect(qFull, 4 * KV_B);
          tma3(qg + 0 * KV_B, &p.mg, qFull, h0 * D,          qtLast * BQ, 4);
          tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h0 * D, qtLast * BQ, 4);
          tma3(qg + 2 * KV_B, &p.mg, qFull, h1 * D,          qtLast * BQ, 4);
          tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h1 * D, qtLast * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 2 * BIAS_B + 4 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,           qtLast * BQ, h0);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,           qtLast * BQ, h1);
            tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h0 * D,      t * BK,      4);
            tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h0 * D + 32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h0 * D,    t * BK,      4);
            tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h0 * D+32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h1 * D,      t * BK,      4);
            tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h1 * D + 32, t * BK,      4);
            tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h1 * D,    t * BK,      4);
            tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h1 * D+32, t * BK,      4);
            advP();
          }
        }
      }
    }
    return;
  }

  if constexpr (PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS) + (size_t)(wg * 4 + warp) * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == nst) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += stageB; sd += stageD; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const bool is4x1 = p.pack && item >= nReg && item < nReg + p.heads;
    const bool is2H  = p.pack && item >= nReg + p.heads;
    int h, row, qt;
    bool isQuad = false;
    if (!is4x1 && !is2H) {
      h = item / regPerH;
      const int loc = item - h * regPerH;
      const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
      const int qgn2 = p.pack ? QGP : QGN2;
      isQuad = loc >= pairLim;
      const int sp = isQuad ? 0 : (loc / qgn2);
      row = isQuad ? 4 : (sp * 2 + (wg >> 1));
      qt = isQuad ? ((loc - pairLim) * 4 + wg) : ((loc - sp * qgn2) * 2 + (wg & 1));
    } else if (is4x1) {
      h = item - nReg; row = wg; qt = QT - 1;
    } else {
      h = (item - nReg - p.heads) * 2 + (wg & 1); row = 4; qt = QT - 1;
    }
    const int q0 = qt * BQ;
    const bool active = is2H ? (wg < 2) : (q0 < n);

    barWait(qFull, k & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * 2 * KV_B);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
    uint32_t ga[6], gb[6];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = *reinterpret_cast<const uint32_t*>(Qs + BQ * D + ql * D + e);
        gb[et] = *reinterpret_cast<const uint32_t*>(Qs + BQ * D + (ql + 8) * D + e);
      }
    }
    asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");

    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        __syncwarp();
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const uint32_t bOffStage = is4x1 ? 0u : is2H ? (uint32_t)(wg * BIAS_B)
                                                 : (uint32_t)((isQuad ? wg : (wg & 1)) * BIAS_B);
    const uint32_t kOffStage = is4x1 ? (uint32_t)(BIAS_B + wg * 2 * KV_B)
                             : is2H  ? (uint32_t)(2 * BIAS_B + wg * 2 * KV_B)
                                     : (uint32_t)(isQuad ? (4 * BIAS_B) : (2 * BIAS_B + (wg >> 1) * 2 * KV_B));
    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base = k0Base + KV_B;
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint32_t vd64_0 = (uint32_t)desc64(v0Base);
    const uint32_t v32_0 = v0Base + PL32;
    const uint32_t onesAddr = su(smem) + (uint32_t)L::ONES;
    const uint32_t vd32_0 = ONES ? ((v32_0 >> 4) | (((onesAddr - v32_0) >> 4) << 16)) : (uint32_t)desc32(v32_0);
    constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
    constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
    TokPvAcc<PV_HACC, ONES> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0u, ovfBad = 0u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      if constexpr (S192) {
        const uint32_t v64Lo = vd64_0 + sD;
        const uint32_t v32Lo = ONES ? (vd32_0 + sD - (sD << 16)) : (vd32_0 + sD);
        tokSoftmaxPV192s<keys, FIRST_M, ONES>(S, acc, peaks, threshold, bFold, ovfBad, l0, l1, v64Lo, v32Lo, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
      if constexpr (PEAKS) {
        __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
        tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
      } else {
        bool fullStep = true;
        if constexpr (FIRST_M == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if constexpr (FIRST_M == 1) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
            acc.scale(c0, c1);
            l0 *= c0; l1 *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0h = PEAKS ? __low2half2(peaks) : hn0, p1h = PEAKS ? __high2half2(peaks) : hn1;
      const uint32_t v64Lo = vd64_0 + sD, v32Lo = vd32_0 + sD;
      __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
        z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
        z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
        z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        acc.mma(z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)), D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD;
        advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          if constexpr (EREL) {
            wgWait1();
            fenceR(S); acc.fence();
            if (lane == 0) barArrive(relBar);
            wgWait0();
            fenceR(next);
          } else {
            wgWait0();
            fenceR(S); fenceR(next);
          }
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0();
          fenceR(S);
        }
        if constexpr (!EREL || N2 == 0) {
          acc.fence();
          if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0();
      fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t)
        stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1);
      stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0);
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
        constexpr int keys = decltype(keysTag)::value;
        uint64_t* const relBar = empty + cs;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0();
        fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0();
        fenceR(S); acc.fence();
        if (lane == 0) barArrive(relBar);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
    const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
    const float inv0 = invNum / l0, inv1 = invNum / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// 5-WG Multi-Sample Shared-Bias Token Attention (ChatGPT Board #75, AF3_TOK_5WG):
// Covers 5 samples x 2 consecutive query tiles in TWO CTAs (5 active WGs/CTA: 2x2 + 1 sample-4 query, 52 KiB/stage x 3 + 60 KiB QG = 216 KiB).
// Drops L=1000 320 -> 256 items (3 -> 2 waves on 132 SMs) and L=1400 448 -> 352 (4 -> 3 waves).
// Leaves gates in SMEM during attention loop (-12 live regs/thr) and reuses each WG's dead Q slot as 6 KiB Y scratch (40/88 setmaxnreg, 768 thr).
struct Lay5Wg {
  static constexpr int NST = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int K_OFF = 2 * BIAS_B;                     // 16 KiB
  static constexpr int V_OFF = K_OFF + 3 * PLANE128;           // 40 KiB
  static constexpr int STAGE = V_OFF + 3 * PLANE128;           // 64 KiB (65,536 B, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay5Wg STAGE 1024-aligned");
  static constexpr int QONLY = 5 * KV_B;                       // 30 KiB (30,720 B): 5 WGs x Q only
  static constexpr int QGS = NST * STAGE;                      // 192 KiB (196,608 B)
  static constexpr int BARS = QGS + QONLY;                     // 227,328 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024; // 228,440 B <= 232,448 B
  static constexpr int THREADS = 5 * 128 + 128;                // 768 thr (6 WGs -> 80 regs/thr -> 40/88 setmaxnreg)
};
static_assert(Lay5Wg::BYTES <= 232448, "tok90_5wgK shared memory");

template <bool E8, int LAST_W, bool PV_HACC = false, int AP_MODE = 0, bool PIPE = false>
__global__ void __launch_bounds__(Lay5Wg::THREADS, 1) tok90_5wgK(const __grid_constant__ Params p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  static_assert(!APPROX || PV_HACC, "tok90_5wgK APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay5Wg;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if constexpr (ONES) {
    for (int idx = tid; idx < NST * 3 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int st = sp / 3, ls = sp - st * 3, pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + st * L::STAGE + L::V_OFF + ls * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 20); }
    barInit(qFull, 1); barInit(qEmpty, 20); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / QT, loc = item - h * QT;
        const int qBase = (loc & ~1), hi = (loc & 1);
        const int r0 = hi * 2, r1 = r0 + 1;
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, L::QONLY);
        tma3(qg + 0 * KV_B, &p.mg, qFull, h * D, (qBase + 0) * BQ, r0);
        tma3(qg + 1 * KV_B, &p.mg, qFull, h * D, (qBase + 1) * BQ, r0);
        tma3(qg + 2 * KV_B, &p.mg, qFull, h * D, (qBase + 0) * BQ, r1);
        tma3(qg + 3 * KV_B, &p.mg, qFull, h * D, (qBase + 1) * BQ, r1);
        tma3(qg + 4 * KV_B, &p.mg, qFull, h * D, (qBase + hi) * BQ, 4);
        for (int t = 0; t < tiles; ++t) {
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t st = su(smem) + pStOff;
          barExpect(full + ps, 2 * BIAS_B + 6 * KV_B);
          tma3(st + 0 * BIAS_B,                 &p.mb,   full + ps, t * BK,       (qBase + 0) * BQ, h);
          tma3(st + 1 * BIAS_B,                 &p.mb,   full + ps, t * BK,       (qBase + 1) * BQ, h);
          tma3(st + L::K_OFF + 0 * L::PLANE128, &p.mq32, full + ps, Wd + h * D,   t * BK, r0);
          tma3(st + L::K_OFF + 1 * L::PLANE128, &p.mq32, full + ps, Wd + h * D,   t * BK, r1);
          tma3(st + L::K_OFF + 2 * L::PLANE128, &p.mq32, full + ps, Wd + h * D,   t * BK, 4);
          tma3(st + L::V_OFF + 0 * L::PLANE128, &p.mq32, full + ps, 2*Wd + h * D, t * BK, r0);
          tma3(st + L::V_OFF + 1 * L::PLANE128, &p.mq32, full + ps, 2*Wd + h * D, t * BK, r1);
          tma3(st + L::V_OFF + 2 * L::PLANE128, &p.mq32, full + ps, 2*Wd + h * D, t * BK, 4);
          ++u;
          if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
          else pStOff += (uint32_t)L::STAGE;
        }
        // GTMA into [0, 30 KiB) of next dead stage (V at 40..64 KiB untouched!), protected by qEmpty!
        barWait(empty + ps, pph ^ 1u);
        const uint32_t gst = su(smem) + pStOff;
        barExpect(gFull, 5 * KV_B);
        tma3(gst + 0 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + 0) * BQ, r0);
        tma3(gst + 1 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + 1) * BQ, r0);
        tma3(gst + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + 0) * BQ, r1);
        tma3(gst + 3 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + 1) * BQ, r1);
        tma3(gst + 4 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + hi) * BQ, 4);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t smBase5 = __shfl_sync(~0u, su(smem), 0);
  const uint32_t k0Base = smBase5 + (uint32_t)(L::K_OFF + (wg >> 1) * L::PLANE128);
  const uint32_t v0Base = smBase5 + (uint32_t)(L::V_OFF + (wg >> 1) * L::PLANE128);
  const uint32_t kd128_0 = (uint32_t)((k0Base >> 4) & 0x3fffu);
  const uint32_t vd128_0 = (uint32_t)((v0Base >> 4) & 0x3fffu);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * KV_B);
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / QT, loc = item - h * QT;
    const int qBase = (loc & ~1), hi = (loc & 1);
    const int row = (wg < 4) ? (hi * 2 + (wg >> 1)) : 4;
    const int qt = qBase + ((wg < 4) ? (wg & 1) : hi);
    const int q0 = qt * BQ;
    const uint32_t bOffStage = (uint32_t)(((wg < 4) ? (wg & 1) : hi) * BIAS_B);

    barWait(qFull, k & 1);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    __syncwarp();

    TokPvAcc<PV_HACC, ONES> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0u, ovfBad = 0u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint64_t dk0 = D128_HI | (uint64_t)(kd128_0 + sD);
      const uint64_t dk1 = dk0 + 2ull, dk2 = dk0 + 4ull;
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      const uint32_t v128Lo = vd128_0 + sD;
      if constexpr (S192) {
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float2 sf = __half22float2(both);
          const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
          const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
          const float2 uf = __half22float2(uNew);
          const int i0 = q0 + ql, i1 = i0 + 8;
          if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
            if (i0 < n) { ovfBad |= 0x00008000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
            if (i1 < n) { ovfBad |= 0x80000000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          const __half2 kLow = __float2half2_rn(-8192.f);
          if constexpr (!FIRST_M) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
          peaks = uNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          uint32_t* z = S + 4 * kk;
          z[0] = fl90::ex2h2Fold192s(z[0], b0);
          z[1] = fl90::ex2h2Fold192s(z[1], b1);
          z[2] = fl90::ex2h2Fold192s(z[2], b0);
          z[3] = fl90::ex2h2Fold192s(z[3], b1);
          asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
          wgFence();
          const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
          if constexpr (ONES) {
            asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                         : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                           "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                           "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                           "+r"(acc.ol[0]), "+r"(acc.ol[1])
                         : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
          }
        }
        wgCommit();
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
      __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
        z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
        z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
        z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (PV_HACC) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        } else {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
                       "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
                       : "+f"(acc.o0[0]), "+f"(acc.o0[1]), "+f"(acc.o0[2]), "+f"(acc.o0[3]),
                         "+f"(acc.o0[4]), "+f"(acc.o0[5]), "+f"(acc.o0[6]), "+f"(acc.o0[7]),
                         "+f"(acc.o0[8]), "+f"(acc.o0[9]), "+f"(acc.o0[10]), "+f"(acc.o0[11]),
                         "+f"(acc.o0[12]), "+f"(acc.o0[13]), "+f"(acc.o0[14]), "+f"(acc.o0[15]),
                         "+f"(acc.o1[0]), "+f"(acc.o1[1]), "+f"(acc.o1[2]), "+f"(acc.o1[3]),
                         "+f"(acc.o1[4]), "+f"(acc.o1[5]), "+f"(acc.o1[6]), "+f"(acc.o1[7])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD; advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          wgWait1(); fenceR(S); acc.fence();
          if (lane == 0) barArrive(relBar);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0(); fenceR(S); acc.fence();
          if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0(); fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t) stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1);
      stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0);
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
        constexpr int keys = decltype(keysTag)::value;
        uint64_t* const relBar = empty + cs;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0();
        fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0();
        fenceR(S); acc.fence();
        if (lane == 0) barArrive(relBar);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    acc.checkOvf(ovfBad, q0 + ql, q0 + ql + 8, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, q0 + ql, q0 + ql + 8, n);
    const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
    const float inv0 = invNum / l0, inv1 = invNum / l1;
    barWait(gFull, k & 1);
    const half* Gs = reinterpret_cast<const half*>(smem + cStOff + (uint32_t)wg * KV_B);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// 6-WG Multi-Sample Shared-Bias Token Attention with SS-WGMMA Q-in-SMEM (ChatGPT #177, AF3_TOK_6WG):
// 7 WGs (896 thr -> 7 x 72 = 504 reg pool -> 24 producer + 6 x 80 consumers).
// Moves scaled Q into SMEM (SWIZZLE_64B + SWIZZLE_32B, SS-WGMMA for QK) and reads G via __ldg in epilogue,
// fitting full bit-exact FP32 PV accumulators in 80 regs with STACK:0 and 0 C75xx.
// Covers 6 query tiles in 5 CTAs (2x 2x3 + 3x 3x2, 0 dead), final 7 in 6 CTAs (1 dead), final 4 in 4 CTAs (4 dead).
// Drops N=1200 (QT=19) 384 -> 256 CTAs (3 -> 2 waves on 132 SMs, -19.3% staged bytes), plus -15..-31% CTAs & staged bytes at 600/800/1000/1400.
struct Lay6Wg {
  static constexpr int NST = 3;
  static constexpr int V_OFF = 36 * 1024;                      // 36 KiB front for Bias + K (3B+2K=36 or 2B+3K=34)
  static constexpr int PLANE128 = 8192;                        // 64 rows x 128 B SW128
  static constexpr int STAGE = V_OFF + 3 * PLANE128;           // 60 KiB (61,440 B, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay6Wg STAGE 1024-aligned");
  static constexpr int QONLY = 6 * KV_B;                       // 36 KiB (36,864 B): 6 WGs x 6 KiB swizzled Q (reused as Ys)
  static constexpr int QGS = NST * STAGE;                      // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                     // 221,184 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024; // 222,280 B <= 232,448 B
  static constexpr int THREADS = 6 * 128 + 128;                // 896 thr (24 prod + 6x80 cons)
};
static_assert(Lay6Wg::BYTES <= 232448, "tok90_6wgK shared memory");

struct Cfg6 { uint8_t is2x3, s0, s1, s2, q0, q1, q2, deadWg; };
#if LF_FL90
FL90_DEVI void decodeCfg6(int loc, int c6, int rem, Cfg6& c, int& qBase) {
  if (loc < c6) {
    const int blk = loc / 5, k = loc - blk * 5;
    qBase = blk * 6;
    if (k < 2) { const uint8_t q = (uint8_t)(k * 3); c = {1, 0,1,0, q,(uint8_t)(q+1),(uint8_t)(q+2), 6}; }
    else       { const uint8_t q = (uint8_t)((k - 2) * 2); c = {0, 2,3,4, q,(uint8_t)(q+1),0, 6}; }
  } else if (rem == 1) {
    const int k = loc - c6; qBase = (c6 / 5) * 6;
    const uint8_t p = (uint8_t)(k >> 1);
    if ((k & 1) == 0) {
      if (p == 0)      c = {1, 0,1,0, 0,1,6, 6};
      else if (p == 1) c = {1, 2,3,0, 2,3,6, 6};
      else             c = {1, 4,0,0, 4,5,6, 5};
    } else {
      if (p == 0)      c = {0, 2,3,4, 0,1,0, 6};
      else if (p == 1) c = {0, 0,1,4, 2,3,0, 6};
      else             c = {0, 1,2,3, 4,5,0, 6};
    }
  } else {
    const int k = loc - c6; qBase = (c6 / 5) * 6;
    const uint8_t q = (uint8_t)((k >> 1) * 2);
    if ((k & 1) == 0) c = {1, 0,1,0, q,(uint8_t)(q+1),4, 6};
    else              c = {0, 2,3,4, q,(uint8_t)(q+1),0, 6};
  }
}
#endif

template <bool E8, int LAST_W, bool PV_HACC = false, bool PIPE = false, int AP_MODE = 0, bool GTMA = true>
__global__ void __launch_bounds__(Lay6Wg::THREADS, 1) tok90_6wgK(const __grid_constant__ SixWgParams p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  static_assert(!APPROX || PV_HACC, "tok90_6wgK APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay6Wg;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if constexpr (ONES) {
    for (int idx = tid; idx < NST * 3 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int st = sp / 3, ls = sp - st * 3, pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + st * L::STAGE + L::V_OFF + ls * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 24); }
    barInit(qFull, 1); barInit(qEmpty, 24);
    if constexpr (GTMA) barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / p.perH, loc = item - h * p.perH;
        Cfg6 c; int qBase;
        decodeCfg6(loc, p.c6, p.rem, c, qBase);
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, L::QONLY);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
          tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
        };
        auto ldG = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, s);
        };
        if (c.is2x3) {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1, q2 = qBase + c.q2;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0); ldQ(qg + 2 * KV_B, q2, c.s0);
          ldQ(qg + 3 * KV_B, q0, c.s1); ldQ(qg + 4 * KV_B, q1, c.s1); ldQ(qg + 5 * KV_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 3 * BIAS_B + 4 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            tma3(st + 2 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q2 * BQ, h);
            tma3(st + 3 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
            tma3(st + 3 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s0);
            tma3(st + 3 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
            tma3(st + 3 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s1);
            tma3(st + L::V_OFF + 0 * L::PLANE128,    &p.mg,   full + ps, 2*Wd + h * D,    t * BK,  c.s0);
            tma3(st + L::V_OFF + 1 * L::PLANE128,    &p.mg,   full + ps, 2*Wd + h * D,    t * BK,  c.s1);
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
          if constexpr (GTMA) {
            barWait(empty + ps, pph ^ 1u);
            const uint32_t gst = su(smem) + pStOff;
            barExpect(gFull, 6 * KV_B);
            ldG(gst + 0 * L::PLANE128, q0, c.s0); ldG(gst + 1 * L::PLANE128, q1, c.s0); ldG(gst + 2 * L::PLANE128, q2, c.s0);
            ldG(gst + 3 * L::PLANE128, q0, c.s1); ldG(gst + 4 * L::PLANE128, q1, c.s1); ldG(gst + 5 * L::PLANE128, q2, c.s1);
          }
        } else {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0);
          ldQ(qg + 2 * KV_B, q0, c.s1); ldQ(qg + 3 * KV_B, q1, c.s1);
          ldQ(qg + 4 * KV_B, q0, c.s2); ldQ(qg + 5 * KV_B, q1, c.s2);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 2 * BIAS_B + 6 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
            tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s0);
            tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
            tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s1);
            tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s2);
            tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s2);
            tma3(st + L::V_OFF + 0 * L::PLANE128,    &p.mg,   full + ps, 2*Wd + h * D,    t * BK,  c.s0);
            tma3(st + L::V_OFF + 1 * L::PLANE128,    &p.mg,   full + ps, 2*Wd + h * D,    t * BK,  c.s1);
            tma3(st + L::V_OFF + 2 * L::PLANE128,    &p.mg,   full + ps, 2*Wd + h * D,    t * BK,  c.s2);
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
          if constexpr (GTMA) {
            barWait(empty + ps, pph ^ 1u);
            const uint32_t gst = su(smem) + pStOff;
            barExpect(gFull, 6 * KV_B);
            ldG(gst + 0 * L::PLANE128, q0, c.s0); ldG(gst + 1 * L::PLANE128, q1, c.s0);
            ldG(gst + 2 * L::PLANE128, q0, c.s1); ldG(gst + 3 * L::PLANE128, q1, c.s1);
            ldG(gst + 4 * L::PLANE128, q0, c.s2); ldG(gst + 5 * L::PLANE128, q1, c.s2);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) __attribute__((always_inline)) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / p.perH, loc = item - h * p.perH;
    Cfg6 c; int qBase;
    decodeCfg6(loc, p.c6, p.rem, c, qBase);
    const int row = c.is2x3 ? ((wg < 3) ? c.s0 : c.s1) : ((wg < 2) ? c.s0 : ((wg < 4) ? c.s1 : c.s2));
    const int qt  = qBase + (c.is2x3 ? ((wg % 3 == 0) ? c.q0 : ((wg % 3 == 1) ? c.q1 : c.q2)) : ((wg & 1) ? c.q1 : c.q0));
    const int q0  = qt * BQ;
    const bool active = (wg != c.deadWg) && (qt < QT);
    const uint32_t bOffStage = (uint32_t)((c.is2x3 ? (wg % 3) : (wg & 1)) * BIAS_B);
    const uint32_t vSlot = (uint32_t)(c.is2x3 ? (wg >= 3 ? 1 : 0) : (wg >> 1));
    const uint32_t kOffStage = (uint32_t)(c.is2x3 ? (3 * BIAS_B + vSlot * KV_B) : (2 * BIAS_B + vSlot * KV_B));

    barWait(qFull, k & 1);
    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        __syncwarp();
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const int ql = warp * 16 + g;
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = ql + rr * 8;
      const int col = (tig ^ ((r >> 1) & 3)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
    }
    {
      const int r = warp * 16 + (lane >> 1), ch = lane & 1;
      const int col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    const uint32_t smBase6 = __shfl_sync(~0u, su(smem), 0);
    const uint32_t k0Base = smBase6 + kOffStage;
    const uint32_t v0Base = smBase6 + (uint32_t)(L::V_OFF + vSlot * L::PLANE128);
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint32_t vd128_0 = (uint32_t)((v0Base >> 4) & 0x3fffu);
    constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
    TokPvAcc<PV_HACC, ONES> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0u, ovfBad = 0u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
      } else if constexpr (keys == 48) {
        mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
      } else {
        mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      const uint32_t v128Lo = vd128_0 + sD;
      if constexpr (S192) {
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float2 sf = __half22float2(both);
          const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
          const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
          const float2 uf = __half22float2(uNew);
          const int i0 = q0 + ql, i1 = i0 + 8;
          if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
            if (i0 < n) { ovfBad |= 0x00008000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
            if (i1 < n) { ovfBad |= 0x80000000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          const __half2 kLow = __float2half2_rn(-8192.f);
          if constexpr (!FIRST_M) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
          peaks = uNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
        const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
        acc.fence();
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          uint32_t* z = S + 4 * kk;
          z[0] = fl90::ex2h2Fold192s(z[0], b0);
          z[1] = fl90::ex2h2Fold192s(z[1], b1);
          z[2] = fl90::ex2h2Fold192s(z[2], b0);
          z[3] = fl90::ex2h2Fold192s(z[3], b1);
          asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
          wgFence();
          const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
          if constexpr (ONES) {
            asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                         : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                           "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                           "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                           "+r"(acc.ol[0]), "+r"(acc.ol[1])
                         : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
          }
        }
        wgCommit();
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
      __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
        z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
        z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
        z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (PV_HACC) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        } else {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
                       "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
                       : "+f"(acc.o0[0]), "+f"(acc.o0[1]), "+f"(acc.o0[2]), "+f"(acc.o0[3]),
                         "+f"(acc.o0[4]), "+f"(acc.o0[5]), "+f"(acc.o0[6]), "+f"(acc.o0[7]),
                         "+f"(acc.o0[8]), "+f"(acc.o0[9]), "+f"(acc.o0[10]), "+f"(acc.o0[11]),
                         "+f"(acc.o0[12]), "+f"(acc.o0[13]), "+f"(acc.o0[14]), "+f"(acc.o0[15]),
                         "+f"(acc.o1[0]), "+f"(acc.o1[1]), "+f"(acc.o1[2]), "+f"(acc.o1[3]),
                         "+f"(acc.o1[4]), "+f"(acc.o1[5]), "+f"(acc.o1[6]), "+f"(acc.o1[7])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };
    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD; advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          wgWait1(); fenceR(S); acc.fence();
          if (lane == 0) barArrive(relBar);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0(); fenceR(S); acc.fence();
          if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0(); fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t) stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1);
      stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0);
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int keys = decltype(keysTag)::value;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0(); fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0(); fenceR(S); acc.fence();
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    acc.checkOvf(ovfBad, q0 + ql, q0 + ql + 8, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, q0 + ql, q0 + ql + 8, n);
    const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
    const float inv0 = invNum / l0, inv1 = invNum / l1;
    const half* Gs = nullptr;
    const half *gRow0 = nullptr, *gRow1 = nullptr;
    if constexpr (GTMA) {
      barWait(gFull, k & 1);
      Gs = reinterpret_cast<const half*>(smem + cStOff + (uint32_t)wg * L::PLANE128);
    } else {
      const size_t pitch = (size_t)4 * Wd;
      const int i0 = q0 + ql, i1 = q0 + ql + 8;
      gRow0 = p.qkvg + ((size_t)row * n + (i0 < n ? i0 : n - 1)) * pitch + 3 * Wd + h * D;
      gRow1 = p.qkvg + ((size_t)row * n + (i1 < n ? i1 : n - 1)) * pitch + 3 * Wd + h * D;
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const int eSw = ((et ^ (ql & 7)) << 3) + tig * 2;
      const float2 a = __half22float2(GTMA ? *reinterpret_cast<const half2*>(Gs + ql * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow0 + e)));
      const float2 b = __half22float2(GTMA ? *reinterpret_cast<const half2*>(Gs + (ql + 8) * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow1 + e)));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// 7-WG Producerless 72-Reg SS-WGMMA Token Attention for N in [577, 640] (QT=10, ChatGPT #182a, AF3_TOK_7WG_600):
// 7 WGs x 72 regs = 504 <= 512 (no setmaxnreg, no dedicated producer WG). Distributed TMA across WGs with 2-stage
// lookahead (NST=3, 56 KiB/stage, 211 KiB SMEM). Non-persistent 128-CTA launch = 1 WAVE on >=128 SMs vs C99's 208 CTAs (2 waves).
struct WgRole7 { uint8_t active, row, qt, bIdx, sIdx, tmaKind, tmaSlot, tmaCoord; };
#if LF_FL90
FL90_DEVI void decodeRole600(int loc, int wg, WgRole7& rl, int& nBias) {
  if (loc == 0) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 4), q = (uint8_t)(wg < 4 ? wg : wg - 4);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    rl = {1, r, q, q, r, tk, ts, ts};
  } else if (loc == 1) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 3), q = (uint8_t)(wg < 3 ? wg + 4 : wg);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? wg + 3 : (tk == 2 ? wg - 4 : 0));
    rl = {1, r, q, (uint8_t)(q - 3), r, tk, ts, tc};
  } else if (loc == 2) {
    nBias = 3;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t r = (uint8_t)(wg >= 3), b = (uint8_t)(wg < 3 ? wg : wg - 3);
    const uint8_t tk = (uint8_t)(wg < 3 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? b : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? 7 + wg : (tk == 2 ? wg - 3 : 0));
    rl = {1, r, (uint8_t)(7 + b), b, r, tk, ts, tc};
  } else {
    nBias = 2;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t p2 = (uint8_t)((loc - 3) * 2), s = (uint8_t)(wg >> 1), b = (uint8_t)(wg & 1);
    const uint8_t tk = (uint8_t)(wg < 2 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk == 1 ? wg : (tk == 2 ? wg - 2 : 0));
    const uint8_t tc = (uint8_t)(tk == 1 ? p2 + wg : (tk == 2 ? wg : 0));
    rl = {1, (uint8_t)(2 + s), (uint8_t)(p2 + b), b, s, tk, ts, tc};
  }
}
#endif

struct Lay7Wg {
  static constexpr int NST = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int STAGE = 60 * 1024;                        // 61,440 B (60 KiB, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay7Wg STAGE 1024-aligned");
  static constexpr int QONLY = 7 * KV_B;                         // 42 KiB (43,008 B)
  static constexpr int QGS = NST * STAGE;                        // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                       // 227,328 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 228,408 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (7 WGs x 72 regs = 504)
};
static_assert(Lay7Wg::BYTES <= 232448, "tok90_7wg600K shared memory");

template <bool E8, int LAST_W, bool PV_HACC = false, int AP_MODE = 0, bool GTMA = true>
__global__ void __launch_bounds__(Lay7Wg::THREADS, 1) tok90_7wg600K(const __grid_constant__ R2TailParams p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  static_assert(!APPROX || PV_HACC, "tok90_7wg600K APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay7Wg;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_7wg600K LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n, tiles = 10, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  const int h = item >> 3, loc = item & 7;
  WgRole7 rl; int nBias;
  decodeRole600(loc, wg, rl, nBias);
  const uint32_t kvBaseOff = (uint32_t)(nBias * BIAS_B);
  const bool wgLead = ((tid & 127) == 0);
  const int actWgs = (loc < 2) ? 7 : 6; // ChatGPT #218: loc 2..7 have wg6 inactive (tmaKind==0); exit immediately after PDL

  const int nS7 = (loc < 3) ? 2 : 3;
  const uint32_t vBaseOff = (uint32_t)(L::STAGE - nS7 * L::PLANE128); // 44 KiB (loc 0..2) or 36 KiB (loc 3..7)
  if constexpr (ONES) {
    for (int idx = tid; idx < NST * nS7 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int st = sp / nS7, ls = sp - st * nS7, pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + st * L::STAGE + vBaseOff + ls * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
    barInit(qFull, actWgs);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (!rl.active) return;

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    if (rl.tmaKind == 1) {
      barExpect(full + s, BIAS_B);
      tma3(st + rl.tmaSlot * BIAS_B, &p.mb, full + s, t * BK, rl.tmaCoord * BQ, h);
    } else if (rl.tmaKind == 2) {
      barExpect(full + s, 2 * KV_B);
      const uint32_t kDst = st + kvBaseOff + rl.tmaSlot * KV_B;
      tma3(kDst,        &p.mq32, full + s, Wd + h * D,      t * BK, rl.tmaCoord);
      tma3(kDst + PL32, &p.mq,   full + s, Wd + h * D + 32, t * BK, rl.tmaCoord);
      tma3(st + vBaseOff + rl.tmaSlot * L::PLANE128, &p.mg, full + s, 2 * Wd + h * D, t * BK, rl.tmaCoord);
    } else {
      barArrive(full + s);
    }
  };

  if (wgLead) {
    const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
    barExpect(qFull, KV_B);
    tma3(qDst,        &p.mq32, qFull, h * D,      rl.qt * BQ, rl.row);
    tma3(qDst + PL32, &p.mq,   qFull, h * D + 32, rl.qt * BQ, rl.row);
  }
  issueStage(0, 0);
  issueStage(1, 1);

  barWait(qFull, 0);

  const float qs = p.scale * LOG2E;
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
  }
  {
    const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  const uint32_t bOffStage = (uint32_t)rl.bIdx * BIAS_B;
  const uint32_t smBase7 = __shfl_sync(~0u, su(smem), 0);
  const uint32_t k0Base = smBase7 + kvBaseOff + (uint32_t)rl.sIdx * KV_B;
  const uint32_t v0Base = smBase7 + vBaseOff + (uint32_t)rl.sIdx * L::PLANE128;
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base);
  const uint32_t kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd128_0 = (uint32_t)((v0Base >> 4) & 0x3fffu);
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);

  TokPvAcc<PV_HACC, ONES> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u, ovfBad = 0u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;

  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    uint32_t S[keys / 4];
    barWait(full + cs, cph);
    const uint32_t bS = su(smem) + cStOff + bOffStage;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = keys / 8 - 2;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint32_t k64Lo = kd64_0 + cSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
    if constexpr (keys == 16) {
      mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
    } else if constexpr (keys == 32) {
      mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
    } else if constexpr (keys == 48) {
      mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
    } else {
      mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
    }
    wgCommit();
    if (t + 2 < tiles) {
      int ns = cs + 2; if (ns >= NST) ns -= NST;
      if (t >= 1) barWait(empty + ns, ((t + 2) / NST - 1) & 1);
      issueStage(ns, t + 2);  // #627b: behind the QK wait
    }
    wgWait0(); fenceR(S);
    const uint32_t v128Lo = vd128_0 + cSD;
    if constexpr (S192) {
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float2 sf = __half22float2(both);
        const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
        const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
        const float2 uf = __half22float2(uNew);
        const int i0 = rl.qt * BQ + ql, i1 = i0 + 8;
        if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
          if (i0 < n) { ovfBad |= 0x00008000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
          else atomicOr(&TOK_S192_OVF_MASK, 8u);
        }
        if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
          if (i1 < n) { ovfBad |= 0x80000000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
          else atomicOr(&TOK_S192_OVF_MASK, 8u);
        }
        const __half2 kLow = __float2half2_rn(-8192.f);
        if constexpr (!FIRST_M) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          acc.scaleH(__low2half2(sch), __high2half2(sch));
        }
        threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
        peaks = uNew;
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = fl90::ex2h2Fold192s(z[0], b0);
        z[1] = fl90::ex2h2Fold192s(z[1], b1);
        z[2] = fl90::ex2h2Fold192s(z[2], b0);
        z[3] = fl90::ex2h2Fold192s(z[3], b1);
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (ONES) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                         "+r"(acc.ol[0]), "+r"(acc.ol[1])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
    } else {
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
      __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
        z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
        z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
        z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (PV_HACC) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        } else {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
                       "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
                       : "+f"(acc.o0[0]), "+f"(acc.o0[1]), "+f"(acc.o0[2]), "+f"(acc.o0[3]),
                         "+f"(acc.o0[4]), "+f"(acc.o0[5]), "+f"(acc.o0[6]), "+f"(acc.o0[7]),
                         "+f"(acc.o0[8]), "+f"(acc.o0[9]), "+f"(acc.o0[10]), "+f"(acc.o0[11]),
                         "+f"(acc.o0[12]), "+f"(acc.o0[13]), "+f"(acc.o0[14]), "+f"(acc.o0[15]),
                         "+f"(acc.o1[0]), "+f"(acc.o1[1]), "+f"(acc.o1[2]), "+f"(acc.o1[3]),
                         "+f"(acc.o1[4]), "+f"(acc.o1[5]), "+f"(acc.o1[6]), "+f"(acc.o1[7])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb0.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
    wgWait0(); fenceR(S); acc.fence();
    if (lane == 0) barArrive(empty + cs);
    if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
  };
  doStep(0, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
  if constexpr (GTMA) {
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t)
      doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    // ChatGPT #262: peel t=8; stage 1 finished t=7 (empty[1] phase 0) and is unused by t=8 (stage 2) and t=9 (stage 0).
    // Every active WG leader prefetches its own 6 KiB gate tile (7*6=42 KiB <= 56 KiB STAGE) into stage 1 via full[1] phase 1.
    if (wgLead) {
      barWait(empty + 1, 0);
      barExpect(full + 1, KV_B);
      tma3(su(smem) + L::STAGE + (uint32_t)wg * L::PLANE128, &p.mg, full + 1, 3 * Wd + h * D, rl.qt * BQ, rl.row);
    }
    doStep(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  } else {
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t)
      doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  }
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  const int q0 = rl.qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  acc.checkOvf(ovfBad, i0, i1, n);
  if constexpr (ONES) {
    acc.loadL(l0, l1);
  } else {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n);
  const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
  const float inv0 = invNum / l0, inv1 = invNum / l1;
  const half* Gs = nullptr;
  const half *gRow0 = nullptr, *gRow1 = nullptr;
  if constexpr (GTMA) {
    barWait(full + 1, 1);
    Gs = reinterpret_cast<const half*>(smem + L::STAGE + (uint32_t)wg * L::PLANE128);
  } else {
    const size_t pitch = (size_t)4 * Wd;
    gRow0 = p.qkvg + ((size_t)rl.row * n + (i0 < n ? i0 : n - 1)) * pitch + 3 * Wd + h * D;
    gRow1 = p.qkvg + ((size_t)rl.row * n + (i1 < n ? i1 : n - 1)) * pitch + 3 * Wd + h * D;
  }
  half* Ys = qp32 + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  { auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const int eSw = ((et ^ (ql & 7)) << 3) + tig * 2;
      const float2 a = __half22float2(GTMA ? *reinterpret_cast<const half2*>(Gs + ql * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow0 + e)));
      const float2 b = __half22float2(GTMA ? *reinterpret_cast<const half2*>(Gs + (ql + 8) * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow1 + e)));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
  }; if constexpr (S192) { if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const int eSw = ((et ^ (ql & 7)) << 3) + tig * 2;
      const __half2 gA = GTMA ? *reinterpret_cast<const half2*>(Gs + ql * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow0 + e));
      const __half2 gB = GTMA ? *reinterpret_cast<const half2*>(Gs + (ql + 8) * 64 + eSw) : __ldg(reinterpret_cast<const half2*>(gRow1 + e));
      const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
      const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
      const __half2 yA = __hmul2(__hmul2(opA, inv0h), tokSigH2(gA)), yB = __hmul2(__hmul2(opB, inv1h), tokSigH2(gB));
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
    }
  } else epiF32(); } else epiF32(); }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
#endif
}

// 132-CTA (sms-aware across 132/128/114) Warp-Specialized SS-WGMMA Token Attention for N in [577, 640] (QT=10, AF3_TOK_600_WS):
// 896 threads: wg6 2-warp decoupled Q/KV/G + Bias TMA producer @ setmaxnreg.dec 24 + 6 consumer WGs @ setmaxnreg.inc 80 (64,512 == 896x72 CTA pool).
// 1-box {48, 64, 1} SWIZZLE_128B TMA for Q, K, V, and G (2 tensor maps total), split Bias/K/V rings, hoisted Bias + deferred V overlap, bit-exact vs tok90_7wg600K.
struct Lay6Wg600 {
  static constexpr int PLANE128 = 8192;
  static constexpr int B_STAGE  = 4 * BIAS_B;                     // 32,768 B (up to 4 bias tiles/step; dead [0..56 KiB) holds 7 G planes)
  static constexpr int K_STAGE  = 3 * PLANE128;                   // 24,576 B (up to 3 SW128 K planes/step)
  static constexpr int V_STAGE  = 3 * PLANE128;                   // 24,576 B (up to 3 SW128 V planes/step, chunk-6 ONES permanent)
  static constexpr int B_OFF    = 0;                              // 0 B
  static constexpr int K_OFF    = 2 * B_STAGE;                    // 65,536 B
  static constexpr int V_OFF    = K_OFF + 2 * K_STAGE;            // 114,688 B
  static constexpr int Q_OFF    = V_OFF + 2 * V_STAGE;            // 163,840 B
  static constexpr int QONLY    = 7 * PLANE128;                   // 57,344 B (6 primary WG Q planes + wg0 secondary Q plane)
  static constexpr int BARS     = Q_OFF + QONLY;                  // 221,184 B
  static constexpr int BYTES    = BARS + 16 * 8;                  // 221,312 B <= 232,448 B (1024-aligned extern __shared__)
  static constexpr int THREADS  = 7 * 128;                        // 896 thr (128 * 24 + 768 * 80 = 64,512 == 896 * 72 CTA pool)
};
static_assert(Lay6Wg600::BYTES <= 232448, "tok90_6wg600_wsK shared memory");

#if LF_FL90
// Pure scalar bit-packed CTA role (avoids local-memory struct stack frames in 24-GPR producer & 80-GPR consumers):
// bits [3:0]=h, [7:4]=qBase, [10:8]=nBias, [12:11]=sBase, [14:13]=nSmp, [18:15]=nQ, [21:19]=mode.
FL90_DEVI uint32_t pack600WsCta(int item, int extraHeads, int gridX) {
  int h, qBase, nBias, sBase, nSmp, nQ, mode;
  if (item < extraHeads * 9) {
    h = item / 9;
    const int loc9 = item - h * 9;
    if (loc9 < 2)      { qBase = loc9 * 3;           nBias = 3; sBase = 0; nSmp = 2; nQ = 6; mode = 2; }
    else if (loc9 < 4) { qBase = 6 + (loc9 - 2) * 2; nBias = 2; sBase = 0; nSmp = 2; nQ = 4; mode = 3; }
    else               { qBase = (loc9 - 4) * 2;     nBias = 2; sBase = 2; nSmp = 3; nQ = 6; mode = 4; }
  } else {
    const int rem = item - extraHeads * 9;
    int loc8;
    if (extraHeads == 0 && gridX < 128) {
      const int grp = rem >> 4;
      h = rem & 15;
      loc8 = (grp < 5) ? (3 + grp) : (grp == 7 ? 2 : (grp - 5));
    } else {
      h = extraHeads + (rem >> 3);
      loc8 = rem & 7;
    }
    if (loc8 == 0)      { qBase = 0;              nBias = 4; sBase = 0; nSmp = 2; nQ = 7; mode = 0; }
    else if (loc8 == 1) { qBase = 3;              nBias = 4; sBase = 0; nSmp = 2; nQ = 7; mode = 1; }
    else if (loc8 == 2) { qBase = 7;              nBias = 3; sBase = 0; nSmp = 2; nQ = 6; mode = 2; }
    else                { qBase = (loc8 - 3) * 2; nBias = 2; sBase = 2; nSmp = 3; nQ = 6; mode = 4; }
  }
  return (uint32_t)h | ((uint32_t)qBase << 4) | ((uint32_t)nBias << 8) | ((uint32_t)sBase << 11) |
         ((uint32_t)nSmp << 13) | ((uint32_t)nQ << 15) | ((uint32_t)mode << 19);
}
// Returns bits [3:0]=qt, [7:4]=row.
FL90_DEVI uint32_t slot600WsQtRowPack(uint32_t cp, int qSlot) {
  const int qBase = (int)((cp >> 4) & 15u), mode = (int)((cp >> 19) & 7u);
  int qt, row;
  if (mode == 0) {
    if (qSlot < 3)      { row = 0; qt = qSlot; }
    else if (qSlot < 6) { row = 1; qt = qSlot - 3; }
    else                { row = 0; qt = 3; }
  } else if (mode == 1) {
    if (qSlot < 3)      { row = 1; qt = 4 + qSlot; }
    else if (qSlot < 6) { row = 0; qt = 4 + (qSlot - 3); }
    else                { row = 1; qt = 3; }
  } else if (mode == 2) {
    row = (qSlot >= 3) ? 1 : 0;
    qt  = qBase + (qSlot >= 3 ? qSlot - 3 : qSlot);
  } else if (mode == 3) {
    row = (qSlot >= 2) ? 1 : 0;
    qt  = qBase + (qSlot & 1);
  } else {
    row = 2 + (qSlot >> 1);
    qt  = qBase + (qSlot & 1);
  }
  return (uint32_t)qt | ((uint32_t)row << 4);
}
#endif

template <bool E8, int LAST_W, bool PV_HACC = true, int AP_MODE = 2>
__global__ void __launch_bounds__(Lay6Wg600::THREADS, 1) tok90_6wg600_wsK(const __grid_constant__ Params p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192   = (AP_MODE >= 2);
  constexpr bool ONES   = (AP_MODE >= 2);
  static_assert(!APPROX || PV_HACC, "tok90_6wg600_wsK APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay6Wg600;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wg600_wsK LAST_W");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0);
  if constexpr (ONES) {
    for (int idx = tid; idx < 6 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8, pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::V_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mq32), "l"(&p.mb));
    uint64_t* b = reinterpret_cast<uint64_t*>(smem + L::BARS);
    for (int s = 0; s < 2; ++s) {
      barInit(b + s, 1);      barInit(b + 2 + s, 24);
      barInit(b + 4 + s, 1);  barInit(b + 6 + s, 24);
      barInit(b + 8 + s, 1);  barInit(b + 10 + s, 24);
    }
    barInit(b + 12, 1); barInit(b + 13, 24); barInit(b + 14, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    const int pw = __shfl_sync(~0u, (tid >> 5) & 3, 0);
    if (pw == 0) {
      if ((tid & 31) == 0) {
        uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BARS);
        const uint32_t smU = su(smem);
        const int Wd = p.heads * D, extraH = p.c6, gridX = (int)gridDim.x;
        uint32_t u = 0, k = 0;
        for (int item = (int)blockIdx.x; item < p.items; item += gridX, ++k) {
          const uint32_t cp = pack600WsCta(item, extraH, gridX);
          const int hD = (int)(cp & 15u) * D;
          const int sBase = (int)((cp >> 11) & 3u), nSmp = (int)((cp >> 13) & 3u), nQ = (int)((cp >> 15) & 15u);
          if (k > 0) barWait(bars + 13, (k - 1u) & 1u);
          barExpect(bars + 12, (uint32_t)nQ * KV_B);
          for (int qs = 0; qs < nQ; ++qs) {
            const uint32_t qr = slot600WsQtRowPack(cp, qs);
            tma3(smU + L::Q_OFF + (uint32_t)qs * L::PLANE128, &p.mq32, bars + 12, hD, (int)(qr & 15u) * BQ, (int)(qr >> 4));
          }
          const uint32_t kvTx = (uint32_t)nSmp * KV_B;
          for (int t = 0; t < 10; ++t, ++u) {
            const int s = (int)(u & 1u);
            const uint32_t ph = (u >> 1) & 1u;
            if (u >= 2u) barWait(bars + 6 + s, ph ^ 1u);
            barExpect(bars + 4 + s, kvTx);
            const uint32_t kBase = smU + L::K_OFF + (uint32_t)s * L::K_STAGE;
            for (int j = 0; j < nSmp; ++j)
              tma3(kBase + (uint32_t)j * L::PLANE128, &p.mq32, bars + 4 + s, Wd + hD, t * BK, sBase + j);
            if (u >= 2u) barWait(bars + 10 + s, ph ^ 1u);
            barExpect(bars + 8 + s, kvTx);
            const uint32_t vBase = smU + L::V_OFF + (uint32_t)s * L::V_STAGE;
            for (int j = 0; j < nSmp; ++j)
              tma3(vBase + (uint32_t)j * L::PLANE128, &p.mq32, bars + 8 + s, 2 * Wd + hD, t * BK, sBase + j);
          }
          barWait(bars + 2, k & 1u);
          barWait(bars + 3, k & 1u);
          barExpect(bars + 14, (uint32_t)nQ * KV_B);
          for (int qs = 0; qs < nQ; ++qs) {
            const uint32_t qr = slot600WsQtRowPack(cp, qs);
            tma3(smU + (uint32_t)qs * L::PLANE128, &p.mq32, bars + 14, 3 * Wd + hD, (int)(qr & 15u) * BQ, (int)(qr >> 4));
          }
        }
      }
    } else if (pw == 1) {
      if ((tid & 31) == 0) {
        uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BARS);
        const uint32_t smU = su(smem);
        const int extraH = p.c6, gridX = (int)gridDim.x;
        uint32_t u = 0, k = 0;
        for (int item = (int)blockIdx.x; item < p.items; item += gridX, ++k) {
          const uint32_t cp = pack600WsCta(item, extraH, gridX);
          const int h = (int)(cp & 15u), qBase = (int)((cp >> 4) & 15u), nBias = (int)((cp >> 8) & 7u);
          if (k > 0) barWait(bars + 13, (k - 1u) & 1u);
          const uint32_t bTx = (uint32_t)nBias * BIAS_B;
          for (int t = 0; t < 10; ++t, ++u) {
            const int s = (int)(u & 1u);
            const uint32_t ph = (u >> 1) & 1u;
            if (u >= 2u) barWait(bars + 2 + s, ph ^ 1u);
            barExpect(bars + s, bTx);
            const uint32_t bBase = smU + (uint32_t)s * L::B_STAGE;
            for (int j = 0; j < nBias; ++j)
              tma3(bBase + (uint32_t)j * BIAS_B, &p.mb, bars + s, t * BK, (qBase + j) * BQ, h);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  auto barArriveU = [](uint32_t bAddr) __attribute__((always_inline)) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bAddr) : "memory");
  };
  auto barWaitU = [](uint32_t bAddr, uint32_t phase) __attribute__((always_inline)) {
    asm volatile("{\n .reg .pred p;\n L_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra D_%=;\n bra L_%=;\n D_%=:\n}\n"
                 :: "r"(bAddr), "r"(phase) : "memory");
  };
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t K_ST_D = (uint32_t)L::K_STAGE >> 4, V_ST_D = (uint32_t)L::V_STAGE >> 4;
  const uint32_t smBase  = __shfl_sync(~0u, su(smem), 0);
  const uint32_t barBase = smBase + L::BARS;
  const uint64_t dqA = D128_HI | (uint64_t)(((smBase + L::Q_OFF + (uint32_t)wg * L::PLANE128) >> 4) & 0x3fffu);
  const uint64_t dqB = D128_HI | (uint64_t)(((smBase + L::Q_OFF + 6u * L::PLANE128) >> 4) & 0x3fffu);

  uint32_t u = 0, k = 0;
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const uint32_t cp = __shfl_sync(~0u, pack600WsCta(item, p.c6, (int)gridDim.x), 0);
    const int nQ = (int)((cp >> 15) & 15u);

    barWaitU(barBase + 12u * 8u, k & 1u);
    if (wg >= nQ) {
      const int ln = threadIdx.x & 31;
      for (int t = 0; t < 10; ++t, ++u) {
        const uint32_t s8 = (u & 1u) * 8u, ph = (u >> 1) & 1u;
        barWaitU(barBase + 0u * 8u + s8, ph); __syncwarp(); if (ln == 0) barArriveU(barBase + 2u * 8u + s8);
        barWaitU(barBase + 4u * 8u + s8, ph); __syncwarp(); if (ln == 0) barArriveU(barBase + 6u * 8u + s8);
        barWaitU(barBase + 8u * 8u + s8, ph); __syncwarp(); if (ln == 0) barArriveU(barBase + 10u * 8u + s8);
      }
      barWaitU(barBase + 14u * 8u, k & 1u);
      __syncwarp();
      if (ln == 0) barArriveU(barBase + 13u * 8u);
      continue;
    }

    const uint32_t qrA = __shfl_sync(~0u, slot600WsQtRowPack(cp, wg), 0);
    const bool hasB = (nQ == 7 && wg == 0);
    {
      int lt; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
      const int ltid = lt & 127;
      const int h = (int)(cp & 15u);
      const float qs = p.scale * LOG2E;
      const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
      auto scaleQ128 = [&](uint8_t* qp) __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int sec = ltid + 128 * j, r = sec / 6, ch = sec - r * 6, pChunk = ch ^ (r & 7);
          uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
          uint4 v = *ptr;
          uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            float2 f = __half22float2(asH2(u4[m]));
            if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + ch * 8 + 2 * m)); f.x += qbv.x; f.y += qbv.y; }
            u4[m] = pack2(f.x * qs, f.y * qs);
          }
          *ptr = v;
        }
      };
      scaleQ128(smem + L::Q_OFF + wg * L::PLANE128);
      if (hasB) scaleQ128(smem + L::Q_OFF + 6 * L::PLANE128);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    const int qBase = (int)((cp >> 4) & 15u), sIdx = (int)(qrA >> 4) - (int)((cp >> 11) & 3u);
    const uint32_t kd0 = __shfl_sync(~0u, (uint32_t)(((smBase + L::K_OFF + (uint32_t)sIdx * L::PLANE128) >> 4) & 0x3fffu), 0);
    const uint32_t vd0 = __shfl_sync(~0u, (uint32_t)(((smBase + L::V_OFF + (uint32_t)sIdx * L::PLANE128) >> 4) & 0x3fffu), 0);
    const int qtA = (int)(qrA & 15u), qOffA = qtA * BQ;
    const uint32_t bOffA = __shfl_sync(~0u, (uint32_t)(qtA - qBase) * BIAS_B, 0);

    auto ldBias = [&](int bs, uint32_t bph, bool waitB, bool relB, uint32_t bOff, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
      const int lt = threadIdx.x, ln = lt & 31, wp = (lt >> 5) & 3;
      const int brow = wp * 16 + (ln & 7) + ((ln >> 3) & 1) * 8, bkb = ln >> 4;
      const uint32_t bs8 = (uint32_t)bs * 8u;
      if (waitB) barWaitU(barBase + bs8, bph);
      const uint32_t bS = smBase + (uint32_t)bs * L::B_STAGE + bOff;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if (relB) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArriveU(barBase + 2u * 8u + bs8);
      }
      if constexpr (LAST_M == 1) {
        const int tg = ln & 3, nn = p.n;
#pragma unroll
        for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tg * 2;
          if (jg >= nn)     { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= nn) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
    };
    auto runQK128 = [&](uint64_t qa0, int ks, auto& S, auto keysTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      fenceR(S); wgFence();
      const uint64_t dk0 = D128_HI | (uint64_t)(kd0 + (uint32_t)ks * K_ST_D);
      if constexpr (keys == 16)      { mmaSTail_SS(S, qa0, dk0); mmaSTail_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, qa0 + 4ull, dk0 + 4ull); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, qa0, dk0); mmaSHalf_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, qa0 + 4ull, dk0 + 4ull); }
      else if constexpr (keys == 48) { mmaS48_SS(S, qa0, dk0);   mmaS48_SS(S, qa0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, qa0 + 4ull, dk0 + 4ull); }
      else                           { mmaS_SS(S, qa0, dk0);     mmaS_SS(S, qa0 + 2ull, dk0 + 2ull);     mmaS_SS(S, qa0 + 4ull, dk0 + 4ull); }
      wgCommit();
    };
    auto prepSoft = [&](int slot, int qOff, auto& S,
                        TokPvAcc<PV_HACC, ONES>& acc,
                        uint32_t& metaOwner, uint32_t& peaksOwner, uint32_t& ovfPack,
                        float& l0, float& l1, auto keysTag, auto firstTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
      if constexpr (S192) {
        const __half2 th = asH2(__shfl_sync(~0u, metaOwner, slot, 4));
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(th)) | __hgtu2_mask(x1, __high2half2(th)))) {
          const int lt = threadIdx.x, ln = lt & 31, tg = ln & 3, nn = p.n;
          const __half2 pk = asH2(__shfl_sync(~0u, peaksOwner, slot, 4));
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const float2 sf = __half22float2(both);
          const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
          const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(pk, uTile);
          const float2 uf = __half22float2(uNew);
          const int i0 = qOff + ((lt >> 5) & 3) * 16 + (ln >> 2), i1 = i0 + 8;
          if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
            if (i0 < nn) { ovfPack |= (slot == 0 ? 0x00008000u : 0x00004000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
            if (i1 < nn) { ovfPack |= (slot == 0 ? 0x80000000u : 0x40000000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
            else atomicOr(&TOK_S192_OVF_MASK, 8u);
          }
          const __half2 kLow = __float2half2_rn(-8192.f);
          if constexpr (!FIRST_M) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(pk, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            acc.scaleH(__low2half2(sch), __high2half2(sch));
          }
          const uint32_t newTh = asU32(__halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f)));
          uint32_t newBf;
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(newBf) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
          if (tg == slot) { peaksOwner = asU32(uNew); metaOwner = newTh; }
          if (tg == slot + 2) metaOwner = newBf;
        }
        const uint32_t bfU = __shfl_sync(~0u, metaOwner, slot + 2, 4);
        const uint32_t b0 = asU32(__low2half2(asH2(bfU))), b1 = asU32(__high2half2(asH2(bfU)));
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          uint32_t* z = S + 4 * kk;
          asm volatile("fma.rn.relu.f16x2 %0, %0, %4, %5;\n"
                       "fma.rn.relu.f16x2 %1, %1, %4, %6;\n"
                       "fma.rn.relu.f16x2 %2, %2, %4, %5;\n"
                       "fma.rn.relu.f16x2 %3, %3, %4, %6;\n"
                       "shf.l.clamp.b32 %0, 0, %0, 4;\n"
                       "shf.l.clamp.b32 %1, 0, %1, 4;\n"
                       "shf.l.clamp.b32 %2, 0, %2, 4;\n"
                       "shf.l.clamp.b32 %3, 0, %3, 4;\n"
                       : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                       : "r"(0x00400040u), "r"(b0), "r"(b1));
        }
        return;
      }
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
      __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
      __half2 pk = asH2(__shfl_sync(~0u, peaksOwner, slot, 4));
      __half2 th = asH2(__shfl_sync(~0u, metaOwner, slot, 4));
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, pk, th, acc, l0, l1);
      if ((threadIdx.x & 3) == slot) { peaksOwner = asU32(pk); metaOwner = asU32(th); }
      const uint32_t p0u = asU32(__low2half2(pk)), p1u = asU32(__high2half2(pk));
      __half2 a0{}, b0{}, a2{}, b2{};
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        if constexpr (APPROX) {
          asm volatile("sub.rn.f16x2 %0, %0, %4;\n"
                       "sub.rn.f16x2 %1, %1, %5;\n"
                       "sub.rn.f16x2 %2, %2, %4;\n"
                       "sub.rn.f16x2 %3, %3, %5;\n"
                       "fma.rn.relu.f16x2 %0, %0, %6, %7;\n"
                       "fma.rn.relu.f16x2 %1, %1, %6, %7;\n"
                       "fma.rn.relu.f16x2 %2, %2, %6, %7;\n"
                       "fma.rn.relu.f16x2 %3, %3, %6, %7;\n"
                       "shf.l.clamp.b32 %0, 0, %0, 4;\n"
                       "shf.l.clamp.b32 %1, 0, %1, 4;\n"
                       "shf.l.clamp.b32 %2, 0, %2, 4;\n"
                       "shf.l.clamp.b32 %3, 0, %3, 4;\n"
                       "mul.rn.f16x2 %0, %0, %8;\n"
                       "mul.rn.f16x2 %1, %1, %8;\n"
                       "mul.rn.f16x2 %2, %2, %8;\n"
                       "mul.rn.f16x2 %3, %3, %8;\n"
                       : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                       : "r"(p0u), "r"(p1u), "r"(0x00400040u), "r"(0x06750675u), "r"(0x10601060u));
        } else {
          asm volatile("sub.rn.f16x2 %0, %0, %4;\n"
                       "sub.rn.f16x2 %1, %1, %5;\n"
                       "sub.rn.f16x2 %2, %2, %4;\n"
                       "sub.rn.f16x2 %3, %3, %5;\n"
                       "ex2.approx.f16x2 %0, %0;\n"
                       "ex2.approx.f16x2 %1, %1;\n"
                       "ex2.approx.f16x2 %2, %2;\n"
                       "ex2.approx.f16x2 %3, %3;\n"
                       : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                       : "r"(p0u), "r"(p1u));
        }
        const __half2 ak = __hadd2(asH2(z[0]), asH2(z[2]));
        const __half2 bk = __hadd2(asH2(z[1]), asH2(z[3]));
        if (kk == 0)      { a0 = ak; b0 = bk; }
        else if (kk == 1) { a0 = __hadd2(a0, ak); b0 = __hadd2(b0, bk); }
        else if (kk == 2) { a2 = ak; b2 = bk; }
        else              { a2 = __hadd2(a2, ak); b2 = __hadd2(b2, bk); }
      }
      float p0, p1;
      if constexpr (keys <= 32) {
        const float2 fa = __half22float2(a0), fb = __half22float2(b0);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else {
        const float2 fa0 = __half22float2(a0), fa1 = __half22float2(a2);
        const float2 fb0 = __half22float2(b0), fb1 = __half22float2(b2);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    };
    auto issuePV = [&](int vs, int vsWait, uint32_t vphWait, auto& S, TokPvAcc<PV_HACC, ONES>& acc, auto keysTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      const uint32_t v128Lo = vd0 + (uint32_t)vs * V_ST_D;
      if (vsWait >= 0) barWaitU(barBase + (8u + (uint32_t)vsWait) * 8u, vphWait);
      acc.fence();
      wgFence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (ONES) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                         "+r"(acc.ol[0]), "+r"(acc.ol[1])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        } else if constexpr (PV_HACC) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
    };
    auto writeOut = [&](int qOff, int gSlot, TokPvAcc<PV_HACC, ONES>& acc, __half2 peaks, uint32_t ovfBad, float l0, float l1) __attribute__((always_inline)) {
      int lt; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
      const int ln = lt & 31, wp = (lt >> 5) & 3, gg = ln >> 2, tg = ln & 3, nn = p.n;
      const int h = (int)(cp & 15u), row = (int)(qrA >> 4);
      const int ql = wp * 16 + gg, i0 = qOff + ql, i1 = i0 + 8;
      half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + wg * L::PLANE128 + wp * 1536);
      acc.checkOvf(ovfBad, i0, i1, nn);
      if constexpr (ONES) {
        acc.loadL(l0, l1);
      } else {
        l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
        l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
      }
      tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, nn);
      const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
      const float inv0 = invNum / l0, inv1 = invNum / l1;
      const half* Gs = reinterpret_cast<const half*>(smem + (uint32_t)gSlot * L::PLANE128);
      auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int et = 0; et < 6; ++et) {
          const int e = et * 8 + tg * 2, eSw = ((et ^ (ql & 7)) << 3) + tg * 2;
          const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * 64 + eSw));
          const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * 64 + eSw));
          float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if constexpr (E8) {
            *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + gg * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
            *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (gg + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
            continue;
          }
          *reinterpret_cast<half2*>(Ys + gg * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
          *reinterpret_cast<half2*>(Ys + (gg + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        }
      };
      if constexpr (S192) {
        if (p.halfEpi) {
          const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
          for (int et = 0; et < 6; ++et) {
            const int e = et * 8 + tg * 2, eSw = ((et ^ (ql & 7)) << 3) + tg * 2;
            const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * 64 + eSw);
            const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * 64 + eSw);
            const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
            const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
            const __half2 yA = __hmul2(__hmul2(opA, inv0h), tokSigH2(gA)), yB = __hmul2(__hmul2(opB, inv1h), tokSigH2(gB));
            if constexpr (E8) {
              *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + gg * D + e) = tokPackE8H2(yA);
              *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (gg + 8) * D + e) = tokPackE8H2(yB);
              continue;
            }
            *reinterpret_cast<half2*>(Ys + gg * D + e) = yA;
            *reinterpret_cast<half2*>(Ys + (gg + 8) * D + e) = yB;
          }
        } else epiF32();
      } else epiF32();
      __syncwarp();
      if constexpr (E8) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int uu = kk * 32 + ln, r = uu / 3, col = (uu % 3) * 16, i = qOff + wp * 16 + r;
          if (uu < 48 && i < nn)
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + col) =
                *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + col);
        }
      } else {
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          const int uu = kk * 32 + ln, r = uu / 6, col = (uu % 6) * 8, i = qOff + wp * 16 + r;
          if (i < nn)
            *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + col) =
                *reinterpret_cast<const uint4*>(Ys + r * D + col);
        }
      }
      __syncwarp();
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};

    if (!hasB) {
      TokPvAcc<PV_HACC, ONES> acc0; acc0.zero();
      float l0a = 0.f, l1a = 0.f;
      uint32_t metaOwner = 0u, peaksOwner = asU32(__float2half2_rn(-INFINITY)), ovfPack = 0u;
      auto do1 = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int keys = decltype(keysTag)::value;
        const int s = (int)(u & 1u); const uint32_t ph = (u >> 1) & 1u;
        uint32_t S[keys / 4];
        ldBias(s, ph, true, true, bOffA, t, S, keysTag, lastTag);
        barWaitU(barBase + (4u + (uint32_t)s) * 8u, ph);
        runQK128(dqA, s, S, keysTag);
        wgWait0(); fenceR(S);
        if ((threadIdx.x & 31) == 0) barArriveU(barBase + (6u + (uint32_t)s) * 8u);
        prepSoft(0, qOffA, S, acc0, metaOwner, peaksOwner, ovfPack, l0a, l1a, keysTag, firstTag);
        issuePV(s, s, ph, S, acc0, keysTag);
        wgWait0(); fenceR(S); acc0.fence();
        if ((threadIdx.x & 31) == 0) barArriveU(barBase + (10u + (uint32_t)s) * 8u);
        ++u;
      };
      do1(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < 9; ++t) do1(t, std::integral_constant<int, BK>{}, F0, L0);
      do1(9, std::integral_constant<int, LAST_W>{}, F0, L1);

      barWaitU(barBase + 14u * 8u, k & 1u);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      const __half2 outP0 = asH2(__shfl_sync(~0u, peaksOwner, 0, 4));
      const uint32_t outO0 = S192 ? (ovfPack & 0x80008000u) : 0u;
      writeOut(qOffA, wg, acc0, outP0, outO0, l0a, l1a);
    } else {
      const uint32_t qrB = __shfl_sync(~0u, slot600WsQtRowPack(cp, 6), 0);
      const int qtB = (int)(qrB & 15u), qOffB = qtB * BQ;
      const uint32_t bOffB = __shfl_sync(~0u, (uint32_t)(qtB - qBase) * BIAS_B, 0);
      TokPvAcc<PV_HACC, ONES> acc0, acc1; acc0.zero(); acc1.zero();
      float l0a = 0.f, l1a = 0.f, l0b = 0.f, l1b = 0.f;
      uint32_t metaOwner = 0u, peaksOwner = asU32(__float2half2_rn(-INFINITY)), ovfPack = 0u;
      auto do2 = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int keys = decltype(keysTag)::value;
        const int s = (int)(u & 1u); const uint32_t ph = (u >> 1) & 1u;
        uint32_t S[keys / 4];
        ldBias(s, ph, true, false, bOffA, t, S, keysTag, lastTag);
        barWaitU(barBase + (4u + (uint32_t)s) * 8u, ph);
        runQK128(dqA, s, S, keysTag);
        wgWait0(); fenceR(S);
        prepSoft(0, qOffA, S, acc0, metaOwner, peaksOwner, ovfPack, l0a, l1a, keysTag, firstTag);
        issuePV(s, s, ph, S, acc0, keysTag);
        wgWait0(); fenceR(S); acc0.fence();
        ldBias(s, ph, false, true, bOffB, t, S, keysTag, lastTag);
        runQK128(dqB, s, S, keysTag);
        wgWait0(); fenceR(S);
        if ((threadIdx.x & 31) == 0) barArriveU(barBase + (6u + (uint32_t)s) * 8u);
        prepSoft(1, qOffB, S, acc1, metaOwner, peaksOwner, ovfPack, l0b, l1b, keysTag, firstTag);
        issuePV(s, -1, 0u, S, acc1, keysTag);
        wgWait0(); fenceR(S); acc1.fence();
        if ((threadIdx.x & 31) == 0) barArriveU(barBase + (10u + (uint32_t)s) * 8u);
        ++u;
      };
      do2(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < 9; ++t) do2(t, std::integral_constant<int, BK>{}, F0, L0);
      do2(9, std::integral_constant<int, LAST_W>{}, F0, L1);

      barWaitU(barBase + 14u * 8u, k & 1u);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      const __half2 outP0 = asH2(__shfl_sync(~0u, peaksOwner, 0, 4));
      const uint32_t outO0 = S192 ? (ovfPack & 0x80008000u) : 0u;
      const __half2 outP1 = asH2(__shfl_sync(~0u, peaksOwner, 1, 4));
      const uint32_t outO1 = S192 ? ((ovfPack << 1) & 0x80008000u) : 0u;
      writeOut(qOffA, wg, acc0, outP0, outO0, l0a, l1a);
      writeOut(qOffB, 6, acc1, outP1, outO1, l0b, l1b);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if ((threadIdx.x & 31) == 0) barArriveU(barBase + 13u * 8u);
  }
#endif
}

// ---- Gemini PV8T token attention consumers (AF3_QKVG8=3, Fable e4m3 V^T layout, ChatGPT 21:12 NST=4 slab) ----
static constexpr int VT_RAW = 48 * 64;             // 3,072 B per (sample, head, 64-key tile)
static constexpr int VT_SLAB = 512 + VT_RAW;       // 3,584 B: 512 B permanent e4m3 ONES (0x20=0.125) + 3,072 B V^T
#if LF_FL90
FL90_DEVI void fenceR14(uint32_t (&d)[14]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                    "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]));
}
FL90_DEVI void mmaO56_E8(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI uint32_t ex2_e4m3_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00080008u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00080008u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
#endif

struct Lay6WgVT {
  static constexpr int NST = 4;
  static constexpr int FRONT = 36864;                            // 3B+2K (36 KiB) or 2B+3K (34 KiB) or 6G (36 KiB)
  static constexpr int STAGE = FRONT + 3 * VT_SLAB + 512;        // 48,128 B (1024-aligned for SWIZZLE_128B bias!)
  static_assert((STAGE & 1023) == 0, "Lay6WgVT STAGE must be 1024-aligned");
  static constexpr int QONLY = 6 * KV_B;                         // 36,864 B
  static constexpr int QGS = NST * STAGE;                        // 192,512 B
  static constexpr int BARS = QGS + QONLY;                       // 229,376 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024;  // 230,488 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (6 math WGs @ 80 regs + 1 TMA WG @ 24 regs)
};
static_assert(Lay6WgVT::BYTES <= 232448, "Lay6WgVT smem");

template <bool E8, int LAST_W, bool QK8 = false>
__global__ void __launch_bounds__(Lay6WgVT::THREADS, 1) tok90_6wg_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay6WgVT;
  constexpr int NST = L::NST;
  constexpr int Q_B = QK8 ? 4096 : KV_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wg_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NST; ++s) {
    for (int smp = 0; smp < 3; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 24); }
    barInit(qFull, 1); barInit(qEmpty, 24); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0; int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / p.perH, loc = item - h * p.perH;
        Cfg6 c; int qBase; decodeCfg6(loc, p.c6, p.rem, c, qBase);
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, 6 * Q_B);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mq32, qFull, h * 64, qt * BQ, s);
          } else {
            tma3(dst, &p.mq32, qFull, h * D, qt * BQ, s);
            tma3(dst + PL32, &p.mq, qFull, h * D + 32, qt * BQ, s);
          }
        };
        auto ldK = [&](uint32_t dst, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mq32, bar, 1024 + h * 64, t * BK, s);
          } else {
            tma3(dst, &p.mq32, bar, Wd + h * D, t * BK, s);
            tma3(dst + PL32, &p.mq, bar, Wd + h * D + 32, t * BK, s);
          }
        };
        auto ldG = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, s);
        };
        if (c.is2x3) {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1, q2 = qBase + c.q2;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0); ldQ(qg + 2 * KV_B, q2, c.s0);
          ldQ(qg + 3 * KV_B, q0, c.s1); ldQ(qg + 4 * KV_B, q1, c.s1); ldQ(qg + 5 * KV_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 3 * BIAS_B + 2 * Q_B + 2 * VT_RAW);
            tma3(st + 0 * BIAS_B, &p.mb, full + ps, t * BK, q0 * BQ, h);
            tma3(st + 1 * BIAS_B, &p.mb, full + ps, t * BK, q1 * BQ, h);
            tma3(st + 2 * BIAS_B, &p.mb, full + ps, t * BK, q2 * BQ, h);
            ldK(st + 3 * BIAS_B + 0 * KV_B, full + ps, t, c.s0);
            ldK(st + 3 * BIAS_B + 1 * KV_B, full + ps, t, c.s1);
            const uint32_t vt = st + L::FRONT;
            tma3(vt + 0 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s0 * p.heads + h);
            tma3(vt + 1 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s1 * p.heads + h);
            ++u; if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; } else pStOff += (uint32_t)L::STAGE;
          }
          barWait(empty + ps, pph ^ 1u);
          const uint32_t gst = su(smem) + pStOff;
          barExpect(gFull, 6 * KV_B);
          ldG(gst + 0 * KV_B, q0, c.s0); ldG(gst + 1 * KV_B, q1, c.s0); ldG(gst + 2 * KV_B, q2, c.s0);
          ldG(gst + 3 * KV_B, q0, c.s1); ldG(gst + 4 * KV_B, q1, c.s1); ldG(gst + 5 * KV_B, q2, c.s1);
        } else {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0);
          ldQ(qg + 2 * KV_B, q0, c.s1); ldQ(qg + 3 * KV_B, q1, c.s1);
          ldQ(qg + 4 * KV_B, q0, c.s2); ldQ(qg + 5 * KV_B, q1, c.s2);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 2 * BIAS_B + 3 * Q_B + 3 * VT_RAW);
            tma3(st + 0 * BIAS_B, &p.mb, full + ps, t * BK, q0 * BQ, h);
            tma3(st + 1 * BIAS_B, &p.mb, full + ps, t * BK, q1 * BQ, h);
            ldK(st + 2 * BIAS_B + 0 * KV_B, full + ps, t, c.s0);
            ldK(st + 2 * BIAS_B + 1 * KV_B, full + ps, t, c.s1);
            ldK(st + 2 * BIAS_B + 2 * KV_B, full + ps, t, c.s2);
            const uint32_t vt = st + L::FRONT;
            tma3(vt + 0 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s0 * p.heads + h);
            tma3(vt + 1 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s1 * p.heads + h);
            tma3(vt + 2 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s2 * p.heads + h);
            ++u; if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; } else pStOff += (uint32_t)L::STAGE;
          }
          barWait(empty + ps, pph ^ 1u);
          const uint32_t gst = su(smem) + pStOff;
          barExpect(gFull, 6 * KV_B);
          ldG(gst + 0 * KV_B, q0, c.s0); ldG(gst + 1 * KV_B, q1, c.s0);
          ldG(gst + 2 * KV_B, q0, c.s1); ldG(gst + 3 * KV_B, q1, c.s1);
          ldG(gst + 4 * KV_B, q0, c.s2); ldG(gst + 5 * KV_B, q1, c.s2);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = qp32 + BK * 32;
  half* Ys = qp32 + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / p.perH, loc = item - h * p.perH;
    Cfg6 c; int qBase; decodeCfg6(loc, p.c6, p.rem, c, qBase);
    const int vIdx = c.is2x3 ? (wg >= 3 ? 1 : 0) : (wg >> 1);
    const int row  = c.is2x3 ? ((wg < 3) ? c.s0 : c.s1) : ((wg < 2) ? c.s0 : ((wg < 4) ? c.s1 : c.s2));
    const int qt   = qBase + (c.is2x3 ? ((wg % 3 == 0) ? c.q0 : ((wg % 3 == 1) ? c.q1 : c.q2)) : ((wg & 1) ? c.q1 : c.q0));
    const int q0 = qt * BQ;
    const bool active = (wg != c.deadWg) && (qt < QT);
    const uint32_t bOffStage = (uint32_t)((c.is2x3 ? (wg % 3) : (wg & 1)) * BIAS_B);
    const uint32_t kOffStage = (uint32_t)((c.is2x3 ? 3 * BIAS_B : 2 * BIAS_B) + vIdx * KV_B);
    barWait(qFull, k & 1);
    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
      }
      barWait(gFull, k & 1); __syncwarp(); if (lane == 0) barArrive(qEmpty);
      continue;
    }
    const int ql = warp * 16 + g;
    if constexpr (!QK8) {
      const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
      }
      {
        const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base = __shfl_sync(~0u, su(smem) + L::FRONT + vIdx * VT_SLAB, 0);
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint32_t vd0    = (uint32_t)((v0Base >> 4) & 0x3fffu);
    uint32_t acc[14] = {0};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{}; uint32_t bFold = 0u;
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value, LAST_M = decltype(lastTag)::value;
      uint32_t S[keys / 4];
      barWait(full + cs, cph);
      const uint32_t bS = su(smem) + cStOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
#pragma unroll
        for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + cSD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      if constexpr (QK8) {
        if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
        else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
        else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq1, dk1); }
        else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq1, dk1); }
      } else {
        const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
        if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2); }
        else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2); }
        else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq1, dk1);   mmaS48_SS(S, dq2, dk2); }
        else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq1, dk1);     mmaS_SS(S, dq2, dk2); }
      }
      wgCommit(); wgWait0(); fenceR(S);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float2 sf = __half22float2(both);
        const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
        const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
        const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
        if constexpr (!FIRST_M) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
          for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
        }
        threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
        peaks = uNew;
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      uint32_t p8[8];
      p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
      if constexpr (keys >= 32) {
        p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1);
      } else { p8[2] = 0u; p8[3] = 0u; }
      if constexpr (keys == 64) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
      } else if constexpr (keys == 48) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = 0u; p8[7] = 0u;
      } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
      fenceR14(acc); fenceR(p8); wgFence();
      const uint32_t vLo = vd0 + cSD;
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
      wgCommit(); wgWait0(); fenceR14(acc);
      if (lane == 0) barArrive(empty + cs);
      if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
    };
    doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

    const int i0 = q0 + ql, i1 = q0 + ql + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    barWait(gFull, k & 1);
    const half* Gs = reinterpret_cast<const half*>(smem + cStOff + (uint32_t)wg * KV_B);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c0);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

struct Lay5WgVT {
  static constexpr int NST = 3;
  static constexpr int STAGE = 2 * BIAS_B + 3 * KV_B + 3 * VT_SLAB + 512; // 46,080 B (1024-aligned for SWIZZLE_128B bias!)
  static_assert((STAGE & 1023) == 0, "Lay5WgVT STAGE must be 1024-aligned");
  static constexpr int TX = 2 * BIAS_B + 3 * KV_B + 3 * VT_RAW;
  static constexpr int QG = 5 * 2 * KV_B;
  static constexpr int QGS = NST * STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024;
  static constexpr int THREADS = 6 * 128;                        // 768 thr (5 math WGs @ 88 regs + 1 TMA WG @ 40 regs)
};
static_assert(Lay5WgVT::BYTES <= 232448, "Lay5WgVT smem");

template <bool E8, int LAST_W, bool QK8 = false>
__global__ void __launch_bounds__(Lay5WgVT::THREADS, 1) tok90_5wg_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay5WgVT;
  constexpr int NST = L::NST;
  constexpr int Q_B = QK8 ? 4096 : KV_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5wg_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QTe = p.qtEven, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NST; ++s) {
    for (int smp = 0; smp < 3; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + 2 * BIAS_B + 3 * KV_B + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 20); }
    barInit(qFull, 1); barInit(qEmpty, 20);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0; int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / QTe, loc = item - h * QTe;
        const int qBase = (loc & ~1), hi = (loc & 1);
        const int r0 = hi * 2, r1 = r0 + 1;
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, 5 * (Q_B + KV_B));
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          if constexpr (QK8) tma3(dst, &p.mq32, qFull, h * 64, qt * BQ, s);
          else               tma3(dst, &p.mg,   qFull, h * D,  qt * BQ, s);
        };
        auto ldK = [&](uint32_t dst, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mq32, bar, 1024 + h * 64, t * BK, s);
          } else {
            tma3(dst, &p.mq32, bar, Wd + h * D, t * BK, s);
            tma3(dst + PL32, &p.mq, bar, Wd + h * D + 32, t * BK, s);
          }
        };
        ldQ(qg + 0 * KV_B, qBase + 0, r0); tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r0);
        ldQ(qg + 2 * KV_B, qBase + 1, r0); tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r0);
        ldQ(qg + 4 * KV_B, qBase + 0, r1); tma3(qg + 5 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r1);
        ldQ(qg + 6 * KV_B, qBase + 1, r1); tma3(qg + 7 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r1);
        ldQ(qg + 8 * KV_B, qBase + hi, 4); tma3(qg + 9 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + hi) * BQ, 4);
        for (int t = 0; t < tiles; ++t) {
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t st = su(smem) + pStOff;
          barExpect(full + ps, 2 * BIAS_B + 3 * Q_B + 3 * VT_RAW);
          tma3(st + 0 * BIAS_B, &p.mb, full + ps, t * BK, (qBase + 0) * BQ, h);
          tma3(st + 1 * BIAS_B, &p.mb, full + ps, t * BK, (qBase + 1) * BQ, h);
          ldK(st + 2 * BIAS_B + 0 * KV_B, full + ps, t, r0);
          ldK(st + 2 * BIAS_B + 1 * KV_B, full + ps, t, r1);
          ldK(st + 2 * BIAS_B + 2 * KV_B, full + ps, t, 4);
          const uint32_t vt = st + 2 * BIAS_B + 3 * KV_B;
          tma3(vt + 0 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, r0 * p.heads + h);
          tma3(vt + 1 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, r1 * p.heads + h);
          tma3(vt + 2 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, 4  * p.heads + h);
          ++u; if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; } else pStOff += (uint32_t)L::STAGE;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const int smp = wg >> 1;
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + (uint32_t)(2 * BIAS_B + smp * KV_B), 0);
  const uint32_t v0Base = __shfl_sync(~0u, su(smem) + (uint32_t)(2 * BIAS_B + 3 * KV_B + smp * VT_SLAB), 0);
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd0    = (uint32_t)((v0Base >> 4) & 0x3fffu);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * 2 * KV_B);
  const half* Gs = reinterpret_cast<const half*>(smem + L::QGS + (wg * 2 + 1) * KV_B);
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * 2 * KV_B) + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / QTe, loc = item - h * QTe;
    const int qBase = (loc & ~1), hi = (loc & 1);
    const int row = (wg < 4) ? (hi * 2 + (wg >> 1)) : 4;
    const int qt = qBase + ((wg < 4) ? (wg & 1) : hi), q0 = qt * BQ;
    const uint32_t bOffStage = (uint32_t)(((wg < 4) ? (wg & 1) : hi) * BIAS_B);
    barWait(qFull, k & 1);
    if (qt >= QT) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
      }
      __syncwarp(); if (lane == 0) barArrive(qEmpty);
      continue;
    }
    const int ql = warp * 16 + g;
    const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * 2 * KV_B, 0);
    const uint64_t dq0 = desc64(qBaseU), dq1 = dq0 + 2ull;
    uint32_t qa[QK8 ? 1 : 3][4];
    if constexpr (!QK8) {
      const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        auto q2 = [&](int r, int ee) __attribute__((always_inline)) {
          float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + ee));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + ee)); f.x += qbv.x; f.y += qbv.y; }
          return pack2(f.x * qs, f.y * qs);
        };
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
      __syncwarp();
    }
    uint32_t acc[14] = {0};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{}; uint32_t bFold = 0u;
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value, LAST_M = decltype(lastTag)::value;
      uint32_t S[keys / 4];
      barWait(full + cs, cph);
      const uint32_t bS = su(smem) + cStOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
#pragma unroll
        for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + cSD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      if constexpr (QK8) {
        if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
        else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
        else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq1, dk1); }
        else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq1, dk1); }
      } else {
        const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
        if constexpr (keys == 16)      { mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2); }
        else if constexpr (keys == 32) { mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2); }
        else if constexpr (keys == 48) { mmaS48(S, qa[0], dk0);   mmaS48(S, qa[1], dk1);   mmaS48(S, qa[2], dk2); }
        else                           { mmaS(S, qa[0], dk0);     mmaS(S, qa[1], dk1);     mmaS(S, qa[2], dk2); }
      }
      wgCommit(); wgWait0(); fenceR(S);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
      if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float2 sf = __half22float2(both);
        const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
        const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
        const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
        if constexpr (!FIRST_M) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
          for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
        }
        threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
        peaks = uNew;
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      uint32_t p8[8];
      p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
      if constexpr (keys >= 32) {
        p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1);
      } else { p8[2] = 0u; p8[3] = 0u; }
      if constexpr (keys == 64) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
      } else if constexpr (keys == 48) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = 0u; p8[7] = 0u;
      } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
      fenceR14(acc); fenceR(p8); wgFence();
      const uint32_t vLo = vd0 + cSD;
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
      wgCommit(); wgWait0(); fenceR14(acc);
      if (lane == 0) barArrive(empty + cs);
      if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
    };
    doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

    const int i0 = q0 + ql, i1 = q0 + ql + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c0);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// ---- Gemini PV8T L=600 (7wg600, QT==10, 128 CTAs) & L=400 (R3, NTILES=7, 240 CTAs = 2 CTAs/SM) ----
struct Lay7WgVT {
  static constexpr int NST = 3;
  static constexpr int FRONT = 4 * BIAS_B + 2 * KV_B;            // 45,056 B (covers both 4B+2K=45,056 & 2B+3K=34,816 across decodeRole600!)
  static constexpr int STAGE = 56320;                            // ceil1024(45,056 + 3*3,584 = 55,808) = 55 * 1024, 1024-aligned!
  static_assert((STAGE & 1023) == 0 && FRONT + 3 * VT_SLAB <= STAGE, "Lay7WgVT STAGE 1024-aligned & fits 3 VT slabs");
  static constexpr int QONLY = 7 * KV_B;                         // 43,008 B (42 * 1024)
  static constexpr int QGS = NST * STAGE;                        // 168,960 B
  static constexpr int BARS = QGS + QONLY;                       // 211,968 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 213,048 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (REG:72 STACK:0)
};
static_assert(Lay7WgVT::BYTES <= 232448, "Lay7WgVT smem");

template <bool E8, int LAST_W, bool QK8 = false>
__global__ void __launch_bounds__(Lay7WgVT::THREADS, 1) tok90_7wg600_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay7WgVT;
  constexpr int NST = L::NST;
  constexpr int Q_B = QK8 ? 4096 : KV_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_7wg600_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n, tiles = 10, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  const int h = item >> 3, loc = item & 7;
  WgRole7 rl; int nBias;
  decodeRole600(loc, wg, rl, nBias);
  const uint32_t kvBaseOff = (uint32_t)(nBias * BIAS_B);
  const bool wgLead = ((tid & 127) == 0);
  const int actWgs = (loc < 2) ? 7 : 6;

  for (int s = 0; s < NST; ++s) {
    for (int smp = 0; smp < 3; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
    barInit(qFull, actWgs);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #521 (ChatGPT): wg0 always owns stage 0's bias slot (decodeRole600: tmaKind 1); its first request, (0, tmaCoord, h) at
  // stage 0, before the wait. The other leaders still arrive on full[0] after it, so the stage cannot complete early.
  const bool bPre0 = p.biasPre && tid == 0 && rl.active && rl.tmaKind == 1;
  if (bPre0) {
    barExpect(full + 0, BIAS_B);
    tma3(su(smem) + rl.tmaSlot * BIAS_B, &p.mb, full + 0, 0, rl.tmaCoord * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (!rl.active) return;

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    if (bPre0 && s == 0 && t == 0) return;
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    if (rl.tmaKind == 1) {
      barExpect(full + s, BIAS_B);
      tma3(st + rl.tmaSlot * BIAS_B, &p.mb, full + s, t * BK, rl.tmaCoord * BQ, h);
    } else if (rl.tmaKind == 2) {
      barExpect(full + s, Q_B + VT_RAW);
      const uint32_t kDst = st + kvBaseOff + rl.tmaSlot * KV_B;
      if constexpr (QK8) {
        tma3(kDst, &p.mq32, full + s, 1024 + h * 64, t * BK, rl.tmaCoord);
      } else {
        tma3(kDst,        &p.mq32, full + s, Wd + h * D,      t * BK, rl.tmaCoord);
        tma3(kDst + PL32, &p.mq,   full + s, Wd + h * D + 32, t * BK, rl.tmaCoord);
      }
      tma3(st + L::FRONT + rl.tmaSlot * VT_SLAB + 512, &p.mvt, full + s, 0, t * 24, rl.tmaCoord * p.heads + h);
    } else {
      barArrive(full + s);
    }
  };
  if (wgLead) {
    const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
    barExpect(qFull, Q_B);
    if constexpr (QK8) {
      tma3(qDst, &p.mq32, qFull, h * 64, rl.qt * BQ, rl.row);
    } else {
      tma3(qDst,        &p.mq32, qFull, h * D,      rl.qt * BQ, rl.row);
      tma3(qDst + PL32, &p.mq,   qFull, h * D + 32, rl.qt * BQ, rl.row);
    }
  }
  issueStage(0, 0);
  issueStage(1, 1);
  barWait(qFull, 0);

  const float qs = p.scale * LOG2E;
  const int ql = warp * 16 + g;
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  if constexpr (!QK8) {
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
    half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
    }
    {
      const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  const uint32_t bOffStage = (uint32_t)rl.bIdx * BIAS_B;
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kvBaseOff + (uint32_t)rl.sIdx * KV_B, 0);
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd0 = __shfl_sync(~0u, ((su(smem) + L::FRONT + (uint32_t)rl.sIdx * VT_SLAB) >> 4) & 0x3fffu, 0);

  uint32_t acc[14];
#pragma unroll
  for (int i = 0; i < 14; ++i) acc[i] = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;

  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    uint32_t S[keys / 4];
    barWait(full + cs, cph);
    const uint32_t bS = su(smem) + cStOff + bOffStage;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = keys / 8 - 2;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint32_t k64Lo = kd64_0 + cSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    if constexpr (QK8) {
      if constexpr (keys == 16) { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0); mmaS8_48_SS(S, dq1, dk1); }
      else { mmaS8_SS(S, dq0, dk0); mmaS8_SS(S, dq1, dk1); }
    } else {
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
      if constexpr (keys == 16) { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2); }
      else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2); }
      else { mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2); }
    }
    wgCommit();
    if (t + 2 < tiles) {
      int ns = cs + 2; if (ns >= NST) ns -= NST;
      if (t >= 1) barWait(empty + ns, ((t + 2) / NST - 1) & 1);
      issueStage(ns, t + 2);  // #627b: behind the QK wait
    }
    wgWait0(); fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    const uint32_t vLo = vd0 + cSD;
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit(); wgWait0(); fenceR14(acc);
    if (lane == 0) barArrive(empty + cs);
    if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
  };
  doStep(0, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 2; ++t)
    doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  if (wgLead) {
    barWait(empty + 1, 0);
    barExpect(full + 1, KV_B);
    tma3(su(smem) + L::STAGE + (uint32_t)wg * KV_B, &p.mg, full + 1, 3 * Wd + h * D, rl.qt * BQ, rl.row);
  }
  doStep(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  const int q0 = rl.qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
      ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
    atomicExch(&fl90::LF_FL_PVOVF, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
  const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  barWait(full + 1, 1);
  const half* Gs = reinterpret_cast<const half*>(smem + L::STAGE + (uint32_t)wg * KV_B);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
      const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
      const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA));
      const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB));
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
    }
  } else {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c0);
    }
  }
#endif
}

struct R3VtParams : R2TailParams {
  CUtensorMap mvt;
  float vtScale;
};

struct LayR3VT {
  static constexpr int R = 3, NST = 3, THREADS = R * 128;
  static constexpr int BIAS_T = LayR3W::BIAS_T, PL32_T = LayR3W::PL32_T, KV_T = LayR3W::KV_T;
  static constexpr int FRONT = R * BIAS_B + KV_B;                // 30,720 B (3 bias + 1 K)
  static constexpr int STAGE = 34816;                            // 34 * 1024 (1024-aligned! FRONT + VT_SLAB = 34,304 <= 34,816)
  static_assert((STAGE & 1023) == 0 && FRONT + VT_SLAB <= STAGE, "LayR3VT stage");
  static constexpr int QGS = 2 * STAGE;                          // Q in slot 2 (18,432 <= FRONT = 30,720 -> never touches ONES!)
  static constexpr int BARS = NST * STAGE;                       // 104,448 B
  static constexpr int BYTES = BARS + 64;                        // 104,512 B (x2 + 2 KB = 211 KiB <= 228 KiB -> 2 CTAs/SM!)
};
static_assert(LayR3VT::BYTES * 2 <= 232448, "LayR3VT 2 CTAs/SM");

template <bool E8>
__global__ void __launch_bounds__(384, 2) tok90R3_pv8tK(const __grid_constant__ R3VtParams p) {
#if LF_FL90
  using L = LayR3VT;
  constexpr int R = L::R, NST = L::NST, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + NST;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int qg0 = (blockIdx.z == 0 ? 0 : (blockIdx.z == 1 ? 3 : 5));
  const int actWgs = (blockIdx.z > 0) ? 2 : 3;
  const int q0 = (qg0 + wg) * BQ;
  const bool bPre = p.biasPre;

  for (int s = 0; s < NST; ++s) {
    if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT)[tid] = 0x20202020u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  const uint32_t stageTx = (uint32_t)(actWgs * BIAS_B + KV_B + VT_RAW);
  auto issueFullS = [&](int t, int s, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)s * L::STAGE;
    if (needBias) {
      barExpect(full + s, stageTx);
      tma3(st,          &p.mb, full + s, t * BK, qg0 * BQ,       h);
      tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
      if (actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, (qg0 + 2) * BQ, h);
    }
    tma3(st + R * BIAS_B,        &p.mq32, full + s, Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + PL32, &p.mq,   full + s, Wd + h * D + 32, t * BK, row);
    tma3(st + L::FRONT + 512,    &p.mvt,  full + s, 0,               t * 24, row * p.heads + h);
  };
  auto issueTailS = [&](int s) {
    const uint32_t st = su(smem) + (uint32_t)s * L::STAGE;
    barExpect(full + s, (uint32_t)(actWgs * L::BIAS_T + L::KV_T + VT_RAW));
    tma3(st,             &p.mbT,   full + s, 6 * BK, qg0 * BQ,       h);
    tma3(st + L::BIAS_T, &p.mbT,   full + s, 6 * BK, (qg0 + 1) * BQ, h);
    if (actWgs == 3) tma3(st + 2 * L::BIAS_T, &p.mbT, full + s, 6 * BK, (qg0 + 2) * BQ, h);
    tma3(st + R * L::BIAS_T,             &p.mq32T, full + s, Wd + h * D,      6 * BK, row);
    tma3(st + R * L::BIAS_T + L::PL32_T, &p.mqT,   full + s, Wd + h * D + 32, 6 * BK, row);
    tma3(st + L::FRONT + 512,            &p.mvt,   full + s, 0,               6 * 24, row * p.heads + h);
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) barInit(full + s, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t st = su(smem) + (uint32_t)t * L::STAGE;
        barExpect(full + t, stageTx);
        tma3(st,          &p.mb, full + t, t * BK, qg0 * BQ,       h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
        if (actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, (qg0 + 2) * BQ, h);
      }
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (wg >= actWgs) return;
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(actWgs * KV_B));
    tma3(su(smem) + L::QGS,        &p.mg, qFull, h * D, qg0 * BQ,       row);
    tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
    if (actWgs == 3) tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 2) * BQ, row);
    issueFullS(0, 0, !bPre);
    issueFullS(1, 1, !bPre);
  }
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("bar.sync 1, %0;\n" :: "r"(actWgs * 128) : "memory");
  if (tid == 0) issueFullS(2, 2, true);

  uint32_t acc[14];
#pragma unroll
  for (int i = 0; i < 14; ++i) acc[i] = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);

  auto pv8t = [&](auto& S, uint32_t vLo, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys == 64) {
      p8[2] = ex2_e4m3_pack4(S[4], S[6], b0);   p8[3] = ex2_e4m3_pack4(S[5], S[7], b1);
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else {
      p8[2] = 0u; p8[3] = 0u; p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u;
    }
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit(); wgWait0(); fenceR14(acc);
  };

  auto stepFull = [&](int t, auto firstTag) __attribute__((always_inline)) {
    const int s = t % 3;
    barWait(full + s, (uint32_t)((t / 3) & 1));
    const uint32_t st = su(smem) + (uint32_t)s * L::STAGE;
    const uint32_t bS = st + wg * BIAS_B, kS = st + R * BIAS_B;
    uint32_t S[16];
#pragma unroll
    for (int nb = 0; nb < 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    wgCommit(); wgWait0(); fenceR(S);
    pv8t(S, ((st + L::FRONT) >> 4) & 0x3fffu, std::integral_constant<int, 64>{}, firstTag);
    if (t <= 4) {
      asm volatile("bar.sync 1, %0;\n" :: "r"(actWgs * 128) : "memory");
      if (tid == 0) {
        if (t <= 2) issueFullS(t + 3, s, true);
        else if (t == 3) issueTailS(0);
        else {
          barExpect(gFull, (uint32_t)(actWgs * KV_B));
          tma3(su(smem) + L::STAGE,        &p.mg, gFull, 3 * Wd + h * D, qg0 * BQ,       row);
          tma3(su(smem) + L::STAGE + KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
          if (actWgs == 3) tma3(su(smem) + L::STAGE + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
        }
      }
    }
  };
  stepFull(0, std::integral_constant<int, 1>{});
#pragma unroll 1
  for (int t = 1; t < 6; ++t) stepFull(t, std::integral_constant<int, 0>{});
  barWait(full + 0, 0);
  {
    const uint32_t st = su(smem), bS = st + wg * L::BIAS_T, kS = st + R * L::BIAS_T;
    uint32_t S3[4];
    ldsm4x(S3, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
    const int jg = 6 * BK + tig * 2;
    if (jg >= n) { S3[0] = (S3[0] & 0xFFFF0000u) | 0xFC00u; S3[1] = (S3[1] & 0xFFFF0000u) | 0xFC00u; }
    if (jg + 1 >= n) { S3[0] = (S3[0] & 0xFFFFu) | 0xFC000000u; S3[1] = (S3[1] & 0xFFFFu) | 0xFC000000u; }
    fenceR(S3); wgFence();
    const uint64_t dk64 = desc64(kS);
    mmaSTail(S3, qa[0], dk64); mmaSTail(S3, qa[1], dk64 + 2ull); mmaSTail(S3, qa[2], desc32(kS + L::PL32_T));
    wgCommit(); wgWait0(); fenceR(S3);
    pv8t(S3, ((st + L::FRONT) >> 4) & 0x3fffu, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
  }

  const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
      ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
    atomicExch(&fl90::LF_FL_PVOVF, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
  const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;

  barWait(gFull, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(L::STAGE + wg * KV_B);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  asm volatile("bar.sync 1, %0;\n" :: "r"(actWgs * 128) : "memory");
  half* Ys = reinterpret_cast<half*>(smem + 2 * L::STAGE + wg * KV_B) + (size_t)warp * 16 * D;
  if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(asH2(ga[et])));
      const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(asH2(gb[et])));
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = yB;
      }
    }
  } else {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      }
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c0 ^ ((r & 4) << 1)));
    }
  }
#endif
}

inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid) {
  R3VtParams pv{};
  static_cast<R2TailParams&>(pv) = pt;
  const int nT64 = (pt.n + BK - 1) / BK;
  pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                   { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)((size_t)pt.rows * (size_t)pt.heads) },
                   { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                   { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(pt.n));
  pv.vtScale = TOK90_VT8_SCALE;
  auto go = [&](auto e8Tag) {
    auto k = tok90R3_pv8tK<decltype(e8Tag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR3VT::BYTES));
      CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      ready = true;
    }
    pdlLaunch(k, grid, dim3(LayR3VT::THREADS), (size_t)LayR3VT::BYTES, pv);
  };
  if (pv.e8 > 0.f) go(std::true_type{});
  else             go(std::false_type{});
}

// ---- ChatGPT #354 SW128 {48,64,5} + untouched ONES holes + single m64n56k16 / m64n48k16 WGMMA! ----
struct Lay5s2q {
  static constexpr int NB = 3;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;                              // 64 rows x 128 B SW128
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 24,576 B (24 KiB, offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (40 KiB, 1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B (30 KiB box bytes!)
  static constexpr int KV_OFF = BIAS_RING;                           // 24,576 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 147,456 B
  static constexpr int QONLY = 2 * KV_SLOT;                          // 81,920 B (Q0 + Q1, 40 KiB each!)
  static constexpr int BARS = Q_OFF + QONLY;                         // 229,376 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 230,520 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;                            // 768 thr (5x88 + 1x40 = 61,440 == 768x80 CTA pool)
};
static_assert(Lay5s2q::BYTES <= 232448, "Lay5s2q #354 smem");

template <bool E8, int LAST_W, bool PV_HACC = true, int AP_MODE = 2, bool OPT = true>
__global__ void __launch_bounds__(Lay5s2q::THREADS, 1) tok90_5s2qK(const __grid_constant__ Params p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = (AP_MODE >= 2);
  constexpr bool C468 = (AP_MODE == 4);
  constexpr bool ONE_FENCE = C468;
  static_assert(!APPROX || PV_HACC, "tok90_5s2qK APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay5s2q;
  constexpr bool BS = !C468;
  constexpr int NB = L::NB, NKV = L::NKV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s2qK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, qPairs = (QT + 1) / 2, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  const int item = (int)blockIdx.x;
  const bool isSpill = C468 && (item >= 128);
  const int hReg = C468 ? (item >> 3) : (item / qPairs);
  const int bReg = C468 ? (item & 7) : 0;
  // Register-only bit-packed sameQ #468 v3 table (ZERO LDG, verified 64/64 unique per head + (12,4) spill):
  uint64_t cfg468 = 0ull; uint32_t meta468 = 0u;
  if constexpr (C468) {
    switch (bReg) {
      case 0: cfg468 = 0x491900211680200ull; meta468 = 0x02c2u; break;
      case 1: cfg468 = 0x0239126922128c1ull; meta468 = 0x0747u; break;
      case 2: cfg468 = 0x6d44942148c3443ull; meta468 = 0x038eu; break;
      case 3: cfg468 = 0x915904226695215ull; meta468 = 0x0753u; break;
      case 4: cfg468 = 0x917906697217686ull; meta468 = 0x039au; break;
      case 5: cfg468 = 0x499908219688208ull; meta468 = 0x02e2u; break;
      case 6: cfg468 = 0x02b91a69a21a8c9ull; meta468 = 0x0767u; break;
      default: cfg468 = 0x6dc49c21c8cb44bull; meta468 = 0x03aeu; break;
    }
  }
  const int nBias468 = (int)(meta468 & 3u);
  const int qMin = (int)((meta468 >> 2) & 15u);

  // Prefill permanent 1/256 ONES (0x1c001c00) into logical cols [48, 56) (SW128 chunk c=6) of ALL 3x5 KV planes!
  if constexpr (ONES) {
    for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3;
      const int r = (idx >> 2) & 63;
      const int sp = idx >> 8; // 0..14 (slot * 5 + plane)
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    if constexpr (C468) {
      if (isSpill) {
        barInit(bFull + 0, 1); barInit(bEmpty + 0, 16);
        for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 16); }
      } else {
        for (int j = 0; j < nBias468; ++j) {
          const int bc = (int)((meta468 >> (6 + 2 * j)) & 3u);
          barInit(bFull + j, 1); barInit(bEmpty + j, 4 * bc);
        }
        for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
      }
    } else {
      for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, BS ? 12 : 20); }
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (item >= p.items) return;
  const int h = C468 ? (isSpill ? ((item - 128) * 4 + wg) : hReg) : (item / qPairs);
  const int loc = item - h * qPairs;
  const int qt0 = loc * 2, qt1 = (qt0 + 1 < QT) ? (qt0 + 1) : qt0;
  const bool hasQ1 = (qt0 + 1 < QT);

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      if constexpr (C468) {
        uint32_t ku = 0; int ks = 0; uint32_t kph = 0;
        auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
        if (isSpill) {
          const int baseH = (item - 128) * 4;
          barExpect(qFull, 4 * KV_B);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            tma3(qg + (uint32_t)j * L::PLANE128, &p.mq, qFull, (baseH + j) * D, 12 * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, 4 * KV_B);
            const uint32_t kBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              tma3(kBase + (uint32_t)j * L::PLANE128, &p.mq, kvFull + ks, Wd + (baseH + j) * D, t * BK, 4);
            advK();
            if (t > 0) barWait(bEmpty + 0, (uint32_t)((t - 1) & 1));
            barExpect(bFull + 0, 4 * BIAS_B);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t bDst = (j < 3) ? (su(smem) + (uint32_t)j * BIAS_B) : (su(smem) + L::Q_OFF + 4u * L::PLANE128);
              tma3(bDst, &p.mb, bFull + 0, t * BK, 12 * BQ, baseH + j);
            }
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, 4 * KV_B);
            const uint32_t vBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              tma3(vBase + (uint32_t)j * L::PLANE128, &p.mq, kvFull + ks, 2 * Wd + (baseH + j) * D, t * BK, 4);
            advK();
          }
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g0Full, 4 * KV_B);
          const uint32_t gBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            tma3(gBase + (uint32_t)j * KV_B, &p.mg, g0Full, 3 * Wd + (baseH + j) * D, 12 * BQ, 4);
        } else {
          barExpect(qFull, 8 * KV_B);
#pragma unroll
          for (int w = 0; w < 5; ++w) {
            const uint32_t e = (uint32_t)((cfg468 >> (12 * w)) & 0xfffu);
            const int qw = (int)(e & 15u), s0 = (int)((e >> 6) & 7u), s1 = (int)((e >> 9) & 7u);
            tma3(qg + (uint32_t)w * L::PLANE128, &p.mq, qFull, hReg * D, qw * BQ, s0);
            if (w < 3)
              tma3(qg + L::KV_SLOT + (uint32_t)w * L::PLANE128, &p.mq, qFull, hReg * D, qw * BQ, s1);
          }
          for (int t = 0; t < tiles; ++t) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, L::KV_TX);
            tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + hReg * D, t * BK, 0);
            advK();
            for (int j = 0; j < nBias468; ++j) {
              if (t > 0) barWait(bEmpty + j, (uint32_t)((t - 1) & 1));
              barExpect(bFull + j, BIAS_B);
              tma3(su(smem) + (uint32_t)j * BIAS_B, &p.mb, bFull + j, t * BK, (qMin + j) * BQ, hReg);
            }
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, L::KV_TX);
            tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + hReg * D, t * BK, 0);
            advK();
          }
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g0Full, 5 * KV_B);
          const uint32_t g0Base = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
          for (int w = 0; w < 5; ++w) {
            const uint32_t e = (uint32_t)((cfg468 >> (12 * w)) & 0xfffu);
            tma3(g0Base + (uint32_t)w * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, (int)(e & 15u) * BQ, (int)((e >> 6) & 7u));
          }
          advK();
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g1Full, 3 * KV_B);
          const uint32_t g1Base = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
          for (int w = 0; w < 3; ++w) {
            const uint32_t e = (uint32_t)((cfg468 >> (12 * w)) & 0xfffu);
            tma3(g1Base + (uint32_t)w * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, (int)(e & 15u) * BQ, (int)((e >> 9) & 7u));
          }
        }
        return;
      }
      // 2 single {48,64,5} SW128 boxes for Q0 & Q1 (was 20 requests!)
      barExpect(qFull, 2 * L::KV_TX);
      tma3(qg,             &p.mq32, qFull, h * D, qt0 * BQ, 0);
      tma3(qg + L::KV_SLOT,&p.mq32, qFull, h * D, qt1 * BQ, 0);

      uint32_t bu = 0, ku = 0;
      int bs = 0; uint32_t bph = 0;
      int ks = 0; uint32_t kph = 0;
      auto advB = [&]() __attribute__((always_inline)) { ++bu; if (++bs == NB) { bs = 0; bph ^= 1u; } };
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };

      for (int t = 0; t < tiles; ++t) {
        // 1x {48,64,5} SW128 box for K (30 KiB in 40 KiB slot, holes [48,64) untouched!)
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        if constexpr (BS) {
          if (t > 0) barWait(bEmpty + 0, (uint32_t)((t - 1) & 1));
          barExpect(bFull + 0, BIAS_B);
          tma3(su(smem) + 0u, &p.mb, bFull + 0, t * BK, qt0 * BQ, h);
          if (t > 0) barWait(bEmpty + 1, (uint32_t)((t - 1) & 1));
          barExpect(bFull + 1, BIAS_B);
          tma3(su(smem) + (uint32_t)BIAS_B, &p.mb, bFull + 1, t * BK, qt1 * BQ, h);
        } else {
          // B0
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt0 * BQ, h);
          advB();
          // B1
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt1 * BQ, h);
          advB();
        }
        // 1x {48,64,5} SW128 box for V (holes [48,56) hold permanent ONES!)
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
      }
      // GTMA: 2x {48,64,5} SW_NONE 30 KiB boxes into first two released 40 KiB KV slots (no future V!)
      barWait(kvEmpty + ks, kph ^ 1u);
      barExpect(g0Full, L::KV_TX);
      tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
      advK();
      if (hasQ1) {
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(g1Full, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  if constexpr (C468) { if (isSpill && wg == 4) return; }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t e468 = (uint32_t)((cfg468 >> (12 * wg)) & 0xfffu);
  const int qA468 = isSpill ? 12 : (int)(e468 & 15u);
  const bool hasB468 = !isSpill && (wg < 3);
  const int bjA468 = isSpill ? 0 : (int)((e468 >> 4) & 3u);
  const uint32_t bOffA468 = isSpill ? ((wg < 3) ? ((uint32_t)wg * BIAS_B) : ((uint32_t)L::Q_OFF + 4u * L::PLANE128)) : ((uint32_t)bjA468 * BIAS_B);
  const int sA468 = isSpill ? 4 : (int)((e468 >> 6) & 7u);
  const int sB468 = isSpill ? 4 : (int)((e468 >> 9) & 7u);
  const int kvPlaneA468 = isSpill ? wg : sA468;
  const int kvPlaneB468 = isSpill ? wg : sB468;
  const int tqA = BS ? ((wg == 2 || wg == 3) ? 1 : 0) : 0;
  const int tqB = BS ? ((wg >= 2) ? 1 : 0) : 1;
  const int sA  = C468 ? kvPlaneA468 : (BS ? ((wg == 4) ? 4 : ((wg & 1) ? 2 : 0)) : wg);
  const int sB  = C468 ? kvPlaneB468 : (BS ? ((wg == 4) ? 4 : (sA + 1)) : wg);
  const bool sameQ = BS && (wg < 4);
  const uint32_t kdA_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + sA * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t kdB_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + sB * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t qABaseU = smBase + (uint32_t)(L::Q_OFF + (C468 ? 0 : tqA) * L::KV_SLOT + (C468 ? wg : sA) * L::PLANE128);
  const uint32_t qBBaseU = smBase + (uint32_t)(L::Q_OFF + (C468 ? 1 : tqB) * L::KV_SLOT + (C468 ? wg : sB) * L::PLANE128);
  const uint64_t dqA_0 = D128_HI | (uint64_t)((qABaseU >> 4) & 0x3fffu);
  const uint64_t dqB_0 = D128_HI | (uint64_t)((qBBaseU >> 4) & 0x3fffu);
  const int qOffA = C468 ? (qA468 * BQ) : ((tqA ? qt1 : qt0) * BQ);
  const int qOffB = C468 ? (qA468 * BQ) : ((tqB ? qt1 : qt0) * BQ);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qp0 = smem + L::Q_OFF + wg * L::PLANE128;
  uint8_t* qp1 = qp0 + L::KV_SLOT;
  // Each WG owns its own 8,192 B Q0 plane (>= 4 * 1536 = 6,144 B!) for Ys epilogue!
  half* Ys = reinterpret_cast<half*>(qp0 + warp * 1536);

  barWait(qFull, 0);
  auto scaleQ128 = [&](uint8_t* qp) __attribute__((always_inline)) {
    const int ltid = tid & 127;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int sec = ltid + 128 * j;
      const int r = sec / 6, c = sec - r * 6;
      const int pChunk = c ^ (r & 7);
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  };
  scaleQ128(qp0);
  if (!C468 || hasB468) scaleQ128(qp1);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if constexpr (BS) asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<PV_HACC, ONES> acc0, acc1; acc0.zero(); acc1.zero();
  float l0a = 0.f, l1a = 0.f, l0b = 0.f, l1b = 0.f;
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{};
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{};
  uint32_t metaOwner = 0u, peaksOwner = asU32(__float2half2_rn(-INFINITY)), ovfPack = 0u;
  int cbs = 0; uint32_t cbph = 0u;
  int cks = 0; uint32_t ckph = 0u;
  auto advCB = [&]() __attribute__((always_inline)) { if (++cbs == NB) { cbs = 0; cbph ^= 1u; } };
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

  auto loadBiasAddr = [&](uint32_t bOff, int bBar, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bBar, bph);
    const uint32_t bS = smBase + bOff;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bBar);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB) __attribute__((always_inline)) {
    loadBiasAddr((uint32_t)bs * BIAS_B, bs, bph, t, S, keysTag, lastTag, relB);
  };
  auto runQKSlot = [&](uint64_t qa0, uint32_t kdBase, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kdBase + kSD);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qa0, dk0); mmaSTail_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qa0, dk0); mmaSHalf_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qa0, dk0);   mmaS48_SS(S, qa0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else                           { mmaS_SS(S, qa0, dk0);     mmaS_SS(S, qa0 + 2ull, dk0 + 2ull);     mmaS_SS(S, qa0 + 4ull, dk0 + 4ull); }
    wgCommit();
  };
  auto loadBiasQK = [&](int slot, int t, uint32_t kSD, int ksWait, uint32_t kphWait, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    const int bs = cbs; const uint32_t bph = cbph; advCB();
    loadBiasSlot(bs, bph, t, S, keysTag, lastTag, true);
    if constexpr (OPT) { if (ksWait >= 0) barWait(kvFull + ksWait, kphWait); }
    runQKSlot((slot == 0) ? dqA_0 : dqB_0, (slot == 0) ? kdA_0 : kdB_0, kSD, S, keysTag);
  };
  auto doSoftPVPlain = [&](uint32_t v128Lo, int vsWait, uint32_t vphWait, auto& S, TokPvAcc<PV_HACC, ONES>& acc, __half2& peaks, __half2& threshold,
                           float& l0, float& l1, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
      z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
      z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
      z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      if constexpr (OPT) { if (kk == 0 && vsWait >= 0) barWait(kvFull + vsWait, vphWait); }
      wgFence();
      const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
      asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                   : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                     "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                     "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                   : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
    }
    wgCommit();
    float p0, p1;
    if constexpr (keys == 16) { const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
    else if constexpr (keys == 32) { const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1])); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
    else if constexpr (keys == 48) {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    } else {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };
  auto doSoftPVS192 = [&](int slot, int qOff, uint32_t v128Lo, int vsWait, uint32_t vphWait, auto& S, TokPvAcc<PV_HACC, ONES>& acc, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    const __half2 thresh = asH2(__shfl_sync(~0u, metaOwner, slot, 4));
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh)))) {
      const __half2 peaks = asH2(__shfl_sync(~0u, peaksOwner, slot, 4));
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew);
      const int i0 = qOff + ql, i1 = i0 + 8;
      if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
        if (i0 < n) { ovfPack |= (slot == 0 ? 0x00008000u : 0x00004000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
        if (i1 < n) { ovfPack |= (slot == 0 ? 0x80000000u : 0x40000000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      const __half2 kLow = __float2half2_rn(-8192.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
            : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        acc.scaleH(__low2half2(sch), __high2half2(sch));
      }
      const uint32_t newTh = asU32(__halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f)));
      uint32_t newBf;
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(newBf) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
      if (tig == slot) { peaksOwner = asU32(uNew); metaOwner = newTh; }
      if (tig == slot + 2) metaOwner = newBf;
    }
    const uint32_t bfU = __shfl_sync(~0u, metaOwner, slot + 2, 4);
    const uint32_t b0 = asU32(__low2half2(asH2(bfU)));
    const uint32_t b1 = asU32(__high2half2(asH2(bfU)));
    acc.fence();
    if constexpr (ONE_FENCE) {
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = fl90::ex2h2Fold192s(z[0], b0);
        z[1] = fl90::ex2h2Fold192s(z[1], b1);
        z[2] = fl90::ex2h2Fold192s(z[2], b0);
        z[3] = fl90::ex2h2Fold192s(z[3], b1);
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      }
      if (vsWait >= 0) barWait(kvFull + vsWait, vphWait);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
        if constexpr (ONES) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                         "+r"(acc.ol[0]), "+r"(acc.ol[1])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
    } else {
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = fl90::ex2h2Fold192s(z[0], b0);
        z[1] = fl90::ex2h2Fold192s(z[1], b1);
        z[2] = fl90::ex2h2Fold192s(z[2], b0);
        z[3] = fl90::ex2h2Fold192s(z[3], b1);
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        if (kk == 0 && vsWait >= 0) barWait(kvFull + vsWait, vphWait);
        wgFence();
        if constexpr (ONES) {
          const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
          asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                       : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                         "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                         "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                         "+r"(acc.ol[0]), "+r"(acc.ol[1])
                       : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
        }
      }
      wgCommit();
    }
  };
  auto doQ = [&](int slot, int bs, uint32_t bph, bool relB, int t, int qOff, uint64_t qa0, uint32_t kdBase,
                 uint32_t kSD, uint32_t vSD, int ksWait, uint32_t kphWait, int ksRel, int vsWait, uint32_t vphWait,
                 TokPvAcc<PV_HACC, ONES>& acc, __half2& peaks, __half2& threshold,
                 float& l0, float& l1, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    uint32_t S[keys / 4];
    loadBiasSlot(bs, bph, t, S, keysTag, lastTag, OPT && relB);
    if constexpr (OPT) { if (ksWait >= 0) barWait(kvFull + ksWait, kphWait); }
    runQKSlot(qa0, kdBase, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    if (!OPT && relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if (ksRel >= 0 && lane == 0) barArrive(kvEmpty + ksRel);
    if constexpr (S192) {
      doSoftPVS192(slot, qOff, kdBase + vSD, vsWait, vphWait, S, acc, keysTag, firstTag);
      wgWait0(); fenceR(S); acc.fence();
      return;
    }
    if constexpr (!OPT) { if (vsWait >= 0) barWait(kvFull + vsWait, vphWait); }
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb])); x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1])); }
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX>(both, peaks, threshold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t v128Lo = kdBase + vSD;
    __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[0]), p0h)));
      z[1] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[1]), p1h)));
      z[2] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[2]), p0h)));
      z[3] = tokEx2h2<APPROX>(asU32(__hsub2(asH2(z[3]), p1h)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      if constexpr (OPT) { if (kk == 0 && vsWait >= 0) barWait(kvFull + vsWait, vphWait); }
      wgFence();
      const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
      asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
                   : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                     "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                     "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3])
                   : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
    }
    wgCommit();
    float p0, p1;
    if constexpr (keys == 16) { const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
    else if constexpr (keys == 32) { const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1])); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
    else if constexpr (keys == 48) {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    } else {
      const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
    wgWait0(); fenceR(S); acc.fence();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    if constexpr (C468) {
      const uint32_t bph = (uint32_t)(t & 1);
      if constexpr (!OPT) barWait(kvFull + kSlot, kPh);
      if (hasB468) {
        uint32_t S0[keys / 4], S1[keys / 4];
        loadBiasSlot(bjA468, bph, t, S0, keysTag, lastTag, true);
#pragma unroll
        for (int i = 0; i < keys / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
        if constexpr (OPT) barWait(kvFull + kSlot, kPh);
        runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
        runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S0);
        doSoftPVS192(0, qOffA, kdA_0 + vSD, vSlot, vPh, S0, acc0, keysTag, firstTag);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S1);
        if (lane == 0) barArrive(kvEmpty + kSlot);
        doSoftPVS192(1, qOffB, kdB_0 + vSD, -1, 0u, S1, acc1, keysTag, firstTag);
        wgWait0(); fenceR(S0); fenceR(S1); acc0.fence(); acc1.fence();
        if (lane == 0) barArrive(kvEmpty + vSlot);
      } else {
        uint32_t S0[keys / 4];
        loadBiasAddr(bOffA468, bjA468, bph, t, S0, keysTag, lastTag, true);
        if constexpr (OPT) barWait(kvFull + kSlot, kPh);
        runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
        wgWait0(); fenceR(S0);
        if (lane == 0) barArrive(kvEmpty + kSlot);
        doSoftPVS192(0, qOffA, kdA_0 + vSD, vSlot, vPh, S0, acc0, keysTag, firstTag);
        wgWait0(); fenceR(S0); acc0.fence();
        if (lane == 0) barArrive(kvEmpty + vSlot);
      }
      return;
    }
    if constexpr (decltype(lastTag)::value == 0 && (!S192 || LAST_W < 64)) {
      uint32_t S0[keys / 4], S1[keys / 4];
      if constexpr (!OPT) barWait(kvFull + kSlot, kPh);
      if constexpr (BS) {
        const uint32_t bph = (uint32_t)(t & 1);
        if (sameQ) {
          loadBiasSlot(tqA, bph, t, S0, keysTag, lastTag, true);
#pragma unroll
          for (int i = 0; i < keys / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
          if constexpr (OPT) barWait(kvFull + kSlot, kPh);
          runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
          runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
        } else {
          loadBiasSlot(0, bph, t, S0, keysTag, lastTag, true);
          if constexpr (OPT) barWait(kvFull + kSlot, kPh);
          runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
          loadBiasSlot(1, bph, t, S1, keysTag, lastTag, true);
          runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
        }
      } else {
        loadBiasQK(0, t, kSD, kSlot, kPh, S0, keysTag, lastTag);
        loadBiasQK(1, t, kSD, -1,    0u,  S1, keysTag, lastTag);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S0);
      if constexpr (S192) doSoftPVS192(0, qOffA, kdA_0 + vSD, vSlot, vPh, S0, acc0, keysTag, firstTag);
      else {
        if constexpr (!OPT) barWait(kvFull + vSlot, vPh);
        doSoftPVPlain(kdA_0 + vSD, vSlot, vPh, S0, acc0, peaks0, thresh0, l0a, l1a, keysTag, firstTag);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S1);
      if (lane == 0) barArrive(kvEmpty + kSlot);
      if constexpr (S192) doSoftPVS192(1, qOffB, kdB_0 + vSD, -1, 0u, S1, acc1, keysTag, firstTag);
      else                doSoftPVPlain(kdB_0 + vSD, -1, 0u, S1, acc1, peaks1, thresh1, l0b, l1b, keysTag, firstTag);
      wgWait0(); fenceR(S0); fenceR(S1); acc0.fence(); acc1.fence();
      if (lane == 0) barArrive(kvEmpty + vSlot);
    } else {
      if constexpr (!OPT) barWait(kvFull + kSlot, kPh);
      if constexpr (BS) {
        const uint32_t bph = (uint32_t)(t & 1);
        doQ(0, tqA, bph, !sameQ, t, qOffA, dqA_0, kdA_0, kSD, vSD, kSlot, kPh, -1,    vSlot, vPh, acc0, peaks0, thresh0, l0a, l1a, keysTag, firstTag, lastTag);
        doQ(1, tqB, bph, true,   t, qOffB, dqB_0, kdB_0, kSD, vSD, -1,    0u,  kSlot, -1,    0u,  acc1, peaks1, thresh1, l0b, l1b, keysTag, firstTag, lastTag);
      } else {
        const int bs0 = cbs; const uint32_t bp0 = cbph; advCB();
        doQ(0, bs0, bp0, true, t, qOffA, dqA_0, kdA_0, kSD, vSD, kSlot, kPh, -1,    vSlot, vPh, acc0, peaks0, thresh0, l0a, l1a, keysTag, firstTag, lastTag);
        const int bs1 = cbs; const uint32_t bp1 = cbph; advCB();
        doQ(1, bs1, bp1, true, t, qOffB, dqB_0, kdB_0, kSD, vSD, -1,    0u,  kSlot, -1,    0u,  acc1, peaks1, thresh1, l0b, l1b, keysTag, firstTag, lastTag);
      }
      if (lane == 0) barArrive(kvEmpty + vSlot);
    }
  };
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  if constexpr (BS) asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, TokPvAcc<PV_HACC, ONES>& acc, __half2 peaks, uint32_t ovfBad, float l0, float l1) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    acc.checkOvf(ovfBad, i0, i1, n);
    if constexpr (ONES) {
      acc.loadL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n);
    const float invNum = (E8 ? p.e8 : 1.f) * ((S192 && !ONES) ? 256.f : 1.f);
    const float inv0 = invNum / l0, inv1 = invNum / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks; advCK();
  const int gs1 = cks;
  const __half2 outP0 = S192 ? asH2(__shfl_sync(~0u, peaksOwner, 0, 4)) : peaks0;
  const __half2 outP1 = S192 ? asH2(__shfl_sync(~0u, peaksOwner, 1, 4)) : peaks1;
  const uint32_t outO0 = S192 ? (ovfPack & 0x80008000u) : 0u;
  const uint32_t outO1 = S192 ? ((ovfPack << 1) & 0x80008000u) : 0u;
  if constexpr (C468) {
    barWait(g0Full, 0);
    writeOut(sA468, qA468 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, outP0, outO0, l0a, l1a);
    if (hasB468) {
      barWait(g1Full, 0);
      writeOut(sB468, qA468 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, outP1, outO1, l0b, l1b);
    }
  } else if constexpr (BS) {
    if (tqA == 0) {
      barWait(g0Full, 0);
      writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, outP0, outO0, l0a, l1a);
    } else if (hasQ1) {
      barWait(g1Full, 0);
      writeOut(sA, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sA * KV_B), acc0, outP0, outO0, l0a, l1a);
    }
    if (tqB == 0) {
      writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sB * KV_B), acc1, outP1, outO1, l0b, l1b);
    } else if (hasQ1) {
      if (tqA == 0) barWait(g1Full, 0);
      writeOut(sB, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sB * KV_B), acc1, outP1, outO1, l0b, l1b);
    }
  } else {
    barWait(g0Full, 0);
    writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, outP0, outO0, l0a, l1a);
    if (hasQ1) {
      barWait(g1Full, 0);
      writeOut(sB, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sB * KV_B), acc1, outP1, outO1, l0b, l1b);
    }
  }
#endif
}

// ---- Gemini + ChatGPT #348 ALL-SS 5s3q_pv8tK (8a L=1400, QT==22, 128 CTAs = 1 FULL WAVE, -43.3% staged bytes!) ----
// Layout: 4 rolling SW128 bias slots (32 KiB) + 2 x 48 KiB KV+VT slots (96 KiB, 1024-aligned!) + 15 SS Q tiles (90 KiB) = 218 KiB <= 227 KiB!
// Zero Q registers -> 58 live regs <= 88 regs -> ZERO C7512, ZERO hot spills! GTMA in dead KV/bias slots!
template <bool QK8 = false>
struct Lay5s3qVT {
  static constexpr int NB = 4;
  static constexpr int NKV = QK8 ? 3 : 2;
  static constexpr int Q_B = QK8 ? 4096 : KV_B;
  static constexpr int BIAS_RING = NB * BIAS_B;                   // 32,768 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * Q_B + 5 * VT_SLAB + 512;     // 49,152 B (f16) or 38,912 B (QK8), both 1024-aligned!
  static_assert((KV_SLOT & 1023) == 0, "Lay5s3qVT KV_SLOT 1024-aligned");
  static constexpr int KV_TX = 5 * Q_B + 5 * VT_RAW;              // 46,080 B (f16) or 35,840 B (QK8)
  static constexpr int KV_OFF = BIAS_RING;                        // 32,768 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;            // 131,072 B (f16) or 149,504 B (QK8)
  static constexpr int QONLY = 5 * 3 * Q_B;                       // 92,160 B (f16) or 61,440 B (QK8)
  static constexpr int BARS = Q_OFF + QONLY;                      // 223,232 B (f16) or 210,944 B (QK8)
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 1024; // <= 232,448 B
  static constexpr int THREADS = 6 * 128;                         // 768 thr (5x88 + 1x40 = 61,440 == 768x80 CTA pool)
};
static_assert(Lay5s3qVT<false>::BYTES <= 232448, "Lay5s3qVT<false> smem");
static_assert(Lay5s3qVT<true>::BYTES <= 232448, "Lay5s3qVT<true> smem");

template <bool E8, int LAST_W, bool W4 = false, bool QK8 = false, bool OPT = true>
__global__ void __launch_bounds__(Lay5s3qVT<QK8>::THREADS, 1) tok90_5s3q_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay5s3qVT<QK8>;
  constexpr int NB = L::NB, NKV = L::NKV, Q_B = L::Q_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s3q_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kvFull = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull  = kvEmpty + NKV;
  uint64_t* g0Full = qFull + 1;
  uint64_t* g1Full = g0Full + 1;
  uint64_t* g2Full = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int nPair = (QT == 16) ? 8 : ((QT == 13) ? 7 : ((3 - (QT % 3)) % 3));
  const int nTri = (QT == 16 || QT == 13) ? 0 : ((QT - 2 * nPair) / 3), perH = nTri + nPair;

  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  const bool isPair = (loc >= nTri);
  const int qt0 = isPair ? (nTri * 3 + (loc - nTri) * 2) : (loc * 3);
  const bool hasQ1 = (qt0 + 1 < QT);
  const int qt1 = hasQ1 ? (qt0 + 1) : qt0, qt2 = qt0 + 2;
  constexpr bool PAIR_ONLY = W4;
  const bool hasQ2 = !PAIR_ONLY && !isPair;
  const int nq = hasQ2 ? 3 : 2;
  constexpr bool BS = PAIR_ONLY;

  for (int s = 0; s < NKV; ++s) {
    for (int smp = 0; smp < 5; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::KV_OFF + s * L::KV_SLOT + 5 * Q_B + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    if constexpr (BS) {
      for (int s = 0; s < NB; ++s) {
        barInit(bFull + s, 1);
        const int cnt = hasQ2 ? ((s < 2) ? 8 : ((s == 2) ? 12 : 20)) : 12;
        barInit(bEmpty + s, cnt);
      }
    } else {
      for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, W4 ? 3 : 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, W4 ? 4 : 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #519 (ChatGPT, after ASTRA): the bias is made before the steps (p.biasPre): its first tile - the producer's first
  // request in both forms, slot 0 / bFull[0], (key tile 0, qt0, h) - is asked for before the PDL wait
  const bool bPre0 = p.biasPre;
  if (bPre0 && tid == 640) {
    barExpect(bFull, BIAS_B);
    tma3(su(smem), &p.mb, bFull, 0, qt0 * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    auto ldQ5 = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
      if constexpr (QK8) {
        tma3(dst, &p.mq32, qFull, h * 64, qt * BQ, s);
      } else {
        tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
        tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
      }
    };
    auto ldK5 = [&](uint32_t dst, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
      if constexpr (QK8) {
        tma3(dst, &p.mq32, bar, 1024 + h * 64, t * BK, s);
      } else {
        tma3(dst,        &p.mq32, bar, Wd + h * D,      t * BK, s);
        tma3(dst + PL32, &p.mq,   bar, Wd + h * D + 32, t * BK, s);
      }
    };
    if constexpr (W4) {
      const int pw = __shfl_sync(~0u, (tid >> 5) & 3, 0);
      const int qsBeg = (pw == 0) ? 0 : (pw + 1), qsEnd = (pw == 0) ? 2 : (pw + 2);
      if (pw == 0) {
        if ((tid & 31) == 0) {
          const uint32_t qg = su(smem) + L::Q_OFF;
          barExpect(qFull, (uint32_t)(2 * nq * Q_B));
          for (int s = 0; s < 2; ++s) {
            ldQ5(qg + (3 * s + 0) * Q_B, qt0, s);
            ldQ5(qg + (3 * s + 1) * Q_B, qt1, s);
            if (hasQ2) ldQ5(qg + (3 * s + 2) * Q_B, qt2, s);
          }
          uint32_t bu = 0;
          for (int t = 0; t < tiles; ++t) {
            for (int tq = 0; tq < nq; ++tq) {
              const int bs = (int)(bu & 3u);
              const uint32_t bph = (bu >> 2) & 1u;
              if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
              if (!(bPre0 && bu == 0)) {
                barExpect(bFull + bs, BIAS_B);
                tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt * BQ, h);
              }
              ++bu;
            }
          }
          uint32_t ku = (uint32_t)tiles;
          if (!hasQ2 && !QK8) {
            const uint32_t dst1 = su(smem) + L::Q_OFF;
            barExpect(g1Full, 5 * KV_B);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst1 + (3 * s + 2) * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
          }
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, 5 * KV_B);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst0 + s * KV_B, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, s);
          ++ku;
          if (hasQ2 || QK8) {
            const int gs1 = (int)(ku % (uint32_t)NKV);
            const uint32_t gph1 = (ku / (uint32_t)NKV) & 1u;
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs1, gph1 ^ 1u);
            const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT;
            barExpect(g1Full, 5 * KV_B);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst1 + s * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
          }
          if (hasQ2) {
            for (int i = 0; i < 4; ++i) {
              const uint32_t uSlot = bu - 4u + (uint32_t)i;
              barWait(bEmpty + (uSlot & 3u), (uSlot >> 2) & 1u);
            }
            const uint32_t dst2 = su(smem);
            barExpect(g2Full, 5 * KV_B);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst2 + s * KV_B, &p.mg, g2Full, 3 * Wd + h * D, qt2 * BQ, s);
          }
        }
      } else {
        const int sBeg = (pw == 1) ? 0 : ((pw == 2) ? 2 : 4);
        const int sEnd = (pw == 1) ? 2 : ((pw == 2) ? 4 : 5);
        const uint32_t tx = (uint32_t)((sEnd - sBeg) * (Q_B + VT_RAW));
        if ((tid & 31) == 0) {
          const uint32_t qg = su(smem) + L::Q_OFF;
          barExpect(qFull, (uint32_t)((qsEnd - qsBeg) * nq * Q_B));
          for (int s = qsBeg; s < qsEnd; ++s) {
            ldQ5(qg + (3 * s + 0) * Q_B, qt0, s);
            ldQ5(qg + (3 * s + 1) * Q_B, qt1, s);
            if (hasQ2) ldQ5(qg + (3 * s + 2) * Q_B, qt2, s);
          }
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
            for (int s = sBeg; s < sEnd; ++s) {
              ldK5(kvSt + s * Q_B, kvFull + ks, (int)ku, s);
              tma3(vt + s * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, (int)ku * 24, s * p.heads + h);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      }
      return;
    }
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, (uint32_t)(5 * nq * Q_B));
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        ldQ5(qg + (3 * s + 0) * Q_B, qt0, s);
        ldQ5(qg + (3 * s + 1) * Q_B, qt1, s);
        if (hasQ2) ldQ5(qg + (3 * s + 2) * Q_B, qt2, s);
      }
      uint32_t bu = 0, ku = 0;
      int ks = 0; uint32_t kph = 0;
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
        barExpect(kvFull + ks, L::KV_TX);
#pragma unroll
        for (int s = 0; s < 5; ++s) ldK5(kvSt + s * Q_B, kvFull + ks, t, s);
        const uint32_t vt = kvSt + 5 * Q_B;
#pragma unroll
        for (int s = 0; s < 5; ++s) tma3(vt + s * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, t * 24, s * p.heads + h);
        ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; }
        if constexpr (BS) {
          if (hasQ2) {
            const uint32_t bph = (uint32_t)(t & 1);
            for (int tq = 0; tq < 3; ++tq) {
              if (t > 0) barWait(bEmpty + tq, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
              if (!(bPre0 && t == 0 && tq == 0)) {
                barExpect(bFull + tq, BIAS_B);
                tma3(su(smem) + (uint32_t)tq * BIAS_B, &p.mb, bFull + tq, t * BK, qt * BQ, h);
              }
            }
          } else {
            for (int tq = 0; tq < 2; ++tq) {
              const int bs = (int)(bu & 3u);
              const uint32_t bph = (bu >> 2) & 1u;
              if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : qt1;
              barExpect(bFull + bs, BIAS_B);
              tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt * BQ, h);
              ++bu;
            }
          }
        } else {
          for (int tq = 0; tq < nq; ++tq) {
            const int bs = (int)(bu & 3u);
            const uint32_t bph = (bu >> 2) & 1u;
            if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
            const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
            if (!(bPre0 && bu == 0)) {
              barExpect(bFull + bs, BIAS_B);
              tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt * BQ, h);
            }
            ++bu;
          }
        }
      }
      {
        if (!hasQ2 && !QK8) {
          const uint32_t dst1 = su(smem) + L::Q_OFF;
          barExpect(g1Full, 5 * KV_B);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst1 + (3 * s + 2) * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
        }
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
        barExpect(g0Full, 5 * KV_B);
#pragma unroll
        for (int s = 0; s < 5; ++s) tma3(dst0 + s * KV_B, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, s);
        ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; }
        if (hasQ2 || QK8) {
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
          const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
          barExpect(g1Full, 5 * KV_B);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst1 + s * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
        }
        if (hasQ2) {
          if constexpr (BS) {
            const uint32_t lastPh = (uint32_t)((tiles - 1) & 1);
            for (int i = 0; i < 3; ++i) barWait(bEmpty + i, lastPh);
          } else {
            for (int i = 0; i < 4; ++i) {
              const uint32_t uSlot = bu - 4u + (uint32_t)i;
              barWait(bEmpty + (uSlot & 3u), (uSlot >> 2) & 1u);
            }
          }
          const uint32_t dst2 = su(smem);
          barExpect(g2Full, 5 * KV_B);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst2 + s * KV_B, &p.mg, g2Full, 3 * Wd + h * D, qt2 * BQ, s);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBaseV = __shfl_sync(~0u, su(smem), 0);

  barWait(qFull, 0);
  if constexpr (!QK8) {
    int lt; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
    const int wp = (lt >> 5) & 3, ln = lt & 31, ql = wp * 16 + (ln >> 2), tg = ln & 3;
    const float qs = p.scale * LOG2E;
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
    half* qp0_32 = reinterpret_cast<half*>(smem + L::Q_OFF + (3 * wg + 0) * Q_B);
    auto scaleQ = [&](half* qp32) __attribute__((always_inline)) {
      half* qp16 = qp32 + (PL32 / 2);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = ql + rr * 8;
        const int col = (tg ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tg * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp32 + r * 32 + tg * 8) = v;
      }
      {
        const int r = wp * 16 + (ln >> 1), ch = ln & 1;
        const int col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
      }
    };
    scaleQ(qp0_32);
    scaleQ(qp0_32 + (KV_B / 2));
    if (hasQ2) scaleQ(qp0_32 + KV_B);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if constexpr (BS) asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
    else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  auto mkQd64 = [&](int s, int tq) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (3 * s + tq) * Q_B));
  };
  auto mkQd32 = [&](int s, int tq) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc32(smBaseV + (uint32_t)(L::Q_OFF + (3 * s + tq) * Q_B + PL32));
  };
  auto mkKd64 = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + s * Q_B));
  };
  auto mkKd32 = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc32(smBaseV + (uint32_t)(L::KV_OFF + s * Q_B + PL32));
  };
  auto mkVd = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + s * VT_SLAB)) >> 4) & 0x3fffu);
  };

  auto loadBiasVT = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    const int lt = threadIdx.x, ln = lt & 31, brow = ((lt >> 5) & 3) * 16 + (ln & 7) + ((ln >> 3) & 1) * 8, bkb = ln >> 4;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBaseV + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (OPT || W4 || !E8) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
      const int tg = ln & 3, nn = p.n;
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tg * 2;
        if (jg >= nn)     { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= nn) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKVT = [&](uint32_t q64, uint32_t q32, uint32_t k64, uint32_t k32, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint32_t k64Lo = k64 + kSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t qd0 = D64_HI | (uint64_t)q64,   qd1 = D64_HI | (uint64_t)(q64 + 2u);
    if constexpr (QK8) {
      if constexpr (keys == 16)      { mmaS8Tail_SS(S, qd0, dk0); mmaS8Tail_SS(S, qd1, dk1); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, qd0, dk0); mmaS8Half_SS(S, qd1, dk1); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, qd0, dk0);  mmaS8_48_SS(S, qd1, dk1); }
      else                           { mmaS8_SS(S, qd0, dk0);     mmaS8_SS(S, qd1, dk1); }
    } else {
      const uint64_t dk2 = D32_HI | (uint64_t)(k32 + kSD);
      const uint64_t qd2 = D32_HI | (uint64_t)q32;
      if constexpr (keys == 16)      { mmaSTail_SS(S, qd0, dk0); mmaSTail_SS(S, qd1, dk1); mmaSTail_SS(S, qd2, dk2); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, qd0, dk0); mmaSHalf_SS(S, qd1, dk1); mmaSHalf_SS(S, qd2, dk2); }
      else if constexpr (keys == 48) { mmaS48_SS(S, qd0, dk0);   mmaS48_SS(S, qd1, dk1);   mmaS48_SS(S, qd2, dk2); }
      else                           { mmaS_SS(S, qd0, dk0);     mmaS_SS(S, qd1, dk1);     mmaS_SS(S, qd2, dk2); }
    }
    wgCommit();
  };
  auto runSoftPVVT = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                         auto keysTag, auto firstTag, auto inPlaceTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    constexpr bool IN_PLACE = decltype(inPlaceTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    if constexpr (IN_PLACE) {
      auto packE8_8 = [&](uint32_t* z) __attribute__((always_inline)) {
        asm volatile("fma.rn.relu.f16x2 %0, %0, %8, %9;\n"
                     "fma.rn.relu.f16x2 %2, %2, %8, %9;\n"
                     "fma.rn.relu.f16x2 %1, %1, %8, %10;\n"
                     "fma.rn.relu.f16x2 %3, %3, %8, %10;\n"
                     "fma.rn.relu.f16x2 %4, %4, %8, %9;\n"
                     "fma.rn.relu.f16x2 %6, %6, %8, %9;\n"
                     "fma.rn.relu.f16x2 %5, %5, %8, %10;\n"
                     "fma.rn.relu.f16x2 %7, %7, %8, %10;\n"
                     "prmt.b32 %0, %0, %2, 0x6420;\n"
                     "prmt.b32 %1, %1, %3, 0x6420;\n"
                     "prmt.b32 %2, %4, %6, 0x6420;\n"
                     "prmt.b32 %3, %5, %7, 0x6420;\n"
                     : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]),
                       "+r"(z[4]), "+r"(z[5]), "+r"(z[6]), "+r"(z[7])
                     : "r"(0x00080008u), "r"(b0), "r"(b1));
      };
      auto packE8_4 = [&](uint32_t* z) __attribute__((always_inline)) {
        asm volatile("fma.rn.relu.f16x2 %0, %0, %4, %5;\n"
                     "fma.rn.relu.f16x2 %2, %2, %4, %5;\n"
                     "fma.rn.relu.f16x2 %1, %1, %4, %6;\n"
                     "fma.rn.relu.f16x2 %3, %3, %4, %6;\n"
                     "prmt.b32 %0, %0, %2, 0x6420;\n"
                     "prmt.b32 %1, %1, %3, 0x6420;\n"
                     "mov.b32 %2, 0;\n"
                     "mov.b32 %3, 0;\n"
                     : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                     : "r"(0x00080008u), "r"(b0), "r"(b1));
      };
      if constexpr (keys >= 32) packE8_8(S + 0);
      else                      packE8_4(S + 0);
      if constexpr (keys == 64)      packE8_8(S + 8);
      else if constexpr (keys == 48) packE8_4(S + 8);
      fenceR14(acc); wgFence();
      mmaO56_E8(acc, S + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, S + 8, DVT_HI | (uint64_t)(vLo + 16u));
      wgCommit();
    } else {
      uint32_t p8[8];
      p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
      if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
      else { p8[2] = 0u; p8[3] = 0u; }
      if constexpr (keys == 64) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
      } else if constexpr (keys == 48) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = 0u; p8[7] = 0u;
      } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
      fenceR14(acc); fenceR(p8); wgFence();
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
      wgCommit();
    }
  };

  auto writeOut = [&](int outRow, int qOff, const half* Gs, const uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    int lt; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
    const int ln = lt & 31, wp = (lt >> 5) & 3, gg = ln >> 2, tg = ln & 3, ql = wp * 16 + gg;
    half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + (3 * wg + 0) * Q_B) + (size_t)wp * 16 * D;
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tg * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA));
        const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB));
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + gg * D + e) = tokPackE8H2(yA);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (gg + 8) * D + e) = tokPackE8H2(yB);
          continue;
        }
        *reinterpret_cast<half2*>(Ys + gg * D + e) = yA;
        *reinterpret_cast<half2*>(Ys + (gg + 8) * D + e) = yB;
      }
    } else {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tg * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
        const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + gg * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (gg + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
          continue;
        }
        *reinterpret_cast<half2*>(Ys + gg * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (gg + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      }
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + ln, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + wp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + ln, r = uu / 6, c0 = (uu % 6) * 8, i = qOff + wp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c0);
      }
    }
    __syncwarp();
  };

  if constexpr (BS && PAIR_ONLY) {
    const int tqA = (wg == 2 || wg == 3) ? 1 : 0;
    const int tqB = (wg >= 2) ? 1 : 0;
    const int sA  = (wg == 4) ? 4 : ((wg & 1) ? 2 : 0);
    const int sB  = (wg == 4) ? 4 : (sA + 1);
    const bool sameQ = (wg < 4);
    const uint32_t q64A = mkQd64(sA, tqA), q32A = mkQd32(sA, tqA);
    const uint32_t q64B = mkQd64(sB, tqB), q32B = mkQd32(sB, tqB);
    const uint32_t k64A = mkKd64(sA), k32A = mkKd32(sA), vdA = mkVd(sA);
    const uint32_t k64B = mkKd64(sB), k32B = mkKd32(sB), vdB = mkVd(sB);
    uint32_t acc0[14] = {0}, acc1[14] = {0};
    __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
    __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
    int cks = 0; uint32_t ckph = 0;
    auto doStepP = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      const uint32_t kSD = (uint32_t)cks * KV_D;
      const int bs0 = ((t & 1) << 1) + tqA, bs1 = ((t & 1) << 1) + tqB;
      const uint32_t bph = (uint32_t)((t >> 1) & 1);
      if constexpr (keys == 32) {
        // Single 32-key tail tile: sequential S[8] + in-place E4M3 pack avoids 4-tuple register pressure so all main-loop WGMMAs stay pipelined (0 C7512/C7515).
        uint32_t S[8];
        if constexpr (!OPT) barWait(kvFull + cks, ckph);
        const int lt = threadIdx.x, ln = lt & 31, brow = ((lt >> 5) & 3) * 16 + (ln & 7) + ((ln >> 3) & 1) * 8, bkb = ln >> 4;
        auto ldTailBias = [&](int bs, bool waitB, bool relB) __attribute__((always_inline)) {
          if (waitB) barWait(bFull + bs, bph);
          const uint32_t bS = smBaseV + (uint32_t)bs * BIAS_B;
#pragma unroll
          for (int nb = 0; nb < 4; nb += 2) {
            uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
          if (relB) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (ln == 0) barArrive(bEmpty + bs);
          }
          const int tg = ln & 3, nn = p.n;
#pragma unroll
          for (int nb = 2; nb < 4; ++nb) {
            const int jg = t * BK + nb * 8 + tg * 2;
            if (jg >= nn)     { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= nn) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
          }
        };
        ldTailBias(bs0, true, !sameQ);
        if constexpr (OPT) barWait(kvFull + cks, ckph);
        runQKVT(q64A, q32A, k64A, k32A, kSD, S, keysTag);
        wgWait0(); fenceR(S);
        runSoftPVVT(vdA + kSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag, std::true_type{});
        wgWait0(); fenceR14(acc0);
        ldTailBias(sameQ ? bs0 : bs1, !sameQ, true);
        runQKVT(q64B, q32B, k64B, k32B, kSD, S, keysTag);
        wgWait0(); fenceR(S);
        runSoftPVVT(vdB + kSD, S, acc1, peaks1, thresh1, bFold1, keysTag, firstTag, std::true_type{});
        wgWait0(); fenceR14(acc1);
      } else {
        uint32_t S0[keys / 4], S1[keys / 4];
        if constexpr (!OPT) barWait(kvFull + cks, ckph);
        if (sameQ) {
          loadBiasVT(bs0, bph, t, S0, keysTag, lastTag);
#pragma unroll
          for (int i = 0; i < keys / 4; ++i)
            asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
          if constexpr (OPT) barWait(kvFull + cks, ckph);
          runQKVT(q64A, q32A, k64A, k32A, kSD, S0, keysTag);
          runQKVT(q64B, q32B, k64B, k32B, kSD, S1, keysTag);
        } else {
          loadBiasVT(bs0, bph, t, S0, keysTag, lastTag);
          if constexpr (OPT) barWait(kvFull + cks, ckph);
          runQKVT(q64A, q32A, k64A, k32A, kSD, S0, keysTag);
          loadBiasVT(bs1, bph, t, S1, keysTag, lastTag);
          runQKVT(q64B, q32B, k64B, k32B, kSD, S1, keysTag);
        }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S0);
        runSoftPVVT(vdA + kSD, S0, acc0, peaks0, thresh0, bFold0, keysTag, firstTag, std::false_type{});
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S1);
        runSoftPVVT(vdB + kSD, S1, acc1, peaks1, thresh1, bFold1, keysTag, firstTag, std::false_type{});
        wgWait0(); fenceR14(acc0); fenceR14(acc1);
      }
      if (lane == 0) barArrive(kvEmpty + cks);
      if (++cks == NKV) { cks = 0; ckph ^= 1u; }
    };
    doStepP(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t)
      doStepP(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    doStepP(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
    const int gs0 = cks;
    const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
    auto g1Ptr = [&](int s) __attribute__((always_inline)) -> const half* {
      return QK8 ? reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + s * KV_B)
                 : reinterpret_cast<const half*>(smem + L::Q_OFF + (3 * s + 2) * KV_B);
    };
    if (tqA == 0) {
      barWait(g0Full, 0);
      writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, peaks0);
    } else if (hasQ1) {
      barWait(g1Full, 0);
      writeOut(sA, qt1 * BQ, g1Ptr(sA), acc0, peaks0);
    }
    if (tqB == 0) {
      writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sB * KV_B), acc1, peaks1);
    } else if (hasQ1) {
      if (tqA == 0) barWait(g1Full, 0);
      writeOut(sB, qt1 * BQ, g1Ptr(sB), acc1, peaks1);
    }
    return;
  }

  // Non-W4 triple/pair path (e.g. L=1400 QT=22): exact C147 0-spill rolling-bias loop with quad-lane peak/thresh/bFold packing
  const uint32_t kd64_0 = __shfl_sync(~0u, mkKd64(wg), 0), kd32_0 = __shfl_sync(~0u, mkKd32(wg), 0), vd0 = __shfl_sync(~0u, mkVd(wg), 0);
  const uint32_t qd64_0 = __shfl_sync(~0u, mkQd64(wg, 0), 0), qd32_0 = __shfl_sync(~0u, mkQd32(wg, 0), 0);
  uint32_t acc0[14] = {0}, acc1[14] = {0}, acc2[14] = {0};
  uint32_t peaksOwner = asU32(__float2half2_rn(-INFINITY)), threshOwner = 0u, bFoldOwner = 0u;
  uint32_t bu = 0; int cks = 0; uint32_t ckph = 0;

  auto doQ = [&](int tq, int t, uint32_t kSD, uint32_t (&acc)[14],
                 auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int bs = (int)(bu & 3u);
    const uint32_t bph = (bu >> 2) & 1u;
    ++bu;
    uint32_t S[keys / 4];
    loadBiasVT(bs, bph, t, S, keysTag, lastTag);
    if constexpr (OPT) { if (tq == 0) barWait(kvFull + cks, ckph); }
    const uint32_t qStep = (uint32_t)tq * (uint32_t)(Q_B >> 4);
    runQKVT(qd64_0 + qStep, qd32_0 + qStep, kd64_0, kd32_0, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    if constexpr (!OPT && E8) {
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    __half2 pk = asH2(__shfl_sync(~0u, peaksOwner, tq, 4));
    __half2 th = asH2(__shfl_sync(~0u, threshOwner, tq, 4));
    uint32_t bf = __shfl_sync(~0u, bFoldOwner, tq, 4);
    runSoftPVVT(vd0 + kSD, S, acc, pk, th, bf, keysTag, firstTag, std::true_type{});
    if ((lane & 3) == tq) { peaksOwner = asU32(pk); threshOwner = asU32(th); bFoldOwner = bf; }
    wgWait0(); fenceR14(acc);
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    const uint32_t kSD = (uint32_t)cks * KV_D;
    if constexpr (!OPT) barWait(kvFull + cks, ckph);
    doQ(0, t, kSD, acc0, keysTag, firstTag, lastTag);
    doQ(1, t, kSD, acc1, keysTag, firstTag, lastTag);
    if (hasQ2) doQ(2, t, kSD, acc2, keysTag, firstTag, lastTag);
    if (lane == 0) barArrive(kvEmpty + cks);
    if (++cks == NKV) { cks = 0; ckph ^= 1u; }
  };
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  const int gs0 = cks;
  const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
  barWait(g0Full, 0);
  writeOut(wg, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0,
           asH2(__shfl_sync(~0u, peaksOwner, 0, 4)));
  barWait(g1Full, 0);
  const half* gs1Ptr = (hasQ2 || QK8) ? reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B)
                                      : reinterpret_cast<const half*>(smem + L::Q_OFF + (3 * wg + 2) * KV_B);
  if (hasQ1) writeOut(wg, qt1 * BQ, gs1Ptr, acc1, asH2(__shfl_sync(~0u, peaksOwner, 1, 4)));
  if (hasQ2) {
    barWait(g2Full, 0);
    writeOut(wg, qt2 * BQ, reinterpret_cast<const half*>(smem + wg * KV_B), acc2, asH2(__shfl_sync(~0u, peaksOwner, 2, 4)));
  }
#endif
}

// ---- ChatGPT #354 226 KiB 3-KV-Slot SW128 + Compact SW32 Q + Single m64n56k16 ONES=true tok90_5s3qK (L=1400 16a, 100% bit-exact with C131!) ----
struct Lay5s3q {
  static constexpr int NB = 2;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;                              // 64 rows x 128 B SW128
  static constexpr int QCHUNK = 5 * 2048;                            // 10,240 B (5 planes x 16 cols SW32)
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 16,384 B (16 KiB, offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (40 KiB, 1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B (30 KiB box bytes!)
  static constexpr int KV_OFF = BIAS_RING;                           // 16,384 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 139,264 B (136 KiB)
  static constexpr int QONLY = 9 * QCHUNK;                           // 92,160 B (90 KiB = 3 Qs x 3 SW32 chunks)
  static constexpr int BARS = Q_OFF + QONLY;                         // 231,424 B (226 KiB)
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 896; // 232,432 B <= 232,448 B!
  static constexpr int THREADS = 6 * 128;                            // 768 thr (5x88 + 1x40 = 61,440 == 768x80 CTA pool)
};
static_assert(Lay5s3q::BYTES <= 232448, "Lay5s3q #354 smem");

template <bool E8, int LAST_W, bool PV_HACC = true, int AP_MODE = 2, bool OPT = true>
__global__ void __launch_bounds__(Lay5s3q::THREADS, 1) tok90_5s3qK(const __grid_constant__ Params p) {
  constexpr bool APPROX = (AP_MODE > 0);
  constexpr bool S192 = (AP_MODE >= 2);
  constexpr bool ONES = S192;
  static_assert(!APPROX || PV_HACC, "tok90_5s3qK APPROX requires PV_HACC");
#if LF_FL90
  using L = Lay5s3q;
  constexpr int NB = L::NB, NKV = L::NKV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s3qK LAST_W");
  extern __shared__ __align__(128) uint8_t smem_raw_5s3q[];
  uint8_t* smem = smem_raw_5s3q + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_5s3q) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  uint64_t* g2Full  = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int nPair = (3 - (QT % 3)) % 3, nTri = (QT - 2 * nPair) / 3, perH = nTri + nPair;

  // Prefill permanent 1/256 ONES (0x1c001c00) into SW128 hole chunk c=6 ([48,56)) of all 3x5 KV planes!
  if constexpr (ONES) {
    for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3;
      const int r = (idx >> 2) & 63;
      const int sp = idx >> 8;
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  const bool isPair = (loc >= nTri);
  const int qt0 = isPair ? (nTri * 3 + (loc - nTri) * 2) : (loc * 3);
  const bool hasQ1 = (qt0 + 1 < QT);
  const int qt1 = hasQ1 ? (qt0 + 1) : qt0, qt2 = qt0 + 2;
  const bool hasQ2 = !isPair;
  const int nq = hasQ2 ? 3 : 2;

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, (uint32_t)(nq * L::KV_TX));
      auto ldQ = [&](int tq, int qt) __attribute__((always_inline)) {
        const uint32_t dst = qg + (uint32_t)(3 * tq) * L::QCHUNK;
        tma3(dst + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
        tma3(dst + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
        tma3(dst + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
      };
      ldQ(0, qt0);
      ldQ(1, qt1);
      if (hasQ2) ldQ(2, qt2);

      uint32_t bu = 0, ku = 0;
      int ks = 0; uint32_t kph = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
      auto ldB = [&](int qt) __attribute__((always_inline)) {
        const int bs = (int)(bu & 1u);
        const uint32_t bph = (bu >> 1) & 1u;
        if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
        barExpect(bFull + bs, BIAS_B);
        tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, /*filled below*/ 0, qt * BQ, h);
        ++bu;
      };
      (void)ldB;

      for (int t = 0; t < tiles; ++t) {
        // K(t) — single {48,64,5} SW128 box (30 KiB in 40 KiB slot)!
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        // B0(t)
        {
          const int bs = (int)(bu & 1u); const uint32_t bph = (bu >> 1) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt0 * BQ, h);
          ++bu;
        }
        // B1(t)
        {
          const int bs = (int)(bu & 1u); const uint32_t bph = (bu >> 1) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt1 * BQ, h);
          ++bu;
        }
        // V(t) — issued BEFORE B2(t) so consumer Q0 can release B0(t) and wait V(t) cleanly (NB=2 acyclic DAG!)
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
        // B2(t) (if hasQ2)
        if (hasQ2) {
          const int bs = (int)(bu & 1u); const uint32_t bph = (bu >> 1) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt2 * BQ, h);
          ++bu;
        }
      }
      // GTMA: 3x {48,64,5} SW_NONE 30 KiB boxes into 3 dead 40 KiB KV slots!
      auto ldG = [&](int qt, uint64_t* gBar) __attribute__((always_inline)) {
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(gBar, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, gBar, 3 * Wd + h * D, qt * BQ, 0);
        advK();
      };
      ldG(qt0, g0Full);
      ldG(qt1, g1Full);
      if (hasQ2) ldG(qt2, g2Full);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kv0Base = smBase + (uint32_t)(L::KV_OFF + wg * L::PLANE128);
  const uint32_t kd128_0 = (uint32_t)((kv0Base >> 4) & 0x3fffu);
  const uint32_t q0BaseU = smBase + (uint32_t)(L::Q_OFF + wg * 2048);
  const uint32_t qd32_0 = (uint32_t)desc32(q0BaseU);
  const int row = wg, ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  // Safe per-WG per-warp Ys inside first 4 SW32 Q chunks (4 * 10 KiB; each warp gets own 2 KiB >= 1,536 B!)
  half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + warp * L::QCHUNK + wg * 2048);

  barWait(qFull, 0);
  auto scaleQ16 = [&](half* qp16, int colBase) __attribute__((always_inline)) {
    const int r = warp * 16 + (lane >> 1), ch = lane & 1;
    const int col = colBase + (ch ^ ((r >> 2) & 1)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
  };
  auto scaleQ3 = [&](int tq) __attribute__((always_inline)) {
    uint8_t* base = smem + L::Q_OFF + (3 * tq) * L::QCHUNK + wg * 2048;
    scaleQ16(reinterpret_cast<half*>(base + 0 * L::QCHUNK), 0);
    scaleQ16(reinterpret_cast<half*>(base + 1 * L::QCHUNK), 16);
    scaleQ16(reinterpret_cast<half*>(base + 2 * L::QCHUNK), 32);
  };
  scaleQ3(0);
  scaleQ3(1);
  if (hasQ2) scaleQ3(2);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<PV_HACC, ONES> acc0, acc1, acc2; acc0.zero(); acc1.zero(); acc2.zero();
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u, ovfBad = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  __half2 peaks2 = __float2half2_rn(-INFINITY), thresh2{}; uint32_t bFold2 = 0u;
  uint32_t bu = 0;
  int cks = 0; uint32_t ckph = 0;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

  auto doQ = [&](int tq, int t, int qOff, uint32_t kSD, uint32_t vSD, int ksWait, uint32_t kphWait, int ksRel, int vsWait, uint32_t vphWait,
                 TokPvAcc<PV_HACC, ONES>& acc, __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                 auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value, LAST_M = decltype(lastTag)::value;
    const int bs = (int)(bu & 1u);
    const uint32_t bph = (bu >> 1) & 1u;
    ++bu;
    barWait(bFull + bs, bph);
    uint32_t S[keys / 4];
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (OPT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    if constexpr (OPT) { if (ksWait >= 0) barWait(kvFull + ksWait, kphWait); }
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kd128_0 + kSD);
    const uint32_t qStep = (uint32_t)(3 * tq) * QC_D;
    const uint64_t qd0 = D32_HI | (uint64_t)(qd32_0 + qStep);
    const uint64_t qd1 = D32_HI | (uint64_t)(qd32_0 + qStep + QC_D);
    const uint64_t qd2 = D32_HI | (uint64_t)(qd32_0 + qStep + 2u * QC_D);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qd0, dk0); mmaSTail_SS(S, qd1, dk0 + 2ull); mmaSTail_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qd0, dk0); mmaSHalf_SS(S, qd1, dk0 + 2ull); mmaSHalf_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qd0, dk0);   mmaS48_SS(S, qd1, dk0 + 2ull);   mmaS48_SS(S, qd2, dk0 + 4ull); }
    else                           { mmaS_SS(S, qd0, dk0);     mmaS_SS(S, qd1, dk0 + 2ull);     mmaS_SS(S, qd2, dk0 + 4ull); }
    wgCommit(); wgWait0(); fenceR(S);
    if constexpr (!OPT) {
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if (ksRel >= 0 && lane == 0) barArrive(kvEmpty + ksRel);
    // S192 + single m64n56k16 with untouched SW128 ONES holes!
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew);
      const int i0 = qOff + ql, i1 = i0 + 8;
      if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
        if (i0 < n) { ovfBad |= 0x00008000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
        if (i1 < n) { ovfBad |= 0x80000000u; atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      const __half2 kLow = __float2half2_rn(-8192.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
            : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        acc.scaleH(__low2half2(sch), __high2half2(sch));
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
    const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
    const uint32_t v128Lo = kd128_0 + vSD;
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = fl90::ex2h2Fold192s(z[0], b0);
      z[1] = fl90::ex2h2Fold192s(z[1], b1);
      z[2] = fl90::ex2h2Fold192s(z[2], b0);
      z[3] = fl90::ex2h2Fold192s(z[3], b1);
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
    }
    if (vsWait >= 0) barWait(kvFull + vsWait, vphWait);   // (#585: V(t) is first needed here)
    wgFence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
      asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                   : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                     "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                     "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                     "+r"(acc.ol[0]), "+r"(acc.ol[1])
                   : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
    }
    wgCommit(); wgWait0(); fenceR(S); acc.fence();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    if constexpr (!OPT) barWait(kvFull + kSlot, kPh);
    doQ(0, t, qt0 * BQ, kSD, vSD, kSlot, kPh, -1, vSlot, vPh, acc0, peaks0, thresh0, bFold0, ovfBad, keysTag, firstTag, lastTag);
    doQ(1, t, qt1 * BQ, kSD, vSD, -1, 0u, hasQ2 ? -1 : kSlot, -1, 0u, acc1, peaks1, thresh1, bFold1, ovfBad, keysTag, firstTag, lastTag);
    if (hasQ2) doQ(2, t, qt2 * BQ, kSD, vSD, -1, 0u, kSlot, -1, 0u, acc2, peaks2, thresh2, bFold2, ovfBad, keysTag, firstTag, lastTag);
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int qOff, const half* Gs, TokPvAcc<PV_HACC, ONES>& acc, __half2 peaks, uint32_t ovfBad) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    acc.checkOvf(ovfBad, i0, i1, n);
    float l0 = 0.f, l1 = 0.f;
    acc.loadL(l0, l1);
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n);
    const float invNum = (E8 ? p.e8 : 1.f);
    const float inv0 = invNum / l0, inv1 = invNum / l1;
    { auto epiF32 = [&]() __attribute__((always_inline)) {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
          continue;
        }
        *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }; if constexpr (PV_HACC) { if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
        const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
        const __half2 yA = __hmul2(__hmul2(opA, inv0h), tokSigH2(gA)), yB = __hmul2(__hmul2(opB, inv1h), tokSigH2(gB));
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
          continue;
        }
        *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
      }
    } else epiF32(); } else epiF32(); }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks; advCK();
  const int gs1 = cks; advCK();
  const int gs2 = cks;
  barWait(g0Full, 0);
  writeOut(qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, peaks0, ovfBad);
  barWait(g1Full, 0);
  writeOut(qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, peaks1, ovfBad);
  if (hasQ2) {
    barWait(g2Full, 0);
    writeOut(qt2 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs2 * L::KV_SLOT + wg * KV_B), acc2, peaks2, ovfBad);
  }
#endif
}

// ---- Gemini + ChatGPT #469v2 6wg2qK (L=1200 QT=19 16a2: 132 CTAs 1-wave, 6 consumer WGs x <=2 Q-blocks/WG, NKV=3 SW128 + 2-warp prod + DB B1!) ----
struct Params6Wg2q : Params {
  CUtensorMap mq1; // qkvg f16 box {48, 64, 1}, SW128 (for 4 spill CTAs' K/V)
};
struct Lay6Wg2q {
  static constexpr int NB = 4;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 32,768 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                           // 32,768 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 155,648 B
  static constexpr int QONLY = 12 * KV_B;                            // 73,728 B (12 Q-tiles x 3 SW32 chunks)
  static constexpr int BARS = Q_OFF + QONLY;                         // 229,376 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 230,536 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;                            // 896 thr (6x80 + 1x24 = 504 regs!)
};
static_assert(Lay6Wg2q::BYTES <= 232448, "Lay6Wg2q #469v2 smem");

template <int LAST_W>
__global__ void __launch_bounds__(Lay6Wg2q::THREADS, 1) tok90_6wg2qK(const __grid_constant__ Params6Wg2q p) {
#if LF_FL90
  using L = Lay6Wg2q;
  constexpr int NB = L::NB, NKV = L::NKV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wg2qK LAST_W");
  extern __shared__ __align__(128) uint8_t smem_raw_6wg2q[];
  uint8_t* smem = smem_raw_6wg2q + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_6wg2q) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const bool isSpill = (item >= 128);
  const int hReg = item >> 3, bReg = item & 7;
  const int baseH = (item - 128) * 4;
  const int qt0 = 2 * bReg, qt1 = 2 * bReg + 1;
  const int qt2 = (bReg < 6) ? (16 + (bReg >> 1)) : (10 + bReg);
  const int e0 = (bReg < 6) ? (2 * (bReg & 1)) : 4;

  // Prefill permanent 1/256 ONES (0x1c001c00) into SW128 hole chunk c=6 of all 3x5 KV planes!
  for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
    const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
    const int pChunk = 6 ^ (r & 7);
    reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x1c001c00u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    if (isSpill) {
      barInit(bFull + 0, 1); barInit(bEmpty + 0, 16);
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 16); }
    } else {
      barInit(bFull + 0, 1); barInit(bEmpty + 0, 12);
      barInit(bFull + 1, 1); barInit(bEmpty + 1, 12);
      barInit(bFull + 2, 1); barInit(bEmpty + 2, 4);
      barInit(bFull + 3, 1); barInit(bEmpty + 3, 12);
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 24); }
    }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (lane == 0) {
      const int pw = (tid >> 5) & 3;
      const uint32_t qg = su(smem) + L::Q_OFF;
      auto ldQ1 = [&](int qSlot, int hq, int qt, int s) __attribute__((always_inline)) {
        const uint32_t dst = qg + (uint32_t)qSlot * KV_B;
        tma3(dst + 0u,    &p.mq, qFull, hq * D + 0,  qt * BQ, s);
        tma3(dst + 2048u, &p.mq, qFull, hq * D + 16, qt * BQ, s);
        tma3(dst + 4096u, &p.mq, qFull, hq * D + 32, qt * BQ, s);
      };
      if (isSpill) {
        if (pw == 0) {
          uint32_t ku = 0; int ks = 0; uint32_t kph = 0;
          auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
          barExpect(qFull, 4 * KV_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) ldQ1(2 * j, baseH + j, 18, 4);
          for (int t = 0; t < tiles; ++t) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, 4 * KV_B);
            const uint32_t kBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              tma3(kBase + (uint32_t)j * L::PLANE128, &p.mq1, kvFull + ks, Wd + (baseH + j) * D, t * BK, 4);
            advK();
            if (t > 0) barWait(bEmpty + 0, (uint32_t)((t - 1) & 1));
            barExpect(bFull + 0, 4 * BIAS_B);
#pragma unroll
            for (int j = 0; j < 4; ++j)
              tma3(su(smem) + (uint32_t)j * BIAS_B, &p.mb, bFull + 0, t * BK, 18 * BQ, baseH + j);
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, 4 * KV_B);
            const uint32_t vBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              tma3(vBase + (uint32_t)j * L::PLANE128, &p.mq1, kvFull + ks, 2 * Wd + (baseH + j) * D, t * BK, 4);
            advK();
          }
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g0Full, 4 * KV_B);
          const uint32_t gBase = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            tma3(gBase + (uint32_t)j * KV_B, &p.mg, g0Full, 3 * Wd + (baseH + j) * D, 18 * BQ, 4);
        }
      } else {
        const bool wg4HasB = (bReg < 6);
        if (pw == 0) {
          uint32_t ku = 0; int ks = 0; uint32_t kph = 0;
          auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
          barExpect(qFull, (uint32_t)((wg4HasB ? 12 : 11) * KV_B));
          ldQ1(0, hReg, qt0, 0); ldQ1(1, hReg, qt0, 1);
          ldQ1(2, hReg, qt0, 2); ldQ1(3, hReg, qt0, 3);
          ldQ1(4, hReg, qt1, 0); ldQ1(5, hReg, qt1, 1);
          ldQ1(6, hReg, qt1, 2); ldQ1(7, hReg, qt1, 3);
          ldQ1(8, hReg, qt2, e0);
          if (wg4HasB) ldQ1(9, hReg, qt2, e0 + 1);
          ldQ1(10, hReg, qt0, 4); ldQ1(11, hReg, qt1, 4);
          for (int t = 0; t < tiles; ++t) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, L::KV_TX);
            tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + hReg * D, t * BK, 0);
            advK();
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            barExpect(kvFull + ks, L::KV_TX);
            tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + hReg * D, t * BK, 0);
            advK();
          }
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g0Full, 6 * KV_B);
          const uint32_t g0Base = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
          tma3(g0Base + 0u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 0);
          tma3(g0Base + 1u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 2);
          tma3(g0Base + 2u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt1 * BQ, 0);
          tma3(g0Base + 3u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt1 * BQ, 2);
          tma3(g0Base + 4u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt2 * BQ, e0);
          tma3(g0Base + 5u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 4);
          advK();
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g1Full, (uint32_t)((wg4HasB ? 6 : 5) * KV_B));
          const uint32_t g1Base = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
          tma3(g1Base + 0u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt0 * BQ, 1);
          tma3(g1Base + 1u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt0 * BQ, 3);
          tma3(g1Base + 2u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 1);
          tma3(g1Base + 3u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 3);
          if (wg4HasB) tma3(g1Base + 4u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt2 * BQ, e0 + 1);
          tma3(g1Base + 5u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 4);
        } else if (pw == 1) {
          int rIdx = 0; uint32_t rPh = 0, ru = 0;
          auto advR3 = [&]() __attribute__((always_inline)) { ++ru; if (++rIdx == 3) { rIdx = 0; rPh ^= 1u; } };
          for (int t = 0; t < tiles; ++t) {
            const uint32_t prevPh = (uint32_t)((t - 1) & 1);
            const int s0 = (rIdx == 2) ? 3 : rIdx;
            if (ru >= 3u) barWait(bEmpty + s0, rPh ^ 1u);
            barExpect(bFull + s0, BIAS_B);
            tma3(su(smem) + (uint32_t)s0 * BIAS_B, &p.mb, bFull + s0, t * BK, qt0 * BQ, hReg);
            advR3();
            const int s1 = (rIdx == 2) ? 3 : rIdx;
            if (ru >= 3u) barWait(bEmpty + s1, rPh ^ 1u);
            barExpect(bFull + s1, BIAS_B);
            tma3(su(smem) + (uint32_t)s1 * BIAS_B, &p.mb, bFull + s1, t * BK, qt1 * BQ, hReg);
            advR3();
            if (t > 0) barWait(bEmpty + 2, prevPh);
            barExpect(bFull + 2, BIAS_B);
            tma3(su(smem) + 2u * (uint32_t)BIAS_B, &p.mb, bFull + 2, t * BK, qt2 * BQ, hReg);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  if (isSpill && wg >= 4) return;
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const int h = isSpill ? (baseH + wg) : hReg;
  const int qA = isSpill ? 18 : ((wg < 2 || wg == 5) ? qt0 : ((wg < 4) ? qt1 : qt2));
  const int qB = isSpill ? 18 : ((wg < 2) ? qt0 : ((wg < 4 || wg == 5) ? qt1 : qt2));
  const int sA = isSpill ? 4 : ((wg == 0 || wg == 2) ? 0 : ((wg == 1 || wg == 3) ? 2 : ((wg == 4) ? e0 : 4)));
  const int sB = isSpill ? 4 : ((wg == 0 || wg == 2) ? 1 : ((wg == 1 || wg == 3) ? 3 : ((wg == 4) ? (e0 + 1) : 4)));
  const bool hasB = !isSpill && (wg != 4 || bReg < 6);
  const bool sameQ = !isSpill && (wg < 5) && hasB;
  const int bjA = isSpill ? 0 : ((wg < 2 || wg == 5) ? 0 : ((wg < 4) ? 1 : 2));
  const bool aInR3 = !isSpill && (bjA < 2);
  const int kvA = isSpill ? wg : sA;
  const int kvB = isSpill ? wg : sB;
  const uint32_t kdA_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + kvA * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t kdB_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + kvB * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t qdA_0 = (uint32_t)desc32(smBase + (uint32_t)(L::Q_OFF + (2 * wg + 0) * KV_B));
  const uint32_t qdB_0 = (uint32_t)desc32(smBase + (uint32_t)(L::Q_OFF + (2 * wg + 1) * KV_B));
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qpA = smem + L::Q_OFF + (2 * wg + 0) * KV_B;
  uint8_t* qpB = qpA + KV_B;
  half* Ys = reinterpret_cast<half*>(qpA + warp * 1536);

  barWait(qFull, 0);
  auto scaleQ16 = [&](half* qp16, int colBase) __attribute__((always_inline)) {
    const int r = warp * 16 + (lane >> 1), ch = lane & 1;
    const int col = colBase + (ch ^ ((r >> 2) & 1)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
  };
  auto scaleQTile = [&](uint8_t* base) __attribute__((always_inline)) {
    scaleQ16(reinterpret_cast<half*>(base + 0u), 0);
    scaleQ16(reinterpret_cast<half*>(base + 2048u), 16);
    scaleQ16(reinterpret_cast<half*>(base + 4096u), 32);
  };
  scaleQTile(qpA);
  if (hasB) scaleQTile(qpB);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<true, true> acc0, acc1; acc0.zero(); acc1.zero();
  uint32_t peaksOwner = asU32(__float2half2_rn(-INFINITY)), metaOwner = 0u, ovfPack = 0u;
  int cks = 0; uint32_t ckph = 0;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };
  int rIdx0 = 0, rIdx1 = 1; uint32_t rPh0 = 0u, rPh1 = 0u;
  auto advR3Step = [&]() __attribute__((always_inline)) {
    rIdx0 += 2; if (rIdx0 >= 3) { rIdx0 -= 3; rPh0 ^= 1u; }
    rIdx1 += 2; if (rIdx1 >= 3) { rIdx1 -= 3; rPh1 ^= 1u; }
  };

  auto loadBiasAddr = [&](uint32_t bOff, int barIdx, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + barIdx, bph);
    const uint32_t bS = smBase + bOff;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + barIdx);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK32 = [&](uint32_t qdLo, uint32_t kdBase, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kdBase + kSD);
    const uint64_t qd0 = D32_HI | (uint64_t)qdLo;
    const uint64_t qd1 = D32_HI | (uint64_t)(qdLo + 128u);
    const uint64_t qd2 = D32_HI | (uint64_t)(qdLo + 256u);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qd0, dk0); mmaSTail_SS(S, qd1, dk0 + 2ull); mmaSTail_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qd0, dk0); mmaSHalf_SS(S, qd1, dk0 + 2ull); mmaSHalf_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qd0, dk0);   mmaS48_SS(S, qd1, dk0 + 2ull);   mmaS48_SS(S, qd2, dk0 + 4ull); }
    else                           { mmaS_SS(S, qd0, dk0);     mmaS_SS(S, qd1, dk0 + 2ull);     mmaS_SS(S, qd2, dk0 + 4ull); }
    wgCommit();
  };
  auto doSoftPVS192 = [&](int slot, int qOff, uint32_t v128Lo, int vsWait, uint32_t vphWait, auto& S, TokPvAcc<true, true>& acc, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    const __half2 thresh = asH2(__shfl_sync(~0u, metaOwner, slot, 4));
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh)))) {
      const __half2 peaks = asH2(__shfl_sync(~0u, peaksOwner, slot, 4));
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew);
      const int i0 = qOff + ql, i1 = i0 + 8;
      if ((uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f)) {
        if (i0 < n) { ovfPack |= (slot == 0 ? 0x00008000u : 0x00004000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.x) ? 4u : (uf.x > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      if ((uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f)) {
        if (i1 < n) { ovfPack |= (slot == 0 ? 0x80000000u : 0x40000000u); atomicOr(&TOK_S192_OVF_MASK, !isfinite(uf.y) ? 4u : (uf.y > 32720.f ? 1u : 2u)); }
        else atomicOr(&TOK_S192_OVF_MASK, 8u);
      }
      const __half2 kLow = __float2half2_rn(-8192.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
            : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        acc.scaleH(__low2half2(sch), __high2half2(sch));
      }
      const uint32_t newTh = asU32(__halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f)));
      uint32_t newBf;
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(newBf) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
      if (tig == slot) { peaksOwner = asU32(uNew); metaOwner = newTh; }
      if (tig == slot + 2) metaOwner = newBf;
    }
    const uint32_t bfU = __shfl_sync(~0u, metaOwner, slot + 2, 4);
    const uint32_t b0 = asU32(__low2half2(asH2(bfU)));
    const uint32_t b1 = asU32(__high2half2(asH2(bfU)));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = fl90::ex2h2Fold192s(z[0], b0);
      z[1] = fl90::ex2h2Fold192s(z[1], b1);
      z[2] = fl90::ex2h2Fold192s(z[2], b0);
      z[3] = fl90::ex2h2Fold192s(z[3], b1);
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
    }
    if (vsWait >= 0) barWait(kvFull + vsWait, vphWait);
    wgFence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      const uint64_t dv = D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128));
      asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
                   : "+r"(acc.o0[0]), "+r"(acc.o0[1]), "+r"(acc.o0[2]), "+r"(acc.o0[3]),
                     "+r"(acc.o0[4]), "+r"(acc.o0[5]), "+r"(acc.o0[6]), "+r"(acc.o0[7]),
                     "+r"(acc.o1[0]), "+r"(acc.o1[1]), "+r"(acc.o1[2]), "+r"(acc.o1[3]),
                     "+r"(acc.ol[0]), "+r"(acc.ol[1])
                   : "r"(z[0]), "r"(z[1]), "r"(z[2]), "r"(z[3]), "l"(dv));
    }
    wgCommit();
  };

  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    const int s0r = (rIdx0 == 2) ? 3 : rIdx0;
    const int s1r = (rIdx1 == 2) ? 3 : rIdx1;
    const int bsA = aInR3 ? ((bjA == 0) ? s0r : s1r) : bjA;
    const uint32_t bOffA = isSpill ? ((uint32_t)wg * BIAS_B) : ((uint32_t)bsA * BIAS_B);
    const uint32_t bphA = aInR3 ? ((bjA == 0) ? rPh0 : rPh1) : (uint32_t)(t & 1);
    uint32_t S[keys / 4];
    barWait(kvFull + kSlot, kPh);
    loadBiasAddr(bOffA, bsA, bphA, t, S, keysTag, lastTag, !sameQ);
    runQK32(qdA_0, kdA_0, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    if (!hasB && lane == 0) barArrive(kvEmpty + kSlot);
    doSoftPVS192(0, qA * BQ, kdA_0 + vSD, vSlot, vPh, S, acc0, keysTag, firstTag);
    wgWait0(); acc0.fence();
    if (hasB) {
      const int bsB = sameQ ? bsA : s1r;
      const uint32_t bphB = sameQ ? bphA : rPh1;
      loadBiasAddr((uint32_t)bsB * BIAS_B, bsB, bphB, t, S, keysTag, lastTag, true);
      runQK32(qdB_0, kdB_0, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      if (lane == 0) barArrive(kvEmpty + kSlot);
      doSoftPVS192(1, qB * BQ, kdB_0 + vSD, -1, 0u, S, acc1, keysTag, firstTag);
      wgWait0(); acc1.fence();
    }
    advR3Step();
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, TokPvAcc<true, true>& acc, __half2 peaks, uint32_t ovfBad) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    acc.checkOvf(ovfBad, i0, i1, n);
    float l0 = 0.f, l1 = 0.f;
    acc.loadL(l0, l1);
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
    const float inv0 = 1.f / l0, inv1 = 1.f / l1;
    if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        const __half2 opA = asH2(et < 4 ? acc.o0[2 * et] : acc.o1[2 * (et - 4)]);
        const __half2 opB = asH2(et < 4 ? acc.o0[2 * et + 1] : acc.o1[2 * (et - 4) + 1]);
        *reinterpret_cast<half2*>(Ys + g * D + e) = __hmul2(__hmul2(opA, inv0h), tokSigH2(gA));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __hmul2(__hmul2(opB, inv1h), tokSigH2(gB));
      }
    } else {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    __syncwarp();
  };
  const __half2 outP0 = asH2(__shfl_sync(~0u, peaksOwner, 0, 4));
  const __half2 outP1 = asH2(__shfl_sync(~0u, peaksOwner, 1, 4));
  const uint32_t outO0 = ovfPack & 0x80008000u, outO1 = (ovfPack & 0x40004000u) << 1;
  const int gs0 = cks; advCK();
  const int gs1 = cks;
  barWait(g0Full, 0);
  writeOut(sA, qA * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, outP0, outO0);
  if (hasB) {
    barWait(g1Full, 0);
    writeOut(sB, qB * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, outP1, outO1);
  }
#endif
}

// ---- Gemini + ChatGPT #469v2 6wg2q_pv8tK (L=1200 QT=19 8a2 QK8: 132 CTAs 1-wave, 6 consumer WGs x <=2 Q-blocks/WG, NB=6 DB bias!) ----
struct Lay6Wg2qVT {
  static constexpr int NB = 6;
  static constexpr int NKV = 3;
  static constexpr int Q_B = 4096;
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 49,152 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * Q_B + 5 * VT_SLAB + 512;        // 38,912 B (1024-aligned!)
  static_assert((KV_SLOT & 1023) == 0, "Lay6Wg2qVT KV_SLOT 1024-aligned");
  static constexpr int KV_OFF = BIAS_RING;                           // 49,152 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 165,888 B
  static constexpr int QONLY = 12 * Q_B;                             // 49,152 B
  static constexpr int BARS = Q_OFF + QONLY;                         // 215,040 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 216,232 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;                            // 896 thr (6x80 + 1x24 = 504 regs!)
};
static_assert(Lay6Wg2qVT::BYTES <= 232448, "Lay6Wg2qVT #469v2 smem");

template <int LAST_W>
__global__ void __launch_bounds__(Lay6Wg2qVT::THREADS, 1) tok90_6wg2q_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay6Wg2qVT;
  constexpr int NB = L::NB, NKV = L::NKV, Q_B = L::Q_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wg2q_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw_6wg2qv[];
  uint8_t* smem = smem_raw_6wg2qv + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_6wg2qv) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const bool isSpill = (item >= 128);
  const int hReg = item >> 3, bReg = item & 7;
  const int baseH = (item - 128) * 4;
  const int qt0 = 2 * bReg, qt1 = 2 * bReg + 1;
  const int qt2 = (bReg < 6) ? (16 + (bReg >> 1)) : (10 + bReg);
  const int e0 = (bReg < 6) ? (2 * (bReg & 1)) : 4;

  for (int s = 0; s < NKV; ++s) {
    for (int smp = 0; smp < 5; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::KV_OFF + s * L::KV_SLOT + 5 * Q_B + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    if (isSpill) {
      for (int j = 0; j < 4; ++j) { barInit(bFull + j, 1); barInit(bEmpty + j, 4); }
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 2); barInit(kvEmpty + s, 16); }
    } else {
      for (int p2 = 0; p2 < 2; ++p2) {
        barInit(bFull + p2 * 3 + 0, 1); barInit(bEmpty + p2 * 3 + 0, 12);
        barInit(bFull + p2 * 3 + 1, 1); barInit(bEmpty + p2 * 3 + 1, 12);
        barInit(bFull + p2 * 3 + 2, 1); barInit(bEmpty + p2 * 3 + 2, 4);
      }
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 3); barInit(kvEmpty + s, 24); }
    }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #521: the 128 regular CTAs' first bias request (bFull[0], slot 0, (0, qt0, hReg)) before the wait; spill CTAs stock
  const bool bPre0 = p.biasPre && !isSpill;
  if (bPre0 && tid == 768) {
    barExpect(bFull + 0, BIAS_B);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt0 * BQ, hReg);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    if (lane == 0) {
      const int pw = (tid >> 5) & 3;
      const uint32_t qg = su(smem) + L::Q_OFF;
      if (isSpill) {
        if (pw == 0) {
          barExpect(qFull, 4 * Q_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) tma3(qg + (2 * j) * Q_B, &p.mq32, qFull, (baseH + j) * 64, 18 * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            const uint32_t prevPh = (uint32_t)((t - 1) & 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (t > 0) barWait(bEmpty + j, prevPh);
              barExpect(bFull + j, BIAS_B);
              tma3(su(smem) + (uint32_t)j * BIAS_B, &p.mb, bFull + j, t * BK, 18 * BQ, baseH + j);
            }
          }
          const uint32_t ku = (uint32_t)tiles;
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, 4 * KV_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) tma3(dst0 + j * KV_B, &p.mg, g0Full, 3 * Wd + (baseH + j) * D, 18 * BQ, 4);
        } else if (pw == 1 || pw == 2) {
          const int j0 = (pw == 1) ? 0 : 2;
          const uint32_t tx = (uint32_t)(2 * (Q_B + VT_RAW));
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
#pragma unroll
            for (int dj = 0; dj < 2; ++dj) {
              const int j = j0 + dj;
              tma3(kvSt + j * Q_B, &p.mq32, kvFull + ks, 1024 + (baseH + j) * 64, (int)ku * BK, 4);
              tma3(vt + j * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, (int)ku * 24, 4 * p.heads + baseH + j);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      } else {
        if (pw == 0) {
          const bool wg4HasB = (bReg < 6);
          barExpect(qFull, (uint32_t)((wg4HasB ? 12 : 11) * Q_B));
          tma3(qg + 0u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 0);
          tma3(qg + 1u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 1);
          tma3(qg + 2u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 2);
          tma3(qg + 3u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 3);
          tma3(qg + 4u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 0);
          tma3(qg + 5u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 1);
          tma3(qg + 6u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 2);
          tma3(qg + 7u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 3);
          tma3(qg + 8u  * Q_B, &p.mq32, qFull, hReg * 64, qt2 * BQ, e0);
          if (wg4HasB) tma3(qg + 9u * Q_B, &p.mq32, qFull, hReg * 64, qt2 * BQ, e0 + 1);
          tma3(qg + 10u * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 4);
          tma3(qg + 11u * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            const int p2 = t & 1;
            const uint32_t bph = (uint32_t)((t >> 1) & 1);
            const int s0 = p2 * 3 + 0, s1 = p2 * 3 + 1, s2 = p2 * 3 + 2;
            if (t >= 2) barWait(bEmpty + s0, bph ^ 1u);
            if (!(bPre0 && t == 0)) {
              barExpect(bFull + s0, BIAS_B);
              tma3(su(smem) + (uint32_t)s0 * BIAS_B, &p.mb, bFull + s0, t * BK, qt0 * BQ, hReg);
            }
            if (t >= 2) barWait(bEmpty + s1, bph ^ 1u);
            barExpect(bFull + s1, BIAS_B);
            tma3(su(smem) + (uint32_t)s1 * BIAS_B, &p.mb, bFull + s1, t * BK, qt1 * BQ, hReg);
            if (t >= 2) barWait(bEmpty + s2, bph ^ 1u);
            barExpect(bFull + s2, BIAS_B);
            tma3(su(smem) + (uint32_t)s2 * BIAS_B, &p.mb, bFull + s2, t * BK, qt2 * BQ, hReg);
          }
          uint32_t ku = (uint32_t)tiles;
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, 6 * KV_B);
          tma3(dst0 + 0u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 0);
          tma3(dst0 + 1u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 2);
          tma3(dst0 + 2u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt1 * BQ, 0);
          tma3(dst0 + 3u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt1 * BQ, 2);
          tma3(dst0 + 4u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt2 * BQ, e0);
          tma3(dst0 + 5u * KV_B, &p.mg, g0Full, 3 * Wd + hReg * D, qt0 * BQ, 4);
          ++ku;
          const int gs1 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph1 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs1, gph1 ^ 1u);
          const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT;
          barExpect(g1Full, (uint32_t)((wg4HasB ? 6 : 5) * KV_B));
          tma3(dst1 + 0u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt0 * BQ, 1);
          tma3(dst1 + 1u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt0 * BQ, 3);
          tma3(dst1 + 2u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 1);
          tma3(dst1 + 3u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 3);
          if (wg4HasB) tma3(dst1 + 4u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt2 * BQ, e0 + 1);
          tma3(dst1 + 5u * KV_B, &p.mg, g1Full, 3 * Wd + hReg * D, qt1 * BQ, 4);
        } else {
          const int sBeg = (pw == 1) ? 0 : ((pw == 2) ? 2 : 4);
          const int sEnd = (pw == 1) ? 2 : ((pw == 2) ? 4 : 5);
          const uint32_t tx = (uint32_t)((sEnd - sBeg) * (Q_B + VT_RAW));
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
            for (int s = sBeg; s < sEnd; ++s) {
              tma3(kvSt + s * Q_B, &p.mq32, kvFull + ks, 1024 + hReg * 64, (int)ku * BK, s);
              tma3(vt + s * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, (int)ku * 24, s * p.heads + hReg);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      }
    }
    return;
  }

  if (isSpill && wg >= 4) return;
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBaseV = __shfl_sync(~0u, su(smem), 0);
  const int h = isSpill ? (baseH + wg) : hReg;
  const int qA = isSpill ? 18 : ((wg < 2 || wg == 5) ? qt0 : ((wg < 4) ? qt1 : qt2));
  const int qB = isSpill ? 18 : ((wg < 2) ? qt0 : ((wg < 4 || wg == 5) ? qt1 : qt2));
  const int sA = isSpill ? 4 : ((wg == 0 || wg == 2) ? 0 : ((wg == 1 || wg == 3) ? 2 : ((wg == 4) ? e0 : 4)));
  const int sB = isSpill ? 4 : ((wg == 0 || wg == 2) ? 1 : ((wg == 1 || wg == 3) ? 3 : ((wg == 4) ? (e0 + 1) : 4)));
  const bool hasB = !isSpill && (wg != 4 || bReg < 6);
  const bool sameQ = !isSpill && (wg < 5) && hasB;
  const int bjA = isSpill ? wg : ((wg < 2 || wg == 5) ? 0 : ((wg < 4) ? 1 : 2));
  const int kvA = isSpill ? wg : sA;
  const int kvB = isSpill ? wg : sB;
  const uint32_t q64A = (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (2 * wg + 0) * Q_B));
  const uint32_t q64B = (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (2 * wg + 1) * Q_B));
  const uint32_t k64A = (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + kvA * Q_B));
  const uint32_t k64B = (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + kvB * Q_B));
  const uint32_t vdA  = (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + kvA * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t vdB  = (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + kvB * VT_SLAB)) >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  uint8_t* Ys8 = smem + L::Q_OFF + (2 * wg) * Q_B + warp * 768;

  barWait(qFull, 0);

  auto loadBiasVT = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBaseV + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK8 = [&](uint32_t q64, uint32_t k64, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint32_t k64Lo = k64 + kSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t qd0 = D64_HI | (uint64_t)q64,   qd1 = D64_HI | (uint64_t)(q64 + 2u);
    if constexpr (keys == 16)      { mmaS8Tail_SS(S, qd0, dk0); mmaS8Tail_SS(S, qd1, dk1); }
    else if constexpr (keys == 32) { mmaS8Half_SS(S, qd0, dk0); mmaS8Half_SS(S, qd1, dk1); }
    else if constexpr (keys == 48) { mmaS8_48_SS(S, qd0, dk0);  mmaS8_48_SS(S, qd1, dk1); }
    else                           { mmaS8_SS(S, qd0, dk0);     mmaS8_SS(S, qd1, dk1); }
    wgCommit();
  };
  auto runSoftPVVT = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                         auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };

  uint32_t acc0[14] = {0}, acc1[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  int cks = 0; uint32_t ckph = 0;
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const uint32_t kSD = (uint32_t)cks * KV_D;
    const int bsA = isSpill ? bjA : ((t & 1) * 3 + bjA);
    const uint32_t bph = isSpill ? (uint32_t)(t & 1) : (uint32_t)((t >> 1) & 1);
    uint32_t S[keys / 4];
    barWait(kvFull + cks, ckph);
    loadBiasVT(bsA, bph, t, S, keysTag, lastTag, !sameQ);
    runQK8(q64A, k64A, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    runSoftPVVT(vdA + kSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag);
    wgWait0(); fenceR14(acc0);
    if (hasB) {
      loadBiasVT(sameQ ? bsA : ((t & 1) * 3 + 1), bph, t, S, keysTag, lastTag, true);
      runQK8(q64B, k64B, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      runSoftPVVT(vdB + kSD, S, acc1, peaks1, thresh1, bFold1, keysTag, firstTag);
      wgWait0(); fenceR14(acc1);
    }
    if (lane == 0) barArrive(kvEmpty + cks);
    if (++cks == NKV) { cks = 0; ckph ^= 1u; }
  };
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, const uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n);
    const float scV = p.e8 * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        *reinterpret_cast<uint16_t*>(Ys8 + g * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA)));
        *reinterpret_cast<uint16_t*>(Ys8 + (g + 8) * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB)));
      }
    } else {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
        const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        *reinterpret_cast<uint16_t*>(Ys8 + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(Ys8 + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      }
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys8 + r * D + c0);
    }
    __syncwarp();
  };
  const int gs0 = cks;
  const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
  barWait(g0Full, 0);
  writeOut(sA, qA * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, peaks0);
  if (hasB) {
    barWait(g1Full, 0);
    writeOut(sB, qB * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, peaks1);
  }
#endif
}

inline void run2x2(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  const int sms = tokDeviceSms();
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); TOK90_RAN = true;
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int origItems = heads * (2 * QGN2 + QGN4);
  const int last = (n - 1) % BK + 1;
#ifdef LF_EF2_BUILD
  const bool usePvHacc = false;
#else
  const bool usePvHacc = tokPvHaccEnv() && n <= 1408 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
  if (usePvHacc) fl90::PV_HACC_USED = true;
#ifdef LF_EF2_BUILD
  const bool useTokApprox = false;
  const int tokApMode = 0;
#else
  const bool useTokApprox = tok192aEnv() && usePvHacc && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
  const int tokApMode = !useTokApprox ? 0 : (TOK90_V256 ? 2 : 1);
#endif
  static const bool tok5sOpt = !(getenv("AF3_TOK_5S_OPT") && !atoi(getenv("AF3_TOK_5S_OPT")));
  // Gemini PV8T consumer for Fable's AF3_QKVG8=3 e4m3 V^T (6wg NST=4 for QT<22 & rem6 in {0,1,4}, 5wg QTeven elsewhere / QT>=22)
  if (TOK90_VT8 && useTokApprox && vt8Takes(n, (int)rows, heads)) {
    const int nT64 = (n + BK - 1) / BK;
    VtParams pv{};
    static_cast<Params&>(pv) = p;
    pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                     { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)(rows * (size_t)heads) },
                     { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                     { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    pv.vtScale = TOK90_VT8_SCALE;
    {   // (#519: only tok90_5s3q_pv8tK reads it among the VT8 kernels this branch launches)
      static const bool biasPre5 = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE"))) &&
                                   !(getenv("AF3_TOK_BPRE5") && !atoi(getenv("AF3_TOK_BPRE5")));
      pv.biasPre = biasPre5 && TOK90_BIASPRE;
    }
    TOK90_VT8_RAN = true;
    const bool useQk8 = (TOK90_QK8 != nullptr);
    if (useQk8) {
      pv.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                        { 2048ull, (uint64_t)n, rows },
                        { 2048ull, (uint64_t)n * 2048ull },
                        { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      TOK90_QK8_RAN = true;
    }
    if (QT == 10 && sms >= 128 && tok7wg600Env() && vt8_7wgOn() && (!useQk8 || pv.e8 > 0.f)) {
      auto go7v = [&](auto e8Tag, auto lwTag, auto qk8Tag) {
        auto kernel = tok90_7wg600_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7WgVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(128u), dim3(Lay7WgVT::THREADS), (size_t)Lay7WgVT::BYTES, pv);
      };
      auto disp7v = [&](auto e8Tag, auto qk8Tag) {
        if (last <= 16)      go7v(e8Tag, std::integral_constant<int, 16>{}, qk8Tag);
        else if (last <= 32) go7v(e8Tag, std::integral_constant<int, 32>{}, qk8Tag);
        else if (last <= 48) go7v(e8Tag, std::integral_constant<int, 48>{}, qk8Tag);
        else                 go7v(e8Tag, std::integral_constant<int, 64>{}, qk8Tag);
      };
      if (useQk8)      disp7v(std::true_type{}, std::true_type{});
      else if (pv.e8 > 0.f) disp7v(std::true_type{}, std::false_type{});
      else                  disp7v(std::false_type{}, std::false_type{});
      return;
    }
    static const int tok5s3qEnv = getenv("AF3_TOK_5S3Q") ? atoi(getenv("AF3_TOK_5S3Q")) : 1;
    static const int tok5s3q800Env = getenv("AF3_TOK_5S3Q_800") ? atoi(getenv("AF3_TOK_5S3Q_800")) : 1;
    static const int tok5s3qW4Env = getenv("AF3_TOK_5S3Q_W4") ? atoi(getenv("AF3_TOK_5S3Q_W4")) : 1;
    static const int tok469Env = getenv("AF3_TOK_469") ? atoi(getenv("AF3_TOK_469")) : 1;
    if (tok469Env > 0 && tok5s3qEnv > 0 && rows == 5 && heads == 16 && QT == 19 && sms >= 132 && useQk8 && pv.e8 > 0.f) {
      pv.items = 132;
      auto go62v = [&](auto lwTag) {
        auto kernel = tok90_6wg2q_pv8tK<decltype(lwTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg2qVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(132u), dim3(Lay6Wg2qVT::THREADS), (size_t)Lay6Wg2qVT::BYTES, pv);
      };
      if (last <= 16)      go62v(std::integral_constant<int, 16>{});
      else if (last <= 32) go62v(std::integral_constant<int, 32>{});
      else if (last <= 48) go62v(std::integral_constant<int, 48>{});
      else                 go62v(std::integral_constant<int, 64>{});
      return;
    }
    const bool qt5s3q = (QT == 22 || QT == 16) || (tok5s3q800Env > 0 && QT == 13);
    const bool useW4 = (tok5s3qW4Env > 0 && (QT == 16 || QT == 13));
    if (tok5s3qEnv > 0 && rows == 5 && heads == 16 && qt5s3q && sms >= 128 &&
        !(pv.e8 > 0.f && !useW4 && last > 16 && last <= 32) && (!useQk8 || pv.e8 > 0.f)) {
      const int nPair = (QT == 16) ? 8 : ((QT == 13) ? 7 : ((3 - (QT % 3)) % 3));
      const int perH = (QT == 16) ? 8 : ((QT == 13) ? 7 : ((QT - 2 * nPair) / 3 + nPair));
      pv.items = heads * perH;
      auto go5s3 = [&](auto e8Tag, auto lwTag, auto w4Tag, auto qk8Tag, auto optTag) {
        constexpr bool Q8 = decltype(qk8Tag)::value;
        auto kernel = tok90_5s3q_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(w4Tag)::value, Q8, decltype(optTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s3qVT<Q8>::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3((unsigned)pv.items), dim3(Lay5s3qVT<Q8>::THREADS), (size_t)Lay5s3qVT<Q8>::BYTES, pv);
      };
      auto disp5s3 = [&](auto e8Tag, auto w4Tag, auto qk8Tag) {
        auto goOpt = [&](auto lwTag) {
          if (tok5sOpt) go5s3(e8Tag, lwTag, w4Tag, qk8Tag, std::true_type{});
          else          go5s3(e8Tag, lwTag, w4Tag, qk8Tag, std::false_type{});
        };
        if (last <= 16)      goOpt(std::integral_constant<int, 16>{});
        else if (last <= 32) { if constexpr (!decltype(e8Tag)::value || decltype(w4Tag)::value) goOpt(std::integral_constant<int, 32>{}); }
        else if (last <= 48) goOpt(std::integral_constant<int, 48>{});
        else                 goOpt(std::integral_constant<int, 64>{});
      };
      if (useQk8) {
        if (useW4) disp5s3(std::true_type{}, std::true_type{},  std::true_type{});
        else       disp5s3(std::true_type{}, std::false_type{}, std::true_type{});
      } else if (useW4) {
        if (pv.e8 > 0.f) disp5s3(std::true_type{},  std::true_type{}, std::false_type{});
        else             disp5s3(std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        if (pv.e8 > 0.f) disp5s3(std::true_type{},  std::false_type{}, std::false_type{});
        else             disp5s3(std::false_type{}, std::false_type{}, std::false_type{});
      }
      return;
    }
    const int rem6 = QT % 6;
    static const int vt5Env = getenv("AF3_TOK_VT8_5WG") ? atoi(getenv("AF3_TOK_VT8_5WG")) : -1;
    const bool can6 = (rem6 == 0 || rem6 == 1 || rem6 == 4);
    const bool pick5 = (vt5Env > 0) || !can6 || (vt5Env < 0 && QT >= 22) || (useQk8 && pv.e8 <= 0.f);
    if (!pick5) {
      const int n6 = (rem6 == 1) ? ((QT - 7) / 6) : (QT / 6);
      const int c6 = 5 * n6;
      const int perH = c6 + (rem6 == 1 ? 6 : (rem6 == 4 ? 4 : 0));
      pv.items = heads * perH; pv.perH = perH; pv.c6 = c6; pv.rem = rem6;
      const unsigned gr = (unsigned)std::min(pv.items, sms);
      auto go6v = [&](auto e8Tag, auto lwTag, auto qk8Tag) {
        auto kernel = tok90_6wg_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6WgVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(gr), dim3(Lay6WgVT::THREADS), (size_t)Lay6WgVT::BYTES, pv);
      };
      auto disp6v = [&](auto e8Tag, auto qk8Tag) {
        if (last <= 16)      go6v(e8Tag, std::integral_constant<int, 16>{}, qk8Tag);
        else if (last <= 32) go6v(e8Tag, std::integral_constant<int, 32>{}, qk8Tag);
        else if (last <= 48) go6v(e8Tag, std::integral_constant<int, 48>{}, qk8Tag);
        else                 go6v(e8Tag, std::integral_constant<int, 64>{}, qk8Tag);
      };
      if (useQk8)           disp6v(std::true_type{},  std::true_type{});
      else if (pv.e8 > 0.f) disp6v(std::true_type{},  std::false_type{});
      else                  disp6v(std::false_type{}, std::false_type{});
      return;
    } else {
      const int qtEven = (QT + 1) & ~1;
      pv.qtEven = qtEven; pv.items = heads * qtEven;
      const unsigned gr = (unsigned)std::min(pv.items, sms);
      auto go5v = [&](auto e8Tag, auto lwTag, auto qk8Tag) {
        auto kernel = tok90_5wg_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5WgVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(gr), dim3(Lay5WgVT::THREADS), (size_t)Lay5WgVT::BYTES, pv);
      };
      auto disp5v = [&](auto e8Tag, auto qk8Tag) {
        if (last <= 16)      go5v(e8Tag, std::integral_constant<int, 16>{}, qk8Tag);
        else if (last <= 32) go5v(e8Tag, std::integral_constant<int, 32>{}, qk8Tag);
        else if (last <= 48) go5v(e8Tag, std::integral_constant<int, 48>{}, qk8Tag);
        else                 go5v(e8Tag, std::integral_constant<int, 64>{}, qk8Tag);
      };
      if (useQk8) {
        if (pv.e8 > 0.f) disp5v(std::true_type{},  std::true_type{});
        else             disp5v(std::false_type{}, std::true_type{});
      } else {
        if (pv.e8 > 0.f) disp5v(std::true_type{},  std::false_type{});
        else             disp5v(std::false_type{}, std::false_type{});
      }
      return;
    }
  }
  static const bool tok600Ws  = !(getenv("AF3_TOK_600_WS") && !atoi(getenv("AF3_TOK_600_WS")));
  static const bool tok7wg600 = !(getenv("AF3_TOK_7WG_600") && !atoi(getenv("AF3_TOK_7WG_600")));
  if (tok600Ws && rows == 5 && heads == 16 && QT == 10 && sms >= 114 && usePvHacc) {
    const int extraHeads = (sms >= 128) ? std::min(16, sms - 128) : 0;
    Params p6w = p;
    p6w.c6 = extraHeads;
    p6w.items = 128 + extraHeads;
    p6w.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    const unsigned gr6w = (unsigned)std::min(p6w.items, sms);
    auto launch6w = [&](auto e8Tag, auto apxTag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      constexpr int AP = decltype(apxTag)::value;
      auto go6w = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_6wg600_wsK<E8, LW, true, AP>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg600::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(gr6w), dim3(Lay6Wg600::THREADS), (size_t)Lay6Wg600::BYTES, p6w);
      };
      if (last <= 16)      go6w(std::integral_constant<int, 16>{});
      else if (last <= 32) go6w(std::integral_constant<int, 32>{});
      else if (last <= 48) go6w(std::integral_constant<int, 48>{});
      else                 go6w(std::integral_constant<int, 64>{});
    };
    auto disp6w = [&](auto e8Tag) {
      if (tokApMode == 2)      launch6w(e8Tag, std::integral_constant<int, 2>{});
      else if (tokApMode == 1) launch6w(e8Tag, std::integral_constant<int, 1>{});
      else                     launch6w(e8Tag, std::integral_constant<int, 0>{});
    };
    if (p6w.e8 > 0.f) disp6w(std::true_type{});
    else              disp6w(std::false_type{});
    return;
  }
  if (tok7wg600 && rows == 5 && heads == 16 && QT == 10 && sms >= 128) {
    R2TailParams p7{};
    static_cast<Params&>(p7) = p;
    p7.items = 128; p7.qkvg = qkvg;
    p7.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto launch7 = [&](auto e8Tag, auto haccTag, auto apxTag) {
      constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value;
      constexpr int AP = decltype(apxTag)::value;
      auto go7 = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_7wg600K<E8, LW, HA, AP, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(128u), dim3(Lay7Wg::THREADS), (size_t)Lay7Wg::BYTES, p7);
      };
      if (last <= 16)      go7(std::integral_constant<int, 16>{});
      else if (last <= 32) go7(std::integral_constant<int, 32>{});
      else if (last <= 48) go7(std::integral_constant<int, 48>{});
      else                 go7(std::integral_constant<int, 64>{});
    };
    auto disp7 = [&](auto e8Tag) {
      if (tokApMode == 2)      launch7(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
      else if (tokApMode == 1) launch7(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
      else if (usePvHacc)      launch7(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
      else                     launch7(e8Tag, std::false_type{}, std::integral_constant<int, 0>{});
    };
    if (p7.e8 > 0.f) disp7(std::true_type{});
    else disp7(std::false_type{});
    return;
  }
  static const int tok5s2qEnv = getenv("AF3_TOK_5S2Q") ? atoi(getenv("AF3_TOK_5S2Q")) : 1;
  static const int tok5s2q800 = getenv("AF3_TOK_5S2Q_800") ? atoi(getenv("AF3_TOK_5S2Q_800")) : 2;
  const bool use5s2q = tok5s2qEnv > 0 && rows == 5 && heads == 16 && sms >= 128 && usePvHacc &&
                       (tokApMode == 2 || tokApMode == 0) &&
                       (QT == 16 || (tok5s2q800 > 0 && QT == 13 && (tokApMode == 0 || tok5s2q800 >= 2)));
  if (use5s2q) {
    static const int tok468Env = getenv("AF3_TOK_468") ? atoi(getenv("AF3_TOK_468")) : 1;
    if (tok468Env > 0 && QT == 13 && sms >= 132 && tokApMode == 2 && p.e8 == 0.f) {
      p.items = 132;
      p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto go468 = [&](auto lwTag, auto optTag) {
        auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 4, decltype(optTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2q::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(132u), dim3(Lay5s2q::THREADS), (size_t)Lay5s2q::BYTES, p);
      };
      auto go468Opt = [&](auto lwTag) {
        if (tok5sOpt) go468(lwTag, std::true_type{});
        else          go468(lwTag, std::false_type{});
      };
      if (last <= 16)      go468Opt(std::integral_constant<int, 16>{});
      else if (last <= 32) go468Opt(std::integral_constant<int, 32>{});
      else if (last <= 48) go468Opt(std::integral_constant<int, 48>{});
      else                 go468Opt(std::integral_constant<int, 64>{});
      return;
    }
    const int qPairs = (QT + 1) / 2;
    p.items = heads * qPairs;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    auto launch5s2 = [&](auto e8Tag, auto apTag) {
      auto go = [&](auto lwTag, auto optTag) {
        auto kernel = tok90_5s2qK<decltype(e8Tag)::value, decltype(lwTag)::value, true, decltype(apTag)::value, decltype(optTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2q::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3((unsigned)p.items), dim3(Lay5s2q::THREADS), (size_t)Lay5s2q::BYTES, p);
      };
      auto goOpt = [&](auto lwTag) {
        if (tok5sOpt) go(lwTag, std::true_type{});
        else          go(lwTag, std::false_type{});
      };
      if (last <= 16)      goOpt(std::integral_constant<int, 16>{});
      else if (last <= 32) goOpt(std::integral_constant<int, 32>{});
      else if (last <= 48) goOpt(std::integral_constant<int, 48>{});
      else                 goOpt(std::integral_constant<int, 64>{});
    };
    if (p.e8 > 0.f) {
      if (tokApMode == 2) launch5s2(std::true_type{}, std::integral_constant<int, 2>{});
      else                launch5s2(std::true_type{}, std::integral_constant<int, 0>{});
    } else {
      if (tokApMode == 2) launch5s2(std::false_type{}, std::integral_constant<int, 2>{});
      else                launch5s2(std::false_type{}, std::integral_constant<int, 0>{});
    }
    return;
  }
  static const int tok5s3q16Env = getenv("AF3_TOK_5S3Q") ? atoi(getenv("AF3_TOK_5S3Q")) : 1;
  static const int tok469_16Env = getenv("AF3_TOK_469") ? atoi(getenv("AF3_TOK_469")) : 1;
  if (tok469_16Env > 0 && tok5s3q16Env > 0 && rows == 5 && heads == 16 && QT == 19 && sms >= 132 && usePvHacc && tokApMode == 2 && p.e8 == 0.f) {
    Params6Wg2q p62{};
    static_cast<Params&>(p62) = p;
    p62.items = 132;
    p62.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p62.mq1  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto go62 = [&](auto lwTag) {
      auto kernel = tok90_6wg2qK<decltype(lwTag)::value>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg2q::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(132u), dim3(Lay6Wg2q::THREADS), (size_t)Lay6Wg2q::BYTES, p62);
    };
    if (last <= 16)      go62(std::integral_constant<int, 16>{});
    else if (last <= 32) go62(std::integral_constant<int, 32>{});
    else if (last <= 48) go62(std::integral_constant<int, 48>{});
    else                 go62(std::integral_constant<int, 64>{});
    return;
  }
  if (tok5s3q16Env > 0 && rows == 5 && heads == 16 && QT >= 20 && QT <= 22 && last > 48 && sms >= 128 && usePvHacc && tokApMode == 2 && p.e8 == 0.f) {
    const int nPair = (3 - (QT % 3)) % 3, perH = (QT - 2 * nPair) / 3 + nPair;
    p.items = heads * perH;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
    p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    auto go5s3k = [&](auto optTag) {
      auto kernel = tok90_5s3qK<false, 64, true, 2, decltype(optTag)::value>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s3q::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3((unsigned)p.items), dim3(Lay5s3q::THREADS), (size_t)Lay5s3q::BYTES, p);
    };
    if (tok5sOpt) go5s3k(std::true_type{});
    else          go5s3k(std::false_type{});
    return;
  }
  static const bool tok5wg = !(getenv("AF3_TOK_5WG") && !atoi(getenv("AF3_TOK_5WG"))); // 0=off; auto-fires when 5-WG drops a wave (1000: 3->2, 1400: 4->3 on 132 SMs)
  const int items5 = heads * QT;
  const bool use5wg = tok5wg && rows == 5 && (QT & 1) == 0 && QT >= 10 && ((items5 + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const bool tokPack = !(getenv("AF3_TOK_2X2_PACK") && !atoi(getenv("AF3_TOK_2X2_PACK")));
  const int QGP = QT / 2;
  const bool has2H = (QT & 3) == 1;
  const int QGQ = has2H ? (QT / 4) : QGN4;
  const int nReg = heads * (2 * QGP + QGQ);
  const int packedItems = nReg + heads + (has2H ? (heads / 2) : 0);
  const bool usePack = tokPack && rows == 5 && (QT & 1) == 1 && (heads & 1) == 0 && QT >= 5 &&
                       ((packedItems + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const int tok6wg = getenv("AF3_TOK_6WG") ? atoi(getenv("AF3_TOK_6WG")) : 2; // 0=off, 1=all eligible (QT>=10, rem in {0,1,4}), 2=wave-drop vs C99 (5WG/pack/orig)
  const int rem6 = QT % 6;
  if (tok6wg > 0 && rows == 5 && QT >= 10 && (rem6 == 0 || rem6 == 1 || rem6 == 4)) {
    const int n6 = (rem6 == 1) ? ((QT - 7) / 6) : (QT / 6);
    const int c6 = 5 * n6;
    const int perH = c6 + (rem6 == 1 ? 6 : (rem6 == 4 ? 4 : 0));
    const int items6 = heads * perH;
    int oldRounds = (origItems + sms - 1) / sms;
    if (use5wg)  oldRounds = std::min(oldRounds, (items5 + sms - 1) / sms);
    if (usePack) oldRounds = std::min(oldRounds, (packedItems + sms - 1) / sms);
    const bool dropWave = (items6 + sms - 1) / sms < oldRounds;
    if (tok6wg == 1 || dropWave) {
      SixWgParams p6{};
      static_cast<Params&>(p6) = p;
      p6.items = items6; p6.qkvg = qkvg; p6.perH = perH; p6.c6 = c6; p6.rem = rem6;
      p6.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      const unsigned grid6 = (unsigned)std::min(p6.items, sms);
      auto launch6 = [&](auto e8Tag, auto haccTag, auto apxTag) {
        constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value;
        constexpr int AP = decltype(apxTag)::value;
        auto go6 = [&](auto lwTag) {
          constexpr int LW = decltype(lwTag)::value;
          auto kernel = tok90_6wgK<E8, LW, HA, HA, AP, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3(grid6), dim3(Lay6Wg::THREADS), (size_t)Lay6Wg::BYTES, p6);
        };
        if (last <= 16)      go6(std::integral_constant<int, 16>{});
        else if (last <= 32) go6(std::integral_constant<int, 32>{});
        else if (last <= 48) go6(std::integral_constant<int, 48>{});
        else                 go6(std::integral_constant<int, 64>{});
      };
      auto disp6 = [&](auto e8Tag) {
        if (tokApMode == 2)      launch6(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
        else if (tokApMode == 1) launch6(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
        else if (usePvHacc)      launch6(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
        else                     launch6(e8Tag, std::false_type{}, std::integral_constant<int, 0>{});
      };
      if (p6.e8 > 0.f) disp6(std::true_type{});
      else disp6(std::false_type{});
      return;
    }
  }
  if (use5wg) {
    p.items = items5;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    const unsigned grid5 = (unsigned)std::min(p.items, sms);
    auto launch5 = [&](auto e8Tag, auto haccTag, auto apxTag) {
      constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value;
      constexpr int AP = decltype(apxTag)::value;
      auto go5 = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_5wgK<E8, LW, HA, AP, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(grid5), dim3(Lay5Wg::THREADS), (size_t)Lay5Wg::BYTES, p);
      };
      if (last <= 16)      go5(std::integral_constant<int, 16>{});
      else if (last <= 32) go5(std::integral_constant<int, 32>{});
      else if (last <= 48) go5(std::integral_constant<int, 48>{});
      else                 go5(std::integral_constant<int, 64>{});
    };
    auto disp5 = [&](auto e8Tag) {
      if (tokApMode == 2)      launch5(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
      else if (tokApMode == 1) launch5(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
      else if (usePvHacc)      launch5(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
      else                     launch5(e8Tag, std::false_type{}, std::integral_constant<int, 0>{});
    };
    if (p.e8 > 0.f) disp5(std::true_type{});
    else disp5(std::false_type{});
    return;
  }
  p.pack = usePack;
  p.items = p.pack ? packedItems : origItems;
  const unsigned grid = (unsigned)std::min(p.items, sms);
  p.packFirst = p.pack ? (nReg % (int)grid) : 0;
  const int tok2x2Pipe = tok2x2PipeEnv(); // 0=off, 1=pipe, 2=pipe+erel
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto lwTag, auto pipeTag, auto erelTag, auto haccTag, auto apxTag) {
      constexpr int LW = decltype(lwTag)::value;
      constexpr bool PP = decltype(pipeTag)::value, ER = decltype(erelTag)::value, HA = decltype(haccTag)::value;
      constexpr int AP = decltype(apxTag)::value;
      using L = Lay2x2<PP>;
      auto kernel = tok90_2x2K<E8, LW, true, true, PP, ER, HA, AP>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    auto goPipe = [&](auto lwTag) {
      if (tokApMode == 2 && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{});
      else if (tokApMode == 1 && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{});
      else if (usePvHacc && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{});
      else if (tok2x2Pipe >= 2) go(lwTag, std::true_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
      else if (tok2x2Pipe == 1) go(lwTag, std::true_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
      else go(lwTag, std::false_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
    };
    if (last <= 16)      goPipe(std::integral_constant<int, 16>{});
    else if (last <= 32) goPipe(std::integral_constant<int, 32>{});
    else if (last <= 48) goPipe(std::integral_constant<int, 48>{});
    else                 goPipe(std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) launch(std::true_type{});
  else launch(std::false_type{});
}

template <bool QKV = false>
inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const int sms = tokDeviceSms();
  static const bool tokR2 = !(getenv("AF3_TOK_R2") && !atoi(getenv("AF3_TOK_R2")));
  if constexpr (!QKV) {
    if (tokUse2x2(n, heads, rows, sms))
      return run2x2(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  // Five samples at 16 heads give 80 items per query tile. With R=2, MB=2,
  // two query warpgroups share K+V TMA tiles (halving K/V L2 traffic), and
  // OOB tail warpgroups skip all TMAs and exit early.
  if (sms >= 114 && rows == 5 && heads == 16) {
    if constexpr (!QKV) {
      if (tokR3Env() && sms >= 132 && n >= 513 && n <= 528)
        return runR3OneWave<9>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokUseR3_400(n, heads, rows, sms))
        return runR3OneWave<7>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokUseR4_200(n, heads, rows, sms))
        return runR4OneWave(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokR2 && n >= 193 && n <= 576) {
        const int items = ((n + BQ - 1) / BQ + 1) / 2 * heads * (int)rows;
        if (items <= sms * 2) return runR2Single<2, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        if (TOK90_E8 > 0.f)   return runR2Single<2, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        return runR2Single<3, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      }
    }
    if (n >= 193 && n <= 384) return runR<1, 2, 4, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (n >= 513 && n <= 576) return runR<1, 3, 3, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  if (n <= 1024 && rows * heads * ((n + BQ - 1) / BQ) <= (size_t)4 * sms) runR<1, 4, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else runR<2, 4, 1, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
// tok90 beats flashGridHalf at every tested shape on both GH200 and H100 PCIe (test_tok90 with run's <2,3,1>:
// on H100 PCIe 1,024x5 122.7 vs 164.6 us, 1,024x8 180.7 vs 260.6, 1,664x5 329.9 vs 414.0, 2,048x5 470.7 vs 605.5;
// hopper-sync's slower H100 numbers matched test_tok90's <1,3,1> default, which run() never dispatches)
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
}  // namespace tk90
