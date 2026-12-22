// tout90.cuh - the triangle multiplication's output kernel on Hopper (sm_90a), triangleOutK's contract (fused256.cuh) at 128 channels
// for a bf16 product, an f16 gate and a bf16 pair: pair[(i, j)] += (LN_c(prod[:, i Lp + j]) Wout) * sigmoid(t2[i Lp + j]).
// Persistent blocks of R warpgroups, each streaming 64-position tiles of one pair row through stages of its own: the product tile
// (channel-major, a 3-d box), the gate tile and the pair tile it updates, all by TMA; the product goes into registers by
// ldmatrix.trans as the A fragments, the centre norm is taken there (a row's 128 channels lie in a quad), eight m64n128k16
// products against the resident weight, the gate and the residual formed in the pair tile and stored by TMA.
// (The form is ESMFold2's triOut90K, ef2/src/pair90.cuh, at this model's width and with the gate read rather than recomputed.)
#pragma once
#include "gin90.cuh"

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
namespace tout90 {
constexpr int C = 128, KS = C / 16, STG = 49152;                    // a stage: the product tile 16 KB, the gate tile 16 KB, the pair tile 16 KB
template <int R, int NST> struct Lay {
  static constexpr int W_O = R * NST * STG, GB_O = W_O + 32768, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8 + 1024, NTHR = R * 128;
};
static_assert(Lay<4, 1>::SMEM <= 232448 && Lay<2, 2>::SMEM <= 232448, "tout90 shared memory");

struct Params {
  CUtensorMap mprod;         // the product bf16 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 128}, 128B swizzle
  CUtensorMap mt2;           // the gate f16 [Lp Lp][C]: dims {C, Lp Lp, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta;
  const float* ob;           // (the output projection's bias, AlphaFold 2's; or null)
  int L, Lp, tilesRow, tiles;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) tout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mt2, &p.mp, &p.mw);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    load3(st, &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      load3(st + 16384 + sl * 8192, &p.mt2, full + s, 64 * sl, i * p.Lp + j0, 0);
      load3(st + 32768 + sl * 8192, &p.mp, full + s, 64 * sl, j0, i);
    }
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    float acc[64];
    barWait(full + s, (k / NST) & 1);
    // ---- the product tile ([128 channels][64 positions], a channel a 128-byte row) into the A fragments by ldmatrix.trans: matrix
    //      m = lane >> 3 is channels 16 ks + 8 (m >> 1) .., positions 16 wiw + 8 (m & 1) ..; then the centre norm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(acc, fa[0], wlo, whi); mmaRS<32>(acc, fa[1], wlo, whi); mmaRS<64>(acc, fa[2], wlo, whi); mmaRS<96>(acc, fa[3], wlo, whi);
    mmaRS<16384>(acc, fa[4], wlo, whi); mmaRS<16384 + 32>(acc, fa[5], wlo, whi); mmaRS<16384 + 64>(acc, fa[6], wlo, whi); mmaRS<16384 + 96>(acc, fa[7], wlo, whi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // ---- the gate and the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    const uint8_t* sT = smem + s * STG + 16384;
    uint8_t* sP = smem + s * STG + 32768;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(sT + off)), gb = __half22float2(*reinterpret_cast<const __half2*>(sT + off + 1024));
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      float2 bo = make_float2(0.f, 0.f);
      if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, at least 64 positions a row, no output bias, enough
// tiles to fill the persistent blocks
template <int R = 2, int NST = 2>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const half* t2, float* pair, int L, int Lp,
                const float* ob = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = Lay<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, plane, 1 }, { (uint64_t)C * 2, plane * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of; p.ob = ob; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((tout90K<R, NST>), (size_t)LY::SMEM, "tout90::tout90K"); attr = true; }
  tout90K<R, NST><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}

// ---- gated output kernel: computes sigmoid(LN_in(pair) Wg + gb) from the pair tile already loaded for the residual,
// eliminating tin90's t2 write & read (134 MB/call at 512 tokens, 536 MB/call at 1,024). Each of R warpgroups streams
// 64-position tiles through NST private 32 KB stages (prod 16 KB + pair 16 KB); Wout (32 KB) and Wg (32 KB) stay resident.
constexpr int STGG = 32768;
template <int R, int NST> struct LayG {
  static constexpr int WO_O = R * NST * STGG, WG_O = WO_O + 32768, F_O = WG_O + 32768;
  static constexpr int BAR_O = F_O + 4 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8, NTHR = R * 128;
};
static_assert(LayG<2, 2>::SMEM <= 232448, "toutg90 shared memory");

// LN(x) W = n(x) (diag(g) W) + (b W): a LayerNorm's scale folded into the weight after it, its offset into a bias (f32), so
// the kernel normalises with one FMA an element and no scale/offset loads. (AF3_TOUT_FOLD=0: the scale and offset in the kernel)
__global__ void foldLnK(const half* __restrict__ w, const float* __restrict__ g, const float* __restrict__ b, const float* __restrict__ bias0,
                        half* __restrict__ t, float* __restrict__ bias, int rnd = 0) {
  const int n = blockIdx.x, k = threadIdx.x;                         // a block an output column, a thread an input channel
  const float wk = __half2float(w[(size_t)k * C + n]);
  t[(size_t)n * C + k] = wRoundH(__float2half_rn(g[k] * wk), rnd);   // K-major: [n][k] (rnd: wRound16(16))
  float v = b[k] * wk;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  __shared__ float part[C / 32];
  if ((k & 31) == 0) part[k >> 5] = v;
  __syncthreads();
  if (k == 0) bias[n] = part[0] + part[1] + part[2] + part[3] + (bias0 ? bias0[n] : 0.f);
}
struct Folded { const half* w; const float* bias; };
// made once a (weight, scale) pair and forgotten with the other derived weights (the weights are the model's, never a job's)
inline Folded foldLn(const half* w, const float* g, const float* b, const float* bias0) {
  struct Key { const half* w; const float* g; const float* b; const float* z; int rnd; bool operator<(const Key& o) const {
    return std::tie(w, g, b, z, rnd) < std::tie(o.w, o.g, o.b, o.z, o.rnd); } };
  static LF_TLS std::map<Key, std::pair<half*, float*>> made;       // (one allocation a pair: the weight, then its bias)
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second.first, STREAM)); made.clear(); });
    hooked = true;
  }
  const int rnd = wRound16(16);
  const Key key{ w, g, b, bias0, rnd };
  auto it = made.find(key);
  if (it != made.end()) return { it->second.first, it->second.second };
  half* t;
  CK(cudaMalloc(&t, (size_t)C * C * 2 + (size_t)C * 4));
  float* bias = reinterpret_cast<float*>(t + C * C);
  // (outside a capture on the fold's stream, else on a stream of its own, waited for: ptc::kMajor's rule)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) foldLnK<<<C, C, 0, STREAM>>>(w, g, b, bias0, t, bias, rnd);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldLnK<<<C, C, 0, side>>>(w, g, b, bias0, t, bias, rnd);
    CK(cudaStreamSynchronize(side));
  }
  made[key] = { t, bias };
  return { t, bias };
}

// ---- (claude, E8 - AF3_TOUT_E8, 8-bit --approx: Wo and Wg of toutg90K / toutGin90K in e4m3, m64n128k32 RS WGMMAs, half the
// instructions of the f16 k16 chains - these kernels are power-bound, time follows instructions) ----
// The LN outputs (|v| <= sqrt(127): folded LNs) go to e4m3 at scale 1 straight from f32 (cvt.rn.satfinite.e4m3x2.f32, as packH did
// to f16), into the f16 fragments' slots; e8Frag then packs fragments ks, ks + 1 into one k32 fragment WITHOUT shuffles, because the
// weights' K is permuted to match at prep (packE8K's order, gout90.cuh: slot k <- channel (k & ~15) + 8 ((k & 3) >> 1) + 2 ((k >> 2) & 3)
// + (k & 1)). The weights at a power-of-two scale sw (<= 448 / max|w|); 2^-sw undone in the epilogue's existing FMA / bf16x2 constant
#if LF_GIN90
__device__ __forceinline__ uint32_t e8x2t(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ void e8Frag(uint32_t (&a8)[4][4], const uint32_t (&a)[8][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a8[j][0] = a[2 * j][0] | (a[2 * j][2] << 16); a8[j][1] = a[2 * j][1] | (a[2 * j][3] << 16);
    a8[j][2] = a[2 * j + 1][0] | (a[2 * j + 1][2] << 16); a8[j][3] = a[2 * j + 1][1] | (a[2 * j + 1][3] << 16);
  }
}

// ---- (#611b) Half-byte E4M3 prod reader (SWIZZLE_64B, ldmatrix.x4.trans + PRMT + post-LN SHFL) & pass-0 BF16 amax ----
template <int N4>
__device__ __forceinline__ void loadProdE8Sw64(uint32_t (&raw8)[N4][4], uint32_t uProd, int wiw, int lane) {
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t m0 = (lane >= 16) ? 0x7531u : 0x6420u;
  const uint32_t m1 = (lane >= 16) ? 0x6420u : 0x7531u;
#pragma unroll
  for (int k32 = 0; k32 < 4; ++k32) {
    const uint32_t ch = 32u * k32 + 8u * m + r8;
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(uProd + 64u * ch + 16u * ((uint32_t)wiw ^ ((ch >> 1) & 3u))) : "memory");
    raw8[k32][0] = __byte_perm(r0, r1, m0);
    raw8[k32][1] = __byte_perm(r0, r1, m1);
    raw8[k32][2] = __byte_perm(r2, r3, m0);
    raw8[k32][3] = __byte_perm(r2, r3, m1);
  }
}
__device__ __forceinline__ float2 e4x2ToF2(uint16_t e2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
template <int NF, int NR>
__device__ __forceinline__ void lnProdE8ToFa8(uint32_t (&fa8)[NF][4], uint32_t (&raw8)[NR][4], float epsScaled, int g, int q) {
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a0 = e4x2ToF2((uint16_t)(raw8[j][0] & 0xffffu)), a1 = e4x2ToF2((uint16_t)(raw8[j][0] >> 16));
    const float2 a2 = e4x2ToF2((uint16_t)(raw8[j][2] & 0xffffu)), a3 = e4x2ToF2((uint16_t)(raw8[j][2] >> 16));
    const float2 b0 = e4x2ToF2((uint16_t)(raw8[j][1] & 0xffffu)), b1 = e4x2ToF2((uint16_t)(raw8[j][1] >> 16));
    const float2 b2 = e4x2ToF2((uint16_t)(raw8[j][3] & 0xffffu)), b3 = e4x2ToF2((uint16_t)(raw8[j][3] >> 16));
    sa += ((a0.x + a0.y) + (a1.x + a1.y)) + ((a2.x + a2.y) + (a3.x + a3.y));
    va = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, fmaf(a1.y, a1.y,
         fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, va))))))));
    sb += ((b0.x + b0.y) + (b1.x + b1.y)) + ((b2.x + b2.y) + (b3.x + b3.y));
    vb = fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, fmaf(b1.y, b1.y,
         fmaf(b2.x, b2.x, fmaf(b2.y, b2.y, fmaf(b3.x, b3.x, fmaf(b3.y, b3.y, vb))))))));
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
  const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + epsScaled);
  const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + epsScaled);
  const float mArA = -mA * rA, mBrB = -mB * rB;
  auto norm4 = [](uint32_t u, float r, float mr) -> uint32_t {
    const float2 f0 = e4x2ToF2((uint16_t)(u & 0xffffu));
    const float2 f1 = e4x2ToF2((uint16_t)(u >> 16));
    return e8x2t(fmaf(f0.x, r, mr), fmaf(f0.y, r, mr)) | (e8x2t(fmaf(f1.x, r, mr), fmaf(f1.y, r, mr)) << 16);
  };
  uint32_t q8[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q8[j][0] = norm4(raw8[j][0], rA, mArA);
    q8[j][1] = norm4(raw8[j][1], rB, mBrB);
    q8[j][2] = norm4(raw8[j][2], rA, mArA);
    q8[j][3] = norm4(raw8[j][3], rB, mBrB);
  }
  const int src0 = (((g >> 1) + ((g & 1) << 2)) << 2) | q;
  const int src1 = src0 ^ 16;
  const bool isOdd = (g & 1) != 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v0A = __shfl_sync(~0u, q8[j][0], src0), v0B = __shfl_sync(~0u, q8[j][1], src1);
    const uint32_t v1A = __shfl_sync(~0u, q8[j][2], src0), v1B = __shfl_sync(~0u, q8[j][3], src1);
    fa8[j][0] = isOdd ? v0B : v0A;
    fa8[j][1] = isOdd ? v0A : v0B;
    fa8[j][2] = isOdd ? v1B : v1A;
    fa8[j][3] = isOdd ? v1A : v1B;
  }
}
template <int NK>
__device__ __forceinline__ void amaxAccumBf16(uint32_t& amaxB, const uint32_t (&fa)[NK][4]) {
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    asm("max.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(amaxB) : "r"(fa[ks][0]));
    asm("max.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(amaxB) : "r"(fa[ks][1]));
    asm("max.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(amaxB) : "r"(fa[ks][2]));
    asm("max.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(amaxB) : "r"(fa[ks][3]));
  }
}
__device__ __forceinline__ void amaxFlushBf16(uint32_t amaxB, float* dAmax, int lane) {
  if (!dAmax) return;
  uint32_t m0 = amaxB & 0x7fffu, m1 = (amaxB >> 16) & 0x7fffu;
  uint32_t mm = m0 > m1 ? m0 : m1;
  if (mm >= 0x7f80u) mm = 0u;
  mm = __reduce_max_sync(~0u, mm);
  if (lane == 0 && mm) atomicMax(reinterpret_cast<unsigned*>(dAmax), mm << 16);
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void mmaE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
#endif
// w [N][K] f16 (K-major, the folded weight) -> [N][128] e4m3 bytes in the permuted K order, x scale
__global__ void toutPackE8K(const half* w, uint8_t* out, float scale) {
  const int n = blockIdx.x, k = threadIdx.x;      // (<<<128, 128>>>)
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * 128 + ch]) * scale);
  out[(size_t)n * 128 + k] = *reinterpret_cast<const uint8_t*>(&e);
}
__global__ void toutAbsMaxK(const half* w, int n, unsigned* out) {
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = fabsf(__half2float(w[i])); m = v <= 65504.f ? fmaxf(m, v) : __int_as_float(0x7f800000); }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}

// (opus: every reader of the contraction's product is bounded at L - its padding rows and columns >= L are never read, the
// tensor maps zero-filling there - so the contraction may leave them unwritten (Fable's clipped store). Physical strides stay Lp)
struct ParamsG {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *gc, *bc, *gi, *bi, *ob, *gb;
  int L, Lp, tilesRow, tiles;
  // (claude, AF3_TOUT_TAIL: a row's last w <= 8 positions are tiled ACROSS rows - 8 rows of 8 positions a tile, the tensor maps
  // mprodT / mpT with those boxes - instead of one mostly-empty 64-wide tile a row. Each position's arithmetic is its own, so the
  // bytes are the same; the tiles are fewer: 200 tokens 800 -> 625. tilesRow is then the FULL tiles a row and tailRows the rows a
  // tail tile holds, 0 for none. The general mechanism takes w' = 16 / 32 too; they measured flat, so the host takes only 8)
  CUtensorMap mprodT, mpT;
  int tailRows;
  uint32_t e8kg = 0x3F003F00u; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
};

template <int R, int NST, bool FOLD = false, bool E8 = false>
__global__ void __launch_bounds__(R * 128, 1) toutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using LY = LayG<R, NST>;
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUT_RSM) || AF3_TOUT_RSM) && (!defined(AF3_TOUT_BFG) || AF3_TOUT_BFG)
  constexpr bool BFG = FOLD;     // the gate in bf16x2 and the residual one fma.rn.bf16x2 a pair (folded form only)
#else
  constexpr bool BFG = false;
#endif
  static_assert(!E8 || BFG, "E8: the bf16x2 gate and residual forms carry its scales");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O;
  uint8_t* sWg = smem + LY::WG_O;
  float* sGc = reinterpret_cast<float*>(smem + LY::F_O);
  float* sBc = sGc + tout90::C; float* sGi = sBc + tout90::C; float* sBi = sGi + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (FOLD) {
    for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.ob[i]; sGi[i] = p.gb[i]; }   // (the folded biases)
    if constexpr (BFG)                                                                         // (sBc: 0.5 x the gate's, bf16x2)
      for (int i = tid; i < tout90::C / 2; i += LY::NTHR) reinterpret_cast<uint32_t*>(sBc)[i] = packB(0.5f * p.gb[2 * i], 0.5f * p.gb[2 * i + 1]);
  } else {
    for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.gc[i]; sBc[i] = p.bc[i]; sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; }
  }
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg);
    if (p.tailRows) pfTmaps(&p.mprodT, &p.mpT);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (E8) {
      barExpect(wBar, 32768);
      tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWg), &p.mwg, wBar, 0, 0);
    } else {
    barExpect(wBar, 65536);
    tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  const int fullTiles = p.L * p.tilesRow;
  auto where = [&](int t, int& i, int& j0) {        // (a tail tile: rows i .. i + tailRows - 1 from column tilesRow * 64)
    if (t < fullTiles) { i = t / p.tilesRow; j0 = (t % p.tilesRow) * 64; return false; }
    i = (t - fullTiles) * p.tailRows; j0 = p.tilesRow * 64; return true;
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    int i, j0; const bool tl = where(t, i, j0);
    const uint32_t st = su(smem) + s * STGG;
    barExpect(full + s, STGG);
    load3(st, tl ? &p.mprodT : &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) load3(st + 16384 + sl * 8192, tl ? &p.mpT : &p.mp, full + s, 64 * sl, j0, i);
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  auto PK = [](float x, float y) -> uint32_t { if constexpr (E8) return e8x2t(x, y); else return packH(x, y); };
  uint32_t af8[4][4], fa8[4][4];
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    int i, j0; const bool tl = where(t, i, j0);
    const uint32_t st = su(smem) + s * STGG;
    uint8_t* sP = smem + s * STGG + 16384;
    const uint32_t pswz = tl ? 0u : 7u;      // (a tail tile's product arrives unswizzled: its rows are narrower than 128 B)
    barWait(full + s, (k / NST) & 1);
    // 1) LN_in(pair) from sP into af[8][4], then issue Wg WGMMA
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
        const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        af[ks][0] = PK(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
        af[ks][1] = PK(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
        af[ks][2] = PK(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
        af[ks][3] = PK(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf(fmaf(bflo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][0]), rA, mArA), g0.y, c0.y));
        af[ks][1] = packH(fmaf(fmaf(bflo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][1]), rB, mBrB), g0.y, c0.y));
        af[ks][2] = packH(fmaf(fmaf(bflo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][2]), rA, mArA), g1.y, c1.y));
        af[ks][3] = packH(fmaf(fmaf(bflo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
      }
#endif
    }
    float acc[64];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    if constexpr (E8) {
      e8Frag(af8, af);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      mmaE8<0, 0>(acc, af8[0], wglo, wghi); mmaE8<32>(acc, af8[1], wglo, wghi); mmaE8<64>(acc, af8[2], wglo, wghi); mmaE8<96>(acc, af8[3], wglo, wghi);
    } else {
    wgFence();
    mmaRS0<0>(acc, af[0], wglo, wghi); mmaRS<32>(acc, af[1], wglo, wghi); mmaRS<64>(acc, af[2], wglo, wghi); mmaRS<96>(acc, af[3], wglo, wghi);
    mmaRS<16384>(acc, af[4], wglo, wghi); mmaRS<16384 + 32>(acc, af[5], wglo, wghi); mmaRS<16384 + 64>(acc, af[6], wglo, wghi); mmaRS<16384 + 96>(acc, af[7], wglo, wghi);
    }
    wgCommit();
    // 2) while Wg WGMMA runs, load sProd and run LN_c(prod) into fa[8][4]
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & pswz)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fa[ks][0] = PK(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
        fa[ks][1] = PK(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
        fa[ks][2] = PK(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
        fa[ks][3] = PK(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGc + k0), c0 = *reinterpret_cast<const float2*>(sBc + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGc + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBc + k0 + 8);
        fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
        fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
        fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
        fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGc + k0), c0 = *reinterpret_cast<const float2*>(sBc + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGc + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBc + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
#endif
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    if constexpr (E8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
    }
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      if constexpr (BFG) {                                               // (the bias joins in the sigmoid's first fma)
        g16[2 * nb] = packB(acc[4 * nb], acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      } else {
      float2 bg = make_float2(0.f, 0.f);
      if constexpr (FOLD) bg = *reinterpret_cast<const float2*>(sGi + 8 * nb + 2 * q);
      else if (p.gb) bg = __ldg(reinterpret_cast<const float2*>(p.gb + 8 * nb + 2 * q));
      g16[2 * nb] = packH(acc[4 * nb] + bg.x, acc[4 * nb + 1] + bg.y);
      g16[2 * nb + 1] = packH(acc[4 * nb + 2] + bg.x, acc[4 * nb + 3] + bg.y);
      }
    }
    // 3) Wout WGMMA (overlap sigmoid(g16) in f16x2 while Wout runs on Tensor Cores!)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if constexpr (E8) {
      e8Frag(fa8, fa);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      mmaE8<0, 0>(acc, fa8[0], wolo, wohi); mmaE8<32>(acc, fa8[1], wolo, wohi); mmaE8<64>(acc, fa8[2], wolo, wohi); mmaE8<96>(acc, fa8[3], wolo, wohi);
    } else {
    wgFence();
    mmaRS0<0>(acc, fa[0], wolo, wohi); mmaRS<32>(acc, fa[1], wolo, wohi); mmaRS<64>(acc, fa[2], wolo, wohi); mmaRS<96>(acc, fa[3], wolo, wohi);
    mmaRS<16384>(acc, fa[4], wolo, wohi); mmaRS<16384 + 32>(acc, fa[5], wolo, wohi); mmaRS<16384 + 64>(acc, fa[6], wolo, wohi); mmaRS<16384 + 96>(acc, fa[7], wolo, wohi);
    }
    wgCommit();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      if constexpr (BFG) {                                               // sigmoid(v + b) = 0.5 tanh(0.5 v + 0.5 b) + 0.5, bf16x2
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(E8 ? p.e8kg : 0x3F003F00u), "r"(reinterpret_cast<const uint32_t*>(sBc)[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x3F003F00u));
      } else {
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
      asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
      }
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if constexpr (E8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    }
    // 4) residual in sP, then TMA store
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUT_RSM) || AF3_TOUT_RSM)
    // (ldmatrix/stmatrix x4: an 8x8 b16 matrix's fragment is the accumulator's - row g, columns 2q, 2q+1 - so a pair of
    // column blocks' residual is one load and one store a thread against four and four)
#pragma unroll
    for (int np = 0; np < 8; ++np) {
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * np + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = su(sP) + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x[4], y[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int nb = 2 * np + h;
        if constexpr (BFG) {                                             // x + bf16(acc + bo) g: one bf16x2 fma a pair
          const float2 bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
          uint32_t u0, u1;
          if constexpr (E8) { u0 = packB(fmaf(acc[4 * nb], p.e8io, bo.x), fmaf(acc[4 * nb + 1], p.e8io, bo.y)); u1 = packB(fmaf(acc[4 * nb + 2], p.e8io, bo.x), fmaf(acc[4 * nb + 3], p.e8io, bo.y)); }
          else { u0 = packB(acc[4 * nb] + bo.x, acc[4 * nb + 1] + bo.y); u1 = packB(acc[4 * nb + 2] + bo.x, acc[4 * nb + 3] + bo.y); }
          asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(x[2 * h]));
          asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(x[2 * h + 1]));
          continue;
        }
        const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
        const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
        float2 bo = make_float2(0.f, 0.f);
        if constexpr (FOLD) bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
        else if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
        y[2 * h] = packB(fmaf(acc[4 * nb] + bo.x, ga.x, bflo(x[2 * h])), fmaf(acc[4 * nb + 1] + bo.y, ga.y, bfhi(x[2 * h])));
        y[2 * h + 1] = packB(fmaf(acc[4 * nb + 2] + bo.x, gb.x, bflo(x[2 * h + 1])), fmaf(acc[4 * nb + 3] + bo.y, gb.y, bfhi(x[2 * h + 1])));
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    }
#else
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
      float2 bo = make_float2(0.f, 0.f);
      if constexpr (FOLD) bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
      else if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      *r0 = packB(fmaf(acc[4 * nb] + bo.x, ga.x, bflo(x0)), fmaf(acc[4 * nb + 1] + bo.y, ga.y, bfhi(x0)));
      *r1 = packB(fmaf(acc[4 * nb + 2] + bo.x, gb.x, bflo(x1)), fmaf(acc[4 * nb + 3] + bo.y, gb.y, bfhi(x1)));
#else
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
#endif
    }
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(tl ? &p.mpT : &p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

template <int R = 2, int NST = 2>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob = nullptr, const float* gb = nullptr);

// ---- fused toutg90K(in) + gin90K(row) (128-ch pairformer, 8-bit K8+Q8 & 16-bit --no-fp8):
// computes pair_new = pair + (LN_c(prod) Wo) * sigmoid(LN_in(pair) Wg), stores pair_new via TMA,
// then LayerNorms rounded bf16 pair_new directly in registers (exact mmaRS A-fragment layout, zero SMEM sX),
// runs Wq, Wk, Wv (m64n128k16 RS) and 4-head Wb (m64n8k16 RS, 2 KB resident), stages Q/K/V in the dead
// sProd buffer (16 KB/WG), and hides next-tile sP/sProd TMA loads behind Wk/Wv/Wb and LN_in+Wg.
// Packs 4x16 right-edge tiles when 1 <= L % 64 <= 16 (261, 522, 783, ...).
struct FuseGin {
  bool want = false, done = false, k8 = false, q8 = false;
  const float *g_gin = nullptr, *b_gin = nullptr;
  const half *Wq = nullptr, *Wb = nullptr;
  half *out = nullptr, *bias = nullptr;
  int heads = 0, stride = 0;
  float qs = 0.f;
  float vScale = 1.f;   // (V written as vScale x V: flash90's half P[V|1] accumulators' headroom, undone in its write-out;
                        // 1 whenever the consumer is not a half-accumulator flash90 form - fl90::GATE_OUT decides both)
  float qhs = 0.f; bool qh = false;   // (QH, flash90.cuh: qhs armed by the caller = the f16 queries' scale; qh = they were written so)
  float vShift = 0.f;   // (V shift, gout90::qkvVShift: set by toutGin where its folded q|k|v rows carried it; last, the caller's initializer is positional)
};
inline LF_TLS FuseGin FUSE_GIN;
// (claude, E8 - above toutg90K: the caller's 8-bit triangle sets E8_WANT around runGated; --approx only, AF3_TOUT_E8=0/1 overrides)
inline LF_TLS bool E8_WANT = false;
inline bool e8RetryOff();   // (pairtrack.cuh, after flash90.cuh: fl90::PV_HACC_OFF - a group run again runs without it)
inline bool e8On() {
  static const bool env = !getenv("AF3_TOUT_E8") || atoi(getenv("AF3_TOUT_E8")) != 0;   // (AF3_TOUT_E8=0: off; it never turns on without --approx)
  return E8_WANT && env && lfmath::allowApprox() && !e8RetryOff();
}
struct E8W { const uint8_t* w = nullptr; float inv = 0.f; };
// a folded [128][128] K-major f16 weight -> e4m3, K permuted (toutPackE8K) at 2^e = the largest power of two keeping max|w| 2^e <= 448;
// made once a weight, outside a capture (none made inside one: the f16 form then)
inline E8W e8Weight(const half* w) {
  static LF_TLS std::map<const half*, E8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) if (e.second.w) CK(cudaFreeAsync(const_cast<uint8_t*>(e.second.w), STREAM)); made.clear(); });
    hooked = true;
  }
  auto it = made.find(w);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return E8W{};
  unsigned* dmax; uint8_t* buf;
  CK(cudaMalloc(&dmax, 4)); CK(cudaMemsetAsync(dmax, 0, 4, STREAM));
  toutAbsMaxK<<<1, 1024, 0, STREAM>>>(w, C * C, dmax);
  unsigned bits = 0; CK(cudaMemcpyAsync(&bits, dmax, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(dmax));
  float mx; memcpy(&mx, &bits, 4);
  if (!std::isfinite(mx)) return made[w] = E8W{};   // (a non-finite folded weight: this weight stays on the f16 path)
  const int e = mx > 0.f ? (int)std::floor(std::log2(448.f / mx)) : 0;
  CK(cudaMalloc(&buf, (size_t)C * C));
  toutPackE8K<<<C, C, 0, STREAM>>>(w, buf, std::ldexp(1.f, e));
  return made[w] = E8W{ buf, std::ldexp(1.f, -e) };
}
inline uint32_t bf16x2Pow2(float v) { uint32_t b; memcpy(&b, &v, 4); b >>= 16; return b | (b << 16); }   // (a power of two: exact)
inline CUtensorMap e8Map(const uint8_t* w) {
  return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
}

struct LayTG {
  static constexpr int R = 2, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O = R * STG;              // 65,536
  static constexpr int WG_O = WO_O + 32768;         // 98,304
  static constexpr int WQKV_O = WG_O + 32768;       // 131,072 (96 KB = 2 k-chunks x 3 x 16 KB)
  static constexpr int WB_O = WQKV_O + 98304;       // 229,376 (2 KB = 2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;         // 231,424
  static constexpr int FB_O = BAR_O + 64;           // the folded biases: the output's f32 [128], then the gate's 0.5 x bias f16x2 [64]
  static constexpr int SMEM = FB_O + 768;           // 232,256 <= 232,448
  static constexpr int NTHR = R * 128;
};
template <int RW = 2, bool E8_COMPACT = false, bool QKV_E8 = false> struct LayTG_ {
  static constexpr int R = RW, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O   = R * STG;
  static constexpr int WG_O   = WO_O + (E8_COMPACT ? 16384 : 32768);
  static constexpr int WQKV_O = WG_O + (E8_COMPACT ? 16384 : 32768);
  static constexpr int BAR_O  = WQKV_O + (QKV_E8 ? 50176 : 100352);   // HACC embeds B inside [WQKV_O .. BAR_O)
  static constexpr int FB_O   = BAR_O + (E8_COMPACT ? 96 : 64);
  static constexpr int SC_O   = FB_O + (E8_COMPACT ? 512 : 768);
  static constexpr int SMEM   = QKV_E8 ? (SC_O + 2176) : SC_O;
  static constexpr int NTHR   = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");
static_assert(LayTG_<3, true>::SMEM <= 232448, "toutGin90 3WG E8 shared memory");
static_assert(LayTG_<3, true, true>::SMEM <= 232448, "toutGin90 3WG QKV_E8 shared memory");

struct ProdP8Cfg {
  int mode = 0; // 0 = BF16, 1 = BF16 + pass-0 amax out, 2 = E4M3 prod read
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  bool ran = false;
};
inline LF_TLS ProdP8Cfg PROD_P8;

struct ParamsTG {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwqkv, mwb, mo, moE, mo8, mo8E;
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  const float *gc, *bc, *gi, *bi, *g_gin, *b_gin;
  half* bias;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles, heads, stride;
  float q8s;
  float qhs = 0.f;   // QH: the f16 queries' scale (0 = unscaled; flash90.cuh's QH)
  float vs = 1.f;   // (FUSE_GIN.vScale: the V epilogue's factor, a power of two)
  int pf = 0;   // (AF3_TG_PF: the next tile's product loaded as soon as this one is in registers, and into registers before the
                // q / k / v / g epilogues take its buffer - its latency was 16% of the kernel's stall samples)
  uint32_t e8kg = 0x3F003F00u; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
  bool edgeFirst = false;   // (AF3_TG_EDGE: tiles in reverse, the edge tiles first - H100A bd77ccd3 via neon 95d11b3a)
  CUtensorMap mv8t;          // (PV8T, #323) e4m3 V^T tiles: bytes {64, T * 128, L}, box {64, 128, 1}, 64B swizzle
  bool v8t = false; uint32_t v8sc = 0x4c004c00u;   // (the f16 V's factor to V/16, a power of two as f16x2)
  bool v8only = false;   // (AF3_V8ONLY: no f16 V store - fl90::V8T_ONLY; with it no qkvg K8 store either)
  CUtensorMap mk8t;          // (K8T: e4m3 K; Blk32K when !K8: f16 [rg4*4+h][8*T][64][32] SW64)
  int k8tT = 0; bool k8tOn = false, kv8p = false, qPk = false;
  bool blk32kOn = false, blk32kOnly = false;
  const half *invQkv = nullptr, *invB8 = nullptr, *biasQkv = nullptr, *biasB = nullptr;
};

#if LF_GIN90
template <int OFF, int SD = 1>
__device__ __forceinline__ void mmaRS8(float (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int BLK, int WS>
__device__ __forceinline__ void chainRS(float (&acc)[64], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS;
  using tr90::mmaRS0;
  mmaRS0<BLK * 16384>(acc, ax[0], lo, hi);
  mmaRS<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  mmaRS<BLK * 16384 + 64>(acc, ax[2], lo, hi);
  mmaRS<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  mmaRS<WS + BLK * 16384>(acc, ax[4], lo, hi);
  mmaRS<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  mmaRS<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi);
  mmaRS<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
__device__ __forceinline__ void chainRS8(float (&ab)[4], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS8<0, 0>(ab, ax[0], lo, hi);
  mmaRS8<32>(ab, ax[1], lo, hi);
  mmaRS8<64>(ab, ax[2], lo, hi);
  mmaRS8<96>(ab, ax[3], lo, hi);
  mmaRS8<1024>(ab, ax[4], lo, hi);
  mmaRS8<1024 + 32>(ab, ax[5], lo, hi);
  mmaRS8<1024 + 64>(ab, ax[6], lo, hi);
  mmaRS8<1024 + 96>(ab, ax[7], lo, hi);
}
// ---- #542 HACC helpers for toutGin90K: f16-accum m64n128k16, m64n136k16 (fused K+B), and m64n128k32 e4m3 ----
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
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
__device__ __forceinline__ void tgChainRS128h(uint32_t (&acc)[32], const uint32_t (&af)[KS][4], uint32_t lo, uint32_t hi) {
  tgMmaRS128h<0, 0>(acc, af[0], lo, hi);         tgMmaRS128h<32, 1>(acc, af[1], lo, hi);
  tgMmaRS128h<64, 1>(acc, af[2], lo, hi);        tgMmaRS128h<96, 1>(acc, af[3], lo, hi);
  tgMmaRS128h<16384, 1>(acc, af[4], lo, hi);     tgMmaRS128h<16384 + 32, 1>(acc, af[5], lo, hi);
  tgMmaRS128h<16384 + 64, 1>(acc, af[6], lo, hi); tgMmaRS128h<16384 + 96, 1>(acc, af[7], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaRS136h(uint32_t (&d)[32], uint32_t (&ab)[2], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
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
__device__ __forceinline__ void tgChainRS136h(uint32_t (&acc)[32], uint32_t (&ab)[2], const uint32_t (&af)[KS][4], uint32_t lo, uint32_t hi) {
  tgMmaRS136h<0, 0>(acc, ab, af[0], lo, hi);         tgMmaRS136h<32, 1>(acc, ab, af[1], lo, hi);
  tgMmaRS136h<64, 1>(acc, ab, af[2], lo, hi);        tgMmaRS136h<96, 1>(acc, ab, af[3], lo, hi);
  tgMmaRS136h<17408, 1>(acc, ab, af[4], lo, hi);     tgMmaRS136h<17408 + 32, 1>(acc, ab, af[5], lo, hi);
  tgMmaRS136h<17408 + 64, 1>(acc, ab, af[6], lo, hi); tgMmaRS136h<17408 + 96, 1>(acc, ab, af[7], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaE8_128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void tgChainE8_128h(uint32_t (&acc)[32], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaE8_128h<0, 0>(acc, a8[0], lo, hi);  tgMmaE8_128h<32, 1>(acc, a8[1], lo, hi);
  tgMmaE8_128h<64, 1>(acc, a8[2], lo, hi); tgMmaE8_128h<96, 1>(acc, a8[3], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaE8_136h(uint32_t (&d)[32], uint32_t (&ab)[2], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(ab[0]),"=r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(ab[0]),"+r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void tgChainE8_136h(uint32_t (&acc)[32], uint32_t (&ab)[2], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaE8_136h<0, 0>(acc, ab, a8[0], lo, hi);  tgMmaE8_136h<32, 1>(acc, ab, a8[1], lo, hi);
  tgMmaE8_136h<64, 1>(acc, ab, a8[2], lo, hi); tgMmaE8_136h<96, 1>(acc, ab, a8[3], lo, hi);
}
__device__ __forceinline__ void tgFenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void tgFenceR2(uint32_t (&a)[2]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]) :: "memory");
}
#endif

template <bool K8, bool Q8, int LM = 0, bool E8 = false, bool NE = false, int SP = 0, bool KVRND = false, bool HACC = false, int RW = 2, int PROD_MODE = 0, bool QKV_E8 = false, bool QPK16 = false>   // LM 0: two-pass LNs, 1: one-pass, 2: one-pass with the scale and offset folded (foldLn)
// (NE, ASTRA via ChatGPT: no edge tiles in this launch (p.edgeTiles == 0) - every edge branch compiled out, same arithmetic)
__global__ void __launch_bounds__(RW * 128, 1) toutGin90K(const __grid_constant__ ParamsTG p) {
#if LF_GIN90
  if constexpr (HACC) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static_assert(LM == 3, "toutGin90K HACC requires LM == 3");
    static_assert(RW == 2 || (RW == 3 && E8), "toutGin90K HACC supports RW == 2, or RW == 3 with E8");
    static_assert(!QKV_E8 || (K8 && Q8 && LM == 3 && E8), "toutGin90K QKV_E8 requires K8+Q8+LM3+E8");
    constexpr bool SPK = SP == 1;
    constexpr bool E8C = E8 && ((RW == 3) || QKV_E8);
    using namespace tr90;
    using LY = LayTG_<RW, E8C, QKV_E8>;
    const bool sV8t = SPK ? true : p.v8t, sK8tOn = SPK ? true : p.k8tOn, sV8only = SPK ? true : p.v8only, sKv8p = SPK ? true : p.kv8p;
    const bool sB32 = SPK ? false : p.blk32kOn, sB32o = SPK ? false : p.blk32kOnly, sEdgeFirst = SPK ? true : p.edgeFirst;
    const float sQhs = SPK ? 0.f : p.qhs;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* sWo   = smem + LY::WO_O;
    uint8_t* sWg   = smem + LY::WG_O;
    uint8_t* sWqkv = smem + LY::WQKV_O;
    uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
    uint64_t* fullProd = fullP + RW;
    uint64_t* wBarQ    = fullProd + RW;
    uint64_t* wBarG    = wBarQ + 1;
    uint64_t* wBarO    = wBarG + 1;
    uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LY::FB_O);
    uint32_t* sGbH = sObH + 64;
    uint32_t* sScQ   = reinterpret_cast<uint32_t*>(smem + (QKV_E8 ? LY::SC_O : 0));
    uint32_t* sScK   = sScQ + 64;
    uint32_t* sScV8  = sScK + 64;
    uint32_t* sScV16 = sScV8 + 64;
    uint32_t* sScB   = sScV16 + 64;
    uint32_t* sBiQ   = sScB + 4;
    uint32_t* sBiK   = sBiQ + 64;
    uint32_t* sBiV8  = sBiK + 64;
    uint32_t* sBiV16 = sBiV8 + 64;
    half*     sBiB   = reinterpret_cast<half*>(sBiV16 + 64);
    const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
    if (tid < 64) {
      sObH[tid] = packH(p.bc[2 * tid], p.bc[2 * tid + 1]);
      sGbH[tid] = packH(0.5f * p.bi[2 * tid], 0.5f * p.bi[2 * tid + 1]);
      if constexpr (QKV_E8) {
        sScQ[tid]   = packH(p.q8s * __half2float(p.invQkv[2 * tid]),         p.q8s * __half2float(p.invQkv[2 * tid + 1]));
        sScK[tid]   = packH(4.f   * __half2float(p.invQkv[128 + 2 * tid]),   4.f   * __half2float(p.invQkv[128 + 2 * tid + 1]));
        sScV8[tid]  = packH(0.0625f * __half2float(p.invQkv[256 + 2 * tid]), 0.0625f * __half2float(p.invQkv[256 + 2 * tid + 1]));
        sScV16[tid] = packH(p.vs  * __half2float(p.invQkv[256 + 2 * tid]),   p.vs  * __half2float(p.invQkv[256 + 2 * tid + 1]));
        if (tid < 4) sScB[tid] = packH(LOG2E * __half2float(p.invB8[2 * tid]), LOG2E * __half2float(p.invB8[2 * tid + 1]));
        sBiQ[tid]   = packH(p.q8s * __half2float(p.biasQkv[2 * tid]),         p.q8s * __half2float(p.biasQkv[2 * tid + 1]));
        sBiK[tid]   = packH(4.f   * __half2float(p.biasQkv[128 + 2 * tid]),   4.f   * __half2float(p.biasQkv[128 + 2 * tid + 1]));
        sBiV8[tid]  = packH(0.0625f * __half2float(p.biasQkv[256 + 2 * tid]), 0.0625f * __half2float(p.biasQkv[256 + 2 * tid + 1]));
        sBiV16[tid] = packH(p.vs  * __half2float(p.biasQkv[256 + 2 * tid]),   p.vs  * __half2float(p.biasQkv[256 + 2 * tid + 1]));
        if (tid < 4) sBiB[tid] = __float2half_rn(LOG2E * __half2float(p.biasB[tid]));
      }
    }
    const int stride = (int)gridDim.x * RW, first = (int)blockIdx.x + wg * (int)gridDim.x;
    const int nIter  = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
    if (tid == 0) {
      pfTmaps(&p.mprod, &p.mprodE, &p.mp, &p.mpE, &p.mwo, &p.mwg);
      for (int s = 0; s < RW; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
      barInit(wBarQ, 1); barInit(wBarG, 1); barInit(wBarO, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if constexpr (E8) {
        barExpect(wBarG, 16384); tma3(su(sWg), &p.mwg, wBarG, 0, 0);
        barExpect(wBarO, 16384); tma3(su(sWo), &p.mwo, wBarO, 0, 0);
      } else {
        barExpect(wBarG, 32768);
        tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
        barExpect(wBarO, 32768);
        tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
      }
      if constexpr (QKV_E8) {
        // E4M3 Q [0..16384) | K [16384..32768) + 2-slice B [32768..33792) | V [33792..50176)
        barExpect(wBarQ, 50176);
        tma3(su(sWqkv),          &p.mwqkv, wBarQ, 0,   0);
        tma3(su(sWqkv) + 16384u, &p.mwqkv, wBarQ, 0, 128);
        tma3(su(sWqkv) + 32768u, &p.mwb,   wBarQ, 0,   0);
        tma3(su(sWqkv) + 33792u, &p.mwqkv, wBarQ, 0, 256);
      } else {
        // Contiguous Q [0..32768] | K0 [32768..49152] + B0 [49152..50176] | K1 [50176..66560] + B1 [66560..67584] | V [67584..100352]
        barExpect(wBarQ, 100352);
        tma3(su(sWqkv),          &p.mwqkv, wBarQ,  0,   0);
        tma3(su(sWqkv) + 16384u, &p.mwqkv, wBarQ, 64,   0);
        tma3(su(sWqkv) + 32768u, &p.mwqkv, wBarQ,  0, 128);
        tma3(su(sWqkv) + 49152u, &p.mwb,   wBarQ,  0,   0);
        tma3(su(sWqkv) + 50176u, &p.mwqkv, wBarQ, 64, 128);
        tma3(su(sWqkv) + 66560u, &p.mwb,   wBarQ, 64,   0);
        tma3(su(sWqkv) + 67584u, &p.mwqkv, wBarQ,  0, 256);
        tma3(su(sWqkv) + 83968u, &p.mwqkv, wBarQ, 64, 256);
      }
    }
    __syncthreads();
    PDL_WAIT();
    PDL_TRIGGER();
    auto tileOf = [&](int k) {
      const int t = first + k * stride;
      return sEdgeFirst ? (p.tiles - 1 - t) : t;
    };
    const bool issuer = wiw == 0 && lane == 0;
    const uint32_t st = su(smem) + wg * LY::STG;
    uint8_t* sY = smem + wg * LY::STG;
    uint8_t* sP = sY + 16384;
    auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
    };
    auto issueP = [&](int k) {
      const int t = tileOf(k);
      barExpect(fullP + wg, 16384);
      if (!NE && t >= p.bodyTiles) {
        const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          load3(st + 16384 + w * 2048, &p.mpE, fullP + wg, 0, j0, i0 + w);
          load3(st + 16384 + 8192 + w * 2048, &p.mpE, fullP + wg, 64, j0, i0 + w);
        }
        return;
      }
      const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
      load3(st + 16384, &p.mp, fullP + wg, 0, j0, i);
      load3(st + 16384 + 8192, &p.mp, fullP + wg, 64, j0, i);
    };
    auto issueProd = [&](int k) {
      const int t = tileOf(k);
      barExpect(fullProd + wg, PROD_MODE == 2 ? 8192 : 16384);
      if constexpr (PROD_MODE != 2) {
        if (!NE && t >= p.bodyTiles) {
          const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
          for (int w = 0; w < 4; ++w) load3(st + w * 4096, &p.mprodE, fullProd + wg, j0, i0 + w, 0);
          return;
        }
      }
      const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
      load3(st, &p.mprod, fullProd + wg, j0, i, 0);
    };
    if (issuer && nIter > 0) { issueP(0); issueProd(0); }
    const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
    const uint64_t dwq = desc(su(sWqkv)), dwk = desc(su(sWqkv) + (QKV_E8 ? 16384u : 32768u)), dwv = desc(su(sWqkv) + (QKV_E8 ? 33792u : 67584u));
    const uint32_t dhi = (uint32_t)(dwq >> 32);
    const uint32_t wolo = (uint32_t)dwo, wglo = (uint32_t)dwg;
    const uint32_t wqlo = (uint32_t)dwq, wklo = (uint32_t)dwk, wvlo = (uint32_t)dwv;
    const uint32_t rl = 16 * wiw + g;
    const uint32_t e8kgH = E8 ? packH(bflo(p.e8kg), bflo(p.e8kg)) : 0x38003800u;
    const uint32_t e8ioH = E8 ? packH(p.e8io, p.e8io) : 0x3c003c00u;
    const bool pf = (SPK || p.pf != 0);
    auto PK = [](float x, float y) -> uint32_t { if constexpr (E8) return e8x2t(x, y); else return packH(x, y); };
    uint32_t amaxB = 0u;
    const float epsScaled = (PROD_MODE == 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;
    uint32_t fa[PROD_MODE == 2 ? 1 : KS][4];
    uint32_t raw8[PROD_MODE == 2 ? 4 : 1][4];
    auto loadFa = [&](bool edge) {
      if constexpr (PROD_MODE == 2) {
        (void)edge;
        loadProdE8Sw64(raw8, st, wiw, lane);
      } else {
        const int m = lane >> 3, r8 = lane & 7;
        if (edge) {
          const uint32_t baseE = st + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                         : "r"(baseE + ch * 32u) : "memory");
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                         : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
          }
        }
      }
    };
    for (int k = 0; k < nIter; ++k) {
      const int t = tileOf(k);
      const bool isEdge = !NE && (t >= p.bodyTiles);
      const int i  = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
      const int j0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);

      uint32_t ax[QKV_E8 ? 1 : KS][4];
      uint32_t ax8[QKV_E8 ? 4 : 1][4];
      {
      uint32_t pn[QKV_E8 ? KS : 1][4];
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
      {
        uint32_t g16[32], accAH[32];
        uint32_t af[KS][4];
        uint32_t af8[E8 ? 4 : 1][4], fa8[E8 ? 4 : 1][4];
        // 1) Wait sP, run LN_in(sP) -> af, issue Wg WGMMA
        barWait(fullP + wg, k & 1);
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                       : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float saI = 0.f, sbI = 0.f, vaI = 0.f, vbI = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
          const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
          saI += (a0 + a1) + (a2 + a3); vaI = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaI))));
          sbI += (b0 + b1) + (b2 + b3); vbI = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbI))));
        }
        saI += __shfl_xor_sync(~0u, saI, 1); saI += __shfl_xor_sync(~0u, saI, 2);
        sbI += __shfl_xor_sync(~0u, sbI, 1); sbI += __shfl_xor_sync(~0u, sbI, 2);
        vaI += __shfl_xor_sync(~0u, vaI, 1); vaI += __shfl_xor_sync(~0u, vaI, 2);
        vbI += __shfl_xor_sync(~0u, vbI, 1); vbI += __shfl_xor_sync(~0u, vbI, 2);
        const float mA = saI * (1.f / tout90::C), mB = sbI * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, vaI * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vbI * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = PK(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = PK(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = PK(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = PK(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
        if (k == 0) barWait(wBarG, 0);
        if constexpr (E8) {
          e8Frag(af8, af);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
          wgFence();
          tgChainE8_128h(accAH, af8, wglo, dhi);
          wgCommit();
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
          wgFence();
          tgChainRS128h(accAH, af, wglo, dhi);
          wgCommit();
        }
        // 2) Wait sProd & LN_c(prod) -> fa (overlapped with Wg!)
        if (!pf || k == 0) {
          barWait(fullProd + wg, k & 1);
          loadFa(isEdge);
        }
        if (pf && (k > 0 || k + 1 < nIter)) {
          if (k == 0) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
          }
          if (issuer) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            if (k + 1 < nIter) issueProd(k + 1);
          }
        }
        if constexpr (PROD_MODE == 2 && E8) {
          lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
        } else {
          if constexpr (PROD_MODE == 1) amaxAccumBf16(amaxB, fa);
          float saP = 0.f, sbP = 0.f, vaP = 0.f, vbP = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
            const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
            saP += (a0 + a1) + (a2 + a3); vaP = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaP))));
            sbP += (b0 + b1) + (b2 + b3); vbP = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbP))));
          }
          saP += __shfl_xor_sync(~0u, saP, 1); saP += __shfl_xor_sync(~0u, saP, 2);
          sbP += __shfl_xor_sync(~0u, sbP, 1); sbP += __shfl_xor_sync(~0u, sbP, 2);
          vaP += __shfl_xor_sync(~0u, vaP, 1); vaP += __shfl_xor_sync(~0u, vaP, 2);
          vbP += __shfl_xor_sync(~0u, vbP, 1); vbP += __shfl_xor_sync(~0u, vbP, 2);
          const float mAP = saP * (1.f / tout90::C), mBP = sbP * (1.f / tout90::C);
          const float rAP = rsqrtf(fmaxf(fmaf(-mAP, mAP, vaP * (1.f / tout90::C)), 0.f) + 1e-5f);
          const float rBP = rsqrtf(fmaxf(fmaf(-mBP, mBP, vbP * (1.f / tout90::C)), 0.f) + 1e-5f);
          const float mArAP = -mAP * rAP, mBrBP = -mBP * rBP;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            fa[ks][0] = PK(fmaf(bflo(fa[ks][0]), rAP, mArAP), fmaf(bfhi(fa[ks][0]), rAP, mArAP));
            fa[ks][1] = PK(fmaf(bflo(fa[ks][1]), rBP, mBrBP), fmaf(bfhi(fa[ks][1]), rBP, mBrBP));
            fa[ks][2] = PK(fmaf(bflo(fa[ks][2]), rAP, mArAP), fmaf(bfhi(fa[ks][2]), rAP, mArAP));
            fa[ks][3] = PK(fmaf(bflo(fa[ks][3]), rBP, mBrBP), fmaf(bfhi(fa[ks][3]), rBP, mBrBP));
          }
        }
        // 3) Finish Wg -> g16; run Wo WGMMA overlapped with f16x2 sigmoid
        wgWait0();
        tgFenceR32(accAH);
        if constexpr (E8) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
        }
#pragma unroll
        for (int gi = 0; gi < 32; ++gi) g16[gi] = accAH[gi];
        if (k == 0) barWait(wBarO, 0);
        if constexpr (E8) {
          if constexpr (PROD_MODE != 2) e8Frag(fa8, fa);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
          wgFence();
          tgChainE8_128h(accAH, fa8, wolo, dhi);
          wgCommit();
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
          wgFence();
          tgChainRS128h(accAH, fa, wolo, dhi);
          wgCommit();
        }
#pragma unroll
        for (int gi = 0; gi < 32; ++gi) {
          uint32_t h, tv;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(E8 ? e8kgH : 0x38003800u), "r"(sGbH[4 * (gi >> 1) + q]));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x38003800u));
        }
        wgWait0();
        tgFenceR32(accAH);
        if constexpr (E8) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
        }
        // 4) Residual into sP AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int nb0 = 2 * ks, nb1 = nb0 + 1;
          const uint32_t off0 = (uint32_t)(nb0 >> 3) * 8192u + swz(rl, (uint32_t)((nb0 & 7) * 16)) + 4u * q;
          const uint32_t off1 = (uint32_t)(nb1 >> 3) * 8192u + swz(rl, (uint32_t)((nb1 & 7) * 16)) + 4u * q;
          uint32_t* p0a = reinterpret_cast<uint32_t*>(sP + off0); uint32_t* p0b = p0a + 256;
          uint32_t* p1a = reinterpret_cast<uint32_t*>(sP + off1); uint32_t* p1b = p1a + 256;
          const uint32_t x0a = *p0a, x0b = *p0b, x1a = *p1a, x1b = *p1b;
          const uint32_t bo0 = sObH[4 * nb0 + q], bo1 = sObH[4 * nb1 + q];
          uint32_t u0, u1, u2, u3, d0, d1, d2, d3;
          if constexpr (E8) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(accAH[2 * nb0]),     "r"(e8ioH), "r"(bo0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(accAH[2 * nb0 + 1]), "r"(e8ioH), "r"(bo0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u2) : "r"(accAH[2 * nb1]),     "r"(e8ioH), "r"(bo1));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u3) : "r"(accAH[2 * nb1 + 1]), "r"(e8ioH), "r"(bo1));
          } else {
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u0) : "r"(accAH[2 * nb0]),     "r"(bo0));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u1) : "r"(accAH[2 * nb0 + 1]), "r"(bo0));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u2) : "r"(accAH[2 * nb1]),     "r"(bo1));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u3) : "r"(accAH[2 * nb1 + 1]), "r"(bo1));
          }
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d0) : "r"(u0), "r"(g16[2 * nb0]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d1) : "r"(u1), "r"(g16[2 * nb0 + 1]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d2) : "r"(u2), "r"(g16[2 * nb1]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d3) : "r"(u3), "r"(g16[2 * nb1 + 1]));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&d2));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&d3));
          uint32_t b0 = packB(f0.x, f0.y), b1 = packB(f1.x, f1.y), b2 = packB(f2.x, f2.y), b3 = packB(f3.x, f3.y);
          uint32_t n0, n1, n2, n3;
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(n0) : "r"(b0), "r"(x0a));
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(n1) : "r"(b1), "r"(x0b));
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(n2) : "r"(b2), "r"(x1a));
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(n3) : "r"(b3), "r"(x1b));
          *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
          if constexpr (QKV_E8) {
            pn[ks][0] = n0; pn[ks][1] = n1; pn[ks][2] = n2; pn[ks][3] = n3;
          } else {
            ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
          }
          const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
          const float bv0 = bflo(n1), bv1 = bfhi(n1), bv2 = bflo(n3), bv3 = bfhi(n3);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (bv0 + bv1) + (bv2 + bv3); vb = fmaf(bv0, bv0, fmaf(bv1, bv1, fmaf(bv2, bv2, fmaf(bv3, bv3, vb))));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        if (isEdge) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mpE), "r"(su(sP) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mpE), "r"(su(sP) + 8192u + w * 2048u), "r"(64), "r"(j0), "r"(i + w) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(sP)), "r"(0), "r"(j0), "r"(i) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(sP) + 8192u), "r"(64), "r"(j0), "r"(i) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      // 5) In-register zero-sum folded LN_gin(pair_new) -> ax8[4][4] e4m3 (QKV_E8) or ax[KS][4] f16
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      if constexpr (QKV_E8) {
        const float rAs = gout90::GIN_QKV_ASC * rA, rBs = gout90::GIN_QKV_ASC * rB;
        const float mArAs = gout90::GIN_QKV_ASC * (-mA * rA), mBrBs = gout90::GIN_QKV_ASC * (-mB * rB);
        auto q2 = [](uint32_t u, float r, float mr) -> uint32_t {
          return e8x2t(fmaf(bflo(u), r, mr), fmaf(bfhi(u), r, mr));
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ax8[j][0] = q2(pn[2 * j][0],     rAs, mArAs) | (q2(pn[2 * j][2],     rAs, mArAs) << 16);
          ax8[j][1] = q2(pn[2 * j][1],     rBs, mBrBs) | (q2(pn[2 * j][3],     rBs, mBrBs) << 16);
          ax8[j][2] = q2(pn[2 * j + 1][0], rAs, mArAs) | (q2(pn[2 * j + 1][2], rAs, mArAs) << 16);
          ax8[j][3] = q2(pn[2 * j + 1][1], rBs, mBrBs) | (q2(pn[2 * j + 1][3], rBs, mBrBs) << 16);
          fenceR4(ax8[j]);
        }
      } else {
        const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          ax[ks][0] = packH(fmaf(bflo(ax[ks][0]), rA, mArA), fmaf(bfhi(ax[ks][0]), rA, mArA));
          ax[ks][1] = packH(fmaf(bflo(ax[ks][1]), rB, mBrB), fmaf(bfhi(ax[ks][1]), rB, mBrB));
          ax[ks][2] = packH(fmaf(bflo(ax[ks][2]), rA, mArA), fmaf(bfhi(ax[ks][2]), rA, mArA));
          ax[ks][3] = packH(fmaf(bflo(ax[ks][3]), rB, mBrB), fmaf(bfhi(ax[ks][3]), rB, mBrB));
          fenceR4(ax[ks]);
        }
      }
      }

      // 6) Pipelined HACC Q, fused K+B (m64n136k16.f16), and V with wgWait1() ping-pong
      uint32_t accAH[32], accBH[32], abH[2];
      auto epiH = [&](auto blkTag, uint32_t (&accH)[32], bool needWaitRead) {
        constexpr int blk = decltype(blkTag)::value;
        tgFenceR32(accH);
        uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sY + 8192) : sY;
        if (needWaitRead) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + wg);
        }
        if constexpr (K8) {
          if (blk == 1 || (Q8 && blk == 0)) {
            const float sc8 = blk ? 4.f : p.q8s;
            const uint32_t scH = packH(sc8, sc8);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
            const bool k8t = blk == 1 && sV8t && sK8tOn && !isEdge, skipOld = k8t && sV8only;
            if (!skipOld) {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
                uint32_t h0, h1; uint16_t e0, e1;
                if constexpr (QKV_E8) {
                  const uint32_t scHi = blk ? sScK[4 * nb + q] : sScQ[4 * nb + q];
                  const uint32_t biHi = blk ? sBiK[4 * nb + q] : sBiQ[4 * nb + q];
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scHi), "r"(biHi));
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scHi), "r"(biHi));
                } else {
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                }
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer && !skipOld) {
              if (isEdge) {
#pragma unroll
                for (int w = 0; w < 4; ++w)
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(256 * blk), "r"(j0), "r"(i + w) : "memory");
              } else {
                if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
            else asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(j0), "r"(i) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            if (k8t) {
              if (!skipOld) {
                barSync(1 + wg);
                if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                barSync(1 + wg);
              }
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                uint32_t h0, h1; uint16_t e0, e1;
                if constexpr (QKV_E8) {
                  const uint32_t scHi = blk ? sScK[4 * nb + q] : sScQ[4 * nb + q];
                  const uint32_t biHi = blk ? sBiK[4 * nb + q] : sBiQ[4 * nb + q];
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scHi), "r"(biHi));
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scHi), "r"(biHi));
                } else {
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                }
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + wg);
              if (issuer) {
                if (sKv8p) {
                  const int z = (i >> 2) * p.k8tT + (j0 / 64), r = i & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((j0) / 64) + ((i) & 3)), "r"((i) & ~3) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            }
            return;
          }
          // blk == 2 (V in 8a2): V8ONLY uses ChatGPT's 1-PRMT 0x5140 shortcut with exact 1/16 scale (0x2c002c00u)
          if (blk == 2 && sV8t && !isEdge && sV8only) {
            const uint32_t ysA = su(Ys);
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
              uint32_t rg[4];
#pragma unroll
              for (int ii = 0; ii < 4; ++ii) {
                const int nb = 4 * grp + ii;
                uint32_t hA, hB; uint16_t eA, eB;
                if constexpr (QKV_E8) {
                  const uint32_t vsc = sScV8[4 * nb + q], vbi = sBiV8[4 * nb + q];
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(hA) : "r"(accH[2 * nb]),     "r"(vsc), "r"(vbi));
                  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(hB) : "r"(accH[2 * nb + 1]), "r"(vsc), "r"(vbi));
                } else {
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hA) : "r"(accH[2 * nb]),     "r"(0x2c002c00u));
                  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hB) : "r"(accH[2 * nb + 1]), "r"(0x2c002c00u));
                }
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(hA));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(hB));
                rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u);
              }
              const uint32_t c = (uint32_t)(32 * grp + lane);
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              if (sKv8p) {
                const int z = (i >> 2) * p.k8tT + (j0 / 64), r = i & 3;
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
              } else {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            return;
          }
        }
        // f16 path (16a2 Q/K/V, or 8a2 V without v8only e.g. L=200)
        const float vs = blk == 2 ? p.vs : 1.f;
        const bool scaleV = (blk == 2 && vs != 1.f);
        const uint32_t vsH = scaleV ? packH(vs, vs) : 0x3c003c00u;
        const bool qh = (!K8 && blk == 0 && sQhs > 0.f);
        const uint32_t qhH = qh ? packH(sQhs, sQhs) : 0x3c003c00u;
        auto xformW = [&](uint32_t w, int nb) -> uint32_t {
          if constexpr (QKV_E8 && blk == 2) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(w) : "r"(w), "r"(sScV16[4 * nb + q]), "r"(sBiV16[4 * nb + q]));
            return w;
          }
          if (scaleV) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(vsH));
          if (qh)     asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(qhH));
          if constexpr (KVRND && !K8 && blk == 1) return w & 0xfff0fff0u;
          else if constexpr (KVRND && !K8 && blk == 2) return kvRndConst<5>(w);
          else return w;
        };
        const bool b32k = !K8 && (blk == 1 || blk == 2) && sB32 && !isEdge;
        const bool skipOld16 = (b32k && sB32o);
        if (!skipOld16) {
          if constexpr (QPK16 && !K8 && blk == 0) {
            if (!isEdge) {
              const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
                *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u)       = xformW(accH[2 * nb], nb);
                *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = xformW(accH[2 * nb + 1], nb);
              }
            } else {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
                *reinterpret_cast<uint32_t*>(Ys + off + rl * 128)       = xformW(accH[2 * nb], nb);
                *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = xformW(accH[2 * nb + 1], nb);
              }
            }
          } else {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + off + rl * 128)       = xformW(accH[2 * nb], nb);
              *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = xformW(accH[2 * nb + 1], nb);
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            if constexpr (QPK16 && !K8 && blk == 0) {
              if (!isEdge) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                             :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
              } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo), "r"(su(Ys) + w * 4096u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
                }
              }
            } else if (isEdge) {
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.moE), "r"(su(Ys) + w * 2048u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.moE), "r"(su(Ys) + 8192u + w * 2048u), "r"(blk * 128 + 64), "r"(j0), "r"(i + w) : "memory");
              }
            } else {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mo), "r"(su(Ys)), "r"(blk * 128), "r"(j0), "r"(i) : "memory");
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(j0), "r"(i) : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if (b32k) {
          if (!skipOld16) {
            barSync(1 + wg);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u)       = xformW(accH[2 * nb], nb);
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = xformW(accH[2 * nb + 1], nb);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                            "r"(8 * ((j0) / 64) + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      };

      if (k == 0) barWait(wBarQ, 0);
      wgFence();
      if constexpr (QKV_E8) {
        tgChainE8_128h(accAH, ax8, wqlo, dhi); wgCommit();
        tgChainE8_136h(accBH, abH, ax8, wklo, dhi); wgCommit();
      } else {
        tgChainRS128h(accAH, ax, wqlo, dhi); wgCommit();
        tgChainRS136h(accBH, abH, ax, wklo, dhi); wgCommit();
      }
      if (pf && k + 1 < nIter) {
        barWait(fullProd + wg, (k + 1) & 1);
        loadFa(!NE && tileOf(k + 1) >= p.bodyTiles);
        if constexpr (PROD_MODE == 2) {
#pragma unroll
          for (int j = 0; j < 4; ++j) fenceR4(raw8[j]);
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
        }
        barSync(1 + wg);
      }
      wgWait1();
      epiH(std::integral_constant<int, 0>{}, accAH, false);
      if (issuer && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        issueP(k + 1);
      }
      wgFence();
      if constexpr (QKV_E8) tgChainE8_128h(accAH, ax8, wvlo, dhi);
      else                  tgChainRS128h(accAH, ax, wvlo, dhi);
      wgCommit();
      wgWait1();
      epiH(std::integral_constant<int, 1>{}, accBH, !(K8 && Q8));
      // Overlap fused bias store behind V WGMMA!
      tgFenceR2(abH);
      if constexpr (QKV_E8) {
        const uint32_t scB = sScB[q];
        uint32_t pA, pB;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pA) : "r"(abH[0]), "r"(scB));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pB) : "r"(abH[1]), "r"(scB));
        const __half2 hA = *reinterpret_cast<const __half2*>(&pA);
        const __half2 hB = *reinterpret_cast<const __half2*>(&pB);
        const half biB = sBiB[q];
        const half sA = __hadd(__hadd(__low2half(hA), __high2half(hA)), biB);
        const half sB = __hadd(__hadd(__low2half(hB), __high2half(hB)), biB);
        const int row_i = isEdge ? (i + wiw) : i;
        const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
        if (row_i < p.L) {
          uint16_t* bp = reinterpret_cast<uint16_t*>(p.bias);
          if (jA < p.stride) bp[((size_t)q * p.L + row_i) * p.stride + jA] = (jA < p.L) ? *reinterpret_cast<const uint16_t*>(&sA) : 0u;
          if (jB < p.stride) bp[((size_t)q * p.L + row_i) * p.stride + jB] = (jB < p.L) ? *reinterpret_cast<const uint16_t*>(&sB) : 0u;
        }
      } else if (q < 2) {
        const uint32_t l2eH = packH(LOG2E, LOG2E);
        uint32_t bA, bB;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(bA) : "r"(abH[0]), "r"(l2eH));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(bB) : "r"(abH[1]), "r"(l2eH));
        const int row_i = isEdge ? (i + wiw) : i;
        const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
        if (row_i < p.L) {
          uint16_t* bp = reinterpret_cast<uint16_t*>(p.bias);
          if (jA < p.stride) {
            bp[((size_t)(2 * q) * p.L + row_i) * p.stride + jA]     = (jA < p.L) ? (uint16_t)(bA & 0xffffu) : 0u;
            bp[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jA] = (jA < p.L) ? (uint16_t)(bA >> 16)     : 0u;
          }
          if (jB < p.stride) {
            bp[((size_t)(2 * q) * p.L + row_i) * p.stride + jB]     = (jB < p.L) ? (uint16_t)(bB & 0xffffu) : 0u;
            bp[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jB] = (jB < p.L) ? (uint16_t)(bB >> 16)     : 0u;
          }
        }
      }
      wgWait0();
      if constexpr (QKV_E8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) fenceR4(ax8[j]);
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
      }
      epiH(std::integral_constant<int, 2>{}, accAH, true);
      if (!pf && issuer && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
      }
    }
    if constexpr (PROD_MODE == 1) { if (nIter > 0) amaxFlushBf16(amaxB, p.dAmax, lane); }
    if (issuer && nIter > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
    return;
  }
  // (SP 1, ChatGPT #355: the packed 8a form - KV8P + V^T-only + K8T, no Blk32K, no QH, prefetch on, edge-first order - as constants)
  constexpr bool SPK = SP == 1;
  const bool sV8t = SPK ? true : p.v8t, sK8tOn = SPK ? true : p.k8tOn, sV8only = SPK ? true : p.v8only, sKv8p = SPK ? true : p.kv8p;
  const bool sB32 = SPK ? false : p.blk32kOn, sB32o = SPK ? false : p.blk32kOnly, sEdgeFirst = SPK ? true : p.edgeFirst;
  const float sQhs = SPK ? 0.f : p.qhs;
  using namespace tr90;
  constexpr int R = 2, WS = 3 * 16384;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LayTG::WO_O;
  uint8_t* sWg = smem + LayTG::WG_O;
  uint8_t* sWqkv = smem + LayTG::WQKV_O;
  uint8_t* sWb = smem + LayTG::WB_O;
  uint64_t* fullP = reinterpret_cast<uint64_t*>(smem + LayTG::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarG = fullProd + R;
  uint64_t* wBarO = wBarG + 1;
  uint64_t* wBarQ = wBarO + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb = reinterpret_cast<float*>(smem + LayTG::FB_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + LayTG::FB_O + 512);
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUTGIN_BFG) || AF3_TOUTGIN_BFG)
  constexpr bool BFG = LM >= 2;  // the gate in bf16x2 and the residual one fma.rn.bf16x2 a pair (folded forms only), as toutg90K
#else
  constexpr bool BFG = false;
#endif
  static_assert(!E8 || BFG, "E8: the bf16x2 gate and residual forms carry its scales");
  if constexpr (LM >= 2) {                                                    // (p.bc, p.bi: the folded output and gate biases)
    if (tid < tout90::C) sOb[tid] = p.bc[tid];
    else if (tid < tout90::C + 64) {
      const int c = 2 * (tid - tout90::C);
      sGb[c / 2] = BFG ? packB(0.5f * p.bi[c], 0.5f * p.bi[c + 1]) : packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
    }
  }
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mprodE, &p.mp, &p.mpE, &p.mwo, &p.mwg);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarQ, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (E8) {
      barExpect(wBarG, 16384); tma3(su(sWg), &p.mwg, wBarG, 0, 0);
      barExpect(wBarO, 16384); tma3(su(sWo), &p.mwo, wBarO, 0, 0);
    } else {
    barExpect(wBarG, 32768);
    tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    }
    barExpect(wBarQ, 98304 + 2048);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < 3; ++b) tma3(su(sWqkv) + kc * WS + b * 16384, &p.mwqkv, wBarQ, 64 * kc, 128 * b);
      tma3(su(sWb) + kc * 1024, &p.mwb, wBarQ, 64 * kc, 0);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  auto tileOf = [&](int k) {
    const int t = first + k * stride;
    return sEdgeFirst ? (p.tiles - 1 - t) : t;
  };
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t st = su(smem) + wg * LayTG::STG;
  uint8_t* sY = smem + wg * LayTG::STG;
  uint8_t* sP = sY + 16384;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = tileOf(k);
    barExpect(fullP + wg, 16384);
    if (!NE && t >= p.bodyTiles) {
      const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        load3(st + 16384 + w * 2048, &p.mpE, fullP + wg, 0, j0, i0 + w);
        load3(st + 16384 + 8192 + w * 2048, &p.mpE, fullP + wg, 64, j0, i0 + w);
      }
      return;
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st + 16384, &p.mp, fullP + wg, 0, j0, i);
    load3(st + 16384 + 8192, &p.mp, fullP + wg, 64, j0, i);
  };
  auto issueProd = [&](int k) {
    const int t = tileOf(k);
    barExpect(fullProd + wg, 16384);
    if (!NE && t >= p.bodyTiles) {
      const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
      for (int w = 0; w < 4; ++w) load3(st + w * 4096, &p.mprodE, fullProd + wg, j0, i0 + w, 0);
      return;
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st, &p.mprod, fullProd + wg, j0, i, 0);
  };
  if (issuer && nIter > 0) { issueP(0); issueProd(0); }
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwq = desc(su(sWqkv)), dwb = desc(su(sWb));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t wqlo = (uint32_t)dwq, wqhi = (uint32_t)(dwq >> 32);
  const uint32_t wblo = (uint32_t)dwb, wbhi = (uint32_t)(dwb >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t fa[KS][4];
  auto loadFa = [&](bool edge) {
    const int m = lane >> 3, r8 = lane & 7;
    if (edge) {
      const uint32_t baseE = st + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(baseE + ch * 32u) : "memory");
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
    }
  };
  const bool pf = (SPK || p.pf != 0);
  auto PK = [](float x, float y) -> uint32_t { if constexpr (E8) return e8x2t(x, y); else return packH(x, y); };
  uint32_t af8[4][4], fa8[4][4];
  for (int k = 0; k < nIter; ++k) {
    const int t = tileOf(k);
    const bool isEdge = !NE && (t >= p.bodyTiles);
    const int i = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int j0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);
    // 1) Wait sP, run LN_in(sP) -> af, issue Wg WGMMA
    barWait(fullP + wg, k & 1);
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      if constexpr (LM >= 1) {                                                // one pass: sum and sum of squares together (toutg90K's)
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
        const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (LM >= 2) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        af[ks][0] = PK(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
        af[ks][1] = PK(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
        af[ks][2] = PK(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
        af[ks][3] = PK(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
        af[ks][0] = packH(fmaf(fmaf(bflo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][0]), rA, mArA), g0.y, c0.y));
        af[ks][1] = packH(fmaf(fmaf(bflo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][1]), rB, mBrB), g0.y, c0.y));
        af[ks][2] = packH(fmaf(fmaf(bflo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][2]), rA, mArA), g1.y, c1.y));
        af[ks][3] = packH(fmaf(fmaf(bflo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
      } else {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
        af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
      }
      }
    }
    float accA[64];
    if (k == 0) barWait(wBarG, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    if constexpr (E8) {
      e8Frag(af8, af);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      mmaE8<0, 0>(accA, af8[0], wglo, wghi); mmaE8<32>(accA, af8[1], wglo, wghi); mmaE8<64>(accA, af8[2], wglo, wghi); mmaE8<96>(accA, af8[3], wglo, wghi);
    } else {
    wgFence();
    mmaRS0<0>(accA, af[0], wglo, wghi); mmaRS<32>(accA, af[1], wglo, wghi); mmaRS<64>(accA, af[2], wglo, wghi); mmaRS<96>(accA, af[3], wglo, wghi);
    mmaRS<16384>(accA, af[4], wglo, wghi); mmaRS<16384 + 32>(accA, af[5], wglo, wghi); mmaRS<16384 + 64>(accA, af[6], wglo, wghi); mmaRS<16384 + 96>(accA, af[7], wglo, wghi);
    }
    wgCommit();
    // 2) Wait sProd (overlapped with LN_in + Wg!), load sProd -> LN_c(prod) -> fa
    if (!pf || k == 0) {
      barWait(fullProd + wg, k & 1);
      loadFa(isEdge);
    }
    // (and on the LAST tile too: the read wait drains the previous tile's V store out of sY (bias goes from registers) before this tile's
    // Q epilogue (epi(0), no wait of its own) writes it - the pair store's barrier below orders the warps after it.
    // Skipped there, the last tile's Q could overwrite sY under the previous tile's store; astra b2e85b0c, neon)
    if (pf && (k > 0 || k + 1 < nIter)) {
      if (k == 0) {                                                           // (the buffer free: every warp's fragments read, and
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");      // those generic reads ordered before the TMA's write -
        barSync(1 + wg);                                                      // later the epilogues' last barrier and the issuer's
      }                                                                       // read wait do both)
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueProd(k + 1);
      }
    }
    {
      if constexpr (LM >= 1) {                                                // one pass: sum and sum of squares together (toutg90K's)
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (LM >= 2) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fa[ks][0] = PK(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
        fa[ks][1] = PK(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
        fa[ks][2] = PK(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
        fa[ks][3] = PK(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
        fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
        fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
        fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
        fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
      } else {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
      }
    }
    // 3) Finish Wg -> g16; run Wo WGMMA
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    if constexpr (E8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
    }
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      if constexpr (BFG) {
        g16[2 * nb] = packB(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packB(accA[4 * nb + 2], accA[4 * nb + 3]);
      } else {
        g16[2 * nb] = packH(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packH(accA[4 * nb + 2], accA[4 * nb + 3]);
      }
    }
    if (k == 0) barWait(wBarO, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if constexpr (E8) {
      e8Frag(fa8, fa);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      mmaE8<0, 0>(accA, fa8[0], wolo, wohi); mmaE8<32>(accA, fa8[1], wolo, wohi); mmaE8<64>(accA, fa8[2], wolo, wohi); mmaE8<96>(accA, fa8[3], wolo, wohi);
    } else {
    wgFence();
    mmaRS0<0>(accA, fa[0], wolo, wohi); mmaRS<32>(accA, fa[1], wolo, wohi); mmaRS<64>(accA, fa[2], wolo, wohi); mmaRS<96>(accA, fa[3], wolo, wohi);
    mmaRS<16384>(accA, fa[4], wolo, wohi); mmaRS<16384 + 32>(accA, fa[5], wolo, wohi); mmaRS<16384 + 64>(accA, fa[6], wolo, wohi); mmaRS<16384 + 96>(accA, fa[7], wolo, wohi);
    }
    wgCommit();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      if constexpr (BFG) {                                               // sigmoid(v + b) = 0.5 tanh(0.5 v + 0.5 b) + 0.5, bf16x2
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(E8 ? p.e8kg : 0x3F003F00u), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x3F003F00u));
      } else {
        if constexpr (LM >= 2) asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u), "r"(sGb[4 * (gi >> 1) + q]));
        else asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
      }
    }
#endif
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if constexpr (E8) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    }
    // 4) Residual into sP AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
    uint32_t ax[KS][4];
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t off0 = (uint32_t)(nb0 >> 3) * 8192u + swz(rl, (uint32_t)((nb0 & 7) * 16)) + 4u * q;
      const uint32_t off1 = (uint32_t)(nb1 >> 3) * 8192u + swz(rl, (uint32_t)((nb1 & 7) * 16)) + 4u * q;
      uint32_t* p0a = reinterpret_cast<uint32_t*>(sP + off0); uint32_t* p0b = p0a + 256;
      uint32_t* p1a = reinterpret_cast<uint32_t*>(sP + off1); uint32_t* p1b = p1a + 256;
      const uint32_t x0a = *p0a, x0b = *p0b, x1a = *p1a, x1b = *p1b;
      uint32_t n0, n1, n2, n3;
      if constexpr (BFG) {                                               // x + bf16(acc + bo) g: one bf16x2 fma a pair
        const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
        const float io = E8 ? p.e8io : 1.f;    // (E8: 2^-swo; the f16 form's own adds below, as they were)
        uint32_t u0, u1, u2, u3;
        if constexpr (E8) {
          u0 = packB(fmaf(accA[4 * nb0], io, o0.x), fmaf(accA[4 * nb0 + 1], io, o0.y)); u1 = packB(fmaf(accA[4 * nb0 + 2], io, o0.x), fmaf(accA[4 * nb0 + 3], io, o0.y));
          u2 = packB(fmaf(accA[4 * nb1], io, o1.x), fmaf(accA[4 * nb1 + 1], io, o1.y)); u3 = packB(fmaf(accA[4 * nb1 + 2], io, o1.x), fmaf(accA[4 * nb1 + 3], io, o1.y));
        } else {
          u0 = packB(accA[4 * nb0] + o0.x, accA[4 * nb0 + 1] + o0.y); u1 = packB(accA[4 * nb0 + 2] + o0.x, accA[4 * nb0 + 3] + o0.y);
          u2 = packB(accA[4 * nb1] + o1.x, accA[4 * nb1 + 1] + o1.y); u3 = packB(accA[4 * nb1 + 2] + o1.x, accA[4 * nb1 + 3] + o1.y);
        }
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n0) : "r"(u0), "r"(g16[2 * nb0]), "r"(x0a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n1) : "r"(u1), "r"(g16[2 * nb0 + 1]), "r"(x0b));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n2) : "r"(u2), "r"(g16[2 * nb1]), "r"(x1a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n3) : "r"(u3), "r"(g16[2 * nb1 + 1]), "r"(x1b));
      } else {
      const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
      const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
      const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
      const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      float2 o0 = make_float2(0.f, 0.f), o1 = o0;
      if constexpr (LM >= 2) { o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q); o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q); }
      n0 = packB(fmaf(accA[4 * nb0] + o0.x, g0a.x, bflo(x0a)), fmaf(accA[4 * nb0 + 1] + o0.y, g0a.y, bfhi(x0a)));
      n1 = packB(fmaf(accA[4 * nb0 + 2] + o0.x, g0b.x, bflo(x0b)), fmaf(accA[4 * nb0 + 3] + o0.y, g0b.y, bfhi(x0b)));
      n2 = packB(fmaf(accA[4 * nb1] + o1.x, g1a.x, bflo(x1a)), fmaf(accA[4 * nb1 + 1] + o1.y, g1a.y, bfhi(x1a)));
      n3 = packB(fmaf(accA[4 * nb1 + 2] + o1.x, g1b.x, bflo(x1b)), fmaf(accA[4 * nb1 + 3] + o1.y, g1b.y, bfhi(x1b)));
#else
      n0 = packB(bflo(x0a) + accA[4 * nb0] * sg(g0a.x), bfhi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
      n1 = packB(bflo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), bfhi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
      n2 = packB(bflo(x1a) + accA[4 * nb1] * sg(g1a.x), bfhi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
      n3 = packB(bflo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), bfhi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
#endif
      }
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
      const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
      const float b0 = bflo(n1), b1 = bfhi(n1), b2 = bflo(n3), b3 = bfhi(n3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
#endif
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + 8192u + w * 2048u), "r"(64), "r"(j0), "r"(i + w) : "memory");
        }
      } else {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP)), "r"(0), "r"(j0), "r"(i) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + 8192u), "r"(64), "r"(j0), "r"(i) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    // 5) In-register LN_gin(pair_new) -> ax[KS][4] f16 (exact mmaRS A-fragment layout)
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
    if constexpr (LM == 3) {
      // (the gin LayerNorm folded zero-sum: (z + 1/4) W' = z (g W) + b W with W' = gW + (4 bW - sum_k gW) / 128 - gout90::foldZeroSumRows
      // - so no scale, offset or bias here)
      const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        ax[ks][0] = packH(fmaf(bflo(ax[ks][0]), rA, mArA), fmaf(bfhi(ax[ks][0]), rA, mArA));
        ax[ks][1] = packH(fmaf(bflo(ax[ks][1]), rB, mBrB), fmaf(bfhi(ax[ks][1]), rB, mBrB));
        ax[ks][2] = packH(fmaf(bflo(ax[ks][2]), rA, mArA), fmaf(bfhi(ax[ks][2]), rA, mArA));
        ax[ks][3] = packH(fmaf(bflo(ax[ks][3]), rB, mBrB), fmaf(bfhi(ax[ks][3]), rB, mBrB));
        fenceR4(ax[ks]);
      }
    } else {
    const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
      ax[ks][0] = packH(fmaf(fmaf(bflo(ax[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(ax[ks][0]), rA, mArA), g0.y, c0.y));
      ax[ks][1] = packH(fmaf(fmaf(bflo(ax[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(ax[ks][1]), rB, mBrB), g0.y, c0.y));
      ax[ks][2] = packH(fmaf(fmaf(bflo(ax[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(ax[ks][2]), rA, mArA), g1.y, c1.y));
      ax[ks][3] = packH(fmaf(fmaf(bflo(ax[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(ax[ks][3]), rB, mBrB), g1.y, c1.y));
      fenceR4(ax[ks]);
    }
    }
#else
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float d;
      d = bflo(ax[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][0]) - mA; va = fmaf(d, d, va);
      d = bflo(ax[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][2]) - mA; va = fmaf(d, d, va);
      d = bflo(ax[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][1]) - mB; vb = fmaf(d, d, vb);
      d = bflo(ax[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][3]) - mB; vb = fmaf(d, d, vb);
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
      ax[ks][0] = packH(fmaf((bflo(ax[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(ax[ks][0]) - mA) * rA, g0.y, c0.y));
      ax[ks][1] = packH(fmaf((bflo(ax[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(ax[ks][1]) - mB) * rB, g0.y, c0.y));
      ax[ks][2] = packH(fmaf((bflo(ax[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(ax[ks][2]) - mA) * rA, g1.y, c1.y));
      ax[ks][3] = packH(fmaf((bflo(ax[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(ax[ks][3]) - mB) * rB, g1.y, c1.y));
      fenceR4(ax[ks]);
    }
#endif
    // 6) Pipelined Q, K, V, bias WGMMAs (sY = dead sProd 16 KB!), prefetching next tile's sP during K/V
    float accB[64], ab[4];
    auto epi = [&](auto blkTag, float (&acc)[64], bool needWaitRead) {
      constexpr int blk = decltype(blkTag)::value;
      fenceF(acc);
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sY + 8192) : sY;
      if (needWaitRead) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        const float sc8 = blk ? 4.f : p.q8s;
        const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
        const bool k8t = blk == 1 && sV8t && sK8tOn && !isEdge, skipOld = k8t && sV8only;
        if (!skipOld) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
          const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off) = *reinterpret_cast<const uint16_t*>(&e0);
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = *reinterpret_cast<const uint16_t*>(&e1);
        }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer && !skipOld) {
          if (isEdge) {
#pragma unroll
            for (int w = 0; w < 4; ++w)
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(256 * blk), "r"(j0), "r"(i + w) : "memory");
          } else {
            if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
            else asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        if (k8t) {   // (claude, K8T / ChatGPT #332: the e4m3 K tile once more as 4 heads x [64 keys][32 B], 2 KB row chunks
                     // ((rg * 4 + h) * T + t) * 4 + r after the V^T region - the PV8T flash loads a 4-row group's K in one 8 KB box)
          if (!skipOld) {
            barSync(1 + wg);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);   // (SW32)
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off) = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            if (sKv8p) {
              const int z = (i >> 2) * p.k8tT + (j0 / 64), r = i & 3;
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
            } else {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"   // (ChatGPT: one 4D box)
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((j0) / 64) + ((i) & 3)), "r"((i) & ~3) : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        return;
      }
      const float vs = blk == 2 ? p.vs : 1.f;   // (V only: an exact power of two, 1 = the bytes as before)
      auto rndW = [](uint32_t w) -> uint32_t {
        if constexpr (KVRND && !K8 && blk == 1) return w & 0xfff0fff0u;   // (claude #460: K4 truncation - drops four low fraction bits. Only a common K offset cancels in softmax; the error differs per key, even within a binade. Zero low bits cut MMA operand energy, no guard ALU)
        else if constexpr (KVRND && !K8 && blk == 2) return kvRndConst<5>(w);
        else return w;
      };
      const bool qh = blk == 0 && sQhs > 0.f;   // (QH: the queries rounded to f16, then times the attention's scale and rounded again - flash90's own arithmetic)
      auto qhw = [&](uint32_t w) -> uint32_t { if (qh) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w)); w = packH(f.x * sQhs, f.y * sQhs); } return w; };
      const bool b32k = !K8 && (blk == 1 || blk == 2) && sB32 && !isEdge;
      const bool skipOld16 = (blk == 2 && sV8only) || (b32k && sB32o);
      if (!skipOld16) {
        if constexpr (QPK16 && !K8 && blk == 0) {
          if (!isEdge) {
            const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u) = rndW(qhw(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1])));
              *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
            }
          } else {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = rndW(qhw(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1])));
              *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
            }
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = rndW(qhw(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1])));
            *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if constexpr (QPK16 && !K8 && blk == 0) {
            if (!isEdge) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
            } else {
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mo), "r"(su(Ys) + w * 4096u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
              }
            }
          } else if (isEdge) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.moE), "r"(su(Ys) + w * 2048u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.moE), "r"(su(Ys) + 8192u + w * 2048u), "r"(blk * 128 + 64), "r"(j0), "r"(i + w) : "memory");
            }
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)), "r"(blk * 128), "r"(j0), "r"(i) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else if (blk == 2 && sV8t && !isEdge && !sV8only) {   // (#411: dead since the v8only V^T is packed from the accumulators below)
        // v8only: still need Ys populated for the ldmatrix.trans V^T path below (no global f16 V TMA store)
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
          *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = packH(vs * acc[4 * nb], vs * acc[4 * nb + 1]);
          *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      if (b32k) {
        if (!skipOld16) {
          barSync(1 + wg);
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + wg);
        }
        const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
          *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u) = rndW(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1]));
          *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                       :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                          "r"(8 * ((j0) / 64) + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      // (claude, PV8T / ChatGPT #323) the V tile once more, for the PV8 flash: e4m3(V/16) transposed to [128 channels][64 keys],
      // the keys of each 16 in the k32 A order (0 1 8 9 2 3 10 11 ..), 64B swizzle, one TMA store at (0, 128 t, i). Warp wiw = head
      // wiw: ldmatrix.trans of its 32 channels x 64 positions from the f16 tile above, then (after the f16 store has read Ys) 16 words
      // a thread into Ys[0, 8192).
      // (claude / ChatGPT #411: the keys of each 16 now in the order 0 8 1 9 2 10 3 11 .. - the flash's P words use prmt 0x6240 to
      // match, every V^T packer byte_perm 0x3120 of the old word. V8ONLY: packed straight from the accumulators - a lane holds keys (rl, rl + 8) of
      // channels (8 nb + 2 q, + 1): one e4m3 pair a key pair, 4 STSM.x4.trans a warp, no f16 tile, no ldmatrix, no second read wait
      // (the entry wait drained every store and nothing was committed since). Same arithmetic: f16(vs acc) x v8sc -> e4m3.)
      if (blk == 2 && sV8t && !isEdge && sV8only) {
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
        barSync(1 + wg);
        if (issuer) {
          if (sKv8p) {
            const int z = (i >> 2) * p.k8tT + (j0 / 64), r = i & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else if (blk == 2 && sV8t && !isEdge) {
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
        barSync(1 + wg);
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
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
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(ysA + (uint32_t)c * 64u + ((uint32_t)(16 * qq + 4 * q) ^ swz)), "r"(__byte_perm(e[2 * qq] | (e[2 * qq + 1] << 16), 0u, 0x3120)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if (sKv8p) {
            const int z = (i >> 2) * p.k8tT + (j0 / 64), r = i & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };
    if (k == 0) barWait(wBarQ, 0);
    wgFence();
    chainRS<0, WS>(accA, ax, wqlo, wqhi); wgCommit();
    chainRS<1, WS>(accB, ax, wqlo, wqhi); wgCommit();
    if (pf && k + 1 < nIter) {                                                // (the next tile's product into registers, its buffer then the epilogues')
      barWait(fullProd + wg, (k + 1) & 1);
      loadFa(!NE && tileOf(k + 1) >= p.bodyTiles);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
    }
    wgWait1();
    epi(std::integral_constant<int, 0>{}, accA, false);
    if (issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      issueP(k + 1);
    }
    wgFence();
    chainRS<2, WS>(accA, ax, wqlo, wqhi); wgCommit();
    wgWait1();
    epi(std::integral_constant<int, 1>{}, accB, !(K8 && Q8));
    wgFence();
    chainRS8(ab, ax, wblo, wbhi); wgCommit();
    wgWait1();
    epi(std::integral_constant<int, 2>{}, accA, true);
    wgWait0();
    fenceF(ab);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
    // Direct bias store + inline zero-padding to p.stride (no cudaMemsetAsync needed!)
    if (q < 2) {
      const int row_i = isEdge ? (i + wiw) : i;
      const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
      if (row_i < p.L) {
        if (jA < p.stride) {
          const float s0 = (jA < p.L) ? (LOG2E * ab[0]) : 0.f;
          const float s1 = (jA < p.L) ? (LOG2E * ab[1]) : 0.f;
          p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jA] = __float2half(s0);
          p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jA] = __float2half(s1);
        }
        if (jB < p.stride) {
          const float s2 = (jB < p.L) ? (LOG2E * ab[2]) : 0.f;
          const float s3 = (jB < p.L) ? (LOG2E * ab[3]) : 0.f;
          p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jB] = __float2half(s2);
          p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jB] = __float2half(s3);
        }
      }
    }
    if (!pf && issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      issueProd(k + 1);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline int tgHaccEnv() {
  static const int v = getenv("AF3_TG_HACC") ? atoi(getenv("AF3_TG_HACC")) : 1;
  return v;
}

template <bool K8, bool Q8, int LM, bool E8>
inline void tgLaunchNE(unsigned grid, int sms, const ParamsTG& p, bool qkvE8 = false) {   // (the no-edge form of toutGin90K, its own smem attribute once)
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(K8 && p.v8t && !p.v8only)) ? tgHaccEnv() : 0;
  if constexpr (K8 && Q8 && LM == 3) {   // (#355: the packed 8a form with its flags as constants, AF3_TG_SP=0 off)
    static const bool spEnv = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
    if (spEnv && p.kv8p && p.v8t && p.k8tOn && p.v8only && !p.blk32kOn && !p.blk32kOnly && p.pf != 0 && p.edgeFirst && !(p.qhs > 0.f)) {
      if constexpr (E8) {
        if (qkvE8 && tgH > 0) {
          static const int qkv3Wg = getenv("AF3_TG_QKV8_3WG") ? atoi(getenv("AF3_TG_QKV8_3WG")) : 1;
          const bool want3 = qkv3Wg >= 0 && ((tgH == 1 && p.L <= 512) || tgH == 3 || qkv3Wg > 0);
          if (want3) {
            using L3Q = LayTG_<3, true, true>;
            const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attr3P2 = false;
              if (!attr3P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, true>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3_P8_QE8"); attr3P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, true>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 1) {
              static LF_TLS bool attr3P1 = false;
              if (!attr3P1) {
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1, true>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3_AMAX_QE8");
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, true>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3_P8_QE8");
                attr3P1 = true;
              }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1, true>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attr3Q = false;
            if (!attr3Q) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 0, true>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3_QE8"); attr3Q = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 0, true>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
            return;
          }
          using L2Q = LayTG_<2, true, true>;
          if (PROD_P8.mode == 2) {
            static LF_TLS bool attr2P2 = false;
            if (!attr2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, true>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2_P8_QE8"); attr2P2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, true>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          if (PROD_P8.mode == 1) {
            static LF_TLS bool attr2P1 = false;
            if (!attr2P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1, true>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2_AMAX_QE8");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, true>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2_P8_QE8");
              attr2P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1, true>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          static LF_TLS bool attr2Q = false;
          if (!attr2Q) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 0, true>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2_QE8"); attr2Q = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 0, true>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
          return;
        }
        if ((tgH == 1 && p.L <= 512) || tgH == 3) {
          using L3 = LayTG_<3, true>;
          static LF_TLS bool attrS3 = false;
          if (!attrS3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3"); attrS3 = true; }
          const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
          return;
        }
        if (tgH > 0) {
          static const bool h3p8 = !(getenv("AF3_TG_H3P8") && !atoi(getenv("AF3_TG_H3P8")));
          if (h3p8 && PROD_P8.mode >= 1) {
            using L3 = LayTG_<3, true>;
            const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrS3P2 = false;
              if (!attrS3P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_P8"); attrS3P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrS3P1 = false;
            if (!attrS3P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_P8");
              attrS3P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          if (PROD_P8.mode == 2) {
            static LF_TLS bool attrS2P2 = false;
            if (!attrS2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_P8"); attrS2P2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          if (PROD_P8.mode == 1) {
            static LF_TLS bool attrS2P1 = false;
            if (!attrS2P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_P8");
              attrS2P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          static LF_TLS bool attrS2 = false;
          if (!attrS2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2"); attrS2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          return;
        }
      }
      static LF_TLS bool attrS = false;
      if (!attrS) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP"); attrS = true;
                    if (getenv("AF3_TG_SP_SHOW")) fprintf(stderr, "toutGin90K SP form taken (E8=%d)\n", (int)E8); }
      trunkPdlLaunch<1>(toutGin90K<K8, Q8, LM, E8, true, 1>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      return;
    }
  }
  if constexpr (K8 && Q8 && LM == 3 && E8) {
    if (qkvE8 && tgH > 0) {
      using L2Q = LayTG_<2, true, true>;
      static LF_TLS bool attrNEQ = false;
      if (!attrNEQ) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, true>), (size_t)L2Q::SMEM, "tout90::toutGin90KNE_H2_QE8"); attrNEQ = true; }
      trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, true>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
      return;
    }
  }
  if constexpr (!K8 && !Q8 && LM == 3 && !E8) {
    auto goNE16 = [&](auto qpkTag) {
      constexpr bool QPK = decltype(qpkTag)::value;
      if (kvRnd16On(p.L)) {
        if (tgH > 0) {
          static LF_TLS bool attrKvH2 = false;
          if (!attrKvH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2"); attrKvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          return true;
        }
        static LF_TLS bool attrKv = false;
        if (!attrKv) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KV"); attrKv = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if (tgH > 0) {
        static LF_TLS bool attrH2 = false;
        if (!attrH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2"); attrH2 = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if constexpr (QPK) {
        static LF_TLS bool attrPk = false;
        if (!attrPk) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, false, true>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_PK"); attrPk = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, false, true>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      return false;
    };
    if (p.qPk ? goNE16(std::true_type{}) : goNE16(std::false_type{})) return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE"); attr = true; }
  trunkPdlLaunch<1>(toutGin90K<K8, Q8, LM, E8, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
}
inline bool canProdP8Gin(int L, int Lp) {
  static const bool hopper = hopperKernels();
  static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  static const bool spEnv = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));
  static const int pfEnv = getenv("AF3_TG_PF") ? atoi(getenv("AF3_TG_PF")) : 1;
  static const int efEnv = getenv("AF3_TG_EDGE") ? atoi(getenv("AF3_TG_EDGE")) : -1;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;
  static const bool lmOk = (lmRaw == 3);
#else
  constexpr bool lmOk = false;
#endif
  if (!hopper || !FUSE_GIN.want || !FUSE_GIN.k8 || !FUSE_GIN.q8 || !e8On() || !lmOk || !spEnv || !neEnv || pfEnv == 0) return false;
  if (L <= 512 || (Lp % 16) != 0 || FUSE_GIN.heads != 4) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool edgeFirst = efEnv >= 0 ? (efEnv != 0) : (sms == 114 ? (L >= 257 && L <= 272) : true);
  if (!edgeFirst) return false;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? tgHaccEnv() : 0;
  if (tgH <= 0 || tgH == 3) return false;
  return fl90::v8tWindow(L, pv8) && fl90::kv8pOn(L) && fl90::v8onlyEnv() && fl90::v8onlySafe(FUSE_GIN.vScale);
}
inline bool runGatedGin(const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  static const bool hopper = hopperKernels();
  if (!hopper || !FUSE_GIN.want || L < h90TriMin() || Lp % 8 || FUSE_GIN.heads != 4) return false;
  if (FUSE_GIN.k8 && !FUSE_GIN.q8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  static const int pv8_e = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  const bool useEdge = (PROD_P8.mode == 0) && ((L % 64) >= 1 && (L % 64) <= 16) && !(pv8_e >= 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && fl90::flS8_400(L));
  ParamsTG p{};
  p.dAmax = PROD_P8.dAmax;
  p.dEpsScaled = PROD_P8.dEpsScaled;
  p.mprod = (PROD_P8.mode == 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mpE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                     { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  // AF3_TOUTGIN_LM: 0 LN_in and LN_c in two passes, 1 in one (toutg90K's), 2 (the default) one, their scales and offsets folded
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;   // (3: the gin LayerNorm folded as well)
  static const int lm = lmRaw >= 0 && lmRaw <= 3 ? lmRaw : 0;                                   // (out of range: the two-pass kernel)
#else
  constexpr int lm = 0;
#endif
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (lm >= 2) { fo = foldLn(Wout, gc, bc, nullptr); fg = foldLn(Wg, gi, bi, nullptr); }
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 },
                     { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 },
                     { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const half* wqFolded = nullptr;
  if (lm == 3) {                  // (q|k|v: rows 0..383 of Wq, K-major, zero-sum folded; the bias heads' 8 rows likewise)
    static const int pv8V = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    const bool v8tPlan = fl90::v8tWindow(L, pv8V) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge;
    FUSE_GIN.vShift = gout90::qkvVShift(FUSE_GIN.vScale, L, v8tPlan);   // (the folded 384-row path only: flash90 subtracts what was folded)
    wqFolded = gout90::foldZeroSumRows(FUSE_GIN.Wq, gin90::NQ, 0, 384, FUSE_GIN.g_gin, FUSE_GIN.b_gin, gout90::qkvKShift(L, FUSE_GIN.vScale != 1.f), FUSE_GIN.vShift * (1.f / 32.f));
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqFolded,
                         { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gout90::foldZeroSumRows(FUSE_GIN.Wb, 16, 0, 8, FUSE_GIN.g_gin, FUSE_GIN.b_gin),
                       { (uint64_t)C, 8, 1 }, { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
  p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                       { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wb, C, 16, wRound16(16)), { (uint64_t)C, 8, 1 },
                     { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                    { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.moE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                     { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (FUSE_GIN.k8) {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  bool e8 = lm >= 2 && FUSE_GIN.k8 && FUSE_GIN.q8 && e8On();
  if (e8) {
    const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
    e8 = eo.w && eg.w;
    if (e8) { p.mwo = e8Map(eo.w); p.mwg = e8Map(eg.w); p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv); }
  }
  p.gc = gc; p.bc = lm >= 2 ? fo.bias : bc; p.gi = gi; p.bi = lm >= 2 ? fg.bias : bi; p.g_gin = FUSE_GIN.g_gin; p.b_gin = FUSE_GIN.b_gin;
  p.bias = FUSE_GIN.bias; p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((L + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  p.heads = FUSE_GIN.heads; p.stride = FUSE_GIN.stride;
  p.q8s = 0.25f * FUSE_GIN.qs;
  FUSE_GIN.qh = false;
  if (!FUSE_GIN.k8 && FUSE_GIN.qhs > 0.f) { p.qhs = FUSE_GIN.qhs; FUSE_GIN.qh = true; }   // (QH)
  p.vs = FUSE_GIN.vScale;
  { static const int pf = getenv("AF3_TG_PF") ? atoi(getenv("AF3_TG_PF")) : 1; p.pf = pf; }
  // (PV8T, #323: AF3_PV8=3) the attention's V once more as e4m3 V^T tiles for the PV8 flash, whole 64-key tiles only (no edge form)
  {
    static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    fl90::V8T_BUF = nullptr;
    fl90::V8T_ONLY = false;
    fl90::BLK32K_BUF = nullptr;
    fl90::BLK32K_ONLY = false;
    fl90::Q_COMPACT = false;
    fl90::Q_PACKED = false;
    if (fl90::v8tWindow(L, pv8) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge && lfmath::allowApprox() && !fl90::PV_HACC_OFF) {
      const int T = (L + 63) / 64;
      const bool kv8p = fl90::kv8pOn(L);
      const bool k8t = kv8p || fl90::k8tOn(L);
      // (#342: only the e4m3 Q is left in the qkvg rows under KV8P + V^T-only - write it dense, 128 B a pair)
      const bool cq = fl90::compactQEnv() > 0 && kv8p && fl90::v8onlyEnv() && !fl90::PV_HACC_HOLD && fl90::v8onlySafe(p.vs) && L >= 256;
      uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)128 * L * L
                   : fl90::v8tScratch(0, (size_t)(1 + (int)k8t) * L * T * 8192u);   // (V^T, plus K8T when AF3_K8T=1 or AF3_KV8P=1)
      if (buf) {
        if (kv8p) {
          const uint64_t RT = (uint64_t)(L >> 2) * (uint64_t)T;
          p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                              { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                              { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          p.kv8p = true;
        } else {
          if (k8t)
            p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf + (size_t)L * T * 8192u, { 32, 64, (uint64_t)4 * T, (uint64_t)L }, { 32, 2048, (uint64_t)8192 * T },
                                { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)L }, { 64, (uint64_t)T * 8192 },
                              { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        }
        p.k8tT = T; p.k8tOn = k8t;
        const __half2 sc = __float2half2_rn(0.0625f / p.vs);
        p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
        p.v8t = true;
        fl90::V8T_BUF = buf; fl90::V8T_L = L; fl90::V8T_T = T;
        p.v8only = fl90::v8onlyEnv() && !fl90::PV_HACC_HOLD && fl90::v8onlySafe(p.vs);
        fl90::V8T_ONLY = p.v8only;
        if (cq && p.v8only) {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                             { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::Q_COMPACT = true;
          if (fl90::qPackedOn(L)) {   // (fable #664b)
            p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                               { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
            p.qPk = true; fl90::Q_PACKED = true;
          }
        }
      }
    } else if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && !useEdge && FUSE_GIN.heads == 4 && fl90::blk32kOn(L) && !fl90::PV_HACC_OFF) {
      const int T = (L + 63) / 64;
      // (#342, 16-bit: only the f16 Q is left in the qkvg rows under Blk32K-only - write it dense, 256 B a pair)
      const bool cq = fl90::compactQEnv() >= 3 && fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD && L >= 256;
      uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)256 * L * L
                   : fl90::v8tScratch(0, (size_t)L * (size_t)T * 32768u);
      if (buf) {
        p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, buf,
                            { 32, 64, (uint64_t)8 * T, (uint64_t)L },
                            { 64, 4096, (uint64_t)32768 * T },
                            { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.blk32kOn = true;
        p.blk32kOnly = fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD;
        fl90::BLK32K_BUF = buf; fl90::BLK32K_L = L; fl90::BLK32K_T = T; fl90::BLK32K_ONLY = p.blk32kOnly;
        if (cq && p.blk32kOnly) {
          if (lm == 3 && fl90::q16PackedOn(L)) {
            p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                              { 64, (uint64_t)L * 64, (uint64_t)L * L * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
            p.qPk = true; fl90::Q_PACKED = true;
          } else {
            p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                              { 256, (uint64_t)L * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          }
          fl90::Q_COMPACT = true;
        }
      }
    }
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  { static const int ef = getenv("AF3_TG_EDGE") ? atoi(getenv("AF3_TG_EDGE")) : -1;
    p.edgeFirst = ef >= 0 ? (ef != 0) : (sms == 114 ? (L >= 257 && L <= 272) : true); }
  // (132 SMs, GH200 ABBA trunk ms: 261 8b -1.65, 261 16b -2.7, 257 -1.7, 522 -1.9, 387 -0.8 - no size lost; 114 SMs: neon's range)
  const unsigned grid = (unsigned)std::min((p.tiles + LayTG::R - 1) / LayTG::R, sms);
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));   // (AF3_TG_NE=0: the generic kernel always)
  const bool ne = neEnv && p.edgeTiles == 0 && p.bodyTiles == p.tiles;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !((FUSE_GIN.k8 && FUSE_GIN.q8) && p.v8t && !p.v8only)) ? tgHaccEnv() : 0;
  bool qkvE8 = false;
  if (FUSE_GIN.k8 && FUSE_GIN.q8 && e8 && lm == 3 && tgH > 0 && gout90::ginQkvE8On(L) && wqFolded) {
    const float kShiftOutT = gout90::qkvKShift(L, FUSE_GIN.vScale != 1.f) * 32.f;
    const gout90::GinQkvE8 q8w = gout90::packGinQkvE8(FUSE_GIN.Wq, gin90::NQ, FUSE_GIN.Wb, 16, FUSE_GIN.g_gin, FUSE_GIN.b_gin, kShiftOutT, FUSE_GIN.vShift);
    if (q8w.w8) {
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8w.w8,
                           { (uint64_t)C, 384, 1 }, { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q8w.wb8,
                         { (uint64_t)C, 8, 1 }, { (uint64_t)C, (uint64_t)8 * C }, { 128, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.invQkv = q8w.invQkv; p.invB8 = q8w.invB8;
      p.biasQkv = q8w.biasQkv; p.biasB = q8w.biasB;
      fl90::PV_HACC_USED = true;
      qkvE8 = true;
    }
  }
  if (ne) {
    if (FUSE_GIN.k8 && FUSE_GIN.q8) {
      if (e8 && lm == 3) tgLaunchNE<true, true, 3, true>(grid, sms, p, qkvE8);
      else if (e8) tgLaunchNE<true, true, 2, true>(grid, sms, p);
      else if (lm == 3) tgLaunchNE<true, true, 3, false>(grid, sms, p);
      else if (lm == 2) tgLaunchNE<true, true, 2, false>(grid, sms, p);
      else if (lm == 1) tgLaunchNE<true, true, 1, false>(grid, sms, p);
      else tgLaunchNE<true, true, 0, false>(grid, sms, p);
    } else {
      if (lm == 3) tgLaunchNE<false, false, 3, false>(grid, sms, p);
      else if (lm == 2) tgLaunchNE<false, false, 2, false>(grid, sms, p);
      else if (lm == 1) tgLaunchNE<false, false, 1, false>(grid, sms, p);
      else tgLaunchNE<false, false, 0, false>(grid, sms, p);
    }
    FUSE_GIN.done = true;
    return true;
  }
  if (FUSE_GIN.k8 && FUSE_GIN.q8) {
    static LF_TLS bool attr8 = false;
    if (!attr8) { smemAttrNamed((toutGin90K<true, true, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                  smemAttrNamed((toutGin90K<true, true, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                  smemAttrNamed((toutGin90K<true, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); smemAttrNamed((toutGin90K<true, true, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); attr8 = true; }
    static LF_TLS bool attrE8 = false;
    if (e8 && !attrE8) { smemAttrNamed((toutGin90K<true, true, 2, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                         smemAttrNamed((toutGin90K<true, true, 3, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); attrE8 = true; }
    if (qkvE8) {
      using L2Q = LayTG_<2, true, true>;
      static LF_TLS bool attrE8H2Q = false;
      if (!attrE8H2Q) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 0, false, true, 2, 0, true>), (size_t)L2Q::SMEM, "tout90::toutGin90K8_H2_QE8"); attrE8H2Q = true; }
      trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 0, false, true, 2, 0, true>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
    } else if (e8 && lm == 3 && tgH > 0) {
      static LF_TLS bool attrE8H2 = false;
      if (!attrE8H2) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 0, false, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K8_H2"); attrE8H2 = true; }
      trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 0, false, true, 2>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    } else if (e8 && lm == 3) trunkPdlLaunch<1>(toutGin90K<true, true, 3, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (e8) trunkPdlLaunch<1>(toutGin90K<true, true, 2, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 3) trunkPdlLaunch<1>(toutGin90K<true, true, 3>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<true, true, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 1) trunkPdlLaunch<1>(toutGin90K<true, true, 1>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else trunkPdlLaunch<1>(toutGin90K<true, true, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
  } else {
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttrNamed((toutGin90K<false, false, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                   smemAttrNamed((toutGin90K<false, false, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                   smemAttrNamed((toutGin90K<false, false, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K16"); smemAttrNamed((toutGin90K<false, false, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K16"); attr16 = true; }
    auto goGen16 = [&](auto qpkTag) {
      constexpr bool QPK = decltype(qpkTag)::value;
      if (kvRnd16On(L)) {
        if (tgH > 0) {
          static LF_TLS bool attr16KvH2 = false;
          if (!attr16KvH2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KVH2"); attr16KvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        } else {
          static LF_TLS bool attr16Kv = false;
          if (!attr16Kv) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KV"); attr16Kv = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        }
      } else if (tgH > 0) {
        static LF_TLS bool attr16H2 = false;
        if (!attr16H2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, false, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_H2"); attr16H2 = true; }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      } else {
        if constexpr (QPK) {
          static LF_TLS bool attr16Pk = false;
          if (!attr16Pk) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, false, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_PK"); attr16Pk = true; }
        }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, false, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      }
    };
    if (lm == 3) { if (p.qPk) goGen16(std::true_type{}); else goGen16(std::false_type{}); }
    else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<false, false, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 1) trunkPdlLaunch<1>(toutGin90K<false, false, 1>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else trunkPdlLaunch<1>(toutGin90K<false, false, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
  }
  FUSE_GIN.done = true;
  return true;
}

// ---- fused toutg90K(out, prod_T = triContractTN(b, a)) + tin90K(in, T=true, bf16 planes) for 16-bit --no-fp8 (AF3_TOUT_TIN16=0 off):
// Eliminates the full pair_new HBM read (70 MB/call at 522 tokens) between triangleOutgoing and triangleIncoming!
// Uses full 64 KB stages (sP[2] 32 KB + sProd/sY[2] 32 KB) + 160 KB resident sWo+sWin = 224 KB <= 227 KB,
// streaming only sWg (32 KB shared by both WGs = 16 KB/tile from L2) into sWgAll during LN_in(sP). 0 spills, bit-identical!
struct FuseTin16 {
  bool want = false, done = false;
  const float *g_in = nullptr, *b_in = nullptr, *mask = nullptr;
  const half *packedWin = nullptr;
  __nv_bfloat16 *a16 = nullptr, *b16 = nullptr;
  int L = 0, Lp = 0;
  bool use3wg = false;
};
inline LF_TLS FuseTin16 FUSE_TIN16;

struct LayTT16 {
  static constexpr int R = 2, WCH = 4 * 16384;
  static constexpr int SPROD_O = 0;            // 32,768 (WG0: 0..16K, WG1: 16K..32K; also shared sWg 32 KB)
  static constexpr int SP_O    = 32768;        // 32,768 (WG0: 32K..48K, WG1: 48K..64K)
  static constexpr int WO_O    = 65536;        // 32,768 (resident)
  static constexpr int WIN_O   = 98304;        // 131,072 (resident interleaved [512][128])
  static constexpr int BAR_O   = 229376;       // barriers
  static constexpr int SMEM    = 229504;       // <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT16::SMEM <= 232448, "toutgTin90K16 shared memory");

struct ParamsTT16 {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwin, ma, mb, maE, mbE;
  const float *gc, *bc, *gi, *bi, *g_in, *b_in, *mask;
  const uint8_t* prodPtr;
  uint16_t *a, *b;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles;
};

template <bool EDGE>
__global__ void __launch_bounds__(256, 1) toutgTin90K16(const __grid_constant__ ParamsTT16 p) {
#if LF_GIN90
  using namespace tr90;
  constexpr int R = 2, WCH = LayTT16::WCH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWgAll = smem + LayTT16::SPROD_O;
  uint8_t* sWo    = smem + LayTT16::WO_O;
  uint8_t* sWin   = smem + LayTT16::WIN_O;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarG    = fullProd + R;
  uint64_t* wBarO    = wBarG + 1;
  uint64_t* wBarIn   = wBarO + 1;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mprodE, &p.mp, &p.mpE, &p.mwo, &p.mwg, &p.mwin);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarG, 32768);
    tma3(su(sWgAll), &p.mwg, wBarG, 0, 0); tma3(su(sWgAll) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    barExpect(wBarIn, 2 * WCH);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < 4; ++b) { tma3(su(sWin) + kc * WCH + b * 16384, &p.mwin, wBarIn, 64 * kc, 128 * b); }
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if constexpr (EDGE) {
    const int pad = p.bodyCols * 64 + 16;
    if (pad < p.Lp) {
      for (int k = blockIdx.x * 256 + tid; k < tout90::C * p.L; k += gridDim.x * 256) {
        const size_t offset = ((size_t)(k / tout90::C) + (size_t)(k % tout90::C) * p.Lp) * p.Lp + pad;
        *reinterpret_cast<uint4*>(p.a + offset) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(p.a + offset + 8) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(p.b + offset) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(p.b + offset + 8) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  const int stride = (int)gridDim.x * R, first0 = (int)blockIdx.x, first = first0 + wg * (int)gridDim.x;
  const int maxIter = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* sY = smem + LayTT16::SPROD_O + wg * 16384;
  uint8_t* sP = smem + LayTT16::SP_O    + wg * 16384;
  const uint32_t sYu = su(sY), sPu = su(sP);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    barExpect(fullP + wg, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
        load3(sPu, &p.mpE, fullP + wg, 0, i0, j);
        load3(sPu + 8192u, &p.mpE, fullP + wg, 64, i0, j);
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    load3(sPu, &p.mp, fullP + wg, 0, j, i0);
    load3(sPu + 8192u, &p.mp, fullP + wg, 64, j, i0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    barExpect(fullProd + wg, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) { load3(sYu + w * 4096u, &p.mprodE, fullProd + wg, i0, j + w, 0); }
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    load3(sYu, &p.mprod, fullProd + wg, i0, j, 0);
  };

  if (issuer && nIter > 0) issueP(0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWgAll)), dwin = desc(su(sWin));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo = (uint32_t)dwin, winhi = (uint32_t)(dwin >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  for (int k = 0; k < maxIter; ++k) {
    const bool active = (k < nIter);
    if (k > 0) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        barExpect(wBarG, 32768);
        tma3(su(sWgAll), &p.mwg, wBarG, 0, 0); tma3(su(sWgAll) + 16384, &p.mwg, wBarG, 64, 0);
      }
    }
    const int t = first + k * stride;
    const bool isEdge = EDGE && (t >= p.bodyTiles);
    const int j = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int i0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);

    uint32_t g16[32];
    float accA[64];
    if (active) {
      barWait(fullP + wg, k & 1);
      if (!isEdge) {
        const int wgt = (wiw << 5) | lane;
        const uint8_t* pr = p.prodPtr + (((size_t)wgt * p.Lp + j) * p.Lp + i0) * 2;
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pr));
      }
      uint32_t af[KS][4];
      {
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                       : "r"(sPu + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float sa = 0.f, sb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
          sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        float va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          float d;
          d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
          d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
          d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
          d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
        }
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
          af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
          af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
          af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
          af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
          fenceR4(af[ks]);
        }
      }
      barWait(wBarG, k & 1);
      wgFence();
      chainRS<0, 16384>(accA, af, wglo, wghi);
      wgCommit();
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    }
    __syncthreads();
    if (active && issuer) issueProd(k);
    if (!active) continue;

#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      g16[2 * nb] = packH(accA[4 * nb], accA[4 * nb + 1]);
      g16[2 * nb + 1] = packH(accA[4 * nb + 2], accA[4 * nb + 3]);
    }

    barWait(fullProd + wg, k & 1);
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      if (isEdge) {
        const uint32_t baseE = sYu + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(baseE + ch * 32u) : "memory");
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(sYu + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
        }
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
        fenceR4(fa[ks]);
      }
    }
    if (k == 0) barWait(wBarO, 0);
    wgFence();
    chainRS<0, 16384>(accA, fa, wolo, wohi);
    wgCommit();
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);

    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t off0 = (uint32_t)(nb0 >> 3) * 8192u + swz(rl, (uint32_t)((nb0 & 7) * 16)) + 4u * q;
      const uint32_t off1 = (uint32_t)(nb1 >> 3) * 8192u + swz(rl, (uint32_t)((nb1 & 7) * 16)) + 4u * q;
      uint32_t* p0a = reinterpret_cast<uint32_t*>(sP + off0); uint32_t* p0b = p0a + 256;
      uint32_t* p1a = reinterpret_cast<uint32_t*>(sP + off1); uint32_t* p1b = p1a + 256;
      const uint32_t x0a = *p0a, x0b = *p0b, x1a = *p1a, x1b = *p1b;
      const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
      const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
      const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
      const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
      const uint32_t n0 = packB(bflo(x0a) + accA[4 * nb0] * sg(g0a.x), bfhi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
      const uint32_t n1 = packB(bflo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), bfhi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
      const uint32_t n2 = packB(bflo(x1a) + accA[4 * nb1] * sg(g1a.x), bfhi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
      const uint32_t n3 = packB(bflo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), bfhi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      fa[ks][0] = n0; fa[ks][1] = n1; fa[ks][2] = n2; fa[ks][3] = n3;
      sa += (bflo(n0) + bfhi(n0)) + (bflo(n2) + bfhi(n2));
      sb += (bflo(n1) + bfhi(n1)) + (bflo(n3) + bfhi(n3));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) { store3(&p.mpE, sPu, 0, i0, j); store3(&p.mpE, sPu + 8192u, 64, i0, j); }
      else        { store3(&p.mp,  sPu, 0, j, i0); store3(&p.mp,  sPu + 8192u, 64, j, i0); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
    float va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float d;
      d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
      d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
      d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
      d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_in + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_in + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_in + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_in + k0 + 8));
      fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
      fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
      fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
      fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      fenceR4(fa[ks]);
    }
    const int colJ = j + (isEdge ? wiw : 0);
    const int iA = i0 + (isEdge ? 0 : 16 * wiw) + g, iB = iA + 8;
    float mkA = 0.f, mkB = 0.f;
    if (colJ < p.L) {
      if (iA < p.L) mkA = p.mask ? p.mask[(size_t)iA * p.L + colJ] : 1.f;
      if (iB < p.L) mkB = p.mask ? p.mask[(size_t)iB * p.L + colJ] : 1.f;
    }

    if (k == 0) barWait(wBarIn, 0);
    auto packPiece = [&](auto tag, float (&acc)[64]) {
      constexpr int piece = decltype(tag)::value;
      constexpr int blk = piece / 2, off = (piece & 1) * 8;
      constexpr bool doStore = (piece & 1);
      fenceF(acc);
      const float* gates = acc + 32;
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      if constexpr (piece == 0) {
        if (issuer && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueP(k + 1);
        }
      }
      if constexpr (piece == 2) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
#pragma unroll
      for (int n4 = 0; n4 < 8; n4 += 4) {
        uint32_t pA[4], pB[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = n4 + m;
          pA[m] = (mkA != 0.f) ? packB(acc[4 * nb] * sg(gates[4 * nb]) * mkA, acc[4 * nb + 1] * sg(gates[4 * nb + 1]) * mkA) : 0u;
          pB[m] = (mkB != 0.f) ? packB(acc[4 * nb + 2] * sg(gates[4 * nb + 2]) * mkB, acc[4 * nb + 3] * sg(gates[4 * nb + 3]) * mkB) : 0u;
        }
        const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
        const uint32_t at = sYu + ((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at + 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
      }
      if constexpr (doStore) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(isEdge ? &p.maE : &p.ma, sYu, i0, j, 64 * blk);
          store3(isEdge ? &p.mbE : &p.mb, sYu + 8192u, i0, j, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    float accB[64];
    wgFence();
    chainRS<0, WCH>(accA, fa, winlo, winhi); wgCommit();
    chainRS<1, WCH>(accB, fa, winlo, winhi); wgCommit();
    wgWait1();
    packPiece(std::integral_constant<int, 0>{}, accA);
    wgFence();
    chainRS<2, WCH>(accA, fa, winlo, winhi); wgCommit();
    wgWait1();
    packPiece(std::integral_constant<int, 1>{}, accB);
    wgFence();
    chainRS<3, WCH>(accB, fa, winlo, winhi); wgCommit();
    wgWait1();
    packPiece(std::integral_constant<int, 2>{}, accA);
    wgWait0();
    packPiece(std::integral_constant<int, 3>{}, accB);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline bool canFuseTin16(int L, int Lp) {
  static const bool hopper = hopperKernels();
  return hopper && FUSE_TIN16.want && FUSE_TIN16.L == L && FUSE_TIN16.Lp == Lp && L >= h90TriMin() && (Lp % 16) == 0;
}

// ---- (Gemini/ChatGPT) fused 3-WG 16-bit toutg90K(out, prod_T = triContractTN(b16, a16)) + tin90K(in, T=true, P16 HACC HALF_G):
// Double-buffered per-WG slabs (3 x 16 KB sP + 3 x 16 KB sXY) + resident sWo (32 KB) + sWg (32 KB) + 4-slot Win ring (64 KB) + 15 mbarriers = 230,560 B <= 232,448 B.
// 100% pure 16-bit and bit-exact with separate toutg90K(FOLD) + tin90K(P16,3wg,fold,n64pp,pk,hacc,hg) in both 16p and 16a!
// AF3_TOUT_TIN16_3WG=0: off (separate 16-bit toutg90K + tin90K).
struct LayTT16_3 {
  static constexpr int R = 3;
  static constexpr int F_O    = 229376;            // 1,024 (128 f32 sOb + 64 u32 sGb; slabs/weights/Win ring offsets at kernel top)
  static constexpr int BAR_O  = 230400;            // 15 mbarriers = 120 B (<= 160 B before SMEM)
  static constexpr int SMEM   = 230560;            // <= 232,448
  static constexpr int NTHR   = R * 128;
};
static_assert(LayTT16_3::SMEM <= 232448, "toutgTin90K16_3WG shared memory");

struct ParamsTT16_3 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask;
  int L, Lp, tilesRow, tiles;
};

#if LF_GIN90
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt16Mma64f(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt16Mma64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int KSTR>
__device__ __forceinline__ void tt16Chain64f(float (&acc)[32], const uint32_t (&af)[8][4], uint32_t lo, uint32_t hi) {
  tt16Mma64f<0, 0>(acc, af[0], lo, hi);       tt16Mma64f<32>(acc, af[1], lo, hi);
  tt16Mma64f<64>(acc, af[2], lo, hi);         tt16Mma64f<96>(acc, af[3], lo, hi);
  tt16Mma64f<KSTR>(acc, af[4], lo, hi);       tt16Mma64f<KSTR + 32>(acc, af[5], lo, hi);
  tt16Mma64f<KSTR + 64>(acc, af[6], lo, hi);  tt16Mma64f<KSTR + 96>(acc, af[7], lo, hi);
}
template <int KSTR>
__device__ __forceinline__ void tt16Chain64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint32_t lo, uint32_t hi) {
  tt16Mma64h<0, 0>(acc, af[0], lo, hi);       tt16Mma64h<32>(acc, af[1], lo, hi);
  tt16Mma64h<64>(acc, af[2], lo, hi);         tt16Mma64h<96>(acc, af[3], lo, hi);
  tt16Mma64h<KSTR>(acc, af[4], lo, hi);       tt16Mma64h<KSTR + 32>(acc, af[5], lo, hi);
  tt16Mma64h<KSTR + 64>(acc, af[6], lo, hi);  tt16Mma64h<KSTR + 96>(acc, af[7], lo, hi);
}
__device__ __forceinline__ void tt16FenceF32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void tt16FenceR16(uint32_t (&a)[16]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]) :: "memory");
}
#endif

template <bool PTRIM = false, bool HACC = false>
__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) toutgTin90K16_3WG(const __grid_constant__ ParamsTT16_3 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = LayTT16_3::R, KS = 8, WR = 4;
  constexpr int SP_O  = 0;        // 3 x 16 KB = 49,152 (per-WG sP: pair load + pair store)
  constexpr int SXY_O = 49152;    // 3 x 16 KB = 49,152 (per-WG sXY: prod load + a/b store)
  constexpr int WO_O  = 98304;    // 32,768 (resident Wo[0:128])
  constexpr int WG_O  = 131072;   // 32,768 (resident Wg[0:128])
  constexpr int WR_O  = 163840;   // 4 x 16,384 = 65,536 (4-slot Win ring)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo   = smem + WO_O;
  uint8_t* sWg   = smem + WG_O;
  uint8_t* sWinR = smem + WR_O;
  float* sOb     = reinterpret_cast<float*>(smem + LayTT16_3::F_O);
  uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LayTT16_3::F_O);
  uint32_t* sGb  = reinterpret_cast<uint32_t*>(sOb + tout90::C);
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16_3::BAR_O); // 3
  uint64_t* fullProd = fullP + R;                                            // 3
  uint64_t* wBarRes  = fullProd + R;                                         // 1
  uint64_t* winFull  = wBarRes + 1;                                          // 4
  uint64_t* winEmpty = winFull + WR;                                         // 4 (total 15 * 8 = 120 B <= 160 B)

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (HACC) {
    if (tid < tout90::C / 2) {
      sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
      sGb[tid]  = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
    }
  } else {
    if (tid < tout90::C) sOb[tid] = p.ob[tid];
    if (tid < tout90::C / 2) sGb[tid] = packB(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  }
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto ldN64 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* b, int nOff) {
    load3(dst,        m, b, 0,  nOff, 0);
    load3(dst + 8192, m, b, 64, nOff, 0);
  };
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarRes, 1);
    for (int s = 0; s < WR; ++s) { barInit(winFull + s, 1); barInit(winEmpty + s, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarRes, 65536);
    ldN64(su(sWo),         &p.mwo, wBarRes, 0);
    ldN64(su(sWo) + 16384, &p.mwo, wBarRes, 64);
    ldN64(su(sWg),         &p.mwg, wBarRes, 0);
    ldN64(su(sWg) + 16384, &p.mwg, wBarRes, 64);
#pragma unroll
    for (int s = 0; s < WR; ++s) {
      barExpect(winFull + s, 16384);
      ldN64(su(sWinR) + (uint32_t)s * 16384u, &p.mwin, winFull + s, s * 64);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int stride = (int)gridDim.x * R, first0 = (int)blockIdx.x, first = first0 + wg * (int)gridDim.x;
  const int maxIter = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nIter   = first  < p.tiles ? (p.tiles - first  + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t uP  = su(smem + SP_O  + wg * 16384);
  const uint32_t uXY = su(smem + SXY_O + wg * 16384);

  auto issueP = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP,        &p.mp, fullP + wg, 0,  i, j0);
    load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, 16384);
    load3(uXY, &p.mprod, fullProd + wg, j0, i, 0);
  };

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }

  auto releaseWin = [&](int wIdx) __attribute__((always_inline)) {
    const int sl = wIdx & 3;
    const uint32_t ph = ((uint32_t)wIdx >> 2) & 1u;
    __syncwarp();
    if (lane == 0) barArrive(winEmpty + sl);
    if (tid == 0 && wIdx + WR < 8 * maxIter) {
      barWait(winEmpty + sl, ph);
      barExpect(winFull + sl, 16384);
      ldN64(su(sWinR) + (uint32_t)sl * 16384u, &p.mwin, winFull + sl, ((wIdx + WR) & 7) * 64);
    }
  };

  for (int k = 0; k < maxIter; ++k) {
    const bool active = k < nIter;
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const int wBase = 8 * k;
    if (active) {
      uint32_t pOrig[KS][4];
      float saY, sbY, vaY, vbY;
      {
        uint32_t g16[32];
        barWait(fullP + wg, k & 1);
        uint32_t af[KS][4];
        {
          const int m = lane >> 3, r8 = lane & 7;
          const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
          auto (&srcP)[KS][4] = [&]() -> uint32_t (&)[KS][4] { if constexpr (HACC) return af; else return pOrig; }();
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(srcP[ks][0]),"=r"(srcP[ks][1]),"=r"(srcP[ks][2]),"=r"(srcP[ks][3])
                         : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
          }

          float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float a0 = bflo(srcP[ks][0]), a1 = bfhi(srcP[ks][0]), a2 = bflo(srcP[ks][2]), a3 = bfhi(srcP[ks][2]);
            const float b0 = bflo(srcP[ks][1]), b1 = bfhi(srcP[ks][1]), b2 = bflo(srcP[ks][3]), b3 = bfhi(srcP[ks][3]);
            sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
            sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
          }
          sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
          sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
          va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
          vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
          const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
          const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + 1e-5f);
          const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            af[ks][0] = packH(fmaf(bflo(srcP[ks][0]), rA, mArA), fmaf(bfhi(srcP[ks][0]), rA, mArA));
            af[ks][1] = packH(fmaf(bflo(srcP[ks][1]), rB, mBrB), fmaf(bfhi(srcP[ks][1]), rB, mBrB));
            af[ks][2] = packH(fmaf(bflo(srcP[ks][2]), rA, mArA), fmaf(bfhi(srcP[ks][2]), rA, mArA));
            af[ks][3] = packH(fmaf(bflo(srcP[ks][3]), rB, mBrB), fmaf(bfhi(srcP[ks][3]), rB, mBrB));
            fenceR4(af[ks]);
          }
        }
        if (k == 0) barWait(wBarRes, 0);
        if constexpr (HACC) {
          uint32_t accH0[16], accH1[16];
          { const uint64_t dw = desc(su(sWg)); wgFence(); tt16Chain64h<8192>(accH0, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          { const uint64_t dw = desc(su(sWg) + 16384u); wgFence(); tt16Chain64h<8192>(accH1, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait1(); tt16FenceR16(accH0);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * nb + q)));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH0[2 * nb]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb]) : "r"(t0), "r"(0x38003800u));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH0[2 * nb + 1]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(0x38003800u));
          }
          wgWait0(); tt16FenceR16(accH1);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * (8 + nb) + q)));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH1[2 * nb]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb]) : "r"(t0), "r"(0x38003800u));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH1[2 * nb + 1]), "r"(0x38003800u), "r"(gb));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb + 1]) : "r"(t1), "r"(0x38003800u));
          }
        } else {
          float acc[32];
          { const uint64_t dw = desc(su(sWg)); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t v0 = packB(acc[4 * nb], acc[4 * nb + 1]), v1 = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * nb + q)));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(0x3F003F00u), "r"(gb));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb]) : "r"(t0), "r"(0x3F003F00u));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(0x3F003F00u), "r"(gb));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(0x3F003F00u));
          }
          { const uint64_t dw = desc(su(sWg) + 16384u); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t v0 = packB(acc[4 * nb], acc[4 * nb + 1]), v1 = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * (8 + nb) + q)));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(0x3F003F00u), "r"(gb));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb]) : "r"(t0), "r"(0x3F003F00u));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(0x3F003F00u), "r"(gb));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb + 1]) : "r"(t1), "r"(0x3F003F00u));
          }
        }

        barWait(fullProd + wg, k & 1);
        {
          const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                         : "r"(uXY + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
          }
          float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
            const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
            sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
            sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
          }
          sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
          sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
          va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
          vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
          const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
          const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + 1e-5f);
          const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
            af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
            af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
            af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
            fenceR4(af[ks]);
          }
        }
        saY = 0.f; sbY = 0.f; vaY = 0.f; vbY = 0.f;
        barSync(1 + wg);
        if constexpr (HACC) {
          auto resHalfH = [&](int halfIdx, const uint32_t (&a16)[16]) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int npG = 4 * halfIdx + np;
              const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
              const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
              uint32_t pr[4];
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(pr[0]),"=r"(pr[1]),"=r"(pr[2]),"=r"(pr[3]) : "r"(addr) : "memory");
              uint32_t y[4];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
                uint32_t boH, u0, u1, d0, d1;
                asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(boH) : "r"(su(sObH + 4 * nb + q)));
                asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u0) : "r"(a16[2 * nbL]), "r"(boH));
                asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(u1) : "r"(a16[2 * nbL + 1]), "r"(boH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d0) : "r"(u0), "r"(g16[2 * nb]));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d1) : "r"(u1), "r"(g16[2 * nb + 1]));
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                uint32_t b0 = packB(f0.x, f0.y), b1 = packB(f1.x, f1.y);
                asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(y[2 * h]) : "r"(b0), "r"(pr[2 * h]));
                asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(y[2 * h + 1]) : "r"(b1), "r"(pr[2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = bflo(y[0]), a1 = bfhi(y[0]), a2 = bflo(y[2]), a3 = bfhi(y[2]);
              const float b0 = bflo(y[1]), b1 = bfhi(y[1]), b2 = bflo(y[3]), b3 = bfhi(y[3]);
              saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
              sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
            }
          };
          uint32_t accH0[16], accH1[16];
          { const uint64_t dw = desc(su(sWo)); wgFence(); tt16Chain64h<8192>(accH0, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          { const uint64_t dw = desc(su(sWo) + 16384u); wgFence(); tt16Chain64h<8192>(accH1, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait1(); tt16FenceR16(accH0);
          resHalfH(0, accH0);
          wgWait0(); tt16FenceR16(accH1);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
          resHalfH(1, accH1);
        } else {
          auto resHalf = [&](int halfIdx, const float (&a32)[32]) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int npG = 4 * halfIdx + np;
              const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
              const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
              uint32_t y[4];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
                const float2 bo = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
                uint32_t u0 = packB(a32[4 * nbL] + bo.x, a32[4 * nbL + 1] + bo.y);
                uint32_t u1 = packB(a32[4 * nbL + 2] + bo.x, a32[4 * nbL + 3] + bo.y);
                asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(pOrig[npG][2 * h]));
                asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(pOrig[npG][2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = bflo(y[0]), a1 = bfhi(y[0]), a2 = bflo(y[2]), a3 = bfhi(y[2]);
              const float b0 = bflo(y[1]), b1 = bfhi(y[1]), b2 = bflo(y[3]), b3 = bfhi(y[3]);
              saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
              sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
            }
          };
          float acc[32];
          { const uint64_t dw = desc(su(sWo)); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
          resHalf(0, acc);
          { const uint64_t dw = desc(su(sWo) + 16384u); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
          resHalf(1, acc);
        }

        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.mp, uP, 0, i, j0); store3(&p.mp, uP + 8192u, 64, i, j0);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / 128.f), meanB = sbY * (1.f / 128.f);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / 128.f)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        pOrig[ks][0] = packH(fmaf(bflo(pOrig[ks][0]), rA, mArA), fmaf(bfhi(pOrig[ks][0]), rA, mArA));
        pOrig[ks][1] = packH(fmaf(bflo(pOrig[ks][1]), rB, mBrB), fmaf(bfhi(pOrig[ks][1]), rB, mBrB));
        pOrig[ks][2] = packH(fmaf(bflo(pOrig[ks][2]), rA, mArA), fmaf(bfhi(pOrig[ks][2]), rA, mArA));
        pOrig[ks][3] = packH(fmaf(bflo(pOrig[ks][3]), rB, mBrB), fmaf(bfhi(pOrig[ks][3]), rB, mBrB));
        fenceR4(pOrig[ks]);
      }

      const int jA = j0 + 16 * wiw + g, jB = jA + 8;
      const float mA = (i < p.L && jA < p.L) ? (p.mask ? p.mask[(size_t)jA * p.L + i] : 1.f) : 0.f;
      const float mB = (i < p.L && jB < p.L) ? (p.mask ? p.mask[(size_t)jB * p.L + i] : 1.f) : 0.f;

      auto planes64H = [&](auto pcTag, uint32_t (&hacc)[16]) {
        constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
        tt16FenceR16(hacc);
        if constexpr (pc == 4) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + wg);
        }
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
        uint32_t pA[4], pB[4];
        auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm) {
          uint32_t tv, r;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
          return packB(f.x, f.y);
        };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          pA[m] = gate2H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA);
          pB[m] = gate2H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
          if constexpr (PTRIM) { pA[m] &= 0xfffcfffcu; pB[m] &= 0xfffcfffcu; }
        }
        const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
        const uint32_t at = uXY + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ (ch & 7u)) << 4);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        if constexpr (pc == 3 || pc == 7) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            store3(&p.ma, uXY, j0, i, 64 * blk); store3(&p.mb, uXY + 8192u, j0, i, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if constexpr (pc == 1) {     // (#647, ChatGPT 20:10: the next pair tile's load issued two plane groups earlier; only the pair write is outstanding here)
          if (issuer && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            issueP(k + 1);
          }
        }
      };

      auto p64Ring = [&](int u, uint32_t (&d)[16]) __attribute__((always_inline)) {
        const int wIdx = wBase + u, sl = wIdx & 3;
        const uint32_t ph = ((uint32_t)wIdx >> 2) & 1u;
        barWait(winFull + sl, ph);
        const uint64_t dd = desc(su(sWinR) + (uint32_t)sl * 16384u);
        wgFence(); tt16Chain64h<8192>(d, pOrig, (uint32_t)dd, (uint32_t)(dd >> 32)); wgCommit();
      };
      uint32_t accAH[16], accBH[16];
      p64Ring(0, accAH);
      p64Ring(1, accBH); wgWait1(); releaseWin(wBase + 0); planes64H(std::integral_constant<int, 0>{}, accAH);
      p64Ring(2, accAH); wgWait1(); releaseWin(wBase + 1); planes64H(std::integral_constant<int, 1>{}, accBH);
      p64Ring(3, accBH); wgWait1(); releaseWin(wBase + 2); planes64H(std::integral_constant<int, 2>{}, accAH);
      p64Ring(4, accAH); wgWait1(); releaseWin(wBase + 3); planes64H(std::integral_constant<int, 3>{}, accBH);
      p64Ring(5, accBH); wgWait1(); releaseWin(wBase + 4); planes64H(std::integral_constant<int, 4>{}, accAH);
      p64Ring(6, accAH); wgWait1(); releaseWin(wBase + 5); planes64H(std::integral_constant<int, 5>{}, accBH);
      p64Ring(7, accBH); wgWait1(); releaseWin(wBase + 6); planes64H(std::integral_constant<int, 6>{}, accAH);
      wgWait0(); releaseWin(wBase + 7);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(pOrig[ks]);
      planes64H(std::integral_constant<int, 7>{}, accBH);

      if (k + 1 < nIter) {
        if (issuer) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueProd(k + 1);
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int wIdx = wBase + u, sl = wIdx & 3;
        barWait(winFull + sl, ((uint32_t)wIdx >> 2) & 1u);
        releaseWin(wIdx);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline bool tt16HaccOn() {
  static const bool on = !(getenv("AF3_TT16_HACC") && !atoi(getenv("AF3_TT16_HACC")));
  return on;
}

inline bool runGatedTin16_3WG(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                              const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!canFuseTin16(L, Lp) || !FUSE_TIN16.use3wg || !FUSE_TIN16.a16 || !FUSE_TIN16.b16 || !FUSE_TIN16.packedWin) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const uint64_t plane = (uint64_t)Lp * Lp;
  if (L < Lp) {
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)FUSE_TIN16.a16, (const void*)FUSE_TIN16.b16, L, Lp)).second) {
      CK(cudaMemsetAsync(FUSE_TIN16.a16, 0, plane * C * 2, STREAM));
      CK(cudaMemsetAsync(FUSE_TIN16.b16, 0, plane * C * 2, STREAM));
    }
  }
  ParamsTT16_3 p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN16.mask;
  p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (pTrim16On(L)) {
    if (tt16HaccOn()) {
      static LF_TLS bool attrPH = false;
      if (!attrPH) { smemAttrNamed((toutgTin90K16_3WG<true, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,HACC>"); attrPH = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    } else {
      static LF_TLS bool attrP = false;
      if (!attrP) { smemAttrNamed((toutgTin90K16_3WG<true, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM>"); attrP = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    }
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutgTin90K16_3WG<false, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG"); attr = true; }
    trunkPdlLaunch<1>((toutgTin90K16_3WG<false, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  }
  FUSE_TIN16.done = true;
  return true;
}

inline bool runGatedTin16(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                          const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (FUSE_TIN16.use3wg) return runGatedTin16_3WG(prodT, gc, bc, gi, bi, Wout, Wg, pair, L, Lp);
  if (!canFuseTin16(L, Lp) || !FUSE_TIN16.a16 || !FUSE_TIN16.b16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  const bool useEdge = (L % 64) >= 1 && (L % 64) <= 16;
  ParamsTT16 p{};
  p.mprod  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t fast = C * 2, slow = fast * (uint64_t)L;
  p.mpE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { slow, fast },
                        { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wg, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.maE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mbE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.g_in = FUSE_TIN16.g_in; p.b_in = FUSE_TIN16.b_in; p.mask = FUSE_TIN16.mask;
  p.prodPtr = reinterpret_cast<const uint8_t*>(prodT);
  p.a = reinterpret_cast<uint16_t*>(FUSE_TIN16.a16); p.b = reinterpret_cast<uint16_t*>(FUSE_TIN16.b16);
  p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((Lp + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min((p.tiles + LayTT16::R - 1) / LayTT16::R, sms);
  if (useEdge) {
    static LF_TLS bool attrE = false;
    if (!attrE) { smemAttrNamed((toutgTin90K16<true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E>"); attrE = true; }
    trunkPdlLaunch<1>(toutgTin90K16<true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutgTin90K16<false>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16"); attr = true; }
    trunkPdlLaunch<1>(toutgTin90K16<false>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
  }
  FUSE_TIN16.done = true;
  return true;
}

// ---- (#288, Gemini/ChatGPT) fused 3-WG E8 toutg90K(out, prod_T = triContractTN(b8, a8)) + tin90K(in, T=true, E8 HACC):
// 96 KB resident E8 weights (sWo 16K + sWg 16K + sWin 64K) + 3 x 40 KB independent WG buffers (sP 16K + sProd 16K + sOut 8K)
// = 222,288 B <= 232,448 B. Zero CTA __syncthreads() in loop, zero weight reloads, both sP(k+1) and sProd(k+1) prefetched,
// incoming LN_in stats fused into residual loop, 2x m64n64k32.f32 (REG:149 STACK:0, 0 C7512). Real pair/a8/b8 bytes exact!
// AF3_TOUT_TIN8=0: off (separate toutg90K E8 + tin90K E8).
struct FuseTin8 {
  bool want = false, done = false;
  const float* mask = nullptr;
  const uint8_t* win8 = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int L = 0, Lp = 0;
};
inline LF_TLS FuseTin8 FUSE_TIN8;

struct LayTT8 {
  static constexpr int R = 3, WG_SZ = 40960;     // 16K sP + 16K sProd + 8K sOut
  static constexpr int WO_O  = R * WG_SZ;        // 122,880
  static constexpr int WG_O  = WO_O + 16384;     // 139,264
  static constexpr int WIN_O = WG_O + 16384;     // 155,648
  static constexpr int F_O   = WIN_O + 65536;    // 221,184 (128 f32 ob + 64 u32 gb_bf16, or 64 u32 ob_f16 + 64 u32 gb_f16)
  static constexpr int BAR_O = F_O + 1024;       // 222,208
  static constexpr int SMEM  = BAR_O + (2 * R + 2) * 8 + 16;  // 222,288 <= 232,448
  static constexpr int NTHR  = R * 128;
};
static_assert(LayTT8::SMEM <= 232448, "toutgTin90K8 shared memory");

struct ParamsTT8 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  const float *ob, *gb, *mask;
  int L, Lp, tilesRow, tiles;
  uint32_t e8kg; float e8io;
};

#if LF_GIN90
__device__ __forceinline__ void tt8FenceF32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void tt8FenceR16(uint32_t (&a)[16]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]) :: "memory");
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt8Mma64(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt8MmaE8H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int P>
__device__ __forceinline__ void tt8Prod64E8(uint32_t (&acc)[16], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tt8MmaE8H<P * 8192, 0>(acc, a8[0], lo, hi); tt8MmaE8H<P * 8192 + 32, 1>(acc, a8[1], lo, hi);
  tt8MmaE8H<P * 8192 + 64, 1>(acc, a8[2], lo, hi); tt8MmaE8H<P * 8192 + 96, 1>(acc, a8[3], lo, hi);
}
template <int G>
__device__ __forceinline__ void tt8Prod128E8(uint32_t (&acc)[32], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaE8_128h<G * 16384, 0>(acc, a8[0], lo, hi);      tgMmaE8_128h<G * 16384 + 32, 1>(acc, a8[1], lo, hi);
  tgMmaE8_128h<G * 16384 + 64, 1>(acc, a8[2], lo, hi); tgMmaE8_128h<G * 16384 + 96, 1>(acc, a8[3], lo, hi);
}
#endif

template <int PROD_MODE = 0>
__global__ void __launch_bounds__(LayTT8::NTHR, 1) toutgTin90K8(const __grid_constant__ ParamsTT8 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = LayTT8::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo  = smem + LayTT8::WO_O;
  uint8_t* sWg  = smem + LayTT8::WG_O;
  uint8_t* sWin = smem + LayTT8::WIN_O;
  float* sOb    = reinterpret_cast<float*>(smem + LayTT8::F_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(sOb + tout90::C);
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT8::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarOG   = fullProd + R;
  uint64_t* wBarIn   = wBarOG + 1;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < tout90::C) sOb[tid] = p.ob[tid];
  if (tid < tout90::C / 2) sGb[tid] = packB(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarOG, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarOG, 32768);
    tma3(su(sWo), &p.mwo, wBarOG, 0, 0);
    tma3(su(sWg), &p.mwg, wBarOG, 0, 0);
    barExpect(wBarIn, 65536);
    tma3(su(sWin), &p.mwin, wBarIn, 0, 0);
    tma3(su(sWin) + 32768, &p.mwin, wBarIn, 0, 256);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* wgBase = smem + wg * LayTT8::WG_SZ;
  uint8_t* sP    = wgBase;
  uint8_t* sProd = wgBase + 16384;
  uint8_t* sOut  = wgBase + 32768;
  const uint32_t uP = su(sP), uProd = su(sProd), uOut = su(sOut);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP,        &p.mp, fullP + wg, 0,  i, j0);
    load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, PROD_MODE == 2 ? 8192 : 16384);
    load3(uProd, &p.mprod, fullProd + wg, j0, i, 0);
  };
  uint32_t amaxB = 0u;
  const float epsScaled = (PROD_MODE == 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }

  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwin = desc(su(sWin));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo = (uint32_t)dwin, winhi = (uint32_t)(dwin >> 32);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    float saY = 0.f, sbY = 0.f, vaY = 0.f, vbY = 0.f;
    {
      // 1) LN_in(pair) from sP -> af8, then Wg half 0 (m64n64k32)
      barWait(fullP + wg, k & 1);
      uint32_t af8[4][4];
      {
        uint32_t af[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                       : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
          const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = e8x2t(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
        e8Frag(af8, af);
      }
      if (k == 0) barWait(wBarOG, 0);
      float acc[32];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      tt8Mma64<0, 0>(acc, af8[0], wglo, wghi); tt8Mma64<32>(acc, af8[1], wglo, wghi);
      tt8Mma64<64>(acc, af8[2], wglo, wghi);   tt8Mma64<96>(acc, af8[3], wglo, wghi);
      wgCommit();

      // 2) While Wg half 0 runs, wait sProd, load & LN_c(prod_T) -> fa8, and prefetch sProd(k+1)
      barWait(fullProd + wg, k & 1);
      uint32_t fa8[4][4];
      if constexpr (PROD_MODE == 2) {
        uint32_t raw8[4][4];
        loadProdE8Sw64(raw8, uProd, wiw, lane);
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
      } else {
        uint32_t fa[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]),"=r"(fa[ks][1]),"=r"(fa[ks][2]),"=r"(fa[ks][3])
                       : "r"(uProd + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
        }
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        if constexpr (PROD_MODE == 1) amaxAccumBf16(amaxB, fa);
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
          const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = e8x2t(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = e8x2t(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = e8x2t(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = e8x2t(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        }
        e8Frag(fa8, fa);
      }

      // Half 0: wait Wg0 -> pack g16[0..15] -> Wo0 (overlapped with sigmoid) -> residual half 0
      wgWait0(); tt8FenceF32(acc);
      uint32_t g16[16];
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        g16[2 * nb]     = packB(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      tt8Mma64<0, 0>(acc, fa8[0], wolo, wohi); tt8Mma64<32>(acc, fa8[1], wolo, wohi);
      tt8Mma64<64>(acc, fa8[2], wolo, wohi);   tt8Mma64<96>(acc, fa8[3], wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 16; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x3F003F00u));
      }
      auto resHalf = [&](int halfIdx, const float (&a32)[32]) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int npG = 4 * halfIdx + np;
          const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
          const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
          uint32_t x[4], y[4];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
            const float2 bo = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
            uint32_t u0 = packB(fmaf(a32[4 * nbL], p.e8io, bo.x), fmaf(a32[4 * nbL + 1], p.e8io, bo.y));
            uint32_t u1 = packB(fmaf(a32[4 * nbL + 2], p.e8io, bo.x), fmaf(a32[4 * nbL + 3], p.e8io, bo.y));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nbL]), "r"(x[2 * h]));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nbL + 1]), "r"(x[2 * h + 1]));
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
          const float a0 = bflo(y[0]), a1 = bfhi(y[0]), a2 = bflo(y[2]), a3 = bfhi(y[2]);
          const float b0 = bflo(y[1]), b1 = bfhi(y[1]), b2 = bflo(y[3]), b3 = bfhi(y[3]);
          saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
          sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
        }
      };
      wgWait0(); tt8FenceF32(acc);
      resHalf(0, acc);

      // Half 1: Wg1 -> pack g16[0..15] -> Wo1 (overlapped with sigmoid) -> residual half 1
      wgFence();
      tt8Mma64<8192, 0>(acc, af8[0], wglo, wghi); tt8Mma64<8192 + 32>(acc, af8[1], wglo, wghi);
      tt8Mma64<8192 + 64>(acc, af8[2], wglo, wghi); tt8Mma64<8192 + 96>(acc, af8[3], wglo, wghi);
      wgCommit();
      wgWait0(); tt8FenceF32(acc);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        g16[2 * nb]     = packB(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      }
      wgFence();
      tt8Mma64<8192, 0>(acc, fa8[0], wolo, wohi); tt8Mma64<8192 + 32>(acc, fa8[1], wolo, wohi);
      tt8Mma64<8192 + 64>(acc, fa8[2], wolo, wohi); tt8Mma64<8192 + 96>(acc, fa8[3], wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 16; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (8 + (gi >> 1)) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x3F003F00u));
      }
      wgWait0(); tt8FenceF32(acc);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      resHalf(1, acc);

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(&p.mp, uP,        0,  i, j0);
        store3(&p.mp, uP + 8192, 64, i, j0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }

    // 5) Finish incoming LN_in(pair_new) from hot sP -> fa8
    uint32_t fa8[4][4];
    {
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / tout90::C), meanB = sbY * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
      uint32_t fy[KS][4];
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fy[ks][0]),"=r"(fy[ks][1]),"=r"(fy[ks][2]),"=r"(fy[ks][3])
                     : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        fy[ks][0] = e8x2t(fmaf(bflo(fy[ks][0]), rA, mArA), fmaf(bfhi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(bflo(fy[ks][1]), rB, mBrB), fmaf(bfhi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(bflo(fy[ks][2]), rA, mArA), fmaf(bfhi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(bflo(fy[ks][3]), rB, mBrB), fmaf(bfhi(fy[ks][3]), rB, mBrB));
      }
      e8Frag(fa8, fy);
    }

    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) { mA = (i < p.L && jA < p.L) ? 1.f : 0.f; mB = (i < p.L && jB < p.L) ? 1.f : 0.f; }
    else if (i < p.L) { if (jA < p.L) mA = p.mask[(size_t)jA * p.L + i]; if (jB < p.L) mB = p.mask[(size_t)jB * p.L + i]; }

    if (k == 0) barWait(wBarIn, 0);

    // 6) Incoming Win 8x m64n64k32.f16.e4m3.e4m3 ping-pong -> sOut (8 KB)
    auto planes64H = [&](auto pcTag, uint32_t (&hacc)[16]) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      tt8FenceR16(hacc);
      if constexpr (pc == 0) {
        if (k > 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
        }
      } else if constexpr (pc == 4) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m], hacc[2 * (m + 4)], hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ ((ch >> 1) & 3u)) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uOut + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, uOut,         j0, i, 64 * blk);
          store3(&p.mb, uOut + 4096u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (pc == 3) {
            if (k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
      }
    };

    uint32_t accAH[16], accBH[16];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    wgFence(); tt8Prod64E8<0>(accAH, fa8, winlo, winhi); wgCommit();
    wgFence(); tt8Prod64E8<1>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
    wgFence(); tt8Prod64E8<2>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
    wgFence(); tt8Prod64E8<3>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
    wgFence(); tt8Prod64E8<4>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
    wgFence(); tt8Prod64E8<5>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
    wgFence(); tt8Prod64E8<6>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
    wgFence(); tt8Prod64E8<7>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
    wgWait0();
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 7>{}, accBH);
  }
  if constexpr (PROD_MODE == 1) { if (nIter > 0) amaxFlushBf16(amaxB, p.dAmax, lane); }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// ---- (#544, Gemini/ChatGPT) HACC + zero-reload fy + 4x m64n128k32 Win form of toutgTin90K8 ----
// Strictly gated on allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && L >= AF3_TT8_MIN (default 384; AF3_TT8_HACC=0 off).
// Cuts QGMMA count in half (48 -> 24, all full N=128 f16-accum) and eliminates all 8 ldmatrix.x4 reloads of sP.
template <int PROD_MODE = 0>
__global__ void __launch_bounds__(LayTT8::NTHR, 1) toutgTin90K8H(const __grid_constant__ ParamsTT8 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using LY = LayTT8;
  constexpr int R = LY::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo  = smem + LY::WO_O;
  uint8_t* sWg  = smem + LY::WG_O;
  uint8_t* sWin = smem + LY::WIN_O;
  uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LY::F_O);
  uint32_t* sGbH = sObH + 64;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarOG   = fullProd + R;
  uint64_t* wBarIn   = wBarOG + 1;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < 64) {
    sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
    sGbH[tid] = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  }
  const uint32_t e8kgH = packH(bflo(p.e8kg), bflo(p.e8kg));
  const uint32_t e8ioH = packH(p.e8io, p.e8io);
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarOG, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarOG, 32768);
    tma3(su(sWo), &p.mwo, wBarOG, 0, 0);
    tma3(su(sWg), &p.mwg, wBarOG, 0, 0);
    barExpect(wBarIn, 65536);
    tma3(su(sWin), &p.mwin, wBarIn, 0, 0);
    tma3(su(sWin) + 32768, &p.mwin, wBarIn, 0, 256);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* wgBase = smem + wg * LY::WG_SZ;
  uint8_t* sP    = wgBase;
  uint8_t* sProd = wgBase + 16384;
  uint8_t* sOut  = wgBase + 32768;
  const uint32_t uP = su(sP), uProd = su(sProd), uOut = su(sOut);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP,        &p.mp, fullP + wg, 0,  i, j0);
    load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, PROD_MODE == 2 ? 8192 : 16384);
    load3(uProd, &p.mprod, fullProd + wg, j0, i, 0);
  };
  uint32_t amaxB = 0u;
  const float epsScaled = (PROD_MODE == 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }

  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwin = desc(su(sWin));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo = (uint32_t)dwin, winhi = (uint32_t)(dwin >> 32);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    float saY = 0.f, sbY = 0.f, vaY = 0.f, vbY = 0.f;
    uint32_t accAH[32], fy[KS][4];
    {
      // 1) LN_in(pair) from sP -> af8, then full 128-col Wg (m64n128k32.f16)
      barWait(fullP + wg, k & 1);
      uint32_t af8[4][4];
      {
        uint32_t af[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                       : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
          const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = e8x2t(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
        e8Frag(af8, af);
      }
      if (k == 0) barWait(wBarOG, 0);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      tgChainE8_128h(accAH, af8, wglo, wghi);
      wgCommit();

      // 2) While full Wg runs, wait sProd, load & LN_c(prod_T) -> fa8, and prefetch sProd(k+1)
      barWait(fullProd + wg, k & 1);
      uint32_t fa8[4][4];
      if constexpr (PROD_MODE == 2) {
        uint32_t raw8[4][4];
        loadProdE8Sw64(raw8, uProd, wiw, lane);
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
      } else {
        uint32_t fa[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]),"=r"(fa[ks][1]),"=r"(fa[ks][2]),"=r"(fa[ks][3])
                       : "r"(uProd + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
        }
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        if constexpr (PROD_MODE == 1) amaxAccumBf16(amaxB, fa);
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
          const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = e8x2t(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = e8x2t(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = e8x2t(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = e8x2t(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        }
        e8Frag(fa8, fa);
      }

      // 3) Wait Wg -> g16[32], launch full 128-col Wo overlapped with f16x2 sigmoid
      wgWait0(); tgFenceR32(accAH);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      uint32_t g16[32];
#pragma unroll
      for (int gi = 0; gi < 32; ++gi) g16[gi] = accAH[gi];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      tgChainE8_128h(accAH, fa8, wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 32; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(e8kgH), "r"(sGbH[4 * (gi >> 1) + q]));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x38003800u));
      }
      wgWait0(); tgFenceR32(accAH);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);

      // 4) Residual into sP AND keep rounded bf16 pair_new directly in fy[KS][4] (zero SMEM reload in Step 5!)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
        const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
        uint32_t x[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int nb = 2 * ks + h;
          const uint32_t bo = sObH[4 * nb + q];
          uint32_t u0, u1, d0, d1;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(accAH[2 * nb]),     "r"(e8ioH), "r"(bo));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(accAH[2 * nb + 1]), "r"(e8ioH), "r"(bo));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d0) : "r"(u0), "r"(g16[2 * nb]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d1) : "r"(u1), "r"(g16[2 * nb + 1]));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
          const uint32_t b0 = packB(f0.x, f0.y), b1 = packB(f1.x, f1.y);
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(fy[ks][2 * h])     : "r"(b0), "r"(x[2 * h]));
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(fy[ks][2 * h + 1]) : "r"(b1), "r"(x[2 * h + 1]));
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(addr), "r"(fy[ks][0]), "r"(fy[ks][1]), "r"(fy[ks][2]), "r"(fy[ks][3]) : "memory");
        const float a0 = bflo(fy[ks][0]), a1 = bfhi(fy[ks][0]), a2 = bflo(fy[ks][2]), a3 = bfhi(fy[ks][2]);
        const float b0 = bflo(fy[ks][1]), b1 = bfhi(fy[ks][1]), b2 = bflo(fy[ks][3]), b3 = bfhi(fy[ks][3]);
        saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
        sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(&p.mp, uP,        0,  i, j0);
        store3(&p.mp, uP + 8192, 64, i, j0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }

    // 5) Finish incoming LN_in(pair_new) directly from in-register fy[KS][4] -> fa8
    uint32_t fa8[4][4];
    {
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / tout90::C), meanB = sbY * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fy[ks][0] = e8x2t(fmaf(bflo(fy[ks][0]), rA, mArA), fmaf(bfhi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(bflo(fy[ks][1]), rB, mBrB), fmaf(bfhi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(bflo(fy[ks][2]), rA, mArA), fmaf(bfhi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(bflo(fy[ks][3]), rB, mBrB), fmaf(bfhi(fy[ks][3]), rB, mBrB));
      }
      e8Frag(fa8, fy);
    }

    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) { mA = (i < p.L && jA < p.L) ? 1.f : 0.f; mB = (i < p.L && jB < p.L) ? 1.f : 0.f; }
    else if (i < p.L) { if (jA < p.L) mA = p.mask[(size_t)jA * p.L + i]; if (jB < p.L) mB = p.mask[(size_t)jB * p.L + i]; }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);

    if (k == 0) barWait(wBarIn, 0);

    // 6) Incoming Win 4x m64n128k32.f16.e4m3.e4m3 ping-pong -> sOut (8 KB)
    auto planes64H = [&](auto pcTag, const uint32_t* hacc) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      if constexpr (pc == 0) {
        if (k > 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
        }
      } else if constexpr (pc == 4) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m], hacc[2 * (m + 4)], hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ ((ch >> 1) & 3u)) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uOut + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, uOut,         j0, i, 64 * blk);
          store3(&p.mb, uOut + 4096u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (pc == 3) {
            if (k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
      }
    };

    uint32_t accBH[32];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    wgFence(); tt8Prod128E8<0>(accAH, fa8, winlo, winhi); wgCommit();
    wgFence(); tt8Prod128E8<1>(accBH, fa8, winlo, winhi); wgCommit();
    wgWait1(); tgFenceR32(accAH);
    planes64H(std::integral_constant<int, 0>{}, accAH);
    planes64H(std::integral_constant<int, 1>{}, accAH + 16);
    wgFence(); tt8Prod128E8<2>(accAH, fa8, winlo, winhi); wgCommit();
    wgWait1(); tgFenceR32(accBH);
    planes64H(std::integral_constant<int, 2>{}, accBH);
    planes64H(std::integral_constant<int, 3>{}, accBH + 16);
    wgFence(); tt8Prod128E8<3>(accBH, fa8, winlo, winhi); wgCommit();
    wgWait1(); tgFenceR32(accAH);
    planes64H(std::integral_constant<int, 4>{}, accAH);
    planes64H(std::integral_constant<int, 5>{}, accAH + 16);
    wgWait0(); tgFenceR32(accBH);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 6>{}, accBH);
    planes64H(std::integral_constant<int, 7>{}, accBH + 16);
  }
  if constexpr (PROD_MODE == 1) { if (nIter > 0) amaxFlushBf16(amaxB, p.dAmax, lane); }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline int tt8HaccEnv() {
  static const int v = [] { const char* s = getenv("AF3_TT8_HACC"); return s ? atoi(s) : 1; }();
  return v;
}
inline int tt8HaccMin() {
  static const int v = [] { const char* s = getenv("AF3_TT8_MIN"); return s ? atoi(s) : 384; }();
  return v;
}

inline bool canFuseTin8(int L, int Lp, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg) {
  static const bool hopper = hopperKernels();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;
#endif
  if (!hopper || !fold || !FUSE_TIN8.want || !FUSE_TIN8.win8 || !e8On()) return false;
  if (FUSE_TIN8.L != L || FUSE_TIN8.Lp != Lp || L < h90TriMin() || (Lp % 16) != 0) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
  return eo.w && eg.w;
}

inline bool runGatedTin8(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                         const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!FUSE_TIN8.want || !FUSE_TIN8.a8 || !FUSE_TIN8.b8 || !FUSE_TIN8.win8) return false;
  if (!canFuseTin8(L, Lp, gc, bc, gi, bi, Wout, Wg)) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
  if (!eo.w || !eg.w) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsTT8 p{};
  p.dAmax = PROD_P8.dAmax;
  p.dEpsScaled = PROD_P8.dEpsScaled;
  p.mprod = (PROD_P8.mode == 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = e8Map(eo.w);
  p.mwg   = e8Map(eg.w);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                       { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN8.mask;
  p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool useH = lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                    tt8HaccEnv() > 0 && L >= tt8HaccMin();
  const dim3 gr((unsigned)std::min((p.tiles + LayTT8::R - 1) / LayTT8::R, sms));
  if (useH) {
    if (PROD_P8.mode == 2) {
      static LF_TLS bool attrHP2 = false;
      if (!attrHP2) { smemAttrNamed(toutgTin90K8H<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<2>"); attrHP2 = true; }
      trunkPdlLaunch<1>(toutgTin90K8H<2>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 1) {
      static LF_TLS bool attrHP1 = false;
      if (!attrHP1) {
        smemAttrNamed(toutgTin90K8H<1>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<1>");
        smemAttrNamed(toutgTin90K8H<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<2>");
        attrHP1 = true;
      }
      trunkPdlLaunch<1>(toutgTin90K8H<1>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else {
      static LF_TLS bool attrH = false;
      if (!attrH) { smemAttrNamed(toutgTin90K8H<0>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H"); attrH = true; }
      trunkPdlLaunch<1>(toutgTin90K8H<0>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  } else {
    if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2 = false;
      if (!attrP2) { smemAttrNamed(toutgTin90K8<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<2>"); attrP2 = true; }
      trunkPdlLaunch<1>(toutgTin90K8<2>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 1) {
      static LF_TLS bool attrP1 = false;
      if (!attrP1) {
        smemAttrNamed(toutgTin90K8<1>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<1>");
        smemAttrNamed(toutgTin90K8<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<2>");
        attrP1 = true;
      }
      trunkPdlLaunch<1>(toutgTin90K8<1>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed(toutgTin90K8<0>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8"); attr = true; }
      trunkPdlLaunch<1>(toutgTin90K8<0>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  }
  FUSE_TIN8.done = true;
  return true;
}

template <int R, int NST>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob, const float* gb) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  if (FUSE_TIN8.want && !FUSE_TIN8.done && !ob && !gb && runGatedTin8(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  if (FUSE_TIN16.want && !FUSE_TIN16.done && !ob && !gb && runGatedTin16(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  if (FUSE_GIN.want && !ob && !gb && runGatedGin(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  using LY = LayG<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;                                             // (the slow form keeps the scale and offset in the kernel)
#endif
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (fold) { fo = foldLn(Wout, gc, bc, ob); fg = foldLn(Wg, gi, bi, gb); }
  E8W eo, eg;
  bool e8 = fold && e8On();
  if (e8) { eo = e8Weight(fo.w); eg = e8Weight(fg.w); e8 = eo.w && eg.w; }
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.ob = fold ? fo.bias : ob; p.gb = fold ? fg.bias : gb; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  if (e8) { p.mwo = e8Map(eo.w); p.mwg = e8Map(eg.w); p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv); }
  p.tailRows = 0;
  static const bool tailOn = !(getenv("AF3_TOUT_TAIL") && !atoi(getenv("AF3_TOUT_TAIL")));
  // (GH200 C109, same binary, 3 rounds x 3 warm folds, bytes 19/19 equal everywhere: 200 (w 8) trunk -1.0 ms 8b and 16b, total
  // -0.41 / -0.44%; 400 (w 16), 600 (w 24 -> 32), 800 (w 32) flat to +0.3% - so only the 8-wide tails. AF3_TOUT_TAIL=0: off)
  if (const int w = L % 64; tailOn && w > 0 && w <= 8) {
    const int wp = 8, rows = 64 / wp;
    p.mprodT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { (uint32_t)wp, (uint32_t)rows, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);   // (rows of wp < 64: see pswz)
    p.mpT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, (uint32_t)wp, (uint32_t)rows }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tilesRow = L / 64; p.tailRows = rows; p.tiles = L * p.tilesRow + (L + rows - 1) / rows;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutg90K<R, NST, false>), (size_t)LY::SMEM, "tout90::toutg90K"); smemAttrNamed((toutg90K<R, NST, true>), (size_t)LY::SMEM, "tout90::toutg90K"); attr = true; }
  static LF_TLS bool attrE8 = false;
  if (e8 && !attrE8) { smemAttrNamed((toutg90K<R, NST, true, true>), (size_t)LY::SMEM, "tout90::toutg90K"); attrE8 = true; }
  if (e8) trunkPdlLaunch<1>(toutg90K<R, NST, true, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  else if (fold) trunkPdlLaunch<1>(toutg90K<R, NST, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  else trunkPdlLaunch<1>(toutg90K<R, NST, false>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  return true;
}
}  // namespace tout90
