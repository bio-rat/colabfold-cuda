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
      *r0 = zs::pk(zs::lo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), zs::hi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = zs::pk(zs::lo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), zs::hi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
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
  packMark();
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
// (16a2 pb8): E4M3 SW64 register decode -> FP16x2 + FP32 centerNorm -> fa[8][4] for 100% FP16/FP32 HGMMA
template <bool LNTR = false, int NF, int NR>
__device__ __forceinline__ void lnProdE8ToFa16(uint32_t (&fa)[NF][4], const uint32_t (&raw8)[NR][4], float epsScaled, int g, int q) {
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t hA0, hA2, hB0, hB2, hA1, hA3, hB1, hB3;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hA0) : "h"((uint16_t)(raw8[j][0] & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hA2) : "h"((uint16_t)(raw8[j][0] >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hB0) : "h"((uint16_t)(raw8[j][1] & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hB2) : "h"((uint16_t)(raw8[j][1] >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hA1) : "h"((uint16_t)(raw8[j][2] & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hA3) : "h"((uint16_t)(raw8[j][2] >> 16)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hB1) : "h"((uint16_t)(raw8[j][3] & 0xffffu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hB3) : "h"((uint16_t)(raw8[j][3] >> 16)));
    fa[2 * j][0] = hA0; fa[2 * j][1] = hB0; fa[2 * j][2] = hA2; fa[2 * j][3] = hB2;
    fa[2 * j + 1][0] = hA1; fa[2 * j + 1][1] = hB1; fa[2 * j + 1][2] = hA3; fa[2 * j + 1][3] = hB3;
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&hA0));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&hA2));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&hA1));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&hA3));
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&hB0));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&hB2));
    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&hB1));
    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&hB3));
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
  const int src0 = (((g >> 1) + ((g & 1) << 2)) << 2) | q;
  const int src1 = src0 ^ 16;
  const bool isOdd = (g & 1) != 0;
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&fa[ks][0]));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&fa[ks][1]));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&fa[ks][2]));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&fa[ks][3]));
    const uint32_t qA0 = lnQ16<LNTR>(tr90::packH(fmaf(f0.x, lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(f0.y, lnR<LNTR>(rA), lnM<LNTR>(mArA))));
    const uint32_t qB0 = lnQ16<LNTR>(tr90::packH(fmaf(f1.x, lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(f1.y, lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
    const uint32_t qA2 = lnQ16<LNTR>(tr90::packH(fmaf(f2.x, lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(f2.y, lnR<LNTR>(rA), lnM<LNTR>(mArA))));
    const uint32_t qB2 = lnQ16<LNTR>(tr90::packH(fmaf(f3.x, lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(f3.y, lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
    const uint32_t v0A = __shfl_sync(~0u, qA0, src0), v0B = __shfl_sync(~0u, qB0, src1);
    const uint32_t v1A = __shfl_sync(~0u, qA2, src0), v1B = __shfl_sync(~0u, qB2, src1);
    fa[ks][0] = isOdd ? v0B : v0A; fa[ks][1] = isOdd ? v0A : v0B;
    fa[ks][2] = isOdd ? v1B : v1A; fa[ks][3] = isOdd ? v1A : v1B;
  }
}
// (#727) the same reader for an int8 prod with a scale a channel: sD[64] = packed f16 scales of channels (2 c, 2 c + 1)
template <int NF, int NR>
__device__ __forceinline__ void lnProdI8ToFa8(uint32_t (&fa8)[NF][4], uint32_t (&raw8)[NR][4], float epsScaled, int g, int q, const uint32_t* sD) {
  // (row j, 16-bit half h of word w holds channels 32 j + 16 (w >> 1) + 8 h + 2 q + {0, 1}: loadProdE8Sw64's order)
  uint32_t sc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) sc[j][i] = sD[16 * j + 4 * i + q];
  auto dec = [&](uint32_t u, int j, int i, uint32_t sel) -> float2 {
    uint32_t h = __byte_perm(u ^ 0x80808080u, 0x64646464u, sel), v;      // f16 halves 1024 + (code + 128)
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(h), "r"(0xe480e480u));   // - 1152, exact
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(v), "r"(sc[j][i]));
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
  };
  constexpr uint32_t LOP = 0x4140u, HIP = 0x4342u;
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a0 = dec(raw8[j][0], j, 0, LOP), a1 = dec(raw8[j][0], j, 1, HIP);
    const float2 a2 = dec(raw8[j][2], j, 2, LOP), a3 = dec(raw8[j][2], j, 3, HIP);
    const float2 b0 = dec(raw8[j][1], j, 0, LOP), b1 = dec(raw8[j][1], j, 1, HIP);
    const float2 b2 = dec(raw8[j][3], j, 2, LOP), b3 = dec(raw8[j][3], j, 3, HIP);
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
  auto norm4 = [&](uint32_t u, float r, float mr, int j, int i) -> uint32_t {
    const float2 f0 = dec(u, j, i, LOP);
    const float2 f1 = dec(u, j, i + 1, HIP);
    return e8x2t(fmaf(f0.x, r, mr), fmaf(f0.y, r, mr)) | (e8x2t(fmaf(f1.x, r, mr), fmaf(f1.y, r, mr)) << 16);
  };
  uint32_t q8[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q8[j][0] = norm4(raw8[j][0], rA, mArA, j, 0);
    q8[j][1] = norm4(raw8[j][1], rB, mBrB, j, 0);
    q8[j][2] = norm4(raw8[j][2], rA, mArA, j, 2);
    q8[j][3] = norm4(raw8[j][3], rB, mBrB, j, 2);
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
__global__ void toutPackE8K(const half* w, uint8_t* out, float scale, int trim = 0) {
  const int n = blockIdx.x, k = threadIdx.x;      // (<<<128, 128>>>)
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  out[(size_t)n * 128 + k] = e4m3TrimBits(__half2float(w[(size_t)n * 128 + ch]) * scale, trim);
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
  uint32_t e8kg = zs::HALF2; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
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
      for (int i = tid; i < tout90::C / 2; i += LY::NTHR) reinterpret_cast<uint32_t*>(sBc)[i] = zs::pk(0.5f * p.gb[2 * i], 0.5f * p.gb[2 * i + 1]);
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
        const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
        const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
        af[ks][0] = PK(fmaf(zs::lo(af[ks][0]), rA, mArA), fmaf(zs::hi(af[ks][0]), rA, mArA));
        af[ks][1] = PK(fmaf(zs::lo(af[ks][1]), rB, mBrB), fmaf(zs::hi(af[ks][1]), rB, mBrB));
        af[ks][2] = PK(fmaf(zs::lo(af[ks][2]), rA, mArA), fmaf(zs::hi(af[ks][2]), rA, mArA));
        af[ks][3] = PK(fmaf(zs::lo(af[ks][3]), rB, mBrB), fmaf(zs::hi(af[ks][3]), rB, mBrB));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf(fmaf(zs::lo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(zs::hi(af[ks][0]), rA, mArA), g0.y, c0.y));
        af[ks][1] = packH(fmaf(fmaf(zs::lo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(zs::hi(af[ks][1]), rB, mBrB), g0.y, c0.y));
        af[ks][2] = packH(fmaf(fmaf(zs::lo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(zs::hi(af[ks][2]), rA, mArA), g1.y, c1.y));
        af[ks][3] = packH(fmaf(fmaf(zs::lo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(zs::hi(af[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (zs::lo(af[ks][0]) + zs::hi(af[ks][0])) + (zs::lo(af[ks][2]) + zs::hi(af[ks][2]));
        sb += (zs::lo(af[ks][1]) + zs::hi(af[ks][1])) + (zs::lo(af[ks][3]) + zs::hi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = zs::lo(af[ks][0]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = zs::lo(af[ks][2]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = zs::lo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = zs::lo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf((zs::lo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((zs::hi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((zs::lo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((zs::hi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((zs::lo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((zs::hi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((zs::lo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((zs::hi(af[ks][3]) - mB) * rB, g1.y, c1.y));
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
        g16[2 * nb] = zs::pk(acc[4 * nb], acc[4 * nb + 1]);
        g16[2 * nb + 1] = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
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
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(E8 ? p.e8kg : zs::HALF2), "r"(reinterpret_cast<const uint32_t*>(sBc)[4 * (gi >> 1) + q]));
        asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(zs::HALF2));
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
          if constexpr (E8) { u0 = zs::pk(fmaf(acc[4 * nb], p.e8io, bo.x), fmaf(acc[4 * nb + 1], p.e8io, bo.y)); u1 = zs::pk(fmaf(acc[4 * nb + 2], p.e8io, bo.x), fmaf(acc[4 * nb + 3], p.e8io, bo.y)); }
          else { u0 = zs::pk(acc[4 * nb] + bo.x, acc[4 * nb + 1] + bo.y); u1 = zs::pk(acc[4 * nb + 2] + bo.x, acc[4 * nb + 3] + bo.y); }
          asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(x[2 * h]));
          asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(x[2 * h + 1]));
          continue;
        }
        const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
        const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
        float2 bo = make_float2(0.f, 0.f);
        if constexpr (FOLD) bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
        else if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
        y[2 * h] = zs::pk(fmaf(acc[4 * nb] + bo.x, ga.x, zs::lo(x[2 * h])), fmaf(acc[4 * nb + 1] + bo.y, ga.y, zs::hi(x[2 * h])));
        y[2 * h + 1] = zs::pk(fmaf(acc[4 * nb + 2] + bo.x, gb.x, zs::lo(x[2 * h + 1])), fmaf(acc[4 * nb + 3] + bo.y, gb.y, zs::hi(x[2 * h + 1])));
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
      *r0 = zs::pk(fmaf(acc[4 * nb] + bo.x, ga.x, zs::lo(x0)), fmaf(acc[4 * nb + 1] + bo.y, ga.y, zs::hi(x0)));
      *r1 = zs::pk(fmaf(acc[4 * nb + 2] + bo.x, gb.x, zs::lo(x1)), fmaf(acc[4 * nb + 3] + bo.y, gb.y, zs::hi(x1)));
#else
      *r0 = zs::pk(zs::lo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), zs::hi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = zs::pk(zs::lo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), zs::hi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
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
  const int tr = w8TrimE8(2);
  static LF_TLS std::map<std::pair<const half*, int>, E8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) if (e.second.w) CK(cudaFreeAsync(const_cast<uint8_t*>(e.second.w), STREAM)); made.clear(); });
    hooked = true;
  }
  const auto key = std::make_pair(w, tr);
  auto it = made.find(key);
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
  if (!std::isfinite(mx)) return made[key] = E8W{};   // (a non-finite folded weight: this weight stays on the f16 path)
  const int e = mx > 0.f ? (int)std::floor(std::log2(448.f / mx)) : 0;
  if (zs::F16 && (e > 23 || e < -15)) return made[key] = E8W{};   // (#875: the gate's packed constant 2^-(e+1) must be exact in the stream's format; else f16 weights)
  CK(cudaMalloc(&buf, (size_t)C * C));
  packMark();
  toutPackE8K<<<C, C, 0, STREAM>>>(w, buf, std::ldexp(1.f, e), tr);
  return made[key] = E8W{ buf, std::ldexp(1.f, -e) };
}
inline uint32_t bf16x2Pow2(float v) { return zs::pow2x2(v); }   // (a power of two: exact)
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
template <int RW = 2, bool E8_COMPACT = false, bool QKV8 = false> struct LayTG_ {
  static constexpr int R = RW, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O   = R * STG;
  static constexpr int WG_O   = WO_O + ((E8_COMPACT || QKV8) ? 16384 : 32768);
  static constexpr int WQKV_O = WG_O + ((E8_COMPACT || QKV8) ? 16384 : 32768);
  static constexpr int BAR_O  = WQKV_O + (QKV8 ? 50176 : 100352);     // HACC embeds B inside [WQKV_O .. WQKV_O + 100352] (or 50176 for QKV8 int8)
  static constexpr int FB_O   = BAR_O + ((E8_COMPACT || QKV8) ? 96 : 64);
  static constexpr int SMEM   = FB_O + (QKV8 ? 576 : (E8_COMPACT ? 512 : 768));
  static constexpr int NTHR   = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");
static_assert(LayTG_<3, true>::SMEM <= 232448, "toutGin90 3WG E8 shared memory");
static_assert(LayTG_<3, true, true>::SMEM <= 232448, "toutGin90 3WG QKV8 shared memory");

struct ProdP8Cfg {
  int mode = 0; // 0 = BF16, 1 = BF16 + pass-0 amax out, 2 = E4M3 prod read, 3 = int8 prod read and int8 planes out (#727)
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  bool ran = false;
  const float *i8A = nullptr, *i8B = nullptr, *i8D = nullptr;      // (#727, mode 3: float[128] each - code = plane value x i8A / i8B; prod value = code x i8D)
  bool i8Able = false;      // (#727, fable: set by any launch that went through the branch holding the int8 instance - pass 1 learns it)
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
  uint32_t e8kg = zs::HALF2; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
  bool edgeFirst = false;   // (AF3_TG_EDGE: tiles in reverse, the edge tiles first - H100A bd77ccd3 via neon 95d11b3a)
  CUtensorMap mv8t;          // (PV8T, #323) e4m3 V^T tiles: bytes {64, T * 128, L}, box {64, 128, 1}, 64B swizzle
  bool v8t = false; uint32_t v8sc = 0x4c004c00u;   // (the f16 V's factor to V/16, a power of two as f16x2)
  bool v8only = false;   // (AF3_V8ONLY: no f16 V store - fl90::V8T_ONLY; with it no qkvg K8 store either)
  CUtensorMap mk8t;          // (K8T: e4m3 K; Blk32K when !K8: f16 [rg4*4+h][8*T][64][32] SW64)
  int k8tT = 0; bool k8tOn = false, kv8p = false, qPk = false;
  bool blk32kOn = false, blk32kOnly = false;
  const float* i8D = nullptr;      // (#727, PROD_MODE 3: product value = code x i8D of its channel)
  bool q8_16 = false;              // (#1122 BIO-RAT Q8E4: store pre-scaled 16a2 Q in E4M3, decoded to FP16 in flash90)
  uint8_t kvrnd8 = 0;              // (#1163: 8a2 QKV8 analytic scaled truncation: 0=off, 1=q1k2v0, 2=q1k2v1, 3=q1k1v1)
  unsigned* pvOvf = nullptr;
  // (#1223b Stage 2: fused XOR4/XOR8 4:1 K/V store for regular interior tiles)
  const int* tkTileSlot = nullptr;
  uint8_t* tkKvDst = nullptr;
  int tkTilesM = 0, tkRg4 = 0, tkG = 0;
  CUtensorMap mtkK;
#if LF_FL_SP_SEER != 0
  half* seerQ = nullptr;
  void* seerK = nullptr;
  int seerT = 0;
#endif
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
__device__ __forceinline__ void tgFenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void tgFenceR2(uint32_t (&a)[2]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]) :: "memory");
}
// ---- #692 QKV8 (s8.s8 32-row scale) WGMMA & fast FMA+MAGIC+PRMT int8 packer ----
__device__ __forceinline__ void tgFenceS64(int32_t (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void tgFenceS4(int32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
__device__ __forceinline__ uint32_t tgPackS8x4(float a, float b, float c, float d, float rS, float mS) {
  constexpr float MAGIC = 12582912.f;
  const uint32_t u0 = __float_as_uint(fmaf(a, rS, mS) + MAGIC);
  const uint32_t u1 = __float_as_uint(fmaf(b, rS, mS) + MAGIC);
  const uint32_t u2 = __float_as_uint(fmaf(c, rS, mS) + MAGIC);
  const uint32_t u3 = __float_as_uint(fmaf(d, rS, mS) + MAGIC);
  return __byte_perm(__byte_perm(u0, u1, 0x0040u), __byte_perm(u2, u3, 0x0040u), 0x5410u);
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaS8_128(int32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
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
}
__device__ __forceinline__ void tgChainS8_128(int32_t (&acc)[64], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaS8_128<0, 0>(acc, a8[0], lo, hi);  tgMmaS8_128<32, 1>(acc, a8[1], lo, hi);
  tgMmaS8_128<64, 1>(acc, a8[2], lo, hi); tgMmaS8_128<96, 1>(acc, a8[3], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaS8_8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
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
}
__device__ __forceinline__ void tgChainS8_8(int32_t (&acc)[4], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaS8_8<0, 0>(acc, a8[0], lo, hi);  tgMmaS8_8<32, 1>(acc, a8[1], lo, hi);
  tgMmaS8_8<64, 1>(acc, a8[2], lo, hi); tgMmaS8_8<96, 1>(acc, a8[3], lo, hi);
}
__device__ __forceinline__ void tgFenceS32(int32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaS8_64(int32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void tgChainS8_64(int32_t (&acc)[32], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaS8_64<0, 0>(acc, a8[0], lo, hi);  tgMmaS8_64<32, 1>(acc, a8[1], lo, hi);
  tgMmaS8_64<64, 1>(acc, a8[2], lo, hi); tgMmaS8_64<96, 1>(acc, a8[3], lo, hi);
}
#endif

template <bool K8, bool Q8, int LM = 0, bool E8 = false, bool NE = false, int SP = 0, bool KVRND = false, bool HACC = false, int RW = 2, int PROD_MODE = 0, bool QPK16 = false>   // LM 0: two-pass LNs, 1: one-pass, 2: one-pass with the scale and offset folded (foldLn)
// (NE, ASTRA via ChatGPT: no edge tiles in this launch (p.edgeTiles == 0) - every edge branch compiled out, same arithmetic)
__global__ void __launch_bounds__(RW * 128, 1) toutGin90K(const __grid_constant__ ParamsTG p) {
#if LF_GIN90
  if constexpr (HACC) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static_assert(LM == 3, "toutGin90K HACC requires LM == 3");
    static_assert(RW == 2 || (RW == 3 && E8), "toutGin90K HACC supports RW == 2, or RW == 3 with E8");
    constexpr bool SPK = (SP == 1 || SP == 2);
    constexpr bool QKV8 = (SP == 2 || SP == 3);
    constexpr bool E8C = E8 && (RW == 3);
    using namespace tr90;
    using LY = LayTG_<RW, E8C, QKV8>;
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
    float* sQkvSc  = reinterpret_cast<float*>(sGbH + 64);
    const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
    if (tid < 64) {
      sObH[tid] = packH(p.bc[2 * tid], p.bc[2 * tid + 1]);
      sGbH[tid] = packH(0.5f * p.bi[2 * tid], 0.5f * p.bi[2 * tid + 1]);
      if constexpr (QKV8) { if (tid < 16) sQkvSc[tid] = p.g_gin[tid]; }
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
      if constexpr (QKV8) {
        // #692 int8 W_qkv (3 x 16 KB) + W_b (1 KB) = 50,176 B
        barExpect(wBarQ, 50176);
        tma3(su(sWqkv),          &p.mwqkv, wBarQ, 0,   0);
        tma3(su(sWqkv) + 16384u, &p.mwqkv, wBarQ, 0, 128);
        tma3(su(sWqkv) + 32768u, &p.mwqkv, wBarQ, 0, 256);
        tma3(su(sWqkv) + 49152u, &p.mwb,   wBarQ, 0,   0);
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
      barExpect(fullProd + wg, PROD_MODE >= 2 ? 8192 : 16384);
      if constexpr (PROD_MODE < 2) {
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
    // (#727: an int8 product with a scale a channel; [64] words of f16 pairs behind the table, read behind PDL_WAIT)
    [[maybe_unused]] uint32_t* sSd = reinterpret_cast<uint32_t*>(smem + LY::SMEM);
    if constexpr (PROD_MODE == 3) {
      static_assert(LY::SMEM % 4 == 0 && LY::SMEM + 256 <= 232448, "toutGin90 int8 product shared memory");
      if (tid < 64) sSd[tid] = packH(p.i8D[2 * tid], p.i8D[2 * tid + 1]);
      __syncthreads();
    }
    const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
    const uint64_t dwq = desc(su(sWqkv)), dwk = desc(su(sWqkv) + (QKV8 ? 16384u : 32768u)), dwv = desc(su(sWqkv) + (QKV8 ? 32768u : 67584u));
    const uint64_t dwb = desc(su(sWqkv) + 49152u);
    const uint32_t dhi = (uint32_t)(dwq >> 32);
    const uint32_t wolo = (uint32_t)dwo, wglo = (uint32_t)dwg;
    const uint32_t wqlo = (uint32_t)dwq, wklo = (uint32_t)dwk, wvlo = (uint32_t)dwv, wblo = (uint32_t)dwb;
    const uint32_t rl = 16 * wiw + g;
    const uint32_t e8kgH = E8 ? packH(zs::lo(p.e8kg), zs::lo(p.e8kg)) : 0x38003800u;
    const uint32_t e8ioH = E8 ? packH(p.e8io, p.e8io) : 0x3c003c00u;
    const bool pf = (SPK || p.pf != 0);
    auto PK = [](float x, float y) -> uint32_t { if constexpr (E8) return e8x2t(x, y); else return packH(x, y); };
    uint32_t amaxB = 0u;
    const float epsScaled = (PROD_MODE >= 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;
    uint32_t fa[(PROD_MODE >= 2 && E8) ? 1 : KS][4];
    uint32_t raw8[PROD_MODE >= 2 ? 4 : 1][4];
    auto loadFa = [&](bool edge) {
      if constexpr (PROD_MODE >= 2) {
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

      uint32_t ax[KS][4];
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
      uint32_t mnA = 0u, mxA_b = 0u, mnB = 0u, mxB_b = 0u;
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
          const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
          const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
          af[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(af[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
          af[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(af[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
          af[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(af[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
          af[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(af[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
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
        if constexpr (PROD_MODE >= 2 && E8) {
          if constexpr (PROD_MODE == 3) lnProdI8ToFa8(fa8, raw8, epsScaled, g, q, sSd);
          else lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
        } else if constexpr (PROD_MODE == 2 && !E8) {
          lnProdE8ToFa16<KVRND && !E8 && AF3_LNTRIM16_KV>(fa, raw8, epsScaled, g, q);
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
            fa[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rAP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArAP)), fmaf(bfhi(fa[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rAP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArAP))));
            fa[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rBP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrBP)), fmaf(bfhi(fa[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rBP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrBP))));
            fa[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rAP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArAP)), fmaf(bfhi(fa[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rAP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArAP))));
            fa[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rBP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrBP)), fmaf(bfhi(fa[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rBP), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrBP))));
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
          if constexpr (PROD_MODE < 2) e8Frag(fa8, fa);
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
        // 4) Residual into sP via ldmatrix/stmatrix.x4 AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
        const uint32_t spRow = (uint32_t)(16 * wiw + (lane & 15));
        const uint32_t spRsw = spRow & 7u, spHi = (uint32_t)(lane >> 4), spRb = st + 16384u + spRow * 128u;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int nb0 = 2 * ks, nb1 = nb0 + 1;
          const uint32_t spAddr = spRb + (uint32_t)(ks >> 2) * 8192u + (((uint32_t)(2 * (ks & 3) + spHi) ^ spRsw) << 4);
          uint32_t x0a, x0b, x1a, x1b;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(x0a), "=r"(x0b), "=r"(x1a), "=r"(x1b) : "r"(spAddr) : "memory");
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
          uint32_t b0 = zs::fromH2(d0), b1 = zs::fromH2(d1), b2 = zs::fromH2(d2), b3 = zs::fromH2(d3);
          uint32_t n0, n1, n2, n3;
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(n0) : "r"(b0), "r"(x0a));
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(n1) : "r"(b1), "r"(x0b));
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(n2) : "r"(b2), "r"(x1a));
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(n3) : "r"(b3), "r"(x1b));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(spAddr), "r"(n0), "r"(n1), "r"(n2), "r"(n3) : "memory");
          ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
          if constexpr (QKV8) {
            if (ks == 0) {
              asm("min." ZS_X2 " %0, %1, %2;\n" : "=r"(mnA)   : "r"(n0), "r"(n2));
              asm("max." ZS_X2 " %0, %1, %2;\n" : "=r"(mxA_b) : "r"(n0), "r"(n2));
              asm("min." ZS_X2 " %0, %1, %2;\n" : "=r"(mnB)   : "r"(n1), "r"(n3));
              asm("max." ZS_X2 " %0, %1, %2;\n" : "=r"(mxB_b) : "r"(n1), "r"(n3));
            } else {
              asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnA)   : "r"(n0));
              asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnA)   : "r"(n2));
              asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxA_b) : "r"(n0));
              asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxA_b) : "r"(n2));
              asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnB)   : "r"(n1));
              asm("min." ZS_X2 " %0, %0, %1;\n" : "+r"(mnB)   : "r"(n3));
              asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxB_b) : "r"(n1));
              asm("max." ZS_X2 " %0, %0, %1;\n" : "+r"(mxB_b) : "r"(n3));
            }
          }
          const float a0 = zs::lo(n0), a1 = zs::hi(n0), a2 = zs::lo(n2), a3 = zs::hi(n2);
          const float bv0 = zs::lo(n1), bv1 = zs::hi(n1), bv2 = zs::lo(n3), bv3 = zs::hi(n3);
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
      // 5) In-register zero-sum folded LN_gin(pair_new) -> ax[KS][4] f16
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
      if constexpr (QKV8) {
        // #692 s8.s8 32-row scale path: monotonic min/max gives exact per-row absmax with 0 extra FMA pass!
        float xMinA = fminf(zs::lo(mnA), zs::hi(mnA)), xMaxA = fmaxf(zs::lo(mxA_b), zs::hi(mxA_b));
        float xMinB = fminf(zs::lo(mnB), zs::hi(mnB)), xMaxB = fmaxf(zs::lo(mxB_b), zs::hi(mxB_b));
        xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 1)); xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 2));
        xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 1)); xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 2));
        xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 1)); xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 2));
        xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 1)); xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 2));
        // (Alex Naka / ChatGPT / Gemini: guard equal-extrema constant BF16 rows so 0.25 -> +127 without +128 -> -128 wrap)
        const bool eqA = (xMinA == xMaxA), eqB = (xMinB == xMaxB);
        const float mxA = eqA ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxA, rA, mArA)), fabsf(fmaf(xMinA, rA, mArA))), 1e-6f);
        const float mxB = eqB ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxB, rB, mBrB)), fabsf(fmaf(xMinB, rB, mBrB))), 1e-6f);
        const float scA = 127.f / mxA, scB = 127.f / mxB;
        const float invA = mxA * (1.f / 127.f), invB = mxB * (1.f / 127.f);
        if (p.kvrnd8 && q == 0 && p.pvOvf) {
          const bool liveA = isEdge ? (i + (rl >> 4) < p.L && j0 + (rl & 15) < p.L) : (j0 + rl < p.L);
          const bool liveB = isEdge ? (i + ((rl + 8) >> 4) < p.L && j0 + ((rl + 8) & 15) < p.L) : (j0 + rl + 8 < p.L);
          if ((liveA && (!isfinite(sa) || !isfinite(va) || !isfinite(invA))) ||
              (liveB && (!isfinite(sb) || !isfinite(vb) || !isfinite(invB))))
            atomicExch(p.pvOvf, 1u);
        }
        const float rAs = eqA ? 0.f : (rA * scA), mAs = eqA ? 127.f : (mArA * scA);
        const float rBs = eqB ? 0.f : (rB * scB), mBs = eqB ? 127.f : (mBrB * scB);
        uint32_t ax8[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ax8[j][0] = tgPackS8x4(zs::lo(ax[2 * j][0]),     zs::hi(ax[2 * j][0]),     zs::lo(ax[2 * j][2]),     zs::hi(ax[2 * j][2]),     rAs, mAs);
          ax8[j][1] = tgPackS8x4(zs::lo(ax[2 * j][1]),     zs::hi(ax[2 * j][1]),     zs::lo(ax[2 * j][3]),     zs::hi(ax[2 * j][3]),     rBs, mBs);
          ax8[j][2] = tgPackS8x4(zs::lo(ax[2 * j + 1][0]), zs::hi(ax[2 * j + 1][0]), zs::lo(ax[2 * j + 1][2]), zs::hi(ax[2 * j + 1][2]), rAs, mAs);
          ax8[j][3] = tgPackS8x4(zs::lo(ax[2 * j + 1][1]), zs::hi(ax[2 * j + 1][1]), zs::lo(ax[2 * j + 1][3]), zs::hi(ax[2 * j + 1][3]), rBs, mBs);
          fenceR4(ax8[j]);
        }
        auto epiS8 = [&](auto blkTag, int32_t (&acc)[64], bool needWaitRead) {
          constexpr int blk = decltype(blkTag)::value;
          tgFenceS64(acc);
          uint8_t* Ys = (blk == 1) ? (sY + 8192) : sY;
          if (needWaitRead) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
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
            const bool k8t = (blk == 1) && sV8t && sK8tOn && !isEdge, skipOld = k8t && sV8only;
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
#if LF_FL_SP_SEER != 0
            if constexpr (blk == 0) {
              if (p.seerQ && !isEdge) seer::emitQ8(Ys, p.seerQ, i, j0, p.L, p.seerT, tid & 127, pkQ);
            }
#endif
            if (k8t) {
              if (!skipOld) {
                barSync(1 + wg);
                if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                barSync(1 + wg);
              }
              const int tkSlot = (sKv8p && p.tkTileSlot) ? p.tkTileSlot[j0 / 64] : -1000000;
              if (tkSlot >= 0 && p.tkG == 8) {
                const uint32_t sw8 = (uint32_t)(tkSlot & 1) << 4;
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                  const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                  const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0 = (float)acc[4 * nb + 2] * sB, b1 = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                  b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8); b0 += __shfl_xor_sync(~0u, b0, 16);
                  b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8); b1 += __shfl_xor_sync(~0u, b1, 16);
                  if ((lane & 28) == 0) {
                    uint16_t e0, e1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0 * 0.125f), "f"(b1 * 0.125f));
                    e0 &= krMask; e1 &= krMask;
                    const uint32_t baseH = (uint32_t)(nb >> 2) * 256u + ((((uint32_t)(nb & 3) << 3) + 2u * q) ^ sw8);
                    *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)wiw * 32u)       = e0;
                    *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)(4 + wiw) * 32u) = e1;
                  }
                }
                barSync(1 + wg);
                {
                  const int tw = tid & 127, hh = tw >> 5, sub = tw & 31;
                  const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                  const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 3), r = i & 3, kChunk = (tkSlot >> 1) & 3;
                  const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                      + (size_t)r * 2048u + (size_t)kChunk * 512u
                                      + (size_t)(sub >= 16 ? 256 : 0) + (size_t)(tkSlot & 1) * 128u + (size_t)(sub & 15) * 8u;
                  *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
                }
                barSync(1 + wg);
              } else if (tkSlot >= 0) {
                const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
                const uint32_t swLo = (((uint32_t)kLo >> 2) & 1u) << 4;
                const uint32_t swHi = (((uint32_t)kHi >> 2) & 1u) << 4;
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                  const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                  const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0 = (float)acc[4 * nb + 2] * sB, b1 = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                  b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8);
                  b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8);
                  if ((lane & 12) == 0) {
                    uint16_t e0, e1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0 * 0.25f), "f"(b1 * 0.25f));
                    e0 &= krMask; e1 &= krMask;
                    const uint32_t baseH = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 3) + 2u * q;
                    *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kLo * 32u + (baseH ^ swLo)) = e0;
                    *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kHi * 32u + (baseH ^ swHi)) = e1;
                  }
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                barSync(1 + wg);
                if (issuer) {
                  const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 2), r = i & 3;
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
                barSync(1 + wg);
                if (issuer) {
                  if (sKv8p) {
                    const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (j0 / 64);
                    const int z = (i >> 2) * p.k8tT + tOut, r = i & 3;
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                  } else {
                    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                                 :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((j0) / 64) + ((i) & 3)), "r"((i) & ~3) : "memory");
                  }
                  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
#if LF_FL_SP_SEER != 0
                if constexpr (blk == 1) {
                  if (p.seerK && !isEdge) seer::emitK8(Ys, p.seerK, i, j0, p.L, p.seerT, tid & 127);
                }
#endif
              }
            }
          } else {
            // blk == 2 (V): V8ONLY uses 1-PRMT 0x5140 + stmatrix.x4.trans; fallback f16 V for non-v8only (e.g. L=200)
            if (sV8t && !isEdge && sV8only) {
              const uint8_t kr = p.kvrnd8;
              const float vSc = 0.0625f * ((kr == 0u) ? 1.f : (kr == 1u || kr == 5u ? 1.33f : 1.14f));
              const uint32_t vMask = (kr == 0u) ? 0xffffffffu : (kr == 1u || kr == 5u ? 0xf8f8f8f8u : 0xfcfcfcfcu);
              const uint32_t ysA = su(Ys);
              const int tkSlot = (sKv8p && p.tkTileSlot) ? p.tkTileSlot[j0 / 64] : -1000000;
              if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                  const float sA = invA * (sQkvSc[8 + grp] * vSc);
                  const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                  for (int ii = 0; ii < 4; ++ii) {
                    const int nb = 4 * grp + ii;
                    float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                    float b0 = (float)acc[4 * nb + 2] * sB, b1 = (float)acc[4 * nb + 3] * sB;
                    a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                    a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                    b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8); b0 += __shfl_xor_sync(~0u, b0, 16);
                    b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8); b1 += __shfl_xor_sync(~0u, b1, 16);
                    if ((lane & 28) == 0) {
                      uint16_t eA, eB;
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0 * 0.125f), "f"(b1 * 0.125f));
                      const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                      const int d0 = (ii << 3) + (q << 1);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 8 + 2 * wiw)     = (uint16_t)(pair & 0xffffu);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 8 + 2 * wiw) = (uint16_t)(pair >> 16);
                    }
                  }
                }
                barSync(1 + wg);
                {
                  const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                  const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                  const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 3), r = i & 3, kChunk = (tkSlot >> 1) & 3;
                  const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                      + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                      + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4) + (size_t)(tkSlot & 1) * 8u;
                  *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
                }
                barSync(1 + wg);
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
                    float b0 = (float)acc[4 * nb + 2] * sB, b1 = (float)acc[4 * nb + 3] * sB;
                    a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                    a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                    b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8);
                    b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8);
                    if ((lane & 12) == 0) {
                      uint16_t eA, eB;
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0 * 0.25f), "f"(b1 * 0.25f));
                      const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                      const int d0 = (ii << 3) + (q << 1);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 16 + 2 * kLo)     = (uint16_t)(pair & 0xffffu);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 16 + 2 * kLo) = (uint16_t)(pair >> 16);
                    }
                  }
                }
                barSync(1 + wg);
                {
                  const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                  const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
                  const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 2), r = i & 3, kChunk = tkSlot & 3;
                  const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                      + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                      + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4);
                  *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
                }
                barSync(1 + wg);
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
                barSync(1 + wg);
                if (issuer) {
                  if (sKv8p) {
                    const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (j0 / 64);
                    const int z = (i >> 2) * p.k8tT + tOut, r = i & 3;
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
                  } else {
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
                  }
                  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
              }
            } else {
              const float vMult = p.vs;
              const float sA0 = invA * (sQkvSc[8] * vMult),  sB0 = invB * (sQkvSc[8] * vMult);
              const float sA1 = invA * (sQkvSc[9] * vMult),  sB1 = invB * (sQkvSc[9] * vMult);
              const float sA2 = invA * (sQkvSc[10] * vMult), sB2 = invB * (sQkvSc[10] * vMult);
              const float sA3 = invA * (sQkvSc[11] * vMult), sB3 = invB * (sQkvSc[11] * vMult);
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
                *reinterpret_cast<uint32_t*>(Ys + off + rl * 128)       = packH((float)acc[4 * nb] * sA,     (float)acc[4 * nb + 1] * sA);
                *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = packH((float)acc[4 * nb + 2] * sB, (float)acc[4 * nb + 3] * sB);
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + wg);
              if (issuer) {
                if (isEdge) {
#pragma unroll
                  for (int w = 0; w < 4; ++w) {
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.moE), "r"(su(Ys) + w * 2048u), "r"(256), "r"(j0), "r"(i + w) : "memory");
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.moE), "r"(su(Ys) + 8192u + w * 2048u), "r"(320), "r"(j0), "r"(i + w) : "memory");
                  }
                } else {
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo), "r"(su(Ys)), "r"(256), "r"(j0), "r"(i) : "memory");
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(320), "r"(j0), "r"(i) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            }
          }
        };
        int32_t abS[4];
        if (k == 0) barWait(wBarQ, 0);
        if constexpr (RW == 3 && SPK && NE && PROD_MODE >= 2) {
          // 3WG (168r cap) N=64 half-tile ping-pong (accA[32]+accB[32] == same 64 acc regs, 0 SMEM change!):
          // 100% bit-exact: overlaps all 6 Q/K/V epilogue halves + TMA stores with WGMMA,
          // fires early issueP(k+1) inside Q0+Q1 shadow, uses wait_group.read 1 for V (never waits on K store),
          // and skips the dead !skipOld barrier on K.
          auto epiS8Half = [&](auto blkTag, auto halfTag, int32_t (&acc)[32]) {
            constexpr int blk = decltype(blkTag)::value;
            constexpr int HALF = decltype(halfTag)::value;
            tgFenceS32(acc);
            uint8_t* Ys = (blk == 1) ? (sY + 8192) : sY;
            if constexpr (blk == 0) {
              const uint8_t kr = p.kvrnd8;
              const float krSc = (kr == 0u) ? 1.f : ((kr == 4u || kr == 5u) ? 1.045f : 1.14f);
              const uint16_t krMask = (kr == 0u) ? (uint16_t)0xffffu : ((kr == 4u || kr == 5u) ? (uint16_t)0xfefeu : (uint16_t)0xfcfcu);
              const float mSc = p.q8s * krSc;
              const float sA0 = invA * (sQkvSc[2 * HALF + 0] * mSc), sB0 = invB * (sQkvSc[2 * HALF + 0] * mSc);
              const float sA1 = invA * (sQkvSc[2 * HALF + 1] * mSc), sB1 = invB * (sQkvSc[2 * HALF + 1] * mSc);
              const uint32_t sw = (uint32_t)(rl & 7);
              const bool pkQ = p.qPk;
              const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                const int nb = 8 * HALF + j;
                const float sA = (j < 4) ? sA0 : sA1;
                const float sB = (j < 4) ? sB0 : sB1;
                const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                         : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
                uint16_t e0, e1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * j] * sA),     "f"((float)acc[4 * j + 1] * sA));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * j + 2] * sB), "f"((float)acc[4 * j + 3] * sB));
                e0 &= krMask; e1 &= krMask;
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
              }
              if constexpr (HALF == 1) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                barSync(1 + wg);
                if (issuer) {
                  if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                                        :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
                  else asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                    :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i) : "memory");
                  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
              }
            } else if constexpr (blk == 1) {
              // SPK && NE => k8t=true, skipOld=true, sKv8p=true at compile time (zero wasted barrier!)
              const uint8_t kr = p.kvrnd8;
              const float krSc = (kr == 0u || kr == 6u) ? 1.f : (kr == 3u ? 1.14f : 1.045f);
              const uint16_t krMask = (kr == 0u || kr == 6u) ? (uint16_t)0xffffu : (kr == 3u ? (uint16_t)0xfcfcu : (uint16_t)0xfefeu);
              const float mSc = 4.f * krSc;
              const float sA0 = invA * (sQkvSc[4 + 2 * HALF + 0] * mSc), sB0 = invB * (sQkvSc[4 + 2 * HALF + 0] * mSc);
              const float sA1 = invA * (sQkvSc[4 + 2 * HALF + 1] * mSc), sB1 = invB * (sQkvSc[4 + 2 * HALF + 1] * mSc);
              const int tkSlot = p.tkTileSlot ? p.tkTileSlot[j0 / 64] : -1000000;
              if (tkSlot >= 0 && p.tkG == 8) {
                const uint32_t sw8 = (uint32_t)(tkSlot & 1) << 4;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int nb = 8 * HALF + j;
                  const float sA = (j < 4) ? sA0 : sA1;
                  const float sB = (j < 4) ? sB0 : sB1;
                  float a0 = (float)acc[4 * j] * sA,     a1 = (float)acc[4 * j + 1] * sA;
                  float b0 = (float)acc[4 * j + 2] * sB, b1 = (float)acc[4 * j + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                  b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8); b0 += __shfl_xor_sync(~0u, b0, 16);
                  b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8); b1 += __shfl_xor_sync(~0u, b1, 16);
                  if ((lane & 28) == 0) {
                    uint16_t e0, e1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0 * 0.125f), "f"(b1 * 0.125f));
                    e0 &= krMask; e1 &= krMask;
                    const uint32_t baseH = (uint32_t)(nb >> 2) * 256u + ((((uint32_t)(nb & 3) << 3) + 2u * q) ^ sw8);
                    *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)wiw * 32u)       = e0;
                    *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)(4 + wiw) * 32u) = e1;
                  }
                }
                if constexpr (HALF == 1) {
                  barSync(1 + wg);
                  {
                    const int tw = tid & 127, hh = tw >> 5, sub = tw & 31;
                    const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                    const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 3), r = i & 3, kChunk = (tkSlot >> 1) & 3;
                    const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                        + (size_t)r * 2048u + (size_t)kChunk * 512u
                                        + (size_t)(sub >= 16 ? 256 : 0) + (size_t)(tkSlot & 1) * 128u + (size_t)(sub & 15) * 8u;
                    *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
                  }
                  barSync(1 + wg);
                }
              } else if (tkSlot >= 0) {
                const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
                const uint32_t swLo = (((uint32_t)kLo >> 2) & 1u) << 4;
                const uint32_t swHi = (((uint32_t)kHi >> 2) & 1u) << 4;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int nb = 8 * HALF + j;
                  const float sA = (j < 4) ? sA0 : sA1;
                  const float sB = (j < 4) ? sB0 : sB1;
                  float a0 = (float)acc[4 * j] * sA,     a1 = (float)acc[4 * j + 1] * sA;
                  float b0 = (float)acc[4 * j + 2] * sB, b1 = (float)acc[4 * j + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                  b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8);
                  b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8);
                  if ((lane & 12) == 0) {
                    uint16_t e0, e1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0 * 0.25f), "f"(b1 * 0.25f));
                    e0 &= krMask; e1 &= krMask;
                    const uint32_t baseH = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 3) + 2u * q;
                    *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kLo * 32u + (baseH ^ swLo)) = e0;
                    *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kHi * 32u + (baseH ^ swHi)) = e1;
                  }
                }
                if constexpr (HALF == 1) {
                  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                  barSync(1 + wg);
                  if (issuer) {
                    const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 2), r = i & 3;
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r + (tkSlot & 3)), "r"(0) : "memory");
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                  }
                }
              } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int nb = 8 * HALF + j;
                  const float sA = (j < 4) ? sA0 : sA1;
                  const float sB = (j < 4) ? sB0 : sB1;
                  const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                  uint16_t e0, e1;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * j] * sA),     "f"((float)acc[4 * j + 1] * sA));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * j + 2] * sB), "f"((float)acc[4 * j + 3] * sB));
                  e0 &= krMask; e1 &= krMask;
                  *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                  *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
                }
                if constexpr (HALF == 1) {
                  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                  barSync(1 + wg);
                  if (issuer) {
                    const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (j0 / 64);
                    const int z = (i >> 2) * p.k8tT + tOut, r = i & 3;
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                  }
                }
              }
            } else {
              // blk == 2 (V): wait_group.read 1 drains Q while K stays in flight on sY+8192 (wait 0 when G=8 K8 had no TMA!)
              const int tkSlot = p.tkTileSlot ? p.tkTileSlot[j0 / 64] : -1000000;
              if constexpr (HALF == 0) {
                if (issuer) {
                  if (tkSlot >= 0 && p.tkG == 8) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                  else                           asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                }
                barSync(1 + wg);
              }
              const uint8_t kr = p.kvrnd8;
              const float vSc = 0.0625f * ((kr == 0u) ? 1.f : ((kr == 1u || kr == 5u) ? 1.33f : 1.14f));
              const uint32_t vMask = (kr == 0u) ? 0xffffffffu : ((kr == 1u || kr == 5u) ? 0xf8f8f8f8u : 0xfcfcfcfcu);
              const uint32_t ysA = su(Ys);
              if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
                  const int grp = 2 * HALF + g2;
                  const float sA = invA * (sQkvSc[8 + grp] * vSc);
                  const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                  for (int ii = 0; ii < 4; ++ii) {
                    const int j = 4 * g2 + ii;
                    float a0 = (float)acc[4 * j] * sA,     a1 = (float)acc[4 * j + 1] * sA;
                    float b0 = (float)acc[4 * j + 2] * sB, b1 = (float)acc[4 * j + 3] * sB;
                    a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                    a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                    b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8); b0 += __shfl_xor_sync(~0u, b0, 16);
                    b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8); b1 += __shfl_xor_sync(~0u, b1, 16);
                    if ((lane & 28) == 0) {
                      uint16_t eA, eB;
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0 * 0.125f), "f"(b1 * 0.125f));
                      const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                      const int d0 = (ii << 3) + (q << 1);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 8 + 2 * wiw)     = (uint16_t)(pair & 0xffffu);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 8 + 2 * wiw) = (uint16_t)(pair >> 16);
                    }
                  }
                }
                if constexpr (HALF == 1) {
                  barSync(1 + wg);
                  {
                    const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                    const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                    const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 3), r = i & 3, kChunk = (tkSlot >> 1) & 3;
                    const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                        + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                        + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4) + (size_t)(tkSlot & 1) * 8u;
                    *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
                  }
                  barSync(1 + wg);
                }
              } else if (tkSlot >= 0) {
                const int kLo = 2 * wiw + (lane >> 4);
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
                  const int grp = 2 * HALF + g2;
                  const float sA = invA * (sQkvSc[8 + grp] * vSc);
                  const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                  for (int ii = 0; ii < 4; ++ii) {
                    const int j = 4 * g2 + ii;
                    float a0 = (float)acc[4 * j] * sA,     a1 = (float)acc[4 * j + 1] * sA;
                    float b0 = (float)acc[4 * j + 2] * sB, b1 = (float)acc[4 * j + 3] * sB;
                    a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                    a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                    b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8);
                    b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8);
                    if ((lane & 12) == 0) {
                      uint16_t eA, eB;
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0 * 0.25f), "f"(b1 * 0.25f));
                      const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                      const int d0 = (ii << 3) + (q << 1);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 16 + 2 * kLo)     = (uint16_t)(pair & 0xffffu);
                      *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 16 + 2 * kLo) = (uint16_t)(pair >> 16);
                    }
                  }
                }
                if constexpr (HALF == 1) {
                  barSync(1 + wg);
                  {
                    const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                    const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
                    const int z = (i >> 2) * p.tkTilesM + (tkSlot >> 2), r = i & 3, kChunk = tkSlot & 3;
                    const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                        + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                        + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4);
                    *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
                  }
                  barSync(1 + wg);
                }
              } else {
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
                  const int grp = 2 * HALF + g2;
                  const float sA = invA * (sQkvSc[8 + grp] * vSc);
                  const float sB = invB * (sQkvSc[8 + grp] * vSc);
                  uint32_t rg[4];
#pragma unroll
                  for (int ii = 0; ii < 4; ++ii) {
                    const int j = 4 * g2 + ii;
                    uint16_t eA, eB;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"((float)acc[4 * j] * sA),     "f"((float)acc[4 * j + 1] * sA));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"((float)acc[4 * j + 2] * sB), "f"((float)acc[4 * j + 3] * sB));
                    rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                  }
                  const uint32_t c = (uint32_t)(32 * grp + lane);
                  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                               :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
                }
                if constexpr (HALF == 1) {
                  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                  barSync(1 + wg);
                  if (issuer) {
                    const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (j0 / 64);
                    const int z = (i >> 2) * p.k8tT + tOut, r = i & 3;
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                 :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                  }
                }
              }
            }
          };
          int32_t accA[32], accB[32];
          wgFence();
          tgChainS8_64(accA, ax8, wqlo, dhi);        wgCommit();
          tgChainS8_64(accB, ax8, wqlo + 512u, dhi); wgCommit();
          // Overlap loadFa(k+1) AND early issueP(k+1) behind Q0+Q1 WGMMAs!
          if (k + 1 < nIter) {
            if (pf) {
              barWait(fullProd + wg, (k + 1) & 1);
              loadFa(false);
#pragma unroll
              for (int j = 0; j < 4; ++j) fenceR4(raw8[j]);
            }
            if (issuer) {
              asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              issueP(k + 1);
            }
            if (pf) barSync(1 + wg);
          }
          wgWait1();
          epiS8Half(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, accA);
          wgFence();
          tgChainS8_64(accA, ax8, wklo, dhi);        wgCommit();
          wgWait1();
          epiS8Half(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, accB);
          wgFence();
          tgChainS8_64(accB, ax8, wklo + 512u, dhi); wgCommit();
          wgWait1();
          epiS8Half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, accA);
          wgFence();
          tgChainS8_64(accA, ax8, wvlo, dhi);        wgCommit();
          wgWait1();
          epiS8Half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, accB);
          wgFence();
          tgChainS8_64(accB, ax8, wvlo + 512u, dhi); wgCommit();
          tgChainS8_8(abS, ax8, wblo, dhi);          wgCommit();
          asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
          epiS8Half(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}, accA);
          wgWait1();
          epiS8Half(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, accB);
          wgWait0();
        } else if constexpr (RW == 3) {
          // 3WG (168r cap): single int32 acc[64] -> ~112 regs, 0 spills!
          int32_t accA[64];
          wgFence();
          tgChainS8_128(accA, ax8, wqlo, dhi); wgCommit();
          if (pf && k + 1 < nIter) {
            barWait(fullProd + wg, (k + 1) & 1);
            loadFa(!NE && tileOf(k + 1) >= p.bodyTiles);
            if constexpr (PROD_MODE >= 2) {
#pragma unroll
              for (int j = 0; j < 4; ++j) fenceR4(raw8[j]);
            } else {
#pragma unroll
              for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
            }
            barSync(1 + wg);
          }
          wgWait0();
          epiS8(std::integral_constant<int, 0>{}, accA, false);
          if (issuer && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
          wgFence();
          tgChainS8_128(accA, ax8, wklo, dhi); wgCommit();
          wgWait0();
          epiS8(std::integral_constant<int, 1>{}, accA, false);
          wgFence();
          tgChainS8_128(accA, ax8, wvlo, dhi); wgCommit();
          tgChainS8_8(abS, ax8, wblo, dhi); wgCommit();
          wgWait1();
          epiS8(std::integral_constant<int, 2>{}, accA, true);
          wgWait0();
        } else {
          // 2WG (255r cap): ping-pong accA[64], accB[64] with wgWait1() overlap!
          int32_t accA[64], accB[64];
          wgFence();
          tgChainS8_128(accA, ax8, wqlo, dhi); wgCommit();
          tgChainS8_128(accB, ax8, wklo, dhi); wgCommit();
          if (pf && k + 1 < nIter) {
            barWait(fullProd + wg, (k + 1) & 1);
            loadFa(!NE && tileOf(k + 1) >= p.bodyTiles);
            if constexpr (PROD_MODE >= 2) {
#pragma unroll
              for (int j = 0; j < 4; ++j) fenceR4(raw8[j]);
            } else {
#pragma unroll
              for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
            }
            barSync(1 + wg);
          }
          wgWait1();
          epiS8(std::integral_constant<int, 0>{}, accA, false);
          if (issuer && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
          wgFence();
          tgChainS8_128(accA, ax8, wvlo, dhi); wgCommit();
          wgWait1();
          epiS8(std::integral_constant<int, 1>{}, accB, false);
          wgFence();
          tgChainS8_8(abS, ax8, wblo, dhi); wgCommit();
          wgWait1();
          epiS8(std::integral_constant<int, 2>{}, accA, true);
          wgWait0();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) fenceR4(ax8[j]);
        tgFenceS4(abS);
        if (q < 2) {
          const float bSc0 = sQkvSc[12 + 2 * q] * LOG2E, bSc1 = sQkvSc[12 + 2 * q + 1] * LOG2E;
          const uint32_t bA = packH((float)abS[0] * (invA * bSc0), (float)abS[1] * (invA * bSc1));
          const uint32_t bB = packH((float)abS[2] * (invB * bSc0), (float)abS[3] * (invB * bSc1));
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
        if (!pf && issuer && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueProd(k + 1);
        }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        ax[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(ax[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        ax[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(ax[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        ax[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(ax[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        ax[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(ax[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        fenceR4(ax[ks]);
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
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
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
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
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
        if constexpr (!K8 && blk == 0) {
          if (p.q8_16) {
            const float q8s16 = (KVRND ? (sQhs * 1.1377f) : sQhs);
            const uint32_t scH = packH(q8s16, q8s16);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = p.qPk && !isEdge;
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
            const bool live0 = isEdge ? (i + (rl >> 4) < p.L && j0 + (rl & 15) < p.L) : (j0 + rl < p.L);
            const bool live1 = isEdge ? (i + ((rl + 8) >> 4) < p.L && j0 + ((rl + 8) & 15) < p.L) : (j0 + rl + 8 < p.L);
            if ((((live0 ? ov0 : 0u) | (live1 ? ov1 : 0u)) & 0x80008000u) && p.pvOvf)
              atomicExch(p.pvOvf, 1u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              if (isEdge) {
#pragma unroll
                for (int w = 0; w < 4; ++w)
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
              } else if (pkQ) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                             :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
              } else {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
#if LF_FL_SP_SEER != 0
            if (p.seerQ && !isEdge) seer::emitQ8(Ys, p.seerQ, i, j0, p.L, p.seerT, tid & 127, pkQ);
#endif
            return;
          }
        }
        // f16 path (16a2 Q/K/V, or 8a2 V without v8only e.g. L=200)
        // (#1170: 1-op scaled truncation for KVRND16: K6 & 0xffc0ffc0 with KSHIFT=21.5 (step 1, a cell centred on K = 0; 7 bits at 21 lost .0025 lDDT at natural 1,400), V8/Q8 & 0xff00ff00 with 1.09039x)
        const float vs = blk == 2 ? (p.vs * ((KVRND && !K8) ? 1.09039f : 1.f)) : 1.f;
        const bool scaleV = (blk == 2 && vs != 1.f);
        const uint32_t vsH = scaleV ? packH(vs, vs) : 0x3c003c00u;
        const bool qh = (!K8 && blk == 0 && sQhs > 0.f);
        const float qhsEff = (KVRND && !K8) ? (sQhs * 1.09039f) : sQhs;
        const uint32_t qhH = qh ? packH(qhsEff, qhsEff) : 0x3c003c00u;
        auto xformW = [&](uint32_t w) -> uint32_t {
          if (scaleV) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(vsH));
          if (qh)     asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(qhH));
          if constexpr (KVRND && !K8 && blk == 1) return w & 0xffc0ffc0u;
          else if constexpr (KVRND && !K8 && blk == 2) return w & 0xff00ff00u;
          else if constexpr (KVRND && !K8 && blk == 0) return w & 0xff00ff00u;
          else return w;
        };
        const bool b32k = !K8 && (blk == 1 || blk == 2) && sB32 && !isEdge;
        const bool skipOld16 = (b32k && sB32o);
        auto stMat64 = [&]() {
          const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
          const uint32_t sSw = (sRow >> 1) & 3u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 64u;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t ch = (uint32_t)(2 * (k & 1)) + sHi;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(sRb + (uint32_t)(k >> 1) * 4096u + ((ch ^ sSw) << 4)),
                            "r"(xformW(accH[4 * k + 0])), "r"(xformW(accH[4 * k + 1])),
                            "r"(xformW(accH[4 * k + 2])), "r"(xformW(accH[4 * k + 3])) : "memory");
          }
        };
        auto stMat128 = [&]() {
          const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
          const uint32_t sSw = sRow & 7u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 128u;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t ch = (uint32_t)(2 * (k & 3)) + sHi;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(sRb + (uint32_t)(k >> 2) * 8192u + ((ch ^ sSw) << 4)),
                            "r"(xformW(accH[4 * k + 0])), "r"(xformW(accH[4 * k + 1])),
                            "r"(xformW(accH[4 * k + 2])), "r"(xformW(accH[4 * k + 3])) : "memory");
          }
        };
        if (!skipOld16) {
          if constexpr (QPK16 && !K8 && blk == 0) {
            if (!isEdge) stMat64(); else stMat128();
          } else {
            stMat128();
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
#if LF_FL_SP_SEER != 0
          if constexpr (!K8 && blk == 0) {
            if (p.seerQ && !isEdge) seer::emitQ16(Ys, p.seerQ, i, j0, p.L, p.seerT, tid & 127, QPK16);
          }
#endif
        }
        if (b32k) {
          if (!skipOld16) {
            barSync(1 + wg);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const int tkSlot = p.tkTileSlot ? p.tkTileSlot[j0 / 64] : -1000000;
          if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vs * fa.x, a1 = vs * fa.y, b0v = vs * fb.x, b1v = vs * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
              if ((lane & 28) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
                uint32_t wLo = packH(a0 * 0.125f, a1 * 0.125f);
                uint32_t wHi = packH(b0v * 0.125f, b1v * 0.125f);
                if constexpr (KVRND && !K8) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = wHi;
              }
            }
            barSync(1 + wg);
            {
              const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
              const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
              const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
              const size_t rgh = (size_t)((i & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
              const size_t sub8 = 8u * tDst + 2u * (size_t)(i & 3) + (size_t)(blk == 2 ? 1 : 0);
              const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
              *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
            }
            barSync(1 + wg);
          } else if (tkSlot >= 0) {
            const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
            const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vs * fa.x, a1 = vs * fa.y, b0v = vs * fb.x, b1v = vs * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
              if ((lane & 12) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
                uint32_t wLo = packH(a0 * 0.25f, a1 * 0.25f);
                uint32_t wHi = packH(b0v * 0.25f, b1v * 0.25f);
                if constexpr (KVRND && !K8) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = wHi;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                              "r"(8 * (tkSlot >> 2) + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          } else {
            stMat64();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((j0) / 64);
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                              "r"(8 * tOut + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
#if LF_FL_SP_SEER != 0
            if constexpr (blk == 1) {
              if (p.seerK) seer::emitK16(Ys, p.seerK, i, j0, p.L, p.seerT, tid & 127);
            }
#endif
          }
        }
      };

      if (k == 0) barWait(wBarQ, 0);
      wgFence();
      tgChainRS128h(accAH, ax, wqlo, dhi); wgCommit();
      tgChainRS136h(accBH, abH, ax, wklo, dhi); wgCommit();
      if (pf && k + 1 < nIter) {
        barWait(fullProd + wg, (k + 1) & 1);
        loadFa(!NE && tileOf(k + 1) >= p.bodyTiles);
        if constexpr (PROD_MODE >= 2) {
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
      tgChainRS128h(accAH, ax, wvlo, dhi); wgCommit();
      wgWait1();
      epiH(std::integral_constant<int, 1>{}, accBH, !(K8 && Q8));
      // Overlap fused bias store behind V WGMMA!
      tgFenceR2(abH);
      if (q < 2) {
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
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
      epiH(std::integral_constant<int, 2>{}, accAH, true);
      if (!pf && issuer && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
      }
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
      sGb[c / 2] = BFG ? zs::pk(0.5f * p.bi[c], 0.5f * p.bi[c + 1]) : packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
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
        const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
        const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
        af[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(af[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        af[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(af[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        af[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(af[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        af[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(zs::lo(af[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(af[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
      }
      } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
        af[ks][0] = packH(fmaf(fmaf(zs::lo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(zs::hi(af[ks][0]), rA, mArA), g0.y, c0.y));
        af[ks][1] = packH(fmaf(fmaf(zs::lo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(zs::hi(af[ks][1]), rB, mBrB), g0.y, c0.y));
        af[ks][2] = packH(fmaf(fmaf(zs::lo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(zs::hi(af[ks][2]), rA, mArA), g1.y, c1.y));
        af[ks][3] = packH(fmaf(fmaf(zs::lo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(zs::hi(af[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
      } else {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (zs::lo(af[ks][0]) + zs::hi(af[ks][0])) + (zs::lo(af[ks][2]) + zs::hi(af[ks][2]));
        sb += (zs::lo(af[ks][1]) + zs::hi(af[ks][1])) + (zs::lo(af[ks][3]) + zs::hi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = zs::lo(af[ks][0]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = zs::lo(af[ks][2]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = zs::lo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = zs::lo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
        af[ks][0] = packH(fmaf((zs::lo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((zs::hi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((zs::lo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((zs::hi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((zs::lo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((zs::hi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((zs::lo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((zs::hi(af[ks][3]) - mB) * rB, g1.y, c1.y));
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
        fa[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(bfhi(fa[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        fa[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(bfhi(fa[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        fa[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(bfhi(fa[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        fa[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(PK(fmaf(bflo(fa[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(bfhi(fa[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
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
        g16[2 * nb] = zs::pk(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = zs::pk(accA[4 * nb + 2], accA[4 * nb + 3]);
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
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(E8 ? p.e8kg : zs::HALF2), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(zs::HALF2));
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
          u0 = zs::pk(fmaf(accA[4 * nb0], io, o0.x), fmaf(accA[4 * nb0 + 1], io, o0.y)); u1 = zs::pk(fmaf(accA[4 * nb0 + 2], io, o0.x), fmaf(accA[4 * nb0 + 3], io, o0.y));
          u2 = zs::pk(fmaf(accA[4 * nb1], io, o1.x), fmaf(accA[4 * nb1 + 1], io, o1.y)); u3 = zs::pk(fmaf(accA[4 * nb1 + 2], io, o1.x), fmaf(accA[4 * nb1 + 3], io, o1.y));
        } else {
          u0 = zs::pk(accA[4 * nb0] + o0.x, accA[4 * nb0 + 1] + o0.y); u1 = zs::pk(accA[4 * nb0 + 2] + o0.x, accA[4 * nb0 + 3] + o0.y);
          u2 = zs::pk(accA[4 * nb1] + o1.x, accA[4 * nb1 + 1] + o1.y); u3 = zs::pk(accA[4 * nb1 + 2] + o1.x, accA[4 * nb1 + 3] + o1.y);
        }
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(n0) : "r"(u0), "r"(g16[2 * nb0]), "r"(x0a));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(n1) : "r"(u1), "r"(g16[2 * nb0 + 1]), "r"(x0b));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(n2) : "r"(u2), "r"(g16[2 * nb1]), "r"(x1a));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(n3) : "r"(u3), "r"(g16[2 * nb1 + 1]), "r"(x1b));
      } else {
      const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
      const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
      const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
      const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      float2 o0 = make_float2(0.f, 0.f), o1 = o0;
      if constexpr (LM >= 2) { o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q); o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q); }
      n0 = zs::pk(fmaf(accA[4 * nb0] + o0.x, g0a.x, zs::lo(x0a)), fmaf(accA[4 * nb0 + 1] + o0.y, g0a.y, zs::hi(x0a)));
      n1 = zs::pk(fmaf(accA[4 * nb0 + 2] + o0.x, g0b.x, zs::lo(x0b)), fmaf(accA[4 * nb0 + 3] + o0.y, g0b.y, zs::hi(x0b)));
      n2 = zs::pk(fmaf(accA[4 * nb1] + o1.x, g1a.x, zs::lo(x1a)), fmaf(accA[4 * nb1 + 1] + o1.y, g1a.y, zs::hi(x1a)));
      n3 = zs::pk(fmaf(accA[4 * nb1 + 2] + o1.x, g1b.x, zs::lo(x1b)), fmaf(accA[4 * nb1 + 3] + o1.y, g1b.y, zs::hi(x1b)));
#else
      n0 = zs::pk(zs::lo(x0a) + accA[4 * nb0] * sg(g0a.x), zs::hi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
      n1 = zs::pk(zs::lo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), zs::hi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
      n2 = zs::pk(zs::lo(x1a) + accA[4 * nb1] * sg(g1a.x), zs::hi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
      n3 = zs::pk(zs::lo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), zs::hi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
#endif
      }
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
      const float a0 = zs::lo(n0), a1 = zs::hi(n0), a2 = zs::lo(n2), a3 = zs::hi(n2);
      const float b0 = zs::lo(n1), b1 = zs::hi(n1), b2 = zs::lo(n3), b3 = zs::hi(n3);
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
        ax[ks][0] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(ax[ks][0]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        ax[ks][1] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(ax[ks][1]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        ax[ks][2] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA)), fmaf(zs::hi(ax[ks][2]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rA), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mArA))));
        ax[ks][3] = lnQ16<KVRND && !E8 && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(ax[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB)), fmaf(zs::hi(ax[ks][3]), lnR<KVRND && !E8 && AF3_LNTRIM16_KV>(rB), lnM<KVRND && !E8 && AF3_LNTRIM16_KV>(mBrB))));
        fenceR4(ax[ks]);
      }
    } else {
    const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
      ax[ks][0] = packH(fmaf(fmaf(zs::lo(ax[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(zs::hi(ax[ks][0]), rA, mArA), g0.y, c0.y));
      ax[ks][1] = packH(fmaf(fmaf(zs::lo(ax[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(zs::hi(ax[ks][1]), rB, mBrB), g0.y, c0.y));
      ax[ks][2] = packH(fmaf(fmaf(zs::lo(ax[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(zs::hi(ax[ks][2]), rA, mArA), g1.y, c1.y));
      ax[ks][3] = packH(fmaf(fmaf(zs::lo(ax[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(zs::hi(ax[ks][3]), rB, mBrB), g1.y, c1.y));
      fenceR4(ax[ks]);
    }
    }
#else
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float d;
      d = zs::lo(ax[ks][0]) - mA; va = fmaf(d, d, va); d = zs::hi(ax[ks][0]) - mA; va = fmaf(d, d, va);
      d = zs::lo(ax[ks][2]) - mA; va = fmaf(d, d, va); d = zs::hi(ax[ks][2]) - mA; va = fmaf(d, d, va);
      d = zs::lo(ax[ks][1]) - mB; vb = fmaf(d, d, vb); d = zs::hi(ax[ks][1]) - mB; vb = fmaf(d, d, vb);
      d = zs::lo(ax[ks][3]) - mB; vb = fmaf(d, d, vb); d = zs::hi(ax[ks][3]) - mB; vb = fmaf(d, d, vb);
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
      ax[ks][0] = packH(fmaf((zs::lo(ax[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((zs::hi(ax[ks][0]) - mA) * rA, g0.y, c0.y));
      ax[ks][1] = packH(fmaf((zs::lo(ax[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((zs::hi(ax[ks][1]) - mB) * rB, g0.y, c0.y));
      ax[ks][2] = packH(fmaf((zs::lo(ax[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((zs::hi(ax[ks][2]) - mA) * rA, g1.y, c1.y));
      ax[ks][3] = packH(fmaf((zs::lo(ax[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((zs::hi(ax[ks][3]) - mB) * rB, g1.y, c1.y));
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
        if constexpr (KVRND && !K8 && blk == 1) return kvRndConst<7>(w);   // (#1162: Q8/K_RNE7/V8, compile-time zero-branch)
        else if constexpr (KVRND && !K8 && blk == 2) return kvRndConst<8>(w);
        else if constexpr (KVRND && !K8 && blk == 0) return kvRndConst<8>(w);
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
        const int tkSlot = p.tkTileSlot ? p.tkTileSlot[j0 / 64] : -1000000;
        if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0 = vs * acc[4 * nb + 2], b1 = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
            b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8); b0 += __shfl_xor_sync(~0u, b0, 16);
            b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8); b1 += __shfl_xor_sync(~0u, b1, 16);
            if ((lane & 28) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = rndW(packH(a0 * 0.125f, a1 * 0.125f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = rndW(packH(b0 * 0.125f, b1 * 0.125f));
            }
          }
          barSync(1 + wg);
          {
            const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
            const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
            const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
            const size_t rgh = (size_t)((i & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
            const size_t sub8 = 8u * tDst + 2u * (size_t)(i & 3) + (size_t)(blk == 2 ? 1 : 0);
            const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
            *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
          }
          barSync(1 + wg);
        } else if (tkSlot >= 0) {
          const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
          const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0 = vs * acc[4 * nb + 2], b1 = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
            b0 += __shfl_xor_sync(~0u, b0, 4); b0 += __shfl_xor_sync(~0u, b0, 8);
            b1 += __shfl_xor_sync(~0u, b1, 4); b1 += __shfl_xor_sync(~0u, b1, 8);
            if ((lane & 12) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = rndW(packH(a0 * 0.25f, a1 * 0.25f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = rndW(packH(b0 * 0.25f, b1 * 0.25f));
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                            "r"(8 * (tkSlot >> 2) + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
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
          barSync(1 + wg);
          if (issuer) {
            const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((j0) / 64);
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                            "r"(8 * tOut + 2 * ((i) & 3) + (blk == 2 ? 1 : 0)), "r"((i) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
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
inline int tgQkv8Env() {
  static const int v = getenv("AF3_TG_QKV8") ? atoi(getenv("AF3_TG_QKV8")) : 1;
  return v;
}
inline int tgQkv8_3wgEnv() {
  static const int v = getenv("AF3_TG_QKV8_3WG") ? atoi(getenv("AF3_TG_QKV8_3WG")) : 1;
  return v;
}
struct QkvS8W {
  const int8_t* wQkv = nullptr;
  const int8_t* wB   = nullptr;
  const float*  dSc  = nullptr;
};
// #692 host weight packer: 32-row group int8 + 512-step greedy row-sum compensation + K-permutation for wgmma.m64n128k32.s32.s8.s8
// Cached once per (wQkvFold, wBFold) pair; outside graph capture on STREAM, else on a side stream.
inline QkvS8W qkvS8Weight(const half* dQkv, const half* dB) {
  static LF_TLS std::map<std::pair<const half*, const half*>, QkvS8W> made;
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
  std::vector<half> hQkv(384 * 128), hB(8 * 128);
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
  std::vector<uint8_t> packed(384 * 128 + 8 * 128 + 16 * 4, 0);
  int8_t* pQkv = reinterpret_cast<int8_t*>(packed.data());
  int8_t* pB   = pQkv + 384 * 128;
  float*  pSc  = reinterpret_cast<float*>(packed.data() + 384 * 128 + 8 * 128);
  for (int grp = 0; grp < 12; ++grp) {
    double gmx = 0.0;
    for (int r = 0; r < 32; ++r) {
      const half* row = hQkv.data() + (size_t)(grp * 32 + r) * 128;
      for (int k = 0; k < 128; ++k) {
        const double av = std::fabs((double)__half2float(row[k]));
        if (!std::isfinite(av)) return made[key] = QkvS8W{};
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
      if (!std::isfinite(av)) return made[key] = QkvS8W{};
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
  QkvS8W out{ reinterpret_cast<const int8_t*>(dev),
              reinterpret_cast<const int8_t*>(dev + 384 * 128),
              reinterpret_cast<const float*>(dev + 384 * 128 + 8 * 128) };
  return made[key] = out;
}

template <bool K8, bool Q8, int LM, bool E8>
inline void tgLaunchNE(unsigned grid, int sms, const ParamsTG& p, bool qkv8 = false) {   // (the no-edge form of toutGin90K, its own smem attribute once)
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(K8 && p.v8t && !p.v8only)) ? tgHaccEnv() : 0;
  if constexpr (K8 && Q8 && LM == 3) {   // (#355: the packed 8a form with its flags as constants, AF3_TG_SP=0 off)
    static const bool spEnv = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
    if (spEnv && p.kv8p && p.v8t && p.k8tOn && p.v8only && !p.blk32kOn && !p.blk32kOnly && p.pf != 0 && p.edgeFirst && !(p.qhs > 0.f)) {
      if constexpr (E8) {
        if (qkv8 && tgH > 0) {
          const bool use3wg = (tgQkv8_3wgEnv() != 0);
          if (use3wg) {
            using L3Q = LayTG_<3, true, true>;
            const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
            PROD_P8.i8Able = true;
            if (PROD_P8.mode == 3) {      // (#727)
              static LF_TLS bool attrQ3P3 = false;
              if (!attrQ3P3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 3>), (size_t)L3Q::SMEM + 256, "tout90::toutGin90KSP_H3Q8_I8"); attrQ3P3 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 3>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM + 256, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrQ3P2 = false;
              if (!attrQ3P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_P8"); attrQ3P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 1) {
              static LF_TLS bool attrQ3P1 = false;
              if (!attrQ3P1) {
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 1>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_AMAX");
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_P8");
                attrQ3P1 = true;
              }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 1>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrQ3 = false;
            if (!attrQ3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 0>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8"); attrQ3 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 0>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
            return;
          } else {
            using L2Q = LayTG_<2, false, true>;
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrQ2P2 = false;
              if (!attrQ2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_P8"); attrQ2P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 1) {
              static LF_TLS bool attrQ2P1 = false;
              if (!attrQ2P1) {
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 1>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_AMAX");
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_P8");
                attrQ2P1 = true;
              }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 1>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrQ2 = false;
            if (!attrQ2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 0>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8"); attrQ2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 0>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
            return;
          }
        }
        if ((tgH == 1 && p.L <= 512 && PROD_P8.mode == 0) || tgH == 3) {      // (#933: an E4M3 product has its own three-warpgroup form below)
          using L3 = LayTG_<3, true>;
          static LF_TLS bool attrS3 = false;
          if (!attrS3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3"); attrS3 = true; }
          const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
          return;
        }
        if (tgH > 0) {
          static const bool h3p8 = !(getenv("AF3_TG_H3P8") && !atoi(getenv("AF3_TG_H3P8")));
          if (h3p8 && (PROD_P8.mode == 1 || PROD_P8.mode == 2)) {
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
  if constexpr (!K8 && !Q8 && LM == 3 && !E8) {
    auto goNE16 = [&](auto qpkTag) {
      constexpr bool QPK = decltype(qpkTag)::value;
      if (kvRnd16On(p.L)) {
        if (tgH > 0) {
          if (PROD_P8.mode == 2) {
            static LF_TLS bool attrKvH2P2 = false;
            if (!attrKvH2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_P8"); attrKvH2P2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return true;
          }
          if (PROD_P8.mode == 1) {
            static LF_TLS bool attrKvH2P1 = false;
            if (!attrKvH2P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 1, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_P8");
              attrKvH2P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 1, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return true;
          }
          static LF_TLS bool attrKvH2 = false;
          if (!attrKvH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2"); attrKvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          return true;
        }
        static LF_TLS bool attrKv = false;
        if (!attrKv) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KV"); attrKv = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if (tgH > 0) {
        if (PROD_P8.mode == 2) {
          static LF_TLS bool attrH2P2 = false;
          if (!attrH2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_P8"); attrH2P2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          PROD_P8.ran = true;
          return true;
        }
        if (PROD_P8.mode == 1) {
          static LF_TLS bool attrH2P1 = false;
          if (!attrH2P1) {
            smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 1, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_AMAX");
            smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_P8");
            attrH2P1 = true;
          }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 1, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          PROD_P8.ran = true;
          return true;
        }
        static LF_TLS bool attrH2 = false;
        if (!attrH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2"); attrH2 = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if constexpr (QPK) {
        static LF_TLS bool attrPk = false;
        if (!attrPk) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, true>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_PK"); attrPk = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, true>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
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
  // (claude #933: 512 and below were kept out while the three-warpgroup reader those lengths take had no E4M3 product form; it has
  // one since C211 (H3_P8). GH200, 8a2 R10, trunk ms, old bound -> this: 400 332.8 -> 329.8, 430 387.9 -> 381.7, 490 500.9 -> 494.6.
  // AF3_TG_P8_MINL=513: as before. A length whose tail of 1..16 columns runs edge tiles stays out, those read the bf16 product
  // (ChatGPT: 449..464 under AF3_EDGE_V8T=0; at the default dials no length of the window has them))
  static const int minL = getenv("AF3_TG_P8_MINL") ? atoi(getenv("AF3_TG_P8_MINL")) : 384;
  if (L < minL || (Lp % 16) != 0 || FUSE_GIN.heads != 4) return false;
  if (L <= 512 && (L & 63) >= 1 && (L & 63) <= 16 && !fl90::flS8_400(L) && !fl90::edgeV8T(L)) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool edgeFirst = efEnv >= 0 ? (efEnv != 0) : (sms == 114 ? (L >= 257 && L <= 272) : true);
  if (!edgeFirst) return false;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? tgHaccEnv() : 0;
  if (tgH <= 0 || tgH == 3) return false;
  return fl90::v8tWindow(L, pv8) && fl90::kv8pOn(L) && fl90::v8onlyEnv() && fl90::v8onlySafe(FUSE_GIN.vScale);
}
inline bool canProdP8Gin16(int L, int Lp) {
  static const bool hopper = hopperKernels();
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;
  static const bool lmOk = (lmRaw == 3);
#else
  constexpr bool lmOk = false;
#endif
  if (!hopper || !FUSE_GIN.want || FUSE_GIN.k8 || FUSE_GIN.q8 || !lmOk || !neEnv) return false;
  if (L < 384 || (Lp % 16) != 0 || FUSE_GIN.heads != 4) return false;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? tgHaccEnv() : 0;
  return tgH > 0;
}
inline bool canProdP8Tout16(int L, int Lp) {
  static const bool hopper = hopperKernels();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;
#endif
  if (!hopper || !fold || L < 384 || (Lp % 16) != 0) return false;
  // Exclude 8-wide tail packing mode (L % 64 in 1..8) so toutg90Pb8K only handles clean full-width tiles
  if ((L % 64) >= 1 && (L % 64) <= 8) return false;
  return true;
}
inline bool runGatedGin(const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  static const bool hopper = hopperKernels();
#if LF_FL_SP_SEER != 0
  seer::SEER_READY = false;
  seer::SEER_K16 = false;
#endif
  if (!hopper || !FUSE_GIN.want || L < h90TriMin() || Lp % 8 || FUSE_GIN.heads != 4) return false;
  if (FUSE_GIN.k8 && !FUSE_GIN.q8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  static const int pv8_e = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  const bool whole721 = (FUSE_GIN.k8 && FUSE_GIN.q8 && pv8_e >= 3 && fl90::edgeV8T(L) && fl90::pvHaccPlan(L, 4, 32, true, true).mode == 3) ||
                        (!FUSE_GIN.k8 && !FUSE_GIN.q8 && fl90::edgeB32(L) && fl90::pvHaccPlan(L, 4, 32, false, false).mode == 3);   // (#721, as in runGateGin)
  const bool useEdge = (PROD_P8.mode == 0) && ((L % 64) >= 1 && (L % 64) <= 16) && !(pv8_e >= 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && fl90::flS8_400(L)) && !whole721;
  ParamsTG p{};
  p.dAmax = PROD_P8.dAmax;
  p.dEpsScaled = PROD_P8.dEpsScaled;
  p.i8D = PROD_P8.i8D;
  p.mprod = (PROD_P8.mode >= 2)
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
  const half* wQkvFold = nullptr;
  const half* wBFold = nullptr;
  if (lm == 3) {                  // (q|k|v: rows 0..383 of Wq, K-major, zero-sum folded; the bias heads' 8 rows likewise)
    static const int pv8V = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    const bool v8tPlan = fl90::v8tWindow(L, pv8V) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge;
    FUSE_GIN.vShift = gout90::qkvVShift(FUSE_GIN.vScale, L, v8tPlan);   // (the folded 384-row path only: flash90 subtracts what was folded)
    wQkvFold = gout90::foldZeroSumRows(FUSE_GIN.Wq, gin90::NQ, 0, 384, FUSE_GIN.g_gin, FUSE_GIN.b_gin, gout90::qkvKShift(L, FUSE_GIN.vScale != 1.f), FUSE_GIN.vShift * (1.f / 32.f));
    wBFold   = gout90::foldZeroSumRows(FUSE_GIN.Wb, 16, 0, 8, FUSE_GIN.g_gin, FUSE_GIN.b_gin);
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wQkvFold,
                         { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wBFold,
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
    fl90::TRI_KEY_FUSED_IRREG = nullptr;
    fl90::TRI_KEY_FUSED_NIRREG = 0;
    fl90::Q_COMPACT = false;
    fl90::Q_PACKED = false;
    fl90::Q8_16_ARMED = false;
    if (fl90::v8tWindow(L, pv8) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge && lfmath::allowApprox() && !fl90::PV_HACC_OFF) {
      const int T = (L + 63) / 64;
      const bool kv8p = fl90::kv8pOn(L);
      const bool k8t = kv8p || fl90::k8tOn(L);
      // (#342: only the e4m3 Q is left in the qkvg rows under KV8P + V^T-only - write it dense, 128 B a pair)
      const bool cq = fl90::compactQEnv() > 0 && kv8p && fl90::v8onlyEnv() && !fl90::PV_HACC_HOLD && fl90::v8onlySafe(p.vs) && L >= 256;
      const int L4 = kv8p ? fl90::kv8pRows(L) : L;      // (#722: the packed boxes are counted over whole groups of four rows)
      if (kv8p && cq && fl90::compactQEnv() >= 2) fl90::kv8pRoom(L, T);
      uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)128 * L * L
                   : fl90::v8tScratch(0, (size_t)(1 + (int)k8t) * L4 * T * 8192u);   // (V^T, plus K8T when AF3_K8T=1 or AF3_KV8P=1)
      if (buf) {
        if (kv8p) {
          const uint64_t RT = (uint64_t)(L4 >> 2) * (uint64_t)T;
          fl90::kv8pPadFill(buf, L, T);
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
  if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && lm == 3 && tgH > 0 && p.qhs > 0.f && FUSE_GIN.heads == 4 && fl90::q8On16(L)) {
    if (p.qPk && !useEdge) {
      p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                         { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
    } else if (fl90::Q_COMPACT && !useEdge) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                         { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (useEdge)
        p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                            { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.q8_16 = true;
    p.pvOvf = fl90::pvOvfPtr();
    fl90::Q8_16_ARMED = true;
  }
  static const bool spEnvG = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
  const bool spOkG = spEnvG && p.kv8p && p.v8t && p.k8tOn && p.v8only && !p.blk32kOn && !p.blk32kOnly && p.pf != 0 && p.edgeFirst && !(p.qhs > 0.f);
  const int qkv8Env = tgQkv8Env();
  bool qkv8On = false;
  if (wQkvFold && wBFold && e8 && lm == 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && tgH > 0 && (!ne || spOkG) &&
      ((qkv8Env == 1 && lfmath::allowApprox2() && L >= fl90::qkv8MinL()) || qkv8Env >= 2)) {
    const QkvS8W qs8 = qkvS8Weight(wQkvFold, wBFold);
    if (qs8.wQkv && qs8.wB && qs8.dSc) {
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv, { (uint64_t)C, 384, 1 },
                           { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wB, { (uint64_t)C, 8, 1 },
                         { (uint64_t)C, (uint64_t)8 * C }, { 128, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.g_gin = qs8.dSc;
      p.kvrnd8 = kvRnd8Mode(L);
      if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
      qkv8On = true;
    }
  }
  // (#1223b Stage 2) Arm fused XOR4/XOR8 4:1 K/V store for regular interior tiles when launching RW==3 QKV8 (8a2) or RW==2 Blk32K (16a2)
#if LF_FL_SP_SEER != 0
  if (seer::SPARSE_PASS && seer::prodOn() && COV_BLOCK >= seer::spSkipB() &&
      L >= seer::spMinN() && L <= seer::MAX_N && FUSE_GIN.heads == 4 && !useEdge &&
      !fl90::TRI_KEY_PASS && (p.kv8p || p.blk32kOn)) {
    auto& sm = seer::metaDev();
    p.seerQ = sm.qMean;
    p.seerK = sm.kBox;
    p.seerT = (L + 63) / 64;
    seer::SEER_READY = true;
    seer::SEER_K16 = !FUSE_GIN.k8;
  }
#endif
  if (ne && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == L && !useEdge) {
    const auto& pl = fl90::TRI_KEY_PLAN;
    if (FUSE_GIN.k8 && FUSE_GIN.q8 && e8 && lm == 3 && qkv8On && tgH > 0 && tgQkv8_3wgEnv() != 0 && spOkG) {
      const int L4 = fl90::kv8pRows(L), rg4 = L4 >> 2;
      const uint64_t RT_dst = (uint64_t)rg4 * (uint64_t)pl.tM;
      const uint64_t RT_irr = (uint64_t)rg4 * (uint64_t)pl.nIrreg;
      uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)4 * (size_t)RT_dst * 16384u);
      uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)4 * (size_t)RT_irr * 16384u);
      if (bufDst && irrBuf) {
        fl90::kv8pPadFill(bufDst, L, pl.tM);
        p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 128, 32 * RT_irr, 4 }, { 512, 16384 * RT_irr },
                            { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 512, 8 * RT_irr, 4 }, { 2048, 16384 * RT_irr },
                            { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mtkK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, bufDst, { 128, 32 * RT_dst, 4 }, { 512, 16384 * RT_dst },
                            { 128, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.k8tT = pl.nIrreg;
        p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = rg4; p.tkG = pl.kg;
        fl90::V8T_BUF = bufDst; fl90::V8T_L = L; fl90::V8T_T = pl.tM;
        fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
      }
    } else if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && lm == 3 && !e8 && p.blk32kOn && p.blk32kOnly) {
      const int n4 = (L + 3) & ~3;
      uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)n4 * (size_t)pl.tM * 32768u);
      uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)n4 * (size_t)pl.nIrreg * 32768u);
      if (bufDst && irrBuf) {
        p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, irrBuf,
                            { 32, 64, (uint64_t)(8 * pl.nIrreg), (uint64_t)L },
                            { 64, 4096, (uint64_t)(32768 * pl.nIrreg) },
                            { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mtkK = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bufDst,
                            { 32, 64, (uint64_t)(8 * pl.tM), (uint64_t)L },
                            { 64, 4096, (uint64_t)(32768 * pl.tM) },
                            { 32, 16, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = n4 >> 2; p.tkG = pl.kg;
        fl90::BLK32K_BUF = bufDst; fl90::BLK32K_L = L; fl90::BLK32K_T = pl.tM;
        fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
      }
    }
  }
  if (ne) {
    if (FUSE_GIN.k8 && FUSE_GIN.q8) {
      if (e8 && lm == 3) tgLaunchNE<true, true, 3, true>(grid, sms, p, qkv8On);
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
    if (qkv8On) {
      if (tgQkv8_3wgEnv() != 0) {
        using L3Q = LayTG_<3, true, true>;
        static LF_TLS bool attrE8Q3 = false;
        if (!attrE8Q3) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 3, false, true, 3, 0>), (size_t)L3Q::SMEM, "tout90::toutGin90K8_H3Q8"); attrE8Q3 = true; }
        const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
        trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 3, false, true, 3, 0>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
      } else {
        using L2Q = LayTG_<2, false, true>;
        static LF_TLS bool attrE8Q2 = false;
        if (!attrE8Q2) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 3, false, true, 2, 0>), (size_t)L2Q::SMEM, "tout90::toutGin90K8_H2Q8"); attrE8Q2 = true; }
        trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 3, false, true, 2, 0>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
      }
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
          if (!attr16KvH2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KVH2"); attr16KvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        } else {
          static LF_TLS bool attr16Kv = false;
          if (!attr16Kv) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KV"); attr16Kv = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        }
      } else if (tgH > 0) {
        static LF_TLS bool attr16H2 = false;
        if (!attr16H2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_H2"); attr16H2 = true; }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      } else {
        if constexpr (QPK) {
          static LF_TLS bool attr16Pk = false;
          if (!attr16Pk) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_PK"); attr16Pk = true; }
        }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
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
          sa += (zs::lo(af[ks][0]) + zs::hi(af[ks][0])) + (zs::lo(af[ks][2]) + zs::hi(af[ks][2]));
          sb += (zs::lo(af[ks][1]) + zs::hi(af[ks][1])) + (zs::lo(af[ks][3]) + zs::hi(af[ks][3]));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        float va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          float d;
          d = zs::lo(af[ks][0]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][0]) - mA; va = fmaf(d, d, va);
          d = zs::lo(af[ks][2]) - mA; va = fmaf(d, d, va); d = zs::hi(af[ks][2]) - mA; va = fmaf(d, d, va);
          d = zs::lo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
          d = zs::lo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = zs::hi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
        }
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
          af[ks][0] = packH(fmaf((zs::lo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((zs::hi(af[ks][0]) - mA) * rA, g0.y, c0.y));
          af[ks][1] = packH(fmaf((zs::lo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((zs::hi(af[ks][1]) - mB) * rB, g0.y, c0.y));
          af[ks][2] = packH(fmaf((zs::lo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((zs::hi(af[ks][2]) - mA) * rA, g1.y, c1.y));
          af[ks][3] = packH(fmaf((zs::lo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((zs::hi(af[ks][3]) - mB) * rB, g1.y, c1.y));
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
      const uint32_t n0 = zs::pk(zs::lo(x0a) + accA[4 * nb0] * sg(g0a.x), zs::hi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
      const uint32_t n1 = zs::pk(zs::lo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), zs::hi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
      const uint32_t n2 = zs::pk(zs::lo(x1a) + accA[4 * nb1] * sg(g1a.x), zs::hi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
      const uint32_t n3 = zs::pk(zs::lo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), zs::hi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      fa[ks][0] = n0; fa[ks][1] = n1; fa[ks][2] = n2; fa[ks][3] = n3;
      sa += (zs::lo(n0) + zs::hi(n0)) + (zs::lo(n2) + zs::hi(n2));
      sb += (zs::lo(n1) + zs::hi(n1)) + (zs::lo(n3) + zs::hi(n3));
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
      d = zs::lo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = zs::hi(fa[ks][0]) - mA; va = fmaf(d, d, va);
      d = zs::lo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = zs::hi(fa[ks][2]) - mA; va = fmaf(d, d, va);
      d = zs::lo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = zs::hi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
      d = zs::lo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = zs::hi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_in + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_in + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_in + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_in + k0 + 8));
      fa[ks][0] = packH(fmaf((zs::lo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((zs::hi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
      fa[ks][1] = packH(fmaf((zs::lo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((zs::hi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
      fa[ks][2] = packH(fmaf((zs::lo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((zs::hi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
      fa[ks][3] = packH(fmaf((zs::lo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((zs::hi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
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
  static constexpr int NTHR   = (R + 1) * 128;
};
static_assert(LayTT16_3::SMEM <= 232448, "toutgTin90K16_3WG shared memory");

struct ParamsTT16_3 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask;
  int L, Lp, tilesRow, tiles;
  uint8_t ptrimBits = 0;     // (#1171: 16a2 PTRIM16 1-AND dropped-bit count 3..6)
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

template <bool PTRIM = false, bool HACC = false, bool LNTR = false>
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
    if (tid < tout90::C / 2) sGb[tid] = zs::pk(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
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
  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (wiw == 0 && lane == 0) {
      for (int wIdx = WR; wIdx < 8 * maxIter; ++wIdx) {
        const int sl = wIdx & 3;
        const uint32_t ph = ((uint32_t)(wIdx - WR) >> 2) & 1u;
        barWait(winEmpty + sl, ph);
        barExpect(winFull + sl, 16384);
        ldN64(su(sWinR) + (uint32_t)sl * 16384u, &p.mwin, winFull + sl, (wIdx & 7) * 64);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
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
    __syncwarp();
    if (lane == 0) barArrive(winEmpty + sl);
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
            const float a0 = zs::lo(srcP[ks][0]), a1 = zs::hi(srcP[ks][0]), a2 = zs::lo(srcP[ks][2]), a3 = zs::hi(srcP[ks][2]);
            const float b0 = zs::lo(srcP[ks][1]), b1 = zs::hi(srcP[ks][1]), b2 = zs::lo(srcP[ks][3]), b3 = zs::hi(srcP[ks][3]);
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
            af[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(srcP[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(srcP[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(srcP[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(srcP[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            af[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(srcP[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(srcP[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(srcP[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(srcP[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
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
            uint32_t v0 = zs::pk(acc[4 * nb], acc[4 * nb + 1]), v1 = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * nb + q)));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(zs::HALF2), "r"(gb));
            asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[2 * nb]) : "r"(t0), "r"(zs::HALF2));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(zs::HALF2), "r"(gb));
            asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(zs::HALF2));
          }
          { const uint64_t dw = desc(su(sWg) + 16384u); wgFence(); tt16Chain64f<8192>(acc, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
          wgWait0(); tt16FenceF32(acc);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            uint32_t v0 = zs::pk(acc[4 * nb], acc[4 * nb + 1]), v1 = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
            uint32_t h0, t0, h1, t1, gb;
            asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(gb) : "r"(su(sGb + 4 * (8 + nb) + q)));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h0) : "r"(v0), "r"(zs::HALF2), "r"(gb));
            asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb]) : "r"(t0), "r"(zs::HALF2));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h1) : "r"(v1), "r"(zs::HALF2), "r"(gb));
            asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[16 + 2 * nb + 1]) : "r"(t1), "r"(zs::HALF2));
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
            af[ks][0] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][1] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            af[ks][2] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][3] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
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
                uint32_t b0 = zs::fromH2(d0), b1 = zs::fromH2(d1);
                asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(y[2 * h]) : "r"(b0), "r"(pr[2 * h]));
                asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(y[2 * h + 1]) : "r"(b1), "r"(pr[2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = zs::lo(y[0]), a1 = zs::hi(y[0]), a2 = zs::lo(y[2]), a3 = zs::hi(y[2]);
              const float b0 = zs::lo(y[1]), b1 = zs::hi(y[1]), b2 = zs::lo(y[3]), b3 = zs::hi(y[3]);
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
                uint32_t u0 = zs::pk(a32[4 * nbL] + bo.x, a32[4 * nbL + 1] + bo.y);
                uint32_t u1 = zs::pk(a32[4 * nbL + 2] + bo.x, a32[4 * nbL + 3] + bo.y);
                asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(pOrig[npG][2 * h]));
                asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(pOrig[npG][2 * h + 1]));
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
              pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
              const float a0 = zs::lo(y[0]), a1 = zs::hi(y[0]), a2 = zs::lo(y[2]), a3 = zs::hi(y[2]);
              const float b0 = zs::lo(y[1]), b1 = zs::hi(y[1]), b2 = zs::lo(y[3]), b3 = zs::hi(y[3]);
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
        pOrig[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(pOrig[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        pOrig[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(pOrig[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        pOrig[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(pOrig[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        pOrig[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(pOrig[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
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
        const uint8_t ptB = PTRIM ? (uint8_t)(p.ptrimBits & 7u) : (uint8_t)0u;
        const uint32_t ptFx = PTRIM ? pTrim16FxC(p.ptrimBits) : 0u;   // (#1181)
        const float ptSc = (ptB == 6u) ? 1.1815f : (ptB == 5u) ? 1.0904f : (ptB == 4u) ? 1.045f : (ptB == 3u) ? 1.022f : 1.f;
        const uint32_t ptMask = (ptB == 6u) ? 0xffc0ffc0u : (ptB == 5u) ? 0xffe0ffe0u : (ptB == 4u) ? 0xfff0fff0u : 0xfff8fff8u;
        const uint32_t hmA = packH(0.5f * ptSc * mA, 0.5f * ptSc * mA), hmB = packH(0.5f * ptSc * mB, 0.5f * ptSc * mB);
        uint32_t pA[4], pB[4];
        auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm, uint32_t fx) {
          uint32_t tv, r;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
          if (fx) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(tv), "r"(fx));
            asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(fx));
          } else {
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
          }
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
          return packB(f.x, f.y);
        };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          pA[m] = gate2H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA, ptFx);
          pB[m] = gate2H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB, ptFx);
          if constexpr (PTRIM) {
            pA[m] &= ptMask;
            pB[m] &= ptMask;
          }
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
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), GEOM_HOOKS.push_back([] { zeroed.clear(); }), true);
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
  p.ptrimBits = pTrim16Bits(L);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (pTrim16On(L)) {
    if (tt16HaccOn()) {
      if (lnTrim16On(L)) {
        static LF_TLS bool attrPHL = false;
        if (!attrPHL) { smemAttrNamed((toutgTin90K16_3WG<true, true, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,HACC,LNTR>"); attrPHL = true; }
        trunkPdlLaunch<1>((toutgTin90K16_3WG<true, true, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      } else {
      static LF_TLS bool attrPH = false;
      if (!attrPH) { smemAttrNamed((toutgTin90K16_3WG<true, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,HACC>"); attrPH = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      }
    } else {
      if (lnTrim16On(L)) {
        static LF_TLS bool attrPL = false;
        if (!attrPL) { smemAttrNamed((toutgTin90K16_3WG<true, false, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,LNTR>"); attrPL = true; }
        trunkPdlLaunch<1>((toutgTin90K16_3WG<true, false, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      } else {
      static LF_TLS bool attrP = false;
      if (!attrP) { smemAttrNamed((toutgTin90K16_3WG<true, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM>"); attrP = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      }
    }
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutgTin90K16_3WG<false, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG"); attr = true; }
    trunkPdlLaunch<1>((toutgTin90K16_3WG<false, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  }
  FUSE_TIN16.done = true;
  return true;
}

inline bool canProdP8Tin16(int L, int Lp) {
  return canFuseTin16(L, Lp) && FUSE_TIN16.use3wg && FUSE_TIN16.packedWin != nullptr &&
         pTrim16On(L) && tt16HaccOn() && L >= 384 && (Lp % 16) == 0;
}

// ---- (16a2 pb8): sibling 3-WG fused toutg+tin kernel (separate ParamsTT16P8 struct) ----
struct ParamsTT16P8 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask, *dEpsScaled;
  float* dAmax;
  int L, Lp, tilesRow, tiles;
  uint8_t ptrimBits = 0;
};

template <int PROD_MODE, bool LNTR = false>
__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) toutgTin90K16_3WgPb8(const __grid_constant__ ParamsTT16P8 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = LayTT16_3::R, KS = 8, WR = 4;
  constexpr int SP_O  = 0, SXY_O = 49152, WO_O = 98304, WG_O = 131072, WR_O = 163840;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + WO_O, *sWg = smem + WG_O, *sWinR = smem + WR_O;
  uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LayTT16_3::F_O);
  uint32_t* sGb  = reinterpret_cast<uint32_t*>(reinterpret_cast<float*>(smem + LayTT16_3::F_O) + tout90::C);
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16_3::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarRes  = fullProd + R;
  uint64_t* winFull  = wBarRes + 1;
  uint64_t* winEmpty = winFull + WR;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < tout90::C / 2) {
    sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
    sGb[tid]  = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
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
    load3(dst, m, b, 0, nOff, 0); load3(dst + 8192, m, b, 64, nOff, 0);
  };
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb);
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarRes, 1);
    for (int s = 0; s < WR; ++s) { barInit(winFull + s, 1); barInit(winEmpty + s, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarRes, 65536);
    ldN64(su(sWo), &p.mwo, wBarRes, 0); ldN64(su(sWo) + 16384, &p.mwo, wBarRes, 64);
    ldN64(su(sWg), &p.mwg, wBarRes, 0); ldN64(su(sWg) + 16384, &p.mwg, wBarRes, 64);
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
  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (wiw == 0 && lane == 0) {
      for (int wIdx = WR; wIdx < 8 * maxIter; ++wIdx) {
        const int sl = wIdx & 3;
        barWait(winEmpty + sl, ((uint32_t)(wIdx - WR) >> 2) & 1u);
        barExpect(winFull + sl, 16384);
        ldN64(su(sWinR) + (uint32_t)sl * 16384u, &p.mwin, winFull + sl, (wIdx & 7) * 64);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t uP = su(smem + SP_O + wg * 16384), uXY = su(smem + SXY_O + wg * 16384);
  const float epsScaled = (PROD_MODE == 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;
  auto issueP = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP, &p.mp, fullP + wg, 0, i, j0); load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride, i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, PROD_MODE == 2 ? 8192 : 16384);
    load3(uXY, &p.mprod, fullProd + wg, j0, i, 0);
  };
  if (issuer && nIter > 0) { issueP(0); issueProd(0); }
  auto releaseWin = [&](int wIdx) __attribute__((always_inline)) {
    const int sl = wIdx & 3; __syncwarp(); if (lane == 0) barArrive(winEmpty + sl);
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
            const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
            const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
            af[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            af[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            fenceR4(af[ks]);
          }
        }
        if (k == 0) barWait(wBarRes, 0);
        {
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
        }
        barWait(fullProd + wg, k & 1);
        if constexpr (PROD_MODE == 2) {
          uint32_t raw8[4][4];
          loadProdE8Sw64(raw8, uXY, wiw, lane);
          lnProdE8ToFa16<LNTR>(af, raw8, epsScaled, g, q);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
        } else {
          const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                         : "r"(uXY + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
          }
          if constexpr (PROD_MODE == 1) {
            uint32_t amaxT = 0u;
            amaxAccumBf16(amaxT, af);
            amaxFlushBf16(amaxT, p.dAmax, lane);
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
            af[ks][0] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][1] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            af[ks][2] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
            af[ks][3] = lnQ16<LNTR>(packH(fmaf(bflo(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
            fenceR4(af[ks]);
          }
        }
        saY = 0.f; sbY = 0.f; vaY = 0.f; vbY = 0.f;
        barSync(1 + wg);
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
              uint32_t b0 = zs::fromH2(d0), b1 = zs::fromH2(d1);
              asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(y[2 * h]) : "r"(b0), "r"(pr[2 * h]));
              asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(y[2 * h + 1]) : "r"(b1), "r"(pr[2 * h + 1]));
            }
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
            pOrig[npG][0] = y[0]; pOrig[npG][1] = y[1]; pOrig[npG][2] = y[2]; pOrig[npG][3] = y[3];
            const float a0 = zs::lo(y[0]), a1 = zs::hi(y[0]), a2 = zs::lo(y[2]), a3 = zs::hi(y[2]);
            const float b0 = zs::lo(y[1]), b1 = zs::hi(y[1]), b2 = zs::lo(y[3]), b3 = zs::hi(y[3]);
            saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
            sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
          }
        };
        uint32_t accH0[16], accH1[16];
        { const uint64_t dw = desc(su(sWo)); wgFence(); tt16Chain64h<8192>(accH0, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
        { const uint64_t dw = desc(su(sWo) + 16384u); wgFence(); tt16Chain64h<8192>(accH1, af, (uint32_t)dw, (uint32_t)(dw >> 32)); wgCommit(); }
        wgWait1(); tt16FenceR16(accH0); resHalfH(0, accH0);
        wgWait0(); tt16FenceR16(accH1);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
        resHalfH(1, accH1);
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
        pOrig[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(pOrig[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        pOrig[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(pOrig[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        pOrig[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(pOrig[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        pOrig[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(pOrig[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(pOrig[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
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
        const uint8_t ptB = (uint8_t)(p.ptrimBits & 7u);
        const uint32_t ptFx = pTrim16FxC(p.ptrimBits);   // (#1181)
        const float ptSc = (ptB == 6u) ? 1.1815f : (ptB == 5u) ? 1.0904f : (ptB == 4u) ? 1.045f : (ptB == 3u) ? 1.022f : 1.f;
        const uint32_t ptMask = (ptB == 6u) ? 0xffc0ffc0u : (ptB == 5u) ? 0xffe0ffe0u : (ptB == 4u) ? 0xfff0fff0u : 0xfff8fff8u;
        const uint32_t hmA = packH(0.5f * ptSc * mA, 0.5f * ptSc * mA), hmB = packH(0.5f * ptSc * mB, 0.5f * ptSc * mB);
        uint32_t pA[4], pB[4];
        auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm, uint32_t fx) {
          uint32_t tv, r;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
          if (fx) {
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(tv), "r"(fx));
            asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(fx));
          } else {
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
          }
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
          return packB(f.x, f.y);
        };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          pA[m] = gate2H(hacc[2 * m], hacc[2 * (m + 4)], hmA, ptFx);
          pB[m] = gate2H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB, ptFx);
          pA[m] &= ptMask;
          pB[m] &= ptMask;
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
        if constexpr (pc == 1) {
          if (issuer && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            issueP(k + 1);
          }
        }
      };
      auto p64Ring = [&](int u, uint32_t (&d)[16]) __attribute__((always_inline)) {
        const int wIdx = wBase + u, sl = wIdx & 3;
        barWait(winFull + sl, ((uint32_t)wIdx >> 2) & 1u);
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
      if (k + 1 < nIter && issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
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

inline bool runGatedTin16_3WgPb8(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                                 const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!canProdP8Tin16(L, Lp) || !FUSE_TIN16.a16 || !FUSE_TIN16.b16) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const uint64_t plane = (uint64_t)Lp * Lp;
  if (L < Lp) {
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), GEOM_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)FUSE_TIN16.a16, (const void*)FUSE_TIN16.b16, L, Lp)).second) {
      CK(cudaMemsetAsync(FUSE_TIN16.a16, 0, plane * C * 2, STREAM));
      CK(cudaMemsetAsync(FUSE_TIN16.b16, 0, plane * C * 2, STREAM));
    }
  }
  ParamsTT16P8 p{};
  p.mprod = (PROD_P8.mode == 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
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
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN16.mask; p.dAmax = PROD_P8.dAmax; p.dEpsScaled = PROD_P8.dEpsScaled;
  p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = L * p.tilesRow;
  p.ptrimBits = pTrim16Bits(L);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned gr = (unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms);
  if (lnTrim16On(L)) {
    if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2L = false;
      if (!attrP2L) { smemAttrNamed((toutgTin90K16_3WgPb8<2, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2,LNTR>"); attrP2L = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<2, true>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    } else {
      static LF_TLS bool attrP1L = false;
      if (!attrP1L) {
        smemAttrNamed((toutgTin90K16_3WgPb8<1, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<1,LNTR>");
        smemAttrNamed((toutgTin90K16_3WgPb8<2, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2,LNTR>");
        attrP1L = true;
      }
      trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<1, true>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    }
  } else if (PROD_P8.mode == 2) {
    static LF_TLS bool attrP2 = false;
    if (!attrP2) { smemAttrNamed((toutgTin90K16_3WgPb8<2, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2>"); attrP2 = true; }
    trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<2, false>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  } else {
    static LF_TLS bool attrP1 = false;
    if (!attrP1) {
      smemAttrNamed((toutgTin90K16_3WgPb8<1, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<1>");
      smemAttrNamed((toutgTin90K16_3WgPb8<2, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2>");
      attrP1 = true;
    }
    trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<1, false>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  }
  PROD_P8.ran = true;
  FUSE_TIN16.done = true;
  return true;
}

inline bool runGatedTin16(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                          const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (FUSE_TIN16.use3wg && PROD_P8.mode >= 1 && PROD_P8.mode <= 2 && runGatedTin16_3WgPb8(prodT, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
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
  static constexpr int I8_O = SMEM, SMEM_I8 = SMEM + 768;      // (#727: 128 + 64 words of channel scales)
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
  const float *i8A = nullptr, *i8B = nullptr, *i8D = nullptr;      // (#727)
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
  if (tid < tout90::C / 2) sGb[tid] = zs::pk(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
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
          const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
          const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
          af[ks][0] = e8x2t(fmaf(zs::lo(af[ks][0]), rA, mArA), fmaf(zs::hi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(zs::lo(af[ks][1]), rB, mBrB), fmaf(zs::hi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(zs::lo(af[ks][2]), rA, mArA), fmaf(zs::hi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(zs::lo(af[ks][3]), rB, mBrB), fmaf(zs::hi(af[ks][3]), rB, mBrB));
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
        g16[2 * nb]     = zs::pk(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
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
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(zs::HALF2));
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
            uint32_t u0 = zs::pk(fmaf(a32[4 * nbL], p.e8io, bo.x), fmaf(a32[4 * nbL + 1], p.e8io, bo.y));
            uint32_t u1 = zs::pk(fmaf(a32[4 * nbL + 2], p.e8io, bo.x), fmaf(a32[4 * nbL + 3], p.e8io, bo.y));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nbL]), "r"(x[2 * h]));
            asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nbL + 1]), "r"(x[2 * h + 1]));
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
          const float a0 = zs::lo(y[0]), a1 = zs::hi(y[0]), a2 = zs::lo(y[2]), a3 = zs::hi(y[2]);
          const float b0 = zs::lo(y[1]), b1 = zs::hi(y[1]), b2 = zs::lo(y[3]), b3 = zs::hi(y[3]);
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
        g16[2 * nb]     = zs::pk(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
      }
      wgFence();
      tt8Mma64<8192, 0>(acc, fa8[0], wolo, wohi); tt8Mma64<8192 + 32>(acc, fa8[1], wolo, wohi);
      tt8Mma64<8192 + 64>(acc, fa8[2], wolo, wohi); tt8Mma64<8192 + 96>(acc, fa8[3], wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 16; ++gi) {
        uint32_t h, tv;
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (8 + (gi >> 1)) + q]));
        asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(zs::HALF2));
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
        fy[ks][0] = e8x2t(fmaf(zs::lo(fy[ks][0]), rA, mArA), fmaf(zs::hi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(zs::lo(fy[ks][1]), rB, mBrB), fmaf(zs::hi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(zs::lo(fy[ks][2]), rA, mArA), fmaf(zs::hi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(zs::lo(fy[ks][3]), rB, mBrB), fmaf(zs::hi(fy[ks][3]), rB, mBrB));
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
// Strictly gated on allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && L >= AF3_TT8_MIN (default 192; AF3_TT8_HACC=0 off).
// Cuts QGMMA count in half (48 -> 24, all full N=128 f16-accum) and eliminates all 8 ldmatrix.x4 reloads of sP.
template <int PROD_MODE = 0, int I8T = 0>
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
  constexpr bool I8 = PROD_MODE == 3;      // (#727: int8 prod in, int8 planes out)
  uint32_t* sHs = reinterpret_cast<uint32_t*>(smem + LY::I8_O);      // [128]: f16 (A, B) plane scales of a channel, halved
  uint32_t* sSd = sHs + 128;                                          // [64]: f16 prod scales of channels (2 c, 2 c + 1)
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarOG   = fullProd + R;
  uint64_t* wBarIn   = wBarOG + 1;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < 64) {
    sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
    sGbH[tid] = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  }
  const uint32_t e8kgH = packH(zs::lo(p.e8kg), zs::lo(p.e8kg));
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
  if constexpr (I8) {      // (behind the wait: another kernel of the fold writes the scales)
    if (tid < 128) sHs[tid] = packH((0.5f / 252.875f) * p.i8A[tid], (0.5f / 252.875f) * p.i8B[tid]);
    else if (tid < 192) sSd[tid - 128] = packH(p.i8D[2 * (tid - 128)], p.i8D[2 * (tid - 128) + 1]);
    __syncthreads();
  }

  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  constexpr bool DBL_OUT = (PROD_MODE >= 2);
  uint8_t* wgBase = smem + wg * LY::WG_SZ;
  uint8_t* sP    = wgBase;
  uint8_t* sProd = wgBase + 16384;
  uint8_t* sOut  = wgBase + 32768;
  const uint32_t uP = su(sP), uProd = su(sProd), uOut = su(sOut);
  const uint32_t uOut0 = DBL_OUT ? (uProd + 8192u) : uOut;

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
    barExpect(fullProd + wg, PROD_MODE >= 2 ? 8192 : 16384);
    load3(uProd, &p.mprod, fullProd + wg, j0, i, 0);
  };
  uint32_t amaxB = 0u;
  const float epsScaled = (PROD_MODE >= 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;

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
          const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
          const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
          af[ks][0] = e8x2t(fmaf(zs::lo(af[ks][0]), rA, mArA), fmaf(zs::hi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(zs::lo(af[ks][1]), rB, mBrB), fmaf(zs::hi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(zs::lo(af[ks][2]), rA, mArA), fmaf(zs::hi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(zs::lo(af[ks][3]), rB, mBrB), fmaf(zs::hi(af[ks][3]), rB, mBrB));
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
      if constexpr (PROD_MODE >= 2) {
        uint32_t raw8[4][4];
        loadProdE8Sw64(raw8, uProd, wiw, lane);
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        if constexpr (I8) lnProdI8ToFa8(fa8, raw8, epsScaled, g, q, sSd);
        else lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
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
          const uint32_t b0 = zs::fromH2(d0), b1 = zs::fromH2(d1);
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(fy[ks][2 * h])     : "r"(b0), "r"(x[2 * h]));
          asm("add.rn." ZS_X2 " %0, %1, %2;\n" : "=r"(fy[ks][2 * h + 1]) : "r"(b1), "r"(x[2 * h + 1]));
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(addr), "r"(fy[ks][0]), "r"(fy[ks][1]), "r"(fy[ks][2]), "r"(fy[ks][3]) : "memory");
        const float a0 = zs::lo(fy[ks][0]), a1 = zs::hi(fy[ks][0]), a2 = zs::lo(fy[ks][2]), a3 = zs::hi(fy[ks][2]);
        const float b0 = zs::lo(fy[ks][1]), b1 = zs::hi(fy[ks][1]), b2 = zs::lo(fy[ks][3]), b3 = zs::hi(fy[ks][3]);
        saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
        sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (DBL_OUT) {
        if (issuer && k > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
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
        fy[ks][0] = e8x2t(fmaf(zs::lo(fy[ks][0]), rA, mArA), fmaf(zs::hi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(zs::lo(fy[ks][1]), rB, mBrB), fmaf(zs::hi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(zs::lo(fy[ks][2]), rA, mArA), fmaf(zs::hi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(zs::lo(fy[ks][3]), rB, mBrB), fmaf(zs::hi(fy[ks][3]), rB, mBrB));
      }
      e8Frag(fa8, fy);
    }

    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) { mA = (i < p.L && jA < p.L) ? 1.f : 0.f; mB = (i < p.L && jB < p.L) ? 1.f : 0.f; }
    else if (i < p.L) { if (jA < p.L) mA = p.mask[(size_t)jA * p.L + i]; if (jB < p.L) mB = p.mask[(size_t)jB * p.L + i]; }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
    // (claude #730: dithered rounding. dK[m] = d - 126.4375 in both halves (A plane, B plane), d uniform in [-.5, .5], drawn once a step
    //  for the four channel groups: ten bits read as the half 1024 + r, one FMA; the mean of d is 0 after the half rounding)
    uint32_t dK[4] = {0u, 0u, 0u, 0u};
    if constexpr (I8) {      // (#727: the mask is 0 or 1 - on the operand's two rows, before the products, instead of on every gate)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = mA > 0.f ? fa8[jj][0] : 0u; fa8[jj][2] = mA > 0.f ? fa8[jj][2] : 0u;
        fa8[jj][1] = mB > 0.f ? fa8[jj][1] : 0u; fa8[jj][3] = mB > 0.f ? fa8[jj][3] : 0u;
      }
      // (the seed: position, lane - so A and B rows differ - and the row's own codes, so the offsets change from pass to pass)
      uint32_t dS = ((uint32_t)i * 0x9E3779B1u) ^ ((uint32_t)jA * 0x85EBCA77u) ^ ((uint32_t)lane * 0xC2B2AE3Du);
      dS ^= (fa8[0][0] ^ fa8[2][1]) * 0x27D4EB2Fu;
      dS ^= dS >> 15; dS *= 0x2C1B3C6Du; dS ^= dS >> 12; dS *= 0x297A2D39u; dS ^= dS >> 15;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if constexpr (I8T > 0) {
          constexpr uint32_t kNM = I8T == 2 ? 0x00030003u : (I8T == 3 ? 0x00070007u : 0x000f000fu);
          constexpr uint32_t kBS = I8T == 2 ? 0x65846584u : (I8T == 3 ? 0x65886588u : 0x65906590u);
          dK[m] = ((dS >> (4 * m)) & kNM) | kBS;
        } else {
          const uint32_t u = ((dS * (0x9E3779B1u + 0x3C6EF372u * (uint32_t)m)) & 0x03ff03ffu) | 0x64006400u;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(dK[m]) : "r"(u), "r"(0x142b142bu), "r"(0xd800d800u));
        }
      }
    }

    if (k == 0) barWait(wBarIn, 0);

    // 6) Incoming Win 4x m64n128k32.f16.e4m3.e4m3 ping-pong -> double-buffered sOut (2x 8 KB when PROD_MODE >= 2)
    auto planes64H = [&](auto pcTag, const uint32_t* hacc) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      const uint32_t uOutBlk = (DBL_OUT && blk == 0) ? uOut0 : uOut;
      if constexpr (!DBL_OUT && pc == 0) {
        if (k > 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
        }
      } else if constexpr (!DBL_OUT && pc == 4) {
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
      // (#727: the scales of a channel's two planes sit in the gate's constant; the first FMA saturates at +-127, the second lands on
      //  1536 + code, where an f16 step is 1: the low byte of each half is the rounded s8 code)
      auto gateI8H = [](uint32_t p2, uint32_t g2, uint32_t hs, uint32_t dc) -> uint32_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hs));
        asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(tv), "r"(0x38003800u));      // .5 + code / 252.875, clamped
        if constexpr (I8T > 0) {
          constexpr uint32_t kSL = I8T == 2 ? 0x5bc05bc0u : (I8T == 3 ? 0x5b805b80u : 0x5b005b00u);
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(kSL), "r"(dc));
        } else {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(0x5be75be7u), "r"(dc));              // code + d, fine near zero
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(0x66006600u));                          // 1536 + rounded: the low byte
        }
        return r;
      };
      if constexpr (I8) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t hs = sHs[16 * pc + 4 * m + q];
          const uint32_t rA = gateI8H(hacc[2 * m], hacc[2 * (m + 4)], hs, dK[m]);
          const uint32_t rB = gateI8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hs, dK[m ^ 1]);
          wAB[m] = (I8T > 0) ? (__byte_perm(rA, rB, 0x6420u) & (I8T == 2 ? 0xfcfcfcfcu : (I8T == 3 ? 0xf8f8f8f8u : 0xf0f0f0f0u))) : __byte_perm(rA, rB, 0x6420u);
        }
      } else {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m], hacc[2 * (m + 4)], hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ ((ch >> 1) & 3u)) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uOutBlk + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, uOutBlk,         j0, i, 64 * blk);
          store3(&p.mb, uOutBlk + 4096u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (!DBL_OUT && pc == 3) {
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
    if constexpr (DBL_OUT) {
      if (issuer && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueP(k + 1);
      }
    }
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
  static const int v = [] { const char* s = getenv("AF3_TT8_MIN"); return s ? atoi(s) : 192; }();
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
  p.i8A = PROD_P8.i8A; p.i8B = PROD_P8.i8B; p.i8D = PROD_P8.i8D;
  p.mprod = (PROD_P8.mode >= 2)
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
  if (PROD_P8.mode == 3 && !(useH && p.i8A && p.i8B && p.i8D)) return false;
  if (useH) {
    PROD_P8.i8Able = true;
    if (PROD_P8.mode == 3) {
      static LF_TLS bool attrHP3 = false;
      if (!attrHP3) {
        smemAttrNamed((toutgTin90K8H<3>),    (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3>");
        smemAttrNamed((toutgTin90K8H<3, 2>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T2>");
        smemAttrNamed((toutgTin90K8H<3, 3>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T3>");
        smemAttrNamed((toutgTin90K8H<3, 4>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T4>");
        attrHP3 = true;
      }
      const int i8t = i8TrimMode();
      if      (i8t == 4) trunkPdlLaunch<1>((toutgTin90K8H<3, 4>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else if (i8t == 3) trunkPdlLaunch<1>((toutgTin90K8H<3, 3>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else if (i8t == 2) trunkPdlLaunch<1>((toutgTin90K8H<3, 2>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else               trunkPdlLaunch<1>((toutgTin90K8H<3>),    gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 2) {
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

// ---- (16a2 pb8): standalone toutg90K sibling for L=400 Outgoing (R=2, NST=2, FOLD=true, 100% FP16/FP32 HGMMA) ----
struct ParamsGPb8 {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *ob, *gb, *dEpsScaled;
  float* dAmax;
  int L, Lp, tilesRow, tiles;
};

template <int PROD_MODE, bool LNTR = false>
__global__ void __launch_bounds__(256, 1) toutg90Pb8K(const __grid_constant__ ParamsGPb8 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = 2, NST = 2;
  using LY = LayG<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O, *sWg = smem + LY::WG_O;
  float* sGc = reinterpret_cast<float*>(smem + LY::F_O);
  float* sBc = sGc + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) sGc[i] = p.ob[i];
  for (int i = tid; i < tout90::C / 2; i += LY::NTHR) reinterpret_cast<uint32_t*>(sBc)[i] = zs::pk(0.5f * p.gb[2 * i], 0.5f * p.gb[2 * i + 1]);
  if (tid == 0) {
    pfTmaps(&p.mprod, &p.mp, &p.mwo, &p.mwg);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  const float epsScaled = (PROD_MODE == 2 && p.dEpsScaled) ? *p.dEpsScaled : 1e-5f;
  uint32_t amaxB = 0u;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    barExpect(full + s, PROD_MODE == 2 ? (8192 + 16384) : STGG);
    load3(st, &p.mprod, full + s, j0, i, 0);
    load3(st + 16384, &p.mp, full + s, 0, j0, i);
    load3(st + 24576, &p.mp, full + s, 64, j0, i);
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32), wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    uint8_t* sP = smem + s * STGG + 16384;
    barWait(full + s, (k / NST) & 1);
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
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = zs::lo(af[ks][0]), a1 = zs::hi(af[ks][0]), a2 = zs::lo(af[ks][2]), a3 = zs::hi(af[ks][2]);
        const float b0 = zs::lo(af[ks][1]), b1 = zs::hi(af[ks][1]), b2 = zs::lo(af[ks][3]), b3 = zs::hi(af[ks][3]);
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
        af[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(af[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        af[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(af[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        af[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(af[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        af[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(af[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        fenceR4(af[ks]);
      }
    }
    float acc[64];
    wgFence();
    mmaRS0<0>(acc, af[0], wglo, wghi); mmaRS<32>(acc, af[1], wglo, wghi); mmaRS<64>(acc, af[2], wglo, wghi); mmaRS<96>(acc, af[3], wglo, wghi);
    mmaRS<16384>(acc, af[4], wglo, wghi); mmaRS<16384 + 32>(acc, af[5], wglo, wghi); mmaRS<16384 + 64>(acc, af[6], wglo, wghi); mmaRS<16384 + 96>(acc, af[7], wglo, wghi);
    wgCommit();
    uint32_t fa[KS][4];
    if constexpr (PROD_MODE == 2) {
      uint32_t raw8[4][4];
      loadProdE8Sw64(raw8, st, wiw, lane);
      lnProdE8ToFa16<LNTR>(fa, raw8, epsScaled, g, q);
    } else {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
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
        fa[ks][0] = lnQ16<LNTR>(packH(fmaf(bflo(fa[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(fa[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        fa[ks][1] = lnQ16<LNTR>(packH(fmaf(bflo(fa[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(fa[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        fa[ks][2] = lnQ16<LNTR>(packH(fmaf(bflo(fa[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(bfhi(fa[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
        fa[ks][3] = lnQ16<LNTR>(packH(fmaf(bflo(fa[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(bfhi(fa[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
      }
    }
    wgWait0(); fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      g16[2 * nb] = zs::pk(acc[4 * nb], acc[4 * nb + 1]);
      g16[2 * nb + 1] = zs::pk(acc[4 * nb + 2], acc[4 * nb + 3]);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(acc, fa[0], wolo, wohi); mmaRS<32>(acc, fa[1], wolo, wohi); mmaRS<64>(acc, fa[2], wolo, wohi); mmaRS<96>(acc, fa[3], wolo, wohi);
    mmaRS<16384>(acc, fa[4], wolo, wohi); mmaRS<16384 + 32>(acc, fa[5], wolo, wohi); mmaRS<16384 + 64>(acc, fa[6], wolo, wohi); mmaRS<16384 + 96>(acc, fa[7], wolo, wohi);
    wgCommit();
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(zs::HALF2), "r"(reinterpret_cast<const uint32_t*>(sBc)[4 * (gi >> 1) + q]));
      asm("tanh.approx." ZS_X2 " %0, %1;\n" : "=r"(t) : "r"(h));
      asm("fma.rn." ZS_X2 " %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(zs::HALF2));
    }
    wgWait0(); fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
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
        const float2 bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
        uint32_t u0 = zs::pk(acc[4 * nb] + bo.x, acc[4 * nb + 1] + bo.y);
        uint32_t u1 = zs::pk(acc[4 * nb + 2] + bo.x, acc[4 * nb + 3] + bo.y);
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(x[2 * h]));
        asm("fma.rn." ZS_X2 " %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(x[2 * h + 1]));
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if constexpr (PROD_MODE == 1) { if (nIter > 0) amaxFlushBf16(amaxB, p.dAmax, lane); }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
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
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;                                             // (the slow form keeps the scale and offset in the kernel)
#endif
  if (R == 2 && NST == 2 && fold && !ob && !gb && !e8On() && PROD_P8.mode >= 1 && PROD_P8.mode <= 2 && canProdP8Tout16(L, Lp)) {
    const Folded fo = foldLn(Wout, gc, bc, nullptr);
    const Folded fg = foldLn(Wg, gi, bi, nullptr);
    ParamsGPb8 p{};
    p.mprod = (PROD_P8.mode == 2)
      ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
      : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.ob = fo.bias; p.gb = fg.bias; p.dAmax = PROD_P8.dAmax; p.dEpsScaled = PROD_P8.dEpsScaled;
    p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
    static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
    if (lnTrim16On(L)) {
      if (PROD_P8.mode == 2) {
        static LF_TLS bool attrP2L = false;
        if (!attrP2L) { smemAttrNamed((toutg90Pb8K<2, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2,LNTR>"); attrP2L = true; }
        trunkPdlLaunch<1>((toutg90Pb8K<2, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
      } else {
        static LF_TLS bool attrP1L = false;
        if (!attrP1L) {
          smemAttrNamed((toutg90Pb8K<1, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<1,LNTR>");
          smemAttrNamed((toutg90Pb8K<2, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2,LNTR>");
          attrP1L = true;
        }
        trunkPdlLaunch<1>((toutg90Pb8K<1, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
      }
    } else if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2 = false;
      if (!attrP2) { smemAttrNamed((toutg90Pb8K<2, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2>"); attrP2 = true; }
      trunkPdlLaunch<1>((toutg90Pb8K<2, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
    } else {
      static LF_TLS bool attrP1 = false;
      if (!attrP1) {
        smemAttrNamed((toutg90Pb8K<1, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<1>");
        smemAttrNamed((toutg90Pb8K<2, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2>");
        attrP1 = true;
      }
      trunkPdlLaunch<1>((toutg90Pb8K<1, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
    }
    PROD_P8.ran = true;
    return true;
  }
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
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
