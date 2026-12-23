// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.
#pragma once
#include <cuda/annotated_ptr>
#include "gin90.cuh"

namespace gout90 {
inline int goutL2Mask() {
  static const int m = getenv("AF3_GOUT_L2") ? atoi(getenv("AF3_GOUT_L2")) : 3;
  return m;
}
inline uint64_t goutL2Prop(int mode) {
  using A = cuda::access_property;
  if (mode == 1) return static_cast<uint64_t>(A{A::streaming{}});
  if (mode == 2) return static_cast<uint64_t>(A{A::persisting{}});
  return static_cast<uint64_t>(A{});
}
inline float goutPairOutFrac() {
  const int f = (goutL2Mask() >> 1) & 3;
  return f == 1 ? 1.f : (f == 2 ? 0.5f : (f == 3 ? 0.25f : 0.f));
}
#if LF_GIN90
TR90_DEVI uint64_t goutL2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
TR90_DEVI uint64_t goutPairOutPol(uint64_t prop, float frac) {
  uint64_t pol = goutL2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
TR90_DEVI uint64_t goutEvictFirstPol() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
TR90_DEVI void tma3LoadHint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
TR90_DEVI void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif
constexpr int C = 128, R = 3, NTHR = R * 128, TILE = 32768;           // a stage: the gathered tile (2 slabs of 8 KB), the pair tile likewise
constexpr int W_O = R * 2 * TILE, OB_O = W_O + 32768, BAR_O = OB_O + C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "gout90 shared memory");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1} (rows) or {64, 1, 64} (columns), 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
};

__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sOb = reinterpret_cast<float*>(smem + OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);       // [warpgroup][stage]
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < gout90::C; i += NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  // this warpgroup's tiles: (blockIdx.x R + wg), + gridDim.x R, ...; tile t is grid row a0 + t / tilesRow, positions 64 (t % tilesRow) ..
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    float acc[64];
    barWait(full + s, (k >> 1) & 1);
    wgFence();
    {
      const uint64_t dx = desc(st);
      const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
      gin90::mmaSS<0, 0, 0>(acc, alo, ahi, blo, bhi); gin90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192, 16384>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    // the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    uint8_t* sP = smem + s * TILE + 16384;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + 2 < nIter) {                 // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + 2);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// The gated form (fl90::GATE_OUT): `gathered` comes UNGATED and the gate is made here, gate = sigmoid(LN(pair) Wg + qb) at the very
// positions of the pair tile this kernel loads for the residual - LayerNormed in registers (a thread's two rows are a quad's: sums by
// two shuffles) into the A fragments of a product with the gate's weight (resident beside Wout), the gathered tile then gated in
// place in shared memory ahead of the output product. gin90 writes a quarter less and flash90 reads a quarter less for it.
// RG warpgroups share ONE ring of NS stages: the block's tiles in turn, tile j in stage j % NS and warpgroup j % RG's - so the tiles in
// flight are what the shared memory holds beside the two weights (five), not a whole number a warpgroup.
template <int RG, int NS> struct LayG {
  static constexpr int W_O = NS * TILE, WG_O = W_O + 32768, F_O = WG_O + 32768, BAR_O = F_O + 4 * C * 4;
  static constexpr int ISS_O = BAR_O + (NS + 1) * 8, SMEM = ISS_O + NS * 4, NTHR = RG * 128;      // (no slack: the kernel's only shared memory, aligned by its declaration)
};
struct ParamsG {
  CUtensorMap mx, mp, mw;    // as Params
  CUtensorMap mwg;           // the attention's input weight K-major f16 [512 (n)][C (k)]: the gate's 128 columns from row 384
  const float* ob; const float* qb; const float* gamma; const float* beta;
  int n, a0, tilesRow, tiles; bool tr;
};
template <int RG, int NS>
__global__ void __launch_bounds__(RG * 128, 1) goutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayG<RG, NS>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sOb = reinterpret_cast<float*>(smem + L::F_O);
  float* sQb = sOb + gout90::C; float* sGm = sQb + gout90::C; float* sBt = sGm + gout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);       // [stage]
  uint64_t* wBar = full + NS;
  volatile int* issued = reinterpret_cast<volatile int*>(smem + L::ISS_O);     // [stage]: the tile whose loads are in it (see the wait)
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < NS) issued[tid] = -1;
  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sOb[i] = p.ob ? p.ob[i] : 0.f; sQb[i] = p.qb ? p.qb[384 + i] : 0.f; sGm[i] = p.gamma[i]; sBt[i] = p.beta[i];
  }
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 384);
  }
  __syncthreads();
  // the block's tiles: blockIdx.x, + gridDim.x, ...; tile j of them in stage j % NS, worked by warpgroup j % RG
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    issued[s] = k;
  };
  if (tid == 0) { for (int k = 0; k < NS && k < nIter; ++k) issue(k); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW)), dwg = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  for (int k = wg; k < nIter; k += RG) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    uint8_t* sX = smem + s * TILE;
    uint8_t* sP = sX + 16384;
    // 🔴 a stage's phases belong to DIFFERENT warpgroups here, and an mbarrier wait knows a phase by its parity alone: a warpgroup
    // that arrives before the tile one phase back has even landed would read that phase's parity as 'done'. So it first waits
    // until its own tile's loads have been issued into the stage - from then the parity is this phase's.
    while (issued[s] != k) {}
    barWait(full + s, (k / NS) & 1);
    // ---- LN of this thread's two pair rows (rl and rl + 8: columns 8 nb + 2 q and one more), into the gate product's A fragments
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + 1e-5f), i1 = rsqrtf(v1 * (1.f / gout90::C) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGm + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBt + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    // ---- the gathered tile gated directly into af[8][4] registers (no sX write-back, fence or barSync), then mmaRS with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = *reinterpret_cast<const float2*>(sQb + 8 * nb + 2 * q);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sX + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NS < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NS);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
template <int RG, int NS>
inline void runGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  using L = LayG<RG, NS>;
  static_assert(L::SMEM <= 232448, "gout90 (gated) shared memory");
  const fl90::GateOut& go = fl90::GATE_OUT;
  ParamsG p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gamma = go.gamma; p.beta = go.beta;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((goutg90K<RG, NS>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  goutg90K<RG, NS><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, STREAM>>>(p);
}

// ---------------------------------------------------------------- fused column goutg90K + pairTransition (goutTrans90K)
// Eliminates the full bf16 pair write + read between column triangle attention and pair transition (128 ch, hidden 512):
//   Phase 1: ping-pong 2*sP (64 KB), sX gathered (32 KB), resident Wout (32 KB) + Wg (32 KB); register-gated mmaRS -> updates sP
//   Phase 2: quad-lane LN2 straight from updated pair registers into af[8][4] -> mmaRS64 against 4-slot W1/W2 ring (64 KB) -> TMA store sP.
//   0 spills, 168 regs, SMEM 231,560 <= 232,448. RELU=false: AF3 SwiGLU; RELU=true: AF2 ReLU + biases.
// (GT_ALU=1: goutTrans90K's tensor-idle phases on fewer instructions - one-pass LayerNorm statistics, the normalise as two
// FMAs, E8's x16 in the affine, the gate in f16x2; -DGT_ALU=0 for the earlier forms)
#ifndef GT_XE
#define GT_XE 1
#endif
#ifndef GT_ALU
#define GT_ALU 1
#endif
#ifndef GT_HALF
#define GT_HALF 1
#endif
// (opus GT_PP: the E8 transition's two consumer warpgroups take turns issuing each half-step's W1 chains - named barriers 3/4,
// astra e80f5dee's schedule - so one group's tanh and e4m3 packing run under the other's tensor work. Same products, same order.
// GH200, 3 rounds ABBA, trunk ms: 522 8b 898.5 -> 892.8, 261 8b 221.0 -> 220.0; the kernel 228.7 -> 217.9 us a call at 522;
// byte-identical at 261/522 x 8b/16b. -DGT_PP=0 for the old schedule)
#ifndef GT_PP
#define GT_PP 1
#endif
// (GT_PP16: the same for the 16-bit SwiGLU transition's a and b chains, a step at a time. GH200, 3 rounds ABBA, trunk ms: 522 16b
// 1068.7 -> 1057.2, 261 16b 263.6 -> 261.7; the kernel 311.5 -> 287.8 us a call at 522; byte-identical. -DGT_PP16=0 for the old)
#ifndef GT_PP16
#define GT_PP16 1
#endif
struct FuseTrans {
  bool want = false, active = false, relu = false;
  size_t doneRows = 0;
  const float *gmT = nullptr, *btT = nullptr, *b1 = nullptr, *b2 = nullptr;
  const half *W1 = nullptr, *W2 = nullptr;
  bool useEdge = false;
};
inline LF_TLS FuseTrans FUSE_TRANS;
// (fable #556: the caller holds the transition off its e4m3 form for the updates it launches meanwhile - the template stack's
// blocks of a job with templates; asked by willGath8Trans too, so the attention before it hands over the matching form)
inline LF_TLS bool E8_HOLD = false;

struct LayT {
  static constexpr int NCWG = 2, NTHR = (1 + NCWG) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int X_O = 0, P_O = NCWG * HTILE, WOUT_O = P_O + 2 * NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (2 + 4 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans90K shared memory");
};
struct ParamsT {
  CUtensorMap mx, mp, mw, mwg, m1, m2;
  const float *ob, *qb, *gmG, *btG, *gmT, *btT, *b1, *b2;
  int n, a0, tilesRow, tiles, pairs;
  int narrow = 0;          // (fable, goutTrans3K: the last partial round dealt to every block as a narrower item - see the kernel)
  float eps;
  bool tr;
  CUtensorMap m1e, m2e;      // (E8: W1 and W2 as e4m3, their k axes in the register fragment's order - packE8K)
  CUtensorMap m1p;           // (goutTrans3K AB: W1 again with each 64-row block 32 gate rows then the same 32 hidden's up rows)
  float inv1 = 0.f, inv2 = 0.f;
  bool pk = false;           // (packed f16x2 silu(a)*b in 16-bit SwiGLU path, AF3_TR_PK=0 off)
  bool hacc = false;         // (AF3_GT_HACC, default on - =0 off: the 16-bit widening's two chains with f16 accumulators - the SwiGLU reads them
                             // as f16x2 pairs, no packs; W2 stays f32. Not byte-identical: 261 CA 0.05-0.16 A raw / 0.005-0.018 superposed, pLDDT -0.01;
                             // 522 per-chain superposed 0.03-0.74 A; hidden absmax < 64)
  bool prePair = false;      // (preload sP + sW ring + Phase 1a before PDL_WAIT(), AF3_PRE_PAIR=0 off)
  uint64_t xProp = 0, pOutProp = 0;
  float pOutFrac = 0.f;
  float e8hg = 0.5f, e8io = 1.f; // (AF3_GOUT_E8: 0.5/(4*swg) for gate tanh, 1/(2*swo) for Wout residual)
  int bfStats = 0;           // (#433, ChatGPT: goutTrans3K's LayerNorm row moments as packed bf16x2 chains - 8-bit level 2; AF3_GT3_BFSTATS=0 off)
  int x8 = 0;                // (#438B: gathered input is e4m3 [rows][n][128], 8 KiB SW128 TMA, 16B private LDSM order)
};
struct ParamsTE : ParamsT {
  CUtensorMap mxEdge, mpEdge;
  int bodyTiles;
  int er = 4;                 // (claude, AF3_GT_E32: edge rows a tile - 4 x 16 columns, or 2 x 32 for 17..32-column tails)
  int esub = 1;               // (claude + ChatGPT #172, AF3_GT_E48: 3 for 33..48-column tails - each 4 rows as three 4 x 16 subtiles)
};
// edge tile e: its first row (relative to a0) and first column. esub 3: e = 3 x (4-row group) + subtile, columns 16 x subtile on.
template <class P>
__device__ __forceinline__ void edgeAt(const P& p, int e, int& ar, int& b0) {
  if constexpr (std::is_same_v<P, ParamsTE>) {
    if (p.esub == 3) { const int g = e / 3; ar = g * 4; b0 = p.tilesRow * 64 + 16 * (e - 3 * g); return; }
    ar = e * p.er; b0 = p.tilesRow * 64;
  } else { ar = 0; b0 = 0; }
}

#if LF_GIN90
template <int OFFB>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
// Start fused W2 from slice 0 via predicate scale-d, skipping acc zeroing (H100A fe1ae67 + E8 form).
template <int OFF>
TR90_DEVI void downFirst(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void downFirstE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFFB>
TR90_DEVI void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64_0<0>(acc, af[0], blo, bhi);       mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
// (AF3_GT_HACC: the 16-bit transition's widening with f16 accumulators - the f16x2 pairs the SwiGLU reads: an f16 accumulator across eight k16 steps)
template <int OFFB, int SD>
TR90_DEVI void mmaRS64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
TR90_DEVI void chainRS64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64h<0, 0>(acc, af[0], blo, bhi);       mmaRS64h<32, 1>(acc, af[1], blo, bhi);
  mmaRS64h<64, 1>(acc, af[2], blo, bhi);      mmaRS64h<96, 1>(acc, af[3], blo, bhi);
  mmaRS64h<8192, 1>(acc, af[4], blo, bhi);    mmaRS64h<8192 + 32, 1>(acc, af[5], blo, bhi);
  mmaRS64h<8192 + 64, 1>(acc, af[6], blo, bhi); mmaRS64h<8192 + 96, 1>(acc, af[7], blo, bhi);
}
TR90_DEVI void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
TR90_DEVI void fenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int OFF>
TR90_DEVI void downFirstH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %39, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, keep, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void mmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS128h0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif


// (dev/kbench, KB_ABL == 9: the kernel's own clock a phase - thread 0 of the first consumer warpgroup's... the block's thread
// that is `elect` in warpgroup cw == 0 - summed over its tiles)
// (dev/kbench, KB_ABL == 8: the E8 transition's two register operands' bytes at e4m3's ceiling - they are never in memory,
// so LF_E8_SAT's scan cannot see them: [0] LayerNorm bytes, [1] of them at the ceiling, [2] gated-activation bytes, [3] at the ceiling)
#if defined(KB_ABL) && KB_ABL == 8
__device__ unsigned long long GT_SAT[4];
__global__ void gtSatReadK(unsigned long long* out) { for (int i = 0; i < 4; ++i) { out[i] = GT_SAT[i]; GT_SAT[i] = 0; } }
__device__ __forceinline__ int gtCeil(uint32_t u) { int c = 0; for (int k = 0; k < 4; ++k) c += ((u >> (8 * k)) & 0x7Fu) == 0x7Eu; return c; }
#endif
#if defined(KB_ABL) && KB_ABL == 9
__device__ unsigned long long GT_CLK[8];
__global__ void gtClkReadK(unsigned long long* out) { for (int i = 0; i < 8; ++i) { out[i] = GT_CLK[i]; GT_CLK[i] = 0; } }
#define GT_CLK_DECL unsigned long long gt_t = 0
#define GT_CLK_START gt_t = clock64()
#define GT_CLK_MARK(i) do { const unsigned long long gt_n = clock64(); if (elect && cw == 0) atomicAdd(&GT_CLK[i], gt_n - gt_t); gt_t = gt_n; } while (0)
#else
#define GT_CLK_DECL
#define GT_CLK_START
#define GT_CLK_MARK(i)
#endif
// ---- E8 (the default where the card's 8-bit forms are on; AF3_GT_E8=0): the pair transition's three products on e4m3 operands - the LayerNormed pair at x16
// and the gated activation at x4 in registers, W1 and W2 e4m3 at one scale a tensor - where the f16 form runs at 46% of the
// f16 tensor rate (dev/af3.md, 2026-12-13). An e4m3 register fragment holds four k a register: this thread's channels
// 8 nb + 2 q (+1) land at hardware k = 32 s + 16 h + 4 q + j <- channel 32 s + 16 h + 8 (j >> 1) + 2 q + (j & 1), so the
// weights' k axis is packed in that order (a dot product does not care).
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma64e8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8z(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8hz(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI uint32_t e8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r; }
TR90_DEVI uint32_t e8x2h(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r; }
TR90_DEVI void chainRS128e8(float (&acc)[64], const uint32_t (&af8)[4][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mma128e8<0, 0>(acc, af8[0], lo, hi); mma128e8<32, 1>(acc, af8[1], lo, hi);
  mma128e8<64, 1>(acc, af8[2], lo, hi); mma128e8<96, 1>(acc, af8[3], lo, hi);
}
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void ldTile64(uint32_t (&h0)[8], uint32_t (&h1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ch = (uint32_t)(2 * k) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(h0[2 * k]), "=r"(h1[2 * k]), "=r"(h0[2 * k + 1]), "=r"(h1[2 * k + 1])
                 : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void ldTile128E8Raw(uint32_t (&e0)[8], uint32_t (&e1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ch = (uint32_t)(2 * k) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(e0[2 * k]), "=r"(e1[2 * k]), "=r"(e0[2 * k + 1]), "=r"(e1[2 * k + 1])
                 : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI uint32_t cvtE8Pair(uint32_t w, int hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)(hi ? (w >> 16) : w)));
  return r;
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
#endif
// Prepack F16 SwiGLU W1 [128][1024] + W2 [512][128] into one contiguous half[24][128][64] in ring order
__global__ void packF16RingK(const half* __restrict__ w1, const half* __restrict__ w2, half* __restrict__ dst) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 24 * 128 * 64) return;
  const int slot = idx >> 13, rem = idx & 8191, r = rem >> 6, c = rem & 63;
  const int j = slot / 3, h = slot - 3 * j;
  if (h < 2) {
    dst[idx] = w1[(size_t)(64 * (r >> 6) + c) * 1024 + (size_t)(h * 512 + 64 * j + (r & 63))];
  } else {
    dst[idx] = w2[(size_t)(64 * j + c) * 128 + (size_t)r];
  }
}
// Direct zero-sum shifted-LN (c = 0.25) pack for F16 SwiGLU ring: folds gmT/btT into W1 with zero extra allocation.
// Launch <<<1536, 128>>>: blocks 0..1023 fold W1 column n across k=0..127; blocks 1024..1535 copy W2 unchanged.
__global__ void packF16RingFoldK(const half* __restrict__ w1, const half* __restrict__ w2,
                                 const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (n >> 9)) * 8192 + (size_t)((k >> 6) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(a + delta);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}
// AB128 folded F16 ring: slot 3*j+0 holds k=0..63 [0.5*gate | up], slot 3*j+1 holds k=64..127 [0.5*gate | up], slot 3*j+2 holds W2.
__global__ void packF16RingFoldAbK(const half* __restrict__ w1, const half* __restrict__ w2,
                                   const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    const float val = (a + delta) * ((n < 512) ? 0.5f : 1.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (k >> 6)) * 8192 + (size_t)((n >> 9) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(val);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}
// w [N][K] f16 (kMajor) -> out [rows of rowBytes]: row (n0 + n) holds K e4m3 bytes of w[n][k0 + perm(k)] x scale, zero-padded
__global__ void packE8K(const half* w, uint8_t* out, float scale, int N, int K, int ldK, int k0, int rowBytes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * rowBytes) return;
  const int n = i / rowBytes, k = i % rowBytes;
  uint8_t v = 0;
  if (k < K) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * ldK + k0 + ch]) * scale);
    v = *reinterpret_cast<const uint8_t*>(&e);
  }
  out[i] = v;
}
__global__ void absMaxBitsK(const half* w, size_t n, int* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float a = fabsf(__half2float(w[i])); atomicMax(out, __float_as_int(a)); }
}
__global__ void goutAbsMaxFinK(const half* w, int n, unsigned* out) {
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = fabsf(__half2float(w[i]));
    m = v <= 65504.f ? fmaxf(m, v) : __int_as_float(0x7f800000);
  }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
inline bool goutE8On() {
  static const bool on = !(getenv("AF3_GOUT_E8") && !atoi(getenv("AF3_GOUT_E8")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
}
inline bool goutTrans3W1hOn() {
  static const bool on = !(getenv("AF3_GT3_W1H") && !atoi(getenv("AF3_GT3_W1H")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool goutTrans3F16AbOn() {
  static const bool on = !(getenv("AF3_GT3F16_AB128") && !atoi(getenv("AF3_GT3F16_AB128")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
// Pack a [128][128] K-major f16 weight into [128][128] e4m3 (packE8K K order) at power-of-two sw <= 448/max|w|.
// Returns {nullptr, 0.f} on capture cache miss or if any element is non-finite (caller falls back to f16).
inline std::pair<uint8_t*, float> packGoE8(const half* wKm) {
  static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : cache) if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM)); cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(wKm);
  if (it != cache.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return { nullptr, 0.f };
  static LF_TLS unsigned* dMx = nullptr;
  if (!dMx) CK(cudaMalloc(&dMx, 4));
  CK(cudaMemsetAsync(dMx, 0, 4, STREAM));
  goutAbsMaxFinK<<<1, 256, 0, STREAM>>>(wKm, 128 * 128, dMx);
  unsigned bits = 0u;
  CK(cudaMemcpyAsync(&bits, dMx, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx = 0.f; memcpy(&mx, &bits, 4);
  if (!std::isfinite(mx)) return cache[wKm] = { nullptr, 0.f };
  const float sw = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
  uint8_t* dst = nullptr;
  CK(cudaMalloc(&dst, 128 * 128));
  packE8K<<<64, 256, 0, STREAM>>>(wKm, dst, sw, 128, 128, 128, 0, 128);
  return cache[wKm] = { dst, sw };
}
template <bool RELU, typename PT = ParamsT, bool E8 = false, bool OPT = false, bool WPACK = false, bool FOLD = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = RELU ? 2 : 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  if (tid < gout90::C) {
    // (GT_ALU: E8's x16 into the transition LayerNorm's affine - exact)
    const float t16 = (GT_ALU && E8) ? 16.f : 1.f;
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    if constexpr (!FOLD) { sGmT[tid] = t16 * p.gmT[tid]; sBtT[tid] = t16 * p.btT[tid]; }
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
          bool isEdge = false;
          int ar = 0, b0 = 0;
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); }
            else { ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64; }
          } else {
            ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
          }
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if (lane == 0) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) {
              int ar, b0; edgeAt(p, t - p.bodyTiles, ar, b0);
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(dst + sl * 8192, &p.mxEdge, xFull, 64 * sl, b0, ar, xPol);
              continue;
            }
          }
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          tma3LoadHint(dst, &p.mx, xFull, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0, 0, xPol);
        }
      }
      }
    } else if (warp == 2 && lane == 0) {
      constexpr int NHW = E8 ? NHC / 2 : NHC;              // (E8: two hidden slices a step - 128 wide)
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHW, h = w % PER;
        const uint32_t dst = su(sW) + s * 16384;
        if constexpr (E8) {
          barExpect(wFull + s, 16384);
          if (h < PER - 1) tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
          continue;
        }
        if constexpr (WPACK) {
          barExpect(wFull + s, 16384);
          tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
          continue;
        }
        barExpect(wFull + s, 16384);
        if (h < PER - 1) {
          tma3(dst, &p.m1, wFull + s, 0, h * tr90::I + tr90::BH * j);
          tma3(dst + 8192, &p.m1, wFull + s, 64, h * tr90::I + tr90::BH * j);
        } else {
          tma3(dst, &p.m2, wFull + s, tr90::BH * j, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
  barWait(wRes, 0);
  uint32_t w = 0;
  GT_CLK_DECL;
  for (int it = 0; it < nIter; ++it) {
    GT_CLK_START;
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    bool isEdge = false;
    int ar = 0, b0 = 0;
    if constexpr (EDGE) {
      if (tUse >= p.bodyTiles) { isEdge = true; edgeAt(p, tUse - p.bodyTiles, ar, b0); }
      else { ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64; }
    } else {
      ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64;
    }
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    GT_CLK_MARK(0);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) -> gate = LN(pair) @ Wg
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];
    uint32_t y0[16], y1[16];
    if constexpr (GT_ALU) {
      // (one pass: the sums and the squares together, the normalise as two FMAs)
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT) {
        ldTile128(x0, x1, su(sPw), wiw, lane);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    } else {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
#if GT_XE
    // (astra e32a628: the gathered tile read while the gate product runs, and released before the wait - the next tile's TMA
    // starts under the sigmoids)
    barWait(xFull, it & 1);
    uint32_t px[16], py[16];
    if constexpr (OPT) {
      ldTile128(px, py, su(sXw), wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        px[nb] = r0[0]; py[nb] = r0[8 * 128 / 4];
      }
    }
    if constexpr (!OPT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(1);
    // ---- Phase 1b: gate sX into af[8][4], release xEmpty immediately, mmaRS with Wout
#if !GT_XE
    barWait(xFull, it & 1);
#endif
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (GT_ALU) {
      // (the gate in f16x2: a * sigmoid(v) = h + h * tanh(v / 2), h = a / 2)
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t v0, v1;
        if constexpr (OPT && !RELU) {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        } else {
          float2 qh = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          qh.x *= 0.5f; qh.y *= 0.5f;
          v0 = packH(fmaf(0.5f, acc[4 * nb], qh.x), fmaf(0.5f, acc[4 * nb + 1], qh.y));
          v1 = packH(fmaf(0.5f, acc[4 * nb + 2], qh.x), fmaf(0.5f, acc[4 * nb + 3], qh.y));
        }
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 hh = __float2half2_rn(0.5f);
#if GT_XE
        (void)r0;
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&px[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&py[nb]), hh);
#else
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(r0), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4), hh);
#endif
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    } else {
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
#if GT_XE
      (void)r0;
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&px[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&py[nb]));
#else
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
#endif
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
    }
#if !GT_XE
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(xEmpty);
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
#if GT_XE
    if constexpr (OPT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(2);
    // ---- Fused residual into sP + quad-lane LN2 straight into af[8][4] registers (zero sX writes, zero barSync!)
    uint32_t af8[4][4] = {};
    {
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
          q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
        }
      } else if constexpr (OPT && !E8 && !RELU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
        stTile128(su(sPw), y0, y1, wiw, lane);
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 b = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          uint32_t* r1 = r0 + 8 * 128 / 4;
          const uint32_t rx0 = *r0, rx1 = *r1;
          const uint32_t v0 = packB(bflo(rx0) + (acc[4 * nb] + b.x), bfhi(rx0) + (acc[4 * nb + 1] + b.y));
          const uint32_t v1 = packB(bflo(rx1) + (acc[4 * nb + 2] + b.x), bfhi(rx1) + (acc[4 * nb + 3] + b.y));
          *r0 = v0; *r1 = v1;
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      if constexpr (GT_ALU) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), n1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          float a0, a1, c0, c1;
          if constexpr (FOLD) {
            a0 = fmaf(bflo(y0[nb]), i0, n0); a1 = fmaf(bfhi(y0[nb]), i0, n0);
            c0 = fmaf(bflo(y1[nb]), i1, n1); c1 = fmaf(bfhi(y1[nb]), i1, n1);
          } else {
            const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
            a0 = fmaf(fmaf(bflo(y0[nb]), i0, n0), gm.x, bt.x); a1 = fmaf(fmaf(bfhi(y0[nb]), i0, n0), gm.y, bt.y);
            c0 = fmaf(fmaf(bflo(y1[nb]), i1, n1), gm.x, bt.x); c1 = fmaf(fmaf(bfhi(y1[nb]), i1, n1), gm.y, bt.y);
          }
          if constexpr (E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            af8[st][2 * hh] |= e8x2(a0, a1) << sh;
            af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
            af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
          }
        }
      } else {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(y0[nb]) - m0, b = bfhi(y0[nb]) - m0, c = bflo(y1[nb]) - m1, d = bfhi(y1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
        if constexpr (E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          af8[st][2 * hh] |= e8x2(16.f * fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), 16.f * fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y)) << sh;
          af8[st][2 * hh + 1] |= e8x2(16.f * fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), 16.f * fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y)) << sh;
        } else {
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y));
        }
      }
      }
    }

    GT_CLK_MARK(3);
    // ---- Phase 2: pairTransition off register A (af[8][4])
    float a[32], b[32];
    fenceF(acc);
    if constexpr (!E8) {                // (E8 never reads af again: fenced here and after the transition it held 32 dead
#pragma unroll                          // registers live through it - ptxas C7512, the wgmma chains serialised)
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    if constexpr (E8) {
      static_assert(!RELU, "the e4m3 transition is the SwiGLU form's");
      // Two hidden slices a step (128 wide): W1's halves are m64n128k32 chains off the LayerNormed pair's e4m3 registers,
      // the gated activation goes back to e4m3 registers at x4, W2 is one m64n128k32 chain over 128 hidden - four steps a
      // tile where the f16 form takes eight, every weight stage a full 16 KB
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
#if defined(KB_ABL) && KB_ABL == 8
      if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(af8[e][k]); atomicAdd(&GT_SAT[0], 64ull); atomicAdd(&GT_SAT[1], (unsigned long long)c); }
#endif
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      constexpr bool SPLIT_W2 = GT_HALF && EDGE;
      uint32_t hf8[SPLIT_W2 ? 2 : 4][4];
#pragma unroll 1
      for (int j = 0; GT_HALF && j < NHC / 2; ++j, w += 3) {
        // (GT_HALF: each 128-wide hidden step as two 64-wide halves, m64n64k32 - a2/b2 at 32 registers each, so the step's
        // live set fits under setmaxnreg's 240; on the EDGE specialization, split W2 overlaps W2_lo behind half(1)'s W1 + tanh)
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384), d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        auto half = [&](auto HF) {
          constexpr int H = decltype(HF)::value, O = H * 8192;
          float a2[32], b2[32];
          if constexpr (GT_PP) {          // (group 0 opens each tile's first half unasked; every other turn waits for the other group)
            if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
          }
          wgFence();
          mma64e8z<O>(a2, af8[0], lo1, hi1); mma64e8<O + 32>(a2, af8[1], lo1, hi1); mma64e8<O + 64>(a2, af8[2], lo1, hi1); mma64e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma64e8z<O>(b2, af8[0], lo2, hi2); mma64e8<O + 32>(b2, af8[1], lo2, hi2); mma64e8<O + 64>(b2, af8[2], lo2, hi2); mma64e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          if constexpr (GT_PP) {          // (group 1's last turn of the tile hands nothing on: both barriers empty for the next tile)
            if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
          }
          wgWait1();
          fenceF(a2);
          if constexpr (SPLIT_W2) {
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
          }
          if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          if constexpr (OPT && H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
#pragma unroll
          for (int e = 0; e < 32; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (H == 1) { __syncwarp(); if (lane == 0) { if constexpr (!OPT) barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            constexpr int dstSl = SPLIT_W2 ? 0 : (2 * H);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
              hf8[dstSl + sl][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                                        (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
              hf8[dstSl + sl][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                            (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
            }
          }
          if constexpr (SPLIT_W2) {
            fenceR4(hf8[0]); fenceR4(hf8[1]);
            if constexpr (H == 0) {
              barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
              wgFence();
              downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            } else {
              wgFence();
              mma128e8<64, 1>(acc, hf8[0], lo3, hi3); mma128e8<96, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            }
          }
        };
        half(std::integral_constant<int, 0>{});
        half(std::integral_constant<int, 1>{});
        if constexpr (!SPLIT_W2) {
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          wgFence();
          downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
          mma128e8<64, 1>(acc, hf8[2], lo3, hi3); mma128e8<96, 1>(acc, hf8[3], lo3, hi3);
          wgCommit();
#pragma unroll
          for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
        }
      }
#pragma unroll 1
      for (int j = 0; !GT_HALF && j < NHC / 2; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        float a2[64], b2[64];
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d1 = desc(sWu + s1 * 16384); const uint32_t lo = (uint32_t)d1, hi = (uint32_t)(d1 >> 32);
          mma128e8<0, 0>(a2, af8[0], lo, hi); mma128e8<32, 1>(a2, af8[1], lo, hi); mma128e8<64, 1>(a2, af8[2], lo, hi); mma128e8<96, 1>(a2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();                      // (the last step's down chain retired: its hf8 registers free before b2's 64 land)
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d2 = desc(sWu + s2 * 16384); const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
          mma128e8<0, 0>(b2, af8[0], lo, hi); mma128e8<32, 1>(b2, af8[1], lo, hi); mma128e8<64, 1>(b2, af8[2], lo, hi); mma128e8<96, 1>(b2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();
        fenceF(a2);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
        for (int e = 0; e < 64; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
        wgWait0();
        fenceF(b2);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf8[4][4];                                  // (the gated activation at x4, e4m3, in the fragment's order)
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 4 * st + 2 * hh, c1 = c0 + 1;
            hf8[st][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                              (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[st][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                  (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
        }
#if defined(KB_ABL) && KB_ABL == 8
        if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(hf8[e][k]); atomicAdd(&GT_SAT[2], 64ull); atomicAdd(&GT_SAT[3], (unsigned long long)c); }
#endif
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d3 = desc(sWu + s3 * 16384); const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirstE8<0>(acc, hf8[0], lo, hi, j); mma128e8<32, 1>(acc, hf8[1], lo, hi); mma128e8<64, 1>(acc, hf8[2], lo, hi); mma128e8<96, 1>(acc, hf8[3], lo, hi); }
        wgCommit();
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
      }
      wgWait0();
      fenceF(acc);
      if constexpr (SPLIT_W2) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        wgWait0();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
          hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
          hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
          hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
      const bool hacc = OPT && p.hacc;                // (the folds' arm only: the !OPT forms keep their f32 chains)
#pragma unroll 1
      for (int j = 0; hacc && j < NHC; ++j, w += 3) {
        uint32_t ah[16], bh[16];
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {   // (group 0 opens each tile unasked; group 1's last step hands nothing on)
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64h(ah, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(bh, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceR16(ah);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        uint32_t sh[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h, t;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
        wgWait0();
        fenceR16(bh);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
#pragma unroll 1
      for (int j = 0; !hacc && j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {   // (group 0 opens each tile unasked; group 1's last step hands nothing on)
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        float sl[32];
        uint32_t sh[16];
        if (OPT || p.pk) {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h = packH(0.5f * a[2 * e], 0.5f * a[2 * e + 1]), t;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
        } else {
#pragma unroll
          for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
        }
        wgWait0();
        fenceF(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
        if (OPT || p.pk) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(packH(b[2 * e2], b[2 * e2 + 1])));
            }
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int c0 = 2 * s, c1 = 2 * s + 1;
            hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    wgWait0();
    fenceF(acc);
    if constexpr (!E8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    GT_CLK_MARK(4);
    if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        y0[nb] = packB(bflo(y0[nb]) + acc[4 * nb],     bfhi(y0[nb]) + acc[4 * nb + 1]);
        y1[nb] = packB(bflo(y1[nb]) + acc[4 * nb + 2], bfhi(y1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), y0, y1, wiw, lane);
    } else if constexpr (OPT && !E8 && !RELU) {
      uint32_t res0[16], res1[16];
      ldTile128(res0, res1, su(sPw), wiw, lane);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        res0[nb] = packB(bflo(res0[nb]) + acc[4 * nb],     bfhi(res0[nb]) + acc[4 * nb + 1]);
        res1[nb] = packB(bflo(res1[nb]) + acc[4 * nb + 2], bfhi(res1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), res0, res1, wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t rx0 = *r0, rx1 = *r1;
        float2 b2 = make_float2(0.f, 0.f);
        if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
        *r0 = packB(bflo(rx0) + (acc[4 * nb] + b2.x), bfhi(rx0) + (acc[4 * nb + 1] + b2.y));
        *r1 = packB(bflo(rx1) + (acc[4 * nb + 2] + b2.x), bfhi(rx1) + (acc[4 * nb + 3] + b2.y));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    GT_CLK_MARK(5);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (fable) goutTrans3K / goutTrans3F16K: the narrow last round. Taken where the card is not on its power cap (a narrow item still
// takes a whole pass of W1: more passes in all, which is joules on a capped card - the 600+ tail-wave tests of 12-20 were flat or
// worse) and where the longest block loses at least one warpgroup pass (last items of 1 or 2 tiles; with 3-tile last items the
// rounds are the stock ones and only passes are added). AF3_GT3_NARROW=0: off, =2: at every size, =3: without the second rule
inline bool gt3Narrow(int tiles, int sms) {
  static const int env = getenv("AF3_GT3_NARROW") ? atoi(getenv("AF3_GT3_NARROW")) : 1;
  if (env == 0 || tiles <= 0) return false;
  if (env == 2) return true;
  const int grid = std::min((tiles + 2) / 3, sms);
  const int rem = tiles % (3 * grid), maxLast = (rem + grid - 1) / grid;
  return tiles < 3000 && (env == 3 || (rem > 0 && maxLast <= 2));
}
// ---- goutTrans3K (claude, AF3_GT3=1): goutTrans90K's E8 + OPT + GT_ALU form on THREE consumer warpgroups. One weight pass
// serves 192 positions (261 tokens: 3 passes of the transition's weights instead of 5). Each consumer owns two 16 KB slabs: P (its
// pair tile, read for LayerNorm 1 and again for the residual, then released to the next tile's load, which runs under the whole
// transition) and XY (the gathered tile X, then the residual y through the transition, then the stored output). W1 runs in
// quarters (m64n32k32, 16 + 16 accumulators) with one W2 k32 step each, so no product phase holds the pair in registers and the
// consumers fit setmaxnreg 160 (512 threads, a producer warpgroup at 24). The products in goutTrans90K's order (byte-identical).
struct LayT3 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, X8_TILE = 8192, NSLOT = 4, PSLOT = 1;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, X_O = XY_O, OUT_O = XY_O, Y1_O = XY_O, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, W2_O = WR_O, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K shared memory");
};
// (#287, ChatGPT/Gemini: when GO_E8 && AB, Wout (16K) + Wg (16K) leave 32K unused in LayT3; pack Wout(16K)+Wg(16K)+
//  2-slot W1 ring(32K)+full 64K resident W2(64K) inside the same 231,528 B SMEM. Warp 3 loads W2 once into readyW2 so
//  the first X prefetch is not delayed; warp 2 streams only W1 (8 vs 12 TMAs/triple, -33% weight TMA & barriers).)
struct LayT3W2 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, X8_TILE = 8192, NSLOT = 2, PSLOT = 1;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, X_O = XY_O, OUT_O = XY_O, Y1_O = XY_O, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K W2RES shared memory");
};
// (Wave 8 Strike T2: 2-slot 32 KB sP ring + decoupled 8 KB sX prefetch (producer warp 1) + 16 KB sOut TMA store slab +
//  24 KB sY1 residual-hi staging (y0 kept in GPRs) + 3-slot 48 KB W1 lookahead ring + 64 KB resident W2, 231,584 B <= 232,448 B.)
struct LayT3W2_3 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, X8_TILE = 8192, NSLOT = 3, PSLOT = 2;
  static constexpr int P_O = 0, X_O = P_O + PSLOT * HTILE, OUT_O = X_O + X8_TILE, Y1_O = OUT_O + HTILE, XY_O = OUT_O;
  static constexpr int WOUT_O = Y1_O + NCWG * X8_TILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 1 + NCWG + PSLOT + 2 * NSLOT + 2) * 8 + 24; // 231,584 B
  static_assert(SMEM <= 232448, "goutTrans3K FAST3 shared memory");
};
// (Wave 7 Strike 7B: 5-slot weight ring (80 KB, 2 full lookahead slots over PER=3) + producer-warp-1 16 KB sX ring +
//  decoupled 16 KB sOut epilogue store slab for goutTrans3F16K<PT, true, true, false, true, true>, 230,560 B <= 232,448 B.)
struct LayT3F16_5 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 5;
  static constexpr int P_O = 0, X_O = NCWG * HTILE, OUT_O = X_O + HTILE, XY_O = X_O;
  static constexpr int WOUT_O = OUT_O + HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 2 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 1 + 2 + 2 * NSLOT + 1) * 8 + 32; // 230,560 B
  static_assert(SMEM <= 232448, "goutTrans3F16K FAST5 shared memory");
};
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma32e8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma32e8z(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif
// (shared reads the compiler may not hoist out of the tile loop or above a wait)
TR90_DEVI uint32_t lds32(const uint32_t* p) {
  uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v;
}
TR90_DEVI float2 ldsF2(const float* p) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
  return v;
}
// (AB: W1 from m1p, a quarter's gate and up in ONE m64n64k32 chain - half the n32 instructions, whose floor is 13.5 ns
// against 18 for n64 - at the same 32 registers; the tanh no longer overlaps the up product)
// #433 (ChatGPT): a row's moments over a lane's 16 packed bf16 pairs as two packed bf16x2 chains (even / odd nb: HADD2 for the
// sum, HFMA2 for the sum of squares, 8 terms a chain), widened to f32 and combined; the shuffles, mean, variance and rsqrt stay
// f32. 8-bit level 2 only (goutTrans3K: GH200 R2 trunk -0.45% at 1,000 and 1,400; bf16 RN unit roundoff 2^-8, accumulated over 8
// terms; HADD2 lowers to a BF16 HFMA2). The uncentred variance fails when a row's |mean| is large against its sd (Fable's simulation:
// rstd error 0.4% rms at |mean| / sd = 2, 9% at 10): the kernel recomputes a warp's moments in f32 when any of its rows has
// mean^2 > 2 var. Retries and held frames (PV_HACC_OFF / HOLD) take the f32 moments.
__device__ __forceinline__ void bfMoments16(const uint32_t (&x)[16], float& s, float& q) {
  __nv_bfloat162 sa = __float2bfloat162_rn(0.f), sb = sa, qa = sa, qb = sa;
#pragma unroll
  for (int nb = 0; nb < 16; nb += 2) {
    const __nv_bfloat162 u = *reinterpret_cast<const __nv_bfloat162*>(&x[nb]), w = *reinterpret_cast<const __nv_bfloat162*>(&x[nb + 1]);
    sa = __hadd2(sa, u); qa = __hfma2(u, u, qa); sb = __hadd2(sb, w); qb = __hfma2(w, w, qb);
  }
  const float2 s1 = __bfloat1622float2(sa), s2 = __bfloat1622float2(sb), q1 = __bfloat1622float2(qa), q2 = __bfloat1622float2(qb);
  s = (s1.x + s1.y) + (s2.x + s2.y); q = (q1.x + q1.y) + (q2.x + q2.y);
}
template <typename PT, bool AB = false, bool GO_E8 = false, bool W1H = false, bool W2RES = false, bool FAST3 = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3K(const __grid_constant__ PT p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  static_assert(!W2RES || (GO_E8 && AB), "goutTrans3K W2RES requires GO_E8 && AB");
  static_assert(!FAST3 || (GO_E8 && AB && W1H && W2RES), "goutTrans3K FAST3 requires GO_E8 && AB && W1H && W2RES");
  using L = std::conditional_t<FAST3, LayT3W2_3, std::conditional_t<W2RES, LayT3W2, LayT3>>;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2, PER = 3;     // (four 128-wide hidden steps a tile: W1 gate, W1 up, W2)
  static_assert(!W2RES || (NHW & 1) == 0, "goutTrans3K W2RES phase assumes even NHW");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = FAST3 ? (bars + L::NCWG) : nullptr;
  uint64_t *pFull = bars + L::NCWG + (FAST3 ? 1 : 0);
  uint64_t *pEmpty = pFull + (FAST3 ? L::NCWG : 1);
  uint64_t *wFull = pEmpty + L::PSLOT, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  // (fable, idle-SM census 12-20: with the triples dealt bid, bid + grid, ... the last, partial round runs on SOME blocks at full
  //  width while the others are done - 200 tokens: 650 tiles = 217 triples on 132 blocks, 85 blocks two triples, 47 one, and the
  //  kernel waits for the 85. p.narrow: the tiles left after the rounds every block can fill go to ALL blocks as one narrower
  //  last item (base or base + 1 tiles, 0..3; 200: 122 blocks two tiles, 10 one; 400: 124 blocks one tile), whose idle warpgroups
  //  keep the barrier protocol and skip the loads, products and store. The same tiles, each computed once by the same code: the
  //  same bytes. A pass with one tile costs ~0.58 of a full one, with two ~0.83. Only this instance's barrier walk is mirrored.)
  constexpr bool NARROW_OK = GO_E8 && AB && W1H && W2RES;
  struct Sched {
    int stride, first, narFull, narLast, narT0, nIter;
    bool nar;
    __device__ __forceinline__ int tileAt(int it, int c, int tiles, bool& valid) const {
      int t;
      if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
      else { t = L::NCWG * (first + it * stride) + c; valid = t < tiles; }
      return min(t, tiles - 1);
    }
  };
  auto makeSched = [&]() __attribute__((always_inline)) {
    const uint32_t strideU = gridDim.x, firstU = blockIdx.x;
    const bool narB = NARROW_OK && p.narrow != 0;
    const uint32_t tilesU = (uint32_t)p.tiles, pairsU = (uint32_t)p.pairs;
    const uint32_t narFullU = narB ? (tilesU / ((uint32_t)L::NCWG * strideU)) : 0u;
    const uint32_t narRemU = tilesU - narFullU * (uint32_t)L::NCWG * strideU;
    const uint32_t narBaseU = narRemU / strideU, narExtraU = narRemU - narBaseU * strideU;
    const uint32_t narLastU = narBaseU + (firstU < narExtraU ? 1u : 0u);
    const uint32_t narT0U = narFullU * (uint32_t)L::NCWG * strideU + firstU * narBaseU + (firstU < narExtraU ? firstU : narExtraU);
    const int nIt = (int)(narB ? (narFullU + (narLastU > 0u ? 1u : 0u))
                               : (firstU < pairsU ? (pairsU - firstU + strideU - 1u) / strideU : 0u));
    return Sched{(int)strideU, (int)firstU, (int)narFullU, (int)narLastU, (int)narT0U, nIt, narB};
  };

  if (tid < gout90::C) {
    const float gSc = GO_E8 ? 4.f : 1.f;
    const float tSc = W1H ? 2.f : 16.f;
    sGmG[tid] = gSc * p.gmG[tid]; sBtG[tid] = gSc * p.btG[tid];
    sGmT[tid] = tSc * p.gmT[tid]; sBtT[tid] = tSc * p.btT[tid];       // (GT_ALU: E8's x16, or x2 for W1H f16-accum headroom)
  }
  if (tid == 0) {
    if constexpr (FAST3) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   "prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n"
                   :: "l"(&p.mx), "l"(&p.mp), "l"(&p.mw), "l"(&p.mwg), "l"(&p.m1p), "l"(&p.m2e));
      if constexpr (EDGE) {
        asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mxEdge), "l"(&p.mpEdge));
      }
    }
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    if constexpr (FAST3) {
      barInit(xEmpty, 4);
      for (int c = 0; c < L::NCWG; ++c) barInit(pFull + c, 1);
      for (int s = 0; s < L::PSLOT; ++s) barInit(pEmpty + s, 4);
    } else {
      barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    if constexpr (W2RES) barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wRes, 32768);
      if constexpr (FAST3) {
        const uint64_t wPol = goutPairOutPol(0, 1.0f);
        tma3LoadHint(su(sWout), &p.mw, wRes, 0, 0, 0, wPol);
        tma3LoadHint(su(sWg), &p.mwg, wRes, 0, 0, 0, wPol);
      } else {
        tma3(su(sWout), &p.mw, wRes, 0, 0);
        tma3(su(sWg), &p.mwg, wRes, 0, 0);
      }
    } else {
      barExpect(wRes, 65536);
      tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
      tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
    }
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const Sched sc = makeSched();
    const int nIter = sc.nIter;
    const bool nar = sc.nar;
    auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) { return sc.tileAt(it, c, p.tiles, valid); };
    if (warp == 0 && lane == 0) {                       // the pair tiles: 2-slot 32 KB ring (FAST3) or three a pass
      if constexpr (FAST3) {
        const uint64_t pInPol = p.tiles > 2048 ? goutEvictFirstPol() : goutL2Pol(0);
        uint32_t pSlot = 0;
        for (int it = 0; it < nIter; ++it) {
#pragma unroll
          for (int c = 0; c < L::NCWG; ++c) {
            bool valid; const int t = tileAt(it, c, valid);
            if (!nar) valid = true;
            if (!valid) continue;
            const int ps = (int)(pSlot & 1u);
            if (pSlot >= 2u) barWait(pEmpty + ps, ((pSlot - 2u) >> 1) & 1u);
            barExpect(pFull + c, L::HTILE);
            const uint32_t dst = su(smem + L::P_O) + (uint32_t)(ps * L::HTILE);
            bool isEdge; int ar = 0, b0 = 0;
            tileOf(t, isEdge, ar, b0);
            if constexpr (EDGE) {
              if (isEdge) {
                if (p.tr) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (r >= p.er) break;
#pragma unroll
                    for (int sl = 0; sl < 2; ++sl)
                      tma3LoadHint(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), &p.mpEdge, pFull + c, 64 * sl, p.a0 + ar + r, b0, pInPol);
                  }
                } else {
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    tma3LoadHint(dst + sl * 8192, &p.mpEdge, pFull + c, 64 * sl, b0, p.a0 + ar, pInPol);
                }
                ++pSlot;
                continue;
              }
            }
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3LoadHint(dst + sl * 8192, &p.mp, pFull + c, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pInPol);
            ++pSlot;
          }
        }
      } else {
        for (int it = 0; it < nIter; ++it) {
          if (it >= 1) barWait(pEmpty, (it - 1) & 1);
          bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
          for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
          barExpect(pFull, nv * L::HTILE);             // (narrow: a warpgroup without a tile has no pair slab to fill)
#pragma unroll
          for (int c = 0; c < L::NCWG; ++c) {
            if (!pv[c]) continue;
            const int t = pt[c];
            const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
            bool isEdge; int ar = 0, b0 = 0;
            tileOf(t, isEdge, ar, b0);
            if constexpr (EDGE) {
              if (isEdge) {
                if (p.tr) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (r >= p.er) break;
#pragma unroll
                    for (int sl = 0; sl < 2; ++sl)
                      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                   :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                  }
                } else {
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
                }
                continue;
              }
            }
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                           :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
          }
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if constexpr (FAST3) {
        if (lane == 0) {
          const uint64_t xPol = goutL2Pol(p.xProp);
          const uint32_t uX = su(smem + L::X_O);
          const int nSl = p.x8 ? 1 : 2;
          uint32_t xSlot = 0;
          for (int it = 0; it < nIter; ++it) {
#pragma unroll
            for (int c = 0; c < L::NCWG; ++c) {
              bool valid; const int t = tileAt(it, c, valid);
              if (!nar) valid = true;
              if (!valid) continue;
              bool isEdge; int ar = 0, b0 = 0;
              tileOf(t, isEdge, ar, b0);
              for (int sl = 0; sl < nSl; ++sl) {
                if (xSlot > 0u) barWait(xEmpty, (xSlot - 1u) & 1u);
                barExpect(xFull + c, L::X8_TILE);
                bool done = false;
                if constexpr (EDGE) {
                  if (isEdge) {
                    tma3LoadHint(uX, &p.mxEdge, xFull + c, 64 * sl, b0, ar, xPol);
                    done = true;
                  }
                }
                if (!done) tma3LoadHint(uX, &p.mx, xFull + c, 64 * sl, ar * p.n + b0, 0, xPol);
                ++xSlot;
              }
            }
          }
        }
      }
    } else if (warp == 2 && lane == 0) {                // the transition's weights: W1 gate, W1 up, (and W2 when !W2RES)
      if constexpr (FAST3) {
        const uint64_t wPol = goutPairOutPol(0, 1.0f);
        const uint32_t totalW1 = (uint32_t)nIter * (2 * NHW);
        const uint32_t wr0 = su(smem + L::WR_O);
        int ws = 0, w8 = 0; uint32_t eph = 0u;
        for (uint32_t w = 0; w < totalW1; ++w) {
          if (w >= (uint32_t)L::NSLOT) { barWait(wEmpty + ws, (eph >> ws) & 1u); eph ^= (1u << ws); }
          barExpect(wFull + ws, 16384);
          tma3LoadHint(wr0 + (uint32_t)ws * 16384u, &p.m1p, wFull + ws, 0, w8 * 128, 0, wPol);
          if (++ws == L::NSLOT) ws = 0;
          if (++w8 == 2 * NHW) w8 = 0;
        }
      } else if constexpr (W2RES) {
        const uint32_t totalJ = (uint32_t)nIter * NHW;
        const uint32_t wr0 = su(smem + L::WR_O);
        for (uint32_t u = 0; u < totalJ; ++u) {
          const int j = (int)(u % NHW);
          const uint32_t phE = (u - 1u) & 1u;
          if (u > 0) barWait(wEmpty + 0, phE);
          barExpect(wFull + 0, 16384);
          tma3(wr0, &p.m1p, wFull + 0, 0, 256 * j);
          if (u > 0) barWait(wEmpty + 1, phE);
          barExpect(wFull + 1, 16384);
          tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * j + 128);
        }
      } else {
        const uint32_t total = (uint32_t)nIter * NHW * PER;
        for (uint32_t w = 0; w < total; ++w) {
          const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
          if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
          const int j = (w / PER) % NHW, h = w % PER;
          const uint32_t dst = su(smem + L::WR_O) + s * 16384;
          barExpect(wFull + s, 16384);
          if (h < PER - 1) {
            if constexpr (AB) tma3(dst, &p.m1p, wFull + s, 0, 256 * j + 128 * h);
            else tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          } else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
        }
      }
    } else if constexpr (W2RES) {
      if (warp == 3 && lane == 0 && nIter > 0) {
        barExpect(readyW2, 65536);
        const uint32_t dstW2 = su(smem + L::W2_O);
        if constexpr (FAST3) {
          const uint64_t wPol = goutPairOutPol(0, 1.0f);
#pragma unroll
          for (int j = 0; j < NHW; ++j) tma3LoadHint(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j, 0, wPol);
        } else {
#pragma unroll
          for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const Sched sc = makeSched();
  const int nIter = sc.nIter;
  const bool nar = sc.nar;
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) { return sc.tileAt(it, c, p.tiles, valid); };
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t pOutKeepPol = FAST3 ? goutPairOutPol(p.pOutProp, p.pOutFrac) : 0ull;
  const uint64_t pOutStreamPol = FAST3 ? goutEvictFirstPol() : 0ull;
  if (!FAST3 && elect && p.prePair) PDL_WAIT();         // (this thread loads the gathered tile when !FAST3)
  barWait(wRes, 0);
  uint32_t w = 0;
  int ws = 0; uint32_t wph = 0u;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (a warpgroup without a tile in the block's last item: every wait and every arrival of the item below, in its order, and
        //  nothing else - no X load (xFull + cw is not used again: this is the block's last item), no products, no store)
        if constexpr (FAST3) {
          const int nextCwI = (cw == 2) ? 0 : (cw + 1);
#pragma unroll 1
          for (int j = 0; j < NHW; ++j) {
            const int s1 = ws; const uint32_t p1 = (wph >> s1) & 1u; wph ^= (1u << s1);
            const int s2 = (s1 + 1 == L::NSLOT) ? 0 : (s1 + 1); const uint32_t p2 = (wph >> s2) & 1u; wph ^= (1u << s2);
            ws = (s2 + 1 == L::NSLOT) ? 0 : (s2 + 1);
            barWait(wFull + s1, p1);
            if (it == 0 && j == 0) barWait(readyW2, 0);
            barWait(wFull + s2, p2);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + s1);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + s2);
          }
          if (cw > 0 || it > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(7 + cw) : "memory");
          barSync(1 + cw);
          if (cw != 2 || it + 1 < nIter) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(7 + nextCwI) : "memory");
          continue;
        } else {
          barWait(pFull, it & 1);
          __syncwarp();
          if (lane == 0) barArrive(pEmpty);
#pragma unroll 1
          for (int j = 0; j < NHW; ++j) {
            barWait(wFull + 0, (uint32_t)(j & 1));
            if (it == 0 && j == 0) barWait(readyW2, 0);
            barWait(wFull + 1, (uint32_t)(j & 1));
            __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
          }
          barSync(1 + cw);
          continue;
        }
      }
    }
    // (everything a lane derives from its coordinates is recomputed a tile, not held live through it)
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const int ps = FAST3 ? ((it + cw) & 1) : cw;
    uint8_t* sPw = smem + L::P_O + ps * L::HTILE;
    uint8_t* sXw = FAST3 ? (smem + L::X_O) : (smem + L::XY_O + cw * L::HTILE);
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if constexpr (!FAST3) {
      if (elect) {                                     // the gathered tile into XY, once the last tile's store has read it
        const uint64_t xPol = goutL2Pol(p.xProp);
        bool isEdge; int ar = 0, b0 = 0;
        tileOf(tIdx, isEdge, ar, b0);
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (GO_E8 && p.x8) {
          barExpect(xFull + cw, 8192);
          bool done = false;
          if constexpr (EDGE) {
            if (isEdge) {
              tma3LoadHint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
              done = true;
            }
          }
          if (!done) tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        } else {
          barExpect(xFull + cw, L::HTILE);
          bool done = false;
          if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
              done = true;
            }
          }
          if (!done) {
            tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
            tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
          }
        }
      }
    }
    // ---- Phase 1a: LayerNorm 1 of the pair, the gate product
    if constexpr (FAST3) barWait(pFull + cw, it & 1);
    else                 barWait(pFull, it & 1);
    constexpr bool KEEP_P8 = (GO_E8 && W1H && W2RES);
    uint32_t af[8][4];
    uint32_t go8[4][4];
    uint32_t y0[KEEP_P8 ? 16 : 1], y1[KEEP_P8 ? 16 : 1];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      if constexpr (KEEP_P8) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(FAST3 ? (pEmpty + ps) : pEmpty);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { y0[nb] = x0[nb]; y1[nb] = x1[nb]; }
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if (p.bfStats) { bfMoments16(x0, s0, q0); bfMoments16(x1, s1, q1); } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      if (p.bfStats) {   // (#433 guard: a row whose mean is large against its spread loses the uncentred bf16 variance - recompute the warp in f32)
        const float a0 = s0 * (1.f / gout90::C), a1 = s1 * (1.f / gout90::C);
        const float v0 = fmaf(q0, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q1, 1.f / gout90::C, -a1 * a1);
        if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
          s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
            s0 += a + b; s1 += c + d;
            q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
          }
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
          q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
          q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        }
      }
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
      if constexpr (GO_E8) {
        int qG = lane & 3;
        asm volatile("" : "+r"(qG));
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nb0 = 4 * st + 2 * hh, nb1 = nb0 + 1;
            uint32_t w00 = x0[nb0], w10 = x1[nb0], w01 = x0[nb1], w11 = x1[nb1];
            asm volatile("" : "+r"(w00), "+r"(w10), "+r"(w01), "+r"(w11));
            const float2 gm0 = ldsF2(sGmG + 8 * nb0 + 2 * qG), bt0 = ldsF2(sBtG + 8 * nb0 + 2 * qG);
            const float2 gm1 = ldsF2(sGmG + 8 * nb1 + 2 * qG), bt1 = ldsF2(sBtG + 8 * nb1 + 2 * qG);
            const uint32_t lo0 = e8x2(fmaf(fmaf(bflo(w00), i0, n0), gm0.x, bt0.x), fmaf(fmaf(bfhi(w00), i0, n0), gm0.y, bt0.y));
            const uint32_t lo1 = e8x2(fmaf(fmaf(bflo(w10), i1, n1), gm0.x, bt0.x), fmaf(fmaf(bfhi(w10), i1, n1), gm0.y, bt0.y));
            const uint32_t hi0 = e8x2(fmaf(fmaf(bflo(w01), i0, n0), gm1.x, bt1.x), fmaf(fmaf(bfhi(w01), i0, n0), gm1.y, bt1.y));
            const uint32_t hi1 = e8x2(fmaf(fmaf(bflo(w11), i1, n1), gm1.x, bt1.x), fmaf(fmaf(bfhi(w11), i1, n1), gm1.y, bt1.y));
            go8[st][2 * hh]     = lo0 | (hi0 << 16);
            go8[st][2 * hh + 1] = lo1 | (hi1 << 16);
          }
          if (st == 1) __syncwarp();
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    }
    float acc[64];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(acc, go8, desc(su(sWg)));
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    // ---- Phase 1b: gate the gathered tile (read from XY via ldTile128 / ldTile128E8Raw), Wout
    if constexpr (GO_E8) {
      // Pack + tanh 64 f32 gate accumulators -> 32 f16x2 BEFORE barWait(xFull) (-32 live regs across load).
      uint32_t th0[16], th1[16];
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = packH(p.e8hg * acc[4 * nb],     p.e8hg * acc[4 * nb + 1]);
        const uint32_t v1 = packH(p.e8hg * acc[4 * nb + 2], p.e8hg * acc[4 * nb + 3]);
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th0[nb]) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th1[nb]) : "r"(v1));
      }
      if (p.x8) {
        barWait(xFull + cw, it & 1);
        uint32_t e0[8], e1[8];
        ldTile128E8Raw(e0, e1, uXw, wiw, ln);
        if constexpr (FAST3) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (ln == 0) barArrive(xEmpty);
        }
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
          const int nb0 = 2 * p2, nb1 = nb0 + 1;
          uint32_t g00, g10, g01, g11;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g00) : "r"(cvtE8Pair(e0[p2], 0)), "r"(th0[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g10) : "r"(cvtE8Pair(e1[p2], 0)), "r"(th1[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g01) : "r"(cvtE8Pair(e0[p2], 1)), "r"(th0[nb1]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g11) : "r"(cvtE8Pair(e1[p2], 1)), "r"(th1[nb1]));
          go8[p2 >> 1][2 * (p2 & 1)]     = e8x2h(g00) | (e8x2h(g01) << 16);
          go8[p2 >> 1][2 * (p2 & 1) + 1] = e8x2h(g10) | (e8x2h(g11) << 16);
        }
      } else if constexpr (FAST3) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          barWait(xFull + cw, (uint32_t)sl);
          uint32_t ha[8], hb[8];
          ldTile64(ha, hb, uXw, wiw, ln);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (ln == 0) barArrive(xEmpty);
#pragma unroll
          for (int p2 = 0; p2 < 4; ++p2) {
            const int nb0 = 8 * sl + 2 * p2, nb1 = nb0 + 1;
            uint32_t g00, g10, g01, g11;
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g00) : "r"(ha[2 * p2]),     "r"(th0[nb0]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g10) : "r"(hb[2 * p2]),     "r"(th1[nb0]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g01) : "r"(ha[2 * p2 + 1]), "r"(th0[nb1]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g11) : "r"(hb[2 * p2 + 1]), "r"(th1[nb1]));
            go8[2 * sl + (p2 >> 1)][2 * (p2 & 1)]     = e8x2h(g00) | (e8x2h(g01) << 16);
            go8[2 * sl + (p2 >> 1)][2 * (p2 & 1) + 1] = e8x2h(g10) | (e8x2h(g11) << 16);
          }
        }
      } else {
        barWait(xFull + cw, it & 1);
        uint32_t xa[16], xb[16];
        ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
          const int nb0 = 2 * p2, nb1 = nb0 + 1;
          uint32_t g00, g10, g01, g11;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g00) : "r"(xa[nb0]), "r"(th0[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g10) : "r"(xb[nb0]), "r"(th1[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g01) : "r"(xa[nb1]), "r"(th0[nb1]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g11) : "r"(xb[nb1]), "r"(th1[nb1]));
          go8[p2 >> 1][2 * (p2 & 1)]     = e8x2h(g00) | (e8x2h(g01) << 16);
          go8[p2 >> 1][2 * (p2 & 1) + 1] = e8x2h(g10) | (e8x2h(g11) << 16);
        }
      }
    } else {
      barWait(xFull + cw, it & 1);
      uint32_t xa[16], xb[16];
      ldTile128(xa, xb, uXw, wiw, ln);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
        const uint32_t v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), __float2half2_rn(0.5f));
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), __float2half2_rn(0.5f));
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    }
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(acc, go8, desc(su(sWout)));
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    // ---- the residual: the pair again from its slab (or kept in y0/y1), y into XY/sY1, LayerNorm 2 into e4m3 at x16
    uint32_t af8[4][4];
    {
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (generic reads before the next tile's TMA overwrite)
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if (p.bfStats) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = GO_E8 ? packB(fmaf(acc[4 * nb], p.e8io, bflo(x0[nb])),     fmaf(acc[4 * nb + 1], p.e8io, bfhi(x0[nb])))
                                  : packB(bflo(x0[nb]) + acc[4 * nb],                  bfhi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = GO_E8 ? packB(fmaf(acc[4 * nb + 2], p.e8io, bflo(x1[nb])), fmaf(acc[4 * nb + 3], p.e8io, bfhi(x1[nb])))
                                  : packB(bflo(x1[nb]) + acc[4 * nb + 2],              bfhi(x1[nb]) + acc[4 * nb + 3]);
        x0[nb] = v0; x1[nb] = v1;
      }
      bfMoments16(x0, s0, q0); bfMoments16(x1, s1, q1);
      } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = GO_E8 ? packB(fmaf(acc[4 * nb], p.e8io, bflo(x0[nb])),     fmaf(acc[4 * nb + 1], p.e8io, bfhi(x0[nb])))
                                  : packB(bflo(x0[nb]) + acc[4 * nb],                  bfhi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = GO_E8 ? packB(fmaf(acc[4 * nb + 2], p.e8io, bflo(x1[nb])), fmaf(acc[4 * nb + 3], p.e8io, bfhi(x1[nb])))
                                  : packB(bflo(x1[nb]) + acc[4 * nb + 2],              bfhi(x1[nb]) + acc[4 * nb + 3]);
        x0[nb] = v0; x1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
      }
      if constexpr (FAST3) {
        uint32_t* sYw = reinterpret_cast<uint32_t*>(smem + L::Y1_O) + cw * (L::X8_TILE / 4) + (tid & 127);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          y0[nb] = x0[nb];
          sYw[nb * 128] = x1[nb];
        }
      } else {
        int wiwL = warp & 3, lnL = lane;
        asm volatile("" : "+r"(wiwL), "+r"(lnL));
        __syncwarp();
        stTile128(uXw, x0, x1, wiwL, lnL);             // (over X: this warp's own rows, read above by this warp)
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      if (p.bfStats) {   // (#433 guard: a row whose mean is large against its spread loses the uncentred bf16 variance - recompute the warp in f32)
        const float a0 = s0 * (1.f / gout90::C), a1 = s1 * (1.f / gout90::C);
        const float v0 = fmaf(q0, 1.f / gout90::C, -a0 * a0), v1 = fmaf(q1, 1.f / gout90::C, -a1 * a1);
        if (__any_sync(0xffffffffu, a0 * a0 > 2.f * v0 || a1 * a1 > 2.f * v1)) {
          s0 = s1 = q0 = q1 = 0.f;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
            s0 += a + b; s1 += c + d;
            q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
          }
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
          q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
          q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        }
      }
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
      int qL = lane & 3;
      asm volatile("" : "+r"(qL));
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int nb0 = 4 * st + 2 * hh, nb1 = nb0 + 1;
          uint32_t w00 = x0[nb0], w10 = x1[nb0], w01 = x0[nb1], w11 = x1[nb1];
          asm volatile("" : "+r"(w00), "+r"(w10), "+r"(w01), "+r"(w11));
          const float2 gm0 = ldsF2(sGmT + 8 * nb0 + 2 * qL), bt0 = ldsF2(sBtT + 8 * nb0 + 2 * qL);
          const float2 gm1 = ldsF2(sGmT + 8 * nb1 + 2 * qL), bt1 = ldsF2(sBtT + 8 * nb1 + 2 * qL);
          const uint32_t lo0 = e8x2(fmaf(fmaf(bflo(w00), i0, n0), gm0.x, bt0.x), fmaf(fmaf(bfhi(w00), i0, n0), gm0.y, bt0.y));
          const uint32_t lo1 = e8x2(fmaf(fmaf(bflo(w10), i1, n1), gm0.x, bt0.x), fmaf(fmaf(bfhi(w10), i1, n1), gm0.y, bt0.y));
          const uint32_t hi0 = e8x2(fmaf(fmaf(bflo(w01), i0, n0), gm1.x, bt1.x), fmaf(fmaf(bfhi(w01), i0, n0), gm1.y, bt1.y));
          const uint32_t hi1 = e8x2(fmaf(fmaf(bflo(w11), i1, n1), gm1.x, bt1.x), fmaf(fmaf(bfhi(w11), i1, n1), gm1.y, bt1.y));
          af8[st][2 * hh]     = lo0 | (hi0 << 16);
          af8[st][2 * hh + 1] = lo1 | (hi1 << 16);
        }
        if (st == 1) __syncwarp();
      }
    }
    // ---- Phase 2: the transition, W1 in 32-wide quarters, one W2 k32 step a quarter
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      constexpr uint32_t DHI = ((uint32_t)(1024 >> 4)) | (1u << 30);
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
    if constexpr (W1H) {
      // AF3_GT3_W1H: m64n64k32.f16.e4m3.e4m3 (2x16 half accum regs) with q0..q3 single-hf8 overlap,
      // split-power packed tanh.approx.f16x2 SwiGLU, and ChatGPT's pv-only HMNMX2.NAN(|pv|) nonfinite guard.
      const float inv1Eff = 8.f * p.inv1;
      const __half2 hinv1H2 = __float2half2_rn(0.5f * inv1Eff);
      const __half2 inv14H2 = __float2half2_rn(4.f * inv1Eff);
      const uint32_t hinv1U = *reinterpret_cast<const uint32_t*>(&hinv1H2);
      const uint32_t inv14U = *reinterpret_cast<const uint32_t*>(&inv14H2);
      uint32_t hf8[4];
      uint32_t ab0[16], ab1[16];
      __half2 mxPv = __float2half2_rn(0.f);
      auto runW1 = [&](uint32_t (&ab)[16], uint32_t lo, auto offTag) __attribute__((always_inline)) {
        constexpr int O = decltype(offTag)::value;
        wgFence();
        mma64e8hz<O>(ab, af8[0], lo, DHI); mma64e8h<O + 32>(ab, af8[1], lo, DHI);
        mma64e8h<O + 64>(ab, af8[2], lo, DHI); mma64e8h<O + 96>(ab, af8[3], lo, DHI);
        wgCommit();
      };
      auto swiglu1 = [&](uint32_t a, uint32_t b) __attribute__((always_inline)) {
        uint32_t qv, uv, th, rv, pv;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(qv) : "r"(a), "r"(hinv1U));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(uv) : "r"(b), "r"(inv14U));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(qv));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(rv) : "r"(qv), "r"(th));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pv) : "r"(rv), "r"(uv));
        mxPv = __hmax2_nan(mxPv, __habs2(*reinterpret_cast<const __half2*>(&pv)));
        return pv;
      };
      auto actPack = [&](const uint32_t (&ab)[16]) __attribute__((always_inline)) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int e0 = 4 * hh, e1 = e0 + 2;
          const uint32_t p00 = swiglu1(ab[e0],     ab[8 + e0]);
          const uint32_t p10 = swiglu1(ab[e1],     ab[8 + e1]);
          hf8[2 * hh]     = e8x2h(p00) | (e8x2h(p10) << 16);
          const uint32_t p01 = swiglu1(ab[e0 + 1], ab[8 + e0 + 1]);
          const uint32_t p11 = swiglu1(ab[e1 + 1], ab[8 + e1 + 1]);
          hf8[2 * hh + 1] = e8x2h(p01) | (e8x2h(p11) << 16);
        }
      };
      constexpr auto O0 = std::integral_constant<int, 0>{};
      constexpr auto O1 = std::integral_constant<int, 8192>{};
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        int s1, s2, s3 = 0;
        uint32_t ph1, ph2;
        if constexpr (FAST3) {
          s1 = ws; ph1 = (wph >> s1) & 1u; wph ^= (1u << s1);
          s2 = (s1 + 1 == L::NSLOT) ? 0 : (s1 + 1); ph2 = (wph >> s2) & 1u; wph ^= (1u << s2);
          ws = (s2 + 1 == L::NSLOT) ? 0 : (s2 + 1);
        } else if constexpr (W2RES) {
          s1 = 0; s2 = 1; ph1 = (uint32_t)(j & 1); ph2 = ph1;
        } else {
          s1 = (int)(w % L::NSLOT); s2 = (int)((w + 1) % L::NSLOT); s3 = (int)((w + 2) % L::NSLOT);
          ph1 = (w / L::NSLOT) & 1u; ph2 = ((w + 1) / L::NSLOT) & 1u;
        }
        barWait(wFull + s1, ph1);
        if constexpr (!W2RES) barWait(wFull + s2, ph2);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint32_t lo1 = (uint32_t)desc(sWu + s1 * 16384), lo2 = (uint32_t)desc(sWu + s2 * 16384);
        const uint32_t lo3 = W2RES ? (uint32_t)desc(su(smem + L::W2_O) + (uint32_t)j * 16384u) : (uint32_t)desc(sWu + s3 * 16384);
        runW1(ab0, lo1, O0);
        runW1(ab1, lo1, O1);
        wgWait1(); fenceR16(ab0); if (j > 0) fenceR4(hf8);
        if constexpr (!W2RES) { if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        actPack(ab0); fenceR4(hf8);
        if constexpr (W2RES) { if (it == 0 && j == 0) barWait(readyW2, 0); }
        else barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence(); downFirstE8<0>(acc, hf8, lo3, DHI, j); wgCommit();

        if constexpr (W2RES) barWait(wFull + s2, ph2);
        runW1(ab0, lo2, O0);
        wgWait1(); fenceR16(ab1); fenceR4(hf8);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + s1);
        actPack(ab1); fenceR4(hf8);
        wgFence(); mma128e8<32, 1>(acc, hf8, lo3, DHI); wgCommit();

        runW1(ab1, lo2, O1);
        wgWait1(); fenceR16(ab0); fenceR4(hf8);
        actPack(ab0); fenceR4(hf8);
        wgFence(); mma128e8<64, 1>(acc, hf8, lo3, DHI); wgCommit();

        wgWait0(); fenceR16(ab1); fenceR4(hf8);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + s2);
        actPack(ab1); fenceR4(hf8);
        wgFence(); mma128e8<96, 1>(acc, hf8, lo3, DHI); wgCommit();
        if constexpr (!W2RES) w += 3;
      }
      if (fl90::expCarry2(*reinterpret_cast<const uint32_t*>(&mxPv)) & 0x80008000u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
      wgWait0();
      fenceF(acc);
      fenceR4(hf8);
    } else {
      uint32_t hf8[4] = {0u, 0u, 0u, 0u};              // (outside the quarters: read by the W2 step in flight until the next wait)
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const int s1 = W2RES ? 0 : (w % L::NSLOT);
        const int s2 = W2RES ? 1 : ((w + 1) % L::NSLOT);
        const int s3 = W2RES ? 0 : ((w + 2) % L::NSLOT);
        const uint32_t ph1 = W2RES ? (uint32_t)(j & 1) : ((w / L::NSLOT) & 1u);
        const uint32_t ph2 = W2RES ? (uint32_t)(j & 1) : (((w + 1) / L::NSLOT) & 1u);
        barWait(wFull + s1, ph1);
        if constexpr (!W2RES) barWait(wFull + s2, ph2);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint32_t lo1 = (uint32_t)desc(sWu + s1 * 16384), lo2 = (uint32_t)desc(sWu + s2 * 16384);
        const uint32_t lo3 = W2RES ? (uint32_t)desc(su(smem + L::W2_O) + (uint32_t)j * 16384u) : (uint32_t)desc(sWu + s3 * 16384);
        auto quarter = [&](auto QC) {
          constexpr int Q = decltype(QC)::value;
          if constexpr (AB) {
            if constexpr (W2RES && Q == 2) barWait(wFull + s2, ph2);
            constexpr int O = (Q & 1) * 8192;
            const uint32_t lo = Q < 2 ? lo1 : lo2;
            float ab[32];                              // (ab[0, 16): the quarter's gate, ab[16, 32): its up)
            wgFence();
            mma64e8z<O>(ab, af8[0], lo, DHI); mma64e8<O + 32>(ab, af8[1], lo, DHI); mma64e8<O + 64>(ab, af8[2], lo, DHI); mma64e8<O + 96>(ab, af8[3], lo, DHI);
            wgCommit();
            wgWait0();                                   // (the quarter landed; the previous quarter's W2 step retired)
            fenceF(ab);
            fenceR4(hf8);
            if constexpr (!W2RES && Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            if constexpr (Q == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
            if constexpr (Q == 3) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
#pragma unroll
            for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(ab[e] * hinv1)); ab[e] = ab[e] * fmaf(hsi1, th, hsi1); }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 2 * hh, c1 = c0 + 1;
              hf8[2 * hh] = e8x2(ab[4 * c0 + 0] * ab[16 + 4 * c0 + 0], ab[4 * c0 + 1] * ab[16 + 4 * c0 + 1]) |
                            (e8x2(ab[4 * c1 + 0] * ab[16 + 4 * c1 + 0], ab[4 * c1 + 1] * ab[16 + 4 * c1 + 1]) << 16);
              hf8[2 * hh + 1] = e8x2(ab[4 * c0 + 2] * ab[16 + 4 * c0 + 2], ab[4 * c0 + 3] * ab[16 + 4 * c0 + 3]) |
                                (e8x2(ab[4 * c1 + 2] * ab[16 + 4 * c1 + 2], ab[4 * c1 + 3] * ab[16 + 4 * c1 + 3]) << 16);
            }
          } else {
          constexpr int O = Q * 4096;
          float a2[16], b2[16];
          wgFence();
          mma32e8z<O>(a2, af8[0], lo1, DHI); mma32e8<O + 32>(a2, af8[1], lo1, DHI); mma32e8<O + 64>(a2, af8[2], lo1, DHI); mma32e8<O + 96>(a2, af8[3], lo1, DHI);
          wgCommit();
          wgFence();
          mma32e8z<O>(b2, af8[0], lo2, DHI); mma32e8<O + 32>(b2, af8[1], lo2, DHI); mma32e8<O + 64>(b2, af8[2], lo2, DHI); mma32e8<O + 96>(b2, af8[3], lo2, DHI);
          wgCommit();
          wgWait1();                                   // (a2 landed; the previous quarter's W2 step retired)
          fenceF(a2);
          fenceR4(hf8);
          if constexpr (Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
          for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (Q == 3) { __syncwarp(); if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 2 * hh, c1 = c0 + 1;
            hf8[2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                          (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                              (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
          }
          fenceR4(hf8);
          if constexpr (Q == 0) {
            if constexpr (W2RES) { if (it == 0 && j == 0) barWait(readyW2, 0); }
            else barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          }
          wgFence();
          if constexpr (Q == 0) downFirstE8<0>(acc, hf8, lo3, DHI, j);
          else mma128e8<32 * Q, 1>(acc, hf8, lo3, DHI);
          wgCommit();
        };
        quarter(std::integral_constant<int, 0>{});
        quarter(std::integral_constant<int, 1>{});
        quarter(std::integral_constant<int, 2>{});
        quarter(std::integral_constant<int, 3>{});
        if constexpr (!W2RES) w += 3;
      }
      wgWait0();
      fenceF(acc);
      fenceR4(hf8);
    }
    }
    if constexpr (!W2RES) {
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    }
    if constexpr (!W1H) {
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    }
    // ---- the transition's residual onto y, stored from sOut (FAST3) or XY
    const uint32_t uOut = FAST3 ? su(smem + L::OUT_O) : uXw;
    const int nextCwOut = (cw == 2) ? 0 : (cw + 1);
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      if constexpr (FAST3) {
        const uint32_t* sYw = reinterpret_cast<const uint32_t*>(smem + L::Y1_O) + cw * (L::X8_TILE / 4) + (tid & 127);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          x0[nb] = y0[nb];
          x1[nb] = lds32(sYw + nb * 128);
        }
      } else {
        ldTile128(x0, x1, uXw, wiwE, lnE);
        __syncwarp();
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (W1H) {
          x0[nb] = packB(fmaf(acc[4 * nb], p.inv2, bflo(x0[nb])),     fmaf(acc[4 * nb + 1], p.inv2, bfhi(x0[nb])));
          x1[nb] = packB(fmaf(acc[4 * nb + 2], p.inv2, bflo(x1[nb])), fmaf(acc[4 * nb + 3], p.inv2, bfhi(x1[nb])));
        } else {
          x0[nb] = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      if constexpr (FAST3) {
        if (cw > 0 || it > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(7 + cw) : "memory");
      }
      stTile128(uOut, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = FAST3 ? ((p.tiles > 2048 && tIdx < p.tiles - 2048) ? pOutStreamPol : pOutKeepPol)
                                     : goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, uOut + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uOut + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, uOut + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if constexpr (FAST3) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    if constexpr (FAST3) {
      barSync(1 + cw);
      if (cw != 2 || it + 1 < nIter) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(7 + nextCwOut) : "memory");
    }
  }
  if (!FAST3 && elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- goutTrans3F16K (NEON): pure-16-bit WPACK+FOLD on THREE consumer warpgroups (192 rows/CTA, -33% weight reads & waves).
// Uses chainRS64h (m64n64k16.f16, 16 regs) or AB128 (m64n128k16.f16, 8 wgmmas, 0.5*gate|up) for W1 and either f32 or f16 (HACC_W2) for W2.
template <typename PT, bool HACC_W2 = false, bool PP3 = false, bool KEEP_Y = false, bool AB128 = false, bool FAST5 = false, bool LDM = true>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3F16K(const __grid_constant__ PT p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  static_assert(!FAST5 || (HACC_W2 && PP3 && !KEEP_Y && AB128), "goutTrans3F16K FAST5 requires HACC_W2 && PP3 && !KEEP_Y && AB128");
  using L = std::conditional_t<FAST5, LayT3F16_5, LayT3>;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = FAST5 ? (bars + L::NCWG) : nullptr;
  uint64_t *pFull = bars + L::NCWG + (FAST5 ? 1 : 0), *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // (fable: goutTrans3K's narrow last round - see there. Only the instance whose barrier walk is mirrored below may narrow.)
  constexpr bool NARROW_OK = PP3 && AB128 && HACC_W2;
  const bool nar = NARROW_OK && p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };

  if (tid < gout90::C) { sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid]; }
  if (tid == 0) {
    if constexpr (FAST5) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   "prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                   :: "l"(&p.mx), "l"(&p.mp), "l"(&p.mw), "l"(&p.mwg), "l"(&p.m1));
      if constexpr (EDGE) {
        asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mxEdge), "l"(&p.mpEdge));
      }
    }
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    if constexpr (FAST5) barInit(xEmpty, 4);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) { isEdge = true; edgeAt(p, t - p.bodyTiles, ar, b0); return; }
    }
    ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  if (wg == 0) {
    if constexpr (FAST5) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    else                 asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      const uint64_t pInPol = FAST5 ? (p.tiles > 2048 ? goutEvictFirstPol() : goutL2Pol(0)) : 0ull;
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);               // (narrow: a warpgroup without a tile has no pair slab to fill)
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl) {
                    if constexpr (FAST5) tma3LoadHint(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), &p.mpEdge, pFull, 64 * sl, p.a0 + ar + r, b0, pInPol);
                    else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                      :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                  }
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                  if constexpr (FAST5) tma3LoadHint(dst + sl * 8192, &p.mpEdge, pFull, 64 * sl, b0, p.a0 + ar, pInPol);
                  else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                    :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
                }
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            if constexpr (FAST5) tma3LoadHint(dst + sl * 8192, &p.mp, pFull, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pInPol);
            else asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                              :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
          }
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if constexpr (FAST5) {
        if (lane == 0) {
          const uint64_t xPol = goutL2Pol(p.xProp);
          const uint32_t uX = su(smem + L::X_O);
          uint32_t xSlot = 0;
          for (int it = 0; it < nIter; ++it) {
#pragma unroll
            for (int c = 0; c < L::NCWG; ++c) {
              bool valid; const int t = tileAt(it, c, valid);
              if (!nar) valid = true;
              if (!valid) continue;
              if (xSlot > 0) barWait(xEmpty, (xSlot - 1u) & 1u);
              barExpect(xFull + c, L::HTILE);
              bool isEdge; int ar = 0, b0 = 0;
              tileOf(t, isEdge, ar, b0);
              bool done = false;
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uX + sl * 8192, &p.mxEdge, xFull + c, 64 * sl, b0, ar, xPol);
                  done = true;
                }
              }
              if (!done) {
                tma3LoadHint(uX,        &p.mx, xFull + c, 0,  ar * p.n + b0, 0, xPol);
                tma3LoadHint(uX + 8192, &p.mx, xFull + c, 64, ar * p.n + b0, 0, xPol);
              }
              ++xSlot;
            }
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      if constexpr (FAST5) {
        const uint64_t wPol = goutPairOutPol(0, 1.0f);
        int ws = 0, w24 = 0; uint32_t eph = 0u;
        for (uint32_t w = 0; w < total; ++w) {
          if (w >= (uint32_t)L::NSLOT) { barWait(wEmpty + ws, (eph >> ws) & 1u); eph ^= (1u << ws); }
          const uint32_t dst = su(smem + L::WR_O) + (uint32_t)ws * 16384u;
          barExpect(wFull + ws, 16384);
          tma3LoadHint(dst, &p.m1, wFull + ws, 0, w24 * 128, 0, wPol);
          if (++ws == L::NSLOT) ws = 0;
          if (++w24 == 24) w24 = 0;
        }
      } else {
        for (uint32_t w = 0; w < total; ++w) {
          const int s = (int)(w % L::NSLOT); const uint32_t u = w / L::NSLOT;
          if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
          const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
          barExpect(wFull + s, 16384);
          tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = FAST5 ? 0ull : goutL2Pol(p.xProp);
  const uint64_t pOutKeepPol = FAST5 ? goutPairOutPol(p.pOutProp, p.pOutFrac) : 0ull;
  const uint64_t pOutStreamPol = FAST5 ? goutEvictFirstPol() : 0ull;
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  uint32_t w = 0;
  int ws = 0; uint32_t wph = 0u;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (a warpgroup without a tile in the block's last item: every wait, turn and arrival of the item below, in its order,
        //  and nothing else - no X load (xFull + cw is not used again), no products, no store)
        barWait(pFull, it & 1);
        __syncwarp();
        if (lane == 0) barArrive(pEmpty);
        const int nextCwI = (cw == 2) ? 0 : (cw + 1);
        if constexpr (FAST5) {
#pragma unroll 1
          for (int j = 0; j < NHC; ++j) {
            const int sPrev = (ws == 0) ? (L::NSLOT - 1) : (ws - 1);
            const int s1 = ws; const uint32_t p1 = (wph >> s1) & 1u; wph ^= (1u << s1);
            const int s2 = (s1 + 1 == L::NSLOT) ? 0 : (s1 + 1); const uint32_t p2 = (wph >> s2) & 1u; wph ^= (1u << s2);
            const int s3 = (s2 + 1 == L::NSLOT) ? 0 : (s2 + 1); const uint32_t p3 = (wph >> s3) & 1u; wph ^= (1u << s3);
            ws = (s3 + 1 == L::NSLOT) ? 0 : (s3 + 1);
            barWait(wFull + s1, p1);
            if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
            if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + sPrev); }
            barWait(wFull + s2, p2);
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
            __syncwarp();
            if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
            barWait(wFull + s3, p3);
          }
          __syncwarp();
          const int sLast = (ws == 0) ? (L::NSLOT - 1) : (ws - 1);
          if (lane == 0) barArrive(wEmpty + sLast);
          if (cw > 0 || it > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(7 + cw) : "memory");
          barSync(1 + cw);
          if (cw != 2 || it + 1 < nIter) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(7 + nextCwI) : "memory");
          continue;
        } else {
#pragma unroll 1
          for (int j = 0; j < NHC; ++j) {
            const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
            barWait(wFull + s1, (w / L::NSLOT) & 1);
            if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
            if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
            __syncwarp();
            if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
            barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
            w += 3;
          }
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          barSync(1 + cw);
          continue;
        }
      }
    }
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = FAST5 ? (smem + L::X_O) : (smem + L::XY_O + cw * L::HTILE);
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if constexpr (!FAST5) {
      if (elect) {
        bool isEdge; int ar = 0, b0 = 0;
        tileOf(tIdx, isEdge, ar, b0);
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barExpect(xFull + cw, L::HTILE);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol); }
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
        }
      }
    }
    barWait(pFull, it & 1);
    constexpr bool KEEP_P16 = KEEP_Y || (HACC_W2 && AB128);
    uint32_t af[8][4];
    uint32_t y0[KEEP_P16 ? 16 : 1], y1[KEEP_P16 ? 16 : 1];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      if constexpr (KEEP_P16) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { y0[nb] = x0[nb]; y1[nb] = x1[nb]; }
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    }
    float acc[64];
    uint32_t accH[32];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    wgCommit();
    wgWait0();
    if constexpr (HACC_W2) fenceR32(accH);
    else fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (HACC_W2 && LDM) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          uint32_t v;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(accH[8 * g + k]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[8 * g + k]) : "r"(v));
        }
        asm volatile("" : "+r"(accH[8 * g + 0]), "+r"(accH[8 * g + 1]), "+r"(accH[8 * g + 2]), "+r"(accH[8 * g + 3]),
                          "+r"(accH[8 * g + 4]), "+r"(accH[8 * g + 5]), "+r"(accH[8 * g + 6]), "+r"(accH[8 * g + 7]));
      }
      barWait(xFull + cw, it & 1);
      int wiwL = warp & 3, lnL = lane;
      asm volatile("" : "+r"(wiwL), "+r"(lnL));
      const uint32_t row = (uint32_t)(16 * wiwL + (lnL & 15));
      const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lnL >> 4), rb = uXw + row * 128u;
      const __half2 hh = __float2half2_rn(0.5f);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t addr = rb + (((uint32_t)(2 * u + hi16) ^ rsw) << 4);
        {
          uint32_t m0, m1, m2, m3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3) : "r"(addr) : "memory");
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&m0), hh);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&m1), hh);
          const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&m2), hh);
          const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&m3), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[4 * u + 0]), h0);
          const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[4 * u + 1]), h1);
          const __half2 g2 = __hfma2(h2, *reinterpret_cast<const __half2*>(&accH[4 * u + 2]), h2);
          const __half2 g3 = __hfma2(h3, *reinterpret_cast<const __half2*>(&accH[4 * u + 3]), h3);
          af[u][0] = *reinterpret_cast<const uint32_t*>(&g0);
          af[u][1] = *reinterpret_cast<const uint32_t*>(&g1);
          af[u][2] = *reinterpret_cast<const uint32_t*>(&g2);
          af[u][3] = *reinterpret_cast<const uint32_t*>(&g3);
        }
        {
          uint32_t m0, m1, m2, m3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4 + 8192];\n"
                       : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3) : "r"(addr) : "memory");
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&m0), hh);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&m1), hh);
          const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&m2), hh);
          const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&m3), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[16 + 4 * u + 0]), h0);
          const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[16 + 4 * u + 1]), h1);
          const __half2 g2 = __hfma2(h2, *reinterpret_cast<const __half2*>(&accH[16 + 4 * u + 2]), h2);
          const __half2 g3 = __hfma2(h3, *reinterpret_cast<const __half2*>(&accH[16 + 4 * u + 3]), h3);
          af[4 + u][0] = *reinterpret_cast<const uint32_t*>(&g0);
          af[4 + u][1] = *reinterpret_cast<const uint32_t*>(&g1);
          af[4 + u][2] = *reinterpret_cast<const uint32_t*>(&g2);
          af[4 + u][3] = *reinterpret_cast<const uint32_t*>(&g3);
        }
      }
      if constexpr (FAST5) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lnL == 0) barArrive(xEmpty);
      }
    } else {
      barWait(xFull + cw, it & 1);
      uint32_t xa[16], xb[16];
      ldTile128(xa, xb, uXw, wiw, ln);
      if constexpr (FAST5) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(xEmpty);
      }
      const __half2 hh = __float2half2_rn(0.5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1, t0, t1;
        if constexpr (HACC_W2) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(accH[2 * nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u));
        } else {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        }
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb[nb]), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    wgCommit();
    wgWait0();
    if constexpr (HACC_W2) fenceR32(accH);
    else fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P16) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (HACC_W2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          v0 = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
          v1 = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
        } else {
          v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
        }
        x0[nb] = v0; x1[nb] = v1;
        if constexpr (KEEP_P16) { y0[nb] = v0; y1[nb] = v1; }
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
      if constexpr (!KEEP_P16) {
        __syncwarp();
        stTile128(uXw, x0, x1, wiw, ln);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(bflo(x0[nb]), i0, n0), fmaf(bfhi(x0[nb]), i0, n0));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(bflo(x1[nb]), i1, n1), fmaf(bfhi(x1[nb]), i1, n1));
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      const uint32_t sWu = su(smem + L::WR_O);
      const int nextCw = (cw == 2) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        int s1, s2, s3, sPrev = 0;
        uint32_t p1, p2, p3;
        if constexpr (FAST5) {
          sPrev = (ws == 0) ? (L::NSLOT - 1) : (ws - 1);
          s1 = ws; p1 = (wph >> s1) & 1u; wph ^= (1u << s1);
          s2 = (s1 + 1 == L::NSLOT) ? 0 : (s1 + 1); p2 = (wph >> s2) & 1u; wph ^= (1u << s2);
          s3 = (s2 + 1 == L::NSLOT) ? 0 : (s2 + 1); p3 = (wph >> s3) & 1u; wph ^= (1u << s3);
          ws = (s3 + 1 == L::NSLOT) ? 0 : (s3 + 1);
        } else {
          s1 = (int)(w % L::NSLOT); s2 = (int)((w + 1) % L::NSLOT); s3 = (int)((w + 2) % L::NSLOT);
          sPrev = (int)((w - 1) % L::NSLOT);
          p1 = (w / L::NSLOT) & 1u; p2 = ((w + 1) / L::NSLOT) & 1u; p3 = ((w + 2) / L::NSLOT) & 1u;
        }
        uint32_t hf[4][4];
        if constexpr (AB128) {
          uint32_t ab[32];
          barWait(wFull + s1, p1);
          if constexpr (PP3) {
            if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          }
          const uint64_t d1 = desc(sWu + s1 * 16384);
          const uint32_t l1 = (uint32_t)d1, h1 = (uint32_t)(d1 >> 32);
          wgFence();
          mmaRS128h0<0>(ab, af[0], l1, h1); mmaRS128h<32>(ab, af[1], l1, h1);
          mmaRS128h<64>(ab, af[2], l1, h1);  mmaRS128h<96>(ab, af[3], l1, h1);
          wgCommit();
          if constexpr (!IS_FIRST) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + sPrev);
          }
          barWait(wFull + s2, p2);
          const uint64_t d2 = desc(sWu + s2 * 16384);
          const uint32_t l2 = (uint32_t)d2, h2 = (uint32_t)(d2 >> 32);
          wgFence();
          mmaRS128h<0>(ab, af[4], l2, h2);  mmaRS128h<32>(ab, af[5], l2, h2);
          mmaRS128h<64>(ab, af[6], l2, h2); mmaRS128h<96>(ab, af[7], l2, h2);
          wgCommit();
          if constexpr (PP3) {
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          }
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s1);
          wgWait0();
          fenceR32(ab);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              uint32_t h = ab[e2], t, sh;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh) : "r"(h), "r"(t));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh), "r"(ab[16 + e2]));
            }
          }
        } else {
          uint32_t ah[16], bh[16];
          barWait(wFull + s1, p1);
          if constexpr (PP3) {
            if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          }
          wgFence();
          chainRS64h(ah, af, desc(sWu + s1 * 16384));
          wgCommit();
          if constexpr (!IS_FIRST) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + sPrev);
          }
          barWait(wFull + s2, p2);
          wgFence();
          chainRS64h(bh, af, desc(sWu + s2 * 16384));
          wgCommit();
          if constexpr (PP3) {
            if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
          }
          wgWait1();
          fenceR16(ah);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s1);
          uint32_t sh[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h, t;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
          wgWait0();
          fenceR16(bh);
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + s2);
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
            }
          }
        }
        barWait(wFull + s3, p3);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (HACC_W2) {
            if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
            else { mmaRS128h<0>(accH, hf[0], lo, hi); }
            mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
          } else {
            downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
          }
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        if constexpr (!FAST5) w += 3;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
      wgWait0();
      if constexpr (HACC_W2) fenceR32(accH);
      else fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if constexpr (FAST5) {
      const int sLast = (ws == 0) ? (L::NSLOT - 1) : (ws - 1);
      if (lane == 0) barArrive(wEmpty + sLast);
    } else {
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    }
    const uint32_t uOut = FAST5 ? su(smem + L::OUT_O) : uXw;
    const int nextCwOut = (cw == 2) ? 0 : (cw + 1);
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_P16) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uXw, wiwE, lnE);
        __syncwarp();
      }
      uint32_t ovf = 0u;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (HACC_W2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
          x1[nb] = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
          ovf |= ((x0[nb] & 0x7f807f80u) + 0x00800080u) | ((x1[nb] & 0x7f807f80u) + 0x00800080u);
        } else {
          x0[nb] = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      if constexpr (HACC_W2) { if (valid && (ovf & 0x80008000u)) atomicExch(&fl90::LF_FL_PVOVF, 1u); }
      if constexpr (FAST5) {
        if (cw > 0 || it > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(7 + cw) : "memory");
      }
      stTile128(uOut, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = FAST5 ? ((p.tiles > 2048 && tIdx < p.tiles - 2048) ? pOutStreamPol : pOutKeepPol)
                                     : goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) {
                tma3StoreHint(&p.mpEdge, uOut + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3StoreHint(&p.mpEdge, uOut + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol); }
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3StoreHint(&p.mp, uOut + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if constexpr (FAST5) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    if constexpr (FAST5) {
      barSync(1 + cw);
      if (cw != 2 || it + 1 < nIter) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(7 + nextCwOut) : "memory");
    }
  }
  if (!FAST5 && elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// goutTrans3K or goutTrans90K: a 3-warpgroup pass costs ~1.40-1.43x a 2-warpgroup one with W1's gate and up paired in n64 (AB;
// 1.58x in n32 quarters), so the 3-warpgroup form runs where 143 * w3 < 100 * w2 and w3 >= 3 (enables 600..1400 on 132 SMs
// where 3*w3 == 2*w2 (+0..1): -4/-10/-17/-37/-76 ms SXM 8b, -82 ms at 1400 8b GH200, byte-identical; keeps 200/261/400/522
// unchanged). AF3_GT3=0 / 1 forces it, AF3_GT3_AB=0 the n32 quarters.
inline bool gt3Ab() { static const bool on = !(getenv("AF3_GT3_AB") && !atoi(getenv("AF3_GT3_AB"))); return on; }
inline bool gt3Use(int tiles, int sms, bool edge = false, bool edge16 = false) {
  static const int env = getenv("AF3_GT3") ? atoi(getenv("AF3_GT3")) : -1;
  if (env >= 0) return env != 0;
  const int p2 = (tiles + 1) / 2, p3 = (tiles + 2) / 3;
  const int w2 = (p2 + sms - 1) / sms, w3 = (p3 + sms - 1) / sms;
  // (Gemini SXM R10 8a2 400 AF3_GT3=1: -7.9 ms trunk; ChatGPT replay: edge tiles on 132 SMs at 10 w3 <= 7 w2 = exactly 385..406)
  if (edge && sms == 132 && w3 >= 3 && 10 * w3 <= 7 * w2) return true;
  // (claude q240 GH200 R10 8a2 200, AF3_GT3=1, 3 ABBA rounds: trunk 120.3 -> 118.1 ms, total -1.9 (Fable SXM -2.45); bytes differ
  // from the 2-WG form, as at 1000+. ChatGPT's replay: 16-wide edges on 132 SMs at w2 = 3, w3 = 2 are 199-208 tokens.
  // AF3_GT3_E200=0: off)
  static const bool e200 = !(getenv("AF3_GT3_E200") && !atoi(getenv("AF3_GT3_E200")));
  if (e200 && edge16 && sms == 132 && w2 == 3 && w3 == 2) return true;
  return w3 >= 3 && 143 * w3 < 100 * w2;
}
inline bool willGath8Trans(int n, const half* Wout) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  const FuseTrans& ft = FUSE_TRANS;
  if (!enabled || !e8On || E8_HOLD || !gtOptEnv || !pkOn || !gt3Ab() || !goutE8On()) return false;
  if (hasW("trunk.embedder.helicoContact") || ft.relu || ft.b1 || ft.b2 || fl90::GATE_OUT.qb) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));
  const int erQ = rem <= 16 ? 4 : 2;
  static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
  const bool e48 = (e48Env > 0 || (e48Env < 0 && n >= 512)) && rem > 32 && rem <= 48;
  const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
  const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
  static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
  const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
  const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                     (edgeOverUnfused && fWaves * 100 > tWaves * 110));
  if (!useEdge && fWaves * 100 > tWaves * 110) return false;
  bool use3 = false;
  if (useEdge) {
    const int er = (rem <= 16 || e48) ? 4 : 2;
    const int tiles = n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + er - 1) / er);
    use3 = gt3Use(tiles, sms, true, er == 4 && !e48);
  } else {
    use3 = gt3Use(n * tilesRow, sms);
  }
  if (!use3) return false;
  auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
  auto wg8 = packGoE8(ptc::kMajor(fl90::GATE_OUT.Wq, C, gin90::NQ) + (size_t)384 * C);
  return wo8.first != nullptr && wg8.first != nullptr;
}
inline bool runGateTrans(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  static const bool edgeEnabled = !getenv("AF3_GOUT_TRANS_EDGE") || atoi(getenv("AF3_GOUT_TRANS_EDGE")) != 0;
  if (!enabled) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rowCount = (int)(rows / n), rem = n & 63, bodyTilesRow = n / 64;
  const int tilesRow = (n + 63) / 64;
  if (q0 == 0) {
    const size_t chunkR = rows / n, remR = (size_t)n % chunkR;
    if (remR != 0 && (remR < 64 || remR * (size_t)n < (size_t)h90Min() * h90Min())) return false;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    static const bool e32On = !(getenv("AF3_GT_E32") && !atoi(getenv("AF3_GT_E32")));   // (claude: 2 x 32 edge tiles for 17..32-column tails)
    const int erQ = rem <= 16 ? 4 : 2;
    static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;   // (claude + ChatGPT #172: 33..48-column tails as 3 x (4 x 16); auto n >= 512)
    const bool e48 = (e48Env > 0 || (e48Env < 0 && n >= 512)) && rem > 32 && rem <= 48;
    const int fullEdgePairs = (n * bodyTilesRow + (e48 ? 3 * ((n + 3) / 4) : (n + erQ - 1) / erQ) + 1) / 2;
    const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
    // (on a tie in waves at n >= 256 the edge form still wins: fewer tiles a block - 1110 against 1305 at 261 - so fewer weight
    // passes, fewer blocks in the last wave, and split W2; at smaller n such as 196 the tie regresses +0.8 ms on both SXM & GH200)
    // (claude, after Fable's 257 hole and ChatGPT's count: where the waves count sends the 2-D form to the unfused path - 129,
    // 257-259, 385-389 tokens - the edge form is taken instead: the unfused path is two kernels and a pair round trip, which
    // its waves do not count; 257-259 8-bit trunk 214.3 -> 197.4 ms on a GH200. AF3_GT_EDGE_UNF=0: the count alone)
    static const bool edgeOverUnfused = !(getenv("AF3_GT_EDGE_UNF") && !atoi(getenv("AF3_GT_EDGE_UNF")));
    const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || e48) && n >= 64;
    const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
    if (!useEdge && fWaves * 100 > tWaves * 110) return false;
    FUSE_TRANS.active = true;
    FUSE_TRANS.useEdge = useEdge;
  } else if (!FUSE_TRANS.active) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  const FuseTrans& ft = FUSE_TRANS;
  static const bool e8On = fp8TriHopper() && !(getenv("AF3_GT_E8") && !atoi(getenv("AF3_GT_E8")));
  const bool e8Model = !hasW("trunk.embedder.helicoContact");      // (Helico carries its contact table; asked each call - a server may change models)
  // (E8_HOLD holds the transition's operands only: the gate and output projection's e4m3 form - goutE8On - is not held)
  const bool e8 = e8On && !E8_HOLD && e8Model && !ft.relu && !ft.b1 && !ft.b2;
  static const bool pkOn = !(getenv("AF3_TR_PK") && !atoi(getenv("AF3_TR_PK")));
  static const bool gtOptEnv = !(getenv("AF3_GT_OPT") && !atoi(getenv("AF3_GT_OPT")));
  static const bool gtWpackEnv = !(getenv("AF3_GT_WPACK") && !atoi(getenv("AF3_GT_WPACK")));
  static const bool gtFoldEnv = !(getenv("AF3_GT_FOLD") && !atoi(getenv("AF3_GT_FOLD")));
  const bool gtOpt = gtOptEnv && !ft.relu && !go.qb && !ob && pkOn;
  const bool gtWpack = gtOpt && !e8 && gtWpackEnv;
  const bool gtFold = GT_ALU && gtWpack && gtFoldEnv;
  static LF_TLS std::map<std::tuple<const half*, const half*, const float*, const float*, int, int>, half*> f16RingMade;
  static LF_TLS bool f16RingHook = false;
  static LF_TLS cudaStream_t f16RingSide = nullptr;
  if (!f16RingHook) { FORGET_HOOKS.push_back([] { for (auto& kv : f16RingMade) CK(cudaFreeAsync(kv.second, STREAM)); f16RingMade.clear(); }); f16RingHook = true; }
  auto getF16Ring = [&](int mode) -> half* {
    const int rnd = wRound16(16);   // (in the key)
    auto key = std::make_tuple(ft.W1, ft.W2, mode > 0 ? ft.gmT : nullptr, mode > 0 ? ft.btT : nullptr, mode, rnd);
    half*& d = f16RingMade[key];
    if (!d) {
      CK(cudaMalloc(&d, (size_t)24 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      auto launchPack = [&](cudaStream_t st) {
        if (mode == 2)      packF16RingFoldAbK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d);
        else if (mode == 1) packF16RingFoldK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d);
        else                packF16RingK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(ft.W1, ft.W2, d);
        if (rnd) wRoundInPlaceK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(d, (size_t)24 * 128 * 64, rnd);
      };
      if (cap == cudaStreamCaptureStatusNone) {
        launchPack(STREAM);
      } else {
        if (!f16RingSide) CK(cudaStreamCreate(&f16RingSide));
        launchPack(f16RingSide);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    return d;
  };
  static const bool haccOnF16 = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));
  static const int gt3F16EnvAll = getenv("AF3_GT3_F16") ? atoi(getenv("AF3_GT3_F16")) : -1;
  const int gt3F16Min = (sms > 114) ? (lfmath::allowApprox2() ? 2400 : 3000) : 4500;
  const bool gt3F16ShortEdge = (sms > 114) && (n <= 250) && lfmath::allowApprox2();
  auto fillBase = [&](ParamsT& p, int tRow, int nTiles, bool edgePath = false) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                       { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (gtWpack) {
      const bool abMode = gtFold && haccOnF16 && goutTrans3F16AbOn()
          && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && ((nTiles >= gt3F16Min) || (edgePath && gt3F16ShortEdge))));
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(abMode ? 2 : (gtFold ? 1 : 0)), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (!e8) {
      const int n1 = ft.relu ? tr90::I : 2 * tr90::I;
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W1, C, n1, wRound16(16)), { (uint64_t)C, (uint64_t)n1, 1 },
                        { (uint64_t)C * 2, (uint64_t)n1 * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W2, tr90::I, C, wRound16(16)), { (uint64_t)tr90::I, (uint64_t)C, 1 },
                        { (uint64_t)tr90::I * 2, (uint64_t)C * tr90::I * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.ob = ob; p.qb = go.qb; p.gmG = go.gamma; p.btG = go.beta;
    p.gmT = ft.gmT; p.btT = ft.btT; p.b1 = ft.b1; p.b2 = ft.b2;
    p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = tRow; p.tiles = nTiles; p.pairs = (nTiles + 1) / 2; p.eps = 1e-5f; p.tr = tr; { static const bool bfs = !(getenv("AF3_GT3_BFSTATS") && !atoi(getenv("AF3_GT3_BFSTATS"))); p.bfStats = bfs && fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD ? 1 : 0; }   // (#433: read by goutTrans3K only)
    p.pk = pkOn;
    static const bool haccOn = !(getenv("AF3_GT_HACC") && !atoi(getenv("AF3_GT_HACC")));   // (default on: minor approximations are fine on the fast path; --exact is the f32 one)
    p.hacc = haccOn;
    static const bool prePairOn = !(getenv("AF3_PRE_PAIR") && !atoi(getenv("AF3_PRE_PAIR")));
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.pOutFrac = goutPairOutFrac();
  };
  // The SwiGLU transition's products on e4m3 (goutTrans90K's E8) wherever the card's 8-bit forms are on; AF3_GT_E8=0 for
  // the f16 products, --no-fp8 as ever. 278 -> 221 us a call at 522 tokens; whole fold -1.1 to -2.7% on Boltz-2, AlphaFold 3,
  // OpenBind-0 and RoseTTAFold3; seed-spread against main passes at 261 / 522 (/ 783) tokens, ligand bonds level
  // (dev/af3.md, 2026-12-13)
  // (not Helico: its structures stay inside the spread but its mean pLDDT falls 2.5 on every
  // seed, 87.91 -> 85.40 over twelve on 6MRR without an alignment, where AlphaFold 3 loses 0.29)
  struct W8 { uint8_t* w1 = nullptr; uint8_t* w2 = nullptr; uint8_t* w1p = nullptr; float s1 = 1.f, s2 = 1.f; };
  static LF_TLS std::map<const half*, W8> w8made;
  static LF_TLS bool w8hook = false;
  if (!w8hook) { FORGET_HOOKS.push_back([] { for (auto& kv : w8made) { CK(cudaFreeAsync(kv.second.w1, STREAM)); CK(cudaFreeAsync(kv.second.w2, STREAM)); if (kv.second.w1p) CK(cudaFreeAsync(kv.second.w1p, STREAM)); } w8made.clear(); }); w8hook = true; }
  W8 w8;
  if (e8) {
    W8& m = w8made[ft.W1];
    if (!m.w1) {
      const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
      const half* k1 = ptc::kMajor(ft.W1, C, n1); const half* k2 = ptc::kMajor(ft.W2, tr90::I, C);
      auto scaleOf = [&](const half* w, size_t cnt) {
        static LF_TLS int* mx = nullptr; if (!mx) CK(cudaMalloc(&mx, 4));
        CK(cudaMemsetAsync(mx, 0, 4, STREAM));
        absMaxBitsK<<<(unsigned)((cnt + 255) / 256), 256, 0, STREAM>>>(w, cnt, mx);
        int bits = 0; CK(cudaMemcpyAsync(&bits, mx, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
        float v; memcpy(&v, &bits, 4);
        return v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;
      };
      m.s1 = scaleOf(k1, (size_t)n1 * C); m.s2 = scaleOf(k2, (size_t)C * tr90::I);
      CK(cudaMalloc(&m.w1, (size_t)n1 * C)); CK(cudaMalloc(&m.w2, (size_t)(NH / 2) * C * 128));
      packE8K<<<(unsigned)(((size_t)n1 * C + 255) / 256), 256, 0, STREAM>>>(k1, m.w1, m.s1, n1, C, C, 0, C);
      // (goutTrans3K AB: row 64 b + 32 u + t <- W1 row u * I + 32 b + t, gate u = 0, up u = 1)
      CK(cudaMalloc(&m.w1p, (size_t)n1 * C));
      for (int b = 0; b < tr90::I / 32; ++b)
        for (int u = 0; u < 2; ++u)
          packE8K<<<(unsigned)((32 * C + 255) / 256), 256, 0, STREAM>>>(k1 + ((size_t)u * tr90::I + 32 * b) * C, m.w1p + ((size_t)64 * b + 32 * u) * C, m.s1, 32, C, C, 0, C);
      for (int j = 0; j < NH / 2; ++j)      // (step j: [C outputs][the step's 128 hidden])
        packE8K<<<(unsigned)(((size_t)C * 128 + 255) / 256), 256, 0, STREAM>>>(k2, m.w2 + (size_t)j * C * 128, m.s2, C, 128, tr90::I, 128 * j, 128);
    }
    w8 = m;
  }
  auto fillE8 = [&](ParamsT& p) {
    if (!e8) return;
    const int n1 = 2 * tr90::I, NH = tr90::I / tr90::BH;
    p.m1e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m1p = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1p, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2, { 128, (uint64_t)(NH / 2) * C, 1 }, { 128, (uint64_t)(NH / 2) * C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv1 = 1.f / (16.f * w8.s1); p.inv2 = 1.f / (4.f * w8.s2);
  };
  if (ft.useEdge) {
    ParamsTE p{};
    static const int e48Env = getenv("AF3_GT_E48") ? atoi(getenv("AF3_GT_E48")) : -1;
    const bool e48 = (e48Env > 0 || (e48Env < 0 && n >= 512)) && rem > 32 && rem <= 48;
    const int er = (rem <= 16 || e48) ? 4 : 2, ew = 64 / er;
    const int bodyTiles = rowCount * bodyTilesRow, edgeTiles = e48 ? 3 * ((rowCount + 3) / 4) : (rowCount + er - 1) / er;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles, true);
    fillE8(p);
    p.bodyTiles = bodyTiles;
    p.er = er;
    p.esub = e48 ? 3 : 1;
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          tr ? std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)(p.a0 + rowCount), (uint64_t)n }
                             : std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)n, (uint64_t)(p.a0 + rowCount) },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          tr ? std::array<uint32_t, 3>{ 64, 1, (uint32_t)ew } : std::array<uint32_t, 3>{ 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    auto launchE = [&](auto kern, bool& attr) {
      if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K<edge>"); attr = true; }
      trunkPdlLaunchMask<5>(trunkPdlMask(e8, n), kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
    };
    static LF_TLS bool attrSE = false, attrRE = false, attrE8E = false, attrE8EO = false, attrSEO = false, attrSEW = false, attrSEWF = false;
    if (e8 && gtOpt && gt3Use(p.tiles, sms, true, er == 4 && !e48)) {
      static LF_TLS bool attr3E = false;
      if (!attr3E) {
        smemAttrNamed(goutTrans3K<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>");
        smemAttrNamed((goutTrans3K<ParamsTE, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB_E8");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, false, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W2R");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true, true, false>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H_W2R");
        smemAttrNamed((goutTrans3K<ParamsTE, true, true, true, true, true>), (size_t)LayT3W2_3::SMEM, "gout90::goutTrans3K<edge>AB_E8_W1H_W2R_F3");
        attr3E = true;
      }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      bool goE8 = false;
      if (gt3Ab() && goutE8On()) {
        auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
        auto wg8 = packGoE8(ptc::kMajor(go.Wq, C, gin90::NQ) + (size_t)384 * C);
        if (wo8.first && wg8.first) {
          p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / (4.f * wg8.second);
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
          if (go.out8) {
            p.x8 = 1;
            p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                                  { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                                  { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
            fl90::GATE_OUT.out8 = false;
          }
        }
      }
      static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
      static const bool fast3 = !(getenv("AF3_GT3_E8_FAST3") && !atoi(getenv("AF3_GT3_E8_FAST3")));
      if (goE8 && goutTrans3W1hOn() && p.inv1 >= 1.f / (16.f * 512.f)) {
        fl90::PV_HACC_USED = true;
        if (w2Res) {
          p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
          if (fast3) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2_3::NTHR), (size_t)LayT3W2_3::SMEM, p);
          else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true, true, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
        }
        else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      } else if (goE8) {
        if (w2Res) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
        else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsTE, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      }
      else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), gt3Ab() ? goutTrans3K<ParamsTE, true> : goutTrans3K<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else if (e8) {
      if (gtOpt) launchE(goutTrans90K<false, ParamsTE, true, true, false>, attrE8EO);
      else       launchE(goutTrans90K<false, ParamsTE, true, false, false>, attrE8E);
    } else if (ft.relu) {
      launchE(goutTrans90K<true, ParamsTE>, attrRE);
    } else if (gtFold) {
      const bool useGt3F16 = p.hacc && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && ((p.tiles >= gt3F16Min) || gt3F16ShortEdge)));
      if (useGt3F16) {
        static LF_TLS bool attr3FE = false, attr3FEAb = false, attr3FEAbN = false;
        p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
        if (goutTrans3F16AbOn()) {
          static const bool fast5 = !(getenv("AF3_GT3_F16_FAST5") && !atoi(getenv("AF3_GT3_F16_FAST5")));
          static const bool f16Ldm = !(getenv("AF3_GT3_F16_LDM") && !atoi(getenv("AF3_GT3_F16_LDM")));
          p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(2), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::PV_HACC_USED = true;
          p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
          if (fast5) {
            if (f16Ldm) {
              static LF_TLS bool attr3FEAb5 = false;
              if (!attr3FEAb5) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, true>), (size_t)LayT3F16_5::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128,FAST5>"); attr3FEAb5 = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3F16_5::NTHR), (size_t)LayT3F16_5::SMEM, p);
            } else {
              static LF_TLS bool attr3FEAb5N = false;
              if (!attr3FEAb5N) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, true, false>), (size_t)LayT3F16_5::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128,FAST5,NOLDM>"); attr3FEAb5N = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, true, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3F16_5::NTHR), (size_t)LayT3F16_5::SMEM, p);
            }
          } else {
            if (f16Ldm) {
              if (!attr3FEAb) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128>"); attr3FEAb = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            } else {
              if (!attr3FEAbN) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H16,PP,AB128,NOLDM>"); attr3FEAbN = true; }
              trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsTE, true, true, false, true, false, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            }
          }
        } else {
          if (!attr3FE) { smemAttrNamed((goutTrans3F16K<ParamsTE, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,F32,PP>"); attr3FE = true; }
          trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsTE, false, true, false, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
        }
      } else {
        launchE(goutTrans90K<false, ParamsTE, false, true, true, true>, attrSEWF);
      }
    } else if (gtWpack) {
      launchE(goutTrans90K<false, ParamsTE, false, true, true>, attrSEW);
    } else if (gtOpt) {
      launchE(goutTrans90K<false, ParamsTE, false, true, false>, attrSEO);
    } else {
      launchE(goutTrans90K<false, ParamsTE>, attrSE);
    }
    FUSE_TRANS.doneRows += rows;
    return true;
  }
  ParamsT p{};
  fillBase(p, tilesRow, rowCount * tilesRow);
  fillE8(p);
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K"); attr = true; }
    trunkPdlLaunchMask<5>(trunkPdlMask(e8, n), kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
  };
  static LF_TLS bool attrS = false, attrR = false, attrE8 = false, attrE8O = false, attrSO = false, attrSW = false, attrSWF = false;
  if (e8 && gtOpt && gt3Use(p.tiles, sms)) {
    static LF_TLS bool attr3 = false;
    if (!attr3) {
      smemAttrNamed(goutTrans3K<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3K");
      smemAttrNamed((goutTrans3K<ParamsT, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB");
      smemAttrNamed((goutTrans3K<ParamsT, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB_E8");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3KAB_E8_W1H");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, false, true>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W2R");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true, true, false>), (size_t)LayT3W2::SMEM, "gout90::goutTrans3KAB_E8_W1H_W2R");
      smemAttrNamed((goutTrans3K<ParamsT, true, true, true, true, true>), (size_t)LayT3W2_3::SMEM, "gout90::goutTrans3KAB_E8_W1H_W2R_F3");
      attr3 = true;
    }
    p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    bool goE8 = false;
    if (gt3Ab() && goutE8On()) {
      auto wo8 = packGoE8(ptc::kMajor(Wout, C, C));
      auto wg8 = packGoE8(ptc::kMajor(go.Wq, C, gin90::NQ) + (size_t)384 * C);
      if (wo8.first && wg8.first) {
        p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.e8hg = 0.5f / (4.f * wg8.second);
        p.e8io = 1.f / (2.f * wo8.second);
        goE8 = true;
        if (go.out8) {
          p.x8 = 1;
          p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::GATE_OUT.out8 = false;
        }
      }
    }
    static const bool w2Res = !(getenv("AF3_GT3_W2RES") && !atoi(getenv("AF3_GT3_W2RES")));
    static const bool fast3 = !(getenv("AF3_GT3_E8_FAST3") && !atoi(getenv("AF3_GT3_E8_FAST3")));
    if (goE8 && goutTrans3W1hOn() && p.inv1 >= 1.f / (16.f * 512.f)) {
      fl90::PV_HACC_USED = true;
      if (w2Res) {
        p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
        if (fast3) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2_3::NTHR), (size_t)LayT3W2_3::SMEM, p);
        else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true, true, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
      }
      else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else if (goE8) {
      if (w2Res) trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, p);
      else       trunkPdlLaunchMask<5>(trunkPdlMask(true, n), (goutTrans3K<ParamsT, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    }
    else trunkPdlLaunchMask<5>(trunkPdlMask(true, n), gt3Ab() ? goutTrans3K<ParamsT, true> : goutTrans3K<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
  } else if (e8) {
    if (gtOpt) launch(goutTrans90K<false, ParamsT, true, true, false>, attrE8O);
    else       launch(goutTrans90K<false, ParamsT, true, false, false>, attrE8);
  } else if (ft.relu) {
    launch(goutTrans90K<true, ParamsT>, attrR);
  } else if (gtFold) {
    const bool useGt3F16 = p.hacc && ((gt3F16EnvAll > 0) || (gt3F16EnvAll < 0 && (p.tiles >= gt3F16Min)));
    if (useGt3F16) {
      static LF_TLS bool attr3F = false, attr3FAb = false, attr3FAbN = false;
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      if (goutTrans3F16AbOn()) {
        static const bool fast5 = !(getenv("AF3_GT3_F16_FAST5") && !atoi(getenv("AF3_GT3_F16_FAST5")));
        static const bool f16Ldm = !(getenv("AF3_GT3_F16_LDM") && !atoi(getenv("AF3_GT3_F16_LDM")));
        p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, getF16Ring(2), { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        fl90::PV_HACC_USED = true;
        p.narrow = gt3Narrow(p.tiles, sms) ? 1 : 0;
        if (fast5) {
          if (f16Ldm) {
            static LF_TLS bool attr3FAb5 = false;
            if (!attr3FAb5) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, true>), (size_t)LayT3F16_5::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128,FAST5>"); attr3FAb5 = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3F16_5::NTHR), (size_t)LayT3F16_5::SMEM, p);
          } else {
            static LF_TLS bool attr3FAb5N = false;
            if (!attr3FAb5N) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, true, false>), (size_t)LayT3F16_5::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128,FAST5,NOLDM>"); attr3FAb5N = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, true, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3F16_5::NTHR), (size_t)LayT3F16_5::SMEM, p);
          }
        } else {
          if (f16Ldm) {
            if (!attr3FAb) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, false, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128>"); attr3FAb = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          } else {
            if (!attr3FAbN) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H16,PP,AB128,NOLDM>"); attr3FAbN = true; }
            trunkPdlLaunchMask<5>(trunkPdlMask(false, n), (goutTrans3F16K<ParamsT, true, true, false, true, false, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          }
        }
      } else {
        if (!attr3F) { smemAttrNamed((goutTrans3F16K<ParamsT, false, true, false, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<F32,PP>"); attr3F = true; }
        trunkPdlLaunchMask<5>(trunkPdlMask(false, n), goutTrans3F16K<ParamsT, false, true, false, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      }
    } else {
      launch(goutTrans90K<false, ParamsT, false, true, true, true>, attrSWF);
    }
  } else if (gtWpack) {
    launch(goutTrans90K<false, ParamsT, false, true, true>, attrSW);
  } else if (gtOpt) {
    launch(goutTrans90K<false, ParamsT, false, true, false>, attrSO);
  } else {
    launch(goutTrans90K<false, ParamsT>, attrS);
  }
  FUSE_TRANS.doneRows += rows;
  return true;
}

#include "goutggin90.cuh"

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, whole grid rows of at least 64 positions, enough of
// them to fill the persistent blocks. (A tile's positions past the row's end are the next row's in `gathered` and outside the pair's
// map: computed, never stored.)
inline bool run(bool pair16, const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || n < 64 || q0 % n || rows % n || rows < (size_t)h90Min() * h90Min()) return false;
  if (fl90::GATE_OUT.att) {            // (the gathered rows came ungated: the gate is made here)
    if (FUSE_TRANS.want && runGateTrans(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    if (FUSE_GIN.want && runGateGin(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    runGate<3, 5>(gathered, Wout, ob, pair, n, q0, rows, tr);
    fl90::GATE_OUT.out = true;
    return true;
  }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gout90K, (size_t)SMEM, "gout90::gout90K"); attr = true; }
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace gout90
