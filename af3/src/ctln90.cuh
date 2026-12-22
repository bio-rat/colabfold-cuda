// ctln90.cuh - Hopper (sm_90a): a 768-wide f16 projection fused with the gated residual and the adaptive LayerNorm that reads it
// (opus-55-opt-h100). The diffusion token transformer's out-projection [M, Wd] -> [M, 768] was followed by a kernel that added
// it to the f32 residual under a sigmoid gate and normalised the row (gatedAddAdaLnSamplesK); its down-projection [M, 1536] ->
// [M, 768] likewise by the NEXT block's first one. Here one kernel does both: a CLUSTER of four CTAs holds a row's 768 columns
// (192 each: three warpgroups of C^T = W X^T, as dgemm90's f16CtPhase), the residual is added from the accumulators, each CTA's
// row partial sums go to its shared memory and the four are read across the cluster (DSMEM) - no [M, 768] f16 round trip, no
// separate pass over the f32 residual. 48-row tiles: 1305 rows are 28 clusters, 112 CTAs, one wave on 114 SMs.
// out == nullptr: the residual alone (the last block's transition).
#pragma once

namespace ctln90 {
struct P {
  CUtensorMap tmW, tmX;
  float* act; const half* gate; const half* scale; const half* shift; half* out;
  int M, K, ldg, lds, period;
};
// (BM 64, not 48: 1,305 rows at 48 are 28 four-CTA clusters, and this card holds 27 at one CTA an SM - the 28th ran as a
// second wave. 21 at 64. A fourth warpgroup joins the epilogue, 8 threads a row)
constexpr int NW = 3, BW = 64 * NW, BM = 64, BK = 64, ST = 7, NTHR = 512;
constexpr int WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
constexpr int SMEM = ST * SB + 128;
static_assert(SMEM + BM * 8 <= 232448, "ctln90 shared memory");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float2 ldCluster(const float2* local, unsigned rank) {
  uint32_t a = dgemm90::smem_u32(local), r; float2 v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(r) : "memory");
  return v;
}
#endif

// (sm_89 has no clusters and nvcc rejects the attribute there, so mixed-architecture builds failed on it; the body is Hopper-only
// already. Reported by Quentin Rouger, mixed-build control by Stanislav S Moroz, checked by ChatGPT: 90 / 90a keep 4,1,1)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define AF3_CTLN_CLUSTER __cluster_dims__(4, 1, 1)
#else
#define AF3_CTLN_CLUSTER
#endif
__global__ void AF3_CTLN_CLUSTER __launch_bounds__(NTHR, 1) ctLn90K(const __grid_constant__ P p) {
#undef AF3_CTLN_CLUSTER
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace dgemm90;
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ float2 red[BM];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = blockIdx.x * BW, m0 = blockIdx.y * BM, nch = p.K / BK;
  const int pre = nch < ST ? nch : ST;
  if (tid == 0) {                      // the weights do not depend on the previous kernel: asked for before its results
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
    for (int s = 0; s < pre; ++s) { mbar_expect(bars + s, SB); tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0); }
  }
  // (opus-55-opt-h100) the epilogue's operands asked for under the main loop: the conditioning (the step's, written before
  // the sampler) before the programmatic wait, the residual after it - ncu had a third of the stall samples on them
  const int r = tid >> 3, pp = tid & 7, row = m0 + r;
  const bool live = row < p.M;
  const size_t token = live ? (size_t)(row % p.period) : 0;
  const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
  uint4 gv[3], scv[3], shv[3];
  float4 a0v[3], a1v[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int gc = n0 + j * 64 + pp * 8;
    if (live) {
      gv[j] = __ldg(reinterpret_cast<const uint4*>(p.gate + oR + token * p.ldg + gc));
      if (p.out) {
        scv[j] = __ldg(reinterpret_cast<const uint4*>(p.scale + oN + token * p.lds + gc));
        shv[j] = __ldg(reinterpret_cast<const uint4*>(p.shift + oN + token * p.lds + gc));
      }
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0)
    for (int s = 0; s < pre; ++s) tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    if (live) {
      const float* ap = p.act + (size_t)row * 768 + n0 + j * 64 + pp * 8;
      a0v[j] = *reinterpret_cast<const float4*>(ap); a1v[j] = *reinterpret_cast<const float4*>(ap + 4);
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK * 2), sX_u = smem_u32(sX);
  float acc[BM / 2];
  const bool mma = wg < NW;
  mbar_wait(bars + 0, 0);
  if (mma) stepF16<BM, 0>(acc, sW_u, sX_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    if (mma) stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      if (mma) wgmma_wait<2>();
      __syncthreads();
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
      }
    }
  }
  if (mma) wgmma_wait<0>();
  __syncthreads();
  if (mma) {                                    // the f16 products into [BM rows][64 columns] a warpgroup, 128-byte swizzled
    const uint32_t sO_u = smem_u32(sm + wg * 8192);
    const int mtx = lane >> 3;
    const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
    for (int c2 = 0; c2 < BM / 16; ++c2) {
      const int g0 = 2 * c2;
      const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
      const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]);
      const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]);
      const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
      stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
    }
  }
  __syncthreads();
  // the epilogue: 8 threads a row, each three 8-column granules (one in each warpgroup's 64)
  float v[3][8];
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int gc = n0 + j * 64 + pp * 8;
    const uint4 yv = *reinterpret_cast<const uint4*>(sm + j * 8192 + r * 128 + ((pp ^ (r & 7)) << 4));
    if (live) {
      float* ap = p.act + (size_t)row * 768 + gc;
      const float4 a0 = a0v[j], a1 = a1v[j];
      const half* y = reinterpret_cast<const half*>(&yv);
      const half* g = reinterpret_cast<const half*>(&gv[j]);
      v[j][0] = a0.x; v[j][1] = a0.y; v[j][2] = a0.z; v[j][3] = a0.w;
      v[j][4] = a1.x; v[j][5] = a1.y; v[j][6] = a1.z; v[j][7] = a1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        v[j][e] += __half2float(y[e]) * ::sigm(__half2float(g[e]));
        s += v[j][e]; ss += v[j][e] * v[j][e];
      }
      *reinterpret_cast<float4*>(ap) = make_float4(v[j][0], v[j][1], v[j][2], v[j][3]);
      *reinterpret_cast<float4*>(ap + 4) = make_float4(v[j][4], v[j][5], v[j][6], v[j][7]);
    }
  }
  if (!p.out) return;                  // (uniform: no DSMEM, no cluster barrier)
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if (pp == 0) red[r] = make_float2(s, ss);
  clusterSync();
  if (live) {
    float S = 0.f, SS = 0.f;
#pragma unroll
    for (unsigned q = 0; q < 4; ++q) { const float2 t = ldCluster(&red[r], q); S += t.x; SS += t.y; }
    const float mean = S * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf(SS * (1.f / 768.f) - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int gc = n0 + j * 64 + pp * 8;
      const half* sc = reinterpret_cast<const half*>(&scv[j]);
      const half* sh = reinterpret_cast<const half*>(&shv[j]);
      uint4 o;
      half* oh = reinterpret_cast<half*>(&o);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        oh[e] = __float2half(::sigmH(__half2float(sc[e])) * ((v[j][e] - mean) * inv) + __half2float(sh[e]));
      *reinterpret_cast<uint4*>(p.out + (size_t)row * 768 + gc) = o;
    }
  }
  clusterSync();                       // (no CTA leaves while another still reads its partials)
#endif
}

inline bool use(int M, int K) {
  static const bool on = getenv("AF3_CTLN") && atoi(getenv("AF3_CTLN"));     // (off: slower - dev/opus/NOTES.md)
  return on && hopperKernels() && !ADA_RAW && (K == 768 || K == 1536) && M >= 96;
}
// act[M][768] += (x[M][K] W) * sigmoid(gate[token]); out = sigmoid(scale[token]) LN(act) + shift[token] (when out)
inline void run(const half* x, const half* wKMajor, int M, int K, float* act, const half* gate, int ldg,
                const half* scale, const half* shift, int lds, half* out, int period) {
  static bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(ctLn90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); attr = true; }
  P p{};
  dgemm90::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, 768, (size_t)K * 2, BK, BW);
  dgemm90::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, BM);
  p.act = act; p.gate = gate; p.scale = scale; p.shift = shift; p.out = out;
  p.M = M; p.K = K; p.ldg = ldg; p.lds = lds; p.period = period;
  pdlLaunch(ctLn90K, dim3(4, (unsigned)((M + BM - 1) / BM)), dim3(NTHR), (size_t)SMEM, p);
}
}  // namespace ctln90
