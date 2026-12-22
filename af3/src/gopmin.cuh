// The grouped outer product's front end in one kernel (chai-1's): LayerNorm of an alignment row's 64 channels, both
// projections (64 -> 64 left, 64 -> 64 right) on the tensor cores, the row's mask, and the group-major f16 layout
// Lg, Rg [g][row][k] the product reads - where there were a float LayerNorm, two TF32 GEMMs over float rows and a layout
// pass (51 ms of chai-1's trunk at 261 tokens x 7,907 rows on an A100; this 1.x ms a call).
// A block is 64 rows: the normed rows f16 in shared memory, their A fragments held; the two weights [k][64] side by
// side as one [64][128] B tile.
#pragma once
namespace gopm {
// (GROUPED false: the plain outer product mean's front end - AlphaFold 3's and Boltz-2's 64 -> 32 + 32 - L and R row-major
// [row][O], masked: its LayerNorm, stacked projection and mask pass in one)
constexpr int CM = 64, K = 8, R = 64, LDA = CM * 2 + 16;
template <int O> constexpr size_t SMEM = (size_t)R * LDA + (size_t)CM * (2 * O * 2 + 16);
template <int O, bool GROUPED>
__global__ void __launch_bounds__(128, 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ wl,
    const half* __restrict__ wr, const float* __restrict__ mask, half* __restrict__ Lg, half* __restrict__ Rg, size_t rows) {
  constexpr int NC = 2 * O, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  cpCommit();
  {  // LayerNorm: two adjacent lanes a row, 32 channels each
    const int lr = threadIdx.x >> 1, hf = threadIdx.x & 1;
    const size_t r = row0 + lr;
    float xv[32], s = 0.f, ss = 0.f;
    const float4* x = reinterpret_cast<const float4*>(msa + (r < rows ? r : 0) * CM + hf * 32);
#pragma unroll
    for (int q = 0; q < 8; ++q) { const float4 v = x[q]; xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w; }
#pragma unroll
    for (int c = 0; c < 32; ++c) { s += xv[c]; ss += xv[c] * xv[c]; }
    s += __shfl_xor_sync(~0u, s, 1); ss += __shfl_xor_sync(~0u, ss, 1);
    const float mean = s / CM, inv = r < rows ? rsqrtf(ss / CM - mean * mean + 1e-5f) : 0.f;
    half2* y = reinterpret_cast<half2*>(As + lr * LDA + hf * 64);
#pragma unroll
    for (int c = 0; c < 32; c += 2) {
      const int ch = hf * 32 + c;
      y[c >> 1] = r < rows ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                               (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                           : __floats2half2_rn(0.f, 0.f);
    }
  }
  cpWait<0>();
  __syncthreads();
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? Lg : Rg) + (GROUPED ? (size_t)(cc / K) * rows * K + (cc % K) : (size_t)cc);
    constexpr int LD = GROUPED ? K : O;
    if (ra < rows) *reinterpret_cast<half2*>(dst + ra * LD) = __floats2half2_rn(acc[nt][0] * ma, acc[nt][1] * ma);
    if (rb < rows) *reinterpret_cast<half2*>(dst + rb * LD) = __floats2half2_rn(acc[nt][2] * mb, acc[nt][3] * mb);
  }
}
inline bool has(int Cm, int o, int k) { return ccMajor() >= 8 && Cm == CM && o == 64 && k == K; }
inline bool hasPlain(int Cm, int o) { return ccMajor() >= 8 && Cm == CM && o == 32; }
inline void run(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                half* Lg, half* Rg, size_t rows) {
  inK<64, true><<<(unsigned)((rows + R - 1) / R), 128, SMEM<64>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, Lg, Rg, rows);
  CK(cudaGetLastError());
}
inline void runPlain(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                     half* L, half* Rr, size_t rows) {
  inK<32, false><<<(unsigned)((rows + R - 1) / R), 128, SMEM<32>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}

// Fused linear row-major f16 OPM front-end (CM=64, O=32):
// Each CTA processes NT*64 contiguous rows (NT=4 => 256 rows, 4x weight reuse in Bs),
// computes LayerNorm once in 16-lane coalesced float4 bursts, optionally emits lnAtt (WRITE_ATT=true,
// eliminating the entire lnOpm HBM round-trip on MSA blocks 0..2), runs wl/wr mma16816, applies mask,
// and writes L/R in coalesced 16B uint4 bursts with PDL overlap.
constexpr size_t SMEM16_DUAL = (size_t)3 * R * (CM * 2 + 16);  // Bs + As + sOut = 27,648 B
template <bool WRITE_ATT>
__global__ void __launch_bounds__(128, 6)
inK16Dual(const float* __restrict__ msa,
          const float* __restrict__ lnS0, const float* __restrict__ lnO0,
          half* __restrict__ lnAtt, const float* __restrict__ lnS1, const float* __restrict__ lnO1,
          const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
          half* __restrict__ L, half* __restrict__ Rr, size_t rows, int NT) {
  constexpr int O = 32, NC = 64, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs   = sm;
  unsigned char* As   = Bs + (size_t)CM * LDB;
  unsigned char* sOut = As + (size_t)R * LDA;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int lane16 = tid & 15, rBase8 = tid >> 4;
  const int q4 = tid & 3, rBase32 = tid >> 2;
  const int c0 = lane16 * 4;

#pragma unroll
  for (int p = tid; p < CM * NC / 8; p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bs + k * LDB + q * 16, (q < 4 ? wl : wr) + (size_t)k * O + (q & 3) * 8, true);
  }
  cpCommit();

  const float s0_0 = __ldg(lnS0 + c0),     s0_1 = __ldg(lnS0 + c0 + 1),
              s0_2 = __ldg(lnS0 + c0 + 2), s0_3 = __ldg(lnS0 + c0 + 3);
  const float o0_0 = __ldg(lnO0 + c0),     o0_1 = __ldg(lnO0 + c0 + 1),
              o0_2 = __ldg(lnO0 + c0 + 2), o0_3 = __ldg(lnO0 + c0 + 3);
  float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f;
  float o1_0 = 0.f, o1_1 = 0.f, o1_2 = 0.f, o1_3 = 0.f;
  if constexpr (WRITE_ATT) {
    s1_0 = __ldg(lnS1 + c0);     s1_1 = __ldg(lnS1 + c0 + 1);
    s1_2 = __ldg(lnS1 + c0 + 2); s1_3 = __ldg(lnS1 + c0 + 3);
    o1_0 = __ldg(lnO1 + c0);     o1_1 = __ldg(lnO1 + c0 + 1);
    o1_2 = __ldg(lnO1 + c0 + 2); o1_3 = __ldg(lnO1 + c0 + 3);
  }

  PDL_WAIT();
  const size_t ctaRow0 = (size_t)blockIdx.x * (NT * R);
  if (ctaRow0 >= rows) { PDL_TRIGGER(); return; }

  for (int it = 0; it < NT; ++it) {
    const size_t row0 = ctaRow0 + (size_t)it * R;
    if (row0 >= rows) break;

    // LayerNorm: 16 threads/row (each loads 1 float4 = 16 B => 256 B coalesced/row), 4 batches x 2 rows = 64 rows
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int lr0 = b * 16 + rBase8, lr1 = lr0 + 8;
      const size_t r0 = row0 + lr0, r1 = row0 + lr1;
      const bool ok0 = r0 < rows, ok1 = r1 < rows;
      const float4 v0 = ok0 ? *reinterpret_cast<const float4*>(msa + r0 * CM + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 v1 = ok1 ? *reinterpret_cast<const float4*>(msa + r1 * CM + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
      auto doRow = [&](int lr, size_t r, bool ok, const float4& v) {
        float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int off = 8; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const float mean = s * (1.f / (float)CM);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
        for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = ok ? rsqrtf(ss * (1.f / (float)CM) + 1e-5f) : 0.f;
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
        union { half2 h2[2]; uint2 u2; } p0;
        p0.h2[0] = ok ? __floats2half2_rn(fmaf(n0, s0_0, o0_0), fmaf(n1, s0_1, o0_1)) : __floats2half2_rn(0.f, 0.f);
        p0.h2[1] = ok ? __floats2half2_rn(fmaf(n2, s0_2, o0_2), fmaf(n3, s0_3, o0_3)) : __floats2half2_rn(0.f, 0.f);
        *reinterpret_cast<uint2*>(As + lr * LDA + lane16 * 8) = p0.u2;
        if constexpr (WRITE_ATT) {
          if (ok) {
            union { half2 h2[2]; uint2 u2; } p1;
            p1.h2[0] = __floats2half2_rn(fmaf(n0, s1_0, o1_0), fmaf(n1, s1_1, o1_1));
            p1.h2[1] = __floats2half2_rn(fmaf(n2, s1_2, o1_2), fmaf(n3, s1_3, o1_3));
            *reinterpret_cast<uint2*>(lnAtt + r * CM + c0) = p1.u2;
          }
        }
      };
      doRow(lr0, r0, ok0, v0);
      doRow(lr1, r1, ok1, v1);
    }
    if (it == 0) cpWait<0>();
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const int sa = warp * 16 + g, sb = sa + 8;
    const size_t ra = row0 + sa, rb = row0 + sb;
    const float ma = ra < rows ? __ldg(mask + ra) : 0.f;
    const float mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(sOut + sa * LDB + c * 2) = __floats2half2_rn(acc[nt][0] * ma, acc[nt][1] * ma);
      *reinterpret_cast<half2*>(sOut + sb * LDB + c * 2) = __floats2half2_rn(acc[nt][2] * mb, acc[nt][3] * mb);
    }
    __syncthreads();
    if (it + 1 == NT || row0 + R >= rows) PDL_TRIGGER();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = p * 32 + rBase32;
      const size_t gr = row0 + r;
      if (gr < rows) {
        *reinterpret_cast<uint4*>(L  + gr * O + q4 * 8) = *reinterpret_cast<const uint4*>(sOut + r * LDB + q4 * 16);
        *reinterpret_cast<uint4*>(Rr + gr * O + q4 * 8) = *reinterpret_cast<const uint4*>(sOut + r * LDB + 64 + q4 * 16);
      }
    }
  }
}

inline void runPlainDual(const float* msa, const float* lnS0, const float* lnO0,
                         half* lnAtt, const float* lnS1, const float* lnO1,
                         const half* wl, const half* wr, const float* mask,
                         half* L, half* Rr, size_t rows) {
  // (AF3_IN16_NT: row tiles a block; 0 = as few as fill the card's 6-block slots in one wave - 4176 tiles at 261 tokens were
  // 1044 blocks of 4 against 792 slots, a third-full second wave; 6 a block is 696 blocks, one wave)
  static const int ntEnv = getenv("AF3_IN16_NT") ? atoi(getenv("AF3_IN16_NT")) : 0;
  static const int slots = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return 6 * s; }();
  const size_t tiles = (rows + R - 1) / R;
  const int NT = ntEnv > 0 ? ntEnv : (int)std::max<size_t>(4, (tiles + slots - 1) / slots);
  const dim3 grid((unsigned)((tiles + NT - 1) / NT));
  if (lnAtt) pdlLaunch(inK16Dual<true>,  grid, dim3(128), SMEM16_DUAL, msa, lnS0, lnO0, lnAtt, lnS1, lnO1, wl, wr, mask, L, Rr, rows, NT);
  else       pdlLaunch(inK16Dual<false>, grid, dim3(128), SMEM16_DUAL, msa, lnS0, lnO0, nullptr, nullptr, nullptr, wl, wr, mask, L, Rr, rows, NT);
  CK(cudaGetLastError());
}

// Transposed f16 OPM front-end for Hopper opm16Fused90 (#261):
// BT=4 adjacent tokens x RS=64 S-rows per CTA; fuses LayerNorm (+ optional DUAL lnAtt), wl/wr mma16816, mask,
// and coalesced 128B transposed stores into conflict-free Lcg[4][nPad8*8][Sp] (row=(tok>>3)*64 + cl*8 + (tok&7))
// and Rt[n*32][Sp], zero-padded past S up to Sp and past n up to nPad8.
constexpr int TSTR16 = 64 + 8;  // 72 halfs = 144 B (avoids SMEM bank conflict)
constexpr size_t SMEM16_TRANS =
    (size_t)CM * (64 * 2 + 16)       // Bs: 9216 B
  + (size_t)R * LDA                  // As: 9216 B
  + (size_t)64 * TSTR16 * 2          // sT[64][72] half: 9216 B
  + (size_t)64 * 4 * sizeof(float);  // sMask[64][4]: 1024 B (total = 28672 B)

template <bool DUAL, bool MID5 = false>
__global__ void __launch_bounds__(128, 4)
inK16TiledTrans(const float* __restrict__ msa,
                const float* __restrict__ lnS0, const float* __restrict__ lnO0,
                half* __restrict__ lnAtt, const float* __restrict__ lnS1, const float* __restrict__ lnO1,
                const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
                half* __restrict__ Lcg, half* __restrict__ Rt,
                int S, int Sp, int n, int nPad8, float scaleL = 1.f, float scaleR = 1.f) {
  constexpr int O = 32, NC = 64, LDB = NC * 2 + 16, BT = 4;
  const int tok0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM * LDB;
  half* sT = reinterpret_cast<half*>(As + (size_t)R * LDA);
  float* sMask = reinterpret_cast<float*>(sT + (size_t)NC * TSTR16);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;
  const int l16 = tid & 15, c0 = l16 * 4;
  const int colBase = tid >> 3, seg = (tid & 7) * 8;

#pragma unroll
  for (int p = tid; p < CM * NC / 8; p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bs + k * LDB + q * 16, (q < 4 ? wl : wr) + (size_t)k * O + (q & 3) * 8, true);
  }
  cpCommit();

  const float s0_0 = __ldg(lnS0 + c0), s0_1 = __ldg(lnS0 + c0 + 1), s0_2 = __ldg(lnS0 + c0 + 2), s0_3 = __ldg(lnS0 + c0 + 3);
  const float o0_0 = __ldg(lnO0 + c0), o0_1 = __ldg(lnO0 + c0 + 1), o0_2 = __ldg(lnO0 + c0 + 2), o0_3 = __ldg(lnO0 + c0 + 3);
  float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f, o1_0 = 0.f, o1_1 = 0.f, o1_2 = 0.f, o1_3 = 0.f;
  if constexpr (DUAL) {
    s1_0 = __ldg(lnS1 + c0); s1_1 = __ldg(lnS1 + c0 + 1); s1_2 = __ldg(lnS1 + c0 + 2); s1_3 = __ldg(lnS1 + c0 + 3);
    o1_0 = __ldg(lnO1 + c0); o1_1 = __ldg(lnO1 + c0 + 1); o1_2 = __ldg(lnO1 + c0 + 2); o1_3 = __ldg(lnO1 + c0 + 3);
  }

  PDL_WAIT();
  if (tok0 >= nPad8 || s0 >= Sp) { cpWait<0>(); PDL_TRIGGER(); return; }

#pragma unroll
  for (int r0 = 0; r0 < R; r0 += 32) {
    const int r = r0 + (tid >> 2), t = tid & 3;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? __ldg(mask + (size_t)s * n + tok) : 0.f;
  }
  cpWait<0>();
  __syncthreads();

  const int ntok = min(BT, nPad8 - tok0);
  float4 xpre[8];
  auto prefetchX = [&](int t) {
    const int tk = tok0 + t;
    const bool tokOk = tk < n;
    const int sbase = s0 + (tid >> 4);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int s = sbase + b * 8;
      xpre[b] = (tokOk && s < S) ? __ldg(reinterpret_cast<const float4*>(msa + ((size_t)s * n + tk) * CM) + l16)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  prefetchX(0);

  for (int t = 0; t < ntok; ++t) {
    const int tok = tok0 + t;
    if (tok >= n) {
      if (t + 1 == ntok) PDL_TRIGGER();
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int col = colBase; col < O; col += 16) {
        const int cg = col >> 3, cl = col & 7;
        const int rowL = (tok >> 3) * 64 + cl * 8 + (tok & 7);
        *reinterpret_cast<uint4*>(Lcg + ((size_t)cg * nPad8 * 8 + rowL) * Sp + s0 + seg) = z4;
      }
      continue;
    }
    float4 xv[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) xv[b] = xpre[b];
    if (t + 1 < ntok) prefetchX(t + 1);

#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int lr = b * 8 + (tid >> 4), s = s0 + lr;
      const bool ok = s < S;
      const float4 v = xv[b];
      float sm1 = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int off = 8; off; off >>= 1) sm1 += __shfl_xor_sync(~0u, sm1, off);
      const float mean = sm1 * (1.f / (float)CM);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
      for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
      const float inv = ok ? rsqrtf(ss * (1.f / (float)CM) + 1e-5f) : 0.f;
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
      union { half2 h2[2]; uint2 u2; } p0;
      p0.h2[0] = ok ? __floats2half2_rn(fmaf(n0, s0_0, o0_0), fmaf(n1, s0_1, o0_1)) : __floats2half2_rn(0.f, 0.f);
      p0.h2[1] = ok ? __floats2half2_rn(fmaf(n2, s0_2, o0_2), fmaf(n3, s0_3, o0_3)) : __floats2half2_rn(0.f, 0.f);
      *reinterpret_cast<uint2*>(As + lr * LDA + c0 * 2) = p0.u2;
      if constexpr (DUAL) {
        if (ok) {
          union { half2 h2[2]; uint2 u2; } p1;
          p1.h2[0] = __floats2half2_rn(fmaf(n0, s1_0, o1_0), fmaf(n1, s1_1, o1_1));
          p1.h2[1] = __floats2half2_rn(fmaf(n2, s1_2, o1_2), fmaf(n3, s1_3, o1_3));
          *reinterpret_cast<uint2*>(lnAtt + ((size_t)s * n + tok) * CM + c0) = p1.u2;
        }
      }
    }
    __syncthreads();

    float acc[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const float maL = sMask[sa * BT + t] * scaleL, mbL = sMask[sb_row * BT + t] * scaleL;
    const float maR = sMask[sa * BT + t] * scaleR, mbR = sMask[sb_row * BT + t] * scaleR;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float ma = (nt < 4) ? maL : maR, mb = (nt < 4) ? mbL : mbR;
      const int c = nt * 8 + tig * 2;
      half* b0 = sT + (size_t)c * TSTR16;
      b0[sa]              = __float2half_rn(acc[nt][0] * ma);
      b0[TSTR16 + sa]     = __float2half_rn(acc[nt][1] * ma);
      b0[sb_row]          = __float2half_rn(acc[nt][2] * mb);
      b0[TSTR16 + sb_row] = __float2half_rn(acc[nt][3] * mb);
    }
    __syncthreads();
    if (t + 1 == ntok) PDL_TRIGGER();
    auto trimU4 = [](uint4 v) -> uint4 {
      if constexpr (!MID5) return v;
      auto opmMid5 = [](uint32_t w) -> uint32_t {
        // SWAR (ChatGPT-verified over all 65,536 half patterns): matches 5-bit midpoint on all finite
        // normals, clears five low bits of subnormals, preserving signed zero, keeps all Inf/NaN payloads verbatim.
        const uint32_t z = w & 0x7fff7fffu;
        const uint32_t A = z + 0x04000400u;                 // bit 15 = 1 iff nonfinite (Inf/NaN)
        const uint32_t B = z + 0x7c007c00u;                 // bit 15 = 1 iff exp != 0
        const uint32_t nonfin = (A >> 15) & 0x00010001u;
        const uint32_t normal = ((A ^ B) >> 15) & 0x00010001u;
        return (w & (0xffe0ffe0u | (nonfin * 0x1fu))) | (normal << 4);
      };
      return make_uint4(opmMid5(v.x), opmMid5(v.y), opmMid5(v.z), opmMid5(v.w));
    };
#pragma unroll
    for (int col = colBase; col < O; col += 16) {
      const int cg = col >> 3, cl = col & 7;
      const int rowL = (tok >> 3) * 64 + cl * 8 + (tok & 7);
      *reinterpret_cast<uint4*>(Lcg + ((size_t)cg * nPad8 * 8 + rowL) * Sp + s0 + seg) =
          trimU4(*reinterpret_cast<const uint4*>(sT + col * TSTR16 + seg));
      *reinterpret_cast<uint4*>(Rt + (size_t)(tok * O + col) * Sp + s0 + seg) =
          trimU4(*reinterpret_cast<const uint4*>(sT + (O + col) * TSTR16 + seg));
    }
    if (t + 1 < ntok) __syncthreads();
  }
}

inline void runPlain16Trans(const float* msa, const float* lnS0, const float* lnO0,
                            half* lnAtt, const float* lnS1, const float* lnO1,
                            const half* wl, const half* wr, const float* mask,
                            half* Lcg, half* Rt, int S, int Sp, int n, int nPad8,
                            float scaleL = 1.f, float scaleR = 1.f, bool mid5 = false) {
  const dim3 grid((unsigned)((nPad8 + 3) / 4), (unsigned)(Sp / 64));
  if (mid5) {
    if (lnAtt) pdlLaunch(inK16TiledTrans<true, true>,  grid, dim3(128), SMEM16_TRANS, msa, lnS0, lnO0, lnAtt, lnS1, lnO1, wl, wr, mask, Lcg, Rt, S, Sp, n, nPad8, scaleL, scaleR);
    else       pdlLaunch(inK16TiledTrans<false, true>, grid, dim3(128), SMEM16_TRANS, msa, lnS0, lnO0, nullptr, nullptr, nullptr, wl, wr, mask, Lcg, Rt, S, Sp, n, nPad8, scaleL, scaleR);
  } else {
    if (lnAtt) pdlLaunch(inK16TiledTrans<true, false>,  grid, dim3(128), SMEM16_TRANS, msa, lnS0, lnO0, lnAtt, lnS1, lnO1, wl, wr, mask, Lcg, Rt, S, Sp, n, nPad8, scaleL, scaleR);
    else       pdlLaunch(inK16TiledTrans<false, false>, grid, dim3(128), SMEM16_TRANS, msa, lnS0, lnO0, nullptr, nullptr, nullptr, wl, wr, mask, Lcg, Rt, S, Sp, n, nPad8, scaleL, scaleR);
  }
  CK(cudaGetLastError());
}

// Transposed FP8 e4m3 front-end for outerProductMean & groupedOuterProduct:
// GROUP_K == 0: produces Lt8[n*O][Sp] and Rt8[n*O][Sp] directly.
// GROUP_K > 0 (Chai-1 grouped OPM, O=64, GROUP_K=8): produces Lt8[G][n*GROUP_K][Sp] and Rt8[G][n*GROUP_K][Sp].
// (scale8 = 4.f covers |v| <= 112.0 with full e4m3 mantissa; zero-padded past S up to Sp).
// Supports CM=64 (!LN_GIVEN or LN_GIVEN) and CM=128 (LN_GIVEN, e.g. Protenix-2 / OpenDDE).
template <int CM8, int O> constexpr size_t SMEM8 = (size_t)R * (CM8 * 2 + 16) + (size_t)CM8 * (2 * O * 2 + 16);
template <int CM8, int O, bool LN_GIVEN, int GROUP_K = 0>
__global__ void __launch_bounds__(128, 4)
inK8(const float* __restrict__ msa, const half* __restrict__ lnIn,
     const float* __restrict__ lnS, const float* __restrict__ lnO,
     const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
     uint8_t* __restrict__ Lt8, uint8_t* __restrict__ Rt8,
     int S, int Sp, int n, float scale8) {
  constexpr int NC = 2 * O, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm;
  unsigned char* Bs = sm + (size_t)R * LDA8;
  const int tok = blockIdx.x, s0 = blockIdx.y * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if constexpr (LN_GIVEN) {
#pragma unroll
    for (int p = threadIdx.x; p < R * (CM8 / 8); p += 128) {
      const int lr = p / (CM8 / 8), q = p % (CM8 / 8);
      const int s = s0 + lr;
      const size_t r = (size_t)(s < S ? s : 0) * n + tok;
      cpAsync16(As + lr * LDA8 + q * 16, lnIn + r * CM8 + q * 8, s < S);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();
  } else {
    cpCommit();
    constexpr int CH = CM8 / 2;
    const int lr = threadIdx.x >> 1, hf = threadIdx.x & 1;
    const int s = s0 + lr;
    const bool ok = s < S;
    const size_t r = (size_t)(ok ? s : 0) * n + tok;
    float xv[CH], sum = 0.f, ss = 0.f;
    const float4* x = reinterpret_cast<const float4*>(msa + r * CM8 + hf * CH);
#pragma unroll
    for (int q = 0; q < CH / 4; ++q) {
      const float4 v = ok ? x[q] : make_float4(0.f, 0.f, 0.f, 0.f);
      xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w;
    }
#pragma unroll
    for (int c = 0; c < CH; ++c) { sum += xv[c]; ss += xv[c] * xv[c]; }
    sum += __shfl_xor_sync(~0u, sum, 1); ss += __shfl_xor_sync(~0u, ss, 1);
    const float mean = sum / (float)CM8, inv = ok ? rsqrtf(ss / (float)CM8 - mean * mean + 1e-5f) : 0.f;
    half2* y = reinterpret_cast<half2*>(As + lr * LDA8 + hf * CH * 2);
#pragma unroll
    for (int c = 0; c < CH; c += 2) {
      const int ch = hf * CH + c;
      y[c >> 1] = ok ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                         (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                     : __floats2half2_rn(0.f, 0.f);
    }
    cpWait<0>();
    __syncthreads();
  }
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM8 / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  __syncthreads();
  // Stage transposed e4m3 into sT[2][O][80] inside sm (5120 B for O=32, 10240 B for O=64 <= SMEM8)
  constexpr int TSTR = 80;
  uint8_t* sT = sm;
  const int sa = warp * 16 + g, sb = sa + 8;
  const float ma = (s0 + sa < S) ? (__ldg(mask + (size_t)(s0 + sa) * n + tok) * scale8) : 0.f;
  const float mb = (s0 + sb < S) ? (__ldg(mask + (size_t)(s0 + sb) * n + tok) * scale8) : 0.f;
  auto q8 = [](float v) -> uint8_t { __nv_fp8_e4m3 e(v); return *reinterpret_cast<const uint8_t*>(&e); };
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2;
    const int side = c >= O ? 1 : 0, cc = c & (O - 1);
    uint8_t* base = sT + (side * O + cc) * TSTR;
    base[sa]        = q8(acc[nt][0] * ma);
    base[TSTR + sa] = q8(acc[nt][1] * ma);
    base[sb]        = q8(acc[nt][2] * mb);
    base[TSTR + sb] = q8(acc[nt][3] * mb);
  }
  __syncthreads();
  const int colBase = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 16;
  if (s0 + seg < Sp) {
#pragma unroll
    for (int col = colBase; col < O; col += 32) {
      size_t dstRow;
      if constexpr (GROUP_K > 0) {
        const int gg = col / GROUP_K, kk = col % GROUP_K;
        dstRow = (((size_t)gg * n + tok) * GROUP_K + kk) * Sp + s0 + seg;
      } else {
        dstRow = (size_t)(tok * O + col) * Sp + s0 + seg;
      }
      *reinterpret_cast<uint4*>(Lt8 + dstRow) = *reinterpret_cast<const uint4*>(sT + col * TSTR + seg);
      *reinterpret_cast<uint4*>(Rt8 + dstRow) = *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg);
    }
  }
}
inline bool hasPlain8(int Cm, int o, bool lnGiven) {
  return ccMajor() >= 9 && o == 32 && (Cm == 64 || (Cm == 128 && lnGiven));
}
inline bool hasGrouped8(int Cm, int o, int k) {
  return ccMajor() >= 9 && Cm == CM && o == 64 && k == K;
}
// Tiled FP8 OPM front-end (BT=4 adjacent tokens x RS=128 rows of s per CTA):
// loads Bs weights once (8x less L2 traffic), coalesces mask loads, double-buffers As for LN_GIVEN,
// and writes full 128-byte aligned cache lines per column to Lt8/Rt8 (fixing 64B half-line stores).
template <int CM8, int O, bool LN_GIVEN>
constexpr size_t SMEM8_TILED =
    (size_t)CM8 * (2 * O * 2 + 16)
  + (size_t)(LN_GIVEN ? 2 : 1) * R * (CM8 * 2 + 16)
  + (size_t)2 * O * (128 + 16)
  + (size_t)128 * 4 * sizeof(float)
  + (LN_GIVEN ? 0 : (size_t)2 * CM8 * sizeof(float));

// (DUAL: the msa attention's LayerNorm of the same rows written beside, lnAtt - layerNormDualK's second output, so the
// non-last MSA blocks of the 8-bit path read the f32 MSA once: opus-55-opt-h100)
template <int CM8, int O, bool LN_GIVEN, bool DUAL = false>
__global__ void __launch_bounds__(128, 4)
inK8Tiled(const float* __restrict__ msa, const half* __restrict__ lnIn,
          const float* __restrict__ lnS, const float* __restrict__ lnO,
          const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
          uint8_t* __restrict__ Lt8, uint8_t* __restrict__ Rt8,
          int S, int Sp, int n, float scale8,
          half* __restrict__ lnAtt = nullptr, const float* __restrict__ lnS1 = nullptr, const float* __restrict__ lnO1 = nullptr) {
  constexpr int BT = 4, RS = 128, NC = 2 * O, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16, TSTR = RS + 16;
  constexpr int NST = LN_GIVEN ? 2 : 1;
  const int tok0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * RS;
  const int ntok = min(BT, n - tok0);
  if (ntok <= 0) return;
  const int nIter = ntok * 2;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM8 * LDB;
  uint8_t* sT = As + (size_t)NST * R * LDA8;
  float* sMask = reinterpret_cast<float*>(sT + (size_t)2 * O * TSTR);
  float* sLnS = sMask + RS * BT;
  float* sLnO = sLnS + CM8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;

#pragma unroll
  for (int p = tid; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if constexpr (!LN_GIVEN) {
    if (tid < CM8) { sLnS[tid] = lnS[tid]; sLnO[tid] = lnO[tid]; }
    if constexpr (DUAL) if (tid < CM8) { sLnO[CM8 + tid] = lnS1[tid]; sLnO[2 * CM8 + tid] = lnO1[tid]; }
  }
  PDL_WAIT();
  auto loadAs = [&](unsigned char* dstAs, int it) {
    const int tok = tok0 + (it >> 1);
    const int sb = s0 + (it & 1) * R;
#pragma unroll
    for (int p = tid; p < R * (CM8 / 8); p += 128) {
      const int lr = p / (CM8 / 8), q = p % (CM8 / 8);
      const int s = sb + lr;
      const size_t r = (size_t)(s < S ? s : 0) * n + tok;
      cpAsync16(dstAs + lr * LDA8 + q * 16, lnIn + r * CM8 + q * 8, s < S);
    }
  };
  if constexpr (LN_GIVEN) {
    loadAs(As, 0);
    cpCommit();
  } else {
    cpCommit();
  }
#pragma unroll
  for (int r0 = 0; r0 < RS; r0 += 32) {
    const int r = r0 + (tid >> 2), t = tid & 3;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? (__ldg(mask + (size_t)s * n + tok) * scale8) : 0.f;
  }
  if constexpr (!LN_GIVEN) {
    cpWait<0>();
    __syncthreads();
  }

  auto q8 = [](float v) -> uint8_t { __nv_fp8_e4m3 e(v); return *reinterpret_cast<const uint8_t*>(&e); };
  const int colBase = tid >> 3, seg = (tid & 7) * 16;
  float4 xpre[8];
  auto prefetchX = [&](int it2) {
    if constexpr (!LN_GIVEN) {
      const int tk = tok0 + (it2 >> 1), sbase = s0 + (it2 & 1) * R + (tid >> 4), c4 = tid & 15;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int s = sbase + b * 8;
        xpre[b] = s < S ? __ldg(reinterpret_cast<const float4*>(msa + ((size_t)s * n + tk) * CM8) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
  };

  for (int it = 0; it < nIter; ++it) {
    const int t = it >> 1, h = it & 1, tok = tok0 + t, sb = s0 + h * R;
    unsigned char* curAs = LN_GIVEN ? (As + (size_t)(it & 1) * R * LDA8) : As;
    if constexpr (LN_GIVEN) {
      if (it + 1 < nIter) {
        loadAs(As + (size_t)((it + 1) & 1) * R * LDA8, it + 1);
        cpCommit();
        cpWait<1>();
      } else {
        cpWait<0>();
      }
      __syncthreads();
    } else {
      // (16 threads a row, one float4 each: a warp's load is two rows' 512 contiguous bytes - the half-row-a-thread form
      // touched 32 lines an instruction and ran at L1's limit, 3x the LN_GIVEN kernel's time. Rows loaded one
      // iteration ahead into xpre, under the previous MMAs and stores)
      static_assert(CM8 == 64, "inK8Tiled: the coalesced LN reads 64 channels");
      if (it == 0) prefetchX(0);
      float4 xv[8];
#pragma unroll
      for (int b = 0; b < 8; ++b) xv[b] = xpre[b];
      if (it + 1 < nIter) prefetchX(it + 1);
      const int l16 = tid & 15, c0 = l16 * 4;
      const float4 g0 = *reinterpret_cast<const float4*>(sLnS + c0), b0 = *reinterpret_cast<const float4*>(sLnO + c0);
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int lr = b * 8 + (tid >> 4), s = sb + lr;
        const bool ok = s < S;
        const float4 v = xv[b];
        float sm1 = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int off = 8; off; off >>= 1) sm1 += __shfl_xor_sync(~0u, sm1, off);
        const float mean = sm1 * (1.f / (float)CM8);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
        for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
        const float inv = ok ? rsqrtf(ss * (1.f / (float)CM8) + 1e-5f) : 0.f;
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
        union { half2 h2[2]; uint2 u2; } p0;
        p0.h2[0] = __floats2half2_rn(ok ? fmaf(n0, g0.x, b0.x) : 0.f, ok ? fmaf(n1, g0.y, b0.y) : 0.f);
        p0.h2[1] = __floats2half2_rn(ok ? fmaf(n2, g0.z, b0.z) : 0.f, ok ? fmaf(n3, g0.w, b0.w) : 0.f);
        *reinterpret_cast<uint2*>(curAs + lr * LDA8 + c0 * 2) = p0.u2;
        if constexpr (DUAL) {
          if (ok) {
            const float4 g1 = *reinterpret_cast<const float4*>(sLnO + CM8 + c0), b1 = *reinterpret_cast<const float4*>(sLnO + 2 * CM8 + c0);
            union { half2 h2[2]; uint2 u2; } p1;
            p1.h2[0] = __floats2half2_rn(fmaf(n0, g1.x, b1.x), fmaf(n1, g1.y, b1.y));
            p1.h2[1] = __floats2half2_rn(fmaf(n2, g1.z, b1.z), fmaf(n3, g1.w, b1.w));
            *reinterpret_cast<uint2*>(lnAtt + ((size_t)s * n + tok) * CM8 + c0) = p1.u2;
          }
        }
      }
      __syncthreads();
    }

    float acc[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < CM8 / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const int rowOff = h * R;
    const float ma = sMask[(rowOff + sa) * BT + t];
    const float mb = sMask[(rowOff + sb_row) * BT + t];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      const int side = c >= O ? 1 : 0, cc = c & (O - 1);
      uint8_t* base = sT + (side * O + cc) * TSTR + rowOff;
      base[sa]            = q8(acc[nt][0] * ma);
      base[TSTR + sa]     = q8(acc[nt][1] * ma);
      base[sb_row]        = q8(acc[nt][2] * mb);
      base[TSTR + sb_row] = q8(acc[nt][3] * mb);
    }

    if (h == 1) {
      __syncthreads();
      if (it + 1 == nIter) PDL_TRIGGER();
      if (s0 + seg < Sp) {
#pragma unroll
        for (int col = colBase; col < O; col += 16) {
          const size_t dstRow = (size_t)(tok * O + col) * Sp + s0 + seg;
          *reinterpret_cast<uint4*>(Lt8 + dstRow) = *reinterpret_cast<const uint4*>(sT + col * TSTR + seg);
          *reinterpret_cast<uint4*>(Rt8 + dstRow) = *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg);
        }
      }
      if (it + 1 < nIter) __syncthreads();
    } else {
      __syncthreads();
    }
  }
}

inline bool hasDual8(int Cm, int Sp) {
  static const bool tiled = !(getenv("AF3_OPM8_TILED") && !atoi(getenv("AF3_OPM8_TILED")));
  static const bool dual = !(getenv("AF3_OPM8_DUAL") && !atoi(getenv("AF3_OPM8_DUAL")));
  return tiled && dual && Cm == 64 && Sp >= 128;
}
inline void runPlain8(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
                      const half* wl, const half* wr, const float* mask,
                      uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, int Cm, float scale8,
                      half* lnAtt = nullptr, const float* lnS1 = nullptr, const float* lnO1 = nullptr) {
  static const bool tiled = !(getenv("AF3_OPM8_TILED") && !atoi(getenv("AF3_OPM8_TILED")));
  static const bool carve = [] {
    cudaFuncSetAttribute(inK8Tiled<64, 32, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK8Tiled<64, 32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    return true;
  }();
  (void)carve;
  if (lnAtt) {
    const dim3 grid((unsigned)((n + 3) / 4), (unsigned)((Sp + 127) / 128));
    pdlLaunch(inK8Tiled<64, 32, false, true>, grid, dim3(128), SMEM8_TILED<64, 32, false> + 2 * 64 * sizeof(float),
              msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8, lnAtt, lnS1, lnO1);
    CK(cudaGetLastError());
    return;
  }
  if (tiled && Cm == 64 && Sp >= 128) {
    const dim3 grid((unsigned)((n + 3) / 4), (unsigned)((Sp + 127) / 128));
    if (lnIn) pdlLaunch(inK8Tiled<64, 32, true>, grid, dim3(128), SMEM8_TILED<64, 32, true>, msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8, nullptr, nullptr, nullptr);
    else      pdlLaunch(inK8Tiled<64, 32, false>, grid, dim3(128), SMEM8_TILED<64, 32, false>, msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8, nullptr, nullptr, nullptr);
    CK(cudaGetLastError());
    return;
  }
  const dim3 grid((unsigned)n, (unsigned)((Sp + R - 1) / R));
  if (Cm == 128) {
    inK8<128, 32, true><<<grid, 128, SMEM8<128, 32>, STREAM>>>(msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  } else if (lnIn) {
    inK8<64, 32, true><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  } else {
    inK8<64, 32, false><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  }
  CK(cudaGetLastError());
}

// Transposed + R-scattered e4m3 front-end for Hopper opm8Fused3WgK (#568):
// Writes Lcg8[4][nPad8*8][Sp] (8c x 8i tile rows, zero-padded past n and past S) and
// Rt8[n*32][Sp] with R-column inverse permutation matching stmatrix.m8n8.x4.b16 so outputW stays natural.
template <bool DUAL = false>
__global__ void __launch_bounds__(128, 4)
inK8TiledTrans(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO,
               const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
               uint8_t* __restrict__ Lcg8, uint8_t* __restrict__ Rt8,
               int S, int Sp, int n, int nPad8, float scaleL, float scaleR,
               half* __restrict__ lnAtt = nullptr, const float* __restrict__ lnS1 = nullptr, const float* __restrict__ lnO1 = nullptr) {
  constexpr int CM8 = 64, O = 32, BT = 4, RS = 128, NC = 2 * O, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16, TSTR = RS + 16;
  const int tok0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * RS;
  const int ntok = min(BT, nPad8 - tok0);
  if (ntok <= 0 || s0 >= Sp) return;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM8 * LDB;
  uint8_t* sT = As + (size_t)R * LDA8;
  float* sMask = reinterpret_cast<float*>(sT + (size_t)2 * O * TSTR);
  float* sLnS = sMask + RS * BT;
  float* sLnO = sLnS + CM8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;

#pragma unroll
  for (int p = tid; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if (tid < CM8) { sLnS[tid] = lnS[tid]; sLnO[tid] = lnO[tid]; }
  if constexpr (DUAL) if (tid < CM8) { sLnO[CM8 + tid] = lnS1[tid]; sLnO[2 * CM8 + tid] = lnO1[tid]; }
  PDL_WAIT();
  cpCommit();
#pragma unroll
  for (int r0 = 0; r0 < RS; r0 += 32) {
    const int r = r0 + (tid >> 2), t = tid & 3;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? __ldg(mask + (size_t)s * n + tok) : 0.f;
  }
  cpWait<0>();
  __syncthreads();

  auto q8 = [](float v) -> uint8_t { __nv_fp8_e4m3 e(v); return *reinterpret_cast<const uint8_t*>(&e); };
  const int colBase = tid >> 3, seg = (tid & 7) * 16;
  const int nIter = ntok * 2;
  float4 xpre[8];
  auto prefetchX = [&](int it2) {
    const int tk = tok0 + (it2 >> 1);
    const bool tokOk = tk < n;
    const int sbase = s0 + (it2 & 1) * R + (tid >> 4), c4 = tid & 15;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int s = sbase + b * 8;
      xpre[b] = (tokOk && s < S) ? __ldg(reinterpret_cast<const float4*>(msa + ((size_t)s * n + tk) * CM8) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  prefetchX(0);

  for (int it = 0; it < nIter; ++it) {
    const int t = it >> 1, h = it & 1, tok = tok0 + t, sb = s0 + h * R;
    if (tok >= n) {
      if (it + 1 < nIter) prefetchX(it + 1);
      if (h == 1) {
        if (it + 1 == nIter) PDL_TRIGGER();
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int col = colBase; col < O; col += 16) {
          const int cg = col >> 3, cl = col & 7;
          const size_t rowL = (size_t)cg * ((size_t)nPad8 * 8) + (size_t)(tok >> 3) * 64 + (size_t)cl * 8 + (tok & 7);
          *reinterpret_cast<uint4*>(Lcg8 + rowL * Sp + s0 + seg) = z4;
        }
      }
      continue;
    }
    float4 xv[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) xv[b] = xpre[b];
    if (it + 1 < nIter) prefetchX(it + 1);
    const int l16 = tid & 15, c0 = l16 * 4;
    const float4 g0 = *reinterpret_cast<const float4*>(sLnS + c0), b0 = *reinterpret_cast<const float4*>(sLnO + c0);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int lr = b * 8 + (tid >> 4), s = sb + lr;
      const bool ok = s < S;
      const float4 v = xv[b];
      float sm1 = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int off = 8; off; off >>= 1) sm1 += __shfl_xor_sync(~0u, sm1, off);
      const float mean = sm1 * (1.f / (float)CM8);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
      for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
      const float inv = ok ? rsqrtf(ss * (1.f / (float)CM8) + 1e-5f) : 0.f;
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
      union { half2 h2[2]; uint2 u2; } p0;
      p0.h2[0] = __floats2half2_rn(ok ? fmaf(n0, g0.x, b0.x) : 0.f, ok ? fmaf(n1, g0.y, b0.y) : 0.f);
      p0.h2[1] = __floats2half2_rn(ok ? fmaf(n2, g0.z, b0.z) : 0.f, ok ? fmaf(n3, g0.w, b0.w) : 0.f);
      *reinterpret_cast<uint2*>(As + lr * LDA8 + c0 * 2) = p0.u2;
      if constexpr (DUAL) {
        if (ok) {
          const float4 g1 = *reinterpret_cast<const float4*>(sLnO + CM8 + c0), b1 = *reinterpret_cast<const float4*>(sLnO + 2 * CM8 + c0);
          union { half2 h2[2]; uint2 u2; } p1;
          p1.h2[0] = __floats2half2_rn(fmaf(n0, g1.x, b1.x), fmaf(n1, g1.y, b1.y));
          p1.h2[1] = __floats2half2_rn(fmaf(n2, g1.z, b1.z), fmaf(n3, g1.w, b1.w));
          *reinterpret_cast<uint2*>(lnAtt + ((size_t)s * n + tok) * CM8 + c0) = p1.u2;
        }
      }
    }
    __syncthreads();

    float acc[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < CM8 / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const int rowOff = h * R;
    const float maL = sMask[(rowOff + sa) * BT + t] * scaleL, mbL = sMask[(rowOff + sb_row) * BT + t] * scaleL;
    const float maR = sMask[(rowOff + sa) * BT + t] * scaleR, mbR = sMask[(rowOff + sb_row) * BT + t] * scaleR;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      const int side = c >= O ? 1 : 0, cc = c & (O - 1);
      const float ma = side ? maR : maL, mb = side ? mbR : mbL;
      uint8_t* base = sT + (side * O + cc) * TSTR + rowOff;
      base[sa]            = q8(acc[nt][0] * ma);
      base[TSTR + sa]     = q8(acc[nt][1] * ma);
      base[sb_row]        = q8(acc[nt][2] * mb);
      base[TSTR + sb_row] = q8(acc[nt][3] * mb);
    }

    if (h == 1) {
      __syncthreads();
      if (it + 1 == nIter) PDL_TRIGGER();
#pragma unroll
      for (int col = colBase; col < O; col += 16) {
        const int cg = col >> 3, cl = col & 7;
        const size_t rowL = (size_t)cg * ((size_t)nPad8 * 8) + (size_t)(tok >> 3) * 64 + (size_t)cl * 8 + (tok & 7);
        *reinterpret_cast<uint4*>(Lcg8 + rowL * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + col * TSTR + seg);
        const int rCol = (col & ~15) + 8 * ((col >> 1) & 1) + 2 * ((col >> 2) & 3) + (col & 1);
        *reinterpret_cast<uint4*>(Rt8 + (size_t)(tok * O + rCol) * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg);
      }
      if (it + 1 < nIter) __syncthreads();
    } else {
      __syncthreads();
    }
  }
}

inline void runPlain8Trans(const float* msa, const float* lnS, const float* lnO,
                           const half* wl, const half* wr, const float* mask,
                           uint8_t* Lcg8, uint8_t* Rt8, int S, int Sp, int n, int nPad8,
                           float scaleL, float scaleR,
                           half* lnAtt = nullptr, const float* lnS1 = nullptr, const float* lnO1 = nullptr) {
  static const bool carve = [] {
    cudaFuncSetAttribute(inK8TiledTrans<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK8TiledTrans<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    return true;
  }();
  (void)carve;
  const dim3 grid((unsigned)((nPad8 + 3) / 4), (unsigned)(Sp / 128));
  if (lnAtt) {
    pdlLaunch(inK8TiledTrans<true>, grid, dim3(128), SMEM8_TILED<64, 32, false> + 2 * 64 * sizeof(float),
              msa, lnS, lnO, wl, wr, mask, Lcg8, Rt8, S, Sp, n, nPad8, scaleL, scaleR, lnAtt, lnS1, lnO1);
  } else {
    pdlLaunch(inK8TiledTrans<false>, grid, dim3(128), SMEM8_TILED<64, 32, false>,
              msa, lnS, lnO, wl, wr, mask, Lcg8, Rt8, S, Sp, n, nPad8, scaleL, scaleR, nullptr, nullptr, nullptr);
  }
  CK(cudaGetLastError());
}
inline void runGrouped8(const float* msa, const float* lnS, const float* lnO,
                        const half* wl, const half* wr, const float* mask,
                        uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, float scale8) {
  const dim3 grid((unsigned)n, (unsigned)((Sp + R - 1) / R));
  inK8<64, 64, false, K><<<grid, 128, SMEM8<64, 64>, STREAM>>>(msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  CK(cudaGetLastError());
}
}  // namespace gopm
