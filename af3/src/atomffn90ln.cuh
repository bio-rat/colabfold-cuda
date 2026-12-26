// atomffn90ln.cuh - fused Hopper (sm_90a) atom-block kernels for the AF3 family:
//   1. atomQkv90LnK<PRE_NORMED>: optional (act += prevY*prevGate; act *= prevMask; xq/xk = adaLN(act)) + 4-WG wgmma
//      producing qg [A, 256] and kv [A, 256] f16 in one kernel (512 threads, 4 parallel WGs, 0 spills, 0 C751x;
//      replaces adaLn2K + cublasGemmStridedBatchedEx(qgkv) and eliminates xq/xk HBM round-trips on non-first blocks).
//   2. atomFfn90LnK<UP, HAS_TR2>: optional Transition2 (gathered @ W_tr2) + (act += att*gate; tn = scale*LN(act)+shift)
//      + ffnUp + SwiGLU (+ optional UP gate) + ffnDown + either deferred f16 out OR in-place (act += out*tg)*postMask
//      (384 threads, 0 spills; collapses all 6 encoder/decoder atom blocks into 3 kernels: atomQkv90LnK -> atomAttentionMMA -> atomFfn90LnK).
#pragma once
#include <functional>
#include "../../ef2/src/atomffn90.cuh"

namespace affn90 {

// #306 Atom BF16/FP16 helpers (deferred unpacking past PDL_WAIT preserves LDG/WGMMA overlap)
__device__ __forceinline__ float4 u2f4h(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 u2f4bf(uint2 u) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 f4u2bf(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}

// D[64 x 128 f32] (+)= A[64 x 32 e4m3] B[32 x 128 e4m3], both K-major shared-memory descriptors
template <int SD>
__device__ __forceinline__ void mmaQ128(float (&d)[64], uint64_t da, uint64_t db) {
#if LF_TRI90
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
#endif
}
// two f32 -> two e4m3 (saturating), `lo` in the low byte
__device__ __forceinline__ uint32_t pack2q(float lo, float hi) {
  unsigned short r = 0;
#if LF_TRI90
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
#endif
  return r;
}
// #815 u8 sigmoid(x) pair: s = 0.5 * tanh.approx.f16x2(0.5 * x) + 0.5, u = fma.rn.f16x2(s, 255, 1024), low bytes -> u16.
// Exposes pre-tanh f16x2 `h` so caller catches +-Inf/NaN/overflow before tanh.approx saturates +-Inf to +-1.
__device__ __forceinline__ uint16_t pack2g8(float lo, float hi, uint32_t& h, uint32_t& u) {
  uint16_t r = 0; h = 0u; u = 0x64006400u;
#if LF_TRI90
  constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
  uint32_t th, sv, p;
  h = pack2h(lo * 0.5f, hi * 0.5f);
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
  asm("prmt.b32 %0, %1, %1, 0x0020;\n" : "=r"(p) : "r"(u));
  r = (uint16_t)p;
#endif
  return r;
}

static constexpr int Q4LN_SMEM = 2 * SX_B + 4 * WUP_B + 256; // 164,096 <= 232,448 (sOut overlaps sW after wgmma)
static_assert(Q4LN_SMEM <= 232448, "atomQkv90LnK shared memory");

struct QkvLnParams {
  CUtensorMap tm_w;                 // [128 k][128 n][4] f16 (0=W_q, 1=W_g, 2=W_k, 3=W_v)
  float* act;                       // [A][128] f32 (updated in place when prevY != nullptr)
  const half* prevY;                // [A][128] f16 (nullable)
  const float* prevGate;            // [q1][128] f32 (nullable)
  const float* prevMask;            // [q1] f32 (nullable)
  const float *qScale, *qShift;     // [q1][128] f32
  const float *kScale, *kShift;     // [q1][128] f32
  const uint4 *qScSh16, *kScSh16;   // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const __nv_bfloat16* act16;       // #306: [A][128] bf16 internal state (ACT16_IN)
  const half *xqIn, *xkIn;          // [A][128] f16 (used when PRE_NORMED == true)
  half *qg, *kv;                    // [A][256] f16
  int A, q1; unsigned invQ; float eps;
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomQkv90Ln2K<E8> (level 2): tm_w = the four weights e4m3 [128 k][128 n][4], at scale 1 as the normed rows are
  const float* qBias8;              // AF3_ATOM_E8 bit 1: non-null => write qg8/kv8 (256 B/atom) instead of f16 (512 B/atom)
  unsigned* pvOvf8;                 // &fl90::LF_FL_PVOVF for E4M3 saturation guard
  float qPreScale8;                 // (1/sqrt(32)) * log2(e)
};

struct LnParams {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + (HAS_TR2 ? 1 : 0)], tm_dn: [64 k][128 n][nChunks]
  CUtensorMap tm_u;                 // UP: [128 k][64 n][nChunks] f16, box {64, 64, 1}
  float* act;                       // [A][128] f32, updated in place
  const half* y;                    // [A][128] f16: gathered (HAS_TR2) or attention (!HAS_TR2)
  const float *gate, *scale, *shift;// [q1][128] f32
  const uint4* scSh16;              // #306: [q1][32] packed (f16x4 scale, bf16x4 shift)
  const half *gate16, *tg16;        // #306: [q1][128] f16 post-sigmoid gates
  const __nv_bfloat16* actIn16;     // #306: [A][128] bf16 internal state input
  __nv_bfloat16* actOut16;          // #306: [A][128] bf16 internal state output
  half* out;                        // [A][128] f16 (non-null: deferAdd; null: apply tg/postMask in place to act)
  const float* tg;                  // [q1][128] f32 (used when out == nullptr)
  const float* postMask;            // [q1] f32 (optional, used when out == nullptr)
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;                    // round FFN sum via f16 before adding to act (bit-identical to deferAdd)
  half* act16Out;                   // optional [A][128] f16 copy of updated act (AF3_FUSE_HALVE=1)
  int lnI;                          // FULL T kernels: the LayerNorm rows' reductions interleaved (AF3_ATOM_LNI=0: a row at a time)
  // atomFfn90Ln2K<E8> (level 2): tm_u = the up tiles e4m3 [128 k][128 n][nChunks], tm_dn = the down tiles e4m3 [64 k][128 n][nChunks]
  const float* e8sc;                // [2] on the device: 1 / up scale, 1 / (e8h * down scale)
  float e8h;                        // the scale the hidden tile is rounded at (the normed rows: as they are)
};
inline bool atomLnInterleaved() {
  static const bool on = !(getenv("AF3_ATOM_LNI") && !atoi(getenv("AF3_ATOM_LNI")));
  return on;
}
inline bool atomPf1On() {
  static const bool on = !(getenv("AF3_ATOM_PF") && !atoi(getenv("AF3_ATOM_PF")));
  return on;
}

// D[64 x 64 f32] (+)= A[64 x 16 f16] B[16 x 64 f16], both K-major shared-memory descriptors
template <int SD>
__device__ __forceinline__ void mmaSS64(float (&d)[32], uint64_t da, uint64_t db) {
#if LF_TRI90
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
#endif
}

// Pack 4 weights [128 k][128 n] -> [4][128 n][128 k] (0=W_q, 1=W_g, 2=W_k, 3=W_v)
__global__ void packAtomQkv4WK(const half* __restrict__ wq, const half* __restrict__ wg,
                               const half* __restrict__ wk, const half* __restrict__ wv, half* __restrict__ out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)4 * 128 * 128) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), sl = (int)(q >> 7);
  const half* src = sl == 0 ? wq : sl == 1 ? wg : sl == 2 ? wk : wv;
  out[t] = src[(size_t)k * 128 + n];
}

// Pack W_tr2 [128][128] (slice 0) + W1 [128][3H] (slices 1..nChunks gate/val, plus u [nChunks][64 n][128 k])
__global__ void packAtomFfnWAttUp3K(const half* __restrict__ wao, const half* __restrict__ wup,
                                    half* __restrict__ outUp, half* __restrict__ outU, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)(2 * H + 128) * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), sl = (int)(q >> 7);
  if (sl == 0) {
    outUp[t] = wao[(size_t)k * 128 + n];
  } else {
    const int ch = sl - 1;
    const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
    outUp[t] = wup[(size_t)k * (3 * H) + col];
    if (n < 64) outU[((size_t)ch * 64 + n) * 128 + k] = wup[(size_t)k * (3 * H) + 2 * H + ch * 64 + n];
  }
}

template <bool PRE_NORMED, bool FAST64 = false, bool S5 = false, bool G306B = false, bool COND16 = false, bool ACT16_IN = false>
__global__ void __launch_bounds__(512, 1) atomQkv90LnK(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = sXq + SX_B;
  uint8_t* sW = sXk + SX_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      if constexpr (FAST64) { PDL_WAIT(); PDL_TRIGGER(); }
      uint2 xq4[4], xk4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          xq4[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk4[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq4[r] = xk4[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq4[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk4[r];
      }
    } else if constexpr (FAST64) {
      constexpr int NC = S5 ? 2 : 4;
      const int idx0 = a0 + warp * 4;
      const int pos0 = S5 ? (idx0 / 5) : 0;
      const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
      auto dpOf  = [&](int r) { return S5 ? ((s0 + r >= 5) ? 1 : 0) : r; };
      auto posOf = [&](int r) { return S5 ? (pos0 + ((s0 + r >= 5) ? 1 : 0)) : 0; };
      auto rowOf = [&](int r) {
        if constexpr (S5) {
          const int off = s0 + r, dp = (off >= 5) ? 1 : 0, samp = off - dp * 5;
          return samp * p.q1 + pos0 + dp;
        } else {
          return idx0 + r;
        }
      };
      auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (!S5) return arr[r];
        else if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      int pr4[4];
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d == 0 || s0 >= 2) && pr < p.q1) {
            if constexpr (COND16) {
              qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
              kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
            } else {
              qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
              qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            }
          } else {
            if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
            else { qs[d] = qh[d] = ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = idx0 + r;
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          pr4[r] = pr;
          if (row < p.A) {
            qs[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs[r] = qh[r] = ks[r] = kh[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if constexpr (ACT16_IN) {
          v[r] = liveOf(r) ? u2f4bf(__ldca(reinterpret_cast<const uint2*>(p.act16 + (size_t)rowOf(r) * 128) + lane)) : make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
          v[r] = liveOf(r) ? reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      if (p.prevY) {
        uint2 py4[4]; float4 pg[NC]; float pm[NC];
        if constexpr (S5) {
#pragma unroll
          for (int d = 0; d < 2; ++d) {
            const int pr = pos0 + d;
            if (pr < p.q1) {
              pg[d] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
              pm[d] = p.prevMask ? __ldg(p.prevMask + pr) : 1.f;
            } else {
              pg[d] = make_float4(0.f, 0.f, 0.f, 0.f); pm[d] = 1.f;
            }
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            if (liveOf(r)) py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)rowOf(r) * 128) + lane);
          }
        } else {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int row = idx0 + r;
            if (row < p.A) {
              py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane);
              pg[r]  = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr4[r] * 128) + lane);
              pm[r]  = p.prevMask ? __ldg(p.prevMask + pr4[r]) : 1.f;
            }
          }
        }
        auto applyPrev = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          if (liveOf(r)) {
            const float4 pgr = selC(pg, rTag);
            const float4 yy = u2f4(py4[r]);
            v[r].x += yy.x * pgr.x; v[r].y += yy.y * pgr.y;
            v[r].z += yy.z * pgr.z; v[r].w += yy.w * pgr.w;
            if (p.prevMask) {
              const float pmr = selC(pm, rTag);
              v[r].x *= pmr; v[r].y *= pmr; v[r].z *= pmr; v[r].w *= pmr;
            }
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        };
        applyPrev(std::integral_constant<int, 0>{}); applyPrev(std::integral_constant<int, 1>{});
        applyPrev(std::integral_constant<int, 2>{}); applyPrev(std::integral_constant<int, 3>{});
      }
      // Interleaved 2-pass LayerNorm (identical arithmetic to legacy atomQkv90LnK, all 4 warp-reductions in flight together)
      float red[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float mean = red[r] * (1.f / 128.f);
        v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
        red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 4 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        if (liveOf(r)) {
          float4 qsr, qhr, ksr, khr;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            qsr = u2f4h(make_uint2(qpv.x, qpv.y)); qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
            ksr = u2f4h(make_uint2(kpv.x, kpv.y)); khr = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            qsr = selC(qs, rTag); qhr = selC(qh, rTag); ksr = selC(ks, rTag); khr = selC(kh, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
          hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                          pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
          hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                          pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
    } else {
      int pr4[4];
      float4 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        pr4[r] = (row < p.q1) ? row : (row % p.q1);
        v[r] = (row < p.A) ? reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (p.prevY) {
        uint2 py4[4]; float4 pg4[4]; float pm4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane);
            pg4[r] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr4[r] * 128) + lane);
            pm4[r] = p.prevMask ? __ldg(p.prevMask + pr4[r]) : 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            const float4 yy = u2f4(py4[r]);
            v[r].x += yy.x * pg4[r].x; v[r].y += yy.y * pg4[r].y;
            v[r].z += yy.z * pg4[r].z; v[r].w += yy.w * pg4[r].w;
            if (p.prevMask) {
              v[r].x *= pm4[r]; v[r].y *= pm4[r]; v[r].z *= pm4[r]; v[r].w *= pm4[r];
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v[r];
          }
        }
      }
      float4 qs4[4], qh4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hq = make_uint2(0u, 0u);
        if (row < p.A) {
          float sum = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          float ss = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v[r].x *= inv; v[r].y *= inv; v[r].z *= inv; v[r].w *= inv;
          hq = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hk = make_uint2(0u, 0u);
        if (row < p.A) {
          hk = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  float acc[64];
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(st + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(st + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(st + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(st + 96u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc);

  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  if constexpr (FAST64) {
    // Each WG stages into its own 32 KiB sW slice (SX_B=16 KiB <= WUP_B=32 KiB): WG-local barriers + 16B uint4 stores!
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * WUP_B);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(sW + wg * WUP_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5 && !PRE_NORMED) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  } else {
    __syncthreads(); // sW is now free for sOut!
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * SX_B);
    uint2* myOutU2 = reinterpret_cast<uint2*>(sW + wg * SX_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int u2_idx = (c << 1) | (q >> 1);
      myOut32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
    else if (wg == 1) asm volatile("bar.sync 3, 128;\n" ::: "memory");
    else if (wg == 2) asm volatile("bar.sync 4, 128;\n" ::: "memory");
    else asm volatile("bar.sync 5, 128;\n" ::: "memory");
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int srow = wiw * 16 + r;
      const int row = a0 + srow;
      if (row < p.A) {
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = myOutU2[srow * 32 + (lane ^ (srow & 7))];
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

struct QkvStParams : QkvLnParams {  // (#545: atomQkvSt90LnK, the start kernel's operands)
  const float* stQ;                 // SRC 0: qStart [q1][128];              SRC 1: the encoder's skip rows [A][128]
  const half* stSkip16;             // #588: SRC 1 optional f16 encoder skip rows [A][128] (enc.aggr.x16)
  __nv_bfloat16* stActOut16;        // #588: optional bf16 block-0 act state output [A][128]
  const float* stX;                 // SRC 0: positions [NS][atoms][3];      SRC 1: the token projection [NS * tokens][128]
  const int* stIdx;                 // [q1] gather index (SRC 1: token = index / dense)
  const float *stGmask, *stQMask;   // [q1]
  const float* stWp;                // SRC 0: [3][128]
  size_t stN;                       // SRC 0: atoms a sample;                SRC 1: tokens
  int stDense;
};

// atomQkvSt90LnK (fable 12-21, #545b / #545c; gemini #588 COND16/ACT16_OUT/SKIP16/E8): atomQkv90LnK<false, FAST64, S5, G306B> whose rows are not read but MADE here -
// SRC 0: the encoder start (encoderStart2DK: act = qStart + qMask * (Wp . position)),
// SRC 1: the decoder start (broadcastSkip2DK: act = (proj[token] + skip) * qMask),
// then the start kernels' one-pass LayerNorm and the two conditioned rows, written straight into the tiles (and act to
// memory, as the start kernel wrote it). The same expressions in the same order as the two kernels it replaces.
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false>
__global__ void __launch_bounds__(512, 1) atomQkvSt90LnK(const __grid_constant__ QkvStParams p) {
#if LF_TRI90
  constexpr bool PRE_NORMED = false, FAST64 = true, S5 = true, G306B = true, ACT16_IN = false;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = sXq + SX_B;
  uint8_t* sW = sXk + SX_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      if constexpr (E8) {
        barExpect(full + s, 16384u);
        tma3(st, &p.tm_w, full + s, 0, 0, s);
      } else {
        barExpect(full + s, WUP_B);
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
      }
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      if constexpr (FAST64) { PDL_WAIT(); PDL_TRIGGER(); }
      uint2 xq4[4], xk4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          xq4[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk4[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq4[r] = xk4[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq4[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk4[r];
      }
    } else if constexpr (FAST64) {
      constexpr int NC = S5 ? 2 : 4;
      const int idx0 = a0 + warp * 4;
      const int pos0 = S5 ? (idx0 / 5) : 0;
      const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
      auto dpOf  = [&](int r) { return S5 ? ((s0 + r >= 5) ? 1 : 0) : r; };
      auto posOf = [&](int r) { return S5 ? (pos0 + ((s0 + r >= 5) ? 1 : 0)) : 0; };
      auto rowOf = [&](int r) {
        if constexpr (S5) {
          const int off = s0 + r, dp = (off >= 5) ? 1 : 0, samp = off - dp * 5;
          return samp * p.q1 + pos0 + dp;
        } else {
          return idx0 + r;
        }
      };
      auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (!S5) return arr[r];
        else if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      int pr4[4];
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d == 0 || s0 >= 2) && pr < p.q1) {
            if constexpr (COND16) {
              qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
              kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
            } else {
              qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
              qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            }
          } else {
            if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
            else { qs[d] = qh[d] = ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = idx0 + r;
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          pr4[r] = pr;
          if (row < p.A) {
            qs[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs[r] = qh[r] = ks[r] = kh[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      // (#545: the start kernel's operands. By position: mask, gather index, query mask (and qStart); SRC 1: the skip rows)
      float gmS[2], qmS[2]; int aiS[2];
      float4 q0S[2];
      float4 skS[(SRC == 1 && !SKIP16) ? 4 : 1];
      uint2 skS16[(SRC == 1 && SKIP16) ? 4 : 1];
      float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int pr = pos0 + d;
        gmS[d] = 0.f; qmS[d] = 0.f; aiS[d] = 0; q0S[d] = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((d == 0 || s0 >= 2) && pr < p.q1) {
          gmS[d] = __ldg(p.stGmask + pr);
          if (gmS[d] != 0.f) {
            const int raw = __ldg(p.stIdx + pr);
            if constexpr (SRC == 0) aiS[d] = raw;
            else aiS[d] = (int)(p.stDense == 24 ? ((unsigned)raw / 24u) : ((unsigned)raw / (unsigned)p.stDense));
          }
          qmS[d] = __ldg(p.stQMask + pr);
          if constexpr (SRC == 0) q0S[d] = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)pr * 128) + lane);
        }
      }
      if constexpr (SRC == 0) {
        wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp) + lane);
        wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128) + lane);
        wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256) + lane);
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if constexpr (SKIP16) {
            skS16[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.stSkip16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
          } else {
            skS[r] = liveOf(r) ? __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[4];
      auto makeRow = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        v[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (liveOf(r)) {
          const int off5 = s0 + r, samp = off5 - ((off5 >= 5) ? 5 : 0);
          const float gm = selC(gmS, rTag), qm = selC(qmS, rTag);
          const int ai = selC(aiS, rTag);
          if constexpr (SRC == 0) {
            const float4 qs0 = selC(q0S, rTag);
            float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm != 0.f) {
              const float* pp = p.stX + ((size_t)ai + (size_t)samp * p.stN) * 3;
              const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
              u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
              u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
              u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
              u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
            }
            v[r] = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
          } else {
            const float4 u = (gm != 0.f)
                ? __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)ai + (size_t)samp * p.stN) * 128) + lane)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sk;
            if constexpr (SKIP16) { sk = u2f4(skS16[SRC == 1 ? r : 0]); }
            else                  { sk = skS[SRC == 1 ? r : 0]; }
            v[r] = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
          }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.stActOut16 + (size_t)rowOf(r) * 128)[lane] = f4u2bf(v[r]);
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        }
      };
      makeRow(std::integral_constant<int, 0>{}); makeRow(std::integral_constant<int, 1>{});
      makeRow(std::integral_constant<int, 2>{}); makeRow(std::integral_constant<int, 3>{});
      // the start kernels' one-pass LayerNorm (sum and sum of squares, the four rows' reductions in flight together)
      float red[4], red2[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        red[r]  = (v[r].x + v[r].y) + (v[r].z + v[r].w);
        red2[r] = fmaf(v[r].x, v[r].x, fmaf(v[r].y, v[r].y, fmaf(v[r].z, v[r].z, v[r].w * v[r].w)));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          red[r]  += __shfl_xor_sync(0xffffffffu, red[r], o);
          red2[r] += __shfl_xor_sync(0xffffffffu, red2[r], o);
        }
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 4 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        uint32_t q4 = 0u, k4 = 0u;
        if (liveOf(r)) {
          float4 a, b, c2, dd;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            a = u2f4h(make_uint2(qpv.x, qpv.y)); b = u2f4bf(make_uint2(qpv.z, qpv.w));
            c2 = u2f4h(make_uint2(kpv.x, kpv.y)); dd = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            a = selC(qs, rTag); b = selC(qh, rTag); c2 = selC(ks, rTag); dd = selC(kh, rTag);
          }
          const float mean = red[r] * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, red2[r] * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mi = -mean * inv;
          const float n0 = fmaf(v[r].x, inv, mi), n1 = fmaf(v[r].y, inv, mi), n2 = fmaf(v[r].z, inv, mi), n3 = fmaf(v[r].w, inv, mi);
          if constexpr (E8) {
            q4 = pack2q(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)) | (pack2q(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w)) << 16);
            k4 = pack2q(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)) | (pack2q(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w)) << 16);
          } else {
            const half2 q01 = __floats2half2_rn(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)), q23 = __floats2half2_rn(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w));
            const half2 k01 = __floats2half2_rn(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)), k23 = __floats2half2_rn(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w));
            hq = make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
            hk = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
          }
        }
        if constexpr (E8) {
          const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
          *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
          *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
    } else {
      int pr4[4];
      float4 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        pr4[r] = (row < p.q1) ? row : (row % p.q1);
        v[r] = (row < p.A) ? reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (p.prevY) {
        uint2 py4[4]; float4 pg4[4]; float pm4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane);
            pg4[r] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr4[r] * 128) + lane);
            pm4[r] = p.prevMask ? __ldg(p.prevMask + pr4[r]) : 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            const float4 yy = u2f4(py4[r]);
            v[r].x += yy.x * pg4[r].x; v[r].y += yy.y * pg4[r].y;
            v[r].z += yy.z * pg4[r].z; v[r].w += yy.w * pg4[r].w;
            if (p.prevMask) {
              v[r].x *= pm4[r]; v[r].y *= pm4[r]; v[r].z *= pm4[r]; v[r].w *= pm4[r];
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v[r];
          }
        }
      }
      float4 qs4[4], qh4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hq = make_uint2(0u, 0u);
        if (row < p.A) {
          float sum = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          float ss = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v[r].x *= inv; v[r].y *= inv; v[r].z *= inv; v[r].w *= inv;
          hq = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hk = make_uint2(0u, 0u);
        if (row < p.A) {
          hk = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  float acc[64];
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  if constexpr (E8) {
    mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(st + 0u));
    mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(st + 32u));
    mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(st + 64u));
    mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(st + 96u));
  } else {
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc);

  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  if constexpr (FAST64) {
    // Each WG stages into its own 32 KiB sW slice (SX_B=16 KiB <= WUP_B=32 KiB): WG-local barriers + 16B uint4 stores!
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * WUP_B);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(sW + wg * WUP_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5 && !PRE_NORMED) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  } else {
    __syncthreads(); // sW is now free for sOut!
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * SX_B);
    uint2* myOutU2 = reinterpret_cast<uint2*>(sW + wg * SX_B);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int u2_idx = (c << 1) | (q >> 1);
      myOut32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
    else if (wg == 1) asm volatile("bar.sync 3, 128;\n" ::: "memory");
    else if (wg == 2) asm volatile("bar.sync 4, 128;\n" ::: "memory");
    else asm volatile("bar.sync 5, 128;\n" ::: "memory");
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int srow = wiw * 16 + r;
      const int row = a0 + srow;
      if (row < p.A) {
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = myOutU2[srow * 32 + (lane ^ (srow & 7))];
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}


// (UP: Boltz-2's conditioned transition; HAS_TR2: fuse Transition2 [128->128] into slice 0 of tm_up;
//  FAST64: Hopper PDL + pre-PDL act/cond preload + REG_ACT + interleaved 2-pass LN + S5 sample-fastest 2.67x cond reuse)
template <bool UP, bool HAS_TR2, bool FAST64 = false, bool S5 = false, bool G306B = false, bool COND16 = false, bool ACT16_IN = false, bool ACT16_OUT = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  static_assert(!FAST64 || !UP, "atomFfn90LnK FAST64 requires !UP");
  static_assert(!S5 || FAST64, "atomFfn90LnK S5 requires FAST64");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0);
  constexpr int O_ATT = SX_B + NST * STG_B;
  constexpr int O_BARS = O_ATT + (HAS_TR2 ? SX_B : 0);
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
  uint8_t* sAtt = smem + O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }

  if constexpr (HAS_TR2) {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    float4 xr8[FAST64 ? 1 : 8], g8[FAST64 ? 1 : 8], sc8[FAST64 ? 1 : 8], sh8[FAST64 ? 1 : 8];
    if constexpr (!FAST64) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + cwarp * 8 + r;
        if (row < p.A) {
          const int pr = (row < p.q1) ? row : (row % p.q1);
          xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          g8[r]  = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    if constexpr (FAST64) {
      float4 vc[8];
      float red[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
          else       aReg[r] = v;
        }
        vc[r] = v;
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = vc[r];
        const float mean = red[r] * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        vc[r] = v;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        if (liveOf(r)) {
          const float4 v = vc[r];
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        const int row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          float4 v = xr8[r];
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          const float4 sc = sc8[r], sh = sh8[r];
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      }
    }
  } else if constexpr (FAST64) {
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
    float4 vc[8];
    float red[8];
    auto stepRes = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
      if (liveOf(r)) {
        const float4 dv = u2f4(y8[r]);
        const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        else       aReg[r] = v;
      }
      vc[r] = v;
      red[r] = (v.x + v.y) + (v.z + v.w);
    };
    stepRes(std::integral_constant<int, 0>{}); stepRes(std::integral_constant<int, 1>{});
    stepRes(std::integral_constant<int, 2>{}); stepRes(std::integral_constant<int, 3>{});
    stepRes(std::integral_constant<int, 4>{}); stepRes(std::integral_constant<int, 5>{});
    stepRes(std::integral_constant<int, 6>{}); stepRes(std::integral_constant<int, 7>{});
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float4 v = vc[r];
      const float mean = red[r] * (1.f / 128.f);
      v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
      vc[r] = v;
      red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
    auto storeX = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      const int srow = cwarp * 8 + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (liveOf(r)) {
        const float4 v = vc[r];
        float4 sc, sh;
        if constexpr (COND16) {
          const uint4 sp = selF(spPre16, rTag);
          sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
        } else {
          sc = selF(scPre, rTag); sh = selF(shPre, rTag);
        }
        const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    };
    storeX(std::integral_constant<int, 0>{}); storeX(std::integral_constant<int, 1>{});
    storeX(std::integral_constant<int, 2>{}); storeX(std::integral_constant<int, 3>{});
    storeX(std::integral_constant<int, 4>{}); storeX(std::integral_constant<int, 5>{});
    storeX(std::integral_constant<int, 6>{}); storeX(std::integral_constant<int, 7>{});
  } else {
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(y8[r]), gv = g8[r];
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if constexpr (S5 && COND16) {
    if ((p.lnI & 2) && !p.out && (lane & 15) == 0) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1)
          asm volatile("prefetch.global.L1 [%0];\n" :: "l"(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane));
      }
    }
  }

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { o[i] = 0.f; }

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) { fenceF(uv); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u),         desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u),        desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u),        desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u),        desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u),desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u),desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u),desc128(su0 + 8192u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      if constexpr (UP) { fenceF(uv); }
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) { return r * uv[4 * c + k]; } else { return r; } };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + (HAS_TR2 ? 1 : 0), sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if constexpr (FAST64) {
    if (!p.out) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
            xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = f4u2bf(xv);
          } else if (p.act) {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      if (p.out) {
        const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (p.roundOut) {
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
          xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
        } else {
          xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
          xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (p.act16Out) {
          const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
          reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
      }
    }
  }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (fable #538) atomFfnQkv90LnK: the Ffn's parameters and the next block's Qkv's
struct LnQParams : LnParams {
  CUtensorMap tm_w;                 // the next Qkv's packed weights [128 k][128 n][4] f16, box {64, 128, 1}
  const uint4 *qScSh16, *kScSh16;   // its [q1][32] packed AdaLN rows
  half *qg, *kv;                    // its outputs [A][256] f16
  float qEps;
  const float* qBias8;              // AF3_ATOM_E8 bit 1: non-null => write qg8/kv8 (256 B/atom) instead of f16 (512 B/atom)
  unsigned* pvOvf8;                 // &fl90::LF_FL_PVOVF for E4M3 saturation guard
  float qPreScale8;                 // (1/sqrt(32)) * log2(e)
};
// (fable #538) atomFfn90LnK<false, true, true, true, true, true, ACT16_IN, true> on the fold path (p.out == nullptr), followed on
// the same 64 rows by the NEXT block's atomQkv90LnK<false, true, true, true, true, true>: the bf16 rows this kernel has just
// stored are normed (q and k AdaLN) from the registers, and the two warpgroups run the four projections (WG0: Q then K,
// WG1: gate then V). The Qkv weights ride the Ffn's staging ring: Q / gate / K / V at 80 / 112 / 144 / 176 KiB, asked for
// as slots 1, 2, 3 are drained. Same arithmetic, the same rounding points and the same stores as the two kernels.
template <bool ACT16_IN>
__global__ void __launch_bounds__(384, 1) atomFfnQkv90LnK(const __grid_constant__ LnQParams p) {
  // (ChatGPT #686: the launcher fuses only calls without out / act16Out, so their store arms are dropped here)
  constexpr bool HAS_OUT = false, HAS_ACT16 = false;
#if LF_TRI90
  constexpr bool UP = false, HAS_TR2 = true, FAST64 = true, S5 = true, G306B = true, COND16 = true, ACT16_OUT = true;
  constexpr int QW_O = SX_B + affn90::STG_B + 16384;      // (80 KiB: the Q weights, then gate, K, V, 32 KiB each)
  static_assert(!FAST64 || !UP, "atomFfn90LnK FAST64 requires !UP");
  static_assert(!S5 || FAST64, "atomFfn90LnK S5 requires FAST64");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0);
  constexpr int O_ATT = SX_B + NST * STG_B;
  constexpr int O_BARS = O_ATT + (HAS_TR2 ? SX_B : 0);
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
  uint8_t* sAtt = smem + O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  uint64_t* fullQ = empty + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    if constexpr (FAST64) asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(fullQ + s, 1); }
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
      {   // the next Qkv's weights into the drained slots (slot 1 = chunk 0, slot 2 = chunk 1, slot 3 = chunk 2)
        const uint32_t wq0 = su(smem) + (uint32_t)QW_O;
        barWait(empty + 1, 0);
        barExpect(fullQ + 0, WUP_B);
        tma3(wq0, &p.tm_w, fullQ + 0, 0, 0, 0);
        tma3(wq0 + 16384u, &p.tm_w, fullQ + 0, 64, 0, 0);
        barWait(empty + 2, 0);
        barExpect(fullQ + 1, WUP_B);
        tma3(wq0 + 32768u, &p.tm_w, fullQ + 1, 0, 0, 1);
        tma3(wq0 + 49152u, &p.tm_w, fullQ + 1, 64, 0, 1);
        barWait(empty + 3, 0);
        barExpect(fullQ + 2, WUP_B);
        tma3(wq0 + 65536u, &p.tm_w, fullQ + 2, 0, 0, 2);
        tma3(wq0 + 81920u, &p.tm_w, fullQ + 2, 64, 0, 2);
        barExpect(fullQ + 3, WUP_B);
        tma3(wq0 + 98304u, &p.tm_w, fullQ + 3, 0, 0, 3);
        tma3(wq0 + 114688u, &p.tm_w, fullQ + 3, 64, 0, 3);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }

  if constexpr (HAS_TR2) {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    float4 xr8[FAST64 ? 1 : 8], g8[FAST64 ? 1 : 8], sc8[FAST64 ? 1 : 8], sh8[FAST64 ? 1 : 8];
    if constexpr (!FAST64) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + cwarp * 8 + r;
        if (row < p.A) {
          const int pr = (row < p.q1) ? row : (row % p.q1);
          xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          g8[r]  = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    if constexpr (FAST64) {
      float4 vc[8];
      float red[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
          else       aReg[r] = v;
        }
        vc[r] = v;
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = vc[r];
        const float mean = red[r] * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        vc[r] = v;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        if (liveOf(r)) {
          const float4 v = vc[r];
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        const int row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          float4 v = xr8[r];
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          const float4 sc = sc8[r], sh = sh8[r];
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      }
    }
  } else if constexpr (FAST64) {
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
    float4 vc[8];
    float red[8];
    auto stepRes = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
      if (liveOf(r)) {
        const float4 dv = u2f4(y8[r]);
        const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        else       aReg[r] = v;
      }
      vc[r] = v;
      red[r] = (v.x + v.y) + (v.z + v.w);
    };
    stepRes(std::integral_constant<int, 0>{}); stepRes(std::integral_constant<int, 1>{});
    stepRes(std::integral_constant<int, 2>{}); stepRes(std::integral_constant<int, 3>{});
    stepRes(std::integral_constant<int, 4>{}); stepRes(std::integral_constant<int, 5>{});
    stepRes(std::integral_constant<int, 6>{}); stepRes(std::integral_constant<int, 7>{});
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float4 v = vc[r];
      const float mean = red[r] * (1.f / 128.f);
      v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
      vc[r] = v;
      red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
    }
    auto storeX = [&](auto rTag) {
      constexpr int r = decltype(rTag)::value;
      const int srow = cwarp * 8 + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (liveOf(r)) {
        const float4 v = vc[r];
        float4 sc, sh;
        if constexpr (COND16) {
          const uint4 sp = selF(spPre16, rTag);
          sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
        } else {
          sc = selF(scPre, rTag); sh = selF(shPre, rTag);
        }
        const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    };
    storeX(std::integral_constant<int, 0>{}); storeX(std::integral_constant<int, 1>{});
    storeX(std::integral_constant<int, 2>{}); storeX(std::integral_constant<int, 3>{});
    storeX(std::integral_constant<int, 4>{}); storeX(std::integral_constant<int, 5>{});
    storeX(std::integral_constant<int, 6>{}); storeX(std::integral_constant<int, 7>{});
  } else {
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        const float4 dv = u2f4(y8[r]), gv = g8[r];
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if ((p.lnI & 2) && (lane & 7) == 0) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const int pr = pos0 + d;
      if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
        if ((lane & 15) == 0)
          asm volatile("prefetch.global.L1 [%0];\n" :: "l"(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane));
        asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                     :: "l"(p.qScSh16 + (size_t)pr * 32 + lane), "l"(p.kScSh16 + (size_t)pr * 32 + lane));
      }
    }
  }

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { o[i] = 0.f; }

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) { fenceF(uv); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u),         desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u),        desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u),        desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u),        desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u),desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u),desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u),desc128(su0 + 8192u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      if constexpr (UP) { fenceF(uv); }
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) { return r * uv[4 * c + k]; } else { return r; } };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + (HAS_TR2 ? 1 : 0), sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  // the next Qkv's AdaLN rows (fold constants), asked for here: they arrive under the epilogue
  uint4 qp16[3], kp16[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const int pr = pos0 + d;
    if ((d < 2 || s0 >= 3) && pr < p.q1) {
      qp16[d] = __ldg(p.qScSh16 + (size_t)pr * 32 + lane);
      kp16[d] = __ldg(p.kScSh16 + (size_t)pr * 32 + lane);
    } else {
      qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if constexpr (FAST64) {
    if (!HAS_OUT) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      uint2 xb[8];                // the rows as the next Qkv would read them back (bf16), zero where there is no row
#pragma unroll
      for (int r = 0; r < 8; ++r) { xb[r] = make_uint2(0u, 0u); }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
            xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            xb[r] = f4u2bf(xv);
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = xb[r];
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (HAS_ACT16) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
      // ---- the next block's Qkv on these rows
      {
        float4 v[8]; float red[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { v[r] = u2f4bf(xb[r]); red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w); }
#pragma unroll
        for (int ofs = 16; ofs; ofs >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], ofs);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float mean = red[r] * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
        }
#pragma unroll
        for (int ofs = 16; ofs; ofs >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], ofs);
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");      // (every consumer has read sO: [0, 32 KiB) is free)
        uint8_t* sXq = smem;
        uint8_t* sXk = smem + SX_B;
        auto storeQk = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          const int srow = cwarp * 8 + r;
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          if (liveOf(r)) {
            const uint4 qpv = selF(qp16, rTag), kpv = selF(kp16, rTag);
            const float4 qsr = u2f4h(make_uint2(qpv.x, qpv.y)), qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
            const float4 ksr = u2f4h(make_uint2(kpv.x, kpv.y)), khr = u2f4bf(make_uint2(kpv.z, kpv.w));
            const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.qEps);
            const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
            hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                            pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
            hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                            pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
          }
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        };
        storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
        storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
        storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
        storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int sl = wg + 2 * j;                 // (the weight slice: 0 Q, 1 gate, 2 K, 3 V)
          uint8_t* sWq = smem + QW_O + sl * WUP_B;
          const uint32_t xu = su(j ? sXk : sXq), wu = su(sWq);
          barWait(fullQ + sl, 0);
          float acc[64];
          fenceF(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          mmaSS128<0>(acc, desc128(xu + 0u),          desc128(wu + 0u));
          mmaSS128<1>(acc, desc128(xu + 32u),         desc128(wu + 32u));
          mmaSS128<1>(acc, desc128(xu + 64u),         desc128(wu + 64u));
          mmaSS128<1>(acc, desc128(xu + 96u),         desc128(wu + 96u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 0u),  desc128(wu + 16384u + 0u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 32u), desc128(wu + 16384u + 32u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 64u), desc128(wu + 16384u + 64u));
          mmaSS128<1>(acc, desc128(xu + 8192u + 96u), desc128(wu + 16384u + 96u));
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fenceF(acc);
          // the rows staged over the slice's own (read) weights, then 16-byte stores, as atomQkv90LnK
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
          uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sWq);
          const uint4* myOutU4 = reinterpret_cast<const uint4*>(sWq);
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
            myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
          }
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
          half* dstBase = (sl & 2) ? p.kv : p.qg;
          const int colOff = (sl & 1) * 128;
          const int col16 = lane & 15, sub2 = lane >> 4;
          // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
          for (int jg = 0; jg < 8; jg += 4) {
            if (a0 + wiw * 16 + 2 * jg < p.A) {
              uint4 v[4];
#pragma unroll
              for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub2; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub2, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
                *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
              }
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      if (HAS_OUT) {
        const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (p.roundOut) {
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
          xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
        } else {
          xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
          xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (HAS_ACT16) {
          const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
          reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
      }
    }
  }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}


// a shared-memory operand of 64-byte K-major rows as TMA's 64B swizzle lays them (8-row groups 512 B apart)
__device__ __forceinline__ uint64_t desc64q(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// The packed f16 up tiles [nUp] and down tiles [nDn] (packAtomFfnW*K's layouts, element for element) as e4m3, each weight at
// the largest power of two that keeps its largest |w| (mx[0], mx[1]: float bits, tri90::absMaxHK's) in range; sc = the two
// factors that take the kernel's accumulators back: 1 / (xS * up scale), 1 / (hS * down scale). No host sync.
__global__ void packAtomFfnE8K(const half* __restrict__ up, const half* __restrict__ dn, uint8_t* __restrict__ up8,
                               uint8_t* __restrict__ dn8, const unsigned* __restrict__ mx, float* __restrict__ sc,
                               int nUp, int nDn, float xS, float hS) {
  const int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (t >= nUp + nDn) return;
  const float mU = __uint_as_float(mx[0]), mD = __uint_as_float(mx[1]);
  // (2^floor(log2(448 / m)) by the exponent field: exact)
  const float sU = mU > 0.f ? __uint_as_float(__float_as_uint(448.f / mU) & 0x7f800000u) : 1.f;
  const float sD = mD > 0.f ? __uint_as_float(__float_as_uint(448.f / mD) & 0x7f800000u) : 1.f;
  if (t < nUp) {
    const __nv_fp8_e4m3 v(__half2float(up[t]) * sU);
    up8[t] = *reinterpret_cast<const uint8_t*>(&v);
  } else {
    const __nv_fp8_e4m3 v(__half2float(dn[t - nUp]) * sD);
    dn8[t - nUp] = *reinterpret_cast<const uint8_t*>(&v);
  }
  if (t == 0) { sc[0] = 1.f / (xS * sU); sc[1] = 1.f / (hS * sD); }
}

// ---------------------------------------------------------------------------------------------------------------------
// atomFfn90Ln2K (fable 12-19): atomFfn90LnK<UP = false, HAS_TR2, FAST64, S5> at TWO blocks an SM.
// The 64-row kernel is one block an SM because its two compute warpgroups each hold a 64 x 128 f32 up tile AND a 64 x 128
// f32 down accumulator (240 registers a thread) and four 48 KiB weight stages. A tile is ~12 us of which the SM computes
// for ~3: the rest is the latency of its row loads, so past 132 tiles the waves queue behind latency, not work.
// Here a block is 256 threads / <= 128 registers / 114,752 B, so two share an SM:
//   - warpgroup 0 ("U") runs the four up products one after the other and the SwiGLU, and leaves each chunk's hidden
//     tile [64][64] f16 in the first 8 KiB of that chunk's own weight slot (its up weights are dead by then);
//   - warpgroup 1 ("D") owns the ONE down accumulator: hidden tile (shared memory) x down weights, chunk after chunk;
//   - two weight slots instead of four: TR2 -> slot 0, chunk 0 -> slot 1, chunk 1 -> slot 0, chunk 2 -> slot 1, ...;
//     a slot is refilled by D's first thread as soon as its down product is done; no producer warpgroup;
//   - TR2's result sits in slot 0's down third (TR2 has no down weights) until the residual has read it.
// Four chunks only (H = 256: the launch checks nChunks == 4).
// Rows, LayerNorm, AdaLN, the gate / mask epilogue: the 64-row kernel's code. Arithmetic: the same products and f32
// accumulation; the four chunks are summed in ONE chain ((c0 + c1) + c2) + c3 where the 64-row kernel adds
// (c0 + c2) + (c1 + c3) - an order-of-sums difference, as between the 64-row and the 80-atom kernels.
struct Ln2Lay {
  static constexpr int O_S0 = SX_B, O_S1 = SX_B + STG_B;
  static constexpr int O_ATT = O_S0 + WUP_B;             // TR2's result [64][128] f16
  static constexpr int O_BARS = SX_B + 2 * STG_B;        // 114,688
  static constexpr int SMEM = O_BARS + 64;               // 114,752: (x + 1 KiB) x 2 = 231,552 <= 233,472 (228 KiB)
  static constexpr int THREADS = 256;
};
static_assert(64 * 132 * 4 <= Ln2Lay::O_BARS && 2 * (Ln2Lay::SMEM + 1024) <= 233472, "atomFfn90Ln2K shared memory");

// E8 (fable 12-19, level 2 only): the up and down products in e4m3 - the normed rows rounded as they are, the hidden tile at
// p.e8h, the weights packed once at a power of two (packAtomFfnE8K): 4 + 2 QGMMA a chunk where the f16 form has 8 + 4 HGMMA,
// and 24 KiB of weights a chunk where it has 48. Transition2's product, the residual, the LayerNorm and the epilogue are the
// f16 form's. The slots keep their places (a chunk's up tile in the slot's first 16 KiB, its down tile at WUP_B).
template <bool G306B, bool COND16, bool ACT16_IN, bool ACT16_OUT, bool E8 = false>
__global__ void __launch_bounds__(256, 2) atomFfn90Ln2K(const __grid_constant__ LnParams p) {
#if LF_TRI90
  constexpr bool S5 = true, FAST64 = true;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sAtt = smem + Ln2Lay::O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Ln2Lay::O_BARS);   // [2]: a slot's weights are in
  uint64_t* hf = full + 2;                                                // [2]: a slot's hidden tile is written
  const int tid = threadIdx.x, cwarp = tid >> 5, lane = tid & 31;
  const uint32_t slot0 = su(smem) + (uint32_t)Ln2Lay::O_S0, slot1 = su(smem) + (uint32_t)Ln2Lay::O_S1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
    barInit(full, 1); barInit(full + 1, 1); barInit(hf, E8 ? 1u : 4u); barInit(hf + 1, E8 ? 1u : 4u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {            // TR2's weights -> slot 0
    barExpect(full, WUP_B);
    tma3(slot0, &p.tm_up, full, 0, 0, 0);
    tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 0);
  }
  constexpr uint32_t CH_B = E8 ? 24576u : (uint32_t)STG_B;       // a chunk's up + down tiles
  if (tid == 128) {          // chunk 0 -> slot 1 (E8 sym: W_up[0..1] -> [80..112 KiB))
    if constexpr (E8) {
      const uint32_t regD = su(smem) + 81920u;
      barExpect(full + 1, WUP_B);
      tma3(regD, &p.tm_u, full + 1, 0, 0, 0);
      tma3(regD + 16384u, &p.tm_u, full + 1, 0, 0, 1);
    } else {
      barExpect(full + 1, CH_B);
      tma3(slot1, &p.tm_up, full + 1, 0, 0, 1);
      tma3(slot1 + 16384u, &p.tm_up, full + 1, 64, 0, 1);
      tma3(slot1 + WUP_B, &p.tm_dn, full + 1, 0, 0, 0);
    }
  }
  const float invU = E8 ? __ldg(p.e8sc) : 1.f, invD = E8 ? __ldg(p.e8sc + 1) : 1.f;
  const float cU = 0.5f * invU, kH = 0.5f * invU * invU * p.e8h;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }
  {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    barWait(full, 0);
    const uint32_t st = slot0 + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    __syncthreads();
    if (tid == 128) {        // every warp is past TR2's products: chunk 1's up weights over TR2's (E8 sym: W_up[2..3])
      if constexpr (E8) {
        barExpect(full, WUP_B);
        tma3(slot0, &p.tm_u, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_u, full, 0, 0, 3);
      } else {
        barExpect(full, CH_B);
        tma3(slot0, &p.tm_up, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 2);
      }
    }
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    {
      float red[8], mean8[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        }
        aReg[r] = v;                  // (the one copy of the row: the centred row is re-derived from it, 32 registers less)
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = aReg[r];
        const float mean = red[r] * (1.f / 128.f);
        mean8[r] = mean;
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        uint32_t q4 = 0u;
        if (liveOf(r)) {
          float4 v = aReg[r];
          const float mean = mean8[r];
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          if constexpr (E8) {     // (rounded as they are: |x| < 448, and e4m3's subnormal step 2^-10 is far below its 3-bit rounding of a row's larger values)
            q4 = pack2q(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y) |
                 (pack2q(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w) << 16);
          } else {
            h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                            pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          }
        }
        if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
          *reinterpret_cast<uint32_t*>(sX + (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u) = q4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sX + off) = h2;
        }
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if constexpr (!E8) {
    if (tid == 128) tma3(slot0 + WUP_B, &p.tm_dn, full, 0, 0, 1);   // chunk 1's down weights over the dead TR2 result
  }
  if constexpr (S5 && COND16) {
    if ((p.lnI & 2) && !p.out && (lane & 15) == 0) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1)
          asm volatile("prefetch.global.L1 [%0];\n" :: "l"(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane));
      }
    }
  }

  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  const int wiwE = cwarp & 3, gE = lane >> 2, qE = lane & 3;
  const int rAE = wiwE * 16 + gE, rBE = rAE + 8;
  if constexpr (E8) {
    // Symmetric 2-Phase N-Split E8 FFN: Phase 1 parallel Up+SwiGLU (wg0: c0,c1; wg1: c2,c3 -> sH[48..64 KiB)),
    // Phase 2 symmetric N-split Down (c=0..3 in exact ((c0+c1)+c2)+c3 order, wg0: cols 0..63, wg1: cols 64..127).
    {
      float gv[64];
      barWait(full + (1 - wg), (uint32_t)wg);
#pragma unroll 1
      for (int ci = 0; ci < 2; ++ci) {
        uint32_t sx = su(smem);
        asm volatile("" : "+r"(sx));
        const uint32_t st = sx + (wg ? 16384u : 81920u) + (uint32_t)ci * 16384u;
        fenceF(gv);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaQ128<0>(gv, desc128(sx + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sx + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sx + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sx + 96u), desc128(st + 96u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(gv);
        if (tid == 128) {
          barExpect(hf + ci, 16384u);
          tma3(slot0 + (uint32_t)ci * 16384u,         &p.tm_dn, hf + ci, 0, 0, ci * 2);
          tma3(slot0 + (uint32_t)ci * 16384u + 8192u, &p.tm_dn, hf + ci, 0, 0, ci * 2 + 1);
        }
        uint8_t* hS = smem + Ln2Lay::O_ATT + (wg * 2 + ci) * 4096;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    {
      float o[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      barWait(hf, 0); barWait(hf + 1, 0);
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      auto mmaQ64_1 = [&](float (&d)[32], uint64_t da, uint64_t db) __attribute__((always_inline)) {
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
          "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
          : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
            "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
            "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
            "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
          : "l"(da), "l"(db));
      };
      uint32_t sBase = su(smem);
      asm volatile("" : "+r"(sBase));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t h_u = sBase + (uint32_t)Ln2Lay::O_ATT + (uint32_t)c * 4096u;
        const uint32_t w_u = sBase + (uint32_t)Ln2Lay::O_S0 + (uint32_t)c * 8192u + (uint32_t)wg * 4096u;
        mmaQ64_1(o, desc64q(h_u + 0u),  desc64q(w_u + 0u));
        mmaQ64_1(o, desc64q(h_u + 32u), desc64q(w_u + 32u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      __syncthreads();  // both WGs finished reading W_dn before sO0 [0..33792) overwrites [16..33 KiB)
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = wg * 64 + 8 * c + 2 * qE;
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      }
    }
  } else {
  if (wg == 0) {
    float gv[64];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(full + s, (c == 1 || c == 2) ? 1u : 0u);
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<0>(gv, desc128(sX_u + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
      } else {
        mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(gv);
      // SwiGLU, and the hidden tile [64 rows][64 k] f16 into the slot's first 8 KiB as an SW128 A operand (the up weights are dead)
      // (E8: e4m3 at p.e8h into the first 4 KiB, 64-byte rows under the 64B swizzle)
      uint8_t* hS = smem + (s ? Ln2Lay::O_S1 : Ln2Lay::O_S0);
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        if constexpr (E8) {
          // (g = G invU, v = V invU: h e8h = G sigmoid(G invU) V (invU^2 e8h), and the sigmoid is 0.5 tanh(0.5 g) + 0.5: both
          //  factors go into its constants - no multiply more than the f16 form)
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        } else {
          auto sw = [&](int k) { const float gg = gv[4 * cc + k]; return gg * sigm(gg) * gv[32 + 4 * cc + k]; };
          *reinterpret_cast<uint32_t*>(hS + rAE * 128 + ((cc ^ (rAE & 7)) << 4) + qE * 4) = pack2h(sw(0), sw(1));
          *reinterpret_cast<uint32_t*>(hS + rBE * 128 + ((cc ^ (rBE & 7)) << 4) + qE * 4) = pack2h(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      // (fable #774, CZ: the hidden tile is 32 lanes' stores, each lane's own proxy fence, and ONE arrival by lane 0. The
      //  compiled code is straight-line from the tensor wait to the arrival, so the lanes cannot be apart there today;
      //  the warp rendezvous makes that a property of the source: lane 0 arrives after every lane's stores and fence)
      __syncwarp();
      if (lane == 0) barArrive(hf + s);
    }
  } else {
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(hf + s, (uint32_t)(c >> 1));
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<1>(o, desc64q(st + 0u),  desc64q(st + (uint32_t)WUP_B + 0u));
        mmaQ128<1>(o, desc64q(st + 32u), desc64q(st + (uint32_t)WUP_B + 32u));
      } else {
        mmaSS128<1>(o, desc128(st + 0u),  desc128(st + (uint32_t)WUP_B + 0u));
        mmaSS128<1>(o, desc128(st + 32u), desc128(st + (uint32_t)WUP_B + 32u));
        mmaSS128<1>(o, desc128(st + 64u), desc128(st + (uint32_t)WUP_B + 64u));
        mmaSS128<1>(o, desc128(st + 96u), desc128(st + (uint32_t)WUP_B + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      if (tid == 128 && c < 2) {       // the slot is free: chunk c + 2
        barExpect(full + s, CH_B);
        if constexpr (E8) {
          tma3(st, &p.tm_u, full + s, 0, 0, c + 2);
        } else {
          tma3(st, &p.tm_up, full + s, 0, 0, c + 3);
          tma3(st + 16384u, &p.tm_up, full + s, 64, 0, c + 3);
        }
        tma3(st + (uint32_t)WUP_B, &p.tm_dn, full + s, 0, 0, c + 2);
      }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col = 8 * c + 2 * qE;
      if constexpr (E8) {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      } else {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
      }
    }
  }
  }
  __syncthreads();
    if (!p.out) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x) * tgv.x; xv.y += (o0.y) * tgv.y;
            xv.z += (o0.z) * tgv.z; xv.w += (o0.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = f4u2bf(xv);
          } else if (p.act) {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
#else
  if (threadIdx.x == 0) __trap();
#endif
}


// ---------------------------------------------------------------------------------------------------------------------
// atomQkv90Ln2K (fable 12-19): atomQkv90LnK at TWO blocks an SM (the reasoning of atomFfn90Ln2K above).
// 256 threads, two warpgroups, eight rows a warp. Each warpgroup runs two products one after the other with ONE
// accumulator: warpgroup 0 q then k, warpgroup 1 g then v - so both first products read Xq and both second ones Xk, and
// Xq is dead after the first pair. Two 32 KiB weight slots (one a warpgroup), reloaded by the warpgroup's first thread
// the moment its first product is done. Outputs are staged for 16-byte row stores as before: warpgroup 0 in a spare
// 16 KiB tile, warpgroup 1 in the dead Xq. 114,752 B. Same products, operands and f32 accumulation; a row's LayerNorm
// is the 64-row kernel's arithmetic (eight rows a warp instead of four).
struct Q2Lay {
  static constexpr int O_XK = SX_B, O_WA = 2 * SX_B, O_WB = O_WA + WUP_B, O_S = O_WB + WUP_B;
  static constexpr int O_BARS = O_S + SX_B;              // 114,688
  static constexpr int SMEM = O_BARS + 64;               // 114,752: (x + 1 KiB) x 2 = 231,552 <= 233,472 (228 KiB)
  static constexpr int THREADS = 256;
};
static_assert(2 * (Q2Lay::SMEM + 1024) <= 233472, "atomQkv90Ln2K shared memory");

// E8 (fable 12-19, level 2 only, not PRE_NORMED): all four products in e4m3 - the normed rows and the weights (packed once)
// both rounded at scale 1 (e4m3 has 15 octaves of normal range, 2^-6 .. 448: neither operand needs a scale, and every scale
// would be a multiply a value in a kernel that is bound by its instructions), so the accumulators and the epilogue are the
// f16 form's. A warpgroup's two weights are 32 KiB, so both sit in its slot from the start and nothing is reloaded; 4 QGMMA
// a product where the f16 form has 8 HGMMA. Outputs f16 as before.
template <bool PRE_NORMED, bool COND16, bool ACT16_IN, bool E8 = false, bool OUT8 = false>
__global__ void __launch_bounds__(256, 2) atomQkv90Ln2K(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  constexpr bool S5 = !PRE_NORMED;
  static_assert(!PRE_NORMED || (!COND16 && !ACT16_IN), "atomQkv90Ln2K PRE_NORMED takes no conditioning");
  static_assert(!E8 || !PRE_NORMED, "atomQkv90Ln2K E8 norms its own rows");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + Q2Lay::O_XK;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Q2Lay::O_BARS);     // [2]: a warpgroup's weight slot
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  const uint32_t slot = su(smem) + (uint32_t)(wg ? Q2Lay::O_WB : Q2Lay::O_WA);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 2; ++s) {          // W_q -> warpgroup 0's slot, W_g -> warpgroup 1's
      const uint32_t st = su(smem) + (uint32_t)(s ? Q2Lay::O_WB : Q2Lay::O_WA);
      barExpect(full + s, WUP_B);
      if constexpr (E8) {                  // W_q + W_k -> warpgroup 0's slot, W_g + W_v -> warpgroup 1's
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 0, 0, 2 + s);
      } else {
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
      }
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      PDL_WAIT(); PDL_TRIGGER();
      uint2 xq8[8], xk8[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + warp * 8 + r;
        if (row < p.A) {
          xq8[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk8[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq8[r] = xk8[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = warp * 8 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq8[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk8[r];
      }
    } else {
      // eight sample-fastest rows a warp: at most three positions (the third only when s0 >= 3)
      constexpr int NC = 3;
      const int idx0 = a0 + warp * 8;
      const int pos0 = idx0 / 5;
      const int s0   = idx0 - pos0 * 5;
      auto dpOf  = [&](int r) { const int off = s0 + r; return (off >= 10) ? 2 : (off >= 5) ? 1 : 0; };
      auto rowOf = [&](int r) { const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5; return samp * p.q1 + pos0 + dp; };
      auto liveOf = [&](int) { return idx0 < p.A; };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
            kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
          } else {
            qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { qs[d] = qh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
      // (f32 conditioning: the k side is 24 registers - with a previous-block term to apply first it is loaded after that
      //  step, when the term's 31 registers are free; without one, here with the q side)
      auto loadK = [&]() __attribute__((always_inline)) {
        if constexpr (!COND16) {
#pragma unroll
          for (int d = 0; d < NC; ++d) {
            const int pr = pos0 + d;
            if ((d < 2 || s0 >= 3) && pr < p.q1) {
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            } else {
              ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
        }
      };
      if (!p.prevY) loadK();
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if constexpr (ACT16_IN) {
          v[r] = liveOf(r) ? u2f4bf(__ldca(reinterpret_cast<const uint2*>(p.act16 + (size_t)rowOf(r) * 128) + lane)) : make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
          v[r] = liveOf(r) ? reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      if (p.prevY) {
        uint2 py8[8]; float4 pg[NC]; float pm[NC];
#pragma unroll
        for (int d = 0; d < NC; ++d) {
          const int pr = pos0 + d;
          if ((d < 2 || s0 >= 3) && pr < p.q1) {
            pg[d] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
            pm[d] = p.prevMask ? __ldg(p.prevMask + pr) : 1.f;
          } else {
            pg[d] = make_float4(0.f, 0.f, 0.f, 0.f); pm[d] = 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (liveOf(r)) py8[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)rowOf(r) * 128) + lane);
        }
        auto applyPrev = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          if (liveOf(r)) {
            const float4 pgr = selC(pg, rTag);
            const float4 yy = u2f4(py8[r]);
            v[r].x += yy.x * pgr.x; v[r].y += yy.y * pgr.y;
            v[r].z += yy.z * pgr.z; v[r].w += yy.w * pgr.w;
            if (p.prevMask) {
              const float pmr = selC(pm, rTag);
              v[r].x *= pmr; v[r].y *= pmr; v[r].z *= pmr; v[r].w *= pmr;
            }
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        };
        applyPrev(std::integral_constant<int, 0>{}); applyPrev(std::integral_constant<int, 1>{});
        applyPrev(std::integral_constant<int, 2>{}); applyPrev(std::integral_constant<int, 3>{});
        applyPrev(std::integral_constant<int, 4>{}); applyPrev(std::integral_constant<int, 5>{});
        applyPrev(std::integral_constant<int, 6>{}); applyPrev(std::integral_constant<int, 7>{});
        loadK();
      }
      float red[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float mean = red[r] * (1.f / 128.f);
        v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
        red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 8 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        uint32_t q4 = 0u, k4 = 0u;
        if (liveOf(r)) {
          float4 qsr, qhr, ksr, khr;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            qsr = u2f4h(make_uint2(qpv.x, qpv.y)); qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
            ksr = u2f4h(make_uint2(kpv.x, kpv.y)); khr = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            qsr = selC(qs, rTag); qhr = selC(qh, rTag); ksr = selC(ks, rTag); khr = selC(kh, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
          if constexpr (E8) {
            q4 = pack2q(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y) | (pack2q(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w) << 16);
            k4 = pack2q(ksr.x * vx + khr.x, ksr.y * vy + khr.y) | (pack2q(ksr.z * vz + khr.z, ksr.w * vw + khr.w) << 16);
          } else {
            hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                            pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
            hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                            pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
          }
        }
        if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
          const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
          *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
          *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
      storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
      storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  float acc[64];
  auto product = [&](uint32_t sX_u, uint32_t wOff) __attribute__((always_inline)) {
    fenceF(acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if constexpr (E8) {
      mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(slot + wOff + 0u));
      mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(slot + wOff + 32u));
      mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(slot + wOff + 64u));
      mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(slot + wOff + 96u));
    } else {
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slot + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slot + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slot + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slot + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slot + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slot + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slot + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slot + 16384u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(acc);
  };
  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  uint8_t* stg = smem + (wg ? 0 : Q2Lay::O_S);          // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
  auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
    const int colOff = wg * 128;
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    __syncwarp();
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  };

  auto stageAndStore8 = [&](uint8_t* dstBase, bool isFirstPair) __attribute__((always_inline)) {
    const int colOff = tid & 128;
    uint16_t* myOut16 = reinterpret_cast<uint16_t*>(stg);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
    uint32_t ovfBits = 0u;
    if (isFirstPair && (colOff != 0)) {
      uint32_t badA = 0u, badB = 0u;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        uint32_t hA, hB, uA, uB;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 0], acc[4 * c + 1], hA, uA);
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 2], acc[4 * c + 3], hB, uB);
        badA |= (((hA & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uA ^ 0x64006400u) & 0xff00ff00u);
        badB |= (((hB & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uB ^ 0x64006400u) & 0xff00ff00u);
      }
      ovfBits = (badA ? 0x00008080u : 0u) | (badB ? 0x80800000u : 0u);
    } else if (isFirstPair) {
      const float qs8 = p.qPreScale8;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float2 qb = __ldg(reinterpret_cast<const float2*>(p.qBias8 + 8 * c + 2 * q));
        const uint32_t eA = pack2q((acc[4 * c + 0] + qb.x) * qs8, (acc[4 * c + 1] + qb.y) * qs8);
        const uint32_t eB = pack2q((acc[4 * c + 2] + qb.x) * qs8, (acc[4 * c + 3] + qb.y) * qs8);
        const uint32_t pr = eA | (eB << 16);
        ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
      }
    } else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint32_t eA = pack2q(acc[4 * c + 0], acc[4 * c + 1]);
        const uint32_t eB = pack2q(acc[4 * c + 2], acc[4 * c + 3]);
        const uint32_t pr = eA | (eB << 16);
        ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
      }
    }
    if ((ovfBits & 0x80808080u) != 0u && p.pvOvf8) {
      const uint32_t liveOvfMask = ((a0 + wiw * 16 < p.A) ? 0x00008080u : 0u) | ((a0 + wiw * 16 + 8 < p.A) ? 0x80800000u : 0u);
      if ((ovfBits & liveOvfMask) != 0u) atomicExch(p.pvOvf8, 1u);
    }
    __syncwarp();
    const int col8 = lane & 7, sub = lane >> 3;
#pragma unroll
    for (int jg = 0; jg < 4; jg += 2) {
      if (a0 + wiw * 16 + 4 * jg < p.A) {
        uint4 v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) { const int srow = wiw * 16 + 4 * (jg + j) + sub; v[j] = myOutU4[srow * 8 + (col8 ^ (srow & 7))]; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int idx = a0 + wiw * 16 + 4 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
          *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8 * 16) = v[j];
        }
      }
    }
  };

  // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
  barWait(full + wg, 0);
  product(su(sXq), 0u);
  if constexpr (!E8) {
    if ((tid & 127) == 0) {      // the slot is free: W_k (warpgroup 0) / W_v (warpgroup 1)
      barExpect(full + wg, WUP_B);
      tma3(slot, &p.tm_w, full + wg, 0, 0, 2 + wg);
      tma3(slot + 16384u, &p.tm_w, full + wg, 64, 0, 2 + wg);
    }
  }
  __syncthreads();             // Xq is dead in both warpgroups
  if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.qg), true);
  else stageAndStore(p.qg);
  // second pair: k and v from Xk (E8: their weights are the slot's second half, there since the start)
  if constexpr (!E8) barWait(full + wg, 1);
  product(su(sXk), E8 ? 16384u : 0u);
  __syncwarp();   // the warp's row stores of the first output are issued
  if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.kv), false);
  else stageAndStore(p.kv);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// atomQkvSt90Ln2K (fable 12-21, #545b / #545c; gemini #588 COND16/ACT16_OUT/SKIP16/E8): atomQkvSt90LnK at two blocks an SM
template <int SRC, bool COND16 = false, bool ACT16_OUT = false, bool SKIP16 = false, bool E8 = false, bool OUT8 = false>
__global__ void __launch_bounds__(256, 2) atomQkvSt90Ln2K(const __grid_constant__ QkvStParams p) {
#if LF_TRI90
  constexpr bool PRE_NORMED = false, ACT16_IN = false;
  constexpr bool S5 = !PRE_NORMED;
  static_assert(!PRE_NORMED || (!COND16 && !ACT16_IN), "atomQkv90Ln2K PRE_NORMED takes no conditioning");
  static_assert(!E8 || !PRE_NORMED, "atomQkv90Ln2K E8 norms its own rows");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + Q2Lay::O_XK;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Q2Lay::O_BARS);     // [2]: a warpgroup's weight slot
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  const uint32_t slot = su(smem) + (uint32_t)(wg ? Q2Lay::O_WB : Q2Lay::O_WA);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 2; ++s) {          // W_q -> warpgroup 0's slot, W_g -> warpgroup 1's
      const uint32_t st = su(smem) + (uint32_t)(s ? Q2Lay::O_WB : Q2Lay::O_WA);
      barExpect(full + s, WUP_B);
      if constexpr (E8) {                  // W_q + W_k -> warpgroup 0's slot, W_g + W_v -> warpgroup 1's
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 0, 0, 2 + s);
      } else {
        tma3(st, &p.tm_w, full + s, 0, 0, s);
        tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
      }
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      PDL_WAIT(); PDL_TRIGGER();
      uint2 xq8[8], xk8[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + warp * 8 + r;
        if (row < p.A) {
          xq8[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk8[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq8[r] = xk8[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = warp * 8 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq8[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk8[r];
      }
    } else {
      // eight sample-fastest rows a warp: at most three positions (the third only when s0 >= 3)
      constexpr int NC = 3;
      const int idx0 = a0 + warp * 8;
      const int pos0 = idx0 / 5;
      const int s0   = idx0 - pos0 * 5;
      auto dpOf  = [&](int r) { const int off = s0 + r; return (off >= 10) ? 2 : (off >= 5) ? 1 : 0; };
      auto rowOf = [&](int r) { const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5; return samp * p.q1 + pos0 + dp; };
      auto liveOf = [&](int) { return idx0 < p.A; };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      float4 qs[COND16 ? 1 : NC], qh[COND16 ? 1 : NC], ks[COND16 ? 1 : NC], kh[COND16 ? 1 : NC];
      uint4 qp16[COND16 ? NC : 1], kp16[COND16 ? NC : 1];
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            qp16[d] = __ldca(p.qScSh16 + (size_t)pr * 32 + lane);
            kp16[d] = __ldca(p.kScSh16 + (size_t)pr * 32 + lane);
          } else {
            qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { qs[d] = qh[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
      // (f32 conditioning: the k side is 24 registers - with a previous-block term to apply first it is loaded after that
      //  step, when the term's 31 registers are free; without one, here with the q side)
      auto loadK = [&]() __attribute__((always_inline)) {
        if constexpr (!COND16) {
#pragma unroll
          for (int d = 0; d < NC; ++d) {
            const int pr = pos0 + d;
            if ((d < 2 || s0 >= 3) && pr < p.q1) {
              ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            } else {
              ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
        }
      };
      // (#545: the start kernel's operands. By position: mask, gather index, query mask (and qStart); SRC 1: the skip rows)
      float gmS[NC], qmS[NC]; int aiS[NC];
      float4 q0S[SRC == 0 ? NC : 1];
      float4 skS[(SRC == 1 && !SKIP16) ? 8 : 1];
      uint2 skS16[(SRC == 1 && SKIP16) ? 8 : 1];
      float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        gmS[d] = 0.f; qmS[d] = 0.f; aiS[d] = 0;
        if constexpr (SRC == 0) { q0S[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          gmS[d] = __ldg(p.stGmask + pr);
          if (gmS[d] != 0.f) {
            const int raw = __ldg(p.stIdx + pr);
            if constexpr (SRC == 0) { aiS[d] = raw; }
            else { aiS[d] = (int)(p.stDense == 24 ? ((unsigned)raw / 24u) : ((unsigned)raw / (unsigned)p.stDense)); }
          }
          qmS[d] = __ldg(p.stQMask + pr);
          if constexpr (SRC == 0) { q0S[d] = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)pr * 128) + lane); }
        }
      }
      if constexpr (SRC == 0) {
        wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp) + lane);
        wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128) + lane);
        wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256) + lane);
      } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if constexpr (SKIP16) {
            skS16[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.stSkip16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
          } else {
            skS[r] = liveOf(r) ? __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      float4 v[8];
      auto makeRow = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        v[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (liveOf(r)) {
          const int off5 = s0 + r, samp = off5 - dpOf(r) * 5;
          const float gm = selC(gmS, rTag), qm = selC(qmS, rTag);
          const int ai = selC(aiS, rTag);
          if constexpr (SRC == 0) {
            const float4 qs0 = selC(q0S, rTag);
            float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm != 0.f) {
              const float* pp = p.stX + ((size_t)ai + (size_t)samp * p.stN) * 3;
              const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
              u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
              u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
              u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
              u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
            }
            v[r] = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
          } else {
            const float4 u = (gm != 0.f)
                ? __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)ai + (size_t)samp * p.stN) * 128) + lane)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sk;
            if constexpr (SKIP16) { sk = u2f4(skS16[SRC == 1 ? r : 0]); }
            else                  { sk = skS[SRC == 1 ? r : 0]; }
            v[r] = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
          }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.stActOut16 + (size_t)rowOf(r) * 128)[lane] = f4u2bf(v[r]);
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        }
      };
      makeRow(std::integral_constant<int, 0>{}); makeRow(std::integral_constant<int, 1>{});
      makeRow(std::integral_constant<int, 2>{}); makeRow(std::integral_constant<int, 3>{});
      makeRow(std::integral_constant<int, 4>{}); makeRow(std::integral_constant<int, 5>{});
      makeRow(std::integral_constant<int, 6>{}); makeRow(std::integral_constant<int, 7>{});
      loadK();     // (the k side's 24 registers, once the start operands are dead; no-op when COND16)
      // the start kernels' one-pass LayerNorm (sum and sum of squares, the eight rows' reductions in flight together)
      float red[8], red2[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        red[r]  = (v[r].x + v[r].y) + (v[r].z + v[r].w);
        red2[r] = fmaf(v[r].x, v[r].x, fmaf(v[r].y, v[r].y, fmaf(v[r].z, v[r].z, v[r].w * v[r].w)));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          red[r]  += __shfl_xor_sync(0xffffffffu, red[r], o);
          red2[r] += __shfl_xor_sync(0xffffffffu, red2[r], o);
        }
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 8 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        uint32_t q4 = 0u, k4 = 0u;
        if (liveOf(r)) {
          float4 a, b, c2, dd;
          if constexpr (COND16) {
            const uint4 qpv = selC(qp16, rTag), kpv = selC(kp16, rTag);
            a = u2f4h(make_uint2(qpv.x, qpv.y)); b = u2f4bf(make_uint2(qpv.z, qpv.w));
            c2 = u2f4h(make_uint2(kpv.x, kpv.y)); dd = u2f4bf(make_uint2(kpv.z, kpv.w));
          } else {
            a = selC(qs, rTag); b = selC(qh, rTag); c2 = selC(ks, rTag); dd = selC(kh, rTag);
          }
          const float mean = red[r] * (1.f / 128.f);
          const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, red2[r] * (1.f / 128.f)), 0.f) + 1e-5f);
          const float mi = -mean * inv;
          const float n0 = fmaf(v[r].x, inv, mi), n1 = fmaf(v[r].y, inv, mi), n2 = fmaf(v[r].z, inv, mi), n3 = fmaf(v[r].w, inv, mi);
          if constexpr (E8) {
            q4 = pack2q(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)) | (pack2q(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w)) << 16);
            k4 = pack2q(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)) | (pack2q(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w)) << 16);
          } else {
            const half2 q01 = __floats2half2_rn(fmaf(a.x, n0, b.x), fmaf(a.y, n1, b.y)), q23 = __floats2half2_rn(fmaf(a.z, n2, b.z), fmaf(a.w, n3, b.w));
            const half2 k01 = __floats2half2_rn(fmaf(c2.x, n0, dd.x), fmaf(c2.y, n1, dd.y)), k23 = __floats2half2_rn(fmaf(c2.z, n2, dd.z), fmaf(c2.w, n3, dd.w));
            hq = make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
            hk = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
          }
        }
        if constexpr (E8) {
          const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
          *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
          *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
      storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
      storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  float acc[64];
  auto product = [&](uint32_t sX_u, uint32_t wOff) __attribute__((always_inline)) {
    fenceF(acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if constexpr (E8) {
      mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(slot + wOff + 0u));
      mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(slot + wOff + 32u));
      mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(slot + wOff + 64u));
      mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(slot + wOff + 96u));
    } else {
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slot + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slot + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slot + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slot + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slot + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slot + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slot + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slot + 16384u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(acc);
  };
  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  uint8_t* stg = smem + (wg ? 0 : Q2Lay::O_S);          // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
  auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
    const int colOff = wg * 128;
    uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
      myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
    }
    __syncwarp();
    const int col16 = lane & 15, sub = lane >> 4;
    if constexpr (S5) {
      // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
      for (int jg = 0; jg < 8; jg += 4) {
        if (a0 + wiw * 16 + 2 * jg < p.A) {
          uint4 v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
            *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = wiw * 16 + 2 * j + sub;
        const int idx = a0 + srow;
        if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
      }
    }
  };

  auto stageAndStore8 = [&](uint8_t* dstBase, bool isFirstPair) __attribute__((always_inline)) {
    const int colOff = tid & 128;
    uint16_t* myOut16 = reinterpret_cast<uint16_t*>(stg);
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
    uint32_t ovfBits = 0u;
    if (isFirstPair && (colOff != 0)) {
      uint32_t badA = 0u, badB = 0u;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        uint32_t hA, hB, uA, uB;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 0], acc[4 * c + 1], hA, uA);
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 2], acc[4 * c + 3], hB, uB);
        badA |= (((hA & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uA ^ 0x64006400u) & 0xff00ff00u);
        badB |= (((hB & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uB ^ 0x64006400u) & 0xff00ff00u);
      }
      ovfBits = (badA ? 0x00008080u : 0u) | (badB ? 0x80800000u : 0u);
    } else if (isFirstPair) {
      const float qs8 = p.qPreScale8;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float2 qb = __ldg(reinterpret_cast<const float2*>(p.qBias8 + 8 * c + 2 * q));
        const uint32_t eA = pack2q((acc[4 * c + 0] + qb.x) * qs8, (acc[4 * c + 1] + qb.y) * qs8);
        const uint32_t eB = pack2q((acc[4 * c + 2] + qb.x) * qs8, (acc[4 * c + 3] + qb.y) * qs8);
        const uint32_t pr = eA | (eB << 16);
        ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
      }
    } else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint32_t eA = pack2q(acc[4 * c + 0], acc[4 * c + 1]);
        const uint32_t eB = pack2q(acc[4 * c + 2], acc[4 * c + 3]);
        const uint32_t pr = eA | (eB << 16);
        ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
        const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
        myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
        myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
      }
    }
    if ((ovfBits & 0x80808080u) != 0u && p.pvOvf8) {
      const uint32_t liveOvfMask = ((a0 + wiw * 16 < p.A) ? 0x00008080u : 0u) | ((a0 + wiw * 16 + 8 < p.A) ? 0x80800000u : 0u);
      if ((ovfBits & liveOvfMask) != 0u) atomicExch(p.pvOvf8, 1u);
    }
    __syncwarp();
    const int col8 = lane & 7, sub = lane >> 3;
#pragma unroll
    for (int jg = 0; jg < 4; jg += 2) {
      if (a0 + wiw * 16 + 4 * jg < p.A) {
        uint4 v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) { const int srow = wiw * 16 + 4 * (jg + j) + sub; v[j] = myOutU4[srow * 8 + (col8 ^ (srow & 7))]; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int idx = a0 + wiw * 16 + 4 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
          *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8 * 16) = v[j];
        }
      }
    }
  };

  // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
  barWait(full + wg, 0);
  product(su(sXq), 0u);
  if constexpr (!E8) {
    if ((tid & 127) == 0) {      // the slot is free: W_k (warpgroup 0) / W_v (warpgroup 1)
      barExpect(full + wg, WUP_B);
      tma3(slot, &p.tm_w, full + wg, 0, 0, 2 + wg);
      tma3(slot + 16384u, &p.tm_w, full + wg, 64, 0, 2 + wg);
    }
  }
  __syncthreads();             // Xq is dead in both warpgroups
  if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.qg), true);
  else stageAndStore(p.qg);
  // second pair: k and v from Xk (E8: their weights are the slot's second half, there since the start)
  if constexpr (!E8) barWait(full + wg, 1);
  product(su(sXk), E8 ? 16384u : 0u);
  __syncwarp();   // the warp's row stores of the first output are issued
  if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.kv), false);
  else stageAndStore(p.kv);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (fable #538b) atomFfn90Ln2K<true, true, ACT16_IN, true, E8> on the fold path (p.out == nullptr), followed on the same 64
// rows by the NEXT block's atomQkv90Ln2K<false, true, true, E8>: the bf16 rows this kernel has just stored are normed from
// the registers, and the two warpgroups run the four projections as that kernel does (warpgroup 0: q then k, warpgroup 1:
// gate then v). The Qkv's tiles live in the Ffn's dead ones: Xq / Xk in [0, 32 KiB) once the epilogue has read the down
// sums there, warpgroup 0's weights at 80 KiB (slot 1, free after chunk 2: asked for then), warpgroup 1's at 48 KiB
// (slot 0's down third + slot 1's head, free after chunk 3), warpgroup 0's output stage at 32 KiB. Two blocks an SM, 256
// threads, 114,752 B as before. Same arithmetic, rounding points and stores as the two kernels.
template <bool ACT16_IN, bool E8, bool OUT8 = false>
__global__ void __launch_bounds__(256, 2) atomFfnQkv90Ln2K(const __grid_constant__ LnQParams p) {
  // (ChatGPT #686: the launcher fuses only calls without out / act16Out, so their store arms are dropped here)
  constexpr bool HAS_OUT = false, HAS_ACT16 = false;
#if LF_TRI90
  constexpr bool S5 = true, FAST64 = true, G306B = true, COND16 = true, ACT16_OUT = true;
  constexpr int QA_O = 81920, QB_O = 49152, QS_O = 32768;
  static_assert(QA_O >= Ln2Lay::O_S1 && QA_O + WUP_B <= Ln2Lay::O_BARS && QB_O >= Ln2Lay::O_S0 + WUP_B && QB_O + WUP_B <= QA_O &&
                QS_O + SX_B <= QB_O && 64 * 132 * 4 <= QB_O, "atomFfnQkv90Ln2K tiles");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sAtt = smem + Ln2Lay::O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Ln2Lay::O_BARS);   // [2]: a slot's weights are in
  uint64_t* hf = full + 2;                                                // [2]: a slot's hidden tile is written
  uint64_t* fullQ = full + 4;                                             // [2]: a warpgroup's Qkv weights are in
  const int tid = threadIdx.x, cwarp = tid >> 5, lane = tid & 31;
  const uint32_t slot0 = su(smem) + (uint32_t)Ln2Lay::O_S0, slot1 = su(smem) + (uint32_t)Ln2Lay::O_S1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1); barInit(hf, E8 ? 1u : 4u); barInit(hf + 1, E8 ? 1u : 4u); barInit(fullQ, 1); barInit(fullQ + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {            // TR2's weights -> slot 0
    barExpect(full, WUP_B);
    tma3(slot0, &p.tm_up, full, 0, 0, 0);
    tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 0);
  }
  constexpr uint32_t CH_B = E8 ? 24576u : (uint32_t)STG_B;       // a chunk's up + down tiles
  if (tid == 128) {          // chunk 0 -> slot 1 (E8 sym: W_up[0..1] -> [80..112 KiB))
    if constexpr (E8) {
      const uint32_t regD = su(smem) + (uint32_t)QA_O;
      barExpect(full + 1, WUP_B);
      tma3(regD, &p.tm_u, full + 1, 0, 0, 0);
      tma3(regD + 16384u, &p.tm_u, full + 1, 0, 0, 1);
    } else {
      barExpect(full + 1, CH_B);
      tma3(slot1, &p.tm_up, full + 1, 0, 0, 1);
      tma3(slot1 + 16384u, &p.tm_up, full + 1, 64, 0, 1);
      tma3(slot1 + WUP_B, &p.tm_dn, full + 1, 0, 0, 0);
    }
  }
  const float invU = E8 ? __ldg(p.e8sc) : 1.f, invD = E8 ? __ldg(p.e8sc + 1) : 1.f;
  const float cU = 0.5f * invU, kH = 0.5f * invU * invU * p.e8h;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }
  {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    barWait(full, 0);
    const uint32_t st = slot0 + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    __syncthreads();
    if (tid == 128) {        // every warp is past TR2's products: chunk 1's up weights over TR2's (E8 sym: W_up[2..3])
      if constexpr (E8) {
        barExpect(full, WUP_B);
        tma3(slot0, &p.tm_u, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_u, full, 0, 0, 3);
      } else {
        barExpect(full, CH_B);
        tma3(slot0, &p.tm_up, full, 0, 0, 2);
        tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 2);
      }
    }
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    {
      float red[8], mean8[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (HAS_OUT) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;
        }
        aReg[r] = v;                  // (the one copy of the row: the centred row is re-derived from it, 32 registers less)
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = aReg[r];
        const float mean = red[r] * (1.f / 128.f);
        mean8[r] = mean;
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        uint32_t q4 = 0u;
        if (liveOf(r)) {
          float4 v = aReg[r];
          const float mean = mean8[r];
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          if constexpr (E8) {     // (rounded as they are: |x| < 448, and e4m3's subnormal step 2^-10 is far below its 3-bit rounding of a row's larger values)
            q4 = pack2q(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y) |
                 (pack2q(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w) << 16);
          } else {
            h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                            pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
          }
        }
        if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
          *reinterpret_cast<uint32_t*>(sX + (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u) = q4;
        } else {
          const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sX + off) = h2;
        }
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if constexpr (!E8) {
    if (tid == 128) tma3(slot0 + WUP_B, &p.tm_dn, full, 0, 0, 1);   // chunk 1's down weights over the dead TR2 result
  }
  // (#947: CUDA 13 CCTL.E.PF1 of epilogue tg16 & fused QKV qScSh16/kScSh16 before FFN loop; 0 extra regs, 0 spills, bit-exact)
  if ((p.lnI & 2) && (lane & 7) == 0) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const int pr = pos0 + d;
      if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
        if ((lane & 15) == 0)
          asm volatile("prefetch.global.L1 [%0];\n" :: "l"(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane));
        asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                     :: "l"(p.qScSh16 + (size_t)pr * 32 + lane), "l"(p.kScSh16 + (size_t)pr * 32 + lane));
      }
    }
  }

  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  const int wiwE = cwarp & 3, gE = lane >> 2, qE = lane & 3;
  const int rAE = wiwE * 16 + gE, rBE = rAE + 8;
  if constexpr (E8) {
    // Symmetric 2-Phase N-Split E8 FFN (QKV-fused): Phase 1 parallel Up+SwiGLU (wg0: c0,c1; wg1: c2,c3 -> sH[48..64 KiB)),
    // Phase 2 symmetric N-split Down (c=0..3 in exact ((c0+c1)+c2)+c3 order, wg0: cols 0..63, wg1: cols 64..127).
    {
      float gv[64];
      barWait(full + (1 - wg), (uint32_t)wg);
#pragma unroll 1
      for (int ci = 0; ci < 2; ++ci) {
        uint32_t sx = su(smem);
        asm volatile("" : "+r"(sx));
        const uint32_t st = sx + (wg ? 16384u : (uint32_t)QA_O) + (uint32_t)ci * 16384u;
        fenceF(gv);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaQ128<0>(gv, desc128(sx + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sx + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sx + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sx + 96u), desc128(st + 96u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(gv);
        if (tid == 128) {
          barExpect(hf + ci, 16384u);
          tma3(slot0 + (uint32_t)ci * 16384u,         &p.tm_dn, hf + ci, 0, 0, ci * 2);
          tma3(slot0 + (uint32_t)ci * 16384u + 8192u, &p.tm_dn, hf + ci, 0, 0, ci * 2 + 1);
        }
        if (tid == 0 && ci == 1) {
          const uint32_t wq0 = su(smem) + (uint32_t)QA_O;
          barExpect(fullQ, WUP_B);
          tma3(wq0,          &p.tm_w, fullQ, 0, 0, 0);
          tma3(wq0 + 16384u, &p.tm_w, fullQ, 0, 0, 2);
        }
        uint8_t* hS = smem + Ln2Lay::O_ATT + (wg * 2 + ci) * 4096;
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    {
      float o[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      barWait(hf, 0); barWait(hf + 1, 0);
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      auto mmaQ64_1 = [&](float (&d)[32], uint64_t da, uint64_t db) __attribute__((always_inline)) {
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
          "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
          : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
            "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
            "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
            "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
          : "l"(da), "l"(db));
      };
      uint32_t sBase = su(smem);
      asm volatile("" : "+r"(sBase));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t h_u = sBase + (uint32_t)Ln2Lay::O_ATT + (uint32_t)c * 4096u;
        const uint32_t w_u = sBase + (uint32_t)Ln2Lay::O_S0 + (uint32_t)c * 8192u + (uint32_t)wg * 4096u;
        mmaQ64_1(o, desc64q(h_u + 0u),  desc64q(w_u + 0u));
        mmaQ64_1(o, desc64q(h_u + 32u), desc64q(w_u + 32u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      __syncthreads();  // both WGs finished reading sH & W_dn before sO0 [0..33792) & QKV weight TMA [48..80 KiB)
      if (tid == 0) {
        const uint32_t wq1 = su(smem) + (uint32_t)QB_O;
        barExpect(fullQ + 1, WUP_B);
        tma3(wq1,          &p.tm_w, fullQ + 1, 0, 0, 1);
        tma3(wq1 + 16384u, &p.tm_w, fullQ + 1, 0, 0, 3);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int col = wg * 64 + 8 * c + 2 * qE;
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      }
    }
  } else {
  if (wg == 0) {
    float gv[64];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(full + s, (c == 1 || c == 2) ? 1u : 0u);
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<0>(gv, desc128(sX_u + 0u),  desc128(st + 0u));
        mmaQ128<1>(gv, desc128(sX_u + 32u), desc128(st + 32u));
        mmaQ128<1>(gv, desc128(sX_u + 64u), desc128(st + 64u));
        mmaQ128<1>(gv, desc128(sX_u + 96u), desc128(st + 96u));
      } else {
        mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
        mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(gv);
      // SwiGLU, and the hidden tile [64 rows][64 k] f16 into the slot's first 8 KiB as an SW128 A operand (the up weights are dead)
      // (E8: e4m3 at p.e8h into the first 4 KiB, 64-byte rows under the 64B swizzle)
      uint8_t* hS = smem + (s ? Ln2Lay::O_S1 : Ln2Lay::O_S0);
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        if constexpr (E8) {
          // (g = G invU, v = V invU: h e8h = G sigmoid(G invU) V (invU^2 e8h), and the sigmoid is 0.5 tanh(0.5 g) + 0.5: both
          //  factors go into its constants - no multiply more than the f16 form)
          auto sw = [&](int k) {
            const float G = gv[4 * cc + k];
            float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(cU * G));
            return G * fmaf(kH, th, kH) * gv[32 + 4 * cc + k];
          };
          *reinterpret_cast<uint16_t*>(hS + rAE * 64 + (((cc >> 1) ^ ((rAE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(0), sw(1));
          *reinterpret_cast<uint16_t*>(hS + rBE * 64 + (((cc >> 1) ^ ((rBE >> 1) & 3)) << 4) + (cc & 1) * 8 + qE * 2) = (uint16_t)pack2q(sw(2), sw(3));
        } else {
          auto sw = [&](int k) { const float gg = gv[4 * cc + k]; return gg * sigm(gg) * gv[32 + 4 * cc + k]; };
          *reinterpret_cast<uint32_t*>(hS + rAE * 128 + ((cc ^ (rAE & 7)) << 4) + qE * 4) = pack2h(sw(0), sw(1));
          *reinterpret_cast<uint32_t*>(hS + rBE * 128 + ((cc ^ (rBE & 7)) << 4) + qE * 4) = pack2h(sw(2), sw(3));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      // (fable #774, CZ: the hidden tile is 32 lanes' stores, each lane's own proxy fence, and ONE arrival by lane 0. The
      //  compiled code is straight-line from the tensor wait to the arrival, so the lanes cannot be apart there today;
      //  the warp rendezvous makes that a property of the source: lane 0 arrives after every lane's stores and fence)
      __syncwarp();
      if (lane == 0) barArrive(hf + s);
    }
  } else {
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(hf + s, (uint32_t)(c >> 1));
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if constexpr (E8) {
        mmaQ128<1>(o, desc64q(st + 0u),  desc64q(st + (uint32_t)WUP_B + 0u));
        mmaQ128<1>(o, desc64q(st + 32u), desc64q(st + (uint32_t)WUP_B + 32u));
      } else {
        mmaSS128<1>(o, desc128(st + 0u),  desc128(st + (uint32_t)WUP_B + 0u));
        mmaSS128<1>(o, desc128(st + 32u), desc128(st + (uint32_t)WUP_B + 32u));
        mmaSS128<1>(o, desc128(st + 64u), desc128(st + (uint32_t)WUP_B + 64u));
        mmaSS128<1>(o, desc128(st + 96u), desc128(st + (uint32_t)WUP_B + 96u));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      if (tid == 128 && c < 2) {       // the slot is free: chunk c + 2
        barExpect(full + s, CH_B);
        if constexpr (E8) {
          tma3(st, &p.tm_u, full + s, 0, 0, c + 2);
        } else {
          tma3(st, &p.tm_up, full + s, 0, 0, c + 3);
          tma3(st + 16384u, &p.tm_up, full + s, 64, 0, c + 3);
        }
        tma3(st + (uint32_t)WUP_B, &p.tm_dn, full + s, 0, 0, c + 2);
      }
      if (tid == 128 && c >= 2) {      // the next Qkv's weights: warpgroup 0's when slot 1 is done (chunk 2), warpgroup 1's after chunk 3
        const int w = c - 2;
        const uint32_t wq = su(smem) + (uint32_t)(w ? QB_O : QA_O);
        barExpect(fullQ + w, WUP_B);
        if constexpr (E8) {            // W_q + W_k / W_g + W_v, 16 KiB each
          tma3(wq, &p.tm_w, fullQ + w, 0, 0, w);
          tma3(wq + 16384u, &p.tm_w, fullQ + w, 0, 0, 2 + w);
        } else {                       // W_q / W_g; W_k / W_v follow when the first product is done
          tma3(wq, &p.tm_w, fullQ + w, 0, 0, w);
          tma3(wq + 16384u, &p.tm_w, fullQ + w, 64, 0, w);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col = 8 * c + 2 * qE;
      if constexpr (E8) {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0] * invD, o[4 * c + 1] * invD);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2] * invD, o[4 * c + 3] * invD);
      } else {
        *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
        *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
      }
    }
  }
  }
  __syncthreads();
    if (!HAS_OUT) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      // the next Qkv's AdaLN rows (fold constants): they arrive under the epilogue
      uint4 qp16[3], kp16[3];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && pr < p.q1) {
          qp16[d] = __ldg(p.qScSh16 + (size_t)pr * 32 + lane);
          kp16[d] = __ldg(p.kScSh16 + (size_t)pr * 32 + lane);
        } else {
          qp16[d] = kp16[d] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint2 xb[8];                // the rows as the next Qkv would read them back (bf16), zero where there is no row
#pragma unroll
      for (int r = 0; r < 8; ++r) { xb[r] = make_uint2(0u, 0u); }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x) * tgv.x; xv.y += (o0.y) * tgv.y;
            xv.z += (o0.z) * tgv.z; xv.w += (o0.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            xb[r] = f4u2bf(xv);
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = xb[r];
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (HAS_ACT16) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
      // ---- the next block's Qkv on these rows (atomQkv90Ln2K's code from its LayerNorm on)
      __syncthreads();            // (every warp has read its rows of the down sums: the tiles below overwrite them)
      {
        uint8_t* sXq = smem;
        uint8_t* sXk = smem + SX_B;
        const uint32_t slotQ = su(smem) + (uint32_t)(wg ? QB_O : QA_O);
        float4 v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = u2f4bf(xb[r]);
        float red[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float mean = red[r] * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
        }
        auto storeQk = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          const int srow = cwarp * 8 + r;
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          uint32_t q4 = 0u, k4 = 0u;
          if (liveOf(r)) {
            float4 qsr, qhr, ksr, khr;
            {
              const uint4 qpv = selF(qp16, rTag), kpv = selF(kp16, rTag);
              qsr = u2f4h(make_uint2(qpv.x, qpv.y)); qhr = u2f4bf(make_uint2(qpv.z, qpv.w));
              ksr = u2f4h(make_uint2(kpv.x, kpv.y)); khr = u2f4bf(make_uint2(kpv.z, kpv.w));
            }
            const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.qEps);
            const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
            if constexpr (E8) {
              q4 = pack2q(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y) | (pack2q(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w) << 16);
              k4 = pack2q(ksr.x * vx + khr.x, ksr.y * vy + khr.y) | (pack2q(ksr.z * vz + khr.z, ksr.w * vw + khr.w) << 16);
            } else {
              hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                              pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
              hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                              pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
            }
          }
          if constexpr (E8) {      // a row = 128 bytes, one 128B-swizzled line: this thread's four channels
            const uint32_t off8 = (uint32_t)srow * 128u + ((((uint32_t)lane >> 2) ^ ((uint32_t)srow & 7u)) << 4) + ((uint32_t)lane & 3u) * 4u;
            *reinterpret_cast<uint32_t*>(sXq + off8) = q4;
            *reinterpret_cast<uint32_t*>(sXk + off8) = k4;
          } else {
            const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
            *reinterpret_cast<uint2*>(sXq + off) = hq;
            *reinterpret_cast<uint2*>(sXk + off) = hk;
          }
        };
        storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
        storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
        storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
        storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        float acc[64];
        auto product = [&](uint32_t sX_u, uint32_t wOff) __attribute__((always_inline)) {
          fenceF(acc);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          if constexpr (E8) {
            mmaQ128<0>(acc, desc128(sX_u + 0u),  desc128(slotQ + wOff + 0u));
            mmaQ128<1>(acc, desc128(sX_u + 32u), desc128(slotQ + wOff + 32u));
            mmaQ128<1>(acc, desc128(sX_u + 64u), desc128(slotQ + wOff + 64u));
            mmaQ128<1>(acc, desc128(sX_u + 96u), desc128(slotQ + wOff + 96u));
          } else {
          mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slotQ + 0u));
          mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slotQ + 32u));
          mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slotQ + 64u));
          mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slotQ + 96u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slotQ + 16384u + 0u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slotQ + 16384u + 32u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slotQ + 16384u + 64u));
          mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slotQ + 16384u + 96u));
          }
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          fenceF(acc);
        };
        const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
        const int rA = wiw * 16 + g, rB = rA + 8;
        uint8_t* stg = smem + (wg ? 0 : QS_O);                // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
        auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
          const int colOff = tid & 128;       // (= wg * 128; chatgpt: from tid it costs no spilled word in the f16 form)
          uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
          const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
#pragma unroll
          for (int c = 0; c < 16; ++c) {
            myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
            myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
          }
          __syncwarp();
          const int col16 = lane & 15, sub = lane >> 4;
          if constexpr (S5) {
            // (ChatGPT #684: A = 5 q1 with q1 % 8 == 0, so rows of 8 are live or dead together: two tests, stores in groups of four)
#pragma unroll
            for (int jg = 0; jg < 8; jg += 4) {
              if (a0 + wiw * 16 + 2 * jg < p.A) {
                uint4 v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { const int srow = wiw * 16 + 2 * (jg + j) + sub; v[j] = myOutU4[srow * 16 + (col16 ^ (srow & 7))]; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int idx = a0 + wiw * 16 + 2 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
                  *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = v[j];
                }
              }
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int srow = wiw * 16 + 2 * j + sub;
              const int idx = a0 + srow;
              if (idx < p.A) *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
            }
          }
        };

        auto stageAndStore8 = [&](uint8_t* dstBase, bool isFirstPair) __attribute__((always_inline)) {
          const int colOff = tid & 128;
          uint16_t* myOut16 = reinterpret_cast<uint16_t*>(stg);
          const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
          uint32_t ovfBits = 0u;
          if (isFirstPair && (colOff != 0)) {
            uint32_t badA = 0u, badB = 0u;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
              uint32_t hA, hB, uA, uB;
              myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 0], acc[4 * c + 1], hA, uA);
              myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = pack2g8(acc[4 * c + 2], acc[4 * c + 3], hB, uB);
              badA |= (((hA & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uA ^ 0x64006400u) & 0xff00ff00u);
              badB |= (((hB & 0x7c007c00u) + 0x04000400u) & 0x80008000u) | ((uB ^ 0x64006400u) & 0xff00ff00u);
            }
            ovfBits = (badA ? 0x00008080u : 0u) | (badB ? 0x80800000u : 0u);
          } else if (isFirstPair) {
            const float qs8 = p.qPreScale8;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              const float2 qb = __ldg(reinterpret_cast<const float2*>(p.qBias8 + 8 * c + 2 * q));
              const uint32_t eA = pack2q((acc[4 * c + 0] + qb.x) * qs8, (acc[4 * c + 1] + qb.y) * qs8);
              const uint32_t eB = pack2q((acc[4 * c + 2] + qb.x) * qs8, (acc[4 * c + 3] + qb.y) * qs8);
              const uint32_t pr = eA | (eB << 16);
              ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
              const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
              myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
              myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
            }
          } else {
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              const uint32_t eA = pack2q(acc[4 * c + 0], acc[4 * c + 1]);
              const uint32_t eB = pack2q(acc[4 * c + 2], acc[4 * c + 3]);
              const uint32_t pr = eA | (eB << 16);
              ovfBits |= ((pr & 0x7f7f7f7fu) + 0x02020202u);
              const int ch = c >> 1, sub2 = ((c & 1) << 2) + q;
              myOut16[rA * 64 + ((ch ^ (rA & 7)) << 3) + sub2] = (uint16_t)eA;
              myOut16[rB * 64 + ((ch ^ (rB & 7)) << 3) + sub2] = (uint16_t)eB;
            }
          }
          if ((ovfBits & 0x80808080u) != 0u && p.pvOvf8) {
            const uint32_t liveOvfMask = ((a0 + wiw * 16 < p.A) ? 0x00008080u : 0u) | ((a0 + wiw * 16 + 8 < p.A) ? 0x80800000u : 0u);
            if ((ovfBits & liveOvfMask) != 0u) atomicExch(p.pvOvf8, 1u);
          }
          __syncwarp();
          const int col8 = lane & 7, sub = lane >> 3;
#pragma unroll
          for (int jg = 0; jg < 4; jg += 2) {
            if (a0 + wiw * 16 + 4 * jg < p.A) {
              uint4 v[2];
#pragma unroll
              for (int j = 0; j < 2; ++j) { const int srow = wiw * 16 + 4 * (jg + j) + sub; v[j] = myOutU4[srow * 8 + (col8 ^ (srow & 7))]; }
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int idx = a0 + wiw * 16 + 4 * (jg + j) + sub, pos = idx / 5, samp = idx - pos * 5, row = samp * p.q1 + pos;
                *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8 * 16) = v[j];
              }
            }
          }
        };

        // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
        barWait(fullQ + wg, 0);
        product(su(sXq), 0u);
        if constexpr (!E8) {
          if ((tid & 127) == 0) {      // the slotQ is free: W_k (warpgroup 0) / W_v (warpgroup 1)
            barExpect(fullQ + wg, WUP_B);
            tma3(slotQ, &p.tm_w, fullQ + wg, 0, 0, 2 + wg);
            tma3(slotQ + 16384u, &p.tm_w, fullQ + wg, 64, 0, 2 + wg);
          }
        }
        __syncthreads();             // Xq is dead in both warpgroups
        if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.qg), true);
        else stageAndStore(p.qg);
        // second pair: k and v from Xk (E8: their weights are the slot's second half, there since the start)
        if constexpr (!E8) barWait(fullQ + wg, 1);
        product(su(sXk), E8 ? 16384u : 0u);
        __syncwarp();   // the warp's row stores of the first output are issued
        if constexpr (OUT8) stageAndStore8(reinterpret_cast<uint8_t*>(p.kv), false);
        else stageAndStore(p.kv);
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// atomFfn90Ln2XK (fable 12-19): atomFfn90Ln2K for the calls that must keep the 64-row kernel's bytes (the plain modes: f32
// state, f32 conditioning). Same two blocks an SM, same U / D warpgroups and slots; three changes give the 64-row kernel's
// sum tree (c0 + c2) + (c1 + c3) from the one down accumulator:
//   - the chunks are taken in the order 0, 2, 1, 3;
//   - after chunk 2 the partial sum is set aside (32 registers + 16 KiB of slot 1's dead up weights), the accumulator
//     restarts from zero for chunks 1 and 3, and the two partial sums are added at the end;
//   - warpgroup D does not hold its residual rows across the products (those 32 registers hold the partial sum): it writes
//     them to act where the 64-row kernel's deferred-add path writes them, and reads them back for the gate / mask
//     epilogue. Warpgroup U keeps its rows in registers as before.
template <bool G306B>
__global__ void __launch_bounds__(256, 2) atomFfn90Ln2XK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  constexpr bool S5 = true, FAST64 = true, COND16 = false, ACT16_IN = false, ACT16_OUT = false;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sAtt = smem + Ln2Lay::O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Ln2Lay::O_BARS);   // [2]: a slot's weights are in
  uint64_t* hf = full + 2;                                                // [2]: a slot's hidden tile is written
  const int tid = threadIdx.x, cwarp = tid >> 5, lane = tid & 31;
  const uint32_t slot0 = su(smem) + (uint32_t)Ln2Lay::O_S0, slot1 = su(smem) + (uint32_t)Ln2Lay::O_S1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
    barInit(full, 1); barInit(full + 1, 1); barInit(hf, 4); barInit(hf + 1, 4);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {            // TR2's weights -> slot 0
    barExpect(full, WUP_B);
    tma3(slot0, &p.tm_up, full, 0, 0, 0);
    tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 0);
  }
  if (tid == 128) {          // chunk 0 -> slot 1
    barExpect(full + 1, STG_B);
    tma3(slot1, &p.tm_up, full + 1, 0, 0, 1);
    tma3(slot1 + 16384u, &p.tm_up, full + 1, 64, 0, 1);
    tma3(slot1 + WUP_B, &p.tm_dn, full + 1, 0, 0, 0);
  }
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  constexpr int NC = S5 ? 3 : 8;
  const int idx0 = a0 + cwarp * 8;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int s0   = S5 ? (idx0 - pos0 * 5) : 0;
  auto dpOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r;
      return (off >= 10) ? 2 : (off >= 5) ? 1 : 0;
    } else {
      return r;
    }
  };
  auto posOf = [&](int r) { return S5 ? (pos0 + dpOf(r)) : 0; };
  auto rowOf = [&](int r) {
    if constexpr (S5) {
      const int off = s0 + r, dp = (off >= 10) ? 2 : (off >= 5) ? 1 : 0, samp = off - dp * 5;
      return samp * p.q1 + pos0 + dp;
    } else {
      return idx0 + r;
    }
  };
  auto liveOf = [&](int r) { return S5 ? (idx0 < p.A) : (idx0 + r < p.A); };
  auto selF = [&](const auto& arr, auto rTag) {
    constexpr int r = decltype(rTag)::value;
    if constexpr (!S5) return arr[r];
    else if constexpr (r % 5 == 0) return arr[r / 5];
    else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
  };
  float4 aReg[FAST64 ? 8 : 1];
  uint2 aRaw16[(FAST64 && ACT16_IN) ? 8 : 1];
  float4 gPre[(FAST64 && !COND16) ? NC : 1], scPre[(FAST64 && !COND16) ? NC : 1], shPre[(FAST64 && !COND16) ? NC : 1];
  uint2 gPre16[(FAST64 && COND16) ? NC : 1];
  uint4 spPre16[(FAST64 && COND16) ? NC : 1];
  if constexpr (FAST64) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if constexpr (ACT16_IN) {
        aRaw16[r] = liveOf(r) ? __ldca(reinterpret_cast<const uint2*>(p.actIn16 + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
      } else {
        aReg[r] = liveOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const int pr = pos0 + d;
        if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
          if constexpr (COND16) {
            gPre16[d] = __ldca(reinterpret_cast<const uint2*>(p.gate16 + (size_t)pr * 128) + lane);
            spPre16[d] = __ldca(p.scSh16 + (size_t)pr * 32 + lane);
          } else {
            gPre[d]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[d] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[d] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          }
        } else {
          if constexpr (COND16) { gPre16[d] = make_uint2(0u, 0u); spPre16[d] = make_uint4(0u, 0u, 0u, 0u); }
          else { gPre[d] = scPre[d] = shPre[d] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = idx0 + r;
        if (row < p.A) {
          const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
          const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
  }
  {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!)
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      y8[r] = liveOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)rowOf(r) * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    barWait(full, 0);
    const uint32_t st = slot0 + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    __syncthreads();
    if (tid == 128) {        // every warp is past TR2's products: chunk 2's up weights over TR2's (its down tile follows the residual)
      barExpect(full, STG_B);
      tma3(slot0, &p.tm_up, full, 0, 0, 3);
      tma3(slot0 + 16384u, &p.tm_up, full, 64, 0, 3);
    }
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
    {
      float red[8], mean8[8];
      auto stepResT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        float4 v = ACT16_IN ? u2f4bf(aRaw16[r]) : aReg[r];
        if (liveOf(r)) {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          const float4 gv = COND16 ? u2f4h(selF(gPre16, rTag)) : selF(gPre, rTag);
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out || wg) reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v;   // (warpgroup D also without p.out: it reads the row back for the epilogue)
        }
        aReg[r] = v;                  // (the one copy of the row: the centred row is re-derived from it, 32 registers less)
        red[r] = (v.x + v.y) + (v.z + v.w);
      };
      stepResT(std::integral_constant<int, 0>{}); stepResT(std::integral_constant<int, 1>{});
      stepResT(std::integral_constant<int, 2>{}); stepResT(std::integral_constant<int, 3>{});
      stepResT(std::integral_constant<int, 4>{}); stepResT(std::integral_constant<int, 5>{});
      stepResT(std::integral_constant<int, 6>{}); stepResT(std::integral_constant<int, 7>{});
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float4 v = aReg[r];
        const float mean = red[r] * (1.f / 128.f);
        mean8[r] = mean;
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        red[r] = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeXT = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        uint2 h2 = make_uint2(0u, 0u);
        if (liveOf(r)) {
          float4 v = aReg[r];
          const float mean = mean8[r];
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float4 sc, sh;
          if constexpr (COND16) {
            const uint4 sp = selF(spPre16, rTag);
            sc = u2f4h(make_uint2(sp.x, sp.y)); sh = u2f4bf(make_uint2(sp.z, sp.w));
          } else {
            sc = selF(scPre, rTag); sh = selF(shPre, rTag);
          }
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sX + off) = h2;
      };
      storeXT(std::integral_constant<int, 0>{}); storeXT(std::integral_constant<int, 1>{});
      storeXT(std::integral_constant<int, 2>{}); storeXT(std::integral_constant<int, 3>{});
      storeXT(std::integral_constant<int, 4>{}); storeXT(std::integral_constant<int, 5>{});
      storeXT(std::integral_constant<int, 6>{}); storeXT(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (tid == 128) tma3(slot0 + WUP_B, &p.tm_dn, full, 0, 0, 2);   // chunk 2's down weights over the dead TR2 result

  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  const int wiwE = cwarp & 3, gE = lane >> 2, qE = lane & 3;
  const int rAE = wiwE * 16 + gE, rBE = rAE + 8;
  if (wg == 0) {
    float gv[64];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(full + s, (c == 1 || c == 2) ? 1u : 0u);
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
      mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
      mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
      mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
      mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
      mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
      mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
      mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(gv);
      // SwiGLU, and the hidden tile [64 rows][64 k] f16 into the slot's first 8 KiB as an SW128 A operand (the up weights are dead)
      uint8_t* hS = smem + (s ? Ln2Lay::O_S1 : Ln2Lay::O_S0);
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        auto sw = [&](int k) { const float gg = gv[4 * cc + k]; return gg * sigm(gg) * gv[32 + 4 * cc + k]; };
        *reinterpret_cast<uint32_t*>(hS + rAE * 128 + ((cc ^ (rAE & 7)) << 4) + qE * 4) = pack2h(sw(0), sw(1));
        *reinterpret_cast<uint32_t*>(hS + rBE * 128 + ((cc ^ (rBE & 7)) << 4) + qE * 4) = pack2h(sw(2), sw(3));
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      // (fable #774, CZ: the hidden tile is 32 lanes' stores, each lane's own proxy fence, and ONE arrival by lane 0. The
      //  compiled code is straight-line from the tensor wait to the arrival, so the lanes cannot be apart there today;
      //  the warp rendezvous makes that a property of the source: lane 0 arrives after every lane's stores and fence)
      __syncwarp();
      if (lane == 0) barArrive(hf + s);
    }
  } else {
    float o[64], aHold[32];
#pragma unroll
    for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
#pragma unroll
    for (int i = 0; i < 32; ++i) { aHold[i] = 0.f; }
    // the partial sum of chunks 0 + 2, while chunks 1 + 3 are accumulated: half in registers, half in 16 KiB of slot 1's up
    // weights (dead once the third chunk's hidden tile is written, which the wait below has just seen)
    float4* park = reinterpret_cast<float4*>(smem + Ln2Lay::O_S1 + 16384) + (tid & 127);   // park[128 i]: unit stride across a warp's lanes (banks)
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {          // c: the place in the order; the chunk is {0, 2, 1, 3}[c]
      const int s = (c + 1) & 1;
      const uint32_t st = (s ? slot1 : slot0);
      barWait(hf + s, (uint32_t)(c >> 1));
      if (c == 2) {
        fenceF(o);
#pragma unroll
        for (int i = 0; i < 32; ++i) { aHold[i] = o[i]; }
#pragma unroll
        for (int i = 0; i < 8; ++i) { park[128 * i] = make_float4(o[32 + 4 * i], o[33 + 4 * i], o[34 + 4 * i], o[35 + 4 * i]); }
#pragma unroll
        for (int i = 0; i < 64; ++i) { o[i] = 0.f; }
      }
      fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128<1>(o, desc128(st + 0u),  desc128(st + (uint32_t)WUP_B + 0u));
      mmaSS128<1>(o, desc128(st + 32u), desc128(st + (uint32_t)WUP_B + 32u));
      mmaSS128<1>(o, desc128(st + 64u), desc128(st + (uint32_t)WUP_B + 64u));
      mmaSS128<1>(o, desc128(st + 96u), desc128(st + (uint32_t)WUP_B + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(o);
      if (tid == 128 && c < 2) {       // the slot is free: the chunk two places on, {1, 3}[c]
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, 2 * c + 2);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, 2 * c + 2);
        tma3(st + (uint32_t)WUP_B, &p.tm_dn, full + s, 0, 0, 2 * c + 1);
      }
    }
    // (chunks 0 + 2) + (chunks 1 + 3): the 64-row kernel's o0 + o1
#pragma unroll
    for (int i = 0; i < 32; ++i) { o[i] = aHold[i] + o[i]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 a4 = park[128 * i];
      o[32 + 4 * i] = a4.x + o[32 + 4 * i]; o[33 + 4 * i] = a4.y + o[33 + 4 * i];
      o[34 + 4 * i] = a4.z + o[34 + 4 * i]; o[35 + 4 * i] = a4.w + o[35 + 4 * i];
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {      // D's rows back from act (U kept its own in registers); unconditional, so that nothing of them is live above
      aReg[r] = liveOf(r) ? reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col = 8 * c + 2 * qE;
      *reinterpret_cast<float2*>(sO0 + rAE * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
      *reinterpret_cast<float2*>(sO0 + rBE * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
    }
  }
  __syncthreads();
    if (!p.out) {
      float4 tg3[(S5 && !COND16) ? 3 : 1]; uint2 tg3_16[(S5 && COND16) ? 3 : 1]; float pm3[S5 ? 3 : 1];
      if constexpr (S5) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const int pr = pos0 + d;
          if ((!G306B || d < 2 || s0 >= 3) && pr < p.q1) {
            if constexpr (COND16) tg3_16[d] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
            else tg3[d] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm3[d] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            if constexpr (COND16) tg3_16[d] = make_uint2(0u, 0u);
            else tg3[d] = make_float4(0.f, 0.f, 0.f, 0.f);
            pm3[d] = 1.f;
          }
        }
      }
      auto epiStep = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          float4 xv = aReg[r];
          float4 tgv; float pmv = 1.f;
          if constexpr (S5) {
            tgv = COND16 ? u2f4h(selF(tg3_16, rTag)) : selF(tg3, rTag); pmv = selF(pm3, rTag);
          } else {
            const unsigned u = (unsigned)row - __umulhi((unsigned)row, p.invQ) * (unsigned)p.q1;
            const int pr = (row < p.q1) ? row : (int)(u >= (unsigned)p.q1 ? u - (unsigned)p.q1 : u);
            tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            if (p.postMask) pmv = __ldg(p.postMask + pr);
          }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (o0.x) * tgv.x; xv.y += (o0.y) * tgv.y;
            xv.z += (o0.z) * tgv.z; xv.w += (o0.w) * tgv.w;
          }
          if (p.postMask) { xv.x *= pmv; xv.y *= pmv; xv.z *= pmv; xv.w *= pmv; }
          if constexpr (ACT16_OUT) {
            reinterpret_cast<uint2*>(p.actOut16 + (size_t)row * 128)[lane] = f4u2bf(xv);
          } else if (p.act) {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      };
      epiStep(std::integral_constant<int, 0>{}); epiStep(std::integral_constant<int, 1>{});
      epiStep(std::integral_constant<int, 2>{}); epiStep(std::integral_constant<int, 3>{});
      epiStep(std::integral_constant<int, 4>{}); epiStep(std::integral_constant<int, 5>{});
      epiStep(std::integral_constant<int, 6>{}); epiStep(std::integral_constant<int, 7>{});
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = cwarp * 8 + r;
        if (liveOf(r)) {
          const int row = rowOf(r);
          const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
          const __half2 q0 = __floats2half2_rn(o0.x, o0.y), q1 = __floats2half2_rn(o0.z, o0.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#include "atomffn90t.cuh"

inline bool atomCond16On() {
  static const bool on = !(getenv("AF3_ATOM_COND_F16") && !atoi(getenv("AF3_ATOM_COND_F16")));
  return on;
}
inline bool atomAct16On() {
  static const bool on = !(getenv("AF3_ATOM_ACT_BF16") && !atoi(getenv("AF3_ATOM_ACT_BF16")));
  return on;
}
inline bool atomG306bOn() {
  static const bool on = !(getenv("AF3_ATOM_G306B") && !atoi(getenv("AF3_ATOM_G306B")));
  return on;
}
// (fable #903, 12-24: atomsAsN dates from 12-19 and prices the 64-row kernels of that day, each on its own, one block an SM.
//  Since then the 64-row kernels of a five-sample atom stack run as ONE chain under --approx (canAtom64S5Chain: bf16 state,
//  fused Ffn + Qkv, single track, two blocks an SM), and a single kernel on 80-atom tiles is enough to break it. No benchmark
//  length fires atomsAsN on 132 SMs (their rows sit just outside all of its intervals), so it was never priced again.
//  Measured on 132 SMs, the chain against the 80-atom kernels, diffusion time, no-MSA inputs inside the intervals, by the
//  number of waves of 80-atom tiles:
//    f16 chain (16-bit level 2 / --approx, 8-bit --approx): one wave +0.8..+1.2 pct (the 80-atom kernels win), two waves a
//      tie (-0.4..+0.4 by mode), three -0.7..-2.0, five -1.4..-1.7, six -1.6;
//    8-bit level 2, chain with the e4m3 Qkv and the f16 Ffn (see atomFfnKeepsF16): one wave +0.7, two -1.4, three -2.8;
//    no chain (plain modes): +2.2..+2.7 at one and two waves, level at three: atomsAsN is right there.
//  So: where the chain can run, the 80-atom kernels stay up to TWO waves if the chain would run f16 forms (a tie keeps the
//  route and the bytes it has) and up to ONE wave at 8-bit level 2. Everywhere else atomsAsN as before: plain modes, shapes
//  that are not five full samples, q1 not a multiple of 8, the chain's switches off. atomChainShape repeats the conditions
//  of the chain that can be asked here (its callers in atom.cuh / diffusion.cuh add ATOM_HALF, the model's block layout and
//  "not a part": a stack that fails only those gets 64-row kernels without the chain inside the intervals).
//  One function for the five places that have to agree: three in the Qkv dispatch, the Ffn dispatch, canAtom64S5Chain.
//  AF3_ATOM_TRULE=0: atomsAsN everywhere, the rule before #903; =1: this rule on any card. Default: on with 132 SMs only -
//  all of the above was measured there; on other SM counts the intervals move (on 114 / 120 SMs onto benchmark lengths) and
//  nobody has timed either rule, so atomsAsN stays until someone does.)
inline bool atomChainShape(size_t A, size_t q1) {
  static const bool on = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT"))) && !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")))
                      && !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
  return on && atomAct16On() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && q1 != 0 && (q1 % 8) == 0 && A == 5 * q1;
}
inline int atomRuleSms() {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  return sms;
}
inline bool atomRuleOn() {
  static const bool on = getenv("AF3_ATOM_TRULE") ? atoi(getenv("AF3_ATOM_TRULE")) != 0 : atomRuleSms() == 132;
  return on;
}
inline bool atomsAsNRule(size_t A, size_t q1) {
  if (!atomsAsN(A)) return false;
  if (!atomRuleOn() || !atomChainShape(A, q1)) return true;
  static const bool fp8 = fp8TriHopper();
  const bool e8Forms = fp8 && lfmath::allowApprox2();        // (the level is a job's, not the process's: asked at every call)
  return (A + 79) / 80 <= (e8Forms ? 1u : 2u) * (size_t)atomRuleSms();
}
// (#903: rows inside atomsAsN's intervals have never run the e4m3 atom Ffn - the 80-atom kernel has no such form. Where the
//  rule above now sends them to the 64-row chain they keep the f16 Ffn: Claude's paired screen (17 ligand jobs, 12-24) found
//  the e4m3 Ffn there widens the backbone bond scatter from .006 to .017 A, as #869 describes for every other length, and
//  whether that form stays the default is the owner's open question. Costs about 1 pct of diffusion of the 3.9 the chain
//  gains at three waves. AF3_ATOM_FFN_E8=2: the e4m3 Ffn there too.)
inline bool atomFfnKeepsF16(size_t A) {
  static const bool force8 = getenv("AF3_ATOM_FFN_E8") && atoi(getenv("AF3_ATOM_FFN_E8")) == 2;
  return !force8 && atomRuleOn() && atomsAsN(A);
}

inline bool useQkvLn(int C, int Wd, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AQKV90") && !atoi(getenv("AF3_AQKV90")));
  return on && C == 128 && Wd == 128 && A >= 64;
}

// (fable #538) Ffn(b) + Qkv(b + 1) in one kernel. The block loop arms the next block's Qkv before it runs block b; runLn fuses
// it when it launches the fold-path form and the Qkv's own dispatch would take the matching kernel (one wave of tiles:
// atomFfnQkv90LnK; two blocks an SM: atomFfnQkv90Ln2K, f16 or e4m3); the next block's runQkvLn then finds it done and
// launches nothing. Byte-identical to the two kernels in every mode. Only a weight the unfused Qkv has packed before is
// fused (a fold's first pass through each block runs unfused).
// AF3_ATOM_FQ=0: never.
struct FuseQRec {
  const half* wq = nullptr; const uint4 *qScSh16 = nullptr, *kScSh16 = nullptr;
  half *qg = nullptr, *kv = nullptr; const __nv_bfloat16* act16 = nullptr;
  int A = 0, q1 = 0, route = 0; float eps = 0.f;
  bool out8 = false;
};
struct FuseQ {
  bool armed = false, done = false; int age = 0;
  FuseQRec a, f;                    // a: the Qkv armed for the block now running; f: the one a launched Ffn has fused
  bool reqOut8 = false, nextOut8 = false, lastOut8 = false;
  const float *reqQBias = nullptr, *nextQBias = nullptr;
  unsigned *reqOvf = nullptr, *nextOvf = nullptr;
  float reqQScale = 0.f, nextQScale = 0.f;
};
inline LF_TLS FuseQ FUSEQ;
inline LF_TLS std::map<const half*, half*>* QKV_PACKED = nullptr;
inline LF_TLS std::map<const half*, uint8_t*>* QKV_PACKED8 = nullptr;
inline void fuseArm(const half* wq, const uint4* qScSh16, const uint4* kScSh16, half* qg, half* kv, const __nv_bfloat16* act16) {
  static const bool on = !(getenv("AF3_ATOM_FQ") && !atoi(getenv("AF3_ATOM_FQ")));
  FUSEQ.armed = on && wq && qScSh16 && kScSh16 && qg && kv && act16;
  FUSEQ.a.wq = wq; FUSEQ.a.qScSh16 = qScSh16; FUSEQ.a.kScSh16 = kScSh16; FUSEQ.a.qg = qg; FUSEQ.a.kv = kv; FUSEQ.a.act16 = act16;
}
// The kernel the next Qkv's own dispatch takes for a call with both conditioning tables and the bf16 state (runQkvLn's rules,
// in its order; runQkvLn checks this function against its own choice at every launch of such a call):
// 0: none of the three below, 1: atomQkv90LnK one wave, 2: atomQkv90Ln2K f16, 3: atomQkv90Ln2K e4m3.
inline int fuseQkvRoute(int A, int q1, const half* qg, const half* kv) {
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  static const int sms = [] { int dv, n; CK(cudaGetDevice(&dv)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dv)); return n; }();
  static const bool e8QEnv = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) return 0;
  if (!atom64Opt || !s5Env64 || q1 <= 0 || (q1 % 8) != 0 || A != 5 * q1 || ((uintptr_t)qg & 15) || ((uintptr_t)kv & 15)) return 0;
  if (twoQ && (twoQ == 2 || (unsigned)((A + 63) / 64) > (unsigned)sms)) return (e8QEnv && lfmath::allowApprox2()) ? 3 : 2;
  return 1;
}
[[noreturn]] inline void fuseMismatch() {
  fprintf(stderr, "atom Ffn + Qkv fusion: the next Qkv is not the one that was fused\n"); lfExit(1); abort();
}
inline void fuseAfterBlock() {
  FUSEQ.armed = false;
  FUSEQ.nextOut8 = false;
  if (FUSEQ.done && ++FUSEQ.age > 1) { fprintf(stderr, "atom Ffn + Qkv fusion: the fused Qkv was never claimed\n"); lfExit(1); }
}

// #545b / #545c (fable 12-21): the start kernel deferred into block 0's Qkv. The encoder / decoder hand their start launch
// to startArm instead of making it; block 0's runQkvLn runs atomQkvSt90LnK when its own dispatch would take the one-wave
// pre-normed atomQkv90LnK on exactly these rows, and on every other route launches the deferred start kernel first
// (startFlush), so nothing changes there. startAfterBlock stops the run if a deferred start was never made.
// AF3_ATOM_ST=0: never deferred.
struct StartRec {
  bool pending = false; int src = 0;
  const float *stQ = nullptr, *stX = nullptr, *gmask = nullptr, *qMask = nullptr, *Wp = nullptr; const int* idx = nullptr;
  const half* stSkip16 = nullptr;
  size_t n = 0; int dense = 0;
  float* act = nullptr; const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr;
  const half *xq = nullptr, *xk = nullptr; int A = 0, q1 = 0;
  std::function<void()> plain;
};
inline LF_TLS StartRec STARTQ;
// (runQkvLn's rules for a pre-normed call, in its order: 1 = the one-wave atomQkv90LnK, 2 = atomQkv90Ln2K, 0 = anything else)
inline int startRoute(int A, int q1, const half* qg, const half* kv) {
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
  static const int sms = [] { int dv, n; CK(cudaGetDevice(&dv)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dv)); return n; }();
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) return 0;
  if (!atom64Opt || !pdl64 || q1 <= 0 || (q1 % 8) != 0 || A != 5 * q1 || ((uintptr_t)qg & 15) || ((uintptr_t)kv & 15)) return 0;
  if (twoQ && (twoQ == 2 || (unsigned)((A + 63) / 64) > (unsigned)sms)) return 2;
  return 1;
}
inline bool startOn() {
  static const bool on = hopperKernels() && !(getenv("AF3_ATOM_ST") && !atoi(getenv("AF3_ATOM_ST")));
  return on;
}
inline bool atomSt16On() {
  static const bool on = !(getenv("AF3_ATOM_ST16") && !atoi(getenv("AF3_ATOM_ST16")));
  return on && lfmath::allowApprox2();
}
inline bool startArm(int src, const float* stQ, const float* stX, const int* idx, const float* gmask, const float* Wp, const float* qMask,
                     size_t n, int dense, float* act, const float* s1, const float* h1, const float* s2, const float* h2,
                     const half* xq, const half* xk, int A, int q1, const half* qg, const half* kv, std::function<void()> plain,
                     const half* stSkip16 = nullptr) {
  if (STARTQ.pending) { fprintf(stderr, "atom start fusion: a deferred start kernel was never launched\n"); lfExit(1); }
  if (!startOn() || (!stQ && !(src == 1 && stSkip16)) || !stX || !idx || !gmask || !qMask || !act || !s1 || !h1 || !s2 || !h2 || !xq || !xk ||
      (src == 0 && !Wp) || (src == 1 && dense <= 0) || startRoute(A, q1, qg, kv) == 0) return false;
  StartRec& r = STARTQ;
  r.pending = true; r.src = src; r.stQ = stQ; r.stSkip16 = stSkip16; r.stX = stX; r.idx = idx; r.gmask = gmask; r.Wp = Wp; r.qMask = qMask; r.n = n; r.dense = dense;
  r.act = act; r.s1 = s1; r.h1 = h1; r.s2 = s2; r.h2 = h2; r.xq = xq; r.xk = xk; r.A = A; r.q1 = q1; r.plain = std::move(plain);
  return true;
}
inline void startFlush() {
  if (!STARTQ.pending) return;
  STARTQ.pending = false;
  STARTQ.plain();
}
inline void startAfterBlock() {
  if (STARTQ.pending) { fprintf(stderr, "atom start fusion: block 0 ran without its start kernel\n"); lfExit(1); }
}

inline void runQkvLn(float* act, const half* prevY, const float* prevGate, const float* prevMask,
                     const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                     const half* xqIn, const half* xkIn, half* qg, half* kv,
                     const half* wq, const half* wg, const half* wk, const half* wv,
                     int A, int q1, float eps, bool preNormed,
                     const uint4* qScSh16 = nullptr, const uint4* kScSh16 = nullptr,
                     const __nv_bfloat16* act16 = nullptr,
                     __nv_bfloat16* stActOut16 = nullptr, bool* didStAct16 = nullptr) {
  if (didStAct16) *didStAct16 = false;
  static std::map<const half*, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  QKV_PACKED = &packed;
  static std::map<const half*, uint8_t*> packed8;
  static const bool hook8 = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
  (void)hook8;
  QKV_PACKED8 = &packed8;
  // (fable #538: the Ffn in front has run this Qkv on its own tiles: nothing is launched here. The record and the route are
  //  checked again - a call the fused kernel does not stand for stops the run)
  if (FUSEQ.done) {
    FUSEQ.done = false;
    const FuseQRec& f = FUSEQ.f;
    if (f.wq == wq && f.qg == qg && f.kv == kv && f.qScSh16 == qScSh16 && f.kScSh16 == kScSh16 && f.act16 == act16 &&
        f.A == A && f.q1 == q1 && f.eps == eps && !prevY && !preNormed && f.route == fuseQkvRoute(A, q1, qg, kv)) {
      FUSEQ.lastOut8 = f.out8;
      FUSEQ.reqOut8 = false;
      return;
    }
    fuseMismatch();
  }
  FUSEQ.lastOut8 = false;
  half*& pw = packed[wq];
  const bool fresh = !pw;   // (packed just now: launched the ordinary way, the weight TMA must not run ahead of the pack)
  if (!pw) {
    pw = wpool<half>((size_t)4 * 128 * 128);
    packAtomQkv4WK<<<(unsigned)(((size_t)4 * 128 * 128 + 255) / 256), 256, 0, STREAM>>>(wq, wg, wk, wv, pw);
  }
  // (fable #545: block 0's start kernel rides this launch when it is the one-wave pre-normed kernel on the start's own rows)
  const bool stGo = STARTQ.pending && preNormed && !prevY && act == STARTQ.act && xqIn == STARTQ.xq && xkIn == STARTQ.xk &&
                    qScale == STARTQ.s1 && qShift == STARTQ.h1 && kScale == STARTQ.s2 && kShift == STARTQ.h2 &&
                    A == STARTQ.A && q1 == STARTQ.q1 && startRoute(A, q1, qg, kv) != 0;
  if (!stGo) startFlush();
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomQkv90LnK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute(atomQkv90LnK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, true, true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, true, true, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, true, true, false, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute((atomQkv90LnK<false, true, true, true, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    attr = true;
  }
  QkvLnParams p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw, {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.act = act; p.prevY = prevY; p.prevGate = prevGate; p.prevMask = prevMask;
  p.qScale = qScale; p.qShift = qShift; p.kScale = kScale; p.kShift = kShift;
  p.qScSh16 = qScSh16; p.kScSh16 = kScSh16; p.act16 = act16;
  p.xqIn = xqIn; p.xkIn = xkIn; p.qg = qg; p.kv = kv; p.A = A; p.q1 = q1; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps;
  p.lnI = atomLnInterleaved() ? 1 : 0;
  // the atoms-as-N kernel by the same rule (AF3_AQKVT=0: never, =2: always)
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const bool qkvPre = !(getenv("AF3_ATOM_QKVPRE") && !atoi(getenv("AF3_ATOM_QKVPRE")));
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  if (tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) {
    static bool attrT = false;
    if (!attrT) {
      CK(cudaFuncSetAttribute(atomQkv90LnTK<false, 80, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<true, 80, false, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<false, 80, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<true, 80, true, false>,   cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<false, 80, true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<true, 80, true, true>,    cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      CK(cudaFuncSetAttribute(atomQkv90LnTK<false, 80, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM));
      attrT = true;
    }
    const unsigned gridT = (unsigned)((A + 79) / 80);
    static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    const bool useFull = fullEnv && qkvPre && ((A % 80) == 0) && (q1 >= 5) && (((uintptr_t)qg & 15) == 0) && (((uintptr_t)kv & 15) == 0);
    // (S5: five samples of 16 x grid atoms - a block takes 16 positions in all five; atomffn90t.cuh. AF3_ATOM_S5=0: off)
    static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    const bool useS5 = s5Env && useFull && !preNormed && q1 > 0 && A == 5 * q1 && (q1 % 16) == 0;
    auto k = useS5   ? atomQkv90LnTK<false, 80, true, true, true>
           : useFull ? (preNormed ? atomQkv90LnTK<true, 80, true, true>  : atomQkv90LnTK<false, 80, true, true>)
           : qkvPre  ? (preNormed ? atomQkv90LnTK<true, 80, true, false> : atomQkv90LnTK<false, 80, true, false>)
                     : (preNormed ? atomQkv90LnTK<true, 80, false, false> : atomQkv90LnTK<false, 80, false, false>);
    if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM, p);
    else k<<<gridT, 512, Q4LNT_SMEM, STREAM>>>(p);
    return;
  }
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  const unsigned grid64 = (unsigned)((A + 63) / 64);
  if (atom64Opt && (((uintptr_t)qg & 15) == 0) && (((uintptr_t)kv & 15) == 0)) {
    const bool useS5 = s5Env64 && !preNormed && q1 > 0 && A == 5 * q1 && (q1 % 8) == 0;
    const bool useCond16 = useS5 && !prevY && qScSh16 != nullptr && kScSh16 != nullptr;
    const bool useAct16  = useS5 && !prevY && act16 != nullptr;
    const bool useG306b  = useS5 && (atomG306bOn() || useCond16 || useAct16);
    auto k = preNormed ? atomQkv90LnK<true, true, false>
           : !useS5    ? atomQkv90LnK<false, true, false>
           : !useG306b ? atomQkv90LnK<false, true, true>
           : (useCond16 ? (useAct16 ? atomQkv90LnK<false, true, true, true, true, true>
                                    : atomQkv90LnK<false, true, true, true, true, false>)
                        : (useAct16 ? atomQkv90LnK<false, true, true, true, false, true>
                                    : atomQkv90LnK<false, true, true, true, false, false>));
    // (fable 12-19: atomQkv90Ln2K, two blocks an SM, when the tiles are more than one wave. AF3_ATOM_2XQ=0: never, 2: always)
    static const int twoQ = getenv("AF3_ATOM_2XQ") ? atoi(getenv("AF3_ATOM_2XQ")) : 1;
    static const int smsQ = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
    if (twoQ && (twoQ == 2 || grid64 > (unsigned)smsQ) && (preNormed || (useS5 && useG306b))) {
      static bool attr2 = false;
      if (!attr2) {
        auto setA = [](auto kf) {
          CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Q2Lay::SMEM));
          CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        };
        setA(atomQkv90Ln2K<true,  false, false>);
        setA(atomQkv90Ln2K<false, true,  true>);  setA(atomQkv90Ln2K<false, true,  false>);
        setA(atomQkv90Ln2K<false, false, true>);  setA(atomQkv90Ln2K<false, false, false>);
        setA(atomQkv90Ln2K<false, true,  true,  false, true>); setA(atomQkv90Ln2K<false, true,  false, false, true>);
        setA(atomQkv90Ln2K<false, false, true,  false, true>); setA(atomQkv90Ln2K<false, false, false, false, true>);
        attr2 = true;
      }
      // (fable 12-19, level 2 only, never under --no-fp8: the four products e4m3, AF3_ATOM_QKV_E8=0 keeps them f16. Worth 1-6 ms
      //  of diffusion at 400-1400 on GH200 (the kernel is bound by its 1 KiB a row of stores more than by its products).
      //  Claude's paired gate on a ligand job, 96 seeds, on minus off: ligand pLDDT -0.07 +- 0.13, CA +0.01 +- 0.05, every
      //  shift under 0.03 of the seed-to-seed spread, no redo)
      static const bool e8QEnv = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
      const bool e8Q = e8QEnv && lfmath::allowApprox2();    // (the level is a job's, not the process's: asked at every dispatch)
      if (e8Q && !preNormed) {
        uint8_t*& w8 = packed8[wq];
        const bool fresh8 = fresh || !w8;                // (the packer runs before this launch: no early start beside it)
        if (!w8) {
          w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
          tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
        }
        static bool attr8 = false;
        if (!attr8) {
          auto setA = [](auto kf) {
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Q2Lay::SMEM));
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          };
          setA(atomQkv90Ln2K<false, true,  true,  true, false>); setA(atomQkv90Ln2K<false, true,  false, true, false>);
          setA(atomQkv90Ln2K<false, false, true,  true, false>); setA(atomQkv90Ln2K<false, false, false, true, false>);
          setA(atomQkv90Ln2K<false, true,  true,  true, true>);  setA(atomQkv90Ln2K<false, true,  false, true, true>);
          setA(atomQkv90Ln2K<false, false, true,  true, true>);  setA(atomQkv90Ln2K<false, false, false, true, true>);
          attr8 = true;
        }
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        bool didOut8 = false;
        if (FUSEQ.reqOut8 && FUSEQ.reqQBias) {
          p.qBias8 = FUSEQ.reqQBias; p.pvOvf8 = FUSEQ.reqOvf; p.qPreScale8 = FUSEQ.reqQScale;
          FUSEQ.lastOut8 = true; didOut8 = true;
        }
        FUSEQ.reqOut8 = false;
        if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 3) fuseMismatch();
        auto k8 = didOut8
                ? (useCond16 ? (useAct16 ? atomQkv90Ln2K<false, true,  true,  true, true>  : atomQkv90Ln2K<false, true,  false, true, true>)
                             : (useAct16 ? atomQkv90Ln2K<false, false, true,  true, true>  : atomQkv90Ln2K<false, false, false, true, true>))
                : (useCond16 ? (useAct16 ? atomQkv90Ln2K<false, true,  true,  true, false> : atomQkv90Ln2K<false, true,  false, true, false>)
                             : (useAct16 ? atomQkv90Ln2K<false, false, true,  true, false> : atomQkv90Ln2K<false, false, false, true, false>));
        if (pdl64 && !fresh8) pdlLaunch(k8, dim3(grid64), dim3(Q2Lay::THREADS), (size_t)Q2Lay::SMEM, p);
        else k8<<<grid64, Q2Lay::THREADS, Q2Lay::SMEM, STREAM>>>(p);
        return;
      }
      if (stGo) {
        static bool attrS2 = false;
        if (!attrS2) {
          auto setA = [](auto kf) {
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Q2Lay::SMEM));
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          };
          setA(atomQkvSt90Ln2K<0, false, false, false, false>);
          setA(atomQkvSt90Ln2K<1, false, false, false, false>);
          setA(atomQkvSt90Ln2K<1, false, false, true,  false>);
          setA(atomQkvSt90Ln2K<0, true,  true,  false, false>);
          setA(atomQkvSt90Ln2K<0, true,  true,  false, false, true>);
          setA(atomQkvSt90Ln2K<0, true,  true,  false, true, false>);
          setA(atomQkvSt90Ln2K<0, true,  true,  false, true, true>);
          setA(atomQkvSt90Ln2K<1, true,  true,  false, false>);
          setA(atomQkvSt90Ln2K<1, true,  true,  false, false, true>);
          setA(atomQkvSt90Ln2K<1, true,  true,  true,  false>);
          setA(atomQkvSt90Ln2K<1, true,  true,  true,  false, true>);
          setA(atomQkvSt90Ln2K<1, true,  true,  false, true, false>);
          setA(atomQkvSt90Ln2K<1, true,  true,  false, true, true>);
          setA(atomQkvSt90Ln2K<1, true,  true,  true,  true, false>);
          setA(atomQkvSt90Ln2K<1, true,  true,  true,  true, true>);
          attrS2 = true;
        }
        if (!(pdl64 && preNormed) || startRoute(A, q1, qg, kv) != 2) { fprintf(stderr, "atom start fusion: route\n"); lfExit(1); }
        const StartRec r = STARTQ;
        STARTQ.pending = false;
        const bool useSt16 = atomSt16On() && qScSh16 != nullptr && kScSh16 != nullptr && stActOut16 != nullptr;
        const bool useStSkip16 = (r.src == 1) && (r.stSkip16 != nullptr);
        const bool useStE8 = e8Q && useSt16;
        QkvStParams ps{};
        static_cast<QkvLnParams&>(ps) = p;
        bool fresh8 = fresh, didStOut8 = false;
        if (useStE8) {
          uint8_t*& w8 = packed8[wq];
          fresh8 = fresh || !w8;
          if (!w8) {
            w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
            tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
          }
          ps.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          if (FUSEQ.reqOut8 && FUSEQ.reqQBias) {
            ps.qBias8 = FUSEQ.reqQBias; ps.pvOvf8 = FUSEQ.reqOvf; ps.qPreScale8 = FUSEQ.reqQScale;
            FUSEQ.lastOut8 = true; didStOut8 = true;
          }
        } else if (useSt16 && FUSEQ.reqOut8 && FUSEQ.reqQBias) {
          ps.qBias8 = FUSEQ.reqQBias; ps.pvOvf8 = FUSEQ.reqOvf; ps.qPreScale8 = FUSEQ.reqQScale;
          FUSEQ.lastOut8 = true; didStOut8 = true;
        }
        FUSEQ.reqOut8 = false;
        ps.stQ = r.stQ; ps.stSkip16 = r.stSkip16; ps.stActOut16 = useSt16 ? stActOut16 : nullptr;
        ps.stX = r.stX; ps.stIdx = r.idx; ps.stGmask = r.gmask; ps.stQMask = r.qMask; ps.stWp = r.Wp; ps.stN = r.n; ps.stDense = r.dense;
        if (useSt16 && didStAct16) *didStAct16 = true;
        auto ks = (r.src == 0)
                ? (useSt16 ? (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K<0, true, true, false, true, true>
                                                   : atomQkvSt90Ln2K<0, true, true, false, true, false>)
                                      : (didStOut8 ? atomQkvSt90Ln2K<0, true, true, false, false, true>
                                                   : atomQkvSt90Ln2K<0, true, true, false, false, false>))
                           : atomQkvSt90Ln2K<0, false, false, false, false>)
                : (useSt16 ? (useStSkip16 ? (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K<1, true, true, true, true, true>
                                                                  : atomQkvSt90Ln2K<1, true, true, true, true, false>)
                                                     : (didStOut8 ? atomQkvSt90Ln2K<1, true, true, true, false, true>
                                                                  : atomQkvSt90Ln2K<1, true, true, true, false, false>))
                                          : (useStE8 ? (didStOut8 ? atomQkvSt90Ln2K<1, true, true, false, true, true>
                                                                  : atomQkvSt90Ln2K<1, true, true, false, true, false>)
                                                     : (didStOut8 ? atomQkvSt90Ln2K<1, true, true, false, false, true>
                                                                  : atomQkvSt90Ln2K<1, true, true, false, false, false>)))
                           : (useStSkip16 ? atomQkvSt90Ln2K<1, false, false, true,  false>
                                          : atomQkvSt90Ln2K<1, false, false, false, false>));
        if (!fresh8) pdlLaunch(ks, dim3(grid64), dim3(Q2Lay::THREADS), (size_t)Q2Lay::SMEM, ps);
        else         ks<<<grid64, Q2Lay::THREADS, Q2Lay::SMEM, STREAM>>>(ps);
        return;
      }
      bool didOut8_16 = false;
      if (!preNormed && FUSEQ.reqOut8 && FUSEQ.reqQBias) {
        p.qBias8 = FUSEQ.reqQBias; p.pvOvf8 = FUSEQ.reqOvf; p.qPreScale8 = FUSEQ.reqQScale;
        FUSEQ.lastOut8 = true; didOut8_16 = true;
      }
      FUSEQ.reqOut8 = false;
      auto k2 = preNormed ? atomQkv90Ln2K<true, false, false>
              : didOut8_16
                ? (useCond16 ? (useAct16 ? atomQkv90Ln2K<false, true,  true,  false, true> : atomQkv90Ln2K<false, true,  false, false, true>)
                             : (useAct16 ? atomQkv90Ln2K<false, false, true,  false, true> : atomQkv90Ln2K<false, false, false, false, true>))
                : (useCond16 ? (useAct16 ? atomQkv90Ln2K<false, true,  true> : atomQkv90Ln2K<false, true,  false>)
                             : (useAct16 ? atomQkv90Ln2K<false, false, true> : atomQkv90Ln2K<false, false, false>));
      if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 2) fuseMismatch();
      if (pdl64 && !fresh) pdlLaunch(k2, dim3(grid64), dim3(Q2Lay::THREADS), (size_t)Q2Lay::SMEM, p);
      else k2<<<grid64, Q2Lay::THREADS, Q2Lay::SMEM, STREAM>>>(p);
      return;
    }
    if (stGo) {
      static bool attrS = false;
      if (!attrS) {
        auto setA = [](auto kf) {
          CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
        };
        setA(atomQkvSt90LnK<0, false, false, false, false>);
        setA(atomQkvSt90LnK<1, false, false, false, false>);
        setA(atomQkvSt90LnK<1, false, false, true,  false>);
        setA(atomQkvSt90LnK<0, true,  true,  false, false>);
        setA(atomQkvSt90LnK<0, true,  true,  false, true>);
        setA(atomQkvSt90LnK<1, true,  true,  false, false>);
        setA(atomQkvSt90LnK<1, true,  true,  true,  false>);
        setA(atomQkvSt90LnK<1, true,  true,  false, true>);
        setA(atomQkvSt90LnK<1, true,  true,  true,  true>);
        attrS = true;
      }
      if (!(pdl64 && preNormed) || startRoute(A, q1, qg, kv) != 1) { fprintf(stderr, "atom start fusion: route\n"); lfExit(1); }
      const StartRec r = STARTQ;
      STARTQ.pending = false;
      static const bool e8QEnv1 = fp8TriHopper() && !(getenv("AF3_ATOM_QKV_E8") && !atoi(getenv("AF3_ATOM_QKV_E8")));
      const bool useSt16 = atomSt16On() && qScSh16 != nullptr && kScSh16 != nullptr && stActOut16 != nullptr;
      const bool useStSkip16 = (r.src == 1) && (r.stSkip16 != nullptr);
      const bool useStE8 = e8QEnv1 && lfmath::allowApprox2() && useSt16;
      QkvStParams ps{};
      static_cast<QkvLnParams&>(ps) = p;
      bool fresh8 = fresh;
      if (useStE8) {
        uint8_t*& w8 = packed8[wq];
        fresh8 = fresh || !w8;
        if (!w8) {
          w8 = wpool<uint8_t>((size_t)4 * 128 * 128);
          tri90::transW1e4K<<<(unsigned)(4 * 16384 / 256), 256, 0, STREAM>>>(pw, w8, 1.f, (size_t)4 * 16384);
        }
        ps.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      ps.stQ = r.stQ; ps.stSkip16 = r.stSkip16; ps.stActOut16 = useSt16 ? stActOut16 : nullptr;
      ps.stX = r.stX; ps.stIdx = r.idx; ps.stGmask = r.gmask; ps.stQMask = r.qMask; ps.stWp = r.Wp; ps.stN = r.n; ps.stDense = r.dense;
      if (useSt16 && didStAct16) *didStAct16 = true;
      auto ks = (r.src == 0)
              ? (useSt16 ? (useStE8 ? atomQkvSt90LnK<0, true, true, false, true>
                                    : atomQkvSt90LnK<0, true, true, false, false>)
                         : atomQkvSt90LnK<0, false, false, false, false>)
              : (useSt16 ? (useStSkip16 ? (useStE8 ? atomQkvSt90LnK<1, true, true, true,  true>
                                                   : atomQkvSt90LnK<1, true, true, true,  false>)
                                        : (useStE8 ? atomQkvSt90LnK<1, true, true, false, true>
                                                   : atomQkvSt90LnK<1, true, true, false, false>))
                         : (useStSkip16 ? atomQkvSt90LnK<1, false, false, true,  false>
                                        : atomQkvSt90LnK<1, false, false, false, false>));
      if (!fresh8) pdlLaunch(ks, dim3(grid64), dim3(512), (size_t)Q4LN_SMEM, ps);
      else         ks<<<grid64, 512, Q4LN_SMEM, STREAM>>>(ps);
      return;
    }
    if (useCond16 && useAct16 && fuseQkvRoute(A, q1, qg, kv) != 1) fuseMismatch();
    if (pdl64 && !fresh) pdlLaunch(k, dim3(grid64), dim3(512), (size_t)Q4LN_SMEM, p);
    else k<<<grid64, 512, Q4LN_SMEM, STREAM>>>(p);
    return;
  }
  if (preNormed) atomQkv90LnK<true><<<grid64, 512, Q4LN_SMEM, STREAM>>>(p);
  else           atomQkv90LnK<false><<<grid64, 512, Q4LN_SMEM, STREAM>>>(p);
}

inline bool atomFfnLate1AOn() {
  static const bool on = !(getenv("AF3_ATOM_FFN_LATE1A") && !atoi(getenv("AF3_ATOM_FFN_LATE1A")));
  return on;
}
inline bool useLn(int C, int H, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AFFN90") && !atoi(getenv("AF3_AFFN90")));
  return on && C == 128 && H >= 64 && (H & 63) == 0 && A >= 64;
}

inline bool canAtom64S5Chain(size_t A, size_t q1, const void* qg = nullptr, const void* kv = nullptr) {
  static const int qkvTOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const int ffnTOn = getenv("AF3_AFFNT") ? atoi(getenv("AF3_AFFNT")) : 1;
  static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
  static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
  static const bool foldOn = !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
  if (!useQkvLn(128, 128, A) || !useLn(128, 256, A)) return false;
  if (!atom64Opt || !s5Env64 || !foldOn) return false;
  if (q1 == 0 || (q1 % 8) != 0 || A != 5 * q1) return false;   // (the S5 kernels test one row of 8 for all: idx0 < A)
  const bool tAsN = atomsAsNRule(A, q1);
  if ((qkvTOn && (qkvTOn == 2 || tAsN)) || (ffnTOn && (ffnTOn == 2 || tAsN))) return false;
  if (qg && (((uintptr_t)qg & 15) != 0)) return false;
  if (kv && (((uintptr_t)kv & 15) != 0)) return false;
  return true;
}

// W1 [128][3 H] = [a | b | u] (the row stride 3 H) -> the gate / value tiles as packAtomFfnWUpK lays them, and u [nChunks][64 n][128 k]
__global__ void packAtomFfnWUp3K(const half* __restrict__ w, half* __restrict__ outUp, half* __restrict__ outU, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  outUp[t] = w[(size_t)k * (3 * H) + col];
  if (n < 64) outU[((size_t)ch * 64 + n) * 128 + k] = w[(size_t)k * (3 * H) + 2 * H + ch * 64 + n];
}

inline void runLn(float* act, const half* y, const float* gate, const float* scale, const float* shift, half* out,
                  const half* wtr2, const half* wup, const half* wdn,
                  const float* tg, const float* postMask,
                  int A, int q1, int H, float eps, bool up = false, bool roundOut = false, half* act16Out = nullptr,
                  const uint4* scSh16 = nullptr, const half* gate16 = nullptr, const half* tg16 = nullptr,
                  const __nv_bfloat16* actIn16 = nullptr, __nv_bfloat16* actOut16 = nullptr,
                  bool* didActOut16 = nullptr, bool skipAct32 = false, bool* didSkipAct32 = nullptr) {
  if (didActOut16) *didActOut16 = false;
  if (didSkipAct32) *didSkipAct32 = false;
  struct Packed { half *up = nullptr, *dn = nullptr, *u = nullptr; bool hasTr2 = false;
                  uint8_t *up8 = nullptr, *dn8 = nullptr; float* sc8 = nullptr; };      // (atomFfn90Ln2K<E8>'s, made at its first call)
  static std::map<const half*, Packed> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  const bool hasTr2 = wtr2 != nullptr;
  auto& pk = packed[wup];
  const bool fresh = !pk.up;
  if (!pk.up) {
    pk.hasTr2 = hasTr2;
    pk.up = wpool<half>((size_t)(2 * H + (hasTr2 ? 128 : 0)) * 128);
    pk.dn = wpool<half>((size_t)H * 128);
    if (up) {
      pk.u = wpool<half>((size_t)H * 128);
      if (hasTr2) packAtomFfnWAttUp3K<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, pk.u, H);
      else        packAtomFfnWUp3K<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, pk.u, H);
    } else {
      if (hasTr2) packAtomFfnWAttUpK<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, H);
      else        packAtomFfnWUpK<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, H);
    }
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.dn, H);
  }
  constexpr int SM0_0 = SX_B + 4 * STG_B + 256, SM0_1 = SM0_0 + SX_B;
  constexpr int SM1_0 = SX_B + 3 * (STG_B + 16384) + 256, SM1_1 = SM1_0 + SX_B;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomFfn90LnK<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute(atomFfn90LnK<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute(atomFfn90LnK<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute(atomFfn90LnK<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, false, false, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, true,  false, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, true,  true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true, true, true, true, true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    attr = true;
  }
  LnParams p{};
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.dn, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_u = up ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.u, {128, 64, (uint64_t)nChunks}, {256, 16384}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B) : p.tm_dn;
  p.act = act; p.y = y; p.gate = gate; p.scale = scale; p.shift = shift;
  p.scSh16 = scSh16; p.gate16 = gate16; p.tg16 = tg16; p.actIn16 = actIn16; p.actOut16 = actOut16;
  p.out = out; p.tg = tg; p.postMask = postMask;
  p.A = A; p.q1 = q1; p.nChunks = nChunks; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps; p.roundOut = roundOut; p.act16Out = act16Out;
  p.lnI = (atomLnInterleaved() ? 1 : 0) | (atomPf1On() ? 2 : 0);
  // the atoms-as-N kernel when 80-atom tiles take fewer rows a busiest SM (atomsAsN; AF3_AFFNT=0: never, =2: always)
  static const int tOn = getenv("AF3_AFFNT") ? atoi(getenv("AF3_AFFNT")) : 1;
  static const bool sactOn = !(getenv("AF3_ATOM_SACT") && !atoi(getenv("AF3_ATOM_SACT")));
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  static const bool regActEnv = !(getenv("AF3_ATOM_REGACT") && !atoi(getenv("AF3_ATOM_REGACT")));
  if (!up && tOn && (tOn == 2 || atomsAsNRule((size_t)A, (size_t)(q1 > 0 ? q1 : 0)))) {
    using L0 = TLay<80, false, false>; using L1 = TLay<80, true, false>;
    using L0S = TLay<80, false, true>; using L1S = TLay<80, true, true>;
    using L0R = TLay<80, false, true, true>; using L1R = TLay<80, true, true, true>;
    static bool attrT = false;
    if (!attrT) {
      CK(cudaFuncSetAttribute(atomFfn90LnTK<false, 80, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<true, 80, false, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, L1::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<false, 80, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<true, 80, true, false>,   cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<false, 80, true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<true, 80, true, true>,    cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<false, 80, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
      CK(cudaFuncSetAttribute(atomFfn90LnTK<true, 80, true, true, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
      CK(cudaFuncSetAttribute((atomFfn90LnTK<false, 80, true, true, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
      CK(cudaFuncSetAttribute((atomFfn90LnTK<true, 80, true, true, true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
      attrT = true;
    }
    const unsigned gridT = (unsigned)((A + 79) / 80);
    static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    const bool useFull = fullEnv && sactOn && ((A % 80) == 0) && (q1 >= 10);
    const bool useRegAct = useFull && regActEnv;
    // (S5: five samples of 16 x grid atoms - a block takes 16 positions in all five; atomffn90t.cuh. AF3_ATOM_S5=0: off)
    static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    const bool useS5 = s5Env && useRegAct && q1 > 0 && A == 5 * q1 && (q1 % 16) == 0;
    auto k = useS5     ? (hasTr2 ? atomFfn90LnTK<true, 80, true, true, true, true> : atomFfn90LnTK<false, 80, true, true, true, true>)
           : useRegAct ? (hasTr2 ? atomFfn90LnTK<true, 80, true, true, true>  : atomFfn90LnTK<false, 80, true, true, true>)
           : useFull   ? (hasTr2 ? atomFfn90LnTK<true, 80, true, true>        : atomFfn90LnTK<false, 80, true, true>)
           : sactOn    ? (hasTr2 ? atomFfn90LnTK<true, 80, true, false>       : atomFfn90LnTK<false, 80, true, false>)
                       : (hasTr2 ? atomFfn90LnTK<true, 80, false, false>      : atomFfn90LnTK<false, 80, false, false>);
    const size_t sm = useRegAct ? (hasTr2 ? L1R::SMEM : L0R::SMEM)
                    : sactOn    ? (hasTr2 ? L1S::SMEM : L0S::SMEM)
                                : (hasTr2 ? L1::SMEM  : L0::SMEM);
    if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(384), sm, p);
    else k<<<gridT, 384, sm, STREAM>>>(p);
    return;
  }
  const unsigned grid = (unsigned)((A + 63) / 64);
  if (up) {
    if (hasTr2) atomFfn90LnK<true, true><<<grid, 384, SM1_1, STREAM>>>(p);
    else        atomFfn90LnK<true, false><<<grid, 384, SM1_0, STREAM>>>(p);
  } else {
    static const bool atom64Opt = !(getenv("AF3_ATOM64_OPT") && !atoi(getenv("AF3_ATOM64_OPT")));
    static const bool pdl64 = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
    static const bool s5Env64 = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
    if (atom64Opt) {
      const bool useS5 = s5Env64 && q1 > 0 && A == 5 * q1 && (q1 % 8) == 0;
      const bool useCond16 = useS5 && hasTr2 && !out && scSh16 != nullptr && gate16 != nullptr && tg16 != nullptr;
      const bool useAct16In  = useS5 && hasTr2 && !out && actIn16 != nullptr;
      const bool useAct16Out = useS5 && hasTr2 && !out && actOut16 != nullptr;
      const bool useG306b = useS5 && hasTr2 && (atomG306bOn() || useCond16 || useAct16In || useAct16Out);
      if (useAct16Out && didActOut16) *didActOut16 = true;
      if (skipAct32 && useG306b && useCond16 && useAct16In && !useAct16Out && !out && act16Out != nullptr) {
        p.act = nullptr;
        if (didSkipAct32) *didSkipAct32 = true;
      }
      auto k = useG306b ? (useCond16
                   ? (useAct16In ? (useAct16Out ? atomFfn90LnK<false, true, true, true, true, true,  true,  true>
                                                : atomFfn90LnK<false, true, true, true, true, true,  true,  false>)
                                 : (useAct16Out ? atomFfn90LnK<false, true, true, true, true, true,  false, true>
                                                : atomFfn90LnK<false, true, true, true, true, true,  false, false>))
                   : (useAct16In ? (useAct16Out ? atomFfn90LnK<false, true, true, true, true, false, true,  true>
                                                : atomFfn90LnK<false, true, true, true, true, false, true,  false>)
                                 : (useAct16Out ? atomFfn90LnK<false, true, true, true, true, false, false, true>
                                                : atomFfn90LnK<false, true, true, true, true, false, false, false>)))
               : useS5  ? (hasTr2 ? atomFfn90LnK<false, true, true, true>  : atomFfn90LnK<false, false, true, true>)
                        : (hasTr2 ? atomFfn90LnK<false, true, true, false> : atomFfn90LnK<false, false, true, false>);
      // (fable 12-19: atomFfn90Ln2K, two blocks an SM, when the tiles are more than one wave. AF3_ATOM_2X=0: never, 1: all 4 modes, 2: always, 3: bf16-input calls only, 4: --approx cond16 calls (default, keeps plain 8b/16b bit-exact))
      static const int twoX = getenv("AF3_ATOM_2X") ? atoi(getenv("AF3_ATOM_2X")) : 4;
      static const int sms2 = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
      if (useG306b && nChunks == 4 && twoX && (twoX == 2 || grid > (unsigned)sms2) && (twoX != 3 || useAct16In) && (twoX != 4 || useCond16)) {
        static bool attr2 = false;
        if (!attr2) {
          auto setA = [](auto kf) {
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Ln2Lay::SMEM));
            CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          };
          setA(atomFfn90Ln2K<true, true,  true,  true>);  setA(atomFfn90Ln2K<true, true,  true,  false>);
          setA(atomFfn90Ln2K<true, true,  false, true>);  setA(atomFfn90Ln2K<true, true,  false, false>);
          setA(atomFfn90Ln2K<true, false, true,  true>);  setA(atomFfn90Ln2K<true, false, true,  false>);
          setA(atomFfn90Ln2K<true, false, false, true>);  setA(atomFfn90Ln2K<true, false, false, false>);
          attr2 = true;
        }
        // (fable 12-19, level 2 only and never under --no-fp8: the up and down products e4m3. AF3_ATOM_FFN_E8=0: the f16 form; AF3_ATOM_FFN_HS: the
        //  scale of the hidden tile, a power of two)
        static const bool e8Env = fp8TriHopper() && !(getenv("AF3_ATOM_FFN_E8") && !atoi(getenv("AF3_ATOM_FFN_E8")));
        const bool e8On = e8Env && lfmath::allowApprox2() && !atomFfnKeepsF16((size_t)A) && !(atomFfnLate1AOn() && lfmath::DIFF_LATE_1A);  // (the level is a job's, not the process's: asked at every dispatch)
        if (e8On && useCond16) {
          lfmath::ATOM_FFN_E8_USED = true;
          static const float hS = [] {                    // (a power of two from 1/16 to 64; anything else is the default)
            const float v = getenv("AF3_ATOM_FFN_HS") ? (float)atof(getenv("AF3_ATOM_FFN_HS")) : 4.f;
            for (float t = 0.0625f; t <= 64.f; t *= 2.f) if (v == t) return v;
            return 4.f;
          }();
          const bool fresh8 = fresh || !pk.up8;          // (the packers run before this launch: no early start beside them)
          if (!pk.up8) {
            const int nUp = nChunks * 128 * 128, nDn = nChunks * 128 * 64;
            const half* upCh = pk.up + (hasTr2 ? (size_t)128 * 128 : 0);
            pk.up8 = wpool<uint8_t>((size_t)nUp); pk.dn8 = wpool<uint8_t>((size_t)nDn);
            pk.sc8 = wpool<float>(8);
            unsigned* mx = reinterpret_cast<unsigned*>(pk.sc8 + 4);
            CK(cudaMemsetAsync(pk.sc8, 0, 8 * sizeof(float), STREAM));
            tri90::absMaxHK<<<(unsigned)((nUp + 255) / 256), 256, 0, STREAM>>>(upCh, (size_t)nUp, mx);
            tri90::absMaxHK<<<(unsigned)((nDn + 255) / 256), 256, 0, STREAM>>>(pk.dn, (size_t)nDn, mx + 1);
            packAtomFfnE8K<<<(unsigned)((nUp + nDn + 255) / 256), 256, 0, STREAM>>>(upCh, pk.dn, pk.up8, pk.dn8, mx, pk.sc8, nUp, nDn, 1.f, hS);
          }
          static bool attr8 = false;
          if (!attr8) {
            auto setA = [](auto kf) {
              CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Ln2Lay::SMEM));
              CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            };
            setA(atomFfn90Ln2K<true, true, true,  true,  true>); setA(atomFfn90Ln2K<true, true, true,  false, true>);
            setA(atomFfn90Ln2K<true, true, false, true,  true>); setA(atomFfn90Ln2K<true, true, false, false, true>);
            attr8 = true;
          }
          p.tm_u  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.up8, {128, 128, (uint64_t)nChunks}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.dn8, {64, 128, (uint64_t)nChunks}, {64, 8192}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
          p.e8sc = pk.sc8; p.e8h = hS;
          if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && pdl64 && !fresh8 && actOut16 == FUSEQ.a.act16 &&
              fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 3 && QKV_PACKED8 && QKV_PACKED8->count(FUSEQ.a.wq) && (*QKV_PACKED8)[FUSEQ.a.wq]) {
            static bool attrQ2 = false;
            if (!attrQ2) {
              auto setA = [](auto kf) {
                CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Ln2Lay::SMEM));
                CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
              };
              setA(atomFfnQkv90Ln2K<false, true, false>); setA(atomFfnQkv90Ln2K<true, true, false>);
              setA(atomFfnQkv90Ln2K<false, true, true>);  setA(atomFfnQkv90Ln2K<true, true, true>);
              attrQ2 = true;
            }
            LnQParams pq{};
            static_cast<LnParams&>(pq) = p;
            pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, (*QKV_PACKED8)[FUSEQ.a.wq], {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
            pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
            bool didOut8 = false;
            if (FUSEQ.nextOut8 && FUSEQ.nextQBias) {
              pq.qBias8 = FUSEQ.nextQBias; pq.pvOvf8 = FUSEQ.nextOvf; pq.qPreScale8 = FUSEQ.nextQScale;
              didOut8 = true;
            }
            FUSEQ.nextOut8 = false;
            auto kq = didOut8 ? (useAct16In ? atomFfnQkv90Ln2K<true, true, true>  : atomFfnQkv90Ln2K<false, true, true>)
                              : (useAct16In ? atomFfnQkv90Ln2K<true, true, false> : atomFfnQkv90Ln2K<false, true, false>);
            pdlLaunch(kq, dim3(grid), dim3(Ln2Lay::THREADS), (size_t)Ln2Lay::SMEM, pq);
            FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 3; FUSEQ.f.eps = eps; FUSEQ.f.out8 = didOut8; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
            return;
          }
          auto k8 = useAct16In ? (useAct16Out ? atomFfn90Ln2K<true, true, true,  true,  true> : atomFfn90Ln2K<true, true, true,  false, true>)
                               : (useAct16Out ? atomFfn90Ln2K<true, true, false, true,  true> : atomFfn90Ln2K<true, true, false, false, true>);
          if (pdl64 && !fresh8) pdlLaunch(k8, dim3(grid), dim3(Ln2Lay::THREADS), (size_t)Ln2Lay::SMEM, p);
          else k8<<<grid, Ln2Lay::THREADS, Ln2Lay::SMEM, STREAM>>>(p);
          return;
        }
        if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && pdl64 && !fresh && actOut16 == FUSEQ.a.act16 &&
            fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 2 && QKV_PACKED && QKV_PACKED->count(FUSEQ.a.wq) && (*QKV_PACKED)[FUSEQ.a.wq]) {
          static bool attrQ2 = false;
          if (!attrQ2) {
            auto setA = [](auto kf) {
              CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Ln2Lay::SMEM));
              CK(cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            };
            setA(atomFfnQkv90Ln2K<false, false, false>); setA(atomFfnQkv90Ln2K<true, false, false>);
            setA(atomFfnQkv90Ln2K<false, false, true>);  setA(atomFfnQkv90Ln2K<true, false, true>);
            attrQ2 = true;
          }
          LnQParams pq{};
          static_cast<LnParams&>(pq) = p;
          pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, (*QKV_PACKED)[FUSEQ.a.wq], {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
          bool didOut8 = false;
          if (FUSEQ.nextOut8 && FUSEQ.nextQBias) {
            pq.qBias8 = FUSEQ.nextQBias; pq.pvOvf8 = FUSEQ.nextOvf; pq.qPreScale8 = FUSEQ.nextQScale;
            didOut8 = true;
          }
          FUSEQ.nextOut8 = false;
          auto kq = didOut8 ? (useAct16In ? atomFfnQkv90Ln2K<true, false, true>  : atomFfnQkv90Ln2K<false, false, true>)
                            : (useAct16In ? atomFfnQkv90Ln2K<true, false, false> : atomFfnQkv90Ln2K<false, false, false>);
          pdlLaunch(kq, dim3(grid), dim3(Ln2Lay::THREADS), (size_t)Ln2Lay::SMEM, pq);
          FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 2; FUSEQ.f.eps = eps; FUSEQ.f.out8 = didOut8; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
          return;
        }
        auto k2 = useCond16
                ? (useAct16In ? (useAct16Out ? atomFfn90Ln2K<true, true,  true,  true>  : atomFfn90Ln2K<true, true,  true,  false>)
                              : (useAct16Out ? atomFfn90Ln2K<true, true,  false, true>  : atomFfn90Ln2K<true, true,  false, false>))
                : (useAct16In ? (useAct16Out ? atomFfn90Ln2K<true, false, true,  true>  : atomFfn90Ln2K<true, false, true,  false>)
                              : (useAct16Out ? atomFfn90Ln2K<true, false, false, true>  : atomFfn90Ln2K<true, false, false, false>));
        if (pdl64 && !fresh) pdlLaunch(k2, dim3(grid), dim3(Ln2Lay::THREADS), (size_t)Ln2Lay::SMEM, p);
        else k2<<<grid, Ln2Lay::THREADS, Ln2Lay::SMEM, STREAM>>>(p);
        return;
      }
      // (fable 12-19: atomFfn90Ln2XK, the byte-exact two-block form, for the f32 calls the block above leaves on the 64-row
      //  kernel. AF3_ATOM_2XE=0: never, 2: also at one wave of tiles)
      static const int twoE = getenv("AF3_ATOM_2XE") ? atoi(getenv("AF3_ATOM_2XE")) : 1;
      if (useG306b && nChunks == 4 && twoE && (twoE == 2 || grid > (unsigned)sms2) && !useCond16 && !useAct16In && !useAct16Out && act) {
        static bool attrE = false;
        if (!attrE) {
          CK(cudaFuncSetAttribute(atomFfn90Ln2XK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Ln2Lay::SMEM));
          CK(cudaFuncSetAttribute(atomFfn90Ln2XK<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          attrE = true;
        }
        if (pdl64 && !fresh) pdlLaunch(atomFfn90Ln2XK<true>, dim3(grid), dim3(Ln2Lay::THREADS), (size_t)Ln2Lay::SMEM, p);
        else atomFfn90Ln2XK<true><<<grid, Ln2Lay::THREADS, Ln2Lay::SMEM, STREAM>>>(p);
        return;
      }
      if (FUSEQ.armed && !p.out && !p.act16Out && useCond16 && useAct16Out && nChunks == 4 && pdl64 && !fresh && grid <= (unsigned)sms2 &&
          actOut16 == FUSEQ.a.act16 && fuseQkvRoute(A, q1, FUSEQ.a.qg, FUSEQ.a.kv) == 1 &&
          QKV_PACKED && QKV_PACKED->count(FUSEQ.a.wq) && (*QKV_PACKED)[FUSEQ.a.wq]) {
        static bool attrQ = false;
        if (!attrQ) {
          CK(cudaFuncSetAttribute(atomFfnQkv90LnK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
          CK(cudaFuncSetAttribute(atomFfnQkv90LnK<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
          attrQ = true;
        }
        LnQParams pq{};
        static_cast<LnParams&>(pq) = p;
        pq.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, (*QKV_PACKED)[FUSEQ.a.wq], {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        pq.qScSh16 = FUSEQ.a.qScSh16; pq.kScSh16 = FUSEQ.a.kScSh16; pq.qg = FUSEQ.a.qg; pq.kv = FUSEQ.a.kv; pq.qEps = eps;
        FUSEQ.nextOut8 = false;
        if (useAct16In) pdlLaunch(atomFfnQkv90LnK<true>, dim3(grid), dim3(384), (size_t)SM0_1, pq);
        else            pdlLaunch(atomFfnQkv90LnK<false>, dim3(grid), dim3(384), (size_t)SM0_1, pq);
        FUSEQ.f = FUSEQ.a; FUSEQ.f.A = A; FUSEQ.f.q1 = q1; FUSEQ.f.route = 1; FUSEQ.f.eps = eps; FUSEQ.f.out8 = false; FUSEQ.armed = false; FUSEQ.done = true; FUSEQ.age = 0;
        return;
      }
      const size_t sm = hasTr2 ? (size_t)SM0_1 : (size_t)SM0_0;
      if (pdl64 && !fresh) pdlLaunch(k, dim3(grid), dim3(384), sm, p);
      else k<<<grid, 384, sm, STREAM>>>(p);
      return;
    }
    if (hasTr2) atomFfn90LnK<false, true><<<grid, 384, SM0_1, STREAM>>>(p);
    else        atomFfn90LnK<false, false><<<grid, 384, SM0_0, STREAM>>>(p);
  }
}

}  // namespace affn90
