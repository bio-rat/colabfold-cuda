// The pair track - triangle multiplication, grid ("triangle") attention, transition -
// shared by the pairformer, the MSA stack and the template stack. Transcribed from
// cpu/af3/trunk/pairformer.js; generic in channels, heads and head width.
#pragma once
#include "common.cuh"
#include "multigpu.cuh"

// Where a pair update adds its residual: its own input (nullptr, every model) or, for chai-1's parallel
// block (trunk.cuh's parallelPairUpdates), the block's running sum - so an update reads the pair ENTERING the
// block and adds into another buffer, with no copy of it. Every residual add of the three updates below
// goes through into(); a kernel that adds in place without it would write the block's input.
inline LF_TLS float* RESIDUAL_INTO = nullptr;
inline float* into(float* x) { return RESIDUAL_INTO ? RESIDUAL_INTO : x; }
// ...and chai's ending-node attention adds its difference TRANSPOSED (AF3's at (j, i) is chai's at (i, j)), which
// is the column pass's own residual without its transpose
inline LF_TLS bool RESIDUAL_UNTRANSPOSED = false;

// ---------------------------------------------------------------- elementwise kernels
// LayerNorm over the last axis with AF3's fast variance E[x^2] - E[x]^2. One warp a row.
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormK(const TI* __restrict__ in, TO* __restrict__ out, size_t rows, int C, const float* __restrict__ scale,
           const float* __restrict__ offset) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y = out + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) y[lane + k * 32] = fromF<TO>(xv[k]);
    return;
  }
  const TI* x = in + row * C;
  TO* y = out + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
template <class TI, class TO>
inline void launchLayerNorm(const TI* in, TO* out, size_t rows, int C, const float* scale, const float* offset) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  switch (C) {
    case 64: layerNormK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out, rows, 64, scale, offset); return;
    case 128: layerNormK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out, rows, 128, scale, offset); return;
    case 256: layerNormK<TI, TO, 256><<<nb, 256, 0, STREAM>>>(in, out, rows, 256, scale, offset); return;
    case 320: layerNormK<TI, TO, 320><<<nb, 256, 0, STREAM>>>(in, out, rows, 320, scale, offset); return;   // (Mol-1's two widths)
    case 384: layerNormK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out, rows, 384, scale, offset); return;
    case 448: layerNormK<TI, TO, 448><<<nb, 256, 0, STREAM>>>(in, out, rows, 448, scale, offset); return;
    case 512: layerNormK<TI, TO, 512><<<nb, 256, 0, STREAM>>>(in, out, rows, 512, scale, offset); return;
    default: layerNormK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out, rows, C, scale, offset); return;
  }
}
template <class TI, class TO>
void layerNorm(const TI* in, TO* out, size_t rows, int C, const std::string& w) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(w + "Scale"), W(w + "Offset"));
}
template <class TI, class TO>
void layerNorm2(const TI* in, TO* out, size_t rows, int C, const std::string& scale,
                const std::string& offset) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(scale), W(offset));
}
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormDualK(const TI* __restrict__ in, TO* __restrict__ out0, TO* __restrict__ out1, size_t rows, int C,
               const float* __restrict__ scale0, const float* __restrict__ offset0,
               const float* __restrict__ scale1, const float* __restrict__ offset1) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y0 = out0 + row * C_CONST;
    TO* y1 = out1 + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      float nrm = (xv[k] - mean) * inv;
      y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
      y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
    }
    return;
  }
  const TI* x = in + row * C;
  TO* y0 = out0 + row * C;
  TO* y1 = out1 + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float nrm = (toF(x[c]) - mean) * inv;
    y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
    y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
  }
}
template <class TI, class TO>
void layerNormDual2(const TI* in, TO* out0, TO* out1, size_t rows, int C,
                    const std::string& scale0, const std::string& offset0,
                    const std::string& scale1, const std::string& offset1) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  const float *s0 = W(scale0), *o0 = W(offset0), *s1 = W(scale1), *o1 = W(offset1);
  if (C == 64) layerNormDualK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 64, s0, o0, s1, o1);
  else if (C == 128) layerNormDualK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 128, s0, o0, s1, o1);
  else if (C == 384) layerNormDualK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 384, s0, o0, s1, o1);
  else layerNormDualK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, C, s0, o0, s1, o1);
}
// gated = swish(a) * b (* u with `up`: boltz2's conditioned transition up-gate), a row of wide
// being [a | b] or [a | b | u], each I wide
// (E8: the 1,536-wide f16 form's e4m3 output - a template parameter: as a runtime test of `e8` it is paid by every launch)
template <class T, bool UP = false, int I_CONST = 0, bool E8 = false>
__global__ void __launch_bounds__(I_CONST == 512 ? 64 : (I_CONST == 256 || I_CONST == 1024) ? 128 : I_CONST == 1536 ? 192 : I_CONST == 3072 ? 384 : 256,
                                  (I_CONST == 256 || I_CONST == 512 || I_CONST == 1024) ? 16 : I_CONST == 1536 ? 10 : I_CONST == 3072 ? 5 : 8)
swigluK(const T* __restrict__ wide, T* __restrict__ gated, size_t rows, int I, int shift = 0, float e8 = 0.f) {
  const int II = I_CONST > 0 ? I_CONST : I, L = UP ? 3 * II : 2 * II;
  if constexpr (std::is_same_v<T, half>) {
    if constexpr (I_CONST == 256) {
      size_t r = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
      if (r >= rows) return;
      int i = ((int)threadIdx.x & 31) << 3;
      size_t t = r * 256 + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + 256 + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 512 + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
    if constexpr (I_CONST == 512 || I_CONST == 1024 || I_CONST == 1536 || I_CONST == 2048 || I_CONST == 3072) {
      size_t r = blockIdx.x;
      int i = (int)threadIdx.x << 3;
      size_t t = r * I_CONST + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + I_CONST + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * I_CONST + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        if constexpr (E8) { const __nv_fp8x2_e4m3 e(make_float2(x * e8, y * e8)); ((uint16_t*)&o)[k] = *reinterpret_cast<const uint16_t*>(&e); }
        else o2[k] = __floats2half2_rn(x, y);
      }
      // (e8: the gated activation e4m3 at that scale, a byte an element at the element's index - the FP8 down projection's operand)
      if constexpr (E8) *(uint2*)((uint8_t*)gated + t) = make_uint2(o.x, o.y);
      else *(uint4*)(gated + t) = o;
      return;
    }
    if (I_CONST || (I & 7) == 0) {      // eight halves (16 bytes) a thread
      size_t t8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t8 << 3;
      if (t >= rows * (unsigned)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t8 >> shift; i = (int)(t & (unsigned)(II - 1));
      } else if (t8 < (1ull << 32)) {
        unsigned u = (unsigned)t8, i8 = (unsigned)(I >> 3), ru;
        if ((i8 & (i8 - 1)) == 0) ru = u >> (__ffs(i8) - 1);
        else if (i8 == 384u) ru = u / 384u;
        else if (i8 == 192u) ru = u / 192u;
        else if (i8 == 96u) ru = u / 96u;
        else ru = u / i8;
        r = ru; i = (int)((u - ru * i8) << 3);
      } else { r = t / I; i = (int)(t % I); }
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + II + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * II + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (I_CONST == -1 || ((I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0)) {
      size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t4 << 2;
      if (t >= rows * (size_t)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t4 >> shift; i = (int)(t & (size_t)(II - 1));
      } else if (t4 < (1ull << 32)) {
        unsigned u = (unsigned)t4, i4 = (unsigned)(I >> 2), ru;
        if ((i4 & (i4 - 1)) == 0) ru = u >> (__ffs(i4) - 1);
        else if (i4 == 384u) ru = u / 384u;
        else if (i4 == 192u) ru = u / 192u;
        else if (i4 == 96u) ru = u / 96u;
        else ru = u / i4;
        r = ru; i = (int)((u - ru * i4) << 2);
      } else { r = t / (size_t)I; i = (int)(t % (size_t)I); }
      float4 a = __ldg(reinterpret_cast<const float4*>(wide + r * L + i));
      float4 b = __ldg(reinterpret_cast<const float4*>(wide + r * L + II + i));
      float4 o = make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
      if constexpr (UP) {
        float4 u = __ldg(reinterpret_cast<const float4*>(wide + r * L + 2 * II + i));
        o.x *= u.x; o.y *= u.y; o.z *= u.z; o.w *= u.w;
      }
      *reinterpret_cast<float4*>(gated + t) = o;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  size_t r; int i;
  if (t < (1ull << 32)) {
    unsigned u = (unsigned)t, iu = (unsigned)I, ru = u / iu;
    r = ru; i = (int)(u - ru * iu);
  } else { r = t / I; i = (int)(t % I); }
  float g = toF(wide[r * L + i]);
  float v = g * sigm(g) * toF(wide[r * L + I + i]);
  if constexpr (UP) v *= toF(wide[r * L + 2 * I + i]);
  gated[t] = fromF<T>(v);
}
// the launch: an eighth of the threads for the vector path
inline LF_TLS float SWIGLU_E8 = 0.f;      // (set around a call: the 1,536-wide f16 form writes e4m3 at this scale)
template <class T>
void swiglu(const T* wide, T* gated, size_t rows, int I, bool up = false) {
  size_t work = std::is_same_v<T, half> && (I & 7) == 0 ? rows * I / 8
              : (std::is_same_v<T, float> && (I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0 ? rows * I / 4 : rows * I);
  unsigned bs = std::is_same_v<T, half> && work <= 108 * 128 ? 128u : 256u;
  auto launch = [&](auto upTag) {
    constexpr bool U = decltype(upTag)::value;
    if constexpr (std::is_same_v<T, half>) {
      if (I == 256 && rows > 0) { swigluK<T, U, 256><<<(unsigned)((rows + 3) / 4), 128, 0, STREAM>>>(wide, gated, rows, 256); return; }
      if (I == 512 && rows > 0) { swigluK<T, U, 512><<<(unsigned)rows, 64, 0, STREAM>>>(wide, gated, rows, 512); return; }
      if (I == 1024 && rows > 0) { swigluK<T, U, 1024><<<(unsigned)rows, 128, 0, STREAM>>>(wide, gated, rows, 1024); return; }
      if (I == 1536 && rows > 0) {
        if (SWIGLU_E8 > 0.f) swigluK<T, U, 1536, true><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536, 0, SWIGLU_E8);
        else swigluK<T, U, 1536><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536);
        return;
      }
      if (I == 2048 && rows > 0) { swigluK<T, U, 2048><<<(unsigned)rows, 256, 0, STREAM>>>(wide, gated, rows, 2048); return; }
      if (I == 3072 && rows > 0) { swigluK<T, U, 3072><<<(unsigned)rows, 384, 0, STREAM>>>(wide, gated, rows, 3072); return; }
      if (I >= 8 && (I & (I - 1)) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 3)); return;
      }
    } else if constexpr (std::is_same_v<T, float>) {
      if (I >= 4 && (I & (I - 1)) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 2)); return;
      }
    }
    swigluK<T, U, 0><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I);
  };
  if (up) launch(std::true_type{});
  else launch(std::false_type{});
}
// a conditioned transition's first weight: transition1, or [transition1 | ffwAToB] where the
// bundle carries boltz2's up-gate (one GEMM for both)
inline std::string upGatedTransition1(const std::string& B, int C, int I, bool& up) {
  up = hasW(B + ".ffwAToB");
  if (!up) return B + ".ffwTransition1";
  return concatColumns(B + ".ffwTransition1|aToB~", C, {{B + ".ffwTransition1", 2 * I, false}, {B + ".ffwAToB", I, false}});
}

// ---------------------------------------------------------------- fused weights
// The triangle's projection and gate as one (C, 4C) matrix: [projection (2C) | gate (2C)].
// (H: the hidden width, the projection's 2H columns over two; C everywhere but Protenix v1's template stack, below)
inline std::string projectionGate(const std::string& pre, int C, int H) {
  return concatColumns(pre + ".projectionGate~", C, {{pre + ".projection", 2 * H, false}, {pre + ".gate", 2 * H, false}});
}
// q, k, v and the gate as one (C, 4W) matrix. The grid attention stores q, k and the gate
// (out, in) and v (in, out); `transposedQkg` says whether that holds.
inline std::string qkvgWeight(const std::string& pre, int C, int Wd, bool transposedQkg) {
  return concatColumns(pre + ".qkvg~", C, {{pre + ".qProjection", Wd, transposedQkg}, {pre + ".kProjection", Wd, transposedQkg},
                                          {pre + ".vProjection", Wd, false}, {pre + ".gatingQuery", Wd, transposedQkg}});
}
inline std::string qkvgWeightV256(const std::string& pre, int C, int Wd, bool transposedQkg) {
  return concatColumns(pre + ".qkvg~v256", C, {{pre + ".qProjection", Wd, transposedQkg}, {pre + ".kProjection", Wd, transposedQkg},
                                               {pre + ".vProjection", Wd, false, 1.f / 256.f}, {pre + ".gatingQuery", Wd, transposedQkg}});
}

// ---------------------------------------------------------------- triangle multiplication
// a, b from [rows][4C] = [projection | gate], the INTERLEAVED split (channel ch's halves
// are 2ch and 2ch+1), masked, written channel-major (c, pairs) through shared memory.
template <class T>
__global__ void __launch_bounds__(256, 6)
triGateK(const T* __restrict__ pg, const float* __restrict__ mask, T* __restrict__ a, T* __restrict__ b, size_t r0, size_t rows, int C,
         size_t pairs, int n, int np) {
  int tx = threadIdx.x, ty = threadIdx.y;
  size_t row0 = (size_t)blockIdx.x * 32;
  if constexpr (std::is_same_v<T, half>) {
    if (r0 == 0 && rows == (size_t)n * n && (C & 31) == 0 && (np & 1) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      size_t q0 = (size_t)blockIdx.x * 64;
      int c0 = blockIdx.y * 32, c = c0 + tx;
      if (np == n && q0 + 64 <= pairs && !mask) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          size_t l0 = q0 + 2 * r2;
          const half* p0 = pg + l0 * (4 * C) + c * 2;
          const half* p1 = p0 + 4 * C;
          float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
          float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
          float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
          float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
          A01[r2][tx] = __floats2half2_rn(pv0.x * sigm(gv0.x), pv1.x * sigm(gv1.x));
          B01[r2][tx] = __floats2half2_rn(pv0.y * sigm(gv0.y), pv1.y * sigm(gv1.y));
        }
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          unsigned q = (unsigned)(q0 + 2 * r2), i = q / (unsigned)np, j = q - i * (unsigned)np;
          float a0 = 0.f, b0 = 0.f, a1 = 0.f, b1 = 0.f;
          if (i < (unsigned)n && j < (unsigned)n) {
            size_t l0 = (size_t)i * n + j;
            float m0 = mask ? mask[l0] : 1.f;
            const half* p0 = pg + l0 * (4 * C) + c * 2;
            float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
            float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
            a0 = pv0.x * m0 * sigm(gv0.x);
            b0 = pv0.y * m0 * sigm(gv0.y);
            if (j + 1 < (unsigned)n) {
              float m1 = mask ? mask[l0 + 1] : 1.f;
              const half* p1 = p0 + 4 * C;
              float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
              float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
              a1 = pv1.x * m1 * sigm(gv1.x);
              b1 = pv1.y * m1 * sigm(gv1.y);
            }
          }
          A01[r2][tx] = __floats2half2_rn(a0, a1);
          B01[r2][tx] = __floats2half2_rn(b0, b1);
        }
      }
      __syncthreads();
      size_t q = q0 + 2 * tx;
      if (q + 1 < pairs) {
        half* ap = a + (size_t)(c0 + ty) * pairs + q;
        half* bp = b + (size_t)(c0 + ty) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(8 * m) * pairs;
          *reinterpret_cast<half2*>(ap + off) = a01[m];
          *reinterpret_cast<half2*>(bp + off) = b01[m];
        }
      }
      return;
    }
    if ((C & 63) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      int c0 = blockIdx.y * 64, c = c0 + tx * 2;
      if (row0 + 32 <= rows && !mask) {
        uint2 pv[4], gv[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const half* p = pg + (row0 + ty + m * 8) * (4 * C) + c * 2;
          pv[m] = *reinterpret_cast<const uint2*>(p);
          gv[m] = *reinterpret_cast<const uint2*>(p + 2 * C);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].x));
          float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].y));
          float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].x));
          float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].y));
          A01[ty + m * 8][tx] = __floats2half2_rn(p0.x * sigm(g0.x), p1.x * sigm(g1.x));
          B01[ty + m * 8][tx] = __floats2half2_rn(p0.y * sigm(g0.y), p1.y * sigm(g1.y));
        }
      } else {
#pragma unroll
        for (int ry = ty; ry < 32; ry += 8) {
          size_t local = row0 + ry;
          half2 a01 = __float2half2_rn(0.f), b01 = a01;
          if (local < rows) {
            float m = mask ? mask[r0 + local] : 1.f;
            const half* p = pg + local * 4 * C; const half* g = p + 2 * C;
            uint2 pv = *reinterpret_cast<const uint2*>(p + c * 2);
            uint2 gv = *reinterpret_cast<const uint2*>(g + c * 2);
            float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
            float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            a01 = __floats2half2_rn(p0.x * m * sigm(g0.x), p1.x * m * sigm(g1.x));
            b01 = __floats2half2_rn(p0.y * m * sigm(g0.y), p1.y * m * sigm(g1.y));
          }
          A01[ry][tx] = a01; B01[ry][tx] = b01;
        }
      }
      __syncthreads();
      size_t local = row0 + tx;
      if (local < rows) {
        unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
        size_t q = (size_t)i * np + (p - i * (unsigned)n);
        T* ap = a + (size_t)(c0 + ty * 2) * pairs + q;
        T* bp = b + (size_t)(c0 + ty * 2) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(16 * m) * pairs;
          ap[off] = __low2half(a01[m]); ap[off + pairs] = __high2half(a01[m]);
          bp[off] = __low2half(b01[m]); bp[off + pairs] = __high2half(b01[m]);
        }
      }
      return;
    }
  } else {
    __shared__ float A[32][33], B[32][33];
    int c0 = blockIdx.y * 32, c = c0 + tx;
#pragma unroll
    for (int ry = ty; ry < 32; ry += 8) {
      size_t local = row0 + ry;
      float va = 0, vb = 0;
      if (local < rows && c < C) {
        float m = mask ? mask[r0 + local] : 1.f;
        const T* p = pg + local * 4 * C; const T* g = p + 2 * C;
        va = toF(p[c * 2]) * m * sigm(toF(g[c * 2]));
        vb = toF(p[c * 2 + 1]) * m * sigm(toF(g[c * 2 + 1]));
      }
      A[ry][tx] = va; B[ry][tx] = vb;
    }
    __syncthreads();
    size_t local = row0 + tx;
    if (local < rows) {
      unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
      size_t q = (size_t)i * np + (p - i * (unsigned)n);     // the padded (np x np) position
#pragma unroll
      for (int cy = ty; cy < 32; cy += 8) {
        int ch = c0 + cy;
        if (ch < C) {
          a[(size_t)ch * pairs + q] = fromF<T>(A[tx][cy]);
          b[(size_t)ch * pairs + q] = fromF<T>(B[tx][cy]);
        }
      }
    }
  }
}
// center_norm over the channels of a (c, pairs) array -> row-major, 32 pairs a block.
template <class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST <= 64 && C_CONST > 0 ? 6 : C_CONST <= 256 && C_CONST > 0 ? 4 : C_CONST == 384 || C_CONST == 320 ? 3 : 2)
centerNormK(const float* __restrict__ prod, TO* __restrict__ out, size_t r0, size_t rows, int C, size_t pairs,
            const float* __restrict__ scale, const float* __restrict__ offset, int n, int np) {
  extern __shared__ float T_[];
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  const int CC = C_CONST > 0 ? C_CONST : C;
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) {
    const float* pr = prod + at + (size_t)ty * pairs;
    const size_t step = 8 * pairs;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) {
        float v = pr[(size_t)k * step];
        T_[(ty + k * 8) * 33 + tx] = v;
        s += v; ss += v * v;
      }
    } else {
#pragma unroll 4
      for (int c = ty; c < CC; c += 8, pr += step) { float v = *pr; T_[c * 33 + tx] = v; s += v; ss += v * v; }
    }
  } else {
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) T_[(ty + k * 8) * 33 + tx] = 0.f;
    } else {
      for (int c = ty; c < CC; c += 8) T_[c * 33 + tx] = 0.f;
    }
  }
  if (CC >= 256) { ps[ty][tx] = s; pss[ty][tx] = ss; }
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    if (CC >= 256) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    } else {
#pragma unroll 8
      for (int c = 0; c < CC; ++c) { float v = T_[c * 33 + tx]; a += v; b += v * v; }
    }
    float m = a / CC; mean[tx] = m; inv[tx] = rsqrtf(fmaxf(b / CC - m * m, 0.f) + 1e-5f);
  }
  __syncthreads();
  float m0 = mean[ty], m1 = mean[ty + 8], m2 = mean[ty + 16], m3 = mean[ty + 24];
  float iv0 = inv[ty], iv1 = inv[ty + 8], iv2 = inv[ty + 16], iv3 = inv[ty + 24];
  if (i0 + 32 <= rows) {
    TO *o0 = out + (i0 + ty) * CC, *o1 = o0 + 8 * CC, *o2 = o0 + 16 * CC, *o3 = o0 + 24 * CC;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 32; ++k) {
        int c = tx + k * 32;
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    } else {
#pragma unroll 4
      for (int c = tx; c < CC; c += 32) {
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    }
  }
  if constexpr (C_CONST > 0) {
#pragma unroll
    for (int k = 0; k < C_CONST / 32; ++k) {
      int c = tx + k * 32;
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * C_CONST + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
    return;
  } else {
#pragma unroll 4
    for (int c = tx; c < CC; c += 32) {
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * CC + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
  }
}
template <class TO>
inline void launchCenterNorm(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                             const float* scale, const float* offset, int n, int np) {
  unsigned nb = (unsigned)((rows + 31) / 32);
  int smem = C * 33 * 4;
  auto run = [&](auto ctag) {
    constexpr int CC = decltype(ctag)::value;
    static LF_TLS int granted = 0;
    if (smem > granted) { smemAttr((centerNormK<TO, CC>), smem); granted = smem; }
    centerNormK<TO, CC><<<nb, dim3(32, 8), smem, STREAM>>>(prod, out, r0, rows, C, pairs, scale, offset, n, np);
  };
  switch (C) {
    case 64: run(std::integral_constant<int, 64>{}); return;
    case 128: run(std::integral_constant<int, 128>{}); return;
    case 256: run(std::integral_constant<int, 256>{}); return;
    case 320: run(std::integral_constant<int, 320>{}); return;
    case 384: run(std::integral_constant<int, 384>{}); return;
    case 448: run(std::integral_constant<int, 448>{}); return;
    case 512: run(std::integral_constant<int, 512>{}); return;
    default: run(std::integral_constant<int, 0>{}); return;
  }
}

// the same in two passes over prod (the statistics, then the normalised rows) when its C x 33 tile does not
// fit (IntelliFold-2's 512 channels on a T4: 67.5 KB)
template <class TO>
__global__ void centerNormStreamK(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                                  const float* scale, const float* offset, int n, int np) {
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * pairs + at]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float m = a / C; mean[tx] = m; inv[tx] = rsqrtf(fmaxf(b / C - m * m, 0.f) + 1e-5f);
  }
  __syncthreads();
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = i0 + ry; if (lr >= rows) continue;
    unsigned q = (unsigned)(r0 + lr), qi = q / (unsigned)n;
    size_t qa = (size_t)qi * np + (q - qi * (unsigned)n);
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * pairs + qa] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}

inline int gridChainMax() {
  static const int v = getenv("AF3_CHAIN_MAX") ? atoi(getenv("AF3_CHAIN_MAX")) : (1 << 30);
  return v;
}
inline int gridLeanChainMode() {
  static const int v = getenv("AF3_GRID_LEAN_CHAIN") ? atoi(getenv("AF3_GRID_LEAN_CHAIN")) : 2;
  return v;
}
inline LF_TLS bool TIGHT_STACK = false;          // the template stack on a trunk short of room (triangle, templateEmbedding)
constexpr size_t CHUNK = (size_t)64 << 20;   // elements in a chunk tensor
constexpr size_t NEVER_WHOLE = ~(size_t)0;     // (transition's rowsMost: always in chunks)
#include "fusedtriangle.cuh"
#include "fused256.cuh"
template <class T, class PT = float>
__global__ void __launch_bounds__(256, 6)
gatedAddK(float* pair, const T* proj, const T* gate, size_t n) {
  if constexpr (std::is_same_v<T, half> && !std::is_same_v<PT, float>) {
    if ((n & 7) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 3)) return;
      uint4 p = reinterpret_cast<uint4*>(pair)[i], pr = reinterpret_cast<const uint4*>(proj)[i],
            gt = reinterpret_cast<const uint4*>(gate)[i];
      auto* pp = reinterpret_cast<typename zs::Pk<PT>::T2*>(&p);
      const half2* pr2 = reinterpret_cast<const half2*>(&pr);
      const half2* gt2 = reinterpret_cast<const half2*>(&gt);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = zs::unpack<PT>(pp + k), a = __half22float2(pr2[k]), g = __half22float2(gt2[k]);
        pp[k] = zs::pack<PT>(x.x + a.x * sigm(g.x), x.y + a.y * sigm(g.y));
      }
      reinterpret_cast<uint4*>(pair)[i] = p;
      return;
    }
  } else if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, float>) {
    if ((n & 3) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 2)) return;
      float4 p = reinterpret_cast<float4*>(pair)[i];
      uint2 pr = reinterpret_cast<const uint2*>(proj)[i], gt = reinterpret_cast<const uint2*>(gate)[i];
      float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&pr.x)), a1 = __half22float2(*reinterpret_cast<const half2*>(&pr.y));
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gt.x)), g1 = __half22float2(*reinterpret_cast<const half2*>(&gt.y));
      p.x += a0.x * sigm(g0.x); p.y += a0.y * sigm(g0.y); p.z += a1.x * sigm(g1.x); p.w += a1.y * sigm(g1.y);
      reinterpret_cast<float4*>(pair)[i] = p;
      return;
    }
  }
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(pair, i, pairLd<PT>(pair, i) + toF(proj[i]) * sigm(toF(gate[i])));
}
// ---- the pair's rows in either element type (PAIR16): a row's address, a LayerNorm of rows, a product added in
inline float* pairRow(float* pair, size_t row, int C) {
  return PAIR16 ? reinterpret_cast<float*>(reinterpret_cast<zs::T*>(pair) + row * C) : pair + row * C;
}
inline const float* pairRow(const float* pair, size_t row, int C) { return pairRow(const_cast<float*>(pair), row, C); }
// pair16[r] += h[r] for rows of C halves (the bf16 pair's row-direction grid output, after its f16 GEMM)
template <class PT>
__global__ void __launch_bounds__(256, 6)
addHalfToBf16K(PT* pair, const half* h, size_t n8) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  uint4 p = reinterpret_cast<uint4*>(pair)[i], a = reinterpret_cast<const uint4*>(h)[i];
  auto* pp = reinterpret_cast<typename zs::Pk<PT>::T2*>(&p); const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 x = zs::unpack<PT>(pp + k), y = __half22float2(aa[k]);
    pp[k] = zs::pack<PT>(x.x + y.x, x.y + y.y);
  }
  reinterpret_cast<uint4*>(pair)[i] = p;
}
inline void rowOut16(const half* gathered, float* pair, size_t rows, int Wd, int C, const std::string& w, const char* via) {
  // (in chunks: a whole pass's product would be a pair-sized f16 tensor, the bytes the bf16 pair saves)
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  half* o = scratch<half>(via, per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    linear<half, half>(gathered + r0 * Wd, o, r, Wd, C, w);
    WITH_P16(addHalfToBf16K<PT><<<blocks(r * C / 8), 256, 0, STREAM>>>(reinterpret_cast<PT*>(pair) + r0 * C, o, r * C / 8));
  }
}
// LN of pair rows [r0, r0 + rows) into out (the pair f32 or, under PAIR16, bf16)
template <class TO>
inline void lnPairRows(const float* pair, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                       const std::string& offset) {
  WITH_PAIR_T(launchLayerNorm<PT, TO>(
    reinterpret_cast<const PT*>(pair) + r0 * C, out, rows, C, W(scale), W(offset)));
}
// pair rows [r0, r0 + rows) += X W: the GEMM's own beta into an f32 pair, an f16 product and an add into a bf16 one
// (via: that product's scratch, of X's OWN family - another family's may share X's slot)
template <class T>
inline void linearIntoPairRows(const T* X, float* pair, size_t r0, size_t rows, int in, int C, const std::string& w, const char* via = "grid.out16") {
  if constexpr (std::is_same_v<T, half>) if (PAIR16) { rowOut16(X, pairRow(pair, r0, C), rows, in, C, w, via); return; }
  needF32Pair("a precise-path product into the pair");
  linear<T, float>(X, pair + r0 * C, rows, in, C, w, false, 1.f);
}

// The 256-channel pair track's fused kernels (fused256.cuh, ESMFold2's): af3's at 128 channels hold
// a whole output tile or weight on the chip, which at 256 is past the registers and shared memory a block
// gets; these stream their weights in narrower steps, two blocks an SM. Below ~80 tokens their tiles leave
// the device idle (ESMFold2's measurement), and a T4's 64 KB fits none of them.
constexpr int FUSED_WIDE_MIN_TOKENS = 80;
// ...and at OpenDDE's 384 and IntelliFold-2's 512 too, now. They fit one block an SM there and once lost to the unfused
// path (262 tokens: trunk 2160 against 1925 ms, 3360 against 2821); re-measured 2026-10-07 on the kernels as they stand,
// each wins on its own - see dev/af3.md, "The wider pair tracks" (the unfused arm removed in 40aeaf6)
constexpr size_t wideUpFitsSmem(int C) {
  return C == 384 ? transitionUpSmem<384, 8, 16, 4>()
       : C == 512 ? transitionUpSmem<512, 8, 16, 8>() : transitionUpSmem<256, 8>();
}
inline bool wideFits(int C) {
  return (C == 256 || C == 384 || C == 512) && fitsSmem(wideUpFitsSmem(C));
}
// ...and the TRIANGLE's two at 128 channels, where the 128-channel fused kernels do not fit (a T4's 64 KB: the
// output kernel holds the whole 128 x 128 weight, 71 KB, where these stream it 16 columns a stage, ~35 KB)
// the input kernel's forms: 8 warps holding all their rows, else 16 warps norming their rows 32 at a time
// (TRIIN_ROUNDED: a T4 at 256 channels, where 8 warps' rows are 67.6 KB), else 4 warps. A row's
// arithmetic does not depend on the form, so all three are byte-identical.
// TRIIN_TWO_TILES (a form's tag, not a warp count): 4 warps of two 16-row tiles each - 8 warps' 128 rows, shared
// memory and grid, each weight fragment feeding two MMAs (the kernel is shared-memory bound: dev/ef2.md,
// 742 -> 714 ms of ESMFold2's 988-token fold). Where an SM holds two of its blocks, at 256 channels
constexpr int TRIIN_ROUNDED = 16, TRIIN_XROUNDS = 8, TRIIN_TWO_TILES = 2;
constexpr int triInWarpsOf(int form) { return form == TRIIN_TWO_TILES ? 4 : form; }
constexpr int triInRowsOf(int form) { return form == TRIIN_TWO_TILES ? 128 : 16 * form; }
constexpr size_t wideTriInSmemW(int C, int warps) {
  return warps == TRIIN_ROUNDED ? triIn256Smem<__nv_bfloat16>(C, warps, TRIIN_XROUNDS)
       : warps == TRIIN_TWO_TILES ? triIn256Smem<__nv_bfloat16>(C, 8) : triIn256Smem<__nv_bfloat16>(C, warps);
}
inline int wideTriInWarps(int C) {
  // (measured on a Colab T4: at 256 channels the rounded form is 1768 -> 1477 ms of protenix2's input kernel
  // against the 4-warp one; at 128, where 8 warps fit, 428 -> 420 against them - so only where 8 do not fit,
  // and an L4, unmeasured, keeps its 8)
  // (past 256 channels 8 warps' rows are one block an SM - ~100 KB at 384, 133 at 512 - and 4 are faster on an A100:
  // OpenDDE's trunk 1476 -> 1449 ms at 261 tokens, IntelliFold-2's 2323 -> 2301; level at 256)
  if (C > 256) return 4;
  if (fitsSmem(wideTriInSmemW(C, 8))) {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    if ((size_t)perSm >= 2 * (wideTriInSmemW(C, 8) + 1024)) return TRIIN_TWO_TILES;
    // one 8-warp block an SM (~100 KB at 256 channels: an RTX PRO 6000): the rounded form fits two - measured there
    // through ESMFold2's same kernel, 457 -> 428 ms at 988 tokens and 4490 -> 3882 at 2,964 (ef2/src/fused256.cuh)
    if (C == 256 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    // a T4 at 128 channels (one 8-warp block an SM): the rounded form's 16 warps, re-measured on a Colab T4 (AF3, 5CAJ
    // 261 tokens, two alternating profiles against the unchanged fused transition): 1.169x -> 1.060x its time, PDB
    // byte-identical - not the 2% recorded above; the two-tile form 1.30x
    if (ccMajor() < 8 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    return 8;
  }
  return fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED)) ? TRIIN_ROUNDED : 4;
}
// (the output kernel as triangleOutRun launches it: the bf16 tile at 16-column stages, either product type)
inline size_t wideTriOutSmemReal(int C) {
  auto at = [](auto width) {
    constexpr int CC = decltype(width)::value;
    return std::max(triangleOutSmem<CC, 4, __nv_bfloat16, 16, __nv_bfloat16>(), triangleOutSmem<CC, 4, __nv_bfloat16, 16, float>());
  };
  switch (C) {
    case 64: return at(std::integral_constant<int, 64>{});
    case 128: return at(std::integral_constant<int, 128>{});
    case 320: return at(std::integral_constant<int, 320>{});
    case 384: return at(std::integral_constant<int, 384>{});
    case 448: return at(std::integral_constant<int, 448>{});
    case 512: return at(std::integral_constant<int, 512>{});
    default: return at(std::integral_constant<int, 256>{});
  }
}
inline size_t wideTriFitsSmem(int C) { return std::max(wideTriInSmemW(C, 4), wideTriOutSmemReal(C)); }
template <class F> void wideWidth256(int C, F f) {
  if (C == 128) f(std::integral_constant<int, 128>{});
  else f(std::integral_constant<int, 256>{});
}
template <class F> void wideWidth(int C, F f) {
  switch (C) {
    case 64: f(std::integral_constant<int, 64>{}); break;
    case 128: f(std::integral_constant<int, 128>{}); break;
    case 320: f(std::integral_constant<int, 320>{}); break;
    case 384: f(std::integral_constant<int, 384>{}); break;
    case 448: f(std::integral_constant<int, 448>{}); break;
    case 512: f(std::integral_constant<int, 512>{}); break;
    default: f(std::integral_constant<int, 256>{});
  }
}
template <int CC = 256, class F> void wideWarps(int C, F f) {
  if constexpr (CC > 256) {
    f(std::integral_constant<int, 4>{});
  } else {
    int w = wideTriInWarps(C);
    if (w == 8) f(std::integral_constant<int, 8>{});
    else if (w == TRIIN_TWO_TILES) f(std::integral_constant<int, TRIIN_TWO_TILES>{});
    else if (w == TRIIN_ROUNDED) f(std::integral_constant<int, TRIIN_ROUNDED>{});
    else f(std::integral_constant<int, 4>{});
  }
}
// triIn256K's template for a warp count (the rounded form at TRIIN_ROUNDED)
template <int CC, int WI, class TA, class PT = float> constexpr auto triIn256For() {
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2>;
  else return triIn256K<CC, WI, TA, 1, false, PT>;
}
inline bool bf16Tensor() {         // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static LF_TLS int major = ccMajor();
  return major >= 8;
}

#include "tricontract.cuh"
#include "triingemm.cuh"
#include "fp8host.cuh"
#include "tin90.cuh"       // (Hopper: the triangle input kernel on wgmma)
// ...and, for the family's 256-channel models (Protenix-2, Chai-1, IntelliFold-2, OpenDDE, Mol-1), ESMFold2's: its trunk is this
// pairformer at 256 channels, the weights under the same names. Its headers find their weights through these, and its pool
// (ESMFold2's own build has both already - ef2/src/ops.cuh, included ahead of this file there - and never takes this file's branch)
#ifndef LF_EF2_BUILD
#define TRI90_F(n) W(n)
#define TRI90_FH(n) Wh(n)
template <class T> T* wpool(size_t n) {
  static LF_TLS char* chunk = nullptr; static LF_TLS size_t used = 0, have = 0;
  const size_t bytes = (n * sizeof(T) + 255) / 256 * 256;
  if (used + bytes > have) { have = std::max<size_t>(bytes, (size_t)16 << 20); CK(cudaMalloc(&chunk, have)); used = 0; }
  T* p = (T*)(chunk + used); used += bytes; return p;
}
#endif
#include "../../ef2/src/pair90.cuh"
#include "gin256.cuh"      // (Hopper: the grid attention's input projection at 256 channels)
#include "ginw90.cuh"      // (Hopper: the grid attention's input projection at 384 / 512 channels)
inline uint8_t* tri90_wpool8(size_t n) { return wpool<uint8_t>(n); }

// ---------------------------------------------------------------- the triangle multiplication in blocks
// A RECTANGLE of the padded pair space - rows [i0, i0 + I), columns [j0, j0 + J) - with q = (i - i0) J
// + (j - j0) its own index: the operands of one block of the contraction and its output live there.
struct TriRect { int i0, I, j0, J; size_t size() const { return (size_t)I * J; } };
__device__ __forceinline__ size_t rectPair(const TriRect& r, size_t q, int n) {     // the pair at q, SIZE_MAX for padding
  size_t i = r.i0 + q / r.J, j = r.j0 + q % r.J;
  return i < (size_t)n && j < (size_t)n ? i * n + j : SIZE_MAX;
}
// LayerNorm of rows [q0, q0 + cnt) of a rectangle, read from the pair where they lie (zeros for padding),
// and their mask - a warp a row
template <class TO, class PT = float>
__global__ void rectLayerNormK(const float* pair, const float* mask, TO* out, float* m, TriRect r, size_t q0, size_t cnt,
                               int n, int C, const float* scale, const float* offset) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= cnt) return;
  size_t p = rectPair(r, q0 + row, n);
  const bool live = p != SIZE_MAX;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = live ? pairLd<PT>(pair, p * C + c) : 0.f; s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(((live ? pairLd<PT>(pair, p * C + c) : 0.f) - mean) * inv * scale[c] + offset[c]);
  if (lane == 0 && m) m[row] = p != SIZE_MAX ? (mask ? mask[p] : 1.f) : 0.f;
}
// one operand from a chunk's (rows, 2C) [projection | gate] rows, channel-major into the rectangle's
// buffer at q0 + row - through a 32 x 32 tile, so the reads run along the channels and the writes along
// the rows
template <class T>
__global__ void rectGateK(const T* pg, const float* m, T* out, size_t q0, size_t cnt, int C, size_t size) {
  __shared__ float A[32][33];
  size_t row0 = (size_t)blockIdx.x * 32; int c0 = blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  for (int ry = ty; ry < 32; ry += 8) {
    size_t row = row0 + ry; int c = c0 + tx;
    float v = 0;
    if (row < cnt && c < C) { const T* p = pg + row * 2 * C; v = toF(p[c]) * m[row] * sigm(toF(p[C + c])); }
    A[ry][tx] = v;
  }
  __syncthreads();
  for (int cy = ty; cy < 32; cy += 8) {
    size_t row = row0 + tx; int c = c0 + cy;
    if (row < cnt && c < C) out[(size_t)c * size + q0 + row] = fromF<T>(A[tx][cy]);
  }
}
// center_norm of rows [q0, q0 + cnt) of a rectangle's product (channel-major), row-major out: the
// channel-major tile read along the rows, 32 rows a block
template <class TO>
__global__ void rectCenterNormK(const float* prod, TO* out, size_t q0, size_t cnt, int C, size_t size,
                                const float* scale, const float* offset) {
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t row0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t row = row0 + tx;
  float s = 0, ss = 0;
  if (row < cnt) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * size + q0 + row]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float mu = a / C; mean[tx] = mu; inv[tx] = rsqrtf(fmaxf(b / C - mu * mu, 0.f) + 1e-5f);
  }
  __syncthreads();
  // out[row][c]: each warp row of the block writes a row's channels; the reads of prod are strided by
  // `size`, a channel a lane - the norm's pass above was the coalesced one
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = row0 + ry; if (lr >= cnt) continue;
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * size + q0 + lr] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}
// pair[at q] += t1 * sigmoid(t2) for the chunk's real rows
template <class T, class PT = float>
__global__ void rectGatedAddK(float* pair, const T* t1, const T* t2, TriRect r, size_t q0, size_t cnt, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t row = t / C; int c = (int)(t % C);
  size_t p = rectPair(r, q0 + row, n);
  if (p != SIZE_MAX) pairSt<PT>(pair, p * C + c, pairLd<PT>(pair, p * C + c) + toF(t1[t]) * sigm(toF(t2[t])));
}

// [projection | gate] of ONE operand (side 0 = a, 1 = b) as a (C, 2C) matrix, from the interleaved (C, 2C)
// projection and gate (column 2ch is a's channel ch, 2ch + 1 b's)
__global__ void operandWeightK(const float* proj, const float* gate, float* out, int C, int side) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  out[t] = o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side];
}
inline std::string operandWeight(const std::string& pre, int C, int side) {
  std::string key = pre + ".operand" + std::to_string(side) + "~";
  if (!WF.count(key) && !WH.count(key)) {
    float* d = dalloc((size_t)C * 2 * C);
    packMark();
    operandWeightK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(W(pre + ".projection"), W(pre + ".gate"), d, C, side);
    deviceWeight(key, d, (size_t)C * 2 * C);
  }
  return key;
}
// The whole triangle multiplication in BLOCKS, for a card short of room: the fixed operand b built whole
// (np^2 x C), then per block of OUTPUT rows (outgoing) or columns (incoming) the free operand a, the
// contraction and the output on that block alone - never a LayerNorm'd plane, a whole a or a whole
// product. Outgoing P[i, j] = sum_k a[i, k] b[j, k]: a row block reads pair rows the earlier blocks did
// not write. Incoming P[i, j] = sum_k a[k, j] b[k, i]: a COLUMN block reads pair columns the earlier
// blocks did not write - a row block would read rows they had. The reduction over k is never split.
// triangleBlocked on the whole form's streaming kernels: the input kernel (LN, projection, gate, gating linear) over
// the whole plane for b alone, then over each block's rectangle for a and its gating rows (RectMap); the contraction
// into a bf16 product; the output kernel (centre norm, output projection, gate, residual) over the rectangle - where
// the blocks ran an LN, a GEMM and a transposing gate pass a chunk, and the centre norm, two GEMMs, a second LN and a
// gated add on the way out. a, b and the product bf16 as the whole form's
inline bool blockedFused(int n, int C) {
  return bf16Tensor() && n >= FUSED_WIDE_MIN_TOKENS &&
         (C == 128 || C == 256 || C == 320 || C == 384 || C == 448 || C == 512) && fitsSmem(wideTriFitsSmem(C));
}
// ...and FP8 where the card has FP8 tensor instructions (fp8Tensor): b and each block's a e4m3, both directions in the
// outgoing GEMM's layout (TN) - the incoming one's operands read transposed (RectMap::T: b' whole, a' a block of
// z^T's rows, which are z's columns), its t2 rows landing at their own pair's place in the block - on a plane and blocks
// padded to 16 (an FP8 GEMM's leading dimensions)
inline void triangleBlockedTN(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                              bool divideByLength) {
  using B16 = __nv_bfloat16; using TQ = __nv_fp8_e4m3;
  const int np = (n + 15) / 16 * 16; const size_t cs = (size_t)np * np;
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  TQ* b = scratch<TQ>("trib.bq", cs * C);
  int width = (int)std::max<size_t>(16, std::min<size_t>(np, (CHUNK / C) / np / 16 * 16));
  {
    const size_t perRow = (size_t)np * C * (sizeof(TQ) + 4);   // a, the product, t2
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16)) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * np * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * np * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * np * C);
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, np, alpha, A, lda, sA, B, np, sB, prod, ldc, sC, C);
  };
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, TQ, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, TQ* ao, TQ* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm);
        };
        RectMap whole; whole.T = !outgoing;
        in(whole, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          if (outgoing) {
            // p[i][j] (i in the block) = sum_k a[i][k] b[j][k]
            RectMap rm{k0, np, 0, rs};
            in(rm, rs, a, nullptr, t2);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm);
          } else {
            // p[i][j] (j in the block) = sum_k a[k][j] b[k][i] = sum_k a'[j][k] b'[i][k], a' z^T's rows j (z's columns)
            RectMap rin{k0, np, 0, rs}; rin.T = true;
            in(rin, rs, a, nullptr, t2);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs});
          }
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 16);
}
inline void triangleBlockedFused(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                                 bool divideByLength, int np) {
  if (fp8Tensor()) { triangleBlockedTN(pair, mask, n, C, pre, outgoing, divideByLength); return; }
  using B16 = __nv_bfloat16;
  const size_t cs = (size_t)np * np;
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  B16* b = scratch<B16>("trib.bbf", cs * C);
  // as wide a block as fits beside b (a, its gating rows and the product, 6 bytes a channel a pair; up to 1024 rows):
  // every block re-reads the whole of b. (Beside b, a 64th of the card kept - b is made and nothing else is asked for
  // before the blocks' buffers are given back: with a 16th kept, 8,300 tokens on 40 GB ran 100-row blocks, the GEMMs on
  // cuBLAS's small tiles, 238.7 s of them a pass against 60.5 at 7,800)
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * C * 6;
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 64)) / 8 * 8));
  }
  // ...and narrower where the card refuses that: the free memory counts the pool's idle pages, and pages idle among a
  // stage's live buffers cannot be one block's - OpenDDE's refiner at 1,768 residues (3,384 structural tokens) on a
  // 40 GB A100 sized 648 rows, 5.05 GB, where a cudaMalloc had 3.39 GB, and ran out
  B16 *a, *prod; half* t2;
  for (;; width = std::max(8, width / 2 / 8 * 8)) {
    const bool last = width == 8;
    a = scratch<B16>("trib.abf", (size_t)width * np * C, last);
    prod = a ? scratch<B16>("trib.pbf", (size_t)width * np * C, last) : nullptr;
    t2 = prod ? scratch<half>("trib.t2", (size_t)width * np * C, last) : nullptr;
    if (t2) break;
    releaseScratch({ "trib.abf", "trib.pbf", "trib.t2" });
  }
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, B16, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, B16* ao, B16* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm);
        };
        in(RectMap{}, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
          in(rm, rm.size, a, nullptr, t2);
          if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, C);
          else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, C);
          triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm);
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
template <class T>
void triangleBlocked(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                     bool divideByLength, int np) {
  if constexpr (std::is_same_v<T, half>)
    if (blockedFused(n, C)) { triangleBlockedFused(pair, mask, n, C, pre, outgoing, divideByLength, np); return; }
  size_t cs = (size_t)np * np;
  // each operand's own half of [projection | gate], so the two passes together project once
  std::string pgOf[2] = { operandWeight(pre, C, 0), operandWeight(pre, C, 1) };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  size_t per = std::max<size_t>(32, CHUNK / (4 * C));            // rows a chunk of the row-wise steps
  float* m = scratch<float>("trib.mask", per);
  T* ln = scratch<T>("trib.ln", per * C); T* pgOut = scratch<T>("trib.pg", per * 2 * C);
  // LN(pair) -> [projection | gate] -> one operand (side 0 = a, 1 = b), over a rectangle in chunks
  auto operands = [&](const TriRect& r, T* out, int side) {
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, m, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, pgOut, cnt, C, 2 * C, pgOf[side]);
      rectGateK<T><<<dim3((unsigned)((cnt + 31) / 32), (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(pgOut, m, out, q0, cnt, C, r.size());
    }
  };
  T* b = scratch<T>("trib.b", cs * C);
  operands({0, np, 0, np}, b, 1);
  // a block of the free operand and its product: at least CHUNK / C rows of the rectangle, and as many more (up
  // to 1024) as what is free beside b allows - every block reads the whole of b (np^2 x C), so narrow blocks
  // are bound by re-reading it: at 10761 tokens 48-row blocks read 29.6 GB 224 times a triangle, 4.4 s of
  // memory traffic for 1.1 s of arithmetic
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * C * (sizeof(T) + 4);    // a and prod, a row each
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16)) / 8 * 8));
  }
  T* a = scratch<T>("trib.a", (size_t)width * np * C);
  float* prod = scratch<float>("trib.prod", (size_t)width * np * C);
  T* t1 = scratch<T>("trib.t1", per * C); T* t2 = scratch<T>("trib.t2", per * C);
  int lo, hi; mg::myShare(pair, np, 8, lo, hi);              // (multi-GPU: this rank's blocks)
  for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
    int w = std::min(width, hi - k0);
    TriRect r = outgoing ? TriRect{k0, w, 0, np} : TriRect{0, np, k0, w};
    operands(r, a, 0);
    if (outgoing)          // (as the whole contraction, with w output rows)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, &alpha, b, cudaType<T>(), np, cs, a,
        cudaType<T>(), np, r.size(), &zero, prod, CUDA_R_32F, np, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    else                   // (with w output columns)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, &alpha, a, cudaType<T>(), w, r.size(), b,
        cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, w, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      rectCenterNormK<T><<<(unsigned)((cnt + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, ln, q0, cnt, C, r.size(),
        W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"));
      linear<T, T>(ln, t1, cnt, C, C, pre + ".outputProjection");
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, nullptr, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, t2, cnt, C, C, pre + ".gatingLinear");
      WITH_PAIR_T(rectGatedAddK<T, PT><<<blocks(cnt * C), 256, 0, STREAM>>>(into(pair), t1, t2, r, q0, cnt, n, C));
    }
  }
  // given back at once: the fixed operand is a plane, and the next stage (the MSA attention, the grid
  // attention) peaks beside the pair too - at these sizes a reallocation a call is nothing
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
// (claude) the 16-bit Hopper planes' rows a multiple of 128 bytes: the contraction itself stays at (n + 15) / 16 * 16
// (triangleContractM) and only its row stride widens - cuBLASLt's same tile reads 128-byte-aligned rows 3.5% faster
// (GH200, 128 planes, sustained: m 1008 508 -> 490 us at ld 1024, m 1200 823 -> 794 at 1216, m 800 258 -> 252 at 832;
// 1408 is aligned already). tin90 / tout90 see a wider padded plane (+1.3-1.6% rows of tin90). AF3_TRI16_LD=0: as before
inline bool triangle16Ld() {
  static const bool on = !(getenv("AF3_TRI16_LD") && !atoi(getenv("AF3_TRI16_LD")));
  return on && hopperKernels() && !fp8TriHopper() && !fp8Tensor();
}
// ...and the 8-bit planes (e4m3 operands, a bf16 product): rows to a multiple of 128 elements where it was measured to pay -
// 1200 (1200 -> 1280) and 800 (800 -> 896), tin90 running no column tiles past the last real column (AF3_TIN_LCOLS). GH200, 128 planes, tile 29: m 1200 581 -> 541 us at 1280; the fold (ABBA 2 x 2, same bytes):
// 1200 8b 7213.8 -> 7165.9 ms, while 800 -> 896 lost +6.2 ms (tin90 covers the wider plane: +12% rows there) and 608 -> 640
// was flat. AF3_TRI8_LD=0: none; =g: every 8-bit plane from 512 tokens to a multiple of g elements; -2 / -3: see below
inline int triangle8LdGran() {
  static const int g = getenv("AF3_TRI8_LD") ? atoi(getenv("AF3_TRI8_LD")) : -1;
  return g;
}
inline int trianglePlaneM(int n);
inline int triangleContractM(int n) { return trianglePlaneM(n); }
inline int trianglePlaneSize(int n, int C = 0) {      // (C: the pair channels where the caller knows them)
  const int m = trianglePlaneM(n);
  if (n >= 640 && triangle16Ld() && (m * 2) % 128) return (m + 63) / 64 * 64;
  const int g = triangle8LdGran();
  if (g != 0 && n >= 512 && hopperKernels() && fp8TriHopper()) {
    if (g > 0) return (m + g - 1) / g * g;
    if (m == 1200) return 1280;
    if (m == 800) return 896;      // (with tin90's column tiles capped at the last real column - AF3_TIN_LCOLS: 800 8b -10.4 ms)
    // (608 -> 640 at 128 channels only, where the contraction keeps its logical 608 (mC) and reads 128-B-aligned rows: GH200
    // 600 8a 1552.8 -> 1545.2 ms, 8p 1767.8 -> 1763.6, SXM 8a -2.8 / 8p -1.6 ms, same bytes. Not at 256 channels, where the
    // contraction would grow to 640 in all three dimensions)
    if (m == 608 && C == 128) return 640;
    // (claude q260-q262, off the benchmark grid: an 8-bit plane at 128 channels whose rows are not a multiple of 32 bytes is
    // widened to a multiple of 64 - GH200 single-sequence crops, R2 S1, ABBA, 2-pass trunk ms, same bytes: 560 (560 -> 576) 249.1
    // -> 245.2; 650 (656 -> 704) 392.1 -> 373.8; 900 (912 -> 960) 694.8 -> 681.9; 1100 (1104 -> 1152) 1028.7 -> 990.3; 1250 (1264 ->
    // 1280) 1259.4 -> 1215.2; 1350 (1360 -> 1408) 1712.9 -> 1645.2. Of the rows that are already a multiple of 32 bytes, 520
    // widened changed bytes and 1050 / 1300 were level: those stay (850 is taken by the class below). The seven benchmark
    // lengths' planes are multiples of 32 or exact picks above: unchanged. AF3_TRI8_LD=-2: the three exact picks only, as before)
    if (C == 128 && (g == -1 || g == -3) && (m % 32) != 0) return (m + 63) / 64 * 64;
    // (fable #904c, off the benchmark grid, with claude: a width 32 short of a multiple of 128 goes up to it, the class of the
    // three exact picks (800 -> 896, 1200 -> 1280, 608 -> 640). GH200 #2, 8a2 R10 S1 4 steps, single-sequence crops, 4
    // alternating pairs, warm fold, same bytes in every cell: 725 tokens (736 -> 768) -0.21%, 850 and 855 (864 -> 896) -0.63% /
    // -0.86%, 980 (992 -> 1024) -0.72%, 1110 (1120 -> 1152) -1.12%, 1240 (1248 -> 1280) -0.44%, 1365 (1376 -> 1408) -0.51%.
    // A width 32 short of an ODD multiple of 64 is not taken: 928 -> 960 +0.03%, 1056 -> 1088 +0.21% / -0.03%, 1184 -> 1216
    // -0.20%, 1312 -> 1344 -0.28%, 672 -> 704 -0.05%; nor is anything under 736 (544 -> 576 changed bytes and lost 0.46%).
    // Only the widths that were timed, 736..1376: above, the wider planes are memory nobody measured (at 1376 tokens the
    // three planes grow by 43.5 MiB, 4.7%; at 736 by 23.5 MiB, 8.9%). 128 channels only, as the lines above. No benchmark
    // width is in the class. AF3_TRI8_LD=-3: without this class, the rest as today)
    if (C == 128 && g == -1 && m >= 736 && m <= 1376 && (m % 128) == 96) return m + 32;
  }
  return m;
}
inline int trianglePlaneM(int n) {
  int np8 = (n + 15) / 16 * 16;
  {
    static const bool lp32 = !(getenv("AF3_LP32") && !atoi(getenv("AF3_LP32")));
    static const int faster32[] = { 272, 304, 400, 432, 528, 624, 688, 752, 784, 816, 848, 880, 976, 1008 };
    if (lp32 && fp8TriHopper())
      for (int v : faster32) if (v == np8) { np8 += 16; break; }
  }
  return np8;
}

// The 16-bit path uses ESMFold2's Hopper kernels without the intermediate
// gate tensor. A padded square grid can transpose the incoming operands
// on load, so both directions contract with the same GEMM layout.
inline bool hopperTriangle16(int n) {
  return PAIR16 && !fp8TriHopper() && tri90::use(n) && tri90::smCount() >= 114;
}
inline void triangle256Bf16(float* pair, const float* mask, int n, int np, const std::string& pre,
                            bool outgoing, float alpha, float* residual, float* output = nullptr) {
  constexpr int C = tri90::CZ;
  const size_t plane = (size_t)np * np;
  auto* a = scratch<__nv_bfloat16>("tri.abf", 2 * plane * C);
  auto* b = a + plane * C;
  auto* prod = scratch<__nv_bfloat16>("tri.pbf", plane * C);
  const bool transpose = !outgoing && np != n;
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", a, nullptr, n, np, transpose);
  if (np == n) {
    triContractBf16(outgoing, np, plane, C, alpha, a, b, prod);
  } else {
    const int le = (n + 7) / 8 * 8;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, transpose ? a : b, np, plane,
              transpose ? b : a, np, plane, prod, np, plane, C);
  }
  tri90::triOutGated(prod, pair, n, np, pre + ".", residual, output);
}

// For the first update of a parallel block, read the residual from the input
// but store the result in a different buffer. Later updates add in place there.
inline void triangle256(float* pair, const float* mask, int n, int np8, const std::string& pre, bool outgoing,
                        __nv_bfloat16* pb, float* residual, float* output = nullptr) {
  constexpr int C = tri90::CZ;
  const size_t cs8 = (size_t)np8 * np8;
  uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * cs8 * C);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", ab8, nullptr, n, np8, !outgoing, true);
  if (outgoing) triContractTN(np8, cs8, C, 1.f, ab8, ab8 + cs8 * C, pb, true);
  else triContractTN(np8, cs8, C, 1.f, ab8 + cs8 * C, ab8, pb, true);
  tri90::triOutGated(pb, pair, n, np8, pre + ".", residual, output);
}

template <class T>
void triangle(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
              bool divideByLength) {
  if (MASK_ALL_ONES) mask = nullptr;     // every token real: the mask multiplies by one - skipped, in both paths
  size_t pairs = (size_t)n * n;
  // the hidden width H: the projection's 2H columns over two - C in every model but one, Protenix v1's (Helico's) template
  // stack, whose triangle is 128 wide on a 64-channel pair (protenix2's, v2, is 64). Every fused and blocked form below
  // assumes H == C, so a wider triangle takes the unfused form - a 64-channel template stack's own already
  const int HW = (int)(lenW(pre + ".projection") / (2 * (size_t)C));
  if ((size_t)2 * HW * C != lenW(pre + ".projection") || HW <= 0) {
    fprintf(stderr, "%s.projection has %zu elements, not C %d x 2H\n", pre.c_str(), lenW(pre + ".projection"), C); lfExit(1);
  }
  if (HW != C && (mg::splitting(pair) || TIGHT_STACK)) {
    fprintf(stderr, "%s: a triangle %d wide on a %d-channel pair runs unsharded and with room only\n", pre.c_str(), HW, C); lfExit(1);
  }
  // (LNH, trunk.cuh: the block before's single-track logits armed for tin90's first call here - made now unless this call surely
  // reaches tin90::run / run16, which take them or make them themselves before anything writes the pair)
  if (tin90::LNH.want) {
    const bool route = outgoing && std::is_same_v<T, half> && HW == C && C == 128 && PAIR16 && into(pair) == pair && hopperKernels() &&
                       n >= FUSED_WIDE_MIN_TOKENS && n >= h90TriMin() && !TIGHT_STACK && !mg::splitting(pair) && !shortPair(pairs, C) &&
                       (fp8TriHopper() || !fp8Tensor());
    if (!route) tin90::lnhStandalone();
  }
  // a, b and their product live in a PADDED np x np space per channel, np a multiple of 8, the
  // padding zero: the contraction is unchanged and cuBLAS's GEMM runs twice as fast on an aligned
  // size (1044: 5.4 against 2.7 ms the pair of them; 522 the same). A multiple of 8 is enough for
  // the GEMM, and 32 padded the fused kernels' rows too (68 tokens: 96^2 against 72^2): trunk
  // 76.6 -> 72.3 ms at 68 tokens, 442 -> 438 at 261, 1617 -> 1606 at 522, flat at 150 and 1044
  // (from 640 tokens a multiple of 16: cuBLAS's batched bf16 kernel is 6-16% slower on an odd multiple of 8 - 1,048: 1.49 / 1.86 ms the
  // two directions against 1.33 / 1.44 at 1,056 - and below 640 the wider planes cost the fused kernels more than that returns:
  // AlphaFold 3's trunk, 11 passes, 10,563 -> 10,436 ms at 901 tokens, 15,779 -> 15,542 at 1,044; +0.5% at 390-450 were it taken there)
  int np = n >= 640 ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  size_t cs = (size_t)np * np;
  // on a card short of room, in blocks of the output (triangleBlocked): no whole a, product or
  // LayerNorm'd plane - whichever kernels the device would otherwise run
  // (blocking costs time - a fifth of a trunk at 2096 tokens - so only where the whole form's operands,
  // product and gate, five planes, would not fit with room to spare)
  // (whichever form runs gives back the other's buffers first: scratch outlives the call, so a whole form
  // taken while there was room would otherwise sit beside the blocks of the next call, which had none)
  if (HW == C && (shortPair(pairs, C) || TIGHT_STACK || mg::splitting(pair))) {
    // (TIGHT_STACK: a narrower stack - the template's 64 channels - on a trunk short of room, where its own pair is
    // under the threshold but the card is not: its whole form, 1.5 GB at 1530 tokens, was what ran out)
    // (multi-GPU: the blocked form, whose blocks the ranks share)
    // (claude #208: the five bf16 planes are the fused half route's; the float path below - --exact - holds a, b and the
    // product in f32, 3 planes of cs x HW x 4, and the LayerNorm'd pair, pairs x C x 4: 4.05 GB at 1,400 tokens against
    // the 2.54 asked, which let a 16 GB budget's warm fold take the whole form and run out in the centring's chunks after
    // it (tri.pgWhole, below, asks those). Asked only past the two guards, as before)
    if (TIGHT_STACK || mg::splitting(pair) ||
        !(std::is_same_v<T, float>
              ? lever("tri.whole", 3 * cs * HW * 4 + pairs * (size_t)C * 4, { "tri.a", "tri.b", "tri.prod", "tri.norm" })
              : lever("tri.whole", 5 * cs * C * 2, { "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.pbf", "tri.t2whole" }))) {
      releaseScratch({ "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.pbf", "tri.t2whole" });
      triangleBlocked<T>(pair, mask, n, C, pre, outgoing, divideByLength, np);
      return;
    }
    releaseScratch({ "trib." });
  }
  std::string pg = projectionGate(pre, C, HW);
  T *a = nullptr, *b = nullptr;
  float* prod = nullptr;          // f32: in f16 the contraction (a sum over n of products) overflows
  auto buffers = [&](bool writesPad = false) {
    a = scratch<T>("tri.a", cs * HW); b = scratch<T>("tri.b", cs * HW); prod = scratch<float>("tri.prod", cs * HW);
    if (np != n && !writesPad) {  // the padding is written by nothing here unless triGateK covers cs
      CK(cudaMemsetAsync(a, 0, cs * HW * sizeof(T), STREAM)); CK(cudaMemsetAsync(b, 0, cs * HW * sizeof(T), STREAM));
    }
  };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  auto contract = [&]() {         // one n x n GEMM per channel: outgoing P = A B^T, incoming P = B^T A
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &alpha, b, cudaType<T>(), np,
        cs, a, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, &alpha, a, cudaType<T>(), np,
        cs, b, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
  };
  if constexpr (std::is_same_v<T, half>) {
    // 🔴 AT 128 CHANNELS THE STREAMING KERNELS BEAT THE NARROW ONES on an SM with an A100's shared memory: the input
    // kernel at two row tiles a warp, and the output kernel streaming its weight 16 columns a stage (four blocks an SM)
    // where triOutPK holds the whole 128 x 128 weight (one block an SM, 255 registers, the tensor pipe at 10%). The
    // triangle's kernels 339 -> 313 ms at 494 tokens, the trunk -1.6% there and -1% at 261; 5CAJ with its alignment
    // 1.970 -> 1.967 A, self-templated 0.206 -> 0.207, boltz2/rf3/openbind0 within rounding. ...and on a part with
    // ~100 KB an SM too, measured on Colab's RTX PRO 6000 (sm_120): the triangle's two kernels 742 -> 615 ms of a
    // 988-token fold, the trunk 3185 -> 3063 ms, and -1% of a 2,964-token pass. A T4 (64 KB) keeps the narrow ones; an
    // L4 (100 KB) takes the streaming ones, unmeasured
    static const bool wide128 = [] {
      int dev, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return perSm >= 96 * 1024 && bf16Tensor();
    }();
    bool narrowFused = C == 128 && !wide128 && triFusedFits<__nv_bfloat16>();
    // (384 and 512 channels - OpenDDE, IntelliFold-2 - too: their unfused triangle was the LN, a [C, 4C] GEMM, the gate,
    // the centre norm, two GEMMs and a gated add)
    // (opus: and the template stack's 64-channel triangle on Hopper - its LN, projection, gate and gating linear one kernel and the
    // centre norm, output projection, gate and residual another, against the LN, a GEMM, the gate kernel, the centre norm, two GEMMs
    // and the gated add. Its planes bf16 in both modes (no new 8-bit site). GH200 trunk ms, 2 rounds: 261 8b -0.8/-1.4, 16b -1.4/-1.2;
    // 522 8b -2.2/-6.9, 16b -11.6/-2.8; 5CAJ pLDDT 95.39 -> 95.49 (8b), 95.40 -> 95.41 (16b). AF3_TRI64_WIDE=0: the unfused path)
    static const bool tri64Wide = !(getenv("AF3_TRI64_WIDE") && !atoi(getenv("AF3_TRI64_WIDE")));
    bool wide = HW == C && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512 || (C == 128 && !narrowFused) ||
                            (C == 64 && tri64Wide && hopperKernels())) && fitsSmem(wideTriFitsSmem(C));
    if (n >= FUSED_WIDE_MIN_TOKENS && wide) {
      // LN, the projection, the gate and the gating linear in one kernel (writing the padding), the f16
      // contraction into f32, then the centre norm, the output projection, the gate and the residual
      // FP8 operands where the card has FP8 tensor instructions (fp8Tensor, at 128 and 256 channels): both directions in
      // the outgoing layout - the incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3
      // GEMM into the bf16 product, on a plane padded to 16 (an FP8 GEMM's leading dimensions)
      // (a Hopper card past 256 channels - OpenDDE's 384, IntelliFold-2's and OpenDDE-v2's 512: the e4m3 planes cost triInGemmK
      // more than the FP8 contraction gives back, so the bf16 planes and f16 contraction there; AF3_WIDE_FP8=1 restores FP8)
      static const bool wideFp8 = getenv("AF3_WIDE_FP8") && atoi(getenv("AF3_WIDE_FP8"));
      const bool f8 = C != 64 && bf16Tensor() && (fp8Tensor() || fp8TriHopper()) && !(fp8TriHopper() && C > 256 && !wideFp8);
      // (...a Hopper card: to the next 32 at the padded sizes where cuBLASLt's FP8 contraction is 7%+ faster there than on the
      // odd 16 below - ef2/src/trunk.cuh's table, the same sizes at 128 planes as at 256 (us a call, 128: 272 20 / 288 18, 304
      // 25 / 320 21, 528 81 / 544 65, 688 151 / 704 105). AF3_LP32=0 for 16)
      const int np8 = trianglePlaneSize(n, C);
      const size_t cs8 = (size_t)np8 * np8;
      if (C == tri90::CZ && hopperTriangle16(n)) {
        triangle256Bf16(pair, mask, n, np8, pre, outgoing, alpha, into(pair));
        return;
      }
      if (f8) {
        using F8 = __nv_fp8_e4m3;
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs8 * C);
        // (a Hopper card at 256 channels: ESMFold2's kernels - ef2/src/triin90.cuh, pair90.cuh - the planes e4m3 in one allocation, the
        // output kernel making the gate itself; as ef2/src/trunk.cuh calls them)
        // (a GH200, trunk ms warm: Protenix-2 301 -> 246 at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ
        // with its alignment, the old kernels against these: Protenix-2 pLDDT 94.90 / 94.89 and 0.04 A apart, Chai-1 93.76 / 93.77
        // and 0.04 A)
        if (C == tri90::CZ && PAIR16 && fp8TriHopper() && tri90::use(n)) {      // (chai-1's parallel update: the residual into(pair))
          triangle256(pair, mask, n, np8, pre, outgoing, pb, into(pair));
          return;
        }
        F8* a8 = scratch<F8>("tri.a8", cs8 * C); F8* b8 = scratch<F8>("tri.b8", cs8 * C);
        const bool skipGtTin8 = outgoing && gout90::FUSE_TIN8.done &&
                                gout90::FUSE_TIN8.L == n && gout90::FUSE_TIN8.Lp == np8 &&
                                !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        F8* inA8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.a8) : a8;
        F8* inB8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.b8) : b8;
        if (outgoing) gout90::FUSE_TIN8 = {};
        const bool skipTin8 = (!outgoing && tout90::FUSE_TIN8.done &&
                               tout90::FUSE_TIN8.a8 == (uint8_t*)a8 && tout90::FUSE_TIN8.b8 == (uint8_t*)b8) || skipGtTin8;
        if (!outgoing) tout90::FUSE_TIN8 = {};
        if (skipGtTin8 && tin90::LNH.want) tin90::lnhStandalone();
        // (fable #727: tin90::run sits in the condition below, so its int8 writer is armed here, on the site's predicate; the
        // block checks it against p8Slot's. I8OUT is cleared on both ways out)
        const int i8Early = (C == 128 && tci8::foldOn()) ? triP8Slot(pre, outgoing) : -1;
        tin90::I8OUT = {};
        if (tci8::site(i8Early) && !skipTin8 && !tci8::convOnly()) { tin90::I8OUT.a = tci8::scaleA(i8Early); tin90::I8OUT.b = tci8::scaleB(i8Early); }
        // (a Hopper card at 128 channels: tin90 without t2 + tout90::runGated - eliminates the t2 write & read)
        if (C == 128 && PAIR16 && fp8TriHopper() && into(pair) == pair &&
            (skipTin8 || tin90::run(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), nullptr, (uint8_t*)a8, (uint8_t*)b8, nullptr, n, np8, !outgoing))) {
          const bool tinI8 = tin90::I8OUT.ran, tinAble = skipTin8 || tin90::I8OUT.able;
          tin90::I8OUT = {};
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : 0;    // (the padded row stride: trianglePlaneSize)
          tout90::E8_WANT = true;      // (E8, tout90.cuh: the 8-bit triangle's Wo / Wg in e4m3 under --approx)
          const bool fuseTin8 = outgoing && tout90::canFuseTin8(n, np8, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"));
          const int p8ModeCfg = triP8Mode();
          const bool p8ConsumerOk = fuseTin8 || tout90::canProdP8Gin(n, np8);
          const int p8Slot = (p8ModeCfg > 0 && triP8().inTrunk && n >= 384 && p8ConsumerOk &&
                              lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)
                             ? triP8Slot(pre, outgoing) : -1;
          int p8Step = 0;
          if (p8Slot >= 0) {
            if (triP8().pass == 0) p8Step = 1;
            else if (triP8().pass0Ran[p8Slot]) p8Step = 2;
          }
          const bool p8WithAmax = (p8ModeCfg == 1);
          const void* cA = (outgoing && !fuseTin8) ? (const void*)inA8 : (const void*)inB8;
          const void* cB = (outgoing && !fuseTin8) ? (const void*)inB8 : (const void*)inA8;
          if (!outgoing) tin90::stLateIs(6);
          // (fable #727, AF3_TC_I8: from pass 2 the planes and the product of a measured site are int8 - tricontract.cuh, tci8. One
          // predicate, tci8::site; where no int8 writer / reader is armed tci8 converts in place around the e4m3 kernels)
          const bool i8Now = p8Step == 2 && tci8::site(p8Slot);
          // (readers: the fused kernel of an outgoing site reads its int8 product and writes the INCOMING site's planes as int8 -
          // the predicate holds for both sites of a block or neither; any other site has the plain int8 reader. Writers: tin90
          // (armed above) or that fused kernel. Planes that are int8 at a site that is not would be read as e4m3: loud exit)
          const bool i8Fused = i8Now && fuseTin8 && !tci8::convOnly();
          const bool i8Reader = i8Now && !fuseTin8 && !tci8::convOnly();
          const bool i8Given = tci8::foldOn() && tci8::takePlanes(triP8Slot(pre, outgoing));
          const bool i8Planes = tinI8 || (i8Given && skipTin8);
          if ((tinI8 || i8Given) && !(i8Now && i8Planes)) { fprintf(stderr, "AF3_TC_I8: int8 planes at a site that is not int8 (n=%d slot=%d)\n", n, p8Slot); lfExit(1); }
          if (i8Now) {
            tci8::contract(np8, cs8, C, cA, cB, inA8, inB8, pb, mC, p8Slot, !i8Planes, !(i8Fused || i8Reader));
          } else if (p8Step == 2) {
            if (!triContractTN8Scaled(np8, cs8, C, alpha, cA, cB, reinterpret_cast<uint8_t*>(pb), mC, p8Slot, p8WithAmax, false, n)) {
              p8Step = 0;
              triContractTN(np8, cs8, C, alpha, cA, cB, pb, true, n, false, mC);
            } else tci8::measure(np8, cs8, C, n, inA8, inB8, pb, p8Slot, alpha);     // (pass 1 only, and only with a plan)
          } else {
            if (p8Step == 1 && !triContractTN8Scaled(np8, cs8, C, alpha, cA, cB, reinterpret_cast<uint8_t*>(pb), mC, p8Slot, p8WithAmax, true, n)) p8Step = 0;
            if (p8Step == 1) tci8::warm(np8, cs8, C, mC, p8Slot, n);
            triContractTN(np8, cs8, C, alpha, cA, cB, pb, true, n, false, mC);
          }
          if (!outgoing) tin90::stLateIs(5);
          if (fuseTin8) {
            tout90::FUSE_TIN8.a8 = (uint8_t*)a8; tout90::FUSE_TIN8.b8 = (uint8_t*)b8;
          }
          if (p8Step == 1)      tout90::PROD_P8 = { 1, triP8().dAmax + p8Slot, nullptr, false };
          else if (i8Fused)     tout90::PROD_P8 = { 3, nullptr, triP8().dEpsScaled + p8Slot, false,
                                                   tci8::scaleA(p8Slot + 1), tci8::scaleB(p8Slot + 1), tci8::rangeD(p8Slot) };
          else if (i8Reader)    tout90::PROD_P8 = { 3, nullptr, triP8().dEpsScaled + p8Slot, false, nullptr, nullptr, tci8::rangeD(p8Slot) };
          else if (p8Step == 2) tout90::PROD_P8 = { 2, nullptr, triP8().dEpsScaled + p8Slot, false };
          else                  tout90::PROD_P8 = {};
          tout90::runGated(true, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                           W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                           Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8);
          const bool p8Ran = tout90::PROD_P8.ran;
          if (p8Step == 2) tci8::learn(p8Slot, tinAble, tout90::PROD_P8.i8Able);     // (pass 1 only)
          tout90::PROD_P8 = {};
          tout90::E8_WANT = false;
          if (p8Step == 1 && p8Ran) triP8().pass0Ran[p8Slot] = true;
          if (i8Fused && p8Ran) tci8::gavePlanes(p8Slot + 1);
          if (p8Step == 2 && !p8Ran) {
            fprintf(stderr, "AF3_TRI_P8: E4M3 prod consumer did not run (n=%d np=%d slot=%d)\n", n, np8, p8Slot);
            lfExit(1);
          }
          if (fuseTin8 && !tout90::FUSE_TIN8.done) {
            fprintf(stderr, "tout90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
        tin90::I8OUT = {};
        half* t2 = scratch<half>("tri.t2whole", cs8 * C);
        RectMap rm; rm.T = !outgoing;
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (a B200: pair_tc5.cuh's triInTc where it takes this form)
          const bool tcIn = CC == 128 &&
            ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                            Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing);
          // (an FP8 card: the input kernel itself on e4m3 MMAs, fp8host.cuh - triIn256K's form at 128 channels, half its
          // fragments and stage bytes; the f16-MMA kernels where that form does not apply)
          // ...writing the output gate t2 e4m3 as well (half the bytes the output kernel, at the memory, reads back: AF2's
          // triangleOutK 81 -> 66 ms at 522 residues on the same card)
          // (in t2's own buffer, which is twice the bytes an e4m3 gate wants: no second allocation, and the next call's
          // f16 path finds it at its own size)
          const bool t28 = !tcIn && CC == 128 && f8a::triIn8Applies(C);
          __nv_fp8_e4m3* t2q = t28 ? reinterpret_cast<__nv_fp8_e4m3*>(t2) : nullptr;
          const bool in8 = t28 &&
            f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pair, mask,
                        (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C);
          // (a Hopper card: tin90.cuh - the planes e4m3, the gate f16)
          const bool in90 = !tcIn && !in8 && CC == 128 &&
            tin90::run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                       Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, !outgoing);
          if (!tcIn && !in8 && !in90 && !triInGemm<CC, F8>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, a8, b8, t2, n, np8, cs8, !outgoing)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, F8, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs8 + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a8, b8, t2, n, np8, cs8, nullptr, rm));
            });
          }
          // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with the transposed operands, sum_k b'[i][k] a'[j][k])
          if (outgoing) triContractTN(np8, cs8, C, alpha, a8, b8, pb, f8);
          else triContractTN(np8, cs8, C, alpha, b8, a8, pb, f8);
          if (in8) triangleOutRun<CC, WO, __nv_bfloat16, __nv_fp8_e4m3>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                        Wh(pre + ".outputProjection"), t2q, into(pair), n, np8);
          else triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                     Wh(pre + ".outputProjection"), t2, into(pair), n, np8);
        });
        return;
      }
      // Form BF16 planes directly and compute the gate with the output to avoid storing t2.
      if (C == 128 && PAIR16 && bf16Tensor() && into(pair) == pair && hopperKernels() && n >= h90TriMin()) {
        __nv_bfloat16* a16 = scratch<__nv_bfloat16>("tri.abf16", cs8 * C);
        __nv_bfloat16* b16 = scratch<__nv_bfloat16>("tri.bbf16", cs8 * C);
        const bool skipTin = !outgoing && tout90::FUSE_TIN16.done && tout90::FUSE_TIN16.a16 == a16 && tout90::FUSE_TIN16.b16 == b16;
        if (!outgoing) tout90::FUSE_TIN16 = {};
        // (AF3_TRI_HALF, default on: tin90 writes a and b as f16 and the contraction multiplies f16 x f16 into f32 - 11-bit operands
        // where bf16 had 8, and none of tin's f16 -> bf16 packs. Asked only where the contraction's ring will read them and no
        // fused toutg+tin writes the next pair of planes in bf16; what the contraction is told is what tin says it WROTE.)
        static const bool halfEnv = !(getenv("AF3_TRI_HALF") && !atoi(getenv("AF3_TRI_HALF")));
        const bool wantHalf = halfEnv && !skipTin && !tout90::FUSE_TIN16.want && tc16::halfOk(np8, np8);
        bool wroteHalf = false;
        if (skipTin || tin90::run16(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), a16, b16, n, np8, !outgoing, wantHalf, &wroteHalf)) {
          const bool fuseTin = outgoing && tout90::canFuseTin16(n, np8);
          // (AF3_TRI_INPLACE, default on: the product over the contraction's first operand - a for outgoing, b for incoming -
          // which it reads a row block at a time before storing that block; neither plane is read again on this route. Saves
          // the 74 -> 55 MB L2 cycle at 261 16-bit (Fable). Never with the fused toutg+tin, which writes the NEXT planes while
          // reading this product; tc16::inPlaceOk is the contraction's own test that its ring kernel will run.)
          static const bool inplEnv = !(getenv("AF3_TRI_INPLACE") && !atoi(getenv("AF3_TRI_INPLACE")));
          const bool inpl = inplEnv && !fuseTin && tc16::inPlaceOk(np8, np8);
          __nv_bfloat16* pb16 = inpl ? (outgoing ? a16 : b16) : scratch<__nv_bfloat16>("tri.pbf", cs8 * C);
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : 0;    // (the padded row stride: trianglePlaneSize)
          // (16a2 pb8, AF3_TRI16_PB8: 0=off, 1=default Incoming+Outgoing L=384..624 (3*BN), 2=Incoming only L=384..624)
          static const int pb8Cfg = getenv("AF3_TRI16_PB8") ? atoi(getenv("AF3_TRI16_PB8")) : 1;
          struct Tri16P8State {
            float *dAmax = nullptr, *dScale = nullptr, *dEpsScaled = nullptr;
            bool pass0Ran[TriP8State::MAX_SLOTS] = {};
            int lastPass = -1;
            bool scalesUpdated = false;
            void ensure() {
              if (!dAmax) {
                CK(cudaMalloc(&dAmax, TriP8State::MAX_SLOTS * sizeof(float)));
                CK(cudaMalloc(&dScale, TriP8State::MAX_SLOTS * sizeof(float)));
                CK(cudaMalloc(&dEpsScaled, TriP8State::MAX_SLOTS * sizeof(float)));
                CK(cudaMemset(dAmax, 0, TriP8State::MAX_SLOTS * sizeof(float)));
                float ones[TriP8State::MAX_SLOTS], eps[TriP8State::MAX_SLOTS];
                for (int i = 0; i < TriP8State::MAX_SLOTS; ++i) { ones[i] = 1.f; eps[i] = 1e-5f; }
                CK(cudaMemcpy(dScale, ones, sizeof(ones), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dEpsScaled, eps, sizeof(eps), cudaMemcpyHostToDevice));
              }
            }
            void reset(int pass) {
              for (int i = 0; i < TriP8State::MAX_SLOTS; ++i) pass0Ran[i] = false;
              scalesUpdated = false;
              lastPass = pass;
              if (pass == 0 && dAmax) CK(cudaMemsetAsync(dAmax, 0, TriP8State::MAX_SLOTS * sizeof(float), STREAM));
            }
          };
          static LF_TLS Tri16P8State st16;
          const int curPass = triP8().pass;
          if (pb8Cfg > 0 && !fp8TriHopper() && !fp8Tensor()) {
            if (curPass == 0 && st16.lastPass != 0) st16.reset(0);
            else if (curPass > 0 && (st16.lastPass < 0 || curPass < st16.lastPass)) st16.reset(curPass);
          }
          const bool pb8SideOk = !outgoing
            ? tout90::canProdP8Gin16(n, np8)
            : (pb8Cfg == 1 && (fuseTin ? tout90::canProdP8Tin16(n, np8) : tout90::canProdP8Tout16(n, np8)));
          const int pb8Slot = (pb8Cfg > 0 && !fp8TriHopper() && !fp8Tensor() && n >= 384 && n <= 640 && !wroteHalf && !inpl &&
                               lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                               pb8SideOk && ctr4s::pb8Applies(np8, n))
                              ? triP8Slot(pre, outgoing) : -1;
          if (pb8Slot < 0 && curPass == 0 && pb8Cfg > 0 && !fp8TriHopper() && !fp8Tensor()) {
            const int s = triP8Slot(pre, outgoing);
            if (s >= 0) st16.pass0Ran[s] = false;
          }
          int pb8Step = 0;
          if (pb8Slot >= 0) {
            if (curPass == 0) {
              st16.ensure();
              if (st16.pass0Ran[pb8Slot]) st16.reset(0);
              pb8Step = 1;
            } else if (st16.dAmax) {
              if (!st16.scalesUpdated) {
                triP8UpdateScalesK<<<1, TriP8State::MAX_SLOTS, 0, STREAM>>>(st16.dAmax, st16.dScale, st16.dEpsScaled, TriP8State::MAX_SLOTS, 8.f);
                st16.scalesUpdated = true;
              }
              st16.lastPass = curPass;
              if (st16.pass0Ran[pb8Slot]) pb8Step = 2;
            }
          }
          const __nv_bfloat16* cA16 = (outgoing && !fuseTin) ? a16 : b16;
          const __nv_bfloat16* cB16 = (outgoing && !fuseTin) ? b16 : a16;
          if (!outgoing) tin90::stLateIs(6);
          if (pb8Step == 2) {
            if (!ctr4s::contractPb8(np8, n, cs8, C, alpha, cA16, cB16, reinterpret_cast<uint8_t*>(pb16),
                                    st16.dScale + pb8Slot, fl90::pvOvfPtr(), 0)) {
              pb8Step = 0;
              triContractTN(np8, cs8, C, alpha, cA16, cB16, pb16, false, 0, wroteHalf, mC);
            } else {
              fl90::PV_HACC_USED = true;
            }
          } else {
            triContractTN(np8, cs8, C, alpha, cA16, cB16, pb16, false, 0, wroteHalf, mC);
          }
          if (!outgoing) tin90::stLateIs(5);
          if (fuseTin) {
            tout90::FUSE_TIN16.a16 = a16; tout90::FUSE_TIN16.b16 = b16;
          }
          if (pb8Step == 1)      tout90::PROD_P8 = { 1, st16.dAmax + pb8Slot, nullptr, false };
          else if (pb8Step == 2) tout90::PROD_P8 = { 2, nullptr, st16.dEpsScaled + pb8Slot, false };
          else                   tout90::PROD_P8 = {};
          if (!tout90::runGated(true, pb16, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8)) {
            tout90::PROD_P8 = {};
            fprintf(stderr, "tin90::run16 ran and tout90::runGated did not\n"); lfExit(1);
          }
          const bool pb8Ran = tout90::PROD_P8.ran;
          tout90::PROD_P8 = {};
          if (pb8Step == 1 && pb8Ran) st16.pass0Ran[pb8Slot] = true;
          if (pb8Step == 2 && !pb8Ran) {
            fprintf(stderr, "AF3_TRI16_PB8: E4M3 prod consumer did not run (n=%d np=%d slot=%d outgoing=%d)\n", n, np8, pb8Slot, (int)outgoing);
            lfExit(1);
          }
          if (fuseTin && !tout90::FUSE_TIN16.done) {
            fprintf(stderr, "tout90::FUSE_TIN16 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
      }
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      if (bf16Tensor()) {
        // as the 128-channel path: a, b and the product in bf16, the product half the bytes both ways
        __nv_bfloat16* ab = scratch<__nv_bfloat16>("tri.abf", cs * C);
        __nv_bfloat16* bb = scratch<__nv_bfloat16>("tri.bbf", cs * C);
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs * C);
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (the GEMM-shaped input kernel where this device has its shared memory; else triIn256K)
          if (!triInGemm<CC, __nv_bfloat16>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                           pre, ab, bb, t2, n, np, cs)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            if (!(C == 128 && triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr)))
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, __nv_bfloat16, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, RectMap{}));
            });
          }
          triContractBf16(outgoing, np, cs, C, alpha, ab, bb, pb);
          triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                Wh(pre + ".outputProjection"), t2, into(pair), n, np);
        });
        return;
      }
      const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      a = scratch<T>("tri.a", cs * C); b = scratch<T>("tri.b", cs * C); prod = scratch<float>("tri.prod", cs * C);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value, WO = 4;
        wideWarps<CC>(C, [&](auto warps) {
          constexpr int WI = decltype(warps)::value;
          WITH_PAIR_T(
            static LF_TLS bool attr = false;
            constexpr auto kern = triIn256For<CC, WI, half, PT>();
            if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
            kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
              pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr, RectMap{}));
        });
        contract();
        triangleOutRun<CC, WO>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), t2, into(pair), n, np);
      });
      return;
    }
    if (HW == C && C == 128 && triFusedFits<__nv_bfloat16>()) {   // see fusedtriangle.cuh
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      // a, b and the contraction's product in bf16: f32's range at half the bytes (f16's
      // range is what overflowed), AF3's own activation precision
      __nv_bfloat16* ab = scratch<__nv_bfloat16>("tri.abf", cs * C);
      __nv_bfloat16* bb = scratch<__nv_bfloat16>("tri.bbf", cs * C);
      __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs * C);
      // (a small pair: the kernels in warp sets, fused256.cuh's triInSets)
      if (!triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                     triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), ab, bb, t2, n, np, cs, nullptr))
        triIn128(pair, mask, pre, pg, ab, bb, t2, n, np, cs);
      triContractBf16(outgoing, np, cs, C, alpha, ab, bb, pb);
      if (!triOutSets(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), nullptr, t2,
                      into(pair), n, np, cs))
        triOut128(pb, pre, t2, into(pair), n, np, cs);
      return;
    }
  }
  size_t rowsPer = std::max<size_t>(1, CHUNK / (4 * HW));
  {   // (as the transition's; on the float path the ask also counts the centring's row chunks that follow it - centred, t1,
      // t2: 0.81 GB at 1,400 tokens - which no lever holds, claude #208)
    const size_t follow = std::is_same_v<T, float> ? std::min<size_t>(pairs, std::max<size_t>(1, CHUNK / std::max(C, HW))) * (HW + 2 * (size_t)C) * sizeof(T) : 0;
    if (pairs > rowsPer && (std::is_same_v<T, float>
                              ? lever("tri.pgWhole", pairs * 4 * HW * sizeof(T) + follow, {"tri.pg", "tri.centred", "tri.t1", "tri.t2"})
                              : lever("tri.pgWhole", pairs * 4 * HW * sizeof(T), {"tri.pg"})))
      rowsPer = pairs;
  }
  buffers(std::is_same_v<T, half> && rowsPer >= pairs && (HW & 31) == 0 && (np & 1) == 0);
  T* norm = scratch<T>("tri.norm", pairs * C);
  T* pgOut = scratch<T>("tri.pg", std::min(rowsPer, pairs) * 4 * HW);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    lnPairRows<T>(pair, r0, norm + r0 * C, rows, C, pre + ".leftNormInputScale", pre + ".leftNormInputOffset");
    linear<T, T>(norm + r0 * C, pgOut, rows, C, 4 * HW, pg);
    if (std::is_same_v<T, half> && r0 == 0 && rows == pairs && (HW & 31) == 0 && (np & 1) == 0) {
      triGateK<T><<<dim3((unsigned)((cs + 63) / 64), (unsigned)(HW / 32)), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    } else {
      unsigned gc = std::is_same_v<T, half> && (HW & 63) == 0 ? (unsigned)(HW / 64) : (unsigned)((HW + 31) / 32);
      triGateK<T><<<dim3((unsigned)((rows + 31) / 32), gc), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    }
  }
  contract();
  rowsPer = std::max<size_t>(1, CHUNK / std::max(C, HW));
  T* centred = scratch<T>("tri.centred", std::min(rowsPer, pairs) * HW);
  T* t1 = scratch<T>("tri.t1", std::min(rowsPer, pairs) * C);
  T* t2 = scratch<T>("tri.t2", std::min(rowsPer, pairs) * C);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    if (fitsSmem((size_t)HW * 33 * 4)) {   // C * 33 floats of shared memory: past the 48 KB default from C = 373 (IntelliFold-2's 512)
      launchCenterNorm<T>(prod, centred, r0, rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    } else {
      centerNormStreamK<T><<<(unsigned)((rows + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, centred, r0,
        rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    }
    linear<T, T>(centred, t1, rows, HW, C, pre + ".outputProjection");
    linear<T, T>(norm + r0 * C, t2, rows, C, C, pre + ".gatingLinear");
    WITH_PAIR_T(
      size_t gw = std::is_same_v<T, half> && !std::is_same_v<PT, float> && ((rows * C) & 7) == 0 ? (rows * C) >> 3
                : std::is_same_v<T, half> && std::is_same_v<PT, float> && ((rows * C) & 3) == 0 ? (rows * C) >> 2 : rows * C;
      gatedAddK<T, PT><<<blocks(gw), 256, 0, STREAM>>>(pairRow(into(pair), r0, C), t1, t2, rows * C));
  }
}

// ---------------------------------------------------------------- transition
#include "fusedtransition.cuh"
#include "glu90.cuh"
#include "glu80.cuh"
template <class T>
// rowsMost: the most rows this call site is ever handed (an MSA's trunk.Smax x tokens) - its whole-rows levers are
// decided against that, so a pass with few rows cannot take room a later pass with more needs elsewhere; NEVER_WHOLE
// for a call site that always takes its rows in chunks
void transition(float* x, size_t rows, int C, int factor, const std::string& pre, T* xnGiven = nullptr, size_t rowsMost = 0) {
  const bool neverWhole = rowsMost == NEVER_WHOLE;
  if (neverWhole) rowsMost = rows;
  // the width is the weight's (OpenDDE's refiner is factor 2 where its trunk is 4)
  (void)factor;
  size_t w1 = lenW(pre + ".transition1");
  if (w1 % (2 * (size_t)C)) { fprintf(stderr, "%s.transition1 has %zu elements, not C %d x 2I\n", pre.c_str(), w1, C); lfExit(1); }
  int I = (int)(w1 / (2 * (size_t)C));
  // (the fused 128-channel kernel adds in place, so not under a redirected residual - nothing parallel is 128 wide)
  // (an FP8 card at 128 channels: the transition on e4m3 MMAs, fp8host.cuh's SwiGLU form, else the f16 fused kernel)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && f8a::transition8(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && fusedTransition(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C == tri90::CZ && (I == tri90::TI || I == 512) && rows >= (size_t)h90Min() * h90Min() && hopperKernels()) {
    // Hopper, C=256, I=1024 (Protenix-2): single fused wgmma SwiGLU kernel (no [rows, 1024] HBM round-trip)
    // (...with its e4m3 up-projection where the card's FP8 forms are on, as ESMFold2 runs it: that form measured FREE there - the
    // same seed 0.07 A from --no-fp8, pLDDT -0.00, dev/ef2.md - and here: Protenix-2 on 5CAJ with its alignment 94.89 with glu90,
    // 94.87 f16, 95.02 e4m3, each within 0.03 A of the first. A GH200, warm trunk: 245 -> 225 (f16) -> 214 ms at 256 tokens,
    // 1,020 -> 944 -> 907 at 512. Chai-1's parallel updates come this way since the kernels took a residual of their own (dst).)
    tri90::transition(x, rows, pre + ".", true, into(x), I);  // (chai-1's parallel update: the residual into(x); its hidden width 512)
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use8(C, I, rows)) {
    // Hopper, a bf16 wide pair with FP8 on: LN->e4m3 + persistent ping-pong wgmma m64n256k32 SwiGLU.
    // Keep the 384-channel gated activation in BF16. Other widths default to E4M3 at x2.
    using B16 = __nv_bfloat16;
    // Align only the chunk limit. TMA masks the final partial tile, so a
    // short last tile can share its launch and down projection with the body.
    const size_t rowsPer = std::max<size_t>(glu90::BM, ((size_t)1 << 29) / I / glu90::BM * glu90::BM);
    const size_t chunk = std::min(rowsPer, rows);
    uint8_t* x8 = scratch<uint8_t>("tr.x8", chunk * C);
    if (glu90::down8On(C)) {
      uint8_t* gated8 = scratch<uint8_t>("tr.gated8", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        bf16PairOnly("a pair GEMM");
        glu90::upDown8(reinterpret_cast<const B16*>(pairRow(x, r0, C)), reinterpret_cast<B16*>(pairRow(into(x), r0, C)),
                       r, C, I, pre, x8, gated8);
      }
    } else {
      B16* gated = scratch<B16>("tr.gatedbf", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        bf16PairOnly("a pair GEMM");
        glu90::up8Bf16(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, x8, gated);
        bf16PairOnly("a pair GEMM");
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use(C, I, rows)) {
    // Hopper, a bf16 pair: the widening as a wgmma GEMM with the LayerNorm folded into it (glu90.cuh), then the second GEMM into the
    // pair as below. Rows a chunk within the same 512M-element budget for the [rows, I] gated activation
    using B16 = __nv_bfloat16;
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>(rows, ((size_t)1 << 29) / I) / glu90::BM * glu90::BM);
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      bf16PairOnly("a pair GEMM");
      glu90::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      bf16PairOnly("a pair GEMM");
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) {
    // 256 channels: LN, the widening and SwiGLU in one kernel (fused256.cuh), then the second GEMM with the
    // residual as its beta - the [rows, 2I] widening never written
    if (!xnGiven && rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS && wideFits(C)) {
      const half* w1t = transitionW1Tiles<false>(Wh(pre + ".transition1"), C, I, 32);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value;
        // whole waves of transitionUpK<CC, WU, NC, XR> inside a 512M-element budget where the card has the room (as ef2's
        // transition256): at 261 tokens (5CAJ) the 32M-element CHUNK/2 budget split each transition into 3 chunks
        // (624 GEMMs a fold), where 512M runs every block unchunked (208 GEMMs; opendde transition2 100.5 -> 70.8 ms
        // and transitionUpK<384> 56.1 -> 45.0 ms, protenix2 transition 70.4 -> 61.6 ms). The room asked for is only what
        // the rows need under that cap, and a short pair takes CHUNK/2; a 144M cap instead cost 988 tokens on the A100
        // (protenix2 trunk 11,457 -> 11,574 ms, opendde 20,663 -> 20,743) with roomFor already guarding long folds.
        // On a 99 KB shared-memory device (Blackwell sm_120, Ada sm_89), C = 512's 8-warp 32-column form (130 KB) does not
        // fit and previously fell back to the unfused 4-pass path (~112 ms/pass = ~450 ms/fold on intellifold2); the 8-warp
        // 16-column 4-round form (96.5 KB) runs on-chip at 72.3 ms/pass and is byte-identical (with FP8 triangle and direct
        // bf16/transposed grid attention, intellifold2 5CAJ trunk on RTX PRO 6000: 1513.6 -> 1292.8 ms cold, 1482.3 -> 1265.7 ms warm).
        auto runUp = [&](auto wuTag, auto ncTag, auto xrTag, auto mbTag) {
          constexpr int WU = decltype(wuTag)::value, NC = decltype(ncTag)::value, XR = decltype(xrTag)::value, R = 16 * WU;
          constexpr int MB = decltype(mbTag)::value > 0 ? decltype(mbTag)::value
                           : (CC <= 256 && WU == 8 && XR == 1) ? 2 : 1;      // (transitionUpK's own default)
          constexpr size_t smem = transitionUpSmem<CC, WU, NC, XR>();
          const size_t full = std::min<size_t>(std::max(rows, rowsMost) * I, (size_t)1 << 29);
          const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gated", "tr.gatedbf"})) ? full : CHUNK / 2;
          size_t rowsPer = transitionUpChunkRows<CC, WU, NC, XR>(smem, std::max<size_t>(R, budget / I));
          if (PAIR16) {
            // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the
            // pair - no f16 product and add pass
            using B16 = __nv_bfloat16;
            B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
            static LF_TLS bool attr = false;
            if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, B16, B16, MB>), (int)smem); attr = true; }
            for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
              size_t r = std::min(rowsPer, rows - r0);
              transitionUpK<CC, WU, NC, XR, B16, B16, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
                pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
              bf16PairOnly("a pair GEMM");
              linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
            }
            return;
          }
          half* gated = scratch<half>("tr.gated", std::min(rowsPer, rows) * I);
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, float, half, MB>), (int)smem); attr = true; }
          for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
            size_t r = std::min(rowsPer, rows - r0);
            transitionUpK<CC, WU, NC, XR, float, half, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
              x + r0 * C, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
            linear<half, float>(gated, into(x) + r0 * C, r, I, C, pre + ".transition2", false, 1.f);
          }
        };
        using I0 = std::integral_constant<int, 0>;
        // A ~100 KB-an-SM card (a GB10: 102,400 bytes) holds ONE block of the 8-warp 32-column form at 256 channels
        // (67.6 KB), which fitsSmem alone still picks: there the 16-column 4-round form held to 128 registers (MINB 2,
        // 33 KB) runs two. Byte-identical (the same k order).
        static const bool oneBlock = [] {
          int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
          return (size_t)perSm < 2 * (transitionUpSmem<256, 8, 32, 1>() + 1024);
        }();
        if (oneBlock && CC == 256 && fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 32, 1>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 8>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, I0{});
        else
          runUp(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, I0{});
      });
      return;
    }
    // (a T4's form of it - transitionUpK<256, 16, 16, 8>, rows normed in rounds, ~49 KB - is what ESMFold2 takes
    // there; here it measured LEVEL on a Colab T4: protenix2's fused transition 1083 ms against the LN, GEMM and
    // SwiGLU passes' ~1100, the folds within the card's drift. Not taken.)
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && rows >= 16384 && glu80::use(C, I)) {
    // a width the per-width kernels above are not built for (Mol-1's 448), off Hopper: the widening as one GEMM at any width a multiple
    // of 64, the LayerNorm folded into it (glu80.cuh), then the second GEMM into the pair. (Hopper takes glu90.cuh at every width; here
    // the per-width kernels stay where they exist, glu80 measuring 6-7% slower than them on an A100 and 2-14% on an RTX PRO 6000.)
    using B16 = __nv_bfloat16;
    const size_t full = std::min<size_t>(std::max(rows, rowsMost) * I, (size_t)1 << 29);
    const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gatedbf"}))
                        ? full : CHUNK / 2;
    const size_t rowsPer = std::max<size_t>(glu80::BM, std::min<size_t>(rows, budget / I) / glu80::BM * glu80::BM);
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      bf16PairOnly("a pair GEMM");
      glu80::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      bf16PairOnly("a pair GEMM");
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // every row in one pass where the card has the room (OpenDDE at 255 tokens: the trunk's transitions 370 -> 353
  // ms for 0.6 GB; chunks of 1-8k rows, small enough for L2 to hold the widening, are 397-615 - the GEMMs lose more)
  size_t rowsPer = std::max<size_t>(1, CHUNK / (2 * I));
  if (rows > rowsPer && !neverWhole && lever(rowsMost ? "tr.whole.msa" : "tr.whole", std::max(rows, rowsMost) * (C + 3 * (size_t)I) * sizeof(T), {"tr.x", "tr.wide", "tr.gated"})) rowsPer = rows;
  T* xn = xnGiven ? xnGiven : scratch<T>("tr.x", std::min(rowsPer, rows) * C);
  T* wide = scratch<T>("tr.wide", std::min(rowsPer, rows) * 2 * I);
  T* gated = scratch<T>("tr.gated", std::min(rowsPer, rows) * I);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    size_t r = std::min(rowsPer, rows - r0);
    if (!xnGiven) lnPairRows<T>(x, r0, xn, r, C, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
    linear<T, T>(xnGiven ? xnGiven + r0 * C : xn, wide, r, C, 2 * I, pre + ".transition1");
    swiglu<T>(wide, gated, r, I);
    linearIntoPairRows<T>(gated, into(x), r0, r, I, C, pre + ".transition2", "tr.x");
  }
}

// ---------------------------------------------------------------- grid attention kernels
#include "flash.cuh"
namespace tout90 { inline bool e8RetryOff() { return fl90::PV_HACC_OFF; } }   // (E8, tout90.cuh)

// act[r][j] = norm[j][r] for the column direction, 16 bytes a thread (C * elem a multiple of 16)
__global__ void gatherTransposedK(const void* normV, void* actV, int n, int C, size_t r0, size_t R,
                                  int elem) {
  int chunks = C * elem / 16;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * chunks) return;
  int c = (int)(t % chunks); size_t rest = t / chunks; size_t j = rest % n; size_t r = r0 + rest / n;
  reinterpret_cast<uint4*>(actV)[t] = reinterpret_cast<const uint4*>(normV)[(j * n + r) * chunks + c];
}
// bias[h][i][stride] (j padded to a multiple of 8, zeros past n), scaled by `scale`
template <class TB>
__global__ void biasLayoutK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                            float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(swap ? ((size_t)j * n + i) : ((size_t)i * n + j)) * heads + h] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from head-major raw logits [hp][pairs] (hp >= heads, the padded projection's width)
template <class TB>
__global__ void biasLayoutHeadMajorK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                                     float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride, pairs = (size_t)n * n;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(size_t)h * pairs + (swap ? ((size_t)j * n + i) : ((size_t)i * n + j))] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from a chunk of pairs [r0, r0 + cnt) of raw (head-major over the chunk: [heads'][cnt]) - the
// padding columns are the caller's to zero
template <class TB>
__global__ void biasFromRawRowsK(const float* raw, TB* bias, size_t r0, size_t cnt, int n, int stride, int heads,
                                 bool swap, float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * cnt) return;
  size_t h = t / cnt, q = t % cnt, p = r0 + q, a = p / n, b = p % n;      // pair p is (a, b)
  size_t i = swap ? b : a, j = swap ? a : b;
  bias[(h * n + i) * stride + j] = fromF<TB>(scale * raw[h * cnt + q]);
}
// a (C, k) weight zero-padded to (C, kp) columns
inline std::string paddedColumns(const std::string& w, int C, int k, int kp) {
  return concatColumns(w + "~pad" + std::to_string(kp), C, {{w, k, false}, {"", kp - k, false}});
}
// pair[(r, j) or (j, r)] += out[r][j], eight channels a thread for bf16+f16 (else four)
template <class PT = float, class TO = float>
__global__ void __launch_bounds__(256, 6)
addGridK(float* __restrict__ pair, const TO* __restrict__ out, int n, int C, size_t r0, size_t R, bool tr) {
  if constexpr (!std::is_same_v<PT, float> && std::is_same_v<TO, half>) {
    if ((C & 7) == 0) {
      int c8 = C >> 3;
      size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t >= R * n * c8) return;
      size_t idx8;
      if (!tr) {
        idx8 = (r0 * n) * (size_t)c8 + t;
      } else {
        unsigned u = (unsigned)t, cu = (unsigned)c8, rest, c;
        if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
        else { rest = u / cu; c = u - rest * cu; }
        unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
        size_t to = (size_t)j * nu + (r0 + r_rel);
        idx8 = to * (size_t)c8 + c;
      }
      uint4 p = reinterpret_cast<uint4*>(pair)[idx8], a = reinterpret_cast<const uint4*>(out)[t];
      auto* pp = reinterpret_cast<typename zs::Pk<PT>::T2*>(&p);
      const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = zs::unpack<PT>(pp + k), y = __half22float2(aa[k]);
        pp[k] = zs::pack<PT>(x.x + y.x, x.y + y.y);
      }
      reinterpret_cast<uint4*>(pair)[idx8] = p;
      return;
    }
  }
  int c4 = C >> 2;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * c4) return;
  size_t idx4;
  if (!tr) {
    idx4 = (r0 * n) * (size_t)c4 + t;
  } else {
    unsigned u = (unsigned)t, cu = (unsigned)c4, rest, c;
    if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
    else { rest = u / cu; c = u - rest * cu; }
    unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
    size_t to = (size_t)j * nu + (r0 + r_rel);
    idx4 = to * (size_t)c4 + c;
  }
  float4 v = pairLd4<PT>(pair, idx4 * 4), o;
  if constexpr (std::is_same_v<TO, float>) o = reinterpret_cast<const float4*>(out)[t];
  else { o.x = toF(out[t * 4]); o.y = toF(out[t * 4 + 1]); o.z = toF(out[t * 4 + 2]); o.w = toF(out[t * 4 + 3]); }
  v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
  pairSt4<PT>(pair, idx4 * 4, v);
}
template <class T>
__global__ void addGateBiasK(T* qkvg, const float* bias, size_t rows, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Wd) return;
  size_t r = t / Wd; int c = (int)(t % Wd);
  T& g = qkvg[r * 4 * Wd + 3 * Wd + c];
  g = fromF<T>(toF(g) + bias[c]);
}

// The unfused grid attention's LayerNorm and its pair-bias projection in one pass: the pair normed as
// layerNormK norms it (the same arithmetic, so `norm` is byte-identical) into `norm` AND shared memory, then
// projected on the tensor cores to 16 padded heads, head-major (out[h][row]) - where cuBLAS took the
// few-column GEMM as a 16x16 WMMA kernel that read the whole normed pair back.
template <int C, int WARPS, class PT = float,
          int MINB = C <= 64 ? 6 : C == 128 ? 5 : C == 256 ? 4 : C == 384 ? 3 : 2>
__global__ void __launch_bounds__(WARPS * 32, MINB) lnNormHeadsK(const float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ offset, const half* __restrict__ Wp, half* __restrict__ norm, float* __restrict__ out,
    size_t rows, int heads, int ntr) {
  constexpr int N = 16, R = 16 * WARPS, KS = C / 16, K = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem; half* Ws = Xs + R * C;
  auto swX = [](int r, int c) { return r * C + (c ^ ((r & 7) << 3)); };
  auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x >> 1, c0 = ((int)threadIdx.x & 1) << 3;
#pragma unroll
    for (int it = 0; it < (C * (N / 8)) / (WARPS * 32); ++it) {
      int k = k0 + it * (WARPS * 16);
      cpAsync16(Ws + swW(k, c0), Wp + (size_t)k * N + c0, true);
    }
  }
  cpCommit();
  constexpr int B = C >= 384 ? 4 : 8;
  // C >= 256: 8/16-byte vectorised global loads (uint4 at C 256/512, uint2 at C 384, float4 when PT is float),
  // swizzled shared stores (swX only touches bits 3..5 of c, so 4/8-half chunks stay contiguous) and global norm
  // stores, with MINB 3 at C 384 and 2 at C 512 (5CAJ: protenix2 35.4 -> 31.3 ms, opendde 25.4 -> 22.2 ms,
  // intellifold2 68.1 -> 61.3 ms)
  if constexpr (C >= 256 && (K % 4 == 0)) {
    constexpr int VEC = (!std::is_same_v<PT, float> && K % 8 == 0) ? 8 : 4, KK = K / VEC;
    using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, std::conditional_t<VEC == 8, uint4, uint2>>;
    using OutVT = std::conditional_t<VEC == 8, uint4, uint2>;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        *reinterpret_cast<float4*>(sc + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(scale + ch + 4 * e));
        *reinterpret_cast<float4*>(of + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(offset + ch + 4 * e));
      }
    }
    const bool full = row0 + R <= rows;
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      InVT w[B][KK];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
        bool live = full || row < rows;
        const PT* xp = reinterpret_cast<const PT*>(x) + (live ? row * C : 0);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk)
          w[b][kk] = live ? *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC) : InVT{};
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        bool live = full || row < rows;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float v[K], s = 0.f, ss = 0.f;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          if constexpr (std::is_same_v<PT, float>) {
            v[kk * 4 + 0] = w[b][kk].x; v[kk * 4 + 1] = w[b][kk].y;
            v[kk * 4 + 2] = w[b][kk].z; v[kk * 4 + 3] = w[b][kk].w;
            s += w[b][kk].x + w[b][kk].y + w[b][kk].z + w[b][kk].w;
            ss += w[b][kk].x * w[b][kk].x + w[b][kk].y * w[b][kk].y + w[b][kk].z * w[b][kk].z + w[b][kk].w * w[b][kk].w;
          } else {
            const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              float2 f = ld2f(h + 2 * e);
              v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y;
              s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
            }
          }
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          int ch = (lane + 32 * kk) * VEC;
          OutVT o4 = OutVT{};
          if (live) {
            half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              int idx = kk * VEC + 2 * e;
              oh[e] = __floats2half2_rn((v[idx] - mean) * inv * sc[idx] + of[idx],
                                        (v[idx + 1] - mean) * inv * sc[idx + 1] + of[idx + 1]);
            }
          }
          *reinterpret_cast<OutVT*>(Xs + swX(r, ch)) = o4;
          if (norm && live) *reinterpret_cast<OutVT*>(norm + wrow * C + ch) = o4;
        }
      }
    }
  } else {
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = __ldg(scale + lane + 32 * k); of[k] = __ldg(offset + lane + 32 * k); }
  if (row0 + R <= rows) {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = pairLd<PT>(x, row * C + lane + 32 * k);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = __float2half((v[b][k] - mean) * inv * sc[k] + of[k]);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  } else {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = row < rows ? pairLd<PT>(x, row * C + lane + 32 * k) : 0.f;
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = row < rows ? __float2half((v[b][k] - mean) * inv * sc[k] + of[k]) : __float2half(0.f);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm && row < rows) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  }
  }
  cpWait<0>();
  __syncthreads();
  float acc[N / 8][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + swX(warp * 16 + (lane & 15), cl));
  ldsm4t(f[0], Ws + swW(kl, cl));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) {
      ldsm4(xa[cur ^ 1], Xs + swX(warp * 16 + (lane & 15), (ks + 1) * 16 + cl));
      ldsm4t(f[cur ^ 1], Ws + swW((ks + 1) * 16 + kl, cl));
    }
    mma16816(acc[0], xa[cur], f[cur][0], f[cur][1]); mma16816(acc[1], xa[cur], f[cur][2], f[cur][3]);
  }
  __syncthreads();
  constexpr int LDO = R + 4;
  float* Os = (float*)Xs;
  int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + r0] = acc[nt][0]; Os[h * LDO + r1] = acc[nt][2];
    Os[(h + 1) * LDO + r0] = acc[nt][1]; Os[(h + 1) * LDO + r1] = acc[nt][3];
  }
  __syncthreads();
  for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
    for (int r = lane; r < R; r += 32)
      if (row0 + r < rows) out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
  }
}
template <int C> constexpr size_t lnNormHeadsSmem(int warps) { return (size_t)16 * warps * C * 2 + (size_t)C * 16 * 2; }
// norm + head-major raw bias for C 64/256/384/512 (false: not this width, or the device's shared memory); ntr > 0: the
// norm written transposed over an ntr x ntr grid (the column direction's rows, which a gather pass otherwise makes)
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads,
                        const std::string& scaleName, const std::string& offsetName, const std::string& projName, int ntr = 0) {
  if (heads > 16) return false;
  auto runW = [&](auto width, auto warpsTag) -> bool {
    constexpr int CC = decltype(width)::value, WARPS = decltype(warpsTag)::value, R = 16 * WARPS;   // (8 warps: no faster; 2 warps: 48 KB at C 512 on T4)
    constexpr size_t smem = lnNormHeadsSmem<CC>(WARPS);
    if (!fitsSmem(smem)) return false;
    std::string wb = heads == 16 ? projName
                                 : concatColumns(projName + "~pad16", CC, {{projName, heads, false}, {"", 16 - heads, false}});
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((lnNormHeadsK<CC, WARPS, PT>), (int)smem); attr = true; }
      lnNormHeadsK<CC, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
        pair, W(scaleName), W(offsetName), Wh(wb), norm, raw, rows, heads, ntr));
    return true;
  };
  auto run = [&](auto width) -> bool {
    return runW(width, std::integral_constant<int, 4>{}) || runW(width, std::integral_constant<int, 2>{});
  };
  switch (C) {
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    case 256: return run(std::integral_constant<int, 256>{});
    case 384: return run(std::integral_constant<int, 384>{});
    case 512: return run(std::integral_constant<int, 512>{});
    default: return false;
  }
}
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads, const std::string& pre,
                        int ntr = 0) {
  return lnNormHeads(pair, norm, raw, rows, C, heads, pre + ".actNormScale", pre + ".actNormOffset", pre + ".pairBiasProjection", ntr);
}
// Grid-attention bias row pitch (halves). The flash kernels TMA one 64-half bias row per key tile; at the old pitch of 8
// halves every other row of a 1,000- or 1,400-token bias started 16 bytes into a 32-byte sector. Rows padded to 32 halves
// (64 bytes) - or to 16 where toutGin90K's edge mode (n % 64 in 1..16) pads the last tile only that far: byte-identical
// output, GH200 trunk -257 / -372 ms at 1,400 (16-bit / 8-bit), -28 / -131 ms at 1,000 (ChatGPT, after astra 8775d0ed's
// diffusion bias alignment). AF3_GBIAS_ALIGN=8: the old pitch; 16/32/64: that alignment everywhere.
inline int gridBiasStride(int n) {
  static const int env = getenv("AF3_GBIAS_ALIGN") ? atoi(getenv("AF3_GBIAS_ALIGN")) : 0;
  static const bool hop = hopperKernels();
  const int a = (env == 8 || env == 16 || env == 32 || env == 64) ? env
              : (!hop || n > std::min(fl90::flFastMax(true), 1408)) ? 8 : (n % 64 >= 1 && n % 64 <= 16) ? 16 : 64;   // (Hopper, to 1,408 = 1,400's 22 tiles)
  // (claude: 64 halves - 128-byte rows - not 32: in Bench7 it moves only 600 (608 -> 640) and 800 (800 -> 832); 1000 / 1200 / 1400
  // were 128-byte rows at 32 already. H100 SXM ABAB, the same bytes: 600 8b / 16b -2.9 / -2.8 ms, 800 8b / 16b -6.5 / -10.1 ms;
  // GH200 800 8b -9.8, 600 16b -4.0)
  return (n + a - 1) / a * a;
}

// the pair's row `row` (of C channels) as a float* base in whichever storage PAIR16 says it has
// Grid attention over the pair, rows (tr = false) or columns (tr = true), residual added.
template <class T>
void gridAttention(float* pair, const float* mask, int n, int C, int heads, int D,
                   const std::string& pre, bool tr, bool swapBias) {
  size_t pairs = (size_t)n * n; int Wd = heads * D;
  if constexpr (std::is_same_v<T, half>) {
    // three fused kernels (fusedtriangle.cuh): LN + the bias projection (head-major), then per
    // chunk LN + q/k/v/gate (reading the column direction's rows transposed in place, with gatingQueryBias
    // on the gate quarter), the flash kernel, and the output projection (with outputProjectionBias) added into
    // the pair (RoseTTAFold3 on 5CAJ: trunk 385.5 -> 295.2 ms warm / 428.4 -> 344.3 ms cold, -90.3 ms / -23.4%)
    if (C == 128 && Wd == 128 && heads <= 16 && gridFusedFits() && !RESIDUAL_UNTRANSPOSED) {
      int stride = gridBiasStride(n);
      const bool fusedRowGin = !tr && tout90::FUSE_GIN.done && tout90::FUSE_GIN.stride == stride && tout90::FUSE_GIN.heads == heads;
      const bool fusedColTout = tr && tout90::FUSE_GIN_COL.done && tout90::FUSE_GIN_COL.stride == stride && tout90::FUSE_GIN_COL.heads == heads;
      const bool fusedColGin = (tr && gout90::FUSE_GIN.done) || fusedColTout;
      const bool fusedGin = fusedRowGin || fusedColGin;
      std::string qkvg = qkvgWeight(pre, C, Wd, true);
      std::string wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
      const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
      const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
      float scale = 1.f / sqrtf((float)D);
      // FP8 attention where the card has it (flash8Run): k and v written e4m3 by the projection, the f16 kernel's
      // k and v never written
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      static const bool rc8K2OnlyG = getenv("AF3_ROWCOL8_K2ONLY") && atoi(getenv("AF3_ROWCOL8_K2ONLY")) != 0;
      const bool rc8ColGin = tr && gout90::ROWCOL.have && gout90::rowCol8Env() && !rc8K2OnlyG && fp8TriHopper() &&
          !fusedColTout && !fusedColGin && !f8 && PAIR16 && MASK_ALL_ONES && C == 128 && Wd == 128 &&
          heads == 4 && !outBias && !gateBias && n >= h90Min() && n >= fl90::qkv8MinL() &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::CONF_LAST_BLOCK && !fl90::TRI_KEY_PASS &&
          !shortPair(pairs, C) && !mg::splitting(pair);
      half* bias = fusedRowGin ? tout90::FUSE_GIN.bias
                 : fusedColTout ? tout90::FUSE_GIN_COL.bias
                 : fusedColGin ? gout90::FUSE_GIN.bias
                 : rc8ColGin ? scratch<half>("tg.bias", (size_t)heads * n * stride)
                 : scratch<half>("grid.bias", (size_t)heads * n * stride);
      const size_t f8Row = f8 ? (size_t)3 * Wd : 0;          // (k8, v8 and the transposed v: bytes an element)
      // 🔴 THE BIAS IS MADE BY THE FIRST CHUNK'S PROJECTION, NOT A PASS OF ITS OWN: that kernel reads every pair once - its
      // LN, the bias from it, and q, k, v and gate for the chunk's rows alone (gridInK's window) - so a fold whose rows
      // fit one chunk runs exactly the old whole form (every row in one pass, the bias in the same kernel), and a larger
      // one keeps that form's single read of the pair for the bias without its buffers for every row. The whole form
      // was its own branch and lever (grid.whole): 1.6-2.0% of a fold at 256-1,536 tokens, and at 3,072 and 4,096 on a
      // GH200 1.3% and 1.0% for 11 and 15 GB (and on a 40 GB A100 at 3,072 the 24 GB that crowded the card: 168 s
      // against 117)
      const bool rawLean = shortPair(pairs, C) || mg::splitting(pair);
      static const bool chain = !(getenv("AF3_GRID_CHAIN") && !atoi(getenv("AF3_GRID_CHAIN")));
      static const bool chainAll = !(getenv("AF3_GRID_CHAIN") && atoi(getenv("AF3_GRID_CHAIN")) == 1);
      const size_t perRow = (size_t)n * (5 * Wd * 2 + f8Row);
      const size_t wholeBytes = (size_t)n * perRow + 128 * 4 * Wd * sizeof(half);
      const size_t leanTail = (size_t)n % 256;
      const bool leanTailOk = chainAll || leanTail == 0 || (leanTail >= 64 && leanTail * n >= (size_t)h90Min() * h90Min());
      // (grid-only shortPair exception above 1,400 tokens: shortPair's 18x f32-pair threshold triggers at 3,072/4,096 even when
      // a 21.5 GB whole-grid qkvg+gathered buffer fits cleanly after tri. scratch is released. AF3_GRID_LEAN_CHAIN=0 disables,
      // =1 enables goutgGin90+goutTrans, =2 (default) also enables toutGin90)
      const bool canLeanWhole = rawLean && !TIGHT_STACK && !mg::splitting(pair) && gridLeanChainMode() > 0 && chain &&
          hopperKernels() && !f8 && PAIR16 && MASK_ALL_ONES && C == 128 && Wd == 128 && heads == 4 &&
          !outBias && !gateBias && n > 1400 && n <= gridChainMax() &&
          (fusedRowGin || fusedColGin || (leanTailOk && lever("grid.chain", wholeBytes, {"grid.qkvg", "grid.gathered"})));
      const bool lean = rawLean && !canLeanWhole;
      if (fusedGin || rc8ColGin) {
        // toutGin90K / goutgGin90K / ginColOnly90K8 write bias with inline zero-padding to stride
      } else if (lean) {
        // on a card short of room the 16-column projection in chunks of pairs, each laid into the bias
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / 16));
        float* raw = scratch<float>("grid.raw16", per * 16);
        CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));     // the padding columns
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          lnHeads128<16>(pairRow(pair, r0, C), pre + ".actNormScale", pre + ".actNormOffset", wb, raw, r);
          biasFromRawRowsK<half><<<blocks((size_t)heads * r), 256, 0, STREAM>>>(raw, bias, r0, r, n, stride, heads,
                                                                              tr && swapBias, LOG2E);
        }
      } else CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));    // (the padding columns)
      size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
      // as many rows a chunk (up to 256) as what is free allows, where 64M elements is ~18 rows at 6,916 tokens: 43,120
      // flash launches a trunk pass become 3,136, the grid attention 166.2 -> 163.2 s and gridInK 7.2 -> 6.3 of a 6,916-
      // token pass
      size_t maxR = lean ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
      if (canLeanWhole) R = n;
      else R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
      // (H100A a19a7e2a, ported by opus: the row cap above was sized for standalone projections - at 783 tokens 669 rows,
      // at 1,305 401 - and every Hopper fusion that hands one grid's projection to the next (goutgGin90's column input,
      // GATE_OUT) needs the WHOLE grid in one chunk. Where memory allows and the old last chunk would still have run the
      // Hopper forms, one chunk of all n rows. AF3_GRID_CHAIN=0: the cap as before. Since (claude, AF3_GRID_CHAIN=2, the
      // default) also where that last chunk was under 64 rows - 725-756, 1,025-1,055 and 1,255-1,285 tokens, 1,044's 502 + 502
      // + 40 - for which one chunk of n rows runs the Hopper forms on every row; toutGin90's arming test below asks the same;
      // =1: only where the old last chunk already ran them. The chunk costs 1,280 n (n - R) bytes more, through the lever)
      const int chainLimit = (hopperKernels() && PAIR16 && MASK_ALL_ONES && heads == 4) ? gridChainMax() : std::min(gridChainMax(), 1400);
      if (chain && !lean && !f8 && n <= chainLimit && R == maxR && R < (size_t)n && C == 128 && Wd == 128 && !mg::splitting(pair)) {
        const size_t last = n % R ? n % R : R;
        const size_t bytes = (size_t)n * perRow + 128 * 4 * Wd * sizeof(half);
        // (AF3_GRID_CHAIN=2, default: also where the old last chunk was too short for the Hopper forms - 1,044 tokens chunked
        // 502 + 502 + 40 - since one chunk of n rows runs them on every row; =1: only where it already did, as before)
        if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) && !outBias && !gateBias &&
            lever("grid.chain", bytes, {"grid.qkvg", "grid.gathered"}))
          R = n;
      }
      // (claude #200) the column direction the row's goutgGin90 armed: its q, k, v and gate are already WHOLE in the row
      // grid's buffer (gout90::FUSE_GIN.out), so it takes one chunk of all n rows whatever grid.rows grants on this second
      // ask - asked again with less free, the lever granted 655 -> fewer rows, the chain was never asked (it is asked only at
      // R == maxR), and the fold stopped at the handoff check (800 tokens on 7 GB, 2026-12-17). No new buffer: the
      // projection is the row grid's, grid.gathered the same size as its
      if ((fusedColGin || (tr && gout90::ROWCOL.have) || (!tr && gout90::ROWCOL.want)) && !lean && !mg::splitting(pair)) R = n;
      // (claude, wave-aware rows, after ChatGPT's R = 264 at 2,048 tokens and its off-grid count. The flash forms launch a wave of
      // items an SM, so a chunk of R rows costs ceil(items / SMs) waves: 256 rows at 2,048 tokens are 4,096 4x2 items, 31.03 waves
      // on 132 SMs - every chunk pays a 32nd wave for 4 items - where 264 rows are 32.0 (a direction 256 -> 249 waves; 4,096
      // tokens 1,008 -> 993). And a last chunk of 1-63 rows loses its GATE_OUT and, as gout90::runGateTrans asks n % R of the
      // first chunk, the fused transition of the WHOLE column direction (63 of every 256 lengths above the chain at R = 256).
      // Above 1,400 tokens R is chosen, a multiple of 4 in [R - 64, R + R / 16] - the increase only as the room grants it -
      // for the fewest waves a direction under flash90's own item count (fl90::rowItems, the dispatch's), then the fewest
      // chunks; a tail of 1-63 rows never. AF3_GRID_WAVE=0: R as granted)
      static const bool waveRows = !(getenv("AF3_GRID_WAVE") && !atoi(getenv("AF3_GRID_WAVE")));
      if (waveRows && hopperKernels() && !f8 && PAIR16 && MASK_ALL_ONES && C == 128 && Wd == 128 && heads == 4 &&
          n > 1400 && R >= 64 && R < (size_t)n && !mg::splitting(pair)) {
        static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const bool k8 = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
        const bool q8 = k8 && !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
        if (fl90::rowItems(n, (int)R, heads, k8, q8) > 0) {
          const size_t up = std::min<size_t>((size_t)n - 1,
                                             std::max(R, leverRows("grid.rows", perRow, R + R / 16, spareKept(cardBytes(), 16))));
          const size_t minPairs = (size_t)h90Min() * h90Min();
          auto fits = [&](size_t r) { const size_t t = n % r; return r * n >= minPairs && (t == 0 || (t >= 64 && t * n >= minPairs)); };
          // (two item counts a candidate: the full chunks', the tail's; a form rowItems does not count - 0 - leaves R alone)
          auto waves = [&](size_t r) -> size_t {
            const size_t full = (size_t)fl90::rowItems(n, (int)r, heads, k8, q8), t = n % r;
            const size_t tail = t ? (size_t)fl90::rowItems(n, (int)t, heads, k8, q8) : 0;
            if (!full || (t && !tail)) return SIZE_MAX;
            return n / r * ((full + sms - 1) / sms) + (tail + sms - 1) / sms;
          };
          size_t best = R, bw = fits(R) ? waves(R) : SIZE_MAX, bc = (n + R - 1) / R;
          for (size_t r = std::max<size_t>(64, (R - 64) & ~(size_t)3); r <= up; r += 4) {
            if (r == R || !fits(r)) continue;
            const size_t w = waves(r), c = (n + r - 1) / r;
            if (w != SIZE_MAX && (w < bw || (w == bw && c < bc))) { best = r; bw = w; bc = c; }
          }
          R = best;
        }
      }
      int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);          // (multi-GPU: this rank's rows or columns)
      for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
        size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
        half* qkvgOut = (fusedRowGin && r0 == 0 && prs == pairs) ? tout90::FUSE_GIN.out
                      : (fusedColTout && r0 == 0 && prs == pairs) ? tout90::FUSE_GIN_COL.out
                      : (fusedColGin && r0 == 0 && prs == pairs) ? gout90::FUSE_GIN.out
                      : (rc8ColGin && r0 == 0 && prs == pairs) ? scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd)
                      : scratch<half>("grid.qkvg", (std::min(R, (size_t)n) * n + 128) * 4 * Wd);   // padding: the last query block
        uint8_t* kv8 = f8 ? scratch<uint8_t>("grid.kv8", std::min(R, (size_t)n) * n * 2 * Wd) : nullptr;
        // (the projection on e4m3 MMAs - fp8host.cuh's gridIn8, gridInK's form - is built and NOT called: measured on a Colab
        // RTX PRO 6000 it is the largest of the three e4m3 forms' deviations from the f16 trunk for the smallest gain,
        // dev/af3.md; `f8a::gridIn8(pre, qkvg, pair, qkvgOut, n, 0, pairs, tr, wb, bias, heads, stride, tr && swapBias, kv8,
        // gateBias ? gateBias - 3 * C : nullptr, r0 * n, r0 * n + prs, C, 4 * Wd)` before each gridIn128 is the arm)
        // (a Hopper card, the chunk all three of its kernels': the gate made by the output kernel - flash90.cuh's GATE_OUT)
        static const bool gateOutOn = hopperKernels();
        fl90::GATE_OUT = fl90::GateOut{};
        fl90::GATE_OUT.want = gateOutOn && !f8 && PAIR16 && C == 128 && Wd == 128 && heads == 4 && MASK_ALL_ONES && glo == 0 && n >= h90Min() &&
                              rows >= 64 && prs >= (size_t)h90Min() * h90Min();
        int spBlk = -1;
        fl90::GATE_OUT.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), &spBlk) && lfmath::allowApprox2() &&
                                  (!fl90::CONF_LAST_BLOCK || (!fp8TriHopper() && n >= 769 && fl90::sp16No195Env() > 0)) &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        fl90::GATE_OUT.spKey = spBlk >= 0 ? 2 * spBlk + (tr ? 1 : 0) : -1;     // (#1244)
        // (the attention's score scale, for gin90 to write the queries e4m3 at: AF3_Q8=0 leaves them f16)
        static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
        if (fl90::GATE_OUT.want && q8on) fl90::GATE_OUT.qs = 1.f / sqrtf((float)D) * LOG2E;
        const bool whole = !lean && r0 == 0 && prs == pairs && C == 128 && Wd == 128;
        if (fusedRowGin && whole) {
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = tout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = tout90::FUSE_GIN.q8;
          fl90::GATE_OUT.qh = tout90::FUSE_GIN.qh; if (fl90::GATE_OUT.qh) fl90::GATE_OUT.qs = tout90::FUSE_GIN.qhs;   // (QH)
          fl90::GATE_OUT.vScale = tout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.vShift = tout90::FUSE_GIN.vShift;
          fl90::GATE_OUT.Wq = tout90::FUSE_GIN.Wq;
          fl90::GATE_OUT.gamma = tout90::FUSE_GIN.g_gin;
          fl90::GATE_OUT.beta = tout90::FUSE_GIN.b_gin;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          tout90::FUSE_GIN = {};
        } else if (fusedColTout) {
          if (!whole || qkvgOut != tout90::FUSE_GIN_COL.out || bias != tout90::FUSE_GIN_COL.bias || !fl90::GATE_OUT.want) {
            fprintf(stderr, "grid attention: toutGinBoth90 handoff mismatch\n"); lfExit(1);
          }
          fl90::V8T_BUF = nullptr; fl90::V8T_ONLY = false; fl90::V8T_BIAST = false;
          fl90::LM64_KV_BUF = nullptr; fl90::LM64_KV_L = 0;
          fl90::LM64_BLK32K_BUF = nullptr; fl90::LM64_BLK32K_L = 0;
          fl90::TRI_KEY_FUSED_IRREG = nullptr; fl90::TRI_KEY_FUSED_NIRREG = 0;
          fl90::BLK32K_BUF = tout90::FUSE_GIN_COL.blk32k;
          fl90::BLK32K_L = n; fl90::BLK32K_T = tout90::FUSE_GIN_COL.T;
          fl90::BLK32K_ONLY = tout90::FUSE_GIN_COL.blk32kOnly;
          fl90::Q_COMPACT = tout90::FUSE_GIN_COL.qCompact;
          fl90::Q_PACKED = tout90::FUSE_GIN_COL.qPk;
          fl90::Q8_16_ARMED = tout90::FUSE_GIN_COL.q8_16;
          fl90::BIAST16 = tout90::FUSE_GIN_COL.biasT16;
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = false; fl90::GATE_OUT.q8 = false;
          fl90::GATE_OUT.qh = tout90::FUSE_GIN_COL.qh; if (fl90::GATE_OUT.qh) fl90::GATE_OUT.qs = tout90::FUSE_GIN_COL.qhs;
          fl90::GATE_OUT.vScale = tout90::FUSE_GIN_COL.vScale;
          fl90::GATE_OUT.vShift = tout90::FUSE_GIN_COL.vShift;
          fl90::GATE_OUT.Wq = tout90::FUSE_GIN_COL.Wq;
          fl90::GATE_OUT.gamma = tout90::FUSE_GIN_COL.g_gin;
          fl90::GATE_OUT.beta = tout90::FUSE_GIN_COL.b_gin;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          tout90::FUSE_GIN_COL = {};
        } else if (fusedColGin) {
          if (!whole || qkvgOut != gout90::FUSE_GIN.out || bias != gout90::FUSE_GIN.bias || !fl90::GATE_OUT.want) {
            fprintf(stderr, "grid attention: goutgGin90 handoff mismatch\n"); lfExit(1);
          }
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = gout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = gout90::FUSE_GIN.q8;
          fl90::GATE_OUT.qh = gout90::FUSE_GIN.qh; if (fl90::GATE_OUT.qh) fl90::GATE_OUT.qs = gout90::FUSE_GIN.qs;   // (QH)
          fl90::GATE_OUT.vScale = gout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.vShift = gout90::FUSE_GIN.vShift;
          fl90::GATE_OUT.Wq = gout90::FUSE_GIN.WqCol;
          fl90::GATE_OUT.gamma = gout90::FUSE_GIN.gmQ;
          fl90::GATE_OUT.beta = gout90::FUSE_GIN.btQ;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          gout90::FUSE_GIN = {};
        } else if (rc8ColGin && whole && fl90::GATE_OUT.want) {
          if (!gout90::runGinColOnly8(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                      Wh(qkvg), Wh(wb), qkvgOut, bias, n, stride, swapBias, fl90::GATE_OUT.qs)) {
            CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));
            gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                      false, nullptr, r0 * n, r0 * n + prs);
          }
        } else if (whole &&     // (a small pair, every row in this chunk: the projection in warp sets)
            gridInSets(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), gateBias ? gateBias - 3 * C : nullptr,
                       qkvgOut, n, pairs, tr, Wh(wb), bias, heads, stride, kv8, C, 4 * Wd, tr && swapBias)) {}
        else if (!lean && r0 == (size_t)glo)     // (every pair's LN and bias, this chunk's q, k, v and gate)
          gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                    false, nullptr, r0 * n, r0 * n + prs);
        else gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias);
        const bool rcRow = gout90::ROWCOL.want && !tr;      // (K2: this row attention's output waits for the column's, in a plane of its own)
        half* gathered = scratch<half>(rcRow ? "gridrow.gathered" : "grid.gathered", std::min(R, (size_t)n) * n * Wd);
        {
          static const bool gath8On = !(getenv("AF3_GATH8") && !atoi(getenv("AF3_GATH8")));
          const half* wOutP = Wh(pre + ".outputProjection");
          const bool base8 = whole && lfmath::allowApprox2() &&
                             !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !f8 && PAIR16 && MASK_ALL_ONES &&
                             C == 128 && Wd == 128 && heads == 4 && !outBias && !gateBias &&
                             fl90::GATE_OUT.want && fl90::GATE_OUT.in && !fl90::GATE_OUT.out &&
                             n >= 64 && pairs >= (size_t)h90Min() * h90Min();
          fl90::GATE_OUT.out8Want = base8 && (
              (gath8On && fp8TriHopper() &&
               (tr ? (gout90::FUSE_TRANS.want && gout90::willGath8Trans(n, wOutP))
                   : (gout90::FUSE_GIN.want && gout90::willGath8Gin(wOutP)))) ||
              (gath8On && fp8TriHopper() && (rcRow || (tr && gout90::ROWCOL.have))) ||
              (!fp8TriHopper() &&
               (tr ? (gout90::FUSE_TRANS.want && gout90::willGath8Trans16(n))
                   : (gout90::FUSE_GIN.want && gout90::willGath8Gin16()))) ||
              (!fp8TriHopper() && rcRow));
        }
        if (f8) flash8Run(qkvgOut, kv8, kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr);
        else flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
        if (gout90::FUSE_GIN.want) {
          if (!tr && whole && fl90::GATE_OUT.want && fl90::GATE_OUT.att && !f8 && PAIR16 && !outBias) {
            gout90::FUSE_GIN.out = qkvgOut;
            gout90::FUSE_GIN.bias = bias;
            gout90::FUSE_GIN.stride = stride;
          } else {
            gout90::FUSE_GIN.want = false;
          }
        }
        if (rcRow) {
          if (!whole || !fl90::GATE_OUT.in || !fl90::GATE_OUT.att || !fl90::GATE_OUT.out8 || outBias || gateBias) {
            fprintf(stderr, "grid attention: the row + column form needs the whole row attention's e4m3 output (n=%d, in %d att %d out8 %d)\n", n,
                    (int)fl90::GATE_OUT.in, (int)fl90::GATE_OUT.att, (int)fl90::GATE_OUT.out8);
            lfExit(1);
          }
          gout90::ROWCOL.rowO = gathered; gout90::ROWCOL.Wq = fl90::GATE_OUT.Wq; gout90::ROWCOL.gamma = fl90::GATE_OUT.gamma;
          gout90::ROWCOL.beta = fl90::GATE_OUT.beta; gout90::ROWCOL.Wout = Wh(pre + ".outputProjection"); gout90::ROWCOL.have = true;
          fl90::GATE_OUT = fl90::GateOut{};
          continue;
        }
        if (!tr && !PAIR16 && !outBias) linear<half, float>(gathered, into(pair) + r0 * n * C, prs, Wd, C, pre + ".outputProjection", false, 1.f);
        else if (!fl90::GATE_OUT.out8 && r0 == 0 && prs == pairs && C == 128 && Wd == 128 &&
                 gridOutSets<128>(gathered, Wh(pre + ".outputProjection"), outBias, into(pair), n, 0, prs, tr)) {}
        else gridOut128(gathered, pre + ".outputProjection", into(pair), n, r0 * n, prs, tr, outBias);
        if (fl90::GATE_OUT.out8) { fprintf(stderr, "grid attention: gathered8 unconsumed\n"); lfExit(1); }
        if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) { fprintf(stderr, "grid attention: gin90 wrote no gate and no kernel after it made one\n"); lfExit(1); }
        fl90::GATE_OUT = fl90::GateOut{};
      }
      // (on a card short of room given back: the next triangle's blocks size themselves by what is free; keep live across row->col goutgGin90 handoff)
      if (rawLean && !gout90::FUSE_GIN.done) releaseScratch({ "grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8" });
      if (mg::splitting(pair)) mg::exchange(tr, n, C, PAIR16 ? 2 : 4, n, 1);
      return;
    }
  }
  // On a card short of room the LayerNorm'd pair is not kept: it is per pair position, so the bias pass and
  // each chunk's q/k/v/gate take it again from the pair (a column chunk gathered transposed first). In
  // place that is safe: a row chunk writes only its own rows, a column chunk only its own columns, and the
  // bias is all taken before any is written.
  const bool streamNorm = shortPair(pairs, C);
  // (a Hopper card at 256 channels: gin256.cuh makes the bias and each chunk's q, k, v and gate from the pair itself - no normed
  // copy, no bias layout pass, no transposed gather, no GEMM)
  bool g256 = false, gw90 = false;
  // (...short of room too: it needs no normed copy at all and already takes its rows a chunk, so the chunked LayerNorm and
  // GEMM the short-of-room path ran instead - and the f16 keys and queries flash90 then had to take - were the whole of
  // Protenix-2's fall from 1.52x of main at 2,048 tokens to 1.31x at 3,072 on a GH200. AF3_G256_STREAM=0 for that path)
  static const bool g256Stream = !(getenv("AF3_G256_STREAM") && !atoi(getenv("AF3_G256_STREAM")));
  if constexpr (std::is_same_v<T, half>) {
    g256 = C == tri90::CZ && (!streamNorm || g256Stream) && !mg::splitting(pair) && tri90::gridIn256Use(4 * Wd, pairs, heads);
    gw90 = !g256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && ginw90::use(C, 4 * Wd, pairs, heads);
  }
  const bool gFused = g256 || gw90;
  T* norm = streamNorm || gFused ? nullptr : scratch<T>("grid.norm", pairs * C);
  float* raw = gFused ? nullptr : scratch<float>("grid.rawbias", pairs * heads);
  bool headMajor = false, normTransposed = false;
  if (gFused) {
  } else if (!streamNorm) {
    if constexpr (std::is_same_v<T, half>) {
      normTransposed = tr;
      headMajor = lnNormHeads(pair, norm, raw, pairs, C, heads, pre, normTransposed ? n : 0);
      normTransposed = normTransposed && headMajor;
    }
    if (!headMajor) {
      lnPairRows<T>(pair, 0, norm, pairs, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(norm, raw, pairs, C, heads, pre + ".pairBiasProjection");
    }
  } else {
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    T* lnc = scratch<T>("grid.normChunk", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      if (PAIR16) lnPairRows<T>(pair, r0, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");   // (a bf16 pair)
      else layerNorm2<float, T>(pair + r0 * C, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(lnc, raw + r0 * heads, r, C, heads, pre + ".pairBiasProjection");
    }
  }
  int stride = gridBiasStride(n);
  constexpr bool fast = std::is_same_v<T, half>;
  T* bias = scratch<T>("grid.bias", (size_t)heads * n * stride);
  if (gFused) {}
  else if (headMajor)
    biasLayoutHeadMajorK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
      raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
  else
    biasLayoutK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
      raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
  std::string qkvg = qkvgWeight(pre, C, Wd, true);
  const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
  const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
  // as many rows a chunk (up to max(256, 512K / n)) as what is free allows, as the fused form's: 64M elements is 31 rows
  // at 8,300 tokens, the template stack's attention 1,072 launches a pass, and capping at 256 split n = 261 (5CAJ, Wd 256)
  // into 256 + 5 rows and OpenDDE's n = 522 structural subtokens into 256 + 256 + 10 rows (protenix2 trunk 747.8 -> 704.3 ms,
  // opendde trunk 1288.2 -> 1228.1 ms, intellifold2 trunk 1937.3 -> 1891.9 ms)
  const size_t perRow = (size_t)n * (5 * Wd * sizeof(T) + C * (sizeof(T) + 8));
  size_t maxR = shortPair(pairs, C) ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
  R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
  float scale = 1.f / sqrtf((float)D);
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);            // (multi-GPU: this rank's rows or columns)
  for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
    size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
    const T* act = streamNorm || gFused ? nullptr : norm + r0 * n * C;
    if (streamNorm && !gFused) {
      T* g = scratch<T>("grid.act", prs * C);
      // (a bf16 pair's rows, or the column direction's gathered in the pair's own element - 2 bytes or 4 - and
      // normed by the kernel that reads that element)
      const int elem = PAIR16 ? 2 : 4;
      const float* src = PAIR16 ? nullptr : pair + r0 * n * C;
      size_t srcRow = r0 * n;
      if (tr) {
        float* g32 = scratch<float>("grid.act32", prs * C);
        if (C * elem % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
        gatherTransposedK<<<blocks(prs * C * elem / 16), 256, 0, STREAM>>>(pair, g32, n, C, r0, rows, elem);
        src = g32; srcRow = 0;
      }
      if (PAIR16) lnPairRows<T>(tr ? src : pair, srcRow, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
      else layerNorm2<float, T>(src, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
      act = g;
    }
    T* qkvgOut = scratch<T>("grid.qkvg", (prs + 128) * 4 * Wd);   // padding: the last query block
    if (tr && !streamNorm && !normTransposed && !gFused) {
      // (read transposed in place by a strided-batched GEMM instead: 41.6 against 35 ms for the gather and
      // one GEMM, Chai-1 at 255 tokens - not taken)
      T* g = scratch<T>("grid.act", prs * C);
      if (C * sizeof(T) % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
      gatherTransposedK<<<blocks(prs * C * sizeof(T) / 16), 256, 0, STREAM>>>(norm, g, n, C, r0, rows, sizeof(T));
      act = g;
    }
    bool made = false, g256K8 = false;
    if constexpr (std::is_same_v<T, half>) {
      if (gFused) {                // (the first chunk's launch makes every pair's bias; the window is the chunk's rows)
        static const bool g256Q8On = !(getenv("AF3_G256_Q8") && !atoi(getenv("AF3_G256_Q8")));
        static const bool gw90Q8On = !(getenv("AF3_GINW90_Q8") && !atoi(getenv("AF3_GINW90_Q8")));
        const bool q8On = g256 ? g256Q8On : gw90Q8On;
        g256K8 = fp8TriHopper() && q8On && (D == 32 || D == 64) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        fl90::GATE_OUT = fl90::GateOut{};
        if (g256K8) { fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true; }
        const bool first = r0 == 0;
        const std::string bp = pre + ".pairBiasProjection";
        if (g256) {
          const std::string wbn = heads == 16 ? bp : concatColumns(bp + "~pad16", C, {{bp, heads, false}, {"", 16 - heads, false}});
          made = tri90::gridIn256(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), 4 * Wd, gateBias, qkvgOut, n,
                                  first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(wbn), first ? bias : nullptr, heads, stride,
                                  tr && swapBias, first ? prs : SIZE_MAX, g256K8 ? (scale * LOG2E) : 0.f);
          if (!made) { fprintf(stderr, "grid attention: gin256 refused a chunk it had taken\n"); lfExit(1); }
        } else {
          made = ginw90::run(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), C, 4 * Wd, gateBias, qkvgOut, n,
                             first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(bp), first ? bias : nullptr, heads, stride,
                             tr && swapBias, first ? prs : SIZE_MAX, g256K8 ? (scale * LOG2E) : 0.f);
          if (!made) { fprintf(stderr, "grid attention: ginw90 refused a chunk it had taken\n"); lfExit(1); }
        }
      }
    }
    auto endG256K8 = [&]() {
      if (g256K8 && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: gin256 wrote K8/Q8 but flash90 did not consume it\n"); lfExit(1); }
      if (g256K8) fl90::GATE_OUT = fl90::GateOut{};
    };
    if (!made) {
      linear<T, T>(act, qkvgOut, prs, C, 4 * Wd, qkvg);
      if (gateBias) addGateBiasK<T><<<blocks(prs * Wd), 256, 0, STREAM>>>(qkvgOut, gateBias, prs, Wd);
    }
    if constexpr (std::is_same_v<T, half>) {
      const float* m = MASK_ALL_ONES ? nullptr : mask;
      const bool trOut = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
      if (PAIR16 && (!zs::F16 || BF16_PAIR) && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut)) {     // (its GEMMs add bf16 products into the pair; an f16 stream takes the f16 product and addGridK below)
        static const bool gridOut8 = fp8TriHopper() && !(getenv("AF3_GRID_OUT8") && !atoi(getenv("AF3_GRID_OUT8")));
        if (gridOut8 && n >= 128 && g256K8 && !m && (D == 32 || D == 64) && (C % 16) == 0 && (Wd % 16) == 0 && prs <= (size_t)INT_MAX) {
          // Chai-1 reaches the E4M3 ceiling at 8. Select per model, keeping
          // the output projection's reciprocal scale paired with this write.
          static const char* const scaleOverride = getenv("AF3_GRID_OUT8_SC");
          const float gridOut8Sc = scaleOverride ? (float)atof(scaleOverride) :
                                   (M.flag("trunk.dialect.chaiMsaFeatures") ? 4.f : 8.f);
          uint8_t* g8 = scratch<uint8_t>("grid.gathered8", prs * Wd);
          const size_t ors = trOut ? (size_t)Wd : (size_t)n * Wd;
          const size_t ops = trOut ? (size_t)n * Wd : (size_t)Wd;
          if (D == 64) fl90::runGated8<64>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          else fl90::runGated8<32>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          endG256K8();
          static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> outW8;
          static LF_TLS bool outW8Hook = false;
          if (!outW8Hook) {
            FORGET_HOOKS.push_back([] {
              for (auto& kv : outW8) { if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM)); }
              outW8.clear();
            });
            outW8Hook = true;
          }
          const half* wo = Wh(pre + ".outputProjection");
          auto& w8 = outW8[wo];
          if (!w8.first) {
            const size_t e = (size_t)Wd * C;
            const float mx = tri90::absMaxH(wo, e);
            w8.second = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = poolAllocT<uint8_t>(e);
            packMark();
            glu90::packW2e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wo, w8.first, w8.second, Wd, C);
          }
          bf16PairOnly("a pair GEMM");
          fp8GemmTN(C, (int)prs, Wd, 1.f / (gridOut8Sc * w8.second), w8.first, Wd, 0, g8, Wd, 0,
                    pairRow(into(pair), r0 * n, C), C, 0, 1, CUDA_R_16BF, 1.f);
          continue;
        }
        using B16 = __nv_bfloat16;
        B16* g16 = scratch<B16>("grid.gathered", prs * Wd);
        if (flashGrid2RDirect<B16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut)) {
          endG256K8();
          bf16PairOnly("a pair GEMM");
          linear<B16, B16>(g16, reinterpret_cast<B16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
      if (!PAIR16 && !outBias && trOut) {
        half* gh = scratch<half>("grid.gathered", prs * Wd);
        if (flashGrid2RDirect<half>(qkvgOut, bias, stride, m, gh, n, heads, D, rows, scale, true)) {
          endG256K8();
          linear<half, float>(gh, into(pair), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
    }
    T* gathered = scratch<T>("grid.gathered", prs * Wd);
    flashGrid<T>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D,
                 r0, rows, tr, scale);       // (no mask when every token is real: the unmasked kernel)
    endG256K8();
    if (!tr && !outBias) {
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if (tr && !outBias && RESIDUAL_UNTRANSPOSED) {
      // the residual kept untransposed (the parallel pair block's): added at the rows' own positions
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if constexpr (std::is_same_v<T, half>) {
      if (tr && !outBias && !PAIR16) {
        // the output projection added into the pair where it belongs, (j, r), by the GEMM itself (the unfused column
        // direction's two GEMMs strided in place; the gathered-and-scattered arm removed in 40aeaf6)
        linearStrided<T, float>(gathered, Wd, (size_t)n * Wd, into(pair) + r0 * C, (size_t)n * C, C, n, (int)rows, Wd, C,
                                pre + ".outputProjection", 1.f);
        continue;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      if (PAIR16 && !outBias) {     // (a bf16 pair: the product in f16, added where it belongs)
        T* o16 = scratch<T>("grid.out16", prs * C);
        linear<T, T>(gathered, o16, prs, Wd, C, pre + ".outputProjection");
        WITH_P16(addGridK<PT, T><<<blocks((C & 7) == 0 ? prs * C / 8 : prs * C / 4), 256, 0, STREAM>>>(into(pair), o16, n, C, r0, rows, tr));
        continue;
      }
    }
    float* o = scratch<float>("grid.out", prs * C);
    linear<T, float>(gathered, o, prs, Wd, C, pre + ".outputProjection");
    if (outBias) addBiasK<<<blocks(prs * C), 256, 0, STREAM>>>(o, outBias, prs, C);
    WITH_PAIR_T(addGridK<PT, float><<<blocks(prs * C / 4), 256, 0, STREAM>>>(into(pair), o, n, C, r0, rows, tr && !RESIDUAL_UNTRANSPOSED));
  }
  if (mg::splitting(pair)) mg::exchange(tr && !RESIDUAL_UNTRANSPOSED, n, C, PAIR16 ? 2 : 4, n, 1);
}

// Whether a pairformer stack can hold its pair in bf16 (PAIR16): every update it would run has a bf16 form - the
// 128-channel fused triangle (or, where that does not fit, the streaming one from FUSED_WIDE_MIN_TOKENS), the fused
// grid attention and the fused transition - and nothing takes the big-input or parallel paths (the f32 pair's arm on
// the fast path removed in 40aeaf6: --exact is the f32 path)
// (#875) the 16-bit format of a fold's pair, by its width and the card: an f16 stream has the 128-channel Hopper kernels only; the wide
// tracks add bf16 products to the pair in cuBLAS, and pair_tc5's kernels are bf16 throughout. Called where a pair is made
inline bool zPairBf16(int C) { return zs::F16 && !(C == 128 && hopperKernels() && !ptc::ready()); }
inline void zPairSet(int C) { BF16_PAIR = zPairBf16(C); f8a::pairIsBf16(BF16_PAIR); }
inline bool pairBf16Ok(int n, int C, const std::string& B0) {
  // the wider tracks (256, 384, 512): their streaming triangle, the unfused one, the 256-channel and unfused
  // transitions and the unfused grid attention all take a bf16 pair - their big-input forms too (the blocked
  // triangle, the grid attention's streamed norm, the single track's chunked pair logits), which held a wide
  // model's pair in f32 past the line: IntelliFold-2 at 960 tokens 36.6 s there against 34.1 on the ordinary paths
  // (Ampere on: on a Colab T4, which has no f32 -> bf16 conversion instruction, it was level or slower - protenix2's
  // trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 -> 14603/14694 - where the 128-channel track's
  // was 2.7% faster)
  // (any width a multiple of 64 since glu80.cuh: Mol-1's 448 took its pair in f32 for being none of 256, 384 or 512, though every
  // update there - the unfused triangle and grid attention, the generic transition - takes a bf16 pair. Mol-1 at 512 tokens:
  // A100 6.08 -> 5.79 s, GH200 2.69 -> 2.47, RTX PRO 6000 4.63 -> 4.24; its 5CAJ fold 0.118 A from the f32 pair's)
  if (C != 128) return C % 64 == 0 && bf16Tensor();
  bool narrow = triFusedFits<__nv_bfloat16>();
  bool wide = n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(128));
  std::string A = B0 + ".pairAttention1";
  // (a grid attention with biases - rf3's gating query and output projection - runs the unfused kernels, which take a
  // bf16 pair as the wide tracks' do: the output bias is added in f32 and the sum laid into the pair by addGridK<PT>)
  const bool biased = hasW(A + ".gatingQueryBias") || hasW(A + ".outputProjectionBias");
  bool grid = biased || (gridFusedFits() &&
              (int)M.meta(A + ".heads") * (int)M.meta(A + ".dimension") == 128 && (int)M.meta(A + ".heads") <= 16);
  int I = (int)(lenW(B0 + ".pairTransition.transition1") / (2 * (size_t)C));
  bool tr = fitsSmem((size_t)16 * 4 * 2 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) && I % 16 == 0;
  return (narrow || wide) && grid && tr;
}
// The five pair updates of a pairformer/MSA/template block, in AF3's order.
// releaseBetween: each update's scratch given back before the next (the template stack on a card short of room,
// where the triangle's whole-form buffers - 1.8 GB at 1530 tokens - otherwise sat beside the grid attention's) -
// Shared Tin E8 fusion override check (both tout90::FUSE_TIN8 and gout90::FUSE_TIN8).
inline bool tin8FuseEnvOk() {
  static const bool skipRows8 = !(getenv("AF3_TIN_ROWS") && !atoi(getenv("AF3_TIN_ROWS")));
  static const bool tin3Env8 = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
  static const bool tinSwzEnv8 = !(getenv("AF3_TIN_SWZ") && !atoi(getenv("AF3_TIN_SWZ")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
  static const bool tinFoldEnv8 = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
  constexpr bool tinFoldEnv8 = false;
#endif
  static const bool tin8HaccEnv8 = !(getenv("AF3_TIN8_HACC") && !atoi(getenv("AF3_TIN8_HACC")));
  return skipRows8 && tin3Env8 && tinSwzEnv8 && tinFoldEnv8 && tin8HaccEnv8;
}
// cheap since the scratch pool hands the triangle's pages to the grid attention (common.cuh, scratchPool)
template <class T>
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false,
                 const std::string& nextOutPre = "",
                 const std::function<void(gout90::FuseTin8&)>& armLnh = nullptr) {
  if constexpr (std::is_same_v<T, half>) {
    static const bool toutTin8Env = !(getenv("AF3_TOUT_TIN8") && !atoi(getenv("AF3_TOUT_TIN8")));
    static const bool tin3Env8 = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
    static const bool tinFoldEnv8 = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
    constexpr bool tinFoldEnv8 = false;
#endif
    static const bool tinFast8 = !(getenv("AF3_TIN_FAST") && !atoi(getenv("AF3_TIN_FAST")));
    static const bool e8Edge8 = getenv("AF3_TIN_E8_EDGE") && atoi(getenv("AF3_TIN_E8_EDGE")) != 0;
    const size_t pairs = (size_t)n * n;
    if (toutTin8Env && tin8FuseEnvOk() && tin90::tinE8On() &&
        hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && C == 128 &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween &&
        !TIGHT_STACK && !shortPair(pairs, C) && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = trianglePlaneSize(n, C);
      const bool useEdge8 = tri90::smCount() >= 114 && n < np8 && np8 <= (n / 64) * 64 + 32 &&
          ((n >= 193 && n <= 207) || (n >= 257 && n <= 268) || (tinFast8 && tin90::edge513() && n >= 513 && n <= 528)) &&
          !(n <= 207 && !e8Edge8);
      if (!useEdge8 && (np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        const uint8_t* win8 = tin90::tinE8Weight(tin90::packed4iFolded64<true>(
            Wh(inPre + ".projection"), Wh(inPre + ".gate"),
            W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset")));
        if (win8) {
          tout90::FUSE_TIN8 = { true, false, MASK_ALL_ONES ? nullptr : mask, win8, nullptr, nullptr, n, np8 };
        }
      }
    }
    static const int toutTin16Env = getenv("AF3_TOUT_TIN16") ? atoi(getenv("AF3_TOUT_TIN16")) : -1;
    static const int toutTin16_3wgEnv = getenv("AF3_TOUT_TIN16_3WG") ? atoi(getenv("AF3_TOUT_TIN16_3WG")) : -1;
    static const int toutTin16MinNEnv = getenv("AF3_TOUT_TIN16_MINN") ? atoi(getenv("AF3_TOUT_TIN16_MINN")) : -1;
    const int toutTin16MinN = toutTin16MinNEnv >= 0 ? toutTin16MinNEnv : (tout90::tt16HaccOn() && pTrim16On(n) ? 512 : 640);
    static const bool tin16P16Ok = !(getenv("TIN90_P16") && !atoi(getenv("TIN90_P16")));
    static const bool tin16_3wgFlagsOk =
        tin3Env8 && tinFoldEnv8 &&
        !(getenv("AF3_TIN_N64PP") && !atoi(getenv("AF3_TIN_N64PP"))) &&
        !(getenv("AF3_TIN_PK") && !atoi(getenv("AF3_TIN_PK"))) &&
        (!getenv("AF3_TIN_HACC") || atoi(getenv("AF3_TIN_HACC")) >= 2) &&
        !(getenv("AF3_TOUT_FOLD") && !atoi(getenv("AF3_TOUT_FOLD")));
    const bool toutTin16_3wgOn = (toutTin16_3wgEnv >= 0 ? toutTin16_3wgEnv != 0 : (tri90::smCount() >= 132 && n >= toutTin16MinN)) &&
                                 (toutTin16Env != 0) && tin16P16Ok && tin16_3wgFlagsOk;
    // toutgTin90K16 (2-WG) wins on 114-SM PCIe; on >=132-SM H100 SXM, shared-slot 3-WG toutgTin90K16_3WG wins >=640 (800..1400) in both 16p & 16a!
    const bool toutTin16On = (toutTin16Env >= 0 ? toutTin16Env != 0 : (tri90::smCount() < 132)) && tin16P16Ok;
    if ((toutTin16_3wgOn || toutTin16On) && hopperKernels() && PAIR16 && bf16Tensor() && !fp8TriHopper() && !fp8Tensor() &&
        C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween &&
        !TIGHT_STACK && !shortPair(pairs, C) && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = trianglePlaneSize(n);
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        if (toutTin16_3wgOn && !tc16::halfOk(np8, np8)) {
          tout90::FUSE_TIN16 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                                 MASK_ALL_ONES ? nullptr : mask,
                                 tin90::packed4iFolded64<true>(Wh(inPre + ".projection"), Wh(inPre + ".gate"),
                                                               W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset")),
                                 nullptr, nullptr, n, np8, true };
        } else if (toutTin16On) {
          tout90::FUSE_TIN16 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                                 MASK_ALL_ONES ? nullptr : mask,
                                 tin90::packed4i(Wh(inPre + ".projection"), Wh(inPre + ".gate")),
                                 nullptr, nullptr, n, np8, false };
        }
      }
    }
  }
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); stage("tri.out");
  if (!tout90::FUSE_TIN8.done) tout90::FUSE_TIN8 = {};
  if (!tout90::FUSE_TIN16.done) tout90::FUSE_TIN16 = {};
  if constexpr (std::is_same_v<T, half>) {
    static const int toutGinMode = getenv("AF3_TOUT_GIN") ? atoi(getenv("AF3_TOUT_GIN")) : 1;
    const size_t pairs = (size_t)n * n;
    const bool shortP = shortPair(pairs, C);
    const bool allowLeanTg = shortP && gridLeanChainMode() >= 2 && !TIGHT_STACK && !mg::splitting(pair) && n > 1400;
    if (toutGinMode > 0 && hopperKernels() && PAIR16 && C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO &&
        !RESIDUAL_UNTRANSPOSED && ((!releaseBetween && !shortP) || allowLeanTg) && !TIGHT_STACK && gridFusedFits() &&
        MASK_ALL_ONES && n >= h90TriMin() && n >= h90Min() && M.has(pre + ".pairAttention1.heads")) {
      const int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
      const int Wd = heads * D;
      const bool f8 = D == 32 && fp8Attn();
      if (heads == 4 && Wd == 128 && !f8) {
        size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
        const size_t perRow = (size_t)n * (5 * Wd * 2);
        const size_t maxR = std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
        R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
        const bool k8 = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
        static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
        const bool q8 = k8 && q8on;
        static const bool chain = !(getenv("AF3_GRID_CHAIN") && !atoi(getenv("AF3_GRID_CHAIN")));
        // (8-bit: row gin fused into toutGin90K up to 1,400 tokens, as neon 989d9ade - was 13 * BK = 832. GH200 8b totals -34 / -70 /
        // -55 ms at 1,000 / 1,200 / 1,400; not bit-identical (the fused path's own Q/K rounding) but as close to the 16-bit fold or
        // closer: CA RMSD 0.709 vs 0.713, 0.797 vs 0.926, 2.447 vs 2.633 A. AF3_CHAIN8_MAX=832: the old bound)
        static const int ext8 = std::min(gridChainMax(), getenv("AF3_CHAIN8_MAX") ? atoi(getenv("AF3_CHAIN8_MAX")) : gridChainMax());
        const bool extend = k8 ? q8 && n <= ext8 : n <= gridChainMax();
        if (chain && extend && R == maxR && R < (size_t)n) {
          const size_t last = n % R ? n % R : R;
          const size_t bytes = (size_t)n * perRow + 128 * 4 * Wd * sizeof(half) +
                               (size_t)heads * n * gridBiasStride(n) * sizeof(half);
          static const bool chainAll = !(getenv("AF3_GRID_CHAIN") && atoi(getenv("AF3_GRID_CHAIN")) == 1);   // (as the grid's own, above)
          if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) &&
              !hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
              !hasW(pre + ".pairAttention2.gatingQueryBias") && !hasW(pre + ".pairAttention2.outputProjectionBias") &&
              lever(allowLeanTg ? "grid.toutChain" : "grid.chain", bytes, {"tg.qkvg", "tg.bias", "grid.gathered"}))
            R = n;
        }
        // (8-bit from any size: the 320-token floor predates toutGin90K's next-tile prefetch - since, fused wins at 128-261 tokens
        // on a GH200, -2.0 to -5.6 ms of trunk; never under the fused triangle path's own 80. AF3_TOUTGIN8_MIN=320: the old floor)
        static const int tg8Min = getenv("AF3_TOUTGIN8_MIN") ? atoi(getenv("AF3_TOUTGIN8_MIN")) : 0;
        if (R == (size_t)n && (!k8 || (q8 && (toutGinMode >= 2 || n >= std::max(tg8Min, FUSED_WIDE_MIN_TOKENS))))) {
          const int stride = gridBiasStride(n);
          const std::string gPre = pre + ".pairAttention1";
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          half* tgBias = scratch<half>("tg.bias", (size_t)heads * n * stride);
          half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd);
          const float qs = q8 ? (1.f / sqrtf((float)D) * LOG2E) : 0.f;
          const float vs = fl90::pvHaccVScale(n, heads, D, k8, q8);
          tout90::FUSE_GIN = { true, false, k8, q8, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                               Wh(qkvg), Wh(wb), tgQkvg, tgBias, heads, stride, qs, vs };
          if (fl90::qhOn() && !k8) tout90::FUSE_GIN.qhs = 1.f / sqrtf((float)D) * LOG2E;   // (QH: toutGin writes the f16 queries at the score scale)
          // (#1237 K1+K2, AF3_ROWCOL1=1, 16a2 level 2, default off) Arm dual Row+Col emission when K1+K2 are eligible.
          tout90::FUSE_GIN_COL = {};
          const std::string cPre = pre + ".pairAttention2";
          static const bool rcConf = getenv("AF3_ROWCOL1_CONF") && atoi(getenv("AF3_ROWCOL1_CONF")) != 0;
          static const int rcShort = getenv("AF3_ROWCOL1_SHORT") ? atoi(getenv("AF3_ROWCOL1_SHORT")) : 769;   // (claude: from this size every n, not only blk32kOn's; 0 off)
          const bool rcBlockOk = rcConf || pre.rfind("confidence.", 0) != 0;
          const bool rc16Arm = gout90::rowColEnv() && rcBlockOk && !fp8TriHopper() && !k8 && !q8 && hopperKernels() && bf16Tensor() &&
              n >= h90Min() && (fl90::blk32kOn(n) || (rcShort > 0 && n >= rcShort)) && fl90::q8On16(n) && !fl90::CONF_LAST_BLOCK &&
              !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !shortPair(pairs, C) && !TIGHT_STACK &&
              !mg::splitting(pair) && PAIR16 && C == 128 && heads == 4 && D == 32 && !RESIDUAL_INTO && MASK_ALL_ONES &&
              hasW(pre + ".pairTransition.transition1") && lenW(pre + ".pairTransition.transition1") == (size_t)2 * 128 * 512 &&
              gout90::willGath8Trans16(n) && gout90::gt3GateFold(n) && M.has(cPre + ".heads") &&
              !hasW(gPre + ".gatingQueryBias") && !hasW(gPre + ".outputProjectionBias") &&
              !hasW(cPre + ".gatingQueryBias") && !hasW(cPre + ".outputProjectionBias") &&
              lever("grid.rowcol1", (pairs + 128) * 4 * Wd * sizeof(half) + (size_t)heads * n * stride * sizeof(half) + pairs * Wd * sizeof(half),
                    {"tg.col.qkvg", "tg.col.bias", "gridrow.gathered"});
          if (rc16Arm) {
            const std::string cQkvg = qkvgWeight(cPre, C, Wd, true);
            const std::string cWb   = paddedColumns(cPre + ".pairBiasProjection", C, heads, 16);
            half* cBias = scratch<half>("tg.col.bias", (size_t)heads * n * stride);
            half* cQkvgBuf = scratch<half>("tg.col.qkvg", (pairs + 128) * 4 * Wd);
            tout90::FUSE_GIN_COL.want = true;
            tout90::FUSE_GIN_COL.swapBias = swap;
            tout90::FUSE_GIN_COL.g_gin = W(cPre + ".actNormScale");
            tout90::FUSE_GIN_COL.b_gin = W(cPre + ".actNormOffset");
            tout90::FUSE_GIN_COL.Wq = Wh(cQkvg);
            tout90::FUSE_GIN_COL.Wb = Wh(cWb);
            tout90::FUSE_GIN_COL.out = cQkvgBuf;
            tout90::FUSE_GIN_COL.bias = cBias;
            tout90::FUSE_GIN_COL.heads = heads;
            tout90::FUSE_GIN_COL.stride = stride;
            tout90::FUSE_GIN_COL.vScale = vs;
          }
        }
      }
    }
  }
  tin90::stLateAt(1);
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); stage("tri.in");
  tout90::FUSE_TIN8 = {};
  tout90::FUSE_TIN16 = {};
  if (!tout90::FUSE_GIN.done) {
    tout90::FUSE_GIN = {};
    if (releaseBetween) releaseScratch({ "tg." });
  }
  if (!tout90::FUSE_GIN_COL.done) tout90::FUSE_GIN_COL = {};
  if (releaseBetween) releaseScratch({ "tri.", "trib." });
  // (Mol-1's PairMixer blocks carry no triangle attention, and run without it)
  bool transDone = false;
  if (M.has(pre + ".pairAttention1.heads")) {
    int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
    if constexpr (std::is_same_v<T, half>) {
      const std::string colPre = pre + ".pairAttention2";
      if (!mg::splitting(pair) && PAIR16 && C == 128 && heads == 4 && D == 32 && !RESIDUAL_INTO && MASK_ALL_ONES &&
          !hasW(colPre + ".gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
          !hasW(colPre + ".outputProjectionBias")) {
        std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
        std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
        gout90::FUSE_GIN = {};
        gout90::FUSE_GIN.want = true;
        gout90::FUSE_GIN.swapBias = swap;
        gout90::FUSE_GIN.gmQ = W(colPre + ".actNormScale");
        gout90::FUSE_GIN.btQ = W(colPre + ".actNormOffset");
        gout90::FUSE_GIN.WqCol = Wh(colQkvg);
        gout90::FUSE_GIN.WbCol = Wh(colWb);
        gout90::FUSE_GIN.qs = 1.f / sqrtf((float)D) * LOG2E;
        // (fable #1237 K2 + gemini K1, AF3_ROWCOL1=1 16a2 / AF3_ROWCOL8=1 8a2, default off: row and column attention from one copy of the pair - gout90::ROWCOL.)
        gout90::ROWCOL = {};
        static const bool rcK2Only = getenv("AF3_ROWCOL1_K2ONLY") && atoi(getenv("AF3_ROWCOL1_K2ONLY")) != 0;
        static const bool rc8K2Only = getenv("AF3_ROWCOL8_K2ONLY") && atoi(getenv("AF3_ROWCOL8_K2ONLY")) != 0;
        const bool rcCanK2 = gout90::rowColEnv() && !fp8TriHopper() && hopperKernels() && bf16Tensor() &&
            n >= h90Min() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !shortPair((size_t)n * n, C) && !TIGHT_STACK &&
            !hasW(pre + ".pairAttention1.gatingQueryBias") &&
            hasW(pre + ".pairTransition.transition1") &&
            lenW(pre + ".pairTransition.transition1") == (size_t)2 * 128 * 512 && gout90::willGath8Trans16(n) && gout90::gt3GateFold(n);
        const std::string rowPre = pre + ".pairAttention1";
        static const bool rc8Conf = !(getenv("AF3_ROWCOL8_CONF") && atoi(getenv("AF3_ROWCOL8_CONF")) == 0);
        const bool rc8BlockOk = rc8Conf || pre.rfind("confidence.", 0) != 0;
        static const bool rc8K8On = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
        static const bool rc8Q8On = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
        static const int pv8_rc8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
        const float vs_rc8 = fl90::pvHaccVScale(n, heads, D, true, true);
        const bool rc8Whole721 = fl90::edgeV8T(n) && fl90::pvHaccPlan(n, 4, 32, true, true).mode == 3;
        const bool rc8UseEdge = ((n % 64) >= 1 && (n % 64) <= 16) && !(pv8_rc8 >= 4 && fl90::flS8_400(n)) && !rc8Whole721;
        static const bool rc8Gin90On = !(getenv("AF3_GIN90") && !atoi(getenv("AF3_GIN90")));
        const bool rc8CanColOnly = gout90::rowCol8Env() && fp8TriHopper() && rc8K8On && rc8Q8On &&
            n >= fl90::qkv8MinL() && pv8_rc8 >= 4 && fl90::v8tWindow(n, pv8_rc8) &&
            fl90::kv8pOn(n) && !rc8UseEdge && fl90::compactQEnv() > 0 && fl90::v8onlyEnv() &&
            fl90::v8onlySafe(vs_rc8);
        const bool rc8CanK2 = (rc8CanColOnly || rc8K2Only) &&
            gout90::rowCol8Env() && fp8TriHopper() && hopperKernels() && bf16Tensor() &&
            rc8K8On && rc8Q8On && rc8Gin90On && rc8BlockOk && !fl90::CONF_LAST_BLOCK && !fl90::TRI_KEY_PASS &&
            PAIR16 && C == 128 && heads == 4 && D == 32 && gridFusedFits() && !RESIDUAL_UNTRANSPOSED &&
            MASK_ALL_ONES && !fp8Attn() && lfmath::allowApprox2() &&
            !mg::splitting(pair) && !RESIDUAL_INTO &&
            n >= h90Min() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !shortPair((size_t)n * n, C) && !TIGHT_STACK &&
            fl90::willOut8_8(n) &&
            !hasW(rowPre + ".gatingQueryBias") && !hasW(rowPre + ".outputProjectionBias") &&
            !hasW(colPre + ".gatingQueryBias") && !hasW(colPre + ".outputProjectionBias") &&
            !hasW(pre + ".pairTransition.transition1Bias") && !hasW(pre + ".pairTransition.transition2Bias") &&
            hasW(pre + ".pairTransition.transition1") &&
            lenW(pre + ".pairTransition.transition1") == (size_t)2 * 128 * 512 &&
            lever("grid.rowcol8", (size_t)n * n * (size_t)(heads * D) * sizeof(half), {"gridrow.gathered"}) &&
            gout90::willRowCol8K2(n, Wh(rowPre + ".outputProjection"), Wh(qkvgWeight(rowPre, C, heads * D, true)),
                                  W(rowPre + ".actNormScale"), W(rowPre + ".actNormOffset"),
                                  Wh(colPre + ".outputProjection"), Wh(colQkvg), W(colPre + ".actNormScale"), W(colPre + ".actNormOffset"),
                                  Wh(pre + ".pairTransition.transition1"), Wh(pre + ".pairTransition.transition2"));
        if ((rcCanK2 && (tout90::FUSE_GIN_COL.done || rcK2Only)) || rc8CanK2) {
          gout90::ROWCOL.want = true;
          gout90::FUSE_GIN.want = false;
        } else if (tout90::FUSE_GIN_COL.done) {
          fprintf(stderr, "pairUpdates: toutGinBoth90 ran but K2 ROWCOL cannot arm (n=%d)\n", n); lfExit(1);
        }
      }
    }
    tin90::stLateAt(2);
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap); stage("grid.row");
    tout90::FUSE_GIN = {};
    gout90::FUSE_GIN.want = false;
    if constexpr (std::is_same_v<T, half>) {
      const std::string trP = pre + ".pairTransition";
      if (!mg::splitting(pair) && PAIR16 && C == 128 && !RESIDUAL_INTO && hasW(trP + ".transition1") &&
          lenW(trP + ".transition1") == (size_t)2 * 128 * 512) {
        gout90::FUSE_TRANS = { true, false, false, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                               nullptr, nullptr, Wh(trP + ".transition1"), Wh(trP + ".transition2") };
      }
    }
    tin90::stLateAt(3);
    int gtTinNextSlot = -1;
    if constexpr (std::is_same_v<T, half>) {
      // AF3_GT_TIN: unset (<0) = auto (n >= 960 with non-edge wave overhead dW <= 1, plus non-edge n in 832..959 where tilesT == tilesE),
      // 0 = force off, 1 = force on.
      static const int gtTinEnv = getenv("AF3_GT_TIN") ? atoi(getenv("AF3_GT_TIN")) : -1;
      auto gtTinAuto = [&](int L) -> bool {
        if (gout90::gtTinEdgeOn(L)) return true;
        if (L < 832) return false;
        const int sms = tri90::smCount();
        const int rem = L & 63;
        const int tilesT = L * ((L + 63) / 64);
        const int wT = (tilesT + 3 * sms - 1) / (3 * sms);
        int tilesE = tilesT;
        if (rem > 0 && rem <= 16) tilesE = L * (L / 64) + (L + 3) / 4;
        else if (rem > 16 && rem <= 32) tilesE = L * (L / 64) + (L + 1) / 2;
        else if (rem > 32 && rem <= 48 && gout90::gtE48Auto(L, sms)) tilesE = L * (L / 64) + 3 * ((L + 3) / 4);
        const int wE = (tilesE + 3 * sms - 1) / (3 * sms);
        return L >= 960 ? (wT - wE) <= 1 : (tilesT == tilesE);
      };
      const bool gtTinOn = gtTinEnv >= 0 ? gtTinEnv != 0 : gtTinAuto(n);
      if (gtTinOn && (gout90::FUSE_GIN.done || (gout90::ROWCOL.have && fp8TriHopper())) &&
          !(gout90::ROWCOL.have && (n & 63) != 0 && !gout90::gtTinEdgeOn(n)) &&
          tin8FuseEnvOk() && !nextOutPre.empty() && gout90::FUSE_TRANS.want && !tci8::convOnly() &&
          gout90::canFuseTin8(n) &&
          !hasW(pre + ".pairAttention2.gatingQueryBias") && !hasW(pre + ".pairAttention2.outputProjectionBias") &&
          hopperKernels() && PAIR16 && bf16Tensor() && C == 128 && tin90::tinE8On() &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween &&
          !TIGHT_STACK && !shortPair((size_t)n * n, C) && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS &&
          lenW(nextOutPre + ".projection") == (size_t)2 * C * C) {
        const int np8 = trianglePlaneSize(n, C);
        static const bool tinFast8 = !(getenv("AF3_TIN_FAST") && !atoi(getenv("AF3_TIN_FAST")));
        static const bool e8Edge8 = getenv("AF3_TIN_E8_EDGE") && atoi(getenv("AF3_TIN_E8_EDGE")) != 0;
        const bool useEdge8 = tri90::smCount() >= 114 && n < np8 && np8 <= (n / 64) * 64 + 32 &&
            ((n >= 193 && n <= 207) || (n >= 257 && n <= 268) || (tinFast8 && tin90::edge513() && n >= 513 && n <= 528)) &&
            !(n <= 207 && !e8Edge8);
        if (!useEdge8 && (np8 % 16) == 0) {
          const int covWas = COV_BLOCK; if (covWas >= 0) COV_BLOCK = covWas + 1;      // (the next block's weight)
          const uint8_t* win8 = tin90::tinE8Weight(tin90::packed4iFolded64<true>(
              Wh(nextOutPre + ".projection"), Wh(nextOutPre + ".gate"),
              W(nextOutPre + ".leftNormInputScale"), W(nextOutPre + ".leftNormInputOffset")));
          COV_BLOCK = covWas;
          const size_t cs8 = (size_t)np8 * np8;
          if (win8 && lever("gt.tin8", 2 * cs8 * C, {"gt.a8", "gt.b8"})) {
            uint8_t* gtA8 = scratch<uint8_t>("gt.a8", cs8 * C);
            uint8_t* gtB8 = scratch<uint8_t>("gt.b8", cs8 * C);
            static LF_TLS std::map<std::pair<const void*, const void*>, std::tuple<uint64_t, int, int>> zeroedGt;
            static LF_TLS const bool hookGt = (FORGET_HOOKS.push_back([] { zeroedGt.clear(); }), true);
            (void)hookGt;
            const auto gtKey = std::make_pair((const void*)gtA8, (const void*)gtB8);
            const auto gtShape = std::make_tuple((uint64_t)SCRATCH_RELEASES, n, np8);
            if (n < np8) {
              auto zit = zeroedGt.find(gtKey);
              if (zit == zeroedGt.end() || zit->second != gtShape) {
                CK(cudaMemsetAsync(gtA8, 0, cs8 * C, STREAM));
                CK(cudaMemsetAsync(gtB8, 0, cs8 * C, STREAM));
                zeroedGt[gtKey] = gtShape;
              }
            } else {
              zeroedGt.erase(gtKey);
            }
            gout90::FuseTin8 ft{};
            ft.want = true;
            ft.mask = MASK_ALL_ONES ? nullptr : mask;
            ft.win8 = win8;
            ft.a8 = gtA8;
            ft.b8 = gtB8;
            ft.L = n;
            ft.Lp = np8;
            gtTinNextSlot = tci8::foldOn() ? triP8Slot(nextOutPre, true) : -1;
            if (tci8::site(gtTinNextSlot) && !tci8::convOnly()) {
              ft.i8A = tci8::scaleA(gtTinNextSlot);
              ft.i8B = tci8::scaleB(gtTinNextSlot);
            }
            if (armLnh) armLnh(ft);
            gout90::FUSE_TIN8 = ft;
          }
        }
      }
    }
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap); stage("grid.col");
    if (gout90::ROWCOL.have) { fprintf(stderr, "pairUpdates: the row attention's output was never applied (row + column form, n=%d)\n", n); lfExit(1); }
    if (tout90::FUSE_GIN_COL.done) { fprintf(stderr, "pairUpdates: toutGinBoth90 column outputs were never consumed (n=%d)\n", n); lfExit(1); }
    gout90::ROWCOL = {};
    tout90::FUSE_GIN_COL = {};
    gout90::FUSE_TIN8.beforeLaunch = nullptr;
    if (gout90::FUSE_TIN8.done) {
      if (gout90::FUSE_TIN8.i8Ran && gtTinNextSlot >= 0) tci8::gavePlanes(gtTinNextSlot);
    } else {
      gout90::FUSE_TIN8 = {};
    }
    gout90::FUSE_GIN = {};
    transDone = gout90::FUSE_TRANS.doneRows == (size_t)n * n;
    if (gout90::FUSE_TRANS.doneRows && !transDone) { fprintf(stderr, "pairUpdates: partial goutTrans90 fusion\n"); lfExit(1); }
    gout90::FUSE_TRANS = {};
    if (releaseBetween) releaseScratch({ "grid.", "gridrow.", "tg." });
  }
  tin90::stLateAt(4);
  if (!transDone) {
    if (mg::splitting(pair)) {       // (multi-GPU: this rank's rows, then the others')
      int lo, hi; mg::myShare(pair, n, 1, lo, hi);
      transition<T>(pairRow(pair, (size_t)lo * n, C), (size_t)(hi - lo) * n, C, transitionFactor, pre + ".pairTransition");
      mg::exchange(false, n, C, PAIR16 ? 2 : 4, n, 1);
    } else transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition");
  }
  stage("transition");
  if (releaseBetween) releaseScratch({ "tr." });
}
