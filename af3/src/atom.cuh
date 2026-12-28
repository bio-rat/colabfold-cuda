// The per-atom conditioning and the atom cross-attention encoder, which builds the
// 384 atom columns of target_feat and runs again inside every denoiser call.
// Transcribed from src/af3/diffusion/{atom-conditioning,atom-encoder}-reference.js. f32.
#pragma once
#include "pairtrack.cuh"
#include "atomffn90ln.cuh"   // (Hopper: the atom blocks' transition in one kernel)
#include "../../plm/esm2.cuh"

// The adaptive LayerNorm's two forms: AlphaFold 3's sigmoid(scale) * LN(x; eps 1e-5) + shift, and chai-1's
// (scale + 1) * LN(x; eps 0.1) + shift (af3-any-model diffusion_transformer.py's chai adaLN: the conditioning is
// not normalised and the scale has no bias). The +1 is folded into the scale where it is made (adaCond), so a
// kernel reads the multiplier as is; set once a model, by setAdaMode, since every adaLN of one model is one form.
// (a template parameter, RAW, not a device variable: reading the epsilon from memory changed how AlphaFold 3's
// kernels compiled and moved its folds - so each mode is its own instantiation and AF3's is the code it was)
#define ADA(s) (RAW ? (s) : sigm(s))
#define ADA_EPS (RAW ? 0.1f : 1e-5f)
inline LF_TLS bool ADA_RAW = false;
inline void setAdaMode(bool chai) { ADA_RAW = chai; }
struct Gather { const int* idx; const float* mask; int count; };
struct AtomShape { int tokens, dense, subsets, queries, keys; };
#include "atom_toma.cuh"
inline Gather gatherOf(const std::string& name) {
  if (ATOM_TOMA_OVR) {
    if (name == "batch.tokenAtomsToQueries") return ATOM_TOMA_OVR->t2q;
    if (name == "batch.queriesToTokenAtoms") return ATOM_TOMA_OVR->q2t;
    if (name == "batch.queriesToKeys")       return ATOM_TOMA_OVR->q2k;
    if (name == "batch.tokensToQueries")     return ATOM_TOMA_OVR->tq;
    if (name == "batch.tokensToKeys")        return ATOM_TOMA_OVR->tk;
  }
  return { Idev(name + ".indices"), Fdev(name + ".mask"), (int)M.len(name + ".indices") };
}
// Diffusion samples in flight through the denoiser's per-step path: every per-sample tensor is
// NS copies, sample-major, and what the samples share (the conditioning, masks, the attention
// biases, the adaptive LayerNorms' scales) is read at (row % one sample's rows).
inline LF_TLS int NS = 1;
// out[index] = mask ? source[indices[index]] : 0; over `ns` samples, sample k reading source rows
// offset by k * srcRows
__global__ void convertK(const int* idx, const float* mask, const float* src, float* out, int count, int C,
                         size_t srcRows, int ns) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)ns * count * C) return;
  size_t i = t / C; int c = (int)(t % C);
  int g = (int)(i % count); size_t k = i / count;
  out[t] = mask[g] != 0 ? src[((size_t)idx[g] + k * srcRows) * C + c] : 0.f;
}
inline void convert(const Gather& g, const float* src, float* out, int C, size_t srcRows = 0, int ns = 1) {
  convertK<<<blocks((size_t)ns * g.count * C), 256, 0, STREAM>>>(g.idx, g.mask, src, out, g.count, C, srcRows, ns);
}
// one channel, the index clamped to the source (a gather whose indices are written for another array: stock AF3's keys'
// reference space, keysUidFromQueriesLayout off - a masked entry may point past the end)
__global__ void convertClampK(const int* idx, const float* mask, const float* src, size_t srcLen, float* out, int count) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count) return;
  size_t i = (size_t)idx[t] < srcLen ? (size_t)idx[t] : srcLen - 1;
  out[t] = mask[t] != 0 ? src[i] : 0.f;
}
__global__ void intToFloatK(const int* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (float)in[i];
}
// LayerNorm with the TWO-PASS variance (this module's convention), optional scale/offset.
template <int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST == 768 ? 4 : 6)
layerNormSlowK(const float* __restrict__ in, float* __restrict__ out, size_t rows, int C,
               const float* __restrict__ scale, const float* __restrict__ offset) {
  int lane = threadIdx.x & 31;
  if constexpr (C_CONST == 16) {
    // 2 rows per warp (16 lanes per row, 1 float per lane): bit-identical butterfly reduction to 32-lane warp
    size_t row = (size_t)blockIdx.x * (blockDim.x / 16) + (threadIdx.x >> 4);
    if (row >= rows) return;
    int c = threadIdx.x & 15;
    const float* x = in + row * 16;
    float* y = out + row * 16;
    float xv = __ldg(x + c), s = xv;
    for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 16, d = xv - mean, v = d * d;
    for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 16 + 1e-5f);
    y[c] = d * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
    return;
  }
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  if constexpr (C_CONST >= 64 && (C_CONST % 32) == 0) {
    constexpr int K = C_CONST / 32;
    const float* x = in + row * C_CONST;
    float* y = out + row * C_CONST;
    float xv[K], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) { int c = lane + k * 32; xv[k] = __ldg(x + c); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C_CONST;
#pragma unroll
    for (int k = 0; k < K; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / C_CONST + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      y[c] = (xv[k] - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
    }
    return;
  }
  const float* x = in + row * C;
  float* y = out + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += __ldg(x + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = __ldg(x + c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = (__ldg(x + c) - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
}
inline void layerNormSlow(const float* in, float* out, size_t rows, int C, const float* scale,
                          const float* offset) {
  if (C == 16) layerNormSlowK<16><<<(unsigned)((rows + 15) / 16), 256, 0, STREAM>>>(in, out, rows, 16, scale, offset);
  else if (C == 64) layerNormSlowK<64><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, 64, scale, offset);
  else if (C == 128) layerNormSlowK<128><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, 128, scale, offset);
  else if (C == 256) layerNormSlowK<256><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, 256, scale, offset);
  else if (C == 384) layerNormSlowK<384><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, 384, scale, offset);
  else if (C == 768) layerNormSlowK<768><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, 768, scale, offset);
  else layerNormSlowK<0><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(in, out, rows, C, scale, offset);
}
inline const float* Wopt(const std::string& k) { return hasW(k) ? W(k) : nullptr; }

// ---------------------------------------------------------------- per-atom conditioning
__global__ void perAtomK(const float* pos, const float* mask, const int* element, const float* charge,
                         const int* nameChars, const float* Wpos, const float* Wmask, const float* Welem,
                         const float* Wcharge, const float* Wname, const float* bias, float* act,
                         int rows, int C, bool rawCharge) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  int r = (int)(t / C), c = (int)(t % C);
  float p0 = pos[r * 3], p1 = pos[r * 3 + 1], p2 = pos[r * 3 + 2];
  float m = mask[r], ch = rawCharge ? charge[r] : asinhf(charge[r]);
  float v = ((p0 * Wpos[c]) + p1 * Wpos[C + c]) + p2 * Wpos[2 * C + c];
  if (bias) v += bias[c];
  v += m * Wmask[c];
  int z = element[r];
  if (z >= 0 && z < 128) v += Welem[(size_t)z * C + c];
  v += ch * Wcharge[c];
  float name = 0;
  for (int k = 0; k < 4; ++k) {
    int code = nameChars[r * 4 + k];
    if (code >= 0 && code < 64) name += Wname[(size_t)(k * 64 + code) * C + c];
  }
  v += name;
  act[t] = v * m;
}
// The reference embedding's prefix is "targetFeat.reference" for target_feat and
// "atomReference" for the diffusion head; the two are the same tensors.
inline float* perAtomConditioning(const std::string& ref, int rows) {
  int C = (int)M.meta(ref + ".channels");
  float* act = scratch<float>(ref + ".cond", (size_t)rows * C);
  perAtomK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(
    Fdev("batch.refPos"), Fdev("batch.refMask"), Idev("batch.refElement"), Fdev("batch.refCharge"),
    Idev("batch.refAtomNameChars"), W(ref + ".embedRefPos"), W(ref + ".embedRefMask"),
    W(ref + ".embedRefElement"), W(ref + ".embedRefCharge"), W(ref + ".embedRefAtomName"),
    Wopt(ref + ".embedAtomFeaturesBias"), act, rows, C, M.flag("trunk.dialect.rawRefCharge"));
  return act;
}

// ---------------------------------------------------------------- the encoder's pieces
// x[r] *= m[r % period]
__global__ void scaleByRowK(float* __restrict__ x, const float* __restrict__ m, size_t rows, int C, size_t period) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)x) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t < n4) {
      size_t r = ((c4 & (c4 - 1)) == 0) ? (t >> (__ffs(c4) - 1)) : (n4 <= UINT32_MAX ? (unsigned)t / (unsigned)c4 : t / (size_t)c4);
      size_t pr = r < period ? r : (r <= UINT32_MAX ? (unsigned)r % (unsigned)period : r % period);
      float mv = __ldg(m + pr);
      float4 xv = reinterpret_cast<const float4*>(x)[t];
      reinterpret_cast<float4*>(x)[t] = make_float4(xv.x * mv, xv.y * mv, xv.z * mv, xv.w * mv);
    }
    return;
  }
  if (t < rows * C) x[t] *= m[(t / C) % period];
}
__global__ void reluK(const float* __restrict__ x, float* __restrict__ y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 xv = __ldg(reinterpret_cast<const float4*>(x) + i);
      reinterpret_cast<float4*>(y)[i] = make_float4(xv.x > 0.f ? xv.x : 0.f, xv.y > 0.f ? xv.y : 0.f, xv.z > 0.f ? xv.z : 0.f, xv.w > 0.f ? xv.w : 0.f);
    }
    return;
  }
  if (i < n) y[i] = x[i] > 0 ? x[i] : 0;
}
template <bool SIGM = false>
__global__ void addBiasRowsK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (i < n4) {
      int c = ((c4 & (c4 - 1)) == 0) ? (int)(i & (size_t)(c4 - 1)) : (n4 <= UINT32_MAX ? (int)((unsigned)i % (unsigned)c4) : (int)(i % c4));
      float4 yv = reinterpret_cast<const float4*>(y)[i];
      float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c);
      float4 r = make_float4(yv.x + bv.x, yv.y + bv.y, yv.z + bv.z, yv.w + bv.w);
      if constexpr (SIGM) r = make_float4(sigm(r.x), sigm(r.y), sigm(r.z), sigm(r.w));
      reinterpret_cast<float4*>(y)[i] = r;
    }
    return;
  }
  if (i < rows * C) {
    float r = y[i] + __ldg(b + i % C);
    if constexpr (SIGM) r = sigm(r);
    y[i] = r;
  }
}

inline AtomShape atomShape() {
  if (ATOM_TOMA_OVR) return ATOM_TOMA_OVR->sh;
  return { (int)M.meta("batch.shape.tokens"), (int)M.meta("batch.shape.dense"), (int)M.meta("batch.shape.subsets"),
           (int)M.meta("batch.shape.queries"), (int)M.meta("batch.shape.keys") };
}

// Everything a cross-attention block derives from the conditioning, which is the same at
// every denoiser step: the adaptive LayerNorms' scales and shifts and both zero-init gates.
struct AtomBlockCache {
  float *qScale, *qShift, *kScale, *kShift, *zg, *ffwScale, *ffwShift, *tg, *pairLogits;
  uint4 *qScSh16 = nullptr, *kScSh16 = nullptr, *ffwScSh16 = nullptr;
  half *zg16 = nullptr, *tg16 = nullptr;
  bool chained = false;     // the keys' adaptive LN reads the normalised queries (OpenDDE, protenix2)
};
// Native SM90 FP8 atom attention (8a2 --approx=2 multi-wave): 512 B/atom qg8/kv8 + atomAttentionWg90E8K. AF3_ATOM_E8=0: off.
inline bool atomAttE8Env() {
  static const bool on = !(getenv("AF3_ATOM_E8") && !atoi(getenv("AF3_ATOM_E8")));
  return on;
}
inline bool atomAttE8On() { return atomAttE8Env() && !lfmath::DIFF_LATE_1A; }
// 16a2 (--no-fp8 --approx=2 multi-wave): 512 B/atom E4M3 qg8/kv8 + #815 u8 gate storage decoded to FP16 for 100% FP16/FP32 WGMMA math.
// AF3_ATOM_E8_16A2=0: off (byte-exact stock). AF3_ATOM_E8_16A2_LATE=1: apply AF3_ATOM_LATE_SIGMA fine-sigma FP16 storage switch.
inline bool atomAttE8_16a2Env() {
  static const bool on = !(getenv("AF3_ATOM_E8_16A2") && !atoi(getenv("AF3_ATOM_E8_16A2")));
  return on;
}
inline bool atomAttE8_16a2LateEnv() {
  static const bool on = !(getenv("AF3_ATOM_E8_16A2_LATE") && !atoi(getenv("AF3_ATOM_E8_16A2_LATE")));
  return on;
}
inline bool atomAttE8_16a2On() { return atomAttE8_16a2Env() && !lfmath::DIFF_LATE_1A; }
inline std::map<const half*, const float*>& atomQBiasByWq() {
  static LF_TLS std::map<const half*, const float*> m;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { m.clear(); }), true);
  (void)hook;
  return m;
}
// #306: pack post-sigmoid scales [0,1] as f16 (10b mantissa) and unbounded shifts as bf16 into one uint4 per 4 channels
__global__ void packAtomScSh16K(const float* __restrict__ sc, const float* __restrict__ sh,
                                uint4* __restrict__ out, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 s = reinterpret_cast<const float4*>(sc)[i];
  const float4 h = reinterpret_cast<const float4*>(sh)[i];
  const __half2 s0 = __floats2half2_rn(s.x, s.y), s1 = __floats2half2_rn(s.z, s.w);
  const __nv_bfloat162 h0 = __floats2bfloat162_rn(h.x, h.y), h1 = __floats2bfloat162_rn(h.z, h.w);
  out[i] = make_uint4(*reinterpret_cast<const unsigned*>(&s0), *reinterpret_cast<const unsigned*>(&s1),
                      *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
__global__ void packAtomHalf16K(const float* __restrict__ src, half* __restrict__ dst, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(src)[i];
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  reinterpret_cast<uint2*>(dst)[i] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
// scale = LN_s(cond) W + b and shift = LN_s(cond) W' for one adaptive LayerNorm
__global__ void addConstK(float* x, float v, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] += v;
}
inline void adaCond(const float* cond, size_t rows, int C, int condC, const std::string& w, float* scale, float* shift) {
  if (ADA_RAW) {            // chai: the conditioning as it is, scale = cond Ws + 1 (no bias), shift = cond Wb
    linear<float, float>(cond, scale, rows, condC, C, w + "SingleCondScaleWeights");
    addConstK<<<blocks(rows * C), 256, 0, STREAM>>>(scale, 1.f, rows * C);
    linear<float, float>(cond, shift, rows, condC, C, w + "SingleCondBias");
    return;
  }
  float* cn = scratch<float>("ada.cn", rows * condC);
  layerNormSlow(cond, cn, rows, condC, W(w + "SingleCondLayerNormScale"), nullptr);
  linear<float, float>(cn, scale, rows, condC, C, w + "SingleCondScaleWeights");
  addBiasRowsK<true><<<blocks((C & 3) == 0 ? (rows * (C >> 2)) : (rows * C)), 256, 0, STREAM>>>(scale, W(w + "SingleCondScaleBias"), rows, C);
  linear<float, float>(cn, shift, rows, condC, C, w + "SingleCondBias");
  // helico: the shift's own bias (its norm_s bias's shift half, which folds into nothing else)
  if (hasW(w + "SingleCondShift"))
    addBiasRowsK<false><<<blocks((C & 3) == 0 ? (rows * (C >> 2)) : (rows * C)), 256, 0, STREAM>>>(shift, W(w + "SingleCondShift"), rows, C);
}
// The key side's scale and shift are per ATOM (a key row is a gathered query row), so they are
// computed over the query rows and the block gathers the projected keys and values instead.
inline AtomBlockCache prepareAtomBlock(const std::string& B, const float* qCond, size_t qRows, int C,
                                       float* pairLogits, bool pack16 = false, bool packQk16 = true) {
  AtomBlockCache c{};
  auto a = [&](const std::string& tag, size_t n) { return scratch<float>(B + tag, n); };
  c.qScale = a(".qs", qRows * C); c.qShift = a(".qh", qRows * C);
  c.kScale = a(".ks", qRows * C); c.kShift = a(".kh", qRows * C);
  c.ffwScale = a(".fs", qRows * C); c.ffwShift = a(".fh", qRows * C);
  c.zg = a(".zg", qRows * C); c.tg = a(".tg", qRows * C);
  adaCond(qCond, qRows, C, C, B + ".q", c.qScale, c.qShift);
  adaCond(qCond, qRows, C, C, B + ".k", c.kScale, c.kShift);
  adaCond(qCond, qRows, C, C, B + ".ffw", c.ffwScale, c.ffwShift);
  linear<float, float>(qCond, c.zg, qRows, C, C, B + ".AdaptiveZeroCondWeights");
  addBiasRowsK<true><<<blocks((C & 3) == 0 ? (qRows * (C >> 2)) : (qRows * C)), 256, 0, STREAM>>>(c.zg, W(B + ".AdaptiveZeroCondBias"), qRows, C);
  linear<float, float>(qCond, c.tg, qRows, C, C, B + ".ffwAdaptiveZeroCondWeights");
  addBiasRowsK<true><<<blocks((C & 3) == 0 ? (qRows * (C >> 2)) : (qRows * C)), 256, 0, STREAM>>>(c.tg, W(B + ".ffwAdaptiveZeroCondBias"), qRows, C);
  c.pairLogits = pairLogits;
  c.chained = M.flag(B + ".chainedAtomLayerNorm");
  if (pack16 && !c.chained && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !ADA_RAW && C == 128 && affn90::atomCond16On()) {
    const size_t n4 = qRows * 32;
    c.ffwScSh16 = scratch<uint4>(B + ".fs16", n4);
    c.zg16 = scratch<half>(B + ".zg16", qRows * C);
    c.tg16 = scratch<half>(B + ".tg16", qRows * C);
    packMark();
    packAtomScSh16K<<<blocks(n4), 256, 0, STREAM>>>(c.ffwScale, c.ffwShift, c.ffwScSh16, n4);
    packAtomHalf16K<<<blocks(n4), 256, 0, STREAM>>>(c.zg, c.zg16, n4);
    packAtomHalf16K<<<blocks(n4), 256, 0, STREAM>>>(c.tg, c.tg16, n4);
    if (packQk16) {
      c.qScSh16 = scratch<uint4>(B + ".qs16", n4);
      c.kScSh16 = scratch<uint4>(B + ".ks16", n4);
      packAtomScSh16K<<<blocks(n4), 256, 0, STREAM>>>(c.qScale, c.qShift, c.qScSh16, n4);
      packAtomScSh16K<<<blocks(n4), 256, 0, STREAM>>>(c.kScale, c.kShift, c.kScSh16, n4);
    }
    if (lfmath::allowApprox2() && !M.flag(B + ".keyMaskedAtomAttention") &&
        ((fp8TriHopper() && atomAttE8Env()) || (!fp8TriHopper() && atomAttE8_16a2Env()))) {
      if (hasW(B + ".qProjection") && hasW(B + ".qBias") && !hasW(B + ".queryLayerNormScale"))
        atomQBiasByWq()[Wh(B + ".qProjection")] = W(B + ".qBias");
    }
  }
  return c;
}
__device__ __forceinline__ float4 load4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float4 load4(const half* p) {
  uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  float2 a = __half22float2(*reinterpret_cast<half2*>(&u.x)), b = __half22float2(*reinterpret_cast<half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(float* p, float a, float b, float c, float d) {
  *reinterpret_cast<float4*>(p) = make_float4(a, b, c, d);
}
__device__ __forceinline__ void store4(half* p, float a, float b, float c, float d) {
  half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(c, d);
  *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// sigmoid(scale) * LN(x) + shift, LN without affine (and optional act += y * sigmoid(gate) after reading x)
template <class TO, bool RAW = false, class TY = float>
__global__ void __launch_bounds__(128, 12)
adaLnK(const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ shift,
       TO* __restrict__ out, size_t rows, int C, size_t period,
       float* __restrict__ act = nullptr, const TY* __restrict__ y = nullptr, const float* __restrict__ gate = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * C;
  size_t pr = (row < period ? row : (row < (1ull << 32) ? (unsigned)row % (unsigned)period : row % period)) * C;
  if (C == 128) {
    int c0 = lane * 4;
    float4 xv = __ldg(reinterpret_cast<const float4*>(xr + c0));
    float4 sc = __ldg(reinterpret_cast<const float4*>(scale + pr + c0));
    float4 sh = __ldg(reinterpret_cast<const float4*>(shift + pr + c0));
    float s = xv.x + xv.y + xv.z + xv.w;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 128.f);
    float v = (xv.x - mean) * (xv.x - mean) + (xv.y - mean) * (xv.y - mean) + (xv.z - mean) * (xv.z - mean) + (xv.w - mean) * (xv.w - mean);
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v * (1.f / 128.f) + ADA_EPS);
    store4(out + row * 128 + c0, sc.x * ((xv.x - mean) * inv) + sh.x, sc.y * ((xv.y - mean) * inv) + sh.y,
           sc.z * ((xv.z - mean) * inv) + sh.z, sc.w * ((xv.w - mean) * inv) + sh.w);
    if (act) {
      float4 yy = load4(y + row * 128 + c0), g = __ldg(reinterpret_cast<const float4*>(gate + pr + c0));
      *(float4*)(act + row * 128 + c0) = make_float4(xv.x + yy.x * g.x, xv.y + yy.y * g.y,
                                                     xv.z + yy.z * g.z, xv.w + yy.w * g.w);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + ADA_EPS);
  for (int c = lane; c < C; c += 32) {
    size_t k = pr + c; float xv = xr[c];
    out[row * C + c] = fromF<TO>(scale[k] * ((xv - mean) * inv) + shift[k]);
    if (act) act[row * C + c] = xv + toF(y[row * C + c]) * gate[k];
  }
}
template <class TO, class TY = float>
inline void adaLn(const float* x, const float* scale, const float* shift, TO* out, size_t rows, int C,
                  size_t period, float* act = nullptr, const TY* y = nullptr, const float* gate = nullptr) {
  if (ADA_RAW) adaLnK<TO, true, TY><<<(unsigned)((rows + 3) / 4), 128, 0, STREAM>>>(x, scale, shift, out, rows, C, period, act, y, gate);
  else adaLnK<TO, false, TY><<<(unsigned)((rows + 3) / 4), 128, 0, STREAM>>>(x, scale, shift, out, rows, C, period, act, y, gate);
}
// Chained adaptive LN (o1 = adaLN_q(x), o2 = adaLN_k(adaLN_q_f32(x))) in one pass for C == 128
template <class TO, bool RAW = false, class TY = TO>
__global__ void __launch_bounds__(128, 12)
adaLnChained128K(float* __restrict__ x, const float* __restrict__ s1, const float* __restrict__ h1,
                 const float* __restrict__ s2, const float* __restrict__ h2,
                 TO* __restrict__ o1, TO* __restrict__ o2, size_t rows, size_t period,
                 const TY* __restrict__ prevY = nullptr, const float* __restrict__ prevGate = nullptr,
                 const float* __restrict__ rowMask = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  int c0 = lane * 4;
  size_t pr = row < period ? row : (row < (1ull << 32) ? (unsigned)row % (unsigned)period : row % period);
  size_t k = pr * 128 + c0;
  float4 v = *(const float4*)(x + row * 128 + c0);
  if (prevY) {
    float4 yy = load4(prevY + row * 128 + c0), g = __ldg(reinterpret_cast<const float4*>(prevGate + k));
    v.x += yy.x * g.x; v.y += yy.y * g.y; v.z += yy.z * g.z; v.w += yy.w * g.w;
    if (rowMask) { float m = __ldg(rowMask + pr); v.x *= m; v.y *= m; v.z *= m; v.w *= m; }
    *(float4*)(x + row * 128 + c0) = v;
  }
  float4 a = __ldg(reinterpret_cast<const float4*>(s1 + k)), b = __ldg(reinterpret_cast<const float4*>(h1 + k));
  float s = v.x + v.y + v.z + v.w;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s * (1.f / 128.f), q = (v.x - mean) * (v.x - mean) + (v.y - mean) * (v.y - mean) + (v.z - mean) * (v.z - mean) + (v.w - mean) * (v.w - mean);
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  float inv = rsqrtf(q * (1.f / 128.f) + ADA_EPS);
  float q0 = a.x * ((v.x - mean) * inv) + b.x, q1 = a.y * ((v.y - mean) * inv) + b.y,
        q2 = a.z * ((v.z - mean) * inv) + b.z, q3 = a.w * ((v.w - mean) * inv) + b.w;
  store4(o1 + row * 128 + c0, q0, q1, q2, q3);
  float4 c2 = __ldg(reinterpret_cast<const float4*>(s2 + k)), d = __ldg(reinterpret_cast<const float4*>(h2 + k));
  float sq = q0 + q1 + q2 + q3;
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
  float mean2 = sq * (1.f / 128.f), v2 = (q0 - mean2) * (q0 - mean2) + (q1 - mean2) * (q1 - mean2) + (q2 - mean2) * (q2 - mean2) + (q3 - mean2) * (q3 - mean2);
  for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
  float inv2 = rsqrtf(v2 * (1.f / 128.f) + ADA_EPS);
  store4(o2 + row * 128 + c0, c2.x * ((q0 - mean2) * inv2) + d.x, c2.y * ((q1 - mean2) * inv2) + d.y,
         c2.z * ((q2 - mean2) * inv2) + d.z, c2.w * ((q3 - mean2) * inv2) + d.w);
}

template <class TO, bool RAW = false, class TY = TO>
__global__ void __launch_bounds__(128, 12)
adaLn2K(float* __restrict__ x, const float* __restrict__ s1, const float* __restrict__ h1,
        const float* __restrict__ s2, const float* __restrict__ h2, TO* __restrict__ o1, TO* __restrict__ o2,
        size_t rows, int C, size_t period,
        const TY* __restrict__ prevY = nullptr, const float* __restrict__ prevGate = nullptr,
        const float* __restrict__ rowMask = nullptr,
        const float* __restrict__ s3 = nullptr, const float* __restrict__ h3 = nullptr, TO* __restrict__ o3 = nullptr,
        const TY* __restrict__ prevAtt = nullptr, const float* __restrict__ prevAttGate = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* xr = x + row * C;
  size_t pr = row < period ? row : (row < (1ull << 32) ? (unsigned)row % (unsigned)period : row % period);
  if (C == 128) {
    size_t k = pr * 128 + lane * 4;
    float4 v = *(const float4*)(xr + lane * 4);
    if (prevAtt) {
      float4 ya = load4(prevAtt + row * 128 + lane * 4), ga = __ldg(reinterpret_cast<const float4*>(prevAttGate + k));
      v.x += ya.x * ga.x; v.y += ya.y * ga.y; v.z += ya.z * ga.z; v.w += ya.w * ga.w;
    }
    if (prevY) {
      float4 yy = load4(prevY + row * 128 + lane * 4), g = __ldg(reinterpret_cast<const float4*>(prevGate + k));
      v.x += yy.x * g.x; v.y += yy.y * g.y; v.z += yy.z * g.z; v.w += yy.w * g.w;
    }
    if (prevAtt || prevY) {
      if (rowMask) { float m = __ldg(rowMask + pr); v.x *= m; v.y *= m; v.z *= m; v.w *= m; }
      *(float4*)(xr + lane * 4) = v;
    }
    float4 a = __ldg(reinterpret_cast<const float4*>(s1 + k)), b = __ldg(reinterpret_cast<const float4*>(h1 + k));
    float4 c2 = __ldg(reinterpret_cast<const float4*>(s2 + k)), d = __ldg(reinterpret_cast<const float4*>(h2 + k));
    float sum = v.x + v.y + v.z + v.w;
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    float mean = sum * (1.f / 128.f), q = (v.x - mean) * (v.x - mean) + (v.y - mean) * (v.y - mean) + (v.z - mean) * (v.z - mean) + (v.w - mean) * (v.w - mean);
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q * (1.f / 128.f) + ADA_EPS);
    float n0 = (v.x - mean) * inv, n1 = (v.y - mean) * inv, n2 = (v.z - mean) * inv, n3 = (v.w - mean) * inv;
    store4(o1 + row * 128 + lane * 4, a.x * n0 + b.x, a.y * n1 + b.y, a.z * n2 + b.z, a.w * n3 + b.w);
    store4(o2 + row * 128 + lane * 4, c2.x * n0 + d.x, c2.y * n1 + d.y, c2.z * n2 + d.z, c2.w * n3 + d.w);
    if (o3) {
      float4 e3 = __ldg(reinterpret_cast<const float4*>(s3 + k)), f3 = __ldg(reinterpret_cast<const float4*>(h3 + k));
      store4(o3 + row * 128 + lane * 4, e3.x * n0 + f3.x, e3.y * n1 + f3.y, e3.z * n2 + f3.z, e3.w * n3 + f3.w);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) {
    float v = xr[c];
    if (prevAtt) v += toF(prevAtt[row * C + c]) * prevAttGate[pr * C + c];
    if (prevY) v += toF(prevY[row * C + c]) * prevGate[pr * C + c];
    if (prevAtt || prevY) {
      if (rowMask) v *= rowMask[pr];
      xr[c] = v;
    }
    s += v;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + ADA_EPS);
  for (int c = lane; c < C; c += 32) {
    size_t k = pr * C + c; float n = (xr[c] - mean) * inv;
    o1[row * C + c] = fromF<TO>(s1[k] * n + h1[k]);
    o2[row * C + c] = fromF<TO>(s2[k] * n + h2[k]);
    if (o3) o3[row * C + c] = fromF<TO>(s3[k] * n + h3[k]);
  }
}
// The atom attention as a warpgroup kernel (Hopper, --approx): one block = one warpgroup = one (sample, subset, head
// pair). (fable; kernel body from gemini's standalone bench, key-window form after chatgpt's read of the inputs.)
//   Q K^T: 4 x wgmma m64n128k16, A = [Q_h0 | 0 ; 0 | Q_h1] from registers, B = the key window's K rows of both heads,
//          ONE TMA box [128 keys][64]; the packed pair bias is the accumulator's start.
//   softmax: one pass over the 128 keys (the old kernel merges two halves of 64).
//   P V:   8 x wgmma m64n64k16, P from registers, the V box read transposed; rows of head h0 own columns 0..31.
// The fold constants (pair bias, q bias) are loaded in FRONT of the PDL wait: the blocks are placed while the projection
// kernel drains, and loading them behind the wait costs the whole gain at 200 tokens (measured).
// Masked keys: the old kernel zero-fills K and V of a masked key, which still takes softmax mass at bias 0. Here the
// key table must be a window of consecutive atom rows (plan(), checked on the host for every job) and the tensor map
// ends at the last live row, so the copy engine zero-fills exactly those rows. Not a window: the old kernel.
// Not byte-identical to atomAttentionMMA1WH2 (summation order, one-pass softmax): --approx only.
// HQK (level 2, opt-in): Q K^T accumulates in f16 with the stored half bias as the accumulator's start, and the row
// max / subtract / exp run on half pairs: 96 registers, five blocks an SM.
namespace atomwg {
struct Params {
  CUtensorMap mKv;        // halfs [256][live rows][samples], box [64][128][1], 128-byte swizzle
  const half* qg; const float* qBias; const half* plH; half* out;
  int subsets, kBase, kLo, kHi; float scale, outScale;
  int pfGate; // (#949: CUDA 13 CCTL.E.PF1 of deferred ga/gb in PVH form; fits in existing alignas(64) padding)
};
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* b, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void barWait(uint64_t* b, int ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t sg2(half2 x) {
  uint32_t u = *reinterpret_cast<const uint32_t*>(&x), h, t, r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(u), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
  return r;
}
__device__ __forceinline__ void mmaQK128(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
               "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
               "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
               "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void mmaPV64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void mmaPV64H(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
               "{%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void mmaQK128H(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
template <bool HQK = false, int LB = 4, bool ORD0 = false, bool PVH = false>
__global__ void __launch_bounds__(128, LB) atomAttentionWg90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = ORD0 ? (int)blockIdx.y : (int)blockIdx.x;
  const int ss     = ORD0 ? (p.subsets - 1 - (int)blockIdx.z) : (int)blockIdx.y;
  const int hBase  = (ORD0 ? (int)blockIdx.x : (int)blockIdx.z) * 2;
  const int h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  uint8_t* sK = smem;
  uint8_t* sV = sK + 16384;
  uint64_t* bK = reinterpret_cast<uint64_t*>(smem + 32768);
  uint64_t* bV = bK + 1;
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Fold constants, in front of the wait: the pair bias in accumulator-fragment order, and the q bias.
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  float sv[HQK ? 1 : 64];
  uint32_t sh[HQK ? 32 : 1];
  if constexpr (HQK) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); sh[2 * nt] = u.x; sh[2 * nt + 1] = u.y; }
  } else {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const uint2 u = __ldg(pl2 + nt * 32);
      __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      sv[4 * nt + 0] = f0.x; sv[4 * nt + 1] = f0.y; sv[4 * nt + 2] = f1.x; sv[4 * nt + 3] = f1.y;
    }
  }
  float2 qbb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) qbb[j] = __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + tig * 2 + j * 8));
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 16384);
    tma3(su(sK), &p.mKv, bK, hBase * 32, ks, sample);
    barExpect(bV, 16384);
    tma3(su(sV), &p.mKv, bV, 128 + hBase * 32, ks, sample);
  }
  const half* qrow = p.qg + (size_t)i0 * 256 + h * 32 + tig * 2;
  const float qs = p.scale * 1.4426950408889634f;
  uint32_t qa[2][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 qb = qbb[k2 * 2 + j];
      const float2 fa = __half22float2(__ldg(reinterpret_cast<const half2*>(qrow + k2 * 16 + j * 8)));
      const float2 fb = __half22float2(__ldg(reinterpret_cast<const half2*>(qrow + 8 * 256 + k2 * 16 + j * 8)));
      qa[k2][j * 2]     = pack2((fa.x + qb.x) * qs, (fa.y + qb.y) * qs);
      qa[k2][j * 2 + 1] = pack2((fb.x + qb.x) * qs, (fb.y + qb.y) * qs);
    }
  }
  half2 ga[4], gb[4];
  if constexpr (!PVH) {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      ga[et] = __ldg(reinterpret_cast<const half2*>(qrow + 128 + et * 8));
      gb[et] = __ldg(reinterpret_cast<const half2*>(qrow + 8 * 256 + 128 + et * 8));
    }
  }
  // Warps 0, 1 hold head h0's 32 query rows, warps 2, 3 head h1's: the other head's two k steps are zeros.
  const bool topH = (wiw < 2);
  uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a0[j] = topH ? qa[0][j] : 0u; a1[j] = topH ? qa[1][j] : 0u;
    a2[j] = topH ? 0u : qa[0][j]; a3[j] = topH ? 0u : qa[1][j];
  }
  barWait(bK, 0);
  const uint32_t uK = su(sK);
  float l0 = 0.f, l1 = 0.f;
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t lo[4], hi[4];
  if constexpr (HQK && PVH) {
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
    wgFence();
    mmaQK128H(sh, a0, desc128(uK + 0));
    mmaQK128H(sh, a1, desc128(uK + 32));
    mmaQK128H(sh, a2, desc128(uK + 64));
    mmaQK128H(sh, a3, desc128(uK + 96));
    wgCommit();
    // (#949: CUDA 13 CCTL.E.PF1 of deferred gate rows ga/gb in idle QK shadow; 0 extra regs, 0 spills, bit-exact.
    //  wiw < 2 && tig == 0 covers both heads hBase and hBase+1 per row because p.qg row pitch is 256 halfs = 512 B (128B-aligned).)
    // (#949) prefetch.global.L1 on ga/gb assumes QKV output row pitch is 128-B aligned (256 halves = 512 B/row -> wiw<2 && tig==0 covers both warp-pair heads)
  if (p.pfGate && wiw < 2 && tig == 0) {
      asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                   :: "l"(qrow + 128), "l"(qrow + 8 * 256 + 128));
    }
    wgWait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
    uint32_t x0 = sh[0], x1 = sh[1];
#pragma unroll
    for (int nt = 1; nt < 16; ++nt) { x0 = hmax2(x0, sh[2 * nt]); x1 = hmax2(x1, sh[2 * nt + 1]); }
    const float2 e0 = __half22float2(toH2(x0)), e1 = __half22float2(toH2(x1));
    float m0 = fmaxf(e0.x, e0.y), m1 = fmaxf(e1.x, e1.y);
    m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
    const uint32_t mh0 = pack2(m0, m0), mh1 = pack2(m1, m1);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      sh[4 * t + 0] = ex2h2(hsub2(sh[4 * t + 0], mh0));
      sh[4 * t + 1] = ex2h2(hsub2(sh[4 * t + 1], mh1));
      sh[4 * t + 2] = ex2h2(hsub2(sh[4 * t + 2], mh0));
      sh[4 * t + 3] = ex2h2(hsub2(sh[4 * t + 3], mh1));
      const float2 f0 = __half22float2(__hadd2(toH2(sh[4 * t + 0]), toH2(sh[4 * t + 2])));
      const float2 f1 = __half22float2(__hadd2(toH2(sh[4 * t + 1]), toH2(sh[4 * t + 3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
    }
    barWait(bV, 0);
    const uint32_t uV = su(sV);
    uint32_t oh[16] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(oh[i]));
    wgFence();
#pragma unroll
    for (int t = 0; t < 8; ++t) mmaPV64H(oh, sh + 4 * t, desc128(uV + t * 2048));
    wgCommit();
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      ga[et] = __ldg(reinterpret_cast<const half2*>(qrow + 128 + et * 8));
      gb[et] = __ldg(reinterpret_cast<const half2*>(qrow + 8 * 256 + 128 + et * 8));
    }
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
    wgWait0();
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(oh[i]));
    __half2 ovfMx = toH2((topH ? oh[0] : oh[8]) & 0x7fff7fffu);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const uint32_t ux = topH ? oh[2 * et] : oh[8 + 2 * et];
      const uint32_t uy = topH ? oh[2 * et + 1] : oh[8 + 2 * et + 1];
      if (et > 0) ovfMx = __hmax2_nan(ovfMx, toH2(ux & 0x7fff7fffu));
      ovfMx = __hmax2_nan(ovfMx, toH2(uy & 0x7fff7fffu));
      const float2 fx = __half22float2(toH2(ux));
      const float2 fy = __half22float2(toH2(uy));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(sg2(gb[et])));
    }
#ifdef LF_FL90
    {
      uint32_t mu; memcpy(&mu, &ovfMx, 4);
      if ((((mu & 0x7c007c00u) + 0x04000400u) & 0x80008000u) != 0u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
    }
#endif
  } else {
    uint32_t pa[8][4];
    if constexpr (HQK) {
#pragma unroll
      for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
      wgFence();
      mmaQK128H(sh, a0, desc128(uK + 0));
      mmaQK128H(sh, a1, desc128(uK + 32));
      mmaQK128H(sh, a2, desc128(uK + 64));
      mmaQK128H(sh, a3, desc128(uK + 96));
      wgCommit();
      wgWait0();
#pragma unroll
      for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
      uint32_t x0 = sh[0], x1 = sh[1];
#pragma unroll
      for (int nt = 1; nt < 16; ++nt) { x0 = hmax2(x0, sh[2 * nt]); x1 = hmax2(x1, sh[2 * nt + 1]); }
      const float2 e0 = __half22float2(toH2(x0)), e1 = __half22float2(toH2(x1));
      float m0 = fmaxf(e0.x, e0.y), m1 = fmaxf(e1.x, e1.y);
      m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
      const uint32_t mh0 = pack2(m0, m0), mh1 = pack2(m1, m1);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        pa[t][0] = ex2h2(hsub2(sh[4 * t + 0], mh0));
        pa[t][1] = ex2h2(hsub2(sh[4 * t + 1], mh1));
        pa[t][2] = ex2h2(hsub2(sh[4 * t + 2], mh0));
        pa[t][3] = ex2h2(hsub2(sh[4 * t + 3], mh1));
        const float2 f0 = __half22float2(__hadd2(toH2(pa[t][0]), toH2(pa[t][2])));
        const float2 f1 = __half22float2(__hadd2(toH2(pa[t][1]), toH2(pa[t][3])));
        l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(sv[i]));
      wgFence();
      mmaQK128(sv, a0, desc128(uK + 0));
      mmaQK128(sv, a1, desc128(uK + 32));
      mmaQK128(sv, a2, desc128(uK + 64));
      mmaQK128(sv, a3, desc128(uK + 96));
      wgCommit();
      wgWait0();
#pragma unroll
      for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(sv[i]));
      float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        m0 = fmaxf(m0, fmaxf(sv[4 * nt], sv[4 * nt + 1]));
        m1 = fmaxf(m1, fmaxf(sv[4 * nt + 2], sv[4 * nt + 3]));
      }
      m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        pa[t][0] = ex2h2(pack2(sv[8 * t + 0] - m0, sv[8 * t + 1] - m0));
        pa[t][1] = ex2h2(pack2(sv[8 * t + 2] - m1, sv[8 * t + 3] - m1));
        pa[t][2] = ex2h2(pack2(sv[8 * t + 4] - m0, sv[8 * t + 5] - m0));
        pa[t][3] = ex2h2(pack2(sv[8 * t + 6] - m1, sv[8 * t + 7] - m1));
        const float2 f0 = __half22float2(__hadd2(toH2(pa[t][0]), toH2(pa[t][2])));
        const float2 f1 = __half22float2(__hadd2(toH2(pa[t][1]), toH2(pa[t][3])));
        l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      }
    }
    barWait(bV, 0);
    const uint32_t uV = su(sV);
    float o[32] = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
    wgFence();
#pragma unroll
    for (int t = 0; t < 8; ++t) mmaPV64(o, pa[t], desc128(uV + t * 2048));
    wgCommit();
    wgWait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float x0 = topH ? o[4 * et] : o[16 + 4 * et], x1 = topH ? o[4 * et + 1] : o[16 + 4 * et + 1];
      const float y0 = topH ? o[4 * et + 2] : o[16 + 4 * et + 2], y1 = topH ? o[4 * et + 3] : o[16 + 4 * et + 3];
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(x0 * inv0, x1 * inv0)), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(y0 * inv1, y1 * inv1)), "r"(sg2(gb[et])));
    }
  }
  // The warp's 16 rows x 32 columns go through the (dead) K tile to become two 16-byte stores a thread.
  uint8_t* sOut = sK + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#endif
}
struct ParamsE8 {
  CUtensorMap mKv8;       // uint8_t [256][live rows][samples], box [64][128][1], 64-byte swizzle
  const uint8_t* qg8;     // [qRows][256] uint8_t: [0..127]=Q e4m3 pre-folded, [128..255]=Gate #815 u8 sigmoid
  const half* plH;        // [subsets][4][32][128] half
  half* out;
  int subsets, kBase, kLo, kHi; float outScale;
  int pfGate;
};
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint16_t packE8H2(uint32_t h2) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h2));
  return e;
}
__device__ __forceinline__ uint32_t unpackE8H2(uint16_t e) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(e));
  return h;
}
__device__ __forceinline__ uint32_t decGate2(uint16_t u) {
  uint32_t h;
  asm("prmt.b32 %0, %1, 0x00640064, 0x6140;\n" : "=r"(h) : "r"((uint32_t)u));
  __half2 h2; memcpy(&h2, &h, 4);
  __half2 s = __hfma2(h2, __float2half2_rn(1.f / 255.f), __float2half2_rn(-1024.f / 255.f));
  uint32_t r; memcpy(&r, &s, 4);
  return r;
}
__device__ __forceinline__ uint32_t prmtB32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ void mmaQK128E8H(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                 "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
                 "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
template <int SD>
__device__ __forceinline__ void mmaPV64E8(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, %37, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD));
}
// Native SM90 FP8 atom attention (AF3_ATOM_E8, 8a2 --approx=2 multi-wave): reads 256 B/atom qg8 + 256 B/atom kv8,
// runs 2x m64n128k32.f16.e4m3.e4m3 QK, transposes 8 KiB sV8 (SW64B) -> sVT8 (SW128B+PERM16),
// runs 4x m64n64k32.f32.e4m3.e4m3 PV, decodes #815 u8 gate with 0 MUFU.TANH. 24,640 B SMEM.
template <int LB = 6, bool ORD0 = true>
__global__ void __launch_bounds__(128, LB) atomAttentionWg90E8K(const __grid_constant__ ParamsE8 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = ORD0 ? (int)blockIdx.y : (int)blockIdx.x;
  const int ss     = ORD0 ? (p.subsets - 1 - (int)blockIdx.z) : (int)blockIdx.y;
  const int hBase  = (ORD0 ? (int)blockIdx.x : (int)blockIdx.z) * 2;
  const int h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  uint8_t* sK8  = smem;
  uint8_t* sV8  = smem + 8192;
  uint8_t* sVT8 = smem + 16384;
  uint64_t* bK = reinterpret_cast<uint64_t*>(smem + 24576);
  uint64_t* bV = bK + 1;
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  uint32_t sh[32];
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); sh[2 * nt] = u.x; sh[2 * nt + 1] = u.y; }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 8192);
    tma3(su(sK8), &p.mKv8, bK, hBase * 32, ks, sample);
    barExpect(bV, 8192);
    tma3(su(sV8), &p.mKv8, bV, 128 + hBase * 32, ks, sample);
  }
  {
    const uint8_t* qrow8 = p.qg8 + (size_t)i0 * 256 + h * 32;
    const uint32_t qa0 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + tig * 4));
    const uint32_t qa1 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 8 * 256 + tig * 4));
    const uint32_t qa2 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 16 + tig * 4));
    const uint32_t qa3 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 8 * 256 + 16 + tig * 4));
    const bool topH = (wiw < 2);
    uint32_t a0[4] = { topH ? qa0 : 0u, topH ? qa1 : 0u, topH ? qa2 : 0u, topH ? qa3 : 0u };
    uint32_t a1[4] = { topH ? 0u : qa0, topH ? 0u : qa1, topH ? 0u : qa2, topH ? 0u : qa3 };
    barWait(bK, 0);
    const uint32_t uK = su(sK8);
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
    wgFence();
    mmaQK128E8H(sh, a0, desc64(uK + 0));
    mmaQK128E8H(sh, a1, desc64(uK + 32));
    wgCommit();
    if (p.pfGate && wiw < 2 && tig == 0) {
      asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                   :: "l"(p.qg8 + (size_t)i0 * 256 + 128 + hBase * 32),
                      "l"(p.qg8 + (size_t)(i0 + 8u) * 256 + 128 + hBase * 32));
    }
    wgWait0();
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t x0 = sh[0], x1 = sh[1];
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) { x0 = hmax2(x0, sh[2 * nt]); x1 = hmax2(x1, sh[2 * nt + 1]); }
  const float2 e0 = __half22float2(toH2(x0)), e1 = __half22float2(toH2(x1));
  float m0 = fmaxf(e0.x, e0.y), m1 = fmaxf(e1.x, e1.y);
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  const uint32_t mh0 = pack2(m0, m0), mh1 = pack2(m1, m1);
  constexpr uint32_t k256 = 0x5c005c00u; // (256.f, 256.f) in f16
  float l0 = 0.f, l1 = 0.f;
  uint32_t pa8[4][4];
  auto addE8 = [&](uint16_t e, float& acc) __attribute__((always_inline)) {
    const float2 f = __half22float2(toH2(unpackE8H2(e)));
    acc += f.x + f.y;
  };
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    uint16_t e0 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 0], mh0)), k256));
    uint16_t e2 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 2], mh0)), k256));
    pa8[t][0] = (uint32_t)e0 | ((uint32_t)e2 << 16);
    addE8(e0, l0); addE8(e2, l0);
    e0 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 4], mh0)), k256));
    e2 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 6], mh0)), k256));
    pa8[t][2] = (uint32_t)e0 | ((uint32_t)e2 << 16);
    addE8(e0, l0); addE8(e2, l0);
    uint16_t e1 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 1], mh1)), k256));
    uint16_t e3 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 3], mh1)), k256));
    pa8[t][1] = (uint32_t)e1 | ((uint32_t)e3 << 16);
    addE8(e1, l1); addE8(e3, l1);
    e1 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 5], mh1)), k256));
    e3 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 7], mh1)), k256));
    pa8[t][3] = (uint32_t)e1 | ((uint32_t)e3 << 16);
    addE8(e1, l1); addE8(e3, l1);
  }
  barWait(bV, 0);
  // Transpose sV8 [128 keys][64 d] (SWIZZLE_64B) -> sVT8 [64 d][128 keys] (SWIZZLE_128B + PERM16)
  {
    const uint32_t kg = (uint32_t)(tid >> 4), dg = (uint32_t)(tid & 15);
    const uint32_t kBase = kg * 16u, dBase = dg * 4u;
    const uint32_t dChunk = dg >> 2, dIn16 = (dg & 3u) << 2;
    auto ldV = [&](uint32_t k) __attribute__((always_inline)) -> uint32_t {
      const uint32_t row = kBase + k;
      return *reinterpret_cast<const uint32_t*>(sV8 + row * 64u + ((dChunk ^ ((row >> 1) & 3u)) << 4) + dIn16);
    };
    const uint32_t dst0 = (dBase + 0u) * 128u + ((kg ^ ((dBase + 0u) & 7u)) << 4);
    const uint32_t dst1 = (dBase + 1u) * 128u + ((kg ^ ((dBase + 1u) & 7u)) << 4);
    const uint32_t dst2 = (dBase + 2u) * 128u + ((kg ^ ((dBase + 2u) & 7u)) << 4);
    const uint32_t dst3 = (dBase + 3u) * 128u + ((kg ^ ((dBase + 3u) & 7u)) << 4);
#pragma unroll 1
    for (uint32_t a = 0; a < 4; ++a) {
      const uint32_t r0 = ldV(2u * a), r1 = ldV(2u * a + 1u), r2 = ldV(8u + 2u * a), r3 = ldV(9u + 2u * a);
      const uint32_t t0 = prmtB32(r0, r1, 0x5140u);
      const uint32_t t1 = prmtB32(r2, r3, 0x5140u);
      const uint32_t t2 = prmtB32(r0, r1, 0x7362u);
      const uint32_t t3 = prmtB32(r2, r3, 0x7362u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst0 + a * 4u) = prmtB32(t0, t1, 0x5410u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst1 + a * 4u) = prmtB32(t0, t1, 0x7632u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst2 + a * 4u) = prmtB32(t2, t3, 0x5410u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst3 + a * 4u) = prmtB32(t2, t3, 0x7632u);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const uint32_t uVT = su(sVT8);
  float o[32];
  wgFence();
  mmaPV64E8<0>(o, pa8[0], desc128(uVT + 0));
  mmaPV64E8<1>(o, pa8[1], desc128(uVT + 32));
  mmaPV64E8<1>(o, pa8[2], desc128(uVT + 64));
  mmaPV64E8<1>(o, pa8[3], desc128(uVT + 96));
  wgCommit();
  uint16_t ga8[4], gb8[4];
  const uint8_t* grow = p.qg8 + (size_t)i0 * 256 + 128 + h * 32 + tig * 2;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + et * 8));
    gb8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + 8 * 256 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0);
  const float inv1 = fdividef(p.outScale, l1);
  wgWait0();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
  const bool topH = (wiw < 2);
  uint32_t lo[4], hi[4];
  uint32_t ovfBits = 0u;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const float x0 = topH ? o[4 * et] : o[16 + 4 * et], x1 = topH ? o[4 * et + 1] : o[16 + 4 * et + 1];
    const float y0 = topH ? o[4 * et + 2] : o[16 + 4 * et + 2], y1 = topH ? o[4 * et + 3] : o[16 + 4 * et + 3];
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(x0 * inv0, x1 * inv0)), "r"(decGate2(ga8[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(y0 * inv1, y1 * inv1)), "r"(decGate2(gb8[et])));
    ovfBits |= (((lo[et] & 0x7c007c00u) + 0x04000400u) | ((hi[et] & 0x7c007c00u) + 0x04000400u));
  }
#ifdef LF_FL90
  if ((ovfBits & 0x80008000u) != 0u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
#endif
  uint8_t* sOut = sK8 + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#endif
}
// Bank-conflict-free SMEM E4M3 (8 KiB SWIZZLE_64B, 128x64) -> FP16 (16 KiB SWIZZLE_128B, 128x64) decode for 16a2 WGMMA.
// Uses uint2 halves + per-half compiler barrier so ptxas stays at REG:80 STACK:0 LDL=0 STL=0 while sh[32] is live.
__device__ __forceinline__ void decode8to16Tile(const uint8_t* __restrict__ src8, uint8_t* __restrict__ dst16, int tid) {
  const int c = tid & 3;
  const int rBase = tid >> 2;
  const int d0 = c << 1, d1 = d0 | 1;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = rBase + (p << 5);
    const uint8_t* sp = src8 + (r << 6) + ((c ^ ((r >> 1) & 3)) << 4);
    const int r7 = r & 7;
    const uint2 v0 = *reinterpret_cast<const uint2*>(sp);
    *reinterpret_cast<uint4*>(dst16 + (r << 7) + ((d0 ^ r7) << 4)) = make_uint4(
        unpackE8H2((uint16_t)(v0.x & 0xffffu)), unpackE8H2((uint16_t)(v0.x >> 16)),
        unpackE8H2((uint16_t)(v0.y & 0xffffu)), unpackE8H2((uint16_t)(v0.y >> 16)));
    asm volatile("" ::: "memory");
    const uint2 v1 = *reinterpret_cast<const uint2*>(sp + 8);
    *reinterpret_cast<uint4*>(dst16 + (r << 7) + ((d1 ^ r7) << 4)) = make_uint4(
        unpackE8H2((uint16_t)(v1.x & 0xffffu)), unpackE8H2((uint16_t)(v1.x >> 16)),
        unpackE8H2((uint16_t)(v1.y & 0xffffu)), unpackE8H2((uint16_t)(v1.y >> 16)));
    asm volatile("" ::: "memory");
  }
}
// 16a2 (--no-fp8 --approx=2 multi-wave) atom attention: reads 512 B/atom qg8/kv8 (8 KiB sK8 + 8 KiB sV8 TMA SW64B),
// decodes Q in registers and K/V into shared 16 KiB sBuf16 (SW128B, V decode overlapped behind softmax),
// runs 100% FP16/FP32 WGMMA math (4x m64n128k16.f16 QK, 8x m64n64k16.f16 PV) + branchless #815 u8 gate decode (0 MUFU.TANH),
// guarded by LF_FL_PVOVF on oh[] and gated outputs. 32,832 B SMEM, REG:80, 6 CTAs/SM.
template <int LB = 6, bool ORD0 = true>
__global__ void __launch_bounds__(128, LB) atomAttentionWg90E8Dec16K(const __grid_constant__ ParamsE8 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = ORD0 ? (int)blockIdx.y : (int)blockIdx.x;
  const int ss     = ORD0 ? (p.subsets - 1 - (int)blockIdx.z) : (int)blockIdx.y;
  const int hBase  = (ORD0 ? (int)blockIdx.x : (int)blockIdx.z) * 2;
  const int h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  uint8_t* sBuf16 = smem;           // [0..16384): decoded sK16 then sV16 (SWIZZLE_128B)
  uint8_t* sK8    = smem + 16384;   // [16384..24576): 8 KiB TMA SWIZZLE_64B, later 4 KiB sOut
  uint8_t* sV8    = smem + 24576;   // [24576..32768): 8 KiB TMA SWIZZLE_64B
  uint64_t* bK = reinterpret_cast<uint64_t*>(smem + 32768);
  uint64_t* bV = bK + 1;
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  uint32_t sh[32];
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); sh[2 * nt] = u.x; sh[2 * nt + 1] = u.y; }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 8192);
    tma3(su(sK8), &p.mKv8, bK, hBase * 32, ks, sample);
    barExpect(bV, 8192);
    tma3(su(sV8), &p.mKv8, bV, 128 + hBase * 32, ks, sample);
  }
  const uint8_t* qrow8 = p.qg8 + (size_t)i0 * 256 + h * 32 + tig * 2;
  uint32_t qa[2][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint16_t ea = __ldg(reinterpret_cast<const uint16_t*>(qrow8 + k2 * 16 + j * 8));
      const uint16_t eb = __ldg(reinterpret_cast<const uint16_t*>(qrow8 + 8 * 256 + k2 * 16 + j * 8));
      qa[k2][j * 2]     = unpackE8H2(ea);
      qa[k2][j * 2 + 1] = unpackE8H2(eb);
    }
  }
  const bool topH = (wiw < 2);
  uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a0[j] = topH ? qa[0][j] : 0u; a1[j] = topH ? qa[1][j] : 0u;
    a2[j] = topH ? 0u : qa[0][j]; a3[j] = topH ? 0u : qa[1][j];
  }
  barWait(bK, 0);
  decode8to16Tile(sK8, sBuf16, tid);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const uint32_t uBuf = su(sBuf16);
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
  wgFence();
  mmaQK128H(sh, a0, desc128(uBuf + 0));
  mmaQK128H(sh, a1, desc128(uBuf + 32));
  mmaQK128H(sh, a2, desc128(uBuf + 64));
  mmaQK128H(sh, a3, desc128(uBuf + 96));
  wgCommit();
  if (p.pfGate && wiw < 2 && tig == 0) {
    asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                 :: "l"(p.qg8 + (size_t)i0 * 256 + 128 + hBase * 32),
                    "l"(p.qg8 + (size_t)(i0 + 8u) * 256 + 128 + hBase * 32));
  }
  wgWait0();
  __syncthreads();
  barWait(bV, 0);
  decode8to16Tile(sV8, sBuf16, tid);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t x0 = sh[0], x1 = sh[1];
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) { x0 = hmax2(x0, sh[2 * nt]); x1 = hmax2(x1, sh[2 * nt + 1]); }
  const float2 e0 = __half22float2(toH2(x0)), e1 = __half22float2(toH2(x1));
  float m0 = fmaxf(e0.x, e0.y), m1 = fmaxf(e1.x, e1.y);
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  const uint32_t mh0 = pack2(m0, m0), mh1 = pack2(m1, m1);
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    sh[4 * t + 0] = ex2h2(hsub2(sh[4 * t + 0], mh0));
    sh[4 * t + 1] = ex2h2(hsub2(sh[4 * t + 1], mh1));
    sh[4 * t + 2] = ex2h2(hsub2(sh[4 * t + 2], mh0));
    sh[4 * t + 3] = ex2h2(hsub2(sh[4 * t + 3], mh1));
    const float2 f0 = __half22float2(__hadd2(toH2(sh[4 * t + 0]), toH2(sh[4 * t + 2])));
    const float2 f1 = __half22float2(__hadd2(toH2(sh[4 * t + 1]), toH2(sh[4 * t + 3])));
    l0 += f0.x + f0.y; l1 += f1.x + f1.y;
  }
  __syncthreads();
  uint32_t oh[16] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(oh[i]));
  wgFence();
#pragma unroll
  for (int t = 0; t < 8; ++t) mmaPV64H(oh, sh + 4 * t, desc128(uBuf + t * 2048));
  wgCommit();
  uint16_t ga8[4], gb8[4];
  const uint8_t* grow = p.qg8 + (size_t)i0 * 256 + 128 + h * 32 + tig * 2;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + et * 8));
    gb8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + 8 * 256 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
  wgWait0();
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(oh[i]));
  uint32_t lo[4], hi[4];
  uint32_t ovfBits = 0u;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const uint32_t ux = topH ? oh[2 * et] : oh[8 + 2 * et];
    const uint32_t uy = topH ? oh[2 * et + 1] : oh[8 + 2 * et + 1];
    ovfBits |= ((ux & 0x7c007c00u) + 0x04000400u) | ((uy & 0x7c007c00u) + 0x04000400u);
    const float2 fx = __half22float2(toH2(ux));
    const float2 fy = __half22float2(toH2(uy));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(decGate2(ga8[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(decGate2(gb8[et])));
    ovfBits |= ((lo[et] & 0x7c007c00u) + 0x04000400u) | ((hi[et] & 0x7c007c00u) + 0x04000400u);
  }
#ifdef LF_FL90
  if ((ovfBits & 0x80008000u) != 0u) atomicExch(&fl90::LF_FL_PVOVF, 1u);
#endif
  uint8_t* sOut = sK8 + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#endif
}
// The key table as a window, one of two forms, checked on the host for every job (anything else: the old kernel):
//  clamped: every key is live and key k of subset ss is atom row min(max(32 ss + kBase, 0), rows - 128) + k
//           (what the featuriser writes: the window slides to stay inside the atoms);
//  signed:  live key k of subset ss is row 32 ss + kBase + k and every masked key's row lies outside [0, rows),
//           where the tensor map ends, so the copy engine zero-fills it as the old kernel's masked copies did.
struct Plan { bool ok; int kBase, kLo, kHi, rows; };
inline Plan plan(int subsets, int keys, int queries, size_t q1) {
  const int* q2k = ATOM_TOMA_OVR ? ATOM_TOMA_OVR->h_q2kIdx : M.i("batch.queriesToKeys.indices");
  const float* q2km = ATOM_TOMA_OVR ? ATOM_TOMA_OVR->h_q2kMask : M.f("batch.queriesToKeys.mask");
  const size_t n = (size_t)subsets * keys;
  long rows = 0, c0 = 0; bool any = false, allLive = true;
  for (size_t i = 0; i < n; ++i) {
    const bool live = q2km[i] != 0.f && q2k[i] >= 0 && q2k[i] < 32768;
    if (!live) { allLive = false; continue; }
    rows = std::max(rows, (long)q2k[i] + 1);
    if (!any) { any = true; c0 = (long)q2k[i] - (long)(i % keys) - (long)(i / keys) * queries; }
  }
  if (!any || (size_t)rows > q1) return { false, 0, 0, 0, 0 };
  if (allLive && rows >= keys) {
    const long cb = queries / 2 - keys / 2, hi = rows - keys;
    bool okc = true;
    for (size_t i = 0; i < n && okc; ++i)
      okc = (long)q2k[i] == std::min(std::max((long)(i / keys) * queries + cb, 0L), hi) + (long)(i % keys);
    if (okc) return { true, (int)cb, 0, (int)hi, (int)rows };
  }
  for (size_t i = 0; i < n; ++i) {
    const long row = (long)(i / keys) * queries + c0 + (long)(i % keys);
    const bool live = q2km[i] != 0.f && q2k[i] >= 0 && q2k[i] < 32768;
    if (live ? (long)q2k[i] != row : (row >= 0 && row < rows)) return { false, 0, 0, 0, 0 };
  }
  return { true, (int)c0, -(1 << 30), 1 << 30, (int)rows };
}
}  // namespace atomwg
struct AtomStep {
  Gather queriesToKeys;
  const float *qMask, *kMask;
  bool keyMasked, noResidual;
};
// [a | b] as one (C, 2W) matrix, both stored (in, out)
inline std::string pairedWeight(const std::string& a, const std::string& b, int C, int Wd) {
  return concatColumns(a + "|" + b + "~", C, {{a, Wd, false}, {b, Wd, false}});
}
// act += y * sigmoid(gate); out = sigmoid(scale) * LN(act) + shift; warp per row
template <class TO, bool RAW = false, class TY = TO>
__global__ void __launch_bounds__(128, 12)
gatedAddAdaLnRowsK(float* __restrict__ act, const TY* __restrict__ y, const float* __restrict__ gate,
                   const float* __restrict__ scale, const float* __restrict__ shift,
                   TO* __restrict__ out, size_t rows, int C, size_t period) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* a = act + row * C;
  float s = 0;
  size_t pr = (row < period ? row : (row < (1ull << 32) ? (unsigned)row % (unsigned)period : row % period)) * C;
  if (C == 128) {
    int c0 = lane * 4;
    float4 x = *(const float4*)(a + c0), yy = load4(y + row * 128 + c0), g = __ldg(reinterpret_cast<const float4*>(gate + pr + c0));
    float4 sc = __ldg(reinterpret_cast<const float4*>(scale + pr + c0)), sh = __ldg(reinterpret_cast<const float4*>(shift + pr + c0));
    x.x += yy.x * g.x; x.y += yy.y * g.y; x.z += yy.z * g.z; x.w += yy.w * g.w;
    *(float4*)(a + c0) = x;
    float sum = x.x + x.y + x.z + x.w;
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    float mean = sum * (1.f / 128.f), q = (x.x - mean) * (x.x - mean) + (x.y - mean) * (x.y - mean) + (x.z - mean) * (x.z - mean) + (x.w - mean) * (x.w - mean);
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q * (1.f / 128.f) + ADA_EPS);
    store4(out + row * 128 + c0, sc.x * ((x.x - mean) * inv) + sh.x, sc.y * ((x.y - mean) * inv) + sh.y,
           sc.z * ((x.z - mean) * inv) + sh.z, sc.w * ((x.w - mean) * inv) + sh.w);
    return;
  }
  for (int c = lane; c < C; c += 32) { float v = a[c] + toF(y[row * C + c]) * gate[pr + c]; a[c] = v; s += v; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  __syncwarp();
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = a[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + ADA_EPS);
  for (int c = lane; c < C; c += 32) out[row * C + c] = fromF<TO>(scale[pr + c] * ((a[c] - mean) * inv) + shift[pr + c]);
}
template <class TY = float>
__global__ void addSigmoidGatedK(float* x, const TY* y, const float* gate, size_t n, size_t period,
                                 const float* rowMask = nullptr, int C = 128,
                                 const TY* y2 = nullptr, const float* gate2 = nullptr) {
  if ((n & 3) == 0 && (period & 3) == 0) {
    size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n4 = n >> 2, p4 = period >> 2;
    if (i4 >= n4) return;
    size_t g4 = i4 < p4 ? i4 : (i4 < (1ull << 32) ? (unsigned)i4 % (unsigned)p4 : i4 % p4);
    float4 xv = reinterpret_cast<const float4*>(x)[i4], yv = load4(y + (i4 << 2)),
           gv = reinterpret_cast<const float4*>(gate)[g4];
    xv.x += yv.x * gv.x; xv.y += yv.y * gv.y; xv.z += yv.z * gv.z; xv.w += yv.w * gv.w;
    if (y2) {
      float4 yv2 = load4(y2 + (i4 << 2)), gv2 = reinterpret_cast<const float4*>(gate2)[g4];
      xv.x += yv2.x * gv2.x; xv.y += yv2.y * gv2.y; xv.z += yv2.z * gv2.z; xv.w += yv2.w * gv2.w;
    }
    if (rowMask) {
      size_t r = C == 128 ? (g4 >> 5) : (g4 * 4) / (unsigned)C;
      float m = rowMask[r];
      xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
    }
    reinterpret_cast<float4*>(x)[i4] = xv;
    return;
  }
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    size_t g = i < period ? i : i % period;
    float v = x[i] + toF(y[i]) * gate[g];
    if (y2) v += toF(y2[i]) * gate2[g];
    if (rowMask) v *= rowMask[g / (unsigned)C];
    x[i] = v;
  }
}
template <class TY = float>
inline void addSigmoidGated(float* x, const TY* y, const float* gate, size_t n, size_t period,
                            const float* rowMask = nullptr, int C = 128,
                            const TY* y2 = nullptr, const float* gate2 = nullptr) {
  size_t work = ((n & 3) == 0 && (period & 3) == 0) ? (n >> 2) : n;
  addSigmoidGatedK<TY><<<blocks(work), 256, 0, STREAM>>>(x, y, gate, n, period, rowMask, C, y2, gate2);
}
// One subset's attention, q (+bias) and the gate read out of qg [rows][2W], k and v gathered directly
// out of kvAtomAll [qRows][2W]; writes the gated attention [rows][W]. One warp a query, lanes over keys.
template <class T>
__global__ void atomAttentionFusedK(const T* qg, const float* qBias, const T* kvAtomAll, const int* q2kIdx,
                                    const float* q2kMask, size_t q1, const float* qMask, const float* kMask,
                                    const float* pairLogits, T* out, int queries, int keys, int heads, int D,
                                    bool keyMasked, int subsets, float outScale = 1.f) {
  int s = blockIdx.x, ss = s % subsets, sample = s / subsets, h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int nw = blockDim.x / 32, Wd = heads * D, W2 = 2 * Wd;
  extern __shared__ float sm[];
  float* Ks = sm; float* Vs = sm + keys * (D + 1); float* P = Vs + keys * (D + 1); float* Q = P + nw * keys;
  for (int t = threadIdx.x; t < keys * D; t += blockDim.x) {
    int key = t / D, e = t % D;
    size_t g = (size_t)ss * keys + key;
    bool live = q2kMask[g] != 0.f;
    size_t row = live ? (size_t)q2kIdx[g] + (size_t)sample * q1 : 0;
    Ks[key * (D + 1) + e] = live ? toF(kvAtomAll[row * W2 + h * D + e]) : 0.f;
    Vs[key * (D + 1) + e] = live ? toF(kvAtomAll[row * W2 + Wd + h * D + e]) : 0.f;
  }
  __syncthreads();
  float scale = 1.f / sqrtf((float)D);
  for (int qi = warp; qi < queries; qi += nw) {
    size_t qrow = (size_t)s * queries + qi;
    float* Qw = Q + warp * D;
    for (int e = lane; e < D; e += 32) Qw[e] = toF(qg[qrow * W2 + h * D + e]) + (qBias ? qBias[h * D + e] : 0.f);
    __syncwarp();
    float* Pw = P + warp * keys;
    float mx = -INFINITY;
    for (int key = lane; key < keys; key += 32) {
      float dot = 0;
      for (int e = 0; e < D; ++e) dot += Qw[e] * Ks[key * (D + 1) + e];
      size_t krow = (size_t)ss * keys + key, qm = (size_t)ss * queries + qi;
      float maskBias = keyMasked ? -1e9f * ((1.f - qMask[qm]) + (1.f - kMask[krow]))
                                 : 1e9f * (qMask[qm] - 1.f) * (kMask[krow] - 1.f);
      float l = dot * scale + maskBias + pairLogits[(((size_t)ss * heads + h) * queries + qi) * keys + key];
      Pw[key] = l; mx = fmaxf(mx, l);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float sum = 0;
    for (int key = lane; key < keys; key += 32) { float e = expf(Pw[key] - mx); Pw[key] = e; sum += e; }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    __syncwarp();
    for (int e = lane; e < D; e += 32) {
      float acc = 0;
      for (int key = 0; key < keys; ++key) acc += Pw[key] * Vs[key * (D + 1) + e];
      T val = fromF<T>(acc / sum * sigm(toF(qg[qrow * W2 + Wd + h * D + e])));
      if (outScale != 1.f) val = fromF<T>(outScale * toF(val));
      out[qrow * Wd + h * D + e] = val;
    }
    __syncwarp();
  }
}

// The same attention on the tensor cores, for the f16 path at D = 32, 128 keys, 32 queries:
// two warps of 16 queries a (subset, head); S = Q K^T in registers (mma.sync m16n8k16), the pair
// logits and mask added there, the softmax over the 128 keys in registers, O = P V with P's
// accumulators reused as the A operand, the gate applied on the way out.
template <int D, int KEYS>
#if LF_REG_STAGES
__global__ void __launch_bounds__(64, 4)
#else
__global__ void __launch_bounds__(64, 8)
#endif
atomAttentionMMA(const half* __restrict__ qg, const float* __restrict__ qBias,
    const half* __restrict__ kvAtomAll, const int* __restrict__ q2kIdx, const float* __restrict__ q2kMask, size_t q1,
    const float* __restrict__ qMask, const float* __restrict__ kMask,
    const float* __restrict__ pairLogits, half* __restrict__ out, int queries, int heads, bool keyMasked, float scale, int subsets,
    float outScale = 1.f) {
  static_assert(D == 32, "swizzled D=32");
  constexpr int LD = 32;
  __shared__ __align__(16) half Ks[KEYS * LD];
  __shared__ __align__(16) half Vs[KEYS * LD];
  int s = blockIdx.x, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned su = (unsigned)s, subu = (unsigned)subsets, sample = su < subu ? 0u : su / subu, ss = su - sample * subu;
  PDL_WAIT();       // (a no-op launched the ordinary way)
  // Keep PDL_TRIGGER() strictly AFTER PDL_WAIT(): downstream atomFfn90LnTK preloads p.act before its own PDL_WAIT().
  PDL_TRIGGER();
  const int Wd = heads * D, W2 = 2 * Wd;
  // every load issued before anything waits: K and V gathered asynchronously from kvAtomAll (XOR-swizzled at LD = 32
  // so both cp.async writes and ldmatrix reads are conflict-free), then Q and S's starting value while they land
#pragma unroll
  for (int i = 0; i < KEYS / 16; ++i) {
    int key = i * 16 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 8, cs = c ^ ((key & 3) * 8);
    size_t gk = (size_t)ss * KEYS + key;
    bool live = __ldg(q2kMask + gk) != 0.f;
    const half* src = kvAtomAll + (live ? (size_t)__ldg(q2kIdx + gk) + (size_t)sample * q1 : 0) * W2 + h * D + c;
    cpAsync16(Ks + key * LD + cs, src, live);
    cpAsync16(Vs + key * LD + cs, src + Wd, live);
  }
  cpCommit();
  int q0 = warp * 16, r0 = q0 + g, r1 = r0 + 8;
  size_t i0 = (size_t)s * queries + r0, i1 = (size_t)s * queries + r1;
  float qs = scale * LOG2E;
  auto q2 = [&](size_t i, int e, float2 qb) -> uint32_t {
    float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(qg + i * W2 + h * D + e)));
    return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
  };
  uint32_t qa[D / 16][4];
#pragma unroll
  for (int ks = 0; ks < D / 16; ++ks) {
    int e = ks * 16 + tig * 2;
    float2 qb0 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e)) : make_float2(0.f, 0.f);
    float2 qb1 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e + 8)) : make_float2(0.f, 0.f);
    qa[ks][0] = q2(i0, e, qb0); qa[ks][1] = q2(i1, e, qb0); qa[ks][2] = q2(i0, e + 8, qb1); qa[ks][3] = q2(i1, e + 8, qb1);
  }
  const float4* pl4 = reinterpret_cast<const float4*>(pairLogits) + (((size_t)ss * heads + h) * 32 + warp * 16) * 32 + lane;
  float4 b4 = __ldg(pl4);
  cpWait<0>();
  __syncthreads();
  float sv[KEYS / 8][4];
  float m0 = -1e30f, m1 = -1e30f;
  uint32_t kb[2][4];
  ldsm4(kb[0], Ks + (lane & 7) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
#pragma unroll
  for (int nt = 0; nt < KEYS / 8; ++nt) {
    const int cur = nt & 1;
    sv[nt][0] = b4.x; sv[nt][1] = b4.y;
    sv[nt][2] = b4.z; sv[nt][3] = b4.w;
    if (nt + 1 < KEYS / 8) {
      ldsm4(kb[cur ^ 1], Ks + ((nt + 1) * 8 + (lane & 7)) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
      b4 = __ldg(pl4 + (nt + 1) * 32);
    }
    mma16816(sv[nt], qa[0], kb[cur][0], kb[cur][1]);
    mma16816(sv[nt], qa[1], kb[cur][2], kb[cur][3]);
    m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
    m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
  }
  half2 ga[D / 8], gb[D / 8];
#pragma unroll
  for (int et = 0; et < D / 8; ++et) {
    int e = et * 8 + tig * 2;
    ga[et] = __ldg(reinterpret_cast<const half2*>(qg + i0 * W2 + Wd + h * D + e));
    gb[et] = __ldg(reinterpret_cast<const half2*>(qg + i1 * W2 + Wd + h * D + e));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int t = 0; t < KEYS / 16; ++t) {
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      int nt = 2 * t + s2;
      sv[nt][0] = exp2f(sv[nt][0] - m0); sv[nt][1] = exp2f(sv[nt][1] - m0);
      sv[nt][2] = exp2f(sv[nt][2] - m1); sv[nt][3] = exp2f(sv[nt][3] - m1);
      l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
    }
    uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
    uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
    uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
    pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  float o[D / 8][4] = {};
  uint32_t vb0[2][4], vb1[2][4];
  ldsm4t(vb0[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
  ldsm4t(vb1[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
#pragma unroll
  for (int t = 0; t < KEYS / 16; ++t) {
    const int cur = t & 1;
    if (t + 1 < KEYS / 16) {
      ldsm4t(vb0[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
      ldsm4t(vb1[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
    }
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
    mma16816(o[0], pa, vb0[cur][0], vb0[cur][1]);
    mma16816(o[1], pa, vb0[cur][2], vb0[cur][3]);
    mma16816(o[2], pa, vb1[cur][0], vb1[cur][1]);
    mma16816(o[3], pa, vb1[cur][2], vb1[cur][3]);
  }
  float inv0 = fdividef(1.f, l0), inv1 = fdividef(1.f, l1);
#pragma unroll
  for (int et = 0; et < D / 8; ++et) {
    int e = et * 8 + tig * 2;
    float2 fa = __half22float2(ga[et]), fb = __half22float2(gb[et]);
    half2 h0 = __floats2half2_rn((o[et][0] * inv0) * sigmH(fa.x), (o[et][1] * inv0) * sigmH(fa.y));
    half2 h1 = __floats2half2_rn((o[et][2] * inv1) * sigmH(fb.x), (o[et][3] * inv1) * sigmH(fb.y));
    if (outScale != 1.f) {
      float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      h0 = __floats2half2_rn(outScale * f0.x, outScale * f0.y);
      h1 = __floats2half2_rn(outScale * f1.x, outScale * f1.y);
    }
    *reinterpret_cast<half2*>(out + i0 * Wd + h * D + e) = h0;
    *reinterpret_cast<half2*>(out + i1 * Wd + h * D + e) = h1;
  }
}

// 1-wave Hopper form of atomAttentionMMA<32, 128> (AF3_ATOM_ATT1W=0/1):
// Splits the 128 keys into two 64-key online-softmax halves (sv[8][4] = 32 regs vs 64 regs) and defers gate loads,
// fitting <= 96 regs/thread -> 10 CTAs/SM (1 wave at 261 tok, 2 waves at 522 tok vs 2 / 3 waves at REG:128).
// Also hoists step-invariant q2kMask/q2kIdx and initial pairLogits loads before PDL_WAIT(), and splits cp.async into
// two 64-key commits so keys 64..127 transfer while Half 0 runs on tensor cores.
template <int D, int KEYS, bool SWZ = true>
#if LF_REG_STAGES
__global__ void __launch_bounds__(64, 4)
#else
__global__ void __launch_bounds__(64, 10)
#endif
atomAttentionMMA1W(const half* __restrict__ qg, const float* __restrict__ qBias,
    const half* __restrict__ kvAtomAll, const int* __restrict__ q2kIdx, const float* __restrict__ q2kMask, size_t q1,
    const float* __restrict__ qMask, const float* __restrict__ kMask,
    const float* __restrict__ pairLogits, half* __restrict__ out, int queries, int heads, bool keyMasked, float scale, int subsets,
    float outScale = 1.f) {
  static_assert(D == 32 && KEYS == 128, "swizzled D=32, KEYS=128");
  constexpr int LD = 32, HALF_K = KEYS / 2;
  __shared__ __align__(16) half Ks[KEYS * LD];
  __shared__ __align__(16) half Vs[KEYS * LD];
  const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned bx = (unsigned)blockIdx.x, subu = (unsigned)subsets;
  unsigned sample, ss;
  if constexpr (SWZ) {
    if (gridDim.x > subu) {
      const unsigned ns = (unsigned)gridDim.x / subu;
      ss = bx / ns; sample = bx - ss * ns;
    } else {
      sample = 0u; ss = bx;
    }
  } else {
    sample = bx < subu ? 0u : bx / subu; ss = bx - sample * subu;
  }
  const int s = (int)(sample * subu + ss);
  // Step-invariant index/mask and initial pair-logit loads hoisted before PDL_WAIT()
  int kIdx[KEYS / 16];
#pragma unroll
  for (int i = 0; i < KEYS / 16; ++i) {
    const int key = i * 16 + (threadIdx.x >> 2);
    const size_t gk = (size_t)ss * KEYS + key;
    kIdx[i] = (__ldg(q2kMask + gk) != 0.f) ? __ldg(q2kIdx + gk) : -1;
  }
  const float4* pl4 = reinterpret_cast<const float4*>(pairLogits) + (((size_t)ss * heads + h) * 32 + warp * 16) * 32 + lane;
  float4 b4 = __ldg(pl4);
  // Keep PDL_TRIGGER() strictly AFTER PDL_WAIT(): downstream atomFfn90LnTK preloads p.act before its own PDL_WAIT().
  PDL_WAIT();
  PDL_TRIGGER();
  const int Wd = heads * D, W2 = 2 * Wd;
  const int c = (threadIdx.x & 3) * 8;
  const size_t sampOff = (size_t)sample * q1;
#pragma unroll
  for (int i = 0; i < HALF_K / 16; ++i) {
    const int key = i * 16 + (threadIdx.x >> 2), cs = c ^ (((key >> 1) & 3) * 8);
    const bool live = kIdx[i] >= 0;
    const half* src = kvAtomAll + (live ? (size_t)kIdx[i] + sampOff : 0) * W2 + h * D + c;
    cpAsync16(Ks + key * LD + cs, src, live);
    cpAsync16(Vs + key * LD + cs, src + Wd, live);
  }
  cpCommit();
#pragma unroll
  for (int i = HALF_K / 16; i < KEYS / 16; ++i) {
    const int key = i * 16 + (threadIdx.x >> 2), cs = c ^ (((key >> 1) & 3) * 8);
    const bool live = kIdx[i] >= 0;
    const half* src = kvAtomAll + (live ? (size_t)kIdx[i] + sampOff : 0) * W2 + h * D + c;
    cpAsync16(Ks + key * LD + cs, src, live);
    cpAsync16(Vs + key * LD + cs, src + Wd, live);
  }
  cpCommit();
  const int q0 = warp * 16, r0 = q0 + g;
  const uint32_t i0 = (uint32_t)s * (uint32_t)queries + (uint32_t)r0;
  const float qs = scale * LOG2E;
  auto q2 = [&](uint32_t row, int e, float2 qb) -> uint32_t {
    float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(qg + (size_t)row * W2 + h * D + e)));
    return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
  };
  uint32_t qa[D / 16][4];
#pragma unroll
  for (int ks = 0; ks < D / 16; ++ks) {
    const int e = ks * 16 + tig * 2;
    const float2 qb0 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e)) : make_float2(0.f, 0.f);
    const float2 qb1 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e + 8)) : make_float2(0.f, 0.f);
    qa[ks][0] = q2(i0, e, qb0); qa[ks][1] = q2(i0 + 8u, e, qb0); qa[ks][2] = q2(i0, e + 8, qb1); qa[ks][3] = q2(i0 + 8u, e + 8, qb1);
  }

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[D / 8][4] = {};

  // ---- Half 0: keys 0..63 (while keys 64..127 cp.async is still in flight)
  cpWait<1>();
  __syncthreads();
  {
    float sv[HALF_K / 8][4];
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < HALF_K / 8; ++nt) {
      ldsm4(kb, Ks + (nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      sv[nt][0] = b4.x; sv[nt][1] = b4.y;
      sv[nt][2] = b4.z; sv[nt][3] = b4.w;
      b4 = __ldg(pl4 + (nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
      m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const int nt = 2 * t + s2;
        sv[nt][0] = exp2f(sv[nt][0] - m0); sv[nt][1] = exp2f(sv[nt][1] - m0);
        sv[nt][2] = exp2f(sv[nt][2] - m1); sv[nt][3] = exp2f(sv[nt][3] - m1);
        l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
      }
      const uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
      const uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
      uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
      pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
    }
    uint32_t vb0[4], vb1[4];
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
      ldsm4t(vb0, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      ldsm4t(vb1, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
      mma16816(o[0], pa, vb0[0], vb0[1]);
      mma16816(o[1], pa, vb0[2], vb0[3]);
      mma16816(o[2], pa, vb1[0], vb1[1]);
      mma16816(o[3], pa, vb1[2], vb1[3]);
    }
  }

  // ---- Half 1: keys 64..127 (online softmax merge)
  cpWait<0>();
  __syncthreads();
  half2 ga[D / 8], gb[D / 8];
  {
    float sv[HALF_K / 8][4];
    float m0_1 = -1e30f, m1_1 = -1e30f;
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < HALF_K / 8; ++nt) {
      ldsm4(kb, Ks + (HALF_K + nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      sv[nt][0] = b4.x; sv[nt][1] = b4.y;
      sv[nt][2] = b4.z; sv[nt][3] = b4.w;
      if (nt + 1 < HALF_K / 8) b4 = __ldg(pl4 + (HALF_K / 8 + nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0_1 = fmaxf(m0_1, fmaxf(sv[nt][0], sv[nt][1]));
      m1_1 = fmaxf(m1_1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 1)); m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 2));
    m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 1)); m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 2));
    const float m0_new = fmaxf(m0, m0_1), m1_new = fmaxf(m1, m1_1);
    const float alpha0 = exp2f(m0 - m0_new), alpha1 = exp2f(m1 - m1_new);
    l0 *= alpha0; l1 *= alpha1;
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      o[et][0] *= alpha0; o[et][1] *= alpha0;
      o[et][2] *= alpha1; o[et][3] *= alpha1;
    }
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const int nt = 2 * t + s2;
        sv[nt][0] = exp2f(sv[nt][0] - m0_new); sv[nt][1] = exp2f(sv[nt][1] - m0_new);
        sv[nt][2] = exp2f(sv[nt][2] - m1_new); sv[nt][3] = exp2f(sv[nt][3] - m1_new);
        l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
      }
      const uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
      const uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
      uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
      pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
    }
    // Issue gate loads here (qa is dead, sv shrunk to 16 regs) so they hide behind Half 1's P1*V1 MMAs
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      ga[et] = __ldg(reinterpret_cast<const half2*>(qg + (size_t)i0 * W2 + Wd + h * D + e));
      gb[et] = __ldg(reinterpret_cast<const half2*>(qg + (size_t)(i0 + 8u) * W2 + Wd + h * D + e));
    }
    uint32_t vb0[4], vb1[4];
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
      ldsm4t(vb0, Vs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      ldsm4t(vb1, Vs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
      mma16816(o[0], pa, vb0[0], vb0[1]);
      mma16816(o[1], pa, vb0[2], vb0[3]);
      mma16816(o[2], pa, vb1[0], vb1[1]);
      mma16816(o[3], pa, vb1[2], vb1[3]);
    }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(outScale, l0), inv1 = fdividef(outScale, l1);
  auto sg2 = [](half2 x) -> uint32_t {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    uint32_t u = *reinterpret_cast<const uint32_t*>(&x), h, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
#else
    float2 f = __half22float2(x);
    return pack2(1.f / (1.f + expf(-f.x)), 1.f / (1.f + expf(-f.y)));
#endif
  };
#pragma unroll
  for (int et = 0; et < D / 8; ++et) {
    const int e = et * 8 + tig * 2;
    uint32_t r0, r1;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(pack2(o[et][0] * inv0, o[et][1] * inv0)), "r"(sg2(ga[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(pack2(o[et][2] * inv1, o[et][3] * inv1)), "r"(sg2(gb[et])));
    *reinterpret_cast<uint32_t*>(out + (size_t)i0 * Wd + h * D + e) = r0;
    *reinterpret_cast<uint32_t*>(out + (size_t)(i0 + 8u) * Wd + h * D + e) = r1;
  }
}

// Hopper half-pairLogits + ex2.approx.f16x2 + zero-spill variant of atomAttentionMMA1W<32, 128, true> (AF3_ATOM_ATT_H2=1):
// Cuts step-invariant pairLogits L2 traffic in half (float4 -> uint2), keeps Q@K^T and P@V in f32 accumulate (Q*K can
// exceed FP16 max in targetFeat.encoder), computes P on-the-fly via ex2.approx.f16x2 interleaved with PV, and hits STACK:0.
inline bool atomU4On() {
  static const bool on = !(getenv("AF3_ATOM_U4") && !atoi(getenv("AF3_ATOM_U4")));
  return on;
}
inline bool atomAttH2On() {
  static const bool on = [] {
    if (!hopperKernels()) return false;
    if (getenv("AF3_ATOM_ATT1W") && !atoi(getenv("AF3_ATOM_ATT1W"))) return false;
    if (getenv("AF3_ATOM_SWZ") && !atoi(getenv("AF3_ATOM_SWZ"))) return false;
    return !(getenv("AF3_ATOM_ATT_H2") && !atoi(getenv("AF3_ATOM_ATT_H2")));
  }();
  return on;
}
template <int D, int KEYS, bool PACKED_IDS = false, bool VEC = false, bool STAGE_Q = false>
#if LF_REG_STAGES
__global__ void __launch_bounds__(64, 4)
#else
__global__ void __launch_bounds__(64, 10)
#endif
atomAttentionMMA1WH2(const half* __restrict__ qg, const float* __restrict__ qBias,
    const half* __restrict__ kvAtomAll, const int* __restrict__ q2kIdx, const float* __restrict__ q2kMask, size_t q1,
    const half* __restrict__ pairLogitsH, half* __restrict__ out, int queries, int heads, float scale, int subsets,
    float outScale = 1.f, const uint16_t* __restrict__ packedIds = nullptr) {
  static_assert(D == 32 && KEYS == 128, "swizzled D=32, KEYS=128");
  constexpr int LD = 32, HALF_K = KEYS / 2;
  __shared__ __align__(16) half Ks[KEYS * LD];
  __shared__ __align__(16) half Vs[KEYS * LD];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned subu = (unsigned)subsets;
  int h;
  unsigned sample, ss;
  // (fable #376 ORD2 / claude q189 / chatgpt #490 / gemini: when S=5 and subsets >= 240 (L >= 1000), remap
  //  (sample, ss, h) -> (h, sample, subsets - 1 - ss) to group the 4 heads per (sample, ss) and traverse subsets in
  //  descending order after forward atomQkv90Ln2K / before forward atomFfn90Ln2K. Specializing on gridDim.x == 5u avoids
  //  runtime variable division and leaves S=1 untouched; SXM R0 S5 200-step diffusion: -4.3/-5.7/-9.5 ms 16a2, -4.3/-3.1/-6.8 ms 8a2 at 1000/1200/1400.)
  if (heads == 4 && gridDim.x == 5u && subsets >= 240) {
    const unsigned lin = ((unsigned)blockIdx.z * (unsigned)gridDim.y + (unsigned)blockIdx.y) * 5u + (unsigned)blockIdx.x;
    h = (int)(lin & 3u);
    const unsigned t = lin >> 2;
    const unsigned q = t / 5u;
    ss = subu - 1u - q;
    sample = t - q * 5u;
  } else {
    h = (int)blockIdx.z;
    sample = (unsigned)blockIdx.x;
    ss = (unsigned)blockIdx.y;
  }
  const int s = (int)(sample * subu + ss);
  int kIdx[KEYS / 16];
  bool ok[KEYS / 16];
  if constexpr (PACKED_IDS) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(packedIds) + (size_t)ss * 16 + (threadIdx.x >> 2));
    const unsigned ws[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
    for (int i = 0; i < KEYS / 16; ++i) {
      const unsigned v = (ws[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
      ok[i] = (v & 0x8000u) != 0u;
      kIdx[i] = (int)(v & 0x7fffu);
    }
  } else {
#pragma unroll
    for (int i = 0; i < KEYS / 16; ++i) {
      const int key = i * 16 + (threadIdx.x >> 2);
      const unsigned gk = ss * KEYS + (unsigned)key;
      const int idx = __ldg(q2kIdx + gk);
      const float mask = __ldg(q2kMask + gk);
      ok[i] = (mask != 0.f && idx >= 0);
      kIdx[i] = ok[i] ? idx : 0;
    }
  }
  const uint2* pl2 = reinterpret_cast<const uint2*>(pairLogitsH) + (((size_t)ss * heads + h) * 32 + warp * 16) * 32 + lane;
  uint2 b2 = __ldca(pl2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr bool stageQ = STAGE_Q;
#else
  constexpr bool stageQ = false;
#endif
  float2 qbb[stageQ ? 4 : 1];
  if constexpr (stageQ) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qbb[j] = qBias ? __ldca(reinterpret_cast<const float2*>(qBias + h * D + tig * 2 + j * 8)) : make_float2(0.f, 0.f);
  }
  PDL_WAIT();
  PDL_TRIGGER();
  const int Wd = heads * D, W2 = 2 * Wd, c = (threadIdx.x & 3) * 8;
  // Queue two vector copies per lane before either K/V group. Warp-private Q is 1024 bytes.
  half* sq = nullptr;
  if constexpr (stageQ) {
    __shared__ __align__(16) half Qtile[1024];
    sq = Qtile + warp * 512;
    half* qw = sq + g * 32 + (tig ^ ((g >> 1) & 3)) * 8;
    const unsigned row = (unsigned)s * (unsigned)queries + (unsigned)(warp * 16 + g);
    const half* fromQ = qg + (size_t)row * W2 + h * D + tig * 8;
    cpAsync16(qw, fromQ, true);
    cpAsync16(qw + 256, fromQ + 8 * W2, true);
    cpCommit();
  }
  const size_t sampOff = (size_t)sample * q1;
  const half* kvBase = kvAtomAll + sampOff * (unsigned)W2 + h * D + c;
#pragma unroll
  for (int i = 0; i < HALF_K / 16; ++i) {
    const int key = i * 16 + (threadIdx.x >> 2), cs = c ^ (((key >> 1) & 3) * 8);
    const bool live = ok[i];
    const half* src = kvBase + (size_t)(unsigned)kIdx[i] * (unsigned)W2;
    cpAsync16(Ks + key * LD + cs, src, live);
    cpAsync16(Vs + key * LD + cs, src + Wd, live);
  }
  cpCommit();
#pragma unroll
  for (int i = HALF_K / 16; i < KEYS / 16; ++i) {
    const int key = i * 16 + (threadIdx.x >> 2), cs = c ^ (((key >> 1) & 3) * 8);
    const bool live = ok[i];
    const half* src = kvBase + (size_t)(unsigned)kIdx[i] * (unsigned)W2;
    cpAsync16(Ks + key * LD + cs, src, live);
    cpAsync16(Vs + key * LD + cs, src + Wd, live);
  }
  cpCommit();
  const int q0 = warp * 16, r0 = q0 + g;
  const uint32_t i0 = (uint32_t)s * (uint32_t)queries + (uint32_t)r0;
  const float qs = scale * LOG2E;
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t qa[D / 16][4];
  if constexpr (stageQ) {
    cpWait<2>();
    __syncwarp();
    uint32_t qr0[4], qr1[4];
    half* qr = sq + (lane & 7) * 32 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8;
    ldsm4(qr0, qr);
    ldsm4(qr1, qr + 256);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a = __half22float2(toH2(qr0[j])), b = __half22float2(toH2(qr1[j]));
      qa[j >> 1][(j & 1) * 2]     = pack2((a.x + qbb[j].x) * qs, (a.y + qbb[j].y) * qs);
      qa[j >> 1][(j & 1) * 2 + 1] = pack2((b.x + qbb[j].x) * qs, (b.y + qbb[j].y) * qs);
    }
  } else {
    auto q2 = [&](uint32_t row, int e, float2 qb) -> uint32_t {
      float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(qg + (size_t)row * W2 + h * D + e)));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const int e = ks * 16 + tig * 2;
      const float2 qb0 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e)) : make_float2(0.f, 0.f);
      const float2 qb1 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e + 8)) : make_float2(0.f, 0.f);
      qa[ks][0] = q2(i0, e, qb0); qa[ks][1] = q2(i0 + 8u, e, qb0); qa[ks][2] = q2(i0, e + 8, qb1); qa[ks][3] = q2(i0 + 8u, e + 8, qb1);
    }
  }
  auto ex2_h2 = [](uint32_t x) -> uint32_t {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
    return r;
#else
    __half2 h; memcpy(&h, &x, 4); float2 f = __half22float2(h);
    return pack2(exp2f(f.x), exp2f(f.y));
#endif
  };

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[D / 8][4] = {};

  // Half 0: keys 0..63
  cpWait<1>();
  __syncthreads();
  {
    float sv[HALF_K / 8][4];
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < HALF_K / 8; ++nt) {
      ldsm4(kb, Ks + (nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      const float2 f0 = __half22float2(toH2(b2.x)), f1 = __half22float2(toH2(b2.y));
      sv[nt][0] = f0.x; sv[nt][1] = f0.y; sv[nt][2] = f1.x; sv[nt][3] = f1.y;
      b2 = __ldg(pl2 + (nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
      m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
    uint32_t vb0[4], vb1[4];
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
      uint32_t pa[4];
      pa[0] = ex2_h2(pack2(sv[2 * t][0] - m0, sv[2 * t][1] - m0));
      pa[1] = ex2_h2(pack2(sv[2 * t][2] - m1, sv[2 * t][3] - m1));
      pa[2] = ex2_h2(pack2(sv[2 * t + 1][0] - m0, sv[2 * t + 1][1] - m0));
      pa[3] = ex2_h2(pack2(sv[2 * t + 1][2] - m1, sv[2 * t + 1][3] - m1));
      const float2 f0 = __half22float2(__hadd2(toH2(pa[0]), toH2(pa[2])));
      const float2 f1 = __half22float2(__hadd2(toH2(pa[1]), toH2(pa[3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      ldsm4t(vb0, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      ldsm4t(vb1, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[0], pa, vb0[0], vb0[1]);
      mma16816(o[1], pa, vb0[2], vb0[3]);
      mma16816(o[2], pa, vb1[0], vb1[1]);
      mma16816(o[3], pa, vb1[2], vb1[3]);
    }
  }

  // Half 1: keys 64..127
  cpWait<0>();
  __syncthreads();
  // Vs[0..31] is now dead (Half 1 only reads Vs[64..127]): overlap the 2x16B gate loads behind Half 1 compute.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (VEC) {
    half* sharedGate = Vs + warp * 512;
    half* gw = sharedGate + g * 32 + (tig ^ ((g >> 1) & 3)) * 8;
    const half* gs = qg + (size_t)i0 * W2 + Wd + h * D + tig * 8;
    cpAsync16(gw, gs, true);
    cpAsync16(gw + 256, gs + 8 * W2, true);
    cpCommit();
  }
#endif
  {
    float sv[HALF_K / 8][4];
    float m0_1 = -1e30f, m1_1 = -1e30f;
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < HALF_K / 8; ++nt) {
      ldsm4(kb, Ks + (HALF_K + nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      const float2 f0 = __half22float2(toH2(b2.x)), f1 = __half22float2(toH2(b2.y));
      sv[nt][0] = f0.x; sv[nt][1] = f0.y; sv[nt][2] = f1.x; sv[nt][3] = f1.y;
      if (nt + 1 < HALF_K / 8) b2 = __ldg(pl2 + (HALF_K / 8 + nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0_1 = fmaxf(m0_1, fmaxf(sv[nt][0], sv[nt][1]));
      m1_1 = fmaxf(m1_1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 1)); m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 2));
    m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 1)); m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 2));
    const float m0_new = fmaxf(m0, m0_1), m1_new = fmaxf(m1, m1_1);
    const float alpha0 = exp2f(m0 - m0_new), alpha1 = exp2f(m1 - m1_new);
    l0 *= alpha0; l1 *= alpha1;
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      o[et][0] *= alpha0; o[et][1] *= alpha0;
      o[et][2] *= alpha1; o[et][3] *= alpha1;
    }
    uint32_t vb0[4], vb1[4];
#pragma unroll
    for (int t = 0; t < HALF_K / 16; ++t) {
      uint32_t pa[4];
      pa[0] = ex2_h2(pack2(sv[2 * t][0] - m0_new, sv[2 * t][1] - m0_new));
      pa[1] = ex2_h2(pack2(sv[2 * t][2] - m1_new, sv[2 * t][3] - m1_new));
      pa[2] = ex2_h2(pack2(sv[2 * t + 1][0] - m0_new, sv[2 * t + 1][1] - m0_new));
      pa[3] = ex2_h2(pack2(sv[2 * t + 1][2] - m1_new, sv[2 * t + 1][3] - m1_new));
      const float2 f0 = __half22float2(__hadd2(toH2(pa[0]), toH2(pa[2])));
      const float2 f1 = __half22float2(__hadd2(toH2(pa[1]), toH2(pa[3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      ldsm4t(vb0, Vs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      ldsm4t(vb1, Vs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[0], pa, vb0[0], vb0[1]);
      mma16816(o[1], pa, vb0[2], vb0[3]);
      mma16816(o[2], pa, vb1[0], vb1[1]);
      mma16816(o[3], pa, vb1[2], vb1[3]);
    }
  }
  half2 ga[D / 8], gb[D / 8];
  // The wait and block barrier for the second half freed the first half of Ks and Vs.
  // Each warp now uses a private 16 x 32 region in each. Stage the gate in 16-byte segments.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (VEC) {
    half* sharedGate=Vs+warp*512;
    cpWait<0>();
    __syncwarp();
    uint32_t gg0[4],gg1[4];
    half* gr=sharedGate+(lane&7)*32+((lane>>3)^((lane>>1)&3))*8;
    ldsm4(gg0,gr);
    ldsm4(gg1,gr+256);
#pragma unroll
    for(int j=0;j<4;j++){ga[j]=toH2(gg0[j]);gb[j]=toH2(gg1[j]);}
  } else
#endif
  {
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      ga[et] = __ldg(reinterpret_cast<const half2*>(qg + (size_t)i0 * W2 + Wd + h * D + e));
      gb[et] = __ldg(reinterpret_cast<const half2*>(qg + (size_t)(i0 + 8u) * W2 + Wd + h * D + e));
    }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(outScale, l0), inv1 = fdividef(outScale, l1);
  auto sg2 = [](half2 x) -> uint32_t {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    uint32_t u = *reinterpret_cast<const uint32_t*>(&x), h, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
#else
    float2 f = __half22float2(x);
    return pack2(1.f / (1.f + expf(-f.x)), 1.f / (1.f + expf(-f.y)));
#endif
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (VEC) {
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      uint32_t r0, r1;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(pack2(o[et][0] * inv0, o[et][1] * inv0)), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(pack2(o[et][2] * inv1, o[et][3] * inv1)), "r"(sg2(gb[et])));
      lo[et]=r0;hi[et]=r1;
    }
    half* sharedOut=Ks+warp*512;
    const uint32_t sm=(uint32_t)__cvta_generic_to_shared(sharedOut+(lane&7)*32+((lane>>3)^((lane>>1)&3))*8);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"::"r"(sm),"r"(lo[0]),"r"(lo[1]),"r"(lo[2]),"r"(lo[3]):"memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"::"r"(sm+512),"r"(hi[0]),"r"(hi[1]),"r"(hi[2]),"r"(hi[3]):"memory");
    __syncwarp();
    // Rematerialize the output lane to avoid spilling its address across both halves.
    unsigned ep = tig;
    if constexpr (stageQ) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep)); }
    const half* rp=sharedOut+g*32+(tig^((g>>1)&3))*8;
    *reinterpret_cast<uint4*>(out+(size_t)i0*Wd+(unsigned)h*D+(ep&3)*8)=*reinterpret_cast<const uint4*>(rp);
    *reinterpret_cast<uint4*>(out+(size_t)(i0+8u)*Wd+(unsigned)h*D+(ep&3)*8)=*reinterpret_cast<const uint4*>(rp+256);
  } else
#endif
  {
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      uint32_t r0, r1;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(pack2(o[et][0] * inv0, o[et][1] * inv0)), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(pack2(o[et][2] * inv1, o[et][3] * inv1)), "r"(sg2(gb[et])));
      *reinterpret_cast<uint32_t*>(out + (size_t)i0 * Wd + h * D + e) = r0;
      *reinterpret_cast<uint32_t*>(out + (size_t)(i0 + 8u) * Wd + h * D + e) = r1;
    }
  }
}

// rf3's q/k LayerNorm in an atom block: per atom row, q (with its bias, which the attention then
// does not add again) and k each normalised over heads x dimension, scale and offset; a warp a row.
// Keys are normalised per atom before the gather - the same arithmetic on every real key (a padded
// slot, which the reference would normalise too, is masked out of rf3's attention).
template <class T>
__global__ void __launch_bounds__(256, 8) atomKqNormK(T* __restrict__ qg, T* __restrict__ kv, const float* __restrict__ qBias,
    const float* __restrict__ qs, const float* __restrict__ qo, const float* __restrict__ ks,
    const float* __restrict__ ko, size_t rows, int Wd) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31, side = blockIdx.y;
  if (row >= rows) return;
  T* x = (side ? kv : qg) + row * 2 * Wd;
  const float* sc = side ? ks : qs; const float* of = side ? ko : qo;
  if (Wd == 128) {
    int c0 = lane * 4;
    float4 xv = load4(x + c0), sc4 = *(const float4*)(sc + c0), of4 = *(const float4*)(of + c0);
    if (!side) {
      float4 qb = *(const float4*)(qBias + c0);
      xv.x += qb.x; xv.y += qb.y; xv.z += qb.z; xv.w += qb.w;
    }
    float s = xv.x + xv.y + xv.z + xv.w;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 128.f), q = (xv.x - mean) * (xv.x - mean) + (xv.y - mean) * (xv.y - mean) + (xv.z - mean) * (xv.z - mean) + (xv.w - mean) * (xv.w - mean);
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
    store4(x + c0, (xv.x - mean) * inv * sc4.x + of4.x, (xv.y - mean) * inv * sc4.y + of4.y,
           (xv.z - mean) * inv * sc4.z + of4.z, (xv.w - mean) * inv * sc4.w + of4.w);
    return;
  }
  float s = 0;
  for (int c = lane; c < Wd; c += 32) s += toF(x[c]) + (side ? 0.f : qBias[c]);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / Wd, q = 0;
  for (int c = lane; c < Wd; c += 32) { float d = toF(x[c]) + (side ? 0.f : qBias[c]) - mean; q += d * d; }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  float inv = rsqrtf(q / Wd + 1e-5f);
  for (int c = lane; c < Wd; c += 32)
    x[c] = fromF<T>((toF(x[c]) + (side ? 0.f : qBias[c]) - mean) * inv * sc[c] + of[c]);
}
__global__ void fillOnesK(float* x, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = 1.f; }
inline const float* ones(size_t n) {           // a device vector of ones, at least n long
  static LF_TLS float* o = nullptr; static LF_TLS size_t have = 0;
  if (n > have) { if (o) CK(cudaFree(o)); o = dalloc(n); fillOnesK<<<blocks(n), 256, 0, STREAM>>>(o, n); CK(cudaStreamSynchronize(STREAM)); have = n; }
  return o;
}
inline const float* zeros(size_t n) {          // a device vector of zeros, at least n long
  static LF_TLS float* z = nullptr; static LF_TLS size_t have = 0;
  if (n > have) { if (z) CK(cudaFree(z)); z = dalloc(n); CK(cudaMemsetAsync(z, 0, n * 4, STREAM)); CK(cudaStreamSynchronize(STREAM)); have = n; }
  return z;
}
// One block of the cross-attention transformer, in place on act [queryRows][C], from the block's cache.
// T is the GEMM inputs' type (f16 on the fast path); the residual stream stays f32.
// several GPUs, the diffusion's tokens split (one sample): the atom blocks on subsets [ATOM_S0, ATOM_S1) only - a
// rank's own atoms and a halo (atomRangeFor); ATOM_S1 0: every subset
inline LF_TLS int ATOM_S0 = 0, ATOM_S1 = 0;
template <class T>
void crossAttentionBlockT(float* actAll, const AtomStep& st, const AtomBlockCache& bc, const AtomShape& sh,
                          int C, int heads, int D, const std::string& B, const float* prevGateAll = nullptr,
                          const float* prevMaskAll = nullptr, bool deferAdd = false, const float* postMaskAll = nullptr,
                          const float* prevAttGateAll = nullptr, bool preNormed = false,
                          const float* foldMaskAll = nullptr, bool* didFold = nullptr,
                          half* act16Out = nullptr, bool* didAct16Out = nullptr,
                          const __nv_bfloat16* actStateIn = nullptr, __nv_bfloat16* actStateOut = nullptr,
                          bool* didActStateOut = nullptr, bool skipAct32 = false, bool* didSkipAct32 = nullptr) {
  if (didFold) *didFold = false;
  if (didAct16Out) *didAct16Out = false;
  if (didActStateOut) *didActStateOut = false;
  if (didSkipAct32) *didSkipAct32 = false;
  size_t q1 = (size_t)sh.subsets * sh.queries;                  // one sample's query rows
  size_t qRows = q1 * NS;
  int Wd = heads * D;
  // the subsets this call computes: their query rows r0.. (R of them) and key rows k0..; every per-row tensor
  // below is addressed from there, its period (q1) unchanged
  const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
  const int nS = part ? ATOM_S1 - ATOM_S0 : sh.subsets * NS, subs = part ? nS : sh.subsets;
  const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, k0 = part ? (size_t)ATOM_S0 * sh.keys : 0;
  const size_t R = part ? (size_t)nS * sh.queries : qRows;
  auto at = [](const float* p, size_t k) { return p ? p + k : p; };      // (a null tensor stays null)
  float* act = actAll + r0 * C;
  T* projected = scratch<T>("ab.projected", qRows * C) + r0 * C;
  const bool hasTr2 = hasW(B + ".Transition2");
  const float *qScale = at(bc.qScale, r0 * C), *qShift = at(bc.qShift, r0 * C), *kScale = at(bc.kScale, r0 * C), *kShift = at(bc.kShift, r0 * C);
  const float *zg = at(bc.zg, r0 * C), *ffwScale = at(bc.ffwScale, r0 * C), *ffwShift = at(bc.ffwShift, r0 * C), *tg = at(bc.tg, r0 * C);
  const float *prevGate = at(prevGateAll, r0 * C); const T *prevY = prevGate ? projected : nullptr;
  const float *prevAttGate = at(prevAttGateAll, r0 * C);
  const T *prevAtt = prevAttGate ? (hasTr2 ? scratch<T>("ab.attention", qRows * C) + r0 * C : scratch<T>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
  const float *prevMask = at(prevMaskAll, r0), *postMask = at(postMaskAll, r0), *foldMask = at(foldMaskAll, r0);
  const float* pairLogits = at(bc.pairLogits, (size_t)(part ? ATOM_S0 : 0) * heads * sh.queries * sh.keys);
  const float *qMask = at(st.qMask, r0), *kMask = at(st.kMask, k0);
  // rf3's wiring: the transition reads the block's INPUT, both terms added to act
  T* xqBase = scratch<T>("ab.xqk", 2 * qRows * C);
  T* xq = xqBase + r0 * C;
  T* xk = xqBase + qRows * C + r0 * C;
  T* tn = (st.noResidual ? scratch<T>("ab.tn", qRows * C) : xqBase) + r0 * C;
  T* qgBase = scratch<T>("ab.qgkv", 2 * qRows * 2 * Wd);
  T* qg = qgBase + r0 * 2 * Wd;
  T* kvAtomAll = qgBase + qRows * 2 * Wd;        // (the key gather reads it by absolute row)
  T* kvAtom = kvAtomAll + r0 * 2 * Wd;
  bool fusedQkv = false;
  bool didStAct16 = false;
  bool wantWgE8 = false;
  bool wantWgE8_16 = false;
  atomwg::Plan wgPlanPre{ false, 0, 0, 0, 0 };
  if constexpr (std::is_same_v<T, half>) {
    if (!st.noResidual && !bc.chained && !part && affn90::useQkvLn(C, Wd, R)) {
      const bool haccOkPre = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      const bool want8a2E8 = fp8TriHopper() && atomAttE8On();
      static const bool wgPvhEnvPre = !(getenv("AF3_ATOM_WG_PVH") && !atoi(getenv("AF3_ATOM_WG_PVH")));
      const bool want16a2E8 = !fp8TriHopper() && atomAttE8_16a2On() && wgPvhEnvPre;
      if ((want8a2E8 || want16a2E8) && D == 32 && sh.keys == 128 && sh.queries == 32 && heads == 4 && NS > 1 &&
          lfmath::allowApprox2() && haccOkPre && !ADA_RAW &&
          atomAttH2On() && !st.keyMasked && atomU4On() && sh.subsets <= 1024 && !hasW(B + ".queryLayerNormScale")) {
        static const bool pdlPre = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
        static const int attWgPre = getenv("AF3_ATOM_WG") ? atoi(getenv("AF3_ATOM_WG")) : 1;
        static const int wgSmsPre = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
        const bool oneWavePre = (long)NS * subs * 2 <= 4L * wgSmsPre;
        const bool wgWantF16Pre = (attWgPre == 3 || attWgPre == 7 || (attWgPre == 1 && !oneWavePre));
        const float* qBiasPre = W(B + ".qBias");
        if (wgWantF16Pre && pdlPre && qBiasPre) {
          wgPlanPre = atomwg::plan(sh.subsets, sh.keys, sh.queries, q1);
          if (wgPlanPre.ok) {
            wantWgE8 = want8a2E8;
            wantWgE8_16 = want16a2E8;
            if (!affn90::FUSEQ.done) {
              affn90::FUSEQ.reqOut8 = true;
              affn90::FUSEQ.reqQBias = qBiasPre;
              affn90::FUSEQ.reqOvf = fl90::pvOvfPtr();
              affn90::FUSEQ.reqQScale = (1.f / sqrtf((float)D)) * 1.4426950408889634f;
            }
          }
        }
      }
      if (!wantWgE8 && !wantWgE8_16) affn90::FUSEQ.reqOut8 = false;
      const bool stPending = preNormed && affn90::STARTQ.pending && affn90::atomSt16On();
      const bool ok16 = lfmath::allowApprox() && !fl90::PV_HACC_OFF && !ADA_RAW && !prevY && (!preNormed || stPending);
      static const bool foldOnQ = !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
      const bool canStAct16 = stPending && ok16 && actStateOut != nullptr && hasTr2 && !hasW(B + ".ffwAToB") &&
                              Wd == 128 && affn90::useLn(C, C * 2, R) && !(deferAdd && (!foldOnQ || didFold == nullptr));
      affn90::runQkvLn(act, prevY, prevGate, prevMask, qScale, qShift, kScale, kShift, xq, xk, qg, kvAtom,
                       Wh(B + ".qProjection"), Wh(B + ".gatingQuery"), Wh(B + ".kProjection"), Wh(B + ".vProjection"),
                       (int)R, (int)q1, ADA_RAW ? 0.1f : 1e-5f, preNormed,
                       ok16 ? bc.qScSh16 : nullptr, ok16 ? bc.kScSh16 : nullptr, ok16 ? actStateIn : nullptr,
                       canStAct16 ? actStateOut : nullptr, &didStAct16);
      fusedQkv = true;
    }
  }
  if (!fusedQkv) {
  if (!preNormed) {
    if (bc.chained) {         // xk = adaLN_k(adaLN_q(x)): the queries normalised in f32 first
      if (C == 128) {
        if (ADA_RAW) adaLnChained128K<T, true, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, qScale, qShift, kScale, kShift, xq, xk, R, q1, prevY, prevGate, prevMask);
        else adaLnChained128K<T, false, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, qScale, qShift, kScale, kShift, xq, xk, R, q1, prevY, prevGate, prevMask);
      } else {
        if (prevY) addSigmoidGated<T>(act, prevY, prevGate, R * C, q1 * C, prevMask, C);
        float* xqF = scratch<float>("ab.xqF", qRows * C) + r0 * C;
        adaLn<float>(act, qScale, qShift, xqF, R, C, q1);
        if constexpr (std::is_same_v<T, half>) toHalfK<<<blocks(R * C), 256, 0, STREAM>>>(xqF, xq, R * C);
        else CK(cudaMemcpyAsync(xq, xqF, R * C * 4, cudaMemcpyDeviceToDevice, STREAM));
        adaLn<T>(xqF, kScale, kShift, xk, R, C, q1);
      }
    } else {
      const float* s3 = st.noResidual ? ffwScale : nullptr;
      const float* h3 = st.noResidual ? ffwShift : nullptr;
      T* o3 = st.noResidual ? tn : nullptr;
      if (ADA_RAW) adaLn2K<T, true, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, qScale, qShift, kScale,
                                                                              kShift, xq, xk, R, C, q1, prevY, prevGate, prevMask, s3, h3, o3, prevAtt, prevAttGate);
      else adaLn2K<T, false, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, qScale, qShift, kScale, kShift, xq, xk,
                                                                  R, C, q1, prevY, prevGate, prevMask, s3, h3, o3, prevAtt, prevAttGate);
    }
  }
  {
    std::string w = concatColumns(B + ".qgkv~stack", 1, {{pairedWeight(B + ".qProjection", B + ".gatingQuery", C, Wd), C * 2 * Wd, false},
                                                         {pairedWeight(B + ".kProjection", B + ".vProjection", C, Wd), C * 2 * Wd, false}});
    const void* Wp; if constexpr (std::is_same_v<T, float>) Wp = W(w); else Wp = Wh(w);
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 2 * Wd, (int)R, C, &one, Wp, cudaType<T>(), 2 * Wd,
       (long long)C * 2 * Wd, xq, cudaType<T>(), C, (long long)qRows * C, &zero, qg, cudaType<T>(), 2 * Wd,
       (long long)qRows * 2 * Wd, 2, CUBLAS_COMPUTE_32F,
       std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  }
  const float* qBias = W(B + ".qBias");
  if (hasW(B + ".queryLayerNormScale")) {       // rf3: normalised per atom row, the q bias inside
    atomKqNormK<T><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qg, kvAtom, qBias, W(B + ".queryLayerNormScale"),
      W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), R, Wd);
    qBias = nullptr;
  }
  T* gathered = scratch<T>("ab.gathered", qRows * Wd) + r0 * Wd;
  const float outScale = hasTr2 ? 1.f : 2.f;    // chai: no Transition2, gated output scaled by 2
  int warps = 8;
  size_t smem = ((size_t)sh.keys * (D + 1) * 2 + (size_t)warps * sh.keys + (size_t)warps * D) * 4;
  dim3 grid((unsigned)nS, heads);
  if constexpr (std::is_same_v<T, half>) {
    if (D == 32 && sh.keys == 128 && sh.queries == 32)
    {
      // (Hopper: launched dependent on atomQkv90LnTK, so its blocks are resident when the projection drains; AF3_ATOM_PDL=0)
      static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
      static const bool att1w = !(getenv("AF3_ATOM_ATT1W") && !atoi(getenv("AF3_ATOM_ATT1W")));
      static const bool attSwz = !(getenv("AF3_ATOM_SWZ") && !atoi(getenv("AF3_ATOM_SWZ")));
      if (atomAttH2On() && !st.keyMasked) {
        const bool packedOn = atomU4On() && sh.subsets <= 1024;
        const size_t fullPer = (size_t)sh.subsets * heads * 32 * 128;
        const uint16_t* packedIds = packedOn ? (reinterpret_cast<const uint16_t*>(bc.pairLogits + fullPer / 2) + k0) : nullptr;
        const half* plH = reinterpret_cast<const half*>(bc.pairLogits) + (size_t)(part ? ATOM_S0 : 0) * heads * sh.queries * sh.keys;
        const dim3 gridH2((unsigned)NS, (unsigned)subs, (unsigned)heads);
        static const int vec = getenv("AF3_ATOM_VEC") ? atoi(getenv("AF3_ATOM_VEC")) : 2;
        auto kH2 = packedOn ? (vec == 2 ? atomAttentionMMA1WH2<32, 128, true, true, true> : vec ? atomAttentionMMA1WH2<32, 128, true, true> : atomAttentionMMA1WH2<32, 128, true>)
                            : atomAttentionMMA1WH2<32, 128, false>;
        // (fable + gemini) The warpgroup form, --approx 2, diffusion (several samples):
        //   - one-wave (samples x subsets x 2 <= 4 an SM, i.e. 200 tokens): f32 4/SM ORD1 (dim3(NS, subs, 2)).
        //   - multi-wave (400..1400 tokens, guarded on !PV_HACC_OFF && !PV_HACC_HOLD): f16 5/SM native 3D ORD0
        //     (dim3(2, NS, subs), heads fastest, descending ss: SXM R0 S5 T200 -1.3..-8.3 ms 8a2, -2.7..-5.7 ms 16a2, 12/12).
        // AF3_ATOM_WG: 0 = off, 1 = default (f32 ORD1 at one-wave, f16 ORD0 at multi-wave),
        //   2 = f32 ORD1 everywhere, 3 = f16 ORD1 everywhere, 6 = f32 ORD0 everywhere, 7 = f16 ORD0 everywhere.
        static const int attWg = getenv("AF3_ATOM_WG") ? atoi(getenv("AF3_ATOM_WG")) : 1;
        static const int wgSms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
        const bool oneWave = (long)NS * subs * 2 <= 4L * wgSms;
        const bool haccOk = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        const bool wgWantF16 = (attWg == 3 || attWg == 7 || (attWg == 1 && !oneWave));
        const bool wgUseOrd0 = (attWg == 6 || attWg == 7 || (attWg == 1 && !oneWave));
        const bool gotOut8 = fusedQkv && affn90::FUSEQ.lastOut8;
        atomwg::Plan wgPlan = (wantWgE8 || wantWgE8_16) ? wgPlanPre : atomwg::Plan{ false, 0, 0, 0, 0 };
        if (!wgPlan.ok && attWg > 0 && lfmath::allowApprox2() && pdl && fusedQkv && packedOn && heads == 4 && !part && qBias && NS > 1 &&
            (!wgWantF16 || haccOk))
          wgPlan = atomwg::plan(sh.subsets, sh.keys, sh.queries, q1);
        if (gotOut8 && !wgPlan.ok) { fprintf(stderr, "atom E8 out8 without wgPlan\n"); lfExit(1); }
        if (gotOut8 && wgPlan.ok) {
          lfmath::ATOM_E8_USED = true;
          atomwg::ParamsE8 wp8{};
          wp8.mKv8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<uint8_t*>(kvAtomAll),
                                {256, (uint64_t)wgPlan.rows, (uint64_t)NS},
                                {256, (uint64_t)q1 * 256}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
          wp8.qg8 = reinterpret_cast<const uint8_t*>(qg);
          wp8.plH = plH; wp8.out = (half*)gathered;
          wp8.subsets = subs; wp8.kBase = wgPlan.kBase; wp8.kLo = wgPlan.kLo; wp8.kHi = wgPlan.kHi;
          wp8.outScale = outScale;
          static const bool wgPfEnv = !(getenv("AF3_ATOM_WG_PF") && !atoi(getenv("AF3_ATOM_WG_PF")));
          wp8.pfGate = wgPfEnv ? 1 : 0;
          fl90::PV_HACC_USED = true;
          if (!fp8TriHopper()) {
            if (wgUseOrd0)
              pdlLaunch(atomwg::atomAttentionWg90E8Dec16K<6, true>,
                        dim3(2u, (unsigned)NS, (unsigned)subs), dim3(128), (size_t)(32768 + 64), wp8);
            else
              pdlLaunch(atomwg::atomAttentionWg90E8Dec16K<6, false>,
                        dim3((unsigned)NS, (unsigned)subs, 2u), dim3(128), (size_t)(32768 + 64), wp8);
          } else if (wgUseOrd0)
            pdlLaunch(atomwg::atomAttentionWg90E8K<6, true>,
                      dim3(2u, (unsigned)NS, (unsigned)subs), dim3(128), (size_t)(24576 + 64), wp8);
          else
            pdlLaunch(atomwg::atomAttentionWg90E8K<6, false>,
                      dim3((unsigned)NS, (unsigned)subs, 2u), dim3(128), (size_t)(24576 + 64), wp8);
        } else if (wgPlan.ok) {
          atomwg::Params wp{};
          wp.mKv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, kvAtomAll, {256, (uint64_t)wgPlan.rows, (uint64_t)NS},
                              {512, (uint64_t)q1 * 512}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          wp.qg = (const half*)qg; wp.qBias = qBias; wp.plH = plH; wp.out = (half*)gathered;
          wp.subsets = subs; wp.kBase = wgPlan.kBase; wp.kLo = wgPlan.kLo; wp.kHi = wgPlan.kHi;
          wp.scale = 1.f / sqrtf((float)D); wp.outScale = outScale;
          static const bool wgPfEnv = !(getenv("AF3_ATOM_WG_PF") && !atoi(getenv("AF3_ATOM_WG_PF")));
          wp.pfGate = wgPfEnv ? 1 : 0;
          static const bool wgPvhEnv = !(getenv("AF3_ATOM_WG_PVH") && !atoi(getenv("AF3_ATOM_WG_PVH")));
          const bool wgUsePvh = wgWantF16 && wgPvhEnv && haccOk;
          if (wgUsePvh) fl90::PV_HACC_USED = true;
          if (wgUseOrd0)
            pdlLaunch(wgUsePvh ? atomwg::atomAttentionWg90K<true, 6, true, true>
                               : (wgWantF16 ? atomwg::atomAttentionWg90K<true, 5, true, false> : atomwg::atomAttentionWg90K<false, 4, true, false>),
                      dim3(2u, (unsigned)NS, (unsigned)subs), dim3(128), (size_t)(32768 + 64), wp);
          else
            pdlLaunch(wgUsePvh ? atomwg::atomAttentionWg90K<true, 6, false, true>
                               : (wgWantF16 ? atomwg::atomAttentionWg90K<true, 5, false, false> : atomwg::atomAttentionWg90K<false, 4, false, false>),
                      dim3((unsigned)NS, (unsigned)subs, 2u), dim3(128), (size_t)(32768 + 64), wp);
        } else
        if (pdl && fusedQkv) pdlLaunch(kH2, gridH2, dim3(64), (size_t)0,
          (const half*)qg, qBias, (const half*)kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
          plH, gathered, sh.queries, heads, 1.f / sqrtf((float)D), subs, outScale, packedIds);
        else kH2<<<gridH2, 64, 0, STREAM>>>(
          qg, qBias, kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
          plH, gathered, sh.queries, heads, 1.f / sqrtf((float)D), subs, outScale, packedIds);
      } else {
        auto k = att1w ? (attSwz ? atomAttentionMMA1W<32, 128, true> : atomAttentionMMA1W<32, 128, false>)
                       : atomAttentionMMA<32, 128>;
        if (pdl && fusedQkv) pdlLaunch(k, grid, dim3(64), (size_t)0,
          (const half*)qg, qBias, (const half*)kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
          qMask, kMask, pairLogits, gathered, sh.queries, heads, st.keyMasked, 1.f / sqrtf((float)D), subs, outScale);
        else k<<<grid, 64, 0, STREAM>>>(
          qg, qBias, kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
          qMask, kMask, pairLogits, gathered, sh.queries, heads, st.keyMasked, 1.f / sqrtf((float)D), subs, outScale);
      }
    }
    else
      atomAttentionFusedK<T><<<grid, warps * 32, smem, STREAM>>>(
        qg, qBias, kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
        qMask, kMask, pairLogits, gathered, sh.queries, sh.keys, heads, D, st.keyMasked, subs, outScale);
  } else {
    atomAttentionFusedK<T><<<grid, warps * 32, smem, STREAM>>>(
      qg, qBias, kvAtomAll, st.queriesToKeys.idx + k0, st.queriesToKeys.mask + k0, q1,
      qMask, kMask, pairLogits, gathered, sh.queries, sh.keys, heads, D, st.keyMasked, subs, outScale);
  }
  T* attention = gathered;
  int I = C * 2;
  bool up; std::string w1 = upGatedTransition1(B, C, I, up);
  // (a Hopper card: optional Transition2 + gated add + adaptive LayerNorm + widening + SwiGLU + narrowing
  //  + optional in-place !deferAdd epilogue in ONE kernel; AF3_AFFN90=0 for the separate kernels)
  bool fusedFfn = false;
  if constexpr (std::is_same_v<T, half>) {
    static const bool upOn = !(getenv("AF3_AFFN90_UP") && !atoi(getenv("AF3_AFFN90_UP")));
    static const bool foldOn = !(getenv("AF3_ATOM_FOLD") && !atoi(getenv("AF3_ATOM_FOLD")));
    if (!st.noResidual && (!up || upOn) && !part && Wd == 128 && affn90::useLn(C, I, R)) {
      const bool doFold = deferAdd && foldOn && didFold != nullptr && !up;
      half* a16 = (!deferAdd && act16Out) ? act16Out : nullptr;
      const bool ok16 = lfmath::allowApprox() && !fl90::PV_HACC_OFF && !ADA_RAW && hasTr2 && !up && !(deferAdd && !doFold);
      const __nv_bfloat16* ffnActIn16 = didStAct16 ? actStateOut : actStateIn;
      affn90::FUSEQ.nextOut8 = false;
      if (affn90::FUSEQ.armed && (wantWgE8 || wantWgE8_16)) {
        auto& qbm = atomQBiasByWq();
        auto it = qbm.find(affn90::FUSEQ.a.wq);
        if (it != qbm.end() && it->second != nullptr) {
          affn90::FUSEQ.nextOut8 = true;
          affn90::FUSEQ.nextQBias = it->second;
          affn90::FUSEQ.nextOvf = fl90::pvOvfPtr();
          affn90::FUSEQ.nextQScale = (1.f / sqrtf((float)D)) * 1.4426950408889634f;
        }
      }
      affn90::runLn(act, gathered, zg, ffwScale, ffwShift, (deferAdd && !doFold) ? projected : nullptr,
                    hasTr2 ? Wh(B + ".Transition2") : nullptr, Wh(w1), Wh(B + ".ffwTransition2"),
                    tg, doFold ? foldMask : postMask, (int)R, (int)q1, I, ADA_RAW ? 0.1f : 1e-5f, up, doFold, a16,
                    ok16 ? bc.ffwScSh16 : nullptr, ok16 ? bc.zg16 : nullptr, ok16 ? bc.tg16 : nullptr,
                    ok16 ? ffnActIn16 : nullptr, ok16 ? actStateOut : nullptr, ok16 ? didActStateOut : nullptr,
                    ok16 && skipAct32, didSkipAct32);
      if (doFold) *didFold = true;
      if (a16 && didAct16Out) *didAct16Out = true;
      fusedFfn = true;
    }
  }
  if (!fusedFfn) {
    if (hasTr2) {
      attention = scratch<T>("ab.attention", qRows * C) + r0 * C;
      linear<T, T>(gathered, attention, R, Wd, C, B + ".Transition2");
    }
    if (!st.noResidual) {
      if (ADA_RAW) gatedAddAdaLnRowsK<T, true, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, attention, zg, ffwScale, ffwShift,
                                                                            tn, R, C, q1);
      else gatedAddAdaLnRowsK<T, false, T><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act, attention, zg, ffwScale, ffwShift,
                                                                            tn, R, C, q1);
    }
    T* wide = scratch<T>("ab.wide", qRows * (up ? 3 : 2) * I) + r0 * (up ? 3 : 2) * I;
    T* gated = scratch<T>("ab.gated", qRows * I) + r0 * I;
    linear<T, T>(tn, wide, R, C, up ? 3 * I : 2 * I, w1);
    swiglu<T>(wide, gated, R, I, up);
    linear<T, T>(gated, projected, R, I, C, B + ".ffwTransition2");
  }
  if (!deferAdd && !fusedFfn) {
    if (st.noResidual) addSigmoidGated<T>(act, attention, zg, R * C, q1 * C, postMask, C, projected, tg);
    else addSigmoidGated<T>(act, projected, tg, R * C, q1 * C, postMask, C);
  }
}
inline LF_TLS bool ATOM_HALF = false;        // the atom blocks' GEMMs in f16 (set by --fast)
inline void crossAttentionBlock(float* act, const AtomStep& st, const AtomBlockCache& bc, const AtomShape& sh,
                                int C, int heads, int D, const std::string& B, const float* prevGate = nullptr,
                                const float* prevMask = nullptr, bool deferAdd = false, const float* postMask = nullptr,
                                const float* prevAttGate = nullptr, bool preNormed = false,
                                const float* foldMask = nullptr, bool* didFold = nullptr,
                                half* act16Out = nullptr, bool* didAct16Out = nullptr,
                                const __nv_bfloat16* actStateIn = nullptr, __nv_bfloat16* actStateOut = nullptr,
                                bool* didActStateOut = nullptr, bool skipAct32 = false, bool* didSkipAct32 = nullptr) {
  if (ATOM_HALF) crossAttentionBlockT<half>(act, st, bc, sh, C, heads, D, B, prevGate, prevMask, deferAdd, postMask, prevAttGate, preNormed, foldMask, didFold, act16Out, didAct16Out, actStateIn, actStateOut, didActStateOut, skipAct32, didSkipAct32);
  else crossAttentionBlockT<float>(act, st, bc, sh, C, heads, D, B, prevGate, prevMask, deferAdd, postMask, prevAttGate, preNormed, foldMask, didFold);
}

// pair[q][k] = row[q] + col[k] + valid * (offsets W + dist / (1 + |d|^2) + Wvalid)
//              (+ the trunk pair, gathered per token pair)
// the trunk pair's projection the encoder adds, by token row: whole on one GPU (world 1); with several, each rank's rows in
// its own buffer, read straight from the rank holding them (the atom windows reach a band of token pairs, not all N^2 -
// gathering the whole of it was 6.6 GB a rank at 10,127 tokens on 8, the fold's largest buffer past the trunk)
struct TokenPairRows {
  const float* p[16] = {}; int lo[16] = {}; int world = 0;
  __device__ __forceinline__ const float* at(int i, int j, int tokens, int Cp) const {
    int r = 0; while (r + 1 < world && i >= lo[r + 1]) ++r;
    return p[r] + ((size_t)(i - lo[r]) * tokens + j) * Cp;
  }
};
inline TokenPairRows wholeTokenPair(const float* tp) { TokenPairRows t; t.p[0] = tp; t.world = tp ? 1 : 0; return t; }
__global__ void atomPairK(const float* __restrict__ row, const float* __restrict__ col,
                          const float* __restrict__ qPos, const float* __restrict__ kPos,
                          const float* __restrict__ qUid, const float* __restrict__ kUid, const float* __restrict__ kMask,
                          const float* __restrict__ Woff, const float* __restrict__ Wdist, const float* __restrict__ Wvalid,
                          TokenPairRows trunkPair, const int* __restrict__ tqIdx, const float* __restrict__ tqMask,
                          const int* __restrict__ tkIdx, const float* __restrict__ tkMask,
                          float* __restrict__ pair, int subsets, int queries, int keys, int Cp, int tokens, bool maskPadded) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((Cp & 3) == 0) {
    size_t cp4 = (size_t)(Cp >> 2), total4 = (size_t)subsets * queries * keys * cp4;
    if (t >= total4) return;
    int c = (int)(t % cp4) << 2; size_t rest = t / cp4; int key = (int)(rest % keys); size_t qi = rest / keys;
    int s = (int)(qi / queries);
    size_t ki = (size_t)s * keys + key;
    float4 rw = *(const float4*)(row + qi * Cp + c), cl = *(const float4*)(col + ki * Cp + c);
    float4 v = make_float4(rw.x + cl.x, rw.y + cl.y, rw.z + cl.z, rw.w + cl.w);
    bool valid = qUid[qi] == kUid[ki] && (!maskPadded || kMask[ki] != 0);
    if (valid) {
      float d0 = qPos[qi * 3] - kPos[ki * 3], d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1], d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
      float sq = d0 * d0 + d1 * d1 + d2 * d2, denom = 1.f + sq;
      float4 wo0 = *(const float4*)(Woff + c), wo1 = *(const float4*)(Woff + Cp + c), wo2 = *(const float4*)(Woff + 2 * Cp + c);
      float4 wd = *(const float4*)(Wdist + c), wv = *(const float4*)(Wvalid + c);
      v.x += ((d0 * wo0.x + d1 * wo1.x + d2 * wo2.x) + wd.x / denom) + wv.x;
      v.y += ((d0 * wo0.y + d1 * wo1.y + d2 * wo2.y) + wd.y / denom) + wv.y;
      v.z += ((d0 * wo0.z + d1 * wo1.z + d2 * wo2.z) + wd.z / denom) + wv.z;
      v.w += ((d0 * wo0.w + d1 * wo1.w + d2 * wo2.w) + wd.w / denom) + wv.w;
    }
    if (trunkPair.world && tqMask[qi] != 0 && tkMask[ki] != 0) {
      float4 tp = *(const float4*)(trunkPair.at(tqIdx[qi], tkIdx[ki], tokens, Cp) + c);
      v.x += tp.x; v.y += tp.y; v.z += tp.z; v.w += tp.w;
    }
    *(float4*)(pair + (t << 2)) = v;
    return;
  }
  size_t total = (size_t)subsets * queries * keys * Cp;
  if (t >= total) return;
  int c = (int)(t % Cp); size_t rest = t / Cp; int key = (int)(rest % keys); size_t qi = rest / keys;
  int s = (int)(qi / queries);
  size_t ki = (size_t)s * keys + key;
  float v = row[qi * Cp + c] + col[ki * Cp + c];
  bool valid = qUid[qi] == kUid[ki] && (!maskPadded || kMask[ki] != 0);
  float d0 = qPos[qi * 3] - kPos[ki * 3], d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1], d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
  float sq = d0 * d0 + d1 * d1 + d2 * d2;
  float off = d0 * Woff[c] + d1 * Woff[Cp + c] + d2 * Woff[2 * Cp + c];
  if (valid) v += (off + Wdist[c] / (1.f + sq)) + Wvalid[c];
  if (trunkPair.world && tqMask[qi] != 0 && tkMask[ki] != 0) v += trunkPair.at(tqIdx[qi], tkIdx[ki], tokens, Cp)[c];
  pair[t] = v;
}
// chai-1's atom-pair term in place of AF3's offset/distance/valid one (af3-any-model atom_cross_attention.py):
// feat = [one_hot(#(|d|^2 > e^2 for e in 0,1,2,3,4,5,6,8,12,16), or 11 where the two atoms share no reference
// space; 12) | 1 / (1 + |d|^2) | valid], through a BIASED linear (14 -> Cp) - the bias on every pair
__global__ void chaiAtomPairK(const float* row, const float* col, const float* qPos, const float* kPos,
                              const float* qUid, const float* kUid, const float* Wf, const float* bf, const float* trunkPair,
                              const int* tqIdx, const float* tqMask, const int* tkIdx, const float* tkMask,
                              float* pair, int subsets, int queries, int keys, int Cp, int tokens) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((Cp & 3) == 0) {
    size_t cp4 = (size_t)(Cp >> 2), total4 = (size_t)subsets * queries * keys * cp4;
    if (t >= total4) return;
    int c = (int)(t % cp4) << 2; size_t rest = t / cp4; int key = (int)(rest % keys); size_t qi = rest / keys;
    int s = (int)(qi / queries);
    size_t ki = (size_t)s * keys + key;
    float4 rw = *(const float4*)(row + qi * Cp + c), cl = *(const float4*)(col + ki * Cp + c);
    float4 v = make_float4(rw.x + cl.x, rw.y + cl.y, rw.z + cl.z, rw.w + cl.w);
    if (trunkPair && tqMask[qi] != 0 && tkMask[ki] != 0) {
      float4 tp = *(const float4*)(trunkPair + ((size_t)tqIdx[qi] * tokens + tkIdx[ki]) * Cp + c);
      v.x += tp.x; v.y += tp.y; v.z += tp.z; v.w += tp.w;
    }
    bool valid = qUid[qi] == kUid[ki];
    float d0 = qPos[qi * 3] - kPos[ki * 3], d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1], d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
    float sq = d0 * d0 + d1 * d1 + d2 * d2, denom = 1.f + sq;
    const float edges[10] = { 0.f, 1.f, 4.f, 9.f, 16.f, 25.f, 36.f, 64.f, 144.f, 256.f };
    int idx = 0;
    for (int e = 0; e < 10; ++e) idx += sq > edges[e];
    if (!valid) idx = 11;
    float4 b4 = *(const float4*)(bf + c), wi = *(const float4*)(Wf + (size_t)idx * Cp + c), w12 = *(const float4*)(Wf + (size_t)12 * Cp + c);
    float4 w13 = valid ? *(const float4*)(Wf + (size_t)13 * Cp + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    v.x += b4.x + wi.x + w12.x / denom + w13.x;
    v.y += b4.y + wi.y + w12.y / denom + w13.y;
    v.z += b4.z + wi.z + w12.z / denom + w13.z;
    v.w += b4.w + wi.w + w12.w / denom + w13.w;
    *(float4*)(pair + (t << 2)) = v;
    return;
  }
  size_t total = (size_t)subsets * queries * keys * Cp;
  if (t >= total) return;
  int c = (int)(t % Cp); size_t rest = t / Cp; int key = (int)(rest % keys); size_t qi = rest / keys;
  int s = (int)(qi / queries);
  size_t ki = (size_t)s * keys + key;
  float v = row[qi * Cp + c] + col[ki * Cp + c];
  if (trunkPair && tqMask[qi] != 0 && tkMask[ki] != 0)
    v += trunkPair[((size_t)tqIdx[qi] * tokens + tkIdx[ki]) * Cp + c];
  bool valid = qUid[qi] == kUid[ki];
  float d0 = qPos[qi * 3] - kPos[ki * 3], d1 = qPos[qi * 3 + 1] - kPos[ki * 3 + 1], d2 = qPos[qi * 3 + 2] - kPos[ki * 3 + 2];
  float sq = d0 * d0 + d1 * d1 + d2 * d2;
  const float edges[10] = { 0.f, 1.f, 4.f, 9.f, 16.f, 25.f, 36.f, 64.f, 144.f, 256.f };
  int idx = 0;
  for (int e = 0; e < 10; ++e) idx += sq > edges[e];
  if (!valid) idx = 11;
  v += bf[c] + Wf[(size_t)idx * Cp + c] + Wf[(size_t)12 * Cp + c] / (1.f + sq) + (valid ? Wf[(size_t)13 * Cp + c] : 0.f);
  pair[t] = v;
}
// chai-1's atom attention mask: both atoms real AND in one reference space (one residue, or one ligand) -
// chai-lab's block_atom_pair_mask, which get_blocked_atom_pair_dists ANDs with the same-ref-space mask IN PLACE
// before the attention reads it. "Same token" agrees wherever a token is a residue (6MRR, nucleic acids) and
// blinds every atom of a ligand or an atomised residue to the rest of its molecule: glycerol's bonds 0.29 A rms.
__global__ void sameRefSpaceMaskK(float* pl, const float* qUid, const float* tqMask, const float* kUid, const float* tkMask,
                                  int subsets, int heads, int queries, int keys) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)subsets * heads * queries * keys) return;
  int key = (int)(t % keys); size_t rest = t / keys; int q = (int)(rest % queries); rest /= queries;
  int s = (int)(rest / heads);
  size_t qi = (size_t)s * queries + q, ki = (size_t)s * keys + key;
  if (!(tqMask[qi] != 0 && tkMask[ki] != 0 && qUid[qi] == kUid[ki])) pl[t] = -1e9f;
}
// flat [(s,q,k)][blocks*heads] -> per block [s][h][q][k]
__global__ void atomLogitsLayoutK(const float* __restrict__ flat, float* __restrict__ out, int block, int nblocks, int subsets,
                                  int heads, int queries, int keys) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)subsets * heads * queries * keys;
  if (t >= total) return;
  int key, q, h, s;
  if (keys == 128 && queries == 32 && heads == 4) {
    key = (int)(t & 127);
    q = (int)((t >> 7) & 31);
    h = (int)((t >> 12) & 3);
    s = (int)(t >> 14);
  } else if (total <= UINT32_MAX) {
    unsigned u = (unsigned)t, uk = (unsigned)keys, uq = (unsigned)queries, uh = (unsigned)heads;
    unsigned r = u / uk; key = (int)(u - r * uk);
    unsigned rq = r / uq; q = (int)(r - rq * uq);
    s = (int)(rq / uh); h = (int)(rq - (unsigned)s * uh);
  } else {
    key = (int)(t % keys); size_t rest = t / keys; q = (int)(rest % queries); rest /= queries;
    h = (int)(rest % heads); s = (int)(rest / heads);
  }
  out[t] = __ldg(flat + (((size_t)s * queries + q) * keys + key) * nblocks * heads + block * heads + h);
}
// per token: mean over its real atoms of relu(projected)
// (over `rows` token rows of every sample, the mask read per sample's token: row % tokens)
// aggregateK over convert(q2t, ...)'s output, without materialising it: the same sum in the same
// order (a query the gather masks reads as 0, which the ReLU keeps 0)
// act[q] = qStart[q] + qMask[q] * ((positions gathered to q) Wp + (chiralGrads gathered to q) Wc), Wp/Wc (3, C)
// Sample-swizzled 2D PDL fast path for AF3 encoderStart (C=128, !RAW, xq/xk pre-norm, !chained, !chiral):
// grid=(NS, (q1+7)/8) puts all NS samples of the same 8 atoms on adjacent CTAs for 5x L2 sharing of qStart/s1/h1/s2/h2/Wp,
// preloads all step-invariant inputs before PDL_WAIT(), fires PDL_TRIGGER() for downstream atomQkv90LnTK TMA weight loads,
// and uses 1-pass LayerNorm with zero integer division/modulo.
template <class TO>
__global__ void __launch_bounds__(256, 4)
encoderStart2DK(const float* __restrict__ qStart, const float* __restrict__ pos,
                const int* __restrict__ idx, const float* __restrict__ gmask, const float* __restrict__ Wp,
                const float* __restrict__ qMask, float* __restrict__ act, size_t q1, size_t atoms,
                const float* __restrict__ s1, const float* __restrict__ h1,
                const float* __restrict__ s2, const float* __restrict__ h2,
                TO* __restrict__ xq, TO* __restrict__ xk) {
  const size_t k = (size_t)blockIdx.x;
  const size_t gq = (size_t)blockIdx.y * 8 + (size_t)(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, c = lane << 2;
  const bool ok = gq < q1;
  float gm = 0.f, qm = 0.f;
  int atomIdx = 0;
  float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
  float4 qs = wp0, a = wp0, b = wp0, c2 = wp0, d = wp0;
  if (ok) {
    gm = __ldg(gmask + gq);
    if (gm != 0.f) {
      atomIdx = __ldg(idx + gq);
      wp0 = __ldg(reinterpret_cast<const float4*>(Wp + c));
      wp1 = __ldg(reinterpret_cast<const float4*>(Wp + 128 + c));
      wp2 = __ldg(reinterpret_cast<const float4*>(Wp + 256 + c));
    }
    const size_t kb = gq * 128 + c;
    qs = __ldg(reinterpret_cast<const float4*>(qStart + kb));
    qm = __ldg(qMask + gq);
    a  = __ldg(reinterpret_cast<const float4*>(s1 + kb));
    b  = __ldg(reinterpret_cast<const float4*>(h1 + kb));
    c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb));
    d  = __ldg(reinterpret_cast<const float4*>(h2 + kb));
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (!ok) return;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (gm != 0.f) {
    const float* p = pos + ((size_t)atomIdx + k * atoms) * 3;
    const float p0 = __ldg(p), p1 = __ldg(p + 1), p2 = __ldg(p + 2);
    v.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
    v.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
    v.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
    v.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
  }
  const float4 act4 = make_float4(fmaf(v.x, qm, qs.x), fmaf(v.y, qm, qs.y), fmaf(v.z, qm, qs.z), fmaf(v.w, qm, qs.w));
  const size_t outOff = (k * q1 + gq) * 128 + c;
  *reinterpret_cast<float4*>(act + outOff) = act4;
  float sum = (act4.x + act4.y) + (act4.z + act4.w);
  float ss  = fmaf(act4.x, act4.x, fmaf(act4.y, act4.y, fmaf(act4.z, act4.z, act4.w * act4.w)));
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, o);
    ss  += __shfl_xor_sync(0xffffffffu, ss,  o);
  }
  const float mean = sum * (1.f / 128.f);
  const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + 1e-5f);
  const float mi = -mean * inv;
  const float n0 = fmaf(act4.x, inv, mi), n1 = fmaf(act4.y, inv, mi), n2 = fmaf(act4.z, inv, mi), n3 = fmaf(act4.w, inv, mi);
  store4(xq + outOff, fmaf(a.x, n0, b.x),  fmaf(a.y, n1, b.y),  fmaf(a.z, n2, b.z),  fmaf(a.w, n3, b.w));
  store4(xk + outOff, fmaf(c2.x, n0, d.x), fmaf(c2.y, n1, d.y), fmaf(c2.z, n2, d.z), fmaf(c2.w, n3, d.w));
}

template <class TO = float, bool RAW = false>
__global__ void encoderStartK(const float* __restrict__ qStart, const float* __restrict__ pos,
              const int* __restrict__ idx, const float* __restrict__ gmask, const float* __restrict__ Wp,
              const float* __restrict__ qMask, float* __restrict__ act, size_t rows, int C, size_t q1, size_t atoms,
              const float* __restrict__ chiralGrads = nullptr, const float* __restrict__ Wc = nullptr,
              const float* __restrict__ s1 = nullptr, const float* __restrict__ h1 = nullptr,
              const float* __restrict__ s2 = nullptr, const float* __restrict__ h2 = nullptr,
              TO* __restrict__ xq = nullptr, TO* __restrict__ xk = nullptr, bool chained = false,
              const float* __restrict__ s3 = nullptr, const float* __restrict__ h3 = nullptr, TO* __restrict__ tn = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= rows * c4) return;
    size_t q; int c;
    if (C == 128) { q = t >> 5; c = (int)(t & 31) << 2; }
    else if (rows * c4 < (1ull << 32)) {
      unsigned u = (unsigned)t, cu = (unsigned)c4, qu = u / cu;
      q = qu; c = (int)((u - qu * cu) << 2);
    } else { q = t / c4; c = (int)(t % c4) << 2; }
    size_t gq = rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
    size_t k = rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (__ldg(gmask + gq) != 0) {
      size_t ai = ((size_t)__ldg(idx + gq) + k * atoms) * 3;
      const float* p = pos + ai;
      float p0 = __ldg(p), p1 = __ldg(p + 1), p2 = __ldg(p + 2);
      float4 wp0 = __ldg(reinterpret_cast<const float4*>(Wp + c)), wp1 = __ldg(reinterpret_cast<const float4*>(Wp + C + c)), wp2 = __ldg(reinterpret_cast<const float4*>(Wp + 2 * C + c));
      v.x = p0 * wp0.x + p1 * wp1.x + p2 * wp2.x;
      v.y = p0 * wp0.y + p1 * wp1.y + p2 * wp2.y;
      v.z = p0 * wp0.z + p1 * wp1.z + p2 * wp2.z;
      v.w = p0 * wp0.w + p1 * wp1.w + p2 * wp2.w;
      if (chiralGrads) {
        const float* g = chiralGrads + ai;
        float g0 = __ldg(g), g1 = __ldg(g + 1), g2 = __ldg(g + 2);
        float4 wc0 = __ldg(reinterpret_cast<const float4*>(Wc + c)), wc1 = __ldg(reinterpret_cast<const float4*>(Wc + C + c)), wc2 = __ldg(reinterpret_cast<const float4*>(Wc + 2 * C + c));
        v.x += (g0 * wc0.x + g1 * wc1.x) + g2 * wc2.x;
        v.y += (g0 * wc0.y + g1 * wc1.y) + g2 * wc2.y;
        v.z += (g0 * wc0.z + g1 * wc1.z) + g2 * wc2.z;
        v.w += (g0 * wc0.w + g1 * wc1.w) + g2 * wc2.w;
      }
    }
    float4 qs = __ldg(reinterpret_cast<const float4*>(qStart + gq * C + c));
    float qm = __ldg(qMask + gq);
    float4 act4 = make_float4(qs.x + v.x * qm, qs.y + v.y * qm, qs.z + v.z * qm, qs.w + v.w * qm);
    *(float4*)(act + (t << 2)) = act4;
    if (C == 128 && xq) {
      size_t kb = gq * 128 + c;
      float4 a = __ldg(reinterpret_cast<const float4*>(s1 + kb)), b = __ldg(reinterpret_cast<const float4*>(h1 + kb));
      float4 c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb)), d = __ldg(reinterpret_cast<const float4*>(h2 + kb));
      float sum = act4.x + act4.y + act4.z + act4.w;
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      float mean = sum * (1.f / 128.f), qv = (act4.x - mean) * (act4.x - mean) + (act4.y - mean) * (act4.y - mean) + (act4.z - mean) * (act4.z - mean) + (act4.w - mean) * (act4.w - mean);
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      float inv = rsqrtf(qv * (1.f / 128.f) + ADA_EPS);
      float n0 = (act4.x - mean) * inv, n1 = (act4.y - mean) * inv, n2 = (act4.z - mean) * inv, n3 = (act4.w - mean) * inv;
      float q0 = a.x * n0 + b.x, q1v = a.y * n1 + b.y, q2 = a.z * n2 + b.z, q3 = a.w * n3 + b.w;
      store4(xq + (t << 2), q0, q1v, q2, q3);
      if (chained) {
        float sq = q0 + q1v + q2 + q3;
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        float mean2 = sq * (1.f / 128.f), v2 = (q0 - mean2) * (q0 - mean2) + (q1v - mean2) * (q1v - mean2) + (q2 - mean2) * (q2 - mean2) + (q3 - mean2) * (q3 - mean2);
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        float inv2 = rsqrtf(v2 * (1.f / 128.f) + ADA_EPS);
        store4(xk + (t << 2), c2.x * ((q0 - mean2) * inv2) + d.x, c2.y * ((q1v - mean2) * inv2) + d.y,
               c2.z * ((q2 - mean2) * inv2) + d.z, c2.w * ((q3 - mean2) * inv2) + d.w);
      } else {
        store4(xk + (t << 2), c2.x * n0 + d.x, c2.y * n1 + d.y, c2.z * n2 + d.z, c2.w * n3 + d.w);
      }
      if (tn) {
        float4 e3 = __ldg(reinterpret_cast<const float4*>(s3 + kb)), f3 = __ldg(reinterpret_cast<const float4*>(h3 + kb));
        store4(tn + (t << 2), e3.x * n0 + f3.x, e3.y * n1 + f3.y, e3.z * n2 + f3.z, e3.w * n3 + f3.w);
      }
    }
    return;
  }
  if (t >= rows * C) return;
  size_t q; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C, qu = u / cu;
    q = qu; c = (int)(u - qu * cu);
  } else { q = t / C; c = (int)(t % C); }
  size_t gq = rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
  size_t k = rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
  float v = 0.f;
  if (__ldg(gmask + gq) != 0) {
    size_t ai = ((size_t)__ldg(idx + gq) + k * atoms) * 3;
    const float* p = pos + ai;
    v = __ldg(p) * __ldg(Wp + c) + __ldg(p + 1) * __ldg(Wp + C + c) + __ldg(p + 2) * __ldg(Wp + 2 * C + c);
    if (chiralGrads) {
      const float* g = chiralGrads + ai;
      v += (__ldg(g) * __ldg(Wc + c) + __ldg(g + 1) * __ldg(Wc + C + c)) + __ldg(g + 2) * __ldg(Wc + 2 * C + c);
    }
  }
  act[t] = __ldg(qStart + gq * C + c) + v * __ldg(qMask + gq);
}
// (opus-55-opt-h100) the aggregation's projection in f16: the atoms' activations halved, the GEMM on f16 tensor cores (it was
// TF32 at 41 us a step), the projected tensor half the bytes, gathered with its ReLU and mean here. AF3_AGGR16=0: f32
__global__ void halveRowsK(const float* __restrict__ x, half* __restrict__ y, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(x)[t];
  const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
  uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&a); o.y = *reinterpret_cast<const uint32_t*>(&b);
  reinterpret_cast<uint2*>(y)[t] = o;
}
// Warp-0 active-atom SMEM pack + 96-thread uint4 (8-half) gather: skips ~16/24 empty padding atoms per token.
// Preloads step-invariant active atom index table and snProj before PDL_WAIT().
// #515 (claude 12-20): ENC_ACT16_ARM - the diffusion step's aggregation also writes the token transformer's bf16 copy of act
// (dt.act16, the same RN rounding as f32ToBf16K), so the transformer skips its f32ToBf16K launch. ENC_ACT16 = where it wrote.
inline LF_TLS bool ENC_ACT16_ARM = false;
inline LF_TLS bool ENC_ACT16_F16_ARM = false;
inline LF_TLS bool ENC_ACT16_IS_F16 = false;
inline LF_TLS __nv_bfloat16* ENC_ACT16 = nullptr;
inline LF_TLS size_t ENC_ACT16_N = 0;
// #516 (claude 12-20, ChatGPT's idea): ENC_AGG_LN - set by the diffusion step when the token transformer's block-0 adaptive LN
// (gatedAddAdaLnVecK, y = null) can run inside the aggregation; returns true when it launched the fused form instead
// #545a1 (fable 12-21): ENC_AGG_PROJ - set by the diffusion step: projectAtomFeaturesForAggr as PDL wgmma tiles; returns true
// when it launched them in place of the cuBLAS GEMM
inline LF_TLS bool (*ENC_AGG_PROJ)(const half* x, half* out, size_t rows, int K, int N, const std::string& w) = nullptr;
inline LF_TLS bool (*ENC_AGG_LN)(dim3 grid, dim3 block, const half* projected, const int* idx, const float* gmask,
                                 const float* atomMask, float* out, int tokens, int dense, int Cp, size_t q1,
                                 const float* snProj, __nv_bfloat16* out16) = nullptr;
template <bool ACT_F16 = false>
__global__ void aggregateGatherHK8(const half* __restrict__ projected, const int* __restrict__ idx,
                  const float* __restrict__ gmask, const float* __restrict__ atomMask,
                  float* __restrict__ out, int tokens, int dense, int Cp, size_t q1, const float* __restrict__ snProj,
                  __nv_bfloat16* __restrict__ out16) {
  __shared__ int sIdx[32];
  __shared__ int sN;
  __shared__ float sCnt;
  const unsigned tok = blockIdx.x, k = blockIdx.y, token = k * (unsigned)tokens + tok;
  const unsigned c8 = threadIdx.x, cp8 = (unsigned)(Cp >> 3);
  const size_t g0 = (size_t)tok * dense;
  if (c8 < 32u) {
    const bool inD = (int)c8 < dense;
    const float m = inD ? __ldg(atomMask + g0 + c8) : 0.f;
    const bool act = inD && (m != 0.f) && (__ldg(gmask + g0 + c8) != 0.f);
    const unsigned bm = __ballot_sync(0xffffffffu, act);
    float cnt = m;
    for (int o = 16; o; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
    if (act) sIdx[__popc(bm & ((1u << c8) - 1u))] = __ldg(idx + g0 + c8);
    if (c8 == 0u) { sN = __popc(bm); sCnt = cnt; }
  }
  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
  if (snProj) {
    const float4* sp = reinterpret_cast<const float4*>(snProj) + (size_t)tok * (cp8 << 1) + (c8 << 1);
    a0 = __ldg(sp); a1 = __ldg(sp + 1);
  }
  __syncthreads();
  const int nAct = sN;
  const float count = sCnt;
  PDL_WAIT();
  PDL_TRIGGER();
  float4 sum0 = make_float4(0.f, 0.f, 0.f, 0.f), sum1 = make_float4(0.f, 0.f, 0.f, 0.f);
  const uint4* proj8 = reinterpret_cast<const uint4*>(projected) + (size_t)k * q1 * cp8 + c8;
  for (int a = 0; a < nAct; ++a) {
    const uint4 u = __ldg(proj8 + (size_t)sIdx[a] * cp8);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    sum0.x += fmaxf(f0.x, 0.f); sum0.y += fmaxf(f0.y, 0.f); sum0.z += fmaxf(f1.x, 0.f); sum0.w += fmaxf(f1.y, 0.f);
    sum1.x += fmaxf(f2.x, 0.f); sum1.y += fmaxf(f2.y, 0.f); sum1.z += fmaxf(f3.x, 0.f); sum1.w += fmaxf(f3.y, 0.f);
  }
  float4 r0 = count > 0.f ? make_float4(sum0.x / count, sum0.y / count, sum0.z / count, sum0.w / count) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r1 = count > 0.f ? make_float4(sum1.x / count, sum1.y / count, sum1.z / count, sum1.w / count) : make_float4(0.f, 0.f, 0.f, 0.f);
  if (snProj) {
    r0.x += a0.x; r0.y += a0.y; r0.z += a0.z; r0.w += a0.w;
    r1.x += a1.x; r1.y += a1.y; r1.z += a1.z; r1.w += a1.w;
  }
  float4* dst = reinterpret_cast<float4*>(out) + (size_t)token * (cp8 << 1) + (c8 << 1);
  dst[0] = r0; dst[1] = r1;
  if (out16) {
    uint4 u;
    if constexpr (ACT_F16) {
      const __half2 h0 = __floats2half2_rn(r0.x * 0.015625f, r0.y * 0.015625f);
      const __half2 h1 = __floats2half2_rn(r0.z * 0.015625f, r0.w * 0.015625f);
      const __half2 h2 = __floats2half2_rn(r1.x * 0.015625f, r1.y * 0.015625f);
      const __half2 h3 = __floats2half2_rn(r1.z * 0.015625f, r1.w * 0.015625f);
      u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
      u.z = *reinterpret_cast<const uint32_t*>(&h2); u.w = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(r0.x, r0.y), b1 = __floats2bfloat162_rn(r0.z, r0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(r1.x, r1.y), b3 = __floats2bfloat162_rn(r1.z, r1.w);
      u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
      u.z = *reinterpret_cast<const uint32_t*>(&b2); u.w = *reinterpret_cast<const uint32_t*>(&b3);
    }
    reinterpret_cast<uint4*>(out16)[(size_t)token * cp8 + c8] = u;
  }
}
__global__ void aggregateGatherHK(const half* __restrict__ projected, const int* __restrict__ idx,
                 const float* __restrict__ gmask, const float* __restrict__ atomMask,
                 float* __restrict__ out, int tokens, int dense, int Cp, size_t q1, const float* __restrict__ snProj) {
  const unsigned token = blockIdx.x, c4 = threadIdx.x, cp4 = (unsigned)(Cp >> 2);
  const unsigned k = token / (unsigned)tokens, tok = token - k * (unsigned)tokens;
  const size_t g0 = (size_t)tok * dense;
  float count = 0; float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int a = 0; a < dense; ++a) {
    const float m = __ldg(atomMask + g0 + a);
    count += m;
    if (m != 0 && __ldg(gmask + g0 + a) != 0) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(projected) + ((size_t)__ldg(idx + g0 + a) + (size_t)k * q1) * cp4 + c4);
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      sum.x += fmaxf(lo.x, 0.f); sum.y += fmaxf(lo.y, 0.f); sum.z += fmaxf(hi.x, 0.f); sum.w += fmaxf(hi.y, 0.f);
    }
  }
  float4 res = count > 0 ? make_float4(sum.x / count, sum.y / count, sum.z / count, sum.w / count) : make_float4(0.f, 0.f, 0.f, 0.f);
  if (snProj) {
    const float4 sn = __ldg(reinterpret_cast<const float4*>(snProj) + (size_t)tok * cp4 + c4);
    res.x += sn.x; res.y += sn.y; res.z += sn.z; res.w += sn.w;
  }
  reinterpret_cast<float4*>(out)[(size_t)token * cp4 + c4] = res;
}
__global__ void aggregateGatherK(const float* __restrict__ projected, const int* __restrict__ idx,
                 const float* __restrict__ gmask, const float* __restrict__ atomMask,
                 float* __restrict__ out, size_t rows, int tokens, int dense, int Cp, size_t q1,
                 const float* __restrict__ snProj = nullptr) {
  if ((Cp & 3) == 0) {
    size_t cp4 = (size_t)(Cp >> 2);
    unsigned token, c4;
    size_t t4;
    if (blockDim.x == cp4) {
      token = blockIdx.x; c4 = threadIdx.x;
      if (token >= rows) return;
      t4 = (size_t)token * cp4 + c4;
    } else {
      t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t4 >= rows * cp4) return;
      if (rows * cp4 < (1ull << 32)) {
        unsigned u = (unsigned)t4, cu = (unsigned)cp4; token = u / cu; c4 = u - token * cu;
      } else { token = (unsigned)(t4 / cp4); c4 = (unsigned)(t4 % cp4); }
    }
    unsigned k = rows <= (size_t)tokens ? 0u : token / (unsigned)tokens;
    unsigned tok = rows <= (size_t)tokens ? token : token - k * (unsigned)tokens;
    size_t g0 = (size_t)tok * dense;
    float count = 0; float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int a = 0; a < dense; ++a) {
      float m = __ldg(atomMask + g0 + a);
      count += m;
      if (m != 0 && __ldg(gmask + g0 + a) != 0) {
        float4 v = __ldg(reinterpret_cast<const float4*>(projected) + ((size_t)__ldg(idx + g0 + a) + (size_t)k * q1) * cp4 + c4);
        sum.x += v.x > 0 ? v.x : 0.f; sum.y += v.y > 0 ? v.y : 0.f;
        sum.z += v.z > 0 ? v.z : 0.f; sum.w += v.w > 0 ? v.w : 0.f;
      }
    }
    float4 res = count > 0 ? make_float4(sum.x / count, sum.y / count, sum.z / count, sum.w / count)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    if (snProj) {
      float4 sn = __ldg(reinterpret_cast<const float4*>(snProj) + (size_t)tok * cp4 + c4);
      res.x += sn.x; res.y += sn.y; res.z += sn.z; res.w += sn.w;
    }
    reinterpret_cast<float4*>(out)[t4] = res;
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Cp) return;
  size_t token = t / Cp; int c = (int)(t % Cp);
  size_t k = token / tokens; size_t g0 = (token % tokens) * dense;
  float count = 0, sum = 0;
  for (int a = 0; a < dense; ++a) {
    float m = __ldg(atomMask + g0 + a);
    count += m;
    if (m != 0) {
      float v = __ldg(gmask + g0 + a) != 0 ? __ldg(projected + ((size_t)__ldg(idx + g0 + a) + k * q1) * Cp + c) : 0.f;
      sum += v > 0 ? v : 0;
    }
  }
  float res = count > 0 ? sum / count : 0.f;
  if (snProj) res += snProj[(token % tokens) * Cp + c];
  out[t] = res;
}
__global__ void aggregateK(const float* tokenAtoms, const float* atomMask, float* out, size_t rows, int tokens,
                           int dense, int Cp) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Cp) return;
  size_t token = t / Cp; int c = (int)(t % Cp);
  float count = 0, sum = 0;
  for (int a = 0; a < dense; ++a) {
    float m = atomMask[(token % tokens) * dense + a];
    count += m;
    if (m != 0) { float v = tokenAtoms[((size_t)token * dense + a) * Cp + c]; sum += v > 0 ? v : 0; }
  }
  out[t] = count > 0 ? sum / count : 0.f;
}

// Per-block pair logits off a pair conditioning: LN (scale only), one projection to
// blocks * heads, then laid out per block.
inline std::vector<float*> atomPairLogits(const std::string& P, const float* pair, size_t pairRows, int Cp, int nblocks,
                                          int heads, const AtomShape& sh) {
  std::vector<float*> out;
  size_t per = (size_t)sh.subsets * heads * sh.queries * sh.keys;
  float* pn = scratch<float>("apl.pn", pairRows * Cp);
  if (M.flag(P + ".pairNormPerBlock")) {
    // per block its own LayerNorm scale and its own projection to `heads` (OpenDDE, protenix2) -
    // the mean and variance are the pair's either way; the difference is which weights a block reads
    float* flat = scratch<float>("apl.flat", pairRows * heads);
    for (int b = 0; b < nblocks; ++b) {
      std::string k = std::to_string(b);
      layerNormSlow(pair, pn, pairRows, Cp, W(P + ".pairInputLayerNormScales." + k), nullptr);
      linear<float, float>(pn, flat, pairRows, Cp, heads, P + ".pairLogitsProjections." + k);
      float* pl = scratch<float>(P + ".pl" + k, per);
      atomLogitsLayoutK<<<blocks(per), 256, 0, STREAM>>>(flat, pl, 0, 1, sh.subsets, heads, sh.queries, sh.keys);
      out.push_back(pl);
    }
    return out;
  }
  layerNormSlow(pair, pn, pairRows, Cp, W(P + ".pairInputLayerNormScale"), nullptr);
  float* flat = scratch<float>("apl.flat", pairRows * nblocks * heads);
  linear<float, float>(pn, flat, pairRows, Cp, nblocks * heads, P + ".pairLogitsProjection");
  for (int b = 0; b < nblocks; ++b) {
    float* pl = scratch<float>(P + ".pl" + std::to_string(b), per);
    atomLogitsLayoutK<<<blocks(per), 256, 0, STREAM>>>(flat, pl, b, nblocks, sh.subsets, heads, sh.queries, sh.keys);
    out.push_back(pl);
  }
  return out;
}

__global__ void packAtomPairLogitsMMAK(const float* __restrict__ pl, const float* __restrict__ qMask,
                                       const float* __restrict__ kMask, float4* __restrict__ out,
                                       int subsets, int heads, bool keyMasked) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)subsets * heads * 32 * 32;
  if (idx >= total) return;
  int lane = (int)(idx & 31), g = lane >> 2, tig = lane & 3;
  size_t rest = idx >> 5;
  int nt = (int)(rest & 15); rest >>= 4;
  int warp = (int)(rest & 1); rest >>= 1;
  int h = (int)(rest % (unsigned)heads), ss = (int)(rest / (unsigned)heads);
  int r0 = warp * 16 + g, r1 = r0 + 8, nkey = nt * 8 + tig * 2;
  const float* pl0 = pl + (((size_t)ss * heads + h) * 32 + r0) * 128 + nkey;
  const float* pl1 = pl + (((size_t)ss * heads + h) * 32 + r1) * 128 + nkey;
  float2 b0 = __ldg(reinterpret_cast<const float2*>(pl0)), b1 = __ldg(reinterpret_cast<const float2*>(pl1));
  float2 km = __ldg(reinterpret_cast<const float2*>(kMask + (size_t)ss * 128 + nkey));
  float qm0 = __ldg(qMask + (size_t)ss * 32 + r0), qm1 = __ldg(qMask + (size_t)ss * 32 + r1);
  auto mb = [&](float qm, float k) {
    return keyMasked ? -1e9f * ((1.f - qm) + (1.f - k)) : 1e9f * (qm - 1.f) * (k - 1.f);
  };
  out[idx] = make_float4((b0.x + mb(qm0, km.x)) * LOG2E, (b0.y + mb(qm0, km.y)) * LOG2E,
                         (b1.x + mb(qm1, km.x)) * LOG2E, (b1.y + mb(qm1, km.y)) * LOG2E);
}
__global__ void packAtomPairLogitsMMAK_H2(const float* __restrict__ pl, const float* __restrict__ qMask,
                                          const float* __restrict__ kMask, uint2* __restrict__ out,
                                          int subsets, int heads, bool keyMasked,
                                          const int* __restrict__ q2kIdx = nullptr, const float* __restrict__ q2kMask = nullptr) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)subsets * heads * 32 * 32;
  if (idx >= total) return;
  if (q2kIdx && idx < (size_t)subsets * 128) {
    uint16_t* idsOut = reinterpret_cast<uint16_t*>(out + total);
    const int ss = (int)(idx >> 7), k = (int)(idx & 127);
    const int qidx = __ldg(q2kIdx + idx);
    const float qm = __ldg(q2kMask + idx);
    idsOut[(size_t)ss * 128 + (k & 15) * 8 + (k >> 4)] = (qm != 0.f && qidx >= 0 && qidx < 32768) ? (uint16_t)(qidx | 0x8000) : (uint16_t)0;
  }
  int lane = (int)(idx & 31), g = lane >> 2, tig = lane & 3;
  size_t rest = idx >> 5;
  int nt = (int)(rest & 15); rest >>= 4;
  int warp = (int)(rest & 1); rest >>= 1;
  int h = (int)(rest % (unsigned)heads), ss = (int)(rest / (unsigned)heads);
  int r0 = warp * 16 + g, r1 = r0 + 8, nkey = nt * 8 + tig * 2;
  const float* pl0 = pl + (((size_t)ss * heads + h) * 32 + r0) * 128 + nkey;
  const float* pl1 = pl + (((size_t)ss * heads + h) * 32 + r1) * 128 + nkey;
  float2 b0 = __ldg(reinterpret_cast<const float2*>(pl0)), b1 = __ldg(reinterpret_cast<const float2*>(pl1));
  float2 km = __ldg(reinterpret_cast<const float2*>(kMask + (size_t)ss * 128 + nkey));
  float qm0 = __ldg(qMask + (size_t)ss * 32 + r0), qm1 = __ldg(qMask + (size_t)ss * 32 + r1);
  auto mb = [&](float qm, float k) {
    return keyMasked ? -1e9f * ((1.f - qm) + (1.f - k)) : 1e9f * (qm - 1.f) * (k - 1.f);
  };
  auto cl = [](float v) { return fmaxf(-30000.f, fminf(30000.f, v * LOG2E)); };
  out[idx] = make_uint2(pack2(cl(b0.x + mb(qm0, km.x)), cl(b0.y + mb(qm0, km.y))),
                        pack2(cl(b1.x + mb(qm1, km.x)), cl(b1.y + mb(qm1, km.y))));
}
inline void packAtomPairLogitsMMA(const std::vector<float*>& logits, const float* qMask, const float* kMask,
                                  int subsets, int heads, int D, int queries, int keys, bool keyMasked) {
  if (!ATOM_HALF || D != 32 || queries != 32 || keys != 128 || logits.empty()) return;
  size_t per = (size_t)subsets * heads * 32 * 128;
  float* tmp = scratch<float>("apl.flat", per);
  if (atomAttH2On() && !keyMasked) {
    const bool packIds = atomU4On() && subsets <= 1024;
    Gather q2k = packIds ? gatherOf("batch.queriesToKeys") : Gather{};
    const size_t copyBytes = per * sizeof(half) + (packIds ? (size_t)subsets * 128 * sizeof(uint16_t) : 0);
    for (float* pl : logits) {
      packAtomPairLogitsMMAK_H2<<<blocks(per / 4), 256, 0, STREAM>>>(
        pl, qMask, kMask, reinterpret_cast<uint2*>(tmp), subsets, heads, keyMasked, q2k.idx, q2k.mask);
      CK(cudaMemcpyAsync(pl, tmp, copyBytes, cudaMemcpyDeviceToDevice, STREAM));
    }
    return;
  }
  for (float* pl : logits) {
    packAtomPairLogitsMMAK<<<blocks(per / 4), 256, 0, STREAM>>>(
      pl, qMask, kMask, reinterpret_cast<float4*>(tmp), subsets, heads, keyMasked);
    CK(cudaMemcpyAsync(pl, tmp, per * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  }
}

// The encoder's per-fold part, and the decoder's: everything but the activation.
struct EncoderOut {
  float* tokenAct;        // [tokens][perToken]
  float* skip;            // [queryRows][C]
  half* skip16 = nullptr; // #588: optional [queryRows][C] f16 skip (enc.aggr.x16) when Encoder block 2 skips redundant f32 act store
  float *qMask, *kMask, *qCond, *kCond, *pair;
  float *qUid, *kUid;       // each query's and key's reference space (chai's decoder masks by it too)
  float* qStart;            // the activation's start: qCond, or (preTrunkQuery) it before the trunk term
  std::vector<AtomBlockCache> blocks;
  int C, heads, D, perToken;
  bool keyMasked, noResidual;
};

// trunkSingle [tokens][Cs] and trunkPair [tokens^2][Cz] may be null (target_feat).
inline LF_TLS float* ENC_TP_GIVEN = nullptr;
inline LF_TLS TokenPairRows ENC_TP_ROWS;       // (several GPUs: every rank's rows of it, prepareDiffusion's)
inline EncoderOut prepareEncoder(const std::string& E, const std::string& refPrefix, const float* trunkSingle,
                                 const float* trunkPair) {
  AtomShape sh = atomShape();
  EncoderOut o{};
  o.C = (int)M.meta(E + ".channels"); int Cp = (int)M.meta(E + ".pairChannels");
  o.heads = (int)M.meta(E + ".heads"); o.D = (int)M.meta(E + ".dimension");
  o.perToken = (int)M.meta(E + ".perTokenChannels");
  int C = o.C;
  size_t atoms = (size_t)sh.tokens * sh.dense;
  size_t qRows = (size_t)sh.subsets * sh.queries, kRows = (size_t)sh.subsets * sh.keys;
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2k = gatherOf("batch.queriesToKeys");
  if ((size_t)t2q.count != qRows || (size_t)q2k.count != kRows) {
    fprintf(stderr, "atom gathers %d/%d against %zu/%zu rows\n", t2q.count, q2k.count, qRows, kRows); lfExit(1);
  }
  float* cond = perAtomConditioning(refPrefix, (int)atoms);
  const float* refMaskDev = ATOM_TOMA_OVR ? ATOM_TOMA_OVR->d_refMask : Fdev("batch.refMask");
  o.qCond = scratch<float>(E + ".qCond", qRows * C);
  convert(t2q, cond, o.qCond, C);
  o.qMask = scratch<float>(E + ".qMask", qRows);
  convert(t2q, refMaskDev, o.qMask, 1);
  o.qStart = o.qCond;
  const bool chai = M.flag("trunk.dialect.chaiAtomStack");
  // (chai separates them in the target_feat encoder too, which has no trunk term: there its conditioning is
  // LN(a), not a)
  if (M.flag("trunk.dialect.preTrunkQuery") && (trunkSingle || chai)) {
    // the queries start from the per-atom features alone (rf3, boltz2); every adaptive LayerNorm
    // still reads the full conditioning
    o.qStart = scratch<float>(E + ".qStart", qRows * C);
    CK(cudaMemcpyAsync(o.qStart, o.qCond, qRows * C * 4, cudaMemcpyDeviceToDevice, STREAM));
    scaleByRowK<<<blocks((C & 3) == 0 ? (qRows * (C >> 2)) : (qRows * C)), 256, 0, STREAM>>>(o.qStart, o.qMask, qRows, C, qRows);
  }
  if (trunkSingle) {
    int Cs = (int)M.meta(E + ".trunkSingleChannels");
    float* ln = scratch<float>("enc.tsln", (size_t)sh.tokens * Cs);
    layerNormSlow(trunkSingle, ln, sh.tokens, Cs, W(E + ".lnormTrunkSingleCondScale"),
                  Wopt(E + ".lnormTrunkSingleCondOffset"));
    float* proj = scratch<float>("enc.tsproj", (size_t)sh.tokens * C);
    linear<float, float>(ln, proj, sh.tokens, Cs, C, E + ".embedTrunkSingleCond");
    float* perQuery = scratch<float>("enc.perQuery", qRows * C);
    convert(gatherOf("batch.tokensToQueries"), proj, perQuery, C);
    addK<<<blocks(qRows * C), 256, 0, STREAM>>>(o.qCond, perQuery, qRows * C);
  }
  if (chai) {                 // chai: cond = LN(a [+ the trunk term]), affine-free, before the mask
    float* n = scratch<float>("enc.condLn", qRows * C);
    layerNormSlow(o.qCond, n, qRows, C, nullptr, nullptr);
    CK(cudaMemcpyAsync(o.qCond, n, qRows * C * 4, cudaMemcpyDeviceToDevice, STREAM));
  }
  scaleByRowK<<<blocks((C & 3) == 0 ? (qRows * (C >> 2)) : (qRows * C)), 256, 0, STREAM>>>(o.qCond, o.qMask, qRows, C, qRows);
  o.kCond = scratch<float>(E + ".kCond", kRows * C);
  convert(q2k, o.qCond, o.kCond, C);
  o.kMask = scratch<float>(E + ".kMask", kRows);
  convert(q2k, o.qMask, o.kMask, 1);
  // the pair conditioning
  float* rq = scratch<float>("enc.rq", qRows * C); float* rk = scratch<float>("enc.rk", kRows * C);
  reluK<<<blocks((C & 3) == 0 ? (qRows * (C >> 2)) : (qRows * C)), 256, 0, STREAM>>>(o.qCond, rq, qRows * C);
  reluK<<<blocks((C & 3) == 0 ? (kRows * (C >> 2)) : (kRows * C)), 256, 0, STREAM>>>(o.kCond, rk, kRows * C);
  float* row = scratch<float>("enc.row", qRows * Cp); float* col = scratch<float>("enc.col", kRows * Cp);
  linear<float, float>(rq, row, qRows, C, Cp, E + ".singleToPairCondRow");
  linear<float, float>(rk, col, kRows, C, Cp, E + ".singleToPairCondCol");
  float* tp = ENC_TP_GIVEN;             // (a streamed preparation's, made chunk by chunk: prepareDiffusion)
  if (!tp && trunkPair) {
    int Cz = (int)M.meta(E + ".trunkPairChannels");
    size_t pairs = (size_t)sh.tokens * sh.tokens;
    // (in row chunks on a card short of room: the normalised pair is read once, by this projection)
    size_t per = shortPair(pairs, Cz) ? std::max<size_t>(1, std::min(pairs, CHUNK / Cz)) : pairs;
    float* ln = scratch<float>("enc.tpln", per * Cz);
    tp = scratch<float>("enc.tp", pairs * Cp);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormSlow(trunkPair + r0 * Cz, ln, r, Cz, W(E + ".lnormTrunkPairCondScale"), Wopt(E + ".lnormTrunkPairCondOffset"));
      linear<float, float>(ln, tp + r0 * Cp, r, Cz, Cp, E + ".embedTrunkPairCond");
    }
  }
  float* qPos = scratch<float>("enc.qPos", qRows * 3); float* kPos = scratch<float>("enc.kPos", kRows * 3);
  float* qUid = scratch<float>(E + ".qUid", qRows); float* kUid = scratch<float>(E + ".kUid", kRows);
  o.qUid = qUid; o.kUid = kUid;
  convert(t2q, Fdev("batch.refPos"), qPos, 3);
  convert(q2k, qPos, kPos, 3);
  // the batch's own uids, every time: a process-wide cache handed OpenDDE's structural-token
  // diffusion the RESIDUE batch's (the target_feat encoder ran first), the wrong length and order
  float* uidF = scratch<float>("enc.uid", M.len("batch.refSpaceUid"));
  intToFloatK<<<blocks(M.len("batch.refSpaceUid")), 256, 0, STREAM>>>(Idev("batch.refSpaceUid"), uidF, M.len("batch.refSpaceUid"));
  convert(t2q, uidF, qUid, 1);
  // (stock AF3: the keys' uid gathered with queries_to_keys from the TOKEN layout - dialect.js keysUidFromQueriesLayout off)
  if (!M.flag("trunk.dialect.keysUidFromQueriesLayout") && (!ATOM_TOMA_OVR || ATOM_TOMA_OVR->idMode))
    convertClampK<<<blocks(q2k.count), 256, 0, STREAM>>>(q2k.idx, q2k.mask, uidF, M.len("batch.refSpaceUid"), kUid, q2k.count);
  else convert(q2k, qUid, kUid, 1);
  size_t pairRows = qRows * sh.keys;
  o.pair = scratch<float>(E + ".pair", pairRows * Cp);
  Gather tq = gatherOf("batch.tokensToQueries"), tk = gatherOf("batch.tokensToKeys");
  if (chai)
    chaiAtomPairK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(row, col, qPos, kPos, qUid, kUid, W(E + ".embedAtomPairFeat"),
      W(E + ".embedAtomPairFeatBias"), tp, tq.idx, tq.mask, tk.idx, tk.mask, o.pair, sh.subsets, sh.queries, sh.keys, Cp,
      sh.tokens);
  else
    atomPairK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(row, col, qPos, kPos, qUid, kUid, o.kMask,
      W(E + ".embedPairOffsets"), W(E + ".embedPairDistances"), W(E + ".embedPairOffsetsValid"),
      ENC_TP_ROWS.world ? ENC_TP_ROWS : wholeTokenPair(tp),
      tq.idx, tq.mask, tk.idx, tk.mask, o.pair, sh.subsets, sh.queries, sh.keys, Cp, sh.tokens,
      M.flag("trunk.dialect.maskPaddedKeys"));
  float* h1 = scratch<float>("enc.h1", pairRows * Cp); float* h2 = scratch<float>("enc.h2", pairRows * Cp);
  if (chai) {                 // chai's pair MLP: two layers, no relu on its input
    linear<float, float>(o.pair, h2, pairRows, Cp, Cp, E + ".pairMlp1");
    reluK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(h2, h1, pairRows * Cp);
    linear<float, float>(h1, o.pair, pairRows, Cp, Cp, E + ".pairMlp2", false, 1.f);
  } else {
  reluK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(o.pair, h1, pairRows * Cp);
  linear<float, float>(h1, h2, pairRows, Cp, Cp, E + ".pairMlp1");
  reluK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(h2, h1, pairRows * Cp);
  linear<float, float>(h1, h2, pairRows, Cp, Cp, E + ".pairMlp2");
  reluK<<<blocks((Cp & 3) == 0 ? (pairRows * (Cp >> 2)) : (pairRows * Cp)), 256, 0, STREAM>>>(h2, h1, pairRows * Cp);
  linear<float, float>(h1, o.pair, pairRows, Cp, Cp, E + ".pairMlp3", false, 1.f);
  }
  int nblocks = 0; while (M.has(E + ".blocks." + std::to_string(nblocks) + ".qProjection")) ++nblocks;
  std::vector<float*> logits = atomPairLogits(E, o.pair, pairRows, Cp, nblocks, o.heads, sh);
  if (chai) {
    size_t per = (size_t)sh.subsets * o.heads * sh.queries * sh.keys;
    for (float* pl : logits)
      sameRefSpaceMaskK<<<blocks(per), 256, 0, STREAM>>>(pl, qUid, tq.mask, kUid, tk.mask, sh.subsets, o.heads, sh.queries,
                                                         sh.keys);
  }
  o.keyMasked = M.flag(E + ".blocks.0.keyMaskedAtomAttention");
  o.noResidual = M.flag(E + ".blocks.0.diffusionNoResidual");
  packAtomPairLogitsMMA(logits, o.qMask, o.kMask, sh.subsets, o.heads, o.D, sh.queries, sh.keys, o.keyMasked);
  for (int b = 0; b < nblocks; ++b)
    o.blocks.push_back(prepareAtomBlock(E + ".blocks." + std::to_string(b), o.qCond, qRows, C, logits[b], trunkSingle != nullptr,
                                        b > 0 || (affn90::startOn() && affn90::atomSt16On())));
  return o;
}
// rf3's chirality signal: per atom, d/dx of sum over its centres of (improper dihedral - ideal)^2,
// a central difference in double over each of the atom's (centre, corner) entries - an inverted
// index built once, so each atom sums its own terms (deterministic, no atomics). Transcribed from
// shared/af3/diffusion/chiral-gradient.js; b0, b1, b2 formed directly from the perturbed differences
// without staging 4 x 3 unperturbed and 4 x 3 perturbed double coordinates per thread.
__device__ double improperDihedralB(const double* b0, const double* b1, const double* b2) {
  const double eps = 1e-6;
  double length = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]) + eps;
  double invLen = 1.0 / length;
  double n[3] = {b1[0] * invLen, b1[1] * invLen, b1[2] * invLen};
  double pb0 = b0[0] * n[0] + b0[1] * n[1] + b0[2] * n[2], pb2 = b2[0] * n[0] + b2[1] * n[1] + b2[2] * n[2];
  double v[3], w[3];
  for (int k = 0; k < 3; ++k) { v[k] = b0[k] - pb0 * n[k]; w[k] = b2[k] - pb2 * n[k]; }
  double cr[3] = {n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2], n[0] * v[1] - n[1] * v[0]};
  return atan2(cr[0] * w[0] + cr[1] * w[1] + cr[2] * w[2] + eps, v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + eps);
}
__global__ void __launch_bounds__(128, 8) chiralGradK(const float* __restrict__ positions, const int* __restrict__ centers,
    const float* __restrict__ angles, const int* __restrict__ offsets, const int* __restrict__ entries,
    const int* __restrict__ active, size_t activeCount, float* __restrict__ grads, size_t atoms, int ns) {
  size_t group = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
  int a = threadIdx.x & 3;
  if (group >= activeCount * ns) return;
  size_t k = group / activeCount, atom = (size_t)active[group % activeCount];
  int e0 = offsets[atom], e1 = offsets[atom + 1];
  const float* x = positions + k * atoms * 3;
  double g = 0.0;
  const double step = 1e-4, invStep = 1.0 / step;
  for (int e = e0; e < e1; ++e) {
    int centre = entries[e] >> 2, corner = entries[e] & 3;
    double ideal = angles[centre];
    if (ideal == 0) continue;
    const int* c4 = centers + centre * 4;
    double d0 = corner == 0 ? step : 0.0, d1 = corner == 1 ? step : 0.0;
    double d2 = corner == 2 ? step : 0.0, d3 = corner == 3 ? step : 0.0;
    double b0[3], b1[3], b2[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      double q0 = (double)x[(size_t)c4[0] * 3 + j] + (a == j ? d0 : 0.0);
      double q1 = (double)x[(size_t)c4[1] * 3 + j] + (a == j ? d1 : 0.0);
      double q2 = (double)x[(size_t)c4[2] * 3 + j] + (a == j ? d2 : 0.0);
      double q3 = (double)x[(size_t)c4[3] * 3 + j] + (a == j ? d3 : 0.0);
      b0[j] = q0 - q1; b1[j] = q2 - q1; b2[j] = q3 - q2;
    }
    double val = improperDihedralB(b0, b1, b2) - ideal;
    double mid = __shfl_sync(~0u, val, 3, 4);
    if (a < 3) {
      // (the angle's change taken the short way round: atan2 jumps by 2 pi at 180 degrees)
      double derivative = 2 * mid * remainder(val - mid, 6.283185307179586) * invStep;
      if (isfinite(derivative)) g += derivative;
    }
  }
  if (a < 3) grads[(k * atoms + atom) * 3 + a] = (float)g;
}
struct Chirality { int *centers, *offsets, *entries, *active; float* angles; size_t atoms, activeCount; int ns; };
inline LF_TLS Chirality CHIRALITY{};                               // reset with each input of a batch
inline const Chirality& chirality(size_t atoms) {           // the inverted index, once per input
  Chirality& c = CHIRALITY;
  if (!c.centers) {
    int count = (int)M.meta("chiral.count");
    const int* centers = M.i("chiral.centers");
    std::vector<int> offsets(atoms + 1, 0), entries((size_t)count * 4), active;
    for (int i = 0; i < count * 4; ++i) offsets[centers[i] + 1]++;
    for (size_t a = 0; a < atoms; ++a) offsets[a + 1] += offsets[a];
    std::vector<int> fill(offsets.begin(), offsets.end() - 1);
    for (int i = 0; i < count * 4; ++i) entries[fill[centers[i]]++] = i;   // (centre << 2) | corner
    for (size_t a = 0; a < atoms; ++a) if (offsets[a] < offsets[a + 1]) active.push_back((int)a);
    std::sort(active.begin(), active.end(), [&](int a, int b) {
      int da = offsets[a + 1] - offsets[a], db = offsets[b + 1] - offsets[b];
      return da != db ? da > db : (entries[offsets[a]] & 3) < (entries[offsets[b]] & 3);
    });
    auto up = [](const char* k, const std::vector<int>& v) {
      int* d = scratch<int>(k, v.size());
      CK(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      return d;
    };
    c = { const_cast<int*>(Idev("chiral.centers")), up("chiral.offsets", offsets), up("chiral.entries", entries),
          active.empty() ? nullptr : up("chiral.active", active), const_cast<float*>(Fdev("chiral.angles")), atoms, active.size(), 0 };
  }
  return c;
}
// The encoder's per-step part: the activation from (scaled) positions, the blocks, the
// per-token aggregation. Fills o.skip and o.tokenAct.
inline void encoderStep(const std::string& E, EncoderOut& o, const float* atomPositions, const float* snProj = nullptr) {
  AtomShape sh = atomShape();
  int C = o.C;
  size_t atoms = (size_t)sh.tokens * sh.dense, q1 = (size_t)sh.subsets * sh.queries, qRows = q1 * NS;
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2t = gatherOf("batch.queriesToTokenAtoms");
  float* act = scratch<float>(E + ".act", qRows * C);
  bool maskPerBlock = M.flag(E + ".blocks.0.maskAtomActPerBlock");   // padded atom rows zeroed before every block
  bool chiral = atomPositions && hasW(E + ".atomChiralToFeatures");
  bool preNorm0 = atomPositions && C == 128 && !o.blocks.empty();
  if (atomPositions) {
    // the start, the positions (and optional chirality gradients) gathered to queries, their three-row projections,
    // the query mask and the add, in one pass (a K = 3 GEMM wrote its whole output at a fraction of the bandwidth)
    if (lenW(E + ".atomPositionsToFeatures") != (size_t)3 * C) { fprintf(stderr, "encoder: positions projection is not 3 x C\n"); lfExit(1); }
    float* grads = nullptr;
    if (chiral) {
      if (!M.has("chiral.centers")) { fprintf(stderr, "this bundle reads chirality centres the input lacks: export it again\n"); lfExit(1); }
      const Chirality& ch = chirality(atoms);
      grads = scratch<float>("enc.chiralGrads", atoms * NS * 3);
      if (CHIRALITY.ns < NS) {
        CK(cudaMemsetAsync(grads, 0, atoms * NS * 3 * sizeof(float), STREAM));
        CHIRALITY.ns = NS;
      }
      if (ch.activeCount)
        chiralGradK<<<blocks(ch.activeCount * NS * 4, 128), 128, 0, STREAM>>>(atomPositions, ch.centers, ch.angles, ch.offsets, ch.entries,
                                                                              ch.active, ch.activeCount, grads, atoms, NS);
    }
    // (the diffusion's tokens split: this rank's subsets and their halo only - ATOM_S0/S1)
    const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
    const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, R = part ? (size_t)(ATOM_S1 - ATOM_S0) * sh.queries : qRows;
    auto launchStart = [&](auto typeTag) {
      using T = decltype(typeTag);
      const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr, *s3 = nullptr, *h3 = nullptr;
      T *xq = nullptr, *xk = nullptr, *tn = nullptr;
      bool chained = false;
      if (preNorm0) {
        const AtomBlockCache& bc0 = o.blocks[0];
        auto at = [](const float* p, size_t k) { return p ? p + k : p; };
        s1 = at(bc0.qScale, r0 * C); h1 = at(bc0.qShift, r0 * C);
        s2 = at(bc0.kScale, r0 * C); h2 = at(bc0.kShift, r0 * C);
        T* xqBase = scratch<T>("ab.xqk", 2 * qRows * C);
        xq = xqBase + r0 * C;
        xk = xqBase + qRows * C + r0 * C;
        chained = bc0.chained;
        if (o.noResidual && !chained) {
          s3 = at(bc0.ffwScale, r0 * C); h3 = at(bc0.ffwShift, r0 * C);
          tn = scratch<T>("ab.tn", qRows * C) + r0 * C;
        }
      }
      static const bool diffBndOn = !(getenv("AF3_DIFF_BND") && !atoi(getenv("AF3_DIFF_BND")));
      if (diffBndOn && !ADA_RAW && C == 128 && xq && !chained && !tn && !chiral && !part && R == (size_t)NS * q1) {
        // (fable #545b: deferred into block 0's Qkv when that is the one-wave pre-normed kernel - affn90::startArm)
        const float* WpS = W(E + ".atomPositionsToFeatures");
        const float *qStartS = o.qStart, *qMaskS = o.qMask;
        const int* idxS = t2q.idx; const float* gmS = t2q.mask;
        auto plain = [=]() {
          pdlLaunch(encoderStart2DK<T>, dim3((unsigned)NS, (unsigned)((q1 + 7) / 8)), dim3(256), 0,
            qStartS, atomPositions, idxS, gmS, WpS, qMaskS, act, q1, atoms, s1, h1, s2, h2, xq, xk);
        };
        bool deferred = false;
        if constexpr (std::is_same_v<T, half>) {
          // (block 0's own Q / K buffers, looked up only once the cheap conditions hold: crossAttentionBlock's "ab.qgkv")
          deferred = affn90::startOn() && !o.noResidual && o.heads * o.D == 128 && affn90::useQkvLn(C, o.heads * o.D, qRows) && [&] {
            half* qgS = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
            return affn90::startArm(0, qStartS, atomPositions, idxS, gmS, WpS, qMaskS, atoms, sh.dense, act, s1, h1, s2, h2, xq, xk,
                                    (int)qRows, (int)q1, qgS, qgS + qRows * 2 * 128, plain);
          }();
        }
        if (!deferred) plain();
      } else if (ADA_RAW)
        encoderStartK<T, true><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
          o.qStart + r0 * C, atomPositions, t2q.idx + r0, t2q.mask + r0,
          W(E + ".atomPositionsToFeatures"), o.qMask + r0, act + r0 * C, R, C, q1, atoms,
          grads, chiral ? W(E + ".atomChiralToFeatures") : nullptr,
          s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
      else
        encoderStartK<T, false><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
          o.qStart + r0 * C, atomPositions, t2q.idx + r0, t2q.mask + r0,
          W(E + ".atomPositionsToFeatures"), o.qMask + r0, act + r0 * C, R, C, q1, atoms,
          grads, chiral ? W(E + ".atomChiralToFeatures") : nullptr,
          s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
    };
    if (ATOM_HALF) launchStart(half{}); else launchStart(0.f);
  } else {
    for (int k = 0; k < NS; ++k)
      CK(cudaMemcpyAsync(act + k * q1 * C, o.qStart, q1 * C * 4, cudaMemcpyDeviceToDevice, STREAM));
  }
  AtomStep st{ gatherOf("batch.queriesToKeys"), o.qMask, o.kMask, o.keyMasked, o.noResidual };
  static const bool aggr16 = !(getenv("AF3_AGGR16") && !atoi(getenv("AF3_AGGR16")));
  static const bool fuseHalve = !(getenv("AF3_FUSE_HALVE") && !atoi(getenv("AF3_FUSE_HALVE")));
  const bool useAggr16 = ATOM_HALF && aggr16 && !(ATOM_S1 > ATOM_S0 && NS == 1) && (C & 3) == 0 && (o.perToken & 3) == 0 && (o.perToken >> 2) <= 1024 && qRows == (size_t)NS * q1;
  half* act16 = useAggr16 ? scratch<half>("enc.aggr.x16", qRows * C) : nullptr;
  bool didAct16 = false;
  bool prevFolded = false;
  __nv_bfloat16* actState = nullptr;
  if (ATOM_HALF && !ADA_RAW && lfmath::allowApprox() && !fl90::PV_HACC_OFF && affn90::atomAct16On() &&
      !(ATOM_S1 > ATOM_S0 && NS == 1) && C == 128 && o.heads * o.D == 128 && !o.noResidual && o.blocks.size() >= 2) {
    half* qgChk = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
    bool ok = affn90::canAtom64S5Chain(qRows, q1, qgChk, qgChk + qRows * 2 * 128);
    for (size_t b = 0; ok && b < o.blocks.size(); ++b) {
      std::string bp = E + ".blocks." + std::to_string(b);
      ok = !o.blocks[b].chained && hasW(bp + ".Transition2") && !hasW(bp + ".ffwAToB");
    }
    if (ok) actState = scratch<__nv_bfloat16>("ab.act16", qRows * C);
  }
  bool prevAct16 = false;
  bool didSkipAct32 = false;
  const bool wantSkip16 = affn90::atomSt16On() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !ADA_RAW &&
                          fuseHalve && useAggr16 && actState != nullptr && !o.noResidual;
  for (size_t b = 0; b < o.blocks.size(); ++b) {
    bool last = b + 1 == o.blocks.size();
    const float* prevGate = (b > 0 && !prevFolded) ? o.blocks[b - 1].tg : nullptr;
    const float* prevAttGate = (b > 0 && o.noResidual) ? o.blocks[b - 1].zg : nullptr;
    const float* prevMask = (b > 0 && !prevFolded && maskPerBlock) ? o.qMask : nullptr;
    bool folded = false, wroteAct16 = false;
    if (!last && actState) {        // (fable #538: the next block's Qkv may ride this block's Ffn)
      const std::string nb = E + ".blocks." + std::to_string(b + 1);
      half* qgF = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
      affn90::fuseArm(Wh(nb + ".qProjection"), o.blocks[b + 1].qScSh16, o.blocks[b + 1].kScSh16, qgF, qgF + qRows * 2 * 128, actState);
    }
    crossAttentionBlock(act, st, o.blocks[b], sh, C, o.heads, o.D, E + ".blocks." + std::to_string(b),
                        prevGate, prevMask, !last, last ? o.qMask : nullptr,
                        prevAttGate, b == 0 && preNorm0,
                        (!last && maskPerBlock) ? o.qMask : nullptr, !last ? &folded : nullptr,
                        (last && fuseHalve && useAggr16) ? act16 : nullptr,
                        (last && fuseHalve && useAggr16) ? &didAct16 : nullptr,
                        prevAct16 ? actState : nullptr,
                        (!last && actState) ? actState : nullptr,
                        (!last && actState) ? &wroteAct16 : nullptr,
                        last && wantSkip16 && prevAct16, last ? &didSkipAct32 : nullptr);
    affn90::fuseAfterBlock();
    prevFolded = folded;
    prevAct16 = wroteAct16;
    if (b == 0) affn90::startAfterBlock();
  }
  o.skip = didSkipAct32 ? nullptr : act;
  o.skip16 = (didAct16 && wantSkip16) ? act16 : nullptr;
  const float* refMaskDev = ATOM_TOMA_OVR ? ATOM_TOMA_OVR->d_refMask : Fdev("batch.refMask");
  if (useAggr16) {
    half* projected = scratch<half>("enc.aggr16", qRows * o.perToken);
    if (!didAct16) halveRowsK<<<blocks(qRows * C / 4), 256, 0, STREAM>>>(act, act16, qRows * C / 4);
    if (!(ENC_AGG_PROJ && ENC_AGG_PROJ(act16, projected, qRows, C, o.perToken, E + ".projectAtomFeaturesForAggr")))
      linear<half, half>(act16, projected, qRows, C, o.perToken, E + ".projectAtomFeaturesForAggr");
    const size_t rows = (size_t)sh.tokens * NS;
    o.tokenAct = scratch<float>(E + ".tokenAct", rows * o.perToken);
    static const bool stepFuse = !(getenv("AF3_STEP_FUSE") && !atoi(getenv("AF3_STEP_FUSE")));
    static const bool diffBndOn = !(getenv("AF3_DIFF_BND") && !atoi(getenv("AF3_DIFF_BND")));
    if (stepFuse && (o.perToken & 7) == 0 && sh.dense <= 32 && (o.perToken >> 3) >= 32 && (o.perToken >> 3) <= 1024) {
      const dim3 gridAg((unsigned)sh.tokens, (unsigned)NS);
      __nv_bfloat16* out16 = nullptr;
      if (ENC_ACT16_ARM) { out16 = scratch<__nv_bfloat16>("dt.act16", rows * o.perToken); ENC_ACT16 = out16; ENC_ACT16_N = rows * o.perToken; ENC_ACT16_IS_F16 = ENC_ACT16_F16_ARM; }
      if (diffBndOn && ENC_AGG_LN && ENC_AGG_LN(gridAg, dim3((unsigned)(o.perToken >> 3)), projected, q2t.idx, q2t.mask,
            refMaskDev, o.tokenAct, sh.tokens, sh.dense, o.perToken, q1, snProj, out16)) {
      } else if (diffBndOn) {
        auto ka = (out16 && ENC_ACT16_F16_ARM) ? aggregateGatherHK8<true> : aggregateGatherHK8<false>;
        pdlLaunch(ka, gridAg, dim3((unsigned)(o.perToken >> 3)), 0, projected, q2t.idx, q2t.mask,
          refMaskDev, o.tokenAct, sh.tokens, sh.dense, o.perToken, q1, snProj, out16);
      } else {
        auto ka = (out16 && ENC_ACT16_F16_ARM) ? aggregateGatherHK8<true> : aggregateGatherHK8<false>;
        ka<<<gridAg, (unsigned)(o.perToken >> 3), 0, STREAM>>>(projected, q2t.idx, q2t.mask,
          refMaskDev, o.tokenAct, sh.tokens, sh.dense, o.perToken, q1, snProj, out16);
      }
    } else {
      aggregateGatherHK<<<(unsigned)rows, (unsigned)(o.perToken >> 2), 0, STREAM>>>(projected, q2t.idx, q2t.mask,
        refMaskDev, o.tokenAct, sh.tokens, sh.dense, o.perToken, q1, snProj);
    }
    return;
  }
  float* projected = scratch<float>("enc.aggr", qRows * o.perToken);
  {
    const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
    const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, R = part ? (size_t)(ATOM_S1 - ATOM_S0) * sh.queries : qRows;
    linear<float, float>(act + r0 * C, projected + r0 * o.perToken, R, C, o.perToken, E + ".projectAtomFeaturesForAggr");
  }
  // the gather back to token atoms fused into the mean: the gathered tensor was atoms x 768 floats
  // a sample, written and read again every step (96 MB at 261 tokens and five samples)
  size_t rows = (size_t)sh.tokens * NS;
  o.tokenAct = scratch<float>(E + ".tokenAct", rows * o.perToken);
  if ((o.perToken & 3) == 0 && (o.perToken >> 2) <= 1024) {
    aggregateGatherK<<<(unsigned)rows, (unsigned)(o.perToken >> 2), 0, STREAM>>>(projected, q2t.idx, q2t.mask,
      refMaskDev, o.tokenAct, rows, sh.tokens, sh.dense, o.perToken, q1, snProj);
  } else {
    size_t aggrWork = (o.perToken & 3) == 0 ? rows * (o.perToken >> 2) : rows * o.perToken;
    aggregateGatherK<<<blocks(aggrWork), 256, 0, STREAM>>>(projected, q2t.idx, q2t.mask,
      refMaskDev, o.tokenAct, rows, sh.tokens, sh.dense, o.perToken, q1, snProj);
  }
}
inline EncoderOut atomEncoder(const std::string& E, const std::string& refPrefix, const float* trunkSingle,
                              const float* trunkPair, const float* atomPositions) {
  EncoderOut o = prepareEncoder(E, refPrefix, trunkSingle, trunkPair);
  encoderStep(E, o, atomPositions);
  return o;
}

// target_feat: [aatype one-hot 31 | profile 31 | deletion mean | atom features 384]
__global__ void targetFeatK(const int* aatype, const float* profile, const float* delMean, const float* atom,
                            float* out, int tokens) {
  int width = 31 * 2 + 1 + 384;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * width) return;
  int token = (int)(t / width), c = (int)(t % width);
  float v;
  if (c < 31) v = aatype[token] == c ? 1.f : 0.f;
  else if (c < 62) v = profile[token * 31 + (c - 31)];
  else if (c == 62) v = delMean[token];
  else v = atom[(size_t)token * 384 + (c - 63)];
  out[t] = v;
}
// boltz2's target_feat: the atom encoder's 384 columns PLUS six bias-free projections (restype,
// [profile | deletion mean], mol type, cyclic, method = x-ray, modified), a sum rather than AF3's
// concatenation
__global__ void targetFeatSumK(float* tf, const int* aatype, const float* profile, const float* delMean,
                               const int* isDna, const int* isRna, const int* isLigand, const int* isModified,
                               const float* wRes, const float* wProf, const float* wMol, const float* wMethod,
                               const float* wMod, const float* dnRes, const float* dnProf, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  float v = 0;
  int a = aatype[token];
  if (a >= 0 && a < 31) v += wRes[a * C + c];
  for (int k = 0; k < 31; ++k) v += profile[token * 31 + k] * wProf[k * C + c];
  v += delMean[token] * wProf[31 * C + c];
  // Boltz's DN, the DNA unknown: a DNA token adds DN's column less N's by its class-30 weight (null before the rows)
  if (dnRes && isDna && isDna[token]) v += (a == 30 ? dnRes[c] : 0.f) + profile[token * 31 + 30] * dnProf[c];
  // (a flag the batch does not carry is false everywhere)
  int mol = isLigand && isLigand[token] ? 3 : isRna && isRna[token] ? 2 : isDna && isDna[token] ? 1 : 0;
  v += wMol[mol * C + c];
  v += wMethod[1 * C + c];                      // x-ray diffraction, the default method
  v += wMod[(isModified && isModified[token] ? 1 : 0) * C + c];
  tf[t] += v;                                   // cyclic: no cyclic chains, so its term is zero
}
inline const int* flagDev(const std::string& k) { return M.has(k) ? Idev(k) : nullptr; }
// chai-1's token features (af3-any-model model.py, create_target_feat_embedding): one_hot(aatype, 31) W + b
// + [profile (31) | deletion_mean] W' (the ESM2 term is added after, as a GEMM)
// + chai's DX restype (blob revision 3, absent before it) on a DNA token reading the unknown nucleotide (30)
__global__ void chaiTokenFeatK(const int* aatype, const float* profile, const float* delMean, const float* Wt,
                               const float* bt, const float* Wp, const float* dx, const int* isDna, float* out, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  int a = aatype[token];
  float v = bt[c] + (a >= 0 && a < 31 ? Wt[(size_t)a * C + c] : 0.f);
  if (dx && isDna && isDna[token] && a == 30) v += dx[c];
  for (int k = 0; k < 31; ++k) v += profile[(size_t)token * 31 + k] * Wp[(size_t)k * C + c];
  v += delMean[token] * Wp[(size_t)31 * C + c];
  out[t] = v;
}
__global__ void concatColsK(const float* a, const float* b, float* out, size_t rows, int Ca, int Cb) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (Ca + Cb)) return;
  size_t r = t / (Ca + Cb); int c = (int)(t % (Ca + Cb));
  out[t] = c < Ca ? a[r * Ca + c] : b[r * Cb + c - Ca];
}
inline LF_TLS float* TARGET_FEAT_STRUCTURE = nullptr;     // chai-1's second projection: the diffusion module's target_feat
__global__ void gatherEsmRowsK(const float* rows, const int* tokenRow, float* out, int tokens, int E) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * E) return;
  int token = (int)(t / E), r = tokenRow[token];
  out[t] = r < 0 ? 0.f : rows[(size_t)r * E + t % E];
}
inline float* esmEmbeddings(int tokens, int& E) {
  esm2::Tower tw = esm2::tower();
  E = tw.C;
  const int* ids = M.i("esm.ids"); const int* lens = M.i("esm.chainLengths"); size_t chains = M.len("esm.chainLengths");
  size_t total = 0; for (size_t c = 0; c < chains; ++c) total += lens[c];
  float* rows = scratch<float>("esm.rows", std::max<size_t>(1, total) * E);
  size_t row = 0, at = 0;
  std::vector<size_t> rowOf(chains), idsOf(chains);
  for (size_t c = 0; c < chains; ++c) {
    int L = lens[c];
    rowOf[c] = row; idsOf[c] = at;
    // a chain with an earlier chain's sequence (a homo-oligomer's copies) has that chain's rows: the tower is not run again
    size_t same = c;
    for (size_t p = 0; p < c && same == c; ++p)
      if (lens[p] == L && !memcmp(ids + idsOf[p], ids + at, (size_t)(L + 2) * 4)) same = p;
    if (same != c) {
      CK(cudaMemcpyAsync(rows + row * E, rows + rowOf[same] * E, (size_t)L * E * 4, cudaMemcpyDeviceToDevice, STREAM));
    } else {
      int* d = scratch<int>("esm.ids", L + 2);
      CK(cudaMemcpyAsync(d, ids + at, (L + 2) * 4, cudaMemcpyHostToDevice, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      esm2::embedChain(tw, d, L, rows + row * E);
    }
    row += L; at += L + 2;
  }
  float* out = scratch<float>("esm.emb", (size_t)tokens * E);
  gatherEsmRowsK<<<blocks((size_t)tokens * E), 256, 0, STREAM>>>(rows, Idev("esm.tokenRow"), out, tokens, E);
  return out;
}
inline float* buildTargetFeat() {
  int tokens = (int)M.meta("batch.tokens");
  if (M.flag("trunk.dialect.chaiTokenEmbedding")) {
    // s_cat = [pooled atoms (384) | token features (384)]; the trunk's target_feat = s_cat W_trunk and the
    // diffusion module's = s_cat W_structure (SEPARATE_STRUCTURE_TARGET_FEAT)
    const std::string P = "targetFeat.encoder.chaiToken.";
    EncoderOut e = atomEncoder("targetFeat.encoder", "targetFeat.reference", nullptr, nullptr, nullptr);
    int Cp = e.perToken, C = (int)(lenW(P + "tokenFeatureBias"));
    float* feat = scratch<float>("tf.token", (size_t)tokens * C);
    chaiTokenFeatK<<<blocks((size_t)tokens * C), 256, 0, STREAM>>>(Idev("batch.aatype"), Fdev("batch.profile"),
      Fdev("batch.deletionMean"), W(P + "tokenFeatureWeights"), W(P + "tokenFeatureBias"), W(P + "msaProfileWeights"),
      hasW(P + "dx") ? W(P + "dx") : nullptr, flagDev("batch.isDna"), feat,
      tokens, C);
    const float* esm = nullptr; int E = 0;
    if (M.has("batch.esmEmbeddings")) {                       // (a dump's, computed by the reference)
      esm = Fdev("batch.esmEmbeddings"); E = (int)(M.len("batch.esmEmbeddings") / tokens);
    } else {
      // ESM2 3B here (plm/esm2.cuh): each protein chain alone, its rows gathered onto the tokens, zeros elsewhere
      if (!M.has("esm.ids")) { fprintf(stderr, "chai-1 reads ESM2 embeddings: the input has neither them nor esm.ids\n"); lfExit(1); }
      if (!M.has("e/esm2/embed/weights")) { fprintf(stderr, "chai-1 reads ESM2: give af3 --esm-bundle=<a directory holding af3-any-model's lm/esm2.bin.zst>\n"); lfExit(1); }
      esm = esmEmbeddings(tokens, E);
    }
    linear<float, float>(esm, feat, tokens, E, C, P + "esmWeights", false, 1.f);
    releaseScratch({ "esm2.", "esm." });
    float* cat = scratch<float>("tf.cat", (size_t)tokens * (Cp + C));
    concatColsK<<<blocks((size_t)tokens * (Cp + C)), 256, 0, STREAM>>>(e.tokenAct, feat, cat, tokens, Cp, C);
    int out = (int)(lenW(P + "singleProjInTrunk") / (Cp + C));
    float* tf = scratch<float>("targetFeat", (size_t)tokens * out);
    linear<float, float>(cat, tf, tokens, Cp + C, out, P + "singleProjInTrunk");
    {   // kept past the phases' scratch releases: the diffusion reads it after the trunk
      static LF_TLS size_t have = 0;
      size_t need = (size_t)tokens * out;
      if (need > have) { if (TARGET_FEAT_STRUCTURE) CK(cudaFree(TARGET_FEAT_STRUCTURE)); TARGET_FEAT_STRUCTURE = dalloc(need); have = need; }
    }
    linear<float, float>(cat, TARGET_FEAT_STRUCTURE, tokens, Cp + C, out, P + "singleProjInStructure");
    return tf;
  }
  if (M.flag("trunk.dialect.targetFeatAtomOnly")) {
    const std::string S = "targetFeat.encoder.targetFeatSum.";
    if (!hasW(S + "resType")) { fprintf(stderr, "atom-only target_feat without its six summed terms\n"); lfExit(1); }
    EncoderOut e = atomEncoder("targetFeat.encoder", "targetFeat.reference", nullptr, nullptr, nullptr);
    int C = 384;
    float* tf = scratch<float>("targetFeat", (size_t)tokens * C);
    CK(cudaMemcpyAsync(tf, e.tokenAct, (size_t)tokens * C * 4, cudaMemcpyDeviceToDevice, STREAM));
    targetFeatSumK<<<blocks((size_t)tokens * C), 256, 0, STREAM>>>(tf, Idev("batch.aatype"), Fdev("batch.profile"),
      Fdev("batch.deletionMean"), flagDev("batch.isDna"), flagDev("batch.isRna"), flagDev("batch.isLigand"), flagDev("batch.isModified"),
      W(S + "resType"), W(S + "msaProfile"), W(S + "molType"), W(S + "method"), W(S + "modified"),
      hasW(S + "dnResType") ? W(S + "dnResType") : nullptr, hasW(S + "dnMsaProfile") ? W(S + "dnMsaProfile") : nullptr, tokens, C);
    return tf;
  }
  EncoderOut e = atomEncoder("targetFeat.encoder", "targetFeat.reference", nullptr, nullptr, nullptr);
  float* tf = scratch<float>("targetFeat", (size_t)tokens * 447);
  targetFeatK<<<blocks((size_t)tokens * 447), 256, 0, STREAM>>>(Idev("batch.aatype"), Fdev("batch.profile"),
    Fdev("batch.deletionMean"), e.tokenAct, tf, tokens);
  return tf;
}
