// The diffusion head - conditioning, the atom encoder, the 24-block conditioned transformer,
// the atom decoder - and the sampler. Transcribed from cpu/af3/diffusion/diffusion.js
// and diffusion-sampler.js.
#pragma once
#include <cuda/annotated_ptr>
#include "atom.cuh"
#include "sharded.cuh"
#include "upswiglu90.cuh"
#include "denoisegemm90.cuh"

constexpr float SIGMA_DATA = 16.f;

// --host-gap=<bits> (af3.cu), default 13 (bits 1, 4 and 8; bit 2 opt-in); 0 is the order before. 1: the trunk's two end looks read once the diffusion's
// preparation is queued, the releases between them stream-ordered (AF3_PREP_STREAM_ALL's default), the contacts and the
// atom tables on host pool workers; 2: the host pool's workers below the launching thread's priority; 4: the workers
// that wait for the contacts' and the confidence heads' copies sleep on their events instead of polling; 8: the host
// pool's workers started behind the diffusion
inline LF_TLS int HOST_GAP = 13;

// features2d = [trunk pair (Cz) | relative one-hot (139)] per pair; one-hot built in place
// (pair rows p0 .. p0 + rows; out holds just those rows)
__global__ void pairFeaturesK(const float* trunkPair, const int* residueIndex, const int* tokenIndex,
                              const int* asymId, const int* entityId, const int* symId, float* out, int n,
                              int Cz, int maxIdx, int maxChain, size_t p0, size_t rows) {
  int rel = (2 * maxIdx + 2) * 2 + 1 + (2 * maxChain + 2), width = Cz + rel;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * width) return;
  int c = (int)(t % width); size_t ij = p0 + t / width; int i = (int)(ij / n), j = (int)(ij % n);
  if (c < Cz) { out[t] = trunkPair[ij * Cz + c]; return; }
  int k = c - Cz, positionBins = 2 * maxIdx + 2;
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
  int c0 = sameChain ? clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1;
  bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
  int c1 = positionBins + (sameResidue ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
  int c2 = positionBins * 2;
  int c3 = positionBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
  out[t] = (k == c0 || k == c1 || k == c3 || (k == c2 && sameEntity)) ? 1.f : 0.f;
}
__global__ void concatK(const float* a, int wa, const float* b, int wb, float* out, int rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int w = wa + wb;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  out[t] = c < wa ? a[(size_t)r * wa + c] : b[(size_t)r * wb + (c - wa)];
}
// out[r] = [a[r] | b[r]] with zero columns at p0 and p1 (-1: none) of the padded row
__global__ void concatPadK(const float* a, int wa, const float* b, int wb, float* out, int rows, int p0, int p1) {
  int w = wa + wb + (p0 >= 0) + (p1 >= 0);
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  if (c == p0 || c == p1) { out[t] = 0.f; return; }
  int src = c - (p0 >= 0 && c > p0) - (p1 >= 0 && c > p1);
  out[t] = src < wa ? a[(size_t)r * wa + src] : b[(size_t)r * wb + (src - wa)];
}
__global__ void addVectorK(float* x, const float* v, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t < rows * C) x[t] += v[t % C];
}

// The plain gated transition used by the conditioning: LN (scale, offset), SwiGLU, project.
// (in row chunks: at 2088 tokens the pair's wide intermediate alone was 8.9 GB)
inline void plainTransition(float* x, size_t rows, int C, int factor, const std::string& P, bool useHalf = false) {
  int I = C * factor;
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / (2 * I)));
  if (useHalf) {
    const float* sc = W(P + ".ffwLayerNormScale");
    const float* off = Wopt(P + ".ffwLayerNormOffset");
    float* xnF = off ? nullptr : scratch<float>("pt.xn", per * C);
    half* xnH = scratch<half>("pt.xnH", per * C);
    half* wideH = scratch<half>("pt.wideH", per * 2 * I);
    half* gatedH = scratch<half>("pt.gatedH", per * I);
    for (size_t r0 = 0; r0 < rows; r0 += per) {
      size_t r = std::min(per, rows - r0);
      if (off) {
        launchLayerNorm<float, half>(x + r0 * C, xnH, r, C, sc, off);
      } else {
        layerNormSlow(x + r0 * C, xnF, r, C, sc, nullptr);
        size_t nEl = r * C;
        size_t nh = ((nEl & 3) == 0 && (((uintptr_t)xnF & 15) == 0) && (((uintptr_t)xnH & 7) == 0)) ? (nEl >> 2) : nEl;
        toHalfK<<<blocks(nh), 256, 0, STREAM>>>(xnF, xnH, nEl);
      }
      linear<half, half>(xnH, wideH, r, C, 2 * I, P + ".ffwTransition1");
      swiglu<half>(wideH, gatedH, r, I);
      linear<half, float>(gatedH, x + r0 * C, r, I, C, P + ".ffwTransition2", false, 1.f);
    }
    return;
  }
  float* xn = scratch<float>("pt.xn", per * C);
  float* wide = scratch<float>("pt.wide", per * 2 * I);
  float* gated = scratch<float>("pt.gated", per * I);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    layerNormSlow(x + r0 * C, xn, r, C, W(P + ".ffwLayerNormScale"), Wopt(P + ".ffwLayerNormOffset"));
    linear<float, float>(xn, wide, r, C, 2 * I, P + ".ffwTransition1");
    swiglu<float>(wide, gated, r, I);
    linear<float, float>(gated, x + r0 * C, r, I, C, P + ".ffwTransition2", false, 1.f);
  }
}

inline LF_TLS bool DIFF_HALF = false;     // the denoiser's transformer in f16 (set by --fast)
struct Conditioning { float *single, *pair; };
// Everything in the conditioning but the noise term is the same at every step; the pair is
// computed once and the single's noise-free part kept, so a step adds one projection.
struct DiffusionCache { bool ready = false; float *pair, *singleBase; };
inline LF_TLS DiffusionCache DCACHE;

// The step's noise level lives in device memory, so a captured step reads the current one.
inline LF_TLS float* noiseParams = nullptr;
__global__ void fourierK(const float* params, const float* w, const float* b, float* out, int nc) {
  int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= nc) return;
  float tr = 0.25f * logf(params[0] / 16.f);
  out[k] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
__global__ void fourierBatchK(const float* levels, const float* w, const float* b, float* out, int nc, int S) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t >= (size_t)S * nc) return;
  int k = (int)(t % nc), s = (int)(t / nc);
  float tr = 0.25f * logf(levels[s] / 16.f);
  out[t] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
// out[s][i][c] = base[i][c] + v[s][c]
__global__ void baseplusK(const float* __restrict__ base, const float* __restrict__ v, float* __restrict__ out, int S, int n, int C, bool vectorized) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (vectorized) {
    int c4 = C >> 2;
    size_t n4 = (size_t)S * n * c4;
    if (t >= n4) return;
    size_t si = t / (size_t)c4;
    int col4 = (int)(t - si * (size_t)c4);
    int s = (int)(si / (size_t)n), i = (int)(si - (size_t)s * n);
    float4 bv = __ldg(reinterpret_cast<const float4*>(base) + (size_t)i * c4 + col4);
    float4 vv = __ldg(reinterpret_cast<const float4*>(v) + (size_t)s * c4 + col4);
    reinterpret_cast<float4*>(out)[t] = make_float4(bv.x + vv.x, bv.y + vv.y, bv.z + vv.z, bv.w + vv.w);
    return;
  }
  if (t >= (size_t)S * n * C) return;
  int c = (int)(t % C); size_t si = t / C; int s = (int)(si / n), i = (int)(si % n);
  out[t] = base[(size_t)i * C + c] + v[(size_t)s * C + c];
}
inline void launchBasePlus(const float* base, const float* v, float* out, int S, int n, int C) {
  bool vectorized = (C & 3) == 0 && (((uintptr_t)base | (uintptr_t)v | (uintptr_t)out) & 15) == 0;
  size_t count = (size_t)S * n * (vectorized ? C / 4 : C);
  baseplusK<<<blocks(count), 256, 0, STREAM>>>(base, v, out, S, n, C, vectorized);
}
inline void setNoise(float noiseLevel) {
  static LF_TLS float* pinned = nullptr;
  if (!noiseParams) { noiseParams = dalloc(4); CK(cudaMallocHost(&pinned, 16)); }
  pinned[0] = noiseLevel;
  CK(cudaMemcpyAsync(noiseParams, pinned, 4, cudaMemcpyHostToDevice, STREAM));
}
// Set by a streamed preparation (prepareDiffusion, a card short of room): the conditioning pair is not
// kept - each chunk of its rows, once transitioned, is handed here and dropped.
inline std::function<void(const float*, size_t, size_t)> PAIR_CHUNK_SINK;
// chai-1's diffusion pair input beside the trunk pair, rows [p0, p0 + r): its STRUCTURE token-pair features
// (chai-lab chai1.py, token_pair_structure_input_feats), the 163 generator columns through the structure half of
// its projection - docking (class 5: none), relative chain (the dense sym-id rank, 2 +- 2, or 5 across entities),
// relative entity (the dense entity rank, 1 +- 1), the residue and token separations (as the trunk's), the two
// restraints at their masked column - plus a bond term from the declared-bond matrix (declaredBondMatrix)
__global__ void chaiStructurePairK(const float* __restrict__ trunkPair, int Czt, const int* __restrict__ residueIndex,
                                   const int* __restrict__ tokenIndex, const int* __restrict__ asymId,
                                   const int* __restrict__ entityRank, const int* __restrict__ symRank,
                                   const float* __restrict__ Wp, const float* __restrict__ bias,
                                   const float* __restrict__ bonds, const float* __restrict__ Wb,
                                   float* __restrict__ out, int n, int Cz, size_t p0, size_t r) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int width = Czt + Cz;
  auto clip = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
  if ((Czt & 3) == 0 && (Cz & 3) == 0) {
    size_t width4 = (size_t)(width >> 2);
    if (t >= r * width4) return;
    int c = (int)(t % width4) << 2; size_t row = t / width4; size_t ij = p0 + row;
    if (c < Czt) {
      *(float4*)(out + (t << 2)) = __ldg(reinterpret_cast<const float4*>(trunkPair + ij * Czt + c));
      return;
    }
    c -= Czt;
    int i = (int)(ij / n), j = (int)(ij % n);
    int ai = __ldg(asymId + i), aj = __ldg(asymId + j);
    int ri = __ldg(residueIndex + i), rj = __ldg(residueIndex + j);
    bool sameChain = ai == aj;
    int rss = sameChain ? clip(ri - rj + 33, 0, 65) : 66;
    int rts = sameChain && ri == rj ? clip(__ldg(tokenIndex + i) - __ldg(tokenIndex + j) + 32, 0, 65) : 66;
    int relEntity = __ldg(entityRank + i) - __ldg(entityRank + j);
    int rchain = relEntity != 0 ? 5 : clip(__ldg(symRank + i) - __ldg(symRank + j) + 2, 0, 4);
    int rent = clip(relEntity + 1, 0, 2);
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 w5 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)5 * Cz + c));
    float4 w155 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)155 * Cz + c));
    float4 w162 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)162 * Cz + c));
    float4 wc = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(6 + rchain) * Cz + c));
    float4 we = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(12 + rent) * Cz + c));
    float4 wrs = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(15 + rss) * Cz + c));
    float4 wrt = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(82 + rts) * Cz + c));
    float4 v = make_float4(b4.x + w5.x + w155.x + w162.x + wc.x + we.x + wrs.x + wrt.x,
                           b4.y + w5.y + w155.y + w162.y + wc.y + we.y + wrs.y + wrt.y,
                           b4.z + w5.z + w155.z + w162.z + wc.z + we.z + wrs.z + wrt.z,
                           b4.w + w5.w + w155.w + w162.w + wc.w + we.w + wrs.w + wrt.w);
    if (bonds) {
      float bnd = __ldg(bonds + ij);
      float4 wb4 = __ldg(reinterpret_cast<const float4*>(Wb + c));
      v.x += bnd * wb4.x; v.y += bnd * wb4.y; v.z += bnd * wb4.z; v.w += bnd * wb4.w;
    }
    *(float4*)(out + (t << 2)) = v;
    return;
  }
  if (t >= r * width) return;
  int c = (int)(t % width); size_t row = t / width; size_t ij = p0 + row;
  if (c < Czt) { out[t] = trunkPair[ij * Czt + c]; return; }
  c -= Czt;
  int i = (int)(ij / n), j = (int)(ij % n);
  bool sameChain = asymId[i] == asymId[j];
  int rss = sameChain ? clip(residueIndex[i] - residueIndex[j] + 33, 0, 65) : 66;
  int rts = sameChain && residueIndex[i] == residueIndex[j] ? clip(tokenIndex[i] - tokenIndex[j] + 32, 0, 65) : 66;
  int relEntity = entityRank[i] - entityRank[j];
  int rchain = relEntity != 0 ? 5 : clip(symRank[i] - symRank[j] + 2, 0, 4);
  int rent = clip(relEntity + 1, 0, 2);
  float v = bias[c] + Wp[(size_t)5 * Cz + c] + Wp[(size_t)155 * Cz + c] + Wp[(size_t)162 * Cz + c]
          + Wp[(size_t)(6 + rchain) * Cz + c] + Wp[(size_t)(12 + rent) * Cz + c] + Wp[(size_t)(15 + rss) * Cz + c]
          + Wp[(size_t)(82 + rts) * Cz + c];
  if (bonds) v += bonds[ij] * Wb[c];
  out[t] = v;
}
// a dense rank of a per-token id (torch.unique(..., return_inverse=True)), uploaded once per input
inline const int* denseRank(const std::string& key) {
  static LF_TLS std::map<std::string, std::pair<int, int*>> cache;
  const int* host = M.i(key); size_t n = M.len(key); const int seg = M.at(key).seg;
  auto it = cache.find(key);
  if (it != cache.end() && it->second.first == seg) return it->second.second;
  std::vector<int> sorted(host, host + n); std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  std::vector<int> rank(n);
  for (size_t k = 0; k < n; ++k) rank[k] = (int)(std::lower_bound(sorted.begin(), sorted.end(), host[k]) - sorted.begin());
  int* d = (int*)upload((const float*)rank.data(), n);
  if (it != cache.end()) CK(cudaFree(it->second.second));
  cache[key] = { seg, d };
  return d;
}
// chai-1 closes both conditioning tracks with an affine LayerNorm (af3-any-model diffusion_head.py), and has no
// LayerNorm before the single conditioning's projection into the token transformer (it would undo that one)
inline void pairFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels");
  layerNormSlow(x, x, rows, Cz, W(P + ".pairCondFinalNormScale"), W(P + ".pairCondFinalNormOffset"));
}
inline void singleFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  if (!hasW(P + ".singleCondFinalNormScale")) return;
  int Cs = (int)M.meta(P + ".seqChannels");
  layerNormSlow(x, x, rows, Cs, W(P + ".singleCondFinalNormScale"), W(P + ".singleCondFinalNormOffset"));
}
inline void singleCondEmbeddingNorm(const float* in, float* out, size_t rows, int Cs) {
  if (!hasW("diffusion.singleCondEmbeddingNormScale")) {     // chai
    CK(cudaMemcpyAsync(out, in, rows * Cs * 4, cudaMemcpyDeviceToDevice, STREAM)); return;
  }
  layerNormSlow(in, out, rows, Cs, W("diffusion.singleCondEmbeddingNormScale"), Wopt("diffusion.singleCondEmbeddingNormOffset"));
}
// Bit-exact fusion of pairRowsF32K(bf16->f32) + pairFeaturesK(rel=139) + layerNormSlowK<0>(width=267):
// reads bf16 trunkPair directly (1 warp/pair) and writes normalized f2n[rows, 267], eliminating trunkRows + f2 round-trips.
template <class PT>
__global__ void __launch_bounds__(256, 6)
pairCondLnFusedK(const PT* __restrict__ trunkPair16,
                 const int* __restrict__ residueIndex, const int* __restrict__ tokenIndex,
                 const int* __restrict__ asymId, const int* __restrict__ entityId, const int* __restrict__ symId,
                 const float* __restrict__ scale, const float* __restrict__ offset,
                 float* __restrict__ out, int n, int width, size_t p0, size_t rows) {
  constexpr int Cz = 128, maxIdx = 32, maxChain = 2, posBins = 66;
  const int lane = threadIdx.x & 31;
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const size_t ij = p0 + row;
  int c0 = 0, c1 = 0, c2 = 0, c3 = 0, se0 = 0;
  if (lane == 0) {
    int i = (int)(ij / n), j = (int)(ij - (size_t)i * n);
    auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
    se0 = sameEntity ? 1 : 0;
    c0 = sameChain ? clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1;
    bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
    c1 = posBins + (sameResidue ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
    c2 = posBins * 2;
    c3 = posBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
  }
  c0 = __shfl_sync(~0u, c0, 0); c1 = __shfl_sync(~0u, c1, 0);
  c2 = __shfl_sync(~0u, c2, 0); c3 = __shfl_sync(~0u, c3, 0);
  int se = __shfl_sync(~0u, se0, 0);
  const PT* src = trunkPair16 + ij * Cz;
  float xv[4], s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { xv[k] = toF(pairLdg(src + lane + k * 32)); s += xv[k]; }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    if (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) s += 1.f;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s / width;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    float x = (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) ? 1.f : 0.f;
    float d = x - mean; v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / width + 1e-5f);
  float* y = out + row * width;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int c = lane + k * 32;
    y[c] = (xv[k] - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
  }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    float x = (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) ? 1.f : 0.f;
    y[c] = (x - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
  }
}
inline LF_TLS bool PAIR_MEGA_SKIP = false;
inline Conditioning diffusionConditioning(const float* trunkSingle, const float* trunkPair,
                                          const float* targetFeat, float noiseLevel, int n, bool baseOnly = false) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".seqChannels");
  int Czt = (int)M.meta(P + ".trunkPairChannels"), Cst = (int)M.meta(P + ".trunkSingleChannels");
  int F = (int)M.meta(P + ".targetFeatWidth"), rel = (int)M.meta(P + ".relativeWidth");
  size_t pairs = (size_t)n * n;
  if (!DCACHE.ready) {
    if (PAIR_MEGA_SKIP) {
      DCACHE.pair = nullptr;
    } else {
    // [trunk pair | relative one-hot] under AF3; the relative encoding projected to the pair width
    // first under some (relpeProjection); and the trunk pair LayerNormed and projected too, both
    // halves Cz wide (zTrunkProjection - OpenDDE, protenix2): three ways into one LayerNorm
    bool split = hasW(P + ".zTrunkProjection"), relpe = !split && hasW(P + ".relpeProjection");
    const bool chai = M.flag("trunk.dialect.chaiDiffusionConditioning");
    int width = chai ? Czt + Cz : split ? 2 * Cz : relpe ? Czt + Cz : Czt + rel;
    // the pair features, normalised and projected in row chunks (whole, they were 9.3 GB at 2088)
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / std::max(width, rel + Czt)));
    float* f2n = scratch<float>("dc.f2n", per * width);
    const bool streamed = (bool)PAIR_CHUNK_SINK;
    DCACHE.pair = streamed ? nullptr : scratch<float>("dc.pair", pairs * Cz);
    float* chunk = streamed ? scratch<float>("dc.pairChunk", per * Cz) : nullptr;
    // a trunk pair parked in host memory (af3.cu, a card short of room) is read a chunk of rows at a time:
    // each chunk copied up, and `trunkPair` a base the chunk's own row offsets land inside
    const bool fromHost = streamed && !trunkPair;
    if (fromHost && !PARK_HOST) { fprintf(stderr, "the conditioning has no trunk pair\n"); lfExit(1); }
    // ...and a bf16 one (DIFF_PAIR16: the trunk's, or OpenDDE's structural pair), parked or on the device, is widened a
    // chunk of rows at a time
    if (DIFF_PAIR16 && !streamed) { fprintf(stderr, "the conditioning reads a bf16 trunk pair only streamed\n"); lfExit(1); }
    const bool rows16 = streamed && DIFF_PAIR16;
    const zs::T* dev16 = rows16 && trunkPair ? reinterpret_cast<const zs::T*>(trunkPair) : nullptr;
    static const bool pairCondFused = !(getenv("AF3_PAIR_COND_FUSED") && !atoi(getenv("AF3_PAIR_COND_FUSED")));
    const bool fusedCond = pairCondFused && rows16 && dev16 && !chai && !split && !relpe && Czt == 128 && rel == 139 && width == 267;
    float* f2 = fusedCond ? nullptr : scratch<float>("dc.f2", per * width);
    float* trunkRows = (!fusedCond && (fromHost || rows16)) ? scratch<float>("dc.trunkRows", per * Czt) : nullptr;
    zs::T* stage16 = rows16 && fromHost ? scratch<zs::T>("dc.trunkRows16", per * Czt) : nullptr;
    // (several GPUs on a sharded pair: this rank's rows only, sh::DLO..; streamed, off the bf16 slab's base)
    const size_t pBeg = sh::DLO >= 0 ? (size_t)sh::DLO * n : 0, pEnd = sh::DLO >= 0 ? pBeg + (size_t)sh::DROWS * n : pairs;
    if (sh::DLO >= 0 && !rows16) { fprintf(stderr, "a sharded pair's conditioning is streamed off its bf16 rows\n"); lfExit(1); }
    const size_t hostBase = sh::DLO >= 0 ? pBeg : 0;   // (a sharded rank parks its own rows alone, from its first)
    for (size_t p0 = pBeg; p0 < pEnd; p0 += per) {
      size_t r = std::min(per, pEnd - p0);
      if (fusedCond) {
        WITH_P16(pairCondLnFusedK<PT><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
          reinterpret_cast<const PT*>(dev16), Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"),
          Idev("batch.features.asymId"), Idev("batch.features.entityId"), Idev("batch.features.symId"),
          W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"),
          f2n, n, width, p0, r));
      } else {
        if (rows16) {
          const zs::T* src = dev16 ? dev16 + p0 * Czt : stage16;
          if (!dev16) CK(cudaMemcpyAsync(stage16, reinterpret_cast<const zs::T*>(PARK_HOST) + (p0 - hostBase) * Czt, r * Czt * 2,
                                         cudaMemcpyHostToDevice, STREAM));
          WITH_P16(pairRowsF32K<PT><<<blocks(r * Czt), 256, 0, STREAM>>>(reinterpret_cast<const PT*>(src), trunkRows, r * Czt));
          trunkPair = trunkRows - p0 * Czt;
        } else if (fromHost) {
          CK(cudaMemcpyAsync(trunkRows, PARK_HOST + (p0 - hostBase) * Czt, r * Czt * 4, cudaMemcpyHostToDevice, STREAM));
          trunkPair = trunkRows - p0 * Czt;
        }
        auto features = [&](float* outRows, int trunkWidth) {
          pairFeaturesK<<<blocks(r * (trunkWidth + rel)), 256, 0, STREAM>>>(trunkPair, Idev("batch.features.residueIndex"),
            Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), Idev("batch.features.entityId"),
            Idev("batch.features.symId"), outRows, n, trunkWidth, 32, 2, p0, r);
        };
        if (chai) {
          chaiStructurePairK<<<blocks(((Czt & 3) == 0 && (Cz & 3) == 0) ? (r * (width >> 2)) : (r * width)), 256, 0, STREAM>>>(trunkPair, Czt, Idev("batch.features.residueIndex"),
            Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), denseRank("batch.features.entityId"),
            denseRank("batch.features.symId"), W(P + ".structurePairWeights"), W(P + ".structurePairBias"),
            M.has("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") : nullptr, W(P + ".structureBondWeights"), f2, n, Cz, p0, r);
          // ...and a job's pocket and contact constraints, through the structure half's restraint rows 149..162
          ConstraintTable ct = chai1ConstraintTable("chai.structure", P + ".structurePairWeights", 149, Cz);
          if (ct.table != nullptr)
            addConstraintRowsK<<<blocks(r * Cz), 256, 0, STREAM>>>(f2, ct.index, ct.table, p0, r, width, Czt, Cz);
        } else if (!split && !relpe) features(f2, Czt);
        else {
          float* relRows = scratch<float>("dc.rel", per * rel);
          features(relRows, 0);                              // the one-hot alone
          float* relProj = scratch<float>("dc.relProj", per * Cz);
          linear<float, float>(relRows, relProj, r, rel, Cz, P + ".relpeProjection");
          const float* first = trunkPair + p0 * Czt; int firstWidth = Czt;
          if (split) {
            float* tln = scratch<float>("dc.tln", per * Czt);
            layerNormSlow(trunkPair + p0 * Czt, tln, r, Czt, W(P + ".zTrunkNormScale"), Wopt(P + ".zTrunkNormOffset"));
            float* tproj = scratch<float>("dc.tproj", per * Cz);
            linear<float, float>(tln, tproj, r, Czt, Cz, P + ".zTrunkProjection");
            first = tproj; firstWidth = Cz;
          }
          concatK<<<blocks(r * width), 256, 0, STREAM>>>(first, firstWidth, relProj, Cz, f2, (int)r);
        }
        layerNormSlow(f2, f2n, r, width, W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"));
      }
      linear<float, float>(f2n, streamed ? chunk : DCACHE.pair + p0 * Cz, r, width, Cz, P + ".pairCondInitialProjection");
      if (!streamed) continue;
      // (the transitions are row-wise, so a chunk's rows are final once they have run)
      for (int k = 0; k < 2; ++k) plainTransition(chunk, r, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(chunk, r);
      PAIR_CHUNK_SINK(chunk, p0, r);
    }
    if (!streamed) {
      for (int k = 0; k < 2; ++k) plainTransition(DCACHE.pair, pairs, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(DCACHE.pair, pairs);
    }
    } // !PAIR_MEGA_SKIP
    // [trunk single | target_feat]; the openfold3 lineage pads two always-zero columns (unknown DNA,
    // after the restype and the profile blocks) - free before a linear, not before this LayerNorm
    bool pad = M.flag("trunk.dialect.padSingleCondUnknownDna");
    int sw = Cst + F + (pad ? 2 : 0);
    if (lenW(P + ".singleCondInitialNormScale") != (size_t)sw) {
      fprintf(stderr, "single conditioning: the LayerNorm is %zu wide, the features %d\n", lenW(P + ".singleCondInitialNormScale"), sw); lfExit(1);
    }
    float* f1 = scratch<float>("dc.f1", (size_t)n * sw);
    concatPadK<<<blocks((size_t)n * sw), 256, 0, STREAM>>>(trunkSingle, Cst, targetFeat, F, f1, n,
                                                          pad ? Cst + 31 : -1, pad ? Cst + 63 : -1);
    float* f1n = scratch<float>("dc.f1n", (size_t)n * sw);
    layerNormSlow(f1, f1n, n, sw, W(P + ".singleCondInitialNormScale"), Wopt(P + ".singleCondInitialNormOffset"));
    DCACHE.singleBase = scratch<float>("dc.singleBase", (size_t)n * Cs);
    linear<float, float>(f1n, DCACHE.singleBase, n, sw, Cs, P + ".singleCondInitialProjection");
    if (hasW(P + ".singleCondInitialProjectionBias"))
      addVectorK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, W(P + ".singleCondInitialProjectionBias"), n, Cs);
    DCACHE.ready = true;
  }
  if (baseOnly) return { nullptr, DCACHE.pair };   // (CODEX/PLUMB 2ed746de: skip dead Fourier/single work during prep)
  // the Fourier noise embedding, on the device off the step's noise level (a graph replays it)
  size_t nc = lenW(P + ".fourierWeight");
  float* e = scratch<float>("dc.emb", nc);
  fourierK<<<blocks(nc), 256, 0, STREAM>>>(noiseParams, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc);
  float* en = scratch<float>("dc.embn", nc);
  layerNormSlow(e, en, 1, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  float* proj = scratch<float>("dc.noiseproj", Cs);
  linear<float, float>(en, proj, 1, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  float* single = scratch<float>("dc.single", (size_t)n * Cs);
  launchBasePlus(DCACHE.singleBase, proj, single, 1, n, Cs);
  for (int k = 0; k < 2; ++k) plainTransition(single, n, Cs, 2, P + ".singleTransitions." + std::to_string(k));
  singleFinalNorm(single, n);
  return { single, DCACHE.pair };
}

// ---------------------------------------------------------------- the transformer

// LN without affine, two-pass variance, to T
template <class TO>
__global__ void __launch_bounds__(256, 8)
layerNormPlainK(const float* __restrict__ in, TO* __restrict__ out, size_t rows, int C) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = fromF<TO>((x[c] - mean) * inv);
}
// [LN0(x) | 1] and [x | 1], rows of C+1: the inputs of the two conditioning GEMMs
// cuBLAS's kernel choice moves with the ROW count, not just the shape: 68 rows computed as 80 run the
// N = 768 projections 6.7 -> 5.1 us, 261 as 272 the N = 3072 ones 14.6 -> 12.1, and a multiple of 16
// was neutral at every other size measured (150, 522, 1044) - so the transformer's GEMMs run on the
// row count rounded up to 16 (a fixed rule, not a timed one: the kernel picked must not depend on a
// run's timing, or neither would the output). The padding rows compute values nobody reads.
inline size_t padRows16(size_t M) { return (M + 15) / 16 * 16; }
// a scratch buffer's padding rows zeroed when first seen (finite values in, finite out)
inline void zeroOnce(void* p, size_t bytes) {
  static LF_TLS std::map<void*, size_t> seen;
  auto it = seen.find(p);
  if (it != seen.end() && it->second >= bytes) return;
  CK(cudaMemsetAsync(p, 0, bytes, STREAM)); seen[p] = bytes;
}
template <class TO>
__global__ void __launch_bounds__(256, 6)
layerNormPlainOnesK(const float* __restrict__ in, TO* __restrict__ outNorm, TO* __restrict__ outRaw, size_t rows, int C, int Ca) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  size_t base = row * Ca;
  if (C == 384) {
    float xv[12], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k) { xv[k] = x[lane + k * 32]; s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 384;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 384 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + k * 32;
      outNorm[base + c] = fromF<TO>((xv[k] - mean) * inv);
      outRaw[base + c] = fromF<TO>(xv[k]);
    }
    for (int c = 384 + lane; c < Ca; c += 32) {
      float one = c == 384 ? 1.f : 0.f;
      outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) { outNorm[base + c] = fromF<TO>((x[c] - mean) * inv); outRaw[base + c] = fromF<TO>(x[c]); }
  for (int c = C + lane; c < Ca; c += 32) {
    float one = c == C ? 1.f : 0.f;
    outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
  }
}
template <class T>
__global__ void addQBiasTK(T* qkvg, const float* b, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t k = (t / Wd) * 4 * Wd + (t % Wd);
  qkvg[k] = fromF<T>(toF(qkvg[k]) + b[t % Wd]);
}
template <class T>
__global__ void tokenSoftmaxTK(const float* logits, const float* pairLogits, const float* mask, T* P, int n, float scale) {
  size_t rowId = blockIdx.x;
  const float* L = logits + rowId * n; const float* B = pairLogits + rowId * n;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) s += expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    P[rowId * n + j] = fromF<T>(expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx) * inv);
}
template <class T>
__global__ void gateTK(T* o, const T* qkvg, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  o[t] = fromF<T>(toF(o[t]) * sigm(toF(qkvg[i * 4 * Wd + 3 * Wd + c])));
}
// sigmoid(scale) * LN(x) + shift with scale/shift read at a row stride (a column slice), to T
template <class TO, bool RAW = false>
__global__ void adaLnStridedTK(const float* x, const float* scale, const float* shift, int ld, TO* out,
                               size_t rows, int C) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + ADA_EPS);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(ADA(scale[row * ld + c]) * ((xr[c] - mean) * inv) + shift[row * ld + c]);
}
// One row a block: act += y * sigmoid(gate) (if y), then out = sigmoid(scale) * LN(act) + shift,
// scale/shift/gate read at their row strides. Fuses a residual add with the next adaptive LN.
template <class TO, bool RAW = false>
__global__ void gatedAddAdaLnK(float* act, const float* y, const float* gate, int ldg, const float* scale,
                               const float* shift, int lds, TO* out, int C, int period, bool noRes = false,
                               const float* scale2 = nullptr, const float* shift2 = nullptr, TO* out2 = nullptr,
                               const float* y2 = nullptr, const float* gate2 = nullptr) {
  extern __shared__ float row[];
  __shared__ float red[32];
  size_t r = blockIdx.x, pr = r % period;
  float* a = act + r * C;
  float s = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = a[c];
    if (y) {
      float u = v + y[r * C + c] * sigm(gate[pr * ldg + c]);
      if (y2) u += y2[r * C + c] * sigm(gate2[pr * ldg + c]);
      a[c] = u;
      if (!noRes) v = u;
    }
    row[c] = v; s += v;
  }
  auto blockSum = [&](float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x / 32); ++w) t += red[w];
    return t;
  };
  float mean = blockSum(s) / C, v = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) { float d = row[c] - mean; v += d * d; }
  float inv = rsqrtf(blockSum(v) / C + ADA_EPS);
  if (!out) return;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float n = (row[c] - mean) * inv;
    out[r * C + c] = fromF<TO>(ADA(scale[pr * lds + c]) * n + shift[pr * lds + c]);
    if (out2) out2[r * C + c] = fromF<TO>(ADA(scale2[pr * lds + c]) * n + shift2[pr * lds + c]);
  }
}
// The same, a warp per row with float4 loads (C a multiple of 128): 68 rows of 768 are too
// few for a block each to pay for its two block-wide reductions.
template <class TO, bool RAW = false, int V = 6>
__global__ void gatedAddAdaLnWarpK(float* act, const float* y, const float* gate, int ldg, const float* scale,
                                   const float* shift, int lds, TO* out, int rows, int C) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= rows) return;
  float4* a = (float4*)(act + (size_t)r * C);
  float4 v[V];
  float s = 0;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    int c4 = lane + k * 32;
    float4 x = a[c4];
    if (y) {
      float4 yy = ((const float4*)(y + (size_t)r * C))[c4];
      float4 g = ((const float4*)(gate + (size_t)r * ldg))[c4];
      x.x += yy.x * sigm(g.x); x.y += yy.y * sigm(g.y); x.z += yy.z * sigm(g.z); x.w += yy.w * sigm(g.w);
      a[c4] = x;
    }
    v[k] = x; s += x.x + x.y + x.z + x.w;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, q = 0;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    float dx = v[k].x - mean, dy = v[k].y - mean, dz = v[k].z - mean, dw = v[k].w - mean;
    q += dx * dx + dy * dy + dz * dz + dw * dw;
  }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  float inv = rsqrtf(q / C + ADA_EPS);
  if (!out) return;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    int c = (lane + k * 32) * 4;
    float4 sc = *(const float4*)(scale + (size_t)r * lds + c), sh = *(const float4*)(shift + (size_t)r * lds + c);
    TO* o = out + (size_t)r * C + c;
    o[0] = fromF<TO>(ADA(sc.x) * ((v[k].x - mean) * inv) + sh.x);
    o[1] = fromF<TO>(ADA(sc.y) * ((v[k].y - mean) * inv) + sh.y);
    o[2] = fromF<TO>(ADA(sc.z) * ((v[k].z - mean) * inv) + sh.z);
    o[3] = fromF<TO>(ADA(sc.w) * ((v[k].w - mean) * inv) + sh.w);
  }
}
// A block a row, one float4 a thread (C/4 threads), the row held in registers. TI: y, gate,
// scale and shift (f16 on the fast path - half the bytes of a kernel that is all bytes).
// (E8: the 768-wide f16 form's e4m3 `out` - a template parameter, not a runtime test)
// (E8B: the SECOND output e4m3 at `e8` instead - the transition's operand where a block's transition reads the block's input)
// EVERY STEP'S TRANSFORMER CONDITIONING PRECOMPUTED (opus-55-opt-h100): the token transformer's two conditioning products (every
// block's adaptive-LN scale/shift and gates, 384 -> 73,728 and 36,864 columns) read only the step's noise level, never the
// coordinates - so they are made for all the schedule's levels in one batch before sampling (precomputeNow), the same products
// in the same precision, and a step's kernels read their slice at these element offsets, which the step's pre-copy writes
// ([0]: into gNorm - scale / shift; [1]: into gRaw - gates). Zero unless that path runs. AF3_PRE_G=0: the per-step GEMMs.
__device__ __align__(16) unsigned long long LF_DT_OFF[2];
struct DtLastRes { const half* y; const half* g; int ld; int period; bool pending; const __nv_bfloat16* act16; bool actF16; };
inline LF_TLS DtLastRes DT_LAST_RES{};
inline LF_TLS bool DT_DEFER_LAST = false;
inline LF_TLS __nv_bfloat16* DT_ACT_BF16 = nullptr;
inline LF_TLS bool DT_ACT_F16 = false;
inline LF_TLS bool DT_ACT16_WANT = false;
inline LF_TLS bool DT_ACT16_F16_WANT = false;   // (#515: the last token transformer took the bf16 act copy: arm the aggregation)
inline bool diffActBf16On() {
  static const bool on = !(getenv("AF3_DIFF_ACT_BF16") && !atoi(getenv("AF3_DIFF_ACT_BF16")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
}
// (fable, off-grid #738, 12-23) The lower token bound of the bf16-activation path and of the forms that come with it (the
// per-sample AdaLN grid, the 16-bit encoder hand-off). It was 195: the window was cut around the 200-token benchmark length and
// nothing in these forms needs it (gemini 12-23: no structural bound; the R4 attention form is a different matter and keeps its
// 193..208 window). Below it a job ran the older forms, which cost the same GPU kernel time but overlap less from kernel to
// kernel, so a 160-token job spent LONGER in diffusion than a 200-token one. Measured, GH200, R1 S5 200, diffusion, old bound ->
// this one, level 2 8-bit | 16-bit: 192 tokens -12.9% | -8.6%, 176 -12.6% | -8.5%, 160 -12.3% | -8.1%, 144 -12.5% | -7.5%,
// 128 -9.1% | -0.8%, 112 -9.4% | +0.5%, 96 -8.5% | +0.3%, 80 -10.5% | -8.0%, 64 -11.1% | -6.3%. Not byte-identical to the older
// forms. Same seed and sample against them on inputs with an alignment (64..192 residues, two seeds x five samples): CA RMSD
// 0.08..0.12 A 8-bit and 0.01..0.03 A 16-bit at 100..192 residues, where the old path's own samples lie 0.4..1.7 A apart.
// Level 2 only: plain and --approx=1 jobs keep the old bound and their bytes. No benchmark length is below 195.
// AF3_ACT16_MINN: the bound under level 2 (default 64, floor 32; 195 = as before).
inline int actBf16MinN() {
  static const int lo = getenv("AF3_ACT16_MINN") ? std::max(atoi(getenv("AF3_ACT16_MINN")), 32) : 64;
  return lfmath::allowApprox2() ? std::min(lo, 195) : 195;
}
inline bool gaaBf16V8On() {
  static const bool on = !(getenv("AF3_GAA_BF16_V8") && !atoi(getenv("AF3_GAA_BF16_V8")));
  return on;
}
// (fable, off-grid #741, 12-23) The W32K AdaLN form ran up to 2 x SMs tokens (the short branch) and from 384 tokens; in between
// (265..383 on 132 SMs) jobs fell back to the Bundled form. The 384 was the edge of the 400-token window, not a limit of the
// form. Level 2 closes the gap: GH200, R1 S5 200, diffusion, 8-bit | 16-bit: 270 tokens -1.7% | level, 280 -1.3% | -0.7%,
// 300 -0.8% | -0.5%, 320 -3.5% | -3.2%, 340 -2.7% | -2.7%, 360 -2.1% | -3.9%, 383 -2.8% | -3.0%. Not byte-identical to the
// Bundled form (same seed + sample CA RMSD 0.10 A 8-bit, 0.02 A 16-bit on the 261-residue domain, old samples 0.4..0.6 A apart).
// Plain and --approx=1 jobs keep 384 and their bytes. AF3_GAA_W32_MIDN=384: as before.
inline int gaaW32MidN() {
  static const int lo = getenv("AF3_GAA_W32_MIDN") ? atoi(getenv("AF3_GAA_W32_MIDN")) : 0;
  return lfmath::allowApprox2() ? std::min(lo, 384) : 384;
}
inline bool gaa16aW32Short(int period) {
  static const bool on = !(getenv("AF3_GAA_16A_W32_SHORT") && !atoi(getenv("AF3_GAA_16A_W32_SHORT")));
  return on && !fp8TriHopper() && diffActBf16On() && period <= 2 * tri90::smCount();
}
inline bool gaa8aW32Short(int period) {
  static const bool on = !(getenv("AF3_GAA_8A_W32_SHORT") && !atoi(getenv("AF3_GAA_8A_W32_SHORT")));
  return on && fp8TriHopper() && diffActBf16On() && period <= 2 * tri90::smCount();
}
inline bool actBf16Eligible(int n, int krows, int C, size_t ldr, size_t ldn, bool tok, bool noResidual) {
  if (!diffActBf16On() || tok || noResidual || !DT_DEFER_LAST || ADA_RAW) return false;
  if (C != 768 || krows != 5 * n || n < actBf16MinN() || n > 65535 || (ldr & 3) || (ldn & 3)) return false;
  if (!hopperKernels() || tri90::smCount() < 114) return false;
  static const bool preCond = !(getenv("AF3_PRECOND") && !atoi(getenv("AF3_PRECOND")));
  static const bool adalnS8 = !(getenv("AF3_ADALN_S8") && !atoi(getenv("AF3_ADALN_S8")));
  static const int gaaTok = getenv("AF3_GAA_TOK") ? atoi(getenv("AF3_GAA_TOK")) : 0;
  static const bool ctlnEnv = getenv("AF3_CTLN") && atoi(getenv("AF3_CTLN"));
  if (!preCond || !adalnS8 || gaaTok != 0 || ctlnEnv) return false;
  static const int gaaW32Env = getenv("AF3_GAA_W32") ? atoi(getenv("AF3_GAA_W32")) : -1;
  static const int gaa480Env = getenv("AF3_GAA_480") ? atoi(getenv("AF3_GAA_480")) : -1;
  const bool gaaW32 = gaaW32Env >= 0 ? (gaaW32Env != 0) : ((n >= gaaW32MidN() && n > 2 * tri90::smCount()) || gaa16aW32Short(n));
  if (gaaW32) return true;
  const int gaa480_e8 = gaa480Env >= 0 ? gaa480Env : ((krows > 1536 && (n + 1) / 2 <= 2 * tri90::smCount()) ? 2 : 0);
  const int gaa480_f16 = gaa480Env >= 0 ? gaa480Env
      : ((krows > 1536 && (n + 1) / 2 <= 2 * tri90::smCount()) ? 2
         : ((!fp8TriHopper() && n <= 2 * tri90::smCount()) ? 1 : 0));
  return gaa480_e8 <= 0 && gaa480_f16 <= 0;
}
__global__ void f32ToBf16K(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    const float4 f = *reinterpret_cast<const float4*>(src + i);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y), b1 = __floats2bfloat162_rn(f.z, f.w);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(dst + i) = u;
  } else {
    for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = __float2bfloat16(src[k]);
  }
}
inline bool actF16On() {
  static const bool on = !(getenv("AF3_GAA_ACT16") && !atoi(getenv("AF3_GAA_ACT16")));
  return on;
}
inline bool actF16Eligible(int n, int krows, int C, size_t ldr, size_t ldn, bool tok, bool noResidual) {
  if (!actF16On() || !lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!actBf16Eligible(n, krows, C, ldr, ldn, tok, noResidual)) return false;
  if ((ldr & 7) || (ldn & 7) || !gaaBf16V8On()) return false;
  static const bool gaaA2Env = !(getenv("AF3_GAA_A2") && !atoi(getenv("AF3_GAA_A2")));
  if (!gaaA2Env) return false;
  static const int gaaW32Env = getenv("AF3_GAA_W32") ? atoi(getenv("AF3_GAA_W32")) : -1;
  const bool gaaW32 = gaaW32Env >= 0 ? (gaaW32Env != 0) : ((n >= gaaW32MidN() && n > 2 * tri90::smCount()) || (fp8TriHopper() ? gaa8aW32Short(n) : gaa16aW32Short(n)));
  return gaaW32;
}
__global__ void f32ToF16ScaleK(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    const float4 f = *reinterpret_cast<const float4*>(src + i);
    const __half2 h0 = __floats2half2_rn(f.x * 0.015625f, f.y * 0.015625f);
    const __half2 h1 = __floats2half2_rn(f.z * 0.015625f, f.w * 0.015625f);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst + i) = u;
  } else {
    for (size_t k = i; k < n && k < i + 4; ++k) {
      const __half h = __float2half_rn(src[k] * 0.015625f);
      reinterpret_cast<__half*>(dst)[k] = h;
    }
  }
}
inline LF_TLS bool DT_PRE_ON = false;
inline LF_TLS half *DT_PRE_GN = nullptr, *DT_PRE_GR = nullptr;
inline LF_TLS bool TOMA_ACTIVE = false;
inline LF_TLS int TOMA_PHASE = 0;   // 0 = even (f.toma2[0], shift 0), 1 = odd (f.toma2[1], shift max(1, grp/2))
inline LF_TLS int DT_SCRATCH_N = 0;

// Within-step 2:1 high-noise diffusion token merging (ToMA): contiguous same-chain standard protein pairs
// merged around diffusionTransformer at sigma >= AF3_TOMA_SIGMA (default 256 A, steps 1..36 on T=200).
// Ligands, DNA, RNA, modified residues, and chain N/C ends stay 1:1; key pair biases use exact LSE_2 pooling.
inline bool tomaIdentity() {
  static const bool v = getenv("AF3_TOMA_IDENTITY") && atoi(getenv("AF3_TOMA_IDENTITY")) != 0;
  return v;
}
inline bool tomaEnabled() {
  if (!lfmath::allowToma() || !DIFF_HALF || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  static const int env = getenv("AF3_TOMA") ? atoi(getenv("AF3_TOMA")) : -1;
  if (env == 0) return false;
  if (tomaIdentity()) return true;
  return true;
}
inline double tomaSigma() {
  static const double v = [] {
    const char* s = getenv("AF3_TOMA_SIGMA");
    if (!s || !*s) return 256.0;
    char* end = nullptr;
    const double x = strtod(s, &end);
    if (end == s) return 256.0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 256.0;
    return (std::isfinite(x) && x >= 0.0) ? x : 256.0;
  }();
  return v;
}
inline bool batchHasNucleicAcid() {
  const int* isDna = M.has("batch.isDna") ? M.i("batch.isDna") : nullptr;
  const int* isRna = M.has("batch.isRna") ? M.i("batch.isRna") : nullptr;
  if (isDna) {
    const size_t L = M.len("batch.isDna");
    for (size_t i = 0; i < L; ++i) if (isDna[i]) return true;
  }
  if (isRna) {
    const size_t L = M.len("batch.isRna");
    for (size_t i = 0; i < L; ++i) if (isRna[i]) return true;
  }
  return false;
}
inline double effectiveTomaSigma() {
  double v = tomaSigma();
  static const double naSig = getenv("AF3_TOMA_NA_SIGMA") ? atof(getenv("AF3_TOMA_NA_SIGMA")) : 0.0;
  if (naSig > 0.0 && batchHasNucleicAcid()) v = std::max(v, naSig);
  return v;
}
inline double effectiveAtomTomaSigma() {
  double v = atom_toma::sigma();
  static const double naSig = getenv("AF3_ATOM_TOMA_NA_SIGMA") ? atof(getenv("AF3_ATOM_TOMA_NA_SIGMA")) : 0.0;
  if (naSig > 0.0 && batchHasNucleicAcid()) v = std::max(v, naSig);
  return v;
}

// Opt-in host-only per-fold MSA C^occ / recursive per-chain C^span guard context for diffusion + atom-ToMA
// (all flags default 0 = off -> zero work, byte-exact stock C360; AF3_COCC_SPAN and AF3_TOMA_SHORT_MAX are
//  sub-options of AF3_TOMA_COCC / AF3_ATOM_TOMA_COCC).
struct TomaCoccCtx {
  bool valid = false;
  bool hasNA = false;
  bool hasWeakIface = false;
  bool spanKeepExplicit = false;
  int n = 0;
  int nCh = 0;
  int spanMode = 0;
  int nDomains = 0;
  int nOverhangs = 0;
  float minChainCocc = 1.f;
  float spanKeep = -1.f;
  std::vector<float> chainPct;
};
inline LF_TLS TomaCoccCtx TOMA_COCC_CTX;

inline void prepareTomaCoccCtx(int n) {
  auto& ctx = TOMA_COCC_CTX;
  ctx = TomaCoccCtx{};
  static const int tomaCocc = getenv("AF3_TOMA_COCC") ? atoi(getenv("AF3_TOMA_COCC")) : 0;
  static const int atomaCocc = getenv("AF3_ATOM_TOMA_COCC") ? atoi(getenv("AF3_ATOM_TOMA_COCC")) : 0;
  static const int spMode = getenv("AF3_COCC_SPAN") ? atoi(getenv("AF3_COCC_SPAN")) : 0;
  static const int shortMax = getenv("AF3_TOMA_SHORT_MAX") ? atoi(getenv("AF3_TOMA_SHORT_MAX")) : 0;
  const bool anyWanted = lfmath::allowToma() && (tomaCocc > 0 || atomaCocc > 0);
  if (!anyWanted || n <= 0) return;

  const size_t sn = (size_t)n;
  const int* asymId = (M.has("batch.asymId") && M.len("batch.asymId") >= sn) ? M.i("batch.asymId") : nullptr;
  const float* seqMask = M.has("batch.seqMask") ? M.f("batch.seqMask") : nullptr;
  const size_t seqMaskLen = seqMask ? M.len("batch.seqMask") : 0;
  const int* isLig = (M.has("batch.isLigand") && M.len("batch.isLigand") >= sn) ? M.i("batch.isLigand") : nullptr;
  const int* isDna = (M.has("batch.isDna") && M.len("batch.isDna") >= sn) ? M.i("batch.isDna") : nullptr;
  const int* isRna = (M.has("batch.isRna") && M.len("batch.isRna") >= sn) ? M.i("batch.isRna") : nullptr;
  const int* isMod = (M.has("batch.isModified") && M.len("batch.isModified") >= sn) ? M.i("batch.isModified") : nullptr;
  auto isLive = [&](int i) -> bool { return !seqMask || (size_t)i >= seqMaskLen || seqMask[i] > 0.f; };

  // Group standard protein tokens by distinct asymId so internal PTMs / masked residues do not split a chain.
  std::vector<uint8_t> stdProt(n, 0);
  std::vector<int> chainIdOf(n, -1), chainAsym;
  std::vector<std::vector<int>> chainToks;
  std::map<int, int> asymToCid, asymFullLen;
  bool hasNA = false;
  for (int i = 0; i < n; ++i) {
    if ((isDna && isDna[i]) || (isRna && isRna[i])) hasNA = true;
    const bool liveProtChain = isLive(i) && !(isLig && isLig[i]) && !(isDna && isDna[i]) && !(isRna && isRna[i]);
    if (asymId && liveProtChain) asymFullLen[asymId[i]]++;
    const bool sp = liveProtChain && !(isMod && isMod[i]);
    stdProt[i] = sp ? 1 : 0;
    if (asymId && sp) {
      const int ch = asymId[i];
      auto it = asymToCid.find(ch);
      int cid = -1;
      if (it == asymToCid.end()) {
        cid = (int)chainToks.size();
        asymToCid[ch] = cid;
        chainAsym.push_back(ch);
        chainToks.emplace_back();
      } else {
        cid = it->second;
      }
      chainToks[cid].push_back(i);
      chainIdOf[i] = cid;
    }
  }
  const int nCh = (int)chainToks.size();
  ctx.valid = true; ctx.n = n; ctx.nCh = nCh; ctx.hasNA = hasNA; ctx.spanMode = spMode;
  ctx.chainPct.assign(n, 0.f);
  if (nCh <= 0) return;

  static const int coccPMax = getenv("AF3_COCC_PMAX") ? std::clamp(atoi(getenv("AF3_COCC_PMAX")), 64, 16384) : 2048;
  int P = 0;
  const int32_t* msaPacked = M.has("batch.msaPacked") ? M.i("batch.msaPacked") : nullptr;
  const int* msaCodes = (!msaPacked && M.has("batch.msa")) ? M.i("batch.msa") : nullptr;
  if (msaPacked && M.len("batch.msaPacked") >= sn) P = (int)(M.len("batch.msaPacked") / sn);
  else if (msaCodes && M.len("batch.msa") >= sn) P = (int)(M.len("batch.msa") / sn);
  const float* msaMask = (!msaPacked && P > 0 && M.has("batch.msaMask") && M.len("batch.msaMask") >= (size_t)P * sn) ? M.f("batch.msaMask") : nullptr;
  const int Puse = std::min(P, coccPMax);
  const int nWords = (Puse + 63) / 64;

  std::vector<uint64_t> occ((size_t)n * (size_t)std::max(1, nWords), 0ull);
  std::vector<float> wDiag(n, 1.f);
  if (Puse > 0 && (msaPacked || msaCodes)) {
    const int Phead = (P <= Puse) ? Puse : std::min(Puse / 4, P);
    const int Ptail = Puse - Phead;
    const int Prem = P - Phead;
    for (int r = 0; r < Puse; ++r) {
      const int srcR = (r < Phead) ? r : (Phead + (int)((int64_t)(r - Phead) * Prem / std::max(1, Ptail)));
      const int w = r >> 6;
      const uint64_t bit = 1ull << (r & 63);
      if (msaPacked) {
        const int32_t* row = msaPacked + (size_t)srcR * (size_t)n;
        for (int i = 0; i < n; ++i) {
          if (!stdProt[i]) continue;
          const int32_t v = row[i];
          if (v & 0x10000) {
            const int c = (int8_t)(v & 0xff);
            if (c >= 0 && c < 20) occ[(size_t)i * nWords + w] |= bit;
          }
        }
      } else {
        const int* row = msaCodes + (size_t)srcR * (size_t)n;
        const float* mrow = msaMask ? (msaMask + (size_t)srcR * (size_t)n) : nullptr;
        for (int i = 0; i < n; ++i) {
          if (!stdProt[i]) continue;
          if ((!mrow || mrow[i] > 0.f) && row[i] >= 0 && row[i] < 20) occ[(size_t)i * nWords + w] |= bit;
        }
      }
    }
    for (int i = 0; i < n; ++i) {
      if (!stdProt[i]) continue;
      int cnt = 0;
      const uint64_t* oi = occ.data() + (size_t)i * nWords;
      for (int w = 0; w < nWords; ++w) cnt += __builtin_popcountll(oi[w]);
      wDiag[i] = (float)std::max(1, cnt);
    }
  }
  auto coccPair = [&](int i, int j) -> float {
    if (nWords <= 0 || Puse <= 0) return (chainIdOf[i] == chainIdOf[j]) ? 1.f : 0.f;
    const uint64_t* oi = occ.data() + (size_t)i * nWords;
    const uint64_t* oj = occ.data() + (size_t)j * nWords;
    int inter = 0;
    for (int w = 0; w < nWords; ++w) inter += __builtin_popcountll(oi[w] & oj[w]);
    return (float)inter / sqrtf(wDiag[i] * wDiag[j]);
  };

  // Global pass: per-chain core pivot & cross-chain co-occurrence across distinct asymIds (hasWeakIface)
  std::vector<int> chainCorePivot(nCh, -1);
  for (int c = 0; c < nCh; ++c) {
    const auto& toks = chainToks[c];
    int bestP = toks[0]; float bestW = -1.f;
    for (int i : toks) if (wDiag[i] > bestW) { bestW = wDiag[i]; bestP = i; }
    chainCorePivot[c] = bestP;
  }
  float minCC = 1.f;
  for (int c1 = 0; c1 < nCh; ++c1) {
    for (int c2 = c1 + 1; c2 < nCh; ++c2) {
      minCC = std::min(minCC, coccPair(chainCorePivot[c1], chainCorePivot[c2]));
    }
  }
  ctx.minChainCocc = minCC;
  ctx.hasWeakIface = hasNA || (nCh >= 2 && minCC < 0.05f);

  if (spMode <= 0) {
    // Legacy global chain-wide raw C^occ ranking (matches dea540f9)
    std::vector<float> pureScore(n, 0.f);
    float winBuf[33];
    for (int c = 0; c < nCh; ++c) {
      const auto& toks = chainToks[c];
      const int L = (int)toks.size();
      std::vector<float> adj(std::max(1, L), 1.f), locCoh(L, 1.f), covDip(L, 0.f), wcholRes(L, 0.f);
      for (int j = 0; j + 1 < L; ++j) adj[j] = coccPair(toks[j], toks[j + 1]);
      for (int j = 0; j < L; ++j) {
        float mn = 1.f;
        if (j > 0) mn = std::min(mn, adj[j - 1]);
        if (j + 1 < L) mn = std::min(mn, adj[j]);
        locCoh[j] = mn;
        const int lo = std::max(0, j - 16), hi = std::min(L, j + 17), wLen = hi - lo;
        for (int u = 0; u < wLen; ++u) winBuf[u] = wDiag[toks[lo + u]];
        const int k90 = (int)(0.9f * (wLen - 1));
        std::nth_element(winBuf, winBuf + k90, winBuf + wLen);
        covDip[j] = std::max(0.f, 1.f - wDiag[toks[j]] / std::max(1.f, winBuf[k90]));
      }
      const int rank = std::clamp((L + 89) / 90, 1, 4);
      std::vector<double> d(L, 1.0), Lmat((size_t)L * rank, 0.0);
      for (int r = 0; r < rank; ++r) {
        int pLoc = -1; double bestSc = -1.0;
        for (int j = 0; j < L; ++j) { double sc = d[j] * (double)wDiag[toks[j]]; if (sc > bestSc) { bestSc = sc; pLoc = j; } }
        if (pLoc < 0 || d[pLoc] <= 0.05) break;
        const double s = sqrt(d[pLoc]);
        for (int j = 0; j < L; ++j) {
          double v = (j == pLoc) ? 1.0 : (double)coccPair(toks[j], toks[pLoc]);
          for (int k = 0; k < r; ++k) v -= Lmat[(size_t)j * rank + k] * Lmat[(size_t)pLoc * rank + k];
          v /= s; Lmat[(size_t)j * rank + r] = v; d[j] = std::max(0.0, d[j] - v * v);
        }
      }
      for (int j = 0; j < L; ++j) wcholRes[j] = (float)d[j];
      std::vector<float> raw(L, 0.f);
      for (int j = 0; j < L; ++j) raw[j] = 3.0f * (1.f - locCoh[j]) + wcholRes[j] + covDip[j];
      for (int j = 0; j < L; ++j) {
        const float l = (j > 0) ? raw[j - 1] : raw[j];
        const float r = (j + 1 < L) ? raw[j + 1] : raw[j];
        pureScore[toks[j]] = 0.25f * l + 0.50f * raw[j] + 0.25f * r;
      }
      std::vector<int> idx(toks.begin(), toks.end());
      std::sort(idx.begin(), idx.end(), [&](int x, int y) {
        return (pureScore[x] != pureScore[y]) ? (pureScore[x] < pureScore[y]) : (x < y);
      });
      const float denom = (float)std::max(1, L - 1);
      for (int k = 0; k < L; ++k) ctx.chainPct[idx[k]] = (float)k / denom;
    }
  } else {
    // Recursive per-chain C^span domain decomposition + local normalization + proportional within-domain W=32 allocation:
    //  - Exact per-chain bitwise span mask (pref[j] & suff[j], 64 seqs/op) exposes internal indels & span-conditioned
    //    coherence breaks while masking external overhangs / His-tags.
    //  - Recursively splits uneven multidomain chains at C^span < 0.65 domain cuts so each real domain normalizes against
    //    its own local median span depth (never crushed by a deeper neighboring domain) and isolates terminal overhangs.
    //  - Allocates chain budget proportionally across real domains and across local W=32 spans within each domain.
    static const bool hasSpanKeepEnv = getenv("AF3_COCC_SPAN_KEEP") != nullptr;
    static const float keepBud = hasSpanKeepEnv ? std::clamp((float)atof(getenv("AF3_COCC_SPAN_KEEP")), 0.05f, 0.50f)
                        : (getenv("AF3_TOMA_COCC_KEEP") ? std::clamp((float)atof(getenv("AF3_TOMA_COCC_KEEP")), 0.05f, 0.50f)
                        : (getenv("AF3_ATOM_TOMA_COCC_KEEP") ? std::clamp((float)atof(getenv("AF3_ATOM_TOMA_COCC_KEEP")), 0.05f, 0.50f) : 0.25f));
    static const float winSz = getenv("AF3_COCC_SPAN_WIN") ? std::clamp((float)atof(getenv("AF3_COCC_SPAN_WIN")), 16.f, 256.f) : 32.f;
    static const float capFrac = getenv("AF3_COCC_SPAN_CAP") ? std::clamp((float)atof(getenv("AF3_COCC_SPAN_CAP")), 0.25f, 0.75f) : 0.45f;
    static const float floorMul = getenv("AF3_COCC_SPAN_FLOOR") ? std::clamp((float)atof(getenv("AF3_COCC_SPAN_FLOOR")), 0.0f, 1.0f) : 0.50f;
    const float* prof = (M.has("batch.profile") && M.len("batch.profile") >= (size_t)n * 31) ? M.f("batch.profile") : nullptr;
    const float thresh = 1.0f - keepBud;
    ctx.spanKeep = keepBud;
    ctx.spanKeepExplicit = hasSpanKeepEnv;

    for (int c = 0; c < nCh; ++c) {
      const auto& toks = chainToks[c];
      const int L = (int)toks.size();
      if (L <= 2) continue;
      std::vector<uint64_t> spBits((size_t)L * (size_t)std::max(1, nWords), 0ull);
      std::vector<float> wSpan(L, 1.f), wOcc(L, 1.f), sCoh(L, 1.f), indel(L, 0.f), ent(L, 0.f);
      if (Puse > 0 && nWords > 0) {
        std::vector<uint64_t> pref(L, 0ull), suff(L, 0ull);
        for (int w = 0; w < nWords; ++w) {
          uint64_t p = 0ull;
          for (int j = 0; j < L; ++j) { p |= occ[(size_t)toks[j] * nWords + w]; pref[j] = p; }
          uint64_t s = 0ull;
          for (int j = L - 1; j >= 0; --j) { s |= occ[(size_t)toks[j] * nWords + w]; suff[j] = s; }
          for (int j = 0; j < L; ++j) spBits[(size_t)j * nWords + w] = pref[j] & suff[j];
        }
        for (int j = 0; j < L; ++j) {
          int cOcc = 0, cSp = 0;
          const uint64_t* oi = occ.data() + (size_t)toks[j] * nWords;
          const uint64_t* si = spBits.data() + (size_t)j * nWords;
          for (int w = 0; w < nWords; ++w) { cOcc += __builtin_popcountll(oi[w]); cSp += __builtin_popcountll(si[w]); }
          wOcc[j] = (float)cOcc;
          wSpan[j] = (float)std::max(1, cSp);
          indel[j] = std::max(0.f, 1.f - wOcc[j] / wSpan[j]);
        }
        std::vector<float> sAdj(std::max(1, L), 1.f);
        for (int j = 0; j + 1 < L; ++j) {
          const uint64_t* o0 = occ.data() + (size_t)toks[j] * nWords;
          const uint64_t* o1 = occ.data() + (size_t)toks[j + 1] * nWords;
          const uint64_t* s0 = spBits.data() + (size_t)j * nWords;
          const uint64_t* s1 = spBits.data() + (size_t)(j + 1) * nWords;
          int cL = 0, cR = 0, cI = 0;
          for (int w = 0; w < nWords; ++w) {
            const uint64_t bs = s0[w] & s1[w];
            const uint64_t ml = o0[w] & bs, mr = o1[w] & bs;
            cL += __builtin_popcountll(ml); cR += __builtin_popcountll(mr); cI += __builtin_popcountll(ml & mr);
          }
          sAdj[j] = (cL > 0 && cR > 0) ? ((float)cI / sqrtf((float)cL * (float)cR)) : 1.f;
        }
        for (int j = 0; j < L; ++j) {
          float mn = 1.f;
          if (j > 0) mn = std::min(mn, sAdj[j - 1]);
          if (j + 1 < L) mn = std::min(mn, sAdj[j]);
          sCoh[j] = mn;
        }
      }
      if (spMode >= 2 && prof) {
        const float invLog20 = 1.f / logf(20.f);
        for (int j = 0; j < L; ++j) {
          const int i = toks[j];
          float sum = 0.f;
          for (int k = 0; k < 20; ++k) sum += std::max(0.f, prof[(size_t)i * 31 + k]);
          if (sum > 1e-6f) {
            float h = 0.f;
            for (int k = 0; k < 20; ++k) {
              const float pk = prof[(size_t)i * 31 + k] / sum;
              if (pk > 1e-7f) h -= pk * logf(pk);
            }
            ent[j] = h * invLog20;
          }
        }
      }

      auto spanCos = [&](int u, int v) -> float {
        if (Puse <= 0 || nWords <= 0) return 1.f;
        const uint64_t* su = spBits.data() + (size_t)u * nWords;
        const uint64_t* sv = spBits.data() + (size_t)v * nWords;
        int inter = 0;
        for (int w = 0; w < nWords; ++w) inter += __builtin_popcountll(su[w] & sv[w]);
        return (float)inter / sqrtf(std::max(1.f, wSpan[u] * wSpan[v]));
      };

      std::vector<std::pair<int, int>> doms;
      auto splitDom = [&](auto&& self, int lo, int hi) -> void {
        const int len = hi - lo;
        if (len < 8 || Puse <= 0 || nWords <= 0) { doms.push_back({lo, hi}); return; }
        int p1 = lo;
        for (int j = lo + 1; j < hi; ++j) if (wSpan[j] > wSpan[p1]) p1 = j;
        std::vector<float> c1(len, 1.f);
        int p2 = lo; float minC12 = 1.f;
        for (int j = lo; j < hi; ++j) {
          float cv = spanCos(j, p1);
          c1[j - lo] = cv;
          if (cv < minC12) { minC12 = cv; p2 = j; }
        }
        if (minC12 >= 0.65f) { doms.push_back({lo, hi}); return; }
        const int minLeft  = (lo == 0 && minC12 < 0.25f) ? 4 : 24;
        const int minRight = (hi == L && minC12 < 0.25f) ? 4 : 24;
        if (len < minLeft + minRight) { doms.push_back({lo, hi}); return; }
        std::vector<double> csum(len + 1, 0.0);
        for (int j = 0; j < len; ++j) csum[j + 1] = csum[j] + (double)(c1[j] - spanCos(lo + j, p2));
        int bestCut = -1; double bestObj = -1.0;
        for (int k = minLeft; k <= len - minRight; ++k) {
          double mL = csum[k] / (double)k;
          double mR = (csum[len] - csum[k]) / (double)(len - k);
          double obj = fabs(mL - mR);
          if (obj > bestObj) { bestObj = obj; bestCut = lo + k; }
        }
        if (bestCut < 0 || bestObj < 0.35) { doms.push_back({lo, hi}); return; }
        int lp = lo, rp = bestCut;
        for (int j = lo + 1; j < bestCut; ++j) if (wSpan[j] > wSpan[lp]) lp = j;
        for (int j = bestCut + 1; j < hi; ++j) if (wSpan[j] > wSpan[rp]) rp = j;
        if (spanCos(lp, rp) >= 0.65f) { doms.push_back({lo, hi}); return; }
        self(self, lo, bestCut);
        self(self, bestCut, hi);
      };
      splitDom(splitDom, 0, L);

      float chainMaxSp = 1.f;
      for (int j = 0; j < L; ++j) chainMaxSp = std::max(chainMaxSp, wSpan[j]);
      std::vector<uint8_t> isOv(doms.size(), 0);
      std::vector<float> domMedSp(doms.size(), 1.f), spScore(L, 0.f);
      auto fillDomScore = [&](int dLo, int dHi, float medSp) {
        const int dL = dHi - dLo;
        std::vector<float> raw(dL, 0.f);
        for (int j = 0; j < dL; ++j) {
          const int u = dLo + j;
          const float sw = std::min(1.f, wSpan[u] / std::max(1.f, 0.25f * medSp));
          raw[j] = sw * (3.0f * (1.f - sCoh[u]) + 2.0f * indel[u] + (spMode >= 2 ? 0.75f * ent[u] : 0.f));
        }
        for (int j = 0; j < dL; ++j) {
          const float l = (j > 0) ? raw[j - 1] : raw[j];
          const float r = (j + 1 < dL) ? raw[j + 1] : raw[j];
          spScore[dLo + j] = 0.25f * l + 0.50f * raw[j] + 0.25f * r;
        }
      };
      int realLenSum = 0;
      for (size_t di = 0; di < doms.size(); ++di) {
        const int dLo = doms[di].first, dHi = doms[di].second, dL = dHi - dLo;
        std::vector<float> tmp(wSpan.begin() + dLo, wSpan.begin() + dHi);
        std::nth_element(tmp.begin(), tmp.begin() + dL / 2, tmp.end());
        const float medSp = std::max(1.f, tmp[dL / 2]);
        domMedSp[di] = medSp;
        const bool ov = (dLo == 0 || dHi == L) && dL <= 20 && medSp < std::max(15.f, 0.08f * chainMaxSp);
        isOv[di] = ov ? 1 : 0;
        if (ov) {
          ++ctx.nOverhangs;
        } else {
          fillDomScore(dLo, dHi, medSp);
          ++ctx.nDomains;
          realLenSum += dL;
        }
      }
      if (realLenSum <= 0) {
        ctx.nOverhangs -= (int)doms.size();
        ctx.nDomains += (int)doms.size();
        for (size_t di = 0; di < doms.size(); ++di) {
          isOv[di] = 0;
          fillDomScore(doms[di].first, doms[di].second, domMedSp[di]);
        }
        realLenSum = L;
      }
      std::vector<uint8_t> isOvTok(L, 0);
      for (size_t di = 0; di < doms.size(); ++di)
        if (isOv[di]) for (int j = doms[di].first; j < doms[di].second; ++j) isOvTok[j] = 1;

      // Allocate chain budget proportionally across real leaf domains, then proportionally across W=32 local spans inside each domain
      const int cKeep = std::clamp((int)lroundf(keepBud * (float)L), 1, L);
      std::vector<int> domBud(doms.size(), 0);
      int sumDB = 0;
      for (size_t di = 0; di < doms.size(); ++di) {
        if (isOv[di]) continue;
        const int dL = doms[di].second - doms[di].first;
        domBud[di] = std::clamp((int)lround((double)cKeep * (double)dL / (double)realLenSum), 0, dL);
        sumDB += domBud[di];
      }
      while (sumDB != cKeep) {
        int bestD = -1; double bestR = (sumDB < cKeep) ? 1e9 : -1.0;
        for (size_t di = 0; di < doms.size(); ++di) {
          if (isOv[di]) continue;
          const int dL = doms[di].second - doms[di].first;
          double r = (double)domBud[di] / std::max(1, dL);
          if (sumDB < cKeep && domBud[di] < dL && r < bestR) { bestR = r; bestD = (int)di; }
          else if (sumDB > cKeep && domBud[di] > 0 && r > bestR) { bestR = r; bestD = (int)di; }
        }
        if (bestD < 0) break;
        domBud[bestD] += (sumDB < cKeep ? 1 : -1);
        sumDB += (sumDB < cKeep ? 1 : -1);
      }

      std::vector<uint8_t> sel(L, 0);
      for (size_t di = 0; di < doms.size(); ++di) {
        if (isOv[di] || domBud[di] <= 0) continue;
        const int dLo = doms[di].first, dHi = doms[di].second, dL = dHi - dLo;
        const int dKeep = domBud[di];
        const int K = std::max(1, (int)lroundf((float)dL / winSz));
        std::vector<int> edges(K + 1, 0);
        for (int k = 0; k <= K; ++k) edges[k] = dLo + (int)((int64_t)k * dL / K);
        std::vector<int> segAlloc(K, 0), segCap(K, 0);
        std::vector<double> segMass(K, 0.0);
        double totMass = 0.0;
        int baseSum = 0;
        const float dRate = (float)dKeep / std::max(1, dL);
        for (int k = 0; k < K; ++k) {
          const int lo = edges[k], hi = edges[k + 1], sl = hi - lo;
          const int fl = std::clamp((int)lroundf(floorMul * dRate * (float)sl), 0, sl);
          segCap[k] = std::clamp((int)lroundf(std::max(capFrac, dRate + 0.15f) * (float)sl), fl, sl);
          double m = 1e-6;
          for (int j = lo; j < hi; ++j) m += (double)spScore[j];
          segMass[k] = m; totMass += m;
          segAlloc[k] = fl; baseSum += fl;
        }
        int rem = dKeep - baseSum;
        if (rem > 0 && totMass > 0.0) {
          for (int k = 0; k < K; ++k) {
            int add = (int)floor((double)rem * segMass[k] / totMass);
            segAlloc[k] += std::min(add, segCap[k] - segAlloc[k]);
          }
        }
        int sumA = 0; for (int x : segAlloc) sumA += x;
        while (sumA != dKeep) {
          int bestK = -1; double bestV = (sumA < dKeep) ? -1.0 : 1e18;
          for (int k = 0; k < K; ++k) {
            double v = segMass[k] / (segAlloc[k] + 1.0);
            if (sumA < dKeep && segAlloc[k] < segCap[k] && v > bestV) { bestV = v; bestK = k; }
            else if (sumA > dKeep && segAlloc[k] > 0 && v < bestV) { bestV = v; bestK = k; }
          }
          if (bestK < 0) break;
          segAlloc[bestK] += (sumA < dKeep ? 1 : -1);
          sumA += (sumA < dKeep ? 1 : -1);
        }
        for (int k = 0; k < K; ++k) {
          const int lo = edges[k], hi = edges[k + 1], sl = hi - lo;
          std::vector<int> ord(sl);
          for (int j = 0; j < sl; ++j) ord[j] = lo + j;
          std::sort(ord.begin(), ord.end(), [&](int x, int y) {
            return (spScore[x] != spScore[y]) ? (spScore[x] > spScore[y]) : (x < y);
          });
          const int take = std::min(sl, segAlloc[k]);
          for (int j = 0; j < take; ++j) sel[ord[j]] = 1;
        }
      }
      std::vector<int> sIdx, uIdx;
      for (int j = 0; j < L; ++j) {
        if (isOvTok[j]) ctx.chainPct[toks[j]] = 0.f;
        else if (sel[j]) sIdx.push_back(j);
        else uIdx.push_back(j);
      }
      std::sort(sIdx.begin(), sIdx.end(), [&](int x, int y) {
        return (spScore[x] != spScore[y]) ? (spScore[x] < spScore[y]) : (x < y);
      });
      std::sort(uIdx.begin(), uIdx.end(), [&](int x, int y) {
        return (spScore[x] != spScore[y]) ? (spScore[x] < spScore[y]) : (x < y);
      });
      for (size_t k = 0; k < uIdx.size(); ++k)
        ctx.chainPct[toks[uIdx[k]]] = (thresh - 0.002f) * (float)k / (float)std::max((size_t)1, uIdx.size());
      for (size_t k = 0; k < sIdx.size(); ++k)
        ctx.chainPct[toks[sIdx[k]]] = (thresh + 0.002f) + (1.0f - thresh - 0.002f) * (float)k / (float)std::max((size_t)1, sIdx.size() - 1);
    }
  }

  if (shortMax > 0) {
    for (int c = 0; c < nCh; ++c) {
      if (asymFullLen[chainAsym[c]] <= shortMax)
        for (int i : chainToks[c]) ctx.chainPct[i] = 1.0f;
    }
  }
  static const bool guardTrace = getenv("AF3_TOMA_TRACE") && atoi(getenv("AF3_TOMA_TRACE")) != 0;
  if (guardTrace) {
    fprintf(stderr, "[TOMA_GUARD] n=%d nCh=%d hasNA=%d weakIface=%d minCC=%.3f spanMode=%d doms=%d overhangs=%d effTomaSig=%.1f effAtomSig=%.1f\n",
            n, nCh, (int)hasNA, (int)ctx.hasWeakIface, ctx.minChainCocc, spMode, ctx.nDomains, ctx.nOverhangs,
            effectiveTomaSigma(), effectiveAtomTomaSigma());
  }
}

inline int tomaKeepEnds() {
  static const int v = getenv("AF3_TOMA_KEEP_ENDS") ? atoi(getenv("AF3_TOMA_KEEP_ENDS")) : 1;
  return v;
}
inline int tomaBmode() {
  static const int v = getenv("AF3_TOMA_BMODE") ? atoi(getenv("AF3_TOMA_BMODE")) : 1;
  return v;
}
inline int tomaGroup() {
  static const int v = getenv("AF3_TOMA_GROUP") ? std::clamp(atoi(getenv("AF3_TOMA_GROUP")), 2, 8) : 4;
  return v;
}
// Opt-in ToMA 2.0 knobs (all default 0/off -> byte-exact parity with stock C361 & PR #1353):
//   AF3_TOMA_ANCHOR_PCT=20 : pin top <=20% cross-chain interface tokens by max cross-chain TCACHE.biasHalf
//   AF3_TOMA_STAGGER=1     : alternate even (shift=0) / odd (shift=max(1, grp/2)) merge maps across steps
//   AF3_TOMA_NA_GUARD=1    : skip diffusion+atom ToMA on nucleic-acid complexes (also achievable via AF3_TOMA_NA_SIGMA=10000)
inline int tomaAnchorPct() {
  static const int v = getenv("AF3_TOMA_ANCHOR_PCT") ? std::clamp(atoi(getenv("AF3_TOMA_ANCHOR_PCT")), 0, 100) : 0;
  return v;
}
inline bool tomaStaggerOn() {
  static const bool v = getenv("AF3_TOMA_STAGGER") && atoi(getenv("AF3_TOMA_STAGGER")) != 0;
  return v;
}
inline bool tomaNaGuardOn() {
  static const bool v = getenv("AF3_TOMA_NA_GUARD") && atoi(getenv("AF3_TOMA_NA_GUARD")) != 0;
  return v;
}
inline bool tomaStatsOn() {
  static const bool v = getenv("AF3_TOMA_STATS") && atoi(getenv("AF3_TOMA_STATS")) != 0;
  return v;
}
inline int tomaPhaseForStep(int step, bool staggerActive) {
  return staggerActive ? ((step - 1) & 1) : 0;
}
inline bool tomaTraceOn() {
  static const bool v = getenv("AF3_TOMA_TRACE") && atoi(getenv("AF3_TOMA_TRACE")) != 0;
  return v;
}
extern "C" void toma2_cross_chain_scores(const void* const* biasHalfPtrs, int nblocks, int heads, int n, int stride,
                                         const int* dAsym, float* dScores, cudaStream_t stream);

struct TomaBiasPack24 {
  const half* src[24];
  half* dst[24];
};
// Select mean/shifted-mean pooling at launch time so default bmode=1 keeps its original arithmetic.
template <int BMODE>
__global__ void __launch_bounds__(256)
tomaPoolBias24K(TomaBiasPack24 bp, const int* __restrict__ m0, const int* __restrict__ m1,
                int n, int srcStride, int nm, int dstStride, int bmode) {
  const int mi = (int)blockIdx.x;
  const int h  = (int)blockIdx.y;
  const int b  = (int)blockIdx.z;
  const int i0 = m0[mi], i1 = m1[mi];
  const half* sh0 = bp.src[b] + ((size_t)h * n + i0) * srcStride;
  const half* sh1 = (i1 >= 0) ? (bp.src[b] + ((size_t)h * n + i1) * srcStride) : nullptr;
  half* dh = bp.dst[b] + ((size_t)h * nm + mi) * dstStride;
  for (int mj = (int)threadIdx.x; mj < dstStride; mj += (int)blockDim.x) {
    if (mj >= nm) { dh[mj] = __float2half(0.f); continue; }
    const int j0 = m0[mj], j1 = m1[mj];
    auto lseRow = [&](const half* row) -> float {
      const float b0 = __half2float(row[j0]);
      if (j1 < 0) return b0;
      if (j1 > j0 + 1) {      // (AF3_TOMA_GROUP > 2: tokens j0 .. j1, all of them)
        if constexpr (BMODE == 0 || BMODE == 2) {
          float sum = b0;
          for (int q = j0 + 1; q <= j1; ++q) sum += __half2float(row[q]);
          const float k = (float)(j1 - j0 + 1);
          const float avg = sum / k;
          return (BMODE == 2) ? (avg + log2f(k)) : avg;
        }
        float a = b0;
        for (int q = j0 + 1; q <= j1; ++q) {
          const float v = __half2float(row[q]), hi = fmaxf(a, v), lo = fminf(a, v);
          a = isfinite(hi) ? hi + log2f(1.0f + exp2f(lo - hi)) : hi;
        }
        return a;
      }
      const float b1 = __half2float(row[j1]);
      if (bmode == 0) return 0.5f * (b0 + b1);
      if (bmode == 2) return 0.5f * (b0 + b1) + 1.0f;
      const float hi = fmaxf(b0, b1), lo = fminf(b0, b1);
      if (!isfinite(hi)) return hi;
      return hi + log2f(1.0f + exp2f(lo - hi));
    };
    float out;
    if (i1 > i0 + 1) { out = 0.f; for (int q = i0; q <= i1; ++q) out += lseRow(sh0 + (size_t)(q - i0) * srcStride); out /= (float)(i1 - i0 + 1); }
    else out = sh1 ? 0.5f * (lseRow(sh0) + lseRow(sh1)) : lseRow(sh0);
    dh[mj] = __float2half(out);
  }
}
__global__ void tomaMergeTokensK(const float* __restrict__ src, float* __restrict__ dst,
                                 const int* __restrict__ m0, const int* __restrict__ m1,
                                 int n, int nm, int batches, int D) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)batches * nm * D;
  if (idx >= total) return;
  const int c = (int)(idx % D);
  const size_t row = idx / D;
  const int m = (int)(row % nm);
  const int b = (int)(row / nm);
  const int i0 = m0[m], i1 = m1[m];
  const float v0 = src[((size_t)b * n + i0) * D + c];
  if (i1 > i0 + 1) { float a = v0; for (int q = i0 + 1; q <= i1; ++q) a += src[((size_t)b * n + q) * D + c]; dst[idx] = a / (float)(i1 - i0 + 1); return; }
  dst[idx] = (i1 < 0) ? v0 : 0.5f * (v0 + src[((size_t)b * n + i1) * D + c]);
}
__global__ void tomaMergeMaskK(const float* __restrict__ src, float* __restrict__ dst,
                               const int* __restrict__ m0, const int* __restrict__ m1, int nm) {
  const int m = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= nm) return;
  const int i0 = m0[m], i1 = m1[m];
  float a = src[i0]; for (int q = i0 + 1; q <= i1; ++q) a = fmaxf(a, src[q]);
  dst[m] = a;
}
template <bool ACT_BF16, bool ACT_F16>
__global__ void __launch_bounds__(192)
tomaMergeAct768K(const float* __restrict__ src, float* __restrict__ dst0,
                 float* __restrict__ dst32, __nv_bfloat16* __restrict__ dst16,
                 const int* __restrict__ m0, const int* __restrict__ m1, int n, int nm) {
  const int m = (int)blockIdx.x;
  const int s = (int)blockIdx.y;
  const int c = (int)threadIdx.x * 4;
  const int i0 = m0[m], i1 = m1[m];
  float4 v = *reinterpret_cast<const float4*>(src + ((size_t)s * n + i0) * 768 + c);
  if (i1 > i0 + 1) {
    for (int q = i0 + 1; q <= i1; ++q) { const float4 u = *reinterpret_cast<const float4*>(src + ((size_t)s * n + q) * 768 + c); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const float w = 1.f / (float)(i1 - i0 + 1); v.x *= w; v.y *= w; v.z *= w; v.w *= w;
  } else if (i1 >= 0) {
    const float4 v1 = *reinterpret_cast<const float4*>(src + ((size_t)s * n + i1) * 768 + c);
    v.x = 0.5f * (v.x + v1.x); v.y = 0.5f * (v.y + v1.y);
    v.z = 0.5f * (v.z + v1.z); v.w = 0.5f * (v.w + v1.w);
  }
  const size_t dstOff = ((size_t)s * nm + m) * 768 + c;
  *reinterpret_cast<float4*>(dst0 + dstOff) = v;
  *reinterpret_cast<float4*>(dst32 + dstOff) = v;
  if constexpr (ACT_F16) {
    const __half2 h0 = __floats2half2_rn(v.x * 0.015625f, v.y * 0.015625f);
    const __half2 h1 = __floats2half2_rn(v.z * 0.015625f, v.w * 0.015625f);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(dst16) + dstOff) = u;
  } else if constexpr (ACT_BF16) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(dst16 + dstOff) = u;
  }
}
__global__ void tomaUnmergeDeltaK(float* __restrict__ act, const float* __restrict__ actM,
                                  const float* __restrict__ actM0, const int* __restrict__ tok2m,
                                  int n, int nm, int ns, int C) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)ns * n * C;
  if (idx >= total) return;
  const int c = (int)(idx % C);
  const size_t row = idx / C;
  const int i = (int)(row % n);
  const int s = (int)(row / n);
  const int m = tok2m[i];
  const size_t midx = ((size_t)s * nm + m) * C + c;
  act[idx] += (actM[midx] - actM0[midx]);
}
__global__ void tomaTraceStepK(const int* __restrict__ dStepIdx, int sHost,
                               int* __restrict__ dTraceMode, int* __restrict__ dTraceNm,
                               int modeId, int nmVal, int maxSteps) {
  const int s = dStepIdx ? dStepIdx[0] : sHost;
  if (s >= 0 && s < maxSteps) { dTraceMode[s] = modeId; dTraceNm[s] = nmVal; }
}
inline void dtCondOffZero() {
  static const unsigned long long z[2] = {0, 0};
  CK(cudaMemcpyToSymbolAsync(LF_DT_OFF, z, sizeof z, 0, cudaMemcpyHostToDevice, STREAM));
}
// (#855b, fable, sample counts below five; not a score item) Every tuned form of this dispatcher asks rows == 5 * period, so a job
// with 1..4 samples ran gatedAddAdaLnVecK (one block a row) for all 48 calls of a step. gatedAddAdaLnW32K with one token a block
// is one warp a sample (sample = warp, row = sample * period + token; no shared memory, no block barrier), so a block of
// 32 * S threads is the same kernel on S samples. Float activations only (the bf16 / f16 activation state is armed for five
// samples); the call must have y, a residual and one output, as in the five-sample route. The kernel reads act and the
// conditioning before its PDL wait: act is written by the AdaLN kernels and ctln90 only, and a GEMM always stands between two
// of them (the call without y at block 0, straight after the aggregation, is not taken); bytes with AF3_PDL=0 are equal.
// Not byte-identical to the VecK form (another summation order): level 2 only, plain and --approx=1 jobs keep their bytes.
// OB0 warm diffusion ms, GH200, VecK -> this: 8a2 one sample 200 tokens 170.9 -> 167.5, 300 173.5 -> 162.2, 400 192.1 -> 182.4,
// 600 227.7 -> 212.6; three samples 175.8 -> 169.2, 205.0 -> 189.2, 277.9 -> 256.8, 408.6 -> 377.6; 16a2 one sample 184.6 ->
// 178.4, 199.5 -> 191.6, 228.6 -> 223.8, 271.4 -> 260.6; four samples 229.3 -> 214.1, 306.3 -> 287.1, -, 594.6 -> 563.5.
// Same seed, same sample, CA RMSD VecK to this 0.004 A (16-bit) / 0.08 A (8-bit) at 200 tokens, where the same sample of a
// five-sample job is 0.007 / 0.07 A away. AF3_GAA_W32_NS=0: off (the switch only turns it off: the level is the command line's).
inline bool gaaW32NsOk(size_t rows, int period, bool hasY, bool noRes, bool hasOut2, bool hasY2) {
  static const bool on = !(getenv("AF3_GAA_W32_NS") && !atoi(getenv("AF3_GAA_W32_NS")));
  static const bool preCond = !(getenv("AF3_PRECOND") && !atoi(getenv("AF3_PRECOND")));
  if (!on || !lfmath::allowApprox2() || !preCond || !hasY || noRes || hasOut2 || hasY2 || DT_ACT_BF16 || DT_ACT_F16) return false;
  if (period < actBf16MinN() || period > 65535 || (rows % (size_t)period) != 0) return false;
  const size_t ns = rows / (size_t)period;
  return ns >= 1 && ns <= 4 && hopperKernels() && tri90::smCount() >= 114;
}
// (#855a, fable: the one AdaLN kernel that was launched without PDL. AF3_GAA_VEC_PDL=0: plain launches, as before)
inline bool gaaVecPdl() { static const bool v = !(getenv("AF3_GAA_VEC_PDL") && !atoi(getenv("AF3_GAA_VEC_PDL"))); return v; }
template <class TO, class TI, bool RAW = false, int NW = 0, bool E8 = false, bool E8B = false>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96 : (NW ? NW * 32 : 1024),
                                  (NW == 6 || NW == 3) ? 8 : 1)
gatedAddAdaLnVecK(float* __restrict__ act, const TI* __restrict__ y, const TI* __restrict__ gate, int ldg,
                  const TI* __restrict__ scale, const TI* __restrict__ shift, int lds, TO* __restrict__ out,
                  int C, int period, bool noRes = false,
                  const TI* __restrict__ scale2 = nullptr, const TI* __restrict__ shift2 = nullptr, TO* __restrict__ out2 = nullptr,
                  const TI* __restrict__ y2 = nullptr, const TI* __restrict__ gate2 = nullptr, float e8 = 0.f) {
  PDL_WAIT();   // (#855a, fable: launched under PDL below; a plain launch passes this at once. An explicit trigger here was
                //  level at 200..400 and +1..3 % at 600 tokens, so the next kernel starts when this one ends)
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (scale2) { scale2 += oN; shift2 += oN; } if (gate) gate += oR; if (gate2) gate2 += oR; } }
  if constexpr (NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
    __shared__ float2 red3[3];
    unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
    int c = threadIdx.x * 8;
    float4 x0 = *(const float4*)(act + (size_t)r * 768 + c);
    float4 x1 = *(const float4*)(act + (size_t)r * 768 + c + 4);
    uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c));
    uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
    if (y) {
      uint4 yy8 = __ldg(reinterpret_cast<const uint4*>(y + (size_t)r * 768 + c));
      uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)pr * ldg + c));
      const half2* yh = (const half2*)&yy8; const half2* gh = (const half2*)&g8;
      float2 y0 = __half22float2(yh[0]), y1 = __half22float2(yh[1]), y2_ = __half22float2(yh[2]), y3 = __half22float2(yh[3]);
      float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2_ = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
      float4 u0 = make_float4(x0.x + y0.x * sigm(g0.x), x0.y + y0.y * sigm(g0.y), x0.z + y1.x * sigm(g1.x), x0.w + y1.y * sigm(g1.y));
      float4 u1 = make_float4(x1.x + y2_.x * sigm(g2_.x), x1.y + y2_.y * sigm(g2_.y), x1.z + y3.x * sigm(g3.x), x1.w + y3.y * sigm(g3.y));
      if (y2) {
        uint4 yy8b = __ldg(reinterpret_cast<const uint4*>(y2 + (size_t)r * 768 + c));
        uint4 g8b = __ldg(reinterpret_cast<const uint4*>(gate2 + (size_t)pr * ldg + c));
        const half2* yhb = (const half2*)&yy8b; const half2* ghb = (const half2*)&g8b;
        float2 yb0 = __half22float2(yhb[0]), yb1 = __half22float2(yhb[1]), yb2 = __half22float2(yhb[2]), yb3 = __half22float2(yhb[3]);
        float2 gb0 = __half22float2(ghb[0]), gb1 = __half22float2(ghb[1]), gb2 = __half22float2(ghb[2]), gb3 = __half22float2(ghb[3]);
        u0.x += yb0.x * sigm(gb0.x); u0.y += yb0.y * sigm(gb0.y); u0.z += yb1.x * sigm(gb1.x); u0.w += yb1.y * sigm(gb1.y);
        u1.x += yb2.x * sigm(gb2.x); u1.y += yb2.y * sigm(gb2.y); u1.z += yb3.x * sigm(gb3.x); u1.w += yb3.y * sigm(gb3.y);
      }
      *(float4*)(act + (size_t)r * 768 + c) = u0;
      *(float4*)(act + (size_t)r * 768 + c + 4) = u1;
      if (!noRes) { x0 = u0; x1 = u1; }
    }
    float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float ss = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((threadIdx.x & 31) == 0) red3[threadIdx.x >> 5] = make_float2(s, ss);
    const half2* sc2 = (const half2*)&sc8; const half2* sh2 = (const half2*)&sh8;
    float2 sc0 = __half22float2(sc2[0]), sc1 = __half22float2(sc2[1]), sc2_ = __half22float2(sc2[2]), sc3 = __half22float2(sc2[3]);
    float2 sh0 = __half22float2(sh2[0]), sh1 = __half22float2(sh2[1]), sh2_ = __half22float2(sh2[2]), sh3 = __half22float2(sh2[3]);
    auto adaH = [](float v) { return RAW ? v : sigmH(v); };
    sc0 = make_float2(adaH(sc0.x), adaH(sc0.y)); sc1 = make_float2(adaH(sc1.x), adaH(sc1.y));
    sc2_ = make_float2(adaH(sc2_.x), adaH(sc2_.y)); sc3 = make_float2(adaH(sc3.x), adaH(sc3.y));
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invC = 1.f / 768.f, mean = (r0.x + r1.x + r2.x) * invC;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invC - mean * mean, 0.f) + ADA_EPS);
    float n0x = (x0.x - mean) * inv, n0y = (x0.y - mean) * inv, n0z = (x0.z - mean) * inv, n0w = (x0.w - mean) * inv;
    float n1x = (x1.x - mean) * inv, n1y = (x1.y - mean) * inv, n1z = (x1.z - mean) * inv, n1w = (x1.w - mean) * inv;
    uint4 o8; half2* o2 = (half2*)&o8;
    o2[0] = __floats2half2_rn(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y);
    o2[1] = __floats2half2_rn(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y);
    o2[2] = __floats2half2_rn(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y);
    o2[3] = __floats2half2_rn(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y);
    if constexpr (E8) {    // (the output e4m3 at that scale, a byte an element at the element's index: the FP8 up projection's operand)
      auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
      const uint32_t lo = q2(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y) | (q2(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y) << 16);
      const uint32_t hi = q2(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y) | (q2(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y) << 16);
      *(uint2*)((uint8_t*)out + (size_t)r * 768 + c) = make_uint2(lo, hi);
    } else
    *(uint4*)(out + (size_t)r * 768 + c) = o8;
    if (out2) {
      uint4 sc8b = __ldg(reinterpret_cast<const uint4*>(scale2 + (size_t)pr * lds + c));
      uint4 sh8b = __ldg(reinterpret_cast<const uint4*>(shift2 + (size_t)pr * lds + c));
      const half2* sc2b = (const half2*)&sc8b; const half2* sh2b = (const half2*)&sh8b;
      float2 sb0 = __half22float2(sc2b[0]), sb1 = __half22float2(sc2b[1]), sb2 = __half22float2(sc2b[2]), sb3 = __half22float2(sc2b[3]);
      float2 hb0 = __half22float2(sh2b[0]), hb1 = __half22float2(sh2b[1]), hb2 = __half22float2(sh2b[2]), hb3 = __half22float2(sh2b[3]);
      sb0 = make_float2(adaH(sb0.x), adaH(sb0.y)); sb1 = make_float2(adaH(sb1.x), adaH(sb1.y));
      sb2 = make_float2(adaH(sb2.x), adaH(sb2.y)); sb3 = make_float2(adaH(sb3.x), adaH(sb3.y));
      uint4 o8b; half2* o2b = (half2*)&o8b;
      o2b[0] = __floats2half2_rn(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y);
      o2b[1] = __floats2half2_rn(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y);
      o2b[2] = __floats2half2_rn(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y);
      o2b[3] = __floats2half2_rn(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y);
      if constexpr (E8B) {
        auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
        const uint32_t lo = q2(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y) | (q2(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y) << 16);
        const uint32_t hi = q2(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y) | (q2(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y) << 16);
        *(uint2*)((uint8_t*)out2 + (size_t)r * 768 + c) = make_uint2(lo, hi);
      } else {
        *(uint4*)(out2 + (size_t)r * 768 + c) = o8b;
      }
    }
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
  int c = threadIdx.x * 4, nw = NW ? NW : (int)(blockDim.x >> 5), CC = NW ? NW * 128 : C;
  float4 x = *(const float4*)(act + (size_t)r * CC + c);
  float4 sc, sh;
  if (out) { sc = load4(scale + (size_t)pr * lds + c); sh = load4(shift + (size_t)pr * lds + c); }
  if (y) {
    float4 yy = load4(y + (size_t)r * CC + c), g = load4(gate + (size_t)pr * ldg + c);
    float4 u = make_float4(x.x + yy.x * sigm(g.x), x.y + yy.y * sigm(g.y), x.z + yy.z * sigm(g.z), x.w + yy.w * sigm(g.w));
    if (y2) {
      float4 yy2 = load4(y2 + (size_t)r * CC + c), g2 = load4(gate2 + (size_t)pr * ldg + c);
      u.x += yy2.x * sigm(g2.x); u.y += yy2.y * sigm(g2.y); u.z += yy2.z * sigm(g2.z); u.w += yy2.w * sigm(g2.w);
    }
    *(float4*)(act + (size_t)r * CC + c) = u;
    if (!noRes) x = u;
  }
  if (!out) return;
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = make_float2(s, ss);
  sc = make_float4(ADA(sc.x), ADA(sc.y), ADA(sc.z), ADA(sc.w));
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invC = 1.f / CC, mean = ts * invC;
  float inv = rsqrtf(fmaxf(tss * invC - mean * mean, 0.f) + ADA_EPS);
  float nx = (x.x - mean) * inv, ny = (x.y - mean) * inv, nz = (x.z - mean) * inv, nw_ = (x.w - mean) * inv;
  store4(out + (size_t)r * CC + c, sc.x * nx + sh.x, sc.y * ny + sh.y, sc.z * nz + sh.z, sc.w * nw_ + sh.w);
  if (out2) {
    float4 sc2 = load4(scale2 + (size_t)pr * lds + c), sh2 = load4(shift2 + (size_t)pr * lds + c);
    sc2 = make_float4(ADA(sc2.x), ADA(sc2.y), ADA(sc2.z), ADA(sc2.w));
    store4(out2 + (size_t)r * CC + c, sc2.x * nx + sh2.x, sc2.y * ny + sh2.y, sc2.z * nz + sh2.z, sc2.w * nw_ + sh2.w);
  }
}
// two f16 arrays [rows][K] to e4m3 at `sc` with their rows padded to Kp (zeros), eight elements a thread: the conditioning
// products' operands (cuBLASLt's FP8 GEMM has no algorithm for a K of 392)
__global__ void condE8K(const half* __restrict__ a, const half* __restrict__ b, uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, size_t rows, int K, int Kp, float sc) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned g8 = (unsigned)(Kp >> 3);
  if (t >= rows * g8) return;
  const size_t r = t / g8; const int c = (int)(t - r * g8) * 8;
  auto cv = [&](const half* src, uint8_t* dst) {
    uint2 o = make_uint2(0u, 0u);
    if (c < K) {
      const uint4 x = __ldg(reinterpret_cast<const uint4*>(src + r * K + c));
      const half2* h = reinterpret_cast<const half2*>(&x);
      uint16_t* o16 = reinterpret_cast<uint16_t*>(&o);
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[k]); const __nv_fp8x2_e4m3 e(make_float2(f.x * sc, f.y * sc)); o16[k] = *reinterpret_cast<const uint16_t*>(&e); }
    }
    *reinterpret_cast<uint2*>(dst + r * Kp + c) = o;
  };
  cv(a, a8); cv(b, b8);
}
// a K-major f16 weight [N][K] to e4m3 at `scale`, its rows padded to Kp
__global__ void condW8K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t N, int K, int Kp) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= N * Kp) return;
  const size_t n = e / Kp; const int k = (int)(e - n * Kp);
  const __nv_fp8_e4m3 v(k < K ? __half2float(w[n * K + k]) * scale : 0.f);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// [K, N] row-major f16 -> [N, K] row-major e4m3 at `scale` (once per process for preG wRaw)
__global__ void condW8TransK(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, int K, int N) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)K * N;
  if (e >= tot) return;
  const int k = (int)(e / N); const int n = (int)(e - (size_t)k * N);
  const __nv_fp8_e4m3 v(__half2float(w[e]) * scale);
  out[(size_t)n * K + k] = *reinterpret_cast<const uint8_t*>(&v);
}
// Plain LayerNorm [rows, C] f32 -> half + global absmax(|in|) in dMaxBits (zero host sync)
__global__ void __launch_bounds__(256, 6)
preCondLnMaxK(const float* __restrict__ in, half* __restrict__ outNorm, uint32_t* __restrict__ dMaxBits, size_t rows, int C,
              half* __restrict__ outRaw = nullptr, uint32_t* __restrict__ dNormBits = nullptr, uint32_t* __restrict__ dRawBits = nullptr) {
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  float mx = 0.f, nMx = 0.f, rMx = 0.f;
  int nBad = 0, rBad = 0;
  auto trackH = [](half h, float& m, int& bad) {
    const uint16_t u = __half_as_ushort(h);
    if ((u & 0x7c00u) == 0x7c00u) bad = 1;
    else m = fmaxf(m, fabsf(__half2float(h)));
  };
  if (row < rows) {
    const float* x = in + row * C;
    half* y = outNorm + row * C;
    half* yr = outRaw ? outRaw + row * C : nullptr;
    if (C == 384) {
      float xv[12], s = 0.f, v = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { const float a = x[lane + k * 32]; xv[k] = a; s += a; mx = fmaxf(mx, fabsf(a)); }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / 384.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { const float d = xv[k] - mean; v += d * d; }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const float inv = rsqrtf(v / 384.f + 1e-5f);
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        const half hn = __float2half_rn((xv[k] - mean) * inv);
        y[lane + k * 32] = hn;
        if (dNormBits) trackH(hn, nMx, nBad);
        if (yr) {
          const half hr = __float2half_rn(xv[k]);
          yr[lane + k * 32] = hr;
          if (dRawBits) trackH(hr, rMx, rBad);
        }
      }
    } else {
      float s = 0.f, v = 0.f;
      for (int c = lane; c < C; c += 32) { const float a = x[c]; s += a; mx = fmaxf(mx, fabsf(a)); }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      for (int c = lane; c < C; c += 32) { const float d = x[c] - mean; v += d * d; }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const float inv = rsqrtf(v / C + 1e-5f);
      for (int c = lane; c < C; c += 32) {
        const half hn = __float2half_rn((x[c] - mean) * inv);
        y[c] = hn;
        if (dNormBits) trackH(hn, nMx, nBad);
        if (yr) {
          const half hr = __float2half_rn(x[c]);
          yr[c] = hr;
          if (dRawBits) trackH(hr, rMx, rBad);
        }
      }
    }
  }
  if (dMaxBits) {
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    if (lane == 0 && mx > 0.f) atomicMax(dMaxBits, __float_as_uint(mx));
  }
  if (dNormBits) {
    for (int o = 16; o; o >>= 1) nMx = fmaxf(nMx, __shfl_xor_sync(~0u, nMx, o));
    const int anyBad = __any_sync(~0u, nBad);
    if (lane == 0 && (anyBad || nMx > 0.f)) atomicMax(dNormBits, anyBad ? 0x7fc00000u : __float_as_uint(nMx));
  }
  if (dRawBits) {
    for (int o = 16; o; o >>= 1) rMx = fmaxf(rMx, __shfl_xor_sync(~0u, rMx, o));
    const int anyBad = __any_sync(~0u, rBad);
    if (lane == 0 && (anyBad || rMx > 0.f)) atomicMax(dRawBits, anyBad ? 0x7fc00000u : __float_as_uint(rMx));
  }
}
// One-time weight L1 row-norm + bias absmax + nonfinite bound for preGLtGemm 16F safety proof.
// W is column-major [M, K] (W[k * M + m]), bias is [M].
__global__ void preGWeightBoundK(const half* __restrict__ W, const half* __restrict__ bias, int M, int K, uint32_t* __restrict__ dOut) {
  const int m = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  float l1f = 0.f, bmf = 0.f;
  int bad = 0;
  if (m < M) {
    double l1 = 0.0;
    for (int k = 0; k < K; ++k) {
      const uint16_t u = __half_as_ushort(W[(size_t)k * M + m]);
      if ((u & 0x7c00u) == 0x7c00u) bad = 1;
      else l1 += (double)fabsf(__half2float(__ushort_as_half(u)));
    }
    const uint16_t bu = __half_as_ushort(bias[m]);
    if ((bu & 0x7c00u) == 0x7c00u) bad = 1;
    else bmf = fabsf(__half2float(__ushort_as_half(bu)));
    l1f = (float)(l1 * 1.0001);
  }
  for (int o = 16; o; o >>= 1) {
    l1f = fmaxf(l1f, __shfl_xor_sync(~0u, l1f, o));
    bmf = fmaxf(bmf, __shfl_xor_sync(~0u, bmf, o));
  }
  const int anyBad = __any_sync(~0u, bad);
  if ((threadIdx.x & 31) == 0) {
    if (l1f > 0.f) atomicMax(dOut + 0, __float_as_uint(l1f));
    if (bmf > 0.f) atomicMax(dOut + 1, __float_as_uint(bmf));
    if (anyBad) atomicOr(dOut + 2, 1u);
  }
}
// Device-side f32 -> e4m3 quantization using absmax in *dMaxBits, writing 1/scale to *dInvScale (zero host sync)
__global__ void __launch_bounds__(256)
preCondQuant8K(const float* __restrict__ in, uint8_t* __restrict__ out8,
               const uint32_t* __restrict__ dMaxBits, float* __restrict__ dInvScale, size_t elems4) {
  const float mx = __uint_as_float(*dMaxBits);
  const float sc = mx > 0.f ? (448.f / mx) : 1.f;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *dInvScale = 1.f / sc;
  if (i >= elems4) return;
  const float4 f = reinterpret_cast<const float4*>(in)[i];
  const __nv_fp8x2_e4m3 e0(make_float2(f.x * sc, f.y * sc));
  const __nv_fp8x2_e4m3 e1(make_float2(f.z * sc, f.w * sc));
  const uint32_t packed = (uint32_t)*reinterpret_cast<const uint16_t*>(&e0) |
                          ((uint32_t)*reinterpret_cast<const uint16_t*>(&e1) << 16);
  reinterpret_cast<uint32_t*>(out8)[i] = packed;
}
// Adjacent CTAs process the same token across samples, reusing its conditioning in cache.
// Each warp covers 256 channels. Each load spans 128 consecutive channels so the FP32
// residual uses full sectors on both reads and writes.
template <bool RAW, bool Dual, bool PRE_COND = true, bool E8 = false, bool PRE_ACT = false, bool ACT_BF16 = false, bool V8 = false, bool E8X = false>
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__global__ void __launch_bounds__(96, (!RAW && !Dual && PRE_COND && !PRE_ACT) ? 20 : 0)
#else
__global__ void __launch_bounds__(96)
#endif
gatedAddAdaLnSamplesK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      const half* scale2, const half* shift2, half* out2, const half* y2, const half* gate2,
                      float e8 = 0.f, uint64_t aProp = 0) {
  constexpr int B = Dual ? 2 : 1;
  if (!PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  if constexpr (V8 && ACT_BF16 && !Dual && !RAW && PRE_COND) {
    // 8 contiguous BF16/half channels per lane (128-bit LDG/STG, 64-bit E8 STG): halves memory ops and
    // drops 2 SHFLs/warp while preserving the exact 4-wide reduction tree bit-for-bit.
    auto ldAct8 = [&](unsigned off, float4& v0, float4& v1) {
      const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(act) + off;
      uint4 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
                   : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p16), "l"(aPol) : "memory");
#else
      u = *reinterpret_cast<const uint4*>(p16);
#endif
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
      v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    auto stAct8 = [&](unsigned off, float4 v0, float4 v1) {
      __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + off;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y), b1 = __floats2bfloat162_rn(v0.z, v0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y), b3 = __floats2bfloat162_rn(v1.z, v1.w);
      uint4 u;
      u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
      u.z = *reinterpret_cast<const uint32_t*>(&b2); u.w = *reinterpret_cast<const uint32_t*>(&b3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(p16), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<uint4*>(p16) = u;
#endif
    };
    { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
      scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned c = (unsigned)(warp * 256 + lane * 8);
    const size_t token = blockIdx.y;
    const unsigned base = (blockIdx.x * (unsigned)period + (unsigned)blockIdx.y) * 768u + c;
    float4 v0, v1;
    ldAct8(base, v0, v1);
    const uint4 gCond  = __ldca(reinterpret_cast<const uint4*>(gate  + token * (unsigned)ldg + c));
    const uint4 scCond = __ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c));
    const uint4 shCond = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c));
    PDL_WAIT(); PDL_TRIGGER();
    const uint4 upd = *reinterpret_cast<const uint4*>(y + base);
    const half* gh = reinterpret_cast<const half*>(&gCond);
    const half* yh = reinterpret_cast<const half*>(&upd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      reinterpret_cast<float*>(&v0)[j] += __half2float(yh[j])     * sigmH(__half2float(gh[j]));
      reinterpret_cast<float*>(&v1)[j] += __half2float(yh[j + 4]) * sigmH(__half2float(gh[j + 4]));
    }
    stAct8(base, v0, v1);
    auto sum4 = [](float4 x) { return x.x + x.y + x.z + x.w; };
    auto sq4  = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
    float s  = sum4(v0) + sum4(v1);
    float ss = sq4(v0)  + sq4(v1);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    __shared__ float2 red[3];
    if (!lane) red[warp] = make_float2(s, ss);
    __syncthreads();
    const float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const half* sch = reinterpret_cast<const half*>(&scCond);
    const half* shh = reinterpret_cast<const half*>(&shCond);
    if constexpr (E8) {
      float ov[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ov[j]     = (sigmH(__half2float(sch[j]))     * ((reinterpret_cast<float*>(&v0)[j] - mean) * inv) + __half2float(shh[j]))     * e8;
        ov[j + 4] = (sigmH(__half2float(sch[j + 4])) * ((reinterpret_cast<float*>(&v1)[j] - mean) * inv) + __half2float(shh[j + 4])) * e8;
      }
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
      const __nv_fp8x2_e4m3 e2(make_float2(ov[4], ov[5])), e3(make_float2(ov[6], ov[7]));
      uint2 packed8;
      packed8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      packed8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base) = packed8;
    } else if constexpr (E8X) {
      // (fable, AF3_QKVG8=1 at up to 1,024 rows: the f16 output as ever, and the same values e4m3 at `e8` into out2 - the
      //  V + gate projection's input, as gatedAddAdaLnW32K<..., E8X> does above 1,024 rows)
      float ov[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ov[j]     = sigmH(__half2float(sch[j]))     * ((reinterpret_cast<float*>(&v0)[j] - mean) * inv) + __half2float(shh[j]);
        ov[j + 4] = sigmH(__half2float(sch[j + 4])) * ((reinterpret_cast<float*>(&v1)[j] - mean) * inv) + __half2float(shh[j + 4]);
      }
      uint4 packed;
      half* ph = reinterpret_cast<half*>(&packed);
#pragma unroll
      for (int j = 0; j < 8; ++j) ph[j] = __float2half(ov[j]);
      *reinterpret_cast<uint4*>(out + base) = packed;
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0] * e8, ov[1] * e8)), e1(make_float2(ov[2] * e8, ov[3] * e8));
      const __nv_fp8x2_e4m3 e2(make_float2(ov[4] * e8, ov[5] * e8)), e3(make_float2(ov[6] * e8, ov[7] * e8));
      uint2 packed8;
      packed8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      packed8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out2) + base) = packed8;
    } else {
      uint4 packed;
      half* ph = reinterpret_cast<half*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ph[j]     = __float2half(sigmH(__half2float(sch[j]))     * ((reinterpret_cast<float*>(&v0)[j] - mean) * inv) + __half2float(shh[j]));
        ph[j + 4] = __float2half(sigmH(__half2float(sch[j + 4])) * ((reinterpret_cast<float*>(&v1)[j] - mean) * inv) + __half2float(shh[j + 4]));
      }
      *reinterpret_cast<uint4*>(out + base) = packed;
    }
    return;
  }
  auto ldAct4 = [&](unsigned off) -> float4 {
    if constexpr (ACT_BF16) {
      const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(act) + off;
      uint2 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("ld.global.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;\n" : "=r"(u.x), "=r"(u.y) : "l"(p16), "l"(aPol) : "memory");
#else
      u = *reinterpret_cast<const uint2*>(p16);
#endif
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      const float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      float4 r;
      asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                   : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr), "l"(aPol) : "memory");
      return r;
#else
      return *reinterpret_cast<const float4*>(ptr);
#endif
    }
  };
  auto stAct4 = [&](unsigned off, float4 r) {
    if constexpr (ACT_BF16) {
      __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + off;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(r.x, r.y), b1 = __floats2bfloat162_rn(r.z, r.w);
      uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;\n" :: "l"(p16), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *reinterpret_cast<uint2*>(p16) = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  // (opus-55-opt-h100) the conditioning - gate, scale, shift: the step's, written before the sampler - read BEFORE the
  // programmatic wait, under the previous kernel's tail; PRE_ACT/PRE_ACT0 also hoist both FP32 residual reads (act is
  // written 3-4 kernels earlier, never by the preceding GEMM). Avoid precomputing sigmH before PDL_WAIT so ptxas does
  // not sink 12 MUFU.TANH instructions ahead of the critical post-PDL y LDGs.
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y;
    if constexpr (Dual) { scale2 += dtOff.x; shift2 += dtOff.x; gate2 += dtOff.y; } }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned c = (unsigned)(warp * 256 + lane * 4);
  const size_t token = blockIdx.y;
  const unsigned base = (blockIdx.x * (unsigned)period + (unsigned)blockIdx.y) * 768u + c;
  constexpr bool PRE_ACT0 = !PRE_ACT && PRE_COND && !RAW && !Dual;
  float4 v[2];
  uint2 update[B][2], cond[B][3][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (PRE_ACT || PRE_ACT0) v[h] = ldAct4(base + h * 128);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      cond[b][0][h] = __ldca(reinterpret_cast<const uint2*>((b ? gate2 : gate) + token * (unsigned)ldg + c + h * 128));
      cond[b][1][h] = __ldca(reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * (unsigned)lds + c + h * 128));
      cond[b][2][h] = __ldca(reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * (unsigned)lds + c + h * 128));
    }
  }
  if (PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (!PRE_ACT && !PRE_ACT0) {
      v[h] = ldAct4(base + h * 128);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]))
                              : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]));
        reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * sgv;
      }
    }
    stAct4(base + h * 128, v[h]);
  }
  // Reconstruct the original groups of eight before combining halves (old XOR 16).
  // Adjacent lanes now hold identical partials, so the remaining XORs stop at 2.
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 red[3];
  if (!lane) red[warp] = make_float2(s, ss);
  __syncthreads();
  float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if constexpr (E8) {
        float ov[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
          float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j])
                          : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]));
          float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
          ov[j] = (scv * norm + sh) * e8;
        }
        const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
        const uint32_t packed4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) |
                                 ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b ? out2 : out) + base + h * 128) = packed4;
      } else {
        uint2 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
          float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j])
                          : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]));
          float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
          reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
        }
        *reinterpret_cast<uint2*>((b ? out2 : out) + base + h * 128) = packed;
      }
    }
  }
}

// (Gemini, after ChatGPT: bundle K_TOK x 5 independent 96-thread sample groups in one 480- or 960-thread CTA so
// GigaThread dispatches 5x-10x fewer CTAs while preserving the same total useful warps, per-sample
// barrier.cta.sync (grp+1), 96 (no cross-sample sync), and 5x L1 reuse of gate/scale/shift.)
template <bool RAW, int K_TOK, bool PRE_COND = true, bool E8 = false, bool PRE_ACT = false>
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__global__ void __launch_bounds__(K_TOK * 480, (!RAW && PRE_COND && !PRE_ACT) ? (4 / K_TOK) : 0)
#else
__global__ void __launch_bounds__(K_TOK * 480)
#endif
gatedAddAdaLnBundledK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      float e8 = 0.f, uint64_t aProp = 0) {
  constexpr int NGRP = K_TOK * 5;
  if (!PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  auto ldAct4 = [&](const float* ptr) -> float4 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 r;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr), "l"(aPol) : "memory");
    return r;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
  };
  auto stAct4 = [&](float* ptr, float4 r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = r;
#endif
  };
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int wAll = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int grp = wAll / 3, warp = wAll - grp * 3;
  const int tokOff = (K_TOK == 1) ? 0 : (grp >= 5 ? 1 : 0);
  const int sample = (K_TOK == 1) ? grp : (grp - tokOff * 5);
  const size_t token = (size_t)blockIdx.x * (size_t)K_TOK + (size_t)tokOff;
  const bool inBounds = (K_TOK == 1) || (token < (size_t)period);
  const unsigned c = (unsigned)(warp * 256 + lane * 4);
  const unsigned base = ((unsigned)sample * (unsigned)period + (unsigned)token) * 768u + c;
  constexpr bool PRE_ACT0 = !PRE_ACT && PRE_COND && !RAW;
  float4 v[2];
  uint2 update[2], cond[3][2];
  if (inBounds) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (PRE_ACT || PRE_ACT0) v[h] = ldAct4(act + base + h * 128);
      cond[0][h] = __ldca(reinterpret_cast<const uint2*>(gate  + token * (unsigned)ldg + c + h * 128));
      cond[1][h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c + h * 128));
      cond[2][h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c + h * 128));
    }
  }
  if (PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  if (!inBounds) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (!PRE_ACT && !PRE_ACT0) v[h] = ldAct4(act + base + h * 128);
    update[h] = *reinterpret_cast<const uint2*>(y + base + h * 128);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&cond[0][h])[j]))
                            : sigmH(__half2float(reinterpret_cast<const half*>(&cond[0][h])[j]));
      reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[h])[j]) * sgv;
    }
    stAct4(act + base + h * 128, v[h]);
  }
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 red[NGRP][3];
  if (!lane) red[grp][warp] = make_float2(s, ss);
  __syncwarp();
  asm volatile("barrier.cta.sync %0, 96;\n" :: "r"(grp + 1) : "memory");
  float mean = (red[grp][0].x + red[grp][1].x + red[grp][2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[grp][0].y + red[grp][1].y + red[grp][2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (E8) {
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[1][h])[j])
                        : sigmH(__half2float(reinterpret_cast<const half*>(&cond[1][h])[j]));
        float sh = __half2float(reinterpret_cast<const half*>(&cond[2][h])[j]);
        ov[j] = (scv * norm + sh) * e8;
      }
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
      const uint32_t packed4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) |
                               ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) = packed4;
    } else {
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[1][h])[j])
                        : sigmH(__half2float(reinterpret_cast<const half*>(&cond[1][h])[j]));
        float sh = __half2float(reinterpret_cast<const half*>(&cond[2][h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
      }
      *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
    }
  }
}

// (fable #867, 12-24) A fixed orthogonal mix of the 8 consecutive channels one thread holds,
// applied before the e4m3 conversion of the row the Q / K / V / gate projection reads (dt.x8). The LN output has a few huge
// channels that meet large weights; mixed in groups of 8 their code errors spread and average. The projection's e4m3 weight
// pack carries the transposed mix (x8MixRowsK), so the product is the same function. Scaling without a square root (ChatGPT):
// the writer codes (M x) * 4 where it coded x * 16 (x' = M x / 4, e8 = 4), the pack holds M^T W / 2; M M^T = 8 I.
// Requested by a NEGATIVE e8 (-4): no new template instance. M[c = 2p + l][k = 2q + m] = S4[p][q] * (l & m ? -1 : 1),
// S4[p][q] = -1 iff popc(p & rev2(q)) is odd: exactly the butterfly below (pairs across the four half2, then the lane pair).
__device__ __forceinline__ void x8Mix8H(__half2& a, __half2& b, __half2& c, __half2& d) {
  const __half2 s0 = __hadd2(a, b), d0 = __hsub2(a, b), s1 = __hadd2(c, d), d1 = __hsub2(c, d);
  const __half2 t0 = __hadd2(s0, s1), t1 = __hsub2(s0, s1), t2 = __hadd2(d0, d1), t3 = __hsub2(d0, d1);
  const __half2 w0 = __lowhigh2highlow(t0), w1 = __lowhigh2highlow(t1), w2 = __lowhigh2highlow(t2), w3 = __lowhigh2highlow(t3);
  a = __halves2half2(__low2half(__hadd2(t0, w0)), __low2half(__hsub2(t0, w0)));
  b = __halves2half2(__low2half(__hadd2(t1, w1)), __low2half(__hsub2(t1, w1)));
  c = __halves2half2(__low2half(__hadd2(t2, w2)), __low2half(__hsub2(t2, w2)));
  d = __halves2half2(__low2half(__hadd2(t3, w3)), __low2half(__hsub2(t3, w3)));
}
// the request (set by the block around its LN call) and the writer's answer (set where a mixing writer is launched): the
// block builds its e4m3 pack from what the writer DID, so a writer without the mix leaves the plain pack in use
inline LF_TLS bool ADALN_X8_MIX = false;
inline LF_TLS bool ADALN_X8_MIXED = false;
// CALL ONLY in the argument path of a kernel that tests e8 < 0 (gatedAddAdaLnW32K FAST_A2 e4m3 instances, adaLnNoResW32K<true, *>):
// any other writer would multiply by the negative scale and write a wrong row.
inline float adalnE8Mix(float e8) {
  if (!ADALN_X8_MIX) return e8;
  ADALN_X8_MIXED = true;
  return -0.25f * e8;
}
// rows of a (C, N) row-major f16 weight mixed in groups of 8: W'[8g + k][o] = 1/2 sum_c M[c][k] W[8g + c][o]
__global__ void x8MixRowsK(const half* __restrict__ src, half* __restrict__ dst, int C, int N) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)(C / 8) * (size_t)N) return;
  const size_t g = e / (size_t)N, o = e - g * (size_t)N;
  float v[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) { v[c] = __half2float(src[(g * 8 + c) * (size_t)N + o]); }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int q = k >> 1, m = k & 1, rq = ((q & 1) << 1) | (q >> 1);
    float t = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int pp = c >> 1, l = c & 1;
      const bool neg = ((__popc(pp & rq) & 1) != 0) != ((l & m) != 0);
      t += neg ? -v[c] : v[c];
    }
    dst[(g * 8 + k) * (size_t)N + o] = __float2half(0.5f * t);
  }
}
// 1-warp-per-sample (32 thr = 24 elems/lane, 0 B SMEM, 0 CTA barriers) byte-exact bundled GAA:
// Uses 3 virtual warps (j=0..2 over v[2j], v[2j+1]) + level-by-level XOR 16,8,4,2 to match
// gatedAddAdaLnBundledK bit-for-bit, with all 6 scale/shift loads hoisted (either before PDL_WAIT
// when PRE_ALL=true, or batched before reduction when PRE_ALL=false) to prevent late-load serialization.
inline LF_TLS int ADALN_Y8 = 0; // (#1238, AF3_DIFF_Y8=1 e5m2 / 2 e4m3 x0.25: 1-byte y input format for gatedAddAdaLnW32K, cleared on consume)
template <bool RAW, int K_TOK, bool E8 = false, bool PRE_ALL = true, bool ACT_BF16 = false, bool V8 = false, bool MB5 = false, bool E8X = false, bool FAST_A2 = false, bool ACT_F16 = false, bool BCAST = false, bool SH_COND = false, int Y8_FMT = 0>
__global__ void __launch_bounds__(K_TOK * 160, (K_TOK == 2) ? 2 : (SH_COND ? 8 : (Y8_FMT ? 6 : (MB5 ? 5 : 4))))
gatedAddAdaLnW32K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                  const half* scale, const half* shift, int lds, half* out, int period,
                  float e8 = 0.f, uint64_t aProp = 0, uint8_t* out8 = nullptr) {
  bool x8mix = false;                           // (#867: a negative scale asks for the 8-channel mix; only the half2 e4m3 sites
  if constexpr (FAST_A2 && V8 && ACT_BF16 && !RAW && PRE_ALL && (E8 || E8X)) { x8mix = e8 < 0.f; e8 = fabsf(e8); }   //  honour it, every other instance is unchanged)
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  if constexpr (V8 && ACT_BF16 && !RAW && PRE_ALL) {
    // 8 contiguous BF16/half channels per lane across 3 virtual warps (128-bit LDG/STG, 64-bit E8 STG):
    // halves memory ops (25+6 -> 13+3 LDG, 12 -> 6 STG) and drops 6 SHFLs (36 -> 30) bit-identically.
    // MB5=true defers BF16->FP32 unpack past PDL_WAIT (keeping raw uint4 aRaw[3] + gCond/scCond/shCond
    // pre-PDL) with direct .x/.y/.z/.w component access -> R72, 0 B stack, 5 CTAs/SM (660/wave on SXM).
    auto ldAct8Raw = [&](unsigned off) -> uint4 {
      const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(act) + off;
      uint4 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
                   : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p16), "l"(aPol) : "memory");
#else
      u = *reinterpret_cast<const uint4*>(p16);
#endif
      return u;
    };
    auto ldAct8 = [&](unsigned off, float4& v0, float4& v1) {
      const uint4 u = ldAct8Raw(off);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
      v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    auto stAct8 = [&](unsigned off, float4 v0, float4 v1) {
      __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + off;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y), b1 = __floats2bfloat162_rn(v0.z, v0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y), b3 = __floats2bfloat162_rn(v1.z, v1.w);
      uint4 u;
      u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
      u.z = *reinterpret_cast<const uint32_t*>(&b2); u.w = *reinterpret_cast<const uint32_t*>(&b3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(p16), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<uint4*>(p16) = u;
#endif
    };
    { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
      scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tokOff = (K_TOK == 1) ? 0 : (warp >= 5 ? 1 : 0);
    const int sample = (K_TOK == 1) ? warp : (warp - tokOff * 5);
    const size_t token = (size_t)blockIdx.x * (size_t)K_TOK + (size_t)tokOff;
    const bool inBounds = (K_TOK == 1) || (token < (size_t)period);
    const unsigned c0 = (unsigned)(lane * 8);
    const unsigned base = ((unsigned)sample * (unsigned)period + (unsigned)token) * 768u + c0;
    auto sigmH2c = [](__half2 x, __half2 c) __attribute__((always_inline)) -> __half2 {
      const __half2 h05 = __float2half2_rn(0.5f);
      __half2 hx = __hmul2(x, h05);
      uint32_t t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
#else
      const float2 fx = __half22float2(hx);
      const __half2 th = __floats2half2_rn(tanhf(fx.x), tanhf(fx.y));
      t = *reinterpret_cast<const uint32_t*>(&th);
#endif
      return __hfma2(c, *reinterpret_cast<const __half2*>(&t), c);
    };
    auto sigmH2u4c = [&](uint4 u, __half2 c) __attribute__((always_inline)) -> uint4 {
      __half2* hh = reinterpret_cast<__half2*>(&u);
      hh[0] = sigmH2c(hh[0], c); hh[1] = sigmH2c(hh[1], c); hh[2] = sigmH2c(hh[2], c); hh[3] = sigmH2c(hh[3], c);
      return u;
    };
    if constexpr (SH_COND && K_TOK == 1 && ACT_F16 && FAST_A2 && !E8X) {
      // (CARBON Wave 6 SH_COND + Danial Gharaie 5-sample reuse: 3 warps load/transform gate/scale/shift into 4608B SMEM,
      //  5 warps read post-PDL -> 47-48 regs, 8 CTAs/SM, bit-exact)
      __shared__ uint4 sCond[3][3][32];
      uint4 aRaw[3];
      const __half2 h05_64 = __float2half2_rn((Y8_FMT == 2) ? (0.5f / 16.f) : (0.5f / 64.f)), h05 = __float2half2_rn(0.5f);
#pragma unroll
      for (int h = 0; h < 3; ++h) aRaw[h] = ldAct8Raw(base + h * 256);
      if (warp == 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[0][h][lane] = sigmH2u4c(__ldca(reinterpret_cast<const uint4*>(gate + token * (unsigned)ldg + c0 + h * 256)), h05_64);
      } else if (warp == 1) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[1][h][lane] = sigmH2u4c(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + h * 256)), h05);
      } else if (warp == 2) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[2][h][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + h * 256));
      }
      __syncthreads();
      PDL_WAIT();
      PDL_TRIGGER();
      auto cvtE8x4 = [](__half2 a, __half2 b) __attribute__((always_inline)) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(*reinterpret_cast<const uint32_t*>(&a)));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
        return (uint32_t)lo | ((uint32_t)hi << 16);
#else
        const __nv_fp8x2_e4m3 e0(__half22float2(a)), e1(__half22float2(b));
        return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
#endif
      };
      uint4 upd[Y8_FMT ? 1 : 3];
      uint2 upd8[Y8_FMT ? 3 : 1];
      if constexpr (Y8_FMT > 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h) upd8[h] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(y) + base + h * 256);
      } else {
#pragma unroll
        for (int h = 0; h < 3; ++h) upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
      }
      float s = 0.f, ss = 0.f;
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 gS = sCond[0][h][lane];
        const __half2* g2 = reinterpret_cast<const __half2*>(&gS);
        uint4 yU;
        if constexpr (Y8_FMT > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if constexpr (Y8_FMT == 1) {
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.x) : "h"((uint16_t)(upd8[h].x & 0xffffu)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.y) : "h"((uint16_t)(upd8[h].x >> 16)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.z) : "h"((uint16_t)(upd8[h].y & 0xffffu)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.w) : "h"((uint16_t)(upd8[h].y >> 16)));
          } else {
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.x) : "h"((uint16_t)(upd8[h].x & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.y) : "h"((uint16_t)(upd8[h].x >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.z) : "h"((uint16_t)(upd8[h].y & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.w) : "h"((uint16_t)(upd8[h].y >> 16)));
          }
#else
          yU = make_uint4(0u, 0u, 0u, 0u);
#endif
        } else {
          yU = upd[h];
        }
        const __half2* y2 = reinterpret_cast<const __half2*>(&yU);
        __half2* a2 = reinterpret_cast<__half2*>(&aRaw[h]);
        a2[0] = __hfma2(y2[0], g2[0], a2[0]); a2[1] = __hfma2(y2[1], g2[1], a2[1]);
        a2[2] = __hfma2(y2[2], g2[2], a2[2]); a2[3] = __hfma2(y2[3], g2[3], a2[3]);
        {
          __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + base + h * 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
                       :: "l"(p16), "r"(aRaw[h].x), "r"(aRaw[h].y), "r"(aRaw[h].z), "r"(aRaw[h].w), "l"(aPol) : "memory");
#else
          *reinterpret_cast<uint4*>(p16) = aRaw[h];
#endif
        }
        const float2 f0 = __half22float2(a2[0]), f1 = __half22float2(a2[1]);
        const float2 f2 = __half22float2(a2[2]), f3 = __half22float2(a2[3]);
        s  += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
        ss += fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)))
            + fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)));
      }
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) {
        s  += __shfl_xor_sync(~0u, s, o);
        ss += __shfl_xor_sync(~0u, ss, o);
      }
      const float mean = s * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS * (1.f / 4096.f));
      const __half2 invH2 = __float2half2_rn(inv), meanH2 = __float2half2_rn(mean), e8h2 = __float2half2_rn(e8);
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 scS = sCond[1][h][lane];
        const uint4 shS = sCond[2][h][lane];
        const __half2* sc2 = reinterpret_cast<const __half2*>(&scS);
        const __half2* sh2 = reinterpret_cast<const __half2*>(&shS);
        const __half2* a2 = reinterpret_cast<const __half2*>(&aRaw[h]);
        const __half2 y01 = __hfma2(__hmul2(sc2[0], invH2), __hsub2(a2[0], meanH2), sh2[0]);
        const __half2 y23 = __hfma2(__hmul2(sc2[1], invH2), __hsub2(a2[1], meanH2), sh2[1]);
        const __half2 y45 = __hfma2(__hmul2(sc2[2], invH2), __hsub2(a2[2], meanH2), sh2[2]);
        const __half2 y67 = __hfma2(__hmul2(sc2[3], invH2), __hsub2(a2[3], meanH2), sh2[3]);
        if constexpr (E8) {
          uint2 packed8;
          { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
            if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
            packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
            packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) = packed8;
        } else {
          uint4 packed; __half2* p2 = reinterpret_cast<__half2*>(&packed);
          p2[0] = y01; p2[1] = y23; p2[2] = y45; p2[3] = y67;
          if constexpr (!E8X) { const DTrim16 xt((uint32_t)e8); packed = make_uint4(xt(packed.x), xt(packed.y), xt(packed.z), xt(packed.w)); }   // (#1131)
          *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
        }
      }
      return;
    }
    float4 v0[ACT_F16 ? 1 : 3], v1[ACT_F16 ? 1 : 3];
    uint4 aRaw[(MB5 || ACT_F16) ? 3 : 1];
    uint4 gCond[3], scCond[3], shCond[3];
    if constexpr (BCAST && K_TOK == 1 && ACT_F16 && FAST_A2) {
      // (Danial Gharaie, pre-transformed SMEM conditioning broadcast: 3 warps load/transform gate/scale/shift once -> 5 warps read pre-PDL; bit-exact)
      __shared__ uint4 sCond[3][3][32];
      const __half2 h05_64 = __float2half2_rn((Y8_FMT == 2) ? (0.5f / 16.f) : (0.5f / 64.f)), h05 = __float2half2_rn(0.5f);
#pragma unroll
      for (int h = 0; h < 3; ++h) aRaw[h] = ldAct8Raw(base + h * 256);
      if (warp == 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[0][h][lane] = sigmH2u4c(__ldca(reinterpret_cast<const uint4*>(gate + token * (unsigned)ldg + c0 + h * 256)), h05_64);
      } else if (warp == 1) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[1][h][lane] = sigmH2u4c(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + h * 256)), h05);
      } else if (warp == 2) {
#pragma unroll
        for (int h = 0; h < 3; ++h)
          sCond[2][h][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + h * 256));
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        gCond[h]  = sCond[0][h][lane];
        scCond[h] = sCond[1][h][lane];
        shCond[h] = sCond[2][h][lane];
      }
    } else if (inBounds) {
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        if constexpr (MB5 || ACT_F16) aRaw[h] = ldAct8Raw(base + h * 256);
        else ldAct8(base + h * 256, v0[h], v1[h]);
        gCond[h]  = __ldca(reinterpret_cast<const uint4*>(gate  + token * (unsigned)ldg + c0 + h * 256));
        scCond[h] = __ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + h * 256));
        shCond[h] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + h * 256));
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
    if (!inBounds) return;
    if constexpr (FAST_A2 && ACT_F16) {
      // #514 (ChatGPT/Gemini): dt.act16 stored as FP16 x (1/64) -> zero BF16 unpack/pack, HFMA2 add + centered overflow-safe HFMA2 norm!
      auto cvtE8x4 = [](__half2 a, __half2 b) __attribute__((always_inline)) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(*reinterpret_cast<const uint32_t*>(&a)));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
        return (uint32_t)lo | ((uint32_t)hi << 16);
#else
        const __nv_fp8x2_e4m3 e0(__half22float2(a)), e1(__half22float2(b));
        return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
#endif
      };
      uint4 upd[Y8_FMT ? 1 : 3];
      uint2 upd8[Y8_FMT ? 3 : 1];
      if constexpr (Y8_FMT > 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h) upd8[h] = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(y) + base + h * 256);
      } else {
#pragma unroll
        for (int h = 0; h < 3; ++h) upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
      }
      const __half2 h05_64 = __float2half2_rn((Y8_FMT == 2) ? (0.5f / 16.f) : (0.5f / 64.f)), h05 = __float2half2_rn(0.5f);
      float s = 0.f, ss = 0.f;
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 gS = (BCAST && K_TOK == 1) ? gCond[h] : sigmH2u4c(gCond[h], h05_64);
        const __half2* g2 = reinterpret_cast<const __half2*>(&gS);
        uint4 yU;
        if constexpr (Y8_FMT > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if constexpr (Y8_FMT == 1) {
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.x) : "h"((uint16_t)(upd8[h].x & 0xffffu)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.y) : "h"((uint16_t)(upd8[h].x >> 16)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.z) : "h"((uint16_t)(upd8[h].y & 0xffffu)));
            asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(yU.w) : "h"((uint16_t)(upd8[h].y >> 16)));
          } else {
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.x) : "h"((uint16_t)(upd8[h].x & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.y) : "h"((uint16_t)(upd8[h].x >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.z) : "h"((uint16_t)(upd8[h].y & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(yU.w) : "h"((uint16_t)(upd8[h].y >> 16)));
          }
#else
          yU = make_uint4(0u, 0u, 0u, 0u);
#endif
        } else {
          yU = upd[h];
        }
        const __half2* y2 = reinterpret_cast<const __half2*>(&yU);
        __half2* a2 = reinterpret_cast<__half2*>(&aRaw[h]);
        a2[0] = __hfma2(y2[0], g2[0], a2[0]); a2[1] = __hfma2(y2[1], g2[1], a2[1]);
        a2[2] = __hfma2(y2[2], g2[2], a2[2]); a2[3] = __hfma2(y2[3], g2[3], a2[3]);
        {
          __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + base + h * 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;\n"
                       :: "l"(p16), "r"(aRaw[h].x), "r"(aRaw[h].y), "r"(aRaw[h].z), "r"(aRaw[h].w), "l"(aPol) : "memory");
#else
          *reinterpret_cast<uint4*>(p16) = aRaw[h];
#endif
        }
        const float2 f0 = __half22float2(a2[0]), f1 = __half22float2(a2[1]);
        const float2 f2 = __half22float2(a2[2]), f3 = __half22float2(a2[3]);
        s  += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
        ss += fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)))
            + fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)));
      }
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) {
        s  += __shfl_xor_sync(~0u, s, o);
        ss += __shfl_xor_sync(~0u, ss, o);
      }
      const float mean = s * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS * (1.f / 4096.f));
      const __half2 invH2 = __float2half2_rn(inv), meanH2 = __float2half2_rn(mean), e8h2 = __float2half2_rn(e8);
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 scS = (BCAST && K_TOK == 1) ? scCond[h] : sigmH2u4c(scCond[h], h05);
        const __half2* sc2 = reinterpret_cast<const __half2*>(&scS);
        const __half2* sh2 = reinterpret_cast<const __half2*>(&shCond[h]);
        const __half2* a2 = reinterpret_cast<const __half2*>(&aRaw[h]);
        const __half2 y01 = __hfma2(__hmul2(sc2[0], invH2), __hsub2(a2[0], meanH2), sh2[0]);
        const __half2 y23 = __hfma2(__hmul2(sc2[1], invH2), __hsub2(a2[1], meanH2), sh2[1]);
        const __half2 y45 = __hfma2(__hmul2(sc2[2], invH2), __hsub2(a2[2], meanH2), sh2[2]);
        const __half2 y67 = __hfma2(__hmul2(sc2[3], invH2), __hsub2(a2[3], meanH2), sh2[3]);
        if constexpr (E8) {
          uint2 packed8;
          { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
            if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
            packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
            packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) = packed8;
        } else if constexpr (E8X) {
          uint4 packed; __half2* p2 = reinterpret_cast<__half2*>(&packed);
          p2[0] = y01; p2[1] = y23; p2[2] = y45; p2[3] = y67;
          *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
          uint2 packed8;
          { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
            if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
            packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
            packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
          *reinterpret_cast<uint2*>(out8 + base + h * 256) = packed8;
        } else {
          uint4 packed; __half2* p2 = reinterpret_cast<__half2*>(&packed);
          p2[0] = y01; p2[1] = y23; p2[2] = y45; p2[3] = y67;
          { const DTrim16 xt((uint32_t)e8); packed = make_uint4(xt(packed.x), xt(packed.y), xt(packed.z), xt(packed.w)); }   // (#1131)
          *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
        }
      }
      return;
    }
    if constexpr (FAST_A2) {
      // approx=2 fast path (gemini): packed f16x2 tanh sigmoid, HMUL2 gate, 10-SHFL reduction, HFMA2 AdaLN, native e4m3x2.f16x2.
      auto sigmH2 = [](__half2 x) __attribute__((always_inline)) -> __half2 {
        const __half2 h05 = __float2half2_rn(0.5f);
        __half2 hx = __hmul2(x, h05);
        uint32_t t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
#else
        const float2 fx = __half22float2(hx);
        const __half2 th = __floats2half2_rn(tanhf(fx.x), tanhf(fx.y));
        t = *reinterpret_cast<const uint32_t*>(&th);
#endif
        return __hfma2(h05, *reinterpret_cast<const __half2*>(&t), h05);
      };
      auto sigmH2u4 = [&](uint4 u) __attribute__((always_inline)) -> uint4 {
        __half2* hh = reinterpret_cast<__half2*>(&u);
        hh[0] = sigmH2(hh[0]); hh[1] = sigmH2(hh[1]); hh[2] = sigmH2(hh[2]); hh[3] = sigmH2(hh[3]);
        return u;
      };
      auto cvtE8x4 = [](__half2 a, __half2 b) __attribute__((always_inline)) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(*reinterpret_cast<const uint32_t*>(&a)));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
        return (uint32_t)lo | ((uint32_t)hi << 16);
#else
        const __nv_fp8x2_e4m3 e0(__half22float2(a)), e1(__half22float2(b));
        return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
#endif
      };
      uint4 upd[3];
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
      }
      float s = 0.f, ss = 0.f;
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 gS = sigmH2u4(gCond[h]);
        const __half2* g2 = reinterpret_cast<const __half2*>(&gS);
        const __half2* y2 = reinterpret_cast<const __half2*>(&upd[h]);
        const float2 d0 = __half22float2(__hmul2(y2[0], g2[0]));
        const float2 d1 = __half22float2(__hmul2(y2[1], g2[1]));
        const float2 d2 = __half22float2(__hmul2(y2[2], g2[2]));
        const float2 d3 = __half22float2(__hmul2(y2[3], g2[3]));
        float4 a0, a1;
        if constexpr (MB5) {
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].w));
          a0 = make_float4(f0.x + d0.x, f0.y + d0.y, f1.x + d1.x, f1.y + d1.y);
          a1 = make_float4(f2.x + d2.x, f2.y + d2.y, f3.x + d3.x, f3.y + d3.y);
        } else {
          a0 = make_float4(v0[h].x + d0.x, v0[h].y + d0.y, v0[h].z + d1.x, v0[h].w + d1.y);
          a1 = make_float4(v1[h].x + d2.x, v1[h].y + d2.y, v1[h].z + d3.x, v1[h].w + d3.y);
        }
        v0[h] = a0; v1[h] = a1;
        stAct8(base + h * 256, a0, a1);
        s  += (a0.x + a0.y) + (a0.z + a0.w) + (a1.x + a1.y) + (a1.z + a1.w);
        ss += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, a0.w * a0.w)))
            + fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)));
      }
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) {
        s  += __shfl_xor_sync(~0u, s, o);
        ss += __shfl_xor_sync(~0u, ss, o);
      }
      const float mean = s * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const float negMeanInv = -mean * inv;
      const __half2 e8h2 = __float2half2_rn(e8);
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const uint4 scS = sigmH2u4(scCond[h]);
        const __half2* sc2 = reinterpret_cast<const __half2*>(&scS);
        const __half2* sh2 = reinterpret_cast<const __half2*>(&shCond[h]);
        const float4 a0 = v0[h], a1 = v1[h];
        const __half2 n01 = __floats2half2_rn(fmaf(a0.x, inv, negMeanInv), fmaf(a0.y, inv, negMeanInv));
        const __half2 n23 = __floats2half2_rn(fmaf(a0.z, inv, negMeanInv), fmaf(a0.w, inv, negMeanInv));
        const __half2 n45 = __floats2half2_rn(fmaf(a1.x, inv, negMeanInv), fmaf(a1.y, inv, negMeanInv));
        const __half2 n67 = __floats2half2_rn(fmaf(a1.z, inv, negMeanInv), fmaf(a1.w, inv, negMeanInv));
        const __half2 y01 = __hfma2(sc2[0], n01, sh2[0]);
        const __half2 y23 = __hfma2(sc2[1], n23, sh2[1]);
        const __half2 y45 = __hfma2(sc2[2], n45, sh2[2]);
        const __half2 y67 = __hfma2(sc2[3], n67, sh2[3]);
        if constexpr (E8) {
          uint2 packed8;
          { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
            if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
            packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
            packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) = packed8;
        } else if constexpr (E8X) {
          uint4 packed; __half2* p2 = reinterpret_cast<__half2*>(&packed);
          p2[0] = y01; p2[1] = y23; p2[2] = y45; p2[3] = y67;
          *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
          uint2 packed8;
          { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
            if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
            packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
            packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
          *reinterpret_cast<uint2*>(out8 + base + h * 256) = packed8;
        } else {
          uint4 packed; __half2* p2 = reinterpret_cast<__half2*>(&packed);
          p2[0] = y01; p2[1] = y23; p2[2] = y45; p2[3] = y67;
          *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
        }
      }
      return;
    }
    if constexpr (ACT_F16) return;
    uint4 upd[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const half* gh = reinterpret_cast<const half*>(&gCond[h]);
      const half* yh = reinterpret_cast<const half*>(&upd[h]);
      if constexpr (MB5) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aRaw[h].w));
        float4 a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        float4 a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
        a0.x += __half2float(yh[0]) * sigmH(__half2float(gh[0]));
        a0.y += __half2float(yh[1]) * sigmH(__half2float(gh[1]));
        a0.z += __half2float(yh[2]) * sigmH(__half2float(gh[2]));
        a0.w += __half2float(yh[3]) * sigmH(__half2float(gh[3]));
        a1.x += __half2float(yh[4]) * sigmH(__half2float(gh[4]));
        a1.y += __half2float(yh[5]) * sigmH(__half2float(gh[5]));
        a1.z += __half2float(yh[6]) * sigmH(__half2float(gh[6]));
        a1.w += __half2float(yh[7]) * sigmH(__half2float(gh[7]));
        v0[h] = a0;
        v1[h] = a1;
        stAct8(base + h * 256, a0, a1);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          reinterpret_cast<float*>(&v0[h])[j] += __half2float(yh[j])     * sigmH(__half2float(gh[j]));
          reinterpret_cast<float*>(&v1[h])[j] += __half2float(yh[j + 4]) * sigmH(__half2float(gh[j + 4]));
        }
        stAct8(base + h * 256, v0[h], v1[h]);
      }
    }
    auto sum4 = [](float4 x) { return x.x + x.y + x.z + x.w; };
    auto sq4  = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
    float s[3], ss[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s[j]  = sum4(v0[j]) + sum4(v1[j]);
      ss[j] = sq4(v0[j])  + sq4(v1[j]);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        s[j]  += __shfl_xor_sync(~0u, s[j], o);
        ss[j] += __shfl_xor_sync(~0u, ss[j], o);
      }
    }
    const float mean = ((s[0] + s[1]) + s[2]) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf(((ss[0] + ss[1]) + ss[2]) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const half* sch = reinterpret_cast<const half*>(&scCond[h]);
      const half* shh = reinterpret_cast<const half*>(&shCond[h]);
      if constexpr (E8) {
        if constexpr (MB5) {
          const float4 a0 = v0[h], a1 = v1[h];
          const float o0 = (sigmH(__half2float(sch[0])) * ((a0.x - mean) * inv) + __half2float(shh[0])) * e8;
          const float o1 = (sigmH(__half2float(sch[1])) * ((a0.y - mean) * inv) + __half2float(shh[1])) * e8;
          const float o2 = (sigmH(__half2float(sch[2])) * ((a0.z - mean) * inv) + __half2float(shh[2])) * e8;
          const float o3 = (sigmH(__half2float(sch[3])) * ((a0.w - mean) * inv) + __half2float(shh[3])) * e8;
          const float o4 = (sigmH(__half2float(sch[4])) * ((a1.x - mean) * inv) + __half2float(shh[4])) * e8;
          const float o5 = (sigmH(__half2float(sch[5])) * ((a1.y - mean) * inv) + __half2float(shh[5])) * e8;
          const float o6 = (sigmH(__half2float(sch[6])) * ((a1.z - mean) * inv) + __half2float(shh[6])) * e8;
          const float o7 = (sigmH(__half2float(sch[7])) * ((a1.w - mean) * inv) + __half2float(shh[7])) * e8;
          const __nv_fp8x2_e4m3 e0(make_float2(o0, o1)), e1(make_float2(o2, o3));
          const __nv_fp8x2_e4m3 e2(make_float2(o4, o5)), e3(make_float2(o6, o7));
          uint2 packed8;
          packed8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
          packed8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) = packed8;
        } else {
          float ov[8];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ov[j]     = (sigmH(__half2float(sch[j]))     * ((reinterpret_cast<float*>(&v0[h])[j] - mean) * inv) + __half2float(shh[j]))     * e8;
            ov[j + 4] = (sigmH(__half2float(sch[j + 4])) * ((reinterpret_cast<float*>(&v1[h])[j] - mean) * inv) + __half2float(shh[j + 4])) * e8;
          }
          const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
          const __nv_fp8x2_e4m3 e2(make_float2(ov[4], ov[5])), e3(make_float2(ov[6], ov[7]));
          uint2 packed8;
          packed8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
          packed8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) = packed8;
        }
      } else if constexpr (E8X) {
        // (fable, AF3_QKVG8=1: the f16 output as ever, and the same values e4m3 at `e8` into out8 - the V + gate projection's input)
        const float4 a0 = v0[h], a1 = v1[h];
        const float o0 = sigmH(__half2float(sch[0])) * ((a0.x - mean) * inv) + __half2float(shh[0]);
        const float o1 = sigmH(__half2float(sch[1])) * ((a0.y - mean) * inv) + __half2float(shh[1]);
        const float o2 = sigmH(__half2float(sch[2])) * ((a0.z - mean) * inv) + __half2float(shh[2]);
        const float o3 = sigmH(__half2float(sch[3])) * ((a0.w - mean) * inv) + __half2float(shh[3]);
        const float o4 = sigmH(__half2float(sch[4])) * ((a1.x - mean) * inv) + __half2float(shh[4]);
        const float o5 = sigmH(__half2float(sch[5])) * ((a1.y - mean) * inv) + __half2float(shh[5]);
        const float o6 = sigmH(__half2float(sch[6])) * ((a1.z - mean) * inv) + __half2float(shh[6]);
        const float o7 = sigmH(__half2float(sch[7])) * ((a1.w - mean) * inv) + __half2float(shh[7]);
        uint4 packed;
        half* ph = reinterpret_cast<half*>(&packed);
        ph[0] = __float2half(o0); ph[1] = __float2half(o1); ph[2] = __float2half(o2); ph[3] = __float2half(o3);
        ph[4] = __float2half(o4); ph[5] = __float2half(o5); ph[6] = __float2half(o6); ph[7] = __float2half(o7);
        *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
        const __nv_fp8x2_e4m3 e0(make_float2(o0 * e8, o1 * e8)), e1(make_float2(o2 * e8, o3 * e8));
        const __nv_fp8x2_e4m3 e2(make_float2(o4 * e8, o5 * e8)), e3(make_float2(o6 * e8, o7 * e8));
        uint2 packed8;
        packed8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
        packed8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
        *reinterpret_cast<uint2*>(out8 + base + h * 256) = packed8;
      } else {
        uint4 packed;
        half* ph = reinterpret_cast<half*>(&packed);
        if constexpr (MB5) {
          const float4 a0 = v0[h], a1 = v1[h];
          ph[0] = __float2half(sigmH(__half2float(sch[0])) * ((a0.x - mean) * inv) + __half2float(shh[0]));
          ph[1] = __float2half(sigmH(__half2float(sch[1])) * ((a0.y - mean) * inv) + __half2float(shh[1]));
          ph[2] = __float2half(sigmH(__half2float(sch[2])) * ((a0.z - mean) * inv) + __half2float(shh[2]));
          ph[3] = __float2half(sigmH(__half2float(sch[3])) * ((a0.w - mean) * inv) + __half2float(shh[3]));
          ph[4] = __float2half(sigmH(__half2float(sch[4])) * ((a1.x - mean) * inv) + __half2float(shh[4]));
          ph[5] = __float2half(sigmH(__half2float(sch[5])) * ((a1.y - mean) * inv) + __half2float(shh[5]));
          ph[6] = __float2half(sigmH(__half2float(sch[6])) * ((a1.z - mean) * inv) + __half2float(shh[6]));
          ph[7] = __float2half(sigmH(__half2float(sch[7])) * ((a1.w - mean) * inv) + __half2float(shh[7]));
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ph[j]     = __float2half(sigmH(__half2float(sch[j]))     * ((reinterpret_cast<float*>(&v0[h])[j] - mean) * inv) + __half2float(shh[j]));
            ph[j + 4] = __float2half(sigmH(__half2float(sch[j + 4])) * ((reinterpret_cast<float*>(&v1[h])[j] - mean) * inv) + __half2float(shh[j + 4]));
          }
        }
        *reinterpret_cast<uint4*>(out + base + h * 256) = packed;
      }
    }
    return;
  }
  auto ldAct4 = [&](unsigned off) -> float4 {
    if constexpr (ACT_BF16) {
      const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(act) + off;
      uint2 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("ld.global.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;\n" : "=r"(u.x), "=r"(u.y) : "l"(p16), "l"(aPol) : "memory");
#else
      u = *reinterpret_cast<const uint2*>(p16);
#endif
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      const float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      float4 r;
      asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                   : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr), "l"(aPol) : "memory");
      return r;
#else
      return *reinterpret_cast<const float4*>(ptr);
#endif
    }
  };
  auto stAct4 = [&](unsigned off, float4 r) {
    if constexpr (ACT_BF16) {
      __nv_bfloat16* p16 = reinterpret_cast<__nv_bfloat16*>(act) + off;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(r.x, r.y), b1 = __floats2bfloat162_rn(r.z, r.w);
      uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;\n" :: "l"(p16), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *reinterpret_cast<uint2*>(p16) = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tokOff = (K_TOK == 1) ? 0 : (warp >= 5 ? 1 : 0);
  const int sample = (K_TOK == 1) ? warp : (warp - tokOff * 5);
  const size_t token = (size_t)blockIdx.x * (size_t)K_TOK + (size_t)tokOff;
  const bool inBounds = (K_TOK == 1) || (token < (size_t)period);
  const unsigned c0 = (unsigned)(lane * 4);
  const unsigned base = ((unsigned)sample * (unsigned)period + (unsigned)token) * 768u + c0;
  float4 v[6];
  uint2 gCond[6], scCond[6], shCond[6];
  if (inBounds) {
#pragma unroll
    for (int h = 0; h < 6; ++h) {
      v[h] = ldAct4(base + h * 128);
      gCond[h] = __ldca(reinterpret_cast<const uint2*>(gate + token * (unsigned)ldg + c0 + h * 128));
      if constexpr (PRE_ALL) {
        scCond[h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c0 + h * 128));
        shCond[h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c0 + h * 128));
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (!inBounds) return;
  uint2 upd[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    upd[h] = *reinterpret_cast<const uint2*>(y + base + h * 128);
    if constexpr (!PRE_ALL) {
      scCond[h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c0 + h * 128));
      shCond[h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c0 + h * 128));
    }
  }
#pragma unroll
  for (int h = 0; h < 6; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&gCond[h])[j]))
                            : sigmH(__half2float(reinterpret_cast<const half*>(&gCond[h])[j]));
      reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&upd[h])[j]) * sgv;
    }
    stAct4(base + h * 128, v[h]);
  }
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum4 = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq4 = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s[3], ss[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    s[j]  = adjacent(sum4(v[2 * j])) + adjacent(sum4(v[2 * j + 1]));
    ss[j] = adjacent(sq4(v[2 * j]))  + adjacent(sq4(v[2 * j + 1]));
  }
#pragma unroll
  for (int o = 16; o > 1; o >>= 1) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s[j]  += __shfl_xor_sync(~0u, s[j], o);
      ss[j] += __shfl_xor_sync(~0u, ss[j], o);
    }
  }
  const float mean = ((s[0] + s[1]) + s[2]) * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf(((ss[0] + ss[1]) + ss[2]) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    if constexpr (E8) {
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        const float scv = RAW ? __half2float(reinterpret_cast<const half*>(&scCond[h])[j])
                              : sigmH(__half2float(reinterpret_cast<const half*>(&scCond[h])[j]));
        const float sh = __half2float(reinterpret_cast<const half*>(&shCond[h])[j]);
        ov[j] = (scv * norm + sh) * e8;
      }
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
      const uint32_t packed4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) |
                               ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) = packed4;
    } else {
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        const float scv = RAW ? __half2float(reinterpret_cast<const half*>(&scCond[h])[j])
                              : sigmH(__half2float(reinterpret_cast<const half*>(&scCond[h])[j]));
        const float sh = __half2float(reinterpret_cast<const half*>(&shCond[h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
      }
      *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
    }
  }
}

// (opus, after Gemini: gatedAddAdaLnSamplesK with a token's five samples in one CTA, unrolled - the same loads in flight from
// a fifth of the warps, the conditioning and its sigmoids once a token. ~19K registers an SM where the per-sample grid held
// ~38K, so the next GEMM's 512-thread CTAs fit beside it and start their weight loads before the programmatic wait. The
// residual read before the wait, as PRE_ACT. AF3_GAA_TOK=0: the per-sample grid)
template <bool RAW, bool E8>
__global__ void __launch_bounds__(96)
gatedAddAdaLnTokK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                  const half* scale, const half* shift, int lds, half* out, int period, float e8) {
  constexpr int NS = 5;
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (gate) gate += oR; } }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.x;
  float4 v[NS][2];
  float preG[2][4], preSc[2][4], preSh[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = c + h * 128;
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(gate + token * ldg + col));
    const uint2 sc = __ldg(reinterpret_cast<const uint2*>(scale + token * lds + col));
    const uint2 sh = __ldg(reinterpret_cast<const uint2*>(shift + token * lds + col));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      preG[h][j] = sigm(__half2float(reinterpret_cast<const half*>(&g)[j]));
      const float sv = __half2float(reinterpret_cast<const half*>(&sc)[j]);
      preSc[h][j] = RAW ? sv : sigmH(sv);
      preSh[h][j] = __half2float(reinterpret_cast<const half*>(&sh)[j]);
    }
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) v[sm][h] = *reinterpret_cast<const float4*>(act + ((size_t)sm * period + token) * 768 + c + h * 128);
  }
  PDL_WAIT(); PDL_TRIGGER();
  uint2 upd[NS][2];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm)
#pragma unroll
    for (int h = 0; h < 2; ++h) upd[sm][h] = *reinterpret_cast<const uint2*>(y + ((size_t)sm * period + token) * 768 + c + h * 128);
  float s[NS], ss[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    s[sm] = 0.f; ss[sm] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* vv = reinterpret_cast<float*>(&v[sm][h]);
#pragma unroll
      for (int j = 0; j < 4; ++j) vv[j] += __half2float(reinterpret_cast<const half*>(&upd[sm][h])[j]) * preG[h][j];
      *reinterpret_cast<float4*>(act + ((size_t)sm * period + token) * 768 + c + h * 128) = v[sm][h];
      // (the per-sample kernel's order: each half's four, the adjacent lane, then the halves)
      float hs = vv[0] + vv[1] + vv[2] + vv[3], hq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      s[sm] += hs + __shfl_xor_sync(~0u, hs, 1); ss[sm] += hq + __shfl_xor_sync(~0u, hq, 1);
    }
  }
  __shared__ float2 red[3][NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    for (int o = 16; o > 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
    if (!lane) red[warp][sm] = make_float2(s[sm], ss[sm]);
  }
  __syncthreads();
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* vv = reinterpret_cast<const float*>(&v[sm][h]);
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) ov[j] = preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j];
      if constexpr (E8) {
        const __nv_fp8x2_e4m3 e0(make_float2(ov[0] * e8, ov[1] * e8)), e1(make_float2(ov[2] * e8, ov[3] * e8));
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) =
            (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      } else {
        uint2 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<half*>(&packed)[j] = __float2half(ov[j]);
        *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
      }
    }
  }
}

#include "ctln90.cuh"
#include "pairmega90.cuh"
inline LF_TLS float ADALN_E8B = 0.f;       // (set around a call: the 768-wide f16 form writes `out2` e4m3 at this scale)
// (fable + gemini, AF3_QKVG8=3: TOK90_VT8 / TOK90_VT8_SCALE / TOK90_VT8_RAN / vt8Takes live in tok90.cuh)
// (fable, AF3_QKVG8=3) the V weight e4m3 in natural order, [rows (n0 + row of the [K][N] weight)][K]: fp8VtTileK's A operand
__global__ void vtPackWK(const half* __restrict__ w, uint8_t* __restrict__ t, int K, int N, int n0, int rows, float sc) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (unsigned)K * (unsigned)rows) return;
  const unsigned row = e / (unsigned)K, k = e - row * (unsigned)K;
  const __nv_fp8_e4m3 v(__half2float(w[(size_t)k * N + n0 + row]) * sc);
  t[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// (fable DIAG: V^T e4m3 back into qkvg's f16 V columns - a stand-in for tok90's e4m3 consumer, to prove the producer end to end)
__global__ void __launch_bounds__(192) vtExpandK(const uint8_t* vt, half* v, int ld, int ntok, int nT64, int heads, float inv) {
  PDL_WAIT();
  const int row = blockIdx.x, s = row / ntok, t = row - s * ntok, tt = t & 63;
  const int pos = ((tt >> 4) & 3) * 128 + ((tt & 6) << 1) + ((tt & 8) >> 2) + (tt & 1);
  for (int c = threadIdx.x; c < heads * 48; c += 192) {
    const int h = c / 48, d = c - h * 48;
    __nv_fp8_e4m3 e;
    *reinterpret_cast<uint8_t*>(&e) = vt[((size_t)(s * heads + h) * nT64 + (t >> 6)) * 3072 + (d >> 3) * 512 + (d & 7) * 16 + pos];
    v[(size_t)row * ld + c] = __float2half((float)e * inv);
  }
}
// (fable, #1114 block x step window, 12-28) Inside the step window (AF3_QKVG8_WIN, sampler.cuh) only the token blocks lo <= b < hi
// leave mode 6: AF3_QKVG8_WIN_BLK=lo:hi, default 7:9 (6:12 in C340; 16 natural chains +.0083 against +.0084); 0:24 = every block (the plain window). Natural 1,400-residue chains, 8a2
// R10 S5 T200, 4 chains x 8 seeds x 5 samples, CA lDDT to crystals against mode 6: blocks 6..11 +.0107, every block +.0112,
// mode 3 in all 200 steps +.0110, block 8 alone +.0067, blocks 6..17 +.0107.
// qkWinBlkEdge(b): blocks b and b + 1 run different Q / K modes in this step. A mode-6 block's fused Down adds its residual and
// launches the NEXT block's LN in the mode-6 form, so the block before an edge must not fuse (fused across a 6 -> 3 edge the
// structures were garbage without any flag: results.tsv 12-26 11:17 and 12-28).
inline std::pair<int, int> qkWinBlk() {
  static const std::pair<int, int> v = []() -> std::pair<int, int> {
    int a = 7, z = 9;
    if (const char* e = getenv("AF3_QKVG8_WIN_BLK")) { if (sscanf(e, "%d:%d", &a, &z) != 2) { a = 7; z = 9; } }
    return {a, z};
  }();
  return v;
}
inline bool qkWinBlkIn(int b) { const auto w = qkWinBlk(); return b >= w.first && b < w.second; }
inline bool qkWinBlkEdge(int b) { return lfmath::DIFF_QKVG8_WIN && qkWinBlkIn(b) != qkWinBlkIn(b + 1); }
// (fable: the #1114 warm pass (sampler.cuh) exists only to make the window mode's packs, scratch and tile tables outside a
//  capture, and its output is dropped. Only the window's blocks own such things, so the pass runs those blocks and the one
//  before the edge (its Down takes the unfused form there) and skips the other token blocks. Only in a fold without token or
//  atom merging: with --toma the pass runs unmerged and is also what first makes every block's full-row forms (the block-only
//  pass there: redo and other bytes, w921). AF3_QKVG8_WIN_WARM_BLK=0: the whole pass)
inline LF_TLS bool DT_QKWIN_WARM = false;
inline bool qkWinWarmSkip(int b) { const auto w = qkWinBlk(); return DT_QKWIN_WARM && !(b >= w.first - 1 && b < w.second); }
// (fable #863h, 12-24) A fixed Hadamard mix of each head's 48 dims in the token attention's Q and K weights, for the blocks whose
// Q / K are made from e4m3 and stored e4m3 (AF3_QKVG8=6, 8-bit level 2). q' = q H and k' = k H with H = H48 / sqrt(48)
// orthogonal, so q' . k' = q . k: the attention is the same function, only the basis of the 48 codes differs. A few dims of a
// head carry most of q . k and their e4m3 code errors (3 %) do not average; after the mix every code carries 1 / 48 of every
// dim. H48 = Paley(11) x Sylvester(4), entries +-1: nothing is fitted or read from the weights' values, and the sum is 48 adds
// in a fixed order and one multiply, the same bytes on any host. Four 5CAJ copies (1,044 tokens), R10 S5, seeds 1-2, 40 chains:
// chain size against the 16-bit twin 1.0328 -> 1.0209, CA lDDT to the crystal .9043 -> .9301 (=3: .9559), diffusion 772 = 773 ms.
// The mixed copies are device weights under their own names (name + "~h48"), built once from the loader's f32 tensor; the
// plain ones stay as they are for every other mode. AF3_QK_HAD=0: off.
struct QkHadSigns { uint64_t neg[48]; };
// neg[d] bit j: H48[j][d] = -1. H48 = kron(H12, H4): H12 = I + S, S the skew Paley matrix of order 12 (first row +1, first
// column -1, then the quadratic character of i - j mod 11), H4 = Sylvester. Checked once at first use (qkHadSignsOk).
inline constexpr QkHadSigns QK_HAD_SIGNS = {{
  0xfffffffffff0ull, 0x55555555555aull, 0x33333333333cull, 0x999999999996ull, 0xf0fff000f000ull, 0x5a555aaa5aaaull,
  0x3c333ccc3cccull, 0x969996669666ull, 0x0fff000f00f0ull, 0xa555aaa5aa5aull, 0xc333ccc3cc3cull, 0x699966696696ull,
  0xfff000f00f00ull, 0x555aaa5aa5aaull, 0x333ccc3cc3ccull, 0x999666966966ull, 0xff000f00f0f0ull, 0x55aaa5aa5a5aull,
  0x33ccc3cc3c3cull, 0x996669669696ull, 0xf000f00f0ff0ull, 0x5aaa5aa5a55aull, 0x3ccc3cc3c33cull, 0x966696696996ull,
  0x000f00f0fff0ull, 0xaaa5aa5a555aull, 0xccc3cc3c333cull, 0x666966969996ull, 0x00f00f0fff00ull, 0xaa5aa5a555aaull,
  0xcc3cc3c333ccull, 0x669669699966ull, 0x0f00f0fff000ull, 0xa5aa5a555aaaull, 0xc3cc3c333cccull, 0x696696999666ull,
  0xf00f0fff0000ull, 0x5aa5a555aaaaull, 0x3cc3c333ccccull, 0x966969996666ull, 0x00f0fff000f0ull, 0xaa5a555aaa5aull,
  0xcc3c333ccc3cull, 0x669699966696ull, 0x0f0fff000f00ull, 0xa5a555aaa5aaull, 0xc3c333ccc3ccull, 0x696999666966ull,
}};
inline bool qkHadSignsOk() {                      // (H^T H = 48 I: any two columns differ in exactly 24 signs)
  for (int a = 0; a < 48; ++a) for (int b = 0; b < a; ++b)
    if (__builtin_popcountll(QK_HAD_SIGNS.neg[a] ^ QK_HAD_SIGNS.neg[b]) != 24) return false;
  for (int a = 0; a < 48; ++a) if (QK_HAD_SIGNS.neg[a] >> 48) return false;
  return true;
}
// one block a (row, head), 48 threads: out[d] = (sum over j ascending of +-in[j]) / sqrt(48)
template <class O>
__global__ void __launch_bounds__(48) qkHadMixK(const float* __restrict__ src, O* __restrict__ dst, int heads, QkHadSigns sg) {
  __shared__ float v[48];
  const size_t at = ((size_t)blockIdx.y * heads + blockIdx.x) * 48;
  const int d = threadIdx.x;
  v[d] = src[at + d];
  __syncthreads();
  const uint64_t neg = sg.neg[d];
  float t = 0.f;
  for (int j = 0; j < 48; ++j) t += ((neg >> j) & 1) ? -v[j] : v[j];
  t *= 0.14433756729740643f;
  if constexpr (std::is_same_v<O, half>) { dst[at + d] = __float2half(t); }
  else { dst[at + d] = t; }
}
// the mixed copy of a (rows, heads x 48) f32 weight: f16 under Wh() (the projections; a concatenation's part), or f32 under W()
// (the bias). Asked for again after the derived weights were forgotten, it is built again.
inline std::string qkHadWeight(const std::string& name, int rowsW, int heads, bool f16) {
  const std::string key = name + "~h48";
  if (f16 ? WH.count(key) != 0 : WF.count(key) != 0) return key;
  const size_t n = (size_t)rowsW * heads * 48;
  if (lenW(name) != n) { fprintf(stderr, "%s has %zu elements, not %d x %d x 48\n", name.c_str(), lenW(name), rowsW, heads); lfExit(1); }
  const float* src = W(name);
  static const bool signsOk = qkHadSignsOk();
  if (!signsOk) { fprintf(stderr, "diffusion: the Hadamard sign table is not orthogonal\n"); lfExit(1); }
  const QkHadSigns& sg = QK_HAD_SIGNS;
  PackStreamScope ps;
  const bool cap = ps.relaxed;
  packMark();
  if (f16) {
    half* d = cap ? dallocT<half>(n) : poolAllocT<half>(n);
    if (!cap) WH_POOL.insert(d);
    qkHadMixK<half><<<dim3((unsigned)heads, (unsigned)rowsW), 48, 0, ps.st>>>(src, d, heads, sg);
    WH[key] = d; WLEN[key] = n;
  } else {
    float* d = cap ? dalloc(n) : poolAlloc(n);
    if (!cap) CONCAT_POOL.insert(d);
    qkHadMixK<float><<<dim3((unsigned)heads, (unsigned)rowsW), 48, 0, ps.st>>>(src, d, heads, sg);
    deviceWeight(key, d, n);
  }
  return key;
}
// [q H | k H | v | gate] (C, 4 Wd), f16 only (Wh): the mixed twin of qkvgWeight / qkvgWeightV256. Built here, at once, so the
// two mixed parts can go back to the pool (no device memory beyond the plain set's, bias aside)
inline std::string qkvgWeightHad(const std::string& pre, int C, int Wd, int heads, bool v256) {
  const std::string key = pre + (v256 ? ".qkvg~v256h48" : ".qkvg~h48");
  if (WH.count(key)) return key;
  const std::string q = qkHadWeight(pre + ".qProjection", C, heads, true), k = qkHadWeight(pre + ".kProjection", C, heads, true);
  concatColumns(key, C, {{q, Wd, false}, {k, Wd, false}, {pre + ".vProjection", Wd, false, v256 ? 1.f / 256.f : 1.f}, {pre + ".gatingQuery", Wd, false}});
  (void)Wh(key);
  for (const std::string& part : {q, k}) {
    auto it = WH.find(part);
    if (it != WH.end() && WH_POOL.erase(it->second)) { CK(cudaFreeAsync(it->second, STREAM)); WH.erase(it); }
  }
  return key;
}
// (fable #867) the f16 [q | k | v | gate] weight (C, N) with its rows mixed in groups of 8 (x8MixRowsK): the partner
// of an e4m3 row written through x8Mix8H. Every pack of the block (e4m3 tiles, V^T, K-major) is keyed by this pointer.
inline const half* x8MixWeight(const std::string& wq, int C, int N) {
  const std::string key = wq + "~x8m";
  auto it = WH.find(key);
  if (it != WH.end()) return it->second;
  const half* src = Wh(wq);
  if ((C & 7) || lenW(wq) != (size_t)C * N) { fprintf(stderr, "x8MixWeight: %s is not %d x %d\n", wq.c_str(), C, N); lfExit(1); }
  PackStreamScope ps;
  const bool cap = ps.relaxed;
  const size_t n = (size_t)C * N;
  half* d = cap ? dallocT<half>(n) : poolAllocT<half>(n);
  if (!cap) WH_POOL.insert(d);
  packMark();
  const unsigned nb = (unsigned)(((size_t)(C / 8) * N + 255) / 256);
  x8MixRowsK<<<nb, 256, 0, ps.st>>>(src, d, C, N);
  WH[key] = d; WLEN[key] = n;
  static const bool logOn = getenv("AF3_X8_MIX_LOG") != nullptr;
  if (logOn) fprintf(stderr, "x8MixWeight: %s built%s\n", key.c_str(), cap ? " (in capture)" : "");
  return d;
}
// (fable DIAG: e4m3 [q | k] of AF3_QKVG8=6 back into qkvg's f16 q / k columns, the bias and the scale taken out again - a
//  stand-in for tok90's e4m3 Q K^T consumer: the producer end to end, and what e4m3 Q / K do to a fold, before that consumer exists)
//  chk (AF3_QK8_EXPAND=2): also reads the 16 pad bytes after each head's 48; a non-zero one poisons the row's first q with a NaN, so
//  a stale pad cannot pass a fold unnoticed)
__global__ void __launch_bounds__(192) qk8ExpandK(const uint8_t* qk8, half* qk, int ld, int heads, const float* qBias, float inv, int chk) {
  PDL_WAIT();
  const size_t row = blockIdx.x;
  const int W = heads * 48;
  bool bad = false;
  if (chk && threadIdx.x < 32) {             // (warp 0: one pad a lane - heads is 16 where mode 6 runs - then one vote)
    const int t = threadIdx.x % (2 * heads);
    const uint4 v = *reinterpret_cast<const uint4*>(qk8 + row * 2048 + (t / heads) * 1024 + (t % heads) * 64 + 48);
    bad = __any_sync(0xffffffffu, (v.x | v.y | v.z | v.w) != 0);
  }
  for (int c = threadIdx.x; c < 2 * W; c += 192) {
    const int m = c >= W, cc = c - m * W, h = cc / 48, d = cc - h * 48;
    __nv_fp8_e4m3 e;
    *reinterpret_cast<uint8_t*>(&e) = qk8[row * 2048 + m * 1024 + h * 64 + d];
    float v = (float)e * inv;
    if (!m && qBias) v -= qBias[cc];
    if (bad && c == 0) v = __int_as_float(0x7fc00000);
    qk[row * ld + c] = __float2half(v);
  }
}
inline LF_TLS uint8_t* ADALN_X8 = nullptr;    // (set around a call: the W32 f16 form also writes its output e4m3 x16 here, and says so in ADALN_X8_DONE)
inline LF_TLS bool ADALN_X8_DONE = false;
inline LF_TLS float ADALN_E8 = 0.f;        // (set around a call: the 768-wide f16 form writes `out` e4m3 at this scale)
// (gate, scale and shift shared by the samples: row r reads row r % period)
// #516: aggregateGatherHK8 (atom.cuh) + #515's bf16 copy + the token transformer's block-0 adaptive LN, i.e.
// gatedAddAdaLnVecK<half, half, false, 6, E8> with y = null on row r = token (period = tokens), the same arithmetic in the
// same order; the conditioning (precomputed table only) is read after the PDL wait
template <bool E8, bool ACT_F16 = false>
__global__ void __launch_bounds__(96, 8) aggregateGatherLnHK8(const half* __restrict__ projected, const int* __restrict__ idx,
                  const float* __restrict__ gmask, const float* __restrict__ atomMask,
                  float* __restrict__ out, int tokens, int dense, int Cp, size_t q1, const float* __restrict__ snProj,
                  __nv_bfloat16* __restrict__ out16, const half* __restrict__ scale, const half* __restrict__ shift, int lds,
                  void* __restrict__ lnOut, float e8) {
  constexpr bool RAW = false;
  __shared__ int sIdx[32];
  __shared__ int sN;
  __shared__ float sCnt;
  __shared__ float2 red3[3];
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
  float4 x0 = count > 0.f ? make_float4(sum0.x / count, sum0.y / count, sum0.z / count, sum0.w / count) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 x1 = count > 0.f ? make_float4(sum1.x / count, sum1.y / count, sum1.z / count, sum1.w / count) : make_float4(0.f, 0.f, 0.f, 0.f);
  if (snProj) {
    x0.x += a0.x; x0.y += a0.y; x0.z += a0.z; x0.w += a0.w;
    x1.x += a1.x; x1.y += a1.y; x1.z += a1.z; x1.w += a1.w;
  }
  if (out) {
    float4* dst = reinterpret_cast<float4*>(out) + (size_t)token * (cp8 << 1) + (c8 << 1);
    dst[0] = x0; dst[1] = x1;
  }
  if (out16) {
    uint4 u;
    if constexpr (ACT_F16) {
      const __half2 h0 = __floats2half2_rn(x0.x * 0.015625f, x0.y * 0.015625f);
      const __half2 h1 = __floats2half2_rn(x0.z * 0.015625f, x0.w * 0.015625f);
      const __half2 h2 = __floats2half2_rn(x1.x * 0.015625f, x1.y * 0.015625f);
      const __half2 h3 = __floats2half2_rn(x1.z * 0.015625f, x1.w * 0.015625f);
      u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
      u.z = *reinterpret_cast<const uint32_t*>(&h2); u.w = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x, x0.y), b1 = __floats2bfloat162_rn(x0.z, x0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(x1.x, x1.y), b3 = __floats2bfloat162_rn(x1.z, x1.w);
      u.x = *reinterpret_cast<const uint32_t*>(&b0); u.y = *reinterpret_cast<const uint32_t*>(&b1);
      u.z = *reinterpret_cast<const uint32_t*>(&b2); u.w = *reinterpret_cast<const uint32_t*>(&b3);
    }
    reinterpret_cast<uint4*>(out16)[(size_t)token * cp8 + c8] = u;
  }
  // the block-0 LN: gatedAddAdaLnVecK's NW == 6 half path, y = null, r = token, pr = tok, c = 8 c8
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; } }
  const unsigned r = token, pr = tok;
  const int c = (int)c8 * 8;
  uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c));
  uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
  float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
  float ss = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
             (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((threadIdx.x & 31) == 0) red3[threadIdx.x >> 5] = make_float2(s, ss);
  const half2* sc2 = (const half2*)&sc8; const half2* sh2 = (const half2*)&sh8;
  float2 sc0 = __half22float2(sc2[0]), sc1 = __half22float2(sc2[1]), sc2_ = __half22float2(sc2[2]), sc3 = __half22float2(sc2[3]);
  float2 sh0 = __half22float2(sh2[0]), sh1 = __half22float2(sh2[1]), sh2_ = __half22float2(sh2[2]), sh3 = __half22float2(sh2[3]);
  auto adaH = [](float v) { return RAW ? v : sigmH(v); };
  sc0 = make_float2(adaH(sc0.x), adaH(sc0.y)); sc1 = make_float2(adaH(sc1.x), adaH(sc1.y));
  sc2_ = make_float2(adaH(sc2_.x), adaH(sc2_.y)); sc3 = make_float2(adaH(sc3.x), adaH(sc3.y));
  __syncthreads();
  float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
  float invC = 1.f / 768.f, mean = (r0.x + r1.x + r2.x) * invC;
  float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invC - mean * mean, 0.f) + ADA_EPS);
  float n0x = (x0.x - mean) * inv, n0y = (x0.y - mean) * inv, n0z = (x0.z - mean) * inv, n0w = (x0.w - mean) * inv;
  float n1x = (x1.x - mean) * inv, n1y = (x1.y - mean) * inv, n1z = (x1.z - mean) * inv, n1w = (x1.w - mean) * inv;
  if constexpr (E8) {
    auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
    const uint32_t lo = q2(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y) | (q2(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y) << 16);
    const uint32_t hi = q2(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y) | (q2(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y) << 16);
    *(uint2*)((uint8_t*)lnOut + (size_t)r * 768 + c) = make_uint2(lo, hi);
  } else {
    uint4 o8; half2* o2 = (half2*)&o8;
    o2[0] = __floats2half2_rn(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y);
    o2[1] = __floats2half2_rn(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y);
    o2[2] = __floats2half2_rn(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y);
    o2[3] = __floats2half2_rn(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y);
    *(uint4*)((half*)lnOut + (size_t)r * 768 + c) = o8;
  }
}
struct DtLnEnv {
  const float* modelKey = nullptr;
  int n = 0, ns = 0;
  bool dec16 = false, approx1 = false, approx2 = false, pvOff = false, pvHold = false, pvRedone = false, trimLate = false;
  bool operator==(const DtLnEnv& o) const {
    return modelKey == o.modelKey && n == o.n && ns == o.ns && dec16 == o.dec16 &&
           approx1 == o.approx1 && approx2 == o.approx2 && pvOff == o.pvOff &&
           pvHold == o.pvHold && pvRedone == o.pvRedone && trimLate == o.trimLate;
  }
};
inline DtLnEnv currentDtLnEnv(int n, bool dec16) {
  return { Wopt("diffusion.outputNormScale"), n, NS, dec16, lfmath::allowApprox(), lfmath::allowApprox2(),
           fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fl90::PV_TRUNK_REDONE, lfmath::DTRIM_LATE };
}
struct DtLnPlan {
  const half* scale = nullptr; const half* shift = nullptr; int lds = 0; void* out = nullptr; float e8 = 0.f; size_t n = 0; bool valid = false;
  const __nv_bfloat16* act16Ptr = nullptr; bool actBf16 = false, actF16 = false; DtLnEnv env{};
  bool same(const DtLnPlan& o) const { return valid && o.valid && scale == o.scale && shift == o.shift && lds == o.lds && out == o.out && e8 == o.e8 && n == o.n; }
};
inline LF_TLS DtLnPlan DT_LN_PLAN{};      // (published by the last token transformer's block 0: what its LN took)
inline LF_TLS DtLnPlan DT_LN_USED{};      // (what this step's aggregation ran it with)
inline LF_TLS bool DT_LN_BY_AGG = false;
inline LF_TLS bool DT_LN_CAPTURE = false;   // (#516 arms only inside the sampler's captured step body: sampler.cuh)
inline LF_TLS bool ENC_ACT32_SKIP_ARM = false;
inline LF_TLS bool ENC_ACT32_SKIPPED = false;
// #545a1 (fable 12-21): the encoder's aggregation projection X[rows x 128] W[128 x 768] -> f16 as PDL 192x256 tiles
// (f16Tile192x256_3WgZeroYK, f32 accumulation, k in order 16 a product: the bits of cuBLAS's own 128x192 tile) in place of
// cuBLAS's plain launch: one wave at 200 tokens where cuBLAS has two, and the next kernel's PDL preload. AF3_AGG_PROJ=0: cuBLAS
inline bool aggProjLaunch(const half* x, half* out, size_t rows, int K, int N, const std::string& w) {
  static const bool on = !(getenv("AF3_AGG_PROJ") && !atoi(getenv("AF3_AGG_PROJ")));
  if (!on || !hopperKernels() || !pdlOn() || K != 128 || N != 768 || rows == 0 || rows > (size_t)1 << 28 ||
      lenW(w) != (size_t)K * N) return false;
  const int M = (int)rows;
  constexpr int ST = 2, BM = 192, BN = 256, BK = 64, smem = ST * (BM + BN) * BK * 2 + 128;
  const half* wkm = dgemm90::kMajorPerm32(Wh(w), K, N);
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((dgemm90::f16Tile192x256_3WgZeroYK<2, 128>), cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  dgemm90::F16N256P p{};
  dgemm90::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, 96);
  dgemm90::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wkm, K, N, (size_t)K * 2, BK, 128);
  p.out = out; p.M = M; p.N = N; p.K = K; p.mTiles = (M + BM - 1) / BM; p.liveM = M;
  // (ChatGPT 05:31: outside a capture kMajorPerm32 may have packed the weights just now on this stream, and a PDL launch
  //  preloads them before its wait; so only the captured steps, whose pack is a cache hit or a synced side-stream launch, use PDL)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  const dim3 grid((unsigned)p.mTiles, (unsigned)(N / BN));
  if (cap == cudaStreamCaptureStatusNone) dgemm90::f16Tile192x256_3WgZeroYK<2, 128><<<grid, 384, smem, STREAM>>>(p);
  else pdlLaunch((dgemm90::f16Tile192x256_3WgZeroYK<2, 128>), grid, dim3(384), smem, p);
  return true;
}
inline bool aggLnLaunch(dim3 grid, dim3 block, const half* projected, const int* idx, const float* gmask, const float* atomMask,
                        float* out, int tokens, int dense, int Cp, size_t q1, const float* snProj, __nv_bfloat16* out16) {
  const DtLnPlan p = DT_LN_PLAN;
  if (!p.valid || Cp != 768 || block.x != 96u || p.n != (size_t)grid.x * grid.y * 768) return false;
  const bool f16 = (out16 != nullptr) && ENC_ACT16_F16_ARM;
  static const bool skipAct32Env = !(getenv("AF3_SKIP_TOKACT32") && !atoi(getenv("AF3_SKIP_TOKACT32")));
  const bool skipAct32 = skipAct32Env && ENC_ACT32_SKIP_ARM && out16 != nullptr &&
                         p.actBf16 && p.act16Ptr == out16 && p.actF16 == f16 &&
                         ENC_ACT16 == out16 && ENC_ACT16_N == p.n && ENC_ACT16_IS_F16 == f16 &&
                         p.env == currentDtLnEnv(tokens, true);
  float* outArg = skipAct32 ? nullptr : out;
  if (p.e8 > 0.f) {
    auto kl = f16 ? aggregateGatherLnHK8<true, true> : aggregateGatherLnHK8<true, false>;
    pdlLaunch(kl, grid, block, 0, projected, idx, gmask, atomMask, outArg, tokens, dense, Cp, q1, snProj, out16,
              p.scale, p.shift, p.lds, p.out, p.e8);
  } else {
    auto kl = f16 ? aggregateGatherLnHK8<false, true> : aggregateGatherLnHK8<false, false>;
    pdlLaunch(kl, grid, block, 0, projected, idx, gmask, atomMask, outArg, tokens, dense, Cp, q1, snProj, out16,
              p.scale, p.shift, p.lds, p.out, p.e8);
  }
  DT_LN_USED = p; DT_LN_BY_AGG = true; ENC_ACT32_SKIPPED = skipAct32;
  return true;
}
// AdaLN-only companion for ZeroY FUSE_RES: preceding GEMM already updated FP16 act in-place,
// so this kernel skips y/gate loads, gate sigmoid, and act stores (0 B stack, bit-exact).
// SH_COND=true stages sigmoid(scale) and shift once across 2 warps into 3 KiB SMEM, cutting register
// footprint 54 -> 44/46 regs (48 regs/thr after 256-reg warp rounding = 8 CTAs/SM = 1,056 CTAs/wave
// on 132 SM, 912 on 114 SM, vs 7 CTAs/SM = 924 / 798 without SH_COND; verified via cuda_occupancy.h).
template <bool E8, bool SH_COND = false, int LB_SH = 8>
__global__ void __launch_bounds__(160, SH_COND ? LB_SH : 7)
adaLnNoResW32K(const half* __restrict__ act, const half* __restrict__ scale, const half* __restrict__ shift,
               int lds, half* __restrict__ out, int period, float e8, uint64_t aProp) {
  bool x8mix = false;                           // (#867)
  if constexpr (E8) { x8mix = e8 < 0.f; e8 = fabsf(e8); }
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t token = (size_t)blockIdx.x;
  const unsigned c0 = (unsigned)(lane * 8);
  const unsigned base = ((unsigned)warp * (unsigned)period + (unsigned)token) * 768u + c0;
  const __half2 h05 = __float2half2_rn(0.5f);
  auto sigmU32 = [&](uint32_t raw) __attribute__((always_inline)) -> uint32_t {
    __half2 hx = __hmul2(*reinterpret_cast<const __half2*>(&raw), h05);
    uint32_t t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
#else
    const float2 fx = __half22float2(hx);
    const __half2 th = __floats2half2_rn(tanhf(fx.x), tanhf(fx.y));
    t = *reinterpret_cast<const uint32_t*>(&th);
#endif
    __half2 r = __hfma2(h05, *reinterpret_cast<const __half2*>(&t), h05);
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  auto sigmU4 = [&](uint4 u) __attribute__((always_inline)) -> uint4 {
    return make_uint4(sigmU32(u.x), sigmU32(u.y), sigmU32(u.z), sigmU32(u.w));
  };
  __shared__ uint4 sCond[SH_COND ? 2 : 1][SH_COND ? 3 : 1][SH_COND ? 32 : 1];
  uint4 sc0{}, sc1{}, sc2{}, sh0{}, sh1{}, sh2{};
  if constexpr (SH_COND) {
    if (warp == 0) {
      sCond[0][0][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0)));
      sCond[0][1][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 256)));
      sCond[0][2][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 512)));
    } else if (warp == 1) {
      sCond[1][0][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0));
      sCond[1][1][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 256));
      sCond[1][2][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 512));
    }
    __syncthreads();
  } else {
    sc0 = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0)));
    sc1 = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 256)));
    sc2 = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 512)));
    sh0 = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0));
    sh1 = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 256));
    sh2 = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 512));
  }
  PDL_WAIT();
  PDL_TRIGGER();
  auto ldAct = [&](const half* p16) __attribute__((always_inline)) -> uint4 {
    uint4 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p16), "l"(aPol) : "memory");
#else
    u = *reinterpret_cast<const uint4*>(p16);
#endif
    return u;
  };
  // Issue all 3 act loads in flight before reduction
  const uint4 a0 = ldAct(act + base);
  const uint4 a1 = ldAct(act + base + 256);
  const uint4 a2 = ldAct(act + base + 512);
  float s = 0.f, ss = 0.f;
  auto accU4 = [&](uint4 a) __attribute__((always_inline)) -> void {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
    s  += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    ss += fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)))
        + fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y)));
  };
  accU4(a0); accU4(a1); accU4(a2);
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    s  += __shfl_xor_sync(~0u, s, o);
    ss += __shfl_xor_sync(~0u, ss, o);
  }
  const float mean = s * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + 1e-5f * (1.f / 4096.f));
  const DTrim16 xt(E8 ? 0u : (uint32_t)e8);     // (#1131: e8 is free where E8 = false)
  const __half2 invH2 = __float2half2_rn(inv), meanH2 = __float2half2_rn(mean), e8h2 = __float2half2_rn(e8);
  auto cvtE8x4 = [](__half2 x, __half2 y) __attribute__((always_inline)) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(*reinterpret_cast<const uint32_t*>(&x)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(*reinterpret_cast<const uint32_t*>(&y)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#else
    const __nv_fp8x2_e4m3 e0(__half22float2(x)), e1(__half22float2(y));
    return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
#endif
  };
  auto emitU4 = [&](unsigned off, uint4 a, uint4 sc, uint4 sh) __attribute__((always_inline)) -> void {
    const __half2 y01 = __hfma2(__hmul2(*reinterpret_cast<const __half2*>(&sc.x), invH2), __hsub2(*reinterpret_cast<const __half2*>(&a.x), meanH2), *reinterpret_cast<const __half2*>(&sh.x));
    const __half2 y23 = __hfma2(__hmul2(*reinterpret_cast<const __half2*>(&sc.y), invH2), __hsub2(*reinterpret_cast<const __half2*>(&a.y), meanH2), *reinterpret_cast<const __half2*>(&sh.y));
    const __half2 y45 = __hfma2(__hmul2(*reinterpret_cast<const __half2*>(&sc.z), invH2), __hsub2(*reinterpret_cast<const __half2*>(&a.z), meanH2), *reinterpret_cast<const __half2*>(&sh.z));
    const __half2 y67 = __hfma2(__hmul2(*reinterpret_cast<const __half2*>(&sc.w), invH2), __hsub2(*reinterpret_cast<const __half2*>(&a.w), meanH2), *reinterpret_cast<const __half2*>(&sh.w));
    if constexpr (E8) {
      uint2 packed8;
      { __half2 m01 = y01, m23 = y23, m45 = y45, m67 = y67;
        if (x8mix) { x8Mix8H(m01, m23, m45, m67); }
        packed8.x = cvtE8x4(__hmul2(m01, e8h2), __hmul2(m23, e8h2));
        packed8.y = cvtE8x4(__hmul2(m45, e8h2), __hmul2(m67, e8h2)); }
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + off) = packed8;
    } else {
      uint4 packed;
      packed.x = xt(*reinterpret_cast<const uint32_t*>(&y01));
      packed.y = xt(*reinterpret_cast<const uint32_t*>(&y23));
      packed.z = xt(*reinterpret_cast<const uint32_t*>(&y45));
      packed.w = xt(*reinterpret_cast<const uint32_t*>(&y67));
      *reinterpret_cast<uint4*>(out + off) = packed;
    }
  };
  if constexpr (SH_COND) {
    emitU4(base,       a0, sCond[0][0][lane], sCond[1][0][lane]);
    emitU4(base + 256, a1, sCond[0][1][lane], sCond[1][1][lane]);
    emitU4(base + 512, a2, sCond[0][2][lane], sCond[1][2][lane]);
  } else {
    emitU4(base, a0, sc0, sh0);
    emitU4(base + 256, a1, sc1, sh1);
    emitU4(base + 512, a2, sc2, sh2);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <int CHUNK, bool X8MIX>
__device__ __forceinline__ void adalnE8Lb12EmitChunk(uint8_t* dstBase, uint4 a, uint32_t scBase, uint32_t invE8) {
  constexpr int SC_OFF = CHUNK * 512;
  constexpr int SH_OFF = SC_OFF + 1536;
  constexpr int DST_OFF = CHUNK * 256;
  if constexpr (X8MIX) {
    asm volatile(
      "{\n"
      "  .reg .b32 c0, c1, c2, c3, h0, h1, h2, h3, iv;\n"
      "  prmt.b32 iv, %5, %5, 0x1010;\n"
      "  ld.shared.v4.b32 {c0,c1,c2,c3}, [%4+%6];\n"
      "  ld.shared.v4.b32 {h0,h1,h2,h3}, [%4+%7];\n"
      "  mul.rn.f16x2 c0, c0, iv; fma.rn.f16x2 %0, c0, %0, h0;\n"
      "  mul.rn.f16x2 c1, c1, iv; fma.rn.f16x2 %1, c1, %1, h1;\n"
      "  mul.rn.f16x2 c2, c2, iv; fma.rn.f16x2 %2, c2, %2, h2;\n"
      "  mul.rn.f16x2 c3, c3, iv; fma.rn.f16x2 %3, c3, %3, h3;\n"
      "}\n"
      : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w)
      : "r"(scBase), "r"(invE8), "n"(SC_OFF), "n"(SH_OFF) : "memory");
    asm volatile(
      "{\n"
      "  .reg .b32 s0, d0, s1, d1, t, w;\n"
      "  add.rn.f16x2 s0, %0, %1; sub.rn.f16x2 d0, %0, %1;\n"
      "  add.rn.f16x2 s1, %2, %3; sub.rn.f16x2 d1, %2, %3;\n"
      "  add.rn.f16x2 %0, s0, s1; sub.rn.f16x2 %1, s0, s1;\n"
      "  add.rn.f16x2 %2, d0, d1; sub.rn.f16x2 %3, d0, d1;\n"
      "  prmt.b32 w, %0, %0, 0x1032; add.rn.f16x2 t, %0, w; sub.rn.f16x2 w, %0, w; prmt.b32 %0, t, w, 0x5410;\n"
      "  prmt.b32 w, %1, %1, 0x1032; add.rn.f16x2 t, %1, w; sub.rn.f16x2 w, %1, w; prmt.b32 %1, t, w, 0x5410;\n"
      "  prmt.b32 w, %2, %2, 0x1032; add.rn.f16x2 t, %2, w; sub.rn.f16x2 w, %2, w; prmt.b32 %2, t, w, 0x5410;\n"
      "  prmt.b32 w, %3, %3, 0x1032; add.rn.f16x2 t, %3, w; sub.rn.f16x2 w, %3, w; prmt.b32 %3, t, w, 0x5410;\n"
      "}\n"
      : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w) :: "memory");
    asm volatile(
      "{\n"
      "  .reg .b32 e8v, p0, p1;\n"
      "  .reg .b16 e0, e1;\n"
      "  prmt.b32 e8v, %4, %4, 0x3232;\n"
      "  mul.rn.f16x2 %0, %0, e8v; mul.rn.f16x2 %1, %1, e8v;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, %0; cvt.rn.satfinite.e4m3x2.f16x2 e1, %1;\n"
      "  mov.b32 p0, {e0, e1};\n"
      "  mul.rn.f16x2 %2, %2, e8v; mul.rn.f16x2 %3, %3, e8v;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, %2; cvt.rn.satfinite.e4m3x2.f16x2 e1, %3;\n"
      "  mov.b32 p1, {e0, e1};\n"
      "  st.global.v2.b32 [%5+%6], {p0, p1};\n"
      "}\n"
      : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w)
      : "r"(invE8), "l"(dstBase), "n"(DST_OFF) : "memory");
  } else {
    asm volatile(
      "{\n"
      "  .reg .b32 c0, c1, c2, c3, h0, h1, h2, h3, iv, e8v, p0, p1;\n"
      "  .reg .b16 e0, e1;\n"
      "  ld.shared.v4.b32 {c0,c1,c2,c3}, [%4+%7];\n"
      "  ld.shared.v4.b32 {h0,h1,h2,h3}, [%4+%8];\n"
      "  prmt.b32 iv,  %5, %5, 0x1010;\n"
      "  prmt.b32 e8v, %5, %5, 0x3232;\n"
      "  mul.rn.f16x2 c0, c0, iv; fma.rn.f16x2 c0, c0, %0, h0; mul.rn.f16x2 c0, c0, e8v;\n"
      "  mul.rn.f16x2 c1, c1, iv; fma.rn.f16x2 c1, c1, %1, h1; mul.rn.f16x2 c1, c1, e8v;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, c0; cvt.rn.satfinite.e4m3x2.f16x2 e1, c1; mov.b32 p0, {e0, e1};\n"
      "  mul.rn.f16x2 c2, c2, iv; fma.rn.f16x2 c2, c2, %2, h2; mul.rn.f16x2 c2, c2, e8v;\n"
      "  mul.rn.f16x2 c3, c3, iv; fma.rn.f16x2 c3, c3, %3, h3; mul.rn.f16x2 c3, c3, e8v;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, c2; cvt.rn.satfinite.e4m3x2.f16x2 e1, c3; mov.b32 p1, {e0, e1};\n"
      "  st.global.v2.b32 [%6+%9], {p0, p1};\n"
      "}\n"
      : : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(scBase), "r"(invE8), "l"(dstBase),
          "n"(SC_OFF), "n"(SH_OFF), "n"(DST_OFF) : "memory");
  }
}
#endif

// 1-wave Hopper E8 AdaLN (both X8MIX=true pre-QKVG and X8MIX=false pre-upSwiglu): REG:32 STACK:0 SHARED:4096 -> 12 CTAs/SM (1,584 >= 1,400) under MaxShared.
// Packs (inv, |e8|) into one 32-bit half2 reg + in-place subMean + post-subMean index recompute & memory-ordered PTX chunks -> 100% bit-exact with adaLnNoResW32K<true,true,8>.
template <int LB = 12, bool X8MIX = true>
__global__ void __launch_bounds__(160, LB)
adaLnNoResE8Lb12K(const half* __restrict__ act, const half* __restrict__ scale, const half* __restrict__ shift,
                  int lds, half* __restrict__ out, int period, float e8, uint64_t aProp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint64_t aPol = 0;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; }
  const __half2 h05 = __float2half2_rn(0.5f);
  auto sigmU32 = [&](uint32_t raw) __attribute__((always_inline)) -> uint32_t {
    __half2 hx = __hmul2(*reinterpret_cast<const __half2*>(&raw), h05);
    uint32_t t;
    asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&hx)));
    __half2 r = __hfma2(h05, *reinterpret_cast<const __half2*>(&t), h05);
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  auto sigmU4 = [&](uint4 u) __attribute__((always_inline)) -> uint4 {
    return make_uint4(sigmU32(u.x), sigmU32(u.y), sigmU32(u.z), sigmU32(u.w));
  };
  __shared__ uint4 sCond[2][3][32];
  {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = lane * 8u;
    const size_t token = (size_t)blockIdx.x;
    if (warp == 0) {
      sCond[0][0][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0)));
      sCond[0][1][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 256)));
      sCond[0][2][lane] = sigmU4(__ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + 512)));
    } else if (warp == 1) {
      sCond[1][0][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0));
      sCond[1][1][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 256));
      sCond[1][2][lane] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + 512));
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto ldAct = [&](const half* p16) __attribute__((always_inline)) -> uint4 {
    uint4 u;
    asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p16), "l"(aPol) : "memory");
    return u;
  };
  uint4 a0, a1, a2;
  {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = lane * 8u;
    const unsigned base = (warp * (unsigned)period + (unsigned)blockIdx.x) * 768u + c0;
    a0 = ldAct(act + base);
    a1 = ldAct(act + base + 256);
    a2 = ldAct(act + base + 512);
  }
  float s = 0.f, ss = 0.f;
  auto accU4ExactLA = [&](uint4 a) __attribute__((always_inline)) -> void {
    float accS, ss01, ss23;
    {
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
      const float s1 = f1.x + f1.y, ss1 = fmaf(f1.x, f1.x, f1.y * f1.y);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
      accS = (f0.x + f0.y) + s1;
      ss01 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss1));
    }
    {
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
      accS += (f2.x + f2.y);
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
      accS += (f3.x + f3.y);
      const float ss3 = fmaf(f3.x, f3.x, f3.y * f3.y);
      ss23 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss3));
    }
    s  += accS;
    ss += (ss01 + ss23);
  };
  accU4ExactLA(a0); accU4ExactLA(a1); accU4ExactLA(a2);
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    s  += __shfl_xor_sync(~0u, s, o);
    ss += __shfl_xor_sync(~0u, ss, o);
  }
  const float mean = s * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + 1e-5f * (1.f / 4096.f));
  const __half2 meanH = __float2half2_rn(mean);
  const uint32_t meanU = *reinterpret_cast<const uint32_t*>(&meanH);
  asm volatile(
    "sub.rn.f16x2 %0,  %0,  %12; sub.rn.f16x2 %1,  %1,  %12; sub.rn.f16x2 %2,  %2,  %12; sub.rn.f16x2 %3,  %3,  %12;\n"
    "sub.rn.f16x2 %4,  %4,  %12; sub.rn.f16x2 %5,  %5,  %12; sub.rn.f16x2 %6,  %6,  %12; sub.rn.f16x2 %7,  %7,  %12;\n"
    "sub.rn.f16x2 %8,  %8,  %12; sub.rn.f16x2 %9,  %9,  %12; sub.rn.f16x2 %10, %10, %12; sub.rn.f16x2 %11, %11, %12;\n"
    : "+r"(a0.x), "+r"(a0.y), "+r"(a0.z), "+r"(a0.w),
      "+r"(a1.x), "+r"(a1.y), "+r"(a1.z), "+r"(a1.w),
      "+r"(a2.x), "+r"(a2.y), "+r"(a2.z), "+r"(a2.w)
    : "r"(meanU) : "memory");
  uint8_t* dst;
  uint32_t sc0;
  const uint32_t sCondBase = static_cast<uint32_t>(__cvta_generic_to_shared(&sCond[0][0][0]));
  asm volatile(
    "{\n"
    "  .reg .u32 t, w, ln, c0, row, b;\n"
    "  mov.u32 t, %%tid.x;\n"
    "  shr.u32 w, t, 5;\n"
    "  and.b32 ln, t, 31;\n"
    "  shl.b32 c0, ln, 3;\n"
    "  mov.u32 row, %%ctaid.x;\n"
    "  mad.lo.u32 row, w, %3, row;\n"
    "  mad.lo.u32 b, row, 768, c0;\n"
    "  cvt.u64.u32 %0, b;\n"
    "  add.u64 %0, %2, %0;\n"
    "  shl.b32 ln, ln, 4;\n"
    "  add.u32 %1, %4, ln;\n"
    "}\n"
    : "=l"(dst), "=r"(sc0)
    : "l"(out), "r"(period), "r"(sCondBase) : "memory");
  float absE8;
  asm volatile("abs.f32 %0, %1;\n" : "=f"(absE8) : "f"(e8));
  const __half2 invE8H = __floats2half2_rn(inv, absE8);
  const uint32_t invE8U = *reinterpret_cast<const uint32_t*>(&invE8H);
  adalnE8Lb12EmitChunk<0, X8MIX>(dst, a0, sc0, invE8U);
  adalnE8Lb12EmitChunk<1, X8MIX>(dst, a1, sc0, invE8U);
  adalnE8Lb12EmitChunk<2, X8MIX>(dst, a2, sc0, invE8U);
#endif
}

template <bool E8>
inline void launchAdaLnNoRes(bool usePdl, const half* act, const half* scale, const half* shift,
                             int lds, half* out, int period, float e8, uint64_t aProp) {
  if constexpr (!E8) e8 = (float)dTrim16(1);
  static const int shEnv = getenv("AF3_FUSE_SHCOND") ? atoi(getenv("AF3_FUSE_SHCOND")) : 1;
  static const int lb11Env = getenv("AF3_FUSE_LB11") ? atoi(getenv("AF3_FUSE_LB11")) : 1;
  static const int lb12E8Env = getenv("AF3_FUSE_LB12_E8") ? atoi(getenv("AF3_FUSE_LB12_E8")) : 1;
  const int sm = tri90::smCount();
  const int w7 = (period + 7 * sm - 1) / (7 * sm);
  const int w8 = (period + 8 * sm - 1) / (8 * sm);
  if constexpr (!E8) {
    // (Danial Gharaie #8032732636: LB=11 compiles 16-bit SH_COND into 32 regs / 0 spill = 12 CTAs/SM -> 1 wave up to 12*SM;
    //  require w12 < w8 so (7*SM, 8*SM] keeps 46-reg LB=8 when both fit in one wave)
    if (lb11Env > 0) {
      const int w12 = (period + 12 * sm - 1) / (12 * sm);
      const bool useSh11 = (shEnv >= 2) || (shEnv == 1 && w12 < w8);
      if (useSh11) {
        auto ks = adaLnNoResW32K<false, true, 11>;
        static LF_TLS bool cSet11 = false;
        if (!cSet11) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); cSet11 = true; }
        if (usePdl) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, act, scale, shift, lds, out, period, e8, aProp);
        else        ks<<<(unsigned)period, 160, 0, STREAM>>>(act, scale, shift, lds, out, period, e8, aProp);
        return;
      }
    }
  } else if (lb12E8Env > 0 && hopperKernels()) {
    const int w12 = (period + 12 * sm - 1) / (12 * sm);
    if (lb12E8Env >= 2 || (shEnv >= 1 && w12 < w8)) {
      const float e8s = adalnE8Mix(e8);
      if (e8s < 0.f) {
        auto ks = adaLnNoResE8Lb12K<12, true>;
        static LF_TLS bool cSet12E8T = false;
        if (!cSet12E8T) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); cSet12E8T = true; }
        if (usePdl) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, act, scale, shift, lds, out, period, e8s, aProp);
        else        ks<<<(unsigned)period, 160, 0, STREAM>>>(act, scale, shift, lds, out, period, e8s, aProp);
      } else {
        auto ks = adaLnNoResE8Lb12K<12, false>;
        static LF_TLS bool cSet12E8F = false;
        if (!cSet12E8F) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); cSet12E8F = true; }
        if (usePdl) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, act, scale, shift, lds, out, period, e8s, aProp);
        else        ks<<<(unsigned)period, 160, 0, STREAM>>>(act, scale, shift, lds, out, period, e8s, aProp);
      }
      return;
    }
  }
  const bool useSh = (shEnv >= 2) || (shEnv == 1 && w8 < w7);
  if (useSh) {
    auto ks = adaLnNoResW32K<E8, true, 8>;
    static LF_TLS bool cSet = false;
    if (!cSet) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); cSet = true; }
    // (#867: the handshake sits AT the launch of a kernel that honours a negative e8 - adaLnNoResW32K<true, *> - and nowhere
    //  above it: a branch added in front of these two launches for another writer keeps the plain scale. ChatGPT's merge trace.)
    const float e8s = E8 ? adalnE8Mix(e8) : e8;
    if (usePdl) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, act, scale, shift, lds, out, period, e8s, aProp);
    else        ks<<<(unsigned)period, 160, 0, STREAM>>>(act, scale, shift, lds, out, period, e8s, aProp);
    return;
  }
  const float e8w = E8 ? adalnE8Mix(e8) : e8;       // (#867, as above)
  if (usePdl) pdlLaunch(adaLnNoResW32K<E8, false, 8>, dim3((unsigned)period), dim3(160), 0,
                        act, scale, shift, lds, out, period, e8w, aProp);
  else        adaLnNoResW32K<E8, false, 8><<<(unsigned)period, 160, 0, STREAM>>>(
                        act, scale, shift, lds, out, period, e8w, aProp);
}

template <class TO, class TI>
void gatedAddAdaLn(float* act, const TI* y, const TI* gate, int ldg, const TI* scale, const TI* shift,
                   int lds, TO* out, int rows, int C, int period, bool noRes = false,
                   const TI* scale2 = nullptr, const TI* shift2 = nullptr, TO* out2 = nullptr,
                   const TI* y2 = nullptr, const TI* gate2 = nullptr) {
  if (C % 128 == 0 && C / 4 <= 1024 && ldg % 4 == 0 && lds % 4 == 0) {
    auto launch = [&](auto rawTag) {
      constexpr bool R = decltype(rawTag)::value;
      if (C == 768) {
        constexpr unsigned th = (std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96u : 192u;
        if constexpr (std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
          static const bool adalnS8 = !(getenv("AF3_ADALN_S8") && !atoi(getenv("AF3_ADALN_S8")));
          static const bool pdl8 = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
          const bool sampleGridOk = y && !noRes && (out2 != nullptr) == (y2 != nullptr) && period >= actBf16MinN() && period <= 65535 &&
                                    rows == 5 * period && hopperKernels() && tri90::smCount() >= 114;
          if (ADALN_E8 > 0.f) {
            if (sampleGridOk && !out2 && adalnS8) {
              static const bool preCond = !(getenv("AF3_PRECOND") && !atoi(getenv("AF3_PRECOND")));
              static const int preActEnv = getenv("AF3_PREACT") ? atoi(getenv("AF3_PREACT")) : -1;
              // (REG:40 x 96 thr = 3840 regs/CTA -> 16 CTAs/SM fit in 1 wave on Hopper's 64K reg file; above that, REG:32 fits 20 CTAs/SM)
              const bool preAct = preActEnv >= 0 ? (preActEnv != 0) : ((int)rows <= 16 * tri90::smCount());
              static const int gaaTok = getenv("AF3_GAA_TOK") ? atoi(getenv("AF3_GAA_TOK")) : 0;   // (bit 0: the e4m3 form - +1.4 ms 8-bit on a GH200, off; bit 1: the f16 - -0.95)
              if ((gaaTok & 1) && preCond && preAct) {
                pdlLaunch(gatedAddAdaLnTokK<R, true>, dim3(period), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8);
                return;
              }
              static const int gaa480Env = getenv("AF3_GAA_480") ? atoi(getenv("AF3_GAA_480")) : -1;
            const int gaa480 = gaa480Env >= 0 ? gaa480Env : ((rows > 1536 && (period + 1) / 2 <= 2 * tri90::smCount()) ? 2 : 0);
              static const int gaaL2 = getenv("AF3_GAA_L2") ? atoi(getenv("AF3_GAA_L2")) : -1;
              using A = cuda::access_property;
              const uint64_t aProp = static_cast<uint64_t>((gaaL2 != 0) ? A{A::persisting{}} : A{});
              static const int gaaW32Env = getenv("AF3_GAA_W32") ? atoi(getenv("AF3_GAA_W32")) : -1;
              const bool gaaW32 = DT_ACT_F16 || (gaaW32Env >= 0 ? (gaaW32Env != 0) : ((period >= gaaW32MidN() && period > 2 * tri90::smCount()) || gaa8aW32Short(period)));
              if (gaaW32 && preCond) {
                if constexpr (!R) {
                  if (DT_ACT_BF16) {
                    float* actPtr = reinterpret_cast<float*>(DT_ACT_BF16);
                    const bool v8 = gaaBf16V8On() && (ldg & 7) == 0 && (lds & 7) == 0 &&
                        ((reinterpret_cast<uintptr_t>(actPtr) | reinterpret_cast<uintptr_t>(y) |
                          reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
                          reinterpret_cast<uintptr_t>(shift)) & 15u) == 0 &&
                        (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
                    static const int gaaR72Env = getenv("AF3_GAA_R72") ? atoi(getenv("AF3_GAA_R72")) : 1;
                    const bool gaaR72 = (gaaR72Env == 2) || (gaaR72Env == 1 && period > (DT_ACT_F16 ? 2 : 4) * tri90::smCount());
                    static const bool gaaA2Env = !(getenv("AF3_GAA_A2") && !atoi(getenv("AF3_GAA_A2")));
                    const bool gaaA2 = gaaA2Env && lfmath::allowApprox2();
                    if (DT_ACT_F16 && !(v8 && gaaA2)) { fprintf(stderr, "DT_ACT_F16 requires W32K V8 FAST_A2 (e8)\n"); lfExit(1); }
                    static const int gaaBcastEnv = getenv("AF3_GAA_BCAST") ? atoi(getenv("AF3_GAA_BCAST")) : -1;
                    const int smC = tri90::smCount();
                    const int gRowsC16 = (int)(((size_t)5 * period + 15) & ~(size_t)15);
                    // On 132 SMs, 333 tokens start the 14th 128-row tile across five samples.
                    const bool gaaBcast8 = DT_ACT_F16 && gaaR72 && (gaaBcastEnv >= 0 ? (gaaBcastEnv != 0)
                        : (period >= (smC == 132 ? 333 : 384) && period <= 409 && ((gRowsC16 + 127) / 128) * 8 <= smC));
                    static const int gaaShCond8Env = getenv("AF3_GAA_SHCOND") ? atoi(getenv("AF3_GAA_SHCOND")) : -1;
                    const bool gaaShCond8 = DT_ACT_F16 && gaaR72 && (gaaShCond8Env >= 0 ? (gaaShCond8Env > 0)
                        : (period > 5 * smC && period <= 8 * smC));
                    if (ADALN_Y8 > 0) {
                      const int y8f = ADALN_Y8; ADALN_Y8 = 0;
                      auto goY8 = [&](auto fmtTag) {
                        constexpr int F = decltype(fmtTag)::value;
                        const float e8y = adalnE8Mix(ADALN_E8);
                        if (gaaShCond8) {
                          auto ks = gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true, false, true, F>;
                          static LF_TLS bool c8y = false;
                          if (!c8y && gaaShCond8Env != 2) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); c8y = true; }
                          if (pdl8) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, e8y, aProp, (uint8_t*)nullptr);
                          else ks<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, e8y, aProp, (uint8_t*)nullptr);
                        } else {
                          auto ky = gaaBcast8 ? gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true, true, false, F>
                                              : gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true, false, false, F>;
                          if (pdl8) pdlLaunch(ky, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, e8y, aProp, (uint8_t*)nullptr);
                          else ky<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, e8y, aProp, (uint8_t*)nullptr);
                        }
                      };
                      if (y8f == 1) goY8(std::integral_constant<int, 1>{});
                      else          goY8(std::integral_constant<int, 2>{});
                      return;
                    }
                    if (gaaShCond8) {
                      auto ks = gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true, false, true>;
                      static LF_TLS bool c8 = false;
                      if (!c8 && gaaShCond8Env != 2) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); c8 = true; }
                      const float e8s = adalnE8Mix(ADALN_E8);      // (#867: a FAST_A2 instance)
                      if (pdl8) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, e8s, aProp, (uint8_t*)nullptr);
                      else ks<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, e8s, aProp, (uint8_t*)nullptr);
                      return;
                    }
                    auto k = DT_ACT_F16
                               ? (gaaBcast8 ? gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true, true>
                                            : (gaaR72 ? gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true, true>
                                                      : gatedAddAdaLnW32K<false, 1, true, true, true, true, false, false, true, true>))
                               : (v8 ? (gaaA2 ? (gaaR72 ? gatedAddAdaLnW32K<false, 1, true, true, true, true, true, false, true>
                                                        : gatedAddAdaLnW32K<false, 1, true, true, true, true, false, false, true>)
                                              : (gaaR72 ? gatedAddAdaLnW32K<false, 1, true, true, true, true, true>
                                                        : gatedAddAdaLnW32K<false, 1, true, true, true, true, false>))
                                     : gatedAddAdaLnW32K<false, 1, true, true, true, false>);
                    const float e8k = (DT_ACT_F16 || (v8 && gaaA2)) ? adalnE8Mix(ADALN_E8) : ADALN_E8;      // (#867: only the FAST_A2 instances mix)
                    if (pdl8) pdlLaunch(k, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, e8k, aProp, (uint8_t*)nullptr);
                    else k<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, e8k, aProp, (uint8_t*)nullptr);
                    return;
                  }
                }
                if (pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, true, true>, dim3((unsigned)period), dim3(160), 0, act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr);
                else gatedAddAdaLnW32K<R, 1, true, true><<<(unsigned)period, 160, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr);
                return;
              }
              if (gaa480 > 0 && preCond) {
                if (gaa480 >= 2) {
                  auto k960 = preAct ? gatedAddAdaLnBundledK<R, 2, true, true, true> : gatedAddAdaLnBundledK<R, 2, true, true, false>;
                  if (pdl8) pdlLaunch(k960, dim3((unsigned)((period + 1) / 2)), dim3(960), 0, act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                  else k960<<<(unsigned)((period + 1) / 2), 960, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                } else {
                  auto k480 = preAct ? gatedAddAdaLnBundledK<R, 1, true, true, true> : gatedAddAdaLnBundledK<R, 1, true, true, false>;
                  if (pdl8) pdlLaunch(k480, dim3((unsigned)period), dim3(480), 0, act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                  else k480<<<(unsigned)period, 480, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                }
                return;
              }
              if constexpr (!R) {
                if (DT_ACT_BF16 && preCond) {
                  float* actPtr = reinterpret_cast<float*>(DT_ACT_BF16);
                  const bool v8 = gaaBf16V8On() && (ldg & 7) == 0 && (lds & 7) == 0 &&
                      ((reinterpret_cast<uintptr_t>(actPtr) | reinterpret_cast<uintptr_t>(y) |
                        reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
                        reinterpret_cast<uintptr_t>(shift)) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
                  auto k16 = v8 ? (preAct ? gatedAddAdaLnSamplesK<false, false, true, true, true, true, true>
                                          : gatedAddAdaLnSamplesK<false, false, true, true, false, true, true>)
                                : (preAct ? gatedAddAdaLnSamplesK<false, false, true, true, true, true, false>
                                          : gatedAddAdaLnSamplesK<false, false, true, true, false, true, false>);
                  if (pdl8) pdlLaunch(k16, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                      scale2, shift2, out2, y2, gate2, ADALN_E8, aProp);
                  else k16<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                      scale2, shift2, out2, y2, gate2, ADALN_E8, aProp);
                  return;
                }
              }
              auto kernel = preCond ? (preAct ? gatedAddAdaLnSamplesK<R, false, true, true, true>
                                              : gatedAddAdaLnSamplesK<R, false, true, true, false>)
                                    : gatedAddAdaLnSamplesK<R, false, false, true, false>;
              if (pdl8) pdlLaunch(kernel, dim3(5, period), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, period,
                                  scale2, shift2, out2, y2, gate2, ADALN_E8, aProp);
              else kernel<<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period,
                                  scale2, shift2, out2, y2, gate2, ADALN_E8, aProp);
              return;
            }
            if (adalnS8 && ADALN_E8B == 0.f && !ADALN_X8 && gaaW32NsOk((size_t)rows, period, y != nullptr, noRes, out2 != nullptr, y2 != nullptr)) {   // (#855b)
              static const int gaaL2n = getenv("AF3_GAA_L2") ? atoi(getenv("AF3_GAA_L2")) : -1;
              using AN = cuda::access_property;
              const uint64_t aPropN = static_cast<uint64_t>((gaaL2n != 0) ? AN{AN::persisting{}} : AN{});
              const unsigned thN = 32u * (unsigned)((size_t)rows / (size_t)period);
              if (pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, true, true>, dim3((unsigned)period), dim3(thN), 0, act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aPropN, (uint8_t*)nullptr);
              else gatedAddAdaLnW32K<R, 1, true, true><<<(unsigned)period, thN, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aPropN, (uint8_t*)nullptr);
              return;
            }
            { if (gaaVecPdl()) pdlLaunch(gatedAddAdaLnVecK<TO, TI, R, 6, true>, dim3(rows), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8);
              else gatedAddAdaLnVecK<TO, TI, R, 6, true><<<rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8); } return;
          }
          if (ADALN_E8B > 0.f && out2) { if (gaaVecPdl()) pdlLaunch(gatedAddAdaLnVecK<TO, TI, R, 6, false, true>, dim3(rows), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8B);
            else gatedAddAdaLnVecK<TO, TI, R, 6, false, true><<<rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8B); return; }
          if (sampleGridOk && (!fp8TriHopper() || adalnS8)) {
            static const bool preCond = !(getenv("AF3_PRECOND") && !atoi(getenv("AF3_PRECOND")));
            static const int preActEnv = getenv("AF3_PREACT") ? atoi(getenv("AF3_PREACT")) : -1;
            const bool preAct = preActEnv >= 0 ? (preActEnv != 0) : ((int)rows <= 16 * tri90::smCount());
            static const int gaaTok = getenv("AF3_GAA_TOK") ? atoi(getenv("AF3_GAA_TOK")) : 0;   // (lost 1.3 ms 8-bit on an SXM: off)
            if ((gaaTok & 2) && preCond && preAct && !out2 && (!fp8TriHopper() || pdl8)) {
              static const bool carve = [] {   // (Gemini: the largest shared carveout, as the QKV kernel beside it wants)
                if (!(getenv("AF3_GAA_CARVE") && !atoi(getenv("AF3_GAA_CARVE"))))
                  cudaFuncSetAttribute(gatedAddAdaLnTokK<R, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                return true;
              }();
              (void)carve;
              pdlLaunch(gatedAddAdaLnTokK<R, false>, dim3(period), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, period, 0.f);
              return;
            }
            static const int gaa480Env = getenv("AF3_GAA_480") ? atoi(getenv("AF3_GAA_480")) : -1;
            const int gaa480 = gaa480Env >= 0 ? gaa480Env
                : ((rows > 1536 && (period + 1) / 2 <= 2 * tri90::smCount()) ? 2
                   : ((!fp8TriHopper() && period <= 2 * tri90::smCount()) ? 1 : 0));
            static const int gaaL2 = getenv("AF3_GAA_L2") ? atoi(getenv("AF3_GAA_L2")) : -1;
            using A = cuda::access_property;
            const uint64_t aProp = static_cast<uint64_t>((gaaL2 != 0) ? A{A::persisting{}} : A{});
            static const int gaaW32Env = getenv("AF3_GAA_W32") ? atoi(getenv("AF3_GAA_W32")) : -1;
            const bool gaaW32 = DT_ACT_F16 || (gaaW32Env >= 0 ? (gaaW32Env != 0) : ((period >= gaaW32MidN() && period > 2 * tri90::smCount()) || gaa16aW32Short(period)));
            if (gaaW32 && preCond && !out2) {
              if constexpr (!R) {
                if (DT_ACT_BF16) {
                  float* actPtr = reinterpret_cast<float*>(DT_ACT_BF16);
                  const bool v8 = gaaBf16V8On() && (ldg & 7) == 0 && (lds & 7) == 0 &&
                      ((reinterpret_cast<uintptr_t>(actPtr) | reinterpret_cast<uintptr_t>(y) |
                        reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
                        reinterpret_cast<uintptr_t>(shift) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
                  static const int gaaR72Env = getenv("AF3_GAA_R72") ? atoi(getenv("AF3_GAA_R72")) : 1;
                  const bool gaaR72 = (gaaR72Env == 2) || (gaaR72Env == 1 && period > (DT_ACT_F16 ? 2 : 4) * tri90::smCount());
                  static const bool gaaA2Env = !(getenv("AF3_GAA_A2") && !atoi(getenv("AF3_GAA_A2")));
                  const bool gaaA2 = gaaA2Env && lfmath::allowApprox2();
                  if (DT_ACT_F16 && !(v8 && gaaA2)) { fprintf(stderr, "DT_ACT_F16 requires W32K V8 FAST_A2 (f16)\n"); lfExit(1); }
                  static const int gaaBcastEnv16 = getenv("AF3_GAA_BCAST") ? atoi(getenv("AF3_GAA_BCAST")) : -1;
                  const int smC16 = tri90::smCount();
                  const bool gaaBcast16 = DT_ACT_F16 && gaaR72 && (gaaBcastEnv16 >= 0 ? (gaaBcastEnv16 != 0)
                      : (period >= (smC16 == 132 ? 352 : 360) && period <= 5 * smC16));
                  static const int gaaShCond16Env = getenv("AF3_GAA_SHCOND") ? atoi(getenv("AF3_GAA_SHCOND")) : -1;
                  const bool w8lt5 = ((period + 8 * smC16 - 1) / (8 * smC16)) < ((period + 5 * smC16 - 1) / (5 * smC16));
                  const bool gaaShCond16 = DT_ACT_F16 && gaaR72 && !(v8 && ADALN_X8 && pdl8) &&
                      (gaaShCond16Env >= 0 ? (gaaShCond16Env > 0) : (w8lt5 && period <= 1408));
                  if (ADALN_Y8 > 0) {
                    if (!DT_ACT_F16 || (v8 && ADALN_X8 && pdl8)) { fprintf(stderr, "AF3_DIFF_Y8: incompatible 16a2 GAA state\n"); lfExit(1); }
                    const int y8f = ADALN_Y8; ADALN_Y8 = 0;
                    const float tr16 = (float)dTrim16(1);
                    auto goY8_16 = [&](auto fmtTag) {
                      constexpr int F = decltype(fmtTag)::value;
                      if (gaaShCond16) {
                        auto ks = gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true, false, true, F>;
                        static LF_TLS bool c16y = false;
                        if (!c16y && gaaShCond16Env != 2) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); c16y = true; }
                        if (!fp8TriHopper() || pdl8) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, tr16, aProp, (uint8_t*)nullptr);
                        else ks<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, tr16, aProp, (uint8_t*)nullptr);
                      } else {
                        auto ky = gaaBcast16 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true, true, false, F>
                                             : gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true, false, false, F>;
                        if (!fp8TriHopper() || pdl8) pdlLaunch(ky, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, tr16, aProp, (uint8_t*)nullptr);
                        else ky<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, tr16, aProp, (uint8_t*)nullptr);
                      }
                    };
                    if (y8f == 1) goY8_16(std::integral_constant<int, 1>{});
                    else          goY8_16(std::integral_constant<int, 2>{});
                    return;
                  }
                  if (gaaShCond16) {
                    auto ks = gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true, false, true>;
                    static LF_TLS bool c16 = false;
                    if (!c16 && gaaShCond16Env != 2) { cudaFuncSetAttribute(ks, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); c16 = true; }
                    if (!fp8TriHopper() || pdl8) pdlLaunch(ks, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, DT_ACT_F16 ? (float)dTrim16(1) : 0.f, aProp, (uint8_t*)nullptr);
                    else ks<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, DT_ACT_F16 ? (float)dTrim16(1) : 0.f, aProp, (uint8_t*)nullptr);
                    return;
                  }
                  auto k = DT_ACT_F16
                             ? (gaaBcast16 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true, true>
                                           : (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true, true>
                                                     : gatedAddAdaLnW32K<false, 1, false, true, true, true, false, false, true, true>))
                             : (v8 ? (gaaA2 ? (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, false, true>
                                                      : gatedAddAdaLnW32K<false, 1, false, true, true, true, false, false, true>)
                                            : (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true>
                                                      : gatedAddAdaLnW32K<false, 1, false, true, true, true, false>))
                                   : gatedAddAdaLnW32K<false, 1, false, true, true, false>);
                  if (v8 && ADALN_X8 && pdl8) {
                    auto kx = DT_ACT_F16
                                ? (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, true, true, true>
                                          : gatedAddAdaLnW32K<false, 1, false, true, true, true, false, true, true, true>)
                                : (gaaA2 ? (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, true, true>
                                                   : gatedAddAdaLnW32K<false, 1, false, true, true, true, false, true, true>)
                                         : (gaaR72 ? gatedAddAdaLnW32K<false, 1, false, true, true, true, true, true>
                                                   : gatedAddAdaLnW32K<false, 1, false, true, true, true, false, true>));
                    pdlLaunch(kx, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 16.f, aProp, ADALN_X8);
                    ADALN_X8_DONE = true;
                    return;
                  }
                  if (!fp8TriHopper() || pdl8) pdlLaunch(k, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, DT_ACT_F16 ? (float)dTrim16(1) : 0.f, aProp, (uint8_t*)nullptr);
                  else k<<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, DT_ACT_F16 ? (float)dTrim16(1) : 0.f, aProp, (uint8_t*)nullptr);
                  return;
                }
              }
              if (!fp8TriHopper() || pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, false, true>, dim3((unsigned)period), dim3(160), 0, act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr);
              else gatedAddAdaLnW32K<R, 1, false, true><<<(unsigned)period, 160, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr);
              return;
            }
            if (gaa480 > 0 && preCond && !out2) {
              if (gaa480 >= 2) {
                auto k960 = preAct ? gatedAddAdaLnBundledK<R, 2, true, false, true> : gatedAddAdaLnBundledK<R, 2, true, false, false>;
                if (!fp8TriHopper() || pdl8) pdlLaunch(k960, dim3((unsigned)((period + 1) / 2)), dim3(960), 0, act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
                else k960<<<(unsigned)((period + 1) / 2), 960, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              } else {
                auto k480 = preAct ? gatedAddAdaLnBundledK<R, 1, true, false, true> : gatedAddAdaLnBundledK<R, 1, true, false, false>;
                if (!fp8TriHopper() || pdl8) pdlLaunch(k480, dim3((unsigned)period), dim3(480), 0, act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
                else k480<<<(unsigned)period, 480, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              }
              return;
            }
            if constexpr (!R) {
              if (DT_ACT_BF16 && preCond && !out2) {
                float* actPtr = reinterpret_cast<float*>(DT_ACT_BF16);
                const bool v8 = gaaBf16V8On() && (ldg & 7) == 0 && (lds & 7) == 0 &&
                    ((reinterpret_cast<uintptr_t>(actPtr) | reinterpret_cast<uintptr_t>(y) |
                      reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
                      reinterpret_cast<uintptr_t>(shift) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
                // (fable, AF3_QKVG8=1 / 3 below 1,025 rows - AF3_QKVG8_S=0 keeps it off there: the same kernel also writes its
                //  output e4m3 x16 into ADALN_X8, for the V + gate tiles of dgemm90::mixTile192PersistK)
                static const bool x8Samples = !(getenv("AF3_QKVG8_S") && !atoi(getenv("AF3_QKVG8_S")));
                if (v8 && preAct && ADALN_X8 && pdl8 && x8Samples && fp8TriHopper()) {
                  pdlLaunch(gatedAddAdaLnSamplesK<false, false, true, false, true, true, true, true>, dim3(5, period), dim3(th), 0,
                            actPtr, y, gate, ldg, scale, shift, lds, out, period,
                            scale2, shift2, reinterpret_cast<half*>(ADALN_X8), y2, gate2, 16.f, aProp);
                  ADALN_X8_DONE = true;
                  return;
                }
                auto k16 = v8 ? (preAct ? gatedAddAdaLnSamplesK<false, false, true, false, true, true, true>
                                        : gatedAddAdaLnSamplesK<false, false, true, false, false, true, true>)
                              : (preAct ? gatedAddAdaLnSamplesK<false, false, true, false, true, true, false>
                                        : gatedAddAdaLnSamplesK<false, false, true, false, false, true, false>);
                if (!fp8TriHopper() || pdl8)
                  pdlLaunch(k16, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                            scale2, shift2, out2, y2, gate2, 0.f, aProp);
                else k16<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                            scale2, shift2, out2, y2, gate2, 0.f, aProp);
                return;
              }
            }
            auto kernel = preCond ? (out2 ? gatedAddAdaLnSamplesK<R, true, true, false, false>
                                          : (preAct ? gatedAddAdaLnSamplesK<R, false, true, false, true>
                                                    : gatedAddAdaLnSamplesK<R, false, true, false, false>))
                                  : (out2 ? gatedAddAdaLnSamplesK<R, true, false, false, false>
                                          : gatedAddAdaLnSamplesK<R, false, false, false, false>);
            if (!fp8TriHopper() || pdl8)
              pdlLaunch(kernel, dim3(5, period), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, period,
                        scale2, shift2, out2, y2, gate2, 0.f, aProp);
            else
              kernel<<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period,
                        scale2, shift2, out2, y2, gate2, 0.f, aProp);
            return;
          }
          if ((!fp8TriHopper() || adalnS8) && ADALN_E8B == 0.f && !ADALN_X8 && gaaW32NsOk((size_t)rows, period, y != nullptr, noRes, out2 != nullptr, y2 != nullptr)) {   // (#855b)
            static const int gaaL2n = getenv("AF3_GAA_L2") ? atoi(getenv("AF3_GAA_L2")) : -1;
            using AN = cuda::access_property;
            const uint64_t aPropN = static_cast<uint64_t>((gaaL2n != 0) ? AN{AN::persisting{}} : AN{});
            const unsigned thN = 32u * (unsigned)((size_t)rows / (size_t)period);
            if (!fp8TriHopper() || pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, false, true>, dim3((unsigned)period), dim3(thN), 0, act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aPropN, (uint8_t*)nullptr);
            else gatedAddAdaLnW32K<R, 1, false, true><<<(unsigned)period, thN, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period, 0.f, aPropN, (uint8_t*)nullptr);
            return;
          }
        }
        if (gaaVecPdl()) pdlLaunch(gatedAddAdaLnVecK<TO, TI, R, 6>, dim3(rows), dim3(th), 0, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, 0.f);
        else gatedAddAdaLnVecK<TO, TI, R, 6><<<rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2);
      } else if (C == 384) { if (gaaVecPdl()) pdlLaunch(gatedAddAdaLnVecK<TO, TI, R, 3>, dim3(rows), dim3(96), 0, act, y, gate, ldg, scale, shift, lds, out, 384, period, noRes, scale2, shift2, out2, y2, gate2, 0.f);
        else gatedAddAdaLnVecK<TO, TI, R, 3><<<rows, 96, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, 384, period, noRes, scale2, shift2, out2, y2, gate2); }
      else { if (gaaVecPdl()) pdlLaunch(gatedAddAdaLnVecK<TO, TI, R, 0>, dim3(rows), dim3(C / 4), 0, act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2, 0.f);
        else gatedAddAdaLnVecK<TO, TI, R, 0><<<rows, C / 4, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2); }
    };
    if (ADA_RAW) launch(std::true_type{});
    else launch(std::false_type{});
  } else if constexpr (std::is_same_v<TI, float>) {
    if (ADA_RAW) gatedAddAdaLnK<TO, true><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
    else gatedAddAdaLnK<TO><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
  } else { fprintf(stderr, "gatedAddAdaLn: no f16-input kernel for %d channels\n", C); lfExit(1); }
}
// x += y * sigmoid(gate) with the gate read at a row stride, row r % period
template <class TI>
__global__ void addGatedStridedK(float* x, const TI* y, const TI* gate, int ld, size_t rows, int C, int period,
                                 const TI* y2 = nullptr, const TI* gate2 = nullptr) {
  { const unsigned long long oR = LF_DT_OFF[1]; if (oR) { gate += oR; if (gate2) gate2 += oR; } }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && rows * C < (1ull << 32)) {
    unsigned c4 = (unsigned)(C >> 2), u = (unsigned)t;
    if (u >= (unsigned)rows * c4) return;
    unsigned r = u / c4, c = (u - r * c4) * 4;
    unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
    float4 xv = *(const float4*)(x + (size_t)u * 4);
    float4 yv = load4(y + (size_t)u * 4), gv = load4(gate + (size_t)pr * ld + c);
    xv.x += yv.x * sigm(gv.x); xv.y += yv.y * sigm(gv.y); xv.z += yv.z * sigm(gv.z); xv.w += yv.w * sigm(gv.w);
    if (y2) {
      float4 yv2 = load4(y2 + (size_t)u * 4), gv2 = load4(gate2 + (size_t)pr * ld + c);
      xv.x += yv2.x * sigm(gv2.x); xv.y += yv2.y * sigm(gv2.y); xv.z += yv2.z * sigm(gv2.z); xv.w += yv2.w * sigm(gv2.w);
    }
    *(float4*)(x + (size_t)u * 4) = xv;
    return;
  }
  if (t >= rows * C) return;
  unsigned r; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C; r = u / cu; c = (int)(u - r * cu);
  } else { r = (unsigned)(t / C); c = (int)(t % C); }
  unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
  float v = x[t] + toF(y[t]) * sigm(toF(gate[(size_t)pr * ld + c]));
  if (y2) v += toF(y2[t]) * sigm(toF(gate2[(size_t)pr * ld + c]));
  x[t] = v;
}
// out[k * n + i] = src[k * n + i] + v[i] (fused copy + broadcast add)
__global__ void copyAddBroadcastK(const float* __restrict__ src, const float* __restrict__ v,
                                  float* __restrict__ out, size_t n, size_t total) {
  if ((n & 3) == 0 && (total & 3) == 0) {
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n4 = n >> 2, tot4 = total >> 2;
    if (t4 >= tot4) return;
    size_t i4 = t4 < n4 ? t4 : (tot4 < (1ull << 32) ? (unsigned)t4 % (unsigned)n4 : t4 % n4);
    float4 a = reinterpret_cast<const float4*>(src)[t4], b = reinterpret_cast<const float4*>(v)[i4];
    reinterpret_cast<float4*>(out)[t4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < total) out[t] = src[t] + v[t < n ? t : t % n];
}

// Every block's conditioning projections as two matrices, built once on the host:
//   cond' = LN0(cond) (no affine) -> [attn scale | attn shift | ffw scale | ffw shift] per block,
//   the per-block LayerNorm scale folded into the weights (LN_s(x) W = LN0(x) diag(s) W);
//   cond -> [attn zero gate | ffw zero gate] per block.
// out[k][c] = scale[k] * W[k][c] and out[k][C + c] = scale[k] * Wshift[k][c], rows ld apart
__global__ void foldCondK(float* out, size_t ld, const float* scale, const float* w, const float* wshift, int Cc, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)Cc * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  out[k * ld + c] = scale[k] * w[t];
  out[k * ld + C + c] = scale[k] * wshift[t];
}
// flat [(i, j)][blocks * heads] -> block b's [h][i][stride] f16, log2(e)-scaled, zeros past n
__global__ void flatToBiasHalfK(const float* flat, half* out, int block, int nblocks, int heads, int n, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * n * stride) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n), h = (int)(rest / n);
  out[t] = __float2half(j < n ? flat[((size_t)i * n + j) * nblocks * heads + block * heads + h] * LOG2E : 0.f);
}
// every block of a super block at once over rows [i0, i0 + ri): the flat chunk's (i, j) rows (ps * heads floats, all its
// blocks' heads) read whole through a 32-row tile, each block's [h][i][stride] written 32 columns a warp - where a thread
// an output read one float of a 256-byte row, a launch a block (173 of a step's ~213 ms at 2,964 tokens streamed)
struct SuperBias {
  half* p[8];
  __device__ __forceinline__ half* at(int b) const {
    return b < 4 ? (b < 2 ? (b ? p[1] : p[0]) : (b == 2 ? p[2] : p[3]))
                 : (b < 6 ? (b == 4 ? p[4] : p[5]) : (b == 6 ? p[6] : p[7]));
  }
};
__global__ void flatToBiasSuperK(const float* __restrict__ flat, SuperBias out, int ps, int heads, int n, int stride, int i0,
                                 int planeRows = 0) {
  // planeRows: the rows a head's plane holds (0: n) - a sharded pair's held query rows
  extern __shared__ float tileS[];                  // [32][ps * heads + 1]
  const int PH = ps * heads, LD = PH + 1, ii = blockIdx.y, j0 = blockIdx.x * 32;
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int jj = t / PH, c = t % PH, j = j0 + jj;
    tileS[jj * LD + c] = j < n ? flat[((size_t)ii * n + j) * PH + c] : 0.f;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int c = t / 32, jj = t % 32, j = j0 + jj;
    if (j >= stride) continue;
    int b = c / heads, h = c % heads;
    half* dst = out.at(b);
    if (!dst) continue;
    dst[((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j] = __float2half(tileS[jj * LD + c] * LOG2E);
  }
}
// the projection and the layout in one kernel (CZ input channels, O = ps * heads outputs): 64 consecutive pairs of row
// i0 + ii a block, their f16 LayerNorm'd rows and the weight staged, a warp's 16 pairs x O outputs on the tensor cores,
// then each block's [h][i][stride] written 64 columns at a time - the f32 flat chunk never written or read (the
// projection and flatToBiasSuperK moved 42.7 GB a super block at 6,916 tokens, this 18.3)
template <int CZ, int O>
__global__ void __launch_bounds__(128) pairBiasSuperK(const half* __restrict__ pn, const half* __restrict__ Wt, SuperBias out,
                                                      int heads, int n, int stride, int i0, int planeRows = 0, int ldw = O) {
  constexpr int LDA = CZ + 8, LDW = O + 8, LDO = 64 + 8, KS = CZ / 16, NT = O / 8;
  static_assert(CZ % 16 == 0 && O % 16 == 0, "whole MMA tiles");
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = (half*)smem; half* Ws = As + 64 * LDA; half* Os = (half*)smem;          // Os takes As once it is fragments
  const int ii = blockIdx.y, j0 = blockIdx.x * 64, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  for (int t = threadIdx.x; t < 64 * (CZ / 8); t += 128) {
    int r = t / (CZ / 8), c = (t % (CZ / 8)) * 8, j = j0 + r;
    cpAsync16(As + r * LDA + c, pn + ((size_t)ii * n + (j < n ? j : 0)) * CZ + c, j < n);
  }
  for (int t = threadIdx.x; t < CZ * (O / 8); t += 128) {
    int k = t / (O / 8), c = (t % (O / 8)) * 8;
    cpAsync16(Ws + k * LDW + c, Wt + (size_t)k * ldw + c, true);
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  float acc[NT][4] = {};
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    uint32_t xa[4];
    ldsm4(xa, As + (warp * 16 + (lane & 15)) * LDA + ks * 16 + (lane >> 4) * 8);
#pragma unroll
    for (int n2 = 0; n2 < O / 16; ++n2) {
      uint32_t fb[4];
      ldsm4t(fb, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + n2 * 16 + (lane >> 4) * 8);
      mma16816(acc[2 * n2], xa, fb[0], fb[1]);
      mma16816(acc[2 * n2 + 1], xa, fb[2], fb[3]);
    }
  }
  __syncthreads();                                   // every warp's fragments are taken: As becomes the output stage
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const bool l0 = j0 + r0 < n, l1 = j0 + r1 < n;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int o = nt * 8 + tig * 2;
    Os[o * LDO + r0] = __float2half(l0 ? acc[nt][0] * LOG2E : 0.f); Os[(o + 1) * LDO + r0] = __float2half(l0 ? acc[nt][1] * LOG2E : 0.f);
    Os[o * LDO + r1] = __float2half(l1 ? acc[nt][2] * LOG2E : 0.f); Os[(o + 1) * LDO + r1] = __float2half(l1 ? acc[nt][3] * LOG2E : 0.f);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < O * 8; t += 128) {
    int o = t / 8, c = (t % 8) * 8, j = j0 + c;
    int b = o / heads, h = o % heads;
    half* dst = out.at(b);
    if (j >= stride || !dst) continue;
    *reinterpret_cast<uint4*>(dst + ((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j) =
      *reinterpret_cast<const uint4*>(Os + o * LDO + c);
  }
}
// Bit-exact all-6-superblocks-in-1-pass pair bias projection on Hopper (AF3_PAIR_BIAS_ALL6):
// reads pn16 ONCE (6x fewer HBM reads) and keeps all 6 super blocks' weights (108 KiB) resident in SMEM across tiles.
struct PairBiasW6 { const half* w[6]; };
struct PairBiasOut24 { half* p[24]; };
__global__ void __launch_bounds__(512, 1) pairBiasAll6K(const half* __restrict__ pn, PairBiasW6 W, PairBiasOut24 out,
                                                        int heads, int n, int stride, int rowsB) {
  constexpr int CZ = 128, O = 64, LDA = CZ + 8, LDW = O + 8, LDO = 64 + 8, KS = 8, NT = 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* WsAll = (half*)smem;
  half* AsAll = WsAll + 6 * CZ * LDW;
  half* OsAll = AsAll + 4 * 64 * LDA;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  for (int sb = 0; sb < 6; ++sb) {
    half* Ws = WsAll + sb * CZ * LDW;
    const half* Wt = W.w[sb];
    for (int t = tid; t < CZ * (O / 8); t += 512) {
      int k = t / (O / 8), c = (t % (O / 8)) * 8;
      cpAsync16(Ws + k * LDW + c, Wt + (size_t)k * O + c, true);
    }
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  const int nJ = (stride + 63) / 64, total = nJ * rowsB;
  half* As = AsAll + wg * 64 * LDA;
  half* Os = OsAll + wg * 64 * LDO;
  for (int tile = (int)blockIdx.x * 4 + wg; tile < total; tile += (int)gridDim.x * 4) {
    const int ii = tile / nJ, j0 = (tile - ii * nJ) * 64;
    for (int t = ltid; t < 64 * (CZ / 8); t += 128) {
      int r = t / (CZ / 8), c = (t % (CZ / 8)) * 8, j = j0 + r;
      cpAsync16(As + r * LDA + c, pn + ((size_t)ii * n + (j < n ? j : 0)) * CZ + c, j < n);
    }
    cpCommit(); cpWait<0>();
    asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
      ldsm4(xa[ks], As + (warp * 16 + (lane & 15)) * LDA + ks * 16 + (lane >> 4) * 8);
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const bool l0 = j0 + r0 < n, l1 = j0 + r1 < n;
    for (int sb = 0; sb < 6; ++sb) {
      const half* Ws = WsAll + sb * CZ * LDW;
      float acc[NT][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < O / 16; ++n2) {
          uint32_t fb[4];
          ldsm4t(fb, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + n2 * 16 + (lane >> 4) * 8);
          mma16816(acc[2 * n2], xa[ks], fb[0], fb[1]);
          mma16816(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int o = nt * 8 + tig * 2;
        Os[o * LDO + r0] = __float2half(l0 ? acc[nt][0] * LOG2E : 0.f); Os[(o + 1) * LDO + r0] = __float2half(l0 ? acc[nt][1] * LOG2E : 0.f);
        Os[o * LDO + r1] = __float2half(l1 ? acc[nt][2] * LOG2E : 0.f); Os[(o + 1) * LDO + r1] = __float2half(l1 ? acc[nt][3] * LOG2E : 0.f);
      }
      asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      for (int t = ltid; t < O * 8; t += 128) {
        int o = t / 8, c = (t % 8) * 8, j = j0 + c;
        int b = sb * 4 + (o / heads), h = o % heads;
        half* dst = out.p[b];
        if (j >= stride || !dst) continue;
        *reinterpret_cast<uint4*>(dst + ((size_t)h * rowsB + ii) * stride + j) =
          *reinterpret_cast<const uint4*>(Os + o * LDO + c);
      }
      asm volatile("bar.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
  }
}
// layerNormSlowK into f16, no offset: the two-pass variance, the module's convention
__global__ void __launch_bounds__(256, 8)
layerNormSlowHalfK(const float* __restrict__ in, half* __restrict__ out, size_t rows, int C, const float* __restrict__ scale) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  if (C == 128) {
    float xv[4], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = __ldg(x + lane + k * 32); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 128;
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 128 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + k * 32;
      out[row * 128 + c] = __float2half((xv[k] - mean) * inv * __ldg(scale + c));
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += __ldg(x + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = __ldg(x + c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = __float2half((__ldg(x + c) - mean) * inv * __ldg(scale + c));
}
inline LF_TLS half* PN16_GIVEN = nullptr;     // a streamed preparation's LayerNorm'd pair (prepareTransformer)
// OpenDDE's structural-token attention bias [i][j] (the expander's, structural.cuh), added to every head's pair logits in
// every diffusion transformer block, as genuine OpenDDE's DiffusionTransformer takes extra_attn_bias and af3-any-model's
// extra_pair_bias; null for every other model. Set by the fold before the conditioning is prepared.
// 🔴 MISSING UNTIL 2026-12-04: the expander built it and only the refiner and the confidence head read it - against
// genuine on CASP17 30zr (fp32, identical inputs) the denoiser's last-steps correction was 17% off (0.27% with it)
inline LF_TLS const float* DIFF_EXTRA_BIAS = nullptr;
__global__ void addExtraBiasK(float* L, const float* B, size_t pairs, int heads) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * heads) return;
  L[t] += B[t % pairs];
}
// the f16 form: [h][i][stride], log2(e)-scaled, rows [0, rows) of n, columns past n left zero
__global__ void addExtraBiasHalfK(half* out, const float* B, int heads, int n, int rows, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * rows * stride) return;
  int j = (int)(t % stride), i = (int)((t / stride) % rows);
  if (j >= n) return;
  out[t] = __float2half(__half2float(out[t]) + B[(size_t)i * n + j] * LOG2E);
}
inline void addExtraBiasHalf(half* out, int heads, int n, int stride) {
  if (DIFF_EXTRA_BIAS && out) addExtraBiasHalfK<<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(out, DIFF_EXTRA_BIAS, heads, n, n, stride);
}
inline void refreshSuperBlockBias(int sb, int n);
inline void refreshBlockBias(int b, int n);
struct TransformerCache {
  bool ready = false; int n = 0, nblocks = 0;
  // on a card short of room the biases are not kept for all blocks: the LayerNorm'd pair is, in f16, and
  // each super block's biases are made from it as the step reaches it (refreshSuperBlockBias)
  half* pn16 = nullptr; int perSuper = 0, heads = 0, Cz = 0;
  int kept = 0;                        // super blocks [0, kept) keep their own biases; the rest share one set, refreshed
  bool oneBlock = false;               // ...or, at the card's limit, one block's biases, refreshed block by block
  std::vector<float*> pairLogits;      // [h][i][j] per block
  std::vector<half*> biasHalf;         // the same, f16, log2(e)-scaled, rows padded: the flash kernel's
  std::vector<uint8_t*> bias8;         // (#790) 8-bit code-1 row-max-relative bias, 16B-interleaved for SW64 tok90
  int stride = 0, stride8 = 0;
  std::string wNorm, wRaw;             // synthetic weight names
  float *bNorm, *bRaw;                 // the matching biases (zero where none)
};
inline LF_TLS TransformerCache TCACHE;

struct Bias8Pack24 {
  const half* in[24];
  uint8_t* out[24];
};
__device__ __forceinline__ uint16_t encodeBiasE4M3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
#else
  (void)a; (void)b; return 0u;
#endif
}
// Row-shifted OCP E4M3 8-bit pair bias for single-instruction F2FP.F16.E4M3.UNPACK_B decode in tok90.
// Softmax-invariant row center c = mx - shift (default shift = 2.0: peak exact at +2.0, active [mx-4, mx] in [-2, +2],
// tail saturates cleanly to -448.0 = 0xFE via satfinite, never emitting 0x7F/0xFF NaN).
__global__ void __launch_bounds__(128, 4)
encodeBiasCode1K(Bias8Pack24 bp, int n, int stride, int stride8, unsigned* ovf, float shift) {
  const int b = (int)blockIdx.y;
  const int row = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  if (row >= 16 * n) return;
  const int lane = (int)(threadIdx.x & 31);
  const half* src = bp.in[b] + (size_t)row * stride;
  uint8_t* dst = bp.out[b] + (size_t)row * stride8;
  uint4 lo[3], hi[3];
  float mx = -INFINITY;
  bool bad = false;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int j0 = (k * 32 + lane) * 16;
    if (j0 < stride8) {
      lo[k] = (j0 + 8 <= stride) ? *reinterpret_cast<const uint4*>(src + j0) : make_uint4(0u, 0u, 0u, 0u);
      hi[k] = (j0 + 16 <= stride) ? *reinterpret_cast<const uint4*>(src + j0 + 8) : make_uint4(0u, 0u, 0u, 0u);
      const half* h0 = reinterpret_cast<const half*>(&lo[k]);
      const half* h1 = reinterpret_cast<const half*>(&hi[k]);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (j0 + m < n) {
          const float v = __half2float(h0[m]);
          if (!(v <= 65504.f)) bad = true;
          else if (v > mx) mx = v;
        }
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (j0 + 8 + m < n) {
          const float v = __half2float(h1[m]);
          if (!(v <= 65504.f)) bad = true;
          else if (v > mx) mx = v;
        }
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
    if (o > mx) mx = o;
  }
  if (__any_sync(0xFFFFFFFFu, bad) || !(mx > -INFINITY)) {
    if (ovf && lane == 0) atomicExch(ovf, 1u);
  }
  const float c = isfinite(mx - shift) ? (mx - shift) : mx;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int j0 = (k * 32 + lane) * 16;
    if (j0 < stride8) {
      const half* h0 = reinterpret_cast<const half*>(&lo[k]);
      const half* h1 = reinterpret_cast<const half*>(&hi[k]);
      float v[16];
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float x = (j0 + m < n) ? (__half2float(h0[m]) - c) : -448.f;
        v[m] = isfinite(x) ? x : -448.f;
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float x = (j0 + 8 + m < n) ? (__half2float(h1[m]) - c) : -448.f;
        v[8 + m] = isfinite(x) ? x : -448.f;
      }
      const uint32_t w0 = (uint32_t)encodeBiasE4M3x2(v[0], v[1]) | ((uint32_t)encodeBiasE4M3x2(v[8],  v[9])  << 16);
      const uint32_t w1 = (uint32_t)encodeBiasE4M3x2(v[2], v[3]) | ((uint32_t)encodeBiasE4M3x2(v[10], v[11]) << 16);
      const uint32_t w2 = (uint32_t)encodeBiasE4M3x2(v[4], v[5]) | ((uint32_t)encodeBiasE4M3x2(v[12], v[13]) << 16);
      const uint32_t w3 = (uint32_t)encodeBiasE4M3x2(v[6], v[7]) | ((uint32_t)encodeBiasE4M3x2(v[14], v[15]) << 16);
      *reinterpret_cast<uint4*>(dst + j0) = make_uint4(w0, w1, w2, w3);
    }
  }
}
// What of the packed 8-bit bias plane's admission (encodeAllBias8) is known before a fold's buffers exist: mode, card, shape
inline bool diffusionBias8Static(int n) {
  static const bool tokB8On = !(getenv("AF3_TOK_B8") && !atoi(getenv("AF3_TOK_B8")));
  return tokB8On && DIFF_HALF && hopperKernels() && lfmath::allowApprox2() &&
         (fp8TriHopper() ? tk90::tokB8Takes(n, 16) : tk90::tok16B8Takes(n, 16));
}
// The row pitch, in halves, of the f16 pair-bias planes the token attention reads ([heads][n][pitch], one plane a block).
// To 288 tokens: rows padded to 32 halves (AF3_DBIAS_SHORT, as before).
// (fable #930) 289..1,408 tokens on Hopper, 16 heads of 48 channels (AF3, OpenBind-0: the shape whose readers were read and
// timed; any other shape keeps 8), where the token kernels read this plane: rows padded to 64 halves = 128 B (they were padded
// to 8 halves = 16 B). The kernels read it in boxes of 64 rows x 64 halves, one 128-B row of the box a plane row;
// at a pitch of 1,200 B (600 tokens) or 2,000 B (1,000) seven of eight such rows start inside a 128-B line and straddle two,
// at a multiple of 128 B none does. The plane is read once a block, 4,800 times a fold.
// The padding columns are written +0 by every producer (pairBiasAll6K, pairmega90, pairBiasSuperK, flatToBias*) and every
// reader masks keys >= n (chatgpt read all 22 token kernels and the D48 flash route), so no term of any sum changes: the
// same bytes (six modes, Bench7 and off-grid lengths). H100 SXM (gemini), --approx=2 --no-fp8, diffusion of R0 S5 200 steps,
// 64 against an explicit 8 in one binary, Latin square, n = 12: 600 -3.2 ms, 1,000 -3.1, 1,200 -3.7, 1,400 -8.8 (10..12 of 12
// lower), 400 and 800 level, 601 (odd, 608 -> 640) and 640 (unchanged) both level. GH200: 600 -0.6 %, 1,000 -0.4..-0.5 %.
// NOT where the readers take the packed 8-bit plane (diffusionBias8Static: --approx=2 8-bit at 385..400 and, on a card of
// 128+ SMs, from 577 tokens): that plane's pitch is a multiple of 64 B already, and the f16 plane is read there only by the encoder. 8-bit
// timings with the wider f16 plane were mixed (SXM 1,000 -4 ms, the other five lengths level), unexplained, so not taken.
// Not above 1,408: untimed, and from 1,425 the wider planes cross the scratch pool's 64 MiB slot threshold (chatgpt).
// The memory planner asks diffusionBiasBytes(), which uses this same pitch (the streamed and the mega producer's planes; a
// caller-given whole-pair bias sets its own pitch further down, unchanged). 16-bit at the seven benchmark sizes: +4.7 / 14.1 /
// 17.6 / 18.8 / 17.6 / 14.1 / 8.2 MiB over the 24 planes. AF3_DBIAS_LONG = 8 | 16 | 32 | 64 sets the alignment for every
// mode at 289..1,408 (8 = the old pitch).
inline int diffusionBiasStride(int n, int heads, int C) {
  static const int dbShort = getenv("AF3_DBIAS_SHORT") ? atoi(getenv("AF3_DBIAS_SHORT")) : 32;
  static const int dbLong = getenv("AF3_DBIAS_LONG") ? atoi(getenv("AF3_DBIAS_LONG")) : 0;      // 0: the rule
  static const bool hop = hopperKernels();
  const auto ok = [](int a) { return a == 16 || a == 32 || a == 64; };
  int a = 8;
  if (n <= 288) a = ok(dbShort) ? dbShort : 8;
  else if (hop && n <= 1408 && heads == 16 && C == 768) a = dbLong == 0 ? (diffusionBias8Static(n) ? 8 : 64) : ok(dbLong) ? dbLong : 8;
  return (n + a - 1) / a * a;
}
inline void encodeAllBias8(TransformerCache& tc, int n, const char* prefix = "dt.b8.") {
  tc.bias8.clear(); tc.stride8 = 0;
  const size_t prefLen = strlen(prefix);
  size_t held8 = 0;
  for (auto& [k, v] : SCRATCH) if (!k.compare(0, prefLen, prefix)) held8 += v.second;
  const bool eligible = diffusionBias8Static(n)
                        && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD
                        && sh::DLO < 0 && tc.nblocks == 24 && tc.heads == 16 && !tc.oneBlock && tc.pn16 == nullptr
                        && (int)tc.biasHalf.size() == 24 && tc.biasHalf[0] != nullptr
                        && (tc.stride & 7) == 0;
  const int stride8 = (tc.stride + 63) & ~63;
  if (!eligible || stride8 > 1536) {
    if (held8 > 0) releaseScratch({ prefix });
    return;
  }
  const size_t need8 = (size_t)24 * 16 * n * stride8;
  const size_t delta8 = need8 > held8 ? need8 - held8 : 0;
  // Reserve diffusionStep working headroom (~1.47 GB at 1,400) so the optional byte plane never triggers an OOM on tight cards.
  const size_t stepHeadroom = (size_t)n * 1024u * 1024u;
  if (!lever("diff.bias8", delta8 + stepHeadroom)) {
    if (held8 > 0) releaseScratch({ prefix });
    return;
  }
  tc.bias8.assign(24, nullptr);
  Bias8Pack24 bp{};
  for (int b = 0; b < 24; ++b) {
    tc.bias8[b] = scratch<uint8_t>(std::string(prefix) + std::to_string(b), (size_t)16 * n * stride8);
    bp.in[b] = tc.biasHalf[b];
    bp.out[b] = tc.bias8[b];
  }
  tc.stride8 = stride8;
  fl90::PV_HACC_USED = true;
  const int rowsTotal = 16 * n;
  static const float e4Shift = getenv("AF3_TOK_B8_E4_SHIFT") ? (float)atof(getenv("AF3_TOK_B8_E4_SHIFT")) : 2.0f;
  encodeBiasCode1K<<<dim3((unsigned)((rowsTotal + 3) / 4), 24u), 128, 0, STREAM>>>(bp, n, tc.stride, stride8, fl90::pvOvfPtr(), e4Shift);
}

inline void prepareTransformer(const float* pairCond, int n, bool* megaBiasSetup = nullptr) {
  const std::string T = "diffusion.transformer";
  int C = (int)M.meta(T + ".channels"), Cc = (int)M.meta(T + ".condChannels"), Cz = (int)M.meta(T + ".pairChannels");
  int heads = (int)M.meta(T + ".heads"), perSuper = (int)M.meta(T + ".blocksPerSuperBlock");
  // a per-block pair LayerNorm (OpenDDE, protenix2) arrives folded into AF3's layout - its scales
  // inside the per-block projections, the shared scale all ones - so it needs nothing here

  TransformerCache& tc = TCACHE;
  size_t pairs = (size_t)n * n;
  std::vector<std::string> names;
  for (int sb = 0; hasW(T + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection"); ++sb)
    for (int k = 0; k < perSuper; ++k) names.push_back(T + ".superBlocks." + std::to_string(sb) + ".blocks." + std::to_string(k));
  tc.nblocks = (int)names.size();
  if (tc.wNorm.empty() || (!DIFF_HALF && !WF.count(tc.wNorm)) || (DIFF_HALF && !WH.count(tc.wNorm) && !WF.count(tc.wNorm))) {
    static LF_TLS bool hooked = false;
    if (!hooked) { FORGET_HOOKS.push_back([] { TCACHE.wNorm.clear(); TCACHE.wRaw.clear(); }); hooked = true; }
    // the folded weights, once per process, built on the device from its copy of the weights (on
    // the host this was 250 ms of every first fold): rows are the conditioning's Cc channels, then
    // the biases (the GEMM's input carries a column of ones - the add after it was 60 us a step at
    // 261 tokens), then zero rows up to a multiple of 8 so the f16 GEMM's leading dimension stays
    // aligned (K = 385 put cuBLAS on a slow kernel and the whole step got slower)
    int Ca = (Cc + 1 + 7) / 8 * 8;
    size_t ldn = (size_t)tc.nblocks * 4 * C, ldr = (size_t)tc.nblocks * 2 * C;
    float* wn = poolAlloc((size_t)Ca * ldn); float* wr = poolAlloc((size_t)Ca * ldr);
    CONCAT_POOL.insert(wn); CONCAT_POOL.insert(wr);
    CK(cudaMemsetAsync(wn, 0, (size_t)Ca * ldn * 4, STREAM)); CK(cudaMemsetAsync(wr, 0, (size_t)Ca * ldr * 4, STREAM));
    for (int b = 0; b < tc.nblocks; ++b) {
      const std::string& B = names[b];
      for (int slot = 0; slot < 2; ++slot) {
        std::string pre = B + (slot ? ".ffw" : ".");
        // [scale | shift] for this block's (slot 0) attention or (slot 1) transition LN, the LN
        // scale folded in; the scale's bias in the bias row
        // (chai's adaLN: the conditioning not normalised - a scale of ones folded - and the scale's +1 as its bias)
        packMark();
        foldCondK<<<blocks((size_t)Cc * C), 256, 0, STREAM>>>(wn + (size_t)b * 4 * C + slot * 2 * C, ldn,
          ADA_RAW ? ones(Cc) : W(pre + "SingleCondLayerNormScale"), W(pre + "SingleCondScaleWeights"), W(pre + "SingleCondBias"),
          Cc, C);
        CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C, ADA_RAW ? ones(C) : W(pre + "SingleCondScaleBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // ...and the shift's bias beside it, where a model has one (helico: its norm_s bias's shift half, a constant)
        if (hasW(pre + "SingleCondShift"))
          CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C + C, W(pre + "SingleCondShift"),
                             C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // the zero-init gate: raw weights and its bias
        CK(cudaMemcpy2DAsync(wr + (size_t)b * 2 * C + slot * C, ldr * 4, W(pre + "AdaptiveZeroCondWeights"), C * 4,
                             C * 4, Cc, cudaMemcpyDeviceToDevice, STREAM));
        CK(cudaMemcpyAsync(wr + (size_t)Cc * ldr + (size_t)b * 2 * C + slot * C, W(pre + "AdaptiveZeroCondBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    tc.wNorm = T + ".condNorm~"; tc.wRaw = T + ".condRaw~";
    deviceWeight(tc.wNorm, wn, (size_t)Ca * ldn); deviceWeight(tc.wRaw, wr, (size_t)Ca * ldr);
    if (DIFF_HALF) {
      Wh(tc.wNorm); Wh(tc.wRaw);
      CONCAT_POOL.erase(wn); CONCAT_POOL.erase(wr);
      CK(cudaFreeAsync(wn, STREAM)); CK(cudaFreeAsync(wr, STREAM));
      WF.erase(tc.wNorm); WF.erase(tc.wRaw);
    }
  }
  // the pair logits of every block, from the (fold-constant) pair conditioning
  tc.stride = diffusionBiasStride(n, heads, C);
  tc.pn16 = nullptr; tc.kept = 0; tc.oneBlock = false;      // (an earlier fold's, in a resident process)
  tc.bias8.clear(); tc.stride8 = 0;
  // (recomputing costs a step time - 2.3 s of a 2096-token fold - so only where every block's biases would
  // not fit with room to spare)
  // a streamed preparation hands the LayerNorm'd pair in f16 (pairCond null): the biases are made from it,
  // every block's now where they fit with room to spare, else a super block at a time in the step
  const bool given = pairCond == nullptr;
  if (megaBiasSetup) {
    *megaBiasSetup = false;
    const int nSB = (tc.nblocks + perSuper - 1) / perSuper;
    if (DIFF_HALF && tc.nblocks == 24 && perSuper == 4 && heads == 16 && Cz == 128 &&
        tc.stride % 8 == 0 && sh::DLO < 0 && nSB == 6) {
      size_t held = 0;
      for (auto& [k, v] : SCRATCH) if (!k.compare(0, 5, "dt.bh")) held += v.second;
      const size_t need = (size_t)tc.nblocks * heads * n * tc.stride * 2;
      if (lever("diff.biasesHeld", need > held ? need - held : 0)) {
        tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
        tc.pairLogits.assign(tc.nblocks, nullptr);
        tc.biasHalf.assign(tc.nblocks, nullptr);
        for (int b = 0; b < tc.nblocks; ++b)
          tc.biasHalf[b] = scratch<half>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
        tc.n = n; tc.ready = true; tc.kept = 6;
        *megaBiasSetup = true;
      }
    }
    return;
  }
  if (given && !(DIFF_HALF && PN16_GIVEN)) { fprintf(stderr, "a streamed preparation needs the f16 path\n"); lfExit(1); }
  if (DIFF_HALF && (given || shortPair(pairs, Cz))) {
    // as many super blocks' biases kept as the card has room for (what an earlier fold's bias and f16-pair buffers
    // hold counted), the rest made in the step - all or nothing it was: at 4,000 tokens the 12.3 GB of every
    // block's biases did not fit, so all six super blocks were remade at every step (diffusion 4.2 s at 3,000
    // tokens, 75.6 s at 4,000)
    const int nSB = (tc.nblocks + perSuper - 1) / perSuper;
    const int heldRows = sh::DLO >= 0 ? sh::DROWS : n;
    const size_t sbBytes = (size_t)perSuper * heads * heldRows * tc.stride * 2, pnBytes = given ? 0 : pairs * Cz * 2;
    size_t held = 0;
    // (what is held counts toward what is needed only for what the need includes: a streamed preparation's pn16 is
    // handed in, not part of the need, and counting it admitted 12.2 GB of biases that did not fit at 6,916 tokens)
    for (auto& [k, v] : SCRATCH) if (!k.compare(0, 5, "dt.bh") || (!given && k == "dt.pn16")) held += v.second;
    auto fits = [&](size_t need) { return lever("diff.biasesHeld", need > held ? need - held : 0); };
    int kept = fits((size_t)tc.nblocks * heads * heldRows * tc.stride * 2) ? nSB : 0;
    if (kept < nSB) while (kept + 1 < nSB && fits((size_t)(kept + 2) * sbBytes + pnBytes)) ++kept;   // kept + the shared set
    bool lazy = kept < nSB;
    // at the card's limit even one super block's set does not fit beside the f16 pair: one block's set, made as the step
    // reaches each block - the f16 pair read four times a super block where it was read once, so only there (AF3's
    // fused shape: 128 channels, 4 blocks of 16 heads)
    tc.oneBlock = lazy && kept == 0 && Cz == 128 && perSuper * heads == 64 && tc.stride % 8 == 0 && !fits(sbBytes + pnBytes);
    if (given || lazy) {
      // the LayerNorm'd pair kept in f16 (half the f32 pair it is made from); with `lazy`, biases for one
      // super block at a time, made as the step reaches it - 24 blocks' biases held were 768 bytes a pair,
      // 3.4 GB at 2096 tokens, the diffusion's largest tensor
      tc.pn16 = given ? PN16_GIVEN : scratch<half>("dt.pn16", pairs * Cz);
      if (!given) {
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / Cz));
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(pairCond + r0 * Cz, tc.pn16 + r0 * Cz, r, Cz,
                                                                          W(T + ".pairInputLayerNormScale"));
        }
      }
      tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
      tc.pairLogits.assign(tc.nblocks, nullptr);
      tc.biasHalf.assign(tc.nblocks, nullptr);
      const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;            // (a sharded pair: this rank's query rows)
      for (int b = 0; b < tc.nblocks; ++b)
        tc.biasHalf[b] = scratch<half>(b / perSuper < kept ? "dt.bh" + std::to_string(b) : "dt.bhL" + std::to_string(tc.oneBlock ? 0 : b % perSuper),
                                       (size_t)heads * std::max(rowsB, 1) * tc.stride);
      tc.n = n; tc.ready = true; tc.kept = kept;
      static const bool pairBiasAll6 = !(getenv("AF3_PAIR_BIAS_ALL6") && !atoi(getenv("AF3_PAIR_BIAS_ALL6")));
      if (pairBiasAll6 && kept == 6 && tc.nblocks == 24 && perSuper == 4 && heads == 16 && Cz == 128 &&
          tc.stride % 8 == 0 && rowsB > 0 && hopperKernels()) {
        PairBiasW6 pw{}; PairBiasOut24 po{};
        for (int sb = 0; sb < 6; ++sb) pw.w[sb] = Wh(T + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection");
        for (int b = 0; b < 24; ++b) po.p[b] = tc.biasHalf[b];
        constexpr int smemAll6 = (6 * 128 * 72 + 4 * 64 * 136 + 4 * 64 * 72) * 2;
        static LF_TLS bool all6Attr = false;
        if (!all6Attr) { smemAttr(pairBiasAll6K, smemAll6); all6Attr = true; }
        static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const int nJ = (tc.stride + 63) / 64, total = nJ * rowsB;
        const unsigned grid = (unsigned)std::min(sms, (total + 3) / 4);
        pairBiasAll6K<<<grid, 512, smemAll6, STREAM>>>(tc.pn16, pw, po, heads, n, tc.stride, rowsB);
        for (int b = 0; b < 24; ++b) addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
      } else {
        for (int sb = 0; sb < kept; ++sb) refreshSuperBlockBias(sb, n);    // the kept super blocks' biases now
      }
      if (!lazy) {
        static const bool streamAll = getenv("AF3_PREP_STREAM_ALL") ? atoi(getenv("AF3_PREP_STREAM_ALL")) != 0 : (HOST_GAP & 1) != 0;
        if (streamAll && mg::WORLD == 1 && sh::DLO < 0) releaseScratchStream({ "dt.pn16" });
        else releaseScratch({ "dt.pn16" });
        tc.pn16 = nullptr;
        if (rowsB == n && sh::DLO < 0) encodeAllBias8(tc, n);
      }  // every one kept: the f16 pair given back
      return;
    }
  }
  if (given) { fprintf(stderr, "a streamed preparation reached the whole-pair path\n"); lfExit(1); }
  float* pn = scratch<float>("dt.pn", pairs * Cz);
  layerNormSlow(pairCond, pn, pairs, Cz, W(T + ".pairInputLayerNormScale"), nullptr);
  float* flat = scratch<float>("dt.flat", pairs * perSuper * heads);
  // per block: the f32 [h][i][j] logits for the precise path, or (f16 path) only the flash
  // kernel's form - f16, scaled by log2(e), rows padded to 8 - which is half the bytes and all the
  // f16 path reads (the f32 set was 6.7 GB at 2088 tokens)
  tc.stride = n <= 192 ? (n + 31) / 32 * 32 : (n + 7) / 8 * 8;
  tc.pairLogits.assign(tc.nblocks, nullptr);
  tc.biasHalf.assign(tc.nblocks, nullptr);
  for (int b = 0; b < tc.nblocks; ++b) {
    if (b % perSuper == 0)
      linear<float, float>(pn, flat, pairs, Cz, perSuper * heads,
                           T + ".superBlocks." + std::to_string(b / perSuper) + ".pairLogitsProjection");
    if (DIFF_HALF) {
      tc.biasHalf[b] = scratch<half>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
      if (perSuper <= 8) {
        if ((b + 1) % perSuper == 0 || b + 1 == tc.nblocks) {
          int sb = b / perSuper;
          SuperBias sp{};
          for (int k = 0; k < perSuper; ++k) sp.p[k] = sb * perSuper + k < tc.nblocks ? tc.biasHalf[sb * perSuper + k] : nullptr;
          const int smem = 32 * (perSuper * heads + 1) * 4;
          static LF_TLS int granted = 0;
          if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
          flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)n), 256, smem, STREAM>>>(flat, sp, perSuper, heads, n, tc.stride, 0);
          for (int k = 0; k < perSuper; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
        }
      } else {
        flatToBiasHalfK<<<blocks((size_t)heads * n * tc.stride), 256, 0, STREAM>>>(flat, tc.biasHalf[b], b % perSuper,
                                                                                perSuper, heads, n, tc.stride);
        addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
      }
    } else {
      tc.pairLogits[b] = scratch<float>("dt.pl" + std::to_string(b), (size_t)heads * pairs);
      atomLogitsLayoutK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(flat, tc.pairLogits[b], b % perSuper, perSuper, 1, heads, n, n);
      if (DIFF_EXTRA_BIAS) addExtraBiasK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(tc.pairLogits[b], DIFF_EXTRA_BIAS, pairs, heads);
    }
  }
  tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
  tc.n = n; tc.ready = true;
  if (DIFF_HALF && sh::DLO < 0) encodeAllBias8(tc, n);
}

// q and k LayerNormed over each token's whole heads x dimension row, two-pass, scale and offset
// (rf3's kq_norm: after the projection and its bias, before the key_dim scaling); a block per row.
// At Wd 768 in f16 (NW 6), 96 threads (3 warps) read/write 8 halves (uint4, 16 bytes) a lane with float4 __ldg
// scale/offset/qBias, halving the shared-memory reduction from 6 warps to 3 (rosettafold3 diffusion 470.5 -> 457.2 ms on 5CAJ)
template <class T, int NW = 0>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<T, half>) ? 96 : (NW ? NW * 32 : 1024), NW == 6 ? 8 : 1)
kqNormVecK(T* __restrict__ qkvg, const float* __restrict__ qBias, const float* __restrict__ qs,
           const float* __restrict__ qo, const float* __restrict__ ks, const float* __restrict__ ko, int Wd) {
  if constexpr (NW == 6 && std::is_same_v<T, half>) {
    __shared__ float2 red3[3];
    int side = blockIdx.y, tx = threadIdx.x, c = tx * 8;
    half* row = qkvg + ((size_t)blockIdx.x * 4 + side) * 768;
    const float* sc = side ? ks : qs;
    const float* of = side ? ko : qo;
    uint4 x8 = *reinterpret_cast<const uint4*>(row + c);
    float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c)), s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c)), o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    const half2* xh = reinterpret_cast<const half2*>(&x8);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
    if (!side && qBias) {
      float4 qb0 = __ldg(reinterpret_cast<const float4*>(qBias + c)), qb1 = __ldg(reinterpret_cast<const float4*>(qBias + c + 4));
      x0 = __half22float2(__floats2half2_rn(x0.x + qb0.x, x0.y + qb0.y));
      x1 = __half22float2(__floats2half2_rn(x1.x + qb0.z, x1.y + qb0.w));
      x2 = __half22float2(__floats2half2_rn(x2.x + qb1.x, x2.y + qb1.y));
      x3 = __half22float2(__floats2half2_rn(x3.x + qb1.z, x3.y + qb1.w));
    }
    float s = (x0.x + x0.y + x1.x + x1.y) + (x2.x + x2.y + x3.x + x3.y);
    float ss = (x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y) +
               (x2.x * x2.x + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((tx & 31) == 0) red3[tx >> 5] = make_float2(s, ss);
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invW = 1.f / 768.f, m = (r0.x + r1.x + r2.x) * invW;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invW - m * m, 0.f) + 1e-5f);
    uint4 o8; half2* oh = reinterpret_cast<half2*>(&o8);
    oh[0] = __floats2half2_rn((x0.x - m) * inv * s0.x + o0.x, (x0.y - m) * inv * s0.y + o0.y);
    oh[1] = __floats2half2_rn((x1.x - m) * inv * s0.z + o0.z, (x1.y - m) * inv * s0.w + o0.w);
    oh[2] = __floats2half2_rn((x2.x - m) * inv * s1.x + o1.x, (x2.y - m) * inv * s1.y + o1.y);
    oh[3] = __floats2half2_rn((x3.x - m) * inv * s1.z + o1.z, (x3.y - m) * inv * s1.w + o1.w);
    *reinterpret_cast<uint4*>(row + c) = o8;
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  int side = blockIdx.y, tx = threadIdx.x, c = tx * 4, nw = NW ? NW : (int)(blockDim.x >> 5), WW = NW ? NW * 128 : Wd;
  T* row = qkvg + ((size_t)blockIdx.x * 4 + side) * WW;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  float4 x = load4(row + c), s4 = *(const float4*)(sc + c), o4 = *(const float4*)(of + c);
  if (!side && qBias) {
    float4 qb = *(const float4*)(qBias + c);
    x.x = toF(fromF<T>(x.x + qb.x)); x.y = toF(fromF<T>(x.y + qb.y));
    x.z = toF(fromF<T>(x.z + qb.z)); x.w = toF(fromF<T>(x.w + qb.w));
  }
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((tx & 31) == 0) red[tx >> 5] = make_float2(s, ss);
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invW = 1.f / WW, m = ts * invW;
  float inv = rsqrtf(fmaxf(tss * invW - m * m, 0.f) + 1e-5f);
  store4(row + c, (x.x - m) * inv * s4.x + o4.x, (x.y - m) * inv * s4.y + o4.y,
         (x.z - m) * inv * s4.z + o4.z, (x.w - m) * inv * s4.w + o4.w);
}
template <class T>
__global__ void __launch_bounds__(256) kqNormK(T* qkvg, const float* qBias, const float* qs, const float* qo,
                                               const float* ks, const float* ko, int Wd) {
  __shared__ float redM[8], redV[8];
  int side = blockIdx.y, tx = threadIdx.x;
  T* x = qkvg + ((size_t)blockIdx.x * 4 + side) * Wd;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  const float* qb = side ? nullptr : qBias;
  auto blockSum = [&](float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if ((tx & 31) == 0) red[tx >> 5] = v;
    __syncthreads();
    float t = 0; for (int w = 0; w < 8; ++w) t += red[w];
    return t;
  };
  float s = 0;
  for (int c = tx; c < Wd; c += 256) {
    float v = toF(x[c]);
    if (qb) { v = toF(fromF<T>(v + qb[c])); x[c] = fromF<T>(v); }
    s += v;
  }
  float mean = blockSum(s, redM) / Wd, q = 0;
  for (int c = tx; c < Wd; c += 256) { float d = toF(x[c]) - mean; q += d * d; }
  float inv = rsqrtf(blockSum(q, redV) / Wd + 1e-5f);
  for (int c = tx; c < Wd; c += 256) x[c] = fromF<T>((toF(x[c]) - mean) * inv * sc[c] + of[c]);
}
// super block sb's biases from the f16 LayerNorm'd pair, into the buffers its blocks share with every other
// super block's (see TransformerCache::pn16): row chunks of the projection, laid out as the flash kernel reads
inline void refreshSuperBlockBias(int sb, int n) {
  TransformerCache& tc = TCACHE;
  int ps = tc.perSuper, heads = tc.heads, Cz = tc.Cz;
  int ri = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(Cz, ps * heads))));
  std::string w = "diffusion.transformer.superBlocks." + std::to_string(sb) + ".pairLogitsProjection";
  SuperBias sp{};
  if (ps > 8) { fprintf(stderr, "a super block of %d blocks (8 at most)\n", ps); lfExit(1); }
  for (int b = sb * ps; b < (sb + 1) * ps; ++b) sp.p[b % ps] = b < tc.nblocks ? tc.biasHalf[b] : nullptr;
  // (several GPUs on a sharded pair: this rank's query rows, pn16 holding them from 0, each plane rowsB high)
  const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  if (Cz == 128 && ps * heads == 64 && tc.stride % 8 == 0) {   // (AF3's: 128 channels, 4 blocks of 16 heads)
    constexpr int smem = (64 * (128 + 8) + 128 * (64 + 8)) * 2;
    if (rowsB) pairBiasSuperK<128, 64><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                 tc.pn16, Wh(w), sp, heads, n, tc.stride, 0, rowsB);
    for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
    return;
  }
  float* flatc = scratch<float>("dt.flat", (size_t)ri * n * ps * heads);
  for (int i0 = 0; i0 < rowsB; i0 += ri) {
    int r = std::min(ri, rowsB - i0); size_t rows = (size_t)r * n;
    linear<half, float>(tc.pn16 + (size_t)i0 * n * Cz, flatc, rows, Cz, ps * heads, w);
    // (a last super block short of ps blocks: its missing blocks' heads are computed and not stored)
    const int smem = 32 * (ps * heads + 1) * 4;
    static LF_TLS int granted = 0;
    if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
    flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)r), 256, smem, STREAM>>>(flatc, sp, ps, heads, n, tc.stride, i0,
                                                                                               rowsB);
  }
  for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
}
// block b's biases alone (TransformerCache::oneBlock): its 16 heads' columns of the super block's projection
inline void refreshBlockBias(int b, int n) {
  TransformerCache& tc = TCACHE;
  const int ps = tc.perSuper, heads = tc.heads, rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  const std::string w = "diffusion.transformer.superBlocks." + std::to_string(b / ps) + ".pairLogitsProjection";
  SuperBias sp{}; sp.p[0] = tc.biasHalf[b];
  constexpr int smem = (64 * (128 + 8) + 128 * (16 + 8)) * 2;
  if (rowsB) pairBiasSuperK<128, 16><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
               tc.pn16, Wh(w) + (size_t)(b % ps) * heads, sp, heads, n, tc.stride, 0, rowsB, ps * heads);
  addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
}
// several GPUs, the tokens split (one sample): this rank's rows [lo, hi) of k and v (qkvg's columns [Wd, 3Wd)) written into
// every other rank's inbox - PUSHED, as every exchange here (a read of another GPU's memory through a PCIe host bridge ran
// at a thirtieth of a write: sharded.cuh's triangle)
struct PushRows { void* p[mg::MAX_RANKS]; int world, rank, lo, hi; };
inline PushRows pushRows(const mg::Shared& s, int n) {
  PushRows pr{}; pr.world = mg::WORLD; pr.rank = mg::RANK;
  for (int r = 0; r < mg::WORLD; ++r) pr.p[r] = s.peer[r];
  sh::rowsOf(n, mg::RANK, pr.lo, pr.hi); pr.hi = std::min(pr.hi, n);
  return pr;
}
__global__ void pushKvK(PushRows pr, const half* __restrict__ qkvg, int Wd) {
  const int per = 2 * Wd / 8, rows = pr.hi - pr.lo;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (rows <= 0 || t >= (size_t)rows * per * (pr.world - 1)) return;
  const int v = (int)(t % per), row = pr.lo + (int)(t / per % rows), k = 1 + (int)(t / per / rows);
  *(uint4*)((half*)pr.p[(pr.rank + k) % pr.world] + (size_t)row * 2 * Wd + (size_t)v * 8) =
    *(const uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8);
}
// the other ranks' k and v from this rank's inbox ([n][2 Wd]) into its qkvg (columns [Wd, 3Wd)), every row but its own
__global__ void inboxKvK(const half* __restrict__ inbox, half* __restrict__ qkvg, int n, int Wd, int lo, int hi) {
  const int per = 2 * Wd / 8;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)(t / per), v = (int)(t % per);
  if (row >= lo && row < hi) return;
  *(uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8) = *(const uint4*)(inbox + (size_t)row * 2 * Wd + (size_t)v * 8);
}
// ...and this rank's rows of a row-major f32 tensor (`width` floats a row) into every other rank's
__global__ void pushRowsF32K(PushRows pr, const float* __restrict__ x, size_t width) {
  const size_t rowsF = (size_t)(pr.hi - pr.lo) * width;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pr.hi <= pr.lo || t >= rowsF * (pr.world - 1)) return;
  const size_t at = (size_t)pr.lo * width + t % rowsF;
  ((float*)pr.p[(pr.rank + 1 + (int)(t / rowsF)) % pr.world])[at] = x[at];
}
// ...and every other rank's rows of the transformer's output (f32 [n][C]), for the decoder
struct PeerAct { const float* p[mg::MAX_RANKS]; int lo[mg::MAX_RANKS]; int world, rank; };
__global__ void gatherActK(PeerAct pa, float* __restrict__ act, int n, int C) {
  const int per = C / 4;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)((t / per + pa.lo[pa.rank]) % n), v = (int)(t % per);     // (from this rank's own rows)
  int r = 0;
  while (r + 1 < pa.world && row >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  *(float4*)(act + (size_t)row * C + v * 4) = *(const float4*)(pa.p[r] + (size_t)row * C + v * 4);
}
// several GPUs on a sharded pair: the diffusion's tokens split over the ranks (diffusionTransformer, denoiseCore) - one
// sample, the f16 path, and not rf3's block wiring (its transition reads the block's input; the queries alone split there)
inline bool splitTokens() {
  return sh::DLO >= 0 && NS == 1 && DIFF_HALF && mg::WORLD > 1 && !M.flag("diffusion.transformer.noResidual");
}
// the split-token diffusion's shared buffers, made before the preparation sizes what it keeps by the room left (the
// per-block biases it holds took the last of a 10,127-token rank's 40 GB, and the buffers asked for in the first step
// found none)
inline void diffusionSharedBuffers(int n) {
  const std::string Tn = "diffusion.transformer";
  const int C = (int)M.meta(Tn + ".channels"), Wd = (int)M.meta(Tn + ".heads") * (int)M.meta(Tn + ".dimension");
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.qkvg" + std::to_string(k), (padRows16((size_t)n) + 128) * 4 * Wd * sizeof(half));
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(half));
  mg::shared("sh.dt.act", (size_t)n * C * 4);
  mg::shared("sh.dn.upd", (size_t)n * (int)M.meta("batch.dense") * 3 * 4);
}
// DT_PHASE 1: the conditioning's projections alone (gNorm, gRaw - what the step can make on a second stream beside the atom
// encoder, which reads neither); 2: everything after them; 0: both
inline LF_TLS int DT_PHASE = 0;
// DT_FORK: a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3) runs it on the second
// stream beside its attention
inline LF_TLS bool DT_FORK = false;
template <class T>
void diffusionTransformer(float* act, const float* cond, const float* mask, int n) {
  const std::string Tn = "diffusion.transformer";
  TransformerCache& tc = TCACHE;
  int C = (int)M.meta(Tn + ".channels"), Cc = (int)M.meta(Tn + ".condChannels");
  int heads = (int)M.meta(Tn + ".heads"), D = (int)M.meta(Tn + ".dimension"), Wd = heads * D;
  int perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock"), factor = (int)M.meta(Tn + ".transitionFactor");
  size_t pairs = (size_t)n * n;
  int ldn = tc.nblocks * 4 * C, ldr = tc.nblocks * 2 * C;
  size_t rows = (size_t)n * NS;                    // every sample's tokens; the conditioning is shared
  // every block's conditioning, two GEMMs over [x | 1] (the biases are the weights' last row)
  int Ca = (Cc + 1 + 7) / 8 * 8;
  // several GPUs on a sharded pair, one sample: the TOKENS split - each rank runs every per-token step (the adaptive
  // norms, the projections, the transitions, the conditioning's GEMMs) on its own rows [lo, lo + held) and its query
  // rows of the attention, gathering only every other rank's k and v a block; the output's rows gathered at the end.
  // (Before: only the attention's queries split, and the per-token GEMMs - as much time again - ran whole on every
  // rank: the transformer 1.6x faster on eight.) lo is a multiple of 16; the GEMMs take the padded share.
  const bool tok = std::is_same_v<T, half> && splitTokens();
  int tlo = 0, thi = n; if (tok) sh::rowsOf(n, mg::RANK, tlo, thi);
  const int held = tok ? sh::DROWS : n;              // this rank's real rows
  auto at = [&](auto* p, size_t ld) { return tok ? p + (size_t)tlo * ld : p; };
  bool preG = false;
  if constexpr (std::is_same_v<T, half>) preG = DT_PRE_ON && DT_PRE_GN && !tok;
  const int sN = std::max(n, DT_SCRATCH_N);
  const size_t sRows = (size_t)sN * NS;
  const size_t sProws = std::is_same_v<T, half> ? padRows16(sRows) : sRows;
  T* gNorm; T* gRaw;
  if constexpr (std::is_same_v<T, half>) { if (preG) { gNorm = DT_PRE_GN; gRaw = DT_PRE_GR; } }
  if (!preG) { gNorm = scratch<T>("dt.gNorm", (size_t)sN * ldn); gRaw = scratch<T>("dt.gRaw", (size_t)sN * ldr); }
  if (held && DT_PHASE != 2 && !preG) {
    T* cn = scratch<T>("dt.cn", (size_t)sN * Ca);
    T* condT = scratch<T>("dt.condT", (size_t)sN * Ca);
    layerNormPlainOnesK<T><<<(unsigned)((held + 7) / 8), 256, 0, STREAM>>>(at(cond, Cc), at(cn, Ca), at(condT, Ca), held, Cc, Ca);
    // (a Hopper card's FP8 forms: the step's two conditioning products - every block's adaptive-LayerNorm scale, shift and gates
    // from the tokens' conditioning, 384 -> 73,728 and 36,864 columns - as e4m3 GEMMs: both inputs converted by one kernel at x4,
    // the weights e4m3. cuBLASLt is 33.4 -> 24.1 and 16.7 -> 12.2 us a call at 256 tokens, 54.8 -> 39.3 and 29.2 -> 21.9 at 512.
    // Emulated at x2 and x8: 5CAJ 0.03 A from the fold beside it; x32 clips and loses 8 pLDDT)
    bool cond8 = false;
    if constexpr (std::is_same_v<T, half>) {
      // (OFF unless AF3_COND8=1: AlphaFold 3 itself is 0.03-0.04 A from its fold with it and its gate cases hold, but the
      // family's do not all - boltz2-5caj-template 0.285 -> 0.370 A, three 6mrr cases 0.05-0.12 A - for 1-2% of the diffusion)
      // (an RTX Blackwell card, AlphaFold 3 ITSELF: on - one product of the two, below. There the two products are 9% of the diffusion in f16 - 72 us each at
      // 384 tokens - and AlphaFold 3 does not move with them e4m3: 5CAJ with its alignment 0.034-0.043 A from the exact fold
      // over six seeds where it was 0.024-0.038, its kitchen-sink case pLDDT 80.9 / 81.2 / 77.4 over eight seeds (as shipped /
      // with them / exact). Protenix-2, Boltz-2 and Chai-1 move 0.1-0.7 A, and five other dialects' 6mrr cases cross their
      // tolerance, so only the model with no dialect flag but translateConformers - a bundle that gains one falls back to f16.)
      static int af3Own = -1;
      static const bool ownHook = (FORGET_HOOKS.push_back([] { af3Own = -1; }), true);
      (void)ownHook;
      if (af3Own < 0) {
        af3Own = 1;
        for (auto& kv : M.index)
          if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0 && kv.first != "trunk.dialect.translateConformers") { af3Own = 0; break; }
      }
      static const int c8env = getenv("AF3_COND8") ? atoi(getenv("AF3_COND8")) : -1;
      static const bool blackwell8 = fp8Tensor() && ccMajor() == 12;
      // (...and on a Hopper card, AlphaFold 3 itself, the same way - and, since the RTX PRO 6000 agent's retraction below, the
      // same HALF: the gates' product alone)
      const bool on = c8env >= 0 ? c8env != 0 && (fp8TriHopper() || blackwell8) : (blackwell8 || fp8TriHopper()) && af3Own == 1;
      // 🔴 ...and by default only the SECOND product (the gates' and biases', wRaw: bit 2), the scale-and-shift product (wNorm:
      // bit 1) staying f16. With wNorm e4m3, AlphaFold 3's kitchen-sink case kept its pLDDT and its CA trace and lost LIGAND
      // BOND GEOMETRY: mean deviation over eight seeds 0.0478 A in f16, 0.0532 with both products e4m3 (worse on 6 of 8),
      // 0.0539 with wNorm alone, 0.0476 with wRaw alone (the exact path: 0.0469). A pLDDT and a CA RMSD do not see it - bonds.py
      // does. AF3_COND8=1 is both products, as it was (and all a Hopper card is offered); =2 this form; =0 neither.
      const int part = c8env == 1 ? 3 : 2;
      if (on && !tok && held >= 64 && (Ca & 7) == 0) {
        const int Kp = (Ca + 31) / 32 * 32;
        static std::map<const half*, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
        static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
        (void)hook;
        auto pack = [&](const std::string& wn, int N) -> std::pair<uint8_t*, float>& {
          const half* w = Wh(wn);
          auto& w8 = packed8[w];
          if (!w8.first) {                                 // [N (n)][Ca (k)] e4m3 at a power of two
            const half* km = ptc::kMajor(w, Ca, N);
            const size_t e = (size_t)N * Ca, ep = (size_t)N * Kp;
            const float mx = tri90::absMaxH(km, e);
            w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = tri90_wpool8(ep);
            packMark();
            condW8K<<<blocks(ep), 256, 0, STREAM>>>(km, w8.first, w8.second, (size_t)N, Ca, Kp);
          }
          return w8;
        };
        auto& wn8 = pack(tc.wNorm, ldn); auto& wr8 = pack(tc.wRaw, ldr);
        const size_t ne = (size_t)held * Kp;
        uint8_t* c8 = scratch<uint8_t>("dt.cond8", 2 * ne);
        // (the operands' scale from their own range, measured at the model's first eager step with a factor of four to spare:
        // AlphaFold 3's conditioning fits x4, Boltz-2's does not - at a fixed x4 its 6mrr lost 3.7 pLDDT)
        static std::map<const half*, float> scales;
        static const bool hook2 = (FORGET_HOOKS.push_back([] { scales.clear(); }), true);
        (void)hook2;
        float& sc = scales[Wh(tc.wNorm)];
        if (sc == 0.f) {
          cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
          CK(cudaStreamIsCapturing(STREAM, &cap));
          if (cap == cudaStreamCaptureStatusNone) {
            const float mx = std::max(tri90::absMaxH(ADA_RAW ? condT : cn, (size_t)held * Ca), tri90::absMaxH(condT, (size_t)held * Ca));
            sc = mx > 0 ? exp2f(floorf(log2f(112.f / mx))) : 1.f;
          }
        }
        if (sc > 0.f) {
        condE8K<<<blocks(ne / 8), 256, 0, STREAM>>>(ADA_RAW ? condT : cn, condT, c8, c8 + ne, (size_t)held, Ca, Kp, sc);
        if (part & 1) fp8GemmTN(ldn, (int)held, Kp, 1.f / (sc * wn8.second), wn8.first, Kp, 0, c8, Kp, 0, gNorm, ldn, 0, 1, CUDA_R_16F);
        else linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);
        if (part & 2) fp8GemmTN(ldr, (int)held, Kp, 1.f / (sc * wr8.second), wr8.first, Kp, 0, c8 + ne, Kp, 0, gRaw, ldr, 0, 1, CUDA_R_16F);
        else linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
        }
        cond8 = sc > 0.f;
      }
    }
    static const bool timingNoCond = getenv("AF3_TIMING_NOCOND") && atoi(getenv("AF3_TIMING_NOCOND"));   // DEV ONLY: wrong output
    if (!cond8 && !timingNoCond) {
    linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);      // (chai: the raw conditioning)
    linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
    }
  }
  if (DT_PHASE == 1) return;
  // the key mask once per sample (the flash kernel reads it per row of its batch)
  const float* maskRows = mask;
  // (read only by the f16 flash path, and only when some token is masked: otherwise 5 copies a step never read)
  if (NS > 1 && !(std::is_same_v<T, half> && MASK_ALL_ONES)) {
    float* mr = scratch<float>("dt.maskRows", sRows);
    for (int k = 0; k < NS; ++k) CK(cudaMemcpyAsync(mr + (size_t)k * n, mask, n * 4, cudaMemcpyDeviceToDevice, STREAM));
    maskRows = mr;
  }
  size_t prows = std::is_same_v<T, half> ? padRows16(rows) : rows;   // the fast path's GEMM rows
  const size_t grows = tok ? (size_t)(thi - tlo) : prows;              // ...this rank's
  const int krows = tok ? held : (int)rows;                            // the row-wise kernels' rows
  T* x = scratch<T>("dt.x", sProws * C);
  // (split tokens: two shared qkvg buffers, block b's in b % 2 - a peer still reading block b's k and v when this rank
  // writes block b + 1's touches the other, and block b + 2's waits behind block b + 1's fence)
  mg::Shared* qS[2] = { nullptr, nullptr };
  if (tok) for (int k = 0; k < 2; ++k) qS[k] = &mg::shared("sh.dt.qkvg" + std::to_string(k), (prows + 128) * 4 * Wd * sizeof(T));
  // (and two inboxes, [n][2 Wd] k and v, that only the other ranks' pushes write and this rank's copy after the fence
  // reads: pushed straight into the peers' qkvg the k and v came out differently run to run - the fold 0.2-0.33 A apart)
  mg::Shared* kvS[2] = {};
  if (tok) for (int k = 0; k < 2; ++k) kvS[k] = &mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(T));
  T* qkvg = tok ? (T*)qS[0]->local : scratch<T>("dt.qkvg", (sProws + 128) * 4 * Wd);
  // (the precise path's alone: the f16 path's flash kernel holds no [heads, n, n] logits)
  float* logits = std::is_same_v<T, half> ? nullptr : scratch<float>("dt.logits", (size_t)heads * pairs);
  T* P = std::is_same_v<T, half> ? nullptr : scratch<T>("dt.P", (size_t)heads * pairs);
  // (several GPUs on a sharded pair: o shared, each rank's query rows all-gathered - sized for ten samples, the batch's most)
  const bool shardedQ = sh::DLO >= 0;
  if (shardedQ && (NS > 10 || !std::is_same_v<T, half>)) { fprintf(stderr, "a sharded pair's token attention: the f16 path, ten samples at most\n"); lfExit(1); }
  mg::Shared* oS = shardedQ && !tok ? &mg::shared("sh.dt.o", (std::is_same_v<T, half> ? padRows16((size_t)n * 10) : (size_t)n * 10) * Wd * sizeof(T)) : nullptr;
  T* o = oS ? (T*)oS->local : scratch<T>("dt.o", sProws * Wd);
  T* att = scratch<T>("dt.att", sProws * C);
  // rf3's block wiring: the transition reads the block's INPUT (both still add to act)
  bool noResidual = M.flag(Tn + ".noResidual");
  T* tn = noResidual ? scratch<T>("dt.tn", sProws * C) : x;
  int I = C * factor;
  bool anyUp = hasW(Tn + ".superBlocks.0.blocks.0.ffwAToB");
  T* wide = scratch<T>("dt.wide", sProws * (anyUp ? 3 : 2) * I);
  T* gated = scratch<T>("dt.gated", sProws * I);
  T* proj = scratch<T>("dt.proj", sProws * C);
  zeroOnce(x, sProws * C * sizeof(T)); zeroOnce(o, sProws * Wd * sizeof(T));
  if (noResidual) zeroOnce(tn, sProws * C * sizeof(T));
  zeroOnce(gated, sProws * I * sizeof(T));
  if (tok) for (int k = 0; k < 2; ++k) zeroOnce(qS[k]->local, (prows + 128) * 4 * Wd * sizeof(T));

  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  uint8_t* o8 = nullptr;       // (the attention's output e4m3, where the FP8 output projection takes it)
  const float o8Sc = ADA_RAW ? 2.f : exp2f(1.f - (float)diffO8Sh());
  bool prevFused = false;      // (the previous block's down projection already added its residual and made this block's x: ctln90)
  bool prevResFused = false;   // (the previous block's ZeroY down projection already added its gated residual into FP16 act)
  int projY8Fmt = 0;           // (#1242, AF3_DIFF_Y8=1 e5m2 default ON for 8a2, 0 default OFF for 16a2; 0 forces both off, 2 e4m3 x0.25)
  static const int diffY8Env = getenv("AF3_DIFF_Y8") ? atoi(getenv("AF3_DIFF_Y8")) : -1;
  static const int diffY8Short8  = getenv("AF3_DIFF_Y8_SHORT") ? atoi(getenv("AF3_DIFF_Y8_SHORT")) : 0;
  static const int diffY8Short16 = getenv("AF3_DIFF_Y8_SHORT") ? atoi(getenv("AF3_DIFF_Y8_SHORT")) : 2;
  const int diffY8MinN8  = diffY8Short8  ? 192 : 500;
  const int diffY8MinN16 = diffY8Short16 ? 192 : 500;
  const int diffY8Cfg8 = (diffY8Env >= 0) ? diffY8Env : 1;
  const int diffY8Base8 = (diffY8Cfg8 == 1 || diffY8Cfg8 == 2) && lfmath::allowApprox2() && n >= diffY8MinN8 ? diffY8Cfg8 : 0;
  const int diffY8Base16 = (diffY8Env == 1 || diffY8Env == 2)
                            ? (lfmath::allowApprox2() && n >= diffY8MinN16 ? diffY8Env : 0)
                            : ((diffY8Env < 0 && diffY8Short16 && lfmath::allowApprox2() && n >= 192 && n < 500) ? 1 : 0);
  static LF_TLS const unsigned long long* dtOffPtr = nullptr;
  if (!dtOffPtr) { void* p = nullptr; CK(cudaGetSymbolAddress(&p, LF_DT_OFF)); dtOffPtr = (const unsigned long long*)p; }
  static const bool fuseZyRes = !(getenv("AF3_FUSE_ZY_RES") && !atoi(getenv("AF3_FUSE_ZY_RES")));
  static const int gaaL2Fuse = getenv("AF3_GAA_L2") ? atoi(getenv("AF3_GAA_L2")) : -1;
  static const bool pdl8Fuse = !(getenv("AF3_PDL8") && !atoi(getenv("AF3_PDL8")));
  const uint64_t aPropFuse = static_cast<uint64_t>((gaaL2Fuse != 0) ? cuda::access_property{cuda::access_property::persisting{}} : cuda::access_property{});
  const bool actBf16Shape = std::is_same_v<T, half> && actBf16Eligible(n, krows, C, ldr, ldn, tok, noResidual);
  const bool actF16Shape = actBf16Shape && tc.nblocks <= 24 && actF16Eligible(n, krows, C, ldr, ldn, tok, noResidual);
  if (ENC_ACT32_SKIPPED && !actBf16Shape) { fprintf(stderr, "AF3_SKIP_TOKACT32: skipped FP32 tokenAct without actBf16Shape\n"); lfExit(1); }
  DT_ACT_BF16 = nullptr; DT_ACT_F16 = false;
  if (actBf16Shape) {
    DT_ACT_BF16 = scratch<__nv_bfloat16>("dt.act16", (size_t)std::max((size_t)krows, sRows) * C);
    DT_ACT_F16 = actF16Shape;
    if (actF16Shape) fl90::PV_HACC_USED = true;
    if (!(ENC_ACT16 == DT_ACT_BF16 && ENC_ACT16_N == (size_t)krows * C && ENC_ACT16_IS_F16 == actF16Shape)) {
      if (ENC_ACT32_SKIPPED) { fprintf(stderr, "AF3_SKIP_TOKACT32: skipped FP32 tokenAct before act16 fallback\n"); lfExit(1); }
      if (actF16Shape) f32ToF16ScaleK<<<blocks(((size_t)krows * C + 3) >> 2), 256, 0, STREAM>>>(act, DT_ACT_BF16, (size_t)krows * C);
      else             f32ToBf16K<<<blocks(((size_t)krows * C + 3) >> 2), 256, 0, STREAM>>>(act, DT_ACT_BF16, (size_t)krows * C);
    }
  }
  DT_ACT16_WANT = actBf16Shape; DT_ACT16_F16_WANT = actF16Shape; ENC_ACT16 = nullptr; ENC_ACT16_N = 0; ENC_ACT16_IS_F16 = false;
  struct DtBlkReset { ~DtBlkReset() { lfmath::DT_BLK = -1; } } dtBlkReset;
  for (int b = 0; b < tc.nblocks; ++b) {
    // (#1291 / #1238 bonds) The one-byte y has 2 mantissa bits; in the late steps the first token blocks make the bonds (#1234), and there it
    // widened C-N 2x (8a2) / 3.5x (16a2). Late = below 8.2 A (16a2) or from the Q / K window on (8a2). AF3_DIFF_Y8_LBLK: in late steps only
    // blocks from this one on store y in one byte (default 24 = none: C-N +0..1 pct; 10: +14 / +23 pct, 8a2 / 16a2; 0 = all as before)
    static const int y8LateBlk = getenv("AF3_DIFF_Y8_LBLK") ? atoi(getenv("AF3_DIFF_Y8_LBLK")) : 24;
    const bool y8Fine = (lfmath::DTRIM_LATE || lfmath::DIFF_QKVG8_WIN || lfmath::DIFF_LATE_1A) && b < y8LateBlk;
    const int diffY8Fmt8 = y8Fine ? 0 : diffY8Base8, diffY8Fmt16 = y8Fine ? 0 : diffY8Base16;
    lfmath::DT_BLK = b;   // (#1234)
    if (!tok && tc.nblocks == 24 && qkWinWarmSkip(b)) continue;
    std::string B = Tn + ".superBlocks." + std::to_string(b / perSuper) + ".blocks." + std::to_string(b % perSuper);
    std::string qBiasKey = B + ".qBias";      // (#863h: the mixed bias where the block takes the mixed Q / K weights - one set)
    const T* g = gNorm + (size_t)b * 4 * C; const T* z = gRaw + (size_t)b * 2 * C;
    // the previous block's transition residual, fused with this block's first adaptive LN
    const T* zPrevAtt = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C : nullptr;
    const T* zPrev = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C + C : nullptr;
    if (tok) qkvg = (T*)qS[b % 2]->local;
    // (a block whose transition reads the block's INPUT - Chai-1, RoseTTAFold 3 - on a Hopper card: that second output written
    // e4m3 at x16 for upSwiglu90K, the fused FP8 widening + SwiGLU. AF3_NR8=0 for the f16 path)
    bool nr8 = false; uint8_t* nrTn8 = nullptr;
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8TriHopper() && !(getenv("AF3_NR8") && !atoi(getenv("AF3_NR8"))) && !(getenv("AF3_UP8") && !atoi(getenv("AF3_UP8")))
                             && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8"))) && !(getenv("AF3_UPSW90") && !atoi(getenv("AF3_UPSW90")));
      nr8 = on && noResidual && !tok && C == 768 && I == 1536 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0
            && !hasW(B + ".ffwAToB") && upsw90::use((int)krows, C, I);
      if (nr8) { nrTn8 = scratch<uint8_t>("dt.tn8", sProws * C); zeroOnce(nrTn8, sProws * C); }
    }
    // (fable, AF3_QKVG8, default 0 = off; 8-bit --approx only; 384+ tokens, blocks 1-23.
    //  =1: V and the gate from e4m3 operands, Q and K f16. The block's first adaptive LN writes x twice (f16, and e4m3 at x16
    //      into dt.x8); ONE persistent kernel (dgemm90::mixTile192PersistK) then runs the f16 [q | k] tiles and the e4m3
    //      [v | gate] tiles, dealt to its CTAs by a host table. Paired kras ligand seeds and seedspread 600 / 1000: inside the
    //      seed spread.
    //  =3: as =1, but V leaves as V^T in e4m3 (x 2^AF3_VT8_K) for an e4m3 P x V in tok90: same kernel, a third tile kind; the
    //      gate stays f16. Where tk90::vt8Takes(n) is false this is =1. V rounded to e4m3 measured -0.06 +- 0.05 CA pLDDT on 36
    //      paired kras seeds (top-ranked sample -0.18 +- 0.09).
    //  =2: all four in e4m3 from an e4m3-only x. Twice the gain, but Q and K in e4m3 is the precision drop declined earlier and
    //      it measured -2.7 CA / -3.0 ligand pLDDT on paired kras seeds: kept as a diagnostic, never a default.
    //  AF3_QKVG8_MIX=0: separate kernels (f16 persistent tile, then the e4m3 grids) - same bytes, slower)
    bool qkvg8 = false, vg8 = false; uint8_t* x8 = nullptr;
    bool x8Mixed = false;                       // (#867: this block's e4m3 row was written through the 8-channel mix)
    const uint8_t* vtBlk = nullptr; float vtBlkScale = 0.f; bool vtMustRun = false;      // (=3: this block's V^T e4m3, for tok90)
    const uint8_t* qkBlk = nullptr; bool qkMustRun = false;                              // (=6: this block's e4m3 Q / K, for tok90)
    const uint8_t* g8Blk = nullptr; bool g8MustRun = false;                              // (#815: this block's u8 sigmoid(gate), for tok90)
    const uint8_t* q8Blk = nullptr; bool q8MustRun = false;                              // (#1129: 16a2 diffusion E4M3 Q at x4, for tok90)
    int qkvg8Mode = 0;
    if constexpr (std::is_same_v<T, half>) {
      static int af3OwnQ8 = -1;
      static const bool ownHookQ8 = (FORGET_HOOKS.push_back([] { af3OwnQ8 = -1; }), true);
      (void)ownHookQ8;
      if (af3OwnQ8 < 0) {
        // Admits AlphaFold 3 and OpenBind-0 (identical 24x768x16h !noResidual !ADA_RAW !kqNorm diffusion transformer;
        // every other family sets additional dialect flags outside this allowlist and stays 0 by default).
        static const char* const allow[] = {
          "trunk.dialect.translateConformers", "trunk.dialect.perAtomHeadsByRank", "trunk.dialect.centreRefConformers",
          "trunk.dialect.templateGapWhereNoAtoms", "trunk.dialect.ccdUnknownResidue", "trunk.dialect.declaredBondLeavingAtoms",
          "trunk.dialect.keepLigandLeavingAtoms", "trunk.dialect.dnaGapMsa", "trunk.dialect.modifiedLeavingAtEnds",
          "trunk.dialect.mainMsaCap", "trunk.dialect.symmetriseBonds", "trunk.dialect.maskPaddedKeys",
          "trunk.dialect.keysUidFromQueriesLayout", "trunk.dialect.padSingleCondUnknownDna", "trunk.dialect.dropTerminalAtoms"
        };
        af3OwnQ8 = 1;
        for (auto& kv : M.index) {
          if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0) {
            bool ok = false;
            for (const char* a : allow) if (kv.first == a) { ok = true; break; }
            if (!ok) { af3OwnQ8 = 0; break; }
          }
        }
      }
      static const char* qkvg8Str = getenv("AF3_QKVG8");
      qkvg8Mode = qkvg8Str ? atoi(qkvg8Str) : (af3OwnQ8 == 1 ? (lfmath::allowApprox2() && !fl90::PV_TRUNK_REDONE ? 6 : 3) : 0);
      if (qkvg8Mode == 6 && lfmath::DIFF_QKVG8_WIN && qkWinBlkIn(b)) {
        static const int winMode = getenv("AF3_QKVG8_WIN_MODE") ? atoi(getenv("AF3_QKVG8_WIN_MODE")) : 3;
        qkvg8Mode = winMode;
      }
      static const int qkvg8Min = getenv("AF3_QKVG8_MIN") ? atoi(getenv("AF3_QKVG8_MIN")) : 0;       // (rows below which it stays f16)
      // (=1: V and the gate only. Q and K stay f16 from the f16 x; the LN writes x a second time, e4m3, where its W32 form runs)
      // (fable: between 1,025 and 1,536 rows neither one-wave form runs and the persistent 192 x 192 mix loses to the f16 kernel -
      //  OB0 208 tokens x 5: 217.4 vs 212.0 ms diffusion, 256: 234.2 vs 231.7, 320: level. AF3_QKVG8_LO=1025 restores it there)
      static const int qkvg8Lo = getenv("AF3_QKVG8_LO") ? atoi(getenv("AF3_QKVG8_LO")) : 1409;
      // (=4, fable 12-19, opt-in only: =2's e4m3 Q and K together with =3's V^T. The LN writes x e4m3 only, as =2; where tok90's
      //  e4m3 P x V takes the block, ONE persistent kernel makes [q | k | gate] f16 out of e4m3 tiles and V^T e4m3 - no f16 tile,
      //  no f16 V; anywhere else it is =2. Q / K in e4m3 is the arithmetic that measured -2.7 CA pLDDT on kras as =2: experimental.
      //  =5, DIAG: the same tiles behind =3's two-output LN)
      vg8 = (qkvg8Mode == 1 || qkvg8Mode == 3 || (qkvg8Mode == 5 && af3OwnQ8 == 1)) && !fl90::PV_HACC_HOLD && (int)grows >= qkvg8Min && ((int)grows <= 1024 || (int)grows >= qkvg8Lo)
            && fp8TriHopper() && lfmath::allowApprox() && !fl90::PV_HACC_OFF
            && hopperKernels() && tri90::smCount() >= 114 && !noResidual && !tok && !shardedQ && !prevFused && C == 768 && Wd == 768
            && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0 && !hasW(B + ".queryLayerNormScale") && !ADA_RAW && b > 0
            && (((uintptr_t)at(qkvg, 4 * Wd)) & 15) == 0 && dgemm90::perm32On();
      if (vg8) { x8 = scratch<uint8_t>("dt.x8", sProws * C); zeroOnce(x8, sProws * C); }
      // (=6, fable + gemini 12-19, level 2: =4 with Q and K stored e4m3 [row][2048] with qBias and logit scale folded in for
      //  e4m3 Q K^T in tok90_{7wg600,5s3q,6wg,5wg}_pv8tK; AF3_QK8_EXPAND=1/2 expands back to f16 / checks zero pads)
      qkvg8 = (qkvg8Mode == 2 || ((qkvg8Mode == 4 || qkvg8Mode == 6) && af3OwnQ8 == 1)) && !fl90::PV_HACC_HOLD && (int)grows >= qkvg8Min && fp8TriHopper() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && hopperKernels() && tri90::smCount() >= 114
              && !noResidual && !tok && !shardedQ && !prevFused && C == 768 && Wd == 768 && krows >= 64
              && (ldr % 4) == 0 && (ldn % 4) == 0 && !hasW(B + ".queryLayerNormScale") && !ADA_RAW;
      if (qkvg8) { x8 = scratch<uint8_t>("dt.x8", sProws * C); zeroOnce(x8, sProws * C); }
    }
    if (krows) {
      if (noResidual) {
        if (nr8) ADALN_E8B = 16.f;
        gatedAddAdaLn<T>(at(act, C), b > 0 ? at(att, C) : nullptr, zPrevAtt ? at(zPrevAtt, ldr) : nullptr, ldr,
                         at(g, ldn), at(g + C, ldn), ldn, at(x, C), krows, C, n, false,
                         at(g + 2 * C, ldn), at(g + 3 * C, ldn), nr8 ? reinterpret_cast<T*>(nrTn8) : at(tn, C),
                         b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr);
        ADALN_E8B = 0.f;
      } else if (!prevFused) {
        const float x8ScQ = (!vg8 && !ADA_RAW && qkvg8Mode == 6) ? exp2f(4.f - (float)diffX8Sh()) : 16.f;
        if (qkvg8) ADALN_E8 = x8ScQ;
        if (vg8) { ADALN_X8 = x8; ADALN_X8_DONE = false; }
        bool lnDone = false;
        if constexpr (std::is_same_v<T, half>) {
          if (b == 0) {     // (#516: the block-0 LN as the aggregation ran it, or the plan for the next step's aggregation)
            DtLnPlan cur;
            cur.scale = at(g, ldn); cur.shift = at(g + C, ldn); cur.lds = ldn;
            cur.out = qkvg8 ? (void*)x8 : (void*)at(x, C); cur.e8 = ADALN_E8; cur.n = (size_t)krows * C;
            cur.valid = preG && !tok && !noResidual && !ADA_RAW && !vg8 && ADALN_E8B == 0.f && C == 768 && krows == (int)rows &&
                        NS == 5 && (ldn % 8) == 0 && (ldr % 4) == 0 && (((uintptr_t)cur.out) & 15) == 0 &&
                        DT_LN_CAPTURE && cur.scale == DT_PRE_GN;
            cur.act16Ptr = DT_ACT_BF16; cur.actBf16 = actBf16Shape; cur.actF16 = actF16Shape;
            cur.env = currentDtLnEnv(n, DT_DEFER_LAST);
            lnDone = DT_LN_BY_AGG && cur.same(DT_LN_USED);
            DT_LN_PLAN = cur; DT_LN_BY_AGG = false; DT_LN_USED = DtLnPlan{};
          }
        }
        if (!lnDone) {
          if (b == 0 && ENC_ACT32_SKIPPED) { fprintf(stderr, "AF3_SKIP_TOKACT32: skipped FP32 tokenAct before block-0 LN fallback\n"); lfExit(1); }
          // (#867: ask this block's e4m3 row writer for the 8-channel mix; the writer answers, and the block's packs
          //  follow the answer. Block 0 stays plain: the aggregation's own e4m3 LN writer (aggregateGatherLnHK8) runs its LN on
          //  the captured steps and does not mix - one form a block for a whole fold. ChatGPT traced the same writer.
          //  Mode 6 only: the explicit diagnostic modes 2 and 4 keep their rows as they were.)
          static const bool x8MixOn = !(getenv("AF3_X8_MIX") && !atoi(getenv("AF3_X8_MIX")));
          ADALN_X8_MIX = x8MixOn && qkvg8 && qkvg8Mode == 6 && !vg8 && lfmath::allowApprox2() && b > 0 && C == 768 && Wd == 768;
          ADALN_X8_MIXED = false;
          if constexpr (std::is_same_v<T, half>) {
            if (prevResFused && qkvg8) {
              launchAdaLnNoRes<true>(pdl8Fuse, reinterpret_cast<const half*>(DT_ACT_BF16), at(g, ldn), at(g + C, ldn),
                                     (int)ldn, reinterpret_cast<half*>(x8), n, ADALN_E8, aPropFuse);
              lnDone = true;
            } else if (prevResFused && !qkvg8 && !vg8) {
              launchAdaLnNoRes<false>(!fp8TriHopper() || pdl8Fuse, reinterpret_cast<const half*>(DT_ACT_BF16), at(g, ldn), at(g + C, ldn),
                                      (int)ldn, at(x, C), n, 0.f, aPropFuse);
              lnDone = true;
            }
          }
          if (!lnDone) {
            if (projY8Fmt) {
              if (!(b > 0 && !vg8 && DT_ACT_F16 && DT_ACT_BF16 && C == 768 && krows == 5 * n)) {
                fprintf(stderr, "AF3_DIFF_Y8: unconsumed projY8Fmt=%d at block %d\n", projY8Fmt, b); lfExit(1);
              }
              ADALN_Y8 = projY8Fmt;
              projY8Fmt = 0;
            }
            gatedAddAdaLn<T>(at(act, C), b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr, ldr,
                             at(g, ldn), at(g + C, ldn), ldn, qkvg8 ? reinterpret_cast<T*>(x8) : at(x, C), krows, C, n);
            if (ADALN_Y8) { fprintf(stderr, "AF3_DIFF_Y8: gatedAddAdaLn fallback did not consume ADALN_Y8\n"); lfExit(1); }
          } else if (projY8Fmt) {
            fprintf(stderr, "AF3_DIFF_Y8: skipped consumer with projY8Fmt=%d at block %d\n", projY8Fmt, b); lfExit(1);
          }
          x8Mixed = ADALN_X8_MIXED; ADALN_X8_MIX = false; ADALN_X8_MIXED = false;
        }
        prevResFused = false;
        ADALN_E8 = 0.f;
        if (vg8) { vg8 = ADALN_X8_DONE; ADALN_X8 = nullptr; ADALN_X8_DONE = false; }      // (no dual-output form ran: the f16 path below)
      } else vg8 = false;
    }
    const bool bfork = DT_FORK && noResidual && !tok && krows && grows;
    // (follow PV_HACC_OFF/HOLD so af3.cu:1612 overflow retries run native unrounded weights; note retry allocates a separate rnd=0 cache)
    auto wRnd = [](int site) { return (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) ? 0 : wRound16(site); };
    if (bfork) CK(cudaEventRecord(sideStream().ev[2], STREAM));
    bool kqNorm = hasW(B + ".queryLayerNormScale");
    bool useO8 = false, qkvOnly = false, tokV256 = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool o8on = fp8TriHopper() && !(getenv("AF3_OUT8") && !atoi(getenv("AF3_OUT8")));
      const bool tokenAttention = !tok && !shardedQ && MASK_ALL_ONES && D == 48 && tc.stride % 8 == 0 && !FLASH_QHI && tk90::use(n, NS) && krows >= 64;
      useO8 = o8on && tokenAttention;
      // Chai-1's loader synthesizes a zero gatingQuery. Keep sigmoid(0) in tok90
      // and project just the three live matrices into contiguous rows.
      qkvOnly = tokenAttention && ADA_RAW && !kqNorm && grows > 1024 && tri90::smCount() >= 114;
      tokV256 = tokenAttention && !qkvOnly && !kqNorm && tk90::tokV256Eligible(n, heads, NS);
    }
    bool qkvEarly = false;      // (our QKV kernel, which lets the attention start under its tail: then its bias may be asked for early)
    if (qkvOnly) {
      auto wq = concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                {B + ".vProjection", Wd, false}});
      linear<T, T>(x, qkvg, grows, C, 3 * Wd, wq);
    } else {
      // (#863h) the mixed weights and bias as ONE set, for a block in =6 under 8-bit level 2 at the token counts where =6 stores
      // Q / K e4m3 (577 up, and tok90's R3 window); =3, a retry's =3, the 16-bit modes, plain and --approx=1 keep the plain
      // set. Every reader of this block's Q / K and of its bias below takes the same set, whichever kernel runs.
      // (the switch only turns it off: the level is the command line's)
      static const bool qkHadOn = !(getenv("AF3_QK_HAD") && !atoi(getenv("AF3_QK_HAD")));
      bool qkHad = false;
      if constexpr (std::is_same_v<T, half>) {
        qkHad = qkHadOn && heads == 16 && D == 48 && C == 768 && !kqNorm && !tok && !shardedQ
                && qkvg8 && qkvg8Mode == 6 && lfmath::allowApprox2()
                && (n >= 577 || tk90::qk8R3Takes(n, NS, heads) || (useO8 && tokV256 && tk90::qk8R4Takes(n, NS, heads)));
      }
      if (qkHad) qBiasKey = qkHadWeight(B + ".qBias", 1, heads, false);
      std::string wq = qkHad ? qkvgWeightHad(B, C, Wd, heads, tokV256) : tokV256 ? qkvgWeightV256(B, C, Wd, false) : qkvgWeight(B, C, Wd, false);
      if (grows) {
        bool qDone = false;
        if constexpr (std::is_same_v<T, half>) {
          static const int qkv256 = getenv("AF3_QKV_256") ? atoi(getenv("AF3_QKV_256")) : 1;
          static const int qkvWs522 = getenv("AF3_DG_WS522") ? atoi(getenv("AF3_DG_WS522")) : 1;
          static const bool qkv200 = !(getenv("AF3_QKV256_200") && !atoi(getenv("AF3_QKV256_200")));
          // (fable, off-grid #742, 12-23) The lower row bound of the hand 16-bit q/k/v/g tile. It was 960 rows (189 tokens x 5
          // samples), the edge of the 200-token window; below it jobs ran f16CtK and a 176-token job spent MORE time in 16-bit
          // diffusion than a 192-token one (247 against 225 ms). Same bytes from either kernel in every cell measured (64..176
          // tokens, five precision modes). GH200, R1 S5 200, 16-bit level 2, diffusion: 176 tokens -5.8%, 160 -6.3%, 144 -3.3%,
          // 128 -3.5%, 112 -4.2%; 96 tokens (480 rows) +0.4% and 64 tokens +3.5%, hence 560 padded rows (109 tokens up).
          // AF3_QKV_HAND_LO=960: as before.
          static const int qkvHandLo = getenv("AF3_QKV_HAND_LO") ? std::max(atoi(getenv("AF3_QKV_HAND_LO")), 64) : 560;
          const int liveRows = (!tok && mg::WORLD == 1) ? (int)rows : (int)grows;
          if (!qDone && (qkvg8 || vg8)) {
            struct Q8 { uint8_t* w = nullptr; float a[4]; };
            static std::map<std::pair<const half*, int>, Q8> packedQ8; // (by weight + #1109 drop, forgotten with it)
            static const bool hookQ8 = (FORGET_HOOKS.push_back([] { packedQ8.clear(); }), true);
            (void)hookQ8;
            const half* wqh = x8Mixed ? x8MixWeight(wq, C, 4 * Wd) : Wh(wq);      // (#867: the row-mixed twin where the writer mixed)
            const int dropQ = tri90::w8DropUp(liveRows), covQ = x8Mixed || b == 0 ? b : -1, trQ = covTrim("dtq.", covQ, C, w8TrimDiff());      // (the statistics are of the mixed row, block 0 plain)
            const int cvQ = covHas("dtq.", covQ, C) ? 64 : 0;
            auto getQ8 = [&](int tr) -> Q8& {
              auto& e8 = packedQ8[std::make_pair(wqh, dropQ * 4 + tr + cvQ)];
              if (!e8.w) {                                     // [4 Wd (n)][C (k)] e4m3, each of q, k, v, gate at its own power of two
                PackStreamScope ps;
                const half* km = dgemm90::kMajorPerm32(wqh, C, 4 * Wd);
                const size_t e = (size_t)Wd * C;
                e8.w = tri90_wpool8(4 * e);
                const float topQ = tri90::w8Top(dropQ);
                for (int q = 0; q < 4; ++q) {
                  const float mx = tri90::absMaxHCapSafe(km + q * e, e);
                  const float sc = mx > 0 ? exp2f(floorf(log2f(topQ / mx))) : 1.f;
                  e8.a[q] = 1.f / sc; CovTmp cv; const half* const cw = covRound(cv, "dtq.", covQ, km + q * e, 1, C, C, Wd, sc, tr, ps.st);
                  packMark();
                  tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, ps.st>>>(cw, e8.w + q * e, sc, e, tr);
                }
              }
              return e8;
            };
            if (const int lt = w8TrimDiffPrimeLate(trQ); lt >= 0) (void)getQ8(lt);
            auto w8 = getQ8(trQ);
            const float x8ScQa = (!vg8 && !ADA_RAW && qkvg8Mode == 6) ? exp2f(4.f - (float)diffX8Sh()) : 16.f;
            const float x8InvQa = 1.f / x8ScQa;
            for (int q = 0; q < 4; ++q) w8.a[q] *= x8InvQa;
            // (the grid: 192 x 192 tiles unless 192 x 256 fills one wave that 192 x 192 would overflow - 400 tokens, 11 x 12 = 132 CTAs.
            //  Before either (fable 12-19): 128-row tiles where they fit one wave - 128 x 192 (1,000 rows = 200 tokens: 8 x 16 = 128
            //  CTAs and 1,024 rows computed, where 192-row tiles compute 1,152; GH200 OB0 8a2 200: diffusion 183.5 -> 177.5 ms), else
            //  128 x 256 (261 tokens: 11 x 12 = 132 CTAs, 220.6 -> 219.4). Same products, same bytes out.
            //  AF3_QKVG8_TILE=0: 192 x 256; 1: 128 x 256; 2: 192 x 192; 3: 128 x 192)
            static const int q8TileEnv = getenv("AF3_QKVG8_TILE") ? atoi(getenv("AF3_QKVG8_TILE")) : -1;
            const int q8m192 = ((int)grows + 191) / 192, q8m128 = ((int)grows + 127) / 128, q8sms = dgemm90::smCount();
            // (fable #826: where no form fits one wave - 192 x 256 holds 49,152 f32 accumulators, the SM's register file, so one wave ends
            //  at q8m192 * 12 <= SMs - the busiest SM does two rounds whatever the tiling. Two rounds of 128 x 256 (32,768 outputs
            //  each) are less than two of 192 x 192 (36,864) as long as they are still two: q8m128 * 12 <= 2 * SMs. Rows 2,113..2,816
            //  on 132 SMs (423..563 tokens x 5): GH200 OB0 8a2 diffusion -0.9..-2.9 ms in 7 of 7 lengths (mean -0.5 %), same products,
            //  same bytes. AF3_QKVG8_TWO128=0 off)
            static const bool q8Two128 = !(getenv("AF3_QKVG8_TWO128") && !atoi(getenv("AF3_QKVG8_TWO128")));
            const int q8Tile = q8TileEnv >= 0 ? q8TileEnv
                             : q8m128 * 16 <= q8sms ? 3
                             : q8m128 * 12 <= q8sms ? 1
                             : (q8m192 * 12 <= q8sms && q8m192 * 16 > q8sms) ? 0
                             : (q8Two128 && q8m192 * 12 > q8sms && q8m128 * 12 <= 2 * q8sms) ? 1 : 2;
            // (=4 where tok90 reads V^T: the mixed kernel's branch below with every tile e4m3; else the plain e4m3 projection, as =2)
            const bool vtTaken = tokV256 && tk90::vt8Takes(n, NS, heads);
            // (not where the plain e4m3 grid is ONE wave of 192 x 256 tiles and the mixed kernel's 192 x 192 tiles + V^T are two:
            //  400 tokens x 5 on 132 SMs, 132 tiles against 176 - GH200 8a diffusion 324.5 -> 305.4 ms as =2, 314.0 with V^T.
            //  AF3_QKVG8_M4W=0: V^T there too)
            static const bool m4Wave = !(getenv("AF3_QKVG8_M4W") && !atoi(getenv("AF3_QKVG8_M4W")));
            const bool qk8Vt = qkvg8 && (qkvg8Mode == 4 || qkvg8Mode == 6) && vtTaken && (((uintptr_t)at(qkvg, 4 * Wd)) & 15) == 0 && dgemm90::perm32On()
                               && !(m4Wave && q8m192 * 12 <= q8sms && q8m192 * 16 > q8sms);
            constexpr float QK8_S = 0.45632783f;       // sqrt(log2(e) / sqrt(48)) = 0.4563278345: in Q and in K
            auto allocQk8 = [&]() -> uint8_t* {
              const size_t qkBytes = prows * 2048;
              uint8_t* buf = scratch<uint8_t>("dt.qk8", sProws * 2048);
              static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, size_t, int>> qkShape;
              auto& was = qkShape[buf];
              const auto now = std::make_tuple(SCRATCH_RELEASES + 1, qkBytes, n);
              // (cleared at first use and at every scratch generation, size, or n change. Not zeroOnce: its pointer cache spans
              //  buffer names, so an address another buffer once held would pass as already clean - ChatGPT's review)
              if (was != now) { CK(cudaMemsetAsync(buf, 0, qkBytes, STREAM)); was = now; }
              return buf;
            };
            if (vg8 || qk8Vt) {
              uint8_t* qk8 = nullptr;
              uint8_t* g8 = nullptr;
              const half* wkm16 = dgemm90::kMajorPerm32(wqh, C, 4 * Wd);
              half* o16 = at(qkvg, 4 * Wd);
              // (=3 only where exact tok90 e4m3-V consumer runs; else =1. =5: as =3 with the [q | k] tiles e4m3 where V^T is taken)
              const int q8Mode = qk8Vt ? 4 : ((qkvg8Mode == 3 || qkvg8Mode == 5) && !vtTaken) ? 1 : qkvg8Mode == 5 ? 4 : qkvg8Mode;
              static const int qkTileEnv = getenv("AF3_QKVG8_QKT") ? atoi(getenv("AF3_QKVG8_QKT")) : -1;       // (0: 192 x 256; 2: 192 x 192)
              static const int vgTileEnv = getenv("AF3_QKVG8_TILE") ? atoi(getenv("AF3_QKVG8_TILE")) : -1;
              static const bool vgLate = !(getenv("AF3_QKVG8_LATE") && !atoi(getenv("AF3_QKVG8_LATE")));
              static const bool q8Mix = !(getenv("AF3_QKVG8_MIX") && !atoi(getenv("AF3_QKVG8_MIX")));
              const bool wave256 = q8m192 * 8 > q8sms && q8m192 * 6 <= q8sms;
              const int qkTile = qkTileEnv >= 0 ? qkTileEnv : (wave256 ? 0 : 2);
              const int vgTile = vgTileEnv >= 0 ? vgTileEnv : (wave256 ? 0 : 2);
              const uint8_t* wvg = w8.w + (size_t)2 * Wd * C;
              const uint8_t* wg8 = w8.w + (size_t)3 * Wd * C;
              // (=3: V in the other orientation, e4m3, for tok90 - layout at dgemm90::fp8VtTileK; the gate alone stays row-major f16)
              uint8_t* wv = nullptr; uint8_t* vt = nullptr; float vtAlpha = 0.f;
              const int nT64 = (n + 63) / 64;
              static const int vtK = getenv("AF3_VT8_K") ? atoi(getenv("AF3_VT8_K")) : 2;            // (stored value = v x 2^k; k=2 avoids tok90 f16 numerator overflow on 600..1400 & kras3)
              static const int vtBn = getenv("AF3_VT8_BN") ? atoi(getenv("AF3_VT8_BN")) : 256;
              if (q8Mode >= 3) {
                static std::map<std::pair<const half*, int>, uint8_t*> packedVt;
                static const bool hookVt = (FORGET_HOOKS.push_back([] { packedVt.clear(); }), true);
                (void)hookVt;
                uint8_t*& wvp = packedVt[std::make_pair(wqh, dropQ)];
                if (!wvp) {
                  PackStreamScope ps;
                  wvp = tri90_wpool8((size_t)Wd * C);
                  packMark();
                  const float x8ScQv = (!vg8 && !ADA_RAW && qkvg8Mode == 6) ? exp2f(4.f - (float)diffX8Sh()) : 16.f;
                  vtPackWK<<<(unsigned)(((size_t)Wd * C + 255) / 256), 256, 0, ps.st>>>(wqh, wvp, C, 4 * Wd, 2 * Wd, Wd, 1.f / (x8ScQv * w8.a[2]));
                }
                wv = wvp;
                const size_t vtBytes = (size_t)NS * heads * nT64 * 3072 + 4096;
                const size_t sVtBytes = (size_t)NS * heads * ((sN + 63) / 64) * 3072 + 4096;
                vt = scratch<uint8_t>("dt.vt8", sVtBytes);
                {   // (zero whenever scratch generation or shape changes — belt-and-suspenders with mixTile192PersistK's stateless zero-pad)
                  static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, int, int, int>> vtShape;
                  auto& was = vtShape[vt];
                  const auto now = std::make_tuple(SCRATCH_RELEASES + 1, n, NS, heads);
                  if (was != now) { CK(cudaMemsetAsync(vt, 0, vtBytes, STREAM)); was = now; }     // (first use too: see dt.qk8)
                }
                vtAlpha = w8.a[2] * exp2f((float)vtK);
              }
              // (AF3_QKVG8_MIX, default on: all of it in ONE persistent kernel - dgemm90::mixTile192PersistK - the f16 [q | k] tiles
              //  and the e4m3 tiles dealt to the CTAs by a host table. =0, or no table yet inside a capture: the kernels below)
              bool mixed = false;
              // (one wave first: up to 1,024 rows every 128 x 192 tile has its own SM - dgemm90::mixOneWave128x192K)
              if (q8Mode == 1)
                mixed = dgemm90::launchMixOneWaveSplit<4>(at(x, C), wkm16, 2 * Wd, x8, (int)rows, wvg, 2 * Wd, 2 * Wd, w8.a + 2, Wd, o16, (int)grows,
                                                          4 * Wd, C, liveRows);
              if (!mixed && q8Mode == 1)
                mixed = dgemm90::launchMixOneWave128<4>(at(x, C), wkm16, 2 * Wd, x8, (int)rows, wvg, 2 * Wd, 2 * Wd, w8.a + 2, Wd, o16, (int)grows,
                                                        4 * Wd, C, liveRows);
              if (!mixed && q8Mix) {
                if (q8Mode == 4)       // (no f16 tile: e4m3 tiles over w8's [q | k] and gate columns, V^T; x16 and wkm16 are not read)
                {
                  // (=6: [q | k] e4m3 into qk8; the 16 bytes after each head's 48 are zero from the buffer's first use on;
                  //  n >= 577 excludes tok90R3_pv8tK at 400 even when AF3_QKVG8_M4W=0)
                  if (qkvg8Mode == 6 && heads == 16 && D == 48 && n >= 577) qk8 = allocQk8();
                  static const int qkExpandEnvG = getenv("AF3_QK8_EXPAND") ? atoi(getenv("AF3_QK8_EXPAND")) : 0;
                  static const int vtExpandEnvG = getenv("AF3_VT8_EXPAND") ? atoi(getenv("AF3_VT8_EXPAND")) : 0;
                  if (qk8 && useO8 && qkExpandEnvG == 0 && vtExpandEnvG == 0 && !shardedQ
                      && b < (int)tc.bias8.size() && tc.bias8[b] != nullptr
                      && tc.stride8 >= tc.stride && (tc.stride8 & 63) == 0
                      && tk90::g8Takes(n, NS, heads)) {
                    const size_t g8Bytes = prows * Wd;
                    g8 = scratch<uint8_t>("dt.g8", sProws * Wd);
                    static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, size_t, int>> g8Shape;
                    auto& was = g8Shape[g8];
                    const auto now = std::make_tuple(SCRATCH_RELEASES + 1, g8Bytes, n);
                    if (was != now) { CK(cudaMemsetAsync(g8, 0, g8Bytes, STREAM)); was = now; }
                  }
                  mixed = dgemm90::launchMixWRes144(x8, (int)rows, w8.w, 4 * Wd, w8.a, Wd, (int)grows, C, wv, vt, n, NS, heads, vtAlpha,
                                                    qk8, W(qBiasKey), QK8_S, g8);
                  if (!mixed)
                    mixed = dgemm90::launchMixTile192Persist<4>(at(x, C), wkm16, 0, x8, (int)rows, w8.w, 4 * Wd, 0, w8.a, Wd, o16, (int)grows,
                                                                4 * Wd, C, liveRows, wv, vt, n, NS, heads, vtAlpha, 2 * Wd / 192, 3 * Wd / 192,
                                                                qk8, W(qBiasKey), QK8_S, g8);
                }
                else if (q8Mode == 3)
                  mixed = dgemm90::launchMixTile192Persist<4>(at(x, C), wkm16, 2 * Wd, x8, (int)rows, wg8, Wd, 3 * Wd, w8.a + 3, Wd, o16, (int)grows,
                                                              4 * Wd, C, liveRows, wv, vt, n, NS, heads, vtAlpha);
                else
                  mixed = dgemm90::launchMixTile192Persist<4>(at(x, C), wkm16, 2 * Wd, x8, (int)rows, wvg, 2 * Wd, 2 * Wd, w8.a + 2, Wd, o16, (int)grows,
                                                              4 * Wd, C, liveRows, nullptr, nullptr, n, NS, heads, 0.f);
              }
              if (!mixed && q8Mode == 4) {
                // (no table yet inside a capture, or AF3_QKVG8_MIX=0: all four f16 out of the plain e4m3 grid, as =2; V^T not used)
                dgemm90::launchFp8ZeroYTileBlk<3, 192, 4, 768>(x8, w8.w, o16, (int)grows, 4 * Wd, C, w8.a, Wd, 0, liveRows);
              } else
              if (!mixed) {
                // ([q | k]: an f16 persistent tile over N = 2 Wd, rows 4 Wd wide - 192 x 256 where that is one wave and 192 x 192 is
                //  not, 800 tokens; the e4m3 part behind it in its own grid, AF3_QKVG8_LATE=0 for a start wait instead of an end wait)
                if (qkTile == 0) dgemm90::launchF16Tile192x256WsPersistLd<4, 768>(at(x, C), wkm16, o16, (int)grows, 2 * Wd, C, liveRows, 4 * Wd);
                else             dgemm90::launchF16Tile192_3WgWsPersistLd<4, 768>(at(x, C), wkm16, o16, (int)grows, 2 * Wd, C, liveRows, 4 * Wd);
                if (q8Mode == 3) {
                  if (vgLate) {
                    if (vgTile == 0) dgemm90::launchFp8ZeroYTileBlkLate<3, 256, 4, 768>(x8, wg8, o16 + 3 * Wd, (int)grows, Wd, C, w8.a + 3, Wd, 4 * Wd, liveRows);
                    else             dgemm90::launchFp8ZeroYTileBlkLate<3, 192, 4, 768>(x8, wg8, o16 + 3 * Wd, (int)grows, Wd, C, w8.a + 3, Wd, 4 * Wd, liveRows);
                  } else {
                    if (vgTile == 0) dgemm90::launchFp8ZeroYTileBlk<3, 256, 4, 768>(x8, wg8, o16 + 3 * Wd, (int)grows, Wd, C, w8.a + 3, Wd, 4 * Wd, liveRows);
                    else             dgemm90::launchFp8ZeroYTileBlk<3, 192, 4, 768>(x8, wg8, o16 + 3 * Wd, (int)grows, Wd, C, w8.a + 3, Wd, 4 * Wd, liveRows);
                  }
                  if (vtBn == 192) {
                    if (vgLate) dgemm90::launchFp8VtTile<192, 4, true>(wv, x8, vt, n, NS, heads, C, vtAlpha);
                    else        dgemm90::launchFp8VtTile<192, 4, false>(wv, x8, vt, n, NS, heads, C, vtAlpha);
                  } else {
                    if (vgLate) dgemm90::launchFp8VtTile<256, 4, true>(wv, x8, vt, n, NS, heads, C, vtAlpha);
                    else        dgemm90::launchFp8VtTile<256, 4, false>(wv, x8, vt, n, NS, heads, C, vtAlpha);
                  }
                } else if (vgLate) {
                  if (vgTile == 1)      dgemm90::launchFp8ZeroYTileBlkLate<2, 256, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                  else if (vgTile == 0) dgemm90::launchFp8ZeroYTileBlkLate<3, 256, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                  else                  dgemm90::launchFp8ZeroYTileBlkLate<3, 192, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                } else {
                  if (vgTile == 1)      dgemm90::launchFp8ZeroYTileBlk<2, 256, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                  else if (vgTile == 0) dgemm90::launchFp8ZeroYTileBlk<3, 256, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                  else                  dgemm90::launchFp8ZeroYTileBlk<3, 192, 4, 768>(x8, wvg, o16 + 2 * Wd, (int)grows, 2 * Wd, C, w8.a + 2, Wd, 4 * Wd, liveRows);
                }
              }
              if (qk8 && mixed) {
                // (AF3_QK8_EXPAND, default 0: tok90_{7wg600,5s3q,6wg,5wg}_pv8tK reads tk90::TOK90_QK8 and sets TOK90_QK8_RAN; 1/2 = DIAG stand-in expand/pad check)
                static const int qkExpandEnv = getenv("AF3_QK8_EXPAND") ? atoi(getenv("AF3_QK8_EXPAND")) : 0;
                if (qkExpandEnv > 0)
                  pdlLaunch(qk8ExpandK, dim3((unsigned)krows), dim3(192), 0, (const uint8_t*)qk8, o16, 4 * Wd, heads, (const float*)W(qBiasKey), 1.f / QK8_S, (int)(qkExpandEnv > 1));
                else { qkBlk = qk8; qkMustRun = true; }
              }
              if (g8 && mixed) { g8Blk = g8; g8MustRun = true; }
              if (q8Mode == 3 || (q8Mode == 4 && mixed)) {
                vtBlk = vt; vtBlkScale = exp2f((float)-vtK) * (tokV256 ? 256.f : 1.f);
                // (AF3_VT8_EXPAND, default 0: tok90_{6,5}wg_pv8tK reads tk90::TOK90_VT8 and must set TOK90_VT8_RAN; 1 = DIAG stand-in expand)
                static const int vtExpandEnv = getenv("AF3_VT8_EXPAND") ? atoi(getenv("AF3_VT8_EXPAND")) : 0;
                const bool vtExpand = vtExpandEnv > 0;
                vtMustRun = !vtExpand;
                if (vtExpand) {
                  pdlLaunch(vtExpandK, dim3((unsigned)krows), dim3(192), 0, (const uint8_t*)vt, o16 + 2 * Wd, 4 * Wd, n, nT64, heads, exp2f((float)-vtK));
                  vtBlk = nullptr; vtBlkScale = 0.f;
                }
              }
            } else if (qkvg8Mode == 6 && useO8 && tokV256 && heads == 16 && D == 48 &&
                       ((q8Tile == 0 && tk90::qk8R3Takes(n, NS, heads)) ||
                        ((q8Tile == 3 || q8Tile == 1) && tk90::qk8R4Takes(n, NS, heads)))) {
              const bool isR4 = tk90::qk8R4Takes(n, NS, heads);
              uint8_t* qk8 = allocQk8();
              uint8_t* g8 = nullptr;
              static const int qkExpandEnv = getenv("AF3_QK8_EXPAND") ? atoi(getenv("AF3_QK8_EXPAND")) : 0;
              static const bool r400E8On = !(getenv("AF3_TOK_R400_E8") && !atoi(getenv("AF3_TOK_R400_E8")));
              if (qkExpandEnv == 0 && !shardedQ && tk90::tokG8ShortOn() && tk90::tokH2EpiOn() &&
                  heads == 16 && NS == 5 && tk90::tokDeviceSms() >= 128 &&
                  (isR4 || (r400E8On && n > 384 && n <= 400))) {
                const size_t g8Bytes = prows * Wd;
                g8 = scratch<uint8_t>("dt.g8", g8Bytes);
                static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, size_t, int>> g8Shape;
                auto& was = g8Shape[g8];
                const auto now = std::make_tuple(SCRATCH_RELEASES + 1, g8Bytes, n);
                if (was != now) { CK(cudaMemsetAsync(g8, 0, g8Bytes, STREAM)); was = now; }
              }
              half* o16 = at(qkvg, 4 * Wd);
              static const int qkv8Nw4 = getenv("AF3_QKVG8_NW4") ? atoi(getenv("AF3_QKVG8_NW4")) : 1;
              if (isR4 && q8Tile == 3)
                dgemm90::launchFp8ZeroYTileBlkQk8<2, 192, 4, 768>(x8, w8.w, o16, (int)grows, 4 * Wd, C, w8.a, Wd, qk8, W(qBiasKey), QK8_S, 0, liveRows, g8);
              else if (isR4)
                dgemm90::launchFp8ZeroYTileBlkQk8<2, 256, 4, 768>(x8, w8.w, o16, (int)grows, 4 * Wd, C, w8.a, Wd, qk8, W(qBiasKey), QK8_S, 0, liveRows, g8);
              else if (qkv8Nw4 && grows > 1920 && grows <= 2048)
                dgemm90::launchFp8ZeroYTileBlkQk8<4, 192, 4, 768>(x8, w8.w, o16, (int)grows, 4 * Wd, C, w8.a, Wd, qk8, W(qBiasKey), QK8_S, 0, liveRows, g8);
              else
                dgemm90::launchFp8ZeroYTileBlkQk8<3, 256, 4, 768>(x8, w8.w, o16, (int)grows, 4 * Wd, C, w8.a, Wd, qk8, W(qBiasKey), QK8_S, 0, liveRows, g8);
              if (qkExpandEnv > 0)
                pdlLaunch(qk8ExpandK, dim3((unsigned)krows), dim3(192), 0, (const uint8_t*)qk8, o16, 4 * Wd, heads, (const float*)W(qBiasKey), 1.f / QK8_S, (int)(qkExpandEnv > 1));
              else {
                qkBlk = qk8; qkMustRun = true;
                if (g8) { g8Blk = g8; g8MustRun = true; }
              }
            } else
            if (toma_short90::short132On() && grows >= 240u && grows <= 512u && q8sms >= 132 && q8TileEnv < 0)
              toma_short90::launchFp8Qkv64x192(x8, w8.w, at(qkvg, 4 * Wd), (int)grows, w8.a, pdlNow(), STREAM);
            else if (q8Tile == 3) dgemm90::launchFp8ZeroYTileBlk<2, 192, 4, 768>(x8, w8.w, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, w8.a, Wd, 0, liveRows);
            else if (q8Tile == 1) dgemm90::launchFp8ZeroYTileBlk<2, 256, 4, 768>(x8, w8.w, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, w8.a, Wd, 0, liveRows);
            else if (q8Tile == 2) dgemm90::launchFp8ZeroYTileBlk<3, 192, 4, 768>(x8, w8.w, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, w8.a, Wd, 0, liveRows);
            else                  dgemm90::launchFp8ZeroYTileBlk<3, 256, 4, 768>(x8, w8.w, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, w8.a, Wd, 0, liveRows);
            qDone = qkvEarly = true;
          }
          if (x8Mixed && !qDone) { fprintf(stderr, "diffusion: block %d wrote a mixed e4m3 row and no e4m3 projection read it\n", b); lfExit(1); }
          if (!qDone && !getenv("AF3_QKV_HAND") && qkv256 && hopperKernels() && dgemm90::useBm128() &&
              (dgemm90::stageMask() & 4) && toma_short90::short132On() && dgemm90::smCount() >= 132 &&
              C == 768 && Wd == 768 && (((uintptr_t)at(qkvg, 4 * Wd) & 15) == 0) &&
              grows >= 240u && grows <= 512u && dgemm90::perm32On()) {
            const half* wkm = dgemm90::kMajorPerm32(Wh(wq), C, 4 * Wd, wRnd(1));
            const bool hacc = dgemm90::dgHaccShort512On((int)grows, 4 * Wd);
            toma_short90::launchF16Qkv64x192(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, liveRows, hacc,
                                             hacc ? fl90::pvOvfPtr() : nullptr, pdlNow(), STREAM);
            qDone = qkvEarly = true;
          }
          if (!qDone && !getenv("AF3_QKV_HAND") && qkv256 && hopperKernels() && dgemm90::useBm128() &&
              (dgemm90::stageMask() & 4) &&
              C == 768 && Wd == 768 && (((uintptr_t)at(qkvg, 4 * Wd) & 15) == 0) &&
              grows >= (qkv200 ? (unsigned)qkvHandLo : 1025u) && grows <= 1408) {
            const bool p32 = dgemm90::perm32On();
            const half* wkm = p32 ? dgemm90::kMajorPerm32(Wh(wq), C, 4 * Wd, wRnd(1)) : ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1));
            static const bool qkv192 = !(getenv("AF3_QKV192") && !atoi(getenv("AF3_QKV192")));
            if (p32 && qkv192 && grows <= 1024)
              dgemm90::launchF16Tile192<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, liveRows);
            else
              dgemm90::launchF16Tile256<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, p32, liveRows);
            qDone = qkvEarly = true;
          }
          if (!qDone && !tok && dgemm90::useF16Qkv((int)grows, C, 4 * Wd)) {
            dgemm90::runF16Qkv(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1)), at(qkvg, 4 * Wd), (int)grows);
            qDone = true;
          }
          if (!qDone && qkvWs522 && hopperKernels() && dgemm90::useBm128() &&
              C == 768 && Wd == 768 && (((uintptr_t)at(qkvg, 4 * Wd) & 15) == 0) &&
              grows > 1408) {
            const bool p32 = dgemm90::perm32On();
            const half* wkm = p32 ? dgemm90::kMajorPerm32(Wh(wq), C, 4 * Wd, wRnd(1)) : ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1));
            static const bool qkv192_3wg = !(getenv("AF3_QKV192_3WG") && !atoi(getenv("AF3_QKV192_3WG")));
            static const bool qkv192x256 = !(getenv("AF3_192X256") && !atoi(getenv("AF3_192X256")));
            static const bool ws192x256 = !(getenv("AF3_WS192X256") && !atoi(getenv("AF3_WS192X256")));
            static const bool ws192 = !(getenv("AF3_WS192") && !atoi(getenv("AF3_WS192")));
            static const bool hyb1000 = !(getenv("AF3_HYB1000") && !atoi(getenv("AF3_HYB1000")));
            const int sms = dgemm90::smCount();
            const int m192 = ((int)grows + 191) / 192;
            const int w192 = (m192 * 16 + sms - 1) / sms;
            const int w256 = ((((int)grows + 127) / 128) * 12 + sms - 1) / sms;
            const int w192x256 = (m192 * 12 + sms - 1) / sms;
            // (#827: generalize 3*sms -> (w256-1)*sms; matches upswiglu90.cuh)
            static const bool hybGen = !(getenv("AF3_HYB_GEN") && !atoi(getenv("AF3_HYB_GEN")));
            const int hybW = (16 * m192 - (hybGen ? (w256 - 1) : 3) * sms + 3) / 4;
            // (fable #755, ChatGPT #386, Claude q224) where the 192x192 form itself fits ONE round (m192 * 16 tiles on the
            // card: rows 1,409..1,536 on 132 SMs = 282-307 tokens at five samples) it is taken instead of the 192x256
            // form: 128 tiles of 192x192 against 96 of 192x256, a quarter less work on the busiest SM for the same
            // round. The same kernels AF3_192X256=0 selects there, same bytes. AF3_192_ONE=0: the 192x256 form as before.
            static const bool one192 = !(getenv("AF3_192_ONE") && !atoi(getenv("AF3_192_ONE")));
            // (#1129, credit @bio-rat) 16a2 diffusion read-once Q8 (E4M3 x4) + G8 (u8 sigmoid) on top of B8 (--approx=2 only, L>=641 / QT>=11).
            static const bool diff16Qg8Env = !(getenv("AF3_DIFF16_QG8") && !atoi(getenv("AF3_DIFF16_QG8")));
            static const int tok5s2qOn = getenv("AF3_TOK_5S2Q") ? atoi(getenv("AF3_TOK_5S2Q")) : 1;
            static const int tok5s2q800On = getenv("AF3_TOK_5S2Q_800") ? atoi(getenv("AF3_TOK_5S2Q_800")) : 2;
            static const int tok5s2qGenOn = getenv("AF3_TOK_5S2Q_GEN") ? atoi(getenv("AF3_TOK_5S2Q_GEN")) : 1;
            static const int tok468On = getenv("AF3_TOK_468") ? atoi(getenv("AF3_TOK_468")) : 1;
            static const int tok468Qt1112On = getenv("AF3_TOK_468_QT1112") ? atoi(getenv("AF3_TOK_468_QT1112")) : 1;
            static const int tok5s3q16On = getenv("AF3_TOK_5S3Q") ? atoi(getenv("AF3_TOK_5S3Q")) : 1;
            static const int tok469_16On = getenv("AF3_TOK_469") ? atoi(getenv("AF3_TOK_469")) : 1;
            static const bool tok5s3q16GenOn = !(getenv("AF3_TOK_5S3Q16_GEN") && !atoi(getenv("AF3_TOK_5S3Q16_GEN")));
            const int qtDiff = (n + 63) / 64, lastDiff = n - (qtDiff - 1) * 64;
            const bool tokTakes16Qg8 =
                (tok468On > 0 && tok468Qt1112On > 0 && tok5s2qOn > 0 && (qtDiff == 11 || qtDiff == 12) && sms >= 128) ||
                (tok5s2qOn > 0 && sms >= 128 && (qtDiff == 16 || (tok5s2q800On >= 2 && qtDiff == 13) || (tok5s2qGenOn > 0 && (qtDiff == 14 || qtDiff == 15 || ((qtDiff == 11 || qtDiff == 12) && lastDiff <= 48))))) ||
                (tok469_16On > 0 && tok5s3q16On > 0 && qtDiff == 19 && sms >= 132) ||
                (tok5s3q16On > 0 && qtDiff >= 20 && qtDiff <= 22 && (lastDiff > 48 || tok5s3q16GenOn) && sms >= 128);
            const bool can16Qg8Base = diff16Qg8Env && tokTakes16Qg8 && !fp8TriHopper() && lfmath::allowApprox2() &&
                tokV256 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !shardedQ && !tok && !qkvOnly && !kqNorm &&
                NS == 5 && heads == 16 && D == 48 && MASK_ALL_ONES && !useO8 &&
                b < (int)tc.bias8.size() && tc.bias8[b] != nullptr &&
                tc.stride8 >= tc.stride && (tc.stride8 & 63) == 0 &&
                tk90::tok16B8Env() && tk90::tokH2EpiOn();
            uint8_t *q8p = nullptr, *g8p = nullptr;
            bool didQg8 = false;
            if (can16Qg8Base) {
              const size_t sz = std::max(sProws, grows) * (size_t)Wd;
              q8p = scratch<uint8_t>("dt.q8_16", sz); zeroOnce(q8p, sz);
              g8p = scratch<uint8_t>("dt.g8_16", sz); zeroOnce(g8p, sz);
            }
            if (p32 && qkv192x256 && sms >= 132 && m192 * 12 <= sms && w256 >= 2 && !(one192 && qkv192_3wg && w192 == 1))
              dgemm90::launchF16Tile192x256_3Wg<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, liveRows);
            else if (p32 && qkv192_3wg && sms >= 132 && w192 <= (af3W192Three() ? 3 : 2) && w192 < w256) {
              if (ws192 && (af3W192Three() ? w192 >= 2 : w192 == 2))
                dgemm90::launchF16Tile192_3WgWsPersist<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, liveRows);
              else
                dgemm90::launchF16Tile192_3Wg<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, liveRows);
            } else if (p32 && ws192x256 && sms >= 132 && w192x256 > 1 && 3 * w192x256 <= 2 * w256)
              dgemm90::launchF16Tile192x256WsPersist<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, liveRows, q8p, g8p, &didQg8);
            else if (p32 && hyb1000 && sms >= 132 && w256 >= 4 && hybW >= 1 && hybW * 12 <= sms && m192 > hybW)
              dgemm90::launchF16TileHyb192_256<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, hybW, m192 - hybW, liveRows, q8p, g8p, &didQg8);
            else
              dgemm90::launchF16Tile256Persist<4, 768>(at(x, C), wkm, at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, p32, liveRows, q8p, g8p, &didQg8);
            if (didQg8) { q8Blk = q8p; q8MustRun = true; g8Blk = g8p; g8MustRun = true; }
            qDone = qkvEarly = true;
          }
          // (opus-55-opt-h100: AF3_DIFF_LT=1 uses cuBLASLt tile=20 persistent 128x128 2x1 cluster on 132-SM Hopper when AF3_QKV_HAND is unset)
          if (!qDone && !getenv("AF3_QKV_HAND") && diffLtOn() && grows > 1024 && grows <= 1408 && C == 768 && Wd == 768) {
            qDone = diffLtF16NN(at(x, C), Wh(wq), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, 20);
          }
          // (opus-55-opt-h100: one wave on the hand kernel - AF3_QKV_HAND=3: 192-wide weight tiles x 192 rows, 16 x 7 = 112
          // CTAs; 4: 256 x 152, 12 x 9 = 108; 5: 256 x 128, 12 x 11 = 132 CTAs on 132 SMs; 0: cuBLAS)
          static const int qkvHand = getenv("AF3_QKV_HAND") ? atoi(getenv("AF3_QKV_HAND")) : (tri90::smCount() >= 132 ? 5 : 3);
          if (!qDone && qkvHand && hopperKernels() && grows > 1024 && grows <= 1408 && C == 768 && Wd == 768) {
            if (qkvHand == 5) { dgemm90::launchF16Ct<4, 128, 4, 1>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1)), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C); qDone = qkvEarly = true; }
            else if (qkvHand == 3 && grows > 1216 && grows <= 1368) { dgemm90::launchF16Ct<3, 192, 4, 1>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1)), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C); qDone = qkvEarly = true; }
            else if (qkvHand == 4 && grows > 1216 && grows <= 1368) { dgemm90::launchF16Ct<4, 152, 4, 1>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd, wRnd(1)), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C); qDone = qkvEarly = true; }
          }
        }
        if (!qDone) linear<T, T>(at(x, C), at(qkvg, 4 * Wd), grows, C, 4 * Wd, wq);
      }
    }
    if (kqNorm && krows) {
      if (Wd == 768)
        kqNormVecK<T, 6><<<dim3((unsigned)krows, 2), std::is_same_v<T, half> ? 96u : 192u, 0, STREAM>>>(at(qkvg, 4 * Wd), W(qBiasKey), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 768);
      else if (Wd == 384)
        kqNormVecK<T, 3><<<dim3((unsigned)krows, 2), 96, 0, STREAM>>>(at(qkvg, 4 * Wd), W(qBiasKey), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 384);
      else if (Wd % 128 == 0 && Wd / 4 <= 1024)
        kqNormVecK<T, 0><<<dim3((unsigned)krows, 2), Wd / 4, 0, STREAM>>>(at(qkvg, 4 * Wd), W(qBiasKey), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
      else
        kqNormK<T><<<dim3((unsigned)krows, 2), 256, 0, STREAM>>>(at(qkvg, 4 * Wd), W(qBiasKey), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
    }
    if (tok) {                  // this rank's k and v of this block into every other rank's, theirs into this one's
      if constexpr (std::is_same_v<T, half>)
        pushKvK<<<blocks((size_t)std::max(held, 1) * (2 * Wd / 8) * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(*kvS[b % 2], n), qkvg, Wd);
      mg::fence();
      if constexpr (std::is_same_v<T, half>)
        inboxKvK<<<blocks((size_t)n * (2 * Wd / 8)), 256, 0, STREAM>>>((const half*)kvS[b % 2]->local, qkvg, n, Wd, tlo, std::min(thi, n));
    }
    if constexpr (std::is_same_v<T, half>) {
      // one fused kernel: the query bias, QK^T, pair bias, mask, online softmax, PV and the gate;
      // the samples are its batch rows, the pair bias shared
      if (tc.pn16 && tc.oneBlock) refreshBlockBias(b, n);
      else if (tc.pn16 && b % perSuper == 0 && b / perSuper >= tc.kept) refreshSuperBlockBias(b / perSuper, n);
      if (shardedQ) { FLASH_QLO = sh::DLO; FLASH_QHI = sh::DLO + sh::DROWS; FLASH_BIAS_ROWS = sh::DROWS; }
      // (a Hopper card's FP8 forms: the attention's output e4m3 at x2 straight out of tok90 - its own instantiation - for an FP8
      // output projection below. 5CAJ is 0.02 A from the exact fold with it; emulated at x0.5 to x8 the same; x16 clips and
      // loses 4.5 pLDDT. AF3_OUT8=0 for the f16 projection)
      tk90::TOK90_VT8 = vtBlk; tk90::TOK90_VT8_SCALE = vtBlkScale; tk90::TOK90_VT8_RAN = false;
      tk90::TOK90_QK8 = qkBlk; tk90::TOK90_QK8_RAN = false;
      tk90::TOK90_BIAS8 = (!shardedQ && b < (int)tc.bias8.size()) ? tc.bias8[b] : nullptr;
      tk90::TOK90_BIAS8_STRIDE = tk90::TOK90_BIAS8 ? tc.stride8 : 0;
      tk90::TOK90_G8 = g8Blk; tk90::TOK90_G8_RAN = false;
      tk90::TOK90_Q8 = q8Blk; tk90::TOK90_Q8_RAN = false;
      o8 = nullptr;
      if (useO8) {
        o8 = scratch<uint8_t>("dt.o8", sProws * Wd);
        zeroOnce(o8, sProws * Wd);
        tk90::TOK90_E8 = o8Sc; tk90::TOK90_RAN = false; tk90::TOK90_V256 = tokV256;
        // (the bias made before the steps - not refreshed by this block: its tiles may be asked for before the wait. Only behind
        // our QKV kernel: behind the library's - 522 tokens - +6 ms on an SXM)
        tk90::TOK90_BIASPRE = qkvEarly && !shardedQ && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        if (qkvOnly) tk90::run<true>(qkvg, tc.biasHalf[b], tc.stride, reinterpret_cast<half*>(o8), n, heads, NS, 1.f / sqrtf((float)D), W(qBiasKey));
        else flashGrid<half>(qkvg, tc.biasHalf[b], tc.stride, nullptr, reinterpret_cast<half*>(o8), n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm ? nullptr : W(qBiasKey));
        tk90::TOK90_E8 = 0.f; tk90::TOK90_BIASPRE = false; tk90::TOK90_V256 = false;
        if (!tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not take the attention it was asked to write e4m3\n"); lfExit(1); }
      } else if (qkvOnly) {
        tk90::TOK90_BIASPRE = qkvEarly && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        tk90::run<true>(qkvg, tc.biasHalf[b], tc.stride, o, n, heads, NS, 1.f / sqrtf((float)D), W(qBiasKey));
        tk90::TOK90_BIASPRE = false;
      } else if (!shardedQ || sh::DROWS) {
        tk90::TOK90_BIASPRE = qkvEarly && !shardedQ && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        tk90::TOK90_V256 = tokV256; tk90::TOK90_RAN = false;
        flashGrid<half>(qkvg, tc.biasHalf[b], tc.stride, MASK_ALL_ONES ? nullptr : maskRows, o, n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm ? nullptr : W(qBiasKey));
        tk90::TOK90_BIASPRE = false; tk90::TOK90_V256 = false;
        if (tokV256 && !tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not take the attention it was asked to run V/256\n"); lfExit(1); }
      }
      tk90::TOK90_VT8 = nullptr; tk90::TOK90_VT8_SCALE = 0.f;
      tk90::TOK90_QK8 = nullptr;
      tk90::TOK90_BIAS8 = nullptr; tk90::TOK90_BIAS8_STRIDE = 0;
      tk90::TOK90_G8 = nullptr;
      tk90::TOK90_Q8 = nullptr;
      if (qkMustRun && !tk90::TOK90_QK8_RAN) { fprintf(stderr, "diffusion: the token attention did not read the e4m3 Q / K it was given (AF3_QKVG8=6, AF3_QK8_EXPAND=0)\n"); lfExit(1); }
      if (vtMustRun && !tk90::TOK90_VT8_RAN) { fprintf(stderr, "diffusion: the token attention did not read the e4m3 V^T it was given (AF3_QKVG8=3)\n"); lfExit(1); }
      if (g8MustRun && !tk90::TOK90_G8_RAN) { fprintf(stderr, "diffusion: the token attention did not read the u8 gate it was given (AF3_TOK_G8)\n"); lfExit(1); }
      if (q8MustRun && !tk90::TOK90_Q8_RAN) { fprintf(stderr, "diffusion: the token attention did not read the e4m3 Q it was given (AF3_DIFF16_QG8)\n"); lfExit(1); }
      FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
      if (shardedQ && !tok) {   // every rank's query rows of o, each sample's
        mg::fence();
        for (int k = 1; k < mg::WORLD; ++k) {     // (from the next rank on: every rank reading one peer at once was 3.6x slower)
          const int r = (mg::RANK + k) % mg::WORLD;
          int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const int rn = sh::storedRows(n, r);
          if (!rn) continue;
          CK(cudaMemcpy2DAsync(o + (size_t)rlo * Wd, (size_t)n * Wd * sizeof(T), (const T*)oS->peer[r] + (size_t)rlo * Wd,
                               (size_t)n * Wd * sizeof(T), (size_t)rn * Wd * sizeof(T), NS, cudaMemcpyDefault, STREAM));
        }
        mg::fence();
      }
    } else {
      if (!kqNorm) addQBiasTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(qkvg, W(qBiasKey), (int)rows, Wd);
      for (int k = 0; k < NS; ++k) {               // the precise path one sample at a time
        T* qk = qkvg + (size_t)k * n * 4 * Wd; T* ok = o + (size_t)k * n * Wd;
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, n, D, &one, qk + Wd, cudaType<T>(), 4 * Wd, D,
           qk, cudaType<T>(), 4 * Wd, D, &zero, logits, CUDA_R_32F, n, pairs, heads, CUBLAS_COMPUTE_32F, algo));
        tokenSoftmaxTK<T><<<(unsigned)(heads * n), 128, 0, STREAM>>>(logits, tc.pairLogits[b], mask, P, n, 1.f / sqrtf((float)D));
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, D, n, n, &one, qk + 2 * Wd, cudaType<T>(), 4 * Wd, D,
           P, cudaType<T>(), n, pairs, &zero, ok, cudaType<T>(), Wd, D, heads, CUBLAS_COMPUTE_32F, algo));
      }
      gateTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(o, qkvg, (int)rows, Wd);
    }
    // (chai has no gating query: its zero weights gate by exactly 0.5, undone here)
    bool attLnDone = false;
    bool attResFused = false;
    int attY8Fmt = 0;
    if (grows && o8) {
      if constexpr (std::is_same_v<T, half>) {
        const half* wo = Wh(B + ".Transition2");
        if (dgemm90::useFp8OutZy((int)grows, Wd, C, att)) {
          static std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> packed8P32;
          static const bool hookP32 = (FORGET_HOOKS.push_back([] { packed8P32.clear(); }), true);
          (void)hookP32;
          const int dropOD = tri90::w8DropOD((int)krows), trO = covTrim("dto.", b, Wd, w8TrimDiff());
          const int cvO = covHas("dto.", b, Wd) ? 64 : 0;
          auto getO8 = [&](int tr) -> std::pair<uint8_t*, float>& {
            auto& e8 = packed8P32[std::make_pair(wo, dropOD * 4 + tr + cvO)];
            if (!e8.first) {
              PackStreamScope ps;
              const half* km = dgemm90::kMajorPerm32(wo, Wd, C);
              const size_t e = (size_t)Wd * C;
              const float mx = tri90::absMaxHCapSafe(km, e);
              e8.second = mx > 0 ? exp2f(floorf(log2f(tri90::w8Top(dropOD) / mx))) : 1.f;
              e8.first = tri90_wpool8(e);
              CovTmp cv; const half* const cw = covRound(cv, "dto.", b, km, 1, Wd, Wd, C, e8.second, tr, ps.st); packMark();
              tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, ps.st>>>(cw, e8.first, e8.second, e, tr);
            }
            return e8;
          };
          if (const int lt = w8TrimDiffPrimeLate(trO); lt >= 0) (void)getO8(lt);
          auto& w8 = getO8(trO);
          const float outAlpha = (ADA_RAW ? 2.f : 1.f) / (o8Sc * w8.second);
          static const bool up8OnChk = fp8TriHopper() && !(getenv("AF3_UP8") && !atoi(getenv("AF3_UP8")));
          if (fuseZyRes && up8OnChk && DT_ACT_F16 && DT_ACT_BF16 && !tok && !noResidual && !ADA_RAW && C == 768 &&
              krows == 5 * n && krows >= 64 && (ldr & 7) == 0 && (ldn & 7) == 0 &&
              (((uintptr_t)DT_ACT_BF16 | (uintptr_t)z) & 15u) == 0) {
            dgemm90::FuseResP fr{reinterpret_cast<half*>(DT_ACT_BF16), z, dtOffPtr, (int)ldr, n, (int)krows, aPropFuse};
            attResFused = dgemm90::runFp8OutZyFuseRes(o8, w8.first, att, (int)grows, outAlpha, fr);
          }
          if (!attResFused) {
            if (diffY8Fmt8 && up8OnChk && DT_ACT_F16 && DT_ACT_BF16 && !tok && !noResidual && !ADA_RAW && C == 768 &&
                krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                (((uintptr_t)DT_ACT_BF16 | (uintptr_t)att | (uintptr_t)z | (uintptr_t)(g + 2 * C)) & 15u) == 0 &&
                dgemm90::runFp8ZyY8<768>(o8, w8.first, att, (int)grows, outAlpha, (int)krows, diffY8Fmt8))
              attY8Fmt = diffY8Fmt8;
            else
              dgemm90::runFp8OutZy(o8, w8.first, att, (int)grows, outAlpha, (int)krows);
          }
        } else {
          static std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
          static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
          (void)hook;
          const int trO = covTrim("dto.", b, Wd, w8TrimDiff());
          const int cvOf = covHas("dto.", b, Wd) ? 16 : 0;
          auto getO8f = [&](int tr) -> std::pair<uint8_t*, float>& {
            auto& e8 = packed8[std::make_pair(wo, tr + cvOf)];
            if (!e8.first) {                                   // [C (n)][Wd (k)] e4m3 at a power of two
              PackStreamScope ps;
              const half* km = ptc::kMajor(wo, Wd, C);
              const size_t e = (size_t)Wd * C;
              const float mx = tri90::absMaxHCapSafe(km, e);
              e8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
              e8.first = tri90_wpool8(e);
              CovTmp cv; const half* const cw = covRound(cv, "dto.", b, km, 1, Wd, Wd, C, e8.second, tr, ps.st); packMark();
              tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, ps.st>>>(cw, e8.first, e8.second, e, tr);
            }
            return e8;
          };
          if (const int lt = w8TrimDiffPrimeLate(trO); lt >= 0) (void)getO8f(lt);
          auto& w8 = getO8f(trO);
          const float outAlpha = (ADA_RAW ? 2.f : 1.f) / (o8Sc * w8.second);
          if (dgemm90::useFp8Out((int)grows, Wd, C))
            dgemm90::runFp8Out(o8, w8.first, att, (int)grows, outAlpha);
          else
            fp8GemmTN(C, (int)grows, Wd, outAlpha, w8.first, Wd, 0, o8, Wd, 0, att, C, 0, 1, CUDA_R_16F);
        }
      }
    } else if (grows) {
      bool oDone = false;
      if constexpr (std::is_same_v<T, half>) {
        if (!tok && !noResidual && C == 768 && krows > 0 && (size_t)krows <= grows && ctln90::use(krows, Wd) && !fp8TriHopper()) {
          ctln90::run(at(o, Wd), ptc::kMajor(Wh(B + ".Transition2"), Wd, C, wRnd(2)), krows, Wd, at(act, C), at(z, ldr), ldr,
                      at(g + 2 * C, ldn), at(g + 3 * C, ldn), ldn, at(tn, C), n);
          oDone = attLnDone = true;
        }
        if (!oDone && !tok && !ADA_RAW && hopperKernels() && (dgemm90::stageMask() & 8) && Wd == 768 && C == 768 && dgemm90::useCt400((int)grows)) {
          dgemm90::launchF16Ct<2, 96, 6, 1, 768>(at(o, Wd), ptc::kMajor(Wh(B + ".Transition2"), Wd, C, wRnd(2)), at(att, C), (int)grows, C, Wd);
          oDone = true;
        }
        if (!oDone && !tok && !ADA_RAW && dgemm90::useF16OutZy((int)grows, Wd, C, at(att, C))) {
          const half* wPerm = dgemm90::kMajorPerm32(Wh(B + ".Transition2"), Wd, C, wRnd(2));
          if (fuseZyRes && !fp8TriHopper() && DT_ACT_F16 && DT_ACT_BF16 && !noResidual && C == 768 &&
              krows == 5 * n && krows >= 64 && (ldr & 7) == 0 && (ldn & 7) == 0 &&
              (((uintptr_t)DT_ACT_BF16 | (uintptr_t)at(z, ldr) | (uintptr_t)at(tn, C)) & 15u) == 0) {
            dgemm90::FuseResP fr{reinterpret_cast<half*>(DT_ACT_BF16), at(z, ldr), dtOffPtr, (int)ldr, n, (int)krows, aPropFuse};
            attResFused = dgemm90::runF16OutZyFuseRes(at(o, Wd), wPerm, at(att, C), (int)grows, fr);
          }
          if (!attResFused) {
            if (diffY8Fmt16 && !fp8TriHopper() && DT_ACT_F16 && DT_ACT_BF16 && !noResidual && C == 768 &&
                krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                (((uintptr_t)DT_ACT_BF16 | (uintptr_t)at(att, C) | (uintptr_t)at(z, ldr) | (uintptr_t)at(tn, C)) & 15u) == 0 &&
                dgemm90::runF16ZyY8<768>(at(o, Wd), wPerm, at(att, C), (int)grows, (!tok && mg::WORLD == 1) ? (int)rows : (int)grows, diffY8Fmt16))
              attY8Fmt = diffY8Fmt16;
            else
              dgemm90::runF16OutZy(at(o, Wd), wPerm, at(att, C), (int)grows, (!tok && mg::WORLD == 1) ? (int)rows : (int)grows);
          }
          oDone = true;
        }
        if (!oDone && !tok && !ADA_RAW && dgemm90::useF16Out((int)grows, Wd, C)) {
          dgemm90::runF16Out(at(o, Wd), ptc::kMajor(Wh(B + ".Transition2"), Wd, C, wRnd(2)), at(att, C), (int)grows);
          oDone = true;
        }
        if (!oDone && !tok && !ADA_RAW && diffLtOn() && grows > 1536 && Wd == 768 && C == 768) {
          oDone = diffLtF16NN(at(o, Wd), Wh(B + ".Transition2"), at(att, C), (int)grows, C, Wd, 20);
        }
      }
      if (!oDone) linear<T, T>(at(o, Wd), at(att, C), grows, Wd, C, B + ".Transition2", false, 0.f, ADA_RAW ? 2.f : 1.f);
    }
    bool up; std::string w1 = upGatedTransition1(B, C, I, up);
    // Chai-1 has large SwiGLU outliers on long inputs. At x4, e4m3 clips above 112. Use x1/4 (range to 1792)
    // for both producers and undo it in the down projection. ADA_RAW follows the current model.
    const float downScale = (ADA_RAW ? 0.25f : 4.f) * (ADA_RAW ? 1.f : exp2f(-(float)diffH8Sh()));
    // (a Hopper card's FP8 forms: the up projection an e4m3 GEMM too - the adaptive LayerNorm writes its output e4m3 at x16 into
    // bytes of its own, the weight e4m3. Emulated: 5CAJ 0.01 A from the exact fold at the same seed, dev/af3.md)
    bool up8 = false, upSw90Done = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8TriHopper() && !(getenv("AF3_UP8") && !atoi(getenv("AF3_UP8")));
      static const bool dOn = fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")));
      static const bool fuseOn = !(getenv("AF3_UPSW90") && !atoi(getenv("AF3_UPSW90")));
      if (on && !tok && !noResidual && C == 768 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0) {
        uint8_t* tn8 = scratch<uint8_t>("dt.tn8", sProws * C);
        zeroOnce(tn8, sProws * C);
        const float x8ScU = !ADA_RAW ? exp2f(4.f - (float)diffX8Sh()) : 16.f;
        ADALN_E8 = x8ScU;
        if (attResFused) {
          launchAdaLnNoRes<true>(pdl8Fuse, reinterpret_cast<const half*>(DT_ACT_BF16), g + 2 * C, g + 3 * C,
                                 (int)ldn, reinterpret_cast<half*>(tn8), n, ADALN_E8, aPropFuse);
        } else {
          ADALN_Y8 = attY8Fmt; attY8Fmt = 0;
          gatedAddAdaLn<T>(act, att, z, ldr, g + 2 * C, g + 3 * C, ldn, reinterpret_cast<T*>(tn8), krows, C, n, false);
          if (ADALN_Y8) { fprintf(stderr, "AF3_DIFF_Y8: gatedAddAdaLn (up8) did not consume ADALN_Y8\n"); lfExit(1); }
        }
        ADALN_E8 = 0.f;
        if (!up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I)) {
          const int pm = upsw90::packMode8((int)krows, C, I, gated, true);
          const int dropU = (pm == 3) ? tri90::w8DropUp((int)krows) : 0;
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 2, pm, dropU, -1, b);
          upsw90::run(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (x8ScU * wUp.second), downScale, true, pm);
          upSw90Done = true;
        } else if (up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I) && !(getenv("AF3_UPSW3") && !atoi(getenv("AF3_UPSW3")))) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 3);
          upsw90::run3(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (x8ScU * wUp.second), downScale);
          upSw90Done = true;
        } else {
          const int N = up ? 3 * I : 2 * I;
          static std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
          static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
          (void)hook;
          const half* wu = Wh(w1);
          const int covU = up ? -1 : b, trU = covTrim("dtu.", covU, C, w8TrimDiff());
          const int cvUf = covHas("dtu.", covU, C) ? 16 : 0;
          auto getU8f = [&](int tr) -> std::pair<uint8_t*, float>& {
            auto& e8 = packed8[std::make_pair(wu, tr + cvUf)];
            if (!e8.first) {                                   // [N (n)][C (k)] e4m3 at a power of two
              const half* km = ptc::kMajor(wu, C, N);
              const size_t e = (size_t)N * C;
              const float mx = tri90::absMaxH(km, e);
              e8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
              e8.first = tri90_wpool8(e);
              CovTmp cv; const half* const cw = covRound(cv, "dtu.", covU, km, 1, C, C, N, e8.second, tr, STREAM); packMark();
              tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(cw, e8.first, e8.second, e, tr);
            }
            return e8;
          };
          if (const int lt = w8TrimDiffPrimeLate(trU); lt >= 0) (void)getU8f(lt);
          auto& w8 = getU8f(trU);
          fp8GemmTN(N, (int)grows, C, 1.f / (x8ScU * w8.second), w8.first, C, 0, tn8, C, 0, wide, N, 0, 1, CUDA_R_16F);
        }
        up8 = true;
      }
    }
    if (krows && !noResidual && !up8 && !attLnDone) {
      bool done16 = false;
      if constexpr (std::is_same_v<T, half>) {
        if (attResFused) {
          launchAdaLnNoRes<false>(!fp8TriHopper() || pdl8Fuse, reinterpret_cast<const half*>(DT_ACT_BF16), at(g + 2 * C, ldn), at(g + 3 * C, ldn),
                                  (int)ldn, at(tn, C), n, 0.f, aPropFuse);
          done16 = true;
        }
      }
      if (!done16) {
        ADALN_Y8 = attY8Fmt; attY8Fmt = 0;
        gatedAddAdaLn<T>(at(act, C), at(att, C), at(z, ldr), ldr, at(g + 2 * C, ldn), at(g + 3 * C, ldn), ldn, at(tn, C), krows, C, n, false);
        if (ADALN_Y8) { fprintf(stderr, "AF3_DIFF_Y8: gatedAddAdaLn (16a2) did not consume ADALN_Y8\n"); lfExit(1); }
      } else if (attY8Fmt) {
        fprintf(stderr, "AF3_DIFF_Y8: skipped 16a2 consumer with attY8Fmt=%d\n", attY8Fmt); lfExit(1);
      }
    }
    Side side = bfork ? Side(sideStream().ev[2], sideStream().ev[3]) : Side();      // (joined at the end of the block)
    if (grows) {
      bool upSwF16Done = false;
      if constexpr (std::is_same_v<T, half>) {
        if (nr8) {
          const int pm = upsw90::packMode8((int)krows, C, I, gated, !bfork);
          // (the forked form - DT_FORK is on only inside a capture - picks another pack of the same weight. A pack made inside a
          //  capture measures the weight's range with a sync, which a capture cannot do: make both packs on the eager step)
          if (!capturingNow()) {
            const int pmOther = upsw90::packMode8((int)krows, C, I, gated, bfork);
            if (pmOther != pm) (void)upsw90::packUpW8(Wh(w1), C, I, 2, pmOther, (pmOther == 3) ? tri90::w8DropUp((int)krows) : 0);
          }
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 2, pm, (pm == 3) ? tri90::w8DropUp((int)krows) : 0);
          upsw90::run(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (16.f * wUp.second), downScale, !bfork, pm);
          up8 = upSw90Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   !(fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")))) &&
                   upsw90::useF16((int)grows, C, I)) {
          const bool p32 = !up && upsw90::use256F16((int)grows, I, at(gated, I));
          const half* wUp = upsw90::packUpW16(Wh(w1), C, I, up ? 3 : 2, p32, wRnd(8));
          if (up) upsw90::runF16_3(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          else    upsw90::runF16(at(tn, C), wUp, at(gated, I), (int)grows, C, I, p32);
          upSwF16Done = true;
        }
      }
      if (!up8 && !upSwF16Done) linear<T, T>(at(tn, C), at(wide, (size_t)(up ? 3 : 2) * I), grows, C, up ? 3 * I : 2 * I, w1);
      // (a Hopper card's FP8 forms: the down projection an e4m3 GEMM - the gated activation written e4m3 by the SwiGLU, the
      // weight e4m3. Emulated, both are free in the fold - 5CAJ 0.00-0.02 A from the exact one at the same seed, dev/af3.md - and
      // cuBLASLt's FP8 GEMM is ~1 us a call ahead of the f16 one at these shapes)
      bool down8 = false;
      if constexpr (std::is_same_v<T, half>) {
        static const bool on = fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")));
        if (on && !tok && I == 1536 && krows >= 64) {      // (the padded rows past krows: bytes nobody reads the products of)
          if (!upSw90Done) {
            SWIGLU_E8 = downScale;
            swiglu<T>(wide, gated, krows, I, up);
            SWIGLU_E8 = 0.f;
          }
          const half* w2 = Wh(B + ".ffwTransition2");
          if (dgemm90::useFp8DownZy((int)grows, I, C, proj)) {
            static std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> packed8P32;
            static const bool hookP32 = (FORGET_HOOKS.push_back([] { packed8P32.clear(); }), true);
            (void)hookP32;
            const int dropOD = tri90::w8DropOD((int)krows), trD = covTrim("dtd.", b, I, w8TrimDiff());
            const int cvD = covHas("dtd.", b, I) ? 64 : 0;
            auto getD8 = [&](int tr) -> std::pair<uint8_t*, float>& {
              auto& e8 = packed8P32[std::make_pair(w2, dropOD * 4 + tr + cvD)];
              if (!e8.first) {
                PackStreamScope ps;
                const half* km = dgemm90::kMajorPerm32(w2, I, C);
                const size_t e = (size_t)I * C;
                const float mx = tri90::absMaxHCapSafe(km, e);
                e8.second = mx > 0 ? exp2f(floorf(log2f(tri90::w8Top(dropOD) / mx))) : 1.f;
                e8.first = tri90_wpool8(e);
                CovTmp cv; const half* const cw = covRound(cv, "dtd.", b, km, 1, I, I, C, e8.second, tr, ps.st); packMark();
                tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, ps.st>>>(cw, e8.first, e8.second, e, tr);
              }
              return e8;
            };
            if (const int lt = w8TrimDiffPrimeLate(trD); lt >= 0) (void)getD8(lt);
            auto& w8 = getD8(trD);
            const float downAlpha = 1.f / (downScale * w8.second);
            if (fuseZyRes && !qkWinBlkEdge(b) && b + 1 < tc.nblocks && qkvg8 && DT_ACT_F16 && DT_ACT_BF16 && !tok && !noResidual && !ADA_RAW &&
                C == 768 && krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                (((uintptr_t)DT_ACT_BF16 | (uintptr_t)(z + C)) & 15u) == 0) {
              dgemm90::FuseResP fr{reinterpret_cast<half*>(DT_ACT_BF16), z + C, dtOffPtr, (int)ldr, n, (int)krows, aPropFuse};
              prevResFused = dgemm90::runFp8DownZyFuseRes(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha, fr);
            }
            if (!prevResFused) {
              if (diffY8Fmt8 && !qkWinBlkEdge(b) && b + 1 < tc.nblocks && qkvg8 && !vg8 && DT_ACT_F16 && DT_ACT_BF16 &&
                  !tok && !noResidual && !ADA_RAW && C == 768 && krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                  (((uintptr_t)DT_ACT_BF16 | (uintptr_t)proj | (uintptr_t)(z + C)) & 15u) == 0 &&
                  dgemm90::runFp8ZyY8<1536>(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha, (int)krows, diffY8Fmt8))
                projY8Fmt = diffY8Fmt8;
              else
                dgemm90::runFp8DownZy(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha, (int)krows);
            }
          } else {
            static std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
            static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
            (void)hook;
            const int trD = covTrim("dtd.", b, I, w8TrimDiff());
            const int cvDf = covHas("dtd.", b, I) ? 16 : 0;
            auto getD8f = [&](int tr) -> std::pair<uint8_t*, float>& {
              auto& e8 = packed8[std::make_pair(w2, tr + cvDf)];
              if (!e8.first) {                                   // [C (n)][I (k)] e4m3 at a power of two
                PackStreamScope ps;
                const half* km = ptc::kMajor(w2, I, C);
                const size_t e = (size_t)I * C;
                const float mx = tri90::absMaxHCapSafe(km, e);
                e8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
                e8.first = tri90_wpool8(e);
                CovTmp cv; const half* const cw = covRound(cv, "dtd.", b, km, 1, I, I, C, e8.second, tr, ps.st); packMark();
                tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, ps.st>>>(cw, e8.first, e8.second, e, tr);
              }
              return e8;
            };
            if (const int lt = w8TrimDiffPrimeLate(trD); lt >= 0) (void)getD8f(lt);
            auto& w8 = getD8f(trD);
            const float downAlpha = 1.f / (downScale * w8.second);
            if (dgemm90::useFp8Down((int)grows, I, C))
              dgemm90::runFp8Down(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
            else
              fp8GemmTN(C, (int)grows, I, downAlpha, w8.first, I, 0, gated, I, 0, proj, C, 0, 1, CUDA_R_16F);
          }
          down8 = true;
        }
      }
      prevFused = false;
      if (!down8) {
        if (!upSwF16Done) swiglu<T>(at(wide, (size_t)(up ? 3 : 2) * I), at(gated, I), krows, I, up);
        bool dDone = false;
        if constexpr (std::is_same_v<T, half>) {
          static const bool downOn = getenv("AF3_CTLN") && atoi(getenv("AF3_CTLN")) >= 2;   // (the down projection too: 48-row tiles stream 590 KB of weights a CTA - L2-bound, slower)
          if (downOn && attLnDone && ctln90::use(krows, I)) {      // this block's transition residual and the next block's first LN
            const bool last = b + 1 == tc.nblocks;
            const T* gN = gNorm + (size_t)(b + 1) * 4 * C;
            ctln90::run(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), krows, I, at(act, C), at(z + C, ldr), ldr,
                        last ? nullptr : at(gN, ldn), last ? nullptr : at(gN + C, ldn), ldn, last ? nullptr : at(x, C), n);
            dDone = prevFused = true;
          }
        }
        if constexpr (std::is_same_v<T, half>) {
          // (opus-55-opt-h100) the down projection on the hand f16 kernel: 128-row tiles (11 x 12 = 132 CTAs on 132 SMs),
          // or 152-row tiles (9 x 12 = 108 CTAs on 114 SMs). AF3_DOWN152=0: cuBLAS
          static const int down152 = getenv("AF3_DOWN152") ? atoi(getenv("AF3_DOWN152")) : 6;
          if (!dDone && down152 && hopperKernels() && I == 1536 && C == 768 && dgemm90::useCt400((int)grows)) {
            dgemm90::launchF16Ct<2, 96, 6, 1, 1536>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
            dDone = true;
          }
          if (!dDone && down152 && hopperKernels() && dgemm90::useF16DownZy((int)grows, I, C, at(proj, C))) {
            const half* wPerm = dgemm90::kMajorPerm32(Wh(B + ".ffwTransition2"), I, C, wRnd(4));
            if (fuseZyRes && !fp8TriHopper() && b + 1 < tc.nblocks && DT_ACT_F16 && DT_ACT_BF16 && !tok && !noResidual && !ADA_RAW &&
                C == 768 && krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                (((uintptr_t)DT_ACT_BF16 | (uintptr_t)at(z + C, ldr) | (uintptr_t)at(x, C)) & 15u) == 0) {
              dgemm90::FuseResP fr{reinterpret_cast<half*>(DT_ACT_BF16), at(z + C, ldr), dtOffPtr, (int)ldr, n, (int)krows, aPropFuse};
              prevResFused = dgemm90::runF16DownZyFuseRes(at(gated, I), wPerm, at(proj, C), (int)grows, fr);
            }
            if (!prevResFused) {
              if (diffY8Fmt16 && !fp8TriHopper() && b + 1 < tc.nblocks && DT_ACT_F16 && DT_ACT_BF16 && !tok && !noResidual && !ADA_RAW &&
                  C == 768 && krows == 5 * n && (ldr & 7) == 0 && (ldn & 7) == 0 &&
                  (((uintptr_t)DT_ACT_BF16 | (uintptr_t)at(proj, C) | (uintptr_t)at(z + C, ldr) | (uintptr_t)at(x, C)) & 15u) == 0 &&
                  dgemm90::runF16ZyY8<1536>(at(gated, I), wPerm, at(proj, C), (int)grows, (!tok && mg::WORLD == 1) ? (int)rows : (int)grows, diffY8Fmt16))
                projY8Fmt = diffY8Fmt16;
              else
                dgemm90::runF16DownZy(at(gated, I), wPerm, at(proj, C), (int)grows, (!tok && mg::WORLD == 1) ? (int)rows : (int)grows);
            }
            dDone = true;
          }
          if (!dDone && down152 && hopperKernels() && grows > 1024 && grows <= 1408 && C == 768 && I % 64 == 0) {
            if (dgemm90::useBm128()) {
              static const int downSt = getenv("AF3_DOWN_ST") ? atoi(getenv("AF3_DOWN_ST")) : 8;
              if (downSt == 8 && I == 1536)
                dgemm90::launchF16Ct<1, 128, 8, 1, 1536>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
              else
                dgemm90::launchF16Ct<1, 128, 6, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
              dDone = true;
            } else if (grows > 1216 && grows <= 1368) {
              if (down152 == 6) dgemm90::launchF16Ct<1, 152, 6, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
              else dgemm90::launchF16Ct<1, 152, 5, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
              dDone = true;
            }
          }
          if (!dDone && down152 && hopperKernels() && C == 768 && I == 1536 && dgemm90::use522Ct((int)grows)) {
            dgemm90::launchF16Ct<2, 128, 5, 1, 1536>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C, wRnd(4)), at(proj, C), (int)grows, C, I);
            dDone = true;
          }
          if (!dDone && diffLtOn() && grows > 1536 && C == 768 && I == 1536) {
            dDone = diffLtF16NN(at(gated, I), Wh(B + ".ffwTransition2"), at(proj, C), (int)grows, C, I, 20);
          }
        }
        if (!dDone) linear<T, T>(at(gated, I), at(proj, C), grows, I, C, B + ".ffwTransition2");
      }
    }
  }
  // the last block's transition residual
  if (krows && !prevFused) {
    const T* zLastAtt = gRaw + (size_t)(tc.nblocks - 1) * 2 * C;
    const T* zLast = zLastAtt + C;
    size_t gw = (C & 3) == 0 && (ldr & 3) == 0 && (size_t)krows * C < (1ull << 32) ? ((size_t)krows * C) >> 2 : (size_t)krows * C;
    if (noResidual)
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(at(act, C), at(att, C), at(zLastAtt, ldr),
                                                          ldr, krows, C, n, at(proj, C), at(zLast, ldr));
    else if (std::is_same_v<T, half> && DT_DEFER_LAST && !tok && C == 768)
      DT_LAST_RES = { reinterpret_cast<const half*>(proj), reinterpret_cast<const half*>(zLast), (int)ldr, n, true, DT_ACT_BF16, DT_ACT_F16 };
    else
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(at(act, C), at(proj, C), at(zLast, ldr),
                                                          ldr, krows, C, n);
  }
  DT_ACT_BF16 = nullptr; DT_ACT_F16 = false;
  if (tok) {                    // every rank's rows of the output, for the decoder
    mg::Shared& aS = mg::shared("sh.dt.act", (size_t)n * C * 4);
    // (this rank's rows pushed into every other rank's buffer, then every other rank's read from this one's own)
    if (held) pushRowsF32K<<<blocks((size_t)held * C * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(aS, n), act, (size_t)C);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)aS.local; }
    gatherActK<<<blocks((size_t)n * (C / 4)), 256, 0, STREAM>>>(pa, act, n, C);
    mg::fence();                // (no rank rewrites its rows before every other has read them)
  }
}

// (opus-55-opt-h100) the decoder's entry in f16: the transformer's last transition residual (deferred here from
// diffusionTransformer), the output LayerNorm and its f16 rows in one pass - the residual itself is never read again (the
// f32 LN ran in place over it) - then the token projection as an f16 GEMM in place of TF32 + split-K. AF3_DEC16=0: off
// (DtLastRes, DT_LAST_RES, DT_DEFER_LAST: beside LF_DT_OFF)
inline bool dec16On() { static const bool on = !(getenv("AF3_DEC16") && !atoi(getenv("AF3_DEC16"))); return on; }
template <bool ADD, bool ACT_BF16 = false, bool ACT_F16 = false>
__global__ void __launch_bounds__(256) addLnHalf768K(const float* __restrict__ x, const half* __restrict__ y, const half* gate, int ld,
                                                     int period, size_t rows, const float* __restrict__ scale,
                                                     const float* __restrict__ offset, half* __restrict__ out) {
  if (ADD) { const unsigned long long oR = LF_DT_OFF[1]; if (oR) gate += oR; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  size_t r, pr;
  if constexpr (ADD) {
    pr = (size_t)blockIdx.y * 8 + warp;
    if (pr >= (size_t)period) return;
    r = (size_t)blockIdx.x * (size_t)period + pr;
    if (r >= rows) return;
  } else {
    r = (size_t)blockIdx.x * 8 + warp;
    if (r >= rows) return;
    pr = 0;
  }
  float4 v[6];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = i * 128 + lane * 4;
    if constexpr (ACT_F16) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(x) + r * 768 + c);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      v[i] = make_float4(f0.x * 64.f, f0.y * 64.f, f1.x * 64.f, f1.y * 64.f);
    } else if constexpr (ACT_BF16) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + r * 768 + c);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      v[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      v[i] = *reinterpret_cast<const float4*>(x + r * 768 + c);
    }
    if (ADD) {
      const float4 yv = load4(y + r * 768 + c), gv = load4(gate + pr * ld + c);
      v[i].x += yv.x * sigmH(gv.x); v[i].y += yv.y * sigmH(gv.y); v[i].z += yv.z * sigmH(gv.z); v[i].w += yv.w * sigmH(gv.w);
    }
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / 768.f);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
    q += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  const float inv = rsqrtf(q * (1.f / 768.f) + 1e-5f);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = i * 128 + lane * 4;
    const float4 sc = *reinterpret_cast<const float4*>(scale + c);
    const float4 of = offset ? *reinterpret_cast<const float4*>(offset + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    __half2 h0 = __floats2half2_rn(v[i].x * inv * sc.x + of.x, v[i].y * inv * sc.y + of.y);
    __half2 h1 = __floats2half2_rn(v[i].z * inv * sc.z + of.z, v[i].w * inv * sc.w + of.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out + r * 768 + c) = u;
  }
}
template <bool ADD, bool ACT_BF16 = false, bool ACT_F16 = false>
__global__ void __launch_bounds__(256)
tomaUnmergeAddLnHalf768K(const float* __restrict__ actFull, const float* __restrict__ actM,
                         const float* __restrict__ actM0, const int* __restrict__ tok2m,
                         const half* __restrict__ y, const half* gate, int ld,
                         int n, int nm, int ns, const float* __restrict__ scale,
                         const float* __restrict__ offset, half* __restrict__ out) {
  if constexpr (ADD) { const unsigned long long oR = LF_DT_OFF[1]; if (oR) gate += oR; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int s = (int)blockIdx.x;
  const int i = (int)blockIdx.y * 8 + warp;
  if (s >= ns || i >= n) return;
  const int m = tok2m[i];
  const size_t rFull = (size_t)s * n + i;
  const size_t rM = (size_t)s * nm + m;
  float4 v[6];
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int c = k * 128 + lane * 4;
    const float4 base = *reinterpret_cast<const float4*>(actFull + rFull * 768 + c);
    const float4 m0v  = *reinterpret_cast<const float4*>(actM0 + rM * 768 + c);
    float4 mv;
    if constexpr (ACT_F16) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(actM) + rM * 768 + c);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      mv = make_float4(f0.x * 64.f, f0.y * 64.f, f1.x * 64.f, f1.y * 64.f);
    } else if constexpr (ACT_BF16) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(actM) + rM * 768 + c);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      mv = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      mv = *reinterpret_cast<const float4*>(actM + rM * 768 + c);
    }
    if constexpr (ADD) {
      const float4 yv = load4(y + rM * 768 + c), gv = load4(gate + (size_t)m * ld + c);
      mv.x += yv.x * sigmH(gv.x); mv.y += yv.y * sigmH(gv.y); mv.z += yv.z * sigmH(gv.z); mv.w += yv.w * sigmH(gv.w);
    }
    v[k] = make_float4(base.x + (mv.x - m0v.x), base.y + (mv.y - m0v.y),
                       base.z + (mv.z - m0v.z), base.w + (mv.w - m0v.w));
    sum += (v[k].x + v[k].y) + (v[k].z + v[k].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / 768.f);
  float q = 0.f;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    v[k].x -= mean; v[k].y -= mean; v[k].z -= mean; v[k].w -= mean;
    q += (v[k].x * v[k].x + v[k].y * v[k].y) + (v[k].z * v[k].z + v[k].w * v[k].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  const float inv = rsqrtf(q * (1.f / 768.f) + 1e-5f);
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int c = k * 128 + lane * 4;
    const float4 sc = *reinterpret_cast<const float4*>(scale + c);
    const float4 of = offset ? *reinterpret_cast<const float4*>(offset + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    __half2 h0 = __floats2half2_rn(v[k].x * inv * sc.x + of.x, v[k].y * inv * sc.y + of.y);
    __half2 h1 = __floats2half2_rn(v[k].z * inv * sc.z + of.z, v[k].w * inv * sc.w + of.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out + rFull * 768 + c) = u;
  }
}

// ---------------------------------------------------------------- the decoder

// act[q] = (t2q.mask[q] ? proj[token of t2q.idx[q]] : 0) + skip[q], times the query's mask - what
// broadcastTokensK, convert(t2q, ...) and addSkipMaskK computed in three passes
// Sample-swizzled 2D PDL fast path for AF3 broadcastSkip (C=128, !RAW, xq/xk pre-norm, !chained):
// grid=(NS, (q1+7)/8) shares s1/h1/s2/h2/idx/gmask/qMask across all NS samples in L2, preloads step-invariant inputs +
// encoder skip before PDL_WAIT(), fires PDL_TRIGGER() for downstream atomQkv90LnTK TMA weight loads, and uses 1-pass LN.
template <class TO, bool SKIP16 = false>
__global__ void __launch_bounds__(256, 6)
broadcastSkip2DK(const float* __restrict__ proj, const int* __restrict__ idx, const float* __restrict__ gmask,
                 const float* __restrict__ skip, const float* __restrict__ qMask, float* __restrict__ act,
                 size_t q1, int tokens, int dense,
                 const float* __restrict__ s1, const float* __restrict__ h1,
                 const float* __restrict__ s2, const float* __restrict__ h2,
                 TO* __restrict__ xq, TO* __restrict__ xk, const half* __restrict__ skip16 = nullptr) {
  const size_t k = (size_t)blockIdx.x;
  const size_t gq = (size_t)blockIdx.y * 8 + (size_t)(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, c = lane << 2;
  const bool ok = gq < q1;
  float gm = 0.f, qm = 0.f;
  unsigned tok = 0u;
  float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), a = sk, b = sk, c2 = sk, d = sk;
  const size_t outOff = (k * q1 + gq) * 128 + c;
  if (ok) {
    gm = __ldg(gmask + gq);
    if (gm != 0.f) {
      const unsigned raw = (unsigned)__ldg(idx + gq);
      tok = dense == 24 ? (raw / 24u) : (raw / (unsigned)dense);
    }
    if constexpr (SKIP16) {
      const uint2 skH = __ldg(reinterpret_cast<const uint2*>(skip16 + outOff));
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&skH.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&skH.y));
      sk = make_float4(s01.x, s01.y, s23.x, s23.y);
    } else {
      sk = __ldg(reinterpret_cast<const float4*>(skip + outOff));
    }
    qm = __ldg(qMask + gq);
    const size_t kb = gq * 128 + c;
    a  = __ldg(reinterpret_cast<const float4*>(s1 + kb));
    b  = __ldg(reinterpret_cast<const float4*>(h1 + kb));
    c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb));
    d  = __ldg(reinterpret_cast<const float4*>(h2 + kb));
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (!ok) return;
  const float4 v = (gm != 0.f)
      ? __ldg(reinterpret_cast<const float4*>(proj + ((size_t)tok + k * (size_t)tokens) * 128 + c))
      : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 act4 = make_float4((v.x + sk.x) * qm, (v.y + sk.y) * qm, (v.z + sk.z) * qm, (v.w + sk.w) * qm);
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
__global__ void broadcastSkipK(const float* __restrict__ proj, const int* __restrict__ idx, const float* __restrict__ gmask,
                               const float* __restrict__ skip, const float* __restrict__ qMask, float* __restrict__ act,
                               size_t rows, int C, size_t q1, int tokens, int dense,
                               const float* __restrict__ s1 = nullptr, const float* __restrict__ h1 = nullptr,
                               const float* __restrict__ s2 = nullptr, const float* __restrict__ h2 = nullptr,
                               TO* __restrict__ xq = nullptr, TO* __restrict__ xk = nullptr, bool chained = false,
                               const float* __restrict__ s3 = nullptr, const float* __restrict__ h3 = nullptr, TO* __restrict__ tn = nullptr,
                               const half* __restrict__ skip16 = nullptr) {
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
    const unsigned tok = dense == 24 ? ((unsigned)__ldg(idx + gq) / 24u) : ((unsigned)__ldg(idx + gq) / (unsigned)dense);
    float4 v = __ldg(gmask + gq) != 0 ? __ldg(reinterpret_cast<const float4*>(proj + ((size_t)tok + k * tokens) * C + c))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sk;
    if (skip16) {
      const uint2 skH = __ldg(reinterpret_cast<const uint2*>(skip16 + (t << 2)));
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&skH.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&skH.y));
      sk = make_float4(s01.x, s01.y, s23.x, s23.y);
    } else {
      sk = __ldg(reinterpret_cast<const float4*>(skip + (t << 2)));
    }
    float qm = __ldg(qMask + gq);
    float4 act4 = make_float4((v.x + sk.x) * qm, (v.y + sk.y) * qm, (v.z + sk.z) * qm, (v.w + sk.w) * qm);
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
  float v = gmask[gq] != 0 ? proj[((size_t)((unsigned)idx[gq] / (unsigned)dense) + k * tokens) * C + c] : 0.f;
  act[t] = (v + (skip16 ? __half2float(skip16[t]) : skip[t])) * qMask[gq];
}
// upd[row] = LN(act[row] * qMask) W, W (C, 3): scaleByRowK, layerNormSlowK and linear in one pass
template <class TY = float>
__global__ void __launch_bounds__(128, 12)
maskLnProject3K(const float* __restrict__ act, const float* __restrict__ qMask, size_t q1, size_t rows, int C,
                const float* __restrict__ scale, const float* __restrict__ offset, const float* __restrict__ Wp,
                float* __restrict__ upd, const TY* __restrict__ prevY = nullptr, const float* __restrict__ prevGate = nullptr,
                const TY* __restrict__ prevAtt = nullptr, const float* __restrict__ prevAttGate = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = act + row * C;
  size_t pr = row < q1 ? row : (row <= UINT32_MAX ? (unsigned)row % (unsigned)q1 : row % q1);
  float m = __ldg(qMask + pr);
  auto val = [&](int c) {
    float v = __ldg(x + c);
    if (prevAtt) v += toF(prevAtt[row * C + c]) * __ldg(prevAttGate + pr * C + c);
    if (prevY) v += toF(prevY[row * C + c]) * __ldg(prevGate + pr * C + c);
    return v * m;
  };
  if (C == 128) {
    float xv[4], s = 0, v = 0, y0 = 0, y1 = 0, y2 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = val(lane + 32 * k); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 128.f);
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + 32 * k;
      float l = (xv[k] - mean) * inv * __ldg(scale + c) + (offset ? __ldg(offset + c) : 0.f);
      y0 += l * __ldg(Wp + c * 3); y1 += l * __ldg(Wp + c * 3 + 1); y2 += l * __ldg(Wp + c * 3 + 2);
    }
    for (int o = 16; o; o >>= 1) {
      y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
    }
    if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += val(c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = val(c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  float y0 = 0, y1 = 0, y2 = 0;
  for (int c = lane; c < C; c += 32) {
    float l = (val(c) - mean) * inv * scale[c] + (offset ? offset[c] : 0.f);
    y0 += l * Wp[c * 3]; y1 += l * Wp[c * 3 + 1]; y2 += l * Wp[c * 3 + 2];
  }
  for (int o = 16; o; o >>= 1) {
    y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
  }
  if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
}
struct DecoderCache { std::vector<AtomBlockCache> blocks; int C, heads, D, perToken; };
inline DecoderCache prepareDecoder(const EncoderOut& enc) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  DecoderCache d;
  d.C = (int)M.meta(Dd + ".channels"); int Cp = (int)M.meta(Dd + ".pairChannels");
  d.heads = (int)M.meta(Dd + ".heads"); d.D = (int)M.meta(Dd + ".dimension");
  d.perToken = (int)M.meta(Dd + ".perTokenChannels");
  size_t qRows = (size_t)sh.subsets * sh.queries;
  int nblocks = 0; while (M.has(Dd + ".blocks." + std::to_string(nblocks) + ".qProjection")) ++nblocks;
  std::vector<float*> logits = atomPairLogits(Dd, enc.pair, qRows * sh.keys, Cp, nblocks, d.heads, sh);
  const float* cond = enc.qCond;
  if (M.flag("trunk.dialect.chaiAtomStack")) {
    // chai conditions its decoder on a second, affine LayerNorm of the encoder's conditioning, and restricts its
    // attention to one reference space as the encoder does
    float* c2 = scratch<float>("dec.cond", qRows * d.C);
    layerNormSlow(enc.qCond, c2, qRows, d.C, W(Dd + ".postAtomCondLayerNormScale"), W(Dd + ".postAtomCondLayerNormOffset"));
    cond = c2;
    Gather tq = gatherOf("batch.tokensToQueries"), tk = gatherOf("batch.tokensToKeys");
    size_t per = (size_t)sh.subsets * d.heads * sh.queries * sh.keys;
    for (float* pl : logits)
      sameRefSpaceMaskK<<<blocks(per), 256, 0, STREAM>>>(pl, enc.qUid, tq.mask, enc.kUid, tk.mask, sh.subsets, d.heads,
                                                         sh.queries, sh.keys);
  }
  packAtomPairLogitsMMA(logits, enc.qMask, enc.kMask, sh.subsets, d.heads, d.D, sh.queries, sh.keys,
                        M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"));
  for (int b = 0; b < nblocks; ++b)
    d.blocks.push_back(prepareAtomBlock(Dd + ".blocks." + std::to_string(b), cond, qRows, d.C, logits[b], true,
                                        b > 0 || (affn90::startOn() && affn90::atomSt16On())));
  return d;
}
// Step-boundary fusion hooks (AF3_STEP_FUSE=1): let sampler.cuh's while-loop fuse scalePositionsK into
// augmentAndPreCopyStepK and fuse convertK + denoiseOutK into multi-CTA eulerConvertDenoiseStepK.
inline LF_TLS float* DN_SCALED_GIVEN = nullptr;
inline LF_TLS bool DEC_RAW_UPD = false;
struct DecFuseLnInfo {
  bool request = false;
  bool fused = false;
  const float* qMask = nullptr;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const float* Wp = nullptr;
};
inline LF_TLS DecFuseLnInfo DEC_FUSE_LN{};

inline float* atomDecoder(const float* tokenAct, const EncoderOut& enc, const DecoderCache& d, const half* tokenActH = nullptr) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  int C = d.C;
  size_t atoms = (size_t)sh.tokens * sh.dense, q1 = (size_t)sh.subsets * sh.queries, qRows = q1 * NS;
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2t = gatherOf("batch.queriesToTokenAtoms");
  float* proj = scratch<float>("dec.proj", (size_t)sh.tokens * NS * C);
  if (tokenActH) linear<half, float>(tokenActH, proj, (size_t)sh.tokens * NS, d.perToken, C, Dd + ".projectTokenFeaturesForBroadcast");
  else linear<float, float>(tokenAct, proj, (size_t)sh.tokens * NS, d.perToken, C, Dd + ".projectTokenFeaturesForBroadcast");
  // broadcast to token atoms, gather to queries, add the skip and mask: one pass, nothing between
  float* act = scratch<float>("dec.act", qRows * C);
  // (the diffusion's tokens split: this rank's subsets and their halo only - ATOM_S0/S1)
  const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
  const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, R = part ? (size_t)(ATOM_S1 - ATOM_S0) * sh.queries : qRows;
  AtomStep st{ gatherOf("batch.queriesToKeys"), enc.qMask, enc.kMask, M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"),
               M.flag(Dd + ".blocks.0.diffusionNoResidual") };
  bool preNorm0 = C == 128 && !d.blocks.empty();
  auto launchSkip = [&](auto typeTag) {
    using T = decltype(typeTag);
    const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr, *s3 = nullptr, *h3 = nullptr;
    T *xq = nullptr, *xk = nullptr, *tn = nullptr;
    bool chained = false;
    if (preNorm0) {
      const AtomBlockCache& bc0 = d.blocks[0];
      auto at = [](const float* p, size_t k) { return p ? p + k : p; };
      s1 = at(bc0.qScale, r0 * C); h1 = at(bc0.qShift, r0 * C);
      s2 = at(bc0.kScale, r0 * C); h2 = at(bc0.kShift, r0 * C);
      T* xqBase = scratch<T>("ab.xqk", 2 * qRows * C);
      xq = xqBase + r0 * C;
      xk = xqBase + qRows * C + r0 * C;
      chained = bc0.chained;
      if (st.noResidual && !chained) {
        s3 = at(bc0.ffwScale, r0 * C); h3 = at(bc0.ffwShift, r0 * C);
        tn = scratch<T>("ab.tn", qRows * C) + r0 * C;
      }
    }
    static const bool diffBndOn = !(getenv("AF3_DIFF_BND") && !atoi(getenv("AF3_DIFF_BND")));
    if (diffBndOn && !ADA_RAW && C == 128 && xq && !chained && !tn && !part && R == (size_t)NS * q1) {
      // (fable #545c: deferred into block 0's Qkv when that is the one-wave pre-normed kernel - affn90::startArm)
      const float *skipS = enc.skip, *qMaskS = enc.qMask;
      const half* skip16S = enc.skip16;
      const int* idxS = t2q.idx; const float* gmS = t2q.mask;
      const int tokS = sh.tokens, denseS = sh.dense;
      auto plain = [=]() {
        if (skip16S)
          pdlLaunch(broadcastSkip2DK<T, true>, dim3((unsigned)NS, (unsigned)((q1 + 7) / 8)), dim3(256), 0,
            proj, idxS, gmS, skipS, qMaskS, act, q1, tokS, denseS, s1, h1, s2, h2, xq, xk, skip16S);
        else
          pdlLaunch(broadcastSkip2DK<T, false>, dim3((unsigned)NS, (unsigned)((q1 + 7) / 8)), dim3(256), 0,
            proj, idxS, gmS, skipS, qMaskS, act, q1, tokS, denseS, s1, h1, s2, h2, xq, xk, (const half*)nullptr);
      };
      bool deferred = false;
      if constexpr (std::is_same_v<T, half>) {
        deferred = affn90::startOn() && !st.noResidual && d.heads * d.D == 128 && affn90::useQkvLn(C, d.heads * d.D, qRows) && [&] {
          half* qgS = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
          return affn90::startArm(1, skipS, proj, idxS, gmS, nullptr, qMaskS, (size_t)tokS, denseS, act, s1, h1, s2, h2, xq, xk,
                                  (int)qRows, (int)q1, qgS, qgS + qRows * 2 * 128, plain, skip16S);
        }();
      }
      if (!deferred) plain();
    } else if (ADA_RAW)
      broadcastSkipK<T, true><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip ? enc.skip + r0 * C : nullptr, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn,
        enc.skip16 ? enc.skip16 + r0 * C : nullptr);
    else
      broadcastSkipK<T, false><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip ? enc.skip + r0 * C : nullptr, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn,
        enc.skip16 ? enc.skip16 + r0 * C : nullptr);
  };
  if (ATOM_HALF) launchSkip(half{}); else launchSkip(0.f);
  bool maskPerBlock = M.flag(Dd + ".blocks.0.maskAtomActPerBlock");
  bool prevFolded = false;
  __nv_bfloat16* actState = nullptr;
  if (ATOM_HALF && !ADA_RAW && lfmath::allowApprox() && !fl90::PV_HACC_OFF && affn90::atomAct16On() &&
      !part && C == 128 && d.heads * d.D == 128 && !st.noResidual && d.blocks.size() >= 2) {
    half* qgChk = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
    bool ok = affn90::canAtom64S5Chain(qRows, q1, qgChk, qgChk + qRows * 2 * 128);
    for (size_t b = 0; ok && b < d.blocks.size(); ++b) {
      std::string bp = Dd + ".blocks." + std::to_string(b);
      ok = !d.blocks[b].chained && hasW(bp + ".Transition2") && !hasW(bp + ".ffwAToB");
    }
    if (ok) actState = scratch<__nv_bfloat16>("ab.act16", qRows * C);
  }
  bool prevAct16 = false;
  for (size_t b = 0; b < d.blocks.size(); ++b) {
    bool last = b + 1 == d.blocks.size();
    const float* prevGate = (b > 0 && !prevFolded) ? d.blocks[b - 1].tg : nullptr;
    const float* prevAttGate = (b > 0 && st.noResidual) ? d.blocks[b - 1].zg : nullptr;
    const float* prevMask = (b > 0 && !prevFolded && maskPerBlock) ? enc.qMask : nullptr;
    bool folded = false, wroteAct16 = false;
    if (!last && actState) {        // (fable #538: the next block's Qkv may ride this block's Ffn)
      const std::string nb = Dd + ".blocks." + std::to_string(b + 1);
      half* qgF = scratch<half>("ab.qgkv", 2 * qRows * 2 * 128);
      affn90::fuseArm(Wh(nb + ".qProjection"), d.blocks[b + 1].qScSh16, d.blocks[b + 1].kScSh16, qgF, qgF + qRows * 2 * 128, actState);
    }
    crossAttentionBlock(act, st, d.blocks[b], sh, C, d.heads, d.D, Dd + ".blocks." + std::to_string(b),
                        prevGate, prevMask, true, nullptr,
                        prevAttGate, b == 0 && preNorm0,
                        maskPerBlock ? enc.qMask : nullptr, &folded,
                        nullptr, nullptr,
                        prevAct16 ? actState : nullptr,
                        (!last && actState) ? actState : nullptr,
                        (!last && actState) ? &wroteAct16 : nullptr);
    affn90::fuseAfterBlock();
    if (b == 0) affn90::startAfterBlock();
    prevFolded = folded;
    prevAct16 = wroteAct16;
  }
  if (lenW(Dd + ".atomFeaturesToPositionUpdate") != (size_t)C * 3) { fprintf(stderr, "decoder: position update is not C x 3\n"); lfExit(1); }
  if (DEC_RAW_UPD && DEC_FUSE_LN.request && ATOM_HALF && C == 128 && !part && !st.noResidual && prevFolded) {
    DEC_FUSE_LN.fused = true;
    DEC_FUSE_LN.qMask = enc.qMask;
    DEC_FUSE_LN.lnScale = W(Dd + ".atomFeaturesLayerNormScale");
    DEC_FUSE_LN.lnOffset = Wopt(Dd + ".atomFeaturesLayerNormOffset");
    DEC_FUSE_LN.Wp = W(Dd + ".atomFeaturesToPositionUpdate");
    return act;
  }
  float* upd = scratch<float>("dec.upd", qRows * 3);
  const bool hasTr2Last = !d.blocks.empty() && hasW(Dd + ".blocks." + std::to_string(d.blocks.size() - 1) + ".Transition2");
  const float* prevGate = (d.blocks.empty() || prevFolded) ? nullptr : d.blocks.back().tg + r0 * C;
  const float* prevAttGate = (!d.blocks.empty() && st.noResidual) ? d.blocks.back().zg + r0 * C : nullptr;
  int Wd = d.heads * d.D;
  if (ATOM_HALF) {
    const half* prevProj = (d.blocks.empty() || prevFolded) ? nullptr : scratch<half>("ab.projected", qRows * C) + r0 * C;
    const half* prevAtt = prevAttGate ? (hasTr2Last ? scratch<half>("ab.attention", qRows * C) + r0 * C : scratch<half>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<half><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  } else {
    const float* prevProj = d.blocks.empty() ? nullptr : scratch<float>("ab.projected", qRows * C) + r0 * C;
    const float* prevAtt = prevAttGate ? (hasTr2Last ? scratch<float>("ab.attention", qRows * C) + r0 * C : scratch<float>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<float><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  }
  if (DEC_RAW_UPD) return upd;
  float* out = scratch<float>("dec.out", atoms * NS * 3);
  const Gather q2tOut = ATOM_TOMA_OVR ? ATOM_TOMA_OVR->q2tBcast : q2t;
  convert(q2tOut, upd, out, 3, q1, NS);
  return out;
}

// ---------------------------------------------------------------- one denoiser call
// EDM's scalings off the device noise level: skip, out and input
__device__ inline void scalings(const float* params, float& skip, float& out, float& in) {
  float s = params[0], d = s * s + 256.f;
  skip = 256.f / d; out = s * 16.f * rsqrtf(d); in = rsqrtf(d);
}
// (over every sample's atoms: `total` atoms, the mask one sample's, `atoms` long)
__global__ void scalePositionsK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ y,
                                size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma], s0 = x[a * 3] * m * in, s1 = x[a * 3 + 1] * m * in, s2 = x[a * 3 + 2] * m * in;
  y[a * 3] = s0; y[a * 3 + 1] = s1; y[a * 3 + 2] = s2;
}
__global__ void denoiseOutK(const float* __restrict__ x, const float* __restrict__ upd, const float* __restrict__ mask,
                            float* __restrict__ o, size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma];
  size_t i = a * 3;
  o[i]     = (skip * x[i]     + out * upd[i])     * m;
  o[i + 1] = (skip * x[i + 1] + out * upd[i + 1]) * m;
  o[i + 2] = (skip * x[i + 2] + out * upd[i + 2]) * m;
}

struct TomaPlan {
  bool ready = false;
  int nm = 0, pairs = 0, singletons = 0, tomaSteps = 0;
  int stride = 0, stride8 = 0;
  int *d_m0 = nullptr, *d_m1 = nullptr, *d_tok2m = nullptr;
  float *d_mask = nullptr;
  std::vector<half*> biasHalf;
  std::vector<uint8_t*> bias8;
};

struct AtomTomaPlan {
  bool ready = false;
  int fullReal = 0, coarseReal = 0, fullSubsets = 0, coarseSubsets = 0, mergedToks = 0;
  size_t q1C = 0;
  atom_toma::Ovr ovr{};
  EncoderOut enc{};
  DecoderCache dec{};
  std::shared_ptr<std::vector<int>> h_q2kIdx;
  std::shared_ptr<std::vector<float>> h_q2kMask;
  int* d_repAtom = nullptr;
  uint8_t* d_isMerged = nullptr;
};

inline bool atomTomaEnabled() {
  if (!lfmath::allowToma() || !DIFF_HALF || !ATOM_HALF || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  const int m = atom_toma::modeEnv();
  if (m == 0) return false;
  if (atom_toma::identity()) return true;
  return true;
}

// Everything the denoiser computes once per fold.
struct DiffusionFold {
  const float *trunkSingle, *trunkPair, *targetFeat, *seqMask;
  int n;
  EncoderOut enc; DecoderCache dec;
  AtomTomaPlan atoma{};
  cudaGraphExec_t graph = nullptr; const float* graphInput = nullptr; int calls = 0, graphNs = 0; bool graphLate1A = false, graphTrimLate = false, graphToma = false, graphAtoma = false, graphQkWin = false, eagerQkWin = false;
  cudaGraphExec_t tomaGraph[2] = { nullptr, nullptr };
  const float* tomaGraphInput[2] = { nullptr, nullptr };
  int tomaGraphNs[2] = { 0, 0 };
  bool tomaGraphLate1A[2] = { false, false }, tomaGraphTrimLate[2] = { false, false }, tomaGraphAtoma[2] = { false, false }, tomaGraphQkWin[2] = { false, false };
  bool eagerTomaDone[2] = { false, false };
  const float* eagerInput = nullptr; int eagerNs = 0; bool eagerLate1A = false, eagerTrimLate = false, eagerToma = false, eagerAtoma = false;   // the shape the last eager (allocating) call ran at
  // every step's single conditioning and its embedding projection, computed in one batch before
  // sampling (precomputeConditioning) - a step only copies its slices in
  std::vector<float> preLevels; float *preSingle = nullptr, *preSnProj = nullptr; bool usePre = false;
  std::vector<float> preWanted;     // (asked for before the first step: made before the second - precomputeConditioning)
  bool preG = false; int preLdn = 0, preLdr = 0;     // (every level's transformer conditioning precomputed: LF_DT_OFF)
  // preWin > 0: pre.gN / pre.gR hold only preWin levels, refilled from the compact per-level inputs (preGFill) - the same
  // GEMMs on the same rows as the whole table's, a body of the sampler's loop (or a host-driven step) at a time
  int preWin = 0, preCc = 0, preS = 0;
  int preWinWant = 0;      // (the sampler's loop: the steps one of its bodies takes)
  int preTomaSteps = 0, preTomaNm = 0;
  size_t preTomaBaseRow = 0;
  TomaPlan toma2[2];
  int tomaAnchors = 0, tomaAnchorPctCfg = 0, tomaChains = 0;
  std::string tomaFallback = "none";
  const half *preWn = nullptr, *preBn = nullptr, *preWr = nullptr, *preBr = nullptr;
  const half *preCn = nullptr, *preCondT = nullptr; const uint8_t* preCond8 = nullptr;
  half *preCnWin = nullptr, *preCondTWin = nullptr; uint8_t* preCond8Win = nullptr;
  const uint8_t* preW8 = nullptr; const float *preDInvSc = nullptr, *preDInvScX = nullptr;
  const int8_t *preWn8 = nullptr, *preCn8 = nullptr; int8_t* preCn8Win = nullptr;
  const float *preWn8Sc = nullptr, *preCn8Sc = nullptr; float* preCn8ScWin = nullptr;
  bool preNorm16Safe = false, preRaw16Safe = false;
};
inline void destroyDiffusionGraphs(DiffusionFold& f) {
  if (f.graph) { CK(cudaGraphExecDestroy(f.graph)); f.graph = nullptr; }
  for (int ph = 0; ph < 2; ++ph) {
    if (f.tomaGraph[ph]) { CK(cudaGraphExecDestroy(f.tomaGraph[ph])); f.tomaGraph[ph] = nullptr; }
  }
}
inline LF_TLS bool GRAPHS = true;
// the denoiser's seams against a stage oracle (oracle.stages.stages.<name>), when one was exported
inline void dtap(const char* name, const float* d, size_t n) {
  if (!d) return;                 // (a tensor given back: the conditioning pair of a large fold)
  std::string k = std::string("oracle.stages.stages.") + name;
  cudaStreamCaptureStatus capturing;
  CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  if (M.has(k) && M.len(k) == n) check((std::string("  ") + name).c_str(), d, n, k);
}
// projection, and the one super block of biases a lazy transformer keeps (a step remakes the rest)
inline size_t diffusionPrepBytes(size_t pairs) {
  const std::string T = "diffusion.transformer";
  size_t Cz = (size_t)M.meta("diffusion.conditioning.pairChannels"), Cp = (size_t)M.meta("diffusion.encoder.pairChannels");
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock");
  return pairs * (Cz * 2 + Cp * 4 + perSuper * heads * 2);
}
// every block's pair logits held whole (what diff.biasesHeld asks): bf16, `heads` per block, rows at diffusionBiasStride's pitch
inline size_t diffusionBiasBytes(size_t n) {
  const std::string T = "diffusion.transformer";
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock"), nSB = 0;
  while (hasW(T + ".superBlocks." + std::to_string(nSB) + ".pairLogitsProjection")) ++nSB;
  const int pitch = diffusionBiasStride((int)n, (int)heads, (int)M.meta(T + ".channels"));      // (#930: the pitch the planes will have)
  return nSB * perSuper * heads * n * (size_t)pitch * 2;
}
inline void prepareAtomToma(DiffusionFold& f, const float* trunkSingle, float* tpGiven, const float* condPair) {
  f.atoma = AtomTomaPlan{};
  if (!atomTomaEnabled()) return;
  if (M.flag("trunk.dialect.structuralTokens") || M.flag("trunk.dialect.chaiAtomStack") ||
      M.flag("diffusion.encoder.blocks.0.diffusionNoResidual") || splitTokens() || sh::DLO >= 0 || ADA_RAW) return;
  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out") ||
                       M.has("oracle.stages.stages.decoder.update");
  if (needTap) return;
  const bool idMode = atom_toma::identity();
  if (!idMode && tomaNaGuardOn() && batchHasNucleicAcid()) return;
  AtomShape shFull = atomShape();
  const int n = shFull.tokens, dense = shFull.dense, queries = shFull.queries, keys = shFull.keys;
  if (!idMode && n < atom_toma::minN()) return;
  if (queries != 32 || keys <= 0 || dense <= 0 || dense > 32) return;
  const size_t atoms = (size_t)n * (size_t)dense;
  const float* refMask = M.f("batch.refMask");
  const float* predMask = M.has("batch.predDenseAtomMask") ? M.f("batch.predDenseAtomMask") : nullptr;
  const int* atomChars = M.has("batch.refAtomNameChars") ? M.i("batch.refAtomNameChars") : nullptr;
  const int* isLig = M.has("batch.isLigand") ? M.i("batch.isLigand") : nullptr;
  const int* isDna = M.has("batch.isDna") ? M.i("batch.isDna") : nullptr;
  const int* isRna = M.has("batch.isRna") ? M.i("batch.isRna") : nullptr;
  const int* isMod = M.has("batch.isModified") ? M.i("batch.isModified") : nullptr;
  const float* seqMaskH = M.has("batch.seqMask") ? M.f("batch.seqMask") : nullptr;
  const size_t seqMaskLen = seqMaskH ? M.len("batch.seqMask") : 0;

  std::vector<uint8_t> hasBond(n, 0);
  if (!idMode && M.has("batch.bondMatrix") && M.len("batch.bondMatrix") == (size_t)n * n) {
    const float* bm = M.f("batch.bondMatrix");
    for (int ii = 0; ii < n; ++ii) {
      const float* row = bm + (size_t)ii * n;
      for (int jj = 0; jj < n; ++jj) {
        if (row[jj] != 0.f) { hasBond[ii] = 1; hasBond[jj] = 1; }
      }
    }
  }
  auto isStdProt = [&](int t) -> bool {
    if (idMode) return false;
    if (seqMaskH && (size_t)t < seqMaskLen && seqMaskH[t] <= 0.f) return false;
    if (isLig && isLig[t]) return false;
    if (isDna && isDna[t]) return false;
    if (isRna && isRna[t]) return false;
    if (isMod && isMod[t]) return false;
    if (hasBond[t]) return false;
    static const int atomaCocc = getenv("AF3_ATOM_TOMA_COCC") ? atoi(getenv("AF3_ATOM_TOMA_COCC")) : 0;
    static const bool hasAtomaKeepEnv = getenv("AF3_ATOM_TOMA_COCC_KEEP") != nullptr;
    static const float atomaCoccKeep = hasAtomaKeepEnv ? std::clamp((float)atof(getenv("AF3_ATOM_TOMA_COCC_KEEP")), 0.f, 0.95f) : 0.25f;
    static const float atomaWeakKeep = getenv("AF3_COCC_WEAK_KEEP") ? std::clamp((float)atof(getenv("AF3_COCC_WEAK_KEEP")), 0.f, 1.f) : -1.f;
    if (atomaCocc > 0 && TOMA_COCC_CTX.valid && TOMA_COCC_CTX.n == n) {
      const float baseKeep = (TOMA_COCC_CTX.spanKeep >= 0.f && (TOMA_COCC_CTX.spanKeepExplicit || !hasAtomaKeepEnv))
                           ? TOMA_COCC_CTX.spanKeep : atomaCoccKeep;
      const float effKeep = (atomaWeakKeep >= 0.f && TOMA_COCC_CTX.hasWeakIface) ? std::max(baseKeep, atomaWeakKeep) : baseKeep;
      const float pct = TOMA_COCC_CTX.chainPct[t];
      if (pct >= 0.9999f || pct >= (1.f - effKeep)) return false;
    }
    return true;
  };

  std::vector<int> realAtomsC;
  realAtomsC.reserve(atoms);
  std::vector<int> h_repAtom(n, 0);
  std::vector<uint8_t> h_isMerged(n, 0);
  std::vector<float> h_refMaskC(atoms, 0.f);
  int mergedToks = 0, fullRealCount = 0;
  for (int t = 0; t < n; ++t) {
    int firstSlot = -1, caSlot = -1, realCnt = 0;
    for (int s = 0; s < dense; ++s) {
      const int a = t * dense + s;
      if (refMask[a] > 0.f) {
        if (firstSlot < 0) firstSlot = s;
        ++realCnt;
        if (atomChars) {
          const int* ch = atomChars + (size_t)a * 4;
          if (ch[0] == ('C' - 32) && ch[1] == ('A' - 32) && ch[2] == 0 && ch[3] == 0) {
            if (!predMask || predMask[a] > 0.f) caSlot = s;
          }
        }
      }
    }
    fullRealCount += realCnt;
    if (realCnt == 0) continue;
    // Require a live, unmasked CA anchor to merge; missing/masked CA falls back cleanly to 1:1!
    if (!idMode && isStdProt(t) && realCnt >= 2 && caSlot >= 0) {
      const int repA = t * dense + caSlot;
      h_repAtom[t] = repA;
      h_isMerged[t] = 1;
      h_refMaskC[repA] = 1.f;
      realAtomsC.push_back(repA);
      ++mergedToks;
    } else {
      h_repAtom[t] = t * dense + firstSlot;
      h_isMerged[t] = 0;
      for (int s = 0; s < dense; ++s) {
        const int a = t * dense + s;
        if (refMask[a] > 0.f) {
          h_refMaskC[a] = 1.f;
          realAtomsC.push_back(a);
        }
      }
    }
  }
  const int atomCountC = (int)realAtomsC.size();
  if (atomCountC < keys || (!idMode && mergedToks < 16)) return;
  const int subsetsC = std::max(1, (atomCountC + queries - 1) / queries);
  const int qRowsC = subsetsC * queries;
  const int kRowsC = subsetsC * keys;

  const float* stockQ2km = M.f("batch.queriesToKeys.mask");
  const bool paddedKeys = M.has("trunk.dialect.paddedAtomKeys")
                              ? M.flag("trunk.dialect.paddedAtomKeys")
                              : (stockQ2km[0] == 0.f);
  const bool qblockKeys = M.flag("trunk.dialect.qblockAtomKeys");

  std::vector<int> h_t2qI(qRowsC, 0), h_q2tI(atoms, 0), h_q2tBcastI(atoms, 0), h_tqI(qRowsC, 0), h_tkI(kRowsC, 0);
  std::vector<float> h_t2qM(qRowsC, 0.f), h_q2tM(atoms, 0.f), h_q2tBcastM(atoms, 0.f), h_tqM(qRowsC, 0.f), h_tkM(kRowsC, 0.f);
  auto h_q2kI = std::make_shared<std::vector<int>>(kRowsC, 0);
  auto h_q2kM = std::make_shared<std::vector<float>>(kRowsC, 0.f);

  std::vector<int> tokOfQ(atomCountC);
  for (int q = 0; q < atomCountC; ++q) {
    const int a = realAtomsC[q];
    h_t2qI[q] = a; h_t2qM[q] = 1.f;
    h_q2tI[a] = q; h_q2tM[a] = 1.f;
    tokOfQ[q] = a / dense;
  }
  // q2tBcast: maps every live real atom of a merged residue to its coarse query q (0 mask on masked/padded slots).
  for (int t = 0; t < n; ++t) {
    if (h_isMerged[t]) {
      const int repQ = h_q2tI[h_repAtom[t]];
      for (int s = 0; s < dense; ++s) {
        const int a = t * dense + s;
        if (refMask[a] > 0.f && (!predMask || predMask[a] > 0.f)) {
          h_q2tBcastI[a] = repQ;
          h_q2tBcastM[a] = 1.f;
        }
      }
    } else {
      for (int s = 0; s < dense; ++s) {
        const int a = t * dense + s;
        if (refMask[a] > 0.f && (!predMask || predMask[a] > 0.f)) {
          h_q2tBcastI[a] = h_q2tI[a];
          h_q2tBcastM[a] = h_q2tM[a];
        }
      }
    }
  }
  const int edge = qblockKeys ? ((atomCountC + queries - 1) / queries) * queries : atomCountC;
  const int lastStart = std::max(0, edge - (qblockKeys ? 128 : keys));
  for (int s = 0; s < subsetsC; ++s) {
    const double startD = paddedKeys ? (double)(s * queries + (queries >> 1) - (keys >> 1))
                                     : std::min(std::max(s * queries - (keys - queries) / 2.0, 0.0), (double)lastStart);
    for (int k = 0; k < keys; ++k) {
      const double qD = startD + k;
      const int at = s * keys + k;
      if (qD < 0 || qD >= atomCountC || std::floor(qD) != qD) continue;
      const int q = (int)qD;
      (*h_q2kI)[at] = q; (*h_q2kM)[at] = 1.f;
      h_tkI[at] = tokOfQ[q]; h_tkM[at] = 1.f;
    }
    for (int slot = 0; slot < queries; ++slot) {
      const int q = s * queries + slot;
      if (q >= atomCountC) continue;
      h_tqI[q] = tokOfQ[q]; h_tqM[q] = 1.f;
    }
  }

  // Pack all static metadata into ONE pinned staging buffer + ONE async H2D DMA (zero host syncs!).
  auto align16 = [](size_t x) -> size_t { return (x + 15) & ~size_t(15); };
  size_t offRep = 0;
  size_t offIsM = align16(offRep + (size_t)n * sizeof(int));
  size_t offRm  = align16(offIsM + (size_t)n);
  size_t offT2qI = align16(offRm + atoms * sizeof(float));
  size_t offT2qM = align16(offT2qI + (size_t)qRowsC * sizeof(int));
  size_t offQ2tI = align16(offT2qM + (size_t)qRowsC * sizeof(float));
  size_t offQ2tM = align16(offQ2tI + atoms * sizeof(int));
  size_t offQ2bI = align16(offQ2tM + atoms * sizeof(float));
  size_t offQ2bM = align16(offQ2bI + atoms * sizeof(int));
  size_t offQ2kI = align16(offQ2bM + atoms * sizeof(float));
  size_t offQ2kM = align16(offQ2kI + (size_t)kRowsC * sizeof(int));
  size_t offTqI  = align16(offQ2kM + (size_t)kRowsC * sizeof(float));
  size_t offTqM  = align16(offTqI + (size_t)qRowsC * sizeof(int));
  size_t offTkI  = align16(offTqM + (size_t)qRowsC * sizeof(float));
  size_t offTkM  = align16(offTkI + (size_t)kRowsC * sizeof(int));
  size_t totalBytes = align16(offTkM + (size_t)kRowsC * sizeof(float));

  struct PinBuf { uint8_t* ptr = nullptr; size_t cap = 0; };
  static LF_TLS PinBuf pin;
  static LF_TLS bool pinHooked = false;
  if (!pinHooked) {
    FORGET_HOOKS.push_back([] { if (pin.ptr) { CK(cudaFreeHost(pin.ptr)); pin.ptr = nullptr; pin.cap = 0; } });
    pinHooked = true;
  }
  if (pin.cap < totalBytes) {
    if (pin.ptr) CK(cudaFreeHost(pin.ptr));
    CK(cudaMallocHost(&pin.ptr, totalBytes));
    pin.cap = totalBytes;
  }
  memcpy(pin.ptr + offRep,  h_repAtom.data(),   (size_t)n * sizeof(int));
  memcpy(pin.ptr + offIsM,  h_isMerged.data(),  (size_t)n);
  memcpy(pin.ptr + offRm,   h_refMaskC.data(),  atoms * sizeof(float));
  memcpy(pin.ptr + offT2qI, h_t2qI.data(),      (size_t)qRowsC * sizeof(int));
  memcpy(pin.ptr + offT2qM, h_t2qM.data(),      (size_t)qRowsC * sizeof(float));
  memcpy(pin.ptr + offQ2tI, h_q2tI.data(),      atoms * sizeof(int));
  memcpy(pin.ptr + offQ2tM, h_q2tM.data(),      atoms * sizeof(float));
  memcpy(pin.ptr + offQ2bI, h_q2tBcastI.data(), atoms * sizeof(int));
  memcpy(pin.ptr + offQ2bM, h_q2tBcastM.data(), atoms * sizeof(float));
  memcpy(pin.ptr + offQ2kI, h_q2kI->data(),     (size_t)kRowsC * sizeof(int));
  memcpy(pin.ptr + offQ2kM, h_q2kM->data(),     (size_t)kRowsC * sizeof(float));
  memcpy(pin.ptr + offTqI,  h_tqI.data(),       (size_t)qRowsC * sizeof(int));
  memcpy(pin.ptr + offTqM,  h_tqM.data(),       (size_t)qRowsC * sizeof(float));
  memcpy(pin.ptr + offTkI,  h_tkI.data(),       (size_t)kRowsC * sizeof(int));
  memcpy(pin.ptr + offTkM,  h_tkM.data(),       (size_t)kRowsC * sizeof(float));

  uint8_t* dMeta = scratch<uint8_t>("atoma.meta", totalBytes);
  CK(cudaMemcpyAsync(dMeta, pin.ptr, totalBytes, cudaMemcpyHostToDevice, STREAM));

  AtomTomaPlan ap{};
  ap.fullReal = fullRealCount; ap.coarseReal = atomCountC;
  ap.fullSubsets = shFull.subsets; ap.coarseSubsets = subsetsC;
  ap.mergedToks = mergedToks; ap.q1C = (size_t)qRowsC;
  ap.h_q2kIdx = h_q2kI; ap.h_q2kMask = h_q2kM;
  ap.d_repAtom  = reinterpret_cast<int*>(dMeta + offRep);
  ap.d_isMerged = dMeta + offIsM;
  ap.ovr.sh       = { n, dense, subsetsC, queries, keys };
  ap.ovr.t2q      = { reinterpret_cast<const int*>(dMeta + offT2qI), reinterpret_cast<const float*>(dMeta + offT2qM), qRowsC };
  ap.ovr.q2t      = { reinterpret_cast<const int*>(dMeta + offQ2tI), reinterpret_cast<const float*>(dMeta + offQ2tM), (int)atoms };
  ap.ovr.q2tBcast = { reinterpret_cast<const int*>(dMeta + offQ2bI), reinterpret_cast<const float*>(dMeta + offQ2bM), (int)atoms };
  ap.ovr.q2k      = { reinterpret_cast<const int*>(dMeta + offQ2kI), reinterpret_cast<const float*>(dMeta + offQ2kM), kRowsC };
  ap.ovr.tq       = { reinterpret_cast<const int*>(dMeta + offTqI),  reinterpret_cast<const float*>(dMeta + offTqM),  qRowsC };
  ap.ovr.tk       = { reinterpret_cast<const int*>(dMeta + offTkI),  reinterpret_cast<const float*>(dMeta + offTkM),  kRowsC };
  ap.ovr.h_q2kIdx  = ap.h_q2kIdx->data();
  ap.ovr.h_q2kMask = ap.h_q2kMask->data();
  ap.ovr.d_refMask = reinterpret_cast<const float*>(dMeta + offRm);
  ap.ovr.idMode    = idMode ? 1 : 0;

  {
    const char* prevNs = SCRATCH_NS;
    const bool prevPriv = SCRATCH_PRIVATE;
    SCRATCH_NS = "@atoma";
    SCRATCH_PRIVATE = true;
    AtomTomaScope sc(&ap.ovr);
    float* prevTp = ENC_TP_GIVEN;
    if (tpGiven) ENC_TP_GIVEN = tpGiven;
    ap.enc = prepareEncoder("diffusion.encoder", "atomReference", trunkSingle, tpGiven ? nullptr : condPair);
    ENC_TP_GIVEN = prevTp;
    ap.dec = prepareDecoder(ap.enc);
    SCRATCH_NS = prevNs;
    SCRATCH_PRIVATE = prevPriv;
  }
  ap.ready = true;
  f.atoma = std::move(ap);
  if (atom_toma::traceOn()) {
    fprintf(stderr, "[ATOM_TOMA] n=%d fullReal=%d -> coarseReal=%d (subsets %d -> %d, mergedToks=%d, sigma=%.1f id=%d padded=%d qblock=%d)\n",
            n, fullRealCount, atomCountC, shFull.subsets, subsetsC, mergedToks, effectiveAtomTomaSigma(), (int)idMode, (int)paddedKeys, (int)qblockKeys);
  }
}

inline DiffusionFold prepareDiffusion(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                                      const float* seqMask, int n, bool pair16 = TRUNK_PAIR16) {
  DIFF_PAIR16 = pair16;     // (the pair's storage, for the conditioning: diffusionConditioning)
  prepareTomaCoccCtx(n);
  DiffusionFold f{ trunkSingle, trunkPair, targetFeat, seqMask, n, {}, {} };
  DCACHE.ready = false;
  setNoise(SIGMA_DATA);
  const std::string Pc = "diffusion.conditioning", E = "diffusion.encoder", T = "diffusion.transformer";
  int Cz = (int)M.meta(Pc + ".pairChannels");
  size_t pairs = (size_t)n * n;
  const bool shardedPair = sh::DLO >= 0;
  if (shardedPair && !(DIFF_HALF && hasW(E + ".embedTrunkPairCond"))) {
    fprintf(stderr, "a sharded pair's diffusion streams its conditioning (the f16 path, an encoder taking the pair)\n"); lfExit(1);
  }
  // (and always for a bf16 pair - pair16 - which the conditioning reads only streamed)
  static const bool pairMegaOn = !(getenv("AF3_PAIR_MEGA") && !atoi(getenv("AF3_PAIR_MEGA")));
  if (pairMegaOn && n >= 512 && DIFF_HALF && pair16 && !shardedPair && trunkPair && !DIFF_EXTRA_BIAS &&
      hasW(E + ".embedTrunkPairCond") && !hasW(Pc + ".zTrunkProjection") && !hasW(Pc + ".relpeProjection") &&
      !M.flag("trunk.dialect.chaiDiffusionConditioning") &&
      (int)M.meta(Pc + ".trunkPairChannels") == 128 && (int)M.meta(Pc + ".relativeWidth") == 139 &&
      Cz == 128 && (int)M.meta(E + ".pairChannels") == 16 && hopperKernels() && !(zs::F16 && BF16_PAIR)) {
    bool megaOk = false;
    prepareTransformer(nullptr, n, &megaOk);
    if (megaOk) {
      float* tp = scratch<float>("enc.tp", pairs * 16);
      pairmega::run(reinterpret_cast<const zs::T*>(trunkPair), tp, TCACHE.biasHalf.data(), n, TCACHE.stride);
      PAIR_MEGA_SKIP = true;
      diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n, true);
      PAIR_MEGA_SKIP = false;
      ENC_TP_GIVEN = tp;
      f.enc = prepareEncoder(E, "atomReference", trunkSingle, nullptr);
      ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
      f.dec = prepareDecoder(f.enc);
      prepareAtomToma(f, trunkSingle, tp, nullptr);
      encodeAllBias8(TCACHE, n);
      return f;
    }
  }
  if (DIFF_HALF && (shortPair(pairs, Cz) || shardedPair || pair16) && hasW(E + ".embedTrunkPairCond")) {
    // a card short of room: the conditioning pair streamed - each chunk of rows straight into the
    // encoder's pair projection and the transformer's f16 LayerNorm'd pair, never the f32 pair whole
    // (9 GB at 4192 tokens, beside the trunk's)
    int Cp = (int)M.meta(E + ".pairChannels");
    // (several GPUs on a sharded pair: tp's rows and pn16's this rank's own - the encoder's atom pairs read the other
    // ranks' rows of tp straight from them, ENC_TP_ROWS; its query rows' biases are made from pn16)
    mg::Shared* tpS = shardedPair ? &mg::shared("sh.enc.tp", std::max<size_t>((size_t)sh::maxStored(n) * n, 1) * Cp * 4) : nullptr;
    float* tp = shardedPair ? (float*)tpS->local - (size_t)sh::DLO * n * Cp : scratch<float>("enc.tp", pairs * Cp);  // (by global pair)
    const size_t pnFirst = shardedPair ? (size_t)sh::DLO * n : 0;
    half* pn16 = scratch<half>("dt.pn16", (shardedPair ? std::max<size_t>((size_t)sh::DROWS * n, 1) : pairs) * Cz);
    PAIR_CHUNK_SINK = [&](const float* chunk, size_t p0, size_t r) {
      float* ln = scratch<float>("enc.tpln", r * Cz);
      layerNormSlow(chunk, ln, r, Cz, W(E + ".lnormTrunkPairCondScale"), Wopt(E + ".lnormTrunkPairCondOffset"));
      linear<float, float>(ln, tp + p0 * Cp, r, Cz, Cp, E + ".embedTrunkPairCond");
      layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, pn16 + (p0 - pnFirst) * Cz, r, Cz,
                                                                      W(T + ".pairInputLayerNormScale"));
    };
    diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n, true);
    PAIR_CHUNK_SINK = nullptr;
    if (shardedPair) {          // every rank's rows of tp, where the encoder reads them
      mg::fence();
      ENC_TP_ROWS.world = mg::WORLD;
      for (int r = 0; r < mg::WORLD; ++r) { int a, b; sh::rowsOf(n, r, a, b); ENC_TP_ROWS.lo[r] = a; ENC_TP_ROWS.p[r] = (const float*)tpS->peer[r]; }
    }
    // the chunk loop's working rows given back before the encoder and decoder prepare beside tp and pn16
    // (0.9 GB at 1530 tokens, which is what they ran out of)
    static const bool streamAll = getenv("AF3_PREP_STREAM_ALL") ? atoi(getenv("AF3_PREP_STREAM_ALL")) != 0 : (HOST_GAP & 1) != 0;
    if (streamAll && mg::WORLD == 1 && !shardedPair)
      releaseScratchStream({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.trunkRows", "dc.trunkRows16", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj",
                             "enc.tpln", "pt." });
    else
      releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.trunkRows", "dc.trunkRows16", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj",
                       "enc.tpln", "pt." });
    ENC_TP_GIVEN = tp;
    f.enc = prepareEncoder(E, "atomReference", trunkSingle, nullptr);
    ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
    if (shardedPair) mg::release({ "sh.enc.tp" });   // (read by the encoder's preparation alone, folded into its atom pairs)
    f.dec = prepareDecoder(f.enc);
    if (!shardedPair) prepareAtomToma(f, trunkSingle, tp, nullptr);
    PN16_GIVEN = pn16;
    prepareTransformer(nullptr, n);
    PN16_GIVEN = nullptr;
    return f;
  }
  Conditioning cond = diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n, true);  // builds the pair
  f.enc = prepareEncoder(E, "atomReference", trunkSingle, cond.pair);
  f.dec = prepareDecoder(f.enc);
  prepareAtomToma(f, trunkSingle, nullptr, cond.pair);
  prepareTransformer(cond.pair, n);
  return f;
}
// The conditioning of every step at once: it depends on the step only through its noise level,
// and the sampler knows all of them before it starts - so the Fourier embedding, its projection,
// both transitions and the single-conditioning projection run as a few large GEMMs over
// steps x tokens rows instead of ~15 small kernels a step (68 tokens: ~0.1 ms of a 1.9 ms step)
inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels);
// 🔴 asked before the sampler's first step, made before its second: the lever (diff.precompute) is then asked of what
// is left beside the step's own buffers, which the first step has made - asked before them, 1,536 tokens with 9.8 GiB
// of an A100 took 1.9 GB of it and the first step ran out at its 0.05 GB attention buffer. (The second step is the one
// a graph captures, so the replayed steps all take the precomputed rows.)
inline void precomputeConditioning(DiffusionFold& f, const std::vector<float>& levels) {
  if (f.calls == 0) { f.preWanted = levels; f.usePre = false; return; }
  precomputeNow(f, levels);
}
// Pre-diffusion conditioning GEMM via cuBLASLt with exact K=Cc (no bias-column padding) + fused BIAS epilogue.
// Supports FP16 NN (100% exact FP16 for wNorm and --no-fp8 wRaw) and FP8 e4m3 TN with device scales (for 8-bit wRaw).
struct PreGWBound { float l1 = 0.f, bMax = 0.f; bool bad = true; };
inline PreGWBound preGWeightBound(const half* W, const half* bias, int M, int K) {
  static std::map<std::tuple<const half*, const half*, int, int>, PreGWBound> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const auto key = std::make_tuple(W, bias, M, K);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  uint32_t* dOut = scratch<uint32_t>("pre.wb", 3);
  CK(cudaMemsetAsync(dOut, 0, 3 * sizeof(uint32_t), STREAM));
  preGWeightBoundK<<<blocks((size_t)M), 256, 0, STREAM>>>(W, bias, M, K, dOut);
  uint32_t hOut[3] = { 0, 0, 0 };
  CK(cudaMemcpyAsync(hOut, dOut, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  PreGWBound b;
  memcpy(&b.l1, &hOut[0], sizeof(float));
  memcpy(&b.bMax, &hOut[1], sizeof(float));
  b.bad = (hOut[2] != 0u) || !std::isfinite(b.l1) || !std::isfinite(b.bMax);
  cache[key] = b;
  return b;
}
inline bool preGF16Active() {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  static const bool on = !(getenv("AF3_PRE_G_F16") && !atoi(getenv("AF3_PRE_G_F16")));
  return on && hopperKernels() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  return false;
#endif
}
inline bool preOb0ApproxActive() {
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  return lfmath::allowApprox() && hopperKernels() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  return false;
#endif
}
// Admits canonical AF3 (af3Own) and AF3 + OpenBind-0 (af3OrOb0, same allowlist as diffusionTransformer's af3OwnQ8).
inline std::pair<bool, bool> preDialectAllow() {
  static int af3Own = -1, af3OrOb0 = -1;
  static const bool hook = (FORGET_HOOKS.push_back([] { af3Own = -1; af3OrOb0 = -1; }), true);
  (void)hook;
  if (af3Own < 0) {
    static const char* const allow[] = {
      "trunk.dialect.translateConformers", "trunk.dialect.perAtomHeadsByRank", "trunk.dialect.centreRefConformers",
      "trunk.dialect.templateGapWhereNoAtoms", "trunk.dialect.ccdUnknownResidue", "trunk.dialect.declaredBondLeavingAtoms",
      "trunk.dialect.keepLigandLeavingAtoms", "trunk.dialect.dnaGapMsa", "trunk.dialect.modifiedLeavingAtEnds",
      "trunk.dialect.mainMsaCap", "trunk.dialect.symmetriseBonds", "trunk.dialect.maskPaddedKeys",
      "trunk.dialect.keysUidFromQueriesLayout", "trunk.dialect.padSingleCondUnknownDna", "trunk.dialect.dropTerminalAtoms"
    };
    af3Own = 1; af3OrOb0 = 1;
    for (auto& kv : M.index) {
      if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0) {
        if (kv.first != "trunk.dialect.translateConformers") af3Own = 0;
        bool ok = false;
        for (const char* a : allow) if (kv.first == a) { ok = true; break; }
        if (!ok) af3OrOb0 = 0;
      }
    }
  }
  return { af3Own == 1, af3OrOb0 == 1 };
}
inline void preGLtGemm(const void* A, const void* B, half* C, const half* bias,
                       int M, int N, int K, bool fp8, const float* dScaleA = nullptr, const float* dScaleB = nullptr,
                       bool planOnly = false, bool forceF32 = false) {      // (planOnly: the shape's algorithm and the workspace, no product)
  static LF_TLS cublasLtHandle_t lt = nullptr;
  if (!lt) CB(cublasLtCreate(&lt));
  const bool useF16Acc = !fp8 && !forceF32 && preGF16Active();
  const size_t wsSize = 4ull << 20;
  void* ws = scratch<uint8_t>("pre.ltws", wsSize);
  cublasLtMatmulDesc_t op;
  CB(cublasLtMatmulDescCreate(&op, useF16Acc ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, useF16Acc ? CUDA_R_16F : CUDA_R_32F));
  const cublasOperation_t ta = fp8 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (fp8) {
    const int8_t fast = 1;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA, sizeof(dScaleA)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB, sizeof(dScaleB)));
  }
  const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
  const void* bp = bias;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)));
  const cudaDataType_t dt = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16F;
  cublasLtMatrixLayout_t la, lb, lc;
  CB(cublasLtMatrixLayoutCreate(&la, dt, fp8 ? K : M, fp8 ? M : K, fp8 ? K : M));
  CB(cublasLtMatrixLayoutCreate(&lb, dt, K, N, K));
  CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, M, N, M));
  struct AlgoKey { int M, N, K; bool fp8, f16; bool operator<(const AlgoKey& o) const { return std::tie(M, N, K, fp8, f16) < std::tie(o.M, o.N, o.K, o.fp8, o.f16); } };
  // state: 0 = unprobed, 1 = algo cached, -1 = unsupported (fallback to F32)
  static LF_TLS std::map<AlgoKey, std::pair<cublasLtMatmulAlgo_t, int>> algoCache;
  auto& entry = algoCache[{ M, N, K, fp8, useF16Acc }];
  if (entry.second == 0) {
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (useF16Acc && hst == CUBLAS_STATUS_NOT_SUPPORTED) { got = 0; }
    else CB(hst);
    int pick = -1, pickAlt = -1, pickAlt2 = -1;
    // Prefer Hopper's large WGMMA tiles (421 for 73k FP16, 419 for 36k FP16, 423 for FP8) when offered by heuristic,
    // falling back to tile 20 for chunked 16-bit N=14400 (where 421/419 are absent and default 209 loses ~1.3 ms; byte-exact).
    // With CUBLAS_COMPUTE_16F (useF16Acc), res[0] picks the fastest Hopper FP16-accum WGMMA tile directly (~672-678 TF/s).
    const int wantTile = fp8 ? 423 : (useF16Acc ? 0 : (M >= 65536 ? 421 : 419));
    const int altTile = (!fp8 && !useF16Acc && M >= 36864 && N >= 12000) ? 20 : 0;
    // (16-bit products of under 12,000 rows where 421 / 419 are not offered - a window's row counts (a loop body's levels,
    // preGFill) and the whole table's short last chunk alike, the plan is keyed by shape: 20, then 29. At a window's
    // 4,800 rows the default 209 loses 3.5 ms a fold (1,200 tokens), 465 at 2,400 rows 1.6 (600), GH200. The products'
    // bytes do not depend on the tile)
    const bool winTiles = !fp8 && !useF16Acc && M >= 36864 && N < 12000;
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsSize) continue;
      if (pick < 0) pick = i;
      int tile = 0; size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS) {
        if (wantTile && tile == wantTile) { pick = i; pickAlt = pickAlt2 = -1; break; }
        if (altTile && pickAlt < 0 && tile == altTile) pickAlt = i;
        if (winTiles && pickAlt < 0 && tile == 20) pickAlt = i;
        if (winTiles && pickAlt2 < 0 && tile == 29) pickAlt2 = i;
      }
    }
    if (pickAlt >= 0) pick = pickAlt;
    else if (pickAlt2 >= 0) pick = pickAlt2;
    if (pick >= 0) { entry.first = res[pick].algo; entry.second = 1; }
    else if (useF16Acc) entry.second = -1;
  }
  if (useF16Acc && entry.second < 0) {
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
    preGLtGemm(A, B, C, bias, M, N, K, fp8, dScaleA, dScaleB, planOnly, true);
    return;
  }
  const float one = 1.f, zero = 0.f;
  const __half hOne = __float2half(1.f), hZero = __float2half(0.f);
  const void* pA = useF16Acc ? (const void*)&hOne : (const void*)&one;
  const void* pB = useF16Acc ? (const void*)&hZero : (const void*)&zero;
  if (!planOnly) {
    const cublasStatus_t mst = cublasLtMatmul(lt, op, pA, A, la, B, lb, pB, C, lc, C, lc, entry.second > 0 ? &entry.first : nullptr, ws, wsSize, STREAM);
    if (useF16Acc && mst == CUBLAS_STATUS_NOT_SUPPORTED && !capturingNow()) {
      entry.second = -1;
      cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
      cublasLtMatmulDescDestroy(op);
      preGLtGemm(A, B, C, bias, M, N, K, fp8, dScaleA, dScaleB, planOnly, true);
      return;
    }
    CB(mst);
  }
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulDescDestroy(op);
}
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
// #707: wNorm INT8 (s8.s8.s32) Hopper WGMMA kernel + balanced power-of-two per-channel gauge (Arm K).
// Strict 8a2-only path (useRaw8 && allowApprox2 && hopperKernels); AF3_PRE_G_WN8=0 reverts to cuBLASLt FP16.
namespace prewn8 {
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int8_t q8Clamp(float v) {
  int q = __float2int_rn(v);
  if (q > 127) q = 127;
  else if (q < -127) q = -127;
  return (int8_t)q;
}

// Cached once per wNorm pointer: channel maxima max_n |W[k, n]| + nonfinite check on W and bias.
__global__ void preWn8WChanMaxK(const half* __restrict__ wn, const half* __restrict__ bn,
                                int N, uint32_t* __restrict__ dWMaxBits, uint32_t* __restrict__ dWBad) {
  const int k = blockIdx.x, tid = threadIdx.x;
  float mx = 0.f;
  int bad = 0;
  const half* row = wn + (size_t)k * N;
  for (int n = tid; n < N; n += 256) {
    const uint16_t u = __half_as_ushort(row[n]);
    if ((u & 0x7c00u) == 0x7c00u) bad = 1;
    else mx = fmaxf(mx, fabsf(__half2float(__ushort_as_half(u))));
    if (k == 0) {
      const uint16_t bu = __half_as_ushort(bn[n]);
      if ((bu & 0x7c00u) == 0x7c00u) bad = 1;
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  bad = __any_sync(~0u, bad);
  __shared__ float sMx[8];
  __shared__ int sBad[8];
  if ((tid & 31) == 0) { sMx[tid >> 5] = mx; sBad[tid >> 5] = bad; }
  __syncthreads();
  if (tid < 8) {
    float v = sMx[tid];
    int b = sBad[tid];
    for (int o = 4; o; o >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
      b |= __shfl_xor_sync(0xffu, b, o);
    }
    if (tid == 0) {
      dWMaxBits[k] = __float_as_uint(v);
      if (b) atomicOr(dWBad, 1u);
    }
  }
}

// Per-fold global channel maxima over ALL rows = S * n of LayerNormed pre.cn [rows, 384].
// 132 CTAs x 384 threads: 100% coalesced 768B row reads, 132 atomics/channel (zero contention).
__global__ void __launch_bounds__(384)
preWn8XChanMaxK(const half* __restrict__ cn, size_t rows, uint32_t* __restrict__ dXMaxBits, uint32_t* __restrict__ dBad) {
  const int k = threadIdx.x;
  float mx = 0.f;
  int bad = 0;
  for (size_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const uint16_t u = __half_as_ushort(cn[r * 384 + k]);
    if ((u & 0x7c00u) == 0x7c00u) bad = 1;
    else mx = fmaxf(mx, fabsf(__half2float(__ushort_as_half(u))));
  }
  if (mx > 0.f) atomicMax(dXMaxBits + k, __float_as_uint(mx));
  if (bad) atomicOr(dBad, 1u);
}

// Balanced power-of-two channel gauge: g_k = 2^round(0.5 * log2(max|W_k| / max|x_k|)), clamped to [-16, 16].
__global__ void preWn8GaugeK(const uint32_t* __restrict__ dWMaxBits, const uint32_t* __restrict__ dXMaxBits,
                             float* __restrict__ dG, float* __restrict__ dInvG) {
  const int k = threadIdx.x;
  if (k >= 384) return;
  const float wm = __uint_as_float(dWMaxBits[k]);
  const float xm = __uint_as_float(dXMaxBits[k]);
  float gk = 1.f, invGk = 1.f;
  if (wm > 0.f && xm > 0.f && isfinite(wm) && isfinite(xm)) {
    float e = roundf(0.5f * log2f(wm / xm));
    e = fminf(fmaxf(e, -16.f), 16.f);
    gk = exp2f(e);
    invGk = exp2f(-e);
  }
  dG[k] = gk;
  dInvG[k] = invGk;
}

// Fresh weight repack per fold: wn [384, N] half -> W8 [N, 384] int8 + wScale [N] float (1 scale/col, FP32 scaling).
__global__ void __launch_bounds__(256)
preWn8PackWK(const half* __restrict__ wn, const float* __restrict__ dInvG,
             int8_t* __restrict__ W8, float* __restrict__ wScale, int N) {
  extern __shared__ float smPack[];
  float* sW = smPack;                // 32 * 385 floats (0 bank conflicts on transpose)
  float* sInvG = sW + 32 * 385;      // 384 floats
  float* sMax = sInvG + 384;         // 8 * 32 floats
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * 32;
  for (int i = tid; i < 384; i += 256) sInvG[i] = dInvG[i];
  __syncthreads();

  float cmax = 0.f;
  const int col = n0 + lane;
#pragma unroll 4
  for (int k = warp; k < 384; k += 8) {
    const float v = __half2float(wn[(size_t)k * N + col]) * sInvG[k];
    cmax = fmaxf(cmax, fabsf(v));
    sW[lane * 385 + k] = v;
  }
  sMax[warp * 32 + lane] = cmax;
  __syncthreads();

  if (tid < 32) {
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, sMax[w * 32 + tid]);
    wScale[n0 + tid] = m > 0.f ? (m * (1.f / 127.f)) : 0.f;
    sMax[tid] = m > 0.f ? (127.f / m) : 0.f;
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int lc = warp * 4 + c;
    const float inv = sMax[lc];
    const float* src = sW + lc * 385;
    uint32_t* dst = reinterpret_cast<uint32_t*>(W8 + (size_t)(n0 + lc) * 384);
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      const int k0 = t * 128 + lane * 4;
      const uint32_t b0 = (uint8_t)q8Clamp(src[k0 + 0] * inv);
      const uint32_t b1 = (uint8_t)q8Clamp(src[k0 + 1] * inv);
      const uint32_t b2 = (uint8_t)q8Clamp(src[k0 + 2] * inv);
      const uint32_t b3 = (uint8_t)q8Clamp(src[k0 + 3] * inv);
      dst[t * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
}

// Per-row activation pack: cn [rows, 384] half -> X8 [rows, 384] int8 + xScale [rows] float (FP32 gauge + scale).
__global__ void __launch_bounds__(256)
preWn8PackXK(const half* __restrict__ cn, const float* __restrict__ dG,
             int8_t* __restrict__ X8, float* __restrict__ xScale, size_t rows) {
  __shared__ float sG[384];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 384; i += 256) sG[i] = dG[i];
  __syncthreads();

  const size_t r = (size_t)blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const uint2* src = reinterpret_cast<const uint2*>(cn + r * 384);
  float v[12];
  float rmax = 0.f;
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const uint2 u = src[t * 32 + lane];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const int k0 = t * 128 + lane * 4;
    v[t * 4 + 0] = f0.x * sG[k0 + 0];
    v[t * 4 + 1] = f0.y * sG[k0 + 1];
    v[t * 4 + 2] = f1.x * sG[k0 + 2];
    v[t * 4 + 3] = f1.y * sG[k0 + 3];
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v[t * 4 + 0]), fabsf(v[t * 4 + 1])),
                             fmaxf(fabsf(v[t * 4 + 2]), fabsf(v[t * 4 + 3]))));
  }
  for (int o = 16; o; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(~0u, rmax, o));
  const float sc = rmax > 0.f ? (rmax * (1.f / 127.f)) : 0.f;
  const float inv = rmax > 0.f ? (127.f / rmax) : 0.f;
  if (lane == 0) xScale[r] = sc;
  uint32_t* dst = reinterpret_cast<uint32_t*>(X8 + r * 384);
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const uint32_t b0 = (uint8_t)q8Clamp(v[t * 4 + 0] * inv);
    const uint32_t b1 = (uint8_t)q8Clamp(v[t * 4 + 1] * inv);
    const uint32_t b2 = (uint8_t)q8Clamp(v[t * 4 + 2] * inv);
    const uint32_t b3 = (uint8_t)q8Clamp(v[t * 4 + 3] * inv);
    dst[t * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

struct ParamsS8 {
  CUtensorMap tmA, tmB, tmD;
  const float* rowSc;
  const float* wSc;
  const half* bias;
  int M, N;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void barInit(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, int phase) {
  uint32_t a = su(b);
  asm volatile("{\n .reg .pred p;\n L_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra D_%=;\n bra L_%=;\n D_%=:\n}\n"
               :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void tmaLoad2D(uint32_t dst, const CUtensorMap* tm, uint64_t* b, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(su(b)) : "memory");
}
__device__ __forceinline__ void tmaStore2D(const CUtensorMap* tm, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
               :: "l"(tm), "r"(c0), "r"(c1), "r"(src) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t addr) {
  return ((uint64_t)((addr >> 4) & 0x3fffu)) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int SD>
__device__ __forceinline__ void igmma256(int32_t (&d)[128], uint64_t a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63]),
      "+r"(d[64]),"+r"(d[65]),"+r"(d[66]),"+r"(d[67]),"+r"(d[68]),"+r"(d[69]),"+r"(d[70]),"+r"(d[71]),
      "+r"(d[72]),"+r"(d[73]),"+r"(d[74]),"+r"(d[75]),"+r"(d[76]),"+r"(d[77]),"+r"(d[78]),"+r"(d[79]),
      "+r"(d[80]),"+r"(d[81]),"+r"(d[82]),"+r"(d[83]),"+r"(d[84]),"+r"(d[85]),"+r"(d[86]),"+r"(d[87]),
      "+r"(d[88]),"+r"(d[89]),"+r"(d[90]),"+r"(d[91]),"+r"(d[92]),"+r"(d[93]),"+r"(d[94]),"+r"(d[95]),
      "+r"(d[96]),"+r"(d[97]),"+r"(d[98]),"+r"(d[99]),"+r"(d[100]),"+r"(d[101]),"+r"(d[102]),"+r"(d[103]),
      "+r"(d[104]),"+r"(d[105]),"+r"(d[106]),"+r"(d[107]),"+r"(d[108]),"+r"(d[109]),"+r"(d[110]),"+r"(d[111]),
      "+r"(d[112]),"+r"(d[113]),"+r"(d[114]),"+r"(d[115]),"+r"(d[116]),"+r"(d[117]),"+r"(d[118]),"+r"(d[119]),
      "+r"(d[120]),"+r"(d[121]),"+r"(d[122]),"+r"(d[123]),"+r"(d[124]),"+r"(d[125]),"+r"(d[126]),"+r"(d[127])
    : "l"(a), "l"(b), "n"(SD));
}
#endif

// N-stationary persistent m64n256k32.s32.s8.s8 WGMMA GEMM (K=384, N%256==0) with SWIZZLE_128B TMA store.
__global__ void __launch_bounds__(384, 1) preWn8_n256K(const __grid_constant__ ParamsS8 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NST_A = 3;
  constexpr int AB = 128 * 128;    // 16 KiB per 128-K chunk
  constexpr int BB = 256 * 128;    // 32 KiB per 128-K chunk
  constexpr int OB = 64 * 128 * 2; // 16 KiB per 128-col half
  extern __shared__ __align__(1024) uint8_t smGemm[];
  uint8_t* sB = smGemm;                                 // 96 KiB
  uint8_t* sA = sB + 3 * BB;                            // 48 KiB
  uint8_t* sOut = sA + NST_A * AB;                      // 64 KiB
  float* sWsc = reinterpret_cast<float*>(sOut + 4 * OB); // 1024 B
  float* sBias = sWsc + 256;                             // 1024 B
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sBias + 256);
  uint64_t* bEmpty = bFull + 1;
  uint64_t* aFull = bEmpty + 1;
  uint64_t* aEmpty = aFull + NST_A;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nTiles = p.N >> 8;
  const int mTiles = (p.M + 127) / 128;
  const int totalMT = nTiles * mTiles;
  const int tBeg = ((int)blockIdx.x * totalMT) / (int)gridDim.x;
  const int tEnd = (((int)blockIdx.x + 1) * totalMT) / (int)gridDim.x;

  if (tid == 0) {
    barInit(bFull, 1); barInit(bEmpty, 2);
    for (int s = 0; s < NST_A; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tBeg >= tEnd) return;
  const int ntBeg = tBeg / mTiles, ntEnd = (tEnd - 1) / mTiles;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 0) {
      int aStep = 0;
      for (int nt = ntBeg, wIter = 0; nt <= ntEnd; ++nt, ++wIter) {
        const int mBeg = (nt == ntBeg) ? (tBeg % mTiles) : 0;
        const int mEnd = (nt == ntEnd) ? (((tEnd - 1) % mTiles) + 1) : mTiles;
        if (wIter > 0) barWait(bEmpty, (wIter - 1) & 1);
        const int n0 = nt * 256;
        barExpect(bFull, 3 * BB);
#pragma unroll
        for (int kc = 0; kc < 3; ++kc) {
          tmaLoad2D(su(sB + kc * BB),             &p.tmB, bFull, kc * 128, n0);
          tmaLoad2D(su(sB + kc * BB + 128 * 128), &p.tmB, bFull, kc * 128, n0 + 128);
        }
        for (int mt = mBeg; mt < mEnd; ++mt) {
          const int m0 = mt * 128;
#pragma unroll
          for (int kc = 0; kc < 3; ++kc) {
            const int st = aStep % NST_A, ph = (aStep / NST_A) & 1;
            if (aStep >= NST_A) barWait(aEmpty + st, ph ^ 1);
            barExpect(aFull + st, AB);
            tmaLoad2D(su(sA + st * AB),            &p.tmA, aFull + st, kc * 128, m0);
            tmaLoad2D(su(sA + st * AB + 64 * 128), &p.tmA, aFull + st, kc * 128, m0 + 64);
            ++aStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n");
  const int cwg = wg - 1, ltid = tid - 128, g = lane >> 2, tig = lane & 3, row0 = wiw * 16 + g, row1 = row0 + 8;
  int aStep = 0;
  for (int nt = ntBeg, wIter = 0; nt <= ntEnd; ++nt, ++wIter) {
    const int mBeg = (nt == ntBeg) ? (tBeg % mTiles) : 0;
    const int mEnd = (nt == ntEnd) ? (((tEnd - 1) % mTiles) + 1) : mTiles;
    const int n0 = nt * 256;
    sBias[ltid] = __half2float(p.bias[n0 + ltid]);
    sWsc[ltid]  = p.wSc[n0 + ltid];
    barWait(bFull, wIter & 1);
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    for (int mt = mBeg; mt < mEnd; ++mt) {
      const int m0 = mt * 128 + cwg * 64, r0 = m0 + row0, r1 = m0 + row1;
      const float rsc0 = (r0 < p.M) ? __ldg(p.rowSc + r0) : 0.f;
      const float rsc1 = (r1 < p.M) ? __ldg(p.rowSc + r1) : 0.f;
      int32_t iacc[128];
#pragma unroll
      for (int kc = 0; kc < 3; ++kc) {
        const int st = aStep % NST_A, ph = (aStep / NST_A) & 1;
        barWait(aFull + st, ph);
        const uint32_t aBase = su(sA + st * AB + cwg * 64 * 128);
        const uint32_t bBase = su(sB + kc * BB);
        wgFence();
        if (kc == 0) igmma256<0>(iacc, desc128(aBase +  0), desc128(bBase +  0));
        else         igmma256<1>(iacc, desc128(aBase +  0), desc128(bBase +  0));
        igmma256<1>(iacc, desc128(aBase + 32), desc128(bBase + 32));
        igmma256<1>(iacc, desc128(aBase + 64), desc128(bBase + 64));
        igmma256<1>(iacc, desc128(aBase + 96), desc128(bBase + 96));
        wgCommit();
        if (kc > 0) {
          wgWait<1>();
          if ((tid & 127) == 0) barArrive(aEmpty + ((aStep - 1) % NST_A));
        }
        ++aStep;
      }
      wgWait<0>();
      if ((tid & 127) == 0) barArrive(aEmpty + ((aStep - 1) % NST_A));
      if (m0 >= p.M) continue;

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if ((tid & 127) == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(cwg + 2) : "memory");
        uint8_t* myOut = sOut + (cwg * 2 + h) * OB;
        half2* o0L = reinterpret_cast<half2*>(myOut + row0 * 128);
        half2* o1L = reinterpret_cast<half2*>(myOut + row1 * 128);
        half2* o0R = reinterpret_cast<half2*>(myOut + 8192 + row0 * 128);
        half2* o1R = reinterpret_cast<half2*>(myOut + 8192 + row1 * 128);
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
          const int j = h * 16 + jj;
          const float2 bs = *reinterpret_cast<const float2*>(sBias + j * 8 + tig * 2);
          const float2 ws = *reinterpret_cast<const float2*>(sWsc  + j * 8 + tig * 2);
          const int swc = ((jj & 7) ^ g) * 4 + tig;
          const half2 h0 = __floats2half2_rn(fmaf((float)iacc[4*j+0], rsc0*ws.x, bs.x), fmaf((float)iacc[4*j+1], rsc0*ws.y, bs.y));
          const half2 h1 = __floats2half2_rn(fmaf((float)iacc[4*j+2], rsc1*ws.x, bs.x), fmaf((float)iacc[4*j+3], rsc1*ws.y, bs.y));
          if (jj < 8) { o0L[swc] = h0; o1L[swc] = h1; } else { o0R[swc] = h0; o1R[swc] = h1; }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(cwg + 2) : "memory");
        if ((tid & 127) == 0) {
          tmaStore2D(&p.tmD, su(myOut),        n0 + h * 128,      m0);
          tmaStore2D(&p.tmD, su(myOut) + 8192, n0 + h * 128 + 64, m0);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    }
    // Both consumer WGs must finish reading sBias/sWsc/sB before next nt overwrites them.
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if ((tid & 127) == 0) barArrive(bEmpty);
  }
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

struct CachedWMax { uint32_t* dMaxBits = nullptr; bool bad = false; };
inline CachedWMax getWChanMax(const half* wn, const half* bn, int N) {
  static std::map<const half*, CachedWMax> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second.dMaxBits) cudaFree(kv.second.dMaxBits);
    cache.clear();
  }), true);
  (void)hook;
  auto it = cache.find(wn);
  if (it != cache.end()) return it->second;
  CachedWMax c{};
  CK(cudaMalloc(&c.dMaxBits, 385 * sizeof(uint32_t)));
  CK(cudaMemsetAsync(c.dMaxBits, 0, 385 * sizeof(uint32_t), STREAM));
  preWn8WChanMaxK<<<384, 256, 0, STREAM>>>(wn, bn, N, c.dMaxBits, c.dMaxBits + 384);
  uint32_t hBad = 0;
  CK(cudaMemcpyAsync(&hBad, c.dMaxBits + 384, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  c.bad = (hBad != 0);
  cache[wn] = c;
  return c;
}

inline int smCount() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    if (n <= 0) n = 132;
  }
  return n;
}

inline void makeMap2D(CUtensorMap* m, const void* ptr, int rows, int cols, int boxR, int boxC,
                      CUtensorMapDataType dt, int eb) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols * (cuuint64_t)eb };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "prewn8: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

inline void ensureAttr() {
  constexpr size_t SMEM_PACKW = (32 * 385 + 384 + 8 * 32) * sizeof(float);
  constexpr size_t SMEM_N256  = 3 * 256 * 128 + 3 * 128 * 128 + 4 * 64 * 128 * 2 + 3072;
  static LF_TLS bool aPack = false, aGemm = false;
  if (!aPack) { smemAttrNamed(preWn8PackWK, SMEM_PACKW, "prewn8::preWn8PackWK"); aPack = true; }
  if (!aGemm) { smemAttrNamed(preWn8_n256K, SMEM_N256,  "prewn8::preWn8_n256K"); aGemm = true; }
}

inline void gemm(const int8_t* X8, const float* rowSc, const int8_t* W8, const float* wSc,
                 const half* bias, half* D, int M, int N, bool planOnly = false) {
  constexpr size_t SMEM_N256 = 3 * 256 * 128 + 3 * 128 * 128 + 4 * 64 * 128 * 2 + 3072;
  ensureAttr();
  if (planOnly || M <= 0 || N <= 0) return;
  ParamsS8 p{};
  makeMap2D(&p.tmA, X8, M, 384, 64, 128, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);
  makeMap2D(&p.tmB, W8, N, 384, 128, 128, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);
  makeMap2D(&p.tmD, D,  M, N,   64, 64,  CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2);
  p.rowSc = rowSc; p.wSc = wSc; p.bias = bias; p.M = M; p.N = N;
  const int totalMT = (N >> 8) * ((M + 127) / 128);
  const int grid = std::min(smCount(), std::max(1, totalMT));
  preWn8_n256K<<<(unsigned)grid, 384, SMEM_N256, STREAM>>>(p);
}
} // namespace prewn8
#endif

// the window's inputs: `levels` levels' rows of the compact tables from level s on (s read from the sampler's loop state when
// that is given - a loop body's first kernel, launched without early start, so the step index is the one the body before left)
__global__ void preGWinCopyK(const int* __restrict__ dStepIdx, int sHost, size_t wordsH, size_t words8, int levels, int sBase, int sMax,
                             size_t baseRow, size_t Cc,
                             const uint64_t* __restrict__ cn, uint64_t* __restrict__ cnWin,
                             const uint64_t* __restrict__ condT, uint64_t* __restrict__ condTWin,
                             const uint64_t* __restrict__ cond8, uint64_t* __restrict__ cond8Win,
                             const uint64_t* __restrict__ cn8 = nullptr, uint64_t* __restrict__ cn8Win = nullptr,
                             const float* __restrict__ cn8Sc = nullptr, float* __restrict__ cn8ScWin = nullptr,
                             size_t rowsPerLevel = 0) {
  const int s = dStepIdx ? dStepIdx[0] : sHost;
  const int sRel = s >= sBase ? (s - sBase) : 0;
  const int sLim = sMax >= sBase ? (sMax - sBase) : 0;
  const size_t baseH = (baseRow * Cc) >> 2;
  const size_t base8 = (baseRow * Cc) >> 3;
  const size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x;      // (an 8-byte word of the window)
  if ((cn || condT) && w < wordsH * levels) {
    size_t level = (size_t)sRel + w / wordsH; if (level > (size_t)sLim) level = (size_t)sLim;     // (past the schedule: its last level, unread)
    const size_t src = baseH + level * wordsH + w % wordsH;
    if (cn) cnWin[w] = cn[src];
    if (condT) condTWin[w] = condT[src];
  }
  if ((cond8 || cn8) && w < words8 * levels) {
    size_t level = (size_t)sRel + w / words8; if (level > (size_t)sLim) level = (size_t)sLim;
    const size_t src = base8 + level * words8 + w % words8;
    if (cond8) cond8Win[w] = cond8[src];
    if (cn8) cn8Win[w] = cn8[src];
  }
  if (cn8Sc && w < rowsPerLevel * levels) {
    size_t level = (size_t)sRel + w / rowsPerLevel; if (level > (size_t)sLim) level = (size_t)sLim;
    cn8ScWin[w] = cn8Sc[baseRow + level * rowsPerLevel + w % rowsPerLevel];
  }
}
inline void preGFill(DiffusionFold& f, const int* dStepIdx, int s, int levels, bool planOnly = false, bool tomaActive = false) {
  if (levels > f.preWin) { fprintf(stderr, "conditioning window of %d levels asked for %d\n", f.preWin, levels); lfExit(1); }
  const bool useToma = tomaActive && f.preTomaSteps > 0 && f.preTomaNm > 0;
  const size_t n = (size_t)(useToma ? f.preTomaNm : f.n);
  const size_t baseRow = (!useToma && f.preTomaSteps > 0) ? f.preTomaBaseRow : 0u;
  const int sBase = (!useToma && f.preTomaSteps > 0) ? f.preTomaSteps : 0;
  const int sMax = useToma ? (f.preTomaSteps - 1) : (f.preS - 1);
  const size_t perLevel = n * f.preCc, wordsH = perLevel >> 2, words8 = perLevel >> 3;
  const size_t nCopy = (f.preCn || f.preCondT) ? (wordsH * levels) : (words8 * levels);
  if (!planOnly)
  preGWinCopyK<<<blocks(nCopy), 256, 0, STREAM>>>(dStepIdx, s, wordsH, words8, levels, sBase, sMax, baseRow, (size_t)f.preCc,
      reinterpret_cast<const uint64_t*>(f.preCn), reinterpret_cast<uint64_t*>(f.preCnWin),
      reinterpret_cast<const uint64_t*>(f.preCondT), reinterpret_cast<uint64_t*>(f.preCondTWin),
      reinterpret_cast<const uint64_t*>(f.preCond8), reinterpret_cast<uint64_t*>(f.preCond8Win),
      reinterpret_cast<const uint64_t*>(f.preCn8), reinterpret_cast<uint64_t*>(f.preCn8Win),
      f.preCn8Sc, f.preCn8ScWin, n);
  // (a product stays under 2^30 elements, as the whole table's chunks do: whole levels a call)
  const size_t rows = (size_t)levels * n, Cc = (size_t)f.preCc;
  const size_t perN = std::max(n, ((size_t)1 << 30) / (size_t)f.preLdn / n * n), perR = std::max(n, ((size_t)1 << 30) / (size_t)f.preLdr / n * n);
  for (size_t r0 = 0; r0 < rows; r0 += perN) {
    const int r = (int)std::min(perN, rows - r0);
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
    if (f.preWn8) prewn8::gemm(f.preCn8Win + r0 * Cc, f.preCn8ScWin + r0, f.preWn8, f.preWn8Sc, f.preBn,
                               DT_PRE_GN + r0 * f.preLdn, r, f.preLdn, planOnly);
    else
#endif
    preGLtGemm(f.preWn, f.preCnWin + r0 * Cc, DT_PRE_GN + r0 * f.preLdn, f.preBn, f.preLdn, r, f.preCc, false,
               nullptr, nullptr, planOnly, !f.preNorm16Safe);
  }
  for (size_t r0 = 0; r0 < rows; r0 += perR) {
    const int r = (int)std::min(perR, rows - r0);
    if (f.preCond8) preGLtGemm(f.preW8, f.preCond8Win + r0 * Cc, DT_PRE_GR + r0 * f.preLdr, f.preBr, f.preLdr, r, f.preCc, true,
                               f.preDInvSc, f.preDInvScX, planOnly);
    else preGLtGemm(f.preWr, f.preCondTWin + r0 * Cc, DT_PRE_GR + r0 * f.preLdr, f.preBr, f.preLdr, r, f.preCc, false,
                    nullptr, nullptr, planOnly, !f.preRaw16Safe);
  }
}
inline bool prepareToma(DiffusionFold& f, int tomaSteps, bool enabled) {
  f.toma2[0] = TomaPlan{};
  f.toma2[1] = TomaPlan{};
  f.tomaAnchors = 0; f.tomaAnchorPctCfg = 0; f.tomaChains = 0;
  f.tomaFallback = "none";
  if (tomaSteps <= 0 || !enabled) { f.tomaFallback = !enabled ? "disabled" : "tomaSteps=0"; return false; }
  if (!tomaIdentity() && tomaNaGuardOn() && batchHasNucleicAcid()) { f.tomaFallback = "na_guard"; return false; }
  const std::string Tn = "diffusion.transformer";
  const int n = f.n;
  static const int minN = getenv("AF3_TOMA_MIN_N") ? atoi(getenv("AF3_TOMA_MIN_N")) : (fp8TriHopper() ? 193 : 0);   // (8a2: faster from 182 tokens on, slower at 170 and below)
  if (!tomaIdentity() && n < minN) { f.tomaFallback = "n<minN"; return false; }
  const int C = (int)M.meta(Tn + ".channels");
  const int perToken = (int)M.meta("diffusion.perTokenChannels");
  const int heads = (int)M.meta(Tn + ".heads");
  const int D = (int)M.meta(Tn + ".dimension");
  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out") ||
                       M.has("oracle.stages.stages.transformer.act");
  if (!DIFF_HALF || splitTokens() || sh::DLO >= 0 || ADA_RAW || M.flag(Tn + ".noResidual") ||
      M.flag("trunk.dialect.structuralTokens") || needTap) { f.tomaFallback = "unsupported_mode"; return false; }
  if (C != 768 || perToken != 768 || heads != 16 || D != 48) { f.tomaFallback = "unsupported_shape"; return false; }
  TransformerCache& tc = TCACHE;
  if (!tc.ready || tc.pn16 != nullptr || tc.oneBlock || tc.nblocks <= 0 || (int)tc.biasHalf.size() != tc.nblocks || !tc.biasHalf[0]) {
    f.tomaFallback = "tcache_ineligible";
    return false;
  }

  const bool idMode = tomaIdentity();
  const int keepEnds = tomaKeepEnds();
  const int bmode = tomaBmode();
  const int grp = tomaGroup();
  const size_t sn = (size_t)n;
  const int* asymId = (M.has("batch.asymId") && M.len("batch.asymId") >= sn) ? M.i("batch.asymId") : nullptr;
  if (!idMode && !asymId) { f.tomaFallback = "no_asymId"; return false; }
  const float* seqMask = M.has("batch.seqMask") ? M.f("batch.seqMask") : nullptr;
  const size_t seqMaskLen = seqMask ? M.len("batch.seqMask") : 0;
  const int* isLig  = (M.has("batch.isLigand") && M.len("batch.isLigand") >= sn) ? M.i("batch.isLigand") : nullptr;
  const int* isDna  = (M.has("batch.isDna") && M.len("batch.isDna") >= sn) ? M.i("batch.isDna") : nullptr;
  const int* isRna  = (M.has("batch.isRna") && M.len("batch.isRna") >= sn) ? M.i("batch.isRna") : nullptr;
  const int* isMod  = (M.has("batch.isModified") && M.len("batch.isModified") >= sn) ? M.i("batch.isModified") : nullptr;

  auto isLive = [&](int i) -> bool {
    return !seqMask || (size_t)i >= seqMaskLen || seqMask[i] > 0.f;
  };
  auto isStdProt = [&](int i) -> bool {
    if (idMode) return false;
    if (!isLive(i)) return false;
    if (isLig && isLig[i]) return false;
    if (isDna && isDna[i]) return false;
    if (isRna && isRna[i]) return false;
    if (isMod && isMod[i]) return false;
    return true;
  };

  // Count distinct live chains; only multichain targets pay cross-chain bias anchor scoring.
  int nChains = 0;
  if (asymId) {
    std::set<int> chSet;
    for (int ii = 0; ii < n; ++ii) if (isLive(ii)) chSet.insert(asymId[ii]);
    nChains = (int)chSet.size();
  }
  f.tomaChains = nChains;

  // Rung 2 cross-chain t.pair anchor pinning (opt-in via AF3_TOMA_ANCHOR_PCT, default 0=off).
  const int anchorPct = (!idMode && asymId) ? tomaAnchorPct() : 0;
  f.tomaAnchorPctCfg = anchorPct;
  std::vector<uint8_t> isAnchor(n, 0u);
  int nAnchors = 0;
  if (anchorPct > 0 && nChains >= 2) {
    int* dAsym = scratch<int>("toma.asym", n);
    float* dScores = scratch<float>("toma.scores", n);
    CK(cudaMemcpyAsync(dAsym, asymId, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    std::vector<const void*> bPtrs(tc.nblocks);
    for (int bb = 0; bb < tc.nblocks; ++bb) bPtrs[bb] = tc.biasHalf[bb];
    toma2_cross_chain_scores(bPtrs.data(), tc.nblocks, heads, n, tc.stride, dAsym, dScores, STREAM);
    std::vector<float> hScores(n, -1e30f);
    CK(cudaMemcpyAsync(hScores.data(), dScores, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    std::vector<std::pair<float, int>> cand;
    cand.reserve(n);
    for (int ii = 0; ii < n; ++ii) {
      if (isStdProt(ii) && hScores[ii] > -1e20f) cand.push_back({ hScores[ii], ii });
    }
    const int kAnc = std::min((int)cand.size(), (anchorPct * n) / 100);
    if (kAnc > 0) {
      std::nth_element(cand.begin(), cand.begin() + kAnc, cand.end(),
                       [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                       });
      for (int kk = 0; kk < kAnc; ++kk) isAnchor[cand[kk].second] = 1u;
      nAnchors = kAnc;
    }
  }
  f.tomaAnchors = nAnchors;

  // Rung 1 (#1353) per-chain C^span + short-chain protection composes cleanly with Rung 2 cross-chain anchors.
  static const int tomaCocc = getenv("AF3_TOMA_COCC") ? atoi(getenv("AF3_TOMA_COCC")) : 0;
  static const bool hasTomaKeepEnv = getenv("AF3_TOMA_COCC_KEEP") != nullptr;
  static const float tomaCoccKeep = hasTomaKeepEnv ? std::clamp((float)atof(getenv("AF3_TOMA_COCC_KEEP")), 0.f, 0.95f) : 0.25f;
  static const float tomaWeakKeep = getenv("AF3_COCC_WEAK_KEEP") ? std::clamp((float)atof(getenv("AF3_COCC_WEAK_KEEP")), 0.f, 1.f) : -1.f;
  const bool useTomaCocc = (tomaCocc > 0 && TOMA_COCC_CTX.valid && TOMA_COCC_CTX.n == n);
  const float baseKeep = (TOMA_COCC_CTX.spanKeep >= 0.f && (TOMA_COCC_CTX.spanKeepExplicit || !hasTomaKeepEnv))
                       ? TOMA_COCC_CTX.spanKeep : tomaCoccKeep;
  const float effKeep = (tomaWeakKeep >= 0.f && TOMA_COCC_CTX.hasWeakIface) ? std::max(baseKeep, tomaWeakKeep) : baseKeep;
  auto isProtTok = [&](int idx) -> bool {
    if (isAnchor[idx]) return true;
    if (!useTomaCocc) return false;
    const float pct = TOMA_COCC_CTX.chainPct[idx];
    return pct >= 0.9999f || pct >= (1.f - effKeep);
  };

  auto buildPlan = [&](int phaseShift, const char* prefix, const char* leverName, TomaPlan& outTp, std::string& failReason) -> bool {
    std::vector<int> h_m0, h_m1, h_tok2m(n, -1);
    h_m0.reserve(n); h_m1.reserve(n);
    int pairs = 0, singles = 0;
    int i = 0;
    while (i < n) {
      if (!isStdProt(i)) {
        const int m = (int)h_m0.size();
        h_m0.push_back(i); h_m1.push_back(-1); h_tok2m[i] = m;
        ++singles; ++i;
        continue;
      }
      int segEnd = i + 1;
      const int chain = asymId ? asymId[i] : 0;
      while (segEnd < n && isStdProt(segEnd) && (!asymId || asymId[segEnd] == chain)) ++segEnd;
      const int segLen = segEnd - i;
      int p = i, pEnd = segEnd;
      if (keepEnds && segLen >= 2) {
        const int m = (int)h_m0.size();
        h_m0.push_back(p); h_m1.push_back(-1); h_tok2m[p] = m;
        ++singles; ++p;
        pEnd = segEnd - 1;
      }
      while (p < pEnd) {
        if (isProtTok(p)) {
          const int m = (int)h_m0.size();
          h_m0.push_back(p); h_m1.push_back(-1); h_tok2m[p] = m;
          ++singles; ++p;
          continue;
        }
        int runEnd = p + 1;
        while (runEnd < pEnd && !isProtTok(runEnd)) ++runEnd;
        int leadShift = phaseShift;
        while (leadShift >= 2 && p + 1 < runEnd) {
          const int m = (int)h_m0.size();
          h_m0.push_back(p); h_m1.push_back(p + 1);
          h_tok2m[p] = m; h_tok2m[p + 1] = m;
          ++pairs; p += 2; leadShift -= 2;
        }
        while (leadShift > 0 && p < runEnd) {
          const int m = (int)h_m0.size();
          h_m0.push_back(p); h_m1.push_back(-1); h_tok2m[p] = m;
          ++singles; ++p; --leadShift;
        }
        while (grp > 2 && p + grp <= runEnd) {
          const int m = (int)h_m0.size(); h_m0.push_back(p); h_m1.push_back(p + grp - 1);
          for (int q = 0; q < grp; ++q) h_tok2m[p + q] = m;
          ++pairs; p += grp;
        }
        while (p + 1 < runEnd) {
          const int m = (int)h_m0.size();
          h_m0.push_back(p); h_m1.push_back(p + 1);
          h_tok2m[p] = m; h_tok2m[p + 1] = m;
          ++pairs; p += 2;
        }
        while (p < runEnd) {
          const int m = (int)h_m0.size();
          h_m0.push_back(p); h_m1.push_back(-1); h_tok2m[p] = m;
          ++singles; ++p;
        }
      }
      while (p < segEnd) {
        const int m = (int)h_m0.size();
        h_m0.push_back(p); h_m1.push_back(-1); h_tok2m[p] = m;
        ++singles; ++p;
      }
      i = segEnd;
    }

    const int nm = (int)h_m0.size();
    if (nm <= 0 || (!idMode && (pairs < 4 || nm < 16))) { failReason = "too_few_pairs"; return false; }
    const int strideM = diffusionBiasStride(nm, heads, C);
    const size_t bElems = (size_t)heads * nm * strideM;
    const size_t needBias = (size_t)tc.nblocks * bElems * sizeof(half);
    if (!lever(leverName, needBias)) { failReason = "vram_lever"; return false; }

    TomaPlan tp{};
    tp.nm = nm; tp.pairs = pairs; tp.singletons = singles; tp.tomaSteps = tomaSteps;
    tp.stride = strideM;
    const std::string pfx(prefix);
    tp.d_m0 = scratch<int>(pfx + "m0", nm);
    tp.d_m1 = scratch<int>(pfx + "m1", nm);
    tp.d_tok2m = scratch<int>(pfx + "tok2m", n);
    CK(cudaMemcpyAsync(tp.d_m0, h_m0.data(), (size_t)nm * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(tp.d_m1, h_m1.data(), (size_t)nm * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(tp.d_tok2m, h_tok2m.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));

    tp.d_mask = scratch<float>(pfx + "mask", nm);
    tomaMergeMaskK<<<blocks(nm), 256, 0, STREAM>>>(f.seqMask, tp.d_mask, tp.d_m0, tp.d_m1, nm);

    tp.biasHalf.assign(tc.nblocks, nullptr);
    for (int b = 0; b < tc.nblocks; ++b)
      tp.biasHalf[b] = scratch<half>(pfx + "bh." + std::to_string(b), bElems);
    for (int b0 = 0; b0 < tc.nblocks; b0 += 24) {
      const int nb = std::min(24, tc.nblocks - b0);
      TomaBiasPack24 bp{};
      for (int k = 0; k < nb; ++k) { bp.src[k] = tc.biasHalf[b0 + k]; bp.dst[k] = tp.biasHalf[b0 + k]; }
      // Keep template BMODE matched with runtime bmode (pairs branch on bmode, groups > 2 on BMODE).
      if (bmode == 0)
        tomaPoolBias24K<0><<<dim3((unsigned)nm, (unsigned)heads, (unsigned)nb), 256, 0, STREAM>>>(
            bp, tp.d_m0, tp.d_m1, n, tc.stride, nm, strideM, bmode);
      else if (bmode == 2)
        tomaPoolBias24K<2><<<dim3((unsigned)nm, (unsigned)heads, (unsigned)nb), 256, 0, STREAM>>>(
            bp, tp.d_m0, tp.d_m1, n, tc.stride, nm, strideM, bmode);
      else
        tomaPoolBias24K<1><<<dim3((unsigned)nm, (unsigned)heads, (unsigned)nb), 256, 0, STREAM>>>(
            bp, tp.d_m0, tp.d_m1, n, tc.stride, nm, strideM, bmode);
    }

    // Optional packed 8-bit bias plane for merged token count nm (reuses tok90 SW64 path at nm >= 385)
    TransformerCache tcM{};
    tcM.ready = true; tcM.n = nm; tcM.nblocks = tc.nblocks; tcM.heads = heads; tcM.stride = strideM;
    tcM.biasHalf = tp.biasHalf;
    encodeAllBias8(tcM, nm, (pfx + "b8.").c_str());
    tp.bias8 = std::move(tcM.bias8);
    tp.stride8 = tcM.stride8;
    tp.ready = true;
    outTp = std::move(tp);
    return true;
  };

  std::string r0, r1;
  if (!buildPlan(0, "toma.", "diff.tomaBias", f.toma2[0], r0)) {
    f.tomaFallback = r0;
    return false;
  }
  if (!idMode && tomaStaggerOn()) {
    const int shift = std::max(1, grp / 2);
    if (!buildPlan(shift, "toma.p1.", "diff.tomaBias1", f.toma2[1], r1)) {
      f.toma2[1] = TomaPlan{};
      f.tomaFallback = std::string("stagger_fallback:") + r1;
    }
  }
  if (tomaTraceOn()) {
    fprintf(stderr, "[TOMA_INIT] n=%d nm_even=%d nm_odd=%d stagger=%d grp=%d anchors=%d(%.1f%%) pairs=%d singletons=%d stride_m=%d stride8_m=%d tomaSteps=%d bmode=%d id=%d\n",
            n, f.toma2[0].nm, f.toma2[1].ready ? f.toma2[1].nm : f.toma2[0].nm, (int)f.toma2[1].ready, grp,
            nAnchors, n > 0 ? (100.0 * (double)nAnchors / (double)n) : 0.0,
            f.toma2[0].pairs, f.toma2[0].singletons, f.toma2[0].stride, f.toma2[0].stride8, tomaSteps, bmode, (int)idMode);
  }
  return true;
}
inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels) {
  const std::string P = "diffusion.conditioning";
  int S = (int)levels.size(), n = f.n;
  int Cs = (int)M.meta(P + ".seqChannels"), Cse = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  if (Cs != Cse) { fprintf(stderr, "conditioning width %d against %d\n", Cs, Cse); lfExit(1); }
  if (!DCACHE.ready) diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, SIGMA_DATA, n, true);   // the base
  // every step's at once is steps x tokens rows - 1.8 GB at 100 steps and 2900 tokens - so where that does
  // not fit with room to spare each step makes its own (denoiseCore's !usePre path; a few small kernels)
  f.preSingle = f.preSnProj = nullptr;
  if (!lever("diff.precompute", (size_t)S * n * (2 * Cs + perToken) * 4, { "pre.single", "pre.snProj", "pre.sn" })) {
    releaseScratch({ "pre." }); f.usePre = false; return;
  }
  size_t nc = lenW(P + ".fourierWeight");
  float* lv = scratch<float>("pre.lv", S);
  CK(cudaMemcpyAsync(lv, levels.data(), S * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* e = scratch<float>("pre.e", (size_t)S * nc);
  float* en = scratch<float>("pre.en", (size_t)S * nc);
  float* proj = scratch<float>("pre.proj", (size_t)S * Cs);
  fourierBatchK<<<blocks((size_t)S * nc), 256, 0, STREAM>>>(lv, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc, S);
  layerNormSlow(e, en, S, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  linear<float, float>(en, proj, S, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  size_t rows = (size_t)S * n;
  f.preSingle = scratch<float>("pre.single", rows * Cs);
  f.preSnProj = scratch<float>("pre.snProj", rows * perToken);
  launchBasePlus(DCACHE.singleBase, proj, f.preSingle, S, n, Cs);
  const auto [af3OwnPre, af3OrOb0Pre] = preDialectAllow();
  const bool ob0ApproxOk = af3OrOb0Pre && preOb0ApproxActive();
  static const int prePt16Env = getenv("AF3_PRE_PT16") ? atoi(getenv("AF3_PRE_PT16")) : 1; // 0=f32, 1=f16-input/f32-acc on AF3+OB0 --approx
  const bool usePrePt16 = DIFF_HALF && ob0ApproxOk && (prePt16Env > 0);
  for (int k = 0; k < 2; ++k) plainTransition(f.preSingle, rows, Cs, 2, P + ".singleTransitions." + std::to_string(k), usePrePt16);
  singleFinalNorm(f.preSingle, rows);
  if (usePrePt16 && hasW("diffusion.singleCondEmbeddingNormScale")) {
    const float* off = Wopt("diffusion.singleCondEmbeddingNormOffset");
    const float* useOff = off;
    if (!useOff) {
      float* z = scratch<float>("pre.snZero", Cs);
      CK(cudaMemsetAsync(z, 0, (size_t)Cs * sizeof(float), STREAM));
      useOff = z;
    }
    half* snH = scratch<half>("pre.snH", rows * Cs);
    launchLayerNorm<float, half>(f.preSingle, snH, rows, Cs, W("diffusion.singleCondEmbeddingNormScale"), useOff);
    linear<half, float>(snH, f.preSnProj, rows, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  } else {
    float* sn = scratch<float>("pre.sn", rows * Cs);
    singleCondEmbeddingNorm(f.preSingle, sn, rows, Cs);
    linear<float, float>(sn, f.preSnProj, rows, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  if (mg::WORLD == 1 && sh::DLO < 0)
    releaseScratchStream({ "pre.lv", "pre.e", "pre.en", "pre.proj", "pre.sn", "pre.snH", "pre.snZero" });
  else
    releaseScratch({ "pre.lv", "pre.e", "pre.en", "pre.proj", "pre.sn", "pre.snH", "pre.snZero" });
  scratch<float>("dc.single", (size_t)n * Cs); scratch<float>("dn.snProj", (size_t)n * perToken);   // a step's slices land here
  f.preLevels = levels; f.usePre = true;
  // ...and every level's token-transformer conditioning products (LF_DT_OFF): one batch of the schedule's rows, in chunks of
  // levels so each GEMM stays a few thousand rows wide
  f.preG = false; f.preWin = 0; DT_PRE_GN = DT_PRE_GR = nullptr;
  f.preTomaSteps = 0; f.preTomaNm = 0; f.preTomaBaseRow = 0;
  f.preWn8 = f.preCn8 = nullptr; f.preCn8Win = nullptr; f.preWn8Sc = f.preCn8Sc = nullptr; f.preCn8ScWin = nullptr;
  static const bool preGOn = !(getenv("AF3_PRE_G") && !atoi(getenv("AF3_PRE_G")));
  static const bool preGLtOn = !(getenv("AF3_PRE_G_LT") && !atoi(getenv("AF3_PRE_G_LT")));
  TransformerCache& tc = TCACHE;
  const std::string Tn = "diffusion.transformer";
  if (preGOn && DIFF_HALF && tc.ready && !splitTokens() && sh::DLO < 0 && !ADA_RAW) {
    const int C = (int)M.meta(Tn + ".channels"), Cc = (int)M.meta(Tn + ".condChannels");
    const int ldn = tc.nblocks * 4 * C, ldr = tc.nblocks * 2 * C, Ca = (Cc + 1 + 7) / 8 * 8;
    const bool packToma = f.toma2[0].ready && f.toma2[0].tomaSteps > 0 && f.toma2[0].tomaSteps < S && Cc == Cs;
    const bool tomaStag = packToma && f.toma2[1].ready;
    const int tomaSteps = packToma ? f.toma2[0].tomaSteps : 0;
    const int tomaNm = packToma ? std::max(f.toma2[0].nm, tomaStag ? f.toma2[1].nm : 0) : 0;
    const size_t tomaBaseRow = (size_t)tomaSteps * tomaNm;
    const size_t gTotalRows = packToma ? (tomaBaseRow + (size_t)(S - tomaSteps) * n) : rows;
    const float* preSinglePrefix = f.preSingle;
    const size_t preSinglePrefixRows = packToma ? tomaBaseRow : gTotalRows;
    const float* preSingleTail = packToma ? (f.preSingle + (size_t)tomaSteps * n * Cc) : nullptr;
    const size_t preSingleTailRows = packToma ? (size_t)(S - tomaSteps) * n : 0u;
    // The products of every level at once are rows x 221 KB - 8.2 / 24.7 / 57.7 GiB at 200 / 600 / 1,400 tokens and 200
    // levels. Where that does not fit they are made a few levels at a time instead (a window: preGFill) - a body of the
    // sampler's loop, or one step of a host-driven sampler - by the same GEMMs on the same rows, so the fold's bytes are
    // the whole table's, in 0.17 / 0.49 / 1.15 GiB at four steps a body. The whole table stays the choice where it fits:
    // its few wide GEMMs are ~2 ms a fold cheaper than the window's two hundred narrow ones (400-1,200 tokens, GH200).
    // AF3_PRE_G_WIN=0: never a window; =n: a window of n levels (at least a body's) even where the table fits
    static const int preGWinEnv = getenv("AF3_PRE_G_WIN") ? atoi(getenv("AF3_PRE_G_WIN")) : -1;
    const bool ltForm = preGLtOn && (Cc & 31) == 0 && (ldn & 15) == 0 && (ldr & 15) == 0;
    static const int raw8Env = getenv("AF3_PRE_G_RAW8") ? atoi(getenv("AF3_PRE_G_RAW8")) : -1;
    const bool useRaw8 = raw8Env >= 0 ? (raw8Env != 0 && (fp8Tensor() || fp8TriHopper()) && (raw8Env >= 2 || af3OrOb0Pre))
                                      : (fp8TriHopper() && (af3OwnPre || ob0ApproxOk));
    static const int wn8Env = getenv("AF3_PRE_G_WN8") ? atoi(getenv("AF3_PRE_G_WN8")) : 1;
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
    const bool wantWn8 = ltForm && wn8Env > 0 && useRaw8 && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD
                         && hopperKernels() && Cc == 384 && (ldn & 255) == 0;
#else
    const bool wantWn8 = false;
#endif
    const size_t tomaPrefixBytes = packToma ? tomaBaseRow * (size_t)Cc * sizeof(float) : 0;
    const size_t wn8BaseBytes = wantWn8 ? ((size_t)ldn * ((size_t)Cc + 4) + gTotalRows * ((size_t)Cc + 4)) : 0;
    const size_t bytes = gTotalRows * (size_t)(ldn + ldr) * 2 + gTotalRows * (size_t)Ca * 4 + wn8BaseBytes + tomaPrefixBytes;
    const bool winForm = ltForm && Cc == Cs && preGWinEnv != 0;
    const int winLevels = std::min(S, std::max({ 1, preGWinEnv, f.preWinWant }));
    int win = winForm && preGWinEnv > 0 ? winLevels : 0;
    // (the window's bytes, as the table's, on the padded width: the staging rows and the compact per-level inputs)
    auto winBytes = [&](int w) {
      return (size_t)w * n * (size_t)(ldn + ldr + 2 * Ca + (wantWn8 ? (Cc + 4) : 0)) * 2 + gTotalRows * (size_t)Ca * 4 + wn8BaseBytes + tomaPrefixBytes;
    };
    bool take = false;
    if (Cc == Cs) {
      if (!win) take = lever("diff.preG", bytes, { "pre.gN", "pre.gR", "pre.cn", "pre.condT", "pre.wn8", "pre.cn8", "pre.singleToma" });
      if (!win && !take && winForm) win = winLevels;
      if (win) take = lever("diff.preGWin", winBytes(win), { "pre.gN", "pre.gR", "pre.cn", "pre.condT", "pre.wn8", "pre.cn8", "pre.singleToma" });
    }
    const size_t gRows = win ? (size_t)win * n : gTotalRows;
    if (take) {
      if (packToma) {
        // Allocate ONLY the merged prefix (~38 MB vs ~391 MB at L=1400); tail rows stay in f.preSingle in place.
        float* packed = scratch<float>("pre.singleToma", tomaBaseRow * Cc);
        if (!tomaStag) {
          tomaMergeTokensK<<<blocks(tomaBaseRow * Cc), 256, 0, STREAM>>>(f.preSingle, packed, f.toma2[0].d_m0, f.toma2[0].d_m1, n, tomaNm, tomaSteps, Cc);
        } else {
          CK(cudaMemsetAsync(packed, 0, tomaBaseRow * (size_t)Cc * sizeof(float), STREAM));
          for (int st = 0; st < tomaSteps; ++st) {
            const TomaPlan& tp = f.toma2[tomaPhaseForStep(st + 1, true)];
            tomaMergeTokensK<<<blocks((size_t)tp.nm * Cc), 256, 0, STREAM>>>(
                f.preSingle + (size_t)st * n * Cc, packed + (size_t)st * tomaNm * Cc, tp.d_m0, tp.d_m1, n, tp.nm, 1, Cc);
          }
        }
        preSinglePrefix = packed;
      }
      auto forEachSingleSeg = [&](auto&& fn) {
        if (preSinglePrefixRows > 0) fn(preSinglePrefix, (size_t)0, preSinglePrefixRows);
        if (preSingleTailRows > 0) fn(preSingleTail, preSinglePrefixRows, preSingleTailRows);
      };
      DT_PRE_GN = scratch<half>("pre.gN", gRows * ldn);
      DT_PRE_GR = scratch<half>("pre.gR", gRows * ldr);
      if (ltForm) {
        // wRaw uses e4m3 FP8 on Hopper AF3 (and OB0 under --approx) in 8-bit mode.
        // wNorm uses FP16 by default, or #707 INT8 + balanced power-of-two channel gauge in 8a2 (AF3_PRE_G_WN8=0 reverts).
        const half* wn = Wh(tc.wNorm);
        const half* bn = wn + (size_t)Cc * ldn;
        const half* wr = Wh(tc.wRaw);
        const half* br = wr + (size_t)Cc * ldr;
        half* cn = scratch<half>("pre.cn", gTotalRows * Cc);
        const size_t maxSafeN = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldn, 1)) / n * n);
        const size_t maxSafeR = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldr, 1)) / n * n);
        static const int preGChunkEnv = getenv("AF3_PRE_G_CHUNK") ? atoi(getenv("AF3_PRE_G_CHUNK")) : 16384;
        const size_t wantN = preGChunkEnv <= 0 ? maxSafeN : std::min(maxSafeN, (size_t)std::max(1, preGChunkEnv / n) * n);
        const size_t perN = std::max<size_t>(n, wantN);
        const size_t perR = std::max<size_t>(n, maxSafeR);
        static const int f16AnyEnv = getenv("AF3_PRE_G_F16_ANY") ? atoi(getenv("AF3_PRE_G_F16_ANY")) : 1;
        const bool wantF16Pre = (af3OwnPre || (f16AnyEnv > 0 && ob0ApproxOk)) && preGF16Active();
        PreGWBound wnB{}, wrB{};
        if (wantF16Pre && !wantWn8) wnB = preGWeightBound(wn, bn, ldn, Cc);
        if (wantF16Pre && !useRaw8) wrB = preGWeightBound(wr, br, ldr, Cc);
        bool norm16Safe = false, raw16Safe = false, useWn8 = false;
        int8_t *wn8 = nullptr, *cn8 = nullptr;
        float *wn8Sc = nullptr, *cn8Sc = nullptr;
        if (useRaw8) {
          struct PackedW8 { uint8_t* w = nullptr; float* dInvSc = nullptr; };
          static std::map<const half*, PackedW8> packedRaw8;
          static const bool raw8Hook = (FORGET_HOOKS.push_back([] {
            for (auto& kv : packedRaw8) if (kv.second.dInvSc) cudaFree(kv.second.dInvSc);
            packedRaw8.clear();
          }), true);
          (void)raw8Hook;
          auto& pw = packedRaw8[wr];
          if (!pw.w) {
            const size_t ne = (size_t)Cc * ldr;
            const float mx = tri90::absMaxH(wr, ne);
            const float sc = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            const float invSc = 1.f / sc;
            pw.w = tri90_wpool8(ne);
            CK(cudaMalloc(&pw.dInvSc, sizeof(float)));
            CK(cudaMemcpyAsync(pw.dInvSc, &invSc, sizeof(float), cudaMemcpyHostToDevice, STREAM));
            packMark();
            condW8TransK<<<blocks(ne), 256, 0, STREAM>>>(wr, pw.w, sc, Cc, ldr);
          }
          uint32_t* dMaxBits = scratch<uint32_t>("pre.rawMax", 8);
          float* dInvScX = reinterpret_cast<float*>(dMaxBits + 4);      // 16-byte aligned: cuBLASLt 12.9 / 13.0 refuse a device scale at +4 bytes (status 15; reported by CARBON and VBIO)
          uint32_t* dNormBits = dMaxBits + 2;
          uint8_t* cond8 = scratch<uint8_t>("pre.cond8", gTotalRows * Cc);
          CK(cudaMemsetAsync(dMaxBits, 0, 8 * sizeof(uint32_t), STREAM));
          forEachSingleSeg([&](const float* srcSeg, size_t rowBase, size_t nRows) {
            preCondLnMaxK<<<(unsigned)((nRows + 7) / 8), 256, 0, STREAM>>>(srcSeg, cn + rowBase * Cc, dMaxBits, nRows, Cc, nullptr, wantF16Pre ? dNormBits : nullptr, nullptr);
          });
          forEachSingleSeg([&](const float* srcSeg, size_t rowBase, size_t nRows) {
            const size_t segElems4 = (nRows * Cc) >> 2;
            preCondQuant8K<<<blocks(segElems4), 256, 0, STREAM>>>(srcSeg, cond8 + rowBase * Cc, dMaxBits, dInvScX, segElems4);
          });
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
          if (wantWn8) {
            const auto wMax = prewn8::getWChanMax(wn, bn, ldn);
            if (!wMax.bad) {
              uint32_t* dXMaxBits = scratch<uint32_t>("pre.wn8XMax", 385);
              CK(cudaMemsetAsync(dXMaxBits, 0, 385 * sizeof(uint32_t), STREAM));
              prewn8::preWn8XChanMaxK<<<(unsigned)prewn8::smCount(), 384, 0, STREAM>>>(cn, gTotalRows, dXMaxBits, dXMaxBits + 384);
              uint32_t hXBad = 0;
              CK(cudaMemcpyAsync(&hXBad, dXMaxBits + 384, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
              CK(cudaStreamSynchronize(STREAM));
              if (!hXBad) {
                useWn8 = true;
                prewn8::ensureAttr();
                float* dGauge = scratch<float>("pre.wn8Gauge", 768);
                float* dInvG = dGauge + 384;
                wn8 = scratch<int8_t>("pre.wn8", (size_t)ldn * Cc);
                wn8Sc = scratch<float>("pre.wn8Sc", ldn);
                cn8 = scratch<int8_t>("pre.cn8", gTotalRows * Cc);
                cn8Sc = scratch<float>("pre.cn8Sc", gTotalRows);
                constexpr size_t SMEM_PACKW = (32 * 385 + 384 + 8 * 32) * sizeof(float);
                prewn8::preWn8GaugeK<<<1, 384, 0, STREAM>>>(wMax.dMaxBits, dXMaxBits, dGauge, dInvG);
                packMark();
                prewn8::preWn8PackWK<<<(unsigned)(ldn / 32), 256, SMEM_PACKW, STREAM>>>(wn, dInvG, wn8, wn8Sc, ldn);
                prewn8::preWn8PackXK<<<(unsigned)((gTotalRows + 7) / 8), 256, 0, STREAM>>>(cn, dGauge, cn8, cn8Sc, gTotalRows);
              }
            }
            if (getenv("AF3_PRE_G_WN8_DBG")) {
              fprintf(stderr, "preWn8: use=%d rows=%zu ldn=%d win=%d wBad=%d\n", (int)useWn8, gTotalRows, ldn, win, (int)wMax.bad);
              if (useWn8 && atoi(getenv("AF3_PRE_G_WN8_DBG")) >= 2) {
                CK(cudaStreamSynchronize(STREAM));
                std::vector<int8_t> hW(std::min<size_t>((size_t)ldn * Cc, 1 << 20)), hX(std::min<size_t>(gTotalRows * Cc, 1 << 20));
                std::vector<float> hWs(ldn), hXs(gTotalRows);
                CK(cudaMemcpy(hW.data(), wn8, hW.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hX.data(), cn8, hX.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hWs.data(), wn8Sc, (size_t)ldn * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hXs.data(), cn8Sc, gTotalRows * 4, cudaMemcpyDeviceToHost));
                uint64_t cw = 14695981039346656037ull, cx = 14695981039346656037ull;
                for (auto b : hW) cw = (cw ^ (uint8_t)b) * 1099511628211ull;
                for (auto f_ : hWs) { uint32_t u; memcpy(&u, &f_, 4); cw = (cw ^ u) * 1099511628211ull; }
                for (auto b : hX) cx = (cx ^ (uint8_t)b) * 1099511628211ull;
                for (auto f_ : hXs) { uint32_t u; memcpy(&u, &f_, 4); cx = (cx ^ u) * 1099511628211ull; }
                fprintf(stderr, "preWn8Hash: W=%016llx X=%016llx\n", (unsigned long long)cw, (unsigned long long)cx);
              }
            }
          }
#endif
          if (!useWn8 && wantF16Pre) {
            if (wantWn8) wnB = preGWeightBound(wn, bn, ldn, Cc);
            if (!wnB.bad) {
              uint32_t hNB = 0;
              CK(cudaMemcpyAsync(&hNB, dNormBits, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
              CK(cudaStreamSynchronize(STREAM));
              const bool nBad = (hNB & 0x7f800000u) == 0x7f800000u;
              float nMx = 0.f; memcpy(&nMx, &hNB, sizeof(float));
              norm16Safe = !nBad && ((double)nMx * (double)wnB.l1 + (double)wnB.bMax < 32768.0);
              if (getenv("AF3_PRE_G_F16_DBG"))
                fprintf(stderr, "preG16F[8b]: nMx=%.3f wnL1=%.3f wnB=%.3f bound=%.1f safe=%d\n", nMx, wnB.l1, wnB.bMax, (double)nMx * wnB.l1 + wnB.bMax, (int)norm16Safe);
            }
          }
          if (win) {
            f.preCond8 = cond8; f.preCond8Win = scratch<uint8_t>("pre.cond8Win", gRows * Cc);
            f.preW8 = pw.w; f.preDInvSc = pw.dInvSc; f.preDInvScX = dInvScX; f.preCondT = nullptr; f.preCondTWin = nullptr;
            if (useWn8) {
              f.preWn8 = wn8; f.preWn8Sc = wn8Sc; f.preCn8 = cn8; f.preCn8Sc = cn8Sc;
              f.preCn8Win = scratch<int8_t>("pre.cn8Win", gRows * Cc);
              f.preCn8ScWin = scratch<float>("pre.cn8ScWin", gRows);
            }
          }
          for (size_t r0 = 0; !win && r0 < gTotalRows; r0 += perN) {
            const size_t r = std::min(perN, gTotalRows - r0);
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
            if (useWn8) prewn8::gemm(cn8 + r0 * Cc, cn8Sc + r0, wn8, wn8Sc, bn, DT_PRE_GN + r0 * ldn, (int)r, ldn, false);
            else
#endif
            preGLtGemm(wn, cn + r0 * Cc, DT_PRE_GN + r0 * ldn, bn, ldn, (int)r, Cc, false, nullptr, nullptr, false, !norm16Safe);
          }
          for (size_t r0 = 0; !win && r0 < gTotalRows; r0 += perR) {
            const size_t r = std::min(perR, gTotalRows - r0);
            preGLtGemm(pw.w, cond8 + r0 * Cc, DT_PRE_GR + r0 * ldr, br, ldr, (int)r, Cc, true, pw.dInvSc, dInvScX);
          }
        } else {
          half* condT = scratch<half>("pre.condT", gTotalRows * Cc);
          if (wantF16Pre) {
            uint32_t* dBounds = scratch<uint32_t>("pre.rawMax", 8);
            CK(cudaMemsetAsync(dBounds, 0, 4 * sizeof(uint32_t), STREAM));
            forEachSingleSeg([&](const float* srcSeg, size_t rowBase, size_t nRows) {
              preCondLnMaxK<<<(unsigned)((nRows + 7) / 8), 256, 0, STREAM>>>(srcSeg, cn + rowBase * Cc, nullptr, nRows, Cc, condT + rowBase * Cc, dBounds + 2, dBounds + 3);
            });
            uint32_t hB[2] = { 0, 0 };
            CK(cudaMemcpyAsync(hB, dBounds + 2, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
            CK(cudaStreamSynchronize(STREAM));
            const bool nBad = (hB[0] & 0x7f800000u) == 0x7f800000u, rBad = (hB[1] & 0x7f800000u) == 0x7f800000u;
            float nMx = 0.f, rMx = 0.f; memcpy(&nMx, &hB[0], sizeof(float)); memcpy(&rMx, &hB[1], sizeof(float));
            norm16Safe = !nBad && !wnB.bad && ((double)nMx * (double)wnB.l1 + (double)wnB.bMax < 32768.0);
            raw16Safe  = !rBad && !wrB.bad && ((double)rMx * (double)wrB.l1 + (double)wrB.bMax < 32768.0);
            if (getenv("AF3_PRE_G_F16_DBG"))
              fprintf(stderr, "preG16F[16b]: nMx=%.3f wnL1=%.3f wnB=%.3f bN=%.1f safeN=%d | rMx=%.3f wrL1=%.3f wrB=%.3f bR=%.1f safeR=%d\n",
                      nMx, wnB.l1, wnB.bMax, (double)nMx * wnB.l1 + wnB.bMax, (int)norm16Safe,
                      rMx, wrB.l1, wrB.bMax, (double)rMx * wrB.l1 + wrB.bMax, (int)raw16Safe);
          } else {
            forEachSingleSeg([&](const float* srcSeg, size_t rowBase, size_t nRows) {
              layerNormPlainOnesK<half><<<(unsigned)((nRows + 7) / 8), 256, 0, STREAM>>>(srcSeg, cn + rowBase * Cc, condT + rowBase * Cc, nRows, Cc, Cc);
            });
          }
          if (win) {
            f.preCondT = condT; f.preCondTWin = scratch<half>("pre.condTWin", gRows * Cc);
            f.preCond8 = nullptr; f.preCond8Win = nullptr; f.preW8 = nullptr; f.preDInvSc = f.preDInvScX = nullptr;
          }
          for (size_t r0 = 0; !win && r0 < gTotalRows; r0 += perN) {
            const size_t r = std::min(perN, gTotalRows - r0);
            preGLtGemm(wn, cn + r0 * Cc, DT_PRE_GN + r0 * ldn, bn, ldn, (int)r, Cc, false, nullptr, nullptr, false, !norm16Safe);
          }
          for (size_t r0 = 0; !win && r0 < gTotalRows; r0 += perR) {
            const size_t r = std::min(perR, gTotalRows - r0);
            preGLtGemm(wr, condT + r0 * Cc, DT_PRE_GR + r0 * ldr, br, ldr, (int)r, Cc, false, nullptr, nullptr, false, !raw16Safe);
          }
        }
        f.preNorm16Safe = norm16Safe; f.preRaw16Safe = raw16Safe;
        if (packToma) { f.preTomaSteps = tomaSteps; f.preTomaNm = tomaNm; f.preTomaBaseRow = tomaBaseRow; }
        if (win) {
          f.preWin = win; f.preCc = Cc; f.preS = S; f.preLdn = ldn; f.preLdr = ldr;
          f.preWn = wn; f.preBn = bn; f.preWr = wr; f.preBr = br;
          f.preCn = useWn8 ? nullptr : cn;
          f.preCnWin = useWn8 ? nullptr : scratch<half>("pre.cnWin", gRows * Cc);
          // (a loop body's GEMMs are captured: their plans and the workspace are made here, outside a capture, and a row
          // count's first products of the process run eagerly once)
          static LF_TLS std::set<std::tuple<int, int, int, int, bool, int, bool>> ranEager;      // (rows, the two widths, K, e4m3, nMode, f16R)
          const int f16n = useWn8 ? 2 : ((f.preNorm16Safe && preGF16Active()) ? 1 : 0);
          const bool f16r = !f.preCond8 && f.preRaw16Safe && preGF16Active();
          for (int lv : { 1, 2, std::max(1, std::min(f.preWinWant, win)), win }) {
            if (lv > win) continue;
            preGFill(f, nullptr, std::max(1, f.preTomaSteps), lv, !ranEager.insert({ lv * n, ldn, ldr, Cc, f.preCond8 != nullptr, f16n, f16r }).second, false);
            if (packToma)
              preGFill(f, nullptr, 0, lv, !ranEager.insert({ lv * tomaNm, ldn, ldr, Cc, f.preCond8 != nullptr, f16n, f16r }).second, true);
          }
        }
      } else {
        half* cn = scratch<half>("pre.cn", gTotalRows * Ca);
        half* condT = scratch<half>("pre.condT", gTotalRows * Ca);
        forEachSingleSeg([&](const float* srcSeg, size_t rowBase, size_t nRows) {
          layerNormPlainOnesK<half><<<(unsigned)((nRows + 7) / 8), 256, 0, STREAM>>>(srcSeg, cn + rowBase * Ca, condT + rowBase * Ca, nRows, Cc, Ca);
        });
        static const int preGChunkEnv = getenv("AF3_PRE_G_CHUNK") ? atoi(getenv("AF3_PRE_G_CHUNK")) : 16384;
        const size_t maxSafe = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldn, 1)) / n * n);
        const size_t wantPer = preGChunkEnv <= 0 ? maxSafe : std::min(maxSafe, (size_t)std::max(1, preGChunkEnv / n) * n);
        const size_t per = std::max<size_t>(n, wantPer);
        for (size_t r0 = 0; r0 < gTotalRows; r0 += per) {
          const size_t r = std::min(per, gTotalRows - r0);
          linear<half, half>(cn + r0 * Ca, DT_PRE_GN + r0 * ldn, r, Ca, ldn, tc.wNorm);
          linear<half, half>(condT + r0 * Ca, DT_PRE_GR + r0 * ldr, r, Ca, ldr, tc.wRaw);
        }
        if (packToma) { f.preTomaSteps = tomaSteps; f.preTomaNm = tomaNm; f.preTomaBaseRow = tomaBaseRow; }
      }
      f.preG = true; f.preLdn = ldn; f.preLdr = ldr;
      if (packToma) {
        if (mg::WORLD == 1 && sh::DLO < 0) releaseScratchStream({ "pre.singleToma" });
        else releaseScratch({ "pre.singleToma" });
      }
    }
  }
  // 🔴 NOT the transformer's two conditioning GEMMs over every step too: held for the schedule they
  // were rows x 24 blocks x 6C halves - 3.0 GB at 68 tokens x 200 steps, 2.3 at 525 x 25 - for 2% of
  // the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at 68 x 25, and a LOSS at 262 and 525
  // (71.5 against 69.9 ms, 101.3 against 98.1), interleaved on an A100.
}
// D(x; sigma): positions [NS][tokens*dense][3] in, the denoised positions out.
// several GPUs, the diffusion's tokens split: the atom subsets holding this rank's tokens' atoms ([s0, s1)), and the
// reach of one atom block's key window in subsets (a subset's keys are query rows of its neighbours) - so a rank runs
// its encoder and decoder blocks on its own subsets and a halo of `reach` a block, with nothing exchanged inside them
struct AtomRange { int s0, s1, reach; };
inline AtomRange atomRangeFor(int tlo, int thi) {
  AtomShape sh = atomShape();
  const int* t2q = M.i("batch.tokenAtomsToQueries.indices"); const float* t2qm = M.f("batch.tokenAtomsToQueries.mask");
  const size_t q1 = (size_t)sh.subsets * sh.queries;
  long qmin = -1, qmax = -1;
  for (size_t q = 0; q < q1; ++q)
    if (t2qm[q] != 0 && t2q[q] >= tlo * sh.dense && t2q[q] < thi * sh.dense) { if (qmin < 0) qmin = (long)q; qmax = (long)q; }
  static LF_TLS int reach = -1;
  if (reach < 0) {
    const int* q2k = M.i("batch.queriesToKeys.indices"); const float* q2km = M.f("batch.queriesToKeys.mask");
    reach = 0;
    for (int s = 0; s < sh.subsets; ++s)
      for (int k = 0; k < sh.keys; ++k) {
        const size_t i = (size_t)s * sh.keys + k;
        if (q2km[i] != 0) reach = std::max(reach, std::abs(q2k[i] / sh.queries - s));
      }
  }
  if (qmin < 0) return { 0, 1, reach };       // (no atoms here: one subset, computed and unread)
  return { (int)(qmin / sh.queries), (int)(qmax / sh.queries) + 1, reach };
}
// every other rank's tokens' rows of a per-atom tensor ([tokens * dense][3] f32), read straight from it
__global__ void gatherAtomRowsK(PeerAct pa, float* __restrict__ x, int n, int dense) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * dense * 3) return;
  const int token = (int)((t / ((size_t)dense * 3) + pa.lo[pa.rank]) % n);       // (from this rank's own tokens)
  int r = 0;
  while (r + 1 < pa.world && token >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  const size_t at = (size_t)token * dense * 3 + t % ((size_t)dense * 3);
  x[at] = pa.p[r][at];
}
inline float* denoiseCore(DiffusionFold& f, const float* positionsNoisy, float noiseLevel) {
  int n = f.n, dense = (int)M.meta("batch.dense");
  size_t atoms = (size_t)n * dense, total = atoms * NS;
  stage(nullptr);
  Conditioning cond;
  if (f.usePre) cond = { scratch<float>("dc.single", (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels")), DCACHE.pair };
  else cond = diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, noiseLevel, n);
  stage("d.conditioning");
  dtap("conditioning.single", cond.single, (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels"));
  dtap("conditioning.pair", cond.pair, (size_t)n * n * (int)M.meta("diffusion.conditioning.pairChannels"));
  const float* atomMask = Fdev("batch.predDenseAtomMask");
  float* scaled = DN_SCALED_GIVEN;
  if (!scaled) {
    scaled = scratch<float>("dn.scaled", total * 3);
    scalePositionsK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, atomMask, scaled, total, atoms, noiseParams);
  }
  // (the tokens split: the atom blocks on this rank's subsets and their halo - the encoder's wide enough that the
  // decoder's halo is right after it, the decoder's that this rank's own subsets are)
  const bool tok = splitTokens();
  AtomRange ar{};
  if (tok) {
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    ar = atomRangeFor(tlo, thi);
    const int halo = ar.reach * (int)(f.enc.blocks.size() + f.dec.blocks.size()), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  int Cs = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  float* snProj = scratch<float>("dn.snProj", (size_t)n * perToken);
  if (!f.usePre) {
    float* sn = scratch<float>("dn.sn", (size_t)n * Cs);
    singleCondEmbeddingNorm(cond.single, sn, n, Cs);
    linear<float, float>(sn, snProj, n, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out");
  const bool needActTap = needTap || M.has("oracle.stages.stages.transformer.act");
  const bool dec16 = DIFF_HALF && !needTap && !tok && perToken == 768 && dec16On();
  // The step on TWO STREAMS (common.cuh's Side) where its work is independent - the same kernels on the same numbers, so the
  // fold is byte-identical (checked on the family's eleven models):
  // 1: the token transformer's conditioning projections beside the atom encoder, which reads neither of them;
  // 2: in a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3), the transition beside the
  //    attention - the two halves of the block were a chain of eight launches, each bound by its latency, not by the card.
  // On an RTX PRO 6000 (188 SMs, most of them idle under any one of these kernels), the diffusion: Chai-1 158.7 -> 128.0 ms
  // at 128 tokens, 203.3 -> 172.4 at 256, 239.0 -> 198.2 at 384, 306.3 -> 250.8 at 512, 542.1 -> 446.8 at 1,024;
  // RoseTTAFold 3 232.3 -> 199.8, 296.1 -> 236.6, 342.4 -> 284.0, 439.1 -> 348.1, 766.3 -> 607.5; Boltz-2 1.5-2% and
  // Protenix-2 ~1% (the first form alone); AlphaFold 3 level (its conditioning is e4m3 and short there).
  // On by default on sm_12x - measured there only; AF3_FORK=0/1/2/3 chooses the forms on any card.
  // (...and on a Hopper card: a GH200's diffusion for Chai-1 152.9 -> 129.7 ms at 256 tokens and 200.7 -> 177.9 at 512; Boltz-2
  // and Protenix-2 -0.5%; AlphaFold 3 level (196.7 / 197.5, 252.6 / 253.5); folds byte-identical)
  static const int forkOn = getenv("AF3_FORK") ? atoi(getenv("AF3_FORK")) : (ccMajor() == 12 || hopperKernels()) ? 3 : 0;
  const TomaPlan& tomaCur = (TOMA_PHASE != 0 && f.toma2[1].ready) ? f.toma2[1] : f.toma2[0];
  const bool tomaRun = TOMA_ACTIVE && tomaCur.ready && DIFF_HALF && !tok && !needTap && perToken == 768;
  const bool atomaRun = ATOM_TOMA_ACTIVE && f.atoma.ready && !tok && !needTap;
  // (only in the captured step: the eager first one times its GEMM kernels, alone on the card)
  const bool sideOk = !tomaRun && !atomaRun && sideForCapture(forkOn != 0 && DIFF_HALF && !tok && !needTap && sh::DLO < 0);
  const bool fork = (forkOn & 1) && sideOk;
  DT_FORK = (forkOn & 2) && sideOk;
  if (fork) {
    CK(cudaEventRecord(sideStream().ev[0], STREAM));
    Side side(sideStream().ev[0], sideStream().ev[1]);
    DT_PHASE = 1;
    diffusionTransformer<half>(nullptr, cond.single, f.seqMask, n);
    DT_PHASE = 0;
    side.join(false);
  }
  static const bool agg16On = !(getenv("AF3_AGG16") && !atoi(getenv("AF3_AGG16")));
  ENC_ACT16 = nullptr; ENC_ACT16_N = 0; ENC_ACT16_IS_F16 = false;
  ENC_ACT16_ARM = !tomaRun && agg16On && DT_ACT16_WANT && !needTap && !tok && DIFF_HALF && diffActBf16On() && NS == 5 && perToken == 768 &&
                  n >= actBf16MinN() && n <= 65535 && dec16On();
  ENC_ACT16_F16_ARM = ENC_ACT16_ARM && DT_ACT16_F16_WANT && actF16On() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  static const bool aggLnOn = !(getenv("AF3_AGGLN") && !atoi(getenv("AF3_AGGLN")));
  DT_LN_BY_AGG = false; DT_LN_USED = DtLnPlan{};
  ENC_ACT32_SKIP_ARM = ENC_ACT16_ARM && dec16 && !needActTap;
  ENC_ACT32_SKIPPED = false;
  ENC_AGG_LN = (ENC_ACT16_ARM && aggLnOn && DT_LN_CAPTURE && DT_LN_PLAN.valid && DT_PRE_ON && DT_PRE_GN &&
                DT_LN_PLAN.scale == DT_PRE_GN) ? aggLnLaunch : nullptr;
  ENC_AGG_PROJ = (DIFF_HALF && !needTap) ? aggProjLaunch : nullptr;
  if (atomaRun) {
    float* scaledC = scratch<float>("atoma.scaledC", total * 3);
    atom_toma::launchPoolPos(scaled, scaledC, f.atoma.d_repAtom, f.atoma.d_isMerged,
                             Fdev("batch.refMask"), atomMask, n, dense, NS, STREAM);
    AtomTomaScope sc(&f.atoma.ovr);
    encoderStep("diffusion.encoder", f.atoma.enc, scaledC, snProj); stage("d.encoder");
  } else {
    encoderStep("diffusion.encoder", f.enc, scaled, needTap ? nullptr : snProj); stage("d.encoder");
  }
  ENC_ACT16_ARM = false; ENC_ACT16_F16_ARM = false; ENC_ACT32_SKIP_ARM = false; ENC_AGG_LN = nullptr; ENC_AGG_PROJ = nullptr;
  if (fork) { CK(cudaStreamWaitEvent(STREAM, sideStream().ev[1], 0)); DT_PHASE = 2; }
  ATOM_S0 = ATOM_S1 = 0;
  size_t rows = (size_t)n * NS, np = (size_t)n * perToken, rp = rows * perToken;
  float* act = needTap ? scratch<float>("dn.act", rp) : (atomaRun ? f.atoma.enc.tokenAct : f.enc.tokenAct);
  if (needTap) {
    dtap("encoder.tokenAct", f.enc.tokenAct, rp);
    copyAddBroadcastK<<<blocks((np & 3) == 0 ? (rp >> 2) : rp), 256, 0, STREAM>>>(f.enc.tokenAct, snProj, act, np, rp);
  }
  dtap("transformer.act", act, rp);
  DT_LAST_RES = {}; DT_DEFER_LAST = dec16;
  float* tomaActM = nullptr;
  float* tomaActM0 = nullptr;
  if (tomaRun) {
    const int nm = tomaCur.nm;
    const size_t rowsM = (size_t)nm * NS;
    tomaActM = scratch<float>("toma.actM", (size_t)n * NS * 768);
    tomaActM0 = scratch<float>("toma.actM0", (size_t)n * NS * 768);
    const int ldnT = TCACHE.nblocks * 4 * 768, ldrT = TCACHE.nblocks * 2 * 768;
    const bool mBf16 = actBf16Eligible(nm, (int)rowsM, 768, ldrT, ldnT, false, false);
    const bool mF16  = mBf16 && TCACHE.nblocks <= 24 && actF16Eligible(nm, (int)rowsM, 768, ldrT, ldnT, false, false);
    __nv_bfloat16* mAct16 = nullptr;
    if (mBf16) {
      mAct16 = scratch<__nv_bfloat16>("dt.act16", (size_t)n * NS * 768);
      ENC_ACT16 = mAct16; ENC_ACT16_N = rowsM * 768; ENC_ACT16_IS_F16 = mF16;
    }
    if (mF16)
      tomaMergeAct768K<true, true><<<dim3((unsigned)nm, (unsigned)NS), 192, 0, STREAM>>>(act, tomaActM0, tomaActM, mAct16, tomaCur.d_m0, tomaCur.d_m1, n, nm);
    else if (mBf16)
      tomaMergeAct768K<true, false><<<dim3((unsigned)nm, (unsigned)NS), 192, 0, STREAM>>>(act, tomaActM0, tomaActM, mAct16, tomaCur.d_m0, tomaCur.d_m1, n, nm);
    else
      tomaMergeAct768K<false, false><<<dim3((unsigned)nm, (unsigned)NS), 192, 0, STREAM>>>(act, tomaActM0, tomaActM, nullptr, tomaCur.d_m0, tomaCur.d_m1, n, nm);
    const float* condM = cond.single;
    const bool savedPre = DT_PRE_ON;
    const bool usePackedPre = savedPre && DT_PRE_GN && f.preTomaSteps > 0;
    if (!usePackedPre) {
      const int Cc = (int)M.meta("diffusion.transformer.condChannels");
      float* cm = scratch<float>("toma.condM", (size_t)n * Cc);
      tomaMergeTokensK<<<blocks((size_t)nm * Cc), 256, 0, STREAM>>>(cond.single, cm, tomaCur.d_m0, tomaCur.d_m1, n, nm, 1, Cc);
      condM = cm;
      DT_PRE_ON = false;
      dtCondOffZero();
    }
    const bool savedWant16 = DT_ACT16_WANT, savedWantF16 = DT_ACT16_F16_WANT;
    const DtLnPlan savedLnPlan = DT_LN_PLAN;
    const int savedTcN = TCACHE.n, savedTcStride = TCACHE.stride, savedTcStride8 = TCACHE.stride8;
    std::vector<half*> savedBiasHalf = std::move(TCACHE.biasHalf);
    std::vector<uint8_t*> savedBias8 = std::move(TCACHE.bias8);
    TCACHE.n = nm;
    TCACHE.stride = tomaCur.stride;
    TCACHE.biasHalf = tomaCur.biasHalf;
    TCACHE.bias8 = tomaCur.bias8;
    TCACHE.stride8 = tomaCur.stride8;
    DT_SCRATCH_N = n;
    diffusionTransformer<half>(tomaActM, condM, tomaCur.d_mask, nm);
    DT_SCRATCH_N = 0;
    TCACHE.n = savedTcN;
    TCACHE.stride = savedTcStride;
    TCACHE.stride8 = savedTcStride8;
    TCACHE.biasHalf = std::move(savedBiasHalf);
    TCACHE.bias8 = std::move(savedBias8);
    DT_ACT16_WANT = savedWant16; DT_ACT16_F16_WANT = savedWantF16;
    DT_LN_PLAN = savedLnPlan;
    DT_PRE_ON = savedPre;
  } else {
    if (DIFF_HALF) diffusionTransformer<half>(act, cond.single, f.seqMask, n);
    else diffusionTransformer<float>(act, cond.single, f.seqMask, n);
  }
  DT_DEFER_LAST = false;
  DT_PHASE = 0; DT_FORK = false;
  stage("d.transformer");
  if (tomaRun && !dec16) {
    tomaUnmergeDeltaK<<<blocks(rows * perToken), 256, 0, STREAM>>>(act, tomaActM, tomaActM0, tomaCur.d_tok2m, n, tomaCur.nm, NS, perToken);
  }
  dtap("transformer.out", act, rows * perToken);
  float* actn = needTap ? scratch<float>("dn.actn", rows * perToken) : act;
  half* actH = nullptr;
  if (dec16) {
    actH = scratch<half>("dn.actH", rows * perToken);
    const DtLastRes lr = DT_LAST_RES;
    if (ENC_ACT32_SKIPPED && !(lr.pending && lr.act16)) { fprintf(stderr, "AF3_SKIP_TOKACT32: skipped FP32 tokenAct without deferred act16\n"); lfExit(1); }
    ENC_ACT32_SKIPPED = false;
    if (tomaRun) {
      const dim3 gridU((unsigned)NS, (unsigned)((n + 7) / 8));
      if (lr.pending) {
        if (lr.act16) {
          auto kln = lr.actF16 ? tomaUnmergeAddLnHalf768K<true, true, true> : tomaUnmergeAddLnHalf768K<true, true, false>;
          kln<<<gridU, 256, 0, STREAM>>>(act, reinterpret_cast<const float*>(lr.act16), tomaActM0, tomaCur.d_tok2m,
              lr.y, lr.g, lr.ld, n, tomaCur.nm, NS, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
        } else {
          tomaUnmergeAddLnHalf768K<true, false, false><<<gridU, 256, 0, STREAM>>>(act, tomaActM, tomaActM0, tomaCur.d_tok2m,
              lr.y, lr.g, lr.ld, n, tomaCur.nm, NS, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
        }
      } else {
        tomaUnmergeAddLnHalf768K<false, false, false><<<gridU, 256, 0, STREAM>>>(act, tomaActM, tomaActM0, tomaCur.d_tok2m,
            nullptr, nullptr, 0, n, tomaCur.nm, NS, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
      }
    } else if (lr.pending) {
      if (lr.act16) {
        auto kln = lr.actF16 ? addLnHalf768K<true, true, true> : addLnHalf768K<true, true, false>;
        kln<<<dim3((unsigned)((rows + lr.period - 1) / lr.period), (unsigned)((lr.period + 7) / 8)), 256, 0, STREAM>>>(reinterpret_cast<const float*>(lr.act16), lr.y, lr.g, lr.ld, lr.period, rows,
            W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
      }
      else addLnHalf768K<true, false><<<dim3((unsigned)((rows + lr.period - 1) / lr.period), (unsigned)((lr.period + 7) / 8)), 256, 0, STREAM>>>(act, lr.y, lr.g, lr.ld, lr.period, rows,
          W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
    }
    else addLnHalf768K<false><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(act, nullptr, nullptr, 0, 1, rows,
        W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"), actH);
    DT_LAST_RES = {};
  } else
  layerNormSlow(act, actn, rows, perToken, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"));
  if (tok) {
    const int halo = ar.reach * (int)f.dec.blocks.size(), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  float* upd = nullptr;
  if (atomaRun) {
    AtomTomaScope sc(&f.atoma.ovr);
    upd = atomDecoder(actn, f.atoma.enc, f.atoma.dec, actH);
  } else {
    upd = atomDecoder(actn, f.enc, f.dec, actH);
  }
  ATOM_S0 = ATOM_S1 = 0;
  if (tok) {                     // every rank's tokens' atoms' updates
    mg::Shared& uS = mg::shared("sh.dn.upd", atoms * 3 * 4);
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    if (thi > tlo) pushRowsF32K<<<blocks((size_t)(thi - tlo) * dense * 3 * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(uS, n), upd,
                                                                                                         (size_t)dense * 3);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)uS.local; }
    gatherAtomRowsK<<<blocks(atoms * 3), 256, 0, STREAM>>>(pa, upd, n, dense);
    mg::fence();
  }
  stage("d.decoder");
  if (DEC_RAW_UPD) return upd;
  dtap("decoder.update", upd, total * 3);
  float* out = scratch<float>("dn.out", total * 3);
  denoiseOutK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, upd, atomMask, out, total, atoms, noiseParams);
  return out;
}
__global__ void stepPreCopyK(float* __restrict__ dstNoise, const float* __restrict__ srcNoise,
                             float4* __restrict__ dstSingle, const float4* __restrict__ srcSingle, size_t nSingle4,
                             float4* __restrict__ dstSnProj, const float4* __restrict__ srcSnProj, size_t nSnProj4,
                             unsigned long long offN, unsigned long long offR) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0 && srcNoise) *dstNoise = *srcNoise;
  if (t == 0) { LF_DT_OFF[0] = offN; LF_DT_OFF[1] = offR; }
  if (t < nSingle4) dstSingle[t] = srcSingle[t];
  if (t < nSnProj4) dstSnProj[t] = srcSnProj[t];
}
// One denoiser call. After a first (allocating) call the step is captured as a CUDA graph and
// replayed: about 300 small launches become one.
// With `deviceLevel`, the noise level is read from device memory, so a caller can enqueue steps
// without waiting on the host.
inline float* denoiseStep(DiffusionFold& f, const float* positionsNoisy, float noiseLevel,
                          const float* deviceLevel = nullptr) {
  if (!f.preWanted.empty() && f.calls >= 1) { std::vector<float> l; l.swap(f.preWanted); precomputeNow(f, l); }
  if (f.usePre) {           // this step's precomputed conditioning, into the buffers the step reads
    auto at = std::find(f.preLevels.begin(), f.preLevels.end(), noiseLevel);
    if (at == f.preLevels.end()) { fprintf(stderr, "noise level %g was not precomputed\n", noiseLevel); lfExit(1); }
    size_t s = at - f.preLevels.begin(), n = f.n;
    const bool tomaStep = TOMA_ACTIVE && f.toma2[0].ready && f.preTomaSteps > 0;
    const size_t gSlot = f.preWin ? 0 : s;          // (a window: this step's level made now, into its first slot)
    if (f.preWin && f.preG) preGFill(f, nullptr, (int)s, 1, false, tomaStep);
    const size_t rowOff = f.preWin
        ? gSlot * (size_t)(tomaStep ? f.preTomaNm : (int)n)
        : (tomaStep ? s * (size_t)f.preTomaNm : (f.preTomaSteps > 0 ? f.preTomaBaseRow + (s - (size_t)f.preTomaSteps) * n : s * n));
    int Cs = (int)M.meta("diffusion.conditioning.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
    size_t nSingle = n * Cs, nSnProj = n * perToken;
    float* dcSingle = scratch<float>("dc.single", nSingle);
    float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
    if (deviceLevel && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(noiseLevel);
      size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      stepPreCopyK<<<blocks(mx4), 256, 0, STREAM>>>(
        noiseParams, deviceLevel,
        reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(f.preSingle + s * nSingle), nS4,
        reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(f.preSnProj + s * nSnProj), nP4,
        f.preG ? (unsigned long long)rowOff * f.preLdn : 0ull, f.preG ? (unsigned long long)rowOff * f.preLdr : 0ull);
    } else {
      { const unsigned long long o[2] = { f.preG ? (unsigned long long)rowOff * f.preLdn : 0ull, f.preG ? (unsigned long long)rowOff * f.preLdr : 0ull };
        CK(cudaMemcpyToSymbolAsync(LF_DT_OFF, o, sizeof o, 0, cudaMemcpyHostToDevice, STREAM)); }
      if (deviceLevel) {
        if (!noiseParams) setNoise(noiseLevel);
        CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
      } else setNoise(noiseLevel);
      CK(cudaMemcpyAsync(dcSingle, f.preSingle + s * nSingle, nSingle * 4, cudaMemcpyDeviceToDevice, STREAM));
      CK(cudaMemcpyAsync(dnSnProj, f.preSnProj + s * nSnProj, nSnProj * 4, cudaMemcpyDeviceToDevice, STREAM));
    }
  } else if (deviceLevel) {
    if (!noiseParams) setNoise(noiseLevel);
    CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
    dtCondOffZero();
  } else { setNoise(noiseLevel); dtCondOffZero(); }
  DT_PRE_ON = f.usePre && f.preG;
  // A shape's first call runs eagerly and allocates; only a shape that has run so is captured, since a capture can
  // neither grow a buffer nor make one (12 samples over three seeds came as batches of two sizes, and the second
  // size's capture died asking for dn.scaled)
  // The graph captures packed weight pointers and trim arguments. Their phase can change before the atom phase.
  const bool late1A = lfmath::DIFF_LATE_1A, trimLate = lfmath::DTRIM_LATE, tomaNow = TOMA_ACTIVE && f.toma2[0].ready, atomaNow = ATOM_TOMA_ACTIVE && f.atoma.ready;
  const bool stagStep = tomaNow && f.toma2[1].ready;
  const int tPh = stagStep ? (TOMA_PHASE & 1) : 0;
  const bool baseShapeChanged = positionsNoisy != f.eagerInput || NS != f.eagerNs || late1A != f.eagerLate1A || trimLate != f.eagerTrimLate || atomaNow != f.eagerAtoma || lfmath::DIFF_QKVG8_WIN != f.eagerQkWin;
  if (stagStep) {
    if (baseShapeChanged || !f.eagerToma) { f.eagerTomaDone[0] = f.eagerTomaDone[1] = false; }
    const bool needG = !f.tomaGraph[tPh] || positionsNoisy != f.tomaGraphInput[tPh] || NS != f.tomaGraphNs[tPh] ||
                       late1A != f.tomaGraphLate1A[tPh] || trimLate != f.tomaGraphTrimLate[tPh] ||
                       atomaNow != f.tomaGraphAtoma[tPh] || lfmath::DIFF_QKVG8_WIN != f.tomaGraphQkWin[tPh];
    if (!GRAPHS || STAGES || f.calls++ == 0 || (!f.eagerTomaDone[tPh] && needG)) {
      f.eagerInput = positionsNoisy; f.eagerNs = NS; f.eagerLate1A = late1A; f.eagerTrimLate = trimLate; f.eagerToma = true; f.eagerAtoma = atomaNow; f.eagerQkWin = lfmath::DIFF_QKVG8_WIN;
      f.eagerTomaDone[tPh] = true;
      return denoiseCore(f, positionsNoisy, noiseLevel);
    }
    if (needG) {
      if (f.tomaGraph[tPh]) CK(cudaGraphExecDestroy(f.tomaGraph[tPh]));
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
      denoiseCore(f, positionsNoisy, noiseLevel);
      CK(cudaStreamEndCapture(STREAM, &g));
      CK(cudaGraphInstantiate(&f.tomaGraph[tPh], g, 0));
      CK(cudaGraphDestroy(g));
      f.tomaGraphInput[tPh] = positionsNoisy; f.tomaGraphNs[tPh] = NS; f.tomaGraphLate1A[tPh] = late1A;
      f.tomaGraphTrimLate[tPh] = trimLate; f.tomaGraphAtoma[tPh] = atomaNow; f.tomaGraphQkWin[tPh] = lfmath::DIFF_QKVG8_WIN;
    }
    CK(cudaGraphLaunch(f.tomaGraph[tPh], STREAM));
    return scratch<float>("dn.out", (size_t)f.n * (int)M.meta("batch.dense") * 3 * NS);
  }
  const bool newShape = baseShapeChanged || tomaNow != f.eagerToma;
  const bool needGraph = !f.graph || positionsNoisy != f.graphInput || NS != f.graphNs || late1A != f.graphLate1A || trimLate != f.graphTrimLate || tomaNow != f.graphToma || atomaNow != f.graphAtoma || lfmath::DIFF_QKVG8_WIN != f.graphQkWin;
  if (!GRAPHS || STAGES || f.calls++ == 0 || (newShape && needGraph)) {
    f.eagerInput = positionsNoisy; f.eagerNs = NS; f.eagerLate1A = late1A; f.eagerTrimLate = trimLate; f.eagerToma = tomaNow; f.eagerAtoma = atomaNow; f.eagerQkWin = lfmath::DIFF_QKVG8_WIN;
    f.eagerTomaDone[0] = f.eagerTomaDone[1] = false;
    return denoiseCore(f, positionsNoisy, noiseLevel);
  }
  if (needGraph) {     // (a batch of another size or phase: its own graph)
    if (f.graph) CK(cudaGraphExecDestroy(f.graph));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    denoiseCore(f, positionsNoisy, noiseLevel);
    CK(cudaStreamEndCapture(STREAM, &g));
    CK(cudaGraphInstantiate(&f.graph, g, 0));
    CK(cudaGraphDestroy(g));
    f.graphInput = positionsNoisy; f.graphNs = NS; f.graphLate1A = late1A; f.graphTrimLate = trimLate; f.graphToma = tomaNow; f.graphAtoma = atomaNow; f.graphQkWin = lfmath::DIFF_QKVG8_WIN;
  }
  CK(cudaGraphLaunch(f.graph, STREAM));
  return scratch<float>("dn.out", (size_t)f.n * (int)M.meta("batch.dense") * 3 * NS);
}
inline float* denoise(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                      const float* seqMask, const float* positionsNoisy, float noiseLevel) {
  DiffusionFold f = prepareDiffusion(trunkSingle, trunkPair, targetFeat, seqMask, (int)M.meta("batch.tokens"));
  return denoiseStep(f, positionsNoisy, noiseLevel);
}
