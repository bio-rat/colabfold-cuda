// The trunk: embedder, template stack, MSA stack, pairformer, distogram.
// Transcribed from src/af3/trunk/{embedder,template,msa,pairformer,trunk}-reference.js.
#pragma once
#include <climits>
#include "pairtrack.cuh"
#include "upswiglu90.cuh"
#include "msapwa90.cuh"
#include "sharded.cuh"
#include "constraints.cuh"
#include "../../cpp/featurise/msa_draw.h"

// which rows a trunk pass reads (cpp/featurise/msa_draw.h, shared/af3/msa-draw.js): "slot", every fold's default -
// AF3's fresh draw every pass (chai-1: its prefix), each chain's gaps in a drawn row then filled from that chain's own
// undrawn rows; "pass" is AlphaFold 3's own draw (--msa-draw=pass); "prefix", the first rows, is set by grad/'s
// template and embedder tests and its trainer, whose oracles keep them. Protenix keeps its own (msaNativeRows)
inline std::string MSA_DRAW = "slot";

// acc += work - base (an update run on a copy of its input, added as a difference: chai-1's parallel blocks)
template <class T>
__global__ void scaleRowsK(T* x, const float* mask, size_t rows, int C, T* y = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (std::is_same_v<T, half>) {
    if ((C & 7) == 0 && rows * (C >> 3) < (1ull << 32)) {
      unsigned c8 = (unsigned)(C >> 3), u = (unsigned)t;
      if (u >= (unsigned)rows * c8) return;
      float m = mask[u / c8];
      half2 mh = __float2half2_rn(m);
      auto scale8 = [&](half* p) {
        uint4 v = reinterpret_cast<const uint4*>(p)[u];
        half2* h = reinterpret_cast<half2*>(&v);
        h[0] = __hmul2(h[0], mh); h[1] = __hmul2(h[1], mh); h[2] = __hmul2(h[2], mh); h[3] = __hmul2(h[3], mh);
        reinterpret_cast<uint4*>(p)[u] = v;
      };
      scale8(x);
      if (y) scale8(y);
      return;
    }
  }
  if (t < rows * C) {
    float m = mask[t / C];
    x[t] = fromF<T>(toF(x[t]) * m);
    if (y) y[t] = fromF<T>(toF(y[t]) * m);
  }
}
template <class T>
inline void scaleRows(T* x, const float* mask, size_t rows, int C, T* y = nullptr) {
  size_t gw = std::is_same_v<T, half> && (C & 7) == 0 && rows * (C >> 3) < (1ull << 32) ? rows * (C >> 3) : rows * C;
  scaleRowsK<T><<<blocks(gw), 256, 0, STREAM>>>(x, mask, rows, C, y);
}
// chai-1's PARALLEL pair track (af3-any-model modules.py, PairFormerIteration under chai): every update reads the
// stage's input z0 and they are summed, z = z0 + f1(z0) + f2(z0) + ..., where AlphaFold 3 applies them one after
// another. Each update after the first reads a copy of z0 and adds its residual into the pair (pairtrack.cuh's
// RESIDUAL_INTO): one copy a block and no difference taken - trunk 910 -> 714 ms on 5CAJ against a copy of z0
// and a difference per update. The ending-node triangle attention's output is NOT transposed back under chai
// (its fused attention concatenates [dir0(i,j), dir1(j,i)] before one output projection), so its residual goes
// in untransposed: AlphaFold 3's ending-node update at (j, i) is chai's at (i, j).
enum class PairUpdate { TriOut, TriIn, GridRow, GridCol, Transition };
template <class T>
void runPairUpdate(PairUpdate u, float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                   bool divide, int transitionFactor) {
  int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
  // (LNH: armed logits are the outgoing triangle's to take - any other update first writes the pair, so they are made now)
  if (u != PairUpdate::TriOut && tin90::LNH.want) tin90::lnhStandalone();
  switch (u) {
    case PairUpdate::TriOut: triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); break;
    case PairUpdate::TriIn: triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); break;
    case PairUpdate::GridRow: gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap); break;
    case PairUpdate::GridCol: gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap); break;
    case PairUpdate::Transition: transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition"); break;
  }
}
template <class T>
void parallelPairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap, bool divide,
                         int transitionFactor, std::initializer_list<PairUpdate> updates) {
  // (the block's input at the pair's own width: bf16 under PAIR16)
  size_t pc = (size_t)n * n * C, e = PAIR16 ? 2 : 4;
  float* base = scratch<float>("par.base", (pc * e + 3) / 4);
  CK(cudaMemcpyAsync(base, pair, pc * e, cudaMemcpyDeviceToDevice, STREAM));
  bool first = true;
  for (PairUpdate u : updates) {
    if (first && u != PairUpdate::GridCol) {     // the first runs on the pair itself
      runPairUpdate<T>(u, pair, mask, n, C, pre, swap, divide, transitionFactor);
      first = false; continue;
    }
    first = false;
    // reading the block's input, adding into the pair (into()); the ending-node attention untransposed
    RESIDUAL_INTO = pair; RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
    runPairUpdate<T>(u, base, mask, n, C, pre, swap, divide, transitionFactor);
    RESIDUAL_INTO = nullptr; RESIDUAL_UNTRANSPOSED = false;
  }
}

template <class PT = zs::T>
__global__ void toBf16K(const float* x, PT* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = fromF<PT>(x[i]);
}
template <class PT>
__global__ void fromBf16K(const PT* x, float* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) reinterpret_cast<float4*>(y)[i] = pairLd4<PT>(reinterpret_cast<const float*>(x), i << 2);
    return;
  }
  if (i < n) y[i] = toF(x[i]);
}
// ---------------------------------------------------------------- embedder
// pair[i][j] = left[i] + right[j] (+ optional constant row prev0[c] on pass 0)
template <class PT = float>
__global__ void outerSumK(const float* left, const float* right, float* pair, int n, int C, const float* prev0 = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= (size_t)n * n * c4) return;
    int c = (int)(t % c4) << 2; size_t ij = t / c4; int i = (int)(ij / n), j = (int)(ij % n);
    float4 l = *(const float4*)(left + (size_t)i * C + c);
    float4 r = *(const float4*)(right + (size_t)j * C + c);
    float4 s = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
    if (prev0) {
      float4 p0 = __ldg(reinterpret_cast<const float4*>(prev0 + c));
      if constexpr (!std::is_same_v<PT, float>) {
        s.x = toF(fromF<PT>(s.x)) + p0.x;
        s.y = toF(fromF<PT>(s.y)) + p0.y;
        s.z = toF(fromF<PT>(s.z)) + p0.z;
        s.w = toF(fromF<PT>(s.w)) + p0.w;
      } else {
        s.x += p0.x; s.y += p0.y; s.z += p0.z; s.w += p0.w;
      }
    }
    pairSt4<PT>(pair, t << 2, s);
    return;
  }
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  float s = left[(size_t)i * C + c] + right[(size_t)j * C + c];
  if (prev0) {
    if constexpr (!std::is_same_v<PT, float>) s = toF(fromF<PT>(s)) + prev0[c];
    else s += prev0[c];
  }
  pairSt<PT>(pair, t, s);
}
// rows [r0, r0 + cnt) of the pair (as pair rows i*n+j) = left[i] + right[j] + add[row]
template <class PT = float>
__global__ void outerSumRowsK(const float* left, const float* right, const float* add, float* pair, size_t r0, size_t cnt,
                              int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= cnt * c4) return;
    int c = (int)(t % c4) << 2; size_t ij = r0 + t / c4; size_t i = ij / n, j = ij % n;
    float4 l = *(const float4*)(left + i * C + c);
    float4 r = *(const float4*)(right + j * C + c);
    float4 a = *(const float4*)(add + (t << 2));
    pairSt4<PT>(pair, r0 * C + (t << 2), make_float4(l.x + r.x + a.x, l.y + r.y + a.y, l.z + r.z + a.z, l.w + r.w + a.w));
    return;
  }
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; size_t i = ij / n, j = ij % n;
  pairSt<PT>(pair, r0 * C + t, left[i * C + c] + right[j * C + c] + add[t]);
}
// AF3's relative encoding, 139 one-hot columns, folded straight into its projection: each
// pair adds the four or five weight rows its one-hot selects.
template <class PT = float>
__global__ void relativeEncodingK(const int* residueIndex, const int* tokenIndex, const int* asymId,
                                  const int* entityId, const int* symId, const float* Wpos, float* pair,
                                  int n, int C, int maxIdx, int maxChain, size_t t0 = 0, size_t tEnd = 0) {
  // [t0, tEnd): the elements this launch covers (a sharded pair's held rows); tEnd 0, all of them
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    int positionBins = 2 * maxIdx + 2;
    auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
    int offset = clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx);
    int c0 = sameChain ? offset : 2 * maxIdx + 1;
    bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
    int tokenOffset = clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx);
    int c1 = positionBins + (sameResidue ? tokenOffset : 2 * maxIdx + 1);
    int relChain = clamp(symId[i] - symId[j] + maxChain, 2 * maxChain);
    int c3 = positionBins * 2 + 1 + (sameEntity ? relChain : 2 * maxChain + 1);
    float4 w0 = *(const float4*)(Wpos + (size_t)c0 * C + c);
    float4 w1 = *(const float4*)(Wpos + (size_t)c1 * C + c);
    float4 w3 = *(const float4*)(Wpos + (size_t)c3 * C + c);
    float4 v = make_float4(w0.x + w1.x + w3.x, w0.y + w1.y + w3.y, w0.z + w1.z + w3.z, w0.w + w1.w + w3.w);
    if (sameEntity) {
      float4 we = *(const float4*)(Wpos + (size_t)(positionBins * 2) * C + c);
      v.x += we.x; v.y += we.y; v.z += we.z; v.w += we.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int positionBins = 2 * maxIdx + 2;
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
  int offset = clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx);
  int c0 = sameChain ? offset : 2 * maxIdx + 1;
  bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
  int tokenOffset = clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx);
  int c1 = positionBins + (sameResidue ? tokenOffset : 2 * maxIdx + 1);
  int relChain = clamp(symId[i] - symId[j] + maxChain, 2 * maxChain);
  int c3 = positionBins * 2 + 1 + (sameEntity ? relChain : 2 * maxChain + 1);
  float v = Wpos[(size_t)c0 * C + c] + Wpos[(size_t)c1 * C + c] + Wpos[(size_t)c3 * C + c];
  if (sameEntity) v += Wpos[(size_t)(positionBins * 2) * C + c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
// chai-1's relative encoding (af3-any-model evoformer.py): two 67-class one-hots, the residue separation (same
// chain: clip(ri_i - ri_j + 33, 0, 65), else 66) and the token separation (same residue of the same chain:
// clip(ti_i - ti_j + 32, 0, 65), else 66), through a BIASED linear - its frozen single-chain token-pair columns
// are in the bias. Blob revision 3 adds what that bias holds only at its single-chain classes: RelativeChain and
// RelativeEntity, rows ce[rchain] + ce[6 + rent] of a [9, C] table (rel_e = entity_i - entity_j; rchain 5 across
// entities, else clip(sym_i - sym_j + 2, 0, 4); rent clip(rel_e + 1, 0, 2)) - and the trunk half of the declared-bond
// projection, bond[i][j] * Wbond (chai1_bond_trunk). Either absent (revision 2, or no bond declared) adds nothing.
template <class PT = float>
__global__ void chaiRelativeEncodingK(const int* __restrict__ residueIndex, const int* __restrict__ tokenIndex,
                                      const int* __restrict__ asymId, const int* __restrict__ entityId,
                                      const int* __restrict__ symId, const float* __restrict__ Wpos,
                                      const float* __restrict__ bias, const float* __restrict__ ce,
                                      const float* __restrict__ bond, const float* __restrict__ Wbond,
                                      float* __restrict__ pair, int n, int C) {
  auto clip = [](int v) { return v < 0 ? 0 : (v > 65 ? 65 : v); };
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)n * n * c4) return;
    int c = (int)(t4 % c4) << 2; size_t ij = t4 / c4; int i = (int)(ij / n), j = (int)(ij % n);
    int ai = __ldg(asymId + i), aj = __ldg(asymId + j);
    int ri = __ldg(residueIndex + i), rj = __ldg(residueIndex + j);
    bool sameChain = ai == aj;
    int rss = sameChain ? clip(ri - rj + 33) : 66;
    int rts = sameChain && ri == rj ? clip(__ldg(tokenIndex + i) - __ldg(tokenIndex + j) + 32) : 66;
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 w0 = __ldg(reinterpret_cast<const float4*>(Wpos + (size_t)rss * C + c));
    float4 w1 = __ldg(reinterpret_cast<const float4*>(Wpos + (size_t)(67 + rts) * C + c));
    float4 v = make_float4(b4.x + w0.x + w1.x, b4.y + w0.y + w1.y, b4.z + w0.z + w1.z, b4.w + w0.w + w1.w);
    if (ce) {
      int relE = __ldg(entityId + i) - __ldg(entityId + j), relS = __ldg(symId + i) - __ldg(symId + j) + 2;
      int rchain = relE != 0 ? 5 : (relS < 0 ? 0 : relS > 4 ? 4 : relS);
      int rent = relE + 1 < 0 ? 0 : relE + 1 > 2 ? 2 : relE + 1;
      float4 ce0 = __ldg(reinterpret_cast<const float4*>(ce + (size_t)rchain * C + c));
      float4 ce1 = __ldg(reinterpret_cast<const float4*>(ce + (size_t)(6 + rent) * C + c));
      v.x += ce0.x + ce1.x; v.y += ce0.y + ce1.y; v.z += ce0.z + ce1.z; v.w += ce0.w + ce1.w;
    }
    if (bond && Wbond) {
      float bnd = __ldg(bond + ij);
      float4 wb = __ldg(reinterpret_cast<const float4*>(Wbond + c));
      v.x += bnd * wb.x; v.y += bnd * wb.y; v.z += bnd * wb.z; v.w += bnd * wb.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  bool sameChain = asymId[i] == asymId[j];
  int rss = sameChain ? clip(residueIndex[i] - residueIndex[j] + 33) : 66;
  int rts = sameChain && residueIndex[i] == residueIndex[j] ? clip(tokenIndex[i] - tokenIndex[j] + 32) : 66;
  float v = bias[c] + Wpos[(size_t)rss * C + c] + Wpos[(size_t)(67 + rts) * C + c];
  if (ce) {
    int relE = entityId[i] - entityId[j], relS = symId[i] - symId[j] + 2;
    int rchain = relE != 0 ? 5 : (relS < 0 ? 0 : relS > 4 ? 4 : relS);
    int rent = relE + 1 < 0 ? 0 : relE + 1 > 2 ? 2 : relE + 1;
    v += ce[(size_t)rchain * C + c] + ce[(size_t)(6 + rent) * C + c];
  }
  if (bond && Wbond) v += bond[ij] * Wbond[c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
// chai-1's MSA features (af3-any-model featurization.py create_msa_feat, chai1): 41 columns per row and token,
// [is_paired | source one-hot (6; row 0 class 4, else 2) | deletion value | has deletion | one_hot(msa, 32)],
// through a BIASED linear, plus the recycled single's projection. is_paired (af3-any-model 7cc3165): a homolog row of
// the PAIRED block (0 < s < pairedRows), on a live token whose chain has a hit in that row (a live non-gap entry) and
// whose row's first token's chain has one too - `chainHit` below; "covers more than one chain" marked every row of a
// complex, since AF3 lays the unpaired rows side by side.
__global__ void chaiChainHitK(const int* rows, const float* msaMask, const int* asymId, int* chainHit, size_t count, int n,
                              int chains) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count) return;
  size_t s = t / n; int k = (int)(t % n);
  if (msaMask[t] != 0 && rows[t] != 21) chainHit[s * chains + asymId[k]] = 1;
}
__global__ void chaiMsaEmbedK(const int* __restrict__ rows, const float* __restrict__ deletion,
                              const float* __restrict__ msaMask, const int* __restrict__ asymId,
                              const int* __restrict__ chainHit, int chains, int pairedRows,
                              const int* __restrict__ isLigand, const float* __restrict__ Wmsa,
                              const float* __restrict__ bias, const float* __restrict__ fromSingle,
                              float* __restrict__ msa, size_t count, int n, int C,
                              const int* __restrict__ source = nullptr, const int* __restrict__ pairedCell = nullptr) {
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= count * c4) return;
    int c = (int)(t4 % c4) << 2; size_t row = t4 / c4; int token = (int)(row % n); size_t s = row / n;
    bool paired = pairedCell ? __ldg(pairedCell + row) != 0
               : s > 0 && s < (size_t)pairedRows && __ldg(msaMask + row) != 0
               && __ldg(chainHit + s * chains + __ldg(asymId + token)) && __ldg(chainHit + s * chains + __ldg(asymId));
    float d = __ldg(deletion + row);
    int code = __ldg(rows + row);
    if (isLigand && __ldg(isLigand + token)) code = s == 0 ? 20 : 31;
    int srcIdx = pairedCell ? __ldg(source + row) : s == 0 ? 4 : source ? __ldg(source + s) : 2;
    float ad = atanf(d / 3.f) * (2.f / 3.14159265358979f);
    float cd = fminf(fmaxf(d, 0.f), 1.f);
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 wp = paired ? __ldg(reinterpret_cast<const float4*>(Wmsa + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ws = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)(1 + srcIdx) * C + c));
    float4 w7 = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)7 * C + c));
    float4 w8 = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)8 * C + c));
    float4 wc = (code >= 0 && code < 32) ? __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)(9 + code) * C + c))
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fs = __ldg(reinterpret_cast<const float4*>(fromSingle + (size_t)token * C + c));
    reinterpret_cast<float4*>(msa)[t4] = make_float4(
      (b4.x + wp.x + ws.x + ad * w7.x + cd * w8.x + wc.x) + fs.x,
      (b4.y + wp.y + ws.y + ad * w7.y + cd * w8.y + wc.y) + fs.y,
      (b4.z + wp.z + ws.z + ad * w7.z + cd * w8.z + wc.z) + fs.z,
      (b4.w + wp.w + ws.w + ad * w7.w + cd * w8.w + wc.w) + fs.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % n); size_t s = row / n;
  bool paired = pairedCell ? pairedCell[row] != 0
             : s > 0 && s < (size_t)pairedRows && msaMask[row] != 0
             && chainHit[s * chains + asymId[token]] && chainHit[s * chains + asymId[0]];
  float d = deletion[row];
  int code = rows[row];
  // a non-polymer token: chai's query row carries the unknown residue (20) and every other row its mask class
  // (31), where AlphaFold 3 puts the gap on all of them (featurization.py create_msa_feat, chai1)
  if (isLigand && isLigand[token]) code = s == 0 ? 20 : 31;
  // (each cell's database and IsPairedMSA as chai-lab gives them - batch.msaSource, batch.msaPaired, chai_pool.h -
  // else each row's: the query 4, the featuriser's per-row UNIREF90 2 / BFD_UNICLUST 0)
  float v = bias[c] + (paired ? Wmsa[c] : 0.f) + Wmsa[(size_t)(1 + (pairedCell ? source[row] : s == 0 ? 4 : source ? source[s] : 2)) * C + c]
          + atanf(d / 3.f) * (2.f / 3.14159265358979f) * Wmsa[(size_t)7 * C + c]
          + fminf(fmaxf(d, 0.f), 1.f) * Wmsa[(size_t)8 * C + c]
          + (code >= 0 && code < 32 ? Wmsa[(size_t)(9 + code) * C + c] : 0.f);
  msa[t] = v + fromSingle[(size_t)token * C + c];
}
// msa = one_hot(32) + clip(deletion) + atan(deletion/3)*2/pi, projected, plus the target
// feature's projection broadcast over rows.
// (width 35: an is_paired column, set on the query row (row < n) only where `pairedQuery` - boltz2
// says yes, rosettafold3 carries the column and leaves it zero - and only on a pass whose draw kept the query
// (`queryDrawn`, read on the device: a recycle pass replays as a captured graph, which would bake an argument)
__global__ void msaEmbedK(const int* rows, const float* deletion, const float* Wmsa, const float* fromTarget,
                          float* msa, size_t count, int n, int C, int width, bool pairedQuery,
                          const float* dnMsa = nullptr, const int* isDna = nullptr, const int* queryDrawn = nullptr,
                          const int* pairedCell = nullptr) {
  if (queryDrawn && !*queryDrawn) pairedQuery = false;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= count * c4) return;
    int c = (int)(t4 % c4) << 2; size_t row = t4 / c4; int token = (int)(row % n);
    int code = rows[row]; float d = deletion[row];
    float4 v = (code >= 0 && code < 32) ? *reinterpret_cast<const float4*>(Wmsa + (size_t)code * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    float cd = fminf(fmaxf(d, 0.f), 1.f);
    float ad = atanf(d / 3.f) * (2.f / 3.14159265358979f);
    float4 w32 = *reinterpret_cast<const float4*>(Wmsa + (size_t)32 * C + c);
    float4 w33 = *reinterpret_cast<const float4*>(Wmsa + (size_t)33 * C + c);
    float4 ft = *reinterpret_cast<const float4*>(fromTarget + (size_t)token * C + c);
    v.x += cd * w32.x + ad * w33.x + ft.x;
    v.y += cd * w32.y + ad * w33.y + ft.y;
    v.z += cd * w32.z + ad * w33.z + ft.z;
    v.w += cd * w32.w + ad * w33.w + ft.w;
    if (width > 34 && (pairedCell ? pairedCell[row] != 0 : pairedQuery && row < (size_t)n)) {
      float4 w34 = *reinterpret_cast<const float4*>(Wmsa + (size_t)34 * C + c);
      v.x += w34.x; v.y += w34.y; v.z += w34.z; v.w += w34.w;
    }
    if (dnMsa && isDna && code == 30 && isDna[token]) {
      float4 dn = *reinterpret_cast<const float4*>(dnMsa + c);
      v.x += dn.x; v.y += dn.y; v.z += dn.z; v.w += dn.w;
    }
    reinterpret_cast<float4*>(msa)[t4] = v;
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % n);
  int code = rows[row]; float d = deletion[row];
  float v = (code >= 0 && code < 32) ? Wmsa[(size_t)code * C + c] : 0.f;
  v += fminf(fmaxf(d, 0.f), 1.f) * Wmsa[(size_t)32 * C + c];
  v += atanf(d / 3.f) * (2.f / 3.14159265358979f) * Wmsa[(size_t)33 * C + c];
  if (width > 34 && (pairedCell ? pairedCell[row] != 0 : pairedQuery && row < (size_t)n)) v += Wmsa[(size_t)34 * C + c];
  // boltz2's DN row: Boltz's DNA unknown, where a DNA column reads class 30 (af3-any-model's boltz2_dn_msa)
  if (dnMsa && isDna && code == 30 && isDna[token]) v += dnMsa[c];
  msa[t] = v + fromTarget[(size_t)token * C + c];
}

// chai-1's rows a pass: its whole alignment, to chai-lab's FULL_DEPTH (data/dataset/msas/preprocess.py)
constexpr int CHAI_MSA_DEPTH = 16384;
struct Trunk {
  int n, S;                 // tokens, MSA rows used
  int C, Cs, Cm, F;         // pair, single, msa channels, target-feature width
  float *pair, *single, *msa, *targetFeat, *pairMask, *seqMask, *msaMask;
  float *prevPair, *prevSingle;
  bool inPlaceRecycle = false;         // the recycled pair is t.pair (makeTrunk)
  bool p16 = false;                    // t.pair and t.prevPair hold bf16 (usePair16): AF3's own activation precision
  int* msaRows; float* deletion;
  // the per-pass MSA draw (drawMsa, shared/af3/msa-draw.js): the featuriser's whole pool (P rows) stays on the host and
  // each pass's S rows are widened into msaRows/deletion/msaMask, which the trunk owns
  int P = 0; bool drawn = false; std::string drawMode; uint64_t drawSeed = 0;
  // the most rows a pass can read (S after the draw rules: the whole pool for protenix's count, chai-1's up to 16,384) -
  // every MSA-side memory choice is made against it, once: decided on a pass's own S, protenix's count (1 to P afresh each
  // pass) let a small early pass take a whole-rows lever whose room a later, larger one then lacked (Mol-1 on a GH200)
  int Smax = 0;
  int Sfull = 0;
  bool msaLateActive = false;
  bool msaLateNormal = false;
  int msaLateS = 0, msaLateKeep = 0;
  float msaLateSqrtQ = 1.f;
  float* msaMaskHt = nullptr;
  bool slot = false, slotShuffle = true; int slotChains = 0; std::vector<int> slotChain; std::vector<uint8_t> slotOcc;
  // protenix's (msaNativeSample): a pass reads a row COUNT drawn from [1, P] - S changes pass to pass, the buffers hold
  // the whole pool - and its MC dropout on the recycled pair's projection (mcOn: decided once a seed, the fold sets it)
  bool native = false, mcOn = false; uint32_t mcThreshold = 0; float mcScale = 1.f;
  bool prevRow = false;                // (#581: t.prevPair is ONE zero row - prevPairOneRow)
  int* queryDrawn = nullptr;                     // (device: 1 when this pass's row 0 is the pool's query)
  // (fable #894, namespace opm0 below) block 0's outer product update, kept from an eager pass and re-added by the later
  // passes of a fold that redraws no MSA row: opm0U the f32 addend [n][n][C], opm0Ln the attention's LayerNorm of the
  // same rows (named scratch of their own, outside the shared families). The fold's own: opm0Have is cleared before every
  // first pass and holds only while no scratch was given back (opm0Rel) - never looked up by an address or across jobs
  float* opm0U = nullptr; void* opm0Ln = nullptr; unsigned* opm0Ovf = nullptr;
  uint64_t opm0Rel = 0; uint32_t opm0Sig = 0; int opm0Mode = -1;
  bool opm0Have = false, opm0LnHave = false, opm0Flag = false, opm0NoRoom = false, opm0Later = false;
  // (step 2, level 2: a fold that redraws a few rows a pass. opm0Rows the kept pass's row ids, opm0Cur this pass's;
  // before every later pass the rows that came and left go up - opm0ResIdx: opm0Dcap ids, then opm0Dcap signs
  // (+1 came, -1 left, 0 unused), then one int the unpack kernel writes - with their cells and their embedding)
  std::vector<int> opm0Cur, opm0Rows; int opm0Dcap = 0, opm0Elig = -1, opm0ResPq = 0;
  bool opm0Gpu = false, opm0LnGiven = false;
  int opm0Ring = 0;     // (the changed rows' staging slot, this fold's)
  bool opm0K16 = false, opm0K16Kept = false;     // (step 2, 8-bit trunk: this block's outer product in the 16-bit kernel; the plane is from it)
  int* opm0ResIdx = nullptr; int* opm0ResCodes = nullptr; float* opm0ResDel = nullptr; float* opm0ResMask = nullptr;
  int* opm0ResPaired = nullptr; float* opm0ResMsa = nullptr;
  // (the count line of AF3_OPM0_HOIST=2: block 0's form in each pass the host ran - 0 its own, 1 its own and kept,
  // 2 the kept update added again, 3 the kept update plus the changed rows - and the last of them, which a replayed
  // graph repeats)
  int opm0Cnt[4] = {0, 0, 0, 0}; int opm0Last = -1, opm0Changed = 0;
  int* hostRows = nullptr; float* hostDeletion = nullptr; float* hostMask = nullptr; int* hostQuery = nullptr;
  // Boltz-2's msa_paired a cell (batch.msaPairedBits: bit 17 of each pool cell, boltz_pool.h), widened with the rows a
  // pass reads - a slot-filled chain's cells 0, as Boltz-2 marks a paired row's filled chain; null where the input has none
  int* msaPairedRows = nullptr; int* hostPaired = nullptr;
  int32_t* dMsaPool = nullptr; int* dSlotChain = nullptr; int* dDrawIdx = nullptr; size_t dDrawIdxCap = 0;
  int* hostDrawIdx = nullptr; size_t hostDrawIdxStride = 0; int drawRing = 0;
  cudaEvent_t drawHalf[2] = {nullptr, nullptr};      // (each half of the sixteen slots, behind its last copy: fillMsaRows)
  cudaEvent_t drawDone = nullptr;
  bool swap, divide;
  int pass = 0;              // the recycle pass embed() is building (chai-1 seeds the first from z_init/s_init)
  // several GPUs on a sharded pair (sharded.cuh): `pair` is this rank's slab, rows [shardLo, shardLo + shardRows); zS
  // and zTS the shared buffers it and z^T live in. shardLo -1: the whole pair
  int shardLo = -1, shardRows = 0;
  mg::Shared *zS = nullptr, *zTS = nullptr;
};
inline bool sharded(const Trunk& t) { return t.shardLo >= 0; }
// (opus) a recycle pass's LN of the last pass's pair read from the pair itself, before the pass's outer sum overwrites it -
// the same values as the copy into prevPair the fold made before every recycle pass (58 us a pass at 522 tokens). Where the
// whole pair's LN fits (not short of room), no MC dropout (its own branch), not in place. AF3_RECYCLE_COPY=1: the copy
inline bool recycleFromPair(const Trunk& t) {
  static const bool copyOn = getenv("AF3_RECYCLE_COPY") && atoi(getenv("AF3_RECYCLE_COPY"));
  return !copyOn && !t.inPlaceRecycle && !t.mcOn && !sharded(t) && !shortPair((size_t)t.n * t.n, t.C);
}
// (claude #581, ChatGPT: where the recycle term is read from the pair itself (recycleFromPair) the only reader of t.prevPair
// is pass 0's zero row (embed), so it is allocated as that one row - (n x n - 1) x C x (bf16 ? 2 : 4) B less a fold (0.50 GB at 1,400 tokens, bf16).
// Not with MC dropout (its pass reads every row; mcOn is decided per fold, so the model's rate decides here), nor with the
// trunk oracle's z_before_prev stage. t.prevRow records the choice with the buffer; a path that would read a whole
// prevPair stops loudly. AF3_PREVPAIR_ROW=0 off)
inline bool prevPairOneRow(const Trunk& t) {
  static const bool on = !(getenv("AF3_PREVPAIR_ROW") && !atoi(getenv("AF3_PREVPAIR_ROW")));
  return on && t.mcThreshold == 0 && recycleFromPair(t) && !M.has("oracle.trunk.stages.z_before_prev");
}
inline void prevRowWhole(const Trunk& t, const char* where) {
  if (!t.prevRow) return;
  fprintf(stderr, "internal: %s needs the whole recycled pair, which was allocated as one row (AF3_PREVPAIR_ROW=0)\n", where);
  lfExit(1);
}
// several GPUs on a sharded pair, short of room: this rank's share of the pair parked in host memory (PARK_HOST) and
// its shared buffer given back - collective, every rank alike (the choice is the agreed room's) - and brought home
inline LF_TLS size_t SHARE_PARKED = 0;          // (the shared buffer's bytes, while parked)
inline void parkShare(Trunk& t) {
  const size_t used = (size_t)t.shardRows * t.n * t.C * 2;
  if (PARK_HAVE < used) {
    if (PARK_HOST) CK(cudaFreeHost(PARK_HOST));
    if (cudaMallocHost(&PARK_HOST, used) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory to park this GPU's share of the pair: this input needs more host RAM\n", used / 1e9);
      lfExit(1);
    }
    PARK_HAVE = used;
  }
  CK(cudaMemcpyAsync(PARK_HOST, t.zS->local, used, cudaMemcpyDeviceToHost, STREAM));
  SHARE_PARKED = t.zS->bytes;
  mg::release({ "sh.z" }, mg::FREE);
  t.zS = nullptr; t.pair = nullptr;
}
inline void unparkShare(Trunk& t) {
  trimPool();                            // (the caller's scratch given back first, and the idle pages here: 24 GB of
                                         //  the sampler's a rank at 11,856 tokens on 4)
  t.zS = &mg::shared("sh.z", SHARE_PARKED);
  CK(cudaMemcpyAsync(t.zS->local, PARK_HOST, (size_t)t.shardRows * t.n * t.C * 2, cudaMemcpyHostToDevice, STREAM));
  t.pair = (float*)t.zS->local; SHARE_PARKED = 0;
}
// the pairs this rank holds, and the first of them (as a global pair index i*n + j)
inline size_t heldPairs(const Trunk& t) { return sharded(t) ? (size_t)t.shardRows * t.n : (size_t)t.n * t.n; }
inline size_t heldFirst(const Trunk& t) { return sharded(t) ? (size_t)t.shardLo * t.n : 0; }
// the pair indexed by global pair index (a kernel that reads or writes only held pairs)
inline float* pairBase(const Trunk& t) {
  return sharded(t) ? (float*)((char*)t.pair - heldFirst(t) * t.C * (t.p16 ? 2 : 4)) : t.pair;
}

// Whether an input fits the card, asked before the trunk allocates anything, so a fold past it is refused at once
// with the longest this card takes rather than running out partway (folding past the card - the pair in host
// memory, 10761 tokens on 40 GB in 2.7 h - is kept on branch tier2-host-pair). Beside its pair the trunk's
// scratch measured 0.63x the pair (11.6 GB beside an 18.4 GB pair at 6000 tokens on 40 GB), and more on a card
// short of shared memory, whose unfused kernels hold more: 1.8x the pair and a 20th of the card spare admit
// 6000 tokens on 40 GB, and 3200 but not 3500 on a simulated T4 - as measured. Scratch held counts as free.
// stays16: the pair stays bf16 past the trunk (af3.cu's pairStays16) - the f32 pair and its widening never exist, and
// the fold's floor is the trunk's bf16 pair beside the blocked triangle's f16 operand: PAIR16_FIT_TIMES of the f32
// pair, measured (below)
constexpr double PAIR16_FIT_TIMES = 1.15;
// ...and where the blocked triangle runs fused in bf16 (triangleBlockedFused - not the FP8 TN form of an Ada or Blackwell
// card, nor the unfused one of a T4), with the template stack's pair parked before its activation and the diffusion's
// biases a block at a time: the floor is the triangle's - the bf16 pair beside its whole b - 1.06 of the f32 pair,
// measured on a 40 GB A100 (8,600 tokens ran out there by 50 MB). b cannot be made in bands of k: a block's output is
// added into the pair before the next block's b is read from it (4632f67 did, and folded the wrong model)
constexpr double PAIR16_FUSED_FIT_TIMES = 1.06;
// 🔴 ...AND BESIDE THE PAIR, WHAT GROWS WITH THE ALIGNMENT: the MSA stack's rows and their features, ~460 bytes a token a
// row read a pass, measured. The rule above was the pair's alone, so with OpenFold3's 1,024 rows the check promised
// ~8,415 tokens on a 40 GB A100 and 8,128 ran out in the trunk's triangle by 20 MB (the trunk built at 22.68 GB with a
// 16.9 GB pair; 47.21 with 39.5 at 12,416 tokens on a GH200: ~2 GB of weights, already held when this is asked, and
// 0.47 MB a token at 1,024 rows - 2026-12-01). The per-row figure is rounded up
constexpr double MSA_FIT_BYTES = 480;
// 🔴 ...AND THE CONFIDENCE HEAD, NOT THE TRUNK, IS THE FOLD'S FLOOR: its own bf16 pair and its triangle's whole bf16 b
// (one f32 pair's bytes together, the trunk's pair parked meanwhile) and its smaller pair-sized tensors (conf.ln,
// .ln2, .own, .symT, .logits and the TM terms, ~96 bytes a pair): 1.19 of the f32 pair against the trunk's 1.06. The
// check was the trunk's alone, and three folds just under its line ran out - 7,936 tokens on a 40 GB A100 and 12,416
// on a GH200 in the head, 4,224 under --memory=16 in the head and 5,504 under --memory=24 in cuBLAS's workspace
// beside the trunk's triangle (2026-12-01)
constexpr double CONF_FIT_TIMES = 1.19;
// 🔴 ...AND FOUR FAMILIES HOLD MORE THAN THAT RULE, EACH IN A MODULE OF ITS OWN: measured by folding each at fractions of
// the line the rule above draws (whole 40 GB A100, OpenFold3's settings: 1,024 rows, 4 passes, 5 x 200), the line
// moved to the largest that folded. AlphaFold 3, OpenBind-0, RoseTTAFold3 and IntelliFold-2 fold at 97% of it and take
// no factor (2026-12-01):
//   Boltz-2 (msaDoubleAddPair)       its pre-MSA pair beside the MSA stack's outer-product and transition rows,
//                                    the copy parked in host memory where they do not fit beside it
//   Chai-1 (groupedOuterProduct)     the same copy and its parallel block's par.base, a second pair
//   Protenix-2 (protenixScores)      its template stack's 108 f32 features a pair over every slot, empty ones too
//                                    (templateMeanOverAllSlots), with the stack's 64-channel f32 rows beside them
//   Mol-1 (pairMixer)                its confidence head's pair, wider than the trunk's
// Each factor multiplies everything the check counts that grows with the input: (stated line / largest folded)^2.
// (40 GB A100, stated -> largest folded: Boltz-2 7,476 -> 6,464 with its copy parked, Chai-1 5,233 -> 3,712 parked,
// Protenix-2 5,385 -> 4,352, Mol-1 3,326 -> 2,368). (Protenix-2 at 4,160, 96% of its 4,317, once failed "CUDA unknown
// error before stage single": the scratch pages had taken the card's last free memory, not this line - common.cuh,
// CARD_FREE_KEPT - and it folds since, in 558 s at OpenFold3's settings)
constexpr double BOLTZ2_FIT_TIMES = 1.34, CHAI1_FIT_TIMES = 1.99, PROTENIX2_FIT_TIMES = 1.53, MOL1_FIT_TIMES = 1.97;
// 🔴 ...AND THE WEIGHT CACHES THE FOLD MAKES AFTER IT IS ASKED: the modules build their half, bf16 and fused copies of
// the weights on first use, so they are not yet held when the check measures free memory - the same bytes at every
// length, by family. Measured on a 40 GB A100, from the trunk built to the fold's end at 512 and 1,024 tokens alike
// (IntelliFold-2 1.29 / 1.31 GB, Boltz-2 0.67 / 0.67; OpenDDE's trunk 0.60 / 0.58, its structural stage being its own
// check's): AlphaFold 3, OpenBind-0 and RoseTTAFold3 0.37 GB, Boltz-2 0.67, Chai-1 0.44, Protenix-2 0.54, Mol-1 0.49,
// IntelliFold-2 1.31, OpenDDE 0.60, each kept back with a quarter more. On a 40 GB card they hid in the spare; under a
// T4's 15 GB, Boltz-2, Chai-1 and IntelliFold-2 ran out at 97% of the line in the trunk's triangle by 0.07-0.18 GB, and
// OpenDDE at 512 tokens took the ordinary paths it then had no room for (2026-12-01). (An FP8 card's caches are smaller)
inline size_t familyCacheBytes() {
  double gb = 0.37;
  if (M.flag("trunk.dialect.groupedOuterProduct")) gb = 0.44;
  else if (M.flag("trunk.dialect.msaDoubleAddPair")) gb = 0.67;
  else if (M.flag("trunk.dialect.pairMixer")) gb = 0.49;
  else if (M.flag("trunk.dialect.protenixScores")) gb = 0.54;
  else if (M.flag("trunk.dialect.if2ProfileMsa")) gb = 1.31;
  else if (M.flag("trunk.dialect.structuralTokens")) gb = 0.60;
  return (size_t)(gb * 1.25 * 1e9);
}
inline double familyFitTimes() {
  if (M.flag("trunk.dialect.groupedOuterProduct")) return CHAI1_FIT_TIMES;
  if (M.flag("trunk.dialect.msaDoubleAddPair")) return BOLTZ2_FIT_TIMES;
  if (M.flag("trunk.dialect.pairMixer")) return MOL1_FIT_TIMES;
  if (M.flag("trunk.dialect.protenixScores")) return PROTENIX2_FIT_TIMES;
  return 1.0;
}
inline bool foldFits(int n, int C, bool stays16 = false, bool quiet = false) {
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  const bool fusedTri = blockedFused(n, C) && !(C <= 256 && fp8Tensor());
  const double fam = familyFitTimes();
  double perPair = fam * C * 4 * std::max(stays16 ? (fusedTri ? PAIR16_FUSED_FIT_TIMES : PAIR16_FIT_TIMES) : 1.8,
                                          M.has("confidence.pairChannels") ? CONF_FIT_TIMES : 0.0);
  // (batch.numMsa is a cap, boltz2's 16,384: past the 1,024 rows the factors were measured at, only the rows there are)
  const double msaRows = M.has("batch.numMsa") ? std::min<double>(M.meta("batch.numMsa"), std::max<double>(1024, M.meta("batch.sequences"))) : 1;
  const double perToken = fam * MSA_FIT_BYTES * msaRows;
  const size_t keep = spareKept(t, 20) + FOLD_CACHE_BYTES;
  size_t need = (size_t)((double)n * n * perPair + n * perToken) + keep;
  if (need <= f) return true;
  // (the longest n with perPair n^2 + perToken n within what is free)
  const double room = f > keep ? (double)(f - keep) : 0;
  int most = (int)((std::sqrt(perToken * perToken + 4 * perPair * room) - perToken) / (2 * perPair));
  if (quiet) return false;
  fprintf(stderr, "%d tokens do not fit this card: the fold needs ~%.1f GB of it and %.1f GB is free - it folds up to "
          "~%d tokens\n", n, need / 1e9, f / 1e9, most);
  return false;
}
// Chai-1, Protenix-2 and Mol-1 read their whole alignment (makeTrunk), where foldFits counts 1,024 rows and shortPair
// none: Mol-1's 16,384 rows at 762 tokens hold 9.7 GB to the fold's end, nine times its f32 pair. Beside the rows and the
// outer product's two operands, the ordinary paths need this many times the f32 pair - more for Mol-1, whose
// width has no fused triangle (measured on an H100)
constexpr double DEEP_MSA_TIMES = 6, MOL1_DEEP_MSA_TIMES = 11;
inline LF_TLS size_t DEEP_MSA_FLOOR = 0;     // (what the MSA's whole forms, asked for first, leave for that: msaBlock)
inline bool deepMsaFits(int n, int C, bool fast) {
  DEEP_MSA_FLOOR = 0;
  const bool chai = M.flag("trunk.dialect.chaiMsaFeatures");
  const int rows = (int)M.meta("batch.sequences");
  if (!(chai || M.flag("trunk.dialect.msaNativeSample")) || M.meta("batch.numMsa", 0) < 1024 || rows <= 1024) return true;
  const double pair = (double)n * n * C * 4, msa = (double)rows * n * (M.meta("trunk.embedder.msaChannels") + 3) * 4;
  const double operands = 2.0 * rows * n * M.meta("trunk.msaBlocks.0.outerProductMean.outerChannels") * (fast && !chai ? 2 : 4);
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  // (refused only on what every path must still allocate: a drawn count's operands may be small, so are a short input's
  // chunks, and a server already holds the weight caches)
  const double need = msa + (chai ? operands : 0) + pair + std::min<double>(4 * pair, spareKept(t, 20));
  if (need > f) {
    fprintf(stderr, "%d tokens with %d MSA rows do not fit this card: the fold needs over %.1f GB of it and %.1f GB is free - "
            "give it a shallower alignment, or a --max-msa below 1024\n", n, rows, need / 1e9, f / 1e9);
    return false;
  }
  const double left = shortPairRoomHere() - msa - operands - (chai ? msa / 2 : 0);     // (chai-1's msaatt.ln is always whole)
  const double ordinary = (M.flag("trunk.dialect.pairMixer") ? MOL1_DEEP_MSA_TIMES : DEEP_MSA_TIMES) * pair;
  if (left >= ordinary) DEEP_MSA_FLOOR = (size_t)(operands + ordinary) + FOLD_CACHE_BYTES;
  return true;
}
// ---------------------------------------------------------------- the fold's pair in bf16
// Whether every stack this trunk runs can hold its pair in bf16: the pairformer's and the MSA stack's updates
// all have bf16 forms (pairBf16Ok), and nothing takes Chai-1's parallel block or a big-input path.
inline bool pair16Eligible(const Trunk& t) {
  if (!pairBf16Ok(t.n, t.C, "trunk.pairformerBlocks.0")) return false;
  if (M.has("trunk.msaBlocks.0.pairChannels") && !pairBf16Ok(t.n, t.C, "trunk.msaBlocks.0")) return false;
  return true;
}
// t.pair and t.prevPair (re)allocated in the precision a fold asks for, zeroed - the recycled state of a fresh fold
inline void usePair16(Trunk& t, bool on) {
  size_t pc = (size_t)t.n * t.n * t.C, e = on ? 2 : 4;
  if ((on != t.p16 || !t.pair) && sharded(t)) { fprintf(stderr, "a sharded pair stays bf16\n"); lfExit(1); }
  if (on != t.p16 || !t.pair) {
    const bool shared = mg::splitting(t.pair);     // (several GPUs: the shared pair has f32's room, and is kept)
    if (t.pair && !shared) { CK(cudaFree(t.pair)); ++MEM_GEN; }
    if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); ++MEM_GEN; t.prevPair = nullptr; }
    if (!shared) t.pair = on ? reinterpret_cast<float*>(dallocT<zs::T>(pc)) : dalloc(pc);
    t.p16 = on;
  }
  // (made here whenever it is missing: a pair kept bf16 past the trunk - TRUNK_PAIR16 - gives prevPair back at the
  // trunk's end, and memset on the null pointer was "CUDA invalid argument" on every fold after the first)
  if (!t.prevPair && !t.inPlaceRecycle) {
    t.prevRow = !sharded(t) && prevPairOneRow(t);
    const size_t pe = t.prevRow ? (size_t)t.C : pc;
    t.prevPair = on ? reinterpret_cast<float*>(poolAllocT<zs::T>(pe)) : poolAlloc(pe);
  }
  CK(cudaMemsetAsync(t.inPlaceRecycle ? t.pair : t.prevPair, 0,
                     (!t.inPlaceRecycle && t.prevRow ? (size_t)t.C : sharded(t) ? heldPairs(t) * t.C : pc) * e, STREAM));
}
// ...and back to f32 when the trunk is done: the heads, the diffusion and the confidence head read an f32 pair, and
// the recycled pair is not needed again this fold
inline void pairToF32(Trunk& t) {
  if (!t.p16) return;
  size_t pc = (size_t)t.n * t.n * t.C;
  if (shortPair((size_t)t.n * t.n, t.C)) releaseScratch();   // (near the card's limit: the trunk's scratch first)
  if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); t.prevPair = nullptr; ++MEM_GEN; }
  float* f = poolAlloc(pc);
  WITH_P16(fromBf16K<PT><<<blocks((pc & 3) == 0 ? (pc >> 2) : pc), 256, 0, STREAM>>>(reinterpret_cast<const PT*>(t.pair), f, pc));
  CK(cudaFreeAsync(t.pair, STREAM)); t.pair = f; ++MEM_GEN;
  t.p16 = false;
}
__global__ void outerMaskK(const float* __restrict__ seq, float* __restrict__ pm, int n) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij < (size_t)n * n) pm[ij] = seq[ij / (unsigned)n] * seq[ij % (unsigned)n];
}
// wantPair16: the fold will hold its pair in bf16 where every stack takes it (af3.cu's want16) - allocated so here, never
// as an f32 pair first: that pair was 24.5 GB at 6,916 tokens, a transient peak, and 51 GB at 10,000 does not allocate
inline void fillMsaRows(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc = nullptr);
inline Trunk makeTrunk(const float* targetFeatHost, int msaCap, bool wantPair16 = false, const float* targetFeatDev = nullptr) {
  Trunk t{};
  t.n = (int)M.meta("batch.tokens");
  t.C = (int)M.meta("trunk.embedder.pairChannels");
  t.Cs = (int)M.meta("trunk.embedder.singleChannels");
  t.Cm = (int)M.meta("trunk.embedder.msaChannels");
  t.F = (int)M.meta("trunk.embedder.targetFeatWidth");
  // S of the pool's P rows a pass: msaCap (af3.cu's), and the featuriser's own batch.numMsa (AF3's num_msa, the page's depth)
  t.P = (int)M.meta("batch.sequences");
  t.S = std::min(t.P, msaCap);
  if (M.has("batch.numMsa")) t.S = std::min(t.S, (int)M.meta("batch.numMsa"));
  // 🔴 A FRESH DRAW OF THOSE S EVERY PASS (AF3's shuffle_msa in each pass, shared/af3/msa-draw.js) - but not for
  // chai-1, which does not shuffle, nor a batch read from an AF3 dump (no batch.numMsa), whose oracle was taken with
  // AF3_DETERMINISTIC_MSA's prefix: both keep the first S rows, as this port always did
  // 🔴 AND THE SLOT DRAW OVER IT (msa_draw.h msaSlotSources), every fold's default: a deep pool's rows still drawn as
  // above - chai-1's still its prefix, in file order - and each chain's gaps in them filled from that chain's own rows
  t.drawMode = MSA_DRAW;
  const bool chaiRows = M.flag("trunk.dialect.chaiMsaFeatures");
  // 🔴 CHAI-1 READS ITS WHOLE ALIGNMENT EVERY RECYCLE (chai-lab 0.6.1 chai1.py: recycle_msa_subsample=0, the MSA up
  // to FULL_DEPTH 16,384 rows, its chains stacked row for row by merge_main_msas_by_chain) - this port read AF3's 1,024
  // until 2026-12-03, and on CASP17 9zcl (a TCR on peptide-MHC) that lost the TCR's docking: TM 0.82 and the four
  // TCR-pMHC interfaces' DockQ ~0.2, against genuine Chai-1's 0.93 and ~0.6 on the identical alignments (0.93 / ~0.6
  // here with the rows). And its rows are chai-lab's own (cpp/featurise/chai_pool.h: the quota, numpy's quicksort,
  // the pairing and the joined dedup - at most 16,384), never drawn or slot-filled. A --max-msa below the
  // featuriser's default 1,024 still sets fewer, the first of them
  if (chaiRows && M.has("batch.numMsa")) {
    const int asked = (int)M.meta("batch.numMsa");
    t.S = std::min(t.P, asked < 1024 ? asked : CHAI_MSA_DEPTH);
  }
  t.slot = t.drawMode == "slot";
  // (chai-1 never: chai-lab reads its joined rows as they are, and batch.msaSource / msaPaired are per POOL cell)
  t.drawn = t.P > t.S && M.has("batch.numMsa") && !chaiRows && t.drawMode != "prefix";
  // ...and protenix's own: a random COUNT of the whole pool every pass, with no num_msa cap (shared/af3/msa-draw.js) -
  // drawn however shallow the alignment, so its buffers are sized for every row. A --max-msa below 1,024 caps the count
  t.native = M.flag("trunk.dialect.msaNativeSample") && M.has("batch.numMsa") && t.drawMode != "prefix";
  if (t.native) { if (M.meta("batch.numMsa") >= 1024) t.S = t.P; t.drawn = t.P > 1; }
  t.slot = t.slot && t.drawn && !t.native;
  t.Smax = t.S;
  t.Sfull = t.S;
  if (t.slot) {
    lf::MsaPoolView pool;
    if (M.has("batch.msaPacked")) pool.packed = M.i("batch.msaPacked");
    else { pool.codes = M.i("batch.msa"); pool.deletion = M.f("batch.deletionMatrix"); pool.mask = M.f("batch.msaMask"); }
    t.slotChains = lf::msaChainIndex(M.i("batch.asymId"), (size_t)t.n, t.slotChain);
    if (pool.packed) {
      // (opus-55-opt-h100: scan packed cells directly with per-row early exit; bit-identical to lf::msaChainOccupancy)
      t.slotOcc.assign((size_t)t.P * t.slotChains, 0);
      const size_t nn = (size_t)t.n;
      for (int r = 0; r < t.P; ++r) {
        const int32_t* p = pool.packed + (size_t)r * nn;
        uint8_t* o = t.slotOcc.data() + (size_t)r * t.slotChains;
        if (t.slotChains == 1) {
          for (size_t k = 0; k < nn; ++k) {
            const int32_t v = p[k];
            if (v & 0x10000) { const int c = (int8_t)(v & 0xff); if (c != 21 && c != 31) { o[0] = 1; break; } }
          }
        } else {
          int found = 0;
          for (size_t k = 0; k < nn; ++k) {
            const int32_t v = p[k];
            if (v & 0x10000) {
              const int c = (int8_t)(v & 0xff);
              if (c != 21 && c != 31) {
                const int ch = t.slotChain[k];
                if (!o[ch]) { o[ch] = 1; if (++found == t.slotChains) break; }
              }
            }
          }
        }
      }
    } else {
      t.slotOcc = lf::msaChainOccupancy(pool, t.P, (size_t)t.n, t.slotChain, t.slotChains);
    }
    t.slotShuffle = !chaiRows;
  }
  if (M.meta("trunk.dialect.recycleMcDropout", 0) > 0) {
    const double rate = M.meta("trunk.dialect.recycleMcDropout");
    t.mcThreshold = lf::mcDropoutThreshold(rate); t.mcScale = (float)(1.0 / (1.0 - rate));
  }
  t.swap = M.flag("trunk.dialect.swapTransposedBias");
  t.divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  size_t pairs = (size_t)t.n * t.n;
  zPairSet(t.C);
  t.p16 = wantPair16 && pair16Eligible(t);
  const size_t e = t.p16 ? 2 : 4;
  auto pairAlloc = [&] { return t.p16 ? reinterpret_cast<float*>(dallocT<zs::T>(pairs * t.C)) : dalloc(pairs * t.C); };
  if (mg::WORLD > 1 && sh::ON) {
    // several GPUs on a sharded pair: this rank's slab and its z^T twin (shared), the MSA shared for its all-gathers,
    // the recycled pair the pair itself
    if (!t.p16) { fprintf(stderr, "a sharded pair is bf16: fold with --fast\n"); lfExit(1); }
    // every rank at least one 16-row share (each holding real rows): a rank with none would launch empty grids
    if (mg::WORLD > (t.n + 15) / 16) {
      fprintf(stderr, "%d tokens fold on at most %d GPUs (a GPU takes rows 16 at a time)\n", t.n, (t.n + 15) / 16); lfExit(1);
    }
    int lo, hi; sh::rowsOf(t.n, mg::RANK, lo, hi);
    const size_t slab = (size_t)sh::maxStored(t.n) * t.n * t.C * e;
    t.zS = &mg::shared("sh.z", slab); t.zTS = nullptr;     // (z^T made where a form wants it: sh::pairUpdates)
    t.pair = (float*)t.zS->local; t.shardLo = lo; t.shardRows = sh::storedRows(t.n, mg::RANK);
    t.msa = (float*)mg::shared("trunk.msa", std::max<size_t>(1, (size_t)t.S * t.n * t.Cm * 4)).local;
    t.single = dalloc((size_t)t.n * t.Cs);
    t.inPlaceRecycle = true; t.prevPair = nullptr; t.prevSingle = dalloc((size_t)t.n * t.Cs);
    CK(cudaMemsetAsync(t.pair, 0, slab, STREAM));
  } else {
  t.pair = pairAlloc(); t.single = dalloc((size_t)t.n * t.Cs);
  t.msa = dalloc((size_t)t.S * t.n * t.Cm);
  // on a card short of room the recycled pair is the pair itself, re-embedded in place (embed): no second
  // pair-sized tensor - 9 GB at 4192 tokens - and the first pass starts from a zeroed pair
  t.inPlaceRecycle = shortPair(pairs, t.C);
  t.prevRow = !t.inPlaceRecycle && prevPairOneRow(t);
  const size_t prevElems = t.prevRow ? (size_t)t.C : pairs * t.C;
  t.prevPair = t.inPlaceRecycle ? nullptr : t.p16 ? reinterpret_cast<float*>(poolAllocT<zs::T>(prevElems)) : poolAlloc(prevElems);
  t.prevSingle = dalloc((size_t)t.n * t.Cs);
  CK(cudaMemsetAsync(t.inPlaceRecycle ? t.pair : t.prevPair, 0, (t.inPlaceRecycle ? pairs * t.C : prevElems) * e, STREAM));
  }
  CK(cudaMemsetAsync(t.prevSingle, 0, (size_t)t.n * t.Cs * 4, STREAM));
  if (targetFeatDev) {
    t.targetFeat = dalloc((size_t)t.n * t.F);
    CK(cudaMemcpyAsync(t.targetFeat, targetFeatDev, (size_t)t.n * t.F * 4, cudaMemcpyDeviceToDevice, STREAM));
  } else {
    t.targetFeat = upload(targetFeatHost, (size_t)t.n * t.F);
  }
  t.seqMask = const_cast<float*>(Fdev("batch.seqMask"));
  t.pairMask = dalloc(pairs);
  outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(t.seqMask, t.pairMask, t.n);
  // The trunk's own S rows, widened from the pool (batch.msaPacked, msa_draw.h) - the first S here, and a pass's own
  // draw from drawMsa where the rows are drawn. The pool never goes to the device: 16384 rows of a large fold would
  // be 1.6 GB beside its pair.
  const size_t rows = (size_t)t.S * t.n;
  t.msaRows = poolAllocT<int>(rows); t.deletion = poolAlloc(rows); t.msaMask = poolAlloc(rows);
  t.queryDrawn = poolAllocT<int>(1);
  // (opus-55-opt-h100: reuse pinned MSA staging buffers across folds instead of cudaMallocHost/cudaFreeHost each fold)
  struct TrunkHostPin {
    int* rows = nullptr; float* del = nullptr; float* mask = nullptr; int* query = nullptr; int* paired = nullptr;
    int* drawIdx = nullptr; size_t drawIdxCap = 0;
    size_t cap = 0, pairedCap = 0; cudaEvent_t ev = nullptr, half[2] = {nullptr, nullptr};
  };
  static LF_TLS TrunkHostPin pin{};
  static LF_TLS bool pinHooked = false;
  if (!pinHooked) {
    FORGET_HOOKS.push_back([] {
      if (pin.ev) { CK(cudaEventDestroy(pin.ev)); pin.ev = nullptr; }
      for (cudaEvent_t e : pin.half) if (e) CK(cudaEventDestroy(e));
      for (void* p : {(void*)pin.rows, (void*)pin.del, (void*)pin.mask, (void*)pin.query, (void*)pin.paired, (void*)pin.drawIdx})
        if (p) CK(cudaFreeHost(p));
      pin = TrunkHostPin{};
    });
    pinHooked = true;
  }
  const size_t idxStride = (size_t)t.S * (size_t)(1 + std::max(1, t.slotChains));
  const size_t idxNeed = idxStride * 16;
  if (pin.drawIdxCap < idxNeed) {
    if (pin.drawIdx) CK(cudaFreeHost(pin.drawIdx));
    CK(cudaMallocHost(&pin.drawIdx, idxNeed * sizeof(int)));
    pin.drawIdxCap = idxNeed;
  }
  t.hostDrawIdx = pin.drawIdx; t.hostDrawIdxStride = idxStride; t.drawRing = 0;
  if (pin.cap < rows) {
    for (void* p : {(void*)pin.rows, (void*)pin.del, (void*)pin.mask}) if (p) CK(cudaFreeHost(p));
    CK(cudaMallocHost(&pin.rows, rows * 4)); CK(cudaMallocHost(&pin.del, rows * 4));
    CK(cudaMallocHost(&pin.mask, rows * 4));
    pin.cap = rows;
  }
  if (!pin.query) CK(cudaMallocHost(&pin.query, 4));
  if (!pin.ev) CK(cudaEventCreateWithFlags(&pin.ev, cudaEventDisableTiming));
  t.hostRows = pin.rows; t.hostDeletion = pin.del; t.hostMask = pin.mask; t.hostQuery = pin.query;
  if (M.meta("batch.msaPairedBits", 0) > 0) {
    t.msaPairedRows = poolAllocT<int>(rows);
    if (pin.pairedCap < rows) {
      if (pin.paired) CK(cudaFreeHost(pin.paired));
      CK(cudaMallocHost(&pin.paired, rows * 4));
      pin.pairedCap = rows;
    }
    t.hostPaired = pin.paired;
  }
  t.drawDone = pin.ev;
  for (int h = 0; h < 2; ++h) {      // (one never recorded counts as done)
    if (!pin.half[h]) CK(cudaEventCreateWithFlags(&pin.half[h], cudaEventDisableTiming));
    t.drawHalf[h] = pin.half[h];
  }
  CK(cudaEventRecord(t.drawDone, STREAM));
  if (!t.drawn) {
    std::vector<int> first(t.S);
    for (int k = 0; k < t.S; ++k) first[k] = k;
    fillMsaRows(t, first);
  }
  return t;
}

// Bit-exact GPU unpack of packed MSA pool cells (single-chain & multi-chain slot draws; AF3_GPU_MSA=1).
__global__ void __launch_bounds__(256)
unpackMsaPoolK(const int32_t* __restrict__ pool, const int* __restrict__ chosen,
               const int* __restrict__ slotSrc, const int* __restrict__ chainOf,
               int S, int n, int chains,
               int* __restrict__ codes, float* __restrict__ deletion,
               float* __restrict__ mask, int* __restrict__ paired, int* __restrict__ queryDrawn) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0) *queryDrawn = (chosen[0] == 0) ? 1 : 0;
  const size_t tot = (size_t)S * n;
  if (t >= tot) return;
  const int row = (int)(t / (unsigned)n);
  const int col = (int)(t - (size_t)row * (unsigned)n);
  const int baseRow = chosen[row];
  int srcRow = baseRow;
  bool filler = false;
  if (slotSrc) {
    const int c = chainOf[col];
    srcRow = slotSrc[row * chains + c];
    filler = (srcRow != baseRow);
  }
  const int32_t v = pool[(size_t)srcRow * (unsigned)n + (unsigned)col];
  codes[t] = (int8_t)(v & 0xff);
  deletion[t] = (float)((v >> 8) & 0xff);
  mask[t] = (float)((v >> 16) & 1);
  if (paired) paired[t] = filler ? 0 : ((v >> 17) & 1);
}

// ---------------------------------------------------------------- (fable #894 step 2) the rows a pass's draw changed
// against the pass whose block-0 outer product was kept (opm0, below): compared as ROW IDS - two sorted id lists, the
// ids only one of them holds - never as row contents. Row 0 is the query: where the model marks the query row and the
// input carries no per-cell pairing, the mark belongs to id 0 alone (a pass that leaves row 0 out has an ordinary first
// row, unmarked: msaEmbedK's queryDrawn), so the changed rows carry it by id
__global__ void opm0QueryCellK(const int* ids, int* paired, int D, int n, int pq) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)D * n) paired[t] = ids[t / (unsigned)n] == 0 ? pq : 0;
}
namespace opm0r {
constexpr int DMAX = 64;          // (the most changed rows the buffers are ever sized for; the rule is opm0::eligible's)
// pinned, 16 slots: a copy reads its slot when the stream gets there, so a slot is not written again before the copies
// issued from it have run - the index starts at 0 with every fold (pass 0: the fold before has finished), and a fold
// of more than 16 such passes waits for the stream once every 16 (ChatGPT's review; no wait in a fold of 10 recycles)
inline int* stage(Trunk& t) {
  struct Pin { int* idx = nullptr; };
  static LF_TLS Pin pin{};
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { if (pin.idx) CK(cudaFreeHost(pin.idx)); pin = Pin{}; }); hooked = true; }
  if (!pin.idx) CK(cudaMallocHost(&pin.idx, (size_t)16 * 2 * DMAX * sizeof(int)));
  if (t.opm0Ring >= 16) { CK(cudaStreamSynchronize(STREAM)); t.opm0Ring = 0; }
  return pin.idx + (size_t)(t.opm0Ring++) * 2 * DMAX;
}
inline void rows(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc, const int32_t* poolDev) {
  t.opm0Gpu = true; t.opm0Cur = chosen;
  if (!t.opm0Have || t.opm0Dcap <= 0 || t.opm0Rel != SCRATCH_RELEASES) return;
  const int D = t.opm0Dcap;
  int* h = stage(t);
  int at = 0; bool over = false;
  auto put = [&](int id, int sign) { if (at < D) { h[at] = id; h[D + at] = sign; ++at; } else over = true; };
  const std::vector<int>& kept = t.opm0Rows;
  size_t a = 0, b = 0;
  while (a < chosen.size() || b < kept.size()) {
    if (b == kept.size() || (a < chosen.size() && chosen[a] < kept[b])) put(chosen[a++], 1);
    else if (a == chosen.size() || kept[b] < chosen[a]) put(kept[b++], -1);
    else { ++a; ++b; }
  }
  bool own = true;                // (a slot draw: every chain's cells from the drawn row itself, as the fold was admitted)
  if (slotSrc) for (size_t k = 0; k < chosen.size() && own; ++k)
    for (int c = 0; c < t.slotChains; ++c) if ((*slotSrc)[k * t.slotChains + c] != chosen[k]) { own = false; break; }
  if (over || !own) {             // (the admission rules both out for every pass: loud, never a wrong sum)
    fprintf(stderr, "#894: pass %d's MSA draw is outside what the kept outer product was admitted for (%s)\n", t.pass,
            over ? "more rows changed than 2 (P - S)" : "a chain's cells filled from another row");
    lfExit(1);
  }
  t.opm0Changed += at;
  while (at < D) { h[at] = 0; h[D + at] = 0; ++at; }
  CK(cudaMemcpyAsync(t.opm0ResIdx, h, (size_t)2 * D * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  unpackMsaPoolK<<<blocks((size_t)D * t.n), 256, 0, STREAM>>>(poolDev, t.opm0ResIdx, nullptr, nullptr, D, t.n, 0, t.opm0ResCodes,
                                                              t.opm0ResDel, t.opm0ResMask, t.opm0ResPaired, t.opm0ResIdx + 2 * D);
  if (!t.msaPairedRows)
    opm0QueryCellK<<<blocks((size_t)D * t.n), 256, 0, STREAM>>>(t.opm0ResIdx, t.opm0ResPaired, D, t.n, t.opm0ResPq);
}
}  // namespace opm0r

namespace msaLate {
inline int targetS() { static const int v = getenv("AF3_MSA_LATE_S") ? std::max(0, atoi(getenv("AF3_MSA_LATE_S"))) : 0; return v; }
inline int passStart() { static const int v = getenv("AF3_MSA_LATE_PASS") ? std::max(0, atoi(getenv("AF3_MSA_LATE_PASS"))) : 2; return v; }
inline int keepPrefix() { static const int v = getenv("AF3_MSA_LATE_KEEP") ? std::max(1, atoi(getenv("AF3_MSA_LATE_KEEP"))) : 64; return v; }
inline bool ht() { static const bool v = !(getenv("AF3_MSA_LATE_HT") && !atoi(getenv("AF3_MSA_LATE_HT"))); return v; }
inline bool identity() { static const bool v = getenv("AF3_MSA_LATE_IDENTITY") && atoi(getenv("AF3_MSA_LATE_IDENTITY")) != 0; return v; }
inline bool k0Exact() { static const bool v = !(getenv("AF3_MSA_LATE_K0_EXACT") && !atoi(getenv("AF3_MSA_LATE_K0_EXACT"))); return v; }
inline bool enabled() { return targetS() > 0 || identity(); }
inline bool usable(const Trunk& t, bool normalRetry = true) {
  if (!enabled() || t.native || t.mcOn || sharded(t) || M.flag("trunk.dialect.chaiMsaFeatures")
      || M.flag("trunk.dialect.groupedOuterProduct") || M.flag("trunk.dialect.msaUpdateBeforeOuterProduct")
      || M.flag("trunk.dialect.msaFree")) return false;
  if (!identity() && (!lfmath::allowApprox2() || !normalRetry || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) return false;
  return true;
}
inline int computeKeep(const Trunk& t) {
  const int paired = M.has("batch.pairedRows") ? (int)M.meta("batch.pairedRows") : 0;
  int keep = std::max(keepPrefix(), std::max(1, paired));
  if ((t.n & 3) != 0) keep = (keep + 3) & ~3;
  return keep;
}
inline bool wantPass(const Trunk& t, int pass, bool normalRetry = true) {
  if (!usable(t, normalRetry) || pass < passStart()) return false;
  if (identity()) return t.Sfull > 0;
  const int Slate = targetS();
  if (t.Sfull <= Slate) return false;
  // Fall back to full S if protected rows (query + pairedRows + prefix) leave no room to estimate the nonempty tail.
  const int keep = computeKeep(t);
  return keep < Slate;
}
inline void configure(Trunk& t, int pass, bool normalRetry = true) {
  t.msaLateNormal = normalRetry;
  t.msaLateActive = wantPass(t, pass, normalRetry);
  if (!t.msaLateActive) {
    t.msaLateS = t.Sfull; t.msaLateKeep = t.Sfull; t.msaLateSqrtQ = 1.f;
    return;
  }
  const int Sfull = t.Sfull;
  const int Slate = identity() ? Sfull : targetS();
  const int keep = identity() ? std::min(Sfull, computeKeep(t)) : computeKeep(t);
  t.msaLateS = Slate;
  t.msaLateKeep = keep;
  if (ht() && Slate < Sfull && keep < Slate) {
    const double q = (double)(Sfull - keep) / (double)(Slate - keep);
    t.msaLateSqrtQ = (float)std::sqrt(q);
  } else {
    t.msaLateSqrtQ = 1.f;
  }
}
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
inline uint64_t drawUniform(uint64_t seed, int pass, uint64_t N) {
  if (N <= 1) return 0;
  uint64_t state = seed ^ ((uint64_t)(pass + 1) * 0x9e3779b97f4a7c15ull) ^ 0x517cc1b727220a95ull;
  const uint64_t limit = UINT64_MAX - (UINT64_MAX % N);
  for (;;) {
    state += 0x9e3779b97f4a7c15ull;
    const uint64_t r = splitmix64(state);
    if (r < limit) return r % N;
  }
}
// Exact equal-inclusion systematic sampling over the tail [keep .. Sfull-1]:
// For uniform u in [0, N), idx(j) = keep + floor((j * N + u) / M) gives every tail row
// exact inclusion probability pi = M / N (and zero duplicates, strictly increasing).
inline std::vector<int> permuteIndices(int Sfull, int Slate, int keep, uint64_t seed, int pass) {
  std::vector<int> perm;
  perm.reserve(Sfull);
  for (int i = 0; i < keep; ++i) perm.push_back(i);
  const int Msub = Slate - keep;
  const int Nrem = Sfull - keep;
  if (Msub > 0 && Msub < Nrem) {
    std::vector<uint8_t> picked(Sfull, 0);
    const uint64_t u = drawUniform(seed, pass, (uint64_t)Nrem);
    for (int j = 0; j < Msub; ++j) {
      const int idx = keep + (int)(((uint64_t)j * (uint64_t)Nrem + u) / (uint64_t)Msub);
      perm.push_back(idx);
      picked[idx] = 1;
    }
    for (int i = keep; i < Sfull; ++i) if (!picked[i]) perm.push_back(i);
  } else {
    for (int i = keep; i < Sfull; ++i) perm.push_back(i);
  }
  return perm;
}
}  // namespace msaLate

// the trunk's S rows from these pool rows, through the pinned staging (refilled only once the last copies have run)
// (slotSrc: msaSlotSources' per-chain rows, the slot draw)
inline void fillMsaRows(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc) {
  t.opm0Gpu = false;     // (fable #894 step 2: set by the device unpack below, which alone carries the changed rows)
  lf::MsaPoolView pool;
  if (M.has("batch.msaPacked")) pool.packed = M.i("batch.msaPacked");
  else { pool.codes = M.i("batch.msa"); pool.deletion = M.f("batch.deletionMatrix"); pool.mask = M.f("batch.msaMask"); }
  const size_t n = (size_t)t.n;
  t.S = (int)chosen.size();          // (protenix's count changes pass to pass; every other draw is S rows)
  t.Sfull = t.S;
  std::vector<int> chosenPerm;
  std::vector<int> slotSrcPerm;
  const std::vector<int>* useChosen = &chosen;
  const std::vector<int>* useSlotSrc = slotSrc;
  if (t.msaLateActive && (t.msaLateS < t.Sfull || msaLate::identity())) {
    const std::vector<int> perm = msaLate::permuteIndices(t.Sfull, t.msaLateS, t.msaLateKeep, t.drawSeed, t.pass);
    chosenPerm.resize(t.Sfull);
    for (int k = 0; k < t.Sfull; ++k) chosenPerm[k] = chosen[perm[k]];
    useChosen = &chosenPerm;
    if (slotSrc) {
      slotSrcPerm.resize(slotSrc->size());
      const int ch = t.slotChains;
      for (int k = 0; k < t.Sfull; ++k)
        for (int c = 0; c < ch; ++c) slotSrcPerm[(size_t)k * ch + c] = (*slotSrc)[(size_t)perm[k] * ch + c];
      useSlotSrc = &slotSrcPerm;
    }
  }
  static const bool gpuMsaOn = !(getenv("AF3_GPU_MSA") && !atoi(getenv("AF3_GPU_MSA")));
  const size_t poolBytes = (size_t)t.P * n * sizeof(int32_t);
  if (gpuMsaOn && pool.packed && poolBytes <= (256ull << 20) && t.hostDrawIdx) {
    const size_t nChosen = (size_t)t.S;
    const size_t nSlot = useSlotSrc ? useSlotSrc->size() : 0;
    const size_t needIdx = nChosen + nSlot;
    if (needIdx <= t.hostDrawIdxStride) {
      // (opus: the input's own device copy of the pool where the batch segment holds one - every input tensor goes up with
      // its segment, so a fold's copy of it was the same bytes a second time, 17 MB from pageable memory inside the fold.
      // Looked up afresh each pass, never kept across inputs; t.dMsaPool only for a copy of our own. AF3_POOL_VIEW=0: the copy)
      static const bool poolViewOn = !(getenv("AF3_POOL_VIEW") && !atoi(getenv("AF3_POOL_VIEW")));
      const int32_t* poolDev = nullptr;
      if (poolViewOn && !t.dMsaPool) {
        const Entry& e = M.at("batch.msaPacked");
        if ((e.kind == 't' || e.kind == 'i') && e.devOffset != Model::DROPPED && M.segs[e.seg].device && e.length >= (size_t)t.P * n)
          poolDev = reinterpret_cast<const int32_t*>(M.dev("batch.msaPacked"));
      }
      if (!poolDev) {
        if (!t.dMsaPool) {
          t.dMsaPool = poolAllocT<int32_t>((size_t)t.P * n);
          CK(cudaMemcpyAsync(t.dMsaPool, pool.packed, poolBytes, cudaMemcpyHostToDevice, STREAM));
        }
        poolDev = t.dMsaPool;
      }
      if (useSlotSrc && !t.dSlotChain) {
        t.dSlotChain = poolAllocT<int>(n);
        CK(cudaMemcpyAsync(t.dSlotChain, t.slotChain.data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      }
      if (t.dDrawIdxCap < needIdx) {
        if (t.dDrawIdx) { CK(cudaFreeAsync(t.dDrawIdx, STREAM)); ++MEM_GEN; }
        t.dDrawIdx = poolAllocT<int>(needIdx);
        t.dDrawIdxCap = needIdx;
      }
      // (a slot is written again after sixteen draws, and the host may be that far ahead of the card on a fold of more than sixteen
      // passes: before the first slot of a half is refilled, that half's last copy must have run. Found by ChatGPT in #894's own ring)
      const int slot = t.drawRing++ & 15, half = slot >> 3;
      if (!(slot & 7)) CK(cudaEventSynchronize(t.drawHalf[half]));
      int* hSlot = t.hostDrawIdx + (size_t)slot * t.hostDrawIdxStride;
      memcpy(hSlot, useChosen->data(), nChosen * sizeof(int));
      if (nSlot) memcpy(hSlot + nChosen, useSlotSrc->data(), nSlot * sizeof(int));
      CK(cudaMemcpyAsync(t.dDrawIdx, hSlot, needIdx * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      if ((slot & 7) == 7) {
        CK(cudaEventRecord(t.drawHalf[half], STREAM));
      }
      unpackMsaPoolK<<<blocks((size_t)t.S * n), 256, 0, STREAM>>>(
          poolDev, t.dDrawIdx, nSlot ? (t.dDrawIdx + nChosen) : nullptr, t.dSlotChain,
          t.S, t.n, t.slotChains, t.msaRows, t.deletion, t.msaMask, t.msaPairedRows, t.queryDrawn);
      opm0r::rows(t, chosen, slotSrc, poolDev);     // (fable #894 step 2: original sorted chosen)
      return;
    }
  }
  CK(cudaEventSynchronize(t.drawDone));
  if (useSlotSrc) {
    std::vector<int> tc(n); std::vector<float> td(n), tm(n);
    for (int k = 0; k < t.S; ++k)
      lf::unpackSlotRow(pool, (*useChosen)[k], useSlotSrc->data() + (size_t)k * t.slotChains, t.slotChain, t.slotChains, n,
                        t.hostRows + k * n, t.hostDeletion + k * n, t.hostMask + k * n, tc.data(), td.data(), tm.data(),
                        t.hostPaired ? t.hostPaired + k * n : nullptr);
  } else {
    for (int k = 0; k < t.S; ++k)
      lf::unpackMsaRow(pool, (size_t)(*useChosen)[k], n, t.hostRows + k * n, t.hostDeletion + k * n, t.hostMask + k * n,
                       t.hostPaired ? t.hostPaired + k * n : nullptr);
  }
  *t.hostQuery = (*useChosen)[0] == 0;
  const size_t bytes = (size_t)t.S * n * 4;
  CK(cudaMemcpyAsync(t.msaRows, t.hostRows, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.deletion, t.hostDeletion, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.msaMask, t.hostMask, bytes, cudaMemcpyHostToDevice, STREAM));
  if (t.msaPairedRows) CK(cudaMemcpyAsync(t.msaPairedRows, t.hostPaired, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.queryDrawn, t.hostQuery, 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaEventRecord(t.drawDone, STREAM));
}

// The rows pass `t.pass` reads (msa_draw.h), into the trunk's MSA buffers. Called by the fold before each pass and
// OUTSIDE a graph capture - a recycle pass replays as one captured graph, and a captured copy would replay one pass's
// rows for ever.
inline void drawMsa(Trunk& t) {
  if (!t.drawn) {
    if (msaLate::usable(t, t.msaLateNormal) && (t.msaLateActive || t.pass == 0)) {
      std::vector<int> first(t.Sfull);
      for (int k = 0; k < t.Sfull; ++k) first[k] = k;
      fillMsaRows(t, first);
    }
    return;
  }
  const int drawS = t.Sfull > 0 ? t.Sfull : t.S;
  if (t.slot) {
    const std::vector<int> chosen = lf::msaDrawRows(t.slotShuffle ? "pass" : "prefix", t.drawSeed, t.pass, t.P, drawS);
    const std::vector<int> src = lf::msaSlotSources(chosen, t.slotOcc, t.P, t.slotChains, t.drawSeed, t.pass, t.slotShuffle);
    fillMsaRows(t, chosen, &src);
    return;
  }
  fillMsaRows(t, t.native ? lf::msaNativeRows(t.drawSeed, t.pass, t.P, t.Smax)
                          : lf::msaDrawRows(t.drawMode, t.drawSeed, t.pass, t.P, drawS));
}

// protenix's MC dropout (shared/af3/msa-draw.js mcDropoutKeep): element (pair row, channel) of a block of `rows`
// projected rows from pair row `row0` kept where its hash reaches the threshold, scaled by 1 / (1 - rate)
__device__ __forceinline__ uint32_t lfMix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__global__ void mcDropoutK(float* x, size_t rows, int C, size_t row0, uint32_t key, uint32_t threshold, float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const uint32_t row = (uint32_t)(row0 + t / C), c = (uint32_t)(t % C);
  x[t] = lfMix32(lfMix32(key ^ row) + c) >= threshold ? x[t] * scale : 0.f;
}
inline void mcDropout(const Trunk& t, float* x, size_t rows, int C, size_t row0) {
  if (!t.mcOn) return;
  mcDropoutK<<<blocks(rows * C), 256, 0, STREAM>>>(x, rows, C, row0, lf::mcDropoutKey(t.drawSeed, t.pass), t.mcThreshold, t.mcScale);
}

inline void freeTrunk(Trunk& t) {
  if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); ++MEM_GEN; }
  if (t.drawDone) {     // (the trunk's own MSA rows; pinned staging + event are cached across folds)
    CK(cudaEventSynchronize(t.drawDone));
    for (void* p : {(void*)t.msaRows, (void*)t.deletion, (void*)t.msaMask, (void*)t.queryDrawn}) { CK(cudaFreeAsync(p, STREAM)); ++MEM_GEN; }
    if (t.msaPairedRows) { CK(cudaFreeAsync(t.msaPairedRows, STREAM)); t.msaPairedRows = nullptr; ++MEM_GEN; }
    for (void* p : {(void*)t.dMsaPool, (void*)t.dSlotChain, (void*)t.dDrawIdx})
      if (p) { CK(cudaFreeAsync(p, STREAM)); ++MEM_GEN; }
    t.drawDone = nullptr; t.hostRows = nullptr; t.hostDeletion = nullptr; t.hostMask = nullptr; t.hostQuery = nullptr; t.hostPaired = nullptr;
  }
  for (void* p : {(void*)t.pair, (void*)t.single, (void*)t.msa, (void*)t.targetFeat, (void*)t.pairMask,
                  (void*)t.prevSingle})
    if (p) { CK(cudaFree(p)); ++MEM_GEN; }
  t = Trunk{};
}

template <class T> void templateEmbedding(Trunk& t, float* pairOut);     // adds its output into pairOut
__global__ void onehotK(const int* idx, float* out, int n, int classes) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * classes) return;
  int c = (int)(t % classes); int v = idx[t / classes];
  out[t] = v == c ? 1.f : 0.f;
}
template <class PT = float>
__global__ void bondEmbedK(float* pair, const float* bonds, const float* w, size_t pairs, int C, size_t t0 = 0) {
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    float b = bonds[t4 / c4];
    float4 w4 = *(const float4*)(w + ((t4 % c4) << 2)), p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + b * w4.x, p.y + b * w4.y, p.z + b * w4.z, p.w + b * w4.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * C) pairSt<PT>(pair, t, pairLd<PT>(pair, t) + bonds[t / C] * w[t % C]);
}

// boltz2's two extra z-init terms: token_bonds_type_embed[bond order] (row 0 on an unbonded pair,
// trained non-zero) plus the contact conditioning's unspecified-restraint constant
// Boltz-2's bond-type embedding index from this port's bond code (1 single, 2 double, 3 triple, 4 aromatic, 5 covalent;
// 0 none): genuine Boltz-2 feeds bond_type_ids + 1 (boltz/data/tokenize/boltz2.py: "bond['type'] + 1" over const.py's
// OTHER, SINGLE, DOUBLE, TRIPLE, AROMATIC, COVALENT), so a single bond is 2 and an aromatic one 5. The code went in as
// it is until 2026-12-03 - a single bond read as OTHER and an aromatic ring as TRIPLE: 9yv2's A1CZA placed in 4 of 25
// samples against genuine Boltz-2's 23, its bonds stretched to 1.85 A
__host__ __device__ inline int boltzBondType(int code) { return code > 0 && code < 6 ? code + 1 : 0; }
template <class PT = float>
__global__ void bondTypeEmbedK(float* pair, const float* orders, const float* table, const float* unspecified,
                               size_t pairs, int C, size_t t0 = 0) {
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    int o = orders ? boltzBondType((int)orders[t4 / c4]) : 0;
    if (o < 0 || o >= 7) o = 0;
    int c = (int)(t4 % c4) << 2;
    float4 tb = *(const float4*)(table + o * C + c), un = *(const float4*)(unspecified + c), p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + tb.x + un.x, p.y + tb.y + un.y, p.z + tb.z + un.z, p.w + tb.w + un.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * C) return;
  int o = orders ? boltzBondType((int)orders[t / C]) : 0;
  if (o < 0 || o >= 7) o = 0;
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + table[o * C + t % C] + unspecified[t % C]);
}
inline void bondTypeEmbed(float* pair, size_t pairs, int C, const std::string& pre, bool p16 = false, size_t first = 0) {
  // (first: the first pair this launch covers - a sharded pair's held rows - with `pairs` the end)
  if (!hasW(pre + "tokenBondsTypeEmbed")) return;
  size_t elems = (pairs - first) * C;
  WITH_PT(p16, bondTypeEmbedK<PT><<<blocks((C & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(pair, M.has("batch.bondOrderMatrix") ? Fdev("batch.bondOrderMatrix") : nullptr,
    W(pre + "tokenBondsTypeEmbed"), W(pre + "contactEncodingUnspecified"), pairs, C, first * C));
  // ...and a job's pocket and contact constraints: each pair's term less the unspecified constant just added
  ConstraintTable ct = boltz2ConstraintTable(pre, C);
  WITH_PT(p16, addConstraintTable<PT>(pair, ct, first, pairs, C));
}
// helico's contact map into z_init: pair[i][j] += contact_conditioning[state[i][j]], state 0 unknown, 1 no contact,
// 2 contact (Helico's model/helico.py: `z_init + self.linear_contact(one_hot(contact_state, 3))`, a bias-free 3 -> C_z
// linear, so a row lookup). With no map nothing is added, as Helico's fold(contacts=None) adds nothing - not row 0
// everywhere. The batch's own device copy is the index: no table cached across jobs (a resident server's next job)
inline void helicoContacts(float* pair, size_t pairs, int C, const std::string& pre, bool p16, size_t first) {
  const bool table = hasW(pre + "helicoContact");
  if (table && !M.flag("trunk.dialect.msaFree")) {
    fprintf(stderr, "these weights are Helico's (contact_conditioning) and the input was featurised for another model: "
                    "fold them as --model=helico\n");
    lfExit(1);
  }
  if (!M.has("batch.contactState")) return;
  if (!table || lenW(pre + "helicoContact") != (size_t)3 * C) {
    fprintf(stderr, "the input carries a contact map and these weights have no 3 x %d contact table (Helico's)\n", C); lfExit(1);
  }
  ConstraintTable ct{Fdev("batch.contactState"), W(pre + "helicoContact"), 3};
  WITH_PT(p16, addConstraintTable<PT>(pair, ct, first, pairs, C));
}
// ---------------------------------------------------------------- the trunk's pair in bf16 (t.p16)
// Outside the pair-track updates (which read PAIR16) the trunk's own reads and writes of its pair go through
// these, given the flag: a LayerNorm of pair rows, and a GEMM's output added into them (cuBLAS takes no bf16
// output from f16 or f32 inputs, so in bf16 the product goes to a chunk and one pass adds it)
// (row offsets are given apart from the pointer: a bf16 pair's rows are C halves, not C floats)
template <class TO>
inline void layerNormPairRows(const float* pair, bool p16, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                              const std::string& offset) {
  WITH_PT(p16, layerNorm2<PT, TO>(reinterpret_cast<const PT*>(pair) + r0 * C, out, rows, C, scale, offset));
}
template <class PT, class TX>
__global__ void pairAddK(float* pair, const TX* x, size_t n, const float* bias = nullptr, int C = 0) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (!bias || (C & 3) == 0)) {
    if (i >= (n >> 2)) return;
    float4 p = pairLd4<PT>(pair, i << 2), v = pairLd4<TX>(reinterpret_cast<const float*>(x), i << 2);
    if (bias) {
      int c4 = C >> 2;
      float4 b = __ldg(reinterpret_cast<const float4*>(bias) + (i % c4));
      v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
    }
    pairSt4<PT>(pair, i << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  if (i < n) pairSt<PT>(pair, i, pairLd<PT>(pair, i) + (bias ? toF(x[i]) + bias[i % C] : toF(x[i])));
}
// pair rows [r0, r0 + rows) += X W (X [rows, in] of T), chunked through a scratch product in bf16
template <class T>
inline void linearIntoPair(const T* X, float* pair, bool p16, size_t r0, size_t rows, int in, int C, const std::string& w) {
  if (!p16) { linear<T, float>(X, pair + r0 * C, rows, in, C, w, false, 1.f); return; }
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  float* tmp = scratch<float>("p16.tmp", per * C);
  zs::T* base = reinterpret_cast<zs::T*>(pair) + r0 * C;
  for (size_t a = 0; a < rows; a += per) {
    size_t r = std::min(per, rows - a), elems = r * C;
    linear<T, float>(X + a * in, tmp, r, in, C, w);
    WITH_P16(pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(reinterpret_cast<float*>(base + a * C), tmp, elems));
  }
}
// pair rows as f32, into a chunk (a reader with no bf16 form: the distogram)
template <class PT>
__global__ void pairRowsF32K(const PT* pair, float* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) reinterpret_cast<float4*>(out)[i] = pairLd4<PT>(reinterpret_cast<const float*>(pair), i << 2);
    return;
  }
  if (i < n) out[i] = toF(pair[i]);
}

// (claude #572) the recycled pair's embedding in one kernel (passes 1+, recycleFromPair, a bf16 pair, C = 128, half LN, AF3's
// relative encoding): pair[r] = bf16(bf16(bf16(left[i] + right[j]) + LN(pair[r]) W) + rel(i, j)) - outerSumK, the LayerNorm,
// the projection + pairAddK and relativeEncodingK in their order and their roundings, with one read and one write of the
// pair instead of seven. The projection's f32 sum runs on mma.sync (f16 x f16 -> f32, cuBLAS's operands; its order of
// summation differs). AF3_EMB572=0: the old kernels.
namespace emb572 {
// (v2: the CTA's smem is one image made once a weight - W^T in f16 at padded rows, the 139 x C table and the LN's scale /
// offset - copied by uint4; a warp takes 32 rows as two m16 blocks sharing each B fragment, the 128 outputs in two halves)
constexpr int C = 128, WARPS = 12, ROWS = 32, LDA = C + 8, NPOS = 139;
constexpr size_t IMG = (size_t)C * LDA * 2 + (size_t)NPOS * C * 4 + 2 * (size_t)C * 4;
constexpr size_t SMEM = IMG + (size_t)WARPS * ROWS * LDA * 2;
__device__ __forceinline__ float bfr(float v) { return zs::toF(zs::fromF(v)); }
__global__ void makeImageK(const __half* __restrict__ Wp, const float* __restrict__ Wpos, const float* __restrict__ lnS,
                           const float* __restrict__ lnO, uint8_t* img) {
  __half* wt = reinterpret_cast<__half*>(img);
  float* pos = reinterpret_cast<float*>(img + (size_t)C * LDA * 2);
  float* so = pos + NPOS * C;
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < C * LDA) { const int o = e / LDA, k = e % LDA; wt[e] = k < C ? Wp[k * C + o] : __float2half(0.f); }
  if (e < NPOS * C) pos[e] = Wpos[e];
  if (e < C) { so[e] = lnS[e]; so[C + e] = lnO[e]; }
}
__global__ void __launch_bounds__(WARPS * 32, 1)
recycleEmbedK(zs::T* pair, const float* __restrict__ left, const float* __restrict__ right, const uint8_t* __restrict__ img,
              const int* __restrict__ residueIndex, const int* __restrict__ tokenIndex, const int* __restrict__ asymId,
              const int* __restrict__ entityId, const int* __restrict__ symId, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  for (int e = threadIdx.x; e < (int)(IMG / 16); e += blockDim.x) reinterpret_cast<uint4*>(smem)[e] = reinterpret_cast<const uint4*>(img)[e];
  const __half* sWt = reinterpret_cast<const __half*>(smem);
  const float* sPos = reinterpret_cast<const float*>(smem + (size_t)C * LDA * 2);
  const float* sS = sPos + NPOS * C;
  const float* sO = sS + C;
  __half* sA = reinterpret_cast<__half*>(smem + IMG);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  __half* a = sA + warp * ROWS * LDA;
  uint32_t* a32 = reinterpret_cast<uint32_t*>(a);
  const size_t rows = (size_t)n * n, tiles = (rows + ROWS - 1) / ROWS;
  constexpr int MAXI = 32, MAXC = 2, PB = 2 * MAXI + 2;
  const float4 sc = *reinterpret_cast<const float4*>(sS + 4 * lane), of = *reinterpret_cast<const float4*>(sO + 4 * lane);
  for (size_t tile = (size_t)blockIdx.x * WARPS + warp; tile < tiles; tile += (size_t)gridDim.x * WARPS) {
    const size_t r0 = tile * ROWS;
#pragma unroll
    for (int q = 0; q < ROWS / 16; ++q) {
      uint2 raw[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t R = r0 + 16 * q + r;
        raw[r] = R < rows ? *reinterpret_cast<const uint2*>(pair + R * C + 4 * lane) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const float2 x01 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw[r].x));
        const float2 x23 = zs::up2(*reinterpret_cast<const zs::T2*>(&raw[r].y));
        float s = (x01.x + x01.y) + (x23.x + x23.y);
        float ss = (x01.x * x01.x + x01.y * x01.y) + (x23.x * x23.x + x23.y * x23.y);
#pragma unroll
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        const __half2 y01 = __floats2half2_rn((x01.x - mean) * inv * sc.x + of.x, (x01.y - mean) * inv * sc.y + of.y);
        const __half2 y23 = __floats2half2_rn((x23.x - mean) * inv * sc.z + of.z, (x23.y - mean) * inv * sc.w + of.w);
        uint2 yv; yv.x = *reinterpret_cast<const uint32_t*>(&y01); yv.y = *reinterpret_cast<const uint32_t*>(&y23);
        *reinterpret_cast<uint2*>(a + (16 * q + r) * LDA + 4 * lane) = yv;
      }
    }
    __syncwarp();
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
      float acc[2][8][4];
#pragma unroll
      for (int mb = 0; mb < 2; ++mb)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { acc[mb][nt][0] = acc[mb][nt][1] = acc[mb][nt][2] = acc[mb][nt][3] = 0.f; }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t af[2][4];
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
          const int rb = 16 * mb;
          af[mb][0] = a32[((rb + g) * LDA + 16 * kk + 2 * t) >> 1];
          af[mb][1] = a32[((rb + g + 8) * LDA + 16 * kk + 2 * t) >> 1];
          af[mb][2] = a32[((rb + g) * LDA + 16 * kk + 2 * t + 8) >> 1];
          af[mb][3] = a32[((rb + g + 8) * LDA + 16 * kk + 2 * t + 8) >> 1];
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint32_t* bw = reinterpret_cast<const uint32_t*>(sWt + (64 * nh + 8 * nt + g) * LDA + 16 * kk + 2 * t);
          const uint32_t b0 = bw[0], b1 = bw[4];
#pragma unroll
          for (int mb = 0; mb < 2; ++mb)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                         : "+f"(acc[mb][nt][0]), "+f"(acc[mb][nt][1]), "+f"(acc[mb][nt][2]), "+f"(acc[mb][nt][3])
                         : "r"(af[mb][0]), "r"(af[mb][1]), "r"(af[mb][2]), "r"(af[mb][3]), "r"(b0), "r"(b1));
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int mb = q >> 1, h = q & 1;
        const size_t R = r0 + 16 * mb + g + 8 * h;
        if (R >= rows) continue;
        const int i = (int)(R / n), j = (int)(R % n);
        auto clampI = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
        const bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
        const int offset = clampI(residueIndex[i] - residueIndex[j] + MAXI, 2 * MAXI);
        const int c0 = sameChain ? offset : 2 * MAXI + 1;
        const bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
        const int tokenOffset = clampI(tokenIndex[i] - tokenIndex[j] + MAXI, 2 * MAXI);
        const int c1 = PB + (sameResidue ? tokenOffset : 2 * MAXI + 1);
        const int relChain = clampI(symId[i] - symId[j] + MAXC, 2 * MAXC);
        const int c3 = PB * 2 + 1 + (sameEntity ? relChain : 2 * MAXC + 1);
        const float* lr = left + (size_t)i * C;
        const float* rr = right + (size_t)j * C;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int o = 64 * nh + 8 * nt + 2 * t;
          const float2 l = __ldg(reinterpret_cast<const float2*>(lr + o)), r = __ldg(reinterpret_cast<const float2*>(rr + o));
          const float2 w0 = *reinterpret_cast<const float2*>(sPos + c0 * C + o), w1 = *reinterpret_cast<const float2*>(sPos + c1 * C + o);
          const float2 w3 = *reinterpret_cast<const float2*>(sPos + c3 * C + o);
          float vx = w0.x + w1.x + w3.x, vy = w0.y + w1.y + w3.y;
          if (sameEntity) { const float2 we = *reinterpret_cast<const float2*>(sPos + (PB * 2) * C + o); vx += we.x; vy += we.y; }
          const float px = bfr(bfr(l.x + r.x) + acc[mb][nt][2 * h]), py = bfr(bfr(l.y + r.y) + acc[mb][nt][2 * h + 1]);
          *reinterpret_cast<zs::T2*>(pair + R * C + o) = zs::pk2(px + vx, py + vy);
        }
      }
    }
    __syncwarp();
  }
#endif
}
}   // namespace emb572

namespace opm0 {
inline bool usable(const Trunk& t);
template <class T> inline uint32_t sig(const Trunk& t);
}

// The embedder up to and including the template term. `onSeam` sees the pair after each.
template <class T>
void embed(Trunk& t, const std::function<void(const char*, const float*, size_t)>& onSeam) {
  int n = t.n, C = t.C; size_t pairs = (size_t)n * n;
  const std::string E = "trunk.embedder.";
  float* lr = scratch<float>("emb.lr", 2 * (size_t)n * C);
  float* left = lr;
  float* right = lr + (size_t)n * C;
  // the pair from target_feat (AF3), or from s_init = target_feat's single projection (OpenDDE)
  const float* pairSource = t.targetFeat; int sourceWidth = t.F;
  if (M.flag("trunk.dialect.pairInitFromSingle")) {
    float* sInit = scratch<float>("emb.sInit", (size_t)n * t.Cs);
    linear<float, float>(t.targetFeat, sInit, n, t.F, t.Cs, E + "singleActivations");
    pairSource = sInit; sourceWidth = t.Cs;
  }
  linear<float, float>(pairSource, left, n, sourceWidth, C, E + "leftSingle");
  linear<float, float>(pairSource, right, n, sourceWidth, C, E + "rightSingle");
  const bool chai = M.flag("trunk.dialect.recycleFromInit");
  const size_t hp = heldPairs(t), hf = heldFirst(t);      // (the whole pair, or a sharded pair's held rows)
  float* base = pairBase(t);
  if (sharded(t) && (chai || !t.inPlaceRecycle)) { fprintf(stderr, "a sharded pair recycles in place, and not chai-1\n"); lfExit(1); }
  auto chaiRelEnc = [&]() {
    WITH_PT(t.p16, chaiRelativeEncodingK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(Idev("batch.features.residueIndex"),
      Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), Idev("batch.features.entityId"),
      Idev("batch.features.symId"), W(E + "positionActivations"), W(E + "positionActivationsBias"),
      hasW(E + "chaiChainEntity") ? W(E + "chaiChainEntity") : nullptr,
      M.has("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") : nullptr : nullptr,
      hasW(E + "chaiBondTrunk") ? W(E + "chaiBondTrunk") : nullptr, t.pair, n, C));
    // ...and a job's pocket and contact constraints, through the trunk half of chai's restraint columns
    ConstraintTable ct = chai1ConstraintTable("chai.trunk", E + "chaiRestraintTrunk", 0, C);
    WITH_PT(t.p16, addConstraintTable<PT>(t.pair, ct, 0, pairs, C));
  };
  bool relDone572 = false;     // (claude #572: the relative encoding already in the fused recycle embedding)
  if (chai && t.pass == 0) {
    // chai's first pass recycles z_init itself (chai1.py seeds the carry with the initial representation):
    // z = z_init + prev_embedding(LN(z_init)), z_init = left + right + the relative encoding - row by row in place
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    chaiRelEnc();
    onSeam("chai_z_init", t.pair, pairs * C);    // (af3-any-model's tap of the same name: z_init before its recycle)
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    // (sized for the recycle passes, which take the branch below - whole where the card has the room: the trunk graph
    // is captured on the first of them, and a buffer growing inside a capture killed Chai-1 at 988 tokens)
    T* ln = scratch<T>("emb.prevln", (t.inPlaceRecycle || shortPair(pairs, C) ? per : pairs) * C);
    float* prev = scratch<float>("emb.prevproj", per * C);
    // (and linearIntoPair's bf16 staging, which those passes' projection into the pair takes - an empty template stack
    // sized it here by chance until it stopped running when no slot counts)
    if (t.p16 && !t.inPlaceRecycle) scratch<float>("p16.tmp", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0), elems = r * C;
      layerNormPairRows<T>(t.pair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev, r, C, C, E + "prevEmbedding");
      WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
        reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + r0 * C), prev, elems));
    }
  } else if (t.inPlaceRecycle) {
    // in place, a chunk of rows at a time: each row's new value reads only the same row of the last pass's
    // pair, so the projection of the old rows is taken first and the rows are then overwritten with
    // left + right + it
    size_t per = std::max<size_t>(1, std::min(hp, CHUNK / C));
    T* ln = scratch<T>("emb.prevln", per * C);
    float* prev = scratch<float>("emb.prevproj", per * C);
    for (size_t r0 = 0; r0 < hp; r0 += per) {
      size_t r = std::min(per, hp - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev, r, C, C, E + "prevEmbedding");
      mcDropout(t, prev, r, C, hf + r0);       // (protenix: its recycled term dropped - mcOn)
      WITH_PT(t.p16, outerSumRowsK<PT><<<blocks((C & 3) == 0 ? (r * (C >> 2)) : (r * C)), 256, 0, STREAM>>>(left, right, prev, base, hf + r0, r, n, C));
    }
  } else {
  // the recycled pair: LayerNorm then projection, which is NOT zero on the first pass - on a card short
  // of room in row chunks
  bool tight = shortPair(pairs, C);
  size_t per = tight ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
  T* ln = scratch<T>("emb.prevln", per * C);
  static const bool emb572On = !(getenv("AF3_EMB572") && !atoi(getenv("AF3_EMB572")));
  bool emb572Ok = emb572On && t.pass >= 0 && !tight && recycleFromPair(t) && hopperKernels() && fitsSmem(emb572::SMEM) &&
                  t.p16 && std::is_same_v<T, half> && C == emb572::C && !chai && !t.mcOn && !sharded(t) &&
                        lenW(E + "positionActivations") == (size_t)emb572::NPOS * C && lenW(E + "prevEmbedding") == (size_t)C * C;
  uint8_t* im572 = nullptr;
  if (emb572Ok) {
    // (one fixed buffer, made outside a capture - pass 0 runs eager; the image itself is rebuilt from this job's weights
    // right before every fused launch, so nothing is keyed on an address that a later input could reuse)
    static LF_TLS uint8_t* buf572 = nullptr;
    if (!buf572) {
      cudaStreamCaptureStatus cap572 = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap572));
      if (cap572 == cudaStreamCaptureStatusNone) CK(cudaMalloc(&buf572, emb572::IMG));
    }
    im572 = buf572;
    emb572Ok = im572 != nullptr;
  }
  if (t.p16 && !tight) scratch<float>("p16.tmp", std::max<size_t>(1, std::min(per, CHUNK / C)) * C);
  if (t.mcOn) {
    // protenix's MC dropout masks the projected term element by element, so it is projected into its own rows,
    // dropped, then added - not the first pass's broadcast row, nor projected straight into the pair
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    prevRowWhole(t, "the MC-dropout recycle term");
    const size_t rowsPer = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    float* prev = scratch<float>("emb.prevproj", rowsPer * C);
    T* lnc = scratch<T>("emb.prevlnc", rowsPer * C);
    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t r = std::min(rowsPer, pairs - r0), elems = r * C;
      layerNormPairRows<T>(t.prevPair, t.p16, r0, lnc, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(lnc, prev, r, C, C, E + "prevEmbedding");
      mcDropout(t, prev, r, C, r0);
      WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
        reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + r0 * C), prev, elems));
    }
  } else if (t.pass == 0 && !M.has("oracle.trunk.stages.z_before_prev")) {
    float* prev0 = scratch<float>("emb.prev0", C);
    layerNormPairRows<T>(t.prevPair, t.p16, 0, ln, 1, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
    linear<T, float>(ln, prev0, 1, C, C, E + "prevEmbedding");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C, prev0));
  } else if (t.pass > 0 && !tight && recycleFromPair(t) && emb572Ok) {
    static LF_TLS const bool attr572 = [] { CK(cudaFuncSetAttribute(emb572::recycleEmbedK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)emb572::SMEM)); return true; }();
    (void)attr572;
    static LF_TLS const int sms572 = [] { int dev, k; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
    const size_t tiles572 = (pairs + emb572::ROWS - 1) / emb572::ROWS;
    const unsigned grid572 = (unsigned)std::min<size_t>((size_t)sms572, (tiles572 + emb572::WARPS - 1) / emb572::WARPS);
    emb572::makeImageK<<<(unsigned)((emb572::NPOS * C + 255) / 256), 256, 0, STREAM>>>(Wh(E + "prevEmbedding"), W(E + "positionActivations"),
      W(E + "prevEmbeddingNormScale"), W(E + "prevEmbeddingNormOffset"), im572);
    emb572::recycleEmbedK<<<grid572, emb572::WARPS * 32, emb572::SMEM, STREAM>>>(reinterpret_cast<zs::T*>(t.pair), left, right, im572,
      Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
      Idev("batch.features.entityId"), Idev("batch.features.symId"), n);
    relDone572 = true;
  } else if (t.pass > 0 && !tight && recycleFromPair(t)) {
    layerNormPairRows<T>(t.pair, t.p16, 0, ln, pairs, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    onSeam("z_before_prev", t.pair, pairs * C);
    linearIntoPair<T>(ln, t.pair, t.p16, 0, pairs, C, C, E + "prevEmbedding");
  } else {
    prevRowWhole(t, "the copied recycle term");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    onSeam("z_before_prev", t.pair, pairs * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(t.prevPair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linearIntoPair<T>(ln, t.pair, t.p16, r0, r, C, C, E + "prevEmbedding");
    }
    if (tight) releaseScratch({ "p16." });     // (its chunk is not held into the template stack, which binds there)
  }
  }
  onSeam("z_after_prev", t.pair, pairs * C);
  if (chai) { if (t.pass > 0) chaiRelEnc(); }      // (the first pass added it before the recycle term)
  else if (!relDone572) WITH_PT(t.p16, relativeEncodingK<PT><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(
    Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
    Idev("batch.features.entityId"), Idev("batch.features.symId"), W(E + "positionActivations"),
    base, n, C, 32, 2, hf * C, (hf + hp) * C));
  if (M.has("batch.bondMatrix")) {
    // bond_embedding: bias-free, one input column (the token-pair contact); zero for a polymer
    // without links
    if (lenW(E + "bondEmbedding") != (size_t)C) { fprintf(stderr, "bondEmbedding is not 1 x %d\n", C); lfExit(1); }
    WITH_PT(t.p16, bondEmbedK<PT><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(base, Fdev("batch.bondMatrix"), W(E + "bondEmbedding"), hf + hp, C, hf * C));
  }
  bondTypeEmbed(base, hf + hp, C, E, t.p16, hf);
  helicoContacts(base, hf + hp, C, E, t.p16, hf);
  onSeam("z_init_generic", t.pair, pairs * C);
  if (shortPair(pairs, C)) releaseScratch({ "emb.prevln", "emb.prevproj", "p16." });   // (not held into the template stack)
  templateEmbedding<T>(t, t.pair);     // its projection accumulated into the pair (it reads the pair first)
  onSeam("z_after_template", t.pair, pairs * C);
  // msa and single
  auto buildSingle = [&]() {
    linear<float, float>(t.targetFeat, t.single, n, t.F, t.Cs, E + "singleActivations");
    T* sln = scratch<T>("emb.prevsln", (size_t)n * t.Cs);
    // (chai's first pass recycles s_init, which t.single holds at this point)
    layerNorm2<float, T>(chai && t.pass == 0 ? t.single : t.prevSingle, sln, n, t.Cs, E + "prevSingleEmbeddingNormScale",
                         E + "prevSingleEmbeddingNormOffset");
    linear<T, float>(sln, t.single, n, t.Cs, t.Cs, E + "prevSingleEmbedding", false, 1.f);
  };
  if (M.flag("trunk.dialect.chaiMsaFeatures")) {
    buildSingle();
    float* fromSingle = scratch<float>("emb.fromTarget", (size_t)n * t.Cm);
    linear<float, float>(t.single, fromSingle, n, t.Cs, t.Cm, E + "extraMsaTargetFeat");
    size_t rows = (size_t)t.S * n;
    if (lenW(E + "msaActivations") != (size_t)41 * t.Cm) { fprintf(stderr, "chai's msa features are not 41 wide\n"); lfExit(1); }
    int chains = 1;
    { const int* asym = M.i("batch.features.asymId"); for (int k = 0; k < n; ++k) chains = std::max(chains, asym[k] + 1); }
    int* chainHit = scratch<int>("emb.chainHit", (size_t)t.S * chains);
    CK(cudaMemsetAsync(chainHit, 0, (size_t)t.S * chains * sizeof(int), STREAM));
    chaiChainHitK<<<blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.msaMask, Idev("batch.features.asymId"), chainHit, rows, n, chains);
    // (the paired block's row count: a batch without it - a dump's - has none, as af3-any-model's num_paired None)
    int pairedRows = M.has("batch.pairedRows") ? (int)M.meta("batch.pairedRows") : 0;
    chaiMsaEmbedK<<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, Idev("batch.features.asymId"),
      chainHit, chains, pairedRows, M.has("batch.isLigand") ? Idev("batch.isLigand") : nullptr, W(E + "msaActivations"),
      W(E + "msaActivationsBias"), fromSingle, t.msa, rows, n, t.Cm,
      M.has("batch.msaSource") ? Idev("batch.msaSource") : nullptr, M.has("batch.msaPaired") ? Idev("batch.msaPaired") : nullptr);
    ++t.pass;
    return;
  }
  float* fromTarget = scratch<float>("emb.fromTarget", (size_t)n * t.Cm);
  linear<float, float>(t.targetFeat, fromTarget, n, t.F, t.Cm, E + "extraMsaTargetFeat");
  static const bool opm0Check = getenv("AF3_OPM0_CHECK") && atoi(getenv("AF3_OPM0_CHECK"));
  const bool embedLate = t.msaLateActive && (!msaLate::k0Exact() || (
      !opm0Check && t.opm0Have && t.opm0Dcap > 0 && t.opm0Rel == SCRATCH_RELEASES && t.opm0Gpu
      && (!t.drawn || t.opm0Elig > 0) && opm0::usable(t) && t.opm0Sig == opm0::sig<T>(t)));
  const int embedS = embedLate ? t.msaLateS : t.S;
  size_t rows = (size_t)embedS * n;
  int msaWidth = (int)(lenW(E + "msaActivations") / t.Cm);
  if (msaWidth != 34 && msaWidth != 35) { fprintf(stderr, "msa feature width %d\n", msaWidth); lfExit(1); }
  msaEmbedK<<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, W(E + "msaActivations"),
                                                     fromTarget, t.msa, rows, n, t.Cm, msaWidth,
                                                     M.flag("trunk.dialect.msaPairedQueryRow")
                                                       || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1),
                                                     hasW(E + "boltz2DnMsa") ? W(E + "boltz2DnMsa") : nullptr,
                                                     M.has("batch.isDna") ? Idev("batch.isDna") : nullptr, t.queryDrawn,
                                                     t.msaPairedRows);
  // (fable #894 step 2: the rows this pass's draw changed against the kept pass, embedded as a row of the MSA is - the
  // same weights and target projection, the pairing by cell (opm0QueryCellK, or the input's own bits))
  if (t.opm0Have && t.opm0Dcap > 0 && t.opm0Rel == SCRATCH_RELEASES) {
    const size_t rrows = (size_t)t.opm0Dcap * n;
    msaEmbedK<<<blocks((t.Cm & 3) == 0 ? (rrows * (t.Cm >> 2)) : (rrows * t.Cm)), 256, 0, STREAM>>>(
        t.opm0ResCodes, t.opm0ResDel, W(E + "msaActivations"), fromTarget, t.opm0ResMsa, rrows, n, t.Cm, msaWidth, false,
        hasW(E + "boltz2DnMsa") ? W(E + "boltz2DnMsa") : nullptr, M.has("batch.isDna") ? Idev("batch.isDna") : nullptr,
        nullptr, t.opm0ResPaired);
  }
  buildSingle();
  ++t.pass;
}

// ---------------------------------------------------------------- template stack
// act[i][j] += row[j] + column[i]   (aatype one-hot projections, per axis)
__global__ void addRowColumnK(float* act, const float* row, const float* col, int n, int C, size_t t0 = 0, size_t tEnd = 0) {
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 a = *(const float4*)(act + (t4 << 2));
    float4 r = *(const float4*)(row + (size_t)j * C + c);
    float4 cl = *(const float4*)(col + (size_t)i * C + c);
    *(float4*)(act + (t4 << 2)) = make_float4(a.x + (r.x + cl.x), a.y + (r.y + cl.y), a.z + (r.z + cl.z), a.w + (r.w + cl.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;     // ([t0, tEnd): a sharded pair's held rows)
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  act[t] += row[(size_t)j * C + c] + col[(size_t)i * C + c];
}
// (claude #316 - ChatGPT's: the template stack's last LayerNorm, its pass's repeat and the final relu(x / templates) in one pass
// over the activation when one pass counts: layerNormK<float, float, C>'s own arithmetic, then the two multiplies in their order
// and the max - the stored value rounded at the same three points, two reads and writes of the 64-channel activation fewer)
template <int C>
__global__ void __launch_bounds__(256, 8)
tmplNormReluK(float* __restrict__ x0, size_t rows, const float* __restrict__ scale, const float* __restrict__ offset, float rep, float s) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int K = C / 32;
  float* x = x0 + row * C;
  float xv[K], sm = 0, ss = 0;
#pragma unroll
  for (int k = 0; k < K; ++k) xv[k] = x[lane + k * 32];
#pragma unroll
  for (int k = 0; k < K; ++k) { sm += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { sm += __shfl_xor_sync(~0u, sm, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = sm / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    int c = lane + k * 32;
    xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
  }
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float r = __fmul_rn(rep, xv[k]);
    x[lane + k * 32] = fmaxf(0.f, __fmul_rn(r, s));
  }
}
__global__ void reluScaleK(float* x, float s, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(x)[i] = make_float4(fmaxf(0.f, v.x * s), fmaxf(0.f, v.y * s), fmaxf(0.f, v.z * s), fmaxf(0.f, v.w * s));
    }
    return;
  }
  if (i < n) x[i] = fmaxf(0.f, x[i] * s);
}
// act += the geometry features of a real template slot: the distogram (one-hot bins) projected,
// and five scalar features each times a per-channel weight (AF3's num_input_dims=0).
// dense[r][idx[r][k]] = val[r][k] for every row's K (column, value) pairs, -1 a padding column
__global__ void scatterRowsK(const int* idx, const float* val, float* dense, size_t rows, int K, int width) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * K) return;
  int c = idx[t];
  if (c >= 0) dense[(t / K) * width + c] = val[t];
}
// (the distogram as each pair's one-hot bin, -1 for none: its row of W0, the one term the one-hot's sum had)
__global__ void templateGeometryK(float* act, const int* bin, const float* pb, const float* uv, const float* bb,
                                  const float* W0, const float* W1, const float* W4, const float* W5,
                                  const float* W6, const float* W7, size_t pairs, int C, size_t t0 = 0) {
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    int c = (int)(t4 % c4) << 2; size_t p = t4 / c4;
    int b = bin[p];
    float4 v = b >= 0 ? *(const float4*)(W0 + (size_t)b * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    float pbp = pb[p], u0 = uv[p * 3], u1 = uv[p * 3 + 1], u2 = uv[p * 3 + 2], bbp = bb[p];
    float4 w1 = *(const float4*)(W1 + c), w4 = *(const float4*)(W4 + c);
    float4 w5 = *(const float4*)(W5 + c), w6 = *(const float4*)(W6 + c), w7 = *(const float4*)(W7 + c);
    v.x += pbp * w1.x + u0 * w4.x + u1 * w5.x + u2 * w6.x + bbp * w7.x;
    v.y += pbp * w1.y + u0 * w4.y + u1 * w5.y + u2 * w6.y + bbp * w7.y;
    v.z += pbp * w1.z + u0 * w4.z + u1 * w5.z + u2 * w6.z + bbp * w7.z;
    v.w += pbp * w1.w + u0 * w4.w + u1 * w5.w + u2 * w6.w + bbp * w7.w;
    float4 a = *(const float4*)(act + (t4 << 2));
    *(float4*)(act + (t4 << 2)) = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  t += t0;                        // (a sharded pair's held rows: pairs is their end)
  if (t >= pairs * C) return;
  int c = (int)(t % C); size_t p = t / C;
  float v = 0.f;
  int b = bin[p];
  if (b >= 0) v += 1.f * W0[(size_t)b * C + c];
  v += pb[p] * W1[c] + uv[p * 3] * W4[c] + uv[p * 3 + 1] * W5[c] + uv[p * 3 + 2] * W6[c] + bb[p] * W7[c];
  act[t] += v;
}
// The template embedding, over the exporter's passes (built as the page's trunk builds them):
// each pass's input is the query term plus - nine-projection embedder - its aatype one-hot
// projected along each axis and, for a real template, its geometry, or - the fused embedder
// (protenix2, boltz2, rf3) - its feature columns projected; then the stack's blocks (wrapped in a
// residual under boltz2), the output LayerNorm, summed with the pass's repeat weight; the sum
// divided by every slot, relu, projected.
__global__ void tmplToHalfK(const float* x, half* y, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      uint2 w; w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(y)[i] = w;
    }
    return;
  }
  if (i < n) y[i] = __float2half(x[i]);
}
__global__ void scaleK(float* x, float s, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(x)[i] = make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
    }
    return;
  }
  if (i < n) x[i] = s * x[i];
}
__global__ void addScaledK(float* y, const float* x, float s, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 yv = reinterpret_cast<const float4*>(y)[i], xv = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(y)[i] = make_float4(yv.x + s * xv.x, yv.y + s * xv.y, yv.z + s * xv.z, yv.w + s * xv.w);
    }
    return;
  }
  if (i < n) y[i] += s * x[i];
}
// ---------------------------------------------------------------- the template stack on the 128-channel chain (fable #556)
// Level 2, 8-bit: the template stack's 64-channel blocks run through the fused 128-channel pair chain. The activation is
// laid out twice ([x | x], bf16 - the same 256 bytes a pair as its 64 f32 channels, in place) and every weight is padded
// so that each update writes the same value into both copies:
//   - a LayerNorm over a duplicated row has the row's own mean and variance (scale and offset duplicated);
//   - inputs are read from the first copy (zero rows for the second), outputs written to both (columns duplicated);
//   - the triangle's 64 hidden channels are duplicated, so its centre LayerNorm sees [y | y];
//   - the attention's four heads of 16 become four of 32 with zero q / k / v / gate columns, q times sqrt 2 (the chain
//     divides by sqrt 32);
//   - the transition's hidden 2 x 64 sits in the first quarter of 4 x 128. The 8-bit transition keeps its hidden layer
//     as e4m3 at x4 (112 at most) and the stack's last block reaches thousands there (its output is the stack's largest
//     term, rms ~2,000 before the output LayerNorm), so the linear half of transition1 is carried at 1/32 and
//     transition2 at 32: the same product, a hidden layer good to 3,584.
// The same arithmetic in exact numbers; in practice the chain's own precision (bf16 activation, e4m3 products) - each
// block's output is 2-4% (relative L2) from the old path's, the chain's 8-bit noise. Not bit-identical: level 2 only.
// GH200, OpenBind-0 R10 8a2, trunk: 200 -2.0%, 400 -1.1%, 600 -1.3%, 800 -1.5%, 1,000 -1.2%.
// Taken only by a job without templates (noTemplate, below): with a real template the 8-bit chain moves the confidence
// one way (Claude q553, 24 paired seeds: 5caj -0.23 pLDDT, 1tim in two slots -0.13; jobs with empty slots only: level
// over 48 seeds at 200 / 400 / 600), so a job with one keeps the old path for every slot, its empty ones too.
// AF3_TMPL_PAD=0: off (=2: also where the card's 8-bit triangle forms are off). AF3_TMPL_PAD_MAXN / _MINN: the token range.
// AF3_TMPL_PAD_REAL=1: a job with templates too, its transition on the 16-bit form (gout90::E8_HOLD: with that the
// confidence stays level, 8 paired seeds: 5caj -0.00 pLDDT, 1tim in two slots +0.08); =2: the e4m3 transition (a diagnostic).
namespace tpad {
__global__ void __launch_bounds__(256, 8) dupToBf16K(float* __restrict__ x0, size_t rows) {
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* x = x0 + row * 64;
  const float2 v = *reinterpret_cast<const float2*>(x + 2 * lane);      // (every lane reads its two channels...)
  __syncwarp();                                                         // (...before any lane writes)
  const zs::T2 h = zs::pk2(v.x, v.y);
  zs::T2* y = reinterpret_cast<zs::T2*>(x);
  y[lane] = h; y[32 + lane] = h;
}
__global__ void __launch_bounds__(256, 8) undupToF32K(float* __restrict__ x0, size_t rows) {
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* x = x0 + row * 64;
  const zs::T2 h = reinterpret_cast<const zs::T2*>(x)[lane];   // (the first copy)
  __syncwarp();
  const float2 v = zs::up2(h);
  *reinterpret_cast<float2*>(x + 2 * lane) = v;
}
constexpr float HIDDEN = 1.f / 32.f;        // (the transition's hidden layer, above)
inline std::string prefix(const std::string& P, int b) { return P + "pad128.blocks." + std::to_string(b); }
// dst[r][c] = scale * cs[c] * src[rmap[r]][cmap[c]], zero where a map says -1; made on the host from the device's own copy
inline void put(const std::string& dst, const std::string& src, int R1, int C1, const std::vector<int>& rmap,
                const std::vector<int>& cmap, float scale = 1.f, const std::vector<float>* cs = nullptr) {
  std::vector<float> h((size_t)R1 * C1), d(rmap.size() * cmap.size(), 0.f);
  CK(cudaMemcpy(h.data(), W(src), h.size() * 4, cudaMemcpyDeviceToHost));
  for (size_t r = 0; r < rmap.size(); ++r) {
    if (rmap[r] < 0) continue;
    for (size_t c = 0; c < cmap.size(); ++c)
      if (cmap[c] >= 0) d[r * cmap.size() + c] = scale * (cs ? (*cs)[c] : 1.f) * h[(size_t)rmap[r] * C1 + cmap[c]];
  }
  float* dev = dalloc(d.size());
  CK(cudaMemcpy(dev, d.data(), d.size() * 4, cudaMemcpyHostToDevice));
  deviceWeight(dst, dev, d.size());
}
// every weight the padding reads, at the stack's own shapes (AlphaFold 3's and OpenBind-0's): anything else keeps the old path
inline bool shapesOk(const std::string& B) {
  auto is = [&](const std::string& k, size_t n) { return hasW(B + k) && lenW(B + k) == n; };
  for (const char* tm : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" }) {
    const std::string T = tm;
    if (!is(T + ".projection", 64 * 128) || !is(T + ".gate", 64 * 128) || !is(T + ".gatingLinear", 64 * 64) ||
        !is(T + ".outputProjection", 64 * 64) || !is(T + ".leftNormInputScale", 64) || !is(T + ".leftNormInputOffset", 64) ||
        !is(T + ".centerNormScale", 64) || !is(T + ".centerNormOffset", 64)) return false;
  }
  for (const char* at : { ".pairAttention1", ".pairAttention2" }) {
    const std::string A = at;
    if (!M.has(B + A + ".heads") || !M.has(B + A + ".dimension")) return false;
    if ((int)M.meta(B + A + ".heads") != 4 || (int)M.meta(B + A + ".dimension") != 16) return false;
    if (!is(A + ".qProjection", 64 * 64) || !is(A + ".kProjection", 64 * 64) || !is(A + ".vProjection", 64 * 64) ||
        !is(A + ".gatingQuery", 64 * 64) || !is(A + ".outputProjection", 64 * 64) || !is(A + ".pairBiasProjection", 64 * 4) ||
        !is(A + ".actNormScale", 64) || !is(A + ".actNormOffset", 64)) return false;
    if (hasW(B + A + ".gatingQueryBias") || hasW(B + A + ".outputProjectionBias")) return false;
  }
  return is(".pairTransition.transition1", 64 * 256) && is(".pairTransition.transition2", 128 * 64) &&
         is(".pairTransition.inputLayerNormScale", 64) && is(".pairTransition.inputLayerNormOffset", 64);
}
// the padded weights of block b under prefix(P, b), made once (and again after forgetDerivedWeights); never under a capture
inline bool ensure(const std::string& P, int nb) {
  bool have = true;
  for (int b = 0; b < nb; ++b) have = have && WLEN.count(prefix(P, b) + ".pairTransition.transition2") > 0;
  if (have) return true;
  if (capturingNow()) return false;
  for (int b = 0; b < nb; ++b) if (!shapesOk(P + "blocks." + std::to_string(b))) return false;
  CK(cudaStreamSynchronize(STREAM));
  std::vector<int> one{0}, id4{0, 1, 2, 3}, dup(128), first(128), hid2(256), heads(128), t1c(1024), t2r(512);
  std::vector<float> t1s(1024);
  for (int c = 0; c < 128; ++c) { dup[c] = c & 63; first[c] = c < 64 ? c : -1; heads[c] = (c & 31) < 16 ? (c >> 5) * 16 + (c & 31) : -1; }
  for (int c = 0; c < 256; ++c) hid2[c] = 2 * ((c >> 1) & 63) + (c & 1);                 // (a / b interleaved: hidden channel c >> 1)
  for (int c = 0; c < 1024; ++c) { const int j = c & 511; t1c[c] = j < 128 ? (c >> 9) * 128 + j : -1; t1s[c] = c >= 512 ? HIDDEN : 1.f; }
  for (int r = 0; r < 512; ++r) t2r[r] = r < 128 ? r : -1;
  for (int b = 0; b < nb; ++b) {
    const std::string S = P + "blocks." + std::to_string(b), D = prefix(P, b);
    for (const char* tm : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" }) {
      const std::string T = tm;
      for (const char* k : { ".leftNormInputScale", ".leftNormInputOffset", ".centerNormScale", ".centerNormOffset" })
        put(D + T + k, S + T + k, 1, 64, one, dup);
      put(D + T + ".projection", S + T + ".projection", 64, 128, first, hid2);
      put(D + T + ".gate", S + T + ".gate", 64, 128, first, hid2);
      put(D + T + ".gatingLinear", S + T + ".gatingLinear", 64, 64, first, dup);
      put(D + T + ".outputProjection", S + T + ".outputProjection", 64, 64, first, dup);
    }
    for (const char* at : { ".pairAttention1", ".pairAttention2" }) {
      const std::string A = at;
      put(D + A + ".actNormScale", S + A + ".actNormScale", 1, 64, one, dup);
      put(D + A + ".actNormOffset", S + A + ".actNormOffset", 1, 64, one, dup);
      put(D + A + ".qProjection", S + A + ".qProjection", 64, 64, heads, first, sqrtf(2.f));     // (stored (out, in))
      put(D + A + ".kProjection", S + A + ".kProjection", 64, 64, heads, first);
      put(D + A + ".gatingQuery", S + A + ".gatingQuery", 64, 64, heads, first);
      put(D + A + ".vProjection", S + A + ".vProjection", 64, 64, first, heads);                 // (stored (in, out))
      put(D + A + ".outputProjection", S + A + ".outputProjection", 64, 64, heads, dup);
      put(D + A + ".pairBiasProjection", S + A + ".pairBiasProjection", 64, 4, first, id4);
      M.index[D + A + ".heads"] = Entry{'m', 0, 0, 4., 0};
      M.index[D + A + ".dimension"] = Entry{'m', 0, 0, 32., 0};
    }
    const std::string R = ".pairTransition";
    put(D + R + ".inputLayerNormScale", S + R + ".inputLayerNormScale", 1, 64, one, dup);
    put(D + R + ".inputLayerNormOffset", S + R + ".inputLayerNormOffset", 1, 64, one, dup);
    put(D + R + ".transition1", S + R + ".transition1", 64, 256, first, t1c, 1.f, &t1s);
    put(D + R + ".transition2", S + R + ".transition2", 128, 64, t2r, dup, 1.f / HIDDEN);
  }
  return true;
}
// No slot of the job carries a template: asked of the whole job, every slot whatever its weight, never of the slot at hand
// (a real slot of the standard features has its distogram; the fused sparse features can carry one without - refused)
inline bool noTemplate(const std::string& P) {
  if (M.flag(P + "fused") || !M.has("template.passes")) return false;
  for (int k = 0; k < (int)M.meta("template.passes"); ++k)
    if (M.has("template." + std::to_string(k) + ".distogramBin")) return false;
  return true;
}
inline int realMode() { static const int m = getenv("AF3_TMPL_PAD_REAL") ? atoi(getenv("AF3_TMPL_PAD_REAL")) : 0; return m; }
template <class T>
inline bool on(const Trunk& t, const std::string& P, int nb, int Ct, int Cq, bool tight, bool outer) {
  if constexpr (!std::is_same_v<T, half>) return false;
  static const int mode = getenv("AF3_TMPL_PAD") ? atoi(getenv("AF3_TMPL_PAD")) : 1;
  static const int maxN = getenv("AF3_TMPL_PAD_MAXN") ? atoi(getenv("AF3_TMPL_PAD_MAXN")) : 1408;
  static const int minN = getenv("AF3_TMPL_PAD_MINN") ? atoi(getenv("AF3_TMPL_PAD_MINN")) : 128;
  if (!mode || !lfmath::allowApprox2() || Ct != 64 || Cq != 128 || !t.p16 || PAIR16 || tight || outer || sharded(t) || nb <= 0) return false;
  if (t.n < minN || t.n > maxN || !hopperKernels() || !bf16Tensor() || (!fp8TriHopper() && mode < 2)) return false;
  if (RESIDUAL_INTO || RESIDUAL_UNTRANSPOSED || tin90::LNH.want || M.flag("trunk.dialect.parallelPairformer")) return false;
  if (!realMode() && !noTemplate(P)) return false;
  return ensure(P, nb);
}
// (inBf16 / outBf16, #656c / #656d: the fused entry has written the duplicated bf16 activation / the fused exit reads it)
template <class T>
inline void run(Trunk& t, float* act, size_t pairs, const std::string& P, int nb, bool inBf16 = false, bool outBf16 = false) {
  const unsigned grid = (unsigned)((pairs + 7) / 8);
  if (!inBf16) dupToBf16K<<<grid, 256, 0, STREAM>>>(act, pairs);
  {
    // (both put back as they were at the scope's end, whichever way it is left)
    struct Held { bool p16 = PAIR16, zb = BF16_PAIR, e8 = gout90::E8_HOLD; ~Held() { PAIR16 = p16; BF16_PAIR = zb; gout90::E8_HOLD = e8; } } held;
    PAIR16 = true; BF16_PAIR = zPairBf16(128);
    gout90::E8_HOLD = realMode() == 1 && !noTemplate(P);
    for (int b = 0; b < nb; ++b) pairUpdates<T>(act, t.pairMask, t.n, 128, prefix(P, b), t.swap, t.divide, 4, false);
  }
  if (!outBf16) undupToF32K<<<grid, 256, 0, STREAM>>>(act, pairs);
}
}  // namespace tpad
// ---- (#656: fable host driver, Gemini's kernels in tmpl64.cuh, ChatGPT's layout review) the template stack on native
// 64-channel fused kernels. The stack's blocks are ordinary pair blocks at 64 channels (heads 4 x 16, transition 64 -> 128
// -> 64); until now they ran on the old generic kernels (16-bit) or padded to 128 channels through the 8-bit chain (tpad,
// above). Here the pass's f32 activation is taken to bf16 [n][n][64] in its own buffer, every block runs
//   tin64 -> contract(b, a) -> toutgTin64 -> contract(b', a') -> toutGin64 -> D16 flash (rows) -> goutgGin64
//   -> D16 flash (columns) -> goutTrans64
// (the 128-channel chain's order and plane conventions: prod_T for the fused outgoing half, natural for the incoming), and
// the result goes back to f32 for the stack's exit. Same maths as the old path at 16-bit precision; not the same bytes.
// AF3_TMPL64=0 off, =1 on (default in 16a2), =2 on with a check (the old path on a copy, relative L2 after
// every block - an eager pass only).
#define TMPL64_AF3_HOST
#include "tmpl64.cuh"
#include "tmpl64_glue.cuh"
#define TMPL64_8B_AF3_HOST
#include "tmpl64_8b.cuh"
namespace t64 {
__global__ void __launch_bounds__(256, 8) pairToBf16K(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t rows) {
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float2 v = *reinterpret_cast<const float2*>(x + row * 64 + 2 * lane);
  reinterpret_cast<__nv_bfloat162*>(y + row * 64)[lane] = __floats2bfloat162_rn(v.x, v.y);
}
__global__ void __launch_bounds__(256, 8) pairToF32K(const __nv_bfloat16* __restrict__ y, float* __restrict__ x, size_t rows) {
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const __nv_bfloat162 h = reinterpret_cast<const __nv_bfloat162*>(y + row * 64)[lane];
  *reinterpret_cast<float2*>(x + row * 64 + 2 * lane) = __bfloat1622float2(h);
}
// (the check: sum (a - b)^2 and sum b^2 over n elements, two doubles)
__global__ void diffSqK(const float* __restrict__ a, const float* __restrict__ b, size_t n, double* __restrict__ acc) {
  double d2 = 0., b2 = 0.;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const double x = a[i], y = b[i];
    d2 += (x - y) * (x - y); b2 += y * y;
  }
  atomicAdd(acc, d2); atomicAdd(acc + 1, b2);
}
inline int mode() { static const int m = getenv("AF3_TMPL64") ? atoi(getenv("AF3_TMPL64")) : 1; return m; }
// ---- (#656-8b: fable host wiring, Gemini's kernels in tmpl64_8b.cuh, ChatGPT's storage / scale audit) the same stack in the
// 8-bit level-2 arm: tin64K8 -> 64-channel e4m3 contraction (bf16 product) -> toutgTin64K8 -> contraction -> toutGin64K8 ->
// the 8-bit pair attention (rows) -> goutgGin64K8 -> the attention (columns) -> goutTrans64K8. The planes are e4m3 as the
// 128-channel chain's; the attention is the one that chain runs (streamRows8_4x4K: e4m3 Q written dense at 128 B a pair, the
// 16 real channels of a head in a 32-wide head's first half; packed e4m3 K / V^T tiles; f16 bias), so its operands arrive
// exactly as tout90 / goutggin90 hand them over, and its output comes back e4m3 (128 B a pair) or f16.
//   AF3_TMPL64_8B       0 off, 1 on (default), 2 on with the check of AF3_TMPL64=2
//   AF3_TMPL64_8B_OUT8  0: ask the attention for f16 gathered rows (default 1: e4m3 where its 4x4 form writes them)
//   AF3_TMPL64_8B_REAL  1: also for jobs with real templates (default: those keep the old path, as tpad's rule)
//   AF3_TMPL_PATH       1: one stderr line a pass saying which path the template stack took
inline int mode8() { static const int m = getenv("AF3_TMPL64_8B") ? atoi(getenv("AF3_TMPL64_8B")) : 1; return m; }
inline bool out8Env() { static const bool v = !(getenv("AF3_TMPL64_8B_OUT8") && !atoi(getenv("AF3_TMPL64_8B_OUT8"))); return v; }
inline bool real8Env() { static const bool v = getenv("AF3_TMPL64_8B_REAL") && atoi(getenv("AF3_TMPL64_8B_REAL")) > 0; return v; }
inline bool pathEnv() { static const bool v = getenv("AF3_TMPL_PATH") && atoi(getenv("AF3_TMPL_PATH")) > 0; return v; }
// (AF3_TMPL64_POISON=1, a diagnostic: every scratch region of the two drivers below is filled with 0xFF bytes - NaN as bf16,
// f16 and e4m3 - right before its writer, so a read of a cell nothing wrote shows in the first fold, whatever was there)
inline bool poisonEnv() { static const bool v = getenv("AF3_TMPL64_POISON") && atoi(getenv("AF3_TMPL64_POISON")) > 0; return v; }
inline void poison(void* p, size_t bytes) { if (poisonEnv()) CK(cudaMemsetAsync(p, 0xFF, bytes, STREAM)); }
inline bool eight() { return fp8TriHopper() && mode() != 3; }      // (the 8-bit arm, and not forced onto the 16-bit kernels)
// (the 8-bit arm at a length its 8-bit kernels do not take - 200 tokens, off the attention's 4x4 window: the 16-bit kernels
// below in place of tpad where measured faster. Jobs without a real template only, as tpad. AF3_TMPL64_FALL16=0: tpad as
// before; =lo:hi: another window)
inline bool fall16(int n) {
  static const int lo = [] { const char* e = getenv("AF3_TMPL64_FALL16"); return e ? atoi(e) : 193; }();
  static const int hi = [] { const char* e = getenv("AF3_TMPL64_FALL16"); const char* c = e ? strchr(e, ':') : nullptr; return c ? atoi(c + 1) : (e ? 0 : 576); }();
  return lo > 0 && n >= lo && n <= hi;
}
// The preflight, asked before anything is written: the 8-bit kernels write ONLY the dense e4m3 Q and the packed K / V^T
// tiles, which only the 4x4 V^T stream form of the attention reads (flash90 runR: armV8T(3) under use4x4_8). So the length
// must be one that form takes by the attention's own predicates (common.cuh v8tWindow at PV8 level 3..4 = the 4x4 window
// alone, kv8pOn: whole groups of four rows; v8onlySafe: the stock dispatch, no override, a V / 256 plan) and the plan must
// be the #195 one the V^T tiles are written for (mode 3, V / 256, output scale 1). 200 tokens and every length outside the
// window keep tpad. A miss after this would still be caught (runR's V8TGuard: the seed group runs again with PV_HACC_OFF,
// where this path is off).
inline bool ok8(const Trunk& t, const std::string& P) {
  const int n = t.n;
  // (fable #722b: a partial last row group has its box in the template kernels' maps too - kv8pOn below decides, as for the
  // 128-channel producers; AF3_KV8P_PAD_TMPL=0: whole groups only here)
  static const bool padT = !(getenv("AF3_KV8P_PAD_TMPL") && !atoi(getenv("AF3_KV8P_PAD_TMPL")));
  if (!mode8() || ((n & 3) != 0 && !padT) || n < 256) return false;
  if (!real8Env() && !tpad::noTemplate(P)) return false;
  if (fl90::pv8Level() < 3 || !fl90::v8tWindow(n, 4)) return false;
  if (!fl90::kv8pOn(n) || !fl90::v8onlyEnv() || !fl90::v8onlySafe(1.f / 256.f) || fl90::compactQEnv() <= 0) return false;
  if (fl90::CONF_LAST_BLOCK) return false;
  const fl90::PvHaccPlan pl = fl90::pvHaccPlan(n, 4, 32, true, true);
  return pl.mode == 3 && pl.use195 && pl.vScale() == 1.f / 256.f && pl.outScale() == 1.f;
}
template <class T>
inline bool on(const Trunk& t, const std::string& P, int nb, int Ct, int Cq, bool tight, bool outer) {
  if constexpr (!std::is_same_v<T, half>) return false;
  if (!mode() || !lfmath::allowApprox2() || Ct != 64 || Cq != 128 || !t.p16 || PAIR16 || tight || outer || sharded(t) || nb <= 0) return false;
  // (8-bit level 2: this path's 16-bit kernels lose to the padded 128-channel e4m3 chain (tpad) there, +2.5 ms of trunk at
  // 600 tokens R10 on a GH200 - AF3_TMPL64=3 still takes them in both modes. #656-8b: the 8-bit kernels where ok8 allows;
  // anything else keeps tpad, decided here)
  if (eight() && !ok8(t, P) && !(fall16(t.n) && (real8Env() || tpad::noTemplate(P)))) return false;
  static const int maxN = getenv("AF3_TMPL64_MAXN") ? atoi(getenv("AF3_TMPL64_MAXN")) : 1408;    // (1.524 GB of scratch at 1,400 with alias on, 2.282 GB off; not sized past it)
  if (t.n < 128 || t.n > maxN || !hopperKernels() || !bf16Tensor() || !MASK_ALL_ONES) return false;
  if (RESIDUAL_INTO || RESIDUAL_UNTRANSPOSED || tin90::LNH.want || M.flag("trunk.dialect.parallelPairformer")) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;       // (an overflow replay: the old path)
  if (flashRegStaged() || FLASH_QHI || !fl90::use(t.n, (size_t)t.n)) return false;
  for (int b = 0; b < nb; ++b) if (!tpad::shapesOk(P + "blocks." + std::to_string(b))) return false;
  return true;
}
// (#656c / #656d: the stack's exit and entry in one kernel each - Gemini's tmplExit64K / tmplEntry64K, tmpl64_glue.cuh.
// Exit: LN, repeat, relu(x / templates), the 64 -> 128 projection and the add into the bf16 pair, read from the stack's
// bf16 activation (was: cast to f32, tmplNormReluK, four TF32 GEMMs into an f32 chunk, four pair adds). Entry: LN(pair),
// the 128 -> 64 query projection, the row and column terms, written bf16 (was: LN to f16, a GEMM to f32, addRowColumnK,
// the cast). f32 LayerNorms and f32 sums as before; f16 operands on the tensor cores, their order of summation differs.
// AF3_TMPL64_EXIT / AF3_TMPL64_ENTRY: 0 off, 1 on (default), 2 on with a check against the old
// kernels (an eager pass only))
inline int exitMode() { static const int m = getenv("AF3_TMPL64_EXIT") ? atoi(getenv("AF3_TMPL64_EXIT")) : 1; return m; }
inline int entryMode() { static const int m = getenv("AF3_TMPL64_ENTRY") ? atoi(getenv("AF3_TMPL64_ENTRY")) : 1; return m; }
inline __nv_bfloat16* pairBuf(size_t pairs) { return scratch<__nv_bfloat16>("tmpl.t64.pair", pairs * 64); }
// (the exit's check: sum (a - b)^2 and sum (b - base)^2, the error against the size of the update)
__global__ void diffUpdK(const zs::T* __restrict__ a, const zs::T* __restrict__ b, const zs::T* __restrict__ base,
                         size_t n, double* __restrict__ acc) {
  double d2 = 0., u2 = 0.;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const double x = zs::toF(a[i]), y = zs::toF(b[i]), z = zs::toF(base[i]);
    d2 += (x - y) * (x - y); u2 += (y - z) * (y - z);
  }
  atomicAdd(acc, d2); atomicAdd(acc + 1, u2);
}
inline void report(const char* what, size_t elems) {
  double* acc = scratch<double>("tmpl.t64.acc", 2);
  double h[2];
  CK(cudaMemcpyAsync(h, acc, 16, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  fprintf(stderr, "t64 %s check: rel L2 %.3e (ref rms %.4g)\n", what, sqrt(h[0] / (h[1] > 0. ? h[1] : 1.)), sqrt(h[1] / (double)elems));
}
inline void entryCheck(const float* act, size_t pairs) {      // (act: the old entry's f32 activation)
  float* mine = scratch<float>("tmpl.t64.mine", pairs * 64);
  double* acc = scratch<double>("tmpl.t64.acc", 2);
  pairToF32K<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(pairBuf(pairs), mine, pairs);
  CK(cudaMemsetAsync(acc, 0, 16, STREAM));
  diffSqK<<<1024, 256, 0, STREAM>>>(mine, act, pairs * 64, acc);
  report("entry", pairs * 64);
}
inline void exitFused(Trunk& t, float* act, size_t pairs, const std::string& P, float repeat, float invT) {
  using B16 = __nv_bfloat16;
  B16* p64 = pairBuf(pairs);
  zs::T* pair = reinterpret_cast<zs::T*>(t.pair);
  const bool chk = exitMode() == 2 && !capturingNow();
  zs::T *base = nullptr, *refp = nullptr;
  if (chk) {            // (the old exit on a copy of the pair; act is free here, the stack's result lives in p64)
    base = scratch<zs::T>("tmpl.t64.xbase", pairs * 128); refp = scratch<zs::T>("tmpl.t64.xref", pairs * 128);
    CK(cudaMemcpyAsync(base, pair, pairs * 128 * 2, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(refp, pair, pairs * 128 * 2, cudaMemcpyDeviceToDevice, STREAM));
    pairToF32K<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(p64, act, pairs);
    tmplNormReluK<64><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, invT);
    linearIntoPair<float>(act, reinterpret_cast<float*>(refp), true, 0, pairs, 64, 128, P + "outputLinear");
  }
  tmpl64_glue::launchExit64<false>(p64, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), Wh(P + "outputLinear"), pair, repeat, invT, pairs);
  if (chk) {
    double* acc = scratch<double>("tmpl.t64.acc", 2);
    CK(cudaMemsetAsync(acc, 0, 16, STREAM));
    diffUpdK<<<1024, 256, 0, STREAM>>>(pair, refp, base, pairs * 128, acc);
    report("exit", pairs * 128);
  }
}
// (#656-8b, see ok8 above. Two shared regions as the 16-bit form's: {a, b} (e4m3, 64 planes each) then the attention's
// operands (Q at 128 B a pair, behind it the K / V^T tiles); the bf16 product then the gathered rows. The gathered rows are
// sized for the f16 form (256 B a pair) whatever is asked: the attention decides e4m3 or f16 a call, and is asked after)
template <class T>
inline void run8(Trunk& t, float* act, size_t pairs, const std::string& P, int nb, bool inBf16, bool outBf16) {
  using B16 = __nv_bfloat16;
  const int n = t.n;
  const int Lp = trianglePlaneSize(n, 64);
  const size_t cs = (size_t)Lp * Lp;
  const int mC = triangleContractM(n) < Lp ? triangleContractM(n) : 0;
  const float alpha = t.divide ? 1.f / n : 1.f;
  const int stride = gridBiasStride(n);
  const int kT = (n + 63) / 64;
  const size_t qBytes = (size_t)128 * pairs, kvBytes = (size_t)16384 * (size_t)(fl90::kv8pRows(n) >> 2) * (size_t)kT * 4;   // (#722b: boxes over n rounded up to 4)
  B16* p64 = pairBuf(pairs);
  half* bias = scratch<half>("tmpl.t64.bias", (size_t)4 * n * stride);
  static const bool alias = !(getenv("AF3_TMPL64_ALIAS") && !atoi(getenv("AF3_TMPL64_ALIAS")));
  uint8_t* r1 = alias ? scratch<uint8_t>("tmpl.t64.ab8", std::max<size_t>(2 * 64 * cs, qBytes + kvBytes)) : nullptr;
  uint8_t* r2 = alias ? scratch<uint8_t>("tmpl.t64.pg8", std::max<size_t>(2 * 64 * cs, 256 * pairs)) : nullptr;
  uint8_t* a = alias ? r1 : scratch<uint8_t>("tmpl.t64.a8", cs * 64);
  uint8_t* b = alias ? r1 + cs * 64 : scratch<uint8_t>("tmpl.t64.b8", cs * 64);
  uint8_t* q8 = alias ? r1 : scratch<uint8_t>("tmpl.t64.q8", qBytes + kvBytes);
  uint8_t* kv8 = q8 + qBytes;
  B16* pr = alias ? reinterpret_cast<B16*>(r2) : scratch<B16>("tmpl.t64.prod8", cs * 64);
  uint8_t* gath = alias ? r2 : scratch<uint8_t>("tmpl.t64.gath8", 256 * pairs);
  const unsigned grid = (unsigned)((pairs + 7) / 8);
  const bool check = (mode() == 2 || mode8() == 2) && !capturingNow();
  float* ref = check ? scratch<float>("tmpl.t64.ref", pairs * 64) : nullptr;
  float* mine = check ? scratch<float>("tmpl.t64.mine", pairs * 64) : nullptr;
  if (check && !inBf16) CK(cudaMemcpyAsync(ref, act, pairs * 64 * 4, cudaMemcpyDeviceToDevice, STREAM));
  if (check && inBf16) pairToF32K<<<grid, 256, 0, STREAM>>>(p64, ref, pairs);
  if (!inBf16) pairToBf16K<<<grid, 256, 0, STREAM>>>(act, p64, pairs);
  // (the attention's hand-over state is this scope's alone: put back as it was however the scope is left)
  struct Held { fl90::GateOut g = fl90::GATE_OUT; ~Held() { fl90::GATE_OUT = g; } } held;
  const float qs = 1.f / sqrtf(32.f) * LOG2E;           // (the attention's score scale at its 32-wide heads; the kernels fold
  const float q8s = 0.25f * qs;                         //  the sqrt(2) of the real 16-wide head into the queries)
  const float vs = fl90::pvHaccPlan(n, 4, 32, true, true).vScale();
  // what tout90 / goutggin90 and the grid driver set before the 8-bit attention: e4m3 keys and queries at this scale, V^T-only
  // tiles (V / 16) of this length, dense queries, the gate left to the output kernel; taken (and cleared) by runR
  auto attend = [&]() -> bool {
    fl90::GATE_OUT = fl90::GateOut{};
    fl90::GATE_OUT.want = true; fl90::GATE_OUT.in = true; fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true;
    fl90::GATE_OUT.qs = qs; fl90::GATE_OUT.vScale = vs; fl90::GATE_OUT.vShift = 0.f;
    fl90::GATE_OUT.out8Want = out8Env();
    fl90::V8T_BUF = kv8; fl90::V8T_L = n; fl90::V8T_T = kT; fl90::V8T_ONLY = true; fl90::V8T_BIAST = false;
    fl90::Q_COMPACT = true;
    fl90::BLK32K_BUF = nullptr; fl90::BLK32K_ONLY = false; fl90::BIAST16 = false;
    if (!flashGrid2RDirect<half>(reinterpret_cast<const half*>(q8), bias, stride, nullptr, reinterpret_cast<half*>(gath), n, 4, 32,
                                 (size_t)n, 1.f / sqrtf(32.f), false)) {
      fprintf(stderr, "t64: no 8-bit attention for %d tokens\n", n); lfExit(1);
    }
    return fl90::GATE_OUT.out8;                         // (e4m3 gathered rows, 128 B a pair; else f16, 256 B)
  };
  bool o8Row = false, o8Col = false;
  for (int blk = 0; blk < nb; ++blk) {
    const std::string B = P + "blocks." + std::to_string(blk);
    const std::string TO = B + ".triangleMultiplicationOutgoing", TI = B + ".triangleMultiplicationIncoming";
    const std::string A1 = B + ".pairAttention1", A2 = B + ".pairAttention2", TR = B + ".pairTransition";
    poison(a, cs * 64); poison(b, cs * 64);
    tmpl64_8b::launchTin64_8(p64, Wh(TO + ".projection"), Wh(TO + ".gate"), W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"),
                             a, b, n, Lp, cs, false);
    poison(pr, cs * 64 * 2);
    triContractTN(Lp, cs, 64, alpha, b, a, pr, true, n, false, mC);             // (prod_T, as the fused 128-channel chain's)
    poison(a, cs * 64); poison(b, cs * 64);
    tmpl64_8b::launchToutgTin64_8(pr, p64, W(TO + ".centerNormScale"), W(TO + ".centerNormOffset"), Wh(TO + ".outputProjection"),
                                  W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"), Wh(TO + ".gatingLinear"),
                                  Wh(TI + ".projection"), Wh(TI + ".gate"), W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"),
                                  a, b, n, Lp, cs);
    poison(pr, cs * 64 * 2);
    triContractTN(Lp, cs, 64, alpha, b, a, pr, true, n, false, mC);             // (transposed planes: the natural product)
    poison(q8, qBytes + kvBytes); poison(bias, (size_t)4 * n * stride * 2);
    tmpl64_8b::launchToutGin64_8(pr, p64, W(TI + ".centerNormScale"), W(TI + ".centerNormOffset"), Wh(TI + ".outputProjection"),
                                 W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"), Wh(TI + ".gatingLinear"),
                                 W(A1 + ".actNormScale"), W(A1 + ".actNormOffset"),
                                 Wh(A1 + ".qProjection"), Wh(A1 + ".kProjection"), Wh(A1 + ".vProjection"), Wh(A1 + ".gatingQuery"),
                                 Wh(A1 + ".pairBiasProjection"), q8, kv8, bias, q8s, n, Lp, cs, stride);
    poison(gath, 256 * pairs);
    o8Row = attend();
    poison(q8, qBytes + kvBytes); poison(bias, (size_t)4 * n * stride * 2);
    tmpl64_8b::launchGoutgGin64_8(gath, o8Row, p64, W(A1 + ".actNormScale"), W(A1 + ".actNormOffset"), Wh(A1 + ".gatingQuery"),
                                  Wh(A1 + ".outputProjection"), W(A2 + ".actNormScale"), W(A2 + ".actNormOffset"),
                                  Wh(A2 + ".qProjection"), Wh(A2 + ".kProjection"), Wh(A2 + ".vProjection"), Wh(A2 + ".gatingQuery"),
                                  Wh(A2 + ".pairBiasProjection"), q8, kv8, bias, q8s, n, stride, t.swap);
    poison(gath, 256 * pairs);
    o8Col = attend();
    tmpl64_8b::launchGoutTrans64_8(gath, o8Col, p64, W(A2 + ".actNormScale"), W(A2 + ".actNormOffset"), Wh(A2 + ".gatingQuery"),
                                   Wh(A2 + ".outputProjection"), W(TR + ".inputLayerNormScale"), W(TR + ".inputLayerNormOffset"),
                                   Wh(TR + ".transition1"), Wh(TR + ".transition2"), n);
    if (check) {
      const int factor = (int)(lenW(TR + ".transition1") / ((size_t)64 * 64 * 2));
      pairUpdates<T>(ref, t.pairMask, n, 64, B, t.swap, t.divide, factor, false);
      pairToF32K<<<grid, 256, 0, STREAM>>>(p64, mine, pairs);
      double* acc = scratch<double>("tmpl.t64.acc", 2);
      CK(cudaMemsetAsync(acc, 0, 16, STREAM));
      diffSqK<<<1024, 256, 0, STREAM>>>(mine, ref, pairs * 64, acc);
      double h[2];
      CK(cudaMemcpyAsync(h, acc, 16, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      fprintf(stderr, "t64-8b check: block %d rel L2 %.3e (ref rms %.4g)\n", blk, sqrt(h[0] / (h[1] > 0. ? h[1] : 1.)),
              sqrt(h[1] / ((double)pairs * 64)));
    }
  }
  if (pathEnv()) fprintf(stderr, "template path: t64-8b gathered rows %s, columns %s (n=%d, %d blocks)\n", o8Row ? "e4m3" : "f16",
                         o8Col ? "e4m3" : "f16", n, nb);
  if (!outBf16) pairToF32K<<<grid, 256, 0, STREAM>>>(p64, act, pairs);
}
// (inBf16: the entry kernel has written the bf16 activation; outBf16: the exit kernel reads it - no casts)
template <class T>
inline void run(Trunk& t, float* act, size_t pairs, const std::string& P, int nb, bool inBf16 = false, bool outBf16 = false) {
  if (eight() && ok8(t, P)) { run8<T>(t, act, pairs, P, nb, inBf16, outBf16); return; }
  using B16 = __nv_bfloat16;
  const int n = t.n;
  const int Lp = trianglePlaneSize(n, 64);
  const size_t cs = (size_t)Lp * Lp;
  const int mC = triangleContractM(n) < Lp ? triangleContractM(n) : 0;
  const float alpha = t.divide ? 1.f / n : 1.f;
  const int stride = gridBiasStride(n);
  B16* p64 = scratch<B16>("tmpl.t64.pair", pairs * 64);
  half* bias = scratch<half>("tmpl.t64.bias", (size_t)4 * n * stride);
  // (ChatGPT: two shared regions, by lifetime in stream order. {a, b} then the attention's QKVG: each contraction has read
  // its planes before toutGin64 / goutgGin64 write QKVG, and the flash has read QKVG before the next planes are written.
  // The product then the gathered rows: toutGin64 has read the product before the flash writes, goutTrans64 the gathered
  // rows before the next contraction. 0.76 GB less at 1,400 tokens. Never the product with a / b, never QKVG with the
  // gathered rows. AF3_TMPL64_ALIAS=0: seven separate buffers)
  static const bool alias = !(getenv("AF3_TMPL64_ALIAS") && !atoi(getenv("AF3_TMPL64_ALIAS")));
  uint16_t* r1 = alias ? scratch<uint16_t>("tmpl.t64.ab", std::max<size_t>(2 * 64 * cs, 256 * pairs)) : nullptr;
  uint16_t* r2 = alias ? scratch<uint16_t>("tmpl.t64.pg", std::max<size_t>(cs, pairs) * 64) : nullptr;
  B16* a = alias ? reinterpret_cast<B16*>(r1) : scratch<B16>("tmpl.t64.a", cs * 64);
  B16* b = alias ? reinterpret_cast<B16*>(r1) + cs * 64 : scratch<B16>("tmpl.t64.b", cs * 64);
  half* qkvg = alias ? reinterpret_cast<half*>(r1) : scratch<half>("tmpl.t64.qkvg", pairs * 256);
  B16* pr = alias ? reinterpret_cast<B16*>(r2) : scratch<B16>("tmpl.t64.prod", cs * 64);
  half* gath = alias ? reinterpret_cast<half*>(r2) : scratch<half>("tmpl.t64.gath", pairs * 64);
  const unsigned grid = (unsigned)((pairs + 7) / 8);
  const bool check = mode() == 2 && !capturingNow();
  float* ref = check ? scratch<float>("tmpl.t64.ref", pairs * 64) : nullptr;
  float* mine = check ? scratch<float>("tmpl.t64.mine", pairs * 64) : nullptr;
  if (check && !inBf16) CK(cudaMemcpyAsync(ref, act, pairs * 64 * 4, cudaMemcpyDeviceToDevice, STREAM));
  if (check && inBf16) pairToF32K<<<grid, 256, 0, STREAM>>>(p64, ref, pairs);
  if (!inBf16) pairToBf16K<<<grid, 256, 0, STREAM>>>(act, p64, pairs);
  for (int blk = 0; blk < nb; ++blk) {
    const std::string B = P + "blocks." + std::to_string(blk);
    const std::string TO = B + ".triangleMultiplicationOutgoing", TI = B + ".triangleMultiplicationIncoming";
    const std::string A1 = B + ".pairAttention1", A2 = B + ".pairAttention2", TR = B + ".pairTransition";
    poison(a, cs * 64 * 2); poison(b, cs * 64 * 2);
    tmpl64::launchTin64(p64, Wh(TO + ".projection"), Wh(TO + ".gate"), W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"),
                        a, b, n, Lp, false);
    poison(pr, cs * 64 * 2);
    triContractTN(Lp, cs, 64, alpha, b, a, pr, false, 0, false, mC);            // (prod_T, as the fused 128-channel chain's)
    poison(a, cs * 64 * 2); poison(b, cs * 64 * 2);
    tmpl64::launchToutgTin64(pr, p64, W(TO + ".centerNormScale"), W(TO + ".centerNormOffset"), Wh(TO + ".outputProjection"),
                             W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"), Wh(TO + ".gatingLinear"),
                             Wh(TI + ".projection"), Wh(TI + ".gate"), W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"),
                             a, b, n, Lp);
    poison(pr, cs * 64 * 2);
    triContractTN(Lp, cs, 64, alpha, b, a, pr, false, 0, false, mC);            // (transposed planes: the natural product)
    poison(qkvg, pairs * 256 * 2); poison(bias, (size_t)4 * n * stride * 2);
    tmpl64::launchToutGin64(pr, p64, W(TI + ".centerNormScale"), W(TI + ".centerNormOffset"), Wh(TI + ".outputProjection"),
                            W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"), Wh(TI + ".gatingLinear"),
                            W(A1 + ".actNormScale"), W(A1 + ".actNormOffset"),
                            Wh(A1 + ".qProjection"), Wh(A1 + ".kProjection"), Wh(A1 + ".vProjection"), Wh(A1 + ".gatingQuery"),
                            Wh(A1 + ".pairBiasProjection"), qkvg, bias, n, Lp, stride);
    poison(gath, pairs * 64 * 2);
    if (!flashGrid2RDirect<half>(qkvg, bias, stride, nullptr, gath, n, 4, 16, (size_t)n, 0.25f, false)) {
      fprintf(stderr, "t64: no D16 attention for %d tokens\n", n); lfExit(1);
    }
    poison(qkvg, pairs * 256 * 2); poison(bias, (size_t)4 * n * stride * 2);
    tmpl64::launchGoutgGin64(gath, p64, Wh(A1 + ".outputProjection"), W(A2 + ".actNormScale"), W(A2 + ".actNormOffset"),
                             Wh(A2 + ".qProjection"), Wh(A2 + ".kProjection"), Wh(A2 + ".vProjection"), Wh(A2 + ".gatingQuery"),
                             Wh(A2 + ".pairBiasProjection"), qkvg, bias, n, stride, t.swap);
    poison(gath, pairs * 64 * 2);
    if (!flashGrid2RDirect<half>(qkvg, bias, stride, nullptr, gath, n, 4, 16, (size_t)n, 0.25f, false)) {
      fprintf(stderr, "t64: no D16 attention for %d tokens\n", n); lfExit(1);
    }
    tmpl64::launchGoutTrans64(gath, p64, Wh(A2 + ".outputProjection"), W(TR + ".inputLayerNormScale"), W(TR + ".inputLayerNormOffset"),
                              Wh(TR + ".transition1"), Wh(TR + ".transition2"), n, true);
    if (check) {
      const int factor = (int)(lenW(TR + ".transition1") / ((size_t)64 * 64 * 2));
      pairUpdates<T>(ref, t.pairMask, n, 64, B, t.swap, t.divide, factor, false);
      pairToF32K<<<grid, 256, 0, STREAM>>>(p64, mine, pairs);
      double* acc = scratch<double>("tmpl.t64.acc", 2);
      CK(cudaMemsetAsync(acc, 0, 16, STREAM));
      diffSqK<<<1024, 256, 0, STREAM>>>(mine, ref, pairs * 64, acc);
      double h[2];
      CK(cudaMemcpyAsync(h, acc, 16, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      fprintf(stderr, "t64 check: block %d rel L2 %.3e (ref rms %.4g)\n", blk, sqrt(h[0] / (h[1] > 0. ? h[1] : 1.)),
              sqrt(h[1] / ((double)pairs * 64)));
    }
  }
  if (!outBf16) pairToF32K<<<grid, 256, 0, STREAM>>>(p64, act, pairs);
}
}  // namespace t64
template <class T>
void templateEmbedding(Trunk& t, float* out) {
  int n = t.n, Cq = t.C;
  // no slot that counts (boltz2's empty ones weigh zero): the stack would add outputLinear(relu(0)) - nothing, the
  // projection has no bias - so none of its pair-sized buffers is made (8.8 GB a rank at 16,549 tokens on 8 x 40 GB,
  // past the card, for a stack that skips every pass)
  if (M.has("template.passes")) {
    int counted = 0;
    for (int k = 0; k < (int)M.meta("template.passes"); ++k) counted += M.meta("template." + std::to_string(k) + ".repeat") != 0.;
    if (!counted) return;
  }
  // (sharded: the previous pass's triangle and attention exchange buffers given back here, and this stack's own at its
  // end - kept for the next stack's (sizes alike: the 64-channel slabs and the 128-channel triangle planes) or freed
  // where a rank is short; held from the template stack to the trunk's end they were 9 GB of a 10,127-token rank's
  // 37.4 GB peak, in the MSA stack)
  // (a card short of room alone: its passes run eagerly, where a captured pass holds its buffers for its replays)
  const bool giveBack = sharded(t) && shortPair((size_t)n * n, Cq);
  // (and the trunk's z^T slab, which nothing reads in this stack: its 64-channel f32 slabs are the 128-channel bf16 one's
  // size, so the stack takes it from the pool and gives it back at its end - a slab a rank, 4.7 GB at 13,091 tokens on 8)
  const size_t zTBytes = giveBack && t.zTS ? t.zTS->bytes : 0;
  if (giveBack) { mg::release({ "sh.ta", "sh.tb", "sh.tp", "sh.bias", "sh.zT" }); t.zTS = nullptr; }
  // (a sharded pair: every pair-sized tensor here is this rank's rows, `pairs` of them from global pair hf)
  const size_t pairs = heldPairs(t), hf = heldFirst(t), allPairs = (size_t)n * n;
  const std::string P = "trunk.template.";
  int Ct = (int)M.meta(P + "channels");
  bool fused = M.flag(P + "fused");
  if (!M.has("template.passes")) {
    fprintf(stderr, "this input was exported before template passes: featurise it again with cpp/featurise/af3-featurise\n"); lfExit(1);
  }
  int passes = (int)M.meta("template.passes"), templates = (int)M.meta("template.templates");
  int width = (int)M.meta("template.featureWidth");
  bool outer = M.flag("template.outerResidual");
  if (fused && lenW(P + "aProjection") != (size_t)width * Ct) {
    fprintf(stderr, "template features are %d wide, the projection takes %zu\n", width, lenW(P + "aProjection") / Ct); lfExit(1);
  }
  // The query term, LN(pair) projected - the same for every pass. On a card short of room it is not
  // kept: each pass recomputes it into its activation in row chunks (the normalised pair is read once,
  // by the projection), which is a pair-sized tensor fewer for a LayerNorm and a narrow GEMM a pass.
  // (asked of the WHOLE pair: shortPair takes a rank's share itself - asked of the held rows, a sharded rank's stack was
  // never short of room and kept its query and LayerNorm whole, 12.4 GB of a simulated rank of 8's 13,832 tokens)
  bool tight = shortPair(allPairs, Cq);
  size_t per = tight ? std::max<size_t>(1, std::min(pairs, CHUNK / Cq)) : pairs;
  T* ln = scratch<T>("tmpl.ln", per * Cq);
  // one pass that counts (no templates, or one): its normalised activation IS the sum, scaled in place by
  // its repeat - the same products in the same order as adding it to a zeroed sum, without the sum
  int live = 0; for (int k = 0; k < passes; ++k) live += M.meta("template." + std::to_string(k) + ".repeat") != 0.;
  // with one pass the trunk's pair is read before the stack (the query) and after it (the output) and not in between: on
  // a card short of room it waits in host memory while the stack runs - parked BEFORE the activation is made, the query
  // read from the parked copy (pinned, a kernel reads it over the bus, once): made beside the pair, the f32 activation
  // was the card's limit (9,200 tokens on 40 GB: 21.7 GB of it beside the 21.7 GB pair)
  const bool parked = live == 1 && tight && out == t.pair && !sharded(t) && parkWorthIt("tmpl.pairOnCard", pairs * (size_t)(Cq + Ct) * 4);
  if (parked) { parkToHost(t.pair, pairs * Cq * (t.p16 ? 2 : 4)); out = nullptr; }
  const float* pairSrc = parked ? PARK_HOST : t.pair;
  auto queryInto = [&](float* dst) {
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(pairSrc, t.p16, r0, ln, r, Cq, P + "queryEmbeddingNormScale", P + "queryEmbeddingNormOffset");
      linear<T, float>(ln, dst + r0 * Ct, r, Cq, Ct, P + (fused ? "zProjection" : "templatePairEmbedding8"));
    }
  };
  // (opus: one pass that counts - the query projected straight into its activation in the loop, never kept and copied: 63 us a
  // pass at 522 tokens. Several: kept and copied into each. AF3_TMPL_QCOPY=1: kept and copied always)
  static const bool qCopy = getenv("AF3_TMPL_QCOPY") && atoi(getenv("AF3_TMPL_QCOPY"));
  const bool queryDirect = !tight && live == 1 && !qCopy && !sharded(t);
  float* query = tight || queryDirect ? nullptr : scratch<float>("tmpl.query", pairs * Ct);
  if (!tight && !queryDirect) queryInto(query);
  // (sharded: act and its z^T twin in shared buffers, for the stack's transposes)
  mg::Shared *actS = nullptr, *actTS = nullptr;
  if (sharded(t)) {
    const size_t slab = (size_t)sh::maxStored(n) * n * Ct * 4;
    actS = &mg::shared("sh.tz" + std::to_string(Ct), slab); actTS = &mg::shared("sh.tzT" + std::to_string(Ct), slab);
  }
  float* act = sharded(t) ? (float*)actS->local : scratch<float>("tmpl.act", pairs * Ct);
  float* actBase = act - hf * Ct;                 // (indexed by global pair)
  float* before = outer ? scratch<float>("tmpl.before", pairs * Ct) : nullptr;
  float* summed = live == 1 ? act : scratch<float>("tmpl.summed", pairs * Ct);
  half* summed16 = nullptr;          // (parked: the sum in f16, made before the pair comes home)
  if (live != 1) CK(cudaMemsetAsync(summed, 0, pairs * Ct * 4, STREAM));
  float* oh = scratch<float>("tmpl.onehot", (size_t)n * 31);
  float* rc = scratch<float>("tmpl.rc", 2 * (size_t)n * Ct); float* row = rc, *col = rc + (size_t)n * Ct;
  int nb = 0; while (M.has(P + "blocks." + std::to_string(nb) + ".pairTransition.transition1")) ++nb;
  bool reluDone = false;     // (#316: the sum already relu'd and divided)
  bool exitDone = false;     // (#656c: and projected into the pair)
  // (#656: nothing in the gate depends on the slot, so the pass's entry can know it)
  const bool want64 = !parked && t64::on<T>(t, P, nb, Ct, Cq, tight, outer);
  const bool wantPad = !want64 && !parked && tpad::on<T>(t, P, nb, Ct, Cq, tight, outer);
  for (int k = 0; k < passes; ++k) {
    std::string S = "template." + std::to_string(k) + ".";
    float repeat = (float)M.meta(S + "repeat");
    if (repeat == 0.f) continue;                // a slot weighed zero (boltz2's empty ones)
    // (#656d: the query term, the row and column terms and the cast to bf16 in one kernel where the native 64-channel
    // stack runs, the query is made per pass and the slot has no template geometry - real templates keep the old entry)
    const bool entry64 = (want64 || wantPad) && t64::entryMode() && queryDirect && !fused && !M.has(S + "distogramBin") && !hasW(P + "templateFeatureBias")
                         && t.p16 && pairSrc == t.pair && lenW(P + "templatePairEmbedding8") == (size_t)Cq * Ct;
    const bool entryChk = entry64 && want64 && t64::entryMode() == 2 && !capturingNow();
    if (entry64 && !entryChk) {}
    else if (tight || queryDirect) queryInto(act);
    else CK(cudaMemcpyAsync(act, query, pairs * Ct * 4, cudaMemcpyDeviceToDevice, STREAM));
    if (fused) {
      // the exporter's sparse rows scattered back into the dense [pairs, width] matrix, then the same projection
      int K = (int)M.meta(S + "featuresK");
      if (M.len(S + "featuresIdx") != allPairs * K) { fprintf(stderr, "%sfeatures: %zu entries, not %zu x %d\n", S.c_str(), M.len(S + "featuresIdx"), allPairs, K); lfExit(1); }
      float* dense = scratch<float>("tmpl.features", pairs * width);
      CK(cudaMemsetAsync(dense, 0, pairs * width * 4, STREAM));
      scatterRowsK<<<blocks(pairs * K), 256, 0, STREAM>>>(Idev(S + "featuresIdx") + hf * K, Fdev(S + "featuresVal") + hf * K, dense,
                                                         pairs, K, width);
      linear<float, float>(dense, act, pairs, width, Ct, P + "aProjection", false, 1.f);
    } else {
      onehotK<<<blocks((size_t)n * 31), 256, 0, STREAM>>>(Idev(S + "aatype"), oh, n, 31);   // on the device: capturable
      linear<float, float>(oh, row, n, 31, Ct, P + "templatePairEmbedding2");
      linear<float, float>(oh, col, n, 31, Ct, P + "templatePairEmbedding3");
      if (entry64 && want64) tmpl64_glue::launchEntry64<false, false>(reinterpret_cast<const zs::T*>(t.pair), W(P + "queryEmbeddingNormScale"),
                             W(P + "queryEmbeddingNormOffset"), Wh(P + "templatePairEmbedding8"), row, col, nullptr, t64::pairBuf(pairs), n, pairs);
      // (the pad: [y | y] in bf16, the size of the f32 activation it replaces, written where tpad::run expects it)
      if (entry64 && wantPad) tmpl64_glue::launchEntry64<true, false>(reinterpret_cast<const zs::T*>(t.pair), W(P + "queryEmbeddingNormScale"),
                             W(P + "queryEmbeddingNormOffset"), Wh(P + "templatePairEmbedding8"), row, col, nullptr,
                             reinterpret_cast<__nv_bfloat16*>(act), n, pairs);     // (the stream's element: OUT_DUP128)
      if (!entry64 || entryChk) addRowColumnK<<<blocks((Ct & 3) == 0 ? (pairs * (Ct >> 2)) : (pairs * Ct)), 256, 0, STREAM>>>(actBase, row, col, n, Ct, hf * Ct, (hf + pairs) * Ct);
      if (entryChk) t64::entryCheck(act, pairs);
      if (M.has(S + "distogramBin")) {
        int bins = (int)(lenW(P + "templatePairEmbedding0") / Ct);
        if (M.len(S + "distogramBin") != allPairs || (int)M.meta(S + "distogramBins") != bins) {
          fprintf(stderr, "%sdistogram: %zu pairs of %d bins, not %zu of %d\n", S.c_str(), M.len(S + "distogramBin"),
                  (int)M.meta(S + "distogramBins"), allPairs, bins); lfExit(1);
        }
        templateGeometryK<<<blocks((Ct & 3) == 0 ? (pairs * (Ct >> 2)) : (pairs * Ct)), 256, 0, STREAM>>>(actBase, Idev(S + "distogramBin"), Fdev(S + "pseudoBetaMask2d"),
          Fdev(S + "unitVector"), Fdev(S + "backboneMask2d"), W(P + "templatePairEmbedding0"), W(P + "templatePairEmbedding1"),
          W(P + "templatePairEmbedding4"), W(P + "templatePairEmbedding5"), W(P + "templatePairEmbedding6"),
          W(P + "templatePairEmbedding7"), hf + pairs, Ct, hf * Ct);
      }
    }
    // chai-1's fused projection's bias, once on the stack's input (af3-any-model FUSED_TEMPLATE_FEATURE_BIAS)
    if (hasW(P + "templateFeatureBias")) addBiasK<<<blocks(pairs * Ct), 256, 0, STREAM>>>(act, W(P + "templateFeatureBias"), pairs, Ct);
    if (outer) CK(cudaMemcpyAsync(before, act, pairs * Ct * 4, cudaMemcpyDeviceToDevice, STREAM));
    // (and a sharded rank's share: the stack holds three 64-channel f32 shares and the triangle's operand share beside
    // it - 12,350 tokens on 4 ran out here)
    const bool shareParked = live == 1 && tight && out == t.pair && sharded(t);
    if (shareParked) { parkShare(t); out = nullptr; }
    // (fable #556: the blocks through the 128-channel chain on a duplicated activation - tpad, above)
    // (#656: the blocks on the native 64-channel kernels - t64, above; it goes first where both apply)
    const bool run64 = !shareParked && want64;
    // (#656c: the fused exit under #316's conditions - one pass that counts, unmasked - into the trunk's own bf16 pair)
    const bool padRun = !run64 && !shareParked && wantPad;
    const bool exit64 = (run64 || padRun) && t64::exitMode() && live == 1 && out == t.pair && t.p16 && !(getenv("AF3_TMPL_NR") && !atoi(getenv("AF3_TMPL_NR")))
                        && !(M.flag("trunk.dialect.chaiTemplates") && (M.has(S + "coverageMask2d") || M.has(S + "pseudoBetaMask2d")))
                        && lenW(P + "outputLinear") == (size_t)Ct * Cq;
    if (t64::pathEnv()) fprintf(stderr, "template path: slot %d %s (n=%d, entry %d, exit %d)\n", k,
                                run64 ? (t64::eight() && t64::ok8(t, P) ? "t64-8b" : "t64") : padRun ? "tpad" : "old", t.n, (int)entry64, (int)exit64);
    if (run64) t64::run<T>(t, act, pairs, P, nb, entry64, exit64);
    if (padRun) tpad::run<T>(t, act, pairs, P, nb, entry64, exit64);
    for (int b = 0; b < (padRun || run64 ? 0 : nb); ++b) {
      std::string B = P + "blocks." + std::to_string(b);
      int factor = (int)(lenW(B + ".pairTransition.transition1") / ((size_t)Ct * Ct * 2));
      if (M.flag("trunk.dialect.parallelPairformer"))        // chai: its parallel pair-only iteration
        parallelPairUpdates<T>(act, t.pairMask, n, Ct, B, t.swap, t.divide, factor, { PairUpdate::TriOut, PairUpdate::TriIn,
          PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition });
      else if (sharded(t)) sh::pairUpdates<T>(*actS, actTS, "sh.tzT" + std::to_string(Ct), t.pairMask, n, Ct, B, t.swap, t.divide, factor);
      else { TIGHT_STACK = tight; pairUpdates<T>(act, t.pairMask, n, Ct, B, t.swap, t.divide, factor, tight); TIGHT_STACK = false; }
    }
    if (outer) addK<<<blocks(pairs * Ct), 256, 0, STREAM>>>(act, before, pairs * Ct);
    // in place: act is the pass's own and is written afresh by the next (one warp a row, each lane
    // reading an element before writing it)
    // (#316: one pass that counts, unmasked, its sum the activation itself - norm, repeat and relu(x / templates) at once;
    // AF3_TMPL_NR=0: the three passes)
    static const bool tmplNR = !(getenv("AF3_TMPL_NR") && !atoi(getenv("AF3_TMPL_NR")));
    const bool chaiMask = M.flag("trunk.dialect.chaiTemplates") && (M.has(S + "coverageMask2d") || M.has(S + "pseudoBetaMask2d"));
    const bool fusedNR = tmplNR && live == 1 && !parked && !tight && !sharded(t) && !chaiMask && (Ct == 64 || Ct == 128);
    if (exit64 && !fusedNR) { fprintf(stderr, "t64: the fused exit without the fused norm\n"); lfExit(1); }
    if (fusedNR) {
      const unsigned nb = (unsigned)((pairs + 7) / 8);
      const float s = 1.f / (1e-7f + templates);
      if (exit64 && run64) { t64::exitFused(t, act, pairs, P, repeat, s); exitDone = true; }
      else if (exit64) {      // (the pad's: the first copy of [y | y])
        tmpl64_glue::launchExit64<true>(reinterpret_cast<const __nv_bfloat16*>(act), W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"),
                                        Wh(P + "outputLinear"), reinterpret_cast<zs::T*>(t.pair), repeat, s, pairs);
        exitDone = true;
      }
      else if (Ct == 64) tmplNormReluK<64><<<nb, 256, 0, STREAM>>>(act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, s);
      else tmplNormReluK<128><<<nb, 256, 0, STREAM>>>(act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, s);
      reluDone = true;
      continue;     // (live == 1: the pass loop's last that counts - nothing below applies to it)
    }
    layerNorm2<float, float>(act, act, pairs, Ct, P + "outputLayerNormScale", P + "outputLayerNormOffset");
    // chai masks each template's output by template_mask_i & template_mask_j: a resolved, aligned residue both ends, the
    // CB or not and across chains (its trunk ANDs template_input_masks with token_pair_mask only) - coverageMask2d from
    // the featuriser; an export from before it carries only the pseudo-beta mask (CB both ends, same chain)
    if (M.flag("trunk.dialect.chaiTemplates") && (M.has(S + "coverageMask2d") || M.has(S + "pseudoBetaMask2d"))) {
      const std::string mask = S + (M.has(S + "coverageMask2d") ? "coverageMask2d" : "pseudoBetaMask2d");
      scaleRowsK<float><<<blocks(pairs * Ct), 256, 0, STREAM>>>(act, Fdev(mask) + hf, pairs, Ct);
    }
    const size_t pc4 = ((pairs * Ct) & 3) == 0 ? ((pairs * Ct) >> 2) : (pairs * Ct);
    if (live == 1) scaleK<<<blocks(pc4), 256, 0, STREAM>>>(act, repeat, pairs * Ct);
    else addScaledK<<<blocks(pc4), 256, 0, STREAM>>>(summed, act, repeat, pairs * Ct);
    if (parked) {
      releaseScratch({ "tri.", "trib.", "grid.", "tr.", "st." });
      // the activation (one pass: the sum itself) relu'd, divided and taken to f16 before the pair comes home - beside the
      // pair the f32 activation was the card's limit (512 bytes a pair at 7,800 tokens), the f16 one 384
      reluScaleK<<<blocks(pc4), 256, 0, STREAM>>>(summed, 1.f / (1e-7f + templates), pairs * Ct);
      summed16 = scratch<half>("tmpl.sum16", pairs * Ct);
      tmplToHalfK<<<blocks(pc4), 256, 0, STREAM>>>(summed, summed16, pairs * Ct);
      releaseScratch({ "tmpl.act" }); act = summed = nullptr;
      unparkFromHost(t.pair, pairs * Cq * (t.p16 ? 2 : 4)); out = t.pair;
    }
    if (shareParked) {    // (the stack's z^T and triangle shares first - only its activation is read from here: 16 GB of
                          //  them beside the share coming home was 0.1 GB too many a rank at 12,350 tokens on 4)
      releaseScratch({ "tri.", "trib.", "grid.", "tr.", "st." });
      mg::release({ "sh.tzT", "sh.bg", "sh.biasg" }, mg::FREE); actTS = nullptr;
      unparkShare(t); out = t.pair;
    }
  }
  // divided by every slot (not the real ones), relu, projected (parked: already, and from f16)
  if (summed16) linearIntoPair<half>(summed16, out, t.p16 && out == t.pair, 0, pairs, Ct, Cq, P + "outputLinear");
  else {
    if (!reluDone) reluScaleK<<<blocks(((pairs * Ct) & 3) == 0 ? ((pairs * Ct) >> 2) : (pairs * Ct)), 256, 0, STREAM>>>(summed, 1.f / (1e-7f + templates), pairs * Ct);
    if (!exitDone) linearIntoPair<float>(summed, out, t.p16 && out == t.pair, 0, pairs, Ct, Cq, P + "outputLinear");
  }
  if (tight) releaseScratch({ "p16." });     // (not held into the next pass's template stack, which binds there)
  if (giveBack) { mg::release({ "sh.tz", "sh.bg", "sh.biasg" }); if (zTBytes) t.zTS = &mg::shared("sh.zT", zTBytes); }
}

// ---------------------------------------------------------------- MSA stack
template <class T>
__global__ void biasRowsK(T* x, const float* b, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] = fromF<T>(toF(x[t]) + b[t % C]);
}
// lt [s][i][c] -> [i][c][s], the left operand of the shallow form's contraction (af2 has its twin)
__global__ void opmLeftToICS(const half* lt, half* out, int S, int L, int O) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * L * O) return;
  int s = (int)(t % S); size_t r = t / S; int c = (int)(r % O); int i = (int)(r / O);
  out[t] = lt[((size_t)s * L + i) * O + c];
}
constexpr int OPM_SHALLOW = 128;
// T: the projections and the contraction's inputs (f16 on the fast path, tensor cores, f32
// accumulation); the contraction's output, the mask normaliser and the residual stay f32.
#include "gopmin.cuh"
#include "msaatt8.cuh"
// (#864, claude) how many of the fused 8-bit outer product's `shift` powers of two go into its inputs, not onto its sums: those are f16 accumulators
// over all MSA rows, and on job mixtures above 1,408 tokens the last MSA block's ran past 65504 (three of three such jobs lost the trunk there; a larger
// divisor AF3_OPM_P8_DIV does nothing, it comes after the sums). Above that length one power more: at 1,024 rows the e4m3 P's 448 binds first then,
// at 1.75x the old reach. AF3_OPM8_ROOM=<k>: k more at every length
// ---------------------------------------------------------------- (fable #894) block 0's outer product, once a fold
// Block 0 reads the MSA before any block has updated it: the embedding of the rows a pass reads plus the target feature's
// projection, neither of which sees the recycled pair. Where no row is redrawn between passes (an alignment of at most
// the rows a pass reads, a single sequence, a prefix read) every pass's block-0 outer product is the same sum over the
// same rows with the same kernel: the first eager pass keeps the f32 value its epilogue adds to the pair (the kernels'
// `keep`), and the later passes add it again with the epilogue's own last step (opm0ReplayK) instead of projecting and
// contracting the rows again. The attention's LayerNorm of the same rows is kept beside it. Bytes are the full path's.
// What a kept update depends on besides the rows is the form that made it: `sig` holds the switches a fold can change
// between passes (the overflow redo's safe forms), and a pass under other switches runs the full path and, when eager,
// keeps its own. Not taken: redrawn rows (t.drawn), protenix's draw and dropout, a sharded or short-of-room pair, chai-1's
// grouped product and its MSA features (they read the recycled single), update-first models, a pair width not a multiple
// of 4, and the forms without `keep` (anything but opm8Fused3WgK, opm16Fused3WgK and the shallow form's opmAddK).
// AF3_OPM0_HOIST=0: off; =2: a line at every keep.
template <class PT>
__global__ void opm0ReplayK(float* pair, const float* __restrict__ u, size_t total4, unsigned* ovf) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total4) return;
  const size_t at = t << 2;
  const float4 v = *reinterpret_cast<const float4*>(u + at);
  if constexpr (std::is_same_v<PT, float>) {
    const float4 p4 = *reinterpret_cast<const float4*>(pair + at);
    *reinterpret_cast<float4*>(pair + at) = make_float4(p4.x + v.x, p4.y + v.y, p4.z + v.z, p4.w + v.w);
  } else if constexpr (std::is_same_v<PT, zs::T>) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = zs::up2(*reinterpret_cast<const zs::T2*>(&u2.x)), q1 = zs::up2(*reinterpret_cast<const zs::T2*>(&u2.y));
    const zs::T2 o0 = zs::pk2(q0.x + v.x, q0.y + v.y), o1 = zs::pk2(q1.x + v.z, q1.y + v.w);
    const uint2 r = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = r;
    // (the fused kernels' own check on what they store: a non-finite pair element raises the redo flag)
    if (ovf && ((zs::nonfinite2(r.x) | zs::nonfinite2(r.y)) & 0x80008000u)) atomicExch(ovf, 1u);
  } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(q0.x + v.x, q0.y + v.y), o1 = __floats2bfloat162_rn(q1.x + v.z, q1.y + v.w);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
  } else {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
    const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
    const half2 o0 = __floats2half2_rn(q0.x + v.x, q0.y + v.y), o1 = __floats2half2_rn(q1.x + v.z, q1.y + v.w);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
  }
}
// (step 2, AF3_OPM0_CHECK) sums of squares over the addend: a this pass's own, u0 the kept pass's, r the residual form's
__global__ void opm0CheckK(const float* a, const float* r, const float* u0, size_t total, double* acc) {
  const size_t at = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 8;
  if (at >= total) return;
  double sa = 0, s0 = 0, s1 = 0;
  for (size_t k = at; k < at + 256 && k < total; ++k) {
    const double x = a[k], d0 = x - (double)u0[k], d1 = x - (double)r[k];
    sa += x * x; s0 += d0 * d0; s1 += d1 * d1;
  }
  atomicAdd(acc, sa); atomicAdd(acc + 1, s0); atomicAdd(acc + 2, s1);
}
// (step 2) the left operand's rows signed: +1 a row that came, -1 one that left, 0 an unused slot
__global__ void opm0SignK(half* L, const int* sign, size_t total, int perRow) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int sg = sign[t / (unsigned)perRow];
  if (sg < 0) L[t] = __hneg(L[t]); else if (sg == 0) L[t] = __float2half(0.f);
}
// (step 2) pair += kept addend + the changed rows' contraction x 1 / normaliser - one add to the pair, as a pass's own
template <class PT>
__global__ void opm0ResAddK(float* pair, const float* __restrict__ x, const float* __restrict__ u, size_t off, size_t total4,
                            float inv, unsigned* ovf, float* out = nullptr) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total4) return;
  const size_t at = off + (t << 2);
  const float4 x4 = *reinterpret_cast<const float4*>(x + (t << 2));
  const float4 u4 = *reinterpret_cast<const float4*>(u + at);
  const float4 v = make_float4(u4.x + x4.x * inv, u4.y + x4.y * inv, u4.z + x4.z * inv, u4.w + x4.w * inv);
  if (out) { *reinterpret_cast<float4*>(out + at) = v; return; }     // (AF3_OPM0_CHECK: the addend alone, the pair untouched)
  if constexpr (std::is_same_v<PT, float>) {
    const float4 p4 = *reinterpret_cast<const float4*>(pair + at);
    *reinterpret_cast<float4*>(pair + at) = make_float4(p4.x + v.x, p4.y + v.y, p4.z + v.z, p4.w + v.w);
  } else if constexpr (std::is_same_v<PT, zs::T>) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = zs::up2(*reinterpret_cast<const zs::T2*>(&u2.x)), q1 = zs::up2(*reinterpret_cast<const zs::T2*>(&u2.y));
    const zs::T2 o0 = zs::pk2(q0.x + v.x, q0.y + v.y), o1 = zs::pk2(q1.x + v.z, q1.y + v.w);
    const uint2 r = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = r;
    if (ovf && ((zs::nonfinite2(r.x) | zs::nonfinite2(r.y)) & 0x80008000u)) atomicExch(ovf, 1u);
  } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(q0.x + v.x, q0.y + v.y), o1 = __floats2bfloat162_rn(q1.x + v.z, q1.y + v.w);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
  } else {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
    const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
    const half2 o0 = __floats2half2_rn(q0.x + v.x, q0.y + v.y), o1 = __floats2half2_rn(q1.x + v.z, q1.y + v.w);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
  }
}
namespace opm0 {
inline int env() { static const int v = getenv("AF3_OPM0_HOIST") ? atoi(getenv("AF3_OPM0_HOIST")) : 1; return v; }
inline bool usable(const Trunk& t) {
  return env() != 0 && !t.native && !t.mcOn && !sharded(t) && mg::WORLD == 1 && (t.C & 3) == 0 && !t.opm0NoRoom
         && !shortPair((size_t)t.n * t.n, t.C) && !M.flag("trunk.dialect.chaiMsaFeatures")
         && !M.flag("trunk.dialect.groupedOuterProduct");
}
// the switches a fold can change between two passes and that choose the outer product's form or its arithmetic
template <class T> inline uint32_t sig(const Trunk& t) {
  return 1u | (std::is_same_v<T, half> ? 2u : 0u) | (t.p16 ? 4u : 0u) | (fl90::PV_HACC_OFF ? 8u : 0u) | (fl90::PV_HACC_HOLD ? 16u : 0u)
         | (lfmath::allowApprox() ? 32u : 0u) | (lfmath::allowApprox2() ? 64u : 0u) | (fp8TriHopper() ? 128u : 0u)
         | (opm16Fused90::canRun3Wg() ? 256u : 0u);
}
// (step 2) a fold that REDRAWS rows: admitted once a fold, at its first block 0, by rules that hold for every pass -
//  level 2 (the later passes' sums round differently: the kept rows in the kept pass's form, the changed ones in f16);
//  the changed rows few against the rows read: a pass changes at most 2 (P - S), each one an outer product of the
//   shallow form, and the kept sum saves S of them - admitted to S / 64 (AF3_OPM0_DMAX: another bound, to 64; 0 off);
//  every cell of the pool valid: the normaliser is then the row count on every pass, the mask multiplies by one;
//  a slot draw fills nothing: every chain holds residues in every row but the query's, so each drawn row is its own;
//  the rows from the device unpack of the packed pool (the changed rows go the same way)
inline int dmax() {
  static const int v = getenv("AF3_OPM0_DMAX") ? std::min(opm0r::DMAX, std::max(0, atoi(getenv("AF3_OPM0_DMAX")))) : -1;
  return v;
}
template <class T> inline bool eligible(const Trunk& t, const std::string& pre) {
  if (!std::is_same_v<T, half> || !lfmath::allowApprox2() || !t.opm0Gpu || (t.Cm & 3) != 0) return false;
  const long long D = 2ll * (t.P - t.S);
  if (D <= 0 || D > opm0r::DMAX || (dmax() >= 0 ? D > dmax() : D * 64 > t.S)) return false;
  if (hasW(pre + ".leftProjectionBias") || hasW(pre + ".rightProjectionBias") || !M.has("batch.msaPacked")) return false;
  const int32_t* cells = M.i("batch.msaPacked");
  uint32_t all = 0x10000u;
  for (size_t k = 0, e = (size_t)t.P * t.n; k < e; ++k) all &= (uint32_t)cells[k];
  if (!all) return false;
  if (t.slot) for (size_t k = (size_t)t.slotChains; k < t.slotOcc.size(); ++k) if (!t.slotOcc[k]) return false;
  return true;
}
struct Plan { bool replay = false, keep = false; uint32_t sig = 0; };
// (step 2, 8-bit trunk) the kept plane from the 16-bit kernel: the plane is made once a fold and re-added by every later
// pass, so an e4m3 sum's rounding (6e-3 of the update, more than the changed rows are) would be frozen into ten passes;
// the f16 kernel's is 3e-4. Pass 0 adds the same plane to its pair, so all passes agree. Decided before anything is
// packed, and only where the 16-bit kernel with its keep runs and both its operands and the plane fit; not in a redo
// (the safe forms as they are). AF3_OPM0_K16=0: the plane from the 8-bit kernel
inline bool k16() { static const bool v = !(getenv("AF3_OPM0_K16") && !atoi(getenv("AF3_OPM0_K16"))); return v; }
template <class T> inline bool keep16(const Trunk& t, const std::string& pre) {
  if constexpr (!std::is_same_v<T, half>) { return false; } else {
    static const bool fuseOn = !(getenv("AF3_OPM16_FUSE") && !atoi(getenv("AF3_OPM16_FUSE")));
    if (!k16() || !fuseOn || !fp8TriHopper() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || sharded(t)) return false;
    const int n = t.n, S = t.S, Cm = t.Cm, C = t.C, O = (int)M.meta(pre + ".outerChannels");
    if (!gopm::hasPlain(Cm, O) || hasW(pre + ".leftProjectionBias") || hasW(pre + ".rightProjectionBias")) return false;
    if (!opm16Fused90::canRun(t.p16, n, S, Cm, O, C) || !opm16Fused90::canRun3Wg()) return false;
    const size_t lr16 = (size_t)((n + 7) / 8 * 8 + n) * O * ((S + 63) / 64 * 64) * sizeof(half);
    return roomFor(16 * (size_t)n * n * C * sizeof(float) + lr16, {"keep894.u", "opm.lr"});
  }
}
template <class T> inline Plan plan(Trunk& t, int k, bool updateFirst, const std::string& pre) {
  Plan p;
  if (k != 0 || updateFirst || !usable(t)) return p;
  if (t.drawn) {
    if (t.opm0Elig < 0) t.opm0Elig = eligible<T>(t, pre) ? 1 : 0;
    if (!t.opm0Elig || !t.opm0Gpu) return p;     // (opm0Gpu: this pass's draw carried its changed rows)
  }
  p.sig = sig<T>(t);
  if (t.opm0Have && t.opm0Sig == p.sig && t.opm0Rel == SCRATCH_RELEASES) { p.replay = true; return p; }
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  // (a captured pass replays its launches: it keeps nothing; nor does a fold's last pass, which no pass reads - --recycles=0)
  p.keep = capturing == cudaStreamCaptureStatusNone && t.opm0Later;
  return p;
}
// the addend's plane - taken only where SIXTEEN of it would fit with the card's usual eighth to spare (roomFor): the
// trunk's later scratch is not yet held when a first fold asks, and near a card's limit the fold must run as it did.
// Named scratch, the trunk's like every other stage's: given back before the diffusion with the rest (af3.cu), asked
// for again by the next fold from the pool's idle pages. (c942 took it from the held pool and freed it each fold: the
// fold after a first one paid the pool's growth again, +2 ms of trunk at 200 tokens and +14 at 600)
inline void begin(Trunk& t) { t.opm0Have = false; t.opm0Mode = -1; }     // (before a pass that may keep)
// (asked by the form that is about to run and can keep - the shallow one and the two 3-warpgroup kernels; a fold whose
// outer product takes another form never asks, holds no plane, and runs as before)
inline float* plane(Trunk& t) {
  const size_t bytes = (size_t)t.n * t.n * t.C * sizeof(float);
  if (roomFor(16 * bytes, {"keep894.u"})) t.opm0U = scratchNamed<float>("keep894.u", (size_t)t.n * t.n * t.C, false);
  else t.opm0U = nullptr;
  if (!t.opm0U) t.opm0NoRoom = true;
  return t.opm0U;
}
// the form that ran says that it kept its addend (outerProductMean); flag: a fused kernel's, which checks what it stores
inline void kept(Trunk& t, bool flag) {
  t.opm0Mode = 0; t.opm0Flag = flag;
  if (flag && !t.opm0Ovf) { void* a = nullptr; CK(cudaGetSymbolAddress(&a, fl90::LF_FL_PVOVF)); t.opm0Ovf = (unsigned*)a; }
}
// (step 2) the kept addend plus the changed rows' signed outer products: the LayerNorm and the stacked projection as
// the generic form's, the sign on the left operand, then the shallow form - the output projection folded into the right
// operand, one contraction with K = O x rows - and one add to the pair. `size`: the buffers and the weights' cached
// forms only, asked for by the eager pass that keeps (a captured pass may size nothing)
inline void residual(Trunk& t, const std::string& pre, bool size, float* out = nullptr) {
  const int n = t.n, D = t.opm0Dcap, Cm = t.Cm, C = t.C, O = (int)M.meta(pre + ".outerChannels");
  const size_t rows = (size_t)D * n;
  half* ln = scratchNamed<half>("keep894.rln", rows * Cm);
  half* lr = scratchNamed<half>("keep894.rlr", 2 * rows * O);
  half* L = lr; half* R = lr + rows * O;
  half* Tc = scratchNamed<half>("keep894.rT", (size_t)O * rows * C);
  half* LtBuf = D > 1 ? scratchNamed<half>("keep894.rLt", rows * O) : nullptr;
  const int K = O * D;
  const int Bi = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * C)));
  float* X = scratchNamed<float>("keep894.rX", (size_t)Bi * n * C);
  const std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                             {pre + ".rightProjection", Cm * O, false}});
  const half* Wp = Wh(w);
  const half* Wo = Wh(pre + ".outputW");            // [O*O][C]
  const float* lnS = W(pre + ".layerNormInputScale"); const float* lnO = W(pre + ".layerNormInputOffset");
  (void)lnS; (void)lnO;
  if (size) return;
  const float one = 1.f, zero = 0.f;
  layerNorm2<float, half>(t.opm0ResMsa, ln, rows, Cm, pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, O, (int)rows, Cm, &one, Wp, CUDA_R_16F, O, (long long)Cm * O,
                                ln, CUDA_R_16F, Cm, 0, &zero, lr, CUDA_R_16F, O, (long long)rows * O, 2,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  opm0SignK<<<blocks(rows * O), 256, 0, STREAM>>>(L, t.opm0ResIdx + D, rows * O, n * O);
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)rows, O, &one, Wo, CUDA_R_16F, C, (long long)O * C,
                                R, CUDA_R_16F, O, 0, &zero, Tc, CUDA_R_16F, C, (long long)rows * C, O,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  const half* Lt = L;
  if (D > 1) { opmLeftToICS<<<blocks(rows * O), 256, 0, STREAM>>>(L, LtBuf, D, n, O); Lt = LtBuf; }
  // (every cell valid: the normaliser is the row count - opmAddK's two bias placements, the bias itself in the kept addend)
  const int opm0S = t.Sfull > 0 ? t.Sfull : t.S;
  const float inv = 1.f / (M.flag("trunk.dialect.opmBiasAfterNorm") ? fmaxf((float)opm0S, 1.f) : 1e-3f + (float)opm0S);
  if (t.opm0Flag && !out) fl90::PV_HACC_USED = true;     // (as the fused kernels' launchers: the redo is armed)
  for (int i0 = 0; i0 < n; i0 += Bi) {
    const int bi = std::min(Bi, n - i0);
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n * C, bi, K, &one, Tc, CUDA_R_16F, n * C, Lt + (size_t)i0 * K,
                    CUDA_R_16F, K, &zero, X, CUDA_R_32F, n * C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const size_t total4 = (size_t)bi * n * (size_t)(C >> 2);
    WITH_PT(t.p16, opm0ResAddK<PT><<<blocks(total4), 256, 0, STREAM>>>(pairBase(t), X, t.opm0U, (size_t)i0 * n * C, total4, inv,
                                                                        t.opm0Flag && !out ? t.opm0Ovf : nullptr, out));
  }
}
// AF3_OPM0_CHECK=1, a diagnostic for eager passes (run with --stages: no pass is captured): a pass that would take the
// residual form runs its own outer product instead, keeping its addend A, and prints how far A is from the kept pass's
// K and from the residual form's R = K + changed rows. |A-R| / |A-K| far below 1 says the changed rows are the right
// ones with the right signs (16-bit: f16 operands in both; 8-bit: A's e4m3 operands round the whole sum anew, so there
// the ratio measures that rounding, not the rows). The fold's values are those of the form switched off
inline void checkBefore(Trunk& t, const std::string& pre) {
  const size_t cnt = (size_t)t.n * t.n * t.C;
  float* r = scratchNamed<float>("keep894.chkR", cnt); float* u0 = scratchNamed<float>("keep894.chkU", cnt);
  residual(t, pre, false, r);
  CK(cudaMemcpyAsync(u0, t.opm0U, cnt * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
}
inline void checkAfter(Trunk& t) {
  const size_t cnt = (size_t)t.n * t.n * t.C;
  float* r = scratchNamed<float>("keep894.chkR", cnt); float* u0 = scratchNamed<float>("keep894.chkU", cnt);
  double* acc = scratchNamed<double>("keep894.chkA", 3);
  CK(cudaMemsetAsync(acc, 0, 3 * sizeof(double), STREAM));
  opm0CheckK<<<blocks((cnt + 255) >> 8), 256, 0, STREAM>>>(t.opm0U, r, u0, cnt, acc);
  CK(cudaMemcpyAsync(t.opm0U, u0, cnt * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));     // (the kept pass's addend back)
  double h[3]; CK(cudaMemcpyAsync(h, acc, sizeof h, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  int came = 0, left = 0;
  { size_t a = 0, b = 0; const std::vector<int>& c = t.opm0Cur; const std::vector<int>& k = t.opm0Rows;
    while (a < c.size() || b < k.size()) {
      if (b == k.size() || (a < c.size() && c[a] < k[b])) { ++came; ++a; } else if (a == c.size() || k[b] < c[a]) { ++left; ++b; } else { ++a; ++b; }
    } }
  fprintf(stderr, "AF3_OPM0_CHECK pass %d: rows came %d left %d (query %s, kept pass %s)  |A-K|/|A| %.3e  |A-R|/|A| %.3e  |A-R|/|A-K| %.4f\n",
          t.pass - 1, came, left, !t.opm0Cur.empty() && t.opm0Cur[0] == 0 ? "in" : "out", !t.opm0Rows.empty() && t.opm0Rows[0] == 0 ? "in" : "out",
          std::sqrt(h[1] / h[0]), std::sqrt(h[2] / h[0]), h[1] > 0 ? std::sqrt(h[2] / h[1]) : 0.0);
}
// (step 2) the changed rows' buffers, sized for 2 (P - S) rows by the pass that keeps; false: no room, the fold as before
inline bool residualSetup(Trunk& t, const std::string& pre) {
  const int D = 2 * (t.P - t.S); const size_t cells = (size_t)D * t.n;
  t.opm0Dcap = 0;
  // (the embedding, the operands - O x C halves a cell the largest - and the contraction's chunk, twice over)
  if (!roomFor(2 * ((size_t)D * t.n * ((size_t)t.Cm * 8 + (size_t)40 * t.C * 2) + (size_t)CHUNK * sizeof(float)))) return false;
  t.opm0ResIdx = scratchNamed<int>("keep894.ri", (size_t)2 * D + 1, false);
  t.opm0ResCodes = scratchNamed<int>("keep894.rc", cells, false);
  t.opm0ResDel = scratchNamed<float>("keep894.rd", cells, false);
  t.opm0ResMask = scratchNamed<float>("keep894.rm", cells, false);
  t.opm0ResPaired = scratchNamed<int>("keep894.rp", cells, false);
  t.opm0ResMsa = scratchNamed<float>("keep894.rx", cells * t.Cm, false);
  if (!t.opm0ResIdx || !t.opm0ResCodes || !t.opm0ResDel || !t.opm0ResMask || !t.opm0ResPaired || !t.opm0ResMsa) return false;
  t.opm0ResPq = (M.flag("trunk.dialect.msaPairedQueryRow") || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1)) ? 1 : 0;
  t.opm0Dcap = D;
  residual(t, pre, true);
  t.opm0Rows = t.opm0Cur;
  return true;
}
template <class T> inline void done(Trunk& t, uint32_t sg, const T* lnAtt, const std::string& pre) {
  if (t.opm0Mode < 0) return;          // (a form without keep ran, or the plane had no room)
  t.opm0LnHave = false; t.opm0LnGiven = lnAtt != nullptr; t.opm0Dcap = 0;
  if (t.drawn) {
    if (!residualSetup(t, pre)) { t.opm0NoRoom = true; return; }
    lnAtt = nullptr;                   // (the rows change: the attention's LayerNorm is each pass's own)
  }
  if (lnAtt) {
    const size_t count = (size_t)t.S * t.n * t.Cm;
    T* ln = scratchNamed<T>("keep894.ln", count, false);
    if (!ln) { t.opm0NoRoom = true; return; }     // (no room for the LayerNorm's copy: this fold as before)
    CK(cudaMemcpyAsync(ln, lnAtt, count * sizeof(T), cudaMemcpyDeviceToDevice, STREAM));
    t.opm0Ln = ln; t.opm0LnHave = true;
  }
  t.opm0Sig = sg; t.opm0Rel = SCRATCH_RELEASES; t.opm0Have = true;
  t.opm0K16Kept = t.opm0K16;
  if (env() == 2) fprintf(stderr, "AF3_OPM0_HOIST: kept block 0's outer product (%s form, %.1f MB%s), n %d S %d, pool %d, changed rows <= %d\n",
                          t.opm0Flag ? (t.opm0K16 ? "fused, the 16-bit kernel in an 8-bit trunk" : "fused") : "shallow", (size_t)t.n * t.n * t.C * 4 / 1e6, t.opm0LnHave ? " + LayerNorm" : "", t.n, t.S,
                          t.P, t.opm0Dcap);
}
inline void replay(Trunk& t) {
  const size_t total4 = (size_t)t.n * t.n * (size_t)(t.C >> 2);
  if (t.opm0Flag) fl90::PV_HACC_USED = true;     // (as the fused kernels' launchers: the redo is armed)
  WITH_PT(t.p16, opm0ReplayK<PT><<<blocks(total4), 256, 0, STREAM>>>(pairBase(t), t.opm0U, total4, t.opm0Flag ? t.opm0Ovf : nullptr));
}
inline void reset(Trunk& t) {
  t.opm0Have = false; t.opm0NoRoom = false; t.opm0Dcap = 0; t.opm0Elig = -1;
  for (int& c : t.opm0Cnt) c = 0;
  t.opm0Last = -1; t.opm0Changed = 0; t.opm0K16 = false; t.opm0K16Kept = false; t.opm0Ring = 0;
}
inline void count(Trunk& t, int form) { ++t.opm0Cnt[form]; t.opm0Last = form; }
// AF3_OPM0_HOIST=2: one line a fold - what block 0's outer product was in each of its passes (a replayed graph repeats
// the captured pass's form), so a gate can see that the form it means to test ran
inline void report(const Trunk& t, int passes) {
  if (env() != 2 || t.opm0Last < 0) return;
  int c[4] = {t.opm0Cnt[0], t.opm0Cnt[1], t.opm0Cnt[2], t.opm0Cnt[3]};
  const int host = c[0] + c[1] + c[2] + c[3];
  if (passes > host) c[t.opm0Last] += passes - host;
  fprintf(stderr, "AF3_OPM0_HOIST: block 0's outer product in %d passes: own %d, own and kept %d, kept re-added %d, kept + changed rows %d"
                  " (%d rows changed in all; pool %d, read %d)%s\n", passes, c[0], c[1], c[2], c[3], t.opm0Changed, t.P, t.S,
          t.opm0K16Kept ? "; the kept plane from the 16-bit kernel" : "");
}     // (before every first pass: a fold, a seed, a redo)
inline void pass(Trunk& t, int pass, int lastPass) { if (pass == 0) reset(t); t.opm0Later = pass < lastPass; }
}  // namespace opm0
namespace msaLate {
inline float* maskForLate(const Trunk& t) {
  const int Slate = t.msaLateS, keep = t.msaLateKeep;
  if (!t.msaLateActive || (!identity() && t.msaLateSqrtQ == 1.f)) return t.msaMask;
  float* m = scratch<float>("msalate.mask", (size_t)Slate * t.n);
  CK(cudaMemcpyAsync(m, t.msaMask, (size_t)Slate * t.n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  if (keep < Slate) {
    const size_t cnt = (size_t)(Slate - keep) * t.n;
    scaleK<<<blocks((cnt & 3) == 0 ? (cnt >> 2) : cnt), 256, 0, STREAM>>>(m + (size_t)keep * t.n, t.msaLateSqrtQ, cnt);
  }
  return m;
}
}  // namespace msaLate
inline int opm8Room(int n) {
  static const int env = getenv("AF3_OPM8_ROOM") ? std::min(30, std::max(0, atoi(getenv("AF3_OPM8_ROOM")))) : -1;
  if (env >= 0) return env;
  if (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) return 16;
  return n > 1408 ? 1 : 0;
}
inline int opm8Extra(int shift, int n) {
  const bool approx2Room = lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  const int cap = (shift > 0 && (getenv("AF3_OPM8_ROOM") || approx2Room)) ? (shift + 16) : shift;
  return std::min(cap, std::max(0, shift - 5) + opm8Room(n));
}
template <class T>
void outerProductMean(Trunk& t, const std::string& pre, T* lnGiven = nullptr,
                      T* lnAttOut = nullptr, const std::string& attLnScale = "", const std::string& attLnOffset = "",
                      bool keep0 = false) {     // (fable #894: block 0's addend kept by the forms that can - opm0, above)
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  const int Sshift = (t.msaLateActive && t.msaLateSqrtQ > 1.f && S == t.msaLateS) ? t.Sfull : S;
  const int qlo = sharded(t) ? t.shardLo : 0, qhi = sharded(t) ? t.shardLo + t.shardRows : n;   // (the rows written)
  int O = (int)M.meta(pre + ".outerChannels");
  size_t rows = (size_t)S * n;
  // the LayerNorm and the two projections a block of rows at a time where the whole LayerNorm would not fit beside the
  // rest at the most rows a pass reads (Mol-1: 16,383 rows x 1,456 tokens x 192 channels, 9 GB) - each row's own
  // arithmetic, the same values either way; L and R stay whole, the contraction over the rows needs them
  // (asked with the contraction's own buffers below counted too: taken whole while they still had to come, Mol-1's 8.1 GB
  // LayerNorm left its 3.8 GB opm.Pt short on a 40 GB A100)
  const size_t perPlan = (size_t)n * O * O;
  const size_t biPlan = std::max<size_t>(1, std::min<size_t>((size_t)n, (size_t)CHUNK / perPlan));
  const size_t contractBytes = 2 * biPlan * perPlan * sizeof(T) + biPlan * (size_t)n * C * sizeof(float);
  const bool lnBlocked = !lnGiven && !roomFor((size_t)t.Smax * n * Cm * sizeof(T) + 2 * (size_t)t.Smax * n * O * sizeof(T)
                                              + contractBytes, {"opm.ln", "opm.lr", "opm.Pt", "opm.Pp", "opm.X"});
  const size_t brows = lnBlocked ? std::max<size_t>(n, std::min(rows, (size_t)CHUNK / Cm / n * n)) : rows;
  // (Hopper FP8 e4m3 OPM: gopm::inK8 fuses LN + L/R proj + mask + transpose + e4m3 quant directly into
  // [n*O][Sp] for fp8GemmTN; AF3_OPM8=0 keeps the f16 path)
  bool opm8 = false;
  bool opm8Fused = false;
  int Sp8 = 0, nPad8_8 = 0;
  opmOut90::E8W opmW8{ nullptr, nullptr };
  static const bool opmP8Env = !(getenv("AF3_OPM_P8") && !atoi(getenv("AF3_OPM_P8")));
  if constexpr (std::is_same_v<T, half>) {
    static const bool opm8On = fp8TriHopper() && !(getenv("AF3_OPM8") && !atoi(getenv("AF3_OPM8")));
    opm8 = opm8On && !(keep0 && t.opm0K16) && S > OPM_SHALLOW && !hasW(pre + ".leftProjectionBias") && gopm::hasPlain8(Cm, O, lnGiven != nullptr);
    // (pad contracted MSA length to 64: avoids cuBLASLt FP8 kernel drop on non-64-multiple k, RTXPRO6000 d21e53f; AF3_OPM8_PAD=16 off)
    static const int pad8 = [] { const int v = getenv("AF3_OPM8_PAD") ? atoi(getenv("AF3_OPM8_PAD")) : 64; return (v > 0 && v % 16 == 0) ? v : 64; }();   // (a positive multiple of 16: the 16-byte row stores)
    if (opm8) Sp8 = (S + pad8 - 1) / pad8 * pad8;
    if (opm8 && opmP8Env && !lnGiven && !sharded(t) && !hasW(pre + ".rightProjectionBias")
        && opmOut90::canRun(t.p16, n, O, C) && opm16Fused90::canRun8(t.p16, n, S, Cm, O, C)) {
      const int spF = ((S + 127) / 128) * 128;
      const int npF = ((n + 7) / 8) * 8;
      if (roomFor((size_t)(npF + n) * O * spF, {"opm.lr8"})) {
        opmOut90::E8W trialW = opmOut90::e8Weight(Wh(pre + ".outputW"));
        if (trialW.w != nullptr) {
          opmW8 = trialW;
          opm8Fused = true;
          Sp8 = spF;
          nPad8_8 = npF;
        }
      }
    }
  }
  // (64 MSA channels to 32 + 32, f16: the LayerNorm, the stacked projection and the mask in one kernel - gopmin.cuh)
  bool fusedIn = false;
  bool opm16Fused = false;
  int Sp16 = 0, nPad8 = 0;
  if constexpr (std::is_same_v<T, half>) {
    static const bool opm16FuseOn = !(getenv("AF3_OPM16_FUSE") && !atoi(getenv("AF3_OPM16_FUSE")));
    fusedIn = !opm8 && !lnGiven && gopm::hasPlain(Cm, O) && !hasW(pre + ".leftProjectionBias");
    if (fusedIn && opm16FuseOn && !sharded(t) && !hasW(pre + ".rightProjectionBias")
        && opm16Fused90::canRun(t.p16, n, S, Cm, O, C)) {
      Sp16 = ((S + 63) / 64) * 64;
      nPad8 = ((n + 7) / 8) * 8;
      const size_t lr16Bytes = (size_t)(nPad8 + n) * O * Sp16 * sizeof(half);
      if (roomFor(lr16Bytes, {"opm.lr"})) opm16Fused = true;
    }
  }
  T* ln = (lnGiven || fusedIn || opm8) ? lnGiven : scratch<T>("opm.ln", brows * Cm);
  uint8_t* Lt8 = nullptr; uint8_t* Rt8 = nullptr;
  T* lr = opm8 ? nullptr : scratch<T>("opm.lr", opm16Fused ? ((size_t)(nPad8 + n) * O * Sp16) : (2 * rows * O));
  T* L = lr; T* R = lr ? (opm16Fused ? (lr + (size_t)nPad8 * O * Sp16) : (lr + rows * O)) : nullptr;
  if (opm8) {
    if constexpr (std::is_same_v<T, half>) {
      uint8_t* lr8 = scratch<uint8_t>("opm.lr8", opm8Fused ? ((size_t)(nPad8_8 + n) * O * Sp8) : ((size_t)2 * n * O * Sp8));
      Lt8 = lr8; Rt8 = lr8 + (size_t)(opm8Fused ? nPad8_8 : n) * O * Sp8;
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      if (opm8Fused) {
        const int shift = (Sshift > 32) ? (int)std::ceil(std::log2((double)Sshift / 32)) : 0;
        const int extra = opm8Extra(shift, n);
        const int shL = extra / 2, shR = extra - shL;
        const float scL = std::ldexp(1.f, -shL), scR = std::ldexp(1.f, -shR);
        gopm::runPlain8Trans(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                             Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, Lt8, Rt8, S, Sp8, n, nPad8_8, scL, scR,
                             lnAttOut, lnAttOut ? W(attLnScale) : nullptr, lnAttOut ? W(attLnOffset) : nullptr);
      } else {
        gopm::runPlain8(t.msa, lnGiven,
                        lnGiven ? nullptr : W(pre + ".layerNormInputScale"),
                        lnGiven ? nullptr : W(pre + ".layerNormInputOffset"),
                        Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, Lt8, Rt8, S, Sp8, n, Cm, 4.f,
                        lnGiven ? nullptr : lnAttOut, (lnAttOut && !lnGiven) ? W(attLnScale) : nullptr,
                        (lnAttOut && !lnGiven) ? W(attLnOffset) : nullptr);
      }
    }
  } else if (fusedIn) {
    if constexpr (std::is_same_v<T, half>) {
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      static const bool opm16FuseOn = !(getenv("AF3_OPM16_FUSE") && !atoi(getenv("AF3_OPM16_FUSE")));
      if (opm16Fused) {
        const bool opm3Wg = opm16Fused90::canRun3Wg();
        float scL = 1.f, scR = 1.f;
        int shL = 0, shR = 0;
        if (opm3Wg) {
          const int shift = (Sshift > 32) ? (int)std::ceil(std::log2((double)Sshift / 32)) : 0;
          shL = shift / 2; shR = shift - shL;
          scL = std::ldexp(1.f, -shL); scR = std::ldexp(1.f, -shR);
        }
        static const bool opm16Mid5Env = !(getenv("AF3_OPM16_MID5") && !atoi(getenv("AF3_OPM16_MID5")));
        static const int opm16FxqE = getenv("AF3_OPM16_FXQ_E") ? std::clamp(atoi(getenv("AF3_OPM16_FXQ_E")), 0, 10) : 9;
        const bool opmMid5 = opm3Wg && opm16Mid5Env && n >= rnd16Min() && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        auto mkFxqC = [](int eEff) -> uint32_t {
          const int be = std::clamp(eEff + 15, 1, 30);
          const uint32_t ch = ((uint32_t)be << 10) | 0x200u;
          return ch | (ch << 16);
        };
        const uint32_t fxqL = (opmMid5 && opm16FxqE > 0) ? mkFxqC(opm16FxqE - shL) : 0u;
        const uint32_t fxqR = (opmMid5 && opm16FxqE > 0) ? mkFxqC(opm16FxqE - shR) : 0u;
        gopm::runPlain16Trans(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                              lnAttOut, lnAttOut ? W(attLnScale) : nullptr, lnAttOut ? W(attLnOffset) : nullptr,
                              Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, L, R, S, Sp16, n, nPad8, scL, scR, opmMid5, fxqL, fxqR);
      } else if (opm16FuseOn) {
        gopm::runPlainDual(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                           lnAttOut, lnAttOut ? W(attLnScale) : nullptr, lnAttOut ? W(attLnOffset) : nullptr,
                           Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, L, R, rows);
      } else {
        gopm::runPlain(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"), Wh(w), Wh(w) + (size_t)Cm * O,
                       t.msaMask, L, R, rows);
      }
    }
  } else {
    std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                         {pre + ".rightProjection", Cm * O, false}});
    const void* Wp; if constexpr (std::is_same_v<T, float>) Wp = W(w); else Wp = Wh(w);
    const float one = 1.f, zero = 0.f;
    for (size_t r0 = 0; r0 < rows; r0 += brows) {
      const size_t cr = std::min(brows, rows - r0);
      const T* lnc = lnGiven ? lnGiven + r0 * Cm : ln;
      if (!lnGiven) layerNorm2<float, T>(t.msa + r0 * Cm, ln, cr, Cm, pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, O, (int)cr, Cm, &one, Wp, cudaType<T>(), O,
         (long long)Cm * O, lnc, cudaType<T>(), Cm, 0, &zero, lr + r0 * O, cudaType<T>(), O, (long long)rows * O, 2,
         CUBLAS_COMPUTE_32F, std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  }
  if (!opm8 && hasW(pre + ".leftProjectionBias")) {      // rosettafold3's biased projections, before the mask
    biasRowsK<T><<<blocks(rows * O), 256, 0, STREAM>>>(L, W(pre + ".leftProjectionBias"), rows, O);
    biasRowsK<T><<<blocks(rows * O), 256, 0, STREAM>>>(R, W(pre + ".rightProjectionBias"), rows, O);
  }
  if (!opm8 && !fusedIn) scaleRows<T>(L, t.msaMask, rows, O, R);
  // norm[i][j] = sum_s mask[s][i] mask[s][j], on TF32 Tensor Cores: they accumulate in f32, exact for integer sums
  // <= 2^24, and msaMask is binary. Made by each call, which alone reads it. (A per-pass cache across the MSA blocks,
  // e5b713ee, held it in general scratch between them: past SHARED_MIN - 32 MiB, n >= 2,897 - its slot was shared with
  // tri. / grid. / tr. and written over by the pair updates between two blocks, and blocks 1-3 divided the outer product
  // by whatever it held: 3,072-token folds on the ordinary paths collapsed, pLDDT 82-86 -> 55 and pTM 0.31 -> 0.71, some
  // with NaN coordinates; and the slot outlived its job in a resident server. It saved three n x n x S GEMMs a pass,
  // ~0.4 ms a 1,400-token fold. AF3_MSA_CSE=0: the f32 SGEMM)
  float* norm = scratch<float>("opm.norm", (size_t)n * n);
  const float one = 1.f, zero = 0.f;
  static const bool msaCseOn = !(getenv("AF3_MSA_CSE") && !atoi(getenv("AF3_MSA_CSE")));
  if (msaCseOn && ccMajor() >= 8) {
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, n, S, &one, t.msaMask, CUDA_R_32F, n,
                    t.msaMask, CUDA_R_32F, n, &zero, norm, CUDA_R_32F, n,
                    CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  } else {
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, n, n, S, &one, t.msaMask, n, t.msaMask, n, &zero, norm, n));
  }
  bool after = M.flag("trunk.dialect.opmBiasAfterNorm");
  // a shallow alignment (a single sequence, a few rows): the output projection folded into the right operand
  // first, then one contraction with K = O x S - af2's outerProductMean has the measurement (whole AF2
  // fold at 500 residues 18% faster on one row, the forms crossing between 128 and 256 rows)
  if constexpr (std::is_same_v<T, half>) {
    // (fable #748: !opm16Fused - the fused 16-bit form may now take 33..128 rows at level 2, and it wrote L / R transposed and
    //  padded; this branch reads the plain [S][n][O] layout. One predicate for the producer above and this reader)
    if (S <= OPM_SHALLOW && !opm16Fused) {
      const half* Wo = Wh(pre + ".outputW");            // [O*O][C]: a c's rows contiguous
      half* Tc = scratch<half>("opm.T", (size_t)O * rows * C);
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)rows, O, &one, Wo, CUDA_R_16F, C, (long long)O * C,
                                    R, CUDA_R_16F, O, 0, &zero, Tc, CUDA_R_16F, C, (long long)rows * C, O,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const half* Lt = L;
      if (S > 1) {
        half* LtBuf = scratch<half>("opm.Lt", rows * O);
        opmLeftToICS<<<blocks(rows * O), 256, 0, STREAM>>>(L, LtBuf, S, n, O);
        Lt = LtBuf;
      }
      int K = O * S;
      int Bi = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * C)));
      float* X = scratch<float>("opm.X", (size_t)Bi * n * C);
      float* keep = keep0 ? opm0::plane(t) : nullptr;
      for (int i0 = qlo; i0 < qhi; i0 += Bi) {                 // (a sharded pair: its held rows)
        int bi = std::min(Bi, qhi - i0);
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n * C, bi, K, &one, Tc, CUDA_R_16F, n * C, Lt + (size_t)i0 * K,
                        CUDA_R_16F, K, &zero, X, CUDA_R_32F, n * C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        WITH_PT(t.p16, opmAddK<PT><<<blocks((C & 3) == 0 ? ((size_t)bi * n * (C >> 2)) : ((size_t)bi * n * C)), 256, 0, STREAM>>>(pairBase(t), X, W(pre + ".outputB"), norm, i0, bi, n, C, after, 1.f, 0.f, keep));
      }
      if (keep) opm0::kept(t, false);
      return;
    }
  }
  // in blocks of query rows i: P[(i,c),(j,e)] = sum_s L[s,i,c] R[s,j,e]
  if constexpr (std::is_same_v<T, half>) {
    if (opm8Fused) {
      const int shift = (Sshift > 32) ? (int)std::ceil(std::log2((double)Sshift / 32)) : 0;
      const int extra = opm8Extra(shift, n);
      static const float pDiv = [] {
        const float v = getenv("AF3_OPM_P8_DIV") ? (float)atof(getenv("AF3_OPM_P8_DIV")) : 8.f;
        return std::isfinite(v) && v > 0.f ? v : 8.f;
      }();
      const float pScale = std::ldexp(1.f, -(shift - extra)) / pDiv;
      const float up = std::ldexp(1.f, shift) * pDiv;
      static LF_TLS unsigned* ovf = nullptr;
      if (!ovf) { void* a = nullptr; CK(cudaGetSymbolAddress(&a, fl90::LF_FL_PVOVF)); ovf = (unsigned*)a; }
      float* keep = keep0 ? opm0::plane(t) : nullptr;
      opm16Fused90::run8(Lt8, Rt8, opmW8, W(pre + ".outputB"), norm, pairBase(t), n, nPad8_8, Sp8, pScale, up, after, ovf, keep);
      if (keep) opm0::kept(t, true);
      return;
    }
    if (opm16Fused) {
      const int shift = (Sshift > 32) ? (int)std::ceil(std::log2((double)Sshift / 32)) : 0;
      const float down = std::ldexp(1.f, -shift), up = std::ldexp(1.f, shift);
      if (opm16Fused90::canRun3Wg()) {
        float* keep = keep0 ? opm0::plane(t) : nullptr;
        opm16Fused90::run3Wg(L, R, Wh(pre + ".outputW"), W(pre + ".outputB"), norm, pairBase(t), n, nPad8, Sp16, up, after, keep);
        if (keep) opm0::kept(t, true);
      } else
        opm16Fused90::run(L, R, Wh(pre + ".outputW"), W(pre + ".outputB"), norm, pairBase(t), n, nPad8, Sp16, down, up, after);
      return;
    }
  }
  size_t per = (size_t)n * O * O;
  bool fusedOut90 = false;
  if constexpr (std::is_same_v<T, half>) fusedOut90 = !sharded(t) && opmOut90::canRun(t.p16, n, O, C);
  if constexpr (std::is_same_v<T, half>)
    if (opm8 && fusedOut90 && opmP8Env && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)
      opmW8 = opmOut90::e8Weight(Wh(pre + ".outputW"));
  // (the redo is armed by the launch below - PV_HACC_USED - and refused where the driver can't redo: PV_HACC_HOLD, ChatGPT 10:18)
  const bool opmP8 = opmW8.w != nullptr;
  size_t chunkLim = fusedOut90 ? (size_t)CHUNK * 2 : (size_t)CHUNK;
  // (claude #570, ChatGPT's: the e4m3 P is one byte an element, so the same 256 MiB holds twice the rows - and the
  // rows are dealt evenly over the chunks (a 1,400-token block ran 15 chunks of 93 rows and one of 5); AF3_OPM_P8_CHUNK=0 off)
  static const bool p8Chunk = !(getenv("AF3_OPM_P8_CHUNK") && !atoi(getenv("AF3_OPM_P8_CHUNK")));
  const bool p8c = opmP8 && p8Chunk;
  const size_t pElem = p8c ? 1 : sizeof(T);
  if (p8c) chunkLim = (size_t)CHUNK * 4;
  int Bi = (int)std::max<size_t>(1, std::min<size_t>((size_t)(qhi - qlo), chunkLim / per));
  if (fusedOut90 && Bi > (int)std::max<size_t>(1, (size_t)CHUNK * (p8c ? 2 : 1) / per) && !roomFor((size_t)Bi * per * pElem, {"opm.Pt"}))
    Bi = (int)std::max<size_t>(1, std::min<size_t>((size_t)(qhi - qlo), (size_t)CHUNK * (p8c ? 2 : 1) / per));
  if (p8c) {
    const int rowsQ = qhi - qlo, chunks = (rowsQ + Bi - 1) / Bi;
    Bi = std::min(Bi, ((rowsQ + chunks - 1) / chunks + 7) / 8 * 8);
  }
  T* P = scratch<T>("opm.Pt", p8c ? ((size_t)Bi * per + 1) / 2 : (size_t)Bi * per);     // in T: the permute rounded it to T anyway
  T* Pp = fusedOut90 ? nullptr : scratch<T>("opm.Pp", (size_t)Bi * per);
  float* X = fusedOut90 ? nullptr : scratch<float>("opm.X", (size_t)Bi * n * C);
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  // 🔴 THE SUM OVER ROWS IS HELD IN T BEFORE THE NORMALISER DIVIDES IT, and in f16 past ~4,700 rows of protenix2's
  // 128-channel MSA it passed 65504: one token's sums went inf, its pair row NaN, and every row's attention to it NaN in
  // the next block (8S83, 5,000 rows). openbind0's last MSA block gets there at 1024 rows. So the contraction is
  // scaled down by the power of two that holds it at 32 rows' magnitude, and its f32 projection back up.
  const int shift = (std::is_same_v<T, half> && Sshift > 32) ? (int)std::ceil(std::log2((double)Sshift / 32)) : 0;
  const float down = std::ldexp(1.f, -shift), up = std::ldexp(1.f, shift);
  for (int i0 = qlo; i0 < qhi; i0 += Bi) {
    int bi = std::min(Bi, qhi - i0);
    // row-major P (bi*O x n*O) = L_blk^T R where L_blk is [S][bi*O] with row stride n*O.
    // col-major: P^T (n*O x bi*O) = R^T(op N on R as (n*O x S), ld n*O) * L_blk (op T)
    if constexpr (std::is_same_v<T, half>) {
      // (claude, AF3_OPM_P8 - 8-bit --approx: P written e4m3 at 1/8 of the f16 P's scale (|P| at that scale was <= 662 over
      // Bench7 200..1400, 83 after the 1/8: e4m3's 448 has 5x room, its normal floor 2^-6 holds all but ~1e-6 of P's energy),
      // the projection on e4m3 weights at a power of two (opmOut90::e8Weight): half the bytes of P and of W. cuBLASLt
      // saturates an e4m3 D silently, so opmOut90E8K reads the GEMM's pre-quantization |max| and over 448 raises the redo
      // flag (the group runs again with this off). AF3_OPM_P8=0: the f16 P)
      if (opmP8) {
        static const float pDiv = [] {     // (diag: AF3_OPM_P8_DIV=1 forces the 200-token fold over 448)
          const float v = getenv("AF3_OPM_P8_DIV") ? (float)atof(getenv("AF3_OPM_P8_DIV")) : 8.f;
          return std::isfinite(v) && v > 0.f ? v : 8.f;
        }();
        fp8GemmTN(n * O, bi * O, Sp8, down * (1.f / 16.f) / pDiv, Rt8, Sp8, 0, Lt8 + (size_t)i0 * O * Sp8, Sp8, 0, P, n * O, 0, 1, CUDA_R_8F_E4M3, 0.f, 2);
        static LF_TLS unsigned* ovf = nullptr;      // (a device's own symbol: LF_TLS, a thread a GPU)
        if (!ovf) { void* a = nullptr; CK(cudaGetSymbolAddress(&a, fl90::LF_FL_PVOVF)); ovf = (unsigned*)a; }
        fl90::PV_HACC_USED = true;
        opmOut90::runE8(reinterpret_cast<const uint8_t*>(P), opmW8, W(pre + ".outputB"), norm, pairBase(t), i0, bi, n, up * pDiv, after,
                        fp8OpmAmax(), ovf);
        continue;
      }
    }
    if (opm8) {
      fp8GemmTN(n * O, bi * O, Sp8, down * (1.f / 16.f), Rt8, Sp8, 0, Lt8 + (size_t)i0 * O * Sp8, Sp8, 0, P, n * O, 0, 1, CUDA_R_16F, 0.f, 2);
    } else {
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n * O, bi * O, S, &down, R, cudaType<T>(), n * O,
                      L + (size_t)i0 * O, cudaType<T>(), n * O, &zero, P, cudaType<T>(), n * O, CUBLAS_COMPUTE_32F, algo));
    }
    if constexpr (std::is_same_v<T, half>) {
      if (fusedOut90) {
        opmOut90::run(P, Wh(pre + ".outputW"), W(pre + ".outputB"), norm, pairBase(t), i0, bi, n, up, after);
        continue;
      }
    }
    // (16 bytes a thread where the type and width allow: af2's opmPermuteHK)
    if constexpr (std::is_same_v<T, half>) {
      if (O % 8 == 0) opmPermuteHK<<<blocks((size_t)bi * per / 8), 256, 0, STREAM>>>(P, Pp, bi, n, O);
      else opmPermuteK<T><<<blocks((size_t)bi * per), 256, 0, STREAM>>>(P, Pp, bi, n, O);
    } else {
      opmPermuteK<T><<<blocks((O & 3) == 0 ? (size_t)bi * per / 4 : (size_t)bi * per), 256, 0, STREAM>>>(P, Pp, bi, n, O);
    }
    linear<T, float>(Pp, X, (size_t)bi * n, O * O, C, pre + ".outputW");
    if (shift) scaleK<<<blocks((((size_t)bi * n * C) & 3) == 0 ? ((size_t)bi * n * C) >> 2 : (size_t)bi * n * C), 256, 0, STREAM>>>(X, up, (size_t)bi * n * C);
    WITH_PT(t.p16, opmAddK<PT><<<blocks((C & 3) == 0 ? ((size_t)bi * n * (C >> 2)) : ((size_t)bi * n * C)), 256, 0, STREAM>>>(pairBase(t), X, W(pre + ".outputB"), norm, i0, bi, n,
                                                           C, after));
  }
}
// chai-1's GROUPED outer product (af3-any-model modules.py): x = LN(m); L, R = x Wl, x Wr reshaped
// [S][n][G][K], times the MSA mask; P[i,j,g,k,l] = sum_s L[s,i,g,k] R[s,j,g,l] - NOT divided by any count;
// P = LN(P; eps 0.1, scale, offset) over its G*K*K; pair += P Wout + b. f32 throughout: the sum grows with
// the alignment's depth before the norm.
// [S][n][G*K] * msaMask[S][n] -> [G][S][n][K] for both L and R in one pass
// (Lg, Rg in f16: the product's operands, half the bytes of both and the f16 tensor-core kernel's rate)
__global__ void groupMajorDualK(const float* __restrict__ L, const float* __restrict__ R, const float* __restrict__ mask,
                                half* __restrict__ Lg, half* __restrict__ Rg, int S, int n, int G, int K) {
  if ((K & 3) == 0) {
    int K4 = K >> 2;
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)S * n * G * K4) return;
    int k4 = (int)(t4 % K4); size_t r = t4 / K4;
    int i = (int)(r % n); r /= n;
    int s = (int)(r % S); int g = (int)(r / S);
    size_t sn = (size_t)s * n + i;
    float m = mask[sn];
    size_t srcIdx4 = (sn * G + g) * K4 + k4;
    float4 lv = reinterpret_cast<const float4*>(L)[srcIdx4];
    float4 rv = reinterpret_cast<const float4*>(R)[srcIdx4];
    struct H4 { half2 a, b; };
    reinterpret_cast<H4*>(Lg)[t4] = H4{__floats2half2_rn(lv.x * m, lv.y * m), __floats2half2_rn(lv.z * m, lv.w * m)};
    reinterpret_cast<H4*>(Rg)[t4] = H4{__floats2half2_rn(rv.x * m, rv.y * m), __floats2half2_rn(rv.z * m, rv.w * m)};
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * G * K) return;
  int k = (int)(t % K); size_t r = t / K; int i = (int)(r % n); r /= n; int s = (int)(r % S); int g = (int)(r / S);
  size_t sn = (size_t)s * n + i;
  float m = mask[sn];
  size_t srcIdx = (sn * G + g) * K + k;
  Lg[t] = __float2half(L[srcIdx] * m);
  Rg[t] = __float2half(R[srcIdx] * m);
}
// Pg [G][(i,k)][(j,l)] (bi query rows) -> out [(i,j)][(g,k,l)]
__global__ void groupedPermuteK(const float* P, float* out, int bi, int n, int G, int K) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((K & 3) == 0) {
    int K4 = K >> 2;
    size_t per4 = (size_t)G * K * K4;
    if (t >= (size_t)bi * n * per4) return;
    int l4 = (int)(t % K4); size_t r = t / K4; int k = (int)(r % K); r /= K; int g = (int)(r % G); r /= G;
    int j = (int)(r % n); int i = (int)(r / n);
    reinterpret_cast<float4*>(out)[t] = reinterpret_cast<const float4*>(P)[(size_t)g * ((size_t)bi * K * n * K4) + (((size_t)i * K + k) * n + j) * K4 + l4];
    return;
  }
  size_t per = (size_t)G * K * K;
  if (t >= (size_t)bi * n * per) return;
  int l = (int)(t % K); size_t r = t / K; int k = (int)(r % K); r /= K; int g = (int)(r % G); r /= G;
  int j = (int)(r % n); int i = (int)(r / n);
  out[t] = P[(size_t)g * ((size_t)bi * K * n * K) + (((size_t)i * K + k) * n + j) * K + l];
}
// Fused permute + LayerNorm for G in {8, 16}, K=8 (per = G*64): one warp per (i, j) pair row, M = G/2 float4s per lane
template <int G, class OutT = float>
__global__ void __launch_bounds__(256, G == 8 ? 6 : 4)
groupedPermuteNormK(const float* __restrict__ P, OutT* __restrict__ out, int bi, int n,
                    const float* __restrict__ scale, const float* __restrict__ offset, float eps) {
  constexpr int M = G >> 1, PER = G * 64, PER4 = PER >> 2;
  constexpr float INV_N = 1.f / (float)PER;
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= (size_t)bi * n) return;
  int lane = threadIdx.x & 31;
  int i = (int)(row / (unsigned)n), j = (int)(row - (size_t)i * n);
  size_t gStride = (size_t)bi * 64 * n;
  size_t ijBase = ((size_t)i * 8 * n + j) * 8;
  float4 v[M];
  float s = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    int c4 = lane + m * 32;
    int g = c4 >> 4, k = (c4 >> 1) & 7, l = (c4 & 1) << 2;
    float4 x = *reinterpret_cast<const float4*>(P + (size_t)g * gStride + ijBase + (size_t)k * n * 8 + l);
    v[m] = x;
    s += (x.x + x.y) + (x.z + x.w);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s * INV_N, var = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float dx = v[m].x - mean, dy = v[m].y - mean, dz = v[m].z - mean, dw = v[m].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var * INV_N + eps);
  const float4* sc4 = reinterpret_cast<const float4*>(scale);
  const float4* of4 = reinterpret_cast<const float4*>(offset);
  if constexpr (std::is_same_v<OutT, half>) {
    struct H4 { half2 a, b; };
    H4* out4 = reinterpret_cast<H4*>(out) + row * PER4;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int c4 = lane + m * 32;
      float4 sc = sc4[c4], of = of4[c4];
      out4[c4] = H4{
        __floats2half2_rn((v[m].x - mean) * inv * sc.x + of.x, (v[m].y - mean) * inv * sc.y + of.y),
        __floats2half2_rn((v[m].z - mean) * inv * sc.z + of.z, (v[m].w - mean) * inv * sc.w + of.w)};
    }
  } else {
    float4* out4 = reinterpret_cast<float4*>(out) + row * PER4;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int c4 = lane + m * 32;
      float4 sc = sc4[c4], of = of4[c4];
      out4[c4] = make_float4((v[m].x - mean) * inv * sc.x + of.x,
                             (v[m].y - mean) * inv * sc.y + of.y,
                             (v[m].z - mean) * inv * sc.z + of.z,
                             (v[m].w - mean) * inv * sc.w + of.w);
    }
  }
}
// LayerNorm over rows of width C with a given epsilon, affine (a warp a row)
__global__ void layerNormEpsK(float* x, int rows, int C, const float* scale, const float* offset, float eps) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= (size_t)rows) return;
  float* xr = x + row * C;
  float s = 0; for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + eps);
  for (int c = lane; c < C; c += 32) xr[c] = (xr[c] - mean) * inv * scale[c] + offset[c];
}
// groupMajorDualK for rows [s0, s0 + sc) of an S-row alignment: L, R hold just those rows, Lg, Rg the whole group-major
// [g][s][i][k] (groupedOuterProduct's blocked form)
__global__ void groupMajorDualRowsK(const float* __restrict__ L, const float* __restrict__ R, const float* __restrict__ mask,
                                    half* __restrict__ Lg, half* __restrict__ Rg, int s0, int sc, int S, int n, int G, int K) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)sc * n * G * K) return;
  int k = (int)(t % K); size_t r = t / K;
  int g = (int)(r % G); r /= G;
  int i = (int)(r % n); int s = (int)(r / n);
  size_t sn = (size_t)(s0 + s) * n + i;
  float m = mask[sn];
  size_t dst = (((size_t)g * S + s0 + s) * n + i) * K + k;
  Lg[dst] = __float2half(L[t] * m); Rg[dst] = __float2half(R[t] * m);
}
template <class T>
inline void groupedOuterProduct(Trunk& t, const std::string& pre) {
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  const int Sshift = (t.msaLateActive && t.msaLateSqrtQ > 1.f && S == t.msaLateS) ? t.Sfull : S;
  int O = (int)M.meta(pre + ".outerChannels"), G = (int)M.meta(pre + ".groups"), K = O / G, per = G * K * K;
  size_t rows = (size_t)S * n;
  bool gopm8 = false;
  int Sp8 = 0;
  if constexpr (std::is_same_v<T, half>) {
    static const bool gopm8On = fp8TriHopper() && !(getenv("AF3_GOPM8") && !atoi(getenv("AF3_GOPM8"))) && !(getenv("AF3_OPM8") && !atoi(getenv("AF3_OPM8")));
    gopm8 = gopm8On && S > 32 && gopm::hasGrouped8(Cm, O, K);
    static const int pad8 = [] { const int v = getenv("AF3_OPM8_PAD") ? atoi(getenv("AF3_OPM8_PAD")) : 64; return (v > 0 && v % 16 == 0) ? v : 64; }();   // (a positive multiple of 16: the 16-byte row stores)
    if (gopm8) Sp8 = (S + pad8 - 1) / pad8 * pad8;
  }
  uint8_t* Lt8 = nullptr; uint8_t* Rt8 = nullptr;
  half* Lg = nullptr; half* Rg = nullptr;
  if (gopm8) {
    lever("gopm.whole", 2 * (size_t)(t.Smax + 64) * n * O, {"gopm.lr8"});
    for (const char* w : {".leftProjection", ".rightProjection"})
      if (lenW(pre + w) != (size_t)Cm * O) { fprintf(stderr, "%s%s is not %d x %d\n", pre.c_str(), w, Cm, O); lfExit(1); }
    uint8_t* lr8 = scratch<uint8_t>("gopm.lr8", (size_t)2 * n * O * Sp8);
    Lt8 = lr8; Rt8 = lr8 + (size_t)n * O * Sp8;
    gopm::runGrouped8(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                      Wh(pre + ".leftProjection"), Wh(pre + ".rightProjection"), t.msaMask, Lt8, Rt8, S, Sp8, n, 4.f);
  } else {
    // (its two whole group-major buffers a lever, so the MSA transition's whole-rows lever - decided after it in the first
    // block - leaves them their room: near the card's limit they are given back after each block, and on a 40 GB A100
    // chai-1's 9oeg (1,456 tokens, 10,000 rows) had the transition's 22 GB taken where the next block's gopm.rg wanted 3.73)
    lever("gopm.whole", 2 * (size_t)t.Smax * n * O * sizeof(half), {"gopm.lg", "gopm.rg"});
    Lg = scratch<half>("gopm.lg", rows * O); Rg = scratch<half>("gopm.rg", rows * O);
    if (gopm::has(Cm, O, K)) {      // (the LayerNorm, both projections, the mask and the layout in one kernel)
      for (const char* w : {".leftProjection", ".rightProjection"})
        if (lenW(pre + w) != (size_t)Cm * O) { fprintf(stderr, "%s%s is not %d x %d\n", pre.c_str(), w, Cm, O); lfExit(1); }
      gopm::run(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"), Wh(pre + ".leftProjection"),
                Wh(pre + ".rightProjection"), t.msaMask, Lg, Rg, rows);
    } else {
      // the LayerNorm and the two projections a block of rows at a time where the whole alignment's would not fit (chai-1
      // reads every row: at 11,431 rows and 839 tokens they were 7.4 GB beside the 4.9 GB the products need) - each row's own
      // arithmetic, so the same values either way
      const bool blocked = !roomFor((size_t)t.Smax * n * ((size_t)Cm + 2 * (size_t)O) * sizeof(float), {"gopm.ln", "gopm.left", "gopm.right"});
      const int Sb = blocked ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * (Cm + 2 * (size_t)O)))) : S;
      const size_t brows = (size_t)Sb * n;
      float* ln = scratch<float>("gopm.ln", brows * Cm);
      float* L = scratch<float>("gopm.left", brows * O); float* R = scratch<float>("gopm.right", brows * O);
      for (int s0 = 0; s0 < S; s0 += Sb) {
        const int sc = std::min(Sb, S - s0); const size_t cr = (size_t)sc * n;
        layerNorm2<float, float>(t.msa + (size_t)s0 * n * Cm, ln, cr, Cm, pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
        linear<float, float>(ln, L, cr, Cm, O, pre + ".leftProjection");
        linear<float, float>(ln, R, cr, Cm, O, pre + ".rightProjection");
        if (!blocked) groupMajorDualK<<<blocks((K & 3) == 0 ? (rows * O >> 2) : rows * O), 256, 0, STREAM>>>(L, R, t.msaMask, Lg, Rg, S, n, G, K);
        else groupMajorDualRowsK<<<blocks(cr * O), 256, 0, STREAM>>>(L, R, t.msaMask, Lg, Rg, s0, sc, S, n, G, K);
      }
    }
  }
  const bool halfOut = std::is_same_v<T, half> && (G == 8 || G == 16) && K == 8;
  const size_t ppFloats = halfOut ? (size_t)n * (per / 2) : (size_t)n * per;
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * per + ppFloats + (size_t)n * C)));
  if (Bi < n) { int chunks = (n + Bi - 1) / Bi; Bi = (n + chunks - 1) / chunks; }
  float* P = scratch<float>("gopm.P", (size_t)Bi * n * per);
  float* Pp = halfOut ? nullptr : scratch<float>("gopm.Pp", (size_t)Bi * n * per);
  half* Pp16 = halfOut ? scratch<half>("gopm.Pp16", (size_t)Bi * n * per) : nullptr;
  float* X = scratch<float>("gopm.X", (size_t)Bi * n * C);
  const float one = 1.f, zero = 0.f;
  const long long sG8 = (long long)n * K * Sp8;
  for (int i0 = 0; i0 < n; i0 += Bi) {
    int bi = std::min(Bi, n - i0);
    // per group, row-major P_g [(i,k)][(j,l)] = sum_s L_g[s,i,k] R_g[s,j,l]: col-major P^T = R_g (n*K x S) L_blk^T
    if (gopm8) {
      fp8GemmTN(n * K, bi * K, Sp8, 1.f / 16.f, Rt8, Sp8, sG8, Lt8 + (size_t)i0 * K * Sp8, Sp8, sG8,
                P, n * K, (long long)bi * K * n * K, G, CUDA_R_32F, 0.f);
    } else {
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n * K, bi * K, S, &one, Rg, CUDA_R_16F, n * K, (long long)S * n * K,
                                    Lg + (size_t)i0 * K, CUDA_R_16F, n * K, (long long)S * n * K, &zero, P, CUDA_R_32F, n * K,
                                    (long long)bi * K * n * K, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (halfOut) {
      if (G == 8) {
        groupedPermuteNormK<8, half><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp16, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else {
        groupedPermuteNormK<16, half><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp16, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      }
      linear<half, float>(Pp16, X, (size_t)bi * n, per, C, pre + ".outputW");
    } else {
      if (G == 8 && K == 8) {
        groupedPermuteNormK<8, float><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else if (G == 16 && K == 8) {
        groupedPermuteNormK<16, float><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else {
        groupedPermuteK<<<blocks((K & 3) == 0 ? ((size_t)bi * n * (per >> 2)) : ((size_t)bi * n * per)), 256, 0, STREAM>>>(P, Pp, bi, n, G, K);
        layerNormEpsK<<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(Pp, bi * n, per, W(pre + ".productNormScale"),
                                                                               W(pre + ".productNormOffset"), 0.1f);
      }
      linear<float, float>(Pp, X, (size_t)bi * n, per, C, pre + ".outputW");
    }
    size_t elems = (size_t)bi * n * C;
    WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
      reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + (size_t)i0 * n * C), X, elems, W(pre + ".outputB"), C));
  }
}
// logits[h][i][j] from [ij][h] (or head-major [h][i][j] when headMajor), key mask, softmax over j, in place
template <class T = float>
__global__ void msaWeightsK(const float* flat, const float* keyMask, float* w, int n, int heads, int rows = 0,
                            bool headMajor = false, T* outT = nullptr, int ldw = 0) {
  // rows: the query rows flat holds (a sharded pair's held rows; 0, all n)
  size_t rowId = blockIdx.x;
  if (blockDim.x == 32 && n <= 256) {
    int lane = threadIdx.x;
    float rv[8];
    float mx = -INFINITY;
    if (headMajor) {
      const float* fl = flat + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    } else {
      const int R = rows ? rows : n;
      int h = (int)(rowId / R), i = (int)(rowId % R);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv = 1.f / s;
    if (outT) {
      T* oT = outT + rowId * ldw;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < ldw) oT[j] = j < n ? fromF<T>(rv[k] * inv) : fromF<T>(0.f);
      }
    } else {
      float* out = w + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) out[j] = rv[k] * inv;
      }
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (outT && n <= 4096) ? srow : w + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  if (headMajor) {
    const float* fl = flat + rowId * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  } else {
    const int R = rows ? rows : n;
    int h = (int)(rowId / R), i = (int)(rowId % R);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  if (outT) {
    T* oT = outT + rowId * ldw;
    for (int j = threadIdx.x; j < ldw; j += blockDim.x)
      oT[j] = j < n ? fromF<T>(out[j] * inv) : fromF<T>(0.f);
  } else {
    for (int j = threadIdx.x; j < n; j += blockDim.x) out[j] *= inv;
  }
}
// (a WARP a token, a lane every 32nd row: a thread a token walked the S rows one dependent load after another - 0.26 ms a
// call with 7,721 rows, 4.2 ms of a Boltz-2 fold for n floats. The same maximum, so the same bits)
__global__ void keyMaskK(const float* msaMask, float* keyMask, int S, int n) {
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31; if (j >= n) return;
  float m = 0; for (int s = lane; s < S; s += 32) m = fmaxf(m, msaMask[(size_t)s * n + j]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (lane == 0) keyMask[j] = m;
}
template <class T>
__global__ void msaVToHeadsK(const T* v, T* out, int S, int n, int heads, int d, int np) {
  // (np >= n positions a head, the rows past n zero: the GEMM's K padded with the weights' rows)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * np * heads * d) return;
  int e = (int)(t % d); size_t rest = t / d; int s = (int)(rest % S); rest /= S;
  int j = (int)(rest % np); int h = (int)(rest / np);
  out[t] = j < n ? v[((size_t)s * n + j) * heads * d + h * d + e] : fromF<T>(0.f);
}
// ...16 bytes a thread (d a multiple of 8, 16-bit T): a thread a head's 8 elements, the index decomposed once in 32 bits
// (the element-wise form's 64-bit divides, several an element, held a T4 at ~4 ms a call where an A100 took 0.1): Colab
// T4, boltz2 5CAJ with a 1,024-row alignment, the pair 34.6 -> 15.2 per thousand of the untouched kernels' time, the fold
// -1.8%, byte-identical
template <class T>
__global__ void msaVToHeadsV(const T* v, T* out, int S, int n, int heads, int d, int np) {
  const unsigned d8 = (unsigned)d / 8, groups = (unsigned)S * np * heads * d8;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= groups) return;
  // (the threads in the SOURCE's order - a position, a row, then the row's heads - so a warp reads whole 128-byte lines
  // of v and writes a run of rows to each head's plane. In the destination's order each thread took 16 bytes of a line
  // that seven other blocks came back for: 0.77 ms a call on a GH200 with 7,721 rows where the bytes are 0.16 ms' worth)
  const unsigned Wd8 = (unsigned)heads * d8;
  unsigned c8 = t % Wd8, rest = t / Wd8, s = rest % S, j = rest / S, h = c8 / d8, e8 = c8 % d8;
  uint4 val = make_uint4(0, 0, 0, 0);
  if (j < (unsigned)n) val = *reinterpret_cast<const uint4*>(v + ((size_t)s * n + j) * heads * d + h * d + e8 * 8);
  *reinterpret_cast<uint4*>(out + (((size_t)h * np + j) * S + s) * d + e8 * 8) = val;
}
// o [h][i][s][e] -> [s][i][h*d+e], times sigmoid(gate)
template <class T>
__global__ void msaFromHeadsV(const T* o, const T* gate, T* out, int S, int n, int heads, int d) {
  const unsigned Wd8 = (unsigned)heads * d / 8, d8 = (unsigned)d / 8;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)S * n * Wd8) return;
  // (the threads a position, a row, then the row's heads - as msaVToHeadsV: runs of rows from each head's plane)
  unsigned c8 = t % Wd8, si = t / Wd8, s = si % S, i = si / S, h = c8 / d8, e8 = c8 % d8;
  const size_t at = (((size_t)s * n + i) * Wd8 + c8) * 8;
  const uint4 ov = *reinterpret_cast<const uint4*>(o + (((size_t)h * n + i) * S + s) * d + e8 * 8);
  const uint4 gv = *reinterpret_cast<const uint4*>(gate + at);
  uint4 r;
  if constexpr (std::is_same_v<T, half>) {
    const half2* op2 = reinterpret_cast<const half2*>(&ov);
    const half2* gp2 = reinterpret_cast<const half2*>(&gv);
    half2* rp2 = reinterpret_cast<half2*>(&r);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
      rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
    }
  } else {
    const T* op = reinterpret_cast<const T*>(&ov); const T* gp = reinterpret_cast<const T*>(&gv);
    T* rp = reinterpret_cast<T*>(&r);
#pragma unroll
    for (int k = 0; k < 8; ++k) rp[k] = fromF<T>(toF(op[k]) * (1.f / (1.f + expf(-toF(gp[k])))));
  }
  *reinterpret_cast<uint4*>(out + at) = r;
}
// o [h][i][s][e] -> [s][i][h*d+e], times sigmoid(gate)
template <class T>
__global__ void msaFromHeadsK(const T* o, const T* gate, T* out, int S, int n, int heads, int d) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * heads * d) return;
  int c = (int)(t % (heads * d)); size_t si = t / (heads * d); int i = (int)(si % n), s = (int)(si / n);
  int h = c / d, e = c % d;
  out[t] = fromF<T>(toF(o[(((size_t)h * n + i) * S + s) * d + e]) * (1.f / (1.f + expf(-toF(gate[t])))));
}

// the two above where they apply (16-bit, d a multiple of 8, a count 32 bits hold), else the element-wise forms
template <class T>
inline void msaVToHeads(const T* v, T* out, int S, int n, int heads, int d, int np) {
  const size_t elems = (size_t)S * np * heads * d;
  if (sizeof(T) == 2 && d % 8 == 0 && elems / 8 < (1ull << 31))
    msaVToHeadsV<T><<<(unsigned)((elems / 8 + 255) / 256), 256, 0, STREAM>>>(v, out, S, n, heads, d, np);
  else msaVToHeadsK<T><<<blocks(elems), 256, 0, STREAM>>>(v, out, S, n, heads, d, np);
}
template <class T>
inline void msaFromHeads(const T* o, const T* gate, T* out, int S, int n, int heads, int d) {
  const size_t elems = (size_t)S * n * heads * d;
  if (sizeof(T) == 2 && d % 8 == 0 && elems / 8 < (1ull << 31))
    msaFromHeadsV<T><<<(unsigned)((elems / 8 + 255) / 256), 256, 0, STREAM>>>(o, gate, out, S, n, heads, d);
  else msaFromHeadsK<T><<<blocks(elems), 256, 0, STREAM>>>(o, gate, out, S, n, heads, d);
}
// several GPUs on a sharded pair: the weighted sums for this rank's tokens i (its rows of the weights), the MSA's
// columns for them updated, then every rank's columns all-gathered (the MSA is replicated)
// o [h][ii][s][e] (ni tokens from i0) -> [s][ii][h*d+e], times sigmoid(gate[s][i0 + ii])
template <class T>
__global__ void msaFromHeadsRowsK(const T* o, const T* gate, T* out, int S, int n, int i0, int ni, int heads, int d) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int Wd = heads * d;
  if (t >= (size_t)S * ni * Wd) return;
  int c = (int)(t % Wd); size_t si = t / Wd; int ii = (int)(si % ni), s = (int)(si / ni);
  int h = c / d, e = c % d;
  out[t] = fromF<T>(toF(o[(((size_t)h * ni + ii) * S + s) * d + e]) *
                    (1.f / (1.f + expf(-toF(gate[((size_t)s * n + i0 + ii) * Wd + c])))));
}
// msa[s][i0 + ii] += x[s][ii]
__global__ void addMsaColsK(float* msa, const float* x, int S, int n, int i0, int ni, int Cm) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * ni * Cm) return;
  int c = (int)(t % Cm); size_t si = t / Cm; int ii = (int)(si % ni), s = (int)(si / ni);
  msa[((size_t)s * n + i0 + ii) * Cm + c] += x[t];
}
template <class T>
void msaAttentionSharded(Trunk& t, const std::string& pre) {
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  const int Sshift = (t.msaLateActive && t.msaLateSqrtQ > 1.f && S == t.msaLateS) ? t.Sfull : S;
  int heads = (int)M.meta(pre + ".heads"), d = (int)M.meta(pre + ".dimension"), Wd = heads * d;
  const int i0 = t.shardLo, ni = t.shardRows;
  const size_t rows = (size_t)S * n, hp = heldPairs(t);
  T* ln = scratch<T>("msaatt.ln", rows * Cm);
  layerNorm2<float, T>(t.msa, ln, rows, Cm, pre + ".actNormScale", pre + ".actNormOffset");
  float* flat = scratch<float>("msaatt.flat", std::max<size_t>(hp, 1) * heads);
  bool headMajor = false;
  if constexpr (std::is_same_v<T, half>) {
    if (hp && !shortPair(hp, C)) {
      PAIR16 = t.p16;
      headMajor = lnNormHeads(t.pair, nullptr, flat, hp, C, heads, pre + ".pairNormScale",
                              pre + ".pairNormOffset", pre + ".pairLogits");
      PAIR16 = false;
    }
  }
  if (!headMajor) {
    size_t per = std::max<size_t>(1, std::min(std::max<size_t>(hp, 1), CHUNK / C));
    T* pln = scratch<T>("msaatt.pln", per * C);
    for (size_t r0 = 0; r0 < hp; r0 += per) {
      size_t r = std::min(per, hp - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, pln, r, C, pre + ".pairNormScale", pre + ".pairNormOffset");
      linear<T, float>(pln, flat + r0 * heads, r, C, heads, pre + ".pairLogits");
    }
  }
  float* keyMask = scratch<float>("msaatt.keymask", n);
  if (M.flag("trunk.dialect.chaiMsaFeatures")) { fprintf(stderr, "a sharded pair: not chai-1's MSA features\n"); lfExit(1); }
  keyMaskK<<<blocks((size_t)n * 32, 128), 128, 0, STREAM>>>(t.msaMask, keyMask, S, n);
  const int ldw = std::is_same_v<T, float> ? n : (n + 7) / 8 * 8;
  float* w = (std::is_same_v<T, float> || n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * std::max(ni, 1) * n) : nullptr;
  T* wT = std::is_same_v<T, float> ? reinterpret_cast<T*>(w) : scratch<T>("msaatt.wh", (size_t)heads * std::max(ni, 1) * ldw);
  if (ni) {
    if constexpr (std::is_same_v<T, float>)
      msaWeightsK<<<(unsigned)(heads * ni), (n <= 256 ? 32 : 128), 0, STREAM>>>(flat, keyMask, w, n, heads, ni, headMajor);
    else
      msaWeightsK<T><<<(unsigned)(heads * ni), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(flat, keyMask, w, n, heads, ni, headMajor, wT, ldw);
  }
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * Wd)));
  T* vg = scratch<T>("msaatt.vg", 2 * (size_t)Sc * n * Wd);
  T* v = vg;
  T* gate = vg + (size_t)Sc * n * Wd;
  T* vh = scratch<T>("msaatt.vh", (size_t)Sc * ldw * Wd);
  T* oh = scratch<T>("msaatt.oh", (size_t)Sc * std::max(ni, 1) * Wd);
  T* gated = scratch<T>("msaatt.gated", (size_t)Sc * std::max(ni, 1) * Wd);
  float* x = scratch<float>("msaatt.x", (size_t)Sc * std::max(ni, 1) * Cm);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  std::string wvg = concatColumns(pre + ".vg~stack", 1, {{pre + ".vProjection", Cm * Wd, false},
                                                         {pre + ".gatingQuery", Cm * Wd, false}});
  const void* Wvg; if constexpr (std::is_same_v<T, float>) Wvg = W(wvg); else Wvg = Wh(wvg);
  for (int s0 = 0; s0 < S && ni; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * n;
    const T* lnc = ln + (size_t)s0 * n * Cm;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)cr, Cm, &one, Wvg, cudaType<T>(), Wd,
       (long long)Cm * Wd, lnc, cudaType<T>(), Cm, 0, &zero, vg, cudaType<T>(), Wd, (long long)Sc * n * Wd, 2,
       CUBLAS_COMPUTE_32F, std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    msaVToHeads<T>(v, vh, sc, n, heads, d, ldw);
    // per head: O_h (ni x sc*d) = W_h (ni x n) V_h (n x sc*d); col-major O^T = V^T W^T
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, ni, ldw, &one, vh, cudaType<T>(), sc * d,
       (size_t)ldw * sc * d, wT, cudaType<T>(), ldw, (size_t)ni * ldw, &zero, oh, cudaType<T>(), sc * d, (size_t)ni * sc * d, heads,
       CUBLAS_COMPUTE_32F, algo));
    msaFromHeadsRowsK<T><<<blocks((size_t)sc * ni * Wd), 256, 0, STREAM>>>(oh, gate, gated, sc, n, i0, ni, heads, d);
    linear<T, float>(gated, x, (size_t)sc * ni, Wd, Cm, pre + ".outputProjection");
    addMsaColsK<<<blocks((size_t)sc * ni * Cm), 256, 0, STREAM>>>(t.msa + (size_t)s0 * n * Cm, x, sc, n, i0, ni, Cm);
  }
  // every rank's columns of the MSA
  mg::fence();
  for (int k = 1; k < mg::WORLD; ++k) {          // (from the next rank on: sharded.cuh's rot)
    const int r = (mg::RANK + k) % mg::WORLD;
    int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const int rn = sh::storedRows(n, r);
    if (!rn) continue;
    CK(cudaMemcpy2DAsync(t.msa + (size_t)rlo * Cm, (size_t)n * Cm * 4,
                         (const char*)mg::sharedBuffers().at("trunk.msa").peer[r] + (size_t)rlo * Cm * 4, (size_t)n * Cm * 4,
                         (size_t)rn * Cm * 4, S, cudaMemcpyDefault, STREAM));
  }
  mg::fence();
}
// T: the activations and the weighted sum's inputs (f16 on the fast path); the softmax in f32.
// `parallelTransition`: chai-1's MSA transition, which reads the same MSA as the weighted averaging (chai-lab's
// msa + transition(msa) + pwa(msa); af3-any-model 7cc3165) - run in place once the whole MSA's LayerNorm is taken,
// before any of the averaging is added
// (msaBlock -> msaAttention: the block's MSA transition prefix where the attention's output kernel may take it too, and whether it did)
inline LF_TLS std::string MSA_OT_PRE;
inline LF_TLS bool MSA_OT_DONE = false;
template <class T>
void msaAttention(Trunk& t, const std::string& pre, const std::string& parallelTransition = "", T* lnGiven = nullptr) {
  if (sharded(t)) {
    if (!parallelTransition.empty()) { fprintf(stderr, "a sharded pair: not chai-1's MSA update\n"); lfExit(1); }
    msaAttentionSharded<T>(t, pre); return;
  }
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  const int Sshift = (t.msaLateActive && t.msaLateSqrtQ > 1.f && S == t.msaLateS) ? t.Sfull : S;
  int heads = (int)M.meta(pre + ".heads"), d = (int)M.meta(pre + ".dimension"), Wd = heads * d;
  size_t rows = (size_t)S * n, pairs = (size_t)n * n;
  // the values, the per-head weighted sums, the gate and the output are each MSA row's own, so where the whole alignment's
  // would not fit beside the rest they run in blocks of rows (a 1024-row alignment at 10761 tokens held five 5.6 GB tensors
  // whole; chai-1's 11,431 rows at 839 tokens wanted 9.8 GB for msaatt.vg alone) - decided against the most rows a pass
  // reads (t.Smax), and then the LayerNorm too is taken a block at a time (Mol-1's 16,383 x 1,456 x 192 is 9 GB), except
  // under chai-1's parallel transition, which reads the normalised MSA whole
  const bool use90_8  = std::is_same_v<T, half> && mpwa90::enabled(S, n, Cm, heads, d);
  const bool use90_16 = std::is_same_v<T, half> && !use90_8 && mpwa90::enabled16(S, n, Cm, heads, d);
  const bool use90    = use90_8 || use90_16;
  const size_t ldwPlan = std::is_same_v<T, float> ? (size_t)n : (size_t)(n + 7) / 8 * 8;
  const size_t wholeBytes = (size_t)t.Smax * ((size_t)4 * n + ldwPlan) * Wd * sizeof(T);
  // (held to the trunk's end, so the weight caches that the later blocks make must fit beside it)
  const bool blocked = shortPair(pairs, C) || !roomFor(wholeBytes + FOLD_CACHE_BYTES, {"msaatt.vg"});
  // Chai-1's parallel branches share the original MSA. When the value
  // projection fits in one chunk, consume it before updating the MSA
  // in place, avoiding the full normalized half copy.
  const size_t elem90 = use90_16 ? 2u : 1u;
  const size_t np90 = use90_16 ? (size_t)((n + 63) & ~63) : (size_t)((n + 31) & ~31);
  const size_t whole90 = (size_t)t.Smax * (np90 + (size_t)2 * n) * Wd * elem90;
  const bool defer = use90 && !lnGiven && !parallelTransition.empty() && Cm == 64 &&
                     M.flag("trunk.dialect.chaiMsaFeatures") && tri90::smCount() >= 114 &&
                     !blocked && roomFor(whole90 + FOLD_CACHE_BYTES, {use90_16 ? "msaatt.v16" : "msaatt.v8"});
  const bool lnBlocked = (use90 && !lnGiven && parallelTransition.empty())
                         || (blocked && !lnGiven && parallelTransition.empty()
                             && !roomFor((size_t)t.Smax * n * Cm * sizeof(T), {"msaatt.ln"}));
  T* ln = lnGiven;
  if (!lnGiven && !lnBlocked && !defer) {
    ln = scratch<T>("msaatt.ln", rows * Cm);
    layerNorm2<float, T>(t.msa, ln, rows, Cm, pre + ".actNormScale", pre + ".actNormOffset");
  }
  // (a deep read - more than 1,024 rows, protenix's count or chai-1's whole alignment - always takes its MSA transition in
  // chunks: at 64M-element chunks each GEMM is still ~43,000 rows, so the whole-rows form buys it nothing, and taken on
  // whatever was free it held 62 GB that Mol-1's outer product then lacked - 12er, 947 tokens x 15,989 rows, GH200)
  auto update = [&] {
    transition<T>(t.msa, rows, Cm, 4, parallelTransition, nullptr, t.Smax > 1024 ? NEVER_WHOLE : (size_t)t.Smax * n);
  };
  if (!parallelTransition.empty() && !defer) update();
  float* flat = scratch<float>("msaatt.flat", pairs * heads);
  bool headMajor = false;
  if constexpr (std::is_same_v<T, half>) {
    if (!shortPair(pairs, C)) {
      PAIR16 = t.p16;
      headMajor = lnNormHeads(t.pair, nullptr, flat, pairs, C, heads, pre + ".pairNormScale",
                              pre + ".pairNormOffset", pre + ".pairLogits");
      PAIR16 = false;
    }
  }
  if (!headMajor) {
    // the pair's LayerNorm feeds only the bias projection: on a card short of room it is taken in row chunks
    size_t per = shortPair(pairs, C) ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
    T* pln = scratch<T>("msaatt.pln", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, pln, r, C, pre + ".pairNormScale", pre + ".pairNormOffset");
      linear<T, float>(pln, flat + r0 * heads, r, C, heads, pre + ".pairLogits");
    }
  }
  // chai: the logits masked by the TOKEN pair mask, not by the alignment's coverage; the values zeroed instead
  const bool chaiMask = M.flag("trunk.dialect.chaiMsaFeatures");
  const float* keyMask = chaiMask ? t.seqMask : scratch<float>("msaatt.keymask", n);
  if (!chaiMask) keyMaskK<<<blocks((size_t)n * 32, 128), 128, 0, STREAM>>>(t.msaMask, const_cast<float*>(keyMask), S, n);
  if constexpr (std::is_same_v<T, half>) {
    if (use90) {
      const bool blk90 = !defer && (shortPair(pairs, C) || !roomFor(whole90 + FOLD_CACHE_BYTES, {use90_16 ? "msaatt.v16" : "msaatt.v8"}));
      int Sc90 = blk90 ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / (np90 * Wd * elem90))) : S;
      if (use90_16) mpwa90::runF16(t.msa, ln, t.msaMask, chaiMask, flat, keyMask, headMajor, S, n, Cm, Sc90, pre, defer, update);
      else          mpwa90::run(t.msa, ln, t.msaMask, chaiMask, flat, keyMask, headMajor, S, n, Cm, Sc90, pre, defer, update);
      if (shortPair(pairs, C)) releaseScratch({ "msaatt." });
      return;
    }
  }
  float* w = (std::is_same_v<T, float> || n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * pairs) : nullptr;
  const T* wT; int ldw = n;
  if constexpr (std::is_same_v<T, float>) {
    msaWeightsK<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), 0, STREAM>>>(flat, keyMask, w, n, heads, 0, headMajor);
    wT = w;
  } else {
    // rows padded to a multiple of 8 halves, and the GEMM's K with them: at a token count that is not one, cuBLAS
    // could only take the GEMM below on its align-1 kernels (261 tokens: 0.27 ms a call, sm75's own kernel)
    ldw = (n + 7) / 8 * 8;
    T* wh = scratch<T>("msaatt.wh", (size_t)heads * n * ldw);
    msaWeightsK<T><<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(flat, keyMask, w, n, heads, 0, headMajor, wh, ldw);
    wT = wh;
  }
  static const int msa8FuseEnv = getenv("AF3_MSA8_FUSE") ? atoi(getenv("AF3_MSA8_FUSE")) : 3;
  const bool msa8Ok = std::is_same_v<T, half> && !chaiMask && Cm == 64 && heads == 8 && d == 8 && ccMajor() >= 8;
  const bool fuseVg8  = msa8Ok && (msa8FuseEnv & 2) != 0;
  const bool fuseOut8 = msa8Ok && (msa8FuseEnv & 1) != 0;
  int Sc = blocked ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * std::max(Wd, Cm)))) : S;
  T* lnBlock = lnBlocked ? scratch<T>("msaatt.ln", (size_t)Sc * n * Cm) : nullptr;
  T* vg = fuseVg8 ? nullptr : scratch<T>("msaatt.vg", 2 * (size_t)Sc * n * Wd);
  T* v = vg;
  T* gate = fuseVg8 ? scratch<T>("msaatt.gate", (size_t)Sc * n * Wd) : (vg + (size_t)Sc * n * Wd);
  T* vh = scratch<T>("msaatt.vh", (size_t)Sc * ldw * Wd);
  T* oh = scratch<T>("msaatt.oh", (size_t)Sc * n * Wd);
  T* gated = fuseOut8 ? nullptr : scratch<T>("msaatt.gated", (size_t)Sc * n * Wd);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  std::string wvg = concatColumns(pre + ".vg~stack", 1, {{pre + ".vProjection", Cm * Wd, false},
                                                         {pre + ".gatingQuery", Cm * Wd, false}});
  const void* Wvg; if constexpr (std::is_same_v<T, float>) Wvg = W(wvg); else Wvg = Wh(wvg);
  for (int s0 = 0; s0 < S; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * n;
    const T* lnc = lnBlocked ? lnBlock : ln + (size_t)s0 * n * Cm;
    if (lnBlocked) layerNorm2<float, T>(t.msa + (size_t)s0 * n * Cm, lnBlock, cr, Cm, pre + ".actNormScale", pre + ".actNormOffset");
    if constexpr (std::is_same_v<T, half>) {
      if (fuseVg8) {
        const half* wv = reinterpret_cast<const half*>(Wvg);
        msa8::runVgToHeads(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw);
      } else {
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)cr, Cm, &one, Wvg, cudaType<T>(), Wd,
           (long long)Cm * Wd, lnc, cudaType<T>(), Cm, 0, &zero, vg, cudaType<T>(), Wd, (long long)Sc * n * Wd, 2,
           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (chaiMask) scaleRows<T>(v, t.msaMask + (size_t)s0 * n, cr, Wd);
        msaVToHeads<T>(v, vh, sc, n, heads, d, ldw);
      }
    } else {
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)cr, Cm, &one, Wvg, cudaType<T>(), Wd,
         (long long)Cm * Wd, lnc, cudaType<T>(), Cm, 0, &zero, vg, cudaType<T>(), Wd, (long long)Sc * n * Wd, 2,
         CUBLAS_COMPUTE_32F, !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (chaiMask) scaleRows<T>(v, t.msaMask + (size_t)s0 * n, cr, Wd);
      msaVToHeads<T>(v, vh, sc, n, heads, d, ldw);
    }
    // per head: O_h (n x sc*d) = W_h (n x n) V_h (n x sc*d); col-major O^T = V^T W^T
    // (K = ldw: the weights' padded columns and the values' padded rows are zero)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, n, ldw, &one, vh, cudaType<T>(), sc * d,
       (size_t)ldw * sc * d, wT, cudaType<T>(), ldw, (size_t)n * ldw, &zero, oh, cudaType<T>(), sc * d, (size_t)n * sc * d, heads,
       CUBLAS_COMPUTE_32F, algo));
    if constexpr (std::is_same_v<T, half>) {
      if (fuseOut8) {
        // (one chunk and the transition next: both in one kernel, the f32 rows between them kept on chip - msaBlock skips its call)
        const std::string tp = MSA_OT_PRE;
        if (!tp.empty() && sc == S && hasW(tp + ".transition1") &&
            tr90::runMsaOutTrans64(oh, gate, Wh(pre + ".outputProjection"), t.msa, S, n, W(tp + ".inputLayerNormScale"),
                                   W(tp + ".inputLayerNormOffset"), Wh(tp + ".transition1"), Wh(tp + ".transition2"))) {
          MSA_OT_DONE = true;
        } else
        msa8::runFromHeadsOut(oh, gate, Wh(pre + ".outputProjection"), t.msa + (size_t)s0 * n * Cm, sc, n);
      } else {
        msaFromHeads<T>(oh, gate, gated, sc, n, heads, d);
        linear<T, float>(gated, t.msa + (size_t)s0 * n * Cm, cr, Wd, Cm, pre + ".outputProjection", false, 1.f);
      }
    } else {
      msaFromHeads<T>(oh, gate, gated, sc, n, heads, d);
      linear<T, float>(gated, t.msa + (size_t)s0 * n * Cm, cr, Wd, Cm, pre + ".outputProjection", false, 1.f);
    }
  }
  // (on a card short of room its pair-sized buffers go now, before the block's pair track allocates)
  if (shortPair(pairs, C)) releaseScratch({ "msaatt." });
}

template <class T>
void msaBlock(Trunk& t, int k, bool last) {
  std::string B = "trunk.msaBlocks." + std::to_string(k);
  const size_t pairRoom = shortPair((size_t)t.n * t.n, t.C) ? 0 : DEEP_MSA_FLOOR;
  LEVER_FLOOR += pairRoom;     // (until the pair's updates)
  if (M.flag("trunk.dialect.groupedOuterProduct")) {
    // chai-1 (modules.py): z += grouped OPM(m); m += attention(m, z) + transition(m), both off the same m; then the pair track in two
    // parallel stages - z += triOut(z) + triIn(z) + transition(z), then z += attnStart(z) + attnEnd(z)
    if (shortPair((size_t)t.n * t.n, t.C)) releaseScratch({ "tri.", "grid.", "tr." });     // (the last block's: its levers took this room)
    groupedOuterProduct<T>(t, B + ".outerProductMean"); stage("msa.opm");
    // (short of room, each module's scratch given back once it is done, as the other stacks' are: held, the grouped
    // outer product's five 0.42 GB rows sat beside the pair updates' and chai-1 ran out in its triangle at 1,600 tokens
    // under a T4's 15 GB, 97% of its line - 2026-12-01)
    const bool shortHere = shortPair((size_t)t.n * t.n, t.C);
    if (shortHere) releaseScratch({ "gopm." });
    if (!last) {
      msaAttention<T>(t, B + ".msaAttention1", B + ".msaTransition"); stage("msa.attention+transition");
    }
    if (shortHere) releaseScratch({ "msaatt." });
    LEVER_FLOOR -= pairRoom;
    PAIR16 = t.p16;
    parallelPairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4,
                           { PairUpdate::TriOut, PairUpdate::TriIn, PairUpdate::Transition });
    parallelPairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, { PairUpdate::GridRow, PairUpdate::GridCol });
    PAIR16 = false;
    return;
  }
  // the outer product off the pre-update MSA (AF3), or off the updated one (OpenDDE, boltz2)
  bool updateFirst = M.flag("trunk.dialect.msaUpdateBeforeOuterProduct");
  T *lnOpm = nullptr, *lnAtt = nullptr, *lnAttFuse = nullptr;
  // (the outer product's and the attention's LayerNorms in one pass where both fit whole, at the most rows a pass reads;
  // on the last MSA block msaAttention does not run, so skip computing lnAtt: in FP8 let gopm::inK8 fuse LN in-register,
  // in 16-bit fuse msa -> (lnAtt [if !last], L, R) in gopm::inK16Dual, eliminating the lnOpm HBM round-trip. AF3_OPM16_FUSE=0 / AF3_MSA_LAST_LN=0 restore legacy.)
  static const bool msaLastLnOpt = !(getenv("AF3_MSA_LAST_LN") && !atoi(getenv("AF3_MSA_LAST_LN")));
  // (fable #894: block 0 of a fold that redraws no row - the kept update added again, the kept LayerNorm read; opm0)
  opm0::Plan hoist = opm0::plan<T>(t, k, updateFirst, B + ".outerProductMean");
  bool checking = false;
  if constexpr (std::is_same_v<T, half>) {
    static const bool chk = getenv("AF3_OPM0_CHECK") && atoi(getenv("AF3_OPM0_CHECK"));
    if (chk && hoist.replay && t.opm0Dcap > 0) {
      cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
      if (capturing == cudaStreamCaptureStatusNone) { checking = true; hoist.replay = false; hoist.keep = false; }
    }
  }
  t.opm0K16 = false;
  if constexpr (std::is_same_v<T, half>) {
    static const int chk2 = getenv("AF3_OPM0_CHECK") ? atoi(getenv("AF3_OPM0_CHECK")) : 0;     // (2: the check's own update from the 16-bit kernel)
    if (k == 0 && !updateFirst && ((hoist.keep && t.drawn) || (checking && chk2 == 2)))
      t.opm0K16 = opm0::keep16<T>(t, B + ".outerProductMean");
  }
  if (hoist.replay && t.opm0Dcap > 0) {
    // (step 2, a fold that redraws a few rows: the kept update plus the changed rows' - and the attention's LayerNorm
    // of this pass's rows, into the buffer the kept pass's fused input wrote it to)
    if constexpr (std::is_same_v<T, half>) opm0::residual(t, B + ".outerProductMean", false);
    stage("msa.opm");
    if (k == 0 && t.msaLateActive && msaLate::k0Exact()) {
      t.S = t.msaLateS;
      t.msaMaskHt = msaLate::maskForLate(t);
    }
    if (t.opm0LnGiven && !last) {
      lnAtt = scratch<T>("msaatt.ln", (size_t)t.S * t.n * t.Cm);
      layerNorm2<float, T>(t.msa, lnAtt, (size_t)t.S * t.n, t.Cm, B + ".msaAttention1.actNormScale", B + ".msaAttention1.actNormOffset");
    }
  } else if (hoist.replay) {
    opm0::replay(t); stage("msa.opm");
    if (k == 0 && t.msaLateActive && msaLate::k0Exact()) {
      t.S = t.msaLateS;
      t.msaMaskHt = msaLate::maskForLate(t);
      lnAtt = nullptr;
    } else {
      lnAtt = t.opm0LnHave ? reinterpret_cast<T*>(t.opm0Ln) : nullptr;
    }
  }
  if (!hoist.replay && !updateFirst && !sharded(t) && !shortPair((size_t)t.n * t.n, t.C)
      && roomFor(2 * (size_t)t.Smax * t.n * t.Cm * sizeof(T), {"opm.ln", "msaatt.ln"})) {
    size_t rows = (size_t)t.S * t.n;
    bool opm8FuseLast = false;
    bool opm16Fuse = false, opm8Dual = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool opm8On = fp8TriHopper() && !(getenv("AF3_OPM8") && !atoi(getenv("AF3_OPM8")));
      static const bool opm16FuseOn = !(getenv("AF3_OPM16_FUSE") && !atoi(getenv("AF3_OPM16_FUSE")));
      const int Oopm = (int)M.meta(B + ".outerProductMean.outerChannels", 32);
      const bool noBias = !hasW(B + ".outerProductMean.leftProjectionBias");
      const bool willOpm8 = opm8On && !t.opm0K16 && t.S > OPM_SHALLOW && noBias && gopm::hasPlain8(t.Cm, Oopm, false);
      opm8FuseLast = last && msaLastLnOpt && willOpm8;
      opm16Fuse = opm16FuseOn && !willOpm8 && noBias && gopm::hasPlain(t.Cm, Oopm);
      // (8-bit, a block before the last: inK8Tiled normalises in registers and writes the attention's LayerNorm beside)
      opm8Dual = !last && willOpm8 && gopm::hasDual8(t.Cm, 128);
    }
    if (opm16Fuse || opm8Dual) {
      if (!last) {
        lnAtt = scratch<T>("msaatt.ln", rows * t.Cm);
        lnAttFuse = lnAtt;
      }
    } else if (!opm8FuseLast) {
      lnOpm = scratch<T>("opm.ln", rows * t.Cm);
      if (last && msaLastLnOpt) {
        layerNorm2<float, T>(t.msa, lnOpm, rows, t.Cm,
                             B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset");
      } else {
        lnAtt = scratch<T>("msaatt.ln", rows * t.Cm);
        layerNormDual2<float, T>(t.msa, lnOpm, lnAtt, rows, t.Cm,
                                 B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset",
                                 B + ".msaAttention1.actNormScale", B + ".msaAttention1.actNormOffset");
      }
    }
  }
  if (!updateFirst && !hoist.replay) {
    if (hoist.keep) opm0::begin(t);
    if constexpr (std::is_same_v<T, half>) if (checking) opm0::checkBefore(t, B + ".outerProductMean");
    float* const origMask = t.msaMask;
    if (t.msaLateActive && t.msaMaskHt && (k > 0 || !msaLate::k0Exact())) t.msaMask = t.msaMaskHt;
    outerProductMean<T>(t, B + ".outerProductMean", lnOpm, lnAttFuse,
                        lnAttFuse ? (B + ".msaAttention1.actNormScale") : "",
                        lnAttFuse ? (B + ".msaAttention1.actNormOffset") : "", hoist.keep || checking);
    t.msaMask = origMask;
    if constexpr (std::is_same_v<T, half>) if (checking) opm0::checkAfter(t);
    if (hoist.keep) opm0::done<T>(t, hoist.sig, last ? nullptr : lnAtt, B + ".outerProductMean");
    stage("msa.opm");
    if (k == 0 && t.msaLateActive && msaLate::k0Exact()) {
      t.S = t.msaLateS;
      t.msaMaskHt = msaLate::maskForLate(t);
    }
  }
  if (k == 0 && !updateFirst) opm0::count(t, hoist.replay ? (t.opm0Dcap > 0 ? 3 : 2) : (hoist.keep && t.opm0Have) ? 1 : 0);
  // Preserve the outer product's input and normalization path. In
  // update-first models the last outer product still reads the update.
  if (!last || updateFirst) {
    MSA_OT_PRE = (t.Cm == 64 && !sharded(t)) ? B + ".msaTransition" : std::string(); MSA_OT_DONE = false;
    msaAttention<T>(t, B + ".msaAttention1", "", lnAtt); stage("msa.attention");
    MSA_OT_PRE.clear();
    if (!MSA_OT_DONE)
    transition<T>(t.msa, (size_t)t.S * t.n, t.Cm, 4, B + ".msaTransition", nullptr,
                  t.Smax > 1024 ? NEVER_WHOLE : (size_t)t.Smax * t.n); stage("msa.transition");   // (deep: chunks, msaAttention)
    MSA_OT_DONE = false;
  }
  if (updateFirst) { outerProductMean<T>(t, B + ".outerProductMean"); stage("msa.opm"); }
  LEVER_FLOOR -= pairRoom;
  PAIR16 = t.p16;
  // (a sharded rank short of room: the MSA side's scratch given back before the pair's updates - held into the triangle
  // it was 3.7 GB of a simulated rank of 4's out-of-memory at 12,350 tokens; the pool keeps its pages for them)
  if (sharded(t) && shortPair((size_t)t.n * t.n, t.C)) releaseScratch({ "msaatt.", "opm." });
  if (sharded(t)) sh::pairUpdates<T>(*t.zS, t.zTS, "sh.zT", t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
  else pairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, shortPair((size_t)t.n * t.n, t.C));
  PAIR16 = false;
}

// ---------------------------------------------------------------- pairformer single track
__global__ void logitsLayoutK(const float* flat, float* out, size_t pairs, int heads) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * heads) out[t] = flat[(t % pairs) * heads + t / pairs];
}

template <class T, int MAX_K = 8>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__global__ void __launch_bounds__(256, MAX_K <= 4 ? 8 : MAX_K <= 8 ? 6 : 3)
#else
__global__ void __launch_bounds__(256, MAX_K <= 4 ? 8 : MAX_K <= 8 ? 6 : 4)
#endif
singleSoftmaxWarpK(const float* __restrict__ logits, const float* __restrict__ pairLogits,
                   const float* __restrict__ seqMask, T* __restrict__ P,
                   size_t totalRows, int n, float scale, int ld = 0, size_t plStride = 0) {
  if (!ld) ld = n;
  size_t rowId = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (rowId >= totalRows) return;
  int lane = threadIdx.x & 31;
  const float* L = logits + rowId * ld;
  const float* B = plStride ? (pairLogits + (rowId / n) * plStride + (rowId % n) * n) : (pairLogits + rowId * n);
  float rv[MAX_K];
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    float v = j < n ? __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) : -INFINITY;
    rv[k] = v;
    mx = fmaxf(mx, v);
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    float e = j < n ? expf(rv[k] - mx) : 0.f;
    rv[k] = e;
    sum += e;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  T* Pr = P + rowId * ld;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < ld) Pr[j] = fromF<T>(rv[k] * inv);
  }
}

template <class T>
__global__ void __launch_bounds__(128, 16)
singleSoftmaxK(const float* __restrict__ logits, const float* __restrict__ pairLogits,
               const float* __restrict__ seqMask, T* __restrict__ P,
               int n, float scale, int ld = 0, size_t plStride = 0) {
  // ld: the logits' and P's row stride (0: n), P's columns from n to ld written zero
  if (!ld) ld = n;
  size_t rowId = blockIdx.x;
  const float* L = logits + rowId * ld;
  const float* B = plStride ? (pairLogits + (rowId / n) * plStride + (rowId % n) * n) : (pairLogits + rowId * n);
  extern __shared__ float srow[];
  __shared__ float red[8];
  int tx = threadIdx.x;
  if (n <= 512) {
    float rv[4];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = tx + k * 128;
      if (j < n) {
        float v = __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f);
        rv[k] = v;
        mx = fmaxf(mx, v);
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    if ((tx & 31) == 0) red[tx >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = tx + k * 128;
      if (j < n) {
        float e = expf(rv[k] - mx);
        rv[k] = e;
        sum += e;
      }
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if ((tx & 31) == 0) red[4 + (tx >> 5)] = sum;
    __syncthreads();
    float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = tx + k * 128;
      if (j < ld) P[rowId * ld + j] = j < n ? fromF<T>(rv[k] * inv) : fromF<T>(0.f);
    }
    return;
  }
  float mx = -INFINITY;
  if (n <= 4096) {
    for (int j = tx; j < n; j += 128) {
      float v = __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f);
      srow[j] = v;
      mx = fmaxf(mx, v);
    }
  } else {
    for (int j = tx; j < n; j += 128) mx = fmaxf(mx, __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f));
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((tx & 31) == 0) red[tx >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float sum = 0;
  if (n <= 4096) {
    for (int j = tx; j < n; j += 128) {
      float e = expf(srow[j] - mx);
      srow[j] = e;
      sum += e;
    }
  } else {
    for (int j = tx; j < n; j += 128) sum += expf(__ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) - mx);
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if ((tx & 31) == 0) red[4 + (tx >> 5)] = sum;
  __syncthreads();
  float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  if (n <= 4096) {
    for (int j = tx; j < ld; j += 128)
      P[rowId * ld + j] = j < n ? fromF<T>(srow[j] * inv) : fromF<T>(0.f);
  } else {
    for (int j = tx; j < ld; j += 128)
      P[rowId * ld + j] = j < n ? fromF<T>(expf(__ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) - mx) * inv) : fromF<T>(0.f);
  }
}
template <class T>
inline void launchSingleSoftmax(const float* logits, const float* pairLogits, const float* seqMask, T* P,
                                size_t totalRows, int n, float scale, int ld = 0, size_t plStride = 0) {
  int maxCol = ld ? ld : n;
  unsigned g = (unsigned)((totalRows + 7) / 8);
  if (maxCol <= 96)
    singleSoftmaxWarpK<T, 3><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 128)
    singleSoftmaxWarpK<T, 4><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 256)
    singleSoftmaxWarpK<T, 8><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 384)
    singleSoftmaxWarpK<T, 12><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 512)
    singleSoftmaxWarpK<T, 16><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else
    singleSoftmaxK<T><<<(unsigned)totalRows, 128, (n > 512 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(logits, pairLogits, seqMask, P, n, scale, ld, plStride);
}
template <class T>
__global__ void addQBiasK(T* qkvg, const float* b, int n, int Wd, int ldn = 0) {
  if constexpr (std::is_same_v<T, half>) {
    if ((Wd & 7) == 0) {
      const unsigned Wd8 = (unsigned)Wd >> 3, nq = (unsigned)n * Wd8;
      const unsigned pad8 = ldn > n ? (unsigned)(ldn - n) * 4 * Wd8 : 0;
      const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx >= nq) {
        if (idx < nq + pad8) *reinterpret_cast<uint4*>(qkvg + (size_t)n * 4 * Wd + ((size_t)(idx - nq) << 3)) = make_uint4(0, 0, 0, 0);
        return;
      }
      const unsigned i = idx / Wd8, c = (idx - i * Wd8) << 3;
      uint4 qv = *reinterpret_cast<const uint4*>(qkvg + ((size_t)i * 4 * Wd + c));
      float4 b0 = *reinterpret_cast<const float4*>(b + c), b1 = *reinterpret_cast<const float4*>(b + c + 4);
      half2* q2 = reinterpret_cast<half2*>(&qv);
      float2 x0 = __half22float2(q2[0]), x1 = __half22float2(q2[1]), x2 = __half22float2(q2[2]), x3 = __half22float2(q2[3]);
      q2[0] = __floats2half2_rn(x0.x + b0.x, x0.y + b0.y);
      q2[1] = __floats2half2_rn(x1.x + b0.z, x1.y + b0.w);
      q2[2] = __floats2half2_rn(x2.x + b1.x, x2.y + b1.y);
      q2[3] = __floats2half2_rn(x3.x + b1.z, x3.y + b1.w);
      *reinterpret_cast<uint4*>(qkvg + ((size_t)i * 4 * Wd + c)) = qv;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  qkvg[i * 4 * Wd + c] = fromF<T>(toF(qkvg[i * 4 * Wd + c]) + b[c]);
}
template <class T>
__global__ void gateK(T* o, const T* qkvg, int n, int Wd, float gateBias = 0.f) {
  if constexpr (std::is_same_v<T, half>) {
    if ((Wd & 7) == 0) {
      const unsigned Wd8 = (unsigned)Wd >> 3, idx = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx >= (unsigned)n * Wd8) return;
      const unsigned i = idx / Wd8, c = (idx - i * Wd8) << 3;
      uint4 ov = reinterpret_cast<const uint4*>(o)[idx];
      uint4 gv = *reinterpret_cast<const uint4*>(qkvg + ((size_t)i * 4 * Wd + 3 * Wd + c));
      half2* o2 = reinterpret_cast<half2*>(&ov);
      const half2* g2 = reinterpret_cast<const half2*>(&gv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = __half22float2(o2[k]), g = __half22float2(g2[k]);
        o2[k] = __floats2half2_rn(x.x * sigmH(g.x + gateBias), x.y * sigmH(g.y + gateBias));
      }
      reinterpret_cast<uint4*>(o)[idx] = ov;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  o[t] = fromF<T>(toF(o[t]) * sigm(toF(qkvg[i * 4 * Wd + 3 * Wd + c]) + gateBias));
}
// (opus: the single track's attention in one kernel - the query bias, Q K^T, the pair logits and the mask, the softmax, P V and
// the gate: before, addQBiasK, two batched GEMMs through a [heads][n][n] f32 score and f16 probability, a softmax and gateK.
// A block is one head's 64 queries, a warp 16 of them; the head's keys (rows) and values (transposed) sit in shared memory
// whole; the softmax online over 64-key tiles, exp as the softmax kernel's. d <= 32 and a multiple of 8, f16. AF3_ST_FUSED=0 off)
__device__ __forceinline__ void stMma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void stLdsmT2(uint32_t& b0, uint32_t& b1, const half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ uint32_t stPack(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
// (gemini #685, AF3_ST90=1 default under --approx=2 / 0 off: Hopper TMA + WGMMA single-track attention for D=24, heads=16, PH=true.
// NWG=1 (128t, 64 Q-rows/CTA, 49 KiB SMEM, 4 CTAs/SM): f32-accum QK + ex2.approx.ftz.f32 + f32-accum PV with V cols 24..31 = 1.0f
// (0x3c00) so m64n32k16 computes [O | l] in one WGMMA. QK(scaleD=0) overlaps ldsm4x(Bias); Bias evict_first, K/V evict_last.)
namespace st90 {
struct Params {
  CUtensorMap mb;
  CUtensorMap mkv;
  const half* qkvg;
  const float* qBias;
  const float* seqMask;
  half* out;
  int n;
  float scale;
  float gateBias;
};
constexpr int NST = 3;
template <int NWG> constexpr int stgBytes() { return NWG * 8192 + 8192; }
template <int NWG> constexpr int smemBytes() { return NST * stgBytes<NWG>() + 1024; }
constexpr uint64_t EVICT_FIRST = 0x12F0000000000000ull;
constexpr uint64_t EVICT_LAST  = 0x14F0000000000000ull;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t toU32(__half2 h) { uint32_t r; memcpy(&r, &h, 4); return r; }
__device__ __forceinline__ __half2 toH2(uint32_t u) { __half2 r; memcpy(&r, &u, 4); return r; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return toU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void barInit(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2Hint(uint32_t dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma3Hint(uint32_t dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#endif

template <int NWG>
__global__ void __launch_bounds__(128 * NWG, NWG == 1 ? 4 : 2) singleAttn90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int D = 24, Wd = 16 * D, ld = 4 * Wd;
  constexpr int K_OFF = NWG * 8192, V_OFF = K_OFF + 4096, STG = V_OFF + 4096, BARS = NST * STG;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BARS);

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  const int qg = (int)blockIdx.x, h = (int)blockIdx.y, n = p.n;
  const int ctaQ0 = qg * (64 * NWG), q0 = ctaQ0 + wg * 64, tiles = (n + 63) >> 6;
  const bool hasW1 = (NWG == 2) && (ctaQ0 + 64 < n);

  // Permanent chunk 3 (cols 24..31): 0x0000 for K, 0x3c00 (1.0f) for V across all 3 stages
  for (int idx = tid; idx < NST * 64; idx += 128 * NWG) {
    const int s = idx >> 6, r = idx & 63;
    const int pChunk = 3 ^ ((r >> 1) & 3);
    const uint32_t off = (uint32_t)(r * 64 + (pChunk << 4));
    *reinterpret_cast<uint4*>(smem + s * STG + K_OFF + off) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(smem + s * STG + V_OFF + off) = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) barInit(full + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueStage = [&](int t, int s) __attribute__((always_inline)) {
    const uint32_t base = su(smem) + (uint32_t)(s * STG);
    const uint32_t bBytes = (NWG == 2 && hasW1) ? 16384u : 8192u;
    barExpect(full + s, bBytes + 3072u + 3072u);
    tma3Hint(base, &p.mb, full + s, t * 64, ctaQ0, h, EVICT_FIRST);
    if constexpr (NWG == 2) {
      if (hasW1) tma3Hint(base + 8192u, &p.mb, full + s, t * 64, ctaQ0 + 64, h, EVICT_FIRST);
    }
    tma2Hint(base + K_OFF, &p.mkv, full + s, Wd + h * D,     t * 64, EVICT_LAST);
    tma2Hint(base + V_OFF, &p.mkv, full + s, 2 * Wd + h * D, t * 64, EVICT_LAST);
  };

  if (tid == 0) {
    const int pre = (tiles < NST) ? tiles : NST;
    for (int t = 0; t < pre; ++t) issueStage(t, t);
  }

  constexpr float LOG2E = 1.4426950408889634f;
  const float sScale = p.scale * LOG2E;
  const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
  uint32_t qa[2][4];
  auto loadQ2 = [&](int r, int c) -> uint32_t {
    if (r >= n || c >= D) return 0u;
    const float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(p.qkvg + (size_t)r * ld + h * D + c)));
    const float2 qb = __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + c));
    return pack2(f.x + qb.x, f.y + qb.y);
  };
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int c = ks * 16 + tig * 2;
    qa[ks][0] = loadQ2(r0, c);     qa[ks][1] = loadQ2(r1, c);
    qa[ks][2] = loadQ2(r0, c + 8); qa[ks][3] = loadQ2(r1, c + 8);
  }

  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const uint32_t wgBiasOff = (NWG == 2 && wg == 1 && hasW1) ? 8192u : 0u;
  float acc[16] = {};
  float m0 = -INFINITY, m1 = -INFINITY;

  int st = 0; uint32_t ph = 0u;
#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    barWait(full + st, ph);
    const uint32_t stBase = smBase + (uint32_t)(st * STG);
    const uint64_t dk0 = D64_HI | (uint64_t)(((stBase + K_OFF) >> 4) & 0x3fffu);
    float S[32];
    wgFence();
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(S[0]),"=f"(S[1]),"=f"(S[2]),"=f"(S[3]),"=f"(S[4]),"=f"(S[5]),"=f"(S[6]),"=f"(S[7]),
                   "=f"(S[8]),"=f"(S[9]),"=f"(S[10]),"=f"(S[11]),"=f"(S[12]),"=f"(S[13]),"=f"(S[14]),"=f"(S[15]),
                   "=f"(S[16]),"=f"(S[17]),"=f"(S[18]),"=f"(S[19]),"=f"(S[20]),"=f"(S[21]),"=f"(S[22]),"=f"(S[23]),
                   "=f"(S[24]),"=f"(S[25]),"=f"(S[26]),"=f"(S[27]),"=f"(S[28]),"=f"(S[29]),"=f"(S[30]),"=f"(S[31])
                 : "r"(qa[0][0]),"r"(qa[0][1]),"r"(qa[0][2]),"r"(qa[0][3]), "l"(dk0));
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(S[0]),"+f"(S[1]),"+f"(S[2]),"+f"(S[3]),"+f"(S[4]),"+f"(S[5]),"+f"(S[6]),"+f"(S[7]),
                   "+f"(S[8]),"+f"(S[9]),"+f"(S[10]),"+f"(S[11]),"+f"(S[12]),"+f"(S[13]),"+f"(S[14]),"+f"(S[15]),
                   "+f"(S[16]),"+f"(S[17]),"+f"(S[18]),"+f"(S[19]),"+f"(S[20]),"+f"(S[21]),"+f"(S[22]),"+f"(S[23]),
                   "+f"(S[24]),"+f"(S[25]),"+f"(S[26]),"+f"(S[27]),"+f"(S[28]),"+f"(S[29]),"+f"(S[30]),"+f"(S[31])
                 : "r"(qa[1][0]),"r"(qa[1][1]),"r"(qa[1][2]),"r"(qa[1][3]), "l"(dk0 + 2ull));
    wgCommit();
    uint32_t B[16];
#pragma unroll
    for (int nb = 0; nb < 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, stBase + wgBiasOff + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      B[2 * nb + 0] = r4[0]; B[2 * nb + 1] = r4[1];
      B[2 * nb + 2] = r4[2]; B[2 * nb + 3] = r4[3];
    }
    wgWait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(S[i]));
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const float2 b0 = __half22float2(toH2(B[2 * nb + 0]));
      const float2 b1 = __half22float2(toH2(B[2 * nb + 1]));
      S[4 * nb + 0] = fmaf(S[4 * nb + 0], sScale, b0.x * LOG2E);
      S[4 * nb + 1] = fmaf(S[4 * nb + 1], sScale, b0.y * LOG2E);
      S[4 * nb + 2] = fmaf(S[4 * nb + 2], sScale, b1.x * LOG2E);
      S[4 * nb + 3] = fmaf(S[4 * nb + 3], sScale, b1.y * LOG2E);
    }
    if (p.seqMask) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int jg = t * 64 + nb * 8 + tig * 2;
        if (jg < n) {
          const float mk0 = (1e9f * LOG2E) * (__ldg(p.seqMask + jg) - 1.f);
          S[4 * nb + 0] += mk0; S[4 * nb + 2] += mk0;
        }
        if (jg + 1 < n) {
          const float mk1 = (1e9f * LOG2E) * (__ldg(p.seqMask + jg + 1) - 1.f);
          S[4 * nb + 1] += mk1; S[4 * nb + 3] += mk1;
        }
      }
    }
    if (t == tiles - 1) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int jg = t * 64 + nb * 8 + tig * 2;
        if (jg >= n)     { S[4 * nb + 0] = -INFINITY; S[4 * nb + 2] = -INFINITY; }
        if (jg + 1 >= n) { S[4 * nb + 1] = -INFINITY; S[4 * nb + 3] = -INFINITY; }
      }
    }

    float tm0 = m0, tm1 = m1;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      tm0 = fmaxf(tm0, fmaxf(S[4 * nb + 0], S[4 * nb + 1]));
      tm1 = fmaxf(tm1, fmaxf(S[4 * nb + 2], S[4 * nb + 3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(~0u, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(~0u, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(~0u, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(~0u, tm1, 2));
    if (t != 0) {
      const float sc0 = (m0 == -INFINITY) ? 0.f : ex2f(m0 - tm0);
      const float sc1 = (m1 == -INFINITY) ? 0.f : ex2f(m1 - tm1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[4 * j + 0] *= sc0; acc[4 * j + 1] *= sc0;
        acc[4 * j + 2] *= sc1; acc[4 * j + 3] *= sc1;
      }
    }
    m0 = tm0; m1 = tm1;
    const float sub0 = (m0 == -INFINITY) ? 0.f : m0;
    const float sub1 = (m1 == -INFINITY) ? 0.f : m1;
    uint32_t P[16];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      P[2 * nb + 0] = pack2(ex2f(S[4 * nb + 0] - sub0), ex2f(S[4 * nb + 1] - sub0));
      P[2 * nb + 1] = pack2(ex2f(S[4 * nb + 2] - sub1), ex2f(S[4 * nb + 3] - sub1));
    }

    const uint32_t vLo = (uint32_t)(((stBase + V_OFF) >> 4) & 0x3fffu);
#pragma unroll
    for (int j = 0; j < 16; ++j) asm volatile("" : "+f"(acc[j]));
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(P[i]));
    wgFence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t* z = P + 4 * kk;
      const uint64_t dv = D64_HI | (uint64_t)(vLo + (uint32_t)(kk * 64));
      asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
                   : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),
                     "+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),
                     "+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),
                     "+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15])
                   : "r"(z[0]),"r"(z[1]),"r"(z[2]),"r"(z[3]), "l"(dv));
    }
    wgCommit();
    wgWait0();
#pragma unroll
    for (int j = 0; j < 16; ++j) asm volatile("" : "+f"(acc[j]));

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0 && t + NST < tiles) issueStage(t + NST, st);
    if (++st == NST) { st = 0; ph ^= 1u; }
  }

  if (q0 >= n) return;
  const float inv0 = acc[12] > 0.f ? (1.f / acc[12]) : 0.f;
  const float inv1 = acc[14] > 0.f ? (1.f / acc[14]) : 0.f;
#pragma unroll
  for (int et = 0; et < 3; ++et) {
    const int c = et * 8 + tig * 2;
    if (r0 < n) {
      const float2 ov0 = __half22float2(__floats2half2_rn(acc[4 * et + 0] * inv0, acc[4 * et + 1] * inv0));
      const float2 gv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(p.qkvg + (size_t)r0 * ld + 3 * Wd + h * D + c)));
      *reinterpret_cast<half2*>(p.out + (size_t)r0 * Wd + h * D + c) =
          __floats2half2_rn(ov0.x * sigmH(gv0.x + p.gateBias), ov0.y * sigmH(gv0.y + p.gateBias));
    }
    if (r1 < n) {
      const float2 ov1 = __half22float2(__floats2half2_rn(acc[4 * et + 2] * inv1, acc[4 * et + 3] * inv1));
      const float2 gv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(p.qkvg + (size_t)r1 * ld + 3 * Wd + h * D + c)));
      *reinterpret_cast<half2*>(p.out + (size_t)r1 * Wd + h * D + c) =
          __floats2half2_rn(ov1.x * sigmH(gv1.x + p.gateBias), ov1.y * sigmH(gv1.y + p.gateBias));
    }
  }
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encoder() {
  static LF_TLS EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
#if CUDART_VERSION >= 12050
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));
#else
    CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q));
#endif
    if (ptr && q == cudaDriverEntryPointSuccess) fn = (EncodeFn)ptr;
  }
  return fn;
}

inline bool run(const half* qkvg, const float* qBias, const float* pl, size_t plHead, const float* seqMask,
                half* o, int n, int heads, float scale, float gateBias) {
  static const int env = getenv("AF3_ST90") ? atoi(getenv("AF3_ST90")) : -1;
  const bool on = lfmath::allowApprox2() && (env != 0);
  static const int minN = getenv("AF3_ST90_MIN") ? atoi(getenv("AF3_ST90_MIN")) : 320;
  if (!on || !hopperKernels() || heads != 16 || n < minN || (n & 7) != 0 || (plHead & 7) != 0) return false;
  // In 16-bit (--no-fp8), qt1==16 (961..1,024 tokens) loses on SXM (measured, cause unknown: 960 -2.97 ms 6/6, 992 +5.05 1/6,
  // 1,000 +1.45 1/6 [+6.28 R10 0/6], 1,008 +4.02 0/6, 1,024 +0.52 2/6, 1,032 -3.92 5/6). AF3_ST90=2 overrides for testing.
  if (env != 2 && !fp8TriHopper() && ((n + 63) >> 6) == 16) return false;
  if (((uintptr_t)pl & 15) != 0 || ((uintptr_t)qkvg & 15) != 0) return false;
  constexpr int smem = smemBytes<1>();
  if (!fitsSmem(smem)) return false;
  EncodeFn enc = encoder();
  if (!enc) return false;
  Params p{};
  const cuuint64_t gdim3[3] = { (cuuint64_t)n, (cuuint64_t)n, 16ull };
  const cuuint64_t gstr3[2] = { (cuuint64_t)n * 2ull, (cuuint64_t)plHead * 2ull };
  const cuuint32_t bdim3[3] = { 64u, 64u, 1u }, estr3[3] = { 1u, 1u, 1u };
  if (enc(&p.mb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<float*>(pl), gdim3, gstr3, bdim3, estr3,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
  constexpr int Wd = 16 * 24, ld = 4 * Wd;
  const cuuint64_t gdim2[2] = { (cuuint64_t)ld, (cuuint64_t)n };
  const cuuint64_t gstr2[1] = { (cuuint64_t)ld * 2ull };
  const cuuint32_t bdim2[2] = { 24u, 64u }, estr2[2] = { 1u, 1u };
  if (enc(&p.mkv, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(qkvg), gdim2, gstr2, bdim2, estr2,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
  p.qkvg = qkvg; p.qBias = qBias; p.seqMask = MASK_ALL_ONES ? nullptr : seqMask;
  p.out = o; p.n = n; p.scale = scale; p.gateBias = gateBias;
  static LF_TLS bool g1 = false;
  if (!g1) { smemAttrNamed(singleAttn90K<1>, smem, "singleAttn90K<1>"); g1 = true; }
  singleAttn90K<1><<<dim3((unsigned)((n + 63) >> 6), 16u), 128, smem, STREAM>>>(p);
  return true;
}
} // namespace st90
// (claude, BPF: each warp's pair-logit tile - its 16 rows x 64 keys, f32 - staged in shared memory by cp.async one tile AHEAD, the
// first under the K/V fill: the kernel was latency-bound on those loads (ncu 1400 16b: 108 us, DRAM 31%, long-scoreboard 51% of
// samples). 4 KB a warp, 16-byte chunks XOR-swizzled by row (conflict-free float2 reads). The same values, read in the same
// order into the same arithmetic: the same bytes. AF3_ST_BPF=0 off)
// (claude, PERS: a persistent grid of one block an SM, each taking a contiguous run of (head, 16*QG-query group) items - one head's
// items share its K/V copy, filled once a run instead of once a group (ncu 1400 16b: the fill was 24% of the samples, 704 blocks
// each refilling 135 KB); the per-group arithmetic and merge unchanged: the same bytes. AF3_ST_PERS=0 off)
// (claude, PH - AF3_ST_PLH: the pair logits f16 in memory - written so by tin90K's LNH / lnh90K, half the bytes both ways - and
// widened to f32 as they leave the staged tile; plHead in halves. BPF only)
template <int D, bool WF = false, int QG = 1, bool BPF = false, bool PERS = false, bool PH = false>     // WF: the K/V fill by cp.async; QG: 16-query groups a block sharing K/V
__global__ void __launch_bounds__(256 * QG) singleAttnFusedK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
    const float* __restrict__ pl, size_t plHead, const float* __restrict__ seqMask, half* __restrict__ o,
    int n, int heads, float scale, float gateBias) {
  // (a block: one head's 16 queries; its warps split the 64-key tiles, their running max, sum and P V merged at the end)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KS = D;                          // key row stride in halves: 12 words at D = 24 - the fragment loads conflict-free
  const int Wd = heads * D, ld = 4 * Wd, NW = blockDim.x >> 5;
  const int nGroups = (n + 16 * QG - 1) / (16 * QG), items = PERS ? heads * nGroups : 1;
  const int itBeg = PERS ? (int)((long long)blockIdx.x * items / gridDim.x) : 0;
  const int itEnd = PERS ? (int)((long long)(blockIdx.x + 1) * items / gridDim.x) : 1;
  int hPrev = -1;
  for (int it = itBeg; it < itEnd; ++it) {
  const int h = PERS ? it / nGroups : (int)blockIdx.y;
  const int qgx = PERS ? it % nGroups : (int)blockIdx.x;
  const int NWK = (QG == 1) ? NW : (QG == 2) ? (NW >> 1) : (NW / QG);   // QG query groups of 16 share K/V
  const int NP = (n + 63) & ~63;
  extern __shared__ __align__(16) uint8_t stSm[];
  half* Ks = reinterpret_cast<half*>(stSm);                     // [NP][KS]
  half* Vs = Ks + (size_t)NP * KS;                              // [NP][KS]: rows, read transposed by ldmatrix
  float* Mw = reinterpret_cast<float*>(Vs + (size_t)NP * KS);   // [NW][16]
  float* Lw = Mw + NW * 16;                                     // [NW][16]
  float* Aw = Lw + NW * 16;                                     // [NW][16][D]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float* Bw = BPF ? Aw + NW * 16 * D + warp * 16 * 64 : nullptr;   // (BPF) this warp's [16][64] logit tile, chunks swizzled
  const bool doFill = h != hPrev;
  if (PERS && doFill && hPrev >= 0) __syncthreads();   // (every warp done with the last head's K/V)
  hPrev = h;
  if (!doFill) {
  } else if constexpr (WF) {
    // the block's K/V copies all in flight at once (cp.async, zero-filled past n) - the plain fill was ~17 dependent L2 round trips
    for (int idx = threadIdx.x; idx < NP * (D / 8); idx += blockDim.x) {
      const int j = idx / (D / 8), c = (idx % (D / 8)) * 8;
      const int src = j < n ? 16 : 0;
      const half* kg = qkvg + (size_t)(j < n ? j : 0) * ld + Wd + h * D + c;
      const uint32_t ks = (uint32_t)__cvta_generic_to_shared(Ks + (size_t)j * KS + c);
      const uint32_t vs = (uint32_t)__cvta_generic_to_shared(Vs + (size_t)j * KS + c);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(ks), "l"(kg), "r"(src) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(vs), "l"(kg + Wd), "r"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  } else {
  for (int idx = threadIdx.x; idx < NP * (D / 8); idx += blockDim.x) {
    const int j = idx / (D / 8), c = (idx % (D / 8)) * 8;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < n) {
      kv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + Wd + h * D + c);
      vv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + 2 * Wd + h * D + c);
    }
    *reinterpret_cast<uint4*>(Ks + (size_t)j * KS + c) = kv;
    *reinterpret_cast<uint4*>(Vs + (size_t)j * KS + c) = vv;
  }
  }
  const int wq = (QG == 1) ? 0 : (QG == 2) ? (warp >= NWK ? 1 : 0) : (warp / NWK);
  const int wk = (QG == 1) ? warp : (QG == 2) ? (warp >= NWK ? warp - NWK : warp) : (warp % NWK);
  const int i0 = (QG == 1) ? (qgx * 16) : (qgx * 16 * QG + wq * 16), r0 = i0 + g, r1 = i0 + g + 8;
  auto qp = [&](int r, int c) -> uint32_t {
    if (r >= n || c >= D) return 0u;
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + h * D + c));
    return stPack(f.x + __ldg(qBias + h * D + c), f.y + __ldg(qBias + h * D + c + 1));
  };
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int c = ks * 16 + 2 * t;
    qa[ks][0] = qp(r0, c); qa[ks][1] = qp(r1, c); qa[ks][2] = qp(r0, c + 8); qa[ks][3] = qp(r1, c + 8);
  }
  const float* pl0 = pl + (size_t)h * plHead + (size_t)min(r0, n - 1) * n;
  const float* pl1 = pl + (size_t)h * plHead + (size_t)min(r1, n - 1) * n;
  // (BPF) a tile's copies: lane -> (row, 16-byte chunk) pairs, 16 rows x 16 chunks = 8 a lane; 4-byte copies when a row is not
  // 16-byte aligned (n % 4 or an odd head stride); past n zero-filled (the arithmetic masks those keys itself)
  static_assert(!PH || BPF, "singleAttnFusedK PH needs BPF");
  const bool bv16 = PH ? ((n & 7) == 0) && ((plHead & 7) == 0) && ((reinterpret_cast<uintptr_t>(pl) & 15) == 0)
                       : ((n & 3) == 0) && ((plHead & 3) == 0) && ((reinterpret_cast<uintptr_t>(pl) & 15) == 0);
  auto bIssueAt = [&](int kt, int hh, int ii0) {
    if constexpr (PH) {
      // ([16 rows][64 keys] halves: 8 chunks of 16 B a row, XOR-swizzled by row - 4 a lane)
      const half* plh = reinterpret_cast<const half*>(pl);
      const uint32_t base = (uint32_t)__cvta_generic_to_shared(Bw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int idx = lane + 32 * k, row = idx >> 3, ch = idx & 7;
        const int gr = min(ii0 + row, n - 1);
        const size_t off = (size_t)hh * plHead + (size_t)gr * n + kt + ch * 8;
        const uint32_t so = (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
        if (bv16) {
          const int left = n - (kt + ch * 8), bytes = left >= 8 ? 16 : left > 0 ? left * 2 : 0;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(base + so), "l"(plh + (bytes ? off : 0)), "r"(bytes) : "memory");
        } else {
          __align__(16) half v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = kt + ch * 8 + e < n ? plh[off + e] : __float2half_rn(0.f);
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(Bw) + so) = *reinterpret_cast<const uint4*>(v);
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    } else if constexpr (BPF) {
      const uint32_t base = (uint32_t)__cvta_generic_to_shared(Bw);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int idx = lane + 32 * k, row = idx >> 4, ch = idx & 15;
        const int gr = min(ii0 + row, n - 1);
        const size_t off = (size_t)hh * plHead + (size_t)gr * n + kt + ch * 4;   // (an offset: no pointer formed past the end - ChatGPT)
        const uint32_t dst = base + (uint32_t)(row * 256 + ((ch ^ ((row & 7) << 1)) << 4));
        if (bv16) {
          const int left = n - (kt + ch * 4), bytes = left >= 4 ? 16 : left > 0 ? left * 4 : 0;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(pl + (bytes ? off : 0)), "r"(bytes) : "memory");
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int j = kt + ch * 4 + e, bytes = j < n ? 4 : 0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst + 4 * e), "l"(pl + (bytes ? off + e : 0)), "r"(bytes) : "memory");
          }
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  };
  auto bIssue = [&](int kt) { bIssueAt(kt, h, i0); };
  if constexpr (BPF) { if (wk * 64 < NP) bIssue(wk * 64); }
  if constexpr (WF || BPF) asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float acc[D / 8][4];
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.f;
  for (int kt = wk * 64; kt < NP; kt += NWK * 64) {
    // the pair logits and mask first: their loads in flight under Q K^T
    float bz[8][4];
    if constexpr (BPF) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cc = nt * 8 + 2 * t, ch = cc >> 2, w = cc & 3;
        float2 v0, v1;
        if constexpr (PH) {
          const uint8_t* bb = reinterpret_cast<const uint8_t*>(Bw);
          v0 = __half22float2(*reinterpret_cast<const __half2*>(bb + g * 128 + ((nt ^ (g & 7)) << 4) + 4 * t));
          v1 = __half22float2(*reinterpret_cast<const __half2*>(bb + (g + 8) * 128 + ((nt ^ (g & 7)) << 4) + 4 * t));
        } else {
        v0 = *reinterpret_cast<const float2*>(Bw + g * 64 + ((ch ^ ((g & 7) << 1)) << 2) + w);
        v1 = *reinterpret_cast<const float2*>(Bw + (g + 8) * 64 + ((ch ^ (((g + 8) & 7) << 1)) << 2) + w);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int j = kt + nt * 8 + 2 * t + e;
          if (j < n) {
            const float mk = 1e9f * (__ldg(seqMask + j) - 1.f);
            bz[nt][e] = (e ? v0.y : v0.x) + mk; bz[nt][2 + e] = (e ? v1.y : v1.x) + mk;
          } else bz[nt][e] = bz[nt][2 + e] = -INFINITY;
        }
      }
      __syncwarp();
      if (kt + NWK * 64 < NP) bIssue(kt + NWK * 64);
    } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kt + nt * 8 + 2 * t + e;
        if (j < n) {
          const float mk = 1e9f * (__ldg(seqMask + j) - 1.f);
          bz[nt][e] = __ldg(pl0 + j) + mk; bz[nt][2 + e] = __ldg(pl1 + j) + mk;
        } else bz[nt][e] = bz[nt][2 + e] = -INFINITY;
      }
    }
    float S[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;
      const half* kr = Ks + (size_t)(kt + nt * 8 + g) * KS;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c = ks * 16 + 2 * t;
        if (ks * 16 >= D) continue;
        const uint32_t b0 = c < D ? *reinterpret_cast<const uint32_t*>(kr + c) : 0u;
        const uint32_t b1 = c + 8 < D ? *reinterpret_cast<const uint32_t*>(kr + c + 8) : 0u;
        stMma(S[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        S[nt][e] = bz[nt][e] == -INFINITY ? -INFINITY : S[nt][e] * scale + bz[nt][e];
        S[nt][2 + e] = bz[nt][2 + e] == -INFINITY ? -INFINITY : S[nt][2 + e] * scale + bz[nt][2 + e];
        mx0 = fmaxf(mx0, S[nt][e]); mx1 = fmaxf(mx1, S[nt][2 + e]);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
    const float c0 = expf(m0 - mx0), c1 = expf(m1 - mx1);
    m0 = mx0; m1 = mx1; l0 *= c0; l1 *= c1;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) { acc[dt][0] *= c0; acc[dt][1] *= c0; acc[dt][2] *= c1; acc[dt][3] *= c1; }
    uint32_t pa[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float e0 = expf(S[nt][0] - m0), e1 = expf(S[nt][1] - m0), e2 = expf(S[nt][2] - m1), e3 = expf(S[nt][3] - m1);
      l0 += e0 + e1; l1 += e2 + e3;
      pa[nt][0] = stPack(e0, e1); pa[nt][1] = stPack(e2, e3);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        uint32_t b0, b1;     // (lanes 0-15 address the 16 key rows; 16-31 repeat them - ignored by x2)
        stLdsmT2(b0, b1, Vs + (size_t)(kt + kk * 16 + (lane & 15)) * KS + dt * 8);
        stMma(acc[dt], pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
      }
    if constexpr (BPF) { asm volatile("cp.async.wait_all;\n" ::: "memory"); __syncwarp(); }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  if (t == 0) { Mw[warp * 16 + g] = m0; Mw[warp * 16 + g + 8] = m1; Lw[warp * 16 + g] = l0; Lw[warp * 16 + g + 8] = l1; }
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) {
    const int c = dt * 8 + 2 * t;
    Aw[(warp * 16 + g) * D + c] = acc[dt][0]; Aw[(warp * 16 + g) * D + c + 1] = acc[dt][1];
    Aw[(warp * 16 + g + 8) * D + c] = acc[dt][2]; Aw[(warp * 16 + g + 8) * D + c + 1] = acc[dt][3];
  }
  __syncthreads();
  // the merge: a thread an output pair (row, two channels), then o rounded to f16 and gated as gateK
  for (int idx = threadIdx.x; idx < 16 * QG * (D / 2); idx += blockDim.x) {
    const int rq = idx / (D / 2), c = (idx % (D / 2)) * 2;
    const int r = (QG == 1) ? (i0 + rq) : (qgx * 16 * QG + rq);
    const int rr = (QG == 1) ? rq : (rq & 15), w0 = (QG == 1) ? 0 : (rq >> 4) * NWK;
    if (r >= n) continue;
    float M = -INFINITY;
    for (int w = w0; w < w0 + NWK; ++w) M = fmaxf(M, Mw[w * 16 + rr]);
    float L = 0.f, a0 = 0.f, a1 = 0.f;
    for (int w = w0; w < w0 + NWK; ++w) {
      const float f = Mw[w * 16 + rr] == -INFINITY ? 0.f : expf(Mw[w * 16 + rr] - M);
      L += Lw[w * 16 + rr] * f; a0 += Aw[(w * 16 + rr) * D + c] * f; a1 += Aw[(w * 16 + rr) * D + c + 1] * f;
    }
    const float inv = 1.f / L;
    const float2 ov = __half22float2(__floats2half2_rn(a0 * inv, a1 * inv));
    const float2 gv = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + 3 * Wd + h * D + c));
    *reinterpret_cast<__half2*>(o + (size_t)r * Wd + h * D + c) = __floats2half2_rn(ov.x * sigmH(gv.x + gateBias), ov.y * sigmH(gv.y + gateBias));
  }
  if constexpr (PERS) __syncthreads();   // (the merge done before the next item's Mw / Lw / Aw)
  }
#endif
}
// OpenDDE's refiner and confidence blocks add one precomputed [i][j] bias to every head's logits
__global__ void addBiasHeadsK(float* pl, const float* bias, size_t pairs, int heads) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((pairs & 3) == 0) {
    size_t p4 = pairs >> 2;
    if (p >= p4) return;
    float4 b = reinterpret_cast<const float4*>(bias)[p];
    for (int h = 0; h < heads; ++h) {
      float4* dst = reinterpret_cast<float4*>(pl + (size_t)h * pairs) + p;
      float4 v = *dst;
      v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
      *dst = v;
    }
    return;
  }
  if (p < pairs) {
    float b = bias[p];
    for (int h = 0; h < heads; ++h) pl[(size_t)h * pairs + p] += b;
  }
}
// phase 3 (LNH): the logits' buffer, made by the next block's first tin90K; phase 1: only the pair logits (the one read of the pair), returned; phase 2: the rest, from `plGiven` - the whole-pair
// form's two halves, for the trunk's second stream (pairformerBlockAt)
// (a forked track's logits: never in a shared slot - they live across the pair updates the main stream runs beside the second
// stream's half, which take the shared slots; a plain "st.pl" once past 32 MB in an earlier, longer job keeps its slot -
// SHARED_SLOT - so a later short fork would share it too. "st." still releases it - scheduleSingleTrack)
inline LF_TLS bool ST_PL_PRIVATE = false;
inline LF_TLS int ST_SLOT = 0;   // (AF3_ST_LAG: this block's logits parity - see singleTrackJoin)
// (claude, AF3_ST_PLH=1: the single track's pair logits stored f16 - half the bytes written by tin90K's LNH / lnh90K and read
// by singleAttnFusedK's staged tiles; a minor rounding (11-bit mantissa) of logits that are summed into f32 scores. Where the
// fused BPF attention and lnh90K / LNH make them: a Hopper card, a half track, 128 channels, 16 heads of 24, no extra bias,
// the sequential block, unsharded, to the fused kernel's 1,408 tokens. One answer for every phase of a block)
inline bool stPlHalf(int n, int C, int heads, int d, const float* extraBias, int shardLo, bool parallel, bool halfT) {
  // (default: with --approx=2 (lfmath::allowApprox2) on Hopper - GH200 q255 8a2 400 / 1000 / 1400 -0.6 / -2.0 / -3.1 ms trunk a 3-pass
  // R2; H100 SXM (Gemini) 6/6 cells, 12/12 ABBA pairs: 8a2 400 / 1000 / 1400 -0.35 / -4.80 / -2.68, 16a2 -0.20 / -2.27 / -3.93 ms;
  // erk2_atp 64 seeds R10 8a2: ligand pLDDT -0.24 +- 0.17, CA +0.04, ranking / ipTM level - within seed spread. AF3_ST_PLH=0 / 1 forces)
  static const int env = getenv("AF3_ST_PLH") ? atoi(getenv("AF3_ST_PLH")) : -1;
  const bool on = env >= 0 ? env != 0 : lfmath::allowApprox2();       // (level 2, where it was measured)
  static const bool fusedOn = !(getenv("AF3_ST_FUSED") && !atoi(getenv("AF3_ST_FUSED")));
  static const bool bpfOff = getenv("AF3_ST_BPF") && !atoi(getenv("AF3_ST_BPF"));
  static const bool wf1Off = getenv("AF3_ST_WF1") && !atoi(getenv("AF3_ST_WF1"));
  static const bool persOff = getenv("AF3_ST_PERS") && !atoi(getenv("AF3_ST_PERS"));     // (PH has the persistent QG 2 and the QG 1 forms only - ChatGPT)
  static const int fmax = getenv("AF3_ST_FUSED_MAX") ? atoi(getenv("AF3_ST_FUSED_MAX")) : 1408;
  static const bool lnh90On = !(getenv("AF3_LNH90") && !atoi(getenv("AF3_LNH90")));
  return on && halfT && hopperKernels() && fusedOn && !bpfOff && !wf1Off && !persOff && lnh90On && C == 128 && heads == 16 && d == 24 && !extraBias &&
         shardLo < 0 && !parallel && n <= fmax && n >= h90Min();
}
template <class T>
float* singleTrack(float* single, const float* pair, const float* seqMask, int n, int C, int Cs,
                 const std::string& B, const float* extraBias = nullptr, int shardLo = -1, int phase = 0, float* plGiven = nullptr) {
  // shardLo >= 0: several GPUs on a sharded pair (sharded.cuh) - `pair` is this rank's slab, rows from shardLo; the
  // query-row blocks are this rank's rows, their outputs all-gathered
  // a bf16 pair (PAIR16) is read here only for the pair logits; everything else is the f32 single
  const bool pair16 = PAIR16;
  struct F32Scope { bool was; F32Scope() : was(PAIR16) { PAIR16 = false; } ~F32Scope() { PAIR16 = was; } } f32Scope;
  // chai-1's parallel block: the gate is sigmoid(g + 1) (its gating linear's bias, a constant) and the
  // transition reads the block's INPUT single, s = s0 + attention(s0) + transition(s0)
  const bool parallel = M.flag("trunk.dialect.parallelPairformer");
  const float gateBias = parallel ? 1.f : 0.f;
  T* trn = parallel ? scratch<T>("st.trn", (size_t)n * Cs) : nullptr;
  auto singleTransition = [&]() {
    // (Mol-1's single outgrows f16 - 3e5 on 6MRR - and its transition's f16 widening overflows: dialect.js)
    if (!trn && M.flag("trunk.dialect.singleTransitionF32")) { transition<float>(single, n, Cs, 4, B + ".singleTransition"); return; }
    // Hopper, f16, AlphaFold 3's widths (384 -> 2 x 1536), up to 448 tokens: the widening and its SwiGLU in one wgmma kernel -
    // upswiglu90.cuh's persistent f16 form, as the diffusion transformer's transition takes it. The [n, 2I] widening is never
    // written and the track is one launch shorter beside the pair chain, whose blocks it holds up for as long as it is alive
    // (a GH200 at 261 tokens: trunk 206.8 -> 204.4 ms 8-bit, 245.7 -> 244.7 16-bit). Not byte-identical to the two passes: the
    // same f16 input and weights, but the SiLU and the product are formed on the f32 accumulators and rounded to f16 once at
    // the store (the two passes round the widening to f16 first), and the products are summed in wgmma's order, not
    // cuBLASLt's. Past 448 tokens it measured level (522: 859.9 -> 860.4, 1036.9 -> 1038.2) and the two passes stay.
    // AF3_ST_UPSW=0: the two passes at every length
    if constexpr (std::is_same_v<T, half>) {
      static const bool stUpSw = !(getenv("AF3_ST_UPSW") && !atoi(getenv("AF3_ST_UPSW")));
      const std::string pre = B + ".singleTransition";
      const size_t w1 = lenW(pre + ".transition1");
      const int I = (int)(w1 / (2 * (size_t)Cs));
      if (!trn && stUpSw && !RESIDUAL_INTO && n <= 448 && Cs == 384 && I == 1536 && w1 == (size_t)2 * I * Cs &&
          upsw90::useF16(n, Cs, I)) {
        T* xn = scratch<T>("tr.x", (size_t)n * Cs);
        T* gated = scratch<T>("tr.gated", (size_t)n * I);
        lnPairRows<T>(single, 0, xn, n, Cs, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
        upsw90::launchPersF16<128, 4>(xn, upsw90::packUpW16(Wh(pre + ".transition1"), Cs, I), gated, n, Cs, I);
        linearIntoPairRows<T>(gated, single, 0, n, I, Cs, pre + ".transition2", "tr.x");
        return;
      }
    }
    transition<T>(single, n, Cs, 4, B + ".singleTransition", trn);
  };
  size_t pairs = (size_t)n * n;
  std::string A = B + ".singleAttention";
  int heads = (int)M.meta(A + ".heads"), d = (int)M.meta(A + ".dimension"), Wd = heads * d;
  // On a card short of room, in blocks of query rows: each block's pair logits from its own pair rows, its
  // scores, softmax and values - the [heads, n, n] logits, probabilities and pair logits never whole
  // (6.9 GB at 6000 tokens). The softmax is a row's alone and the projection is per pair position.
  const bool sharded = shardLo >= 0;
  if (sharded && extraBias) { fprintf(stderr, "sharded pair: no extra single-attention bias\n"); lfExit(1); }
  if ((shortPair(pairs, C) && !extraBias) || sharded) {
    int R = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)heads * n)));
    const int qlo = sharded ? shardLo : 0, qhi = sharded ? shardLo + sh::storedRows(n, mg::RANK) : n;
    float* pl = scratch<float>("st.pl", (size_t)heads * R * n);
    float* logits = scratch<float>("st.logits", (size_t)heads * R * n);
    T* P = scratch<T>("st.P", (size_t)heads * R * n);
    T* nrm = scratch<T>("st.nrm", (size_t)n * Cs);
    T* qkvg = scratch<T>("st.qkvg", (size_t)n * 4 * Wd);
    mg::Shared* oS = sharded ? &mg::shared("sh.st.o", (size_t)n * Wd * sizeof(T)) : nullptr;
    T* o = sharded ? (T*)oS->local : scratch<T>("st.o", (size_t)n * Wd);
    if (parallel)
      layerNormDual2<float, T>(single, nrm, trn, n, Cs, A + ".layerNormScale", A + ".layerNormOffset",
                               B + ".singleTransition.inputLayerNormScale", B + ".singleTransition.inputLayerNormOffset");
    else
      layerNorm2<float, T>(single, nrm, n, Cs, A + ".layerNormScale", A + ".layerNormOffset");
    linear<T, T>(nrm, qkvg, n, Cs, 4 * Wd, qkvgWeight(A, Cs, Wd, false));
    const size_t qbElems = (std::is_same_v<T, half> && (Wd & 7) == 0) ? (size_t)n * (Wd >> 3) : (size_t)n * Wd;
    addQBiasK<T><<<blocks(qbElems), 256, 0, STREAM>>>(qkvg, W(A + ".qBias"), n, Wd);
    const float one = 1.f, zero = 0.f;
    auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    float* flat = nullptr; T* ln = nullptr;
    for (int i0 = qlo; i0 < qhi; i0 += R) {
      int r = std::min(R, qhi - i0); size_t rows = (size_t)r * n;
      const size_t pr = (size_t)(i0 - qlo) * n * C;                  // (the slab's rows from qlo)
      const float* prow = pair16 ? reinterpret_cast<const float*>(reinterpret_cast<const zs::T*>(pair) + pr)
                                 : pair + pr;                        // (a bf16 pair's rows are C halves)
      bool fusedHeads = false;
      if constexpr (std::is_same_v<T, half>) {
        if (C == 128 && heads == 16) {
          PAIR16 = pair16;
          lnHeads128<16>(prow, B + ".singlePairLogitsNormScale", B + ".singlePairLogitsNormOffset",
                         B + ".singlePairLogitsProjection", pl, rows);
          PAIR16 = false;
          fusedHeads = true;
        } else {
          PAIR16 = pair16;
          fusedHeads = lnNormHeads(prow, nullptr, pl, rows, C, heads, B + ".singlePairLogitsNormScale",
                                   B + ".singlePairLogitsNormOffset", B + ".singlePairLogitsProjection");
          PAIR16 = false;
        }
      }
      if (!fusedHeads) {
        if (!flat) { flat = scratch<float>("st.flat", (size_t)heads * R * n); ln = scratch<T>("st.ln", (size_t)R * n * C); }
        WITH_PT(pair16, layerNorm2<PT, T>(reinterpret_cast<const PT*>(prow), ln, rows, C, B + ".singlePairLogitsNormScale",       // (a 16-bit pair's rows,
                                          B + ".singlePairLogitsNormOffset"));                                                   // normed by the kernel that reads them)
        linear<T, float>(ln, flat, rows, C, heads, B + ".singlePairLogitsProjection");
        logitsLayoutK<<<blocks(rows * heads), 256, 0, STREAM>>>(flat, pl, rows, heads);
      }
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, r, d, &one,
         qkvg + Wd, cudaType<T>(), 4 * Wd, d, qkvg + (size_t)i0 * 4 * Wd, cudaType<T>(), 4 * Wd, d, &zero, logits, CUDA_R_32F, n,
         rows, heads, CUBLAS_COMPUTE_32F, algo));
      launchSingleSoftmax<T>(logits, pl, seqMask, P, (size_t)heads * r, n, 1.f / sqrtf((float)d));
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, d, r, n, &one,
         qkvg + 2 * Wd, cudaType<T>(), 4 * Wd, d, P, cudaType<T>(), n, rows, &zero, o + (size_t)i0 * Wd, cudaType<T>(),
         Wd, d, heads, CUBLAS_COMPUTE_32F, algo));
    }
    if (sharded)       // every rank's rows of o
      mg::allGather(*oS, (size_t)qlo * Wd * sizeof(T), (size_t)(qhi - qlo) * Wd * sizeof(T));
    gateK<T><<<blocks(qbElems), 256, 0, STREAM>>>(o, qkvg, n, Wd, gateBias);
    linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
    singleTransition();
    return nullptr;
  }
  static LF_TLS size_t stPlStride = 0;
  const bool plh = pair16 && stPlHalf(n, C, heads, d, extraBias, shardLo, parallel, std::is_same_v<T, half>) && !shortPair(pairs, C);
  // (pair16: captured before F32Scope clears PAIR16; float pair e.g. --save-embeddings / confidence f32 blocks has no lnh90K)
  const size_t plStride = plh ? (pairs + 7) & ~size_t(7) : (pairs + 3) & ~size_t(3);     // (PLH: halves, 16-byte rows of heads)
  float* pl = phase == 2 ? plGiven : ST_PL_PRIVATE ? scratchNamed<float>(ST_SLOT ? "st.pl.fork1" : "st.pl.fork", plStride * heads)
                                                  : scratch<float>("st.pl", plStride * heads);
  if (phase == 3) {                    // (LNH: the logits are the next block's tin90K's - only their buffer and stride here)
    stPlStride = plStride == pairs ? 0 : plStride;
    return pl;
  }
  bool fused = false, extraFused = false;
  if (phase != 2) {
  stPlStride = 0;
  if constexpr (std::is_same_v<T, half>) {
    if (C == 128 && heads == 16) {     // one kernel: LN, the projection, the head-major layout
      if (lnh90::run(pair16, pair, W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"),
                     Wh(B + ".singlePairLogitsProjection"), pl, pairs, extraBias, plStride, plh)) {
        stPlStride = plStride == pairs ? 0 : plStride;
      } else {
        if (plh) { fprintf(stderr, "AF3_ST_PLH: lnh90K did not run (%d tokens)\n", n); lfExit(1); }
        PAIR16 = pair16;
        lnHeadsRaw<16, 128>(pair, W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"),
                            Wh(B + ".singlePairLogitsProjection"), pl, pairs, nullptr, 0, 0, 0, false, 0, nullptr, extraBias);
        PAIR16 = false;
      }
      fused = extraFused = true;
    } else {
      PAIR16 = pair16;
      fused = lnNormHeads(pair, nullptr, pl, pairs, C, heads, B + ".singlePairLogitsNormScale",
                          B + ".singlePairLogitsNormOffset", B + ".singlePairLogitsProjection");
      PAIR16 = false;
    }
  }
  if (!fused) {
    float* flat = scratch<float>("st.flat", pairs * heads);
    size_t rowsPer = std::max<size_t>(1, CHUNK / C);
    T* ln = scratch<T>("st.ln", std::min(rowsPer, pairs) * C);
    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t r = std::min(rowsPer, pairs - r0);
      PAIR16 = pair16;               // (the pair read in its own element type; the rest of the track is f32)
      lnPairRows<T>(pair, r0, ln, r, C, B + ".singlePairLogitsNormScale", B + ".singlePairLogitsNormOffset");
      PAIR16 = false;
      linear<T, float>(ln, flat + r0 * heads, r, C, heads, B + ".singlePairLogitsProjection");
    }
    logitsLayoutK<<<blocks(pairs * heads), 256, 0, STREAM>>>(flat, pl, pairs, heads);
  }
  if (extraBias && !extraFused) addBiasHeadsK<<<blocks((pairs & 3) == 0 ? (pairs >> 2) : pairs), 256, 0, STREAM>>>(pl, extraBias, pairs, heads);
  }
  if (phase == 1) return pl;
  // the scores' and probabilities' rows padded to a multiple of 8 in f16, and P V's K with them (P's padded columns
  // and qkvg's padded rows zero): at a token count that is not one, cuBLAS took both GEMMs on its align-1 kernels
  const int ldn = std::is_same_v<T, half> ? (n + 7) / 8 * 8 : n;
  T* nrm = scratch<T>("st.nrm", (size_t)n * Cs);
  T* qkvg = scratch<T>("st.qkvg", (size_t)ldn * 4 * Wd);
  const bool vecQ = std::is_same_v<T, half> && (Wd & 7) == 0;
  if (ldn != n && !vecQ) CK(cudaMemsetAsync(qkvg + (size_t)n * 4 * Wd, 0, (size_t)(ldn - n) * 4 * Wd * sizeof(T), STREAM));
  if (parallel)
    layerNormDual2<float, T>(single, nrm, trn, n, Cs, A + ".layerNormScale", A + ".layerNormOffset",
                             B + ".singleTransition.inputLayerNormScale", B + ".singleTransition.inputLayerNormOffset");
  else
    layerNorm2<float, T>(single, nrm, n, Cs, A + ".layerNormScale", A + ".layerNormOffset");
  linear<T, T>(nrm, qkvg, n, Cs, 4 * Wd, qkvgWeight(A, Cs, Wd, false));
  const size_t qbElems = vecQ ? (size_t)n * (Wd >> 3) : (size_t)n * Wd;
  if constexpr (std::is_same_v<T, half>) {
    static const bool stFused = !(getenv("AF3_ST_FUSED") && !atoi(getenv("AF3_ST_FUSED")));
    // (the head's keys and values whole in shared memory: 109 KB at 1024 tokens, past an SM86/89 card's 99 KB from 897 - there
    // the unfused path below)
    // On Hopper (measured on GH200 to 1,400 tokens): to 1,408 tokens (QG 1: 148 KB), and past 720 tokens - where the track runs
    // on the main stream, unforked (scheduleSingleTrack) - the K/V fill by cp.async and two 16-query groups a 16-warp block
    // sharing one K/V copy (158 KB at 1,408; one 8-warp block an SM had held it at 12.5% occupancy: 213 -> 127 us a call at
    // 1400, 88 -> 68 at 1000; each query's keys split and merged as before - same bytes). Shorter, forked: as it was (fewer
    // blocks would halve a short grid).
    static const bool stHop = hopperKernels();
    static const int stFusedMax = getenv("AF3_ST_FUSED_MAX") ? atoi(getenv("AF3_ST_FUSED_MAX")) : stHop ? 1408 : 1024;
    static const int stQGEnv = getenv("AF3_ST_QG") ? std::max(1, std::min(2, atoi(getenv("AF3_ST_QG")))) : 0;
    // (claude q247, GH200 #1, C153 R10 ABBA x3, bytes equal: QG 2 at 600 - trunk 8a2 903.5 -> 901.1, 16a2 1226.1 -> 1222.2; 400 level
    // both ways - so from 513 tokens, not 721 (ChatGPT's one-K/V-fill-a-block reading))
    const int stQGWant = stQGEnv ? stQGEnv : stHop && n > 512 ? 2 : 1;
    const int NP = (n + 63) & ~63, NW = std::min(8, NP / 64);
    static const int stBpfEnvI = getenv("AF3_ST_BPF") ? atoi(getenv("AF3_ST_BPF")) : -1;
    static const bool stPersEnv = !(getenv("AF3_ST_PERS") && !atoi(getenv("AF3_ST_PERS")));
    auto stSmem = [&](int qg, bool bpf) { return (size_t)2 * NP * d * sizeof(half) + (size_t)qg * NW * 16 * (2 + d + (bpf ? 64 : 0)) * sizeof(float); };
    const int stQG = stQGWant == 2 && fitsSmem(stSmem(2, false)) ? 2 : 1;
    // (claude, GH200 ncu 16b, a call: 200 10.5 -> 8.8 us (QG 1: WF1 + BPF), 600 37.0 -> 33.5 (WF1 + BPF; BPF without the
    // cp.async fill had lost there, 35.7 -> 37.3), 800 50.3 -> 43.4, 1400 108 -> ~85 (QG 2: PERS + BPF). Folds, same binary
    // ABBAAB, bytes equal: 600 8b -0.27% / 16b -0.25%, 800 8b -0.20%, 1400 8b -0.21%, 200 and 800-1000 16b level.
    // AF3_ST_WF1=0: the plain K/V fill at QG 1; AF3_ST_BPF=0, AF3_ST_PERS=0: off)
    // (WF1 / BPF defaults on Hopper only - measured on a GH200; elsewhere they stay opt-in: AF3_ST_WF1=1, AF3_ST_BPF=1)
    static const bool stWf1 = getenv("AF3_ST_WF1") ? atoi(getenv("AF3_ST_WF1")) != 0 : stHop;
    const bool stBpf = (stBpfEnvI >= 0 ? stBpfEnvI != 0 : stHop && (stQG == 2 || stWf1)) && fitsSmem(stSmem(stQG, true));
    const bool stPers = stPersEnv && stQG == 2;
    const size_t smem = stSmem(stQG, stBpf);
    if (plh && !(stFused && d == 24 && n <= stFusedMax && ccMajor() >= 8 && fitsSmem(smem))) {
      fprintf(stderr, "AF3_ST_PLH: the fused attention does not run (%d tokens)\n", n); lfExit(1);
    }
    if (stFused && d == 24 && n <= stFusedMax && ccMajor() >= 8 && fitsSmem(smem)) {
      T* o = scratch<T>("st.o", (size_t)n * Wd);
      static LF_TLS std::map<const char*, size_t> granted;    // (each instantiation its own attribute, by its name)
      // (smemAttrNamed: under its lock and only ever raising - a raw attribute here could lower another --multi worker's grant)
      auto go = [&](auto kern, const char* name, int qg) {
        if (smem > 48 * 1024 && smem > granted[name]) { smemAttrNamed(kern, smem, name); granted[name] = smem; }
        const unsigned gx = (unsigned)((n + 16 * qg - 1) / (16 * qg));
        // (PERS: a block an SM; rounded down to a multiple of the heads when that keeps the most groups a block - every run then
        // one head, one K/V fill a block, and the spare SMs the pair chain's (ChatGPT: 132 -> 128 at 800-1400, maxima unchanged))
        const long long items = (long long)gx * heads, G = std::min<long long>(items, tri90::smCount());
        const long long Ga = G / heads * heads;
        const long long gPers = Ga > 0 && (items + Ga - 1) / Ga == (items + G - 1) / G ? Ga : G;
        const dim3 grid = stPers ? dim3((unsigned)gPers) : dim3(gx, (unsigned)heads);
        kern<<<grid, 32 * NW * qg, smem, STREAM>>>(
            qkvg, W(A + ".qBias"), pl, stPlStride ? stPlStride : pairs, seqMask, o, n, heads, 1.f / sqrtf((float)d), gateBias);
      };
      if (plh && st90::run(qkvg, W(A + ".qBias"), pl, stPlStride ? stPlStride : pairs, seqMask, o, n, heads,
                           1.f / sqrtf((float)d), gateBias)) {
      } else if (plh) {
        if (stPers && stBpf) go(singleAttnFusedK<24, true, 2, true, true, true>, "singleAttnFusedK<24,true,2,bpf,pers,ph>", 2);
        else if (stQG == 1 && stWf1 && stBpf) go(singleAttnFusedK<24, true, 1, true, false, true>, "singleAttnFusedK<24,true,1,bpf,ph>", 1);
        else { fprintf(stderr, "AF3_ST_PLH: no f16-logit attention form (%d tokens)\n", n); lfExit(1); }
      } else if (stPers) {
        if (stBpf) go(singleAttnFusedK<24, true, 2, true, true>, "singleAttnFusedK<24,true,2,bpf,pers>", 2);
        else go(singleAttnFusedK<24, true, 2, false, true>, "singleAttnFusedK<24,true,2,pers>", 2);
      } else if (stQG == 1 && stWf1) {
        if (stBpf) go(singleAttnFusedK<24, true, 1, true>, "singleAttnFusedK<24,true,1,bpf>", 1);
        else go(singleAttnFusedK<24, true, 1>, "singleAttnFusedK<24,true,1>", 1);
      } else if (stBpf) {
        if (stQG == 2) go(singleAttnFusedK<24, true, 2, true>, "singleAttnFusedK<24,true,2,bpf>", 2);
        else go(singleAttnFusedK<24, false, 1, true>, "singleAttnFusedK<24,bpf>", 1);
      } else if (stQG == 2) go(singleAttnFusedK<24, true, 2>, "singleAttnFusedK<24,true,2>", 2);
      else go(singleAttnFusedK<24>, "singleAttnFusedK<24>", 1);
      linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
      singleTransition();
      return nullptr;
    }
  }
  const size_t qbPadElems = vecQ ? (size_t)(n + (ldn - n) * 4) * (Wd >> 3) : qbElems;
  addQBiasK<T><<<blocks(qbPadElems), 256, 0, STREAM>>>(qkvg, W(A + ".qBias"), n, Wd, ldn);
  float* logits = scratch<float>("st.logits", (size_t)heads * n * ldn);
  T* P = scratch<T>("st.P", (size_t)heads * n * ldn);
  T* o = scratch<T>("st.o", (size_t)n * Wd);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, ldn, n, d, &one,
     qkvg + Wd, cudaType<T>(), 4 * Wd, d, qkvg, cudaType<T>(), 4 * Wd, d, &zero, logits, CUDA_R_32F, ldn,
     (size_t)n * ldn, heads, CUBLAS_COMPUTE_32F, algo));
  launchSingleSoftmax<T>(logits, pl, seqMask, P, (size_t)heads * n, n, 1.f / sqrtf((float)d), ldn, stPlStride);
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, d, n, ldn, &one,
     qkvg + 2 * Wd, cudaType<T>(), 4 * Wd, d, P, cudaType<T>(), ldn, (size_t)n * ldn, &zero, o, cudaType<T>(),
     Wd, d, heads, CUBLAS_COMPUTE_32F, algo));
  gateK<T><<<blocks(qbElems), 256, 0, STREAM>>>(o, qkvg, n, Wd, gateBias);
  linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
  singleTransition();
  return nullptr;
}

// The trunk's single track on a SECOND STREAM (set around the trunk's own block loop, joined after it): a block's pair
// updates do not read the single, so block b's single track - after its one read of the pair, the pair logits, on the
// main stream - runs beside block b + 1's pair updates. The same kernels on the same numbers. Taken while the track's
// buffers are under the shared-scratch floor (no slot of theirs is another family's), which is also where it pays:
// the pair kernels of a long fold fill the card by themselves.
inline LF_TLS bool ST_FORK = false, ST_PENDING = false;
// (claude) the fold's diffusion runs as ONE conditional loop graph (af3.cu sets this before the trunk, from sampler.cuh's own
// condition): then an eager pass may fork the single track as the captured passes do - there are no per-step replays left for
// the second stream's eager launch to slow (C86's +83 us a replayed step)
inline LF_TLS bool ST_EAGER_LOOP = false;
inline cudaEvent_t stEvent(int k) {
  static LF_TLS cudaEvent_t ev[2] = {};
  if (!ev[k]) CK(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming));
  return ev[k];
}
// (LNH: where the single track's pair logits go to the next block's first tin90K - a half pair of 128 channels, the 16-head logits
// with no extra bias, the sequential block; AF3_LNH_TIN=0 never)
inline bool lnhTinWanted(int C, const float* extraBias, const std::string& B) {
  static const bool on = hopperKernels() && !(getenv("AF3_LNH_TIN") && !atoi(getenv("AF3_LNH_TIN")));
  return on && C == 128 && !extraBias && PAIR16 && M.meta(B + ".singleAttention.heads") == 16 && !M.flag("trunk.dialect.parallelPairformer");
}
// (claude, AF3_ST_LAG=1: the track a block behind - two logits buffers by block parity, so block b's fork waits only for the track
// of block b - 2, the last reader of the buffer its first tin90K writes, not for b - 1's: the main chain never reads the single
// inside the trunk; the second stream keeps the tracks in order. q249: a delayed track cost +8 ms at 200 8a2 through this join)
inline LF_TLS bool ST_PEND2[2] = { false, false };
// (default on Hopper from 700 to 1,100 tokens: q252 + ChatGPT's six-card R2 / R4 / R10, bytes equal - 1000 16a2 -0.49 ms a pass,
// 800 8a2 -0.15; 200 / 400 level (the track costs SM time there, not the join); 1200 / 1400 lost (+1..2 ms over 3 passes).
// AF3_ST_LAG=0 / 1 forces it at every length; the second logits buffer exists only where it is on)
inline bool stLag(int n) {
  static const int env = getenv("AF3_ST_LAG") ? atoi(getenv("AF3_ST_LAG")) : -1;
  return env >= 0 ? env != 0 : hopperKernels() && n >= 700 && n <= 1100;
}
inline cudaEvent_t stDoneEv(int s) {
  static LF_TLS cudaEvent_t ev[2] = {};
  if (!ev[s]) CK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming));
  return ev[s];
}
inline void singleTrackJoinSlot(int s) {
  if (ST_PEND2[s]) CK(cudaStreamWaitEvent(STREAM, stDoneEv(s), 0));
  ST_PEND2[s] = false;
}
inline void singleTrackJoin() {
  if (ST_PENDING) CK(cudaStreamWaitEvent(STREAM, stEvent(1), 0));
  ST_PENDING = false;
  singleTrackJoinSlot(0); singleTrackJoinSlot(1);
  ST_SLOT = 0;
}
// (claude q534, AF3_CAPSPLIT=k: the captured recycle pass in TWO graphs, cut at the k-th forked block's join - both streams joined,
// no LNH armed, no late fork pending. Part A is instantiated and launched as soon as it is captured, so the card runs it while the
// host captures part B: at 200 tokens the whole pass's capture + instantiate (~7 ms host) outlasted pass 0's GPU work and left the
// card idle ~2 ms before the first replay (Fable's host timeline). Replays launch A then B, the same kernels in the same order)
inline LF_TLS int CAP_SPLIT_AT = -1, CAP_SPLIT_CNT = 0;
inline LF_TLS cudaGraphExec_t CAP_SPLIT_A = nullptr;
inline LF_TLS bool CAP_SPLIT_FAIL = false;
inline void capSplitCut() {
  cudaGraph_t g;
  CK(cudaStreamEndCapture(STREAM, &g));
  const cudaError_t made = cudaGraphInstantiate(&CAP_SPLIT_A, g, 0);
  CK(cudaGraphDestroy(g));
  if (made == cudaErrorMemoryAllocation) { cudaGetLastError(); CAP_SPLIT_A = nullptr; CAP_SPLIT_FAIL = true; }   // (nothing ran: the caller redoes the whole pass)
  else { CK(made); if (!CAP_SPLIT_FAIL) CK(cudaGraphLaunch(CAP_SPLIT_A, STREAM)); }
  CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
}
template <class T>
void scheduleSingleTrack(float* pair, float* single, const float* seqMask, int n, int C, int Cs,
                         const std::string& B, const float* extraBias) {
  // (on a Hopper card only inside a CAPTURED pass: a kernel launched eagerly on the second stream - any kernel, one is enough -
  // makes every later graph-replayed diffusion step of the fold 83 us longer there (AlphaFold 3 at 256 tokens: 198 -> 214.5 ms),
  // while the same launches recorded into a graph do not. The eager pass makes the stream and its handle and runs unforked)
  // (Fable: with the diffusion one loop graph the eager passes fork too, the forms passes 2-10 run - GH200, the sampler flat:
  // 200 16b total -1.0%. AF3_ST_EAGER=1 forces the fork in eager passes, =0 forbids it; unset: only where ST_EAGER_LOOP)
  static const int stEagerEnv = getenv("AF3_ST_EAGER") ? atoi(getenv("AF3_ST_EAGER")) : -1;
  const bool stCaptureOnly = hopperKernels() && (stEagerEnv >= 0 ? stEagerEnv == 0 : !ST_EAGER_LOOP);
  // (past the 32 MB bound the logits would take a shared slot: forked there only on Hopper to the fused attention's 1,408
  // tokens, the logits and the second stream's scratch private - with the faster fused kernel the track hides under the
  // DRAM-bound pair updates: GH200 16-bit, 1400 -45 ms trunk, 1000 -30; it had not before, 1000 +3. AF3_ST_BIG=0|1 forces)
  static const int stBigEnv = getenv("AF3_ST_BIG") ? atoi(getenv("AF3_ST_BIG")) : -1;
  const bool stSmall = (size_t)n * (n + 8) * (size_t)M.meta(B + ".singleAttention.heads") * 4 < SHARED_MIN;
  const bool big = !stSmall && std::is_same_v<T, half> && (stBigEnv >= 0 ? stBigEnv != 0 : hopperKernels() && n <= 1408);
  struct PrivateTrack {      // (every fork: the logits and the second stream's scratch private - ST_PL_PRIVATE; restored after)
    bool plWas, scrWas;
    PrivateTrack() : plWas(ST_PL_PRIVATE), scrWas(SCRATCH_PRIVATE) { ST_PL_PRIVATE = true; }
    void side(bool s) const { SCRATCH_PRIVATE = s ? true : scrWas; }
    ~PrivateTrack() { ST_PL_PRIVATE = plWas; SCRATCH_PRIVATE = scrWas; }
  };
  if (ST_FORK && stCaptureOnly && !capturingNow() && !shortPair((size_t)n * n, C) && !STAGES && (stSmall || big)) {
    PrivateTrack pt;
    // (the eager pass: the same two halves on the main stream, the second under the second stream's scratch names - a capture
    // can neither make a stream nor grow a buffer, so both exist before one starts)
    sideStream();
    if (std::is_same_v<T, half> && lnhTinWanted(C, extraBias, B))   // (LNH: its folded weight, made here - a capture cannot)
      tin90::lnhPacked(Wh(B + ".singlePairLogitsProjection"), W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"));
    float* pl = singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1);
    if (stLag(n)) {     // (AF3_ST_LAG: the second parity's logits made here too - a capture cannot grow a buffer; ChatGPT 21:42)
      const size_t plStride2 = ((size_t)n * n + 7) & ~size_t(7);     // (align 8: enough for the f32 stride and AF3_ST_PLH's - ChatGPT)
      scratchNamed<float>("st.pl.fork1", plStride2 * (size_t)M.meta(B + ".singleAttention.heads"));
    }
    SCRATCH_NS = "@side"; pt.side(true);
    singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, pl);
    SCRATCH_NS = nullptr; pt.side(false);
    return;
  }
  if (ST_FORK && (!stCaptureOnly || capturingNow()) && !shortPair((size_t)n * n, C) && !STAGES && (stSmall || big)) {
    if (tin90::LNH.want) { fprintf(stderr, "LNH: a block's pair logits were armed and not taken\n"); lfExit(1); }
    tin90::stLateFlush();
    const bool lag = stLag(n);
    const int slot = ST_SLOT;
    if (lag) singleTrackJoinSlot(slot);      // (AF3_ST_LAG: the track of block b - 2 read this parity's logits last)
    else singleTrackJoin();                  // (the block before's track still reads the logits this one writes)
    if (!lag && CAP_SPLIT_AT > 0 && ++CAP_SPLIT_CNT == CAP_SPLIT_AT && capturingNow() &&
        !ST_PENDING && !ST_PEND2[0] && !ST_PEND2[1] && !tin90::LNH.want && !tin90::ST_LATE_FN) capSplitCut();   // (q534: nothing in flight)
    struct SlotFlip { bool on; ~SlotFlip() { if (on) ST_SLOT ^= 1; } } slotFlip{ lag };
    auto forkRest = [=](float* pl) {
      CK(cudaEventRecord(stEvent(0), STREAM));
      {
        Side side(stEvent(0), lag ? stDoneEv(slot) : stEvent(1));
        PrivateTrack pt;
        SCRATCH_NS = "@side"; pt.side(true);
        singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, pl);
        SCRATCH_NS = nullptr; pt.side(false);
        side.join(false);
      }
      if (lag) ST_PEND2[slot] = true; else ST_PENDING = true;
    };
    // (opus, LNH: the logits - LN(pair) W, 16 heads - are the next block's first tin90K's, off the rows it normalises anyway: it
    // reads this same pair. lnh90K, a serial ~9 us between every two blocks' pair updates at 261 tokens, and its read of the
    // pair go; the second stream forks after that tin90K instead. A next call that cannot take them runs lnh90K first, the
    // trunk's end too. AF3_LNH_TIN=0: lnh90K here as before)
    if constexpr (std::is_same_v<T, half>) {
      if (lnhTinWanted(C, extraBias, B)) {
        float* pl = [&] { PrivateTrack pt; return singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 3); }();
        const size_t pairs = (size_t)n * n;
        tin90::LNH.want = true;
        tin90::LNH.W = Wh(B + ".singlePairLogitsProjection");
        tin90::LNH.g = W(B + ".singlePairLogitsNormScale"); tin90::LNH.b = W(B + ".singlePairLogitsNormOffset");
        const std::string A = B + ".singleAttention";
        const bool plh = stPlHalf(n, C, (int)M.meta(A + ".heads"), (int)M.meta(A + ".dimension"), extraBias, -1, false, true) &&
                         !shortPair(pairs, C);
        tin90::LNH.out = pl; tin90::LNH.stride = plh ? (pairs + 7) & ~size_t(7) : (pairs + 3) & ~size_t(3); tin90::LNH.half = plh;
        tin90::LNH.fork = [=]() {
          const int k = tin90::stLateFor(n, fp8TriHopper(), lag);
          if (k > 0) { tin90::ST_LATE_FN = [=]() { forkRest(pl); }; tin90::ST_LATE_K = k; } else forkRest(pl);
        };
        tin90::LNH.standalone = [=]() {
          const int was = ST_SLOT; ST_SLOT = slot;     // (its logits into this block's parity)
          float* p = [&] { PrivateTrack pt; return singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1); }();
          ST_SLOT = was;
          forkRest(p);
        };
        return;
      }
    }
    float* p = [&] { PrivateTrack pt; return singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1); }();
    forkRest(p);
    return;
  }
  singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias); stage("single");
}
template <class T>
void pairformerBlockAt(float* pair, float* single, const float* pairMask, const float* seqMask, int n, int C,
                       int Cs, const std::string& B, bool swap, bool divide, const float* extraBias = nullptr,
                       const std::string& nextB = "") {
  if (M.flag("trunk.dialect.parallelPairformer")) {
    // the single track reads the pair ENTERING the block: kept in par.base by the pair updates
    parallelPairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4, { PairUpdate::TriOut, PairUpdate::TriIn,
      PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition });
    // (par.base at the size parallelPairUpdates made it - the pair's own width - or it is reallocated, and lost)
    singleTrack<T>(single, scratch<float>("par.base", ((size_t)n * n * C * (PAIR16 ? 2 : 4) + 3) / 4), seqMask, n, C, Cs, B,
                   extraBias); stage("single");
    return;
  }
  const std::string nextOutPre = nextB.empty() ? std::string() : (nextB + ".triangleMultiplicationOutgoing");
  float* preLnhPl = nullptr;
  bool preLnhLag = false;
  int preLnhSlot = 0;
  std::function<void(gout90::FuseTin8&)> armLnh = nullptr;
  if constexpr (std::is_same_v<T, half>) {
    if (!nextOutPre.empty()) {
      static const int stEagerEnv = getenv("AF3_ST_EAGER") ? atoi(getenv("AF3_ST_EAGER")) : -1;
      const bool stCaptureOnly = hopperKernels() && (stEagerEnv >= 0 ? stEagerEnv == 0 : !ST_EAGER_LOOP);
      static const int stBigEnv = getenv("AF3_ST_BIG") ? atoi(getenv("AF3_ST_BIG")) : -1;
      const bool stSmall = (size_t)n * (n + 8) * (size_t)M.meta(B + ".singleAttention.heads") * 4 < SHARED_MIN;
      const bool big = !stSmall && (stBigEnv >= 0 ? stBigEnv != 0 : hopperKernels() && n <= 1408);
      if (ST_FORK && (!stCaptureOnly || capturingNow()) && !shortPair((size_t)n * n, C) && !STAGES && (stSmall || big) &&
          lnhTinWanted(C, extraBias, B)) {
        armLnh = [&](gout90::FuseTin8& ft) {
          const uint4* w = tin90::lnhPacked(Wh(B + ".singlePairLogitsProjection"),
                                            W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"));
          if (!w) return;
          const bool lag = stLag(n);
          const int slot = ST_SLOT;
          // Do NOT call singleTrackJoin() here (before grid.col flash90)! Defer via beforeLaunch right before goutTrans3TinE8K!
          struct PrivateTrack {
            bool plWas;
            PrivateTrack() : plWas(ST_PL_PRIVATE) { ST_PL_PRIVATE = true; }
            ~PrivateTrack() { ST_PL_PRIVATE = plWas; }
          };
          float* pl = [&] { PrivateTrack pt; return singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 3); }();
          const size_t pairs = (size_t)n * n;
          const std::string A = B + ".singleAttention";
          const bool plh = stPlHalf(n, C, (int)M.meta(A + ".heads"), (int)M.meta(A + ".dimension"), extraBias, -1, false, true) &&
                           !shortPair(pairs, C);
          ft.lnhW = w;
          ft.lnhOut = pl;
          ft.lnhStride = (long long)(plh ? (pairs + 7) & ~size_t(7) : (pairs + 3) & ~size_t(3));
          ft.lnhHalf = plh ? 1 : 0;
          ft.beforeLaunch = [lag, slot]() {
            tin90::stLateFlush();
            if (lag) singleTrackJoinSlot(slot); else singleTrackJoin();
          };
          preLnhPl = pl;
          preLnhLag = lag;
          preLnhSlot = slot;
        };
      }
    }
  }
  pairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4, shortPair((size_t)n * n, C), nextOutPre, armLnh);
  if (gout90::FUSE_TIN8.lnhDone && preLnhPl) {
    gout90::FUSE_TIN8.lnhDone = false;
    const bool lag = preLnhLag;
    const int slot = preLnhSlot;
    float* pl = preLnhPl;
    if (!lag && CAP_SPLIT_AT > 0 && ++CAP_SPLIT_CNT == CAP_SPLIT_AT && capturingNow() &&
        !ST_PENDING && !ST_PEND2[0] && !ST_PEND2[1] && !tin90::LNH.want && !tin90::ST_LATE_FN) capSplitCut();
    if (lag) ST_SLOT ^= 1;
    auto forkRest = [=](float* p) {
      CK(cudaEventRecord(stEvent(0), STREAM));
      {
        Side side(stEvent(0), lag ? stDoneEv(slot) : stEvent(1));
        struct PrivateTrack {
          bool plWas, scrWas;
          PrivateTrack() : plWas(ST_PL_PRIVATE), scrWas(SCRATCH_PRIVATE) { ST_PL_PRIVATE = true; SCRATCH_PRIVATE = true; }
          ~PrivateTrack() { ST_PL_PRIVATE = plWas; SCRATCH_PRIVATE = scrWas; }
        } pt;
        SCRATCH_NS = "@side";
        singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, p);
        SCRATCH_NS = nullptr;
        side.join(false);
      }
      if (lag) ST_PEND2[slot] = true; else ST_PENDING = true;
    };
    const int kLate = tin90::stLateFor(n, fp8TriHopper(), lag);
    if (kLate > 0) { tin90::ST_LATE_FN = [=]() { forkRest(pl); }; tin90::ST_LATE_K = kLate; }
    else forkRest(pl);
    return;
  }
  scheduleSingleTrack<T>(pair, single, seqMask, n, C, Cs, B, extraBias);
}
template <class T>
void pairformerBlock(Trunk& t, int k, const std::string& nextB = "") {
  if (sharded(t)) {        // several GPUs: this rank's slab
    const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
    sh::pairUpdates<T>(*t.zS, t.zTS, "sh.zT", t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
    singleTrack<T>(t.single, t.pair, t.seqMask, t.n, t.C, t.Cs, B, nullptr, t.shardLo); stage("single");
    return;
  }
  pairformerBlockAt<T>(t.pair, t.single, t.pairMask, t.seqMask, t.n, t.C, t.Cs,
                       "trunk.pairformerBlocks." + std::to_string(k), t.swap, t.divide, nullptr, nextB);
}

// (#848) pairformerBlock with the overflow flag read between its pair updates and its single track, and the pair updates repeated alone on a hit.
// False: not taken (no room for the pair's copy, or a form of the pass this does not cover), the caller runs the plain block
template <class T>
bool pairformerBlockLooked(Trunk& t, int k) {
  const size_t pairs = (size_t)t.n * t.n;
  if (!PAIR16 || sharded(t) || fl90::PV_HACC_OFF || !fl90::PV_HACC_USED || capturingNow() || shortPair(pairs, t.C) || M.flag("trunk.dialect.parallelPairformer")) return false;
  const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
  const size_t bytes = pairs * t.C * 2;
  char* keep = scratchNamed<char>("pvblk.pair", bytes, false);
  SCRATCH_ASKED.erase("pvblk.pair");               // (pass 0 only: not for the capture to size)
  if (!keep) return false;
  static LF_TLS unsigned* before = nullptr;        // (raised by an earlier block: not this one's to clear, the look after the pass takes it)
  if (!before) CK(cudaMallocHost(&before, sizeof(unsigned)));
  *before = 0u;
  CK(cudaMemcpyAsync(before, fl90::pvOvfPtr(), sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(keep, t.pair, bytes, cudaMemcpyDeviceToDevice, STREAM));
  pairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, false);     // (its first tin90K makes the block before's pair logits, as ever)
  static LF_TLS int force = getenv("AF3_PV_FORCE_BLK") ? atoi(getenv("AF3_PV_FORCE_BLK")) : 0;
  bool hit = fl90::pvFlagNow() != 0u;
  if (force > 0) { --force; hit = true; }
  if (hit && !*before) {
    fprintf(stderr, "note: a pair attention left the half range in block %d of the trunk's first pass; that block ran again in FP32\n", k);
    tin90::stLateFlush();                          // (the block before's single track, if it still waits for its place in this one)
    fl90::pvFlagClear();                           // (no kernel of the single track raises it)
    CK(cudaMemcpyAsync(t.pair, keep, bytes, cudaMemcpyDeviceToDevice, STREAM));
    fl90::PV_HACC_OFF = true;
    pairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, false);
    fl90::PV_HACC_OFF = false;
    fl90::PV_BLK_REDONE = true;
  }
  if (bytes >= (size_t)1 << 29) releaseScratchStream({"pvblk.pair"});      // (from ~1,450 tokens on the copy is not kept between folds; ChatGPT)
  scheduleSingleTrack<T>(t.pair, t.single, t.seqMask, t.n, t.C, t.Cs, B, nullptr);
  return true;
}

// Mol-1's width adapters (PairformerWidthAdapter): pair rows through a bias-free linear into a pair of another width
// - not added, the output IS the new pair - in row chunks, at the pair's storage (bf16 under t.p16) on both sides
template <class PT, class T>
__global__ void pairRowsToK(const float* pair, size_t at, T* out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fromF<T>(pairLd<PT>(pair, at + i));
}
template <class PT>
__global__ void pairRowsFromK(const float* x, float* pair, size_t at, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(pair, at + i, x[i]);
}
template <class T>
inline void pairWidthLinear(const float* src, float* dst, bool p16, size_t rows, int in, int out, const std::string& w) {
  if constexpr (std::is_same_v<T, float>) if (!p16) { linear<float, float>(src, dst, rows, in, out, w); return; }
  const size_t per = std::max<size_t>(1, std::min(rows, CHUNK / std::max(in, out)));
  T* x = scratch<T>("pw.x", per * in);
  float* y = scratch<float>("pw.y", per * out);
  for (size_t a = 0; a < rows; a += per) {
    const size_t r = std::min(per, rows - a);
    WITH_PT(p16, pairRowsToK<PT, T><<<blocks(r * in), 256, 0, STREAM>>>(src, a * in, x, r * in));
    linear<T, float>(x, y, r, in, out, w);
    WITH_PT(p16, pairRowsFromK<PT><<<blocks(r * out), 256, 0, STREAM>>>(y, dst, a * out, r * out));
  }
}

// ---------------------------------------------------------------- distogram
// the half logits of `rows` pair rows: one linear (+ a trained bias: OpenDDE, boltz2, ...), or chai-1's MLP head
// (LN, gelu(z W1 + b1), then W2 + b2; sokrypton/chai-lab@dgram), in row chunks
__global__ void biasGeluRowsK(float* y, const float* b, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) { float v = y[t] + b[t % C]; y[t] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }
}
inline void distogramHalf(const float* pair, float* half_, size_t rows, int C, int bins) {
  const std::string D = "trunk.distogram.";
  if (hasW(D + "hidden")) {
    int Hd = (int)(lenW(D + "hiddenBias"));
    size_t per = std::max<size_t>(1, std::min(rows, CHUNK / std::max(C, Hd)));
    float* ln = scratch<float>("disto.ln", per * C); float* h = scratch<float>("disto.hidden", per * Hd);
    for (size_t r0 = 0; r0 < rows; r0 += per) {
      size_t r = std::min(per, rows - r0);
      layerNorm2<float, float>(pair + r0 * C, ln, r, C, D + "inputLayerNormScale", D + "inputLayerNormOffset");
      linear<float, float>(ln, h, r, C, Hd, D + "hidden");
      biasGeluRowsK<<<blocks(r * Hd), 256, 0, STREAM>>>(h, W(D + "hiddenBias"), r, Hd);
      linear<float, float>(h, half_ + r0 * bins, r, Hd, bins, D + "halfLogits");
    }
  } else {
    linear<float, float>(pair, half_, rows, C, bins, D + "halfLogits");
  }
  // (a bias is in each half, so twice in the symmetrised logit - what those checkpoints were trained with)
  if (hasW(D + "halfLogitsBias")) addBiasK<<<blocks(rows * bins), 256, 0, STREAM>>>(half_, W(D + "halfLogitsBias"), rows, bins);
}
// ...from a bf16 pair (t.p16): its rows converted a chunk at a time
inline void distogramHalfP(const float* pair, bool p16, float* half_, size_t rows, int C, int bins) {
  if (!p16) { distogramHalf(pair, half_, rows, C, bins); return; }
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  float* f = scratch<float>("disto.f32", per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0), elems = r * C;
    WITH_P16(pairRowsF32K<PT><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(reinterpret_cast<const PT*>(pair) + r0 * C, f, elems));
    distogramHalf(f, half_ + r0 * bins, r, C, bins);
  }
}
// chai-1 symmetrises by the MEAN: (half + half^T) / 2
inline float distogramSymScale() { return M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.f; }
// logits[i][j] = half[i][j] + half[j][i] (symmetriseK, elementwise.cuh)
inline void distogram(Trunk& t, float* logits) {
  int bins = (int)M.meta("trunk.distogram.bins");
  size_t pairs = (size_t)t.n * t.n;
  float* half_ = scratch<float>("disto.half", pairs * bins);
  distogramHalfP(t.pair, t.p16, half_, pairs, t.C, bins);
  symmetriseK<<<blocks(pairs * bins), 256, 0, STREAM>>>(half_, logits, t.n, bins);
  if (distogramSymScale() != 1.f) scaleK<<<blocks(pairs * bins), 256, 0, STREAM>>>(logits, distogramSymScale(), pairs * bins);
}
// P(distance under the pair's contact threshold): the softmax mass of the first contactBins[ij]
// bins (shared/af3/featurise/contact-classes.js), masked
__global__ void contactProbsK(const float* logits, const int* contactBins, const float* pairMask, float* out,
                              size_t pairs, int bins) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  const float* l = logits + ij * bins;
  float mx = -INFINITY;
  for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
  float total = 0.f, contact = 0.f;
  for (int b = 0; b < bins; ++b) { float p = expf(l[b] - mx); total += p; if (b < contactBins[ij]) contact += p; }
  out[ij] = pairMask[ij] * contact / total;
}
// --recycle-tolerance: the RMS change of the distance each pair's distogram predicts, the page's criterion
// (shared/af3/feature-convergence.js, expectedDistances and distanceChange): the expectation over the bin centres - the
// open first and last bins at their breaks - written over `prev`, the squared change summed into acc
__global__ void distogramChangeK(const float* logits, float* prev, double* acc, size_t pairs, int bins, bool first) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  float sq = 0.f;
  if (ij < pairs) {
    const float* l = logits + ij * bins;
    const float fb = 2.3125f, lb = 21.6875f;
    float mx = -INFINITY;
    for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
    float total = 0.f, weighted = 0.f;
    for (int b = 0; b < bins; ++b) {
      float centre = b == 0 ? fb : b == bins - 1 ? lb : fb + (lb - fb) * (b - 0.5f) / (bins - 2);
      float p = expf(l[b] - mx); total += p; weighted += p * centre;
    }
    float d = total > 0.f ? weighted / total : 0.f;
    if (!first) { float dd = d - prev[ij]; sq = dd * dd; }
    prev[ij] = d;
  }
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
  if ((threadIdx.x & 31) == 0 && sq > 0.f) atomicAdd(acc, (double)sq);
}
// this pass's change in angstroms (pass 0: none, -1), the pair's distogram computed again
inline double distogramChange(Trunk& t, int pass) {
  int bins = (int)M.meta("trunk.distogram.bins");
  size_t pairs = (size_t)t.n * t.n;
  float* logits = scratch<float>("disto.logits", pairs * bins);
  distogram(t, logits);
  float* prev = scratch<float>("disto.expected", pairs);
  double* acc = scratch<double>("disto.change", 1);
  CK(cudaMemsetAsync(acc, 0, sizeof(double), STREAM));
  distogramChangeK<<<blocks(pairs), 256, 0, STREAM>>>(logits, prev, acc, pairs, bins, pass == 0);
  double sum; CK(cudaMemcpyAsync(&sum, acc, sizeof(double), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return pass == 0 ? -1 : std::sqrt(sum / pairs);
}
// 🔴 THE CONTACT THRESHOLDS, CUT AGAINST THIS MODEL'S OWN DISTOGRAM. The exporter sends each token's contact
// class (shared/af3/featurise/contact-classes.js) and the bins are counted here, by the page's rule
// (shared/heads/contact-threshold.js contactBinsByPair, af3ContactBins) over THIS bundle's bin count - which
// differs by family (64; rosettafold3 65; OpenDDE 96). It used to be counted in the exporter against
// AlphaFold 3's float32 bundle whatever folded, so OpenDDE's and rf3's contact maps were cut on a 64-bin grid.
constexpr int CONTACT_CLASSES = 23;          // nucleic, ligand, the 20 amino acids in AF3 order, other protein
inline float contactAngstroms(int a, int b) {
  static const float LIGAND_PROTEIN[20] = {5, 8, 7, 7, 6, 7, 7, 5, 8, 6, 7, 7, 8, 8, 6, 6, 6, 7, 8, 6};
  auto kind = [](int c) { return c == 0 ? 0 : c == 1 ? 1 : 2; };       // nucleic, ligand, protein
  int ka = kind(a), kb = kind(b);
  if (ka == 1 && kb == 2 && b >= 2 && b < 22) return LIGAND_PROTEIN[b - 2];
  if (kb == 1 && ka == 2 && a >= 2 && a < 22) return LIGAND_PROTEIN[a - 2];
  static const float BY_KIND[3][3] = {{9, 7, 10}, {7, 5, 7}, {10, 7, 8}};   // [nucleic, ligand, protein]^2
  return BY_KIND[ka][kb];
}
__global__ void contactBinsK(const int* classes, const int* table, int* out, int n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n) return;
  out[t] = table[classes[t / n] * CONTACT_CLASSES + classes[t % n]];
}
inline const int* contactBinsDevice(int n, int bins) {
  // AF3's distogram breaks (shared/af3/trunk/distogram-bins.js binEdges), as float32, for `bins` bins
  // (OpenDDE's run from 2.25 to 25.75 A: opendde/config/model_base.py)
  const bool dde = M.flag("trunk.dialect.structuralTokens");
  const double first = dde ? 2.25 : 2.3125, last = dde ? 25.75 : 21.6875;
  std::vector<float> breaks(bins - 1);
  for (int i = 0; i < bins - 1; ++i) breaks[i] = (float)(first + (last - first) * i / (double)(bins - 2));
  double spacing = (double)breaks[bins - 2] - (double)breaks[bins - 3];
  auto top = [&](int bin) { return bin < bins - 1 ? (double)breaks[bin] : (double)breaks[bins - 2] + spacing; };
  int table[CONTACT_CLASSES * CONTACT_CLASSES];
  for (int a = 0; a < CONTACT_CLASSES; ++a)
    for (int b = 0; b < CONTACT_CLASSES; ++b) {
      double angstroms = contactAngstroms(a, b);
      int count = 0;
      while (count <= bins - 1 && top(count) <= angstroms + 1e-3) ++count;
      table[a * CONTACT_CLASSES + b] = count;
    }
  int* tableDev = scratch<int>("contact.table", CONTACT_CLASSES * CONTACT_CLASSES);
  CK(cudaMemcpyAsync(tableDev, table, sizeof(table), cudaMemcpyHostToDevice, STREAM));
  int* out = scratch<int>("contact.bins", (size_t)n * n);
  contactBinsK<<<blocks((size_t)n * n), 256, 0, STREAM>>>(Idev("batch.contactClasses"), tableDev, out, n);
  return out;
}
// Architecture-universal (sm_80..sm_120) single-pass symmetric distogram contact probability kernel.
// Eliminates disto.f32, disto.half, disto.logits, pairRowsF32K, TF32 linear, symmetriseK, and contactProbsK.
template <class PT>
__global__ void __launch_bounds__(128, 2)
distogramContactFused64K(const PT* __restrict__ pair,
                         const float* __restrict__ W,        // [128, 64] row-major FP32
                         const float* __restrict__ bias,     // [64] or nullptr
                         float symScale,
                         const int* __restrict__ contactBins,
                         const float* __restrict__ pairMask,
                         float* __restrict__ out,
                         int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 132; // 128 + 4 words -> 0 bank conflicts
  constexpr int X_STRIDE = 36;  // 32 + 4 words -> 0 bank conflicts
  __shared__ uint32_t sW[64][W_STRIDE];
  __shared__ uint32_t sX[4][16][X_STRIDE];
  __shared__ float sBias[64];

  auto cvtTf32 = [](float v) __attribute__((always_inline)) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
  };

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tig = lane & 3;

  if (tid < 64) sBias[tid] = bias ? (2.f * bias[tid]) : 0.f;
  for (int idx = tid; idx < 128 * 64; idx += 128) {
    sW[idx & 63][idx >> 6] = cvtTf32(W[idx]);
  }
  __syncthreads();

  const int nb = (n + 15) >> 4;
  const int totalBlks = (nb * (nb + 1)) >> 1;

  for (int blk = (int)blockIdx.x; blk < totalBlks; blk += (int)gridDim.x) {
    const int rev = totalBlks - 1 - blk;
    int t = (int)(0.5f * (sqrtf(8.f * (float)rev + 1.f) - 1.f));
    while (((t + 1) * (t + 2)) >> 1 <= rev) ++t;
    while ((t * (t + 1)) >> 1 > rev) --t;
    const int bi = nb - 1 - t;
    const int bj = nb - 1 - (rev - ((t * (t + 1)) >> 1));
    const int iBase = bi << 4;
    const int jBase = bj << 4;

    for (int rr = warp; rr < 16; rr += 4) {
      const int i = iBase + rr;
      if (i >= n) continue;

      float d[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f; }

      for (int kBase = 0; kBase < 128; kBase += 32) {
        const int pInStep = lane >> 2;
        const int kOff    = (lane & 3) << 3;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
          const int c = (step << 3) + pInStep;
          const int j = jBase + c;
          if (j < n) {
            const uint4 uA = *reinterpret_cast<const uint4*>(pair + ((size_t)i * n + j) * 128 + kBase + kOff);
            const uint4 uB = *reinterpret_cast<const uint4*>(pair + ((size_t)j * n + i) * 128 + kBase + kOff);
            const PT* pA = reinterpret_cast<const PT*>(&uA);
            const PT* pB = reinterpret_cast<const PT*>(&uB);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              sX[warp][c][kOff + m] = cvtTf32(toF<PT>(pA[m]) + toF<PT>(pB[m]));
            }
          } else {
#pragma unroll
            for (int m = 0; m < 8; ++m) sX[warp][c][kOff + m] = 0u;
          }
        }
        __syncwarp();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          const uint32_t a0 = sX[warp][groupID    ][kk + tig];
          const uint32_t a1 = sX[warp][groupID + 8][kk + tig];
          const uint32_t a2 = sX[warp][groupID    ][kk + tig + 4];
          const uint32_t a3 = sX[warp][groupID + 8][kk + tig + 4];
          const int kg = kBase + kk;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int nIdx = (nt << 3) + groupID;
            const uint32_t b0 = sW[nIdx][kg + tig];
            const uint32_t b1 = sW[nIdx][kg + tig + 4];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          }
        }
      }

      auto finishPair = [&](int c, int hi) __attribute__((always_inline)) {
        const int j = jBase + c;
        const bool valid = (j < n && j >= i);
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int col0 = (nt << 3) + (tig << 1);
          float v0 = (d[nt][hi]     + sBias[col0])     * symScale;
          float v1 = (d[nt][hi + 1] + sBias[col0 + 1]) * symScale;
          d[nt][hi]     = v0;
          d[nt][hi + 1] = v1;
          mx = fmaxf(mx, v0);
          mx = fmaxf(mx, v1);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

        const size_t ij = valid ? ((size_t)i * n + j) : 0;
        const size_t ji = valid ? ((size_t)j * n + i) : 0;
        const int cbIJ = valid ? contactBins[ij] : 0;
        const int cbJI = valid ? ((i == j) ? cbIJ : contactBins[ji]) : 0;
        float total = 0.f, cIJ = 0.f, cJI = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int col0 = (nt << 3) + (tig << 1);
          const float p0 = __expf(d[nt][hi]     - mx);
          const float p1 = __expf(d[nt][hi + 1] - mx);
          total += p0 + p1;
          if (col0     < cbIJ) cIJ += p0;
          if (col0 + 1 < cbIJ) cIJ += p1;
          if (col0     < cbJI) cJI += p0;
          if (col0 + 1 < cbJI) cJI += p1;
        }
        total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
        cIJ   += __shfl_xor_sync(0xffffffffu, cIJ,   1); cIJ   += __shfl_xor_sync(0xffffffffu, cIJ,   2);
        cJI   += __shfl_xor_sync(0xffffffffu, cJI,   1); cJI   += __shfl_xor_sync(0xffffffffu, cJI,   2);
        if (valid && tig == 0) {
          const float inv = 1.f / total;
          out[ij] = pairMask[ij] * cIJ * inv;
          if (i != j) out[ji] = pairMask[ji] * cJI * inv;
        }
      };
      finishPair(groupID,     0);
      finishPair(groupID + 8, 2);
    }
  }
#endif
}
inline bool launchDistogramContactFused64(Trunk& t, const int* contactBins, float* out, int bins) {
  static const bool fuseOn = !(getenv("AF3_CONF_FUSE") && !atoi(getenv("AF3_CONF_FUSE")));
  static const bool paeFuseOn = !(getenv("AF3_CONF_PAE_FUSE") && !atoi(getenv("AF3_CONF_PAE_FUSE")));
  if (!fuseOn || !paeFuseOn || !t.p16 || t.C != 128 || bins != 64 || !bf16Kernels()) return false;
  const std::string D = "trunk.distogram.";
  if (hasW(D + "hidden") || lenW(D + "halfLogits") != (size_t)128 * 64) return false;
  const float* Wd = W(D + "halfLogits");
  const float* Bd = hasW(D + "halfLogitsBias") ? W(D + "halfLogitsBias") : nullptr;
  const float symSc = distogramSymScale();
  const int nb = (t.n + 15) >> 4;
  const int totalBlks = (nb * (nb + 1)) >> 1;
  WITH_P16({
    static LF_TLS int gridCap = 0;
    if (!gridCap) {
      int dev = 0, sms = 0, maxB = 0;
      CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      CK(cudaFuncSetAttribute(distogramContactFused64K<PT>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxB, distogramContactFused64K<PT>, 128, 0));
      gridCap = sms * std::max(1, std::min(maxB, 4));
    }
    const unsigned grid = (unsigned)std::min(totalBlks, gridCap);
    distogramContactFused64K<PT><<<grid, 128, 0, STREAM>>>(
      reinterpret_cast<const PT*>(t.pair), Wd, Bd, symSc, contactBins, t.pairMask, out, t.n);
  });
  return true;
}
inline std::vector<float> contactProbabilities(Trunk& t) {
  if (!M.has("batch.contactClasses")) return {};
  int bins = (int)M.meta("trunk.distogram.bins");
  const int* contactBins = contactBinsDevice(t.n, bins);
  size_t pairs = (size_t)t.n * t.n;
  float* out = scratch<float>("disto.contact", pairs);
  if (launchDistogramContactFused64(t, contactBins, out, bins)) return download(out, pairs);
  if (shortPair(pairs, t.C)) {
    // on a card short of room in blocks of rows: a row's symmetrised logit is its own half-logit plus the
    // transposed pair's, so each block projects its rows and the column entries gathered from the pair -
    // never the [pairs, bins] logits whole (9.2 GB at 6000 tokens, twice)
    int n = t.n, C = t.C;
    size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(C, bins))));
    float* rowsT = scratch<float>("disto.rowsT", (R * n * C * (t.p16 ? 2 : 4) + 3) / 4);   // (bf16 under p16)
    float* a = scratch<float>("disto.half", R * n * bins); float* b = scratch<float>("disto.halfT", R * n * bins);
    for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
      size_t r = std::min(R, (size_t)n - r0), rows = r * n;
      const int e = t.p16 ? 2 : 4;
      const float* own = t.p16 ? reinterpret_cast<const float*>(reinterpret_cast<const zs::T*>(t.pair) + r0 * n * C)
                               : t.pair + r0 * n * C;
      distogramHalfP(own, t.p16, a, rows, C, bins);
      gatherTransposedK<<<blocks(rows * C * e / 16), 256, 0, STREAM>>>(t.pair, rowsT, n, C, r0, r, e);
      distogramHalfP(rowsT, t.p16, b, rows, C, bins);
      addK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, b, rows * bins);
      if (distogramSymScale() != 1.f) scaleK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, distogramSymScale(), rows * bins);
      contactProbsK<<<blocks(rows), 256, 0, STREAM>>>(a, contactBins + r0 * n, t.pairMask + r0 * n,
                                                      out + r0 * n, rows, bins);
    }
    return download(out, pairs);
  }
  float* logits = scratch<float>("disto.logits", pairs * bins);
  distogram(t, logits);
  contactProbsK<<<blocks(pairs), 256, 0, STREAM>>>(logits, contactBins, t.pairMask, out, pairs, bins);
  return download(out, pairs);
}
// Async contact probabilities: enqueues the distogram + contactProbsK + pinned D2H + event without
// blocking the host thread so prepareDiffusion can start immediately and host JSON rendering runs behind diffusion.
struct ContactAsyncBuf {
  float* pin = nullptr;
  size_t cap = 0;
  cudaEvent_t ev = nullptr;
  bool recorded = false;
};
inline bool contactProbabilitiesAsync(Trunk& t, ContactAsyncBuf& buf, size_t& outPairs) {
  outPairs = 0;
  if (!M.has("batch.contactClasses")) return false;
  int bins = (int)M.meta("trunk.distogram.bins");
  const int* contactBins = contactBinsDevice(t.n, bins);
  size_t pairs = (size_t)t.n * t.n;
  float* out = scratch<float>("disto.contact", pairs);
  if (launchDistogramContactFused64(t, contactBins, out, bins)) {
    // fused single-pass TF32 distogram + contact probability done
  } else if (shortPair(pairs, t.C)) {
    int n = t.n, C = t.C;
    size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(C, bins))));
    float* rowsT = scratch<float>("disto.rowsT", (R * n * C * (t.p16 ? 2 : 4) + 3) / 4);
    float* a = scratch<float>("disto.half", R * n * bins); float* b = scratch<float>("disto.halfT", R * n * bins);
    for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
      size_t r = std::min(R, (size_t)n - r0), rows = r * n;
      const int e = t.p16 ? 2 : 4;
      const float* own = t.p16 ? reinterpret_cast<const float*>(reinterpret_cast<const zs::T*>(t.pair) + r0 * n * C)
                               : t.pair + r0 * n * C;
      distogramHalfP(own, t.p16, a, rows, C, bins);
      gatherTransposedK<<<blocks(rows * C * e / 16), 256, 0, STREAM>>>(t.pair, rowsT, n, C, r0, r, e);
      distogramHalfP(rowsT, t.p16, b, rows, C, bins);
      addK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, b, rows * bins);
      if (distogramSymScale() != 1.f) scaleK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, distogramSymScale(), rows * bins);
      contactProbsK<<<blocks(rows), 256, 0, STREAM>>>(a, contactBins + r0 * n, t.pairMask + r0 * n,
                                                      out + r0 * n, rows, bins);
    }
  } else {
    float* logits = scratch<float>("disto.logits", pairs * bins);
    distogram(t, logits);
    contactProbsK<<<blocks(pairs), 256, 0, STREAM>>>(logits, contactBins, t.pairMask, out, pairs, bins);
  }
  if (buf.recorded && buf.ev) CK(cudaEventSynchronize(buf.ev));
  if (buf.cap < pairs) {
    if (buf.pin) CK(cudaFreeHost(buf.pin));
    CK(cudaMallocHost(&buf.pin, pairs * sizeof(float)));
    buf.cap = pairs;
  }
  if (!buf.ev) CK(cudaEventCreateWithFlags(&buf.ev, cudaEventDisableTiming));
  CK(cudaMemcpyAsync(buf.pin, out, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaEventRecord(buf.ev, STREAM));
  buf.recorded = true;
  outPairs = pairs;
  return true;
}

// ...on a sharded pair (several GPUs): this rank's rows, their transposed rows the same rows of z^T (one all-to-all
// transpose of the trunk's slab), every rank's probabilities read onto rank 0. Collective; rank 0's result
inline std::vector<float> contactProbabilitiesSharded(Trunk& t) {
  if (!M.has("batch.contactClasses")) return {};
  const int n = t.n, C = t.C, bins = (int)M.meta("trunk.distogram.bins");
  const int* contactBins = contactBinsDevice(n, bins);
  const size_t slab = (size_t)sh::maxStored(n) * n * C * 2, hp = heldPairs(t), hf = heldFirst(t);
  mg::Shared& zT = mg::shared("sh.ct.zT", slab);
  mg::Shared& outS = mg::shared("sh.ct.out", std::max<size_t>((size_t)sh::maxStored(n) * n, 1) * 4);
  const bool was16 = PAIR16;
  PAIR16 = true;
  sh::transpose(*t.zS, zT, n, C);
  PAIR16 = was16;
  size_t R = std::max<size_t>(1, std::min<size_t>(std::max(t.shardRows, 1), CHUNK / ((size_t)n * std::max(C, bins))));
  float* a = scratch<float>("disto.half", R * n * bins); float* b = scratch<float>("disto.halfT", R * n * bins);
  for (size_t r0 = 0; r0 < (size_t)t.shardRows; r0 += R) {
    size_t r = std::min(R, (size_t)t.shardRows - r0), rows = r * n;
    distogramHalfP(reinterpret_cast<const float*>(reinterpret_cast<const zs::T*>(t.pair) + r0 * n * C), true, a, rows, C, bins);
    distogramHalfP(reinterpret_cast<const float*>(reinterpret_cast<const zs::T*>(zT.local) + r0 * n * C), true, b, rows, C, bins);
    addK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, b, rows * bins);
    if (distogramSymScale() != 1.f) scaleK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, distogramSymScale(), rows * bins);
    contactProbsK<<<blocks(rows), 256, 0, STREAM>>>(a, contactBins + hf + r0 * n, t.pairMask + hf + r0 * n,
                                                    (float*)outS.local + r0 * n, rows, bins);
  }
  (void)hp;
  std::vector<float> out;
  mg::fence(); mg::hostFence();
  if (mg::RANK == 0) {
    out.resize((size_t)n * n);
    for (int r = 0; r < mg::WORLD; ++r) {
      int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const size_t cnt = (size_t)sh::storedRows(n, r) * n;
      if (cnt) CK(cudaMemcpy(out.data() + (size_t)rlo * n, outS.peer[r], cnt * 4, cudaMemcpyDefault));
    }
  }
  mg::release({ "sh.ct." });
  return out;
}

// The whole trunk pass. `onSeam(name, ptr, n)` sees the oracle's seams.
template <class T>
void runTrunk(Trunk& t, const std::function<void(const char*, const float*, size_t)>& onSeam) {
  embed<T>(t, onSeam); stage("embed"); memReport("  trunk: embedded");
  size_t pairs = (size_t)t.n * t.n;
  // on a card short of room, the embedder's and template stack's scratch given back before the MSA
  // stack, and the MSA stack's before the pairformer (see shortPair)
  bool tight = shortPair(pairs, t.C);
  // ...and the template stack's own triangle buffers: it runs 64 channels through the unfused path,
  // whose names the 128-channel pairformer never asks for again (4.9 GB at 2620 tokens)
  // (and the target_feat atom encoder's: its pair conditioning and working rows, ~0.5 GB at 1530 tokens, which
  // nothing reads once target_feat is built - the diffusion's encoder allocates its own)
  if (tight) releaseScratch({ "targetFeat.encoder.", "enc.", "apl.", "emb.", "tmpl.", "trib.", "grid.", "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.pg", "tri.centred",
                              "tri.t1", "tri.t2" });
  int msaBlocks = 0; while (M.has("trunk.msaBlocks." + std::to_string(msaBlocks) + ".pairChannels")) ++msaBlocks;
  // helico (msaFree) was trained with no MSA module at all - its blob carries the module's untrained initialisation,
  // which no pass may run (Helico's model/helico.py: `if self.config.use_msa: z = self.msa_module(...)`)
  if (M.flag("trunk.dialect.msaFree")) msaBlocks = 0;
  // boltz2 adds the pre-MSA pair back: its MSA module returns the updated z and the caller adds z
  // (sized at the pair's own width - it was f32 for a bf16 pair, 17.6 GB a rank at 16,549 tokens on 8 - and kept in pinned
  // host memory through the MSA stack where the card is short of room: 8.8 GB of a rank's 6.5 free there)
  void* zIn = nullptr; bool zHost = false;
  const size_t zElems = heldPairs(t) * t.C, zBytes = zElems * (t.p16 ? 2 : 4);
  if (M.flag("trunk.dialect.msaDoubleAddPair")) {
    // (sharded: room for it beside the triangle's whole form, which the MSA stack's blocks make next - asked of the free
    // memory before them, the copy alone fitted and left the triangle 1 GB short)
    // ...and on one GPU, beside the triangle's whole b (bf16) and a parallel block's copy of the pair (chai-1's MSA
    // blocks): asked of the copy alone, chai-1 at 4,080 tokens kept its 8.5 GB here and the MSA stack's triangle then
    // found 6.7 GB free beside it and par.base
    // ...and beside the MSA stack's own working scratch, which the blocks hold while their triangle makes b: the outer
    // product's and the pair transition's rows, 2.25 bytes a channel a pair for boltz2 (10.6 GB at 6,080 tokens) and
    // 4.4 with chai-1's grouped outer product (7.8 GB at 3,712). Asked without them, boltz2 kept its 9.5 GB copy on a
    // 40 GB A100 at 6,080 tokens and the triangle found 6.6 GB free beside it (2026-12-01)
    const bool grouped = M.flag("trunk.dialect.groupedOuterProduct");
    const size_t beside = sharded(t) ? sh::wholeFormBytes(t.n, t.C, t.p16 ? 2 : 4)
      : (size_t)((double)t.n * t.n * t.C * (2 + (grouped ? 4.5 : 2.3))) + (grouped ? zBytes : 0);
    zHost = !lever("msa.prePairOnCard", zBytes + beside);
    if (zHost) {
      static LF_TLS void* host = nullptr; static LF_TLS size_t have = 0;
      if (have < zBytes) {
        if (host) CK(cudaFreeHost(host));
        if (cudaMallocHost(&host, zBytes) != cudaSuccess) {
          fprintf(stderr, "cannot pin %.2f GB of host memory for boltz2's pre-MSA pair\n", zBytes / 1e9); lfExit(1);
        }
        have = zBytes;
      }
      zIn = host;
    } else zIn = scratch<char>("trunk.zBeforeMsa", zBytes);
    CK(cudaMemcpyAsync(zIn, t.pair, zBytes, cudaMemcpyDefault, STREAM));
  }
  // Only the pair and single survive the stack. The next pass embeds a
  // fresh MSA, so the final block need only produce its pair update.
  if (msaLate::usable(t, t.msaLateNormal) && (msaLate::ht() || msaLate::identity()) && !t.msaLateActive) {
    const int preS = msaLate::identity() ? t.Sfull : msaLate::targetS();
    if (preS > 0 && (msaLate::identity() || (t.Sfull > preS && msaLate::computeKeep(t) < preS)))
      (void)scratch<float>("msalate.mask", (size_t)preS * t.n);
  }
  const int savedMsaS = t.S;
  float* const savedMsaMask = t.msaMask;
  t.msaMaskHt = nullptr;
  if (t.msaLateActive && !msaLate::k0Exact()) {
    t.S = t.msaLateS;
    t.msaMaskHt = msaLate::maskForLate(t);
  }
  for (int k = 0; k < msaBlocks; ++k) msaBlock<T>(t, k, k + 1 == msaBlocks);
  t.S = savedMsaS;
  t.msaMask = savedMsaMask;
  t.msaMaskHt = nullptr;
  if (zIn && !zHost) WITH_PT(t.p16, pairAddK<PT, PT><<<blocks((zElems & 3) == 0 ? (zElems >> 2) : zElems), 256, 0, STREAM>>>(t.pair, reinterpret_cast<const PT*>(zIn), zElems));
  else if (zIn) WITH_PT(t.p16, {
    const size_t per = std::min(zElems, CHUNK);
    PT* back = scratch<PT>("trunk.zBack", per);
    for (size_t e0 = 0; e0 < zElems; e0 += per) {
      const size_t e = std::min(per, zElems - e0);
      CK(cudaMemcpyAsync(back, reinterpret_cast<const PT*>(zIn) + e0, e * sizeof(PT), cudaMemcpyHostToDevice, STREAM));
      pairAddK<PT, PT><<<blocks((e & 3) == 0 ? (e >> 2) : e), 256, 0, STREAM>>>(reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + e0), back, e);
    }
    releaseScratch({ "trunk.zBack" });
  });
  memReport("  trunk: MSA stack");
  if (tight) releaseScratch({ "msaatt.", "opm.", "gopm.", "trunk.zBeforeMsa", "trib." });
  onSeam("z_after_msa", t.pair, pairs * t.C);
  int blocks_ = 0; while (M.has("trunk.pairformerBlocks." + std::to_string(blocks_) + ".singleChannels")) ++blocks_;
  int mixer = 0; while (M.has("trunk.pairMixerBlocks." + std::to_string(mixer) + ".singleChannels")) ++mixer;
  if (!mixer) onSeam("trunk_in_single", t.single, (size_t)t.n * t.Cs);    // (Mol-1's is after its PairMixer, as the reference taps it)
  PAIR16 = t.p16;                // (the pair's storage is bf16 for the whole fold: t.p16)
  if (mixer) {
    // Mol-1: eight PairMixer blocks at the pair's width, then the pairformer at its own narrower one between two
    // bias-free adapters - the narrow pair a buffer of its own, the full pair rewritten from it after
    if (sharded(t)) { fprintf(stderr, "Mol-1's split trunk has no several-GPU form yet\n"); lfExit(1); }
    for (int k = 0; k < mixer; ++k)
      pairformerBlockAt<T>(t.pair, t.single, t.pairMask, t.seqMask, t.n, t.C, t.Cs,
                           "trunk.pairMixerBlocks." + std::to_string(k), t.swap, t.divide);
    memReport("  trunk: PairMixer");
    const int Cn = (int)M.meta("trunk.trunkPairChannels");
    float* narrow = scratch<float>("trunk.narrowPair", (pairs * Cn * (t.p16 ? 2 : 4) + 3) / 4);
    pairWidthLinear<T>(t.pair, narrow, t.p16, pairs, t.C, Cn, "trunk.trunkPairIn");
    onSeam("trunk_in_pair", narrow, pairs * Cn);
    onSeam("trunk_in_single", t.single, (size_t)t.n * t.Cs);
    for (int k = 0; k < blocks_; ++k)
      pairformerBlockAt<T>(narrow, t.single, t.pairMask, t.seqMask, t.n, Cn, t.Cs,
                           "trunk.pairformerBlocks." + std::to_string(k), t.swap, t.divide);
    onSeam("trunk_out_pair", narrow, pairs * Cn);
    pairWidthLinear<T>(narrow, t.pair, t.p16, pairs, Cn, t.C, "trunk.trunkPairOut");
    PAIR16 = false;
    memReport("  trunk: pairformer");
    // (given back only where a pass gives its stages' scratch back: a recycle pass may be a captured graph)
    if (tight) releaseScratch({ "trunk.narrowPair", "pw.", "tri.", "trib.", "grid.", "tr.", "st." });
    onSeam("pair", t.pair, pairs * t.C);
    onSeam("single", t.single, (size_t)t.n * t.Cs);
    return;
  }
  // (...and a Hopper card, measured on a GH200 - AF3_ST_FORK=0/1 on any card)
  static const int stForkEnv = getenv("AF3_ST_FORK") ? atoi(getenv("AF3_ST_FORK")) : -1;
  // (on Hopper it forks only inside a captured pass - singleTrack's caller: an eager launch on the second stream cost the
  // diffusion 17 ms a fold there. Whole folds on a GH200, off / on: AlphaFold 3 337.6 / 335.7 ms at 261 tokens, 640.7 / 639.4 at
  // 512; Boltz-2 401.7 / 398.0 and 783.8 / 782.2; nothing below 200 tokens, where the pass is not captured)
  ST_FORK = !sharded(t) && (stForkEnv >= 0 ? stForkEnv != 0 : (ccMajor() == 8 || ccMajor() == 12 || hopperKernels()));
  int k = 0;
  if constexpr (std::is_same_v<T, half>) {
    // Chai-1 reads the block input five times. Preserve it until singleTrack
    // finishes and accumulate into the other buffer. An even number of blocks
    // puts the result back in t.pair without any full-pair copies.
    if (blocks_ >= 2 && M.flag("trunk.dialect.parallelPairformer") && !sharded(t) && PAIR16 &&
        t.C == tri90::CZ && !TIGHT_STACK && !shortPair(pairs, t.C) && t.n >= FUSED_WIDE_MIN_TOKENS &&
        (fp8TriHopper() || hopperTriangle16(t.n)) && tri90::use(t.n) && fitsSmem(wideTriFitsSmem(t.C))) {
      float* src = t.pair;
      float* dst = scratch<float>("par.base", pairs * t.C / 2);
      const int np = trianglePlaneSize(t.n);
      for (; k < (blocks_ & ~1); ++k) {
        const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
        // The input is ready now. Only the single track's pair logits read
        // it, so the rest of the track can run alongside this block.
        scheduleSingleTrack<T>(src, t.single, t.seqMask, t.n, t.C, t.Cs, B, nullptr);
        if (fp8TriHopper()) {
          auto* prod = scratch<__nv_bfloat16>("tri.pbf", (size_t)np * np * t.C);
          triangle256(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing", true, prod, src, dst);
        } else {
          triangle256Bf16(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing", true,
                          t.divide ? 1.f / t.n : 1.f, src, dst);
        }
        RESIDUAL_INTO = dst;
        for (auto u : {PairUpdate::TriIn, PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition}) {
          RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
          runPairUpdate<T>(u, src, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
        }
        RESIDUAL_INTO = nullptr;
        std::swap(src, dst);
      }
      singleTrackJoin();
    }
  }
  for (; k < blocks_; ++k) {
    if (k == fl90::PV_BLK_SAFE && !tight && !fl90::PV_HACC_OFF && PAIR16 && !sharded(t)) {      // (#858)
      const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
      fl90::PV_HACC_OFF = true;
      pairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, shortPair((size_t)t.n * t.n, t.C));
      fl90::PV_HACC_OFF = false;
      scheduleSingleTrack<T>(t.pair, t.single, t.seqMask, t.n, t.C, t.Cs, B, nullptr);
      continue;
    }
    if (k == fl90::PV_BLK_LOOK && !tight && pairformerBlockLooked<T>(t, k)) continue;      // (#848)
    // (#857) 16-bit above 1,024 tokens: the last block's pair attention with 16x the numerator's room (no #195), as the confidence head's last block
    // (common.cuh CONF_LAST_BLOCK): every protein job that lost its trunk overflowed first in this block, identical chains from 1,200 tokens on.
    // No time on clean folds (1,200 / 1,400). AF3_TRUNK_GUARD=<n>: above n tokens; =0: off
    static const int guardN = getenv("AF3_TRUNK_GUARD") ? (atoi(getenv("AF3_TRUNK_GUARD")) > 0 ? atoi(getenv("AF3_TRUNK_GUARD")) : INT_MAX) : 1024;
    const bool was = fl90::CONF_LAST_BLOCK;
    fl90::CONF_LAST_BLOCK = was || (k == blocks_ - 1 && t.n > guardN && !fp8TriHopper() && lfmath::allowApprox2());
    const bool canFuseNext = (k + 1 < blocks_) && (k + 1 != fl90::PV_BLK_SAFE) && (k + 1 != fl90::PV_BLK_LOOK);
    const std::string nextB = canFuseNext ? ("trunk.pairformerBlocks." + std::to_string(k + 1)) : std::string();
    COV_BLOCK = k; pairformerBlock<T>(t, k, nextB); COV_BLOCK = -1;
    fl90::CONF_LAST_BLOCK = was;
  }
  gout90::FUSE_TIN8 = {};
  if (tin90::LNH.want) tin90::lnhStandalone();     // (the last block's logits: no next block to take them)
  tin90::stLateFlush();
  ST_FORK = false; singleTrackJoin();
  PAIR16 = false;
  memReport("  trunk: pairformer");
  // ...and the pair track's own, before the next pass's template stack allocates beside it: held, they
  // put a recycle pass's peak at its embedding (17.71 against 12.88 GB at 1572 tokens)
  if (tight) releaseScratch({ "tri.", "trib.", "grid.", "tr.", "st." });
  onSeam("trunk_out_pair", t.pair, pairs * t.C);
  onSeam("single", t.single, (size_t)t.n * t.Cs);
}
