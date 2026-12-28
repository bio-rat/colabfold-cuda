// Atom-ToMA: high-noise (~8:1) polymer atom-to-residue coarsening across AtomEncoder (3 blks) + AtomDecoder (3 blks).
// Standard multi-atom protein residues with a live unmasked CA anchor collapse to 1 coarse atom (CA static conditioning
// + residue-centroid noisy 3D coordinates) on high-noise steps (levels[step-1] >= AF3_ATOM_TOMA_SIGMA, default 256 A).
// Ligands, DNA, RNA, modified residues, covalently bonded residues, and residues with missing/masked CA stay 1:1.
// Decoding broadcasts the coarse update into denoiseOutK / eulerMaskLnStepK, whose native skip = 256 / (sigma^2 + 256)
// performs exact Wiener local shrinkage unpooling before the remaining full-atom 1:1 steps restore exact stereochemistry.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <stdint.h>

namespace atom_toma {

__global__ void __launch_bounds__(32)
poolPosK(const float* __restrict__ scaled, float* __restrict__ scaledC,
         const int* __restrict__ repAtom, const uint8_t* __restrict__ isMerged,
         const float* __restrict__ refMask, const float* __restrict__ predMask,
         int n, int dense) {
  const int t = (int)blockIdx.x;
  const int k = (int)blockIdx.y;
  const int s = (int)threadIdx.x;
  const size_t atoms = (size_t)n * (size_t)dense;
  const size_t sampleOff = (size_t)k * atoms;
  if (!isMerged[t]) {
    if (s < dense) {
      const size_t a = (size_t)t * (size_t)dense + (size_t)s;
      const size_t off = (sampleOff + a) * 3;
      const bool live = (refMask[a] > 0.f) && (!predMask || predMask[a] > 0.f);
      if (live) {
        scaledC[off]     = scaled[off];
        scaledC[off + 1] = scaled[off + 1];
        scaledC[off + 2] = scaled[off + 2];
      } else {
        scaledC[off]     = 0.f;
        scaledC[off + 1] = 0.f;
        scaledC[off + 2] = 0.f;
      }
    }
    return;
  }
  float m = 0.f, x = 0.f, y = 0.f, z = 0.f;
  if (s < dense) {
    const size_t a = (size_t)t * (size_t)dense + (size_t)s;
    const bool live = (refMask[a] > 0.f) && (!predMask || predMask[a] > 0.f);
    if (live) {
      const size_t off = (sampleOff + a) * 3;
      m = 1.f;
      x = scaled[off];
      y = scaled[off + 1];
      z = scaled[off + 2];
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    m += __shfl_xor_sync(0xffffffffu, m, o);
    x += __shfl_xor_sync(0xffffffffu, x, o);
    y += __shfl_xor_sync(0xffffffffu, y, o);
    z += __shfl_xor_sync(0xffffffffu, z, o);
  }
  if (s == 0) {
    const int rep = repAtom[t];
    const float inv = m > 0.f ? (1.f / m) : 0.f;
    const size_t off = (sampleOff + (size_t)rep) * 3;
    scaledC[off]     = x * inv;
    scaledC[off + 1] = y * inv;
    scaledC[off + 2] = z * inv;
  }
}

inline void launchPoolPos(const float* scaled, float* scaledC, const int* repAtom, const uint8_t* isMerged,
                          const float* refMask, const float* predMask, int n, int dense, int ns, cudaStream_t stream) {
  poolPosK<<<dim3((unsigned)n, (unsigned)ns), 32, 0, stream>>>(
      scaled, scaledC, repAtom, isMerged, refMask, predMask, n, dense);
}

inline bool identity() {
  static const bool v = (getenv("AF3_ATOM_TOMA_IDENTITY") && atoi(getenv("AF3_ATOM_TOMA_IDENTITY")) != 0) ||
                        (getenv("AF3_ATOM_TOMA_ID") && atoi(getenv("AF3_ATOM_TOMA_ID")) != 0);
  return v;
}

// Default OFF (opt-in AF3_ATOM_TOMA=1 under --approx=2; AF3_ATOM_TOMA_ID=1 enables 1:1 identity verification).
inline int modeEnv() {
  static const int v = getenv("AF3_ATOM_TOMA") ? atoi(getenv("AF3_ATOM_TOMA")) : 0;
  return v;
}

inline bool align4() {
  static const bool v = !(getenv("AF3_ATOM_TOMA_ALIGN4") && atoi(getenv("AF3_ATOM_TOMA_ALIGN4")) == 0);
  return v;
}

inline double sigma() {
  static const double v = [] {
    const char* s = getenv("AF3_ATOM_TOMA_SIGMA");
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

inline int minN() {
  static const int v = getenv("AF3_ATOM_TOMA_MIN_N") ? atoi(getenv("AF3_ATOM_TOMA_MIN_N")) : 400;
  return v;
}

inline bool traceOn() {
  static const bool v = getenv("AF3_ATOM_TOMA_TRACE") && atoi(getenv("AF3_ATOM_TOMA_TRACE")) != 0;
  return v;
}

struct Ovr {
  AtomShape sh;
  Gather t2q, q2t, q2tBcast, q2k, tq, tk;
  const int* h_q2kIdx = nullptr;
  const float* h_q2kMask = nullptr;
  const float* d_refMask = nullptr;
  int idMode = 0;
};

} // namespace atom_toma

inline LF_TLS const atom_toma::Ovr* ATOM_TOMA_OVR = nullptr;
inline LF_TLS bool ATOM_TOMA_ACTIVE = false;

struct AtomTomaScope {
  const atom_toma::Ovr* prev;
  explicit AtomTomaScope(const atom_toma::Ovr* p) : prev(ATOM_TOMA_OVR) { ATOM_TOMA_OVR = p; }
  ~AtomTomaScope() { ATOM_TOMA_OVR = prev; }
};
