#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define AF3_HOST_O3 __attribute__((optimize("O3")))
#else
#define AF3_HOST_O3
#endif

namespace scoresfast {

inline float pdbRoundFast(float v) {
  return (float)(std::nearbyint((double)v * 1000.0) / 1000.0);
}

inline uint64_t cellKey64(long a, long b, long c) {
  return ((uint64_t)(a & 0x1FFFFF) << 42) | ((uint64_t)(b & 0x1FFFFF) << 21) | (uint64_t)(c & 0x1FFFFF);
}

inline uint32_t hashKey64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  return (uint32_t)k;
}

AF3_HOST_O3 inline bool hasClashFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                     const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      (int)c, a.seq });
    }
  }
  const int n = (int)pts.size();
  if (!n) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  auto cell = [&](float v) { return (long)std::floor(v / R); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<char> clash(n, 0);
  for (int i = 0; i < n; ++i) {
    const P& pi = pts[i];
    const long cx = cell(pi.x), cy = cell(pi.y), cz = cell(pi.z);
    for (long dx = -1; dx <= 1 && !clash[i]; ++dx)
      for (long dy = -1; dy <= 1 && !clash[i]; ++dy)
        for (long dz = -1; dz <= 1 && !clash[i]; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const P& pj = pts[j];
            const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
            if (ex * ex + ey * ey + ez * ez > R2) continue;
            if (std::abs(pi.seq - pj.seq) > 1 || pi.chain != pj.chain) { clash[i] = 1; break; }
          }
        }
  }
  std::vector<std::pair<size_t, size_t>> perChain(chains.size(), {0, 0});
  for (int i = 0; i < n; ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (const auto& v : perChain)
    if (v.first && (v.second > 100 || (double)v.second / v.first > 0.5)) return true;
  return false;
}

struct DotsTable {
  alignas(64) float x[416], y[416], z[416];
  float wSum[402];
  DotsTable() {
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2;
    const float kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      int idx = i + N;
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      x[idx] = std::sin(lon) * std::cos(lat);
      y[idx] = std::cos(lon) * std::cos(lat);
      z[idx] = std::sin(lat);
    }
    for (int idx = 401; idx < 416; ++idx) x[idx] = y[idx] = z[idx] = 0.f;
    const float weight = (4 * kPI) / 401;
    wSum[0] = 0.f;
    for (int k = 1; k <= 401; ++k) wSum[k] = wSum[k - 1] + weight;
  }
};

struct DsspAtom { float x, y, z, r; int res; };
struct DsspCand { float x, y, z, r2, d; };

inline int dsspSimdMode() {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  static const int mode = [] {
    if (getenv("AF3_SCORE_SIMD") && !atoi(getenv("AF3_SCORE_SIMD"))) return 0;
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
  return mode;
#else
  return 0;
#endif
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
__attribute__((target("avx512f"), optimize("O3", "fp-contract=off"), noinline))
inline int dsspFreeAvx512(const DotsTable& D, const DsspCand* cands, int nc, float radius) {
  int freeCnt = 0;
  const __m512 vrad = _mm512_set1_ps(radius);
  for (int k = 0; k < 400; k += 16) {
    const __m512 px = _mm512_mul_ps(_mm512_load_ps(D.x + k), vrad);
    const __m512 py = _mm512_mul_ps(_mm512_load_ps(D.y + k), vrad);
    const __m512 pz = _mm512_mul_ps(_mm512_load_ps(D.z + k), vrad);
    __mmask16 alive = 0xFFFFu;
    for (int c = 0; c < nc; ++c) {
      const __m512 ex = _mm512_sub_ps(px, _mm512_set1_ps(cands[c].x));
      const __m512 ey = _mm512_sub_ps(py, _mm512_set1_ps(cands[c].y));
      const __m512 ez = _mm512_sub_ps(pz, _mm512_set1_ps(cands[c].z));
      const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
      alive = _mm512_mask_cmp_ps_mask(alive, _mm512_set1_ps(cands[c].r2), d2, _CMP_LT_OQ);
      if (!alive) break;
    }
    freeCnt += __builtin_popcount((unsigned)alive);
  }
  const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
  int ok = 1;
  for (int c = 0; c < nc; ++c) {
    const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
    if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
  }
  return freeCnt + ok;
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2")
__attribute__((target("avx2"), optimize("O3", "fp-contract=off"), noinline))
inline int dsspFreeAvx2(const DotsTable& D, const DsspCand* cands, int nc, float radius) {
  int freeCnt = 0;
  const __m256 vrad = _mm256_set1_ps(radius);
  for (int k = 0; k < 400; k += 8) {
    const __m256 px = _mm256_mul_ps(_mm256_load_ps(D.x + k), vrad);
    const __m256 py = _mm256_mul_ps(_mm256_load_ps(D.y + k), vrad);
    const __m256 pz = _mm256_mul_ps(_mm256_load_ps(D.z + k), vrad);
    int alive = 0xff;
    for (int c = 0; c < nc; ++c) {
      const __m256 ex = _mm256_sub_ps(px, _mm256_set1_ps(cands[c].x));
      const __m256 ey = _mm256_sub_ps(py, _mm256_set1_ps(cands[c].y));
      const __m256 ez = _mm256_sub_ps(pz, _mm256_set1_ps(cands[c].z));
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      alive &= _mm256_movemask_ps(_mm256_cmp_ps(_mm256_set1_ps(cands[c].r2), d2, _CMP_LT_OQ));
      if (!alive) break;
    }
    freeCnt += __builtin_popcount(alive);
  }
  const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
  int ok = 1;
  for (int c = 0; c < nc; ++c) {
    const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
    if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
  }
  return freeCnt + ok;
}
#pragma GCC pop_options
#endif

AF3_HOST_O3 inline void dsspRange(const DsspAtom* pts, const uint64_t* cellKey, const int* head, const int* next,
                                  uint32_t hMask, float cellW, int lo, int hi, float* surface) {
  static const DotsTable D;
  const int simdMode = dsspSimdMode();
  const float kWater = 1.4f;
  auto cell = [&](float v) { return (long)std::floor(v / cellW); };
  std::vector<DsspCand> cands;
  cands.reserve(64);
  for (int i = lo; i < hi; ++i) {
    const DsspAtom& a = pts[i];
    cands.clear();
    const long cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
    for (long dx = -1; dx <= 1; ++dx)
      for (long dy = -1; dy <= 1; ++dy)
        for (long dz = -1; dz <= 1; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const DsspAtom& b = pts[j];
            const float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
            const float d2 = ex * ex + ey * ey + ez * ez;
            float test = (a.r + kWater) + (b.r + kWater);
            test *= test;
            if (d2 < test && d2 > 0.0001f)
              cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
          }
        }
    std::sort(cands.begin(), cands.end(), [](const DsspCand& p, const DsspCand& q) { return p.d < q.d; });
    const float radius = a.r + kWater;
    const int nc = (int)cands.size();
    int freeCnt = 0;
    if (nc == 0) {
      freeCnt = 401;
    } else {
#if defined(__x86_64__)
#if defined(__GNUC__) && !defined(__clang__)
      if (simdMode == 2) {
        freeCnt = dsspFreeAvx512(D, cands.data(), nc, radius);
      } else if (simdMode == 1) {
        freeCnt = dsspFreeAvx2(D, cands.data(), nc, radius);
      } else
#endif
      {
      const __m128 vrad = _mm_set1_ps(radius);
      for (int k = 0; k < 400; k += 4) {
        const __m128 px = _mm_mul_ps(_mm_load_ps(D.x + k), vrad);
        const __m128 py = _mm_mul_ps(_mm_load_ps(D.y + k), vrad);
        const __m128 pz = _mm_mul_ps(_mm_load_ps(D.z + k), vrad);
        int alive = 0xf;
        for (int c = 0; c < nc; ++c) {
          const __m128 ex = _mm_sub_ps(px, _mm_set1_ps(cands[c].x));
          const __m128 ey = _mm_sub_ps(py, _mm_set1_ps(cands[c].y));
          const __m128 ez = _mm_sub_ps(pz, _mm_set1_ps(cands[c].z));
          const __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, ex), _mm_mul_ps(ey, ey)), _mm_mul_ps(ez, ez));
          alive &= _mm_movemask_ps(_mm_cmplt_ps(_mm_set1_ps(cands[c].r2), d2));
          if (!alive) break;
        }
        freeCnt += __builtin_popcount(alive);
      }
      {
        const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
      }
#elif defined(__aarch64__)
      const float32x4_t vrad = vdupq_n_f32(radius);
      for (int k = 0; k < 400; k += 4) {
        const float32x4_t px = vmulq_f32(vld1q_f32(D.x + k), vrad);
        const float32x4_t py = vmulq_f32(vld1q_f32(D.y + k), vrad);
        const float32x4_t pz = vmulq_f32(vld1q_f32(D.z + k), vrad);
        uint32x4_t alive = vdupq_n_u32(0xffffffffu);
        for (int c = 0; c < nc; ++c) {
          const float32x4_t ex = vsubq_f32(px, vdupq_n_f32(cands[c].x));
          const float32x4_t ey = vsubq_f32(py, vdupq_n_f32(cands[c].y));
          const float32x4_t ez = vsubq_f32(pz, vdupq_n_f32(cands[c].z));
          const float32x4_t d2 = vaddq_f32(vaddq_f32(vmulq_f32(ex, ex), vmulq_f32(ey, ey)), vmulq_f32(ez, ez));
          alive = vandq_u32(alive, vcltq_f32(vdupq_n_f32(cands[c].r2), d2));
          if (vmaxvq_u32(alive) == 0) break;
        }
        freeCnt += (int)(vaddvq_u32(vshrq_n_u32(alive, 31)));
      }
      {
        const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
#else
      for (int k = 0; k < 401; ++k) {
        const float px = D.x[k] * radius, py = D.y[k] * radius, pz = D.z[k] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
#endif
    }
    surface[i] = D.wSum[freeCnt] * radius * radius;
  }
}

AF3_HOST_O3 inline std::vector<int> dsspAccessibilityFast(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain,
                                                          const float* x, int maxThreads) {
  const float kWater = 1.4f;
  std::vector<DsspAtom> pts;
  pts.reserve(chain.residues.size() * 9);
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      r, (int)ri });
    }
  const int n = (int)pts.size();
  const float cellW = 2 * (1.87f + kWater);
  auto cell = [&](float v) { return (long)std::floor(v / cellW); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<float> surface(n, 0.f);
  const int grain = dsspSimdMode() == 2 ? 1024 : (dsspSimdMode() == 1 ? 512 : 256);
  int nt = std::max(1, std::min(maxThreads, n / grain + 1));
  if (nt <= 1 || n < 2 * grain) {
    dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, 0, n, surface.data());
  } else {
    std::vector<std::thread> th;
    th.reserve(nt - 1);
    for (int t = 1; t < nt; ++t)
      th.emplace_back(dsspRange, pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW,
                      n * t / nt, n * (t + 1) / nt, surface.data());
    dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, 0, n / nt, surface.data());
    for (auto& t : th) t.join();
  }
  std::vector<float> acc(chain.residues.size(), 0.f);
  for (int i = 0; i < n; ++i) acc[pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

inline double fractionDisorderedFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                     const float* x, int maxThreads) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq;
    seq.reserve(c.residues.size());
    for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end())
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibilityFast(atoms, c, x, maxThreads), c)).first;
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0;
  for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}

inline int usableHostCpus() {
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    const int n = CPU_COUNT(&set);
    if (n > 0) return n;
  }
#endif
  return std::max(1, (int)std::thread::hardware_concurrency());
}

inline StructureScores structureScoresFast(const std::vector<float>& x, const FoldAtoms& fa, int parallelSamples = 1) {
  static const bool fastOn = !(getenv("AF3_FAST_SCORE") && !atoi(getenv("AF3_FAST_SCORE")));
  if (!fastOn) return structureScores(x);
  static const int hw = usableHostCpus();
  static const int perSmpCap = getenv("AF3_SCORE_THREADS") ? atoi(getenv("AF3_SCORE_THREADS")) : 6;
  const int nt = std::max(1, std::min(parallelSamples > 1 ? perSmpCap : hw, hw / std::max(1, parallelSamples)));
  return { protenixScores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data()) : hasClashFast(fa.atoms, fa.chains, x.data()),
           fractionDisorderedFast(fa.atoms, fa.chains, x.data(), nt) };
}

}  // namespace scoresfast
