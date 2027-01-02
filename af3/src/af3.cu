// AlphaFold 3 in CUDA - the driver.
//
//   af3 <data-dir> --bundle=<dir> --family=<model> [--exact] [--out=fold.pdb] ...
//
// Reads <data-dir>/model.{idx,bin} (cpp/featurise/af3-featurise) and folds it: the fast path by default, --exact the
// float32 one; a seam the input carries an oracle for is checked on the way.
// (#875: AF3's pair stream is f16, zstream.cuh. The same line in af3.cu and fp8pair.cu: the two units share the pair. -DAF3_Z_F16=0: bf16)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#ifndef AF3_ONE_UNIT            // (-DAF3_ONE_UNIT: one translation unit, as before the split)
#define LF_FL90_CORE_TU_SPLIT 1        // flash90K, q6Fold and the D16 forms: the flash90_core*_tu.cu units'
#define LF_FL90_STREAM_TU_SPLIT 1      // flash90's streamRows kernels are the flash90_stream*_tu.cu units'
#define LF_TOK90_TU_SPLIT 1            // tok90's kernels are the tok90_*_tu.cu units'
#define LF_GOUTGGIN90_TU_SPLIT 1
#define LF_FUSED256_TU_SPLIT 1
#define LF_FUSEDTRIANGLE_TU_SPLIT 1
#define LF_TRIINGEMM_TU_SPLIT 1
#define LF_FUSEDTRANSITION_TU_SPLIT 1
#define LF_TOUT90_TU_SPLIT 1          // tout90's kernels are tout90_tu.cu's
#endif
// (The Hopper atom-block kernels are a unit of their own, atom90_tu.cu: atom90_host.cuh then keeps atom90_kernels.cuh out of
//  this one. -DAF3_ONE_UNIT: the kernels here again, and atom90_tu.cu compiles to nothing - the one-unit reference build.)
#ifndef AF3_ONE_UNIT
#define LF_ATOM90_TU_SPLIT 1
#endif
#include "../../cpp/featurise/standalone_api.h"
// (the standalone featuriser's "every input is written, or its failure is" - the definition of cpp/featurise/standalone.h, word
// for word, so the two objects share the one variable; a fold whose input another process writes never sees it set)
#include <atomic>
namespace lf { namespace standalone { inline std::atomic<bool> FEATURISED{false}; } }
#include "../../cpp/featurise/run_defaults.h"
#include <dirent.h>
#include <future>
#include "af3_defaults.cuh"   // (lnRowsToShared's vector loads, LN_VEC_MIN_K: the units of the split read the same line)
#include "trunk.cuh"
#include "atom.cuh"
#include "diffusion.cuh"
#include "sampler.cuh"
#include "../../cpp/af3/src/scores.cuh"
#include "scoresfast.cuh"
#include "confidence.cuh"
#include "structural.cuh"
#include "../../cpp/featurise/af3_weights.h"   // the weight walk: the bundle read as published, no map
#include "profile.cuh"
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <sys/stat.h>

// (fable #719; found by gemini on the SXM box - same coordinates, another element column - and traced by claude and chatgpt)
// The input's two text files beside its tensors - template.pdb (chains, residue names, elements, declared bonds) and
// components.txt (the ligands' whole codes) - are read LATE: by the score's atom table, the PDB / mmCIF writers and --frames,
// when the diffusion is under way or over. The standalone featuriser's directory is under /dev/shm, and systemd-logind
// empties a user's files there when their last login session closes (RemoveIPC=yes, its default: a fold started over ssh
// with nohup, then a logout; or any other short session ending). The tensors were loaded by then, these files were not, and
// the readers take a missing template.pdb for an older exporter's input: every heavy atom's element C, no molecule types,
// three-letter ligand codes, no bonds - a structure written wrong without a word.
// So the two files are copied at load, when the tensors are read, into a directory of this process's own outside /dev/shm,
// and DATA_DIR - the one name every late reader makes its paths of - is that directory. The same text through the same
// parsers: the outputs are the bytes they were. An input that has no template.pdb (an older exporter's) keeps DATA_DIR on
// itself, as before. An input that is being removed while it is read stops the job and says why, rather than fold what
// cannot be written (see the loop below). AF3_SIDECAR_COPY=0: no copy, DATA_DIR is the input (as it was);
// AF3_SIDECAR_DIR: where the copy's directory is made (default $TMPDIR unless that is /dev/shm, else /tmp).
static std::string SIDECAR_DIR;
static pid_t SIDECAR_PID = 0;             // (the directory is its maker's: a forked child makes its own and never removes this one)
static const char* const SIDECAR_NAMES[2] = {"template.pdb", "components.txt"};
static void sidecarCleanUp() {
  if (SIDECAR_DIR.empty() || SIDECAR_PID != getpid()) return;
  for (const char* n : SIDECAR_NAMES) unlink((SIDECAR_DIR + "/" + n).c_str());
  rmdir(SIDECAR_DIR.c_str());
}
static bool keepSidecars(const std::string& in, std::string& dataDir, const bool had[2]) {
  static const bool on = !(getenv("AF3_SIDECAR_COPY") && !atoi(getenv("AF3_SIDECAR_COPY")));
  dataDir = in;
  if (!on) return true;
  const std::string idx = in + "/model.idx";
  auto lost = [&](const std::string& what) {
    fprintf(stderr, "af3: the input %s is being removed (%s). Under /dev/shm that is systemd-logind's RemoveIPC at the end of a login "
                    "session: keep a session open, enable lingering, or give an input directory elsewhere\n", in.c_str(), what.c_str());
    return false;
  };
  // A removal in progress is never taken for an input without these files (chatgpt's review: rm deletes template.pdb before
  // model.idx). `had` is which of them the input had before its tensors were read: one that was there and cannot be read now is a
  // removal; and one that was not there then and is not there now counts as absent only while model.idx still stands after the
  // reads. A file that WAS read is whole - an unlink does not touch an open file - and is kept whatever happens to the directory
  // afterwards: with both read the fold has all it needs, as it has when the directory goes a second later. No retry and no
  // directory timestamps: those are a clock tick coarse, and a removal inside one tick does not move them.
  std::string text[2]; bool have[2] = {false, false};
  for (int k = 0; k < 2; ++k) {
    std::ifstream f(in + "/" + SIDECAR_NAMES[k], std::ios::binary);
    if (f) { text[k].assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); have[k] = !f.bad(); }
    if (had[k] && !have[k]) return lost(std::string(SIDECAR_NAMES[k]) + " was there and is gone");
  }
  if (!(have[0] && have[1]) && access(idx.c_str(), R_OK) != 0) return lost("model.idx is gone");
  if (!have[0]) return true;                  // (no template.pdb: nothing is read late that matters - components.txt is read only with it)
  static bool warned = false;
  auto giveUp = [&](const char* what) {
    if (!warned) fprintf(stderr, "af3: no private copy of the input's template.pdb (%s): it is read from %s later, which must stay\n", what, in.c_str());
    warned = true; return true;
  };
  if (!SIDECAR_DIR.empty() && SIDECAR_PID != getpid()) SIDECAR_DIR.clear();
  if (SIDECAR_DIR.empty()) {
    const char* e = getenv("AF3_SIDECAR_DIR");
    std::string base = e && *e ? e : "";
    if (base.empty()) { const char* tmp = getenv("TMPDIR"); base = tmp && *tmp && strncmp(tmp, "/dev/shm", 8) ? tmp : "/tmp"; }
    std::string tmpl = base + "/cf-af3-in-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
    if (!mkdtemp(buf.data())) return giveUp("no directory under the temporary one");
    SIDECAR_DIR = buf.data(); SIDECAR_PID = getpid();
    std::atexit(sidecarCleanUp);
  }
  for (int k = 0; k < 2; ++k) {
    const std::string to = SIDECAR_DIR + "/" + SIDECAR_NAMES[k];
    unlink(to.c_str());                        // (the input before this one's)
    if (!have[k]) continue;
    std::ofstream f(to, std::ios::binary | std::ios::trunc);
    f.write(text[k].data(), (std::streamsize)text[k].size());
    f.close();
    if (!f) { for (const char* n : SIDECAR_NAMES) unlink((SIDECAR_DIR + "/" + n).c_str()); return giveUp("it could not be written"); }
  }
  dataDir = SIDECAR_DIR;
  return true;
}

// The fold's mmCIF line template (sampler.cuh's CifTemplate), made before its samples: writeCif writes the fold's
// structure with zeros for numbers to an anonymous in-memory file, and that is cut at each atom line's numbers. No
// file system is touched; with no memfd there is no template, and writeCif writes every sample itself.
static CifTemplate foldCifTemplate() {
  CifTemplate t;
#if defined(__linux__) && defined(MFD_CLOEXEC)
  const int fd = memfd_create("cf-af3-cif-template", MFD_CLOEXEC);
  if (fd < 0) return t;
  try {
    const std::string path = "/proc/self/fd/" + std::to_string(fd);
    const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
    const std::vector<float> x(slots * 3, 0.f), b(slots, 0.f);
    const std::vector<size_t> order = writeCif(path, x, b.data(), foldAtoms().atoms, pdbLinks(DATA_DIR + "/template.pdb"));
    t = cifTemplateFrom(path, x, b.data(), order);
  } catch (const std::exception&) {
    t = CifTemplate{};
  }
  close(fd);
#endif
  return t;
}

// Whether the fold's pair stays bf16 PAST the trunk too (af3.cu's TRUNK_PAIR16): on a card short of room, where
// every reader after the trunk takes bf16 rows - the distogram's contacts, the streamed diffusion preparation and the
// confidence head - so the f32 pair is never made. Not for OpenDDE (its expander reads f32). foldFits sizes a
// fold by it.
// keep16: kept bf16 for speed wherever the model allows it, short of room or not (--fast where the tcgen05 pair kernels
// run; widening it there was an arm, removed in 6809482): the trunk's last pair is bf16 values already, so widening it bought only the confidence
// head's f32 kernels (2048 tokens 13.00 -> 12.84 s a fold, pTM / pLDDT the same to 1e-3)
inline bool pairStays16(int n, int C, bool fast, bool keep16) {
  size_t pairs = (size_t)n * n;
  Trunk probe{}; probe.n = n; probe.C = C;
  return fast && DIFF_HALF && CONF_HALF && pair16Eligible(probe) && !M.flag("trunk.dialect.structuralTokens") &&
         hasW("diffusion.encoder.embedTrunkPairCond") && (int)M.meta("confidence.pairChannels") == C &&
         (keep16 || (shortPair(pairs, C) &&
                     shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels"))));
}

// (#875) is a value of the 16-bit pair Inf or NaN? One pass over it, 8 elements a thread and step
__global__ void pairNonfiniteK(const uint4* __restrict__ pair, size_t quads, uint32_t* __restrict__ hit) {
  uint32_t bad = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < quads; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = pair[i];
    bad |= zs::nonfinite2(v.x) | zs::nonfinite2(v.y) | zs::nonfinite2(v.z) | zs::nonfinite2(v.w);
  }
  if (bad & 0x80008000u) atomicExch(hit, 1u);
}
static bool pairNonfinite(const float* pair, size_t elems) {
  if (elems & 7) { fprintf(stderr, "pairNonfinite: %zu elements\n", elems); lfExit(1); }
  uint32_t* hit = scratch<uint32_t>("z.nonfinite", 1); uint32_t v = 0;
  CK(cudaMemsetAsync(hit, 0, 4, STREAM));
  const size_t quads = elems / 8;
  pairNonfiniteK<<<(unsigned)std::min<size_t>(2112, (quads + 255) / 256), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(pair), quads, hit);
  CK(cudaMemcpyAsync(&v, hit, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  return v != 0;
}
// THE TRUNK'S VERDICT READ AFTER THE DIFFUSION'S PREPARATION IS QUEUED, NOT BEFORE IT (--host-gap bit 1). At the trunk's
// end the host waited for the whole trunk (cudaDeviceSynchronize), read the half-accumulator flag (pvTrunkOverflowed) and
// the f16 pair's Inf/NaN look (pairNonfinite), and then did ~3 ms of host work at 200 tokens (scratch given back, the
// contacts, the diffusion's preparation, the sampler's set-up) with the card idle between launches: 3.5 ms of a 6.3 ms
// window idle at 200 tokens. Here the same two looks are copied behind the trunk into pinned memory and read once the
// preparation has been queued, so its host work runs while the card finishes the trunk. A hit runs the trunk again
// exactly as before (the preparation queued meanwhile is thrown away with the run). One GPU, no frames, no structural
// tokens, a pair the card has room for, no --save-*: elsewhere the old order.
namespace trunklook {
inline unsigned* PIN = nullptr;          // [0] the half-accumulator flag, [1] the f16 pair's Inf/NaN hit
inline uint32_t* DEV = nullptr;          // (the hit word pairNonfiniteK writes)
inline cudaEvent_t EV = nullptr;
inline void arm(const float* pair, size_t elems, bool pv, bool nf) {
  if (!PIN) { CK(cudaMallocHost(&PIN, 2 * sizeof(unsigned))); CK(cudaMalloc(&DEV, sizeof(uint32_t))); CK(cudaEventCreateWithFlags(&EV, cudaEventDisableTiming)); }
  PIN[0] = PIN[1] = 0u;
  if (pv) CK(cudaMemcpyAsync(PIN, fl90::pvOvfPtr(), sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
  if (nf) {
    if (elems & 7) { fprintf(stderr, "pairNonfinite: %zu elements\n", elems); lfExit(1); }
    CK(cudaMemsetAsync(DEV, 0, 4, STREAM));
    const size_t quads = elems / 8;
    pairNonfiniteK<<<(unsigned)std::min<size_t>(2112, (quads + 255) / 256), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(pair), quads, DEV);
    CK(cudaMemcpyAsync(PIN + 1, DEV, sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
  }
  CK(cudaEventRecord(EV, STREAM));
}
inline void read(unsigned& pv, unsigned& nf) { CK(cudaEventSynchronize(EV)); pv = PIN[0]; nf = PIN[1]; }
// pvTrunkOverflowed's verdict from the copied flag: its test injector and its clearing of the device flag on a hit
inline bool pvHit(unsigned v) {
  static int force = getenv("AF3_PV_FORCE_TRUNK_OVF") ? atoi(getenv("AF3_PV_FORCE_TRUNK_OVF")) : 0;
  if (force > 0) { --force; v = 1u; }
  if (v) { CK(cudaMemsetAsync(fl90::pvOvfPtr(), 0, sizeof(unsigned), STREAM)); CK(cudaStreamSynchronize(STREAM)); }
  return v != 0u;
}
// releaseScratch() without its device-wide wait where nothing it frees is a page buffer (scratchFree is then cudaFreeAsync
// on STREAM, which every trunk stream has joined) and no page is held (pages::keepCardFree has nothing to give back)
inline void releaseScratchOrdered() {
  if (!pages::BUFS.empty() || !pages::IDLE.empty() || !pages::KEPT.empty()) { releaseScratch(); return; }
  ++SCRATCH_RELEASES; ++MEM_GEN;
  for (auto& [name, slot] : SCRATCH) { if (slot.first) CK(cudaFreeAsync(slot.first, STREAM)); slot = {nullptr, 0}; }
}
}  // namespace trunklook
// several GPUs on a sharded pair, at the trunk's or the sampler's end: every rank's rows onto rank 0 into a whole bf16
// pair, every shared buffer given back (collectively), the other ranks gone; rank 0 folds on alone
static void pairOntoRank0(Trunk& t) {
  const size_t row = (size_t)t.n * t.C * 2;
  releaseScratch();                  // (what the trunk or the sampler held: the whole pair is rank 0's largest tensor)
  float* whole = mg::RANK == 0 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)t.n * t.n * t.C)) : nullptr;
  mg::fence();
  if (mg::RANK == 0)
    for (int r = 0; r < mg::WORLD; ++r) {
      int lo, hi; sh::rowsOf(t.n, r, lo, hi); const int rn = sh::storedRows(t.n, r);
      if (rn) CK(cudaMemcpyAsync((char*)whole + (size_t)lo * row, t.zS->peer[r], (size_t)rn * row, cudaMemcpyDefault, STREAM));
    }
  mg::fence();
  mg::release({ "" }, mg::FINAL);   // (every shared buffer: rank 0's pair is whole and its own now, the others leave)
  if (mg::RANK != 0) mg::leave();
  mg::finish();
  mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
  t.pair = whole; t.shardLo = -1; t.shardRows = 0; t.zS = t.zTS = nullptr; t.msa = nullptr; t.inPlaceRecycle = true;
  sh::DLO = -1; sh::DROWS = 0;
}

// OpenDDE folds past its trunk on its structural tokens, ~2 a residue, and that is the fold's peak, so it is asked
// too, before the trunk runs (twice: before the atom encoder, where a probe far past the card must be refused rather
// than run out, and before the trunk, with what the encoder left free). The trunk's own pair is not counted: short of
// room it waits in host memory from the expander to the confidence head (structural.cuh), read by nothing between.
// What the structural stage needs beyond what is in use here - its pair, the refiner triangle's b, the diffusion's
// conditioning at the least the levers allow - measured as the smallest --memory a fold completes in, with this check
// off, OpenDDE-v2 (512 channels) on CASP17, 2026-12-08. With the structural pair in f32 (the --exact path): 9yw4 (836
// residues, 1,620 structural tokens) 17-18 GB, 11ag (1,036, 2,072) 23-24 - ~7.0 bytes a channel a structural pair over
// an 8.1 GB base, 7.5 here. With it in bf16 (the fast path, structural.cuh): 9yw4 15-16, 11ag 18-19, 9oef (1,446,
// 2,776) 28-29, which runs out in the refiner's triangle - ~5.2 bytes, 5.5 here. It was 10.7 with the trunk's pairs on
// top while the confidence head ran on the structural tokens (an f32 copy of their pair, 1,728 residues out of a 40 GB
// A100 in dc.pair, 2026-12-01): that refused OpenDDE-v2's CASP17 9yrq and 9yrb (2,234 and 2,224 residues) on a 96 GB
// card, which fit
static bool openddeFits(int tokens, bool fast) {
  if (M.flag("trunk.dialect.structuralTokens") && M.has("sbatch.tokens")) {
    const int ns = (int)M.meta("sbatch.tokens");
    const double C = M.meta("trunk.embedder.pairChannels");
    size_t f, t; deviceMemInfo(&f, &t);
    for (auto& [name, slot] : SCRATCH) f += slot.second;
    const double pairs = (fast ? 5.5 : 7.5) * C * (double)ns * ns, spare = (double)spareKept(t, 20);
    if (pairs + spare > (double)f) {
      const int most = (double)f > spare ? (int)(tokens * std::sqrt(((double)f - spare) / pairs)) : 0;
      fprintf(stderr, "%d tokens do not fit this card: OpenDDE folds them on %d structural tokens, which needs ~%.1f GB "
              "and %.1f GB is free - it folds up to ~%d tokens\n", tokens, ns, (pairs + spare) / 1e9, f / 1e9, most);
      return false;
    }
  }
  return true;
}

// --msa-draw=slot|pass: which alignment rows a trunk pass reads (trunk.cuh MSA_DRAW) - the slot draw, every fold's
// default, or AlphaFold 3's own draw, which leaves a chain with few homologs beside deep ones out of most passes
static bool msaDrawFlag(const std::string& v) {
  if (v != "slot" && v != "pass") { fprintf(stderr, "--msa-draw=%s: slot (the default) or pass (AlphaFold 3's own)\n", v.c_str()); return false; }
  MSA_DRAW = v;
  return true;
}

// --defaults: cpp/featurise/run_defaults.h - each model's own package's recycles, samples and steps where unset
static bool applyRunDefaults(const std::string& family, bool setR, bool setS, bool setSteps, int& recycles, int& samples, int& steps) {
  lf::RunDefaults d;
  const std::string name = family.empty() ? "" : lf::weights::dialectNamed(family).t->name;
  if (!lf::nativeRunSettings(name, d)) {
    fprintf(stderr, "--defaults: no run settings recorded for %s (%s) - set --recycles, --samples and --steps\n",
            name.empty() ? "a fold with no --family" : name.c_str(), lf::nativeRunFamilies());
    return false;
  }
  if (!setR) recycles = d.recycles;
  if (!setS) samples = d.samples;
  if (!setSteps) steps = d.steps;
  return true;
}

static int parseApproxFlag(const char* s, int& lv) {
  if (!strcmp(s, "--approx")) { lv = 1; return 1; }
  if (!strncmp(s, "--approx=", 9)) {
    const char* v = s + 9;
    if ((v[0] == '0' || v[0] == '1' || v[0] == '2' || v[0] == '3') && v[1] == '\0') { lv = v[0] - '0'; return 1; }
    fprintf(stderr, "Error: invalid %s (expected --approx, --approx=0, --approx=1, --approx=2, or --approx=3)\n", s);
    return -1;
  }
  return 0;
}

static int parseTomaFlag(const char* s) {
  if (!strcmp(s, "--toma")) return 1;
  if (!strncmp(s, "--toma=", 7)) {
    fprintf(stderr, "Error: invalid %s (--toma takes no value)\n", s);
    return -1;
  }
  return 0;
}

// (--spatt: allow approximate sparse attention on eligible inputs; dense where it is omitted. Needs --approx=2 or 3, like --toma.)
static int parseSpattFlag(const char* s) {
  if (!strcmp(s, "--spatt")) return 1;
  if (!strncmp(s, "--spatt=", 8)) {
    fprintf(stderr, "Error: invalid %s (--spatt takes no value)\n", s);
    return -1;
  }
  return 0;
}
// (the run log's mode tag: the level and the two explicit permissions in force for this fold)
static std::string approxModeTag() {
  if (!lfmath::allowApprox()) return "";
  if (lfmath::approxLevel() < 2) return " (--approx)";
  std::string s = lfmath::approxLevel() >= 3 ? " (--approx=3" : " (--approx=2";
  if (lfmath::spattRequested() && lfmath::allowApprox2()) s += " --spatt";
  if (lfmath::allowToma()) s += " --toma";
  return s + ")";
}

static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: af3 <data-dir> --bundle=<dir> --family=<model> [--no-fp8] [--approx[=0|1|2|3]] [--spatt] [--toma] [--out=fold.pdb]\n"); return 1; }
  // the big-input paths when 18x the f32 pair does not fit the room (common.cuh, shortPair) - 8x for a fold that qualifies,
  // chosen again for every input (runInput: SHORT_PAIR_FAST_TIMES)
  SHORT_PAIR_TIMES = 18;
  matrixjson::WORKER_NICE = (HOST_GAP & 2) ? 10 : 0;   // (--host-gap below may change it, before any worker starts)
  const int launchWorld = mg::WORLD;   // (the GPUs this process was launched on: a sharded fold drops to 1 at its end)
  bool processWarm = false;            // (a fold has run to its end in this process: until then each input is its cold fold -
                                       // SHORT_PAIR_COLD_KEEP; a refused input or an early exit does not count)
  // a fixed amount kept spare beside a whole form, not a fraction of the card (common.cuh, MEM_RESERVE)
  MEM_RESERVE = (size_t)1 << 30;
  // the trunk's modules' large scratch shared between them (common.cuh, SHARED SCRATCH): every family below proved by a
  // scribbled fold bit-identical to the unshared one - one GPU and sharded, the big-input paths, boltz2, MSA, template
  SHARED_FAMILIES = { "tri.", "grid.", "tr.", "msaatt.", "opm.", "st.", "emb.", "p16.", "tmpl." };
  // (chai-1's MSA transition runs inside its weighted averaging, which holds msaatt.ln across it: trunk.cuh msaAttention;
  // and msaBlock takes msaatt.ln and opm.ln in ONE LayerNorm before the outer product mean, so msaatt.ln is held across
  // the whole OPM - sharing a slot with opm.*, as it did past 32 MB (AF3, 5CAJ with 1,024 rows), the OPM wrote over the
  // attention's input and the fold's pLDDT fell 95.25 -> 84.69 with its coordinates nearly unmoved)
  SHARED_NESTED = { { "tmpl.", "tri." }, { "tmpl.", "grid." }, { "tmpl.", "tr." }, { "tmpl.", "p16." }, { "emb.", "p16." },
                    { "msaatt.", "tr." }, { "msaatt.", "opm." }, { "st.", "tr." } };
  // the MSA rows a trunk pass reads at most: AlphaFold 3's num_msa, which every model of its lineage keeps (Boltz-2
  // subsamples to 1024 too); the featuriser's --max-msa sets fewer, and more is refused (runInput)
  int msaCap = 1024;            // (a family's own where its dialect says: msaDepth, set once the input is read)
  bool fast = false, profile = false; int steps = 200, recycles = 3, samples = 1; double recycleTolerance = 0;   // 3 recycles: the page's default
  DiffusionOptions diffusion;     // --schedule=geometric, --update=exponential, --no-churn (sampler.cuh)
  // --af3-defaults: AlphaFold 3's own run_alphafold.py settings - 10 recycles (11 trunk passes) and
  // 5 diffusion samples - where the command does not set them; the plain defaults are the page's
  bool af3Defaults = false, modelDefaults = false, saveEmbeddings = false, saveDistogram = false;
  uint64_t seed = 42; std::string out = "fold.pdb", bundleDir, family, seedsArg, framesDir, esmBundle;
  bool waitInput = false;   // start up (CUDA, the weights on the device) while the input is still being exported
  bool waitForever = false; // ...for as long as it takes: --wait-input=0, which the standalone mode passes - its featuriser
                            // is a thread of this process that always ends in model.idx or model.failed, and an MMseqs2
                            // queue can outlast any timeout
  double memoryGB = 0;
  std::string serveDir;     // --serve=DIR: stay up, the weights resident, folding each job dropped in DIR
  // the fast path is the default; --exact is the float32 path the oracles hold to 1e-6 (--fast is still accepted);
  // --approx[=0|1|2] enables additional software math approximations (independent of 8/16-bit, mutually exclusive with --exact when > 0)
  int approxLv = 0;
  bool tomaOn = false, spattOn = false;
  { bool ex = false, fa = false, apPos = false;
    for (int i = 2; i < argc; ++i) {
      ex |= !strcmp(argv[i], "--exact");
      fa |= !strcmp(argv[i], "--fast");
      int lv = 0;
      const int pr = parseApproxFlag(argv[i], lv);
      if (pr < 0) return 1;
      if (pr > 0) { approxLv = lv; apPos |= (lv > 0); }
      const int tr = parseTomaFlag(argv[i]);
      if (tr < 0) return 1;
      if (tr > 0) tomaOn = true;
      const int sr = parseSpattFlag(argv[i]);
      if (sr < 0) return 1;
      if (sr > 0) spattOn = true;
    }
    if (ex && fa) { fprintf(stderr, "Error: --fast and --exact are the two precisions: give one\n"); return 1; }
    if (ex && apPos) { fprintf(stderr, "Error: --exact and --approx cannot be combined (give one)\n"); return 1; }
    if (ex && tomaOn) { fprintf(stderr, "Error: --exact and --toma cannot be combined\n"); return 1; }
    if (tomaOn && approxLv < 2) { fprintf(stderr, "Error: --toma requires --approx=2 or --approx=3 (no silent promotion)\n"); return 1; }
    if (ex && spattOn) { fprintf(stderr, "Error: --exact and --spatt cannot be combined\n"); return 1; }
    if (spattOn && approxLv < 2) { fprintf(stderr, "Error: --spatt requires --approx=2 or --approx=3 (no silent promotion)\n"); return 1; }
    if (!ex) fast = DIFF_HALF = ATOM_HALF = CONF_HALF = F32_TF32 = true; }
  lfmath::setApproxLevel(approxLv);
  lfmath::setToma(tomaOn);
  lfmath::setSpatt(spattOn);
  for (int i = 2; i < argc; ++i) {
    int approxTmp = 0;
    if (!strcmp(argv[i], "--fast") || !strcmp(argv[i], "--exact") || parseApproxFlag(argv[i], approxTmp) > 0 || parseTomaFlag(argv[i]) > 0 ||
        parseSpattFlag(argv[i]) > 0) {}   // (above)
    else if (!strcmp(argv[i], "--stages")) STAGES = true;
    else if (!strncmp(argv[i], "--d320=", 7)) dgemm90::D320 = atoi(argv[i] + 7);   // 320x128 out/down tile at 16a2 M 6337..7040; default 1; 0 = the 192x256 tile
    else if (!strncmp(argv[i], "--n96-prew=", 11)) {
      const char* v = argv[i] + 11;
      if (!strcmp(v, "4")) dgemm90::N96_PREW = 4;
      else if (!strcmp(v, "8")) dgemm90::N96_PREW = 8;
      else { fprintf(stderr, "unsupported --n96-prew=%s (expected 4 or 8)\n", v); return 1; }
    }
    else if (!strcmp(argv[i], "--fold")) {}    // (accepted: every fold folds - the worker, the gates and the standalone pass it)
    else if (!strcmp(argv[i], "--profile")) profile = true;
    else if (!strncmp(argv[i], "--ctr-pp=", 9)) ctrpp::ON = atoi(argv[i] + 9);   // 0 = tc16::contractRK at 193..208 rows
    else if (!strncmp(argv[i], "--ctr400=", 9)) ctr4s::ON = atoi(argv[i] + 9);   // 0 = cuBLASLt at 400 rows
    else if (!strncmp(argv[i], "--host-gap=", 11)) { HOST_GAP = atoi(argv[i] + 11); matrixjson::WORKER_NICE = (HOST_GAP & 2) ? 10 : 0; }   // host idle between launches (diffusion.cuh, HOST_GAP); 0 = the order before
    else if (!strcmp(argv[i], "--chai-second-order")) CHAI_SECOND_ORDER = true;     // chai-lab's two calls a step
    else if (!strncmp(argv[i], "--steps=", 8)) steps = atoi(argv[i] + 8);
    else if (!strncmp(argv[i], "--recycles=", 11)) recycles = atoi(argv[i] + 11);
    else if (!strncmp(argv[i], "--memory=", 9)) memoryGB = atof(argv[i] + 9);   // GB this process may hold (common.cuh, memBudget)
    else if (!strncmp(argv[i], "--recycle-tolerance=", 20)) recycleTolerance = atof(argv[i] + 20);   // angstroms; 0 off
    else if (!strncmp(argv[i], "--samples=", 10)) samples = atoi(argv[i] + 10);
    else if (!strcmp(argv[i], "--af3-defaults")) af3Defaults = true;
    else if (!strcmp(argv[i], "--defaults")) modelDefaults = true;   // the model's own package's (nativeRunSettings)
    else if (!strncmp(argv[i], "--msa-draw=", 11)) { if (!msaDrawFlag(argv[i] + 11)) return 1; }   // slot (default) | pass
    else if (int r = diffusionFlag(argv[i], diffusion)) { if (r < 0) return 1; }                 // --schedule=, --update=, --no-churn (sampler.cuh)
    else if (!strncmp(argv[i], "--sigma-max=", 12)) SAMPLER_SIGMA_MAX = atof(argv[i] + 12);   // where diffusion starts
    else if (!strncmp(argv[i], "--frames=", 9)) framesDir = argv[i] + 9;   // each step's prediction, streamed (FrameStreamer)
    else if (!strcmp(argv[i], "--save-embeddings")) saveEmbeddings = true;
    else if (!strcmp(argv[i], "--save-distogram")) saveDistogram = true;
    else if (!strncmp(argv[i], "--seed=", 7)) seed = strtoull(argv[i] + 7, nullptr, 10);
    else if (!strncmp(argv[i], "--seeds=", 8)) seedsArg = argv[i] + 8;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--bundle=", 9)) bundleDir = argv[i] + 9;       // a published bundle, read as it is,
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;          // whose bundle it is: its weight walk and dialect
    else if (!strncmp(argv[i], "--esm-bundle=", 13)) esmBundle = argv[i] + 13; // chai-1's ESM2 3B (af3-any-model's lm/esm2.bin.zst)
    else if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;
    else if (!strcmp(argv[i], "--wait-input=0")) { waitInput = true; waitForever = true; }   // (standalone: its own featuriser)
    else if (!strncmp(argv[i], "--serve=", 8)) serveDir = argv[i] + 8;
    else if (!strcmp(argv[i], "--detach-output")) {}                              // (read below)
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }     // (as af2 and ef2 refuse one)
  }
  if (!framesDir.empty() && !framesDirReady(framesDir)) return 1;
  if (memoryGB > 0) memBudget((size_t)(memoryGB * 1e9));     // (before the weights: they count)
  auto t0 = std::chrono::steady_clock::now();
  // a batch: `af3 dir1,dir2,... --out=a.pdb,b.pdb` folds each input in this one process, the weights
  // loaded once and every kernel, weight copy and cuBLAS plan warm after the first
  auto splitList = [](const std::string& text) {
    std::vector<std::string> parts; std::string part; std::istringstream in(text);
    while (std::getline(in, part, ',')) if (!part.empty()) parts.push_back(part);
    return parts;
  };
  std::vector<std::string> inputs = splitList(argv[1]), outs = splitList(out);
  if (inputs.size() > 1 && outs.size() != inputs.size()) {
    fprintf(stderr, "%zu inputs and %zu --out paths: a batch names one output per input\n", inputs.size(), outs.size()); return 1;
  }
  if (!bundleDir.empty() != !family.empty()) { fprintf(stderr, "--bundle and --family go together\n"); return 1; }
  // 🔴 A BUNDLE THAT NAMES ITS MODEL DECIDES ITS DIALECT, as the page's af3Dialect does: several families' bundles
  // walk cleanly under another's conventions (af3, openbind0 and intellifold2 each walk the other two), and a fold
  // through the wrong one returns a structure, not an error. af3-any-model's blobs carry no manifest: --family is
  // all there is for them, and the binaries and the worker pass the family the blob belongs to.
  if (!bundleDir.empty()) {
    std::ifstream mf(bundleDir + "/manifest.json");
    if (mf) {
      std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
      Json manifest = Json::parse(text);
      const Json* model = manifest.get("model");
      const Json* name = model ? model->get("name") : nullptr;
      try {
        if (!name || name->t != Json::STR) throw std::runtime_error(bundleDir + "/manifest.json does not name its model, so its dialect cannot be derived");
        std::string bundleIs = lf::weights::dialectNamed(name->str).t->name, asked = lf::weights::dialectNamed(family).t->name;
        if (bundleIs != asked) throw std::runtime_error(bundleDir + " is a " + bundleIs + " bundle, and --family names " + asked);
      } catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    }
  }
  if (!bundleDir.empty())                           // the weights read as published, through the family's weight walk
    M.loadBundle(bundleDir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
      lf::weights::Shapes S; S.shape = shapes;
      return lf::weights::af3WeightLines(family, S);
    });
  // (its matrices stay resident as int8 codes and expand a layer at a time: plm/esm2.cuh)
  const int esmSeg = (int)M.segs.size();
  if (!esmBundle.empty()) M.loadBundle(esmBundle, "e", nullptr, "", "esm2/blocks/");   // (af3-any-model's lm/esm2.bin.zst)
  const bool haveWeights = !bundleDir.empty();
  bool seedGiven = false;
  for (int i = 2; i < argc; ++i) if (!strncmp(argv[i], "--seed=", 7)) seedGiven = true;
  // (...and on Hopper, whose pair kernels - flash90, gin90, gout90, tin90, tout90, trans90, lnh90 - take a bf16 pair alone)
  const bool keep16 = fast && (ptc::ready() || hopperKernels());   // (pairStays16)
  if (af3Defaults && modelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
  if (af3Defaults || modelDefaults) {
    bool setR = false, setS = false, setSteps = false;
    for (int i = 2; i < argc; ++i) {
      setR |= !strncmp(argv[i], "--recycles=", 11);
      setS |= !strncmp(argv[i], "--samples=", 10);
      setSteps |= !strncmp(argv[i], "--steps=", 8);
    }
    if (modelDefaults) { if (!applyRunDefaults(family, setR, setS, setSteps, recycles, samples, steps)) return 1; }
    else { if (!setR) recycles = 10; if (!setS) samples = 5; }
  }
  const uint64_t seedArg = seed;
  // 🔴 THE SEED A FOLD RUNS WITH, which a served job sets: runInput read `seedArg` - the server's own start-up
  // seed - so every job's --seed was parsed and then ignored, and two folds of one input at two seeds were one
  // fold (2026-10-30: a benchmark's internal check and its "independent" evaluation came out byte-identical)
  uint64_t seedNow = seedArg;
  const std::string seedsArg0 = seedsArg;
  std::vector<uint64_t> seedList;
  if (profile) prof::init();
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  { void* ws; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(H, ws, 64 << 20)); }   // graph capture needs it
  // cuBLAS's first GEMM costs ~70 ms (its library loads lazily) and each new kernel family a few
  // more: a thread pays that with a few small GEMMs of the kinds a fold runs, while this one puts
  // the weights on the device
  std::thread cublasWarm([] {
    if (mg::WORLD > 1) CK(cudaSetDevice(mg::RANK));     // (a new thread starts on GPU 0: every rank left a context there)
    cublasHandle_t h; cudaStream_t s;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return;
    cublasSetStream(h, s);
    void* buf; if (cudaMalloc(&buf, (size_t)3 << 20) != cudaSuccess) return;
    char* b = (char*)buf; const float one = 1.f, zero = 0.f;
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 128, &one, b, CUDA_R_16F, 512, b + (1 << 20), CUDA_R_16F, 128, &zero,
                 b + (2 << 20), CUDA_R_16F, 512, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 576, 128, &one, b, CUDA_R_16F, 256, b + (1 << 20), CUDA_R_16F, 128, &zero,
                 b + (2 << 20), CUDA_R_32F, 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, 1, 128, &one, b, CUDA_R_16F, 128, b + (1 << 20), CUDA_R_16F, 128, &zero,
                 b + (2 << 20), CUDA_R_32F, 128, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 256, 128, &one, b, CUDA_R_32F, 512, b + (1 << 20), CUDA_R_32F, 128, &zero,
                 b + (2 << 20), CUDA_R_32F, 512, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (ccMajor() >= 8)      // (bf16: the fused triangle's contraction, Ampere on - a T4 runs the unfused path)
      cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 96, 96, 96, &one, b, CUDA_R_16BF, 96, 9216, b + (1 << 20),
                                 CUDA_R_16BF, 96, 9216, &zero, b + (2 << 20), CUDA_R_16BF, 96, 9216, 8, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaStreamSynchronize(s);
    cudaFree(buf); cublasDestroy(h); cudaStreamDestroy(s);
  });
  struct JoinAtExit { std::thread& t; ~JoinAtExit() { if (t.joinable()) t.join(); } } joinWarm{cublasWarm};
  Trunk t{};
  if (haveWeights) { M.upload(0); if (fast) warmSegmentHalf(0); }      // now, beside the cuBLAS warm-up (both are needed before any fold)
  if (!esmBundle.empty()) M.upload(esmSeg);
  if (cublasWarm.joinable()) cublasWarm.join();
  auto runInput = [&](size_t which) -> int {
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = inputs[which] + "/model.idx";
    std::string failed = inputs[which] + "/model.failed";     // the wrapper's word that the export died
    // (#719: under --wait-input=0 - the standalone mode's own featuriser, which makes its directory once and never removes it - a
    // directory that was there and has been gone for a minute is not coming back: /dev/shm emptied at a logout, see keepSidecars,
    // and the wait would have no end. A directory not made yet is waited for as before; so is everything under plain --wait-input,
    // whose exporter may remove and remake a reused directory and has the ten minutes below)
    int dirSeen = 0, dirGone = 0;
    for (int k = 0; access(idx.c_str(), R_OK) != 0; ++k) {
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af3: the input's export failed\n"); return 1; }
      // (the featuriser of this process has ended and neither file is here: it was removed, and no wait brings it back. The
      // case the minute below misses is a directory that went before it was first looked for - a --batch's second input, gone
      // while the first one folded. FEATURISED is set after the last rename, so the two are looked for once more behind it.
      // Rank 0 only: another rank's flag is set from the start, its input is written by rank 0's process - ChatGPT's review)
      if (waitForever && mg::RANK == 0 && lf::standalone::FEATURISED.load() && access(idx.c_str(), R_OK) != 0 && access(failed.c_str(), F_OK) != 0) {
        fprintf(stderr, "af3: the input %s was removed before it was folded (under /dev/shm: systemd-logind's RemoveIPC at the end "
                        "of a login session? `loginctl enable-linger` keeps it)\n", inputs[which].c_str());
        return 1;
      }
      if (!waitForever) {}
      else if (access(inputs[which].c_str(), F_OK) == 0) { dirSeen = 1; dirGone = 0; }
      else if (dirSeen && ++dirGone > 60000) {
        fprintf(stderr, "af3: the input directory %s was removed before its export finished (under /dev/shm: systemd-logind's "
                        "RemoveIPC at the end of a login session?)\n", inputs[which].c_str());
        return 1;
      }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
      usleep(1000);
    }
  }
  // (#719: DATA_DIR = a private copy of the two late-read text files; which of them the input has is noted before the tensors are read)
  const bool hadSide[2] = {access((inputs[which] + "/" + SIDECAR_NAMES[0]).c_str(), R_OK) == 0,
                           access((inputs[which] + "/" + SIDECAR_NAMES[1]).c_str(), R_OK) == 0};
  M.load(inputs[which]);
  if (!keepSidecars(inputs[which], DATA_DIR, hadSide)) return 1;
  SHORT_PAIR_OWN = 0;     // (the room the ordinary paths are judged by: this input's own, measured at its first ask)
  SHORT_PAIR_TIMES = 18;  // (every input starts at the general rule; a qualifying one is moved below, before its first ask)
  SHORT_PAIR_COLD_KEEP = 0;
  const bool coldFold = !processWarm;
  // OpenDDE reads 1,280 rows a pass (its msa_depth, config/data.py), not AF3's 1,024 - its dialect's msaDepth
  msaCap = M.has("trunk.dialect.msaDepth") ? (int)M.meta("trunk.dialect.msaDepth") : 1024;
  // (the featuriser's --max-msa is the rows a pass reads, batch.numMsa: past msaCap it was capped there in silence)
  if (M.has("batch.numMsa") && M.meta("batch.numMsa") > msaCap) {
    fprintf(stderr, "--max-msa=%.0f: a trunk pass reads at most %d MSA rows (AlphaFold 3's num_msa, which every model of its "
                    "lineage keeps) - a deeper alignment is drawn from, %d rows a pass\n", M.meta("batch.numMsa"), msaCap, msaCap);
    return 1;
  }
  if (inputs.size() > 1) out = outs[which];
  { const float* sm = M.f("batch.seqMask"); size_t k = M.len("batch.seqMask"); MASK_ALL_ONES = true;
    for (size_t i = 0; i < k; ++i) if (!(sm[i] > 0)) MASK_ALL_ONES = false; }
  seed = !seedGiven && M.has("job.seed") ? (uint64_t)M.meta("job.seed") : seedNow;   // the job's own modelSeeds[0]
  // --seeds=a,b,c, else the job's modelSeeds, else the one seed: AlphaFold 3 runs every seed, each
  // with its samples, and ranks them all (each seed its own trunk where its MSA rows are drawn - an alignment deeper
  // than a pass reads: seedGroups below - else one trunk serves every seed and a seed costs a diffusion and a confidence)
  seedList.clear();
  if (!seedsArg.empty()) {
    for (size_t p = 0; p < seedsArg.size();) {
      size_t q = seedsArg.find(',', p); if (q == std::string::npos) q = seedsArg.size();
      seedList.push_back(strtoull(seedsArg.substr(p, q - p).c_str(), nullptr, 10)); p = q + 1;
    }
  } else if (!seedGiven && M.has("job.seeds.count")) {
    for (int k = 0; k < (int)M.meta("job.seeds.count"); ++k) seedList.push_back((uint64_t)M.meta("job.seeds." + std::to_string(k)));
  } else {
    seedList.push_back(seed);
  }
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));     // (chai-1's adaptive LayerNorm form, for every atom and token stack)
  printf("loaded %zu entries in %.1f s; %d tokens%s\n", M.index.size(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
         (int)M.meta("batch.tokens"),
         approxModeTag().c_str());

  // One denoiser call on AF3's own inputs, against AF3's own output.
  for (const char* which : {"denoise", "realdenoise"}) {
    std::string O = std::string("oracle.") + which + ".";
    if (!M.has(O + "output")) continue;
    int n = (int)M.meta("batch.tokens");
    for (const char* g : {"token_atoms_to_queries", "queries_to_keys", "queries_to_token_atoms", "tokens_to_queries", "tokens_to_keys"}) {
      std::string o = O + "inputs." + g + ":gather_idxs";
      std::string mine = std::string(g) == "token_atoms_to_queries" ? "batch.tokenAtomsToQueries.indices"
        : std::string(g) == "queries_to_keys" ? "batch.queriesToKeys.indices"
        : std::string(g) == "queries_to_token_atoms" ? "batch.queriesToTokenAtoms.indices"
        : std::string(g) == "tokens_to_queries" ? "batch.tokensToQueries.indices" : "batch.tokensToKeys.indices";
      size_t len = M.len(mine), diff = 0;
      if (M.len(o) != len) { printf("  gather %s: length %zu vs %zu\n", g, M.len(o), len); continue; }
      for (size_t i = 0; i < len; ++i) diff += (int)M.f(o)[i] != M.i(mine)[i];
      printf("  gather %-24s %zu of %zu differ from the batch\n", g, diff, len);
    }
    float* single = upload(M.f(O + "inputs.single"), M.len(O + "inputs.single"));
    float* pair = upload(M.f(O + "inputs.pair"), M.len(O + "inputs.pair"));
    float* sIn = upload(M.f(O + "inputs.sInputs"), M.len(O + "inputs.sInputs"));
    float* pos = upload(M.f(O + "inputs.posNoisy"), M.len(O + "inputs.posNoisy"));
    float* seqm = upload(M.f(O + "inputs.seq_mask"), n);
    float noise = (float)M.meta(O + "noise");
    auto s0 = std::chrono::steady_clock::now();
    float* out = denoise(single, pair, sIn, seqm, pos, noise);
    CK(cudaDeviceSynchronize());
    printf("denoise (sigma %.3f) %.1f ms\n", noise, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    check(which, out, M.len(O + "output"), O + "output");
    DCACHE.ready = false;
  }

  // The confidence head on AF3's own inputs, against AF3's own outputs.
  if (M.has("oracle.confidence.stages.out.full_pae") && M.flag("trunk.dialect.structuralTokens")) {
    // OpenDDE's own head, on the dump's own (synthesised) inputs - token-agnostic, no extra bias
    const std::string I = "oracle.confidence.stages.in.";
    int n = (int)M.meta("oracle.confidence.tokens"), dense = (int)M.meta("oracle.confidence.slots");
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    std::vector<float> hc(M.f(I + "coordinates"), M.f(I + "coordinates") + M.len(I + "coordinates"));
    float* coords = upload(hc.data(), hc.size());
    std::vector<float> seq(M.f(I + "seqMask"), M.f(I + "seqMask") + n), pm((size_t)n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pm[(size_t)i * n + j] = seq[i] * seq[j];
    float* seqm = upload(seq.data(), n); float* pairm = upload(pm.data(), pm.size());
    DdeConfidence c = ddeConfidence(pair, single, tf, coords, seqm, pairm, nullptr, n, dense, n);
    auto cmp = [&](const char* label, const std::vector<float>& mine, const std::string& o) {
      if (!M.has(o) || M.len(o) != mine.size()) { printf("  %-24s (no oracle)\n", label); return; }
      printf("  %-24s relRMS %.3e\n", label, relRms(mine.data(), M.f(o), mine.size()));
    };
    cmp("confidence pLDDT", c.plddt, "oracle.confidence.stages.out.predicted_lddt");
    cmp("confidence PAE", c.pae, "oracle.confidence.stages.out.full_pae");
    cmp("confidence PDE", c.pde, "oracle.confidence.stages.out.full_pde");
  } else if (M.has("oracle.confidence.stages.out.full_pae")) {
    int n = (int)M.meta("batch.tokens");
    const std::string I = "oracle.confidence.stages.in.";
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    float* beta = upload(M.f(I + "pseudoBeta"), M.len(I + "pseudoBeta"));
    std::vector<float> seq(M.f(I + "seqMask"), M.f(I + "seqMask") + n), pm((size_t)n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pm[(size_t)i * n + j] = seq[i] * seq[j];
    float* seqm = upload(seq.data(), n); float* pairm = upload(pm.data(), pm.size());
    ConfidenceOut c = confidenceHead(pair, single, tf, beta, seqm, pairm, n);
    auto cmp = [&](const char* label, const std::vector<float>& mine, const std::string& o) {
      if (!M.has(o) || M.len(o) != mine.size()) { printf("  %-24s (no oracle)\n", label); return; }
      printf("  %-24s relRMS %.3e\n", label, relRms(mine.data(), M.f(o), mine.size()));
    };
    // 🔴 pLDDT ON THIS DUMP'S RANDOM INPUTS IS ILL-CONDITIONED: a 1e-6 relative change to the
    // input single moves it by 7.2e-3 relRMS, so ~1e-2 is all this comparison can resolve.
    // PAE and PDE are well-conditioned and are the check; a fold's mean pLDDT is the other.
    cmp("confidence pLDDT", c.plddt, "oracle.confidence.stages.out.predicted_lddt");
    {
      std::vector<float> masked = c.plddt, theirs(M.f("oracle.confidence.stages.out.predicted_lddt"),
        M.f("oracle.confidence.stages.out.predicted_lddt") + c.plddt.size());
      const float* am = M.f("batch.predDenseAtomMask");
      for (size_t i = 0; i < masked.size(); ++i) if (!am[i]) masked[i] = theirs[i] = 0;
      printf("  %-24s relRMS %.3e\n", "  over real atoms", relRms(masked.data(), theirs.data(), masked.size()));
    }
    cmp("confidence PAE", c.pae, "oracle.confidence.stages.out.full_pae");
    cmp("confidence PDE", c.pde, "oracle.confidence.stages.out.full_pde");
  }

  // OpenDDE's expander and refiner on the structural oracle's own residue-level inputs
  if (M.has("oracle.structural.stages.in.single") && M.flag("trunk.dialect.structuralTokens")) {
    const std::string I = "oracle.structural.stages.in.";
    int nRes = (int)M.meta(I + "single.shape0");
    float* single = upload(M.f(I + "single"), M.len(I + "single"));
    float* pair = upload(M.f(I + "pair"), M.len(I + "pair"));
    float* tf = upload(M.f(I + "targetFeat"), M.len(I + "targetFeat"));
    printf("structural stage on the oracle's inputs:\n");
    Structural s = expandStructural(single, pair, tf, nRes, false);
    for (float* p : {s.single, s.pair, s.targetFeat, s.bias, s.seqMask, s.pairMask, single, pair, tf}) CK(cudaFree(p));
  }

  // target_feat from the batch: per-atom conditioning and the atom cross-attention encoder.
  int tokens = (int)M.meta("batch.tokens");
  FOLD_CACHE_BYTES = familyCacheBytes();      // (before anything asks the room: trunk.cuh)
  {   // (the short-of-room rule's multiple for this input, before its first shortPair: common.cuh SHORT_PAIR_FAST_TIMES)
    const int pc = M.has("trunk.embedder.pairChannels") ? (int)M.meta("trunk.embedder.pairChannels") : 0;
    // (keep16 first: pairStays16 then never asks shortPair, so the room is not measured before its time)
    // (not with --save-embeddings, this input's own included: its pair is widened to f32 after the trunk, which the 8x
    // was not measured with)
    const bool qualifies = launchWorld == 1 && fast && keep16 && !saveEmbeddings && pc == 128 && af3OwnDialect() &&
                           pairStays16(tokens, pc, fast, keep16);
    size_t atoms = 0;     // (the fold's real atoms: the atom side's state is not a lever, and nucleic acids hold ~2.7x a token)
    if (qualifies && M.has("batch.predDenseAtomMask")) {
      const float* am = M.f("batch.predDenseAtomMask");
      for (size_t i = 0, e = M.len("batch.predDenseAtomMask"); i < e; ++i) atoms += am[i] != 0.f;
    }
    SHORT_PAIR_TIMES = shortPairTimesFor(qualifies, tokens, atoms);
    const char* forced = getenv("AF3_SHORT_PAIR_TIMES");     // (a forced multiple is taken as it is: no cold keep)
    if (qualifies && coldFold && !(forced && atof(forced) > 0)) SHORT_PAIR_COLD_KEEP = (size_t)1 << 30;
  }
  // (on one GPU the fit check comes first, before the atom encoder and a language model's tower: asked after them, an
  // input far past the card ran out in them instead of being refused - OpenDDE and chai-1 at 20,000 tokens on an A100)
  // (OpenDDE's own first: its structural tokens, ~2 a residue, are its peak, and asked second a probe past the card
  // was told the residues' limit, 3,562 on a 40 GB A100, where 3,392 is then refused by this one at ~1,829)
  if (mg::WORLD == 1 && !openddeFits(tokens, fast)) return 1;
  if (mg::WORLD == 1 && !foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"),
                                  pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16))) return 1;
  if (mg::WORLD == 1 && !deepMsaFits(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast)) return 1;
  bool tf32 = F32_TF32; F32_TF32 = false;          // target_feat once, in full f32: it feeds everything
  float* tfDev = buildTargetFeat();
  int tfWidth = (int)M.meta("trunk.embedder.targetFeatWidth");
  F32_TF32 = tf32;
  check("target_feat", tfDev, (size_t)tokens * tfWidth, "oracle.trunk.stages.target_feat");
  if (mg::WORLD > 1) {    // (one room for every rank's short-of-room choices: common.cuh)
    SHORT_PAIR_ROOM = std::max<size_t>(1, mg::minOverRanks(shortPairRoomHere()));
    if (proc().mem && mg::RANK == 0)
      fprintf(stderr, "  memory room for the ordinary paths %.2f GB, every rank's least\n", SHORT_PAIR_ROOM / 1e9);
  }
  // several GPUs, REPLICATED: every rank runs the whole trunk alone - nothing exchanged - then the samples and their
  // confidence heads are dealt as on a sharded pair. Chosen for a fold that fits one GPU with several samples, short,
  // on a slow link, where the split trunk's exchanges cost more than they save: on 4 x A6000 (PCIe, pushes ~17 GB/s)
  // 988 tokens x 5 samples took 13.7 s so against 17.1 sharded (18.8 on one GPU), 2,964 took 186.8 against 139.7 - the
  // crossover not measured, ~1,700 (their geometric middle); over NVLink (~60 GB/s) the split trunk wins at 988 already.
  const size_t nRuns = seedList.size() * samples;
  bool repl = false;
  if (mg::WORLD > 1 && nRuns > 1 && nRuns <= std::max<size_t>(samples, 10)) {
    const int Cp = (int)M.meta("trunk.embedder.pairChannels");
    if (tokens < 1700 && mg::minOverRanks(foldFits(tokens, Cp, pairStays16(tokens, Cp, fast, keep16), true))) {
      const double rate = mg::pushRate();
      repl = rate < 30e9;
      if (mg::RANK == 0) printf("several GPUs: pushes at %.1f GB/s a GPU - %s\n", rate / 1e9,
                                repl ? "the trunk whole on each, the samples dealt" : "the pair sharded");
    }
  }
  if (repl) sh::ON = false;
  if (!(mg::WORLD > 1 && sh::ON) && !foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"),
                pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16))) return 1;
  if (!openddeFits(tokens, fast)) return 1;
  // several GPUs on a sharded pair: the diffusion runs whole on every rank (oneCardPast) where the fold would fit one
  // of them (the one with least room, so that every rank answers alike) AND it is short or batches several
  // samples; else sharded - its tokens split over the ranks with one sample (diffusionTransformer), which on fences
  // that stay on the device costs a block one exchange of k and v: a simulated rank of 8 runs 2,964 tokens' 25 steps
  // in 207 ms against 525 whole, and 988 tokens' 200 steps in 555 against 1,116 (on a box the fences add a few us
  // each, 24 a step - hence not below 512).
  const bool oneSample = seedList.size() * samples == 1;
  // ...and the diffusion's own floor with the pair whole beside it - the bf16 pair, its f16 LayerNorm'd copy, the
  // encoder's projection and a super block's biases: 1.5x the f32 pair, measured. foldFits's trunk floor (1.15x) said a
  // 10,344-token fold fit an 80 GB A100 and its whole diffusion wanted ~85 GB; sharded, several samples batch as well
  const auto wholeDiffusionFits = [](int n, int C) {
    size_t f, t; deviceMemInfo(&f, &t);
    const double shared = (double)n * n * C * 2 / mg::WORLD + 2.0 * mg::SEGMENT;     // (the rank's own rows and shared segments stay)
    return (double)n * n * C * 4 * 1.5 + shared + (double)spareKept(t, 20) <= (double)f;
  };
  const bool oneCardPast = mg::WORLD > 1 && sh::ON && (tokens < 512 || !oneSample) &&
    mg::minOverRanks(foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"), pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16), true) &&
                     wholeDiffusionFits(tokens, (int)M.meta("trunk.embedder.pairChannels")));
  // (a confidence head with no sharded form - boltz2's, rf3's - runs on rank 0 with the pair gathered: refused up front
  // where that pair would not fit one GPU)
  const bool confOnRank0 = mg::WORLD > 1 && sh::ON && !confidenceShardable();
  if (confOnRank0 && !foldFits(tokens, (int)M.meta("trunk.embedder.pairChannels"),
                               pairStays16(tokens, (int)M.meta("trunk.embedder.pairChannels"), fast, keep16), true)) {
    fprintf(stderr, "this model's confidence head has no sharded form yet, and a %d-token pair does not fit one GPU\n", tokens);
    return 1;
  }
  if (mg::WORLD > 1 && sh::ON) SHORT_PAIR_SHARE = mg::WORLD;      // (a rank holds its rows of the pair from here)
  t = makeTrunk(nullptr, msaCap, fast, tfDev);
  lfmath::SPATT_THIN = lfmath::spattRequested() && lfmath::allowApprox2() && lfmath::spattMinRowsEnv() > 0 && t.n >= 192 && !msaChainsReach(t, lfmath::spattMinRowsEnv(), true);
  if (lfmath::SPATT_THIN) {
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "--spatt: cannot verify %d alignment rows for every protein chain of 128+ tokens, using dense attention\n", lfmath::spattMinRowsEnv()); }
  }
  // (each pass's MSA rows are drawn from a seed's stream: the fold below runs a trunk a seed where they are - seedGroups)
  t.drawSeed = seedList[0];
  // (its atom encoder's scratch given back at once where the pair is large - nothing reads it once target_feat is
  // built, and held into the template stack it was 3.4 GB of a simulated rank of 4's out-of-memory at 10,868 tokens)
  releaseScratch({ "targetFeat.encoder.", "enc.", "apl." });
  if (mg::WORLD > 1) {
    // several GPUs (--gpus=N, multigpu.cuh): the trunk pair in a buffer every rank can read, the pair updates'
    // work split between them; the rest of the fold on rank 0
    if (M.flag("trunk.dialect.parallelPairformer") || M.flag("trunk.dialect.structuralTokens") || !serveDir.empty()) {
      fprintf(stderr, "several GPUs fold one job at a time, and not chai-1 or OpenDDE yet\n"); return 1;
    }
    if (repl) printf("trunk: whole on each of %d GPUs, the samples dealt\n", mg::WORLD);
    else GRAPHS = false;                                        // (a capture cannot hold a host barrier)
    if (repl) { if (!framesDir.empty()) { fprintf(stderr, "a replicated trunk: no --frames yet\n"); return 1; } }
    else if (sh::ON) {
      // phase 2: the pair sharded by rows (makeTrunk gave each rank its slab); the trunk on slabs, its pair gathered
      // onto rank 0 after the last pass
      if (!framesDir.empty() || recycleTolerance > 0) { fprintf(stderr, "a sharded pair: no --frames or --recycle-tolerance yet\n"); return 1; }
      printf("trunk: the pair sharded over %d GPUs, %d rows here\n", mg::WORLD, t.shardRows);
    } else {
    const size_t pc = (size_t)t.n * t.n * t.C;
    mg::Shared& sp = mg::shared("trunk.pair", pc * 4);          // (f32's room: the pair may be held either way)
    CK(cudaFree(t.pair)); t.pair = (float*)sp.local;
    CK(cudaMemsetAsync(t.pair, 0, pc * 4, STREAM));
    mg::SPLIT = &sp;
    printf("trunk: the pair updates over %d GPUs\n", mg::WORLD);
    }
  }
  memReport("trunk built");
  MEM_PHASE = "trunk";
  printf("trunk: %d tokens, %d MSA rows, pair %d, single %d, msa %d; %s path\n", t.n, t.S, t.C, t.Cs, t.Cm,
         fast ? "f16" : "f32");
  if (t.native && t.drawn) printf("trunk: protenix's MSA draw - a count of 1 to %d rows afresh each pass\n", t.Smax);
  else if (t.drawn) printf("trunk: the %d MSA rows drawn from %d afresh each pass\n", t.S, t.P);
  // (protenix's MC dropout on the recycled pair: decided once a seed - mcDropoutApplies - so its trunk is the seed's own)
  const double mcOdds = M.meta("trunk.dialect.recycleMcDropoutOdds", 0);
  const bool mcPossible = t.mcThreshold > 0 && mcOdds > 0;
  // the fold's pair in bf16 where every stack takes it (pair16Eligible)
  const bool want16 = fast && pair16Eligible(t);
  if (want16) printf("trunk: the pair in %s\n", BF16_PAIR ? "bf16" : zs::NAME);
  // 🔴 A TRUNK A SEED, WHERE THE TRUNK DEPENDS ON THE SEED. AlphaFold 3 runs its whole model once a seed, so every
  // seed's trunk draws its own MSA rows each pass (shared/af3/msa-draw.js); one trunk for every seed was the first
  // seed's draws under all of them. Where nothing is drawn - an alignment no deeper than the rows a pass reads, chai-1,
  // an AF3 dump - every seed's trunk is the same trunk, and it is run once for all of them as before.
  std::vector<std::vector<uint64_t>> seedGroups;
  // (several GPUs keep one trunk: their ranks are dealt out of the trunk's pair once it is done - not yet a trunk a seed)
  if ((t.drawn || mcPossible) && mg::WORLD == 1) for (uint64_t s : seedList) seedGroups.push_back({ s });
  else seedGroups.push_back(seedList);
  const int G = (int)seedGroups.size();
  if (G > 1) printf("trunk: one a seed (%d seeds), each drawing its own MSA rows\n", G);
  else if ((t.drawn || mcPossible) && seedList.size() > 1)
    printf("trunk: one for every seed on several GPUs, its MSA rows drawn from seed %llu's stream\n", (unsigned long long)seedList[0]);
  auto foldStart = std::chrono::steady_clock::now();
  // what a fold's seed groups add up to: the ranking, the best sample (and its trunk's contact map), the times
  double diffMs = 0, confMs = 0, bestScore = -1e30, trunkMs = 0; int best = 0; uint64_t bestSeed = seedList[0];
  StructureScores bestSS{ false, 0.0 };
  ConfidenceOut conf;
  const float* confPaePin = nullptr;
  const float* confTmPin = nullptr;
  std::vector<float> x, bestContact;
  std::vector<std::string> ranking;
  FrameStreamer frames;
  // 🔴 A SEED GROUP WHOSE ATTENTION OVERFLOWED IS RUN AGAIN. flash90's P[V|1] in half accumulators (fl90::PVAcc) can
  // overflow on a row no bound of ours excludes, and what it then writes may be finite and wrong, so nothing downstream
  // can tell: the kernels raise a device flag instead, read here once a group, after its last host work
  // (fl90::pvOverflowed). A hit: the group's lines, ranking and files are not taken, FP32 accumulators and native math
  // are set for the rest of this fold's seed groups (fl90::PV_HACC_OFF, reset at each new fold / served job), and the
  // same group runs again from its inputs - trunk, diffusion, confidence -
  // as a later seed's group starts: zero recycled state, its own captures (the trunk's graph is a group's, and the
  // diffusion's is destroyed at a group's end, so no graph holding a half-accumulator kernel is replayed). The times
  // printed include the run that was thrown away. Several GPUs: the ranks leave after the first trunk, which cannot
  // be run again, so they keep FP32 accumulators. So does a fold with --frames: its frames are streamed as the steps
  // run, and a reader may have taken the first run's before the second could replace them. (PV_HACC_HOLD is this
  // fold's: a server's next job, without --frames, has its half accumulators back.)
  fl90::PV_HACC_HOLD = mg::WORLD > 1 || !framesDir.empty();
  bool pvRedo = false;                 // this pass of the loop is a group's second run
  int pvRedone = 0;                    // ...and how many groups of this fold had one (the fold's line says so)
  int trunkLatch = 0;                  // (claude, AF3_PV_TRUNK_REDO: a trunk of this fold overflowed)
  int trunkFull = 0;                   // (#836: seeds of this fold that needed the whole FP32 trunk)
  // (a ligand's rows are what overflows a trunk: 6 of 6 NAD / FAD / NAP jobs from the first pass on, 0 of 60 protein chains, q674..q676)
  static const bool pass0Check = !(getenv("AF3_PV_PASS0") && !atoi(getenv("AF3_PV_PASS0")));
  bool hasLigand = false;
  if (pass0Check && M.has("batch.isLigand")) { const int* lg = M.i("batch.isLigand"); for (int i = 0; i < t.n && !hasLigand; ++i) hasLigand = lg[i] != 0; }
  // (claude #836: the 16-bit K shift's small value for this fold. AF3_KSHIFT16_LIG=1: the token classes are not looked at)
  static const bool kshiftByToken = !(getenv("AF3_KSHIFT16_LIG") && atoi(getenv("AF3_KSHIFT16_LIG")));
  static const bool kshiftDrop = !(getenv("AF3_KSHIFT16_DROP") && !atoi(getenv("AF3_KSHIFT16_DROP")));
  bool nonStandard = false;            // (any ligand, DNA, RNA or modified token: a fact of the job, read once, whatever the switches say)
  for (const char* k : { "batch.isLigand", "batch.isDna", "batch.isRna", "batch.isModified" })
    if (M.has(k)) { const int* v = M.i(k); for (int i = 0; i < t.n && !nonStandard; ++i) nonStandard = v[i] != 0; }
  fl90::KSHIFT_SMALL = kshiftByToken && nonStandard;
  // (#848's looks - block 17 of pass 0, and the flag behind it - for every job with such a token, not only a ligand: a modified residue, DNA or
  // RNA leaves the softmax's range in the same block (7ygl, 7uyn: three of three, Fable's print builds), and the whole trunk ran again in FP32:
  // 7uyn 6.4 -> 2.7 s. Not for every job: +1.9 ms at 200 tokens, and block 17 cannot fuse with its neighbour while it is looked at.
  // AF3_PV_LOOK_TOK=0: ligands only, as before)
  static const bool lookTokOn = !(getenv("AF3_PV_LOOK_TOK") && !atoi(getenv("AF3_PV_LOOK_TOK")));
  const bool lookTok = pass0Check && (lookTokOn ? nonStandard : hasLigand);
  // (a protein job under the large shift is looked at after pass 0 too: its overflow is then one pass thrown away, not the trunk)
  const bool earlyLook = lookTok || (pass0Check && kshiftDrop && gout90::kShiftBigWindow(t.n));
  // (...and after every replayed pass. AF3_PV_ROLL=0: only pass 0 and the end of the trunk)
  static const bool rollOn = !(getenv("AF3_PV_ROLL") && !atoi(getenv("AF3_PV_ROLL")));
  const bool rollLook = rollOn && earlyLook;
  bool zWide = false;                  // (#875: this fold's pair left f16's range: f32 from there on)
  for (int gi = 0; gi < G; ++gi) {
    const bool lastGroup = gi + 1 == G;
    bool pvOverflow = false;           // this run of the group overflowed: nothing of it is kept
    t.drawSeed = (uint32_t)seedGroups[gi][0];     // (the high word is the sample's index, sampleSeed: not the trunk's)
    t.mcOn = mcPossible && lf::mcDropoutApplies(t.drawSeed, mcOdds);
    if (t.mcOn) printf("trunk: protenix's MC dropout on the recycled pair (seed %llu)\n", (unsigned long long)t.drawSeed);
    if (gi == 0 && !pvRedo) {
      foldStart = std::chrono::steady_clock::now(); pvRedone = 0;
      diffMs = confMs = trunkMs = 0; bestScore = -1e30; best = 0; bestSeed = seedList[0]; bestSS = StructureScores{ false, 0.0 };
      conf = ConfidenceOut{}; confPaePin = confTmPin = nullptr; x.clear(); bestContact.clear(); ranking.clear();
    }
    if (gi == 0 && !pvRedo) { zWide = false; trunkLatch = trunkFull = 0; fl90::PV_BLK_SAFE = -1; }
    const bool groupHold = fl90::PV_HACC_OFF;      // (#875: this group's second run, or a later seed after one: the overflow flag is not read any more)
    int trunkRedo = fl90::PV_HACC_OFF ? 0 : trunkLatch;   // (a group-level hit's hold, kept for the fold's later seeds, dominates: ChatGPT)
                                       // (claude, AF3_PV_TRUNK_REDO: this group's trunk overflowed and is being run again, alone. 1: only pass 0 in the safe forms, 2: all of it)
    double trunkThrownMs = 0;          // ...and the time of the run thrown away (the fold's trunk time includes it)
    if (trunkRedo && !pvRedo) fl90::PV_HACC_OFF = true;   // (an earlier seed's trunk of this fold overflowed: this one starts in the safe forms)
  trunkAgain:
    TRUNK_TOMA_PASS = false; TRUNK_TOMA_PHASE = 0; TRUNK_TOMA_PLAN = TrunkTomaPlan{}; tci8::setPaused(false); if (GEOM_N != 0) geomEnter(t.n);     // (port: a fold that never merged keeps GEOM_N = 0, as before #1629)
    fl90::pvRollReset();
    // (#875: an f16 pair ends at 65,504 where bf16 did not. Only a pair FOUND non-finite at the trunk's end, below, is run in f32:
    // the usual overflow is an accumulator's, which the FP32 forms cure at 16 bits, and an f32 trunk is ~1.8x one of those)
    const bool runP16 = want16 && !zWide;
    if (gi > 0 || t.p16 != runP16 || pvRedo || trunkRedo) {   // a fresh fold (or seed, or a second run): the trunk restarts from zero recycled state
      size_t pp = (size_t)t.n * t.n * t.C;
      if (!t.pair && !runP16) t.pair = dalloc(pp);     // (left parked by the last fold)
      usePair16(t, runP16);   // (in place, the pair is the recycled one; zeroed)
      CK(cudaMemsetAsync(t.prevSingle, 0, (size_t)t.n * t.Cs * 4, STREAM));
      t.pass = 0;
    }
    std::function<void(const char*, const float*, size_t)> none = [](const char*, const float*, size_t) {};
    // an input carrying the trunk's oracle (LocalFold's export-model.mjs --oracle) has its first pass's seams checked
    // against it - what the trunk-only mode (no --fold, removed) did; a fold's input carries none
    std::function<void(const char*, const float*, size_t)> seam = [&](const char* name, const float* d, size_t n) {
      std::string tap = std::string("oracle.trunk.stages.tap.") + name;
      check(name, d, n, M.has(tap) ? tap : std::string("oracle.trunk.stages.") + name);
    };
    const bool trunkOracle = M.has("oracle.trunk.stages.target_feat");
    auto clock = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    size_t pairs = (size_t)t.n * t.n;
    const bool profiling = profile;
    if (profiling && gi == 0 && !pvRedo && !trunkRedo) prof::start();
    ++SCORE_ATOMS_GEN; ++PDB_TPL_GEN;                 // (this fold's input: its atoms and PDB template are read once)
    auto f0 = clock();
    // A recycle pass is ~1000 launches with identical shapes and pointers, so from the second pass on
    // it replays as one CUDA graph, captured from that pass (the first has sized every scratch buffer)
    auto recyclePass = [&]() {
      if (!t.inPlaceRecycle && !recycleFromPair(t))   // (in place, the pair already is the recycled pair: see embed; recycleFromPair,
                                                        // embed's LN reads the pair before the outer sum overwrites it)
        { prevRowWhole(t, "the recycle copy"); CK(cudaMemcpyAsync(t.prevPair, t.pair, pairs * t.C * (t.p16 ? 2 : 4), cudaMemcpyDeviceToDevice, STREAM)); }
      CK(cudaMemcpyAsync(t.prevSingle, t.single, (size_t)t.n * t.Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
      fl90::spPassReset();
      if (fast) runTrunk<half>(t, none); else runTrunk<float>(t, none);
    };
    {   // (claude: whether this fold's diffusion takes sampler.cuh's one loop graph - the same condition as there, :1013 - so the
        // trunk's eager passes may fork the single track: ST_EAGER_LOOP, trunk.cuh)
#if CUDART_VERSION >= 12040
      static const bool diffLoopOn = !(getenv("AF3_DIFF_LOOP") && !atoi(getenv("AF3_DIFF_LOOP")));
      // (8-bit only: on an H100 SXM the 16-bit sampler paid +1.9..+6.9 ms for it - 200 / 800 / 1400 net slower - while 8-bit won at
      // all four lengths, 200 -1.1%, 1400 -0.26%; GH200 won both. 16-bit takes CAP1 below instead: no eager second-stream launch.
      // An eligibility estimate: the sampler may still decline its loop graph later - usePre / preLevels, alignment (sampler.cuh) -
      // and then this fold's eager fork costs its per-step replays the old penalty; Bench7's folds all take the loop)
      ST_EAGER_LOOP = diffLoopOn && GRAPHS && !STAGES && framesDir.empty() && diffusion.motifFile.empty() && !diffusion.multistep &&
                      !M.flag("trunk.dialect.realignSampler") && steps >= 2 && mg::WORLD == 1 && !proc().noFp8;
#else
      ST_EAGER_LOOP = false;
#endif
    }
    cudaGraphExec_t trunkGraph = nullptr;
    cudaGraphExec_t trunkGraphA = nullptr;     // (q534 AF3_CAPSPLIT: the pass's first part, launched before trunkGraph)
    cudaGraphExec_t trunkGraphSpReuse = nullptr;   // (#1244: zero-launch reuse graph when AF3_FL_SP_SEL skips selector)
    cudaGraphExec_t ttGraph[2] = { nullptr, nullptr };
    bool ttSized[2] = { false, false };
    auto destroyTrunkGraphs = [&]() {
      if (trunkGraph)        { CK(cudaGraphExecDestroy(trunkGraph));        trunkGraph        = nullptr; }
      if (trunkGraphA)       { CK(cudaGraphExecDestroy(trunkGraphA));       trunkGraphA       = nullptr; }
      if (trunkGraphSpReuse) { CK(cudaGraphExecDestroy(trunkGraphSpReuse)); trunkGraphSpReuse = nullptr; }
      for (int q = 0; q < 2; ++q) {
        if (ttGraph[q]) { CK(cudaGraphExecDestroy(ttGraph[q])); ttGraph[q] = nullptr; }
        ttSized[q] = false;
      }
    };
    // --frames: each pass's contact map too (the page shows the trunk's after every recycle, before the
    // sampler has a structure), computed on the device, quantised to a byte a pair and tapped (AsyncTap):
    // contacts-PP-of-NN.u8, n*n bytes, probability * 255
    const bool tapContacts = !framesDir.empty() && M.has("batch.contactClasses");
    // chai-1 counts its recycles as TOTAL passes (chai-lab's num_trunk_recycles, af3-any-model's num_trunk_passes),
    // where AlphaFold 3's are passes after the first: the page's 3 is chai-lab's own default of 3 passes
    const int lastPass = M.flag("trunk.dialect.recycleFromInit") ? std::max(1, recycles) - 1 : recycles;
    if (tapContacts) TAP().reserve(lastPass + 1, (size_t)t.n * t.n);
    auto afterPass = [&](int pass) {
      if (!tapContacts) return;
      int bins = (int)M.meta("trunk.distogram.bins");
      size_t pairs = (size_t)t.n * t.n;
      float* logits = scratch<float>("disto.logits", pairs * bins);
      distogram(t, logits);
      float* probs = scratch<float>("disto.contact", pairs);
      contactProbsK<<<blocks(pairs), 256, 0, STREAM>>>(logits, contactBinsDevice(t.n, bins), t.pairMask, probs, pairs, bins);
      unsigned char* bytes = scratch<unsigned char>("disto.contact8", pairs);
      quantiseK<<<blocks(pairs), 256, 0, STREAM>>>(probs, bytes, pairs, 1.f / 255);
      std::string path = framesDir + "/contacts-" + (pass < 10 ? "0" : "") + std::to_string(pass) + "-of-"
                         + (lastPass + 1 < 10 ? "0" : "") + std::to_string(lastPass + 1) + ".u8";
      TAP().offer({{bytes, pairs}}, [path, pairs](const char* host, const std::vector<size_t>&) { writeWhole(path, host, pairs); });
    };
    // --recycle-tolerance: stop once two consecutive passes moved the distogram's predicted distances less than it
    // (the page's rule, shared/af3/feature-convergence.js shouldStopRecycling - one crossing is not enough, GB1's trunk
    // dips under 0.5 A and then moves 1.09 A); off (0) by default, as on the page
    std::vector<double> changes;
    int passesRun = lastPass + 1;
    auto converged = [&](int pass) {
      if (recycleTolerance <= 0 || pass == lastPass) return false;
      double c = distogramChange(t, pass);
      changes.push_back(c);
      size_t k = changes.size();
      if (k < 3 || changes[k - 1] >= recycleTolerance || changes[k - 2] >= recycleTolerance) return false;
      printf("trunk: converged at %.2f A after %d passes\n", changes[k - 1], pass + 1);
      passesRun = pass + 1;
      return true;
    };
    auto trunkRedoAllowed = [&] {
      static const bool on = !(getenv("AF3_PV_TRUNK_REDO") && !atoi(getenv("AF3_PV_TRUNK_REDO")));
      return on && mg::WORLD == 1 && framesDir.empty() && !fl90::PV_HACC_OFF;
    };
    auto startTrunkRedo = [&](const char* where, int level) {
      fprintf(stderr, "warning: seed %llu: half-precision accumulators overflowed in %s; running the trunk again with FP32 accumulators and "
              "native math%s\n", (unsigned long long)seedGroups[gi][0], where, level == 1 ? " in its first pass" : "");
      trunkThrownMs += ms(f0, clock());
      // (#836: ONE seed's late overflow does not send every later seed to the FP32 trunk, ~1.7x a half-accumulator one: they start as this
      // one did, and the second such seed latches it. A first-pass hit latches at once, it is the job's. 8-bit keeps the latch at the first:
      // a latched seed's diffusion takes AF3_QKVG8 3, which ligands need after a hit, PV_TRUNK_REDONE. AF3_PV_LATCH2=n: at the n-th, both)
      static const int latchEnv = getenv("AF3_PV_LATCH2") ? std::max(1, atoi(getenv("AF3_PV_LATCH2"))) : 0;
      const int latchAt = latchEnv ? latchEnv : fp8TriHopper() ? 1 : 2;
      if (level < 2 || ++trunkFull >= latchAt) trunkLatch = level;
      trunkRedo = level; fl90::PV_HACC_OFF = true; ++pvRedone;
      if (kshiftDrop) fl90::KSHIFT_SMALL = true;      // (#836: the passes after a repeated first pass take the small shift)
    };
    LEVERS.clear(); MEM_PHASE = "trunk";
    SCRATCH_DIRECT = shortPair((size_t)t.n * t.n, t.C);
    LEVER_FLOOR = SCRATCH_DIRECT ? (size_t)t.n * t.n * t.C * 2 : 0;
    ROOM_ANSWERED.clear();     // (a fold's own eager answers only: a resident server's last job asked on another card state)
    bool recycledEagerly = false, graphRefused = false, skipLateGraph = false;     // (a capture is sized by an eager recycle pass before it)
    bool msaLateNow = false;
    bool msaLateLogged = false;
    lfmath::TRUNK_COARSE = false;
    fl90::SPARSE_PASS = false;
    TRUNK_TOMA_PASS = false;
    TRUNK_TOMA_PHASE = 0;
    TRUNK_TOMA_PLAN = TrunkTomaPlan{};
    struct TrunkTomaReset {
      int nOrig;
      ~TrunkTomaReset() {
        TRUNK_TOMA_PASS = false; TRUNK_TOMA_PHASE = 0; TRUNK_TOMA_PLAN = TrunkTomaPlan{};
        tci8::setPaused(false);
        if (GEOM_N != nOrig) geomEnter(nOrig);
      }
    } trunkTomaReset{ t.n };
    fl90::SPARSE_CALLS = 0; fl90::SPARSE_LM64_CALLS = 0; fl90::SPARSE_LM64_QKVG_CALLS = 0; fl90::SPARSE_PLAIN_CALLS = 0; fl90::SPARSE_DENSE_CALLS = 0;
#if LF_FL_SP_DYN
    fl90::SP_DYN_LAUNCHES = 0; fl90::SP_LIST_HITS = 0;
#endif
    fl90::SPARSE_TRUNK_PASSES = 0; fl90::SPARSE_TRUNK_TOTAL = lastPass + 1; fl90::SPARSE_TRUNK_REASON = "none";
    // (--spatt is the one permission. --toma alone stays dense as before; --spatt --toma allows both on eligible shapes - what an
    //  explicit AF3_FL_SP_MODE or AF3_TOMA_WITH_SPARSE=1 did under --toma. AF3_FL_SP_MODE=0 still forces dense.)
    const bool spAllowedByMode = lfmath::allowSpatt();
    fl90::SP_POLY_CHAINS = 0; fl90::SP_CX = fl90::SP_CXP = fl90::SP_CX16 = false;     // (a fold that is not eligible must not inherit the last one's rule)
    if ((fl90::spModeEnv() == 1 || fl90::spModeEnv() == 2 || fl90::spModeEnv() == 9) && hopperKernels() && lfmath::allowApprox2() && spAllowedByMode) {
      (void)fl90::spBufDev();   // pre-capture deterministic scratch
      fl90::spFoldReset();
      if (fl90::spCxEnv() > 0 && M.has("batch.asymId")) {     // (before the tile tables: they read it)
        const int* as = M.i("batch.asymId"); const int* lig = M.has("batch.isLigand") ? M.i("batch.isLigand") : nullptr; std::set<int> c; bool anyLig = false;
        for (int i = 0; i < t.n; ++i) if (lig && lig[i] != 0) anyLig = true; else c.insert(as[i]);
        fl90::SP_POLY_CHAINS = (int)c.size(); fl90::SP_CX16 = !fp8TriHopper() && c.size() > 1;
        if (fp8TriHopper()) fl90::SP_CXP = c.size() > 1, fl90::SP_CX = fl90::SP_CXP || (fl90::spCxEnv() > 1 && c.size() == 1 && anyLig);
      }
      fl90::spShortTiles(M.has("batch.asymId") ? M.i("batch.asymId") : nullptr, t.n, fp8TriHopper(),
                         M.has("batch.isLigand") ? M.i("batch.isLigand") : nullptr);
      // (the covered rule needs an alignment behind it: a chain with fewer than AF3_FL_SP_COVER_ROWS own rows keeps the stock masks)
      fl90::SP_THIN_MSA = fp8TriHopper() && fl90::spCoverRowsEnv() > 0 && !msaChainsReach(t, fl90::spCoverRowsEnv());
      fl90::SP_ONE_PROTEIN = false;
      if (M.has("batch.asymId")) {
        const int* as = M.i("batch.asymId"); bool one = t.n > 0;
        for (int i = 1; i < t.n && one; ++i) one = as[i] == as[0];
        for (const char* k : { "batch.isLigand", "batch.isDna", "batch.isRna" })
          if (one && M.has(k)) { const int* v = M.i(k); for (int i = 0; i < t.n && one; ++i) one = v[i] == 0; }
        fl90::SP_ONE_PROTEIN = one;
      }
      if (fl90::spLm64Env() > 0 && t.n <= 2048) {
        const int r4All = (t.n + 3) & ~3;
        const int bD0 = (t.n + 7) & ~7;
        (void)fl90::lm64Scratch(0, (size_t)r4All * 32768u);
        (void)fl90::lm64Scratch(1, (size_t)4 * 64u * (size_t)bD0 * sizeof(half));
      }
    }
    if (GEOM_N != 0 || confTomaGroup() > 1) geomEnter(t.n);     // (fable #1222: flush padded operand planes after any prior merged confidence head, even if --toma is now off)
    triP8BeginFold(!proc().noFp8 && t.n >= 384 && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD, lastPass, t.n);
    // (#1223b: build residue-contiguous key-merging plan for TRUNK_COARSE TriangleAttention; strictly --approx=3 research via allowReducedWork(), AF3_TRIA_KG=0 off)
    // Prior credit: PLUMB issue #2, AZ-AGY #841, @hat8 #866 a77065a4 (segLen >= 2 termini preservation).
    {
      fl90::TRI_KEY_PLAN.ready = false;
      fl90::TRI_KEY_PLAN.fusedReady = false;
      fl90::TRI_KEY_PASS = false;
      fl90::TRI_KEY_CALLS = 0;
      int tkG = fl90::triKeyGroupFor(t.n);
      const int tkMinN = getenv("AF3_TRIA_MIN_N") ? atoi(getenv("AF3_TRIA_MIN_N")) : (fp8TriHopper() ? 577 : rnd16Min());
      const bool tkLenOk = t.n >= tkMinN && (!fp8TriHopper() || t.n <= fl90::flFastMax(true));
      if (tkG > 0 && fast && !trunkRedo && !pvRedo && !sharded(t) &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && lfmath::allowReducedWork() && tkLenOk) {
        const int n = t.n;
        const int* asymId = M.has("batch.asymId") ? M.i("batch.asymId") : nullptr;
        const float* seqMask = M.has("batch.seqMask") ? M.f("batch.seqMask") : nullptr;
        const size_t seqMaskLen = seqMask ? M.len("batch.seqMask") : 0;
        const int* isLig = M.has("batch.isLigand") ? M.i("batch.isLigand") : nullptr;
        const int* isDna = M.has("batch.isDna") ? M.i("batch.isDna") : nullptr;
        const int* isRna = M.has("batch.isRna") ? M.i("batch.isRna") : nullptr;
        const int* isMod = M.has("batch.isModified") ? M.i("batch.isModified") : nullptr;
        auto isLive = [&](int i) -> bool { return !seqMask || (size_t)i >= seqMaskLen || seqMask[i] > 0.f; };
        auto isStdProt = [&](int i) -> bool {
          if (tkG == 1) return false;
          if (!isLive(i)) return false;
          if (isLig && isLig[i]) return false;
          if (isDna && isDna[i]) return false;
          if (isRna && isRna[i]) return false;
          if (isMod && isMod[i]) return false;
          return true;
        };
        const int origTiles = (n + 63) / 64;
        const int lastOrig = (n - 1) % 64 + 1;
        const int lastW = (lastOrig <= 16) ? 16 : (lastOrig <= 32) ? 32 : (lastOrig <= 48) ? 48 : 64;
        auto buildSorted = [&](int gWant, std::vector<int>& m0, std::vector<int>& m1) {
          m0.clear(); m1.clear();
          m0.reserve(n); m1.reserve(n);
          if (gWant == 1) {
            for (int i = 0; i < n; ++i) { m0.push_back(i); m1.push_back(i); }
          } else if (asymId) {
            int i = 0;
            while (i < n) {
              if (!isStdProt(i)) { m0.push_back(i); m1.push_back(i); ++i; continue; }
              int segEnd = i + 1;
              const int chain = asymId[i];
              while (segEnd < n && isStdProt(segEnd) && asymId[segEnd] == chain) ++segEnd;
              const int segLen = segEnd - i;
              int p = i, pEnd = segEnd;
              if (segLen >= 2) { m0.push_back(p); m1.push_back(p); ++p; pEnd = segEnd - 1; }
              while (gWant >= 8 && p + 8 <= pEnd) { m0.push_back(p); m1.push_back(p + 7); p += 8; }
              while (gWant >= 4 && p + 4 <= pEnd) { m0.push_back(p); m1.push_back(p + 3); p += 4; }
              while (p + 1 < pEnd) { m0.push_back(p); m1.push_back(p + 1); p += 2; }
              while (p < segEnd) { m0.push_back(p); m1.push_back(p); ++p; }
              i = segEnd;
            }
          }
        };
        std::vector<int> h_m0, h_m1;
        buildSorted(tkG, h_m0, h_m1);
        int km = (int)h_m0.size();
        int tM = (tkG == 1) ? origTiles : (1 + (std::max(0, km - lastW) + 63) / 64);
        // (ChatGPT 05:51 / 06:08 break-even guard: fall back G=8 -> G=4 if tM < 3, or in auto mode if G=8 saves < 2 tiles vs G=4)
        bool dropG8 = (tkG == 8 && tM < 3);
        if (tkG == 8 && !dropG8 && !fl90::triKeyExplicitEnv()) {
          std::vector<int> m0_4, m1_4;
          buildSorted(4, m0_4, m1_4);
          const int km4 = (int)m0_4.size();
          const int tM4 = 1 + (std::max(0, km4 - lastW) + 63) / 64;
          if (tM4 - tM < 2) {
            tkG = 4;
            h_m0.swap(m0_4); h_m1.swap(m1_4);
            km = km4; tM = tM4;
          }
        }
        if (dropG8) {
          tkG = 4;
          buildSorted(tkG, h_m0, h_m1);
          km = (int)h_m0.size();
          tM = 1 + (std::max(0, km - lastW) + 63) / 64;
        }
        // (ChatGPT #1223b review: at fixed tM, peel merged groups back toward 1:1 from termini inward until km fits cap = (tM-1)*64 + lastW;
        //  gives more exact tokens at zero extra tile cost and guarantees the last tile is never all-padding)
        if (tkG >= 2 && km > 0 && tM >= 3 && tM < origTiles) {
          const int capKm = std::min(n, (tM - 1) * 64 + lastW);
          int slack = capKm - km;
          if (slack > 0) {
            std::vector<int> nm0, nm1;
            nm0.reserve(capKm); nm1.reserve(capKm);
            // Peel from ends inward (alternating front/back) so termini & nearby loops stay unmerged first
            std::vector<int> split(km, 0);   // 0=keep, 1=expand to singles (or partial)
            int lo = 0, hi = km - 1;
            bool takeLo = true;
            while (slack > 0 && lo <= hi) {
              const int idx = takeLo ? lo++ : hi--;
              takeLo = !takeLo;
              const int cnt = h_m1[idx] - h_m0[idx] + 1;
              if (cnt > 1) {
                const int gain = std::min(slack, cnt - 1);
                split[idx] = gain;
                slack -= gain;
              }
            }
            for (int g = 0; g < km; ++g) {
              const int a = h_m0[g], b = h_m1[g], cnt = b - a + 1;
              if (split[g] == 0) {
                nm0.push_back(a); nm1.push_back(b);
              } else if (split[g] == cnt - 1) {
                for (int k = a; k <= b; ++k) { nm0.push_back(k); nm1.push_back(k); }
              } else {
                // Partial split (e.g. G=4 with slack=1 or 2): peel `split[g]` singles from the left, keep remainder grouped
                const int s = split[g];
                for (int k = a; k < a + s; ++k) { nm0.push_back(k); nm1.push_back(k); }
                nm0.push_back(a + s); nm1.push_back(b);
              }
            }
            h_m0.swap(nm0); h_m1.swap(nm1);
            km = (int)h_m0.size();
          }
        }
        // (ChatGPT #1223b general cost gate: skip auto when pool HBM traffic outweighs saved attention tiles; explicit AF3_TRIA_KG overrides)
        const bool tkGainOk = fl90::triKeyExplicitEnv() ||
            ((int64_t)n * (origTiles - tM) >= (int64_t)300 * (origTiles + tM));
        if (km > 0 && tM >= 3 && (tkG == 1 || (tM < origTiles && tkGainOk))) {
          auto& pl = fl90::TRI_KEY_PLAN;
          if ((size_t)km > pl.cap) {
            if (pl.d_m0) CK(cudaFree(pl.d_m0));
            if (pl.d_m1) CK(cudaFree(pl.d_m1));
            CK(cudaMalloc(&pl.d_m0, (size_t)km * sizeof(int)));
            CK(cudaMalloc(&pl.d_m1, (size_t)km * sizeof(int)));
            pl.cap = (size_t)km;
          }
          CK(cudaMemcpyAsync(pl.d_m0, h_m0.data(), (size_t)km * sizeof(int), cudaMemcpyHostToDevice, STREAM));
          CK(cudaMemcpyAsync(pl.d_m1, h_m1.data(), (size_t)km * sizeof(int), cudaMemcpyHostToDevice, STREAM));
          pl.n = n; pl.km = km; pl.kg = tkG; pl.ready = true;
          pl.fusedReady = false;
          // (#1223b Stage 2/3: build permuted fused-producer plan for G=4 or G=8; G=8 pairs even/odd tiles into disjoint uint2 V8T halves)
          if ((tkG == 4 || tkG == 8) && fl90::triKeyFuseEnv() && asymId && origTiles >= 6) {
            std::vector<int> h_tileSlot(origTiles, -1), regTiles, irregTiles;
            regTiles.reserve(origTiles); irregTiles.reserve(origTiles);
            for (int t = 0; t < origTiles; ++t) {
              const int k0 = t * 64, k1 = k0 + 64;
              bool reg = (k1 <= n && k0 > 0 && k1 < n);
              if (reg) {
                const int ch = asymId[k0];
                if (!isStdProt(k0 - 1) || asymId[k0 - 1] != ch || !isStdProt(k1) || asymId[k1] != ch) reg = false;
                for (int k = k0; k < k1 && reg; ++k) if (!isStdProt(k) || asymId[k] != ch) reg = false;
              }
              if (reg) { h_tileSlot[t] = (int)regTiles.size(); regTiles.push_back(t); }
              else     { h_tileSlot[t] = -1 - (int)irregTiles.size(); irregTiles.push_back(t); }
            }
            if (tkG == 8 && (regTiles.size() & 1u) != 0u) {
              const int moved = regTiles.back();
              regTiles.pop_back();
              h_tileSlot[moved] = -1 - (int)irregTiles.size();
              irregTiles.push_back(moved);
            }
            const int nReg = (int)regTiles.size(), nIrreg = (int)irregTiles.size();
            const int regPerTile = (tkG == 8) ? 8 : 16;
            const int regKm = regPerTile * nReg;
            if (nReg >= 4 && nIrreg >= 1) {
              std::vector<int> h_fm0(regKm), h_fm1(regKm), h_im0(regKm, -1), h_im1(regKm, -1);
              if (tkG == 4) {
                for (int r = 0; r < nReg; ++r) {
                  const int j0 = regTiles[r] * 64;
                  for (int x = 0; x < 16; ++x) {
                    const int out = 2 * (x >> 2) + (x & 1) + 8 * ((x >> 1) & 1);
                    h_fm0[16 * r + out] = j0 + 4 * x;
                    h_fm1[16 * r + out] = j0 + 4 * x + 3;
                  }
                }
              } else {
                for (int r = 0; r < nReg; ++r) {
                  const int j0 = regTiles[r] * 64;
                  const int chunkBase = 16 * (r >> 1);
                  for (int x = 0; x < 8; ++x) {
                    const int out = (r & 1) * 4 + (x >> 1) + 8 * (x & 1);
                    h_fm0[chunkBase + out] = j0 + 8 * x;
                    h_fm1[chunkBase + out] = j0 + 8 * x + 7;
                  }
                }
              }
              for (int ir = 0; ir < nIrreg; ++ir) {
                const int lo = irregTiles[ir] * 64, hi = std::min(n, lo + 64);
                int i = lo;
                while (i < hi) {
                  if (!isStdProt(i)) {
                    h_fm0.push_back(i); h_fm1.push_back(i);
                    h_im0.push_back(ir * 64 + (i - lo)); h_im1.push_back(ir * 64 + (i - lo));
                    ++i; continue;
                  }
                  int segEnd = i + 1;
                  const int ch = asymId[i];
                  while (segEnd < hi && isStdProt(segEnd) && asymId[segEnd] == ch) ++segEnd;
                  int p = i, pEnd = segEnd;
                  // Preserve chain termini 1:1 (@hat8 #866)
                  const bool isStart = (i == 0 || !isStdProt(i - 1) || asymId[i - 1] != ch);
                  const bool isEnd   = (segEnd == n || !isStdProt(segEnd) || asymId[segEnd] != ch);
                  if (isStart && p < pEnd) {
                    h_fm0.push_back(p); h_fm1.push_back(p);
                    h_im0.push_back(ir * 64 + (p - lo)); h_im1.push_back(ir * 64 + (p - lo));
                    ++p;
                  }
                  if (isEnd && p < pEnd) --pEnd;
                  while (tkG >= 8 && p + 8 <= pEnd) {
                    h_fm0.push_back(p); h_fm1.push_back(p + 7);
                    h_im0.push_back(ir * 64 + (p - lo)); h_im1.push_back(ir * 64 + (p + 7 - lo));
                    p += 8;
                  }
                  while (p + 4 <= pEnd) {
                    h_fm0.push_back(p); h_fm1.push_back(p + 3);
                    h_im0.push_back(ir * 64 + (p - lo)); h_im1.push_back(ir * 64 + (p + 3 - lo));
                    p += 4;
                  }
                  while (p + 1 < pEnd) {
                    h_fm0.push_back(p); h_fm1.push_back(p + 1);
                    h_im0.push_back(ir * 64 + (p - lo)); h_im1.push_back(ir * 64 + (p + 1 - lo));
                    p += 2;
                  }
                  while (p < segEnd) {
                    h_fm0.push_back(p); h_fm1.push_back(p);
                    h_im0.push_back(ir * 64 + (p - lo)); h_im1.push_back(ir * 64 + (p - lo));
                    ++p;
                  }
                  i = segEnd;
                }
              }
              int kmF = (int)h_fm0.size();
              const int tMF = 1 + (std::max(0, kmF - lastW) + 63) / 64;
              if (tMF >= 3 && tMF <= tM) {
                // Peel boundary groups toward 1:1 to fill capKmF = min(n, (tMF-1)*64 + lastW)
                const int capKmF = std::min(n, (tMF - 1) * 64 + lastW);
                int slackF = capKmF - kmF;
                if (slackF > 0 && kmF > regKm) {
                  std::vector<int> nfm0(h_fm0.begin(), h_fm0.begin() + regKm);
                  std::vector<int> nfm1(h_fm1.begin(), h_fm1.begin() + regKm);
                  std::vector<int> nim0(h_im0.begin(), h_im0.begin() + regKm);
                  std::vector<int> nim1(h_im1.begin(), h_im1.begin() + regKm);
                  for (int g = regKm; g < kmF; ++g) {
                    const int a = h_fm0[g], b = h_fm1[g], ia = h_im0[g], cnt = b - a + 1;
                    const int gain = std::min(slackF, cnt - 1);
                    slackF -= gain;
                    if (gain == 0) {
                      nfm0.push_back(a); nfm1.push_back(b); nim0.push_back(ia); nim1.push_back(ia + cnt - 1);
                    } else if (gain == cnt - 1) {
                      for (int k = 0; k < cnt; ++k) { nfm0.push_back(a + k); nfm1.push_back(a + k); nim0.push_back(ia + k); nim1.push_back(ia + k); }
                    } else {
                      for (int k = 0; k < gain; ++k) { nfm0.push_back(a + k); nfm1.push_back(a + k); nim0.push_back(ia + k); nim1.push_back(ia + k); }
                      nfm0.push_back(a + gain); nfm1.push_back(b); nim0.push_back(ia + gain); nim1.push_back(ia + cnt - 1);
                    }
                  }
                  h_fm0.swap(nfm0); h_fm1.swap(nfm1); h_im0.swap(nim0); h_im1.swap(nim1);
                  kmF = (int)h_fm0.size();
                }
                if ((size_t)origTiles > pl.tileCap) {
                  if (pl.d_tileSlot) CK(cudaFree(pl.d_tileSlot));
                  CK(cudaMalloc(&pl.d_tileSlot, (size_t)origTiles * sizeof(int)));
                  pl.tileCap = (size_t)origTiles;
                }
                if ((size_t)kmF > pl.fCap) {
                  if (pl.d_fm0) CK(cudaFree(pl.d_fm0));
                  if (pl.d_fm1) CK(cudaFree(pl.d_fm1));
                  if (pl.d_irregM0) CK(cudaFree(pl.d_irregM0));
                  if (pl.d_irregM1) CK(cudaFree(pl.d_irregM1));
                  CK(cudaMalloc(&pl.d_fm0, (size_t)kmF * sizeof(int)));
                  CK(cudaMalloc(&pl.d_fm1, (size_t)kmF * sizeof(int)));
                  CK(cudaMalloc(&pl.d_irregM0, (size_t)kmF * sizeof(int)));
                  CK(cudaMalloc(&pl.d_irregM1, (size_t)kmF * sizeof(int)));
                  pl.fCap = (size_t)kmF;
                }
                CK(cudaMemcpyAsync(pl.d_tileSlot, h_tileSlot.data(), (size_t)origTiles * sizeof(int), cudaMemcpyHostToDevice, STREAM));
                CK(cudaMemcpyAsync(pl.d_fm0, h_fm0.data(), (size_t)kmF * sizeof(int), cudaMemcpyHostToDevice, STREAM));
                CK(cudaMemcpyAsync(pl.d_fm1, h_fm1.data(), (size_t)kmF * sizeof(int), cudaMemcpyHostToDevice, STREAM));
                CK(cudaMemcpyAsync(pl.d_irregM0, h_im0.data(), (size_t)kmF * sizeof(int), cudaMemcpyHostToDevice, STREAM));
                CK(cudaMemcpyAsync(pl.d_irregM1, h_im1.data(), (size_t)kmF * sizeof(int), cudaMemcpyHostToDevice, STREAM));
                pl.nReg = nReg; pl.nIrreg = nIrreg; pl.tM = tMF; pl.kmFused = kmF; pl.fusedReady = true;
              }
            }
          }
          // Pre-size pooling buffers before pass-1 CUDA graph capture
          const size_t n4 = (size_t)((n + 3) & ~3);
          const size_t kvNeed = fp8TriHopper() ? (4u * (n4 >> 2) * (size_t)tM * 16384u) : (n4 * (size_t)tM * 32768u);
          const size_t strideMax = (size_t)std::max(gridBiasStride(n), tM * 64);
          const size_t bNeed = (size_t)4 * (size_t)std::max(n, tM * 64) * strideMax * sizeof(half);
          (void)fl90::triKeyScratch(0, kvNeed);
          (void)fl90::triKeyScratch(1, bNeed);
          if (pl.fusedReady) {
            const size_t irrNeed = fp8TriHopper() ? (4u * (n4 >> 2) * (size_t)pl.nIrreg * 16384u) : (n4 * (size_t)pl.nIrreg * 32768u);
            (void)fl90::v8tScratch(0, irrNeed);
          }
        }
      }
    }
    const int ttCfgPasses = trunkTomaPassesEnv();
    const int ttP0 = std::min(trunkTomaP0Env(), std::max(0, lastPass));
    int ttP1 = (ttCfgPasses > 0) ? std::min(ttP0 + ttCfgPasses, lastPass) : ttP0;
    const bool ttCanTry = (ttP1 > ttP0) && fast && !trunkRedo && !pvRedo && !sharded(t) &&
                          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && lastPass > 0;
    bool ttPlanBuilt = false;
    auto maybeBuildTTPlan = [&](bool pairLive) {
      if (ttPlanBuilt || !ttCanTry) return;
      ttPlanBuilt = true;
      prepareTomaCoccCtx(t.n);
      prepareTrunkTomaPlan(t, TOMA_COCC_CTX.valid ? &TOMA_COCC_CTX.chainPct : nullptr,
                           TOMA_COCC_CTX.valid ? TOMA_COCC_CTX.hasNA : batchHasNucleicAcid(), pairLive);
      if (TRUNK_TOMA_PLAN.ready) {
        if (TRUNK_TOMA_PLAN.effPasses >= 0) ttP1 = std::min(ttP0 + TRUNK_TOMA_PLAN.effPasses, lastPass);
        if (ttP1 <= ttP0) { TRUNK_TOMA_PLAN.ready = false; return; }
        if (ttP0 == 0 || ttP1 >= lastPass) tci8::disable();
        else if (ttP0 == 1) tci8::setMeasPass(ttP1);
      }
    };
    if (ttCanTry && ttP0 == 0) maybeBuildTTPlan(false);
    int spPassIdx = 0;
    // (AF3_FL_SP_CX_LO=<k>: a job with two or more polymer chains runs its first k passes dense: the interface is found before the first key tiles
    //  are chosen, and the masks come from a pair that knows it. Otherwise k = 0)
    const int spLo = fl90::SP_CXP ? fl90::spCxLoEnv() : 0;
    // (claude, density gate, AF3_FL_SP_GATE=<pct>, default 75 for 8-bit jobs of 577..768 tokens under AF3_FL_SP_8_600, else 0 = off: a job whose first selection keeps at least that share of the key tiles pays
    // more for the sparse kernel than it saves, so its passes from 2 on run dense. Eight trunk slots, copied behind pass 0 and read at pass 2.)
    const int spGate = fl90::SP_CXP ? 0 : fl90::spGatePct(t.n, fp8TriHopper());     // (a complex under AF3_FL_SP_CX: no density gate, its first passes are dense already)
    bool spGateArmed = false, spGateDense = false;
    int spGateCheckPass = -1;
    bool spNeedResel = false;
    std::string ttPassLog, spSelLog, spReuseLog, densePassLog;
    auto appendPass = [](std::string& s, int p) { if (!s.empty()) s += ','; s += std::to_string(p); };
    for (int pass = 0; pass <= lastPass; ++pass) {
      if (ttCanTry && !ttPlanBuilt && pass == ttP0) maybeBuildTTPlan(pass > 0);
      bool wantSpReuse = false;
      bool wantSpSel = true;
      int remSpSel = 0;
      int remTTPhase = 0;
      int spHi = 0;
      {
        const auto cr = trunkCoarseRange();
        const int hiEff = (cr.second > cr.first) ? std::min(cr.second, std::max(0, lastPass + 1 - (11 - cr.second))) : 0;
        const int coarseMinN = fp8TriHopper() ? 577 : rnd16Min();
        const bool coarseEligible = (hiEff > cr.first) && fast && !trunkRedo && !pvRedo && !sharded(t) &&
                                    !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && lfmath::allowApprox2() && t.n >= coarseMinN;
        const bool wantC = coarseEligible && pass >= cr.first && pass < hiEff;
        const auto tkr = fl90::triKeyRangeEnv();
        const int tkLo = (tkr.first >= 0) ? tkr.first : cr.first;
        const int tkHiRaw = (tkr.first >= 0) ? tkr.second : cr.second;
        const int tkHiEff = (tkHiRaw > tkLo) ? std::min(tkHiRaw, std::max(0, lastPass + 1 - (11 - tkHiRaw))) : 0;
        const bool tkPassOverride = (tkr.first >= 0) || (getenv("AF3_TRIA_MIN_N") != nullptr);
        const bool wantTT = TRUNK_TOMA_PLAN.ready && pass >= ttP0 && pass < ttP1;
        const int wantTTPh = (wantTT && TRUNK_TOMA_PLAN.staggerReady) ? ((pass - ttP0) & 1) : 0;
        if (wantTT) {
          for (int q = pass; q < ttP1; ++q) {
            const int qPh = TRUNK_TOMA_PLAN.staggerReady ? ((q - ttP0) & 1) : 0;
            if (qPh == wantTTPh) ++remTTPhase;
          }
        }
        const bool wantTK = !wantTT && fl90::TRI_KEY_PLAN.ready && (tkPassOverride ? (pass >= tkLo && pass < tkHiEff) : wantC);
        const int spMode = fl90::spModeEnv();
        const bool spEligible = (spMode == 1 || spMode == 2 || spMode == 9) && fast && hopperKernels() && !trunkRedo && !pvRedo && !sharded(t) &&
                                recycleTolerance <= 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && lfmath::allowApprox2() && spAllowedByMode &&
                                fl90::spLenOk(t.n, fp8TriHopper()) && ((t.n + 63) / 64) >= 4 && ((t.n + 63) / 64) <= 32;
        const bool spPassesSet = fl90::spPassesSetEnv();
        const int spPassesCfg = fl90::spPassesEnv();
        const int spDefHi = (spMode == 2)
            ? (lastPass > 0 ? (lastPass + 1) : 0)
            : ((hiEff > cr.first) ? hiEff : std::min(8, std::max(0, lastPass + 1 - 3)));
        spHi = spPassesSet ? ((spPassesCfg < 0) ? lastPass : ((spPassesCfg >= 99) ? (lastPass + 1) : std::min(spPassesCfg, lastPass))) : spDefHi;
        const int spGatePass = (spGate > 0 && lastPass >= 3 && fl90::spProbeEnv() && fl90::spReuse()) ? 1 : 2;     // (AF3_FL_SP_PROBE)
        fl90::SP_PROBE_PASS = !wantTT && spGatePass == 1 && pass == 0;
        const int spGateEff = (spGateCheckPass >= 0) ? spGateCheckPass : spGatePass + spLo;
        if (!wantTT && pass >= spGateEff && spGateArmed) {
          spGateArmed = false;
          const float kept = fl90::spGateKept(t.n);
          spGateDense = kept >= (float)spGate;
          if (getenv("AF3_FL_SP_TRACE") && atoi(getenv("AF3_FL_SP_TRACE"))) fprintf(stderr, "[FL_SP_GATE] n=%d first selection keeps %.1f pct -> %s\n", t.n, kept, spGateDense ? "dense" : "sparse");
        }
        const bool wantSp = spEligible && pass >= spLo && !wantTK && !wantTT && !(pass >= spGateEff && spGateDense) && ((spPassesSet || spMode == 2) ? (spHi > 0 && pass < spHi)
                                                                                   : ((hiEff > cr.first) ? wantC : (spHi > 0 && pass < spHi)));
        wantSpReuse = wantSp && fl90::spReuse();
        const uint32_t spSelMask = fl90::spSelEnv(fp8TriHopper(), t.n);
        wantSpSel = !wantSpReuse || spNeedResel || (((spSelMask >> std::min(spPassIdx, 31)) & 1u) != 0u);
        if (wantSp && wantSpSel) spNeedResel = false;
        if (wantSpReuse && wantSpSel) {
          for (int q = pass, idx = spPassIdx; q < spHi; ++q, ++idx)
            if ((q == pass) || (((spSelMask >> std::min(idx, 31)) & 1u) != 0u)) ++remSpSel;
        }
        fl90::SPARSE_SELECT_PASS = wantSpSel;
        fl90::sprint::currentPass = pass;
        fl90::SP_REM_SEL = (wantSpReuse && wantSpSel) ? remSpSel : 0;     // (fable #1269)
        if (trunkTomaTraceOn()) {
          if (wantTT) appendPass(ttPassLog, pass);
          else if (wantSp && wantSpSel) appendPass(spSelLog, pass);
          else if (wantSp) appendPass(spReuseLog, pass);
          else appendPass(densePassLog, pass);
        }
        if (pass == 0) {
          lfmath::TRUNK_COARSE = wantC;
          fl90::TRI_KEY_PASS = wantTK;
          fl90::SPARSE_PASS = wantSp;
          TRUNK_TOMA_PASS = wantTT;
          TRUNK_TOMA_PHASE = wantTTPh;
          tci8::setPaused(wantTT);
        } else if (wantC != lfmath::TRUNK_COARSE || wantTK != fl90::TRI_KEY_PASS || wantSp != fl90::SPARSE_PASS ||
                   wantTT != TRUNK_TOMA_PASS || (wantTT && wantTTPh != TRUNK_TOMA_PHASE)) {
          if (rollLook && pass >= 2 && trunkRedo < 2 && !pvRedo && trunkRedoAllowed() && fl90::pvRollHit(pass - 2)) {
            CK(cudaDeviceSynchronize());
            destroyTrunkGraphs();
            triP8EndFold(); (void)fl90::pvTrunkOverflowed();
            const bool smaller = !trunkRedo && kshiftDrop && gout90::kShiftBigWindow(t.n);
            startTrunkRedo("a later pass of the trunk", smaller ? 1 : 2);
            lfmath::TRUNK_COARSE = false; fl90::TRI_KEY_PASS = false; fl90::SPARSE_PASS = false; TRUNK_TOMA_PASS = false; TRUNK_TOMA_PHASE = 0; tci8::setPaused(false); goto trunkAgain;
          }
          const bool prevSp = fl90::SPARSE_PASS;
          const bool prevTT = TRUNK_TOMA_PASS;
          const int prevTTPh = TRUNK_TOMA_PHASE;
          const bool ttPhaseOnlyFlip = (prevTT && wantTT && prevTTPh != wantTTPh && wantC == lfmath::TRUNK_COARSE && wantTK == fl90::TRI_KEY_PASS && wantSp == fl90::SPARSE_PASS);
          if (!ttPhaseOnlyFlip) destroyTrunkGraphs();
          lfmath::TRUNK_COARSE = wantC;
          fl90::TRI_KEY_PASS = wantTK;
          fl90::SPARSE_PASS = wantSp;
          TRUNK_TOMA_PASS = wantTT;
          TRUNK_TOMA_PHASE = wantTTPh;
          tci8::setPaused(wantTT);
          if (prevTT != wantTT) {
            recycledEagerly = false;
            if (prevTT && !wantTT) { fl90::spFoldReset(); spNeedResel = true; }
            geomEnter(t.n);
          } else if (ttPhaseOnlyFlip) {
            geomEnter(t.n);
          } else if (!wantC && !wantTK && !wantSp && trunkCoarseLateEager() && (lastPass - pass + 1) <= 3) {
            skipLateGraph = true;
          } else if (fp8TriHopper() || trunkCoarseWeightsDiffer() || (wantSp && !prevSp)) {
            recycledEagerly = false;
          }
        }
      }
      // 🔴 THE PASS COUNTER FROM THE LOOP, NOT FROM embed(): embed() advances t.pass on the host, and a replayed graph runs
      // no host code - so from the second replay on every pass drew the CAPTURED pass's rows again (passes 4-9 of a
      // 10-pass fold all read pass 3's 1,280 rows). Every fold that recycles through the graph (>= 7 recycles or >= 200
      // tokens) lost its later passes' fresh MSA draws; against genuine OpenDDE on CASP17 30zr seed 106 (same draws,
      // fp32) the trunk was 1e-6 through pass 4 and 7.5e-2 at pass 5 (2026-12-05)
      t.pass = pass;
      t.S = t.Sfull;
      const bool msaLateNormal = fast && !trunkRedo && !pvRedo && !zWide && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      {
        const bool wantMsaLate = msaLate::wantPass(t, pass, msaLateNormal);
        msaLate::configure(t, pass, msaLateNormal);
        if (wantMsaLate && t.msaLateS < t.Sfull && !msaLateLogged) {
          printf("trunk: late MSA reduction active (--approx=3): pass %d..%d using %d/%d rows (keep %d)\n",
                 pass, lastPass, t.msaLateS, t.Sfull, t.msaLateKeep);
          msaLateLogged = true;
        }
        if (pass == 0) {
          msaLateNow = wantMsaLate;
        } else if (wantMsaLate != msaLateNow) {
          destroyTrunkGraphs();
          msaLateNow = wantMsaLate;
          if (t.msaLateS < 256) recycledEagerly = false;
        }
      }
      opm0::pass(t, pass, lastPass);    // (fable #894: a first pass forgets an earlier run's kept update; the last pass keeps none)
      drawMsa(t);                   // (this pass's MSA rows, before - never inside - the captured graph)
      triP8OnPass(pass);
      if (pass == 0) {
        // (Fable's CAP1: pass 0 sizes every scratch buffer the recycle passes ask for - nothing grew inside the capture at any
        // Bench7 length, both precisions - so pass 1 is the captured one and takes the captured passes' forms (the single track
        // forked) with no EAGER launch on the second stream, which is what slows the diffusion's graph steps (C86). NOT a
        // guarantee: sizeScratchForCapture pre-sizes only what pass 0 asked for, and a larger ask first made inside the capture
        // still exits (common.cuh) - the evidence is that nothing grew at any Bench7 length, both precisions, on GH200 and SXM.
        // GH200 800 8b -8.3 ms, 200 16b -2.0; SXM 16b 600 -3.6, 800 -3.7. With ST_EAGER on the same bytes (pass 1 forked
        // either way). AF3_CAP1=0: off)
        static const bool cap1 = !(getenv("AF3_CAP1") && !atoi(getenv("AF3_CAP1")));
        if (cap1) SCRATCH_ASKED.clear();
        // (#848: AF3_PV_BLK=<block>, -1 off. A job with a non-standard token, first attempt of the trunk only)
        static const int blkEnv = getenv("AF3_PV_BLK") ? atoi(getenv("AF3_PV_BLK")) : 17;
        fl90::PV_BLK_REDONE = fl90::PV_BLK_SAFE >= 0;     // (an earlier seed's hit: the block starts in the safe forms, no look)
        fl90::PV_BLK_LOOK = (fl90::PV_BLK_SAFE < 0 && lookTok && fast && earlyLook && !trunkRedo && !pvRedo && trunkRedoAllowed()) ? blkEnv : -1;
        fl90::spPassReset();
        if (fast) runTrunk<half>(t, trunkOracle ? seam : none); else runTrunk<float>(t, trunkOracle ? seam : none);
        fl90::PV_BLK_LOOK = -1;
        static const bool blkSafe = !(getenv("AF3_PV_BLK_SAFE") && !atoi(getenv("AF3_PV_BLK_SAFE")));     // (#858)
        if (blkSafe && fl90::PV_BLK_REDONE) fl90::PV_BLK_SAFE = blkEnv;
        if (cap1) recycledEagerly = true;
        // (Fable: the cell that trips it, a dinucleotide's ligand atom pair, is out of range in pass 0 only: the later passes go back to the
        // fast forms, and pass 1 runs eagerly, since pass 0 sized the safe forms' scratch and not theirs. A later hit: level 2, below)
        if (trunkRedo == 1 && !pvRedo) { fl90::PV_HACC_OFF = false; recycledEagerly = false; }
        if (earlyLook && !trunkRedo) fl90::pvPeekAsync();   // (the flag's copy, read before the first replay below: the capture hides the wait)
        if (spGate > 0 && fl90::SPARSE_PASS && lastPass >= 3) spGateArmed = fl90::spGateCopy(t.n);
        if (fl90::SPARSE_PASS) ++spPassIdx;
        if (trunkTomaTraceOn() && trunkTomaPassesEnv() > 0) {
          fprintf(stderr, "[TRUNK_TOMA_PASS] pass=0 tt=0 ph=0 nm=%d mode=eager capSplit=0 tci8_paused=0\n", t.n);
        }
        afterPass(pass); if (converged(pass)) break; continue;
      }
      // (capturing and instantiating costs ~15 ms and a replayed pass saves ~2 ms at 68 tokens, more
      // as the launches grow: a first fold breaks even at 7 recycles there - AF3's 10 gain 6 ms - and
      // at 3 from ~200 tokens, so the graph is taken where it measured a gain)
      // ...and not where a pass gives its stages' scratch back (runTrunk, shortPair), which a capture
      // cannot do
      // (several GPUs on a sharded pair: the pass captured too - its fences count their generations on the device - where
      // the ranks have a GPU each; a rank's kernels are an eighth as long, so the launches are a larger share)
      const bool shardGraph = sharded(t);
      const bool useTTGraph = TRUNK_TOMA_PASS;
      const int ttSlot = TRUNK_TOMA_PHASE & 1;
      // Only capture/replay a coarse TT graph when every coarse pass shares one nm (different staggered nm0 != nm1
      // alias padded pair/triangle scratch planes whose tail zeroing happens host-side on geomEnter/zeroedGt).
      const bool ttCanGraph = !TRUNK_TOMA_PLAN.staggerReady || (TRUNK_TOMA_PLAN.ph[0].nm == TRUNK_TOMA_PLAN.ph[1].nm);
      const bool useReuseGraph = !useTTGraph && wantSpReuse && !wantSpSel;
      const bool orbitReuse = useReuseGraph && ((fl90::splist::orbit::enabled() && fp8TriHopper()) ||
                                                (fl90::splist::orbit::enabled16() && !fp8TriHopper()));
      if (orbitReuse && fl90::splist::DIRTY) fl90::splist::orbit::st.stale = true;
      if (useReuseGraph) fl90::splist::plan(); else if (wantSpReuse) fl90::splist::DIRTY = true;     // (AF3_FL_SP_LIST: the masks are known, the stream is not captured yet)
      cudaGraphExec_t& activeGraph = useTTGraph ? ttGraph[ttSlot] : (useReuseGraph ? trunkGraphSpReuse : trunkGraph);
      // (nor protenix's: its MSA's row count and its dropout's key change pass to pass, which a replayed graph would fix)
      if (skipLateGraph || !(GRAPHS || shardGraph) || STAGES || !(lastPass >= 7 || t.n >= 200) || shortPair((size_t)t.n * t.n, t.C) || t.native || t.mcOn ||
          // (fable #727, AF3_TC_I8: pass measPass measures the int8 contraction's ranges on the e4m3 forms, so it runs eagerly and measPass+1 -
          // the first int8 pass - is the captured one. Measured with AF3_CAPAT on C218: capture at 2 instead of 1 is level at 1,000)
          (!activeGraph && pass == tci8::measPass() && tci8::measuring()) ||
          (!activeGraph && useTTGraph && (!ttCanGraph || !ttSized[ttSlot] || remTTPhase <= 1)) ||
          (!activeGraph && !useTTGraph && wantSpReuse && wantSpSel && remSpSel <= 1) ||
          (!useTTGraph && fl90::spNrLastEnv(fp8TriHopper()) > 0 && wantSpReuse && wantSpSel && remSpSel <= 1) ||     // (#1269: its launch arguments are its own)
          (!useTTGraph && !fp8TriHopper() && fl90::spLate16Env() == 3 && t.n >= fl90::spLate16MinNEnv() && wantSpReuse && wantSpSel) ||
          (!useTTGraph && fp8TriHopper() && fl90::spLate8Env() == 3 && t.n >= fl90::spLate8MinNEnv() && wantSpReuse && wantSpSel) ||
          (!activeGraph && !useTTGraph && wantSpReuse && !wantSpSel && pass + 1 >= spHi) ||
          (!activeGraph && pass == 1 && pass + 1 <= lastPass && msaLate::wantPass(t, pass + 1, msaLateNormal) != msaLateNow) ||
          (!activeGraph && pass == lastPass && (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 2 || fl90::spModeEnv() == 9) && fast && hopperKernels() && lfmath::allowApprox2() && spAllowedByMode && fl90::spLenOk(t.n, fp8TriHopper()) && recycleTolerance <= 0) ||
          (!activeGraph && ((!useTTGraph && !recycledEagerly) || graphRefused || (graphRefused = !sizeScratchForCapture())))) {
        if (!useTTGraph || (!ttSized[0] && !ttSized[1])) SCRATCH_ASKED.clear();
        if (trunkTomaTraceOn() && trunkTomaPassesEnv() > 0) {
          const int curNm = useTTGraph ? TRUNK_TOMA_PLAN.ph[ttSlot].nm : t.n;
          fprintf(stderr, "[TRUNK_TOMA_PASS] pass=%d tt=%d ph=%d nm=%d mode=eager capSplit=0 tci8_paused=%d\n",
                  pass, (int)useTTGraph, ttSlot, curNm, (int)tci8::st().paused);
        }
        recyclePass();
        if (useTTGraph) ttSized[ttSlot] = true; else recycledEagerly = true;
        // (Fable, y663 kras5 16a2: a job can hit in pass 1 too, after the safe pass 0; found here, not after the last pass)
        if (pass == 1 && pass < lastPass && earlyLook && trunkRedo == 1 && !pvRedo) fl90::pvPeekAsync();
        if (rollLook && pass >= 2 && skipLateGraph) fl90::pvRollArm(pass);
        if (ttCanTry && spPassIdx == 0 && spGate > 0 && fl90::SPARSE_PASS && (lastPass - pass) >= 3) {     // (port: only a fold that may merge re-arms the gate here)
          spGateArmed = fl90::spGateCopy(t.n);
          spGateCheckPass = pass + 2;
        }
        if (fl90::SPARSE_PASS) ++spPassIdx;
        afterPass(pass); if (converged(pass)) break; continue;
      }
      bool justCaptured = false;
      int usedCapSplit = 0;
      if (!activeGraph) {
        // (default: short folds only - q534 / q535, C189 GH200 R10, bytes equal everywhere: 200 8a2 trunk -2.4 ms, 160 -3.0, 200 16a2
        // and 400 / 600 level, 1400 8a2 -1.9, 1400 16a2 +5.3 (4/4): the pass's GPU work hides the capture there. AF3_CAPSPLIT=k forces
        // the cut at the k-th forked block, 0 = one graph)
        static const int capSplitEnv = getenv("AF3_CAPSPLIT") ? atoi(getenv("AF3_CAPSPLIT")) : -1;
        // (ChatGPT: part A's exec stays live while part B instantiates, so near the card's limit A could fit and A + B not - and
        // half a pass cannot be redone. The split is taken only with 1 GiB free; the whole-pass graph keeps its eager fallback)
        const int capSplit = [&] {
          if (useReuseGraph || useTTGraph) return 0;
          const int k = capSplitEnv >= 0 ? capSplitEnv : t.n <= 320 ? 24 : 0;
          if (k <= 0) return 0;
          size_t fr = 0, tot = 0;
          return cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr >= ((size_t)1 << 30) ? k : 0;
        }();
        usedCapSplit = capSplit;
        cudaGraph_t g;
        CAP_SPLIT_AT = shardGraph ? -1 : capSplit; CAP_SPLIT_CNT = 0; CAP_SPLIT_A = nullptr; CAP_SPLIT_FAIL = false;
        if (orbitReuse) fl90::splist::orbit::begin(t.n, !fp8TriHopper());
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        recyclePass();
        CK(cudaStreamEndCapture(STREAM, &g));
        if (orbitReuse) fl90::splist::orbit::finish();
        CAP_SPLIT_AT = -1;
        if (!useReuseGraph && !useTTGraph) trunkGraphA = CAP_SPLIT_A;
        const cudaError_t made = CAP_SPLIT_FAIL ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&activeGraph, g, 0);
        CK(cudaGraphDestroy(g));
        if (made == cudaErrorMemoryAllocation && !useReuseGraph && !useTTGraph && trunkGraphA) {     // (q534: part A already ran - cannot redo half a pass)
          fprintf(stderr, "AF3_CAPSPLIT: part B of the trunk graph did not fit\n"); lfExit(1);
        }
        if (made == cudaErrorMemoryAllocation && !shardGraph) {     // (room for the pass's buffers, but not for its graph too)
          cudaGetLastError(); activeGraph = nullptr; graphRefused = true;
          t.pass = pass;     // (the capture advanced it, and ran nothing)
          recyclePass(); if (fl90::SPARSE_PASS) ++spPassIdx; afterPass(pass); if (converged(pass)) break; continue;
        }
        CK(made);
        justCaptured = true;
        if (capSplitEnv > 0) fprintf(stderr, "AF3_CAPSPLIT %d: trunk graph in %d part(s)\n", capSplit, trunkGraphA ? 2 : 1);
      }
      if (justCaptured && earlyLook && trunkRedo < 2 && !pvRedo && trunkRedoAllowed() && fl90::pvPeekHit()) {   // (pass 0 overflowed: only it is thrown away)
        CK(cudaDeviceSynchronize());
        destroyTrunkGraphs();
        triP8EndFold(); (void)fl90::pvTrunkOverflowed();
        if (trunkRedo) startTrunkRedo("the trunk's second pass", 2); else startTrunkRedo("the trunk's first pass", 1);
        lfmath::TRUNK_COARSE = false; fl90::TRI_KEY_PASS = false; fl90::SPARSE_PASS = false; TRUNK_TOMA_PASS = false; TRUNK_TOMA_PHASE = 0; tci8::setPaused(false); goto trunkAgain;
      }
      if (rollLook && trunkRedo < 2 && !pvRedo && trunkRedoAllowed() && fl90::pvRollHit(pass - 2)) {   // (#836: a later pass overflowed)
        CK(cudaDeviceSynchronize());
        destroyTrunkGraphs();
        triP8EndFold(); (void)fl90::pvTrunkOverflowed();
        const bool smaller = !trunkRedo && kshiftDrop && gout90::kShiftBigWindow(t.n);
        startTrunkRedo("a later pass of the trunk", smaller ? 1 : 2);
        lfmath::TRUNK_COARSE = false; fl90::TRI_KEY_PASS = false; fl90::SPARSE_PASS = false; TRUNK_TOMA_PASS = false; TRUNK_TOMA_PHASE = 0; tci8::setPaused(false); goto trunkAgain;
      }
      if (trunkTomaTraceOn() && trunkTomaPassesEnv() > 0) {
        const int curNm = useTTGraph ? TRUNK_TOMA_PLAN.ph[ttSlot].nm : t.n;
        const bool hasSplitA = (!useReuseGraph && !useTTGraph && trunkGraphA != nullptr);
        fprintf(stderr, "[TRUNK_TOMA_PASS] pass=%d tt=%d ph=%d nm=%d mode=%s capSplit=%d hasA=%d tci8_paused=%d\n",
                pass, (int)useTTGraph, ttSlot, curNm, justCaptured ? "capture" : "replay", usedCapSplit, (int)hasSplitA, (int)tci8::st().paused);
      }
      if (!useReuseGraph && !useTTGraph && trunkGraphA && !justCaptured) CK(cudaGraphLaunch(trunkGraphA, STREAM));
      if (orbitReuse) fl90::splist::orbit::publish(t.n, pass);
      CK(cudaGraphLaunch(activeGraph, STREAM));
      if (rollLook) fl90::pvRollArm(pass);
      if (fl90::SPARSE_PASS) ++spPassIdx;
      afterPass(pass); if (converged(pass)) break;
    }
    lfmath::TRUNK_COARSE = false;
    fl90::TRI_KEY_PASS = false;
    fl90::SPARSE_PASS = false;
    TRUNK_TOMA_PASS = false;
    TRUNK_TOMA_PHASE = 0;
    tci8::setPaused(false);
    if (trunkTomaTraceOn() && trunkTomaPassesEnv() > 0) {
      fprintf(stderr, "[TRUNK_TOMA_SUMMARY] n=%d nm=%d/%d pick=%d ready=%d reason=%s anchors=%d nProtEnt=%d nProtCh=%d tt=[%s] sp_sel=[%s] sp_reuse=[%s] dense=[%s]\n",
              t.n, TRUNK_TOMA_PLAN.ph[0].nm, TRUNK_TOMA_PLAN.staggerReady ? TRUNK_TOMA_PLAN.ph[1].nm : TRUNK_TOMA_PLAN.ph[0].nm,
              TRUNK_TOMA_PLAN.pickMode, (int)TRUNK_TOMA_PLAN.ready, TRUNK_TOMA_PLAN.reason.c_str(), TRUNK_TOMA_PLAN.nAnchors,
              TRUNK_TOMA_PLAN.nProtEnt, TRUNK_TOMA_PLAN.nProtChains,
              ttPassLog.c_str(), spSelLog.c_str(), spReuseLog.c_str(), densePassLog.c_str());
    }
    TRUNK_TOMA_PLAN = TrunkTomaPlan{};
    fl90::SPARSE_TRUNK_PASSES = spPassIdx;
    fl90::SPARSE_TRUNK_TOTAL = lastPass + 1;
    if (spPassIdx > 0) fl90::SPARSE_TRUNK_REASON = "active";
    else if (!spAllowedByMode) fl90::SPARSE_TRUNK_REASON = (lfmath::SPATT_THIN ? "msa_support" : "no_spatt_flag");
    else if (!(fl90::spModeEnvRaw() == 1 || fl90::spModeEnvRaw() == 2 || fl90::spModeEnvRaw() == 9)) fl90::SPARSE_TRUNK_REASON = "sp_mode_off";
    else if (!fl90::spLenOk(t.n, fp8TriHopper())) fl90::SPARSE_TRUNK_REASON = "len_out_of_range";
    else if (trunkRedo || pvRedo || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) fl90::SPARSE_TRUNK_REASON = "pv_hacc_off";
    else if (lastPass == 0) fl90::SPARSE_TRUNK_REASON = "recycles_0";
    else fl90::SPARSE_TRUNK_REASON = "ineligible";
    if (fl90::TRI_KEY_PLAN.ready && getenv("AF3_TRIA_TRACE") && atoi(getenv("AF3_TRIA_TRACE"))) {
      fprintf(stderr, "[TRIA_TRACE] n=%d km=%d kg=%d calls=%u\n", fl90::TRI_KEY_PLAN.n, fl90::TRI_KEY_PLAN.km, fl90::TRI_KEY_PLAN.kg, fl90::TRI_KEY_CALLS);
    }
    if ((fl90::SPARSE_CALLS || fl90::SPARSE_DENSE_CALLS) && getenv("AF3_FL_SP_TRACE") && atoi(getenv("AF3_FL_SP_TRACE"))) {
      const int spTr = atoi(getenv("AF3_FL_SP_TRACE"));
      fprintf(stderr, "[FL_SP_TRACE] n=%d mode=%d lm64_cfg=%d calls=%u lm64=%u lm64_qkvg=%u plain_sparse=%u dense=%u\n",
              t.n, fl90::spModeEnv(), fl90::spLm64Env(),
              fl90::SPARSE_CALLS, fl90::SPARSE_LM64_CALLS, fl90::SPARSE_LM64_QKVG_CALLS, fl90::SPARSE_PLAIN_CALLS, fl90::SPARSE_DENSE_CALLS);
#if LF_FL_SP_DYN
      fprintf(stderr, "[FL_SP_DYN_TRACE] dyn_launches=%u list_hits=%u\n",
              fl90::SP_DYN_LAUNCHES, fl90::SP_LIST_HITS);
#endif
      const uint32_t* spTraceBuf = fl90::spReuse() ? ((fl90::SP_SLOT >= 0) ? fl90::spCurDev() : nullptr) : fl90::spBufDev();
      if (spTr >= 2 && fl90::SPARSE_CALLS && spTraceBuf) {
        uint32_t hHdr[16] = {};
        CK(cudaStreamSynchronize(STREAM));
        CK(cudaMemcpy(hHdr, spTraceBuf, sizeof(hHdr), cudaMemcpyDeviceToHost));
        const uint32_t tilesT = hHdr[2] <= 32u ? hHdr[2] : 32u;
        const uint32_t nRg = (hHdr[0] == 2u) ? (uint32_t)((t.n + 3) / 4) : 1u;
        std::vector<uint32_t> hSp(16u + (size_t)nRg * 4u * 32u, 0u);
        CK(cudaMemcpy(hSp.data(), spTraceBuf, hSp.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const uint32_t fullMT = (tilesT >= 32u) ? 0xffffffffu : ((1u << tilesT) - 1u);
        unsigned long long popSum = 0, skipCnt = 0;
        for (uint32_t rg = 0; rg < nRg; ++rg)
          for (uint32_t hh = 0; hh < 4u; ++hh)
            for (uint32_t qq = 0; qq < tilesT; ++qq) {
              const uint32_t w = hSp[16u + (rg * 4u + hh) * 32u + qq];
              popSum += (unsigned)__builtin_popcount(w);
              if ((w & fullMT) != fullMT) ++skipCnt;
            }
        const double den = tilesT ? (double)nRg * 4.0 * (double)tilesT : 1.0;
        const double avgKeep = tilesT ? (double)popSum / den : 0.0;
        const double skipPct = tilesT ? (double)skipCnt * 100.0 / den : 0.0;
        fprintf(stderr, "[FL_SP_MASK] n=%d hdr=%u,%u,%u,%u,%u lm=%u rg=%u avgKeep=%.2f/%u skip=%.1f%% h0q0=%08x h0qL=%08x\n",
                t.n, hSp[0], hSp[1], hSp[2], hSp[3], hSp[4], hSp[6], nRg, avgKeep, tilesT, skipPct,
                hSp[16], tilesT ? hSp[16u + tilesT - 1u] : 0u);
        if (spTr >= 3) {
          for (uint32_t hh = 0; hh < 4u; ++hh) {
            fprintf(stderr, "[FL_SP_WORDS] h=%u", hh);
            for (uint32_t qq = 0; qq < tilesT; ++qq) fprintf(stderr, " %08x", hSp[16u + hh * 32u + qq]);
            fprintf(stderr, "\n");
          }
        }
      }
    }
    fl90::TRI_KEY_PLAN.ready = false;
    fl90::TRI_KEY_PLAN.fusedReady = false;
    triP8EndFold();
    destroyTrunkGraphs();
    // (trunklook above: the two looks below copied behind the trunk and read after the preparation is queued)
    const bool lookLater = (HOST_GAP & 1) && mg::WORLD == 1 && !sharded(t) && framesDir.empty() && !shortPair(pairs, t.C) && !fl90::V8T_MISS &&
                           !saveEmbeddings && !saveDistogram && !STAGES && !M.flag("trunk.dialect.structuralTokens") &&
                           !(M.has("diffusion.conditioning.pairChannels") && shortPair(pairs, (int)M.meta("diffusion.conditioning.pairChannels")));
    bool lookPv = false, lookNf = false;
    if (lookLater) {
      lookPv = trunkRedo < 2 && !pvRedo && trunkRedoAllowed() && fl90::PV_HACC_USED && !fl90::PV_HACC_OFF;
      lookNf = zs::F16 && !BF16_PAIR && t.p16;
      trunklook::arm(t.pair, pairs * t.C, lookPv, lookNf);
    } else {
    CK(cudaDeviceSynchronize());
    // (claude, 2026-12-20) A TRUNK THAT OVERFLOWED IS RUN AGAIN AT ONCE, ALONE: the flag is read here as well as at the
    // group's end, and a hit runs only the trunk again (FP32 accumulators and native math, from zero recycled state, its
    // own capture), then gives the diffusion and the head their half-accumulator forms back - their own overflow is still
    // the group's check below, which runs the whole group again as before. Before this a trunk hit was found only after
    // the diffusion and the head had run on the thrown-away trunk, and the second run's diffusion took the FP32 forms
    // too: Fable's two-chain 1,400 input, 12 samples, 33 s fold -> 58 s. AF3_PV_TRUNK_REDO=0: the group check only
    {
      if (trunkRedo < 2 && !pvRedo && trunkRedoAllowed() && fl90::pvTrunkOverflowed()) {
        // (#836: a later pass overflowed under the large K shift: once more with the small one in the half forms, then the FP32 trunk)
        const bool smaller = !trunkRedo && kshiftDrop && gout90::kShiftBigWindow(t.n);
        startTrunkRedo("the trunk", smaller ? 1 : 2); goto trunkAgain;
      }
      // (#875: an f16 pair is looked at itself, once a trunk: the flag above says an accumulator's overflow, and nothing in the trunk reads
      // the last block's stores. An inf stays in its cell as inf or NaN through every later update and pass. Not a slab's rows)
      if (zs::F16 && !BF16_PAIR && t.p16 && !sharded(t) && pairNonfinite(t.pair, pairs * t.C)) {
        const bool room = mg::WORLD == 1 && framesDir.empty() && !shortPair(pairs, t.C);
        fprintf(stderr, "%s: seed %llu: the pair left f16's range%s\n", room ? "warning" : "Error", (unsigned long long)seedGroups[gi][0],
                room ? "; running the trunk again with an f32 pair" : ", and there is no room (or no single GPU) for an f32 one");
        if (!room) lfExit(1);
        trunkThrownMs += ms(f0, clock()); ++pvRedone;
        zWide = true; fl90::PV_HACC_OFF = true;
        if (!pvRedo && !groupHold) trunkRedo = 2;
        lfmath::TRUNK_COARSE = false; goto trunkAgain;
      }
    }
    }
    {
      if (trunkRedo && !pvRedo) fl90::PV_HACC_OFF = false;
      fl90::PV_TRUNK_REDONE = (trunkRedo || fl90::PV_BLK_REDONE) && !pvRedo;      // (#848: a repeated block too, the diffusion keeps the form it had)
    }
    // the trunk's scratch, given back where its MSA outweighs the pair: chai-1 reads its whole alignment (up to 16,384
    // rows), and on CASP17 12er (947 tokens, 10,000 rows) the trunk's 32.75 GB of MSA-sized scratch, taken while the
    // card had the room, left the distogram's contacts 0.27 GB short on a 40 GB A100 (pairToF32 releases it only for
    // a pair near the card's limit); the next trunk sizes its own again
    if ((size_t)t.S * t.n > pairs) { if (lookLater) trunklook::releaseScratchOrdered(); else releaseScratch(); }
    if (mg::WORLD > 1 && !sharded(t) && !repl) {   // the trunk done on every rank: the others leave, rank 0 folds on alone
      mg::SPLIT = nullptr;
      mg::barrier();
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
    }
    opm0::report(t, passesRun);        // (fable #894, AF3_OPM0_HOIST=2: block 0's form in each pass)
    memReport("trunk: passes done");
    // 🔴 THE PAIR STAYS bf16 PAST THE TRUNK on a card short of room, where every reader after it takes bf16 rows
    // (the distogram's contacts, the streamed diffusion preparation, the confidence head): the f32 pair it was widened
    // into was the fold's largest tensor past the trunk - 18.4 GB at 6,000 tokens, 51 at 10,000 - and the widening
    // held both at once. Not for OpenDDE (its expander reads f32), nor --save-embeddings
    if (sharded(t)) {     // what only the trunk read, given back before the diffusion: z^T, the template stack's slabs, the
                          // exchange buffers, the MSA (the slab itself the diffusion reads, and rank 0 gathers after it)
      mg::release({ "sh.zT", "sh.tz", "sh.bmine", "sh.bg", "sh.bias", "sh.st.o", "trunk.msa",
                    "sh.ta", "sh.tb", "sh.tp" });     // (the channel-split triangle's: 9.9 GB a rank at 10,127 tokens on 8)
      t.zTS = nullptr; t.msa = nullptr;
    }
    // ...and where the whole fold fits one GPU, every rank gathers the whole pair and runs the diffusion alone - the same
    // fold on each, nothing exchanged, its steps' graphs on - then frees it and takes its rows of the confidence head
    // (the sharded diffusion meets at every block of every step: at 988 tokens on 8 x A100 158 ms became 2.0 s)
    int keptLo = -1, keptRows = 0;
    // (the whole pair on every rank, PUSHED: each rank its rows into every other's - pulled, a peer's memory read
    // through a PCIe host bridge, 2.25 GB a rank at 2,964 tokens ran at under a GB/s)
    auto gatherWhole = [&]() -> float* {
      const size_t row = (size_t)t.n * t.C * 2;
      mg::Shared& wS = mg::shared("sh.whole", (size_t)t.n * row);
      const int lo = t.shardLo >= 0 ? t.shardLo : keptLo, rows = t.shardLo >= 0 ? t.shardRows : keptRows;
      if (rows) CK(cudaMemcpyAsync((char*)wS.local + (size_t)lo * row, t.zS->local, (size_t)rows * row, cudaMemcpyDeviceToDevice, STREAM));
      mg::allGather(wS, (size_t)lo * row, (size_t)rows * row);
      return (float*)wS.local;
    };
    if (sharded(t) && oneCardPast) {
      // (copied out of the shared buffer, which goes at once: the pair is widened and freed as a one-GPU pair is)
      float* whole = reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)t.n * t.n * t.C));
      CK(cudaMemcpyAsync(whole, gatherWhole(), (size_t)t.n * t.n * t.C * 2, cudaMemcpyDeviceToDevice, STREAM));
      mg::release({ "sh.whole" });
      keptLo = t.shardLo; keptRows = t.shardRows;
      t.pair = whole; t.shardLo = -1; t.shardRows = 0;        // (the whole pair's view; the slab stays in t.zS)
      GRAPHS = true;
    }
    TRUNK_PAIR16 = t.p16 && !saveEmbeddings && (pairStays16(t.n, t.C, fast, keep16) || sharded(t));
    if (sharded(t) && (saveEmbeddings || saveDistogram)) { fprintf(stderr, "a sharded pair: no --save-embeddings or --save-distogram yet\n"); return 1; }
    if (!TRUNK_PAIR16) pairToF32(t);  // (a bf16 trunk's pair, for the heads, the sampler and the confidence head)
    else if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); t.prevPair = nullptr; ++MEM_GEN; }   // (pairToF32's other half)
    releaseConcatCopies(); memReport("trunk");
    auto f1 = clock();
    if (STAGES) {     // the trunk's stages, then the diffusion's below
      double total = 0; for (auto& [k, v] : STAGE_MS) total += v;
      printf("trunk stages:\n");
      for (auto& [k, v] : STAGE_MS) printf("  %-16s %9.1f ms  %4.1f%%\n", k.c_str(), v, 100 * v / total);
      STAGE_MS.clear();
    }
    // the distogram's contact probabilities, for the confidences file (off the residue batch)
    // (a sharded pair: after the diffusion, once rank 0 holds the whole pair)
    // (out == "/dev/null": no confidences file is written unless many samples write their own)
    const bool needContact = out != "/dev/null";
    static const bool contactOnce = !(getenv("AF3_CONTACT_ONCE") && !atoi(getenv("AF3_CONTACT_ONCE")));
    struct ContactReady {
      std::vector<float> contact;
      std::string text;
      std::vector<double> maxContact;
    };
    static LF_TLS ContactAsyncBuf contactAsyncBuf;
    static LF_TLS bool contactAsyncHooked = false;
    if (!contactAsyncHooked) {
      FORGET_HOOKS.push_back([] {
        if (contactAsyncBuf.recorded && contactAsyncBuf.ev) CK(cudaEventSynchronize(contactAsyncBuf.ev));
        if (contactAsyncBuf.pin) { CK(cudaFreeHost(contactAsyncBuf.pin)); contactAsyncBuf.pin = nullptr; contactAsyncBuf.cap = 0; }
        if (contactAsyncBuf.ev) { CK(cudaEventDestroy(contactAsyncBuf.ev)); contactAsyncBuf.ev = nullptr; }
        contactAsyncBuf.recorded = false;
      });
      contactAsyncHooked = true;
    }
    // (--host-gap bit 4: the worker that waits for the contacts' copy sleeps on it instead of polling a CPU)
    if ((HOST_GAP & 4) && !contactAsyncBuf.ev) CK(cudaEventCreateWithFlags(&contactAsyncBuf.ev, cudaEventDisableTiming | cudaEventBlockingSync));
    std::vector<float> contact;
    std::shared_future<ContactReady> contactFuture;
    matrixjson::WaitAll contactWait(contactFuture);     // (a pool task does not wait in its future's destructor - this does)
    bool contactAsyncStarted = false;
    if (!sharded(t) && needContact) {
      size_t cPairs = 0;
      if (contactOnce && !M.flag("trunk.dialect.structuralTokens") && contactProbabilitiesAsync(t, contactAsyncBuf, cPairs)) {
        contactAsyncStarted = true;
        const bool wantMany = seedList.size() > 1 || samples > 1;
        const int nTok = t.n;
        const int* asymPtr = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
        const int* resPtr = M.i("batch.residueIndex");
        const float* seqPtr = M.f("batch.seqMask");
        auto contactTask = [cPairs, wantMany, nTok, asymPtr, resPtr, seqPtr]() {
          CK(cudaEventSynchronize(contactAsyncBuf.ev));
          ContactReady cr;
          cr.contact.assign(contactAsyncBuf.pin, contactAsyncBuf.pin + cPairs);
          if (wantMany && !cr.contact.empty()) {
            cr.text = renderMatrix2(cr.contact, nTok);
            const ptm::Layout L = ptm::layout(asymPtr, seqPtr, nTok);
            const int nc = L.nc();
            cr.maxContact.assign((size_t)nc * nc, -1);
            for (int i = 0; i < nTok; ++i) for (int j = i + 1; j < nTok; ++j) {
              int a = L.of[i], b = L.of[j];
              if (a < 0 || b < 0 || (a == b && std::abs(resPtr[i] - resPtr[j]) <= 6)) continue;
              double v = cr.contact[(size_t)i * nTok + j];
              if (v > cr.maxContact[(size_t)a * nc + b]) cr.maxContact[(size_t)a * nc + b] = cr.maxContact[(size_t)b * nc + a] = v;
            }
          }
          return cr;
        };
        contactFuture = ((HOST_GAP & 1) ? matrixjson::spawn(contactTask) : std::async(std::launch::async, contactTask)).share();   // (bit 1: a pool worker, not a new thread)
      } else {
        contact = contactProbabilities(t);
      }
    }
    std::shared_future<std::string> contactText;
    if (!contactAsyncStarted && contactOnce && (seedList.size() > 1 || samples > 1) && !contact.empty())
      contactText = std::async(std::launch::async, [&contact, n = t.n] { return renderMatrix2(contact, n); }).share();
    // --save-embeddings / --save-distogram: what AF3's --save_embeddings and --save_distogram write -
    // the trunk's final single (tokens x 384) and pair (tokens x tokens x 128) representations, and
    // the distogram head's probabilities (tokens x tokens x bins) - as .npy files beside the structure
    std::vector<std::string> pending;      // (a later seed's go to <name>.part, and replace the files only if it ranks best)
    auto npyPath = [&](const std::string& name) { if (gi == 0) return name; pending.push_back(name); return name + ".part"; };
    if ((saveEmbeddings || saveDistogram) && out != "/dev/null") {
      std::string base = out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || out.substr(out.size() - 4) == ".cif")
        ? out.substr(0, out.size() - 4) : out;
      size_t n = t.n;
      if (saveEmbeddings) {
        writeNpy(npyPath(base + "_single_embeddings.npy"), download(t.single, n * t.Cs), { n, (size_t)t.Cs });
        writeNpy(npyPath(base + "_pair_embeddings.npy"), download(t.pair, n * n * t.C), { n, n, (size_t)t.C });
      }
      if (saveDistogram) {
        int bins = (int)M.meta("trunk.distogram.bins");
        float* logits = scratch<float>("disto.logits", n * n * bins);
        distogram(t, logits);
        std::vector<float> p = download(logits, n * n * bins);
        for (size_t q = 0; q < n * n; ++q) {          // softmax over the bins
          float* r = p.data() + q * bins; float mx = r[0];
          for (int b = 1; b < bins; ++b) mx = std::max(mx, r[b]);
          double sum = 0; for (int b = 0; b < bins; ++b) { r[b] = std::exp(r[b] - mx); sum += r[b]; }
          for (int b = 0; b < bins; ++b) r[b] = (float)(r[b] / sum);
        }
        writeNpy(npyPath(base + "_distogram.npy"), p, { n, n, (size_t)bins });
      }
    }
    // OpenDDE: the expander and refiner, then everything after runs on the structural tokens
    bool structural = M.flag("trunk.dialect.structuralTokens");
    Structural st;
    // (chai-1's diffusion reads its own projection of the token features, not the trunk's: SEPARATE_STRUCTURE_TARGET_FEAT)
    const float *dS = t.single, *dP = t.pair, *dSeq = t.seqMask;
    const float* dTf = M.flag("trunk.dialect.chaiTokenEmbedding") ? TARGET_FEAT_STRUCTURE : t.targetFeat;
    int nD = t.n;
    std::vector<int> resAsym(M.i("batch.asymId"), M.i("batch.asymId") + t.n);
    if (structural) {
      // (a large input's trunk scratch given back BEFORE the expansion, not after: its structural pair - ~2 tokens a
      // residue - takes two f32 [pairs, C] buffers of its own, 6.8 GB each at 1080 residues, which beside the trunk's
      // ordinary-path scratch ran out of a 40 GB card)
      releaseScratch();
      st = expandStructural(t.single, t.pair, t.targetFeat, t.n, fast, &t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4));
      swapBatch();
      dS = st.single; dP = st.pair; dTf = st.targetFeat; dSeq = st.seqMask; nD = st.n;
      DIFF_EXTRA_BIAS = st.bias;     // (every diffusion transformer block reads it: diffusion.cuh)
    }
    int dense = (int)M.meta("batch.dense");
    std::vector<float> mask(M.f("batch.predDenseAtomMask"), M.f("batch.predDenseAtomMask") + (size_t)nD * dense);
    // each phase gets the whole card: the trunk's scratch given back before the diffusion (held to the end, 1044 tokens
    // peaked at 21.3 GB with the trunk's 8 GB of it)
    MEM_PHASE = "diffusion";
    if (lookLater) trunklook::releaseScratchOrdered(); else releaseScratch();
    // on a card short of room the trunk's pair waits in host memory from here to the confidence head: the
    // streamed preparation reads it a chunk of rows at a time and the sampler not at all
    // (only where the preparation streams: the f16 path, and an encoder that takes the pair's projection)
    // ...and where parking it would make room for every block's biases held whole and keeping it would not, it is
    // parked for them: the biases are worth more (8,192 tokens on the GH200: diffusion 82.4 -> 42.9 s with the pair
    // parked and the biases held, where the pair kept had left the biases a super block at a time)
    const size_t pairB = pairs * t.C * (TRUNK_PAIR16 ? 2 : 4), prepB = diffusionPrepBytes(pairs), biasB = diffusionBiasBytes(nD);
    const bool biasesIfParked = roomFor(othersReserved("diff.pairOnCard") + prepB + (biasB > pairB ? biasB - pairB : 0));
    if (!structural && !sharded(t) && keptLo < 0 && DIFF_HALF && hasW("diffusion.encoder.embedTrunkPairCond") && shortPair(pairs, t.C) &&
        parkWorthIt("diff.pairOnCard", pairB + prepB + (biasesIfParked ? biasB : 0))) {
      // (the room asked for is the pair's AND what the preparation will hold beside it - asked for the pair alone, a
      // 6,916-token fold kept its 12.2 GB bf16 pair on the device and ran out in the preparation)
      parkToHost(t.pair, pairB); dP = nullptr;
    }
    if (sharded(t)) {                    // the diffusion's conditioning and token attention on this rank's rows
      if (structural) { fprintf(stderr, "a sharded pair: not OpenDDE\n"); return 1; }
      sh::DLO = t.shardLo; sh::DROWS = t.shardRows; dP = pairBase(t);
      GRAPHS = true;   // (the steps' graphs: their fences count generations on the device)
      if (DIFF_HALF && oneSample && !M.flag("diffusion.transformer.noResidual")) diffusionSharedBuffers(nD);
      // ...and short of room, this rank's share of the trunk pair waits in host memory from here: the streamed
      // preparation reads it a chunk of rows at a time from there and the sampler not at all (the one-GPU park's twin;
      // 9 GB a rank at 11,856 tokens on 4) - back for the contacts and the confidence head
      if (keptLo < 0 && shortPair(pairs, t.C)) {
        parkShare(t); dP = nullptr;
      }
    }
    // the diffusion's preparation and what it gives back after - made again for every batch after the first, since the
    // releaseScratch() before a batch's confidence head takes all of it (12+ seed x sample runs off one trunk came as
    // batches of ten and two, and the second batch's steps read the first's freed encoder and conditioning: NaN)
    DiffusionFold df;
    const bool pairParked = !structural && dP == nullptr;
    auto prepare = [&] {
    df = prepareDiffusion(dS, dP, dTf, dSeq, nD, structural ? st.pair16 : TRUNK_PAIR16);
    // (several GPUs, the diffusion run whole on each: the gathered pair is read by nothing past its preparation - the
    // confidence head reads this rank's slab - so it goes now, not parked to the host where the card is short: on 8
    // ranks that was 8 x 9 GB pinned at once at 5928 tokens)
    if (keptLo >= 0) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(t.pair)); t.pair = nullptr; df.trunkPair = nullptr; }
    // ...and the pair-sized tensors only the preparation reads, given back before the steps: the
    // transformer's and the encoder's pair LayerNorms and the per-super-block logits (1.4 GB at 1048
    // tokens, held through every step). Not the conditioning's chunk buffers (dc.f2*, pt.*): they are
    // CHUNK-sized whatever the length, and giving them back cost 16 ms of a 100 ms diffusion at 525
    // ...and the encoder's per-token-pair projection and its pair MLP's temporaries, which only its preparation
    // reads (folded into the atom pairs' conditioning): held through every step they were 8.8 GB of the
    // sampler's peak at 10761 tokens (branch tier2-host-pair)
    static const bool streamAll = getenv("AF3_PREP_STREAM_ALL") ? atoi(getenv("AF3_PREP_STREAM_ALL")) != 0 : (HOST_GAP & 1) != 0;
    if (streamAll && mg::WORLD == 1 && sh::DLO < 0)
      releaseScratchStream({ "dt.pn", "dt.flat", "enc.tpln", "enc.tp", "enc.h1", "enc.h2" });
    else
      releaseScratch({ "dt.pn", "dt.flat", "enc.tpln", "enc.tp", "enc.h1", "enc.h2" });
    // ...and on a card short of room the conditioning pair itself: the steps read the precomputed
    // single conditioning, the prepared encoder and the cached logits, never the pair (DCACHE stays
    // ready - its single base is what a later batch's precompute reads)
    if (shortPair((size_t)nD * nD, (int)M.meta("diffusion.conditioning.pairChannels"))) {
      releaseScratch({ "dc.pair" }); DCACHE.pair = nullptr;
      // ...the preparation's chunk buffers (a fixed cost that matters only here), and the trunk's pair: the
      // sampler never reads it, so on a card short of room it waits in host memory for the confidence head
      releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj", "pt." });
      // (OpenDDE's too: its diffusion reads the structural pair, and its confidence head unparks the residue one)
      if (!sharded(t) && keptLo < 0 && t.pair && parkWorthIt("diff.pairOnCardAfter", pairs * t.C * (TRUNK_PAIR16 ? 2 : 4))) {
        parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4)); df.trunkPair = nullptr;
      }
    }
    };
    // (fable #750) BATCHES OF FIVE in the 8-bit level-2 mode: the Hopper denoiser's fast forms are built for exactly five
    // samples (one warp a sample in the gated add, five consumer groups in the token attention, the bf16 activation
    // plane, the atom S5 forms); any other count falls back to the general kernels and breaks the launch chain 48
    // times a step, so that four samples cost 16-24% MORE than five and ten 2.1-3.0x five (200 ... 1,400 tokens).
    // Samples are independent rows, each with its own seed (sampleSeed), so the batch size is free: where the runs
    // make whole fives they go through the denoiser five at a time, a last batch of four as five with its last row
    // once more (the same seed - the same walk, bit for bit), the copy dropped before anything reads it. So 4, 9, 10,
    // 14, 15, ... samples; every other count runs as before: a remainder batch of 1-3 pays a whole launch chain of its
    // own (6 = 5 + 1 costs 30% more at 200 tokens and 1% more at 641, though 7% less at 800). Where: only at lengths
    // whose token attention HAS a five-sample form (the kernels' own predicates: 193-208, 385-400 and 577-1,408
    // tokens). Not in the 16-bit mode, where five samples lead four by 1-6% on the benchmark lengths but LOSE off them
    // (640 / 641 tokens: +2 / +5%; 300: +8%). Not on several GPUs, a sharded pair, structural tokens, chai's sampler,
    // --frames or --motif. AF3_DIFF_FIVES=0: batches as before; =2: also prints how far the dropped copy was from its
    // original; =3: without the release before a later batch; =4: in the 16-bit mode too (for measurements).
    static const int fivesEnv = getenv("AF3_DIFF_FIVES") ? atoi(getenv("AF3_DIFF_FIVES")) : 1;
    bool fives = false;
#ifndef LF_EF2_BUILD
    // (the parent guard is the 8-bit denoiser's own - fp8TriHopper, 114 SMs, the half-accumulator forms not switched off by
    // an overflow redo or held - so that no other card, build or retry precision is sent down the path measured here)
    if (fivesEnv > 0 && lfmath::allowApprox2() && (fp8TriHopper() || (fivesEnv == 4 && hopperKernels())) &&
        tri90::smCount() >= 114 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && mg::WORLD == 1 &&
        !sharded(t) && keptLo < 0 && !structural && framesDir.empty() && diffusion.motifFile.empty() &&
        !M.flag("trunk.dialect.chaiSampler") && M.has("diffusion.transformer.heads")) {
      const int heads5 = (int)M.meta("diffusion.transformer.heads"), sms5 = tk90::tokDeviceSms();
      const bool has5 = (tk90::tokUse2x2(nD, heads5, 5, sms5) && nD <= tk90::tokMaxN()) || tk90::tokUseR3_400(nD, heads5, 5, sms5) ||
                        tk90::tokUseR4_200(nD, heads5, 5, sms5);
      const size_t all = seedGroups[gi].size() * (size_t)samples;
      fives = has5 && (all % 5 == 0 || all % 5 == 4);
    }
#endif
    {   // (fable #712: the first batch's random frames, drawn on a worker while the preparation is launched)
      std::vector<uint64_t> first;
      const size_t most = fives ? 5 : std::max<size_t>(samples, 10);
      for (uint64_t s : seedGroups[gi]) for (int k = 0; k < samples && first.size() < most; ++k) first.push_back(sampleSeed(s, k));
      if (fives && first.size() == 4) first.push_back(first.back());   // (#750: the run loop's first batch, its copy included)
      if (!M.flag("trunk.dialect.chaiSampler")) sampleFramesAhead(steps, first);
    }
    prepare();
    releaseConcatCopies(); memReport("diffusion prepared");
    if (lookLater) {   // (the trunk's two looks, copied behind it at its end, read here - the preparation queued meanwhile)
      unsigned pvV = 0u, nfV = 0u; trunklook::read(pvV, nfV); f1 = clock();
      if (lookPv && trunklook::pvHit(pvV)) {
        CK(cudaDeviceSynchronize()); releaseScratch();   // (the preparation's buffers too: it is made again after the trunk)
        const bool smaller = !trunkRedo && kshiftDrop && gout90::kShiftBigWindow(t.n);
        startTrunkRedo("the trunk", smaller ? 1 : 2); goto trunkAgain;
      }
      if (lookNf && nfV) {
        CK(cudaDeviceSynchronize()); releaseScratch();   // (the preparation's buffers too: it is made again after the trunk)
        fprintf(stderr, "warning: seed %llu: the pair left f16's range; running the trunk again with an f32 pair\n", (unsigned long long)seedGroups[gi][0]);
        trunkThrownMs += ms(f0, clock()); ++pvRedone;
        zWide = true; fl90::PV_HACC_OFF = true;
        if (!pvRedo && !groupHold) trunkRedo = 2;
        lfmath::TRUNK_COARSE = false; goto trunkAgain;
      }
    }
    // Pre-parse foldAtoms() + pdbTemplate() on a background thread behind the 300+ ms diffusion so
    // post-diffusion host scoring & PDB writing can start immediately after Sample 0's confidence launch.
    // (and the fold's mmCIF line template, when its samples' structures are .cif: see sampleHost below)
    static const bool hostPar = !(getenv("AF3_HOST_PAR") && !atoi(getenv("AF3_HOST_PAR")));
    CifTemplate cifTpl;                 // (written by the thread below, read once it is joined)
    std::future<void> atomsPreFuture;
    matrixjson::WaitAll atomsPreWait(atomsPreFuture);   // (it reads cifTpl, a local: waited for before cifTpl goes)
    if (!structural) {
      const bool wantCifTpl = hostPar && cifPath(out) && (seedList.size() > 1 || samples > 1);
      auto atomsPreTask = [&cifTpl, wantCifTpl] {
        foldAtoms(); pdbTemplate();
        if (wantCifTpl) cifTpl = foldCifTemplate();
        // (--host-gap bit 8: the host pool's workers for the confidence phase's tasks started here, behind the diffusion)
        if ((HOST_GAP & 8) && matrixjson::hostPoolOn()) matrixjson::hostPool().reserve(48);
      };
      atomsPreFuture = (HOST_GAP & 1) ? matrixjson::spawn(atomsPreTask) : std::async(std::launch::async, atomsPreTask);   // (bit 1: a pool worker, not a new thread)
    }
    // --samples=N: N diffusion samples off one trunk (AF3 runs five) for every seed, each through the
    // confidence head and ranked by AF3's ranking score (src/scores.cuh). A seed's samples run as one
    // batch through the denoiser, sample k of seed s seeded sampleSeed(s, k); the best of them all is
    // written to --out, every one to <out>_sample<k>.pdb (<out>_seed<s>_sample<k>.pdb with several
    // seeds), and the scores to <out>_ranking_scores.csv.
    std::string ext = cifPath(out) ? ".cif" : ".pdb";     // --out=*.cif: mmCIF, as AlphaFold 3 writes
    std::string stem = out.size() > 4 && out.substr(out.size() - 4) == ext ? out.substr(0, out.size() - 4) : out;
    bool many = seedList.size() > 1 || samples > 1;
    // every (seed, sample) through the denoiser together, up to ten a batch: a batch's GEMMs cost far
    // less than its rows (five samples' diffusion is 1.6x one's at 68 tokens) - and all of them in one batch where the
    // card has room for their rows (~4.7 KB an atom slot a run, measured; 8 asked): OpenDDE's own 5 seeds x 5 samples
    // at 518 residues on an A100, diffusion 20.7 -> 19.3 s, the preparation made once rather than three times
    std::vector<std::pair<uint64_t, int>> runs;
    for (uint64_t s : seedGroups[gi]) for (int k = 0; k < samples; ++k) runs.push_back({ s, k });
    size_t perBatch = std::max<size_t>(samples, 10);
    if (fives) perBatch = 5;                   // (#750)
    else if (runs.size() > perBatch && !sharded(t) && mg::WORLD == 1 &&
        lever("diff.batchAll", (runs.size() - perBatch) * (size_t)8192 * nD * dense))
      perBatch = runs.size();
    if (sharded(t) && runs.size() > 10) { fprintf(stderr, "a sharded pair: ten seed x sample runs at most yet\n"); return 1; }
    // (fable #773) A GROUP IS TAKEN ONCE ITS LAST BATCH HAS PASSED the overflow read below. The read is a batch's, and a
    // group of several batches (ten runs as two fives, #750; more than ten runs) kept only the LAST batch's answer: a hit
    // in an earlier batch dropped that batch's lines and ranking rows, left its files from the run that overflowed,
    // switched the later batches to FP32 accumulators and never ran the group again; a hit in a later batch ran the group
    // again with the earlier batches' lines, rows and best already taken once. Now a hit ends the group's first run
    // where it is read, and a group's lines, rows and best wait here until its every batch has passed (the best of a
    // group, then of the fold: the first of equals, as one loop over all of them chose).
    std::vector<std::string> gLines, gRanking;
    double gBestScore = -1e30; int gBest = 0; uint64_t gBestSeed = 0; StructureScores gBestSS{ false, 0.0 };
    ConfidenceOut gConf; const float* gPaePin = nullptr; const float* gTmPin = nullptr; std::vector<float> gX;
    for (size_t c0 = 0; c0 < runs.size(); c0 += perBatch) {
    const size_t cn = std::min(perBatch, runs.size() - c0);
    if (structural && c0 > 0) swapBatch();     // the structural tokens again, for this batch's diffusion
    if (c0 > 0) {
      if (keptLo >= 0) { fprintf(stderr, "several GPUs: ten seed x sample runs at most yet\n"); return 1; }
      destroyDiffusionGraphs(df);
      if (!structural) {             // (the trunk's pair as the first batch's preparation read it: parked again where it was)
        if (pairParked && t.pair) parkToHost(t.pair, pairs * t.C * (TRUNK_PAIR16 ? 2 : 4));
        dP = t.pair;
      }
      // (#750: the heads' scratch of the batch before goes first. It stood beside this batch's preparation and steps
      // until the release before this batch's own heads - 3.8 GB at 1,400 tokens, which put ten samples as two fives
      // above the old batch of ten)
      if (fives && fivesEnv != 3) releaseScratch();
      prepare();
    }
    auto s0 = clock();
    NS = (int)cn;
    std::vector<uint64_t> seeds;
    for (size_t k = 0; k < cn; ++k) seeds.push_back(sampleSeed(runs[c0 + k].first, runs[c0 + k].second));
    if (!framesDir.empty() && c0 == 0 && gi == 0 && !pvRedo) {          // (the first seed's first batch's first sample)
      TAP().reserve(FrameStreamer::planned(steps), mask.size() * 3 * 4);
      frames.start(framesDir, mask.size() * 3, steps, structural ? M.i("structural.residueAtomGather") : nullptr);
    }
    // several GPUs with the diffusion whole on every rank and several samples a batch: the samples DEALT, sample k on
    // rank k % N (each its own seed, so the same walk as in the batch), the coordinates gathered after - every rank
    // ran every sample before, the whole batch's diffusion on each
    const bool dealt = (keptLo >= 0 || repl) && mg::WORLD > 1 && cn > 1;
    std::vector<uint64_t> mySeeds;
    for (size_t k = 0; k < cn; ++k) if (!dealt || (int)(k % mg::WORLD) == mg::RANK) mySeeds.push_back(seeds[k]);
    // (#750: four as five where the fifth row has room - the lever's per-run estimate, as diff.batchAll's)
    const bool pad5 = fives && !dealt && cn == 4 && lever("diff.fives", (size_t)8192 * nD * dense);
    if (pad5) mySeeds.push_back(mySeeds.back());
    NS = (int)mySeeds.size();
    // --motif=<file>: "<token> <atom> <x> <y> <z>" lines, each named atom of that token found among its dense slots
    DiffusionOptions dopt = diffusion;
    if (!dopt.motifFile.empty()) {
      if (structural) { fprintf(stderr, "--motif: not on a model with structural tokens\n"); return 1; }
      std::ifstream mf(dopt.motifFile);
      if (!mf) { fprintf(stderr, "--motif=%s: cannot read it\n", dopt.motifFile.c_str()); return 1; }
      const int tokens = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
      // (names and chains as they are written: rf3's features name an atom token by its element alone)
      const int* names = M.i(M.has("batch.displayAtomNameChars") ? "batch.displayAtomNameChars" : "batch.refAtomNameChars");
      const float* live = M.f("batch.predDenseAtomMask");
      const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
      int token; std::string atom; float x, y, z;
      while (mf >> token >> atom >> x >> y >> z) {
        // (a negative token is a whole chain, asymId -token: a ligand's atoms are a token each, so they are found by
        // name across the chain - and refused when the name is not exactly one atom of it)
        if (token >= tokens) { fprintf(stderr, "--motif: token %d of %d\n", token, tokens); return 1; }
        int found = -1, matches = 0;
        for (int tk = token >= 0 ? token : 0; tk < (token >= 0 ? token + 1 : tokens); ++tk) {
          if (token < 0 && asym[tk] != -token) continue;
          for (int a = 0; a < dense; ++a) {
            const size_t i = (size_t)tk * dense + a;
            if (!live[i]) continue;
            std::string name;
            for (int c = 0; c < 4; ++c) if (names[i * 4 + c] > 0) name += (char)(names[i * 4 + c] + 32);
            if (name == atom) { found = (int)i; ++matches; }
          }
        }
        if (matches != 1) { fprintf(stderr, "--motif: %s %d has %d atoms named %s\n", token >= 0 ? "token" : "chain", token >= 0 ? token : -token, matches, atom.c_str()); return 1; }
        dopt.motifSlots.push_back(found); dopt.motifXyz.insert(dopt.motifXyz.end(), {x, y, z});
      }
      if (dopt.motifSlots.size() < 3) { fprintf(stderr, "--motif=%s: %zu atoms, a fit needs 3\n", dopt.motifFile.c_str(), dopt.motifSlots.size()); return 1; }
    }
    std::vector<float> xs = NS ? sample(steps, mySeeds, mask, [&](const float* noisy, float tHat, const float* dLevel) {
      return (const float*)denoiseStep(df, noisy, tHat, dLevel);
    }, 0.8, 1.0, 1.003, 1.5, [&](const std::vector<float>& levels) { precomputeConditioning(df, levels); }, dopt, &df) : std::vector<float>();
    if (pad5) {                                // (#750: the copy goes; nothing below sees a fifth sample)
      const size_t per = mask.size() * 3;
      if (xs.size() != 5 * per) { fprintf(stderr, "#750: the sampler returned %zu values for five samples of %zu\n", xs.size(), per); return 1; }
      if (fivesEnv == 2) {
        float worst = 0;
        for (size_t i = 0; i < per; ++i) worst = std::max(worst, std::fabs(xs[3 * per + i] - xs[4 * per + i]));
        fprintf(stderr, "#750: a batch of four ran as five; the copy's largest distance from its original %g A\n", worst);
      }
      xs.resize(cn * per);
      NS = (int)cn;
    }
    if (dealt) {
      const size_t per = mask.size() * 3;
      mg::Shared& xS = mg::shared("sh.xs", perBatch * per * 4);
      for (size_t k = 0, j = 0; k < cn; ++k)
        if ((int)(k % mg::WORLD) == mg::RANK)
          CK(cudaMemcpyAsync((float*)xS.local + k * per, xs.data() + (j++) * per, per * 4, cudaMemcpyHostToDevice, STREAM));
      mg::fence(); mg::hostFence();
      xs.assign(cn * per, 0.f);
      for (size_t k = 0; k < cn; ++k)
        CK(cudaMemcpy(xs.data() + k * per, (const float*)xS.peer[k % mg::WORLD] + k * per, per * 4, cudaMemcpyDefault));
      mg::hostFence();           // (no rank writes its slots again before every rank has read them)
      NS = (int)cn;
    }
    // the steps' precomputed conditioning (steps x tokens rows, 5 GB at 100 steps and 10761 tokens) is read by
    // nothing after the sampler - the next batch makes its own - and held to the end it left the confidence
    // head short of room (freed here, before the sharded head too, not after it)
    if (df.preSingle && (sharded(t) || repl || SHARE_PARKED || shortPair((size_t)t.n * t.n, t.C))) {
      releaseScratch({ "pre.", "toma.", "toma2.", "atoma.", "tt." });
      df.preSingle = df.preSnProj = nullptr;
    } else if (df.preSingle) {
      df.preSingle = df.preSnProj = nullptr;   // (freed immediately below by releaseScratch() before confidence)
    }
    if (SHARE_PARKED) { releaseScratch(); unparkShare(t); }     // (the share home, for the heads)
    FRAME_HOOK = nullptr;      // (the writer finishes the last frames while the confidence head runs)
    // several GPUs on a sharded pair, past the sampler: the confidence head of every sample and the contacts on held
    // rows (collective, rank 0's results); then the others leave and rank 0 writes the fold with the whole pair never
    // held anywhere
    // DEALT confidence (several GPUs, the diffusion whole on every rank, several samples): sample k's head on rank
    // k % N - the one-GPU head on the whole pair (head, bf16 where TRUNK_PAIR16) - its results to rank 0 through host
    // memory, into shardedConf
    std::vector<ConfidenceOut> shardedConf;
    auto dealConfidence = [&](const float* head) {
      const size_t nn = (size_t)t.n * t.n, nd = (size_t)t.n * dense;
      const int W = mg::WORLD;
      std::vector<int> pbI(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
      std::vector<float> pbM(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
      const size_t slot = 64 + 4 * (nd + 3 * nn);
      mg::HostSlots hs = mg::hostSlots("conf", cn * slot);
      for (size_t k = 0; k < cn; ++k) {
        if ((int)(k % W) != mg::RANK) continue;
        const float* xk = xs.data() + k * mask.size() * 3;
        std::vector<float> beta((size_t)nD * 3);
        for (int r = 0; r < nD; ++r) for (int c3 = 0; c3 < 3; ++c3)
          beta[r * 3 + c3] = pbM[r] ? xk[(size_t)pbI[r] * 3 + c3] : 0.f;
        float* dBeta = scratch<float>("conf.beta", beta.size());
        CK(cudaMemcpyAsync(dBeta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        ConfidenceOut ck = confidenceHead(const_cast<float*>(head), t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, false);
        if (ck.plddt.size() != nd || ck.pae.size() != nn || ck.pde.size() != nn || ck.tmTerm.size() != nn) {
          fprintf(stderr, "dealt confidence: sample %zu's outputs are not %zu / %zu long\n", k, nd, nn); lfExit(1);
        }
        char* b = hs.base + k * slot;
        double hdr[3] = { ck.meanPlddt, ck.ptm, ck.iptm }; memcpy(b, hdr, sizeof hdr);
        float* f = (float*)(b + 64);
        memcpy(f, ck.plddt.data(), nd * 4); memcpy(f + nd, ck.pae.data(), nn * 4);
        memcpy(f + nd + nn, ck.pde.data(), nn * 4); memcpy(f + nd + 2 * nn, ck.tmTerm.data(), nn * 4);
      }
      mg::barrier();                        // (every rank's samples in the slots)
      if (mg::RANK == 0)
        for (size_t k = 0; k < cn; ++k) {
          const char* b = hs.base + k * slot; const float* f = (const float*)(b + 64);
          ConfidenceOut ck; double hdr[3]; memcpy(hdr, b, sizeof hdr);
          ck.meanPlddt = hdr[0]; ck.ptm = hdr[1]; ck.iptm = hdr[2];
          ck.plddt.assign(f, f + nd); ck.pae.assign(f + nd, f + nd + nn);
          ck.pde.assign(f + nd + nn, f + nd + 2 * nn); ck.tmTerm.assign(f + nd + 2 * nn, f + nd + 3 * nn);
          shardedConf.push_back(std::move(ck));
        }
      mg::barrier();                        // (rank 0 has read them)
      mg::freeHostSlots(hs);
    };
    if (keptLo >= 0) {                 // (the diffusion ran whole on every rank: its pair given back, the slab's view again)
      t.pair = (float*)t.zS->local; t.shardLo = keptLo; t.shardRows = keptRows; t.p16 = true;
      GRAPHS = false;
    }
    // (a confidence head with no sharded form: the pair onto rank 0, which runs the one-GPU head - where it fits)
    if (sharded(t) && confOnRank0) {
      GRAPHS = false;
      df.trunkPair = nullptr;
      pairOntoRank0(t);
      // (then the one-GPU rule for the pair's width: boltz2's and rf3's heads read it f32)
      TRUNK_PAIR16 = t.p16 && pairStays16(t.n, t.C, fast, keep16);
      if (!TRUNK_PAIR16) pairToF32(t);
      if (contact.empty()) contact = contactProbabilities(t);
    }
    if (repl && mg::WORLD > 1) {
      auto sc0 = clock();
      if (cn > 1) {
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        dealConfidence(t.pair);
        releaseConcatCopies();
      }
      confMs += ms(sc0, clock()); s0 += clock() - sc0;
      mg::release({ "" }, mg::FINAL);
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1;
    }
    if (sharded(t)) {
      GRAPHS = false;
      releaseScratch();                // (the sampler's: the heads allocate theirs beside the slab)
      df.trunkPair = nullptr;
      std::vector<int> pbI(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
      std::vector<float> pbM(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
      auto sc0 = clock();
      // (the contacts first, off the trunk's slab: the last sample's head then works in that slab, as the one-GPU
      // head does in the trunk's pair - a slab a rank, 4.7 GB at 12,103 tokens on 8)
      if (contact.empty()) contact = contactProbabilitiesSharded(t);
      releaseScratch({ "contact.", "disto." });    // (its whole-pair bin table and logits: 1.2 GB and more at 17,290 on 8)
      // DEALT (the diffusion whole on every rank and several samples): sample k's confidence head on rank k % N - the
      // one-GPU head on the whole pair, gathered again - its results to rank 0 through host memory; the sharded head
      // met at every block of every sample (on 4 x A6000 a 2,964-token sample's head was 2.2 s split, 1.7 on one GPU)
      const bool dealtConf = keptLo >= 0 && mg::WORLD > 1 && cn > 1;
      if (dealtConf) {
        float* whole = gatherWhole();
        const size_t pc = (size_t)t.n * t.n * t.C, nn = (size_t)t.n * t.n;
        const int W = mg::WORLD;
        SHORT_PAIR_SHARE = 1;                 // (the one-GPU head, the whole pair: bf16 only where it is short of room)
        const bool p16 = shortPair(nn, t.C);
        float* head = whole;
        if (!p16) { head = dalloc(pc); WITH_P16(fromBf16K<PT><<<blocks(pc), 256, 0, STREAM>>>(reinterpret_cast<const PT*>(whole), head, pc)); }
        const bool was16 = TRUNK_PAIR16; TRUNK_PAIR16 = p16;
        dealConfidence(head);
        TRUNK_PAIR16 = was16; SHORT_PAIR_SHARE = W;
        if (!p16) CK(cudaFree(head));
        mg::release({ "sh.whole" });
      }
      for (size_t k = 0; k < cn && !dealtConf; ++k) {
        const float* xk = xs.data() + k * mask.size() * 3;
        std::vector<float> beta((size_t)nD * 3);
        for (int r = 0; r < nD; ++r) for (int c3 = 0; c3 < 3; ++c3)
          beta[r * 3 + c3] = pbM[r] ? xk[(size_t)pbI[r] * 3 + c3] : 0.f;
        float* dBeta = scratch<float>("conf.beta", beta.size());
        CK(cudaMemcpyAsync(dBeta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        shardedConf.push_back(confidenceSharded(*t.zS, t.shardLo, t.shardRows, t.single, t.targetFeat, dBeta, t.seqMask,
                                                t.pairMask, t.n, k + 1 == cn));
      }
      confMs += ms(sc0, clock()); s0 += clock() - sc0;   // (the confidence head's time its own, not the sampler's)
      mg::release({ "" }, mg::FINAL);   // (the others leave: nothing closed, rank 0's own freed)
      if (mg::RANK != 0) mg::leave();
      mg::finish();
      mg::WORLD = 1; SHORT_PAIR_SHARE = 1;
      t.pair = nullptr; t.shardLo = -1; t.shardRows = 0; t.zS = t.zTS = nullptr; t.msa = nullptr;
      sh::DLO = -1; sh::DROWS = 0;
    }
    NS = 1;
    releaseConcatCopies(); memReport("diffusion");
    diffMs += ms(s0, clock());
    MEM_PHASE = "confidence";
    if ((HOST_GAP & 1) && mg::WORLD == 1 && !sharded(t)) trunklook::releaseScratchOrdered(); else releaseScratch();   // (bit 1: no device-wide wait, the card is idle here)
    CHIRALITY = Chirality{};     // (rf3's index was scratch: the next batch of samples builds it again)
    size_t atoms3 = mask.size() * 3;
    // the confidence head reads the pseudo-beta of the token space it runs in
    std::vector<int> pbIdx(M.i("batch.tokenAtomsToPseudoBeta.indices"), M.i("batch.tokenAtomsToPseudoBeta.indices") + nD);
    std::vector<float> pbMask(M.f("batch.tokenAtomsToPseudoBeta.mask"), M.f("batch.tokenAtomsToPseudoBeta.mask") + nD);
    if (structural) swapBatch();     // back to the residues, for the confidence's layout and the structure
    // each sample's host work - its clash and disorder scores and, with several samples, its files - runs on a
    // thread beside the next sample's confidence head, joined at the batch's end (before the next batch's
    // swapBatch can change what the model's batch entries mean): 5 x ~23 ms of a 5-sample fold
    struct SampleDone { ConfidenceOut ck; std::vector<float> xk; uint64_t sd; int sk, k; std::string path;
                        StructureScores ss; double score; std::future<StructureScores> scoring;
                        bool pairsDeferred = false;
                        ~SampleDone() { if (scoring.valid()) scoring.wait(); } };   // (fable #705: as std::async's future did)
    std::vector<std::unique_ptr<SampleDone>> done;
    std::vector<std::future<void>> hostWork;
    static const bool confDeferOn = !(getenv("AF3_CONF_DEFER") && !atoi(getenv("AF3_CONF_DEFER")));
    static const bool confFastOn = !(getenv("AF3_CONF_FAST") && !atoi(getenv("AF3_CONF_FAST")));
    // (opus-55-opt-h100: one pinned ConfDeferred slot per sample + pinned beta staging + launch all confidence heads
    //  FIRST before foldAtoms()/structureScores so there is zero GPU bubble between diffusion and confidence, and
    //  all clash/disorder scoring finishes behind the GPU confidence heads)
    static LF_TLS std::vector<ConfDeferred> confSlots;
    static LF_TLS float* pinBeta = nullptr; static LF_TLS size_t pinBetaCap = 0;
    static LF_TLS bool confSlotsHooked = false;
    if (!confSlotsHooked) {
      FORGET_HOOKS.push_back([] {
        for (auto& s : confSlots) { if (s.pin) CK(cudaFreeHost(s.pin)); if (s.ev) CK(cudaEventDestroy(s.ev)); }
        confSlots.clear();
        if (pinBeta) { CK(cudaFreeHost(pinBeta)); pinBeta = nullptr; pinBetaCap = 0; }
      });
      confSlotsHooked = true;
    }
    if (confSlots.size() < cn) confSlots.resize(cn);
    // (--host-gap bit 4: the threads that wait for a head's copies sleep on them instead of each polling a CPU the launching
    // thread wants)
    if (HOST_GAP & 4) for (auto& s : confSlots) if (!s.ev) CK(cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming | cudaEventBlockingSync));
    const size_t betaNeed = cn * (size_t)nD * 3;
    if (pinBetaCap < betaNeed) {
      if (pinBeta) CK(cudaFreeHost(pinBeta));
      CK(cudaMallocHost(&pinBeta, betaNeed * sizeof(float)));
      pinBetaCap = betaNeed;
    }
    // A sample's host stage, once its head's results are on the host: the LAST sample's runs with nothing beside it, so
    // it is on the fold's clock whole - 2.6 ms at 200 tokens, 34 at 1,400, as one chain on one thread (the head's planes
    // copied and reduced, the structure written, then the confidences). Here its independent parts overlap:
    //  - the PAE's text is rendered by row ranges from the pinned plane as soon as the head's event has fired;
    //  - the confidences file is started once the per-atom pLDDT is copied - its head and the contact matrix's text (half
    //    the file) go out while the PAE is rendered. Its atom lists need only the structure's record ORDER, a function
    //    of the fold's atoms: knownOrder, the mmCIF template's or the PDB template's;
    //  - the structure is written beside it, an mmCIF from the fold's line template (cifTpl) when there is one;
    //  - the pair planes are copied and the TM scores reduced meanwhile, and the summary's chain scores and PAE minima
    //    on two more threads; the summary is written when the sample's clash and disorder terms are in.
    // Every file's bytes are the same, and every write is joined before the fold's clock stops. With no known order the
    // confidences wait for the structure's, as they did. AF3_HOST_PAR=0: the chain as it was.
    std::vector<size_t> knownOrder; bool haveOrder = false;
    auto structureOrder = [&] {     // (once atomsPreFuture is joined, before any sample's thread)
      if (!hostPar || !many || out == "/dev/null" || structural) return;
      if (cifPath(out)) { if (cifTpl.ok) { knownOrder = cifTpl.order; haveOrder = true; } }
      else if (pdbTemplate().has) { knownOrder = pdbTemplate().order; haveOrder = true; }
    };
    auto sampleHost = [&contact, &knownOrder, &haveOrder, &cifTpl, many, n = t.n, dense](SampleDone* dp, ConfDeferred* slot,
                          std::shared_future<std::string> contactText, const std::string* contactTextPtr,
                          const std::vector<double>* maxContactPtr) {
      const bool files = many && dp->path != "/dev/null";
      const std::string* ctPtr = !files ? nullptr : contactTextPtr ? contactTextPtr : (contactText.valid() ? &contactText.get() : nullptr);
      if (!(hostPar && files && slot)) {             // the chain as it was
        if (slot) dp->ck = confidenceFinish(*slot);
        dp->ss = dp->scoring.get();                    // AF3's clash and disorder terms, this sample's
        dp->score = rankingScore(dp->ck.ptm, dp->ck.iptm, dp->ss);
        if (!many) return;
        auto order = writeStructure(dp->path, dp->xk, dp->ck.plddt.data());
        if (files)
          writeConfidences(dp->path, order, n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm, contact, dp->ck.ptm,
                           dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered,
                           ctPtr, maxContactPtr);
        return;
      }
      // (fable #705) while this sample's head runs: its structure's lines up to the B-factors, which wait for the head
      const bool pool = matrixjson::hostPoolOn();
      // (fable #711) and its confidences file's pages, the contact matrix's text at its place among them
      ConfidencesAhead ahead;
      std::future<void> aheadF;
      matrixjson::WaitAll waitAhead(aheadF);
      if (pool && haveOrder && confidencesAheadOn())
        aheadF = matrixjson::spawn([&ahead, dp, &knownOrder, n, dense, &contact, ctPtr] {
          confidencesAhead(ahead, dp->path, knownOrder, n, dense, !contact.empty(), contact.empty() ? nullptr : ctPtr);
        });
      CifPrerender cifPre;
      if (pool && haveOrder && cifTpl.ok && cifTpl.withB && cifPath(dp->path)) cifPre = cifPrerender(cifTpl, writtenCoordinates(dp->xk));
      static const bool deferPairs = !(getenv("AF3_DEFER_PAIRS") && !atoi(getenv("AF3_DEFER_PAIRS")));
      confidenceWait(*slot);
      // (a thread's start is ~100 us: without the pool, below 256 tokens these three run where their results are asked
      // for - the PAE's text in the file's thread, the two reductions in this one - and from 256 on threads of their
      // own, now. With the pool they are a worker's at every size: a wake, not a start)
      auto go = [&](auto&& f) {
        return (pool || n >= 256) ? matrixjson::spawn(std::forward<decltype(f)>(f))
                                  : std::async(std::launch::deferred, std::forward<decltype(f)>(f));
      };
      // (the futures and their guard first, so that no task is running unguarded if a later start throws)
      std::future<std::vector<std::string>> paeF;
      std::future<ptm::Chains> chainsF;
      std::future<std::vector<double>> paeMinF;
      matrixjson::WaitAll waitReductions(paeF, chainsF, paeMinF);
      paeF = go([slot, n] {
        const int cap = (matrixjson::fastRenderOn() && n >= 1100) ? 16 : 8;
        return matrixjson::renderParts(confidencePae(*slot), n, matrixjson::hostThreads((size_t)n * n, 65536, cap));
      });
      // (the summary's chain scores and PAE minima: two n x n passes, 6 ms of 1,400 tokens' summary, from the head's
      // planes where they landed)
      chainsF = go([slot, n] { return confidencesChainScores(confidenceChainTerm(*slot), n); });
      paeMinF = go([slot, n] { return confidencesPaeMin(confidencePae(*slot), n); });
      confidenceFinishPlddt(*slot, dp->ck);
      auto confFile = [dp, n, dense, &contact, ctPtr, &paeF, &ahead, &aheadF, &knownOrder](const std::vector<size_t>& order) {
        if (aheadF.valid()) aheadF.get();
        writeConfidencesFile(dp->path, order, n, dense, dp->ck.plddt, contact, ctPtr, [&paeF] { return paeF.get(); },
                             &order == &knownOrder ? &ahead : nullptr);
      };
      std::future<void> fileF;
      matrixjson::WaitAll waitFile(fileF);
      if (haveOrder) fileF = matrixjson::spawn([&confFile, &knownOrder] { confFile(knownOrder); });
      const bool templated = haveOrder && cifTpl.ok && cifPath(dp->path) && cifTpl.withB == (dp->ck.plddt.data() != nullptr);
      std::future<std::vector<size_t>> structF;
      matrixjson::WaitAll waitStructure(structF);
      structF = matrixjson::spawn([dp, templated, &cifTpl, &cifPre]() -> std::vector<size_t> {
        if (!templated) return writeStructure(dp->path, dp->xk, dp->ck.plddt.data());
        if (cifPre.ok) writeCifPrerendered(dp->path, cifTpl, cifPre, dp->ck.plddt.data());
        else writeCifTemplated(dp->path, cifTpl, writtenCoordinates(dp->xk), dp->ck.plddt.data());
        static const bool verify = getenv("AF3_CIF_VERIFY") && atoi(getenv("AF3_CIF_VERIFY"));
        if (verify) {
          auto slurp = [](const std::string& p) { std::string s; if (FILE* f = fopen(p.c_str(), "rb")) { char b[65536]; size_t g; while ((g = fread(b, 1, sizeof b, f)) > 0) s.append(b, g); fclose(f); } return s; };
          const std::string mine = slurp(dp->path);
          if (writeStructure(dp->path, dp->xk, dp->ck.plddt.data()) != cifTpl.order || mine != slurp(dp->path)) {
            fprintf(stderr, "%s: the templated mmCIF is not writeCif's\n", dp->path.c_str()); lfExit(1);
          }
        }
        return cifTpl.order;
      });
      if (deferPairs) {
        confidenceFinishTmOnly(*slot, dp->ck);
        dp->pairsDeferred = true;
      } else {
        confidenceFinishPairs(*slot, dp->ck);
      }
      std::vector<size_t> written;
      if (!haveOrder) { written = structF.get(); confFile(written); }
      const ptm::Chains chainScores = chainsF.get();
      const std::vector<double> paeMin = paeMinF.get();
      dp->ss = dp->scoring.get();                      // AF3's clash and disorder terms, this sample's
      dp->score = rankingScore(dp->ck.ptm, dp->ck.iptm, dp->ss);
      writeConfidencesSummary(dp->path, haveOrder ? knownOrder : written, n, dense, dp->ck.plddt, dp->ck.pae, dp->ck.tmTerm,
                              contact, dp->ck.ptm, dp->ck.iptm, dp->score, dp->ck.meanPlddt, dp->ss.clash, dp->ss.disordered,
                              maxContactPtr, &chainScores, &paeMin, dp->pairsDeferred && slot->pairs > 0);
      if (fileF.valid()) fileF.get();
      if (haveOrder && structF.get() != knownOrder) {
        fprintf(stderr, "%s: the structure's record order is not the one its confidences were written in\n", dp->path.c_str()); lfExit(1);
      }
    };
    // (fable #705: a pool task's future does not wait in its destructor. The samples' host work reads contact, the
    // order, the mmCIF template and the slots - all declared above this guard, so on any way out of this scope it has
    // ended before they go)
    struct JoinHostWork {
      std::vector<std::future<void>>& v;
      ~JoinHostWork() { for (auto& w : v) if (w.valid()) w.wait(); }
    } joinHostWork{hostWork};
    const bool shortHereAll = shortPair((size_t)t.n * t.n, t.C);
    const bool fastLaunchFirst = confFastOn && confDeferOn && !structural && shardedConf.empty() && !shortHereAll &&
                                 !(M.flag("trunk.dialect.chaiConfidence")) && cn > 0;
    if (fastLaunchFirst) {
      if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));
      std::vector<std::unique_ptr<SampleDone>> samplesFast(cn);
      const std::string* contactTextPtr = nullptr;
      const std::vector<double>* maxContactPtr = nullptr;
      // Runs on its own thread beside head 0's GPU launch: must never touch scratch<>() or STREAM.
      auto startAllScoring = [&] {
        if (atomsPreFuture.valid()) atomsPreFuture.get();
        const FoldAtoms& fa = foldAtoms();
        pdbTemplate();
        structureOrder();
        if (contactAsyncStarted) contact = contactFuture.get().contact;
        if (!contactAsyncStarted && contactOnce && many && !contact.empty() && !contactText.valid())
          contactText = std::async(std::launch::async, [&contact, n = t.n] { return renderMatrix2(contact, n); }).share();
        contactTextPtr = contactAsyncStarted && !contactFuture.get().text.empty() ? &contactFuture.get().text : nullptr;
        maxContactPtr = contactAsyncStarted && !contactFuture.get().maxContact.empty() ? &contactFuture.get().maxContact : nullptr;
        for (int j = 0; j < (int)cn; ++j) {
          auto d = std::make_unique<SampleDone>();
          d->sd = runs[c0 + j].first; d->sk = runs[c0 + j].second; d->k = j;
          if (many) {
            std::string tag = (seedList.size() > 1 ? "_seed" + std::to_string(d->sd) : std::string()) + "_sample" + std::to_string(d->sk);
            d->path = out == "/dev/null" ? out : stem + tag + ext;
          }
          SampleDone* dp = d.get();
          // (the positions copied here, not in the scoring's thread: the sample's structure is written from them without
          // waiting for its scores)
          dp->xk.assign(xs.begin() + (size_t)dp->k * atoms3, xs.begin() + (size_t)(dp->k + 1) * atoms3);
          dp->scoring = matrixjson::spawn([dp, &fa, cn] { return scoresfast::structureScoresFast(dp->xk, fa, (int)cn); });
          samplesFast[j] = std::move(d);
        }
      };
      auto finishSampleHost = [&](int k) {
        SampleDone* dp = samplesFast[k].get();
        done.push_back(std::move(samplesFast[k]));
        ConfDeferred* slot = &confSlots[k];
        hostWork.push_back(matrixjson::spawn([dp, slot, sampleHost, contactText, contactTextPtr, maxContactPtr] {
          sampleHost(dp, slot, contactText, contactTextPtr, maxContactPtr);
        }));
      };
      auto confStart = clock();
      // (the scoring started on its own thread while the first head is launched, not after it: at 200 tokens the five
      // heads take 6 ms and a sample's surface scan 5, so the last sample's scores were what the fold waited for)
      hostWork.reserve(hostWork.size() + cn);      // (no growth, so no throw, between a sample's start and its future's place here)
      std::future<void> scoringStarted;
      matrixjson::WaitAll waitScoring(scoringStarted);       // (it reads samplesFast and this block's pointers)
      scoringStarted = matrixjson::spawn(startAllScoring);
      const int nConfBlocks = confTomaPlan(t.n);     // (fable #1222: the head's blocks at the merged length; n where it is not merged)
      const bool useConfP8 = confP8On() && cn >= 2 && !proc().noFp8 && nConfBlocks >= 384 && lfmath::allowApprox2() &&
                             !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && TRUNK_PAIR16 && CONF_HALF &&
                             triP8Mode() > 0 && hopperKernels();
      static const bool confOptForGraph = !(getenv("AF3_CONF_OPT") && !atoi(getenv("AF3_CONF_OPT")));
      static const int confGraphEnv = getenv("AF3_CONF_GRAPH") ? atoi(getenv("AF3_CONF_GRAPH")) : 1;
      static const int confGraphMinN = getenv("AF3_CONF_GRAPH_MINN") ? atoi(getenv("AF3_CONF_GRAPH_MINN")) : 384;
      const bool useConfGraph = confGraphOn() && confOptForGraph && GRAPHS && cn >= 3 && !STAGES && !shortHereAll &&
                                (confGraphEnv >= 2 || t.n >= confGraphMinN) &&
                                !M.flag("trunk.dialect.confidenceGlobalNorm") &&
                                !M.flag("trunk.dialect.reembedConfidencePair") &&
                                !M.flag("trunk.dialect.chaiConfidence") &&
                                TRUNK_PAIR16 && CONF_HALF;
      const bool wantConfSp = fl90::spConfEnv() > 0 && spAllowedByMode && !sharded(t) && (fl90::spModeEnv() == 2 || fl90::spModeEnv() == 9) &&
                              fl90::spLm64Env() <= 0 && fast && hopperKernels() && lfmath::allowApprox2() &&
                              !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && TRUNK_PAIR16 && CONF_HALF &&
                              nConfBlocks == t.n && t.n >= fl90::spConfMinNEnv() && t.n <= fl90::flFastMax(!proc().noFp8);
      if (useConfP8) triP8BeginConf(true, nConfBlocks, wantConfSp ? (int)cn - 1 : 0);     // (AF3_CONF_TCI8 only where the sparse confidence head runs)
      const unsigned confSpCalls0 = fl90::SPARSE_CALLS;
#if LF_FL_SP_DYN
      const unsigned confSpDyn0 = fl90::SP_DYN_LAUNCHES, confSpList0 = fl90::SP_LIST_HITS;
#endif
      if (wantConfSp) {
        (void)fl90::spBufDev();
        if (fl90::spReuse()) {
          (void)fl90::spSlotBase();
          for (int si = fl90::SP_CONF_SLOT_BASE; si < fl90::SP_CONF_SLOT_BASE + fl90::SP_CONF_SLOT_CNT; ++si)
            fl90::SP_CHOSEN[si] = false;
        }
        fl90::SPARSE_PASS = true;
      }
      cudaGraphExec_t confGraph = nullptr;
      bool confGraphFailed = false;
      for (int k = 0; k < (int)cn; ++k) {
        if (wantConfSp) {
          fl90::SPARSE_SELECT_PASS = true;   // (before the reset, which may read it) fresh per-sample masks [0..cn-1] for independent 3D poses (eager == graph)
          fl90::spPassReset();
        }
        const float* xkSrc = xs.data() + (size_t)k * atoms3;
        float* beta = pinBeta + (size_t)k * nD * 3;
        for (int r = 0; r < nD; ++r) {
          if (pbMask[r]) {
            const float* src = xkSrc + (size_t)pbIdx[r] * 3;
            beta[r * 3] = src[0]; beta[r * 3 + 1] = src[1]; beta[r * 3 + 2] = src[2];
          } else {
            beta[r * 3] = beta[r * 3 + 1] = beta[r * 3 + 2] = 0.f;
          }
        }
        float* dBeta = scratch<float>("conf.beta", (size_t)nD * 3);
        CK(cudaMemcpyAsync(dBeta, beta, (size_t)nD * 3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        if (useConfP8) triP8OnPass(k);
        const bool last = c0 + k + 1 == runs.size();
        const bool consumeHere = !useConfGraph && last && lastGroup;
        if (useConfGraph && k == 0) SCRATCH_ASKED.clear();
        const int confCapK = (useConfP8 && tci8::measuring()) ? 2 : 1;
        if (useConfGraph && k >= confCapK && !confGraph && !confGraphFailed && sizeScratchForCapture()) {
          cudaGraph_t cg;
          CONF_DEFER = &confSlots[k];
          CONF_GRAPH_SKIP_D2H = true;
          CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
          confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, /*consumeTrunkPair=*/false, {}, /*needPde=*/false);
          CK(cudaStreamEndCapture(STREAM, &cg));
          CONF_GRAPH_SKIP_D2H = false;
          CONF_DEFER = nullptr;
          const cudaError_t made = cudaGraphInstantiate(&confGraph, cg, 0);
          CK(cudaGraphDestroy(cg));
          if (made == cudaErrorMemoryAllocation) {
            cudaGetLastError(); confGraph = nullptr; confGraphFailed = true;
            CONF_DEFER = &confSlots[k];
            confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, consumeHere, {}, /*needPde=*/false);
            CONF_DEFER = nullptr;
          } else {
            CK(made);
            CK(cudaGraphLaunch(confGraph, STREAM));
            confidenceEnqueueDeferD2H(confSlots[k]);
          }
        } else if (confGraph) {
          CK(cudaGraphLaunch(confGraph, STREAM));
          confidenceEnqueueDeferD2H(confSlots[k]);
        } else {
          CONF_DEFER = &confSlots[k];
          confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, consumeHere, {}, /*needPde=*/false);
          CONF_DEFER = nullptr;
        }
        if (!useConfGraph) releaseConcatCopies();
        memReport("confidence");
        if (k == 0) scoringStarted.get();
        finishSampleHost(k);
      }
      if (confGraph) { CK(cudaGraphExecDestroy(confGraph)); confGraph = nullptr; }
      if (wantConfSp) {
        fl90::SPARSE_PASS = false;
        fl90::SPARSE_SELECT_PASS = true;
        if (getenv("AF3_FL_SP_TRACE") && atoi(getenv("AF3_FL_SP_TRACE"))) {
          fprintf(stderr, "[FL_SP_CONF_TRACE] n=%d conf_sp_calls=%u conf_tci8=%d\n",
                  t.n, fl90::SPARSE_CALLS - confSpCalls0, (int)(useConfP8 && confTci8Env() > 0));
#if LF_FL_SP_DYN
          fprintf(stderr, "[FL_SP_DYN_CONF_TRACE] dyn_launches=%u list_hits=%u\n",
                  fl90::SP_DYN_LAUNCHES - confSpDyn0, fl90::SP_LIST_HITS - confSpList0);
#endif
        }
      }
      if (useConfGraph) releaseConcatCopies();
      if (useConfP8) triP8EndFold();
      CK(cudaEventSynchronize(confSlots[cn - 1].ev));
      confMs += ms(confStart, clock());
    } else {
    if (atomsPreFuture.valid()) atomsPreFuture.get();
    const FoldAtoms& fa = foldAtoms();                     // (built here, before any thread reads it)
    pdbTemplate();
    structureOrder();
    if (contactAsyncStarted) contact = contactFuture.get().contact;
    if (!contactAsyncStarted && contactOnce && many && !contact.empty() && !contactText.valid())
      contactText = std::async(std::launch::async, [&contact, n = t.n] { return renderMatrix2(contact, n); }).share();
    const std::string* contactTextPtr = contactAsyncStarted && !contactFuture.get().text.empty() ? &contactFuture.get().text : nullptr;
    const std::vector<double>* maxContactPtr = contactAsyncStarted && !contactFuture.get().maxContact.empty() ? &contactFuture.get().maxContact : nullptr;
    std::vector<std::unique_ptr<SampleDone>> samplesD(cn);
    for (int k = 0; k < (int)cn; ++k) {
      auto d = std::make_unique<SampleDone>();
      d->sd = runs[c0 + k].first; d->sk = runs[c0 + k].second; d->k = k;
      d->xk.assign(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3);
      if (!structural)
        d->scoring = std::async(std::launch::async, [dp = d.get(), &fa, cn] { return scoresfast::structureScoresFast(dp->xk, fa, (int)cn); });
      samplesD[k] = std::move(d);
    }
    auto post = [&](std::unique_ptr<SampleDone> d, ConfidenceOut ck, ConfDeferred* slot = nullptr) {
      if (!slot) d->ck = std::move(ck);
      if (many) {
        std::string tag = (seedList.size() > 1 ? "_seed" + std::to_string(d->sd) : std::string()) + "_sample" + std::to_string(d->sk);
        d->path = out == "/dev/null" ? out : stem + tag + ext;
      }
      SampleDone* dp = d.get(); done.push_back(std::move(d));
      hostWork.push_back(std::async(std::launch::async, [dp, slot, sampleHost, contactText, contactTextPtr, maxContactPtr] {
        sampleHost(dp, slot, contactText, contactTextPtr, maxContactPtr);
      }));
    };
    ConfDeferred* lastDeferSlot = nullptr;
    auto confStart = clock();
    for (int k = 0; k < (int)cn; ++k) {
      auto d = std::move(samplesD[k]);
      std::vector<float>& xk = d->xk;
      auto startScoring = [&] { d->scoring = std::async(std::launch::async, [dp = d.get(), &fa, cn] { return scoresfast::structureScoresFast(dp->xk, fa, (int)cn); }); };
      auto s1 = clock();
      // pseudo-beta off the structure, then the confidence head
      float* beta = pinBeta + (size_t)k * nD * 3;
      // (rf3's head too: its distance embedding reads atomworks' representative atom - CB, CA for glycine, C4/C2 for a
      // nucleotide - which is this pseudo-beta; it read CA here, pae 0.11 / pde 0.16 off stock RF3 on a plain protein,
      // sokrypton/alphafold3 cc727dd. confidenceCaDgram keeps rf3's own binning)
      for (int r = 0; r < nD; ++r) for (int a = 0; a < 3; ++a)
        beta[r * 3 + a] = pbMask[r] ? xk[(size_t)pbIdx[r] * 3 + a] : 0.f;
      float* dBeta = scratch<float>("conf.beta", (size_t)nD * 3);
      CK(cudaMemcpyAsync(dBeta, beta, (size_t)nD * 3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      ConfidenceOut ck;
      bool deferHere = false;
      if (structural) {
        // OpenDDE's head on the RESIDUES (native OpenDDE v1's pair_output_space "residue": select_pair_output_branch hands
        // the confidence head the trunk's residue single and pair from before the structural expansion, the residue
        // s_inputs, each residue's distogram representative atom - its pseudo-beta - and no structural attention bias;
        // its PAE comes out residue by residue). It ran on the structural sub-tokens here, as af3-any-model's
        // opendde_confidence does: on a 60-residue chain pLDDT 88.2 against native's 75.8-78.0, and a confidence that
        // barely moved between samples (9yw4: pTM 0.65 for samples at TM 0.47 and 0.86, native 0.65-0.82), so the
        // ranking picked by the disorder term alone. The sample's atoms first, onto the residues' dense slots
        const int* gather = M.i("structural.residueAtomGather");
        std::vector<float> xr((size_t)t.n * dense * 3, 0.f);
        for (size_t a = 0; a < (size_t)t.n * dense; ++a) {
          if (gather[a] < 0) continue;
          for (int d = 0; d < 3; ++d) xr[a * 3 + d] = xk[(size_t)gather[a] * 3 + d];
        }
        xk = std::move(xr);
        startScoring();              // (the residues' atoms, as written)
        const int* rpb = M.i("batch.tokenAtomsToPseudoBeta.indices"); const float* rpm = M.f("batch.tokenAtomsToPseudoBeta.mask");
        std::vector<float> rbeta((size_t)t.n * 3, 0.f);
        for (int r = 0; r < t.n; ++r) if (rpm[r]) for (int d = 0; d < 3; ++d) rbeta[r * 3 + d] = xk[(size_t)rpb[r] * 3 + d];
        float* dRBeta = scratch<float>("conf.rbeta", rbeta.size());
        CK(cudaMemcpyAsync(dRBeta, rbeta.data(), rbeta.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        const float* resPair = t.pair; float* widened = nullptr;
        if (TRUNK_PAIR16) {          // (the head reads an f32 pair)
          const size_t pc = (size_t)t.n * t.n * t.C;
          widened = dalloc(pc);
          WITH_P16(fromBf16K<PT><<<blocks(pc), 256, 0, STREAM>>>(reinterpret_cast<const PT*>(t.pair), widened, pc));
          resPair = widened;
        }
        DdeConfidence dc = ddeConfidence(resPair, t.single, t.targetFeat, dRBeta, t.seqMask, t.pairMask, nullptr,
                                         t.n, dense, t.n, false, true);
        if (widened) { CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(widened)); }
        ck.plddt = std::move(dc.plddt);
        ck.pae = std::move(dc.pae); ck.pde = std::move(dc.pde);
        std::vector<float> term = std::move(dc.tmTerm), chainTerm = std::move(dc.tmChain);
        const std::vector<char> frame = tokenFrameMask(t.n);   // (pTM's anchors: AF3's pae_single_mask)
        auto reduce = [&](bool interOnly) {
          double bestTm = -1e30; bool any = false;
          for (int i = 0; i < t.n; ++i) {
            if (!frame[i]) continue;
            double tot = 0; int cnt = 0;
            for (int j = 0; j < t.n; ++j) {
              if (interOnly && resAsym[i] == resAsym[j]) continue;
              tot += term[(size_t)i * t.n + j]; ++cnt;
            }
            if (cnt && std::isnan(tot / cnt)) return (double)NAN;
            if (cnt) { any = true; bestTm = std::max(bestTm, tot / cnt); }
          }
          return any ? bestTm : NAN;
        };
        ck.ptm = reduce(false); ck.iptm = familyIptm(reduce(true));
        ck.tmTerm = std::move(chainTerm);   // (the chain-level scores' term: ConfidenceOut's)
        const float* am = M.f("batch.predDenseAtomMask");
        double sum = 0, count = 0;
        for (size_t a = 0; a < ck.plddt.size(); ++a) if (am[a]) { sum += ck.plddt[a]; count += 1; }
        ck.meanPlddt = sum / std::max(count, 1.0);
      } else {
        if (!shardedConf.empty()) { ck = std::move(shardedConf[k]); }      // (made on every GPU above)
        else {
        if (!t.pair) unparkFromHost(t.pair, (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4));    // (parked for the sampler)
        // the last confidence call of a fold short of room works in the trunk's pair (nothing reads it after); 🔴 and
        // every one before it, short of room, parks the trunk's pair in host memory once the head has copied it (the
        // next sample's call unparks it, above): the head's own pair beside the trunk's, and its triangle's b, did not
        // fit - 12,416 tokens on a 97.8 GB GH200 passed the fit check, folded its trunk in 50 minutes, and ran out in
        // the first sample's confidence head (two 39.5 GB pairs and a 19.7 GB b, 2026-12-01)
        bool last = c0 + k + 1 == runs.size();
        const bool shortHere = shortPair((size_t)t.n * t.n, t.C);
        const size_t trunkPairB = (size_t)t.n * t.n * t.C * (TRUNK_PAIR16 ? 2 : 4);
        deferHere = confDeferOn && !shortHere && !(M.flag("trunk.dialect.chaiConfidence"));
        CONF_DEFER = deferHere ? &confSlots[k] : nullptr;
        ck = confidenceHead(t.pair, t.single, t.targetFeat, dBeta, t.seqMask, t.pairMask, t.n, last && shortHere,
                            [&] {     // (only where what the head still makes - its triangle's b, a whole bf16 pair - would not fit
                                      // beside it: parked where it was not needed, 4,096 tokens on an A100 spent 4.8 s more in the head)
                              if (last || !shortHere) return;
                              size_t f, tt; deviceMemInfo(&f, &tt);
                              if (f < (size_t)t.n * t.n * t.C * 2 + spareKept(tt, 20)) parkToHost(t.pair, trunkPairB);
                            }, /*needPde=*/false);
        CONF_DEFER = nullptr;
        // ...and short of room, the head's own pair goes once its sample is scored, or the next sample's call holds it
        // beside the unparked trunk pair and its triangle's b: 7,936 tokens on a 40 GB A100 ran out there, "trib.bbf
        // wants 16.12 GB" with conf.pair's 16.12 still held from the sample before (2026-12-01)
        if (shortHere) releaseScratch({ "conf.pair" });
        // (and its heads' row chunks, over 1 GB: the next sample's blocks take the whole forms that fitted without them)
        if (shortHere) releaseScratch({ "conf.ln", "conf.ln2", "conf.own", "conf.sym", "conf.symT", "conf.logits", "conf.interLogits" });
        releaseConcatCopies(); memReport("confidence");
        }
      }
      if (deferHere) {                 // (queued: finishes on its own thread once its GPU copy event completes)
        lastDeferSlot = &confSlots[k];
        post(std::move(d), ConfidenceOut{}, lastDeferSlot);
        continue;
      }
      confMs += ms(s1, clock());
      post(std::move(d), std::move(ck));
    }
    if (lastDeferSlot) {
      CK(cudaEventSynchronize(lastDeferSlot->ev));
      confMs += ms(confStart, clock());
    }
    }
    // (a writer that cannot write its file says which, and ends the job: colabfold-cuda#6)
    for (auto& w : hostWork) try { w.get(); } catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
    pvOverflow = fl90::pvOverflowed();
    {   // (#773 test injector, AF3_PV_FORCE_BATCH=<index>: a hit that was not one at that batch of a group's first run)
      static const int forceBatch = getenv("AF3_PV_FORCE_BATCH") ? atoi(getenv("AF3_PV_FORCE_BATCH")) : -1;
      if (forceBatch >= 0 && !pvOverflow && !pvRedo && fl90::PV_HACC_USED && !fl90::PV_HACC_OFF && c0 == (size_t)forceBatch * perBatch) pvOverflow = true;
    }
    if (pvOverflow) {
      if (pvRedo) { fprintf(stderr, "half-precision accumulators overflowed in a group's second run\n"); lfExit(1); }
      unsigned tMask = 0u; int tMax = 0;
      tk90::tokOvfDiag(tMask, tMax);
      if (tMask) {
        fprintf(stderr, "  diag: tok_s192_ovf_mask=0x%x max_abs_s=%d\n", tMask, tMax);
      }
      {
        unsigned dMask = 0u;
        CK(cudaMemcpyFromSymbol(&dMask, fl90::LF_FL_DIFF_HACC8_OVF, sizeof(dMask)));
        if (dMask) {
          fprintf(stderr, "  diag: diff_hacc8_ovf_mask=0x%x\n", dMask);
          unsigned z0 = 0u;
          CK(cudaMemcpyToSymbol(fl90::LF_FL_DIFF_HACC8_OVF, &z0, sizeof(z0)));
        }
      }
      fprintf(stderr, "warning: seed %llu: half-precision accumulators overflowed; running this seed%s again with "
              "FP32 accumulators and native math\n", (unsigned long long)seedGroups[gi][0], seedGroups[gi].size() > 1 ? "'s group" : "");
      fl90::PV_HACC_OFF = true; ++pvRedone;
      break;                         // (#773: the group's later batches are not run; the whole group runs again)
    }
    int batchBestDeferredSlot = -1;
    for (auto& dp : done) {          // (in sample order: the lines, the ranking and the best, as before - held for the group, #773)
      if (many) {
        // (ipTM only for a complex: one chain has none, and "nan" read as a fault)
        char ip[32] = ""; if (dp->ck.iptm == dp->ck.iptm) snprintf(ip, sizeof ip, "  ipTM %.4f", dp->ck.iptm);
        char head[160]; snprintf(head, sizeof head, "  seed %llu sample %d: mean pLDDT %.2f  pTM %.4f%s  ranking %.4f -> ", (unsigned long long)dp->sd,
                                 dp->sk, dp->ck.meanPlddt, dp->ck.ptm, ip, dp->score);
        gLines.push_back(std::string(head) + dp->path + "\n");
        char row[96]; snprintf(row, sizeof row, "%llu,%d,%.17g", (unsigned long long)dp->sd, dp->sk, dp->score);
        gRanking.push_back(row);
      }
      if (!std::isfinite(dp->score)) { fprintf(stderr, "sample %d: ranking score %f is not finite\n", dp->k, dp->score); lfExit(1); }
      if (dp->score > gBestScore || gX.empty()) {
        gBestScore = dp->score; gBest = dp->sk; gBestSeed = dp->sd; gConf = std::move(dp->ck); gX = std::move(dp->xk); gBestSS = dp->ss;
        batchBestDeferredSlot = dp->pairsDeferred ? dp->k : -1;
        gPaePin = gTmPin = nullptr;
      }
    }
    if (batchBestDeferredSlot >= 0) {
      // Single-batch last-group fold: confSlots stays untouched until writeConfidences(out) below, so read pin directly.
      if (lastGroup && c0 + perBatch >= runs.size()) {
        gPaePin = confidencePae(confSlots[batchBestDeferredSlot]);
        gTmPin = confidenceChainTerm(confSlots[batchBestDeferredSlot]);
      } else {
        confidenceCopyPairs(confSlots[batchBestDeferredSlot], gConf);
      }
    }
    }
    {
    bool bestHere = false;
    if (!pvOverflow) {               // (#773: every batch of the group has passed - its lines, its rows, and its best against the fold's)
      for (auto& l : gLines) fputs(l.c_str(), stdout);
      for (auto& r : gRanking) ranking.push_back(std::move(r));
      if (!gX.empty() && (gBestScore > bestScore || x.empty())) {
        bestScore = gBestScore; best = gBest; bestSeed = gBestSeed; conf = std::move(gConf); x = std::move(gX); bestSS = gBestSS;
        confPaePin = gPaePin; confTmPin = gTmPin;
        bestHere = true;
      }
    }
    // (the best's contact map is its own trunk's, one a seed: taken once the group is ranked, not copied - n x n floats -
    // at every new best. Nothing reads this group's after its host work is joined; its text's render is waited for)
    if (bestHere) {
      if (contactText.valid()) contactText.wait();
      bestContact = std::move(contact);
    }
    }
    for (auto& name : pending) {
      if (!pvOverflow && bestSeed == seedGroups[gi][0]) rename((name + ".part").c_str(), name.c_str());
      else unlink((name + ".part").c_str());
    }
    trunkMs += ms(f0, f1) + trunkThrownMs;
    if (lastGroup && !pvOverflow && !framesDir.empty()) {
      frames.finish();
      printf("frames: %d written, %d dropped\n", frames.written, TAP().dropped);
    }
    if (lastGroup && !pvOverflow && many && out != "/dev/null") {        // AlphaFold 3's ranking_scores.csv
      FILE* rf = openOut(stem + "_ranking_scores.csv", "w");
      fprintf(rf, "seed,sample,ranking_score\n");
      for (auto& r : ranking) fprintf(rf, "%s\n", r.c_str());
      const bool bad = ferror(rf) != 0;
      if (fclose(rf) != 0 || bad) { fprintf(stderr, "Error: cannot write %s_ranking_scores.csv\n", stem.c_str()); lfExit(1); }
    }
    if (structural) {
      DIFF_EXTRA_BIAS = nullptr;
      for (float* p : {st.single, st.pair, st.targetFeat, st.bias, st.seqMask, st.pairMask}) CK(cudaFree(p));
    }
    auto f2 = clock();
    auto f3 = f2;
    if (lastGroup && !pvOverflow) {      // (the fold's outputs, once its every seed has run)
    std::vector<size_t> order;
    try { order = writeStructure(out, x, conf.plddt.data()); }   // per-atom pLDDT in the B-factor column
    catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
    if (out != "/dev/null") {
      if (conf.pae.empty() && confPaePin)
        writeConfidencesRaw(out, order, t.n, dense, conf.plddt, confPaePin, confTmPin, bestContact, conf.ptm,
                            conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered);
      else
        writeConfidences(out, order, t.n, dense, conf.plddt, conf.pae, conf.tmTerm, bestContact, conf.ptm,
                         conf.iptm, bestScore, conf.meanPlddt, bestSS.clash, bestSS.disordered);
    }
    if (many) printf("  best: seed %llu sample %d\n", (unsigned long long)bestSeed, best);
    if (STAGES) {
      double total = 0; for (auto& [k, v] : STAGE_MS) total += v;
      for (auto& [k, v] : STAGE_MS) printf("  %-16s %9.1f ms  %4.1f%%\n", k.c_str(), v, 100 * v / total);
    }
    {
      char ip[32] = ""; if (conf.iptm == conf.iptm) snprintf(ip, sizeof ip, "  ipTM %.4f", conf.iptm);
      printf("mean pLDDT %.2f  pTM %.4f%s  -> %s\n", conf.meanPlddt, conf.ptm, ip, out.c_str());
    }
    printf("fold 1: trunk %.1f ms (%d passes%s), diffusion %.1f ms (%d steps x %d%s), confidence %.1f ms, total %.1f ms%s\n",
           trunkMs, passesRun, G > 1 ? (" x " + std::to_string(G) + " trunks").c_str() : "", diffMs, steps, samples,
           seedList.size() > 1 ? (" x " + std::to_string(seedList.size()) + " seeds").c_str() : "", confMs, ms(foldStart, f3),
           pvRedone ? " (pv-redo: includes a run thrown away)" : "");
    if (profiling) prof::stop(40);
    }
    destroyDiffusionGraphs(df);
    df.preSingle = df.preSnProj = nullptr;
    releaseScratch();      // the next fold's trunk starts from the card it had
    // (and rf3's chirality index, whose arrays were scratch: kept, the next fold read freed memory in chiralGradK - an
    // illegal address on every fold after the first - a batch's next input, a served job - since before the tcgen05 work)
    CHIRALITY = Chirality{};
    pvRedo = pvOverflow;
    if (pvOverflow) --gi;      // (the same group again)
  }
  processWarm = true;
  return 0;
  };
  // --detach-output: the last line is "af3: done" and stdout closes, so a caller reading it to its
  // end can return while the driver releases this process's device memory (0.25 s, the rest of the
  // exit); a batch reading it does
  if (!serveDir.empty()) {
    // A job's flags are a fold's own settings, as a cold fold takes them - --out, --samples, --steps, --recycles,
    // --seed, --seeds, --sigma-max, the sampler's (diffusionFlag), --frames, --af3-defaults, --recycle-tolerance,
    // --save-embeddings, --save-distogram, --chai-second-order - each job starting from the server's own; the precision
    // only where it is the server's. 🔴 ANY OTHER FLAG IS REFUSED BY NAME: this loop had no else, so --af3-defaults,
    // --recycle-tolerance, --save-* and --chai-second-order handed to a server (cf-af3 --server=<dir>) folded as
    // though they were not there
    const int steps0 = steps, recycles0 = recycles, samples0 = samples;
    const double sigmaMax0 = SAMPLER_SIGMA_MAX, tolerance0 = recycleTolerance; const DiffusionOptions diffusion0 = diffusion;
    const bool embeddings0 = saveEmbeddings, distogram0 = saveDistogram, secondOrder0 = CHAI_SECOND_ORDER;
    const int approx0 = approxLv;
    const bool toma0 = tomaOn, spatt0 = spattOn;
    const std::string msaDraw0 = MSA_DRAW;
    serveJobs(serveDir, "af3", [&](const std::string& input, const std::vector<std::string>& flags) {
      steps = steps0; recycles = recycles0; samples = samples0; out = "fold.pdb"; SAMPLER_SIGMA_MAX = sigmaMax0;
      MSA_DRAW = msaDraw0;
      diffusion = diffusion0; recycleTolerance = tolerance0;
      saveEmbeddings = embeddings0; saveDistogram = distogram0; CHAI_SECOND_ORDER = secondOrder0;
      framesDir.clear();
      lfmath::setApproxLevel(approx0);
      lfmath::setToma(toma0);
      lfmath::setSpatt(spatt0);
      fl90::resetJobPvHacc();
      bool jobSeed = false, jobDefaults = false, jobModelDefaults = false, setR = false, setS = false, setSteps = false;
      bool jobExactFlag = false, jobFastFlag = false, jobApproxPos = false, jobTomaFlag = false, jobSpattFlag = false;
      int jobApprox = -1;
      seed = seedArg; seedsArg = seedsArg0;
      for (auto& f : flags) {
        int lv = 0;
        const int pr = parseApproxFlag(f.c_str(), lv);
        if (pr < 0) return 1;
        if (pr > 0) { jobApprox = lv; jobApproxPos |= (lv > 0); }
        else if (int tr = parseTomaFlag(f.c_str())) { if (tr < 0) return 1; jobTomaFlag = true; }
        else if (int sr = parseSpattFlag(f.c_str())) { if (sr < 0) return 1; jobSpattFlag = true; }
        else if (!f.compare(0, 6, "--out=")) out = f.substr(6);
        else if (!f.compare(0, 10, "--samples=")) { samples = atoi(f.c_str() + 10); setS = true; }
        else if (!f.compare(0, 8, "--steps=")) { steps = atoi(f.c_str() + 8); setSteps = true; }
        else if (int r = diffusionFlag(f.c_str(), diffusion)) { if (r < 0) return 1; }
        else if (!f.compare(0, 12, "--sigma-max=")) SAMPLER_SIGMA_MAX = atof(f.c_str() + 12);
        else if (!f.compare(0, 9, "--frames=")) framesDir = f.substr(9);
        else if (!f.compare(0, 11, "--recycles=")) { recycles = atoi(f.c_str() + 11); setR = true; }
        else if (!f.compare(0, 7, "--seed=")) { seed = strtoull(f.c_str() + 7, nullptr, 10); jobSeed = true; }
        else if (!f.compare(0, 8, "--seeds=")) seedsArg = f.substr(8);
        else if (f == "--af3-defaults") jobDefaults = true;
        else if (f == "--defaults") jobModelDefaults = true;
        else if (!f.compare(0, 11, "--msa-draw=")) { if (!msaDrawFlag(f.substr(11))) return 1; }
        else if (!f.compare(0, 20, "--recycle-tolerance=")) recycleTolerance = atof(f.c_str() + 20);
        else if (f == "--save-embeddings") saveEmbeddings = true;
        else if (f == "--save-distogram") saveDistogram = true;
        else if (f == "--chai-second-order") CHAI_SECOND_ORDER = true;
        else if (f == "--fold") {}
        else if (f == "--fast" || f == "--exact") {
          jobExactFlag |= (f == "--exact");
          jobFastFlag |= (f == "--fast");
          if ((f == "--exact") == fast) {
            fprintf(stderr, "%s: this server folds on the %s path - start one with%s --exact for this fold\n", f.c_str(),
                    fast ? "fast" : "float32 (--exact)", fast ? "" : "out");
            return 1;
          }
        }
        else {
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --samples, --steps, "
                          "--recycles, --seed(s), the sampler's, --frames, --defaults, --af3-defaults, --msa-draw, --recycle-tolerance, --save-*, "
                          "--chai-second-order, --approx[=0|1|2|3], --spatt, --toma); the rest are the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      if (jobExactFlag && jobFastFlag) { fprintf(stderr, "Error: --fast and --exact are the two precisions: give one\n"); return 1; }
      if (jobExactFlag && jobApproxPos) { fprintf(stderr, "Error: --exact and --approx cannot be combined (give one)\n"); return 1; }
      if (jobExactFlag && jobTomaFlag) { fprintf(stderr, "Error: --exact and --toma cannot be combined\n"); return 1; }
      if (jobExactFlag && jobSpattFlag) { fprintf(stderr, "Error: --exact and --spatt cannot be combined\n"); return 1; }
      if (jobApproxPos && !fast) {
        fprintf(stderr, "Error: --approx: this server folds on the float32 (--exact) path - start one without --exact for --approx\n");
        return 1;
      }
      const int effApprox = jobApprox >= 0 ? jobApprox : approx0;
      const bool effToma = jobTomaFlag || toma0;
      if (effToma && !fast) {
        fprintf(stderr, "Error: --toma: this server folds on the float32 (--exact) path - start one without --exact for --toma\n");
        return 1;
      }
      if (effToma && effApprox < 2) {
        fprintf(stderr, "Error: --toma requires --approx=2 or --approx=3 (no silent promotion)\n");
        return 1;
      }
      const bool effSpatt = jobSpattFlag || spatt0;
      if (effSpatt && !fast) {
        fprintf(stderr, "Error: --spatt: this server folds on the float32 (--exact) path - start one without --exact for --spatt\n");
        return 1;
      }
      if (effSpatt && effApprox < 2) {
        fprintf(stderr, "Error: --spatt requires --approx=2 or --approx=3 (no silent promotion)\n");
        return 1;
      }
      lfmath::setApproxLevel(effApprox);
      lfmath::setToma(effToma);
      lfmath::setSpatt(effSpatt);
      if (jobDefaults && jobModelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
      if (jobDefaults) { if (!setR) recycles = 10; if (!setS) samples = 5; }     // (as --af3-defaults does a cold fold)
      if (jobModelDefaults && !applyRunDefaults(family, setR, setS, setSteps, recycles, samples, steps)) return 1;
      if (!framesDir.empty() && !framesDirReady(framesDir)) return 1;
      seedGiven = jobSeed; seedNow = jobSeed ? seed : seedArg;
      inputs = {input}; outs = {out};
      int seg = (int)M.segs.size();
      int code = runInput(0);
      CK(cudaDeviceSynchronize());
      freeTrunk(t); CHIRALITY = Chirality{};
      forgetEntries(M.unload(seg));
      lfmath::setApproxLevel(approx0);
      lfmath::setToma(toma0);
      lfmath::setSpatt(spatt0);
      fl90::resetJobPvHacc();
      return code;
    });
    return 0;
  }
  bool detach = false;
  for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--detach-output")) detach = true;
  for (size_t which = 0; which < inputs.size(); ++which) {
    fl90::resetJobPvHacc();
    int seg = (int)M.segs.size();
    int code = runInput(which);
    if (code) return code;
    if (which + 1 < inputs.size()) {       // the next input reads its own fields afresh
      CK(cudaDeviceSynchronize());
      freeTrunk(t);
      CHIRALITY = Chirality{};
      forgetEntries(M.unload(seg));
    }
  }
  if (detach) { printf("af3: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return 0;
}

// `af3 --job=<job.json> --out=<pdb>` (any first argument that is a flag): the whole protocol in this one process -
// the weights fetched, the input featurised in-process while the device starts, the fold (cpp/featurise/standalone.h);
// `af3 <featurised dir> ...` and `af3 - --serve=<dir>` as before
int main(int argc, char** argv) {
  // Validate mutually exclusive mode flags and client-side --no-fp8 before processSettings(), mg::launch(), or standalone::main().
  {
    bool hasExact = false, hasFast = false, hasApproxPos = false, hasApprox = false, hasToma = false, hasSpatt = false, hasServer = false, hasNoFp8 = false;
    int mainApproxLv = 0;
    for (int i = 1; i < argc; ++i) {
      int lv = 0;
      const int pr = parseApproxFlag(argv[i], lv);
      if (pr < 0) return 1;
      if (pr > 0) { hasApprox = true; mainApproxLv = lv; hasApproxPos |= (lv > 0); }
      else if (int tr = parseTomaFlag(argv[i])) { if (tr < 0) return 1; hasToma = true; }
      else if (int sr = parseSpattFlag(argv[i])) { if (sr < 0) return 1; hasSpatt = true; }
      else if (!strcmp(argv[i], "--exact")) hasExact = true;
      else if (!strcmp(argv[i], "--fast")) hasFast = true;
      else if (!strncmp(argv[i], "--server=", 9)) hasServer = true;
      else if (!strcmp(argv[i], "--no-fp8")) hasNoFp8 = true;
    }
    if (hasExact && hasFast) { fprintf(stderr, "Error: --fast and --exact are the two precisions: give one\n"); return 1; }
    if (hasExact && hasApproxPos) { fprintf(stderr, "Error: --exact and --approx cannot be combined (give one)\n"); return 1; }
    if (hasExact && hasToma) { fprintf(stderr, "Error: --exact and --toma cannot be combined\n"); return 1; }
    if (hasToma && ((!hasServer && mainApproxLv < 2) || (hasServer && hasApprox && mainApproxLv < 2))) {
      fprintf(stderr, "Error: --toma requires --approx=2 or --approx=3 (no silent promotion)\n");
      return 1;
    }
    if (hasExact && hasSpatt) { fprintf(stderr, "Error: --exact and --spatt cannot be combined\n"); return 1; }
    if (hasSpatt && ((!hasServer && mainApproxLv < 2) || (hasServer && hasApprox && mainApproxLv < 2))) {
      fprintf(stderr, "Error: --spatt requires --approx=2 or --approx=3 (no silent promotion)\n");
      return 1;
    }
    if (hasServer && hasNoFp8) {
      fprintf(stderr, "Error: --no-fp8 is a server startup precision setting and cannot be sent per job via --server= (start a server with --no-fp8)\n");
      return 1;
    }
  }
  processSettings(argc, argv);      // (the process's own flags, out of argv - before the ranks fork: common.cuh)
  // --score-pdb=FILE scores a structure and folds nothing: straight to it, past the job front end (which would ask for a job)
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], "--score-pdb=", 12)) return scorePdbMain(argv[i] + 12);
  {
    const int world = mg::gpusArg(argc, argv);   // --gpus=N|all: one fold across several GPUs (before any CUDA call: multigpu.cuh)
    if (world > 1)
      for (int i = 1; i < argc; ++i)
        if (!strncmp(argv[i], "--serve", 7) ||
            !strncmp(argv[i], "--save-", 7) || !strncmp(argv[i], "--frames", 8) || !strncmp(argv[i], "--recycle-tolerance", 19)) {
          fprintf(stderr, "several GPUs fold one job at a time: no %s\n", argv[i]); return 1;
        }
    mg::launch(world);
  }
  lf::standalone::WIDE_TOKENS = true;
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("af3", argc, argv, foldMain);
  return foldMain(argc, argv);
}
