// Shared infrastructure: the exported model file, device weights, scratch, cuBLAS.
#pragma once
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include "zstream.cuh"
#include <cerrno>
#include <charconv>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <array>
#include <limits>
#include <map>
#include <deque>
#include <tuple>
#include <sstream>
#include <thread>
#include <mutex>
// LF_TLS: thread_local in a binary that runs several folds on threads of one process (af2's --multi, which
// defines it before including this), nothing anywhere else - AF3's helper threads read these as the process's
#ifndef LF_TLS
#define LF_TLS
#endif
#include <condition_variable>
#include <string>
#include <type_traits>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); lfExit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, __FILE__, __LINE__); lfExit(1); } } while (0)

using half = __half;
inline LF_TLS cublasHandle_t H;
inline LF_TLS cudaStream_t STREAM = cudaStreamPerThread;
// A SECOND STREAM for work a step can run beside its main chain (the denoiser's conditioning beside the atom encoder; a
// block's transition beside its attention where the transition reads the block's input): its own cuBLAS handle and
// workspace - cublasSetStream on H would drop H's workspace, which the graph capture needs, and two GEMMs at once cannot
// share one. Side{after}: the launches that follow go to the second stream, starting once `after` (an event recorded on
// the main stream) has passed; join() puts them back and makes the main stream wait for them. In a capture these are the
// graph's edges; eager, real waits. The arithmetic is the main chain's own - only its order in time changes.
struct SideStream { cudaStream_t s = nullptr; cublasHandle_t h = nullptr; cudaEvent_t ev[4] = {}; };
inline SideStream& sideStream() {
  static LF_TLS SideStream x;
  if (!x.s) {
    if (cudaStreamCreateWithFlags(&x.s, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&x.h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "no second stream\n"); exit(1); }
    cublasSetStream(x.h, x.s);
    cublasMath_t mode; if (cublasGetMathMode(H, &mode) == CUBLAS_STATUS_SUCCESS) cublasSetMathMode(x.h, mode);
    void* ws = nullptr;
    if (cudaMalloc(&ws, 64 << 20) != cudaSuccess || cublasSetWorkspace(x.h, ws, 64 << 20) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "no second stream's workspace\n"); exit(1); }
    for (auto& e : x.ev) if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { fprintf(stderr, "no event\n"); exit(1); }
  }
  return x;
}
struct Side {
  cudaStream_t mainS = nullptr; cublasHandle_t mainH = nullptr; cudaEvent_t done = nullptr; bool on = false;
  Side() {}
  Side(const Side&) = delete; Side& operator=(const Side&) = delete;      // (one owner: its destructor joins)
  Side(cudaEvent_t after, cudaEvent_t doneEv) : mainS(STREAM), mainH(H), done(doneEv), on(true) {
    SideStream& x = sideStream();
    if (cudaStreamWaitEvent(x.s, after, 0) != cudaSuccess) { fprintf(stderr, "second stream: wait\n"); exit(1); }
    STREAM = x.s; H = x.h;
  }
  // back to the main stream; wait: it waits here for the side's work (else the caller waits on `done` where it needs it)
  void join(bool wait = true) {
    if (!on) return;
    on = false;
    if (cudaEventRecord(done, STREAM) != cudaSuccess) { fprintf(stderr, "second stream: record\n"); exit(1); }
    STREAM = mainS; H = mainH;
    if (wait && cudaStreamWaitEvent(mainS, done, 0) != cudaSuccess) { fprintf(stderr, "second stream: join\n"); exit(1); }
  }
  ~Side() { join(); }
};
inline bool capturingNow() {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(STREAM, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
struct PackStreamScope {
  cudaStream_t st = STREAM;
  bool relaxed = false;
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  PackStreamScope() {
    if (capturingNow()) {
      if (cudaThreadExchangeStreamCaptureMode(&saved) != cudaSuccess) { fprintf(stderr, "pack stream: exchange\n"); exit(1); }
      relaxed = true;
      static LF_TLS cudaStream_t side = nullptr;
      if (!side && cudaStreamCreate(&side) != cudaSuccess) { fprintf(stderr, "pack stream: create\n"); exit(1); }
      st = side;
    }
  }
  ~PackStreamScope() {
    if (relaxed) {
      if (cudaStreamSynchronize(st) != cudaSuccess) { fprintf(stderr, "pack stream: sync\n"); exit(1); }
      if (cudaThreadExchangeStreamCaptureMode(&saved) != cudaSuccess) { fprintf(stderr, "pack stream: restore\n"); exit(1); }
    }
  }
};
// whether this (captured) step may use the second stream: made in an EAGER step - cuBLAS cannot create a handle inside a
// capture - so a step forks only once an eager one has run with the switch on
inline LF_TLS bool SIDE_READY = false;
inline bool sideForCapture(bool wanted) {
  if (!wanted) return false;
  if (!capturingNow()) { sideStream(); SIDE_READY = true; return false; }
  return SIDE_READY;
}
// process-wide, NOT thread_local: af2's --multi folds several models on threads of one process, and a device-wide
// synchronisation (cudaDeviceSynchronize, cudaFree, cudaMalloc) on one thread while another captures a graph breaks
// the capture ("operation not permitted when stream is capturing"). A capture holds this; so does every such call
inline std::recursive_mutex CAPTURE_MU;
inline cudaError_t lfFree(void* p) {
  std::lock_guard<std::recursive_mutex> l(CAPTURE_MU);
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  const bool rel = capturingNow();
  if (rel) cudaThreadExchangeStreamCaptureMode(&saved);
  cudaError_t e = cudaFree(p);
  if (rel) cudaThreadExchangeStreamCaptureMode(&saved);
  return e;
}
inline cudaError_t lfDeviceSynchronize() { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaDeviceSynchronize(); }
template <class T> inline cudaError_t lfMalloc(T** p, size_t n) {
  std::lock_guard<std::recursive_mutex> l(CAPTURE_MU);
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  const bool rel = capturingNow();
  if (rel) cudaThreadExchangeStreamCaptureMode(&saved);
  cudaError_t e = cudaMalloc(p, n);
  if (rel) cudaThreadExchangeStreamCaptureMode(&saved);
  return e;
}
template <class T> inline cudaError_t lfMallocHost(T** p, size_t n) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaMallocHost(p, n); }
inline cudaError_t lfFreeHost(void* p) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaFreeHost(p); }
// ...and each thread's job log: serveJobs points a job's output at its log by dup2 on the process's stdout and stderr,
// which threads cannot share; under --multi it sets lfio::log instead, and the AF2 build reads stdout, stderr and
// printf through it (af2/src/af2.cu). Elsewhere nothing reads it
#ifndef LF_LOG_DECLARED
namespace lfio { inline LF_TLS FILE* log = nullptr; inline LF_TLS bool perThread = false; }
#endif
// 🔴 A FATAL ERROR ENDS THE PROCESS WITH _exit, AND A SERVED JOB'S .done SAYS SO FIRST. exit() runs the static
// destructors and the CUDA runtime's teardown while other threads - a background weight upload, the frame tap, --multi's
// folds - still run and hold their locks, and it can hang there: a Mol-1 server on a GH200 printed "out of device memory"
// for its second job and then neither exited nor answered for two hours, its client waiting on a .done nobody wrote.
// lfExit flushes the job's log, writes the job's .done with the code (serveJobs sets lfdone::path for the job it runs),
// and _exits - so a client sees a failed job at once, and served.py the process gone. The job's log is also copied to the
// process's own stderr (lfdone::console): cf-ef2 --batch's client is a thread of this process, and ends with it.
namespace lfdone { inline LF_TLS std::string path, log; inline LF_TLS int console = -1; }
[[noreturn]] inline void lfExit(int code) {
  fflush(stdout); fflush(stderr);
  if (!lfdone::path.empty()) {
    std::string tmp = lfdone::path + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "w")) { fprintf(f, "%d\n", code); fclose(f); rename(tmp.c_str(), lfdone::path.c_str()); }
  }
  if (lfdone::console >= 0) {
    std::ifstream log(lfdone::log);
    for (std::string line; std::getline(log, line);) dprintf(lfdone::console, "%s\n", line.c_str());
  }
  _exit(code);
}

// a file a fold writes its results to, or a sentence naming it and the job's end (colabfold-cuda#6: an unchecked fopen
// crashed the process when --out named a folder that did not exist)
inline FILE* openOut(const std::string& path, const char* mode) {
  FILE* f = fopen(path.c_str(), mode);
  if (!f) { fprintf(stderr, "Error: cannot write %s: %s\n", path.c_str(), strerror(errno)); lfExit(1); }
  return f;
}
// ---------------------------------------------------------------- process settings
// What a command line fixes for the whole process: taken OUT of argv by processSettings(), the first statement of every
// port's main - before --gpus forks the ranks (each inherits them) and before anything reads one - and read through
// proc() after it, never at static initialisation (a namespace-scope initialiser runs before main and would see the
// defaults). Nothing changes them afterwards.
struct ProcessSettings {
  bool noFp8 = false;            // --no-fp8: no FP8 form on any card (fp8Tensor() false)
  bool mem = false;              // --mem: device memory in use at each phase, and the largest scratch buffers
};
inline ProcessSettings& processSettingsHeld() { static ProcessSettings s; return s; }   // (processSettings() alone sets it)
inline const ProcessSettings& proc() { return processSettingsHeld(); }
// Both taken out of argv (argc and argv rewritten), whichever port's command line it is.
inline void processSettings(int& argc, char** argv) {
  ProcessSettings& s = processSettingsHeld();
  int kept = 1;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-fp8")) s.noFp8 = true;
    else if (!strcmp(argv[i], "--mem")) s.mem = true;
    else argv[kept++] = argv[i];
  }
  argc = kept;
  argv[argc] = nullptr;
}
// Deliberate software function/algorithm approximation policy (--approx, off by default in managed ports):
// -1 = unmanaged (legacy ports such as AF2/EF2 until ported; preserves their existing behavior, denies new opt-ins)
//  0 = managed plain (native CUDA math at the selected precision; no software function replacements or env overrides)
//  1 = managed --approx / --approx=1 (explicit opt-in for software function approximations such as fast attention exp2)
//  2 = managed --approx=2 (experimental opt-in approximations; inherits level 1, orthogonal to --no-fp8; full MSA + unmerged trunk)
//  3 = managed --approx=3 (research-only workload reductions such as late MSA row reduction and trunk key merging; inherits level 2)
namespace lfmath {
inline LF_TLS int APPROX_MODE = -1;
inline LF_TLS bool TOMA_OPT = false;   // (--toma: explicit opt-in for token/atom/confidence merging; requires --approx >= 2)
inline bool approxManaged() { return APPROX_MODE >= 0; }
inline int approxLevel() { return APPROX_MODE > 0 ? APPROX_MODE : 0; }
inline bool allowApprox() { return APPROX_MODE > 0; }
inline bool allowApprox2() { return APPROX_MODE >= 2; }
inline bool allowReducedWork() { return APPROX_MODE >= 3; }
inline void setToma(bool on) { TOMA_OPT = on; }
inline bool tomaRequested() { return TOMA_OPT; }
inline bool allowToma() { return APPROX_MODE >= 2 && TOMA_OPT; }
// (#405 / #1114: fine-sigma diffusion band for steps ending below AF3_ATOM_LATE_SIGMA (default 0.08 A on levels[step]):
//  native FP8 atom attention and atom FFN (AF3_ATOM_FFN_LATE1A=1 default; =0 keeps all-step e4m3) switch back to f16)
inline LF_TLS bool DIFF_LATE_1A = false;
inline LF_TLS bool DTRIM_LATE = false;
inline LF_TLS int DT_BLK = -1;      // (#1234: the token transformer's block whose kernels are being launched; -1 outside its loop)
inline LF_TLS bool TRUNK_COARSE = false;   // (#1131: the denoising step now launched or captured is past the noisy phase: dTrim16)
inline LF_TLS bool ATOM_E8_USED = false;
inline LF_TLS bool ATOM_FFN_E8_USED = false;
// (#1114: 8-bit --approx=2 only. AF3_QKVG8_WIN=a:b keeps the token transformer's Q / K in f16 (mode AF3_QKVG8_WIN_MODE, default 3)
//  for steps a <= step < b, counted from 1; 0 = off; unset = by noise level, 8.2 to .08 A: sampler.cuh)
inline LF_TLS bool DIFF_QKVG8_WIN = false;
inline void setApprox(bool on) { APPROX_MODE = on ? 1 : 0; }
inline void setApproxLevel(int lv) { APPROX_MODE = lv < 0 ? 0 : (lv > 3 ? 3 : lv); }
inline bool allowLegacyApprox() { return !approxManaged() || allowApprox(); }
}
namespace fl90 {
inline LF_TLS bool PV_HACC_OFF = false;
// (claude, 2026-12-20) THE CONFIDENCE HEAD'S LAST PAIRFORMER BLOCK TAKES MORE HEADROOM (confidence.cuh sets this around it;
// AF3_CONF_GUARD=0: off): every half-accumulator overflow traced on real inputs (1,200-1,408 tokens, bench and two-chain, 8a2
// and 16a2, GH200 #1 / #2) was raised there - never in the trunk or the diffusion - and ran the whole seed group again
// (FP32 accumulators: a 12-seed 1,400 16a2 job 28.6 s -> 58.6 s). Each was a real non-finite P x V accumulator word (Fable's
// site / class trace): in 8-bit one product reaches P x |V| = 2^8.5 x 448 = 172 k at the c + 5.5 refresh. In that block the PV8
// steps refresh at c + 3.5 (P <= 96: one product <= 43 k), and the 16-bit stream forms run without #195 (16x the numerator's
// headroom): every traced hit gone (q290-q310), confidence time equal at 1,000 / 1,400 in both modes (q299, q310), scores
// equal to 2 decimals. The group-end detector stays: sums are not bounded
inline LF_TLS bool CONF_LAST_BLOCK = false;
inline LF_TLS bool PV_HACC_HOLD = false;   // ...and for the fold being run only (the driver: --frames, several GPUs)
// (claude) this seed's trunk overflowed and was run again alone: its diffusion takes AF3_QKVG8 3 (f16 [q | k], e4m3 V + gate)
// for 6; the whole-seed second run had all of it f16 - ligand-CA lDDT of 7 NAD / FAD / NAP / heme jobs -.026 +- .006 with 6, +.007 +- .010 with 3 (q680)
inline LF_TLS bool PV_TRUNK_REDONE = false;
// (claude #836) this fold's 16-bit K shift stays at 4 (gout90::qkvKShift): set by the driver for every fold, true where the job holds
// tokens that are not standard protein, and from a trunk's first overflow on whatever the job is (Fable's rule: by the measured overflow)
inline LF_TLS bool KSHIFT_SMALL = false;
// (claude, PV8T / ChatGPT #323) toutGin90K's e4m3 V^T tiles of the attention it just projected (V/16, keys permuted in 16s, 64B
// swizzle, [L rows][T tiles][128 channels][64 B]): set by tout90::runGatedGin, taken (and cleared) by the next fl90::runR call
inline LF_TLS const uint8_t* V8T_BUF = nullptr;
inline LF_TLS int V8T_L = 0, V8T_T = 0;
// (AF3_V8ONLY=1, ChatGPT: the producer writes V^T INSTEAD of the f16 V - runR checks every slice took a V^T kernel, else V8T_MISS
// makes pvOverflowed() report a hit and the seed group runs again with PV_HACC_OFF, where no producer skips)
inline LF_TLS bool V8T_ONLY = false, V8T_MISS = false, V8T_BIAST = false;
inline LF_TLS unsigned V8T_LAUNCHES = 0;
// (fable, #333 for the 16-bit Blk32K column) BIAST16: goutgGin90K's transposed-tile 16-bit form wrote the column bias in its tiles'
// own order, [h][key][query], coalesced; only the BT form of streamRows16_4x4K reads that layout (flash90.cuh biasT16Takes is
// the one predicate both sides use; runR's guard stops a launch that would read it as the stock layout). AF3_BIAST16=0: off
inline LF_TLS bool BIAST16 = false;
inline LF_TLS unsigned BIAST16_LAUNCHES = 0;
inline bool biasT16Env() { static const bool v = !(getenv("AF3_BIAST16") && !atoi(getenv("AF3_BIAST16"))); return v; }
// (Gemini C130, Blk32K: pure-16b bit-exact contiguous 32 KiB [rg4*4+h][T][4 rows x 2(K,V)][64 keys][32 halves] SW64 K/V tiles
//  for streamRows16_4x{2,3,4}K in BOTH plain_16b (n >= 1200) and approx_16b (n >= 1300); AF3_BLK32K=0 off, =2 force 769..1400)
inline LF_TLS const uint8_t* BLK32K_BUF = nullptr;
inline LF_TLS int BLK32K_L = 0, BLK32K_T = 0;
inline LF_TLS bool BLK32K_ONLY = false;
// (claude, ChatGPT #342 compact Q: AF3_COMPACT_Q=1 - when the producer writes ONLY the queries into the pitch-1024 B qkvg rows
//  (8a KV8P + V^T-only, 16-bit Blk32K-only), it writes them dense instead: e4m3 128 B / f16 256 B a pair; =2 also puts the
//  K/V scratch right after them in the same buffer (no second allocation). Set by the producer, taken (and cleared) by runR.)
inline LF_TLS bool Q_COMPACT = false;
// (fable #664b: the dense e4m3 queries stored head-major, [head][row][pos][32]. Interleaved, the four heads' 32 B cells
// share a 128 B line and four CTAs (one a head) each fetch it: 251 MB of Q cost 0.50 GB of DRAM reads a launch at 1,400
// tokens; as 2 KiB runs a head they cost about their size. GH200 1,400 8a2, same bytes: trunk of 3 passes 1487.2 ->
// 1480.5 ms; level at 1,000. Set by the producer beside Q_COMPACT, taken and cleared by runR; only the 4x4 V^T stream
// kernel reads it - any other reader of a packed buffer exits)
inline LF_TLS bool Q_PACKED = false;
inline LF_TLS bool Q8_16_ARMED = false;
inline unsigned* pvOvfPtr();
// (the gate: from LO tokens up - AF3_Q_PACKED=0 off, =n another first length, 1 = every length the layout can serve.
// Whole 8-row groups only: a head's rows follow the previous head's at once, so the reader's second 4-row box must
// never run past row n. No edge tiles (tail 0 or > 32), the 4x4 reader's lengths (key tiles % 4 != 1, 961..1,408))
// (first length 1,345 -> 1089 once the head-major item order #670 rides on the packed layout: GH200 8a2 trunk of 3
// passes, same bytes, 1,144 -1.6, 1,200 -4.6, 1,256 -5.2, 1,280 -5.0 ms; 1,000 / 1,024 level or slower)
// (claude #775: 1089 -> 961, which adds 993..1,024. With ONE Q slot packing was level there and so were two slots alone; the pair
//  pays: 1,000 tokens 8a2 R10 S5, GH200, n = 24: packed -1.6, two slots -1.3, both -9.9 ms of 2,508, same bytes)
inline bool qPackedOn(int n) {
  static const int lo = getenv("AF3_Q_PACKED") ? atoi(getenv("AF3_Q_PACKED")) : 961;
  return lo > 0 && n >= lo && n >= 961 && n <= 1408 && (n & 7) == 0 && ((n + 63) / 64) % 4 != 1 && ((n % 64) == 0 || (n % 64) > 32);
}
// (fable #664c: L2 eviction hints on the packed Q reader - AF3_Q_HINT 0 off, 1 (default) Q requests evict_first,
// 2 = 1 + bias requests evict_last; #670: AF3_Q_ORDER 0 off, 1 (default) head-major item order; see streamRows8_4x4K in flash90.cuh)
inline int qHintMode() { static const int v = getenv("AF3_Q_HINT") ? atoi(getenv("AF3_Q_HINT")) : 1; return v < 0 ? 0 : (v > 2 ? 2 : v); }
inline int qOrderMode() { static const int v = getenv("AF3_Q_ORDER") ? atoi(getenv("AF3_Q_ORDER")) : 1; return v != 0 ? 1 : 0; }
// (fable #673: L2 evict_last on the bias requests of the pair attention stream kernels - AF3_B_HINT bit 0 = the 16-bit
// kernels streamRows16_4x4K / 4x3K; bit 2 = the 8-bit streamRows8_4x4K up to 1,088 keys (opt-in: SXM R10 800 +2.76 ms 2/8,
// GH200 #2 y642 -0.54 +- 0.57 level); bit 1 = the 8-bit kernel at every length (opt-in: 1,200 SXM +3.7 ms, GH200 #1 +5.0).
// Default 1, 0 off.)
inline int biasHintMode() { static const int v = getenv("AF3_B_HINT") ? atoi(getenv("AF3_B_HINT")) : 1; return v & 7; }
// (ChatGPT #676 head pairs in the row-major 16-bit pair attention, built by fable: one SM group keeps ~24 MiB at L2 speed (toys
// fable-l2part.cu / fable-l2bw.cu); the four-head row-major wave needs ~23.8 MiB a group at 1,200 keys, the pair wave 18.4
// (ChatGPT's count); at 1,000 keys 20 MiB fit and pairs only cost Q locality. Byte-identical. AF3_H_PAIR = 0 / 1 forces; default
// 1153..1280 keys)
inline bool headPairOn(int n) { static const int v = getenv("AF3_H_PAIR") ? atoi(getenv("AF3_H_PAIR")) : -1; return v >= 0 ? v != 0 : (n >= 1153 && n <= 1280); }
inline int compactQEnv() { static const int v = getenv("AF3_COMPACT_Q") ? atoi(getenv("AF3_COMPACT_Q")) : 3; return v; }
inline int blk32kEnv() { static const int v = getenv("AF3_BLK32K") ? atoi(getenv("AF3_BLK32K")) : 1; return v; }
inline bool blk32kOnlyEnv() { static const bool v = !(getenv("AF3_BLK32K_ONLY") && !atoi(getenv("AF3_BLK32K_ONLY"))); return v; }
// (claude q280-q282, 2026-12-20) The upper bound of the HACC stream forms, by precision (at level 2 both 2,048).
// 16-bit at level 2
// goes to 2,048: two-chain jobs with their MSAs (len_1400 + len_200 / 400 / 600 chains), OB0 R3 S5 200 steps, GH200, 0 redo in
// 10 seeds, trunk 1,600 5,381 -> 4,657 ms (-13.5%), 1,800 7,617 -> 6,300 (-17.3%), 2,000 9,767 -> 8,125 (-16.8%); pLDDT new - old
// -0.31 +- 0.30 at 1,600 (6 seeds), +0.18 / +0.06 at 1,800 / 2,000 (2 seeds each), against a 1.4 8-bit / 16-bit gap there.
// 8-bit at level 2 also goes to 2,048 (with more headroom above 1,400: fl195Max8 below).
// 1,401..1,408 (Fable's map: +41% 8a2 trunk at 1,408 against 1,400) have 1,400's 22 tiles and padded span: both bounds start
// at 1,408 at every level. AF3_FL_FAST_MAX8=1400 AF3_FL_FAST_MAX16=1400: exactly C158 (the clamps are 1,400); MAX8 above 1,408 scans
// 16-bit at level >= 1 (allowApprox) goes to 2,048; 8-bit goes to 2,048 at level 2 (allowApprox2).
inline int flFastMax(bool k8) {
  static const int e8 = getenv("AF3_FL_FAST_MAX8") ? std::max(1400, atoi(getenv("AF3_FL_FAST_MAX8"))) : -1;
  static const int e16 = getenv("AF3_FL_FAST_MAX16") ? std::max(1400, atoi(getenv("AF3_FL_FAST_MAX16"))) : -1;
  const int e = k8 ? e8 : e16;
  return e > 0 ? e : ((k8 ? lfmath::allowApprox2() : lfmath::allowApprox()) ? 2048 : 1408);
}
// The 8-bit bound of #195 and the V^T-only tiles (one number for both: flash90 pvHaccPlan, v8tWindow): at level 2 the
// fast bound (2,048), with the PV8 steps above 1,400 refreshing at c + 4.5, not c + 5.5 (flash90 p.pv8Th, half O and l), and
// qt 25 / 29 (1,537..1,600, 1,793..1,856) on the 4x4 PV8 form too (s8Q4Mask bits 25 / 29), so no 8-bit job above 1,400 runs
// the half-P #195 4x3 form, which overflowed at 1,600 / 1,800 (q285, q292). Drawn two-chain real-MSA jobs, 8a2 OB0 R3 S5 200,
// one process a seed (q290-q297): 1,408 0 / 12 redo (c + 5.5: 5 / 12), 1,536 0 / 6 (3 / 6), 1,600 0 / 6 (2 / 6), 1,800 0 / 3,
// 2,000 0 / 3; trunk against C158's forms 1,408 3,102 -> 2,257 ms, 1,600 4,430 -> 3,210, 1,800 (v4 5,103) -> 4,896; pLDDT paired
// +0.91 (1,408), mean +0.95 (1,600). Without #195 (AF3_FL_195_MAX8=1400: 0 redo too) they run 11-14% slower than this
inline int fl195Max8() {   // (only the override is cached: the default follows the job's level - ChatGPT)
  static const char* raw = getenv("AF3_FL_195_MAX8");
  static const int env = raw ? atoi(raw) : 0;
  return raw ? env : flFastMax(true);
}
inline bool p6_16On() {
  static const bool off = (getenv("AF3_P6_16") && !atoi(getenv("AF3_P6_16"))) ||
                          (getenv("AF3_P8_16") && !atoi(getenv("AF3_P8_16")));
  return lfmath::allowApprox2() && !off;
}
// (#789 / #792, Danial Gharaie 1,008) 16-bit level-2 P6 lengths below 1,300 pairing Blk32K + biasT16 + Q16_PACKED:
// qt=16: 1,000 (SPLIT + Q6) and 1,008 (4x4 RH48); qt=18..20: LAST 33..48 (ROW_HEADS) or LAST 64 (full-tile 4x4; 49..63 excluded).
inline bool blk32kP6Win(int n) {
  const int q = (n + 63) / 64, last = (n - 1) % 64 + 1;
  const bool rh = last > 32 && last <= 48;
  return p6_16On() && ((q == 16 && rh && (n & 7) == 0) || (q >= 18 && q <= 20 && (rh || last == 64)));
}
// (#802) 16-bit level-2 Blk32K + biasT16 + Q16_PACKED in streamRows16_4x3K<32, true> for n in [785, 800] (8-aligned);
// AF3_4X3_B32=0 restores stock layout. SXM 700W OB0 R10 ABBA at 800 16a2: trunk -5.50 +- 2.14 ms (6/6), bit-exact.
inline bool fl4x3B32On(int n) {
#if defined(AF3_BS16) && !AF3_BS16
  (void)n; return false;
#else
  static const int env = getenv("AF3_4X3_B32") ? atoi(getenv("AF3_4X3_B32")) : 1;
  return env > 0 && p6_16On() && n >= 785 && n <= 800 && (n & 7) == 0;
#endif
}
inline bool blk32kOn(int n) {
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_PER", "AF3_FL_S16_4X2", "AF3_FL_LB" })
      if (getenv(e)) return false;
    int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s >= 114;
  }();
  const int v = blk32kEnv();
  const int minN = (v >= 2) ? 769 : (lfmath::allowApprox() ? 1300 : 1200);
  return v > 0 && ok && (n & 3) == 0 && (n >= minN || blk32kP6Win(n) || fl4x3B32On(n)) && n <= flFastMax(false);
}
// 16-bit head-major packed Q (SW64) for streamRows16_4x4K (port of NEON a5331177):
// SXM 700W OB0 R10 ABBA at 1,400 (--approx=2 --no-fp8, 0/6 .cif diffs): -21.20 ms total (-22.85 ms trunk).
// Preflight checks streamRows16_4x4K consumer eligibility (like biasT16Takes) so runtime overrides cannot
// cause a producer/consumer mismatch. Default >=1281 (under --approx=2, blk32kOn gates >=1300).
inline bool q16PackedOn(int n) {
  static const char* raw = getenv("AF3_Q16_PACKED");
  static const int lo = raw ? atoi(raw) : 1281;
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_4X3", "AF3_FL_4X4", "AF3_FL_PER", "AF3_FL_S16_4X2", "AF3_FL_LB", "AF3_FL_PV_HACC", "AF3_FL_S16_EF",
                           "AF3_FL_192S", "AF3_FL_195", "AF3_FL_246", "AF3_FL_EX2", "AF3_FL_S16_RH", "AF3_BLK32K_RH" })
      if (getenv(e)) return false;
    return true;
  }();
  const int qt1 = (n + 63) / 64;
  // (claude #718: 4k + 2 query tiles with a last key tile of 1..16 run streamRows16_4x3K, which has no packed-Q reader: flash90.cuh
  // short16To4x3. Excluded here by length alone, whatever the threshold override says)
  if ((qt1 % 4) == 2 && (n - 1) % 64 < 16) return false;
  const bool rhP6 = !raw && (blk32kP6Win(n) || fl4x3B32On(n));
  return ok && lfmath::approxManaged() && !PV_HACC_OFF && !PV_HACC_HOLD &&
         ((lo > 0 && n >= lo && n >= 1089 && qt1 != 16) || rhP6) &&
         n <= 1408 && n <= flFastMax(false) && (n & 7) == 0 && ((qt1 % 4) != 1 || fl4x3B32On(n));
}
// (#1122 BIO-RAT Q8E4, 16-bit --approx=2 --no-fp8: store pre-scaled Q in E4M3, decoded to FP16 before every product;
//  AF3_Q8_E4M3=0 disables. Set by toutGin90K/goutgGin90K when HACC writes E4M3 Q, consumed and cleared by flash90::runR.
//  Defined in flash90.cuh beside fl90Hacc16() and s16Hole() so writer and reader share the exact same predicates.)
inline int q8_16Env() { static const int v = getenv("AF3_Q8_E4M3") ? atoi(getenv("AF3_Q8_E4M3")) : 1; return v; }
inline bool q8On16(int n);
// (ChatGPT's preflight for V^T-only: the flash's stock dispatch, no override of its kernel choice or V scale, a #195 V/256 producer)
inline bool v8onlySafe(float vs) {
  static const bool ok = [] {
    for (const char* e : { "AF3_FL_195", "AF3_FL_4X3", "AF3_FL_4X4", "AF3_FL_PV_HACC", "AF3_FL_PV_VSCALE_K", "AF3_FL_S8_4X2", "AF3_FL_PER" })
      if (getenv(e)) return false;
    int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s >= 114;
  }();
  return ok && vs == 1.f / 256.f;
}
inline bool k8tEnv() { static const bool v = getenv("AF3_K8T") && atoi(getenv("AF3_K8T")) > 0; return v; }   // (K8T blocks, default off: SXM 600..1200 +0.7..+7.4ms, 1400 -10ms)
inline bool k8tOn(int n) {   // (ChatGPT: whole groups of four rows and the stock slice size only - producers and consumer alike)
  static const bool noPer = !getenv("AF3_FL_PER");
  return k8tEnv() && (n & 3) == 0 && noPer;
}
inline bool kv8pEnv() { static const bool v = !(getenv("AF3_KV8P") && !atoi(getenv("AF3_KV8P"))); return v; }   // (#332 packed 16 KiB single-box K8+V8T, default on)
// (fable #722, off-grid generality, not a score item) The packed box of a row group holds FOUR rows' K and V^T, so the form was
// for whole groups only, n % 4 == 0 - and three lengths in four lost with it everything built on it in the 8-bit level-2 trunk:
// the packed K / V^T read of both attentions, the dense Q, the frozen 8-bit product and the half-accumulator, 3-warpgroup,
// int8-weights form of the outgoing side's projection (tout90 canProdP8Gin, tgLaunchNE's SP forms). One token past a multiple
// of 4 cost +5.0 / +10.8 / +6.3 / +5.7% of the trunk at 621 / 801 / 1,001 / 1,333 tokens (GH200, 8a2 R10, against the length
// below). Now a partial last group has its box too: the boxes are counted over kv8pRows(n) = n rounded up to 4 in both
// producers' maps and scratch (tout90 tgLaunch, goutggin90) and in the attention's map (flash90 armV8T). No kernel and no tile
// count changes. The producers write the real rows' quarters of that box as before; the missing rows' quarters are never
// written, and the attention kernels read them with the box and drop what they compute from them: they have always walked
// (rows + 3) / 4 groups, each row has its own accumulators and overflow bits, and writeOut stores a row and raises the redo
// flag only under live = row < p.rows (the same code path a partial last group takes in the unpacked layout). Checked with
// AF3_KV8P_PAD_FILL below: 0x7f (e4m3 NaN) and 0x7e (the largest finite) in those quarters give the same output bytes and no
// redo. With the half-accumulator forms off (AF3_TG_HACC=0) the output is byte-identical to AF3_KV8P_PAD=0, so the layout
// itself changes nothing; the remaining difference is the forms every multiple of 4 already runs. The template stack keeps
// its own (n & 3) test (trunk.cuh tmpl64::ok8: its kernels write whole groups), which leaves about +1% of the trunk at these
// lengths. Level 2 only, and up to 1,408 tokens (AF3_KV8P_PAD_MAX: the lengths above have no confidence check of their own
// yet). AF3_KV8P_PAD=0: whole groups only, as before.
// Room, AF3_COMPACT_Q >= 2 (the boxes follow the dense Q inside the qkvg rows): 128 n^2 + 16,384 * kv8pRows(n) * T bytes, at
// most 128 n^2 + 256 (n + 3)(n + 63), inside the rows' 512 (n^2 + 128) elements for every n >= 136 (the dense Q needs
// n >= 256); kv8pRoom stops loudly otherwise.
inline bool kv8pPadEnv() { static const bool v = !(getenv("AF3_KV8P_PAD") && !atoi(getenv("AF3_KV8P_PAD"))); return v; }
inline int kv8pPadMax() { static const int v = getenv("AF3_KV8P_PAD_MAX") ? atoi(getenv("AF3_KV8P_PAD_MAX")) : 1408; return v; }
// (claude #935: from here the two fused q | k | v projections take the int8 weights of #692; 512 before)
inline int qkv8MinL() { static const int v = getenv("AF3_QKV8_MINL") ? atoi(getenv("AF3_QKV8_MINL")) : 385; return v; }
inline int kv8pRows(int n) { return (n + 3) & ~3; }
inline bool kv8pOn(int n) {
  static const bool noPer = !getenv("AF3_FL_PER");
  return kv8pEnv() && noPer && ((n & 3) == 0 || (kv8pPadEnv() && n <= kv8pPadMax() && lfmath::allowApprox2()));
}
inline void kv8pRoom(int n, int T) {
  if ((size_t)128 * n * n + (size_t)16384 * kv8pRows(n) * T > (size_t)512 * ((size_t)n * n + 128)) {
    fprintf(stderr, "kv8p: the packed K / V^T boxes of %d tokens do not fit behind the dense Q\n", n); lfExit(1);
  }
}
// (#722 diagnostic, AF3_KV8P_PAD_FILL=<byte>: 0x7f e4m3 NaN, 0x7e the largest finite e4m3. Before a producer runs, every byte
// of the last row group's boxes of all four heads ([head][row group][key tile][16 KiB]): the real rows' quarters are then
// written over, the missing rows' keep it. Unset: nothing is launched)
__global__ void kv8pFillK(uint32_t* __restrict__ p, size_t words, uint32_t w) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words) p[i] = w;
}
inline void kv8pPadFill(uint8_t* buf, int n, int T) {
  static const int fill = getenv("AF3_KV8P_PAD_FILL") ? (int)strtol(getenv("AF3_KV8P_PAD_FILL"), nullptr, 0) : -1;
  if (fill < 0 || (n & 3) == 0) return;
  const size_t RT = (size_t)(kv8pRows(n) >> 2) * (size_t)T, words = (size_t)4096 * (size_t)T;
  for (int h = 0; h < 4; ++h)
    kv8pFillK<<<(unsigned)((words + 255) / 256), 256, 0, STREAM>>>(
        reinterpret_cast<uint32_t*>(buf + (size_t)16384 * ((size_t)h * RT + RT - (size_t)T)), words, 0x01010101u * (uint32_t)(fill & 255));
}
inline bool biasTEnv() { static const bool v = !(getenv("AF3_BIAST") && !atoi(getenv("AF3_BIAST"))); return v; }   // (#333, default on)

// Hopper LM64 (1-tile BK=64 32-token landmark-background sparse TriAttn) shared state & fused producer emitters.
inline LF_TLS bool SPARSE_PASS = false;
inline LF_TLS unsigned SPARSE_CALLS = 0;
inline LF_TLS unsigned SPARSE_LM64_CALLS = 0;
inline LF_TLS unsigned SPARSE_LM64_QKVG_CALLS = 0;
inline LF_TLS unsigned SPARSE_PLAIN_CALLS = 0;
inline LF_TLS unsigned SPARSE_DENSE_CALLS = 0;
inline int spModeEnv() { static const int v = getenv("AF3_FL_SP_MODE") ? atoi(getenv("AF3_FL_SP_MODE")) : 2; return v; }
inline int spMinNEnv() { static const int v = getenv("AF3_FL_SP_MINN") ? atoi(getenv("AF3_FL_SP_MINN")) : 769; return v; }
inline int spShortNoFullEnv() { static const int v = getenv("AF3_FL_SP_SHORT_NOFULL") ? atoi(getenv("AF3_FL_SP_SHORT_NOFULL")) : 0; return v; }
inline int spPerQtEnv() { static const int v = getenv("AF3_FL_SP_PERQT") ? atoi(getenv("AF3_FL_SP_PERQT")) : 0; return v; }
inline int spFloorPctEnv() {
  static const int v = [] {
    if (const char* s = getenv("AF3_FL_SP_QT_FLOOR_PCT")) return atoi(s);
    if (const char* s = getenv("AF3_FL_SP_FLOOR_PCT")) return atoi(s);
    return -1;
  }();
  return v;
}
inline int spStatsEnv() { static const int v = getenv("AF3_FL_SP_STATS") ? atoi(getenv("AF3_FL_SP_STATS")) : 0; return v; }
inline int sp16_600Env() { static const int v = getenv("AF3_FL_SP_16_600") ? atoi(getenv("AF3_FL_SP_16_600")) : 1; return v; }
inline bool sp16_600LenOk(int n) { return n >= 577 && n <= 768 && ((n - 1) % 64) < 48; }
inline bool spLenOk(int n, bool is8) { return n >= spMinNEnv() || (!is8 && sp16_600Env() > 0 && sp16_600LenOk(n)); }
inline int spConfEnv() { static const int v = getenv("AF3_FL_SP_CONF") ? atoi(getenv("AF3_FL_SP_CONF")) : 1; return v; }
inline int spConfMinNEnv() { static const int v = getenv("AF3_FL_SP_CONF_MINN") ? atoi(getenv("AF3_FL_SP_CONF_MINN")) : 769; return v; }
inline int spLm64Env() { static const int v = getenv("AF3_FL_LM64") ? atoi(getenv("AF3_FL_LM64")) : 0; return v; }
inline int spLm64FuseEnv() { static const int v = getenv("AF3_FL_LM64_FUSE") ? atoi(getenv("AF3_FL_LM64_FUSE")) : 1; return v; }
inline int spLm64AlphaEnv() { static const int v = getenv("AF3_FL_LM64_ALPHA") ? atoi(getenv("AF3_FL_LM64_ALPHA")) : 50; return v; }
inline LF_TLS const uint8_t* LM64_KV_BUF = nullptr;
inline LF_TLS int LM64_KV_L = 0;

inline uint8_t* lm64Scratch(int slot, size_t bytes) {
  static LF_TLS uint8_t* ptr[2] = { nullptr, nullptr };
  static LF_TLS size_t cap[2] = { 0, 0 };
  if (bytes > cap[slot]) {
    if (ptr[slot]) CK(cudaFree(ptr[slot]));
    size_t alloc = (bytes + 65535u) & ~size_t(65535u);
    CK(cudaMalloc(&ptr[slot], alloc));
    CK(cudaMemset(ptr[slot], 0, alloc));
    cap[slot] = alloc;
  }
  return ptr[slot];
}

inline void lm64PadZero(uint8_t* buf, int n) {
  if ((n & 3) == 0) return;
  const size_t rg4 = (size_t)(kv8pRows(n) >> 2);
  for (int h = 0; h < 4; ++h)
    CK(cudaMemsetAsync(buf + ((size_t)h * rg4 + rg4 - 1u) * 16384u, 0, 16384u, STREAM));
}

// Fused K8 32-token sub-tile landmark emitter from warpgroup SMEM Ys [4h][64 keys][32B SW32] -> lmKvDst [4h][rg4][16KB].
// Runs overlapped with TMA store of Ys; zero extra HBM3 reads, zero atomics, zero SMEM.
__device__ __forceinline__ void lm64EmitK8(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h     = tw >> 5;
  const int lane  = tw & 31;
  const int dQuad = lane & 7;
  const int d4    = dQuad << 2;
  const int halfK = (lane >> 3) & 1;
  const int split = (lane >> 4) & 1;
  const int s     = (t << 1) | halfK;
  const int kStart = s * 32;
  const int cnt   = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (cnt > 0) {
    const uint8_t* srcH = Ys + (size_t)h * 2048u;
    const int kLo = (halfK << 5) + (split << 4);
    const int kLim = (halfK << 5) + cnt;
    const int kHi = (kLo + 16 < kLim) ? (kLo + 16) : kLim;
    for (int ks = kLo; ks < kHi; ++ks) {
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(srcH + ks * 32 + (d4 ^ (((ks >> 2) & 1) << 4)));
      uint32_t h01, h23;
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
          : "=r"(h01), "=r"(h23) : "r"(e4));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
    }
  }
  a0 += __shfl_xor_sync(0xffffffffu, a0, 16);
  a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
  a2 += __shfl_xor_sync(0xffffffffu, a2, 16);
  a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
  if (split == 0) {
    uint8_t* dstRow = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u + (size_t)(row & 3) * 2048u;
    const int dstKOff = s * 32 + (d4 ^ (((s >> 2) & 1) << 4));
    if (cnt <= 0) {
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = 0u;
    } else {
      const float inv = 1.f / (float)cnt;
      uint16_t o01, o23;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o01) : "f"(a0 * inv), "f"(a1 * inv));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(o23) : "f"(a2 * inv), "f"(a3 * inv));
      *reinterpret_cast<uint32_t*>(dstRow + dstKOff) = (uint32_t)o01 | ((uint32_t)o23 << 16);
    }
    if (t == T - 1 && halfK == 0) {
      for (int sp = 2 * T; sp < 64; ++sp) {
        *reinterpret_cast<uint32_t*>(dstRow + sp * 32 + (d4 ^ (((sp >> 2) & 1) << 4))) = 0u;
      }
    }
  }
#else
  (void)Ys; (void)lmKvDst; (void)row; (void)t; (void)L; (void)rg4; (void)T; (void)tw;
#endif
}

// Fused V8T 32-token sub-tile landmark emitter from warpgroup SMEM Ys [128 ch][64B SW64] -> lmKvDst [4h][rg4][16KB].
__device__ __forceinline__ void lm64EmitV8T(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmKvDst,
    int row, int t, int L, int rg4, int T, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h = tw >> 5;
  const int d = tw & 31;
  const int sw = (d >> 1) & 3;
  const uint8_t* srcV = Ys + (size_t)tw * 64u;
  uint8_t* dstV = lmKvDst + ((size_t)h * (size_t)rg4 + (size_t)(row >> 2)) * 16384u
                  + 8192u + (size_t)(d >> 3) * 2048u + (size_t)(row & 3) * 512u + (size_t)(d & 7) * 64u;
  auto sumU32E4 = [](uint32_t w) __attribute__((always_inline)) -> float {
    uint32_t h01, h23;
    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
        : "=r"(h01), "=r"(h23) : "r"(w));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return (f01.x + f01.y) + (f23.x + f23.y);
  };
#pragma unroll
  for (int halfK = 0; halfK < 2; ++halfK) {
    const int s = (t << 1) | halfK;
    const int dstCol = (((s >> 4) ^ sw) << 4) | (((s & 7) << 1) | ((s >> 3) & 1));
    const int kStart = s * 32;
    const int cnt = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
    if (cnt <= 0) {
      dstV[dstCol] = 0u;
    } else if (cnt == 32) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 0) ^ sw) << 4));
      const uint4 v1 = *reinterpret_cast<const uint4*>(srcV + (((halfK * 2 + 1) ^ sw) << 4));
      const float sum = ((sumU32E4(v0.x) + sumU32E4(v0.y)) + (sumU32E4(v0.z) + sumU32E4(v0.w))) +
                        ((sumU32E4(v1.x) + sumU32E4(v1.y)) + (sumU32E4(v1.z) + sumU32E4(v1.w)));
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum * 0.03125f));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    } else {
      float sum = 0.f;
      const int k0 = halfK << 5;
      for (int k = 0; k < cnt; ++k) {
        const int ks = k0 + k;
        const int colS = (((ks >> 4) ^ sw) << 4) | (((ks & 7) << 1) | ((ks >> 3) & 1));
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)srcV[colS]));
        sum += __low2float(*reinterpret_cast<const __half2*>(&h2));
      }
      uint16_t o2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(o2) : "f"(0.f), "f"(sum / (float)cnt));
      dstV[dstCol] = (uint8_t)(o2 & 0xffu);
    }
  }
  if (t == T - 1) {
    for (int sp = 2 * T; sp < 64; ++sp) {
      const int dstCol = (((sp >> 4) ^ sw) << 4) | (((sp & 7) << 1) | ((sp >> 3) & 1));
      dstV[dstCol] = 0u;
    }
  }
#else
  (void)Ys; (void)lmKvDst; (void)row; (void)t; (void)L; (void)rg4; (void)T; (void)tw;
#endif
}
inline LF_TLS const uint8_t* LM64_BLK32K_BUF = nullptr;
inline LF_TLS int LM64_BLK32K_L = 0;

inline void lm64Blk32kPadZero(uint8_t* buf, int n) {
  if ((n & 3) == 0) return;
  const int nBase = n & ~3;
  // Zero the final 4-slice group [nBase .. nBase+3] x 32768 B = 131072 B.
  CK(cudaMemsetAsync(buf + (size_t)nBase * 32768u, 0, 131072u, STREAM));
}

// Fused Blk32K (16a2 FP16 K/V) 32-token sub-tile landmark emitter from warpgroup SMEM Ys [4h][64 keys][32 half SW64]
// -> linear unswizzled global lmBlkDst [L4][8 (4 rows x K/V)][64 sub-tiles][32 half] (TMA SWIZZLE_64B re-swizzles on load).
__device__ __forceinline__ void lm64EmitBlk32K(
    const uint8_t* __restrict__ Ys, uint8_t* __restrict__ lmBlkDst,
    int row, int t, int L, int T, int isV, int tw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (row >= L) return;
  const int h      = tw >> 5;
  const int lane   = tw & 31;
  const int dPair  = lane & 15;
  const int halfK  = (lane >> 4) & 1;
  const int cChunk = dPair >> 2;
  const int cIn    = (dPair & 3) << 2;
  const int s      = (t << 1) | halfK;
  const int kStart = s * 32;
  const int cnt    = (kStart >= L) ? 0 : ((kStart + 32 <= L) ? 32 : (L - kStart));
  uint8_t* dstSlab = lmBlkDst + (size_t)((row & ~3) + h) * 32768u + (size_t)(2 * (row & 3) + isV) * 4096u;
  if (cnt <= 0) {
    *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = 0u;
  } else {
    const uint8_t* srcH = Ys + (size_t)h * 4096u;
    float a0 = 0.f, a1 = 0.f;
    const int k0 = halfK << 5;
    for (int k = 0; k < cnt; ++k) {
      const int ks = k0 + k;
      const uint32_t srcOff = (uint32_t)ks * 64u + (((uint32_t)cChunk ^ (((uint32_t)ks >> 1) & 3u)) << 4) + (uint32_t)cIn;
      const uint32_t w = *reinterpret_cast<const uint32_t*>(srcH + srcOff);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
      a0 += f.x; a1 += f.y;
    }
    const float inv = 1.f / (float)cnt;
    const __half2 outH = __floats2half2_rn(a0 * inv, a1 * inv);
    *reinterpret_cast<uint32_t*>(dstSlab + (size_t)s * 64u + (size_t)dPair * 4u) = *reinterpret_cast<const uint32_t*>(&outH);
  }
  if (t == T - 1 && halfK == 0) {
    for (int sp = 2 * T; sp < 64; ++sp) {
      *reinterpret_cast<uint32_t*>(dstSlab + (size_t)sp * 64u + (size_t)dPair * 4u) = 0u;
    }
  }
#else
  (void)Ys; (void)lmBlkDst; (void)row; (void)t; (void)L; (void)T; (void)isV; (void)tw;
#endif
}


inline bool v8onlyEnv() { static const bool v = !(getenv("AF3_V8ONLY") && !atoi(getenv("AF3_V8ONLY"))); return v; }   // (default on: SXM 600 -31ms, 1000 -84ms, 1400 -194ms)
// (the producers' window: the default dispatch of the 8-bit flash kernels that read V^T - 4x4 at AF3_PV8 >= 3, non-solo 4x2 at >= 5;
// ChatGPT's map: 641..768 bypass streamRows8, 897..960 run ODD_SOLO)
inline bool flS8_400Env() { static const bool v = !(getenv("AF3_FL_S8_400") && !atoi(getenv("AF3_FL_S8_400"))); return v; }
// (#849, fable, off-grid generality, not a score item) The n % 4 test of this window dates from before #722: its packed K / V^T
// boxes hold four rows, and a partial last row group has had its box since then (kv8pOn). Where the last key tile holds 1..16
// columns (385..400 here) the lengths that are not a multiple of 4 fell to the edge projections and flash90K behind them, 12 of
// those 16 lengths: GH200, C236, 8a2 R1, warm 2-pass trunk ms, edge form -> this form: 385 68.5 -> 61.5, 387 68.7 -> 61.8,
// 390 69.0 -> 61.8, 393 69.7 -> 62.2, 395 69.9 -> 61.9, 399 70.8 -> 64.4 (-9..-11 %), against 388 61.6, 400 63.5 on the same
// kernel. They take that kernel now, streamRows8_4x4K on whole projection tiles and the padded row group (the layout every
// length of 401..1,408 that is not a multiple of 4 already runs, and 449+ already runs it with a 1..16-column tail: edgeV8T).
// Level 2 only, as the padded group is. This one predicate is read by both producers' edge tests, the plan, v8tWindow and
// the dispatch, so writer and reader move together. AF3_KV8P_PAD_FILL=0x7f / 0x7e in the padded quarters: same bytes, no
// redo. Multiples of 4 (400 among them) and every other length: dispatch and bytes unchanged. AF3_FL_S8_400_ANY=0: as before.
// Not lower: at 321..336 the same form is level with flash90K's short-tail form (-0.8..+0.6 ms of 50).
inline bool flS8_400AnyEnv() { static const bool v = !(getenv("AF3_FL_S8_400_ANY") && !atoi(getenv("AF3_FL_S8_400_ANY"))); return v; }
inline bool flS8_400(int n) {
  if (!(flS8_400Env() && n >= 385 && n <= 448 && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD)) return false;
  if ((n & 3) == 0) return true;
  return flS8_400AnyEnv() && (n & 63) >= 1 && (n & 63) <= 16 && kv8pOn(n) && lfmath::allowApprox2();
}
inline bool flS8_4x4_600() { static const bool v = !(getenv("AF3_FL_S8_4X4_600") && !atoi(getenv("AF3_FL_S8_4X4_600"))); return v; }
// (off-grid, 2026-12-20) The 8-bit stream forms' windows were the benchmark lengths' own tile counts (the 400 window, 577..640,
// 769..832 and 961+ less qt % 4 == 1), and the lengths between them ran flash90K or the 4x2 / 4x3 forms at 3-26% more trunk
// time (GH200, C156, --approx=2, two passes, single-sequence crops: 480 tokens -10%, 560 -19%, 660 / 720 / 760 -25 / -21 /
// -26%, 850 -3.6% with equal bytes, 950 -10.7%, 1070 -8.7%, 1300 -10.1%). The V^T producers' window below and flash90's plan
// and dispatch read the same predicates, so producer and consumer cannot drift:
//   AF3_S8_LO  (401)      the lower bound of the 8-bit stream window below 769 (never under 401; 769 = the old dispatch).
//                         Under 577 the resident / mixed forms step aside for it (flash90.cuh, s8LoWin)
//   AF3_S8_LO4 (401)      from here to 768 tokens the form is the 4x4 one on V^T (769: the 4x2 form there)
//   AF3_S8_Q4  (0x22C000) tile counts qt = ceil(n / 64) >= 13 that take the 4x4 V^T form besides the old rule: 14, 15, 17, 21
//                         (at 14 the bytes are those of the 4x2 V^T form it replaces, and the kernel is 12% shorter)
// Level 2 only (--approx=2, the arms these were measured in: asked at every dispatch, the level is a job's): plain and
// --approx=1 jobs keep the old dispatch and bytes at every length. 577..640 keeps its own switches (AF3_FL_600_4X2,
// AF3_FL_S8_4X4_600, AF3_FL_MED8). The old dispatch is AF3_S8_LO=769 AF3_S8_Q4=0. The seven benchmark lengths (qt 4, 7, 10,
// 13, 16, 19, 22) are outside every new term: their dispatch and bytes are unchanged.
inline int s8StreamLo() { static const int v = std::max(401, getenv("AF3_S8_LO") ? atoi(getenv("AF3_S8_LO")) : 401); return v; }
inline int s8Lo4() { static const int v = std::max(getenv("AF3_S8_LO4") ? atoi(getenv("AF3_S8_LO4")) : 401, s8StreamLo()); return v; }
inline unsigned s8Q4Mask() { static const unsigned v = getenv("AF3_S8_Q4") ? (unsigned)strtoul(getenv("AF3_S8_Q4"), nullptr, 0) : 0x2222C000u; return v; }   // (bits 25 / 29: claude q297, fl195Max8)
// (401..448: the 400 window's own stream form takes the multiples of 4 only (flS8_400: its e4m3 K / V planes need n % 4 == 0), so
// three lengths of every four there ran the mixed / generic forms: GH200, C158 + this, 8a2 single-sequence crops, R1 S1 4 steps,
// 2-pass trunk ms, ABAB: 401 79.6 -> 70.8 (-11%), 403 80.0 -> 70.9, 418 86.3 -> 75.4 (-13%), 430 86.3 -> 77.9, 447 91.9 -> 80.2
// (-13%); 400 / 420 / 448 the same bytes. Not below 401: at 385..400 the tail is 1..16 columns, the edge forms run and the swap
// is level (386 / 390: +0.5..+1.0%))
// (#819, claude) The stream forms below the 385..400 window as well: from AF3_STREAM_LOW (273) to 384 tokens (16-bit at
// level >= 1, 8-bit at level 2; =0: the resident / mixed forms, as before). 8-bit: the 4x4 V^T form from 321; at five query tiles (257..320) the 4x2
// form, because the 4x4 deal of qt % 4 == 1 is three triples + quads, and three triples need nine tiles. Not in 8-bit where the last
// tile holds 1..16 columns: the short-tail forms of flash90K are faster there (GH200: 257 / 266 +2.4 / +3.8 % trunk with the
// stream form, 321 / 329 / 336 +1.4 / +3.0 / +3.0 %); 16-bit wins there from 321 on (-11 %).
inline int streamLowMin() { static const int v = getenv("AF3_STREAM_LOW") ? atoi(getenv("AF3_STREAM_LOW")) : 273; return v; }
inline bool streamLow(int n) { return streamLowMin() > 0 && n >= std::max(257, streamLowMin()) && n <= 384 && lfmath::allowApprox(); }
inline bool streamLow8(int n) { return lfmath::allowApprox2() && streamLow(n) && ((n - 1) & 63) >= 16; }
inline bool s8NewRange(int n) { return streamLow8(n) || (lfmath::allowApprox2() && n >= s8StreamLo() && n <= 768 && !(n >= 577 && n <= 640) && !(n <= 448 && (n & 3) == 0)); }
inline bool s8New4(int n) { return s8NewRange(n) && (streamLow8(n) ? n >= 321 : n >= s8Lo4()); }
inline bool s8Q4(int n) { return lfmath::allowApprox2() && n >= 769 && n <= flFastMax(true) && (n + 63) / 64 < 32 && ((s8Q4Mask() >> ((n + 63) / 64)) & 1u); }   // (qt < 32: ChatGPT, the 32-bit mask)
inline bool v8tWindow(int n, int pv8) {
  if (n > fl195Max8()) return false;   // (ChatGPT 02:28: above fl195Max8 flash runs without #195, so armV8T cannot take V^T-only tiles)
  const int qt = (n + 63) / 64;
  const bool w4 = pv8 >= 3 && ((n >= 769 && n <= flFastMax(true) && (qt == 13 || (n >= 961 && (qt % 4) != 1))) ||
                               s8New4(n) || s8Q4(n) ||
                               flS8_400(n) ||
                               (flS8_4x4_600() && n >= 577 && n <= 640));
  const bool w2 = pv8 >= 5 && ((n >= 577 && n <= 640) || (n >= 833 && n <= 896));
  return w4 || w2;
}
// (#721) A tail of 1..16 columns gives the pair projections their edge tiles, and those write no V^T tiles: the attention behind
// them then runs the 8-bit 4x4 form on the plain planes. 385..448 already keeps whole tiles for that reason (flS8_400). The
// same for every other length of the V^T window with whole groups of four rows; level 2 only. Not above 1,408 tokens: the V shift
// ends there and the attention's 8-bit V then costs confidence (GH200, crops of a 2,048-token job, on - off by seed: 2,000 tokens
// pLDDT -0.44 +- 0.16, 11 of 12 seeds down; 1,808 -0.29 +- 0.18; another rounding of the same path +0.04 / +0.05).
// AF3_EDGE_V8T=0: edge tiles
inline bool edgeV8T(int n) {
  static const bool on = !(getenv("AF3_EDGE_V8T") && !atoi(getenv("AF3_EDGE_V8T")));
  return on && n > 448 && n <= 1408 && (n & 63) >= 1 && (n & 63) <= 16 && lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && kv8pOn(n) && v8tWindow(n, 4);
}
// (#721, the 16-bit half: the Blk32K tiles - level 2: from 1,300 tokens - are not written by edge tiles either. AF3_EDGE_B32=0)
inline bool edgeB32(int n) {
  static const bool on = !(getenv("AF3_EDGE_B32") && !atoi(getenv("AF3_EDGE_B32")));
  return on && (n & 63) >= 1 && (n & 63) <= 16 && lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && blk32kOn(n);
}
inline uint8_t* v8tScratch(int slot, size_t need) {   // (slot 0: the row attention's V^T, 1: the column's)
  static LF_TLS uint8_t* buf[2] = { nullptr, nullptr };
  static LF_TLS size_t cap[2] = { 0, 0 };
  if (need > cap[slot] && !capturingNow()) {
    uint8_t* nb = nullptr;
    cudaError_t e = cudaMalloc(&nb, need);
    if (e == cudaSuccess) {
      if (buf[slot]) CK(cudaFree(buf[slot]));
      buf[slot] = nb; cap[slot] = need;
    } else if (e == cudaErrorMemoryAllocation) {
      cudaGetLastError();
    } else {
      CK(e);
    }
  }
  return need <= cap[slot] ? buf[slot] : nullptr;
}
// (#1223b: early-pass TRUNK_COARSE TriangleAttention key-axis merging; restricted to --approx=3 research via allowReducedWork();
//  AF3_TRIA_KG: 0=off, 1=1:1 identity self-test, 2=2:1, 4=4:1, 8=8:1 [default under --approx=3; strictly 0 at levels 0..2])
// Prior credit: PLUMB issue #2 (2:1 neighboring-k pooling proposal/offline test), AZ-AGY #841 (pooled-Z k weighting), @hat8 #866 a77065a4 (segLen>=2 keepEnds).
inline bool triKeyExplicitEnv() {
  static const bool v = getenv("AF3_TRIA_KG") != nullptr;
  return v;
}
inline int triKeyGroupEnvRaw() {
  static const int v = [] {
    const char* s = getenv("AF3_TRIA_KG");
    if (!s || !*s) return -1;
    const int a = atoi(s);
    if (a <= 0) return 0;
    if (a == 1) return 1;
    if (a == 2) return 2;
    if (a >= 8) return 8;
    return 4;
  }();
  return v;
}
inline int triKeyGroupEnv() {
  return (lfmath::allowReducedWork() && lfmath::allowToma()) ? triKeyGroupEnvRaw() : 0;
}
inline int triKeyGroupFor(int n) {
  if (!lfmath::allowReducedWork() || !lfmath::allowToma()) return 0;
  const int e = triKeyGroupEnvRaw();
  if (e >= 0) return e;
  return (n >= 768) ? 8 : 4;
}
inline uint8_t* triKeyScratch(int slot, size_t need) {   // (slot 0: pooled K/V, slot 1: pooled bias)
  static LF_TLS uint8_t* buf[2] = { nullptr, nullptr };
  static LF_TLS size_t cap[2] = { 0, 0 };
  if (need > cap[slot] && !capturingNow()) {
    uint8_t* nb = nullptr;
    cudaError_t e = cudaMalloc(&nb, need);
    if (e == cudaSuccess) {
      if (buf[slot]) CK(cudaFree(buf[slot]));
      buf[slot] = nb; cap[slot] = need;
    } else if (e == cudaErrorMemoryAllocation) {
      cudaGetLastError();
    } else {
      CK(e);
    }
  }
  return need <= cap[slot] ? buf[slot] : nullptr;
}
inline bool triKeyFuseEnv() {
  static const bool v = !(getenv("AF3_TRIA_FUSE") && !atoi(getenv("AF3_TRIA_FUSE")));
  return v;
}
struct TriKeyPlan {
  bool ready = false;
  int n = 0, km = 0, kg = 0;
  int* d_m0 = nullptr;
  int* d_m1 = nullptr;
  size_t cap = 0;
  // (#1223b Stage 2: fused XOR4/XOR8 producer in toutGin90K & goutgGin90K; ChatGPT 04:50 out(x) V8T trick)
  bool fusedReady = false;
  int nReg = 0, nIrreg = 0, tM = 0, kmFused = 0;
  int* d_tileSlot = nullptr;   // [T]: >=0 => regIdx (0..nReg-1); <0 => -1 - irregIdx (0..nIrreg-1)
  int* d_fm0 = nullptr;        // [kmFused]: permuted original key ranges for bias pooling
  int* d_fm1 = nullptr;
  int* d_irregM0 = nullptr;    // [kmFused]: remapped key ranges inside nIrreg-tile side buffer for g >= 16*nReg
  int* d_irregM1 = nullptr;
  size_t tileCap = 0;
  size_t fCap = 0;
};
inline LF_TLS TriKeyPlan TRI_KEY_PLAN;
inline LF_TLS bool TRI_KEY_PASS = false;
inline LF_TLS unsigned TRI_KEY_CALLS = 0;
inline LF_TLS const uint8_t* TRI_KEY_FUSED_IRREG = nullptr;
inline LF_TLS int TRI_KEY_FUSED_NIRREG = 0;
inline std::pair<int, int> triKeyRangeEnv() {
  static const std::pair<int, int> r = []() -> std::pair<int, int> {
    const char* s = getenv("AF3_TRIA_RANGE");
    if (!s || !*s) return { 0, 10 };
    int a = 0, b = 0;
    if (sscanf(s, "%d:%d", &a, &b) == 2 && a >= 0 && b >= a) return { a, b };
    return { 0, 10 };
  }();
  return r;
}
}
// The named scratch comes from one stream-ordered pool that keeps what it is given back (release threshold: never):
// a large input gives each stage's scratch back for the next, and a fresh cudaMalloc of a big buffer is not cheap
// here - 0.9 ms at 1 GB, 37 at 2, 145 at 4 - while the pool hands the same pages to the next stage's buffers, of
// any shape, in 0.01 ms (it reserves the most a stage asked for, not the sum). What it holds idle is free memory to
// every question asked of the card (deviceMemInfo), and a plain allocation refused while it holds some trims it
// and asks again (devMalloc).
inline cudaMemPool_t scratchPool() {
  static LF_TLS cudaMemPool_t pool = [] {
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    CK(cudaGetDevice(&props.location.id));
    cudaMemPool_t p; CK(cudaMemPoolCreate(&p, &props));
    uint64_t never = ~0ull; CK(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &never));
    return p;
  }();
  return pool;
}
// ...and a pool of its own for what outlives a stage (poolAllocT: the modules' weight caches made on first use, the
// recycled pair): cut from the scratch pool, each such buffer pinned the chunk it landed in among a stage's scratch, so
// that chunk could never be given back however much of it fell idle
inline cudaMemPool_t heldPool() {
  static LF_TLS cudaMemPool_t pool = [] {
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    CK(cudaGetDevice(&props.location.id));
    cudaMemPool_t p; CK(cudaMemPoolCreate(&p, &props));
    uint64_t never = ~0ull; CK(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &never));
    return p;
  }();
  return pool;
}
inline size_t poolIdle() {
  // (a pool may not be asked while a stream captures - a recycle pass asks roomFor as it is captured - so there the
  // last answer, which the eager pass it repeats was given)
  static LF_TLS size_t last = 0;
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return last;
  size_t idle = 0;
  for (cudaMemPool_t p : {scratchPool(), heldPool()}) {
    uint64_t reserved = 0, used = 0;
    CK(cudaMemPoolGetAttribute(p, cudaMemPoolAttrReservedMemCurrent, &reserved));
    CK(cudaMemPoolGetAttribute(p, cudaMemPoolAttrUsedMemCurrent, &used));
    idle += reserved > used ? reserved - used : 0;
  }
  return last = idle;
}
inline LF_TLS uint64_t MEM_GEN = 1;
// ---------------------------------------------------------------- scratch pages
// 🔴 A LARGE SCRATCH BUFFER ON A CARD SHORT OF ROOM IS PAGES, NOT ONE ALLOCATION. The pool keeps what it is given back
// in the pieces it was cut into: with live blocks among them, 5.2 GB of a pool's idle pages could not hold one 0.60 GB
// buffer (1,536 tokens with 11.3 GiB of a 40 GB A100 free); and from cudaMalloc each stage's buffers cost more than
// the fragments did (32.1 s against 25.9). Here physical memory is held in PAGE-sized pieces, and a buffer is a range
// of addresses with as many pieces mapped onto it as it needs: given back, its pieces are any later buffer's - nothing
// fragments, and reuse is a few mappings. The driver's calls come through the runtime's entry points (nothing links
// libcuda). Idle pieces count as free memory (deviceMemInfo) and are released when the card is asked for more.
namespace pages {
constexpr size_t PAGE = (size_t)32 << 20;
struct Calls {
  CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  CUresult (*addrFree)(CUdeviceptr, size_t);
  CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  CUresult (*release)(CUmemGenericAllocationHandle);
  CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  CUresult (*unmap)(CUdeviceptr, size_t);
  CUresult (*access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
};
inline const Calls& calls() {
  static const Calls c = [] {   // (process-wide and read-only: the driver's entry points, resolved once)
    Calls v{};
    auto get = [](const char* name, void** fn) {
      cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
      CK(cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q));
#else
      CK(cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q));
#endif
      if (q != cudaDriverEntryPointSuccess || !*fn) { fprintf(stderr, "the driver has no %s\n", name); lfExit(1); }
    };
    get("cuMemAddressReserve", (void**)&v.reserve); get("cuMemAddressFree", (void**)&v.addrFree);
    get("cuMemCreate", (void**)&v.create); get("cuMemRelease", (void**)&v.release);
    get("cuMemMap", (void**)&v.map); get("cuMemUnmap", (void**)&v.unmap); get("cuMemSetAccess", (void**)&v.access);
    return v;
  }();
  return c;
}
// 🔴 A BUFFER GIVEN BACK STAYS MAPPED until its pages are wanted: a stage on the short-of-room paths gives its buffers
// back and the next pass asks for the same sizes again, and unmapped and mapped afresh each time the pages cost 10%
// of a fold (1,024 tokens with 10.5 GiB of an A100 free: 11.45 s against the pool's 10.36). Kept, a buffer of the same
// span comes back as it was; another size takes the idle pages first, then a kept buffer's (unmapped), then the card's
struct Buf { size_t span; std::vector<CUmemGenericAllocationHandle> held; bool kept = false; };
inline LF_TLS std::vector<CUmemGenericAllocationHandle> IDLE;     // pieces no buffer holds
inline LF_TLS std::map<void*, Buf> BUFS;
inline LF_TLS std::multimap<size_t, void*> KEPT;                   // given back, still mapped: span -> address
inline size_t idle() {
  size_t kept = 0; for (auto& [span, p] : KEPT) kept += span;
  return IDLE.size() * PAGE + kept;
}
inline void unmapKept(std::multimap<size_t, void*>::iterator k) {
  auto it = BUFS.find(k->second);
  const Calls& c = calls();
  c.unmap((CUdeviceptr)k->second, it->second.span); c.addrFree((CUdeviceptr)k->second, it->second.span);
  for (auto h : it->second.held) IDLE.push_back(h);
  BUFS.erase(it); KEPT.erase(k);
}
inline void trim() {     // (every kept buffer unmapped, and the idle pieces back to the card)
  if (!KEPT.empty() || !IDLE.empty()) ++MEM_GEN;
  while (!KEPT.empty()) unmapKept(KEPT.begin());
  for (auto h : IDLE) calls().release(h);
  IDLE.clear();
}
// 🔴 ...AND THE CARD ITSELF KEPT FREE BESIDE THEM: idle and kept pieces count as free memory (deviceMemInfo), so every
// size the fold chose saw them as room - but some of what a fold needs comes from the driver alone, never from these
// pieces: a kernel's code loaded on its first launch (CUDA loads modules lazily), and the runtime's own allocations.
// Protenix-2 at 4,160 tokens on a 40 GB A100 held 25.9 GB of idle pieces with 0.21 GB of the card free, and the first
// launch of its single track's kernels failed - "CUDA unknown error before stage single" (or "out of memory"), and
// only where the host ran ahead of the device: with every stage synchronised it folded (2026-12-01). So the card keeps
// CARD_FREE_KEPT free of them: given back to it after each synchronised release, and asked of it before a new piece
static constexpr size_t CARD_FREE_KEPT = (size_t)1 << 30;
inline size_t cardFree() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return f; }
inline void releaseIdle(size_t want) {     // (idle pieces back to the card until it has `want` free)
  while (!IDLE.empty() && cardFree() < want) { calls().release(IDLE.back()); IDLE.pop_back(); ++MEM_GEN; }
}
inline void keepCardFree() {     // (the caller has waited for the device: nothing reads a kept buffer)
  if (cardFree() >= CARD_FREE_KEPT) return;
  releaseIdle(CARD_FREE_KEPT);
  while (cardFree() < CARD_FREE_KEPT && !KEPT.empty()) { unmapKept(std::prev(KEPT.end())); releaseIdle(CARD_FREE_KEPT); }
}
inline void giveBack(void* p) {    // (the caller has waited for the device: nothing reads it)
  Buf& b = BUFS[p];
  b.kept = true; KEPT.emplace(b.span, p); ++MEM_GEN;
}
// `bytes` as pages, or cudaErrorMemoryAllocation with nothing kept
inline cudaError_t take(void** p, size_t bytes) {
  const Calls& c = calls();
  const size_t n = (bytes + PAGE - 1) / PAGE, span = n * PAGE;
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  int dev; CK(cudaGetDevice(&dev)); prop.location.id = dev;
  auto same = KEPT.find(span);
  if (same != KEPT.end()) {     // (one of this span, still mapped)
    *p = same->second; BUFS[*p].kept = false; KEPT.erase(same); ++MEM_GEN;
    return cudaSuccess;
  }
  Buf b{span, {}};
  while (b.held.size() < n) {
    if (!IDLE.empty()) { b.held.push_back(IDLE.back()); IDLE.pop_back(); continue; }
    // (a new piece would leave the card short: a kept buffer's pieces first - nothing reads one, its caller waited)
    if (!KEPT.empty() && cardFree() < PAGE + CARD_FREE_KEPT) { unmapKept(std::prev(KEPT.end())); continue; }
    CUmemGenericAllocationHandle h;
    CUresult r = c.create(&h, PAGE, &prop, 0);
    if (r == CUDA_ERROR_OUT_OF_MEMORY && !KEPT.empty()) { unmapKept(std::prev(KEPT.end())); continue; }   // (the largest kept one's)
    if (r == CUDA_ERROR_OUT_OF_MEMORY) { CK(lfDeviceSynchronize()); CK(cudaMemPoolTrimTo(scratchPool(), 0)); CK(cudaMemPoolTrimTo(heldPool(), 0)); r = c.create(&h, PAGE, &prop, 0); }
    if (r != CUDA_SUCCESS) { for (auto k : b.held) IDLE.push_back(k); return cudaErrorMemoryAllocation; }
    b.held.push_back(h);
  }
  CUdeviceptr base = 0;
  if (c.reserve(&base, span, PAGE, 0, 0) != CUDA_SUCCESS) { for (auto k : b.held) IDLE.push_back(k); return cudaErrorMemoryAllocation; }
  for (size_t i = 0; i < n; ++i)
    if (c.map(base + i * PAGE, PAGE, 0, b.held[i], 0) != CUDA_SUCCESS) { fprintf(stderr, "scratch pages: map failed\n"); lfExit(1); }
  CUmemAccessDesc a{}; a.location = prop.location; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (c.access(base, span, &a, 1) != CUDA_SUCCESS) { fprintf(stderr, "scratch pages: access failed\n"); lfExit(1); }
  *p = (void*)base; BUFS[*p] = std::move(b); ++MEM_GEN;
  return cudaSuccess;
}
}  // namespace pages
// a scratch buffer given back, whichever way it was made
inline void scratchFree(void* p) {
  if (pages::BUFS.count(p)) pages::giveBack(p); else { CK(cudaFreeAsync(p, STREAM)); ++MEM_GEN; }
}
// 🔴 inside a capture, the answer the eager pass last got: a captured pass must choose what its eager pass chose, and
// cudaMemGetInfo is the CARD's free memory, which another process moves between the two - a chunk sized larger in
// the capture than in the pass that sized its scratch killed the fold ("scratch slot.0 grows inside a graph
// capture", rosettafold3 beside three other folding processes, 2026-10-31; alone the same fold is clean)
// A --memory budget's reservation: the card's free memory beyond the budget, held as one allocation (memBudget)
inline LF_TLS size_t MEM_BALLAST = 0;
// ...and what is kept spare beside a whole form: a fixed amount where a port sets one (AF3), the card's fractions where
// it does not (AF2, ESMFold2) - an eighth of the card kept 5 GB spare on a 40 GB A100 and 12 on a 96 GB card, which at
// 256 tokens declined three whole forms of under 1 GB together with 4 GB free (1.03x that fold)
inline LF_TLS size_t MEM_RESERVE = 0;
inline size_t spareKept(size_t total, int fraction) { return MEM_RESERVE ? MEM_RESERVE : total / fraction; }
// 🔴 ON A GPU THAT SHARES THE HOST'S MEMORY (a DGX Spark's GB10: cudaDevAttrIntegrated) cudaMemGetInfo's free memory is
// Linux's MemFree, which leaves out the file cache the kernel gives back on demand - 52.9 GB "free" with 124 GB
// available, ~70 GB of it the cache of weight files read earlier. Every short-of-room rule then took its big-input path
// with the memory there: ESMFold2 at 1024 tokens folded its trunk in the blocked forms, without the FP8 kernels, 86.9 s
// where the whole forms are 38.5 (2026-11-15) - and by how much depended on what the cache happened to hold. There,
// free is MemAvailable (/proc/meminfo); 0 off such a device or where it cannot be read
inline size_t unifiedAvailable() {
  static const bool unified = [] {
    int d = 0, v = 0;
    return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, d) == cudaSuccess && v != 0;
  }();
  if (!unified) return 0;
  FILE* m = fopen("/proc/meminfo", "r");
  if (!m) return 0;
  char line[256];
  unsigned long long kb = 0;
  while (fgets(line, sizeof line, m)) if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
  fclose(m);
  return (size_t)kb * 1024;
}
inline void deviceMemInfo(size_t* f, size_t* t) {
  static LF_TLS size_t lastF = 0, lastT = 0;
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone && lastT != 0) { *f = lastF; *t = lastT; return; }
  // ...and outside one the answer stands until this process allocates or frees (MEM_GEN, which every allocation path
  // bumps - roomFor already asked this way): the driver was asked 867 times in a 68-token fold's trunk, 15 ms of its
  // 119 ms, for an answer that had not changed. Another process's allocation is missed until our own next one, which
  // is the window a caller had anyway between asking and allocating
  static LF_TLS uint64_t lastGen = 0;
  if (lastT != 0 && lastGen == MEM_GEN) { *f = lastF; *t = lastT; return; }
  CK(cudaMemGetInfo(f, t));
  const size_t idle = poolIdle() + pages::idle();
  if (const size_t available = unifiedAvailable(); available > *f) *f = std::min(available, *t);
  if (MEM_BALLAST) *t -= MEM_BALLAST;     // (a --memory budget: the card is the size it leaves, memBudget)
  *f += idle;
  lastF = *f; lastT = *t; lastGen = MEM_GEN;
}
// 🔴 A BUDGET IS A SMALLER CARD, NOT A SMALLER ANSWER TO "HOW MUCH IS FREE". It was that answer: free memory capped at
// what the budget had left, which steered every choice the fold makes by asking, and limited nothing else - an
// allocation past the budget simply succeeded, so the pool never met the refusal that, on a real card, makes it give
// back its idle pages and retry. On a 97.8 GB GH200, 4,096 tokens under --memory=40 held 62.7 GB where a 40 GB A100
// folds them in 39.3, and the A100 itself under --memory=30 held 40.2 (2026-12-01); and with more held than budgeted,
// "free" (the pool's idle pages) outgrew the budgeted total and --mem printed 18446744073 GB in use. Now the memory
// beyond the budget is taken from the card at once, as one allocation nothing touches: the driver refuses past the
// budget, the fold takes the paths and the retries of a card that size, and the total it reports is that card's.
inline void memBudget(size_t bytes) {
  size_t f, t; CK(cudaMemGetInfo(&f, &t));
  if (f <= bytes) return;     // (the card already has no more free than the budget)
  void* p = nullptr;
  if (lfMalloc(&p, f - bytes) != cudaSuccess) { fprintf(stderr, "--memory: could not set aside %.2f GB beyond the budget\n", (f - bytes) / 1e9); lfExit(1); }
  MEM_BALLAST = f - bytes; ++MEM_GEN;
  fprintf(stderr, "--memory: %.2f GB of the card's %.2f GB free set aside, %.2f GB left for the fold\n", MEM_BALLAST / 1e9, f / 1e9, bytes / 1e9);
}
inline void trimPool() { ++MEM_GEN; CK(lfDeviceSynchronize()); CK(cudaMemPoolTrimTo(scratchPool(), 0)); CK(cudaMemPoolTrimTo(heldPool(), 0)); }
template <class P> cudaError_t devMalloc(P** p, size_t bytes) {
  ++MEM_GEN;
  cudaError_t e = lfMalloc((void**)p, bytes);
  if (e == cudaErrorMemoryAllocation && (poolIdle() || pages::idle())) { cudaGetLastError(); trimPool(); pages::trim(); e = lfMalloc((void**)p, bytes); }
  return e;
}

// ---------------------------------------------------------------- the exported model
struct Entry { char kind; size_t offset, length; double value; int seg; size_t devOffset = 0; int rec = -1; };

// ---------------------------------------------------------------- a published bundle, read as it is
// A page bundle (manifest.json and its shards, int5/int3/int8/float16/float32 as tools/quantize_af3.py
// writes them) loads straight into a Model: its packed codes go to the device and are decoded there into
// the float32 copy, so nothing is decoded on the host and no float32 file is ever written (ESMFold2's was
// 2.9 GB from 0.35 GB of bundles, and a 2-vCPU Colab VM spent minutes making it). The decode is
// shared/weights/dtype.js's, to the bit: code * scale + zero in double, rounded once to float32.
struct BRec { int file; size_t byteOffset, scaleOffset, zeroOffset, elements, dst, first = 0; int kind, bits, block;
               int round16 = 0, accumulate = 0, addRec = -1; size_t rows = 0; int rowBlocks = 0; };
// kind: 0 float32, 1 float16, 2 int8 (symmetric), 3 packed int<bits> (asymmetric), 4 zeros (a map's `z`),
// 5 gathered (a map's `p` lines: parts of bundle tensors decoded into scratch, see GPart),
// 6 int8 as af3-any-model's blobs store it (a float32 scale per CHANNEL of the last axis, `block` of them, and per
//   BLOCK of rows: `rowBlocks` of the `rows`, ceil(rows / rowBlocks) rows each - its params.dequantise_int8),
// 7 bfloat16 (a blob's uint16 bit patterns),
// 8 a map's `c` line: literal values (byteOffset indexes Segment::consts) - stock AlphaFold 3's frozen Fourier
//   embedding, a constant of its source that DeepMind's af3.bin.zst does not carry;
// first: the element of the bundle tensor this entry starts at (a map's slice of a stacked tensor)
// round16 / accumulate / addRec: a DELTA bundle's `addTo` tensor (shared/bundles/delta-tensor-store.js) - the
// base's value rounded to float16, then the delta's decode added in float32 by the record addRec names
// A map's `p` line: one PART of a gathered tensor - a grid of up to 6 axes walked over the destination
// (dst + sum i_k * dstStride_k) and one or two sources (srcOff + sum i_k * srcStride_k, into a bundle
// tensor decoded whole into scratch). op: 'v' the source, 'x' the product of two (one float32 multiply,
// as the page's loader folds a LayerNorm scale into a projection), 'i' the source as an int32 (a
// residue table the bundle stores as float32), 'o' one. What no part covers is zero.
struct GPart { int rec, op, rank, nsrc; size_t dims[6], dst; long long dstStride[6]; int src[2]; size_t srcOff[2]; long long srcStride[2][6]; };
struct GPartD { unsigned long long o0, n, dst, off[2], dims[6]; long long ds[6], ss[2][6]; int rank, op; };
__global__ void __launch_bounds__(256, 8)
bundleGatherK(const float* __restrict__ scratch, const GPartD* __restrict__ parts, float* __restrict__ out) {
  __shared__ GPartD p;
  if (threadIdx.x == 0) p = parts[blockIdx.y];
  __syncthreads();
  for (unsigned long long o = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; o < p.n;
       o += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long r = p.o0 + o; long long d = (long long)p.dst, a = (long long)p.off[0], b = (long long)p.off[1];
    if (r <= 0xffffffffull) {
      uint32_t r32 = (uint32_t)r;
      for (int k = p.rank - 1; k >= 0; --k) {
        uint32_t dim = (uint32_t)p.dims[k];
        long long i = (long long)(r32 % dim); r32 /= dim;
        d += i * p.ds[k]; a += i * p.ss[0][k]; b += i * p.ss[1][k];
      }
    } else {
      for (int k = p.rank - 1; k >= 0; --k) {
        long long i = (long long)(r % p.dims[k]); r /= p.dims[k];
        d += i * p.ds[k]; a += i * p.ss[0][k]; b += i * p.ss[1][k];
      }
    }
    float v;
    if (p.op == 'o') v = 1.f;
    else if (p.op == 'x') v = __fmul_rn(__ldg(scratch + a), __ldg(scratch + b));
    else if (p.op == 'i') v = __int_as_float((int)__ldg(scratch + a));
    else v = __ldg(scratch + a);
    out[d] = v;
  }
}
// A JSON value (enough of JSON for a manifest)
struct Json {
  enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  double num = 0; std::string str; std::vector<Json> arr; std::vector<std::pair<std::string, Json>> obj;
  const Json* get(const std::string& k) const { for (auto& [n, v] : obj) if (n == k) return &v; return nullptr; }
  static Json parse(const std::string& text) { size_t i = 0; Json v = value(text, i); return v; }
  static void ws(const std::string& s, size_t& i) { while (i < s.size() && isspace((unsigned char)s[i])) ++i; }
  static std::string string_(const std::string& s, size_t& i) {
    std::string out; ++i;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i; char c = s[i++];
        if (c == 'n') out += '\n'; else if (c == 't') out += '\t'; else if (c == 'u') { out += '?'; i += 4; }
        else out += c;
      } else out += s[i++];
    }
    ++i; return out;
  }
  static Json value(const std::string& s, size_t& i) {
    ws(s, i); Json v;
    if (i >= s.size()) { fprintf(stderr, "manifest: unexpected end\n"); lfExit(1); }
    char c = s[i];
    if (c == '{') {
      v.t = OBJ; ++i; ws(s, i);
      if (s[i] == '}') { ++i; return v; }
      for (;;) {
        ws(s, i); std::string k = string_(s, i); ws(s, i); ++i;     // ':'
        v.obj.push_back({k, value(s, i)}); ws(s, i);
        if (s[i] == ',') { ++i; continue; }
        ++i; return v;                                            // '}'
      }
    }
    if (c == '[') {
      v.t = ARR; ++i; ws(s, i);
      if (s[i] == ']') { ++i; return v; }
      for (;;) { v.arr.push_back(value(s, i)); ws(s, i); if (s[i] == ',') { ++i; continue; } ++i; return v; }
    }
    if (c == '"') { v.t = STR; v.str = string_(s, i); return v; }
    if (!strncmp(s.c_str() + i, "true", 4)) { v.t = BOOL; v.num = 1; i += 4; return v; }
    if (!strncmp(s.c_str() + i, "false", 5)) { v.t = BOOL; i += 5; return v; }
    if (!strncmp(s.c_str() + i, "null", 4)) { i += 4; return v; }
    char* end; v.t = NUM; v.num = strtod(s.c_str() + i, &end); i = end - s.c_str(); return v;
  }
};
// the decode, one tensor of the shard a blockIdx.y
struct BDecode { unsigned long long src, dst, n, scale, zero, first, rows; int kind, bits, block, flags, rowBlocks; };   // flags: 1 round16, 2 accumulate
__device__ __forceinline__ float bundleHalf(const unsigned char* __restrict__ p) {
  unsigned short h = (((uintptr_t)p & 1) == 0) ? __ldg(reinterpret_cast<const unsigned short*>(p))
                                               : (unsigned short)(__ldg(p) | (__ldg(p + 1) << 8));
  return __half2float(__ushort_as_half(h));
}
__global__ void __launch_bounds__(256, 8)
bundleDecodeK(const unsigned char* __restrict__ raw, const BDecode* __restrict__ table, float* __restrict__ out) {
  __shared__ BDecode d;
  if (threadIdx.x == 0) d = table[blockIdx.y];
  __syncthreads();
  unsigned long long o0 = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (o0 >= d.n) return;
  uint32_t block32 = (uint32_t)d.block;
  int bshift = (block32 > 0 && (block32 & (block32 - 1)) == 0) ? (__ffs((int)block32) - 1) : -1;
  unsigned long long groupBits = ((unsigned long long)d.block * d.bits / 8) * 8;
  unsigned long long g6 = (d.kind == 6 && d.rowBlocks > 0) ? (d.rows + d.rowBlocks - 1) / d.rowBlocks : 1;
  uint32_t g6_32 = (uint32_t)g6, codeMask = (1u << d.bits) - 1u;
  int kind = d.kind, flags = d.flags, bits = d.bits;
  unsigned long long src = d.src, dst = d.dst, n = d.n, scaleOff = d.scale, zeroOff = d.zero, first = d.first;
  for (unsigned long long o = o0; o < n; o += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long i = first + o;     // the bundle tensor's element
    float v;
    if (kind == 4) { out[dst + o] = 0.f; continue; }
    if (kind == 0) { unsigned int w; memcpy(&w, raw + src + 4 * i, 4); v = __uint_as_float(w); }
    else if (kind == 1) v = bundleHalf(raw + src + 2 * i);
    else if (kind == 2) {
      unsigned long long g = (bshift >= 0) ? (i >> bshift) : ((i <= 0xffffffffull) ? ((uint32_t)i / block32) : (i / block32));
      double scale = (double)bundleHalf(raw + scaleOff + 2 * g);
      v = (float)__dmul_rn((double)(signed char)__ldg(raw + src + i), scale);
    } else if (kind == 6) {          // (float32 times float32, as numpy multiplies them)
      unsigned long long row, col, rg;
      if (i <= 0xffffffffull) {
        uint32_t i32 = (uint32_t)i;
        uint32_t r32 = (bshift >= 0) ? (i32 >> bshift) : (i32 / block32);
        col = (bshift >= 0) ? (i32 & (block32 - 1)) : (i32 - r32 * block32);
        row = r32;
        rg = r32 / g6_32;
      } else {
        row = i / block32; col = i % block32; rg = row / g6;
      }
      unsigned int w; memcpy(&w, raw + scaleOff + 4 * (rg * block32 + col), 4);
      v = __fmul_rn((float)(signed char)__ldg(raw + src + i), __uint_as_float(w));
    } else if (kind == 7) {
      unsigned int h = (unsigned int)(__ldg(raw + src + 2 * i) | (__ldg(raw + src + 2 * i + 1) << 8));
      v = __uint_as_float(h << 16);
    } else {
      unsigned long long g, rem;
      if (bshift >= 0) {
        g = i >> bshift;
        rem = i & (unsigned long long)(block32 - 1);
      } else if (i <= 0xffffffffull) {
        uint32_t i32 = (uint32_t)i, g32 = i32 / block32;
        g = g32; rem = i32 - g32 * block32;
      } else {
        g = i / block32; rem = i % block32;
      }
      unsigned long long bit = g * groupBits + rem * bits, byte = bit >> 3;
      unsigned int code = ((__ldg(raw + src + byte) | (__ldg(raw + src + byte + 1) << 8)) >> (bit & 7)) & codeMask;
      double scale = (double)bundleHalf(raw + scaleOff + 2 * g), zero = (double)bundleHalf(raw + zeroOff + 2 * g);
      v = (float)__dadd_rn(__dmul_rn((double)code, scale), zero);
    }
    if (flags & 1) v = __half2float(__float2half_rn(v));
    out[dst + o] = (flags & 2) ? __fadd_rn(out[dst + o], v) : v;
  }
}
inline float hostHalf(const unsigned char* p) { __half_raw r; r.x = (unsigned short)(p[0] | (p[1] << 8)); return __half2float(__half(r)); }
// model.idx/model.bin pairs, mapped: the input's directory and (af2, ef2 --weights=DIR) the weights'
// On the device every tensor starts on 16 bytes (devOffset), wherever the file packed it: cuBLAS's
// vector-load kernels need it (align1 kernels otherwise, and a batched GEMM, which cannot see its
// pointers, faults). runs: the file's byte ranges and where each lands, in file order.
struct Run { size_t src, dst, bytes; };
// data: the file mapped, only once the host reads an entry (f()): a large file goes to the device by
// pread into pinned buffers - a mapping of the 2.9 GB ef2 weights cost ~300 ms of page faults to
// read and 275 ms more to tear down when the process exited, after its PDB was written
struct Segment { const float* data; size_t bytes; float* device; std::map<std::string, void*> halfMirrors;
                 int fd = -1;
                 size_t deviceBytes = 0; std::vector<Run> runs;
                 bool bundle = false; std::string dir; std::vector<std::string> files; std::vector<BRec> recs;
                 std::map<int, std::vector<float>> hostCopies;     // a bundle tensor the host read, decoded
                 std::vector<BRec> srcRecs; size_t scratchElems = 0; std::vector<GPart> parts;   // (gathered tensors)
                 // RESIDENT int8 (loadBundle's residentPrefix): tensors kept on the device as their codes and scales,
                 // never decoded into the float32 copy - a model too large for it (ESM-C 6B: 25 GB as float32, 6.4 GB
                 // as codes; ESM2 3B: 11 and 2.7) - each with where its codes and scales land in `resident`
                 struct Res { BRec b; size_t codes, scales; };
                 std::vector<Res> residentRecs; unsigned char* resident = nullptr; size_t residentBytes = 0;
                 std::vector<std::vector<float>> consts;   // (a map's `c` lines, kind 8)
               };
// A float32 array as a NumPy .npy file (format 1.0: magic, header dict padded to 64 bytes, data)
inline void writeNpy(const std::string& path, const std::vector<float>& data, const std::vector<size_t>& shape) {
  std::string dims;
  for (size_t k = 0; k < shape.size(); ++k) dims += std::to_string(shape[k]) + (shape.size() == 1 || k + 1 < shape.size() ? "," : "");
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); lfExit(1); }
  const char magic[] = "\x93NUMPY\x01\x00";
  fwrite(magic, 1, 8, f);
  uint16_t len = (uint16_t)header.size(); fwrite(&len, 2, 1, f);
  fwrite(header.data(), 1, header.size(), f);
  fwrite(data.data(), 4, data.size(), f);
  fclose(f);
}
// ---------------------------------------------------------------- af3-any-model's published blobs
// sokrypton/af3-any-model on Hugging Face publishes each model as ONE zstd-compressed stream of haiku records
// (alphafold3/model/params.py encode_record: <5i> scope, name, dtype, shape lengths and the payload's bytes,
// then the strings, the shape and the C-order payload). Its tensor names are the ones LocalFold's bundles were
// exported under, so a port's .map reads a blob as it reads a bundle. Decompressed ONCE, to `<blob>.raw` beside
// it, through the system's libzstd (dlopen: no headers, no build dependency), and read as a one-shard bundle.
struct ZstdIn { const void* src; size_t size, pos; };
struct ZstdOut { void* dst; size_t size, pos; };
// decompressed into `<blob>.raw/NNN` shards of at most BLOB_SHARD bytes, split at record boundaries, so the upload
// reads it as it reads a bundle's shards: two pinned buffers of one shard each, not two of a 2.8 GB stream
inline constexpr size_t BLOB_SHARD = 256ull << 20;
// Separate processes (or --multi workers) may initialize the same language
// tower concurrently. Publish one complete extraction, then reuse it.
struct WeightCacheLock {
  int fd;
  explicit WeightCacheLock(const std::string& path) {
    fd = open(path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd < 0 || flock(fd, LOCK_EX)) {
      fprintf(stderr, "cannot lock weight cache %s: %s\n", path.c_str(), strerror(errno)); lfExit(1);
    }
  }
  ~WeightCacheLock() { flock(fd, LOCK_UN); close(fd); }
  WeightCacheLock(const WeightCacheLock&) = delete;
  WeightCacheLock& operator=(const WeightCacheLock&) = delete;
};

// Keep the filename-only done marker compatible with existing native binaries.
// New caches record byte sizes in a separate manifest.
// Check every record boundary in either format before trusting a published cache.
inline std::vector<std::string> weightCacheShards(const std::string& dir) {
  std::vector<std::string> files; std::ifstream done(dir + "/done"); std::string line;
  std::ifstream sizes(dir + "/sizes"); const bool hasSizes = bool(sizes);
  std::map<std::string, uint64_t> sizeOf; std::string file; uint64_t size;
  while (sizes >> file >> size) sizeOf[file] = size;
  while (std::getline(done, line)) {
    std::istringstream row(line); std::string name; row >> name;
    if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos) return {};
    if (hasSizes && (!sizeOf.count(name) || !sizeOf[name])) return {};
    uint64_t expected = hasSizes ? sizeOf[name] : 0;
    const std::string path = dir + "/" + name;
    int fd = open(path.c_str(), O_RDONLY); struct stat st;
    if (fd < 0) return {};
    bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
                 (!expected || (uint64_t)st.st_size == expected);
    uint64_t at = 0, bytes = valid ? (uint64_t)st.st_size : 0;
    while (valid && at < bytes) {
      int32_t h[5];
      valid = bytes - at >= sizeof h && pread(fd, h, sizeof h, at) == sizeof h;
      if (!valid) break;
      valid = h[0] >= 0 && h[1] >= 0 && h[2] >= 0 && h[3] >= 0 &&
              h[0] <= 65536 && h[1] <= 65536 && h[2] <= 256 && h[3] <= 128;
      if (!valid) break;
      uint64_t length = 20ull + h[0] + h[1] + h[2] + 4ull * h[3] + (uint32_t)h[4];
      valid = length <= bytes - at; at += length;
    }
    close(fd);
    if (!valid || at != bytes) return {};
    files.push_back(path);
  }
  return files;
}
inline std::string weightCacheTemporary(const std::string& dir) {
  // (called with the cache's lock held, so nothing else is writing beside it: a damaged published cache and any
  // <dir>.part.* left by a process that died mid-write are deleted, not kept - each can be several GB)
  auto removeTree = [](const std::string& path) {
    std::error_code ec; std::filesystem::remove_all(path, ec);
    if (ec) { fprintf(stderr, "cannot remove %s: %s\n", path.c_str(), ec.message().c_str()); lfExit(1); }
  };
  struct stat st;
  if (lstat(dir.c_str(), &st) == 0) {
    fprintf(stderr, "replacing an incomplete or damaged weight cache at %s\n", dir.c_str());
    removeTree(dir);
  }
  {
    std::filesystem::path base(dir);
    std::error_code ec;
    const std::string stem = base.filename().string();
    for (auto& e : std::filesystem::directory_iterator(base.parent_path().empty() ? "." : base.parent_path(), ec)) {
      const std::string n = e.path().filename().string();
      if (n.rfind(stem + ".part.", 0) == 0 || n.rfind(stem + ".invalid.", 0) == 0) removeTree(e.path().string());
    }
  }
  std::string tmp = dir + ".part.XXXXXX";
  if (!mkdtemp(tmp.data())) { fprintf(stderr, "cannot create cache beside %s\n", dir.c_str()); lfExit(1); }
  chmod(tmp.c_str(), 0755);       // (mkdtemp makes it 0700: the published cache is shared, like the weights it holds)
  return tmp;
}
inline void weightCacheComplete(const std::string& tmp, const std::vector<std::string>& names) {
  std::ofstream done(tmp + "/done"), sizes(tmp + "/sizes");
  for (auto& name : names) {
    struct stat st;
    if (stat((tmp + "/" + name).c_str(), &st)) { fprintf(stderr, "cannot stat cache %s\n", tmp.c_str()); lfExit(1); }
    done << name << "\n";
    sizes << name << " " << st.st_size << "\n";
  }
  done.close(); sizes.close();
  if (!done || !sizes || weightCacheShards(tmp).size() != names.size() || names.empty()) {
    fprintf(stderr, "incomplete weight cache %s\n", tmp.c_str()); lfExit(1);
  }
}

inline std::vector<std::string> blobShards(const std::string& blob) {
  std::string dir = blob + ".raw";
  auto listed = [&]() { return weightCacheShards(dir); };
  if (auto have = listed(); !have.empty()) return have;
  WeightCacheLock cacheLock(dir + ".lock");
  if (auto have = listed(); !have.empty()) return have;
  void* lib = dlopen("libzstd.so.1", RTLD_NOW);
  if (!lib) lib = dlopen("libzstd.so", RTLD_NOW);
  if (!lib) { fprintf(stderr, "reading %s needs libzstd (libzstd.so.1): %s\n", blob.c_str(), dlerror()); lfExit(1); }
  auto sym = [&](const char* n) { void* f = dlsym(lib, n); if (!f) { fprintf(stderr, "libzstd has no %s\n", n); lfExit(1); } return f; };
  auto create = (void* (*)())sym("ZSTD_createDStream");
  auto init = (size_t (*)(void*))sym("ZSTD_initDStream");
  auto step = (size_t (*)(void*, ZstdOut*, ZstdIn*))sym("ZSTD_decompressStream");
  auto isError = (unsigned (*)(size_t))sym("ZSTD_isError");
  auto errName = (const char* (*)(size_t))sym("ZSTD_getErrorName");
  auto release = (size_t (*)(void*))sym("ZSTD_freeDStream");
  FILE* in = fopen(blob.c_str(), "rb");
  if (!in) { fprintf(stderr, "cannot read %s\n", blob.c_str()); lfExit(1); }
  std::string tmp = weightCacheTemporary(dir);
  // the decompressed stream in order; whole records cut into shards as they complete
  std::vector<char> pending; std::vector<std::string> names; FILE* out = nullptr; size_t inShard = 0;
  auto emit = [&](bool flushAll) {
    size_t at = 0;
    for (;;) {
      if (pending.size() - at < 20) break;
      int32_t h[5]; memcpy(h, pending.data() + at, 20);
      size_t len = 20 + (size_t)h[0] + h[1] + h[2] + 4 * (size_t)h[3] + (size_t)(uint32_t)h[4];
      if (pending.size() - at < len) break;
      // (never before a `__q_scale`: an int8 tensor's scales share its shard)
      std::string nm(pending.data() + at + 20 + h[0], (size_t)h[1]);
      bool scale = nm.size() > 9 && !nm.compare(nm.size() - 9, 9, "__q_scale");
      if (!out || (inShard > 0 && inShard + len > BLOB_SHARD && !scale)) {
        if (out && fclose(out)) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); lfExit(1); }
        char file[16]; snprintf(file, sizeof file, "%03zu", names.size()); names.push_back(file);
        out = fopen((tmp + "/" + file).c_str(), "wb"); inShard = 0;
        if (!out) { fprintf(stderr, "cannot write %s/%s\n", tmp.c_str(), file); lfExit(1); }
      }
      fwrite(pending.data() + at, 1, len, out); inShard += len; at += len;
    }
    pending.erase(pending.begin(), pending.begin() + at);
    if (flushAll && !pending.empty()) { fprintf(stderr, "%s: a truncated record\n", blob.c_str()); lfExit(1); }
  };
  void* ds = create(); init(ds);
  std::vector<char> ib(1 << 20), ob(1 << 22);
  size_t got, last = 0;
  auto take = [&](ZstdIn& zi) {
    ZstdOut zo{ ob.data(), ob.size(), 0 };
    last = step(ds, &zo, &zi);
    if (isError(last)) { fprintf(stderr, "%s: %s\n", blob.c_str(), errName(last)); lfExit(1); }
    pending.insert(pending.end(), ob.data(), ob.data() + zo.pos);
    if (pending.size() > (64u << 20)) emit(false);
    return zo.pos;
  };
  while ((got = fread(ib.data(), 1, ib.size(), in)) > 0) { ZstdIn zi{ ib.data(), got, 0 }; while (zi.pos < zi.size) take(zi); }
  while (last != 0) { ZstdIn zi{ nullptr, 0, 0 }; if (take(zi) == 0) break; }   // (0: the frame is done)
  release(ds); fclose(in);
  if (last != 0) { fprintf(stderr, "%s: a truncated stream\n", blob.c_str()); lfExit(1); }
  emit(true);
  if (out && fclose(out)) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); lfExit(1); }
  weightCacheComplete(tmp, names);
  if (rename(tmp.c_str(), dir.c_str())) { fprintf(stderr, "cannot write %s\n", dir.c_str()); lfExit(1); }
  return listed();
}
// A blob's companion `<model>.lm.npz` (af3-any-model's ESMFold2: its language-model shim, published beside the blob):
// numpy's zip of .npy arrays, stored uncompressed. Written ONCE as blob records - scope `lm`, the array's name - into
// `<npz>.raw/000`, so the blob's own reader takes them as one more shard. Only what numpy writes for these: stored
// members (method 0), little-endian float32, C order; anything else is refused by name.
inline std::vector<std::string> npzShards(const std::string& npz) {
  std::string dir = npz + ".raw", shard = dir + "/000";
  if (auto have = weightCacheShards(dir); !have.empty()) return have;
  WeightCacheLock cacheLock(dir + ".lock");
  if (auto have = weightCacheShards(dir); !have.empty()) return have;
  std::ifstream in(npz, std::ios::binary);
  std::string z((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto u16 = [&](size_t at) { return (uint32_t)(uint8_t)z[at] | (uint32_t)(uint8_t)z[at + 1] << 8; };
  auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
  auto u64 = [&](size_t at) { return (uint64_t)u32(at) | (uint64_t)u32(at + 4) << 32; };
  auto fail = [&](const std::string& why) { fprintf(stderr, "%s: %s\n", npz.c_str(), why.c_str()); lfExit(1); };
  size_t eocd = z.rfind(std::string("PK\x05\x06", 4));
  if (z.size() < 22 || eocd == std::string::npos) fail("not a zip");
  uint64_t entries = u16(eocd + 10), cd = u32(eocd + 16);
  if (cd == 0xffffffffu || entries == 0xffff) {      // (zip64: the record the locator names)
    size_t loc = z.rfind(std::string("PK\x06\x07", 4));
    if (loc == std::string::npos) fail("a zip64 archive with no locator");
    size_t e64 = (size_t)u64(loc + 8);
    entries = u64(e64 + 32); cd = u64(e64 + 48);
  }
  std::string tmp = weightCacheTemporary(dir);
  FILE* out = fopen((tmp + "/000").c_str(), "wb");
  if (!out) fail("cannot write " + tmp);
  size_t at = (size_t)cd;
  for (uint64_t k = 0; k < entries; ++k) {
    if (u32(at) != 0x02014b50u) fail("a malformed central directory");
    uint32_t method = u16(at + 10), nameLen = u16(at + 28), extraLen = u16(at + 30), commentLen = u16(at + 32);
    uint64_t csize = u32(at + 20), local = u32(at + 42);
    std::string name = z.substr(at + 46, nameLen);
    for (size_t e = at + 46 + nameLen; e + 4 <= at + 46 + nameLen + extraLen;) {     // (zip64 sizes and offset)
      uint32_t id = u16(e), len = u16(e + 2); size_t f = e + 4;
      if (id == 1) {
        if (u32(at + 24) == 0xffffffffu) f += 8;
        if (csize == 0xffffffffu) { csize = u64(f); f += 8; }
        if (local == 0xffffffffu) local = u64(f);
      }
      e += 4 + len;
    }
    at += 46 + nameLen + extraLen + commentLen;
    if (method != 0) fail(name + " is compressed");
    size_t data = (size_t)local + 30 + u16((size_t)local + 26) + u16((size_t)local + 28);
    if (z.compare(data, 6, "\x93NUMPY") != 0) fail(name + " is not a .npy");
    size_t hlen = z[data + 6] == 1 ? u16(data + 8) : u32(data + 8), hstart = data + (z[data + 6] == 1 ? 10 : 12);
    std::string h = z.substr(hstart, hlen);
    const bool fortran = h.find("'fortran_order': True") != std::string::npos;
    if (h.find("'descr': '<f4'") == std::string::npos || (!fortran && h.find("'fortran_order': False") == std::string::npos))
      fail(name + " is not little-endian float32: " + h);
    std::vector<int32_t> shape;
    { size_t a0 = h.find("'shape': ("), a1 = h.find(')', a0);
      std::stringstream ss(h.substr(a0 + 10, a1 - a0 - 10)); std::string d;
      while (std::getline(ss, d, ',')) { d.erase(0, d.find_first_not_of(' ')); if (!d.empty()) shape.push_back(std::stoi(d)); } }
    size_t n = 1; for (int32_t d : shape) n *= (size_t)d;
    if (hstart + hlen + 4 * n > z.size() || 4 * n + (hstart + hlen - data) != csize) fail(name + ": its size disagrees with its header");
    std::string key = name.size() > 4 && !name.compare(name.size() - 4, 4, ".npy") ? name.substr(0, name.size() - 4) : name;
    const std::string scope = "lm", dtype = "float32";
    int32_t rh[5] = {(int32_t)scope.size(), (int32_t)key.size(), (int32_t)dtype.size(), (int32_t)shape.size(), (int32_t)(4 * n)};
    fwrite(rh, 4, 5, out); fwrite(scope.data(), 1, scope.size(), out); fwrite(key.data(), 1, key.size(), out);
    fwrite(dtype.data(), 1, dtype.size(), out); fwrite(shape.data(), 4, shape.size(), out);
    if (!fortran) { fwrite(z.data() + hstart + hlen, 1, 4 * n, out); continue; }
    // (a Fortran-order array - numpy writes a transposed view so - written in C order, as a blob's record is)
    std::vector<float> f(n), c(n);
    memcpy(f.data(), z.data() + hstart + hlen, 4 * n);
    std::vector<size_t> idx(shape.size(), 0);
    for (size_t e = 0; e < n; ++e) {
      size_t src = 0, stride = 1;
      for (size_t d = 0; d < shape.size(); ++d) { src += idx[d] * stride; stride *= (size_t)shape[d]; }
      c[e] = f[src];
      for (size_t d = shape.size(); d-- > 0;) { if (++idx[d] < (size_t)shape[d]) break; idx[d] = 0; }
    }
    fwrite(c.data(), 4, n, out);
  }
  if (fclose(out)) fail("cannot write " + tmp);
  weightCacheComplete(tmp, {"000"});
  if (rename(tmp.c_str(), dir.c_str())) fail("cannot write " + dir);
  return {shard};
}
// a blob directory's companion *.lm.npz ("" for none)
inline std::string findNpz(const std::string& dir) {
  std::string found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 7 && !n.compare(n.size() - 7, 7, ".lm.npz")) found = dir + "/" + n; }
    closedir(d);
  }
  return found;
}
// the one *.bin.zst a directory holds ("" when it is a bundle: a manifest.json)
inline std::string findBlob(const std::string& dir) {
  struct stat st;
  if (!stat((dir + "/manifest.json").c_str(), &st)) return "";
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 8 && n.compare(n.size() - 8, 8, ".bin.zst") == 0) found.push_back(n); }
    closedir(d);
  }
  // 🔴 TWO BLOBS: TAKE THE ONE THE FETCHER LAST RECORDED (<dir>/.source names it), not a refusal. Two releases sharing one
  // cache can each fetch their own form - ESMFold2.1 is <name>.int8.bin.zst from colabfold-cpp a37e069 and
  // <name>.bin.zst before it - so the directory holds both and the older fetcher does not clear the newer's file.
  if (found.size() > 1) {
    std::ifstream src(dir + "/.source");
    std::string url((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    std::string named = url.substr(url.rfind('/') + 1);
    for (const std::string& n : found) if (n == named) { found = {n}; break; }
  }
  if (found.size() != 1) { fprintf(stderr, "%s holds %s and no manifest.json\n", dir.c_str(), found.empty() ? "no *.bin.zst" : "more than one *.bin.zst"); lfExit(1); }
  char* real = realpath((dir + "/" + found[0]).c_str(), nullptr);      // (absolute: its shards' paths are)
  std::string path = real ? real : dir + "/" + found[0];
  free(real);
  return path;
}
// every tensor of a decompressed blob as a record of its one shard: name, BRec, shape
inline std::vector<std::tuple<std::string, BRec, std::vector<double>>> blobRecords(const std::vector<std::string>& shards, bool forWalk) {
  struct Rec { std::string dtype; std::vector<double> shape; size_t offset, bytes; int file; };
  std::map<std::string, Rec> recs;
  int32_t convention = 0;
  for (size_t fi = 0; fi < shards.size(); ++fi) {
    FILE* f = fopen(shards[fi].c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", shards[fi].c_str()); lfExit(1); }
    size_t at = 0;
    for (;;) {
      int32_t h[5];
      if (fread(h, 4, 5, f) != 5) break;
      std::string scope(h[0], 0), name(h[1], 0), dtype(h[2], 0);
      std::vector<int32_t> shape(h[3]);
      if (fread(scope.data(), 1, h[0], f) != (size_t)h[0] || fread(name.data(), 1, h[1], f) != (size_t)h[1] ||
          fread(dtype.data(), 1, h[2], f) != (size_t)h[2] || fread(shape.data(), 4, h[3], f) != (size_t)h[3]) {
        fprintf(stderr, "%s: a truncated record\n", shards[fi].c_str()); lfExit(1);
      }
      at += 20 + h[0] + h[1] + h[2] + 4 * (size_t)h[3];
      recs[scope + "/" + name] = { dtype, std::vector<double>(shape.begin(), shape.end()), at, (size_t)(uint32_t)h[4], (int)fi };
      // (read by its dtype: af3-any-model writes one int32; anything else is refused rather than reinterpreted)
      if (scope == "__meta__" && name == "__convention__") {
        size_t count = 1; for (int32_t d : shape) count *= (size_t)d;
        if (dtype != "int32" || count != 1 || (uint32_t)h[4] != 4) {
          fprintf(stderr, "%s: __meta__/__convention__ is %s with %zu element(s) in %u bytes, not one int32\n",
                  shards[fi].c_str(), dtype.c_str(), count, (unsigned)(uint32_t)h[4]);
          lfExit(1);
        }
        if (fread(&convention, 4, 1, f) != 1) { fprintf(stderr, "%s: a truncated record\n", shards[fi].c_str()); lfExit(1); }
      }
      at += (size_t)(uint32_t)h[4];
      fseek(f, (long)at, SEEK_SET);
    }
    fclose(f);
  }
  std::vector<std::tuple<std::string, BRec, std::vector<double>>> out;
  // (named, with no data, for a weight walk: chai-1's reads this record's presence as convention 3 or later)
  if (forWalk && convention >= 3) out.emplace_back("__meta__/__convention__", BRec{}, std::vector<double>{1});
  for (auto& [name, r] : recs) {
    if (!name.compare(0, 9, "__meta__/")) continue;
    if (name.size() > 9 && !name.compare(name.size() - 9, 9, "__q_scale")) continue;
    BRec b{}; b.file = r.file; b.byteOffset = r.offset;
    size_t n = 1; for (double d : r.shape) n *= (size_t)d;
    b.elements = n;
    if (r.dtype == "float32") b.kind = 0;
    else if (r.dtype == "float16") b.kind = 1;
    else if (r.dtype == "uint16" || r.dtype == "bfloat16") b.kind = 7;
    else if (r.dtype == "int8") {
      auto sc = recs.find(name + "__q_scale");
      if (sc == recs.end() || sc->second.dtype != "float32" || r.shape.empty() || sc->second.file != r.file) {
        fprintf(stderr, "%s: int8 with no float32 __q_scale\n", name.c_str()); lfExit(1);
      }
      b.kind = 6; b.scaleOffset = sc->second.offset; b.block = (int)r.shape.back(); b.rows = n / b.block;
      const auto& ss = sc->second.shape;
      b.rowBlocks = ss.size() == 1 ? 1 : (int)ss[0];
      if (ss.back() != r.shape.back() || (ss.size() != 1 && ss.size() != 2)) {
        fprintf(stderr, "%s: a __q_scale of an unknown layout\n", name.c_str()); lfExit(1);
      }
    } else { fprintf(stderr, "%s: unsupported blob dtype %s\n", name.c_str(), r.dtype.c_str()); lfExit(1); }
    out.emplace_back(name, b, r.shape);
  }
  return out;
}
// a resident int8 tensor on the device: codes and either a float16 scale per `block` consecutive elements (a bundle's,
// kind 2) or - an af3-any-model blob's, kind 6 - float32 scales per channel of the last axis (`block` of them) and
// per block of rows (`rowBlocks` of the `rows`)
struct ResidentInt8 { const signed char* codes; const __half* scales; size_t elements; int block;
                      const float* scales32 = nullptr; size_t rows = 0; int rowBlocks = 0; };
// a resident record's scales, in bytes (its codes are one a element)
inline size_t residentScaleBytes(const BRec& b) {
  return b.kind == 6 ? 4 * (size_t)b.rowBlocks * b.block : 2 * ((b.elements + b.block - 1) / b.block);
}
struct Model {
  std::map<std::string, Entry> index;
  std::set<std::string> hostOnly;         // entries a file's device copy leaves out (read with f() alone)
  std::deque<Segment> segs;          // (a deque: an upload thread holds a reference while another file loads)
  void load(const std::string& dir) {
    std::ifstream idx(dir + "/model.idx");
    if (!idx) { fprintf(stderr, "no %s/model.idx\n", dir.c_str()); lfExit(1); }
    int seg = (int)segs.size();
    std::string line;
    while (std::getline(idx, line)) {
      std::istringstream in(line); char kind; std::string name; in >> kind >> name;
      Entry e{kind, 0, 0, 0, seg};
      if (kind == 'm') in >> e.value; else in >> e.offset >> e.length;
      if (index.count(name)) { fprintf(stderr, "%s is in two model directories\n", name.c_str()); lfExit(1); }
      index[name] = e;
    }
    // neither read nor mapped yet (a 1.4 GB read into a host vector was 1.7 s of every run)
    int fd = open((dir + "/model.bin").c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "no %s/model.bin\n", dir.c_str()); lfExit(1); }
    struct stat st; fstat(fd, &st);
    size_t bytes = (size_t)st.st_size;
    Segment sg{nullptr, bytes, nullptr};
    sg.fd = fd;
    std::vector<Entry*> ts;
    for (auto& [name, e] : index) if (e.seg == seg && e.kind != 'm') {
      if (hostOnly.count(name)) { e.devOffset = DROPPED; continue; }      // (read on the host alone: no device copy)
      ts.push_back(&e);
    }
    std::sort(ts.begin(), ts.end(), [](const Entry* a, const Entry* b) { return a->offset < b->offset; });
    size_t at = 0, end = 0;          // a tensor sharing (or overlapping) the last one's range keeps its place in it
    for (Entry* e : ts) {
      if (!sg.runs.empty() && e->offset < end) {
        const Run& r = sg.runs.back();
        e->devOffset = (r.dst + (e->offset * 4 - r.src)) / 4;
        if (e->offset + e->length > end) { fprintf(stderr, "%s/model.bin: overlapping tensors\n", dir.c_str()); lfExit(1); }
        continue;
      }
      at = (at + 3) / 4 * 4;
      e->devOffset = at;
      sg.runs.push_back({e->offset * 4, at * 4, e->length * 4});
      at += e->length; end = e->offset + e->length;
      if (end * 4 > bytes) { fprintf(stderr, "%s/model.bin is shorter than its index\n", dir.c_str()); lfExit(1); }
    }
    sg.deviceBytes = at * 4;
    segs.push_back(sg);
  }
  // a page bundle (its manifest.json and shards) under `prefix/`: every tensor as `prefix/<name>` with its
  // rank and dims (`#r`, `#k`), and the manifest's trunk/languageModel numbers as `meta/<key>` - the
  // entries ef2/export_weights.mjs wrote, from the same bytes
  // With `lines` (the port's WEIGHT WALK - cpp/featurise/af3_weights.h for the AF3 lineage, af2_weights.h for
  // AlphaFold 2 - handed the bundle's tensor names and shapes), the entries are the walk's instead: each `b` line a
  // slice of a bundle tensor under the port's own name, each `z` zeros, `p` derived (ones, a scale folded into a
  // projection, a strided view), `c` literal values, each `m` metadata as it is. (These lines were once files,
  // cuda/*/maps/*.map, written offline from a float32 export; the walk works them out from the bundle itself.)
  using WeightLines = std::function<std::vector<std::string>(const std::map<std::string, std::vector<long long>>& shapes)>;
  void loadBundle(const std::string& dir, const std::string& prefix, const WeightLines& lines = nullptr,
                  const std::string& delta = "", const std::string& residentPrefix = "") {
    const bool map = (bool)lines;
    if (!delta.empty() && !map) { fprintf(stderr, "a delta bundle is read through a weight walk\n"); lfExit(1); }
    std::string blob = findBlob(dir);       // (af3-any-model's: a directory holding one *.bin.zst)
    std::string text = "{\"tensors\": {}}";
    if (blob.empty()) {
      std::ifstream in(dir + "/manifest.json");
      text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    Json m = Json::parse(text);
    int seg = (int)segs.size();
    Segment sg{nullptr, 0, nullptr}; sg.bundle = true; sg.dir = dir;
    auto addMeta = [&](const std::string& name, double v) {
      auto it = index.find(name);
      if (it != index.end()) {
        if (it->second.kind != 'm' || it->second.value != v) { fprintf(stderr, "%s is in two bundles, differently\n", name.c_str()); lfExit(1); }
        return;
      }
      Entry e{'m', 0, 0, v, seg}; index[name] = e;
    };
    for (const char* block : {"trunk", "languageModel"})
      if (const Json* b = m.get(block)) for (auto& [k, v] : b->obj) if (v.t == Json::NUM) addMeta("meta/" + k, v.num);
    const Json* tensors = m.get("tensors");
    if (!tensors) { fprintf(stderr, "%s/manifest.json has no tensors\n", dir.c_str()); lfExit(1); }
    std::map<std::string, int> fileIndex;
    std::map<std::string, BRec> byName;      // (walk mode) every bundle tensor, by its bundle name
    std::map<std::string, std::vector<long long>> shapeOf;   // ...and its shape, for the walk
    std::map<std::string, BRec> deltaOf;     // (a delta) the record added to an addTo tensor's base
    size_t at = 0;
    // a manifest record as a BRec; `where` prefixes its file (a delta's shards live in another directory)
    auto record = [&](const std::string& name, const Json& r, const std::string& where, std::vector<double>* shapeOut) {
      BRec b{}; const Json* j;
      std::string file = where + r.get("file")->str;
      if (!fileIndex.count(file)) { fileIndex[file] = (int)sg.files.size(); sg.files.push_back(file); }
      b.file = fileIndex[file];
      b.byteOffset = (j = r.get("byteOffset")) ? (size_t)j->num : 0;
      std::string dtype = r.get("dtype")->str;
      size_t n = 1; std::vector<double> shape;
      for (auto& d : r.get("shape")->arr) { n *= (size_t)d.num; shape.push_back(d.num); }
      b.elements = n;
      if (dtype == "float32") b.kind = 0;
      else if (dtype == "float16") b.kind = 1;
      else if (dtype == "int8") b.kind = 2;
      else if (dtype.size() == 4 && dtype.compare(0, 3, "int") == 0 && dtype[3] >= '1' && dtype[3] <= '7') { b.kind = 3; b.bits = dtype[3] - '0'; }
      else { fprintf(stderr, "%s: unsupported dtype %s\n", name.c_str(), dtype.c_str()); lfExit(1); }
      if (b.kind >= 2) {
        b.block = (int)r.get("block")->num; b.scaleOffset = (size_t)r.get("scaleOffset")->num;
        if (b.kind == 3) {
          if (!(j = r.get("zeroOffset"))) { fprintf(stderr, "%s: %s with no zero offset\n", name.c_str(), dtype.c_str()); lfExit(1); }
          b.zeroOffset = (size_t)j->num;
          if ((b.block * b.bits) % 8) { fprintf(stderr, "%s: %s at group %d is not whole bytes\n", name.c_str(), dtype.c_str(), b.block); lfExit(1); }
        }
      }
      if ((b.kind == 0 && b.byteOffset % 4) || (b.kind == 1 && b.byteOffset % 2)) {
        fprintf(stderr, "%s: unaligned in its shard\n", name.c_str()); lfExit(1);
      }
      if (shapeOut) *shapeOut = shape;
      return b;
    };
    std::vector<std::tuple<std::string, BRec, std::vector<double>>> entries;
    if (!blob.empty()) {
      std::vector<std::string> shards = blobShards(blob);
      if (std::string npz = findNpz(dir); !npz.empty()) for (auto& f : npzShards(npz)) shards.push_back(f);
      for (auto& f : shards) { fileIndex[f] = (int)sg.files.size(); sg.files.push_back(f); }
      entries = blobRecords(shards, map);
    } else {
      for (auto& [name, r] : tensors->obj) { std::vector<double> shape; BRec b = record(name, r, "", &shape); entries.emplace_back(name, b, shape); }
    }
    for (auto& [name, b, shape] : entries) {
      size_t n = b.elements;
      if (map) { byName[name] = b; shapeOf[name] = std::vector<long long>(shape.begin(), shape.end()); continue; }
      std::string key = prefix + "/" + name;
      if (index.count(key)) { fprintf(stderr, "%s is in two model directories\n", key.c_str()); lfExit(1); }
      // (int8 under the prefix, a bundle's or a blob's; packed codes - ESM-C 600M's int3 - decode into the float32 copy
      // its tower reads)
      if (!residentPrefix.empty() && (b.kind == 2 || b.kind == 6) && !name.compare(0, residentPrefix.size(), residentPrefix)) {
        auto align = [](size_t v) { return (v + 255) / 256 * 256; };
        Segment::Res r{b, align(sg.residentBytes), 0};
        r.scales = align(r.codes + n); sg.residentBytes = r.scales + residentScaleBytes(b);
        Entry e{'q', 0, n, 0, seg}; e.rec = (int)sg.residentRecs.size();
        index[key] = e; sg.residentRecs.push_back(r);
        addMeta(key + "#r", (double)shape.size());
        for (size_t k = 0; k < shape.size(); ++k) addMeta(key + "#" + std::to_string(k), shape[k]);
        continue;
      }
      at = (at + 3) / 4 * 4;
      Entry e{'t', 0, n, 0, seg}; e.devOffset = at; e.rec = (int)sg.recs.size(); b.dst = at; at += n;
      index[key] = e;
      sg.recs.push_back(b);
      addMeta(key + "#r", (double)shape.size());
      for (size_t k = 0; k < shape.size(); ++k) addMeta(key + "#" + std::to_string(k), shape[k]);
    }
    // 🔴 A DELTA BUNDLE, READ AS THE PAGE READS ONE (shared/bundles/delta-tensor-store.js): AlphaFold 2's
    // models 2-5 are published as int3 differences on model 1, and its header says what each tensor is -
    // `addTo` (the base's value ROUNDED TO FLOAT16, because that is what the delta was taken against, plus
    // the delta's decode), `whole` (the delta's own), `absent` (gone: model_3/4/5 have no template
    // embedder); anything unnamed is the base's. The map names the base's tensors, as for model 1.
    std::string deltaModel;
    if (!delta.empty()) {
      std::ifstream din(delta + "/manifest.json");
      if (!din) { fprintf(stderr, "no %s/manifest.json\n", delta.c_str()); lfExit(1); }
      Json dm = Json::parse(std::string((std::istreambuf_iterator<char>(din)), std::istreambuf_iterator<char>()));
      const Json* header = dm.get("delta");
      const Json* dt = dm.get("tensors");
      if (!header || !dt) { fprintf(stderr, "%s carries no delta header - it is not a delta\n", delta.c_str()); lfExit(1); }
      if (const Json* mname = header->get("model")) deltaModel = mname->str;
      std::string where = (delta[0] == '/' ? delta : std::string(realpath(delta.c_str(), nullptr))) + "/";
      auto names = [&](const char* key) {
        std::vector<std::string> out;
        if (const Json* list = header->get(key)) for (auto& v : list->arr) out.push_back(v.str);
        return out;
      };
      for (auto& name : names("absent")) { byName.erase(name); shapeOf.erase(name); }
      for (auto& name : names("whole")) {
        const Json* r = dt->get(name);
        if (!r) { fprintf(stderr, "%s: the delta's header names %s whole and holds no such tensor\n", delta.c_str(), name.c_str()); lfExit(1); }
        byName[name] = record(name, *r, where, nullptr);
      }
      for (auto& name : names("addTo")) {
        const Json* r = dt->get(name);
        auto it = byName.find(name);
        if (!r || it == byName.end()) { fprintf(stderr, "%s: %s is addTo but missing from the delta or the base\n", delta.c_str(), name.c_str()); lfExit(1); }
        BRec d = record(name, *r, where, nullptr);
        if (d.elements != it->second.elements) { fprintf(stderr, "%s: %s is %zu in the delta, %zu in the base\n", delta.c_str(), name.c_str(), d.elements, it->second.elements); lfExit(1); }
        it->second.round16 = 1;
        d.accumulate = 1;
        deltaOf[name] = d;
      }
    }
    // an addTo tensor is two records into one place: the base rounded to f16 (`b`, already flagged), then
    // the delta added; the second goes after the first in `pool`, and decodes after it (its shard does)
    auto withDelta = [&](const std::string& source, BRec& b, std::vector<BRec>& pool) {
      auto it = deltaOf.find(source);
      if (it == deltaOf.end()) return;
      BRec d = it->second; d.first = b.first; d.elements = b.elements; d.dst = b.dst;
      b.addRec = (int)pool.size() + 1;     // (b is pushed first, then d)
      pool.push_back(b); pool.push_back(d);
    };
    if (map) {
      std::vector<std::string> walked;
      try { walked = lines(shapeOf); }
      catch (const std::exception& e) { fprintf(stderr, "%s: %s\n", dir.c_str(), e.what()); lfExit(1); }
      std::string joined;
      for (auto& l : walked) joined += l + "\n";
      std::istringstream mf(joined);
      const std::string mapName = "the weight walk";
      std::string line; std::map<std::string, int> srcIndex;
      bool mapDelta = false;
      while (std::getline(mf, line)) {
        std::istringstream in(line); char kind; std::string name; in >> kind >> name;
        if (kind == 'm') { double v; in >> v; addMeta(name, v); continue; }
        if (kind == 'D') {          // this map is for a delta model: the one named, on the bundle it was made from
          if (delta.empty() || name != deltaModel) {
            fprintf(stderr, "%s is for %s on a delta bundle; %s\n", mapName.c_str(), name.c_str(),
                    delta.empty() ? "no --delta was given" : ("the delta given is " + deltaModel).c_str());
            lfExit(1);
          }
          mapDelta = true; continue;
        }
        BRec b{};
        size_t n;
        std::string bSource;
        if (kind == 'b') {
          std::string source; size_t first; in >> source >> first >> n;
          auto it = byName.find(source);
          if (it == byName.end() || first + n > it->second.elements) {
            fprintf(stderr, "%s: %s does not hold [%zu, %zu) of %s (another export of the bundle?)\n", mapName.c_str(),
                    dir.c_str(), first, first + n, source.c_str());
            lfExit(1);
          }
          b = it->second; b.first = first; b.addRec = -1;
          bSource = source;
        } else if (kind == 'z') { in >> n; b.kind = 4; b.file = -1; }
        else if (kind == 'c') {
          in >> n; std::vector<float> v(n);
          for (size_t k = 0; k < n && in; ++k) in >> v[k];
          if (in.fail()) { fprintf(stderr, "%s: a malformed c line for %s\n", mapName.c_str(), name.c_str()); lfExit(1); }
          b.kind = 8; b.file = -1; b.byteOffset = sg.consts.size(); sg.consts.push_back(std::move(v));
        }
        else if (kind == 'p') {
          GPart g{}; char op; in >> n >> op >> g.rank;
          g.op = op; g.nsrc = op == 'o' ? 0 : op == 'x' ? 2 : 1;
          bool okLine = (op == 'v' || op == 'x' || op == 'i' || op == 'o') && g.rank >= 1 && g.rank <= 6;
          size_t count = 1;
          for (int k = 0; okLine && k < g.rank; ++k) { in >> g.dims[k]; count *= g.dims[k]; }
          long long lo = 0, hi = 0;
          if (okLine) in >> g.dst;
          for (int k = 0; okLine && k < g.rank; ++k) { in >> g.dstStride[k]; (g.dstStride[k] < 0 ? lo : hi) += g.dstStride[k] * (long long)(g.dims[k] - 1); }
          okLine = okLine && (long long)g.dst + lo >= 0 && (long long)g.dst + hi < (long long)n && count > 0;
          for (int q = 0; okLine && q < g.nsrc; ++q) {
            std::string source; in >> source >> g.srcOff[q];
            auto it = byName.find(source);
            long long slo = 0, shi = 0;
            for (int k = 0; k < g.rank; ++k) { in >> g.srcStride[q][k]; (g.srcStride[q][k] < 0 ? slo : shi) += g.srcStride[q][k] * (long long)(g.dims[k] - 1); }
            if (it == byName.end() || (long long)g.srcOff[q] + slo < 0 || (long long)g.srcOff[q] + shi >= (long long)it->second.elements) {
              fprintf(stderr, "%s: %s does not hold that view of %s (another export of the bundle?)\n", mapName.c_str(), dir.c_str(), source.c_str());
              lfExit(1);
            }
            if (!srcIndex.count(source)) {
              BRec r = it->second; sg.scratchElems = (sg.scratchElems + 3) / 4 * 4; r.dst = sg.scratchElems; sg.scratchElems += r.elements;
              srcIndex[source] = (int)sg.srcRecs.size();
              if (deltaOf.count(source)) withDelta(source, r, sg.srcRecs);
              else sg.srcRecs.push_back(r);
            }
            g.src[q] = srcIndex[source];
          }
          if (!okLine || in.fail()) { fprintf(stderr, "%s: a malformed p line for %s\n", mapName.c_str(), name.c_str()); lfExit(1); }
          auto it = index.find(name);
          if (it != index.end()) {
            if (it->second.seg != seg || it->second.rec < 0 || sg.recs[it->second.rec].kind != 5 || it->second.length != n) {
              fprintf(stderr, "%s: %s is a p tensor and something else\n", mapName.c_str(), name.c_str()); lfExit(1);
            }
            g.rec = it->second.rec; sg.parts.push_back(g); continue;
          }
          b.kind = 5; b.file = -1; g.rec = (int)sg.recs.size(); sg.parts.push_back(g);
        }
        else { fprintf(stderr, "%s: a line of kind %c\n", mapName.c_str(), kind); lfExit(1); }
        if (index.count(name)) { fprintf(stderr, "%s is in two model directories\n", name.c_str()); lfExit(1); }
        b.elements = n;
        at = (at + 3) / 4 * 4;
        Entry e{'t', 0, n, 0, seg}; e.devOffset = at; e.rec = (int)sg.recs.size(); b.dst = at; at += n;
        index[name] = e;
        if (!bSource.empty() && deltaOf.count(bSource)) withDelta(bSource, b, sg.recs);
        else sg.recs.push_back(b);
      }
      if (!delta.empty() && !mapDelta) { fprintf(stderr, "%s is not a map for a delta model (no D line)\n", mapName.c_str()); lfExit(1); }
    }
    sg.deviceBytes = at * 4;
    for (auto& f : sg.files) { struct stat st; if (stat(shardPath(sg, f).c_str(), &st)) { fprintf(stderr, "no %s\n", shardPath(sg, f).c_str()); lfExit(1); } sg.bytes += (size_t)st.st_size; }
    segs.push_back(sg);
  }
  // a shard's path: relative to the bundle's directory, or absolute (a delta's, in its own directory)
  static std::string shardPath(const Segment& s, const std::string& f) { return f[0] == '/' ? f : s.dir + "/" + f; }
  static std::vector<unsigned char> readFile(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
    struct stat sb; fstat(fd, &sb);
    std::vector<unsigned char> v((size_t)sb.st_size + 2, 0);     // (+2: a packed code's second byte past the last group)
    for (size_t got = 0; got < (size_t)sb.st_size;) {
      ssize_t r = read(fd, v.data() + got, (size_t)sb.st_size - got);
      if (r <= 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
      got += (size_t)r;
    }
    close(fd);
    return v;
  }
  // a bundle onto the device: each shard's bytes up as they are (read into pinned memory, two buffers so
  // one shard is read while the last is copied and decoded), decoded there into the float32 copy
  static bool bundleUp(Segment& s) {
    cudaStream_t st; if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    size_t most = 0;
    std::vector<size_t> sizes;
    for (auto& f : s.files) { struct stat sb; stat(shardPath(s, f).c_str(), &sb); sizes.push_back((size_t)sb.st_size + 2); most = std::max(most, sizes.back()); }
    // each shard read through a small ring of pinned pieces, kept for the process, into its device buffer:
    // pinning costs ~0.8 ms a MB here, so the two shard-sized pinned buffers this used were 0.4 s to allocate
    // and 0.16 to free for 256 MB shards - more than the whole read (AF3's cold start 1.7 -> 1.25 s, Chai-1's
    // 2.8 -> 1.8) - and 16 MB of pieces cost ~13 ms once
    constexpr size_t PIECE = (size_t)4 << 20; constexpr int NP = 4;
    static LF_TLS unsigned char* ring[NP]; static LF_TLS cudaEvent_t freed[NP];
    static LF_TLS std::mutex ringMu; std::lock_guard<std::mutex> ringHeld(ringMu);   // (uploadAsync: a thread a segment)
    if (!ring[0])
      for (int b = 0; b < NP; ++b)
        if (cudaHostAlloc(&ring[b], PIECE, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&freed[b], cudaEventDisableTiming) != cudaSuccess) return false;
    unsigned char* raw[2]; BDecode* dt[2]; cudaEvent_t done[2];
    constexpr size_t BDECODE_CHUNK = 65536;
    size_t maxRecs = 0, maxSrcRecs = 0;
    for (const BRec& b : s.recs) maxRecs += std::max<size_t>(1, (b.elements + BDECODE_CHUNK - 1) / BDECODE_CHUNK);
    for (const BRec& b : s.srcRecs) maxSrcRecs += std::max<size_t>(1, (b.elements + BDECODE_CHUNK - 1) / BDECODE_CHUNK);
    for (int k = 0; k < 2; ++k)
      if (devMalloc(&raw[k], most) != cudaSuccess ||
          devMalloc(&dt[k], std::max<size_t>(maxRecs, 1) * sizeof(BDecode)) != cudaSuccess || cudaEventCreateWithFlags(&done[k], cudaEventDisableTiming) != cudaSuccess)
        return false;
    size_t piece = 0;                                        // pieces issued, over every shard
    std::vector<std::vector<BDecode>> tables(2), scratchTables(2);
    if (s.residentBytes && !s.resident && devMalloc(&s.resident, s.residentBytes) != cudaSuccess) return false;
    float* scratch = nullptr;
    if (s.scratchElems && devMalloc(&scratch, s.scratchElems * 4) != cudaSuccess) return false;
    BDecode* sdt[2] = {nullptr, nullptr};
    for (int k = 0; k < 2 && !s.srcRecs.empty(); ++k) if (devMalloc(&sdt[k], std::max<size_t>(maxSrcRecs, 1) * sizeof(BDecode)) != cudaSuccess) return false;
    for (size_t fi = 0; fi < s.files.size(); ++fi) {
      int k = (int)(fi & 1);
      if (fi >= 2 && cudaEventSynchronize(done[k]) != cudaSuccess) return false;     // buffer k free again
      int fd = open(shardPath(s, s.files[fi]).c_str(), O_RDONLY);
      if (fd < 0) return false;
      size_t n = sizes[fi] - 2;
      for (size_t off = 0; off < n; off += PIECE, ++piece) {
        int b = (int)(piece % NP);
        if (piece >= NP && cudaEventSynchronize(freed[b]) != cudaSuccess) { close(fd); return false; }
        size_t len = std::min(PIECE, n - off), got = 0;
        while (got < len) { ssize_t r = read(fd, ring[b] + got, len - got); if (r <= 0) { close(fd); return false; } got += (size_t)r; }
        if (cudaMemcpyAsync(raw[k] + off, ring[b], len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(freed[b], st) != cudaSuccess) { close(fd); return false; }
      }
      close(fd);
      if (cudaMemsetAsync(raw[k] + n, 0, 2, st) != cudaSuccess) return false;   // (a packed code's second byte past the last group)
      for (const auto& r : s.residentRecs)    // the resident tensors' codes and scales, as they are
        if (r.b.file == (int)fi &&
            (cudaMemcpyAsync(s.resident + r.codes, raw[k] + r.b.byteOffset, r.b.elements, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
             cudaMemcpyAsync(s.resident + r.scales, raw[k] + r.b.scaleOffset, residentScaleBytes(r.b),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess)) return false;
      auto& table = tables[k]; table.clear();
      for (const BRec& b : s.recs)
        if (b.file == (int)fi || (b.kind == 4 && fi == 0))
          for (size_t off = 0; off < b.elements || (off == 0 && b.elements == 0); off += BDECODE_CHUNK) {
            size_t cnt = std::min<size_t>(BDECODE_CHUNK, b.elements - off);
            table.push_back({b.byteOffset, b.dst + off, cnt, b.scaleOffset, b.zeroOffset, b.first + off, b.rows, b.kind, b.bits, b.block,
                             b.round16 | (b.accumulate << 1), b.rowBlocks});
            if (b.elements == 0) break;
          }
      if (!table.empty()) {
        if (cudaMemcpyAsync(dt[k], table.data(), table.size() * sizeof(BDecode), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        for (size_t t0 = 0; t0 < table.size(); t0 += 65535)
          bundleDecodeK<<<dim3(16, (unsigned)std::min<size_t>(65535, table.size() - t0)), 256, 0, st>>>(raw[k], dt[k] + t0, s.device);
      }
      auto& stable = scratchTables[k]; stable.clear();     // (the sources of gathered tensors, whole, into scratch)
      for (const BRec& b : s.srcRecs)
        if (b.file == (int)fi)
          for (size_t off = 0; off < b.elements || (off == 0 && b.elements == 0); off += BDECODE_CHUNK) {
            size_t cnt = std::min<size_t>(BDECODE_CHUNK, b.elements - off);
            stable.push_back({b.byteOffset, b.dst + off, cnt, b.scaleOffset, b.zeroOffset, b.first + off, b.rows, b.kind,
                              b.bits, b.block, b.round16 | (b.accumulate << 1), b.rowBlocks});
            if (b.elements == 0) break;
          }
      if (!stable.empty()) {
        if (cudaMemcpyAsync(sdt[k], stable.data(), stable.size() * sizeof(BDecode), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        for (size_t t0 = 0; t0 < stable.size(); t0 += 65535)
          bundleDecodeK<<<dim3(16, (unsigned)std::min<size_t>(65535, stable.size() - t0)), 256, 0, st>>>(raw[k], sdt[k] + t0, scratch);
      }
      if (cudaEventRecord(done[k], st) != cudaSuccess) return false;
    }
    GPartD* pt = nullptr;
    if (!s.parts.empty()) {
      for (const BRec& b : s.recs) if (b.kind == 5 && cudaMemsetAsync(s.device + b.dst, 0, b.elements * 4, st) != cudaSuccess) return false;
      constexpr size_t GATHER_CHUNK = 4096;
      std::vector<GPartD> pd;
      for (const GPart& g : s.parts) {
        GPartD d{}; d.n = 1; d.rank = g.rank; d.op = g.op; d.dst = s.recs[g.rec].dst + g.dst;
        for (int k = 0; k < g.rank; ++k) { d.dims[k] = g.dims[k]; d.n *= g.dims[k]; d.ds[k] = g.dstStride[k]; }
        for (int q = 0; q < g.nsrc; ++q) {
          d.off[q] = s.srcRecs[g.src[q]].dst + g.srcOff[q];
          for (int k = 0; k < g.rank; ++k) d.ss[q][k] = g.srcStride[q][k];
        }
        for (unsigned long long off = 0; off < d.n; off += GATHER_CHUNK) {
          GPartD dc = d; dc.o0 = off; dc.n = std::min<unsigned long long>(GATHER_CHUNK, d.n - off);
          pd.push_back(dc);
        }
      }
      if (devMalloc(&pt, pd.size() * sizeof(GPartD)) != cudaSuccess ||
          cudaMemcpyAsync(pt, pd.data(), pd.size() * sizeof(GPartD), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
      for (size_t t0 = 0; t0 < pd.size(); t0 += 65535)
        bundleGatherK<<<dim3(1, (unsigned)std::min<size_t>(65535, pd.size() - t0)), 256, 0, st>>>(scratch, pt + t0, s.device);
    }
    for (const BRec& b : s.recs)            // a map's literal tensors, as they are
      if (b.kind == 8 && cudaMemcpyAsync(s.device + b.dst, s.consts[b.byteOffset].data(), b.elements * 4,
                                         cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    bool ok = cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    lfFree(pt); lfFree(scratch); lfFree(sdt[0]); lfFree(sdt[1]);
    for (int k = 0; k < 2; ++k) { lfFree(raw[k]); lfFree(dt[k]); cudaEventDestroy(done[k]); }
    cudaStreamDestroy(st);
    return ok;
  }
  // a bundle tensor the host reads (a few small ones: ESM-C's mix weights), decoded as the device does
  const float* hostTensor(const Segment& s, int rec) const {
    Segment& m = const_cast<Segment&>(s);
    auto it = m.hostCopies.find(rec);
    if (it != m.hostCopies.end()) return it->second.data();
    const BRec& b = s.recs[rec];
    if (b.kind == 5) {
      std::vector<float> out(b.elements, 0.f);
      std::map<int, std::vector<float>> src;
      for (const GPart& g : s.parts) {
        if (g.rec != rec) continue;
        for (int q = 0; q < g.nsrc; ++q) if (!src.count(g.src[q])) src[g.src[q]] = decodeComposite(s, s.srcRecs, g.src[q]);
        size_t total = 1; for (int k = 0; k < g.rank; ++k) total *= g.dims[k];
        for (size_t o = 0; o < total; ++o) {
          size_t r = o; long long d = (long long)g.dst, a = (long long)g.srcOff[0], c = (long long)g.srcOff[1];
          for (int k = g.rank - 1; k >= 0; --k) {
            long long i = (long long)(r % g.dims[k]); r /= g.dims[k];
            d += i * g.dstStride[k]; a += i * g.srcStride[0][k]; c += i * g.srcStride[1][k];
          }
          float v;
          if (g.op == 'o') v = 1.f;
          else if (g.op == 'x') v = src[g.src[0]][a] * src[g.src[1]][c];
          else if (g.op == 'i') { int iv = (int)src[g.src[0]][a]; memcpy(&v, &iv, 4); }
          else v = src[g.src[0]][a];
          out[d] = v;
        }
      }
      return (m.hostCopies[rec] = std::move(out)).data();
    }
    return (m.hostCopies[rec] = decodeComposite(s, s.recs, rec)).data();
  }
  // a record as the device decodes it: a delta's addTo is the base rounded to float16 plus the delta's
  static std::vector<float> decodeComposite(const Segment& s, const std::vector<BRec>& pool, int i) {
    const BRec& b = pool[i];
    std::vector<float> out = decodeHost(s, b);
    if (b.round16) for (float& v : out) v = __half2float(__float2half_rn(v));
    if (b.addRec >= 0) {
      std::vector<float> d = decodeHost(s, pool[b.addRec]);
      for (size_t k = 0; k < out.size(); ++k) out[k] = out[k] + d[k];
    }
    return out;
  }
  static std::vector<float> decodeHost(const Segment& s, const BRec& b) {
    std::vector<float> out(b.elements, 0.f);
    if (b.kind == 4) return out;
    if (b.kind == 8) return s.consts[b.byteOffset];
    if (b.kind == 0 || b.kind == 1) {
      size_t es = b.kind == 0 ? 4 : 2, nb = b.elements * es, off = b.byteOffset + b.first * es;
      std::string path = shardPath(s, s.files[b.file]);
      int fd = open(path.c_str(), O_RDONLY);
      if (fd < 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
      std::vector<unsigned char> raw(nb);
      for (size_t got = 0; got < nb;) {
        ssize_t r = pread(fd, raw.data() + got, nb - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
        got += (size_t)r;
      }
      close(fd);
      if (b.kind == 0) memcpy(out.data(), raw.data(), nb);
      else for (size_t o = 0; o < b.elements; ++o) out[o] = hostHalf(&raw[2 * o]);
      return out;
    }
    std::vector<unsigned char> raw = readFile(shardPath(s, s.files[b.file]));
    for (size_t o = 0; o < b.elements; ++o) {
      size_t i = b.first + o;
      if (b.kind == 0) memcpy(&out[o], &raw[b.byteOffset + 4 * i], 4);
      else if (b.kind == 1) out[o] = hostHalf(&raw[b.byteOffset + 2 * i]);
      else if (b.kind == 2) out[o] = (float)((double)(signed char)raw[b.byteOffset + i] * (double)hostHalf(&raw[b.scaleOffset + 2 * (i / b.block)]));
      else if (b.kind == 6) {
        size_t row = i / b.block, col = i % b.block, g = (b.rows + b.rowBlocks - 1) / b.rowBlocks;
        float sc; memcpy(&sc, &raw[b.scaleOffset + 4 * ((row / g) * b.block + col)], 4);
        volatile float p = (float)(signed char)raw[b.byteOffset + i] * sc;
        out[o] = p;
      } else if (b.kind == 7) {
        unsigned int h = (unsigned int)(raw[b.byteOffset + 2 * i] | (raw[b.byteOffset + 2 * i + 1] << 8)) << 16;
        memcpy(&out[o], &h, 4);
      } else {
        size_t g = i / b.block, groupBytes = (size_t)b.block * b.bits / 8, bit = g * groupBytes * 8 + (i % b.block) * b.bits, byte = bit >> 3;
        unsigned code = ((raw[b.byteOffset + byte] | (raw[b.byteOffset + byte + 1] << 8)) >> (bit & 7)) & ((1u << b.bits) - 1);
        volatile double p = (double)code * (double)hostHalf(&raw[b.scaleOffset + 2 * g]);
        out[o] = (float)(p + (double)hostHalf(&raw[b.zeroOffset + 2 * g]));
      }
    }
    return out;
  }
  // drop a directory's entries, its mapping and its device copy (one input of a batch, done);
  // returns the names it held so the caches keyed on them can be cleared too
  std::vector<std::string> unload(int seg) {
    std::vector<std::string> names;
    for (auto it = index.begin(); it != index.end();) {
      if (it->second.seg == seg) { names.push_back(it->first); it = index.erase(it); }
      else ++it;
    }
    Segment& s = segs[seg];
    if (s.device) { lfDeviceSynchronize(); lfFree(s.device); s.device = nullptr; }
    for (auto& [g, h] : s.halfMirrors) lfFree(h);
    s.halfMirrors.clear();
    if (s.data) { munmap((void*)s.data, std::max<size_t>(s.bytes, 1)); s.data = nullptr; }
    if (s.fd >= 0) { close(s.fd); s.fd = -1; }
    return names;
  }
  // the whole directory's device copy now (af3 --wait-input does this while the input is exported)
  void upload(int seg) {
    for (auto& [name, e] : index) if (e.seg == seg && e.kind == 't') { dev(name); return; }
  }
  // ...or in the background: the device copy is allocated at once and filled by a thread, so kernels
  // can be launched against it meanwhile - a warm-up, whose answers are garbage until waitUploads()
  // (and whose derived weights must then be forgotten: forgetDerivedWeights())
  std::map<int, std::thread> pending;
  void uploadAsync(int seg) {
    Segment& s = segs[seg];
    if (s.device || pending.count(seg)) return;
    if (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess) {
      fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
    }
    // ...and its resident codes HERE, on this thread, not in the upload's: a warm-up running meanwhile must neither see
    // them as parked (it would unpark them - a second allocation racing the upload's) nor measure free memory without
    // them (shortPair's room is measured once, and was 6.4 GB too high under ESM-C 6B's tower)
    if (s.residentBytes && !s.resident && devMalloc(&s.resident, s.residentBytes) != cudaSuccess) {
      fprintf(stderr, "cannot put a model.bin's resident weights (%zu bytes) on the device\n", s.residentBytes); lfExit(1);
    }
    // (on this thread's device: a new thread's current device is device 0, so on a rank of several GPUs the decode
    // kernels ran on GPU 0 against another GPU's buffers - an illegal access on 4 and 8 real A100s, hidden on 2, where
    // the IPC mapping had enabled peer access between 0 and 1)
    int device = 0; CK(cudaGetDevice(&device));
    pending[seg] = std::thread([&s, device] {
      CK(cudaSetDevice(device));
      if (!copyUp(s)) { fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1); }
    });
  }
  void waitUploads() { for (auto& [seg, th] : pending) th.join(); pending.clear(); }
  // the device copy rebuilt without the entries `drop` names - read from their f16 mirror from now on
  // (build it first); dev() of a dropped entry is an error. The caller forgets any pointer it cached.
  static constexpr size_t DROPPED = ~(size_t)0;
  size_t compact(int seg, const std::function<bool(const std::string&)>& drop) {
    Segment& s = segs[seg];
    if (!s.device) { fprintf(stderr, "compact: the file is not on the device\n"); lfExit(1); }
    std::vector<std::pair<Entry*, std::string>> keep;
    for (auto& [name, e] : index) if (e.seg == seg && e.kind == 't' && e.devOffset != DROPPED) keep.push_back({&e, name});
    std::sort(keep.begin(), keep.end(), [](auto& a, auto& b) { return a.first->devOffset < b.first->devOffset; });
    size_t at = 0; std::vector<std::array<size_t, 3>> moves; std::vector<Entry*> dropped;
    for (auto& [e, name] : keep) {
      if (drop(name)) { dropped.push_back(e); continue; }
      at = (at + 3) / 4 * 4;
      moves.push_back({e->devOffset, at, e->length}); e->devOffset = at; at += e->length;
    }
    float* fresh; CK(devMalloc(&fresh, std::max<size_t>(at, 1) * 4));
    for (auto& m : moves) CK(cudaMemcpyAsync(fresh + m[1], s.device + m[0], m[2] * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    CK(lfFree(s.device)); ++MEM_GEN;
    size_t freed = s.deviceBytes - at * 4;
    s.device = fresh; s.deviceBytes = at * 4;
    for (Entry* e : dropped) e->devOffset = DROPPED;
    return freed;
  }
  // a file's bytes onto the device: from the mapping through small pinned buffers, three threads
  // copying each 8 MB piece while the last one's DMA runs - 77 against 170 ms for the 1.47 GB of
  // weights from pageable memory (the pinning costs 19 of it, a larger piece costs more)
  static const float* mapped(Segment& s) {
    if (!s.data) {
      void* p = mmap(nullptr, std::max<size_t>(s.bytes, 1), PROT_READ, MAP_PRIVATE, s.fd, 0);
      if (p == MAP_FAILED) { fprintf(stderr, "cannot map a model.bin (%zu bytes)\n", s.bytes); lfExit(1); }
      s.data = (const float*)p;
    }
    return s.data;
  }
  static bool copyUp(Segment& s) {
    if (s.bundle) return bundleUp(s);
    if (s.bytes < ((size_t)64 << 20)) {
      mapped(s);
      for (const Run& r : s.runs)
        if (cudaMemcpy((char*)s.device + r.dst, (const char*)s.data + r.src, r.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
      return true;
    }
    const size_t CH = (size_t)8 << 20; const int NB = 3, THREADS = 3;
    char* stage[NB]; cudaEvent_t ev[NB]; cudaStream_t st;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    for (int b = 0; b < NB; ++b)
      if (cudaHostAlloc(&stage[b], CH, cudaHostAllocDefault) != cudaSuccess ||
          cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) return false;
    const char* src = (const char*)s.data; char* dst = (char*)s.device;     // (src: only if already mapped)
    size_t run = 0; bool readOk = true;
    for (size_t off = 0, i = 0; off < s.bytes; off += CH, ++i) {
      int b = (int)(i % NB);
      if (i >= (size_t)NB && cudaEventSynchronize(ev[b]) != cudaSuccess) return false;
      size_t n = std::min(CH, s.bytes - off), per = (n + THREADS - 1) / THREADS;
      std::vector<std::thread> pool;
      for (int t = 0; t < THREADS; ++t) {
        size_t lo = t * per; if (lo >= n) break;
        size_t len = std::min(per, n - lo);
        if (src) pool.emplace_back([=] { memcpy(stage[b] + lo, src + off + lo, len); });
        else pool.emplace_back([=, &readOk] {
          for (size_t got = 0; got < len;) {
            ssize_t r = pread(s.fd, stage[b] + lo + got, len - got, (off_t)(off + lo + got));
            if (r <= 0) { readOk = false; return; }
            got += (size_t)r;
          }
        });
      }
      for (auto& th : pool) th.join();
      if (!readOk) return false;
      // every run's part inside this piece, to where it lands
      while (run < s.runs.size() && s.runs[run].src + s.runs[run].bytes <= off) ++run;
      for (size_t k = run; k < s.runs.size() && s.runs[k].src < off + n; ++k) {
        const Run& r = s.runs[k];
        size_t lo = std::max(r.src, off), hi = std::min(r.src + r.bytes, off + n);
        if (cudaMemcpyAsync(dst + r.dst + (lo - r.src), stage[b] + (lo - off), hi - lo, cudaMemcpyHostToDevice, st) != cudaSuccess)
          return false;
      }
      if (cudaEventRecord(ev[b], st) != cudaSuccess) return false;
    }
    bool ok = cudaStreamSynchronize(st) == cudaSuccess;
    for (int b = 0; b < NB; ++b) { lfFreeHost(stage[b]); cudaEventDestroy(ev[b]); }
    cudaStreamDestroy(st);
    return ok;
  }
  // the device copy of an entry: one allocation and one copy per file
  const float* dev(const std::string& k) {
    const Entry& e = at(k);
    Segment& s = segs[e.seg];
    if (!s.device) {
      if (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess || !copyUp(s)) {
        fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
      }
    }
    if (e.devOffset == DROPPED) { fprintf(stderr, "%s: its f32 device copy was dropped (read its f16 mirror)\n", k.c_str()); lfExit(1); }
    if (e.kind == 'q') { fprintf(stderr, "%s is resident int8: read it with residentInt8\n", k.c_str()); lfExit(1); }
    return s.device + e.devOffset;
  }
  // The resident codes off the device and back: a fold short of room parks a tower it has finished with (ESM-C 6B's
  // 6.4 GB, idle once the language model has run), and the next fold reads it back from its shards - the bytes
  // bundleUp copied, a tensor at a time through one pinned buffer
  size_t parkResident() {
    size_t freed = 0;
    for (auto& s : segs) if (s.resident) { CK(lfFree(s.resident)); s.resident = nullptr; freed += s.residentBytes; ++MEM_GEN; }
    return freed;
  }
  bool residentParked() const { for (auto& s : segs) if (s.residentBytes && !s.resident) return true; return false; }
  void unparkResident() {
    for (auto& s : segs) {
      if (!s.residentBytes || s.resident) continue;
      CK(devMalloc(&s.resident, s.residentBytes));
      size_t most = 0;
      for (const auto& r : s.residentRecs) most = std::max(most, r.b.elements + residentScaleBytes(r.b));
      unsigned char* pin; CK(cudaHostAlloc(&pin, most, cudaHostAllocDefault));
      int file = -1, fd = -1;
      for (const auto& r : s.residentRecs) {
        if (r.b.file != file) { if (fd >= 0) close(fd); file = r.b.file; fd = open(shardPath(s, s.files[file]).c_str(), O_RDONLY); }
        size_t cbytes = r.b.elements, sbytes = residentScaleBytes(r.b);
        auto readAt = [&](unsigned char* to, size_t n, size_t at) {
          for (size_t got = 0; got < n;) {
            ssize_t k = pread(fd, to + got, n - got, (off_t)(at + got));
            if (k <= 0) { fprintf(stderr, "cannot read %s\n", s.files[file].c_str()); lfExit(1); }
            got += (size_t)k;
          }
        };
        readAt(pin, cbytes, r.b.byteOffset); readAt(pin + cbytes, sbytes, r.b.scaleOffset);
        CK(cudaMemcpy(s.resident + r.codes, pin, cbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s.resident + r.scales, pin + cbytes, sbytes, cudaMemcpyHostToDevice));
      }
      if (fd >= 0) close(fd);
      CK(lfFreeHost(pin));
    }
  }
  bool isResident(const std::string& k) const { auto it = index.find(k); return it != index.end() && it->second.kind == 'q'; }
  ResidentInt8 residentInt8(const std::string& k) {
    const Entry& e = at(k);
    if (e.kind != 'q') { fprintf(stderr, "%s is not resident int8\n", k.c_str()); lfExit(1); }
    Segment& s = segs[e.seg];
    if (!s.device && (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess || !copyUp(s))) {
      fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
    }
    const auto& r = s.residentRecs[e.rec];
    if (r.b.kind == 6)
      return { (const signed char*)(s.resident + r.codes), nullptr, r.b.elements, r.b.block,
               (const float*)(s.resident + r.scales), r.b.rows, r.b.rowBlocks };
    return { (const signed char*)(s.resident + r.codes), (const __half*)(s.resident + r.scales), r.b.elements, r.b.block };
  }
  bool has(const std::string& k) const { return index.count(k) > 0; }
  const Entry& at(const std::string& k) const {
    auto it = index.find(k);
    if (it == index.end()) { fprintf(stderr, "model has no %s\n", k.c_str()); lfExit(1); }
    return it->second;
  }
  double meta(const std::string& k) const { return at(k).value; }
  double meta(const std::string& k, double fallback) const { return has(k) ? at(k).value : fallback; }
  bool flag(const std::string& k) const { return has(k) && at(k).value != 0; }
  // (host reads may come from the fold's output thread too - af3.cu writes each sample's files beside the next
  // sample's confidence - so what they mutate, the host copies and a file's mapping, is guarded)
  mutable std::mutex hostMu;
  const float* f(const std::string& k) const {
    std::lock_guard<std::mutex> g(hostMu);
    const Entry& e = at(k);
    if (segs[e.seg].bundle) return hostTensor(segs[e.seg], e.rec);
    return mapped(const_cast<Segment&>(segs[e.seg])) + e.offset;
  }
  const int* i(const std::string& k) const { return (const int*)f(k); }
  size_t len(const std::string& k) const { return at(k).length; }
};
inline LF_TLS Model M;

// ---------------------------------------------------------------- device memory
inline void scratchReportOOM(const char* what, size_t bytes);
template <class T> T* dallocT(size_t n) {
  T* p;
  if (devMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) { scratchReportOOM("a direct allocation", n * sizeof(T)); lfExit(1); }
  return p;
}
inline float* dalloc(size_t n) { return dallocT<float>(n); }
template <class T> T* poolAllocT(size_t n) {
  ++MEM_GEN;
  T* p; size_t bytes = std::max<size_t>(n, 1) * sizeof(T);
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) { cudaGetLastError(); trimPool(); e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM); }
  if (e != cudaSuccess) { cudaGetLastError(); e = devMalloc(&p, bytes); }     // (a pool's refusal is not the card's: scratchNamed)
  if (e != cudaSuccess) { scratchReportOOM("a pool allocation", bytes); lfExit(1); }
  return p;
}
inline float* poolAlloc(size_t n) { return poolAllocT<float>(n); }
template <class T> T* upload(const T* h, size_t n) {
  T* p = dallocT<T>(n); CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
// Named scratch, kept for the process and grown when asked for more.
inline LF_TLS std::map<std::string, std::pair<void*, size_t>> SCRATCH;
// Every scratch buffer given back: between the trunk, the denoiser and the confidence head of a
// large input, so each phase has the whole card (every phase asks for its buffers again).
inline LF_TLS uint64_t SCRATCH_RELEASES = 0;   // bumped by every give-back: a buffer asked for again may come back at the SAME
                                        // address holding another stage's data, so "same pointer" is not "same contents"
inline void releaseScratch() {
  ++SCRATCH_RELEASES; ++MEM_GEN;
  CK(lfDeviceSynchronize());
  for (auto& [name, slot] : SCRATCH) { if (slot.first) scratchFree(slot.first); slot = {nullptr, 0}; }
  pages::keepCardFree();
}
// Each phase gets the card to itself: a stage's own scratch is given back when the stage is done, at every size. (It
// was only where the pair was over 128 MB - 512 tokens at 128 channels - so a 512-token fold held its trunk's scratch
// through the diffusion and peaked 2 GB above a 768-token one; given back always, warm folds at 68, 256 and 512 tokens
// are the same time within 0.3%: the scratch pool hands it out again.)
// The big-input paths are taken short of room. AF3 (SHORT_PAIR_TIMES, set by af3.cu): when SHORT_PAIR_TIMES times the f32 pair does not
// fit the room this process had at its first ask - free memory, held scratch counted, a 20th of the card spare,
// fixed then so a warm fold decides as a cold one does (and a second process holding memory moves it, which a card
// fraction did not). The ordinary paths peak at 16-18x the f32 pair, weights included (AF3 32.7 GB at 2000 tokens,
// a 2.05 GB pair; OpenDDE 16.5 GB at 765, 0.90 GB): 20 puts the line at ~1900 tokens for AF3 on 40 GB, ~1100 for
// OpenDDE. It was a 64th of the card, which sent AF3 down the big-input paths from 1118 tokens and OpenDDE from
// 646 with the card two-thirds empty - 55.2 against 31.8 s a fold at 2000 tokens, OpenDDE's trunk 17.8 against
// 12.8 s at 765. AF2 and ESMFold2 (0) keep the 64th until measured. Under it the trunk gives each stage's scratch
// back between stages, which costs the recycles their graph and a reallocation a pass.
inline LF_TLS double SHORT_PAIR_TIMES = 0;
// AF3 on its fast single-GPU path with a bf16 pair (pairStays16 with --fast's keep16, AlphaFold 3's own dialect, 128
// pair channels): SHORT_PAIR_FAST_TIMES, with SHORT_PAIR_COLD_KEEP held back on a process's first fold. The 18x was
// measured with the weights in the room (32.7 GB at 2,000 tokens) and an f32 pair; the room has since been measured
// after the weights load, and the bf16 pair and 16-bit stacks halved the working set - the ordinary trunk holds 5.9-6.1x
// the f32 pair at 1,400 tokens (16b and 8b), the diffusion its own levers' forms beside it. Under --memory on a GH200
// (ballast held, --samples=5, 2026-12-17) 18x sent 800 tokens at 8 GB, 1,000 at 10, 1,200 at 12 and 16 and 1,400 at 16
// down every short-of-room path with a third to two-thirds of the card empty, where the ordinary paths are 4-16%
// faster in 8b and 8-16% in 16b and left 1.0-3.8 GB free at the lowest (at 1,200 and 1,400 under 16 GB the fold the
// unbudgeted one, all 19 files). Those cells' warm folds measure 8.35-10.2 pairs of room: 8x. Closer to the line the
// ordinary paths gained 0-1.6% and left 21-794 MiB free (1,400 at 13 GB, 1,000 at 9, 2,048 at 23 - under 8 pairs warm).
// Every other fold - --exact, several GPUs, OpenBind0, RF3 and the other families - keeps 18x. AF3_SHORT_PAIR_TIMES=x
// overrides either (a test aid).
constexpr double SHORT_PAIR_FAST_TIMES = 8;
// ...and a process's first fold measures its room before the fold has built what it keeps: kernel modules loaded on
// first launch, graphs, the family's caches - on the same GH200 the second input's first ask found 0.80-1.12 GB less
// than the first's at every length from 600 to 2,048 tokens (flat in n), so the cold fold, judged on the larger room,
// took paths its own growth then crowded (800 at 7 GB stopped at the grid handoff, 1,000 at 9 left 21 MiB) where its
// warm folds were short of room. Held back on the first fold, a qualifying input usually makes the same choice as its
// warm folds (800 at 8 GB in 8b did not: its first fold grew 1.10 GB and cleared the line by 6 MB that its warm folds
// missed by 22). 0 for the 18x rule (af3.cu sets it per input). The budgets above were --memory caps on one GH200, the
// free memory nvidia-smi's lowest sample every 50 ms
inline LF_TLS size_t SHORT_PAIR_COLD_KEEP = 0;
// ...and a fold with more atoms a token than protein's ~7.8 more: its diffusion holds ~67 KB an atom past 8 a token that
// no lever gives back (unbudgeted ledgers, GH200, 16b, 5 samples: random RNA at ~21.3 atoms a token +0.53 GB at 600
// tokens, +1.26 at 1,400 - the atom-pair conditioning once a fold, the rest the atom state), taken as pairs' worth:
// RNA at 1,400 tokens +1.25x, protein exactly the multiple
inline double shortPairTimesFor(bool qualifies, size_t n = 0, size_t atoms = 0) {
  if (const char* e = getenv("AF3_SHORT_PAIR_TIMES")) if (atof(e) > 0) return atof(e);   // (0 or text: no override)
  if (!qualifies) return 18;
  const double pairBytes = (double)n * n * 128 * 4, extra = atoms > 8 * n ? (double)(atoms - 8 * n) * 67e3 : 0;
  return SHORT_PAIR_FAST_TIMES + (pairBytes > 0 ? extra / pairBytes : 0);
}
// AlphaFold 3's own dialect: none of its relatives' flags (OpenBind0 and RF3 share every other column: their
// per-atom confidence heads by rank, confidence.cuh)
inline bool af3OwnDialect() {
  for (const char* f : { "groupedOuterProduct", "msaDoubleAddPair", "pairMixer", "protenixScores", "if2ProfileMsa",
                         "structuralTokens", "perAtomHeadsByRank" })
    if (M.flag(std::string("trunk.dialect.") + f)) return false;
  return true;
}
// several GPUs: the room every rank decides by, the least of theirs taken at one point of the fold (af3.cu) - each
// measuring its own at its own first ask, 10,127 tokens on 8 x A100 had rank 0 at 26.1 GB and the rest at 29.3, and a
// rank that alone takes the short-of-room paths (the trunk not captured, its exchange buffers given back - collective)
// leaves the others waiting at a meeting it never comes to
inline LF_TLS size_t SHORT_PAIR_ROOM = 0;
// ...and what the fold will make of its weights once it runs (the caches modules build on first use - af3's trunk.cuh,
// familyCacheBytes): not yet held when the room is measured, so taken off it here and kept back by the fit check
inline LF_TLS size_t FOLD_CACHE_BYTES = 0;
// ...and on the short-of-room paths, room kept beside an optional whole form for what the block must still allocate:
// its blocked triangle's b, a bf16 pair (set with SCRATCH_DIRECT, af3.cu). Granted against the spare alone, chai-1 at
// 1,408 tokens under a T4's 15 GB took its pair transition whole (1.48 GB) and the triangle's b then found 1.33 GB free
// for its 1.02 with the transition's still held - it ran out at 87% of the fit check's line (2026-12-01)
inline LF_TLS size_t LEVER_FLOOR = 0;
// ...and the share of the pair a rank holds (af3.cu: the GPU count while the pair is sharded, 1 otherwise): a rank's
// working set is its share's, so asked of the whole pair a 2,964-token fold on 4 x 48 GB took every short-of-room path
// (the triangle in rounds, the stacks' buffers given back each pass, no graph): 43.0 against 40.5 s
inline LF_TLS int SHORT_PAIR_SHARE = 1;
inline size_t shortPairRoomHere() {
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  const size_t keep = spareKept(t, 20) + FOLD_CACHE_BYTES + SHORT_PAIR_COLD_KEEP;
  return f > keep ? f - keep : 0;
}
// (the memory levers' record: see lever, below)
struct LeverAsk {
  std::string phase;      // the phase that first asked
  // the fold's decision (lever): taken for up to `reserved` bytes, held under these scratch names
  bool decided = false, taken = false; size_t reserved = 0; std::vector<std::string> held;
};
inline LF_TLS std::map<std::string, LeverAsk> LEVERS;
inline LF_TLS const char* MEM_PHASE = "setup";
// the ordinary paths, or every short-of-room one (every site asks the one rule, so the sites that must agree do)
// (the room it measured, a fold's own: measured at the fold's first ask and forgotten at its start, never the process's -
// held for a process, a resident server's first job set the paths of every job after it: Mol-1's 9oeg after 9yrb
// measured 58.4 GB where 9oeg cold measures 73.3, took every short-of-room path, and folded pTM 0.5025 against 0.4711)
inline LF_TLS size_t SHORT_PAIR_OWN = 0;
inline bool shortPair(size_t pairs, int C) {
  { static const bool forced = getenv("AF3_TEST_SHORT_PAIR") && atoi(getenv("AF3_TEST_SHORT_PAIR")); if (forced) return true; }     // (a test aid: every short-of-room path at any size)
  if (SHORT_PAIR_TIMES > 0) {
    size_t& own = SHORT_PAIR_OWN;
    if (!SHORT_PAIR_ROOM && !own) {
      own = shortPairRoomHere();
      if (proc().mem) fprintf(stderr, "  memory room for the ordinary paths %.2f GB (a pair up to %.2f GB)\n",
                                           own / 1e9, own / 1e9 / SHORT_PAIR_TIMES);
    }
    const size_t room = SHORT_PAIR_ROOM ? SHORT_PAIR_ROOM : own;
    return (double)pairs / SHORT_PAIR_SHARE * C * 4 * SHORT_PAIR_TIMES > (double)room;
  }
  static const size_t card = [] { size_t f, t; deviceMemInfo(&f, &t); return t; }();   // (a --memory budget's card)
  return pairs * C * 4 > card / 64;
}
// ...raised for a stage on a larger pair than the trunk's (OpenDDE's structural tokens), and put back after it
struct FloorFor {
  size_t was;
  FloorFor(size_t pairs, int C) : was(LEVER_FLOOR) { if (shortPair(pairs, C)) LEVER_FLOOR = std::max(LEVER_FLOOR, pairs * (size_t)C * 2); }
  ~FloorFor() { LEVER_FLOOR = was; }
};
// the scratch buffers named, given back (the next use allocates afresh): a name ending in '.' is a
// prefix ("tmpl."), any other is exact ("tri.a", which must not take "tri.abf" with it)
// (a buffer aliased to a shared slot - SHARED_SLOT, below - is held as "slot.<k>", and naming it frees its slot; but a
// slot handed out inside a graph capture is freed only when the release names EVERY buffer it holds: the others may be
// in the graph a later pass replays - AF2's stacks from pass 1 on, an illegal address)
inline LF_TLS std::map<std::string, int> SHARED_SLOT;                 // a buffer's name -> its slot
inline LF_TLS std::set<int> SLOT_CAPTURED;                           // slots handed out while a stream captured
inline bool scratchNameMatches(const std::string& name, std::initializer_list<const char*> names) {
  for (const char* p : names) {
    size_t len = strlen(p);
    if (len && p[len - 1] == '.' ? !name.compare(0, len, p) : name == p) return true;
  }
  return false;
}
inline std::string heldAs(const std::string& name) {
  auto it = SHARED_SLOT.find(name);
  return it == SHARED_SLOT.end() ? name : "slot." + std::to_string(it->second);
}
inline void releaseScratch(std::initializer_list<const char*> names) {
  // (inside a capture nothing is given back: what it releases it could not make again - sizeScratchForCapture)
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  bool synced = false;
  std::set<std::string> slots, kept;
  for (auto& [name, k] : SHARED_SLOT) {
    if (scratchNameMatches(name, names)) slots.insert("slot." + std::to_string(k));
    else if (SLOT_CAPTURED.count(k)) kept.insert("slot." + std::to_string(k));
  }
  for (auto& k : kept) slots.erase(k);
  for (auto& [name, slot] : SCRATCH) {
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (!synced) { CK(lfDeviceSynchronize()); synced = true; ++SCRATCH_RELEASES; ++MEM_GEN; }
    scratchFree(slot.first); slot = {nullptr, 0};
  }
  if (synced) pages::keepCardFree();
}
// Stream-ordered release for single-stream scratch (on STREAM only): frees cudaMallocFromPoolAsync buffers via
// cudaFreeAsync(p, STREAM) without stalling the host on lfDeviceSynchronize(), while preserving exact pool reuse and
// addresses. Falls back to synchronous releaseScratch() if any matching buffer is in pages::BUFS (SCRATCH_DIRECT).
inline void releaseScratchStream(std::initializer_list<const char*> names) {
  static const bool on = !(getenv("AF3_SKIP_PREP_SYNC") && !atoi(getenv("AF3_SKIP_PREP_SYNC")));
  if (!on) { releaseScratch(names); return; }
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  std::set<std::string> slots, kept;
  for (auto& [name, k] : SHARED_SLOT) {
    if (scratchNameMatches(name, names)) slots.insert("slot." + std::to_string(k));
    else if (SLOT_CAPTURED.count(k)) kept.insert("slot." + std::to_string(k));
  }
  for (auto& k : kept) slots.erase(k);
  for (auto& [name, slot] : SCRATCH) {
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (pages::BUFS.count(slot.first)) { releaseScratch(names); return; }
  }
  bool any = false;
  for (auto& [name, slot] : SCRATCH) {
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (!any) { any = true; ++SCRATCH_RELEASES; ++MEM_GEN; }
    CK(cudaFreeAsync(slot.first, STREAM));
    slot = {nullptr, 0};
  }
}
// Whether `bytes` more would fit on the card now with an eighth of it to spare - for the memory levers that
// cost time (blocked contractions, recomputed biases), which only a short card should pay. Scratch held
// under any of `held` already counts toward it, since the whole form would reuse it.
inline LF_TLS std::map<std::pair<size_t, std::string>, bool> ROOM_ANSWERED;     // (a request -> the eager answer)
inline bool roomFor(size_t bytes, std::initializer_list<const char*> held = {}) {
  std::pair<size_t, std::string> asked{bytes, held.size() ? *held.begin() : ""};
  const void* seen[16]; int nSeen = 0;
  for (const char* p : held) {
    auto it = SCRATCH.find(heldAs(p));
    if (it == SCRATCH.end()) continue;
    const void* ptr = &it->second;
    bool dup = false;
    for (int i = 0; i < nSeen; ++i) if (seen[i] == ptr) { dup = true; break; }
    if (dup) continue;
    if (nSeen < 16) seen[nSeen++] = ptr;
    bytes -= std::min(bytes, it->second.second);
  }
  // 🔴 inside a capture: only what the eager pass already holds. The held scratch is subtracted above, so where the
  // eager pass (nothing held yet) answered "no room" and sized a chunk, the captured pass would see that chunk
  // subtracted, answer "room" and grow the buffer in the capture - rosettafold3 PPI folds beside other processes,
  // tr.wide exactly doubling ("scratch slot.0 grows inside a graph capture", 2026-10-31). A capture never sizes scratch
  // (scratchNamed), so a "no" here costs at most the chunked form, and a "yes" means every byte is already there
  // So a capture repeats the answer the same request got outside it (the eager pass it repeats), and a request never
  // made outside one is granted only from held scratch
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) {
    auto it = ROOM_ANSWERED.find(asked);
    return it != ROOM_ANSWERED.end() ? it->second : bytes == 0;
  }
  static LF_TLS size_t f = 0, t = 0;
  static LF_TLS uint64_t gen = 0;
  if (gen != MEM_GEN) { deviceMemInfo(&f, &t); gen = MEM_GEN; }
  const bool yes = f > bytes + spareKept(t, 8) + LEVER_FLOOR;
  if (proc().mem && !ROOM_ANSWERED.count(asked))
    fprintf(stderr, "  memory room %s %.3f GB: %s (%.2f GB free)\n", asked.second.c_str(), bytes / 1e9, yes ? "yes" : "no", f / 1e9);
  return ROOM_ANSWERED[asked] = yes;
}
// ---------------------------------------------------------------- the fold's memory levers
// Every memory-for-speed choice a fold makes, by name: a whole form or its chunks (lever: roomFor's answer), a block or
// chunk sized by what is free (leverRows), the pair parked in host memory. A lever taken records the phase that asked
// and what it reserved, which every later ask in that phase counts (othersReserved)
// the whole form (true) or its chunks: `bytes` more on the card, what `held` already holds counted
// 🔴 ONE DECISION A FOLD, AGAINST WHAT THE PHASE'S OTHER WHOLE FORMS WILL HOLD. A whole form taken is the phase's
// until it ends: the bytes it reserved count against every later ask in the phase while its buffers are given back
// between stages (the short-of-room paths do), and a form declined stays declined - asked each time of what was free
// at that moment, 3,072 tokens on a 40 GB A100 took the grid attention's (24 GB), the triangle's (12) and the
// transition's (8.5) each alone, and then re-made them every block at the card's limit: 168 s, where any one of them
// declined was 116-119 (and on a 96 GB GH200, all three whole: 76 s)
inline size_t othersReserved(const std::string& name) {
  size_t out = 0;
  for (auto& [k, l] : LEVERS) {
    if (k == name || !l.taken || l.held.empty() || l.phase != MEM_PHASE) continue;
    size_t live = 0;
    std::set<std::string> seen;
    for (auto& h : l.held) {
      auto it = SCRATCH.find(heldAs(h));
      if (it != SCRATCH.end() && seen.insert(it->first).second) live += it->second.second;
    }
    out += l.reserved > live ? l.reserved - live : 0;
  }
  return out;
}
inline bool lever(const char* name, size_t bytes, std::initializer_list<const char*> held = {}) {
  bool yes;
  LeverAsk& l = LEVERS[name];
  if (l.decided && (!l.taken || bytes <= l.reserved)) yes = l.taken;
  else yes = roomFor(bytes + othersReserved(name), held);
  if (proc().mem && !l.decided) fprintf(stderr, "  memory lever %s %.3f GB: %s\n", name, bytes / 1e9, yes ? "whole" : "chunks");
  if (!l.decided || yes) {
    l.decided = true; l.taken = yes;
    if (yes) { l.reserved = std::max(l.reserved, bytes); for (const char* h : held) l.held.push_back(h); }
  }
  if (l.phase.empty()) l.phase = MEM_PHASE;
  return yes;
}
// how many rows of `perRow` bytes (up to `most`) what is free allows, `keep` of the card left spare
inline size_t leverRows(const char* name, size_t perRow, size_t most, size_t keep) {
  size_t f, t; deviceMemInfo(&f, &t);
  const size_t taken = keep + othersReserved(name) + LEVER_FLOOR;     // (a chunk sized to the room leaves the block's b room: LEVER_FLOOR)
  const size_t spare = f > taken ? f - taken : 0;
  const size_t rows = std::min(spare / std::max<size_t>(perRow, 1), most);
  if (proc().mem) fprintf(stderr, "  memory rows %s: %zu of %zu\n", name, rows, most);
  return rows;
}
inline size_t cardBytes() { size_t f, t; deviceMemInfo(&f, &t); return t; }
// what holds the device when an allocation is refused: the largest scratch buffers, and the free memory
inline void scratchReportOOM(const char* what, size_t bytes) {
  cudaGetLastError();
  size_t held = 0; for (auto& [k, v] : SCRATCH) held += v.second;
  size_t freeB, totalB; deviceMemInfo(&freeB, &totalB);
  fprintf(stderr, "out of device memory: %s wants %.2f GB; scratch holds %.2f GB, %.2f of %.2f GB free\n",
          what, bytes / 1e9, held / 1e9, freeB / 1e9, totalB / 1e9);
  std::vector<std::pair<size_t, std::string>> big;
  for (auto& [k, v] : SCRATCH) big.push_back({v.second, k});
  std::sort(big.rbegin(), big.rend());
  for (size_t i = 0; i < big.size() && i < 12; ++i) fprintf(stderr, "  %8.2f GB  %s\n", big[i].first / 1e9, big[i].second.c_str());
}
// A pair-sized tensor PARKED in pinned host memory while nothing on the device reads it - the template
// stack's blocks and the diffusion sampler leave the trunk's pair alone - on a card short of room. One
// pinned buffer for the process, grown as needed; parking frees the device copy and unparking makes a new
// one (callers take the new pointer).
inline LF_TLS float* PARK_HOST = nullptr; inline LF_TLS size_t PARK_HAVE = 0;
// the trunk's pair kept in bf16 past the trunk (af3.cu, a card short of room): wherever it is - on the device or
// parked - its readers take bf16 rows, so the f32 pair (51 GB at 10,000 tokens) never exists
inline LF_TLS bool TRUNK_PAIR16 = false;
// ...and the pair handed to the diffusion's preparation (prepareDiffusion's pair16): the trunk's under TRUNK_PAIR16, or
// OpenDDE's structural pair, held in bf16 on the fast path (structural.cuh) - read by the conditioning a chunk at a time
inline LF_TLS bool DIFF_PAIR16 = false;
inline bool parkWorthIt(const char* name, size_t bytes) { return !lever(name, bytes); }   // (kept on the card: the lever's yes)
inline void parkToHost(float*& dev, size_t bytes) {
  if (PARK_HAVE < bytes) {
    if (PARK_HOST) CK(lfFreeHost(PARK_HOST));
    if (lfMallocHost(&PARK_HOST, bytes) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory to park the pair: this input needs more host RAM\n", bytes / 1e9);
      lfExit(1);
    }
    PARK_HAVE = bytes;
  }
  CK(cudaMemcpyAsync(PARK_HOST, dev, bytes, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  CK(lfFree(dev)); dev = nullptr; ++MEM_GEN;
}
inline void unparkFromHost(float*& dev, size_t bytes) {
  dev = dallocT<float>(bytes / 4);
  CK(cudaMemcpyAsync(dev, PARK_HOST, bytes, cudaMemcpyHostToDevice, STREAM));
}
#include <cuda_fp8.h>
// The device's compute capability (major * 10 + minor), which every host-side choice of kernel family reads
inline int ccOf() {
  static const int cc = [] {
    int d, ma, mi; CK(cudaGetDevice(&d));
    CK(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d)); CK(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d));
    return ma * 10 + mi;
  }();
  return cc;
}
inline int ccMajor() { return ccOf() / 10; }
static __global__ void fp8ProbeK() {}     // (its attributes name the architecture this card's code was compiled for)
// FP8 tensor instructions (Ada and Blackwell: compute capability 8.9 on, Hopper's 9.0 aside, below; an A100 has none). --no-fp8 keeps the 16-bit
// forms on such a card - FP8 is an approximation, and without it an L4's or an RTX's fold is an A100's. Every FP8 form
// in every port asks this (af2's emulated one asks proc().noFp8 too)
inline bool fp8Tensor() {
  static const bool on = [] {
    if (proc().noFp8 || __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1204) return false;     // (no FP8 mma before CUDA 12.4)
    // (not an older architecture's code run on this card - an A100's build on an L4 - where the FP8 kernels are empty)
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, fp8ProbeK));
    if (a.ptxVersion < 89) return false;
    // 🔴 NOT ON HOPPER (9.0): its FP8 throughput is wgmma's, and these forms are mma.sync (written for Ada and
    // Blackwell, 8.9 and 10/12). On a GH200 every port was slower with them (2026-12-01, a random 1,024-residue
    // chain, two rounds each, --no-fp8 the other arm): AF3-lineage OpenBind-0 5.95 -> 5.27 s a fold (flash8 1,024 ms
    // against flashGrid2R's 714, the e4m3 pair transition and triangle input 117 ms more, the e4m3 contraction's 43 ms
    // gain not enough), AF2 3.39 -> 2.77 s, ESMFold2's trunk 1.44 -> 1.41 s
    return ccOf() >= 89 && ccOf() != 90;
  }();
  return on;
}
// A Hopper card running code built for sm_90a. Any other build also starts on one, but its wgmma kernels are empty or trap.
// (The probe's launch bound tells the host which build it is, without a launch)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
static __global__ void __launch_bounds__(32) hopperProbeK() {}
#else
static __global__ void hopperProbeK() {}
#endif
inline bool hopperKernels() {
  if (ccOf() != 90) return false;
  cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, hopperProbeK));
  return a.maxThreadsPerBlock == 32;
}
// PROGRAMMATIC DEPENDENT LAUNCH (Hopper, opus-55-opt-h100): a kernel launched by pdlLaunch may start while the kernel before it
// on the stream drains; it must PDL_WAIT() before it touches any global memory an earlier kernel wrote or reads (and before any
// write an earlier kernel could still read). Its PDL_TRIGGER() lets the NEXT pdlLaunch'd kernel start - placed after the wait, so
// at most one kernel runs ahead. Both are no-ops in a kernel launched the ordinary way. AF3_PDL=0: every launch ordinary.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
static __global__ void __launch_bounds__(32) pdlProbeK() {}
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
static __global__ void pdlProbeK() {}
#endif
inline bool pdlOn() {
  static const bool on = [] {
    if (ccOf() < 90 || (getenv("AF3_PDL") && !atoi(getenv("AF3_PDL")))) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, pdlProbeK));
    return a.maxThreadsPerBlock == 32;   // (CODEX via PLUMB #8 8115491022: match device PTX >= 900 guard)
  }();
  return on;
}
// A kernel launched with the PDL attribute may start before the writes of the kernel in front of it are visible, also when that one
// never triggers (its trigger is implicit at block exit), and the TMA-fed kernels request their weights before PDL_WAIT(). So a weight
// packed just now on STREAM (a cache miss: once a process or a job) must not be read by an early start: every packer calls packMark(),
// and the next PDL launch on the stream goes out the ordinary way. A launch being captured keeps its attribute: captured packs run on
// a side stream that is waited for, and a graph starts after everything in front of it. (Gemini's audit; ChatGPT: the rule in the CUDA
// guide, and the first guard of this kind, #545a1.) AF3_PACK_PDL=1: as before
inline LF_TLS std::set<cudaStream_t> PACK_FRESH;      // (the streams a pack went out on: the single track switches STREAM)
inline void packMark() { PACK_FRESH.insert(STREAM); }
inline bool pdlNow() {
  if (!pdlOn()) return false;
  if (PACK_FRESH.empty() || !PACK_FRESH.erase(STREAM)) return true;
  static const bool old = getenv("AF3_PACK_PDL") && atoi(getenv("AF3_PACK_PDL"));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  return old || cap != cudaStreamCaptureStatusNone;
}
template <class... KA, class... A>
inline void pdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (!pdlNow()) { k<<<grid, block, smem, STREAM>>>(std::forward<A>(args)...); return; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = STREAM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}
inline int trunkPdlEnv() {
  static const int e = [] {
    const char* s = getenv("AF3_TRUNK_PDL");
    return s ? atoi(s) : -1;
  }();
  return e;
}
inline int trunkPdlMask() {
  if (!pdlOn()) return 0;
  const int e = trunkPdlEnv();
  return e >= 0 ? e : 62;
}
// Danial Gharaie #7966299915 / NEON #7965340403 + Alex Naka #7968741123/#7968914337 + KITE #7968939924:
// Per-launch trunk PDL bitmask (evaluated per call, never static-cached across jobs; AF3_TRUNK_PDL incl. 0 & AF3_PDL=0 always override):
//   - 8-bit trunk (mode8): mask 62 for n < 385; mask 6 (bits 3,4,5 off) for n >= 385.
//   - 16-bit trunk (!mode8): mask 54 (bit 3 off) for n < 769; mask 6 (bits 3,4,5 off) for n >= 769.
inline int trunkPdlMask(bool mode8, int n) {
  if (!pdlOn()) return 0;
  const int e = trunkPdlEnv();
  if (e >= 0) return e;
  return mode8 ? (n >= 385 ? 6 : 62) : (n >= 769 ? 6 : 54);
}
template <int BIT, class... KA, class... A>
inline void trunkPdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (trunkPdlMask() & (1 << BIT)) pdlLaunch(k, grid, block, smem, std::forward<A>(args)...);
  else k<<<grid, block, smem, STREAM>>>(std::forward<A>(args)...);
}
template <int BIT, class... KA, class... A>
inline void trunkPdlLaunchMask(int mask, void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (mask & (1 << BIT)) pdlLaunch(k, grid, block, smem, std::forward<A>(args)...);
  else k<<<grid, block, smem, STREAM>>>(std::forward<A>(args)...);
}
// A Hopper card's triangle multiplication alone on e4m3 operands: the a and b planes written e4m3 by the f16-MMA input kernel (half
// their bytes) and contracted by cuBLASLt's FP8 GEMM - the one FP8 form that gained on a GH200 (fp8Tensor's note: the contraction 43 ms
// of a 1,024-residue fold ahead, flash8 and the e4m3 input and transition kernels behind). --no-fp8 turns it off as it does the rest
// the Hopper pair kernels' floor in tokens (a pair of h90Min() x h90Min() rows): the EXACT ones - flash90, gin90, gout90, trans90,
// lnh90, gin256 and the 256-channel transition. It was 192, measured only from above: on a GH200 the trunk at 96 / 128 / 160
// tokens is 48.8 / 54.9 / 77.4 ms at 192 and 44.4 / 47.5 / 66.1 at 64, level at 64 itself. (tin90 / tout90 - the triangle's e4m3
// planes, h90TriMin() - were held at 192 because the gate's glycan case read pLDDT 44.1 for 45.9 with them. That case is seed
// noise: over six seeds 44.0-47.1 as shipped, 43.4-46.5 with them, 42.8-47.2 in the EXACT arm, means 45.4 / 45.1 / 45.1. So they
// are at 64 too, the trunk 38.7 / 41.1 / 59.8 ms.)
inline int h90TriMin() { static const int m = getenv("AF3_TRI_MIN") ? atoi(getenv("AF3_TRI_MIN")) : 64; return m; }
inline int h90Min() { static const int m = getenv("AF3_H90_MIN") ? atoi(getenv("AF3_H90_MIN")) : 64; return m; }
inline bool fp8TriHopper() {
  static const bool on = !proc().noFp8 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204 && hopperKernels();
  return on;
}
// bf16 MMAs: Ampere on, but not a T4's build run on a newer card, where they are compiled out
inline bool bf16Kernels() {
  static const bool on = [] { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, fp8ProbeK)); return a.ptxVersion >= 80; }();
  return on;
}
// The most each scratch buffer (a shared slot by its slot) has been asked for since the fold's trunk began - what a
// recycle pass captured after those passes must find already there (sizeScratchForCapture)
inline LF_TLS std::map<std::string, size_t> SCRATCH_ASKED;
inline LF_TLS bool SCRATCH_DIRECT = false;     // (AF3: a fold on its short-of-room paths - scratchNamed)
// (fatal false: a refusal returns null and leaves the slot empty, for a caller that can ask for less)
template <class T> T* scratchNamed(const std::string& name, size_t n, bool fatal = true) {
  { size_t& most = SCRATCH_ASKED[name]; most = std::max(most, std::max<size_t>(n, 1) * sizeof(T)); }
  auto& [p, have] = SCRATCH[name];
  if (have < n * sizeof(T)) {
    // (from the pool, stream-ordered - and freed only after the device is idle, as cudaFree was: the frame tap's
    // copies read scratch on a stream of their own. Never inside a capture, where a pool allocation would become
    // the graph's own; a recycle pass is captured once every buffer is sized)
    size_t bytes = std::max<size_t>(n, 1) * sizeof(T);
    cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
    if (p && capturing != cudaStreamCaptureStatusNone) {     // (the pass before the capture should have sized it)
      std::string wanted;     // (a shared slot: the buffers it stands for)
      for (auto& [buf, k] : SHARED_SLOT) if (name == "slot." + std::to_string(k)) wanted += (wanted.empty() ? " (" : " ") + buf;
      if (!wanted.empty()) wanted += ")";
      fprintf(stderr, "scratch %s%s grows inside a graph capture (%zu -> %zu bytes): the pass before it did not size it\n",
              name.c_str(), wanted.c_str(), have, bytes);
      fflush(stderr); _exit(1);
    }
    if (p) { CK(lfDeviceSynchronize()); scratchFree(p); p = nullptr; }
    // (on a card short of room a large buffer comes from the card itself, not the pool: given back it is the card's
    // again whole, where the pool's idle pages lay among live blocks in pieces - 1,536 tokens with 11.3 GiB of an A100
    // free ran out at 0.60 GB with 5.2 GB of the pool idle)
    const bool direct = SCRATCH_DIRECT && bytes >= ((size_t)64 << 20);
    cudaError_t e = capturing != cudaStreamCaptureStatusNone ? lfMalloc(&p, bytes)
                  : direct ? pages::take(&p, bytes) : cudaMallocFromPoolAsync(&p, bytes, scratchPool(), STREAM);
    if (e != cudaSuccess && capturing == cudaStreamCaptureStatusNone) {     // (fragmented idle pages: trimmed, asked again)
      cudaGetLastError(); trimPool(); pages::trim();
      e = direct ? pages::take(&p, bytes) : cudaMallocFromPoolAsync(&p, bytes, scratchPool(), STREAM);
    }
    // ...and from the card itself where the pool still refuses: a pool's refusal is not the card's. rosettafold3 at 3,060
    // tokens, the template stack's transition: the pool (21.8 GB reserved, 16.1 used, its idle pages among live blocks)
    // would not grow by 4.79 GB with 18.3 GB of the card free - a cudaMalloc of it, or a fresh pool's, succeeded. (A
    // scratch buffer is given back with cudaFreeAsync, which frees a cudaMalloc'd one as well, as the capture's above.)
    if (e != cudaSuccess && capturing == cudaStreamCaptureStatusNone) { cudaGetLastError(); e = devMalloc(&p, bytes); }
    if (e != cudaSuccess && !fatal) { cudaGetLastError(); have = 0; return nullptr; }
    if (e != cudaSuccess) {
      size_t held = 0; for (auto& [k, v] : SCRATCH) held += v.second;
      size_t freeB, totalB; deviceMemInfo(&freeB, &totalB);
      std::string wanted;     // (a shared slot: the buffers it stands for)
      for (auto& [buf, k] : SHARED_SLOT) if (name == "slot." + std::to_string(k)) wanted += (wanted.empty() ? " (" : " ") + buf;
      if (!wanted.empty()) wanted += ")";
      fprintf(stderr, "out of device memory: scratch %s%s wants %.2f GB; scratch holds %.2f GB, %.2f of %.2f GB free, %.2f of "
              "it the pool's idle pages (%s)\n", name.c_str(), wanted.c_str(), n * sizeof(T) / 1e9, held / 1e9, freeB / 1e9,
              totalB / 1e9, poolIdle() / 1e9, cudaGetErrorString(e));
      std::vector<std::pair<size_t, std::string>> big;
      for (auto& [k, v] : SCRATCH) big.push_back({v.second, k});
      std::sort(big.rbegin(), big.rend());
      for (size_t i = 0; i < big.size() && i < 12; ++i) {
        std::string who;     // (a shared slot: the buffers it stands for)
        for (auto& [buf, k] : SHARED_SLOT) if (big[i].second == "slot." + std::to_string(k)) who += (who.empty() ? "  (" : " ") + buf;
        fprintf(stderr, "  %8.2f GB  %s%s\n", big[i].first / 1e9, big[i].second.c_str(), who.empty() ? "" : (who + ")").c_str());
      }
      lfExit(1);
    }
    have = n * sizeof(T);
    ++MEM_GEN;
  }
  return (T*)p;
}
// SHARED SCRATCH (bindcraft2's "donation", native/common.cuh there): the trunk's modules run one after another, so the
// large buffers of one (the triangle multiplication's) are dead while another (the triangle attention's) runs - yet each
// held its own, 14.7 GB of scratch at 1,500 tokens where the largest module wants ~5. A large buffer of a FAMILY below
// is aliased, once and for the process, to a shared slot ("slot.<k>", ordinary named scratch) that no other buffer of
// its family holds: buffers of one family never meet, buffers of two may share bytes. Small buffers stay private (the
// ones written once and relied on).
// 🔴 A NEW LARGE BUFFER IN A FAMILY IS A CLAIM ABOUT ITS LIFETIME, AND THE PROOF IS A SCRIBBLE: fill every slot at each
// change of family (but those of a family nested with either side) and require a fold bit-identical to the unshared
// build - also with every buffer over 64 KB shared, which stands in for a long fold. The instrument is a COMPILE-TIME
// switch of a test build, never of the shipped one (no environment variable, no flag): build.sh --define=
// LF_SCRATCH_PROOF=<mode>, and dev/scratch_proof.py builds the three and compares their folds, cold and served -
//   LF_SCRATCH_PROOF=0   the unshared control: no buffer takes a slot, whatever the port's families
//   LF_SCRATCH_PROOF=1   the scribble: every slot filled with LF_SCRIBBLE_PATTERN (0x5A) at each change of family
//   LF_SCRATCH_PROOF=2   the scribble with every buffer of a family over 64 KB shared (SHARED_MIN), a long fold's
//                        sharing on a short one
// (and -DLF_SCRIBBLE_LOG prints each buffer as it takes a slot, =2 each change of family too; -DLF_SCRATCH_PROOF_FAMILIES='"tri.,ftr."' shares only those
// families, scribbled at every other family's turn - the bisection that names a family whose claim fails). The bisection of the family list that found every rule below
// and in each port's main was 872a136's common.cuh; this is its instrument, its env knobs made defines.
// The families are each PORT's (its main sets them, none by default): AF2 and ESMFold2 compile this file and use the
// same prefixes with other lifetimes, so a port shares only what its own scribbled folds have proved.
inline LF_TLS std::vector<std::string> SHARED_FAMILIES;
// ...and (outer, inner): a family whose buffers stay live AROUND another's turns never shares a slot with it - AF3's
// template stack holds tmpl.* while its blocks run the triangle, attention and transition modules (a fold that moved)
inline LF_TLS std::vector<std::pair<std::string, std::string>> SHARED_NESTED;
inline bool nested(const std::string& a, const std::string& b) {
  for (auto& [o, i] : SHARED_NESTED) if ((a == o && b == i) || (a == i && b == o)) return true;
  return false;
}
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF == 2
inline const size_t SHARED_MIN = (size_t)64 << 10;   // (the stress build: a long fold's sharing on a short one)
#else
inline const size_t SHARED_MIN = (size_t)32 << 20;
#endif
inline LF_TLS std::vector<std::vector<std::string>> SLOT_FAMILIES;   // the families holding each slot
inline LF_TLS std::vector<size_t> SLOT_MOST;                         // the most each slot has been asked for
inline const char* sharedFamily(const std::string& name, size_t bytes) {
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF == 0
  (void)name; (void)bytes; return nullptr;            // (the unshared control build)
#endif
  for (const std::string& f : SHARED_FAMILIES)
    if (!name.compare(0, f.size(), f)) return SHARED_SLOT.count(name) || bytes >= SHARED_MIN ? f.c_str() : nullptr;
  return nullptr;
}
inline std::string sharedSlot(const std::string& name, const char* family, size_t bytes) {
  auto it = SHARED_SLOT.find(name);
  int k = -1;
  if (it != SHARED_SLOT.end()) k = it->second;
  else {
    if (SCRATCH.count(name)) releaseScratch({ name.c_str() });     // (private while it was small)
    // best fit: the smallest slot that holds it already, else the largest (grown the least), else a new one
    for (int j = 0; j < (int)SLOT_MOST.size(); ++j) {
      bool mine = false; for (auto& f : SLOT_FAMILIES[j]) if (f == family || nested(f, family)) mine = true;
      if (mine) continue;
      if (k < 0) { k = j; continue; }
      const bool fitsJ = SLOT_MOST[j] >= bytes, fitsK = SLOT_MOST[k] >= bytes;
      if (fitsJ != fitsK ? fitsJ : fitsJ ? SLOT_MOST[j] < SLOT_MOST[k] : SLOT_MOST[j] > SLOT_MOST[k]) k = j;
    }
    if (k < 0) { k = (int)SLOT_MOST.size(); SLOT_MOST.push_back(0); SLOT_FAMILIES.push_back({}); }
    SLOT_FAMILIES[k].push_back(family);
    SHARED_SLOT[name] = k;
#ifdef LF_SCRIBBLE_LOG
    fprintf(stderr, "slot.%d <- %s (%.1f MB)\n", k, name.c_str(), bytes / 1e6);   // (the proof build's: what took a slot)
#endif
  }
  SLOT_MOST[k] = std::max(SLOT_MOST[k], bytes);
  return "slot." + std::to_string(k);
}
// the pad of C planes [Lp][Lp] past their L x L corner, zeroed at every use: a pad "written once" is another family's
// data as soon as its bytes are shared (AF2's 700-residue multimer folded wrong on one), and two strided memsets cost
// nothing beside the products they pad
inline void zeroPlanePad(half* x, int L, int Lp, int C) {
  if (Lp == L) return;
  const size_t e = sizeof(half);
  CK(cudaMemset2DAsync(x + L, (size_t)Lp * e, 0, (size_t)(Lp - L) * e, (size_t)C * Lp, STREAM));                // columns
  CK(cudaMemset2DAsync(x + (size_t)L * Lp, (size_t)Lp * Lp * e, 0, (size_t)(Lp - L) * Lp * e, (size_t)C, STREAM)); // rows
}
// 🔴 Before a recycle pass is captured: every buffer the last eager recycle pass asked for, held at the most it asked of
// it (SCRATCH_ASKED, cleared before that pass) - a capture can neither grow nor make one. Where a stage gives its
// buffers back mid-pass (the grid attention's chunks, on a card with room for the ordinary paths but not their whole
// forms) a shared slot was freed and re-grown smaller by the next family to take it, so the pass ended holding
// p16.tmp's slot at tr.wide's 1.5 MB chunk and the capture's first ask for 33.5 MB killed a 256-token fold with
// 5.8-7.7 GiB of a 40 GB A100 free, where 5.1 GiB (every big-input path) and 8.9 (the whole forms) both folded; and
// a private one given back inside the capture could not be made again. False where the card cannot hold them all at
// once: the passes run eagerly, giving back as they go
inline bool sizeScratchForCapture() {
  for (auto& [name, most] : SCRATCH_ASKED) {
    auto it = SCRATCH.find(name);
    if (it != SCRATCH.end() && it->second.second >= most) continue;
    if (!scratchNamed<char>(name, most, false)) return false;
  }
  return true;
}
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
#ifndef LF_SCRIBBLE_PATTERN
#define LF_SCRIBBLE_PATTERN 0x5A
#endif
inline LF_TLS const char* SCRIBBLE_LAST = nullptr;   // the family that last took a slot (one for every T)
// the scribble: at each change of family every slot is filled, but those of a family nested with either side (nested
// families interleave - AF2's multimer template and template attention each survive the other's turns). In a graph
// capture the fill is captured too, so a replayed pass scribbles where the eager one did
inline void scribbleSlots(const char* family, const std::string& name) {
  if (family == SCRIBBLE_LAST) return;
#if defined(LF_SCRIBBLE_LOG) && LF_SCRIBBLE_LOG >= 2
  fprintf(stderr, "switch %s -> %s at %s\n", SCRIBBLE_LAST ? SCRIBBLE_LAST : "-", family, name.c_str());
#else
  (void)name;
#endif
  for (auto& [k, v] : SCRATCH) {
    if (k.compare(0, 5, "slot.") || !v.first) continue;
    bool open = false;
    for (auto& f : SLOT_FAMILIES[atoi(k.c_str() + 5)]) if (nested(f, family) || (SCRIBBLE_LAST && nested(f, SCRIBBLE_LAST))) open = true;
    if (!open) CK(cudaMemsetAsync(v.first, LF_SCRIBBLE_PATTERN, v.second, STREAM));
  }
  SCRIBBLE_LAST = family;
}
#endif
// (work on the second stream names its scratch apart: SCRATCH_NS is appended, so a buffer of the same name on the main
// stream - a pair transition's beside the single track's - is another buffer)
inline LF_TLS const char* SCRATCH_NS = nullptr;
// (and never in a shared slot: lanes that run AT THE SAME TIME - ESMFold2's samples, sampler.cuh - where another family's
// turn is not over when this one's begins)
inline LF_TLS bool SCRATCH_PRIVATE = false;
template <class T> T* scratch(const std::string& name, size_t n, bool fatal = true) {
  if (SCRATCH_NS && SCRATCH_PRIVATE) return scratchNamed<T>(name + SCRATCH_NS, n, fatal);
  if (SCRATCH_NS) { const char* ns = SCRATCH_NS; SCRATCH_NS = nullptr; T* p = scratch<T>(name + ns, n, fatal); SCRATCH_NS = ns; return p; }
  const char* family = sharedFamily(name, n * sizeof(T));
  if (!family) return scratchNamed<T>(name, n, fatal);
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
  scribbleSlots(family, name);
#endif
#ifdef LF_SCRATCH_PROOF_FAMILIES
  // (the bisection: only these families share - and are scribbled at every other family's turn; the rest stay private)
  static const std::string proving = std::string(",") + LF_SCRATCH_PROOF_FAMILIES + ",";
  if (proving.find("," + std::string(family) + ",") == std::string::npos) return scratchNamed<T>(name, n, fatal);
#endif
  const std::string slot = sharedSlot(name, family, n * sizeof(T));
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) SLOT_CAPTURED.insert(SHARED_SLOT[name]);
  return scratchNamed<T>(slot, n, fatal);
}

// The process's end once its outputs are written: flushed first. (std::exit, not _exit: _exit measured no
// faster - the time is the driver's release of the device, which --detach-output takes off a caller's
// clock - and it skipped the atexit reports.)
[[noreturn]] inline void finish(int rc) {
  fflush(stdout); fflush(stderr);
  std::exit(rc);
}
// --serve=DIR: the process stays up, its weights resident, folding each job dropped in DIR - a cold fold is
// mostly start-up (the CUDA context, the weight upload, the kernels' first launches) and this pays it once.
// A job is DIR/<id>.job, renamed into place: its first line the input's directory, then one flag a line;
// its output goes to <id>.log and its exit status to <id>.done (renamed into place). Jobs run in name
// order; one whose first line reads "quit" stops the server. `fold(input, flags)` returns the exit status.
inline void serveJobs(const std::string& dir, const char* name,
                      const std::function<int(const std::string&, const std::vector<std::string>&)>& fold) {
  printf("%s: serving %s\n", name, dir.c_str()); fflush(stdout);
  for (;;) {
    std::string id;
    if (DIR* d = opendir(dir.c_str())) {
      std::vector<std::string> jobs;
      while (dirent* e = readdir(d)) {
        std::string file = e->d_name;
        if (file.size() > 4 && file.substr(file.size() - 4) == ".job") jobs.push_back(file.substr(0, file.size() - 4));
      }
      closedir(d);
      if (!jobs.empty()) { std::sort(jobs.begin(), jobs.end()); id = jobs[0]; }
    }
    if (id.empty()) { usleep(2000); continue; }
    std::string base = dir + "/" + id;
    std::ifstream job(base + ".job");
    std::string input, line; std::getline(job, input);
    std::vector<std::string> flags; while (std::getline(job, line)) if (!line.empty()) flags.push_back(line);
    job.close(); unlink((base + ".job").c_str());
    if (input == "quit") { printf("%s: stopped\n", name); return; }
    fflush(stdout); fflush(stderr);
    int code;
    lfdone::path = base + ".done";    // (a fatal error writes it: lfExit)
    SHORT_PAIR_OWN = 0;                // (every port: a job's own room, never its predecessor's - shortPair)
    if (lfio::perThread) {             // (--multi: this thread's lines to its job's log; the others' stay theirs)
      lfio::log = fopen((base + ".log").c_str(), "w");
      code = fold(input, flags);
      fclose(lfio::log); lfio::log = nullptr;
      CK(cudaStreamSynchronize(STREAM));    // (its own stream: a device-wide sync would wait on the other threads' folds)
    } else {
      int saved = dup(1), savedErr = dup(2), log = open((base + ".log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      dup2(log, 1); dup2(log, 2); close(log);
      lfdone::log = base + ".log"; lfdone::console = savedErr;
      code = fold(input, flags);
      lfdone::console = -1;
      fflush(stdout); fflush(stderr); dup2(saved, 1); dup2(savedErr, 2); close(saved); close(savedErr);
      CK(lfDeviceSynchronize());
    }
    lfdone::path.clear();
    FILE* df = fopen((base + ".done.tmp").c_str(), "w"); fprintf(df, "%d\n", code); fclose(df);
    rename((base + ".done.tmp").c_str(), (base + ".done").c_str());
  }
}
// --mem: device memory in use at a phase boundary, and the largest scratch buffers
inline void memReport(const char* at) {
  if (!proc().mem) return;
  cudaStreamCaptureStatus capturing;                 // (a recycle pass being captured: no sync there)
  CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  CK(lfDeviceSynchronize()); size_t fr, tot; deviceMemInfo(&fr, &tot);     // (the pool's idle pages not "in use")
  size_t held = 0; std::vector<std::pair<size_t, std::string>> big;
  for (auto& [k, v] : SCRATCH) { held += v.second; if (v.second) big.push_back({v.second, k}); }
  std::sort(big.rbegin(), big.rend());
  printf("  memory %-22s %6.2f GB in use, scratch %.2f:", at, (tot - fr) / 1e9, held / 1e9);
  for (size_t i = 0; i < big.size() && i < 6; ++i) printf(" %s %.2f", big[i].second.c_str(), big[i].first / 1e9);
  printf("\n");
}
// Shared memory a block may take: the device's opt-in limit (227 KB on an A100, 64 KB on a T4).
// A fused path that would need more asks fitsSmem() and takes its unfused path; smemAttr() refuses, naming the kernel, rather than
// letting a launch fail with "invalid argument".
inline size_t smemLimit() {
  static LF_TLS size_t limit = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return (size_t)v;
  }();
  return limit;
}
inline bool fitsSmem(size_t bytes) { return bytes <= smemLimit(); }
template <class K> void smemAttrNamed(K kernel, size_t bytes, const char* name) {
  if (!fitsSmem(bytes)) {
    fprintf(stderr, "%s wants %zu bytes of shared memory a block; this device allows %zu (a fused path missing its fitsSmem check)\n",
            name, bytes, smemLimit());
    fflush(stderr); _exit(1);    // (_exit: a background upload thread may still be running)
  }
  // 🔴 RAISED, NEVER LOWERED: the attribute is the KERNEL's, process-wide, and two launchers may share one instantiation
  // with different shared memory, each setting it once behind its own static flag - af2's lnQkvg64 and af3's
  // gridInRaw<64> both launch gridInK<64, 256, 8, float, 64>. Set to the last asker's, a warm-up without a template (the
  // extra stack's lnQkvg64 first) then a fold with one (the template stack's grid attention lowering it) left every
  // lnQkvg64 launch failing with "invalid argument", unchecked: the extra stack's q/k/v/gate all zeros, the MSA drifting
  // until block 3 overflowed f16 - pTM 0.0000 and a cuBLAS error on 5CAJ with a searched alignment and template through
  // the worker (whose server always warms), since 2f2d1eb2. The lock: --multi's threads share the attribute too
  static std::mutex SMEM_ATTR_MU;
  std::lock_guard<std::mutex> hold(SMEM_ATTR_MU);
  cudaFuncAttributes now{};
  CK(cudaFuncGetAttributes(&now, (const void*)kernel));
  if ((size_t)now.maxDynamicSharedSizeBytes < bytes)
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}
#define smemAttr(kernel, bytes) smemAttrNamed(kernel, (size_t)(bytes), #kernel)
// 16-bit weights rounded to 10 - t mantissa bits (level 2, 16-bit runs only: the diffusion's at t = 5 (5 mantissa bits kept),
// the trunk's at t = 3 (7 bits, bf16's precision in f16's range)). A weight is the B operand of every tile GEMM that reads it, and the tensor
// cores' switching energy falls with the B operand's bit activity (toys: f16 B with 7 mantissa bits -4% time at the cap); the
// 16-bit diffusion is power-capped at every length, so that energy is time (GH200, 16-bit diffusion R1 S5 200: -1.85% at 600, -2.5%
// at 1,000; H100 SXM R10: -0.4..-1.8% at each of the seven benchmark lengths). Round to nearest even on the f16 bits; zeros, infinities and NaNs kept; a magnitude that would round past
// the largest finite half keeps its value. The rounded copies are separate cache entries (the callers key on t).
__device__ __forceinline__ half wRoundH(half h, int rnd) {
  // rnd = t | amax << 4 | (eref + 8) << 6: t base bits; amax > 0 (#431, ChatGPT): a weight of exponent e drops
  // t + clamp(eref - e, 0, amax) bits (small weights rounded coarser, in absolute terms no worse than the large ones)
  int t = rnd & 15;
  if (t <= 0) return h;
  const unsigned u = __half_as_ushort(h);
  if ((u & 0x7c00u) == 0x7c00u) return h;
  if (const int amax = (rnd >> 4) & 3) {
    const int e = (int)((u >> 10) & 31u) - 15, eref = ((rnd >> 6) & 15) - 8;
    t += min(max(eref - e, 0), amax);
  }
  const unsigned r = (u + ((1u << (t - 1)) - 1u) + ((u >> t) & 1u)) & ~((1u << t) - 1u) & 0xffffu;
  return ((r & 0x7c00u) == 0x7c00u || ((r & 0x7fffu) == 0 && (u & 0x7fffu) != 0)) ? h : __ushort_as_half((unsigned short)r);   // (no new zeros)
}
// t for the 16-bit tile GEMM weights at a call site (diffusion: 1 QKVG, 2 OUT, 4 DOWN, 8 UP; 16 = the trunk's 16-bit pair
// projection tiles, folds and the GT3 / tin packs, uniform t: GH200 R1 trunk -0.7% at 1,000, -0.9% at 1,400; R10 1,400 seeds
// 11-14: trunk -0.64%, all-atom pLDDT 85.88 -> 86.23, no loss in that check; AF3_WROUND16_SITES=15 for the diffusion sites alone): AF3_WROUND16 = t (0..6, default 5 since
// C169: 5 mantissa bits kept; 0 off everywhere; the diffusion sites), AF3_WROUND16_TRUNK = the trunk site's t (0..10, default 8 since #1192: 2 of fp16's 10 stored mantissa bits kept, products and sums stay fp16 / f32; 5 = the C168 form), AF3_WROUND16_SITES = mask (default 31); 0 unless
// level 2 in a 16-bit process
// KVRND16 + PTRIM16 (claude / Fable #439B / ChatGPT, level 2, 16-bit pair stack only):
// - KVRND16: compile-time 1-AND K4 truncation (& 0xfff0fff0u, drops 4 low fraction bits; shift 22 automatic at 1000..1408
//   with haccPlan, shift 4 below; only a common K offset cancels in softmax) and guarded packed RNE on f16x2 V (t=5) and Q
//   (t=6, four fraction bits, #739b) with ChatGPT's 3-op pair-wide finite/NaN guard (|x| < 64512 = 0x7be0) at toutGin90K /
//   goutgGin90K epilogues.
// - PTRIM16: guarded t=3 half-up on magnitude (4 kept bf16 fraction bits; keeps nonfinites nonfinite and preserves signed zero)
//   on bf16 triangle-mult a/b planes at tin90K P16 and toutgTin90K16_3WG (#734b; LN_c absorbs the common gain).
// - Both dispatched via template specializations (zero register/codegen overhead when off or below AF3_RND16_MIN, default 400).
inline int rnd16Min() { static const int v = getenv("AF3_RND16_MIN") ? atoi(getenv("AF3_RND16_MIN")) : 400; return v; }
inline bool kvRnd16On(int n) {
  static const bool on = !(getenv("AF3_KVRND16") && !atoi(getenv("AF3_KVRND16")));
  static const bool pvOff = (getenv("AF3_FL_PV_HACC") && !atoi(getenv("AF3_FL_PV_HACC")));
  return on && !pvOff && n >= rnd16Min() && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool pTrim16On(int n) {
  static const bool on = !(getenv("AF3_PTRIM16") && !atoi(getenv("AF3_PTRIM16")));
  return on && n >= rnd16Min() && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
// (#1171) 16a2 PTRIM16 1-op scaled truncation on BF16 triangle planes (tin90K / toutgTin90K16_3WG / toutgTin90K16_3WgPb8):
// AF3_PTRIM16_T in 3..6 (default 6 = 1 kept bf16 mantissa bit, & 0xffc0ffc0u, 1.1815x; 5 = 2 bits 1.0904x; 4 = 3 bits 1.045x; 3 = 4 bits 1.022x).
// 1-op AND cannot carry or turn NaN/Inf finite; LN_c absorbs any common residual gain.
// (#1181) uniform-step rounding of the same planes before the mask: AF3_PFX16_E = E in 0..8 turns the gate product
// p * sigmoid into fma(p, sigmoid, C) - C with C = 1.5 * 2^E (packed f16): the product lands on a 2^(E-10) grid in the binade of C,
// so |product| <= 2^(E-11) becomes an exact zero (ties to even) and the triangle contraction gets zero operands, as the 8-bit
// codes do after #1174. NaN / Inf pass; a product within C of 65504 would overflow in the add, so E stays <= 8 (C <= 384).
// Carried as (E + 1) << 3 in the upper bits of ptrimBits (no Params change); default E = 6, negative = off.
// (#1216) Per-pass trunk precision schedule (default 0:8 for 8a2 P [I8=4, KV8=3] & 16a2 G [PFX16=8, PT16=6]; AF3_TRUNK_COARSE_RANGE=0:0 off)
inline std::pair<int, int> trunkCoarseRange() {
  static const std::pair<int, int> r = []() -> std::pair<int, int> {
    const char* e = getenv("AF3_TRUNK_COARSE_RANGE");
    if (!e || !*e) return {0, 8};
    int lo = 0, hi = 0;
    if (sscanf(e, "%d:%d", &lo, &hi) == 2 && hi > lo) return {lo, hi};
    return {0, 0};
  }();
  return r;
}
inline int trunkCoarseEnv(const char* name, int fallback, int lo, int hi) {
  const char* e = getenv(name);
  return (e && *e) ? std::clamp(atoi(e), lo, hi) : fallback;
}
inline bool trunkCoarseLateEager() {
  static const bool on = getenv("AF3_TRUNK_COARSE_LATE_EAGER") && atoi(getenv("AF3_TRUNK_COARSE_LATE_EAGER")) != 0;
  return on;
}
inline bool trunkCoarseWeightsDiffer() {
  if (fp8TriHopper()) {
    const char* e = getenv("AF3_TRUNK_COARSE_W8");
    return e && *e;
  }
  const char* e = getenv("AF3_TRUNK_COARSE_WR16");
  return e && *e;
}
inline uint8_t pTrim16Bits(int n) {
  static const int t = getenv("AF3_PTRIM16_T") ? std::clamp(atoi(getenv("AF3_PTRIM16_T")), 3, 6) : 5;
  static const int e = getenv("AF3_PFX16_E") ? atoi(getenv("AF3_PFX16_E")) : 7;
  static const int tc = trunkCoarseEnv("AF3_TRUNK_COARSE_PT16", 6, 3, 6);
  static const int ec = trunkCoarseEnv("AF3_TRUNK_COARSE_PFX16", 8, -1, 8);
  const int ut = lfmath::TRUNK_COARSE ? tc : t;
  const int ue = lfmath::TRUNK_COARSE ? ec : e;
  const uint8_t fx = (ue >= 0 && ue <= 8) ? (uint8_t)((ue + 1) << 3) : (uint8_t)0u;
  return pTrim16On(n) ? (uint8_t)(ut | fx) : 0u;
}
// (#1181) packed f16x2 constant C = 1.5 * 2^E from the ptrimBits byte, 0 = off
__device__ __forceinline__ uint32_t pTrim16FxC(uint8_t bits) {
  const uint32_t c = (uint32_t)bits >> 3;
  return c ? ((((c + 14u) << 10) | 0x200u) * 0x10001u) : 0u;
}
// (#1174v2, ChatGPT 1-FMA exact-zero/symmetric-endpoint s8 bit-trimming for 8a2 tci8 contraction):
// T=2^t (t=2/3/4 -> 6/5/4-bit s8), A=256-2T, B=1536-A/2, OR disjoint (dS>>(4*m))&[0..T-1] into B,
// single fma.rn.f16x2(r, A, dc) + & ~((1<<t)-1). Active only where tci8::site is live (L >= 609).
// Default 2 / 2 since C342: with the 8-bit diffusion repaired (C339-C341), 88 complexes x 6 seeds, mean DockQ -.0021 [-.0153, +.0111]
// against stock and -.0009 [-.0047, +.0020] against no trim (AF3_I8_TRIM=0 AF3_TRUNK_COARSE_I8=0). The older 2 / 4 schedule was OFF from C338: AZ-AGY Stage 5B + Claude natural screen
// showed T=4/T=2 trimming drove ~74-78% pass-4 / ~36-43% pass-9 TriMult residual error and +0.0728 DockQ recovery on 4 affected interfaces.
inline int i8TrimMode() {
  if (!lfmath::allowApprox2()) return 0;
  static const int m = [] {
    const char* e = getenv("AF3_I8_TRIM");
    int v = (e && *e) ? atoi(e) : 2;
    return (v == 2 || v == 3 || v == 4) ? v : 0;
  }();
  static const int mc = [] {
    const char* e = getenv("AF3_TRUNK_COARSE_I8");
    int v = (e && *e) ? atoi(e) : 2;
    return (v == 2 || v == 3 || v == 4) ? v : 0;
  }();
  return lfmath::TRUNK_COARSE ? mc : m;
}
// LNTRIM16 (#1150: claude's pricing form, Fable's retest and switch; level 2, 16-bit pair stack only): the layer-norm rows and SwiGLU rows
// that the pair kernels hand to their f16 products as the A operand keep 10 - T mantissa bits. Products and sums are unchanged f16 x f16;
// fewer one-bits in the operand at the power cap. Form: TRUNCATION in magnitude (one AND a word: NaN stays NaN, Inf stays Inf, nothing
// can be rounded up into a nonfinite, zero stays zero) with its mean gain put back for free: the row's scale and offset (or SwiGLU's
// 0.5) are multiplied by LNS = 1 + d / 1.442695, d = (2^T - 1) / 2^11 the mean truncated fraction of a binade and 1.442695 = 1 / ln 2
// the mean mantissa of a log-uniform value (analytic, no data; simulated gain .9995 and error within 5 pct of round-to-nearest at T 5).
// Only forms whose scale folds are trimmed (folded LNs and SwiGLU; the gamma / beta forms, which no level-2 instance runs, are left).
// Dispatched via a template bool (no cost when off): LNTR in tin90K, toutgTin90K16_3WG, goutTrans3F16K (AF3_LNTRIM16=0 off).
// The LN rows of toutGin90K and goutgGin90K are NOT trimmed: measured slower there (GH200 #2, +.06..+.46 pct of the trunk).
// Compile-time T = AF3_LNTRIM16_T (default 5).
#ifndef AF3_LNTRIM16_T
#define AF3_LNTRIM16_T 5
#endif
inline bool lnTrim16On(int n) {
  static const bool on = !(getenv("AF3_LNTRIM16") && !atoi(getenv("AF3_LNTRIM16")));
  return on && AF3_LNTRIM16_T > 0 && n >= rnd16Min() && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
template <bool ON>
__device__ __forceinline__ uint32_t lnTr16(uint32_t w) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return w;
  else { constexpr uint32_t m = (0xffffu << AF3_LNTRIM16_T) & 0xffffu; return w & (m | (m << 16)); }
}
// (#1175, fable; arithmetic checked by ChatGPT) FXQ: the unit-variance LN rows of LNTRIM16 take a UNIFORM step instead of a mantissa
// mask. The row offset carries C = 1.5 * 2^E, the f32 -> f16 conversion rounds the shifted f32 value to nearest-even at C's binade
// (step 2^(E - 10) while v + C stays in that binade: |v| < 2^(E - 1); a layer-norm value is <= sqrt(127) with exact moments), and
// one packed f16 subtract takes C off exactly. Small values keep few bits and |v| < step / 2 is an exact zero: fewer one-bits than a
// mask at equal error (N(0,1): E 6 = 1.22 mantissa one-bits at rms .018, mask T5 = 2.33 at .007, T7 = 1.35 at .028). Unbiased, so
// no scale to fold; NaN / Inf pass through; nothing finite can become nonfinite (|v + C| << 65504). SwiGLU rows keep the mask
// (no fixed scale). AF3_LNTRIM16_FXE = E (compile time; 0 = the mask form on the LN rows too).
// (#1175 part 2) the same on the LN rows of toutGin90K / goutgGin90K, under their existing KVRND instances (AF3_KVRND16=0 turns it off
// with the Q / K / V rounding). Compile time; 0 = those rows untouched.
#ifndef AF3_LNTRIM16_KV
#define AF3_LNTRIM16_KV 1
#endif
#ifndef AF3_LNTRIM16_FXE
#define AF3_LNTRIM16_FXE 6
#endif
template <bool ON>
__device__ __forceinline__ float lnR(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0 || AF3_LNTRIM16_FXE > 0) return v;
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}
template <bool ON>
__device__ __forceinline__ float lnM(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return v;
  else if constexpr (AF3_LNTRIM16_FXE > 0) { return v + 1.5f * (float)(1u << AF3_LNTRIM16_FXE); }
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}
template <bool ON>
__device__ __forceinline__ uint32_t lnQ16(uint32_t w) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return w;
  else if constexpr (AF3_LNTRIM16_FXE > 0) {
    constexpr uint32_t c = (uint32_t)((AF3_LNTRIM16_FXE + 15) << 10) | 0x200u;   // 1.5 * 2^E as f16
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(w), "r"(c | (c << 16)));
#else
    const uint32_t cc = c | (c << 16);
    const __half2 d = __hsub2(*reinterpret_cast<const __half2*>(&w), *reinterpret_cast<const __half2*>(&cc));
    r = *reinterpret_cast<const uint32_t*>(&d);
#endif
    return r;
  } else { constexpr uint32_t m = (0xffffu << AF3_LNTRIM16_T) & 0xffffu; return w & (m | (m << 16)); }
}
template <bool ON>
__device__ __forceinline__ float lnS(float v) {
  if constexpr (!ON || AF3_LNTRIM16_T <= 0) return v;
  else { constexpr float LNS = 1.f + (float)((1u << AF3_LNTRIM16_T) - 1u) * (1.f / 2048.f) * (1.f / 1.442695f); return v * LNS; }
}
// (#1163) 8a2 QKV8 analytic scaled truncation on E4M3 Q/K/V at toutGin90K / goutgGin90K (1-op mask + hoisted prescale):
// mode 1: Q=E4M1 (1.14x & 0xfc), K=E4M2 (1.045x & 0xfe), V=E4M0 (1.33x & 0xf8);
// mode 2: Q=E4M1, K=E4M2, V=E4M1 (1.14x & 0xfc); mode 3: Q=E4M1, K=E4M1, V=E4M1;
// mode 4 (default: Q2K2V1, -.0001 in isolation at T=0 at natural 1,400; one K or one Q bit cures mode 1's -.0014): Q=E4M2, K=E4M2, V=E4M1; mode 5: Q=E4M2, K=E4M2, V=E4M0; mode 6: Q=E4M1, K=E4M3, V=E4M1; mode 0: off.
// Per-row raw nonfinite check on sa/va/invA routes NaN/Inf to pvOvf so truncation cannot hide invalid inputs.
inline uint8_t kvRnd8Mode(int n) {
  static const int mode = getenv("AF3_KVRND8") ? std::clamp(atoi(getenv("AF3_KVRND8")), 0, 6) : 4;
  static const int modeC = trunkCoarseEnv("AF3_TRUNK_COARSE_KV8", 3, 0, 6);
  static const int minL = getenv("AF3_KVRND8_MIN") ? atoi(getenv("AF3_KVRND8_MIN")) : 577;
  static const bool pvOff = (getenv("AF3_FL_PV_HACC") && !atoi(getenv("AF3_FL_PV_HACC")));
  const int um = lfmath::TRUNK_COARSE ? modeC : mode;
  return (um > 0 && !pvOff && n >= minL && fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? (uint8_t)um : 0u;
}
template <int T>
__device__ __forceinline__ uint32_t kvRndConst(uint32_t w) {
  if constexpr (T <= 0) return w;
  constexpr uint32_t h = (1u << (T - 1)) - 1u, m = (0xffffu << T) & 0xffffu;
  constexpr uint32_t a = h | (h << 16), mk = m | (m << 16);
  // (ChatGPT #1162 3,145,728-case host proof: 0x7be0 for T<=6, strict 0x7c00-(1<<(T-1)) for T>=7 prevents Inf/carry)
  constexpr unsigned short lim = (T <= 6) ? (unsigned short)0x7be0u : (unsigned short)(0x7c00u - (1u << (T - 1)));
  const uint32_t x = (w + a + ((w >> T) & 0x00010001u)) & mk;
  return __hblt2(__habs2(*reinterpret_cast<const __half2*>(&w)), __half2half2(__ushort_as_half(lim))) ? x : w;
}
// (#1131) the 16-bit diffusion products' other operand: low mantissa bits rounded away (half up in magnitude) where a kernel
// STORES it as f16 - fewer switching bits at the power cap, products and sums unchanged. site 1: AdaLN rows (X of QKVG / Up),
// 2: K, V (and Q where it is f16), 4: SwiGLU rows (X of Down), 8: the token attention's output (X of Out), 16: Q after its bias. AF3_DTRIM16 = T (0 off), AF3_DTRIM16_SITES a mask.
// Values are far below the f16 limit where these kernels accept them (their own overflow check reads the unrounded sums and adds the
// rounding: dgTrimCarry2). Legacy T=1..7 masks have no NaN/Inf exception, so never check the trimmed words; FXQ codes 8..15 propagate NaN/Inf.
// The noise is far above any rounding in the early steps and the damage of a coarse operand is made below ~8 A (#1114), so the full T
// holds while a step ends at AF3_DTRIM16_SIGMA (default 8.2 A) or above, and AF3_DTRIM16_LATE (default 3) after it.
inline bool dTrimFxqOn() { static const bool on = !(getenv("AF3_DTRIM16_FXQ") && !atoi(getenv("AF3_DTRIM16_FXQ"))); return on; }
inline int dTrimFxqEarly()  { static const int v = getenv("AF3_DTRIM16_FXE") ? std::clamp(atoi(getenv("AF3_DTRIM16_FXE")), 3, 10) : 7; return v; }
inline int dTrimFxqLate()   { static const int v = getenv("AF3_DTRIM16_FXE_LATE") ? std::clamp(atoi(getenv("AF3_DTRIM16_FXE_LATE")), 0, 10) : 0; return v; }
inline int dTrimFxqS1()     { static const int v = getenv("AF3_DTRIM16_FXE_S1") ? std::clamp(atoi(getenv("AF3_DTRIM16_FXE_S1")), 0, 10) : std::max(3, dTrimFxqEarly() - 3); return v; }
inline int dTrimFxqS1Late() { static const int v = getenv("AF3_DTRIM16_FXE_S1_LATE") ? std::clamp(atoi(getenv("AF3_DTRIM16_FXE_S1_LATE")), 0, 10) : 0; return v; }
inline int dTrimLateT() {
  static const int v = [] {
    const char* e = getenv("AF3_DTRIM16_LATE"); const int x = e ? atoi(e) : 3; return x >= 0 && x <= 7 ? x : 0;
  }();
  return v;
}
inline double dTrimSigma() { static const double v = getenv("AF3_DTRIM16_SIGMA") ? atof(getenv("AF3_DTRIM16_SIGMA")) : 8.2; return v; }
// (#1234) The finer rounding of the late steps is needed only where bonds and ligand poses are made, the first token blocks: 20 ligand
// complexes x 6 seeds, C-N spread +83 pct with no block fine, +19 with 0-3 or 0-5, +3.7 with 0-7, +.4 with 0-9 (ligand lDDT -.0008 +-
// .0004). Blocks from hi on keep the early codes. One step coarser there breaks complexes (FXE 9: -.057). AF3_DTRIM16_FINE_BLK=lo:hi,
// default 0:10; 0:24 = every block fine (C341).
inline bool dTrimLateNow() {
  static const std::pair<int, int> v = []() -> std::pair<int, int> {
    int a = 0, z = 0; const char* e = getenv("AF3_DTRIM16_FINE_BLK");
    return e && sscanf(e, "%d:%d", &a, &z) == 2 ? std::pair<int, int>{a, z} : std::pair<int, int>{0, 10};
  }();
  return lfmath::DTRIM_LATE && (lfmath::DT_BLK < 0 || (lfmath::DT_BLK >= v.first && lfmath::DT_BLK < v.second));
}
inline int dTrim16(int site) {
  static const int t = [] { const char* e = getenv("AF3_DTRIM16"); const int v = e ? atoi(e) : 7; return v >= 0 && v <= 7 ? v : 0; }();
  static const int sites = getenv("AF3_DTRIM16_SITES") ? atoi(getenv("AF3_DTRIM16_SITES")) : 31;
  if (!((sites & site) && !fp8TriHopper() && lfmath::allowApprox2()) || t == 0) return 0;
  if (dTrimFxqOn()) {
    const int e = (site == 1) ? (dTrimLateNow() ? dTrimFxqS1Late() : dTrimFxqS1())
                              : (dTrimLateNow() ? dTrimFxqLate()   : dTrimFxqEarly());
    if (e >= 3) return e + 5;
    return dTrimLateNow() ? std::min(t, dTrimLateT()) : t;
  }
  return dTrimLateNow() ? std::min(t, dTrimLateT()) : t;
}
// (#1179) 16a2 diffusion FXQ (codes 8..15 -> E = code - 5 in 3..10, C = 1.5*2^E; add+sub f16x2 propagates 0x7fff NaN & Inf,
// fixing #1131's 0x7fff -> -0, and snaps sparse small channels to exact 0.0; v256 shifts C by 1/256 for V cols 1536..2303)
// + legacy bit-mask rollback (codes 1..7, FXQ=0).
struct DTrim16 {
  uint32_t add, mask, c;
  __device__ __forceinline__ explicit DTrim16(uint32_t t, bool v256 = false) {
    if (t >= 8u) {
      const uint32_t e = t - 5u;
      const uint32_t ch = ((e + 15u) << 10) | 0x200u;
      c = (ch | (ch << 16)) - (v256 ? 0x20002000u : 0u);
      const uint32_t inc = v256 ? 0u : (((3u << (e - 1u)) + 16u) >> 5);
      add = inc * 0x00010001u;
      mask = 0xffffffffu;
    } else {
      c = 0u;
      add = t ? (0x00010001u << (t - 1u)) : 0u;
      mask = ((0xffffu << t) & 0xffffu) * 0x00010001u;
    }
  }
  __device__ __forceinline__ uint32_t operator()(uint32_t w) const {
    if (c) {
      uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      asm("add.rn.f16x2 %0, %1, %2;\n sub.rn.f16x2 %0, %0, %2;\n" : "=r"(r) : "r"(w), "r"(c));
#else
      const __half2 cc = *reinterpret_cast<const __half2*>(&c);
      const __half2 d = __hsub2(__hadd2(*reinterpret_cast<const __half2*>(&w), cc), cc);
      r = *reinterpret_cast<const uint32_t*>(&d);
#endif
      return r;
    }
    return (w + add) & mask;
  }
};
// (#1176-diff / #1184) Zero-instruction 8a2 diffusion E4M3 subnormal deadzone (host scales only, early/late DTRIM_LATE split; default 0/0 since C339: the early 8/8/6 cost mean DockQ, 88 complexes x 6 seeds: 0 against 8/8/6 +.0124 [+.0036, +.0223]; 0 = bit-exact off)
inline int diffX8ShEarly() { static const int v = getenv("AF3_DIFF_X8_SH") ? std::clamp(atoi(getenv("AF3_DIFF_X8_SH")), 0, 12) : 0; return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffX8ShLate()  { static const int v = getenv("AF3_DIFF_X8_SH_LATE") ? std::clamp(atoi(getenv("AF3_DIFF_X8_SH_LATE")), 0, 12) : (getenv("AF3_DIFF_X8_SH") ? -1 : 0); if (v < 0) return diffX8ShEarly(); return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffX8Sh()      { return lfmath::DTRIM_LATE ? diffX8ShLate() : diffX8ShEarly(); }
inline int diffH8ShEarly() { static const int v = getenv("AF3_DIFF_H8_SH") ? std::clamp(atoi(getenv("AF3_DIFF_H8_SH")), 0, 12) : 0; return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffH8ShLate()  { static const int v = getenv("AF3_DIFF_H8_SH_LATE") ? std::clamp(atoi(getenv("AF3_DIFF_H8_SH_LATE")), 0, 12) : (getenv("AF3_DIFF_H8_SH") ? -1 : 0); if (v < 0) return diffH8ShEarly(); return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffH8Sh()      { return lfmath::DTRIM_LATE ? diffH8ShLate() : diffH8ShEarly(); }
inline int diffO8ShEarly() { static const int v = getenv("AF3_DIFF_O8_SH") ? std::clamp(atoi(getenv("AF3_DIFF_O8_SH")), 0, 12) : 0; return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffO8ShLate()  { static const int v = getenv("AF3_DIFF_O8_SH_LATE") ? std::clamp(atoi(getenv("AF3_DIFF_O8_SH_LATE")), 0, 12) : (getenv("AF3_DIFF_O8_SH") ? -1 : 0); if (v < 0) return diffO8ShEarly(); return (fp8TriHopper() && lfmath::allowApprox2()) ? v : 0; }
inline int diffO8Sh()      { return lfmath::DTRIM_LATE ? diffO8ShLate() : diffO8ShEarly(); }
inline int wRoundEarlyT(int t) { static const int v = getenv("AF3_WROUND16_EARLY") ? std::clamp(atoi(getenv("AF3_WROUND16_EARLY")), 0, 8) : 8; return v ? v : t; }
// (the late packs made beside the early ones by the eager first step: a pack made inside the captured loop would be replayed with it)
inline int wRoundPrimeLate(int rnd) {
  static const int t = getenv("AF3_WROUND16") ? atoi(getenv("AF3_WROUND16")) : 5;
  const int e = wRoundEarlyT(0);
  return e && e != t && t > 0 && t <= 6 && (rnd & 15) == e && !lfmath::DTRIM_LATE && !capturingNow() ? (rnd & ~15) | t : 0;
}
// (#1152/#1152b: 8a2 E4M3 weight low-bit trimming under 700W cap; direct-midpoint RNE, all default 0 = bit-exact off)
__device__ __host__ __forceinline__ uint8_t e4m3TrimBits(float x, int trim) {
  const __nv_fp8_e4m3 e(x);
  const uint8_t u = *reinterpret_cast<const uint8_t*>(&e);
  if (trim <= 0) return u;
  const uint8_t sgn = u & 0x80u;
  const uint8_t mag = u & 0x7Fu;
  if (mag == 0x7Fu) return u;
  const uint8_t step = (uint8_t)(1u << trim);
  const uint8_t half = (uint8_t)(step >> 1);
  const uint8_t maxFin = (uint8_t)(0x7Eu & ~(step - 1u));
  const uint8_t rem = mag & (step - 1u);
  uint8_t q = mag & ~(step - 1u);
  bool up = rem > half;
  if (rem == half) {
    const float ax = fabsf(x), ae = fabsf((float)e);
    up = (ax > ae) ? true : (ax < ae) ? false : ((q & step) != 0);
  }
  if (up) q = (uint8_t)(q + step);
  if (q > maxFin) q = maxFin;
  return (uint8_t)(sgn | q);
}
// (#1153: covariance-aware weight codes for --approx=2, opt-in: AF3_COV=<sidecar file>. Rounding a weight row to few bits leaves an error e; what the product sees is
//  e^T M e with M the second moment of the operand rows. The sidecar holds M as D + L L^T (diagonal + rank 32) a site and block, measured on other proteins. A row
//  walks its channels in the order of falling moment with a running vector z: q_j = code(w_j - g_j . z), z += L_j (q_j - w_j), g_j = (I + sum over the
//  channels from j on of L_l L_l^T / D_l)^-1 L_j / D_j: each code makes up for what the codes before it did. The packers after it find weights that lie on
//  their grid and change nothing. No statistics for a site: its weights keep plain e4m3, untrimmed
//  (but the trunk's 128 x 128 output / gate weights, which take AF3_COV_TRUNK's trim plainly).
//  Records: "AF3COV01", uint32 count, then { char id[16]; uint32 K; float D[K]; float L[K][32] }. AF3_COV_DIFF / AF3_COV_TRUNK: mantissa bits dropped (diffusion 3 above 8.2 A and 2 below, trunk 1))
inline constexpr int COV_R = 32;
struct CovSite { int K = 0; std::vector<float> h; char* dev = nullptr; };      // (h: D, L as read; dev: int order[K], float L[K][32], float g[K][32] in that order)
inline std::map<std::string, CovSite>& covSites() {
  static std::map<std::string, CovSite> m = [] {
    std::map<std::string, CovSite> r; const char* f = getenv("AF3_COV"); if (!f || !*f) return r;
    FILE* h = fopen(f, "rb"); char mg[8]; unsigned n = 0;
    auto bad = [&] { fprintf(stderr, "AF3_COV: %s is no statistics file\n", f); exit(1); };
    if (!h || fread(mg, 1, 8, h) != 8 || memcmp(mg, "AF3COV01", 8) || fread(&n, 4, 1, h) != 1 || n > 4096) bad();
    for (unsigned i = 0; i < n; ++i) {
      char id[17] = {}; unsigned K = 0; if (fread(id, 1, 16, h) != 16 || fread(&K, 4, 1, h) != 1 || K == 0 || K > 4096) bad();
      CovSite& s = r[id]; s.K = (int)K; s.h.resize((size_t)K * (1 + COV_R)); if (fread(s.h.data(), 4, s.h.size(), h) != s.h.size()) bad();
    }
    fclose(h); fprintf(stderr, "covariance-aware weight codes: %u sites from %s\n", n, f); return r;
  }();
  return m;
}
inline bool covOn() { return !covSites().empty(); }
inline bool covActive() { return lfmath::allowApprox2() && fp8TriHopper() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && covOn(); }
inline bool covHas(const char* site, int b, int K) {
  if (b < 0 || !covActive()) return false;
  auto it = covSites().find(site + std::to_string(b)); return it != covSites().end() && it->second.K == K;
}
inline int covTrim(const char* site, int b, int K, int tr) { return !covOn() || covHas(site, b, K) ? tr : 0; }      // (the trim a pack may use)
__global__ void covRoundK(const half* __restrict__ w, half* __restrict__ out, size_t kS, size_t nS, int K, int N, const char* __restrict__ t, float scale, int trim) {   // (a thread a row)
  const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x); if (n >= N) return;
  const int* ord = reinterpret_cast<const int*>(t); const float* L = reinterpret_cast<const float*>(t + 4 * (size_t)K); const float* G = L + (size_t)K * COV_R;
  float z[COV_R]; for (int r = 0; r < COV_R; ++r) z[r] = 0.f;
  for (int j = 0; j < K; ++j, L += COV_R, G += COV_R) {
    const size_t at = (size_t)ord[j] * kS + (size_t)n * nS; const float v = __half2float(w[at]); float a = v;
    for (int r = 0; r < COV_R; ++r) a -= G[r] * z[r];
    const uint8_t u = e4m3TrimBits(a * scale, trim); __nv_fp8_e4m3 c; *reinterpret_cast<uint8_t*>(&c) = u; const float q = (float)c / scale, e = q - v;
    for (int r = 0; r < COV_R; ++r) z[r] += L[r] * e;
    out[at] = __float2half_rn(q);
  }
}
struct CovTmp { half* p = nullptr; cudaStream_t st = nullptr; ~CovTmp() { if (p) CK(cudaFreeAsync(p, st)); } };
// weight w(k, n) = w[k * kS + n * nS], K x N, dense: its coarse copy (freed with tmp: pack from it at once), or w itself
inline const half* covRound(CovTmp& tmp, const char* site, int b, const half* w, size_t kS, size_t nS, int K, int N, float scale, int trim, cudaStream_t st) {
  if (!covHas(site, b, K)) return w;
  CovSite& s = covSites()[site + std::to_string(b)];
  if (!s.dev) {
    constexpr int R = COV_R; const float *D = s.h.data(), *L = D + K; std::vector<double> P(R * R, 0.), v(R); std::vector<int> o(K); std::vector<float> d(K);
    for (int k = 0; k < K; ++k) { o[k] = k; d[k] = D[k]; for (int r = 0; r < R; ++r) d[k] += L[k * R + r] * L[k * R + r]; }
    std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return d[x] > d[y]; });
    for (int r = 0; r < R; ++r) P[r * R + r] = 1.;
    std::vector<char> h((size_t)K * (4 + 8 * R)); int* ho = (int*)h.data(); float *hL = (float*)(h.data() + 4 * (size_t)K), *hG = hL + (size_t)K * R;
    for (int j = K - 1; j >= 0; --j) {      // (P: the inverse over the channels from j on, by rank-one updates)
      const float* l = L + (size_t)o[j] * R; double den = D[o[j]];
      for (int r = 0; r < R; ++r) { v[r] = 0.; for (int c = 0; c < R; ++c) v[r] += P[r * R + c] * l[c]; }
      for (int r = 0; r < R; ++r) den += l[r] * v[r];
      // A finite positive pivot can still give a gain outside float range.
      // Reject the row as a whole, leaving P unchanged for smaller j.
      bool usable = den > 0. && std::isfinite(den);
      double gain[R];
      for (int r = 0; r < R && usable; ++r) {
        gain[r] = v[r] / den;
        usable = std::abs(gain[r]) <= std::numeric_limits<float>::max();
      }
      if (usable) {
        for (int r = 0; r < R; ++r) for (int c = 0; c < R; ++c) P[r * R + c] -= v[r] * v[c] / den;
      }
      ho[j] = o[j];
      for (int r = 0; r < R; ++r) {
        hL[(size_t)j * R + r] = l[r];
        hG[(size_t)j * R + r] = usable ? (float)gain[r] : 0.f;
      }
    }
    CK(cudaMalloc(&s.dev, h.size())); CK(cudaMemcpy(s.dev, h.data(), h.size(), cudaMemcpyHostToDevice));
  }
  tmp.st = st; CK(cudaMallocAsync(&tmp.p, (size_t)K * N * 2, st));
  covRoundK<<<(unsigned)((N + 127) / 128), 128, 0, st>>>(w, tmp.p, kS, nS, K, N, s.dev, scale, trim);
  return tmp.p;
}
inline LF_TLS int COV_BLOCK = -1;      // (the pairformer block whose pair weights are being packed)
inline int covLevel(const char* env, int on) { const char* e = getenv(env); return !covOn() ? 0 : std::clamp(e ? atoi(e) : on, 0, 3); }
inline int w8TrimE8(int siteBit) {
  static const int v = getenv("AF3_W8_TRIM_E8") ? std::clamp(atoi(getenv("AF3_W8_TRIM_E8")), 0, 3) : covLevel("AF3_COV_TRUNK", 1);
  static const int vc = trunkCoarseEnv("AF3_TRUNK_COARSE_W8", v, 0, 3);
  static const int m = getenv("AF3_W8_TRIM_E8_MASK") ? atoi(getenv("AF3_W8_TRIM_E8_MASK")) : 15;
  const int uv = lfmath::TRUNK_COARSE ? vc : v;
  return (lfmath::allowApprox2() && fp8TriHopper() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && (m & siteBit)) ? uv : 0;
}
inline int w8TrimDiffEarly() {
  static const int v = getenv("AF3_W8_TRIM_DIFF_EARLY") ? std::clamp(atoi(getenv("AF3_W8_TRIM_DIFF_EARLY")), 0, 3)
                     : getenv("AF3_W8_TRIM_DIFF")       ? std::clamp(atoi(getenv("AF3_W8_TRIM_DIFF")), 0, 3) : covLevel("AF3_COV_DIFF", 3);
  return (lfmath::allowApprox2() && fp8TriHopper() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? v : 0;
}
inline int w8TrimDiffLate() {
  static const int v = getenv("AF3_W8_TRIM_DIFF_LATE") ? std::clamp(atoi(getenv("AF3_W8_TRIM_DIFF_LATE")), 0, 3)
                     : getenv("AF3_W8_TRIM_DIFF")      ? std::clamp(atoi(getenv("AF3_W8_TRIM_DIFF")), 0, 3) : covLevel("AF3_COV_DIFF", 2);
  return (lfmath::allowApprox2() && fp8TriHopper() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? v : 0;
}
inline int w8TrimDiff() {
  return lfmath::DTRIM_LATE ? w8TrimDiffLate() : w8TrimDiffEarly();
}
inline int w8TrimDiffPrimeLate(int tr) {
  const int lt = w8TrimDiffLate();
  return (tr != lt && !lfmath::DTRIM_LATE && !capturingNow()) ? lt : -1;
}
inline int wRound16(int site) {
  static const int t = [] { const char* e = getenv("AF3_WROUND16"); const int v = e ? atoi(e) : 5; return v >= 0 && v <= 6 ? v : 0; }();
  static const int tTBase = [] { const char* e = getenv("AF3_WROUND16_TRUNK"); const int v = e ? atoi(e) : 8; return v >= 0 && v <= 10 ? v : 0; }();   // (#1192)
  static const int tTCoarse = trunkCoarseEnv("AF3_TRUNK_COARSE_WR16", tTBase, 0, 10);
  const int tT = lfmath::TRUNK_COARSE ? tTCoarse : tTBase;
  static const int mask = getenv("AF3_WROUND16_SITES") ? atoi(getenv("AF3_WROUND16_SITES")) : 31;   // (16: the trunk site, default on since C168)
  // #431 (ChatGPT): magnitude-dependent rounding, a weight of exponent e drops t + clamp(eref - e, 0, amax) bits; opt-in since
  // C169 (amax default 0 everywhere: uniform t = 5 measured faster on H100 SXM, -1.0..-1.1% diffusion at 1,000 / 1,400 against
  // t = 3 + amax 3's -0.6..-0.8%; GH200 1,000 R10 seeds 11-14: all-atom pLDDT within 0.012 of t = 3);
  // AF3_WROUND16_ADAPT / AF3_WROUND16_ADAPT_TRUNK = amax (0..3, 0 = uniform), AF3_WROUND16_EREF = eref (-1)
  static const int amaxD = getenv("AF3_WROUND16_ADAPT") ? std::min(std::max(atoi(getenv("AF3_WROUND16_ADAPT")), 0), 3) : 0;
  // (QKVG: the V quarter is stored at 1/256 for the token attention's half accumulators (pairtrack qkvgWeightV256), so a fixed
  // eref puts every V weight at the clamp, t + 3 bits (~1.3% weight RMS error, ChatGPT 09:17, a weight-only observation);
  // AF3_WROUND16_ADAPT_QKVG = amax for the QKVG site alone, default: AF3_WROUND16_ADAPT's)
  static const int amaxQ = getenv("AF3_WROUND16_ADAPT_QKVG") ? std::min(std::max(atoi(getenv("AF3_WROUND16_ADAPT_QKVG")), 0), 3) : amaxD;
  static const int amaxT = getenv("AF3_WROUND16_ADAPT_TRUNK") ? std::min(std::max(atoi(getenv("AF3_WROUND16_ADAPT_TRUNK")), 0), 3) : 0;
  static const int eref = getenv("AF3_WROUND16_EREF") ? std::min(std::max(atoi(getenv("AF3_WROUND16_EREF")), -8), 7) : -1;
  // (a PV_HACC_OFF / HOLD replay packs unrounded weights, as C165's diffusion wRnd: extra pack memory only on such a retry)
  // (#1138: the diffusion's weights by noise level, as dTrim16: AF3_WROUND16_EARLY = t while a step ends above AF3_DTRIM16_SIGMA; packs are keyed by t)
  const int ts = site == 16 ? tT : lfmath::DTRIM_LATE ? t : wRoundEarlyT(t);   // (AF3_WROUND16=0 is the global off switch, the trunk's t included)
  if (!t || !ts || !(mask & site) || !lfmath::allowApprox2() || fp8TriHopper() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return 0;
  const int amax = site == 16 ? std::min(amaxT, std::max(0, 10 - ts)) : site == 1 ? amaxQ : (site & 14) ? amaxD : 0;   // (other sites: uniform t; keep t + amax <= 10)
  return ts | amax << 4 | (eref + 8) << 6;
}
// a packed f16 weight buffer rounded in place on the packer's stream (packers whose final write is a layout kernel of their own)
__global__ void wRoundInPlaceK(half* __restrict__ p, size_t n, int rnd) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = wRoundH(p[i], rnd);
}
__global__ void toHalfK(const float* __restrict__ x, half* __restrict__ y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)y & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(y)[t] = u;
    }
    return;
  }
  if (t < n) y[t] = __float2half(x[t]);
}
inline unsigned blocks(size_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }

// Weights: device copies made on first use, f32 and (on request) f16.
// every weight derived from the device copies forgotten - f16 mirrors and copies, weights built on the
// device - after a warm-up that ran while a copy was still arriving (M.uploadAsync): they are rebuilt
// from the finished copy on their next use. A port's own caches of derived weights register here.
// (Not for af3 as it stands: TCACHE folds its conditioning weights once per process and keeps
// the names, and OpenDDE's structural.cuh registers VIEWS into a file's copy, which this would free.)
inline LF_TLS std::vector<std::function<void()>> FORGET_HOOKS;   // (each --multi thread's hooks clear its own caches)
// fable #1222: the confidence head's pair blocks on merged tokens: opt-in by AF3_CONF_TOMA=g within --approx=2 --toma (default 0 = off
// since 2026-12-29; g at all lengths). A second pair length inside one process forgets zero-once padding caches.
inline LF_TLS std::vector<std::function<void()>> GEOM_HOOKS;
inline LF_TLS int GEOM_N = 0;
inline void geomEnter(int n) { if (GEOM_N != n) { for (auto& f : GEOM_HOOKS) f(); GEOM_N = n; } }
inline int confTomaGroup() {
  if (!lfmath::allowToma()) return 0;
  // (fable 2026-12-29: OFF by default. The grouped blocks give every key the same weight, so in jobs that mix protein groups with
  // 1:1 nucleotides / ligand atoms the reported pLDDT is wrong (8wt6: protein chains 15-17 points low against the full head; protein-only
  // jobs +1..3), and in 8-bit it changed picks on small protein jobs. AF3_CONF_TOMA=2 / 3 still selects it under --toma for tests.)
  static const int v = getenv("AF3_CONF_TOMA") ? atoi(getenv("AF3_CONF_TOMA")) : 0;
  return v;
}
// (fable #1222, group by length: from 577 tokens the head runs on groups of three - the head's time falls by a further third to a half there,
// agreement with the full head is one notch looser than with groups of two, coordinates are unchanged. Below 577 groups of two: at 400 tokens
// three buys no time. AF3_CONF_TOMA=g: that group at every length.)
inline int confTomaGroupFor(int n) {
  const int g = confTomaGroup();
  if (g <= 1 || getenv("AF3_CONF_TOMA")) return g;
  return n >= 577 ? 3 : 2;
}
inline LF_TLS std::map<std::string, float*> WF;
inline LF_TLS std::map<std::string, half*> WH;
inline LF_TLS std::map<std::string, size_t> WLEN;
// a weight built on the device (the folded conditioning projections), under a name W() serves
inline void deviceWeight(const std::string& k, float* p, size_t n);
inline bool hasW(const std::string& k) { return M.has(k) || WLEN.count(k); }
inline size_t lenW(const std::string& k) {
  auto it = WLEN.find(k);
  return it != WLEN.end() && !M.has(k) ? it->second : M.len(k);
}
// A weight concatenated along its output columns (concatColumns): each part (C, width) row-major
// (in, out), or stored (width, C) if `transposed`; a part with no name is zero columns.
struct Part { std::string name; int width; bool transposed; float scale = 1.f; };
// ...and how each was built, so its f32 copy can be given back once its f16 one exists (Wh) and built
// again, exactly, by a later W() - the fast path reads only the f16 one
inline LF_TLS std::map<std::string, std::pair<int, std::vector<Part>>> CONCAT;
inline LF_TLS std::vector<float*> CONCAT_FREE;
inline LF_TLS std::set<float*> CONCAT_POOL;
// the f32 copies Wh() queued, given back (one drain for all of them; at a phase boundary)
inline void releaseConcatCopies() {
  if (CONCAT_FREE.empty()) return;
  CK(lfDeviceSynchronize());
  for (float* p : CONCAT_FREE) CK(lfFree(p));
  CONCAT_FREE.clear(); ++MEM_GEN;
}
inline void buildConcat(const std::string& key);
inline const float* W(const std::string& k) {
  auto it = WF.find(k);
  if (it != WF.end()) return it->second;
  if (CONCAT.count(k)) { buildConcat(k); return WF[k]; }
  WLEN[k] = M.len(k);
  return WF[k] = const_cast<float*>(M.dev(k));
}
inline void deviceWeight(const std::string& k, float* p, size_t n) { WF[k] = p; WLEN[k] = n; }
// The concatenation on the device from its copies of the parts. concatColumns returns `key`, under
// which W()/Wh() serve the (C, sum of widths) result.
__global__ void transposeIntoK(const float* src, float* dst, int C, int width, size_t ld) {   // dst[c][o] = src[o][c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * width) return;
  int c = (int)(t / width), o = (int)(t % width);
  dst[c * ld + o] = src[(size_t)o * C + c];
}
__global__ void transposeIntoHK(const half* src, half* dst, int C, int width, size_t ld) {   // dst[c][o] = src[o][c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * width) return;
  int c = (int)(t / width), o = (int)(t % width);
  dst[c * ld + o] = src[(size_t)o * C + c];
}
template <class T>
struct ConcatSpec {
  const T* src[4];
  int off[4], width[4], tr[4];
  float sc[4];
  int np, C, total;
};
__global__ void __launch_bounds__(256, 8)
concatRowsH8K(ConcatSpec<half> s, half* __restrict__ dst, int shift) {
  unsigned tu = (unsigned)(s.total >> 3);
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= (size_t)s.C * tu) return;
  unsigned u = (unsigned)tid, c, o8;
  if (shift >= 0) { c = u >> shift; o8 = u & (tu - 1); }
  else if (tu == 192u) { c = u / 192u; o8 = u - c * 192u; }
  else if (tu == 576u) { c = u / 576u; o8 = u - c * 576u; }
  else { c = u / tu; o8 = u - c * tu; }
  int o = (int)(o8 << 3);
  const half* sp = s.src[0];
  int off = s.off[0], wid = s.width[0];
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    if (k < s.np && o >= s.off[k]) {
      sp = s.src[k]; off = s.off[k]; wid = s.width[k];
    }
  }
  uint4 val = {0, 0, 0, 0};
  if (sp) {
    int w = o - off;
    val = *reinterpret_cast<const uint4*>(sp + (size_t)c * wid + w);
  }
  reinterpret_cast<uint4*>(dst)[tid] = val;
}
__global__ void __launch_bounds__(256, 8)
concatPad16HK(const half* __restrict__ src, half* __restrict__ dst, int C, int k) {
  int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  int c = tid >> 4, o = tid & 15;
  if (c >= C) return;
  dst[(size_t)c * 16 + o] = o < k ? src[(size_t)c * k + o] : half{};
}
template <class T, bool TILE64 = false>
__global__ void __launch_bounds__(256, 6)
concatIntoK(ConcatSpec<T> s, T* __restrict__ dst) {
  int tx = threadIdx.x, ty = threadIdx.y;
  if constexpr (std::is_same_v<T, half> && TILE64) {
    int o0 = (int)blockIdx.x * 64, c0 = (int)blockIdx.y * 64;
    const half* sp = s.src[0];
    int off = s.off[0], wid = s.width[0], tr = s.tr[0];
#pragma unroll
    for (int idx = 1; idx < 4; ++idx) {
      if (idx < s.np && o0 >= s.off[idx]) {
        sp = s.src[idx]; off = s.off[idx]; wid = s.width[idx]; tr = s.tr[idx];
      }
    }
    int w0 = o0 - off;
    if (tr) {
      __shared__ half2 tile[64][33];
      int c = c0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int ry = ty + m * 8;
        tile[ry][tx] = (c < s.C) ? *reinterpret_cast<const half2*>(sp + (size_t)(w0 + ry) * s.C + c)
                                 : __float2half2_rn(0.f);
      }
      __syncthreads();
      int o = o0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        int cy = ty + m * 8, cRow = c0 + 2 * cy;
        if (cRow < s.C) {
          half2 v0 = tile[2 * tx][cy], v1 = tile[2 * tx + 1][cy];
          *reinterpret_cast<half2*>(dst + (size_t)cRow * s.total + o) =
            __halves2half2(__low2half(v0), __low2half(v1));
          *reinterpret_cast<half2*>(dst + (size_t)(cRow + 1) * s.total + o) =
            __halves2half2(__high2half(v0), __high2half(v1));
        }
      }
      return;
    } else {
      int o = o0 + 2 * tx, w = w0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int cRow = c0 + ty + m * 8;
        if (cRow < s.C) {
          *reinterpret_cast<half2*>(dst + (size_t)cRow * s.total + o) =
            *reinterpret_cast<const half2*>(sp + (size_t)cRow * wid + w);
        }
      }
      return;
    }
  }
  __shared__ T tile[32][33];
  int o0 = (int)blockIdx.x * 32, c0 = (int)blockIdx.y * 32;
  const T* fastSp = nullptr;
  int fastOff = 0;
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    if (idx < s.np && s.tr[idx] && s.sc[idx] == 1.f && s.src[idx] && o0 >= s.off[idx] && o0 + 32 <= s.off[idx] + s.width[idx]) {
      fastSp = s.src[idx]; fastOff = s.off[idx];
    }
  }
  if (fastSp) {
    int w0 = o0 - fastOff, c = c0 + tx;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ry = ty + m * 8, w = w0 + ry;
      tile[ry][tx] = (c < s.C) ? fastSp[(size_t)w * s.C + c] : T{};
    }
    __syncthreads();
    int o = o0 + tx;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ry = ty + m * 8, cRow = c0 + ry;
      if (cRow < s.C) dst[(size_t)cRow * s.total + o] = tile[tx][ry];
    }
    return;
  }
  int o = o0 + tx;
  if (o >= s.total) return;
  const T* sp = s.src[0];
  int off = s.off[0], wid = s.width[0], tr = s.tr[0];
  float sc = s.sc[0];
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    if (k < s.np && o >= s.off[k]) {
      sp = s.src[k]; off = s.off[k]; wid = s.width[k]; tr = s.tr[k]; sc = s.sc[k];
    }
  }
  int w = o - off;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int c = c0 + ty + m * 8;
    if (c < s.C) {
      T val = T{};
      if (sp) {
        val = tr ? sp[(size_t)w * s.C + c] : sp[(size_t)c * wid + w];
        if (sc != 1.f) {
          if constexpr (std::is_same_v<T, half>) val = __float2half(__half2float(val) * sc);
          else val = val * sc;
        }
      }
      dst[(size_t)c * s.total + o] = val;
    }
  }
}
inline LF_TLS std::set<half*> WH_POOL;
inline const half* Wh(const std::string& k);
inline std::string concatColumns(const std::string& key, int C, const std::vector<Part>& parts) {
  if (!CONCAT.count(key)) {
    size_t total = 0; for (auto& p : parts) total += p.width;
    CONCAT.emplace(key, std::make_pair(C, parts));
    WLEN[key] = (size_t)C * total;
  }
  return key;
}
inline void buildConcat(const std::string& key) {
  const auto& [C, parts] = CONCAT.at(key);
  size_t total = 0; for (auto& p : parts) total += p.width;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  float* d = cap == cudaStreamCaptureStatusNone ? poolAlloc((size_t)C * total) : dalloc((size_t)C * total);
  if (cap == cudaStreamCaptureStatusNone) CONCAT_POOL.insert(d);
  if (parts.size() <= 4) {
    ConcatSpec<float> spec{};
    spec.np = (int)parts.size(); spec.C = C; spec.total = (int)total;
    int off = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      spec.off[i] = off; spec.width[i] = p.width; spec.tr[i] = p.transposed ? 1 : 0; spec.sc[i] = p.scale;
      if (p.name.empty()) {
        spec.src[i] = nullptr;
      } else {
        if (lenW(p.name) != (size_t)C * p.width) {
          fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
        }
        spec.src[i] = W(p.name);
      }
      off += p.width;
    }
    packMark();
    concatIntoK<float><<<dim3((unsigned)((total + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(spec, d);
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      if (!p.name.empty() && CONCAT.count(p.name)) {
        float* fp = const_cast<float*>(spec.src[i]);
        if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
        else CONCAT_FREE.push_back(fp);
        WF.erase(p.name);
      }
    }
    deviceWeight(key, d, (size_t)C * total);
    return;
  }
  size_t off = 0;
  for (auto& p : parts) {
    if (p.scale != 1.f) { fprintf(stderr, "buildConcat(%s): >4 parts with scale != 1 unsupported\n", key.c_str()); lfExit(1); }
    if (p.name.empty()) {
      CK(cudaMemset2DAsync(d + off, total * 4, 0, p.width * 4, C, STREAM));
    } else {
      if (lenW(p.name) != (size_t)C * p.width) {
        fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
      }
      const float* wp = W(p.name);
      packMark();
      if (p.transposed) transposeIntoK<<<blocks((size_t)C * p.width), 256, 0, STREAM>>>(wp, d + off, C, p.width, total);
      else CK(cudaMemcpy2DAsync(d + off, total * 4, wp, p.width * 4, p.width * 4, C, cudaMemcpyDeviceToDevice, STREAM));
      if (CONCAT.count(p.name)) {
        float* fp = const_cast<float*>(wp);
        if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
        else CONCAT_FREE.push_back(fp);
        WF.erase(p.name);
      }
    }
    off += p.width;
  }
  deviceWeight(key, d, (size_t)C * total);
}
inline half* buildConcatHalf(const std::string& key) {
  const auto& [C, parts] = CONCAT.at(key);
  size_t total = 0; for (auto& p : parts) total += p.width;
  PackStreamScope ps;
  const bool cap = ps.relaxed;
  half* d = !cap ? poolAllocT<half>((size_t)C * total) : dallocT<half>((size_t)C * total);
  if (!cap) WH_POOL.insert(d);
  if (parts.size() <= 4) {
    ConcatSpec<half> spec{};
    spec.np = (int)parts.size(); spec.C = C; spec.total = (int)total;
    int off = 0;
    bool anyTr = false, anyScale = false, allVec8 = true, allVec64 = (C & 1) == 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      spec.off[i] = off; spec.width[i] = p.width; spec.tr[i] = p.transposed ? 1 : 0; spec.sc[i] = p.scale;
      if (p.transposed) anyTr = true;
      if (p.scale != 1.f) anyScale = true;
      if (p.width & 7) allVec8 = false;
      if ((p.width & 63) || p.name.empty()) allVec64 = false;
      if (p.name.empty()) {
        spec.src[i] = nullptr;
      } else {
        if (lenW(p.name) != (size_t)C * p.width) {
          fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
        }
        spec.src[i] = Wh(p.name);
      }
      off += p.width;
    }
    packMark();
    if (!anyTr && !anyScale && parts.size() == 2 && total == 16 && spec.src[0] && !spec.src[1]) {
      concatPad16HK<<<blocks((size_t)C * 16), 256, 0, ps.st>>>(spec.src[0], d, C, spec.width[0]);
    } else if (!anyTr && !anyScale && allVec8) {
      int t8 = (int)(total >> 3), shift = (t8 & (t8 - 1)) == 0 ? __builtin_ctz(t8) : -1;
      concatRowsH8K<<<blocks((size_t)C * t8), 256, 0, ps.st>>>(spec, d, shift);
    } else if (!anyScale && allVec64) {
      concatIntoK<half, true><<<dim3((unsigned)(total / 64), (unsigned)((C + 63) / 64)), dim3(32, 8), 0, ps.st>>>(spec, d);
    } else {
      concatIntoK<half, false><<<dim3((unsigned)((total + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, ps.st>>>(spec, d);
    }
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      if (!p.name.empty() && CONCAT.count(p.name)) {
        half* hp = const_cast<half*>(spec.src[i]);
        if (WH_POOL.erase(hp)) CK(cudaFreeAsync(hp, STREAM));
        else CK(lfFree(hp));
        WH.erase(p.name);
      }
    }
    WLEN[key] = (size_t)C * total;
    return WH[key] = d;
  }
  size_t off = 0;
  for (auto& p : parts) {
    if (p.scale != 1.f) { fprintf(stderr, "buildConcat(%s): >4 parts with scale != 1 unsupported\n", key.c_str()); lfExit(1); }
    if (p.name.empty()) {
      CK(cudaMemset2DAsync(d + off, total * 2, 0, p.width * 2, C, STREAM));
    } else {
      if (lenW(p.name) != (size_t)C * p.width) {
        fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
      }
      const half* wp = Wh(p.name);
      packMark();
      if (p.transposed) transposeIntoHK<<<blocks((size_t)C * p.width), 256, 0, STREAM>>>(wp, d + off, C, p.width, total);
      else CK(cudaMemcpy2DAsync(d + off, total * 2, wp, p.width * 2, p.width * 2, C, cudaMemcpyDeviceToDevice, STREAM));
      if (CONCAT.count(p.name)) {
        half* hp = const_cast<half*>(wp);
        if (WH_POOL.erase(hp)) CK(cudaFreeAsync(hp, STREAM));
        else CK(lfFree(hp));
        WH.erase(p.name);
      }
    }
    off += p.width;
  }
  WLEN[key] = (size_t)C * total;
  return WH[key] = d;
}
inline LF_TLS std::set<std::string> WH_MIRROR;     // the f16 views into a file's mirror (freed with it)
// a file's f16 copy, made once per GROUP - the first f16 read of any of its weights converts every
// float tensor of that group in ONE launch (it was ~800 allocations and conversions, one a weight, in
// the first fold); each tensor starts on 16 bytes, as its own allocation did, for the vector loads.
// A group is a name's first '/'-separated part ("" without one): ef2's file holds the folding
// bundle (f/) and ESM-C (c/), which reads only its f32 copy - mirroring it too was 1.2 GB never read
inline std::string halfGroup(const std::string& k) { size_t at = k.find('/'); return at == std::string::npos ? "" : k.substr(0, at); }
inline LF_TLS std::map<std::string, half*> WH_AT;
__global__ void __launch_bounds__(256, 8)
convertTableK(const float* __restrict__ src, half* __restrict__ dst, const size_t* __restrict__ from,
              const size_t* __restrict__ to, const size_t* __restrict__ len) {
  size_t e = blockIdx.y, n = __ldg(len + e), tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n4 = n >> 2;
  if (tid >= n4 && tid >= (n & 3)) return;
  const float* f = src + __ldg(from + e); half* h = dst + __ldg(to + e);
  size_t stride = (size_t)gridDim.x * blockDim.x;
  const float4* f4 = reinterpret_cast<const float4*>(f);
  uint2* h4 = reinterpret_cast<uint2*>(h);
  for (size_t i4 = tid; i4 < n4; i4 += stride) {
    float4 v = __ldg(f4 + i4);
    half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
    h4[i4] = u;
  }
  size_t base = n4 << 2;
  if (tid < (n & 3)) h[base + tid] = __float2half(__ldg(f + base + tid));
}
inline const half* segmentHalf(const std::string& k) {
  const Entry& e0 = M.at(k);
  Segment& s = M.segs[e0.seg];
  std::string group = halfGroup(k);
  void*& mirror = s.halfMirrors[group];
  if (!mirror) {
    M.dev(k);
    constexpr size_t CONV_CHUNK = 65536;
    std::vector<size_t> from, to, len, nameTo; std::vector<std::string> names; size_t total = 0;
    for (auto& [name, e] : M.index) {
      if (e.seg != e0.seg || e.kind != 't' || halfGroup(name) != group) continue;
      names.push_back(name); nameTo.push_back(total);
      for (size_t off = 0; off < e.length; off += CONV_CHUNK) {
        from.push_back(e.devOffset + off);
        to.push_back(total + off);
        len.push_back(std::min<size_t>(CONV_CHUNK, e.length - off));
      }
      total += (e.length + 7) / 8 * 8;
    }
    size_t n = from.size();
    std::vector<size_t> htab(n * 3);
    if (n) {
      memcpy(htab.data(), from.data(), n * sizeof(size_t));
      memcpy(htab.data() + n, to.data(), n * sizeof(size_t));
      memcpy(htab.data() + 2 * n, len.data(), n * sizeof(size_t));
    }
    CK(devMalloc(&mirror, std::max<size_t>(total, 1) * 2));
    size_t* table = poolAllocT<size_t>(n * 3);
    if (n) CK(cudaMemcpyAsync(table, htab.data(), n * 3 * sizeof(size_t), cudaMemcpyHostToDevice, STREAM));
    packMark();
    for (size_t first = 0; first < n; first += 65535) {
      unsigned count = (unsigned)std::min<size_t>(65535, n - first);
      convertTableK<<<dim3(8, count), 256, 0, STREAM>>>(s.device, (half*)mirror, table + first,
                                                       table + n + first, table + 2 * n + first);
    }
    CK(cudaFreeAsync(table, STREAM));
    for (size_t i = 0; i < names.size(); ++i) WH_AT[names[i]] = (half*)mirror + nameTo[i];
  }
  auto it = WH_AT.find(k);
  if (it == WH_AT.end()) { fprintf(stderr, "%s is not a float tensor of its file\n", k.c_str()); lfExit(1); }
  return it->second;
}
inline void warmSegmentHalf(int seg) {
  for (auto& [name, e] : M.index)
    if (e.seg == seg && e.kind == 't' && halfGroup(name).empty()) {
      segmentHalf(name);
      return;
    }
}
__global__ void toBf16WK(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)in & 15) == 0) && (((uintptr_t)out & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + t);
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(out)[t] = u;
    }
    return;
  }
  if (t < n) out[t] = __float2bfloat16(in[t]);
}
// a weight's bf16 copy (a GEMM whose operands and output are bf16: a product accumulated straight into a bf16 pair)
inline const __nv_bfloat16* Wbf(const std::string& k) {
  // 🔴 A DERIVED WEIGHT, FORGOTTEN WITH THE OTHERS: ef2 warms up while its weights are still arriving, and its
  // bf16-pair trunk (every input past 80 tokens) reads each block's transition through this. Kept, a copy made from
  // a half-uploaded block was that block's for good - 1BRS through ESMFold2 at pLDDT 28.6 and 13.2 A where it is 94.1
  // and 0.58, and the 600M model's 5CAJ 90.7 -> 63.6, whenever the upload was slow (a cold page cache)
  static LF_TLS std::map<std::string, __nv_bfloat16*> cache;
  static LF_TLS std::set<__nv_bfloat16*> pooled;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [n, p] : cache) { if (pooled.erase(p)) CK(cudaFreeAsync(p, STREAM)); else CK(lfFree(p)); }
      cache.clear(); pooled.clear();
    });
    hooked = true;
  }
  auto it = cache.find(k);
  if (it != cache.end()) return it->second;
  const float* f = W(k); size_t n = lenW(k);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  __nv_bfloat16* b = cap == cudaStreamCaptureStatusNone ? poolAllocT<__nv_bfloat16>(n) : dallocT<__nv_bfloat16>(n);
  if (cap == cudaStreamCaptureStatusNone) pooled.insert(b);
  size_t nbf = ((n & 3) == 0 && (((uintptr_t)f & 15) == 0) && (((uintptr_t)b & 7) == 0)) ? (n >> 2) : n;
  packMark();
  toBf16WK<<<blocks(nbf), 256, 0, STREAM>>>(f, b, n);
  return cache[k] = b;
}
inline const half* Wh(const std::string& k) {
  auto it = WH.find(k);
  if (it != WH.end()) return it->second;
  if (M.has(k) && (!WF.count(k) || WF[k] == M.dev(k))) {     // a file's entry, not one built here
    WLEN[k] = M.len(k); WH_MIRROR.insert(k);
    return WH[k] = const_cast<half*>(segmentHalf(k));
  }
  if (!WF.count(k) && CONCAT.count(k)) return buildConcatHalf(k);
  const float* f = W(k); size_t n = WLEN[k];
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  half* h = cap == cudaStreamCaptureStatusNone ? poolAllocT<half>(n) : dallocT<half>(n);
  if (cap == cudaStreamCaptureStatusNone) WH_POOL.insert(h);
  size_t nh = ((n & 3) == 0 && (((uintptr_t)f & 15) == 0) && (((uintptr_t)h & 7) == 0)) ? (n >> 2) : n;
  packMark();
  toHalfK<<<blocks(nh), 256, 0, STREAM>>>(f, h, n);
  // a concatenation's f32 copy given back at the next phase boundary (buildConcat makes it again if
  // asked) - AF3's peak 7.06 -> 6.57 GB at 262 tokens. Queued, not freed here: a cudaFree drains the
  // device, and one per weight was 27 ms of a cold 464 ms trunk
  if (CONCAT.count(k)) {
    float* fp = const_cast<float*>(f);
    if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
    else CONCAT_FREE.push_back(fp);
    WF.erase(k);
  }
  return WH[k] = h;
}
// a file's device copy without the entries `drop` names (they must have their f16 mirror already):
// every cached f32 pointer into it forgotten
inline size_t compactWeights(int seg, const std::function<bool(const std::string&)>& drop) {
  size_t freed = M.compact(seg, drop);
  for (auto it = WF.begin(); it != WF.end();) {
    if (M.has(it->first) && M.at(it->first).seg == seg) it = WF.erase(it); else ++it;
  }
  return freed;
}
inline void forgetDerivedWeights() {
  ++MEM_GEN;
  CK(lfDeviceSynchronize());
  for (auto& [k, h] : WH) if (!WH_MIRROR.count(k)) { if (WH_POOL.erase(h)) CK(cudaFreeAsync(h, STREAM)); else CK(lfFree(h)); }
  WH.clear(); WH_MIRROR.clear(); WH_AT.clear(); WH_POOL.clear();
  for (auto& s : M.segs) { for (auto& [g, h] : s.halfMirrors) CK(lfFree(h)); s.halfMirrors.clear(); }
  for (auto it = WF.begin(); it != WF.end();) {
    if (M.has(it->first) && it->second == M.dev(it->first)) { ++it; continue; }
    if (CONCAT_POOL.erase(it->second)) CK(cudaFreeAsync(it->second, STREAM));
    else CK(lfFree(it->second));
    WLEN.erase(it->first); it = WF.erase(it);
  }
  for (auto& f : FORGET_HOOKS) f();
}
inline LF_TLS std::map<std::string, int*> IDEV;
inline const int* Idev(const std::string& k) {
  auto it = IDEV.find(k);
  if (it != IDEV.end()) return it->second;
  return IDEV[k] = (int*)M.dev(k);
}
// an unloaded input's device views and f16 copies, so the next input's fields are read afresh
inline void forgetEntries(const std::vector<std::string>& names) {
  for (auto& k : names) {
    auto h = WH.find(k);
    if (h != WH.end()) {
      if (!WH_MIRROR.erase(k)) { if (WH_POOL.erase(h->second)) CK(cudaFreeAsync(h->second, STREAM)); else lfFree(h->second); }
      WH.erase(h);
    }
    WF.erase(k); WLEN.erase(k); IDEV.erase(k); WH_AT.erase(k);
  }
}
inline const float* Fdev(const std::string& k) {     // non-weight float inputs (batch fields)
  return W(k);
}

// ---------------------------------------------------------------- precision
// The activations' storage type is T throughout a stage: float for the precise path that
// is checked against AF3, half for the fast one. Residual streams stay f32 either way.
template <class T> constexpr cudaDataType cudaType() {
  return std::is_same_v<T, float> ? CUDA_R_32F : std::is_same_v<T, __nv_bfloat16> ? CUDA_R_16BF : std::is_same_v<T, zs::T> ? zs::CUDA_TYPE : CUDA_R_16F;
}
template <class T> __device__ __forceinline__ float toF(T v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(v);
  else if constexpr (std::is_same_v<T, zs::T>) return zs::toF(v);
  else return __half2float(v);
}
template <class T> __device__ __forceinline__ T fromF(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16(v);
  else if constexpr (std::is_same_v<T, zs::T>) return zs::fromF(v);
  else return __float2half(v);
}
// two adjacent elements of a 16-bit tensor as floats, bf16 or f16
template <class T> __device__ __forceinline__ float2 ld2f(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  else if constexpr (std::is_same_v<T, zs::T>) return zs::up2(*reinterpret_cast<const zs::T2*>(p));
  else return __half22float2(*reinterpret_cast<const half2*>(p));
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// the sigmoid on one MUFU op (tanh.approx: |error| of the sigmoid <= ~2.5e-4) where exp and a reciprocal
// were two - only where that is below the noise already there: a result rounded to f16 straight after
// (its own step ~4.9e-4 relative), or the triangle output's gate, whose update comes off a bf16 product
// (~4e-3 relative). The transition, triangle-input and triangle-output kernels' sigmoids (ncu: 11-18% of
// their stall samples); a 5CAJ fold moves 0.006 A rms
__device__ __forceinline__ float sigmH(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750                     // (Volta: no tanh.approx)
  return 1.f / (1.f + __expf(-x));
#else
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
#endif
}

// The fast path's remaining f32 GEMMs (the conditioning, the atom blocks' aggregation and
// broadcast projections, ...) on the tensor cores in TF32 - a 10-bit mantissa, as f16 has
inline LF_TLS bool F32_TF32 = false;
// Row-major Y[rows x out] = X[rows x in] W + beta Y, W (in,out) or (out,in) if transposed.
// X and W in T (W's f16 copy for half); Y in TY; f32 accumulation always.
template <class T, class TY>
void linear(const T* X, TY* Y, size_t rows, int in, int out, const std::string& w,
            bool transposed = false, float beta = 0.f, float alpha = 1.f) {
  const float one = alpha;
  const void* Wp;
  if constexpr (std::is_same_v<T, float>) Wp = W(w);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) Wp = Wbf(w);
  else Wp = Wh(w);
  if (lenW(w) != (size_t)in * out) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", w.c_str(), lenW(w), in, out); lfExit(1);
  }
  bool tf32 = std::is_same_v<T, float> && F32_TF32;
  CB(cublasGemmEx(H, transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &one,
                  Wp, cudaType<T>(), transposed ? in : out, X, cudaType<T>(), in, &beta,
                  Y, cudaType<TY>(), out, tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                  std::is_same_v<T, float> && !tf32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// linear() over `batch` blocks of `rows` rows, X and Y each at their own row stride and block stride (in
// elements): a transposed operand read or written in place - block b's row j at X + b * sx + j * ldx
template <class T, class TY>
void linearStrided(const T* X, size_t ldx, size_t sx, TY* Y, size_t ldy, size_t sy, int rows, int batch, int in,
                   int out, const std::string& w, float beta = 0.f) {
  static_assert(!std::is_same_v<T, float>, "the f16 path's");
  const float one = 1.f;
  if (lenW(w) != (size_t)in * out) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", w.c_str(), lenW(w), in, out); lfExit(1);
  }
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, rows, in, &one, Wh(w), cudaType<T>(), out, 0,
                                X, cudaType<T>(), (long long)ldx, (long long)sx, &beta, Y, cudaType<TY>(), (long long)ldy,
                                (long long)sy, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---------------------------------------------------------------- checking and timing
inline double relRms(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) { double e = (double)a[i] - b[i]; num += e * e; den += (double)b[i] * b[i]; }
  return std::sqrt(num / std::max(den, 1e-300));
}
// The rotation taking `moving` (centred) onto `fixed` (centred) in the least-squares sense - Horn's
// quaternion method: the largest eigenvector of a symmetric 4x4 built from their covariance (Jacobi).
inline void bestRotation(const std::vector<double>& moving, const std::vector<double>& fixed, double R[9]) {
  double S[3][3] = {};
  for (size_t i = 0; i + 2 < moving.size(); i += 3)
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) S[a][b] += moving[i + a] * fixed[i + b];
  double N[4][4] = {
    {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0; for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) off += N[p][q] * N[p][q];
    if (off < 1e-22) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(N[p][q]) < 1e-300) continue;
      double theta = (N[q][q] - N[p][p]) / (2 * N[p][q]);
      double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1)), c = 1 / std::sqrt(t * t + 1), sn = t * c;
      for (int k = 0; k < 4; ++k) { double a = N[k][p], b = N[k][q]; N[k][p] = c * a - sn * b; N[k][q] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = N[p][k], b = N[q][k]; N[p][k] = c * a - sn * b; N[q][k] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = V[k][p], b = V[k][q]; V[k][p] = c * a - sn * b; V[k][q] = sn * a + c * b; }
    }
  }
  int best = 0; for (int k = 1; k < 4; ++k) if (N[k][k] > N[best][best]) best = k;
  double w = V[0][best], x = V[1][best], y = V[2][best], z = V[3][best];
  double R0[9] = {w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z};
  for (int k = 0; k < 9; ++k) R[k] = R0[k];
}

// ---------------------------------------------------------------- the asynchronous tap
// Device buffers handed to a host thread WITHOUT the fold's stream waiting for them: what streams a fold's
// intermediate results (sampler frames, each trunk pass's contact map, AF2's per-pass confidences) to the
// page. offer() snapshots the parts into a free slot on the fold's own stream (device-to-device, a few
// hundred KB at most, in stream order so the next step cannot overwrite them first) and records an event;
// a second stream - the copy engine - waits on it and copies the slot to pinned host memory; one host
// thread waits for THAT and calls the job's `done` with the host bytes, in the order offered.
// 🔴 THE SLOTS ARE RESERVED BEFORE A FOLD (reserve), because cudaMalloc synchronises the device and one
// allocated mid-fold would stall it - and kept between folds. With no free slot an offer is DROPPED: an
// intermediate result is a picture, and the fold never waits for one.
struct AsyncTap {
  struct Slot { char* dev = nullptr; char* host = nullptr; size_t cap = 0; cudaEvent_t ready{}, copied{}; bool busy = false; };
  struct Job { int slot; std::vector<size_t> offsets; std::function<void(const char*, const std::vector<size_t>&)> done; FILE* log = nullptr; };
  std::vector<Slot> slots; cudaStream_t copy = nullptr;
  std::mutex mu; std::condition_variable cv; std::deque<Job> queue; bool stopping = false; int pending = 0;
  std::thread writer; int dropped = 0;
  // at least `count` slots of at least `bytes` each (allocating, so: before a fold)
  void reserve(int count, size_t bytes) {
    bytes = (bytes + 255) / 256 * 256;         // (an offer rounds each part so)
    if (!copy) {
      CK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
      writer = std::thread([this] { loop(); });
    }
    drain();
    for (auto& sl : slots) if (sl.cap < bytes) {
      CK(lfFree(sl.dev)); CK(lfFreeHost(sl.host));
      CK(devMalloc(&sl.dev, bytes)); CK(lfMallocHost(&sl.host, bytes)); sl.cap = bytes;
    }
    while ((int)slots.size() < count) {
      Slot sl; CK(devMalloc(&sl.dev, bytes)); CK(lfMallocHost(&sl.host, bytes)); sl.cap = bytes;
      CK(cudaEventCreateWithFlags(&sl.ready, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&sl.copied, cudaEventDisableTiming));
      slots.push_back(sl);
    }
  }
  bool offer(const std::vector<std::pair<const void*, size_t>>& parts,
             std::function<void(const char*, const std::vector<size_t>&)> done) {
    size_t total = 0; std::vector<size_t> offsets;
    for (auto& p : parts) { offsets.push_back(total); total += (p.second + 255) / 256 * 256; }
    int k = -1;
    { std::lock_guard<std::mutex> lock(mu);
      for (size_t j = 0; j < slots.size(); ++j) if (!slots[j].busy && slots[j].cap >= total) { k = (int)j; slots[j].busy = true; ++pending; break; } }
    if (k < 0) { ++dropped; return false; }
    Slot& sl = slots[k];
    for (size_t q = 0; q < parts.size(); ++q)
      CK(cudaMemcpyAsync(sl.dev + offsets[q], parts[q].first, parts[q].second, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaEventRecord(sl.ready, STREAM));
    CK(cudaStreamWaitEvent(copy, sl.ready, 0));
    CK(cudaMemcpyAsync(sl.host, sl.dev, total, cudaMemcpyDeviceToHost, copy));
    CK(cudaEventRecord(sl.copied, copy));
    { std::lock_guard<std::mutex> lock(mu); queue.push_back({k, offsets, std::move(done), lfio::log}); }   // (the offering thread's log)
    cv.notify_one();
    return true;
  }
  // the slots given back when they hold more than `keep` bytes (after a fold, drained): a serve process must not carry
  // one large fold's taps - 0.75 GB device and pinned host after 3000 residues and 20 recycles - into every job after
  // it, and small ones are kept because pinning costs ~0.8 ms a MB to redo
  void shrink(size_t keep) {
    drain();
    size_t held = 0; for (auto& sl : slots) held += sl.cap;
    if (held <= keep) return;
    for (auto& sl : slots) {
      CK(lfFree(sl.dev)); CK(lfFreeHost(sl.host)); CK(cudaEventDestroy(sl.ready)); CK(cudaEventDestroy(sl.copied));
    }
    slots.clear();
  }
  // every offered job handed over (the end of a fold, before its outputs are declared written)
  void drain() {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [this] { return pending == 0; });
  }
  void loop() {
    for (;;) {
      Job job;
      { std::unique_lock<std::mutex> lock(mu); cv.wait(lock, [this] { return stopping || !queue.empty(); });
        if (queue.empty()) return; job = std::move(queue.front()); queue.pop_front(); }
      Slot& sl = slots[job.slot];
      CK(cudaEventSynchronize(sl.copied));                // (this thread waits; the fold does not)
      lfio::log = job.log;                                 // (its lines in the job's log: --multi's threads each have one)
      job.done(sl.host, job.offsets);
      lfio::log = nullptr;
      { std::lock_guard<std::mutex> lock(mu); sl.busy = false; --pending; }
      cv.notify_all();
    }
  }
};
inline AsyncTap& TAP() { static LF_TLS AsyncTap* tap = new AsyncTap(); return *tap; }   // (never destroyed: its thread lives with the process)
// a probability or a distance as one byte a pair, on the device, before it is tapped: x / scale, clamped
__global__ void quantiseK(const float* in, unsigned char* out, size_t n, float scale) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (unsigned char)fminf(255.f, fmaxf(0.f, rintf(in[i] / scale)));
}
// a file written whole: a temporary renamed into place, so a reader never sees half of one
// --frames=<dir>: made where it is missing, its parents too (mkdir -p), as a fold's --out names a path the caller chose -
// or refused, said, where it cannot be (a missing directory was a segfault at the first frame: fopen's null written to)
inline bool framesDirReady(const std::string& dir) {
  for (size_t at = 1; at <= dir.size(); ++at)
    if (at == dir.size() || dir[at] == '/') mkdir(dir.substr(0, at).c_str(), 0755);
  struct stat st;
  if (stat(dir.c_str(), &st) || !S_ISDIR(st.st_mode)) {
    fprintf(stderr, "--frames=%s: not a directory, and one cannot be made there\n", dir.c_str());
    return false;
  }
  return true;
}
inline void writeWhole(const std::string& path, const void* data, size_t bytes) {
  FILE* f = fopen((path + ".tmp").c_str(), "wb"); fwrite(data, 1, bytes, f); fclose(f);
  rename((path + ".tmp").c_str(), path.c_str());
}
// a square matrix as the confidence files write it - rows "[a, b, ...]" joined by ",\n  ", two decimals - into j
// (std::to_chars's fixed precision rounds as "%.2f" does; a fprintf a number was 27 ms of a 261 x 261 matrix)
inline void appendMatrix2(std::string& j, const float* m, int L) {
  // (...and the rows formatted on a few threads from 128 a side, each into its own string, joined in order: the same bytes.
  // Two 261 x 261 matrices were 6.2 ms of an ESMFold2 job on one thread, the card idle behind them)
  auto rows = [m, L](int i0, int i1, std::string& o) {
    o.reserve((size_t)(i1 - i0) * L * 7 + 16);
    for (int i = i0; i < i1; ++i) {
      o += i ? ",\n  [" : "[";
      for (int c = 0; c < L; ++c) {
        if (c) o += ", ";
        char b[64]; auto r = std::to_chars(b, b + sizeof b, m[(size_t)i * L + c], std::chars_format::fixed, 2); o.append(b, r.ptr);
      }
      o += "]";
    }
  };
  j.reserve(j.size() + (size_t)L * L * 7 + 16);
  j += "[";
  const int nt = L >= 128 ? (int)std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency())) : 1;
  if (nt <= 1) rows(0, L, j);
  else {
    std::vector<std::string> parts(nt); std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back(rows, (int)((long long)L * t / nt), (int)((long long)L * (t + 1) / nt), std::ref(parts[t]));
    for (auto& x : th) x.join();
    for (auto& s : parts) j += s;
  }
  j += "]";
}
inline std::vector<float> download(const float* d, size_t n) {
  std::vector<float> h(n);
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
  return h;
}
// Compare a device tensor against an exported oracle tensor, if that oracle exists.
inline void check(const char* label, const float* d, size_t n, const std::string& oracle) {
  if (!M.has(oracle)) return;                     // a plain fold carries no oracle: nothing to say
  if (M.len(oracle) != n) {
    printf("  %-24s LENGTH %zu against the oracle's %zu\n", label, n, M.len(oracle)); return;
  }
  auto h = download(d, n);
  printf("  %-24s relRMS %.3e\n", label, relRms(h.data(), M.f(oracle), n));
}
inline LF_TLS bool STAGES = false;
inline LF_TLS std::map<std::string, double> STAGE_MS;
inline void stage(const char* name) {
  static LF_TLS auto last = std::chrono::steady_clock::now();
  // a launch that never ran (too much shared memory, a bad grid) reports nothing by itself: ask at
  // every stage boundary, which costs no synchronisation (IntelliFold-2's centre norm was silently
  // skipped this way)
  cudaError_t launch = cudaGetLastError();
  if (launch != cudaSuccess) { fprintf(stderr, "CUDA %s before stage %s\n", cudaGetErrorString(launch), name ? name : "(start)"); lfExit(1); }
  if (!STAGES) return;
  CK(cudaStreamSynchronize(STREAM));
  auto now = std::chrono::steady_clock::now();
  if (name) STAGE_MS[name] += std::chrono::duration<double, std::milli>(now - last).count();
  last = now;
}
#include "elementwise.cuh"    // the element-wise kernels every port shares
