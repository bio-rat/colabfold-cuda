#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace swi768 {

// Runtime switch: AF3_SWI768=0 (default OFF -> 100% byte-identical), =1 opt-in 2-point dual-ridge I: 1536 -> 768.
int mode();
inline bool enabled() { return mode() > 0; }
int startStep();          // AF3_SWI768_START:   -1 = auto (tomaCut when ToMA active, else 1)
int refStep();            // AF3_SWI768_REF:     -1 = auto (55 when start=1 & !ToMA, else midpoint; 0 disables 2nd refresh)
int endStep();            // AF3_SWI768_END:     default 99 (last narrow step, 1-based)
int minN(bool isFp8);     // AF3_SWI768_MINN:    -1 = auto (512 for 8a2 --fp8, 192 for 16a2 --no-fp8); 0 = all lengths
int statsLevel();         // AF3_SWI768_STATS:   default 0; 1 = print per-checkpoint held-out relErr, pivErr & fallbacks
float maxErr();           // AF3_SWI768_MAX_ERR: default 0 (disabled); >0 = per-block fallback to full I=1536 when relErr>maxErr or pivErr>0
int dbgLevel();           // AF3_SWI768_DBG:     default 0

enum StepMode : int {
  STEP_FULL = 0,       // Standard stock I=1536
  STEP_CALIBRATE = 1,  // Full I=1536 + sample M=256 gated rows (+ 64 disjoint val rows when STATS/MAX_ERR) + 24-block dual-ridge fit & pack at b=23
  STEP_NARROW = 2,     // Narrow I=768 using dynamic fitted W1_S, W2_tilde, db2 (per-block masked by narrowMask)
};

struct ActiveCtx {
  StepMode stepMode = STEP_FULL;
  int stepNum = 0;            // 1-based step index (for calibration logging)
  uint64_t expectedGen = 0;   // Expected fitGenId for STEP_NARROW
  uint32_t narrowMask = 0xFFFFFFu; // Bit b=1 -> block b runs narrow I=768; bit b=0 -> block b falls back to full I=1536
  bool checkGenNow = false;   // Emit GPU fitGenId check at b=0 of this step
  bool isFp8 = false;
  int pm768 = 0;
  bool useUp64 = false;       // 1-WG BM=64 BN=192 UpSwiGLU for short-L (T <= 1024)
  bool f16Perm32 = false;
  bool w2UsePerm32 = false;
};

struct FuseResArg {
  half* act = nullptr;
  const half* gate = nullptr;
  const unsigned long long* dtOff = nullptr;
  uint64_t aProp = 0;
  int ldg = 0;
  int period = 0;
};

ActiveCtx& ctx();

// One-time cuBLAS batched GEMM/TRSM + Cholesky warmup at actual (M=256, C=768) dims (no-op when AF3_SWI768=0).
void warmupOnce();

// Fold lifecycle: invalidates d_genId on entry/exit, verifies zero genErr on exit.
void beginFold(cudaStream_t stream);
void finishFoldAsync(cudaStream_t stream); // enqueue d_genId=0 + D2H genErr before caller's stream sync
uint32_t checkFoldErr();                   // read genErr after caller's stream sync (0 extra sync!)
uint32_t endFold(cudaStream_t stream);
void forget();

// Sample M=256 calibration rows (and 64 disjoint held-out validation rows when STATS/MAX_ERR is active)
// of gated[krows, 1536] for block b (read-only W1/W2 pointers registered, never mutated).
// Note: with krows == 5 * n, the 256 calibration rows span all 5 diffusion samples so one shared fit serves
// the batch (cheaper than per-sample fits, with per-sample residual error coupled across the 5 samples).
void sampleBlock(int b, int krows, const void* gated, bool isE4M3, float downScale,
                 const half* w1, const half* w2, cudaStream_t stream);

// Batched 24-block 256x256 dual-ridge solve + compact W1_S/W2_tilde/db2 pack + monotonic fitGenId stamp.
// Host sync policy: one host sync on first fit per checkpoint (for static full-W1 absMax on FP8);
// zero per-step or subsequent-fit host sync on the default path (AF3_SWI768_MAX_ERR=0), where W2 uses
// device-side invW2Scale read directly by launchDownFp8Bias and any Cholesky pivot failure (d <= 1e-12)
// is flagged in d_pivErr / d_genErr (never silently zeroed). When opt-in AF3_SWI768_MAX_ERR > 0 is set,
// a lightweight per-checkpoint D2H readback checks per-block pivErr and 64-row held-out relErr and clears
// failing blocks in narrowMask so they fall back cleanly to full I=1536.
uint64_t fitAndPackAll24(bool isFp8, int packMode8, float topU, float topD,
                         bool f16Perm32, int w1Rnd, int w2Rnd, bool w2UsePerm32,
                         int stepNum, cudaStream_t stream);

// GPU check that *d_genId == expectedGen (2 launches/fold: first narrow step after s=1 and s=55).
void checkGenId(uint64_t expectedGen, cudaStream_t stream);

// Fallback vectorized uint4 bias addition (used only if custom DownProj does not cover the shape).
void addDb2Half(int b, half* proj, int krows, bool usePdl, cudaStream_t stream);

// Hopper SM90 specialized K=768 / Hd=768 launchers:
// 1-WG BM=64 BN=192 UpSwiGLU for short-L (T <= 1024 -> 128 CTAs at L=200)
void launchUpE8_64x192(int b, const uint8_t* x8, uint8_t* out8, int T, float x8ScU, float downScale,
                       bool usePdl, cudaStream_t stream);
void launchUpF16_64x192(int b, const half* x, half* out, int T, bool usePdl, cudaStream_t stream);

// Fused biased FP8 K=768 DownProj (reads d_invW2Scale[b] on GPU, fuses +db2 in FFMA/HFMA2, 0 host sync, 0 addDb2).
bool launchDownFp8Bias(int b, const uint8_t* x8, half* out, int M, int liveM, float invDownScale,
                       bool allowHacc8, unsigned* pvOvf, bool usePdl, cudaStream_t stream);

// Fused biased FP16 K=768 DownProj (QGMMA=0!, fuses +db2 in HADD2/FADD, optional FUSE_RES into DT_ACT_BF16).
// Returns true if launched; sets resFusedOut=true iff FUSE_RES ran (so next block uses adaLnNoRes).
bool launchDownF16Bias(int b, const half* x, half* out, int M, int liveM, bool allowHacc,
                       bool allowFuseRes, const FuseResArg* fr, unsigned* pvOvf,
                       bool usePdl, cudaStream_t stream, bool& resFusedOut);

// Dynamic buffer accessors (read-only after fitAndPackAll24; original checkpoint weights untouched).
const half* w1F16(int b);
const half* w2F16(int b);
const uint8_t* w1E8(int b);
const uint8_t* w2E8(int b);
float w1Scale(int b);
const half* db2Half(int b);
uint64_t currentGenId();
uint32_t currentNarrowMask();
uint32_t lastFoldPivErr();

} // namespace swi768
