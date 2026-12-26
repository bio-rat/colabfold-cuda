#!/usr/bin/env python3
"""Build a local sm_90a test executable from a single source tree.

Private copies only. Never runs the target. Use a complete candidate build
for final correctness and performance measurements.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess as sp
import sys
import tempfile
import time

CLOCK = time.perf_counter
START = CLOCK()
ARCH = ["-gencode", "arch=compute_90a,code=sm_90a"]
REV = 1


def digest(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        while block := f.read(1 << 20):
            h.update(block)
        return h.hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def replace(path, data, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data if isinstance(data, bytes) else data.encode())
        if mode is not None:
            os.fchmod(f.fileno(), mode)
    os.replace(f.name, path)


def log(s):
    print(s, flush=True)


def require(cond, why):
    if not cond:
        raise ValueError(why)


def capture(args):
    return sp.check_output(args, stderr=sp.STDOUT, text=True, errors="replace")


def call(args, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    start = CLOCK()
    with logfile.open("wb") as f:
        x = sp.run(args, stdout=f, stderr=sp.STDOUT)
    if x.returncode:
        lines = logfile.read_text(errors="replace").splitlines()
        head = [
            z[:220]
            for z in lines
            if re.search(r"(error|fatal|undefined reference|multiple definition)", z, re.I)
        ][:4]
        raise RuntimeError(
            f"{Path(args[0]).name} exited {x.returncode}, see {logfile}\n" + "\n".join(head or lines[-5:])
        )
    return CLOCK() - start


@dataclass
class Toolchain:
    nvcc: str
    gxx: str
    flags: list
    identity: str

    @classmethod
    def detect(cls):
        nv = shutil.which("nvcc")
        cxx = shutil.which("g++")
        require(
            nv and cxx and shutil.which("nm") and shutil.which("cuobjdump"),
            "Need nvcc, g++, nm and cuobjdump in PATH",
        )
        require(
            not os.getenv("NVCC_PREPEND_FLAGS") and not os.getenv("NVCC_APPEND_FLAGS"),
            "Please unset NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS for this cache",
        )
        nv = str(Path(nv).resolve())
        root = Path(nv).parent.parent
        flags = ["-O1", "-std=c++17", *ARCH, "--default-stream", "per-thread", "--use_fast_math"]
        cupti = root / "extras/CUPTI/include"
        if cupti.is_dir():
            flags.append("-I" + str(cupti))
        if "--static-global-template-stub" in capture([nv, "--help"]):
            flags.append("--static-global-template-stub=false")
        bins = [nv, cxx, str(root / "bin/ptxas"), str(root / "bin/cudafe++"), str(root / "nvvm/bin/cicc")]
        tools = [(p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in bins if os.path.isfile(p)]
        env = {
            key: os.getenv(key)
            for key in (
                "CPLUS_INCLUDE_PATH",
                "CPATH",
                "C_INCLUDE_PATH",
                "LIBRARY_PATH",
                "GCC_EXEC_PREFIX",
                "CUDA_HOME",
                "CUDA_PATH",
                "CUDAHOSTCXX",
            )
        }
        return cls(
            nv,
            cxx,
            flags,
            digest(
                encode(
                    [
                        REV,
                        os.uname().machine,
                        tools,
                        capture([nv, "--version"]),
                        capture([cxx, "--version"]),
                        flags,
                        env,
                    ]
                )
            ),
        )


recipes = {
    "flash90": ["streamRows16_4x4K", "streamRows8_4x4K", "streamRows16_4x4HybK"],
    "tok90": [
        "tok90_6wg_pv8tK",
        "tok90_5wg_pv8tK",
        "tok90R4OneWaveK",
        "tok90R4_128ctaK",
        "tok90R3_pv8tK",
        "tok90_7wg600_pv8tK",
    ],
    "denoisegemm90": ["mixTile192PersistK", "mixOneWaveSplitK", "mixOneWave128x192K"],
    "upswiglu90": ["upSwigluE8ZeroYK", "upSwiglu2WgK"],
    "atom": ["atomAttentionMMA1WH2", "atomAttentionMMA5SDB", "atomAttentionTmaK"],
}
PLAIN = {"atomAttentionMMA5SDB", "tok90R400_128ctaK"}


def check_single_body(code, k):
    # These routes extract one function ending at a closing brace in column one.
    # Reject a second definition hidden before that line. Skip comments and literals.
    if 'R"' in code or "\\\n" in code:
        raise ValueError("unsupported raw string or line splice in " + k)
    clean = re.sub(r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""", "", code)
    if re.search(r"""["']|/\*""", clean):
        raise ValueError("unsupported literal or comment in " + k)
    level = 0
    for token in re.finditer(r"[{}]", clean):
        level += 1 if token[0] == "{" else -1
        if level < 0 or (level == 0 and token.end() != len(clean)):
            raise ValueError("unexpected function boundary in " + k)
    if level != 0:
        raise ValueError("unbalanced braces in " + k)


def span(s, k):
    p = (
        r"(?m)^"
        + re.escape(k)
        + r"\s*\([^{;]+?\)\s*\{|^__global__\s+void\s+(?:__launch_bounds__\([^\n;{}]*\)\s+)?"
        + re.escape(k)
        + r"\s*\([^{;]+?\)\s*\{"
    )
    (m,) = re.finditer(p, s)
    if k == "upSwigluE8WResK":
        # C288 added an HACC8 template parameter to the formerly plain kernel.
        b = s.rindex("\n__global__", 0, m.end()) + 1
        prefix = "template <bool HACC8 = false>\n"
        if s.endswith(prefix, 0, b):
            b -= len(prefix)
    else:
        b = s.rindex("\n__global__" if k in PLAIN else "\ntemplate", 0, m.end()) + 1
    j = s.index("\n}", m.end()) + 2
    if not (
        0 < m.end() - b < 1400
        and ("\n" + s[b:j]).count("\n__global__")
        == (2 if k in ("atomAttentionMMA1WH2", "atomAttentionTmaK") else 1)
    ):
        raise ValueError("unsupported signature or body of " + k)
    if k.startswith(("atomFfn90Ln", "atomQkv90Ln", "atomFfnQkv90Ln", "upSwigluF16_")):
        check_single_body(s[m.end() - 1 : j], k)
    return b, m.end() - 1, j


HOOK = """extern cudaError_t qbuild_bind_all(void*, void*, void*);
static void qbuild_bind_device() {
  int device = -1;
  CK(cudaGetDevice(&device));
  static thread_local int ready = -1;
  if (ready == device) return;
  void *flag = nullptr, *mask = nullptr, *peak = nullptr;
  CK(cudaGetSymbolAddress(&flag, fl90::LF_FL_PVOVF));
  CK(cudaGetSymbolAddress(&mask, tk90::TOK_S192_OVF_MASK));
  CK(cudaGetSymbolAddress(&peak, tk90::TOK_S192_OVF_MAX));
  CK(qbuild_bind_all(flag, mask, peak));
  ready = device;
}
"""


def driver(s):
    anchor = "static int foldMain(int argc, char** argv) {"
    if s.count(anchor) != 1:
        raise ValueError("foldMain signature")
    return s.replace(anchor, HOOK + anchor + "\n  qbuild_bind_device();")


def trim(s, ks):
    for k in ks:
        b, i, e = span(s, k)
        s = s[:i].rstrip() + ";" + s[e:]
    return s


# Read only source inputs. Keep relative paths in the scratch tree. In
# particular plm/../af3/src/common.cuh must resolve to the private copy.
KINDS = {".cu", ".cuh", ".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".inc", ".inl", ".def", ".ipp"}


def snapshot(base):
    files = {}
    for sub in ("af3/src", "af2/src", "ef2/src", "plm", "cpp"):
        path = base / sub
        if not path.is_dir():
            continue
        for f in path.rglob("*"):
            if f.suffix not in KINDS or not f.is_file():
                continue
            files[str(f.relative_to(base))] = f.read_bytes()
    for file in ("af3/src/af3.cu", "af3/src/fp8pair.cu", "cpp/featurise/standalone.cpp"):
        require(file in files, f"Missing {file} under {base}")
    return files


def fp(files):
    return digest(encode({name: digest(data) for name, data in files.items()}))


def split(files):
    active = {}
    cold = files.copy()
    key = "af3/src/af3.cu"
    cold[key] = driver(files[key].decode()).encode()
    for name, candidates in recipes.items():
        key = f"af3/src/{name}.cuh"
        if key not in files:
            continue
        src = files[key].decode()
        found = [
            k
            for k in candidates
            if re.search(
                r"(?m)^(?:__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?)?" + k + r"\s*\(", src
            )
        ]
        if not found:
            continue
        active[name] = found
        cold[key] = trim(src, found).encode()
    require(active, "No supported kernel definitions found")
    return cold, active


def gather_specs(obj, active):
    """The cached driver is the source of truth for referenced specializations."""
    raw = capture(["nm", "-C", "-u", str(obj)])
    names = {k: n for n, ks in active.items() for k in ks}
    specs = {k: set() for k in names}
    for line in raw.splitlines():
        if "tok90R400_128ctaK" in names and line.split() == [
            "U", "tk90::tok90R400_128ctaK(tk90::R2TailParams)"
        ]:
            specs["tok90R400_128ctaK"].add("tok90R400_128ctaK")
            continue
        plain = re.fullmatch(r"\s*U (?:void )?(\w+)\(.*\)", line)
        if plain and plain[1] in PLAIN and plain[1] in names:
            specs[plain[1]].add(plain[1])
            continue
        m = re.fullmatch(r"\s*U void ((?:\w+::)*(\w+)<.+>)\((.*)\)", line)
        if not m or m[2] not in names:
            continue
        fun, k, params = m.groups()
        if k == "atomAttentionTmaK":
            require(params == "AtomAttTmaP", "Unexpected atom TMA parameters " + line)
            params = "const __grid_constant__ " + params
        elif names[k] not in ("atom", "diffusion"):
            require(re.fullmatch(r"\w+::\w+", params) is not None, "Unexpected parameter type " + line)
            params = "const __grid_constant__ " + params
        specs[k].add(f"template __global__ void {fun}({params});")
    return {k: sorted(v) for k, v in specs.items() if v}


def signature(line):
    if line in PLAIN:
        return line
    value = line.split("void ", 1)[1].split("(")[0].replace(" ", "")
    return re.sub(r"^(?:\w+::)+", "", value)


def binding_src(tags):
    require(len(tags) == len(set(tags)), "Duplicate initializer")
    return (
        "#include <cuda_runtime.h>\n"
        + "".join(f"extern cudaError_t qbuild_bind_{tag}(void*,void*,void*);\n" for tag in tags)
        + "cudaError_t qbuild_bind_all(void*a,void*b,void*c){\n"
        + "".join(" if(auto e=qbuild_bind_" + tag + "(a,b,c)) return e;\n" for tag in tags)
        + " return cudaSuccess;\n}\n"
    )


def cold_build(cache, tc, cold, active, threads):
    drv = cache / "driver"
    for name, src in cold.items():
        replace(drv / name, src)
    flags = tc.flags
    osrc = drv / "af3/src"
    commands = [
        ("driver", [tc.nvcc, *flags, "--split-compile", str(threads), "-c", str(osrc / "af3.cu")]),
        (
            "pair",
            [
                tc.nvcc,
                *[s for s in flags if not s.startswith("--static-global-template-stub")],
                "-c",
                str(osrc / "fp8pair.cu"),
            ],
        ),
        (
            "cpp",
            [
                tc.gxx,
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-c",
                str(drv / "cpp/featurise/standalone.cpp"),
            ],
        ),
    ]
    c = cache / "cold"
    c.mkdir(exist_ok=True)

    def emit(task):
        name, cmd = task
        dst = c / (name + ".o")
        elapsed = call(cmd + ["-o", str(dst)], c / (name + ".log"))
        log(f"{name} compiled in {elapsed:.2f} s")
        return str(dst.relative_to(cache)), sha(dst)

    with ThreadPoolExecutor(min(3, threads)) as pool:
        entries = dict(pool.map(emit, commands))
    specs = gather_specs(c / "driver.o", active)
    return entries, specs


def get(files, n):
    return files["af3/src/" + n + ".cuh"].decode()


def block(s, st, end="\n};"):
    a = s.index(st)
    return s[a : s.index(end, a) + len(end)] + "\n"


def trunk_launchers(c):
    """Reuse the split's runtime policy. Keep the old launcher on pre-C221 sources."""
    start = "template <int BIT, class... KA, class... A>\ninline void trunkPdlLaunch"
    src = "int trunkPdlMask();\n" + block(c, start + "(", "\n}")
    if "trunkPdlLaunchMask(" in c:
        require(c.count(start + "Mask(") == 1 and c.count("inline int trunkPdlMask(bool mode8, int n)") == 1,
                "Unrecognized masked trunk launch, use a matching full split")
        src += "int trunkPdlMask(bool, int);\n" + block(c, start + "Mask(", "\n}")
    return src


def flash_kernel_call(s, mode8, params="ps"):
    """Match only the direct bit-3 call using this dispatcher's precision and length."""
    if "trunkPdlLaunchMask" not in s:
        return r"trunkPdlLaunch<3>\(kernel, "
    mode = "true" if mode8 else "false"
    return r"trunkPdlLaunchMask<3>\(trunkPdlMask\(" + mode + r", " + params + r"\.n\), kernel, "


def flash_bs83_call(selector):
    return (r"auto kernel = streamRows8_4x3bsK<[^;\n]+>;\s+static LF_TLS bool ready = false;[^\n]*\n[^\n]*\n\s*"
            + flash_kernel_call(selector, True) + r"[^\n;]*?, dim3\(512\), \w+, ps\);")


def flash8_addition(s):
    """Recognize the optional 512-thread 4x3 kernel between the 4x4 body and its selector."""
    k = "streamRows8_4x3bsK"
    if k + "(" not in s:
        return s, "", "", []
    begin = span(s, "streamRows8_4x4K")[2]
    end = s.index("template <int LAST>\ninline void streamRows8_4x4(", begin)
    a, d, z = span(s, k)
    require(begin < a < d < z < end, "Unknown 8-bit 4x3 placement")
    guard = ""
    if "#if LF_FL90 && AF3_BS83" in s[d:z]:
        flag = r"(?m)^#ifndef AF3_BS83\n#define AF3_BS83 1[ \t]*(?://[^\n]*)?\n#endif\n"
        got = re.findall(flag, s[begin:a])
        require(len(got) == 1, "Missing default for AF3_BS83")
        guard = got[0]
    extra = s[begin:a].replace(guard, "") if guard else s[begin:a]
    require(not re.sub(r"(?m)//[^\n]*", "", extra + s[z:end]).strip(), "Unexpected 4x3 helpers")
    require(not re.search(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b", s[a:z]), "Unexpected directives in 4x3")
    stripped = s[:begin] + "\n\n" + s[end:]
    selector = block(stripped, "template <int LAST>\ninline void streamRows8_4x4(", "\n}")
    require("AF3_BS83" not in stripped.replace(selector, ""), "BS83 switch used outside flash8")
    require(k + "<" in selector and "__launch_bounds__(512, 1)" in s[a:d], "Missing BS83 entry")
    require(bool(guard) == ("#if AF3_BS83" in selector), "Inconsistent BS83 default")
    require(re.search(flash_bs83_call(selector), selector), "Check BS83 thread count")
    return stripped, guard + s[a:d].rstrip() + ";\n", guard, [k]


def flash_body_switches(s, k):
    """Keep the original 8- and 16-bit feature defaults above each sliced kernel."""
    if k == "streamRows8_4x3bsK":
        return flash8_addition(s)[2]
    if k == "streamRows8_4x4K":
        keys = ("AF3_BS8", "AF3_PREB_NEXT")
    elif k in ("streamRows16_4x2K", "streamRows16_4x3K", "streamRows16_4x4K"):
        keys = ("AF3_BS16",)
    else:
        return ""
    body = kernel(s, k)
    prefix = s[:span(s, k)[0]]
    out = ""
    if k == "streamRows8_4x4K" and re.search(r"\bHintTag\s*<", body):
        # C216's two bias-hint paths share a tag defined before the kernel template.
        tags = re.findall(r"(?m)^[ \t]*template <bool V> struct HintTag \{ static constexpr bool value = V; \};[ \t]*$", prefix)
        require(len(tags) == 1, "Expected one HintTag declaration before " + k)
        out += tags[0] + "\n"
    for key in keys:
        if not re.search(r"\b" + key + r"\b", body):
            continue
        definitions = re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef)[ \t]+" + key + r"\b.*", prefix)
        if not definitions:
            require(key != "AF3_BS16" or k != "streamRows16_4x2K",
                    "Missing AF3_BS16 guard above the 4x2 kernel")
            continue
        guard = r"(?m)^#ifndef " + key + r"\n#define " + key + r"[ \t]+[01][ \t]*(?://[^\n]*)?\n#endif\n"
        matches = re.findall(guard, prefix)
        require(len(matches) == len(definitions) == 1, "Unknown feature guard for " + key)
        out += matches[0]
    return out


def flash_device_block(s):
    """Keep inner feature switches in the flash helper section."""
    start = s.index("#define FL90_DEVI")
    directives = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b", re.M)
    depth = 0
    for directive in directives.finditer(s, start):
        op = directive[1]
        if op != "endif" and not depth:
            require(
                re.match(r"#[ \t]*if[ \t]+LF_FL90\b", s[directive.start():].lstrip()),
                "Unexpected flash helper guard",
            )
        depth += -1 if op == "endif" else 1
        require(depth >= 0, "Unmatched endif in flash helpers")
        if depth == 0:
            return s[start:directive.end()] + "\n"
    raise ValueError("Missing end of flash helper guard")


def zstream_header(files):
    key = "af3/src/zstream.cuh"
    if key not in files:
        return ""
    pat = r"(?m)^[ \t]*#ifndef[ \t]+AF3_Z_F16[ \t]*\n[ \t]*#define[ \t]+AF3_Z_F16[ \t]+([01])[ \t]*(?://[^\n]*)?\n[ \t]*#endif[ \t]*$"
    vals = {}
    for unit in ("af3/src/af3.cu", "af3/src/fp8pair.cu"):
        m = re.findall(pat, files[unit].decode())
        require(len(m) == 1, f"Missing or ambiguous AF3_Z_F16 default in {unit}")
        vals[unit] = m[0]
    require(len(set(vals.values())) == 1, f"Mismatched AF3_Z_F16 defaults: {vals}")
    val = next(iter(vals.values()))
    z = re.sub(r"(?m)^[ \t]*#pragma[ \t]+once[ \t]*\n?", "", files[key].decode())
    return f"#ifndef AF3_Z_F16\n#define AF3_Z_F16 {val}\n#endif\n" + z + "\n"


def pre(files):
    f = get(files, "flash90")
    c = get(files, "common")
    return (
        """#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <type_traits>
"""
        + zstream_header(files)
        + block(c, "#ifndef LF_TLS", "#endif")
        + block(
            c,
            c[c.rindex("#if ", 0, c.index("#define PDL_WAIT()")) : c.index("#define PDL_WAIT()")],
            "#endif",
        )
        + block(f, "namespace fl90 {", "#endif")
        + "extern __device__ unsigned LF_FL_PVOVF;\n}\n"
    )


def heads(files, n, s, k):
    if n == "diffusion":
        require(k == "adaLnOnlyW32K", "Unknown normalization kernel")
        ada = get(files, "atom")
        (eps,) = re.findall(r"(?m)^#define ADA_EPS [^\n]+", ada)
        return (
            pre(files)
            + eps
            + "\n"
            + block(get(files, "common"), "__device__ __forceinline__ float sigmH(", "\n}")
        )
    if n in ["denoisegemm90", "upswiglu90"]:
        ns, st = ("dgemm90", "MixP") if n == "denoisegemm90" else ("upsw90", "PParams")
        h = (
            pre(files)
            + s[
                s.index("namespace " + ns + " {") : s.index("template <int NW, int BN, int ST, int CTA_SM>")
            ]
            + block(s, "struct " + st + " {")
        )
        if n == "denoisegemm90" and "::sigmH(" in h:
            sig = block(get(files, "common"), "__device__ __forceinline__ float sigmH(", "\n}")
            h = h.replace("namespace dgemm90 {", sig + "namespace dgemm90 {", 1)
        if n == "upswiglu90" and k.startswith("upSwigluF16_"):
            # Extract the same SwiGLU defaults as the complete split, without its timing globals.
            h += s[s.index("#ifndef UPSW_OPT") : s.index("#ifdef UPSW_TIME")]
            if k == "upSwigluF16_Strip192_128WsPersistK":
                h += block(s, "struct UpStrip16P {")
            elif k == "upSwigluF16_Hyb192_256WsPersistK":
                h += block(s, "struct UpHybP {")
        if n == "upswiglu90" and k == "upSwiglu2WgK":
            h += s[s.index("#ifndef UPSW_OPT") : span(s, k)[0]]
        if n == "denoisegemm90" and k.startswith("mixOneWave"):
            h += (
                "#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n"
                + block(s, "template <int SD>\n__device__ __forceinline__ void wgmma_f16h_n160", "\n}")
                + "#endif\n"
            )
            h += block(s, ("struct MixOWSP {" if k == "mixOneWaveSplitK" else "struct MixOWP {"))
        return h
    p = get(files, "flash")
    f = get(files, "flash90")
    if k == "atomAttentionTmaK":
        ef = files["ef2/src/atomffn90.cuh"].decode()
        tri = files["ef2/src/triin90.cuh"].decode()
        h = heads(files, n, s, "atomAttentionMMA1WH2")
        h += block(tri, "#if defined(__CUDA_ARCH_FEAT_SM90_ALL)", "#endif")
        h += ef[ef.index("namespace affn90 {") : ef.index("__global__ void packAtomQkvWK")] + "}\n"
        return h + block(s, "struct AtomAttTmaP {")
    if n == "atom":
        return (
            pre(files)
            + block(p, "constexpr float LOG2E", ";")
            + p[
                p.index("__device__ __forceinline__ void mma16816(") : p.index(
                    "template <int D> __host__ __device__ constexpr int fa2Ldk"
                )
            ]
            + block(p, "__device__ __forceinline__ uint32_t ex2h2", "\n}")
        )
    h = (
        pre(files)
        + block(p, "constexpr float LOG2E", ";")
        + block(p, "__device__ __forceinline__ __half2 asH2", "\n}")
        + block(p, "__device__ __forceinline__ uint32_t ex2h2", "\n}")
    )
    h += (
        "namespace fl90 {\n"
        + block(f, "constexpr int BQ", "\n" + f.split("constexpr int BQ")[1].splitlines()[1])
        + block(f, "struct GateOut {")
        + block(f, "struct Params {")
        + flash_device_block(f)
    )
    if n == "flash90":
        if k == "flash90K":
            x = f.rindex("\ntemplate", 0, f.index("struct RBLay {")) + 1
            h += f[x : span(f, k)[0]]
        elif k == "flash90K_q6Fold":
            x = f.rindex("\ntemplate", 0, f.index("struct LayQ6Fold {")) + 1
            h += f[x : span(f, k)[0]]
        return h + flash_body_switches(f, k)
    if n == "tok90":
        t = s[s.index("namespace tk90 {") : s.index("inline CUtensorMapL2promotion tokL2pEnum")]
        # Shift selection belongs to the host. Device slices have no approximation state.
        if "inline float tokPv8Shift()" in t:
            t = t.replace(block(t, "inline float tokPv8Shift()", "\n}"), "")
        t = re.sub(r"(?m)^inline LF_TLS .*", "", t)
        t = re.sub(
            "(?m)^__device__ (unsigned|int) (TOK_S192_OVF_\\w+) = [^;]*;", r"extern __device__ \1 \2;", t
        )
        t += "\n".join(
            y.split("#endif", 1)[0] + "#endif"
            for y in re.findall(r"(?ms)^#if LF_FL90\n.*?^#endif", s)
            if "FL90_DEVI" in y and y not in t and s.index(y) < s.index("tok90R2SingleK")
        )
        t += "\n" + block(s, "struct Cfg6 {", "#endif")
        t += (
            "\n"
            + block(s, "static constexpr int VT_RAW", "#endif")
            + block(s, "struct Lay6WgVT {")
            + block(s, "struct Lay5WgVT {")
        )
        if k == "tok90R4_128ctaK":
            if "struct LayR4_128T {" in s:
                first = s.rindex("\ntemplate", 0, s.index("struct LayR4_128T {")) + 1
                last = span(s, k)[0]
                require(
                    "using LayR4_128 = LayR4_128T<false>;" in s[first:last]
                    and "__global__" not in s[first:last],
                    "Unsupported R4 layout",
                )
                t += s[first:last]
            else:
                t += block(s, "struct LayR4_128 {")
        if k == "tok90_7wg600K":
            t += block(s, "struct WgRole7 {", "#endif") + block(s, "struct Lay7Wg {")
        if k == "tok90_6wgK":
            t += block(s, "struct Lay6Wg {")
        if k == "tok90R4OneWaveK":
            t += block(s, "struct LayR4W {")
        if k == "tok90_7wg600_pv8tK":
            t += block(s, "struct WgRole7 {", "#endif") + block(s, "struct Lay7WgVT {")
        if k == "tok90R3_pv8tK":
            t += (
                block(s, "struct LayR3W {")
                + block(s, "struct R3VtParams : R2TailParams {")
                + block(s, "struct LayR3VT {")
            )
        return h + "}\n" + t
    raise ValueError(n)


def kernel(s, k):
    a, b, c = span(s, k)
    return s[a:c] + "\n"


BINDER = """
struct QbuildFlags { unsigned *flag, *mask; int *peak; };
static __constant__ QbuildFlags qb_ptr;
cudaError_t qbuild_bind_ID(void* a, void* b, void* c) {
 QbuildFlags src{static_cast<unsigned*>(a),static_cast<unsigned*>(b),static_cast<int*>(c)};
 return cudaMemcpyToSymbol(qb_ptr, &src, sizeof(src));
}
"""


def wire(s, tag):
    for sym, member in [
        ("LF_FL_PVOVF", "flag"),
        ("TOK_S192_OVF_MAX", "peak"),
        ("TOK_S192_OVF_MASK", "mask"),
    ]:
        s = re.sub(r"(?m)^extern __device__ (?:unsigned|int) " + sym + r";", "", s)
        s = re.sub(r"&(?:fl90::|tk90::)?" + sym + r"\b", "qb_ptr." + member, s)
        if re.search(r"\b" + sym + r"\b", re.sub(r"//.*", "", s)):
            raise ValueError("unsupported access " + sym)
    if "qb_ptr." not in s:
        return s, False
    return s.replace(
        "#include <cuda_runtime.h>\n", "#include <cuda_runtime.h>\n" + BINDER.replace("ID", tag)
    ), True


UP_EXTRA = "upSwigluE8ZeroYPersistK"
UP_SHIM = """
cudaStream_t qbuild_stream() { return STREAM; }
bool qbuild_pdl_on() { return pdlOn(); }
bool qbuild_pdl_now() { return pdlNow(); }
void qbuild_check(cudaError_t result) { CK(result); }
void qbuild_map(CUtensorMap* m, const void* p, int r, int c, int br, int bc) {
  upsw90::makeMap2D128(m, p, r, c, br, bc);
}
"""


def up_wres_decl(s):
    # This kernel stays in the driver, outside the editable families.
    if "upSwigluE8WResK(" not in s:
        return ""
    start, body, _ = span(s, "upSwigluE8WResK")
    return s[start:body].rstrip() + ";\n"


def hacc8_host(files):
    """Share the driver's approximation state and both CUDA symbol lookups."""
    up = get(files, "upswiglu90")
    if "inline bool diffHacc8Active(" not in up:
        return ""
    src = """
namespace fl90 {
extern LF_TLS bool PV_HACC_OFF, PV_HACC_HOLD, PV_HACC_USED;
unsigned* pvOvfPtr();
unsigned* diffHacc8OvfPtr();
}
namespace lfmath { extern LF_TLS int APPROX_MODE; }
"""
    src += level2_guard(get(files, "common")) + "namespace tri90 {\n"
    for decl in ("int diffHacc8MinM(", "bool diffHacc8Active(", "unsigned diffHacc8ForceMask("):
        src += block(up, "inline " + decl, "\n}")
    return src + "}\n"


def upsplit(files, cold, active):
    """Isolate a small host policy and its matching launcher as a unit."""
    file = "af3/src/upswiglu90.cuh"
    s = get(files, "upswiglu90")
    base = cold[file].decode()
    common = get(files, "common")
    if UP_EXTRA not in active["upswiglu90"]:
        active["upswiglu90"].append(UP_EXTRA)
        base = trim(base, [UP_EXTRA])
    lo = base.index("inline bool ow128On(")
    p = base.index("inline int packMode8(", lo)
    p_end = base.index("\n}", p) + 2
    policy = base[lo:p_end]
    launch = block(base, "inline void launchCtE8(", "\n}").rstrip()
    for name in ("inline int packMode8(", "inline void launchCtE8("):
        require(base.count(name) == 1, "Unknown up launcher shape")
    for target, chunk in [("inline int packMode8(", policy), ("inline void launchCtE8(", launch)]:
        decl = chunk[chunk.index(target) :].split("{", 1)[0].strip().removeprefix("inline ") + ";"
        base = base.replace(chunk, decl)
    # The 128x256 launcher stays in the driver and calls the lifted planner.
    mix = "inline int up8MixPlan("
    if mix in policy:
        proto = policy[policy.index(mix):].split("{", 1)[0].strip().removeprefix("inline ")
        base = base.replace("int packMode8(", proto + ";\nint packMode8(", 1)
        policy = policy.replace(mix, "int up8MixPlan(", 1)
    cold[file] = base.encode()
    target = "af3/src/af3.cu"
    drv = cold[target].decode()
    require(drv.count(HOOK) == 1, "Missing driver binding")
    shim = UP_SHIM
    hacc = hacc8_host(files)
    if hacc:
        # Unlike a split build, the cold driver can inline every getter call.
        # Keep symbol lookup and its per-thread cache in the owning TU.
        for name in ("pvOvfPtr", "diffHacc8OvfPtr"):
            call = f"fl90::{name}()"
            require(launch.count(call) == 1, f"Unknown UP call to {name}")
            shim += f"namespace fl90 {{ unsigned* qbuild_{name}() {{ return {name}(); }} }}\n"
            hacc = hacc.replace(f"{name}();", f"qbuild_{name}();")
            launch = launch.replace(call, f"fl90::qbuild_{name}()")
    if "upSwigluE8WResK<true>" in launch:
        # Lifting its only caller would lose these two driver-owned CUDA stubs.
        for arg in ("false", "true"):
            shim += f"template __global__ void upsw90::upSwigluE8WResK<{arg}>(const __grid_constant__ upsw90::PParams);\n"
    cold[target] = drv.replace(HOOK, shim + HOOK).encode()
    wrappers = """
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <utility>
extern cudaStream_t qbuild_stream();
extern bool qbuild_pdl_on();
extern bool qbuild_pdl_now();
extern void qbuild_check(cudaError_t);
extern void qbuild_map(CUtensorMap*,const void*,int,int,int,int);
#define CK(x) do { qbuild_check(x); } while(0)
#define STREAM qbuild_stream()
#define pdlOn qbuild_pdl_on
#define pdlNow qbuild_pdl_now
#define makeMap2D128 qbuild_map
#define pdlLaunch qbuild_pdl_launch
"""
    wrappers += block(common, "#ifndef LF_TLS", "#endif")
    wrappers += block(common, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    wrappers += hacc
    wrappers += "\nnamespace upsw90 {\n"
    wrappers += block(s, "struct PParams {")
    wrappers += up_wres_decl(s)
    wrappers += block(s, "#ifndef UPSW_OPT", "#endif")
    wrappers += block(s, "inline bool perm32On(", "\n}")
    wrappers += block(s, "inline bool use2Wg8(", "\n}")
    for name in ["upSwigluE8ZeroYK", UP_EXTRA]:
        start, body, _ = span(s, name)
        wrappers += s[start:body].rstrip() + ";\n"
    wrappers += policy.replace("inline int packMode8(", "int packMode8(") + "\n"
    wrappers += launch.replace("inline void launchCtE8(", "void launchCtE8(") + "\n}\n"
    return wrappers


def lift_up_launch(cache, tc, src, active, meta, initial, focus):
    cache_dir = cache / "launcher"
    cache_dir.mkdir(exist_ok=True)
    key = digest(src)
    name = "launcher/" + key + ".o"
    target = cache / name
    time_s = 0.0
    if initial:
        meta["launcher"] = {"baseline": key, "objects": {}}
    info = meta["launcher"]
    require(
        not focus or key == info["baseline"], "A host policy edit needs a complete build without --focus"
    )
    if not ready_file(target, info["objects"].get(key)):
        tmp = target.with_suffix(".tmp.o")
        replace(target.with_suffix(".cu"), src)
        time_s = call(
            [tc.nvcc, *tc.flags, "-c", str(target.with_suffix(".cu")), "-o", str(tmp)],
            target.with_suffix(".log"),
        )
        os.replace(tmp, target)
        info["objects"][key] = sha(target)
        log(f"UP host policy rebuilt in {time_s:.3f} s")
    merged = dict(meta["specs"])
    for k, specs in gather_specs(target, active).items():
        require(k in ("upSwigluE8ZeroYK", UP_EXTRA), "Unsupported UP launcher dependency " + k)
        merged[k] = sorted(set(merged.get(k, [])) | set(specs))
    return {**meta["core_objects"], name: info["objects"][key]}, merged, time_s


def affn_header(files, n, s, k):
    """Reproduce the atom FFN, QKV and fused FFN/QKV compilation environment."""
    ef = files["ef2/src/atomffn90.cuh"].decode()
    tri = files["ef2/src/triin90.cuh"].decode()
    preamble = pre(files) + block(tri, "#if defined(__CUDA_ARCH_FEAT_SM90_ALL)", "#endif")
    require("#define LF_TRI90 1" in preamble, "Missing atom compilation guard")
    a = ef.index("namespace affn90 {")
    h = ef[a : ef.index("__global__ void packAtomQkvWK", a)]
    require(h.count("#endif") == 1 and h.count("namespace") == 1, "Not the expected atom helper layout")
    x = s.index("namespace affn90 {") + len("namespace affn90 {")
    fused = ""
    if k in ("atomFfnQkv90LnK", "atomFfnQkv90Ln2K"):
        begin, brace, _ = span(s, k)
        if k == "atomFfnQkv90LnK":
            params, bounds = ("bool ACT16_IN",), "384, 1"
        else:
            # C289 adds an optional output format to the two-block specialization.
            params = ("bool ACT16_IN, bool E8", "bool ACT16_IN, bool E8, bool OUT8 = false")
            bounds = "256, 2"
        decl = f"__global__ void __launch_bounds__({bounds}) {k}(const __grid_constant__ LnQParams p)"
        require(s[begin:brace].strip() in {f"template <{p}>\n{decl}" for p in params},
                "Unexpected fused atom FFN/QKV signature")
        record = "struct LnQParams : LnParams {"
        require(s.count(record) == 1 and x < s.index(record) < begin, "Ambiguous fused atom parameters")
        fused = block(s, record)
    extra = {
        "atomFfnQkv90Ln2K": "Ln2Lay",
        "atomFfn90Ln2K": "Ln2Lay",
        "atomQkv90Ln2K": "Q2Lay",
        "atomFfn90Ln2EK": "Ln2Lay",
        "atomFfn90Ln2XK": "Ln2Lay",
    }.get(k)
    declarations = s[x : s.index("__global__ void packAtomQkv4WK", x)]
    out = preamble + h + declarations + fused
    if extra:
        out += block(s, "struct " + extra + " {")
        if "void mmaQ128(" in s:
            # The helper definitions can straddle the weight packer. If the
            # original preamble contains one already, keep its original order.
            for label in (
                "template <int SD>\n__device__ __forceinline__ void mmaQ128(",
                "__device__ __forceinline__ uint64_t desc64q(",
                "__device__ __forceinline__ uint32_t pack2q(",
            ):
                require(s.count(label) == 1, "Missing or ambiguous atom helper " + label)
                helper = block(s, label, "\n}")
                if label in declarations:
                    require(helper in declarations, "Partial atom helper " + label)
                else:
                    out += helper
                require(out.count(label) == 1, "Duplicate atom helper " + label)
    return out


def grid_headers(files, n, s, k):
    """Dependencies of two fused projection kernels, without the host dispatch."""
    tr = get(files, "trans90")
    gin = get(files, "gin90")
    go = get(files, "gout90")
    to = get(files, "tout90")

    def section(x, label, until):
        start = x.index(label)
        return x[start : x.index(until, start)]

    def cond(x, label, step="#endif"):
        return block(x, label, step)

    h = (
        pre(files)
        + block(get(files, "flash"), "constexpr float LOG2E", ";")
        + "#include <cuda/annotated_ptr>\n"
    )
    if n in ("goutggin90", "tout90") and "kvRndConst<" in s:
        h += block(get(files, "common"), "template <int T>\n__device__ __forceinline__ uint32_t kvRndConst(", "\n}")
    h += section(tr, "namespace tr90 {", "#if LF_TR90") + cond(tr, "#if LF_TR90") + "}\n"
    h += section(gin, "namespace gin90 {", "#if LF_GIN90") + cond(gin, "#if LF_GIN90") + "}\n"
    if n == "tin90":
        return h + "#include <cuda_fp8.h>\n" + s[s.index("#ifndef OPUS_PF_TMAPS"):span(s,k)[0]]
    h += section(to, "#ifndef OPUS_PF_TMAPS", "namespace tout90 {")
    h += section(go, "namespace gout90 {", "struct Params {")
    h += cond(go, "#if LF_GIN90\ntemplate <int OFF>\nTR90_DEVI void mma64e8(")
    if n == "goutggin90":
        return h + s[s.index(gg_layout(s)) : span(s, k)[0]]
    h += "}\n" + section(to, "namespace tout90 {", "template <int R, int NST> struct Lay {")
    h += cond(to, "#if LF_GIN90\n__device__ __forceinline__ uint32_t e8x2t")
    if k in ("toutgTin90K8", "toutgTin90K8H"):
        h += s[s.index("struct LayTG {") : span(s, "toutGin90K")[0]]
        return h + s[s.index("struct LayTT8 {") : span(s, "toutgTin90K8")[0]]
    h += s[s.index("struct LayTG {") : span(s, k)[0]]
    return h


GT_KERNELS = ("goutTrans3F16K", "goutTrans3K")
GT_LAUNCHER = "_ZN6gout9012runGateTransEPK6__halfS2_PKfPfimmb"


def projection_headers(files, name, src, kernel_name):
    """Use exactly the layout and device helpers from the selected tree."""
    other = get(files, "goutggin90")
    h = grid_headers(files, "goutggin90", other, "goutgGin90K")
    h = h[:h.index(gg_layout(other))]
    flash = get(files, "flash90")
    anchor = "extern __device__ unsigned LF_FL_PVOVF;"
    require(h.count(anchor) == 1, "Missing projection overflow declaration")
    h = h.replace(
        anchor,
        anchor + "\n" + block(flash, "#define FL90_DEVI ", "\n")
        + block(flash, "FL90_DEVI uint32_t expCarry2(", "\n"),
    )
    h += src[src.index("struct ParamsT {"):src.index("#if LF_GIN90\ntemplate <int OFF>\nTR90_DEVI void mma64e8(")]
    h += src[src.index("struct LayT3 {"):span(src, "goutTrans3K")[0]]
    if kernel_name == "goutTrans3F16K":
        gap = src[span(src, "goutTrans3K")[2]:span(src, kernel_name)[0]]
        gap = re.sub(r"//.*", "", gap)
        # The fused 8-bit Tin kernel can sit between the two gate projections.
        if "goutTrans3TinE8K(" in gap:
            start, _, end = span(gap, "goutTrans3TinE8K")
            gap = gap[:start] + gap[end:]
        require(not gap.strip(), "Unexpected helpers in the 16-bit kernel preamble")
    return h


FLASH_LAUNCHER = re.compile(
    r"^(?:_Z(?:Z+)?N4fl90(?:13mixedQueriesN|12shortBias200|10oddQueries|4runR)I"
    r"|_ZN4fl9015launchQ6FoldCl2ILi2ELi[45]EEEbRKNS_6ParamsEj$"
    r"|_ZN4fl9015fl90Hacc16Cl2OkEi$)"
)


def flash_pinned_stubs(p0, specs):
    """Add the 32-channel short flash kernels anchored to the main overflow flag."""
    raw = capture(["nm", "--defined-only", str(p0)])
    names = re.findall(r"(?m)^[0-9a-f]+ W (_ZN4fl908flash90KI\w+)$", raw)
    require(names and len(names) <= 1024, "No supported flash90K weak stubs in this split")
    out = {}
    for symbol, row in zip(names, capture(["c++filt", *names]).splitlines()):
        mat = re.fullmatch(r"void fl90::flash90K<([\w, -]+)>\(fl90::Params\)", row)
        if not mat:
            continue
        args = mat[1].split(", ")
        if (len(args) not in {25, 26} or (len(args) == 26 and args[25] not in {"true", "false"})
                or args[0] != "4" or args[1] not in {"3", "4"}
                or args[2:5] != ["__half", "1", "32"]
                or args[12] not in {"4", "8", "10", "14", "18"} or args[23] not in {"24", "25"}):
            continue
        require(all(re.fullmatch(r"(?:true|false|__half|\d+)", t) for t in args),
                "Unsupported flash90K arguments")
        line = f"template __global__ void fl90::flash90K<{mat[1]}>(const __grid_constant__ fl90::Params);"
        require(line not in specs.get("flash90K", []) and signature(line) not in out,
                "Ambiguous split wrapper " + row)
        specs.setdefault("flash90K", []).append(line)
        out[signature(line)] = symbol
    for nst in (4, 5):
        symbol = f"_ZN4fl9015flash90K_q6FoldILi2ELi{nst}EEEvNS_6ParamsE"
        if not re.search(r"(?m)^[0-9a-f]+ W " + symbol + "$", raw):
            continue
        line = f"template __global__ void fl90::flash90K_q6Fold<2, {nst}>(const __grid_constant__ fl90::Params);"
        require(line not in specs.get("flash90K_q6Fold", []) and signature(line) not in out,
                "Ambiguous split wrapper " + symbol)
        specs.setdefault("flash90K_q6Fold", []).append(line)
        out[signature(line)] = symbol
    require(out, "No short-precision flash90K wrappers found")
    return out


def route_gt_calls(wd, main, externals, resident, output, flash=False):
    """Retarget references in the host launch function of a private, unlinked object.

    A kernel compiled into p0 owns the old device flag, registration and stub.
    All three must stay together. ld -r declares the replacement externals.
    Only the caller's RELA entries may change. The final linked references
    and complete module inventory are checked separately.
    """
    import struct

    args = ["objcopy"]
    for sym, dst in externals.items():
        args.extend(["--redefine-sym", sym + "=" + dst])
    relink = wd / "gt-source.o"
    call([*args, str(main), str(relink)], wd / "gt-source.log")
    if not resident:
        os.replace(relink, output)
        return
    require(shutil.which("ld"), "A native linker is required for resident gate kernels")
    targets = [a for name in sorted(resident.values()) for a in ("-u", name)]
    raw = wd / "gt-declared.o"
    call(["ld", "-r", *targets, str(relink), "-o", str(raw)], wd / "gt-declared.log")
    data = bytearray(raw.read_bytes())
    # Parse only ELF64 little-endian relocatable objects from a local split.
    require(
        data[:7] == b"\x7fELF\x02\x01\x01" and struct.unpack_from("<H", data, 16)[0] == 1,
        "Expected an ELF64 little-endian host object",
    )
    machine = struct.unpack_from("<H", data, 18)[0]
    require(machine in (62, 183), "Unsupported host ISA")
    shoff = struct.unpack_from("<Q", data, 40)[0]
    size, count, names = struct.unpack_from("<HHH", data, 58)
    require(
        size == 64 and 0 < names < count and shoff + size*count <= len(data),
        "Unsupported host section table",
    )
    table = [struct.unpack_from("<IIQQQQIIQQ", data, shoff+size*i) for i in range(count)]
    def strings(index):
        sec = table[index]
        require(sec[1] == 3 and sec[4]+sec[5] <= len(data), "Missing host string table")
        return data[sec[4]:sec[4]+sec[5]]

    names = strings(names)
    def name(index):
        j = table[index][0]
        return bytes(names[j:names.index(0,j)])
    def launcher(i):
        if not flash:
            return name(i) == b".text." + GT_LAUNCHER.encode()
        nm = name(i).decode("ascii", "replace")
        return nm.startswith(".text.") and bool(FLASH_LAUNCHER.match(nm[6:]))

    sections = [v for i,v in enumerate(table) if v[1] == 4 and 0 < v[7] < count and launcher(v[7])
                and name(i) == b".rela"+name(v[7])]
    require(len(sections) >= 1 if flash else len(sections) == 1, "Missing a distinct launcher in this build")
    for rel in sections:
        require(
            rel[9] == 24 and rel[5] % 24 == 0 and rel[4]+rel[5] <= len(data)
            and rel[6] == sections[0][6] and 0 < rel[6] < count and table[rel[7]][2] & 4,
            "Unsupported launcher references",
        )
    symbols = table[rel[6]]
    require(
        symbols[1] == 2 and symbols[9] == 24 and symbols[5] % 24 == 0
        and symbols[4]+symbols[5] <= len(data), "Unexpected host symbol table",
    )
    text = strings(symbols[6])
    needed = {n.encode() for n in list(resident)+list(resident.values())}
    entry = {}
    for i in range(symbols[5]//24):
        j, kind, _, section = struct.unpack_from("<IBBH", data, symbols[4] + i*24)
        if not text.startswith(b"_ZN4fl90" if flash else b"_ZN6gout90", j):
            continue
        sym = bytes(text[j:text.index(0,j)])
        if sym not in needed:
            continue
        k = sym.decode()
        require(k not in entry, "Ambiguous kernel stub")
        if k in resident:
            require(
                kind == 0x22 and 0 < section < count and name(section) == b".text."+sym,
                "Expected a weak in-driver launch wrapper",
            )
        else:
            require(section == 0 and kind == 0x10, "Expected an external replacement")
        entry[k] = i
    require(len(entry) == len(needed), "Kernel launch wrapper absent from split")
    requested = {entry[k]:entry[v] for k,v in resident.items()}
    changed = {i:0 for i in requested}
    for rel in sections:
        for pos in range(rel[4], rel[4]+rel[5], 24):
            offset, op, idx, addend = struct.unpack_from("<QIIq", data, pos)
            if idx in requested:
                require(offset < table[rel[7]][5], "Invalid host relocation offset")
                if machine == 62:
                    require(op in (2,4,9,41,42) and addend == -4, "Unknown x86-64 kernel address")
                else:
                    require(op in (275,277,283,311,312) and addend == 0, "Unknown AArch64 kernel address")
                struct.pack_into("<I", data, pos+12, requested[idx])
                changed[idx] += 1
    require(all(changed.values()), "Missing host-side kernel address")
    replace(output, bytes(data))


def gt_pinned_stubs(p0, specs):
    """List the weak launch wrappers for the variants owned by the main CUDA module."""
    raw = capture(["nm", "--defined-only", str(p0)])
    names = [m[1] for m in re.finditer(r"(?m)^[0-9a-f]+ W (_ZN6gout90(?:14goutTrans3F16K|11goutTrans3K)I\w+)$", raw)]
    if not names or (" W " + GT_LAUNCHER + "\n") not in raw:
        return {}
    out = {}
    for symbol, row in zip(names, capture(["c++filt", *names]).splitlines()):
        f = re.fullmatch(r"void gout90::(goutTrans3F16K|goutTrans3K)<(gout90::ParamsTE?)((?:, (?:true|false))+?)>\((gout90::ParamsTE?)\)", row)
        if not f or f[2] != f[4]:
            continue
        k, pt, args, _ = f.groups()
        line = f"template __global__ void gout90::{k}<{pt}{args}>(const __grid_constant__ {pt});"
        require(line not in specs.get(k, []) and signature(line) not in out, "Ambiguous split wrapper " + row)
        specs.setdefault(k, []).append(line)
        out[signature(line)] = symbol
    return out


def body_jobs(files, active, specs):
    groups = {}
    for n, ks in active.items():
        s = get(files, n)
        for k in ks:
            spec = specs.get(k, [])
            if not spec:
                continue
            prefix = (
                affn_header
                if n == "atomffn90ln"
                else projection_headers
                if n == "gout90"
                else grid_headers
                if n in ("goutggin90", "tout90", "tin90")
                else heads
            )
            if n == "tok90" or k in ("streamRows16_D16_4x3K", "streamRows16_D16_4x4K"):
                prefix = variant_headers
            code = prefix(files, n, s, k) + kernel(s, k) + ("}\n" if n not in ("atom", "diffusion") else "")
            placeholder = "__QBUILD_BIND_TOKEN__"
            require(placeholder not in code, "Reserved qbuild identifier")
            code, wired = wire(code, placeholder)
            for z in spec:
                tag = digest(z)[:20]
                src = (code.replace(placeholder, tag) if wired else code) + ("" if k in PLAIN else z) + "\n"
                label = signature(z)
                require(label not in groups, f"Duplicate variant {label}")
                groups[label] = (src, tag if wired else "")
    return groups


def profile_variants(baseline, paths):
    """Read the explicit template labels from existing per-kernel time logs."""
    known = {k.split("<")[0] for k in baseline}
    chosen = set()
    pattern = re.compile(
        r"^[ \t]*\d+(?:\.\d+)?[ \t]+ms[ \t]+\d+(?:\.\d+)?%[ \t]+[0-9,]+[ \t]+(?:void[ \t]+)?(?:\w+::)*(\w+(?:<[ \w,:+-]+>)?)(?:\([^()\n]*\))?[ \t]*$",
        re.M,
    )
    for path in paths:
        require(
            path.is_file() and 0 < path.stat().st_size <= 32 * 1024 * 1024,
            "Expected a text timing log of at most 32 MiB",
        )
        text = path.read_text(encoding="utf-8", errors="replace")
        present = set()
        for token in pattern.findall(text):
            label = token.replace(" ", "")
            family = label.split("<")[0]
            if family not in known:
                continue
            require(label in baseline, "Profile and cache disagree on " + label)
            present.add(label)
        require(present, "No recognized active template labels in " + str(path))
        chosen.update(present)
    return sorted(chosen)


def query(items, requested):
    selected = set()
    for raw in requested:
        rule = raw.replace(" ", "")
        pick = {x for x in items if x == rule or x.split("<")[0] == rule}
        require(pick, "No such active family or specialization: " + raw)
        selected.update(pick)
    return selected


def describe(meta, selected):
    for label in sorted(selected):
        print(label)
    print(
        f"{len(selected)} active specializations. For individual variants, quote the name including the angle brackets."
    )


def guard_cache(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = path.lstat()
    require(
        stat.S_ISDIR(s.st_mode)
        and not path.is_symlink()
        and s.st_uid == os.getuid()
        and not (s.st_mode & 0o077),
        f"Use a private cache owned by you with mode 0700: {path}",
    )
    fd = os.open(path / "qbuild.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f"Another build is using {path}")
    return fd


def ready_file(path, expected):
    return path.is_file() and not path.is_symlink() and sha(path) == expected


def link_objects(cache, tc, objects, cold_files, out):
    link = cache / (out + ".linking")
    args = [
        tc.nvcc,
        *ARCH,
        *[str(cache / item) for item in cold_files],
        *[str(item) for item in objects],
        "-lcublas",
        "-lcublasLt",
        "-ldl",
        "-o",
        str(link),
    ]
    dt = call(args, cache / (out + ".link.log"))
    return link, dt


def split_toolkit_check(tc, main):
    """Check the CUDA major.minor in the compiled driver before rebuilding a kernel."""
    version = re.search(r"\brelease (\d+\.\d+)\b", capture([tc.nvcc, "--version"]))
    require(version, "Cannot identify nvcc release at " + tc.nvcc)
    # The first cubin header comes before a very large ELF dump. Keep the read bounded.
    with sp.Popen(["cuobjdump", "-elf", str(main)], stdout=sp.PIPE, stderr=sp.STDOUT) as proc:
        try:
            prefix = proc.stdout.read(4096).decode("utf-8", "replace")
        finally:
            if proc.poll() is None:
                proc.kill()
    base = re.search(r"\btoolkit\s*=\s*(\d+\.\d+)\b", prefix)
    if base:
        require(
            base[1] == version[1],
            f"CUDA toolkit mismatch. Split p0.o uses {base[1]}, {tc.nvcc} uses {version[1]}. "
            "Put the split's CUDA bin directory first in PATH. CUtensorMap alignment can change.",
        )
    else:
        # Some older cuobjdump releases omit the toolkit field. Compare each parameter bank too.
        log("No toolkit field in the split header. Checking matching kernel parameter banks.")
    return {"split": base[1] if base else None, "nvcc": version[1], "compiler": tc.nvcc}


def check_parameter_bank(label, old, new):
    # resource_values keeps the named parameter bank at offset 4.
    if old is None:
        return
    require(len(old) >= 5 and len(new) >= 5, "Missing parameter bank size for " + label)
    require(
        old[4] == new[4],
        f"{label} launch ABI mismatch. CONSTANT[0] changed {old[4]} -> {new[4]} bytes. "
        "Check the split's CUDA version, headers and kernel parameter layout.",
    )


def resource_values(line):
    # cuobjdump may print e.g. CONSTANT[2]:12 before CONSTANT[0]:1408.
    # Place the five fields used by the ABI / resource checks first, preserving
    # every other field for the object-to-executable consistency check.
    fields = re.findall(r"(\S+?):(\d+)(?=\s|$)", line)
    values = dict(fields)
    keys = ("REG", "STACK", "SHARED", "LOCAL", "CONSTANT[0]")
    require(
        len(fields) == len(values) == len(line.split()) and all(k in values for k in keys),
        "Incomplete or ambiguous cuobjdump resource row: " + line[:240],
    )
    return tuple(int(values[k]) for k in keys) + tuple(int(v) for k, v in fields if k not in keys)


def resource_table(path):
    text = capture(["cuobjdump", "-res-usage", str(path)])
    return {
        k: resource_values(v)
        for k, v in re.findall(r"Function ([^:\s]+):\s+([^\n]+)", text)
    }


def inspect_linked(exe, objects, expected, bound):
    rows = resource_table(exe)
    found = {}
    for path in objects:
        for k, res in resource_table(path).items():
            if k.startswith("_Z") and any(n in k for n in expected):
                require(k not in found, "Duplicate active kernel " + k)
                require(rows.get(k) == res, "Linked kernel missing or changed: " + k)
                found[k] = res
    require(len(found) == sum(expected.values()), "Wrong linked kernel count")
    symbols = capture(["cuobjdump", "-symbols", str(exe)])
    count = sum("STT_OBJECT" in x and "qb_ptr" in x for x in symbols.splitlines())
    require(count == bound, f"Expected {bound} flag pointer tables, saw {count}")
    for flag in ("LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"):
        hits = [x for x in symbols.splitlines() if "STT_OBJECT" in x and flag in x]
        require(len(hits) == 1, f"{flag} must have one definition, found {len(hits)}")
    log(f"Checked {len(found)} linked kernels and a single definition of each overflow flag")


def build(args):
    cache = args.cache.expanduser().absolute()
    src = args.src.expanduser().resolve()
    require(
        not any(
            (src / p) == cache or (src / p) in cache.parents
            for p in ("af3/src", "af2/src", "ef2/src", "plm", "cpp")
        ),
        "Keep the cache outside source subtrees",
    )
    lock = guard_cache(cache)
    meta_path = cache / "qbuild.json"
    if args.init:
        require(
            not any(p.name != "qbuild.lock" for p in cache.iterdir()),
            "Initialize into an empty cache directory. Existing files are left untouched.",
        )
        require(
            not args.list and not args.focus and not args.from_profile,
            "Prime all variants on the initial build",
        )
    else:
        require(meta_path.is_file() and not meta_path.is_symlink(), "New cache needs --init")
        meta = json.loads(meta_path.read_text())
        if args.from_profile:
            require(not args.focus, "Choose --focus or --from-profile, not both")
            args.focus = profile_variants(meta["baseline"], args.from_profile)
            log("Profile selection is limited to the specializations reported in the supplied logs.")
        if args.list:
            items = meta["baseline"]
            describe(meta, query(items, args.focus) if args.focus else items)
            return
    tc = Toolchain.detect()
    inp = snapshot(src)
    cold, active = split(inp)
    if args.init:
        lift = args.up_launcher
    else:
        lift = "launcher" in meta
        require(not args.up_launcher or lift, "--up-launcher must be set on the initial build.")
    dispatch = upsplit(inp, cold, active) if lift else ""
    core_id = fp(cold)
    if args.init:
        log(
            "Building cached driver, supporting objects and all active specializations. This is the slow first build."
        )
        cold_files, specs = cold_build(cache, tc, cold, active, args.jobs)
        meta = {
            "version": REV,
            "cold": core_id,
            "toolchain": tc.identity,
            "core_objects": cold_files,
            "specs": specs,
            "built": {},
            "files": {n: digest(b) for n, b in cold.items()},
        }
    else:
        require(
            meta["version"] == REV and tc.identity == meta["toolchain"],
            "Toolchain or cache version changed. Start --init in a new directory.",
        )
        if core_id != meta["cold"]:
            changed = [
                n
                for n in set(meta["files"]) | set(cold)
                if n not in cold or meta["files"].get(n) != digest(cold[n])
            ]
            raise ValueError(
                "Change outside supported kernel bodies: "
                + ", ".join(sorted(changed)[:6])
                + ". Start --init in a new cache."
            )
        cold_files, specs = meta["core_objects"], meta["specs"]
        for name, expected in cold_files.items():
            require(
                ready_file(cache / name, expected),
                f"Cached object {name} has changed or is missing. Use a new cache.",
            )
    host_s = 0.0
    if lift:
        cold_files, specs, host_s = lift_up_launch(cache, tc, dispatch, active, meta, args.init, args.focus)
    require(specs, "No references to supported kernels in cached objects")
    groups = body_jobs(inp, active, specs)
    inputs = {label: digest(val[0]) for label, val in groups.items()}
    if args.init:
        meta["baseline"] = inputs
        meta["families"] = {k: digest(kernel(get(inp, n), k)) for n, ks in active.items() for k in ks}
    require(
        (lift and not args.focus) or set(inputs) == set(meta["baseline"]), "Active template set changed"
    )
    for n, ks in active.items():
        for k in ks:
            require(
                k in specs or meta["families"][k] == digest(kernel(get(inp, n), k)),
                f"{k} has no active instantiation in this driver",
            )
    chosen = query(inputs, args.focus) if args.focus else set(inputs)
    skipped = [k for k in inputs if k not in chosen and inputs[k] != meta["baseline"][k]]
    if args.from_profile:
        changed = {k.split("<")[0] for k in inputs if inputs[k] != meta["baseline"][k]}
        uncovered = changed - {k.split("<")[0] for k in chosen}
        require(not uncovered, "Logs do not cover the changed families: " + ", ".join(sorted(uncovered)))
    if skipped:
        require(
            any(inputs[k] != meta["baseline"][k] for k in chosen),
            "None of the selected variants changed. Refusing an unchanged focus build.",
        )
        msg = ", ".join(sorted({k.split("<")[0] for k in skipped}))
        log(
            f"FOCUS BUILD. Using {len(skipped)} unchanged baseline variants in {msg}. Only expressly selected edits will run."
        )
    use = {k: (inputs[k] if k in chosen else meta["baseline"][k]) for k in inputs}
    tags = {k: t for k, (_, t) in groups.items()}
    if args.init:
        meta["tags"] = tags
    else:
        for k in skipped:
            tags[k] = meta["tags"][k]
    sources = {key: groups[k][0] for k, key in use.items() if k in chosen}
    binder = binding_src(sorted(t for t in tags.values() if t))
    bind_id = digest(binder)
    sources[bind_id] = binder
    keys = [*use.values(), bind_id]
    obj = cache / "objects"
    obj.mkdir(exist_ok=True)

    def object_path(key):
        return obj / (key + ".o")

    def needs(key):
        return key not in meta["built"] or not ready_file(object_path(key), meta["built"][key])

    todo = [key for key in keys if needs(key)]
    missing = [k for k in todo if k not in sources]
    require(not missing, "A baseline object is missing. Use the original source or a new cache.")
    log(
        f"{len(todo)} compilations, {len(keys) - len(todo)} cached objects, {args.jobs} parallel jobs at most"
    )

    def compile_code(key):
        f = obj / (key + ".cu")
        target = object_path(key)
        tmp = target.with_suffix(".tmp.o")
        replace(f, sources[key])
        flags = [*tc.flags, "-c"]
        dt = call([tc.nvcc, *flags, str(f), "-o", str(tmp)], obj / (key + ".log"))
        os.replace(tmp, target)
        return key, dt, sha(target)

    dt0 = CLOCK()
    times = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(compile_code, key) for key in todo]
        for future in as_completed(jobs):
            key, dt, h = future.result()
            meta["built"][key] = h
            times.append(dt)
            if args.init and len(times) % 25 == 0:
                log(f"Compiled {len(times)}/{len(todo)} variants")
    compiled = CLOCK() - dt0
    out = "cf-af3-focus" if args.focus else "cf-af3-quick"
    parts = [object_path(k) for k in keys]
    link, ld = link_objects(cache, tc, parts, cold_files, out)
    if args.verify or args.init:
        inspect_linked(
            link, parts[:-1], {k: len(v) for k, v in specs.items()}, sum(bool(x) for x in tags.values())
        )
    require(fp(snapshot(src)) == fp(inp), "Source changed during build. Result has not been published.")
    report = {
        "host_s": host_s,
        "binary": out,
        "sha256": sha(link),
        "source": fp(inp),
        "variants": use,
        "focus": args.focus,
        "retained_baseline": skipped,
        "compilations": len(todo),
        "compile_s": compiled,
        "link_s": ld,
        "toolchain": tc.identity,
    }
    os.replace(link, cache / out)
    report["wall_s"] = CLOCK() - START
    replace(cache / (out + ".json"), encode(report))
    replace(meta_path, encode(meta))
    log(f"{cache / out}  compile {compiled:.3f} s  link {ld:.3f} s  total {CLOCK() - START:.3f} s")
    os.close(lock)


def probe_specs(files, active, labels):
    """Create a compile-only request. Never infer actual dispatch from a probe."""
    tokens = {k: n for n, ks in active.items() for k in ks}
    ns = {
        "tin90": "tin90",
        "goutggin90": "gout90",
        "gout90": "gout90",
        "tout90": "tout90",
        "denoisegemm90": "dgemm90",
        "tok90": "tk90",
        "flash90": "fl90",
        "upswiglu90": "upsw90",
    }
    ask = {}
    for v in labels:
        label = v.replace(" ", "")
        k = label.split("<", 1)[0]
        require(k in tokens, "Unsupported kernel probe " + k)
        n = tokens[k]
        if k in PLAIN:
            require(label == k, k + " takes no template parameters")
            line = k
        else:
            m = re.fullmatch(
                r"(\w+)<((?:-?\d+|true|false|__half|__nv_bfloat16|float|gout90::Params(?:GG|T)E?|tin90::(?:Edge)?Params)(?:,(?:-?\d+|true|false|__half|__nv_bfloat16|float|gout90::Params(?:GG|T)E?|tin90::(?:Edge)?Params))*)>",
                label,
            )
            require(
                m is not None, "Probe needs an explicit specialization with supported arguments: " + label
            )
            name = k + "<" + m[2].replace(",", ", ") + ">"
            if n == "diffusion":
                require(k == "adaLnOnlyW32K", "Unknown normalization probe")
                params = "__nv_bfloat16 const*, __half const*, __half const*, int, __half*, int, float, uint64_t, uint8_t*, unsigned long long const*"
            elif k == "atomAttentionTmaK":
                require(
                    n == "atom" and m[2] == "32,128",
                    "Only the compiled 32x128 atom TMA signature is supported",
                )
                params = "const __grid_constant__ AtomAttTmaP"
            elif n == "atom":
                params = "__half const*, float const*, __half const*, int const*, float const*, unsigned long, __half const*, __half*, int, int, float, int, float, unsigned short const*"
            else:
                code = kernel(get(files, n), k)
                p = re.search(
                    r"\b" + re.escape(k) + r"\s*\(\s*const\s+__grid_constant__\s+(\w+)\s+\w+\s*\)", code
                )
                require(p is not None, "Unsupported kernel arguments for " + k)
                if n == "gout90":
                    pt = m[2].split(",")[0]
                    require(pt in ("gout90::ParamsT", "gout90::ParamsTE"), "First argument must be a projection tuple")
                    params = "const __grid_constant__ " + pt
                elif n == "tin90":
                    fields = m[2].split(",")
                    require(len(fields)>=3 and fields[2] in ("tin90::Params","tin90::EdgeParams"), "Use a fully qualified tin90 parameter type")
                    params = "const __grid_constant__ " + fields[2]
                elif n == "goutggin90":
                    fields = m[2].split(",")
                    require(
                        len(fields) >= 3 and fields[2] in ("gout90::ParamsGG", "gout90::ParamsGGE"),
                        "Use gout90::ParamsGG or gout90::ParamsGGE for the third template argument",
                    )
                    params = "const __grid_constant__ " + fields[2]
                else:
                    params = "const __grid_constant__ " + ns[n] + "::" + p[1]
                name = ns[n] + "::" + name
            line = f"template __global__ void {name}({params});"
        if line not in ask.setdefault(k, []):
            ask[k].append(line)
    return ask


def load_gaps(assembly):
    """Static text offsets for each LDSM batch, without assuming execution order across branches."""
    pattern = r"(?m)^[ \t]*/\*([\da-fA-F]+)\*/[ \t]+(?:@!?U?P\w+[ \t]+)?([A-Z][A-Za-z0-9._]*)\b([^\n;]*)"
    last = None
    arrived = None
    batches = []
    for index, record in enumerate(re.finditer(pattern, assembly)):
        pc, op, args = record.groups()
        if op.startswith("LDSM."):
            last = index
            arrived = None
        if last is None:
            continue
        if op == "WARPGROUP.ARRIVE" and arrived is None:
            arrived = index
        if op.startswith(("HGMMA.", "QGMMA.")) and re.match(r"\s*R(?:Z|\d+)\s*,\s*gdesc\[", args):
            batches.append((int(pc, 16), None if arrived is None else arrived - last - 1, index - last - 1))
            last = None
    return batches


def issue_summary(assembly):
    batches = load_gaps(assembly)
    if not batches:
        return ""

    def stats(i):
        ds = sorted(row[i] for row in batches if row[i] is not None)
        if not ds:
            return "unknown"
        return f"{ds[0]}/{(ds[len(ds) // 2] + ds[(len(ds) - 1) // 2]) / 2:g}/{ds[-1]}"

    return (
        f"\n  Static gaps in {len(batches)} groups after final LDSM, min/median/max instructions: "
        f"next ARRIVE {stats(1)}, next MMA with shared-memory A {stats(2)}. "
        f"{sum(x is not None and x <= 4 for _, x, _ in batches)} ARRIVE gaps <=4. Static text order only."
    )


def gmma_counts(assembly):
    """Count GMMA markers and waits in one cuobjdump function, including predicated code."""
    pattern = r"(?m)^[ \t]*/\*[\da-fA-F]+\*/[ \t]+(?:@!?U?P\w+[ \t]+)?([A-Z][A-Z0-9._]*)\b([^;\n]*)"
    total = marked = arrived = zero = positive = 0
    for op, args in re.findall(pattern, assembly):
        if op.split(".", 1)[0].endswith("GMMA"):
            total += 1
            marked += int(re.search(r"\bgsb0\b", args) is not None)
        elif op == "WARPGROUP.ARRIVE":
            arrived += 1
        elif op == "WARPGROUP.DEPBAR.LE":
            m = re.search(r"\bgsb0,\s*(0x[\da-fA-F]+|\d+)\b", args)
            if m:
                if int(m[1], 0):
                    positive += 1
                else:
                    zero += 1
    return total, marked, arrived, zero, positive


def gmma_summary(assembly):
    total, marked, arrived, zero, positive = gmma_counts(assembly)
    if not total:
        return ""
    return (
        f"\n  GMMA {total}  gsb0 {marked}  ARRIVE {arrived}  wait 0 {zero}  wait 1+ {positive}"
        + ("  Check grouping against control." if total >= 4 and 10 * zero >= 9 * total else "")
    )


# These SM90a token kernels keep one producer warpgroup and all consumers
# live together. A clean ptxas log does not rule out a blocked setmaxnreg.inc.
TOKEN_CONSUMERS = {
    "tok90_2x2K": 4,  # Only PIPE emits a register exchange.
    "tok90_5wgK": 5, "tok90_5wg_pv8tK": 5, "tok90_5s2qK": 5,
    "tok90_5s3qK": 5, "tok90_5s3q_pv8tK": 5,
    "tok90_6wgK": 6, "tok90_6wg_pv8tK": 6,
    "tok90_6wg2qK": 6, "tok90_6wg2q_pv8tK": 6,
}


def token_pool_error(label, regs, body):
    """Check only the known single-exchange layout, not arbitrary control flow."""
    count = TOKEN_CONSUMERS.get(label.partition("<")[0])
    if not count:
        return ""
    ops = re.findall(r"\bUSETMAXREG\.(\w+)\.CTAPOOL\s+([^;]+);", body)
    if sorted(op for op, _ in ops) != ["DEALLOC", "TRY_ALLOC"]:
        return ""
    roles = {op: int(args.rsplit(",", 1)[-1].strip(), 0) for op, args in ops}
    # The initial CTA grant is rounded to a multiple of eight registers per
    # thread. In particular, 768 x 80 grants 61,440 of the SM's 65,536.
    grant = (count + 1) * 128 * ((regs + 7) // 8 * 8)
    need = 128 * (count * roles["TRY_ALLOC"] + roles["DEALLOC"])
    if need <= grant:
        return ""
    return (
        f"{label} would request {need} registers from a CTA grant of {grant} "
        f"({count} x {roles['TRY_ALLOC']} + {roles['DEALLOC']} per warpgroup lane). "
        "setmaxnreg.inc can block. Check producer and consumer register limits."
    )


def inspect_sass(obj, symbol, label, regs, summary, *, probe=False):
    """Read the selected function once, including on an object-cache hit."""
    if not summary and label.partition("<")[0] not in TOKEN_CONSUMERS:
        return ""
    text = capture(["cuobjdump", "-sass", str(obj)])
    blocks = re.split(r"(?m)^\s*Function\s*:\s*", text)
    selected = [s for s in blocks[1:] if s.split(None, 1)[0] == symbol]
    require(len(selected) == 1, "Cannot identify the probe in SASS")
    error = token_pool_error(label, regs, selected[0])
    if error:
        if not probe:
            raise ValueError(error)
        print("WARNING", error, file=sys.stderr)
    if not summary:
        return ""
    ops = re.findall(
        r"(?m)^[ \t]*/\*[\da-fA-F]+\*/[ \t]+(?:@!?U?P\w+[ \t]+)?([A-Z][A-Z0-9._]*)\b", selected[0]
    )
    require(ops, "No SASS instructions detected")
    totals = {}
    for op in ops:
        root = op.split(".", 1)[0]
        if root in (
            "LDL",
            "STL",
            "LDG",
            "STG",
            "LDSM",
            "STSM",
            "STS",
            "LDS",
            "UTMALDG",
            "UTMASTG",
            "HGMMA",
            "QGMMA",
            "WARPGROUP",
            "BAR",
        ):
            key = op if root in ("STS", "LDS", "WARPGROUP") else root
            totals[key] = totals.get(key, 0) + 1
    return (
        f"  Static SASS, {len(ops)} instructions, selected opcodes: "
        + ", ".join(f"{op} {totals[op]}" for op in sorted(totals))
        + gmma_summary(selected[0])
        + (issue_summary(selected[0]) if "streamRows" in symbol else "")
    )


def probe(args):
    """Check isolated code generation without building or executing an application."""
    require(
        not (
            args.init
            or args.verify
            or args.focus
            or args.list
            or args.from_profile
            or args.up_launcher
            or args.cache
        ),
        "Use --probe with only --src, -j, --pin-names and --sass. It needs no cache.",
    )
    tc = Toolchain.detect()
    src = args.src.expanduser().resolve()
    inp = snapshot(src)
    _, active = split(inp)
    for h, extra in {
        "tok90": [
            "tok90_" + name + s for name in ("5s2q", "5s3q", "6wg2q") for s in ("K", "_pv8tK", "_vt8K")
        ]
        + ["tok90_5wgK", "tok90_5wg_pv8tK", "tok90_6wgK", "tok90_7wg600K"],
        "flash90": [
            "flash90K",
            "streamRows16_D16_4x3K",
            "streamRows16_D16_4x4K",
            "streamRows16_4x2K",
            "streamRows8_4x2K",
            "streamRows16_D16_4x2K",
            "streamRows8_4x3K",
            "streamRows8_4x3bsK",
            "streamRows16_4x3K",
        ],
        "tout90": ["toutGin90K"],
        "tin90": ["tin90K"],
        "goutggin90": ["goutgGin90K"],
        "gout90": list(GT_KERNELS),
        "upswiglu90": [UP_EXTRA, "upSwigluE8ZeroY128x256PersistK"],
        "denoisegemm90": [
            "fp8ZeroYTileK",
            "fp8ZeroY2WgK",
            "fp8ZeroY1WgK",
            "f16Tile192x256_3WgZeroYK",
            "f16ZeroY1WgN96K",
            "f16ZeroY2WgN96K",
            "f16Tile256GaddK",
            "fp8ZeroYGaddK",
        ],
        "diffusion": ["adaLnOnlyW32K"],
    }.items():
        if "af3/src/" + h + ".cuh" not in inp:
            continue
        for k in extra:
            if k + "(" in get(inp, h) and k not in active.get(h, []):
                active.setdefault(h, []).append(k)
    groups = body_jobs(inp, active, probe_specs(inp, active, args.probe))
    require(len(groups) == len({v.replace(" ", "") for v in args.probe}), "Probe label mismatch")
    with tempfile.TemporaryDirectory(prefix="warp-probe-") as tmp:

        def check(item):
            label, (code, _) = item
            p = Path(tmp) / digest(label)
            f = p.with_suffix(".cu")
            out = p.with_suffix(".o")
            detail = p.with_suffix(".log")
            replace(f, code)
            elapsed = call([tc.nvcc, *tc.flags, "-c", "-Xptxas=-v", str(f), "-o", str(out)], detail)
            summary = resource_table(out)
            names = [k for k in summary if label.split("<")[0] in k]
            found = [summary[k] for k in names]
            require(len(found) == 1 and len(found[0]) >= 4, "Missing or ambiguous probe result " + label)
            regs, stack, shared, local = found[0][:4]
            info = detail.read_text(errors="replace")
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", info)
            risk = sorted(set(re.findall(r"\bC75\d\d\b", info)))
            extra = ""
            if spills:
                extra += f" spill stores/loads {max(int(a) for a, b in spills)}/{max(int(b) for a, b in spills)} B"
            if risk:
                extra += " ptxas " + ",".join(risk)
            if args.pin_names and label.split("<")[0] not in PLAIN:
                require(re.fullmatch(r"_Z[A-Za-z0-9_]+", names[0]), "Unexpected kernel name for split")
                extra += "\nPIN " + names[0]
            detail_sass = inspect_sass(out, names[0], label, regs, args.sass, probe=True)
            if detail_sass:
                extra += "\n" + detail_sass
            return (
                f"{label}  {elapsed:.3f} s  REG {regs} STACK {stack} static SHARED {shared} LOCAL {local}"
                + extra
            )

        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(check, groups.items()))
    require(fp(snapshot(src)) == fp(inp), "Source changed during probe. Please retry.")
    for line in rows:
        log(line)
    log(
        f"Compile-only check of {len(rows)} kernel(s) in {CLOCK() - START:.3f} s. No application link, dispatch check or execution."
    )


def no_flags(code, tag):
    """Leave unavailable flag accesses undefined. WPO must remove them or fail."""
    if not tag:
        return code
    original = BINDER.replace("ID", tag)
    require(code.count(original) == 1, "Unknown per-module flag declarations")
    stub = "\n"
    for m, t in [("flag", "unsigned"), ("mask", "unsigned"), ("peak", "int")]:
        fun = "warp_unavailable_" + m
        stub += "extern __device__ " + t + "* " + fun + "();\n"
        code = code.replace("qb_ptr." + m, fun + "()")
    code = code.replace(original, stub)
    require("qb_ptr" not in code, "Unexpected driver flag reference")
    return code


SP_RECIPES = {
    "gout90": list(GT_KERNELS),
    "atomffn90ln": ["atomQkv90LnK", "atomFfn90LnK", "atomFfnQkv90LnK", "atomFfnQkv90Ln2K"],
    "flash90": ["flash90K", "flash90K_q6Fold", "streamRows16_4x2K", "streamRows8_4x2K", "streamRows16_D16_4x2K"],
    "tout90": ["toutGin90K", "toutgTin90K8", "toutgTin90K8H"],
    "goutggin90": ["goutgGin90K"],
    "upswiglu90": [
        "upSwiglu2WgK", UP_EXTRA, "upSwigluE8ZeroY128x256PersistK", "upSwigluE8ZeroYK",
        "upSwigluF16_2WgK", "upSwigluF16_2Wg192K",
        "upSwigluF16_2Wg256K", "upSwigluF16_3Wg192K",
        "upSwigluF16_3Wg192x256K", "upSwigluF16_192WsPersistK",
        "upSwigluF16_192x256WsPersistK", "upSwigluF16_2Wg256WsPersistK",
        "upSwigluF16_Hyb192_256WsPersistK", "upSwigluF16_Strip192_128WsPersistK",
    ],
    "denoisegemm90": [
        "fp8ZeroYTileK",
        "fp8ZeroY2WgK",
        "fp8ZeroY1WgK",
        "f16Tile192x256_3WgZeroYK",
        "f16Tile256ZeroYK",
        "mixTile192PersistK",
        "fp8ZeroYGaddK",
    ],
    "diffusion": ["adaLnOnlyW32K"],
    "atom": ["atomAttentionMMA1WH2"],
}


def split_files(root, base):
    """Only use a finished split produced by the sharded WARP developer build."""
    d = root / ".sp"
    paths = {int(p.stem[1:]): p for p in d.glob("p*.o") if re.fullmatch("p[0-9]+", p.stem)}
    require(
        2 <= len(paths) <= 128 and sorted(paths) == list(range(len(paths))),
        "Expected a finished .sp split with contiguous p0.o, p1.o, ...",
    )
    objs = [paths[i] for i in range(len(paths))] + [d / "fp8pair.o", root / "cpp/featurise/standalone.o"]
    marker = d / "part0.inc"
    exe = root / "cf-af3-sp"
    for p in objs + [exe, marker]:
        require(
            p.is_file() and not p.is_symlink() and (p.stat().st_size > 0 or p == marker),
            f"Missing split input {p}",
        )

    def mt(p):
        return p.stat().st_mtime_ns

    require(
        max(mt(root / k) for k in base) <= mt(marker) <= min(map(mt, paths.values()))
        and max(map(mt, objs)) <= mt(exe),
        "Split sources or objects were updated after the build began. Use a clean completed base and edit a separate copy.",
    )
    return objs, exe


def sp_refs(exe, mapping):
    """Use retained link relocations to prove all old references are inactive and the new symbols have host callers."""
    from bisect import bisect_right

    funcs = []
    for line in capture(["nm", "-nS", "--defined-only", str(exe)]).splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in {"T", "t", "W", "w"} and int(f[1], 16):
            funcs.append((int(f[0], 16), int(f[1], 16), f[3]))
    starts = [a for a, n, k in funcs]
    names = sorted(set(mapping) | set(mapping.values()))
    calls = {name: [] for name in names}
    registered = set()
    # A fully linked WARP program has several hundred thousand relocations.
    # Keep only those against the affected host stubs.
    with sp.Popen(["readelf", "-rW", str(exe)], stdout=sp.PIPE) as proc:
        result = sp.run(
            ["grep", "-F", "-e", "\n".join(names)], stdin=proc.stdout, stdout=sp.PIPE, text=True
        )
        require(proc.wait() == 0 and result.returncode == 0, "Unable to verify linked references")
    for line in result.stdout.splitlines():
        t = line.split()
        if len(t) < 5 or t[4] not in calls:
            continue
        addr = int(t[0], 16)
        name = t[4]
        pos = bisect_right(starts, addr) - 1
        require(pos >= 0, "Unknown relocation for " + name)
        a, n, caller = funcs[pos]
        require(a <= addr < a + n, "Non-text relocation for " + name)
        if "__nv_cudaEntityRegisterCallback" in caller or "__sti____cudaRegisterAll" in caller:
            registered.add(name)
        elif caller != name and not re.fullmatch(
            r"_ZL\d+__device_stub_" + re.escape(name) + r"\w*", caller
        ):
            calls[name].append(caller)
    for old, new in mapping.items():
        require(not calls[old], "Unexpected original dispatch via " + str(calls[old][:2]))
        require(calls[new] and new in registered, "Missing new dispatch or registration for " + new)
    return {k: v for k, v in calls.items() if v}


def check_sp_edits(base, edited, wanted):
    """Require byte identity outside the bodies of the named families."""
    old = base.copy()
    new = edited.copy()
    for header, keys in SP_RECIPES.items():
        use = sorted(set(keys) & wanted)
        if not use:
            continue
        path = "af3/src/" + header + ".cuh"
        for tree in (old, new):
            source = tree[path].decode()
            if header == "diffusion" and "adaLnOnlyW32K" in use:
                # Min blocks is a compiler hint for this fixed-size, non-cooperative CTA.
                # Do not silently accept changes to thread count, signature or launch code.
                lo, mid, end = span(source, "adaLnOnlyW32K")
                decl = source[lo:mid]
                d = re.sub(r"__launch_bounds__\(160, [456]\)", "__launch_bounds__(160, 6)", decl)
                source = source[:lo] + d + source[mid:]
            tree[path] = trim(source, use).encode()
        for k in use:

            def directives(files):
                s = get(files, header)
                a, b, c = span(s, k)
                return re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", s[b:c])

            require(directives(base) == directives(edited), "Preprocessor changes need a new base in " + k)
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    require(not changed, "Edits outside selected kernel bodies require a new base: " + str(changed[:5]))


def zy16_host(s):
    """Regenerate the short FP16 launchers. Long-input helpers still use the original split."""
    src = """
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <utility>
#include <vector>
extern cudaStream_t STREAM;
[[noreturn]] void lfExit(int);
bool pdlOn();
bool pdlNow();
bool hopperKernels();
using half = __half;
#define LF_FL90 1
namespace fl90 { extern bool PV_HACC_OFF, PV_HACC_HOLD, PV_HACC_USED; }
namespace lfmath {
extern int APPROX_MODE;
inline bool allowApprox(){return APPROX_MODE>0;}
inline bool approxManaged(){return APPROX_MODE>=0;}
inline bool allowLegacyApprox(){return !approxManaged()||allowApprox();}
}
"""
    return src


def allow_approx_definition(common):
    """Match the level 1 guard, allowing source alignment but no arithmetic changes."""
    return re.search(
        r"(?m)^[ \t]*inline[ \t]+bool[ \t]+allowApprox\(\)[ \t]*\{[ \t]*return[ \t]+APPROX_MODE[ \t]*>[ \t]*0[ \t]*;[ \t]*\}[ \t]*$",
        common,
    ) is not None


def level2_guard(common):
    """Reuse the original approximation state only for launchers with the expected level 2 check."""
    label = "inline bool allowApprox2()"
    require(common.count(label) == 1, "Missing or ambiguous level 2 flag")
    allow2 = block(common, label, "}")
    require(
        re.sub(r"[ \t]", "", allow2.strip()) == "inlineboolallowApprox2(){returnAPPROX_MODE>=2;}",
        "Unknown level 2 flag",
    )
    return "\nnamespace lfmath {\n" + allow2 + "\n}\n"


def shared_zy_floor(s):
    """Retain the shared ZeroY row threshold in the base fingerprint and emit its pinned value."""
    if not re.search(r"\bZY_LO\b", s):
        return ""
    defs = re.findall(r"(?m)^[ \t]*constexpr[ \t]+int[ \t]+ZY_LO[ \t]*=[ \t]*[0-9]+[ \t]*;[ \t]*(?://[^\n]*)?$", s)
    require(len(defs) == 1, "Missing or ambiguous ZeroY row threshold")
    return defs[0] + "\n"


def shared_zy_config(s):
    """Include the original cluster and N-fast switches. Their users span dispatchers, so a change requires a fresh split."""
    out = []
    for name in ("zyCl12On", "zyNFastOn"):
        key = f"inline bool {name}("
        if key not in s:
            continue
        require(s.count(key) == 1, f"Duplicate {name} switch")
        code = block(s, key, "\n}")
        require("inline " not in code[len(key):], f"Unsupported {name} switch")
        out.append(code.replace(f"{name}(", f"warp_stage_{name}("))
    return "\n".join(out)


def zy16_expand(files, wide=False):
    kernels = ZY16_ALL if wide else ZY16_KERNELS
    launches = ZY16_ALL_LAUNCH if wide else ZY16_LAUNCH
    s = get(files, "denoisegemm90")
    c = get(files, "common")
    require(
        "#define LF_TLS\n" in c and allow_approx_definition(c),
        "Unknown runtime flags",
    )
    src = zy16_host(s)
    if "lfmath::allowApprox2" in s:
        src += level2_guard(c)
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += "\nnamespace dgemm90 {\n" + block(s, "struct ZeroYP {")
    if wide:
        src += block(s, "struct F16N256P {")
        # The copied launcher names QKVG FinK. Its body stays in the base split.
        if "f16Tile192x256_3WgZeroYFinK(" in s:
            start, body, _ = span(s, "f16Tile192x256_3WgZeroYFinK")
            src += s[start:body].rstrip() + ";\n"
    # Both ZeroY routes call the N96 launcher. Share the original runtime switch.
    if "N96_PREW" in s:
        require(len(re.findall(r"^inline int N96_PREW = [0-9]+;$", s, re.M)) == 1, "Unknown N96_PREW switch")
        src += "extern int N96_PREW;\n"

    def launch(key):
        start = "inline void " + key + "("
        require(s.count(start) == 1, "Unsupported launcher " + key)
        pos = s.index(start)
        prefix = s[s.rindex("\ntemplate <", 0, pos) + 1 : pos]
        require(prefix.count("\n") <= 3 and "{" not in prefix, "Unexpected template " + key)
        return prefix + block(s, start, "\n}")

    def proto(key):
        code = launch(key)
        return code.split("{", 1)[0].replace("inline void ", "void ").rstrip() + ";\n"

    i = s.index("inline void makeMap2D(")
    src += s[i : s.index("{", i)].removeprefix("inline ").rstrip() + ";\n"
    src += "int smCount();\nbool use522Ct(int);\nbool use522Ct16(int);\nbool useZy192(int);\n"
    src += block(s, "template <typename K, typename... A>\ninline void pdlLaunchCl2D", "\n}")
    src += shared_zy_floor(s)
    if wide:
        src += shared_zy_config(s)
    for name in [
        "launchF16ZeroY1Wg",
        "launchF16ZeroY2Wg",
        "launchF16ZeroY192x96",
        "launchF16Tile192",
        "launchF16Tile256",
        "launchF16Tile192_3Wg",
        "launchF16Tile192x256_3Wg",
    ]:
        if name not in launches:
            src += proto(name)
    normalized = s

    def excise(t):
        nonlocal normalized
        require(normalized.count(t) == 1, "Ambiguous replacement region")
        normalized = normalized.replace(t, "\n")

    for name in [
        "dgHaccEligible",
        "dgHaccOn",
        "dgHaccShortN96Eligible",
        "dgHaccShortN96On",
        "zy2N96On",
        "useZy64x96",
        "useZy128x96",
        "useZy16N96",
        "zy16HaccOn",
        "zy16N96",
        "zy16N96Mode",
    ]:
        prefix = next((k for k in ("inline bool ", "inline int ") if k + name + "(" in s), None)
        if prefix:
            h = block(s, prefix + name + "(", "\n}")
            require("inline " not in h[7:], "Multifunction region " + name)
            src += h
            # These predicates also feed callers outside both ZeroY dispatchers.
            # Emit their private copies, but require a fresh split if they change.
            if name not in ("dgHaccEligible", "dgHaccOn", "dgHaccShortN96Eligible", "zy2N96On"):
                excise(h)
    for k in kernels:
        if k + "(" not in s:
            continue
        start, body, end = span(s, k)
        src += s[start:body].rstrip() + ";\n"
        excise(s[start:end])
    for name in launches:
        if "inline void " + name + "(" not in s:
            continue
        h = launch(name)
        src += h
        # Direct QKVG calls to these four launchers remain in the base object.
        if name not in ("launchF16Tile192", "launchF16Tile256", "launchF16Tile192_3Wg", "launchF16Tile192x256_3Wg"):
            excise(h)
    if '#include "d320_90.cuh"' in s:
        # Keep the original 320-row launchers and runtime switch in the split.
        # The predicate is inlined, so extract it from the same checked header.
        d320 = get(files, "d320_90")
        require("inline int D320 =" in d320, "Unknown D320 switch")
        src += "extern int D320;\n"
        src += "static " + block(d320, "inline bool useD320(", "}")
        begin = d320.index("inline void launchF16Tile320x128_5Wg(")
        start = d320.rindex("\ntemplate <", 0, begin) + 1
        decl = d320[start:d320.index("{", begin)].rstrip()
        require(decl.count("inline void ") == 1 and "{" not in decl, "Unknown D320 launcher")
        src += decl.replace("inline void ", "void ", 1) + ";\n"
    for k in ["runF16OutZy", "runF16DownZy"]:
        h = block(s, "inline void " + k + "(", "\n}")
        proto = h.split("{", 1)[0].strip()
        require(
            re.fullmatch(
                r"inline void "
                + k
                + r"\(const half\* x, const half\* wPerm32, half\* out, int M, int liveM = -1\)",
                proto,
            ),
            "New dispatch signature",
        )
        src += h.removeprefix("inline ")
        excise(h)
    src += "}\n"
    rename = launches + [
        "zyCl12On",
        "zyNFastOn",
        "dgHaccEligible",
        "dgHaccOn",
        "dgHaccShortN96Eligible",
        "dgHaccShortN96On",
        "zy2N96On",
        "useZy64x96",
        "useZy128x96",
        "useZy16N96",
        "zy16HaccOn",
        "zy16N96",
        "zy16N96Mode",
    ]
    src = re.sub(r"\b(" + "|".join(rename) + r")\b", r"warp_stage_\1", src)
    sanitized = files.copy()
    sanitized["af3/src/denoisegemm90.cuh"] = "\n".join(
        line for line in normalized.splitlines() if line.strip() and not line.lstrip().startswith("//")
    ).encode()
    return src, fp(sanitized)


ZY16_KERNELS = ["f16ZeroY1WgN96K", "f16ZeroY2WgN96K"]
ZY16_LAUNCH = ["launchF16ZeroY1WgN96", "launchF16ZeroY2WgN96"]
ZY16_ALL = ZY16_KERNELS + [
    "f16ZeroY1WgK",
    "f16ZeroY2WgK",
    "f16ZeroY192x96K",
    "f16Tile192ZeroYK",
    "f16Tile256ZeroYK",
    "f16Tile192_3WgZeroYK",
    "f16Tile192x256_3WgZeroYK",
]
ZY16_ALL_LAUNCH = ZY16_LAUNCH + [
    "launchF16ZeroY1Wg",
    "launchF16ZeroY2Wg",
    "launchF16ZeroY192x96",
    "launchF16Tile192",
    "launchF16Tile256",
    "launchF16Tile192_3Wg",
    "launchF16Tile192x256_3Wg",
]


def split_flag_driver(wd, p0, flags, tags, src, token=False):
    """Bind private CUDA modules to the existing driver overflow flag. Single-device builds only."""
    require(
        "int main(int argc, char** argv) {" in src["af3/src/af3.cu"].decode(), "Unknown split entry point"
    )
    table = capture(["nm", "-S", "--defined-only", str(p0)])
    names = re.findall(r"(?m)^[0-9a-f]+ 0*4 b (_Z\w*LF_FL_PVOVF\w*)$", table)
    require(
        len(names) == 1 and len(re.findall(r"(?m) T main$", table)) == 1, "Unknown owner of LF_FL_PVOVF"
    )
    if token:
        for suffix in ("TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"):
            found = re.findall(r"(?m)^[0-9a-f]+ 0*4 b (_Z\w*" + suffix + r"\w*)$", table)
            require(len(found) == 1, "Unknown owner of " + suffix)
            names += found
    path = wd / "gate.o"
    call(
        [
            "objcopy",
            *["--globalize-symbol=" + v for v in names],
            "--redefine-sym",
            "main=warp_original_main",
            str(p0),
            str(path),
        ],
        wd / "gate.log",
    )
    new = capture(["nm", "-S", "--defined-only", str(path)])
    require(
        all(" B " + v + "\n" in new for v in names) and " T warp_original_main\n" in new,
        "Flag or entry point not exported",
    )
    code = (
        binding_src(tags)
        + """
#include <cstdio>
extern "C" int warp_original_main(int, char**);
extern "C" unsigned warp_flag asm("FLAGNAME");
int main(int argc, char** argv) {
  void* flag = nullptr;
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if(e != cudaSuccess || n!=1) {
    std::fprintf(stderr,"Dispatcher test needs exactly one visible device.\\n");
    return 2;
  }
  e = cudaGetSymbolAddress(&flag,static_cast<const void*>(&warp_flag));
  if(e==cudaSuccess && flag) e=qbuild_bind_all(flag,nullptr,nullptr);
  if(e!=cudaSuccess || !flag) {
    std::fprintf(stderr,"Cannot share the original overflow flag (%d).\\n",int(e));
    return 2;
  }
  return warp_original_main(argc,argv);
}
""".replace("FLAGNAME", names[0])
    )
    if token:
        code = code.replace(
            "int main(",
            f'extern "C" unsigned warp_mask asm("{names[1]}");\nextern "C" int warp_peak asm("{names[2]}");\nint main(',
        )
        code = code.replace(
            "  if(e==cudaSuccess && flag) e=qbuild_bind_all(flag,nullptr,nullptr);",
            """
  void *mask=nullptr, *peak=nullptr;
  if(e==cudaSuccess) e=cudaGetSymbolAddress(&mask,static_cast<const void*>(&warp_mask));
  if(e==cudaSuccess) e=cudaGetSymbolAddress(&peak,static_cast<const void*>(&warp_peak));
  if(e==cudaSuccess && flag && mask && peak) e=qbuild_bind_all(flag,mask,peak);
  else return 2;""",
        )
    # A normal C++ file suffices here. No new CUDA module or registration is needed.
    cpp = wd / "stage_flag.cpp"
    replace(cpp, code)
    host = wd / "stage_flag.o"
    inc = Path(flags.nvcc).parent.parent / "include"
    call(["g++", "-O1", "-std=c++17", "-I" + str(inc), "-c", str(cpp), "-o", str(host)], wd / "gpp.log")
    unresolved = capture(["nm", "-u", str(host)])
    require(
        all(v in unresolved for v in names)
        and "warp_original_main" in unresolved
        and all("qbuild_bind_" + v in unresolved for v in tags),
        "Initializer is missing flag references",
    )
    return [host, path]


MIX_BM_HEAD = "template <int ST, int BM = 192>\ninline bool launchMixTile192Persist("
MIX_ORIG_HEAD = "template <int ST>\ninline bool launchMixTile192Persist("
MIX_ALIAS = "WarpQmixScreenParams"
MIX_BM_CHOICES = ((4,192),(4,128),(5,128))


def mix_bm_bridge(files):
    """Check the precise selection lambda and undo only its three call redirects for comparison."""
    s = get(files, "diffusion")
    i = s.index("                // (128-row tiles, two consumer warpgroups: AF3_QKVG8_MIXBM=128.")
    j = s.index("                };\n", i) + len("                };\n")
    chooser = s[i:j]
    require(digest(chooser) == "c7c0687e51dceced6a0fb01e422d8e53f2fa0493a330457b53e9bd66818160fe", "Mixed BM selection changed")
    require(s.count("mixL(") == 3 and s.count("mixed = mixL(") == 3, "Missing mixed calls")
    original = (s[:i]+s[j:]).replace("mixed = mixL(", "mixed = dgemm90::launchMixTile192Persist<4>(")
    return original, chooser


def mix_bm_normalize(s):
    """Only the new tensor map, dimensions, and bodies can differ in this bridge."""
    s, count = re.subn(r"(?m)^  CUtensorMap tmX8b;[ \t]*//[^\n]*\n", "", s)
    require(count==1, "Unknown extended MixP layout")
    st="template <int ST, bool HACC, int BM = 192, bool DB = false>\n__global__ void __launch_bounds__(128 * (BM / 64 + 1), 1)\nmixTile192PersistK("
    st0="template <int ST, bool HACC>\n__global__ void __launch_bounds__(512, 1)\nmixTile192PersistK("
    require(s.count(st) == 1, "Unknown BM kernel signature")
    j=s.index(st)
    i=s.index("// (BM = 128: two consumer warpgroups, 384 threads, tiles of 128 rows")
    require(i<j and all(x.startswith("//") and not x.endswith("\\") for x in s[i:j].splitlines()), "Unexpected definition near mixed projection")
    return (s[:i]+s[j:]).replace(st,st0).replace(MIX_BM_HEAD,MIX_ORIG_HEAD)


def mix_bm_host(src, head, spec, body, chooser):
    require(body.rstrip().endswith("}"), "Incomplete mixed template")
    body = body.rstrip()[:-1]
    if chooser is None:
        # Against a matching full split replace all three weak BM host launchers.
        src += head.rstrip() + ";\n"
        for st,bm in MIX_BM_CHOICES:
            fn=spec.replace("template <int ST, int BM = 192>", "template <>")
            fn=fn.replace("launchMixTile192Persist(", f"launchMixTile192Persist<{st}, {bm}>(")
            src+=fn+"{\n"+f"  constexpr int ST = {st}, BM = {bm};\n"+body+"\n}\n"
        return src+"}\n"
    # The stock driver still calls <4>. Keep that exact ABI and delegate to a helper
    # with a private parameter type, private statics and the draft's selection rule.
    decl=spec.replace("template <int ST, int BM = 192>", "template <>").replace(
        "launchMixTile192Persist(", "launchMixTile192Persist<4>(")
    decl0=head.replace("template <int ST, int BM = 192>", "template <int ST>")
    src += decl0.rstrip()+";\n"
    args=decl.split("(",1)[1].rsplit(")",1)[0].split(",")
    names=[a.strip().split()[-1] for a in args]
    require(len(names)==26 and all(n.isidentifier()for n in names), "Unexpected mixed arguments")
    helper=spec.replace("template <int ST, int BM = 192>", "template <int ST, int BM>").replace(
        "bool launchMixTile192Persist(", "inline bool warp_stage_mix(")
    src+=helper+"{"+body+"\n}\n"
    src+=decl+"{\n"+chooser.replace("dgemm90::launchMixTile192Persist<","warp_stage_mix<")
    src+="  return mixL("+", ".join(names)+");\n}\n}\n"
    require(MIX_ALIAS not in src, "Reserved mix parameter name")
    return re.sub(r"\bMixP\b",MIX_ALIAS,src)


def mix_expand(files, bridge=False):
    """Supply an out-of-line explicit specialization of the shared mixed-precision launcher."""
    s = get(files, "denoisegemm90")
    c = get(files, "common")
    require(
        "#define LF_TLS\n" in c and allow_approx_definition(c),
        "Unknown runtime flags",
    )
    src = (
        zy16_host(s)
        + """
#include <map>
#include <array>
#include <vector>
#include <functional>
#include <cmath>
extern std::vector<std::function<void()>> FORGET_HOOKS;
"""
    )
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += block(c, "inline bool capturingNow(", "\n}")
    src += "\nnamespace dgemm90 {\n" + block(s, "struct MixP {")
    i = s.index("inline void makeMap2D(")
    src += s[i : s.index("{", i)].removeprefix("inline ").rstrip() + ";\n"
    src += "int smCount();\nbool dgHaccEligible(int,int);\n"
    src += block(s, "inline bool dgHaccOn(", "\n}")
    i, j, z = span(s, "mixTile192PersistK")
    src += s[i:j].rstrip() + ";\n"
    normalized = s[:j] + s[z:]
    bm = MIX_BM_HEAD in s
    signature = MIX_BM_HEAD if bm else MIX_ORIG_HEAD
    require(s.count(signature) == 1, "Unknown launcher in mixed projection")
    fun = block(s, signature, "\n}")
    decl, body = fun.split("{", 1)
    head = decl.replace("inline bool ", "bool ")
    if not bm:
        src += head.rstrip() + ";\n"
    # Keep default arguments on the primary declaration only.
    spec = re.sub(r"\b(int[ \t]+skip(?:Lo|Hi))[ \t]*=[ \t]*0(?=\s*[,)])", r"\1", head)
    # The transposed V launcher optionally emits E4M3 queries and keys.
    spec = re.sub(r"\b((?:uint8_t\*[ \t]+qk8|const float\*[ \t]+qBias))[ \t]*=[ \t]*nullptr(?=\s*[,)])", r"\1", spec)
    spec = re.sub(r"\b(float[ \t]+qkS)[ \t]*=[ \t]*1\.f(?=\s*[,)])", r"\1", spec)
    spec = re.sub(r"\b(uint8_t\*[ \t]+g8)[ \t]*=[ \t]*nullptr(?=\s*[,)])", r"\1", spec)
    # Optional signed Q/K route. The primary declaration and the fingerprint
    # keep all five defaults. Only the explicit specialization omits them.
    spec = re.sub(
        r"(\bfloat[ \t]+qkS\s*,\s*const uint8_t\*[ \t]+x8i)\s*=\s*nullptr"
        r"(\s*,\s*const uint8_t\*[ \t]+w8i)\s*=\s*nullptr"
        r"(\s*,\s*const float\*[ \t]+rowS)\s*=\s*nullptr"
        r"(\s*,\s*const float\*[ \t]+colS)\s*=\s*nullptr"
        r"(\s*,\s*int[ \t]+i8Form)\s*=\s*1(?=\s*\)\s*$)",
        r"\1\2\3\4\5", spec,
    )

    require("=" not in spec.removeprefix("template <int ST, int BM = 192>" if bm else ""), "Unexpected default argument in the mixed projection launcher")
    clean = files.copy()
    if bm:
        chooser = None
        if bridge:
            restored, chooser = mix_bm_bridge(files)
            clean["af3/src/diffusion.cuh"] = restored.encode()
        src = mix_bm_host(src, head, spec, body, chooser)
    else:
        src += (
            spec.replace("template <int ST>", "template <>").replace(
                "launchMixTile192Persist(", "launchMixTile192Persist<4>("
            )
            + "{\n  constexpr int ST = 4;\n"
            + body
            + "\n}\n"
        )
    normalized = normalized.replace(fun, decl.rstrip() + ";\n")
    if bridge:
        normalized = mix_bm_normalize(normalized)
    clean["af3/src/denoisegemm90.cuh"] = normalized.encode()
    return src, fp(clean)


def flash_selector_decl(s, fun, route):
    # New host selectors in C218 and C219. Keep the helper in the fingerprint
    # so a base with a different default cannot silently supply an old definition.
    selectors = {
        "flash8": ("flQ8Slots2", "int n, int lastKeys"),
        "flash16": ("flMultiProd48", "int n"),
    }
    if route in selectors:
        helper_name, params = selectors[route]
        if helper_name + "(" in fun:
            sig = f"inline bool {helper_name}({params}) " + "{"
            require(s.count(sig) == 1, "Unknown flash selector " + helper_name)
            selector = block(s, sig, "\n}")
            require(
                selector.count("{") == 1 and selector.count("}") == 1 and "#" not in selector,
                "Unexpected nested or preprocessor body in " + helper_name,
            )
            return selector
    return ""


def flash_expand(files, route):
    """Prepare the four ordinary LAST specializations as independently verifiable strong entry points."""
    s = get(files, "flash90")
    c = get(files, "common")
    require(
        "#define LF_TLS\n" in c and allow_approx_definition(c),
        "Unknown runtime flags",
    )
    src = zy16_host(s) + "#include <type_traits>\n"
    level2 = route == "flashd16" and "inline bool use192sLevel2()" in s
    limit = ""
    if route == "flash16x2":
        launch = block(s, "template <int LAST>\ninline void streamRows16_4x2(", "\n}")
        if "flFastMax(" in launch:
            require(c.count("inline int flFastMax(bool k8) {") == 1, "Unknown flFastMax definition")
            limit = block(c, "inline int flFastMax(bool k8) {", "\n}")
    fun_chk = block(s, "template <int LAST>\ninline void " + STAGE_ROUTES[route][2][0] + "(", "\n}")
    if level2 or "lfmath::allowApprox2()" in limit or "lfmath::allowApprox2()" in fun_chk:
        # Keep the optional C144 level distinct from a bare --approx.
        src += level2_guard(c)
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += trunk_launchers(c)
    src += (
        "\nnamespace fl90 {\n"
        + block(s, "constexpr int BQ =", ";")
        + block(s, "struct GateOut {")
        + "extern GateOut GATE_OUT;\nextern unsigned V8T_LAUNCHES;\nint pvHaccVScaleK();\n"
    )
    src += (
        block(s, "inline bool approxExpAllowed()", "}")
        + block(s, "inline void checkPvHaccScale(", "\n}")
        + block(s, "struct Params {")
        + block(s, "inline void fillTailBal(", "\n}")
        + block(s, "inline bool fillSplit16(", "\n}")
        + limit
    )
    if any(k in fun_chk for k in ("flFz(", "flFzMode(", "flFrozen16(", "flFrozen8(")):
        require(
            s.count("constexpr int flFz(") == 1
            and s.count("inline int flFzMode()") == 1
            and s.count("inline bool flFrozen16(") == 1
            and s.count("inline bool flFrozen8(") == 1,
            "Unknown frozen-stream helper definitions in flash90.cuh",
        )
        src += (
            block(s, "constexpr int flFz(", "}")
            + block(s, "inline int flFzMode()", "}")
            + block(s, "inline bool flFrozen16(", "\n}")
            + block(s, "inline bool flFrozen8(", "\n}")
        )
    if route in ("flash16", "flash16x2", "flash16x3"):
        src += flash_body_switches(s, STAGE_ROUTES[route][3][0])
    if route in ("flash16", "flash16x3") and "++BIAST16_LAUNCHES" in fun_chk:
        require("inline LF_TLS unsigned BIAST16_LAUNCHES = 0;" in c, "Unexpected transposed-bias launch counter")
        src += "extern LF_TLS unsigned BIAST16_LAUNCHES;\n"
    if route == "flashd16":
        src += block(s, "inline bool use279Approx()", "\n}")
        if level2:
            src += block(s, "inline bool use192sLevel2()", "}")
    if route in ("flash8", "flash8x3"):
        src += block(s, "inline int pv8Level()", "}") + block(s, "inline bool pv8Env()", "}")
    if route == "flash8":
        s, declared, _, _ = flash8_addition(s)
        src += declared
    if route == "flashd16":
        s, declared, _, _ = variant_block(s, route)
        src += declared
    name = STAGE_ROUTES[route][2][0]
    i, j, z = span(s, name + "K")
    src += s[i:j].rstrip() + ";\n"
    normalized = s[:j] + s[z:]
    fun = block(s, "template <int LAST>\ninline void " + name + "(", "\n}")
    selector = flash_selector_decl(s, fun, route)
    if route == "flash8" and "qPackedOn(" in selector:
        marker = "inline bool qPackedOn(int n) {"
        require(c.count(marker) == 1, "Unknown packed query policy")
        src += block(c, marker, "\n}")
    src += selector
    if "biasHintMode(" in fun:
        # Keep the dispatcher's exact bit selection and the base header's AF3_B_HINT default.
        helper = re.findall(r"(?m)^inline int biasHintMode\(\) *\{[^{}\n]*\}[ \t]*$", c)
        require(len(helper) == 1, "Unknown biasHintMode definition in common.cuh")
        src += helper[0] + "\n"
    decl = fun.split("{", 1)[0].replace("inline void ", "void ")
    paired = route == "flash16" and "hPair" in fun
    if paired:
        # C209 adds a launch argument. Explicit specializations cannot repeat its default.
        require(decl.count("int mode, bool hPair = false)") == 1, "Unknown paired-head signature")
        decl = decl.replace("bool hPair = false)", "bool hPair)")
    if route == "flash16x2":
        require(
            "bool oddSolo = false, int useHacc = -1, int efOverride = -1)" in decl,
            "Unknown 4x2 launcher signature",
        )
        decl = decl.replace(
            "bool oddSolo = false, int useHacc = -1, int efOverride = -1)",
            "bool oddSolo, int useHacc, int efOverride)",
        )
    src += (
        decl.rstrip()
        + ";\n"
        + fun.replace("inline void " + name + "(", "inline void warp_stage_" + name + "(")
    )
    for n in [16, 32, 48, 64]:
        src += (
            decl.replace("template <int LAST>", "template <>").replace(
                name + "(", name + "<" + str(n) + ">("
            )
            + "{ warp_stage_"
            + name
            + "<"
            + str(n)
            + ">(p,sms,useRh,mode); }\n"
        )
    src += "}\n"
    if paired:
        require(src.count(">(p,sms,useRh,mode); }") == 4, "Unknown paired-head wrappers")
        src = src.replace(">(p,sms,useRh,mode); }", ">(p,sms,useRh,mode,hPair); }")
    if route == "flash16x2":
        src = src.replace(">(p,sms,useRh,mode); }", ">(p,sms,useRh,oddSolo,useHacc,efOverride); }")
    if route == "flashd16":
        src = src.replace(">(p,sms,useRh,mode); }", ">(p,sms); }")
    clean = files.copy()
    clean["af3/src/flash90.cuh"] = normalized.replace(fun, decl.rstrip() + ";\n").encode()
    return src, fp(clean)


def variant_block(s, route):
    """Recognize optional additional template families immediately above the existing launcher."""
    if route == "tok90":
        key = "inline void run2x2("
        a = s.index("\n}", s.index("inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid) {")) + 2
        pattern = r"\btok90_(?:5s[23]q|6wg2q)(?:_pv8t|_vt8)?K(?=\s*\()"
    else:
        key = "template <int LAST>\ninline void streamRows16_D16_4x2("
        a = span(s, "streamRows16_D16_4x2K")[2]
        pattern = r"\bstreamRows16_D16_4x[34]K(?=\s*\()"
    b = s.index(key, a)
    region = s[a:b]
    names = sorted(set(re.findall(pattern, re.sub(r"(?s)/\*.*?\*/|//[^\n]*", "", region))))
    if not names:
        require(not region.strip(), "Unrecognized code immediately before " + key)
        return s[:a] + "\n" + s[b:], "", "", []
    decl = region
    headers = region
    for k in names:
        i, j, z = span(region, k)
        require(span(s, k)[0] == a + i, "Ambiguous variant region for " + k)
        decl = decl.replace(region[i:z], region[i:j].rstrip() + ";")
        headers = headers.replace(region[i:z], "")
    require(
        "__global__" not in headers
        and "__device__ " not in headers.replace("__device__ __forceinline__", ""),
        "Only template kernels, layouts and inline helpers belong in the extra block",
    )
    require(
        not re.search(
            r"(?m)^\s*(?:extern|inline\s+(?!constexpr)|namespace|using\s+namespace|#\s*(?:define|undef|include|line))\b",
            headers,
        ),
        "Unexpected host or preprocessing declarations in variant block",
    )
    return s[:a] + "\n" + s[b:], decl, headers, names


def variant_headers(files, n, s, k):
    if n == "tok90":
        t = tok_headers(files, n, s, k)
        if k.startswith(("tok90_5s", "tok90_6wg2q")):
            t += variant_block(s, n)[2]
            if "WgRole7" in kernel(s, k) and "struct WgRole7 {" not in t:
                t += block(s, "struct WgRole7 {", "#endif")
        return t
    return heads(files, n, s, k) + variant_block(s, "flashd16")[2]


def tok_host_declarations(decl):
    """Device math helpers are compiled in each variant object. Keep host layouts and kernel declarations."""
    pattern = r"(?m)^(?:template[ \t]*<[^\n;{}]+>[ \t]*\n)?(?:__device__[ \t]+__forceinline__|FL90_DEVI)[ \t]+[A-Za-z_][\w:]*[ \t]+[A-Za-z_]\w*[ \t]*\([^#;{}]{0,1600}\)[ \t]*\{"

    def end_helper(start):
        same = decl.find("\n", start)
        if same < 0:
            same = len(decl)
        if decl[start:same].rstrip().endswith("}") and "{" not in decl[start:same]:
            return same
        end = decl.find("\n}", start)
        require(
            end >= start
            and not re.search(
                r"(?m)^(?:template|struct|class|static_assert|__global__|__device__|FL90_DEVI)\b",
                decl[start:end],
            ),
            "Unsupported inline device helper in token launcher",
        )
        return end + 2

    out = []
    pos = 0
    for m in re.finditer(pattern, decl):
        require(m.start() >= pos, "Nested inline helper")
        end = end_helper(m.end())
        require(
            decl[m.end() : end].count("{") + 1 == decl[m.end() : end].count("}"),
            "Unbalanced inline device helper",
        )
        out.append(decl[pos : m.start()])
        pos = end
    out.append(decl[pos:])
    return "".join(out)


def tok3_prefix(s):
    """Check the optional tail-template switch and the three private offsets before building the seven-tile launch."""
    a, b, z = span(s, "tok90R3OneWaveK")
    head = s[a:b]
    before = s[:a]
    if "bool SW = false" not in head:
        return before + head, ""
    extra = before[before.index("// (fable 12-19, SW = true,") :]
    rows = [line.split("//", 1)[0].strip() for line in extra.splitlines()]
    require(
        [x for x in rows if x]
        == [
            "constexpr int R3_SW_B2 = 64 * 32 * 2;",
            "constexpr int R3_SW_K = 2 * BIAS_B + R3_SW_B2;",
            "constexpr int R3_SW_V = R3_SW_K + 64 * 128;",
        ],
        "Unexpected token tile offsets",
    )
    require(head.count(", bool SW = false>") == 1 and "R3_SW_" not in s[z:], "Unknown token layout use")
    return before[: -len(extra)] + head.replace(", bool SW = false>", ">"), extra


def tok3_launch_signature(fun):
    """The short dispatcher only replaces runR3OneWave<7>. Preserve all other launch code."""
    gate = "    if constexpr (NTILES == 7) {\n"
    other = "    } else {\n      auto go9 = "
    require(fun.count(gate) == 1 and fun.count(other) == 1, "Unknown short token disjunction")
    a = fun.index(gate) + len(gate)
    b = fun.index(other)
    require(b > a, "Unexpected seven-tile launch order")
    return fun[:a] + fun[b:]


def tok3_check(base, inp):
    old = get(base, "tok90")
    s = get(inp, "tok90")
    layout = tok3_prefix(s)[1]
    if tok3_prefix(old)[1]:
        require(bool(layout), "Removing the short SW layout requires a fresh base")
    require(
        tok3_launch_signature(block(old, "inline void runR3OneWave(", "\n}"))
        == tok3_launch_signature(block(s, "inline void runR3OneWave(", "\n}")),
        "Only edit the seven-tile branch of runR3OneWave",
    )


def tok_epi_decl(s, fun):
    """Use the original split's runtime predicate for the selected token launcher."""
    if "tokH2EpiOn(" not in fun:
        return ""
    require(s.count("inline bool tokH2EpiOn() {") == 1, "Unknown token epilogue predicate")
    return "bool tokH2EpiOn();\n"


def tok_expand(files, short=False, vt=False, r4=False, full=False):
    s = get(files, "tok90")
    c = get(files, "common")
    f = get(files, "flash90")
    tc = get(files, "flash_tc5")
    require("#define LF_TLS\n" in c, "Unexpected driver storage model for STREAM")
    src = zy16_host(s) + "#include <type_traits>\n#include <array>\n#include <cstddef>\n"
    shift = "inline float tokPv8Shift()" in s and not (short or r4 or full)
    # C289 moved the gates out of runR4OneWave and into the shared R3/R4 anchor.
    guards = block(s, "inline void runR4OneWave(", "\n}") if r4 else s
    anchor = ""
    if (short or r4) and "tokS192DVal(" in guards:
        anchor = block(s, "inline float tokS192DVal(", "\n}")
        guards += anchor
    if shift or (not vt and "lfmath::allowApprox2" in guards):
        src += level2_guard(c)
    if not vt and "fp8TriHopper(" in guards:
        src += "bool fp8TriHopper();\n"
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += "\nnamespace tc5a {\n" + block(tc, "using EncodeFn =", ";") + "EncodeFn encoder();\n}\n"
    src += (
        "namespace fl90 {\n"
        + block(f, "constexpr int BQ =", ";")
        + block(f, "constexpr int BIAS_B =", ";")
        + "}\n"
    )
    src += s[s.index("namespace tk90 {") : s.index("inline LF_TLS bool TOK90_BIASPRE")]
    src += anchor
    if shift:
        src += block(s, "inline float tokPv8Shift()", "\n}")
    src += (
        block(s, "struct VtParams : Params {")
        + "\nextern float TOK90_E8, TOK90_VT8_SCALE;\nextern bool TOK90_RAN,TOK90_V256,TOK90_VT8_RAN;\nextern const uint8_t* TOK90_VT8;\n"
    )
    if not short and not vt and not r4:
        require(s.count("inline LF_TLS bool TOK90_BIASPRE = false;") == 1, "Unexpected token bias readiness flag")
        src += "extern bool TOK90_BIASPRE;\n"
    if not vt and not r4 and "TOK90_QK8" in s:
        for declaration in ("const uint8_t* TOK90_QK8 = nullptr", "bool TOK90_QK8_RAN = false"):
            require(
                s.count("inline LF_TLS " + declaration + ";") == 1,
                "Unexpected storage or type for the E4M3 token state",
            )
            src += "extern " + declaration.split(" = ")[0] + ";\n"
    if not vt and not r4 and "TOK90_BIAS8" in s:
        for declaration in ("const uint8_t* TOK90_BIAS8 = nullptr", "int TOK90_BIAS8_STRIDE = 0"):
            require(
                s.count("inline LF_TLS " + declaration + ";") == 1,
                "Unexpected storage or type for the 8-bit bias token state",
            )
            src += "extern " + declaration.split(" = ")[0] + ";\n"
    if not vt and not r4 and "TOK90_G8" in s:
        for declaration in ("const uint8_t* TOK90_G8 = nullptr", "bool TOK90_G8_RAN = false"):
            require(
                s.count("inline LF_TLS " + declaration + ";") == 1,
                "Unexpected storage or type for the 8-bit gate token state",
            )
            src += "extern " + declaration.split(" = ")[0] + ";\n"
    src += "bool tokPvHaccEnv();\nbool tok192aEnv();\nint tok2x2PipeEnv();\nbool tok7wg600Env();\nint tokDeviceSms();\nbool vt8_7wgOn();\nbool vt8Takes(int,int,int);\nCUtensorMapL2promotion tokKvL2p(int);\nCUtensorMapL2promotion tokBL2p(int);\n"
    if "tok16B8Env(" in s:
        src += "bool tok16B8Env();\n"
    src += block(s, "inline CUtensorMap tokMap3(", "\n}") + block(s, "inline bool tokMap4(", "\n}")
    if full:
        # Keep the split's existing Params ABI and both layouts in the fingerprint.
        # Only the bodies of the full-tile driver and its kernel may change.
        src += "bool useTokShortApprox();\n"
        src += block(s, "struct LayR3W {") + block(s, "struct LayR3W3 {")
        if "tok90R3FullW128K(" in s:
            # The W128 kernel stays in the split and in the source fingerprint.
            src += "bool tokS192ShortOn();\n" + block(s, "struct LayR3W_W128 {")
            start, body, _ = span(s, "tok90R3FullW128K")
            src += s[start:body].rstrip() + ";\n"
        i, j, z = span(s, "tok90R3FullK")
        src += s[i:j].rstrip() + ";\n"
        fun = block(s, "inline void runR3Full(", "\n}")
        src += tok_epi_decl(s, fun)
        proto = fun.split("{", 1)[0].removeprefix("inline ").rstrip()
        require(s.count(fun) == 1 and proto.count("(") == 1, "Unknown full R3 dispatcher")
        src += fun.replace("inline void runR3Full(", "inline void warp_stage_runR3Full(", 1)
        src += proto + " {warp_stage_runR3Full(qkvg,bias,stride,out,n,heads,rows,scale,qBias);}\n}\n"
        clean = files.copy()
        decl = fun.partition("{")[0] + ";\n"
        clean["af3/src/tok90.cuh"] = (s[:j] + s[z:]).replace(fun, decl, 1).encode()
        return src, fp(clean)
    if vt:
        # Keep the original one-wave dispatch. Allow edits to the V-transposed launcher body.
        for marker in ("static constexpr int VT_RAW =", "static constexpr int VT_SLAB ="):
            src += block(s, marker, ";")
        for marker in ("struct LayR3W {", "struct R3VtParams : R2TailParams {", "struct LayR3VT {"):
            src += block(s, marker)
        i, j, z = span(s, "tok90R3_pv8tK")
        src += s[i:j].rstrip() + ";\n"
        fun = block(s, "inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid) {", "\n}")
        require(s.count(fun) == 1, "Unknown transposed token launcher")
        src += fun.replace("inline void launchR3Pv8t(", "inline void warp_stage_launchR3Pv8t(", 1)
        src += "void launchR3Pv8t(const R2TailParams& pt, dim3 grid) {warp_stage_launchR3Pv8t(pt, grid); }\n}\n"
        clean = files.copy()
        decl = fun.partition("{")[0] + ";\n"
        clean["af3/src/tok90.cuh"] = (s[:j] + s[z:]).replace(fun, decl, 1).encode()
        return src, fp(clean)
    if r4:
        # Keep the 80-CTA fallback and its layout bound to the original split.
        # Allow the launcher body and the existing ten R4_128 bodies. Keep their signatures.
        src += "extern bool TOK90_BIASPRE;\nbool useTokShortApprox();\nbool tokS192ShortOn();\n"
        if "inline bool tokR4LongTail(" in s:
            src += block(s, "inline bool tokR4LongTail(", "}").replace("inline bool tokR4LongTail(", "static inline bool tokR4LongTail(", 1)
        src += block(s, "struct LayR4W {")
        a, b, _ = span(s, "tok90R4OneWaveK")
        src += s[a:b].rstrip() + ";\n"
        i, j, z = span(s, "tok90R4_128ctaK")
        la = s.rindex("\ntemplate", 0, s.index("struct LayR4_128T {")) + 1
        require("using LayR4_128 = LayR4_128T<false>;" in s[la:i] and "__global__" not in s[la:i],
                "Unsupported R4 layout")
        src += s[la:j].rstrip() + ";\n"
        fun = block(s, "inline void runR4OneWave(", "\n}")
        src += tok_epi_decl(s, fun)
        proto = fun.split("{",1)[0].removeprefix("inline ").rstrip()
        require(s.count(fun) == 1 and proto.count("(") == 1, "Unknown R4 dispatcher")
        src += fun.replace("inline void runR4OneWave(", "inline void warp_stage_runR4OneWave(",1)
        src += proto + " {warp_stage_runR4OneWave(qkvg,bias,stride,out,n,heads,rows,scale,qBias);}\n}\n"
        clean = files.copy()
        decl = fun.partition("{")[0] + ";\n"
        edited = (s[:j] + s[z:]).replace(fun, decl, 1)
        clean["af3/src/tok90.cuh"] = tok_pv_signature(edited).encode()
        return src, fp(clean)
    if short:
        # Strong replacement restricted to the seven-tile specialization. Retain the
        # original nine-tile path and its callers, including any callable short fallback.
        src += "extern bool TOK90_BIASPRE;\nbool useTokShortApprox();\nbool tokS192ShortOn();\nvoid launchR3Pv8t(const R2TailParams&,dim3);\n"
        src += block(s, "struct LayR3W {") + block(s, "struct LayR3W3 {")
        name = "runR3OneWave"
        h = "template <int NTILES = 9>\n"
        fun = block(s, "inline void " + name + "(", "\n}")
        proto = fun.split("{", 1)[0].removeprefix("inline ").rstrip()
        require(h + fun in s and s.count(fun) == 1 and proto.count("(") == 1, "Unknown short dispatcher")
        src += tok_epi_decl(s, fun)
        if "tokG8ShortOn(" in fun:
            # C290's tk90 prefix already includes tokG8Env. Copy only missing one-line predicates.
            for key in ("tokG8Env", "tokG8ShortOn"):
                decl = "inline bool " + key + "()"
                require(s.count(decl) == 1, "Unknown token gate predicate " + key)
                line = block(s, decl, "\n").rstrip()
                require(re.fullmatch(re.escape(decl) + r"[ \t]*\{[^{}\n]*\}", line), "Expected one-line " + key)
                if decl not in src:
                    src += line + "\n"
        if "tok90R400_128ctaK" in fun:
            # tok3 retains the original R400 kernels. tok400 uses the same launcher and replaces them.
            signature = "__global__ void __launch_bounds__(LayR400_128::THREADS, 1) tok90R400_128ctaK(const __grid_constant__ R2TailParams p)"
            require(s.count("\n" + signature + " {") == 1 and "tok90R400_128ctaK<" not in fun,
                    "Expected the C209 single-instance 400-token kernel")
            src += block(s, "struct LayR400_128 {") + signature + ";\n"
        if "tok90R400_128ctaB8K" in fun:
            sig_b8 = "__global__ void __launch_bounds__(LayR400_128B8::THREADS, 1) tok90R400_128ctaB8K(const __grid_constant__ R2TailParams p)"
            require(s.count("\n" + sig_b8 + " {") == 1 and "tok90R400_128ctaB8K<" not in fun,
                    "Expected the 16a2 B8 400-token kernel")
            src += block(s, "struct LayR400_128B8 {") + sig_b8 + ";\n"
        if "tok90R400_128E8K" in fun:
            ea, eb, _ = span(s, "tok90R400_128E8K")
            src += block(s, "template <bool B8>\nstruct LayR400_128E8 {") + s[ea:eb].rstrip() + ";\n"
        i, j, z = span(s, "tok90R3OneWaveK")
        src += s[i:j].rstrip() + ";\n"
        src += (
            h
            + proto
            + ";\n"
            + h
            + fun.replace("inline void " + name + "(", "inline void warp_stage_" + name + "(", 1)
        )
        src += (
            "template <> "
            + proto.replace(name + "(", name + "<7>(")
            + "{warp_stage_"
            + name
            + "<7>(qkvg,bias,stride,out,n,heads,rows,scale,qBias);}\n}\n"
        )
        clean = files.copy()
        clean["af3/src/tok90.cuh"] = (tok3_prefix(s)[0] + s[z:]).replace(fun, proto + ";\n").encode()
        return src, fp(clean)
    src += (
        block(s, "template <bool PIPE = false>\nstruct Lay2x2 {")
        + block(s, "static constexpr int VT_RAW", ";")
        + block(s, "static constexpr int VT_SLAB", ";")
    )
    for x in ["Lay5Wg", "Lay6Wg", "Lay7Wg", "Lay5WgVT", "Lay6WgVT", "Lay7WgVT"]:
        src += block(s, "struct " + x + " {")
    for k in [
        "tok90_2x2K",
        "tok90_5wgK",
        "tok90_6wgK",
        "tok90_7wg600K",
        "tok90_5wg_pv8tK",
        "tok90_6wg_pv8tK",
        "tok90_7wg600_pv8tK",
    ]:
        i, j, z = span(s, k)
        src += s[i:j].rstrip() + ";\n"
    s, declared, _, _ = variant_block(s, "tok90")
    src += tok_host_declarations(declared)
    if "inline int tok5s3qGenEnv(" in s:
        src += block(s, "inline int tok5s3qGenEnv(", "}").replace("inline int tok5s3qGenEnv(", "static inline int tok5s3qGenEnv(", 1)
    if "inline int tok5s3qLw32Env(" in s:
        src += block(s, "inline int tok5s3qLw32Env(", "}").replace("inline int tok5s3qLw32Env(", "static inline int tok5s3qLw32Env(", 1)
    if "inline bool tok5s3qLw32Env(" in s:
        src += block(s, "inline bool tok5s3qLw32Env(", "}").replace("inline bool tok5s3qLw32Env(", "static inline bool tok5s3qLw32Env(", 1)
    fun = block(s, "inline void run2x2(", "\n}")
    if "tokPv8E5On(" in fun:
        src += block(s, "inline bool tokPv8E5On()", "\n}")
    src += tok_epi_decl(s, fun)
    decl = fun.split("{", 1)[0].removeprefix("inline ")
    src += (
        fun.replace("inline void run2x2(", "inline void warp_stage_run2x2(")
        + decl
        + "{warp_stage_run2x2(qkvg,bias,stride,out,n,heads,rows,scale,qBias);}\n}\n"
    )
    normalized = s.replace(fun, decl.rstrip() + ";\n")
    for k in [
        "tok90_5wgK",
        "tok90_5wg_pv8tK",
        "tok90_6wgK",
        "tok90_6wg_pv8tK",
        "tok90_7wg600K",
        "tok90_7wg600_pv8tK",
        "tok90_2x2K",
    ]:
        i, j, z = span(normalized, k)
        normalized = normalized[:j] + normalized[z:]
    clean = files.copy()
    clean["af3/src/tok90.cuh"] = normalized.encode()
    return src, fp(clean)


def tok_headers(files, n, s, k):
    t = heads(files, n, s, k)
    if k in ("tok90R400_128ctaK", "tok90R400_128E8K"):
        for pack in ("r400PackA", "r400PackB"):
            t += block(s, "__host__ __device__ constexpr uint32_t " + pack + "(", "\n}")
    if k == "tok90R400_128ctaK":
        t += block(s, "struct LayR400_128 {")
    if k == "tok90R400_128E8K":
        t += block(s, "template <bool B8>\nstruct LayR400_128E8 {")
    if k == "tok90_2x2K":
        t += block(s, "template <bool PIPE = false>\nstruct Lay2x2 {")
    if k in ("tok90R3OneWaveK", "tok90R3FullK"):
        t += block(s, "struct LayR3W {") + block(s, "struct LayR3W3 {")
        if k == "tok90R3OneWaveK":
            t += tok3_prefix(s)[1]
    if k in ["tok90_5wgK", "tok90_5wg_pv8tK"] or k.startswith(("tok90_5s", "tok90_6wg2q")):
        t += block(s, "struct Lay5Wg {")
    if k in [
        "tok90_5wgK",
        "tok90_5wg_pv8tK",
        "tok90_6wgK",
        "tok90_7wg600K",
        "tok90R4_128ctaK",
        "tok90R400_128ctaK",
        "tok90R400_128E8K",
        "tok90R3OneWaveK",
        "tok90R3FullK",
        "tok90_2x2K",
    ] or k.startswith(("tok90_5s", "tok90_6wg2q")):
        if "FL90_DEVI uint32_t tokEx2h2(" not in t:
            t += "#if LF_FL90\n" + block(
                s, "template <bool APPROX>\nFL90_DEVI uint32_t tokEx2h2(", "#endif"
            )
    return t


def affn_exact_pack(s):
    """Isolate the optional packer paired with the split n64 projection."""
    decl = "__global__ void packAtomFfnWUpHK(const half* __restrict__ w, half* __restrict__ out, int H) {"
    require(s.count(decl) == 1, "Unknown packed half-tile declaration")
    return block(s, decl, "\n}")


def affn_fusion_declarations(s, launchers):
    """Reuse the split's fused FFN/QKV kernels and shared state in the focused host object."""
    if not re.search(r"\b(?:FUSEQ|QKV_PACKED8?|fuseQkvRoute|fuseMismatch)\b", launchers):
        return ""
    records = ("struct LnQParams : LnParams {", "struct FuseQRec {", "struct FuseQ {")
    variables = (
        "FuseQ FUSEQ",
        "std::map<const half*, half*>* QKV_PACKED",
        "std::map<const half*, uint8_t*>* QKV_PACKED8",
    )
    lines = s.splitlines()
    out = ""
    for rec in records:
        require(lines.count(rec) == 1, "Unsupported atom fusion record " + rec)
        out += block(s, rec)
    for var in variables:
        decl = "inline LF_TLS " + var + (";" if var == variables[0] else " = nullptr;")
        require(lines.count(decl) == 1, "Unsupported atom fusion state " + var)
        out += "extern LF_TLS " + var + ";\n"
    for proto in ("inline int fuseQkvRoute(int A, int q1, const half* qg, const half* kv)", "[[noreturn]] inline void fuseMismatch()"):
        require(lines.count(proto + " {") == 1,
                "Unsupported atom fusion helper " + proto)
        out += proto.replace("inline ", "") + ";\n"
    for kernel_name in ("atomFfnQkv90LnK", "atomFfnQkv90Ln2K"):
        if kernel_name + "<" in launchers:
            a, b, _ = span(s, kernel_name)
            out += s[a:b].rstrip() + ";\n"
    return out


def affn_start_declarations(s, launchers):
    if "STARTQ" not in launchers:
        return ""
    record = "struct StartRec {"
    param = "struct QkvStParams : QkvLnParams {"
    route = "inline int startRoute(int A, int q1, const half* qg, const half* kv)"
    require(all(s.count(marker) == 1 for marker in (
        record, param, route + " {", "inline LF_TLS StartRec STARTQ;", "inline void startFlush() {"
    )), "Unsupported atom start fusion layout")
    out = block(s, record) + block(s, param) + "extern LF_TLS StartRec STARTQ;\n"
    out += route.removeprefix("inline ") + ";\n" + block(s, "inline void startFlush() {", "\n}")
    if "atomSt16On(" in launchers:
        require(s.count("inline bool atomSt16On() {") == 1, "Unsupported atom start precision")
        out += "bool atomSt16On();\n"
    for name in ("atomQkvSt90LnK", "atomQkvSt90Ln2K"):
        if name + "<" in launchers:
            a, b, _ = span(s, name)
            out += s[a:b].rstrip() + ";\n"
    return out


def affn_output_args(s, qkv):
    """Recognize the two extra outputs for deferred atom starts and skipped float writes."""
    marker = "inline void runQkvLn(" if qkv else "inline void runLn("
    require(s.count(marker) == 1, "Ambiguous atom launcher")
    params = " ".join(s.split(marker, 1)[1].split(")", 1)[0].split())
    if qkv:
        base = "const __nv_bfloat16* act16 = nullptr"
        extra = "__nv_bfloat16* stActOut16 = nullptr, bool* didStAct16 = nullptr"
        names = ["stActOut16", "didStAct16"]
    else:
        base = "bool* didActOut16 = nullptr"
        extra = "bool skipAct32 = false, bool* didSkipAct32 = nullptr"
        names = ["skipAct32", "didSkipAct32"]
    if params.endswith(base):
        return []
    require(params.endswith(base + ", " + extra), "Unknown atom launcher output arguments")
    return names


AFFN_FLAGS = ("DIFF_LATE_1A", "ATOM_FFN_E8_USED")


def affn_host(files, qkv=False):
    """Preserve the public launcher ABI and isolate all of its local static variables."""
    s = get(files, "atomffn90ln")
    t = get(files, "atomffn90t")
    ef = files["ef2/src/atomffn90.cuh"].decode()
    c = get(files, "common")
    fun = block(s, "inline void runLn(", "\n}")
    head = fun.split("{", 1)[0].removeprefix("inline ").rstrip()
    src = (
        pre(files)
        + """
#include <vector>
#include <map>
#include <functional>
#include <mutex>
#include <algorithm>
#include <array>
#include <string>
extern std::vector<std::function<void()>> FORGET_HOOKS;
[[noreturn]] void lfExit(int);
template<class T> T* wpool(size_t);
bool pdlOn();
bool pdlNow();
namespace tri90 {int smCount();}
"""
    )
    launchers = fun + (block(s, "inline void runQkvLn(", "\n}") if qkv else "")
    for flag in AFFN_FLAGS:
        if "lfmath::" + flag in launchers:
            require(c.count(f"inline LF_TLS bool {flag} = false;") == 1, "Unknown atom flag " + flag)
            src += f"namespace lfmath {{ extern LF_TLS bool {flag}; }}\n"
    if "lfmath::allowApprox2" in launchers:
        require("#define LF_TLS\n" in c and allow_approx_definition(c), "Unknown atom approximation flags")
        src += "namespace lfmath { extern int APPROX_MODE; }\n" + level2_guard(c)
    if "fp8TriHopper(" in launchers:
        src += "bool fp8TriHopper();\n"
    for helper, header in [("absMaxHK", "triin90"), ("transW1e4K", "pair90")]:
        if "tri90::" + helper + "<<<" in launchers:
            tri = files["ef2/src/" + header + ".cuh"].decode()
            proto = block(tri, "__global__ void " + helper + "(", "{").rstrip("{\n ")
            src += "namespace tri90 { " + proto + "; }\n"
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += "extern LF_TLS cudaStream_t STREAM;\n"
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += (
        "namespace tc5a {\n"
        + block(get(files, "flash_tc5"), "inline CUtensorMap map3(", "{")
        .removeprefix("inline ")
        .rstrip("{\n ")
        + ";\n}\n"
    )
    src += ef[ef.index("namespace affn90 {") : ef.index("struct Params {")]
    src += (
        block(s, "struct LnParams {")
        + block(s, "inline bool atomLnInterleaved(", "\n}")
        + block(s, "inline bool atomG306bOn(", "\n}")
    )
    if "inline bool atomPf1On(" in s:
        src += "static " + block(s, "inline bool atomPf1On(", "\n}")
    if "atomFfnLate1AOn(" in launchers:
        # The driver reads this same cached environment switch. Keep external inline linkage.
        src += block(s, "inline bool atomFfnLate1AOn()", "\n}")
    src += affn_fusion_declarations(s, launchers)
    # Reuse the split's atom-path policy, including its precision guard.
    for helper in ("atomsAsNRule", "atomFfnKeepsF16"):
        marker = "inline bool " + helper + "("
        if marker in s:
            decl = block(s, marker, "{").split("{", 1)[0].strip()
            src += decl.removeprefix("inline ") + ";\n"
    src += "bool atomsAsN(size_t);\n" + block(
        t, "template <int NA, bool HAS_TR2, bool SACT = false, bool REG_ACT = false> struct TLay {"
    )
    for v, name in [
        (s, "packAtomFfnWAttUp3K"),
        (s, "packAtomFfnWUp3K"),
        (ef, "packAtomFfnWAttUpK"),
        (ef, "packAtomFfnWUpK"),
        (ef, "packAtomFfnWDnK"),
    ]:
        src += block(v, "__global__ void " + name + "(", "{").rstrip("{\n ") + ";\n"
    if "packAtomFfnE8K<<<" in fun:
        src += block(s, "__global__ void packAtomFfnE8K(", "{").rstrip("{\n ") + ";\n"
    if "atomFfn90Ln2K(" in s:
        src += block(s, "struct Ln2Lay {")
    for v, name in [(s, "atomFfn90LnK"), (t, "atomFfn90LnTK")] + (
        [(s, "atomFfn90Ln2K")] if "atomFfn90Ln2K(" in s else []
    ):
        a, b, _ = span(v, name)
        src += v[a:b].rstrip() + ";\n"
    if "atomFfn90Ln2XK(" in s:
        a, b, _ = span(s, "atomFfn90Ln2XK")
        src += s[a:b].rstrip() + ";\n"
    if "atomFfn90Ln2EK(" in s:
        a, b, _ = span(s, "atomFfn90Ln2EK")
        src += s[a:b].rstrip() + ";\n" + affn_exact_pack(s).split("{", 1)[0].rstrip() + ";\n"
    if qkv:
        src += block(s, "struct QkvLnParams {") + block(s, "static constexpr int Q4LN_SMEM =", ";")
        src += block(t, "static constexpr int Q4LNT_SMEM =", ";")
        src += block(s, "__global__ void packAtomQkv4WK(", "{").rstrip("{\n ") + ";\n"
        if "atomQkv90Ln2K(" in s:
            src += block(s, "struct Q2Lay {")
        for v, name in [(s, "atomQkv90LnK"), (t, "atomQkv90LnTK")] + (
            [(s, "atomQkv90Ln2K")] if "atomQkv90Ln2K(" in s else []
        ):
            a, b, _ = span(v, name)
            src += v[a:b].rstrip() + ";\n"
        qfun = block(s, "inline void runQkvLn(", "\n}")
        src += affn_start_declarations(s, qfun)
        qhead = qfun.split("{", 1)[0].removeprefix("inline ").rstrip()
        qargs = "act,prevY,prevGate,prevMask,qScale,qShift,kScale,kShift,xqIn,xkIn,qg,kv,wq,wg,wk,wv,A,q1,eps,preNormed,qScSh16,kScSh16,act16"
        qargs = ",".join([qargs] + affn_output_args(s, True))
        src += qfun.replace("inline void runQkvLn(", "inline void warp_stage_runQkvLn(", 1)
        src += qhead + " {warp_stage_runQkvLn(" + qargs + ");}\n"
    args = [
        "act",
        "y",
        "gate",
        "scale",
        "shift",
        "out",
        "wtr2",
        "wup",
        "wdn",
        "tg",
        "postMask",
        "A",
        "q1",
        "H",
        "eps",
        "up",
        "roundOut",
        "act16Out",
        "scSh16",
        "gate16",
        "tg16",
        "actIn16",
        "actOut16",
        "didActOut16",
    ]
    args.extend(affn_output_args(s, False))
    src += fun.replace("inline void runLn(", "inline void warp_stage_runLn(", 1)
    src += head + " {warp_stage_runLn(" + ",".join(args) + ");}\n}\n"
    return src


def affn_delta(base, inp, qkv):
    """Allow atom kernel body and dispatcher changes. Validate each additional two-block layout."""
    s = get(inp, "atomffn90ln")
    prior = get(base, "atomffn90ln")
    orig = ["atomFfn90LnK"] + (["atomQkv90LnK"] if qkv else [])
    additions = {
        "atomFfn90Ln2K": ("Ln2Lay", "LnParams"),
        "atomFfn90Ln2EK": (None, "LnParams"),
        "atomFfn90Ln2XK": (None, "LnParams"),
    }
    if qkv:
        additions["atomQkv90Ln2K"] = ("Q2Lay", "QkvLnParams")
    fns = ["runLn"] + (["runQkvLn"] if qkv else [])

    def present(t):
        return {k for k in additions if k + "(" in t}

    old = present(prior)
    new = present(s)
    require(old <= new, "Do not remove existing atom kernels")
    if new & {"atomFfn90Ln2EK", "atomFfn90Ln2XK"}:
        require("atomFfn90Ln2K" in new, "The exact atom kernel needs Ln2Lay")
    require(
        ("packAtomFfnWUpHK(" in s) == ("atomFfn90Ln2EK" in new), "Use the exact atom kernel with its packer"
    )
    require("warp_stage_" not in s, "Reserved atom launcher identifier")
    active = orig + sorted(new)

    def normalized(files):
        a = get(files, "atomffn90ln")
        for k in sorted(present(a) - old):
            layout, param = additions[k]
            require(
                "__global__ void __launch_bounds__(256, 2) "
                + k
                + "(const __grid_constant__ "
                + param
                + " p) {"
                in a,
                "Unrecognized two-block kernel",
            )
            if layout:
                a = a.replace(block(a, "struct " + layout + " {"), "", 1)
            elif k == "atomFfn90Ln2EK":
                a = a.replace(affn_exact_pack(a), "", 1)
            a = a.replace(kernel(a, k), "", 1)
        a = trim(a, orig + sorted(old))
        if present(get(files, "atomffn90ln")) - old:
            marker = '#include "atomffn90t.cuh"'
            before = trim(prior, orig + sorted(old)).split(marker, 1)[0]
            require(
                a.count(marker) == 1 and a.startswith(before), "Unexpected changes in the old atom kernels"
            )
            insert = a[len(before) : a.index(marker)]
            rows = [x.split("//", 1)[0].strip() for x in insert.splitlines()]
            require(
                all(not x or re.fullmatch(r"static_assert\([^{};]*\);", x) for x in rows),
                "Unsupported changes around the new atom kernels",
            )
            a = before + a[a.index(marker) :]
        t = a
        for fn in fns:
            body = block(t, "inline void " + fn + "(", "\n}")
            t = t.replace(body, body.split("{", 1)[0] + ";")
        d = files.copy()
        d["af3/src/atomffn90ln.cuh"] = t.encode()
        return d

    require(
        normalized(base) == normalized(inp),
        "Unexpected changes outside the atom kernels and their launchers",
    )
    require(
        re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", s)
        == re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", prior),
        "Unsupported atom directive",
    )
    changed = {k for k in active if k in orig or k in old if kernel(prior, k) != kernel(s, k)}
    return active, changed, new - old


def launcher_diagnostics(text):
    """Use a stable diagnostic label for temporary host wrappers, preserving line numbers.
    Unknown macros and other path uses remain ineligible for object caching.
    """
    for known in (
        '#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \\\n  fprintf(stderr, "CUDA %s at %s:%d\\n", cudaGetErrorString(e_), __FILE__, __LINE__); lfExit(1); } } while (0)',
        '#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \\\n  fprintf(stderr, "cuBLAS %d at %s:%d\\n", (int)s_, __FILE__, __LINE__); lfExit(1); } } while (0)',
    ):
        if text.count(known) == 1:
            text = text.replace(known, known.replace("__FILE__", '"warp-quick/launcher.cu"'))
    return text


def affn_list(base, inp, p0, exe, args, flags, wd, bank):
    """Dispatch the 64-row FFN and optionally the QKV projections."""
    route = args.dispatcher
    qkv = route == "atomqkv"
    kernels, edited, added = affn_delta(base, inp, qkv)
    host0 = affn_host(base, qkv)
    host = affn_host(inp, qkv)
    require(
        host.count("warp_stage_runLn(") == 2 and (not qkv or host.count("warp_stage_runQkvLn(") == 2),
        "Reserved atom launcher identifier",
    )
    current = get(inp, "atomffn90ln")
    expected = {
        "_ZN6affn905runLnEPfPK6__halfPKfS5_S5_PS1_S3_S3_S3_S5_S5_iiifbbS6_PK5uint4S3_S3_PK13__nv_bfloat16PSA_Pb"
        + ("bSE_" if affn_output_args(current, False) else "")
    }
    if qkv:
        expected.add(
            "_ZN6affn908runQkvLnEPfPK6__halfPKfS5_S5_S5_S5_S5_S3_S3_PS1_S6_S3_S3_S3_S3_iifbPK5uint4S9_PK13__nv_bfloat16"
            + ("PSA_Pb" if affn_output_args(current, True) else "")
        )
    src = wd / "launcher.cu"
    obj = wd / "launcher.o"
    replace(src, launcher_diagnostics(host))
    active = {"atomffn90ln": kernels}
    with ThreadPoolExecutor(1) as audit:
        inventory = audit.submit(resource_table, exe)
        dt, hit = bank.compile(flags, src, obj, wd / "host.log")
        resources = inventory.result()

    def names(p, tag):
        return {
            v[-1]
            for row in capture(["nm", str(p)]).splitlines()
            if len(v := row.split()) >= 2 and v[-2] == tag
        }

    keys = names(obj, "T")
    require(
        keys == expected and keys <= names(p0, "W"),
        "Need unchanged weak atom launchers: " + str(sorted(keys)[:2]),
    )
    state = {"STREAM", "FORGET_HOOKS"}
    if "lfmath::allowApprox2" in host:
        state.add("_ZN6lfmath11APPROX_MODEE")
    for flag in AFFN_FLAGS:
        if "lfmath::" + flag in host:
            state.add(f"_ZN6lfmath{len(flag)}{flag}E")
    for name in ("FUSEQ", "STARTQ", "QKV_PACKED", "QKV_PACKED8"):
        if re.search(r"\b" + name + r"\b", host):
            state.add("_ZN6affn90" + str(len(name)) + name + "E")
    require(state <= names(obj, "U") and state <= names(p0, "u"), "Atom driver must share stream, hooks and fusion state")
    spec = gather_specs(obj, active)
    raw = sorted(k for k in names(obj, "U") if any(n in k for n in active["atomffn90ln"]))
    require(len(raw) > 0, "No atom kernel dependencies")
    demangled = capture(["c++filt", *raw]).splitlines()
    deps = {
        v.split("(", 1)[0].removeprefix("void affn90::").replace(" ", ""): u for u, v in zip(raw, demangled)
    }
    offered = {signature(v) for vv in spec.values() for v in vv}
    require(len(raw) == len(offered) and set(deps) == offered, "Unexpected atom template names")
    pack = "packAtomFfnWUpHK"
    if "atomFfn90Ln2EK" in kernels:
        found = [n for n in names(obj, "U") if pack in n]
        require(
            len(found) == 1
            and capture(["c++filt", found[0]]).strip()
            == "affn90::packAtomFfnWUpHK(__half const*, __half*, int)",
            "Unrecognized atom packer ABI",
        )
        deps[pack] = found[0]
        offered.add(pack)
    new = {k for k, v in deps.items() if v not in resources}
    require(
        set(spec) == set(kernels) and added <= {k.split("<")[0] for k in new}, "Unreferenced atom kernel"
    )
    offered0 = offered - new
    chosen = new | (query(offered, args.focus) if args.focus else (set() if args.new_only else offered))
    require(all(v in resources or k in chosen for k, v in deps.items()), "Missing atom dependency")
    omitted = sorted(k for k in offered0 - chosen if k.split("<")[0] in edited)
    if omitted:
        require(args.list or args.focus, "Old atom body edits need explicit --focus or remove --new-only")
        log("Reusing atom variants with body edits: " + ", ".join(omitted))
    if args.list:
        for k in sorted(offered):
            log(("new " if k in new else "rebuild " if k in chosen else "reuse ") + k)
        return None
    require(chosen or host != host0, "Select one or more atom variants to rebuild or change the launch")
    group = body_jobs(inp, active, {k: [v for v in vv if signature(v) in chosen] for k, vv in spec.items()})
    if pack in chosen:
        # The new packer is a namespaced non-template kernel. Compile it together with its consumer.
        s = get(inp, "atomffn90ln")
        group[pack] = (pre(inp) + "namespace affn90 {\n" + affn_exact_pack(s) + "}\n", "")
    require(set(group) == chosen, "Atom selection mismatch")
    log(f"{route} launcher {dt:.3f} s, rebuilding {len(group)} of {len(deps)} variants.")
    meta = dict(
        route=route,
        dispatchers=sorted(keys),
        host_cache_hit=hit,
        host_seconds=dt,
        host_sha256=sha(obj),
        host_changed=host != host0,
        dependencies=deps,
        reused=sorted(offered0 - chosen),
        new=sorted(new),
        ignored_edits=omitted,
    )
    return obj, group, resources, meta


def atom_extract(files):
    """Preserve the device layout switch across the packer and all consumer specializations."""
    s = get(files, "atom")
    c = get(files, "common")
    name = "packAtomPairLogitsMMA"
    packed = name + "K_H2"
    other = name + "K"
    k = "atomAttentionMMA1WH2"
    a, b, d = span(s, k)
    kern = block(s, "__global__ void " + packed + "(", "\n}")
    alt = block(s, "__global__ void " + other + "(", "\n}")
    fun = block(s, "inline void " + name + "(", "\n}")
    require(s.count(kern) == s.count(fun) == 1 and fun.count(packed) == 1, "Unknown packed atom launcher")

    def declare(t):
        return t.split("{", 1)[0].rstrip() + ";\n"

    clean = files.copy()
    norm = s[:b] + "{}" + s[d:]
    clean["af3/src/atom.cuh"] = norm.replace(kern, declare(kern)).encode()

    def defs(t):
        return re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", t)

    choices = defs(s[b:d])
    require(
        all(re.fullmatch(r"#define AF3_ATOM_PL4(?:_PF)? [014]", line) for line in choices)
        and not defs(kern),
        "Unsupported directives in atom kernels",
    )
    require(len({x.split()[1] for x in choices}) == len(choices), "Duplicate packed atom switch")
    require(
        all(x.count("AF3_ATOM_PL4") == 0 for x in [s[:b], s[d:].replace(kern, "")]),
        "Unsupported atom layout switch",
    )
    require(
        ("AF3_ATOM_PL4" in s[b:d]) == ("AF3_ATOM_PL4" in kern)
        and (not choices or any(x.startswith("#define AF3_ATOM_PL4 ") for x in choices)),
        "Mismatched layout switch",
    )
    host = (
        pre(files)
        + """
#include <vector>
#include <string>
[[noreturn]] void lfExit(int);
template<class T> T* scratch(const std::string&,size_t,bool=true);
bool atomAttH2On();
bool atomU4On();
"""
    )
    host += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    host += "extern LF_TLS bool ATOM_HALF;\nextern LF_TLS cudaStream_t STREAM;\n"
    host += (
        block(s, "struct Gather {", "; };")
        + block(s, "inline Gather gatherOf(", "{").removeprefix("inline ").rstrip("{\n ")
        + ";\n"
    )
    host += (
        block(c, "inline unsigned blocks(size_t n,", "\n")
        + declare(kern)
        + declare(alt)
        + fun.removeprefix("inline ")
    )
    dev = heads(files, "atom", s, k) + "\n".join(choices) + "\n" + kern
    return fp(clean), host, dev


def atom_list(base, inp, p0, exe, args, flags, wd, bank):
    require(
        not args.new_only and not args.focus,
        "Use --dispatcher atompl without --new-only or --focus. Packer and all H2 variants must agree.",
    )
    h0, host0, gpu0 = atom_extract(base)
    h, host, gpu = atom_extract(inp)
    require(h == h0 and host == host0, "Changes outside the H2 consumer or packer body require a new base.")
    k = "packAtomPairLogitsMMAK_H2"
    cons = "atomAttentionMMA1WH2"
    target = "_Z25packAtomPairLogitsMMAK_H2PKfS0_S0_P5uint2iibPKiS0_"
    expected = "_Z21packAtomPairLogitsMMARKSt6vectorIPfSaIS0_EEPKfS6_iiiiib"
    f = wd / "launcher.cu"
    obj = wd / "launcher.o"
    replace(f, launcher_diagnostics(host))
    active = {"atom": [cons]}
    specs = gather_specs(p0, active)
    group = body_jobs(inp, active, specs)
    with ThreadPoolExecutor(1) as audit:
        inventory = audit.submit(resource_table, exe)
        dt, hit = bank.compile(flags, f, obj, wd / "host.log")
        resources = inventory.result()

    def names(p, tag):
        return {
            v[-1]
            for row in capture(["nm", str(p)]).splitlines()
            if len(v := row.split()) >= 2 and v[-2] == tag
        }

    keys = names(obj, "T")
    require(keys == {expected} and keys <= names(p0, "W"), "Need an unchanged weak atom host entry")
    state = {"STREAM", "ATOM_HALF"}
    require(
        state <= names(obj, "U") and state <= names(p0, "u"), "Atom driver must share stream and ATOM_HALF"
    )
    require(
        target in names(obj, "U") and target in resources and target in names(p0, "T"),
        "Unrecognized atom packer",
    )
    raw = sorted(k for k in names(p0, "U") if cons in k)
    demangled = capture(["c++filt", *raw]).splitlines()
    deps = {v.split("(", 1)[0].removeprefix("void ").replace(" ", ""): u for u, v in zip(raw, demangled)}
    require(
        len(raw) == len(group) == 4
        and set(deps) == set(group)
        and set(raw) == {k for k in resources if cons in k},
        "Expected all four atom attention variants",
    )
    group[k] = (gpu, "")
    deps[k] = target
    log(f"atompl host object {dt:.3f} s, rebuilding the packer and all four matching atom consumers.")
    if args.list:
        for label in sorted(group):
            log("rebuild " + label)
        return None
    meta = dict(
        route="atompl",
        dispatchers=sorted(keys),
        host_cache_hit=hit,
        host_seconds=dt,
        host_sha256=sha(obj),
        host_changed=False,
        dependencies=deps,
        reused=[],
        new=[],
        ignored_edits=[],
        packer=target,
    )
    return obj, group, resources, meta


def atom_refs(out, dispatch, new):
    pack = dispatch["packer"]
    bound = stage_refs(out, dispatch, {pack: new[pack]})
    seen = set(next(iter(dispatch["linked_callers"].values())))
    require(
        all(any(z in item for item in seen) for z in ("prepareEncoder", "prepareDecoder")),
        "Both atom producers must use the replacement",
    )
    used = sp_refs(out, {k: v for k, v in new.items() if k != pack})
    require(len(used) == 4, "Not all atom consumers have been updated")
    return {**bound, **used}


def tin_extract(files):
    """Extract the original or the templated three-warpgroup launcher. The private struct name prevents collisions."""
    s = get(files, "tout90")
    c = get(files, "common")
    name = "runGatedTin16_3WG"
    k = "toutgTin90K16_3WG"

    def section(t, start, end):
        i = t.index(start)
        return t[i : t.index(end, i)]

    params = block(s, "struct ParamsTT16_3 {")
    kern = block(s, "__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) " + k + "(", "\n}")
    fun = block(s, "inline bool " + name + "(", "\n}")
    head = fun.split("{", 1)[0].removeprefix("inline ").rstrip()
    template = "template <bool PTRIM = false, bool HACC = false>\n"
    templated = template + kern in s
    if templated:
        require(
            fun.count("if (pTrim16On(L))") == fun.count("if (tt16HaccOn())") == 1
            and all(fun.count(k + args) == 2 for args in ("<false, false>", "<true, false>", "<true, true>")),
            "Unknown PTRIM/HACC branch structure",
        )
    require(
        s.count(kern) == s.count(fun) == s.count(params) == 1 and fun.count(k) == (9 if templated else 3),
        "Unknown 3WG launcher"
    )
    require(
        "ParamsTT16_3" in kern and "ParamsTT16_3" in fun and "WarpTinArgs" not in s,
        "Unexpected 3WG parameter block",
    )
    clean = files.copy()
    norm = (
        s.replace(params, "struct ParamsTT16_3;")
        .replace(kern, kern.split("{", 1)[0] + ";")
        .replace(fun, head + ";")
    )
    require(norm.count("ParamsTT16_3") == 2, "The argument type is used outside the supported function")
    clean["af3/src/tout90.cuh"] = norm.encode()
    tr = get(files, "trans90")
    gin = get(files, "gin90")
    dev = (
        pre(files)
        + block(get(files, "flash"), "constexpr float LOG2E", ";")
        + "#include <cuda/annotated_ptr>\n"
    )
    dev += section(tr, "namespace tr90 {", "#if LF_TR90") + block(tr, "#if LF_TR90", "#endif") + "}\n"
    dev += section(gin, "namespace gin90 {", "#if LF_GIN90") + block(gin, "#if LF_GIN90", "#endif") + "}\n"
    dev += section(s, "#ifndef OPUS_PF_TMAPS", "template <int R, int NST> struct Lay {")
    dev += (
        section(s, "struct LayTT16_3 {", "__global__ void __launch_bounds__(LayTT16_3::NTHR, 1)")
        + kern
        + "\n}\n"
    )
    host = (
        zy16_host(s)
        + """
#include <cuda_bf16.h>
#include <functional>
#include <array>
#include <set>
#include <tuple>
#include <mutex>
#include <unistd.h>
extern std::vector<std::function<void()>> FORGET_HOOKS;
size_t smemLimit();
"""
    )
    host += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    host += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    host += trunk_launchers(c)
    host += block(c, "inline bool fitsSmem(", "\n") + block(
        c, "template <class K> void smemAttrNamed(", "\n}"
    )
    ft = get(files, "flash_tc5")
    host += (
        "\nnamespace tc5a {\n"
        + section(ft, "inline CUtensorMap map3(", "{").removeprefix("inline ").rstrip()
        + ";\n}\n"
    )
    if templated:
        host += section(c, "inline bool pTrim16On(", "{").removeprefix("inline ").rstrip() + ";\n"
    host += section(s, "namespace tout90 {", "template <int R, int NST> struct Lay {")
    if templated:
        host += block(s, "inline bool tt16HaccOn(", "\n}")
    host += (
        block(s, "struct Folded {", "; };")
        + section(s, "inline Folded foldLn(", "{").removeprefix("inline ").rstrip()
        + ";\n"
    )
    host += block(s, "struct FuseTin16 {") + "extern LF_TLS FuseTin16 FUSE_TIN16;\n"
    host += section(s, "inline bool canFuseTin16(", "{").removeprefix("inline ").rstrip() + ";\n"
    host += section(s, "struct LayTT16_3 {", "struct ParamsTT16_3 {") + params
    if templated:
        host += template
    host += kern.split("{", 1)[0].rstrip() + ";\n"
    host += fun.replace("inline bool " + name + "(", "inline bool warp_stage_" + name + "(", 1)
    host += head + " {return warp_stage_" + name + "(prodT,gc,bc,gi,bi,Wout,Wg,pair,L,Lp);}\n}\n"
    return (
        fp(clean),
        host.replace("ParamsTT16_3", "WarpTinArgs"),
        dev.replace("ParamsTT16_3", "WarpTinArgs"),
    )


def tin_list(base, inp, p0, exe, args, flags, wd, bank):
    require(
        not args.new_only and not args.focus,
        "Use --dispatcher tt16 without --new-only or --focus. It rebuilds all referenced three-warpgroup kernels.",
    )
    h0, host0, gpu0 = tin_extract(base)
    h, host, gpu = tin_extract(inp)
    require(h == h0, "Changes outside the 3WG host, kernel or parameter fields. Use a fresh base.")
    s = get(inp, "tout90")
    t = get(base, "tout90")
    params = "struct ParamsTT16_3 {"
    old = block(t, params)
    arg = block(s, params)
    extra = arg.removesuffix("};\n").removeprefix(old.removesuffix("};\n"))
    require(
        arg.startswith(old.removesuffix("};\n"))
        and re.fullmatch(r"(?m)(?:[ \t]*int +\w+;[ \t]*(?://[^\n]*)?\n)*", extra),
        "Append only scalar int switches to the existing parameter type",
    )
    for x, y in [(host, host0), (gpu, gpu0)]:
        require(
            re.findall(r"(?m)^[ \t]*#(?!pragma\b).*", x) == re.findall(r"(?m)^[ \t]*#(?!pragma\b).*", y),
            "Preprocessor changes need a new split",
        )
    require(
        not re.search(
            r"(?m)^\s*(?:extern\s+)?__device__\s+(?!__forceinline__)",
            gpu[len(gpu.split("struct LayTT16_3 {")[0]) :],
        ),
        "Unsupported device symbols in the edited region",
    )
    k = "toutgTin90K16_3WG"
    templated = "template <bool PTRIM = false, bool HACC = false>\n" in gpu
    dependencies = {}
    jobs = {}
    if templated:
        for ptr, hacc in ((0, 0), (1, 0), (1, 1)):
            label = k + "<" + str(bool(ptr)).lower() + "," + str(bool(hacc)).lower() + ">"
            dependencies[label] = f"_ZN6tout9017toutgTin90K16_3WGILb{ptr}ELb{hacc}EEEvNS_11WarpTinArgsE"
            code = gpu + "\nnamespace tout90 {\ntemplate __global__ void " + label
            code += "(const __grid_constant__ WarpTinArgs);\n}\n"
            jobs[label] = (code, "")
    else:
        dependencies[k] = "_ZN6tout9017toutgTin90K16_3WGENS_11WarpTinArgsE"
        jobs[k] = (gpu, "")
    controls = {label: sym.replace("11WarpTinArgs", "12ParamsTT16_3") for label, sym in dependencies.items()}
    f = wd / "launcher.cu"
    obj = wd / "launcher.o"
    replace(f, launcher_diagnostics(host))
    with ThreadPoolExecutor(1) as audit:
        inventory = audit.submit(resource_table, exe)
        dt, hit = bank.compile(flags, f, obj, wd / "host.log")
        resources = inventory.result()

    def names(p, tag):
        return {
            v[-1]
            for row in capture(["nm", str(p)]).splitlines()
            if len(v := row.split()) >= 2 and v[-2] == tag
        }

    keys = names(obj, "T")
    expected = "_ZN6tout9017runGatedTin16_3WGEPK13__nv_bfloat16PKfS4_S4_S4_PK6__halfS7_Pfii"
    require(keys == {expected} and keys <= names(p0, "W"), "Need an unchanged weak 3WG host entry")
    state = {"STREAM", "FORGET_HOOKS", "_ZN6tout9010FUSE_TIN16E"}
    require(
        state <= names(obj, "U") and state <= names(p0, "u"),
        "3WG driver must share stream, forget hooks and FUSE_TIN16 globals",
    )
    refs = {sym for sym in names(obj, "U") if k in sym}
    require(
        refs == set(dependencies.values()) and set(controls.values()) <= set(resources)
        and refs.isdisjoint(resources) and set(controls.values()) <= names(p0, "U"),
        "Unrecognized 3WG kernel dependency",
    )
    if templated:
        require("_Z9pTrim16Oni" in names(obj, "U") and "_Z9pTrim16Oni" in names(p0, "W"),
                "Missing original level-2 projection gate")
    log(f"tt16 host object {dt:.3f} s, rebuilding {len(jobs)} three-warpgroup kernels.")
    if args.list:
        for label in sorted(jobs):
            log("rebuild " + label)
        return None
    meta = dict(
        route="tt16",
        dispatchers=sorted(keys),
        host_cache_hit=hit,
        host_seconds=dt,
        host_sha256=sha(obj),
        host_changed=host != host0,
        dependencies=dependencies,
        reused=[],
        new=[],
        ignored_edits=[],
        controls=controls,
    )
    if not templated:
        meta["control"] = controls[k]
    return obj, jobs, resources, meta



def gg_sig(s):
    a,b,_=span(s,"goutgGin90K")
    return s[a:b].rstrip()


def gg_changed(base, inp):
    old=get(base,"goutggin90")
    new=get(inp,"goutggin90")
    return gg_sig(new)!=gg_sig(old) or gg_layout(old)!=gg_layout(new)


def gg_compatibility(old, edited):
    """Allow the frozen launch ABI plus a second, explicit nine-argument overload."""
    a, b = gg_sig(old), gg_sig(edited)
    require(a.count("__launch_bounds__(LayGG::NTHR, 1)")==1 and "struct LayGG {" in gg_layout(old),
            "This comparison requires the unextended GG split")
    clean, hits = re.subn(r",\s*int\s+RW\s*=\s*2\s*>", ">", b)
    clean = clean.replace("LayGG_<RW>::NTHR","LayGG::NTHR")
    require(hits==1 and clean.split()==a.split(), "Only a ninth int RW = 2 parameter and its launch bound can be added")
    require("using LayGG = LayGG_<2>;" in gg_layout(edited), "Keep the original two-group LayGG alias")

    def calls(src):
        f = block(src,"inline bool runGateGin(","\n}")
        rows = [line.strip() for line in f.splitlines() if
                any(k in line for k in ("smemAttrNamed(", "trunkPdlLaunch", "const unsigned grid ="))]
        return [r for r in rows if "LayGG_<3>" not in r]
    require(calls(old)==calls(edited),"Existing GG attributes and launch settings must stay fixed")
    expected = dict(RW=2,NTHR=256,HTILE=16384,WOUT_O=0,WG_O=32768,WQKV_O=65536,
                    P_O=163840,XY_O=196608,WB_O=229376,BAR_O=230400,AF_O=230464,SMEM=232000,
                    K136_P_O=165888,K136_XY_O=198656,K136_BAR_O=231424,K136_SMEM=231488)
    stmt = "".join(f'static_assert(LayGG::{k} == {v}, "GG legacy layout differs");\n' for k,v in expected.items())
    return a, stmt


def tin90_expand(files):
    """Override both tin launchers and leave projection caches and job state with the original driver."""
    s=get(files,"tin90")
    c=get(files,"common")
    require("#define LF_TLS\n" in c and allow_approx_definition(c), "Unsupported tin driver state")
    def part(t,left,right):
        x=t.index(left)
        return t[x:t.index(right,x)]
    def decl(t,start):
        return part(t,start,"{").removeprefix("inline ").rstrip()+";\n"
    a,b,e=span(s,"tin90K")
    body=s[a:e]
    require(s.count(body)==1 and "const __grid_constant__ P p" in body, "Unknown tin projection declaration")
    host=zy16_host(s)+"""
#include <cuda_bf16.h>
#include <array>
#include <set>
#include <tuple>
#include <functional>
#include <cmath>
#include <unistd.h>
#include <mutex>
size_t smemLimit();
extern std::vector<std::function<void()>> FORGET_HOOKS;
int h90TriMin();
"""
    host+=block(c,"#ifndef LF_TLS","#endif")+block(c,"#define CK(","while (0)")
    host+=block(c,"template <class... KA, class... A>\ninline void pdlLaunch","\n}")
    host += trunk_launchers(c)
    host+=block(c,"inline bool fitsSmem(","\n")
    host+=block(c,"template <class K> void smemAttrNamed(","\n}")
    if "inline bool pTrim16On(" in c: host+=decl(c,"inline bool pTrim16On(")   # (C172 run16 gate, common.cuh; older sources have none)
    host+="namespace tc5a {\n"+decl(get(files,"flash_tc5"),"inline CUtensorMap map3(")+"}\n"
    if "lfmath::allowApprox2" in s:
        host += level2_guard(c)
    host+="namespace tin90 {\n"+part(s,"constexpr int C = 128, KS = C / 16,", "#if LF_GIN90")
    host+=block(s,"struct EdgeParams : Params {")
    # The 8-bit projection can hand planes to the integer contraction through driver-owned state.
    if any(token in s for token in ("ParamsI8", "I8Out", "I8OUT")):
        tag = "struct ParamsI8 : Params {};"
        output = "struct I8Out { const float *a = nullptr, *b = nullptr; bool ran = false, able = false; };"
        state = "inline LF_TLS I8Out I8OUT;"
        require(all(s.count(x) == 1 for x in (tag, output, state)), "Unrecognized tin integer projection state")
        host += tag + "\n" + output + "\nextern LF_TLS I8Out I8OUT;\n"
    for fun in ("packed","packed4","packed4iFolded","packed4i"):
        host+=decl(s,"inline const half* "+fun+"(")
    host+="template <bool HALF_G = false>\n"+decl(s,"inline const half* packed4iFolded64(")
    host+=decl(s,"inline const uint4* lnhPacked(")+decl(s,"inline const uint8_t* tinE8Weight(")
    host+=decl(s,"inline bool tinE8On(")
    if "inline bool edge513(" in s: host+=decl(s,"inline bool edge513(")   # (host helper since C164; older sources have none)
    host+=block(s,"struct LnhFuse {")+"extern LF_TLS LnhFuse LNH;\n"
    host+=block(s,"inline void lnhStandalone(","\n")+block(s,"inline bool lnhTake(","\n}")+block(s,"struct LnhForkAfter {")
    host+=s[a:b].rstrip()+";\n"
    cleaned=s.replace(body,"\n")
    for fn,tail in [("run16","a, b, L, Lp, T, wantHalf, wroteHalf"),("run","Wg, a, b, t2, L, Lp, T, packedW, bias")]:
        marker="inline bool "+fn+"("
        entry=block(s,marker,"\n}")
        head=entry.split("{",1)[0].removeprefix("inline ").rstrip()
        require(s.count(entry)==1 and "tin90K<" in entry and entry.count(fn+"(")==1,"Unknown tin dispatch")
        host+=entry.replace(marker,"inline bool warp_stage_"+fn+"(")
        host+=head+" { return warp_stage_"+fn+"(pair16, pair, mask, lnScale, lnOffset, Wp, Wgate, "+tail+"); }\n"
        cleaned=cleaned.replace(entry,head+";\n")
    clean=files.copy()
    clean["af3/src/tin90.cuh"]=cleaned.encode()
    return host+"}\n",fp(clean)


def tin90_state(driver, base):
    symbols = {"STREAM", "FORGET_HOOKS", "_ZN5tin903LNHE"}
    uses = set(capture(["nm", "-u", str(driver)]).split())
    shared = {
        row[2] for line in capture(["nm", "--defined-only", str(base)]).splitlines()
        if len(row := line.split()) == 3 and row[1] in ("u", "V")
    }
    i8 = "_ZN5tin905I8OUTE"
    if i8 in shared or i8 in uses:
        symbols.add(i8)
    require(symbols <= uses and symbols <= shared, "Missing shared tin job state or unsupported storage model")



def gg_state(driver, base):
    symbols = {"STREAM", "FORGET_HOOKS", "_ZN6gout908FUSE_GINE", "_ZN4fl908GATE_OUTE",
               "_ZN6lfmath11APPROX_MODEE", "_ZN4fl9011PV_HACC_OFFE", "_ZN4fl9012PV_HACC_HOLDE",
               "_ZN4fl907V8T_BUFE", "_ZN4fl9010BLK32K_BUFE", "_ZN4fl909Q_COMPACTE"}
    uses = set(capture(["nm","-u",str(driver)]).split())
    shared = {t[2] for row in capture(["nm","--defined-only",str(base)]).splitlines()
              if len(t:=row.split())==3 and t[1] in ("u","V")}
    for flag in ("_ZN4fl908Q_PACKEDE", "_ZN4fl9011Q8_16_ARMEDE"):
        if flag in uses or flag in shared:
            symbols.add(flag)
    require(symbols <= uses and symbols <= shared, "Missing shared GG job state or unsupported storage model")


def gg_kv_policy(policy):
    """Leave the optional padding kernel and its wrapper in the original host object."""
    if "kv8pFillK" in policy or "kv8pPadFill" in policy:
        kernel = "__global__ void kv8pFillK("
        wrapper = "inline void kv8pPadFill(uint8_t* buf, int n, int T)"
        require(policy.count(kernel) == policy.count(wrapper) == 1, "Unknown KV padding helper")
        policy = policy.replace(block(policy, kernel, "\n}"), "")
        policy = policy.replace(block(policy, wrapper, "\n}"), wrapper.removeprefix("inline ") + ";\n")
    require("__global__" not in policy and "<<<" not in policy, "Unexpected kernel in GG host policy")
    return policy


def gg_short16_selector(fl, takes):
    """Keep the original short-tail selector ahead of its first host use."""
    if "short16To4x3(" not in takes:
        return ""
    start = "inline bool short16To4x3(int n)"
    require(fl.count(start) == 1, "Unknown short 16-bit layout rule")
    selector = block(fl, start, "\n}")
    require(selector.count("{") == selector.count("}") == 1 and "#" not in selector,
            "Unsupported short 16-bit layout rule")
    return selector


def gg_expand(files, old_signature=""):
    """Build a strong replacement for the fused grid output/input host routine."""
    s = get(files, "goutggin90")
    c = get(files, "common")
    fl = get(files, "flash90")
    go = get(files, "gout90")
    tf = get(files, "flash_tc5")
    require("#define LF_TLS\n" in c and allow_approx_definition(c), "Unknown launcher storage or approximation mode")

    def part(t, left, right):
        i = t.index(left)
        return t[i:t.index(right, i)]

    def decl(t, start):
        return part(t, start, "{").removeprefix("inline ").rstrip() + ";\n"

    kernels = "goutgGin90K"
    a, b, e = span(s, kernels)
    head = s[a:b].rstrip()
    entry = block(s, "inline bool runGateGin(", "\n}")
    ghead = entry.split("{", 1)[0].removeprefix("inline ").rstrip()
    layout = gg_layout(s)
    require(s.count(entry) == 1 and s.count(layout) == 1 and s.count(s[a:e])==1, "Ambiguous GG layout")
    host = zy16_host(s) + """
#include <cuda_bf16.h>
#include <map>
#include <cstring>
#include <cuda/annotated_ptr>
#include <array>
#include <set>
#include <mutex>
#include <tuple>
#include <functional>
#include <unistd.h>
extern std::vector<std::function<void()>> FORGET_HOOKS;
size_t smemLimit();
bool fp8TriHopper();
"""
    if "lfmath::allowApprox2" in s or "lfmath::allowApprox2" in c[c.index("inline int compactQEnv(") : c.index("inline uint8_t* v8tScratch(")]:
        host += level2_guard(c)
    host += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    host += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    host += trunk_launchers(c)
    host += block(c, "inline bool fitsSmem(", "\n") + block(c, "template <class K> void smemAttrNamed(", "\n}")
    host += "namespace ptc {\n"+decl(get(files, "pair_tc5"), "inline const half* kMajor(")+"}\n"
    host += "namespace tc5a {\n"+decl(tf, "inline CUtensorMap map3(")+decl(tf, "inline CUtensorMap map4(")+"}\n"
    host += "namespace gin90 {\n"+block(get(files,"gin90"), "constexpr int C = 128, NQ = 512", ";")+"}\n"
    host += "namespace fl90 {\n"
    host += block(fl, "struct GateOut {") + "extern LF_TLS GateOut GATE_OUT;\n"
    host += block(fl, "inline bool qhOn(", "\n")
    host += block(fl, "struct PvHaccPlan {") + decl(fl,"inline PvHaccPlan pvHaccPlan(")
    host += block(fl, "inline float pvHaccVScale(", "\n}")
    host += """extern LF_TLS const uint8_t *V8T_BUF, *BLK32K_BUF;
extern LF_TLS int V8T_L, V8T_T, BLK32K_L, BLK32K_T;
extern LF_TLS bool V8T_ONLY, V8T_BIAST, BLK32K_ONLY, Q_COMPACT;
"""
    policy = part(c, "inline int compactQEnv(", "inline uint8_t* v8tScratch(")
    host += gg_kv_policy(policy)
    if "fl90::Q8_16_ARMED" in s:
        require(c.count("inline LF_TLS bool Q8_16_ARMED = false;") == 1, "Unknown Q8 query state")
        host += "extern LF_TLS bool Q8_16_ARMED;\n"
        host += decl(fl, "inline unsigned* pvOvfPtr(")
    if "fl90::Q_PACKED" in s:
        require(c.count("inline LF_TLS bool Q_PACKED = false;") == 1, "Unknown packed query state")
        require(c.count("inline bool qPackedOn(int n)") == 1, "Unknown packed query policy")
        host += "extern LF_TLS bool Q_PACKED;\n"
        host += block(c, "inline bool qPackedOn(int n)", "\n}")
    if "fl90::BIAST16" in s:
        require("inline LF_TLS bool BIAST16 = false;" in c, "Unexpected transposed-bias flag")
        host += "extern LF_TLS bool BIAST16;\n"
        host += block(fl, "constexpr int BQ =", ";")
        host += block(c, "inline bool biasT16Env()", "}")
        host += block(fl, "inline bool approxExpAllowed()", "}")
        takes = block(fl, "inline bool biasT16Takes(", "\n}")
        if "blk32kRhAuto(" in takes:
            require(fl.count("inline bool blk32kRhAuto(int n)") == 1, "Unknown 32 KiB head ordering")
            host += block(fl, "inline bool blk32kRhAuto(int n)", "\n}")
        host += gg_short16_selector(fl, takes)
        host += takes
    host += decl(c,"inline uint8_t* v8tScratch(")+"}\n"
    # Match the trunk rounding and per-site dispatchers in the pinned main object.
    for marker in ("inline int wRound16(", "inline bool kvRnd16On("):
        if marker in c:
            host += decl(c, marker)
    host += part(go, "namespace gout90 {","#if LF_GIN90")
    host += block(go, "constexpr int C = 128, R = 3,", ";")
    host += block(go, "inline bool goutE8On(", "\n}") + decl(go, "inline std::pair<uint8_t*, float> packGoE8(")
    host += block(s, "struct FuseGin {")+"extern LF_TLS FuseGin FUSE_GIN;\n"
    host += layout+part(s,"struct ParamsGG {","#if LF_GIN90")
    for marker in ("inline float qkvKShift(", "inline float qkvVShift("):
        if marker in s:
            host += decl(s, marker)
    host += decl(s,"inline const half* foldZeroSumRows(")
    if old_signature:
        host += old_signature + ";\n"
        head, count = re.subn(r",\s*int\s+RW\s*=\s*2\s*>", ", int RW>", head)
        require(count==1,"Expected a final int RW = 2")
    host += head+";\n"
    # Private caches and lambda names keep old out-of-line copies out of the new launch path.
    host += entry.replace("inline bool runGateGin(", "inline bool warp_stage_runGateGin(")
    host += ghead+" { return warp_stage_runGateGin(gathered, Wout, ob, pair, n, q0, rows, tr); }\n}\n"
    norm = s[:a] + "\n" + s[e:]
    norm = norm.replace(layout,"").replace(entry,ghead+";\n")
    clean = files.copy()
    clean["af3/src/goutggin90.cuh"]=norm.encode()
    return host, fp(clean)


def gg_layout(s):
    mark = s.index("struct ParamsGG {")
    before = s.index("inline LF_TLS FuseGin FUSE_GIN;")+len("inline LF_TLS FuseGin FUSE_GIN;")
    x=s[before:mark]
    require("struct LayGG" in x and not re.search(r"(?m)^[ \t]*#|__device__|__global__",x), "Unknown GG layout")
    return x


STAGE_ROUTES = {
    "tin": ("tin90","tin90",["run","run16"],["tin90K"]),
    "gg": ("goutggin90","gout90",["runGateGin"],["goutgGin90K"]),
    "atomqkv": (
        "atomffn90ln",
        "affn90",
        ["runLn", "runQkvLn"],
        ["atomFfn90LnK", "atomFfn90Ln2K", "atomQkv90LnK", "atomQkv90Ln2K"],
    ),
    "atomffn": ("atomffn90ln", "affn90", ["runLn"], ["atomFfn90LnK", "atomFfn90Ln2K"]),
    "atompl": (
        "atom",
        "",
        ["packAtomPairLogitsMMA"],
        ["packAtomPairLogitsMMAK_H2", "atomAttentionMMA1WH2"],
    ),
    "tt16": ("tout90", "tout90", ["runGatedTin16_3WG"], ["toutgTin90K16_3WG"]),
    "tok4": ("tok90", "tk90", ["runR4OneWave"], ["tok90R4_128ctaK"]),
    "tok3vt": ("tok90", "tk90", ["launchR3Pv8t"], ["tok90R3_pv8tK"]),
    "tok3f": ("tok90", "tk90", ["runR3Full"], ["tok90R3FullK"]),
    "tok400": ("tok90", "tk90", ["runR3OneWave"], ["tok90R400_128ctaK", "tok90R400_128E8K"]),
    "tok3": ("tok90", "tk90", ["runR3OneWave"], ["tok90R3OneWaveK"]),
    "zy16all": ("denoisegemm90", "dgemm90", ["runF16OutZy", "runF16DownZy"], ZY16_ALL),
    "tok90": (
        "tok90",
        "tk90",
        ["run2x2"],
        [
            "tok90_5wgK",
            "tok90_5wg_pv8tK",
            "tok90_6wgK",
            "tok90_6wg_pv8tK",
            "tok90_7wg600K",
            "tok90_7wg600_pv8tK",
            "tok90_2x2K",
        ],
    ),
    "flashd16": ("flash90", "fl90", ["streamRows16_D16_4x2"], ["streamRows16_D16_4x2K"]),
    "flash16x2": ("flash90", "fl90", ["streamRows16_4x2"], ["streamRows16_4x2K"]),
    "flash8x3": ("flash90", "fl90", ["streamRows8_4x3"], ["streamRows8_4x3K"]),
    "flash16x3": ("flash90", "fl90", ["streamRows16_4x3"], ["streamRows16_4x3K"]),
    "flash16": ("flash90", "fl90", ["streamRows16_4x4"], ["streamRows16_4x4K"]),
    "flash8": ("flash90", "fl90", ["streamRows8_4x4"], ["streamRows8_4x4K"]),
    "qmix": ("denoisegemm90", "dgemm90", ["launchMixTile192Persist"], ["mixTile192PersistK"]),
    "zy16": ("denoisegemm90", "dgemm90", ["runF16OutZy", "runF16DownZy"], ZY16_KERNELS),
    "zy8": (
        "denoisegemm90",
        "dgemm90",
        ["runFp8OutZy", "runFp8DownZy"],
        ["fp8ZeroYTileK", "fp8ZeroY2WgK", "fp8ZeroY1WgK", "fp8ZeroY2WgN64K"],
    ),
    "up8": ("upswiglu90", "upsw90", ["launchCtE8"], ["upSwigluE8ZeroYK", UP_EXTRA]),
}


TOKEN_DISPATCHERS = ("tok90", "tok3", "tok3f", "tok3vt", "tok4", "tok400")


def tok_pv_body(s):
    anchor = "FL90_DEVI void tokSoftmaxPV192s("
    require(s.count(anchor) == 1, "Expected one short token PV helper")
    fun = block(s, anchor, "\n}")
    require("{" in fun and "__global__" not in fun, "Unknown short token PV helper body")
    return fun


def tok_pv_signature(s):
    fun = tok_pv_body(s)
    return s.replace(fun, fun.partition("{")[0] + ";\n", 1)


def tok400_expand(files):
    """Use the stock seven-tile launcher. Only its 128-CTA kernels see local body edits."""
    host, _ = tok_expand(files, short=True)
    s = get(files, "tok90")
    for k in STAGE_ROUTES["tok400"][3]:
        _, start, end = span(s, k)
        s = s[:start] + ";" + s[end:]
    clean = files.copy()
    clean["af3/src/tok90.cuh"] = tok_pv_signature(s).encode()
    return host, fp(clean)


def stage_dispatch(files, route):
    """Extract one complete out-of-line dispatch unit. Include edited host helpers, declare kernel dependencies."""
    if route in ("flash16", "flash8", "flashd16", "flash16x2", "flash16x3", "flash8x3"):
        return flash_expand(files, route)
    if route == "tok400":
        return tok400_expand(files)
    if route in TOKEN_DISPATCHERS:
        return tok_expand(files, route == "tok3", route == "tok3vt", route == "tok4", route == "tok3f")
    if route == "tin":
        return tin90_expand(files)
    if route == "gg":
        return gg_expand(files)
    if route == "qmix":
        return mix_expand(files)
    if route in ("zy16", "zy16all"):
        return zy16_expand(files, route == "zy16all")
    n, ns, functions, families = STAGE_ROUTES[route]
    s = get(files, n)
    c = get(files, "common")
    require("#define LF_TLS\n" in c, "Unexpected driver storage model for STREAM")
    src = """
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <utility>
#include <vector>
extern cudaStream_t STREAM;
[[noreturn]] void lfExit(int);
bool pdlOn();
bool pdlNow();
using half = __half;
"""
    src += block(c, "#ifndef LF_TLS", "#endif") + block(c, "#define CK(", "while (0)")
    src += block(c, "template <class... KA, class... A>\ninline void pdlLaunch", "\n}")
    src += hacc8_host(files)
    src += "\nnamespace " + ns + " {\n"

    def decl(key):
        start = s.index("inline void " + key + "(")
        return s[start : s.index("{", start)].removeprefix("inline ").rstrip() + ";\n"

    def fun(key):
        require(s.count("inline void " + key + "(") == 1, "Unknown function " + key)
        return block(s, "inline void " + key + "(", "\n}")

    def launch(key):
        i = s.index("inline void " + key + "(")
        return s[s.rindex("\ntemplate <", 0, i) + 1 : i] + fun(key)

    def adjust(a, b, name):
        nonlocal normalized
        require(normalized.count(a) == 1, "Unsupported or duplicate body: " + name)
        normalized = normalized.replace(a, b)

    normalized = s
    for key in families:
        i, j, z = span(s, key)
        src += s[i:j].rstrip() + ";\n"
        adjust(s[i:z], s[i:j].rstrip() + ";", key)
    if route == "zy8":
        definition = block(s, "struct ZeroYP {")
        # Kernel declarations need a known parameter type.
        src = src.replace("namespace " + ns + " {\n", "namespace " + ns + " {\n" + definition)
        src += decl("makeMap2D") + "int smCount();\nbool use522Ct(int);\nbool use522Ct8(int);\n"
        src += block(s, "template <typename K, typename... A>\ninline void pdlLaunchCl2D", "\n}")
        src += shared_zy_floor(s) + shared_zy_config(s)
        if "inline bool hacc8ScaleOk(" in s:
            src += block(s, "inline bool hacc8ScaleOk(", "\n}")
        for suffix in ["2Wg", "1Wg", "2WgN64", "Tile"]:
            key = "launchFp8ZeroY" + suffix
            term = launch(key)
            src += term
            adjust(term, term.split("{", 1)[0].rstrip() + ";\n", key)
        anchor = block(s, "inline bool useFp8OutZy(", "\n}")
        start = s.index(anchor) + len(anchor)
        end = s.index("inline void runFp8OutZy(", start)
        policy = s[start:end]
        require(
            not policy.strip() or policy.count("inline int zy8N96(") == 1,
            "Only zy8N96 is supported in the OUT prelude",
        )
        if policy.strip():
            extra = policy.replace(block(s, "inline int zy8N96(", "\n}").rstrip(), "")
            require(
                all(not line.strip() or line.lstrip().startswith("//") for line in extra.splitlines()),
                "Unexpected code in prelude",
            )
        src += policy
        adjust(anchor + policy, anchor, "zy8N96 prelude")
    else:
        definition = block(s, "struct PParams {")
        src = src.replace("namespace " + ns + " {\n", "namespace " + ns + " {\n" + definition)
        src += up_wres_decl(s)
        src += decl("makeMap2D128")
        src += block(s, "#ifndef UPSW_OPT", "#endif")
        src += block(s, "inline bool perm32On(", "\n}") + block(s, "inline bool use2Wg8(", "\n}")
        src += s[s.index("inline bool ow128On(") : s.index("inline int packMode8(")]
    for key in functions:
        body = fun(key)
        src += body.removeprefix("inline ")
        adjust(body, body.split("{", 1)[0].rstrip() + ";\n", key)
    src += "}\n"
    # Launch helpers must not coalesce with prior weak instantiations with different bodies or static guards.
    src = re.sub(r"\b(launchFp8ZeroY(?:2WgN64|2Wg|1Wg|Tile)|zy8N96|zyCl12On|zyNFastOn)\b", r"warp_stage_\1", src)
    sanitized = files.copy()
    sanitized["af3/src/" + n + ".cuh"] = normalized.encode()
    return src, fp(sanitized)


class ObjectBank:
    """Reuse generated CUDA units only when the toolchain, input and real headers match."""

    def __init__(self, path):
        from threading import Lock

        self.root = path
        self.lock = Lock()
        self.used = 0
        self.hit = 0
        self.miss = 0
        self.uncached = 0
        self.fd = None
        self.known = {}
        if path:
            self.fd = guard_cache(path)
            self.used = sum(p.lstat().st_size for p in path.glob("qb-*") if p.is_file())

    def close(self):
        if self.fd is not None:
            os.close(self.fd)

    def dependencies(self, paths):
        result = {}
        with self.lock:
            for name in paths:
                p = Path(name)
                require(p.is_absolute() and p.is_file(), "Not a regular compiler dependency")
                st = p.stat()
                key = (name, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
                if key not in self.known:
                    self.known[key] = sha(p)
                result[name] = self.known[key]
        return result

    def compile(self, tc, src, out, report, extras=()):
        import shlex

        cmd = [tc.nvcc, *tc.flags, "-c", *extras, str(src), "-o", str(out)]
        if self.root is None:
            return call(cmd, report), False
        code = src.read_bytes()
        # Direct source and pinned system headers only. Paths and time macros can change between runs.
        if re.search(
            rb"\b(?:__DATE__|__TIME__|__TIMESTAMP__|__FILE__|__BASE_FILE__|__has_include)\b|(?m:^\s*#\s*include\s*[^<\s])",
            code,
        ):
            with self.lock:
                self.uncached += 1
            return call(cmd, report), False
        dep = src.with_suffix(".d")

        def included():
            make = dep.read_text().replace("\\\n", " ")
            target, body = make.split(":", 1)
            inputs = set(shlex.split(body))
            require(target.strip() == "qb-unit" and str(src) in inputs, "Unexpected CUDA dependency format")
            inputs.remove(str(src))
            require(
                0 < len(inputs) <= 3000 and all(Path(f).is_absolute() for f in inputs),
                "Unexpected header list",
            )
            return sorted(inputs)

        def same_headers(deps):
            # Earlier search directories can gain files without changing any recorded header.
            if not any(k in os.environ for k in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH")):
                return True
            probe = [tc.nvcc, *tc.flags, *extras, str(src), "-M", "-MF", str(dep), "-MT", "qb-unit"]
            dep.unlink(missing_ok=True)
            result = sp.run(probe, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            return result.returncode == 0 and included() == sorted(deps)

        key = digest(encode(["warp-object-1", tc.identity, digest(code), src.name, extras]))
        p = self.root / ("qb-" + key)
        meta = p.with_suffix(".json")
        obj = p.with_suffix(".o")
        if meta.is_file() and not meta.is_symlink() and meta.stat().st_size <= 4 * 1024 * 1024:
            try:
                record = json.loads(meta.read_bytes())
                deps = record["headers"]
                msg = record["log"]
                if (
                    record.get("key") == key
                    and isinstance(deps, dict)
                    and deps
                    and len(deps) <= 3000
                    and isinstance(msg, str)
                    and digest(msg) == record["log_sha256"]
                    and self.dependencies(deps) == deps
                    and obj.is_file()
                    and not obj.is_symlink()
                    and obj.stat().st_size <= 32 * 1024 * 1024
                ):
                    raw = obj.read_bytes()
                    if (
                        raw.startswith(b"\x7fELF")
                        and digest(raw) == record["object_sha256"]
                        and same_headers(deps)
                    ):
                        replace(out, raw)
                        replace(report, msg)
                        with self.lock:
                            self.hit += 1
                        return 0.0, True
            except (OSError, ValueError, TypeError, KeyError):
                pass
        dep.unlink(missing_ok=True)
        dt = call(cmd + ["-MD", "-MF", str(dep), "-MT", "qb-unit"], report)
        try:
            deps = self.dependencies(included())
            msg = report.read_text(errors="replace")
            raw = out.read_bytes()
            value = encode(
                dict(key=key, headers=deps, log=msg, log_sha256=digest(msg), object_sha256=digest(raw))
            )
            size = len(value.encode()) + len(raw)
            with self.lock:
                self.miss += 1
                if (
                    self.used + size > 256 * 1024 * 1024
                    or len(value) > 4 * 1024 * 1024
                    or len(raw) > 32 * 1024 * 1024
                ):
                    self.uncached += 1
                    return dt, False
                self.used += size
            replace(obj, raw)
            replace(meta, value)
        except (OSError, ValueError):
            with self.lock:
                self.uncached += 1
        return dt, False


def flash_bound_change(base, inp, route):
    """Keep the original fingerprint rules except the one thread count in the active kernel."""
    fixed = route in ("flash16x2", "flashd16")
    if not fixed and route not in ("flash16x3", "flash8x3", "flash8", "flash16"):
        return inp, None
    n, _, (fun,), (k,) = STAGE_ROUTES[route]
    previous = get(base, n)
    current = get(inp, n)
    a, b, _ = span(previous, k)
    x, y, _ = span(current, k)
    before, after = previous[a:b], current[x:y]
    pattern = r"__launch_bounds__\((512|640), 1\)"
    m, t = re.search(pattern, before), re.search(pattern, after)
    require(m and t, "Unknown flash block size")
    if fixed:
        require(before == after and t[1] == "640", "This flash dispatcher requires a fixed block size of 640")

    # The fingerprint excludes the launcher body. Check every site even if the
    # declaration is unchanged, including the separate p4 launch in flashd16.
    launcher = block(current, "template <int LAST>\ninline void " + fun + "(", "\n}")
    if route == "flash8" and "streamRows8_4x3bsK<" in launcher:
        # BS83 has its own 512-thread declaration, checked by flash8_addition.
        require(before == after, "Use a fresh split to change block size with BS83")
        launcher, found = re.subn(flash_bs83_call(launcher), "", launcher)
        require(found == 1, "Unknown BS83 block size")
    call = flash_kernel_call(launcher, route.startswith("flash8"), "p" if fixed else "ps")
    arg = "p4?" if route == "flashd16" else "p" if fixed else "ps"
    calls = re.findall(r"(?m)^[ \t]*" + call + r"[^\n;]*?, dim3\((\d+)\), \w+, " + arg + r"\);[ \t]*$", launcher)
    require(calls and set(calls) == {t[1]} and len(calls) == launcher.count("trunkPdlLaunch")
            and "<<<" not in launcher and "pdlLaunch(" not in launcher,
            "Each flash launcher must use the declared block size")
    if before == after:
        return inp, None
    require(m[1] != t[1] and after.replace(t[0], m[0], 1) == before,
            "Only a 512/640 launch bound can change in a flash declaration")
    # Frozen kernels and Q-slot alternatives are pointer choices, not extra launches.
    direct = launcher.count("auto kernel = " + k + "<")
    frozen = launcher.count("auto frozen = " + k + "<")
    slots = re.findall(r"(?m)^[ \t]*launchQS\((" + k + r"<[^;\n]+)\);[ \t]*$", launcher) if route == "flash8" else []
    refs = direct + frozen + sum(args.count(k + "<") for args in slots)
    require(len(calls) == direct + bool(slots) and refs == launcher.count(k + "<"),
            "Each flash launcher must use the declared block size")
    clean = inp.copy()
    clean["af3/src/flash90.cuh"] = (current[:x] + before + current[y:]).encode()
    return clean, (int(m[1]), int(t[1]), len(calls))


def guarded_flash_host(host, count):
    # A focused rebuild may leave other specializations on the old block size. Validate
    # the final pointer, before setting any attributes, including on a warm ready flag.
    guard = 'extern "C" void warp_check_block_size(const void *);\n'
    check = "warp_check_block_size(reinterpret_cast<const void*>(kernel));"

    def instrument(m):
        indent, body = m.groups()
        lines = [line.strip() for line in body.splitlines()]
        direct = re.fullmatch(r"auto kernel = streamRows\w+<[^;]+>;", lines[0])
        if not direct:
            require(lines[0] in (
                "auto kernel = two ? twoSlots : oneSlot;",
                "auto kernel = fz ? (two ? twoFz : oneFz) : (two ? twoSlots : oneSlot);",
            ), "Unknown flash slot selector")
        if not any("frozen" in line for line in lines):
            # The ordinary and launchQS paths assign kernel only once.
            require(body.count("kernel") == 2 and body.count("cudaFuncSetAttribute(kernel,") == 1,
                    "Unknown flash kernel use")
            return indent + body.replace("\n", "\n" + indent + check + "\n", 1)

        # C226 sets the ordinary attribute before it decides whether to replace kernel.
        # Select first and keep the two ready flags, indexed by the same decision.
        require(direct and len(lines) >= 9, "Incomplete frozen flash selector")
        init, flag, attr, cond, alt, fflag, fattr, swap, end = lines[:9]
        suffix = lines[9:]
        require(flag == "static LF_TLS bool ready = false;"
                and re.fullmatch(r"if \(!ready\) \{ CK\(cudaFuncSetAttribute\(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, \(int\)\w+\)\); ready = true; \}", attr)
                and re.fullmatch(r"if constexpr \(flFz\((?:EF|decltype\(efTag\)::value)\) >= 100\) if \(flFrozen16\(ps, true\)\) \{", cond)
                and re.fullmatch(r"auto frozen = streamRows16_4x[34]K<[^;]+>;", alt)
                and fflag == flag.replace("ready", "readyFz")
                and fattr == attr.replace("ready", "readyFz").replace("kernel", "frozen")
                and swap == "kernel = frozen;" and end == "}"
                and suffix in ([], ["++BIAST16_LAUNCHES;"], ["if constexpr (decltype(btTag)::value) ++BIAST16_LAUNCHES;"]),
                "Unknown frozen flash selector")
        return "".join(indent + line + "\n" for line in [
            init, "bool useFrozen = false;", cond, "  " + alt, "  " + swap, "  useFrozen = true;", end,
            check, "static LF_TLS bool readyFlags[2] = {};", "bool &ready = readyFlags[useFrozen];", attr, *suffix,
        ])

    s, found = re.subn(r"(?ms)^([ \t]*)(auto kernel = .*?)(?=^\1trunkPdlLaunch)", instrument, host)
    require(found == count == host.count("auto kernel = "), "Missing launch-geometry check")
    return guard + s


def block_size_guard(wd, tc, keys):
    """Build a CPU-only allow list for the renamed kernels in a block-size experiment."""
    keys = sorted(keys)
    require(keys and all(re.fullmatch(r"_Z\w+", k) for k in keys), "Unexpected kernel symbols")
    code = ['#include <cstdio>', '#include <cstdlib>']
    for i, key in enumerate(keys):
        code.append(f'extern "C" void warp_candidate_{i}() asm("{key}");')
    code.append('extern "C" void warp_check_block_size(const void *p) {')
    for i in range(len(keys)):
        code.append(f'  if (p == reinterpret_cast<const void*>(&warp_candidate_{i})) return;')
    code += ['  std::fputs("warp-quick: block size changed. Rebuild with --focus for this variant or rebuild the whole family.\\n", stderr);',
             '  std::exit(125);', '}']
    f, obj = wd / "block-size.cc", wd / "block-size.o"
    replace(f, "\n".join(code) + "\n")
    call([tc.gxx, "-O2", "-fPIC", "-c", str(f), "-o", str(obj)], wd / "block-size.log")
    require(set(keys) <= set(capture(["nm", "-u", str(obj)]).split()), "Incomplete block-size check")
    return obj


def check_known_variants(route, old, new, prior, declared):
    if old:
        require(
            (route == "tok90" and set(old) <= set(new) and declared.strip().startswith(prior.strip()))
            or (route == "flashd16" and old == new and declared == prior),
            "Existing variants must keep all declarations and layouts. Append new token variants after the existing ones, or use a fresh split.",
        )


def stage_list(base, inp, p0, exe, args, flags, wd, bank=None):
    if args.dispatcher in ("atomffn", "atomqkv"):
        return affn_list(base, inp, p0, exe, args, flags, wd, bank)
    if args.dispatcher == "atompl":
        return atom_list(base, inp, p0, exe, args, flags, wd, bank)
    if args.dispatcher == "tt16":
        return tin_list(base, inp, p0, exe, args, flags, wd, bank)
    route = args.dispatcher
    n, ns, functions, families = STAGE_ROUTES[route]
    if route == "flash8":
        _, old_decl, _, old = flash8_addition(get(base, n))
        _, new_decl, _, new = flash8_addition(get(inp, n))
        require(not old or old_decl == new_decl, "Existing BS83 declaration changed")
        families = families + new
    if route in ("tok90", "flashd16"):
        _, prior, _, old = variant_block(get(base, n), route)
        _, declared, _, new = variant_block(get(inp, n), route)
        check_known_variants(route, old, new, prior, declared)
        families = families + new
    if route in ("zy16", "zy16all"):
        families = [k for k in families if k + "(" in get(inp, n)]
    active = {n: families}
    if route == "tok3":
        tok3_check(base, inp)
    baseline, checked = stage_dispatch(base, route)
    mix_bm = route == "qmix" and MIX_BM_HEAD in get(inp,n)
    mix_bridge = mix_bm and MIX_BM_HEAD not in get(base,n)
    if mix_bridge:
        host, updated = mix_expand(inp,bridge=True)
        log("Extended QKVG test. Mapping the original launcher to the three BM choices with a private kernel ABI.")
    else:
        host, updated = stage_dispatch(inp, route)
    gg_bridge = False
    if route == "gg" and args.new_only and gg_changed(base, inp):
        require(not args.focus, "Use --new-only without --focus for a GG ABI comparison")
        sig, assertions = gg_compatibility(get(base,n),get(inp,n))
        host, updated = gg_expand(inp,sig)
        host += "\nnamespace gout90 {\n" + assertions + "}\n"
        log("Using the original two-group kernels as controls. Only explicit three-group calls use the edited body.")
        gg_bridge = True
    clean_input, bounds = flash_bound_change(base, inp, route)
    if bounds:
        _, updated = stage_dispatch(clean_input, route)
        host = guarded_flash_host(host, bounds[2])
        log(f"Changed block size {bounds[0]} -> {bounds[1]}. Only rebuilt variants can execute in this dispatcher.")
    require(
        checked == updated,
        "Changes outside the supported dispatchers, launch helpers or kernel bodies. Use a fresh base.",
    )
    s = get(inp, n)
    orig = get(base, n)
    changed = {k for k in families if k + "(" not in orig or kernel(s, k) != kernel(orig, k)}
    if route in ("tok400", "tok4") and tok_pv_body(s) != tok_pv_body(orig):
        # The helper is shared by other families. Only these launch targets see the new code.
        changed.update(families)
        log("Short PV helper changed. Only kernels selected for " + route + " will use the edit.")
    if route == "gg" and gg_changed(base,inp):
        changed.add("goutgGin90K")
    if route == "flash8":
        s, orig = flash8_addition(s)[0], flash8_addition(orig)[0]
    require(
        re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", s)
        == re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef|include|line)\b.*", orig),
        "Preprocessor changes require a fresh base",
    )
    f = wd / "launcher.cu"
    obj = wd / "launcher.o"
    replace(f, launcher_diagnostics(host))
    with ThreadPoolExecutor(1) as audit:
        inventory = audit.submit(resource_table, exe)
        dt, host_hit = (bank or ObjectBank(None)).compile(flags, f, obj, wd / "host.log")

    def declared(path, kind):
        return {
            x[2]
            for row in capture(["nm", "--defined-only", str(path)]).splitlines()
            if len(x := row.split()) == 3 and x[1] == kind
        }

    weak = declared(p0, "W")
    strong = declared(obj, "T")
    keys = []
    for fn in functions:
        prefix = f"_ZN{len(ns)}{ns}{len(fn)}{fn}E"
        if route == "qmix":
            prefix = prefix[:-1] + ("ILi" if mix_bm and not mix_bridge else "ILi4EEE")
        if route in ("tok3", "tok400"):
            prefix = prefix[:-1] + "ILi7EEE"
        if route in ("flash16", "flash8", "flashd16", "flash16x2", "flash16x3", "flash8x3"):
            names = {
                prefix[:-1]
                + "ILi"
                + str(i)
                + "EEEvRKNS_6ParamsEi"
                + ("" if route == "flashd16" else "bbii" if route == "flash16x2" else "bi" + ("b" if route == "flash16" and "bool hPair" in host else ""))
                for i in [16, 32, 48, 64]
            }
            require(names <= strong, "Missing LAST specializations")
        else:
            names = {k for k in strong if k.startswith(prefix)}
        count = 4 if route in ("flash16", "flash8", "flashd16", "flash16x2", "flash16x3", "flash8x3") else 1
        if mix_bm and not mix_bridge:
            count = len(MIX_BM_CHOICES)
            require(all(any(z.startswith(prefix+f"{st}ELi{bm}EEE")for z in names) for st,bm in MIX_BM_CHOICES), "Missing mixed dispatcher")
        require(
            len(names) == count
            and names <= weak,
            "The split does not provide an overridable "
            + fn
            + " host function. It may have been inlined or the ABI changed.",
        )
        keys.extend(names)
    require(set(keys) == strong, "Unexpected host definitions")
    specs = gather_specs(obj, active)
    require(
        set(specs) == set(families),
        "Unsupported launcher dependencies. Keep all original families visible.",
    )
    # The full binary includes kernels defined inside p0 as well as undefined references.
    resources = inventory.result()
    undefined = [x for x in capture(["nm", "-u", str(obj)]).split() if x.startswith("_Z")]
    symbols = {}
    for k, m in zip(undefined, capture(["c++filt", *undefined]).splitlines()):
        if route == "tok400" and m == "tk90::tok90R400_128ctaK(tk90::R2TailParams)":
            symbols["tok90R400_128ctaK"] = k
        if m.startswith("void " + ns + "::") and "<" in m:
            label = m.split("::", 1)[1].split("(")[0].replace(" ", "")
            if label.split("<")[0] in families:
                symbols[label] = k
    labels = {signature(x) for vs in specs.values() for x in vs}
    require(set(symbols) == labels, "Could not enumerate launch references")
    if route == "tok400":
        require(
            labels == {"tok90R400_128ctaK", "tok90R400_128E8K<false>", "tok90R400_128E8K<true>"}
            and all(name in resources for name in symbols.values()),
            "Expected the three R400 controls in this split",
        )
    missing = {k for k, v in symbols.items() if v not in resources}
    body = {v for v in labels if v.split("<")[0] in changed}
    selected = missing | (set() if args.new_only else body)
    if args.focus:
        selected |= query(labels, args.focus)
    if not args.list and body and not selected:
        raise ValueError("Body edits omitted. Use --focus for a changed variant or remove --new-only.")
    if route == "tin":
        tin90_state(obj,p0)
    if route == "gg":
        gg_state(obj,p0)
        if gg_bridge:
            targets={"goutgGin90K<true,true,gout90::"+pt+",true,true,"+dyn+",true,true,3>"
                     for pt,dyn in [("ParamsGG","false"),("ParamsGGE","false"),("ParamsGGE","true")]}
            old_labels = {signature(x) for v in gather_specs(p0,active).values() for x in v}
            require(missing and missing<=targets and labels==old_labels|missing and selected==missing,
                    "Unrecognized GG controls or new kernel set")
            body=selected
        elif gg_changed(base,inp):
            gg_compatibility(get(base,n),get(inp,n))
            require(labels==selected,"A full GG layout edit must rebuild the complete family")
    require(changed <= {v.split("<")[0] for v in labels}, "Unreferenced kernel family edited")
    untouched = sorted(body - selected)
    if route == "tok3f" and host != baseline and untouched:
        raise ValueError("A full R3 launcher and kernel edit must rebuild the whole family. Remove --new-only.")
    log(
        f"{route} host object {dt:.3f} s, {len(labels)} referenced kernels, {len(missing)} new, {len(selected)} to build."
    )
    if untouched:
        log("Existing instantiations with body edits left on the prior split: " + ", ".join(untouched))
    if args.list:
        for name in sorted(labels):
            log(("new     " if name in missing else "rebuild " if name in selected else "reuse   ") + name)
        return None
    group = body_jobs(
        inp, active, {k: [v for v in vv if signature(v) in selected] for k, vv in specs.items()}
    )
    require(set(group) == selected and selected.isdisjoint(untouched), "Unresolved launcher kernels")
    if mix_bridge:
        require(missing == labels and selected == labels and not untouched and len(labels)>0, "Inconsistent mixed layouts")
        group={label:(re.sub(r"\bMixP\b",MIX_ALIAS,code),bind) for label,(code,bind) in group.items()}
        require(all("struct "+MIX_ALIAS+" {" in code for code,bind in group.values()),"Missing isolated mixed parameters")
    meta = dict(
        route=route,
        dispatchers=keys,
        host_cache_hit=host_hit,
        host_seconds=dt,
        host_sha256=sha(obj),
        host_changed=host != baseline,
        dependencies=symbols,
        reused=sorted(labels - selected),
        new=sorted(missing),
        ignored_edits=untouched,
    )
    if route=="gg":
        meta["gg_frozen_control"] = gg_bridge
    if mix_bm:
        meta["mixed_templates"]=MIX_BM_CHOICES
        meta["mixed_bridge"]=mix_bridge
    if bounds:
        require("warp_check_block_size" in capture(["nm", "-u", str(obj)]).split(), "Lost CPU guard")
        meta["block_size_change"] = list(bounds[:2])
        meta["blocked_old_variants"] = untouched
    if not selected and baseline == host:
        log("Driver unchanged. This control uses the prior kernels.")
    return obj, group, resources, meta


def stage_refs(exe, dispatch, aliases):
    """Trace the strong replacement and its reachable aliases using retained relocations."""
    from bisect import bisect_right

    funcs = []
    strong = set()
    for line in capture(["nm", "-nS", "--defined-only", str(exe)]).splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in {"T", "t", "W", "w"} and int(f[1], 16):
            funcs.append((int(f[0], 16), int(f[1], 16), f[3]))
            if f[2] == "T":
                strong.add(f[3])
    keys = set(dispatch["dispatchers"])
    require(keys <= strong, "Host dispatch override lost during link")
    starts = [a for a, n, k in funcs]
    callers = set()
    if dispatch["route"] == "tok3vt":
        callers = {k for a, n, k in funcs if k.startswith("_ZN4tk9012runR3OneWaveILi7EEE")}
        require(len(callers) == 1, "Missing or ambiguous seven-tile caller")
    names = sorted(keys | set(aliases.values()) | {"warp_stage_"} | callers)
    registered = set()
    edges = {}
    with sp.Popen(["readelf", "-rW", str(exe)], stdout=sp.PIPE) as proc:
        result = sp.run(
            ["grep", "-F", "-e", "\n".join(names)], stdin=proc.stdout, stdout=sp.PIPE, text=True
        )
        require(proc.wait() == 0 and result.returncode == 0, "Unable to verify linked references")
    for line in result.stdout.splitlines():
        t = line.split()
        if len(t) < 5 or not t[0].isalnum() or not t[2].startswith("R_"):
            continue
        name = t[4]
        if (
            name not in keys
            and name not in callers
            and name not in aliases.values()
            and not (name.startswith(("_ZN", "_ZZN", "_ZZZN")) and "warp_stage_" in name)
        ):
            continue
        addr = int(t[0], 16)
        pos = bisect_right(starts, addr) - 1
        if pos < 0:
            continue
        a, n, caller = funcs[pos]
        if addr >= a + n:
            continue
        if "__nv_cudaEntityRegisterCallback" in caller or "__sti____cudaRegisterAll" in caller:
            registered.add(name)
        elif caller != name:
            edges.setdefault(name, set()).add(caller)
    # nvcc/GCC can emit two lambda ABI names for a single host function.
    # Calls and retained relocations may spell that same extent differently.
    twins = {}
    for a, n, k in funcs:
        if k.startswith(("_ZZN", "_ZZZN")) and "warp_stage_" in k:
            twins.setdefault((a, n), set()).add(k)
    for group in twins.values():
        if len(group) > 1:
            for name in group:
                edges.setdefault(name, set()).update(group - {name})
    if callers:
        require(all(callers <= edges.get(key, set()) for key in keys), "Seven-tile launcher is not linked to the V-transposed path")
        require(all(any("4tk903runI" in c for c in edges.get(k, set())) for k in callers), "No caller for seven-tile launcher")
        dispatch["parent_callers"] = {k: sorted(edges[k]) for k in callers}
    for key in keys:
        require(
            edges.get(key)
            and any(
                "diffusionTransformer" in k
                or "upsw90" in k
                or "4fl904runR" in k
                or "4tk903runI" in k
                or k in callers
                or (dispatch["route"] == "atompl" and ("prepareEncoder" in k or "prepareDecoder" in k))
                or (dispatch["route"] in ("atomffn", "atomqkv") and "crossAttentionBlockT" in k)
                or (dispatch["route"] == "tin" and k.startswith(("_Z8triangleI6__half", "_ZZ8triangleI6__half")))
                or (dispatch["route"] == "gg" and k.startswith("_ZN6gout903runE"))
                or (dispatch["route"] == "tt16" and k.startswith("_ZN6tout9013runGatedTin16E"))
                for k in edges[key]
            ),
            "No linked host caller for " + key,
        )
    seen = set(keys)
    while True:
        add = {v for v, via in edges.items() if seen & via} - seen
        if not add:
            break
        seen.update(add)
    for label, new in aliases.items():
        require(new in seen and new in registered, "Unverified host-to-kernel path or registration: " + new)
    dispatch["linked_callers"] = {k: sorted(edges[k]) for k in keys}
    return {k: sorted(edges[k] & seen) for k in aliases.values()}


def relink(args):
    """Compile selected body edits against an existing, unmodified Fable-style .sp split."""
    require(
        not (args.init or args.up_launcher or args.probe),
        "--relink cannot initialize a driver or run probes",
    )
    for s in ["nm", "objcopy", "readelf", "grep"]:
        require(shutil.which(s), "Missing " + s)
    root = args.relink.expanduser().resolve()
    base = snapshot(root)
    objs, exe = split_files(root, base)
    p0 = objs[0]
    if args.dispatcher:
        require(not args.from_profile, "--dispatcher does not use a timing log")
        require(shutil.which("c++filt"), "Missing c++filt")
    else:
        specs = gather_specs(p0, SP_RECIPES)
        weak = flash_pinned_stubs(p0, specs) if args.flashk else gt_pinned_stubs(p0, specs)
        if args.flashk:
            specs = {k: [z for z in specs.get(k, []) if signature(z) in weak]
                     for k in ("flash90K", "flash90K_q6Fold")}
        offered = {signature(v) for vv in specs.values() for v in vv}
        # A gate transplant needs a private launcher relocation pass. Preserve the
        # previous scope of profile-only relinks even when the log contains gates.
        gate_focus = any(v.replace(" ", "").split("<")[0] in GT_KERNELS for v in args.focus)
        profile_scope = {v for v in offered if (v.split("<")[0] in GT_KERNELS) == gate_focus}
        requested = args.focus + profile_variants(profile_scope, args.from_profile)
        if args.list:
            describe(None, query(offered, requested) if requested else offered)
            log(
                "Only the listed specializations can be replaced. All others stay at the original split."
            )
            return
        require(requested, "--relink requires --focus or --from-profile. Preview with --list.")
        selected = query(offered, requested)
        require(
            all("<" in v for v in requested),
            "Use explicit specializations for --relink. A family may also contain inaccessible kernels.",
        )
    src = args.src.expanduser().resolve()
    inp = snapshot(src)
    if not args.dispatcher:
        check_sp_edits(base, inp, {label.split("<")[0] for label in selected})
    cache = args.cache.expanduser().absolute()
    for tree in (src, root):
        require(
            tree != cache.resolve()
            and all(
                (tree / k) != cache.resolve() and tree / k not in cache.resolve().parents
                for k in (".sp", "af3/src", "af2/src", "ef2/src", "plm", "cpp")
            ),
            "Keep the cache outside source and split directories",
        )
    lock = guard_cache(cache)
    if args.object_cache:
        dest = args.object_cache.expanduser().absolute()
        for tree in (src, root, cache.resolve()):
            require(
                tree != dest.resolve()
                and tree not in dest.resolve().parents
                and dest.resolve() not in tree.parents,
                "Choose a separate private object cache outside all source and output trees",
            )
    bank = ObjectBank(dest if args.object_cache else None)
    flags = Toolchain.detect()
    toolkit = split_toolkit_check(flags, p0) if not args.list else None
    if not args.dispatcher:
        group = body_jobs(
            inp, SP_RECIPES, {k: [v for v in vv if signature(v) in selected] for k, vv in specs.items()}
        )
        require(set(group) == selected, "Missing selected specialization")

    def undef(path):
        return {k for k in capture(["nm", "-u", str(path)]).split() if k.startswith("_Z")}

    known = undef(p0)
    gates = {weak[label] for label in selected if label in weak} if not args.dispatcher else set()
    known |= gates

    def check_base():
        return {str(p.relative_to(root)): sha(p) for p in base_objs + [exe]}

    base_objs = objs.copy()
    original = check_base()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        wd = Path(tmp)
        driver = p0
        dispatch = None
        if args.dispatcher:
            result = stage_list(base, inp, p0, exe, args, flags, wd, bank)
            if result is None:
                bank.close()
                os.close(lock)
                return
            driver, group, prior, dispatch = result
            known = undef(driver)
            if args.dispatcher == "atompl":
                known |= undef(p0)
            if args.dispatcher in ("zy16", "zy16all"):
                # Give kernels with no live flag references an ordinary startup. The undefined
                # device functions inserted by no_flags must be eliminated by ptxas.
                s = get(inp, "denoisegemm90")
                for label, (code, bind) in list(group.items()):
                    k = label.split("<")[0]
                    if bind and not re.search(
                        r"dg[A-Za-z0-9_]*\s*(?:<|\()|LF_FL_PVOVF|TOK_S192_OVF", kernel(s, k)
                    ):
                        group[label] = (no_flags(code, bind), "")
        shared_ovf = args.dispatcher in (
            "zy16",
            "zy16all",
            "qmix",
            "flash16",
            "flash8",
            "flashd16",
            "flash16x2",
            "flash16x3",
            "flash8x3",
            *TOKEN_DISPATCHERS,
        )
        proj = not args.dispatcher and any(k.split('<')[0] in GT_KERNELS for k in group)
        if args.flashk:
            require(gates and len(gates) == len(group), "Select only resident flash90K kernels")
            shared_ovf = True
        if proj:
            require(all(k.split('<')[0] in GT_KERNELS for k in group), 'Keep gate projections in a separate relink run')
            shared_ovf = True
        tags = [bind for code, bind in group.values() if bind and shared_ovf]
        if tags and args.dispatcher not in TOKEN_DISPATCHERS:
            require(
                all(
                    "qb_ptr.mask" not in code and "qb_ptr.peak" not in code for code, bind in group.values()
                ),
                "Only the original PV flag is supported here",
            )

        def compile_one(item):
            label, (code, bind) = item
            if not shared_ovf:
                code = no_flags(code, bind)
            k = label.split("<")[0]
            ident = digest(code)[:16]
            alias = "warp" + ident + "_" + k
            require(alias not in code, "Name conflict")
            code = re.sub(r"\b" + re.escape(k) + r"\b", alias, code)
            f = wd / (ident + ".cu")
            out = f.with_suffix(".o")
            replace(f, code)
            dt, hit = bank.compile(flags, f, out, f.with_suffix(".log"), ("-Xptxas=-v",))
            res = resource_table(out)
            found = [sym for sym in res if alias in sym]
            require(
                len(found) == 1 and not any("warp_unavailable_" in sym for sym in res),
                "Missing kernel or live driver flag for " + label,
            )
            sym = found[0]
            orig = sym.replace(str(len(alias)) + alias, str(len(k)) + k)
            require(
                orig in known and orig != sym, "Kernel ABI mismatch or definition pinned in main: " + label
            )
            if dispatch:
                require(dispatch["dependencies"][label] == orig, "Host and kernel disagree on " + label)
            detail = f.with_suffix(".log").read_text(errors="replace")
            warnings = sorted(set(re.findall(r"\bC75\d\d\b", detail)))
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", detail)
            issues = [line.strip()[:500] for line in detail.splitlines() if re.search(r"\bC75\d\d\b", line)]
            stats = dict(
                ptxas=warnings,
                ptxas_messages=issues,
                spill_stores=max([int(a) for a, b in spills], default=None),
                spill_loads=max([int(b) for a, b in spills], default=None),
            )
            detail_sass = inspect_sass(out, sym, label, res[sym][0], args.sass)
            if detail_sass:
                stats["sass"] = detail_sass
            return out, dict(
                label=label,
                old=orig,
                new=sym,
                resources=res[sym],
                seconds=dt,
                cache_hit=hit,
                object=sha(out),
                **stats,
            )

        t0 = CLOCK()
        with ThreadPoolExecutor(args.jobs) as pool:
            startup = (
                pool.submit(
                    split_flag_driver, wd, p0, flags, tags, inp, args.dispatcher in TOKEN_DISPATCHERS
                )
                if tags
                else None
            )
            prior_job = None if dispatch else pool.submit(resource_table, exe)
            builds = pool.map(compile_one, sorted(group.items()))
            pairs = list(builds)
            if prior_job is not None:
                prior = prior_job.result()
            for _, item in pairs:
                ref = item["old"]
                if not dispatch:
                    require(ref in prior, "Original kernel missing from split " + item["label"])
                check_parameter_bank(item["label"], prior.get(ref), item["resources"])
            if startup:
                extra = startup.result()
                if proj or args.flashk:
                    init, driver = extra
                    objs = [p0, init] + objs[1:]
                else:
                    objs = extra + objs[1:]
            if startup and not (proj or args.flashk):
                dispatch["shared_flags"] = ["LF_FL_PVOVF"] + (
                    ["TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"]
                    if args.dispatcher in TOKEN_DISPATCHERS
                    else []
                )
                log("Bound split overflow flag. This test binary needs exactly one visible GPU.")
        dt = CLOCK() - t0
        report = [v for p, v in pairs]
        new = {v["old"]: v["new"] for v in report}
        require(len(new) == len(report) == len(set(new.values())), "Symbol collision")
        rules = wd / "rename.txt"
        drv = wd / "refs.o"
        replace(rules, "".join(a + " " + b + "\n" for a, b in new.items()))
        # Only unresolved references in a copy change. Every original registration
        # and fatbinary, including the unused implementations, stays intact.
        if gates:
            require(gates.issubset(new), 'Gate specialization changed')
            route_gt_calls(wd, driver, {a:b for a,b in new.items() if a not in gates}, {a:new[a] for a in gates}, drv, args.flashk)
        elif new:
            call(["objcopy", "--redefine-syms=" + str(rules), str(driver), str(drv)], wd / "copy.log")
        else:
            drv = driver
        unresolved = undef(drv)
        if args.dispatcher == "atompl":
            keep = dispatch["packer"]
            main = wd / "atom-main.o"
            replace(rules, "".join(a + " " + b + "\n" for a, b in new.items() if a != keep))
            call(["objcopy", "--redefine-syms=" + str(rules), str(p0), str(main)], wd / "copy-atom.log")
            objs[0] = main
            require(undef(drv) == (undef(driver) - {keep}) | {new[keep]}, "Atom packer reference mismatch")
            require(
                undef(main) == (undef(p0) - set(new)) | (set(new.values()) - {new[keep]}),
                "Atom consumer mismatch",
            )
            unresolved |= undef(main)
        require(unresolved == (known - set(new)) | set(new.values()), "Unexpected driver reference change")
        rows = [drv, *(objs if dispatch else objs[1:]), *[p for p, v in pairs]]
        if dispatch and dispatch.get("block_size_change"):
            rows.append(block_size_guard(wd, flags, new.values()))
        out = wd / "linked"
        link_time = call(
            [
                flags.nvcc,
                *ARCH,
                *(["-Xcompiler=-fuse-ld=gold"] if args.gold else []),
                "-Xlinker",
                "--emit-relocs",
                *map(str, rows),
                "-lcublas",
                "-lcublasLt",
                "-ldl",
                "-o",
                str(out),
            ],
            wd / "link.log",
        )
        linked = CLOCK() - START
        with ThreadPoolExecutor(2) as audit:
            inventory = audit.submit(resource_table, out)
            exe_hash = audit.submit(sha, out)
            calls = (
                atom_refs(out, dispatch, new)
                if args.dispatcher == "atompl"
                else stage_refs(out, dispatch, new)
                if dispatch
                else sp_refs(out, new)
            )
            resources = inventory.result()
            verified_hash = exe_hash.result()
        for v in report:
            require(
                (dispatch or v["old"] in resources) and resources.get(v["new"]) == v["resources"],
                "Linked resource mismatch " + v["label"],
            )
            if dispatch and dispatch["route"] == "tt16":
                v["operand_type_alias"] = v["old"]
                v["old"] = dispatch["controls"][v["label"]]
                require(v["old"] in resources, "Original 3WG control missing")
            v["original_resources"] = resources.get(v["old"])
            v["host_references"] = calls[v["new"]]
        if proj:
            if tags:
                log('Bound split overflow flag. This test binary needs exactly one visible GPU.')
            for v in report:
                require(set(v['host_references']) == {GT_LAUNCHER}, 'Unexpected gate caller')
                v['in_main'] = v['old'] in gates
                v['bound_pv_flag'] = bool(tags)
        if args.flashk:
            require(tags and len(tags) == len(report), "Missing flash overflow flag binding")
            log("Bound split overflow flag. This test binary needs exactly one visible GPU.")
            for v in report:
                q6 = re.fullmatch(r"flash90K_q6Fold<2,([45])>", v["label"])
                if q6:
                    caller = f"_ZN4fl9015launchQ6FoldCl2ILi2ELi{q6[1]}EEEbRKNS_6ParamsEj"
                    require(set(v["host_references"]) == {caller}, "Unexpected q6Fold caller")
                require(all(FLASH_LAUNCHER.match(h) for h in v["host_references"]),
                        "Unexpected flash90K caller")
                require(any(h != "_ZN4fl9015fl90Hacc16Cl2OkEi" for h in v["host_references"]),
                        "Found only the CL2 occupancy check, missing flash90K launch")
                v["in_main"] = v["old"] in gates
                v["bound_pv_flag"] = True
        if args.verify or proj or args.flashk:
            require(
                resources == {**prior, **{v["new"]: v["resources"] for v in report}},
                "Baseline kernel inventory changed",
            )
        require(
            original == check_base() and snapshot(root) == base and snapshot(src) == inp,
            "Source or split changed during build",
        )
        result = cache / ("cf-af3-dispatch" if dispatch else "cf-af3-relink")
        stats = dict(
            mode="restricted split experiment",
            base=str(root),
            base_fingerprint=fp(base),
            base_objects=original,
            source=str(src),
            source_fingerprint=fp(inp),
            selected=report,
            toolchain=flags.identity,
            cuda_toolkit=toolkit,
            compile_seconds=dt,
            link_seconds=link_time,
            linked_seconds=linked,
            sha256=verified_hash,
            variants=len(resources),
            inventory=bool(args.verify or proj or args.flashk),
        )
        if dispatch:
            stats.update(mode="dispatcher experiment", dispatcher=dispatch)
        if args.gold:
            stats["linker_request"] = "gold"
        if args.object_cache:
            stats.update(object_hits=bank.hit, object_builds=bank.miss, not_saved=bank.uncached)
            log(f"Object cache {bank.hit} reused, {bank.miss} compiled, {bank.uncached} not saved")
        bank.close()
        stats["seconds"] = CLOCK() - START
        replace(result.with_suffix(".json"), encode(stats))
        os.replace(out, result)
        for v in report:
            diagnostic = ""
            if v["ptxas"]:
                diagnostic += "  ptxas " + ",".join(v["ptxas"])
                if "C7512" in v["ptxas"]:
                    diagnostic += " (WGMMA serialized, register pressure)"
            if v["spill_stores"] or v["spill_loads"]:
                diagnostic += f"  spill stores/loads {v['spill_stores']}/{v['spill_loads']} B"
            log(
                f"{v['label']}  REG {(v['original_resources'] or ['new'])[0]} -> {v['resources'][0]}  {len(v['host_references'])} host references"
                + diagnostic
            )
            if "sass" in v:
                log(v["sass"])
        log(f"{result}  linked {linked:.3f} s  checked total {CLOCK() - START:.3f} s")
        if dispatch:
            log(
                "The requested dispatcher overrides the original weak function in this build. No GPU execution."
            )
        else:
            log("Focused split build. Unselected kernels and the launcher are unchanged. No GPU execution.")
    os.close(lock)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path.cwd(), help="Checkout root (read only)")
    ap.add_argument("--cache", type=Path, help="Private directory used for cached objects and output")
    ap.add_argument(
        "--init", action="store_true", help="First build, compile all objects and verify the link"
    )
    ap.add_argument(
        "--up-launcher",
        action="store_true",
        help="On initialization also split the C129 UP kernel selector and launcher for fast host edits",
    )
    ap.add_argument("--list", action="store_true", help="Print the active variants in the cached driver")
    ap.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Maximum concurrent compilations, default 8",
    )
    ap.add_argument(
        "--focus",
        action="append",
        default=[],
        metavar="NAME",
        help="Explicit experiment only. Repeat a family name or quoted specialization. Other variants stay at the original baseline. Output is cf-af3-focus.",
    )
    ap.add_argument(
        "--from-profile",
        type=Path,
        action="append",
        default=[],
        metavar="LOG",
        help="Focused experiment using active template names from a text timing log. Repeat to combine logs. Use --list first to inspect the selection.",
    )
    ap.add_argument(
        "--sass",
        action="store_true",
        help="With --probe or --relink, count static instructions per rebuilt kernel including WGMMA waits",
    )
    ap.add_argument(
        "--probe",
        action="append",
        default=[],
        metavar="NAME",
        help="Compile only the named kernel. No driver, cache or executable. Quote an explicit specialization. Repeat for multiple probes.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Also inspect every active kernel and the three flag definitions after linking",
    )
    ap.add_argument(
        "--relink",
        type=Path,
        metavar="BASE",
        help="Use finished WARP .sp split at BASE and focused body edits in --src without an initial build. Outputs cf-af3-relink. See --list.",
    )
    ap.add_argument(
        "--dispatcher",
        choices=sorted(STAGE_ROUTES),
        help="With --relink, replace incoming triangle projections (tin), 64-row atom FFN (atomffn) or FFN plus QKV (atomqkv), atom attention and its paired logit packer (atompl), 16-bit triangle output/input (tt16), token attention (tok90 for run2x2, tok3 for runR3OneWave<7>, tok3f for runR3Full, tok3vt for launchR3Pv8t, tok4 for body-only edits to tok90R4_128ctaK), 4x4 attention (flash16, flash8), 4x2 and 4x3 attention (flash16x2, flash16x3, flash8x3; changed 512 or 640 thread count requires matching launch and only rebuilt variants may run), D16 attention (flashd16), mixed QKVG (qmix), FP16 OUT/DOWN (zy16 for short shapes, zy16all for all OUT/DOWN ZeroY shapes), FP8 OUT/DOWN (zy8) or UP (up8) host dispatcher plus its new and changed template variants. Writes cf-af3-dispatch.",
    )
    ap.add_argument(
        "--new-only",
        action="store_true",
        help="Dispatcher experiments only. Leave existing specializations unchanged unless named by --focus.",
    )
    ap.add_argument(
        "--object-cache",
        type=Path,
        help="Optional private compiler cache for --relink. Share only between your own sequential scratch builds. Recheck system headers, generated input and objects before reuse.",
    )
    ap.add_argument(
        "--gold",
        action="store_true",
        help="Use GNU gold for the development link on Linux when available. With --relink only.",
    )
    ap.add_argument(
        "--pin-names",
        action="store_true",
        help="With --probe, print PIN and the compiler symbol for every probed template. Select known device-global users only. Review before merging into a split pin file.",
    )
    ap.add_argument("--flashk", action="store_true",
                    help="With --relink, select only in-main short flash90K and flash90K_q6Fold templates via --focus or --from-profile. Requires one visible GPU when running. The host launcher is unchanged.")
    args = ap.parse_args()
    if args.flashk and (not args.relink or args.dispatcher):
        ap.error("--flashk requires --relink without --dispatcher")
    if (args.gold or args.object_cache) and not args.relink:
        ap.error("--gold and --object-cache are for --relink only")
    if args.gold and not shutil.which("ld.gold"):
        ap.error("GNU gold not installed")
    if args.pin_names and not args.probe:
        ap.error("--pin-names requires --probe")
    if args.dispatcher and not args.relink:
        ap.error("--dispatcher requires --relink")
    if args.new_only and not args.dispatcher:
        ap.error("--new-only requires --dispatcher")
    if args.dispatcher and args.list and not args.cache:
        ap.error("--dispatcher --list requires a cache for the temporary host object")
    if args.sass and not (args.probe or args.relink):
        ap.error("--sass requires --probe or --relink")
    if args.jobs < 1:
        ap.error("jobs must be positive")
    os.umask(0o077)
    if not args.probe and not args.cache and not (args.relink and args.list):
        ap.error("--cache is required unless using --probe")
    try:
        if args.relink:
            relink(args)
        elif args.probe:
            probe(args)
        else:
            build(args)
    except (OSError, ValueError, RuntimeError, KeyError, sp.CalledProcessError) as e:
        print("Build failed. No new executable published.", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
