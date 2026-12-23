#!/usr/bin/env python3
"""Exercise the split and pinning logic with tiny CUDA sources. Built executables are never launched."""

from pathlib import Path
import runpy
import tempfile
import sys
import re
import subprocess as sp

here = Path(__file__).resolve().parent
script = here / "warp-split.py"


def check_flash_tags():
    """Exercise the declaration dependency without needing a model checkout."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    extract = runpy.run_path(str(quick))["flash_body_switches"]
    name = "streamRows8_4x4K"
    tag = "template <bool V> struct HintTag { static constexpr bool value = V; };\n"
    body = "\ntemplate <int N>\n__global__ void " + name + "(int i) {\n  feed(HintTag<true>{});\n}\n"
    if extract(tag + body, name) != tag or extract(body.replace("HintTag<true>{}", "i"), name):
        raise RuntimeError("The flash slice did not preserve the expected tag dependencies")
    for decl in ("", tag + tag, tag.replace("= V;", "= !V;")):
        try:
            extract(decl + body, name)
        except ValueError as exc:
            if "HintTag" in str(exc):
                continue
            raise
        raise RuntimeError("An unrecognized flash hint declaration passed the check")
    print("Flash slice checks passed")


def check_quick_helpers():
    """Exercise late flash selectors, optional variants and fused atom launchers."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    q = runpy.run_path(str(quick))

    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise RuntimeError(f"{fn.__name__} accepted an incompatible declaration")

    short = q["gg_short16_selector"]
    takes = "short16To4x3(n)"
    sel = "inline bool short16To4x3(int n) {\n  return n > 0;\n}\n"
    if short("", "") or short(sel, "") or short(sel, takes) != sel:
        raise RuntimeError("Incorrect short-tail layout selector")
    for bad in ("", sel + sel, sel.replace("int n", "long n"), sel.replace("return", "#if 0\nreturn")):
        reject(short, bad, takes)

    isolate = q["gg_kv_policy"]
    kernel = "__global__ void kv8pFillK(int n) {\n}\n"
    proto = "void kv8pPadFill(uint8_t* buf, int n, int T)"
    wrapper = "inline " + proto + " {\n  kv8pFillK<<<1, 1>>>(n);\n}\n"
    body = kernel + wrapper
    if isolate("old") != "old" or isolate("pre\n" + body + "post") != "pre\n" + proto + ";\npost":
        raise RuntimeError("Unexpected shared padding helper in launcher")
    for bad in (kernel, wrapper, body + body, body.replace("int T", "long T"),
                body + "__global__ void extra() {}", body + "other<<<1, 1>>>();"):
        reject(isolate, bad)

    helper = q["flash_selector_decl"]
    for route, name, args in (
        ("flash8", "flQ8Slots2", "int n, int lastKeys"),
        ("flash16", "flMultiProd48", "int n"),
    ):
        call = name + "(n)"
        decl = f"inline bool {name}({args}) " + "{\n  return n > 0;\n}\n"
        if helper(decl, call, route) != decl or helper(decl, "", route) or helper(decl, call, "tok90"):
            raise RuntimeError("Host selector extraction failed")
        for bad in ("", decl + decl, decl.replace("int n", "long n"),
                    decl.replace("return n > 0;", "{ return false; }"),
                    decl.replace("return n > 0;", "#if 0\n#endif")):
            reject(helper, bad, call, route)

    check = q["check_known_variants"]
    check("flashd16", ["a"], ["a"], "decl", "decl")
    check("tok90", ["a"], ["a", "b"], "decl", "decl\nother")
    reject(check, "flashd16", ["a"], ["a", "b"], "decl", "decl\nother")
    reject(check, "flashd16", ["a"], ["a"], "decl", "changed")
    reject(check, "tok90", ["a"], [], "decl", "")
    reject(check, "tok90", ["a"], ["a"], "decl", "changed")

    outputs = q["affn_output_args"]
    for isq, launcher, old, extra, names in (
        (True, "runQkvLn", "const __nv_bfloat16* act16 = nullptr",
         "__nv_bfloat16* stActOut16 = nullptr, bool* didStAct16 = nullptr", ["stActOut16", "didStAct16"]),
        (False, "runLn", "bool* didActOut16 = nullptr",
         "bool skipAct32 = false, bool* didSkipAct32 = nullptr", ["skipAct32", "didSkipAct32"]),
    ):
        proto = "inline void " + launcher + "(" + old
        full = proto + ", " + extra + ")"
        if outputs(proto + ")", isq) or outputs(full, isq) != names:
            raise RuntimeError("Atom launch arguments are out of order")
        reject(outputs, full + full, isq)
        reject(outputs, full.replace("bool*", "long*"), isq)
    for func, marker in (("affn_fusion_declarations", "FUSEQ"), ("affn_start_declarations", "STARTQ")):
        if q[func]("", ""):
            raise RuntimeError("Unused atom state leaked into the launcher")
        reject(q[func], "", marker)


def check_token_epilogues():
    """Only token launchers that call the runtime predicate need its declaration."""
    quick = here / "warp-quick.py"
    if not quick.is_file():
        return
    declare = runpy.run_path(str(quick))["tok_epi_decl"]
    body = "p.halfEpi = tokH2EpiOn();"
    decl = "inline bool tokH2EpiOn() {\n  return true;\n}\n"
    if declare(decl, body) != "bool tokH2EpiOn();\n" or declare(decl, "") or declare("", ""):
        raise RuntimeError("The token epilogue predicate was not bound to the original build")
    for source in ("", decl + decl, decl.replace("bool", "int"), decl.replace("()", "(int mode)")):
        try:
            declare(source, body)
        except ValueError as exc:
            if "epilogue predicate" in str(exc):
                continue
            raise
        raise RuntimeError("Unexpected token epilogue declaration accepted")
    print("Token epilogue checks passed")


def check_registration_tail(base, tmp):
    """Truncate a private copy around a device-global kernel and compare the assignments."""
    v = runpy.run_path(str(script))
    pins = v["pins"]
    keep = pins["names"](base / ".sp-pin")
    folder = base / ".sp"
    text = (folder / "stub.c").read_text()
    marker = "__cudaRegisterEntry("
    starts = [m.start() for m in re.finditer(re.escape(marker), text)]
    if len(starts) < 3:
        raise RuntimeError("Need several generated registrations for the truncation test")
    stub = tmp / "test.stub.c"
    out = tmp / "tail-check"
    out.mkdir()
    for cut in (starts[1], starts[1] + len(marker) + 1, starts[-1] + len(marker) + 1):
        stub.write_text(text[:cut])
        _, recovered = pins["entries"](stub)
        if not recovered:
            raise RuntimeError("Missing recovery of a buffered registration")
        if cut == starts[1] and not any(k in keep for _, _, k in recovered):
            raise RuntimeError("Test did not cover a pinned registration")
        v["assign"](stub, out, 2, keep)
        for i in range(3):
            for suffix in ("inc", "syms"):
                name = f"part{i}.{suffix}"
                if (folder / name).read_bytes() != (out / name).read_bytes():
                    raise RuntimeError("Tail recovery changed " + name)
    short = text[: starts[1]]
    for malformed in (
        short.replace("__cudaLaunch(", "__badLaunch(", 1),
        short.replace("((void ( *)(", "((void ( *)(long, ", 1),
        short + marker + "invalid);",
        short.replace("__cudaRegisterEntry(", "__badRegistration(", 1),
    ):
        stub.write_text(malformed)
        try:
            pins["entries"](stub)
        except ValueError:
            continue
        raise RuntimeError("Invalid kernel inventory accepted")
    print("Registration tail, pin, declarations and malformed wrapper checks passed.")


def call(*args, expected=True):
    proc = sp.run([sys.executable, "-B", str(script), *args], capture_output=True, text=True)
    if bool(proc.returncode) == expected:
        print(proc.stdout, proc.stderr)
        raise RuntimeError(f"Unexpected result from {args}")
    return proc.stdout


def test():
    check_flash_tags()
    check_token_epilogues()
    check_quick_helpers()
    with tempfile.TemporaryDirectory(prefix="warp-smoke-") as tmp:
        tmp = Path(tmp)
        src = tmp / "input"
        p = src / "af3/src"
        for name in ("af3/src", "cpp/featurise", "ef2/src", "af2/src", "plm"):
            d = src / name
            d.mkdir(parents=True)
            (d / "empty.h").write_text("#pragma once\n")
        host = src / "cpp/featurise/standalone.cpp"
        host.write_text("int host_value(int a){return a+1;}\n")
        (p / "fp8pair.cu").write_text("int unused_peer(int i){return i*5;}\n")
        code = """#include <cuda_runtime.h>
__device__ int counter;
struct Param { int* p; };
template<int C>
__global__ void demo(const __grid_constant__ Param a) {
    if constexpr(C==3) atomicAdd(&counter,1);
    a.p[threadIdx.x]=C;
}
void launch(Param a) {
"""
        code += "".join(f"  demo<{k}><<<1,32>>>(a);\n" for k in range(12))
        code += "}\nint main(){return 0;}\n"
        (p / "af3.cu").write_text(code)
        base = tmp / "first"
        opts = ["--src", src, "--parts", "2"]
        for flag, value in [("--jobs", "0"), ("--jobs", "-2"), ("--nvcc-threads", "-1"), ("--split-compile", "-1")]:
            invalid_slot = tmp / "invalid-budget"
            call(*opts, flag, value, "--slot", invalid_slot, expected=False)
            if invalid_slot.exists():
                raise RuntimeError(f"Bad {flag} reached staging")
        print(call(*opts, "--slot", base))
        print(call("--replay", base))
        check_registration_tail(base, tmp)
        pins = (base / ".sp-pin").read_text().splitlines()
        if not any("demoILi3E" in k for k in pins):
            raise RuntimeError("The kernel writing the device global was not pinned on this toolkit")
        call(*opts, "--slot", base, expected=False)
        new = tmp / "next"
        (p / "af3.cu").write_text(code.replace("a.p[threadIdx.x]=C;", "a.p[threadIdx.x]=C+1;"))
        print(call(*opts, "--slot", new, "--previous", base))
        print(call("--replay", new))
        if (new / ".sp/pass1.p0.csv").exists():
            raise RuntimeError("Unexpected second compilation")
        call(*opts, "--slot", tmp / "missing", "--overlap-front-end", expected=False)
        fast = [*opts, "--previous", base, "--overlap-front-end"]
        same = tmp / "same"
        out = call(*fast, "--slot", same, "--jobs", "2")
        print(out)
        if "Overlapped inventory verified" not in out or (same / ".sp/discarded").exists():
            raise RuntimeError("Body change should keep the same owners")
        print(call("--replay", same))
        for i in range(3):
            for suf in ("inc", "syms", "gl"):
                if not i and suf == "gl":
                    continue
                name = f".sp/part{i}.{suf}" if suf != "gl" else f".sp/p{i}.gl"
                if (same / name).read_bytes() != (new / name).read_bytes():
                    raise RuntimeError("Different generated files: " + name)
        if (same / ".sp-pin").read_bytes() != (new / ".sp-pin").read_bytes():
            raise RuntimeError("Different pin set")

        def instructions(root):
            text = sp.check_output(["cuobjdump", "-sass", str(root / "cf-af3-sp")], text=True)
            result = {}
            for part in text.split("Function : ")[1:]:
                name = part.splitlines()[0].strip()
                body = re.findall(r"/\* 0x([0-9a-f]{16}) \*/", part)
                if not body or len(body) % 2 or name in result:
                    raise RuntimeError("Bad instruction sequence for " + name)
                result[name] = tuple(body)
            if len(result) != 12:
                raise RuntimeError("Expected 12 CUDA functions")
            return result

        candidate = instructions(same)
        if candidate != instructions(new) or candidate == instructions(base):
            raise RuntimeError("Edited code did not match across the two build methods")
        serial = tmp / "serial"
        out = call(*fast, "--slot", serial, "--jobs", "1", "--nvcc-threads", "1", "--split-compile", "1")
        if "Overlapped inventory verified" not in out or (serial / ".sp/discarded").exists():
            raise RuntimeError("Serial validation failed")
        call("--replay", serial)
        for i in range(3):
            for kind in ("inc", "syms"):
                name = f".sp/part{i}.{kind}"
                if (serial / name).read_bytes() != (new / name).read_bytes():
                    raise RuntimeError("Worker budget changed assignment " + name)
        if (serial / ".sp-pin").read_bytes() != (new / ".sp-pin").read_bytes():
            raise RuntimeError("Serial build changed the pin set")
        print(
            "All 12 changed device functions checked against the conventional split.",
            sum(candidate[k] != v for k, v in instructions(base).items()),
            "bodies differ from the original build.",
        )
        changed = tmp / "new-kernel"
        (p / "af3.cu").write_text(code.replace("}\nint main()", " demo<12><<<1,32>>>(a);\n}\nint main()"))
        out = call(*fast, "--slot", changed, "--jobs", "2")
        print(out)
        if "Assignment changed" not in out or not (changed / ".sp/discarded").is_dir():
            raise RuntimeError("Need to discard stale assignment")
        if "13 template declarations" not in call("--replay", changed):
            raise RuntimeError("New specialization was skipped")

        def extra_global(c):
            return code.replace("C==3", f"C==3 || C=={c}")

        (p / "af3.cu").write_text(extra_global(8))
        extra = tmp / "same-name"
        out = call(*fast, "--slot", extra, "--jobs", "2")
        print(out)
        if "Overlapped inventory verified" not in out or "Repeating with" not in out:
            raise RuntimeError("Expected the final global-reference scan to require a second pass")
        if "demoILi8E" not in (extra / ".sp-pin").read_text():
            raise RuntimeError("Missing new device-global pin")
        print(call("--replay", extra))
        (p / "af3.cu").write_text("this input should fail compilation\n" + code)
        invalid = tmp / "invalid"
        call(*fast, "--slot", invalid, expected=False)
        if (invalid / "cf-af3-sp").exists():
            raise RuntimeError("Invalid source linked")
        (p / "af3.cu").write_text(code)
        # A failed auxiliary compilation must block linking, even on a verified overlap.
        pair = p / "fp8pair.cu"
        original = pair.read_bytes()
        pair.write_text("#error auxiliary compilation failure\n")
        bad_pair = tmp / "bad-pair"
        call(*fast, "--slot", bad_pair, "--jobs", "2", expected=False)
        if (bad_pair / "cf-af3-sp").exists():
            raise RuntimeError("Linked despite failed fp8pair compilation")
        pair.write_bytes(original)
        host.write_text("int different(int i){return i;}\n")
        call(*opts, "--slot", tmp / "changed", "--previous", base, expected=False)
        other = new / ".sp/part1.inc"
        other.write_text(other.read_text() + "//changed\n")
        call("--replay", new, expected=False)
        print(
            "Split, worker limits, seeded build, overlap, assignment change, global change, invalid source, auxiliary failure, host-input check and replay passed."
        )


if __name__ == "__main__":
    test()
