#!/usr/bin/env python3
"""Check that the fast builder recognizes this checkout. Only --relink needs CUDA tools."""

import argparse
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
QUICK = HERE / "warp-quick.py"


def extract(q, files, route):
    """Use the same launcher parsers as warp-quick.py, without compiling anything."""
    if route in ("atomqkv", "atomffn"):
        q["affn_host"](files, route == "atomqkv")
    elif route == "atompl":
        q["atom_extract"](files)
    elif route == "tt16":
        q["tin_extract"](files)
    else:
        if route == "tok3":
            q["tok3_check"](files, files)
        q["stage_dispatch"](files, route)


def compile_launcher(src, base, route, cache):
    cmd = [
        sys.executable, "-B", str(QUICK), "--src", str(src), "--relink", str(base),
        "--cache", str(cache), "--dispatcher", route, "--list",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout.strip() or f"launcher compiler exited {proc.returncode}")


def main():
    q = runpy.run_path(str(QUICK))
    routes = sorted(q["STAGE_ROUTES"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=HERE.parents[2], help="Checkout root")
    parser.add_argument("--dispatcher", action="append", choices=routes, help="Limit checks. Repeat to combine.")
    parser.add_argument("--relink", type=Path, help="Also compile launcher listings against this matching split")
    args = parser.parse_args()
    chosen = list(dict.fromkeys(args.dispatcher or routes))
    try:
        src = args.src.resolve(strict=True)
        files = q["snapshot"](src)
        if args.relink:
            base = args.relink.resolve(strict=True)
            if files != q["snapshot"](base):
                parser.error("Split and source files differ. Use a matching split or omit --relink.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    failed = []
    for route in chosen:
        try:
            extract(q, files, route)
            if args.relink:
                with tempfile.TemporaryDirectory(prefix="warp-check-") as tmp:
                    compile_launcher(src, base, route, Path(tmp) / "cache")
        except (ValueError, KeyError, IndexError, OSError, RuntimeError) as exc:
            print(f"{route} failed. {exc}", file=sys.stderr)
            failed.append(route)
    action = "extraction and host listing" if args.relink else "extraction"
    print(f"Passed {len(chosen) - len(failed)}/{len(chosen)} launcher checks ({action}).")
    if failed:
        print("Review the matching parser and launcher for " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
