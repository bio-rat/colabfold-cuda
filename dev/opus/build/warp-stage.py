#!/usr/bin/env python3
"""Stage sources and the unchanged host object for a WARP development build.

No compiler, generated executable, git command or GPU work is run here.
Use a trusted prior build of this checkout. Only a new directory is allowed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

ROOTS = ("af3/src", "af2/src", "ef2/src", "plm", "cpp")
KINDS = {".cu", ".cuh", ".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".inc", ".inl", ".def", ".ipp"}
HOST = "cpp/featurise/standalone.o"
NEEDED = ("af3/src/af3.cu", "af3/src/fp8pair.cu", "cpp/featurise/standalone.cpp")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_file(f):
    st = f.lstat()
    require(stat.S_ISREG(st.st_mode) and 0 <= st.st_size < 64 << 20, f"Unexpected file {f}")
    with os.fdopen(os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as h:
        require(os.path.samestat(st, os.fstat(h.fileno())), f"File changed {f}")
        b = h.read((64 << 20) + 1)
    require(len(b) == st.st_size, f"File size changed {f}")
    return b


def snapshot(base):
    files = {}
    for sub in ROOTS:
        root = base / sub
        require(root.is_dir() and root.resolve() == root, f"Missing or redirected directory {root}")
        before = len(files)
        for f in root.rglob("*"):
            if (
                f.is_symlink()
                and f.parent == base / "cpp/featurise"
                and f.suffix not in KINDS
                and os.readlink(f) == "featurise"
            ):
                continue
            require(not f.is_symlink(), f"Review symlink {f} separately")
            if f.suffix in KINDS and not f.is_dir():
                name = str(f.relative_to(base))
                files[name] = read_file(f)
        require(len(files) > before, f"No sources in {root}")
    for name in NEEDED:
        require(files.get(name), f"Missing or empty {name}")
    return files


def stage(base, source, dest):
    base = base.resolve(strict=True)
    source = source.resolve(strict=True)
    dest = dest.parent.resolve(strict=True) / dest.name
    require(re.fullmatch(r"/[0-9A-Za-z_./+-]+", str(dest)), "Use a simple path for the split compiler")
    require(
        dest.name not in ("", ".", "..") and not os.path.lexists(dest), f"Need a fresh slot, found {dest}"
    )
    require(
        base not in dest.parents and source not in dest.parents,
        "Choose a destination outside both source trees",
    )
    before = snapshot(base)
    current = snapshot(source)
    changed = sorted(k for k in before.keys() | current.keys() if before.get(k) != current.get(k))
    require(
        before.keys() == current.keys(), "Source list changed. Check the includes and prepare a fresh base."
    )
    require(
        all(k.startswith("af3/src/") for k in changed),
        "Sources outside af3/src changed. Check the host object and prepare a fresh base.",
    )
    obj = read_file(base / HOST)
    require(obj.startswith(b"\x7fELF") and len(obj) > 1024, "Expected a compiled standalone host object")
    dest.mkdir(mode=0o700)
    for name, blob in {**current, HOST: obj}.items():
        f = dest / name
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with f.open("xb") as h:
            h.write(blob)
    require(snapshot(dest) == current == snapshot(source), "Source changed while staging")
    require(read_file(dest / HOST) == obj == read_file(base / HOST), "Host object changed while staging")
    print(
        json.dumps(
            {
                "slot": str(dest),
                "sources": len(current),
                "changed": changed,
                "host_sha256": digest(obj),
                "source_sha256": digest(
                    json.dumps(
                        {k: digest(v) for k, v in current.items()}, sort_keys=True, separators=(",", ":")
                    ).encode()
                    + b"\n"
                ),
            },
            sort_keys=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Trusted previous build on this host")
    parser.add_argument("--src", required=True, type=Path, help="Source checkout with only candidate edits")
    parser.add_argument("--slot", required=True, type=Path, help="New directory for compilation")
    args = parser.parse_args()
    try:
        stage(args.base, args.src, args.slot)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Staging stopped. {exc}\n")


if __name__ == "__main__":
    main()
