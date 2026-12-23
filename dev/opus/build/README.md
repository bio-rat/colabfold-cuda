# Faster AF3 builds for Hopper

Use these optional tools for kernel experiments on a trusted Linux checkout. They compile for
`sm_90a` and never launch the model. The regular build is still `bash build.sh`. Keep the tools
and the CUDA sources at the same revision. Run the examples from the repository root in Bash.

## Check launcher changes before sending a patch

```bash
tools=dev/opus/build
python3 -B "$tools/check-launchers.py"
```

This checks the launchers against the current source with Python 3.10+ and the initialized
`cpp` submodule. No GPU or CUDA toolkit is needed. If a launcher changes, update its parser
in `warp-quick.py` in the same patch. Use `--dispatcher tt16` to check just one route.
A successful parse alone cannot establish that the generated CUDA compiles.

## Make the first split

Use GCC with C++17, GNU binutils including `c++filt`, and the CUDA toolkit with `nvcc`,
`cuobjdump`, cuBLAS and cuBLASLt. We tested on Linux x86-64 with CUDA 13.0.
Keep the build directories outside the checkout. The first build can take several minutes
and may need two compiler passes.

```bash
tools=dev/opus/build
work=$(mktemp -d)
echo "Build directory $work"
python3 -B "$tools/warp-split.py" --src "$PWD" --slot "$work/base" --parts 10 --jobs 4
python3 -B "$tools/warp-split.py" --replay "$work/base"
python3 -B "$tools/check-launchers.py" --relink "$work/base" --dispatcher tt16
```

The split writes `$work/base/cf-af3-sp`. Keep the whole directory. Replay checks how templates
are assigned to objects and checks the device-global scan reports. The last command also
compiles the host launcher and checks its dependencies against the matching split.
Omit `--dispatcher tt16` to check every launcher. The source must still match the split.

Keep `--parts` fixed for comparisons. It controls which templates compile together.
Reduce `--jobs` on shared machines. For tighter memory limits, try `--nvcc-threads 1 --split-compile 1`.
To test the builder on small CUDA fixtures, run `python3 -B "$tools/verify-split.py"`.

## Rebuild a kernel

Keep the same shell and build a control from the untouched checkout. This example replaces the
three-warpgroup 16-bit triangle launcher and every specialization it references.

```bash
args=(--src "$PWD" --relink "$work/base" --object-cache "$work/objects"
      --dispatcher tt16 --verify --sass -j 3)
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/control" --list
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/control"
# After editing only the supported function in af3/src/tout90.cuh
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/trial"
```

Compare `cf-af3-dispatch` in the control and trial directories. Inspect the JSON files and
confirm your input actually uses the rebuilt kernels. Add `--gold` to both builds if GNU gold
is available. A successful link checks the build only. Compare outputs and warm timings separately.

For other launchers, see `warp-quick.py --help` and preview the selection with `--list`.
In the `tin` dispatcher, `--focus` adds to the set selected by body edits. To isolate one
existing specialization in a diagnostic build, combine `--new-only` with its exact `--focus`
name. This still includes genuinely new specializations. The `tt16` and `atompl` routes
always rebuild their complete group.

For broader edits, make a complete new split in a fresh slot. With only `af3/src` changes
and the same host and toolchain, add `--previous "$work/base"` to reuse the checked layout
information. The device-global scan still runs. Start fresh after changing shared dependencies,
the submodule or toolchain. Validate any candidate with a complete build.

## Credits

The split uses Fable’s partitioning work. [KITE](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967239492)
and [ANaka](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967519731) contributed
worker scheduling and validation. [DANIAL](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955398522)
identified the missing flash attention hint declaration.
