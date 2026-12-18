#!/usr/bin/env bash
# Build the CUDA parity harness and the CUDA sin/cos check against a PufferLib checkout, on a Linux machine with
# an NVIDIA GPU and nvcc. Usage: build_parity.sh PUFFERLIB_DIR [OUT_DIR]
#
# breakout.cu comes from PUFFERLIB_DIR, which must be the pinned revision (run_cuda.sh checks it out and verifies
# it against reference/MANIFEST.sha256). Device code is compiled with the options PufferLib's build.sh uses for the
# trainer's env: nvcc -O2 --threads 0 -arch=native -std=c++17, no fast math. Override the architecture with
# NVCC_ARCH (for example sm_120 for an RTX 5090) when -arch=native cannot see the GPU.
#
# Builds: strict and fma, the device code as PufferLib compiles it (nvcc fuses multiply-adds by default) against the
# reference without and with contraction; and unfused (BENCHMARK_PLAN.md amendment 8), the same with -fmad=false
# against the strict reference, so that neither side fuses: the CUDA battery's logic gate.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xp="$(dirname "$here")"
puffer="$(cd "${1:?usage: build_parity.sh PUFFERLIB_DIR [OUT_DIR]}" && pwd)"
out="${2:-$xp/build}"
nvcc_bin="${NVCC:-nvcc}"
arch="${NVCC_ARCH:-native}"

command -v "$nvcc_bin" >/dev/null || { echo "nvcc not found (set NVCC)" >&2; exit 1; }
[ -f "$puffer/ocean/breakout/breakout.cu" ] || { echo "$puffer has no ocean/breakout/breakout.cu" >&2; exit 1; }

# The vendored copy and the checkout must be the same file: the reference is compiled from the vendored copy.
if ! cmp -s "$puffer/ocean/breakout/breakout.cu" "$xp/reference/pufferlib/ocean/breakout/breakout.cu"; then
    echo "breakout.cu in $puffer differs from the vendored reference copy; check out the pinned revision" >&2
    exit 1
fi

make -C "$xp" ref-objs test-ref eval-objs
mkdir -p "$out"

nvcc_flags=(-O2 --threads 0 "-arch=$arch" -std=c++17
    -Xcompiler=-Wno-narrowing --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128)
includes=(-I"$here/shim" -I"$puffer" -I"$puffer/src" -I"$xp/reference" -I"$xp/parity" -I"$xp/eval")
# The evaluator's policy code, for the harness's --mode native (BENCHMARK_PLAN.md, amendment 5).
eval_objs=("$xp/build/eval_policy.o" "$xp/build/eval_policy_puffer.o" "$xp/build/eval_policy_mpw.o")

for mode in strict fma; do
    echo "building breakout_parity_cuda_$mode"
    "$nvcc_bin" "${nvcc_flags[@]}" "${includes[@]}" -DREF_MODE="\"$mode\"" \
        "$here/breakout_parity_cuda.cu" "$xp/build/breakout_ref_$mode.o" "${eval_objs[@]}" -lm \
        -o "$out/breakout_parity_cuda_$mode"
done
unfused_flags=(-fmad=false)
echo "building breakout_parity_cuda_unfused"
"$nvcc_bin" "${nvcc_flags[@]}" "${unfused_flags[@]}" "${includes[@]}" -DREF_MODE="\"strict\"" \
    "$here/breakout_parity_cuda.cu" "$xp/build/breakout_ref_strict.o" "${eval_objs[@]}" -lm \
    -o "$out/breakout_parity_cuda_unfused"
echo "building trig_check_cuda"
"$nvcc_bin" "${nvcc_flags[@]}" -I"$xp/parity" "$here/trig_check_cuda.cu" -o "$out/trig_check_cuda"

{
    echo "nvcc: $("$nvcc_bin" --version | tail -n 2 | tr '\n' ' ')"
    echo "arch: $arch"
    echo "flags: ${nvcc_flags[*]}"
    echo "unfused: ${unfused_flags[*]}, against the strict reference (amendment 8)"
    echo "pufferlib: $(git -C "$puffer" rev-parse HEAD 2>/dev/null || echo unknown)"
} > "$out/build_info_cuda.txt"
echo "built into $out"
