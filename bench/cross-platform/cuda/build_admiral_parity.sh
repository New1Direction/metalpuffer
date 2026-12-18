#!/usr/bin/env bash
# Build the CUDA Admiral parity harness against a PufferLib checkout, on a Linux machine with an NVIDIA GPU and nvcc.
# Usage: build_admiral_parity.sh PUFFERLIB_DIR [OUT_DIR]
#
# Separate from build_parity.sh (Breakout), so that nothing here can stop the Breakout benchmark: the CUDA runner
# reports Admiral's parity but does not gate on it. admiral.cu comes from PUFFERLIB_DIR, which must be the pinned
# revision. Device code is compiled with the options PufferLib's build.sh uses for the trainer's env: nvcc -O2
# --threads 0 -arch=native -std=c++17, no fast math (so --fmad=true, nvcc's default). Override the architecture
# with NVCC_ARCH (for example sm_120 for an RTX 5090) when -arch=native cannot see the GPU.
#
# Builds, each linked with a reference object from make -C bench/cross-platform admiral:
#   admiral_parity_cuda_strict   the env with the trainer's flags, against the strict reference
#   admiral_parity_cuda_fma      the same env, against the fma reference (contracted, as nvcc contracts by default)
#   admiral_parity_cuda_nofmad   the env with --fmad=false, against the strict reference: only the math library can
#                                differ, so with --math-sub it must match exactly
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xp="$(dirname "$here")"
puffer="$(cd "${1:?usage: build_admiral_parity.sh PUFFERLIB_DIR [OUT_DIR]}" && pwd)"
out="${2:-$xp/build}"
nvcc_bin="${NVCC:-nvcc}"
arch="${NVCC_ARCH:-native}"

command -v "$nvcc_bin" >/dev/null || { echo "nvcc not found (set NVCC)" >&2; exit 1; }

# The vendored copies and the checkout must be the same files: the reference is compiled from the vendored copies.
for f in ocean/admiral/admiral.cu ocean/admiral/admiral.h; do
    [ -f "$puffer/$f" ] || { echo "$puffer has no $f" >&2; exit 1; }
    if ! cmp -s "$puffer/$f" "$xp/reference/pufferlib/$f"; then
        echo "$f in $puffer differs from the vendored reference copy; check out the pinned revision" >&2
        exit 1
    fi
done

make -C "$xp" admiral
(cd "$xp" && ./build/test_admiral_ref)
mkdir -p "$out"

nvcc_flags=(-O2 --threads 0 "-arch=$arch" -std=c++17
    -Xcompiler=-Wno-narrowing --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128)
includes=(-I"$here/admiral_shim" -I"$puffer" -I"$puffer/src" -I"$xp/reference" -I"$xp/parity")

for build in strict:strict fma:fma nofmad:strict; do
    name="${build%%:*}" ref="${build#*:}"
    fmad=--fmad=true
    [ "$name" = nofmad ] && fmad=--fmad=false
    echo "building admiral_parity_cuda_$name"
    "$nvcc_bin" "${nvcc_flags[@]}" "$fmad" "${includes[@]}" -DREF_MODE="\"$ref\"" \
        "$here/admiral_parity_cuda.cu" "$xp/build/admiral_ref_$ref.o" -lm -o "$out/admiral_parity_cuda_$name"
done

{
    echo "nvcc: $("$nvcc_bin" --version | tail -n 2 | tr '\n' ' ')"
    echo "arch: $arch"
    echo "flags: ${nvcc_flags[*]}"
    echo "builds: strict (--fmad=true, strict reference), fma (--fmad=true, fma reference), nofmad (--fmad=false, strict reference)"
    echo "pufferlib: $(git -C "$puffer" rev-parse HEAD 2>/dev/null || echo unknown)"
} > "$out/build_info_cuda_admiral.txt"
echo "built into $out"
