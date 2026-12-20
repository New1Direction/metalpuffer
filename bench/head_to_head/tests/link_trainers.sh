#!/bin/bash
# Offline check for the nine executables. Never run them against link stubs.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_HOME:?set CUDA_HOME to the CUDA 12.8 toolkit directory}"
: "${RAYLIB_INCLUDE:?set RAYLIB_INCLUDE to the upstream Raylib 5.5 include directory}"
export NVCC_ARCH=sm_120 CCACHE_DISABLE=1
test -f "$RAYLIB_INCLUDE/../lib/libraylib.a"
if [[ ! -d raylib-5.5_linux_amd64 ]]; then
    ln -s "$(cd "$RAYLIB_INCLUDE/.." && pwd)" raylib-5.5_linux_amd64
fi
test ! -e src/pufferl.cu
trap 'rm -f src/pufferl.cu' EXIT
nvcc --version
ccache --version | head -1
for kind in stock puffer trace update profile; do
    cp "src/$kind.cu" src/pufferl.cu
    for mode in matched native; do
        if [[ "$kind" == update && "$mode" == native ]]; then continue; fi
        binary="${kind}_${mode}"
        if [[ "$kind" == trace ]]; then binary+=_impl; fi
        flags=(--cu)
        if [[ "$mode" == matched ]]; then flags+=(--float); fi
        test ! -e "$binary"
        bash build.sh breakout "$binary" "${flags[@]}"
        test -s "$binary"
        sha256sum "$binary"
        echo "PASS link $kind $mode"
    done
done
echo 'PASS all CUDA trainer links'
