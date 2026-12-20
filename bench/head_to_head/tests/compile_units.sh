#!/bin/bash
# Static build only. No GPU, linkage, clocks, runs or qualification.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_HOME:?set CUDA_HOME to the CUDA 12.8 toolkit directory}"
: "${RAYLIB_INCLUDE:?set RAYLIB_INCLUDE to the upstream Raylib 5.5 include directory}"
nvcc --version
g++ --version | head -1
shared=(-O2 --threads 2 -arch=sm_120 -std=c++17 -Xcompiler=-Wno-narrowing
        --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128
        -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl")
echo 'COMPILE replay'
nvcc "${shared[@]}" -Icuda -Icuda/shim -I. -Isrc -Ireference -Iparity -Ieval -c cuda.cu -o replay.o
echo 'PASS replay'
for kind in stock puffer trace update profile; do
    for mode in matched native; do
        if [[ "$kind" == update && "$mode" == native ]]; then continue; fi
        flags=()
        if [[ "$mode" == matched ]]; then flags=(-DPRECISION_FLOAT); fi
        echo "COMPILE $kind $mode"
        nvcc "${shared[@]}" -I. -Isrc -Iocean/breakout -Ivendor -I"$RAYLIB_INCLUDE" \
          '-DENV_HEADER="ocean/breakout/breakout.cu"' -DENV_NAME=breakout \
          '-DPUFFER_ENV_NAME="breakout"' -DPUFFERLIB_BUILD_MAIN -Xcompiler=-DPLATFORM_DESKTOP \
          -Xcompiler=-fopenmp -Xcompiler=-Wno-unreachable-code "${flags[@]}" \
          -c "src/$kind.cu" -o "$kind-$mode.o"
        echo "PASS $kind $mode"
    done
done
echo 'PASS all CUDA translation units'
