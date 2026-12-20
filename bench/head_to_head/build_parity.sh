#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xp=../cross-platform
obj=("$xp"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o)
inc=(-I"$xp"/reference -I"$xp"/eval -I"$xp"/parity)
make -C "$xp" ref-objs eval
case "${1:-metal}" in
metal)
    make -C "$xp" build/breakout_parity_fma
    clang++ -O2 -std=c++17 "${inc[@]}" native/tape.cpp "${obj[0]}" -o build/tape
    clang++ -O2 -std=c++20 -fobjc-arc -I../../src "${inc[@]}" native/metal.mm "${obj[@]}" \
        -framework Metal -framework Foundation -o build/audit_metal
    ;;
cuda)
    : "${PUFFERLIB:?set PUFFERLIB to the clean pinned checkout}"
    NVCC_ARCH="${NVCC_ARCH:-native}" bash "$xp/cuda/build_parity.sh" "$PUFFERLIB"
    nvcc -O2 --threads 0 "-arch=${NVCC_ARCH:-native}" -std=c++17 -Xcompiler=-Wno-narrowing \
        --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
        -I"$xp/cuda" -I"$xp/cuda/shim" -I"$PUFFERLIB" -I"$PUFFERLIB/src" "${inc[@]}" \
        native/cuda.cu "${obj[@]}" -lm -o build/audit_cuda
    ;;
*) exit 2 ;;
esac
