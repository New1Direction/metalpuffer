#!/bin/bash
# Build the learning twin into bench/metalswarm/build. Works on Linux and macOS.
set -euo pipefail
cd "$(dirname "$0")/../../.."
xp=bench/cross-platform out=bench/metalswarm/build
mkdir -p "$out"
make -s -C "$xp" build/breakout_ref_fma.o
native="-march=native -mprefer-vector-width=512"
fma=-mfma
[ "$(uname -m)" = arm64 ] && native=-mcpu=native fma=
# The same flags as breakout_ref_fma.o in bench/cross-platform/Makefile.
"${CC:-cc}" -std=c11 -O2 -Wall -Wno-unused-function -Wno-unknown-pragmas -Dpuf_log=bref_upstream_puf_log \
    -I"$xp/reference/shim" -I"$xp/reference/pufferlib/src" -I"$xp/reference" -I"$xp/build" \
    -ffp-contract=fast $fma -c bench/metalswarm/twin/fast_env.c -o "$out/fast_env.o"
# -fno-finite-math-only keeps the NaN checks real under -ffast-math.
"${CXX:-c++}" -std=c++20 -O3 $native -ffast-math -fno-finite-math-only -Wall -Wextra \
    -I"$xp/reference" -I"$xp/eval" bench/metalswarm/twin/twin.cpp "$out/fast_env.o" -lm -o "$out/twin"
