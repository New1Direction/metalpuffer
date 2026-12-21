#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
opts=(-std=c++20 -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off)
for unit in replay pixels; do
    src=bench/learners/reference/$unit
    if [[ "$(uname -s)" = Darwin ]]; then
        clang++ "${opts[@]}" -fobjc-arc -framework Foundation -framework Metal -dynamiclib \
            "$src.mm" -o "$src.dylib"
    else
        c++ "${opts[@]}" -x c++ -shared -fPIC "$src.mm" -o "$src.dylib"
    fi
done
