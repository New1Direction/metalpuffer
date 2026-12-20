#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
clang++ -O3 -std=c++20 -Wall -Wextra -fobjc-arc -fno-exceptions \
    bench/looped_m4/test_cpu.mm src/network.mm src/cpu_ppo.mm \
    -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders \
    -o "$out/check"
"$out/check" "$out" "$@"
make -C bench/cross-platform eval
for model in "$out"/depth*.mpw; do
    bench/cross-platform/build/eval_logits "mpw:$model"
done
