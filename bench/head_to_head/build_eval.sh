#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
mkdir -p build
make -C "$xp" eval
obj=("$xp"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o)
cc -std=c11 -O2 -Wall -Wextra -I"$xp"/reference -I"$xp"/eval native/shard.c "${obj[@]}" -lm -o build/shard
cc -std=c11 -O2 -I"$xp"/reference -I"$xp"/eval -I"$xp"/parity -I../../runtime native/trace_cpu.c \
    "$xp/build/breakout_ref_fma.o" -lm -o build/trace_cpu
c++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra native/update_cpu.cpp -o build/update_cpu
