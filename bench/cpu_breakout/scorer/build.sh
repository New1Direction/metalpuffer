#!/bin/bash
# Usage: bash build.sh SOURCE_DIR FROZEN_ROOT EMPTY_OUTPUT [4|8|12|16] [2|3]
set -euo pipefail
src=$1
ref=$2
out=$3
lanes=$4
opt=$5
case "$lanes" in 4|8|12|16) ;; *) exit 2;; esac
case "$opt" in 2|3) ;; *) exit 2;; esac
xp="$ref/bench/cross-platform"
mkdir "$out"
cd "$ref"
flags=(-DMS_LANES="$lanes" -std=c11 "-O$opt" -Wall -Wextra
       -I"$xp/reference" -I"$xp/eval" -I"$ref/runtime")
case "${6:-standard}" in
    standard) modes=(release check);;
    loads) modes=(loads);;
    *) exit 2;;
esac
for mode in "${modes[@]}"; do
    extra=-DMS_RELEASE=1
    if [[ "$mode" = check ]]; then extra=-DCHECK_BITS; fi
    if [[ "$mode" = loads ]]; then extra=-DMS_LOAD_TRACE; fi
    # Use the exact object from the frozen evaluator for all physics.
    # Test the same wrapper object that will go into this scorer.
    cc "${flags[@]}" "$extra" -c "$src/frozen.c" -o "$out/wrapper.o"
    cc "${flags[@]}" "$src/regression.c" "$out/wrapper.o" \
        "$xp/build/breakout_ref_fma.o" -lm -o "$out/regression"
    "$out/regression"
    cc "${flags[@]}" "$extra" "$src/worker.c" "$out/wrapper.o" \
        "$xp"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o \
        -lm -o "$out/$mode"
    rm "$out/wrapper.o" "$out/regression"
done
