#!/bin/bash
# Usage: bash build.sh SOURCE_DIR FROZEN_ROOT EMPTY_OUTPUT [4|8|12|16] [2|3]
# Use only the independently built upstream objects and headers.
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
for mode in release check; do
    extra=-DMS_RELEASE=1
    if [[ "$mode" = check ]]; then extra=-DCHECK_BITS; fi
    cc -DMS_LANES="$lanes" "$extra" -std=c11 "-O$opt" -Wall -Wno-unused-function \
        -Wno-unknown-pragmas -Dpuf_log=bref_upstream_puf_log -I"$xp/reference/shim" \
        -I"$xp/reference/pufferlib/src" -I"$xp/reference" -I"$xp/build" \
        -ffp-contract=fast -c "$src/direct.c" -o "$out/$mode.o"
    cc -DMS_LANES="$lanes" "$extra" -std=c11 "-O$opt" -Wall -Wextra \
        -I"$xp/reference" -I"$xp/eval" -I"$ref/runtime" "$src/worker.c" \
        "$out/$mode.o" "$xp"/build/{eval_policy,eval_policy_mpw,eval_policy_puffer}.o \
        -lm -o "$out/$mode"
done
