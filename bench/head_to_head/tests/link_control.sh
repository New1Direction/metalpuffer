#!/bin/bash
# A post-failure diagnostic. Device code and flags match the native audit.
# Only the host reference calls are redirected to the separate CPU control.
set -euo pipefail
: "${XP:?}" "${PUFFERLIB:?}" "${AUDIT_SRC:?}" "${MATH_SRC:?}"
cc -std=c11 -O2 -fno-builtin -c "$MATH_SRC" -o control_math.o
cc -std=c11 -O2 -mfma -ffp-contract=fast -fno-builtin-sinf -fno-builtin-cosf \
    -Dpuf_log=bref_upstream_puf_log -I"$XP/reference/shim" -I"$XP/reference/pufferlib/src" \
    -I"$XP/reference" -I"$XP/build" -c "$XP/reference/breakout_ref.c" -o control_ref.o
nvcc -O2 --threads 0 "-arch=${NVCC_ARCH:-native}" -std=c++17 -Xcompiler=-Wno-narrowing \
    --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
    -I"$XP/cuda" -I"$XP/cuda/shim" -I"$PUFFERLIB" -I"$PUFFERLIB/src" \
    -I"$XP/reference" -I"$XP/eval" -I"$XP/parity" \
    "$AUDIT_SRC" control_ref.o control_math.o \
    "$XP"/build/{eval_policy,eval_policy_mpw,eval_policy_puffer}.o \
    -Xlinker=--wrap=sinf -Xlinker=--wrap=cosf -lm -o control_cuda
