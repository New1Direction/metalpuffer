#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
out=${1:-build}
extra=
case "${2:-}" in
    "") ;;
    --check-bits) extra=-DCHECK_BITS ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
make -C "$xp" ref-objs eval
cc $extra -std=c11 -O2 -Wall -Wno-unused-function -Wno-unknown-pragmas \
  -Dpuf_log=bref_upstream_puf_log -I"$xp/reference/shim" -I"$xp/reference/pufferlib/src" \
  -I"$xp/reference" -I"$xp/build" -ffp-contract=fast -c direct.c -o "$out/direct.o"
cc $extra -std=c11 -O2 -Wall -Wextra -I"$xp/reference" -I"$xp/eval" -I../../runtime worker.c \
    "$out/direct.o" "$xp"/build/{eval_policy,eval_policy_mpw,eval_policy_puffer}.o -lm -o "$out/verify"
