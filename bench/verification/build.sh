#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
src=../cpu_breakout/scorer
out=${1:-build}
extra=
case "${2:-}" in
    "") ;;
    --check-bits) extra=-DCHECK_BITS ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
out=$(cd "$out" && pwd)
make -C "$xp" eval
flags=(-std=c11 -O2 -Wall -Wextra -DMS_LANES=4 -I"$xp/reference" -I"$xp/eval" -I../../runtime)

# Test the exact two objects we link. Recompiling the physics inside the
# fast worker can fuse the left-wall update differently from the judge.
cc "${flags[@]}" $extra -c "$src/frozen.c" -o "$out/frozen.o"
physics=("$out/frozen.o" "$xp/build/breakout_ref_fma.o")
cc "${flags[@]}" "$src/regression.c" "${physics[@]}" -lm -o "$out/regression"
(cd ../.. && "$out/regression")
cc "${flags[@]}" $extra worker.c "${physics[@]}" \
    "$xp"/build/{eval_policy,eval_policy_mpw,eval_policy_puffer}.o -lm -o "$out/verify"
