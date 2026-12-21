#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
out=${1:-build}
mkdir -p "$out"
make -C "$xp" ref-objs eval
cc -std=c11 -O2 -Wall -Wno-unused-function -Wno-unknown-pragmas \
  -Dpuf_log=bref_upstream_puf_log -I"$xp/reference/shim" -I"$xp/reference/pufferlib/src" \
  -I"$xp/reference" -I"$xp/build" -ffp-contract=fast -c direct.c -o "$out/direct.o"
sed 's/^int main(/static int score_groups(/' ../head_to_head/native/shard.c > "$out/shard_entry.c"
cc -std=c11 -O2 -Wall -Wextra -I"$out" -I"$xp/reference" -I"$xp/eval" ../learning/queue.c \
    "$out/direct.o" "$xp"/build/{eval_policy,eval_policy_mpw,eval_policy_puffer}.o -lm -o "$out/queue"
