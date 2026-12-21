#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
test -f "$xp/build/eval_policy_mpw.o" || bash ../head_to_head/build_eval.sh
mkdir -p build
# Rename only the entry point of the four-lane runner to call it repeatedly.
sed 's/^int main(/static int score_groups(/' ../head_to_head/native/shard.c >build/shard_entry.c
obj=("$xp"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o)
cc -std=c11 -O2 -Wall -Wextra -Ibuild -I"$xp"/reference -I"$xp"/eval queue.c "${obj[@]}" -lm -o build/queue
