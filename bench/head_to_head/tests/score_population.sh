#!/bin/bash
# Linux x86-64. Exercise the evaluator workers on the entire final lane set.
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == x86_64 && $(uname -s) == Linux ]]
test -f shard.c
mkdir -p bench/cross-platform/reference/pufferlib
cp -R reference/pufferlib/config bench/cross-platform/reference/pufferlib/
flags=(-std=c11 -O2 -I. -Ieval -Ireference -Iparity)
ref=(-ffp-contract=fast -mfma -Dpuf_log=bref_upstream_puf_log -Ireference/shim -Ireference/pufferlib/src)
cc "${flags[@]}" "${ref[@]}" -c reference/breakout_ref.c -o baseline.o
cc "${flags[@]}" -fno-builtin -c math_control.c -o trig.o
cc "${flags[@]}" "${ref[@]}" -fno-builtin-sinf -fno-builtin-cosf -c reference/breakout_ref.c -o unwrapped.o
objcopy --redefine-sym sinf=__wrap_sinf --redefine-sym cosf=__wrap_cosf unwrapped.o diagnostic.o
for src in eval_policy eval_policy_mpw eval_policy_puffer; do
    cc "${flags[@]}" -c "eval/$src.c" -o "$src.o"
done
obj=(eval_policy.o eval_policy_mpw.o eval_policy_puffer.o)
cc "${flags[@]}" shard.c baseline.o "${obj[@]}" -lm -o local_worker
cc "${flags[@]}" shard.c diagnostic.o trig.o "${obj[@]}" -lm -o control_worker
echo BEGIN-POPULATION
sha256sum rounding.bin shard.c
for arm in A B H; do
    kind=mpw
    layers=2
    if [[ "$arm" == A ]]; then
        kind=puffer
        layers=4
    fi
    sha256sum "$arm.weights"
    for mode in local control; do
        folder="games-$arm-$mode"
        mkdir "$folder"
        echo "ARM $arm $mode 7241031 1024"
        pids=()
        for worker in 0 1 2 3; do
            "./${mode}_worker" "$worker" 4 1024 "$folder" "$kind:$arm.weights" 7241031 32 "$layers" > "$folder/$worker.out" &
            pids+=("$!")
        done
        rc=0
        for pid in "${pids[@]}"; do
            wait "$pid" || rc=1
        done
        [[ "$rc" == 0 ]]
        for ((lane=0;lane<1024;lane+=4)); do
            echo "GROUP $lane"
            cat "$folder/$lane.csv"
        done
    done
done
echo END-POPULATION
