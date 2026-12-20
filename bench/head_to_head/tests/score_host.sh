#!/bin/bash
# Separate portability probe. No training, GPU or performance measurement.
set -euo pipefail
cd "$(dirname "$0")"
flags=(-std=c11 -O2 -I. -Ieval -Ireference -Iparity)
ref=(-ffp-contract=fast -Dpuf_log=bref_upstream_puf_log -Ireference/shim -Ireference/pufferlib/src)
variants=(local)
checksum=(shasum -a 256)
if [[ $(uname -m) == x86_64 ]]; then
    ref+=(-mfma)
    variants+=(control)
    checksum=(sha256sum)
fi
cc "${flags[@]}" "${ref[@]}" -c reference/breakout_ref.c -o score_ref.o
for src in eval_policy eval_policy_mpw eval_policy_puffer; do
    cc "${flags[@]}" -c "eval/$src.c" -o "$src.o"
done
obj=(eval_policy.o eval_policy_mpw.o eval_policy_puffer.o)
cc "${flags[@]}" eval/breakout_eval.c score_ref.o "${obj[@]}" -lm -o score_local
cc "${flags[@]}" eval/eval_logits.c "${obj[@]}" -lm -o score_batch
cc "${flags[@]}" trace_cpu.c score_ref.o -lm -o score_trace
c++ -std=c++17 -O2 score_compare.cpp -o score_compare
if [[ ${#variants[@]} == 2 ]]; then
    cc "${flags[@]}" -fno-builtin -c math_control.c -o host_math.o
    cc "${flags[@]}" "${ref[@]}" -fno-builtin-sinf -fno-builtin-cosf -c reference/breakout_ref.c -o host_math_ref.o
    # Rename only the two unresolved references in the environment object.
    "${OBJCOPY:-objcopy}" --redefine-sym sinf=__wrap_sinf --redefine-sym cosf=__wrap_cosf host_math_ref.o scoped_ref.o
    cc "${flags[@]}" eval/breakout_eval.c scoped_ref.o host_math.o "${obj[@]}" -lm -o score_control
fi
echo BEGIN-SCORES
while read -r name kind layers seed; do
    echo "POLICY $name $kind $layers $seed"
    "${checksum[@]}" "$name.weights" "$name.mac" sample.dat
    ./score_batch "$kind:$name.weights" 128 --puffer-layers "$layers"
    ./score_trace sample.dat "$name.test" "$layers" "$kind" "$name.weights"
    "${checksum[@]}" "$name.test"
    ./score_compare "$name.mac" "$name.test" "$layers"
    for variant in "${variants[@]}"; do
        echo "RUN $variant"
        "./score_$variant" --policy "$kind:$name.weights" --envs 32 --episodes-per-env 1 \
          --seed "$seed" --max-steps 36000 --puffer-hidden 32 --puffer-layers "$layers" \
          --ini-dir reference/pufferlib/config --episodes-csv "$name.$variant.csv"
        cat "$name.$variant.csv"
    done
done < policies.txt
echo END-SCORES
