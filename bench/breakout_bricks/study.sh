#!/bin/bash
# Runs PLAN.md from a clean clone: builds the three copies, checks the game is unchanged, trains and scores 30 seeds
# per build, and writes the tables and SUMMARY.md. About 13 minutes on an M4. Seeds 300001-300030 are used up. Usage:
#   bench/breakout_bricks/study.sh [OUTDIR] [FIRST_SEED] [SEEDS]
set -euo pipefail

BASE=c3e2f8f
NEW=bf27710
MIN_IDLE=90
MAX_WAIT=600
EVAL_SEED=900001
EVAL_GAMES=4096

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$HERE/runs/$(date +%Y%m%d-%H%M%S)}"
FIRST="${2:-300031}"
SEEDS="${3:-30}"
CONFIG_C=(--env breakout --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 32 --epochs 1 --minibatches 2 --no-tui)

if [ -e "$OUT/machine.tsv" ]; then echo "$OUT already holds a study: pick a new folder" >&2; exit 2; fi
mkdir -p "$OUT/logs" "$OUT/weights"
OUT="$(cd "$OUT" && pwd)"
case "$OUT" in *[+\;\ ]*) echo "OUTDIR may not contain '+', ';' or spaces" >&2; exit 2 ;; esac

build() {  # build NAME COMMIT
    mkdir -p "$OUT/$1"
    git -C "$REPO" archive "$2" Makefile src shaders envs examples | tar -x -C "$OUT/$1"
    make -C "$OUT/$1" -j6 metalpuffer > "$OUT/$1.build.log" 2>&1
}

cpu_idle() { top -l 2 -n 0 -s 1 | awk '/CPU usage/ { idle = $7 } END { sub("%", "", idle); print idle }'; }

record_machine() {  # record_machine SEED: waits for a quiet CPU, then writes one row
    local waited=0 idle
    idle=$(cpu_idle)
    while awk -v i="$idle" -v m="$MIN_IDLE" 'BEGIN { exit !(i < m) }' && [ "$waited" -lt "$MAX_WAIT" ]; do
        sleep 5
        waited=$((waited + 6))
        idle=$(cpu_idle)
    done
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$(date '+%H:%M:%S')" "$idle" "$waited" \
        "$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9.]*\)M.*/\1/')" \
        "$(vm_stat | awk '/Swapins/ { gsub("[.]", "", $2); i = $2 } /Swapouts/ { gsub("[.]", "", $2); o = $2 } END { print i + o }')" \
        "$(memory_pressure -Q | awk '/free percentage/ { sub("%", "", $NF); print $NF }')" >> "$OUT/machine.tsv"
}

echo "$(date '+%Y-%m-%d'), $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) CPU cores, $(($(sysctl -n hw.memsize) >> 30)) GB," \
    "macOS $(sw_vers -productVersion). base and control: $BASE. new: $NEW." > "$OUT/about.txt"
echo "building"
build base "$BASE"
build new "$NEW"
cp -R "$OUT/base" "$OUT/control"

echo "checking that the game is unchanged"
(cd "$OUT/new" && ./metalpuffer --test-env && ./metalpuffer --test-bricks) > "$OUT/checks.txt" 2>&1
for b in base new; do
    (cd "$OUT/$b" && MP_CPU_SHARE=0 ./metalpuffer "${CONFIG_C[@]}" --total-steps 240000000 --seed "$FIRST" \
        --save "$OUT/weights/fixed_$b.bin") > "$OUT/fixed_$b.txt" 2>&1
done
cmp "$OUT/weights/fixed_base.bin" "$OUT/weights/fixed_new.bin"
echo "saved weights identical after 240M steps with MP_CPU_SHARE=0" | tee -a "$OUT/checks.txt"

printf 'seed\ttime\tcpu_idle\twaited_s\tswap_mb\tswap_pages\tmem_free\n' > "$OUT/machine.tsv"
for ((k = 0; k < SEEDS; ++k)); do
    seed=$((FIRST + k))
    record_machine "$seed"
    order=(base new control)
    specs=()
    for ((j = 0; j < 3; ++j)); do
        b=${order[$(((j + k) % 3))]}
        specs+=("${b}_s$seed=$OUT/$b;ARGS=--seed+$seed+--save+$OUT/weights/${b}_s$seed.bin")
    done
    "$REPO/bench/bench.sh" -n 1 -c C -o "$OUT/logs" "${specs[@]}"
done
record_machine end

echo "launch to exit"
TIMEFORMAT=%R
for i in 1 2 3 4 5; do
    for b in base new control; do
        s=$( { time (cd "$OUT/$b" && caffeinate -i ./metalpuffer "${CONFIG_C[@]}" --total-steps 240000000 --seed "$i" > /dev/null 2>&1); } 2>&1 )
        printf '%s\t%s\n' "$b" "$s" >> "$OUT/launch.tsv"
    done
done

echo "scoring on the CPU with the base build"
for w in "$OUT"/weights/*_s*.bin; do
    name="$(basename "$w" .bin)"
    line=$(cd "$OUT/base" && ./metalpuffer --env breakout --eval --load "$w" --episodes "$EVAL_GAMES" --seed "$EVAL_SEED" \
        --stochastic --backend cpu --no-tui 2>/dev/null | grep -o 'return = [-0-9.]*' || true)
    printf '%s\t%s\n' "$name" "${line#return = }" >> "$OUT/scores.tsv"
done

python3 "$HERE/analyze.py" "$OUT"
