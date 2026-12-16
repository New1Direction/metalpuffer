#!/bin/bash
# Benchmark harness for the three reference configs (A, B, C).
#
# Usage:
#   bench/bench.sh [-n RUNS] [-c "A B C"] [-x "extra args"] [-e "VAR=val ..."] -o OUTDIR name=BUILD_DIR[;VAR=val][;ARGS=--flag+value] ...
#
# A build spec may add environment variables and extra arguments for that build only, separated by ';'
# (in ARGS, '+' stands for a space): s80=/path/build;MP_FLASH_SLICES=80   n16k=/path/build;ARGS=--num-envs+16384
# Later arguments override earlier ones, so ARGS can replace any flag of the config's command.
#
# Each BUILD_DIR holds a built `metalpuffer` plus its `shaders/` and `examples/`; a run uses it as the
# working directory, so the binary loads the shaders that were built with it. Runs are interleaved
# (repeat -> config -> build) so drift in clock or background load hits every build the same way.
# Every run goes through `caffeinate -i -s`. The script refuses to start with Low Power Mode on.
# Other processes' GPU time during each run is measured (bench/gpu_foreign.py); a run where it exceeds
# -f percent of wall time is thrown away and retried, up to -r attempts (the last attempt is kept).
# While our run saturates the GPU, a steady background client's share reads 2-3x its idle share, so -f is
# set to catch bursts (WindowServer at 30-40%), not steady background.
# Outputs per run: OUTDIR/<name>_<cfg>_<i>.out (stdout+stderr), .jsonl.gz (--log), .gpu
# ("<other GPU share % just before> <other GPU share % during> <top users> <attempts>").
# Before each attempt the script waits (-w seconds at most) for other processes' GPU share to drop to -q percent.
# A lock directory serializes runs across concurrent invocations of this script.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
MAXF=20
MAXTRY=4
QUIET=9
MAXWAIT=180
LOCK="${TMPDIR:-/tmp}/metalpuffer-bench.lock"
RUNS=3
CONFIGS="A B C"
EXTRA=""
ENVV=""
OUT=""
while getopts "n:c:x:e:o:f:r:q:w:" opt; do
    case "$opt" in
        q) QUIET="$OPTARG" ;;
        w) MAXWAIT="$OPTARG" ;;
        f) MAXF="$OPTARG" ;;
        r) MAXTRY="$OPTARG" ;;
        n) RUNS="$OPTARG" ;;
        c) CONFIGS="$OPTARG" ;;
        x) EXTRA="$OPTARG" ;;
        e) ENVV="$OPTARG" ;;
        o) OUT="$OPTARG" ;;
        *) echo "bad option" >&2; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
if [ -z "$OUT" ] || [ "$#" -lt 1 ]; then
    echo "usage: $0 [-n RUNS] [-c \"A B C\"] [-x \"extra args\"] [-e \"VAR=val\"] -o OUTDIR name=BUILD_DIR ..." >&2
    exit 2
fi

cmd_for() {
    case "$1" in
        A) echo "--env squared --arch mlp --layers 1 --hidden 64 --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 --total-steps 400000000 --no-tui" ;;
        B) echo "--env-metal examples/gpu_duel_arena.metal --self-play --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 300000000 --no-tui" ;;
        C) echo "--env breakout --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 32 --epochs 1 --minibatches 2 --total-steps 240000000 --no-tui" ;;
        *) echo "" ;;
    esac
}

# Wait until other processes' GPU share over a 2 s sample is at most QUIET percent (or MAXWAIT seconds
# pass), so another app's burst does not land in a run. Prints the last sampled share.
wait_gpu_quiet() {
    local waited=0 share
    while :; do
        python3 "$HERE/gpu_foreign.py" snap "$OUT/.quiet0"
        sleep 2
        python3 "$HERE/gpu_foreign.py" snap "$OUT/.quiet1"
        share=$(python3 "$HERE/gpu_foreign.py" diff "$OUT/.quiet0" "$OUT/.quiet1" | cut -d' ' -f1)
        if awk -v s="$share" -v m="$QUIET" 'BEGIN { exit !(s <= m) }' || [ "$waited" -ge "$MAXWAIT" ]; then
            echo "$share"
            return
        fi
        sleep 3
        waited=$((waited + 5))
    done
}

take_lock() {
    local owner
    while ! mkdir "$LOCK" 2>/dev/null; do
        owner=$(cat "$LOCK/pid" 2>/dev/null)
        # A lock whose owner died (killed mid-run) is stale: clear it.
        if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
            rm -f "$LOCK/pid"
            rmdir "$LOCK" 2>/dev/null
        fi
        sleep 1
    done
    echo "$$" > "$LOCK/pid"
}
drop_lock() {
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null
}
trap drop_lock INT TERM

if ! pmset -g | grep -q -E 'lowpowermode[[:space:]]+0'; then
    echo "Low Power Mode is on (or unknown): turn it off first (pmset -g must show lowpowermode 0)." >&2
    exit 3
fi

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
echo "#$(date '+%Y-%m-%d %H:%M:%S') runs=$RUNS configs=[$CONFIGS] extra=[$EXTRA] env=[$ENVV] builds=[$*]" >> "$OUT/README.txt"

for i in $(seq 1 "$RUNS"); do
    for cfg in $CONFIGS; do
        args=$(cmd_for "$cfg")
        if [ -z "$args" ]; then echo "unknown config $cfg" >&2; exit 2; fi
        for spec in "$@"; do
            name="${spec%%=*}"
            rest="${spec#*=}"
            dir="${rest%%;*}"
            spec_env=""
            spec_args=""
            if [ "$rest" != "$dir" ]; then
                IFS=';' read -r -a kvs <<< "${rest#*;}"
                for kv in "${kvs[@]}"; do
                    case "$kv" in
                        ARGS=*) spec_args="$spec_args ${kv#ARGS=}" ;;
                        ?*) spec_env="$spec_env $kv" ;;
                    esac
                done
                spec_args="${spec_args//+/ }"
            fi
            base="$OUT/${name}_${cfg}_${i}"
            attempt=1
            while :; do
                idle=$(wait_gpu_quiet)
                take_lock
                python3 "$HERE/gpu_foreign.py" snap "$base.snap0"
                # shellcheck disable=SC2086
                (cd "$dir" && /usr/bin/env $ENVV $spec_env caffeinate -i -s ./metalpuffer $args $EXTRA $spec_args --log "$base.jsonl") > "$base.out" 2>&1
                rc=$?
                python3 "$HERE/gpu_foreign.py" snap "$base.snap1"
                drop_lock
                foreign=$(python3 "$HERE/gpu_foreign.py" diff "$base.snap0" "$base.snap1")
                rm -f "$base.snap0" "$base.snap1"
                gzip -f "$base.jsonl" 2>/dev/null
                share=${foreign%% *}
                if awk -v s="$share" -v m="$MAXF" 'BEGIN { exit !(s > m) }' && [ "$attempt" -lt "$MAXTRY" ]; then
                    echo "$(date '+%H:%M:%S') ${name} ${cfg} run${i}: retry, other GPU users ${foreign}%"
                    attempt=$((attempt + 1))
                    sleep 5
                    continue
                fi
                break
            done
            echo "$idle $foreign $attempt" > "$base.gpu"
            sps=$(grep -o 'Total SPS=[0-9]*' "$base.out" | tail -1 | sed 's/.*=//')
            echo "$(date '+%H:%M:%S') ${name} ${cfg} run${i}: rc=$rc other_before=${idle}% other_gpu=${share}% tries=$attempt sps=${sps:-NA}"
        done
    done
done
