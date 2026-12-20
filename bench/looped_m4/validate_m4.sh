#!/bin/bash
# Run from a Metal-enabled M4 session. Leave all raw output and checkpoints in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
benchdir=bench/looped_m4
trial=final
case "${1:-}" in
    --holdout) trial=holdout ;;
    --final|"") ;;
    *) echo "Usage: bash $0 [--final|--holdout]" >&2; exit 2 ;;
esac
test -f "$benchdir/specs/$trial.json"
mkdir -p "$benchdir/runs"
out=$(mktemp -d "$benchdir/runs/$trial-replay.XXXXXX")
printf 'Saving checks, raw training logs and results under %s\n' "$out"
for var in $(compgen -e); do
    if [[ $var == MP_* ]]; then unset "$var"; fi
done
make -j4 metalpuffer
./metalpuffer --compile-shaders
make -C bench/cross-platform build/breakout_parity_fma eval
for test in grad algo env; do
    ./metalpuffer "--test-$test" 2>&1 | tee "$out/$test.log"
done
bash bench/v2/identity.sh | tee "$out/identity.log"
python3 -m unittest bench.test_cpu_share bench.test_instrumentation bench.test_selfplay_pipeline
for check in eval native_eval_metal save_every mps_gemm check_evaluator learning_check learning_compare breakout_battery; do
    python3 "bench/cross-platform/tests/test_$check.py" 2>&1 | tee "$out/$check.log"
done
make -C bench/cross-platform test-admiral-metal squared
python3 bench/cross-platform/tests/test_squared_parity.py
python3 "$benchdir/test_slots.py" | tee "$out/lagged_mlp.log"
python3 "$benchdir/run_bench.py" profile --output "$out/profiles" | tee "$out/profiles.log"
if [[ "$trial" == final ]]; then
    python3 "$benchdir/run_bench.py" profile --selected --output "$out/selected" | tee "$out/selected.log"
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
PYTHONPATH="$benchdir" python3 - "$tmp" <<'PY'
import sys
from pathlib import Path
from run_bench import build_snapshot
from verify_t700 import MAIN
build_snapshot(Path(sys.argv[1]), MAIN)
PY
baseline=$(find "$tmp" -type f -name metalpuffer -print)
(cd "$(dirname "$baseline")" && ./metalpuffer --compile-shaders)
# One attempt per cell preserves even the runs affected by background load.
bash bench/bench.sh -r 1 -n 3 -c "A B C" -o "$out/abc" "main=$(dirname "$baseline")" "branch=$PWD" \
    | tee "$out/abc.log"
for cfg in A B C; do
    for build in main branch; do
        for n in 1 2 3; do
            grep -q "Finished .*NaNs=NO" "$out/abc/${build}_${cfg}_${n}.out"
        done
    done
done
python3 bench/summarize.py "$out/abc" --base main --md | tee "$out/abc.md"
python3 "$benchdir/run_bench.py" run --spec "$benchdir/specs/$trial.json" --output "$out" | tee "$out/$trial.log"
python3 "$benchdir/verify_t700.py" "--$trial" --logs --root "$out" | tee "$out/verdict.log"
