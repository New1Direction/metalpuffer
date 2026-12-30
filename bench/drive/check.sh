#!/bin/bash
# Everything behind `make drive-test`. Portable checks first, then the GPU, then the
# external oracle, which is compiled on its own and only ever sees the CSV files.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/drive/check
refuses() {  # mode, what was done to the file
    if bench/drive/oracle --check "$1" "$out/bad.csv" > /dev/null 2>&1; then
        echo "FAIL  oracle $1 accepted $2"
        exit 1
    fi
}
mkdir -p "$out"
cc=${CC:-cc}

"$cc" -std=c11 -O2 -Wall -Wextra -c src/drive/reference.c -o "$out/reference.o"
"$cc" -std=c11 -O2 -Wall -Wextra bench/drive/reference_test.c "$out/reference.o" -lm -o bench/drive/reference_test
bench/drive/reference_test
for test in curriculum proposals decision; do
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra "bench/drive/${test}_test.cpp" "$out/reference.o" -lm -o "$out/${test}_test"
done
"$out/curriculum_test"
"$out/proposals_test" "$out/synthetic.mpw"
mkdir -p "$out/portable"
"$out/decision_test" "$out/synthetic.mpw" "$out/portable"
python3 bench/drive/check_plan.py "$out/portable"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    echo "SKIP  GPU checks need Apple silicon"
    exit 0
fi

"${MAKE:-make}" metalpuffer
# The parts do not depend on each other, so they run side by side and report in order.
parts="physics parity fan-out trainer mutants"
workers=()
for part in $parts; do
    mkdir -p "$out/$part"
    ./metalpuffer drive check --only "$part" --out "$out/$part" > "$out/$part.log" 2>&1 &
    workers+=("$!")
done
failed=0
# Exit files from an earlier run can survive a worker crash. Wait for these workers instead.
for worker in "${workers[@]}"; do
    wait "$worker" || failed=1
done
for part in $parts; do
    cat "$out/$part.log"
done
if [ $failed != 0 ]; then echo "FAIL  a GPU check failed"; exit 1; fi
for bad in "--out $out/physics/fixture-plan.txt/x" "--root" "--root $out/fan-out/root.bin --seed 5"; do
    # shellcheck disable=SC2086
    if ./metalpuffer drive inspect $bad > /dev/null 2>&1; then
        echo "FAIL  inspect $bad reported success"
        exit 1
    fi
done
echo "PASS  inspect fails when it cannot save, or is given a root it cannot use"
for bad in "inspect --out" "inspect --out --seed 5" "bench --out" "bench --scene open" "check --only" \
    "train --iterations 0" "train --policy bad" "plan --back nan" "plan --proposals 25" \
    "plan --policy bad --seed 2147483648" "plan --seed 1"; do
    rc=0
    # shellcheck disable=SC2086
    ./metalpuffer drive $bad > /dev/null 2>&1 || rc=$?
    if [ "$rc" != 2 ]; then
        echo "FAIL  expected a usage error for drive $bad"
        exit 1
    fi
done
echo "PASS  missing option values and unknown benchmark options are refused"

# Compare the exact same proposals on CPU and Metal, then exercise native PPO.
./metalpuffer drive plan --policy "$out/synthetic.mpw" --out "$out/metal"
python3 bench/drive/check_plan.py "$out/metal" "$out/portable" --replay
./metalpuffer drive train --iterations 2 --out "$out/ppo"
./metalpuffer drive plan --policy "$out/ppo/policy.mpw" --out "$out/learned"
python3 bench/drive/check_plan.py "$out/learned" --replay
python3 - "$out/ppo/train.jsonl" <<'PYTEST'
import json, math, sys
with open(sys.argv[1]) as f:
    logs = [json.loads(line) for line in f]
if not logs or not any(0 < r["replay_rate"] <= .25 for r in logs):
    sys.exit("FAIL  no hard case replay in PPO training")
if not all(math.isfinite(v) for r in logs for v in r.values()):
    sys.exit("FAIL  non-finite PPO metrics")
print("PASS  native PPO with hard case replay")
PYTEST

"$cc" -std=c11 -O2 -Wall -Wextra -pedantic bench/drive/drive_futures_oracle.c -o bench/drive/oracle
for mode in inspect plan; do
    bench/drive/oracle --check "$mode" "$out/physics/fixture-$mode.csv" | tail -1 | sed "s/^PASS:/PASS  oracle $mode:/"
    # The oracle's own summary, including its winner, against the winner the GPU picked.
    bench/drive/oracle | grep "^$mode " | diff - "$out/physics/fixture-$mode.txt"
    echo "PASS  oracle $mode: totals and winner are the same line"
    # The oracle must refuse a missing, repeated or altered row.
    awk 'NR != 5000' "$out/physics/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "a missing row"
    awk '{ print } NR == 5000' "$out/physics/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "a repeated row"
    awk -F, -v OFS=, 'NR == 5000 { $10 += 1 } { print }' "$out/physics/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "an altered row"
    echo "PASS  oracle $mode: refuses a missing, repeated or altered row"
done
rm -f "$out/bad.csv"
echo "All Drive checks passed."
