#!/bin/bash
# On-device checks for independent training and MiniGrid. The Python dependencies belong to the research harness.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
: "${MINIGRID_ROOT:?Set MINIGRID_ROOT to the pinned Farama checkout}"
grid=$(cd "$MINIGRID_ROOT" && pwd -P)
if [[ $(git -C "$grid" rev-parse HEAD) != 08893dfd47d358fe3395bd4fd3009bb40694828f ]] ||
    [[ -n $(git -C "$grid" status --porcelain -- minigrid) ]]; then
    echo 'Wrong MiniGrid version or local changes' >&2
    exit 2
fi
py=${GRID_PYTHON:-python3}
here=bench/learners
if [[ $# -gt 1 ]]; then
    echo 'Usage: bash bench/learners/check.sh [NEW_OUTPUT_DIR]' >&2
    exit 2
elif [[ $# -eq 0 ]]; then
    out=$(mktemp -d)
else
    mkdir "$1"
    out=$(cd "$1" && pwd -P)
fi
printf 'Evidence in %s\n' "$out"
PYTHONPATH="$grid" "$py" -c 'import gymnasium, minigrid, numpy, pygame'
make -j4 metalpuffer
bash "$here/reference/build.sh"
export PYTHONPATH="$grid"
"$py" "$here/reference/differential.py" --jobs 5 --out "$out/parity.jsonl"
"$py" "$here/reference/edges.py" --out "$out/edges.jsonl"
"$py" "$here/tests/traces.py" "$out"
for spec in guardrails fixed updates isolation epochs projection temporal lookup sensor bias camera pixels history items population search dashboard statistics_checks; do
    echo "CHECK $spec"
    "$py" "$here/tests/$spec.py"
done
"$py" "$here/tests/evolution.py" > "$out/evolution.jsonl"
"$py" "$here/tests/trace_eval.py" > "$out/trace-eval.jsonl"
"$py" "$here/tests/public_policy.py" > "$out/public-policy.jsonl"
"$py" "$here/tests/replay_smoke.py" "$out/smoke.jsonl.gz"
"$py" "$here/tests/recipes.py"
echo "PASS independent CPU/Metal parity, optimizer and isolation checks"
