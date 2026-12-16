#!/usr/bin/env bash
# The Metal side of the benchmark on this Mac: builds MetalPuffer and the evaluator, then runs one phase.
# From the repository root:
#   bash bench/cross-platform/run_metal.sh tuning          Track B: 24 trials, each evaluated and pruned
#   bash bench/cross-platform/run_metal.sh confirmatory    Track A, Track C arms and the sustained block
#   bash bench/cross-platform/run_metal.sh sizes           exploratory: Track A at hidden sizes 32 to 256 (amendment 4)
#   bash bench/cross-platform/run_metal.sh PHASE --resume --session NAME   continue a session
# Other arguments go to runner/run_metal.py (--help lists them). It refuses to start unless the plan's conditions
# hold: Low Power Mode off, no other metalpuffer, no uncommitted changes.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
phase="${1:?usage: run_metal.sh tuning|confirmatory|sizes [run_metal.py options]}"
shift
make -C "$repo" -j8
make -C "$here" eval
exec python3 "$here/runner/run_metal.py" --phase "$phase" "$@"
