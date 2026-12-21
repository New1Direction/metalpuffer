#!/bin/bash
# Integration checks from a clean checkout on an idle Apple Silicon Mac.
# Excludes the timed experiment. Run fresh studies via run_m4.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
unset XP_SKIP_GPU_TESTS
xp=bench/cross-platform
here=bench/head_to_head
# The top-level unit tests import modules relative to the repository root.
# Legacy cross-platform files run in their own processes, as documented.
check_command() {
    printf '\nCHECK'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

check_command make
check_command make examples
check_command ./metalpuffer --test-grad
check_command ./metalpuffer --test-env
check_command ./metalpuffer --test-algo
check_command make -C "$xp" all eval build/breakout_eval_strict
check_command make -C "$xp" test
check_command bash "$here/tests/check_cuda_host.sh"

failed=0
run_spec() {
    if ! check_command "$@"; then
        printf 'FAILED SPEC %s\n' "$*" >&2
        failed=1
    fi
}
run_spec python3 -m unittest bench/test_*.py
for spec in "$xp"/tests/test_*.py; do
    # These seven files run in make test with their required binaries built.
    case "${spec##*/}" in
        test_cuda_emu.py|test_squared_parity.py|test_admiral_ref_run.py|test_admiral_port_cpu.py|\
        test_admiral_cuda_emu.py|test_run_admiral_parity.py|test_admiral_parity.py) continue ;;
    esac
    run_spec python3 "$spec"
done
run_spec bash bench/looped_m4/test_cpu.sh
for spec in bench/looped_m4/test_*.py bench/v2/tests/test_*.py bench/logs/h2h-b48/tools/test_*.py; do
    run_spec python3 "$spec"
done
run_spec python3 -m unittest discover -s "$here/tests"
run_spec python3 "$here/verify.py"
run_spec python3 "$here/independent_check.py"
for script in "$here"/*.sh "$here"/tests/*.sh "$here"/native/*.sh; do
    run_spec bash -n "$script"
done
exit "$failed"
