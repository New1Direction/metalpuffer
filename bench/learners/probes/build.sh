#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
clang++ -std=c++20 -O3 -Wall -Wextra -fobjc-arc -ffp-contract=off -fno-fast-math \
    bench/learners/probes/bench.mm -framework Foundation -framework Metal \
    -o bench/learners/probes/probe
