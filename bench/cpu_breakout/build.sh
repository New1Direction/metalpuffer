#!/bin/bash
# Build the CPU-only Breakout trainer and its scorer into bench/cpu_breakout/build, from an empty folder.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
root=$(cd ../.. && pwd)
bash ../head_to_head/build_eval.sh
rm -rf build
mkdir build
make -C trainer OUT="$here/build" trainer
# Four games side by side at -O2, as in the final test. It also builds a slow version that checks every decision.
bash scorer/build.sh "$here/scorer" "$root" "$here/build/scorer" 4 2
