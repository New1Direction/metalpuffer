#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
root=$(cd ../.. && pwd)
python3 prepare.py
cd "$root"
# Recompile all common objects from the pinned tree. Three translation units carry timing hooks.
make -B -j4 metalpuffer
flags=(-O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions -Isrc -I"$here/native")
link=(-framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore)
clang++ "${flags[@]}" -c "$here/build/cpu_mingru.mm" -o "$here/build/cpu_mingru.o"
others=("$here/build/cpu_mingru.o")
for source in $(awk '/^SRCS /{for(i=3;i<=NF;i++) print $i}' Makefile); do
    case "$source" in src/main.mm|src/ppo.mm|src/cpu_mingru.mm) continue;; esac
    others+=("${source%.mm}.o")
done
for mode in matched native; do
    dir="$here/build/$mode"
    clang++ "${flags[@]}" "$dir"/{main,ppo}.mm "${others[@]}" "${link[@]}" -o "$dir/trainer"
done
clang++ "${flags[@]}" -Ibench/cross-platform/eval "$here/native/trace_metal.mm" "${others[@]}" \
    src/ppo.o "${link[@]}" -o "$here/build/trace_metal"
clang++ -O2 -std=c++20 -fobjc-arc "$here/native/power.mm" -framework Foundation -framework IOKit -o "$here/build/power"
