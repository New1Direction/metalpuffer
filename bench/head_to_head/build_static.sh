#!/bin/bash
# The disposable cyclic-assignment control. Run after build_m4.sh.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
python3 static_chunks.py
cd ../..
flags=(-O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions -Isrc -I"$here/native")
link=(-framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore)
dir="$here/build/static"
clang++ "${flags[@]}" -c "$dir/cpu_mingru.mm" -o "$dir/cpu_mingru.o"
others=("$dir/cpu_mingru.o")
for source in $(awk '/^SRCS /{for(i=3;i<=NF;i++) print $i}' Makefile); do
    case "$source" in src/main.mm|src/ppo.mm|src/cpu_mingru.mm) continue;; esac
    others+=("${source%.mm}.o")
done
clang++ "${flags[@]}" "$here/build/native"/{main,ppo}.mm "${others[@]}" "${link[@]}" -o "$dir/trainer"
