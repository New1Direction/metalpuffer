#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
python3 - <<'PY'
from common import BUILD, load
from overlay import replace
src = load(BUILD/"matched/ppo.mm")
for marker, include in (("[curRoll commit];","inject_metal.hpp"),
                         ("cur_after_v = commit_cmd(curTrain);\n                    curFirst = curRoll;","dump_metal.hpp")):
    src = replace(src,marker,marker+'\n#include "'+include+'"')
(BUILD/"update.mm").write_text(src)
PY
cd ../..
others=("$here/build/cpu_mingru.o")
for source in $(awk '/^SRCS /{for(i=3;i<=NF;i++) print $i}' Makefile); do
    case "$source" in src/main.mm|src/ppo.mm|src/cpu_mingru.mm) continue;; esac
    others+=("${source%.mm}.o")
done
clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions -Isrc -I"$here/native" \
    "$here"/build/{matched/main,update}.mm "${others[@]}" -framework Metal \
    -framework MetalPerformanceShaders -framework Foundation -framework Accelerate \
    -framework Cocoa -framework QuartzCore -o "$here/build/update_metal"
