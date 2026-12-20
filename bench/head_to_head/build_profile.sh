#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
python3 - <<'PY'
from common import BUILD, HERE, load
from overlay import replace
for mode in ("native","matched"):
    src=load(BUILD/mode/"ppo.mm")
    line=next(l for l in src.splitlines() if "const bool measure_split =" in l)
    src=replace(src,line,"            const bool measure_split = true;")
    marker="                t_ms = gpu_ms_span(prevTrainFirst, prevTrain);"
    src=replace(src,marker,marker+'''
                std::printf("device_split %u %.10g %.10g %.10g %d\\n",prev_it,r_ms,g_ms,t_ms,(int)prev_mega);''')
    point="    h2h::event('D',m.iteration);"
    src=replace(src,point,'#include "reward_sample.hpp"\n'+point)
    (BUILD/mode/"profile.mm").write_text(src)
trace=load(HERE/"native/trace_metal.mm")
trace=replace(trace,"mask,0,false,true);","mask,0,false,!timing);")
point="        auto carry=alloc(stride*L);"
trace=replace(trace,point,point+'''
        for (uint32_t e=0;e<B;e++) pcg32_seed(&((Pcg32*)rng.contents)[e],240003u,e+1u);''')
(BUILD/"speed.mm").write_text(trace)
PY
cd ../..
others=("$here/build/cpu_mingru.o")
for source in $(awk '/^SRCS /{for(i=3;i<=NF;i++) print $i}' Makefile); do
    case "$source" in src/main.mm|src/ppo.mm|src/cpu_mingru.mm) continue;; esac
    others+=("${source%.mm}.o")
done
flags=(-O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions -Isrc -I"$here/native")
link=(-framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore)
for mode in matched native; do
    dir="$here/build/$mode"
    clang++ "${flags[@]}" "$dir"/{main,profile}.mm "${others[@]}" "${link[@]}" -o "$dir/profile"
done
clang++ "${flags[@]}" -Ibench/cross-platform/eval "$here/build/speed.mm" "${others[@]}" \
    src/ppo.o "${link[@]}" -o "$here/build/trace_speed"
