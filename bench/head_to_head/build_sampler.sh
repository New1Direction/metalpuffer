#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
python3 - <<'PY'
from common import BUILD, HERE, load
from overlay import replace
source=load(HERE/"native/trace_metal.mm")
source=replace(source,"mask,0,false,true);","mask,0,false,false);")
point="        auto carry=alloc(stride*L);"
source=replace(source,point,point+'''
        check(!timing && B==64,"sampler mode");
        Pcg32 reference[64]={};
        for (uint32_t e=0;e<B;e++) pcg32_seed(&reference[e],610003u,e+1u);
        std::memcpy(rng.contents,reference,sizeof reference);''')
start=source.index("            float* logits=")
end=source.index("        }\n        if (!timing)",start)
source=source[:start]+load(HERE/"native/sampler_metal.hpp")+source[end:]
(BUILD/"sampler.mm").write_text(source)
PY
cd ../..
others=()
for source in $(awk '/^SRCS /{for(i=3;i<=NF;i++) print $i}' Makefile); do
    case "$source" in src/main.mm) continue;; esac
    others+=("${source%.mm}.o")
done
clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions -Isrc -Ibench/cross-platform/eval \
    "$here/build/sampler.mm" "${others[@]}" -framework Metal -framework MetalPerformanceShaders \
    -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore -o "$here/build/sampler"
