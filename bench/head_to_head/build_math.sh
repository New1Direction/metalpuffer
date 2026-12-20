#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
clang++ -std=c++20 -O2 -fno-builtin -fobjc-arc native/libm_table.mm -framework Foundation -framework Metal -o build/libm_table
build/libm_table build/libm.bin > build/libm.json
python3 -c 'from common import *; p=BUILD/"libm.json"; dump(p,dict(read(p),sha256=sha(BUILD/"libm.bin")))'
