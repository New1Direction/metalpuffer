#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
clang++ -O3 -std=c++20 -fno-builtin fit_math.cpp -o build/fit
clang++ -O3 -std=c++20 -fno-builtin -ffp-contract=fast -DREFINE fit_math.cpp -o build/refine
build/fit > build/coeff.txt
build/refine < build/coeff.txt > build/pairs.txt
python3 - <<'PY'
from pathlib import Path
shader = Path('../../examples/puffer_breakout.metal').read_text()
pairs = Path('build/pairs.txt').read_text().splitlines()
if len(pairs) != 7 or any(x not in shader for x in pairs):
    raise SystemExit("different numerical fit, check host and compiler versions")
print('PASS generated all seven coefficient pairs')
PY
