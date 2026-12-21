#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
h=../head_to_head
x=../cross-platform
mkdir -p build/gate
make -C "$x" ref-objs eval
# Use the ordinary MetalEnv allocation and only interpose the published inliner test.
python3 - <<'PY'
from pathlib import Path
src = Path("../cross-platform/parity/breakout_parity.mm").read_text()
for marker, rep in [
    ('#include "parity_core.hpp"', '#include "parity_core.hpp"\n#include "inline.hpp"'),
    ('const EnvSpec& es = plugin.env_spec;', 'h2h_inline(plugin,ctx); const EnvSpec& es = plugin.env_spec;'),
]:
    assert src.count(marker) == 1
    src = src.replace(marker, rep)
Path("build/gate/breakout_parity.mm").write_text(src)
PY
obj=("$x"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o)
clang++ -O2 -std=c++20 -fobjc-arc -Ibuild/gate -I"$h/native" -I../../src -I"$x/reference" -I"$x/eval" -I"$x/parity" \
    "$h/native/metal.mm" "${obj[@]}" -framework Metal -framework Foundation -o build/gate/audit_metal
