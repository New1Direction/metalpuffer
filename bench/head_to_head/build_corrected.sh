#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
xp=../cross-platform
python3 overlay.py
obj=("$xp"/build/{breakout_ref_fma,eval_policy,eval_policy_mpw,eval_policy_puffer}.o)
inc=(-Ibuild -Inative -I../../src -I"$xp"/reference -I"$xp"/eval -I"$xp"/parity)
clang++ -O2 -std=c++20 -fobjc-arc "${inc[@]}" native/metal.mm "${obj[@]}" \
    -framework Metal -framework Foundation -o build/audit_reference
clang++ -O2 -std=c++20 -fobjc-arc "${inc[@]}" build/breakout_parity.mm "${obj[@]}" \
    -framework Metal -framework Foundation -o build/port
