#!/bin/bash
# Tooling regression only. This builds no GPU kernel and never writes a parity verdict.
set -euo pipefail
cd "$(dirname "$0")/.."
xp=../cross-platform
mkdir -p build
make -C "$xp" cuda-emu
sed 's/#include "breakout_parity_cuda.cu"/#include "breakout_parity_cuda_emu.cpp"/' native/cuda.cu > build/host.cpp
c++ -O2 -std=c++17 -ffp-contract=off -Wno-narrowing -Wno-unknown-pragmas -Inative \
    -I"$xp"/cuda/emu -I"$xp"/cuda/shim -I"$xp"/reference/shim -I"$xp"/build/emu \
    -I"$xp"/reference/pufferlib/src -I"$xp"/reference -I"$xp"/parity -I"$xp"/eval \
    build/host.cpp "$xp"/build/{breakout_ref_strict,eval_policy,eval_policy_puffer,eval_policy_mpw}.o \
    -lm -o build/audit_host
python3 - <<'PY'
import gzip, json, subprocess
from common import BUILD, ROOT, read, require
from parity import PLAN, accepted, cases, tape_path
plan=read(PLAN)
count=0
for name,spec,kind in cases(plan):
    data=gzip.decompress(tape_path(name).read_bytes())
    n=spec["envs"]
    steps=spec["steps"] if kind>=0 else min(spec["steps"],16 if n>128 else 256)
    args=[BUILD/"audit_host","--envs",str(n),"--steps",str(steps),
        "--mode","edge" if kind>=0 else "lockstep" if name=="lockstep" else "free"]
    got=json.loads(subprocess.check_output(args,cwd=ROOT,input=data[:n*(steps+(72 if kind>=0 else 0))]))
    require(accepted(got,dict(spec, steps=steps),plan),f"host harness {name} {got['first_violation']}")
    count+=n*steps
print("Host-only CUDA wrapper test passed",count,"transitions. No CUDA GPU was used.")
PY
