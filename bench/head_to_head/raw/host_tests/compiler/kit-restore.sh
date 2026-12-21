#!/bin/bash
set -euo pipefail
export LC_ALL=C PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export GIT_CONFIG_NOSYSTEM=1
git --version
python3 -c 'import sys,ssl,gzip,lzma,ctypes,bz2,sqlite3,zlib,json;print(sys.version)'
cd /review
bash restore.sh
export PUFFERLIB="$PWD/PufferLib" PUFFER_RAYLIB="$PWD/raylib-5.5_linux_amd64.tar.gz"
cd metalpuffer/bench/head_to_head
python3 - <<'PY'
from common import *
generated=read(BUILD/'cuda_sources.json')
assert read(RAW/'host_tests/compiler/inputs.json') == {name:val['sha256'] for name,val in generated.items()}
print('PASS five sources and',sum(len(x['builds']) for x in generated.values()),'planned builds')
PY
echo VERIFY-EVIDENCE
python3 verify.py > /tmp/evidence
tail -2 /tmp/evidence
python3 independent_check.py
export NVCC_ARCH=sm_120 CCACHE_DISABLE=1
echo BEGIN-CUDA-AUDIT-BUILD
bash build_parity.sh cuda
test -s build/audit_cuda
echo LINKED-AUDIT
bash build_eval.sh
echo LINKED-EVALUATOR
python3 - <<'PY'
from common import *
from portable import provision
print("Raylib dependency",provision(BUILD/"cuda"))
PY
git status --porcelain
