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
export LIBRARY_PATH=/cuda/lib/stubs:/cuda/lib LD_LIBRARY_PATH=/cuda/lib:/cuda/nvvm/lib64
export NVCC_ARCH=sm_120 CCACHE_DISABLE=1 GCC_COLORS=
echo BEGIN-REAL-BUILDS
nvcc --version
python3 cuda_build.py
python3 - <<'PY'
import json
from common import *
manifest=read(BUILD/"cuda_sources.json")
expected=read(RAW/"host_tests/compiler/inputs.json")
assert len(expected)==5
count=0
for k,h in sorted(expected.items()):
    assert manifest[k]["sha256"]==h
    for b in manifest[k]["builds"]:
        key=b["command"][3]
        file=BUILD/"cuda"/key
        assert sha(file)==b["binary"]
        print("CHECK",k,key,b["binary"])
        count+=1
assert count==9
assert sha(BUILD/"cuda/src/pufferl.cu")==expected["puffer"]
print("PASS 9 instrument and stock builds without launch")
PY
echo BEGIN-FIXTURES
bash build_eval.sh
python3 fixtures.py /tmp/guestcheck
python3 - <<'PY'
from common import *
r=read(Path("/tmp/guestcheck/validation.json"))
print("PASS archived inputs on guest",[(x,r[x]["score"],r[x]["episodes"]) for x in sorted(r)])
PY
test -z "$(git status --porcelain)"
test -z "$(git -C "$PUFFERLIB" status --porcelain)"
echo PASS-clean
