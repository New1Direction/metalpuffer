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
tar --version | head -n1 || true
echo CHECK-RAYLIB
python3 - <<'PROVISION'
from common import *
from portable import provision
got=provision(BUILD/"cuda")
assert got["static_sha256"]=="3323cbf14ec6e640e19d63e230e68c3a530be3e9a9d416435eab82160e9e9ccc"
print("PASS Raylib dependency",got)
PROVISION
git status --porcelain
