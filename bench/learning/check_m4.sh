#!/bin/bash
# From a clean checkout on Apple Silicon. Use a new output directory.
# This is a reproduction check. Its clocks are outside the held-out samples.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash bench/learning/check_m4.sh NEW_OUTPUT [RESTORED_STUDY]' >&2
    exit 2
fi
mkdir "$1"
out=$(cd "$1" && pwd -P)
if [[ $# -eq 2 ]]; then
    study=$(cd "$2" && pwd -P)
fi
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
if [[ $# -eq 2 ]]; then
    python3 bench/learning/check_results.py --study "$study"
else
    python3 bench/learning/check_results.py
fi
python3 bench/learning/test_release.py
python3 bench/flash_regression/test_audit.py

make -j4 metalpuffer
bash bench/head_to_head/build_eval.sh
bash bench/learning/build_queue.sh
bash bench/learning/build_gate.sh
python3 bench/learning/gate.py "$out/parity"
bash bench/learning/activation.sh > "$out/activation.json"
python3 bench/learning/check_math.py > "$out/math.json"
bash bench/learning/fit_math.sh

python3 bench/learning/run_one.py 42 "$out/short" --preset gpu-short
python3 bench/head_to_head/evaluate.py --policy "mpw:$out/short/net.mpw" \
    --seed 7000042 --episodes 1024 --layers 1 --hidden 32 --crosscheck \
    --out "$out/reference.csv.gz" > "$out/reference.json"
cmp "$out/short/episodes.csv.gz" "$out/reference.csv.gz"
echo "PASS queued, four-worker and unsplit CPU episode comparisons"

if [[ $# -eq 2 ]]; then
    python3 - "$out" "$study" <<'PY'
import gzip
import sys
from pathlib import Path
from zipfile import ZipFile

out, study = map(Path, sys.argv[1:])
with ZipFile(study / "bench/learning/tests/readme42.zip") as z:
    for name in ("short/net.mpw", "short/episodes.csv.gz"):
        recorded, current = z.read(name), (out / name).read_bytes()
        if name.endswith(".gz"):
            recorded, current = map(gzip.decompress, (recorded, current))
        if recorded != current:
            raise SystemExit("Different from archived M4 example: " + name)
print("PASS archived seed 42 policy and all 1,024 game records")
PY
fi
