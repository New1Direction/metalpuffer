#!/bin/bash
# Complete replay on the target, without a performance fallback.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -ne 2 ]]; then echo "usage: $0 metal|cuda NEW_OUTPUT_FOLDER" >&2; exit 2; fi
mkdir -p "$2"
out=$(cd "$2" && pwd)
cd "$here"
unset H2H_CHECK_INLINE H2H_LIBM NVCC_EXTRA
python3 -c 'from common import source_check; import sys; source_check(sys.argv[1])' "$1"
bash build_parity.sh "$1"
case "$1" in
metal)
    python3 parity.py generate
    # First reproduce any failure of the unmodified source. An execution
    # error (no complete report) always aborts.
    if ! python3 parity.py metal --out "$out/stock.json"; then
        python3 - "$out/stock.json" <<'PY'
from common import read, require
from parity import validate
import sys
d=read(sys.argv[1])
require(not d["pass"] and not validate(d), "missing stock outcome")
PY
    fi
    bash build_math.sh
    cp build/libm.json "$out/libm.json"
    bash build_corrected.sh
    args=(metal --plugin "$here/build/reference_breakout.metal")
    python3 parity.py "${args[@]}" --out "$out/numeric1.json"
    H2H_CHECK_INLINE=1 python3 parity.py "${args[@]}" --out "$out/inline.json"
    python3 parity.py "${args[@]}" --obs fp32 --out "$out/fp32.json"
    ;;
cuda)
    cp ../cross-platform/build/build_info_cuda.txt "$out/build_info_cuda.txt"
    if ! python3 parity.py cuda --out "$out/parity.json"; then
        # Preserve cross-host discrepancies as well as the native divergence.
        if [[ -f "$out/parity.json" ]]; then python3 canonical.py cuda "$out"; fi
        exit 1
    fi
    ;;
*) exit 2 ;;
esac
python3 canonical.py "$1" "$out"
python3 - "$1" "$out" <<'PY'
import sys
from pathlib import Path
from machine import environment_gate
print(environment_gate(sys.argv[1],Path(sys.argv[2])))
PY
