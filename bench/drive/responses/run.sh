#!/usr/bin/env bash
# From a clean MetalPuffer tree with a C11 compiler, C++17 and Python 3.
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=bench/drive/responses
out=runs/drive/responses
mkdir -p "$out"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -c src/drive/reference.c -o "$out/reference.o"
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -ffp-contract=off \
    "$src/experiment.cpp" "$out/reference.o" -o "$out/experiment"

workers=()
for batch in original control back6 back10; do
    "$out/experiment" "$batch" > "$out/$batch.csv" 2> "$out/$batch.log" &
    workers+=("$!")
done
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
if (( status )); then
    cat "$out"/{original,control,back6,back10}.log >&2
    exit 1
fi
python3 "$src/report.py" "$out"
echo "Open $out/traffic.html"
if grep -H 'Reference disagreement' "$out"/{original,control,back6,back10}.log; then
    echo "Check the reference discrepancies above before interpreting the report." >&2
    exit 1
fi
