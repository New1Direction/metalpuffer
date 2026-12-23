#!/bin/bash
# Everything behind `make drive-test`. Portable checks first, then the GPU, then the
# external oracle, which is compiled on its own and only ever sees the CSV files.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/drive/check
refuses() {  # mode, what was done to the file
    if bench/drive/oracle --check "$1" "$out/bad.csv" > /dev/null 2>&1; then
        echo "FAIL  oracle $1 accepted $2"
        exit 1
    fi
}
mkdir -p "$out"
cc=${CC:-cc}

"$cc" -std=c11 -O2 -Wall -Wextra bench/drive/reference_test.c src/drive/reference.c -lm -o bench/drive/reference_test
bench/drive/reference_test
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    echo "SKIP  GPU checks need Apple silicon"
    exit 0
fi

./metalpuffer drive check --out "$out"

"$cc" -std=c11 -O2 -Wall -Wextra -pedantic bench/drive/drive_futures_oracle.c -o bench/drive/oracle
for mode in inspect plan; do
    bench/drive/oracle --check "$mode" "$out/fixture-$mode.csv" | tail -1 | sed "s/^PASS:/PASS  oracle $mode:/"
    # The oracle's own summary, including its winner, against the winner the GPU picked.
    bench/drive/oracle | grep "^$mode " | diff - "$out/fixture-$mode.txt"
    echo "PASS  oracle $mode: totals and winner are the same line"
    # The oracle must refuse a missing, repeated or altered row.
    awk 'NR != 5000' "$out/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "a missing row"
    awk '{ print } NR == 5000' "$out/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "a repeated row"
    awk -F, -v OFS=, 'NR == 5000 { $10 += 1 } { print }' "$out/fixture-$mode.csv" > "$out/bad.csv"
    refuses "$mode" "an altered row"
    echo "PASS  oracle $mode: refuses a missing, repeated or altered row"
done
rm -f "$out/bad.csv"
echo "All Drive checks passed."
