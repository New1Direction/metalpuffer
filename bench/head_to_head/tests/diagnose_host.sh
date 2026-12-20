#!/bin/bash
# Diagnostic use only. The replay script generates oracle.o on each host.
set -euo pipefail
cd "$(dirname "$0")"
c++ -O2 -std=c++17 -fno-builtin -Ireference -Iparity host_drift.cpp oracle.o -lm -o host_drift
case "$1" in
record)
    ./host_drift record local angles.bin | gzip -1 > arm64-rows.gz
    gzip -dc arm64-rows.gz | ./host_drift free local angles.bin
    ;;
compare)
    for mode in free lockstep; do
        for trig in local mac; do
            gzip -dc arm64-rows.gz | ./host_drift "$mode" "$trig" angles.bin
        done
    done
    ;;
*) exit 2 ;;
esac
