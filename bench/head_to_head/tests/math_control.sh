#!/bin/bash
# Supplemental CPU explanation only. No substitution in the qualification path.
set -euo pipefail
cd "$(dirname "$0")"
flags=(-std=c11 -O2 -fno-builtin)
case "$1" in
record)
    cc "${flags[@]}" -DRECORD -DSTREAM math_control.c -lm -o math_capture
    ./math_capture | shasum -a 256
    shasum -a 256 rounding.bin
    ;;
compare)
    sha256sum rounding.bin
    cc "${flags[@]}" -DSTREAM math_control.c -lm -o math_stream
    ./math_stream | sha256sum
    cc "${flags[@]}" -c math_control.c -o math_control.o
    cc -std=c11 -O2 -mfma -ffp-contract=fast -fno-builtin-sinf -fno-builtin-cosf \
        -Dpuf_log=bref_upstream_puf_log -Ireference/shim -Ireference/pufferlib/src \
        -Ireference -I. -c reference/breakout_ref.c -o time_independent_ref.o
    c++ -O2 -std=c++17 -Ireference -Iparity host_oracle.cpp time_independent_ref.o math_control.o \
        -Wl,--wrap=sinf -Wl,--wrap=cosf -lm -o control_oracle
    while read -r label lanes count edge tape; do
        ./control_oracle "$label" "$lanes" "$count" "$edge" < "$tape"
    done < cases.txt
    ;;
*) exit 2 ;;
esac
