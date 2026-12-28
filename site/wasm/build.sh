#!/bin/bash
# Rebuild the two WebAssembly modules the site uses. The compiled files are checked in, so you only
# need this after changing the C++ here or the headers it includes.
#
# Needs an LLVM clang with the wasm32 target, wasm-ld and wasi-libc. Apple's clang has no wasm32 target.
#   Debian/Ubuntu: apt install clang lld wasi-libc libclang-rt-dev-wasm32 binaryen
#   macOS:         brew install llvm lld wasi-libc wasi-runtimes binaryen, then CLANG=$(brew --prefix llvm)/bin/clang++
set -euo pipefail
cd "$(dirname "$0")"
CLANG=${CLANG:-clang++}
SYSROOT=${SYSROOT:-/usr}
flags=(--target=wasm32-wasi --sysroot="$SYSROOT" -std=c++20 -O3 -msimd128 -ffp-contract=off
       -fno-exceptions -fno-rtti -nostartfiles -ffunction-sections -fdata-sections
       -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-missing-field-initializers
       -Wl,--no-entry -Wl,--gc-sections -Wl,--strip-all -Wl,-z,stack-size=262144)
for name in "${@:-walk train}"; do
    for one in $name; do
        "$CLANG" "${flags[@]}" "$one.cpp" -o "../engine/$one.wasm"
        if command -v wasm-opt >/dev/null; then
            wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext "../engine/$one.wasm" -o "../engine/$one.wasm"
        fi
        printf '%-6s %7d bytes\n' "$one" "$(wc -c < "../engine/$one.wasm")"
    done
done
