#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(uname -s)" in
  Darwin) link=(-dynamiclib) ;;
  Linux) link=(-shared) ;;
  *) printf 'The CPU reference supports macOS or Linux\n' >&2; exit 2 ;;
esac
mkdir -p build
"${CXX:-c++}" -std=c++20 -O3 -fPIC -Wall -Wextra -ffp-contract=off -fno-fast-math \
    "${link[@]}" bridge.cpp -o build/minigrid.so
"${CXX:-c++}" -std=c++20 -O3 -fPIC -Wall -Wextra -ffp-contract=off -fno-fast-math \
    "${link[@]}" -DMP_OBJECTS=1 bridge.cpp -o build/objects.so
