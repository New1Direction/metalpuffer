#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p bench/learning/build
clang++ -std=c++20 -fobjc-arc -O3 bench/learning/activation.mm -framework Foundation -framework Metal -o bench/learning/build/check_tanh
bench/learning/build/check_tanh
