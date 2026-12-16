#!/usr/bin/env bash
# The CUDA side of the benchmark, in one command, on a Linux machine with one NVIDIA GPU (an RTX 5090 in the plan).
# From the repository root:
#   bash bench/cross-platform/run_cuda.sh                  check, fetch, build, gate on parity, tune, run,
#                                                          play the final checkpoints natively, archive
#   bash bench/cross-platform/run_cuda.sh --install-deps   the same, installing missing Debian/Ubuntu packages first
#   bash bench/cross-platform/run_cuda.sh --resume --session NAME   continue a session that stopped
#   bash bench/cross-platform/run_cuda.sh --dry-run        print every planned command (no GPU needed)
# Every argument goes to runner/run_cuda.py (--help lists them). It rents, buys and provisions nothing.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v python3 >/dev/null || { echo "python3 is required: apt-get install -y python3" >&2; exit 1; }
exec python3 "$here/runner/run_cuda.py" "$@"
