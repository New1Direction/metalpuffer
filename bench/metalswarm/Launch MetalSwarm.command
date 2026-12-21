#!/bin/bash
# Run from a macOS login session that can see the base M4's GPU and loopback interface.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PATH="/opt/homebrew/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'import sys; sys.exit("Python 3.11+ required" if sys.version_info < (3,11) else 0)'
exec python3 -B -m tools.metalswarm start --agents 32 --hours 24 "$@"
