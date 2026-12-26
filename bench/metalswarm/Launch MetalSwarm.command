#!/bin/bash
# Run from a macOS login session that can see the base M4's GPU and loopback interface.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PATH="/opt/homebrew/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'import sys; sys.exit("Python 3.11+ required" if sys.version_info < (3,11) else 0)'
# This combined checkout has a newer trainer than the recorded contract.
# A live launch must use the original checkout and its original launcher.
if [[ "$#" == 1 && "$1" == --validate-only ]]; then
    exec python3 -B bench/metalswarm/check.py --validate-only
fi
printf '%s\n' 'Open bench/metalswarm/VERIFICATION.md to prepare the pinned trainer.' \
              'Use --validate-only here to check the pin without launching.' >&2
exit 2
