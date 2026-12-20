#!/bin/bash
# Run on an already authorized Linux host. No provisioner, accounts or paid API.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONUNBUFFERED=1
exec python3 "$here/protocol_runner.py" cuda "$@"
