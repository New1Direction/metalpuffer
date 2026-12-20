#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONUNBUFFERED=1
exec caffeinate -ims python3 "$here/protocol_runner.py" metal "$@"
