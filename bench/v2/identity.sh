#!/bin/bash
# The default-path check (bench/v2/PLAN.md, Global Constraints): with no v2 flag, the engine must save the same
# weights, byte for byte, as the build at dcb64d2. Trains the matched workload for 20 rollouts at seed 101 and
# compares the checkpoint's SHA-256 with the value recorded from that build.
set -euo pipefail
cd "$(dirname "$0")/../.."
BASELINE=9b54b3a6b4b740f528448a298f614584a276ae1944b3e87b94f89278136f18bd
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
./metalpuffer --env-metal examples/puffer_breakout.metal --num-envs 4096 --bptt 32 --arch mingru --hidden 32 \
  --layers 4 --minibatches 2 --epochs 1 --total-steps 2621440 --gamma 0.96761483 --gae-lambda 0.982877254 \
  --clip-coef 0.81228894 --vf-coef 3.46657705 --ent-coef 0.00489364704 --max-grad-norm 1.10759413 \
  --seed 101 --no-tui --save "$out/ck" > "$out/stdout.log" 2>&1
got=$(shasum -a 256 "$out/ck" | cut -d' ' -f1)
if [ "$got" = "$BASELINE" ]; then
  echo "IDENTITY: PASS ($got)"
else
  echo "IDENTITY: FAIL (got $got, baseline $BASELINE)"
  exit 1
fi
