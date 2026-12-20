#!/bin/bash
# Run the isolated inference process on the current device.
set -euo pipefail
cd "$(dirname "$0")"
binary="$(basename "$0")_impl"
export H2H_INPUT="$1" H2H_OUTPUT="$2" H2H_CHECKPOINT="$4"
agents=64
if [[ "$2" == speed ]]; then agents=4096; fi
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
"./$binary" train --headless --base.async=0 --base.eval_episodes=0 --base.cudagraphs=-1 \
    --base.run_id=diagnostic --base.checkpoint_dir="$tmpdir/ck" --base.log_dir="$tmpdir/log" \
    --vec.total_agents="$agents" --train.minibatch_size="$((agents*32))" \
    --policy.num_layers="$3" --train.total_timesteps="$((agents*32))"
