#!/bin/bash
# One local build and training run. Works from a fresh source checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo 'The demo needs an Apple silicon Mac and a native arm64 terminal.' >&2
    exit 1
fi
if ! xcrun --find clang++ >/dev/null 2>&1; then
    echo 'Install the Xcode Command Line Tools with xcode-select --install and try again.' >&2
    exit 1
fi

view=${DEMO_VIEW:-auto}
if [[ $view == auto ]]; then
    view=terminal
    if [[ -t 1 && -z ${SSH_CONNECTION:-} && -z ${CI:-} ]]; then
        view=dashboard
    fi
fi
case $view in
    dashboard) set -- --dashboard-hold ;;
    terminal) set -- ;;
    *) echo 'Choose DEMO_VIEW=auto, dashboard or terminal.' >&2; exit 2 ;;
esac

if [[ -n ${DEMO_SNAPSHOT:-} ]]; then
    set -- "$@" --dashboard-snapshot "$DEMO_SNAPSHOT"
fi

echo 'Building MetalPuffer in this checkout…'
make -s -j4 metalpuffer
echo 'MiniGrid Empty 8×8 · 512 policies · 16 worlds each · 1,000,000 decisions per policy'
echo 'Success is the share of 100 evaluation games in which a policy reaches the goal.'
echo 'Empty 8×8 has one starting board, so these games are not new levels.'
if [[ $view == dashboard ]]; then
    echo 'Select a policy with the arrow keys. Press Space to replay, L for live, Esc to close.'
fi
./metalpuffer --env minigrid-empty-8x8 --seed 17001 \
    --learners 512 --envs-per-learner 16 --steps-per-learner 1000000 \
    --arch mlp --layers 1 --hidden 16 --fp16 --epochs 2 --horizon 64 \
    --minibatches 1 --lr 0.003 --entropy 0.01 --eval-episodes 100 \
    --eval-at 1024,4096,16384,49152,100000,250000,500000,1000000 "$@"
echo 'Demo complete. Explore more training options with ./metalpuffer --minigrid-help'
