# MetalPuffer v0.1.0

MetalPuffer trains and evaluates reinforcement learning policies on Apple
silicon. This is a source release. To build the native trainer, use an
Apple silicon Mac with Metal and the Xcode Command Line Tools. Run
`xcode-select --install` if the tools are missing.

For the trainer and demo, download the [native source kit](docs/native-source.md)
and `SHA256SUMS` from the release. In the download directory run
`shasum -a 256 -c SHA256SUMS` before unpacking the kit. The full checkout
also includes benchmark data and MetalHuman examples.

## Save and reload a policy

From the repository root in a native arm64 terminal, run these commands.
The first process trains a small policy in the built-in Squared game.
A second process loads the saved weights and records the best and worst
episodes. This short run checks the installation and checkpoint format.

```bash
(
set -e
make -j2
d=$(mktemp -d)
./metalpuffer --env squared --seed 137 --num-envs 64 --bptt 8 \
  --total-steps 4096 --layers 1 --hidden 32 --minibatches 2 --no-tui \
  --save "$d/squared.ckpt"
./metalpuffer --env squared --seed 137 --num-envs 16 --episodes 16 \
  --load "$d/squared.ckpt" --eval --deterministic --record-eval "$d/replay.json"
printf 'Policy and replay saved in %s\n' "$d"
)
```

Look for `NaNs=NO` and an evaluation summary. The checkpoint and replay
stay in the printed temporary directory. Copy them elsewhere to keep them.
The [round-trip test](bench/test_checkpoint_roundtrip.py) also checks
the shorter `--eval <checkpoint>` form and verifies that evaluation leaves
the checkpoint unchanged.

## Changes since the release candidate

- `--init-env` creates new Metal and C11 plugins exclusively. Choose a new
  name if the destination exists. If a write fails, inspect the partial
  file before trying again.
- The [Muon optimizer](docs/cli.md) supports object networks with and
  without self-attention. Raw input gains still require a plain encoder.
  [Packed slots and matrix attention](bench/kernels/README.md) are opt-in
  because they can change floating-point results.
- The optional [NAVIX comparison](bench/learners/navix_compare/README.md)
  has updated Python dependencies. Keep it in an isolated environment.
  Its Pillow pin is still covered by [a GitHub advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
  with no listed patch at release time. The native trainer builds without
  these packages.

## What to try

- **Train 512 policies.** The [demo](scripts/demo.sh) runs independent
  PPO learners with 16 environments each. It prints eight evaluation
  points. The window shows the selected policy's first environment.
  Empty 8×8 has one starting board, so the evaluation games are not new levels.
  Press B or W to select the best or lowest return. Esc closes the
  panel and training continues to completion.
- **Inspect the training results.** The [replication](bench/learners/experiments/REPLICATION.md)
  matched all paired records over 16 tasks. The [scaling study](bench/learners/experiments/CAPACITY.md)
  measured up to 2,048 policies across six tasks. These studies used
  fixed recipes on an M4. The demo adds different evaluation points
  and optional display work, so its timing is separate.
- **Compare software paths.** The [full-board comparison](bench/learners/controls/POPULATION.md)
  used the GPU for Metal and the CPU for JAX, so its times are not a
  comparison of the two programs. At 1M
  decisions, Metal's non-inferiority to JAX was inconclusive on
  DoorKey and KeyCorridor. At 100K only Empty 8 passed both directions.
  The [offline check](bench/learners/controls/README.md) uses saved
  episode outcomes. Replaying the exported models requires the original
  weights, which are outside this checkout.
- **Check Breakout training.** Use `make reproduce` for the GPU or
  `make reproduce-cpu` for the CPU-only recipe. Each command scores saved
  policies in a separate process. The CPU policy skips the brick inputs.
  [Prior results](bench/reproduce/BASELINES.md) describe earlier builds.
- **Inspect the scorer study.** The [CPU scorer](bench/VERIFY_UNDER_100MS.md)
  reproduced the same games and missed both timing goals. The audit checks
  the original README against its frozen digest using a
  [study copy](bench/verification/evidence/README.b97b089.txt).

## Checks

To rebuild the native kit from a full Git checkout, choose an unused
output directory and run `bash scripts/package-native.sh v0.1.0 ./release-kit`.
The following checks use the full repository.

The demo and the offline audits work in the shallow clone from the README.
The repository suite also builds historical snapshots and compares parity
code with the first commit. For that suite, fetch the remaining history
once if the checkout is shallow.

```bash
if [ "$(git rev-parse --is-shallow-repository)" = true ]; then
  git fetch --unshallow origin
fi
```

From a clean checkout on Apple silicon, the following check the demo,
native engines, archived Breakout evidence and MiniGrid search.
The Python commands require Python 3.13 or later. The comparison
check also needs NumPy. For the optional Farama checks follow the
[environment setup](bench/learners/ENVIRONMENTS.md).

```bash
set -e
make demo DEMO_VIEW=terminal
make reproduce
make reproduce-cpu
python3 bench/reproduce/test_summary.py
python3 bench/reproduce/check_public.py
python3 bench/transfer/check.py
bash bench/head_to_head/tests/check_repository.sh
python3 bench/verification/test_verification.py
python3 bench/verification/audit.py --check
python3 bench/learners/tests/search.py
python3 bench/learners/controls/check_population.py
```

For a dashboard image without a persistent window, run the following
in a graphical macOS session. Use a fresh file name each time.

```bash
make demo DEMO_VIEW=terminal DEMO_SNAPSHOT="$PWD/demo.png"
```
