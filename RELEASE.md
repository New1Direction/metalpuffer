# MetalPuffer v0.1.0-rc.1

This candidate combines the MiniGrid trainer, archived research and
the separate Breakout CPU verification tools. It targets Apple silicon
Macs with Metal and Xcode Command Line Tools. Run `make demo` in a
native arm64 terminal. If the compiler is missing, run
`xcode-select --install` and finish the macOS installer first.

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
- **Rerun the Breakout result.** `make reproduce` trains 30 policies on
  PufferLib's Breakout and scores them with a separate CPU program. About 1 in
  50 seeds of this recipe has missed our target of 700. See
  [what it checks](bench/reproduce/README.md).
- **Inspect the scorer study.** A [faster CPU scorer](bench/VERIFY_UNDER_100MS.md)
  gave identical games but missed both of its timing goals. One of the 30
  policies in its final test averaged 671, below our target of 700. It is a
  separate tool, and the published times don't use it. The audit checks the original
  README against its frozen digest using a [study copy](bench/verification/evidence/README.b97b089.txt).

## Checks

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
