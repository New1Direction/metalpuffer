# Verify the Metal and JAX comparison

The [report](POPULATION.md) covers six tasks, two budgets and two
implementations on one M4. MetalPuffer used the integrated GPU. JAX
used the CPU and a callback for the shared game implementation.
The [paired design](POPULATION_PLAN.md) defines the decision rules.
The [run manifest](../raw/population/plan.json) records the source
identifiers and original schedule. The linked protocol documents
use local links for this edition.

The [follow-up](FOLLOWUP.md) retests the two inconclusive Metal-to-JAX
comparisons at one million decisions. It uses 6,144 fresh pairs for
DoorKey and 2,048 for KeyCorridor. Both paths met the quality margins
in both directions on each task. The [original results](POPULATION.md)
remain separate.

## Recompute the results

Run from the repository root with Python 3.13 and NumPy 2.5.5.
The chart also needs Matplotlib. No GPU or JAX installation is needed.

```bash
set -e
B=bench/learners
OUT=$(mktemp -d)
python3 "$B/controls/check_population.py"
python3 "$B/controls/population_report.py" "$B/raw/population/audit.json" \
  "$OUT/POPULATION.md" --figures "$OUT/charts"
cmp "$OUT/POPULATION.md" "$B/controls/POPULATION.md"
```

The check recomputes per-policy statistics from 100 games per model,
including zero-win policies. It checks paired seed order, run logs and
clocks, then repeats the 20,000 bootstrap resamples in each direction
for all 12 comparisons. A successful check means the reported results
were reproduced, including the inconclusive comparisons and missed
targets.

## Evidence included

The [data directory](../raw/population) holds 24 compressed launch and
power logs, six initial and uniform control files, 24 trained-policy
outcome files, and the [original audit summary](../raw/population/audit.json).
Read the NPZ files with `allow_pickle=False`. The outcome files contain
seeds, rewards, episode lengths and termination flags. The full model
weights and optimizer traces are omitted to keep the checkout small.
The archive hashes in the launch logs identify the original full exports.

The original audit replayed exported models. The offline check validates
the stored game results and comparisons. It does not rerun inference or
establish timing variability from the single run per configuration.

## Additional seed pairs

With the same Python and NumPy versions, run this check from the
repository root. It uses only the CPU.

```sh
python3 bench/learners/controls/check_followup.py
```

The check reproduces the [sample size calculation](FOLLOWUP_PLAN.md)
from the first study. It checks the new [archive checksums](../raw/followup/SHA256SUMS),
seed order, training budgets and timing records for all 32 launches.
It then recomputes per-policy scores, resamples the fresh pairs 20,000
times in each direction and compares the regenerated report byte for
byte with [FOLLOWUP.md](FOLLOWUP.md). Add `--report FILE` to save a
copy to a new file.

The [follow-up archive](../raw/followup) contains all 1,638,400 held-out
games from trained policies and 1,638,400 games from uniform and initial
policies. The research run replayed the original exports on the CPU.
This check uses the saved episodes. Each trained-policy NPZ contains
only seeds, rewards, episode lengths and termination flags.

The [manifest](../raw/followup/plan.json) identifies the original
collection and replay code. The [audit](../raw/followup/audit.json)
and launch logs refer to the full exports by hash. Use `SHA256SUMS`
for the compact files in this checkout.
