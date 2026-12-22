# Verify the Metal and JAX comparison

The [report](POPULATION.md) covers six tasks, two budgets and two
implementations on one M4. MetalPuffer used the integrated GPU. JAX
used the CPU and a callback for the shared game implementation.
The [paired design](POPULATION_PLAN.md) defines the decision rules.
The [run manifest](../raw/population/plan.json) records the source
identifiers and original schedule. The linked protocol documents
use local links for this edition.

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
