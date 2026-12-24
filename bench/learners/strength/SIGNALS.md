# How much do Duel training summaries vary?

These descriptive checks were added **after** the direct matches. They do not change the [original regression](../REGRESSIONS.md) or [direct score decision](RESULTS.md). The final return is a signed mean over the last 512 completed games. Values near zero make relative changes hard to interpret. The Elo calculation uses the opponents in each run's own league.

## Training signals on the two independent sets

Each row compares a summary in the feature arm with that summary in the original. Intervals resample whole training pairs 20,000 times with PCG64 seed 27709813 and give the pointwise 2.5 and 97.5 percentiles. The medians are computed separately in each arm. The shipping check used the observed median return and required no decrease. The two-point limit applies to the direct score only.

| Pairs | Field | Summary | Original | Feature | Feature − original | 95% interval |
|---:|---|---|---:|---:|---:|---:|
| 48 | Elo | Mean | 1839.54 | 1779.35 | -60.19 | [-131.50, +5.94] |
| 48 | Elo | Median | 1858.50 | 1774.50 | -84.00 | [-177.50, +42.00] |
| 48 | Return | Mean | 0.1500 | 0.1687 | +0.0187 | [-0.0342, +0.0730] |
| 48 | Return | Median | 0.0420 | 0.0480 | +0.0060 | [-0.0400, +0.0520] |
| 2,048 | Elo | Mean | 1850.57 | 1845.97 | -4.60 | [-14.23, +5.16] |
| 2,048 | Elo | Median | 1856.00 | 1849.50 | -6.50 | [-21.50, +8.00] |
| 2,048 | Return | Mean | 0.2341 | 0.2260 | -0.0081 | [-0.0211, +0.0052] |
| 2,048 | Return | Median | 0.0610 | 0.0540 | -0.0070 | [-0.0180, +0.0045] |

## What can change with the same weights?

In the [assignment diagnostic](../REGRESSIONS.md#duel-arena-with-fixed-assignments), 46 of 48 final returns differed despite identical checkpoint bytes and game outcomes. The median absolute difference was 0.01175, with a maximum of 0.04131. Using the same arrival order on each side reduced every difference to zero. These 48 observations represent 24 seeds with two schedules per seed. The shipping run also lets the execution schedule vary, so this does not identify a unique cause of a difference in that run.

## Relationship to the direct matches

Each of the 2,048 points per field compares the feature minus original training signal with the difference in points earned against each other from both seats. Spearman correlations use average ranks for ties at reported precision. Direction counts exclude tied pairs.

| Field | Spearman correlation | Same direction | Opposite | Tied on at least one field |
|---|---:|---:|---:|---:|
| Elo | 0.0398 | 922 | 1,028 | 98 |
| Return | -0.1485 | 857 | 1,095 | 96 |

Any interval covering zero here leaves both signs possible. Only the preregistered direct-play interval tests the two-point margin. Its conclusion is limited to this opponent distribution.

Recomputing these descriptive diagnostics requires the per-pair training and match records omitted from this branch.
