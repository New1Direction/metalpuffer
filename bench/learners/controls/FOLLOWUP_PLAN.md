# Fresh matched pairs for DoorKey and KeyCorridor

The [first 512-pair comparison](POPULATION.md) left two of the six
1M comparisons inconclusive in the Metal-to-JAX direction. Recheck
**both** of those tasks. Keep the original conclusions intact. This
is an independent follow-up selected because of the uncertainty in the
earlier comparison. The new observations do not enter the original
intervals, and the old observations do not enter the new intervals.
Make no population-wide claim for the other four tasks, the separate
100K schedules or the original partial-view workloads from this test.

## Fixed sample size

Use paired variation in the earlier observations to size a new
experiment. Let x and y be the two returns averaged across 100 games
for each learner seed. The standard deviation of x/mean(x) minus
y/mean(y) estimates the scale of the log return ratio. Also estimate
the standard deviation of the paired win fraction difference.
Give each margin the same 0.02 planning scale. Use the larger standard
deviation and round ((1.96 + 0.842) × SD / 0.02)² up to the next
512-policy group. This approximation targets roughly 80% power for
one directional lower-bound check near equal means. It does not give
80% joint power for all checks. The final decision still uses the
registered nonparametric intervals and unrounded thresholds.

| Task | SD of win difference | SD on relative scale | Estimated pairs | Groups | Fresh pairs |
|---|---:|---:|---:|---:|---:|
| DoorKey | 0.4622 | 0.5555 | 6,058 | 12 | 6,144 |
| KeyCorridor | 0.2413 | 0.2893 | 1,644 | 4 | 2,048 |

Reproduce these inputs with `python3 bench/learners/controls/check_followup.py`.
The counts above are fixed. No interim stopping for a quality or speed
estimate, replacement of individual runs, new features or retuning.

## Collection

Use [the matched full-board protocol](POPULATION_PLAN.md), including the
1,000,000-decision learning-rate schedule, 16 environments per learner,
shared initialization, full-precision PPO, packed NAVIX log arrays,
CPU JAX with the shared game callback and the same GPU implementation.
Use the same untrained and uniform controls. Score all exports in the
common CPU implementation with 100 held-out episodes per learner and
check the weights and outcomes in a second CPU replay. Save all raw
clocks, scores, model exports, flags and training records. Use one
invocation per group per engine. Stop for a retained failure under
the earlier time, numerical and memory safeguards.

The first seed in block b of task index i is
`13,000,001 + 10,000 × i + 512 × b`, with consecutive seeds within a block. Shuffle the complete
list of task-block pairs with Python Random seed 13001701. Alternate
the first engine within each task in this order, starting with Metal
for DoorKey and JAX for KeyCorridor. Finish each pair in sequence on
the same base M4. The training intervals for both engines must be
disjoint. Collect controls before the training pairs.

## Decision

Use one row per paired seed and concatenate every group in block
order. Compute the [same paired estimates](check_population.py)
with 20,000 PCG64 bootstrap draws using 13,004,001 + i. In each
direction require the original absolute mean success gates, return
above uniform, and two-sided 95% lower bounds of at least 0.98 for
the ratio of mean return and −2 percentage points for the success
difference. Report both directions, also when inconclusive. Retain
every weak or unsuccessful policy. Each interval describes one
comparison without adjustment across endpoints. Timing dispersion
uses complete population launches, with no resampling of individual
models as timings. Report the full group range on each engine.
