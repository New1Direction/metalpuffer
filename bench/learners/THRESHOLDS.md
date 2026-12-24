# Sampling differences in the independent CPU audit

The [CPU evaluation](PRECISION.md) found 2 games with different decisions. This diagnostic captured the first differing decision in each. The instrumented Metal replay reproduced all **102,400 action tapes** (2,057,665 decisions) and every score record from the corresponding uninstrumented populations.

The [probe](reference/threshold.mm) loads all 512 archived models for the task. The [driver](reference/threshold.py) makes a temporary copy of the Metal sources and inserts [recording instructions](reference/threshold.metal) after the original draw and action write. The probe writes one extra packet in its own buffer area. It never changes a draw, input, parameter or game. There is no timing claim for this run.

## At the decision boundary

Steps are one-based. Lanes and actions are zero-based. Both implementations choose the first action whose cumulative probability exceeds the same draw. The boundary is the inclusive prefix of probabilities through the lower of the two chosen actions. Equality goes to the next action. All 96 input features agreed exactly at each captured step.

| Task | Seed | Lane | Step | Draw | Metal boundary | CPU boundary | Metal action | CPU action |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 16 | 4341510 | 23 | 249 | 0.5745034217834 | 0.5745034217834 | 0.5745034633145 | 4 | 3 |
| LavaGap | 4391487 | 16 | 8 | 0.9999656081200 | 0.9999656677246 | 0.9999654817810 | 1 | 2 |

Maximum absolute errors across each recorded vector follow. The last three columns show the selected action when one Metal intermediate is held fixed and only the remaining operations are performed in binary64. These checks locate the rounding sensitivity within the computation. They do not identify a single hardware instruction as the cause.

| Task | Hidden error | Logit error | Probability error | CDF error | From Metal hidden | From Metal logits | From Metal probabilities |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 16 | 0 | 7.73e-08 | 1.42e-08 | 5.96e-08 | 3 | 3 | 3 |
| LavaGap | 0 | 1.94e-06 | 2.12e-07 | 2.38e-07 | 2 | 2 | 1 |

## Reproduction

The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.
