# What depends on task-specific initialization and state?

This supplemental study follows the original [paired results](../QUALITY.md).
It changes no trainer code, recipe in [confirm.json](../configs/confirm.json),
gate, score, observation source or original result. It tests how much of the
performance depends on individual, declared model options. No setting will
be chosen on these data. The purpose is to separate performance already
present before training, improvement during PPO, and agreement between
standalone and concurrent training.

## Interventions

Run the full factorial below, including the registered model and the
version with all the listed options removed. Keep all other command
arguments including the encoder, value-head initialization, optimization
schedule, evaluation and action space. Each feature or initialization
comes exclusively from the [native training path](../ARCHITECTURE.md).
Each condition uses fresh randomly initialized trainable weights.

| Task | Factors to cross | Conditions |
|---|---|---:|
| DoorKey | Interaction initialization | 2 |
| KeyCorridor | Interaction initialization, item memory | 4 |
| Memory | Observation history, action bias | 4 |
| RedBlueDoors | Interaction initialization | 2 |
| Obstructed Maze | Interaction initialization, item memory, action bias | 8 |

* Remove interaction weights by omitting `--interaction-init` or
  `--interaction-gains`. The normal random initialization then applies.
* Remove explicit initial action biases by omitting `--action-bias`.
  All action logits remain trainable in every condition.
* Remove the estimate of held objects by omitting `--item-memory`.
* Remove the history features by omitting `--history`. Retain the
  learned recurrent state of the Memory MinGRU.

The selected factors are part of the model. Removing input features
changes the first matrix width, fan-in and initialization as well as the
information available to the policy. Item memory can also interact with
the initialization. These are paired recipe comparisons. They cannot
isolate a single causal effect of input information. Removing all listed
factors still leaves the task-specific spatial encoder and PPO choices.

## Execution

For each task use 512 new paired seeds in ascending order beginning
at 10,100,001 + 10,000 × registry index. Each population uses 16
environments per learner, 1,000,000 actual training decisions per
learner, the original seven checkpoints and stochastic evaluation
on 100 held-out episodes per learner at each checkpoint. Evaluate each
condition at initialization and with uniform actions on the same games.
Require all corresponding uniform episode digests to match across
conditions. Training actions and games may diverge between conditions.
Re-use the first 100 seeds in each condition as 100 standalone training
runs, each in its own process. Require exact initial parameter digests
and hyperparameters across arms within a condition. Check every
corresponding non-clock policy field at all seven checkpoints, excluding
only physical slot.

Enumerate tasks in the order above. Enumerate subsets using ascending
bit masks in table order, first factor at bit zero. Shuffle conditions
together with Python Random seed 10100103. Within each, evaluate uniform
then initial, alternating population before or after the 100 standalone
processes starting with population first. Shuffle those standalone seeds
with Random seed 10100201 + 100 × task index + mask. Run one process at
a time, timeout 360 seconds per command, with the original timing
boundaries, uptime checks and optional AppleSMC power meter. Record
all failures and keep all seeds. Pilot the command generator and audit
on three additional seeds per condition at the full budget before this
study, starting at 3,980,001 + 100 × registry index. The pilot must
verify functionality and exact paired data. Learning performance cannot
select or exclude a condition. Report the pilot separately.

## Analysis

* The two primary contrasts compare the model with **all listed factors
  off** against the complete recipe at 100K and 1M. Also show each
  intermediate condition, including the version with state features
  retained and all explicit actor initializers off. Compare each trained
  model to its own initialization and uniform baseline. Report actual
  success, return, zero-win policies, worst-decile performance and
  individual target attainment. Report the unmodified absolute goals.
* For condition comparisons, pair all 512 training seeds and resample
  paired policies, never individual games. Use 20,000 resamples and
  percentile 95% intervals, NumPy PCG64 seed 10300103 + 10 × task
  index + budget index (0 for 100K, 1 for 1M). Apply the same resampled
  indices to each contrast in that task and budget. Use the registered
  lower bounds of 0.98 for the mean return ratio and −2 percentage
  points for the difference of mean success. The reference must have
  positive mean return in every resample. Both conditions must also
  meet their task's success gate and beat uniform return. Intervals
  are pointwise and descriptive, with no joint superiority claim.
* For the 100 standalone checks in each condition use the original
  [paired analysis](../learner_stats.py), including its seed and
  absolute criteria. Report conditions with identical but inadequate
  learning as misses. These 2,000 pairs are separate from the original
  8,192 pairs. Do not count repeated conditions as fresh training seeds.
* Report the single population timing per cell, including complete
  training, evaluation and process time, as descriptive measurements.
  No inference about speed from correlated policy timings. Release
  the full audit with optimizer counts, distribution statistics and
  per-checkpoint entropy, gradient norms, timing and power coverage.
