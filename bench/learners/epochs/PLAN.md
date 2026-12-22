# Can two late PPO epochs preserve quality and save time?

This supplemental study **changes the training workload**. The
[registered experiments](../PLAN.md) remain the primary quality
evidence. The kernel trials, full replication, population scaling and
NAVIX comparisons all retain their original numbers of epochs. Never
combine the rates of different schedules.

## Hypothesis

Three of the original recipes do more than two optimization passes
per rollout. The first 100K decisions are particularly important to
learning on these tasks. Test retaining the initial three passes on
KeyCorridor and four on Memory and Obstructed Maze, then using exactly
two passes on later rollouts. The trigger is a fixed decision count.
It does not read scores, reward, model parameters or other learners.
All decisions and training worlds stay in the experiment. The first
100K policy records must match the constant-epoch controls.

The post-camera Memory profile spends about 80% of training in
optimization and replay. If that portion scales proportionally, two
late passes should save about 36% of overall training time. For the
three-pass KeyCorridor model expect roughly 18%. Test whether each
task can complete 512 million training decisions in 30 s, then report
the actual counts below 60, 30 and 10 seconds for both training and
end-to-end. Include all timing and quality failures.

## One candidate

Use exactly [the registered settings](../configs/confirm.json), one
minibatch per rollout, 16 environments per policy, all seven evaluation
marks and 100 unseen evaluation episodes per model and mark. Fresh
stochastic policies throughout. No change to features, model width,
biases, initialization, game, optimizer or seed mapping. The candidate
adds only `--epoch-schedule 100000=2`. A schedule entry acts on the
first rollout **beginning** at or after that learner's indicated step.
The common 100K evaluation already ends a rollout there. The learning
rate continues to depend on the number of decisions.

Before confirmation run a functional pilot at full budget on 32 new
paired policies per task in both populations. Use seeds starting at
3,833,001 + 1,024 × task index. Require exact pre-switch identity,
correct step and optimizer counts, finite policies, no training faults,
and end-of-training mean success above the absolute task gates in both
arms. Retain any losses in the fixed plan. A failed pilot blocks a
quality claim. No parameter search or substitution of another schedule.

## Confirmation and comparisons

Use 512 fresh paired seeds per task starting at 9,100,001 + 10,000 ×
task index. Compare all of the following on those seeds.

1. Original fixed-epoch recipe with 512 concurrent learners.
2. Scheduled recipe with 512 concurrent learners.
3. Scheduled recipe in 512 separate, shuffled one-policy launches
   with the same weights and training and evaluation streams as arm 2.
4. Initial weights and uniform actions before training.

Run each arm once per task. Use Memory, KeyCorridor, then Obstructed
Maze. Alternate the order of the two populations, beginning with
constant epochs. Run the two untrained controls first. Place the
individual launches after the population pair on the first and last
tasks and before on the second. Shuffle individual launches with
Python Random seed 910107 + task index. Run one process at a time,
with 360 s timeout per command, on the base 16 GiB Apple M4. Keep all
raw records and report each failure. Use both of the
[validated clock brackets](../validate.py) and the existing PSTR monitor.
Include separate setup, training, evaluation, final launch through
score and process time. Record exact gradient samples and optimizer
updates for each schedule. No run-level confidence interval can be
derived by resampling policies sharing one timing.

Use [the original quality criteria](../PLAN.md#quality-gates)
at both 100K and 1M. Evaluate the scheduled batch against its own
sequential controls, and separately against the constant-epoch
population. For each of these comparisons use the same 20,000 paired
policy bootstrap percentile draws with PCG64 seed 9,800,103 + 10 ×
task index + budget index (0 for 100K, 1 for 1M). Require lower
95% bounds of at least 0.98 for the mean return ratio and −2 percentage
points for the success difference. A nonpositive reference return in
any resample makes the relative check inconclusive. Both arms must
reach the same absolute task gate and beat uniform return. Keep
zero-win learners and report the lower decile. Require all non-clock
records to match between arms 2 and 3. Report gates individually.
These data are separate from the locked 8,192-pair experiment.
