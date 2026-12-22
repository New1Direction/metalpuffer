# Cross-engine controls

This plan is separate from the locked native learning study in
[../PLAN.md](../PLAN.md). It is a software comparison on one M4. The
NAVIX arm uses JAX on CPU here. We have no measurement on an A100.
No GPU speedup or learning non-inferiority claim follows from this
control. Keep failures, diagnostic examples and timing scopes.

## Matching control

Use [NAVIX d69e515](https://github.com/epignatelli/navix/tree/d69e51506e2753d37eadcb46970d55710eeed4f0)
without local source changes. Vmap its complete PPO training function
over learner keys and compile the outer function. Inject the same
Farama environment and shared-trunk architecture via the supported
agent interfaces. The bridge executes on the CPU and has a host crossing
per simulated time step. This inclusion makes throughput specific to
this adapter. In particular it is unsuitable as an estimate for the
accelerator-native NAVIX simulator. Run that stock workload separately.

Use the six primary tasks, with their [Farama versions](../ENVIRONMENTS.md).
Both sides get the same environment keys, immediate reset on done,
reward, no replay of reset steps, 7 by 7 partial symbolic view, direction
and mission arguments, and the same padded 64-float compact input.
Use a two-layer 64-wide tanh MLP, FP32 throughout, joint policy/value
trunk with biased layers, no recurrence. Use the same initial weight bits.
There are 8,840 stored parameters including inactive rows of the padded head.
No transfer between learners. Use 16 environments per learner, 50 steps per
rollout, one full minibatch of 800, two epochs, normalized advantages,
PPO clipping 0.2, entropy 0.01, value weight 0.5, norm clip 0.5,
Adam (0.9, 0.999, epsilon 1e-5), no decay, learning rate 0.0025 linearly
annealed per rollout. GAE lambda 0.95 and gamma 1. Recompute values and
GAE on each epoch. Both sides treat a timeout as done. Do not allow
environment or episode count to multiply the decision budget.

NAVIX uses gamma raised to the episode time and applies an extra 0.5 in
one branch of value clipping. Gamma one and the single full minibatch
per refresh make the differing expressions agree mathematically in
this workload. The Metal gradient norm clamp has a small denominator
guard. Reductions, transcendental math, Adam roundoff and action RNG
are backend-specific. NAVIX permutes the whole minibatch. JAX uses
categorical sampling and Metal uses a Philox CDF. Expect different
trajectories from separate training.

### Checks before timing

1. For every task use two learners, seeds 6,010,001 + 100 × task index
   and its successor. Compare initialization and all observations,
   rewards and termination bits exactly on a complete rollout of the
   recorded Metal actions. Compare the evaluation CDF on the initial
   model and the same random draws. Check exported logits on both sides.
2. Feed the identical rollout, fixed actions and old log probabilities
   into the pinned PPO diagnostic. Compare both full updates with
   refresh, including the final gradient. Maximum absolute tolerances
   are 5e-6 for old log probabilities and values, 1e-5 for GAE and
   targets, 2e-5 for logits and heads, 3e-5 for gradients, 5e-5 for
   parameters, 1e-5 for momentum and 1e-6 for second moments. These
   are the native [float32 reference limits](../tests/updates.py).
   Do not loosen them after testing.
3. Check the exact counts, finiteness and seed ordering of all exports.
   Evaluate all exported policies on one CPU implementation in
   [bridge.cpp](bridge.cpp). Use 100 new independent episodes per
   policy and the same stochastic CDF and evaluation streams. Store
   the episode rewards, end flags and durations along with each model.
   Success means a positive terminal reward. Only one model is used
   per episode. No evaluation results are used for tuning.

### Sampling and timing

Each budget is a separate fresh training run from the same initialization.
Use 100,000 and 1,000,000 decisions per agent. Use seeds 6,100,001 +
10,000 × task index + zero-based learner number. The main comparison
uses 32 paired training seeds per task and budget. Run as two blocks
of 16 independent learners, with a fixed permutation of task/budget
blocks and balanced engine order. The first block also supplies the
keys for exact warm replay checks where available. Pilot runs (seed
base 6,020,001) do not enter this comparison. Measure wall time in a
fresh process. Record compilation, synchronized train, model export,
CPU evaluation and process-through-score separately, with RSS and
PSTR where available. JAX train includes model and environment
initialization by construction. Metal train begins after initialization.
Also report the cost including initialization. Do not equate fresh
process latency on this machine with completely empty driver caches.
Give the mean paired difference interval (20,000 paired resamples,
fixed analysis seed 612701 + task index) and the absolute distribution.
Use the success thresholds in the native plan for descriptive target
attainment only. Timing to a verified target here is only defined at
the end of a complete run. A miss at that budget is censored.

## Stock NAVIX control

Run NAVIX's unmodified environment, default MDP actor-critic and PPO
settings, flattened symbolic observations, 16 environments and 16
independent learners. Give it a nominal 100K or 1M slots per learner
on the same first block of seeds. This is a stock control with no
per-task hyperparameter search. Do not identify it as the published
NAVIX 1M search result. The nominal budget is floored to full
rollouts and deferred autoreset consumes an ignored-action slot on
the next call after a done, including across rollout boundaries.
Subtract those slots except after the final step. Report exact actual
decision counts per learner along with the native slots. Report
on-policy completed episodes as training statistics only. Do not
mix these rewards with the matched CPU evaluation.

## Timing validation amendment

All 60 launches in the original control
completed. Two measurements failed the 1 ms training-duration check.
Four timestamps were already available around the *process*, but the
time check still subtracted readings from different clocks around
*training*. The original analyzer stopped at the first discrepancy.
The updated analyzer collects all failed labels and also exits nonzero
on any such failure. Both affected records stay in the archive.

Before running the complete timing experiment again, record unadjusted
macOS uptime timestamps immediately outside the original training
interval. Require the same 1 ms limit on the two measurements in the
same clock domain. Continue to measure process, through-score and PSTR
intervals with CLOCK_MONOTONIC. The trainer still uses steady_clock.
Report any mixed-clock discrepancies separately. Keep the primary
engine, optimizer, steps, seeds, order, timer boundaries and evaluation
fixed. No optimization or tuning is part of this amendment.

Use the complete new experiment for timing. Re-evaluate all exports
in both campaigns. Compare every trained weight, final episode and
training mask against the initial campaign. Report any disagreement.
Treat duplicated seeds as one observation for statistical analysis.
If the second full sweep has a failed clock check, declare the affected
timing inconclusive. No selective retries.
