# A separate 30-second experiment

Use the four tasks with median launch through exit above 30 seconds
in [the 350-launch study](../experiments/SUSTAINED.md). The end-to-end
medians there were 30.55 s on MultiRoom, 36.91 s on KeyCorridor, 39.78 s
on Memory and 40.11 s on Obstructed Maze. The earlier study, the
[single-switch experiments](../epochs/REPEAT.md) and the
[locked learning comparison](../QUALITY.md) remain unchanged. This
experiment uses fresh pairs, with no search on their scores or times.

## MultiRoom with the original workload

The original 8,192-step profile attributed 45.2% of GPU time to rollout.
There is a reason a short profile may understate the problem. A trained
policy that reaches the goal quickly resets the level more often. On
the 25×25 board, the full-view symbolic path builds an index of visible
objects at the start of each rollout and after every reset. Both the
goal and the door must be present. The current scan considers 625 cells.

A 4×4 room has a 2×2 interior. The common door is on a wall, one or
two positions along that wall in each room. Every accessible interior
position is at most two cells from the door in either coordinate.
The goal is in the second interior. From either interior or the door,
every required object is at most four cells away on each axis.
Intersect a 9×9 window with the board. Visit it in the same row-major
order. Fall back to the regular scan if the expected pair is absent.
This is an index into the original full observation. Leave game state,
camera semantics, object features, the task generator, every PPO pass,
the time limit and all decisions unchanged. Check the bound across
all generated configurations of the pinned N2-S4 geometry.

Test three alternatives against the corrected [cache control](../CACHE_CHECK.md).

| Arm | Change | Hypothesis for training rate |
|---|---|---|
| constant | Supply the existing MiniGrid task descriptor at compile time for this full-view path | +3–8% by removing general branches |
| window | Bound the index search only | +8–20% from less scanning after each reset |
| both | Apply both changes | +10–25% if the effects reinforce each other |

Use the [earlier comparison harness](../experiments/compare.py) and its
development seed formula for one profiling launch at 8,192 decisions
per learner and eight balanced timing repeats at 131,072. Use the
registered MultiRoom model, 512 policies, 16 lanes each, 16 evaluation
games per policy and one final checkpoint. Repeat the profiling and
timing design on the same seeds at one learner. Check every pre- and
post-training signature, complete saved states and diagnostic buffers
on additional shapes. Failure on any correctness comparison disqualifies
that candidate. Require over 3% median paired rate gain and six or
more gains in eight pairs at 512, with no median loss over 2% at one.
Use the largest qualifying 512-learner median paired improvement,
breaking ties in table order. If none qualify, report that and leave
the implementation and the MultiRoom result alone.

## A schedule tied to the original checkpoints

For **every** recipe with more than two epochs, drop one pass at
the checkpoint nearest one quarter of the budget, then another at
half the budget if still above two. The same rule applies to all three
tasks. Each learner uses the full number of passes through decision
249,504, and at least two passes at every rollout. The learning rate
decays linearly with decisions. This rule retains more optimization
while the learning rate is high. It is a new hypothesis about workload
and quality. No retained sample, evaluation result or training metric
selects a schedule or triggers a change within it.

| Task | Fixed passes | Passes in the three periods | Gradient samples per learner |
|---|---:|---|---:|
| KeyCorridor | 3 | 3, 2, 2 | 2,249,504 |
| Memory | 4 | 4, 3, 2 | 2,749,504 |
| Obstructed Maze | 4 | 4, 3, 2 | 2,749,504 |

The gradient sample reductions are 25.02% and 31.26%. Under a continuous
linear decay approximation, the learning-rate-weighted fractions
retained are about 81% and 80%. Adam and clipping prevent this estimate
from certifying learning equivalence. Based on [the GPU profiles](../experiments/SUSTAINED.md#isolated-kernel-costs)
expect approximately 18–22% shorter training on KeyCorridor and 24–28%
on the four-pass tasks. Measure all three clocks. Keep any missed
milestone or loss even when the other tasks improve.

## Fresh paired populations

* Run on the same M4 after all other queued machine checks. Record the
  engine and shader hashes, resource samples and actual arguments.
  Start with the corrected reference source. Build the chosen MultiRoom
  candidate separately. Use its executable for **both** arms where
  testing epochs, and compare that executable to the corrected control
  for MultiRoom. Include MultiRoom only if the screen qualifies.
* Run ten rounds. Use seed blocks of 512 beginning at
  19,000,001 + 10,000 × task index + 512 × round, numbered from zero.
  In each round shuffle the task indices in ascending order using
  Python Random seed 19,020,001 + round. For each task shuffle five
  fixed-first and five candidate-first assignments using seed
  19,030,001 + task index. Run serially. A timing pair must be adjacent.
* For each block run the uniform and initial policies, then the pair.
  Include separate scheduled or candidate single-policy processes for
  every seed of round zero. Shuffle those 512 launches with Python
  Random seed 19,040,001 + task index. Run these after the pair.
  Save failures and timeouts, with a 360 s limit per launch. No retries.
* Start each process from scratch. Use the [registered recipes](../configs/confirm.json),
  16 lanes each, 1,000,000 training decisions per learner and all seven
  checkpoints with 100 separate games per learner per checkpoint.
  Order, lane and seed mapping, observations, stochastic evaluation
  streams, scoring, initialization and features remain unchanged.
  Compare initializations exactly. Require all non-clock measurements
  to agree for single and batched training, and across the paired
  populations through 249,504 decisions. On MultiRoom require exact
  agreement for the entire run. Require zero numerical faults, complete
  step and update accounting and peak process footprint below 8 GB.
* Use the original absolute [success and return requirements](../PLAN.md#quality-gates)
  on both arms. At 100K and 1M require two-sided 95% lower bounds of
  0.98 for the mean return ratio and −2 percentage points for success
  differences. Compare all 5,120 pairs against the reference and the
  first 512 against standalone, separately for each task. Use 20,000
  paired bootstrap draws on policies with PCG64 seed
  19,200,001 + 10 × task index + budget index (0 then 1).
  These intervals are pointwise. Retain and count misses.
* Report all training, launch through final score, and launch through
  exit measurements. A clock passes on a task only when all ten candidate
  launches are strictly below 30 s and all four learning comparisons
  pass. Report under-60 and under-10 counts as well. Use 20,000 paired
  bootstrap resamples of the ten process pairs, seed 19,300,001 + task
  index, for the median fractional training-rate change. To retain a
  MultiRoom kernel change require the correctness and quality checks,
  a lower rate-change bound above zero, median gain over 3% and
  at least eight faster pairs. Report timing misses separately.
  The schedules remain optional workloads regardless of the outcome.
