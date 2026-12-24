# Repeated 30-second tests on the three slower tasks

The [single-launch comparison](RESULTS.md) supported two late epochs
on Memory and KeyCorridor. On Obstructed Maze the extra speed cost
more than 2% of the original return. That result stands. This new
test adds a third late epoch for the maze. It uses fresh seeds,
repeated process-level timing pairs, and no search.

## Predictions and scope

Hold all [fixed recipe](../configs/confirm.json) options constant
except the number of PPO passes after the first 100K training
decisions. Use the same seven checkpoints and 100 held-out episodes
per policy at each, including the 100K mark. Keep the fixed and
scheduled settings identical up to that mark. Every learner starts
fresh and uses 16 game instances and one million decisions. Use the
same native engine as the first comparison. No dashboard or transfer.

| Task | Fixed | Scheduled | Observed first-study training seconds | Prediction |
|---|---:|---:|---|---|
| Memory | 4 | 4 → 2 | 37.05 → 22.52 | Repeat under 30 s |
| KeyCorridor | 3 | 3 → 2 | 32.60 → 25.65 | Repeat under 30 s |
| Obstructed Maze | 4 | 4 → 3 | 34.64 → 21.91 at two | About 28.3 s at three |

The last estimate interpolates the two existing training times. The
reward effect need not interpolate. Check it directly. Do not alter
the earlier two-pass comparison or use the new runs to retune.
Keep this experiment separate from the fixed-epoch sustained tests.

## Order and controls

Run ten rounds with 512 distinct policies per task per round. The
first seed of task index t in zero-based round j is
14,000,001 + 10,000 × t + 512 × j. Use consecutive seeds within
a population. Run Memory, KeyCorridor, Obstructed Maze in that order.
Evaluate uniform and untrained policies for that block, then run
the two training processes consecutively. Put the scheduled arm
first on KeyCorridor in even rounds and on the other two in odd
rounds. The opposite arm goes first otherwise.

In round zero, also run every scheduled policy alone in a separate
process. Shuffle those 512 seeds with Python Random seed 14002101 + t.
Place the singletons before the timing pair on KeyCorridor and
afterwards on the other tasks. This yields 1,536 one-model processes
and 60 population training processes, plus 60 control evaluations.
Use the [first experiment's](PLAN.md) 360 s timeout, synchronized
timing, dual clock checks, power boundaries, validation and complete
failure recording. Keep every individual outcome and duration.
Preserve all clock and quality failures. Never replace a seed.

## Analysis

* Require all paired initialization records and the three pre-switch
  checkpoints to agree. Require the seven non-clock policy records
  to agree with each single-policy control after excluding slot.
* Compare scheduled vs fixed in **all 5,120 pairs per task** and
  scheduled vs standalone in the first 512 pairs per task. Use the
  same [quality gates](../PLAN.md#quality-gates) and paired 20,000
  resamples with PCG64 seed 14,200,001 + 10 × task index + budget
  index (0 for 100K and 1 for 1M). Both mean win rates must meet
  the absolute task target and both returns must beat uniform. Use
  the lower bounds of two-sided 95% intervals of 0.98 for the ratio
  of mean returns and −2 percentage points for the win difference.
  Report all four checks per task and each separate group's mean
  wins, including every miss. Intervals are pointwise.
* Report medians and full ranges of training, launch to score and
  launch to exit, alongside counts under 60, 30 and 10 seconds. A
  task meets the repeated training milestone only if **all ten**
  runs are strictly under 30 s and all four quality checks pass.
  Assess the other clocks separately. Estimate the median fractional
  training-time reduction with 20,000 resamples of the ten process
  pairs using seed 14,300,001 + task index. Keep paired policies and
  paired processes as distinct sampling units.
