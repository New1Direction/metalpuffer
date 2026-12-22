# Large matched MiniGrid experiment

This is a separate confirmation with [the matched full-board
setting](PLAN.md). Preserve the partial-view results and the stock
NAVIX measurements, including all misses. No tuning on these new
seeds. The algorithms run on the same base 16 GiB Apple M4. This
measures two complete software paths on one system. The JAX arm uses
its CPU and an explicit host callback to the common game implementation.
The Metal arm uses the built-in GPU. Do not extrapolate either to a
different processor or claim a comparison to a CUDA workload.

## Frozen design

Take task indices 1, 3, 4, 5, 8, 6. For each one train 512 new paired
seeds from 8,500,001 + 10,000 × task index, 16 worlds each, at 100,000
and 1,000,000 decisions per learner. These are two independent training
budgets with their own schedules and the same seed cohort. Do not pool
the two budgets as twice as many seeds. Each engine gets one invocation
per task and budget with all models concurrent, conditional on the memory
check below. Shuffle the twelve task-budget cells with Python Random
seed 850103. Alternate which engine goes first in successive cells.
Always finish a pair before beginning the next one. Never train the
CPU and Metal arms concurrently. Each attempt has a 7,200 s timeout.
Preserve failures. Never discard an attempt based on speed or score.

Use the literal [pinned NAVIX](../navix_compare/PLAN.md) PPO update,
the existing full-board adapter, flat FP32 weights, 176 inputs,
one 32-unit tanh hidden layer, a separate policy/value vector per
learner and 50 decisions per lane per rollout. Use exactly two PPO
epochs, one minibatch and fresh GAE each epoch. The shared bridge
specifies the optimizer parameters and task settings. The ordinary
JAX action draws and Metal draws differ. Model initialization, training
world streams, hidden information and evaluation are paired. No
weight transfer. Measure the initialization and a zero-logit uniform
policy on the same evaluation seeds as contextual controls.

Export every trained model to the common CPU scorer for 100 unseen
episodes per policy. Retain weights and scores. Require the replay
audit, unique trained weight hashes within each job, finite tensors,
step and update totals, both clocks, and the previous gradient and
preprocessing diagnostics. A million decisions is exactly 1,250
rollouts and 2,500 optimizer updates per policy. It is 512,000,000
decisions per population, counted once. Never count resets, epochs or
evaluation as training decisions.

## Memory qualification without a hardware substitution

First lower and compile a matched 512-policy 1M job without running it
and retain the compiler memory analysis. The uncompressed NAVIX logs
alone include a done bit stored as a byte, a 32-bit step counter and a
32-bit reward for every decision, about 4.61 GB. Avoid such large live
outputs on this machine. If compiler buffers exceed 4.0 GB, compare a
logging-only wrapper with the original on separate qualification
seeds. The wrapper may compress completed-rollout logs inside the timed
call. It must delegate every update to the unmodified upstream PPO and
return the identical train state. Never change a sample, score, update
or optimizer to reduce log volume. Use the same log mode at both
budgets and on all tasks.

Require exact exported model, optimizer and final state leaves,
diagnostic arrays, done mask and reward totals by rollout on the small
controls, including every registration. Validate the per-step time and
reset relationships before discarding the lengths. Test compression at
512 policies and a shorter budget before the 1M experiment. Qualification
seeds start at 8,300,001 + 10,000 × task index, distinct from all
confirmation seeds. No tuning of PPO or task settings is allowed. If
the compact path cannot be validated, use the original logging with
smaller groups. If the memory plan still exceeds 4.0 GB, reduce the
number of concurrent policies by powers of two in **both** arms, using
all 512 paired seeds in consecutive blocks. Report actual group sizes.
Keep peak application memory below 8 GB. Stop on severe pressure or
numerical failure and retain the evidence.

## Analysis

Keep the timing boundaries and energy sensor of the previous study.
Report compilation, synchronized training, process duration, CPU
evaluation and time through verified score separately. Include callback
cost and all logging work inside its real boundary. Report process
memory separately from Metal allocations. These are cold processes
on a previously used system. One timing per arm and cell cannot
estimate run-to-run variability. Report observed values, no speed
confidence intervals from resampling learners sharing one timing.
The sustained control is a different workload.

For each budget and task resample 512 pairs of whole policies 20,000
times using PCG64 and seed 8,701,001 + 10 × task index + budget index
(0 for 100K, 1 for 1M). Report two-sided percentile 95% intervals for
the success difference and mean return ratio in both directions.
Keep every failed policy. Use the [original gates](../PLAN.md#quality-gates)
on each task. Both mean win fractions must exceed or equal the absolute
task target and both returns must exceed the uniform control. A
nonpositive control return, including in a bootstrap replicate,
does not support a relative quality claim. A directional non-inferiority
result needs the lower bounds of at least −2 percentage points in
success and 0.98 for the mean return ratio. Otherwise report insufficient
evidence or an absolute miss. These intervals are per comparison.
No global equivalence claim or multiple-testing inference is planned.
