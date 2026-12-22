# Additional NAVIX controls on the M4

These experiments follow the [partial-view comparison](../navix_compare/PLAN.md).
They are separate from the registered population study and the original
comparison. That comparison found weak learning by both engines on
several tasks. Keep the negative results. Test whether a second, matched
design with visible object features learns on the harder problems.
No substitution for the first table, selection on final seeds or search.

## Common full-board policy

Use the same six Farama registrations, independent learner and environment
axes, official PPO pin, action counts, game seeds, CPU evaluation, timing
rules and statistical recipe as the partial-view study. Change the network
and preprocessing identically for both programs. Do not alter NAVIX.
Keep the two 16-learner blocks, separate 100K and 1M schedules, 16 lanes
per learner, horizon 50, two epochs, one full minibatch, gamma 1, lambda
0.95 and the remaining default PPO and Adam parameters of the matched
experiment. Use precisely those differences listed below.

* Use the entire symbolic board with the 176-dimensional object encoder
  and item estimate across both training and independent evaluation.
  Estimate inventory from the public front tile and previous action.
  There is no query of hidden game state.
* Use one 32-unit tanh layer and the same eight padded outputs, in FP32.
  Each task has 5,928 stored parameters including padding. There is no
  distribution over illegal columns.
* Adapt the optimization and initialization choices of the original
  [native study](../configs/confirm.json) to this common shape. Retain
  the following task settings for both sides. Four interaction gains
  initialize **trainable weights** for forward, pickup, drop and toggle
  from visible features as described in [the architecture](../ARCHITECTURE.md).
  Evaluate each initialization before training. No action mask, path
  search or pretrained model. These features and initializations are
  engineering choices. An improvement cannot be attributed to one
  factor without separate ablations.

| Task | LR | Entropy | Value coefficient | Zero value head | Normalize | Interaction gains |
|---|---:|---:|---:|---|---|---|
| Empty 8 | 0.003 | 0.01 | 0.5 | no | yes | none |
| DoorKey | 0.005 | 0.01 | 0.5 | yes | yes | 3.2, 4, 1, 4 |
| FourRooms | 0.012 | 0.01 | 0.5 | yes | yes | none |
| KeyCorridor | 0.0035 | 0 | 0.5 | yes | no | 5, 3, 4, 5 |
| Dynamic Obstacles | 0.008 | 0.10 | 0.05 | no | yes | none |
| SimpleCrossing | 0.006 | 0.01 | 0.5 | yes | yes | none |

Use 6,300,001 + 10,000 × task index + learner number. Diagnostic and pilot
seed bases are 6,250,001 and 6,260,001, with task offsets of 100.
Use the same diagnostic tests at both epochs and the original absolute
error bounds, including exact replay and CDF checks. A failure must
be investigated before timing. Every job and every missed task target
stays visible. Report paired score and win-rate differences and 95%
intervals over the 32 pairs. Report whether the initialization and each
trained cohort reach the original task win-rate target. These supplement
the matched observations. Two consistently poor cohorts do not show
preserved quality.

## Sustained control

Use the **original** compact, partial-view matched workload, alongside
the stock NAVIX workload. For each primary task run 16 learners with
16 worlds and a nominal 1M decisions per learner. Start at seed
6,500,001 + 10,000 × task index. Use a new process per task/engine
series. Warm JAX with one complete training call including compilation,
then time ten consecutive, synchronized training calls with the executable
still live. Every call initializes from the same fresh keys. Check
identical outputs. For Metal run eleven separate CLI processes,
including runtime pipeline setup each time and reinitializing the same
keys. Report first and later launches and cover all work accepted by
each clock. Do not count these repetitions as additional learning seeds.
Do not infer thermal equilibrium solely from the run length.
