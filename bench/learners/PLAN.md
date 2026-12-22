# Independent PPO on the base M4

This excerpt preserves the original learning protocol and the final
replication rule. The separate legacy workload baseline is omitted.
Build with `make metalpuffer` on Apple silicon. See the
[measured source versions](experiments/SOURCES.md) for historical builds.

## Commitments before implementation

Use the existing repository, one base Apple M4 with four performance and
six efficiency CPU cores, ten GPU cores and 16 GiB unified memory. No
remote compute. Training and inference are native. Python is only a
reference, benchmark driver and analysis tool.

The original checkout is `b97b089bbee59b11b5aac650b93e522a0a3711f9` on
[MetalPuffer main](https://github.com/New1Direction/metalpuffer/tree/b97b089bbee59b11b5aac650b93e522a0a3711f9).
Sources under study are [NAVIX d69e515](https://github.com/epignatelli/navix/tree/d69e51506e2753d37eadcb46970d55710eeed4f0)
and [Farama MiniGrid 08893df](https://github.com/Farama-Foundation/Minigrid/tree/08893dfd47d358fe3395bd4fd3009bb40694828f).
Use Farama as the primary game specification. Label any differences
from NAVIX. Its outer jitted vmap maps the entire train function over
PRNG keys. Inside, vmap steps the environments of one learner and scan
iterates transitions, optimizer minibatches and updates. An environment
axis alone cannot implement that experiment.

## Counting and independence

One step is one action applied to one game. Neither reset nor padding
earns steps. Report train steps, evaluation steps, gradient samples,
optimizer updates, active environments, learners and complete wall
intervals separately. Include the final partial batch. Keep GPU work
inside the timing boundaries. Measure cold process, compile, setup,
train, evaluation and output separately. Exclude any population transfer
from independent results. Use only new scratch output directories.

Each learner owns a model, optimizer, per-environment streams, hidden
states, experiences, per-learner statistics and independent progress.
Changing or permuting one member must leave unrelated learners identical
by seed. Tests include CPU numerical checks, reset, termination versus
truncation, resume, gradient isolation and all optimizer slots. For the
environment compare the unmodified Python upstream CPU semantics to
native transitions including observations and inventory. Freeze the
settings and controls before final confirmation. Keep failed trials.

## Quality gates

Primary families are Empty-8x8, DoorKey-8x8, FourRooms, KeyCorridor,
DynamicObstacles and SimpleCrossing. Use 16 environments, a standalone
single-learner training sequence and a matched independent population.
No optimization is selected on the confirmation seeds. Development seeds
are below 4,000,000. For task index i in the recorded task registry,
confirmation training seeds start at 4,321,001 + 10,000 i. Use the first
30 paired learners at minimum and the first 100 for the final primary
comparison. Test at 100,000 and 1,000,000 decisions. Evaluate all 512
policies independently at 1M on at least 100 unseen episodes each with
the same stochastic action rule, off the training clock. Evaluation uses
separate randomness and resets. Keep every seed. Report uncertainty over
learners, including the bottom decile, and censored target misses.

Require zero numerical failures. Use paired learner bootstrap percentile
95% intervals with 20,000 replicates and a fixed analysis seed. Both
lower bounds must support non-inferiority. Require a success-rate
difference of at least −0.02 and a mean-return ratio of at least 0.98
when the control return is positive and meaningful. A nonpositive control
is inconclusive for relative return. Also require both arms to reach the
following mean success rates and outperform an untrained random policy
in mean return. These are meaningful absolute targets, including on
sparse-reward and partially observed tasks.

| Tasks | Success gate |
|---|---:|
| Empty (all sizes) | 95% |
| SimpleCrossing, LavaGap | 85% |
| Memory | 80% |
| DoorKey, Unlock, DynamicObstacles, Fetch, RedBlueDoors | 70% |
| FourRooms, MultiRoom | 60% |
| KeyCorridor, PutNear, ObstructedMaze | 50% |

No conclusion about a different accelerator follows from host CPU
measurements. Report the [published A100 result](https://arxiv.org/abs/2407.19396)
as context only. A cross-framework speed ratio needs validated task and
optimizer alignment.

## Confirmation lock

This section and [the recipes](configs/confirm.json) are committed
before the smoke tests and confirmation. The gates above remain the
same. We expand every task to **512 paired learners**. The first 30
and 100 seeds are part of the full sample. No selection among these
prefixes. Each single-learner control is an independent process with
one active policy. Each population is a single launch with 512 active
policies and 8,192 environment instances. Use 16 training worlds per
policy, one minibatch per rollout and at least two epochs, AdamW,
FP32 master parameters and mixed precision. Both arms use the same
kernels, observation mode, initialization, game streams, stochastic
sampling, marks and training budget. No PBT, sweep or dashboard.

Use the same 100 unseen evaluation worlds per policy at 24,576,
49,152, 100,000, 249,504, 500,000, 749,856 and 1,000,000 training
decisions. One action per world per tick. The high evaluation bit in
the game seed separates held-out worlds from training and the policy's
evaluation draws use a separate stream. Episodes end at the native
termination or truncation boundary. Use the arithmetic mean of actual
game rewards with no correction, and the fraction of strictly positive
outcomes for success. A negative reward is a loss. Each policy is also
evaluated **before training**, both under the actual initialization and
with uniform actions. No action mask. The statistical gates apply
separately at 100K and 1M. The 100K result is an intermediate checkpoint
of the 1M schedule. The primary endpoint is final quality at 1M.

The evaluation means, entropy and gradient norm in each policy row use
that learner's own weights, statistics and worlds. The last two fields
describe the last update. Define the worst decile as the lowest
ceil(0.1 n) per-learner measurements for each metric. Report sample
variance. The paired bootstrap resamples training seeds with replacement
in both arms together, using NumPy default_rng at seed
712901 + 100 × task index + zero-based checkpoint index. Use linear
2.5th and 97.5th percentiles. Take the ratio of means for return.
A nonpositive or ill-defined control denominator makes relative quality
inconclusive. Report comparisons with the untrained initialization in
addition to the original requirement to outperform uniform play.
No across-task pooling. Quoted intervals are per task and checkpoint.
If the two executions reproduce identical values, their paired interval
collapses to a point. This says nothing about differences between other
implementations or the uncertainty of the absolute scores.

Define the target as the registered task success gate above. The cohort
crossing is the first evaluated checkpoint with that mean success. Also
record each policy's first success-rate crossing and its final result.
No interpolation. Right-censor unachieved targets at 1M. Since everyone
is observed on the same step grid up to 1M, the cumulative incidence is
the fraction of all policies that have crossed by that mark. Use the
first mark at or above 50% incidence as the median. If never reached,
leave the median unset. Report the synchronized training clock and the
launch-through-reported clock including all evaluations to date.

Use the fixed task permutation and balanced assignment of which arm
starts first in [quality.py](quality.py). A separate smoke test uses
three pairs per task starting at 3,550,001 + 1,000 × task index.
No use of smoke scores for model selection. Never retry or replace
a failed run. The process timeout is 360 s per launch. Retain the
failure record and invalidate the affected trial. Each audit verifies
the exact commands and training and evaluation counts, initial digests,
all per-policy fields except timestamps and physical position, train
and evaluation digests, finite metrics, and run provenance. The
population rate always divides by synchronized training time. Report
exit and verified times separately. PSTR is the local system sensor.
No idle subtraction or missing-endpoint extrapolation. Energy per
successful policy uses the whole population process divided by the
count meeting the gate **at the final checkpoint**.

```bash
python3 bench/learners/quality.py smoke /tmp/mp-smoke --power
python3 bench/learners/audit.py --stage smoke --data /tmp/mp-smoke
python3 bench/learners/quality.py confirm /tmp/mp-confirm --power
python3 bench/learners/audit.py --data /tmp/mp-confirm --strict --json /tmp/mp-audit.json
```

Use fresh locations for every new experiment. The optional PSTR
collector uses the existing `bench/head_to_head/build/power` binary.
The audit and reference tests require NumPy. The production trainer
does not load Python.

## Final check

Once the implementation is selected, rerun the registered population
recipes including all seven checkpoints and 100 evaluations per policy.
Check against the original 57,344 paired records. Report any further
standalone repetitions as replications on the same seeds. Repeated
trials never increase the number of independent seeds. Rerun any
component benchmark affected by a change in inputs before quoting the
new rate. The earlier reporting conventions and gates apply unchanged.
