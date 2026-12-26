# Independent PPO and MiniGrid on the M4

[Paired quality](QUALITY.md) · [Replication](experiments/REPLICATION.md)
· [Scaling](experiments/CAPACITY.md) · [Sustained performance](experiments/SUSTAINED.md)
· [Four slower workloads](finish30/RESULTS.md)
· [Architecture](ARCHITECTURE.md) · [Environment validation](ENVIRONMENTS.md)
· [Protein search](SEARCH.md) · [Dashboard](DASHBOARD.md)
· [NAVIX](navix_compare/README.md) · [Paired 512-policy controls](controls/POPULATION.md)
· [Additional paired seeds](controls/FOLLOWUP.md) · [Evidence guide](EVIDENCE.md)
· [Corrected release and 96 Duel comparisons](POST_PROFILE.md)
· [Duel profiler check](PROFILE.md) · [Upstream citations](REFERENCES.bib) · [Licenses and credits](../../envs/minigrid/NOTICE.md)

Each learner trains a separate model on its own worlds. With 512 learners
and 16 environments apiece, one training run has 8,192 active environments
and 512 optimizers. At a million decisions per learner the batch contains
512 million training decisions. Evaluation runs on separate worlds.

**Raw data for the additional studies is omitted.** See the
[evidence guide](EVIDENCE.md) for the records available here, the
reproduction commands and the scope of each check.

## What the M4 achieved

The study used a base M4 with ten CPU cores, ten GPU cores and 16 GB
of unified memory. Timings include synchronization at the relevant
boundaries. These are three separate experiments with different seeds.

| Question | Result | Scope |
|---|---|---|
| Does batching change learning? | [All 57,344 paired checkpoints matched](QUALITY.md) on weight and evaluation digests and recorded learning statistics. Both budgets passed all 16 task gates. | 8,192 paired training seeds. [Replication](experiments/REPLICATION.md) on the same seeds after optimization. |
| Did 512 policies finish in a minute? | [350 of 350 launches](experiments/SUSTAINED.md) finished through exit within 40.94 s. 270 took under 30 s and 70 under 10 s. Peak footprint was 812 MB. | 179,200 new policies. End-to-end includes seven 100-game evaluations per policy. |
| How far did it scale? | [2,048 policies](experiments/CAPACITY.md) trained on 32,768 concurrent worlds in one process. All 257,922 overlapping checkpoint comparisons matched. The largest footprint was 1.912 GB. | Six tasks, 12 population sizes, three launches per size for each of PPO, simulation and inference. |

The 512-policy quality checks compare **populations** under the
registered conditions. Individual policies still miss their targets.
The original study had 19 misses, 14 with no wins. The sustained
timing runs had 448 misses, including 314 with no wins. RedBlueDoors
accounted for 286 of the 448. A separate [Protein study](reliability/RESULTS.md)
reduced final misses from 117 to 71 in 5,120 new RedBlueDoors pairs,
but missed a 100K quality gate. The original target of one minute is for
the full population to train. It does not require each agent to solve
every evaluation game.

![Repeated training times and memory for all 16 tasks](charts/stability.svg)

### What fits in 30 seconds?

In the sustained series, 12 of 16 tasks finished inside 30 seconds
on every attempt. We [tested the other four separately](finish30/RESULTS.md)
on ten new paired populations per task. Times run through process exit.
Every candidate met the registered quality gates against both its
standalone controls and the earlier workload. This does not imply an
identical learning outcome when the number of PPO passes changes.

| Task | Candidate | Median exit, control → candidate | Worst candidate | Change in mean final return |
|---|---|---:|---:|---:|
| MultiRoom | Faster object lookup, same PPO | 29.172 → 18.234 s | 18.699 s | exact match |
| KeyCorridor | 3 → 2 epochs | 34.421 → 28.490 s | 29.701 s | −0.19% |
| Memory | 4 → 3 → 2 epochs | 38.368 → 28.121 s | 29.949 s | −0.12% |
| Obstructed Maze | 4 → 3 → 2 epochs | 36.463 → 27.332 s | 28.149 s | −1.33% |

The MultiRoom kernel is enabled by default. The three schedules are
opt-in. Overall, 52 of the 20,480 candidate policies missed their task
target, including 15 with no wins. Only 51 ms separated the slowest
Memory launch from the 30-second mark. Conditions matter.

![Paired process times and changes in final return](charts/finish30.svg)

## Run a population

Use the existing macOS build from the repository root on Apple Silicon.
The production binary uses Metal and system frameworks. No Python
environment or server is needed to train. Keep the source tree available
for runtime shader compilation.

```bash
make -j4 metalpuffer
./metalpuffer --minigrid-help
./metalpuffer --env minigrid-empty-8x8 --learners 512 \
  --envs-per-learner 16 --steps-per-learner 1000000 \
  --arch mlp --layers 1 --hidden 16 --fp16 --epochs 2 \
  --horizon 64 --minibatches 1 --seed 17001 \
  --eval-at 100000,1000000 --eval-episodes 100 --jsonl empty.jsonl
```

Append `--dry-run` to inspect planned memory. Use new output names.
The defaults are 16 environments per learner, a two-layer 64-unit FP32
MLP, 64 steps per rollout lane, two PPO epochs, one minibatch and
AdamW. See [the full defaults](../../src/learners/config.hpp).
Use `--learners` for independent training. Existing games with
`--num-policies` continue to use the original co-evolution path.

These examples demonstrate the interface. They retain general defaults,
so their scores can differ substantially from the task-specific study.

```bash
./metalpuffer --env minigrid-doorkey-8x8 --learners 512 \
  --envs-per-learner 16 --steps-per-learner 1000000 \
  --arch mlp --hidden 64 --fp16 --dashboard

./metalpuffer --env minigrid-memory --learners 128 \
  --envs-per-learner 16 --arch mingru --steps-per-learner 1000000

./metalpuffer --env minigrid-fourrooms --learners 256 \
  --parallel-sweep --steps-per-learner 1000000
```

Memory defaults to a partial first-person view. Select `--obs full`,
`first-person`, `rgb` or `rgb-first-person` explicitly for an observation
study. The symbolic encoders are `compact`, `relative` and `objects`.
The RGB trainer pools the rendered pixels by tile. The CPU and GPU
environment APIs also supply unpooled frames. The dashboard can display
the full board even when the policy sees only the partial camera.

### What the example commands actually did

The first three launches used the commands
above with `--jsonl -` added for measurement. The fourth uses the [16-shape
example](SEARCH.md) with JSON on stdout and no checkpoint output.
Each learner trained on a million decisions and played 100 evaluation
games at the end. Rates count training only. Time through exit includes
startup, evaluation and output. Each row describes one launch.

| Example | Policies | Training M/s | Exit (s) | Peak MB | Wins | Mean return | Below target | Zero wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DoorKey with live dashboard | 512 | 11.884 | 43.695 | 761 | 63.49% | 0.60781 | 193 | 134 |
| Memory, two MinGRU blocks | 128 | 1.294 | 99.209 | 1,109 | 74.87% | 0.72941 | 76 | 0 |
| FourRooms sweep | 256 | 6.536 | 40.256 | 732 | 97.64% | 0.77021 | 2 | 0 |
| FourRooms mixed shapes | 256 | 10.894 | 28.779 | 230 | 82.35% | 0.63487 | 61 | 0 |

DoorKey and Memory missed their mean targets of 70% and 80%.
FourRooms has a 60% target. The sweeps include every trial.
The general DoorKey MLP starts without the interaction prior. The
default Memory example uses a wider FP32 model without the study's
explicit history or initial action biases. For the task-specific
results use the exact recipes below.

An operator pause interrupted an earlier demonstration during Memory.
The completed DoorKey launch in that prefix was checked separately
and contributes no launch to the table. To run the four examples on
a Mac with an active graphical session, use the following command.

```bash
D=$(mktemp -d)
python3 bench/learners/tests/examples.py "$D/examples.jsonl.gz" --run
```

## Reproduce a particular learning result

Use [recipe.py](recipe.py) to print a copyable command for any task.
The index is the learner number in the corresponding population.
The printed command includes JSON output on stdout. Redirect it to a
new file. These commands train or evaluate from fresh initialization.

```bash
python3 bench/learners/recipe.py doorkey-8x8
python3 bench/learners/recipe.py doorkey-8x8 --arm single --index 42
python3 bench/learners/recipe.py doorkey-8x8 --arm initial
python3 bench/learners/recipe.py doorkey-8x8 --arm uniform
```

For a candidate in the separate 30-second study use
`python3 bench/learners/recipe.py memory --finish30-block 0`. Choose
blocks 0 to 9 for any of the four tasks above. Block 0 also has
standalone controls. The command includes that block's seeds,
checkpoint boundaries and optional epoch schedule.

The [registered recipes](configs/confirm.json) differ by task. DoorKey,
KeyCorridor, RedBlueDoors and ObstructedMaze initialize a few trainable
channels using visible interaction features. KeyCorridor and the maze
also carry an estimate of held items based on public inputs. Memory
uses MinGRU with a record of seen objects. Memory and the maze initialize
action biases. See [the architecture notes](ARCHITECTURE.md) before
comparing these policies with a generic MLP or an unassisted recurrent
model. The untrained controls measure how much those choices do alone.

The [feature-removal study](ablations/RESULTS.md) shows the scale of
the effect. With the full DoorKey recipe, even the starting model
won 74.81% of games. On KeyCorridor, removing interaction initialization
and item memory reduced the 1M win rate from 99.97% to 0.26%. On
Obstructed Maze, [zeroing the seven initial action biases](ablations/BIAS.md)
reduced wins from 99.78% to 82.55% with inventory features enabled.
The environment and rewards remained fixed throughout these comparisons.

`--eval-at` **affects the training schedule**. If a checkpoint falls
inside a rollout, PPO uses the actual shorter rollout. Use all seven
registered marks to reproduce the study. The 100K measurement is a
checkpoint of a 1M schedule. Setting a total budget of 100K also
changes the learning-rate schedule.

## Save, resume and inspect

```bash
D=$(mktemp -d)
common=(--env minigrid-fourrooms --learners 8 --seed 9001
        --steps-per-learner 1000000 --hidden 32 --fp16)
./metalpuffer "${common[@]}" --stop-at 100000 --save-dir "$D/early"
./metalpuffer "${common[@]}" --resume-dir "$D/early" --save-dir "$D/final"
./metalpuffer "${common[@]}" --resume-dir "$D/final" --mode eval \
  --trace-eval --jsonl "$D/games.jsonl"
./metalpuffer "${common[@]}" --eval-at 100000,1000000 --save-dir "$D/whole"
diff -qr "$D/final" "$D/whole"
```

Use Bash for the array above. Keep the original total budget, seed,
shape and hyperparameters for each resumed learner. Files are keyed by
seed. Try `--seeds 51,103,23` with `--learners 3` to control ordering,
or supply a row per learner with [a hyperparameter file](SEARCH.md).
Checkpoints are native training snapshots for the same build and
architecture. They do not change the existing deployment format.

Use `--trace-eval` for a standalone evaluation with `--jsonl`. Each
`game` line includes the learner's training seed, evaluation lane,
64-bit reset seed as hex, action digits in execution order, terminal
pose and inventory, boundary flags and exact FP32 reward. Game traces
never feed training. The [external replay](GAMES.md) checks the effect
of those decisions in unmodified Farama MiniGrid. The [separate CPU
evaluation](PRECISION.md) starts from the exported parameters and makes
its own decisions using Gym observations.

## Interpretation and replication

* Each JSONL `policy` record gives the seed, training decisions, update
  count, weight and episode digests, evaluation, losses, entropy and
  gradient norm. The `summary` includes training seconds, training SPS,
  evaluation seconds and total internal wall time. The Python harness
  also times the whole process. See [the accounting rules](PLAN.md).
* `--profile` isolates GPU stages. `--mode env` and `--mode inference`
  are separate component experiments. Report training rates from
  `--mode train`. Use [the performance protocol](PERFORMANCE_PLAN.md)
  for fresh runs and compatibility checks against the original binary.
* The [quality protocol](PLAN.md) and [NAVIX protocol](navix_compare/PLAN.md)
  define different controls. Do not divide rates from different
  environments, hardware backends, architectures or evaluation schedules.
  Population search, weight transfer and dashboard overhead are excluded
  from the quality study.

## What the NAVIX comparison establishes

The learning study above compares MetalPuffer against single-learner
MetalPuffer. The [cross-library comparison](controls/POPULATION.md)
asks a different question. The same M4 runs MetalPuffer on its GPU and
pinned NAVIX PPO on CPU JAX. For matched games, JAX calls a host
implementation of the same Farama environments. Both sides use a shared
FP32 model design, 16 environments per learner, 100 held-out games per
export, and the same CPU evaluator. The two libraries draw different
actions during training. The [original partial-view control](navix_compare/RESULTS.md)
uses different observations. [Stock NAVIX games](navix_compare/README.md#why-the-stock-games-are-separate)
have different semantics.

With the matched full-board model, both paths cleared the mean success
target on two of six tasks at 100K and six of six at 1M. At 1M, four
tasks passed the paired return and success criteria in both directions
on 512 paired seeds. For the two tasks that were uncertain in the
MetalPuffer-to-NAVIX direction we [fixed larger samples](controls/FOLLOWUP_PLAN.md)
and ran [a separate experiment](controls/FOLLOWUP.md). The table shows
only the new seeds. Each interval uses 20,000 paired resamples.

| Task | Pairs | Metal wins | JAX wins | Metal − JAX in points, 95% CI | Metal / JAX mean return, 95% CI |
|---|---:|---:|---:|---:|---:|
| DoorKey | 6,144 | 84.91% | 85.26% | −0.357 [−1.476, 0.774] | 0.9956 [0.9823, 1.0092] |
| KeyCorridor | 2,048 | 85.95% | 85.94% | +0.008 [−0.986, 1.004] | 0.9996 [0.9879, 1.0115] |

Both follow-up comparisons passed in both directions at the original
margins of two percentage points for wins and 2% for mean return.
Reliability varied substantially. On DoorKey the untrained model with
the interaction prior won 75.24% of games. After training, 664 Metal
and 633 JAX policies each lost every held-out game. These results apply to
this recipe. They do not establish relative GPU performance.

## Evidence and limitations

* [Environment replay](GAMES.md) applies the recorded actions in unmodified
  Farama MiniGrid. [Independent inference](PRECISION.md) starts from the
  8,192 trained models and samples its own actions. Every win indicator
  agreed. Two [sampled action sequences](THRESHOLDS.md) differed, with
  one change in terminal reward.
* [Initialization and state controls](ablations/RESULTS.md) disable each
  combination of interaction initialization, action biases and optional
  features. [The epoch experiment](epochs/RESULTS.md) tests the cost and
  quality effects of doing fewer late PPO passes. [Repeated process
  pairs](epochs/REPEAT.md) test three schedules against 30 seconds.
  These separate studies preserve the original results.
* [Live rendering](LIVE.md) added a median 5.15% to training time in
  eight full-budget pairs. One pair overlapped [background Git
  activity](DASHBOARD.md#measured-cost). All recorded learning
  statistics and weight and episode digests matched.
* [First scaling campaign](PERFORMANCE.md), [development trials](EXPERIMENTS.md)
  and [kernel comparisons](experiments/README.md) report earlier revisions.
  [Source checks](EVIDENCE.md) identify the available engine inputs.
  [Regression checks](REGRESSIONS.md) compare existing workloads against
  the original checkout.

## Original trainer checks

The [fresh release comparison](REGRESSIONS.md) used 48 pairs each of
Squared and Duel Arena and 30 pairs of upstream Breakout. Relative to
the original checkout, median total SPS changed by +0.04% on Squared
and −1.03% on Duel. Both median logged returns met the original
thresholds. Breakout scored 855.14 on average, with all 30 pairs
matching on trained policy bytes and compressed episode files. Launch
through CPU verification took a median 0.872 s before and 0.861 s after.

Median Duel training Elo was 84 points lower in the feature arm.
With [identical device and CPU assignments](REGRESSIONS.md#duel-arena-with-fixed-assignments),
all 109,872 iterations agreed on learning statistics and Elo, and
the 48 pairs produced identical checkpoints. Separately, we
[registered direct play](strength/PLAN.md) with the original stochastic
referee to compare strength across evolving leagues. The [2,048
new pairs](strength/RESULTS.md) scored 50.067% for the feature. The
adjusted 95% interval on the point difference was −0.842 to +1.111
percentage points. The lower bound met the −2 point limit.

In that follow-up, median training return was **lower**, 0.054 versus
0.061. The [descriptive interval](strength/SIGNALS.md) on the change
was −0.0180 to +0.0045. The two experiments retain their own outcomes.
Elo changes within the independent leagues explained little of the
ordering in direct play (Spearman correlation 0.040).

### Latest release comparison

The [second set of 126 pairs](POST_PROFILE.md) repeated the same
workloads on the corrected executable. It included the original
profiler's elapsed span in the diagnosis and used no profiler for
timing. Both throughput comparisons cleared the 2% limit. Median
Duel final return fell from 0.0325 to 0.0305. This **missed the
no-decrease requirement** even though the mean increased. The
fixed-assignment results test reproducible execution under the same
work split. They cannot establish relative strength during adaptive
training. The earlier direct-play result applies to its original build.

The owner cancelled the corrected build's planned 2,048-pair direct
study before setup when all [96 fixed comparisons](POST_PROFILE.md#fixed-duel-assignments)
matched. The completed 2,048-pair study above used the previous build.

### Checking the clocks

A negative control caught an error in the measurement audit. An old
process record could switch to the later timing rules by adding a clock
field. The audit now checks the expected clock schema for the entire
study. The three original source fingerprints require single-clock
records. The replication requires both clocks. The [negative tests](tests/statistics_checks.py)
include missing, inserted and inconsistent timestamps.

## Checks you can run

The [quick start](README.md) and the [environment setup](ENVIRONMENTS.md)
cover the native build and pinned Farama checkout. Python tools are for
measurement, independent testing and analysis. The trainer has no Python
dependency.

```bash
B=bench/learners
python3 "$B/tests/recipes.py"
python3 "$B/experiments/rebuild.py"
python3 "$B/tests/statistics_checks.py"
python3 "$B/audit.py" --strict
python3 "$B/audit.py" --strict --data "$B/raw/replication"
python3 "$B/controls/check_population.py"
python3 "$B/controls/check_followup.py"
```

The study audits need Python 3.13 with NumPy. The kernel reconstruction
also needs the historical commits in Git. All commands above work without
an Apple GPU. A passing result covers the supplied data and specified
checks. See the [evidence guide](EVIDENCE.md) for omitted measurements.
To reproduce the native checks with a Mac, set `MINIGRID_ROOT` to the
pinned Farama checkout and `GRID_PYTHON` to the Python environment
listed in the [environment guide](ENVIRONMENTS.md). Then run
`bash bench/learners/check.sh` with the repository root as the working
directory.

The [NAVIX comparison](navix_compare/README.md) uses a separate
environment. The comparison in [the full-board procedure](controls/REPRODUCE.md)
keeps both paths on the same M4. CPU JAX results should be interpreted
in that setting.
