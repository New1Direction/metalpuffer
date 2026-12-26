# Independent MiniGrid learners on Apple silicon

Run independent PPO policies in one Metal dispatch. Each learner has its own
weights, optimizer state, random streams and checkpoints. The command below
trains four policies on Empty 5×5 with 16 environments per policy.

## Quick start

Run from the repository root on a Mac with Apple silicon and the Xcode
command line tools. The trainer compiles its Metal kernels at runtime.

```sh
make metalpuffer
./metalpuffer --minigrid-help
./metalpuffer --env minigrid-empty-5x5 --learners 4 --seeds 31,32,33,34 \
  --envs-per-learner 16 --steps-per-learner 4096 --eval-episodes 8 --jsonl -
```

The last JSON line should report 16,384 training decisions and zero faults.
Evaluation decisions have a separate counter. This short run checks the
training path. Use `--dry-run` to inspect the configuration before allocating
GPU buffers.

## Release checks and evidence

The [M4 report](M4_RESULTS.md) gives the per-task results, examples,
learning controls and limits. The [four slower tasks](finish30/RESULTS.md)
include the MultiRoom optimization and three optional PPO schedules.
The [profiler note](PROFILE.md) explains a timing defect exposed by a
flaky test. See the [new regression results](POST_PROFILE.md) for the
Duel return miss and the fixed-assignment comparisons.

**The raw data for the additional results is not included.** No new
training logs, checkpoints, game archives or model weights are part of
this change. Existing records on the base branch are unchanged. See
[the evidence guide](EVIDENCE.md) for what can be checked locally,
what requires new measurements and how the historical builds relate
to this source.

The [NAVIX harness](navix_compare/README.md) and
[full-board procedure](controls/REPRODUCE.md) support new runs on
matched game semantics. The [existing offline checks](controls/README.md)
continue to read the included, reduced data.

## Schedule PPO epochs and replay evaluations

To spend more updates on early rollouts, add
`--epochs 3 --epoch-schedule 2048=1` to the quick start. Each learner
uses three epochs for the first 2,048 decisions and one for the remaining
2,048. The summary reports 16,384 training decisions and 32,768 gradient
samples. A change takes effect at the first rollout starting at or beyond
its threshold. It never splits a rollout. Use increasing thresholds below
the per-learner budget and 1–32 epochs per entry.

To inspect individual games, use `--trace-eval` with `--mode eval` and
`--jsonl`. This example prints two games for a uniform random policy.

```sh
./metalpuffer --env minigrid-empty-5x5 --learners 1 --seed 731 \
  --mode eval --random-policy --eval-episodes 2 --trace-eval --jsonl -
```

Each `game` row includes the reset seed, action sequence, reward, final
pose, inventory and end flags. For a trained policy, replace
`--random-policy` with `--resume-dir DIR` and match the training
configuration and seeds. Tracing adds output work, so leave it off
when timing evaluation.

Run these checks after building the trainer. The last two require the
[Farama environment and reference build](ENVIRONMENTS.md). Use the
virtual environment's Python with the upstream checkout on `PYTHONPATH`.

```sh
python3 bench/learners/tests/guardrails.py
python3 bench/learners/tests/fixed.py
python3 bench/learners/tests/epochs.py
python3 bench/learners/tests/sensor.py
python3 bench/learners/tests/trace_eval.py
```

The replay check exercises both random and restored policies across
16 tasks. It compares the recorded games with Farama and checks the
evaluation and weight digests against an untraced run.

## What the checks cover

| Check | Recorded M4 result | Reproduce from the repository root |
| --- | --- | --- |
| Disjoint learner state | [512 exact resumes, 8,192 distinct streams](raw/isolation-512.jsonl) | `python3 bench/learners/tests/population.py` |
| Order and checkpoint perturbations | [511 unaffected peers after each single-learner change](raw/isolation-512.jsonl) | `python3 bench/learners/tests/isolation.py` runs a smaller four-learner check |
| Environment parity | [16 tasks, one million decisions each](raw/parity.jsonl) | Follow [the Farama setup and replay steps](ENVIRONMENTS.md) |
| Policy inputs | [96 symbolic cases](raw/camera.jsonl) and [64 RGB cases](raw/pixels.jsonl) | Run the camera and pixel tests in the same [reference environment](ENVIRONMENTS.md) |

For the mathematical checks, install NumPy in a Python environment and run
`python3 bench/learners/tests/updates.py`. The script compares PPO updates
against a separate double-precision implementation. Run
`python3 bench/learners/tests/search.py` for grouped search, including
standalone replay, halving and population-based training.

## Learning and replication

The [original study](QUALITY.md) and [optimized run](experiments/REPLICATION.md)
used the same 512 seeds per task. Read the [protocol](PLAN.md) for the
thresholds and confidence intervals. The [source notes](experiments/SOURCES.md)
identify the measured builds. The two sets of compressed records are
included so you can check the results with Python and NumPy on a CPU.
Trained weights are omitted.

See [trainer design](ARCHITECTURE.md), [parallel search](SEARCH.md) and
[implementation credits and licenses](../../envs/minigrid/NOTICE.md).

## Scaling to 2,048 policies

The [scaling report](experiments/CAPACITY.md) covers 12 population sizes
on six tasks. It separates PPO training from environment stepping and
fixed-input inference. The [audit instructions](experiments/CAPACITY.md#check-the-archived-runs)
reproduce the tables from the compressed records without a GPU.

## Follow-up experiments

These studies used the [replication build](experiments/SOURCES.md) on a
base M4. The [earlier timing study](experiments/STABILITY.md) provides
the baseline. Each follow-up includes its protocol, compressed logs and
Python commands for checking the results on a CPU with NumPy. The
original [training recipes](configs/confirm.json) are unchanged.

| Study | What the runs showed |
| --- | --- |
| [Initialization and state features](ablations/README.md) | The [20 flag combinations](ablations/RESULTS.md) included two duplicate maze controls. The [explicit zero-bias test](ablations/BIAS.md) reduced final success by 17.23 percentage points with inventory memory enabled. |
| [PPO epoch schedules](epochs/README.md) | Two late passes [missed the Obstructed Maze return threshold](epochs/RESULTS.md). The [repeat](epochs/REPEAT.md) used three late passes on that task. All 30 scheduled runs across three tasks trained in under 30 seconds. Only 3 of 10 maze runs also exited within 30 seconds. |
| [RedBlueDoors reliability](reliability/README.md) | The [selected settings](reliability/SCREEN.md) reduced final misses from 117 to 71 in [5,120 fresh pairs](reliability/RESULTS.md). They failed the quality comparison at 100,000 decisions. |
