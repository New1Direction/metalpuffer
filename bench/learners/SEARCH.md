# Parallel Protein

The existing Protein sweeper and the population driver share selection
code in [protein_selection.hpp](../../src/protein_selection.hpp).
The population driver groups the Cartesian product of widths, depths,
horizons and minibatch counts. It assigns training seeds to those groups
round robin. Each group specializes one Metal pipeline set and runs its
own queue. Chunks from all live queues can be in flight together. The
memory check covers the sum of all groups. The limit is 32 shapes per
invocation. Optimizers and other scalar hyperparameters can differ within
one group.

```bash
./metalpuffer --env minigrid-fourrooms --learners 256 --parallel-sweep \
  --steps-per-learner 1000000 --fp16 --sweep-widths 16,32 \
  --sweep-depths 1,2 --sweep-horizons 32,64 --sweep-minibatches 1,2 \
  --sweep-optimizers adamw,muon --jsonl trials.jsonl --save-dir winners
```

This uses 16 distinct shapes, each with 16 independent policies. See
[the full-budget examples](M4_RESULTS.md#what-the-example-commands-actually-did)
for the measured time and outcomes with and without mixed shapes.
Minibatch size in decisions is environments × horizon / minibatches.
A final partial rollout uses the actual number of decisions. The first
trial retains the scalar defaults. For the others, Protein samples
learning rate and entropy on log scales, PPO clipping on a linear scale,
and one minus discount and one minus GAE lambda on log scales. An
explicit optimizer list cycles within each group. To specify every value
instead, omit that list and use `--hyper-file` with one CSV row per
learner in original trial order. The format has no header.

```text
seed,adamw|muon,decay,normalize,lr,entropy,clip,gamma,lambda,vf,max_norm,weight_decay,beta1,beta2,epsilon,momentum
```

Decay and normalization are 0 or 1. Every row must have a distinct
unsigned 32-bit seed. The `trial` JSON lines report full-precision
hyperparameters, shape group (zero-based index into the config lines),
evaluation and final weight digests. Use the hyperparameters from a
trial and its group settings for standalone replay. The `ranking` line
reports the best observed validation outcome, which is subject to
selection bias. Use fresh seeds for a confirmatory evaluation.

| Strategy | Training and selection | Weight transfer |
|---|---|---|
| `independent` (default) | Each learner completes the entire requested budget. Optional `--eval-at` marks. | None |
| `halving` | The last round reaches the full budget. Earlier cumulative budgets divide by `--eta` with integer flooring. Keep the top ceiling(n / eta) globally by validation return, success, then trial index. | None. Compact surviving states by seed. |
| `evolution` | Each generation receives the full budget. Protein selects hyperparameter parents within shape using the Pareto frontier and UCB. Elitism retains one recipe, other offspring mutate. Every child starts from a new random seed. | None |
| `pbt` | Split the full budget into equal intervals. Within each shape replace the bottom quarter (at least one) from the top quarter, then perturb hyperparameters. | Explicitly copy the model and optimizer, preserve destination RNG and games, reset recurrent carry. |

Multi-round strategies default to three rounds. Use `--rounds N` to
change this. Halving defaults to `--eta 2`. The two population strategies
require two or more learners per shape. Each `lineage` event identifies
the parent, child and whether weights moved. Within a concurrent round
the elapsed time is shared, so Protein assigns equal time cost to its
members. Optimizer dispatch counts and per-policy update counts are
separate. `--save-dir` stores the last active generation or halving
survivors. A saved learner can be evaluated independently with its exact
shape, hyperparameters and full schedule. Search-level resumption is
unsupported.

```bash
python3 bench/learners/tests/search.py
```

The test checks eight shapes, reproduces 18 search trials as standalone
runs including halving survivors and freshly initialized offspring, then
compares PBT with the untouched counterfactual for every learner.

A [second evolution test](CACHE_CHECK.md) compares three generations
on all four tasks that can reuse immutable observation features. It
reproduced a bug where learner reset cleared the precomputed features
without causing the scheduler to rebuild them. After the fix all 48
comparisons with independent uncached processes matched, including
all 16 final checkpoint files.

## Application to individual failures

A [full-budget sweep](reliability/SCREEN.md) ran 32 configurations,
two widths and 512 simultaneous policies. Each configuration trained
on every development seed. The selected alternative reduced 1M
RedBlueDoors misses in [5,120 new paired runs](reliability/RESULTS.md)
but missed the 100K non-inferiority criteria. The original benchmark
recipe is unchanged. The [reproduction commands](reliability/README.md)
include generation of the exact per-learner CSV for any launch.
