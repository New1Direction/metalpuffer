# Reproduce the training checks

| Command | What it runs | Time on a base M4 |
|---|---|---|
| `make reproduce` | PufferLib's Breakout, 30 seeds | About two minutes with building |
| `make reproduce-cpu` | The same game with the [CPU-only trainer](../cpu_breakout/README.md), 30 seeds | About a minute with building |
| `make reproduce-fourrooms` | 2,048 FourRooms policies, 10 launches | About 12 minutes |

You need an Apple silicon Mac with the Xcode Command Line Tools. The commands
use the Python that comes with them. Nothing is downloaded. Close other heavy
programs first, because they slow the result.

The default commands revisit the seed blocks in the original plans. They are
useful for checking behavior. Reusing the seeds cannot provide fresh evidence.
Set `REPRO_SEED` to choose a different block, for example
`make reproduce-cpu REPRO_SEED=500`. See the [verification plan](INTEGRATION.md)
and the [earlier results](BASELINES.md) before interpreting timings.

## What `make reproduce` checks

1. It builds the trainer and the CPU scorer from this checkout.
2. It trains one policy and reports it alone, because the first launch after a
   build is slower.
3. It trains 30 policies on seeds 280001 to 280030, one at a time.
4. A separate CPU program plays 1,024 games with each policy.
5. The original single-process scorer replays the first policy. Every game must
   match. `--crosscheck 30` replays all of them.

It prints `LEARNING REPRODUCED` if at least 27 of the 30 policies average 700 of
864 points or more, the first launch finishes and the original scorer agrees. The
700 is our own target. About 1 in 50 seeds of this recipe has missed it, so a few
misses are normal. A crash or timeout counts as a miss. Your times will differ on
another Mac, so they don't decide the result.

Every game starts from the same position. Only the side each new ball goes varies.
In training, that pattern depends on the game's number and not on the seed. New
seeds change the starting network and the actions it samples.

`make reproduce-fourrooms` needs every launch to win at least 99% of its final
games. It scores the same policies before training too. The trainer does this
scoring itself. [farama.py](farama.py) checks it separately by replaying the final
games of the last launch, 2,048 of the 20,480 policies, in the official Farama
MiniGrid.

Results go to `bench/reproduce/runs/`, which Git ignores. `result.json` has the
machine, commit, memory use and every launch. It has no user or computer names,
but the folders for each seed contain file paths from your Mac.

Try your own seeds with
`python3 bench/reproduce/run.py breakout --seed 500 --runs 5`.

[Plan written before the rerun](PLAN.md) · [Benchmark rules](../../BENCHMARK_RULES.md)
