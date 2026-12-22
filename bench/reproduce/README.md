# Reproduce the README numbers

| Command | What it runs | Time on a base M4 |
|---|---|---|
| `make reproduce` | PufferLib's Breakout, 30 seeds | About two minutes with building |
| `make reproduce-fourrooms` | 2,048 FourRooms policies, 10 launches | About 12 minutes |

You need an Apple silicon Mac with the Xcode Command Line Tools. The commands
use the Python that comes with them. Nothing is downloaded. Close other heavy
programs first, because they slow the result.

## What `make reproduce` checks

1. It builds the trainer and the CPU scorer from this checkout.
2. It trains one policy and reports it alone, because the first launch after a
   build is slower.
3. It trains 30 policies on seeds 280001 to 280030, one at a time.
4. A separate CPU program plays 1,024 games with each policy.
5. The original single-process scorer replays the first policy. Every game must
   match. `--crosscheck 30` replays all of them.

It prints `REPRODUCED` only if every policy averages at least 700 of 864 points.
A crash or timeout counts as a failure. Your times will differ on another Mac, so
they don't decide the result.

`make reproduce-fourrooms` needs every launch to win at least 99% of its final
games. The trainer scores these itself. [farama.py](farama.py) checks them
separately by replaying the recorded games in the official Farama MiniGrid.

Results go to `bench/reproduce/runs/`, which Git ignores. `result.json` has the
machine, commit, memory use and every launch. It has no user or computer names,
but the folders for each seed contain file paths from your Mac.

Try your own seeds with
`python3 bench/reproduce/run.py breakout --seed 500 --runs 5`.

[Plan written before the rerun](PLAN.md) · [Benchmark rules](../../BENCHMARK_RULES.md)
