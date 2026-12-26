# Plan: is the smaller brick test really faster, and does it still learn?

Written and committed before any study seed ran. Changes after the first run go under Amendments and need fresh seeds.

**This is our own Mini Breakout, not PufferLib's.** It has 37 inputs, 32 bricks and a 1,000-step limit. A perfect game
returns 37. PufferLib's Breakout has 118 inputs, so no number here can be compared with PufferLib's. The matched
comparison on PufferLib's game is a [separate study](../cross-platform/RESULTS.md).

**Question.** On seeds nobody has used, does testing only the bricks the ball can reach make training faster by at
least 2%, without lowering the final score?

| Item | Choice |
|---|---|
| Builds | `base` is main at c3e2f8f. `new` is bf27710, which changes the brick test in `shaders/envs.metal` and adds a test. `control` is a second copy of `base` |
| Training | Config C in [bench.sh](../bench.sh), unchanged: 240M steps, 8,192 games x 32 steps, one 64-wide hidden layer |
| Seeds | 300001 to 300030, one run per build and seed, no retries for a slow or low-scoring run |
| Order | One run at a time. The three builds rotate places from seed to seed |
| Speed | `Total SPS` as the trainer prints it: all steps over the time from the first iteration. Compiling and start-up are outside this clock, so launch-to-exit time is measured separately, five launches per build |
| Score | Mean return over 4,096 games, sampled actions, one fixed evaluation seed. The scorer is the `base` build on the CPU, which plays `envs/breakout.h`. That file is not part of the change |
| Target | A mean score of at least 19. Untrained policies return about -1 |

**Rule for speed.** Take `new / base` for each seed. The change counts as faster if the lower end of the 95% interval
of the mean ratio is at least 1.02.

**Rule for score.** Take `new - base` for each seed. The change passes if the lower end of the 95% interval of the mean
difference is above -0.5.

**Rule for noise.** `control / base` compares identical code. If its 95% interval excludes 1.00 by more than 0.5%, the
setup favors a place in the order or drifts, and the speed result does not count.

**What would prove us wrong.** Any of the three rules failing, any difference in `--test-bricks` or in the saved weights
with `MP_CPU_SHARE=0`, or fewer passes of the target than `base` by more than three seeds.

**Machine.** CPU idle, swap, memory pressure and thermal state are recorded before each seed, and each seed waits up to
ten minutes for the CPU to be at least 90% idle. The result is marked QUIET only if swap was 0 MB and the CPU was at
least 90% idle before every seed. Otherwise it is EXPLORATORY. Every run is reported either way.

**Already known when this was written.** Three runs per build at seed 42 gave 52.71M and 55.14M (+4.6%). Seed 7 was used
to try the scorer, and seeds 990001 and 990002 to try the whole script (+4.9%). The target of 19 comes from that run and from seeds 42 and 1-11 in [RESULTS.md](../RESULTS.md).

**Why the scores can differ at all.** The game is unchanged, but by default the CPU trains a share of each batch and that
share follows the clock. Faster games change the split, so the same seed takes a different path. With `MP_CPU_SHARE=0`
the split is fixed and the weights must be identical.

## Amendments

**1. 2026-12-23, after the first run, from a separate AI review.** No rule, build or training setting changed. A rerun uses
fresh seeds, 300031 to 300060.

- [bench.sh](../bench.sh) repeats a run when other programs use more than 20% of the GPU, up to four attempts. The plan
  should have said so. It happened in none of the first 90 runs, and the summary now counts such runs.
- The check of saved weights with `MP_CPU_SHARE=0` now covers all 240M steps. It stopped at 60M, where the policy still
  hit few bricks.
- The analysis now stops on a run that reported NaNs, on an interrupted study and on a reused folder, and says when there
  are fewer seeds than planned.
- The thermal check is gone. This Mac never reports the value it looked for, so it could not have failed.
- Launch-to-exit time now includes the control build. It is measured with a warm shader cache.
- The target of 19 turned out too easy to separate the builds: every run passed. The weights check is the stronger proof.
- The link to the PufferLib study was dead and now points to the copy in this repo.
