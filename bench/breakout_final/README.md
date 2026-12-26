# CPU-only Breakout: 100 paired runs on a base M4

A new recipe that trains on the CPU alone reached a scored Breakout policy in a
median of **282 ms**, against 848 ms for our earlier GPU recipe on the same
seeds. It passed the three rules we set before opening the final seeds. It
failed an older, stricter rule, shown below.

**Rerun the new recipe** with `make reproduce-cpu`. The code is in
[bench/cpu_breakout](../cpu_breakout/README.md). Our [benchmark rules](../../BENCHMARK_RULES.md)
ask for a fresh rerun on the published code before a number goes on the front
page. An earlier rerun missed the [machine conditions](../cpu_breakout/PLAN.md).
This result stays in the study while the [integration check](../reproduce/INTEGRATION.md)
tests training and scoring separately from publication timing.

## Result

Mac mini with a base M4 and 16 GB, macOS 26.5.1, 24 December 2026. The game is
[PufferLib 5.0's Breakout](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b),
where a perfect score is 864. Each policy is scored over 1,024 games.

| 100 paired runs | Earlier GPU recipe | CPU only |
|---|---:|---:|
| Launch to scored policy, median | 848.3 ms | 282.1 ms |
| Launch to scored policy, worst | 1,038.0 ms | 382.6 ms |
| Training part, median | 382.7 ms | 72.1 ms |
| Scoring part, median | 461.1 ms | 207.3 ms |
| Mean score | 853.7 | 853.9 |
| Lowest score | 747.3 | 521.7 |
| Runs at 700 or more | 100 of 100 | 98 of 100 |

| Rule set before the final seeds were opened | Result | |
|---|---:|---|
| 95% upper bound of the new median is under 500 ms | 290.3 ms | pass |
| 95% lower bound of the mean score change is above -20 points | -8.5 points | pass |
| At least 97 of 100 new runs score 700 or more | 98 | pass |

All 200 launches finished, and none was repeated, replaced or left out.
[Every run](runs.csv) is listed.

**The stricter rule it fails.** The study first asked for 100 of 100 runs at 700
or more, and a lower bound of the score change at zero or higher. The new recipe
got 98 and -8.5. We replaced that rule because two equally good recipes would
pass it only about 3% of the time. We chose the new limits after seeing 30
development pairs and before opening any final seed.

**What this shows.** The new recipe is faster by the measured amount, and its
mean score is within 20 points of the earlier one. It does not show that the two
play equally well. Both of the runs under 700 came from the new recipe.

## What is behind the difference

It compares two recipes, not two chips.

- **The new recipe also has a faster scorer.** On 12 other seeds we ran each
  trainer with each scorer. The scorers gave the same games for every policy.

  | Median, launch to scored policy | Earlier scorer | New scorer |
  |---|---:|---:|
  | Earlier trainer | 876 ms | 710 ms |
  | New trainer | 506 ms | 291 ms |

- **It is a smaller job.** The earlier recipe trains a recurrent network with 32
  units for 2.8 million steps in 16-bit numbers. The new one trains a
  feed-forward network with 24 units for 1.3 million steps in 32-bit numbers.
- **It reads 8 of the 118 observations:** the position of the paddle and the
  ball, the ball's speed, the balls used and the score. It never sees the bricks.
  The game and the scorer still provide all 118.
- **It trains on PufferLib's C game.** The earlier recipe trains on a Metal
  version of it. Both are scored on the C game.
- **The settings fit this one game.** We tuned how much each observation counts
  by hand, and the study's journal lists 3,955 short development screens. None
  used a final seed.

## The clock

It starts just before a new trainer process is launched and stops when the scorer
returns. It covers setup, training, saving and exporting the policy, exit, 1,024
games on the CPU, and writing and hashing the game records.

It leaves out compiling. Both programs had been launched before, and the first
launch after a build is slower. We have not measured that for this recipe in a
formal test.

The Mac had been restarted that morning and used no swap before or after the
test. Pairs ran one launch at a time in a random order fixed in advance.
