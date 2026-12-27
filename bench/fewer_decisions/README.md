# FourRooms with fewer decisions

This page records the earlier recipe search and its single locked comparison.
The [integration result](INTEGRATION.md) covers a separate test on fresh seeds. One policy won no games.

The selected recipe uses 400,000 decisions per policy. In the December 26, 2026 test on a base M4 with
16 GB of memory it passed the quality rules with a higher average return and more low-scoring policies.

**The recorded times are exploratory.** Swap was 353 MB with a browser open. The quiet-machine limit is 100 MB.
Both recipes use the relative goal-aware observation and the same final 100 games per seed.
The clock excludes the build, checkpoint writes after the final score and independent replay.

| 10,000 policies in one process, same seeds | Published recipe | New recipe |
|---|---:|---:|
| Decisions per policy | 1,000,000 | 400,000 |
| Launch to last score | 123.8 s | 47.8 s |
| Training | 122.7 s | 46.4 s |
| Mean return | 0.8176 | 0.8200 |
| Games won | 99.94% | 99.95% |
| Policies with 95 or more wins of 100 | 9,999 | 9,990 |
| Weakest policy, wins | 94 | 55 |
| Peak memory of the trainer | 3.28 GB | 3.28 GB |

| Rule, set before the run | Result | |
|---|---:|---|
| At least 9,900 policies win 95 or more | 9,990 | pass |
| Return against the control, lower end of the 95% range, at least 0.98 | 1.0026 | pass |
| Win rate against the control, lower end of the 95% range, at least -2 points | -0.003 | pass |
| Farama's MiniGrid confirms every policy | 10,000 | pass |

Farama replayed all 1,000,000 final games, 19,995,865 decisions, and agreed with each one. That took another 125 seconds and is not in the
times above. All 10,000 policies have their own weights, optimizer state and random streams.

## What it does not show

- **It has more weak policies.** Ten of 10,000 won fewer than 95 games, against one with the published recipe, and the
  weakest won 55. The average is higher and the tail is worse.
- **Only the new recipe was tuned for a short run.** The published recipe might also gain from more tuning at a million
  decisions. This comparison only tests the four stated thresholds.
- **It is one game, tuned on that game.** The policies are told where the goal is, which standard MiniGrid does not do.
- The control is also much faster than the 316 seconds first published for 10,000 policies, because of the faster kernels
  in the historical build.

## How the recipe was found

| Step | Policies | What happened |
|---|---:|---|
| Search 1, 500,000 decisions | 24,576 | 64 settings in six shapes. The best returned 0.820, the published recipe 0.798 |
| Finalists 1 | 5,120 | Three of four qualified, but some policies never learned at all |
| Search 2, 400,000 and 450,000 | 12,288 | 64 settings in a narrower range |
| Finalists 2 | 18,432 | Six of eight qualified under stricter rules |
| Locked test | 20,000 | The table above. It ran once |

**What went wrong with the first finalists.** A few policies almost never reached a goal early on, so they had no reward to learn from. It
happened with a high learning rate combined with a short optimizer memory or little exploration. A longer memory (second Adam beta of 0.995 or more)
and a larger entropy bonus nearly removed it.

| Setting | Published | New |
|---|---:|---:|
| Learning rate | 0.012 | 0.0282003 |
| Entropy bonus | 0.01 | 0.0230978 |
| Clip range | 0.2 | 0.190455 |
| Discount | 0.99 | 0.965014 |
| GAE lambda | 0.95 | 0.966504 |
| Value weight | 0.5 | 0.339144 |
| Gradient limit | 0.5 | 1.41538 |
| Adam betas | 0.9, 0.999 | 0.8, 0.995 |

The rules and both amendments are in [PLAN.md](PLAN.md). Amendment 2 records that we chose the steadier finalist over the one
the plan would have picked. Raw data: [every policy](results/400k-new-recipe-against-1m.csv.gz), [the result](results/locked.json),
[search 1](results/search-1.json), [search 2](results/search-2.json), [finalists 1](results/finalists-1.json),
[finalists 2](results/finalists-2.json).
