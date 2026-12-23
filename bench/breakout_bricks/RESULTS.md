# Mini Breakout: testing only the bricks the ball can reach

**Training got 4.8% faster and the game did not change.** 52.65M to 55.10M steps per second on a base M4 Mac mini,
over 30 fresh seeds per build. The new build was faster at all 30 seeds, and the final scores match.

**This is our own Mini Breakout, not PufferLib's**, so these numbers can't be compared with PufferLib's. It has 37
inputs and 32 bricks. PufferLib's Breakout has 118 inputs. On PufferLib's game, our
[matched study](https://github.com/New1Direction/metalpuffer/blob/bench/pufferlib-parity/bench/cross-platform/RESULTS.md)
measured 77.70M steps per second for PufferLib on an RTX 5090 and 5.61M for MetalPuffer on this M4.

The rules were [written](PLAN.md) and pushed before the first study run. All four passed. A separate AI reviewer then
rechecked the numbers from the raw logs, and its fixes to the scripts are in the plan under Amendments. The runs and rules did not change.

| Build | Median steps/s | Slowest to fastest | Training time | Mean score | Lowest score |
|---|---:|---:|---:|---:|---:|
| Before | 52.65M | 50.92M to 53.14M | 4.56 s | 20.35 | 19.69 |
| **After** | **55.10M** | 54.04M to 55.73M | 4.36 s | 20.36 | 20.00 |
| Before, second copy | 52.67M | 50.88M to 53.11M | 4.56 s | 20.32 | 19.62 |

| Rule, fixed in advance | Result | Mean over 30 seeds (95% interval) |
|---|---|---|
| Speed: the interval starts at 1.02 or more | pass | 1.0477 (1.0443 to 1.0530) |
| Noise: identical code stays within 0.5% of 1.00 | pass | 0.9995 (0.9957 to 1.0042) |
| Score: the interval starts above -0.5 | pass | +0.011 (-0.026 to +0.052) |
| Target: at most 3 fewer runs score 19 or more | pass | 30/30 before and after |

- **Score.** Out of 37, over 4,096 games per policy, with sampled actions. The old build plays them on the CPU with
  `envs/breakout.h`, which the change does not touch. Untrained policies return about -1. An episode stops after 1,000
  steps, and these policies clear about 20 bricks in that time, so the limit caps the score. Every run passed the target
  of 19, so that rule could not tell the builds apart. The weights check below is the stronger proof.
- **What the clock leaves out.** Steps per second start at the first iteration. Launch to exit, with start-up and a warm
  shader cache, went from 4.79 s to 4.57 s (medians of five). A cold first launch was not measured.
- **Whole chip, not GPU alone.** By default the CPU trains part of every batch on 9 threads.
- **Machine: EXPLORATORY by our own rule.** 747 MB of swap was already in use when the study began. 8 pages moved to or from
  swap during the 11 minutes, and the CPU was at least 90% idle before every seed. Heat was not measured. A rerun
  after a restart, on fresh seeds, is still to do. All of this is one machine.

## What changed

Both Breakout step kernels compared the ball with all 32 bricks, twice per step. The ball can touch at most 2 rows and
2 columns, so they now test only those, with the same hit test and the same order. On the GPU `env_step` went from about
0.76 to 0.46 ms per iteration. Leaving the brick test out altogether gives 0.40 ms, so little is left to gain here.

## Is it the same game?

| Check | Result |
|---|---|
| Old loop against new on the GPU, 16.8M random boards (`--test-bricks`) | 0 differences. It caught all 9 bugs planted during development and 5 more planted by the reviewer |
| Saved weights with `MP_CPU_SHARE=0` | Byte-identical after the full 240M steps, and after 21M with `--fused-env-rollout` |
| GPU against the CPU reference (`--test-env`) | 0 differences. This covers the fp32 kernel only |

## Objections

- **"It's a toy, so the speed means little."** Fair. A small network and a cheap game make steps per second high. That is
  why this change adds no headline to the README. The result here is the paired difference, not the 55M.
- **"The scores differ from seed to seed, so the game changed."** By default the CPU trains a share of each batch, and the
  share follows the clock. A faster game changes the split. With the split fixed the weights are identical.
- **"A few slow runs of the old build could make the gain."** The median ratio is 1.045, the smallest is 1.024, and the
  order rotated from seed to seed.
- **"The README says 49.06M."** That was an older build, 1132756. Changes on main since then account for the rest. Run beside
  main on the same day it gave 47.99M, against 51.34M for main (three runs each).

## Reproduce

```bash
bench/breakout_bricks/study.sh
```

It builds both commits, checks the game, trains and scores 90 policies one at a time, and applies the rules. About 13
minutes on an M4. It uses fresh seeds by default. The first study's rows, learning curves and trainer output are in
[first/](first/).
