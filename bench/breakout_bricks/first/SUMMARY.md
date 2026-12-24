# Results

Made by `analyze.py` from `study.sh`. The rules were fixed in PLAN.md first.

This is our own Mini Breakout, not PufferLib's. The numbers can't be compared with PufferLib's.

2026-12-23, Apple M4, 10 CPU cores, 16 GB, macOS 26.5.1. base and control: c3e2f8f. new: bf27710.

The CPU trains part of every batch on 9 threads (the default), so these are speeds of the whole chip, not of the GPU alone.

| Build | Median steps/s | Slowest to fastest | Training time | Mean score | Lowest score | Training return reaches 19 |
|---|---:|---:|---:|---:|---:|---:|
| base | 52.65M | 50.92M to 53.14M | 4.56 s | 20.35 | 19.69 | 1.35 s (30/30) |
| new | 55.10M | 54.04M to 55.73M | 4.36 s | 20.36 | 20.00 | 1.30 s (30/30) |
| control | 52.67M | 50.88M to 53.11M | 4.56 s | 20.32 | 19.62 | 1.39 s (30/30) |

All 30 planned seeds ran for each build. Runs repeated because other programs used over 20% of the GPU: 0. Scores are out of 37, over 4,096 games each, played by the old build on the CPU. The last column is the median time over the runs that got there, on the training clock. It uses the trainer's own noisy running return, so small gaps between builds mean nothing.

| Rule | Result | Numbers |
|---|---|---|
| Speed | pass | new / base = 1.0477 (95% interval 1.0443 to 1.0530); needs a lower end of at least 1.02 |
| Noise | pass | control / base = 0.9995 (95% interval 0.9957 to 1.0042); identical code |
| Score | pass | new - base = +0.011 (95% interval -0.026 to +0.052); needs a lower end above -0.5 |
| Target | pass | runs scoring at least 19: base 30/30, new 30/30, control 30/30 |

Launch to exit, five launches each, with start-up and a warm shader cache: base 4.79 s (slowest 4.80), new 4.57 s (slowest 4.58).

**EXPLORATORY.** Before each seed: swap in use at most 747 MB, CPU at least 90% idle, memory at least 74% free. Heat was not measured. 8 pages moved to or from swap during the study.
