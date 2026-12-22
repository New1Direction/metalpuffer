# Paired MiniGrid learning on Apple M4

**16/16 tasks passed at 1M and 16/16 at 100K.** The comparison matches 512 independent one-policy processes per task against one 512-policy process. All 57,344 paired checkpoint records agreed on the recorded learning statistics, weight digest and evaluation digest. The comparison excludes physical slot and clock fields. No numerical failures were recorded.

The experiment comprises 8,192 pairs of training seeds. Every policy saw 16 training environments and 100 separate held-out games at each of seven checkpoints. The last population evaluation used 819,200 games across the 16 tasks. The 100K check is part of a 1M learning-rate schedule. Each run started with a fresh process on a previously used system.

All pre-registered gates passed. Individual policies can still fail.

At 1M, 19 of 8,192 policies missed their task target, including 14 without a single win. These policies also had the same outcome when trained alone. All policies enter the statistics.

[Plan](PLAN.md) · [Recipes](configs/confirm.json) · [Analysis](audit.py) · [Raw runs](raw/confirm) · [Per-seed records and controls](#reproduction)

![Success, returns and wall times by task](charts/quality.svg)

## Headline comparisons

Each task link opens its compressed JSON Lines evidence. Success is the mean of independent per-policy win fractions. The last two columns count individual policies meeting the task target and policies with zero wins at 1M. A task passes only when both arms reach the mean success target and beat uniform return, and both paired confidence bounds support non-inferiority.

| Task | Target | 100K success | 100K gate | 1M success | Wins / 51,200 | 1M gate | Meet / 512 | Zero wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Empty 5](raw/confirm/empty-5x5.jsonl.gz) | 95.00% | 100.00% | pass | 100.00% | 51,200 | pass | 512 | 0 |
| [Empty 8](raw/confirm/empty-8x8.jsonl.gz) | 95.00% | 100.00% | pass | 100.00% | 51,200 | pass | 512 | 0 |
| [Empty 16](raw/confirm/empty-16x16.jsonl.gz) | 95.00% | 98.83% | pass | 99.80% | 51,100 | pass | 511 | 1 |
| [DoorKey](raw/confirm/doorkey-8x8.jsonl.gz) | 70.00% | 99.54% | pass | 100.00% | 51,200 | pass | 512 | 0 |
| [FourRooms](raw/confirm/fourrooms.jsonl.gz) | 60.00% | 72.61% | pass | 99.95% | 51,172 | pass | 512 | 0 |
| [KeyCorridor](raw/confirm/keycorridor.jsonl.gz) | 50.00% | 87.62% | pass | 99.96% | 51,181 | pass | 512 | 0 |
| [SimpleCrossing](raw/confirm/simplecrossing.jsonl.gz) | 85.00% | 93.09% | pass | 99.39% | 50,887 | pass | 509 | 3 |
| [LavaGap](raw/confirm/lavagap.jsonl.gz) | 85.00% | 98.81% | pass | 99.85% | 51,121 | pass | 511 | 0 |
| [Dynamic Obstacles](raw/confirm/dynamicobstacles.jsonl.gz) | 70.00% | 96.37% | pass | 99.998% | 51,199 | pass | 512 | 0 |
| [MultiRoom](raw/confirm/multiroom.jsonl.gz) | 60.00% | 98.42% | pass | 99.80% | 51,097 | pass | 511 | 1 |
| [Memory](raw/confirm/memory.jsonl.gz) | 80.00% | 82.04% | pass | 99.80% | 51,100 | pass | 510 | 0 |
| [Unlock](raw/confirm/unlock.jsonl.gz) | 70.00% | 99.73% | pass | 100.00% | 51,200 | pass | 512 | 0 |
| [Fetch](raw/confirm/fetch.jsonl.gz) | 70.00% | 95.47% | pass | 99.70% | 51,047 | pass | 512 | 0 |
| [PutNear](raw/confirm/putnear.jsonl.gz) | 50.00% | 87.37% | pass | 99.52% | 50,955 | pass | 512 | 0 |
| [RedBlueDoors](raw/confirm/redbluedoors.jsonl.gz) | 70.00% | 85.64% | pass | 97.86% | 50,106 | pass | 501 | 9 |
| [Obstructed Maze](raw/confirm/obstructedmaze.jsonl.gz) | 50.00% | 55.13% | pass | 99.80% | 51,100 | pass | 512 | 0 |

## Confidence intervals

Each interval uses 20,000 paired bootstrap resamples of training seeds. Columns for the absolute metrics show population means and their 95% intervals. The last two columns compare population to standalone. Required lower bounds are 0.98 for the ratio of mean returns and −2 percentage points for the difference in mean success. A collapsed paired interval follows from equal measurements on the paired seeds. It does not establish equality for other engines or untested settings. Absolute intervals quantify sampling uncertainty across learners.

### 100K

| Task | Mean return | Return CI | Mean success | Success CI (%) | Return ratio CI | Success Δ CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 0.9550 | [0.955, 0.955] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Empty 8 | 0.9610 | [0.961, 0.961] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Empty 16 | 0.9645 | [0.955, 0.972] | 98.83% | [97.852, 99.609] | [1.000, 1.000] | [0.00, 0.00] |
| DoorKey | 0.9658 | [0.960, 0.970] | 99.54% | [98.984, 99.916] | [1.000, 1.000] | [0.00, 0.00] |
| FourRooms | 0.5416 | [0.533, 0.551] | 72.61% | [71.393, 73.840] | [1.000, 1.000] | [0.00, 0.00] |
| KeyCorridor | 0.7233 | [0.714, 0.732] | 87.62% | [86.682, 88.477] | [1.000, 1.000] | [0.00, 0.00] |
| SimpleCrossing | 0.8458 | [0.835, 0.856] | 93.09% | [92.035, 94.051] | [1.000, 1.000] | [0.00, 0.00] |
| LavaGap | 0.9368 | [0.928, 0.944] | 98.81% | [97.926, 99.586] | [1.000, 1.000] | [0.00, 0.00] |
| Dynamic Obstacles | 0.9032 | [0.887, 0.918] | 96.37% | [94.635, 97.908] | [1.000, 1.000] | [0.00, 0.00] |
| MultiRoom | 0.8248 | [0.815, 0.833] | 98.42% | [97.262, 99.396] | [1.000, 1.000] | [0.00, 0.00] |
| Memory | 0.7912 | [0.776, 0.806] | 82.04% | [80.533, 83.521] | [1.000, 1.000] | [0.00, 0.00] |
| Unlock | 0.9628 | [0.958, 0.966] | 99.73% | [99.385, 99.980] | [1.000, 1.000] | [0.00, 0.00] |
| Fetch | 0.9326 | [0.931, 0.934] | 95.47% | [95.285, 95.660] | [1.000, 1.000] | [0.00, 0.00] |
| PutNear | 0.6147 | [0.605, 0.624] | 87.37% | [86.338, 88.348] | [1.000, 1.000] | [0.00, 0.00] |
| RedBlueDoors | 0.8378 | [0.812, 0.862] | 85.64% | [83.107, 88.092] | [1.000, 1.000] | [0.00, 0.00] |
| Obstructed Maze | 0.3015 | [0.293, 0.310] | 55.13% | [53.900, 56.381] | [1.000, 1.000] | [0.00, 0.00] |

### 1M

| Task | Mean return | Return CI | Mean success | Success CI (%) | Return ratio CI | Success Δ CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 0.9550 | [0.955, 0.955] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Empty 8 | 0.9613 | [0.961, 0.961] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Empty 16 | 0.9741 | [0.970, 0.976] | 99.80% | [99.414, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| DoorKey | 0.9763 | [0.976, 0.976] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| FourRooms | 0.8176 | [0.816, 0.819] | 99.95% | [99.918, 99.971] | [1.000, 1.000] | [0.00, 0.00] |
| KeyCorridor | 0.9144 | [0.914, 0.915] | 99.96% | [99.945, 99.979] | [1.000, 1.000] | [0.00, 0.00] |
| SimpleCrossing | 0.9477 | [0.940, 0.953] | 99.39% | [98.627, 99.975] | [1.000, 1.000] | [0.00, 0.00] |
| LavaGap | 0.9485 | [0.945, 0.950] | 99.85% | [99.539, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Dynamic Obstacles | 0.9441 | [0.944, 0.944] | 99.998% | [99.994, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| MultiRoom | 0.8399 | [0.836, 0.842] | 99.80% | [99.402, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Memory | 0.9786 | [0.976, 0.980] | 99.80% | [99.545, 99.990] | [1.000, 1.000] | [0.00, 0.00] |
| Unlock | 0.9704 | [0.970, 0.970] | 100.00% | [100.000, 100.000] | [1.000, 1.000] | [0.00, 0.00] |
| Fetch | 0.9800 | [0.979, 0.980] | 99.70% | [99.650, 99.748] | [1.000, 1.000] | [0.00, 0.00] |
| PutNear | 0.7910 | [0.790, 0.792] | 99.52% | [99.453, 99.588] | [1.000, 1.000] | [0.00, 0.00] |
| RedBlueDoors | 0.9666 | [0.953, 0.978] | 97.86% | [96.508, 99.025] | [1.000, 1.000] | [0.00, 0.00] |
| Obstructed Maze | 0.8862 | [0.885, 0.887] | 99.80% | [99.766, 99.842] | [1.000, 1.000] | [0.00, 0.00] |

## Lower tail and controls

The lower decile is the mean of the worst 52 policies for each metric. Variance uses the sample denominator. The first two return columns are fixed uniform actions and the actual initialization, both evaluated before training. Several recipes initialize trainable channels to favor visible interactions. Compare the initial and final scores before attributing gains to PPO. Memory uses first-person observations, a recurrent policy and a record of visible objects. KeyCorridor and Obstructed Maze maintain an estimate of what the agent is carrying. See [the inputs and initialization](ARCHITECTURE.md).

| Task | Uniform | Initial | Final median | Final variance | Low 10% return | Low 10% success | Final entropy | Gradient norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 0.1999 | 0.1997 | 0.9550 | 0.00000 | 0.9550 | 100.00% | 0.0002 | 0.00086 |
| Empty 8 | 0.0844 | 0.0844 | 0.9613 | 0.00000 | 0.9608 | 100.00% | 0.0007 | 0.00199 |
| Empty 16 | 0.0374 | 0.0370 | 0.9763 | 0.00186 | 0.9565 | 98.08% | 0.0039 | 0.00174 |
| DoorKey | 0.0096 | 0.4354 | 0.9764 | 0.00000 | 0.9755 | 100.00% | 0.0113 | 0.05856 |
| FourRooms | 0.0198 | 0.0198 | 0.8191 | 0.00020 | 0.7887 | 99.46% | 0.0521 | 0.08408 |
| KeyCorridor | 0.0009 | 0.0731 | 0.9152 | 0.00002 | 0.9037 | 99.63% | 0.0670 | 0.01211 |
| SimpleCrossing | 0.0191 | 0.0190 | 0.9540 | 0.00533 | 0.8913 | 93.98% | 0.0317 | 0.09135 |
| LavaGap | 0.0108 | 0.0111 | 0.9522 | 0.00110 | 0.9207 | 98.48% | 0.0036 | 0.00294 |
| Dynamic Obstacles | -0.9980 | -0.9980 | 0.9451 | 0.00001 | 0.9370 | 99.98% | 0.0825 | 0.06120 |
| MultiRoom | 0.0086 | 0.0086 | 0.8427 | 0.00150 | 0.8101 | 98.02% | 0.0074 | 0.01763 |
| Memory | 0.1808 | 0.3479 | 0.9812 | 0.00071 | 0.9592 | 98.08% | 0.0124 | 0.01103 |
| Unlock | 0.0229 | 0.0227 | 0.9704 | 0.00000 | 0.9690 | 100.00% | 0.0172 | 0.05991 |
| Fetch | 0.2436 | 0.2432 | 0.9826 | 0.00003 | 0.9681 | 98.60% | 0.2891 | 0.18524 |
| PutNear | 0.0062 | 0.0062 | 0.7918 | 0.00007 | 0.7746 | 97.75% | 0.0438 | 0.09830 |
| RedBlueDoors | 0.0397 | 0.2841 | 0.9878 | 0.02036 | 0.7787 | 78.96% | 0.0511 | 0.04771 |
| Obstructed Maze | 0.0001 | 0.0356 | 0.8870 | 0.00007 | 0.8698 | 98.83% | 0.1857 | 0.01513 |

## Work and time

Each row measures a single synchronized population run, including all epochs and the last partial rollout. M/s counts training decisions once. Updates sum optimizer steps over all policies. Compilation measures the runtime library and pipelines. Evaluation time covers the seven checkpoints. Verified time is from just before launch through the last reported evaluation. Exit also includes output and teardown. The final column sums the training intervals of the 512 one-policy processes in that row.

| Task | Updates | M/s | Per policy/s | Policies/min | Compile ms | Train s | Eval s | Verified s | Exit s | Solo sum s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 1,001,472 | 114.76 | 224141 | 6886 | 4.72 | 4.461 | 0.017 | 4.637 | 4.642 | 234.1 |
| Empty 8 | 1,001,472 | 106.01 | 207045 | 6360 | 10.06 | 4.830 | 0.071 | 5.127 | 5.136 | 240.7 |
| Empty 16 | 2,001,920 | 36.32 | 70933 | 2179 | 3.97 | 14.098 | 0.162 | 14.500 | 14.507 | 506.3 |
| DoorKey | 1,001,472 | 23.65 | 46200 | 1419 | 3.61 | 21.645 | 0.629 | 22.624 | 22.630 | 1035.6 |
| FourRooms | 1,001,472 | 27.36 | 53435 | 1642 | 4.98 | 18.714 | 0.219 | 19.234 | 19.239 | 1189.7 |
| KeyCorridor | 1,502,208 | 12.76 | 24925 | 766 | 2.69 | 40.120 | 0.943 | 41.286 | 41.297 | 1814.8 |
| SimpleCrossing | 2,001,920 | 31.01 | 60559 | 1860 | 2.80 | 16.513 | 0.371 | 17.035 | 17.039 | 857.1 |
| LavaGap | 2,001,920 | 30.05 | 58683 | 1803 | 2.74 | 17.041 | 0.135 | 17.327 | 17.332 | 901.5 |
| Dynamic Obstacles | 2,001,920 | 20.87 | 40765 | 1252 | 2.58 | 24.531 | 0.278 | 25.040 | 25.047 | 1664.9 |
| MultiRoom | 1,001,472 | 17.02 | 33240 | 1021 | 2.70 | 30.084 | 0.072 | 30.309 | 30.314 | 2542.1 |
| Memory | 2,002,944 | 10.93 | 21356 | 656 | 2.81 | 46.826 | 0.231 | 47.204 | 47.210 | 2413.9 |
| Unlock | 2,001,920 | 26.93 | 52598 | 1616 | 3.74 | 19.012 | 0.234 | 19.556 | 19.564 | 1082.2 |
| Fetch | 1,001,472 | 27.53 | 53765 | 1652 | 6.44 | 18.600 | 0.110 | 18.918 | 18.928 | 1123.1 |
| PutNear | 2,001,920 | 25.43 | 49659 | 1526 | 3.49 | 20.137 | 0.080 | 20.424 | 20.433 | 1189.3 |
| RedBlueDoors | 1,001,472 | 24.58 | 48011 | 1475 | 2.69 | 20.829 | 0.728 | 21.742 | 21.746 | 1009.7 |
| Obstructed Maze | 1,003,520 | 12.04 | 23506 | 722 | 2.72 | 42.542 | 1.003 | 43.738 | 43.750 | 1451.2 |

## Target attainment

The cohort target is the first scheduled observation where mean success reaches the task gate. Policy medians instead use each learner’s first crossing. These are discrete checkpoint times with right censoring at 1M. A dash indicates a target or median that was never observed. A policy can later fall below the gate. These timings are descriptive and differ from final quality.

| Task | Cohort steps | Train s | Verified s | Median policy steps | Median verified s | Censored |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 24,576 | 0.110 | 0.202 | 24,576 | 0.202 | 0 |
| Empty 8 | 49,152 | 0.240 | 0.369 | 49,152 | 0.369 | 0 |
| Empty 16 | 49,152 | 0.697 | 0.885 | 24,576 | 0.498 | 1 |
| DoorKey | 24,576 | 0.516 | 0.965 | 24,576 | 0.965 | 0 |
| FourRooms | 100,000 | 1.627 | 1.919 | 100,000 | 1.919 | 0 |
| KeyCorridor | 100,000 | 3.652 | 4.448 | 100,000 | 4.448 | 0 |
| SimpleCrossing | 100,000 | 1.550 | 1.948 | 100,000 | 1.948 | 3 |
| LavaGap | 49,152 | 0.815 | 0.980 | 49,152 | 0.980 | 1 |
| Dynamic Obstacles | 24,576 | 0.585 | 0.709 | 24,576 | 0.709 | 0 |
| MultiRoom | 24,576 | 0.457 | 0.532 | 24,576 | 0.532 | 1 |
| Memory | 100,000 | 4.664 | 4.907 | 100,000 | 4.907 | 2 |
| Unlock | 49,152 | 0.807 | 1.125 | 49,152 | 1.125 | 0 |
| Fetch | 24,576 | 0.413 | 0.495 | 24,576 | 0.495 | 0 |
| PutNear | 100,000 | 1.885 | 2.032 | 100,000 | 2.032 | 0 |
| RedBlueDoors | 100,000 | 2.000 | 2.641 | 100,000 | 2.641 | 11 |
| Obstructed Maze | 100,000 | 4.158 | 4.933 | 100,000 | 4.933 | 0 |

![Learning curves on the step grid](charts/decisions.svg)

![Learning curves against verified process time](charts/wall.svg)

## Memory and power

All sizes are decimal MB. Task physical footprint, process RSS and Metal allocations overlap on unified memory. The per-policy estimate divides peak footprint by 512. PSTR is the local system sensor. Energy has no idle subtraction. The training-only figure uses synchronized training windows. Energy per solved policy divides total launch-through-exit energy by the count of final policies meeting the success gate, charging for failed learners too. Gaps in sensor coverage leave an entry blank.

| Task | Planned MB | Footprint MB | RSS MB | Metal MB | MB per policy | Train W | Train J/M | Process J | J per solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 162.9 | 233.7 | 40.2 | 163.7 | 0.457 | 18.21 | 0.159 | 83.5 | 0.163 |
| Empty 8 | 166.2 | 237.1 | 40.3 | 167.0 | 0.463 | 24.13 | 0.228 | 123.6 | 0.241 |
| Empty 16 | 242.2 | 294.2 | 45.5 | 243.0 | 0.575 | 27.62 | 0.761 | 397.3 | 0.778 |
| DoorKey | 440.2 | 492.4 | 52.1 | 441.2 | 0.962 | 29.90 | 1.264 | 669.2 | 1.307 |
| FourRooms | 345.8 | 398.7 | 45.3 | 347.6 | 0.779 | 24.91 | 0.911 | 479.0 | 0.935 |
| KeyCorridor | 464.8 | 516.9 | 53.7 | 465.9 | 1.010 | 26.83 | 2.103 | 1103.0 | 2.154 |
| SimpleCrossing | 241.0 | 293.8 | 45.4 | 242.8 | 0.574 | 23.49 | 0.758 | 394.1 | 0.774 |
| LavaGap | 241.0 | 293.8 | 45.4 | 242.8 | 0.574 | 23.48 | 0.782 | 404.1 | 0.791 |
| Dynamic Obstacles | 241.0 | 293.8 | 45.4 | 242.8 | 0.574 | 23.52 | 1.127 | 588.8 | 1.150 |
| MultiRoom | 345.8 | 398.7 | 45.3 | 347.6 | 0.779 | 20.32 | 1.194 | 616.2 | 1.206 |
| Memory | 453.5 | 561.2 | 44.4 | 455.3 | 1.096 | 26.65 | 2.437 | 1255.4 | 2.461 |
| Unlock | 241.0 | 293.8 | 45.3 | 242.8 | 0.574 | 24.75 | 0.919 | 479.2 | 0.936 |
| Fetch | 345.8 | 398.8 | 45.4 | 347.6 | 0.779 | 28.86 | 1.048 | 544.4 | 1.063 |
| PutNear | 241.0 | 293.9 | 45.4 | 242.8 | 0.574 | 28.00 | 1.101 | 570.3 | 1.114 |
| RedBlueDoors | 440.2 | 492.3 | 52.1 | 441.2 | 0.962 | 27.00 | 1.098 | 584.0 | 1.166 |
| Obstructed Maze | 758.4 | 810.5 | 53.6 | 759.5 | 1.583 | 28.56 | 2.373 | 1245.5 | 2.433 |

## Reproduction

The study used commit `80308ae7145cd2471c7e7a07daff922cdbbd42f3` and binary SHA-256 `c266edc0aae5df8573b2873938ef073690eabd2abecc4f6261e2ee1595dd41a3`. Use [the plan](PLAN.md) to build and run a fresh study. To check the included evidence, run from the project root with NumPy and Matplotlib installed. To print a specific launch command, use `python3 bench/learners/recipe.py memory` or `python3 bench/learners/recipe.py memory --arm single --index 0`. The optional `--strict` switch makes any missed quality gate a nonzero exit. A data error fails the audit with either setting.

```bash
D=$(mktemp -d)
python3 bench/learners/audit.py --json "$D/report.json"
python3 bench/learners/tables.py "$D/report.json" "$D/QUALITY.md"
python3 bench/learners/figures.py "$D/charts" --quality "$D/report.json"
```

Every process record in the compressed files contains its command. Each `policy` line includes the seed, evaluation aggregate, digest and optimizer statistics. Use `--save-dir` to regenerate snapshots from those commands. The tables include neither development seeds nor population transfers.
