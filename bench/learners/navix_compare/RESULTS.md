# NAVIX control experiments on one Apple M4

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

[Design](PLAN.md) · [Reproduction and environment differences](README.md) · Raw records, models and episodes · [Original timing failures and replication](CLOCKS.md) · [Native population study](../QUALITY.md)

MetalPuffer ran on the M4 GPU. Pinned NAVIX ran on the M4 CPU using JAX. The common-environment adapter calls the native CPU reference at every tick. It tests equivalent work under a shared task definition and incurs a host callback. Stock NAVIX is compiled end to end with its own games. Those games are different. Neither result establishes an accelerator speed ratio or reproduces the [published A100 run](https://arxiv.org/abs/2407.19396).

The matched control uses a two-layer, 64-wide FP32 tanh MLP, partial symbolic inputs, 16 environments per learner, full 800-decision minibatches, two PPO epochs and Adam. Neither side uses the task-specific features, biases or interaction priors from the population study. Initial weights and episode keys match. Action RNG and floating-point reductions differ. See [the plan](PLAN.md) for the remaining differences.

## Diagnostic batch

Before timing, the six task fixtures replayed 9,600 decisions using identical initial weights, inputs, recorded actions and old log probabilities. Observations, rewards, episode boundaries and shared-draw CDF choices agreed. The natural rollouts included 170 resets. The checks used a single unpermuted full minibatch to isolate the arithmetic. These diagnostics do not imply identical stochastic training trajectories.

The first diagnostic failed on FourRooms at 5.2974 × 10⁻⁶ for the second value estimate. Our harness called plain Optax Adam. NAVIX uses injected hyperparameters, which affect rounding of the optimizer constants. Matching that call brought the second-epoch maximum there to 3.17 × 10⁻⁷. The action checker also now converts to NumPy before requesting float64. The new checks capture both epochs separately. No tolerance changed.

| Max absolute error | First pass | Second pass | Limit |
|---|---:|---:|---:|
| value | 4.17e-07 | 8.34e-07 | 5e-06 |
| logp | 3.58e-07 | same behavior logp | 5e-06 |
| adv | 4.77e-07 | 6.85e-07 | 1e-05 |
| target | 3.58e-07 | 4.77e-07 | 1e-05 |
| head | 5.96e-07 | 9.95e-07 | 2e-05 |
| gradient | 3.13e-07 | 4.84e-08 | 3e-05 |
| weights | 1.35e-06 | 1.36e-06 | 5e-05 |
| momentum | 1.3e-08 | 1.3e-08 | 1e-05 |
| variance | 2.09e-11 | 1.82e-11 | 1e-06 |

## Common CPU evaluation

Both sides trained from the same initial parameters and the same game streams on each of 32 seeds. Two launches per task and budget each had 16 independent learners. Scores are means of 100 fresh games per policy. The audit re-evaluated all 768 exports and checked all 76,800 episode outcomes. The 100K and 1M budgets are separate training schedules. Deltas are Metal minus JAX with 95% intervals from 20,000 bootstrap samples of seed pairs. Each win-rate interval is in percentage points. Intervals are per task and budget.

Use these scores to assess the matched recipe only. The study did not pre-register a cross-framework non-inferiority claim. A wide interval or poor scores in both arms cannot show preserved quality.

### 100,000 training decisions per learner

| Task | Return Metal | Return JAX | Return Δ [95% CI] | Wins Metal | Wins JAX | Wins Δ pp [95% CI] | Meet gate Metal / JAX |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 0.7331 | 0.8209 | -0.088 [-0.162, -0.023] | 87.47% | 94.31% | -6.84 [-14.50, -1.13] | 26 / 27 |
| DoorKey | 0.0067 | 0.0209 | -0.014 [-0.028, -0.001] | 1.50% | 4.59% | -3.09 [-5.88, -0.50] | 0 / 0 |
| FourRooms | 0.0437 | 0.0500 | -0.006 [-0.014, 0.002] | 7.25% | 8.56% | -1.31 [-2.69, 0.06] | 0 / 0 |
| KeyCorridor | 0.0000 | 0.0003 | -0.000 [-0.001, 0.000] | 0.00% | 0.09% | -0.09 [-0.22, 0.00] | 0 / 0 |
| Dynamic Obstacles | -0.3857 | -0.3406 | -0.045 [-0.197, 0.107] | 6.16% | 5.50% | 0.66 [-4.31, 5.41] | 0 / 0 |
| SimpleCrossing | 0.1240 | 0.0881 | 0.036 [-0.004, 0.074] | 23.75% | 17.56% | 6.19 [-1.00, 13.03] | 0 / 0 |

### 1,000,000 training decisions per learner

| Task | Return Metal | Return JAX | Return Δ [95% CI] | Wins Metal | Wins JAX | Wins Δ pp [95% CI] | Meet gate Metal / JAX |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 0.9301 | 0.9310 | -0.001 [-0.090, 0.089] | 96.88% | 96.88% | 0.00 [-9.38, 9.38] | 31 / 31 |
| DoorKey | 0.0115 | 0.0240 | -0.012 [-0.029, 0.002] | 2.78% | 5.31% | -2.53 [-6.03, 0.69] | 0 / 0 |
| FourRooms | 0.2144 | 0.2221 | -0.008 [-0.025, 0.008] | 28.81% | 31.03% | -2.22 [-5.16, 0.56] | 0 / 0 |
| KeyCorridor | 0.0001 | 0.0004 | -0.000 [-0.001, 0.000] | 0.06% | 0.16% | -0.09 [-0.31, 0.09] | 0 / 0 |
| Dynamic Obstacles | -0.0013 | 0.0262 | -0.027 [-0.086, 0.003] | 0.00% | 4.25% | -4.25 [-11.62, 0.00] | 0 / 1 |
| SimpleCrossing | 0.6508 | 0.5288 | 0.122 [-0.018, 0.265] | 77.81% | 65.44% | 12.38 [-2.87, 28.16] | 17 / 15 |

## Matched workloads on different backends

Each process has 256 concurrent environments. Rates divide total training decisions by the sum of two synchronized training intervals per cell. Times are means per process. M/s is millions of decisions per second. Updates sum independent optimizer steps in one invocation. Policies/minute measures completion of the specified budget on the training clock.

JAX train includes the initialization inside the compiled function. Metal train starts after setup. Launch through training end includes imports, compilation and initialization on both sides. Through score includes export, process exit and the common CPU evaluation. These wall times are for fresh processes on an already used system. Driver and OS caches were uncontrolled.

### 100,000 decisions per learner

| Task | Backend | Decisions | Updates | Train s | M/s | Per learner/s | Policies/min | Launch to train end s | CPU eval s | Through score s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 1,600,000 | 4,000 | 0.481 | 3.324 | 207777 | 1994.7 | 0.510 | 0.260 | 0.794 |
| Empty 8 | JAX + adapter | 1,600,000 | 4,000 | 2.504 | 0.639 | 39943 | 383.5 | 4.952 | 0.176 | 5.400 |
| DoorKey | Metal | 1,600,000 | 4,000 | 0.483 | 3.315 | 207177 | 1988.9 | 0.512 | 2.273 | 2.810 |
| DoorKey | JAX + adapter | 1,600,000 | 4,000 | 2.545 | 0.629 | 39297 | 377.2 | 4.949 | 2.257 | 7.449 |
| FourRooms | Metal | 1,600,000 | 4,000 | 0.498 | 3.211 | 200693 | 1926.7 | 0.530 | 0.413 | 0.971 |
| FourRooms | JAX + adapter | 1,600,000 | 4,000 | 2.606 | 0.614 | 38366 | 368.3 | 5.026 | 0.392 | 5.662 |
| KeyCorridor | Metal | 1,600,000 | 4,000 | 0.494 | 3.239 | 202423 | 1943.3 | 0.524 | 0.999 | 1.548 |
| KeyCorridor | JAX + adapter | 1,600,000 | 4,000 | 2.783 | 0.575 | 35935 | 345.0 | 5.170 | 1.037 | 6.512 |
| Dynamic Obstacles | Metal | 1,600,000 | 4,000 | 0.592 | 2.700 | 168781 | 1620.3 | 0.620 | 0.696 | 1.336 |
| Dynamic Obstacles | JAX + adapter | 1,600,000 | 4,000 | 2.444 | 0.655 | 40920 | 392.8 | 4.661 | 0.804 | 5.762 |
| SimpleCrossing | Metal | 1,600,000 | 4,000 | 0.484 | 3.304 | 206488 | 1982.3 | 0.513 | 1.151 | 1.676 |
| SimpleCrossing | JAX + adapter | 1,600,000 | 4,000 | 2.511 | 0.637 | 39825 | 382.3 | 4.910 | 1.101 | 6.261 |

Time to the task success gate uses the single final CPU check in each block. A dash in either block indicates censoring at that budget. Peak RSS is the larger host process counter, which does not capture the full Metal unified-memory footprint. Do not compare these RSS values as GPU memory. J per solved policy divides combined launch-through-score PSTR energy by the total number reaching the individual gate. This includes the cost of unsuccessful policies. If any sample interval lacks coverage or no policy reaches the gate, this ratio is omitted.

| Task | Backend | Compile s | Exit s | RSS MB | RSS MB per policy | System J | J per solved | Goal | Verified s, blocks 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 0.0033 | 0.531 | 25.9 | 1.62 | 19.8 | 1.52 | 95.00% | 0.738 / — |
| Empty 8 | JAX + adapter | 1.1108 | 5.223 | 554.0 | 34.62 | 112.5 | 8.34 | 95.00% | 5.482 / — |
| DoorKey | Metal | 0.0032 | 0.535 | 25.9 | 1.62 | 52.0 | — | 70.00% | — / — |
| DoorKey | JAX + adapter | 1.0607 | 5.192 | 564.4 | 35.27 | 155.4 | — | 70.00% | — / — |
| FourRooms | Metal | 0.0035 | 0.555 | 26.0 | 1.62 | 23.4 | — | 60.00% | — / — |
| FourRooms | JAX + adapter | 1.0714 | 5.269 | 562.8 | 35.18 | 116.4 | — | 60.00% | — / — |
| KeyCorridor | Metal | 0.0033 | 0.546 | 26.1 | 1.63 | 34.6 | — | 50.00% | — / — |
| KeyCorridor | JAX + adapter | 1.0399 | 5.474 | 580.1 | 36.25 | 140.1 | — | 50.00% | — / — |
| Dynamic Obstacles | Metal | 0.0037 | 0.638 | 26.2 | 1.64 | 28.5 | — | 70.00% | — / — |
| Dynamic Obstacles | JAX + adapter | 0.7518 | 4.956 | 549.4 | 34.34 | 130.8 | — | 70.00% | — / — |
| SimpleCrossing | Metal | 0.0032 | 0.523 | 25.9 | 1.62 | 27.8 | — | 85.00% | — / — |
| SimpleCrossing | JAX + adapter | 1.0346 | 5.159 | 571.0 | 35.69 | 137.7 | — | 85.00% | — / — |

### 1,000,000 decisions per learner

| Task | Backend | Decisions | Updates | Train s | M/s | Per learner/s | Policies/min | Launch to train end s | CPU eval s | Through score s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 16,000,000 | 40,000 | 4.697 | 3.406 | 212901 | 204.4 | 4.723 | 0.073 | 4.816 |
| Empty 8 | JAX + adapter | 16,000,000 | 40,000 | 24.767 | 0.646 | 40376 | 38.8 | 27.124 | 0.064 | 27.460 |
| DoorKey | Metal | 16,000,000 | 40,000 | 4.664 | 3.431 | 214407 | 205.8 | 4.695 | 2.280 | 6.985 |
| DoorKey | JAX + adapter | 16,000,000 | 40,000 | 25.878 | 0.618 | 38643 | 37.1 | 28.317 | 2.273 | 30.933 |
| FourRooms | Metal | 16,000,000 | 40,000 | 4.892 | 3.271 | 204433 | 196.3 | 4.918 | 0.372 | 5.318 |
| FourRooms | JAX + adapter | 16,000,000 | 40,000 | 25.118 | 0.637 | 39813 | 38.2 | 27.491 | 0.350 | 28.107 |
| KeyCorridor | Metal | 16,000,000 | 40,000 | 4.655 | 3.437 | 214823 | 206.2 | 4.685 | 0.968 | 5.673 |
| KeyCorridor | JAX + adapter | 16,000,000 | 40,000 | 25.793 | 0.620 | 38770 | 37.2 | 28.176 | 0.957 | 29.422 |
| Dynamic Obstacles | Metal | 16,000,000 | 40,000 | 5.362 | 2.984 | 186495 | 179.0 | 5.392 | 1.003 | 6.419 |
| Dynamic Obstacles | JAX + adapter | 16,000,000 | 40,000 | 24.107 | 0.664 | 41483 | 39.8 | 26.217 | 1.014 | 27.551 |
| SimpleCrossing | Metal | 16,000,000 | 40,000 | 4.728 | 3.384 | 211500 | 203.0 | 4.760 | 0.456 | 5.226 |
| SimpleCrossing | JAX + adapter | 16,000,000 | 40,000 | 25.981 | 0.616 | 38489 | 36.9 | 28.466 | 0.594 | 29.359 |

Time to the task success gate uses the single final CPU check in each block. A dash in either block indicates censoring at that budget. Peak RSS is the larger host process counter, which does not capture the full Metal unified-memory footprint. Do not compare these RSS values as GPU memory. J per solved policy divides combined launch-through-score PSTR energy by the total number reaching the individual gate. This includes the cost of unsuccessful policies. If any sample interval lacks coverage or no policy reaches the gate, this ratio is omitted.

| Task | Backend | Compile s | Exit s | RSS MB | RSS MB per policy | System J | J per solved | Goal | Verified s, blocks 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 0.0031 | 4.741 | 25.9 | 1.62 | 97.4 | 6.28 | 95.00% | 4.801 / — |
| Empty 8 | JAX + adapter | 1.0311 | 27.395 | 748.7 | 46.80 | 693.2 | 44.72 | 95.00% | 28.605 / — |
| DoorKey | Metal | 0.0035 | 4.703 | 25.8 | 1.61 | 165.7 | — | 70.00% | — / — |
| DoorKey | JAX + adapter | 1.0714 | 28.658 | 759.3 | 47.46 | 789.0 | — | 70.00% | — / — |
| FourRooms | Metal | 0.0030 | 4.943 | 25.9 | 1.62 | 120.2 | — | 60.00% | — / — |
| FourRooms | JAX + adapter | 1.0272 | 27.755 | 753.3 | 47.08 | 708.0 | — | 60.00% | — / — |
| KeyCorridor | Metal | 0.0033 | 4.702 | 25.9 | 1.62 | 111.1 | — | 50.00% | — / — |
| KeyCorridor | JAX + adapter | 1.0576 | 28.462 | 744.6 | 46.54 | 724.8 | — | 50.00% | — / — |
| Dynamic Obstacles | Metal | 0.0050 | 5.414 | 25.9 | 1.62 | 125.5 | — | 70.00% | — / — |
| Dynamic Obstacles | JAX + adapter | 0.7689 | 26.535 | 741.9 | 46.37 | 662.9 | 1325.75 | 70.00% | — / — |
| SimpleCrossing | Metal | 0.0038 | 4.769 | 25.8 | 1.61 | 117.0 | 13.76 | 85.00% | — / — |
| SimpleCrossing | JAX + adapter | 1.1435 | 28.764 | 738.4 | 46.15 | 760.5 | 101.40 | 85.00% | — / — |

## Stock NAVIX on JAX CPU

This workload uses the upstream environments and default network. Each row is one launch with 16 independent learners and 256 environments. Slots are rounded down to full 128-tick rollouts. The terminal mask identifies deferred resets at which the sampled action is ignored. That slot is subtracted unless the terminal fell on the final tick, when no reset followed. The audit checks this count against the recorded step indices. The last column is a training statistic over completed episodes. The reward and observation contracts differ from the common CPU evaluation.

| Task | Nominal per learner | Slots | Deferred resets | Decisions | Updates | Compile s | Train s | M/s | Exit s | RSS MB | Training return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 100,000 | 1,572,864 | 8,845 | 1,564,019 | 6,144 | 1.834 | 2.447 | 0.639 | 5.684 | 667.6 | 0.5855 |
| DoorKey | 100,000 | 1,572,864 | 5,923 | 1,566,941 | 6,144 | 2.811 | 3.794 | 0.413 | 8.103 | 733.0 | 0.0076 |
| FourRooms | 100,000 | 1,572,864 | 1,241 | 1,571,623 | 6,144 | 2.495 | 11.498 | 0.137 | 15.548 | 930.2 | 0.3183 |
| KeyCorridor | 100,000 | 1,572,864 | 7,937 | 1,564,927 | 6,144 | 4.753 | 4.441 | 0.352 | 10.613 | 871.4 | 0.0050 |
| Dynamic Obstacles | 100,000 | 1,572,864 | 79,559 | 1,493,305 | 6,144 | 2.802 | 5.400 | 0.277 | 9.639 | 733.0 | 0.0005 |
| SimpleCrossing | 100,000 | 1,572,864 | 4,786 | 1,568,078 | 6,144 | 2.648 | 7.787 | 0.201 | 11.843 | 764.8 | 0.0664 |
| Empty 8 | 1,000,000 | 15,990,784 | 903,814 | 15,086,970 | 62,464 | 2.034 | 24.641 | 0.612 | 28.185 | 836.0 | 0.9914 |
| DoorKey | 1,000,000 | 15,990,784 | 62,269 | 15,928,515 | 62,464 | 2.993 | 34.998 | 0.455 | 39.442 | 916.1 | 0.0087 |
| FourRooms | 1,000,000 | 15,990,784 | 14,231 | 15,976,553 | 62,464 | 2.536 | 110.360 | 0.145 | 114.319 | 1092.8 | 0.3693 |
| KeyCorridor | 1,000,000 | 15,990,784 | 81,199 | 15,909,585 | 62,464 | 4.091 | 42.728 | 0.372 | 48.309 | 1057.9 | 0.0044 |
| Dynamic Obstacles | 1,000,000 | 15,990,784 | 1,047,427 | 14,943,357 | 62,464 | 3.041 | 56.215 | 0.266 | 60.752 | 892.7 | 0.0580 |
| SimpleCrossing | 1,000,000 | 15,990,784 | 56,989 | 15,933,795 | 62,464 | 2.538 | 74.160 | 0.215 | 78.163 | 923.3 | 0.2790 |

## Compiled JAX replay in the pilot

These two-learner pilots used a nominal 8K decisions per learner to test both training calls with the same keys. Times in seconds exclude compilation for the first and second calls. Full cold-process latency is reported separately. Identical replay checks cover parameter and done-mask hashes, episode counts, reward totals, update counts and decisions. This is a small replay check. It does not measure sustained throughput.

| Task | JAX workload | Train s | Compiled replay s | Exit incl. both s |
|---|---:|---:|---:|---:|
| Empty 8 | Adapter | 0.0864 | 0.0602 | 3.2311 |
| Empty 8 | Stock | 0.0426 | 0.0241 | 3.2123 |
| DoorKey | Adapter | 0.0876 | 0.0619 | 2.4614 |
| DoorKey | Stock | 0.0563 | 0.0450 | 4.1485 |
| FourRooms | Adapter | 0.0847 | 0.0616 | 2.4678 |
| FourRooms | Stock | 0.1382 | 0.1258 | 4.1221 |
| KeyCorridor | Adapter | 0.0911 | 0.0659 | 2.6485 |
| KeyCorridor | Stock | 0.0716 | 0.0967 | 5.2297 |
| Dynamic Obstacles | Adapter | 0.0837 | 0.0601 | 2.3298 |
| Dynamic Obstacles | Stock | 0.0770 | 0.0626 | 3.7025 |
| SimpleCrossing | Adapter | 0.0899 | 0.0632 | 2.6204 |
| SimpleCrossing | Stock | 0.0989 | 0.0850 | 3.9926 |


## Reproduce

Complete the [fresh collection and CPU replay](README.md#reproduction).
In the same shell, run the following to regenerate the tables from
the new measurements.

```bash
python bench/learners/navix_report.py "$D/study.json" "$D/RESULTS.md"
```
