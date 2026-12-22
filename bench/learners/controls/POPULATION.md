# 512 paired PPO learners on the same M4

[Study design](POPULATION_PLAN.md) · [Run manifest](../raw/population/plan.json) · [Verify the results](README.md)

This workload compares MetalPuffer on the integrated GPU with pinned NAVIX PPO in CPU JAX on the same Apple M4. The JAX training loop uses a CPU callback to the shared Farama-compatible MiniGrid implementation. This is a matched game and learning control. It cannot measure relative accelerator performance or stand in for stock NAVIX throughput.

At one million decisions, both paths met the absolute targets on all six tasks. Four also passed both directional comparisons. Metal versus JAX remained inconclusive on **DoorKey** and **KeyCorridor**. At 100K, only Empty 8 passed in both directions.

![Mean success and paired bounds at two budgets](../charts/matched-512.svg)

## Which quality gates passed?

Both programs used 512 distinct seeds per task at two separate training budgets. The same seeds occur in both budgets, with a fresh learning-rate schedule each time. The 12,288 trained models were exported for common CPU scoring and replay of 1,228,800 episodes. Another 614,400 episodes measure the shared initializations and uniform policies.

| Steps each | Both clear absolute gate | Metal passes vs JAX | JAX passes vs Metal | Both directions pass |
|---|---:|---:|---:|---:|
| 100K | 2/6 | 1/6 | 2/6 | 1/6 |
| 1M | 6/6 | 4/6 | 5/6 | 4/6 |

The shared FP32 model uses 176 full-board object and inventory features, one hidden layer of 32 units, 16 worlds per policy and 50 steps per lane. DoorKey and KeyCorridor use the same visible interaction prior on both paths. PPO uses two epochs with fresh advantages and one minibatch. Initial parameters, environment seed streams and evaluation games match. The two native action samplers use different random streams. See the [full-board settings](PLAN.md) and the [paired protocol](POPULATION_PLAN.md).

## Before the first update

The controls use the same starting weights and the same 100 held-out episodes per policy as both independent schedules. Positive rewards count as wins. Initial policy scores measure advantages due to the observation basis and starting weights separately from subsequent learning.

| Task | Success target | Uniform return | Uniform wins | Initial return | Initial wins | Meets target at init |
|---|---:|---:|---:|---:|---:|---:|
| [Empty 8](../raw/population/initial-1.npz) | 95.00% | 0.0837 | 20.20% | 0.0840 | 20.24% | no |
| [DoorKey](../raw/population/initial-3.npz) | 70.00% | 0.0093 | 2.44% | 0.4387 | 75.34% | yes |
| [FourRooms](../raw/population/initial-4.npz) | 60.00% | 0.0191 | 3.23% | 0.0192 | 3.25% | no |
| [KeyCorridor](../raw/population/initial-5.npz) | 50.00% | 0.0008 | 0.26% | 0.0731 | 16.47% | no |
| [Dynamic Obstacles](../raw/population/initial-8.npz) | 70.00% | -0.9978 | 0.12% | -0.9979 | 0.11% | no |
| [SimpleCrossing](../raw/population/initial-6.npz) | 85.00% | 0.0191 | 5.21% | 0.0190 | 5.26% | no |

## Trained policies

Success averages the 512 win fractions. The goal count applies the same target to each model. The lower decile is the mean of the worst 52 policies ranked on each metric separately. The return change is relative to the initial mean. The path links contain all per-policy seeds, game returns, lengths and boundary flags.

| Task | Steps each | Path | Mean return | Median | SD | Bottom 10% | Change | Wins | Bottom 10% wins | At goal | Zero wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 100K | [Metal](../raw/population/empty-8x8-100000-0-metal.npz) | 0.9508 | 0.9597 | 0.0789 | 0.8756 | +0.8669 | 99.32% | 93.31% | 508 | 3 |
| Empty 8 | 100K | [JAX](../raw/population/empty-8x8-100000-0-matched.npz) | 0.9562 | 0.9597 | 0.0430 | 0.9275 | +0.8723 | 99.80% | 98.00% | 511 | 1 |
| DoorKey | 100K | [Metal](../raw/population/doorkey-8x8-100000-0-metal.npz) | 0.5769 | 0.6729 | 0.2732 | 0.0157 | +0.1382 | 73.19% | 2.69% | 367 | 22 |
| DoorKey | 100K | [JAX](../raw/population/doorkey-8x8-100000-0-matched.npz) | 0.6110 | 0.7057 | 0.2575 | 0.0386 | +0.1723 | 76.93% | 6.60% | 387 | 21 |
| FourRooms | 100K | [Metal](../raw/population/fourrooms-100000-0-metal.npz) | 0.3739 | 0.3749 | 0.0777 | 0.2322 | +0.3547 | 51.03% | 31.73% | 105 | 0 |
| FourRooms | 100K | [JAX](../raw/population/fourrooms-100000-0-matched.npz) | 0.3740 | 0.3768 | 0.0754 | 0.2317 | +0.3548 | 51.07% | 31.81% | 88 | 0 |
| KeyCorridor | 100K | [Metal](../raw/population/keycorridor-100000-0-metal.npz) | 0.1332 | 0.1297 | 0.0665 | 0.0276 | +0.0601 | 24.81% | 5.85% | 12 | 2 |
| KeyCorridor | 100K | [JAX](../raw/population/keycorridor-100000-0-matched.npz) | 0.1337 | 0.1272 | 0.0660 | 0.0325 | +0.0606 | 24.68% | 6.77% | 11 | 3 |
| Dynamic Obstacles | 100K | [Metal](../raw/population/dynamicobstacles-100000-0-metal.npz) | 0.4541 | 0.3504 | 0.3603 | -0.0048 | +1.4520 | 66.48% | 6.48% | 276 | 6 |
| Dynamic Obstacles | 100K | [JAX](../raw/population/dynamicobstacles-100000-0-matched.npz) | 0.4260 | 0.3033 | 0.3519 | -0.0094 | +1.4239 | 64.64% | 5.67% | 263 | 6 |
| SimpleCrossing | 100K | [Metal](../raw/population/simplecrossing-100000-0-metal.npz) | 0.5107 | 0.5152 | 0.0789 | 0.3698 | +0.4916 | 64.57% | 46.63% | 7 | 0 |
| SimpleCrossing | 100K | [JAX](../raw/population/simplecrossing-100000-0-matched.npz) | 0.5125 | 0.5182 | 0.0885 | 0.3497 | +0.4935 | 64.60% | 44.23% | 13 | 2 |
| Empty 8 | 1M | [Metal](../raw/population/empty-8x8-1000000-0-metal.npz) | 0.9611 | 0.9613 | 0.0008 | 0.9596 | +0.8772 | 100.00% | 100.00% | 512 | 0 |
| Empty 8 | 1M | [JAX](../raw/population/empty-8x8-1000000-0-matched.npz) | 0.9612 | 0.9613 | 0.0008 | 0.9597 | +0.8772 | 100.00% | 100.00% | 512 | 0 |
| DoorKey | 1M | [Metal](../raw/population/doorkey-8x8-1000000-0-metal.npz) | 0.7709 | 0.8978 | 0.3124 | 0.0000 | +0.3321 | 83.92% | 0.00% | 438 | 63 |
| DoorKey | 1M | [JAX](../raw/population/doorkey-8x8-1000000-0-matched.npz) | 0.7714 | 0.8929 | 0.3107 | 0.0000 | +0.3327 | 83.94% | 0.00% | 440 | 61 |
| FourRooms | 1M | [Metal](../raw/population/fourrooms-1000000-0-metal.npz) | 0.7369 | 0.7445 | 0.0389 | 0.6561 | +0.7177 | 95.03% | 86.37% | 512 | 0 |
| FourRooms | 1M | [JAX](../raw/population/fourrooms-1000000-0-matched.npz) | 0.7349 | 0.7415 | 0.0402 | 0.6508 | +0.7157 | 94.74% | 86.79% | 512 | 0 |
| KeyCorridor | 1M | [Metal](../raw/population/keycorridor-1000000-0-metal.npz) | 0.7258 | 0.7592 | 0.1518 | 0.4021 | +0.6527 | 85.45% | 49.29% | 493 | 18 |
| KeyCorridor | 1M | [JAX](../raw/population/keycorridor-1000000-0-matched.npz) | 0.7319 | 0.7625 | 0.1458 | 0.4261 | +0.6588 | 86.05% | 52.23% | 494 | 14 |
| Dynamic Obstacles | 1M | [Metal](../raw/population/dynamicobstacles-1000000-0-metal.npz) | 0.8830 | 0.8955 | 0.0750 | 0.7744 | +1.8809 | 99.26% | 93.02% | 509 | 3 |
| Dynamic Obstacles | 1M | [JAX](../raw/population/dynamicobstacles-1000000-0-matched.npz) | 0.8869 | 0.8963 | 0.0324 | 0.8157 | +1.8848 | 99.84% | 98.81% | 512 | 0 |
| SimpleCrossing | 1M | [Metal](../raw/population/simplecrossing-1000000-0-metal.npz) | 0.8408 | 0.8507 | 0.0811 | 0.7018 | +0.8217 | 91.50% | 77.96% | 484 | 3 |
| SimpleCrossing | 1M | [JAX](../raw/population/simplecrossing-1000000-0-matched.npz) | 0.8375 | 0.8450 | 0.0613 | 0.7286 | +0.8185 | 91.30% | 80.88% | 471 | 1 |

## Paired non-inferiority

Each row tests the named path against the other one. Success differences are percentage points, and return ratios divide population means. The two-sided intervals use 20,000 paired bootstrap samples of whole policies with their original evaluation games. Both arms must first reach the mean success target and exceed uniform return. A pass then requires a success lower bound of at least −2 points and a return ratio lower bound of at least 0.98. Report a ratio interval only with a strictly positive denominator in all bootstrap samples. Unrounded values decide the gates. Each comparison stands alone. There is no family-wide test.

| Task | Steps each | Path | Win diff | 95% CI | Return ratio | 95% CI | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 100K | Metal | -0.477 | [-1.305, 0.219] | 0.9943 | [0.9858, 1.0020] | pass |
| Empty 8 | 100K | JAX | 0.477 | [-0.219, 1.305] | 1.0057 | [0.9980, 1.0145] | pass |
| DoorKey | 100K | Metal | -3.744 | [-7.486, 0.012] | 0.9443 | [0.8936, 0.9971] | inconclusive |
| DoorKey | 100K | JAX | 3.744 | [-0.012, 7.486] | 1.0590 | [1.0030, 1.1190] | pass |
| FourRooms | 100K | Metal | -0.045 | [-1.236, 1.164] | 0.9998 | [0.9774, 1.0230] | absolute miss |
| FourRooms | 100K | JAX | 0.045 | [-1.164, 1.236] | 1.0002 | [0.9775, 1.0232] | absolute miss |
| KeyCorridor | 100K | Metal | 0.125 | [-1.272, 1.527] | 0.9961 | [0.9382, 1.0573] | absolute miss |
| KeyCorridor | 100K | JAX | -0.125 | [-1.527, 1.272] | 1.0039 | [0.9458, 1.0658] | absolute miss |
| Dynamic Obstacles | 100K | Metal | 1.836 | [-2.115, 5.709] | 1.0660 | [0.9737, 1.1641] | absolute miss |
| Dynamic Obstacles | 100K | JAX | -1.836 | [-5.709, 2.115] | 0.9381 | [0.8591, 1.0271] | absolute miss |
| SimpleCrossing | 100K | Metal | -0.035 | [-1.244, 1.191] | 0.9964 | [0.9781, 1.0153] | absolute miss |
| SimpleCrossing | 100K | JAX | 0.035 | [-1.191, 1.244] | 1.0036 | [0.9850, 1.0224] | absolute miss |
| Empty 8 | 1M | Metal | 0.000 | [0.000, 0.000] | 1.0000 | [0.9999, 1.0001] | pass |
| Empty 8 | 1M | JAX | 0.000 | [0.000, 0.000] | 1.0000 | [0.9999, 1.0001] | pass |
| DoorKey | 1M | Metal | -0.016 | [-3.945, 3.939] | 0.9993 | [0.9529, 1.0481] | inconclusive |
| DoorKey | 1M | JAX | 0.016 | [-3.939, 3.945] | 1.0007 | [0.9541, 1.0494] | inconclusive |
| FourRooms | 1M | Metal | 0.295 | [-0.174, 0.760] | 1.0027 | [0.9968, 1.0088] | pass |
| FourRooms | 1M | JAX | -0.295 | [-0.760, 0.174] | 0.9973 | [0.9913, 1.0032] | pass |
| KeyCorridor | 1M | Metal | -0.600 | [-2.656, 1.459] | 0.9916 | [0.9675, 1.0164] | inconclusive |
| KeyCorridor | 1M | JAX | 0.600 | [-1.459, 2.656] | 1.0085 | [0.9839, 1.0336] | pass |
| Dynamic Obstacles | 1M | Metal | -0.582 | [-1.357, 0.004] | 0.9956 | [0.9870, 1.0028] | pass |
| Dynamic Obstacles | 1M | JAX | 0.582 | [-0.004, 1.357] | 1.0044 | [0.9972, 1.0131] | pass |
| SimpleCrossing | 1M | Metal | 0.197 | [-0.725, 1.047] | 1.0039 | [0.9930, 1.0141] | pass |
| SimpleCrossing | 1M | JAX | -0.197 | [-1.047, 0.725] | 0.9961 | [0.9861, 1.0070] | pass |

## Timing and throughput

Each row is one fresh process on a used system. Both programs start 8,192 worlds and train 512 policies together. The 100K and 1M schedules perform 51.2M and 512M decisions respectively, with 128,000 and 1,280,000 optimizer updates in total. Resets, optimizer reuse and evaluation games do not add decisions. The process clock includes exports and teardown. The verified clock continues through model loading and independent CPU scoring. Final archive compression is outside both clocks. Each training clock includes all GPU or XLA synchronization and the associated rollout logging. Metal initializes the worlds during setup. The compiled JAX call includes its own initialization and the CPU callbacks. See [timing details](../navix_compare/PLAN.md) for the remaining differences.

M/s means millions of actual training decisions per second. The next column divides the same rate by 512. Policies per minute counts training completions regardless of score. A dash in the target column means the population missed its average success target at the only measured endpoint, so the observation is right-censored. No earlier passage is inferred. Each engine name links to the complete clock and power records.

| Task | Steps each | Path | Compile s | Train s | Exit s | CPU eval s | Verified s | At target s | M/s | Each /s | Policies/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 100K | [Metal](../raw/population/empty-8x8-100000-0-metal.jsonl.gz) | 0.006 | 3.604 | 3.801 | 1.372 | 5.200 | 5.200 | 14.208 | 27750.6 | 8525.0 |
| Empty 8 | 100K | [JAX](../raw/population/empty-8x8-100000-0-matched.jsonl.gz) | 1.100 | 47.521 | 50.240 | 1.232 | 51.476 | 51.476 | 1.077 | 2104.3 | 646.5 |
| DoorKey | 100K | [Metal](../raw/population/doorkey-8x8-100000-0-metal.jsonl.gz) | 0.225 | 3.783 | 4.263 | 29.706 | 33.994 | 33.994 | 13.535 | 26435.1 | 8120.9 |
| DoorKey | 100K | [JAX](../raw/population/doorkey-8x8-100000-0-matched.jsonl.gz) | 1.151 | 49.904 | 54.322 | 27.438 | 81.766 | 81.766 | 1.026 | 2003.9 | 615.6 |
| FourRooms | 100K | [Metal](../raw/population/fourrooms-100000-0-metal.jsonl.gz) | 0.006 | 3.720 | 3.987 | 9.415 | 13.428 | — | 13.764 | 26883.3 | 8258.6 |
| FourRooms | 100K | [JAX](../raw/population/fourrooms-100000-0-matched.jsonl.gz) | 1.690 | 70.775 | 74.610 | 9.369 | 83.983 | — | 0.723 | 1412.9 | 434.1 |
| KeyCorridor | 100K | [Metal](../raw/population/keycorridor-100000-0-metal.jsonl.gz) | 0.003 | 3.901 | 4.117 | 29.265 | 33.407 | — | 13.126 | 25637.2 | 7875.7 |
| KeyCorridor | 100K | [JAX](../raw/population/keycorridor-100000-0-matched.jsonl.gz) | 1.102 | 54.115 | 56.813 | 29.662 | 86.479 | — | 0.946 | 1847.9 | 567.7 |
| Dynamic Obstacles | 100K | [Metal](../raw/population/dynamicobstacles-100000-0-metal.jsonl.gz) | 0.003 | 3.614 | 3.811 | 16.438 | 20.272 | — | 14.166 | 27668.7 | 8499.8 |
| Dynamic Obstacles | 100K | [JAX](../raw/population/dynamicobstacles-100000-0-matched.jsonl.gz) | 0.749 | 52.402 | 55.218 | 17.247 | 72.469 | — | 0.977 | 1908.3 | 586.2 |
| SimpleCrossing | 100K | [Metal](../raw/population/simplecrossing-100000-0-metal.jsonl.gz) | 0.003 | 3.415 | 3.613 | 17.095 | 20.731 | — | 14.992 | 29281.0 | 8995.1 |
| SimpleCrossing | 100K | [JAX](../raw/population/simplecrossing-100000-0-matched.jsonl.gz) | 1.040 | 49.376 | 52.492 | 16.927 | 69.424 | — | 1.037 | 2025.3 | 622.2 |
| Empty 8 | 1M | [Metal](../raw/population/empty-8x8-1000000-0-metal.jsonl.gz) | 0.011 | 34.244 | 34.458 | 1.020 | 35.501 | 35.501 | 14.952 | 29202.4 | 897.1 |
| Empty 8 | 1M | [JAX](../raw/population/empty-8x8-1000000-0-matched.jsonl.gz) | 1.074 | 463.935 | 467.952 | 1.020 | 468.989 | 468.989 | 1.104 | 2155.5 | 66.2 |
| DoorKey | 1M | [Metal](../raw/population/doorkey-8x8-1000000-0-metal.jsonl.gz) | 0.003 | 36.555 | 36.747 | 15.556 | 52.326 | 52.326 | 14.006 | 27356.3 | 840.4 |
| DoorKey | 1M | [JAX](../raw/population/doorkey-8x8-1000000-0-matched.jsonl.gz) | 1.093 | 492.977 | 497.002 | 15.276 | 512.294 | 512.294 | 1.039 | 2028.5 | 62.3 |
| FourRooms | 1M | [Metal](../raw/population/fourrooms-1000000-0-metal.jsonl.gz) | 0.015 | 36.745 | 37.060 | 4.018 | 41.102 | 41.102 | 13.934 | 27214.2 | 836.0 |
| FourRooms | 1M | [JAX](../raw/population/fourrooms-1000000-0-matched.jsonl.gz) | 1.212 | 704.553 | 708.783 | 4.057 | 712.860 | 712.860 | 0.727 | 1419.3 | 43.6 |
| KeyCorridor | 1M | [Metal](../raw/population/keycorridor-1000000-0-metal.jsonl.gz) | 0.011 | 38.645 | 38.892 | 10.158 | 49.081 | 49.081 | 13.249 | 25876.6 | 794.9 |
| KeyCorridor | 1M | [JAX](../raw/population/keycorridor-1000000-0-matched.jsonl.gz) | 1.092 | 523.577 | 527.187 | 9.634 | 536.839 | 536.839 | 0.978 | 1909.9 | 58.7 |
| Dynamic Obstacles | 1M | [Metal](../raw/population/dynamicobstacles-1000000-0-metal.jsonl.gz) | 0.303 | 36.407 | 36.915 | 3.698 | 40.636 | 40.636 | 14.063 | 27466.9 | 843.8 |
| Dynamic Obstacles | 1M | [JAX](../raw/population/dynamicobstacles-1000000-0-matched.jsonl.gz) | 0.763 | 523.283 | 526.774 | 3.590 | 530.382 | 530.382 | 0.978 | 1911.0 | 58.7 |
| SimpleCrossing | 1M | [Metal](../raw/population/simplecrossing-1000000-0-metal.jsonl.gz) | 0.003 | 36.548 | 36.773 | 6.726 | 43.525 | 43.525 | 14.009 | 27361.0 | 840.5 |
| SimpleCrossing | 1M | [JAX](../raw/population/simplecrossing-1000000-0-matched.jsonl.gz) | 1.194 | 492.705 | 497.296 | 6.287 | 503.600 | 503.600 | 1.039 | 2029.6 | 62.3 |

All 24 training clocks passed. The maximum disagreement was 0.541 µs between reported training seconds and their timer brackets. The Metal comparison uses raw uptime. JAX training seconds are derived from the logged endpoints. These are individual timings. Resampling learners in the same invocation cannot estimate timing uncertainty. Repeated warm measurements apply to another workload.

## Memory, pressure and energy

All sizes use decimal MB. The Metal task footprint, Metal allocations and process peak resident set size (RSS) overlap. The JAX export peak includes serializing weights after training. RSS per model divides the training process peak RSS by 512. Memory pressure and swap-out page increments are system-wide. Power comes from PSTR without idle subtraction. The training mean and joules per million refer to synchronized training only. The last two columns cover launch through CPU scoring, charging for every failed learner. A dash marks a missing measure or an undefined denominator.

| Task | Steps each | Path | RSS | RSS each | Footprint | Metal | Export RSS | Pressure | Swap pages | Train W | J / M | Verified J | J / solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 100K | Metal | 83.97 | 0.16 | 731.27 | 512.97 | — | 1 | 0 | 21.87 | 1.539 | 129.1 | 0.254 |
| Empty 8 | 100K | JAX | 1982.28 | 3.87 | — | — | 2097.14 | 1 | 0 | 26.50 | 24.592 | 1332.8 | 2.608 |
| DoorKey | 100K | Metal | 84.33 | 0.16 | 731.58 | 512.97 | — | 1 | 0 | 21.96 | 1.622 | 519.5 | 1.415 |
| DoorKey | 100K | JAX | 1727.99 | 3.37 | — | — | 1845.54 | 1 | 0 | 24.43 | 23.810 | 1649.0 | 4.261 |
| FourRooms | 100K | Metal | 84.28 | 0.16 | 731.58 | 512.97 | — | 1 | 0 | 31.80 | 2.310 | 325.9 | 3.104 |
| FourRooms | 100K | JAX | 1943.09 | 3.80 | — | — | 2057.93 | 1 | 0 | 22.51 | 31.113 | 1800.6 | 20.462 |
| KeyCorridor | 100K | Metal | 83.97 | 0.16 | 731.22 | 512.97 | — | 1 | 0 | 28.27 | 2.154 | 655.0 | 54.584 |
| KeyCorridor | 100K | JAX | 1952.50 | 3.81 | — | — | 2067.33 | 1 | 0 | 24.30 | 25.680 | 1967.7 | 178.886 |
| Dynamic Obstacles | 100K | Metal | 83.71 | 0.16 | 731.30 | 512.97 | — | 1 | 0 | 22.25 | 1.571 | 357.3 | 1.295 |
| Dynamic Obstacles | 100K | JAX | 1897.43 | 3.71 | — | — | 2012.27 | 1 | 0 | 25.02 | 25.609 | 1622.8 | 6.170 |
| SimpleCrossing | 100K | Metal | 83.97 | 0.16 | 731.27 | 512.97 | — | 1 | 0 | 22.89 | 1.527 | 357.9 | 51.130 |
| SimpleCrossing | 100K | JAX | 1931.61 | 3.77 | — | — | 2046.44 | 1 | 0 | 24.62 | 23.739 | 1494.4 | 114.956 |
| Empty 8 | 1M | Metal | 84.07 | 0.16 | 731.35 | 512.97 | — | 1 | 0 | 31.52 | 2.108 | 1119.0 | 2.186 |
| Empty 8 | 1M | JAX | 2025.70 | 3.96 | — | — | 2365.26 | 1 | 0 | 26.16 | 23.705 | 12232.4 | 23.891 |
| DoorKey | 1M | Metal | 84.13 | 0.16 | 731.40 | 512.97 | — | 1 | 0 | 32.60 | 2.328 | 1478.6 | 3.376 |
| DoorKey | 1M | JAX | 1849.33 | 3.61 | — | — | 2537.24 | 1 | 0 | 25.40 | 24.457 | 12815.2 | 29.125 |
| FourRooms | 1M | Metal | 84.05 | 0.16 | 731.33 | 512.97 | — | 1 | 0 | 31.38 | 2.252 | 1254.3 | 2.450 |
| FourRooms | 1M | JAX | 1962.25 | 3.83 | — | — | 2703.08 | 1 | 0 | 23.62 | 32.497 | 16780.7 | 32.775 |
| KeyCorridor | 1M | Metal | 84.08 | 0.16 | 731.33 | 512.97 | — | 1 | 0 | 33.93 | 2.561 | 1532.1 | 3.108 |
| KeyCorridor | 1M | JAX | 2027.55 | 3.96 | — | — | 3136.41 | 1 | 0 | 23.96 | 24.499 | 12804.9 | 25.921 |
| Dynamic Obstacles | 1M | Metal | 83.92 | 0.16 | 731.45 | 512.97 | — | 1 | 0 | 31.77 | 2.259 | 1254.9 | 2.465 |
| Dynamic Obstacles | 1M | JAX | 2000.95 | 3.91 | — | — | 2851.70 | 1 | 0 | 24.94 | 25.492 | 13169.3 | 25.721 |
| SimpleCrossing | 1M | Metal | 83.98 | 0.16 | 731.27 | 512.97 | — | 1 | 0 | 31.93 | 2.279 | 1341.0 | 2.771 |
| SimpleCrossing | 1M | JAX | 2034.81 | 3.97 | — | — | 2691.17 | 1 | 0 | 25.67 | 24.706 | 12836.9 | 27.255 |
