# Two PPO implementations using a full-board policy

[Predeclared control](PLAN.md) · [Reproduction](REPRODUCE.md) · [512-policy comparison](POPULATION.md)

The [partial-view study](../navix_compare/RESULTS.md) found poor learning on several tasks. In this separate experiment both algorithms use a 32-unit tanh MLP with 176 inputs, full-board object features, an item estimate and the same task-dependent settings. DoorKey and KeyCorridor start with four interaction features connected to trainable weights. This can create a strong policy before the first update. The experiments change several choices together and use different seeds. They cannot isolate the effect of any one choice.

Both programs run on the same base M4. MetalPuffer runs training and worlds on the GPU. Pinned NAVIX runs on the CPU with JAX and a host callback to the same Farama-compatible games. Stock NAVIX and the published A100 results measure other workloads. No accelerator comparison follows from this experiment. All 48 clocks passed the 1 ms check. The largest discrepancy was 0.375 µs.

## Before any training

Each initialization was scored on the same unseen games as the corresponding trained exports. The last three columns compare mean success with the task target, grouped by budget. These are descriptive thresholds. They do not test non-inferiority. Count wins as strictly positive game rewards. Dynamic Obstacles can give a negative reward on collision.

| Task | Goal | Initial return | Initial wins | Reached at init | 100K Metal / JAX | 1M Metal / JAX |
|---|---:|---:|---:|---:|---:|---:|
| Empty 8 | 95.00% | 0.0868 | 21.12% | no | yes / yes | yes / yes |
| DoorKey | 70.00% | 0.4413 | 76.09% | yes | yes / yes | yes / yes |
| FourRooms | 60.00% | 0.0179 | 3.09% | no | no / no | yes / yes |
| KeyCorridor | 50.00% | 0.0797 | 17.81% | no | no / no | yes / yes |
| Dynamic Obstacles | 70.00% | -0.9994 | 0.03% | no | no / no | yes / yes |
| SimpleCrossing | 85.00% | 0.0184 | 5.09% | no | no / no | yes / yes |

## Common CPU evaluation

Both sides trained from the same initial parameters and the same game streams on each of 32 seeds. Two launches per task and budget each had 16 independent learners. Scores are means of 100 fresh games per policy. The audit re-evaluated all 768 exports and checked all 76,800 episode outcomes. The 100K and 1M budgets are separate training schedules. Deltas are Metal minus JAX with 95% intervals from 20,000 bootstrap samples of seed pairs. Each win-rate interval is in percentage points. Intervals are per task and budget.

Use these scores to assess the matched recipe only. The study did not pre-register a cross-framework non-inferiority claim. A wide interval or poor scores in both arms cannot show preserved quality.

### 100,000 training decisions per learner

| Task | Return Metal | Return JAX | Return Δ [95% CI] | Wins Metal | Wins JAX | Wins Δ pp [95% CI] | Meet gate Metal / JAX |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 0.9589 | 0.9294 | 0.029 [-0.001, 0.090] | 100.00% | 96.88% | 3.12 [0.00, 9.38] | 32 / 31 |
| DoorKey | 0.5579 | 0.5966 | -0.039 [-0.184, 0.102] | 71.16% | 76.16% | -5.00 [-21.56, 11.03] | 20 / 23 |
| FourRooms | 0.3958 | 0.3595 | 0.036 [0.005, 0.068] | 53.78% | 48.56% | 5.22 [0.75, 9.84] | 6 / 4 |
| KeyCorridor | 0.1359 | 0.1391 | -0.003 [-0.033, 0.027] | 24.50% | 26.56% | -2.06 [-7.19, 2.97] | 1 / 1 |
| Dynamic Obstacles | 0.4992 | 0.4047 | 0.095 [-0.109, 0.287] | 67.12% | 65.03% | 2.09 [-16.25, 19.66] | 17 / 17 |
| SimpleCrossing | 0.4983 | 0.5232 | -0.025 [-0.053, 0.002] | 62.84% | 67.22% | -4.38 [-8.19, -0.56] | 0 / 1 |

### 1,000,000 training decisions per learner

| Task | Return Metal | Return JAX | Return Δ [95% CI] | Wins Metal | Wins JAX | Wins Δ pp [95% CI] | Meet gate Metal / JAX |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 0.9612 | 0.9611 | 0.000 [0.000, 0.000] | 100.00% | 100.00% | 0.00 [0.00, 0.00] | 32 / 32 |
| DoorKey | 0.8731 | 0.8064 | 0.067 [-0.037, 0.182] | 95.00% | 87.69% | 7.31 [-4.00, 19.78] | 31 / 29 |
| FourRooms | 0.7333 | 0.7336 | -0.000 [-0.019, 0.017] | 93.97% | 94.12% | -0.16 [-2.09, 1.72] | 32 / 32 |
| KeyCorridor | 0.7368 | 0.7109 | 0.026 [-0.046, 0.110] | 86.38% | 83.56% | 2.81 [-5.69, 12.81] | 31 / 30 |
| Dynamic Obstacles | 0.8793 | 0.8957 | -0.016 [-0.034, 0.001] | 99.78% | 99.84% | -0.06 [-0.31, 0.19] | 32 / 32 |
| SimpleCrossing | 0.8501 | 0.8317 | 0.018 [-0.003, 0.040] | 92.41% | 90.66% | 1.75 [-0.09, 3.63] | 31 / 29 |

## Matched workloads on different backends

Each process has 256 concurrent environments. Rates divide total training decisions by the sum of two synchronized training intervals per cell. Times are means per process. M/s is millions of decisions per second. Updates sum independent optimizer steps in one invocation. Policies/minute measures completion of the specified budget on the training clock.

JAX train includes the initialization inside the compiled function. Metal train starts after setup. Launch through training end includes imports, compilation and initialization on both sides. Through score includes export, process exit and the common CPU evaluation. These wall times are for fresh processes on an already used system. Driver and OS caches were uncontrolled.

### 100,000 decisions per learner

| Task | Backend | Decisions | Updates | Train s | M/s | Per learner/s | Policies/min | Launch to train end s | CPU eval s | Through score s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 1,600,000 | 4,000 | 0.270 | 5.921 | 370055 | 3552.5 | 0.296 | 0.038 | 0.344 |
| Empty 8 | JAX + adapter | 1,600,000 | 4,000 | 2.860 | 0.560 | 34971 | 335.7 | 5.845 | 0.061 | 6.165 |
| DoorKey | Metal | 1,600,000 | 4,000 | 0.280 | 5.708 | 356778 | 3425.1 | 0.312 | 0.987 | 1.315 |
| DoorKey | JAX + adapter | 1,600,000 | 4,000 | 2.409 | 0.664 | 41510 | 398.5 | 4.831 | 0.899 | 5.954 |
| FourRooms | Metal | 1,600,000 | 4,000 | 0.321 | 4.991 | 311946 | 2994.7 | 0.345 | 0.279 | 0.633 |
| FourRooms | JAX + adapter | 1,600,000 | 4,000 | 3.078 | 0.520 | 32488 | 311.9 | 5.427 | 0.298 | 5.983 |
| KeyCorridor | Metal | 1,600,000 | 4,000 | 0.359 | 4.455 | 278428 | 2672.9 | 0.383 | 0.888 | 1.279 |
| KeyCorridor | JAX + adapter | 1,600,000 | 4,000 | 2.488 | 0.643 | 40194 | 385.9 | 4.815 | 0.881 | 5.956 |
| Dynamic Obstacles | Metal | 1,600,000 | 4,000 | 0.452 | 3.538 | 221104 | 2122.6 | 0.482 | 0.492 | 0.987 |
| Dynamic Obstacles | JAX + adapter | 1,600,000 | 4,000 | 2.374 | 0.674 | 42123 | 404.4 | 4.292 | 0.551 | 5.053 |
| SimpleCrossing | Metal | 1,600,000 | 4,000 | 0.260 | 6.165 | 385309 | 3699.0 | 0.284 | 0.564 | 0.866 |
| SimpleCrossing | JAX + adapter | 1,600,000 | 4,000 | 2.538 | 0.631 | 39407 | 378.3 | 5.160 | 0.556 | 5.960 |

Time to the task success gate uses the single final CPU check in each block. A dash in either block indicates censoring at that budget. Peak RSS is the larger host process counter, which does not capture the full Metal unified-memory footprint. Do not compare these RSS values as GPU memory. J per solved policy divides combined launch-through-score PSTR energy by the total number reaching the individual gate. This includes the cost of unsuccessful policies. If any sample interval lacks coverage or no policy reaches the gate, this ratio is omitted.

| Task | Backend | Compile s | Exit s | RSS MB | RSS MB per policy | System J | J per solved | Goal | Verified s, blocks 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 0.0043 | 0.305 | 25.2 | 1.58 | 10.3 | 0.64 | 95.00% | 0.343 / 0.346 |
| Empty 8 | JAX + adapter | 1.2414 | 6.103 | 604.6 | 37.79 | 173.5 | 11.20 | 95.00% | 4.884 / — |
| DoorKey | Metal | 0.0055 | 0.326 | 25.2 | 1.58 | 27.7 | 2.77 | 70.00% | 1.229 / — |
| DoorKey | JAX + adapter | 0.9429 | 5.054 | 593.7 | 37.11 | 120.9 | 10.51 | 70.00% | 5.657 / 6.251 |
| FourRooms | Metal | 0.0031 | 0.353 | 25.2 | 1.57 | 15.2 | 5.07 | 60.00% | — / — |
| FourRooms | JAX + adapter | 1.0095 | 5.684 | 572.8 | 35.80 | 123.4 | 61.69 | 60.00% | — / — |
| KeyCorridor | Metal | 0.0028 | 0.390 | 25.2 | 1.58 | 23.3 | 46.63 | 50.00% | — / — |
| KeyCorridor | JAX + adapter | 0.9938 | 5.074 | 590.3 | 36.89 | 115.4 | 230.85 | 50.00% | — / — |
| Dynamic Obstacles | Metal | 0.0033 | 0.494 | 25.2 | 1.58 | 17.4 | 2.05 | 70.00% | — / — |
| Dynamic Obstacles | JAX + adapter | 0.6598 | 4.501 | 574.2 | 35.89 | 84.7 | 9.96 | 70.00% | — / — |
| SimpleCrossing | Metal | 0.0030 | 0.302 | 25.2 | 1.58 | 17.1 | — | 85.00% | — / — |
| SimpleCrossing | JAX + adapter | 1.0504 | 5.403 | 594.3 | 37.14 | 133.7 | 267.33 | 85.00% | — / — |

### 1,000,000 decisions per learner

| Task | Backend | Decisions | Updates | Train s | M/s | Per learner/s | Policies/min | Launch to train end s | CPU eval s | Through score s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 16,000,000 | 40,000 | 2.620 | 6.108 | 381744 | 366.5 | 2.651 | 0.033 | 2.693 |
| Empty 8 | JAX + adapter | 16,000,000 | 40,000 | 22.761 | 0.703 | 43935 | 42.2 | 25.149 | 0.033 | 25.456 |
| DoorKey | Metal | 16,000,000 | 40,000 | 2.806 | 5.703 | 356413 | 342.2 | 2.840 | 0.305 | 3.161 |
| DoorKey | JAX + adapter | 16,000,000 | 40,000 | 23.546 | 0.680 | 42470 | 40.8 | 26.106 | 0.412 | 26.808 |
| FourRooms | Metal | 16,000,000 | 40,000 | 3.466 | 4.616 | 288494 | 277.0 | 3.491 | 0.130 | 3.629 |
| FourRooms | JAX + adapter | 16,000,000 | 40,000 | 30.804 | 0.519 | 32464 | 31.2 | 33.239 | 0.131 | 33.648 |
| KeyCorridor | Metal | 16,000,000 | 40,000 | 3.714 | 4.308 | 269272 | 258.5 | 3.746 | 0.288 | 4.059 |
| KeyCorridor | JAX + adapter | 16,000,000 | 40,000 | 24.929 | 0.642 | 40113 | 38.5 | 27.432 | 0.296 | 28.020 |
| Dynamic Obstacles | Metal | 16,000,000 | 40,000 | 4.344 | 3.683 | 230190 | 221.0 | 4.370 | 0.137 | 4.531 |
| Dynamic Obstacles | JAX + adapter | 16,000,000 | 40,000 | 23.437 | 0.683 | 42667 | 41.0 | 25.382 | 0.104 | 25.749 |
| SimpleCrossing | Metal | 16,000,000 | 40,000 | 2.559 | 6.252 | 390740 | 375.1 | 2.585 | 0.192 | 2.790 |
| SimpleCrossing | JAX + adapter | 16,000,000 | 40,000 | 23.040 | 0.694 | 43402 | 41.7 | 25.335 | 0.208 | 25.808 |

Time to the task success gate uses the single final CPU check in each block. A dash in either block indicates censoring at that budget. Peak RSS is the larger host process counter, which does not capture the full Metal unified-memory footprint. Do not compare these RSS values as GPU memory. J per solved policy divides combined launch-through-score PSTR energy by the total number reaching the individual gate. This includes the cost of unsuccessful policies. If any sample interval lacks coverage or no policy reaches the gate, this ratio is omitted.

| Task | Backend | Compile s | Exit s | RSS MB | RSS MB per policy | System J | J per solved | Goal | Verified s, blocks 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | Metal | 0.0058 | 2.659 | 25.2 | 1.58 | 53.2 | 3.32 | 95.00% | 2.716 / 2.671 |
| Empty 8 | JAX + adapter | 1.0738 | 25.421 | 778.5 | 48.66 | 625.9 | 39.12 | 95.00% | 25.954 / 24.958 |
| DoorKey | Metal | 0.0047 | 2.854 | 25.3 | 1.58 | 62.5 | 4.03 | 70.00% | 3.095 / 3.228 |
| DoorKey | JAX + adapter | 1.0792 | 26.394 | 769.9 | 48.12 | 660.1 | 45.52 | 70.00% | 28.189 / 25.427 |
| FourRooms | Metal | 0.0032 | 3.498 | 25.3 | 1.58 | 77.5 | 4.84 | 60.00% | 3.622 / 3.636 |
| FourRooms | JAX + adapter | 1.0594 | 33.514 | 766.0 | 47.87 | 812.8 | 50.80 | 60.00% | 32.482 / 34.815 |
| KeyCorridor | Metal | 0.0035 | 3.768 | 25.2 | 1.58 | 68.9 | 4.45 | 50.00% | 4.080 / 4.038 |
| KeyCorridor | JAX + adapter | 1.0031 | 27.722 | 768.3 | 48.02 | 675.2 | 45.01 | 50.00% | 29.719 / 26.321 |
| Dynamic Obstacles | Metal | 0.0042 | 4.389 | 25.2 | 1.58 | 74.6 | 4.66 | 70.00% | 4.530 / 4.533 |
| Dynamic Obstacles | JAX + adapter | 0.6956 | 25.643 | 765.2 | 47.83 | 564.0 | 35.25 | 70.00% | 24.705 / 26.792 |
| SimpleCrossing | Metal | 0.0031 | 2.596 | 25.2 | 1.58 | 51.7 | 3.33 | 85.00% | 2.786 / 2.794 |
| SimpleCrossing | JAX + adapter | 0.9664 | 25.598 | 764.8 | 47.80 | 616.4 | 42.51 | 85.00% | 25.999 / 25.616 |

## Diagnostic batch

Before timing, the six task fixtures replayed 9,600 decisions using identical initial weights, inputs, recorded actions and old log probabilities. Observations, rewards, episode boundaries and shared-draw CDF choices agreed. The natural rollouts included 199 resets. The checks used a single unpermuted full minibatch to isolate the arithmetic. These diagnostics do not imply identical stochastic training trajectories.

| Max absolute error | First pass | Second pass | Limit |
|---|---:|---:|---:|
| value | 1.34e-07 | 2.38e-07 | 5e-06 |
| logp | 4.77e-07 | same behavior logp | 5e-06 |
| adv | 2.38e-07 | 2.94e-07 | 1e-05 |
| target | 1.79e-07 | 1.79e-07 | 1e-05 |
| head | 7.15e-07 | 9.54e-07 | 2e-05 |
| gradient | 4.47e-08 | 3.54e-08 | 3e-05 |
| weights | 5.11e-07 | 5.21e-07 | 5e-05 |
| momentum | 4.66e-09 | 4.66e-09 | 1e-05 |
| variance | 6.82e-12 | 7.28e-12 | 1e-06 |
