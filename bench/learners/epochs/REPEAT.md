# Repeated 512-policy trials with fewer late PPO passes

[Design](REPEAT_PLAN.md) · [First experiment](RESULTS.md) · [Reproduction](README.md#repeated-pairs) · [Measurements](../raw/epoch-repeat)

This experiment keeps two late PPO passes on Memory and KeyCorridor. Obstructed Maze uses three because the two-pass version missed its return gate in the first experiment. The schedules change the optimization cost. They are separate from the original [fixed-workload results](../experiments/STABILITY.md).

All 1,656 launches were checked on the same M4. Each of the 30 paired groups used fresh training seeds, one million decisions per learner, 16 environments per policy and 100 held-out games at seven checkpoints. The 46,080 pre-switch checkpoint comparisons matched exactly, as did all 10,752 comparisons with separate one-learner runs in the first round. Trained evaluations totaled 22,579,200 games. Another 3,072,000 games measured uniform and initial policies. Each pair shares its evaluation keys.

## Repeated 30-second test

Each clock gets a pass only if all ten scheduled processes finish within 30 s on that clock and all four learning checks pass for the task. The median saving uses the ten paired fractional reductions in training time. Its 95% interval resamples entire process pairs. The verified clock stops at the final reported score and includes launch, setup and all evaluations.

| Task | PPO passes | Learning | Training | Verified | Exit | Median saving | 95% CI (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory | 4 → 2 | 4/4 | pass | pass | pass | 39.46% | [39.13, 39.55] |
| KeyCorridor | 3 → 2 | 4/4 | pass | pass | pass | 22.01% | [21.58, 22.37] |
| Obstructed Maze | 4 → 3 | 4/4 | pass | miss | miss | 19.69% | [19.11, 19.94] |

## Complete process timings

All durations are seconds. Each row counts ten separate 512-learner launches.

| Task | Arm | Clock | Median | Range | Under 60 | Under 30 | Under 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory | fixed | train | 37.829 | 37.208–38.071 | 10 | 0 | 0 |
| Memory | fixed | verified | 38.194 | 37.544–38.412 | 10 | 0 | 0 |
| Memory | fixed | exit | 38.202 | 37.551–38.421 | 10 | 0 | 0 |
| Memory | scheduled | train | 22.869 | 22.650–23.087 | 10 | 10 | 0 |
| Memory | scheduled | verified | 23.258 | 23.066–23.428 | 10 | 10 | 0 |
| Memory | scheduled | exit | 23.265 | 23.074–23.435 | 10 | 10 | 0 |
| KeyCorridor | fixed | train | 33.214 | 32.853–33.585 | 10 | 0 | 0 |
| KeyCorridor | fixed | verified | 34.227 | 33.873–34.602 | 10 | 0 | 0 |
| KeyCorridor | fixed | exit | 34.236 | 33.883–34.611 | 10 | 0 | 0 |
| KeyCorridor | scheduled | train | 25.920 | 25.766–26.063 | 10 | 10 | 0 |
| KeyCorridor | scheduled | verified | 26.954 | 26.764–27.109 | 10 | 10 | 0 |
| KeyCorridor | scheduled | exit | 26.963 | 26.773–27.119 | 10 | 10 | 0 |
| Obstructed Maze | fixed | train | 36.181 | 34.919–36.391 | 10 | 0 | 0 |
| Obstructed Maze | fixed | verified | 37.326 | 36.097–37.531 | 10 | 0 | 0 |
| Obstructed Maze | fixed | exit | 37.337 | 36.111–37.545 | 10 | 0 | 0 |
| Obstructed Maze | scheduled | train | 28.989 | 28.248–29.382 | 10 | 10 | 0 |
| Obstructed Maze | scheduled | verified | 30.158 | 29.402–30.576 | 10 | 3 | 0 |
| Obstructed Maze | scheduled | exit | 30.170 | 29.417–30.590 | 10 | 3 | 0 |

## Quality

The scheduled arm is compared to 5,120 fixed-epoch policies per task and to 512 standalone scheduled policies per task. Use the same two-sided paired 95% intervals, absolute success and uniform gates, minimum return ratio of 0.98 and minimum success difference of −2 percentage points. Each interval resamples whole policies. The 100K mark is part of the 1M schedule.

| Task | Checkpoint | Control | Win Δ (pp) | 95% CI | Return ratio | 95% CI | Absolute | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| Memory | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| Memory | 1,000,000 | fixed | -0.219 | [-0.355, -0.080] | 0.9973 | [0.9959, 0.9987] | pass | pass |
| Memory | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| KeyCorridor | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| KeyCorridor | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| KeyCorridor | 1,000,000 | fixed | -0.025 | [-0.102, 0.052] | 0.9970 | [0.9963, 0.9978] | pass | pass |
| KeyCorridor | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| Obstructed Maze | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| Obstructed Maze | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| Obstructed Maze | 1,000,000 | fixed | -0.114 | [-0.133, -0.095] | 0.9900 | [0.9897, 0.9904] | pass | pass |
| Obstructed Maze | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |

## Final outcomes

Each arm has 5,120 policies. Bottom deciles use the 512 lowest values of each metric separately.

| Task | Arm | Mean wins | Bottom wins | Meet target | Zero wins | Mean return | Median | SD | Bottom return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory | fixed | 99.74% | 97.44% | 5091 | 1 | 0.9778 | 0.9810 | 0.0332 | 0.9526 |
| Memory | scheduled | 99.53% | 95.25% | 5064 | 0 | 0.9752 | 0.9794 | 0.0436 | 0.9301 |
| KeyCorridor | fixed | 99.92% | 99.16% | 5118 | 1 | 0.9142 | 0.9151 | 0.0187 | 0.9012 |
| KeyCorridor | scheduled | 99.89% | 98.91% | 5118 | 2 | 0.9115 | 0.9127 | 0.0189 | 0.8966 |
| Obstructed Maze | fixed | 99.82% | 98.76% | 5120 | 0 | 0.8863 | 0.8877 | 0.0089 | 0.8681 |
| Obstructed Maze | scheduled | 99.71% | 98.47% | 5120 | 0 | 0.8775 | 0.8790 | 0.0113 | 0.8546 |

## Every timing pair

Each link gives all training, evaluation, energy and memory records in order. F and S denote fixed and scheduled epochs. An asterisk marks a group mean below its absolute success target. The decision above uses the registered pooled comparisons and separately reports the first 512 standalone pairs.

| Group | Task | First | F train s | S train s | S M/s | S verified s | S exit s | F 100K | S 100K | F 1M | S 1M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | [Memory](../raw/epoch-repeat/group-00/memory.jsonl.gz) | F | 37.240 | 22.716 | 22.54 | 23.112 | 23.123 | 81.27% | 81.27% | 99.68% | 99.45% |
| 0 | [KeyCorridor](../raw/epoch-repeat/group-00/keycorridor.jsonl.gz) | S | 32.853 | 25.825 | 19.83 | 26.903 | 26.917 | 87.02% | 87.02% | 99.96% | 99.95% |
| 0 | [Obstructed Maze](../raw/epoch-repeat/group-00/obstructedmaze.jsonl.gz) | F | 34.994 | 28.297 | 18.09 | 29.450 | 29.461 | 55.50% | 55.50% | 99.81% | 99.72% |
| 1 | [Memory](../raw/epoch-repeat/group-01/memory.jsonl.gz) | S | 37.208 | 22.650 | 22.60 | 23.066 | 23.074 | 81.02% | 81.02% | 99.96% | 99.45% |
| 1 | [KeyCorridor](../raw/epoch-repeat/group-01/keycorridor.jsonl.gz) | F | 32.856 | 25.766 | 19.87 | 26.764 | 26.773 | 87.09% | 87.09% | 99.96% | 99.91% |
| 1 | [Obstructed Maze](../raw/epoch-repeat/group-01/obstructedmaze.jsonl.gz) | S | 34.919 | 28.248 | 18.13 | 29.402 | 29.417 | 55.46% | 55.46% | 99.85% | 99.70% |
| 2 | [Memory](../raw/epoch-repeat/group-02/memory.jsonl.gz) | F | 37.437 | 22.786 | 22.47 | 23.159 | 23.165 | 81.85% | 81.85% | 99.75% | 99.37% |
| 2 | [KeyCorridor](../raw/epoch-repeat/group-02/keycorridor.jsonl.gz) | S | 33.051 | 25.844 | 19.81 | 26.905 | 26.914 | 86.09% | 86.09% | 99.95% | 99.74% |
| 2 | [Obstructed Maze](../raw/epoch-repeat/group-02/obstructedmaze.jsonl.gz) | F | 35.684 | 28.876 | 17.73 | 30.015 | 30.027 | 55.54% | 55.54% | 99.85% | 99.71% |
| 3 | [Memory](../raw/epoch-repeat/group-03/memory.jsonl.gz) | S | 37.671 | 22.812 | 22.44 | 23.210 | 23.218 | 81.51% | 81.51% | 99.82% | 99.76% |
| 3 | [KeyCorridor](../raw/epoch-repeat/group-03/keycorridor.jsonl.gz) | F | 32.989 | 25.894 | 19.77 | 26.928 | 26.937 | 87.58% | 87.58% | 99.75% | 99.91% |
| 3 | [Obstructed Maze](../raw/epoch-repeat/group-03/obstructedmaze.jsonl.gz) | S | 35.940 | 28.699 | 17.84 | 29.882 | 29.894 | 54.67% | 54.67% | 99.84% | 99.69% |
| 4 | [Memory](../raw/epoch-repeat/group-04/memory.jsonl.gz) | F | 37.777 | 22.857 | 22.40 | 23.258 | 23.264 | 80.72% | 80.72% | 99.76% | 99.39% |
| 4 | [KeyCorridor](../raw/epoch-repeat/group-04/keycorridor.jsonl.gz) | S | 33.080 | 25.917 | 19.76 | 26.956 | 26.964 | 86.62% | 86.62% | 99.96% | 99.94% |
| 4 | [Obstructed Maze](../raw/epoch-repeat/group-04/obstructedmaze.jsonl.gz) | F | 36.123 | 28.982 | 17.67 | 30.143 | 30.154 | 55.84% | 55.84% | 99.80% | 99.71% |
| 5 | [Memory](../raw/epoch-repeat/group-05/memory.jsonl.gz) | S | 37.882 | 22.881 | 22.38 | 23.257 | 23.266 | 82.14% | 82.14% | 99.73% | 99.38% |
| 5 | [KeyCorridor](../raw/epoch-repeat/group-05/keycorridor.jsonl.gz) | F | 33.347 | 25.936 | 19.74 | 26.968 | 26.976 | 86.81% | 86.81% | 99.96% | 99.93% |
| 5 | [Obstructed Maze](../raw/epoch-repeat/group-05/obstructedmaze.jsonl.gz) | S | 36.306 | 28.995 | 17.66 | 30.173 | 30.186 | 55.35% | 55.35% | 99.82% | 99.71% |
| 6 | [Memory](../raw/epoch-repeat/group-06/memory.jsonl.gz) | F | 37.942 | 22.964 | 22.30 | 23.331 | 23.340 | 81.60% | 81.60% | 99.70% | 99.53% |
| 6 | [KeyCorridor](../raw/epoch-repeat/group-06/keycorridor.jsonl.gz) | S | 33.393 | 25.923 | 19.75 | 26.953 | 26.962 | 87.27% | 87.27% | 99.77% | 99.75% |
| 6 | [Obstructed Maze](../raw/epoch-repeat/group-06/obstructedmaze.jsonl.gz) | F | 36.338 | 29.168 | 17.55 | 30.412 | 30.427 | 54.93% | 54.93% | 99.81% | 99.72% |
| 7 | [Memory](../raw/epoch-repeat/group-07/memory.jsonl.gz) | S | 38.003 | 22.943 | 22.32 | 23.309 | 23.315 | 81.00% | 81.00% | 99.62% | 99.72% |
| 7 | [KeyCorridor](../raw/epoch-repeat/group-07/keycorridor.jsonl.gz) | F | 33.515 | 26.037 | 19.66 | 27.070 | 27.079 | 87.95% | 87.95% | 99.94% | 99.92% |
| 7 | [Obstructed Maze](../raw/epoch-repeat/group-07/obstructedmaze.jsonl.gz) | S | 36.391 | 29.210 | 17.53 | 30.347 | 30.364 | 54.65% | 54.65% | 99.80% | 99.71% |
| 8 | [Memory](../raw/epoch-repeat/group-08/memory.jsonl.gz) | F | 37.964 | 23.087 | 22.18 | 23.428 | 23.435 | 83.71% | 83.71% | 99.64% | 99.80% |
| 8 | [KeyCorridor](../raw/epoch-repeat/group-08/keycorridor.jsonl.gz) | S | 33.559 | 25.982 | 19.71 | 27.011 | 27.019 | 87.61% | 87.61% | 99.97% | 99.94% |
| 8 | [Obstructed Maze](../raw/epoch-repeat/group-08/obstructedmaze.jsonl.gz) | F | 36.240 | 29.382 | 17.43 | 30.576 | 30.590 | 54.60% | 54.60% | 99.82% | 99.69% |
| 9 | [Memory](../raw/epoch-repeat/group-09/memory.jsonl.gz) | S | 38.071 | 23.018 | 22.24 | 23.350 | 23.357 | 81.93% | 81.93% | 99.79% | 99.40% |
| 9 | [KeyCorridor](../raw/epoch-repeat/group-09/keycorridor.jsonl.gz) | F | 33.585 | 26.063 | 19.64 | 27.109 | 27.119 | 85.95% | 85.95% | 99.96% | 99.92% |
| 9 | [Obstructed Maze](../raw/epoch-repeat/group-09/obstructedmaze.jsonl.gz) | S | 36.383 | 29.238 | 17.51 | 30.494 | 30.503 | 54.30% | 54.30% | 99.81% | 99.71% |
