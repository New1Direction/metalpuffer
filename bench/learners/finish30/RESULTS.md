# Further measurements on the slower workloads

[Frozen design](PLAN.md) · [Reproduction](README.md) · [Original measurements](../experiments/SUSTAINED.md)

The starting point is the four tasks whose median process time exceeded 30 s in the original sustained trials. On MultiRoom the question is whether the same training can run faster. On the other tasks, a new schedule spends fewer PPO passes later in training. Those are different workloads from the original. Timing includes all 512 million training decisions in every population, even if the learners miss their targets.

| Task | Candidate | Learning checks | Train <30 | Verified <30 | Exit <30 | Median training rate gain | 95% CI (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KeyCorridor | 3 → 2 | 4/4 | pass | pass | pass | +20.95% | [20.59, 22.95] |
| MultiRoom | both | 4/4 | pass | pass | pass | +60.21% | [59.42, 61.81] |
| Memory | 4 → 3 → 2 | 4/4 | pass | pass | pass | +37.00% | [35.74, 39.82] |
| Obstructed Maze | 4 → 3 → 2 | 4/4 | pass | pass | pass | +36.18% | [34.40, 38.43] |

A pass for a clock requires all ten candidate processes under 30 s and all four quality comparisons for the task. Rate intervals resample ten paired processes 20,000 times. They describe this session on a used base M4. CPU launch, compilation and setup, seven synchronized evaluations of 100 games per learner, and output through the score are included in verified time. Exit also includes process completion.

The audit checked 2,208 processes in 40 fresh paired groups. All 97,280 expected policy comparisons with the reference matched exactly, as did 14,336 checkpoint comparisons with individually launched candidate learners. Control and candidate output must agree in every non-clock field through decision 249,504 for schedules and through the final decision on MultiRoom.

The MultiRoom candidate was faster in 10/10 full runs. The decision under the predeclared rule was **retain**.

## MultiRoom kernel selection

The [reference](https://github.com/New1Direction/metalpuffer/tree/0f05d5107bfe01aefe15aa0f686343653c3f236a) uses the corrected observation cache. The development trials reuse the original development seeds. Each timing includes 131,072 decisions per policy. The isolated profiles use 8,192 and are excluded from timing selection. The launch counts are per candidate and each candidate shares the same control.

Across 4,654 accepted choices of room parameters and 167,544 agent and goal combinations, the largest coordinate separation was 4 cells. The tensor check compares the activations, gradients, actor weights, episode scores and training records for eight encoder, precision and architecture combinations, with 96 full checkpoints per variant.

| Learners | Variant | Control M/s | Variant M/s | Median gain | Faster | Drift cases | Tensors and snapshots | Rollout ms, control | Rollout ms, variant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | constant | 0.25 | 0.31 | +28.33% | 8 | 0 | pass | 22.19 | 19.01 |
| 1 | window | 0.25 | 0.40 | +61.87% | 8 | 0 | pass | 22.19 | 17.60 |
| 1 | both | 0.25 | 0.54 | +121.18% | 8 | 0 | pass | 22.19 | 15.42 |
| 512 | constant | 20.25 | 22.64 | +11.71% | 8 | 0 | pass | 67.56 | 49.55 |
| 512 | window | 20.25 | 27.41 | +35.33% | 8 | 0 | pass | 67.56 | 45.56 |
| 512 | both | 20.25 | 30.99 | +52.85% | 8 | 0 | pass | 67.56 | 44.19 |

Selected `both` for the separate paired runs.

## Training and process timings

F is the original workload and C is the candidate. Durations are seconds. Training includes completed GPU work. Repeated runs use fresh processes on an already used system.

| Task | Arm | Clock | Median | Range | Under 60 | Under 30 | Under 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KeyCorridor | F | train | 33.388 | 32.821–34.613 | 10 | 0 | 0 |
| KeyCorridor | F | verified | 34.413 | 33.802–35.786 | 10 | 0 | 0 |
| KeyCorridor | F | exit | 34.421 | 33.810–35.793 | 10 | 0 | 0 |
| KeyCorridor | C | train | 27.468 | 26.960–28.700 | 10 | 10 | 0 |
| KeyCorridor | C | verified | 28.481 | 27.879–29.693 | 10 | 10 | 0 |
| KeyCorridor | C | exit | 28.490 | 27.887–29.701 | 10 | 10 | 0 |
| MultiRoom | F | train | 28.881 | 28.541–29.634 | 10 | 10 | 0 |
| MultiRoom | F | verified | 29.166 | 28.786–29.887 | 10 | 10 | 0 |
| MultiRoom | F | exit | 29.172 | 28.791–29.893 | 10 | 10 | 0 |
| MultiRoom | C | train | 17.963 | 17.859–18.402 | 10 | 10 | 0 |
| MultiRoom | C | verified | 18.228 | 18.089–18.694 | 10 | 10 | 0 |
| MultiRoom | C | exit | 18.234 | 18.094–18.699 | 10 | 10 | 0 |
| Memory | F | train | 37.986 | 37.209–40.679 | 10 | 0 | 0 |
| Memory | F | verified | 38.358 | 37.540–41.011 | 10 | 0 | 0 |
| Memory | F | exit | 38.368 | 37.546–41.018 | 10 | 0 | 0 |
| Memory | C | train | 27.770 | 27.123–29.623 | 10 | 10 | 0 |
| Memory | C | verified | 28.113 | 27.511–29.941 | 10 | 10 | 0 |
| Memory | C | exit | 28.121 | 27.518–29.949 | 10 | 10 | 0 |
| Obstructed Maze | F | train | 35.335 | 34.695–37.960 | 10 | 0 | 0 |
| Obstructed Maze | F | verified | 36.452 | 35.761–39.141 | 10 | 0 | 0 |
| Obstructed Maze | F | exit | 36.463 | 35.772–39.168 | 10 | 0 | 0 |
| Obstructed Maze | C | train | 26.191 | 25.511–27.045 | 10 | 10 | 0 |
| Obstructed Maze | C | verified | 27.323 | 26.632–28.139 | 10 | 10 | 0 |
| Obstructed Maze | C | exit | 27.332 | 26.644–28.149 | 10 | 10 | 0 |

## Paired quality

Both means must reach the task success gate and both returns must beat uniform. The pointwise 95% intervals resample whole seed pairs 20,000 times. The required lower bounds are −2 percentage points for success and 0.98 for relative return. Each comparison uses 5,120 pairs against the original policy training or 512 against separate candidate processes.

| Task | Decisions | Control | Win Δ (pp) | 95% CI | Return ratio | 95% CI | Absolute | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KeyCorridor | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| KeyCorridor | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| KeyCorridor | 1,000,000 | fixed | 0.020 | [-0.022, 0.080] | 0.9981 | [0.9977, 0.9987] | yes | yes |
| KeyCorridor | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| MultiRoom | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| MultiRoom | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| MultiRoom | 1,000,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| MultiRoom | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Memory | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Memory | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Memory | 1,000,000 | fixed | -0.106 | [-0.198, -0.015] | 0.9988 | [0.9978, 0.9997] | yes | yes |
| Memory | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Obstructed Maze | 100,000 | fixed | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Obstructed Maze | 100,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |
| Obstructed Maze | 1,000,000 | fixed | -0.143 | [-0.161, -0.125] | 0.9867 | [0.9864, 0.9870] | yes | yes |
| Obstructed Maze | 1,000,000 | single | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | yes |

## Final outcomes

Each arm includes all 5,120 final policies, even those with no wins. The bottom decile is ranked separately for each metric.

| Task | Arm | Target | Wins | Bottom wins | Misses | Zero wins | Mean return | Median | SD | Bottom return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KeyCorridor | F | 50.00% | 99.90% | 99.03% | 3 | 3 | 0.9142 | 0.9152 | 0.0226 | 0.9000 |
| KeyCorridor | C | 50.00% | 99.92% | 99.22% | 1 | 1 | 0.9125 | 0.9134 | 0.0137 | 0.9000 |
| MultiRoom | F | 60.00% | 99.71% | 97.05% | 15 | 14 | 0.8390 | 0.8423 | 0.0462 | 0.8026 |
| MultiRoom | C | 60.00% | 99.71% | 97.05% | 15 | 14 | 0.8390 | 0.8423 | 0.0462 | 0.8026 |
| Memory | F | 80.00% | 99.79% | 97.88% | 23 | 1 | 0.9783 | 0.9810 | 0.0306 | 0.9569 |
| Memory | C | 80.00% | 99.68% | 96.81% | 36 | 0 | 0.9771 | 0.9807 | 0.0363 | 0.9462 |
| Obstructed Maze | F | 50.00% | 99.82% | 98.76% | 0 | 0 | 0.8864 | 0.8876 | 0.0090 | 0.8678 |
| Obstructed Maze | C | 50.00% | 99.68% | 98.35% | 0 | 0 | 0.8746 | 0.8759 | 0.0124 | 0.8496 |

## Resources

Training rates are medians in millions of decisions per second. Memory is the largest physical footprint. Local PSTR estimates include all system activity. Energy per successful policy divides total energy through exit by the number of policies meeting the task target, including the energy of unsuccessful attempts in the numerator. A dash indicates missing coverage or no success.

| Task | Arm | Training M/s | Updates per launch | Gradient samples | Peak MB | Energy coverage | Median J/M | J per success | Peak thermal code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KeyCorridor | F | 15.33 | 1,502,208 | 1,536,000,000 | 518.6 | 10/10 train, 10/10 exit | 2.368 | 2.552 | 0 |
| KeyCorridor | C | 18.64 | 1,126,400 | 1,151,746,048 | 518.5 | 10/10 train, 10/10 exit | 2.108 | 2.113 | 0 |
| MultiRoom | F | 17.73 | 1,001,472 | 1,024,000,000 | 399.3 | 10/10 train, 10/10 exit | 1.712 | 1.722 | 0 |
| MultiRoom | C | 28.50 | 1,001,472 | 1,024,000,000 | 399.4 | 10/10 train, 10/10 exit | 1.090 | 1.122 | 0 |
| Memory | F | 13.48 | 2,002,944 | 2,048,000,000 | 564.5 | 10/10 train, 10/10 exit | 2.821 | 2.873 | 0 |
| Memory | C | 18.44 | 1,376,768 | 1,407,746,048 | 564.4 | 10/10 train, 10/10 exit | 2.083 | 2.110 | 0 |
| Obstructed Maze | F | 14.49 | 1,003,520 | 2,048,000,000 | 812.1 | 10/10 train, 10/10 exit | 2.553 | 2.759 | 0 |
| Obstructed Maze | C | 19.55 | 689,664 | 1,407,746,048 | 812.1 | 10/10 train, 10/10 exit | 1.904 | 2.069 | 0 |

## All pairs in launch order

The raw records are omitted. The 100K columns are identical in the two arms by design. Every mean contributes to the pooled analysis.

| Block | Task | First seed | First arm | F train | C train | F verified | C verified | F exit | C exit | 100K wins | F 1M wins | C 1M wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | MultiRoom | 19090001 | C | 28.863 | 17.978 | 29.111 | 18.214 | 29.116 | 18.219 | 97.26% | 99.41% | 99.41% |
| 0 | KeyCorridor | 19050001 | F | 34.613 | 28.700 | 35.786 | 29.693 | 35.793 | 29.701 | 85.59% | 99.95% | 99.93% |
| 0 | Obstructed Maze | 19150001 | F | 34.766 | 26.160 | 36.044 | 27.305 | 36.055 | 27.314 | 54.90% | 99.79% | 99.64% |
| 0 | Memory | 19100001 | C | 38.093 | 28.064 | 38.463 | 28.628 | 38.474 | 28.635 | 81.12% | 99.80% | 99.50% |
| 1 | KeyCorridor | 19050513 | C | 33.738 | 27.145 | 34.769 | 28.205 | 34.777 | 28.216 | 87.51% | 99.75% | 99.95% |
| 1 | Obstructed Maze | 19150513 | F | 36.355 | 26.263 | 37.446 | 27.340 | 37.455 | 27.350 | 54.59% | 99.81% | 99.68% |
| 1 | MultiRoom | 19090513 | F | 28.541 | 17.859 | 28.786 | 18.089 | 28.791 | 18.094 | 97.85% | 99.80% | 99.80% |
| 1 | Memory | 19100513 | F | 37.832 | 27.891 | 38.149 | 28.186 | 38.158 | 28.193 | 82.12% | 99.74% | 99.62% |
| 2 | Memory | 19101025 | F | 39.279 | 28.106 | 39.603 | 28.454 | 39.611 | 28.461 | 80.82% | 99.75% | 99.72% |
| 2 | MultiRoom | 19091025 | C | 28.600 | 17.940 | 28.862 | 18.187 | 28.867 | 18.192 | 97.31% | 99.42% | 99.42% |
| 2 | KeyCorridor | 19051025 | F | 33.270 | 27.514 | 34.293 | 28.532 | 34.302 | 28.539 | 86.99% | 99.97% | 99.95% |
| 2 | Obstructed Maze | 19151025 | F | 36.488 | 26.580 | 37.645 | 27.712 | 37.656 | 27.723 | 54.40% | 99.85% | 99.69% |
| 3 | MultiRoom | 19091537 | F | 29.634 | 18.402 | 29.887 | 18.694 | 29.893 | 18.699 | 98.85% | 100.00% | 100.00% |
| 3 | Memory | 19101537 | C | 37.880 | 27.649 | 38.253 | 28.040 | 38.262 | 28.049 | 81.74% | 99.91% | 99.66% |
| 3 | Obstructed Maze | 19151537 | C | 35.470 | 26.013 | 36.569 | 27.135 | 36.580 | 27.150 | 55.40% | 99.83% | 99.66% |
| 3 | KeyCorridor | 19051537 | C | 33.351 | 27.422 | 34.388 | 28.440 | 34.396 | 28.449 | 86.30% | 99.99% | 99.94% |
| 4 | Obstructed Maze | 19152049 | C | 37.960 | 26.222 | 39.141 | 27.382 | 39.168 | 27.393 | 55.29% | 99.83% | 99.69% |
| 4 | Memory | 19102049 | C | 40.679 | 29.623 | 41.011 | 29.941 | 41.018 | 29.949 | 80.84% | 99.72% | 99.56% |
| 4 | KeyCorridor | 19052049 | C | 33.409 | 27.728 | 34.438 | 28.763 | 34.446 | 28.780 | 86.26% | 99.96% | 99.93% |
| 4 | MultiRoom | 19092049 | C | 29.021 | 18.207 | 29.341 | 18.514 | 29.346 | 18.520 | 97.83% | 99.60% | 99.60% |
| 5 | Obstructed Maze | 19152561 | F | 35.200 | 25.899 | 36.335 | 27.019 | 36.346 | 27.030 | 54.42% | 99.82% | 99.68% |
| 5 | Memory | 19102561 | F | 37.512 | 27.382 | 37.887 | 27.729 | 37.893 | 27.737 | 82.15% | 99.84% | 99.83% |
| 5 | MultiRoom | 19092561 | C | 28.870 | 18.058 | 29.141 | 18.344 | 29.146 | 18.350 | 98.55% | 99.80% | 99.80% |
| 5 | KeyCorridor | 19052561 | F | 33.481 | 28.507 | 34.449 | 29.514 | 34.457 | 29.528 | 87.47% | 99.94% | 99.95% |
| 6 | Memory | 19103073 | F | 38.599 | 27.123 | 38.956 | 27.511 | 38.967 | 27.518 | 81.49% | 99.73% | 99.68% |
| 6 | Obstructed Maze | 19153073 | C | 34.695 | 25.511 | 35.761 | 26.632 | 35.772 | 26.644 | 54.44% | 99.80% | 99.66% |
| 6 | MultiRoom | 19093073 | C | 28.892 | 17.903 | 29.192 | 18.214 | 29.197 | 18.220 | 98.99% | 100.00% | 100.00% |
| 6 | KeyCorridor | 19053073 | C | 32.858 | 27.008 | 33.802 | 27.968 | 33.810 | 27.976 | 86.95% | 99.77% | 99.76% |
| 7 | Memory | 19103585 | F | 37.209 | 28.079 | 37.540 | 28.412 | 37.546 | 28.423 | 82.74% | 99.91% | 99.92% |
| 7 | MultiRoom | 19093585 | F | 29.163 | 17.938 | 29.522 | 18.216 | 29.527 | 18.221 | 97.19% | 99.02% | 99.02% |
| 7 | KeyCorridor | 19053585 | F | 32.821 | 27.193 | 33.832 | 28.175 | 33.841 | 28.184 | 86.80% | 99.77% | 99.94% |
| 7 | Obstructed Maze | 19153585 | F | 34.818 | 27.045 | 35.916 | 28.139 | 35.925 | 28.149 | 55.34% | 99.81% | 99.71% |
| 8 | Obstructed Maze | 19154097 | C | 35.183 | 25.995 | 36.287 | 27.105 | 36.299 | 27.114 | 55.12% | 99.79% | 99.71% |
| 8 | MultiRoom | 19094097 | F | 29.439 | 17.948 | 29.717 | 18.241 | 29.723 | 18.246 | 98.36% | 99.99% | 99.99% |
| 8 | Memory | 19104097 | C | 37.623 | 27.639 | 37.915 | 27.939 | 37.922 | 27.947 | 82.81% | 99.90% | 99.91% |
| 8 | KeyCorridor | 19054097 | C | 33.591 | 26.960 | 34.520 | 27.879 | 34.528 | 27.887 | 87.63% | 99.97% | 99.94% |
| 9 | KeyCorridor | 19054609 | F | 33.368 | 27.580 | 34.294 | 28.522 | 34.302 | 28.530 | 86.16% | 99.96% | 99.94% |
| 9 | Memory | 19104609 | C | 39.177 | 27.299 | 39.533 | 27.674 | 39.539 | 27.683 | 79.26% | 99.58% | 99.42% |
| 9 | Obstructed Maze | 19154609 | C | 37.604 | 26.976 | 38.748 | 28.075 | 38.760 | 28.086 | 55.73% | 99.87% | 99.65% |
| 9 | MultiRoom | 19094609 | F | 28.663 | 18.309 | 28.946 | 18.558 | 28.951 | 18.574 | 98.67% | 100.00% | 100.00% |
