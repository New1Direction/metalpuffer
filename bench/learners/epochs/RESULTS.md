# Two PPO passes after 100,000 decisions

[Protocol](PLAN.md) · [Reproduction](README.md) · [Pilot records](../raw/epochs-pilot) · [Confirmation records](../raw/epochs-confirm) · [Original quality study](../QUALITY.md)

This separate experiment changes the amount of PPO optimization. The fixed arm uses three epochs on KeyCorridor and four on the other two tasks. The scheduled arm drops to two after 100K decisions. Both collect all one million decisions per policy. The first 100K records matched in all 4,608 checkpoint comparisons. The scheduled batch matched its standalone controls in all 10,752 comparisons through 1M. Obstructed Maze missed the quality gate at 1,000,000 decisions against the fixed control.

![Return and success over training](../charts/epochs.svg)

## Timing and quality decisions

Each count uses all three tasks. One fresh launch per arm and task measures this run only. A faster schedule can miss its quality check.

| Schedule | Clock | Under 60 s | Under 30 s | Under 10 s |
|---|---:|---:|---:|---:|
| Fixed | Training | 3/3 | 0/3 | 0/3 |
| Fixed | Verified | 3/3 | 0/3 | 0/3 |
| Fixed | Exit | 3/3 | 0/3 | 0/3 |
| Scheduled | Training | 3/3 | 3/3 | 0/3 |
| Scheduled | Verified | 3/3 | 3/3 | 0/3 |
| Scheduled | Exit | 3/3 | 3/3 | 0/3 |

Training time savings are relative to the original fixed-epoch settings. The last columns count both gates against both controls using the same paired seeds. They refer to statistical checks, independent of timing.

| Task | Training s saved | Reduction | Schedule under 30 s | 100K quality | 1M quality |
|---|---:|---:|---:|---:|---:|
| Memory | 14.525 | 39.21% | yes | 2/2 | 2/2 |
| KeyCorridor | 6.951 | 21.32% | yes | 2/2 | 2/2 |
| Obstructed Maze | 12.734 | 36.76% | yes | 2/2 | 1/2 |

## Outcomes at 512 learners

Both launches on each task train 512 new policies across 8,192 worlds. Each uses seven evaluations of 100 games per model, for 3,225,600 games across the three trained arms. Policies share evaluation keys across checkpoints and arms. The win columns give mean success. At-goal and zero-win counts use 1M results. Bottom deciles are means over the lowest 52 scores for that metric. All 1M policies contribute to the statistics.

| Task | Schedule | 100K wins | 1M wins | At goal | No wins | Bottom 10% wins | Mean return | Median | SD | Bottom 10% return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Fixed | 80.21% | 99.90% | 511 | 0 | 98.98% | 0.9794 | 0.9811 | 0.0189 | 0.9685 |
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Scheduled | 80.21% | 99.76% | 509 | 0 | 97.65% | 0.9776 | 0.9796 | 0.0304 | 0.9545 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Fixed | 87.28% | 99.95% | 512 | 0 | 99.48% | 0.9147 | 0.9154 | 0.0051 | 0.9034 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Scheduled | 87.28% | 99.93% | 512 | 0 | 99.33% | 0.9122 | 0.9131 | 0.0049 | 0.9018 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Fixed | 54.96% | 99.85% | 512 | 0 | 98.83% | 0.8865 | 0.8883 | 0.0088 | 0.8686 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Scheduled | 54.96% | 99.48% | 512 | 0 | 97.73% | 0.8612 | 0.8618 | 0.0150 | 0.8325 |

## Paired 95% intervals

The scheduled population is the test arm. The reference is either the original fixed-epoch batch or separately trained scheduled policies. Success differences are in percentage points. Compare the ratio of mean returns with 0.98 and the win difference with −2 points using the lower ends of 20,000 paired bootstrap intervals. Both means also have to meet the original success target and outperform uniform return. A return loss label requires the upper interval endpoint below 0.98. Each test is interpreted separately.

| Task | Budget | Reference | Success diff | 95% CI | Return ratio | 95% CI | Absolute | Quality check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Memory | 100K | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Memory | 1M | Fixed batch | -0.135 | [-0.459, 0.176] | 0.9982 | [0.9949, 1.0013] | yes | pass |
| Memory | 1M | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| KeyCorridor | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| KeyCorridor | 100K | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| KeyCorridor | 1M | Fixed batch | -0.016 | [-0.043, 0.012] | 0.9973 | [0.9970, 0.9977] | yes | pass |
| KeyCorridor | 1M | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Obstructed Maze | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Obstructed Maze | 100K | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Obstructed Maze | 1M | Fixed batch | -0.365 | [-0.436, -0.297] | 0.9714 | [0.9700, 0.9728] | yes | return loss |
| Obstructed Maze | 1M | Scheduled solo | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |

## Work and synchronized times

Updates and gradient samples include all 512 optimizers, including the shorter rollouts at evaluation marks. M/s counts each training decision once, irrespective of reuse for gradient updates. Policies per minute is a training rate, including learners missing the target. Other setup includes device and allocation time. Verified time begins just before launch and ends with the last reported GPU evaluation.

| Task | Schedule | Updates | Gradient samples | Train s | M/s | Each /s | Policies/min | Other setup s | Compile s | Eval s | Verified s | Exit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Fixed | 2,002,944 | 2,048,000,000 | 37.046 | 13.82 | 26993.7 | 829.2 | 0.021 | 0.008 | 0.145 | 37.490 | 37.502 |
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Scheduled | 1,101,824 | 1,126,400,000 | 22.520 | 22.73 | 44404.2 | 1364.1 | 0.024 | 0.004 | 0.136 | 22.936 | 22.949 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Fixed | 1,502,208 | 1,536,000,000 | 32.598 | 15.71 | 30676.3 | 942.4 | 0.028 | 0.003 | 0.695 | 33.615 | 33.623 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Scheduled | 1,051,648 | 1,075,200,000 | 25.648 | 19.96 | 38990.1 | 1197.8 | 0.048 | 0.007 | 0.717 | 26.779 | 26.791 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Fixed | 1,003,520 | 2,048,000,000 | 34.641 | 14.78 | 28867.4 | 886.8 | 0.028 | 0.007 | 0.812 | 35.790 | 35.800 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Scheduled | 551,936 | 1,126,400,000 | 21.907 | 23.37 | 45647.8 | 1402.3 | 0.029 | 0.004 | 0.891 | 23.143 | 23.154 |

## Resource use

All memory sizes are decimal MB. The two memory counters overlap. Power and energy are local PSTR estimates without idle subtraction. Joules per solved policy include all costs through process exit and all unsuccessful learners. The throughput denominator for energy per million is training decisions only. Missing sensor coverage gives a dash.

| Task | Schedule | Footprint | Metal | Mean training W | J / M | J through exit | J / solved | Peak thermal state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Fixed | 563.8 | 456.6 | 31.37 | 2.270 | 1174.79 | 2.299 | 0 |
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Scheduled | 563.8 | 456.6 | 31.55 | 1.388 | 723.98 | 1.422 | 0 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Fixed | 518.1 | 465.6 | 30.67 | 1.953 | 1030.06 | 2.012 | 0 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Scheduled | 518.0 | 465.6 | 28.04 | 1.404 | 740.63 | 1.447 | 0 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Fixed | 811.7 | 759.2 | 33.40 | 2.260 | 1191.96 | 2.328 | 0 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Scheduled | 811.6 | 759.2 | 34.14 | 1.461 | 791.02 | 1.545 | 0 |

The solo controls use exactly the same per-policy scheduled workload and seven checkpoints. The times sum all 512 single-learner processes, including outliers. The last column gives the largest single-process footprint.

| Task | Solo training s | Solo exit s | Solo max MB |
|---|---:|---:|---:|
| Memory | 954.96 | 982.16 | 112.5 |
| KeyCorridor | 1268.64 | 1307.00 | 55.5 |
| Obstructed Maze | 804.53 | 843.59 | 55.6 |

## Learning diagnostics

Entropy and gradient norm are per-learner diagnostics from the last update at the indicated checkpoint. Each entry is the across-policy mean. The first observed target is the earliest checkpoint whose population win rate meets the fixed absolute target. A dash indicates censoring at the final checkpoint.

| Task | Schedule | Step target | Verified s at target | 100K entropy | 1M entropy | 100K gradient | 1M gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Fixed | 100,000 | 3.976 | 1.00360 | 0.00908 | 0.12646 | 0.01081 |
| [Memory](../raw/epochs-confirm/memory.jsonl.gz) | Scheduled | 100,000 | 3.935 | 1.00360 | 0.01294 | 0.12646 | 0.01083 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Fixed | 100,000 | 3.602 | 0.48230 | 0.06777 | 0.02182 | 0.01239 |
| [KeyCorridor](../raw/epochs-confirm/keycorridor.jsonl.gz) | Scheduled | 100,000 | 3.677 | 0.48230 | 0.08297 | 0.02182 | 0.01390 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Fixed | 100,000 | 4.071 | 0.68863 | 0.19206 | 0.01269 | 0.01659 |
| [Obstructed Maze](../raw/epochs-confirm/obstructedmaze.jsonl.gz) | Scheduled | 100,000 | 4.141 | 0.68863 | 0.27908 | 0.01269 | 0.02209 |

## Functional pilot with 32 policies

The separate pilot required the original and scheduled cohorts to clear the mean success targets at 1M. Both passed, with all 288 early records matching. The exploratory Obstructed Maze return result fell below the 2% requirement. We kept the single predeclared schedule unchanged. Pilot lower deciles contain four learners.

| Task | Schedule | 100K wins | 1M wins | At goal | No wins | Bottom 10% wins | Mean return | Median | SD | Bottom 10% return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-pilot/memory.jsonl.gz) | Fixed | 89.16% | 98.88% | 31 | 0 | 91.00% | 0.9690 | 0.9805 | 0.0645 | 0.8879 |
| [Memory](../raw/epochs-pilot/memory.jsonl.gz) | Scheduled | 89.16% | 100.00% | 32 | 0 | 100.00% | 0.9802 | 0.9799 | 0.0013 | 0.9784 |
| [KeyCorridor](../raw/epochs-pilot/keycorridor.jsonl.gz) | Fixed | 86.81% | 100.00% | 32 | 0 | 100.00% | 0.9149 | 0.9153 | 0.0035 | 0.9098 |
| [KeyCorridor](../raw/epochs-pilot/keycorridor.jsonl.gz) | Scheduled | 86.81% | 100.00% | 32 | 0 | 100.00% | 0.9116 | 0.9119 | 0.0043 | 0.9049 |
| [Obstructed Maze](../raw/epochs-pilot/obstructedmaze.jsonl.gz) | Fixed | 55.34% | 99.72% | 32 | 0 | 98.75% | 0.8861 | 0.8889 | 0.0097 | 0.8680 |
| [Obstructed Maze](../raw/epochs-pilot/obstructedmaze.jsonl.gz) | Scheduled | 55.34% | 99.59% | 32 | 0 | 98.50% | 0.8587 | 0.8580 | 0.0148 | 0.8326 |

| Task | Budget | Reference | Success diff | 95% CI | Return ratio | 95% CI | Absolute | Quality check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Memory | 1M | Fixed batch | 1.125 | [0.000, 3.375] | 1.0115 | [0.9994, 1.0362] | yes | pass |
| KeyCorridor | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| KeyCorridor | 1M | Fixed batch | 0.000 | [0.000, 0.000] | 0.9964 | [0.9955, 0.9973] | yes | pass |
| Obstructed Maze | 100K | Fixed batch | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | yes | pass |
| Obstructed Maze | 1M | Fixed batch | -0.125 | [-0.375, 0.125] | 0.9690 | [0.9634, 0.9744] | yes | return loss |

| Task | Schedule | Updates | Gradient samples | Train s | M/s | Each /s | Policies/min | Other setup s | Compile s | Eval s | Verified s | Exit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Memory](../raw/epochs-pilot/memory.jsonl.gz) | Fixed | 125,184 | 128,000,000 | 3.957 | 8.09 | 252687.2 | 485.2 | 0.015 | 0.226 | 0.016 | 4.230 | 4.232 |
| [Memory](../raw/epochs-pilot/memory.jsonl.gz) | Scheduled | 68,864 | 70,400,000 | 2.578 | 12.41 | 387842.0 | 744.7 | 0.015 | 0.003 | 0.018 | 2.631 | 2.634 |
| [KeyCorridor](../raw/epochs-pilot/keycorridor.jsonl.gz) | Fixed | 93,888 | 96,000,000 | 4.222 | 7.58 | 236866.0 | 454.8 | 0.016 | 0.003 | 0.060 | 4.321 | 4.323 |
| [KeyCorridor](../raw/epochs-pilot/keycorridor.jsonl.gz) | Scheduled | 65,728 | 67,200,000 | 3.685 | 8.68 | 271354.4 | 521.0 | 0.015 | 0.196 | 0.062 | 3.976 | 3.979 |
| [Obstructed Maze](../raw/epochs-pilot/obstructedmaze.jsonl.gz) | Fixed | 62,720 | 128,000,000 | 3.503 | 9.14 | 285481.4 | 548.1 | 0.016 | 0.201 | 0.069 | 3.807 | 3.809 |
| [Obstructed Maze](../raw/epochs-pilot/obstructedmaze.jsonl.gz) | Scheduled | 34,496 | 70,400,000 | 2.501 | 12.80 | 399908.2 | 767.8 | 0.017 | 0.003 | 0.073 | 2.610 | 2.612 |
