# RedBlueDoors reliability on fresh seed pairs

[Protocol](PLAN.md) · [Development screen](SCREEN.md) · [Frozen choice](../raw/reliability/choice.json) · [All runs](../raw/reliability/confirmation) · [Reproduce](README.md)

**71 selected policies missed the target, compared to 117 original policies in 5,120 fresh pairs.** The preset reliability test did not pass, with 5/6 quality comparisons passing. Each policy received one million training decisions and 100 independent evaluation games at each of seven marks.

A miss is a policy winning fewer than 70 of its final 100 games. To pass we require the upper 95% bound on the change in miss fraction to fall below zero and all six paired quality comparisons to pass. The effect is specific to these two recipes and this task. This experiment does not replace the [first learning study](../QUALITY.md) or [sustained timing runs](../experiments/STABILITY.md).

## What changed

The original and the selected recipe share a one-layer tanh network with visible object features, trainable interaction initialization, two PPO epochs per rollout, 16 environments, 64 decisions per lane, FP16 matrix inputs and FP32 accumulation. The same seed defines both runs in each pair. Each comparison with a standalone run keeps the same shape and initial weights. The audit also requires paired initial weight digests to agree whenever the selected and original recipes share the same width.

| Recipe | Width | Learning rate | Entropy coefficient |
|---|---:|---:|---:|
| Original | 32 | 0.008 | 0.04 |
| Selected | 32 | 0.004 | 0.02 |

## Failures at 1M

Differences are selected minus original, in percentage points. Intervals resample complete policy pairs 20,000 times. Each endpoint uses all training seeds.

| Endpoint | Original count | Selected count | Original rate | Selected rate | Change (pp) | 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Below 70 wins | 117 | 71 | 2.29% | 1.39% | -0.898 | [-1.406, -0.391] |
| No wins | 95 | 50 | 1.86% | 0.98% | -0.879 | [-1.328, -0.430] |

There were 114 pairs where only the selected recipe met the target and 68 where only the original did. The 1,084 processes included 11,264,000,000 training decisions and 9,932,800 evaluation games. All 7,168 scheduled checkpoints of the standalone controls matched their batched counterparts on every recorded learning field.

## Distribution over 5,120 policies per arm

Each bottom decile contains 512 policies ranked by the respective outcome.

| Recipe | Steps | Mean wins | Median wins | Bottom wins | Mean return | Median | SD | Bottom return | Miss | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 100,000 | 84.39% | 99.00% | 4.14% | 0.8250 | 0.9753 | 0.3072 | 0.0296 | 992 | 190 |
| Selected | 100,000 | 82.71% | 96.00% | 26.52% | 0.8061 | 0.9351 | 0.2481 | 0.2493 | 1337 | 40 |
| Original | 1,000,000 | 97.80% | 100.00% | 78.01% | 0.9659 | 0.9878 | 0.1437 | 0.7684 | 117 | 95 |
| Selected | 1,000,000 | 98.69% | 100.00% | 86.87% | 0.9747 | 0.9878 | 0.1110 | 0.8566 | 71 | 50 |

## Paired quality tests

Both arms must reach 70% mean success and beat uniform on mean return. Lower 95% bounds must reach −2 percentage points for win rate and 0.98 for the ratio of mean returns. Intervals are per comparison.

| Comparison | Checkpoint | Pairs | Win Δ (pp) | 95% CI | Return ratio | 95% CI | Absolute | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| selected vs original | 100,000 | 5120 | -1.682 | [-2.705, -0.646] | 0.9771 | [0.9650, 0.9895] | pass | miss |
| original vs solo | 100,000 | 512 | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| selected vs solo | 100,000 | 512 | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| selected vs original | 1,000,000 | 5120 | 0.886 | [0.378, 1.393] | 1.0091 | [1.0038, 1.0143] | pass | pass |
| original vs solo | 1,000,000 | 512 | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |
| selected vs solo | 1,000,000 | 512 | 0.000 | [0.000, 0.000] | 1.0000 | [1.0000, 1.0000] | pass | pass |

## Time on the M4

Median paired reduction in training time was -0.16% (95% interval [-0.33, 0.07]%, resampling ten complete process pairs). An increase above 2% is flagged as a cost. Verified includes launch, training and all evaluations through the final score. Each row below uses all 512 policies.

| Group | Recipe | Setup ms | Train s | Million/s | Verified s | Exit s | Win rate | At goal | Return | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](../raw/reliability/confirmation/block-00.jsonl.gz) | Original | 31.6 | 19.703 | 25.99 | 20.686 | 20.691 | 97.05% | 496 | 0.9584 | 493.4 |
| [0](../raw/reliability/confirmation/block-00.jsonl.gz) | Selected | 31.7 | 19.824 | 25.83 | 20.634 | 20.641 | 98.54% | 504 | 0.9732 | 493.6 |
| [1](../raw/reliability/confirmation/block-01.jsonl.gz) | Selected | 31.7 | 19.751 | 25.92 | 20.549 | 20.554 | 98.78% | 505 | 0.9754 | 493.5 |
| [1](../raw/reliability/confirmation/block-01.jsonl.gz) | Original | 30.9 | 19.778 | 25.89 | 20.785 | 20.792 | 97.36% | 498 | 0.9614 | 493.4 |
| [2](../raw/reliability/confirmation/block-02.jsonl.gz) | Original | 34.5 | 19.761 | 25.91 | 20.776 | 20.783 | 98.22% | 502 | 0.9698 | 493.4 |
| [2](../raw/reliability/confirmation/block-02.jsonl.gz) | Selected | 32.6 | 19.754 | 25.92 | 20.508 | 20.514 | 98.83% | 506 | 0.9761 | 493.4 |
| [3](../raw/reliability/confirmation/block-03.jsonl.gz) | Selected | 31.6 | 19.764 | 25.91 | 20.520 | 20.525 | 98.18% | 502 | 0.9696 | 493.4 |
| [3](../raw/reliability/confirmation/block-03.jsonl.gz) | Original | 35.0 | 19.727 | 25.95 | 20.676 | 20.681 | 98.04% | 502 | 0.9685 | 493.4 |
| [4](../raw/reliability/confirmation/block-04.jsonl.gz) | Original | 31.2 | 19.695 | 26.00 | 20.659 | 20.665 | 98.33% | 503 | 0.9712 | 493.6 |
| [4](../raw/reliability/confirmation/block-04.jsonl.gz) | Selected | 31.3 | 19.761 | 25.91 | 20.523 | 20.528 | 98.63% | 505 | 0.9742 | 493.5 |
| [5](../raw/reliability/confirmation/block-05.jsonl.gz) | Selected | 35.4 | 19.776 | 25.89 | 20.508 | 20.513 | 99.47% | 509 | 0.9824 | 493.5 |
| [5](../raw/reliability/confirmation/block-05.jsonl.gz) | Original | 31.2 | 19.750 | 25.92 | 20.738 | 20.745 | 97.66% | 500 | 0.9645 | 493.5 |
| [6](../raw/reliability/confirmation/block-06.jsonl.gz) | Original | 32.5 | 19.775 | 25.89 | 20.770 | 20.776 | 97.74% | 500 | 0.9654 | 493.4 |
| [6](../raw/reliability/confirmation/block-06.jsonl.gz) | Selected | 34.7 | 19.847 | 25.80 | 20.667 | 20.672 | 98.08% | 502 | 0.9687 | 493.5 |
| [7](../raw/reliability/confirmation/block-07.jsonl.gz) | Selected | 32.9 | 19.805 | 25.85 | 20.597 | 20.602 | 99.22% | 508 | 0.9800 | 493.4 |
| [7](../raw/reliability/confirmation/block-07.jsonl.gz) | Original | 31.6 | 19.866 | 25.77 | 20.821 | 20.826 | 97.86% | 501 | 0.9667 | 493.6 |
| [8](../raw/reliability/confirmation/block-08.jsonl.gz) | Original | 31.2 | 19.883 | 25.75 | 20.864 | 20.868 | 98.06% | 502 | 0.9686 | 493.4 |
| [8](../raw/reliability/confirmation/block-08.jsonl.gz) | Selected | 34.4 | 19.941 | 25.68 | 20.785 | 20.791 | 98.57% | 504 | 0.9734 | 493.6 |
| [9](../raw/reliability/confirmation/block-09.jsonl.gz) | Selected | 34.2 | 19.900 | 25.73 | 20.738 | 20.743 | 98.57% | 504 | 0.9734 | 493.6 |
| [9](../raw/reliability/confirmation/block-09.jsonl.gz) | Original | 34.5 | 19.900 | 25.73 | 20.893 | 20.898 | 97.70% | 499 | 0.9646 | 493.4 |
