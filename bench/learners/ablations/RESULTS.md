# How much do initialization and state features matter?

With all listed factors removed, **0/5** tasks passed the paired comparison against the full recipe at 100K and **0/5** at 1M. On **5/5** full recipes the 1M interval for improvement in mean return over the untrained policy was strictly positive.

[Predeclared study](PLAN.md) · [Engine study](../QUALITY.md) · [Raw data](../raw/ablation) · [Reproduction](README.md)

All 14,000 paired non-clock checkpoint records agreed between standalone and concurrent training within a condition. Each condition used 512 learners, with the first 100 also trained alone. There are 2,560 distinct training seeds, reused across conditions within each task. The 2,060 commands include the uniform and untrained controls. Across those commands the trainer made 12,240,000,000 training decisions and evaluated 10,616,000 games. No numerical failures were recorded. Identical outcomes can still miss the absolute quality thresholds.

**Two maze controls are duplicates.** The 20 combinations of flags produce 18 different initializations and feature settings. Interaction initialization already sets the Obstructed Maze biases to the same values as its explicit bias argument. Omitting that argument while retaining interaction therefore repeats two models, with and without item memory. The [zero-bias control](BIAS.md) measures the two missing combinations separately.

![How task options change success across three checkpoints](../charts/ablations.svg)

## Reading the comparisons

* **Interaction** initializes trainable weights for visible spatial and object features. **Bias** explicitly sets initial action logits. **Inventory** estimates the held object from public observations and previous actions. **History** adds summaries of earlier observations to the learned MinGRU.
* Bold marks the registered recipe. **None** removes the listed factors only. It retains the same spatial encoder family, PPO hyperparameters, zero-initialized value head and, on Memory, learned recurrent state. Removing state features also changes the number and initialization of input weights. Comparisons reflect the whole recipe change.
* The task-specific settings were developed together. Removing one without retuning measures dependence on it within that recipe. Different settings could yield different results.

## Learning in the 512-policy populations

Uniform, initial, 100K and 1M are mean win rates, each over 51,200 episodes. At goal counts individual policies attaining their task's target at 1M. The lowest decile averages the 52 lowest win rates. Returns and changes in return use the same policy pairs at 1M. Each row links to its compressed command and result log.

| Task | Enabled | Uniform | Initial | 100K | 1M | At goal | No wins | Lowest decile | Mean return | Δ from initial [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [DoorKey](../raw/ablation/doorkey-8x8-0.jsonl.gz) | none | 2.47% | 2.48% | 14.49% | 74.15% | 375 | 100 | 0.00% | 0.7161 | 0.7067 [0.6697, 0.7429] |
| [DoorKey](../raw/ablation/doorkey-8x8-1.jsonl.gz) | **interaction** | 2.47% | 74.81% | 99.59% | 99.998% | 512 | 0 | 99.98% | 0.9763 | 0.5417 [0.5390, 0.5445] |
| [KeyCorridor](../raw/ablation/keycorridor-0.jsonl.gz) | none | 0.23% | 0.23% | 0.28% | 0.26% | 0 | 413 | 0.00% | 0.0009 | 0.0002 [-0.0001, 0.0005] |
| [KeyCorridor](../raw/ablation/keycorridor-1.jsonl.gz) | interaction | 0.23% | 15.25% | 51.03% | 98.91% | 507 | 4 | 89.38% | 0.9020 | 0.8353 [0.8267, 0.8425] |
| [KeyCorridor](../raw/ablation/keycorridor-2.jsonl.gz) | inventory | 0.23% | 0.24% | 0.26% | 1.75% | 6 | 411 | 0.00% | 0.0128 | 0.0120 [0.0054, 0.0201] |
| [KeyCorridor](../raw/ablation/keycorridor-3.jsonl.gz) | **interaction + inventory** | 0.23% | 16.66% | 87.54% | 99.97% | 512 | 0 | 99.71% | 0.9144 | 0.8401 [0.8383, 0.8418] |
| [Memory](../raw/ablation/memory-0.jsonl.gz) | none | 24.53% | 24.49% | 50.35% | 87.54% | 371 | 0 | 48.85% | 0.8526 | 0.6744 [0.6573, 0.6908] |
| [Memory](../raw/ablation/memory-1.jsonl.gz) | history | 24.53% | 24.52% | 55.73% | 98.63% | 495 | 0 | 86.48% | 0.9657 | 0.7876 [0.7802, 0.7944] |
| [Memory](../raw/ablation/memory-2.jsonl.gz) | bias | 24.53% | 43.93% | 50.61% | 72.39% | 202 | 0 | 45.19% | 0.7024 | 0.3544 [0.3350, 0.3739] |
| [Memory](../raw/ablation/memory-3.jsonl.gz) | **history + bias** | 24.53% | 44.02% | 80.83% | 99.75% | 509 | 0 | 97.52% | 0.9778 | 0.6295 [0.6249, 0.6339] |
| [RedBlueDoors](../raw/ablation/redbluedoors-0.jsonl.gz) | none | 8.80% | 8.86% | 44.37% | 87.89% | 450 | 57 | 0.00% | 0.8679 | 0.8275 [0.7988, 0.8547] |
| [RedBlueDoors](../raw/ablation/redbluedoors-1.jsonl.gz) | **interaction** | 8.80% | 43.59% | 82.53% | 96.53% | 493 | 16 | 65.83% | 0.9531 | 0.6661 [0.6494, 0.6813] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-0.jsonl.gz) | none | 0.04% | 0.04% | 0.04% | 0.18% | 0 | 444 | 0.00% | 0.0005 | 0.0004 [0.0003, 0.0006] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-1.jsonl.gz) | interaction | 0.04% | 8.09% | 22.67% | 95.35% | 509 | 0 | 72.81% | 0.7723 | 0.7452 [0.7361, 0.7539] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-2.jsonl.gz) | inventory | 0.04% | 0.04% | 0.04% | 0.25% | 0 | 463 | 0.00% | 0.0009 | 0.0008 [0.0003, 0.0017] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-3.jsonl.gz) | interaction + inventory | 0.04% | 10.42% | 54.41% | 99.78% | 512 | 0 | 98.79% | 0.8858 | 0.8496 [0.8483, 0.8509] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-4.jsonl.gz) | bias | 0.04% | 0.00% | 0.00% | 0.00% | 0 | 512 | 0.00% | 0.0000 | -0.0000 [-0.0000, 0.0000] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-5.jsonl.gz) | interaction + bias | 0.04% | 8.09% | 22.67% | 95.35% | 509 | 0 | 72.81% | 0.7723 | 0.7452 [0.7361, 0.7539] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-6.jsonl.gz) | inventory + bias | 0.04% | 0.00% | 0.00% | 0.00% | 0 | 512 | 0.00% | 0.0000 | -0.0000 [-0.0000, 0.0000] |
| [Obstructed Maze](../raw/ablation/obstructedmaze-7.jsonl.gz) | **interaction + inventory + bias** | 0.04% | 10.42% | 54.41% | 99.78% | 512 | 0 | 98.79% | 0.8858 | 0.8496 [0.8483, 0.8509] |

## Paired quality checks

Return ratios and win-rate differences compare the row to the full recipe on 512 paired seeds. The last two columns use the first 100 paired seeds within each row's own recipe. Success is identical to standalone training on that subset. Passing requires both mean success targets, both mean returns above uniform, and lower 95% bounds of 0.98 on the ratio of mean returns and −2 percentage points on the difference in mean success. A loss places an upper bound below a margin. Intervals resample policies 20,000 times and are pointwise. A reference row is the denominator and must meet the same absolute criteria in each contrast.

### 100K decisions per learner

| Task | Enabled | Return ratio | 95% CI | Win Δ (pp) | 95% CI | Vs full | Solo wins | Paired vs solo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [DoorKey](../raw/ablation/doorkey-8x8-0.jsonl.gz) | none | 0.1044 | [0.0871, 0.1225] | -85.10 | [-87.28, -82.83] | absolute miss | 15.82% | absolute miss |
| [DoorKey](../raw/ablation/doorkey-8x8-1.jsonl.gz) | **interaction** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 99.83% | pass |
| [KeyCorridor](../raw/ablation/keycorridor-0.jsonl.gz) | none | 0.0013 | [0.0010, 0.0015] | -87.25 | [-88.10, -86.34] | absolute miss | 0.27% | absolute miss |
| [KeyCorridor](../raw/ablation/keycorridor-1.jsonl.gz) | interaction | 0.4916 | [0.4647, 0.5187] | -36.51 | [-39.07, -33.95] | loss | 46.63% | absolute miss |
| [KeyCorridor](../raw/ablation/keycorridor-2.jsonl.gz) | inventory | 0.0012 | [0.0010, 0.0015] | -87.27 | [-88.12, -86.36] | absolute miss | 0.28% | absolute miss |
| [KeyCorridor](../raw/ablation/keycorridor-3.jsonl.gz) | **interaction + inventory** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 87.95% | pass |
| [Memory](../raw/ablation/memory-0.jsonl.gz) | none | 0.6222 | [0.6086, 0.6361] | -30.48 | [-32.12, -28.85] | absolute miss | 50.44% | absolute miss |
| [Memory](../raw/ablation/memory-1.jsonl.gz) | history | 0.6850 | [0.6684, 0.7024] | -25.10 | [-26.83, -23.35] | absolute miss | 56.62% | absolute miss |
| [Memory](../raw/ablation/memory-2.jsonl.gz) | bias | 0.6272 | [0.6139, 0.6411] | -30.22 | [-31.83, -28.60] | absolute miss | 51.16% | absolute miss |
| [Memory](../raw/ablation/memory-3.jsonl.gz) | **history + bias** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 83.12% | pass |
| [RedBlueDoors](../raw/ablation/redbluedoors-0.jsonl.gz) | none | 0.5261 | [0.4782, 0.5757] | -38.15 | [-42.68, -33.53] | absolute miss | 41.84% | absolute miss |
| [RedBlueDoors](../raw/ablation/redbluedoors-1.jsonl.gz) | **interaction** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 82.65% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-0.jsonl.gz) | none | 0.0004 | [0.0002, 0.0006] | -54.38 | [-55.62, -53.13] | absolute miss | 0.04% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-1.jsonl.gz) | interaction | 0.3246 | [0.3061, 0.3440] | -31.74 | [-33.37, -30.11] | absolute miss | 22.01% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-2.jsonl.gz) | inventory | 0.0005 | [0.0002, 0.0007] | -54.38 | [-55.63, -53.13] | absolute miss | 0.05% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-3.jsonl.gz) | interaction + inventory | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | pass | 53.64% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-4.jsonl.gz) | bias | 0.0000 | [0.0000, 0.0000] | -54.41 | [-55.66, -53.17] | absolute miss | 0.01% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-5.jsonl.gz) | interaction + bias | 0.3246 | [0.3061, 0.3440] | -31.74 | [-33.37, -30.11] | absolute miss | 22.01% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-6.jsonl.gz) | inventory + bias | 0.0000 | [0.0000, 0.0000] | -54.41 | [-55.66, -53.17] | absolute miss | 0.01% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-7.jsonl.gz) | **interaction + inventory + bias** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 53.64% | pass |

### 1M decisions per learner

| Task | Enabled | Return ratio | 95% CI | Win Δ (pp) | 95% CI | Vs full | Solo wins | Paired vs solo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [DoorKey](../raw/ablation/doorkey-8x8-0.jsonl.gz) | none | 0.7334 | [0.6955, 0.7706] | -25.85 | [-29.58, -22.15] | loss | 74.67% | pass |
| [DoorKey](../raw/ablation/doorkey-8x8-1.jsonl.gz) | **interaction** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 100.00% | pass |
| [KeyCorridor](../raw/ablation/keycorridor-0.jsonl.gz) | none | 0.0010 | [0.0008, 0.0012] | -99.71 | [-99.77, -99.66] | absolute miss | 0.26% | absolute miss |
| [KeyCorridor](../raw/ablation/keycorridor-1.jsonl.gz) | interaction | 0.9864 | [0.9768, 0.9942] | -1.06 | [-2.03, -0.29] | inconclusive | 97.87% | pass |
| [KeyCorridor](../raw/ablation/keycorridor-2.jsonl.gz) | inventory | 0.0140 | [0.0067, 0.0229] | -98.22 | [-99.02, -97.27] | absolute miss | 1.50% | absolute miss |
| [KeyCorridor](../raw/ablation/keycorridor-3.jsonl.gz) | **interaction + inventory** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 100.00% | pass |
| [Memory](../raw/ablation/memory-0.jsonl.gz) | none | 0.8720 | [0.8554, 0.8885] | -12.21 | [-13.86, -10.59] | loss | 86.36% | pass |
| [Memory](../raw/ablation/memory-1.jsonl.gz) | history | 0.9876 | [0.9803, 0.9944] | -1.12 | [-1.84, -0.45] | pass | 98.48% | pass |
| [Memory](../raw/ablation/memory-2.jsonl.gz) | bias | 0.7183 | [0.6987, 0.7380] | -27.36 | [-29.31, -25.41] | absolute miss | 71.90% | absolute miss |
| [Memory](../raw/ablation/memory-3.jsonl.gz) | **history + bias** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 99.60% | pass |
| [RedBlueDoors](../raw/ablation/redbluedoors-0.jsonl.gz) | none | 0.9107 | [0.8780, 0.9431] | -8.63 | [-11.84, -5.47] | loss | 84.96% | pass |
| [RedBlueDoors](../raw/ablation/redbluedoors-1.jsonl.gz) | **interaction** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 97.00% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-0.jsonl.gz) | none | 0.0006 | [0.0004, 0.0008] | -99.61 | [-99.67, -99.54] | absolute miss | 0.22% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-1.jsonl.gz) | interaction | 0.8718 | [0.8616, 0.8816] | -4.44 | [-5.25, -3.68] | loss | 96.19% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-2.jsonl.gz) | inventory | 0.0011 | [0.0004, 0.0020] | -99.53 | [-99.66, -99.36] | absolute miss | 0.62% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-3.jsonl.gz) | interaction + inventory | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | pass | 99.81% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-4.jsonl.gz) | bias | 0.0000 | [0.0000, 0.0000] | -99.78 | [-99.82, -99.74] | absolute miss | 0.00% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-5.jsonl.gz) | interaction + bias | 0.8718 | [0.8616, 0.8816] | -4.44 | [-5.25, -3.68] | loss | 96.19% | pass |
| [Obstructed Maze](../raw/ablation/obstructedmaze-6.jsonl.gz) | inventory + bias | 0.0000 | [0.0000, 0.0000] | -99.78 | [-99.82, -99.74] | absolute miss | 0.00% | absolute miss |
| [Obstructed Maze](../raw/ablation/obstructedmaze-7.jsonl.gz) | **interaction + inventory + bias** | 1.0000 | [1.0000, 1.0000] | 0.00 | [0.00, 0.00] | reference | 99.81% | pass |

## Work performed

Each row is one run of 512 learners at 16 environments each. The training rate includes all PPO passes, counting each decision once. The launch-through-score clock includes seven evaluations and exit also includes teardown. Memory is physical process footprint. Energy uses the PSTR system sensor integrated over training, in joules per million decisions. A dash indicates insufficient coverage.

| Task | Enabled | Inputs | Parameters | Updates | Training s | M/s | Eval s | Verified s | Exit s | Peak MB | J/M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [DoorKey](../raw/ablation/doorkey-8x8-0.jsonl.gz) | none | 160 | 5,416 | 1,001,472 | 19.147 | 26.74 | 1.664 | 21.115 | 21.120 | 493.5 | 1.114 |
| [DoorKey](../raw/ablation/doorkey-8x8-1.jsonl.gz) | **interaction** | 160 | 5,416 | 1,001,472 | 19.869 | 25.77 | 0.550 | 20.700 | 20.707 | 493.4 | 1.089 |
| [KeyCorridor](../raw/ablation/keycorridor-0.jsonl.gz) | none | 160 | 5,416 | 1,502,208 | 27.207 | 18.82 | 1.363 | 28.874 | 28.880 | 493.5 | 1.608 |
| [KeyCorridor](../raw/ablation/keycorridor-1.jsonl.gz) | interaction | 160 | 5,416 | 1,502,208 | 31.205 | 16.41 | 0.833 | 32.330 | 32.335 | 493.4 | 1.857 |
| [KeyCorridor](../raw/ablation/keycorridor-2.jsonl.gz) | inventory | 176 | 5,928 | 1,502,208 | 30.107 | 17.01 | 1.232 | 31.575 | 31.585 | 518.0 | 2.255 |
| [KeyCorridor](../raw/ablation/keycorridor-3.jsonl.gz) | **interaction + inventory** | 176 | 5,928 | 1,502,208 | 32.875 | 15.57 | 0.712 | 33.847 | 33.857 | 518.1 | 2.048 |
| [Memory](../raw/ablation/memory-0.jsonl.gz) | none | 96 | 2,504 | 2,002,944 | 40.040 | 12.79 | 0.326 | 40.592 | 40.600 | 534.8 | 2.333 |
| [Memory](../raw/ablation/memory-1.jsonl.gz) | history | 128 | 3,016 | 2,002,944 | 37.220 | 13.76 | 0.169 | 37.680 | 37.688 | 563.9 | 2.218 |
| [Memory](../raw/ablation/memory-2.jsonl.gz) | bias | 96 | 2,504 | 2,002,944 | 40.347 | 12.69 | 0.313 | 40.898 | 40.905 | 534.9 | 2.348 |
| [Memory](../raw/ablation/memory-3.jsonl.gz) | **history + bias** | 128 | 3,016 | 2,002,944 | 37.479 | 13.66 | 0.129 | 37.825 | 37.833 | 563.9 | 2.458 |
| [RedBlueDoors](../raw/ablation/redbluedoors-0.jsonl.gz) | none | 160 | 5,416 | 1,001,472 | 19.620 | 26.10 | 1.759 | 21.748 | 21.754 | 493.4 | 1.154 |
| [RedBlueDoors](../raw/ablation/redbluedoors-1.jsonl.gz) | **interaction** | 160 | 5,416 | 1,001,472 | 20.411 | 25.08 | 0.757 | 21.426 | 21.432 | 493.5 | 1.671 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-0.jsonl.gz) | none | 160 | 5,416 | 1,003,520 | 31.458 | 16.28 | 1.240 | 32.999 | 33.005 | 770.3 | 1.933 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-1.jsonl.gz) | interaction | 160 | 5,416 | 1,003,520 | 33.793 | 15.15 | 1.101 | 35.456 | 35.463 | 770.7 | 2.746 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-2.jsonl.gz) | inventory | 176 | 5,928 | 1,003,520 | 34.245 | 14.95 | 1.182 | 35.688 | 35.700 | 811.9 | 2.272 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-3.jsonl.gz) | interaction + inventory | 176 | 5,928 | 1,003,520 | 35.256 | 14.52 | 0.808 | 36.344 | 36.352 | 811.7 | 2.576 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-4.jsonl.gz) | bias | 160 | 5,416 | 1,003,520 | 31.934 | 16.03 | 1.198 | 33.464 | 33.469 | 770.5 | 2.090 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-5.jsonl.gz) | interaction + bias | 160 | 5,416 | 1,003,520 | 32.483 | 15.76 | 1.097 | 33.907 | 33.913 | 770.4 | 2.110 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-6.jsonl.gz) | inventory + bias | 176 | 5,928 | 1,003,520 | 33.242 | 15.40 | 1.120 | 34.650 | 34.658 | 811.7 | 2.259 |
| [Obstructed Maze](../raw/ablation/obstructedmaze-7.jsonl.gz) | **interaction + inventory + bias** | 176 | 5,928 | 1,003,520 | 34.999 | 14.63 | 0.828 | 36.178 | 36.187 | 811.7 | 2.226 |

## Functional pilot

Each pilot condition used three policies and three standalone checks. All 420 corresponding checkpoint pairs matched. Pilot scores did not select any conditions. Treat these small-sample estimates separately. The bottom decile here is the worst policy.

| Task | Enabled | Uniform | Initial | 100K | 1M | At goal | No wins | Lowest decile | Mean return | Δ from initial [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [DoorKey](../raw/ablation-pilot/doorkey-8x8-0.jsonl.gz) | none | 3.67% | 3.67% | 16.67% | 66.67% | 2 | 1 | 0.00% | 0.6502 | 0.6362 [-0.0201, 0.9700] |
| [DoorKey](../raw/ablation-pilot/doorkey-8x8-1.jsonl.gz) | **interaction** | 3.67% | 76.33% | 100.00% | 100.00% | 3 | 0 | 100.00% | 0.9763 | 0.5478 [0.5212, 0.5915] |
| [KeyCorridor](../raw/ablation-pilot/keycorridor-0.jsonl.gz) | none | 0.33% | 0.33% | 0.00% | 0.00% | 0 | 3 | 0.00% | 0.0000 | -0.0006 [-0.0018, 0.0000] |
| [KeyCorridor](../raw/ablation-pilot/keycorridor-1.jsonl.gz) | interaction | 0.33% | 14.67% | 47.67% | 99.67% | 3 | 0 | 99.00% | 0.9062 | 0.8402 [0.8207, 0.8525] |
| [KeyCorridor](../raw/ablation-pilot/keycorridor-2.jsonl.gz) | inventory | 0.33% | 0.33% | 0.00% | 0.67% | 0 | 1 | 0.00% | 0.0013 | 0.0007 [0.0000, 0.0014] |
| [KeyCorridor](../raw/ablation-pilot/keycorridor-3.jsonl.gz) | **interaction + inventory** | 0.33% | 22.67% | 66.33% | 100.00% | 3 | 0 | 100.00% | 0.9135 | 0.8188 [0.8066, 0.8344] |
| [Memory](../raw/ablation-pilot/memory-0.jsonl.gz) | none | 29.33% | 29.33% | 50.67% | 89.00% | 2 | 0 | 67.00% | 0.8650 | 0.6579 [0.4657, 0.7664] |
| [Memory](../raw/ablation-pilot/memory-1.jsonl.gz) | history | 29.33% | 28.67% | 56.33% | 100.00% | 3 | 0 | 100.00% | 0.9800 | 0.7768 [0.7436, 0.8020] |
| [Memory](../raw/ablation-pilot/memory-2.jsonl.gz) | bias | 29.33% | 43.33% | 48.00% | 59.33% | 0 | 0 | 46.00% | 0.5694 | 0.2252 [0.1058, 0.3160] |
| [Memory](../raw/ablation-pilot/memory-3.jsonl.gz) | **history + bias** | 29.33% | 44.33% | 73.00% | 100.00% | 3 | 0 | 100.00% | 0.9795 | 0.6264 [0.5638, 0.6818] |
| [RedBlueDoors](../raw/ablation-pilot/redbluedoors-0.jsonl.gz) | none | 6.67% | 9.00% | 23.67% | 100.00% | 3 | 0 | 100.00% | 0.9875 | 0.9548 [0.9486, 0.9660] |
| [RedBlueDoors](../raw/ablation-pilot/redbluedoors-1.jsonl.gz) | **interaction** | 6.67% | 39.33% | 97.67% | 100.00% | 3 | 0 | 100.00% | 0.9875 | 0.7211 [0.6642, 0.7651] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-0.jsonl.gz) | none | 0.33% | 0.33% | 0.33% | 0.33% | 0 | 2 | 0.00% | 0.0005 | -0.0013 [-0.0038, 0.0000] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-1.jsonl.gz) | interaction | 0.33% | 7.00% | 21.33% | 89.67% | 3 | 0 | 70.00% | 0.7353 | 0.7111 [0.5014, 0.8316] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-2.jsonl.gz) | inventory | 0.33% | 0.33% | 0.33% | 2.67% | 0 | 2 | 0.00% | 0.0099 | 0.0081 [0.0000, 0.0244] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-3.jsonl.gz) | interaction + inventory | 0.33% | 9.00% | 43.67% | 99.67% | 3 | 0 | 99.00% | 0.8825 | 0.8560 [0.8441, 0.8642] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-4.jsonl.gz) | bias | 0.33% | 0.00% | 0.00% | 0.00% | 0 | 3 | 0.00% | 0.0000 | 0.0000 [0.0000, 0.0000] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-5.jsonl.gz) | interaction + bias | 0.33% | 7.00% | 21.33% | 89.67% | 3 | 0 | 70.00% | 0.7353 | 0.7111 [0.5014, 0.8316] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-6.jsonl.gz) | inventory + bias | 0.33% | 0.00% | 0.00% | 0.00% | 0 | 3 | 0.00% | 0.0000 | 0.0000 [0.0000, 0.0000] |
| [Obstructed Maze](../raw/ablation-pilot/obstructedmaze-7.jsonl.gz) | **interaction + inventory + bias** | 0.33% | 9.00% | 43.67% | 99.67% | 3 | 0 | 99.00% | 0.8825 | 0.8560 [0.8441, 0.8642] |
