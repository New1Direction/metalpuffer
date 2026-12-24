# Implementation trials on Apple M4

[Selection rules](PLAN.md) · [Exact diffs](variants) · [Earlier experiments](../EXPERIMENTS.md)

Every candidate derives from local revision `10f143439ac29347d51b747ce9219b6785dd40eb`, recovered with [the control patch](trial-base.patch). The first row of each archive contains the source hashes, full design and executable hashes. The control and each candidate run in separate processes, alternating or rotating order within each group. The profiled first run is excluded from timing summaries and included in the identity test. The clock covers all training commands through GPU completion and all PPO passes.

Throughput columns give the median in millions of training decisions per second. Gains are medians of paired rate changes. Exit times are medians of whole-process seconds including setup and 16 evaluation games per policy. Each profile processes 8,192 decisions per policy. The drift column counts runs differing on a non-clock policy record, including weight and episode digests, relative to the matched control. A passing screen requires zero drift, at least eight timed pairs, at least 75% faster pairs and a median paired improvement greater than 3%. A passing screen is specific to that workload. Selection also considers the other tasks and code complexity.

## Trials

### empty

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [live](variants/live.diff) | 106.95 | 118.57 | +11.46% | 8/8 | 0.217 | 0.200 | 0 | pass |
| empty-8x8 | [reduce](variants/reduce.diff) | 106.95 | 106.64 | -0.50% | 2/8 | 0.217 | 0.217 | 0 | no |
| empty-8x8 | [unroll](variants/unroll.diff) | 106.95 | 107.10 | +0.34% | 5/8 | 0.217 | 0.215 | 0 | no |
| empty-8x8 | [packed](variants/packed.diff) | 106.95 | 106.58 | -0.31% | 2/8 | 0.217 | 0.217 | 0 | no |
| empty-8x8 | [bake](variants/bake.diff) | 106.95 | 108.74 | +1.65% | 6/8 | 0.217 | 0.213 | 0 | no |
| empty-8x8 | [law](variants/law.diff) | 106.95 | 103.31 | -3.10% | 0/8 | 0.217 | 0.222 | 0 | no |

Keep the shorter projection loop. It also removes zero input tiles from the gradient calculation. The diagnostic reductions, loop unrolling, denser grid dispatch and baking geometry did not clear the gain threshold. Storing a categorical distribution per pose increased traffic, with slower training in all eight pairs.

### static

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-5x5 | [live](variants/live.diff) | 114.41 | 126.34 | +10.65% | 8/8 | 0.201 | 0.186 | 0 | pass |
| empty-16x16 | [live](variants/live.diff) | 36.87 | 40.58 | +9.45% | 8/8 | 0.532 | 0.492 | 0 | pass |
| fourrooms | [live](variants/live.diff) | 32.89 | 35.50 | +7.62% | 8/8 | 0.580 | 0.542 | 0 | pass |
| simplecrossing | [live](variants/live.diff) | 32.34 | 35.94 | +10.95% | 8/8 | 0.604 | 0.549 | 0 | pass |
| multiroom | [live](variants/live.diff) | 26.93 | 28.49 | +5.66% | 8/8 | 0.690 | 0.655 | 0 | pass |
| empty-8x8/float | [live](variants/live.diff) | 86.58 | 92.85 | +7.31% | 8/8 | 0.254 | 0.240 | 0 | pass |
| empty-8x8/large | [live](variants/live.diff) | 22.33 | 24.05 | +7.68% | 8/8 | 0.877 | 0.821 | 0 | pass |
| empty-8x8/direct | [live](variants/live.diff) | 46.07 | 51.83 | +12.31% | 8/8 | 0.433 | 0.392 | 0 | pass |

The shorter loop also passed on the other five applicable tasks, a wider MLP, FP32 and a control without pose caching. The full matrices, optimizer states and every sampled transition were retained.

### obstacles

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 21.37 | 24.97 | +17.26% | 8/8 | 0.871 | 0.748 | 0 | pass |
| dynamicobstacles | [fill](variants/fill.diff) | 21.37 | 21.25 | +0.16% | 5/8 | 0.871 | 0.881 | 0 | no |
| dynamicobstacles | [dynamic](variants/dynamic.diff) | 21.37 | 21.91 | +3.31% | 8/8 | 0.871 | 0.849 | 0 | pass |
| dynamicobstacles | [solo](variants/solo.diff) | 21.37 | 23.29 | +8.84% | 8/8 | 0.871 | 0.801 | 0 | pass |

The sorted index of four moving balls and the goal gave the largest improvement. Compiling the registration as constants and using one SIMD group also cleared the screen individually. Clearing the feature array through four-element vectors did not.

### replay

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [solo](variants/solo.diff) | 13.95 | 13.35 | -4.94% | 0/8 | 1.329 | 1.374 | 0 | no |
| keycorridor | [span1](variants/span1.diff) | 13.95 | 14.21 | +1.69% | 8/8 | 1.329 | 1.306 | 0 | no |
| keycorridor | [span4](variants/span4.diff) | 13.95 | 14.67 | +5.15% | 8/8 | 1.329 | 1.272 | 0 | pass |
| keycorridor | [registers](variants/registers.diff) | 13.95 | 14.60 | +4.21% | 8/8 | 1.329 | 1.276 | 0 | pass |
| keycorridor | [wide](variants/wide.diff) | 13.95 | 13.47 | -3.27% | 0/8 | 1.329 | 1.373 | 0 | no |
| obstructedmaze | [solo](variants/solo.diff) | 12.05 | 11.06 | -8.07% | 0/8 | 1.519 | 1.639 | 0 | no |
| obstructedmaze | [span1](variants/span1.diff) | 12.05 | 12.34 | +2.22% | 8/8 | 1.519 | 1.495 | 0 | no |
| obstructedmaze | [span4](variants/span4.diff) | 12.05 | 12.87 | +6.53% | 8/8 | 1.519 | 1.429 | 0 | pass |
| obstructedmaze | [registers](variants/registers.diff) | 12.05 | 12.76 | +5.88% | 7/8 | 1.519 | 1.442 | 0 | pass |
| obstructedmaze | [wide](variants/wide.diff) | 12.05 | 11.10 | -8.01% | 0/8 | 1.519 | 1.650 | 0 | no |

The four-row replay schedule had the best gain on both item-memory tasks. One row per group was too fine. The register-only implementation passed with a smaller gain and a second forward implementation. The widened input tiles slowed both workloads. The one-group rollout schedule also lost on both, especially in replay.

### few

Control `ref`, 16 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [span1](variants/span1.diff) | 4.68 | 5.57 | +18.96% | 8/8 | 0.147 | 0.129 | 0 | pass |
| keycorridor | [span4](variants/span4.diff) | 4.68 | 5.52 | +18.14% | 8/8 | 0.147 | 0.132 | 0 | pass |
| keycorridor | [registers](variants/registers.diff) | 4.68 | 5.62 | +20.16% | 8/8 | 0.147 | 0.129 | 0 | pass |
| keycorridor | [solo](variants/solo.diff) | 4.68 | 4.12 | -11.87% | 0/8 | 0.147 | 0.166 | 0 | no |
| doorkey-8x8 | [span1](variants/span1.diff) | 7.87 | 8.69 | +9.74% | 8/8 | 0.105 | 0.100 | 0 | pass |
| doorkey-8x8 | [span4](variants/span4.diff) | 7.87 | 8.62 | +9.48% | 8/8 | 0.105 | 0.099 | 0 | pass |
| doorkey-8x8 | [registers](variants/registers.diff) | 7.87 | 8.66 | +9.96% | 8/8 | 0.105 | 0.099 | 0 | pass |
| doorkey-8x8 | [solo](variants/solo.diff) | 7.87 | 6.63 | -15.94% | 0/8 | 0.105 | 0.122 | 0 | no |
| fourrooms | [span1](variants/span1.diff) | 8.45 | 8.99 | +6.86% | 8/8 | 0.089 | 0.085 | 0 | pass |
| fourrooms | [span4](variants/span4.diff) | 8.45 | 8.98 | +6.63% | 8/8 | 0.089 | 0.086 | 0 | pass |
| fourrooms | [registers](variants/registers.diff) | 8.45 | 9.00 | +7.11% | 7/8 | 0.089 | 0.085 | 0 | pass |
| fourrooms | [solo](variants/solo.diff) | 8.45 | 7.17 | -15.04% | 0/8 | 0.089 | 0.100 | 0 | no |
| dynamicobstacles | [span1](variants/span1.diff) | 4.86 | 5.02 | +3.44% | 8/8 | 0.143 | 0.140 | 0 | pass |
| dynamicobstacles | [span4](variants/span4.diff) | 4.86 | 5.02 | +3.27% | 7/8 | 0.143 | 0.141 | 0 | pass |
| dynamicobstacles | [registers](variants/registers.diff) | 4.86 | 5.03 | +3.50% | 8/8 | 0.143 | 0.139 | 0 | pass |
| dynamicobstacles | [solo](variants/solo.diff) | 4.86 | 4.43 | -8.88% | 0/8 | 0.143 | 0.155 | 0 | no |

At 16 learners the single-group schedule slowed all four cases. Both time splits and the register path improved on the default replay. Use the simpler multirow split for further tests.

### folds

Control `live`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 119.53 | 136.24 | +14.30% | 8/8 | 0.201 | 0.182 | 0 | pass |
| empty-8x8 | [fold2](variants/fold2.diff) | 119.53 | 127.97 | +7.05% | 8/8 | 0.201 | 0.190 | 0 | pass |
| empty-8x8 | [foldT](variants/foldT.diff) | 119.53 | 133.64 | +11.89% | 8/8 | 0.201 | 0.185 | 0 | pass |
| empty-8x8 | [foldT2](variants/foldT2.diff) | 119.53 | 124.58 | +4.28% | 8/8 | 0.201 | 0.193 | 0 | pass |

All four methods reproduced the same optimizer metrics and policy records. One SIMD group per learner with a direct head product and a transposed derivative gave the largest gain. The new weight kernel incorporates the former activation backward work. Check smaller sizes separately.

### foldfew

Control `live`, 16 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 36.24 | 31.18 | -13.97% | 0/8 | 0.060 | 0.060 | 0 | no |
| empty-8x8 | [fold2](variants/fold2.diff) | 36.24 | 37.71 | +4.33% | 8/8 | 0.060 | 0.057 | 0 | pass |
| empty-5x5 | [fold](variants/fold.diff) | 35.58 | 31.17 | -12.42% | 0/8 | 0.054 | 0.059 | 0 | no |
| empty-5x5 | [fold2](variants/fold2.diff) | 35.58 | 37.25 | +4.72% | 8/8 | 0.054 | 0.054 | 0 | pass |

The single group lost at 16 learners. Splitting into two disjoint column blocks performed better here.

### foldn1

Control `live`, 1 learners, 262,144 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 2.21 | 1.91 | -13.47% | 0/8 | 0.143 | 0.162 | 0 | no |
| empty-8x8 | [fold2](variants/fold2.diff) | 2.21 | 2.28 | +2.97% | 8/8 | 0.143 | 0.139 | 0 | no |

Keep the original gradient path for single learners. Neither option passed the screen.

### foldn32

Control `live`, 32 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 63.52 | 57.32 | -9.61% | 0/8 | 0.060 | 0.063 | 0 | no |
| empty-8x8 | [fold2](variants/fold2.diff) | 63.52 | 65.69 | +3.72% | 8/8 | 0.060 | 0.059 | 0 | pass |

Two groups remain useful at 32 learners. Avoid the single group on this workload.

### foldn64

Control `live`, 64 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 96.62 | 93.68 | -3.44% | 0/8 | 0.074 | 0.075 | 0 | no |
| empty-8x8 | [fold2](variants/fold2.diff) | 96.62 | 103.54 | +6.42% | 7/8 | 0.074 | 0.070 | 0 | pass |

Two groups still won at 64 learners. The single group lacked enough concurrent work.

### foldn128

Control `live`, 128 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 102.51 | 117.78 | +15.13% | 7/8 | 0.119 | 0.114 | 0 | pass |
| empty-8x8 | [fold2](variants/fold2.diff) | 102.51 | 112.93 | +10.52% | 8/8 | 0.119 | 0.118 | 0 | pass |

The single group began winning at 128 learners. Prefer this layout at high occupancy.

### foldn256

Control `live`, 256 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [fold](variants/fold.diff) | 116.49 | 126.43 | +8.19% | 8/8 | 0.185 | 0.173 | 0 | pass |
| empty-8x8 | [fold2](variants/fold2.diff) | 116.49 | 122.27 | +4.88% | 8/8 | 0.185 | 0.178 | 0 | pass |

The single group also beat the two-group variant at 256 learners.

### resident

Control `fold`, 512 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [one](variants/one.diff) | 136.05 | 137.38 | +0.87% | 7/8 | 0.304 | 0.305 | 0 | no |
| empty-8x8 | [dead](variants/dead.diff) | 136.05 | 143.89 | +5.80% | 8/8 | 0.304 | 0.290 | 0 | pass |
| empty-8x8 | [packed2](variants/packed2.diff) | 136.05 | 137.38 | +0.93% | 7/8 | 0.304 | 0.302 | 0 | no |
| empty-8x8 | [double](variants/double.diff) | 136.05 | 137.37 | +0.73% | 7/8 | 0.304 | 0.302 | 0 | no |
| empty-5x5 | [one](variants/one.diff) | 144.62 | 146.17 | +1.03% | 7/8 | 0.293 | 0.294 | 0 | no |
| empty-5x5 | [dead](variants/dead.diff) | 144.62 | 152.65 | +5.44% | 8/8 | 0.293 | 0.287 | 0 | pass |
| empty-5x5 | [packed2](variants/packed2.diff) | 144.62 | 146.41 | +1.18% | 7/8 | 0.293 | 0.292 | 0 | no |
| empty-5x5 | [double](variants/double.diff) | 144.62 | 146.06 | +0.85% | 7/8 | 0.293 | 0.292 | 0 | no |

Skipping the unused per-transition derivative write gained over 5% on both 16-unit configurations. Keep the write for tensor diagnostics. A fixed column offset alone and the alternative dispatch and loop schedules missed the threshold.

### spans

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/direct | [span4](variants/span4.diff) | 47.51 | 47.41 | -0.11% | 3/8 | 0.422 | 0.421 | 0 | no |
| empty-16x16 | [span4](variants/span4.diff) | 37.14 | 37.47 | +1.03% | 8/8 | 0.544 | 0.536 | 0 | no |
| doorkey-8x8 | [span4](variants/span4.diff) | 25.71 | 25.90 | +0.65% | 6/8 | 0.787 | 0.777 | 0 | no |
| fourrooms | [span4](variants/span4.diff) | 33.20 | 33.36 | +0.70% | 7/8 | 0.576 | 0.575 | 0 | no |
| simplecrossing | [span4](variants/span4.diff) | 33.05 | 33.37 | +0.84% | 7/8 | 0.594 | 0.600 | 0 | no |
| lavagap | [span4](variants/span4.diff) | 31.11 | 31.31 | +0.48% | 7/8 | 0.615 | 0.614 | 0 | no |
| dynamicobstacles | [span4](variants/span4.diff) | 21.51 | 21.59 | +0.63% | 8/8 | 0.867 | 0.861 | 0 | no |
| multiroom | [span4](variants/span4.diff) | 27.12 | 27.33 | +0.92% | 6/8 | 0.696 | 0.691 | 0 | no |
| unlock | [span4](variants/span4.diff) | 32.20 | 32.49 | +0.96% | 8/8 | 0.607 | 0.603 | 0 | no |
| fetch | [span4](variants/span4.diff) | 30.70 | 30.95 | +0.78% | 8/8 | 0.622 | 0.617 | 0 | no |
| putnear | [span4](variants/span4.diff) | 28.33 | 28.50 | +0.66% | 8/8 | 0.663 | 0.658 | 0 | no |
| redbluedoors | [span4](variants/span4.diff) | 25.27 | 25.56 | +0.89% | 8/8 | 0.795 | 0.789 | 0 | no |

At 512 policies the remaining MLP tasks had adequate replay occupancy. All 12 changes were within 1.1% of the control. Limit time splits at this scale to the wider item-memory inputs.

### spans1

Control `ref`, 1 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [span4](variants/span4.diff) | 0.60 | 0.68 | +12.92% | 7/8 | 0.150 | 0.139 | 0 | pass |
| keycorridor | [span4](variants/span4.diff) | 0.37 | 0.45 | +20.78% | 8/8 | 0.221 | 0.193 | 0 | pass |
| fourrooms | [span4](variants/span4.diff) | 0.61 | 0.67 | +9.83% | 8/8 | 0.143 | 0.134 | 0 | pass |
| dynamicobstacles | [span4](variants/span4.diff) | 0.32 | 0.34 | +4.62% | 8/8 | 0.232 | 0.224 | 0 | pass |

All four checks improved at one learner. The largest gain was 20.78% for KeyCorridor. This also applies when executing policies sequentially.

### spans128

Control `ref`, 128 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [span4](variants/span4.diff) | 24.97 | 25.42 | +2.06% | 8/8 | 0.229 | 0.226 | 0 | no |
| keycorridor | [span4](variants/span4.diff) | 14.15 | 14.46 | +2.19% | 8/8 | 0.361 | 0.357 | 0 | no |
| fourrooms | [span4](variants/span4.diff) | 30.49 | 31.09 | +1.96% | 7/8 | 0.178 | 0.177 | 0 | no |
| dynamicobstacles | [span4](variants/span4.diff) | 21.45 | 21.72 | +1.36% | 8/8 | 0.240 | 0.238 | 0 | no |

No 128-policy trial exceeded 3%. Test intermediate populations to set the crossover. No policy differences.

### columns

Control `dead`, 512 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [gather](variants/gather.diff) | 130.17 | 91.85 | -29.20% | 0/8 | 0.331 | 0.439 | 0 | no |
| empty-8x8 | [view](variants/view.diff) | 130.17 | 97.65 | -24.93% | 0/8 | 0.331 | 0.412 | 0 | no |
| empty-8x8 | [once](variants/once.diff) | 130.17 | 141.23 | +8.82% | 8/8 | 0.331 | 0.307 | 0 | pass |
| empty-8x8 | [align](variants/align.diff) | 130.17 | 142.95 | +9.84% | 8/8 | 0.331 | 0.307 | 0 | pass |
| empty-8x8 | [six](variants/six.diff) | 130.17 | 151.32 | +16.48% | 8/8 | 0.331 | 0.292 | 0 | pass |
| empty-5x5 | [gather](variants/gather.diff) | 137.79 | 95.08 | -30.91% | 0/8 | 0.313 | 0.425 | 0 | no |
| empty-5x5 | [view](variants/view.diff) | 137.79 | 101.15 | -26.60% | 0/8 | 0.313 | 0.401 | 0 | no |
| empty-5x5 | [once](variants/once.diff) | 137.79 | 150.89 | +9.67% | 8/8 | 0.313 | 0.295 | 0 | pass |
| empty-5x5 | [align](variants/align.diff) | 137.79 | 150.12 | +8.89% | 8/8 | 0.313 | 0.296 | 0 | pass |
| empty-5x5 | [six](variants/six.diff) | 137.79 | 156.75 | +14.05% | 8/8 | 0.313 | 0.279 | 0 | pass |

The six-tile path gained 16.48% on Empty-8. It preserves the first 40 contiguous channels and places the remaining front and goal inputs in a final fragment, clearing structurally zero derivatives at allocation. The denser five-tile mapping with per-step zero writes lost about a quarter of throughput. Clearing once helped both packed views but required extra storage. Test a simpler contiguous six-tile version.

### locomotion

Control `moving`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [motion](variants/motion.diff) | 24.42 | 25.57 | +4.65% | 8/8 | 0.768 | 0.738 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 24.42 | 26.78 | +9.54% | 8/8 | 0.768 | 0.706 | 0 | pass |
| dynamicobstacles | [speed](variants/speed.diff) | 24.42 | 26.12 | +7.11% | 8/8 | 0.768 | 0.723 | 0 | pass |
| dynamicobstacles | [rapid](variants/rapid.diff) | 24.42 | 25.78 | +5.32% | 8/8 | 0.768 | 0.732 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 24.42 | 27.57 | +12.94% | 8/8 | 0.768 | 0.688 | 0 | pass |

The highest median at 512 was the sorted object index, compile-time spec, single SIMD rollout and four-row replay. The two-group constant spec also improved. Test the crossover separately.

### mobile1

Control `ref`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 0.33 | 0.45 | +36.55% | 8/8 | 0.129 | 0.104 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 0.33 | 0.47 | +43.85% | 8/8 | 0.129 | 0.101 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 0.33 | 0.42 | +26.01% | 8/8 | 0.129 | 0.108 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 0.33 | 0.46 | +40.45% | 8/8 | 0.129 | 0.106 | 0 | pass |

With one learner the specialized two-group rollout gained 43.85%. The single group was slower than this combination.

### mobile16

Control `ref`, 16 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 4.77 | 6.39 | +34.48% | 8/8 | 0.152 | 0.118 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 4.77 | 6.77 | +41.76% | 8/8 | 0.152 | 0.118 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 4.77 | 6.04 | +26.60% | 8/8 | 0.152 | 0.131 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 4.77 | 6.62 | +38.91% | 8/8 | 0.152 | 0.122 | 0 | pass |

Two groups also won at 16 learners. The index alone gave a 34.48% gain.

### mobile32

Control `ref`, 32 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 8.69 | 11.43 | +31.57% | 8/8 | 0.168 | 0.134 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 8.69 | 12.11 | +39.15% | 8/8 | 0.168 | 0.133 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 8.69 | 10.93 | +25.72% | 8/8 | 0.168 | 0.141 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 8.69 | 11.85 | +36.76% | 8/8 | 0.168 | 0.135 | 0 | pass |

Same ordering at 32 learners. Retain the original group count.

### mobile64

Control `ref`, 64 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 14.44 | 18.01 | +25.30% | 8/8 | 0.190 | 0.159 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 14.44 | 18.81 | +29.79% | 8/8 | 0.190 | 0.152 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 14.44 | 17.51 | +21.29% | 8/8 | 0.190 | 0.162 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 14.44 | 18.53 | +28.14% | 8/8 | 0.190 | 0.155 | 0 | pass |

Keep both groups for 64 policies. The index and constant geometry combined yielded 29.79%.

### mobile128

Control `ref`, 128 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 21.13 | 24.79 | +17.37% | 8/8 | 0.247 | 0.213 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 21.13 | 25.77 | +21.95% | 8/8 | 0.247 | 0.207 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 21.13 | 25.33 | +20.23% | 8/8 | 0.247 | 0.211 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 21.13 | 25.68 | +22.33% | 8/8 | 0.247 | 0.209 | 0 | pass |

At 128 the two schedules are close. Retain two groups below 256.

### mobile256

Control `ref`, 256 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamicobstacles | [moving](variants/moving.diff) | 21.01 | 24.72 | +17.76% | 8/8 | 0.462 | 0.397 | 0 | pass |
| dynamicobstacles | [motion](variants/motion.diff) | 21.01 | 25.55 | +21.20% | 8/8 | 0.462 | 0.387 | 0 | pass |
| dynamicobstacles | [mobility](variants/mobility.diff) | 21.01 | 25.94 | +23.46% | 8/8 | 0.462 | 0.381 | 0 | pass |
| dynamicobstacles | [swift](variants/swift.diff) | 21.01 | 26.42 | +26.23% | 8/8 | 0.462 | 0.375 | 0 | pass |

One group and the split replay now improve on the two-group alternative. Use the combination from 256 policies.

### split32

Control `ref`, 32 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [span4](variants/span4.diff) | 13.47 | 14.49 | +7.35% | 8/8 | 0.119 | 0.114 | 0 | pass |
| keycorridor | [span4](variants/span4.diff) | 7.61 | 8.69 | +13.99% | 8/8 | 0.177 | 0.160 | 0 | pass |
| fourrooms | [span4](variants/span4.diff) | 14.29 | 15.07 | +5.42% | 8/8 | 0.105 | 0.101 | 0 | pass |
| dynamicobstacles | [span4](variants/span4.diff) | 8.79 | 9.05 | +2.99% | 8/8 | 0.159 | 0.155 | 0 | no |

At 32 the four-row split improved the 96-channel and wider non-obstacle MLPs. Dynamic Obstacles gained only 2.99% before other changes.

### split64

Control `ref`, 64 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [span4](variants/span4.diff) | 20.04 | 20.66 | +3.00% | 7/8 | 0.151 | 0.148 | 0 | no |
| keycorridor | [span4](variants/span4.diff) | 11.25 | 12.01 | +6.72% | 8/8 | 0.232 | 0.221 | 0 | pass |
| fourrooms | [span4](variants/span4.diff) | 22.90 | 23.41 | +2.47% | 8/8 | 0.126 | 0.123 | 0 | no |
| dynamicobstacles | [span4](variants/span4.diff) | 14.40 | 14.70 | +2.04% | 8/8 | 0.188 | 0.185 | 0 | no |

Only KeyCorridor cleared 3%. Use the general split up to 32 policies. Additionally split the wider item-memory models at 64 and from 256.

### gru8

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 10.24 | 10.75 | +5.50% | 7/8 | 1.728 | 1.653 | 0 | pass |
| memory | [loaded](variants/loaded.diff) | 10.24 | 10.43 | +2.61% | 7/8 | 1.728 | 1.699 | 0 | no |
| memory | [sync](variants/sync.diff) | 10.24 | 10.16 | -0.29% | 3/8 | 1.728 | 1.740 | 0 | no |
| memory | [masks](variants/masks.diff) | 10.24 | 10.23 | -0.10% | 3/8 | 1.728 | 1.721 | 0 | no |
| memory | [sensor](variants/sensor.diff) | 10.24 | 10.30 | +1.88% | 5/8 | 1.728 | 1.724 | 0 | no |
| memory | [spaces](variants/spaces.diff) | 10.24 | 10.29 | +0.48% | 5/8 | 1.728 | 1.718 | 0 | no |

Eight trajectories per SIMD group with ordinary weight loads gained 5.50%. Holding the entire parameter tensor in registers missed the threshold. The zero-block mapping, camera constants, reduced barriers and bit-parallel visibility did not improve training enough. The two visibility masks also matched on all 16,384 possible seven-bit input pairs.

### packing

Control `dead`, 512 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [plain](variants/plain.diff) | 141.07 | 141.59 | +0.23% | 4/8 | 0.303 | 0.304 | 0 | no |
| empty-8x8 | [six](variants/six.diff) | 141.07 | 162.99 | +15.66% | 8/8 | 0.303 | 0.269 | 0 | pass |
| empty-8x8 | [paired](variants/paired.diff) | 141.07 | 148.83 | +5.53% | 8/8 | 0.303 | 0.290 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 141.07 | 143.14 | +1.39% | 8/8 | 0.303 | 0.299 | 0 | no |
| empty-5x5 | [plain](variants/plain.diff) | 152.92 | 153.56 | +0.46% | 6/8 | 0.283 | 0.278 | 0 | no |
| empty-5x5 | [six](variants/six.diff) | 152.92 | 174.49 | +14.19% | 8/8 | 0.283 | 0.253 | 0 | pass |
| empty-5x5 | [paired](variants/paired.diff) | 152.92 | 159.97 | +4.40% | 8/8 | 0.283 | 0.264 | 0 | pass |
| empty-5x5 | [triad](variants/triad.diff) | 152.92 | 153.01 | +0.11% | 6/8 | 0.283 | 0.282 | 0 | no |

The six-tile scalar tail led both cases. Clearing once without changing the seven fragments gained less than 1%. The paired-last-fragment hypothesis failed. A split into two groups appears less useful with 512 concurrent policies.

### pack1

Control `live`, 1 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 2.40 | 2.21 | -8.62% | 0/8 | 0.052 | 0.054 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 2.40 | 3.64 | +51.07% | 8/8 | 0.052 | 0.042 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack2

Control `live`, 2 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 4.72 | 4.36 | -8.08% | 0/8 | 0.052 | 0.055 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 4.72 | 7.18 | +51.49% | 8/8 | 0.052 | 0.043 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack4

Control `live`, 4 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 9.43 | 8.62 | -8.12% | 0/8 | 0.053 | 0.056 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 9.43 | 14.06 | +49.98% | 8/8 | 0.053 | 0.044 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack8

Control `live`, 8 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 18.57 | 17.06 | -8.39% | 0/8 | 0.052 | 0.055 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 18.57 | 27.82 | +49.25% | 8/8 | 0.052 | 0.043 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack16

Control `live`, 16 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 34.86 | 33.69 | -3.52% | 0/8 | 0.055 | 0.056 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 34.86 | 53.96 | +53.89% | 8/8 | 0.055 | 0.044 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack32

Control `live`, 32 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 61.13 | 60.47 | -0.46% | 3/8 | 0.062 | 0.061 | 0 | no |
| empty-8x8 | [triad](variants/triad.diff) | 61.13 | 84.37 | +37.85% | 8/8 | 0.062 | 0.052 | 0 | pass |

Two groups of three fragments won at low occupancy. The one-group paired load could not reach the 3% threshold.

### pack64

Control `live`, 64 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 93.29 | 102.83 | +10.07% | 8/8 | 0.075 | 0.071 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 93.29 | 121.47 | +30.84% | 8/8 | 0.075 | 0.065 | 0 | pass |

Both passed. Two groups of three fragments led the paired-last-fragment schedule.

### pack128

Control `live`, 128 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 101.34 | 128.13 | +26.29% | 8/8 | 0.116 | 0.100 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 101.34 | 130.80 | +28.75% | 8/8 | 0.116 | 0.099 | 0 | pass |

Both passed. Two groups of three fragments led the paired-last-fragment schedule.

### pack256

Control `live`, 256 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [paired](variants/paired.diff) | 115.26 | 147.89 | +28.43% | 8/8 | 0.192 | 0.158 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 115.26 | 142.66 | +23.71% | 8/8 | 0.192 | 0.163 | 0 | pass |

The one-group paired load overtook the two-group version here. Test the scalar tail before choosing.

### gru1

Control `ref`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 0.21 | 0.26 | +27.43% | 8/8 | 0.202 | 0.163 | 0 | pass |

The eight-trajectory scan also improved at 1 learner. All eight matched controls were slower.

### gru16

Control `ref`, 16 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 2.82 | 3.49 | +23.92% | 8/8 | 0.225 | 0.182 | 0 | pass |

The eight-trajectory scan also improved at 16 learners. All eight matched controls were slower.

### gru64

Control `ref`, 64 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 8.08 | 9.15 | +14.35% | 8/8 | 0.298 | 0.267 | 0 | pass |

The eight-trajectory scan also improved at 64 learners. All eight matched controls were slower.

### gru128

Control `ref`, 128 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 9.15 | 9.78 | +5.38% | 8/8 | 0.515 | 0.485 | 0 | pass |

The eight-trajectory scan also improved at 128 learners. All eight matched controls were slower.

### gru256

Control `ref`, 256 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [warp](variants/warp.diff) | 9.97 | 10.68 | +7.34% | 8/8 | 0.906 | 0.847 | 0 | pass |

The eight-trajectory scan also improved at 256 learners. All eight matched controls were slower.

### wider

Control `ref`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory/h32 | [warp](variants/warp.diff) | 5.83 | 6.13 | +4.89% | 8/8 | 1.564 | 1.487 | 0 | pass |
| memory/float | [warp](variants/warp.diff) | 7.04 | 7.41 | +5.28% | 8/8 | 1.305 | 1.240 | 0 | pass |

Both the wider model and FP32 passed the recurrent replay screen. Keep the split for the fused single recurrent block with two SIMD groups.

### scalar1

Control `live`, 1 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 2.18 | 3.01 | +37.20% | 8/8 | 0.084 | 0.068 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 2.18 | 3.18 | +44.43% | 8/8 | 0.084 | 0.066 | 0 | pass |

Two disjoint three-fragment groups led both single-group and unfused schedules. Use this for fewer than 32 simultaneous models.

### scalar2

Control `live`, 2 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 4.47 | 6.08 | +35.54% | 8/8 | 0.086 | 0.070 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 4.47 | 6.40 | +42.82% | 8/8 | 0.086 | 0.068 | 0 | pass |

Two disjoint three-fragment groups led both single-group and unfused schedules. Use this for fewer than 32 simultaneous models.

### scalar4

Control `live`, 4 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 8.82 | 11.95 | +35.39% | 8/8 | 0.088 | 0.073 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 8.82 | 12.60 | +42.84% | 8/8 | 0.088 | 0.069 | 0 | pass |

Two disjoint three-fragment groups led both single-group and unfused schedules. Use this for fewer than 32 simultaneous models.

### scalar8

Control `live`, 8 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 17.44 | 23.63 | +35.43% | 8/8 | 0.088 | 0.072 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 17.44 | 24.92 | +42.78% | 8/8 | 0.088 | 0.070 | 0 | pass |

Two disjoint three-fragment groups led both single-group and unfused schedules. Use this for fewer than 32 simultaneous models.

### scalar16

Control `live`, 16 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 33.46 | 45.94 | +37.22% | 8/8 | 0.089 | 0.072 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 33.46 | 48.30 | +44.38% | 8/8 | 0.089 | 0.071 | 0 | pass |

Two disjoint three-fragment groups led both single-group and unfused schedules. Use this for fewer than 32 simultaneous models.

### scalar32

Control `live`, 32 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 57.12 | 78.99 | +38.17% | 8/8 | 0.099 | 0.081 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 57.12 | 76.08 | +33.83% | 8/8 | 0.099 | 0.081 | 0 | pass |

One six-fragment group with the scalar tail led both alternatives. Use it from 32 simultaneous models.

### scalar64

Control `live`, 64 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 89.02 | 118.78 | +33.16% | 8/8 | 0.124 | 0.101 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 89.02 | 111.62 | +25.14% | 8/8 | 0.124 | 0.105 | 0 | pass |

One six-fragment group with the scalar tail led both alternatives. Use it from 32 simultaneous models.

### scalar128

Control `live`, 128 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 99.32 | 138.93 | +40.16% | 8/8 | 0.206 | 0.158 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 99.32 | 126.12 | +27.10% | 8/8 | 0.206 | 0.171 | 0 | pass |

One six-fragment group with the scalar tail led both alternatives. Use it from 32 simultaneous models.

### scalar256

Control `live`, 256 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 111.22 | 153.05 | +37.22% | 8/8 | 0.366 | 0.275 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 111.22 | 136.42 | +22.40% | 8/8 | 0.366 | 0.299 | 0 | pass |

One six-fragment group with the scalar tail led both alternatives. Use it from 32 simultaneous models.

### scalar512

Control `live`, 512 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [six](variants/six.diff) | 118.16 | 162.78 | +37.69% | 8/8 | 0.635 | 0.481 | 0 | pass |
| empty-8x8 | [triad](variants/triad.diff) | 118.16 | 143.90 | +21.80% | 8/8 | 0.635 | 0.536 | 0 | pass |

One six-fragment group with the scalar tail led both alternatives. Use it from 32 simultaneous models.

### balance

Control `six`, 512 learners, 131,072 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [adv](variants/adv.diff) | 159.89 | 162.15 | +0.81% | 5/8 | 0.488 | 0.482 | 0 | no |
| empty-8x8 | [truth](variants/truth.diff) | 159.89 | 160.66 | +0.12% | 5/8 | 0.488 | 0.484 | 0 | no |
| empty-8x8 | [carry](variants/carry.diff) | 159.89 | 159.05 | -0.08% | 4/8 | 0.488 | 0.492 | 0 | no |
| empty-8x8 | [pair](variants/pair.diff) | 159.89 | 159.78 | -0.08% | 3/8 | 0.488 | 0.494 | 0 | no |
| empty-8x8 | [vec](variants/vec.diff) | 159.89 | 160.01 | -0.12% | 4/8 | 0.488 | 0.485 | 0 | no |
| empty-8x8 | [geom](variants/geom.diff) | 159.89 | 168.79 | +5.61% | 8/8 | 0.488 | 0.467 | 0 | pass |
| empty-8x8 | [firsts](variants/firsts.diff) | 159.89 | 160.16 | +0.11% | 5/8 | 0.488 | 0.494 | 0 | no |
| empty-5x5 | [adv](variants/adv.diff) | 171.98 | 173.42 | +0.73% | 7/8 | 0.461 | 0.451 | 0 | no |
| empty-5x5 | [truth](variants/truth.diff) | 171.98 | 173.22 | +0.34% | 6/8 | 0.461 | 0.458 | 0 | no |
| empty-5x5 | [carry](variants/carry.diff) | 171.98 | 172.34 | +0.05% | 4/8 | 0.461 | 0.459 | 0 | no |
| empty-5x5 | [pair](variants/pair.diff) | 171.98 | 171.34 | -0.19% | 2/8 | 0.461 | 0.462 | 0 | no |
| empty-5x5 | [vec](variants/vec.diff) | 171.98 | 170.62 | -0.06% | 2/8 | 0.461 | 0.460 | 0 | no |
| empty-5x5 | [geom](variants/geom.diff) | 171.98 | 178.25 | +3.84% | 8/8 | 0.461 | 0.440 | 0 | pass |
| empty-5x5 | [firsts](variants/firsts.diff) | 171.98 | 172.36 | +0.48% | 6/8 | 0.461 | 0.465 | 0 | no |

Constant propagation of the fixed geometry now passed on both workloads. Keep it for the projected 16-wide model. Repeated advantages, on-policy loss algebra, fused statistics, cached gradients and vector optimizer loops all changed median rate by less than 1%. Keep the original implementations.

### integrated

Control `ref`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [selected](variants/selected.diff) | 102.68 | 163.44 | +59.83% | 8/8 | 0.229 | 0.162 | 0 | pass |
| memory | [selected](variants/selected.diff) | 10.51 | 11.06 | +5.84% | 8/8 | 1.692 | 1.610 | 0 | pass |
| dynamicobstacles | [selected](variants/selected.diff) | 21.32 | 28.17 | +32.40% | 8/8 | 0.870 | 0.669 | 0 | pass |
| keycorridor | [selected](variants/selected.diff) | 14.10 | 14.71 | +4.31% | 8/8 | 1.314 | 1.264 | 0 | pass |
| simplecrossing | [selected](variants/selected.diff) | 33.24 | 36.62 | +9.94% | 8/8 | 0.588 | 0.539 | 0 | pass |
| fourrooms | [selected](variants/selected.diff) | 33.14 | 35.96 | +8.25% | 8/8 | 0.576 | 0.536 | 0 | pass |
| empty-5x5 | [selected](variants/selected.diff) | 114.13 | 178.41 | +58.13% | 8/8 | 0.201 | 0.150 | 0 | pass |
| empty-16x16 | [selected](variants/selected.diff) | 37.17 | 40.57 | +9.28% | 8/8 | 0.530 | 0.490 | 0 | pass |
| multiroom | [selected](variants/selected.diff) | 27.22 | 28.53 | +4.74% | 8/8 | 0.682 | 0.655 | 0 | pass |
| doorkey-8x8 | [selected](variants/selected.diff) | 25.82 | 25.69 | -0.49% | 0/8 | 0.778 | 0.779 | 0 | no |
| lavagap | [selected](variants/selected.diff) | 30.74 | 30.77 | +0.18% | 6/8 | 0.621 | 0.622 | 0 | no |
| unlock | [selected](variants/selected.diff) | 31.32 | 31.64 | +0.61% | 5/8 | 0.619 | 0.613 | 0 | no |
| fetch | [selected](variants/selected.diff) | 30.18 | 29.95 | -0.75% | 2/8 | 0.628 | 0.631 | 0 | no |
| putnear | [selected](variants/selected.diff) | 28.42 | 28.35 | -0.33% | 2/8 | 0.656 | 0.658 | 0 | no |
| redbluedoors | [selected](variants/selected.diff) | 25.17 | 25.23 | -0.21% | 3/8 | 0.795 | 0.792 | 0 | no |
| obstructedmaze | [selected](variants/selected.diff) | 11.96 | 12.70 | +5.39% | 6/8 | 1.526 | 1.442 | 0 | pass |

Keep the combined schedule. Ten workloads passed at 512. The six with no applicable specialization changed by less than 1% in either direction. This screen includes the successful trials and controls, with the same command and evaluation seeds in each pair.

### integrated1

Control `ref`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [selected](variants/selected.diff) | 1.48 | 2.77 | +75.94% | 8/8 | 0.048 | 0.038 | 0 | pass |
| memory | [selected](variants/selected.diff) | 0.21 | 0.26 | +27.87% | 8/8 | 0.184 | 0.149 | 0 | pass |
| dynamicobstacles | [selected](variants/selected.diff) | 0.33 | 0.51 | +54.71% | 8/8 | 0.125 | 0.090 | 0 | pass |
| keycorridor | [selected](variants/selected.diff) | 0.38 | 0.46 | +21.27% | 8/8 | 0.119 | 0.103 | 0 | pass |
| simplecrossing | [selected](variants/selected.diff) | 0.77 | 0.88 | +14.10% | 8/8 | 0.071 | 0.066 | 0 | pass |
| fourrooms | [selected](variants/selected.diff) | 0.65 | 0.73 | +12.23% | 8/8 | 0.075 | 0.071 | 0 | pass |
| empty-5x5 | [selected](variants/selected.diff) | 2.08 | 3.58 | +66.74% | 8/8 | 0.040 | 0.033 | 0 | pass |
| empty-16x16 | [selected](variants/selected.diff) | 1.11 | 1.34 | +22.87% | 8/8 | 0.055 | 0.049 | 0 | pass |
| multiroom | [selected](variants/selected.diff) | 0.46 | 0.50 | +8.43% | 8/8 | 0.095 | 0.089 | 0 | pass |
| doorkey-8x8 | [selected](variants/selected.diff) | 0.61 | 0.69 | +13.75% | 8/8 | 0.087 | 0.080 | 0 | pass |
| lavagap | [selected](variants/selected.diff) | 0.66 | 0.73 | +10.92% | 8/8 | 0.076 | 0.071 | 0 | pass |
| unlock | [selected](variants/selected.diff) | 0.71 | 0.78 | +10.48% | 8/8 | 0.074 | 0.070 | 0 | pass |
| fetch | [selected](variants/selected.diff) | 0.58 | 0.63 | +9.12% | 8/8 | 0.081 | 0.076 | 0 | pass |
| putnear | [selected](variants/selected.diff) | 0.56 | 0.61 | +8.39% | 8/8 | 0.084 | 0.080 | 0 | pass |
| redbluedoors | [selected](variants/selected.diff) | 0.62 | 0.71 | +14.21% | 8/8 | 0.084 | 0.077 | 0 | pass |
| obstructedmaze | [selected](variants/selected.diff) | 0.38 | 0.53 | +37.63% | 8/8 | 0.120 | 0.096 | 0 | pass |

Every one of the 16 tasks also improved with one model on the GPU. All 128 timed pairs were faster and had no drift.

### integrated32

Control `ref`, 32 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [selected](variants/selected.diff) | 49.63 | 86.21 | +70.44% | 8/8 | 0.051 | 0.041 | 0 | pass |
| fourrooms | [selected](variants/selected.diff) | 14.30 | 15.62 | +9.53% | 8/8 | 0.105 | 0.097 | 0 | pass |
| doorkey-8x8 | [selected](variants/selected.diff) | 13.64 | 14.62 | +7.46% | 8/8 | 0.116 | 0.111 | 0 | pass |
| keycorridor | [selected](variants/selected.diff) | 7.43 | 8.43 | +13.82% | 8/8 | 0.195 | 0.176 | 0 | pass |
| dynamicobstacles | [selected](variants/selected.diff) | 8.70 | 12.61 | +44.64% | 8/8 | 0.158 | 0.118 | 0 | pass |
| memory | [selected](variants/selected.diff) | 4.94 | 5.94 | +20.43% | 8/8 | 0.247 | 0.211 | 0 | pass |

All six passed at the switch to a single six-fragment group.

### integrated128

Control `ref`, 128 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [selected](variants/selected.diff) | 94.14 | 147.04 | +56.48% | 8/8 | 0.079 | 0.062 | 0 | pass |
| dynamicobstacles | [selected](variants/selected.diff) | 20.60 | 25.21 | +22.22% | 8/8 | 0.251 | 0.210 | 0 | pass |
| keycorridor | [selected](variants/selected.diff) | 13.46 | 13.40 | -0.85% | 2/8 | 0.363 | 0.365 | 0 | no |
| memory | [selected](variants/selected.diff) | 9.74 | 10.17 | +4.71% | 8/8 | 0.475 | 0.458 | 0 | pass |

The item-memory split stays off at 128. KeyCorridor changed by less than 1%. The three other schedules passed.

### integrated256

Control `ref`, 256 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [selected](variants/selected.diff) | 98.93 | 154.34 | +55.60% | 8/8 | 0.129 | 0.101 | 0 | pass |
| dynamicobstacles | [selected](variants/selected.diff) | 20.54 | 25.68 | +25.32% | 8/8 | 0.467 | 0.380 | 0 | pass |
| keycorridor | [selected](variants/selected.diff) | 13.54 | 14.07 | +3.55% | 8/8 | 0.697 | 0.671 | 0 | pass |
| memory | [selected](variants/selected.diff) | 10.12 | 10.85 | +7.46% | 8/8 | 0.886 | 0.829 | 0 | pass |

All four passed. The two occupancy-based switches are active at this size.

### other

Control `ref`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/large | [selected](variants/selected.diff) | 22.26 | 23.92 | +7.33% | 8/8 | 0.515 | 0.484 | 0 | pass |
| empty-8x8/large-direct | [selected](variants/selected.diff) | 13.41 | 14.00 | +4.70% | 6/8 | 0.768 | 0.743 | 0 | pass |
| empty-8x8/features | [selected](variants/selected.diff) | 51.83 | 57.42 | +10.45% | 8/8 | 0.223 | 0.207 | 0 | pass |
| empty-8x8/float | [selected](variants/selected.diff) | 85.01 | 91.54 | +7.36% | 8/8 | 0.159 | 0.152 | 0 | pass |
| memory/h32 | [selected](variants/selected.diff) | 5.86 | 6.20 | +5.82% | 8/8 | 1.544 | 1.468 | 0 | pass |
| memory/float | [selected](variants/selected.diff) | 6.90 | 7.19 | +4.43% | 8/8 | 1.298 | 1.245 | 0 | pass |

Check the combined version with larger or FP32 networks and projections disabled. All six passed.

### scratch

Control `selected`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [plainTile](variants/plainTile.diff) | 25.30 | 23.53 | -7.09% | 0/8 | 0.462 | 0.495 | 0 | no |
| doorkey-8x8 | [padTile](variants/padTile.diff) | 25.30 | 23.27 | -8.00% | 0/8 | 0.462 | 0.499 | 0 | no |
| doorkey-8x8 | [padEight](variants/padEight.diff) | 25.30 | 23.44 | -7.56% | 0/8 | 0.462 | 0.496 | 0 | no |
| keycorridor | [plainTile](variants/plainTile.diff) | 14.68 | 13.83 | -6.04% | 0/8 | 0.694 | 0.738 | 0 | no |
| keycorridor | [padTile](variants/padTile.diff) | 14.68 | 13.86 | -5.97% | 0/8 | 0.694 | 0.737 | 0 | no |
| keycorridor | [padEight](variants/padEight.diff) | 14.68 | 13.79 | -6.47% | 0/8 | 0.694 | 0.743 | 0 | no |
| fourrooms | [plainTile](variants/plainTile.diff) | 37.00 | 35.49 | -4.12% | 0/8 | 0.295 | 0.306 | 0 | no |
| fourrooms | [padTile](variants/padTile.diff) | 37.00 | 34.78 | -5.92% | 0/8 | 0.295 | 0.312 | 0 | no |
| fourrooms | [padEight](variants/padEight.diff) | 37.00 | 34.86 | -5.93% | 0/8 | 0.295 | 0.310 | 0 | no |
| dynamicobstacles | [plainTile](variants/plainTile.diff) | 28.52 | 26.22 | -7.99% | 0/8 | 0.375 | 0.405 | 0 | no |
| dynamicobstacles | [padTile](variants/padTile.diff) | 28.52 | 24.67 | -13.49% | 0/8 | 0.375 | 0.427 | 0 | no |
| dynamicobstacles | [padEight](variants/padEight.diff) | 28.52 | 24.67 | -13.46% | 0/8 | 0.375 | 0.427 | 0 | no |

Reject staging the observation writes. All twelve combinations lost on every pair. Extra copying and group storage did not pay back the cost. Per-row padding was particularly slow with a single SIMD group.

### jacobian

Control `selected`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head8](variants/head8.diff) | 25.52 | 25.52 | -0.28% | 3/8 | 0.458 | 0.458 | 0 | no |
| doorkey-8x8 | [head16](variants/head16.diff) | 25.52 | 26.15 | +2.56% | 8/8 | 0.458 | 0.450 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 25.52 | 26.47 | +3.54% | 8/8 | 0.458 | 0.447 | 0 | pass |
| keycorridor | [head8](variants/head8.diff) | 14.64 | 14.66 | +0.36% | 5/8 | 0.698 | 0.698 | 0 | no |
| keycorridor | [head16](variants/head16.diff) | 14.64 | 14.99 | +2.59% | 8/8 | 0.698 | 0.684 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 14.64 | 15.15 | +3.90% | 8/8 | 0.698 | 0.678 | 0 | pass |
| fourrooms | [head8](variants/head8.diff) | 36.80 | 36.96 | +0.30% | 7/8 | 0.298 | 0.296 | 0 | no |
| fourrooms | [head16](variants/head16.diff) | 36.80 | 38.40 | +3.86% | 8/8 | 0.298 | 0.288 | 0 | pass |
| fourrooms | [head32](variants/head32.diff) | 36.80 | 39.24 | +6.03% | 8/8 | 0.298 | 0.284 | 0 | pass |
| dynamicobstacles | [head8](variants/head8.diff) | 28.45 | 28.79 | +1.17% | 8/8 | 0.374 | 0.371 | 0 | no |
| dynamicobstacles | [head16](variants/head16.diff) | 28.45 | 29.45 | +3.32% | 8/8 | 0.374 | 0.365 | 0 | pass |
| dynamicobstacles | [head32](variants/head32.diff) | 28.45 | 29.88 | +5.08% | 8/8 | 0.374 | 0.360 | 0 | pass |

Combining the 32-channel head gradient and activation Jacobian gave the largest improvement on all four workloads. Try smaller populations before dispatching one group per model.

### ragged

Control `selected`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [w8](variants/w8.diff) | 14.78 | 13.69 | -7.37% | 0/8 | 0.690 | 0.735 | 0 | no |
| keycorridor | [w24](variants/w24.diff) | 14.78 | 15.32 | +3.79% | 8/8 | 0.690 | 0.670 | 0 | pass |
| keycorridor | [w32](variants/w32.diff) | 14.78 | 15.51 | +5.23% | 8/8 | 0.690 | 0.665 | 0 | pass |
| keycorridor | [w48](variants/w48.diff) | 14.78 | 8.65 | -41.48% | 0/8 | 0.690 | 1.094 | 0 | no |
| keycorridor | [w64](variants/w64.diff) | 14.78 | 7.28 | -50.68% | 0/8 | 0.690 | 1.276 | 0 | no |
| keycorridor | [transpose](variants/transpose.diff) | 14.78 | 11.40 | -22.75% | 0/8 | 0.690 | 0.858 | 0 | no |
| obstructedmaze | [w8](variants/w8.diff) | 12.80 | 11.68 | -8.70% | 0/8 | 0.775 | 0.840 | 0 | no |
| obstructedmaze | [w24](variants/w24.diff) | 12.80 | 13.30 | +3.97% | 8/8 | 0.775 | 0.752 | 0 | pass |
| obstructedmaze | [w32](variants/w32.diff) | 12.80 | 13.52 | +5.76% | 8/8 | 0.775 | 0.741 | 0 | pass |
| obstructedmaze | [w48](variants/w48.diff) | 12.80 | 7.09 | -44.58% | 0/8 | 0.775 | 1.301 | 0 | no |
| obstructedmaze | [w64](variants/w64.diff) | 12.80 | 5.84 | -54.38% | 0/8 | 0.775 | 1.556 | 0 | no |
| obstructedmaze | [transpose](variants/transpose.diff) | 12.80 | 9.36 | -26.85% | 0/8 | 0.775 | 1.015 | 0 | no |

Use a uniform tile with 32 columns and zero arithmetic in its last two fragments. This recovered both item-memory tasks and cleared 5%. The 24-column alternative helped less. Transposing the product lost about a quarter of training throughput. Both larger tiles and an eight-column tile were slower still.

### head1

Control `selected`, 1 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 0.67 | 0.66 | -1.30% | 1/8 | 0.072 | 0.074 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 0.67 | 0.66 | -1.88% | 0/8 | 0.072 | 0.074 | 0 | no |
| keycorridor | [head16](variants/head16.diff) | 0.45 | 0.45 | -0.49% | 3/8 | 0.089 | 0.087 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 0.45 | 0.44 | -1.62% | 1/8 | 0.089 | 0.089 | 0 | no |
| fourrooms | [head16](variants/head16.diff) | 0.74 | 0.75 | +0.00% | 4/8 | 0.063 | 0.062 | 0 | no |
| fourrooms | [head32](variants/head32.diff) | 0.74 | 0.74 | -1.11% | 2/8 | 0.063 | 0.063 | 0 | no |

Neither fused head cleared 3%. Leave these dispatches separate at lower occupancy.

### head16

Control `selected`, 16 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 8.63 | 8.68 | +0.29% | 4/8 | 0.083 | 0.085 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 8.63 | 8.58 | -0.49% | 0/8 | 0.083 | 0.083 | 0 | no |
| keycorridor | [head16](variants/head16.diff) | 5.55 | 5.54 | -0.13% | 4/8 | 0.104 | 0.104 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 5.55 | 5.51 | -0.58% | 0/8 | 0.104 | 0.105 | 0 | no |
| fourrooms | [head16](variants/head16.diff) | 9.33 | 9.29 | +0.57% | 5/8 | 0.068 | 0.068 | 0 | no |
| fourrooms | [head32](variants/head32.diff) | 9.33 | 9.35 | +0.32% | 5/8 | 0.068 | 0.068 | 0 | no |

Neither fused head cleared 3%. Leave these dispatches separate at lower occupancy.

### head32

Control `selected`, 32 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 14.52 | 14.70 | +1.19% | 8/8 | 0.092 | 0.091 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 14.52 | 14.63 | +0.76% | 8/8 | 0.092 | 0.092 | 0 | no |
| keycorridor | [head16](variants/head16.diff) | 8.79 | 8.83 | +0.38% | 8/8 | 0.125 | 0.124 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 8.79 | 8.80 | +0.01% | 4/8 | 0.125 | 0.125 | 0 | no |
| fourrooms | [head16](variants/head16.diff) | 15.97 | 16.23 | +1.58% | 8/8 | 0.077 | 0.076 | 0 | no |
| fourrooms | [head32](variants/head32.diff) | 15.97 | 16.13 | +1.08% | 8/8 | 0.077 | 0.076 | 0 | no |

Neither fused head cleared 3%. Leave these dispatches separate at lower occupancy.

### head64

Control `selected`, 64 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 20.29 | 20.53 | +1.27% | 8/8 | 0.120 | 0.119 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 20.29 | 20.64 | +1.76% | 8/8 | 0.120 | 0.119 | 0 | no |
| keycorridor | [head16](variants/head16.diff) | 12.17 | 12.37 | +1.47% | 7/8 | 0.172 | 0.167 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 12.17 | 12.40 | +2.22% | 8/8 | 0.172 | 0.168 | 0 | no |
| fourrooms | [head16](variants/head16.diff) | 25.01 | 25.56 | +2.05% | 8/8 | 0.093 | 0.092 | 0 | no |
| fourrooms | [head32](variants/head32.diff) | 25.01 | 25.54 | +2.24% | 8/8 | 0.093 | 0.092 | 0 | no |

Neither fused head cleared 3%. Leave these dispatches separate at lower occupancy.

### head128

Control `selected`, 128 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 25.08 | 25.83 | +3.06% | 7/8 | 0.177 | 0.173 | 0 | pass |
| doorkey-8x8 | [head32](variants/head32.diff) | 25.08 | 26.17 | +4.35% | 8/8 | 0.177 | 0.171 | 0 | pass |
| keycorridor | [head16](variants/head16.diff) | 14.22 | 14.59 | +2.67% | 8/8 | 0.270 | 0.265 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 14.22 | 14.74 | +3.62% | 8/8 | 0.270 | 0.263 | 0 | pass |
| fourrooms | [head16](variants/head16.diff) | 33.48 | 34.88 | +4.31% | 8/8 | 0.129 | 0.126 | 0 | pass |
| fourrooms | [head32](variants/head32.diff) | 33.48 | 35.46 | +5.94% | 8/8 | 0.129 | 0.124 | 0 | pass |

The 32-column version passed on all three. Start fusing at 128 models.

### head256

Control `selected`, 256 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [head16](variants/head16.diff) | 25.42 | 26.10 | +2.80% | 8/8 | 0.324 | 0.318 | 0 | no |
| doorkey-8x8 | [head32](variants/head32.diff) | 25.42 | 26.49 | +4.15% | 8/8 | 0.324 | 0.314 | 0 | pass |
| keycorridor | [head16](variants/head16.diff) | 14.70 | 15.04 | +2.38% | 8/8 | 0.502 | 0.492 | 0 | no |
| keycorridor | [head32](variants/head32.diff) | 14.70 | 15.18 | +3.15% | 8/8 | 0.502 | 0.489 | 0 | pass |
| fourrooms | [head16](variants/head16.diff) | 35.33 | 36.83 | +4.23% | 8/8 | 0.225 | 0.218 | 0 | pass |
| fourrooms | [head32](variants/head32.diff) | 35.33 | 37.31 | +5.65% | 8/8 | 0.225 | 0.215 | 0 | pass |

The 32-column version passed on all three. Start fusing at 128 models.

### joint1

Control `selected`, 1 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 0.46 | 0.44 | -3.35% | 0/8 | 0.086 | 0.088 | 0 | no |
| obstructedmaze | [together](variants/together.diff) | 0.52 | 0.50 | -4.99% | 0/8 | 0.078 | 0.081 | 0 | no |

The padded input tile alone cost 3.35% and 4.99% at one learner. Reject it at this population.

### joint16

Control `selected`, 16 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 5.55 | 5.49 | -0.75% | 0/8 | 0.104 | 0.105 | 0 | no |
| obstructedmaze | [together](variants/together.diff) | 5.85 | 5.78 | -1.16% | 0/8 | 0.100 | 0.100 | 0 | no |

Neither item-memory task improved at 16. Keep the original tiling.

### joint32

Control `selected`, 32 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 8.77 | 8.96 | +2.16% | 8/8 | 0.125 | 0.123 | 0 | no |
| obstructedmaze | [together](variants/together.diff) | 8.86 | 9.01 | +1.86% | 8/8 | 0.123 | 0.122 | 0 | no |

Both improved by less than 3%. Retain the original tiling.

### joint64

Control `selected`, 64 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 12.23 | 12.56 | +2.72% | 8/8 | 0.168 | 0.165 | 0 | no |
| obstructedmaze | [together](variants/together.diff) | 11.36 | 11.74 | +3.33% | 8/8 | 0.177 | 0.173 | 0 | pass |

Only the maze passed. Keep the simple choice of one common crossover with the head schedule.

### joint128

Control `selected`, 128 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 14.21 | 15.38 | +8.19% | 8/8 | 0.271 | 0.254 | 0 | pass |
| obstructedmaze | [together](variants/together.diff) | 12.43 | 13.56 | +9.29% | 8/8 | 0.301 | 0.280 | 0 | pass |

Both improvements now combine. The two configurations passed at 128 learners.

### joint256

Control `selected`, 256 learners, 24,576 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [together](variants/together.diff) | 14.67 | 16.01 | +8.99% | 8/8 | 0.503 | 0.468 | 0 | pass |
| obstructedmaze | [together](variants/together.diff) | 12.89 | 14.19 | +10.20% | 8/8 | 0.562 | 0.515 | 0 | pass |

Both 256-policy trials improved again, for the same model digests.

### joint

Control `selected`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [together](variants/together.diff) | 25.77 | 26.86 | +4.33% | 8/8 | 0.777 | 0.752 | 0 | pass |
| fourrooms | [together](variants/together.diff) | 35.97 | 38.09 | +5.95% | 8/8 | 0.535 | 0.510 | 0 | pass |
| keycorridor | [together](variants/together.diff) | 14.74 | 16.11 | +9.44% | 8/8 | 1.261 | 1.164 | 0 | pass |
| simplecrossing | [together](variants/together.diff) | 36.56 | 38.85 | +6.20% | 8/8 | 0.539 | 0.513 | 0 | pass |
| lavagap | [together](variants/together.diff) | 31.21 | 32.83 | +5.20% | 8/8 | 0.613 | 0.586 | 0 | pass |
| dynamicobstacles | [together](variants/together.diff) | 28.43 | 29.76 | +4.78% | 8/8 | 0.664 | 0.637 | 0 | pass |
| multiroom | [together](variants/together.diff) | 28.47 | 29.81 | +4.57% | 8/8 | 0.656 | 0.629 | 0 | pass |
| unlock | [together](variants/together.diff) | 32.25 | 34.02 | +5.50% | 8/8 | 0.603 | 0.576 | 0 | pass |
| fetch | [together](variants/together.diff) | 30.60 | 32.13 | +4.87% | 8/8 | 0.616 | 0.590 | 0 | pass |
| putnear | [together](variants/together.diff) | 28.53 | 29.91 | +4.96% | 8/8 | 0.655 | 0.626 | 0 | pass |
| redbluedoors | [together](variants/together.diff) | 25.63 | 26.64 | +4.01% | 8/8 | 0.778 | 0.754 | 0 | pass |
| obstructedmaze | [together](variants/together.diff) | 12.72 | 14.15 | +11.06% | 8/8 | 1.447 | 1.312 | 0 | pass |

At 512 the fused head and padded FP16 tile improved all twelve applicable workloads. Test the unpadded FP32 head separately before enabling it.

### floatHead

Control `selected`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/float | [together](variants/together.diff) | 12.40 | 12.96 | +4.47% | 8/8 | 0.830 | 0.800 | 0 | pass |
| keycorridor/float | [together](variants/together.diff) | 8.27 | 8.34 | +0.89% | 5/8 | 1.167 | 1.155 | 0 | no |
| fourrooms/float | [together](variants/together.diff) | 22.61 | 24.29 | +7.38% | 8/8 | 0.464 | 0.435 | 0 | pass |
| dynamicobstacles/float | [together](variants/together.diff) | 17.29 | 18.23 | +5.52% | 8/8 | 0.582 | 0.561 | 0 | pass |

The fused head on the three FP32 variants without a 176-channel input passed. The FP32 KeyCorridor gain with padding was just 0.89%, so restrict padded columns to FP16.

### matching

Control `selected`, 512 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/objects | [fuse32](variants/fuse32.diff) | 12.32 | 12.77 | +3.56% | 8/8 | 0.779 | 0.754 | 0 | pass |
| doorkey-8x8/objects | [fuse32](variants/fuse32.diff) | 11.96 | 12.61 | +4.66% | 8/8 | 0.852 | 0.820 | 0 | pass |
| fourrooms/objects | [fuse32](variants/fuse32.diff) | 12.07 | 12.43 | +3.34% | 8/8 | 0.794 | 0.772 | 0 | pass |
| keycorridor/objects | [fuse32](variants/fuse32.diff) | 11.30 | 11.68 | +3.67% | 8/8 | 0.871 | 0.848 | 0 | pass |
| dynamicobstacles/objects | [fuse32](variants/fuse32.diff) | 12.33 | 12.79 | +3.47% | 8/8 | 0.777 | 0.746 | 0 | pass |
| simplecrossing/objects | [fuse32](variants/fuse32.diff) | 12.26 | 12.75 | +4.22% | 8/8 | 0.807 | 0.779 | 0 | pass |

Keep the 32-wide head at 512 policies in FP32 with the ordinary input tiling. The six predeclared full-board settings cleared 3% with 48/48 faster pairs.

### tap128

Control `selected`, 128 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor/objects | [fuse32](variants/fuse32.diff) | 11.02 | 11.60 | +5.91% | 8/8 | 0.248 | 0.239 | 0 | pass |
| fourrooms/objects | [fuse32](variants/fuse32.diff) | 12.20 | 12.72 | +4.57% | 8/8 | 0.223 | 0.213 | 0 | pass |
| keycorridor | [fuse32](variants/fuse32.diff) | 14.20 | 15.38 | +8.27% | 8/8 | 0.200 | 0.190 | 0 | pass |

The cutoff at 128 passed both full-board FP32 controls and the original FP16 KeyCorridor setting.

### fewTaps

Control `selected`, 1 learners, 65,536 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [fuse32](variants/fuse32.diff) | 0.45 | 0.45 | +0.00% | 4/8 | 0.185 | 0.189 | 0 | no |
| obstructedmaze | [fuse32](variants/fuse32.diff) | 0.52 | 0.52 | +0.08% | 6/8 | 0.165 | 0.162 | 0 | no |

The single-policy regression from padded columns disappeared with the occupancy guard. Both tasks are within 0.1% of control.

### hidden

Control `selected`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [fuse32](variants/fuse32.diff) | 14.73 | 16.12 | +9.72% | 8/8 | 1.286 | 1.185 | 0 | pass |
| obstructedmaze | [fuse32](variants/fuse32.diff) | 11.91 | 12.85 | +8.18% | 8/8 | 1.551 | 1.452 | 0 | pass |
| fourrooms | [fuse32](variants/fuse32.diff) | 34.61 | 36.68 | +5.91% | 8/8 | 0.571 | 0.545 | 0 | pass |
| doorkey-8x8 | [fuse32](variants/fuse32.diff) | 24.61 | 25.58 | +4.15% | 8/8 | 0.836 | 0.804 | 0 | pass |

The fully gated version also passed on all four FP16 workloads.

### stripes

Control `fuse32`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [strip8](variants/strip8.diff) | 25.25 | 25.23 | -0.11% | 3/8 | 0.479 | 0.480 | 0 | no |
| doorkey-8x8 | [strip16](variants/strip16.diff) | 25.25 | 25.00 | -0.81% | 2/8 | 0.479 | 0.486 | 0 | no |
| keycorridor | [strip8](variants/strip8.diff) | 15.30 | 15.00 | -2.02% | 0/8 | 0.698 | 0.709 | 0 | no |
| keycorridor | [strip16](variants/strip16.diff) | 15.30 | 14.86 | -2.83% | 0/8 | 0.698 | 0.711 | 0 | no |
| memory | [strip8](variants/strip8.diff) | 10.91 | 11.15 | +2.03% | 8/8 | 0.862 | 0.853 | 0 | no |
| memory | [strip16](variants/strip16.diff) | 10.91 | 11.13 | +1.96% | 8/8 | 0.862 | 0.850 | 0 | no |
| fourrooms | [strip8](variants/strip8.diff) | 37.92 | 37.12 | -2.19% | 0/8 | 0.301 | 0.311 | 0 | no |
| fourrooms | [strip16](variants/strip16.diff) | 37.92 | 37.12 | -2.05% | 0/8 | 0.301 | 0.309 | 0 | no |
| dynamicobstacles | [strip8](variants/strip8.diff) | 28.91 | 28.84 | +0.10% | 4/8 | 0.390 | 0.389 | 0 | no |
| dynamicobstacles | [strip16](variants/strip16.diff) | 28.91 | 28.97 | +0.12% | 5/8 | 0.390 | 0.389 | 0 | no |
| simplecrossing | [strip8](variants/strip8.diff) | 37.52 | 36.67 | -2.10% | 0/8 | 0.322 | 0.325 | 0 | no |
| simplecrossing | [strip16](variants/strip16.diff) | 37.52 | 36.91 | -1.66% | 1/8 | 0.322 | 0.327 | 0 | no |

Reject direct interleaving in FP16. Memory gained only 2%. Neither stride passed the cutoff and both hurt KeyCorridor and FourRooms.

### stripesFloat

Control `fuse32`, 512 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/objects | [strip8](variants/strip8.diff) | 12.16 | 13.02 | +6.99% | 8/8 | 0.807 | 0.765 | 0 | pass |
| empty-8x8/objects | [strip16](variants/strip16.diff) | 12.16 | 13.21 | +8.70% | 8/8 | 0.807 | 0.758 | 0 | pass |
| doorkey-8x8/objects | [strip8](variants/strip8.diff) | 11.94 | 12.88 | +7.97% | 8/8 | 0.875 | 0.833 | 0 | pass |
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 11.94 | 13.01 | +8.52% | 8/8 | 0.875 | 0.823 | 0 | pass |
| fourrooms/objects | [strip8](variants/strip8.diff) | 11.81 | 12.71 | +7.65% | 8/8 | 0.811 | 0.762 | 0 | pass |
| fourrooms/objects | [strip16](variants/strip16.diff) | 11.81 | 12.75 | +7.88% | 8/8 | 0.811 | 0.762 | 0 | pass |
| keycorridor/objects | [strip8](variants/strip8.diff) | 11.06 | 11.87 | +7.38% | 8/8 | 0.897 | 0.848 | 0 | pass |
| keycorridor/objects | [strip16](variants/strip16.diff) | 11.06 | 11.99 | +8.76% | 8/8 | 0.897 | 0.842 | 0 | pass |
| dynamicobstacles/objects | [strip8](variants/strip8.diff) | 12.14 | 12.73 | +4.94% | 8/8 | 0.796 | 0.752 | 0 | pass |
| dynamicobstacles/objects | [strip16](variants/strip16.diff) | 12.14 | 12.85 | +6.05% | 8/8 | 0.796 | 0.753 | 0 | pass |
| simplecrossing/objects | [strip8](variants/strip8.diff) | 12.08 | 12.98 | +7.70% | 8/8 | 0.824 | 0.784 | 0 | pass |
| simplecrossing/objects | [strip16](variants/strip16.diff) | 12.08 | 13.08 | +8.46% | 8/8 | 0.824 | 0.779 | 0 | pass |

At 512 concurrent FP32 policies the 16-lane layout led every matched comparison. Verify the gain on smaller populations before setting the switch.

### sight

Control `fuse32`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 10.95 | 13.24 | +20.95% | 8/8 | 0.866 | 0.716 | 0 | pass |
| memory | [portrait](variants/portrait.diff) | 10.95 | 10.97 | +0.27% | 6/8 | 0.866 | 0.861 | 0 | no |
| memory | [vision](variants/vision.diff) | 10.95 | 13.32 | +21.81% | 8/8 | 0.866 | 0.723 | 0 | pass |

Choose the unmodified public history with a table of first-person sensor outputs. The history-only change gained 0.27%, so drop it. Camera construction plus lookup improved the population by 20.95%. Test smaller populations, widths and precisions before enabling it.

### stripe1

Control `fuse32`, 1 learners, 32,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 0.56 | 0.55 | -1.23% | 0/8 | 0.099 | 0.097 | 0 | no |
| keycorridor/objects | [strip16](variants/strip16.diff) | 0.41 | 0.40 | -1.22% | 0/8 | 0.113 | 0.115 | 0 | no |

Neither FP32 role cleared 3%. Keep ordinary sample-major storage.

### stripe16

Control `fuse32`, 16 learners, 32,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 6.40 | 6.34 | -0.96% | 1/8 | 0.123 | 0.127 | 0 | no |
| keycorridor/objects | [strip16](variants/strip16.diff) | 5.00 | 4.98 | -0.71% | 1/8 | 0.143 | 0.147 | 0 | no |

Neither FP32 role cleared 3%. Keep ordinary sample-major storage.

### stripe32

Control `fuse32`, 32 learners, 32,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 9.47 | 9.53 | +0.65% | 8/8 | 0.155 | 0.156 | 0 | no |
| keycorridor/objects | [strip16](variants/strip16.diff) | 7.80 | 7.85 | +0.43% | 8/8 | 0.180 | 0.177 | 0 | no |

Neither FP32 role cleared 3%. Keep ordinary sample-major storage.

### stripe64

Control `fuse32`, 64 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 12.10 | 12.21 | +0.85% | 7/8 | 0.135 | 0.136 | 0 | no |
| keycorridor/objects | [strip16](variants/strip16.diff) | 10.60 | 10.71 | +1.08% | 8/8 | 0.144 | 0.146 | 0 | no |

Neither FP32 role cleared 3%. Keep ordinary sample-major storage.

### stripe128

Control `fuse32`, 128 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 12.26 | 12.67 | +3.57% | 8/8 | 0.241 | 0.236 | 0 | pass |
| keycorridor/objects | [strip16](variants/strip16.diff) | 10.98 | 11.49 | +4.30% | 8/8 | 0.250 | 0.242 | 0 | pass |

Both FP32 roles passed. Switch to the 16-lane layout at 128 simultaneous policies.

### stripe256

Control `fuse32`, 256 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8/objects | [strip16](variants/strip16.diff) | 12.56 | 13.31 | +6.78% | 8/8 | 0.443 | 0.427 | 0 | pass |
| keycorridor/objects | [strip16](variants/strip16.diff) | 11.42 | 12.07 | +5.65% | 8/8 | 0.461 | 0.443 | 0 | pass |

Both FP32 roles passed. Switch to the 16-lane layout at 128 simultaneous policies.

### cam1

Control `fuse32`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 0.26 | 0.39 | +48.08% | 8/8 | 0.163 | 0.118 | 0 | pass |
| memory/float | [camera](variants/camera.diff) | 0.25 | 0.37 | +49.80% | 8/8 | 0.166 | 0.116 | 0 | pass |
| memory/h32 | [camera](variants/camera.diff) | 0.14 | 0.17 | +20.07% | 8/8 | 0.287 | 0.245 | 0 | pass |

Every Memory setting passed in both timings and policy identity, including the first build of all four camera layouts. Keep for the tested recurrent family.

### cam16

Control `fuse32`, 16 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 3.47 | 4.75 | +36.95% | 8/8 | 0.190 | 0.150 | 0 | pass |
| memory/float | [camera](variants/camera.diff) | 3.06 | 4.13 | +35.02% | 8/8 | 0.220 | 0.171 | 0 | pass |
| memory/h32 | [camera](variants/camera.diff) | 1.95 | 2.29 | +17.36% | 8/8 | 0.321 | 0.282 | 0 | pass |

Every Memory setting passed in both timings and policy identity, including the first build of all four camera layouts. Keep for the tested recurrent family.

### cam32

Control `fuse32`, 32 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 5.92 | 8.00 | +35.26% | 8/8 | 0.225 | 0.176 | 0 | pass |
| memory/float | [camera](variants/camera.diff) | 5.03 | 6.65 | +32.32% | 8/8 | 0.258 | 0.201 | 0 | pass |
| memory/h32 | [camera](variants/camera.diff) | 3.42 | 4.02 | +17.39% | 8/8 | 0.364 | 0.315 | 0 | pass |

Every Memory setting passed in both timings and policy identity, including the first build of all four camera layouts. Keep for the tested recurrent family.

### cam128

Control `fuse32`, 128 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 10.22 | 12.24 | +19.74% | 8/8 | 0.264 | 0.226 | 0 | pass |
| memory/float | [camera](variants/camera.diff) | 6.69 | 8.00 | +19.36% | 8/8 | 0.370 | 0.319 | 0 | pass |
| memory/h32 | [camera](variants/camera.diff) | 5.63 | 6.15 | +8.86% | 8/8 | 0.444 | 0.407 | 0 | pass |

Every Memory setting passed in both timings and policy identity, including the first build of all four camera layouts. Keep for the tested recurrent family.

### cam512

Control `fuse32`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera](variants/camera.diff) | 10.85 | 13.27 | +22.01% | 8/8 | 0.860 | 0.720 | 0 | pass |
| memory/float | [camera](variants/camera.diff) | 6.97 | 8.08 | +16.04% | 8/8 | 1.305 | 1.135 | 0 | pass |
| memory/h32 | [camera](variants/camera.diff) | 5.97 | 6.65 | +11.34% | 8/8 | 1.538 | 1.389 | 0 | pass |

Every Memory setting passed in both timings and policy identity, including the first build of all four camera layouts. Keep for the tested recurrent family.

### layoutFP32

Control `fuse32`, 512 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/objects | [camera16](variants/camera16.diff) | 12.15 | 13.30 | +9.88% | 8/8 | 0.815 | 0.758 | 0 | pass |
| doorkey-8x8/objects | [camera16](variants/camera16.diff) | 11.94 | 13.07 | +9.06% | 8/8 | 0.869 | 0.823 | 0 | pass |
| fourrooms/objects | [camera16](variants/camera16.diff) | 11.78 | 12.87 | +8.95% | 8/8 | 0.817 | 0.762 | 0 | pass |
| keycorridor/objects | [camera16](variants/camera16.diff) | 11.07 | 11.98 | +8.38% | 8/8 | 0.896 | 0.847 | 0 | pass |
| dynamicobstacles/objects | [camera16](variants/camera16.diff) | 12.16 | 12.83 | +5.57% | 8/8 | 0.790 | 0.756 | 0 | pass |
| simplecrossing/objects | [camera16](variants/camera16.diff) | 12.07 | 13.07 | +8.57% | 8/8 | 0.832 | 0.778 | 0 | pass |

Keep the scoped 16-lane layout for FP32 full-board item memory. All 48 confirming timing pairs improved, with unchanged policy and episode records.

### layout128

Control `fuse32`, 128 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor/objects | [camera16](variants/camera16.diff) | 11.03 | 11.51 | +3.88% | 8/8 | 0.254 | 0.248 | 0 | pass |
| memory | [camera16](variants/camera16.diff) | 10.31 | 12.20 | +18.11% | 8/8 | 0.260 | 0.223 | 0 | pass |

Both choices passed at the 128-policy crossover.

### layoutMemory

Control `fuse32`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera16](variants/camera16.diff) | 10.93 | 13.27 | +21.43% | 8/8 | 0.867 | 0.722 | 0 | pass |
| memory/float | [camera16](variants/camera16.diff) | 6.95 | 8.10 | +16.64% | 8/8 | 1.306 | 1.131 | 0 | pass |
| memory/h32 | [camera16](variants/camera16.diff) | 5.95 | 6.62 | +11.12% | 8/8 | 1.546 | 1.395 | 0 | pass |

The combined build passed on the original Memory recipe, the FP32 control and the wider recurrent model.

### layout1

Control `fuse32`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [camera16](variants/camera16.diff) | 0.26 | 0.38 | +45.25% | 8/8 | 0.159 | 0.122 | 0 | pass |
| memory/float | [camera16](variants/camera16.diff) | 0.25 | 0.37 | +48.73% | 8/8 | 0.166 | 0.122 | 0 | pass |
| memory/h32 | [camera16](variants/camera16.diff) | 0.14 | 0.16 | +18.08% | 8/8 | 0.279 | 0.247 | 0 | pass |
| keycorridor/objects | [camera16](variants/camera16.diff) | 0.41 | 0.41 | -0.30% | 0/8 | 0.118 | 0.115 | 0 | no |
| empty-8x8 | [camera16](variants/camera16.diff) | 2.86 | 2.95 | -2.05% | 3/8 | 0.038 | 0.041 | 0 | no |

All three single-policy Memory settings improved. The FP32 change is off at this size, with a 0.3% loss on KeyCorridor. Empty-8 had a 2.05% paired loss in brief jobs despite a higher unpaired median. Investigate both unchanged paths over longer trials.

### layoutSanity

Control `fuse32`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [camera16](variants/camera16.diff) | 15.34 | 15.34 | -0.05% | 4/8 | 0.696 | 0.689 | 0 | no |
| doorkey-8x8 | [camera16](variants/camera16.diff) | 25.62 | 25.88 | +1.28% | 8/8 | 0.485 | 0.481 | 0 | no |
| dynamicobstacles | [camera16](variants/camera16.diff) | 29.01 | 29.04 | -0.14% | 3/8 | 0.391 | 0.386 | 0 | no |
| empty-8x8 | [camera16](variants/camera16.diff) | 162.87 | 163.85 | +0.43% | 7/8 | 0.110 | 0.111 | 0 | no |

These four FP16 controls do not use either change. Shifts in median paired rate were within 1.3% of the control, with zero drift.

### idleCamera

Control `fuse32`, 1 learners, 256,000 decisions per learner, 14 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8 | [camera16](variants/camera16.diff) | 4.28 | 4.28 | +0.53% | 9/14 | 0.086 | 0.087 | 0 | no |
| keycorridor/objects | [camera16](variants/camera16.diff) | 0.41 | 0.41 | -0.43% | 0/14 | 0.678 | 0.674 | 0 | no |

Longer jobs with the same controls found a 0.53% median gain on Empty and a consistent 0.43% loss on KeyCorridor. The previous 32K Empty ratios varied between −35.6% and +50.7%. Keep the switches limited to their tested workloads and retain both control measurements.

### packingOrder

Control `camera16`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [matT](variants/matT.diff) | 15.30 | 15.52 | +1.45% | 8/8 | 0.703 | 0.686 | 0 | no |
| keycorridor | [matTile](variants/matTile.diff) | 15.30 | 15.53 | +1.90% | 7/8 | 0.703 | 0.690 | 0 | no |
| keycorridor | [matAligned](variants/matAligned.diff) | 15.30 | 15.46 | +1.03% | 6/8 | 0.703 | 0.695 | 0 | no |
| obstructedmaze | [matT](variants/matT.diff) | 13.00 | 13.27 | +2.06% | 8/8 | 0.793 | 0.776 | 0 | no |
| obstructedmaze | [matTile](variants/matTile.diff) | 13.00 | 13.24 | +2.08% | 7/8 | 0.793 | 0.782 | 0 | no |
| obstructedmaze | [matAligned](variants/matAligned.diff) | 13.00 | 13.08 | +0.43% | 8/8 | 0.793 | 0.780 | 0 | no |
| doorkey-8x8 | [matT](variants/matT.diff) | 25.82 | 26.09 | +0.67% | 8/8 | 0.480 | 0.472 | 0 | no |
| doorkey-8x8 | [matTile](variants/matTile.diff) | 25.82 | 26.19 | +1.45% | 7/8 | 0.480 | 0.474 | 0 | no |
| doorkey-8x8 | [matAligned](variants/matAligned.diff) | 25.82 | 26.08 | +1.07% | 8/8 | 0.480 | 0.480 | 0 | no |
| redbluedoors | [matT](variants/matT.diff) | 25.84 | 26.31 | +1.91% | 8/8 | 0.491 | 0.484 | 0 | no |
| redbluedoors | [matTile](variants/matTile.diff) | 25.84 | 26.19 | +1.53% | 7/8 | 0.491 | 0.485 | 0 | no |
| redbluedoors | [matAligned](variants/matAligned.diff) | 25.84 | 26.07 | +0.98% | 6/8 | 0.491 | 0.488 | 0 | no |

Reject each packed-weight layout. All twelve trials missed the minimum gain. The largest gain was 2.08% and packing adds output and checkpoint handling.

### encoder

Control `camera16`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [gameSpecs](variants/gameSpecs.diff) | 15.24 | 15.47 | +1.39% | 7/8 | 0.697 | 0.690 | 0 | no |
| keycorridor | [duplicate](variants/duplicate.diff) | 15.24 | 16.33 | +6.90% | 8/8 | 0.697 | 0.651 | 0 | pass |
| keycorridor | [byteRank](variants/byteRank.diff) | 15.24 | 15.26 | +0.12% | 6/8 | 0.697 | 0.698 | 0 | no |
| keycorridor | [tableTile](variants/tableTile.diff) | 15.24 | 15.96 | +4.47% | 8/8 | 0.697 | 0.662 | 0 | pass |
| obstructedmaze | [gameSpecs](variants/gameSpecs.diff) | 13.07 | 12.84 | +0.03% | 5/8 | 0.789 | 0.801 | 0 | no |
| obstructedmaze | [duplicate](variants/duplicate.diff) | 13.07 | 13.94 | +3.48% | 7/8 | 0.789 | 0.744 | 0 | pass |
| obstructedmaze | [byteRank](variants/byteRank.diff) | 13.07 | 13.52 | +0.31% | 5/8 | 0.789 | 0.770 | 0 | no |
| obstructedmaze | [tableTile](variants/tableTile.diff) | 13.07 | 13.57 | +3.16% | 7/8 | 0.789 | 0.746 | 0 | pass |
| doorkey-8x8 | [gameSpecs](variants/gameSpecs.diff) | 26.94 | 27.00 | +0.19% | 6/8 | 0.460 | 0.452 | 0 | no |
| doorkey-8x8 | [duplicate](variants/duplicate.diff) | 26.94 | 27.59 | +2.20% | 8/8 | 0.460 | 0.451 | 0 | no |
| doorkey-8x8 | [byteRank](variants/byteRank.diff) | 26.94 | 26.58 | -1.36% | 0/8 | 0.460 | 0.465 | 0 | no |
| doorkey-8x8 | [tableTile](variants/tableTile.diff) | 26.94 | 27.07 | +0.24% | 7/8 | 0.460 | 0.452 | 0 | no |
| redbluedoors | [gameSpecs](variants/gameSpecs.diff) | 26.90 | 27.50 | +2.49% | 8/8 | 0.472 | 0.462 | 0 | no |
| redbluedoors | [duplicate](variants/duplicate.diff) | 26.90 | 27.48 | +1.95% | 8/8 | 0.472 | 0.462 | 0 | no |
| redbluedoors | [byteRank](variants/byteRank.diff) | 26.90 | 26.60 | -1.31% | 0/8 | 0.472 | 0.483 | 0 | no |
| redbluedoors | [tableTile](variants/tableTile.diff) | 26.90 | 27.01 | +0.03% | 4/8 | 0.472 | 0.465 | 0 | no |

Reuse the geometry of an object across its feature slots and try the lookup for scalar tiles. Both changes passed on the two item-memory tasks. The narrower integer distances and compile-time geometry did not pass any screen.

### recurrentInput

Control `camera16`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [sparseInput](variants/sparseInput.diff) | 13.82 | 14.18 | +2.63% | 8/8 | 0.702 | 0.682 | 0 | no |
| memory | [sparseGrad](variants/sparseGrad.diff) | 13.82 | 13.74 | -0.70% | 0/8 | 0.702 | 0.705 | 0 | no |
| memory | [sparseBoth](variants/sparseBoth.diff) | 13.82 | 14.08 | +1.84% | 8/8 | 0.702 | 0.685 | 0 | no |

Skipping zero forward tiles came close at 2.63%. Early gradient clearing and combining both changes were slower than this and only one reached 1%. Retain all active and inactive Memory tiles.

### recurrentTiling

Control `camera16`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| memory | [wideInput](variants/wideInput.diff) | 13.80 | 13.73 | -0.55% | 2/8 | 0.699 | 0.699 | 0 | no |
| memory | [tallGRU](variants/tallGRU.diff) | 13.80 | 13.84 | +0.24% | 5/8 | 0.699 | 0.692 | 0 | no |
| memory | [oneGradient](variants/oneGradient.diff) | 13.80 | 13.40 | -2.94% | 0/8 | 0.699 | 0.715 | 0 | no |
| memory | [registerInput](variants/registerInput.diff) | 13.80 | 13.82 | +0.24% | 5/8 | 0.699 | 0.697 | 0 | no |
| memory | [stay](variants/stay.diff) | 13.80 | 13.73 | -0.42% | 0/8 | 0.699 | 0.702 | 0 | no |

None of the five controls passed. A single gradient grid removed two dispatches per update at the cost of 2.94% in training throughput. Holding extra fragments in registers gave no benefit. Retain the chronological kernels.

### tilesPair

Control `camera16`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [duplicate](variants/duplicate.diff) | 16.23 | 17.47 | +7.59% | 8/8 | 1.179 | 1.096 | 0 | pass |
| keycorridor | [branchTile](variants/branchTile.diff) | 16.23 | 16.97 | +4.55% | 8/8 | 1.179 | 1.124 | 0 | pass |
| keycorridor | [mergedTile](variants/mergedTile.diff) | 16.23 | 17.77 | +9.61% | 8/8 | 1.179 | 1.073 | 0 | pass |
| obstructedmaze | [duplicate](variants/duplicate.diff) | 14.31 | 14.86 | +3.51% | 8/8 | 1.314 | 1.264 | 0 | pass |
| obstructedmaze | [branchTile](variants/branchTile.diff) | 14.31 | 14.76 | +3.13% | 8/8 | 1.314 | 1.273 | 0 | pass |
| obstructedmaze | [mergedTile](variants/mergedTile.diff) | 14.31 | 15.03 | +4.88% | 8/8 | 1.314 | 1.250 | 0 | pass |

Combining per-object feature reuse and a scalar value table gave 9.61% on KeyCorridor and 4.88% on the maze. Both win rates and policy signatures were identical in each pair. Keep the plain FP32 table constants rather than computing from integer coefficients.

### tilesOther

Control `camera16`, 512 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| doorkey-8x8 | [duplicate](variants/duplicate.diff) | 27.09 | 27.79 | +2.63% | 8/8 | 0.463 | 0.449 | 0 | no |
| doorkey-8x8 | [mergedTile](variants/mergedTile.diff) | 27.09 | 27.76 | +2.41% | 8/8 | 0.463 | 0.438 | 0 | no |
| redbluedoors | [duplicate](variants/duplicate.diff) | 27.18 | 27.75 | +1.99% | 8/8 | 0.469 | 0.459 | 0 | no |
| redbluedoors | [mergedTile](variants/mergedTile.diff) | 27.18 | 27.87 | +2.41% | 8/8 | 0.469 | 0.443 | 0 | no |
| dynamicobstacles | [duplicate](variants/duplicate.diff) | 30.10 | 30.16 | +0.10% | 7/8 | 0.371 | 0.378 | 0 | no |
| dynamicobstacles | [mergedTile](variants/mergedTile.diff) | 30.10 | 30.17 | +0.26% | 7/8 | 0.371 | 0.368 | 0 | no |
| empty-8x8 | [duplicate](variants/duplicate.diff) | 170.50 | 170.33 | -0.31% | 1/8 | 0.105 | 0.105 | 0 | no |
| empty-8x8 | [mergedTile](variants/mergedTile.diff) | 170.50 | 170.52 | -0.23% | 2/8 | 0.105 | 0.105 | 0 | no |
| fourrooms | [duplicate](variants/duplicate.diff) | 39.68 | 39.50 | -0.41% | 1/8 | 0.283 | 0.282 | 0 | no |
| fourrooms | [mergedTile](variants/mergedTile.diff) | 39.68 | 39.49 | -0.51% | 1/8 | 0.283 | 0.281 | 0 | no |
| multiroom | [duplicate](variants/duplicate.diff) | 33.19 | 33.61 | +1.25% | 8/8 | 0.330 | 0.325 | 0 | no |
| multiroom | [mergedTile](variants/mergedTile.diff) | 33.19 | 33.59 | +1.08% | 8/8 | 0.330 | 0.323 | 0 | no |

No additional task cleared 3%. Median changes were between −0.51% and 2.63%. Retain the original scalar tile path outside the tested class.

### tilesFloat

Control `camera16`, 512 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor/objects | [duplicate](variants/duplicate.diff) | 12.95 | 13.29 | +2.77% | 8/8 | 0.784 | 0.765 | 0 | no |
| keycorridor/objects | [mergedTile](variants/mergedTile.diff) | 12.95 | 12.90 | -0.54% | 3/8 | 0.784 | 0.779 | 0 | no |
| doorkey-8x8/objects | [duplicate](variants/duplicate.diff) | 14.18 | 14.13 | -0.12% | 4/8 | 0.754 | 0.755 | 0 | no |
| doorkey-8x8/objects | [mergedTile](variants/mergedTile.diff) | 14.18 | 13.53 | -4.24% | 0/8 | 0.754 | 0.791 | 0 | no |

Reject the combined version in FP32 because DoorKey lost 4.24% and KeyCorridor lost 0.54%. Sharing the object vector alone changed DoorKey by −0.12% and KeyCorridor by +2.77%. Test the complete controls after gating the table.

### local1

Control `camera16`, 1 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [objectTiles](variants/objectTiles.diff) | 0.46 | 0.58 | +27.34% | 8/8 | 0.110 | 0.088 | 0 | pass |
| obstructedmaze | [objectTiles](variants/objectTiles.diff) | 0.53 | 0.63 | +19.59% | 8/8 | 0.096 | 0.084 | 0 | pass |
| doorkey-8x8 | [objectTiles](variants/objectTiles.diff) | 0.69 | 0.72 | +5.23% | 7/8 | 0.083 | 0.081 | 0 | pass |
| keycorridor/objects | [objectTiles](variants/objectTiles.diff) | 0.41 | 0.48 | +15.98% | 8/8 | 0.116 | 0.105 | 0 | pass |

Keep shared geometry. It improved all four single-policy settings by 5.23–27.34%.

### local16

Control `camera16`, 16 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [objectTiles](variants/objectTiles.diff) | 5.55 | 6.62 | +19.30% | 8/8 | 0.129 | 0.112 | 0 | pass |
| obstructedmaze | [objectTiles](variants/objectTiles.diff) | 5.85 | 6.65 | +13.55% | 8/8 | 0.123 | 0.116 | 0 | pass |
| doorkey-8x8/objects | [objectTiles](variants/objectTiles.diff) | 6.44 | 6.67 | +3.40% | 8/8 | 0.123 | 0.121 | 0 | pass |

The two item-memory tasks gained over 13% at 16. The matched FP32 setting passed with the old scalar computation.

### local128

Control `camera16`, 128 learners, 16,384 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [objectTiles](variants/objectTiles.diff) | 15.42 | 16.81 | +9.03% | 8/8 | 0.190 | 0.175 | 0 | pass |
| obstructedmaze | [objectTiles](variants/objectTiles.diff) | 13.45 | 13.92 | +3.62% | 7/8 | 0.212 | 0.203 | 0 | pass |
| keycorridor/objects | [objectTiles](variants/objectTiles.diff) | 11.87 | 12.30 | +3.77% | 8/8 | 0.235 | 0.230 | 0 | pass |

All three improved at the 128-policy switch. Keep the FP16 value table within item-memory models.

### local512

Control `camera16`, 512 learners, 32,768 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keycorridor | [objectTiles](variants/objectTiles.diff) | 16.19 | 17.74 | +9.50% | 8/8 | 1.183 | 1.076 | 0 | pass |
| obstructedmaze | [objectTiles](variants/objectTiles.diff) | 14.20 | 15.00 | +5.75% | 8/8 | 1.312 | 1.254 | 0 | pass |

Keep the gated combination. At 512 both item-memory workloads passed all eight pairs, at 9.50% (KeyCorridor) and 5.75% (Obstructed Maze).

### localFloat

Control `camera16`, 512 learners, 16,000 decisions per learner, 8 timed repeats.

| Task / path | Trial | Base M/s | Trial M/s | Gain | Faster | Exit base | Exit trial | Drift | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| empty-8x8/objects | [objectTiles](variants/objectTiles.diff) | 13.80 | 13.83 | +0.26% | 4/8 | 0.715 | 0.707 | 0 | no |
| doorkey-8x8/objects | [objectTiles](variants/objectTiles.diff) | 13.97 | 14.10 | +0.98% | 5/8 | 0.766 | 0.766 | 0 | no |
| fourrooms/objects | [objectTiles](variants/objectTiles.diff) | 13.83 | 13.80 | +0.21% | 4/8 | 0.713 | 0.710 | 0 | no |
| keycorridor/objects | [objectTiles](variants/objectTiles.diff) | 12.93 | 13.25 | +2.61% | 8/8 | 0.786 | 0.766 | 0 | no |
| dynamicobstacles/objects | [objectTiles](variants/objectTiles.diff) | 13.61 | 13.60 | -0.19% | 1/8 | 0.696 | 0.697 | 0 | no |
| simplecrossing/objects | [objectTiles](variants/objectTiles.diff) | 13.90 | 13.94 | -0.19% | 3/8 | 0.712 | 0.709 | 0 | no |

The FP32 controls using the original scalar computation confirm the DoorKey regression disappeared. Median paired rates stayed within 1% on five tasks. KeyCorridor increased by 2.61%.

## Component measurements

The two largest absolute changes in isolated GPU work per case appear below, in milliseconds for the profile pass. Each entry gives control then candidate. A zero can indicate work fused into another dispatch. Use the timed pairs above to assess end-to-end training gains. Profiles serialize the commands and can change overlap and scheduling.

| Trial | Task / path | Candidate | Largest difference | Second difference |
|---|---:|---:|---:|---:|
| empty | empty-8x8 | live | weight_backward 21.17 → 15.16 | project_poses 3.66 → 1.76 |
| empty | empty-8x8 | reduce | weight_backward 21.17 → 22.67 | advantages_and_first_loss 4.93 → 4.40 |
| empty | empty-8x8 | unroll | weight_backward 21.17 → 20.24 | activation_backward 4.72 → 5.05 |
| empty | empty-8x8 | packed | indexed_rollout 6.09 → 6.78 | weight_backward 21.17 → 21.62 |
| empty | empty-8x8 | bake | indexed_rollout 6.09 → 4.80 | activation_backward 4.72 → 5.07 |
| empty | empty-8x8 | law | weight_backward 21.17 → 22.13 | project_poses 3.66 → 4.16 |
| static | empty-5x5 | live | weight_backward 21.11 → 12.45 | indexed_rollout 5.76 → 4.53 |
| static | empty-16x16 | live | weight_backward 34.87 → 31.58 | rescore 17.03 → 14.62 |
| static | fourrooms | live | rescore 16.25 → 12.47 | weight_backward 30.99 → 27.44 |
| static | simplecrossing | live | weight_backward 36.76 → 30.19 | rescore 17.12 → 13.43 |
| static | multiroom | live | rollout 55.32 → 61.31 | rescore 16.46 → 14.06 |
| static | empty-8x8/float | live | weight_backward 19.17 → 18.22 | indexed_rollout 5.38 → 5.82 |
| static | empty-8x8/large | live | weight_backward 86.49 → 77.56 | project_poses 14.44 → 12.98 |
| static | empty-8x8/direct | live | weight_backward 25.04 → 21.27 | rescore 13.41 → 9.74 |
| obstacles | dynamicobstacles | moving | rollout 125.20 → 91.97 | weight_backward 36.00 → 35.37 |
| obstacles | dynamicobstacles | fill | rollout 125.20 → 121.84 | weight_backward 36.00 → 34.59 |
| obstacles | dynamicobstacles | dynamic | rollout 125.20 → 111.74 | weight_backward 36.00 → 34.22 |
| obstacles | dynamicobstacles | solo | rollout 125.20 → 100.04 | rescore 18.54 → 20.15 |
| replay | keycorridor | solo | rescore 65.34 → 80.41 | weight_backward 92.99 → 88.90 |
| replay | keycorridor | span1 | rollout 96.85 → 93.98 | rescore 65.34 → 62.97 |
| replay | keycorridor | span4 | rescore 65.34 → 51.34 | weight_backward 92.99 → 90.40 |
| replay | keycorridor | registers | rescore 65.34 → 52.99 | rollout 96.85 → 99.89 |
| replay | keycorridor | wide | rollout 96.85 → 91.83 | weight_backward 92.99 → 97.33 |
| replay | obstructedmaze | solo | rescore 96.24 → 120.53 | rollout 74.81 → 93.09 |
| replay | obstructedmaze | span1 | rescore 96.24 → 88.05 | rollout 74.81 → 72.49 |
| replay | obstructedmaze | span4 | rescore 96.24 → 76.18 | weight_backward 111.84 → 115.05 |
| replay | obstructedmaze | registers | rescore 96.24 → 80.03 | weight_backward 111.84 → 115.78 |
| replay | obstructedmaze | wide | weight_backward 111.84 → 146.90 | advantages_and_first_loss 6.11 → 6.50 |
| few | keycorridor | span1 | rollout 30.84 → 20.73 | rescore 10.52 → 2.27 |
| few | keycorridor | span4 | rollout 30.84 → 21.55 | rescore 10.52 → 2.47 |
| few | keycorridor | registers | rollout 30.84 → 19.76 | rescore 10.52 → 1.76 |
| few | keycorridor | solo | rollout 30.84 → 25.08 | weight_backward 6.65 → 5.07 |
| few | doorkey-8x8 | span1 | rollout 16.91 → 13.78 | rescore 3.41 → 1.41 |
| few | doorkey-8x8 | span4 | rollout 16.91 → 20.34 | rescore 3.41 → 1.50 |
| few | doorkey-8x8 | registers | rescore 3.41 → 1.11 | rollout 16.91 → 18.85 |
| few | doorkey-8x8 | solo | rollout 16.91 → 23.92 | rescore 3.41 → 6.81 |
| few | fourrooms | span1 | rollout 8.51 → 16.69 | weight_backward 2.19 → 3.62 |
| few | fourrooms | span4 | rollout 8.51 → 16.80 | weight_backward 2.19 → 3.65 |
| few | fourrooms | registers | rollout 8.51 → 16.70 | weight_backward 2.19 → 3.61 |
| few | fourrooms | solo | rollout 8.51 → 19.64 | rescore 1.51 → 4.86 |
| few | dynamicobstacles | span1 | rescore 1.48 → 0.55 | rollout 22.47 → 23.08 |
| few | dynamicobstacles | span4 | rollout 22.47 → 27.12 | rescore 1.48 → 0.79 |
| few | dynamicobstacles | registers | rollout 22.47 → 28.31 | rescore 1.48 → 0.69 |
| few | dynamicobstacles | solo | rollout 22.47 → 23.97 | rescore 1.48 → 2.54 |
| folds | empty-8x8 | fold | activation_backward 4.66 → 0.00 | weight_backward 17.68 → 16.50 |
| folds | empty-8x8 | fold2 | activation_backward 4.66 → 0.00 | weight_backward 17.68 → 20.78 |
| folds | empty-8x8 | foldT | activation_backward 4.66 → 0.00 | weight_backward 17.68 → 19.01 |
| folds | empty-8x8 | foldT2 | activation_backward 4.66 → 0.00 | weight_backward 17.68 → 22.29 |
| foldfew | empty-8x8 | fold | weight_backward 4.03 → 5.16 | activation_backward 0.22 → 0.00 |
| foldfew | empty-8x8 | fold2 | weight_backward 4.03 → 3.73 | activation_backward 0.22 → 0.00 |
| foldfew | empty-5x5 | fold | weight_backward 2.11 → 2.55 | activation_backward 0.11 → 0.00 |
| foldfew | empty-5x5 | fold2 | weight_backward 2.11 → 1.88 | activation_backward 0.11 → 0.00 |
| foldn1 | empty-8x8 | fold | weight_backward 4.13 → 5.27 | activation_backward 0.10 → 0.00 |
| foldn1 | empty-8x8 | fold2 | weight_backward 4.13 → 3.79 | activation_backward 0.10 → 0.00 |
| foldn32 | empty-8x8 | fold | weight_backward 2.14 → 2.66 | activation_backward 0.18 → 0.00 |
| foldn32 | empty-8x8 | fold2 | activation_backward 0.18 → 0.00 | weight_backward 2.14 → 2.06 |
| foldn64 | empty-8x8 | fold | weight_backward 2.55 → 3.20 | activation_backward 0.33 → 0.00 |
| foldn64 | empty-8x8 | fold2 | activation_backward 0.33 → 0.00 | weight_backward 2.55 → 2.65 |
| foldn128 | empty-8x8 | fold | activation_backward 0.83 → 0.00 | weight_backward 5.94 → 6.56 |
| foldn128 | empty-8x8 | fold2 | weight_backward 5.94 → 8.27 | activation_backward 0.83 → 0.00 |
| foldn256 | empty-8x8 | fold | activation_backward 1.75 → 0.00 | weight_backward 6.94 → 7.25 |
| foldn256 | empty-8x8 | fold2 | activation_backward 1.75 → 0.00 | weight_backward 6.94 → 7.85 |
| resident | empty-8x8 | one | weight_backward 17.75 → 16.13 | adamw 4.44 → 4.15 |
| resident | empty-8x8 | dead | adamw 4.44 → 3.77 | weight_backward 17.75 → 17.38 |
| resident | empty-8x8 | packed2 | weight_backward 17.75 → 19.86 | indexed_rollout 6.13 → 6.62 |
| resident | empty-8x8 | double | weight_backward 17.75 → 18.94 | adamw 4.44 → 3.94 |
| resident | empty-5x5 | one | weight_backward 11.95 → 11.59 | adamw 3.90 → 3.85 |
| resident | empty-5x5 | dead | weight_backward 11.95 → 10.49 | adamw 3.90 → 3.70 |
| resident | empty-5x5 | packed2 | weight_backward 11.95 → 11.68 | indexed_rollout 4.57 → 4.66 |
| resident | empty-5x5 | double | weight_backward 11.95 → 11.58 | indexed_rollout 4.57 → 4.63 |
| spans | empty-8x8/direct | span4 | rollout 36.28 → 31.58 | weight_backward 24.45 → 25.45 |
| spans | empty-16x16 | span4 | rescore 16.82 → 15.55 | weight_backward 34.43 → 33.34 |
| spans | doorkey-8x8 | span4 | rescore 24.39 → 23.08 | rollout 56.62 → 56.86 |
| spans | fourrooms | span4 | rescore 16.29 → 15.23 | adamw 7.90 → 7.70 |
| spans | simplecrossing | span4 | weight_backward 37.94 → 39.95 | rollout 38.25 → 39.38 |
| spans | lavagap | span4 | rescore 16.73 → 15.56 | ppo_loss 3.76 → 3.63 |
| spans | dynamicobstacles | span4 | rescore 16.75 → 15.64 | rollout 109.90 → 110.11 |
| spans | multiroom | span4 | rescore 16.25 → 15.15 | rollout 55.03 → 54.67 |
| spans | unlock | span4 | rescore 16.76 → 15.57 | weight_backward 33.44 → 33.33 |
| spans | fetch | span4 | rescore 16.33 → 15.27 | weight_backward 31.03 → 30.87 |
| spans | putnear | span4 | rescore 16.76 → 15.58 | adamw 15.41 → 15.63 |
| spans | redbluedoors | span4 | weight_backward 47.16 → 48.50 | rescore 25.47 → 24.52 |
| spans1 | doorkey-8x8 | span4 | rescore 1.99 → 0.17 | rollout 11.34 → 12.29 |
| spans1 | keycorridor | span4 | rescore 4.74 → 0.38 | adamw 0.44 → 0.40 |
| spans1 | fourrooms | span4 | rescore 1.37 → 0.13 | weight_backward 1.66 → 1.64 |
| spans1 | dynamicobstacles | span4 | rescore 1.41 → 0.25 | weight_backward 1.87 → 1.90 |
| spans128 | doorkey-8x8 | span4 | rescore 7.06 → 6.07 | rollout 14.76 → 14.71 |
| spans128 | keycorridor | span4 | rescore 14.92 → 13.18 | adamw 4.75 → 4.85 |
| spans128 | fourrooms | span4 | rescore 4.67 → 3.97 | weight_backward 8.64 → 8.41 |
| spans128 | dynamicobstacles | span4 | rescore 4.82 → 4.22 | rollout 27.19 → 27.26 |
| columns | empty-8x8 | gather | weight_backward 11.52 → 23.56 | indexed_rollout 5.79 → 5.22 |
| columns | empty-8x8 | view | weight_backward 11.52 → 20.74 | advantages_and_first_loss 4.68 → 4.35 |
| columns | empty-8x8 | once | weight_backward 11.52 → 8.84 | indexed_rollout 5.79 → 5.35 |
| columns | empty-8x8 | align | weight_backward 11.52 → 9.01 | adamw 4.12 → 4.73 |
| columns | empty-8x8 | six | weight_backward 11.52 → 7.52 | indexed_rollout 5.79 → 5.50 |
| columns | empty-5x5 | gather | weight_backward 11.05 → 23.05 | advantages_and_first_loss 4.80 → 4.62 |
| columns | empty-5x5 | view | weight_backward 11.05 → 19.85 | indexed_rollout 5.49 → 5.38 |
| columns | empty-5x5 | once | weight_backward 11.05 → 8.47 | adamw 4.75 → 4.32 |
| columns | empty-5x5 | align | weight_backward 11.05 → 8.49 | advantages_and_first_loss 4.80 → 5.11 |
| columns | empty-5x5 | six | weight_backward 11.05 → 7.23 | adamw 4.75 → 4.26 |
| locomotion | dynamicobstacles | motion | rollout 97.49 → 91.10 | rescore 18.37 → 17.61 |
| locomotion | dynamicobstacles | mobility | rollout 97.49 → 72.68 | rescore 18.37 → 20.66 |
| locomotion | dynamicobstacles | speed | rollout 97.49 → 66.80 | weight_backward 38.44 → 36.26 |
| locomotion | dynamicobstacles | rapid | rollout 97.49 → 90.77 | weight_backward 38.44 → 36.59 |
| locomotion | dynamicobstacles | swift | rollout 97.49 → 69.75 | rescore 18.37 → 16.40 |
| mobile1 | dynamicobstacles | moving | rollout 22.16 → 15.65 | rescore 1.37 → 1.40 |
| mobile1 | dynamicobstacles | motion | rollout 22.16 → 15.16 | rescore 1.37 → 1.47 |
| mobile1 | dynamicobstacles | mobility | rollout 22.16 → 17.79 | rescore 1.37 → 2.79 |
| mobile1 | dynamicobstacles | swift | rollout 22.16 → 19.42 | rescore 1.37 → 0.48 |
| mobile16 | dynamicobstacles | moving | rollout 22.50 → 15.76 | rescore 1.51 → 1.55 |
| mobile16 | dynamicobstacles | motion | rollout 22.50 → 14.99 | rescore 1.51 → 1.62 |
| mobile16 | dynamicobstacles | mobility | rollout 22.50 → 17.13 | rescore 1.51 → 2.73 |
| mobile16 | dynamicobstacles | swift | rollout 22.50 → 18.44 | rescore 1.51 → 0.75 |
| mobile32 | dynamicobstacles | moving | rollout 23.18 → 16.22 | weight_backward 3.19 → 3.42 |
| mobile32 | dynamicobstacles | motion | rollout 23.18 → 14.78 | weight_backward 3.19 → 3.00 |
| mobile32 | dynamicobstacles | mobility | rollout 23.18 → 16.03 | rescore 2.12 → 2.90 |
| mobile32 | dynamicobstacles | swift | rollout 23.18 → 16.12 | rescore 2.12 → 1.08 |
| mobile64 | dynamicobstacles | moving | rollout 25.17 → 19.73 | rescore 2.89 → 3.15 |
| mobile64 | dynamicobstacles | motion | rescore 2.89 → 3.92 | rollout 25.17 → 24.17 |
| mobile64 | dynamicobstacles | mobility | rollout 25.17 → 33.13 | rescore 2.89 → 6.35 |
| mobile64 | dynamicobstacles | swift | rollout 25.17 → 33.33 | weight_backward 5.06 → 7.39 |
| mobile128 | dynamicobstacles | moving | rollout 27.25 → 19.73 | weight_backward 9.11 → 10.39 |
| mobile128 | dynamicobstacles | motion | rollout 27.25 → 18.87 | weight_backward 9.11 → 9.60 |
| mobile128 | dynamicobstacles | mobility | rollout 27.25 → 20.15 | weight_backward 9.11 → 9.50 |
| mobile128 | dynamicobstacles | swift | rollout 27.25 → 21.68 | rescore 4.92 → 4.50 |
| mobile256 | dynamicobstacles | moving | rollout 53.36 → 39.09 | adamw 7.56 → 7.80 |
| mobile256 | dynamicobstacles | motion | rollout 53.36 → 36.40 | adamw 7.56 → 7.81 |
| mobile256 | dynamicobstacles | mobility | rollout 53.36 → 34.52 | rescore 9.27 → 9.80 |
| mobile256 | dynamicobstacles | swift | rollout 53.36 → 34.81 | rescore 9.27 → 8.18 |
| split32 | doorkey-8x8 | span4 | rescore 2.95 → 1.62 | weight_backward 4.08 → 4.01 |
| split32 | keycorridor | span4 | rescore 7.77 → 3.49 | weight_backward 7.20 → 7.05 |
| split32 | fourrooms | span4 | rescore 2.07 → 1.03 | advantages_and_first_loss 0.48 → 0.50 |
| split32 | dynamicobstacles | span4 | rescore 1.92 → 1.07 | weight_backward 2.78 → 2.83 |
| split64 | doorkey-8x8 | span4 | rescore 3.89 → 3.20 | weight_backward 6.72 → 6.85 |
| split64 | keycorridor | span4 | rescore 9.85 → 6.84 | rollout 18.08 → 18.18 |
| split64 | fourrooms | span4 | rescore 2.67 → 1.99 | weight_backward 4.74 → 4.72 |
| split64 | dynamicobstacles | span4 | rescore 2.77 → 2.14 | weight_backward 4.79 → 4.76 |
| gru8 | memory | warp | rescore 95.82 → 73.34 | rollout 120.91 → 125.93 |
| gru8 | memory | loaded | rescore 95.82 → 79.78 | rollout 120.91 → 133.18 |
| gru8 | memory | sync | rollout 120.91 → 125.23 | temporal_backward 58.72 → 57.68 |
| gru8 | memory | masks | rollout 120.91 → 124.77 | temporal_backward 58.72 → 57.80 |
| gru8 | memory | sensor | rollout 120.91 → 116.37 | weight_backward 90.15 → 88.85 |
| gru8 | memory | spaces | weight_backward 90.15 → 99.43 | rescore 95.82 → 87.47 |
| packing | empty-8x8 | plain | weight_backward 15.48 → 17.58 | adamw 4.15 → 3.80 |
| packing | empty-8x8 | six | weight_backward 15.48 → 9.99 | indexed_rollout 6.24 → 5.76 |
| packing | empty-8x8 | paired | weight_backward 15.48 → 13.93 | adamw 4.15 → 3.97 |
| packing | empty-8x8 | triad | weight_backward 15.48 → 16.62 | adamw 4.15 → 3.89 |
| packing | empty-5x5 | plain | adamw 3.70 → 3.63 | indexed_rollout 4.64 → 4.60 |
| packing | empty-5x5 | six | weight_backward 10.48 → 7.13 | advantages_and_first_loss 4.25 → 4.17 |
| packing | empty-5x5 | paired | weight_backward 10.48 → 9.29 | advantages_and_first_loss 4.25 → 4.34 |
| packing | empty-5x5 | triad | advantages_and_first_loss 4.25 → 4.05 | adamw 3.70 → 3.55 |
| pack1 | empty-8x8 | paired | weight_backward 2.36 → 2.48 | activation_backward 0.06 → 0.00 |
| pack1 | empty-8x8 | triad | weight_backward 2.36 → 0.91 | activation_backward 0.06 → 0.00 |
| pack2 | empty-8x8 | paired | weight_backward 4.17 → 4.67 | activation_backward 0.10 → 0.00 |
| pack2 | empty-8x8 | triad | weight_backward 4.17 → 1.73 | activation_backward 0.10 → 0.00 |
| pack4 | empty-8x8 | paired | weight_backward 2.16 → 2.43 | activation_backward 0.06 → 0.00 |
| pack4 | empty-8x8 | triad | weight_backward 2.16 → 0.94 | activation_backward 0.06 → 0.00 |
| pack8 | empty-8x8 | paired | weight_backward 2.33 → 2.46 | activation_backward 0.10 → 0.00 |
| pack8 | empty-8x8 | triad | weight_backward 2.33 → 0.93 | activation_backward 0.10 → 0.00 |
| pack16 | empty-8x8 | paired | weight_backward 2.18 → 2.41 | activation_backward 0.12 → 0.00 |
| pack16 | empty-8x8 | triad | weight_backward 2.18 → 0.97 | activation_backward 0.12 → 0.00 |
| pack32 | empty-8x8 | paired | activation_backward 0.19 → 0.00 | weight_backward 2.26 → 2.43 |
| pack32 | empty-8x8 | triad | weight_backward 2.26 → 1.18 | activation_backward 0.19 → 0.00 |
| pack64 | empty-8x8 | paired | activation_backward 0.34 → 0.00 | ppo_loss 0.57 → 0.32 |
| pack64 | empty-8x8 | triad | weight_backward 2.57 → 1.79 | activation_backward 0.34 → 0.00 |
| pack128 | empty-8x8 | paired | weight_backward 4.51 → 3.14 | activation_backward 0.70 → 0.00 |
| pack128 | empty-8x8 | triad | weight_backward 4.51 → 3.09 | activation_backward 0.70 → 0.00 |
| pack256 | empty-8x8 | paired | activation_backward 1.86 → 0.00 | weight_backward 6.97 → 5.13 |
| pack256 | empty-8x8 | triad | activation_backward 1.86 → 0.00 | weight_backward 6.97 → 5.62 |
| gru1 | memory | warp | rescore 13.27 → 4.55 | weight_backward 3.82 → 3.74 |
| gru16 | memory | warp | rescore 14.51 → 5.51 | temporal_backward 5.03 → 4.88 |
| gru64 | memory | warp | rescore 18.27 → 9.96 | rollout 22.53 → 22.46 |
| gru128 | memory | warp | rescore 25.54 → 21.82 | weight_backward 28.86 → 29.35 |
| gru256 | memory | warp | rescore 49.35 → 36.74 | weight_backward 46.44 → 43.65 |
| wider | memory/h32 | warp | rescore 210.23 → 175.19 | rollout 180.08 → 175.54 |
| wider | memory/float | warp | rescore 160.88 → 131.76 | weight_backward 181.59 → 174.88 |
| scalar1 | empty-8x8 | six | weight_backward 3.85 → 2.10 | indexed_rollout 1.53 → 1.64 |
| scalar1 | empty-8x8 | triad | weight_backward 3.85 → 1.03 | indexed_rollout 1.53 → 0.89 |
| scalar2 | empty-8x8 | six | weight_backward 4.08 → 2.03 | activation_backward 0.10 → 0.00 |
| scalar2 | empty-8x8 | triad | weight_backward 4.08 → 1.70 | activation_backward 0.10 → 0.00 |
| scalar4 | empty-8x8 | six | weight_backward 2.15 → 1.06 | activation_backward 0.06 → 0.00 |
| scalar4 | empty-8x8 | triad | weight_backward 2.15 → 0.89 | activation_backward 0.06 → 0.00 |
| scalar8 | empty-8x8 | six | weight_backward 2.17 → 1.05 | activation_backward 0.08 → 0.00 |
| scalar8 | empty-8x8 | triad | weight_backward 2.17 → 0.88 | activation_backward 0.08 → 0.00 |
| scalar16 | empty-8x8 | six | weight_backward 2.17 → 1.05 | activation_backward 0.12 → 0.00 |
| scalar16 | empty-8x8 | triad | weight_backward 2.17 → 0.89 | activation_backward 0.12 → 0.00 |
| scalar32 | empty-8x8 | six | weight_backward 2.29 → 1.08 | activation_backward 0.19 → 0.00 |
| scalar32 | empty-8x8 | triad | weight_backward 2.29 → 1.16 | activation_backward 0.19 → 0.00 |
| scalar64 | empty-8x8 | six | weight_backward 2.58 → 1.52 | activation_backward 0.33 → 0.00 |
| scalar64 | empty-8x8 | triad | weight_backward 2.58 → 1.79 | activation_backward 0.33 → 0.00 |
| scalar128 | empty-8x8 | six | weight_backward 4.54 → 2.35 | activation_backward 0.69 → 0.00 |
| scalar128 | empty-8x8 | triad | weight_backward 4.54 → 3.13 | activation_backward 0.69 → 0.00 |
| scalar256 | empty-8x8 | six | weight_backward 6.89 → 3.87 | activation_backward 1.73 → 0.00 |
| scalar256 | empty-8x8 | triad | activation_backward 1.73 → 0.00 | weight_backward 6.89 → 5.58 |
| scalar512 | empty-8x8 | six | weight_backward 12.67 → 7.17 | activation_backward 4.51 → 0.00 |
| scalar512 | empty-8x8 | triad | activation_backward 4.51 → 0.00 | weight_backward 12.67 → 10.61 |
| balance | empty-8x8 | adv | weight_backward 7.20 → 11.76 | indexed_rollout 5.24 → 6.69 |
| balance | empty-8x8 | truth | weight_backward 7.20 → 8.92 | indexed_rollout 5.24 → 5.91 |
| balance | empty-8x8 | carry | weight_backward 7.20 → 11.38 | indexed_rollout 5.24 → 6.86 |
| balance | empty-8x8 | pair | weight_backward 7.20 → 12.30 | indexed_rollout 5.24 → 6.92 |
| balance | empty-8x8 | vec | weight_backward 7.20 → 10.64 | indexed_rollout 5.24 → 6.61 |
| balance | empty-8x8 | geom | weight_backward 7.20 → 9.90 | project_poses 1.47 → 2.11 |
| balance | empty-8x8 | firsts | weight_backward 7.20 → 10.75 | indexed_rollout 5.24 → 6.16 |
| balance | empty-5x5 | adv | ppo_loss 3.11 → 2.89 | weight_backward 7.28 → 7.12 |
| balance | empty-5x5 | truth | weight_backward 7.28 → 7.17 | indexed_rollout 4.62 → 4.57 |
| balance | empty-5x5 | carry | weight_backward 7.28 → 7.11 | indexed_rollout 4.62 → 4.60 |
| balance | empty-5x5 | pair | weight_backward 7.28 → 7.44 | indexed_rollout 4.62 → 4.67 |
| balance | empty-5x5 | vec | weight_backward 7.28 → 7.11 | indexed_rollout 4.62 → 4.68 |
| balance | empty-5x5 | geom | weight_backward 7.28 → 11.34 | advantages_and_first_loss 4.10 → 5.09 |
| balance | empty-5x5 | firsts | weight_backward 7.28 → 7.12 | advantages_and_first_loss 4.10 → 4.00 |
| integrated | empty-8x8 | selected | weight_backward 19.99 → 11.92 | activation_backward 4.90 → 0.00 |
| integrated | memory | selected | rescore 96.94 → 73.03 | rollout 119.86 → 131.25 |
| integrated | dynamicobstacles | selected | rollout 110.18 → 63.25 | rescore 16.66 → 14.70 |
| integrated | keycorridor | selected | rescore 64.21 → 50.28 | rollout 88.40 → 97.46 |
| integrated | simplecrossing | selected | weight_backward 33.38 → 30.35 | rescore 16.70 → 13.81 |
| integrated | fourrooms | selected | rollout 41.50 → 47.00 | weight_backward 32.33 → 28.56 |
| integrated | empty-5x5 | selected | weight_backward 19.47 → 8.84 | activation_backward 4.67 → 0.00 |
| integrated | empty-16x16 | selected | weight_backward 33.78 → 30.50 | rescore 16.87 → 14.00 |
| integrated | multiroom | selected | rollout 55.22 → 62.24 | weight_backward 31.05 → 28.41 |
| integrated | doorkey-8x8 | selected | rollout 57.04 → 64.92 | rescore 24.49 → 25.15 |
| integrated | lavagap | selected | rollout 46.74 → 50.97 | weight_backward 33.74 → 35.51 |
| integrated | unlock | selected | rollout 42.10 → 41.65 | adamw 16.10 → 15.91 |
| integrated | fetch | selected | rollout 47.92 → 54.72 | weight_backward 32.25 → 34.41 |
| integrated | putnear | selected | weight_backward 34.00 → 33.51 | adamw 16.03 → 15.71 |
| integrated | redbluedoors | selected | weight_backward 43.95 → 45.19 | adamw 12.92 → 13.50 |
| integrated | obstructedmaze | selected | rescore 96.13 → 76.19 | rollout 72.67 → 87.77 |
| integrated1 | empty-8x8 | selected | weight_backward 4.15 → 1.72 | indexed_rollout 1.70 → 1.29 |
| integrated1 | memory | selected | rescore 14.61 → 4.64 | rollout 21.30 → 18.41 |
| integrated1 | dynamicobstacles | selected | rollout 22.17 → 16.44 | rescore 1.41 → 0.32 |
| integrated1 | keycorridor | selected | rescore 4.70 → 0.39 | weight_backward 2.16 → 2.18 |
| integrated1 | simplecrossing | selected | rescore 1.37 → 0.22 | rollout 7.20 → 6.98 |
| integrated1 | fourrooms | selected | rescore 1.34 → 0.14 | weight_backward 1.60 → 1.90 |
| integrated1 | empty-5x5 | selected | weight_backward 2.26 → 0.90 | indexed_rollout 0.95 → 0.68 |
| integrated1 | empty-16x16 | selected | rescore 2.02 → 0.37 | weight_backward 2.56 → 2.67 |
| integrated1 | multiroom | selected | rescore 1.37 → 0.14 | rollout 11.58 → 12.28 |
| integrated1 | doorkey-8x8 | selected | rescore 1.88 → 0.18 | rollout 10.23 → 10.17 |
| integrated1 | lavagap | selected | rescore 1.41 → 0.27 | weight_backward 1.88 → 1.98 |
| integrated1 | unlock | selected | rescore 1.41 → 0.24 | weight_backward 1.86 → 1.88 |
| integrated1 | fetch | selected | rescore 1.43 → 0.13 | weight_backward 1.78 → 1.86 |
| integrated1 | putnear | selected | rescore 1.42 → 0.24 | weight_backward 1.90 → 1.81 |
| integrated1 | redbluedoors | selected | rescore 1.77 → 0.16 | rollout 9.09 → 9.05 |
| integrated1 | obstructedmaze | selected | rescore 6.93 → 0.28 | advantages_and_first_loss 0.26 → 0.28 |
| integrated32 | empty-8x8 | selected | weight_backward 2.22 → 1.13 | indexed_rollout 0.96 → 0.69 |
| integrated32 | fourrooms | selected | rescore 2.69 → 1.19 | rollout 12.76 → 13.86 |
| integrated32 | doorkey-8x8 | selected | rescore 2.93 → 1.54 | rollout 10.41 → 10.33 |
| integrated32 | keycorridor | selected | rescore 7.76 → 3.64 | rollout 16.15 → 15.99 |
| integrated32 | dynamicobstacles | selected | rollout 22.80 → 14.67 | rescore 1.93 → 1.07 |
| integrated32 | memory | selected | rescore 16.07 → 7.35 | rollout 20.78 → 20.41 |
| integrated128 | empty-8x8 | selected | weight_backward 5.02 → 2.36 | activation_backward 0.74 → 0.00 |
| integrated128 | dynamicobstacles | selected | rollout 27.29 → 21.22 | weight_backward 9.93 → 11.15 |
| integrated128 | keycorridor | selected | rollout 22.71 → 22.63 | rescore 14.94 → 14.86 |
| integrated128 | memory | selected | rescore 25.10 → 19.37 | temporal_backward 16.61 → 16.67 |
| integrated256 | empty-8x8 | selected | weight_backward 8.52 → 3.87 | activation_backward 2.05 → 0.00 |
| integrated256 | dynamicobstacles | selected | rollout 53.37 → 34.72 | weight_backward 19.68 → 20.74 |
| integrated256 | keycorridor | selected | rescore 31.47 → 26.46 | weight_backward 46.95 → 47.54 |
| integrated256 | memory | selected | rescore 49.70 → 37.78 | rollout 64.55 → 66.09 |
| other | empty-8x8/large | selected | weight_backward 81.04 → 75.39 | activation_backward 50.54 → 52.37 |
| other | empty-8x8/large-direct | selected | rescore 52.86 → 44.00 | rollout 80.26 → 75.95 |
| other | empty-8x8/features | selected | rescore 13.71 → 9.95 | weight_backward 25.39 → 22.14 |
| other | empty-8x8/float | selected | indexed_rollout 5.22 → 6.42 | weight_backward 18.07 → 18.92 |
| other | memory/h32 | selected | rescore 210.53 → 175.83 | weight_backward 123.48 → 125.93 |
| other | memory/float | selected | rescore 160.13 → 134.32 | rollout 143.49 → 158.30 |
| scratch | doorkey-8x8 | plainTile | rollout 67.58 → 75.95 | rescore 26.87 → 24.36 |
| scratch | doorkey-8x8 | padTile | rollout 67.58 → 80.65 | rescore 26.87 → 25.27 |
| scratch | doorkey-8x8 | padEight | rollout 67.58 → 80.02 | rescore 26.87 → 24.25 |
| scratch | keycorridor | plainTile | rollout 90.64 → 117.24 | weight_backward 87.91 → 88.84 |
| scratch | keycorridor | padTile | rollout 90.64 → 115.50 | weight_backward 87.91 → 86.13 |
| scratch | keycorridor | padEight | rollout 90.64 → 123.83 | rescore 50.66 → 52.50 |
| scratch | fourrooms | plainTile | rollout 38.35 → 51.30 | weight_backward 27.36 → 28.80 |
| scratch | fourrooms | padTile | rollout 38.35 → 49.14 | rescore 12.28 → 12.62 |
| scratch | fourrooms | padEight | rollout 38.35 → 51.24 | rescore 12.28 → 13.58 |
| scratch | dynamicobstacles | plainTile | rollout 63.61 → 82.68 | adamw 16.10 → 15.46 |
| scratch | dynamicobstacles | padTile | rollout 63.61 → 94.75 | rescore 15.00 → 15.91 |
| scratch | dynamicobstacles | padEight | rollout 63.61 → 93.93 | weight_backward 34.32 → 33.82 |
| jacobian | doorkey-8x8 | head8 | weight_backward 43.48 → 56.69 | activation_backward 12.52 → 0.00 |
| jacobian | doorkey-8x8 | head16 | weight_backward 43.48 → 59.32 | rollout 57.13 → 71.49 |
| jacobian | doorkey-8x8 | head32 | activation_backward 12.52 → 0.00 | rollout 57.13 → 65.17 |
| jacobian | keycorridor | head8 | activation_backward 19.25 → 0.00 | weight_backward 87.27 → 105.14 |
| jacobian | keycorridor | head16 | activation_backward 19.25 → 0.00 | weight_backward 87.27 → 100.72 |
| jacobian | keycorridor | head32 | activation_backward 19.25 → 0.00 | weight_backward 87.27 → 98.68 |
| jacobian | fourrooms | head8 | activation_backward 12.90 → 0.00 | weight_backward 28.38 → 39.99 |
| jacobian | fourrooms | head16 | activation_backward 12.90 → 0.00 | weight_backward 28.38 → 36.90 |
| jacobian | fourrooms | head32 | activation_backward 12.90 → 0.00 | weight_backward 28.38 → 33.51 |
| jacobian | dynamicobstacles | head8 | activation_backward 12.27 → 0.00 | weight_backward 33.24 → 43.60 |
| jacobian | dynamicobstacles | head16 | activation_backward 12.27 → 0.00 | weight_backward 33.24 → 40.61 |
| jacobian | dynamicobstacles | head32 | activation_backward 12.27 → 0.00 | weight_backward 33.24 → 39.25 |
| ragged | keycorridor | w8 | weight_backward 87.63 → 110.20 | rollout 99.29 → 91.23 |
| ragged | keycorridor | w24 | weight_backward 87.63 → 75.27 | rollout 99.29 → 92.71 |
| ragged | keycorridor | w32 | weight_backward 87.63 → 72.06 | rollout 99.29 → 91.71 |
| ragged | keycorridor | w48 | weight_backward 87.63 → 285.37 | rollout 99.29 → 91.73 |
| ragged | keycorridor | w64 | weight_backward 87.63 → 373.01 | rollout 99.29 → 91.21 |
| ragged | keycorridor | transpose | weight_backward 87.63 → 163.67 | rollout 99.29 → 96.85 |
| ragged | obstructedmaze | w8 | weight_backward 110.78 → 142.66 | rollout 74.24 → 72.19 |
| ragged | obstructedmaze | w24 | weight_backward 110.78 → 97.36 | rollout 74.24 → 73.13 |
| ragged | obstructedmaze | w32 | weight_backward 110.78 → 92.89 | rollout 74.24 → 73.23 |
| ragged | obstructedmaze | w48 | weight_backward 110.78 → 371.26 | rollout 74.24 → 75.73 |
| ragged | obstructedmaze | w64 | weight_backward 110.78 → 493.94 | rollout 74.24 → 73.14 |
| ragged | obstructedmaze | transpose | weight_backward 110.78 → 232.43 | rollout 74.24 → 73.30 |
| head1 | doorkey-8x8 | head16 | rollout 10.17 → 13.92 | weight_backward 1.67 → 2.26 |
| head1 | doorkey-8x8 | head32 | rollout 10.17 → 16.35 | weight_backward 1.67 → 2.91 |
| head1 | keycorridor | head16 | weight_backward 2.14 → 2.32 | activation_backward 0.12 → 0.00 |
| head1 | keycorridor | head32 | weight_backward 2.14 → 2.52 | activation_backward 0.12 → 0.00 |
| head1 | fourrooms | head16 | weight_backward 2.06 → 1.99 | activation_backward 0.07 → 0.00 |
| head1 | fourrooms | head32 | activation_backward 0.07 → 0.00 | adamw 0.24 → 0.19 |
| head16 | doorkey-8x8 | head16 | activation_backward 0.24 → 0.00 | weight_backward 2.71 → 2.90 |
| head16 | doorkey-8x8 | head32 | weight_backward 2.71 → 3.17 | activation_backward 0.24 → 0.00 |
| head16 | keycorridor | head16 | activation_backward 0.35 → 0.00 | weight_backward 3.82 → 4.04 |
| head16 | keycorridor | head32 | weight_backward 3.82 → 4.28 | activation_backward 0.35 → 0.00 |
| head16 | fourrooms | head16 | activation_backward 0.24 → 0.00 | weight_backward 2.11 → 2.32 |
| head16 | fourrooms | head32 | weight_backward 2.11 → 2.48 | activation_backward 0.24 → 0.00 |
| head32 | doorkey-8x8 | head16 | rescore 2.26 → 1.55 | activation_backward 0.59 → 0.00 |
| head32 | doorkey-8x8 | head32 | rescore 2.26 → 1.55 | activation_backward 0.59 → 0.00 |
| head32 | keycorridor | head16 | activation_backward 0.61 → 0.00 | weight_backward 6.82 → 7.42 |
| head32 | keycorridor | head32 | weight_backward 6.82 → 7.59 | activation_backward 0.61 → 0.00 |
| head32 | fourrooms | head16 | activation_backward 0.41 → 0.00 | weight_backward 2.89 → 3.08 |
| head32 | fourrooms | head32 | activation_backward 0.41 → 0.00 | weight_backward 2.89 → 3.21 |
| head64 | doorkey-8x8 | head16 | activation_backward 0.90 → 0.00 | weight_backward 6.40 → 7.20 |
| head64 | doorkey-8x8 | head32 | activation_backward 0.90 → 0.00 | weight_backward 6.40 → 7.08 |
| head64 | keycorridor | head16 | activation_backward 1.29 → 0.00 | weight_backward 11.76 → 12.72 |
| head64 | keycorridor | head32 | activation_backward 1.29 → 0.00 | weight_backward 11.76 → 12.71 |
| head64 | fourrooms | head16 | activation_backward 0.89 → 0.00 | weight_backward 3.95 → 4.62 |
| head64 | fourrooms | head32 | activation_backward 0.89 → 0.00 | weight_backward 3.95 → 4.57 |
| head128 | doorkey-8x8 | head16 | activation_backward 2.85 → 0.00 | weight_backward 11.50 → 13.04 |
| head128 | doorkey-8x8 | head32 | activation_backward 2.85 → 0.00 | weight_backward 11.50 → 12.41 |
| head128 | keycorridor | head16 | activation_backward 4.13 → 0.00 | weight_backward 22.42 → 24.83 |
| head128 | keycorridor | head32 | activation_backward 4.13 → 0.00 | weight_backward 22.42 → 24.28 |
| head128 | fourrooms | head16 | activation_backward 2.76 → 0.00 | weight_backward 7.62 → 9.24 |
| head128 | fourrooms | head32 | activation_backward 2.76 → 0.00 | weight_backward 7.62 → 8.71 |
| head256 | doorkey-8x8 | head16 | activation_backward 6.05 → 0.00 | weight_backward 22.67 → 26.01 |
| head256 | doorkey-8x8 | head32 | activation_backward 6.05 → 0.00 | weight_backward 22.67 → 25.16 |
| head256 | keycorridor | head16 | activation_backward 9.13 → 0.00 | weight_backward 43.74 → 49.44 |
| head256 | keycorridor | head32 | activation_backward 9.13 → 0.00 | weight_backward 43.74 → 47.69 |
| head256 | fourrooms | head16 | activation_backward 6.07 → 0.00 | weight_backward 13.77 → 17.39 |
| head256 | fourrooms | head32 | activation_backward 6.07 → 0.00 | weight_backward 13.77 → 16.52 |
| joint1 | keycorridor | together | rollout 29.70 → 18.61 | weight_backward 4.14 → 3.31 |
| joint1 | obstructedmaze | together | weight_backward 2.71 → 3.52 | rollout 12.37 → 12.85 |
| joint16 | keycorridor | together | weight_backward 4.77 → 4.18 | rescore 2.41 → 1.83 |
| joint16 | obstructedmaze | together | weight_backward 5.13 → 5.45 | rollout 12.67 → 12.65 |
| joint32 | keycorridor | together | weight_backward 8.22 → 6.07 | rescore 4.42 → 3.45 |
| joint32 | obstructedmaze | together | weight_backward 8.63 → 7.93 | rescore 4.88 → 4.84 |
| joint64 | keycorridor | together | weight_backward 12.65 → 10.47 | rescore 7.51 → 7.01 |
| joint64 | obstructedmaze | together | weight_backward 14.96 → 13.58 | adamw 1.37 → 1.30 |
| joint128 | keycorridor | together | activation_backward 4.31 → 0.00 | weight_backward 22.85 → 21.23 |
| joint128 | obstructedmaze | together | activation_backward 6.04 → 0.00 | weight_backward 28.85 → 27.09 |
| joint256 | keycorridor | together | activation_backward 9.10 → 0.00 | weight_backward 43.97 → 40.58 |
| joint256 | obstructedmaze | together | activation_backward 12.43 → 0.00 | weight_backward 55.90 → 53.18 |
| joint | doorkey-8x8 | together | activation_backward 12.53 → 0.00 | weight_backward 43.67 → 49.68 |
| joint | fourrooms | together | activation_backward 12.67 → 0.00 | weight_backward 27.29 → 33.34 |
| joint | keycorridor | together | activation_backward 18.89 → 0.00 | weight_backward 86.16 → 80.20 |
| joint | simplecrossing | together | activation_backward 12.38 → 0.00 | weight_backward 29.46 → 35.01 |
| joint | lavagap | together | activation_backward 12.43 → 0.00 | weight_backward 33.56 → 38.97 |
| joint | dynamicobstacles | together | activation_backward 12.21 → 0.00 | weight_backward 33.40 → 39.06 |
| joint | multiroom | together | activation_backward 12.62 → 0.00 | weight_backward 27.33 → 33.46 |
| joint | unlock | together | activation_backward 12.30 → 0.00 | weight_backward 33.47 → 39.00 |
| joint | fetch | together | activation_backward 12.69 → 0.00 | weight_backward 31.05 → 37.63 |
| joint | putnear | together | activation_backward 12.47 → 0.00 | weight_backward 33.64 → 40.31 |
| joint | redbluedoors | together | activation_backward 12.62 → 0.00 | weight_backward 43.73 → 49.83 |
| joint | obstructedmaze | together | activation_backward 25.63 → 0.00 | weight_backward 110.33 → 105.63 |
| floatHead | doorkey-8x8/float | together | activation_backward 27.60 → 0.00 | weight_backward 124.08 → 133.96 |
| floatHead | keycorridor/float | together | activation_backward 39.52 → 0.00 | weight_backward 185.88 → 224.30 |
| floatHead | fourrooms/float | together | activation_backward 25.71 → 0.00 | weight_backward 66.50 → 85.31 |
| floatHead | dynamicobstacles/float | together | activation_backward 26.44 → 0.00 | rollout 85.31 → 73.98 |
| matching | empty-8x8/objects | fuse32 | activation_backward 25.90 → 0.00 | weight_backward 123.12 → 130.04 |
| matching | doorkey-8x8/objects | fuse32 | activation_backward 26.35 → 0.00 | weight_backward 120.61 → 133.78 |
| matching | fourrooms/objects | fuse32 | activation_backward 25.81 → 0.00 | weight_backward 118.92 → 132.01 |
| matching | keycorridor/objects | fuse32 | activation_backward 25.86 → 0.00 | weight_backward 116.29 → 131.88 |
| matching | dynamicobstacles/objects | fuse32 | activation_backward 25.67 → 0.00 | weight_backward 116.26 → 130.19 |
| matching | simplecrossing/objects | fuse32 | activation_backward 25.90 → 0.00 | weight_backward 119.99 → 129.59 |
| tap128 | keycorridor/objects | fuse32 | activation_backward 5.88 → 0.00 | weight_backward 27.43 → 29.80 |
| tap128 | fourrooms/objects | fuse32 | activation_backward 5.81 → 0.00 | weight_backward 27.67 → 29.96 |
| tap128 | keycorridor | fuse32 | activation_backward 4.21 → 0.00 | weight_backward 22.62 → 20.92 |
| fewTaps | keycorridor | fuse32 | rollout 15.01 → 15.56 | weight_backward 2.38 → 2.51 |
| fewTaps | obstructedmaze | fuse32 | weight_backward 2.71 → 3.09 | rollout 12.35 → 12.63 |
| hidden | keycorridor | fuse32 | activation_backward 18.97 → 0.00 | weight_backward 86.02 → 80.23 |
| hidden | obstructedmaze | fuse32 | activation_backward 25.20 → 0.00 | weight_backward 109.99 → 107.44 |
| hidden | fourrooms | fuse32 | activation_backward 13.56 → 0.00 | weight_backward 28.31 → 34.52 |
| hidden | doorkey-8x8 | fuse32 | activation_backward 13.57 → 0.00 | weight_backward 46.07 → 52.22 |
| stripes | doorkey-8x8 | strip8 | rescore 25.26 → 28.53 | rollout 67.23 → 69.67 |
| stripes | doorkey-8x8 | strip16 | rollout 67.23 → 70.91 | rescore 25.26 → 27.02 |
| stripes | keycorridor | strip8 | rollout 92.02 → 109.05 | rescore 50.80 → 54.16 |
| stripes | keycorridor | strip16 | rollout 92.02 → 107.09 | rescore 50.80 → 54.67 |
| stripes | memory | strip8 | rollout 127.40 → 135.18 | weight_backward 87.60 → 84.73 |
| stripes | memory | strip16 | rollout 127.40 → 138.15 | rescore 72.82 → 69.11 |
| stripes | fourrooms | strip8 | rollout 39.12 → 47.62 | rescore 12.70 → 15.30 |
| stripes | fourrooms | strip16 | rollout 39.12 → 47.96 | rescore 12.70 → 15.28 |
| stripes | dynamicobstacles | strip8 | rollout 64.61 → 71.52 | rescore 15.04 → 16.07 |
| stripes | dynamicobstacles | strip16 | rollout 64.61 → 69.25 | rescore 15.04 → 15.66 |
| stripes | simplecrossing | strip8 | rollout 34.86 → 44.10 | rescore 13.00 → 15.46 |
| stripes | simplecrossing | strip16 | rollout 34.86 → 41.11 | rescore 13.00 → 14.72 |
| stripesFloat | empty-8x8/objects | strip8 | rollout 120.98 → 111.35 | weight_backward 138.29 → 131.05 |
| stripesFloat | empty-8x8/objects | strip16 | rollout 120.98 → 107.26 | weight_backward 138.29 → 125.99 |
| stripesFloat | doorkey-8x8/objects | strip8 | weight_backward 136.11 → 124.55 | rollout 119.37 → 109.09 |
| stripesFloat | doorkey-8x8/objects | strip16 | weight_backward 136.11 → 121.94 | rollout 119.37 → 107.64 |
| stripesFloat | fourrooms/objects | strip8 | weight_backward 139.24 → 123.51 | rollout 131.17 → 117.64 |
| stripesFloat | fourrooms/objects | strip16 | rollout 131.17 → 114.13 | weight_backward 139.24 → 124.94 |
| stripesFloat | keycorridor/objects | strip8 | weight_backward 136.52 → 124.09 | rollout 149.27 → 139.35 |
| stripesFloat | keycorridor/objects | strip16 | weight_backward 136.52 → 121.83 | rollout 149.27 → 136.88 |
| stripesFloat | dynamicobstacles/objects | strip8 | weight_backward 139.00 → 125.09 | rollout 117.46 → 130.83 |
| stripesFloat | dynamicobstacles/objects | strip16 | weight_backward 139.00 → 122.51 | rollout 117.46 → 124.37 |
| stripesFloat | simplecrossing/objects | strip8 | weight_backward 135.23 → 125.12 | rollout 112.75 → 105.94 |
| stripesFloat | simplecrossing/objects | strip16 | weight_backward 135.23 → 122.04 | rollout 112.75 → 105.24 |
| sight | memory | camera | rollout 142.70 → 66.13 | weight_backward 89.20 → 87.73 |
| sight | memory | portrait | weight_backward 89.20 → 86.96 | rollout 142.70 → 141.44 |
| sight | memory | vision | rollout 142.70 → 62.98 | weight_backward 89.20 → 87.13 |
| stripe1 | doorkey-8x8/objects | strip16 | rollout 11.86 → 18.70 | weight_backward 3.28 → 4.76 |
| stripe1 | keycorridor/objects | strip16 | rollout 15.55 → 15.88 | weight_backward 3.18 → 2.98 |
| stripe16 | doorkey-8x8/objects | strip16 | rollout 11.32 → 11.62 | rescore 1.70 → 1.44 |
| stripe16 | keycorridor/objects | strip16 | rollout 16.33 → 16.66 | weight_backward 4.90 → 5.05 |
| stripe32 | doorkey-8x8/objects | strip16 | weight_backward 9.12 → 8.94 | rescore 3.21 → 3.30 |
| stripe32 | keycorridor/objects | strip16 | rescore 3.20 → 2.88 | rollout 16.78 → 17.08 |
| stripe64 | doorkey-8x8/objects | strip16 | rescore 7.09 → 6.22 | weight_backward 14.66 → 14.20 |
| stripe64 | keycorridor/objects | strip16 | rollout 19.35 → 20.08 | weight_backward 14.33 → 14.98 |
| stripe128 | doorkey-8x8/objects | strip16 | rollout 26.08 → 24.53 | weight_backward 31.55 → 30.85 |
| stripe128 | keycorridor/objects | strip16 | weight_backward 31.03 → 29.30 | rollout 35.04 → 34.22 |
| stripe256 | doorkey-8x8/objects | strip16 | weight_backward 63.97 → 60.73 | rescore 27.96 → 26.57 |
| stripe256 | keycorridor/objects | strip16 | weight_backward 64.44 → 62.33 | adamw 10.48 → 11.02 |
| cam1 | memory | camera | rollout 37.48 → 14.09 | temporal_backward 8.80 → 7.50 |
| cam1 | memory/float | camera | rollout 19.76 → 11.63 | rescore 4.97 → 6.59 |
| cam1 | memory/h32 | camera | rollout 26.71 → 16.92 | rescore 17.22 → 18.72 |
| cam16 | memory | camera | rollout 19.21 → 8.56 | weight_backward 6.33 → 6.16 |
| cam16 | memory/float | camera | rollout 20.71 → 9.18 | weight_backward 8.14 → 8.00 |
| cam16 | memory/h32 | camera | rollout 24.13 → 14.17 | pose_features 0.00 → 0.05 |
| cam32 | memory | camera | rollout 20.39 → 8.80 | weight_backward 8.20 → 7.87 |
| cam32 | memory/float | camera | rollout 22.37 → 9.52 | pose_features 0.00 → 0.05 |
| cam32 | memory/h32 | camera | rollout 26.21 → 14.71 | temporal_backward 15.40 → 15.53 |
| cam128 | memory | camera | rollout 32.11 → 18.86 | rescore 19.01 → 18.77 |
| cam128 | memory/float | camera | rollout 47.98 → 21.94 | weight_backward 42.55 → 43.88 |
| cam128 | memory/h32 | camera | rollout 49.60 → 31.08 | temporal_backward 42.35 → 41.60 |
| cam512 | memory | camera | rollout 130.22 → 58.03 | weight_backward 87.87 → 88.60 |
| cam512 | memory/float | camera | rollout 154.35 → 73.99 | rescore 133.19 → 135.45 |
| cam512 | memory/h32 | camera | rollout 175.36 → 101.03 | rescore 183.79 → 180.67 |
| layoutFP32 | empty-8x8/objects | camera16 | weight_backward 140.58 → 121.42 | rollout 118.96 → 108.91 |
| layoutFP32 | doorkey-8x8/objects | camera16 | rollout 123.92 → 111.15 | weight_backward 134.74 → 123.29 |
| layoutFP32 | fourrooms/objects | camera16 | rollout 129.00 → 113.83 | weight_backward 135.75 → 121.00 |
| layoutFP32 | keycorridor/objects | camera16 | weight_backward 137.03 → 121.44 | rollout 148.74 → 138.93 |
| layoutFP32 | dynamicobstacles/objects | camera16 | weight_backward 135.47 → 121.92 | rescore 56.03 → 50.56 |
| layoutFP32 | simplecrossing/objects | camera16 | weight_backward 138.52 → 122.40 | rollout 112.83 → 105.26 |
| layout128 | keycorridor/objects | camera16 | rollout 35.20 → 33.30 | weight_backward 30.65 → 30.17 |
| layout128 | memory | camera16 | rollout 36.18 → 22.43 | weight_backward 22.71 → 24.06 |
| layoutMemory | memory | camera16 | rollout 126.19 → 59.22 | weight_backward 86.38 → 87.27 |
| layoutMemory | memory/float | camera16 | rollout 157.41 → 79.15 | temporal_backward 90.72 → 92.98 |
| layoutMemory | memory/h32 | camera16 | rollout 174.99 → 114.80 | temporal_backward 160.88 → 152.67 |
| layout1 | memory | camera16 | rollout 18.71 → 8.11 | weight_backward 3.98 → 4.17 |
| layout1 | memory/float | camera16 | rollout 19.78 → 8.62 | weight_backward 4.11 → 4.22 |
| layout1 | memory/h32 | camera16 | rollout 23.97 → 13.82 | weight_backward 5.70 → 6.38 |
| layout1 | keycorridor/objects | camera16 | rollout 15.69 → 25.00 | weight_backward 3.00 → 4.50 |
| layout1 | empty-8x8 | camera16 | weight_backward 0.95 → 1.39 | indexed_rollout 0.67 → 1.04 |
| layoutSanity | keycorridor | camera16 | weight_backward 87.79 → 85.31 | rollout 107.01 → 107.89 |
| layoutSanity | doorkey-8x8 | camera16 | rollout 60.73 → 64.85 | weight_backward 52.06 → 52.70 |
| layoutSanity | dynamicobstacles | camera16 | rollout 64.25 → 71.67 | weight_backward 39.94 → 40.85 |
| layoutSanity | empty-8x8 | camera16 | weight_backward 7.14 → 9.34 | project_poses 1.45 → 1.84 |
| idleCamera | empty-8x8 | camera16 | project_poses 0.14 → 0.12 | advantages_and_first_loss 0.43 → 0.44 |
| idleCamera | keycorridor/objects | camera16 | rollout 15.57 → 15.70 | advantages_and_loss 0.66 → 0.55 |
| packingOrder | keycorridor | matT | rollout 108.46 → 99.65 | rescore 53.31 → 48.29 |
| packingOrder | keycorridor | matTile | rollout 108.46 → 103.01 | rescore 53.31 → 49.84 |
| packingOrder | keycorridor | matAligned | rescore 53.31 → 50.71 | rollout 108.46 → 106.35 |
| packingOrder | obstructedmaze | matT | rollout 94.24 → 88.13 | weight_backward 122.35 → 125.76 |
| packingOrder | obstructedmaze | matTile | weight_backward 122.35 → 113.46 | rescore 76.00 → 74.26 |
| packingOrder | obstructedmaze | matAligned | weight_backward 122.35 → 116.07 | rollout 94.24 → 93.53 |
| packingOrder | doorkey-8x8 | matT | rollout 58.20 → 65.07 | weight_backward 51.35 → 53.87 |
| packingOrder | doorkey-8x8 | matTile | rollout 58.20 → 62.35 | weight_backward 51.35 → 53.31 |
| packingOrder | doorkey-8x8 | matAligned | rollout 58.20 → 64.39 | rescore 24.68 → 26.80 |
| packingOrder | redbluedoors | matT | rollout 57.90 → 54.20 | weight_backward 52.81 → 51.84 |
| packingOrder | redbluedoors | matTile | rollout 57.90 → 55.93 | weight_backward 52.81 → 51.83 |
| packingOrder | redbluedoors | matAligned | rollout 57.90 → 56.13 | weight_backward 52.81 → 51.63 |
| encoder | keycorridor | gameSpecs | rollout 96.28 → 101.77 | weight_backward 83.82 → 86.97 |
| encoder | keycorridor | duplicate | rollout 96.28 → 84.16 | weight_backward 83.82 → 86.89 |
| encoder | keycorridor | byteRank | rollout 96.28 → 103.26 | weight_backward 83.82 → 85.41 |
| encoder | keycorridor | tableTile | rollout 96.28 → 92.12 | weight_backward 83.82 → 86.65 |
| encoder | obstructedmaze | gameSpecs | rollout 83.05 → 93.54 | weight_backward 119.86 → 112.22 |
| encoder | obstructedmaze | duplicate | rescore 77.70 → 81.49 | weight_backward 119.86 → 117.22 |
| encoder | obstructedmaze | byteRank | rollout 83.05 → 95.59 | rescore 77.70 → 77.01 |
| encoder | obstructedmaze | tableTile | rollout 83.05 → 87.62 | weight_backward 119.86 → 117.54 |
| encoder | doorkey-8x8 | gameSpecs | rollout 55.74 → 60.75 | weight_backward 50.59 → 49.50 |
| encoder | doorkey-8x8 | duplicate | weight_backward 50.59 → 49.83 | rescore 24.36 → 24.77 |
| encoder | doorkey-8x8 | byteRank | rollout 55.74 → 64.42 | rescore 24.36 → 26.72 |
| encoder | doorkey-8x8 | tableTile | rollout 55.74 → 59.93 | rescore 24.36 → 25.46 |
| encoder | redbluedoors | gameSpecs | rollout 55.21 → 57.31 | weight_backward 50.28 → 50.93 |
| encoder | redbluedoors | duplicate | rollout 55.21 → 51.65 | weight_backward 50.28 → 51.13 |
| encoder | redbluedoors | byteRank | rollout 55.21 → 55.74 | adamw 13.30 → 13.04 |
| encoder | redbluedoors | tableTile | weight_backward 50.28 → 49.82 | rollout 55.21 → 54.76 |
| recurrentInput | memory | sparseInput | rescore 72.04 → 66.18 | weight_backward 87.30 → 83.56 |
| recurrentInput | memory | sparseGrad | rollout 62.89 → 60.00 | weight_backward 87.30 → 85.57 |
| recurrentInput | memory | sparseBoth | rollout 62.89 → 55.28 | rescore 72.04 → 66.51 |
| recurrentTiling | memory | wideInput | rollout 56.48 → 63.13 | weight_backward 83.35 → 85.66 |
| recurrentTiling | memory | tallGRU | rollout 56.48 → 57.84 | rescore 70.09 → 69.82 |
| recurrentTiling | memory | oneGradient | weight_backward 83.35 → 91.64 | rollout 56.48 → 62.90 |
| recurrentTiling | memory | registerInput | rollout 56.48 → 58.79 | temporal_backward 54.92 → 55.59 |
| recurrentTiling | memory | stay | rollout 56.48 → 60.67 | temporal_backward 54.92 → 57.40 |
| tilesPair | keycorridor | duplicate | rollout 87.99 → 71.67 | adamw 20.96 → 21.25 |
| tilesPair | keycorridor | branchTile | rollout 87.99 → 80.70 | weight_backward 79.66 → 80.18 |
| tilesPair | keycorridor | mergedTile | rollout 87.99 → 73.51 | rescore 50.04 → 49.94 |
| tilesPair | obstructedmaze | duplicate | rollout 71.43 → 63.11 | weight_backward 105.59 → 104.97 |
| tilesPair | obstructedmaze | branchTile | rollout 71.43 → 70.31 | rescore 74.51 → 75.35 |
| tilesPair | obstructedmaze | mergedTile | rollout 71.43 → 70.27 | weight_backward 105.59 → 104.51 |
| tilesOther | doorkey-8x8 | duplicate | rollout 55.89 → 52.60 | weight_backward 50.68 → 49.31 |
| tilesOther | doorkey-8x8 | mergedTile | rollout 55.89 → 54.56 | weight_backward 50.68 → 49.76 |
| tilesOther | redbluedoors | duplicate | rollout 54.64 → 51.36 | adamw 12.87 → 12.68 |
| tilesOther | redbluedoors | mergedTile | rollout 54.64 → 51.44 | weight_backward 49.42 → 49.21 |
| tilesOther | dynamicobstacles | duplicate | rollout 62.67 → 64.51 | adamw 15.53 → 15.18 |
| tilesOther | dynamicobstacles | mergedTile | rollout 62.67 → 62.32 | adamw 15.53 → 15.43 |
| tilesOther | empty-8x8 | duplicate | weight_backward 7.13 → 8.97 | project_poses 1.43 → 1.78 |
| tilesOther | empty-8x8 | mergedTile | weight_backward 7.13 → 7.21 | ppo_loss 3.43 → 3.36 |
| tilesOther | fourrooms | duplicate | rollout 42.31 → 39.10 | advantages_and_first_loss 5.50 → 5.21 |
| tilesOther | fourrooms | mergedTile | rollout 42.31 → 44.43 | rescore 12.17 → 13.18 |
| tilesOther | multiroom | duplicate | rollout 59.91 → 58.31 | weight_backward 34.12 → 34.36 |
| tilesOther | multiroom | mergedTile | rollout 59.91 → 52.78 | rescore 13.89 → 12.60 |
| tilesFloat | keycorridor/objects | duplicate | rollout 119.08 → 123.04 | weight_backward 111.62 → 113.09 |
| tilesFloat | keycorridor/objects | mergedTile | rollout 119.08 → 120.86 | weight_backward 111.62 → 112.90 |
| tilesFloat | doorkey-8x8/objects | duplicate | rollout 98.94 → 96.58 | weight_backward 113.66 → 113.01 |
| tilesFloat | doorkey-8x8/objects | mergedTile | rollout 98.94 → 110.73 | weight_backward 113.66 → 112.28 |
| local1 | keycorridor | objectTiles | rollout 22.18 → 15.09 | weight_backward 3.10 → 3.16 |
| local1 | obstructedmaze | objectTiles | rollout 12.51 → 13.06 | weight_backward 3.14 → 3.67 |
| local1 | doorkey-8x8 | objectTiles | rollout 15.08 → 10.10 | weight_backward 2.52 → 1.92 |
| local1 | keycorridor/objects | objectTiles | rollout 15.55 → 18.84 | weight_backward 2.99 → 4.44 |
| local16 | keycorridor | objectTiles | rollout 15.67 → 11.78 | weight_backward 4.67 → 3.91 |
| local16 | obstructedmaze | objectTiles | rollout 12.59 → 10.00 | weight_backward 5.11 → 5.13 |
| local16 | doorkey-8x8/objects | objectTiles | rollout 11.34 → 10.60 | weight_backward 4.88 → 5.36 |
| local128 | keycorridor | objectTiles | rollout 22.69 → 17.58 | rescore 14.91 → 15.36 |
| local128 | obstructedmaze | objectTiles | rollout 18.12 → 14.47 | ppo_loss 3.81 → 3.88 |
| local128 | keycorridor/objects | objectTiles | rollout 34.34 → 28.70 | weight_backward 33.74 → 29.54 |
| local512 | keycorridor | objectTiles | rollout 88.30 → 67.88 | adamw 21.26 → 21.36 |
| local512 | obstructedmaze | objectTiles | rollout 71.86 → 60.06 | weight_backward 104.74 → 104.09 |
| localFloat | empty-8x8/objects | objectTiles | rollout 96.09 → 97.72 | weight_backward 115.14 → 115.86 |
| localFloat | doorkey-8x8/objects | objectTiles | weight_backward 117.31 → 116.40 | rollout 101.95 → 102.53 |
| localFloat | fourrooms/objects | objectTiles | rollout 105.44 → 104.77 | weight_backward 114.42 → 113.91 |
| localFloat | keycorridor/objects | objectTiles | rollout 126.89 → 117.72 | weight_backward 114.04 → 115.57 |
| localFloat | dynamicobstacles/objects | objectTiles | rollout 103.76 → 120.12 | weight_backward 113.80 → 117.47 |
| localFloat | simplecrossing/objects | objectTiles | rollout 99.01 → 92.93 | weight_backward 116.36 → 114.71 |

## Reproduction

The raw trial data is omitted. The source check needs the Git history of this branch, Python 3.13 and NumPy. It recovers 88 configurations. With an external directory containing the 113 trial logs, set `MP_VARIANT_RECORDS` to that directory to verify every manifest and run `python3 bench/learners/experiments/report.py --check`.

```bash
X=bench/learners/experiments
python3 "$X/rebuild.py"
```

For new trials, build the control and candidates in a fresh directory. Use an otherwise idle M4. Run each command separately. A deliberate reproduction of a rejected trial can exit with an error. No trial writes over earlier evidence.

```bash
D=$(mktemp -d)
X=bench/learners/experiments
python3 "$X/rebuild.py" --build "$D" adv align bake branchTile byteRank camera camera16 carry dead double duplicate dynamic fill firsts fold fold2 foldT foldT2 fuse32 gameSpecs gather geom head16 head32 head8 law live loaded masks matAligned matT matTile mergedTile mobility motion moving objectTiles once one oneGradient packed packed2 padEight padTile pair paired plain plainTile portrait rapid reduce ref registerInput registers selected sensor six solo spaces span1 span4 sparseBoth sparseGrad sparseInput speed stay strip16 strip8 swift sync tableTile tallGRU together transpose triad truth unroll vec view vision w24 w32 w48 w64 w8 warp wide wideInput
python3 "$X/compare.py" run "$D/empty.jsonl.gz" ref="$D/ref" live="$D/live" reduce="$D/reduce" unroll="$D/unroll" packed="$D/packed" bake="$D/bake" law="$D/law" --cases empty-8x8 --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/static.jsonl.gz" ref="$D/ref" live="$D/live" --cases empty-5x5 empty-16x16 fourrooms simplecrossing multiroom empty-8x8/float empty-8x8/large empty-8x8/direct --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/obstacles.jsonl.gz" ref="$D/ref" moving="$D/moving" fill="$D/fill" dynamic="$D/dynamic" solo="$D/solo" --cases dynamicobstacles --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/replay.jsonl.gz" ref="$D/ref" solo="$D/solo" span1="$D/span1" span4="$D/span4" registers="$D/registers" wide="$D/wide" --cases keycorridor obstructedmaze --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/few.jsonl.gz" ref="$D/ref" span1="$D/span1" span4="$D/span4" registers="$D/registers" solo="$D/solo" --cases keycorridor doorkey-8x8 fourrooms dynamicobstacles --steps 32768 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/folds.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" foldT="$D/foldT" foldT2="$D/foldT2" --cases empty-8x8 --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/foldfew.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 empty-5x5 --steps 65536 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/foldn1.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 --steps 262144 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/foldn32.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 --steps 65536 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/foldn64.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 --steps 65536 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/foldn128.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 --steps 65536 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/foldn256.jsonl.gz" live="$D/live" fold="$D/fold" fold2="$D/fold2" --cases empty-8x8 --steps 65536 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/resident.jsonl.gz" fold="$D/fold" one="$D/one" dead="$D/dead" packed2="$D/packed2" double="$D/double" --cases empty-8x8 empty-5x5 --steps 65536 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/spans.jsonl.gz" ref="$D/ref" span4="$D/span4" --cases empty-8x8/direct empty-16x16 doorkey-8x8 fourrooms simplecrossing lavagap dynamicobstacles multiroom unlock fetch putnear redbluedoors --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/spans1.jsonl.gz" ref="$D/ref" span4="$D/span4" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 65536 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/spans128.jsonl.gz" ref="$D/ref" span4="$D/span4" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 32768 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/columns.jsonl.gz" dead="$D/dead" gather="$D/gather" view="$D/view" once="$D/once" align="$D/align" six="$D/six" --cases empty-8x8 empty-5x5 --steps 65536 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/locomotion.jsonl.gz" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" speed="$D/speed" rapid="$D/rapid" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/mobile1.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/mobile16.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/mobile32.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/mobile64.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/mobile128.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/mobile256.jsonl.gz" ref="$D/ref" moving="$D/moving" motion="$D/motion" mobility="$D/mobility" swift="$D/swift" --cases dynamicobstacles --steps 32768 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/split32.jsonl.gz" ref="$D/ref" span4="$D/span4" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 32768 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/split64.jsonl.gz" ref="$D/ref" span4="$D/span4" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 32768 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/gru8.jsonl.gz" ref="$D/ref" warp="$D/warp" loaded="$D/loaded" sync="$D/sync" masks="$D/masks" sensor="$D/sensor" spaces="$D/spaces" --cases memory --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/packing.jsonl.gz" dead="$D/dead" plain="$D/plain" six="$D/six" paired="$D/paired" triad="$D/triad" --cases empty-8x8 empty-5x5 --steps 65536 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/pack1.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/pack2.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 2
python3 "$X/compare.py" run "$D/pack4.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 4
python3 "$X/compare.py" run "$D/pack8.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 8
python3 "$X/compare.py" run "$D/pack16.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/pack32.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/pack64.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/pack128.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/pack256.jsonl.gz" live="$D/live" paired="$D/paired" triad="$D/triad" --cases empty-8x8 --steps 65536 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/gru1.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/gru16.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory --steps 32768 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/gru64.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory --steps 32768 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/gru128.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory --steps 32768 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/gru256.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory --steps 32768 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/wider.jsonl.gz" ref="$D/ref" warp="$D/warp" --cases memory/h32 memory/float --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/scalar1.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/scalar2.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 2
python3 "$X/compare.py" run "$D/scalar4.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 4
python3 "$X/compare.py" run "$D/scalar8.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 8
python3 "$X/compare.py" run "$D/scalar16.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/scalar32.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/scalar64.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/scalar128.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/scalar256.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/scalar512.jsonl.gz" live="$D/live" six="$D/six" triad="$D/triad" --cases empty-8x8 --steps 131072 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/balance.jsonl.gz" six="$D/six" adv="$D/adv" truth="$D/truth" carry="$D/carry" pair="$D/pair" vec="$D/vec" geom="$D/geom" firsts="$D/firsts" --cases empty-8x8 empty-5x5 --steps 131072 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/integrated.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8 memory dynamicobstacles keycorridor simplecrossing fourrooms empty-5x5 empty-16x16 multiroom doorkey-8x8 lavagap unlock fetch putnear redbluedoors obstructedmaze --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/integrated1.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8 memory dynamicobstacles keycorridor simplecrossing fourrooms empty-5x5 empty-16x16 multiroom doorkey-8x8 lavagap unlock fetch putnear redbluedoors obstructedmaze --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/integrated32.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8 fourrooms doorkey-8x8 keycorridor dynamicobstacles memory --steps 32768 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/integrated128.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8 dynamicobstacles keycorridor memory --steps 32768 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/integrated256.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8 dynamicobstacles keycorridor memory --steps 32768 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/other.jsonl.gz" ref="$D/ref" selected="$D/selected" --cases empty-8x8/large empty-8x8/large-direct empty-8x8/features empty-8x8/float memory/h32 memory/float --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/scratch.jsonl.gz" selected="$D/selected" plainTile="$D/plainTile" padTile="$D/padTile" padEight="$D/padEight" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/jacobian.jsonl.gz" selected="$D/selected" head8="$D/head8" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms dynamicobstacles --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/ragged.jsonl.gz" selected="$D/selected" w8="$D/w8" w24="$D/w24" w32="$D/w32" w48="$D/w48" w64="$D/w64" transpose="$D/transpose" --cases keycorridor obstructedmaze --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/head1.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/head16.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/head32.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/head64.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/head128.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/head256.jsonl.gz" selected="$D/selected" head16="$D/head16" head32="$D/head32" --cases doorkey-8x8 keycorridor fourrooms --steps 24576 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/joint1.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/joint16.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/joint32.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/joint64.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/joint128.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/joint256.jsonl.gz" selected="$D/selected" together="$D/together" --cases keycorridor obstructedmaze --steps 24576 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/joint.jsonl.gz" selected="$D/selected" together="$D/together" --cases doorkey-8x8 fourrooms keycorridor simplecrossing lavagap dynamicobstacles multiroom unlock fetch putnear redbluedoors obstructedmaze --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/floatHead.jsonl.gz" selected="$D/selected" together="$D/together" --cases doorkey-8x8/float keycorridor/float fourrooms/float dynamicobstacles/float --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/matching.jsonl.gz" selected="$D/selected" fuse32="$D/fuse32" --cases empty-8x8/objects doorkey-8x8/objects fourrooms/objects keycorridor/objects dynamicobstacles/objects simplecrossing/objects --steps 16000 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/tap128.jsonl.gz" selected="$D/selected" fuse32="$D/fuse32" --cases keycorridor/objects fourrooms/objects keycorridor --steps 16000 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/fewTaps.jsonl.gz" selected="$D/selected" fuse32="$D/fuse32" --cases keycorridor obstructedmaze --steps 65536 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/hidden.jsonl.gz" selected="$D/selected" fuse32="$D/fuse32" --cases keycorridor obstructedmaze fourrooms doorkey-8x8 --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/stripes.jsonl.gz" fuse32="$D/fuse32" strip8="$D/strip8" strip16="$D/strip16" --cases doorkey-8x8 keycorridor memory fourrooms dynamicobstacles simplecrossing --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/stripesFloat.jsonl.gz" fuse32="$D/fuse32" strip8="$D/strip8" strip16="$D/strip16" --cases empty-8x8/objects doorkey-8x8/objects fourrooms/objects keycorridor/objects dynamicobstacles/objects simplecrossing/objects --steps 16000 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/sight.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" portrait="$D/portrait" vision="$D/vision" --cases memory --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/stripe1.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 32000 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/stripe16.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 32000 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/stripe32.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 32000 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/stripe64.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 16000 --repeats 8 --n 64
python3 "$X/compare.py" run "$D/stripe128.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 16000 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/stripe256.jsonl.gz" fuse32="$D/fuse32" strip16="$D/strip16" --cases doorkey-8x8/objects keycorridor/objects --steps 16000 --repeats 8 --n 256
python3 "$X/compare.py" run "$D/cam1.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" --cases memory memory/float memory/h32 --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/cam16.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" --cases memory memory/float memory/h32 --steps 32768 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/cam32.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" --cases memory memory/float memory/h32 --steps 32768 --repeats 8 --n 32
python3 "$X/compare.py" run "$D/cam128.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" --cases memory memory/float memory/h32 --steps 16384 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/cam512.jsonl.gz" fuse32="$D/fuse32" camera="$D/camera" --cases memory memory/float memory/h32 --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/layoutFP32.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases empty-8x8/objects doorkey-8x8/objects fourrooms/objects keycorridor/objects dynamicobstacles/objects simplecrossing/objects --steps 16000 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/layout128.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases keycorridor/objects memory --steps 16384 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/layoutMemory.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases memory memory/float memory/h32 --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/layout1.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases memory memory/float memory/h32 keycorridor/objects empty-8x8 --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/layoutSanity.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases keycorridor doorkey-8x8 dynamicobstacles empty-8x8 --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/idleCamera.jsonl.gz" fuse32="$D/fuse32" camera16="$D/camera16" --cases empty-8x8 keycorridor/objects --steps 256000 --repeats 14 --n 1
python3 "$X/compare.py" run "$D/packingOrder.jsonl.gz" camera16="$D/camera16" matT="$D/matT" matTile="$D/matTile" matAligned="$D/matAligned" --cases keycorridor obstructedmaze doorkey-8x8 redbluedoors --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/encoder.jsonl.gz" camera16="$D/camera16" gameSpecs="$D/gameSpecs" duplicate="$D/duplicate" byteRank="$D/byteRank" tableTile="$D/tableTile" --cases keycorridor obstructedmaze doorkey-8x8 redbluedoors --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/recurrentInput.jsonl.gz" camera16="$D/camera16" sparseInput="$D/sparseInput" sparseGrad="$D/sparseGrad" sparseBoth="$D/sparseBoth" --cases memory --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/recurrentTiling.jsonl.gz" camera16="$D/camera16" wideInput="$D/wideInput" tallGRU="$D/tallGRU" oneGradient="$D/oneGradient" registerInput="$D/registerInput" stay="$D/stay" --cases memory --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/tilesPair.jsonl.gz" camera16="$D/camera16" duplicate="$D/duplicate" branchTile="$D/branchTile" mergedTile="$D/mergedTile" --cases keycorridor obstructedmaze --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/tilesOther.jsonl.gz" camera16="$D/camera16" duplicate="$D/duplicate" mergedTile="$D/mergedTile" --cases doorkey-8x8 redbluedoors dynamicobstacles empty-8x8 fourrooms multiroom --steps 16384 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/tilesFloat.jsonl.gz" camera16="$D/camera16" duplicate="$D/duplicate" mergedTile="$D/mergedTile" --cases keycorridor/objects doorkey-8x8/objects --steps 16000 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/local1.jsonl.gz" camera16="$D/camera16" objectTiles="$D/objectTiles" --cases keycorridor obstructedmaze doorkey-8x8 keycorridor/objects --steps 32768 --repeats 8 --n 1
python3 "$X/compare.py" run "$D/local16.jsonl.gz" camera16="$D/camera16" objectTiles="$D/objectTiles" --cases keycorridor obstructedmaze doorkey-8x8/objects --steps 32768 --repeats 8 --n 16
python3 "$X/compare.py" run "$D/local128.jsonl.gz" camera16="$D/camera16" objectTiles="$D/objectTiles" --cases keycorridor obstructedmaze keycorridor/objects --steps 16384 --repeats 8 --n 128
python3 "$X/compare.py" run "$D/local512.jsonl.gz" camera16="$D/camera16" objectTiles="$D/objectTiles" --cases keycorridor obstructedmaze --steps 32768 --repeats 8 --n 512
python3 "$X/compare.py" run "$D/localFloat.jsonl.gz" camera16="$D/camera16" objectTiles="$D/objectTiles" --cases empty-8x8/objects doorkey-8x8/objects fourrooms/objects keycorridor/objects dynamicobstacles/objects simplecrossing/objects --steps 16000 --repeats 8 --n 512
```
