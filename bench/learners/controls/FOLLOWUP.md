# More independent seed pairs for the two uncertain 1M comparisons

[Follow-up design](FOLLOWUP_PLAN.md) · [First results](POPULATION.md) · [Run manifest](../raw/followup/plan.json) · [Reproduction](README.md#additional-seed-pairs)

DoorKey and KeyCorridor were inconclusive for MetalPuffer against NAVIX in the first 512-pair comparison. These estimates use only new seeds. Neither this follow-up nor the preceding comparison changes the separate standalone [learning study](../QUALITY.md). Both use the matched full-board FP32 workload and the same 1M schedule on the base Apple M4. NAVIX runs on CPU JAX with a callback for the common games. MetalPuffer uses the GPU. No A100 comparison follows from this experiment.

The second CPU replay checked all **1,638,400 held-out games** from the trained models and 1,638,400 uniform and initial games. The same 100 episode seeds apply to each corresponding pair of exports. Action sampling during training differs between implementations.

## Paired non-inferiority

Each row tests the specified path against the other. Success differences are in percentage points. Use the lower bounds of two-sided 95% intervals from 20,000 resamples of complete paired policies. Require at least −2 points and a return ratio of at least 0.98, with the same absolute gates as before. The comparisons are individual and both directions are reported.

| Task | Pairs | Path | Win difference | 95% CI | Return ratio | 95% CI | Result |
|---|---:|---:|---:|---:|---:|---:|---:|
| DoorKey | 6,144 | Metal | -0.357 | [-1.476, 0.774] | 0.9956 | [0.9823, 1.0092] | pass |
| DoorKey | 6,144 | JAX | 0.357 | [-0.774, 1.476] | 1.0044 | [0.9909, 1.0180] | pass |
| KeyCorridor | 2,048 | Metal | 0.008 | [-0.986, 1.004] | 0.9996 | [0.9879, 1.0115] | pass |
| KeyCorridor | 2,048 | JAX | -0.008 | [-1.004, 0.986] | 1.0004 | [0.9887, 1.0123] | pass |

## Per-policy outcomes

The two engines share the control policies. Each group contains 512 distinct policies and 8,192 training environments. The bottom decile is ranked for each metric separately. All seeds, including zero wins, enter the analysis.

| Task | Path | Target | Wins | Bottom 10% wins | Zero wins | Mean return | Median | SD | Bottom 10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DoorKey | Uniform | 70.00% | 2.40% | 0.14% | 527 | 0.0093 | 0.0084 | 0.0067 | 0.0002 |
| DoorKey | Initial | 70.00% | 75.24% | 67.46% | 0 | 0.4378 | 0.4379 | 0.0320 | 0.3814 |
| DoorKey | Metal | 70.00% | 84.91% | 0.00% | 664 | 0.7809 | 0.8937 | 0.2998 | 0.0000 |
| DoorKey | JAX | 70.00% | 85.26% | 0.00% | 633 | 0.7843 | 0.8944 | 0.2970 | 0.0000 |
| KeyCorridor | Uniform | 50.00% | 0.24% | 0.00% | 1599 | 0.0008 | 0.0000 | 0.0018 | 0.0000 |
| KeyCorridor | Initial | 50.00% | 16.63% | 10.39% | 0 | 0.0739 | 0.0725 | 0.0189 | 0.0432 |
| KeyCorridor | Metal | 50.00% | 85.95% | 52.40% | 61 | 0.7313 | 0.7591 | 0.1441 | 0.4331 |
| KeyCorridor | JAX | 50.00% | 85.94% | 54.57% | 55 | 0.7316 | 0.7560 | 0.1376 | 0.4519 |

## Repeated timings

Each process completes 512 million decisions and 1,280,000 optimizer updates. Each group is timed once on a used system. Durations in seconds are medians over whole processes. The range includes every training process. Verified includes process launch, training, export and the CPU score. See [timing details](POPULATION.md#timing-and-throughput).

| Task | Path | Groups | Train s | Range | Million/s | Exit s | Verified s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DoorKey | Metal | 12 | 36.196 | 35.699–37.669 | 14.145 | 36.408 | 52.742 |
| DoorKey | JAX | 12 | 496.239 | 492.202–511.605 | 1.032 | 500.445 | 515.839 |
| KeyCorridor | Metal | 4 | 38.052 | 38.015–39.490 | 13.455 | 38.312 | 48.346 |
| KeyCorridor | JAX | 4 | 532.377 | 518.700–544.735 | 0.962 | 536.727 | 546.123 |

## All groups in collection order

Clock links open process and sensor logs. Score links contain seeds, rewards, episode lengths and termination flags for each policy. Weights and optimizer traces are omitted.

| Task | First seed | Path | Train s | Wins | Mean return | Max pressure | System swap-outs |
|---|---:|---:|---:|---:|---:|---:|---:|
| DoorKey | 13031025 | Metal | [37.361](../raw/followup/doorkey-8x8-1000000-2-metal.jsonl.gz) | [81.82%](../raw/followup/doorkey-8x8-1000000-2-metal.npz) | 0.7500 | 1 | 0 |
| DoorKey | 13031025 | JAX | [496.463](../raw/followup/doorkey-8x8-1000000-2-matched.jsonl.gz) | [84.35%](../raw/followup/doorkey-8x8-1000000-2-matched.npz) | 0.7764 | 1 | 0 |
| DoorKey | 13030513 | JAX | [496.520](../raw/followup/doorkey-8x8-1000000-1-matched.jsonl.gz) | [87.15%](../raw/followup/doorkey-8x8-1000000-1-matched.npz) | 0.8020 | 1 | 0 |
| DoorKey | 13030513 | Metal | [36.189](../raw/followup/doorkey-8x8-1000000-1-metal.jsonl.gz) | [89.09%](../raw/followup/doorkey-8x8-1000000-1-metal.npz) | 0.8204 | 1 | 0 |
| DoorKey | 13030001 | Metal | [36.065](../raw/followup/doorkey-8x8-1000000-0-metal.jsonl.gz) | [84.26%](../raw/followup/doorkey-8x8-1000000-0-metal.npz) | 0.7753 | 1 | 0 |
| DoorKey | 13030001 | JAX | [494.701](../raw/followup/doorkey-8x8-1000000-0-matched.jsonl.gz) | [85.13%](../raw/followup/doorkey-8x8-1000000-0-matched.npz) | 0.7834 | 1 | 0 |
| DoorKey | 13031537 | JAX | [494.803](../raw/followup/doorkey-8x8-1000000-3-matched.jsonl.gz) | [86.96%](../raw/followup/doorkey-8x8-1000000-3-matched.npz) | 0.8003 | 1 | 0 |
| DoorKey | 13031537 | Metal | [36.059](../raw/followup/doorkey-8x8-1000000-3-metal.jsonl.gz) | [82.12%](../raw/followup/doorkey-8x8-1000000-3-metal.npz) | 0.7548 | 1 | 0 |
| DoorKey | 13034097 | Metal | [35.957](../raw/followup/doorkey-8x8-1000000-8-metal.jsonl.gz) | [86.39%](../raw/followup/doorkey-8x8-1000000-8-metal.npz) | 0.7921 | 1 | 0 |
| DoorKey | 13034097 | JAX | [492.202](../raw/followup/doorkey-8x8-1000000-8-matched.jsonl.gz) | [86.26%](../raw/followup/doorkey-8x8-1000000-8-matched.npz) | 0.7938 | 1 | 0 |
| DoorKey | 13034609 | JAX | [492.511](../raw/followup/doorkey-8x8-1000000-9-matched.jsonl.gz) | [85.01%](../raw/followup/doorkey-8x8-1000000-9-matched.npz) | 0.7792 | 1 | 0 |
| DoorKey | 13034609 | Metal | [35.882](../raw/followup/doorkey-8x8-1000000-9-metal.jsonl.gz) | [85.90%](../raw/followup/doorkey-8x8-1000000-9-metal.npz) | 0.7914 | 1 | 0 |
| KeyCorridor | 13050001 | JAX | [518.700](../raw/followup/keycorridor-1000000-0-matched.jsonl.gz) | [85.78%](../raw/followup/keycorridor-1000000-0-matched.npz) | 0.7310 | 1 | 0 |
| KeyCorridor | 13050001 | Metal | [38.015](../raw/followup/keycorridor-1000000-0-metal.jsonl.gz) | [85.71%](../raw/followup/keycorridor-1000000-0-metal.npz) | 0.7299 | 1 | 0 |
| KeyCorridor | 13050513 | Metal | [38.023](../raw/followup/keycorridor-1000000-1-metal.jsonl.gz) | [85.70%](../raw/followup/keycorridor-1000000-1-metal.npz) | 0.7274 | 1 | 0 |
| KeyCorridor | 13050513 | JAX | [521.061](../raw/followup/keycorridor-1000000-1-matched.jsonl.gz) | [84.89%](../raw/followup/keycorridor-1000000-1-matched.npz) | 0.7216 | 1 | 0 |
| DoorKey | 13032561 | Metal | [35.699](../raw/followup/doorkey-8x8-1000000-5-metal.jsonl.gz) | [84.15%](../raw/followup/doorkey-8x8-1000000-5-metal.npz) | 0.7756 | 1 | 0 |
| DoorKey | 13032561 | JAX | [497.839](../raw/followup/doorkey-8x8-1000000-5-matched.jsonl.gz) | [85.20%](../raw/followup/doorkey-8x8-1000000-5-matched.npz) | 0.7861 | 1 | 0 |
| KeyCorridor | 13051025 | JAX | [544.735](../raw/followup/keycorridor-1000000-2-matched.jsonl.gz) | [86.41%](../raw/followup/keycorridor-1000000-2-matched.npz) | 0.7352 | 1 | 0 |
| KeyCorridor | 13051025 | Metal | [38.082](../raw/followup/keycorridor-1000000-2-metal.jsonl.gz) | [85.32%](../raw/followup/keycorridor-1000000-2-metal.npz) | 0.7254 | 1 | 0 |
| DoorKey | 13035121 | JAX | [494.614](../raw/followup/doorkey-8x8-1000000-10-matched.jsonl.gz) | [83.93%](../raw/followup/doorkey-8x8-1000000-10-matched.npz) | 0.7742 | 1 | 0 |
| DoorKey | 13035121 | Metal | [36.426](../raw/followup/doorkey-8x8-1000000-10-metal.jsonl.gz) | [85.27%](../raw/followup/doorkey-8x8-1000000-10-metal.npz) | 0.7851 | 1 | 0 |
| DoorKey | 13032049 | Metal | [36.203](../raw/followup/doorkey-8x8-1000000-4-metal.jsonl.gz) | [86.19%](../raw/followup/doorkey-8x8-1000000-4-metal.npz) | 0.7921 | 1 | 0 |
| DoorKey | 13032049 | JAX | [496.015](../raw/followup/doorkey-8x8-1000000-4-matched.jsonl.gz) | [85.00%](../raw/followup/doorkey-8x8-1000000-4-matched.npz) | 0.7805 | 1 | 0 |
| DoorKey | 13035633 | JAX | [511.605](../raw/followup/doorkey-8x8-1000000-11-matched.jsonl.gz) | [84.68%](../raw/followup/doorkey-8x8-1000000-11-matched.npz) | 0.7793 | 1 | 0 |
| DoorKey | 13035633 | Metal | [37.669](../raw/followup/doorkey-8x8-1000000-11-metal.jsonl.gz) | [84.69%](../raw/followup/doorkey-8x8-1000000-11-metal.npz) | 0.7793 | 1 | 0 |
| KeyCorridor | 13051537 | Metal | [39.490](../raw/followup/keycorridor-1000000-3-metal.jsonl.gz) | [87.05%](../raw/followup/keycorridor-1000000-3-metal.npz) | 0.7426 | 1 | 0 |
| KeyCorridor | 13051537 | JAX | [543.693](../raw/followup/keycorridor-1000000-3-matched.jsonl.gz) | [86.66%](../raw/followup/keycorridor-1000000-3-matched.npz) | 0.7388 | 1 | 0 |
| DoorKey | 13033585 | Metal | [36.226](../raw/followup/doorkey-8x8-1000000-7-metal.jsonl.gz) | [84.96%](../raw/followup/doorkey-8x8-1000000-7-metal.npz) | 0.7805 | 1 | 0 |
| DoorKey | 13033585 | JAX | [503.019](../raw/followup/doorkey-8x8-1000000-7-matched.jsonl.gz) | [84.47%](../raw/followup/doorkey-8x8-1000000-7-matched.npz) | 0.7747 | 1 | 0 |
| DoorKey | 13033073 | JAX | [509.778](../raw/followup/doorkey-8x8-1000000-6-matched.jsonl.gz) | [85.04%](../raw/followup/doorkey-8x8-1000000-6-matched.npz) | 0.7822 | 1 | 0 |
| DoorKey | 13033073 | Metal | [36.578](../raw/followup/doorkey-8x8-1000000-6-metal.jsonl.gz) | [84.07%](../raw/followup/doorkey-8x8-1000000-6-metal.npz) | 0.7739 | 1 | 0 |
