# One to 2,048 independent policies on a base Apple M4

[Run schedule](../release.py) · [Raw records](../raw/capacity) · [Paired learning study](../QUALITY.md) · [Measured sources](SOURCES.md)

Of 648 launches, 216 trained PPO, 216 measured environment stepping and 216 measured inference. Each training launch used 16 environments and one million decisions per policy. At 2,048 learners that means 32,768 worlds and 2.048 billion actual training decisions, with a separate model and optimizer for every learner. Every larger training run included all the seeds used at the smaller counts within each repeat. All 257,922 overlapping checkpoint records matched after excluding the two timing fields. The highest physical footprint across all runs was 1.912 GB.

The task, model, memory features and PPO settings come from the [native recipes](../configs/confirm.json). One process trains all learners using shared Metal dispatches. These are capacity tests with new seeds. The standalone comparison uses 512 learners. The [published NAVIX work](https://arxiv.org/abs/2407.19396) used different workloads and hardware. It supplies no matching A100 measurement for this table.

![Throughput and memory over twelve population sizes](../charts/capacity.svg)

## Training throughput

Median of three independent processes, in millions of decisions per second. Commands are synchronized. Setup, seven separate evaluations and output are excluded from training time. Caches were uncontrolled. Per-task links give every raw launch in order.

| Learners | Worlds | [Empty 8](../raw/capacity/empty-8x8.jsonl.gz) | [DoorKey](../raw/capacity/doorkey-8x8.jsonl.gz) | [FourRooms](../raw/capacity/fourrooms.jsonl.gz) | [KeyCorridor](../raw/capacity/keycorridor.jsonl.gz) | [Dynamic Obstacles](../raw/capacity/dynamicobstacles.jsonl.gz) | [SimpleCrossing](../raw/capacity/simplecrossing.jsonl.gz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4.31 | 0.57 | 0.48 | 0.39 | 0.49 | 0.71 |
| 2 | 32 | 8.57 | 1.13 | 0.93 | 0.75 | 0.97 | 1.38 |
| 4 | 64 | 17.08 | 2.18 | 1.79 | 1.41 | 1.93 | 2.71 |
| 8 | 128 | 33.50 | 4.15 | 3.43 | 2.66 | 3.72 | 5.20 |
| 16 | 256 | 63.96 | 7.48 | 6.41 | 4.67 | 7.04 | 9.61 |
| 32 | 512 | 107.45 | 12.89 | 11.30 | 7.58 | 12.50 | 16.60 |
| 64 | 1,024 | 143.59 | 18.73 | 18.94 | 11.16 | 18.74 | 24.25 |
| 128 | 2,048 | 152.93 | 24.54 | 29.07 | 14.74 | 26.66 | 33.55 |
| 256 | 4,096 | 168.16 | 25.01 | 30.32 | 15.44 | 27.60 | 34.68 |
| 512 | 8,192 | 168.72 | 25.69 | 30.87 | 15.64 | 29.48 | 34.34 |
| 1,024 | 16,384 | 176.16 | 26.03 | 31.35 | 15.85 | 30.77 | 35.25 |
| 2,048 | 32,768 | 173.87 | 25.57 | 31.84 | 15.85 | 31.21 | 35.45 |

## 512 learners

Times are medians in seconds. Verified includes launch, compilation, setup, training and all seven evaluations through the last reported score. Exit includes teardown. Updates are summed independent optimizer steps for one run. The final column counts policies that reached the task win-rate threshold in their 100 final games, also a median.

| Task | Updates | Train | Verified | Exit | M/s range | Per learner/s | Policies/min | Return | Success | Meet gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 1,001,472 | 3.035 | 3.268 | 3.275 | 165.17–173.40 | 329533 | 10123 | 0.9613 | 100.00% | 512 |
| DoorKey | 1,001,472 | 19.926 | 20.874 | 20.879 | 25.45–25.76 | 50185 | 1542 | 0.9763 | 100.00% | 512 |
| FourRooms | 1,001,472 | 16.586 | 17.059 | 17.068 | 30.75–30.93 | 60293 | 1852 | 0.8178 | 99.93% | 512 |
| KeyCorridor | 1,502,208 | 32.740 | 33.783 | 33.794 | 15.62–15.65 | 30544 | 938 | 0.9145 | 99.95% | 512 |
| Dynamic Obstacles | 2,001,920 | 17.367 | 17.791 | 17.796 | 29.46–29.65 | 57582 | 1769 | 0.9423 | 99.80% | 511 |
| SimpleCrossing | 2,001,920 | 14.910 | 15.525 | 15.530 | 34.16–34.75 | 67068 | 2060 | 0.9537 | 99.99% | 512 |

The first two rate columns are separate microbenchmarks. The environment rate uses random actions. The inference rate uses fixed inputs from a seeded reset, including initial item estimates where applicable. Compilation and ready times cover fresh processes on a used system. Peak physical memory is the largest over three training runs. System sensor estimates use PSTR. Energy per million uses training windows, while energy per successful policy charges for the whole process. A dash means incomplete sensor coverage.

| Task | Game M/s | Inference M/s | Compile ms | Ready ms | Peak MB | MB per learner | J/M | J per success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 1883.70 | 557.35 | 3.23 | 24.87 | 219.5 | 0.429 | 0.174 | 0.188 |
| DoorKey | 1946.21 | 177.25 | 4.85 | 36.96 | 493.5 | 0.964 | 1.207 | 1.260 |
| FourRooms | 727.49 | 356.18 | 3.40 | 28.51 | 399.0 | 0.779 | 0.807 | 0.831 |
| KeyCorridor | 1065.66 | 160.55 | 3.42 | 34.79 | 518.0 | 1.012 | 2.044 | 2.106 |
| Dynamic Obstacles | 154.64 | 258.19 | 4.26 | 39.53 | 294.1 | 0.574 | 0.969 | 0.993 |
| SimpleCrossing | 1745.51 | 344.87 | 3.52 | 30.88 | 294.2 | 0.575 | 0.818 | 0.849 |

## 1,024 learners

Times are medians in seconds. Verified includes launch, compilation, setup, training and all seven evaluations through the last reported score. Exit includes teardown. Updates are summed independent optimizer steps for one run. The final column counts policies that reached the task win-rate threshold in their 100 final games, also a median.

| Task | Updates | Train | Verified | Exit | M/s range | Per learner/s | Policies/min | Return | Success | Meet gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 2,002,944 | 5.813 | 6.306 | 6.318 | 175.27–176.76 | 172029 | 10569 | 0.9613 | 100.00% | 1,024 |
| DoorKey | 2,002,944 | 39.345 | 41.054 | 41.061 | 25.46–26.26 | 25416 | 1562 | 0.9763 | 100.00% | 1,024 |
| FourRooms | 2,002,944 | 32.666 | 33.600 | 33.609 | 30.86–31.62 | 30613 | 1881 | 0.8176 | 99.94% | 1,024 |
| KeyCorridor | 3,004,416 | 64.598 | 66.570 | 66.580 | 15.59–15.86 | 15480 | 951 | 0.9145 | 99.95% | 1,024 |
| Dynamic Obstacles | 4,003,840 | 33.275 | 34.100 | 34.108 | 30.62–30.84 | 30053 | 1846 | 0.9431 | 99.90% | 1,023 |
| SimpleCrossing | 4,003,840 | 29.048 | 30.109 | 30.117 | 34.98–35.29 | 34426 | 2115 | 0.9518 | 99.80% | 1,022 |

The first two rate columns are separate microbenchmarks. The environment rate uses random actions. The inference rate uses fixed inputs from a seeded reset, including initial item estimates where applicable. Compilation and ready times cover fresh processes on a used system. Peak physical memory is the largest over three training runs. System sensor estimates use PSTR. Energy per million uses training windows, while energy per successful policy charges for the whole process. A dash means incomplete sensor coverage.

| Task | Game M/s | Inference M/s | Compile ms | Ready ms | Peak MB | MB per learner | J/M | J per success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 2041.78 | 538.51 | 3.35 | 31.91 | 385.5 | 0.376 | 0.149 | 0.161 |
| DoorKey | 2110.72 | 175.58 | 3.34 | 45.70 | 933.6 | 0.912 | 1.269 | 1.324 |
| FourRooms | 804.65 | 369.24 | 3.29 | 36.01 | 744.9 | 0.727 | 0.827 | 0.851 |
| KeyCorridor | 1241.24 | 156.81 | 4.09 | 57.24 | 982.8 | 0.960 | 2.056 | 2.107 |
| Dynamic Obstacles | 166.75 | 253.65 | 4.25 | 49.78 | 535.0 | 0.522 | 0.983 | 1.004 |
| SimpleCrossing | 1926.56 | 355.16 | 3.33 | 35.83 | 535.0 | 0.522 | 0.845 | 0.869 |

## 2,048 learners

Times are medians in seconds. Verified includes launch, compilation, setup, training and all seven evaluations through the last reported score. Exit includes teardown. Updates are summed independent optimizer steps for one run. The final column counts policies that reached the task win-rate threshold in their 100 final games, also a median.

| Task | Updates | Train | Verified | Exit | M/s range | Per learner/s | Policies/min | Return | Success | Meet gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 4,005,888 | 11.779 | 12.620 | 12.638 | 172.86–174.30 | 84899 | 10432 | 0.9613 | 100.00% | 2,048 |
| DoorKey | 4,005,888 | 80.098 | 83.371 | 83.385 | 25.48–26.38 | 12485 | 1534 | 0.9758 | 99.95% | 2,047 |
| FourRooms | 4,005,888 | 64.318 | 65.892 | 65.905 | 31.72–32.02 | 15548 | 1910 | 0.8176 | 99.94% | 2,048 |
| KeyCorridor | 6,008,832 | 129.195 | 132.922 | 132.942 | 15.66–15.93 | 7740 | 951 | 0.9145 | 99.96% | 2,048 |
| Dynamic Obstacles | 8,007,680 | 65.624 | 67.007 | 67.020 | 30.69–31.28 | 15238 | 1872 | 0.9434 | 99.94% | 2,047 |
| SimpleCrossing | 8,007,680 | 57.772 | 59.815 | 59.830 | 35.38–35.64 | 17309 | 2127 | 0.9518 | 99.80% | 2,044 |

The first two rate columns are separate microbenchmarks. The environment rate uses random actions. The inference rate uses fixed inputs from a seeded reset, including initial item estimates where applicable. Compilation and ready times cover fresh processes on a used system. Peak physical memory is the largest over three training runs. System sensor estimates use PSTR. Energy per million uses training windows, while energy per successful policy charges for the whole process. A dash means incomplete sensor coverage.

| Task | Game M/s | Inference M/s | Compile ms | Ready ms | Peak MB | MB per learner | J/M | J per success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 2197.00 | 536.21 | 3.83 | 44.11 | 717.3 | 0.350 | 0.173 | 0.183 |
| DoorKey | 2274.33 | 177.75 | 3.37 | 70.75 | 1820.3 | 0.889 | 1.299 | 1.347 |
| FourRooms | 857.90 | 373.74 | 5.45 | 74.92 | 1436.0 | 0.701 | 0.821 | 0.840 |
| KeyCorridor | 1362.64 | 159.85 | 3.11 | 74.12 | 1912.2 | 0.934 | 2.046 | 2.109 |
| Dynamic Obstacles | 177.47 | 267.37 | 3.04 | 50.67 | 1016.6 | 0.496 | 1.025 | 1.047 |
| SimpleCrossing | 2062.47 | 355.99 | 3.73 | 56.34 | 1016.8 | 0.496 | 0.839 | 0.867 |

## First and later processes at 2,048

The first launch does not imply an empty shader cache. These are end-to-end seconds for the first process and the median of the next two at that size. System swap snapshots bound the entire task sweep, including the other sizes and applications. They cannot identify an individual process as a source of paging.

| Task | First exit s | Later exit s | Median planned MB | Peak Metal MB | Peak RSS MB | Swap used before → after |
|---|---:|---:|---:|---:|---:|---:|
| Empty 8 | 12.580 | 12.650 | 664.2 | 664.9 | 135.4 | 1692.00M → 1684.00M |
| DoorKey | 83.385 | 82.200 | 1760.8 | 1762.5 | 228.6 | 1684.00M → 1668.00M |
| FourRooms | 65.905 | 65.854 | 1383.3 | 1384.0 | 169.8 | 1668.00M → 1668.00M |
| KeyCorridor | 134.623 | 132.631 | 1859.3 | 1860.1 | 243.9 | 1668.00M → 1668.00M |
| Dynamic Obstacles | 66.843 | 67.579 | 963.8 | 964.6 | 169.6 | 1668.00M → 1668.00M |
| SimpleCrossing | 59.830 | 59.715 | 963.8 | 964.6 | 169.8 | 1668.00M → 1652.00M |

## Reproduction

Engine source digest `5a425a85d7fc1ea99054944d52c8fa1fc0e762a74da7c7495c977ec5fee30f80`, executable SHA-256 `c6a6fdf618712f20b3411dd2f1564b94654d1c23270f25ae130c67a1af638b26`. The [replication source tree](SOURCES.md) matches the measured engine inputs.

### Check the archived runs

From the repository root, use Python 3.13 to verify the six archives and rebuild the report. Only the final chart command needs NumPy and Matplotlib.

```bash
set -e
B=bench/learners
OUT=$(mktemp -d)
python3 "$B/scaling.py" "$B"/raw/capacity/*.jsonl.gz --json "$OUT/capacity.json"
python3 "$B/experiments/capacity.py" "$OUT/capacity.json" "$OUT/CAPACITY.md"
cmp "$B/experiments/CAPACITY.md" "$OUT/CAPACITY.md"
python3 "$B/figures.py" "$OUT/charts" --scaling "$OUT/capacity.json"
```

### Collect a fresh set on Apple silicon

This runs all 648 trials with the current checkout. Each task uses three shuffled repeats and keeps the same starting seed across population sizes within a repeat. The collector stops on a failed launch or a physical footprint of 8 GB or more. For timing without power sampling, omit the sampler build and the `--power` flag.

```bash
set -e
B=bench/learners
OUT=$(mktemp -d)
make metalpuffer
mkdir -p bench/head_to_head/build
clang++ -O2 -std=c++20 -fobjc-arc bench/head_to_head/native/power.mm -framework Foundation -framework IOKit -o bench/head_to_head/build/power
python3 "$B/release.py" capacity "$OUT/runs" --tasks 1 3 4 5 8 6 --power
python3 "$B/scaling.py" "$OUT"/runs/*.jsonl.gz --json "$OUT/capacity.json"
python3 "$B/experiments/capacity.py" "$OUT/capacity.json" "$OUT/CAPACITY.md"
```
