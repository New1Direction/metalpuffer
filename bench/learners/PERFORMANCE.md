# Scaling independent policies on the base M4

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

699 fresh processes used the same executable. Within each task and repeat, every larger training run included all prior learner seeds. All 128,898 overlapping policy records matched at the seven evaluation checkpoints, ignoring timestamps. The process pairs and confidence intervals that determine learning quality are in [the separate study](QUALITY.md).

[Protocol and commands](PERFORMANCE_PLAN.md) · [Verifier](scaling.py) · [Profiles](#isolated-kernel-time) · [First sweep and clock failure](CLOCKS.md)

The first 594-process sweep had one duration that failed a mixed-clock containment check. We kept the data and repeated the entire schedule with both clocks at the process boundary. The release chart uses that second sweep. Every policy’s recorded results matched between sweeps.

![Independent training throughput and memory](charts/scaling.svg)

## PPO throughput

Millions of actual training decisions per second. Every cell is the median of three full-budget, synchronized runs with 1M decisions per learner. The action count excludes evaluation, resets, padding and PPO sample reuse. One step means one decision applied to one game. Each column uses that task’s [registered policy and optimizer](configs/confirm.json). Read across the row as a workload comparison, since the networks, horizons and epoch counts vary.

| Policies | Active games | Empty 8 | DoorKey | FourRooms | KeyCorridor | Dynamic Obstacles | SimpleCrossing |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 2.12 | 0.50 | 0.42 | 0.28 | 0.31 | 0.61 |
| 2 | 32 | 4.15 | 0.98 | 0.83 | 0.55 | 0.61 | 1.21 |
| 4 | 64 | 8.21 | 1.91 | 1.61 | 1.06 | 1.21 | 2.39 |
| 8 | 128 | 16.09 | 3.68 | 3.11 | 2.02 | 2.39 | 4.64 |
| 16 | 256 | 29.93 | 6.73 | 5.80 | 3.61 | 4.61 | 8.68 |
| 32 | 512 | 52.55 | 11.73 | 10.38 | 6.10 | 8.37 | 14.88 |
| 64 | 1,024 | 80.71 | 18.23 | 17.79 | 9.39 | 14.06 | 22.46 |
| 128 | 2,048 | 91.44 | 23.39 | 25.57 | 12.55 | 20.70 | 29.48 |
| 256 | 4,096 | 100.89 | 23.64 | 26.54 | 12.52 | 20.71 | 28.92 |
| 512 | 8,192 | 106.12 | 23.79 | 27.47 | 12.39 | 20.59 | 29.84 |
| 1,024 | 16,384 | 109.64 | 24.37 | 28.26 | 12.66 | 21.13 | 30.31 |

## 512 policies at 1M decisions each

There are 8,192 active environments and 512,000,000 training decisions per run. Both initialization and the seven evaluations are outside train time. Verified time includes launch, pipeline creation, setup, all training and every evaluation through the last reported score. Exit also includes teardown. The final success column reports the median of the three final win fractions. All rates below use the training clock.

| Task | Train s | Verified s | Exit s | M/s range | Per policy/s | Policies/min | Success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 4.825 | 5.113 | 5.122 | 105.76–106.34 | 207256 | 6367 | 100.00% |
| DoorKey | 21.524 | 22.463 | 22.471 | 23.59–24.10 | 46460 | 1427 | 100.00% |
| FourRooms | 18.636 | 19.068 | 19.076 | 27.40–27.55 | 53661 | 1648 | 99.94% |
| KeyCorridor | 41.310 | 42.613 | 42.623 | 12.32–12.56 | 24207 | 744 | 99.97% |
| Dynamic Obstacles | 24.869 | 25.359 | 25.365 | 20.53–20.63 | 40211 | 1235 | 99.80% |
| SimpleCrossing | 17.156 | 17.727 | 17.732 | 29.81–29.91 | 58290 | 1791 | 99.996% |

### Resource use

Peak task footprint and Metal allocation are maxima over the three runs. Both measurements share unified memory. Energy per million decisions uses the training windows. Energy per solved policy charges for the whole process, including unsuccessful learners. PSTR measures the local system. Dashes show missing coverage. Compilation is the median runtime library and pipeline build on a used system with uncontrolled OS caches.

| Task | Compile ms | Ready ms | Peak MB | Metal MB | MB per learner | Train J/M | J per solved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 2.71 | 23.15 | 237.1 | 167.0 | 0.463 | 0.224 | 0.237 |
| DoorKey | 2.78 | 28.72 | 492.4 | 441.2 | 0.962 | 1.252 | 1.307 |
| FourRooms | 4.08 | 38.72 | 398.8 | 347.6 | 0.779 | 0.995 | 1.020 |
| KeyCorridor | 3.84 | 38.72 | 517.1 | 465.9 | 1.010 | 2.730 | 2.795 |
| Dynamic Obstacles | 3.25 | 29.17 | 294.0 | 242.8 | 0.574 | 1.492 | 1.522 |
| SimpleCrossing | 3.32 | 28.07 | 293.9 | 242.8 | 0.574 | 1.146 | 1.172 |

The three replicates for each count were fresh processes in a shuffled order. Their first and later durations are shown below. All use a previously used system. The OS shader cache was never cleared. The swap figures are system-wide point samples around all 99 commands in each task’s scaling sweep. They cannot attribute page-outs to a process.

| Task | First exit s | Later exit s | First compile ms | Later compile ms | Planned MB | Peak RSS MB | System swap MiB before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 5.147 | 5.116 | 3.28 | 2.70 | 166.2 | 40.3 | 129.62M → 129.62M |
| DoorKey | 22.197 | 22.574 | 2.78 | 2.81 | 440.2 | 52.2 | 129.62M → 129.62M |
| FourRooms | 19.017 | 19.157 | 4.08 | 3.47 | 345.8 | 45.5 | 129.62M → 129.62M |
| KeyCorridor | 42.623 | 42.525 | 3.84 | 3.53 | 464.8 | 53.8 | 129.62M → 129.62M |
| Dynamic Obstacles | 25.343 | 25.414 | 3.89 | 3.07 | 241.0 | 45.4 | 129.62M → 129.62M |
| SimpleCrossing | 17.682 | 17.733 | 3.19 | 3.58 | 241.0 | 45.4 | 129.62M → 225.50M |

### Separate component rates

The environment control samples random legal actions and steps real games. The inference control repeats forward passes on fixed pre-encoded inputs, with no simulation or gradient work. Rates are in millions per second. Do not add these to training throughput. The same observation contract does not imply the same work per call across modes. For example, pose projection is training-only.

**Correction for this archive.** The KeyCorridor fixed-input probe left its extra item-memory channels at zero. Treat that forward rate as historical. Training and evaluation computed those features normally. See the [input check and fix](experiments/SAFETY.md).

| Task | Environment decisions/s (M) | Forward samples/s (M) | PPO decisions/s (M) |
|---|---:|---:|---:|
| Empty 8 | 1869.33 | 443.78 | 106.12 |
| DoorKey | 1945.88 | 177.02 | 23.79 |
| FourRooms | 727.24 | 259.40 | 27.47 |
| KeyCorridor | 1065.71 | 126.34 | 12.39 |
| Dynamic Obstacles | 134.65 | 254.13 | 20.59 |
| SimpleCrossing | 1764.03 | 239.41 | 29.84 |

## 1,024 independent learners

Each process trained 1,024 policies in 16,384 concurrent worlds to 1.024 billion decisions, followed by 102,400 final evaluation episodes. Times, win rates and numbers meeting the per-task gate are medians of three launches. The memory column is the largest task footprint. These are scaling seeds. Only the 512-policy study has a standalone match for every seed.

| Task | Train s | Verified s | Exit s | M/s | Peak MB | Success | Meet / 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 9.339 | 9.868 | 9.878 | 109.64 | 403.0 | 100.00% | 1024 |
| DoorKey | 42.016 | 43.799 | 43.806 | 24.37 | 932.4 | 100.00% | 1024 |
| FourRooms | 36.239 | 37.174 | 37.182 | 28.26 | 744.4 | 99.93% | 1024 |
| KeyCorridor | 80.873 | 83.360 | 83.371 | 12.66 | 981.8 | 99.96% | 1024 |
| Dynamic Obstacles | 48.461 | 49.385 | 49.395 | 21.13 | 534.9 | 99.90% | 1023 |
| SimpleCrossing | 33.789 | 34.848 | 34.859 | 30.31 | 534.9 | 99.998% | 1024 |

## Empty-8x8 execution paths

The path experiment checked 32,256 matching per-seed checkpoint records across implementations of the same policy. H is hidden width, L counts tanh layers and E counts epochs. The one-epoch speed control has only one optimizer update per rollout, so the policy ratio is one when its loss is evaluated. The registered two-epoch training runs exercise the PPO replay path. The projection computes a separate table for every learner and weight version. Evaluation never uses that table.

| H × L | E | Precision | Execution | M/s | Train s | Verified s | Peak MB | Success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 × 1 | 2 | FP16 | Direct | 44.03 | 11.628 | 11.905 | 349.4 | 100.00% |
| 16 × 1 | 2 | FP16 | Features | 53.22 | 9.621 | 9.868 | 353.1 | 100.00% |
| 16 × 1 | 2 | FP16 | Projection | 104.80 | 4.885 | 5.105 | 237.5 | 100.00% |
| 16 × 1 | 2 | FP32 | Projection | 88.44 | 5.789 | 6.062 | 296.4 | 100.00% |
| 64 × 2 | 2 | FP16 | Direct | 13.44 | 38.091 | 38.537 | 671.1 | 100.00% |
| 64 × 2 | 2 | FP16 | Projection | 22.68 | 22.574 | 23.057 | 457.1 | 100.00% |
| 16 × 1 | 1 | FP16 | Projection | 175.53 | 2.917 | 3.216 | 237.3 | 100.00% |

## Consecutive launches

All runs are retained. Each series uses one task, 512 independent learners and 1M training decisions each. Conditioning is elapsed time before the final ten launches. Drift compares the last five with the preceding five on the training clock. Reported thermal codes are the maximum observed system state during those ten processes. Sampling alone cannot demonstrate thermal equilibrium.

| Task | Runs | Conditioning s | First 10 M/s | Last 10 M/s | Drift | Median train s | Worst train s | Verified s | Thermal code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 50 | 208.59 | 104.70 | 105.40 | -0.63% | 4.858 | 4.879 | 5.069 | 0 |
| FourRooms | 20 | 192.91 | 27.24 | 27.11 | -0.52% | 18.889 | 18.986 | 19.311 | 0 |

During the earlier execution-path comparison, system swap use rose from 1748.88M to 3056.38M. During the separate sustained block, host snapshots show unchanged swap-out counts and zero throttled pages at both endpoints. Page-outs and swap-ins occurred. These are host counters, with other applications active.

## Isolated kernel time

Shares of profiled GPU command time, excluding initialization, at 8,192 decisions per learner. Separating commands changes scheduling, so this is a bottleneck diagnostic. For a projected network, the first column includes every weight-version projection. The recompute column is the separate replay dispatch only.

| Task | Path | Simulation + forward | Recompute | GAE + loss | Backward | Update |
|---|---:|---:|---:|---:|---:|---:|
| Empty 8 | direct | 37.54% | 14.04% | 10.81% | 33.73% | 3.88% |
| Empty 8 | features | 26.72% | 16.79% | 12.68% | 39.46% | 4.35% |
| Empty 8 | float | 16.92% | 0.00% | 17.79% | 57.32% | 7.98% |
| Empty 8 | large | 9.91% | 0.00% | 4.02% | 70.39% | 15.69% |
| Empty 8 | large-direct | 25.05% | 16.39% | 3.21% | 45.99% | 9.36% |
| Empty 8 | release | 19.75% | 0.00% | 19.41% | 51.41% | 9.44% |
| Empty 8 | single-pass | 28.14% | 0.00% | 18.82% | 44.94% | 8.09% |
| DoorKey | release | 37.72% | 15.51% | 5.57% | 33.79% | 7.42% |
| FourRooms | release | 34.62% | 13.48% | 8.06% | 37.24% | 6.60% |
| KeyCorridor | release | 30.09% | 20.91% | 4.83% | 36.68% | 7.49% |
| SimpleCrossing | release | 28.48% | 13.08% | 7.24% | 38.24% | 12.96% |
| Dynamic Obstacles | release | 54.66% | 8.47% | 4.57% | 24.13% | 8.18% |
| Memory | release | 29.90% | 24.41% | 4.84% | 37.20% | 3.65% |
| Obstructed Maze | release | 21.21% | 27.36% | 6.44% | 40.75% | 4.24% |

## Audit

Collection revisions were `dfe95f7a5459`, `fd65eebd3240`. All series used engine source digest `0c6d843b0a3c2d695b31498e65086636c10355ed71ee0a02fa1de24018d0a99f` and executable SHA-256 `c266edc0aae5df8573b2873938ef073690eabd2abecc4f6261e2ee1595dd41a3`.

The original per-process samples are omitted. To collect fresh data with
the same workload, use the [measurement commands](PERFORMANCE_PLAN.md).
For the original implementation, follow the first build in
[the sustained comparison](experiments/SUSTAINED.md#reproduction).
Run the following in the shell that collected the fresh measurements.

```bash
python3 "$B/performance_report.py" "$D/performance.json" "$D/PERFORMANCE.md"
```
