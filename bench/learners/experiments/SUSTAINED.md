# Consecutive 512-policy training runs on the M4

**350/350** processes exited in under 60 seconds, including setup, PPO on 512 million training decisions, seven evaluations and teardown. The longest took **40.937 s** on Memory. The highest per-task median was **174.13 million training decisions/s** on Empty 5. The largest physical footprint across these runs was **812.0 MB**.

[Protocol](STABILITY_PLAN.md) · [Independent training comparison](REPLICATION.md) · [Scaling](CAPACITY.md)

Every series used the [registered task-specific settings](../configs/confirm.json), 16 environments per learner and one million actual training decisions per learner. Training used 512 distinct models and 8,192 concurrent games throughout. Each launch evaluated 100 held-out games per policy at each checkpoint. Across 179,200 new learner seeds this includes 17,920,000 final games. These are repeated timings and descriptive reliability measurements. Standalone pairing belongs to the separate quality study.

![Timing spread and training performance by task](../charts/stability.svg)

## Milestones across all 350 launches

The training clock includes all optimizer passes and waits for GPU completion. Through score starts just before launch. Through exit includes final output and teardown. The latter two clocks include all evaluations. These measurements are from fresh processes on a used system. Shader caches were uncontrolled.

| Clock | Under 60 s | Under 30 s | Under 10 s |
|---|---:|---:|---:|
| Training | 350 | 270 | 70 |
| Through score | 350 | 270 | 70 |
| Through exit | 350 | 270 | 70 |

The rates below are training decisions per second, in millions. P95 is the nearest-rank 95th percentile. All times are seconds. Each task has 20 consecutive launches except Empty 8 with 50. The columns summarize the observed runs and do not assume independence of consecutive measurements.

| Task | N | M/s | Median train | P95 train | Worst train | Median score time | Median exit | P95 exit | Worst exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 20 | 174.13 | 2.940 | 2.958 | 2.960 | 3.133 | 3.139 | 3.164 | 3.178 |
| Empty 8 | 50 | 173.40 | 2.953 | 2.966 | 2.976 | 3.188 | 3.196 | 3.215 | 3.222 |
| Empty 16 | 20 | 39.96 | 12.813 | 12.855 | 12.895 | 13.190 | 13.196 | 13.265 | 13.267 |
| DoorKey | 20 | 24.14 | 21.207 | 21.262 | 21.273 | 22.120 | 22.126 | 22.172 | 22.178 |
| FourRooms | 20 | 30.15 | 16.981 | 17.580 | 17.582 | 17.461 | 17.467 | 18.026 | 18.050 |
| KeyCorridor | 20 | 14.30 | 35.807 | 35.919 | 35.991 | 36.903 | 36.913 | 37.030 | 37.080 |
| SimpleCrossing | 20 | 33.32 | 15.364 | 15.390 | 15.407 | 15.957 | 15.962 | 16.006 | 16.035 |
| LavaGap | 20 | 30.07 | 17.029 | 17.084 | 17.093 | 17.406 | 17.412 | 17.496 | 17.506 |
| Dynamic Obstacles | 20 | 28.44 | 18.004 | 18.443 | 18.458 | 18.421 | 18.427 | 18.874 | 18.897 |
| MultiRoom | 20 | 16.94 | 30.230 | 30.276 | 30.286 | 30.548 | 30.553 | 30.617 | 30.639 |
| Memory | 20 | 13.00 | 39.376 | 40.486 | 40.573 | 39.769 | 39.777 | 40.876 | 40.937 |
| Unlock | 20 | 27.16 | 18.848 | 18.873 | 18.882 | 19.326 | 19.331 | 19.376 | 19.392 |
| Fetch | 20 | 28.35 | 18.062 | 18.084 | 18.086 | 18.421 | 18.426 | 18.459 | 18.474 |
| PutNear | 20 | 27.22 | 18.811 | 18.847 | 18.853 | 19.130 | 19.136 | 19.162 | 19.163 |
| RedBlueDoors | 20 | 24.32 | 21.054 | 21.111 | 21.112 | 22.124 | 22.130 | 22.184 | 22.207 |
| Obstructed Maze | 20 | 13.17 | 38.883 | 39.178 | 39.222 | 40.100 | 40.111 | 40.380 | 40.399 |

## Final evaluations

Win rates and returns average over all learners and games in each series. Min batch is the lowest final ensemble win rate for that task. The last two columns are counts of individual policies over the complete series. A task mean and an individual success threshold answer different questions.

| Task | Policies | Return | Win rate | Min batch | At target | Zero wins |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 10,240 | 0.95500 | 100.00% | 100.00% | 10,240 | 0 |
| Empty 8 | 25,600 | 0.96111 | 99.98% | 99.80% | 25,596 | 4 |
| Empty 16 | 10,240 | 0.97311 | 99.71% | 99.22% | 10,210 | 30 |
| DoorKey | 10,240 | 0.97588 | 99.96% | 99.80% | 10,236 | 4 |
| FourRooms | 10,240 | 0.81732 | 99.92% | 99.72% | 10,239 | 1 |
| KeyCorridor | 10,240 | 0.91453 | 99.95% | 99.78% | 10,239 | 0 |
| SimpleCrossing | 10,240 | 0.95251 | 99.88% | 99.42% | 10,228 | 11 |
| LavaGap | 10,240 | 0.94727 | 99.75% | 99.36% | 10,208 | 0 |
| Dynamic Obstacles | 10,240 | 0.94349 | 99.94% | 99.79% | 10,235 | 5 |
| MultiRoom | 10,240 | 0.83922 | 99.72% | 99.22% | 10,212 | 27 |
| Memory | 10,240 | 0.97845 | 99.81% | 99.56% | 10,195 | 0 |
| Unlock | 10,240 | 0.97041 | 100.00% | 100.00% | 10,240 | 0 |
| Fetch | 10,240 | 0.97978 | 99.68% | 99.65% | 10,240 | 0 |
| PutNear | 10,240 | 0.79077 | 99.49% | 99.44% | 10,240 | 0 |
| RedBlueDoors | 10,240 | 0.96058 | 97.26% | 95.89% | 9,954 | 232 |
| Obstructed Maze | 10,240 | 0.88667 | 99.83% | 99.81% | 10,240 | 0 |

## Thermal behavior and resource use

Conditioning is the time before the last ten launches. Rates are medians over the stated windows. Drift compares the last five rates to the preceding five by ratio of medians. The maximum thermal code refers to the sampled intervals in this series. These observations do not guarantee thermal equilibrium.

| Task | Elapsed s | Conditioning s | First ten M/s | Last ten M/s | Drift | Thermal code | Peak MB | Swap-outs Δ | Pressure code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 64.3 | 32.3 | 173.81 | 174.56 | +0.02% | 0 | 216.4 | 0 | 1 |
| Empty 8 | 163.6 | 131.1 | 172.92 | 173.56 | -0.14% | 0 | 219.8 | 0 | 1 |
| Empty 16 | 265.3 | 132.6 | 39.97 | 39.92 | -0.23% | 0 | 295.7 | 0 | 1 |
| DoorKey | 443.6 | 221.6 | 24.14 | 24.14 | -0.06% | 0 | 493.6 | 0 | 1 |
| FourRooms | 352.6 | 178.0 | 29.70 | 30.27 | -0.27% | 0 | 399.2 | 0 | 1 |
| KeyCorridor | 737.7 | 367.1 | 14.36 | 14.26 | -0.01% | 0 | 518.3 | 0 | 1 |
| SimpleCrossing | 320.9 | 160.6 | 33.32 | 33.35 | -0.12% | 0 | 294.5 | 0 | 1 |
| LavaGap | 347.5 | 172.3 | 30.66 | 30.02 | -0.18% | 0 | 294.3 | 0 | 1 |
| Dynamic Obstacles | 370.4 | 188.6 | 27.80 | 29.02 | +0.94% | 0 | 294.5 | 0 | 1 |
| MultiRoom | 612.5 | 306.6 | 16.92 | 16.96 | +0.15% | 0 | 399.4 | 0 | 1 |
| Memory | 798.5 | 402.1 | 12.86 | 13.14 | +2.15% | 0 | 564.2 | 0 | 1 |
| Unlock | 388.1 | 194.0 | 27.17 | 27.16 | -0.08% | 0 | 294.4 | 0 | 1 |
| Fetch | 370.1 | 185.1 | 28.35 | 28.36 | -0.01% | 0 | 399.4 | 0 | 1 |
| PutNear | 384.3 | 192.1 | 27.22 | 27.21 | -0.04% | 0 | 294.4 | 0 | 1 |
| RedBlueDoors | 440.1 | 222.4 | 24.27 | 24.93 | +2.48% | 0 | 493.7 | 0 | 1 |
| Obstructed Maze | 796.5 | 394.5 | 13.34 | 13.16 | +0.32% | 0 | 812.0 | 0 | 1 |

Peak MB is maximum reported physical footprint. The host counters measure the whole system. The swap-out delta spans each full series. Pressure code is the largest value sampled just before and after a process. Other applications can affect these measurements. Higher pressure between samples may go unseen.

PSTR is a local system sensor. J/M integrates over training intervals only. Energy per successful policy includes the whole process and divides by the number of policies meeting the task threshold. Report medians only when all relevant intervals are covered. Sampled peak power is the maximum of the training samples on covered runs. These figures cannot establish accelerator-only energy efficiency.

| Task | Training coverage | Process coverage | Median W training | Max W training | Median J/M | Median J/success |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 20/20 | 20/20 | 28.35 | 33.70 | 0.163 | 0.174 |
| Empty 8 | 50/50 | 50/50 | 28.16 | 34.30 | 0.162 | 0.176 |
| Empty 16 | 20/20 | 20/20 | 30.71 | 36.53 | 0.768 | 0.793 |
| DoorKey | 20/20 | 20/20 | 31.65 | 37.89 | 1.312 | 1.370 |
| FourRooms | 20/20 | 20/20 | 27.31 | 34.78 | 0.911 | 0.935 |
| KeyCorridor | 20/20 | 20/20 | 31.07 | 38.35 | 2.177 | 2.240 |
| SimpleCrossing | 20/20 | 20/20 | 28.87 | 34.67 | 0.866 | 0.901 |
| LavaGap | 20/20 | 20/20 | 31.22 | 37.52 | 1.040 | 1.067 |
| Dynamic Obstacles | 20/20 | 20/20 | 31.01 | 35.65 | 1.097 | 1.124 |
| MultiRoom | 20/20 | 20/20 | 23.52 | 30.75 | 1.387 | 1.407 |
| Memory | 20/20 | 20/20 | 30.42 | 39.40 | 2.336 | 2.369 |
| Unlock | 20/20 | 20/20 | 29.88 | 35.32 | 1.100 | 1.128 |
| Fetch | 20/20 | 20/20 | 30.48 | 36.54 | 1.075 | 1.096 |
| PutNear | 20/20 | 20/20 | 28.85 | 34.61 | 1.060 | 1.078 |
| RedBlueDoors | 20/20 | 20/20 | 31.82 | 37.63 | 1.305 | 1.406 |
| Obstructed Maze | 20/20 | 20/20 | 31.12 | 39.35 | 2.356 | 2.429 |

## Empty-8 execution controls

The separate path comparison used three timing repetitions per variant. Every release, direct and feature-only variant of the same recipe agreed on all checkpoint records (32,256 matched pairs across model sizes). The one-pass control has one minibatch and an on-policy ratio of one during the update. Its higher rate cannot substitute for the registered two-pass PPO result.

| Hidden | Layers | Precision | Epochs | Path | M/s | Training s | Through exit s | Win rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | FP16 | 2 | Direct | 47.13 | 10.864 | 11.183 | 100.00% |
| 16 | 1 | FP16 | 2 | Features | 58.91 | 8.691 | 9.008 | 100.00% |
| 16 | 1 | FP16 | 2 | Projection | 165.90 | 3.086 | 3.311 | 100.00% |
| 16 | 1 | FP32 | 2 | Projection | 93.10 | 5.500 | 5.925 | 100.00% |
| 64 | 2 | FP16 | 2 | Direct | 13.86 | 36.940 | 38.152 | 100.00% |
| 64 | 2 | FP16 | 2 | Projection | 24.64 | 20.779 | 21.322 | 100.00% |
| 16 | 1 | FP16 | 1 | Projection | 278.22 | 1.840 | 2.104 | 100.00% |

## Isolated kernel costs

MSL command execution time in milliseconds and percent of the total excluding initialization. Each profile uses 8,192 training decisions per learner and no evaluation. Separate command buffers perturb scheduling. The measured wall clock above remains the training metric. Rollout includes forward inference and any feature or projection table generation. Recompute covers additional forward passes for PPO replay.

| Task | Path | Total ms | Rollout | Recompute | GAE + loss | Backward | Optimizer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | release | 25.04 | 5.09 (20.3%) | 0.00 (0.0%) | 7.48 (29.9%) | 8.68 (34.7%) | 3.80 (15.2%) |
| Empty 8 | direct | 80.84 | 30.91 (38.2%) | 9.49 (11.7%) | 9.86 (12.2%) | 26.99 (33.4%) | 3.58 (4.4%) |
| Empty 8 | features | 76.15 | 23.14 (30.4%) | 9.80 (12.9%) | 11.15 (14.6%) | 28.35 (37.2%) | 3.71 (4.9%) |
| Empty 8 | float | 46.63 | 7.68 (16.5%) | 0.00 (0.0%) | 9.16 (19.6%) | 25.79 (55.3%) | 4.00 (8.6%) |
| Empty 8 | large | 171.10 | 16.84 (9.8%) | 0.00 (0.0%) | 7.34 (4.3%) | 119.01 (69.6%) | 27.91 (16.3%) |
| Empty 8 | large-direct | 289.62 | 66.91 (23.1%) | 43.74 (15.1%) | 9.56 (3.3%) | 141.23 (48.8%) | 28.19 (9.7%) |
| Empty 8 | release | 24.63 | 6.15 (25.0%) | 0.00 (0.0%) | 7.68 (31.2%) | 7.11 (28.9%) | 3.69 (15.0%) |
| Empty 8 | single-pass | 15.14 | 5.35 (35.4%) | 0.00 (0.0%) | 4.28 (28.3%) | 3.66 (24.1%) | 1.85 (12.2%) |
| Empty 16 | release | 97.20 | 23.27 (23.9%) | 13.01 (13.4%) | 9.17 (9.4%) | 36.00 (37.0%) | 15.74 (16.2%) |
| DoorKey | release | 152.73 | 52.85 (34.6%) | 24.80 (16.2%) | 9.95 (6.5%) | 51.61 (33.8%) | 13.52 (8.9%) |
| FourRooms | release | 103.24 | 38.85 (37.6%) | 12.49 (12.1%) | 9.85 (9.5%) | 34.14 (33.1%) | 7.92 (7.7%) |
| KeyCorridor | release | 246.30 | 69.26 (28.1%) | 52.71 (21.4%) | 16.01 (6.5%) | 85.45 (34.7%) | 22.86 (9.3%) |
| SimpleCrossing | release | 112.90 | 36.25 (32.1%) | 13.37 (11.8%) | 9.57 (8.5%) | 36.94 (32.7%) | 16.77 (14.9%) |
| LavaGap | release | 134.88 | 50.52 (37.5%) | 17.74 (13.2%) | 9.36 (6.9%) | 40.75 (30.2%) | 16.51 (12.2%) |
| Dynamic Obstacles | release | 150.52 | 67.59 (44.9%) | 15.53 (10.3%) | 9.27 (6.2%) | 41.30 (27.4%) | 16.83 (11.2%) |
| MultiRoom | release | 124.89 | 56.91 (45.6%) | 13.51 (10.8%) | 10.35 (8.3%) | 35.78 (28.7%) | 8.34 (6.7%) |
| Memory | release | 318.38 | 62.90 (19.8%) | 73.72 (23.2%) | 19.14 (6.0%) | 147.57 (46.3%) | 15.06 (4.7%) |
| Unlock | release | 125.26 | 42.06 (33.6%) | 16.96 (13.5%) | 9.22 (7.4%) | 40.43 (32.3%) | 16.58 (13.2%) |
| Fetch | release | 125.54 | 50.83 (40.5%) | 17.71 (14.1%) | 10.12 (8.1%) | 38.62 (30.8%) | 8.25 (6.6%) |
| PutNear | release | 144.31 | 59.06 (40.9%) | 17.97 (12.5%) | 9.44 (6.5%) | 41.26 (28.6%) | 16.59 (11.5%) |
| RedBlueDoors | release | 162.97 | 56.02 (34.4%) | 26.68 (16.4%) | 10.69 (6.6%) | 55.21 (33.9%) | 14.38 (8.8%) |
| Obstructed Maze | release | 296.28 | 66.18 (22.3%) | 78.98 (26.7%) | 22.94 (7.7%) | 112.51 (38.0%) | 15.68 (5.3%) |

The 21 path runs and 14 previously profiled cases matched the [original builds](../PERFORMANCE.md) on all 82,432 corresponding non-clock policy records. Every individual initialization digest matched. The eight additional task profiles are new measurements.

## Reproduction

Engine fingerprint `5a425a85d7fc1ea99054944d52c8fa1fc0e762a74da7c7495c977ec5fee30f80`. Binary SHA-256 `c6a6fdf618712f20b3411dd2f1564b94654d1c23270f25ae130c67a1af638b26`.

The raw records are omitted. This procedure runs the nine earlier control
files before collecting the full timed series. It builds the [original
and replication engines](SOURCES.md) in detached checkouts. It copies
only the measurement scripts from the current checkout. No models
or measurements from the historical experiment enter a new run. The
source digest check applies to the optimized engine. The audit requires
all 82,432 matching checkpoint records for the shared controls.

Run from the repository root on the same class of M4 with Python 3.13
and NumPy. The figure requires Matplotlib. For the power series, first
build the [optional sensor](../PLAN.md) and copy the `power` executable
into `bench/head_to_head/build/` in each checkout before starting
measurement. Missing samples do not count as zero consumption.

```bash
set -euo pipefail
B=bench/learners
X=$B/experiments
D=$(mktemp -d)
git worktree add --detach "$D/control" 6c161f16f4ac09d928283d735e5f7ea74c256a4f
git worktree add --detach "$D/repeat" cd7c98545e58ea02f652da3500307ecaca0e18a0
git -C "$D/control" apply --unidiff-zero "$PWD/$X/original-clock.patch"
for tree in "$D/control" "$D/repeat"; do
    git archive HEAD "$B" ":(exclude)$B/raw/**" | tar -xf - -C "$tree"
    make -C "$tree" -j4 metalpuffer
    if test -x bench/head_to_head/build/power; then
        mkdir -p "$tree/bench/head_to_head/build"
        cp bench/head_to_head/build/power "$tree/bench/head_to_head/build/"
    fi
done
python3 "$X/check_sources.py" "$D/control" "$D/repeat"
python3 "$D/control/$B/release.py" paths "$D/reference/paths" --tasks 1 --power
python3 "$D/control/$B/release.py" profile "$D/reference/profile" --tasks 1 3 4 5 6 8 10 15 --power
caffeinate -ims python3 "$D/repeat/$X/stability.py" collect "$D/runs" --power
python3 "$X/stability.py" audit "$D/runs" --reference "$D/reference" --json "$D/stability.json"
python3 "$X/stability_report.py" "$D/stability.json" "$D/report.md" --figures "$D"
```
