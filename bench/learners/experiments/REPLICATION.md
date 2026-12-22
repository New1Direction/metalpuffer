# Cross-version replication on Apple M4

**All 163,840 non-clock records matched.** This compares the 114,688 individual and population checkpoint records, 16,384 uniform and untrained scores, and 32,768 initial weight and optimizer configuration records across two full experiments. The first study and the replication use the same seeds. There are still 8,192 independent training pairs.

Each experiment passed all 32 registered checks. The paired confidence bounds, learning statistics and 19 individual misses at 1M were unchanged. See [the quality report](../QUALITY.md) for the absolute targets and all intervals. This replication checks saved digests and metrics. See the [measured source versions](SOURCES.md).

[Protocol](../PLAN.md) · [Original runs](../raw/confirm) · [Replication](../raw/replication) · [Audit code](replicate.py)

## Population trials

Each training time is for 512 independent learners with 16 environments each and exactly 1,000,000 decisions per learner. Each process starts fresh on a previously used system. One population launch per task in each study means the before and after columns are descriptive. The separate development trials use balanced paired order to select kernels. Verified time includes setup, all seven evaluations and logging through the last score. Exit also includes teardown.

| Task | Original train s | Repeat train s | Repeat M/s | Verified s | Exit s | Final success | At target / 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Empty 5](../raw/replication/empty-5x5.jsonl.gz) | 4.461 | 2.779 | 184.23 | 2.993 | 2.999 | 100.00% | 512 |
| [Empty 8](../raw/replication/empty-8x8.jsonl.gz) | 4.830 | 2.916 | 175.58 | 3.160 | 3.169 | 100.00% | 512 |
| [Empty 16](../raw/replication/empty-16x16.jsonl.gz) | 14.098 | 11.911 | 42.99 | 12.336 | 12.341 | 99.80% | 511 |
| [DoorKey](../raw/replication/doorkey-8x8.jsonl.gz) | 21.645 | 19.954 | 25.66 | 20.799 | 20.805 | 100.00% | 512 |
| [FourRooms](../raw/replication/fourrooms.jsonl.gz) | 18.714 | 16.664 | 30.72 | 17.124 | 17.130 | 99.95% | 512 |
| [KeyCorridor](../raw/replication/keycorridor.jsonl.gz) | 40.120 | 32.811 | 15.60 | 33.729 | 33.736 | 99.96% | 512 |
| [SimpleCrossing](../raw/replication/simplecrossing.jsonl.gz) | 16.513 | 14.619 | 35.02 | 15.234 | 15.240 | 99.39% | 509 |
| [LavaGap](../raw/replication/lavagap.jsonl.gz) | 17.041 | 16.465 | 31.10 | 16.795 | 16.800 | 99.85% | 511 |
| [Dynamic Obstacles](../raw/replication/dynamicobstacles.jsonl.gz) | 24.531 | 17.330 | 29.54 | 17.735 | 17.740 | 99.998% | 512 |
| [MultiRoom](../raw/replication/multiroom.jsonl.gz) | 30.084 | 28.500 | 17.97 | 28.887 | 28.895 | 99.80% | 511 |
| [Memory](../raw/replication/memory.jsonl.gz) | 46.826 | 36.912 | 13.87 | 37.355 | 37.364 | 99.80% | 510 |
| [Unlock](../raw/replication/unlock.jsonl.gz) | 19.012 | 18.204 | 28.13 | 18.779 | 18.785 | 100.00% | 512 |
| [Fetch](../raw/replication/fetch.jsonl.gz) | 18.600 | 17.260 | 29.66 | 17.679 | 17.684 | 99.70% | 512 |
| [PutNear](../raw/replication/putnear.jsonl.gz) | 20.137 | 18.680 | 27.41 | 19.003 | 19.008 | 99.52% | 512 |
| [RedBlueDoors](../raw/replication/redbluedoors.jsonl.gz) | 20.829 | 23.338 | 21.94 | 24.427 | 24.433 | 97.86% | 501 |
| [Obstructed Maze](../raw/replication/obstructedmaze.jsonl.gz) | 42.542 | 34.850 | 14.69 | 35.988 | 36.001 | 99.80% | 512 |

## Replication costs

The first three columns count populations finishing within each wall budget. Each individual training process uses one learner and the same seven evaluations. Times summed across the 512 individual processes include every slow run. Device allocations and process footprint share unified memory. PSTR is an estimate for this machine. Training energy covers active training intervals and energy per successful policy charges the entire process to policies meeting the final target. A dash marks insufficient power coverage.

| Clock | Under 60 s | Under 30 s | Under 10 s |
|---|---:|---:|---:|
| Training | 16/16 | 13/16 | 2/16 |
| Through final score | 16/16 | 13/16 | 2/16 |
| Through exit | 16/16 | 13/16 | 2/16 |

| Task | 512 solo train s | 512 solo exit s | Pop. setup ms | Footprint MB | Metal MB | J / M | J / solved policy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 120.3 | 143.5 | 38.81 | 216.2 | 163.7 | 0.074 | 0.079 |
| Empty 8 | 120.3 | 144.0 | 22.62 | 219.6 | 167.0 | 0.131 | 0.144 |
| Empty 16 | 425.5 | 451.0 | 41.98 | 295.4 | 243.0 | 0.571 | 0.586 |
| DoorKey | 891.6 | 926.0 | 34.21 | 493.4 | 442.0 | 1.185 | 1.226 |
| FourRooms | 1070.0 | 1097.5 | 27.71 | 399.1 | 346.6 | 0.775 | 0.797 |
| KeyCorridor | 1327.5 | 1364.1 | 32.09 | 518.0 | 465.6 | 2.208 | 2.264 |
| SimpleCrossing | 734.6 | 765.7 | 39.59 | 294.1 | 241.7 | 0.671 | 0.690 |
| LavaGap | 787.8 | 809.3 | 28.99 | 294.2 | 241.7 | 1.006 | 1.024 |
| Dynamic Obstacles | 1039.6 | 1067.9 | 27.34 | 294.2 | 241.7 | 0.902 | 0.921 |
| MultiRoom | 2374.2 | 2400.6 | 30.50 | 399.0 | 346.6 | 1.237 | 1.259 |
| Memory | 1314.9 | 1341.2 | 36.67 | 563.9 | 456.6 | 2.213 | 2.244 |
| Unlock | 996.3 | 1026.6 | 40.72 | 294.2 | 241.7 | 0.928 | 0.947 |
| Fetch | 1002.5 | 1030.7 | 33.89 | 399.0 | 346.6 | 0.847 | 0.865 |
| PutNear | 1056.9 | 1082.9 | 36.88 | 294.0 | 241.7 | 0.883 | 0.895 |
| RedBlueDoors | 860.4 | 896.5 | 36.04 | 493.3 | 442.0 | 1.640 | 1.756 |
| Obstructed Maze | 906.3 | 944.9 | 35.98 | 811.6 | 759.2 | 2.182 | 2.247 |

## Provenance and reproduction

The source digest covers the engine inputs listed in [campaign.py](../campaign.py). Build metadata accompanies every raw task file. The two versions share the same registered commands and stopping rules. The replication also records an independent raw-uptime bracket for the training clock.

| Build | Engine source SHA-256 | Executable SHA-256 |
|---|---:|---:|
| Original | `0c6d843b0a3c2d695b31498e65086636c10355ed71ee0a02fa1de24018d0a99f` | `c266edc0aae5df8573b2873938ef073690eabd2abecc4f6261e2ee1595dd41a3` |
| Replication | `5a425a85d7fc1ea99054944d52c8fa1fc0e762a74da7c7495c977ec5fee30f80` | `c6a6fdf618712f20b3411dd2f1564b94654d1c23270f25ae130c67a1af638b26` |

Reproduce the report from the repository root using Python with NumPy.

```bash
D=$(mktemp -d)
B=bench/learners
python3 "$B/audit.py" --strict --json "$D/original.json"
python3 "$B/audit.py" --strict --data "$B/raw/replication" --json "$D/repeat.json"
python3 "$B/experiments/replicate.py" "$D/original.json" "$D/repeat.json" "$D/report.md"
cmp "$D/report.md" "$B/experiments/REPLICATION.md"
```

For a new complete measurement, build with the repository Makefile and run the following with a fresh destination. The command runs 8,240 processes on one M4.

```bash
python3 "$B/quality.py" confirm "$D/data" --power
python3 "$B/audit.py" --strict --data "$D/data" --json "$D/new.json"
```
