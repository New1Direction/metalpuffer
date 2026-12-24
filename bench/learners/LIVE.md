# Rendering during training

Each row compares two fresh processes with 512 learners on the same 8,192 initial game streams. The runs used the [registered recipes](configs/confirm.json), one million decisions per learner, seven evaluation points, and 100 evaluation episodes per checkpoint per learner. The live arm opens the AppKit panel at learner 511 and closes automatically. The launch order alternates by pair. A single pair per task measures a particular session. Use the [repeated DoorKey experiment](DASHBOARD.md#measured-cost) for a second, shorter workload.

Across 4,096 paired models the initialization, evaluation digests, weight digests and learning statistics matched at all 28,672 checkpoints. Every final lane-zero replay reached the same native state.

Times are seconds. Footprint is peak physical process memory. The training clock includes live rendering during rollouts. The process clock also includes setup, evaluation, the final frame, replay checks and teardown. A positive change means that rendering took longer.

| Task | Train off | Train live | Change | Exit off | Exit live | Change | Frames | Off MB | Live MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | 2.933 | 3.157 | +7.64% | 3.121 | 3.404 | +9.05% | 31 | 219.8 | 309.1 |
| DoorKey | 20.259 | 20.960 | +3.46% | 21.047 | 21.781 | +3.49% | 196 | 493.7 | 584.1 |
| FourRooms | 16.700 | 17.591 | +5.33% | 17.062 | 18.000 | +5.49% | 159 | 399.3 | 491.9 |
| KeyCorridor | 32.934 | 35.567 | +7.99% | 33.870 | 36.577 | +7.99% | 328 | 518.4 | 608.2 |
| SimpleCrossing | 14.727 | 15.333 | +4.12% | 15.236 | 15.891 | +4.29% | 133 | 294.4 | 385.4 |
| Dynamic Obstacles | 17.514 | 18.118 | +3.45% | 17.839 | 18.496 | +3.68% | 155 | 294.5 | 383.7 |
| Memory | 38.032 | 39.922 | +4.97% | 38.341 | 40.308 | +5.13% | 345 | 564.2 | 653.3 |
| Obstructed Maze | 34.975 | 36.996 | +5.78% | 36.032 | 38.036 | +5.56% | 487 | 811.9 | 902.1 |

Median paired change over the eight tasks was +5.15% for training and +5.31% for process time.

## Reproduction

Use the repository build with an active macOS desktop. The second command checks the fresh records without opening any windows.

```bash
D=$(mktemp -d)
B=bench/learners
python3 "$B/tests/live_pairs.py" "$D/fresh.jsonl.gz" "$D/fresh.md" --run
python3 "$B/tests/live_pairs.py" "$D/fresh.jsonl.gz" "$D/report.md"
cmp "$D/report.md" "$D/fresh.md"
```

[Dashboard controls](DASHBOARD.md)
