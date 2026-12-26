# Sustained software controls

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

Each task and backend used eleven full training passes on the M4. Each pass started from scratch with the same fixed 16 keys and 16 environments per learner. There is one initial training call followed by ten measured repetitions. These are correlated timing trials with no additional learning evidence. The [plan](PLAN.md) defines the scope and the [original comparison](../navix_compare/RESULTS.md) gives the learning results.

Metal runs in a fresh process every time. Matched NAVIX uses a CPU callback for the common game. Stock NAVIX uses other game rules and a different model. Both JAX series compile once, then invoke the same compiled function repeatedly. The first training pass excludes compilation on all backends. The ready time includes process launch, imports, preparation and compilation. JAX training also includes creation of model parameters and initial states. Each timing waits for device completion. All training records were compared against the first call, including model digests and decision counts.

The nominal budget is 1M per learner. The stock series includes only full rollouts and the rates exclude deferred reset slots. The table shows actual decisions per pass. Times are in seconds. Drift compares the last five with the previous five via medians. Elapsed time spans the first through last training calls, including validation gaps. Thermal state is the worst sampled code in that interval. PSTR power averages use only the ten repeated training windows. Thermal stabilization cannot be inferred solely from these samples.

| Task | Backend | Decisions | Compile | Ready | First train | Next 10 median | Worst | M/s | Drift | Elapsed | Thermal | W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 8 | metal | 16,000,000 | 0.005 | 0.028 | 4.698 | 4.683 | 4.697 | 3.417 | -0.14% | 52.1 | 0 | 17.51 |
| Empty 8 | matched | 16,000,000 | 0.944 | 2.508 | 23.320 | 23.086 | 23.832 | 0.693 | -0.46% | 255.3 | 0 | 22.71 |
| Empty 8 | stock | 15,104,780 | 1.795 | 2.911 | 23.245 | 22.759 | 23.377 | 0.664 | -1.85% | 251.9 | 0 | 24.87 |
| DoorKey | metal | 16,000,000 | 0.003 | 0.023 | 4.655 | 4.630 | 4.657 | 3.455 | +0.26% | 51.5 | 0 | 16.90 |
| DoorKey | matched | 16,000,000 | 1.013 | 2.266 | 23.891 | 24.728 | 25.973 | 0.647 | +0.49% | 270.0 | 0 | 23.59 |
| DoorKey | stock | 15,928,549 | 2.617 | 4.171 | 34.114 | 34.214 | 35.822 | 0.466 | +0.11% | 379.6 | 0 | 25.36 |
| FourRooms | metal | 16,000,000 | 0.003 | 0.025 | 4.896 | 4.881 | 4.895 | 3.278 | -0.23% | 54.2 | 0 | 16.23 |
| FourRooms | matched | 16,000,000 | 0.920 | 2.140 | 23.510 | 23.481 | 24.033 | 0.681 | +0.21% | 259.3 | 0 | 21.68 |
| FourRooms | stock | 15,976,666 | 2.354 | 3.420 | 104.416 | 102.786 | 104.291 | 0.155 | +1.45% | 1132.5 | 0 | 26.22 |
| KeyCorridor | metal | 16,000,000 | 0.008 | 0.039 | 4.647 | 4.630 | 4.649 | 3.456 | -0.09% | 51.6 | 0 | 16.87 |
| KeyCorridor | matched | 16,000,000 | 0.927 | 2.286 | 23.367 | 23.953 | 24.863 | 0.668 | -3.41% | 262.9 | 0 | 22.00 |
| KeyCorridor | stock | 15,909,582 | 4.028 | 5.126 | 41.406 | 41.054 | 41.697 | 0.388 | +1.28% | 450.1 | 0 | 25.07 |
| Dynamic Obstacles | metal | 16,000,000 | 0.006 | 0.028 | 5.364 | 5.374 | 5.404 | 2.978 | -0.35% | 59.6 | 0 | 18.50 |
| Dynamic Obstacles | matched | 16,000,000 | 0.792 | 2.528 | 23.451 | 23.490 | 23.749 | 0.681 | +0.50% | 258.5 | 0 | 23.54 |
| Dynamic Obstacles | stock | 15,009,390 | 2.393 | 3.828 | 51.786 | 52.417 | 53.847 | 0.286 | -1.04% | 577.9 | 0 | 25.02 |
| SimpleCrossing | metal | 16,000,000 | 0.005 | 0.025 | 4.712 | 4.702 | 4.743 | 3.403 | -0.08% | 52.3 | 0 | 18.22 |
| SimpleCrossing | matched | 16,000,000 | 0.979 | 2.389 | 23.910 | 23.713 | 25.033 | 0.675 | -0.46% | 262.4 | 0 | 22.25 |
| SimpleCrossing | stock | 15,933,349 | 2.432 | 3.577 | 69.458 | 68.899 | 73.020 | 0.231 | -0.20% | 765.6 | 0 | 24.04 |

In the [isolated NAVIX environment](../navix_compare/README.md#reproduction), run the suite from the repository root. Leave out the run command to audit the checked-in data.

```bash
D=$(mktemp -d)
B=bench/learners
python3 "$B/controls/thermal.py" run "$D/raw" --power
python3 "$B/controls/thermal.py" check "$D/raw" "$D/SUSTAINED.md"
```
