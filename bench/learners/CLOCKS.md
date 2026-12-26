# Scaling clock audit

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

The first sweep failed one timing assertion in 594 processes. The recorded wall time for `scale-dynamicobstacles-train-release-128-2` exceeded the parent measurement by 37.625 µs. The process completed normally. Its seven training windows summed to 10.584 ms less on CLOCK_MONOTONIC than the recorded training duration on steady_clock.

The [instrumentation amendment](PERFORMANCE_PLAN.md) preserved all clocks and added an independent outer bracket. The second full pass used the same executable, flags, order and seeds. Every native steady-clock duration fit its corresponding bracket, with at least 6.276 ms to spare. Every monotonic timestamp was in order. The difference between the two outer durations ranged from -0.330 to 5.952 ms. The first pass’s mixed-clock assertion would fail on 0 second-pass runs. All 257,922 cross-pass policy rows matched apart from clock fields. A repeated seed contributes no additional independent learning evidence.

## Training throughput at 512 policies

Each entry is the median of three full PPO runs in millions of decisions per second. Both columns use the same steady-clock training interval. The first sweep stays separate from [the release results](PERFORMANCE.md).

| Task | First sweep | Second sweep | Change |
|---|---:|---:|---:|
| Empty 8 | 102.95 | 106.12 | +3.07% |
| DoorKey | 23.89 | 23.79 | -0.42% |
| FourRooms | 27.02 | 27.47 | +1.68% |
| KeyCorridor | 12.58 | 12.39 | -1.45% |
| Dynamic Obstacles | 20.09 | 20.59 | +2.47% |
| SimpleCrossing | 27.38 | 29.84 | +9.00% |

Recomputing the historical inversions with [the clock audit](clock_audit.py)
requires both full measurement directories (`raw/clock-control` and
`raw/release/scale`). These logs are omitted.
