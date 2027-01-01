# Five-game CPU checks

**All five plugins passed. Learning is still unmeasured.** Each plugin
matched the direct PufferLib game for 1,000,000 agent decisions. In a
separate check, random play finished 1,024 episodes per game. The rerun on this
branch reproduced every episode file and boundary count from the original run.

| Game | Boundaries during parity check | Mean score from random play |
|---|---:|---:|
| Pong | 5,171 | −20.9971 points |
| Space Invaders | 2,009 | 321.2207 |
| Drone | 6,758 | 2.0835 |
| Enduro | 68 | 0 days |
| Asteroids | 3,830 | 1.7490 |

Drone's score weights the hover and race means equally. Enduro's boundary
count includes failed-day resets, which clear the terminal flag. Of the
1,024 random Enduro episodes, none completed a day.

These are diagnostics. [Gates 2 and 3](../../BENCHMARK_RULES.md) remain
open because we have no trained policies or repeated learning runs. The
Linux host lacked CUDA and Metal. The four-game verdict requires the
[stock, calibration and training phases](README.md#run-the-learning-experiment).

## Reproduce the controls

Run `make five-games` at MetalPuffer commit
`8df7dddbe1de0d3c9584abb0da4b7d357be445f8` with the
[registered settings](PLAN.md) from `2fdb6e0`. The recorded run used
Linux x86-64, glibc 2.41, GCC 14.2.0 and an Intel Xeon Platinum 8573C
with a four-CPU quota. The headless build disables floating-point
contraction and uses the
[pinned PufferLib sources](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b).
GCC warned about the vector calling convention in Drone's internal SIMD
helpers. No vector types cross the plugin interface.

[Download the raw records](controls.zip) for the committed run. The archive
includes the run manifest, all five episode CSVs and their scores and hashes.
Its SHA-256 is `e92913f8e6b13a5b03aad3e39cb2b2fd79b667488771d37ced99fdece72e1909`.
