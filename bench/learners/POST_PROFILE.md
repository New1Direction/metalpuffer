# M4 release check after the profiler correction

The corrected binary passed the throughput limits for Squared and Duel Arena. **Duel Arena missed the final-return gate.** The median of its last-512-game return fell from 0.0325 to 0.0305. The diagnostic below does not change that decision.

## Same workload, fresh launches

After the [GPU profiler correction](PROFILE.md), the same M4 ran the [original schedule](PERFORMANCE_PLAN.md#previous-native-benchmarks) a second time with profiling disabled. This used 126 adjacent pairs, with equal training seeds within pairs, half in each build order. All 252 processes finished without a timeout, missing launch or reported numerical failure. The first [release comparison](REGRESSIONS.md) remains separate. This repetition uses the same seeds and adds no independent policies to that study.

| Workload | Pairs | Original M/s | Corrected M/s | Median SPS change, 95% interval | Original return | Corrected return | Throughput | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Squared | 48 | 64.457 | 64.414 | -0.066% [-0.262%, +0.193%] | 0.9250 | 0.9250 | pass | pass |
| Duel Arena | 48 | 71.242 | 71.207 | -0.050% [-0.863%, +0.554%] | 0.0325 | 0.0305 | pass | **miss** |

The limits are 98% of original median total SPS and no decline in median printed return. Intervals use 20,000 resamples of whole training pairs. The original Duel rate counts both players. Trained-policy rates were 35.621M and 35.603M/s. The mean paired return change was +0.04225, with a 95% interval of [−0.04906, +0.13719]. Median self-play Elo fell from 1,859 to 1,803. Each process builds a separate opponent pool.

## Upstream Breakout

The unchanged gpu-short preset used seeds 275001–275030, followed by 1,024 CPU games per model. Every pair matched on weights, compressed episode bytes and raw score. All 60 exports also matched the four-worker and unsplit CPU evaluators outside the timed interval. Each time below is a median in seconds.

| Build | Launch to exit | CPU evaluation | Launch to verified file | Mean score | Above 700 |
|---|---:|---:|---:|---:|---:|
| Original | 0.380183 | 0.473395 | 0.863269 | 855.14499 | 30/30 |
| Corrected | 0.377462 | 0.465215 | 0.856148 | 855.14499 | 30/30 |

## Fixed Duel assignments

All 48 shipping seeds, 274001–274048, ran with the original recording the work distribution and the corrected version replaying it, and again in the opposite direction. Only CPU worker assignments and CPU/GPU splits were transferred. The instrumented runs have no role in the throughput table. Both shipping executables rebuilt to their recorded SHA-256 digests.

All **96 of 96** comparisons agreed on the full unordered game outcomes, learning statistics outside timings and the arrival-order window, Elo, native checkpoint bytes, model exports and 1,024-game stochastic evaluation. This covered 219,744 iterations, 439,488 minibatch splits, 11,041,354 CPU chunks and 920,094,120 completed games. Game arrival order differed in 219,744 iterations and the rolling return differed in 214,778.

The final window differed in 93 of 96 comparisons. The median absolute difference was 0.01179, with a maximum of 0.05846. Using the same arrival order on both sides reduced the differences to zero. This demonstrates one mechanism for variation. The adaptive shipping runs can also select different splits and policies. Their final models were never saved, so this check cannot reconstruct the exact cause or establish relative playing strength.

## Cancelled direct-play follow-up

The owner cancelled the proposed 2,048-pair adaptive Duel study before it started, conditional on all 96 assignment comparisons matching. That condition was met. Neither the setup pair nor the study ran. There are no direct matches for the corrected build. The [earlier 2,048-pair result](strength/RESULTS.md) applies only to the previous binary.

## Independent learners

The corrected executable also repeated the seven-checkpoint 512-policy schedule on all 16 tasks. All 8,192 initializations and 57,344 checkpoint records agreed with the optimized replication outside the timing fields. Process times ranged from 3.204 to 37.387 seconds. Peak physical footprint was 812.3 MB. These reused seeds test exact replay.

## Recorded executables

| Program | SHA-256 |
|---|---|
| Original | `6d337722ca2fff8c836c16b36482e2b8f4d8645054f6ffec1d280833c7953448` |
| Corrected | `6e37b7d09b9ac5e7c23fc1238f49d48197476e9c69238905f48fa7f3f93c01b5` |

The [diagnostic protocol](strength/POST_PLAN.md) gives the comparison commands. The [release replay test](tests/release_replay.py) accepts a fresh output path and the flag `--run`.
