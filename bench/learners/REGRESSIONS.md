# Existing engine checks on the same M4

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

[Protocol](PERFORMANCE_PLAN.md#previous-native-benchmarks) · [Initial baseline](EVIDENCE.md#original-engine-baseline) · [Corrected binary](POST_PROFILE.md)

Compare [b97b089bbe](https://github.com/New1Direction/metalpuffer/tree/b97b089bbee59b11b5aac650b93e522a0a3711f9) and [the first feature binary](EVIDENCE.md#builds) (local ID `3d651f9492`) on the same 16 GB M4. Each pair uses adjacent launches and equal training seeds. Half of each workload ran the feature first. The isolated builds used for the source audit reproduced both shipping executable hashes. No timeout, crash, numerical failure or missing pair was recorded.

## Shipping FlashPPO

Seeds 274001–274048 per game. Rates are median millions of steps per second. The original checks use median total SPS and the printed median final return. The rate threshold is 98% of control. The final return threshold is no decrease. Both decisions use unrounded medians.

| Workload | Steps | Total M/s before | After | Change | 95% CI (%) | SPS | Final before | After | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Squared | 400,031,744 | 64.660 | 64.688 | +0.044% | [-0.224, 0.270] | pass | 0.9250 | 0.9250 | pass |
| Duel Arena | 300,023,808 | 70.639 | 69.910 | -1.032% | [-1.703, 0.565] | pass | 0.0420 | 0.0480 | pass |

The second table separates trained-policy throughput from total throughput. Duel includes both players in the total. The 95% intervals use 20,000 paired resamples of the ratio of median rates and the mean return difference. The last three columns compare paired printed returns. Uncertainty intervals do not override a miss.

| Workload | Trained M/s before | After | Mean return Δ | 95% CI | Higher | Equal | Lower |
|---|---:|---:|---:|---:|---:|---:|---:|
| Squared | 64.660 | 64.688 | 0.000104 | [-0.000167, 0.000396] | 17 | 16 | 15 |
| Duel Arena | 35.320 | 34.955 | 0.018708 | [-0.033187, 0.072854] | 28 | 0 | 20 |

Median Duel training Elo was 1,858.5 before and 1,774.5 after (-84.0). Each self-play run builds a separate opponent pool, so the two Elo values need not have the same playing-strength scale. This decline motivated a separate [direct comparison](strength/RESULTS.md) using fresh seeds, both seats and a common referee. These 48 shipping pairs remain the original regression sample.

## Duel Arena with fixed assignments

The adaptive trainer assigns CPU work by observed timing. The final return also averages the last 512 completed games in arrival order. To isolate those effects, the [separate diagnostic](../flash_regression/PLAN.md#reproducible-duel-diagnostic) transferred only device splits and worker assignments. It ran each direction on seeds 276001–276024 with 276000 reserved for setup. Instrumented times have no role in the table above.

The 48 comparisons covered 219,744 splits, 5,476,812 CPU chunks and 459,702,634 completed games. All 109,872 iterations agreed on training statistics outside the timing and order-dependent window fields, on Elo and on the complete unordered game records. Every native checkpoint and export matched byte for byte. Each pair agreed in the separate 1,024-game stochastic native evaluation.

Game arrival order changed in 109,872 iterations and the return window differed in 107,425. 46 of 48 final windows differed. Replaying either recorded order on both sides produced zero difference. This diagnostic isolates a source of variation. It cannot attribute each shipping difference to a particular cause.

## Upstream Breakout

Use the unchanged gpu-short training preset and the mean raw score over 1,024 independent CPU games per policy, seeds 275001–275030. Time runs through writing the compressed game file. Each row uses all 30 launches. Durations are medians in seconds unless marked worst.

| Build | Launch to exit | CPU judge | Launch to verified | Worst verified | Mean score | Above 700 |
|---|---:|---:|---:|---:|---:|---:|
| original | 0.379806 | 0.479661 | 0.871896 | 1.113252 | 855.14499 | 30/30 |
| feature | 0.384578 | 0.476380 | 0.861264 | 1.096432 | 855.14499 | 30/30 |

Median verified time changed by -1.22%. Mean score changed by +0.00000. Identical pairs out of 30 included 30 model exports, 30 compressed episode files and 30 raw means. Outside the timed runs, all 60 exports reproduced the measured episode bytes using the four-worker path and original evaluator.

Trainer-only throughput was 8.3748M before and 8.2666M after (-1.29%). The verified time combines training and CPU scoring. Differences in these component medians need not sum to the paired total.

## Reproduction

Use the [release procedure](PERFORMANCE_PLAN.md#previous-native-benchmarks)
with the earlier build. The additional [diagnostic](duel_control.py)
uses a separate schedule for this release.

```bash
set -euo pipefail
B=bench/learners
D=$(mktemp -d)
python3 "$B/duel_control.py" build "$D/control" --feature caefdb23243c48e57be3fd5efc6aec2ff6fc72ea
python3 "$B/duel_control.py" setup "$D/control"
python3 "$B/duel_control.py" run "$D/control"
python3 "$B/duel_control.py" audit "$D/control"
```
