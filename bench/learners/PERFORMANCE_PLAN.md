# Scaling and release checks

These are separate from the registered learning-quality experiment.
Use the exact [confirmation recipes](configs/confirm.json) and seven
evaluation marks for all standard training timings. Include each partial
rollout and all PPO epochs. No counting padding, passive resets or
extra optimizer passes as decisions. Run serially on the same M4.

## Independent training

Run [release.py](release.py) on the six primary tasks at every power
of two from 1 to 1,024, with 16 lanes per learner. Use three different
seed prefixes starting at 3,001,001 + task index × 5,000 + repeat × 1,024.
Within a repeat, increasing the population preserves every earlier
learner. Validate every repeated per-learner row at all seven checkpoints
including weight and episode digests. This is an additional check of
population-size invariance. The 512 fresh one-policy processes per task
in [the quality study](PLAN.md) remain the primary controls.

Each count has three modes. Training runs full PPO to 1M and 100
evaluation episodes per policy at each checkpoint. Environment-only
uses random legal actions and actual game transitions. Inference-only
uses fixed, already encoded observations, producing policy heads.
Neither control performs updates or evaluation. Report these controls
in their own units. Do not add or multiply their rates to estimate
training speed. Draw a fixed permutation of all modes and counts for
each repeat. Report medians and ranges. Do not use the best run.

For Empty-8x8 also compare the pose projection, cached features only
and ordinary direct execution. Include an independent two-layer
64-unit direct versus projection comparison, a single-pass control
and an FP32 control. Keep the same decision and evaluation schedules.
Require exact agreement between execution variants of the same recipe.
These controls do not enter the locked quality gates.

For thermal behavior run 50 consecutive Empty-8x8 populations and 20
FourRooms populations with 512 learners and 1M decisions per learner.
Record the full series. Compare the first ten with the last ten and
report the change between the first five and last five of those final
ten. Report the actual elapsed conditioning interval, PSTR thermal
flags and throughput drift. Avoid claiming thermal equilibrium from the
elapsed time alone. Counts, orders and seeds are fixed by
[the generator](release.py).

Measure runtime compilation and setup on every fresh process. The
timers include all command buffer completions. The OS driver caches are
uncontrolled. There is no assertion of an empty system shader cache.
PSTR is the local system sensor only. Integrate within measured
intervals as in the quality protocol. Report CPU RSS and the unified
memory footprint separately. Give the planned and measured values.
The 8 GB engineering target is in decimal bytes. For profiles, isolate
each stage in a separate command buffer over 8,192 decisions per learner.
Exclude profiles from headline rates.

```bash
D=$(mktemp -d)
B=bench/learners
python3 "$B/release.py" scale "$D/scale" --tasks 1 3 4 5 8 6 --power
python3 "$B/release.py" paths "$D/paths" --power
python3 "$B/release.py" sustained "$D/sustained" --tasks 1 4 --power
python3 "$B/release.py" profile "$D/profile" --tasks 1 3 4 5 8 6 10 15 --power
python3 "$B/scaling.py" "$D"/*/*.jsonl.gz --json "$D/performance.json"
python3 "$B/figures.py" "$D/charts" --scaling "$D/performance.json"
```

Build the existing sensor executable as shown in [the setup](EVIDENCE.md#power-sampling).
For a release archive, retain all files, including reported failures.
The [component experiments](probes) test CPU and GPU projections,
layout and compact storage separately from these rates.

## Previous native benchmarks

The [original release design](PLAN.md) specifies fresh adjacent pairs.
Retain each training log, export and episode file. Analyze Flash with
the existing median and paired intervals in
[the original audit](../flash_regression/audit.py). Investigate
median throughput losses above 2%, return changes and Breakout byte
differences. Check original and candidate clocks separately.

Duel's last 512 completed games can change with atomic completion
order. Run the **additional**, bidirectional, fixed-assignment
[diagnostic](../flash_regression/PLAN.md) on 24 new seeds 276001–276024
with 276000 for setup. This uses the same harness and strict checks,
changing the two source pins and offsetting the diagnostic seeds.
Both directions have to reproduce all updates, final checkpoints,
unordered game outcomes and stochastic native evaluation. Report
shipping behavior regardless of the diagnostic result.

The two rounds of 126 pairs used [different feature binaries](EVIDENCE.md#builds).
Choose one revision per fresh directory. The commands here default to the
[corrected release](POST_PROFILE.md). For the [first comparison](REGRESSIONS.md)
set `FEATURE=caefdb23243c48e57be3fd5efc6aec2ff6fc72ea` instead. Keep launches serial.
The fixed assignments have separate instructions for the [first](REGRESSIONS.md#reproduction)
and [second](strength/POST_PLAN.md#reproducing-the-fixed-assignments) rounds.

```bash
set -euo pipefail
FEATURE=4c8cc820d72ba9fa07822d323985ab2cd5c8f81c
D=$(mktemp -d)
B=bench/learners
mkdir "$D/original"
git archive b97b089bbee59b11b5aac650b93e522a0a3711f9 Makefile src shaders envs examples runtime | tar -xf - -C "$D/original"
make -C "$D/original" -j4 metalpuffer
git worktree add --detach "$D/feature" "$FEATURE"
cp "$B/legacy.py" "$B/legacy_audit.py" "$D/feature/$B/"
(
    cd "$D/feature"
    make -j4 metalpuffer
    make examples
    bash bench/head_to_head/build_eval.sh
    bash bench/learning/build_queue.sh
    caffeinate -ims python3 "$B/legacy.py" paired "$D/pairs" --old "$D/original"
    python3 "$B/legacy_audit.py" "$D/pairs.zip" --pack "$D/pairs" --json "$D/pairs.json" --crosscheck "$D/paired-crosscheck.jsonl"
)
```

## Timing instrumentation amendment before the second full scale pass

The first complete scaling pass at `dfe95f7`
completed all 594 commands. Its auditor at `0f84047` rejected
`scale-dynamicobstacles-train-release-128-2` on the wall-time bound.
The external interval used macOS CLOCK_MONOTONIC and measured
6.287456 s. The program used C++ steady_clock and measured 6.287494 s.
The first duration was smaller by 37.625 µs. The sum of seven
CLOCK_MONOTONIC training windows differed from the corresponding
steady_clock training sum by −10.584 ms. The difference varied with
interval length, with a negative sign in all seven windows. A fixed
tolerance on the two durations would obscure this problem.

Preserve every original record. Keep the original training, verification,
launch and power timing definitions. Before collecting the second pass,
add an outer pair of unadjusted timestamps around the original launch
and exit boundaries using Python perf_counter_ns (mach_absolute_time
on this machine). Require strict containment of native steady-clock
durations within that bracket, and of all native monotonic timestamps
within the original monotonic launch-to-exit pair. Report primary launch
times as measured before. Do not replace a measurement with a duration
from a different clock. Use the second full 594-command scale pass for
the release chart irrespective of its performance. Compare all policy
records with the first pass and report both. No single-cell replacement.
The additional bracket also applies to path and sustained runs.
The earlier profiles and the locked quality study retain their original
audit. The strict quality report was byte-identical after this change.
