# A gap in the Duel GPU profile

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

The first integrated check in a [clean checkout](EVIDENCE.md#builds)
failed in
`KernelProfileTests.test_self_play_profile_times_the_opponent_separately`.
Coverage was 51.9%, outside the required 80–101%. The process has a
300-second timeout and finished normally. The failure excerpt replaces
the checkout directory with `$ROOT`. No individual command timestamps
survived that failure, so its exact cause is uncertain. The unmodified
test passed 32 diagnostic repeats on
the same binary, with coverage from 89.9 to 93.5%. This was a flaky test.

The [original implementation](https://github.com/New1Direction/metalpuffer/blob/b97b089bbee59b11b5aac650b93e522a0a3711f9/src/ppo.mm)
measured the span from the start of a training command buffer to the
end of the last buffer. With the CPU share enabled the GPU can finish
its work and wait for a CPU gradient before the next buffer is committed.
The GPU profile charged **all** that time to command buffers. A slow CPU
worker can therefore cause the same failure with every kernel present.

## Controlled reproduction

Run 12 cycles of three modes with the exact test arguments, 8,192 slots,
16 steps, two minibatches, 20 iterations and three warmup iterations.
The slow worker is one CPU thread handling half of each minibatch. Use
the existing profiler and enable CPU share diagnostics in every mode.
For the correction, also print the split command intervals. Times are
per-iteration medians across processes. Each column is aggregated
separately.

| Mode | Before coverage | Misses | After elapsed span, ms | Between buffers, ms | GPU buffers, ms | Kernels, ms | Coverage of span | Coverage of buffers | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU only | 93.20% | 0/12 | 2.8277 | 0 | 2.8280 | 2.6480 | 93.44% | 93.45% | 0/12 |
| Default CPU share | 92.80% | 0/12 | 2.4543 | 0.0784 | 2.3720 | 2.2605 | 92.81% | 95.95% | 0/12 |
| Slow worker | 19.05% | 12/12 | 9.3292 | 7.3769 | 1.9155 | 1.8695 | 20.26% | 97.85% | 0/12 |

The [correction](../../src/kernel_profiler.hpp) retains every intermediate
buffer until completion and takes the union of the physical GPU intervals
inside the original window. All time inside a buffer counts, including
time without an encoder sample. The extra output reports the original
elapsed span, the gaps and the full-span coverage. Invalid timestamps
emit a warning and keep the full span. `MP_PROFILE_INTERVALS=1` prints
each contributing interval relative to the last buffer end. This is
an opt-in diagnostic under `MP_PROFILE_KERNELS=1`. The [trainer](../../src/ppo.mm)
continues to report full elapsed times and SPS. No training, evaluation
or benchmark timer uses the adjusted coverage.

An [independent calculation](tests/profile_gaps.py) partitioned each
of the 408 split windows at every measured timestamp. Summing the
segments with no buffer executing reproduced the printed mean gaps to
within 0.000001 ms. The GPU-only mode had zero gaps. The unchanged test
also passed 32 times on the corrected binary,
range 88.6–95.1%, median 93.4%. The 12/12 adversarial reproduction
and its resolution provide the evidence for the fix. The 32 ordinary
passes alone would have been ambiguous.

## Reproduce

```bash
set -euo pipefail
B=bench/learners
make -j4 metalpuffer
D=$(mktemp -d)
python3 -m unittest -v bench.test_instrumentation.KernelProfileTests.test_self_play_profile_times_the_opponent_separately
python3 "$B/tests/profile_gaps.py" --run "$D/windows.jsonl"
```

To reproduce the slow-worker error, keep the new test script and
build the trainer from the earlier revision in a separate checkout.
Run the script against that checkout with `--before`.

```bash
git worktree add --detach "$D/before" caefdb23243c48e57be3fd5efc6aec2ff6fc72ea
cp "$B/tests/profile_gaps.py" "$D/before/$B/tests/"
make -j4 -C "$D/before" metalpuffer
python3 "$D/before/$B/tests/profile_gaps.py" --run --before "$D/original.jsonl"
```

## Post-fix regression plan

Repeat the [original 126 paired launches](PERFORMANCE_PLAN.md#previous-native-benchmarks)
with the profiler disabled on both binaries. Use the original checkout
and the corrected feature, identical commands, order, seeds and gates.
Report this repetition separately, even if the result differs. These are
reused seeds. Retain the prior diagnostic and direct Duel comparisons
at their measured pins. Repeat the [16 population regression](CACHE_CHECK.md)
on the corrected binary and compare the 57,344 checkpoints to the existing
archived reference. No repeat contributes new independent quality pairs.

See the [measured outcome](POST_PROFILE.md), including the missed Duel return threshold.
