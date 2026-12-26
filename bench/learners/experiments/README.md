# Kernel selection and validation

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

[Design](PLAN.md) · [Measurements and rejected variants](RESULTS.md)
· [Memory and input fixes](SAFETY.md) · [Engine walkthrough](../ARCHITECTURE.md)
· [Replication](REPLICATION.md) · [Capacity](CAPACITY.md)
· [Consecutive launches](SUSTAINED.md) · [Source hashes](SOURCES.md)

The original [learning study](../QUALITY.md) and [scaling
measurements](../PERFORMANCE.md) predate the changes below. Selection
used short runs on development seeds. The separate replication checks
the complete million-decision schedule with the same original seeds.
The capacity study uses new seeds and more learners. A [subsequent
kernel study](../finish30/RESULTS.md) covers the additional MultiRoom
specialization. [Cache checks](../CACHE_CHECK.md) include evolution and
the final 16-task population replay.

## What helped

* Avoiding empty blocks of the first matrix helped small, stateless
  MLPs with structured inputs. On Empty boards, reuse a pose's output
  only until the next weight update. An attempt to also cache the
  categorical probabilities reduced throughput.
* Splitting the MLP replay across time rows helped wider populations.
  Simultaneous independent rows would lose chronological carry on
  recurrent policies. The Memory path uses separate SIMD groups across
  trajectories, each scanning time in order. A verified table of camera
  readings helps on the four possible Memory boards.
* The best layout depended on precision and occupancy. Interleaving
  16 FP32 inputs helped dense batches, while the same change hurt
  several FP16 workloads. The padded width and fused gradient paths
  also need occupancy guards. Adding a scalar lookup for object
  descriptors hurt FP32 DoorKey by 4.24%. It is disabled there.

All 113 trial archives cover 87 alternative source
trees plus the control. These hold 846 profiling launches and 6,792
timed launches. Shared controls enter more than one comparison. Of
529 workload and variant comparisons (4,244 timed pairs), 297 met the
screen and 232 did not. The non-clock policy record checks reported
zero drift. This selection process uses repeated workloads. A screen
is a development decision and provides no independent quality evidence.
Earlier failures including a compilation error and a test fixture
failure remain in the [initial experiments](../EXPERIMENTS.md) and
[environment checks](../ENVIRONMENTS.md).

The [trial commands](RESULTS.md#reproduction) recreate the builds and
the timing order. The 113 trial archives are omitted. To check just the
source of all 88 configurations on a CPU, use a checkout with history
and Python 3.13 with NumPy. The check reconstructs the [control](trial-base.patch)
and the dependent patches in temporary directories. It checks a
[fingerprint per configuration](source_checksums.json) derived from
the trial manifests. The binary and timings are excluded.

```bash
python3 bench/learners/experiments/rebuild.py
```

## Additional numerical checks

The equivalence cases cover 46 settings,
including each task recipe. All 230 pairs of complete training snapshots
agreed, as did the 460 pairs of metrics and 138 gradient, actor and
score buffers. The dispatch boundary cases
include 4,178 learner triples across 24 settings. They compare an
earlier reference, the new build with tensor capture and the new build
without it. Every triple agreed on both policy records and the entire
saved state. The 72 pairs of tensor files also matched.

The FP32 layout check isolates a single change.
All 3,072 policies and 48 sample-major tensor files agreed with the
build from before interleaving. Both it and the intermediate dispatch
check were run during development.
These comparisons use hashes of **complete snapshots**
and diagnostic arrays. They complement the independent
[FP64 tests and perturbations](../ARCHITECTURE.md#diagnostics).

For new comparisons against the current build on an Apple GPU, prepare
the frozen controls from Git. These diagnostics read Metal shaders at
runtime from each corresponding working directory.

```bash
set -euo pipefail
B=bench/learners
X=$B/experiments
D=$(mktemp -d)
make -j4 metalpuffer
old="$D/control"
layout="$D/layout"
for tree in "$old" "$layout"; do
    mkdir "$tree"
    git archive 6c161f16f4ac09d928283d735e5f7ea74c256a4f Makefile src envs shaders | tar xf - -C "$tree"
done
git -C "$layout" apply --unidiff-zero "$PWD/$X/before-layout.patch"
make -C "$old" -j4 metalpuffer
make -C "$layout" -j4 metalpuffer
python "$X/equivalence.py" "$D/equivalence.jsonl.gz" --reference "$old"
python "$X/boundaries.py" "$D/boundaries.jsonl.gz" --reference "$old"
python "$X/lanes.py" "$D/lanes.jsonl.gz" --reference "$layout"
```

The archival comparisons are deliberately limited in scope. Use the
[external action replay](../GAMES.md) for game fidelity and the
[CPU controller](../PRECISION.md) for an independent inference check.
A separate [epoch study](../epochs/README.md) changes the number of
optimizer passes. Its results stay outside this implementation-only
comparison.
