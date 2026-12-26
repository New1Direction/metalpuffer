# Reproduce the additional timing pairs

[Protocol](PLAN.md) · [Recorded trials](RESULTS.md)

This experiment is separate from the [original workload](../experiments/SUSTAINED.md).
It tests a kernel change with **identical training** in MultiRoom.
KeyCorridor, Memory and Obstructed Maze use **different optimization
budgets**. The 512 policies still train for a million environment
decisions each. Keep the task and the number of PPO passes with every
throughput figure.

## Evidence

The paired logs, checkpoints and build directories are omitted. The
following procedure collects a new data set. Its CPU audit reconstructs
all four source trees, checks the geometry bound, compares tensor
hashes and calculates paired intervals. Use Python 3.13 with NumPy
2.5.5. Add Matplotlib 3.11.2 to regenerate the [figure](../charts/finish30.svg).

## Collect on an M4

Build `metalpuffer` in the main checkout first. Use a clean output
path on a quiet machine with the pinned reference toolchain. Prepare
the [optional power monitor](../EVIDENCE.md#power-sampling) before collecting. The
following uses the equivalent public reference tree. It builds four
isolated copies and leaves the checkout untouched.

```bash
set -euo pipefail
B=bench/learners
F=$B/finish30
D=$(mktemp -d)
W=$D/programs
R=$W/evidence
REV=0f05d5107bfe01aefe15aa0f686343653c3f236a
make -j4 metalpuffer
python "$F/room.py" build "$W" --revision "$REV"
python "$F/room.py" buffers "$W"
for n in 1 512; do
  caffeinate -ims python "$B/experiments/compare.py" run "$R/screen-$n.jsonl.gz" \
    ref="$W/ref" constant="$W/constant" window="$W/window" both="$W/both" \
    --cases multiroom --steps 131072 --repeats 8 --n "$n"
done
python "$F/room.py" select "$R"
caffeinate -ims python "$F/rounds.py" collect "$W" --power
python "$F/rounds.py" audit "$R" --json "$D/audit.json" --report "$D/study.md"
python "$F/plot.py" "$D/audit.json" "$D/charts" --png
```

The host header describes the collecting checkout. Each command runs
in the isolated working directory specified by its `tree` field. Resolve
that name against `plan.json` for the source and binary digests.
The screen can select a different arm on another machine. Record that
selection. A comparison error or failed command requires investigation.
A completed experiment can miss a quality or speed threshold. All
outcomes belong in the report.

To print a single copyable candidate command, select a block from 0
to 9. The single-policy controls exist for block 0 only. These commands
use the retained kernel in the release build. Use the full collection
procedure above to build the historical MultiRoom control.

```bash
python3 bench/learners/recipe.py multiroom --finish30-block 4
python3 bench/learners/recipe.py keycorridor --finish30-block 7
python3 bench/learners/recipe.py memory --finish30-block 0 --arm single --index 511
python3 bench/learners/recipe.py obstructedmaze --finish30-block 3
```

The scheduled workloads add one option to the corresponding registered
[population command](../recipe.py). On KeyCorridor use
`--epoch-schedule 249504=2`. On Memory and Obstructed Maze use
`--epoch-schedule 249504=3,500000=2`. Keep every checkpoint, including
the first change at 249,504, to recover the update boundaries.
