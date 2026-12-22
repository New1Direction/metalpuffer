# Measured MiniGrid builds

The archived runs identify local research commits. The public commits
below contain the engine inputs needed to reproduce their source hashes.
The [replication report](REPLICATION.md) lists the recorded source and
binary hashes. Compiler versions and build paths can change binary hashes.

| Run | Archived revision | Public engine inputs |
|---|---|---|
| Original | `80308ae` | [6c161f1](https://github.com/New1Direction/metalpuffer/commit/6c161f16f4ac09d928283d735e5f7ea74c256a4f) with the [clock patch](original-clock.patch) applied |
| Replication | `aaac438` | [cd7c985](https://github.com/New1Direction/metalpuffer/commit/cd7c98545e58ea02f652da3500307ecaca0e18a0) |

The patch removes six lines of extra timing instrumentation from the
original public trainer. The review branch also contains a later fix
for cached pose features during evolutionary search. The study trained
independent policies without search. Its timings belong to the builds
above.

From the repository root, extract both historical source trees into a
temporary directory without changing your checkout.

```bash
D=$(mktemp -d)
mkdir "$D/original" "$D/repeat"
git archive 6c161f16f4ac09d928283d735e5f7ea74c256a4f | tar -x -C "$D/original"
git archive cd7c98545e58ea02f652da3500307ecaca0e18a0 | tar -x -C "$D/repeat"
git -C "$D/original" apply --unidiff-zero "$PWD/bench/learners/experiments/original-clock.patch"
python3 bench/learners/experiments/check_sources.py "$D/original" "$D/repeat"
```

The [audit instructions](REPLICATION.md#provenance-and-reproduction)
work directly on the included records. To train a single example with
the measured replication sources, run `make -C "$D/repeat" metalpuffer`
on Apple silicon, print the command with
`python3 bench/learners/recipe.py memory` from the review checkout,
then execute the printed command inside `$D/repeat`.
