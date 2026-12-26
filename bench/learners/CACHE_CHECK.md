# A second generation of learners

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

## Reason for the check

An [independent review of the runtime](https://github.com/New1Direction/metalpuffer/commit/0f05d5107bfe01aefe15aa0f686343653c3f236a)
reported that evolving new hyperparameters on Empty 5 failed the
[standalone replay test](tests/search.py). The end of the NAVIX experiments on this branch
used the pre-fix version of the same code.

The [scheduler](../../src/learners/runtime.hpp) builds a table of
immutable observations on the first training dispatch of an arena.
The [evolution driver](../../src/learners/search.hpp) reuses the arena
and reinitializes all learner state between generations. Before the
correction, reinitialization also cleared the observations. The dispatch
counter still recorded the table as populated. That left zero inputs
for some models in a later generation. Generation one, ordinary
independent training, the independent search, halving and PBT never
call this reinitialization on an already used arena.

## Controls defined before reproducing the fault here

1. Compare generation zero and two later generations with fresh standalone
   processes using the same seeds and the exact hyperparameters from the
   `trial` rows, always disabling observation lookup in the standalone
   process. Use four learners per generation with 16 environments each,
   two PPO epochs, 2,381 decisions and 11 evaluation games each. Exercise
   projected FP16 MLPs on Empty 5 and Empty 16, a full FP32 object encoder
   with projection disabled on Empty 8 and the recurrent camera on Memory.
   Compare training counts, weights, evaluation digests, returns, success,
   gradient norm and entropy at every generation. Also compare the SHA-256
   of all 16 final snapshots, including optimizer, RNG and episode state.
2. Record the failure before applying the reviewed change. Move zeroing
   of the immutable input buffer to allocation, keeping the dispatch
   inside the training timer. Use the identical test and require all 48
   comparisons to agree. Keep the original search test in the full suite.
3. Check every registered 512-policy population against
   [the optimized replication](raw/replication), reusing its exact
   commands, seeds, 1M schedule and all seven evaluation marks. Compare
   the configuration, initializations and every non-clock policy field
   exactly. The four workloads that use observation caches have to be
   present. This is a regression check on the same seeds. It adds no
   independent pairs and replaces no measurement.

The separate [30-second follow-up](finish30/PLAN.md) may also affect
MultiRoom indexing. Apply the last comparison to the final build
including any retained kernel. Snapshot comparisons for the evolution
fix use the original and corrected cache revisions before any further
kernel changes.

## What failed and what changed

On the [pre-fix implementation](experiments/SOURCES.md)
the new test failed as expected. All 16 first-generation comparisons
agreed. All 32 later comparisons differed on weights, entropy and
gradient norm. In 30 cases the evaluation digest differed, in 21 the
success rate differed. All 16 final snapshot comparisons failed.

The [correction](https://github.com/New1Direction/metalpuffer/commit/0f05d5107bfe01aefe15aa0f686343653c3f236a)
moves one initialization from per-generation reset to allocation.
The table is still populated inside the first training interval.
All 48 policy comparisons and all 16 snapshot comparisons then agreed.
First-generation records matched across the two builds. For later
generations, each standalone process follows the hyperparameters
selected by its own search, since changed scores can change parent
selection.

## Release regression

[The first release build](EVIDENCE.md#builds)
includes the retained MultiRoom change and the cache fix. Its executable
SHA-256 was `54ff24571e05e5bfd4566bab1d62375be201c29b920e8526e88e4283c9df4acd`,
the same as the selected build in the [MultiRoom trial](finish30/RESULTS.md).
The 16 fresh population launches each
trained 512 policies through one million decisions with the original
epoch counts. The check compared 8,192 initializations and 57,344
checkpoints at seven marks, including all four cached workloads and
MultiRoom. Every configuration, initialization and non-clock policy
field agreed with the [optimized replication](experiments/REPLICATION.md).
The seeds were reused to test for drift.

## Reproduction

These commands run a negative control on the pre-fix engine in a
temporary checkout. The expected mismatch must have the specific
pattern checked by `--audit`. Any other failure invalidates the comparison.
The final command trains the 16 populations on the current build.

```bash
set -euo pipefail
D=$(mktemp -d)
B=bench/learners
git worktree add --detach "$D/before" cd7c98545e58ea02f652da3500307ecaca0e18a0
cp "$B/tests/evolution.py" "$D/before/$B/tests/"
cp "$B/validate.py" "$B/quality.py" "$B/meter.py" "$B/campaign.py" "$D/before/$B/"
(
    cd "$D/before"
    make -j4 metalpuffer
    if python3 "$B/tests/evolution.py" > "$D/before.jsonl"; then
        echo "Missing expected pre-fix failure" >&2
        exit 1
    fi
)
make -j4 metalpuffer
python3 "$B/tests/evolution.py" > "$D/after.jsonl"
python3 "$B/tests/evolution.py" --audit "$D/before.jsonl" "$D/after.jsonl"
python3 "$B/tests/release_replay.py" "$D/populations.jsonl.gz" --run
```
