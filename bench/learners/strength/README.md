# Reproduce the earlier direct Duel comparison

[Reason and design](PLAN.md) · [Direct matches](RESULTS.md) · [Original regression](../REGRESSIONS.md) · [Post-hoc training diagnostics](SIGNALS.md)

The training pair is the unit of uncertainty. Neither 81,920 games in
one seat nor both directions of play create more independent training
seeds. The original timed study kept every training log. The separate
follow-up saved each final checkpoint so the opponents can be played
again. Its times have no role in release performance claims.

This procedure is specific to the first release. The later adaptive
study was [cancelled before setup](POST_PLAN.md). The original
checkpoints, per-pair archives and console output are omitted. With a
full Git checkout, Python 3.13, NumPy 2.5.5 and tar, a new collection
can be audited on the CPU. The checks cover both build and game hashes,
the launch schedule and all checkpoints and match summaries.

Each of the 32 main ZIP files represents 64 adjacent training pairs.
The `plan.json` stores the build digests, task flags and assigned
orders. The `run.json` in each seed directory contains all four calls
and transcripts. The control checkpoint is `before.ckpt` and the feature
checkpoint is `after.ckpt`. In a recorded command, `$PAIR` is the
temporary folder holding these models and `$SHIPPING` is the root
of the isolated builds. `$ARENA` denotes the [evaluation shader](../../logs/h2h-b48/tools/gpu_duel_arena_eval.metal).

## Collect new records on the M4

Use a quiet machine. This is a multi-hour run. The code requests fresh
output files, with no automatic retry. The full study trains about
1.23 trillion two-player steps. Use the pinned Apple toolchain from
[the original measurements](../PLAN.md) and an active Python environment
as above. The first command builds both the shipping and instrumented
versions for the release audit. **Only the shipping binaries** take part
in direct play. Archive paths are separate from the earlier release pairs.

```bash
set -euo pipefail
B=bench/learners
A=$B/strength
D=$(mktemp -d)
W=$D/work
F=caefdb23243c48e57be3fd5efc6aec2ff6fc72ea
python "$B/duel_control.py" build "$W" --feature "$F"
python "$A/study.py" collect "$D/new" --work "$W" --pilot
python "$A/study.py" verify "$D/new" --evidence "$W/evidence" --pilot
caffeinate -ims python "$A/study.py" collect "$D/new" --work "$W"
python "$A/study.py" verify "$D/new" --evidence "$W/evidence" \
    --report "$D/direct.md" --csv "$D/direct.csv"
```

To re-evaluate one saved pair without retraining, use the same
`$W`. The setup pair uses 277000 and the study pairs use 277001–279048.

```bash
python "$A/study.py" replay "$D/new" --work "$W" --seed 277001
```

The game implementation is unchanged. The reference Metal file adds
two reported win/loss fields. The [existing tool](../../logs/h2h-b48/tools/h2h_eval.py)
invokes the original stochastic evaluator. The wrapper captures its
arguments, streams and return status. The final episode window can
depend on GPU completion order. A fresh playthrough therefore reports
the new score next to the archived one.
