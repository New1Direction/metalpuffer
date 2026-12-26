# Supplemental NAVIX controls

[Plan](PLAN.md) · [Learning results](RESULTS.md) · [Sustained timing](SUSTAINED.md)
· [Original partial-view control](../navix_compare/RESULTS.md)

The full-board experiment changes the observation, architecture,
initialization and optimizer settings on both engines. It uses
the same [pinned NAVIX PPO source](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/agents/ppo.py).
The two programs get the same features, rewards and evaluation
games. The test compares shared-tape updates before either
implementation is timed. The separate timing experiment repeats the
original partial-view workload and stock NAVIX with fixed keys to
measure sustained performance.

Use the [isolated NAVIX installation](../navix_compare/README.md#reproduction),
including the build, pinned checkout, disabled wandb and CPU JAX settings.
From the repository root, use a new output directory per experiment.
The two bridge libraries are compiled by the same build script.

```bash
set -euo pipefail
B=bench/learners
A=$B/navix_compare
C=$B/controls
OUT=$(mktemp -d)
python "$A/verify.py" --objects > "$OUT/objects.jsonl"
python "$A/launch.py" objects-pilot "$OUT/pilot" --power
python "$A/analyze.py" "$OUT/pilot" --replay
python "$C/initial.py" "$OUT/initial"
python "$A/launch.py" objects "$OUT/study" --power
python "$A/analyze.py" "$OUT/study" --replay --json "$OUT/audit.json"
python "$C/report.py" "$OUT/audit.json" "$OUT/RESULTS.md" \
  --initial "$OUT/initial" --fixture "$OUT/objects.jsonl"
python "$C/thermal.py" run "$OUT/sustained" --power
python "$C/thermal.py" check "$OUT/sustained" "$OUT/SUSTAINED.md"
```

The original full exports are omitted. These commands generate new models,
scores and logs. For the paired studies below, [offline checks](README.md)
work directly on the episode records already on the base branch.

## 512 paired learners

This [larger study](POPULATION.md) uses the [same full-board PPO recipe](PLAN.md)
on new seeds. Read the [study design](POPULATION_PLAN.md) and check
[the lossless reduction in stored training logs](LOGS.md). The qualified
call still performs the original upstream PPO update for every learner.

Use the environment above. From the repository root on the base M4 run

```bash
set -euo pipefail
B=bench/learners
C=$B/controls
D=$(mktemp -d)
Q=$D/qualification
mkdir "$Q"
python "$C/xla_memory.py" "$Q/ordinary.json"
python "$C/xla_memory.py" "$Q/compact.json" --packed
python "$C/check_logs.py" "$Q/qualification.jsonl" --collect
python "$C/check_logs.py" "$Q/qualification.jsonl"
caffeinate -ims python "$C/population.py" "$D/pilot" --pilot --power --qualification "$Q"
python "$C/population_audit.py" "$D/pilot" --replay --json "$D/pilot.json" --qualification "$Q"
caffeinate -ims python "$C/population.py" "$D/confirm" --power --qualification "$Q"
python "$C/population_audit.py" "$D/confirm" --replay --json "$D/confirm.json" --qualification "$Q"
python "$C/population_report.py" "$D/confirm.json" "$D/POPULATION.md" --figures "$D"
```

Keep `Q` for the next step. These commands generate and check the
[logging qualification](LOGS.md) before any paired training.
The full replay needs fresh model exports. The optional chart uses
Matplotlib. Read the NPZ files with `allow_pickle=False`.

## Additional seed pairs

The [follow-up plan](FOLLOWUP_PLAN.md) uses the first matched
512-policy study solely for sample sizing and task selection.
[The resulting estimates](FOLLOWUP.md) use fresh pairs on the two
unresolved 1M tasks. With the same interpreter and the built CPU
bridges, run

```bash
set -euo pipefail
D=$(mktemp -d)
C=bench/learners/controls
: "${Q:?Use the qualification directory from the preceding step}"
python "$C/followup.py" size
caffeinate -ims python "$C/followup.py" collect "$D/followup" --power --qualification "$Q"
python "$C/followup.py" audit "$D/followup" "$D/FOLLOWUP.md" --json "$D/followup.json" --qualification "$Q"
```

The full audit replays all models and both control arms and can take tens
of minutes on the base M4. The [offline version](README.md#additional-seed-pairs)
uses the stored episodes without loading trained weights.
