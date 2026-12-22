# Scheduled PPO epochs

[What changed](PLAN.md) · [Results](RESULTS.md) · [Training code](../../../src/learners/runtime.hpp)
· [Primary fixed-epoch study](../QUALITY.md)

Use `--epochs` to choose the initial number of passes per rollout.
Add `--epoch-schedule 100000=2` to do two passes on rollouts that start
at or beyond decision 100,000. The number of decisions for each policy
is unchanged. This option changes the amount of PPO optimization and
can change the learned policy. Omitting the option keeps the original
behavior.

Use the M4 build from the repository root and the Python interpreter
with NumPy from [the reference tests](../ENVIRONMENTS.md). Set `P` to
its executable. The training driver needs only the Python standard
library. For PSTR samples use the existing power sampler from
`bench/head_to_head`. No power values are inferred if it is absent.

```bash
set -euo pipefail
make -j4 metalpuffer
B=bench/learners
E=$B/epochs
OUT=$(mktemp -d)
"$P" "$B/tests/epochs.py"
caffeinate -ims python3 "$E/study.py" "$OUT/pilot" --pilot --power
"$P" "$E/analyze.py" "$OUT/pilot" --pilot --json "$OUT/pilot.json"
caffeinate -ims python3 "$E/study.py" "$OUT/confirm" --power
"$P" "$E/analyze.py" "$OUT/confirm" --json "$OUT/confirm.json"
"$P" "$E/report.py" "$OUT/pilot.json" "$OUT/confirm.json" "$OUT/RESULTS.md"
```

For an audit without new training, pass `$B/raw/epochs-pilot` and
`$B/raw/epochs-confirm` as the two input directories for `analyze.py`.
Adding `--figures "$OUT"` to `report.py` also regenerates the SVG and
requires Matplotlib. The replay checks every submitted command, the
counts at each evaluation point, each paired seed, raw episode digests
and all non-clock fields shared with the solo controls. The script
records a missed statistical gate as a result. Timing, accounting,
prefix or consistency errors fail the audit.

## Repeated pairs

The [separate repeated study](REPEAT_PLAN.md) measures ten fresh
process pairs per task. It keeps two late passes for Memory and
KeyCorridor, and tests three passes for Obstructed Maze. The
[results](REPEAT.md) include all 30 groups and the individual
scheduled comparisons from the first round.

```bash
set -euo pipefail
OUT=$(mktemp -d)
E=bench/learners/epochs
python3 "$E/repeat.py" plan
caffeinate -ims python3 "$E/repeat.py" collect "$OUT/rounds" --power
"$P" "$E/repeat.py" audit "$OUT/rounds" "$OUT/REPEAT.md" --json "$OUT/rounds.json"
```

Pass `bench/learners/raw/epoch-repeat` as the input to `audit` to
check the original cohort. A missed milestone is reported independently
of the successful accounting and identity checks.
