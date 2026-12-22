# Initialization and state feature controls

[Pre-registered contrasts](PLAN.md) · [Results](RESULTS.md)
· [Registered recipes](../configs/confirm.json) · [Feature definitions](../ARCHITECTURE.md)

Some recipes begin with useful behavior and some include stateful
features. This experiment tests every combination of the listed
options on each affected task. Two maze combinations duplicate the
interaction defaults. See the [explicit zero-bias control](BIAS.md). All models start from the declared seed. Only normal
stochastic evaluation is used. All seven evaluations stay in the
launch-through-score measurement.

Use the Python interpreter in the [Farama environment](../ENVIRONMENTS.md)
for analysis, and set `P` to its path. Use a separate directory per run.
The [power sampler](../PLAN.md) is optional. From the repository root on
an otherwise idle base M4 run

```bash
set -euo pipefail
make -j4 metalpuffer
A=bench/learners/ablations
D=$(mktemp -d)
caffeinate -ims python3 "$A/collect.py" "$D/pilot" --pilot --power
"$P" "$A/audit.py" "$D/pilot" --pilot --json "$D/pilot.json"
caffeinate -ims python3 "$A/collect.py" "$D/study" --power
"$P" "$A/audit.py" "$D/study" --json "$D/study.json"
"$P" "$A/report.py" "$D/pilot.json" "$D/study.json" "$D/RESULTS.md"
```

To check the archives without training, use the two audit commands
with the directories `bench/learners/raw/ablation-pilot` and
`bench/learners/raw/ablation`, respectively. Then use the report command
and compare with the committed report. The two analysis JSON files
contain all per-configuration statistics, intervals and file hashes.
To also create a figure, add `--figures "$D"` to the report command in
a Python environment with Matplotlib.

Command generation is deterministic. To inspect all 512-learner commands
including the exact seeds, with no GPU work, run

```bash
PYTHONPATH=bench/learners/ablations python3 - <<'PY'
from collect import commands, key, schedule
import shlex

for t, m in schedule():
    print("#", key(t, m))
    for arm, flags in commands(t, m, False):
        if arm == "population":
            print(shlex.join(["./metalpuffer", *map(str, flags), "--jsonl", "-"]))
PY
```

## Zero-bias controls

See the [supplemental design](BIAS_PLAN.md) for the two maze comparisons.
Use the initial experiment’s archives for paired seeds and policies.
With the interpreter from the section above, run

```bash
A=bench/learners/ablations
D=$(mktemp -d)
"$P" "$A/bias_control.py" verify
caffeinate -ims python3 "$A/bias_control.py" collect "$D/pilot" --pilot --power
"$P" "$A/bias_control.py" audit "$D/pilot" "$D/pilot.json" --pilot
caffeinate -ims python3 "$A/bias_control.py" collect "$D/study" --power
"$P" "$A/bias_control.py" audit "$D/study" "$D/study.json"
"$P" "$A/bias_control.py" report "$D/pilot.json" "$D/study.json" "$D/BIAS.md"
```

For an archive-only check, skip both collections and pass the existing
`bench/learners/raw/bias-pilot` and `bench/learners/raw/bias`
directories to the corresponding audit commands. If regenerating the
original controls too, run those first and pass the relevant folder
to each verification and audit via `--original`.
