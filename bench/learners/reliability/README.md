# RedBlueDoors reliability study

[Predeclared protocol](PLAN.md) · [Protein development results](SCREEN.md)
· [Original 16-task measurements](../experiments/STABILITY.md)
· [How the native search works](../SEARCH.md)

## Mixed-parameter training

The native Protein driver assigns the two hidden widths to groups of
256. Each of the 512 policies has a separate learner seed, 16 training
worlds, policy, optimizer, hyperparameters and evaluation games. Slots
alternate in width. Each group runs all 16 combinations of learning rate
and entropy coefficient. The scalar options travel with the slot via
`--hyper-file`. Training is fully independent. The 32 launches rotate
seed assignments to cover the complete grid.

Use the full repository on an M4. Build the [power monitor](../PLAN.md)
for sensor readings. Use the [reference interpreter](../ENVIRONMENTS.md)
with NumPy for the analysis. From the project root set `P` to that
interpreter, then run

```bash
set -euo pipefail
make -j4 metalpuffer
R=bench/learners/reliability
OUT=$(mktemp -d)
D=$OUT/study
mkdir "$D"
caffeinate -ims python3 "$R/screen.py" collect "$D/pilot.jsonl.gz" --pilot --power
"$P" "$R/screen.py" audit "$D/pilot.jsonl.gz" --pilot --json "$OUT/pilot.json"
caffeinate -ims python3 "$R/screen.py" collect "$D/screen.jsonl.gz" --power
"$P" "$R/screen.py" audit "$D/screen.jsonl.gz" --json "$OUT/grid.json"
"$P" "$R/report.py" "$OUT/SCREEN.md" --grid "$OUT/pilot.json" "$OUT/grid.json"
```

The combined logs preserve all command arguments. `$GRID` is the
temporary CSV path. Each launch records the offset and file SHA-256.
Generate an individual CSV with the offset in that record, for example
`python3 "$R/screen.py" csv "$OUT/params.csv" --offset 0`. Add
`--pilot` to generate the pilot seeds. To recheck stored runs, point
`D` to `bench/learners/raw/reliability` and skip collection.

## Fresh paired comparison

The [choice file](../raw/reliability/choice.json) fixes the selection,
source and development archives. See [the separate results](RESULTS.md).
Continue with the same environment and output paths as above.

```bash
"$P" "$R/confirm.py" lock "$D"
caffeinate -ims python3 "$R/confirm.py" collect "$D" --power
"$P" "$R/confirm.py" audit "$D" --json "$OUT/results.json"
"$P" "$R/report.py" "$OUT/RESULTS.md" --confirmation "$OUT/results.json"
```

For an existing archive use only the audit and report commands.
The confirmation audit re-derives the selection from the mixed
sweep, verifies both archive digests, checks the pipeline source
and executable, and validates each new command and exposure count.
It computes the registered quality and reliability decisions even
when a candidate fails. Earlier results remain available unchanged.
