# What happened in the earlier comparison?

The original [cross-platform study](../cross-platform/RESULTS.md) tested
different training workloads and different arithmetic. The previous RTX
and M4 jobs are historical controls. This audit kept the historical
PufferLib commit `64e45702080a4fd60873ba0fbd0de6f08a16520b` separate
even though the current default branch resolved to the same object.

## Can the old scores be reproduced?

Yes, at the precision that the archived evidence supports. We recovered
**all 120 final checkpoints** from the two archived sessions. Each source
checkpoint and evaluation record matched its original SHA-256 inventory.
The [index](raw/historical_control/inputs.json) gives both session names,
inventory hashes, original relative paths, policy hashes and prior results.
The [exports](raw/historical_control/final_exports.zip) are inference
inputs only. The PufferLib files are unchanged. The MetalPuffer files
were exported from the recorded checkpoints with the repository converter.

We played 1,024 new CPU games per checkpoint on the common Mac with
evaluation seed 900002, one per lane, using the historical 36,000-decision
limit. These are repeated evaluations of old weights under the original
seed. They supply no new training seeds or performance measurements.

| Earlier engine and arm | Training seeds | Games | Original mean | Rescored mean | Identical sums |
|---|---|---:|---:|---:|---:|
| M4 defaults | 101–130 | 30,720 | 83.771452 | 83.771452 | 30/30 |
| M4 tuned | 101–130 | 30,720 | 140.679069 | 140.679069 | 30/30 |
| RTX defaults | 101–130 | 30,720 | 815.667936 | 815.667936 | 30/30 |
| RTX tuned | 101–130 | 30,720 | 819.342969 | 819.342969 | 30/30 |

The [summary](raw/historical_control/rescored/summary.json) reconciles
[every checkpoint and all 122,880 games](raw/historical_control/rescored/).
The earlier executable printed nine significant digits. Rounding its
reported mean times 1,024 to the nearest integer recovers the total raw
points. The largest difference from a printed mean is about 0.0000005.
All recorded minima, maxima, total decisions, truncations and perfect-game
counts agree. All 61,440 M4 game records also agree lane by lane in score,
length and truncation. The earlier RTX data provide common-Mac aggregates
only. Their device-local comparisons use another host, so this audit makes
no lane-level claim for that group.

This control checks the evaluator and export pipeline. The earlier
[31 RTX diagnostics](raw/historical_control/cuda_parity.json) separately
show how a readout can be reproducible while training environments differ.
See the [arithmetic investigation](ENVIRONMENT_PARITY.md#arithmetic-in-the-historical-cuda-runs)
for the contraction and launch-angle controls, including negative results.

## Why did the older evaluator check fail?

The earlier stock GPU evaluation changed several things at once. The
[paired controls](../cross-platform/results/evaluator_check/native-20261216T174531Z-e526a24/report.json)
held the CPU network, draws and scoring procedure fixed and changed only
the environment. The new experiment repeated those controls with the
corrected Metal arithmetic. The two checkpoint hashes are recorded again
with their [paired game files](raw/metal/historical/).

| Historical policy | CPU reference | Stock Metal environment with CPU policy | Corrected Metal environment with CPU policy | Original full Metal evaluation |
|---|---:|---:|---:|---:|
| Trial 08 · MLP 256 × 7 | 15.4697 | 16.5054 | 15.4697 | 15.976 |
| Trial 10 · MinGRU 128 × 5 | 75.5510 | 77.0552 | 75.5510 | 75.162 |

Each replay used seed 900003 and 4,096 lanes. Every reference lane matched
its old outcome. **All 8,192 new pairs** agreed on score, decisions and
truncation and had no recorded state divergence. The previous environment
contribution was +1.036 and +1.504 points respectively. The remaining
historical differences of about −0.53 and −1.89 points combine GPU
network arithmetic, sampling and evaluation protocol. The new experiment
isolates the environment contribution. It cannot identify which part of
the earlier native evaluator produced the residual. The [new native
inference tests](RESULTS.md) address logits, recurrent state and action
selection separately.

## Reproduce from this branch

From `bench/head_to_head`, verify the archives with Python. To recompute
the historical CPU scores use a new output directory on the M4. No
original private run directory is needed.

```bash
python3 historical.py verify
bash build_eval.sh
caffeinate -ims python3 historical.py rescore --out "$PWD/work/old-finals"
python3 historical.py verify --out "$PWD/work/old-finals"
diff -u raw/historical_control/rescored/summary.json work/old-finals/summary.json
```

For the paired environment checks, run the Metal gate once and use its
result directory. The port requires the generated math table.

```bash
caffeinate -ims bash verify_parity.sh metal "$PWD/work/history-gate"
make -C ../.. metalpuffer
caffeinate -ims python3 replay_history.py "$PWD/work/history-gate" "$PWD/work/old-environment"
```

The two `archive-*` subcommands are provenance tools for the original
custodian. They locate the earlier source inventories. Neither operation
is needed to review or rerun these controls.
