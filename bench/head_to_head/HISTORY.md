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
network arithmetic, sampling and evaluation protocol. The [new native inference tests](RESULTS.md)
address logits, recurrent state and action selection separately.
The additional controls below investigate the two historical residuals.

## Rebuilding and separating the earlier GPU evaluation

The [follow-up specification](tests/HISTORICAL_EVAL.md) was fixed after
the environment investigation. All results below use the two old policies
and their **old stock Metal environment**. This port failed the present
parity requirements. The contrasts are diagnostic only.

We rebuilt MetalPuffer at the exact earlier commit `8f293a9`. Its
SHA-256 matched [the 2026-12-16 executable](../cross-platform/results/evaluator_check/20261216T145025Z-8f293a9/report.json).
Both stochastic calls reproduced the original means, lengths and extrema
at the printed precision. A [separate observer](native/legacy_eval.inc)
read the actual GPU rollout logits and episode buffer. For each completed
game its accumulated reward, length and frame count had to agree with
the unchanged Metal terminal records. The observer reproduced both stock
readouts. The first 64 games in each sequential block matched the
corresponding lanes in the larger first-game block, including a running
fingerprint of the actions and states. [Inputs, command lines, logs and every scored lane](raw/historical_control/protocol/)
are preserved.

| Condition in order | MLP 256 × 7 | Change | MinGRU 128 × 5 | Change |
|---|---:|---:|---:|---:|
| Original GPU evaluation, 64 lanes, first 12,800 games | 15.9760 | — | 75.1623 | — |
| Same run, first 200 games in each lane | 15.9877 | +0.0116 | 75.1481 | −0.0142 |
| GPU, first game in each of 4,096 lanes | 16.2678 | +0.2802 | 75.9727 | +0.8245 |
| Same GPU, held-out initial launch RNG | 16.3210 | +0.0532 | 75.8220 | −0.1506 |
| GPU logits, evaluation sampler and common draws | 16.5103 | +0.1892 | 76.7510 | +0.9290 |
| Archived CPU logits, same sampler and draws | 16.5054 | −0.0049 | 77.0552 | +0.3042 |

The first row uses the observed integer point totals. The published
executable displays only three decimals. Each change subtracts the
previous row at full precision. Replacing completion order with a fixed
number of episodes per lane changed both means by under 0.015 point.
The larger changes accompanied the change in episode population and
the move to common draws. The first-game comparison also changes batch
size, lane population and game history. The sampling contrast changes
both the RNG and the arithmetic used to turn logits into an action.

With launch state, episode rule and draws held fixed, switching from
native GPU logits to archived CPU logits changed **56/4,096 MLP scores**
and **285/4,096 MinGRU scores**. Score, steps and truncation together
matched on 4,032 and 3,804 lanes respectively. The last contrast includes
any differences in policy arithmetic and input handling between the
two paths. It cannot be read as a pure effect of FP16 precision.

### Why first games and later games may differ

An episode can end on frame 1, 2 or 3 of an agent decision. The remaining
frames execute in the new game, so the next policy call can see a game
already one or two frames in. In the first 200 games per lane we observed
the following means, grouped by frames already played before the first
policy call in that game.

| Frames already played | MLP games | MLP mean | MinGRU games | MinGRU mean |
|---:|---:|---:|---:|---:|
| 0 | 4,592 | 16.4691 | 4,232 | 75.6798 |
| 1 | 4,246 | 15.9623 | 4,243 | 75.9029 |
| 2 | 3,962 | 15.4568 | 4,325 | 73.8874 |

These are descriptive groups, conditional on how the previous game ended.
The sequence of contrasts accounts arithmetically for the residual on
these fixed samples. Its ordering matters. It neither identifies a unique
causal decomposition nor overturns the historical failure. The present
experiment uses a common start and one episode per held-out lane.

To reproduce this [historical test](legacy_eval.py) on the M4, run these
commands from `bench/head_to_head`. The script unpacks the old Git tree
into a fresh, disposable directory and verifies the two checkpoint hashes.
Do not substitute these stock policies or this environment in the main study.

```bash
python3 legacy_eval.py build --src "$PWD/work/historical-engine"
caffeinate -ims python3 legacy_eval.py run --src "$PWD/work/historical-engine" \
    --out "$PWD/work/history-probe"
python3 legacy_eval.py verify --out "$PWD/work/history-probe"
```

Use `python3 legacy_eval.py verify` without an output path for the
[stored contrasts](raw/historical_control/protocol/summary.json).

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
