# Upstream Breakout on the base Apple M4

[Run a policy](#run-a-policy) · [Every held-out launch](heldout.csv) ·
[Rebuild measurements](first_launch/observations.csv) · [Audit the study](#audit-the-study)

The selected one-layer MinGRU policy averaged **853.39 raw points** over
30 fresh training seeds. Every policy averaged at least 700 in 1,024
independent CPU games. Fresh processes on a previously used build took
**0.894 s median, 0.961 s worst** from launching the trainer through
scoring. **All ten first launches after rebuilding exceeded one second.**
These results come from one M4 Mac mini with 10 GPU cores and 16 GB of
unified memory. There is no new CUDA result.

The [118-input Metal plugin](../../examples/puffer_breakout.metal) targets
[PufferLib 5.0 at 64e4570](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b).
The [built-in FlashPPO test](../BREAKOUT_UNDER_1S.md) uses a different game,
return scale and clock. The [earlier comparison](../head_to_head/RESULTS.md)
retains the old plugin's failed replay and the missing RTX data.

## Run a policy

Use a full Git checkout on Apple Silicon with Xcode Command Line Tools
and Python 3.10 or newer. Run from the repository root. No archived models
or research download are needed. Each output directory must be new.

```bash
make -j4 metalpuffer
bash bench/head_to_head/build_eval.sh
bash bench/learning/build_queue.sh
out=$(mktemp -d "${TMPDIR:-/tmp}/breakout.XXXXXXXX")
python3 bench/learning/run_one.py 42 "$out/short" --preset gpu-short
```

Read `result.json` for clocks, hashes, truncation counts and final score.
The folder includes the command, native checkpoint, exported weights,
trainer output, per-iteration JSONL and all games. To compare the queued
evaluator with the original four-worker schedule and unsplit C scorer,
run the following commands in the same shell. These checks are separate
from the launch measurement.

```bash
python3 bench/head_to_head/evaluate.py --policy "mpw:$out/short/net.mpw" \
  --hidden 32 --layers 1 --episodes 1024 --seed 7000042 --crosscheck \
  --out "$out/reference.csv.gz"
cmp "$out/short/episodes.csv.gz" "$out/reference.csv.gz"
```

## Training

The [runner](run_one.py) trains from scratch with 512 environments, a
32-decision horizon, one 32-wide MinGRU layer, FP16 and four Muon/PPO
updates per rollout. One decision advances one agent by up to three game
frames. The `gpu-short` default runs 172 rollouts and 688 updates. The
`gpu` and `gpu-long` presets run 213 and 320 rollouts. All three disable
CPU gradient work. The 213-rollout `hybrid` preset enables adaptive CPU
co-training. All presets score the final export on CPU.

The optional `--muon-input-gains` flag scales the encoder update for
successive groups of input columns. The short preset uses
`1x16,1x1,1x16,1x4,1x192,1x96,4x1,108x0.25`. This leaves observations,
game physics and scoring unchanged. Unit gains remain the engine default.
Other groupings tested on Snake and PointMass hurt performance. The
archive records the full search, failures and transfer experiments.

## Held-out measurements

| Metric | Short, paired | GPU control, paired | Short, consecutive |
|---|---:|---:|---:|
| Training seeds | 263201–263230 | 263201–263230 | 263301–263310 |
| Decisions per launch | 2,818,048 | 3,489,792 | 2,818,048 |
| Median training rate, M decisions/s | 7.91 | 7.92 | 7.93 |
| Median native log, s | 0.356 | 0.441 | 0.355 |
| Median launch through trainer exit, s | 0.398 | 0.485 | 0.399 |
| Median launch through CPU verification, s | **0.894** | 0.975 | **0.878** |
| Maximum through verification, s | 0.961 | 1.039 | 0.945 |
| Under one second | 30/30 | 24/30 | 10/10 |
| Final mean / lowest policy | 853.39 / 731.03 | 850.50 / 749.30 | 839.11 / 737.18 |
| Policies scoring at least 700 | 30/30 | 30/30 | 10/10 |
| Truncated games included | 39 | 51 | 14 |

![Held-out verified time and raw CPU score for every seed](charts/verified.svg)

The shorter schedule saved 82.6 ms on average in the paired block (95%
bootstrap interval 66.8–98.9 ms). The mean score difference was +2.89
[−10.11, +15.17]. Success in 30/30 leaves a Wilson 95% interval of
88.6–100% for the underlying success rate. Earlier schedules missed
score and timing targets. An additional standalone run took 1.020 s
despite matching the original policy and episode records exactly.

The parent clock starts just before spawning the trainer. It includes
initialization, training, saving weights, process exit, the CPU evaluator
and writing the episode file. The build and Python wrapper setup precede
that clock. Each launch sets `MP_NO_PSO_CACHE=1`. OS caches are uncontrolled.
These are fixed-budget final evaluations. No earlier checkpoint is selected.

The [CPU scorer](../head_to_head/evaluate.py) uses seed 7,000,000 plus
the training seed, zero initial recurrent state and one episode per lane.
It samples actions with the [frozen protocol](../head_to_head/BENCHMARK_PLAN.md).
The [queue](queue.c) assigns groups of four lanes to ten workers with
unchanged global stream IDs. The final score averages all 1,024 raw scores,
including the points reached by any lane capped at 36,000 decisions. PPO
clips its training rewards. The evaluator uses raw game points up to 864.

## First launch after rebuilding

Each of ten independently built copies ran twice on the same seed,
264001–264010. The builds themselves are outside both clocks. Native
checkpoints, MPW exports and game records matched across each pair.

| Through CPU verification | First launch | Second launch |
|---|---:|---:|
| Median | **1.310 s** | **0.898 s** |
| Range | 1.218–3.036 s | 0.854–0.977 s |
| Under one second | **0/10** | **10/10** |
| Mean final score | 850.89 | 850.89 |

![First and second invocations of ten builds](first_launch/launch.svg)

The median paired penalty was 401 ms. The native training log accounted
for about 2 ms of that difference. Both startup and CPU verification cost
more on first use. A separate example on a clean checkout took 3.404 s.
The [table](first_launch/observations.csv) also includes three instrumented
pairs, kept separate from the ten unmodified builds.

## Correctness and limitations

The plugin now matches upstream collision ordering and contact arithmetic
without a runtime lookup table. On each of three Metal paths, the frozen
[parity test](../head_to_head/configs/parity.json) covered 30,035,968
transitions with zero state drift and zero discrete or tolerance failures.
FP32 observations matched exactly. Maximum FP16 storage error was
2.98 × 10⁻⁸. The numerical checks depend on the recorded host and compiler.

A bounded MinGRU tanh removed a reproduced failure on finite inputs.
The probe saw 10,868 nonfinite outputs on 63,488 finite half inputs before
the change and zero afterward. One high-rate stress run after the change
still hit a nonfinite gradient on seed 252009. Its cause is unresolved.
The archived report preserves that run and the later stress checks.
No held-out run in the table above reported a NaN.

The [FlashPPO controls](../flash_regression/README.md) cover Squared and
Duel Arena. The original 24-pair Duel median fell from 0.056 to 0.030.
The study retains that failure and all subsequent diagnostics.

```bash
bash bench/learning/build_gate.sh
python3 bench/learning/gate.py "$out/parity"
bash bench/learning/activation.sh
python3 bench/learning/check_math.py
bash bench/learning/fit_math.sh
```

## Audit the study

The lightweight checks use only the tables here. The full
[research archive](https://github.com/New1Direction/metalpuffer/releases/tag/breakout-m4-study-1152c7c)
contains the original 59 commits, protocols, attempts, logs, policies,
game records and independent analyses. Download the **Git bundle** to
restore the research commit. GitHub's automatic source archives are the
public base commit. The helper verifies the SHA-256 and restores a
separate checkout. It leaves the current branch and worktree alone.
Supply the bundle as a second argument to use an existing download.

```bash
python3 bench/learning/check_results.py
python3 bench/learning/test_release.py
scratch=$(mktemp -d "${TMPDIR:-/tmp}/breakout-study.XXXXXXXX")
bash bench/learning/restore_study.sh "$scratch/study"
python3 bench/learning/check_results.py --study "$scratch/study"
(
  cd "$scratch/study"
  python3 bench/learning/verify.py
  python3 bench/learning/independent.py
  python3 bench/learning/independent_short.py
  python3 bench/learning/test_study.py
)
```

In the restored checkout, open `bench/learning/RESULTS.md` for all outcomes
and `bench/learning/REPRODUCE.md` for the original commands. The standalone
runner here defaults to `gpu-short`. The historical runner defaults to
`hybrid`. Use explicit presets when comparing. The checker reconciles all
four command lines, the pinned engine and evaluator trees, and the
published tables with the restored archive.

For an integrated M4 check on a clean checkout, run the commands below.
The optional second argument to the first script adds a byte comparison
with the archived seed 42 policy and checks all 1,024 episode records.
Omit that argument on another machine to check the current scorers
against one another without requiring the same compiler and GPU output.

```bash
bash bench/learning/check_m4.sh "$scratch/m4" "$scratch/study"
bash bench/head_to_head/tests/check_repository.sh
```
