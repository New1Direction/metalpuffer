# Which M4 results can be checked here?

**The additional raw data is not included.** This branch adds code,
protocols, aggregate results and figures. It adds no raw game files,
training logs, model weights, optimizer snapshots or per-run archives.
The data already on the main branch is unchanged. The full collection
remains local. A checksum can identify that collection but cannot
replace the measurements or establish that a result is correct.

The [M4 report](M4_RESULTS.md) distinguishes the original quality study,
repeated timing runs and follow-up studies. The [corrected release check](POST_PROFILE.md)
records a missed Duel return threshold. All 96 comparisons with fixed
work assignments matched on the specified outcomes, including model
bytes. The owner cancelled the proposed 2,048-pair direct comparison
before setup. The [completed matches](strength/RESULTS.md) used an
earlier binary and do not establish the corrected build's strength.

## Offline checks

Use a full Git checkout with Python 3.13 and NumPy 2.5.5. Run commands
from the repository root. These checks need no GPU. They do not train
policies or open a window.

```bash
set -euo pipefail
B=bench/learners
D=$(mktemp -d)
python3 "$B/tests/statistics_checks.py"
python3 "$B/tests/recipes.py"
python3 "$B/experiments/rebuild.py"
python3 "$B/audit.py" --strict --json "$D/confirm.json"
python3 "$B/tables.py" "$D/confirm.json" "$D/QUALITY.md"
cmp "$D/QUALITY.md" "$B/QUALITY.md"
python3 "$B/audit.py" --strict --data "$B/raw/replication" --json "$D/repeat.json"
python3 "$B/experiments/replicate.py" "$D/confirm.json" "$D/repeat.json" "$D/REPLICATION.md"
cmp "$D/REPLICATION.md" "$B/experiments/REPLICATION.md"
python3 "$B/controls/check_population.py"
python3 "$B/controls/check_followup.py"
```

The two quality reports cover the same 8,192 seed pairs. The 57,344
checkpoint comparisons per study test both learning and independence.
The reports check weight and game digests. They cannot recover full
model state. Both [full-board CPU JAX comparisons](controls/README.md)
can be checked using the saved episodes. See the separate instructions
for [scaling](experiments/CAPACITY.md#check-the-archived-runs),
[ablations](ablations/README.md), [late epochs](epochs/README.md) and
[RedBlueDoors](reliability/README.md).

The recipe test compares 8,240 commands directly to included records.
It checks the ordered digest of 2,168 follow-up commands. The variant
check reconstructs 88 source trees and checks their fingerprints.
Those two digest checks cover commands and source only. They cannot
recompute timings. For the additional experiments we include the
tables and methods, including misses. New measurements can differ.

## Builds

Use the following revisions with Git. Earlier development IDs in
the engineering log and protocols are local identifiers. The
[historical source check](experiments/SOURCES.md) compares the
source manifests of the two primary studies to every task record.

| Use | Source available in this history |
|---|---|
| Original engine before independent MiniGrid | `b97b089bbee59b11b5aac650b93e522a0a3711f9` |
| Initial independent learner study | `6c161f16f4ac09d928283d735e5f7ea74c256a4f` plus [the timing patch](experiments/original-clock.patch) |
| Replication and sustained timing | `cd7c98545e58ea02f652da3500307ecaca0e18a0` |
| MultiRoom control with corrected observation cache | `0f05d5107bfe01aefe15aa0f686343653c3f236a` |
| Initial release and completed Duel study | `caefdb23243c48e57be3fd5efc6aec2ff6fc72ea` |
| Corrected release and 96 fixed assignments | `4c8cc820d72ba9fa07822d323985ab2cd5c8f81c` |

The last two revisions rebuilt to the exact measured executable
digests on this M4. Their respective SHA-256 values were
`54ff24571e05e5bfd4566bab1d62375be201c29b920e8526e88e4283c9df4acd`
and `6e37b7d09b9ac5e7c23fc1238f49d48197476e9c69238905f48fa7f3f93c01b5`.
The [unmodified original](POST_PROFILE.md#recorded-executables) is
common to both. Runtime shaders also matter. The build comparison
uses the same engine sources and shaders, keeping the additional
`make demo` target from main. The [profiler test](PROFILE.md) explains
the intermittent coverage failure, the controlled reproduction and
the correction. The trainer's elapsed-time definition stays unchanged.

The SHA-256 of the omitted local 1,594-file research inventory is
`b2452b7f2727d595ad0c2f7753f26fe05e875adea651dcd34eb1833f8c4e2e91`.
That inventory hashes files under the experimental `raw/` directory
in sorted path order, including studies that already have reduced
versions on main. It describes that particular local archive.

## Original engine baseline

The base M4 used macOS 26.5.1 (25F80), Apple Clang 21.0.0, AC power
and the default build (C++20, `-O3`, ARC, exceptions disabled, runtime
Metal shaders). There was no OS thermal warning at the start. Before
any engine edits, 30 upstream Breakout gpu-short launches averaged
853.39453125, with 30/30 above 700 and a median 0.902522 seconds
through CPU verification. The first ten runs on each FlashPPO task
had median total throughput of 65.836M/s on Squared and 68.969M/s
on Duel Arena, with median printed returns of 0.925 and 0.0185.
These are separate from the [paired release comparison](PERFORMANCE_PLAN.md#previous-native-benchmarks).

```bash
set -euo pipefail
D=$(mktemp -d)
git worktree add --detach "$D/before" b97b089bbee59b11b5aac650b93e522a0a3711f9
mkdir -p "$D/before/bench/learners"
cp bench/learners/legacy.py "$D/before/bench/learners/"
(
    cd "$D/before"
    make -j4 metalpuffer
    make examples
    bash bench/head_to_head/build_eval.sh
    bash bench/learning/build_queue.sh
    MP_NO_PSO_CACHE=1 caffeinate -ims python3 bench/learners/legacy.py baseline "$D/baseline"
)
```

## New measurements

Run only the study of interest, with a fresh output directory. The
[on-device checks](check.sh) require the [Farama environment](ENVIRONMENTS.md)
and an active macOS desktop. They run the parity and isolation tests.
They do not launch a timing campaign or either direct Duel study.

| Question | How to collect evidence |
|---|---|
| Can 512 policies train on each of 16 tasks with the same outcomes as individual runs? | [Paired protocol](PLAN.md), [example commands](M4_RESULTS.md#reproduce-a-particular-learning-result) |
| How variable was performance over 350 consecutive launches? | [Sustained runs and controls](experiments/SUSTAINED.md#reproduction) |
| Which optimizations were rejected? | [Trial table and all commands](experiments/RESULTS.md#reproduction) |
| Which workloads finished within 30 seconds? | [Four-task experiment](finish30/README.md) |
| What does rendering cost? | [Dashboard pairs](LIVE.md#reproduction) |
| Which comparisons with NAVIX are matched? | [Software controls](navix_compare/README.md), [full-board setup](controls/REPRODUCE.md) |
| What changed for existing trainers? | [Paired release runs](PERFORMANCE_PLAN.md#previous-native-benchmarks), [fixed Duel diagnostic](strength/POST_PLAN.md#reproducing-the-fixed-assignments) |

## Game and inference replay

The commands below collect new measurements. Use the pinned Farama
checkout and Python environment in [the environment instructions](ENVIRONMENTS.md).
Keep the repository root as the current directory and use the virtual
environment's Python. Capturing all 16 tasks repeats full-budget training
and stores a checkpoint for every policy. The CPU scoring step requires
no running trainer. The last probe needs the M4 and a nonempty set of
sampling differences. Hardware or math-library changes can affect them.

```bash
set -euo pipefail
B=bench/learners
R=$B/reference
D=$(mktemp -d)
make -j4 metalpuffer
python "$R/games.py" capture "$D/farama-actions" --keep "$D/checkpoints"
python "$R/games.py" audit "$D/farama-actions" --jobs 5 --report "$D/GAMES.md"
python "$R/rescore.py" export --traces "$D/farama-actions" --checkpoint-dir "$D/checkpoints" --models "$D/masters"
python "$R/rescore.py" score --jobs 5 --models "$D/masters" --out "$D/cpu-episodes"
python "$R/rescore.py" diagnose --traces "$D/farama-actions" --models "$D/masters" --out "$D/cpu-episodes" --details "$D/precision.json" --report "$D/PRECISION.md"
clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -fno-exceptions -framework Foundation -framework Metal "$R/threshold.mm" -o "$D/probe"
python "$R/threshold.py" "$D/probe" "$D/thresholds.json" "$D/THRESHOLDS.md" --data "$D"
```

The [game replay](GAMES.md) checks supplied actions against upstream
Farama. The [independent controller](PRECISION.md) samples its own
actions. Two of 819,200 action sequences changed, affecting one terminal
reward and zero win indicators. The [numerical analysis](THRESHOLDS.md)
keeps these differences visible.

## Power sampling

The optional sampler reads the local PSTR sensor. Its measurements
are specific to this system. Missing power coverage cannot be used as
evidence of zero consumption.

```bash
mkdir -p bench/head_to_head/build
clang++ -O2 -std=c++20 -fobjc-arc bench/head_to_head/native/power.mm -framework Foundation -framework IOKit -o bench/head_to_head/build/power
```
