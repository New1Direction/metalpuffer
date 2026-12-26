# Engineering log

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

All runs below use new development seeds on the same ten-core M4.
[The protocol](PLAN.md) reserves separate confirmation seeds. Here a
step means an actual training decision, except in explicitly named
isolated microbenchmarks. End-to-end time includes the evaluations.
JSONL records preserve the commands, including any later flag overrides.
The early commit IDs below belong to the local development history.
See the [build guide](EVIDENCE.md#builds) for reconstructible versions.

## Starting point

The native CPU and Metal tasks agreed with the pinned Python oracle in
[the differential tests](ENVIRONMENTS.md). Before any population
optimization, commit 22cd580 ran 48 standalone training jobs and 48
random controls, one model and process per
seed. Both groups used the same 100 held-out episodes per seed. Training
used 16 environments, T=64, two PPO epochs, one minibatch, 64 hidden
units, FP16 operands and FP32 master state. The MLP used two layers
and the full symbolic relative encoder. Memory used a first-person
one-block MinGRU. All runs completed. Three seeds alone are exploratory.
At 1M the three KeyCorridor and ObstructedMaze policies had no successes.
RedBlueDoors performed below random. DoorKey and Memory were inconsistent.

At commit 955afb4 the first population study
trained this MLP on Empty-8x8. At 512 learners it executed 512,000,000
decisions in 72.684 s (7.044 M/s), reaching a mean final evaluation
return of 0.96109 and 100% success. At 1,024 learners it took 149.723 s.
One policy at that count failed every final episode. Peak process
footprints were 669 MB and 1,287 MB respectively. System swap usage
was 137.62 MiB before and after. These are point samples, not proof
that there was never a page-out.

Separate 512-learner measurements at 65,536 decisions per policy gave
1,816 M random game steps/s, 58.27 M fixed-input inferences/s and
7.01 M full PPO decisions/s. These three rates measure different work.
At the same shape individual command-buffer GPU times in profile mode
were 1,726 ms for weight gradients, 908 ms for activation gradients,
1,262 ms for rollout, 571 ms for replay, 230 ms for AdamW, 76 ms for
the loss and 22 ms for GAE. The sum differs from the 4,814 ms wall
interval due to submission and synchronization overhead.

## Kernel experiments

Except where stated, speed comparisons use randomized paired short
runs, identical seeds within a repeat, and a separate first profiling
pass. The fingerprint covers every learner row except the clock fields,
including weight and evaluation digests, losses, gradient norms and
episode counts. Only matching outputs were eligible. See
[kernel_lab.py](kernel_lab.py) and the `identical` fields in the raw
files. The variant study is useful for choosing implementations. Use
long training runs to assess sustained throughput.

| Change | Control M/s | Candidate M/s | Decision |
|---|---:|---:|---|
| Gradient tiling 32×32, activation 16×64 | 7.10 | 10.13 | Kept |
| 32×64 weight tile, activation 16×8 | 7.10 | 6.61 | Rejected |
| Rollout groups 4 to 2 | 10.03 | 10.84 | Kept |
| 4 to 8 rollout groups | 10.03 | 8.55 | Rejected |
| Queue depth and chunk length | 10.02 | 9.99–10.04 | Default retained |
| Reuse input fragments, H64 | 10.97 | 12.60 | Kept |
| Stage the full trunk in threadgroup memory | 10.97 | 7.41 | Rejected |
| Keep every projection weight in registers | 10.97 | 7.56 | Rejected |
| Environment-major world array, H64 | 12.48 | 12.53 | Noise |
| Bake Empty-8x8 geometry into the pipeline, H16 | 53.16 | 51.09 | Rejected |
| Bake geometry and transpose worlds, H16 | 53.16 | 55.58 | Small isolated gain, extra per-task JIT and incompatible checkpoint slicing |
| Index visible objects, FourRooms H32 | 17.15 | 52.57 | Kept |
| Index visible objects, MultiRoom H32 | 10.60 | 43.03 | Kept |
| Index visible objects, Empty-8x8 H16 | 53.10 | 72.33 | Kept |

The first index variant failed to compile
because a local record index shadowed the object index. After fixing
the name, the remaining nine tasks also
matched. The cache is rebuilt on reset or object motion. The original
encoder still serves the dynamic obstacle and partial observation paths.
The temporary cache experiments used variants of the same Metal source.
The labels `groups2`, `fast0`, and `sparse` identify revisions 911aa4a,
8dbb9c0, and 4930461 of the kernels respectively. Failed and rejected
variants do not run in the shipping path.

## Workload choice

A full tiled 512-policy run used the starting
recipe. Training took 50.409 s and the in-process interval took
50.669 s. All per-seed non-timing fields at 100K and 1M matched
the first run.

The next screen varied **the training recipe**. Twelve configurations
ran on the same 64 seeds per task for Empty-8x8 and DoorKey-8x8.
One 16-unit layer and one epoch solved Empty-8x8 consistently but
averaged just 46.8% success on DoorKey. A 64-unit single layer and
one epoch reached 78.4% there. The smaller Empty model
completed 512×1M decisions in 9.636 s of training, 9.759 s launch to exit
and 352 MB peak footprint, winning every final episode. This is a new
development configuration with 500,224 total optimizer steps. The
earlier two-epoch result used 1,000,448 optimizer steps. Testing at
100K shortens one rollout and starts a fresh one, though the total
remains 977 rollouts per learner at this shape (98 plus 879).

## Sparse rewards and visible information

The first screen ran 16 recipes × 16
different training seeds × 16 tasks. Each policy trained for 1M decisions
with one 32-unit layer, one epoch, and 32 validation games per measurement.
The best mean success rates by task included DoorKey 87.3%,
RedBlueDoors 19.1%, Memory 60.9%, KeyCorridor 1.6% and
ObstructedMaze 0.2%. These are maxima selected on development data.
Every configuration and seed remains in the file.

The relative encoder has just one slot for the closest door. This can
discard the distinction between two different doors in the same scene.
The object encoder keeps the original
features and adds the nearest visible door for each color and state plus
the front tile's color and door state. Several RedBlueDoors groups then
won all games. On the same seeds, zero initialization of the critic
head also moved the whole DoorKey screen
from 61.2% to 87.0% mean success, with four or more groups at 100%.
Both variants remained below 2% on KeyCorridor and ObstructedMaze.
There are 12 seeds per recipe on each of these four tasks.

```bash
python3 bench/learners/develop.py dev1.jsonl.gz
python3 bench/learners/develop.py dev2.jsonl.gz --tasks 3 5 14 15 --reps 12 --seed 1116000 --flags --encoder objects
python3 bench/learners/develop.py dev3.jsonl.gz --tasks 3 5 14 15 --reps 12 --seed 1116000 --flags --encoder objects --zero-value-head
```

These runs use temporary CSVs. The driver regenerates them from the
screen and seed, and each initial hyperparameter row is in the data.

## A visible interaction prior

In 1,000,000 uniformly random steps ObstructedMaze produced zero wins.
An optional **nonrandom initialization** sets four channels of a one-layer
MLP to represent front-cell prerequisites of moving, picking up, dropping
and toggling. These are trainable weights. It favors interacting with an
object and moving across traversable ground, including hazards. The same
numbers apply across all seven-action tasks. There is no reference to
a task ID, location, object color, target, correct action sequence,
environment internals or learned weights. Every action remains in the
softmax. No exploration bonus, change to the objective, or change to the
evaluation code is involved. This domain prior needs its own control.
Do not compare it to unstructured initialization without disclosure.

Before PPO the initialization won 75.1%
on DoorKey, 44.0% on RedBlueDoors, 2.8% on KeyCorridor and 1.1% on
ObstructedMaze. The first PPO screen won
99.8%, 96.3%, 1.1% and 0.3% respectively. The last two tasks regressed.
For sparse rewards we tested undiscounted
returns, zero or low entropy coefficient and disabled advantage
normalization in half the recipes. Zero entropy coefficient with a
learned critic and unnormalized advantages improved the best observed
KeyCorridor and ObstructedMaze groups to 66.4% and 32.2% respectively.
Using the same task prior does not resolve the absolute quality gate
on its own.

| 20 recipes × 20 seeds | Best KeyCorridor | Best ObstructedMaze |
|---|---:|---:|
| T64, one epoch | 77.8% | 41.9% |
| T32, one epoch | 84.1% | 31.7% |
| T128, one epoch | 79.5% | 31.7% |
| T64, two epochs | 85.8% | 50.6% |

```bash
P=(--encoder objects --zero-value-head --interaction-init)
for phase in raw train; do
  opt=()
  if [[ $phase == raw ]]; then opt+=(--untrained); fi
  python3 bench/learners/develop.py "dev4-$phase.jsonl.gz" --tasks 3 5 14 15 \
      --reps 12 --seed 1116000 "${opt[@]}" --flags "${P[@]}"
done
python3 bench/learners/develop.py dev5.jsonl.gz --tasks 5 15 3 14 --reps 16 --seed 1132000 --sparse --flags "${P[@]}"
for item in 6:64:1 7:32:1 8:128:1 9:64:2; do
  IFS=: read -r n t e <<< "$item"
  python3 bench/learners/develop.py "dev$n.jsonl.gz" --tasks 5 15 --reps 20 --seed 1148000 --focus \
      --epochs "$e" --flags "${P[@]}" --horizon "$t"
done
```

| AdamW, 20 recipes × 16 seeds | KeyCorridor | ObstructedMaze |
|---|---:|---:|
| H32, 4 epochs, T64 | 91.4% | 60.7% |
| H32, 6 epochs, T64 | 89.6% | 57.4% |
| H32, 4 epochs, T128 | 90.4% | 64.1% |
| H64, 4 epochs, T64 | 90.2% | 58.8% |
| H16, 4 epochs, T64 | 90.0% | 53.5% |
| H32, 3 epochs, T32 | 85.9% | 49.2% |

These are the best 1M development group means within each screen.
The 100K scores remain far lower. Increasing width to 64 cost roughly
40% of throughput compared to 32 with little improvement in success.
The 16-unit policy gave up some reliability on the maze.

```bash
for item in 10:32:4:64 11:32:6:64 12:32:4:128 13:64:4:64 14:16:4:64 15:32:3:32; do
  IFS=: read -r n w e t <<< "$item"
  python3 bench/learners/develop.py "dev$n.jsonl.gz" --tasks 5 15 --reps 16 --seed 1164000 \
      --replay --epochs "$e" --width "$w" --flags --encoder objects --zero-value-head --interaction-init --horizon "$t"
done
```

## Memory and the first-person camera

H16 and H32
with two PPO epochs reached 69.1% and 84.7% success in their best groups.
H32 with four epochs produced a group of
10/10 learners winning all 32 evaluation games each. That group was
at 52.2% at 100K. H16 with T32 did less
well at 86.6%. Longer rollouts and
compact inputs were weaker at 67.2%
and 56.6%. These are selected from 24 recipes per configuration.
The view was always first-person, without position or cue metadata.

```bash
for item in 16:16:2:64 17:32:2:64 18:32:4:64 19:16:4:32 20:32:2:128 21:32:2:64; do
  IFS=: read -r n w e t <<< "$item"
  enc=relative
  if [[ $n == 21 ]]; then enc=compact; fi
  python3 bench/learners/develop.py "dev$n.jsonl.gz" --tasks 10 --seed 1180000 --reps 10 \
      --recall --width "$w" --epochs "$e" --flags --zero-value-head --horizon "$t" --encoder "$enc"
done
```

## Immutable board lookup

The rollout study compared two SIMD groups
(`live0`, commit 58b1014) with one (`sg1`) and the same pair with
an immutable observation table (`pose0` and `pose1`). The table runs
inside the first training command buffer. It holds one encoded input
per interior position and direction and contains no learned state.
This applies only to Empty-5x5, Empty-8x8 and Empty-16x16 with full
symbolic relative or object features. Actual movement, actions, RNG,
resets, policy forward and gradients run at every decision. Disable
this variant with `--no-pose-cache`.

| Empty-8x8, 512 learners | Two groups | One group | Lookup + two | Lookup + one |
|---|---:|---:|---:|---:|
| H16 × 1, one epoch, 32,768 steps | 75.21 | 76.57 | 94.93 | 92.58 |
| H32 × 1, one epoch, 16,384 steps | 58.58 | 57.40 | 74.18 | 65.94 |
| H64 × 2, two epochs, 8,192 steps | 13.41 | 12.76 | 13.81 | 13.37 |

Units are millions of PPO decisions per second. All paired outcomes
matched. Keep the two-group path. The H16 rollout stage fell from
131.4 to 80.8 ms and table setup took 0.05 ms in profile mode.
[lookup.py](tests/lookup.py) tested all 1,928 pose and feature
combinations against Farama, and 30 recurrent policy pairs against
the disabled path, with zero differences.

The full lookup run used the same seeds and
configuration as compact512. It took 5.487 s training (93.31 M/s),
5.750 s launch to exit and 353 MB of peak footprint. All 1,024 learner
records across both checkpoints matched excluding time fields. The
policy, dynamics, optimizers and held-out scoring were unchanged.

## Combining advantages and loss

The first loss on a single minibatch belongs to the same group that
computed the advantages. A barrier suffices for ordering. The
paired study showed a median Empty-8x8
improvement from 95.21 to 99.54 M/s (H16) and a FourRooms improvement
from 54.76 to 56.32 M/s (H32). The H64 two-epoch gain was below 1%.
Explicitly setting the first ratio to unity achieved 99.80 M/s, too
little to justify a second loss implementation. The retained code also
calls the general loss for later epochs and multiple minibatches.
The labels are `poseMain` (d2ff50b), `fgae` (retained fusion) and
`fgsimple` (extra specialization). All fingerprints agreed.

## Larger development pilots

These runs used 128 policies per task, seven checkpoints, and 32 games
per checkpoint. Repeating the seed group across pilots is for paired
model development. None of the seeds enter confirmation.

| Pilot | What we learned at 1M |
|---|---|
| 1 | All 16 means passed the absolute thresholds. But 4 Empty-16x16, 11 SimpleCrossing, 4 DynamicObstacles, 2 PutNear, 15 RedBlueDoors and 1 ObstructedMaze policies each won zero games. Memory won 94.8% on average. |
| 2 | Empty-16x16 and SimpleCrossing improved to 100% and 99.98%. DynamicObstacles fell to 82.8% with 22 zero-win policies. |
| 3 | DynamicObstacles reached 100% with higher entropy and a lower value loss coefficient. SimpleCrossing lost one seed completely and RedBlueDoors had five such seeds. |
| 4 | The same interaction initialization as DoorKey took SimpleCrossing from 53.9% success untrained to 99.3% at 100K and 100% at 1M. RedBlueDoors regressed to 87.5%, with 14 zero-win policies. |

```bash
python3 bench/learners/pilot.py pilot1.jsonl.gz
python3 bench/learners/pilot.py pilot2.jsonl.gz --config bench/learners/configs/pilot2.json --tasks 2 6 7 8 13 14
python3 bench/learners/pilot.py pilot3.jsonl.gz --config bench/learners/configs/pilot3.json --tasks 6 8 13 14
python3 bench/learners/pilot.py pilot4.jsonl.gz --config bench/learners/configs/pilot4.json --tasks 6 14 5 15
```

Between pilots 2 and 3, the 100K comparison used the same schedule as
a full 1M run. The 8 files `raw/early[1-8].jsonl.gz` include every early
stop. The trial index is the row modulo 20 in the recorded grid.

```bash
for item in 1:1:64 2:1:32 3:2:64 4:1:32 5:1:64 6:1:32 7:2:64 8:2:32; do
  IFS=: read -r n e t <<< "$item"
  tasks=(6 8)
  flags=()
  if (( n == 4 )); then flags=(--zero-value-head); fi
  if (( n >= 5 )); then
    tasks=(6 14)
    flags=(--encoder objects --zero-value-head --interaction-init)
  fi
  python3 bench/learners/develop.py "early$n.jsonl.gz" --tasks "${tasks[@]}" --reps 20 \
      --seed 1300000 --early --rapid --epochs "$e" --flags --horizon "$t" "${flags[@]}"
done
```

## Repeated observations within an update

On the three immutable boards, a fixed stateless model gives the
same forward output every time it encounters the same pose. This
allows a specialization of forward and backward. The policy and all
optimizer operations remain independent. See [the implementation
notes](ARCHITECTURE.md). Disable with `--no-projection`. These results
use 512 policies and full observations. They cannot be generalized
to procedurally changing maps or recurrent policies.

| Variant on Empty-8x8 | H16 training M/s | Outcome |
|---|---:|---|
| Project every pose then copy full activations | 93.42 vs 99.71 | Rejected. Extra traffic outweighed compute saved. |
| Gather activations by index during backward | 154.79 vs 99.81 | Kept. Stores a 16-bit pose index per decision. |
| Remove border rows and gather logits | 184.55 vs 99.59 | Kept. Border removal alone gave 165.29. |
| Two PPO epochs | 107.54 vs 55.57 | Kept. Recompute projections before every update. |

All paired fingerprints matched. The controls are 6b55265, labeled
`fMain`. The four incremental variants are tab1 through tab4. The
final version tab5 extends tab4 to multiple optimizer steps. At H64
with two layers and two epochs, this rose from 14.17 to 22.87 M/s.

A resume test failure exposed an accounting
bug in the new trainer. The summary's optimizer count included saved
history on resume while decisions covered only this invocation. The
summary now separates both counts. [The test](tests/projection.py)
compares the direct, feature-only and projected paths by full checkpoint
bytes across partial batches, seed permutations, one-at-a-time
execution, optimizer epochs and resume with the projection toggled.
All four shape cases passed after the fix.

## Full-budget verification of the projection

At revision 79e0e4e, the 16-unit run
completed 512 million training decisions, 500,224 optimizer steps and
72,032,256 projected rows in 2.8557 s of training (179.29 M/s).
Process time was 2.9510 s and peak footprint was 236,749,496 bytes.
Two 64-unit layers and two epochs took
21.6642 s (23.63 M/s), down from 72.684 s with the original kernel set.
That run did 1,000,448 optimizer steps with 1,024 million gradient
samples. Both had 100% success on 51,200 final held-out episodes.
All 1,024 records at 100K and 1M in each run reproduced the earlier
non-timing fields exactly, including weight digests and evaluation
digests. The development seeds were chosen before kernel testing.

```bash
for item in 540000:16:1:1 530000:64:2:2; do
  IFS=: read -r seed width layers epochs <<< "$item"
  ./metalpuffer --env minigrid-empty-8x8 --learners 512 --envs-per-learner 16 \
    --steps-per-learner 1000000 --seed "$seed" --fp16 --arch mlp --hidden "$width" \
    --layers "$layers" --epochs "$epochs" --horizon 64 --minibatches 1 \
    --obs full --encoder relative --eval-at 100000,1000000 --eval-episodes 100 --jsonl "projected-$width.jsonl"
done
```

## Testing interaction priors before PPO

The grid of 225 initializations used the same
four gains on both KeyCorridor and ObstructedMaze. The gains are the
trainable forward, pickup, drop and toggle weights of four public
front-cell channels. We ranked by the geometric mean of success
probabilities **before any updates**. Each evaluation used 32 seeds ×
100 episodes. The top two gain sets were (5,3,4,5), with 15.2% and 7.7%
success, and (5,4,4,4), with 11.4% and 9.2%. In particular these policies
already do better than uniform sampling before learning anything.
A policy score alone does not measure the contribution of training.

The `init1`–`init6` runs screened both on 100K decisions. The best
early group on the maze reached 22%, below its gate. Pilot 5
ran to 1M, reaching 92.0% and 65.7% respectively. SimpleCrossing reached
100% **without** interaction initialization in the same pilot. The
`trace1`–`trace6` runs then varied discount, lambda and normalization.
Pilot 6 confirmed the short-trace KeyCorridor
model at 65.2% at 100K and 99.9% at 1M. The maze was still only at
20.0% by 100K and reached 73.5% by 1M. Both pilots used the dev seeds.

```bash
python3 bench/learners/priors.py priors1.jsonl.gz
for item in 1:4:64 2:4:128 3:6:64 4:4:64 5:4:128 6:6:64; do
  IFS=: read -r n e t <<< "$item"
  g=5,3,4,5
  if (( n >= 4 )); then g=5,4,4,4; fi
  python3 bench/learners/develop.py "init$n.jsonl.gz" --tasks 5 15 --reps 16 --seed 1516000 --early \
    --replay --epochs "$e" --flags --horizon "$t" --zero-value-head --encoder objects --interaction-gains "$g"
done
python3 bench/learners/pilot.py pilot5.jsonl.gz --config bench/learners/configs/pilot5.json --tasks 5 15 14 6
for item in 1:32:4:64 2:32:4:128 3:16:4:64 4:16:2:32 5:32:8:64 6:64:4:128; do
  IFS=: read -r n w e t <<< "$item"
  python3 bench/learners/develop.py "trace$n.jsonl.gz" --tasks 5 15 --reps 12 --seed 1532000 --early \
    --trace --epochs "$e" --width "$w" --flags --horizon "$t" --zero-value-head --encoder objects --interaction-gains 5,3,4,5
done
python3 bench/learners/pilot.py pilot6.jsonl.gz --config bench/learners/configs/pilot6.json --tasks 5 15
```

## Update bias and short sequences

We tested a negative initial update bias in the MinGRU to encourage
longer retention. In `gate1` through `gate12`, H16×T16, H32×T32,
H32×T64 (four epochs) and H32×T32 (eight epochs) each used biases
of 0, −1.5 and −3. The best group across 2,880 policies achieved 58%
at 100K. `shortmem1` through `shortmem9` varied fewer steps per
update, at one to eight epochs, on another 2,592 policies. The best
group was at 63%. Both fell short of the 80% gate. No bias change
shipped. Each raw file contains the hyperparameter grid, all seeds,
the actual command and the evaluation records. To reproduce, apply
[the experimental diff](experiments/gate-bias.diff) to c6b5551 and
build the binary before running these commands.

```bash
n=0
for item in 16:4:16 32:4:32 32:4:64 32:8:32; do
  IFS=: read -r w e t <<< "$item"
  for b in 0 -1.5 -3; do
    n=$((n+1))
    python3 bench/learners/develop.py "gate$n.jsonl.gz" --tasks 10 --reps 10 --seed 1550000 \
      --early --recall --epochs "$e" --width "$w" --flags --zero-value-head --gate-bias "$b" --horizon "$t"
  done
done
n=0
for item in 16:1:0 16:2:0 16:4:0 16:8:0 16:4:-1.5 32:2:0 32:4:0 32:4:-1.5 32:8:0; do
  IFS=: read -r t e b <<< "$item"
  n=$((n+1))
  python3 bench/learners/develop.py "shortmem$n.jsonl.gz" --tasks 10 --reps 12 --seed 1659000 \
    --early --recall --epochs "$e" --width 32 --flags --horizon "$t" --zero-value-head --gate-bias "$b"
done
```

## Hot kernels by workload

Each `beforeGRU<i>` run uses the corresponding pilot6 recipe and 512
learners × 16,384 decisions with no evaluation, one command per stage.
Values below are milliseconds on the GPU. Process timing, training
time, launch metadata and device readings are separate fields. A short
window can be much shorter than the power sensor response time. We
use long runs for energy estimates.

| Task | Rollout | Replay | Weight gradient | Activation gradient | Recurrence | Training wall |
|---|---:|---:|---:|---:|---:|---:|
| Memory | 332 | 410 | 216 | 229 | 406 | 1,707 |
| KeyCorridor | 174 | 340 | 344 | 99 | – | 1,136 |
| ObstructedMaze | 139 | 143 | 164 | 50 | – | 576 |
| FourRooms | 89 | 33 | 66 | 24 | – | 266 |
| DoorKey | 114 | – | 44 | 12 | – | 199 |
| DynamicObstacles | 231 | – | 34 | 12 | – | 305 |

```bash
python3 bench/learners/performance.py profile memory.jsonl.gz --steps 16384 --task 10 --power \
  --flags --hidden 32 --layers 1 --epochs 4 --horizon 64 --lr .01 --entropy .04 --zero-value-head
```

## Replaying a fixed rollout

Parallelizing the MLP across time improved one case
(H64×2, 13.50→13.89 M/s) but cost 4% on KeyCorridor H32 and 3% on the
maze. A separate implementation kept the full hidden tile in one
SIMD group's registers. It failed to compile
after a local name clash. After correction
both versions with and without forced loop unrolling fell from 7.40 to
5.98 M/s on KeyCorridor. None shipped.

## MinGRU activation recomputation

Instead of writing five FP32 planes per hidden element and temporal
slice, save the old recurrent state and recompute the three gates from
the current forward pass's inputs and weights. Keep the temporal adjoint
and highway derivatives in registers across both matrix products. The
fused scan writes gate gradients in exactly the original operand precision.
The unfused path is the default for larger or stacked blocks and can
always be selected using `--no-temporal-fusion`.

| Memory, four epochs | H16 M/s | H32 M/s |
|---|---:|---:|
| Unfused | 8.84 | 4.92 |
| Fused backward scan (join1) | 10.09 | 4.96 |
| Retain weight matrices in registers (join2) | 10.16 | 3.93 |
| Recompute the last hidden value (join3) | 10.51 | 5.20 |
| Keep forward state in registers too (join4) | 10.44 | 5.15 |
| Unfused paired control | 8.82 | 4.92 |
| Recompute every gate and fuse the scan (join5) | 12.08 | 6.46 |

The final comparison has four measured repeats after the profile.
The table uses 512 learners × 8,192 steps and 16 evaluation games.
All per-learner fingerprints matched. The last experimental variant
still reserved the larger buffer. In production the activation tape
uses 1/5 the original bytes and the FP32 residual workspace is gone.
[Checkpoint equality](tests/temporal.py) covers varied lane and
minibatch counts, AdamW and Muon, FP32 and FP16, reversed seed order,
sequential training and resume on the unfused path. The maximum absolute
gradient errors against independent FP64 were 3.85e−8 or less at H32
FP32, and 4.26e−6 or less at H16 FP16, with clipping active.

```bash
python3 bench/learners/tests/temporal.py
python3 bench/learners/tests/updates.py --cases 7 8
for h in 16 32; do
  python3 bench/learners/kernel_lab.py compare "replay-$h.jsonl.gz" --task 10 --steps 8192 \
    --repeats 4 --control-dir /tmp/metalpuffer-104f79d --control-commit 104f79d \
    --flags --hidden "$h" --layers 1 --epochs 4
done
```

For that last comparison build the control worktree first. The lab
runner supplies its own balanced order and seed range. For exact
experimental seeds the archived commands in the JSONL files take
precedence.

## Retaining observations

Pilot 7 reduced KeyCorridor to five epochs,
reaching 56.8% at 100K and 99.8% at 1M. Six epochs of T64 on the maze
gave 14.9% and 67.9%. Reducing Memory to H16 T32 increased throughput
but left mean success at 65.2% after 1M decisions.

We tested [a stateful camera encoder](ARCHITECTURE.md#observation-history)
on Memory, without the interaction prior. The first ten screens still
missed 80% at 100K. In `hist11` to `hist14`, four full-budget
configurations each had at least one group with 8/8 policies winning
all final games. Pilot 8 then trained a fresh
128-policy MinGRU group at H16 T64. It averaged 50.5% at 100K,
80.4% at 249,504, 96.4% at 500K and 99.5% at 1M with 10.07 M training
decisions/s. Its bottom decile achieved 94.5% at 1M. These pilots
are **not** the final paired comparisons. On the same pilot,
KeyCorridor reached 53.4% and 99.0%, with one policy losing every
game even at the end. We kept investigating reliability.

The five `moment` screens tested Adam betas and denominator offsets
at fixed GAE settings on the maze. The best 10-policy success at 100K
was 23%. No setting cleared the early gate.

```bash
python3 bench/learners/pilot.py pilot7.jsonl.gz --config bench/learners/configs/pilot7.json --tasks 5 15 10 --seed 1680000
n=0
for item in 16:2:32:mlp 32:2:32:mlp 32:4:64:mlp 32:4:32:mlp 16:4:32:mingru 32:2:32:mingru \
  32:4:64:mingru 32:4:32:mingru 16:4:64:mingru 16:2:64:mingru 16:4:64:mingru 16:3:32:mingru \
  32:2:64:mingru 32:4:64:mlp; do
  IFS=: read -r w e t a <<< "$item"
  n=$((n+1))
  flags=(--reps 12 --seed 1699000 --early)
  if (( n > 10 )); then flags=(--reps 8 --seed 1755000); fi
  python3 bench/learners/develop.py "hist$n.jsonl.gz" --tasks 10 "${flags[@]}" --recall --epochs "$e" \
    --width "$w" --flags --horizon "$t" --zero-value-head --history --arch "$a"
done
python3 bench/learners/pilot.py pilot8.jsonl.gz --config bench/learners/configs/pilot8.json --tasks 10 5 --seed 1825000
n=0
for item in 4:64:32 4:128:32 8:64:32 2:32:16 4:128:16; do
  IFS=: read -r e t w <<< "$item"
  n=$((n+1))
  python3 bench/learners/develop.py "moment$n.jsonl.gz" --tasks 15 --reps 10 --moments --early \
    --seed 1880000 --epochs "$e" --width "$w" --flags --encoder objects --zero-value-head \
    --interaction-gains 5,3,4,5 --horizon "$t"
done
```

## Action head initialization on Memory

Enable `--action-bias` to set the **initial, trainable** logit biases in
action order. This changes the exploration distribution. All actions
remain in the original softmax and are sampled normally, including
actions with no effect. The values are not added again after an update.
No value bias or other parameter changes. The bias test compares weights
and evaluation digests under a forced uniform policy.

The first ten `motion` screens used the same 24 recipes as `hist1`.
Two groups of 12 averaged at least 89% by 100K. The second ten used
30 movement recipes each and 16 seeds per recipe. We tested higher
learning rates, lower beta1 and a smaller critic coefficient. Five
128-learner pilots then tested the short and full budget on new seeds
with an explicit evaluation before learning. Each had one learned
MinGRU block, 16 units, T64 and the history feature. The policies
started with biases (0,0,F,−4,−4,−4,−4).

| Pilot | F | Epochs | Untrained | 100K | 1M | 1M bottom decile | Training M/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9a | 1.5 | 5 | 45.5% | 85.7% | 98.7% | 85.9% | 8.46 |
| 9b | 1.5 | 5 | 45.5% | 85.7% | 99.6% | 96.1% | 8.49 |
| 9c | 1 | 4 | 44.5% | 84.0% | 99.9% | 99.2% | 10.08 |
| 9d | 2 | 6 | 46.9% | 86.7% | 99.7% | 96.4% | 7.36 |
| 9e | 0 | 4 | 34.8% | 81.1% | 98.0% | 79.2% | 10.07 |

Choose 9c for the stronger final tail, speed and adequate early success.
Pilot 9a also tested six epochs at H32 on KeyCorridor. Its mean success
was 14.9% initially, 61.2% at 100K and 99.9% at 1M.

```bash
n=0
for item in 16:4:64:1:-3 16:4:64:0:-4 16:3:32:2:-3 16:4:32:1:-4 32:2:64:1:-3 \
  32:4:64:1:-4 16:4:64:1:-1 16:6:64:2:-4 16:2:32:.5:-2 16:4:64:1.75:-4 \
  16:4:64:1:-4 16:4:64:2:-4 16:5:64:1.5:-4 16:6:64:2:-4 32:3:64:1:-4 \
  32:4:64:1:-4 16:4:96:1:-4 16:4:48:1:-4 16:4:64:0:-4 16:3:64:1:-4; do
  IFS=: read -r w e t b d <<< "$item"
  n=$((n+1))
  flags=(--reps 12 --seed 1895000 --recall)
  if (( n > 10 )); then flags=(--reps 16 --seed 1975000 --movement); fi
  python3 bench/learners/develop.py "motion$n.jsonl.gz" --tasks 10 --early "${flags[@]}" --epochs "$e" \
    --width "$w" --flags --horizon "$t" --zero-value-head --history --action-bias "0,0,$b,$d,$d,$d,$d"
done
for letter in a b c d e; do
  tasks=(10)
  if [[ $letter == a ]]; then tasks+=(5); fi
  python3 bench/learners/pilot.py "pilot9$letter.jsonl.gz" --config "bench/learners/configs/pilot9$letter.json" \
    --seed 2056000 --tasks "${tasks[@]}"
done
```

## Picking up and carrying

A seeded 192-draw search of initial preferences
topped out at 7.9% success without training on ObstructedMaze, below
the previous grid's best. [Remembering objects](ARCHITECTURE.md#item-memory-and-initial-action-biases)
increased this to 10.75% on the same grid.
The first nine `belief` screens then varied discount, GAE, normalization
and learning rate with 12 seeds per recipe. The best group reached 54%
at 100K. Pilot 10b confirmed 47.3% at 100K,
below 50%, and 99.7% at 1M. The faster 10d
hit 44.6% and 99.6% at 12.29 M/s.

Pilot 11 switched the nine remaining single-epoch
tasks to two epochs. This makes the PPO ratio depend on new weights
on the second pass. The early success gates all held. Five PutNear
policies had no final wins. `belief10` through `belief19` then narrowed
the optimizer and discount grid for ObstructedMaze. The best groups
on the development seeds reached 62% at 100K.

```bash
python3 bench/learners/init_search.py initMaze.jsonl.gz
python3 bench/learners/init_search.py initItems.jsonl.gz --flags --item-memory
gains=(5,3,4,5 6,5,5.5,4 7.5,5.5,6,5.5 7.723,5.608,5.957,5.472 5,4,4,4)
logits=(0,0,-2,-2,-2,-2,-2 0,0,-3,-3,-3,-3,-3 0,0,-4,-4,-4,-4,-4 -0.35,0.35,-4,-4,-4,-4,-4 0,0,-2,-2,-2,-2,-2)
n=0
for spec in 4:64:0:32 4:128:0:32 4:128:1:32 4:128:2:32 4:128:3:32 4:128:4:32 8:64:1:32 3:32:1:32 8:128:0:32 \
  4:96:2:32 5:128:2:32 5:96:2:32 6:80:2:32 6:96:1:32 5:128:1:32 6:128:2:16 8:128:2:16 4:128:4:32 4:64:2:32; do
  IFS=: read -r e t k w <<< "$spec"
  n=$((n+1))
  opt=(--trace --seed 2111000)
  if (( n >= 10 )); then opt=(--transport --seed 2212000); fi
  python3 bench/learners/develop.py "belief$n.jsonl.gz" --tasks 15 --reps 12 "${opt[@]}" --early \
      --epochs "$e" --width "$w" --flags --encoder objects --zero-value-head --item-memory \
      --interaction-gains "${gains[k]}" --action-bias "${logits[k]}" --horizon "$t"
done
for letter in a b c d e; do
  python3 bench/learners/pilot.py "pilot10$letter.jsonl.gz" --config "bench/learners/configs/pilot10$letter.json" \
    --tasks 15 --seed 2178000
  python3 bench/learners/pilot.py "pilot12$letter.jsonl.gz" --config "bench/learners/configs/pilot12$letter.json" \
    --tasks 15 13 --seed 2287000
done
python3 bench/learners/pilot.py pilot11.jsonl.gz --config bench/learners/configs/pilot11.json \
  --tasks 0 1 2 3 7 8 9 12 13 --seed 2235000
```

Pilot 12 used 128 new learners per recipe per task.

| Pilot | Maze at 100K | Maze at 1M | PutNear at 100K | PutNear at 1M |
|---|---:|---:|---:|---:|
| 12a | 56.2% | 99.8% | 84.3% | 99.3% |
| 12b | 57.5% | 99.8% | 83.6% | 99.3% |
| 12c | 49.8% | 99.8% | 87.2% | 99.4% |
| 12d | 50.3% | 99.9% | 90.6% | 99.3% |
| 12e | 54.5% | 99.6% | 87.4% | 98.7% |

We chose 12b for the maze and 12c for PutNear. Both had zero
final zero-win policies. The development ranking used early gate
headroom first on the maze and final success on PutNear. The full
config files include options for all 16 tasks. Only tasks in the
commands were run in each pilot.

## Early reliability and dependence on priors

The `rooms1`–`rooms3` screens tested low initial value estimates
and faster updates. Some settings reached 70% on FourRooms by
100K. `doors1` and `doors2` removed the interaction prior.
The best small groups then reached 37% on DoorKey and 51% on
RedBlueDoors at 100K. Both are too low. In `corr1`–`corr5`, the
best short KeyCorridor screen with item memory reached 93%,
versus 77% without it. The trial counts and marks match the
following commands.

```bash
python3 bench/learners/develop.py rooms1.jsonl.gz --tasks 4 --reps 24 --rapid --early --seed 2337000 --epochs 2 \
    --flags --horizon 32 --zero-value-head
python3 bench/learners/develop.py rooms2.jsonl.gz --tasks 4 --reps 24 --rapid --early --seed 2337000 --epochs 2 \
    --flags --horizon 32
python3 bench/learners/develop.py rooms3.jsonl.gz --tasks 4 --reps 24 --rapid --early --seed 2337000 --epochs 2 \
    --flags --horizon 64 --zero-value-head
python3 bench/learners/develop.py doors1.jsonl.gz --tasks 3 14 --reps 24 --rapid --early --seed 2337000 --epochs 2 \
    --flags --horizon 32 --zero-value-head --encoder objects
python3 bench/learners/develop.py doors2.jsonl.gz --tasks 3 --reps 24 --rapid --early --seed 2337000 --epochs 2 \
    --flags --horizon 64 --zero-value-head --encoder objects --item-memory
python3 bench/learners/develop.py corr1.jsonl.gz --tasks 5 --reps 12 --transport --early --seed 2392000 --epochs 4 \
    --flags --horizon 64 --zero-value-head --encoder objects --interaction-gains 5,3,4,5 --item-memory
python3 bench/learners/develop.py corr2.jsonl.gz --tasks 5 --reps 12 --transport --early --seed 2392000 --epochs 4 \
    --flags --horizon 128 --zero-value-head --encoder objects --interaction-gains 5,4,4,4 --item-memory
python3 bench/learners/develop.py corr3.jsonl.gz --tasks 5 --reps 12 --transport --early --seed 2392000 --epochs 3 \
    --flags --horizon 64 --zero-value-head --encoder objects --interaction-gains 5,3,4,5 --item-memory
python3 bench/learners/develop.py corr4.jsonl.gz --tasks 5 --reps 12 --transport --early --seed 2392000 --epochs 4 \
    --flags --horizon 64 --zero-value-head --encoder objects --interaction-gains 5,3,4,5
python3 bench/learners/develop.py corr5.jsonl.gz --tasks 5 --reps 12 --transport --early --seed 2392000 --epochs 5 \
    --flags --horizon 64 --zero-value-head --encoder objects --interaction-gains 5,3,4,5
for letter in a b c d; do
  python3 bench/learners/pilot.py "pilot13$letter.jsonl.gz" --config "bench/learners/configs/pilot13$letter.json" \
    --tasks 4 5 --seed 2467000
done
```

Pilot 13 used 128 more development learners on each of two tasks.
The FourRooms H32 T64 model reached 72.3%
at 100K and 99.9% at 1M. This had the best final return reliability
and highest throughput of these four candidates. KeyCorridor with
three epochs went from 17.8% at initialization
to 86.9% at 100K and 100% at 1M. The smaller rate
and two epochs reached 85.0% and 78.2%
respectively at 100K. We chose 13b for FourRooms and 13a for
KeyCorridor. The frozen recipes use these together with 12b for the
maze, 12c for PutNear, 9c for Memory and the two-epoch settings of
11 elsewhere. Explicit gains imply interaction initialization.
