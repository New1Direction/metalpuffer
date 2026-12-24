# How the independent trainer works

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

`--learners` is an outer optimization dimension. The ordinary MetalPuffer
self-play and FlashPPO engine continue to use their existing path. Selecting
a MiniGrid environment or an independent learner count enters the native
trainer in [src/learners](../../src/learners). It uses a single Metal command
queue. The runtime compiles the [MSL](../../shaders/learners) for one static
shape. All learner state resides in explicitly sized disjoint slices.
The same dispatch works for a single policy and for the population.

## One PPO update

1. A threadgroup steps up to 16 worlds for one policy. Each time step
   computes observations and uses 8×8 SIMD-group matrix products for the
   encoder, trunk and categorical and value heads. One uniform draw picks
   an action. The task runs on the GPU. Reset is immediate after recording
   a terminal transition. A final forward pass supplies bootstrap values.
2. Compute generalized advantage estimates backward along each lane. For
   a done row the discount is zero. For every other row it is the
   learner's gamma. Training treats the finite game limit as a boundary.
   Statistics use the actual number of decisions.
3. Normalize advantages per learner and minibatch using a two-pass
   variance. PPO uses clipped policy ratios, clipped value loss and an
   entropy bonus. The initial minibatch can reuse rollout activations.
   Later minibatches recompute logits and activations under the new
   weights. The rollout log probabilities, values and targets remain
   fixed. Batches are contiguous chunks of time with a random cyclic
   permutation per learner and epoch on full rollouts. Partial rollouts
   use chronological chunks. No padding contributes gradients.
4. Compute weight and bias gradients in FP32 with a fixed summation order
   per tile. Backpropagate through the tanh MLP or MinGRU. A recurrent
   block has update gate, candidate and highway gate projections. Its
   temporal backward scan stops at reset and truncated-BPTT boundaries.
   Gradient normalization by batch size happens after the matrix product.
5. Compute and clip **one global norm per learner**. Apply AdamW or Muon
   with Nesterov momentum and five Newton-Schulz polynomials. Muon uses
   AdamW on the head and biases. Reuse matrix scratch across layers.
   All optimizers keep master weights, moments, step counters and schedules
   in the learner's own slice.

On mixed precision runs, stored activations, derivative operands and
matrix operands are half. Matrix products accumulate into FP32. Gates,
recurrent carry, softmax, advantages, biases and optimizers use FP32.
The network consists of one encoder and either L−1 more MLP layers or
L recurrent blocks. The eight-column head has one value column and
up to seven actions. Unused columns are zero and excluded from the
categorical distribution. No action masks or demonstration data are used.

## Geometry and randomness

The layout inside a learner is time-major with 16-wide environment
blocks. Shape padding is physical only. The trainer derives its schedule
from the number of decisions before the rollout. It shortens the last
rollout at each requested evaluation point. That point list is part of
the recipe. The terminal or bootstrap pass must leave the next actual
action's recurrent carry unchanged.

Each 32-bit learner seed owns an independent integer seed range for the
environment. The upper 32 bits identify that learner, bit 31 selects
evaluation, the next eight bits identify its lane, and 23 low bits count
episodes. Lane counts and budgets are checked against these limits.
Action sampling uses Philox2x32-10 with the training seed as key and
separate counter domains for training actions, evaluation actions, batch
order and initialization. Evaluation uses separate worlds, counters and
carry. Repeated checkpoints evaluate the same held-out episodes.
`--sequential` issues the identical kernels with one active learner at
a time, amortizing compilation. The independence test additionally uses
new processes with exactly one model.

A checkpoint stores the hyperparameters, running metrics and counters,
master weights, both optimizer slots, worlds, streams and recurrent state.
The shape, schedule, expected seed, payload length and checksum are checked
on load. Checkpoints are at rollout boundaries. The interrupted and
uninterrupted recipes must share those boundaries. Transient activations
are discarded. These native checkpoints are separate from the historical
deployment file format.

## Inputs

The compact symbolic encoder maps the visible MiniGrid symbols to distinct
scalars and includes direction and mission information. The relative
encoder uses a 5×5 egocentric neighborhood, front-cell type and relative
offsets to nearest visible members of object categories or mission
arguments. It is a deterministic feature transform. It never searches
paths or accesses the outcome, hidden coordinates or box contents.
Full observations include absolute pose. First-person inputs use only
the camera, compass and mission. RGB modes pool the three channels of
each actual 8×8 tile. The separate raw RGB output retains every pixel.
Only compare quality across models with the same observation contract.

## Diagnostics

The host predicts buffer sizes before allocation and rejects requests
exceeding the device working set, 7.5 GB of planned Metal buffers or
the maximum single buffer size. Evaluation has separate mutable storage.
The program reports both peak task physical footprint and process peak
RSS. Metal allocation size overlaps those counters on unified memory.

In normal mode the CPU encodes chunks asynchronously and drains the
queue at interval and evaluation boundaries. Profile mode isolates each
dispatch in a command buffer and reports completed GPU intervals. It
changes submission overhead and is excluded from speed claims. The
environment mode steps random legal actions only. Inference mode uses
a fixed set of already encoded observations, computes forward passes
and writes heads. Their rates are recorded separately from PPO.

Tests under [tests](tests) compare a full update against an independent
NumPy float64 implementation, including both clipped terms, and audit
changes by seed through checkpoint files. The first development smoke
used the default two-epoch FP16 MLP at seeds 1000–1007. At 100K decisions,
seed 1003 failed all 100 evaluation episodes. The [smoke log](raw/development-smoke.log)
also retains the separate small recurrent Muon run at seeds 1200–1201.
These development observations are excluded from confirmation.

### Fixed geometry specialization

For full symbolic relative or object encoders on the three Empty boards,
the first training dispatch builds features for all interior positions
and directions. It uses the same observation code as a normal rollout.
The read-only input table depends only on geometry and the encoder.
All learners with that shape can read it. Every action, movement,
timeout, reset and reward still uses its own world and stream.

When the MLP is stateless, has compatible SIMD tiles and a full minibatch
has at least as many samples as the padded pose count, the runtime
also projects the pose matrix using **each learner's current weights**
before every optimizer step. The tables are per learner. A rollout stores
the sampled action, its log probability, values and a 16-bit pose ID for
each actual decision. Distinct decisions at the same pose have separate
RNG draws, rewards, returns and gradients. During backward a SIMD tile
gathers activations using these IDs in the original time order. Counts
retain every visit. The projected activations, logits and values are
private to each network. Evaluation runs the normal forward kernel
without the training projection.

On Empty-8x8 there are 144 rows per policy per update. The CLI reports
projected rows separately from training decisions and gradient samples.
A forward projection is work, never an environment step. Use
`--no-projection` to keep only immutable features, or
`--no-pose-cache` for the ordinary path. For a single epoch with a single
minibatch, advantages and the first PPO loss run in one group. The
first policy ratio is unity, so in this particular speed recipe clipping
has no opportunity to bind. Multi-epoch tests rescore and exercise the
clipping branches. The benchmarks report these settings separately.

## Observation history

The optional `--history` appends 32 channels to the relative or objects
encoder. This is a fixed recurrent feature extractor. A policy with
an MLP after it is still **stateful**. The Memory experiment combines
this history with a learned MinGRU. Each environment lane has separate
counts for the six object categories in the relative encoder, a bit set
of those present in the first nonempty view and another for the most
recent nonempty view. This state covers earlier observations in this
episode. No task ID, hidden position, unseen cell, goal label, reward
or future observation participates.

The added features are the six first-view flags, the six normalized
counts, and three six-dimensional sums of the current object vectors
weighted by first-view flags, recent flags and frequencies. The last
two channels are padding. Each count increases once per frame where
its category is visible. The memory resets at episode start. Every
transition to the next memory state requires a real decision.
Bootstrap rows are read-only, PPO rescoring uses the recorded inputs,
and evaluation uses its own contexts. Fixed-input inference repeats
a first frame with no prior history. Pose projections require stateless
preprocessing and are disabled in this mode. Checkpoints save the
history. PBT keeps a child's record of its own observations when
replacing learned parameters.

[The observation test](tests/history.py) reconstructs this state from
the public upstream camera. It checks 24,576 decisions on six tasks,
full and first person, FP16 and FP32. It also compares sequential and
permuted snapshots across a partial minibatch and resume.

## Item memory and initial action biases

`--item-memory` is a second fixed recurrent feature extractor in the
objects encoder. Full symbolic views can obscure a held object.
The policy can infer what it picked up when a visible key, ball or box
in front of it becomes empty after a pickup. It can infer a drop when
an empty tile in front becomes a portable item after that action.
[The shader](../../shaders/learners/observe.metal) works solely on the
visible features, episode boundary signal and previous action. The
context stores four integers per world and lives in the same checkpoint
as that learner's hidden states. No simulator inventory field enters
this estimator. It can only be as informative as the observation history.

Of the 16 new channels, two distinguish empty hands from holding
something, three and six give the inferred type and color, two indicate
whether pickup or drop appears feasible, and one indicates a match
between a remembered key and a visible door color. Two channels are
padding. If combined with the interaction initialization, the two
feasibility features replace the original front-tile pickup and drop
features in the starting weights. Nothing masks the actions.
[An independent check](tests/items.py) reconstructs all the extra inputs
from public Farama views and actions, including 98,304 decisions on six
tasks. It also compares complete snapshots across resume and permutation.

`--action-bias B0,B1,...` sets the initial trainable policy head biases
in environment action order. Provide one per action. If also using
`--interaction-init` this overrides its starting action biases. The
biases train normally. The value head is separate. [The test](tests/bias.py)
checks an otherwise identical initialization and compares uniform-policy
games byte for byte via the evaluation digests.

## Per-epoch advantage option

`--refresh-gae` is a separate opt-in update rule for the cross-library
experiment. It requires a stateless network and one minibatch, and
disables the Empty table. It follows [the pinned NAVIX PPO update](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/agents/ppo.py#L271-L324).
On every pass, recompute all values including the final bootstrap
under the current weights before generalized advantage estimation.
Keep reward, action and behavior log probability fixed. Only the first
pass advances any environment, episode or scheduler counter. The PPO
ratio can differ from one on later epochs. In this mode value clipping
is inactive because the old values and current predictions are evaluated
at the same parameter version. Use gamma 1 for the matched track. NAVIX
raises gamma to the episode time index, so gamma below 1 would not match.
The 16-task quality set uses the ordinary fixed-advantage path.

The reference cases in `tests/updates.py --cases 9 10` compare gradients,
updated weights, Adam moments and refresh behavior to FP64, with
nonzero policy clipping and final partial batches. The new option is
part of the snapshot compatibility flags. `tests/replay_smoke.py`
checks the default engine against every policy observation from the
pre-option smoke runs.

## Target-scale isolation

Run `python3 bench/learners/tests/population.py`. The [M4 record](raw/isolation-512.jsonl)
uses a one-layer MinGRU in FP16 on DynamicObstacles with two minibatches
and three epochs. It interrupts all 512 learners after 253 decisions each,
then resumes to 899. Across the 8,192 environments the test reads 8,192
distinct PCG stream increments from the checkpoints. Each learner's
saved action counters sum to 253. Resuming and permuting the learners
both preserve every final snapshot and evaluation digest. Replacing one
seed or editing one logit bias in a saved checkpoint changes exactly the
selected learner. This test exercises a recurrent path with uneven tails.
The much longer [paired trials](QUALITY.md) cover the task recipes.

## Dispatch choices after the first quality study

The [kernel trials](experiments/RESULTS.md) compare actual PPO updates.
All choices depend only on shape, task and requested execution mode.
They do not inspect rewards or select policies.

* In the full relative encoder, skip trailing matrix blocks that are
  structurally zero on a fixed task. Keep the full model, gradient,
  moment arrays and optimizer. In the projected FP16 single-layer Empty
  MLP at width 16, compute both parameter gradients in one backward
  kernel. Walk the complete tape in the same order. Recompute the
  rounded hidden derivative in the SIMD group, transpose the fragment
  in registers and write the derivative tape only for diagnostics.
  Two groups cover disjoint columns below 32 learners. One covers
  all columns above that crossover. The omitted columns are permanently
  zero in a given arena. Clear them when initializing the arena.
* On Dynamic Obstacles, sort the four moving object indices and append
  the goal, the last interior cell in row-major order. Read the actual
  visible symbol at each position and respect the agent's occlusion.
  The matching board dimensions are compiled into the forward kernel.
  A single SIMD group can produce both halves of the policy head at
  high occupancy. Explicit group settings override automatic sizing.
* Replay independent feedforward time rows in groups of four where
  the measured scheduling overhead is beneficial. A fresh value for
  the bootstrap still has a row when GAE is refreshed. Never split a
  recurrent time sequence this way. For a single small MinGRU block,
  two SIMD groups replay eight trajectories each, recalculating gates
  in chronological order and stopping carry at each episode boundary.

The [dispatch controls](experiments/boundaries.py) verify
4,178 checkpoint triples
against revision `740ce64` across 24 shapes. The recorded actor,
gradient and score tensors also agree. Timings in those fixtures are
diagnostics only. To repeat the source audit use the
[reproduction instructions](experiments/RESULTS.md#reproduction).

## Output gradients at high occupancy

With at least 128 concurrent models, the single-hidden-layer, 32-unit
MLP can compute the head weight gradient and the activation gradient
together. One SIMD group computes both under the same weights. The
activation derivative is still rounded and stored for the input
gradient. The profiler attributes the combined work to
`weight_backward`. The original split remains available at smaller
batch counts and on models outside these conditions.

The 176-input FP16 item-memory encoder can use six tiles of 32 columns.
Out-of-range columns on its last tile are zero inside registers. The
kernel never reads or writes across a sample or weight boundary.
A test with the same padding on FP32 failed to reach the gain cutoff,
so it retains the original 16-column tiles there. See the paired
matched FP32 controls and
mixed-precision controls.
The config row reports `head_block` and `padded_input_tile`.

## Camera tables and the layout of FP32 observations

MemoryS9 has four possible boards. Its key and ball colors are fixed,
the cue and object ordering vary, and the initial position varies.
The game translates Pickup to Toggle, which cannot mutate these
objects. For a one-layer, 16- or 32-unit MinGRU with the first-person
relative encoder and visible history, the first rollout builds 784
sensor rows using the normal camera, visibility mask and feature code.
The lookup address selects the board and pose inside the renderer.
Only the resulting public features reach the policy. Each world still
samples its actual initial state, runs every action, advances its own
history and performs the normal termination and reward checks. No
weights, recurrent contexts or predicted values are cached. Disable the
table with `--no-pose-cache`.

[The sensor test](tests/sensor.py) constructs the same four worlds with
unmodified Farama, enumerates all interior positions and directions
including unreachable cells and checks the complete table in FP16 and
FP32. It checks views shared by different boards for any layout
information and compares policies against the live camera. The
paired trial includes the table
build on every fresh process.

The FP32 full-board MLP with item memory, one 32-unit hidden layer
and no additional visible history interleaves observations in tiles
of 16 lanes when at least 128 policies run concurrently. For a local
row `i` and feature `j` of `D`, the index is
`(i / 16) * 16 * D + j * 16 + (i % 16)`, using integer division.
The same rows feed rollout, replay and the input weight gradient.
A transposed matrix load restores the logical shape without a second
global copy. Hidden layers still use an ordinary row stride. The
config field `observation_lanes` reports 1 or 16. The diagnostic
writer restores sample-major rows in `x.bin`. [The buffer comparison](experiments/lanes.py)
checks the actual bytes of this and seven other arrays. The FP16
layout stays unchanged after its negative result.

## Object features

A door can be the closest door, the closest one of its color and
the closest in its state. The encoder computes its local geometry
once and considers each slot independently in the original order.
Equal distances retain the first symbol. The same reuse applies to
mission arguments. A small scalar tile table helps FP16 models with
item memory. The FP32 path retains the switch after a DoorKey
regression. See the [paired development trials](experiments/RESULTS.md)
and FP32 controls.

## Optional epoch schedule

`--epochs 4 --epoch-schedule 100000=3,500000=2` sets the number
of PPO passes according to each rollout's starting decision count.
A rollout spanning a threshold uses its original epoch count until it
finishes. The switch requests no extra evaluations, rollouts or
decisions. Control timing, learning rates and other schedules still
use the decision count. The summary reports `gradient_samples` using
the actual number of passes for each valid decision, including short
rollouts. With multiple minibatches, one epoch still visits every valid
decision once. Independent, sequential and search modes use the same
rule at their current training progress. A fresh evolution generation
starts again from zero.

Use increasing, positive thresholds below the total budget, and counts
from 1 to 32. Resume or evaluate with the same schedule. Native
checkpoints include its presence in the header and its contents in
the state checksum. Snapshots without an epoch schedule retain the
original format. [The schedule tests](tests/epochs.py) cover both
directions of change, partial rollouts, activation of compiled replay,
counters, invalid options, permutations, resume and sweep trials.
The [supplemental protocol](epochs/PLAN.md) measures a separate workload.

### MultiRoom object index

On the pinned N2-S4 task, training and evaluation specialize the game
descriptor in the full symbolic relative and object encoders. The
layout has two 2×2 interiors with a shared door. Every reachable pose
is at most two cells from that door along either axis. The goal is in
the second interior. A row-major scan of the board within four cells
of the agent on each axis therefore finds both objects in the original
order, including objects under the agent. If the expected pair is
absent the kernel falls back to a full scan. Other geometry would
require a separate bound before using this specialization.

The [selection study](finish30/RESULTS.md) checks the bound across
the generator's choices, compares intermediate tensors and whole
checkpoints, and pairs ten full runs against the previous implementation.
The measured median paired training rate gain was 60.21%.
