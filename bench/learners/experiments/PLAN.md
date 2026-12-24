# After the first complete learning study

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

These implementation experiments follow the locked
[quality study](../QUALITY.md), [scaling runs](../PERFORMANCE.md) and
[matching controls](../navix_compare/RESULTS.md). Retain the earlier
results at their measured revisions, including failures. Change no game,
observation basis, hyperparameter, precision, learning or scoring rule
to improve a rate. Correctness fixes to validation, initialization or
component inputs will be identified separately.

## Cost and hypotheses

For 4,194,304 decisions on Empty-8, the profile has about 16 ms of
weight backpropagation and 8 ms of advantages and loss out of 45 ms
of isolated GPU work. The same profiles for the larger games show
substantial time in rollout, replay and weight gradients.
The raw profiles include dispatch counts.
The following savings are hypotheses about total training time.

* Skip mathematically zero input blocks in the first projection and
  its weight gradient. Preserve all trainable weights, Adam moments,
  bias updates and decay. Expect 8–14% on Empty-8.
* Compute the categorical distribution once per pose and weight version
  on the stateless, fixed-board path. Keep the exact categorical function,
  draw stream, selected trajectory and every PPO sample. Expect 5–10%
  on Empty-8. Test cheaper reductions separately.
* Parallelize independent feedforward replay rows across time. Retain
  chronological recurrence where the network needs it. Aim for 5–12%
  on 32-wide MLPs. Test small and large learner counts.
* Measure object feature formation, including the four moving obstacles,
  and the cost of strides and repeated memory reads. Any indexing variant
  must preserve exact tie order, visibility and the policy's information.
  Aim for 5–15% on Dynamic Obstacles.
* Evaluate further matrix, synchronization and memory changes only
  with a measured bottleneck. The objective is the whole training clock.

## Development comparisons

Use `compare.py` with the applicable registered settings, 16 environments
and 512 policies unless explicitly studying a different population.
The seed origin is 3,620,001 + 8,192 × task index + 512 × repeat.
Use repeated seeds only as paired controls. These development measurements
give no independent quality evidence.

Each comparison begins with a separate profiling pass at 8,192 steps,
followed by balanced paired, fresh-process timings. Default 32,768 steps
per policy and 16 evaluation episodes. A screen can be shorter or include
several alternatives. For a final choice require eight or more timing
pairs, at least 75% faster pairs and a median paired training rate gain
above 3% on the intended workload. Investigate declines above 2% on
other workloads and disable unsuitable specializations. Use training
time with all optimizer passes and GPU waits included. Report processor
launch and exit separately. Reject any differing non-clock policy record
including the first profile. Save failures. The group records preserve
commands, source and executable digests, the digest of the initial and
final policy rows, per-learner weight and episode digests, and timing.
No alternative can be chosen on held-out scores.

## Final check

Once the implementation is selected, rerun the registered population
recipes including all seven checkpoints and 100 evaluations per policy.
Check against the original 57,344 paired records. Report any further
standalone repetitions as replications on the same seeds. Repeated
trials never increase the number of independent seeds. Rerun any
component benchmark affected by a change in inputs before quoting the
new rate. The earlier reporting conventions and gates apply unchanged.

## Larger populations

Use a separate scaling campaign on the selected implementation. Repeat
the [scaling design](../PERFORMANCE_PLAN.md) for the six primary
registrations up through 2,048 independent PPO learners. Use three
repeats at each power of two, now with 7,100,001 + 10,000 × task index
+ 2,048 × repeat as the first training seed. Compare all common learner
prefixes at all checkpoints. Rates count 2,048,000,000 training
decisions per largest run. Measure environment-only and fixed-input
inference separately. Stop on a failed numerical or memory safety check.
No timing or quality result here can alter the selected recipes or the
original paired quality conclusions. Larger counts are capacity tests,
without full standalone controls or a corresponding accelerator run of
the published NAVIX workload.

## Replaying the final games outside MetalPuffer

The earlier differential study used random actions plus directed cases.
As an extra check, recover the **entire** 1M population cohort on each
task from fresh training with the registered settings. Retain every
policy. Require the original policy, training and evaluation digests.
From the saved checkpoints, record the actions from all 100 evaluation
episodes per policy in a separate eval-only process. This is an audit
with extra output, excluded from throughput and evidence counts.

Use the unmodified Farama Python environments to replay those 819,200
episodes. Apply every decision once from the corresponding evaluation
seed. Check the first termination and truncation, episode length, terminal
pose, inventory and every reward after FP32 conversion. Require each
reconstructed score record to produce the original digest. This tests
the consequences of the observed actions independently of the native
environment and reward code. It does not replace the numerical inference
tests with a second training implementation.

## Additional controls before selection

For Empty, test two schedule changes with the ordinary environment
step. First, pack short environment batches across SIMD groups in the
indexed rollout. Second, specialize the fixed geometry at compilation.
The latter lost on the original generic forward path. The work balance
has since changed. Each has a 3–6% hypothesis on Empty-8. Unrolling
the gather by four and using fewer barriers for diagnostic statistics
are separate 3–6% hypotheses. These experiments retain every decision,
including resets and the associated RNG operations.

Item-memory inputs are 176 elements wide, with a default 16-wide gradient
tile. Try covering the first 160 channels in tiles of 32 and handling
the last 16 separately. Expect 4–9% on KeyCorridor. For dynamic worlds
test a sorted public object index and vectorized clearing of inputs
separately. All tests retain the action and reward streams.

After selection compare [46 configurations](equivalence.py) to the
frozen build at `740ce64`. Require exact agreement of every per-seed
checkpoint file, final gradient array, actor array, evaluation score
array, initial policy and checkpoint metric except elapsed time.
Include the 16 registered settings and 30 other configurations with
different seeds. The shorter tests use partial rollouts, different
tile widths, precision modes, optimizers, recurrence and uneven lane
counts. These checks complement the fresh full-length repetitions.

Try using one SIMD group per 16 lanes for small MLPs outside pose
projection. Computing the two halves of the policy head in sequence
may cost less than waiting on a second group during physics. Test for
a 4–8% improvement. On Dynamic Obstacles, constant propagation of the
actual registration may improve the obstacle placement loop. Test for
5–10% with the unmodified game and RNG logic.

## Independent CPU policy evaluation

Also run a different inference implementation on the same complete set
of 819,200 final games. Use the original FP32 parameter bytes from
each recovered model and require its digest from the original study.
Use only the mission, direction and image exposed by Python MiniGrid
through the ordinary view (Memory) or FullyObsWrapper (other tasks).
Use the same initial state law, sampled actions, evaluation keys, limits
and raw reward formula. Do not feed the recorded actions into this
evaluation. Recreate the exact integer draws, quantize matrix weights,
inputs and layer outputs to the deployed FP16 storage precision, but
use NumPy FP64 for matrix accumulation, nonlinearities, recurrent
state and categorical probabilities. Biases come from the FP32 masters.

This is a precision sensitivity test, separate from the exact game
parity check using identical actions. Count all action sequences that
differ, record the first divergence per affected game and compare
their actual results. A single difference rules out bitwise inference
equivalence. Require exact agreement on rewards and boundary flags
where actions match. Report simultaneous termination and truncation
as such. No correction to the measured Metal results is permitted.

Report both sets of raw outcomes and paired 95% intervals for the CPU
to Metal ratio of final mean return and the difference in final success
fractions. Use 20,000 bootstrap samples of whole policy pairs with PCG64
seed 8,210,001 + task index. Apply the same absolute win targets, the
0.98 return ratio lower bound and the −2 percentage point lower bound
on success difference. This extra check has no new training seeds and
provides no additional accelerator timing evidence.

Before that extra evaluation, test the CPU controller on 10,240
development transitions. Require exact agreement on the half-precision
feature vectors, rewards and reset flags from the Metal training tape.
Use an absolute probability tolerance of 0.002 against Metal, consistent
with the earlier mixed precision fixtures, and 1e-12 against a separate
NumPy model. Check the integer draw stream separately using every action
of the 912 uniform sampling test games.

## Gradient fusion after measuring the active input range

The first Empty-8 comparison in `empty.jsonl.gz` put weight and activation
gradients at 15.2 and 4.5 ms with the abbreviated input loop. The
previous values were 21.2 and 4.7 ms on this profiling pass. Test
fusing these kernels for a 16-unit, single-hidden-layer MLP with a
fixed-board projection. Keep the exact chronological gradient
accumulation, including repeated poses, all bias reductions and FP16
operand rounding. Compare one group per learner with multiple groups
computing disjoint columns and potentially recomputing intermediate
gradients. The expected improvement is another 10–20% on Empty-8 over
the active-input variant. Also test direct smaller projected tiles. The
selection rules above still apply.

## Compact gradient inputs and dispatch sizes

The fused 16-unit variant with no intermediate writes still spent
17.4 ms on backward for Empty-8 in the `resident` profile. Only 40 of
its first 56 observation channels can be nonzero. Compare an extra
contiguous backward view against direct scalar gathers and skipping
a smaller contiguous zero range. Populate the backward view in the
existing timed feature dispatch. Preserve the forward operation order,
the complete gradient (including zeros), optimizer state and every
parameter. Expect 5–10% total rate improvement if bandwidth and
accumulator pressure matter. Try reusing existing zero gradients
separately, with a 2–5% hypothesis. Only suppress the hidden derivative
write outside tensor diagnostics.

Test the 4-row replay split across learner counts and remaining tasks.
For Dynamic Obstacles test how the sorted index, compile-time constants,
replay split and rollout group count interact. Measure incremental gains
as well as total gains. Retain the original schedules for populations
that do not benefit.

## Recurrent and first-person paths

At 512 policies the Memory profile
spends about 118 ms in rollout, 96 ms in recurrent replay, 90 ms in
weight gradients and 57 ms in the temporal scan. Keep the same
first-person camera, occlusion, visible history, MinGRU and reset points.
Try these changes independently.

* Partition minibatch replay by eight environment lanes. Compute the
  encoder, three recurrent projections and policy head in one SIMD group
  with recurrent carry in registers. Keep the chronological scan. Compare
  normal loads and register-resident matrices. Expect 6–12% over the
  generic replay at 16 hidden units. Separately test removing barriers
  between independent replay writes, aiming for 3–5%.
* Test prefix propagation of visibility masks across a row. Check both
  returned masks for every input in the 7-bit domain. Compare constants
  for camera geometry separately. Expect 3–6% total if observation work
  is material.
* Study zero tiles in the 128-channel Memory observation and history.
  Only tiles that are always zero under the registered semantics can be
  omitted. No learned sparsification. Test 4–8% gain on the training clock.
* If the combination helps, repeat with a single policy, an intermediate
  population and a wider hidden layer. Use the original schedule where
  the gain does not pass.

## Controls at dispatch boundaries

For the Empty gradient compare a six-fragment group using a paired
last load with the scalar last load, an uncompressed seven-fragment
variant with one-time clearing and two disjoint groups of three fragments.
Expect the paired version to reduce instructions, with a 3–5% gain over
the scalar load. Test powers of two down to one learner.

The 46 earlier fixture shapes use five policies each. Supplement those
comparisons with the [dispatch boundary cases](boundaries.py). Compare
the frozen implementation, a diagnostic build invocation with tensor
output, and a normal invocation without tensor output. Require equal
initial records, visible learning metrics and complete checkpoint file
hashes for all three as well as identical gradient, actor and score
bytes on both diagnostic invocations. Use distinct development seeds.
Include short final batches, learning with momentum and weight decay,
repeated replay and a case where the 16-channel projection changes
schedule by population size. Record the actual kernel choices in the
configuration row. No throughput claims come from these checks.

## Remaining loss and optimizer costs

After compacting the projected gradient, the Empty-8 `six` profile
in the columns trial spent 7.5 ms on backward, 4.6 ms on advantages
and first loss, 3.6 ms on the second loss, 5.3 ms on rollout and
4.3 ms on AdamW. Try caching the eight advantages per thread for small
batches and specializing the first, on-policy loss (same value estimate,
log probability and unit ratio), expecting 3–5% each. Test paired and
four-wide AdamW arithmetic while preserving the scalar reduction order,
and reading the gradients only once, for another 3–5% each. Compare
compile-time geometry again on the selected projected gradient schedule.
Keep the original calculation for rescored minibatches. Retain scalar
references and compare every checkpoint and gradient.

## Observation writes and feedforward head derivatives

On the integrated 512-model screen the isolated DoorKey profile used
65 ms for rollout, 45 ms for parameter derivatives and 13 ms for
activation derivatives. KeyCorridor used 97, 87 and 19 ms respectively.
Try writing the symbolic encoder into threadgroup memory first, using
all threads for the contiguous trajectory write and the local tile for
the first projection. Compare row padding between zero and eight elements.
Expect 5–12% on the full clock if scattered writes dominate. Keep the
original image, object tie ordering, history and replay inputs. Try an
independent fused head derivative and activation derivative in one
pass, with several hidden column tile widths, expecting 3–7% if memory
traffic and launch overhead dominate. Do not reorder reductions or
change intermediate rounding.

Also test using larger blocks for the first derivative when the input
width is not evenly divisible by 32. The earlier 32+16 split lost.
Try narrower blocks, homogeneous tiles with inactive tail lanes and a
transposed product. Keep every power-of-two tile control available.
Profile selection and drift rules remain unchanged.

## Crossover and matched shape

At small populations the combined head and padded input tile lost
3–5% on the item-memory tasks. Limit the combined path to at least 128
models per dispatch. The original 16-column tiles on FP32 are the
control for the last head comparison. Use the full-board matched
recipe (case suffix `/objects`) on all six primary tasks. Use the same profile as the other trials (one 8,192-step launch per
arm), then eight pairs of 16,000 or more decisions per learner.
Check the head fusion on these shapes with the original input tiling.
Expect 3–5% time savings. No cross-framework tuning or use of held-out
seeds. A different learner count or precision in the later comparison
does not change the registered algorithm.

## Interleave observation rows

The first scratch trial lost 4–13% after adding a second copy and
threadgroup storage. Instead write the original symbols directly to
the trajectory buffer in feature-major order within blocks of eight or
sixteen lanes. The policy still sees the same 16 independently encoded
worlds. Load transposed matrix fragments directly, keeping the original
order of accumulation. Include the replay and input gradient reads.
Expect 4–10% overall if scattered device stores are limiting rollout.
Compare the six primary tasks where eligible, first-person Memory and
both precision modes. A failed or inapplicable layout stays off.

## First-person view reuse

The Memory generator has two possible cues and two possible orders in
the final room. None of the seven actions can change these tiles. In
particular the reference translates Pickup to Toggle and there are
no doors or boxes. Test caching the **camera output** alone. Build
all four boards with the original sensor and occlusion code, covering
every interior pose. No rewards, chosen actions, hidden states, policy
outputs or temporal context belong to this table. Charge construction to
the first rollout. The index selects the exact view for this world and
pose. Its identity must never be a policy input. Compare the entire
table with the independent Python reference before enabling it.

The original profile put about 30% of Memory time in rollout. Aim to
save 5–10% of total time by removing repeated camera construction and
3–5% by restricting the view-history sum to its two active categories.
Test separately and together. Also compare single-learner latency with
construction included. Preserve the ordinary implementation for other
worlds, geometries and unsupported shapes. No change to the observation,
task, initial distribution, recurrent scan, terminal states or gradients.

## Extra checks for the FP32 interleaved layout

Compare a build from `10103a0` with the final engine on the six
matched game registrations. Choose irregular numbers of lanes, shifts
across the 16-lane tile, a partial rollout and two evaluation marks.
Include Muon and multiple minibatches. Exercise 512 models on each
task. Check all training and evaluation records, all models and the
gradients, actors, hidden activations, policy heads, derivatives and
final evaluation buffers. The diagnostic file format must still use
sample-major rows on every layout.

## Additional projection and encoder experiments

The KeyCorridor FP16 profile in the stride control spent 92 ms in
rollout, 51 ms in replay and 84 ms in weight backpropagation. Try
transposing the first actor matrix on its way out of the optimizer
to avoid reordering at each forward multiply. Expect 3–7% if this
reduces memory transactions. Include optimizer and initialization
costs and keep the canonical master weights and saved state.

For the larger full-board encoders test compile-time geometry and the
cost of forming redundant object features. Specializing a registered
game may remove repeated integer divides. Each door contributes to
three slots with identical geometry, though only the closest instance
updates any one slot. Reuse a computed six-element vector within the
existing tie order. Expect 4–8% on KeyCorridor. Also test compact
constant-distance comparisons and local scalar tile loads. Retain the
original encoder unless the complete training schedule improves.

## Reprofile the Memory policy after camera reuse

The combined Memory run
measured 59.2 ms in rollout, 72.5 ms in recurrent replay, 87.3 ms in
weight gradients and 57.3 ms in temporal backpropagation per profile
pass. The camera removed much of the earlier rollout cost. Keep the
one-layer 16-unit MinGRU, four epochs and exact history. Test each of
the following on the full training clock.

* Revisit the 32 structurally zero observation columns in four whole
  fragments. The previous test did not affect the new recurrent
  replay. Skip those columns in rollout and replay. Separately schedule
  three 32-column input gradient groups and clear the unused gradients
  once. Preserve accumulation order of active blocks. Expect 4–8% total.
* Compare wider input tiles and a single 48-row weight gradient tile
  covering all three gate matrices per learner, with the original
  accumulation order. Test the two dimensions separately. Aim for 3–6%.
* The fused temporal pass computes both the gate and encoder derivatives.
  There is no dependency on the gradient of the output weights. Try
  computing the three weight gradients in one grid after this pass.
  This saves two dispatches per optimizer update. Expect 3–6% if
  occupancy is limiting. Compare the dispatch count in the profile.
* Investigate reuse of gate and head fragments inside the chronological
  scan and replay. Aim to save 4–8% without changing a recurrent carry,
  dW accumulation or FP16 boundary.
