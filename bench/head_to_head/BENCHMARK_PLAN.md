# Head-to-head Breakout protocol

## Stage 1 · environment gate frozen before the first replay, 2026-12-20 UTC

The question is whether the current default-branch revisions can be compared
on PufferLib's CUDA Breakout. Test systems, never infer a causal hardware
effect. The historical study is a control for provenance only. No results
from it enter a fresh estimate. The built-in 37-feature task is excluded.

[Thresholds and dimensions](configs/parity.json) apply without adjustment to
both platforms. The independent reference is the actual upstream GPU source
through its reset and step kernels, compiled as C using the existing host
shim, host sinf/cosf and contraction enabled, zero-filled buffers and
default.ini then breakout.ini. The canonical host is this arm64 Mac.
No device trig substitution, forced action agreement between policies,
survivor filtering or trajectory re-seeding after divergence is permitted
for acceptance. Diagnostics may isolate a cause but cannot substitute for
a passing test. Use the same archived initial edge states and action tapes
on both devices. Each lane starts with upstream RNG index + 1. Generate
random, sticky and ball-tracking actions by parity_common.h on the CPU
reference, then replay those same decisions open loop. Keep free-running
and resynchronized totals separate. Require a second long-horizon run.
For edges use all six existing families plus equal-overlap simultaneous
brick contacts and maximum velocity. Run all 16 steps without correction.
Compare after reset and every decision, including after any divergence.

- Exact integers including tick, score, hits, lives, RNG, launches, brick
  words, rewards and terminal flags. Exact terminal game scores and elapsed
  frames as logged (a multiset per step for concurrent episode writers).
  Require identical discrete replay signatures across hosts for a joint pass.
- State maximum absolute error 2^-13 per component. This is two binary32
  spacings at the largest screen coordinate, far below a pixel. This is
  a *global* bound, including drift over complete trajectories. No NaN/Inf.
- All 118 observations checked at each step. Require the reference bf16
  exactly in the destination storage format. Binary16 can only round this
  range differently below its normal range, by at most 2^-25 (half a
  subnormal spacing). No tolerance for a changed bf16 bin at normal scale.
- Report maxima, means, absolute error sums, terminal drift, counts,
  coverage and first discrepancies. A failed component fails the gate.
  Preserve each failed attempt. A documented numerical implementation fix
  must repeat the whole battery before it can qualify. Never change physics,
  definitions, inputs or bounds to rescue an implementation.
- Eligibility is local first. A failing native build can be measured only
  as **non-equivalent**, in a separate descriptive series, never in a
  comparative ratio. A missing GPU does not invalidate a qualified
  single-system observation. Require *both* gates and the common evaluator
  for an official comparison. No fallback by option or manual override.

Training design and statistical decisions will be locked in a separate
commit before confirmation. No throughput or learning outcomes were
collected for this study before this gate was written.

## Stage 2 · learning protocol, specified before smoke or tuning

The fixed [protocol](configs/protocol.json) and [arms](configs/arms.json)
are normative. Each system uses the GPU environment tested in stage 1.
The correction table is a compiled math library. Charge every process for
loading it. No policy or environment state passes between runs.

### Tracks and seeds

- **A, matched**. Synchronous FP32 PPO. 118 → 32 linear encoder, four
  32-wide MinGRU layers, single linear 3+1 decoder, no trainable biases,
  16,192 parameters. Candidate is a+0.5 for nonnegative a and sigmoid(a)
  otherwise. Reset on terminal and carry across horizons. Uniform fan-in
  initialization, gains √2 and 1. Two sequential 65,536-sample minibatches
  per 4,096 × 32 rollout, one epoch, no advantage standardization.
  Recompute GAE per minibatch with zero last advantage. Clamp rewards to
  [−1,1] only for learning. Match upstream cosine-to-zero Muon on all
  matrices, Nesterov momentum, five Newton–Schulz steps, zero decay.
  All scalar hyperparameters are in common. The stock Metal model uses
  SiLU, tanh and biases. A separately compiled compatibility adapter is
  required. Disclose any difference and withhold an exact-update claim
  unless native traces support it. A is never a stock implementation claim.
- **B, native**. Screen the four specified candidates per system on the
  same three tuning seeds, each to the 100M budget. Include the earlier
  M4 winner, upstream defaults and the historical RTX tuning winner.
  Architecture changes are legitimate in B. Rank by number of independently
  verified hits of 700, then smaller Kaplan–Meier median training time to
  700 (unreached last), then larger mean final raw score with missing
  finals ranked last, then candidate name alphabetically. Freeze the
  selection and input hashes before confirmation. No replacement trials.
  A bounded search gives a best observed setting within this experiment.
- **H, anchor**. In addition to A and B, confirm the prior M4 two-layer,
  four-minibatch training recipe and the upstream default recipe with their
  55M schedules. These are separate fresh 30-seed controls. Historical
  T700 is a training-log statistic. Do not pool it with checkpoint times.
- **C, same M4**. Require an official upstream training backend. Standalone
  CPU play and the CPU scoring runtime do not qualify.
- Development seeds are for instrumentation only. Smoke each distinct
  candidate and A on the three smoke seeds for 16 rollouts. Run separate
  blocks for tuning, confirmation, then thermal measurement. Pair by
  integer seed. Shuffle the six permutations of A/B/H repeated five times
  and independently shuffle the 30 seeds with Python Random(order_seed).
  This exactly balances position. Rotate a shuffled four-entry order across
  the three tuning seeds. Randomize thermal block order. Within each thermal
  block launch ten consecutive fresh processes with no intervening evaluation
  or cooling. Score finals after the block. Thermal observations are separate.
  Store a full schedule before launch. A paired seed does not imply identical
  parameter draws or action streams. CUDA and Metal use different RNGs.
- Stop at the last whole rollout at or below each fixed step budget. These
  are policies available **by** the 1M, 5M, 10M, 25M, 50M and 100M ceilings,
  plus every 5M in between. Save actual counts, never interpolate weights.
  Both engines have the same 131,072-sample batch. 762 updates of the
  rollout counter yield 99,876,864 steps, 419 yield 54,919,168. An agent
  step is one environment transition, three frames. Optimizer steps per
  rollout are floor(replay_ratio × batch / minibatch). All policies start
  from scratch. Continue to the budget after a hit.
- A run is limited to 600 s of active training, and 3,600 s from process
  launch including CPU verification. Preserve every failure, timeout,
  nonfinite, diagnostic and partial trajectory. Stop for a systematic
  harness bug and keep the invalidated attempt separately. No retries of
  individual statistical outliers. At a failure censor unreached targets
  at the last valid checkpoint (time zero if none). Report incomplete
  finals, use all scheduled seeds as the success denominator, and withhold
  non-inferiority for incomplete pairs.

### Independent scoring and export checks

Use the pinned C evaluator for **all** policies. One held-out episode per
lane, EvalSeed = 7,000,000 + training seed. Use identical first 128 lanes
at all intermediate checkpoints, 1,024 at each final, no best-of selection.
Sampling is inverse CDF of double softmax with common counter-based draws
keyed by seed, lane and step. Initial recurrent state is zero. Consume the
upstream log score at terminal, or current raw score at 36,000 decisions
with a truncation flag. Include truncated games. A checkpoint hits a
threshold if its ordinary arithmetic mean reaches it. The primary threshold
is **700**, with 100/300/500/800 secondary. First verified crossing is a
discrete observation at this cadence. Report training logs separately.

Workers split lanes into groups of four with global RNG offsets. Require
episode-wise identity to the unsplit evaluator on both historical formats.
For native traces use 64 × 64 observations, deterministic resets and common
draws. Inspect input preprocessing, finite logits, hidden state, greedy and
sampled actions. Require batch independence and exact layout conversion.
Report GPU vs CPU error relative to max(1, CPU RMS), mean probability total
variation, and greedy and sampled action agreement. The prespecified
precision-dependent limits allow chained reduced-precision roundoff.
FP32 has a much tighter bound. A failed inference check disqualifies an
official comparison and remains visible. A CUDA result also needs final
rescoring on the common Mac CPU and matching selection before comparison.
No exported weights are used to initialize learning.

### Clocks and resources

Use monotonic timestamps on the training host. Report launch to exit,
trainer entry and setup through the initial device fence, completion to
exit, and synchronized checkpoint boundaries. Pause inside each process
after its GPU fence to export, score and acknowledge each scheduled
checkpoint. Active training time is the sum of launch-independent training
segments through completed GPU work, excluding synchronous save and worker
pauses. Report those overheads separately. The primary time is active
training to the first independently verified checkpoint. Report also
actual **launch to receipt of that verification**, including every preceding
checkpoint, evaluator and startup. Never use copied-file timestamps.
Steady SPS excludes the first seven completed rollouts at a synchronized
boundary. Use the same rule in the uninterrupted thermal series to expose
the effect of evaluation pauses. No attempt to purge OS or driver caches.
Distinguish a new process with app caches disabled from a factory-cold OS.
Report first build, environment-only replay throughput, isolated inference
and PPO sample rates separately. Never sum overlapping rates.

Measure peak process memory. Sample read-only M4 PSTR telemetry at about
10 Hz where available, with OS thermal state. This is an undocumented
system sensor, with finite refresh time, not a calibrated wall meter.
Collect NVIDIA board power, temperature, clocks and memory separately.
Integrate linearly between samples at identical time boundaries only with
coverage. Missing sensors stay missing. No board-to-system energy ratio.
Use US launch list prices separately, excluding tax, electricity, displays
and peripherals. A GPU-only price cannot stand in for a complete system.

### Analysis

The training seed is the unit. Show individual values, mean, median, sample
SD, linear-interpolated P90/P95 and 95% percentile bootstrap intervals for
means and medians (20,000 draws with replacement). Report Wilson success
intervals. Use Kaplan–Meier curves, including right-censored observations,
event-before-censor ties, median as the first survival ≤0.5 and non-finite
upper limits marked unreached. Never summarize successful times alone as
the primary result. Plot mean checkpoint score against actual steps and
median elapsed training time. Display denominators and raw final scores.
For complete qualified pairs, bootstrap the same sampled indices on
both systems. Speedup is RTX time / M4 time, or M4 rate / RTX rate.
Withhold a timed ratio when medians are unreached. For non-inferiority
require the one-sided 95% lower bootstrap bound for mean(M4) − 0.98 ×
mean(RTX) above zero, and separately test the reverse direction. Both
bounds must pass for mutual non-inferiority. No inference of equality
from a nonsignificant difference. No ratios or cross-system claims from
ineligible or historical data.
