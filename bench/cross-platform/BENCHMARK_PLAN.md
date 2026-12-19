# Benchmark plan: MetalPuffer and PufferLib 5.0 on Breakout

This plan is fixed before any confirmatory run. Development-seed pilots and tuning happened before it was frozen; they
are reported separately and never mixed with confirmatory results. Any later change is an amendment: it is dated, it
appears at the end of this file, and every result produced after it says so.

Status: **frozen on 2026-12-16**, by the commit that adds this line, before any Track B trial or confirmatory run.
The Metal runner (`runner/run_metal.py`) and its configuration (`configs/`) were committed just before it.

## 1. Question

How long does each engine take, on its primary hardware, to train an agent to equivalent skill on the same Breakout
task? How much raw throughput does each have on a matched workload, and what does each cost in memory and energy?

## 2. Systems under test

| | Engine | Revision | Hardware |
|---|---|---|---|
| Metal | MetalPuffer | this repository, at the commit recorded in each run | Apple M4 Mac mini (10-core CPU, 10-core GPU, 16 GB) |
| CUDA | PufferLib | `64e45702080a4fd60873ba0fbd0de6f08a16520b` (branch 5.0) | NVIDIA RTX 5090 on Linux |

Each engine runs only on its own platform, so every cross-engine comparison is also a cross-hardware comparison. The
results say so, and nothing here claims to separate software from hardware.

## 3. Task

PufferLib's CUDA Breakout (`ocean/breakout/breakout.cu`) as configured by `config/breakout.ini`:
- 108 bricks, 118 observations, 3 actions;
- frameskip 3, held fixed in every track, though PufferLib's own sweep varies it;
- 6 balls; an episode ends when all are lost or the score reaches 864.

MetalPuffer runs `examples/puffer_breakout.metal`. Its logic is bit-identical to `breakout.cu`, as verified by
`parity/`. The difference in floating-point environment is measured and explained in the parity report.

The task must match on both sides before the CUDA results are used. That needs both of:
- the CUDA parity battery passes on the RTX 5090 (`run_cuda.sh` runs it first);
- the CUDA env shows no discrete mismatch against the reference in matched mode.

If either fails, every CUDA result is reported as not comparable.

## 4. Units

- **Agent step:** one policy decision plus the env transition it causes, which is 3 game frames.
- **Physics frames:** 3 × agent steps. Reported only as a separate quantity.
- **Learner samples:** transitions collected for training. Equal to agent steps for both engines on Breakout.
- **Optimizer samples:** samples passed through a gradient step. Replay counts here and never as new steps.
- **Wall time:** measured outside the engines with the host clock, from process launch to exit. The tables below give each window used.

## 5. Tracks

### Track A: matched workload (throughput)

Both engines run the same workload: the same env logic and network shape, the same batch geometry and number of
rollouts, the same sample use and the same transferable hyperparameters.

| Item | Value |
|---|---|
| Envs × horizon | 4096 × 32 = 131,072 samples per rollout |
| Rollouts | 419, so 54,919,168 agent steps |
| Network | MinGRU, hidden 32, 4 layers |
| Minibatches | 2 of 65,536 per rollout, one pass: replay 1.0 |
| Async | off on both |
| γ, λ, clip, value coefficient, entropy coefficient, gradient clip | breakout.ini's values on both |

The learning algorithms are **not** the same: optimizer, learning-rate schedule, reward clamping, advantage
normalization, value clipping, GAE recomputation, MinGRU cell, initialization and precision all differ
(compatibility.md §2). Track A compares throughput on a matched workload. Its learning results are reported as two
different algorithms on one task.

- PufferLib: `puffer train --headless --base.async=0 --train.replay_ratio=1 --base.eval_episodes=0 --base.seed=S
  --sweep.downsample=100` (64 from amendment 9), run from the PufferLib checkout. `./build.sh breakout --cu`
  compiles the env into `puffer`, which reads `config/` relative to its working directory. It accepts unknown keys
  silently, so the runner checks every override against the vendored `default.ini` and `breakout.ini` before a run.
  Afterwards it checks the resolved configuration that PufferLib writes into its run log.
- MetalPuffer: `metalpuffer --env-metal examples/puffer_breakout.metal --num-envs 4096 --bptt 32 --arch mingru
  --hidden 32 --layers 4 --minibatches 2 --epochs 1 --total-steps 54919168 --gamma 0.96761483 --gae-lambda 0.982877254
  --clip-coef 0.81228894 --vf-coef 3.46657705 --ent-coef 0.00489364704 --max-grad-norm 1.10759413 --seed S --no-tui
  --log <run>/train.jsonl`

PufferLib's learning rate (0.0627) belongs to its Muon optimizer and does not carry over to AdamW. MetalPuffer keeps
its default learning rate and schedule.

`--sweep.downsample=100` (64 from amendment 9) changes only how finely PufferLib's log records its metrics, not
training.
`--base.eval_episodes=0` skips the 10,000-episode evaluation that PufferLib runs after training. Its own timing
excludes that evaluation, but it would add to process time.

### Track B: best native configuration (tuning)

Each engine gets the same tuning budget, procedure, objective and per-trial limit. Each is tuned over its own native
hyperparameters.

- **Budget:** 24 trials per engine. Trial i trains once, on development seed i (1–24), under the Track C protocol.
- **Sampler:** random search (`runner/search.py`, `configs/search_space.json`). Each parameter draws from its own
  stream, a hash of (search seed 20261216, trial, parameter name). So trial i of both engines tests the same point
  wherever their spaces overlap.
- **Ranges and distributions:** PufferLib's own declared sweep space (`config/default.ini`, `[sweep.*]`). It is used as
  random search rather than through PufferLib's Bayesian sweep, which MetalPuffer does not have.
  - Powers of two, uniform in the exponent: hidden size 32–1024, agents 256–16,384, horizon 32–512, minibatch
    4,096–65,536.
  - Uniform: layers 1–8, clip 0.1–0.9, value coefficient 0.1–4.0, gradient clip 0.1–1.5.
  - Log-uniform: entropy coefficient 1e-5–0.1.
  - Logit-uniform: γ 0.8–0.9999, λ 0.2–0.995.
  - PufferLib only:
    - learning rate, log-uniform 1e-4–1.0, a range declared for its Muon optimizer;
    - replay ratio, uniform 0.25–4.0;
    - value clip, uniform 0.01–5.0;
    - momentum, logit-uniform 0.5–0.999.
  - MetalPuffer only:
    - learning rate, log-uniform 1e-4–3e-2, for AdamW;
    - epochs, uniform 1–4: its form of replay, since it cannot replay less than one pass;
    - network, MinGRU or MLP.
  - MetalPuffer takes the minibatch size as a count, `--minibatches` = max(1, agents × horizon / minibatch size).
- **Fixed:** frameskip 3, the step budget (Track C) and every other setting at the engine's defaults. For PufferLib
  that means `config/breakout.ini`.
- **Per-trial limit:** 600 s of wall time. A trial still running then is stopped, and its last checkpoint counts as
  its final one. It ranks as not reaching the threshold unless an earlier checkpoint did. A crash is treated the same
  way.
- **Evaluation:** the curve protocol (Track C), on checkpoints in step order, in parallel batches. It stops after the
  batch where a checkpoint first reaches the intermediate threshold. If none does, every checkpoint is evaluated, so
  the final one ranks the trial. Each trial is evaluated as soon as it finishes, before the next starts. Then every
  checkpoint except the final one and the first to reach the threshold is deleted, after its SHA-256, size and time
  are recorded, because large networks write about 100 MB per checkpoint.
- **Objective:**
  1. Time from launch to the intermediate threshold, by the primary definition in Track C.
  2. A trial that never reaches it ranks below every trial that does. Those trials are ordered by the mean score of
     their final checkpoint.
  3. Remaining ties go to the lower trial number (`runner/select_tuned.py`).
- **Selection:** the best trial's configuration becomes the engine's tuned arm. Trial results are development data and
  are not reused.
- **Baselines:** each engine's defaults run as a separate arm under the same protocol.
  - PufferLib: `config/breakout.ini`. Upstream tuned it with its own sweep, which allows up to 1,200 runs, far more
    than 24 trials. That advantage is real, and it is reported.
  - MetalPuffer: its command-line defaults, which were never tuned for this task: MinGRU, hidden 128, 2 layers, 4,096
    envs, horizon 16, 2 epochs of 4 minibatches, AdamW at 3e-3.

### Track C: time to equivalent learning (primary)

Each engine has two arms, defaults and tuned (Track B), for four arms in all, with 30 runs each.

- **Budget:** the largest whole number of rollouts that fits in 55,000,000 agent steps, breakout.ini's
  `total_timesteps`, for both engines. PufferLib applies this floor itself; MetalPuffer is given the result with
  `--total-steps`.
  - PufferLib defaults: 419 rollouts of 131,072, which is 54,919,168 steps.
  - MetalPuffer defaults: 839 rollouts of 65,536, which is 54,984,704 steps, 0.12% more.
  - Track A: 54,919,168 steps on both.

  The rule follows PufferLib's own and applies to any batch size, so it is kept despite the small difference, which
  is reported.
- **Checkpoints:** every ⌈1,048,576 / samples per rollout⌉ rollouts, plus the final one.
  - PufferLib: `--base.checkpoint_interval`.
  - MetalPuffer: `--save-every`.

  Each checkpoint's file modification time records when that policy existed.
- **Evaluation:** offline, after all training on the platform has finished, using the independent evaluator
  (`eval/`). It adds nothing to training time.
  - **Environment:** the reference env, which is PufferLib's `breakout.cu` compiled verbatim.
  - **Policy code:** each engine's own CPU inference code.
  - **Envs and episodes:** each env plays exactly one episode, so short episodes are not over-represented.
    - Learning curves and thresholds: 256 envs with seed 900001, for every checkpoint.
    - Final score: 1,024 envs with seed 900002, for the final checkpoint only.
  - **Where:** one machine with one evaluator build evaluates every checkpoint of both engines, so the reference env's
    arithmetic is identical for both. That machine is the Mac mini; PufferLib's checkpoints are copied from the CUDA
    machine.
  - **Sampling:** stochastic, from each policy's softmax.
  - **Eval seed:** 900001 for every checkpoint of every run (common random numbers), held out from training: training envs use env index + 1 for the launch coin flips; evaluation derives them from the eval seed.
  - **Step cap:** 36,000 agent steps (108,000 frames). Episodes reaching it are flagged.
- **Time to threshold T:**
  - **Primary:** the modification time of the first checkpoint whose mean evaluation score is at least T, minus the process launch time. This includes startup and checkpoint writes, and excludes evaluation.
  - **Secondary:** the same, minus the engine's own startup, i.e. its first logged training step.
  - **Censoring:** a run that never reaches T is censored at its exit time.
- **Thresholds:** three levels (early, intermediate, high), set from the development-seed pilot. See "Thresholds".

### Thermal and sustained runs

One extra Track A configuration runs 10 times back to back on each platform (seeds 201–210), with no idle time between
runs, to expose throttling. The first and last runs are compared.

## 6. Seeds and order

| Use | Seeds |
|---|---|
| Development: pilot, tuning | 1–24 |
| Confirmatory training, per engine and arm | 101–130 (30 runs) |
| Sustained runs | 201–210 |
| Evaluation | 900001 (curves: every checkpoint, 256 episodes), 900002 (final score: final checkpoint, 1,024 episodes) |

- **Order:** on each platform, the Track A, defaults and tuned runs are shuffled together, sorted by the SHA-256 of
  "20261216:" plus the run's name (`runner/jobs.py`). The sustained block follows them. The order is recorded in each
  session. Interleaving tracks and arms spreads thermal and background effects across them. Track B trials are
  ordered the same way.
- **Pairing:** seeds are not paired across engines. Equal seed numbers do not give equal randomness in two engines
  with different generators. Every cross-engine test is therefore unpaired, and each run is one unit.
- **Failed runs:** a run that crashes, produces NaNs or never reaches a threshold stays in the analysis.
  - A crash is censored at its exit time and reported, never rerun.
  - A run lost to infrastructure (the machine rebooted, the disk filled) is the one exception: it is rerun with the same seed, and both attempts are reported.

## 7. Measurement conditions

**Metal (M4 Mac mini)**
- macOS on AC power with Low Power Mode off (`pmset -g` shows `lowpowermode 0`).
- Every run under `caffeinate -i -s`.
- No other GPU application running.
- A fresh `make` before the first run, with the binary's SHA-256 recorded.
- The runner records whether shaders came from `default.metallib` or were compiled at run time.

**CUDA (RTX 5090)**
- The runner records `nvidia-smi -q`: driver, power limit, clocks, persistence mode and ECC.
- No other process on the GPU.
- PufferLib is built by its own `build.sh` (`NVCC_ARCH=native`), unmodified.

**Both platforms**
- Each run is a separate process, started 2 s after the previous one ends. Runs in the sustained block start
  immediately.
- The runner records exit status, wall time, CPU time and peak resident memory of the process.
- **Memory guard:** the runner stops a run if swap use grows by more than 2 GiB during it, or if free disk space falls
  below 2 GiB. A run pushed into swap no longer measures the engine, and swap can fill a nearly full disk. A run
  stopped this way counts as a crash.
- Cold start, compile time and steady state are reported separately:
  - **Cold start:** launch to the first training step, from the engine's log.
  - **Compile:** shader compile on Metal; CUDA graph capture on CUDA (PufferLib logs it).
  - **Steady state:** the rate over the last 90% of agent steps, from each engine's own log timestamps.

## 8. Metrics

| Metric | Definition | Source |
|---|---|---|
| Steady-state SPS (Track A primary) | Δ agent steps / Δ time between the first log point at or after 10% of the budget and the last | engine logs |
| End-to-end SPS | budget / (exit − launch) | runner |
| Engine-reported SPS | each engine's own figure, with its own window | engine logs |
| Rollout and update time | per-rollout times each engine reports | engine logs |
| Inference rate | agent steps / rollout time | engine logs |
| Env-only transitions/s | random actions, no policy, N = 4096 envs, median of 5 timed repeats | parity harnesses |
| Physics frames/s | 3 × agent steps/s | calculated |
| Time to threshold (Track C primary) | §5 | checkpoints, evaluator |
| Final score | mean of 1,024 episodes of the final checkpoint, seed 900002 | evaluator |
| Sample efficiency | agent steps at the first checkpoint reaching T | checkpoints, evaluator |
| Peak memory | Metal: lifetime peak physical footprint (amendment 1); CUDA: peak host resident set and peak device memory from `nvidia-smi` | runner, samplers |
| CPU use | (user + system CPU time) / wall time | runner |
| GPU use, power | Metal: `powermetrics`, run by the owner with sudo; CUDA: `nvidia-smi` sampled every 100 ms | samplers |
| Energy | power integrated over each run's window: J per million agent steps, J to threshold | calculated |

Energy and power keep their measurement scope in every table. The scopes are:
- **Metal:** CPU, GPU and ANE package power from `powermetrics`.
- **CUDA:** board power from `nvidia-smi`.

These scopes are different. No energy ratio between the two platforms is reported unless both are measured at the
wall with the same kind of meter.

## 9. Analysis (`compare.py`, `analysis/stats.py`)

- **Per engine and arm:** n, mean, median, SD, IQR and 95% intervals:
  - t intervals for means;
  - BCa bootstrap intervals, 20,000 resamples, for medians and ratios.
- **Throughput:**
  - Welch's t test and Mann–Whitney U on the run-level rates.
  - The speedup ratio of means, with a bootstrap 95% interval.
  - Hedges' g and Cliff's δ.
- **Time to threshold:**
  - Kaplan–Meier curves per engine and arm, with medians and 95% intervals (log-log).
  - RMST up to τ = the shorter of the two engines' longest run times, compared with a bootstrap interval.
  - The log-rank test.
  - Success rates with Wilson intervals, compared with Fisher's exact test.
- **Final score:**
  - Welch's t test.
  - TOST equivalence with a margin of ±5% of the PufferLib defaults arm's mean.
  - Mann–Whitney U and the KS test.
- **Multiple comparisons:** Holm's correction across each family, at α = 0.05. The families are:
  1. throughput;
  2. time to threshold, 3 thresholds × 2 comparisons (defaults and tuned);
  3. final score.
- **Missing data** comes from crashes, censored at the exit time. Each analysis states how it treats them.
- **Ties** are decided after rounding to 9 decimals.
- **Reporting:** every number in RESULTS.md is labelled measured, calculated, estimated or pending. Results from
  hardware that has not run are pending, never estimated from other hardware.

## 10. Stopping and success criteria

No result is dropped. The comparison is declared complete only when both platforms have run every confirmatory track
and the CUDA parity gate (§3) has passed. Until then RESULTS.md reports the Metal side as measured and the CUDA side
as pending.

## Thresholds

The thresholds were set from the development-seed pilot: MetalPuffer's defaults on `puffer_breakout`, seeds 1–3, with
every checkpoint evaluated as above (`results/pilot/`).
- Every pilot run sat at a mean score of 5–7 for its first 20–30M steps, then rose to 90–146 by 55M steps.
- Uniform random play scores 0.6.
- Bricks are worth 1, 4 and 7 points by row pair, so the bottom two rows hold 36 points, one wall 432 and two walls,
  the game's maximum, 864.

| Level | Mean evaluation score | Why there | Pilot runs reaching it |
|---|---|---|---|
| Early | 20 | well above the 5–7 plateau every pilot run sat on | 3 of 3 |
| Intermediate | 50 | more than all 36 bottom-row points | 3 of 3 |
| High | 100 | the top of the pilot's range at 55M steps | 1 of 3 |

These are the primary thresholds. The pilot could only run MetalPuffer, because PufferLib needs an NVIDIA GPU, and
PufferLib may go far beyond them. So a secondary ladder is fixed now as well: 200, 432 (one wall) and 864 (the
maximum). It is reported descriptively, with Kaplan–Meier curves and success rates and no hypothesis tests. That way
where the primary thresholds sit cannot hide what happens above them.

## Amendments

### 1. 2026-12-16: diverged policies, and peak memory on Metal

Made after Metal Track B trials 01, 19 and 12 had run, and before any confirmatory run. Both changes apply to both
engines.

**Diverged policies.** Trial 12 (MinGRU 512 × 5, learning rate 0.0218) diverged:
- its losses became NaN in its second iteration;
- MetalPuffer stopped with exit status 1 after its third iteration, and saved a checkpoint with non-finite weights.

The plan did not say how to score such a checkpoint. The evaluator would have sampled action 2 whenever the logits
were NaN, giving a broken network a score. The runner stopped instead, because MetalPuffer had written `nan` into its
JSON log. From now on:
- **No score.** A checkpoint whose policy gives a non-finite logit for any decision it takes has no score. The
  evaluator stops at the first such decision and reports it (exit status 3).
- **Thresholds.** Such a checkpoint reaches no threshold. Earlier checkpoints of the same run keep their scores and
  crossings.
- **Track B.** A trial whose final checkpoint has no score ranks below every trial whose final checkpoint has one,
  as a trial without a final score already did.
- **Track C final score.** Each arm reports how many runs have no final score. The tests use the runs that have one.
  A sensitivity analysis repeats them with those runs scored 0, and both are reported. Success rates and
  time-to-threshold analyses include every run.

The new evaluator was checked against the old one on a finite policy. Trial 01's final checkpoint scores 6.98046875
under both, and every field of the result is identical except the evaluator's run time. The tuning session resumes
with the corrected runner and evaluator, which evaluate trial 12 first. `session.json` records the code and binaries
of each resume.

**Peak memory on Metal.** On macOS the process resident set leaves out memory the GPU driver maps for a process, so it
misses Metal buffers. One iteration of trial 12's configuration peaked at 0.058 GiB resident, but at 2.349 GiB of
physical footprint. Peak memory is now measured as follows:
- **Metal:** the process's lifetime peak physical footprint (`proc_pid_rusage`, `ri_lifetime_max_phys_footprint`),
  read after the process exits and before it is reaped. In unified memory it covers both CPU and GPU allocations. The
  resident set is still recorded.
- **CUDA:** unchanged. The host resident set and the process's device memory are reported separately and as a sum,
  the closest analogue of the footprint. Tables name which measure each number is.

Trials 01, 19 and 12 ran before this change and have no footprint. Track B does not use memory.

### 2. 2026-12-16: where PufferLib's Track B trials are evaluated

Made before any CUDA run.

The tuned arm has to be chosen inside the CUDA session. Only then can it run on the same GPU as the other arms,
interleaved with them, as section 6 requires. If every trial's checkpoints went to the Mac for evaluation, the arms
would be split across two sessions, perhaps on two different rented machines. So:
- **Track B on CUDA.** PufferLib's 24 trials are evaluated on the CUDA machine's CPU. The evaluator is built there
  from the same source and follows the same protocol: the curve protocol, stopping at the first crossing. The trials
  are development data and are reported as such.
- **Cross-machine check.** The evaluator is not bit-identical across machines. The reference env calls the host's
  libm for `sinf` and `cosf`, and compilers fuse multiply-adds in different places, so in this chaotic game episodes
  can part ways. `verify.py` re-evaluates on the Mac the checkpoints that pruning keeps: each trial's final checkpoint
  and its first to reach the tuning threshold. It reports every difference, and whether the selection would have
  changed.
- **Confirmatory runs.** Every confirmatory checkpoint of both engines is still evaluated on the Mac, as section 5
  requires.
- **Known risk.** If the tuned arm's network is large, its checkpoints may be too large to copy in full. Any change of
  procedure that this forces will be a further dated amendment, made before those runs are evaluated.

### 3. 2026-12-16: how the analysis settles what section 9 leaves open

Made before any confirmatory run, while writing `analysis/comparisons.py`, and before any data it will analyse existed.
- **Direction.** Every comparison is of MetalPuffer against PufferLib. Differences and effect sizes are MetalPuffer
  minus PufferLib, and the speedup ratio is MetalPuffer's mean over PufferLib's, so a ratio below 1 means PufferLib
  is faster. Its interval is BCa: a two-sample jackknife for the acceleration, each engine's runs left out in turn
  (as `scipy.stats.bootstrap`).
- **One test enters each Holm family per comparison:**
  1. Throughput: Welch's t test on Track A's steady-state SPS and on its end-to-end SPS (2 tests).
  2. Time to threshold: the log-rank test, for defaults and tuned at each primary threshold (6 tests, as §9 says).
  3. Final score: Welch's t test, for defaults and tuned (2 tests).

  Mann–Whitney U, the KS test, Fisher's exact test, TOST and the effect sizes are reported beside them as supporting
  analyses, with unadjusted p values, labelled as such.
- **The RMST horizon.**
  - A run's run time is from launch to exit, so τ is the shorter of the two arms' longest launch-to-exit times.
  - A Kaplan–Meier curve that is still above 0 at its last observation is unknown past that point. When that point is
    earlier than τ, τ stops there, and the report names the arm that set it (the rule of R's `survRM2`). A curve
    that has reached 0 stays 0, so τ can pass its last observation.
  - In the bootstrap, a resample's curve keeps its last value past its last observation. This affects only resamples
    that lose their longest runs.
- **Partial data.** A comparison for which one engine has no runs of that kind is reported as pending, with no p
  value. The tests that do have data keep their places in their family's Holm correction.

### 4. 2026-12-16: throughput against model size (exploratory)

Made before any run of it and before any confirmatory run, after 14 of the 24 Metal Track B trials had run.

The report has to chart throughput against model size, and section 8 measures throughput at one model size only. So
one exploratory block is added on each platform:
- **Workload:** Track A with the MinGRU hidden size set to 32, 64, 128 and 256. Everything else is Track A: 4 layers,
  4,096 agents × 32 steps and the 54,919,168-step budget. At 32 this is Track A's configuration, but these runs belong
  to this block and are not pooled with Track A's.
  - MetalPuffer: Track A's arguments, with `--hidden` set to the size.
  - PufferLib: Track A's arguments plus `--policy.hidden_size=` the size. As for every override, the runner checks
    that the run log resolved it.
- **Runs:** seeds 301–303 at each size, so 12 runs per engine, in one order shuffled by section 6's rule. No
  checkpoints and no evaluation.
- **When:** on each platform, after the confirmatory runs and the sustained block: the `sizes` phase on the Mac and the
  `sizes` stage on CUDA.
- **Why it stops at 256:** on the Mac, Track B trial 05, a one-layer MinGRU 512 wide, trained at 0.13M agent steps/s.
  At that rate the budget takes 7 minutes, and a four-layer network of the same width would be slower still. Three
  seeds at 512 would take well over 20 minutes.
- **Analysis:** descriptive only. Each run's steady-state rate (section 8) is reported and charted, with the median at
  each size. Nothing is tested and nothing enters a Holm family. The block measures speed, not learning.

### 5. 2026-12-16: native evaluation of the final checkpoints (sensitivity analysis)

Made while the Metal confirmatory runs were training, before any of their checkpoints was evaluated and before any
CUDA run.

**Why.** The evaluator check (`runner/check_evaluator.py`, its rule fixed before it ran;
`results/evaluator_check/20261216T145025Z-8f293a9/`) compared MetalPuffer's own GPU evaluation with the evaluator on
two Track B checkpoints. Trial 10's MinGRU passed. Trial 08's MLP failed: MetalPuffer's own evaluation gave it a mean
score of 15.98 and the evaluator 15.47, and the 90% interval of the difference, +0.22 to +0.80, does not lie inside
the margin of ±0.77 (5% of the evaluator's mean). The diagnosis since then is development data:
- **Not the policy code.** On 16,384 observations recorded by MetalPuffer's GPU evaluation, the evaluator's CPU
  network chose the GPU's greedy action every time, and its sampling matched the GPU's action frequencies.
- **Not the protocol or the build.** Playing as the GPU evaluation plays (64 envs × 200 episodes), seeding the envs as
  the GPU seeds them, evaluating on the GPU in fp32 instead of fp16, and using the reference's strict build instead of
  fma each leave the gap, or change it by less than the noise.
- **Not the observations.** The Metal port rounds them to bf16, as breakout.cu does.
- **What is left is the env's arithmetic.** The reference env calls the host's libm `sinf` and `cosf`, which are
  almost always correctly rounded. The Metal port calls Metal's `precise::sin` and `precise::cos`, which are not on
  about 46% of paddle angles, with errors up to 3 ulp, and breakout.cu on an NVIDIA GPU calls CUDA's. The launch
  angle's sine alone differs by 1 ulp, so the two envs' trajectories part at the first launch. Given the same sin and
  cos values, the port is bit-identical to the reference over 136M transitions.

A trained policy may rely on details of the env it trained in, such as exact bounce angles. If it does, the evaluator
scores each engine's policies away from home, by an amount that depends on how far that platform's arithmetic is from
the host's. That could favour either engine. A native evaluation measures it directly.

**What.**
- **The primary analysis is unchanged.** Every score that sections 5 and 9 use still comes from the evaluator.
- **Native evaluation.** The final checkpoint of every confirmatory Track C run of both engines (defaults and tuned,
  60 per engine) is also played in its own engine's env, on its own platform's GPU: MetalPuffer's in the Metal port
  on the Mac mini, PufferLib's in breakout.cu on the CUDA machine. The tool is the parity harness's `--mode native`
  (`parity/native_eval.hpp`).
  - The policy runs on the CPU through the evaluator's code. Actions come from the evaluator's sampler, random draws
    and held-out launch coin flips. The protocol is the final-score protocol: 1,024 envs, seed 900002, one episode
    each, step cap 36,000.
  - In the same process and with the same draws, every env is also played in the reference env, so each native
    episode has a paired reference episode. On the Mac this reference side must reproduce the evaluator's episodes
    exactly, and the harness checks every reference episode's reward sum against the score upstream logged.
  - Observations reach the policy in the format its engine trained on: fp16 for MetalPuffer, bf16 for PufferLib.
- **Reported for each engine and arm,** descriptively, with 95% t intervals over runs:
  - the mean native score;
  - the native score minus the evaluator's score of the same checkpoint;
  - the share of envs whose two copies never diverged, and the median step at which the others did.
- **The final-score comparison** of section 9 (Welch's t test and TOST) is repeated on the native scores. It is
  labelled a sensitivity analysis, its p values are unadjusted, and it enters no Holm family.
- **If an arm's native-minus-evaluator difference has a 95% interval that excludes 0,** the report says so beside
  every evaluator-based result for that engine, final scores and times to threshold alike.
- **Curves and thresholds stay on the evaluator.** Playing every checkpoint natively would double the evaluation work
  on each platform, the rented GPU included, and the final checkpoints are enough to measure the effect.
- **The evaluator check's two checkpoints** are played natively as well, for the diagnosis, and reported as
  development data.

### 6. 2026-12-16: activity on the Mac during its confirmatory session

Made during the session `confirmatory-20261216` (started 07:21:43 PST), before any of its checkpoints was evaluated
and before any CUDA run.

Section 7 asks for an idle machine. For the session's first 26 minutes it was not:
- **07:26:34–07:47:40:** a diagnostic evaluation for amendment 5 ran on the CPU, one process at a time, at background
  priority (`taskpolicy -b`, which keeps it on the efficiency cores).
- **07:29–07:46:** short evaluator runs, compiles at `nice -n 19` and CPU tests of amendment 5's tool.
- **About 07:46, during run 16** (a tuned run launched at 07:44:57): one test trained a tiny MetalPuffer policy on the
  GPU, 4,096 agent steps in about a second. A test filter selected it by mistake.
- **During some of this time:** a separate agent session building the Admiral port compiled at low priority and ran
  CPU-only tests, with no GPU use. It was asked to stop at 07:47.
- **Throughout:** the desktop session's own processes, including the window server and a web browser.

MetalPuffer used about 1 s of CPU in each 163 s tuned run, so it hardly competes for the CPU. The possible channels
are the shared GPU, memory bandwidth and heat.

**Handling:**
- The primary analysis keeps every run, as section 10 requires.
- Runs 1–16 (launched before 07:47:40) are flagged in the data. Every Metal throughput and time-to-threshold result is
  also reported without them, whichever way that moves it.
- Run 16 is flagged on its own as well, for the GPU overlap.

### 7. 2026-12-16: more activity on the Mac during its confirmatory session

Made during the session `confirmatory-20261216`, before any of its checkpoints was evaluated and before any CUDA run.
The operator had seen the wall times of runs 1-30 when writing it; the rule below depends only on the record of
activity.

Amendment 6 took the activity to have stopped at 07:47:40. It resumed at a lower level:
- **07:55:37-08:07:22:** unit tests of the analysis code and of amendment 5's runner, and three rounds of mutation
  tests of them: plain Python, one process at a time, at background priority (`taskpolicy -b`), with no GPU work and
  no compiles. Eleven commands ran for a second or more, the longest for 18 s, about 55 s in all. The times come from
  the transcript of the agent session that operates the benchmark.

**Handling:**
- Runs 24-30, whose intervals overlap that window, are flagged as well. They join amendment 6's flagged runs, and
  its sensitivity analysis leaves them out too. Everything else in amendment 6 holds: the primary analysis keeps
  every run.
- From 08:07:22 until the session ends, nothing runs on the Mac but reads and edits of files, besides the desktop
  session's own processes and the operating agent's terminal.

### 8. 2026-12-17: the CUDA parity gate tests the logic with fused multiply-adds off on both sides

Made on 2026-12-17, after the CUDA parity gate failed and before any PufferLib training result was looked at. The
owner approved it. Read before it was written: the parity reports and the diagnostics below. Not read: any line or
file of a training run. From the failure on, the session's log was watched only for stage headers, a count of
finished runs and errors, because each run's line gives its wall time for a fixed budget.

**What happened.** The session `cuda-20261217T165648Z` ran the battery on one RTX 5090 (report
`parity/20261217T165654Z`). Six runs failed their declared expectation:
- lockstep, matched, 8,388,608 transitions each: 118 were not bit-exact with the tracker policy and 36 with the
  mixed one; random and sticky were exact;
- edge, matched, 24,576 transitions per kind of state at 3 steps and 131,072 at 16: 67 and 72 at brick corners; in
  both, 110 at walls, 24 at the paddle, 1 with a lost ball, 1 at the last brick and 15 from random states;
- free-running, matched: 178 of 4,096 envs diverged with the tracker policy and 53 with the mixed one.

Every lockstep and edge difference was in float fields only: the ball's position, and at the paddle also its
velocity, by up to 1,024 ulp. No integer field, brick, reward or terminal flag differed, and no observation differed
where the state matched. The diverged free runs still ended the same episodes with the same scores on both sides:
756 episodes with a mean score of 445.263228 (tracker), and 51,127 with 3.534512 (mixed). So section 3's second
condition held and its first did not. As section 3 requires, the session stopped. It was resumed with
`--continue-without-parity`, so under section 3 as written every CUDA result of it is not comparable. The battery it
reran on resuming (`parity/20261217T170730Z`) reproduced every count.

**Why** (measured on the same machine; the raw data are kept with the session's records). A matched run gives the
reference the GPU's `sin` and `cos` values and builds it with `-ffp-contract=fast`, to fuse multiply-adds as nvcc
does by default (`--fmad=true`, which is how PufferLib builds the env). On Linux the reference's compiler is GCC: the
Makefile selects clang only on macOS. Scratch builds of the same harness then showed:
- rebuilt as the session built it, the harness reproduced every count;
- with the reference built by clang instead, the matched runs differed more: 4,870 tracker transitions, and 1,338
  even with random actions;
- with fused multiply-adds off on both sides (the harness and `breakout.cu` compiled with `nvcc -fmad=false`, the
  reference with `-ffp-contract=off`), every matched run was bit-exact: all 33,554,432 lockstep transitions over the
  four policies and all 933,888 edge transitions. In the tracker and mixed free runs, all 4,096 envs never diverged
  over 4,096 steps.

The logic is the same. What differs is which multiply-adds are fused, and no build of the reference reproduces
nvcc's choices. The matched runs were meant to test the logic, and with fusion on they cannot.

**From now on, for the CUDA backend:**
- **The logic gate.** The matched runs that must be bit-exact (lockstep with all four policies, edge at 3 and 16
  steps) or must never diverge (free-running with all four policies) run with fused multiply-adds off on both sides.
  They use the build `unfused`: the harness and `breakout.cu` compiled with `-fmad=false` and linked with the strict
  reference.
- **The env PufferLib trains in.** The matched runs of the build PufferLib uses (nvcc's default fusion against the
  `-ffp-contract=fast` reference) stay. Section 3's second condition is checked on them: no lockstep or edge
  transition may differ in an integer field, a brick, the reward or the terminal flag. Their float-only differences
  and the divergence of their free runs are reported, not gated.
- **Unchanged:** the natural runs, the Metal and emulated batteries, and the native evaluation (amendment 5), which
  plays the build PufferLib trains with.

**Comparability (sections 3 and 10).** A CUDA session's results are comparable when its parity stage passes under
this amendment. `cuda-20261217T165648Z` ran its gate before the amendment. For that session the amended battery runs
once, at the commit that implements this amendment, on the same machine with the same PufferLib checkout, in a
separate session that runs only the doctor, fetch, build and parity stages. If it passes, the session's results are
comparable under this amendment; if it does not, they are not comparable. RESULTS.md reports both readings: not
comparable as pre-registered, and the reading under this amendment.

### 9. 2026-12-17: PufferLib's log setting, canaries, and a new CUDA session

Made on 2026-12-17. Session `cuda-20261217T165648Z` was then in its tuning stage: 6 of its 24 trials had trained,
and it had made no selection and no confirmatory run. The owner approved it.

Read before it was written, all from that session:
- its log's stage headers and per-run lines;
- each finished trial's exit code, wall time and `job.json`;
- the last lines of trial 17's `stdout.log`: its training dashboard and the failed assertion;
- the checkpoints each trial kept, and which of trial 17's checkpoints were being evaluated.

Two results follow from those. Five trials kept one checkpoint each after pruning, so none of them reached the tuning
threshold before its last checkpoint. Trial 17's first 30 checkpoints did not reach it. No `evals.json` was opened.

**What happened.** Every PufferLib run in the session trained its whole budget and saved every checkpoint. Then it
stopped at an assertion in `run_train`, `sweep.downsample must be in [1, TRAIN_RESULT_MAX_POINTS]`
(src/pufferl.cu:3214).
- At the pinned commit, `TRAIN_RESULT_MAX_POINTS` is 64 (src/pufferl.cu:2498). Section 5 passes
  `--sweep.downsample=100`.
- The process ended on SIGABRT (exit −6) before writing its run log, `<log_dir>/breakout/<run_id>.ini`
  (src/pufferl.cu:3275 and 3367). All 6 finished trials ended this way.
- Track B's selection uses only checkpoints and their file times (`runner/select_tuned.py`). Those were complete, so
  the trials could still be ranked.
- Without the run log, the analysis has no PufferLib clock: no steady-state rate, cold start or timing breakdown
  (`analysis/runs.py`, `analysis/timing.py`). A run whose exit code is not 0 has not completed, so it has no
  end-to-end rate either.
- The runner's check of the resolved configuration (section 5) found no log. It recorded nothing and did not say so.
- Left as it was, no PufferLib confirmatory run would have had a throughput figure. That is a fault of the harness,
  not of PufferLib.

Section 5 says the setting "changes only how finely PufferLib's log records its metrics, not training". That holds,
but PufferLib accepts at most 64. No test checked the value against PufferLib's source, and this session's trials were
the runner's first PufferLib training runs.

**From now on:**
- **The setting.** Every PufferLib run passes `--sweep.downsample=64`, the finest log PufferLib accepts at the pinned
  commit. Its own default is 5. PufferLib reads the setting only after training (src/pufferl.cu:3213 and the run
  log's `[metrics]`), so training is unchanged. METHOD.md's "100 here" becomes 64.
- **Canaries.** Before the first pending run of tuning, confirmatory and sizes, the runner runs one canary of each
  kind of job the stage will run.
  - A canary has that kind's own arguments and a budget of 2,097,152 steps: at least two rollouts, and never more
    than the stage's own budget.
  - PufferLib must end it by itself with exit 0. Its run log's `[metrics]` must have `agent_steps` and `uptime`, read
    as the analysis reads them. If the kind keeps checkpoints, the canary must have saved one.
  - If a canary fails, the session stops before any measured run.
  - Canaries are checks, not results. They are kept in `canary/<stage>/` and never analysed. The dry run lists them.
- **Unchanged: a measured run that ends without a run log.** It is recorded and analysed as before: a run whose exit
  code is not 0 has not completed. Under a given configuration, a crash is a result. The canaries separate it from a
  fault of the harness.
- **The session.** `cuda-20261217T165648Z` stops before its selection. Its records are kept and reported as a session
  that was stopped. None of its trials is used.
  - Before the new session, one run of each kind of job runs once on the same machine, outside any session, and the
    Mac's analysis reads each one. RESULTS.md reports it.
  - The new session runs every stage on the same rented machine, at the commit that implements this amendment, and
    without `--continue-without-parity`. Training starts only if amendment 8's gate passes.
- **Amendment 8's separate session is not needed.** The new session's own parity stage runs amendment 8's battery
  before any training. RESULTS.md still reports both readings of that battery:
  - section 3 as written, which holds the fused matched runs to bit-exactness;
  - amendment 8.
- **A large tuned network.** Amendment 2's known risk still holds: the tuned arm's checkpoints may be too large to
  copy in full. The procedure for it will be a further amendment, written before the new session's selection is known.

### 10. 2026-12-17: CUDA's tuned network is one the rented machine can measure

- **What was measured.** The evaluator's cost per agent step on the GPU machine's CPU, with 15 evaluations at once,
  from the stopped session's `evals.json`: 9 µs at hidden 32 × 1 layer, 50 at 64 × 3, 248 at 128 × 5, 278 at 128 × 6
  and 2,606 at 512 × 5. It grows with hidden² × layers.
  - Amendment 5's native play runs each of the 30 tuned runs' final checkpoints for 1,024 episodes, on 15 workers.
    At the defaults run's episode length at the end of training (14,934 steps in the smoke check), that is an
    estimated 2.4 h at 128 × 6 and 22 h at 512 × 5.
  - Ten of the 24 trials (05, 06, 07, 08, 12, 14, 17, 18, 21 and 24) have larger networks: an estimated 5 to 100 h
    of native play each. Trials 17 and 21 would also write an estimated 76 to 115 GB of checkpoints, more than the
    machine's disk or the copy-back holds.
- **The rule.** The owner chose it on 2026-12-17, before the new session's selection was known. CUDA's tuned
  configuration is the best trial by Track B's objective among the trials whose hidden_size² × num_layers is at most
  131,072 (128 × 8, or 256 × 2). That keeps the tuned arm's checkpoints within the copy-back and its native play
  within about 3 h. MetalPuffer's selection is unchanged.
  - A trial over the bound is trained as planned but not evaluated, since it cannot be chosen. Its `not_scored.json`
    records why, and every checkpoint it wrote with each file's hash. Only its final checkpoint is kept.
  - A trial evaluated before this amendment keeps its evaluation. It still cannot be chosen.
  - `verify.py` leaves trials over the bound out when it checks the selection on the Mac.
- **What it costs.** If PufferLib's best configuration is a larger network, the tuned arm understates PufferLib.
  RESULTS.md says so next to the tuned figures, with every trial's training figures from its run log (rate and
  training return), which need no evaluation.
- **The session.** `cuda-20261217T212322Z` trained its first 6 trials under the plan as it stood. It was stopped
  during trial 17's evaluation, which was not finished, and resumed at the commit that implements this amendment.
  RESULTS.md reports this. Outside the benchmark, an operator's guard checks the pick against the same limits with
  the trial's own measured evaluation speed, and stops the session if it is over them.

### 11. 2026-12-18: the CUDA checkpoints' file times lost their sub-second part, so times on the RTX 5090 are reconstructed

The owner chose this on 2026-12-18 from three options: this one, renting a machine again to rerun the confirmatory
stage, or reporting the engine-clock time alone. All training on both platforms was finished and the Mac was still
scoring the CUDA session's checkpoints. The plan's text above is unchanged. Where this amendment differs from it, the
amendment applies to a session whose checkpoint times were lost, which is `cuda-20261217T212322Z`.

- **What was known when it was written.** The Metal side's results, reported since 2026-12-16; each CUDA run's
  duration and engine clock; and the first eight scores of one CUDA run, seen while diagnosing the defect. No CUDA time
  to a threshold and no comparison of the two engines had been computed: `compare.py` stopped on the defect before it
  wrote anything.
- **What was lost, and why.** §5 times a checkpoint by its file's modification time.
  - The session was copied from the rented machine with `rsync -a`, as the archive stage prints it. The Mac's rsync
    speaks protocol 29, which carries modification times in whole seconds. So every confirmatory checkpoint of the
    session arrived with a whole-second time.
  - The machine was destroyed after the checksums were verified and before anyone looked at the times, so they cannot
    be read again.
  - PufferLib's runs last 1.1 to 1.2 s (defaults and Track A) and 3.3 s (tuned) from launch to exit, so a
    whole-second time does not place a checkpoint within its run. Of the first 1,590 checkpoints scored, 494 appear to
    precede their run's launch.
- **What is unaffected.**
  - Every score: the evaluator reads a checkpoint's bytes, and the checksums match.
  - Every rate and resource figure: they come from the engines' logs, the runner's record and the samplers.
  - The Metal session: its files never left the Mac, and its times keep their sub-second part.
  - Track B's selection on CUDA: its trials were evaluated on the rented machine (amendment 2), where the times were
    read before any copy.
  - The native evaluation (amendment 5) and the size sweep (amendment 4), which use no checkpoint time.
- **What survives for a CUDA run.**
  - Its launch and exit times, measured by the runner on the rented machine (`job.json`).
  - PufferLib's own clock against agent steps, from its run log. A run this short logs few distinct points, far fewer
    than its 64 bins: the defaults, Track A and sustained runs have 2, the first at 86% to 95% of the budget, and the
    tuned runs have 5, the first at 22%.
  - The whole second of each checkpoint's file time.
- **The engine clock at a checkpoint**, for both engines: the clock at the checkpoint's step, interpolated between the
  log's points, with zero steps at zero seconds as a point of every clock.
  - Before the first log point this assumes a steady rate from the clock's zero. For the CUDA defaults and Track A
    arms that covers most of a run: the clock at a checkpoint is its steps divided by the run's mean rate up to its
    first log point.
  - What supports the assumption: in every CUDA run the rate before the first log point is within 3% of the rate
    after it, and within 0.7% in the tuned runs, whose points are 0.6 s apart. The whole seconds test it further
    (below).
  - MetalPuffer logs every iteration, so none of its checkpoints is before its first log point.
- **The primary time to a threshold**, for this comparison: the engine clock at the first checkpoint whose mean
  evaluation score is at least T, for both engines, so start-up is left out on both sides.
  - A run that never reaches T is censored at its engine clock's last log point.
  - Family 2's six log-rank tests (amendment 3) use this time, and so do the Kaplan–Meier curves, the RMST and the
    secondary ladder.
  - For the RMST, a run's run time is its engine clock at its last log point. Amendment 3's horizon rule is otherwise
    unchanged.
  - The two engines' clocks differ (METHOD.md, Clocks): PufferLib's leaves out its CUDA graph capture, and
    MetalPuffer's includes its pipeline compiles on first use. Both differences favour PufferLib.
- **Launch to threshold**, §5's primary time, is reported as well. It is not a headline number.
  - MetalPuffer: measured, as §5 defines it.
  - PufferLib: calculated and marked as reconstructed, as two bounds for each checkpoint.
    - Lower bound: the engine clock at the checkpoint. The clock cannot start before launch.
    - Upper bound: the engine clock at the checkpoint, plus all of the run's time outside its engine clock (launch to
      exit, less the clock at its last log point). PufferLib only ever moves the start of its clock forward, so the
      clock never runs faster than the wall clock, and the checkpoint was written before the process exited.
    - A run that never reaches T is censored at its exit, as before.
  - Every comparison of MetalPuffer with PufferLib on this time is run twice, once with each bound. These are
    sensitivity analyses, and their p values are outside the Holm families. Wherever one figure is quoted, it is from
    the lower bound, the one that favours PufferLib, and RESULTS.md says so.
  - §5's secondary time (launch to threshold, less start-up) equals the engine-clock time on the CUDA side under either
    bound, so it is not reported separately there. PufferLib's cold start is not measurable: it lies between 0 and the
    run's time outside its engine clock.
- **The whole seconds are used only to check the reconstruction**, never in a comparison.
  - The copy truncated each file time to its whole second. For a run, the offset from launch to the zero of its engine
    clock (start-up and capture) must put every checkpoint inside its own second. The offsets that do so form a window.
    It is at most 1 s wide, and at most one checkpoint interval wide where two consecutive checkpoints fall in
    different seconds.
  - A run is consistent when its window is not empty and overlaps the range the two bounds allow. `compare.py`
    reports how many runs are not, and `verify.py` fails on any.
  - RESULTS.md reports each arm's windows, and whether they move with the step at which the second changes. Under a
    steady rate they do not.
- **The decision rule**, fixed here before the comparison is computed. The conclusions are these, on launch to
  threshold, for each arm (defaults and tuned) and each primary threshold:
  1. which engine has the smaller RMST;
  2. whether the 95% interval of the RMST difference excludes 0;
  3. whether the log-rank test is significant at 0.05 after Holm's correction over that bound's six tests;
  4. which engine has the smaller Kaplan–Meier median, and this one also at each threshold of the secondary ladder.

  If any of them differs between the lower and the upper bound, the comparison is not reported. `compare.py` stops
  with an error that names what changed, the owner is told, and the confirmatory stage is run again on a rented
  RTX 5090 with the times recorded on that machine.
- **What it costs.**
  - The 5090's launch-to-threshold times are bounds, 0.47 to 0.58 s apart, not measurements.
  - In the defaults and Track A arms the log alone cannot check the steady-rate assumption.
  - Start-up is no longer inside the primary time. MetalPuffer's cold start is still measured and reported, and
    PufferLib's is only bounded.
- **So that it cannot happen again.**
  - Each runner records every checkpoint's modification time in `job.json` when the run ends, on the machine that ran
    it. The evaluator and the analysis use the recorded time. A session recorded before this amendment has none, and
    its file times are used, which is right for the Metal session.
  - The archive stage writes every file's modification time beside its checksum, and `verify.py` checks both after a
    copy.
  - A session whose checkpoint times were lost says so in `times_lost.json`, in its directory. The analysis then
    reconstructs its times as above, after checking that every checkpoint time in it is a whole second. It drops no
    checkpoint. It stops, and says how to declare the loss, on a session that does not say so and holds a
    checkpoint timed before its run's launch.
