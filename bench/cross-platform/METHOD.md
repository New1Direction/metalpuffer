# Method

[BENCHMARK_PLAN.md](BENCHMARK_PLAN.md) says what is measured and how it is analysed. This file says how each part
was built, and how each part was checked. Every check named here is a test in `tests/` or a report in `results/`.

## 1. The task

### The ports

PufferLib's Breakout exists in two versions that differ: `ocean/breakout/breakout.cu` for its GPU trainer and
`breakout.h` for its CPU path ([compatibility.md](compatibility.md) §1). MetalPuffer's own Breakout is a smaller,
different game. So the benchmark adds a new env, `examples/puffer_breakout.metal`: a MetalPuffer GPU env plugin that
follows `breakout.cu` operation by operation. MetalPuffer's own Breakout is unchanged.

The port keeps the CUDA source's:
- geometry, collisions, paddle and ball speeds, ball acceleration and scoring;
- lives (6 balls), terminals, and resets inside the frameskip loop;
- launch coin flips: xorshift32, env i seeded with i + 1, whatever the run's seed;
- observation normalisation and bf16 rounding;
- an upstream defect: observation slots 8 and 9 are never written, so they read 0 (compatibility.md).

`examples/puffer_squared.metal` ports `ocean/squared/squared.h` the same way, statement by statement, including
glibc's `rand_r`, which PufferLib's Linux builds use. Each port names its upstream file and commit and carries
PufferLib's MIT notice.

`examples/puffer_admiral.metal` ports `ocean/admiral/admiral.cu`, PufferLib's other native CUDA env with a known
configuration, kernel by kernel: the step, the single-thread curriculum update that follows every step, and the
observation kernel, in upstream's arithmetic order. It is not a MetalPuffer plugin, because the plugin contract cannot
express Admiral's 15 action branches, so its parity harness compiles and dispatches it. As configured, neither engine
can train Admiral on a GPU env (compatibility.md §1): the port serves parity and env-only throughput.

### The reference

The reference compiles PufferLib's own source on the host CPU, unmodified:
- `reference/pufferlib/` holds the upstream files at the pinned commit, byte for byte. Their SHA-256 hashes are in
  `reference/MANIFEST.sha256`, and every build and every parity run checks them.
- `reference/shim/` supplies just enough of `cuda_runtime.h`, `cuda_bf16.h` and `raylib.h` for `breakout.cu` to
  compile as C on the CPU. Each kernel becomes a plain function, and every thread of a launch runs in index order.
- `reference/breakout_ref.c` wraps the result in a small stepping API. `tests/test_breakout_ref.c` checks it
  against values worked out by hand from the source.

The reference is built twice:
- with `-ffp-contract=off` (strict);
- with `-ffp-contract=fast` (fma), which fuses multiply-adds as nvcc and the Metal compiler may.

### Parity

`parity/run_breakout_parity.py` runs the Breakout battery and writes `parity_report.json`, with every run's raw output,
under `results/parity/breakout/<backend>/`. Each run starts from the same states as the reference.

| Run | What it shows |
|---|---|
| trig | how accurate the device's `sin`/`cos` and the host's libm are, on 16,777,216 paddle angles across the range Breakout uses |
| lockstep | the port and the reference step from identical states, every step. In matched runs, every value must be bit-identical |
| edge | adversarial states, each stepped 3 or 16 times: brick corners, walls, paddle edges, lost balls, the last brick, random states |
| free | each side runs its own trajectory. The battery reports the first divergence of every env, then tests statistical equivalence |

Runs use four action policies: random, sticky, a ball tracker that keeps rallies long, and a mix of these.

Runs come in two kinds:
- **Matched** runs give the reference the device's `sin` and `cos` values, and flush subnormals to zero, as Apple
  GPUs do. They test the logic. Every value must be bit-identical, and the battery fails otherwise.
- **Natural** runs change nothing. They measure the real numeric difference, and the battery explains its source.

Free-running natural runs are tested for statistical equivalence, with Welch TOST at a margin of ±2% of the
reference mean, α = 0.05 and Holm's correction across all tests. The margin and α were declared in the driver before
any run. The tests cover per-env reward, terminals, lives lost and paddle steps, and per-episode score and frames.

`parity/run_squared_parity.py` runs the Squared battery. Squared has no floating point, so every value of every run
must be bit-identical, including an exhaustive run over every agent cell, target cell, tick and action.
`tests/test_squared_parity.py` also checks the harness itself: each of 11 deliberately broken plugins fails, with
the field it breaks.

**CUDA.** `cuda/breakout_parity_cuda.cu` runs the same battery against `breakout.cu` itself, compiled by nvcc for the
GPU. `run_cuda.sh` runs it before training. The RTX 5090 session passed amendment 8’s gate with fusion
disabled for bitwise comparison and no discrete differences in the training build. The original fusion-on
bitwise criterion failed. [Section 4](RESULTS.md#4-numerical-parity-results) records both outcomes.

To test the CUDA harness without a GPU, it is built against a host emulation of the CUDA runtime
(`cuda/emu/`, `tests/test_cuda_emu.py`). That tests the tooling, and says nothing about any GPU.

`parity/run_admiral_parity.py` runs the Admiral battery against `admiral.cu` compiled verbatim for the CPU
(`reference/admiral_ref`). Its runs mirror Breakout's:
- lockstep, with random, sticky and purposeful play, a scenario that starts every ship at a wall, and runs that start
  the shared curriculum at mastered levels 19 and 20 of 20, where upstream's GPU and CPU envs assign levels
  differently and which play rarely reaches;
- free running, with episode statistics;
- self-tests of the comparison and of the speed check.

Matched runs give the reference the device's value of every `sinf`, `cosf`, `hypotf`, `asinf`, `sqrtf`, `fmodf` and
`remainderf` call, and on Metal flush subnormals to zero, as for Breakout. Every value must then be bit-identical.
The curriculum is one device-wide state shared by all games, so free-running statistics are like-for-like only while
its mastered level stays put; each run reports whether it moved.

The port also compiles as C++ (`parity/admiral_metal_shim.h`), so `tests/test_admiral_port_cpu.py` checks its logic
on any machine's CPU, and requires each of 10 deliberately broken ports to be reported. `cuda/admiral_parity_cuda.cu`
runs the battery against `admiral.cu` on an NVIDIA GPU. `run_cuda.sh` runs it after the Breakout gate and records its
result, but a failure stops nothing: the benchmark does not train Admiral.

What parity shows and what it does not:
- Matched runs show that the port computes what the pinned CUDA source computes, given the same floating-point
  results.
- Natural runs show how far the M4's arithmetic moves trajectories.
- CUDA uses a third implementation of `sinf`. The separate RTX 5090 battery measures its effect with the other
  arithmetic differences.

## 2. Training runs

### Commands

`runner/jobs.py` builds every training command, from `configs/tracks.json`, and no other code builds one. So the
plan, the runners, `verify.py` and the analysis agree on budgets, checkpoint spacing, seeds and order.
- **Order:** the SHA-256 of "20261216:" plus the run's name.
- **Budget:** the largest whole number of rollouts within 55,000,000 agent steps.
- **Checkpoints:** every ⌈1,048,576 / batch⌉ rollouts, plus the final one.

MetalPuffer gained one feature for the benchmark: `--save-every N`, for periodic checkpoints.
`tests/test_save_every.py` shows that a checkpoint saved this way equals one from a run stopped at that step.

### Measuring a process from outside

`runner/procs.py` launches each run as its own process and records:
- the host wall clock at launch and exit, which is the clock that file modification times use;
- the exit status;
- the process's own user and system CPU time and peak resident set, from `wait4`;
- on macOS, its lifetime peak physical footprint, from the kernel, read before the process is reaped. The resident set
  leaves out memory the GPU driver maps for the process, and the footprint counts it (plan, amendment 1).

A watchdog enforces the wall limit and the memory guard:
- **Wall limit:** 600 s for a Track B trial.
- **Memory guard:** the run stops if swap grows by more than 2 GiB, or free disk falls below 2 GiB.

The watchdog signals the child, but only the main thread reaps it, so a late signal cannot reach a reused pid.

### Clocks

Each engine's log gives (agent steps, seconds) pairs, and both engines wait for the GPU to finish before they write a
pair:
- MetalPuffer's `elapsed_s` starts just before its first iteration, so it includes shader compiles on first use.
- PufferLib's `uptime` starts after setup. The time it spends capturing CUDA graphs is added to its start time, so it
  is excluded. Each log entry follows a stream synchronisation in `rollout_finish` and after training
  (`src/pufferl.cu`).

PufferLib writes its metrics as bin means over at most `sweep.downsample` bins: 64 here, the most it accepts at the
pinned commit (plan amendment 9). The plan's 100 made every run fail an assertion after training, before it wrote its
log. The rates use bin differences, which a bin mean preserves when the rate is steady.

Steady-state SPS is Δ steps / Δ time, from the first log point at or after 10% of the budget to the last. End-to-end
SPS is the budget over the process's wall time.

Cold start is reported apart from the steady state (`analysis/timing.py`):
- **Cold start:** from launch to the zero of the engine's clock. It is a checkpoint's file time, less the engine's
  clock at that checkpoint's step, less the launch time, so only runs that write checkpoints have one.
- **Time outside the engine's clock:** the process's wall time less the engine's clock at its last log point, so
  setup, compiles before the clock, final saves and teardown. Every run has one.
- **Compile:** neither engine logs it on its own. MetalPuffer compiles its shader libraries from source and
  creates its generic pipelines before its clock starts (`src/metal_ctx.hpp`); pipelines specialized with function
  constants are compiled on first use, within it, so the first iterations are slower. PufferLib's graph capture
  is left out of its clock, so a capture before the first checkpoint falls in its cold start.

Time to threshold uses neither engine's clock. It is a checkpoint file's modification time minus the process launch
time, so both sides are timed with the same host clock. The secondary time (plan §5) subtracts the run's cold start,
so it runs from the zero of the engine's clock. It is described for each primary threshold and never tested.

That is the plan as written. The CUDA session's checkpoint files lost the sub-second part of their times in the copy
to the Mac, and its runs last 1 to 3 s, so plan amendment 11 changes this for the comparison:
- **Primary:** the engine clock at the first checkpoint that reaches the threshold, for both engines. A checkpoint
  before a run's first log point is timed at a steady rate from the clock's zero.
- **Launch to threshold:** measured for MetalPuffer. For PufferLib it is two calculated bounds: the engine-clock time,
  and that time plus all of the run's time outside its engine clock. Comparisons are run with each bound, and a figure
  quoted alone is from the lower bound, the one that favours PufferLib.
- **Check:** the whole second of each file time survived, and the reconstruction must agree with it.

### Sessions

A session is one directory per run, plus `session.json`, which holds:
- the binary's and the evaluator's SHA-256;
- the configuration's hashes;
- the order of runs and every resume.

At the end, the runner seals the session with SHA256SUMS. Evaluating the session later extends the seal, but only
after it checks every file the seal already lists. An interrupted run is set aside and rerun with the same seed, and
both attempts are kept.

The CUDA runner seals inside its archive stage and records that stage in `session.json` afterwards, so a finished
CUDA session's `session.json` is one record ahead of its seal. The check accepts exactly that: removing the archive
stage's record from `session.json` must give back the sealed bytes, and `verify.py` prints a note when it does. Any
other difference is reported as a changed file.

File times are kept apart from the files, since a copy can change them (plan amendment 11):
- When a run ends, its runner records every checkpoint's modification time in the run's `job.json`, on the machine
  that ran it. The evaluator uses the recorded times, and says in `evals.json` whether a run's times were recorded
  or read from its files.
- The seal has a second file, MTIMES, with every file's modification time. `verify.py` compares the files with it
  after a copy. Resealing keeps the recorded times and adds only new files.
- The sessions of 2026-12-16 and 2026-12-17 were recorded before this. The Metal session's files never left the Mac.
  The CUDA session's checkpoint times were truncated to whole seconds by the copy; it says so in `times_lost.json`,
  and the analysis reconstructs its times as the amendment sets out.

## 3. Evaluation

One independent evaluator (`eval/`) scores every policy of both engines. It does not trust either engine's own
evaluation:
- **Environment:** the reference, which is PufferLib's `breakout.cu` compiled verbatim.
- **Policy code:** each engine's own CPU inference code.
  - MetalPuffer: its runtime (`runtime/puffernet.h`), on a `.mpw` file converted from the checkpoint.
  - PufferLib: its `src/puffercpu.c`, included unmodified.
  - Both run the trainer's fp32 master weights. During training, the rollout runs with fp16 activations on Metal
    and bf16 on CUDA.
- **Protocol:** each env plays exactly one episode, so short episodes are not over-represented. Its launch coin
  flips come from the evaluation seed, which no training run uses.
- **Sampling:** actions are sampled from the softmax by inverse CDF. The random draw comes from a counter-based
  generator keyed by (seed, env, step), so a policy and a seed always give the same episodes.
- **Step cap:** an episode at 36,000 agent steps is truncated and flagged.
- **Where:** one machine evaluates every confirmatory checkpoint of both engines, so the reference env's
  arithmetic is identical for both.

How the evaluator was checked (`tests/test_eval.py`, `eval/eval_logits.c`):
- With all-zero weights, each engine's policy plays exactly like the uniform policy.
- Each env's logits are bit-identical in any batch size. MetalPuffer's runtime rounds differently in its SIMD and
  scalar paths, so the batch is padded to whole SIMD groups.
- Each env plays exactly the number of episodes it is asked to.
- A seed reproduces its episodes, and another seed does not.
- The step cap and its flag work.
- Uniform play scores like a random policy.
- A checkpoint of the wrong size is rejected.
- A policy with a NaN or infinite weight has no score: the evaluator stops at its first non-finite logit and reports
  it (plan, amendment 1).

In Track B, each trial's checkpoints are evaluated in step order, and evaluation stops after the batch in which one
first reaches the tuning threshold. Then every checkpoint but two is deleted, after its SHA-256, size and time are
recorded. The two kept are the final checkpoint and the first to reach the threshold.

### Native evaluation (plan amendment 5)

The evaluator plays every policy away from home: each engine trained in its own GPU env, and the reference env
computes with the host CPU's arithmetic. The parity harness's `--mode native` (`parity/native_eval.hpp`) measures what
that does to each engine's scores:
- **What it plays:** the final checkpoint of each confirmatory Track C run, in its own engine's env on its own
  platform's GPU, under the final-score protocol. `runner/native_eval.py` runs it on the Mac, and the CUDA runner's
  native stage on the GPU machine.
- **Pairing:** the policy is the evaluator's CPU code, with its sampler, random draws and launch coin flips. In the
  same process every env is also played in the reference env, so each native episode has a paired reference
  episode, and the harness records the step after which the two copies' states first differ.
- **Observations** reach the policy in its engine's training format: fp16 for MetalPuffer, bf16 for PufferLib.
- **Checks while it runs:** every reference episode's reward sum must equal the score PufferLib's code logged. On the
  machine that ran the evaluation, the reference side must reproduce the evaluator's final score, and the runner
  stops if it does not.
- **Its results are a sensitivity analysis.** The primary analysis still uses the evaluator.

How native mode was checked (`tests/test_native_eval.py`, on the host emulation of the CUDA harness, which is
bit-identical to the reference; `tests/test_native_eval_metal.py`, on the Mac's GPU;
`tests/test_native_eval_runner.py`):
- On the emulation, both sides play the same episodes, and the reference side plays exactly the evaluator's.
- On the Mac's GPU, the reference side still plays exactly the evaluator's episodes, for a uniform policy, a random
  PufferLib policy and a trained MetalPuffer policy, and some native episodes part from it. Each of these checks
  failed against a deliberately broken harness: launch coin flips drawn from the wrong seed, and divergence never
  recorded.
- A self-test option changes one env's first action on the native side only, and exactly that env is reported to
  part, after its first step.
- A step cap truncates both sides. A policy with a non-finite logit has no score. Options that would change how the
  reference plays (`--trig-sub`, `--ref-ftz`) are refused.
- The runner plays only each run's final checkpoint, with the final-score protocol, keeps no absolute path in its
  results, and stops when the reference side does not reproduce this machine's evaluation.

## 4. Tuning (Track B)

`runner/search.py` draws each parameter of trial i from its own stream: a hash of (20261216, i, parameter name). So:
- any machine reproduces a trial;
- trial i of both engines tests the same point wherever their search spaces overlap;
- widening one range changes no other draw.

The spaces are PufferLib's own declared sweep ranges (`config/default.ini`), plus each engine's native extras
(plan, Track B). `runner/select_tuned.py` ranks the trials by the plan's objective and writes the winner's
configuration. Trial results are development data, and no confirmatory analysis reuses them.

On CUDA, only a trial whose network has hidden_size² × num_layers of at most 131,072 can be chosen, so that the
rented machine can measure its tuned arm. The others are trained but not evaluated (plan amendment 10).

## 5. The CUDA side

`run_cuda.sh` is one command that takes a bare Linux GPU machine to a sealed, portable archive. Every stage is
recorded in `session.json`, and every stage can resume:

| Stage | What it does |
|---|---|
| doctor | checks the driver, nvcc, clang, NCCL, and every library PufferLib links, by linking a trivial program against each. A library present under another name gets a linker alias, through `LIBRARY_PATH`. PufferLib's files are never edited |
| fetch | clones PufferLib, checks out the pin, and checks every vendored file against `MANIFEST.sha256` |
| build | runs PufferLib's own `./build.sh breakout --cu`, unmodified, and builds the evaluator |
| parity | runs the CUDA battery. Training starts only if it passes |
| tuning | runs Track B. Trials are evaluated on that machine's CPU, with the same evaluator source (plan, amendment 2) |
| select | picks the tuned configuration |
| confirmatory | runs every run in the planned order, under `nvidia-smi` sampling |
| native | plays the final defaults and tuned policies in the CUDA environment and CPU reference |
| sizes | runs three seeds at each of four exploratory model sizes |
| archive | writes the file times and checksums, the records tarball and the copy commands |

PufferLib reads its configuration from `config/` and ignores unknown keys without a word. So before each run, the
runner checks every override against the vendored `default.ini` and `breakout.ini`. After the run, it compares the
configuration PufferLib wrote into its run log with what was asked for, and a mismatch stops the session.

`nvidia-smi` samples the board every 100 ms and the processes on the GPU every second. The runner launches a run
only after the first board sample has arrived. It can stop the sampler before the first reading after exit.
The analysis requires both endpoints to be covered and reports missing energy when either falls outside the samples.

## 6. Energy

Each platform's power is measured in its own scope, and energy is never compared across platforms.

| | Metal | CUDA |
|---|---|---|
| Source | `powermetrics`, run by the owner with sudo | `nvidia-smi` |
| Scope | CPU, GPU and ANE package power | the board's power |
| Nature | estimated from Apple's energy model. Its manual says these figures must not be compared across devices, so they are labelled estimated | measured by the board's sensors |
| Sampling | each sample is the average over its own interval (about 250 ms) | 100 ms samples, integrated over time |

On Metal, energy is the sum of each sample’s average power times its overlap with the run. On CUDA the
analysis integrates by the trapezoid rule, interpolating the power at each endpoint between adjacent readings.

`analysis/report_details.py` also integrates from launch to the first successful checkpoint for each primary
threshold. For reconstructed launch times it computes a separate integral for each bound. A missed target or
an endpoint outside sensor coverage yields no energy estimate. The report states how many runs contributed.
The same script summarizes host peak RSS and the peak process allocation in the one-second GPU application
samples. An absent or ambiguous process reading leaves that allocation and the sum missing.

powermetrics stamps each sample only to the whole second. Its sample boundaries are therefore the cumulative printed
intervals, plus an offset:
- the offset is fitted per 600 samples, from where the stamps roll over to the next second;
- it is interpolated between fits, which follows a drift of about 50 ppm between the printed intervals and the wall
  clock.

On a real 3,000-sample capture from this M4, this placed the samples to within 2.4 ms (`runner/powermetrics.py`).

## 7. Statistics

`analysis/stats.py` uses only the standard library, so anyone can run the analysis without installing anything.
`tests/test_stats.py` checks each function against reference values computed with scipy 1.18.1 and statsmodels
0.15.0, and names the call that produced each value. The functions it checks:
- t and Welch tests;
- Mann–Whitney U;
- Kolmogorov–Smirnov;
- Fisher's exact test;
- Wilson intervals;
- Kaplan–Meier and log-rank;
- Holm's method;
- permutation tests;
- percentile and BCa bootstrap intervals, including a two-sample BCa for ratios.

Bootstrap results are compared on the same replicates, or within Monte Carlo error.

The tests also cover the cases the brief names:
- **Ties:** values are compared after rounding to 9 decimals.
- **Missing values:** nothing is dropped silently. Each analysis reports how many runs lack a value.
- **Zero differences.**
- **Constant samples:** an undefined statistic is reported as an error, never as a number.
- **Too-small samples.**

`analysis/comparisons.py` applies the plan's section 9 with amendment 3:
- every comparison is unpaired, with the run as the unit;
- Holm's correction runs within each of three families;
- RMST horizons follow `survRM2`'s rule;
- a comparison with data on one side only is pending.

`compare.py` labels every number it writes measured, calculated, estimated or pending.

## 8. Verification

`verify.py` checks a session without trusting the machine that ran it:
- **Sums:** every file matches SHA256SUMS, and none is missing or unlisted.
- **Times:** every file's modification time matches MTIMES, when the seal has one. For a session that declares lost
  checkpoint times, every run's whole-second file times must fit its reconstruction (plan amendment 11).
- **Plan:** the session ran exactly the jobs, and the exact commands, that the committed configuration produces.
- **Provenance (CUDA):** the pinned commit, every vendored file, the parity gate passed in exact matched mode, and
  every run's resolved configuration.
- **Native evaluations (amendment 5):** each played its run's final checkpoint (by SHA-256). For a Metal
  session, its reference side must reproduce the final evaluation made on the same machine. A CUDA session's
  reference side ran on the GPU machine's CPU, so a difference there is reported, not failed.
- **Re-evaluation:** checkpoints are drawn at random and evaluated again on this machine. For a Metal session, every
  field but run time must match. For CUDA's Track B, every kept checkpoint is evaluated again, and the report says
  whether the tuned trial would change.

## 9. What the design cannot rule out

- **Software and hardware are confounded.** Each engine runs only on its own platform. Every cross-engine result
  compares two engines on two machines, and nothing here separates the two causes.
- **Track A matches the workload, not the algorithm.** The optimizer, learning-rate schedule, reward clamping,
  advantage normalisation, value clipping, GAE recomputation, MinGRU candidate, initialisation and precision all
  differ (compatibility.md §2). Its learning results compare two algorithms.
- **Evaluation numerics.** Policies train on their engine's GPU env and are evaluated on the CPU reference. Both
  engines share that shift, but its size may differ between them.
- **Track B on two machines.** PufferLib's trials are evaluated on the GPU machine's CPU (amendment 2). `verify.py`
  measures the difference this makes, but cannot remove it.
- **Tuning budget.** Both engines get 24 trials. PufferLib's defaults were tuned upstream with its own sweep, which
  can run up to 1,200 runs. That advantage is real, and it is reported.
- **Thresholds** were set from a pilot of MetalPuffer only, because PufferLib needs an NVIDIA GPU. A secondary ladder
  up to the game's maximum is fixed so that PufferLib's results above them are still shown.
- **One machine each.** Machine-to-machine variation within a model is not measured.
