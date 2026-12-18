# Breakout on Apple M4 and RTX 5090

**PufferLib 5.0 on the RTX 5090 trained faster and reached higher scores than MetalPuffer on the M4 Mac mini.**
On the matched workload MetalPuffer ran at **7.23%** of PufferLib’s steady-state rate. At roughly 55 million
steps, the two tuned configurations scored **141 and 819** respectively. This compares two software and hardware
combinations. The experiment cannot isolate how much of the difference comes from the GPUs.

## 1. Executive summary

Both machines finished all 100 planned runs. Each engine ran 30 seeds per configuration and a separate block
of 10 consecutive runs. The [plan](BENCHMARK_PLAN.md) was frozen on December 16, 2026. The comparison uses
the dated amendments, including the CUDA parity gate in amendment 8 and the clocks in amendment 11.

| Breakout result | MetalPuffer on M4 | PufferLib on RTX 5090 |
|---|---:|---:|
| Matched workload, mean steady-state steps/s | 5.61M | 77.70M |
| Matched workload, mean steps/s from launch through exit | 5.56M | 46.33M |
| Defaults, runs reaching 100 | 12/30 | 30/30 |
| Defaults, mean final score | 83.8 | 815.7 |
| Tuned, runs reaching 100 | 28/30 | 30/30 |
| Tuned, median training time to 100 | 152.75 s | 0.373 s |
| Tuned, mean final score | 140.7 | 819.3 |

Rates, counts and final scores are measured. The time row is a calculated Kaplan–Meier median on each engine’s
own clock, excluding startup. The independent evaluator played every confirmatory checkpoint on the same Mac CPU.

**What explains the gap?** The tuned M4 configuration needed a median of 50.3M steps to reach 100 among
successful runs. The tuned RTX configuration needed 7.9M. It also processed more steps each second. Even within
one engine the fastest configuration need not learn well. MetalPuffer’s matched configuration ran at 5.61M
steps/s yet ended at a mean training return of 6.77. Its tuned configuration ran at 0.327M steps/s and
reached 100 in 28 seeds. PufferLib’s defaults reached 100 sooner than its tuned configuration.

![Mean evaluation scores over agent steps for the defaults and tuned configurations](charts/return_vs_steps.svg)

**Two qualifications matter for interpreting these results.**

- The original CUDA bitwise check failed on floating-point differences. The amended test passed with multiply-add
  fusion disabled on both sides. The training build passed the separate check for discrete differences.
  [Section 4](#4-numerical-parity-results) gives both readings and the independent evaluator’s failed
  development check.
- Copying the RTX session to the Mac lost fractions of a second in checkpoint file times. Every checkpoint
  remained in the analysis. **None of the 30 conclusions changed** between the two reconstructed bounds.
  [Section 7](#7-time-to-equivalent-learning-comparison-track-c) gives the interpolation assumption and checks.

**How to read the numbers.** Measured figures come from runs, instruments or evaluations. Calculated figures
include ratios, tests, time estimates and integrals. Mac package power and energy are estimates from Apple’s
model. Missing readings stay missing. The run is the unit of analysis. Intervals are 95% unless specified,
using Student’s t for means, a bias-corrected and accelerated bootstrap with 20,000 resamples for medians and
ratios, Wilson for proportions and log-log intervals for Kaplan–Meier medians.

The [method](METHOD.md) and [compatibility matrix](compatibility.md) describe the implementations.
[Analysis JSON](results/confirmatory/analysis.json), the [labelled tables](results/confirmatory/summary.md),
[additional measurements](results/confirmatory/report_details.json) and
[verification records](results/confirmatory/README.md) document the results. The exploratory optimization in
section 11 came after the benchmark and contributes no runs to these tables.

## 2. Hardware and software configuration

| | Metal side (measured) | CUDA side (measured) |
|---|---|---|
| Machine | Mac mini (Mac16,10), Apple M4: 10 CPU cores (4 performance, 6 efficiency), 16 GB unified memory | A rented machine: one NVIDIA GeForce RTX 5090 (32,607 MiB), AMD Ryzen 7 7800X3D (8 cores, 16 threads), 30.5 GiB of memory |
| OS | macOS 26.5.1 (25F80) | Ubuntu 24.04.1 LTS, Linux 7.0.0-38 |
| Compilers | Apple clang 21.0.0 (clang-2100.1.1.101). MetalPuffer compiles its Metal shaders from source at run time (`newLibraryWithSource`); no offline Metal compiler is installed | CUDA 12.8 (nvcc 12.8.93), driver 580.178.04, GCC 13.3.0, clang 18.1.3 |
| Python | 3.15.2 during collection, 3.15.3 for this analysis (standard library) | 3.12.3 (runner only) |
| Engine | MetalPuffer at commit `b07d140` on branch `bench/pufferlib-parity`, binary SHA-256 `52a5e2d0…f934` | PufferLib branch `5.0` at `64e45702080a4fd60873ba0fbd0de6f08a16520b`, built with its own `build.sh breakout --cu`; binary SHA-256 `72423ea3…393d` |
| Evaluator | `build/breakout_eval`, SHA-256 `325e9821…8665`, on the Mac | Confirmatory checkpoints: the same binary, on the Mac. Tuning trials: the build made on the GPU machine, SHA-256 `2261e3b1…0897` (amendment 2) |
| Analysis | `compare.py` at commit `bdd2196` | (the same) |
| Power | AC power, Low Power Mode off, `caffeinate`; no thermal or performance warning recorded at the start | The card's power limit was 500 W as rented; its default is 600 W. No other process used the GPU at the start |

Sessions (measured):
- `confirmatory-20261216`: 100 runs from 2026-12-16 15:21:43 UTC, 1.99 h from the first launch to the last exit.
  Its `session.json` records the full environment, every configuration file's SHA-256 and the run order.
- Evaluation of its 1,980 checkpoints and 60 final checkpoints took 1.53 h on the Mac's CPU, and the native play of
  the 60 final checkpoints 1.52 h. Both times come from the operator's shell, not from the sealed record. Both added
  their results to the session's seal.
- `sizes-20261216T172208Z`: amendment 4's 12 exploratory runs, 0.22 h, at commit `f6f4a14`, which changed only the
  plan's text. Its binary, evaluator and configuration files have the same SHA-256 as the confirmatory session's.

Both sessions' records hold the Mac's serial number, hardware UUID and host name, which commit `142fbd7` stopped
recording, so the raw `runs/` directories are not for publication as they are.

CUDA sessions on the same rented machine started on December 17, 2026 (measured, UTC).
- **A first attempt, `cuda-20261217T164842Z`,** stopped in its build stage: the evaluator did not compile on Linux
  (`CLOCK_MONOTONIC` undeclared). It trained nothing. Commit `7639bde` fixed the build.
- **Session 1, `cuda-20261217T165648Z`, was stopped and none of it is used.**
  - Its parity gate failed (section 4). It was resumed with `--continue-without-parity`, so under the plan as
    written none of its results would have been comparable (amendment 8).
  - Its first 6 tuning trials each trained their whole budget and then ended on an assertion in PufferLib: the
    harness passed `--sweep.downsample=100`, and PufferLib accepts at most 64. Without PufferLib's run log no run
    would have had a throughput figure. That was a fault of the harness, not of PufferLib (amendment 9).
  - It was stopped before any selection or confirmatory run.
- **A smoke run, `smoke-20261217T210357Z`** (amendment 9), ran one job of each kind once, outside any session: a
  tuning trial, a tuned, a defaults, a Track A and a sustained run, and one size. All six ended by themselves with
  exit 0 and a run log that the Mac's analysis read, with the configuration each was asked for.
- **Session 2, `cuda-20261217T212322Z`, is the one this report uses.** It ran every stage, without
  `--continue-without-parity`:
  - started 21:23:22 UTC at commit `7c737b6`; the parity gate passed at 21:42 (amendment 8);
  - 24 tuning trials, 21:42 to 23:38. After 6 of them it was stopped during an evaluation and resumed at 23:21 at
    commit `dcb64d2`, which implements amendment 10 (section 6);
  - 100 confirmatory runs, 23:38 to 23:45: 7.5 minutes for all of them;
  - native play of the 60 final checkpoints, 23:45 to 01:05 on December 18, followed by 12 size-sweep runs and the archive at 01:06:45.
- **Evaluation of its 3,220 confirmatory checkpoints** ran on the Mac's CPU on 2026-12-18, between other work, with
  the Mac's evaluator build.
- **Its checkpoint file times were truncated to whole seconds by the copy to the Mac** (amendment 11; section 7).
  The copy preserved the model bytes, runner records and scores. Every sealed file matches its SHA-256.

The raw CUDA records also stay private because they contain the rented machine’s address and identifiers.

## 3. Environment compatibility matrix

Details and sources: [compatibility.md](compatibility.md).

| Environment | PufferLib 5.0 | MetalPuffer | Status |
|---|---|---|---|
| Breakout | native CUDA env, `breakout.cu` | `examples/puffer_breakout.metal`, a port of `breakout.cu` operation by operation | ported and benchmarked; parity measured on Metal and on CUDA |
| Squared | CPU env only (`squared.h`), stepped with OpenMP and a host-device round trip every step | `examples/puffer_squared.metal`, a GPU port | ported; parity measured |
| Admiral | native CUDA env, `admiral.cu`, but upstream trains it on the CPU env: self-play and two policies, which `pufferl.cu` refuses on GPU envs | `examples/puffer_admiral.metal`, a GPU port of `admiral.cu`. MetalPuffer cannot train it without a core change: its multi-discrete actions allow 8 branches and 32 logits, and Admiral needs 15 and 65 | ported for parity and env-only speed; parity measured on Metal and on CUDA; trained on neither engine |

MetalPuffer's built-in Breakout (`--env breakout`) is a different task (37 observations, 32 bricks, no frameskip),
so its earlier numbers in `bench/RESULTS.md` are not comparable with any number here.

## 4. Numerical parity results

**Breakout, Metal port against `breakout.cu` compiled verbatim for the CPU** (measured; report
`results/parity/breakout/metal/20261216T144129Z-fe02822/parity_report.json`):
- **Matched conditions** (the reference built with `-ffp-contract=fast`, fusing multiply-adds as the Metal compiler
  does, given Metal's `sin`/`cos` values and flushing subnormals as the GPU does): 134,217,728 transitions, every one
  bit-identical in state, reward and terminal flag: 67,108,864 in 8 lockstep runs and 67,108,864 free-running, plus
  933,888 in adversarial edge states. Observations were bit-identical in the 4 lockstep runs with fp32 buffers. In
  the fp16 buffers, which the trainer uses, observation values below 2^-14 round differently, by under 3×10⁻⁸; the
  harness counts those transitions as matching, and 0.4–2.0% of the lockstep transitions had one.
- **What the matching needs.** Given the `sin`/`cos` values without the flushing, a lockstep run of 8,388,608
  transitions matched exactly too, so flushing changes nothing here. Against the reference built without
  contraction (`-ffp-contract=off`), 107,965 of 2,097,152 transitions differed in float values. The report's
  summary counts that measured run among its 69,206,016 matched lockstep transitions; the summary was corrected
  after this battery to count only the runs expected to match.
- **Natural arithmetic, lockstep:** 33,554,432 transitions. No reward, brick, life or terminal differed;
  1,044,394 transitions differed only in float values.
- **Natural arithmetic, free-running:** the trajectories part at the first launch, because Metal's `precise::sin`
  differs from the host's by 1 ulp at the launch angle. Of 24 equivalence tests of per-env and per-episode
  statistics (margins ±2% of the reference mean, Holm-corrected over the 22 that ran), 11 showed equivalence, none
  showed a difference, 11 were inconclusive, and 2 were not run for lack of episodes.
- **Env-only throughput:** 381.8M transitions/s (1.15G frames/s), the median of 5 timed blocks of 4,096 steps with
  4,096 envs and random actions, after a replay check (measured).

**Squared** (measured; `results/parity/squared/metal/20261216T144108Z-fe02822/parity_report.json`): 17,583,712
transitions bit-identical with `squared.h` compiled unmodified, including every combination of agent cell, target
cell, tick and action. Its env-only throughput was not measured.

**Admiral** (measured; `results/parity/admiral/metal/20261216T205809Z-fbedbc0/parity_report.json`): 10,223,616
transitions bit-identical with `admiral.cu` compiled verbatim, in matched conditions: the reference is given the GPU's
values of seven math-library functions, flushes subnormals and is built without fused multiply-adds, which the port
rules out by rounding each product explicitly. Of those transitions, 3,932,160 were in lockstep, including every ship
started at a wall and the curriculum started at its last levels, and 6,291,456 free-running, where all 356,027
episodes were identical. In natural arithmetic, Metal's `sin`, `cos` and `asin` differ from the host's in about 40%
of calls, by up to 3 ulp. Lockstep runs then differ in float fields only, with one exception, found by an
instrumented rerun outside the battery: in one transition a cannon hit landed in one implementation and not the
other. No terminal flag, curriculum level or integer field differed. Free-running, the games part at the reset
already: only 67 of 2,048 start bit-identical. Of 10 like-for-like equivalence tests, 4 found identical samples, 2
showed equivalence, 4 were inconclusive and none showed a difference. Env-only throughput: 10.37M agent steps/s
(5.18M game steps/s, two ships per game), the median of 5 timed blocks of 2,048 steps with 4,096 agents and random
actions, after a replay check, with the env compiled as MetalPuffer compiles its envs: safe math, precise functions
(measured).

**Breakout on CUDA: `breakout.cu` on the RTX 5090 against the same file compiled for the CPU** (measured; session
2's report `parity/20261217T212327Z/parity_report.json`). The runner runs this battery before tuning, as a gate.
There are two readings of it, and the plan requires both (amendments 8 and 9):
- **As the plan was written (section 3): fail.** With nvcc's default fused multiply-adds, which is how PufferLib
  builds the env, the matched runs are not all bit-exact against the reference built with `-ffp-contract=fast`:
  - lockstep, 8,388,608 transitions per policy: 118 differ with the tracker policy and 36 with the mixed one; none
    with random or sticky actions;
  - edge states: 218 of 147,456 transitions at 3 steps and 223 of 786,432 at 16;
  - free-running, 4,096 envs for 4,096 steps: 178 envs part with the tracker policy and 53 with the mixed one.

  Every difference is in float fields only. No integer field, brick, reward or terminal flag differs, and the free
  runs that part still end the same episodes with the same scores on both sides (756 episodes with a mean score of
  445.263228 with the tracker policy). Session 1 found the same counts.
- **Under amendment 8: pass.** Which multiply-adds are fused differs between nvcc and any build of the reference, so
  the gate tests the logic with fusion off on both sides:
  - lockstep: 33,554,432 transitions over the four policies, all bit-exact;
  - edge states: 933,888 transitions, all bit-exact;
  - free-running: all 4,096 envs never part over 4,096 steps, with each of the four policies (67,108,864
    transitions).

  The build PufferLib trains with is held to the plan's second condition, which it meets: no discrete difference
  anywhere.
- **Natural arithmetic, lockstep:** 33,554,432 transitions. No reward, brick, life or terminal differed; 751,709
  transitions differed only in float values.
- **Natural arithmetic, free-running:** every env parts. Of 24 equivalence tests, 11 showed equivalence, none showed
  a difference, 11 were inconclusive, and 2 were not run.
- **Env-only throughput:** 960.2M transitions/s (2.88G frames/s), the median of 5 timed blocks of 4,096 steps with
  4,096 envs and random actions, after a replay check (measured). The M4 runs the Metal port at 381.8M: the RTX
  5090 steps the env alone 2.51 times as fast (calculated).

**Admiral on CUDA** (measured; `parity-admiral/20261217T212327Z/parity_report.json`; reported, not a gate): every
matched run was bit-exact with `admiral.cu` compiled for the CPU, with fused multiply-adds off on both sides: 7
lockstep runs and 3 free-running ones. Env-only throughput, with the build PufferLib uses: 9.56M agent steps/s (4.78M
game steps/s), the median of 5 timed blocks of 2,048 steps with 4,096 agents, against 10.37M on the M4 for the Metal
port: 0.92 times (calculated).

**The evaluator check failed for one of its two checkpoints** (measured; rule fixed before it ran;
`results/evaluator_check/20261216T145025Z-8f293a9/`). It compared MetalPuffer's own GPU evaluation with the
independent evaluator on two Track B checkpoints:
- trial 10, MinGRU 128×5: evaluator 75.55, MetalPuffer 75.16; the 90% interval of the difference, −1.41 to +0.63,
  lies within the margin: **pass**;
- trial 08, MLP 256×7: evaluator 15.47, MetalPuffer 15.98; the 90% interval, +0.22 to +0.80, does not lie within
  the margin of ±0.77: **fail**.

The diagnosis is development data
([README](results/evaluator_check/native-20261216T174531Z-e526a24/README.md)). Earlier checks, recorded only in amendment 5 and that
README, without data under `results/`, found that the
evaluator's CPU network chose the GPU's greedy action on all 16,384 observations recorded from MetalPuffer's GPU
evaluation. Playing as the GPU evaluation plays, seeding as it seeds, evaluating in fp32 instead of fp16, and using
the strict reference build each left the gap, or changed it by less than the noise. Native play then separated the
env from everything else, under the check's own protocol (measured; the differences calculated):
- **The two policies scored more in the env they trained in.** With the same CPU policy and the same random draws,
  the Metal port gave +1.04 (95% interval +0.84 to +1.23) over the reference env for trial 08, and +1.50 (+0.16 to
  +2.84) for trial 10. A uniform random policy shows no difference (+0.0006, from −0.0009 to +0.0020, over 32,768
  episodes). That control covers little more than the start of an episode, because a uniform policy seldom returns
  the ball, so it cannot show whether the Metal env is easier for a policy that does.
- **MetalPuffer's own `--eval` scored below the evaluator's CPU policy in the same Metal env,** by 0.53 (0.16 to
  0.90) and 1.89 (0.61 to 3.18) points. Its protocol, its fp16 GPU network and its random draws all differ; which of
  them matters is not known.
- So trial 08's failed gap of +0.51 is the net of the two effects. The evaluator's reference side was reproduced
  exactly. It plays every policy of both engines in the same env, so it stays the common ruler.

### Native evaluation of the confirmatory final checkpoints

Amendment 5 pairs each policy’s 1,024 games in its training environment with 1,024 games in the CPU reference
using the same draws, seed 900002. The native runs took place on the respective training machines. The common
evaluator in the difference column ran on the Mac for both engines.

| Engine and arm | Runs | Native mean, measured | Native minus common evaluator, calculated | Games that stayed identical per run | Median first difference |
|---|---:|---:|---:|---:|---:|
| MetalPuffer defaults | 30 | 84.60 (59.47–109.72) | +0.83 (−0.91 to +2.56) | 0/1,024 | step 1 |
| MetalPuffer tuned | 30 | 141.05 (129.69–152.40) | +0.37 (−1.32 to +2.06) | 0/1,024 | step 1 |
| PufferLib defaults | 30 | 815.39 (798.56–832.23) | −0.27 (−2.19 to +1.64) | 0/1,024 | step 1 |
| PufferLib tuned | 30 | 818.80 (795.41–842.19) | −0.54 (−2.92 to +1.84) | 0/1,024 | step 1 |

All four difference intervals include zero. No arm crosses amendment 5’s reporting threshold. Once trajectories
diverge, two 1,024-game averages can differ through sampling alone. The check has limited sensitivity to effects
as small as the 1–1.5 points seen in the earlier development check.

On the Mac the native harness’s reference side reproduced all 60 final evaluations exactly. On the rented
machine all 60 reference means differed from the Mac’s, as the two host builds can round differently. The
rented machine’s reference minus the Mac evaluator averaged −0.162 points for defaults and −0.024 for tuned
(calculated from the corresponding `native.json` and `evals.json` records).

As a sensitivity check, the native mean differences between engines were −730.8 and −677.8 points
(MetalPuffer minus PufferLib, defaults then tuned). Both Welch p values were below 10⁻³⁹ and both equivalence
tests returned p = 1. These supporting tests are unadjusted and outside the Holm families.

## 5. Controlled throughput comparison (Track A)

The matched configuration used 4,096 environments × 32 steps, MinGRU 32×4, two minibatches of 65,536, one
pass and 419 rollouts, or 54,919,168 agent steps. The engines shared the specified discount, GAE, clipping and
loss coefficients. They retained their own optimizers, schedules, normalization, initialization and precision.

| Metric | MetalPuffer on M4 | PufferLib on RTX 5090 |
|---|---:|---:|
| Mean steady-state steps/s, 30 runs | 5.614M (5.590–5.639M) | 77.705M (77.689–77.721M) |
| Steady-state median and SD | 5.607M and 0.065M | 77.708M and 0.043M |
| Mean steps/s from launch through exit | 5.560M (5.536–5.583M) | 46.329M (46.081–46.577M) |
| Median elapsed time from launch through exit | 9.888 s | 1.179 s |
| Median last SPS reported by each engine | 5.602M | 77.708M |
| Mean steady rate in 10 consecutive runs | 5.608M (5.594–5.622M) | 77.703M (77.670–77.735M) |
| Last / first rate in that block, calculated | 1.006 | 0.999 |
| Median physics frames/s, calculated at three per step | 16.82M | 233.12M |
| Median rollout / update per iteration | 6.51 / 16.86 ms | 0.952 / 0.734 ms |
| Median time outside the engine clock, calculated | 0.083 s | 0.482 s |
| Median CPU use in cores, calculated | 0.021 | 0.978 |
| Mean last training return, descriptive | 6.77 (6.70–6.83) | 716.02 (689.01–743.03) |

Rates and times are measured unless labelled otherwise. PufferLib’s per-iteration split is calculated from
the phase shares in its profile. Section 6 gives the separate memory measures.

**The pre-specified ratio is MetalPuffer’s mean divided by PufferLib’s.** It was **0.07225**
(0.07195–0.07254) in steady state and **0.12001** (0.11930–0.12084) end to end, calculated. In the other
direction PufferLib processed 13.84 times as many steps per second in steady state and 8.33 times as many
including launch and exit. The fixed startup cost matters more in a run lasting just over a second.

The steady window starts at the first log point at or above 10% of the budget. On CUDA that point was already
at 86.4–86.9% on Track A. Only the last 13–14% contributes to that rate. The separate elapsed-time rate
uses the whole process. Removing the seven flagged Track A runs on the Mac gives 5.603M (5.584–5.621M, n = 23)
and a ratio of 0.07210.

Track A disabled periodic saves. MetalPuffer saved no policy. PufferLib still wrote one final policy per run,
which the evaluator scored at 779.35 on average (759.63–799.07, measured). These endpoints remain in the
[score plot](charts/speed_vs_quality.svg). There is no matched evaluation trajectory. MetalPuffer’s training
return stayed in the 6.21–7.06 range at the end of all 30 runs. Use Track C for a comparison on the common evaluator.

![Steady-state throughput for matched, defaults and tuned configurations](charts/sps.svg)

## 6. Best-native throughput comparison (Track B)

**Tuning** (development data; [results/tuning/metalpuffer.md](results/tuning/metalpuffer.md)). Each engine gets 24
random-search trials of its own hyperparameters, with a 600 s limit per trial. Trials are ranked by the time to a
score of 50. On Metal only trial 10 reached 50, after 110.7 s, so it became the tuned arm: MinGRU 128×5, 16,384 envs
× 256 steps, 3 epochs of 128 minibatches, AdamW at 0.0026. Four trials diverged to NaN.

On CUDA ([results/tuning/pufferlib.md](results/tuning/pufferlib.md)), two of PufferLib's trials reached 50: trial
13 after 0.67 s and trial 04 after 4.93 s, both from launch and read on the GPU machine. Trial 13 became the tuned
arm: hidden 32 × 5 layers, 2,048 agents × 64 steps, minibatches of 8,192, learning rate 0.040.
- **The tuned arm is the best of the trials the rented machine could measure** (amendment 10, made before the
  selection was known). A trial whose hidden_size² × num_layers is over 131,072 could not be chosen: its checkpoints
  would not fit the copy back, or its native play would take 5 to 100 hours. Ten of the 24 trials are over that
  bound. Nine trained without being evaluated, and one had been evaluated before the amendment.
- **What the limit may have cost.** Of the ten excluded trials, only two logged a final training return
  above 7. Their returns were 145.0 and 21.4, against 849.2 for trial 13. Their training rates were 2.8M and
  0.3M steps/s, against 19.9M for trial 13. The nine unscored trials leave the unrestricted choice unknown.
- PufferLib's baseline, `breakout.ini`, comes from upstream, whose sweep settings for it allow up to 1,200 runs; how
  many upstream used is not recorded. The plan reports that advantage rather than removing it.

**The selection check agreed.** The Mac evaluator replayed the kept final checkpoints from the 14 eligible
trials and both recorded crossings. Trials 04 and 13 still cleared 50, with means of 51.20 and 58.27. The
ranking selected trial 13 again. These are development results. Trial 13’s single 0.67 s observation came from
a launch timestamp on the rented machine, before the copy. It has a different origin and seed from the
confirmatory times in section 7.

### Throughput in the learning configurations

The rates below are means in millions of agent steps/s with 95% intervals. Other entries are medians over 30 runs.
Rates are measured. The PufferLib phase times, optimizer rates and startup figures are calculated.

| Metric | M4 defaults | M4 tuned | RTX defaults | RTX tuned |
|---|---:|---:|---:|---:|
| Steady rate | 1.051 (1.046–1.055) | 0.327 (0.326–0.328) | 84.971 (84.860–85.081) | 19.821 (19.814–19.829) |
| Launch to exit rate | 1.050 (1.045–1.055) | 0.327 (0.326–0.328) | 48.371 (47.994–48.749) | 16.567 (16.531–16.603) |
| Last SPS the engine reported, millions | 1.053 | 0.327 | 85.018 | 19.820 |
| Rollout / update per iteration, ms | 9.54 / 52.80 | 1,329 / 11,388 | 0.795 / 0.746 | 1.625 / 4.988 |
| Optimizer samples per step | 2 | 3 | 1.5 | 1.0625 |
| Optimizer samples/s | 2.10M | 0.98M | 127.53M | 21.05M |
| Seconds from launch to engine clock zero | 0.092 | 0.261 | 0–0.488 | 0–0.531 |
| Seconds from launch to exit | 52.34 | 166.81 | 1.127 | 3.305 |
| CPU use in cores, calculated | 0.007 | 0.006 | 0.979 | 0.993 |

The two RTX startup ranges use zero and the median time outside the engine clock. The saved data cannot
separate startup from graph capture, final saves and teardown. Neither engine records compile time separately.

### Memory

Measured medians in MiB. MetalPuffer reports peak physical footprint, including unified GPU allocations.
PufferLib reports host peak resident set and the process’s sampled device allocation. The sum is calculated per
run before taking its median. The peaks may occur at different times. The last column includes all board usage.

| Arm | M4 footprint | RTX host RSS | RTX process device | RTX sum | RTX whole device |
|---|---:|---:|---:|---:|---:|
| Matched | 249.4 | 623.2 | 714 | 1,337.2 | 724 |
| Sustained | 249.4 | 623.1 | 714 | 1,337.1 | 724 |
| Defaults | 189.0 | 629.3 | 748 | 1,377.3 | 758 |
| Tuned | 1,662.6 | 701.5 | 688 | 1,389.5 | 698 |

The once-per-second process sampler saw a single compute process with one observation per run in the short
arms and three per tuned run. These peaks can miss brief allocations. The board sampler ran about ten times
per second.

## 7. Time-to-equivalent-learning comparison (Track C)

### Primary result on the training clock

Each engine’s clock starts at zero steps and zero seconds. The event is the first saved policy to average at
least the target in 256 reference games, seed 900001. The analysis interpolates the time at that policy’s step
count. Runs that miss the target are censored at the last point on their training clock. Both clocks exclude
startup. CUDA also excludes graph capture. Metal includes pipeline compilation on first use. Both differences
favor PufferLib.

**Every PufferLib run in these two arms reached 100 before any MetalPuffer run reached 20.**
The table reports counts and calculated Kaplan–Meier medians in seconds, with Wilson and log-log 95% intervals
respectively. NR means the median or interval endpoint was never reached during observation.

| Configuration | Score | M4 reached | M4 median seconds | RTX 5090 reached | RTX 5090 median seconds |
|---|---:|---:|---:|---:|---:|
| Defaults | 20 | 25/30 (66–93%) | 36.16 (30.98–42.80) | 30/30 (89–100%) | 0.0971 (0.0862–0.0972) |
| Defaults | 50 | 16/30 (36–70%) | 47.17 (38.40–NR) | 30/30 (89–100%) | 0.1337 (0.1335–0.1459) |
| Defaults | 100 | 12/30 (25–58%) | NR (47.33–NR) | 30/30 (89–100%) | 0.1822 (0.1701–0.1943) |
| Tuned | 20 | 30/30 (89–100%) | 89.78 (88.75–90.90) | 30/30 (89–100%) | 0.2126 (0.2124–0.2129) |
| Tuned | 50 | 30/30 (89–100%) | 126.64 (116.23–128.81) | 30/30 (89–100%) | 0.2662 (0.2659–0.3192) |
| Tuned | 100 | 28/30 (79–98%) | 152.75 (142.11–154.69) | 30/30 (89–100%) | 0.3725 (0.3719–0.4258) |

The table uses extra decimal places to distinguish nearby endpoints. The intervals describe variation over
seeds. They do not include uncertainty in the interpolation. On the same linear time axis, the RTX curves
sit against the left edge of the [time-to-target chart](charts/time_to_target.svg) and the
[score over time chart](charts/return_vs_time.svg).

### Above the primary thresholds

The pilot used only the M4. To show how far each engine gets beyond that pilot, the plan specified a secondary
ladder. These are descriptive counts and calculated training-clock medians, with no hypothesis tests.

| Score | M4 defaults | M4 tuned | RTX defaults | RTX tuned |
|---|---:|---:|---:|---:|
| 200 | 1/30, NR | 0/30, NR | 30/30, 0.243 s | 30/30, 0.585 s |
| 432, one wall | 0/30, NR | 0/30, NR | 30/30, 0.389 s | 30/30, 1.590 s |
| 864, maximum | 0/30, NR | 0/30, NR | 0/30, NR | 1/30, NR |

PufferLib’s tuned seed 106 averaged 864 at 53,477,376 steps. Its final policy scored 863.65 on the separate
1,024-game test. Attaining the maximum once does not guarantee it at the end.

### Final scores

The evaluator played 1,024 games per final policy with a new seed, 900002. These are measured scores over
30 policies per cell. All 120 final policies were available, so scoring missing policies as zero produced
identical results.

| Arm | Mean (95% interval) | Median (95% interval) | SD | Range |
|---|---:|---:|---:|---:|
| M4 defaults | 83.77 (58.72–108.82) | 58.49 (31.78–113.34) | 67.09 | 8.02–234.86 |
| M4 tuned | 140.68 (129.40–151.96) | 142.39 (126.78–152.49) | 30.20 | 65.52–193.51 |
| RTX defaults | 815.67 (799.63–831.71) | 829.51 (811.82–846.79) | 42.95 | 697.11–859.78 |
| RTX tuned | 819.34 (795.74–842.95) | 846.08 (822.57–853.52) | 63.22 | 547.48–863.65 |

The lowest PufferLib final score exceeded the highest MetalPuffer score across both arms. The tuning objective
was fast progress to 50 on a trial seed. PufferLib’s upstream defaults reached 50 sooner than its selected
trial configuration on the confirmatory seeds. On the Mac tuning improved the chance of reaching 100, at the
cost of lower throughput and more time to 20.

### What survived the copy

The operator checked file contents before releasing the rented machine and missed that the Mac’s
`rsync -a` had truncated modification times to whole seconds. The original fractions cannot be recovered.
Of 1,590 default checkpoints, 494 appeared to predate launch. The final tally is **617 of 3,220**,
including another 123 tuned checkpoints. The analysis kept every checkpoint and its original score.
The session’s `confirmatory/times_lost.json` declares the loss explicitly. The evaluator used the original
weights, and the throughput and power calculations use other clocks.

Amendment 11 was committed as `9da2dbd` while scoring was underway, before the comparison was computed.
The original pre-registration remains above it. The runner now records nanosecond times on the training
machine, writes a file-time manifest alongside the checksums and checks both after transfer.

**Interpolation is the main limitation.** PufferLib’s 64 log bins contain only two distinct clock points in
defaults, matched and sustained runs, and five in tuned runs. The first point falls at 93.6–95.0% of the
budget in defaults and 22.0% in tuned runs. All 180 primary crossings on CUDA occurred before the first log
point. Their times assume a steady rate from zero to that point. The rate to the first point differs from
the rate after it by at most 2.65% in defaults and 0.66% in tuned runs. Agreement of two averages cannot
exclude brief fluctuations. MetalPuffer logged every iteration.

### Reconstructed launch times and the decision rule

For each RTX checkpoint, the lower bound is its interpolated training time. The upper bound adds all time
outside the training clock, measured from launch to exit less the last clock value. They are conditional on
the interpolation above. **Whenever a comparison uses one launch-time bound, it uses the lower one, which
favors PufferLib.** The Mac uses measured file times. Misses are censored at process exit on both sides.

The following are **calculated Kaplan–Meier medians in seconds from launch**. Both RTX columns are
reconstructions. The endpoints span possible startup offsets and are separate from confidence intervals.

| Configuration | Score | M4 from file times | RTX reconstructed lower | RTX reconstructed upper |
|---|---:|---:|---:|---:|
| Defaults | 20 | 36.26 | 0.097 | 0.581 |
| Defaults | 50 | 47.27 | 0.134 | 0.634 |
| Defaults | 100 | NR | 0.182 | 0.672 |
| Defaults | 200 | NR | 0.243 | 0.739 |
| Defaults | 432 | NR | 0.389 | 0.884 |
| Defaults | 864 | NR | NR | NR |
| Tuned | 20 | 90.08 | 0.213 | 0.745 |
| Tuned | 50 | 126.90 | 0.266 | 0.841 |
| Tuned | 100 | 153.05 | 0.373 | 0.948 |
| Tuned | 200 | NR | 0.585 | 1.155 |
| Tuned | 432 | NR | 1.590 | 2.114 |
| Tuned | 864 | NR | NR | NR |

The median distance between the two endpoints **within a run** was 0.488 s for defaults and 0.531 s for
tuned runs. Differences between the two columns’ medians can vary because run order changes between bounds.

**Independent check from the remaining whole seconds.** For each run we found the range of offsets from
launch to clock zero that puts every checkpoint inside its recorded second. All 100 windows overlapped the
allowed range. The following widths use the seconds alone. The last three columns give median window
midpoints in milliseconds, grouped by the third of the budget containing the first change of second,
with run counts in parentheses. All entries are calculated.

| Arm | Runs with a change | Median width, ms (range) | First third | Middle third | Last third |
|---|---:|---:|---:|---:|---:|
| Defaults | 17/30 | 12.3 (4.6–376.2) | 373 (4) | 380 (6) | 361 (7) |
| Tuned | 30/30 | 40.0 (5.2–48.0) | 409 (27) | 434 (3) | — |
| Matched | 0/30 | 1,000 (all) | — | — | — |
| Sustained | 0/10 | 1,000 (all) | — | — | — |

Defaults show no monotonic shift. The three tuned runs in the middle third have a 25 ms later median
than the first group. Their range, 424–436 ms, lies within the first group’s 385–454 ms range. With three
runs and no last-third observations this is a weak check for drift. A final checkpoint alone constrains
the offset much less. No timing estimate uses these windows to narrow the bounds.

**Decision under amendment 11.** Both bounds gave PufferLib the smaller restricted mean time and median
at all six primary comparisons. All six restricted mean difference intervals excluded zero, and all six
log-rank tests remained significant after Holm correction within each bound. The six secondary median
comparisons also agreed, including two cases in which neither median was reached. That is **0 changes in
30 decisions**. The comparison meets the reporting rule.

## 8. Sample efficiency

The table gives calculated median millions of agent steps at the first successful checkpoint, with the
interquartile range and the number of successes. The counts matter because this comparison conditions on
success. The time analysis in section 7 retains every seed.

| Target | M4 defaults | M4 tuned | RTX defaults | RTX tuned |
|---|---:|---:|---:|---:|
| 20 | 35.65 (27.26–42.99), n = 25 | 29.36 (29.36–29.36), n = 30 | 8.39 (7.34–8.39), n = 30 | 4.19 (3.41–4.19), n = 30 |
| 50 | 39.32 (32.77–45.09), n = 16 | 41.94 (37.75–41.94), n = 30 | 11.53 (10.49–13.63), n = 30 | 5.77 (5.24–6.29), n = 30 |
| 100 | 42.47 (38.01–46.40), n = 12 | 50.33 (46.14–50.33), n = 28 | 15.73 (14.68–16.78), n = 30 | 7.86 (7.34–9.44), n = 30 |

The tuned RTX configuration used fewer steps to each primary threshold than the RTX defaults, but processed
them at 19.82M steps/s against 84.97M. The defaults therefore reached all three scores sooner.

The budget rounds down to whole rollouts. It was 54,984,704 steps for M4 defaults, 54,525,952 for M4 tuned and
54,919,168 for both RTX configurations. Policies were saved every 1,048,576 steps except on the tuned M4, where
one rollout already spans 4,194,304 steps. When there is a shorter final interval it also counts. Crossings between saved
policies are unobserved. The [step plot](charts/return_vs_steps.svg) and
[its CSV](charts/return_vs_steps.csv) show the checkpoint grid.

## 9. Energy efficiency where measured

### Apple M4 package estimates

Apple’s `powermetrics` estimates CPU, GPU and ANE package power. Its manual cautions against comparing these
figures across devices. The 35,015 samples covered all 100 M4 runs. These are medians of run-level estimates.

| M4 arm | Mean package power | Energy per run | Joules per million steps (IQR) |
|---|---:|---:|---:|
| Matched | 13.8 W | 135 J | 2.46 (2.42–2.56) |
| Sustained | 13.6 W | 134 J | 2.43 (2.42–2.44) |
| Defaults | 14.7 W | 771 J | 14.0 (13.8–14.2) |
| Tuned | 14.2 W | 2,406 J | 44.1 (42.2–45.7) |

For the M4 defaults, estimated median package energy from launch to 20, 50 and 100 was **517, 547 and 603 J**
among runs that reached each target (25, 16 and 12 runs). For the tuned configuration the corresponding figures
were **1,321, 1,795 and 2,122 J** (30, 30 and 28 runs). The sample windows end at the measured checkpoint time.

### RTX 5090 board measurements

`nvidia-smi` sampled the board about every 100 ms. It excludes the host. The power integral requires a
reading at or before launch and another at or after the endpoint. **71 runs lack the reading after exit.**
No integral extrapolates beyond the samples. The following medians are calculated over covered runs only.

| RTX arm | Runs covered from launch to exit | Mean board power | Energy per run | Joules per million steps (IQR) |
|---|---:|---:|---:|---:|
| Matched | 0/30 | — | — | — |
| Sustained | 0/10 | — | — | — |
| Defaults | 23/30 | 99.2 W | 111 J | 2.03 (1.98–2.05) |
| Tuned | 6/30 | 148.1 W | 496 J | 9.03 (8.98–9.07) |

The sampler covered both reconstructed launch-to-target endpoints in all 30 runs of each learning arm.
Integrating to each endpoint and taking the medians separately gives the following **calculated board energy
ranges**. These inherit the clock assumptions from section 7. The endpoints describe the timing reconstruction,
with no allowance for sensor lag or error. At the shortest times even one sampling interval spans the estimate.

| RTX arm | To 20 | To 50 | To 100 |
|---|---:|---:|---:|
| Defaults | 9.1–49.4 J | 12.9–52.3 J | 17.0–56.2 J |
| Tuned | 19.7–63.2 J | 25.5–69.3 J | 36.7–76.2 J |

The [energy chart](charts/energy.svg) keeps the two scopes separate. The coverage is uneven and the two
instruments measure different things. No cross-platform energy ratio or efficiency ranking follows.

## 10. Statistical uncertainty

All tests below are calculated at the run level. Differences are MetalPuffer minus PufferLib. The three
families in amendment 3 use Holm correction within each family at α = 0.05.

### Throughput and final scores

| Family | Measure | Estimate | Welch p after Holm | Hedges’ g | Cliff’s δ |
|---|---|---:|---:|---:|---:|
| Throughput | Matched steady, ratio of means | 0.07225 | 2.65 × 10⁻¹⁴⁴ | −1,285.93 | −1 |
| Throughput | Matched end to end, ratio of means | 0.12001 | 2.11 × 10⁻⁵⁴ | −85.35 | −1 |
| Final score | Defaults, mean difference | −731.90 | 8.85 × 10⁻⁴⁴ | −12.83 | −1 |
| Final score | Tuned, mean difference | −678.66 | 7.99 × 10⁻⁴⁰ | −13.52 | −1 |

The extremely large standardized effect for steady throughput reflects little within-machine variation.
The SD was 1.17% of the M4 mean and 0.055% of the RTX mean. These intervals quantify run-to-run variation
on these two machines.

Supporting tests have **unadjusted** p values. The four Mann–Whitney tests all show complete separation
(two-sided exact p = 1.69 × 10⁻¹⁷). Both final-score Kolmogorov–Smirnov tests give D = 1 and that same p.
The equivalence margin was ±40.78 points, 5% of PufferLib’s defaults mean. The two one-sided tests (TOST)
give p = 1 for both comparisons. Their 90% intervals for the differences were −756.28 to −707.52 and
−700.18 to −657.14. Both are entirely below the equivalence margin.

### Time to threshold

The second family contains the six log-rank tests on the **training clocks**. All six have the same ordering
of events between engines, with all 30 PufferLib crossings first. The unadjusted p value is 2.99 × 10⁻¹⁷
in each case, and the Holm-adjusted value is 1.79 × 10⁻¹⁶. The Fisher tests below compare the end-of-budget
success counts only and are unadjusted.

Restricted mean survival time (RMST) is the mean waiting time capped at a common horizon. The shorter of
the two maximum training durations sets that horizon, 0.6445 s for defaults and 2.7763 s for tuned. No M4
run reached any primary target within those horizons. The RMST differences therefore describe only the
opening seconds. They cannot quantify the full gap between the medians.

| Configuration | Score | Training-clock RMST difference, s (bootstrap 95% interval) | Fisher p |
|---|---:|---:|---:|
| Defaults | 20 | +0.550 (0.547–0.554) | 0.0522 |
| Defaults | 50 | +0.506 (0.500–0.511) | 0.0000168 |
| Defaults | 100 | +0.463 (0.456–0.470) | 0.000000187 |
| Tuned | 20 | +2.560 (2.542–2.576) | 1 |
| Tuned | 50 | +2.470 (2.445–2.491) | 1 |
| Tuned | 100 | +2.360 (2.330–2.386) | 0.492 |

The [labelled tables](results/confirmatory/summary.md) also give the launch-based RMST differences and
intervals under **both** bounds. The launch-based tests are sensitivity analyses outside the three families.
The decision rule applies a separate Holm check to each bound’s six tests.

**Sensitivity to other Mac activity.** Excluding the 23 flagged runs leaves 23 matched, 26 default and
18 tuned runs plus all 10 sustained runs. The default training-clock medians are unchanged. The tuned
medians become 89.62, 116.96 and 152.63 s. The largest shift, 9.68 s at 50, is less than one tuned checkpoint
interval. The ordering of engines is unchanged. This sensitivity analysis uses unadjusted tests and leaves
the final-score analysis intact.

## 11. Performance bottlenecks

**Matched training.** The RTX environment alone ran 2.51 times as fast as the Mac port, while the complete
matched training loop ran 13.84 times as fast. The environmental step rate alone cannot explain that gap.
On the M4, stepping Breakout without a policy reached 381.8M transitions/s, against 20.1M agent steps per
second of rollout and 5.61M per second of training.

| Configuration | M4 rollout rate | RTX rollout rate | M4 update share | RTX update share |
|---|---:|---:|---:|---:|
| Matched | 20.14M | 137.64M | 72.2% | 43.5% |
| Defaults | 6.87M | 164.85M | 84.7% | 48.4% |
| Tuned | 3.16M | 80.64M | 89.6% | 75.4% |

These are calculated medians. Rollout rate includes both the environment and the policy. MetalPuffer smooths
iteration times with weight 0.15. Inverting that smoothing changes update shares by at most 0.03 percentage
points. The tuned update alone takes about 11.4 seconds per rollout, with three epochs over 4.2M samples.
The profiler below separates that work.

PufferLib’s logs give distinct rollout and training times. Their model, environment and copy subcounters
read zero throughout these runs, so the logs do not support a finer split. The board sampler reported
median run-average utilization of 18% for matched, 9.85% for defaults and 68.4% for tuned. The corresponding
median SM clocks were 1,857, 1,645 and 2,554 MHz (measured). The short runs include startup and teardown,
and repeated sensor values span multiple samples. Reading these figures as kernel occupancy would be misleading.

**Exploratory size sweep, amendment 4.** Only hidden size changed from Track A. Each entry is the measured
median of seeds 301–303, in millions of agent steps/s. The 32-wide repeats are separate from the confirmatory
runs. The Metal training logs show two of three runs at 128 and all three at 256 left the plateau near 7.
The sweep did not evaluate learning on the common protocol.

| MinGRU width | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| MetalPuffer | 5.57 | 2.95 | 1.03 | 0.31 |
| PufferLib | 77.71 | 54.18 | 27.78 | 11.73 |

![Throughput by model width, with three measurements per point](charts/model_size.svg)

### After the freeze: Phase 9 (exploratory)

Phase 9 profiled MetalPuffer and tested one optimization after the confirmatory results were frozen.
- **Where it ran.** It ran on a separate branch, `bench/metal-opt`, merged into this branch afterwards (merge commit
  `62d1dae`). It changes no number above.
- **Its plan,** `bench/cross-platform/optimization/PLAN.md`, was committed on that branch before its runs.
- **Its results, commands and provenance** are in `bench/cross-platform/results/optimization/20261216T231628Z-2aa45f7/`
  (completed on that branch at commit `b21775b`).
- **The machine.** It is the Mac that ran the confirmatory session. Phase 9's records hold no machine identifiers,
  but their model, chip, memory, firmware and OS build match.

**Where the GPU time goes.** Under `MP_PROFILE_KERNELS`, the engine timestamps every phase of an iteration on the
GPU. The table covers each arm's confirmatory configuration with the option off. It ran on Phase 9's binary, whose
profiler also times the MinGRU passes phase by phase; with the option off, that binary saves the same weights as the
frozen binary, byte for byte. Times are measured; each share of the timed GPU time is calculated.

| Phase group | Tuned | Defaults | Track A |
|---|---|---|---|
| MinGRU layer products: forward, input gradient, weight gradient | 61.6% | 52.6% | 30.4% |
| MinGRU scans, forward and backward | 21.9% | 19.3% | 25.9% |
| Rollout: the policy's step and the env's | 10.4% | 15.2% | 28.1% |
| Input layer | 2.9% | 6.3% | 6.7% |
| Heads and loss | 1.9% | 4.3% | 5.0% |
| Minibatch gather | 1.2% | 1.8% | 3.7% |
| Optimizer and advantages | 0.2% | 0.4% | 0.3% |
| Timed GPU time per iteration | 12,380 ms | 60.4 ms | 23.2 ms |

The profiler gives each kernel its own encoder, which adds a little GPU time. Its phases cover 97–99% of the command
buffers' GPU time: 12,479 ms, 62.0 ms and 23.8 ms per iteration.

**What the profile rules out (calculated).**
- **The GPU has no idle time these runs can measure.** In every arm, with and without the option below, the GPU's busy time per
  iteration in the profiled runs is 100–103% of the wall time per iteration in unprofiled runs. So host work, launch
  overhead, synchronisation and CPU–GPU overlap are not where the time goes.
- **The small phases are small.** The env's own step is at most 2.5% of GPU time, and the optimizer at most 0.4%.
  With one GPU there is no gradient reduction.

**Opportunities.** Those with a measured or estimated gain come first. The rest are ranked by their cost in the arms
that learn.

| Rank | Opportunity | Cost: share of timed GPU time (calculated) | Achievable gain | Status |
|---|---|---|---|---|
| 1 | Run the layer products in Apple's MPS GEMM | 53–62% in the arms that learn | MetalPuffer's kernels: 2.3–2.7 TFLOPS on those shapes (calculated). MPS: 3.2–3.7, and 3.80 on a 4096³ product (measured) | Implemented as `MP_MPS_GEMM=1`: 1.21× (tuned) and 1.15× (defaults), calculated from measured rates. Kept, off by default |
| 2 | Split products of more than 32,768 rows into blocks, so that Track A can use MPS too | Track A's forward and input-gradient products: 21% | About 10% of Track A's GPU time, about 1.1× (estimated) | Not implemented |
| 3 | Faster MinGRU scans | 19–26% | Not measured | Not attempted |
| 4 | A faster policy step in the rollout | 10–28%; the env step itself at most 2.5% | Not measured | Not attempted |
| 5 | Input layer, heads, loss, gather, optimizer | 6–16% together | Small | Not attempted |

How rank 2's estimate was made:
- **The method.** It re-times each product at MPS's measured rate on its shape and keeps the rest of the iteration as
  measured.
- **Its check.** The same calculation predicts the option's measured GPU time per iteration within 0.1% for the
  defaults arm and 1.4% for the tuned arm.
- **The weight gradients stay put.** Track A's weight gradients would stay on MetalPuffer's kernels, which run them
  at 1.56 TFLOPS against MPS's 1.47.
- **Why it waits.** Splitting the products touches dozens of MPS call sites, so the plan leaves it for later.

**The change kept: `MP_MPS_GEMM=1`.**
- **What it does.** For minibatches of at most 32,768 samples, the fp16 training passes run their products in Apple's
  `MPSMatrixMultiplication`. The rollout is unchanged.
- **Where it stays off.** Past 32,768 result rows MPS slows down 1.5–4.5 times (calculated from rates measured at
  hidden 32–256). So larger minibatches, Track A's included, keep MetalPuffer's kernels, and the engine says so.

The checks:
- **Correctness.** The engine's gradient checks (`--test-grad`) pass with it on, with 49 networks on the MPS path
  (`gradcheck/` in the results).
- **Default path.** With the option off, each arm's saved weights equal the frozen binary's byte for byte. This was
  checked on each arm's first-seed command, shortened (`identity/` in the results).
- **Speed.** Each configuration ran 4 times with the option and 4 times without, in a balanced order. Medians are
  measured; ratios are calculated.

  | Configuration | Without (agent steps/s) | With | Ratio |
  |---|---|---|---|
  | Tuned | 0.337M | 0.409M | 1.21× |
  | Defaults | 1.08M | 1.24M | 1.15× |
  | Track A | 5.69M | 5.69M | option off |
  | Track A's settings at hidden 128, minibatches of 32,768 samples (exploratory) | 1.05M | 1.22M | 1.17× |

  In the tuned and defaults arms, every run with the option beat every run without it.
- **Learning quality.** The plan wrote this check before the runs. The tuned arm's 30 seeds ran with the option and
  were compared with the frozen runs of the same seeds.
  - **What passed.** No run diverged or logged a non-finite value, and all 30 reached 50.
  - **The scores.** The final score was 133.5 (SD 39.8), against 140.7 (SD 30.2).
  - **The verdict.** The per-seed difference was −7.2: 95% t interval −23.6 to +9.2, BCa −22.2 to +9.0
    (calculated). That is inside the −30 margin, so the option is kept.
- **What the check does not show.** It rules out a loss of 30 points, about one baseline SD, but not a smaller one:
  - the estimate is negative;
  - 26 runs reached 100, against 28;
  - the scores spread more.

  A seed's two runs are also not one run with one change. MPS adds in a different order, so the two runs drift
  apart.
- **The Mac was not idle.** It was in use (a browser, at times playing video) during the learning check and the first
  minutes of the speed comparison, although the plan has the check run on an otherwise idle Mac. The verdict uses
  final scores at a fixed step budget, which wall time does not affect. The speed comparison's balanced order spreads
  any slowdown over both modes.
- **What stays the same.** The frozen results and the benchmark's rules are unchanged. The option is off by
  default, and with it off the engine saved the frozen binary's weights in the default-path check above.

**The brief's checklist:**

| Item | Status |
|---|---|
| Apple matrix ops, SIMD-group use | On the learning arms' shapes, MetalPuffer's SIMD-group kernels reach 2.3–2.7 TFLOPS (calculated) and MPS 3.2–3.7 (measured). On Track A's, the kernels reach 1.1–1.6 and MPS, past its 32,768-row limit, 0.5–1.5 (ranks 1 and 2) |
| MinGRU scans | Ranked 3rd above by cost; no change tried |
| Launch overhead, synchronisation, CPU–GPU overlap | No measurable idle GPU time (calculated, above) |
| Gradient reduction | Does not apply: one GPU |
| FlashPPO | Does not apply: MetalPuffer's fused PPO kernel serves one-layer MLPs, and every arm here is a MinGRU |
| Fused env and policy | The env step is at most 2.5% of GPU time; not tried |
| Register pressure, threadgroup memory, memory bandwidth, unified-memory contention | Not measured: they need GPU counters that this profile does not capture |
| FP16 accumulation, persistent kernels | Not measured |

## 12. Regressions and limitations

- **Two engines on two machines.** The hardware, optimizers, schedules, normalization, precision and other
  implementation choices change together. Even the matched configuration does different numerical work.
  The RTX card ran at a 500 W power limit. The comparison cannot predict performance on other systems.
- **CUDA arithmetic.** The original bitwise gate failed. The amended gate passed. Arithmetic in the training
  build still differs from the CPU reference. Native play found no clear mean shift on the confirmatory
  policies, but the development evaluator check failed for one MLP.
- **Limited clock resolution.** Before the first log point the RTX reconstruction assumes constant throughput.
  Whole-second consistency cannot establish that assumption. Checkpoints arrive roughly every 1 s and 13 s in
  the two M4 arms, compared with about 12 and 53 ms on the RTX card. Launch times on CUDA remain reconstructed.
- **Training return can lag evaluation.** The tuned M4 training return ended at 85.7 against a final evaluation
  mean of 140.7. Earlier policies contribute to the training average. The common evaluator uses the saved policy.
- **Evaluation horizon.** The 36,000-step cap ended 2 and 6 of the 30,720 final games for Mac defaults and tuned,
  and 77 and 30 for RTX defaults and tuned, respectively (measured from the evaluation records). Capped games
  stay in the scores.
- **Other work during the Mac run.** Amendments 6 and 7 flag 23 runs. A diagnostic evaluation, builds, tests and
  roughly one second of GPU testing overlapped runs 1–16. Light tests overlapped runs 24–30. The primary analysis
  retains all 100 runs. Sections 5 and 10 report the sensitivity analysis.
- **Tuning.** The upstream PufferLib configuration may benefit from more development than the local search.
  Conversely, the network-size ceiling excluded ten PufferLib trials from selection. Nine have no evaluation.
  Their training logs cannot establish which configuration would have won without that ceiling.
- **Startup and power.** The Mac shader cache was probably warm. Neither a first-ever compile nor wall power
  was measured. Whole-run RTX board energy is missing for 71 runs. No platform energy comparison is justified.
- **Scope of environment measurements.** Breakout and Admiral have environment-only rates on both machines.
  Squared has parity results only. All training results in this comparison are for Breakout.

- **Code changed after the Metal runs ended** (17:35 UTC). The changes to what this report uses:
  - `7a5d50c`, `2e9e52c`, `576d3a0`, `472b1bd` and `999dbc1`: native play, its verification and the results
    without the flagged runs, which amendments 5–7 specified before any evaluation. The evaluator used here has the
    session's SHA-256;
  - `e526a24`: native play of the evaluator check's two checkpoints (development data, section 4);
  - `78e2f11`: the cold-start rows and the secondary time to threshold, which the plan specifies but the analysis
    did not report;
  - `86d9f25`: the training return, which is descriptive and outside the plan;
  - `fbedbc0`: a fix to a chart caption that called Track A's unscored runs crashes;
  - `6ad18cc`: a fix to the Breakout battery's summary, which counted a measured run among the matched lockstep
    transitions (section 4). It changes the summary of later batteries, not the sealed report.

  The Admiral port and its battery also came after the Metal runs; they touch no training run. Phase 9 (section
  11) came after them too, on a separate branch, `bench/metal-opt`, that was merged into this one afterwards.

  None of them changes a pre-registered number.
- Every limitation of the design: [METHOD.md](METHOD.md) §9.

### Changes after data collection

The dated [amendments](BENCHMARK_PLAN.md#amendments) record the changes. The original Mac analysis,
including the launch-time results and figures, remains available at `cc3e1d9`. The joint analysis preserves
every original Mac measurement and adds the training-clock comparisons. The chart correction at `bdd2196`
keeps the single CUDA matched endpoint in the final-score plot and omits it from learning curves.
The descriptive resource supplement at `9fe37ae` supplies the section 9 energy integrals, sampled process
memory and clock diagnostics. Neither change affects the decision rule.

## 13. Exact reproduction commands

With the sealed inputs at their original paths, run the following from the repository root. The analysis
uses Python’s standard library. The separate verification pass needs the built evaluator to replay CUDA
checkpoints. The commands below write to a fresh directory so that the committed results stay intact.

```sh
xp=bench/cross-platform
metal="$xp/runs/metal/confirmatory-20261216"
cuda="$xp/runs/cuda/cuda-20261217T212322Z"
power="$xp/runs/metal/power/confirmatory-20261216.txt"
out=$(mktemp -d)
python3 "$xp/compare.py" --metal "$metal" --cuda "$cuda/confirmatory" \
    --metal-power "$power" --out "$out" --charts "$out/charts" \
    --metal-sizes "$xp/runs/metal/sizes-20261216T172208Z" --cuda-sizes "$cuda/sizes"
python3 "$xp/analysis/report_details.py" --metal "$metal" --cuda "$cuda/confirmatory" \
    --metal-power "$power" --out "$out/report_details.json"
for f in analysis.json summary.md report_details.json; do
    cmp "$out/$f" "$xp/results/confirmatory/$f" || exit 1
done
diff -qr "$out/charts" "$xp/charts"
python3 "$xp/verify.py" "$metal" "$xp/runs/metal/sizes-20261216T172208Z"
python3 "$xp/verify.py" "$cuda" --reevaluate 3
```

The [input hashes and verification records](results/confirmatory/README.md) include an integrity check
that needs no private data. Session 2 ran the amended parity gate itself, so verification needs no separate
`--amended-parity` session. It is the only session here with a `confirmatory/times_lost.json` declaration.
The originals and the machine identifiers in them stay outside git.

For a fresh measurement follow the [runner instructions](README.md#running-it), including the tuning,
native evaluation and size stages. Transfer CUDA results with the tar command the archive prints.
Do not declare lost times on a new intact copy. The normal protocol uses the measured launch times.
[Phase 9’s reproduction commands](results/optimization/20261216T231628Z-2aa45f7/README.md)
are separate.

## Appendix. Three X drafts

1. We ran Breakout on an M4 Mac mini and an RTX 5090. Matched workload, 30 seeds each. MetalPuffer averaged 5.61M agent steps/s. PufferLib 5.0 averaged 77.70M. That puts the Mac at 7.2% of the RTX rate. Both the software and the hardware changed.

2. How quickly did the tuned Breakout runs score 100? MetalPuffer on M4 reached it in 28/30 seeds, median 152.75 s. PufferLib on RTX 5090 reached it in 30/30, median 0.373 s. Training clocks exclude startup. RTX times assume a steady rate up to the first log point.

3. We lost sub-second checkpoint timestamps copying RTX 5090 results to the Mac. The model files still matched their checksums. We kept all 3,220 checkpoints and checked both launch-time bounds. All 30 decisions agreed. The runner now checks file times too.
