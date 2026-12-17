# Results: MetalPuffer (Apple M4) and PufferLib 5.0 (RTX 5090) on Breakout

**Status: incomplete.** The Metal side has run in full. The CUDA side has not run on any NVIDIA GPU, so every
PufferLib number and every comparison between the engines is **pending**. None is estimated from other hardware,
and this report does not say how close MetalPuffer is to PufferLib: that needs the CUDA run.

Every number is labelled:
- **measured:** read from the runner, the engines' logs, the samplers or the evaluator, and summaries of those over
  runs (means, medians, SDs and their intervals), as `compare.py` defines it;
- **calculated:** derived across runs, arms or engines by the committed analysis (`compare.py`, `analysis/`):
  ratios, differences, shares, tests, and Kaplan–Meier and RMST estimates;
- **estimated:** from a model rather than a measurement, such as Apple's power model; said each time;
- **pending:** not measured yet.

The plan, with its amendments, is [BENCHMARK_PLAN.md](BENCHMARK_PLAN.md); how each part was built and checked is
[METHOD.md](METHOD.md); what each engine computes is [compatibility.md](compatibility.md). Every confirmatory number
below comes from [`results/confirmatory/analysis.json`](results/confirmatory/analysis.json), which `compare.py` writes
from the sealed session data, unless the text names another source: the verification reports in
`results/confirmatory/verify/`, the session's records or single runs' evaluations. The same results are tabulated,
row by row with their labels, in
[`summary.md`](results/confirmatory/summary.md), and [its README](results/confirmatory/README.md) records the commands
and inputs.

The unit of every analysis is the run. Intervals are 95%: t intervals for means, BCa bootstrap intervals (20,000
resamples) for medians, Wilson intervals for success rates and log-log intervals for Kaplan–Meier medians.

## 1. Executive summary

Measured on an Apple M4 Mac mini: 100 confirmatory runs, 30 in each of three arms and 10 sustained runs.

- **Matched workload (Track A).** MetalPuffer trains the 4,096-env × 32-step, MinGRU 32×4 workload at **5.61M agent
  steps/s** in steady state (mean; 5.59M–5.64M; measured) and 5.56M end to end, so 54.9M steps take about 10 s.
  Ten runs back to back held their rate: the last ran at 1.006 times the first (calculated).
- **On MetalPuffer that workload stalls.** Every Track A run's training return reached 5 between 5.4M and 8.5M
  steps and ended, after 54.9M steps, at 6.77 (6.21–7.06 over the 30 runs; measured, from the engine's own log). In
  the pilot, the evaluator's scores of three development runs of this workload ended at 6.4–7.0. Longer budgets were
  not tried. The size sweep (exploratory) changed only the hidden size: at 128, two of three runs left the plateau,
  and at 256 all three did, ending at training returns of 10.4–35.5. The engines' learning algorithms differ in
  more than the optimizer (schedule, normalization, initialization, precision and more), so the plan reports Track
  A's learning as that of two algorithms on one task, and this report uses Track A for speed.
- **Learning (Track C),** scored by the independent evaluator in the reference env:
  - **Defaults,** never tuned for this task: 1.05M steps/s. Final score: mean 83.8 (58.7–108.8), median 58.5, but
    erratic, from 8 to 235. Within the 55M-step budget (about 52 s), 25 of 30 runs reached a score of 20, 16 reached
    50 and 12 reached 100. Kaplan–Meier median time to 20 was 36.3 s, and to 50 it was 47.3 s.
  - **Tuned,** the best of 24 Track B trials (MinGRU 128×5, 16,384 envs × 256 steps, 3 epochs): 0.33M steps/s, 3.2
    times slower than the defaults. But its final score was 140.7 (129.4–152.0), and it was reliable: all 30 runs
    reached 50, and 28 reached 100. Median time to 100 was 153.0 s.
  - Neither arm came near the game's ceiling. One run in 60 reached 200, and none reached 432 (one wall cleared) or
    864 (the maximum).
- **No advantage detected from the env a policy trained in.** The 60 final checkpoints were also played in the
  Metal port. They scored +0.83 (−0.91 to +2.56) points above their scores in the reference env in the defaults arm,
  and +0.37 (−1.32 to +2.06) in the tuned arm (calculated). The evaluator's scores stand for MetalPuffer, but this
  test would probably miss an advantage as small as the +1.0 to +1.5 points the evaluator check found (section 4).
- **Parity, measured on Metal.** Under matched arithmetic, the Metal port of Breakout matches `breakout.cu`, compiled
  for the CPU, bit for bit over 134,217,728 transitions, plus 933,888 in adversarial edge states. Matched means the
  reference uses Metal's `sin` and `cos` values and fuses multiply-adds as the Metal compiler does. In the fp16
  observation buffer the trainer uses, values below 2^-14 differ by under 3×10⁻⁸. The ports of Squared and Admiral
  match their references over 17,583,712 and 10,223,616 transitions, Admiral's with seven math-library functions
  matched and fused multiply-adds ruled out on both sides.
- **Verification.** Every sealed file matches its recorded SHA-256. Every run executed the command its committed
  configuration produces. 43 randomly drawn checkpoints, evaluated again, matched in every field but wall time. The
  native harness's reference side, which shares the evaluator's policy code, reproduced all 60 final scores exactly.
- **After the freeze (Phase 9, exploratory).**
  - **Where the time goes.** MetalPuffer's profile puts 53–62% of the learning arms' timed GPU time in the MinGRU
    layer products. Its kernels run them at 2.3–2.7 TFLOPS (calculated), where Apple's MPS reaches 3.2–3.7
    (measured).
  - **The change.** An opt-in switch sends those products to MPS for minibatches of up to 32,768 samples.
  - **Speed.** It made the tuned arm 1.21 times as fast and the defaults arm 1.15 times (calculated from 4 balanced
    repeats of measured runs).
  - **Learning.** It passed the pre-registered 30-seed learning check, which rules out a loss of 30 points but not a
    smaller one: the difference was −7.2, with an interval of −23.6 to +9.2.
  - **Scope.** It is off by default and changes no number above (section 11). It was developed on a separate branch,
    `bench/metal-opt`, and merged into this one afterwards.

**Pending:** every PufferLib measurement, and with them every comparison: the throughput ratio, the
time-to-threshold and final-score tests, and CUDA parity. Section 13 gives the command to run on the GPU.

## 2. Hardware and software configuration

| | Metal side (measured) | CUDA side |
|---|---|---|
| Machine | Mac mini (Mac16,10), Apple M4: 10 CPU cores (4 performance, 6 efficiency), 16 GB unified memory | pending: one NVIDIA RTX 5090, as the plan requires |
| OS | macOS 26.5.1 (25F80) | pending |
| Compilers | Apple clang 21.0.0 (clang-2100.1.1.101). MetalPuffer compiles its Metal shaders from source at run time (`newLibraryWithSource`); no offline Metal compiler is installed | pending: the CUDA toolkit and driver are recorded by `runner/doctor.py` |
| Python | 3.15.2 (runner and analysis only; standard library) | pending |
| Engine | MetalPuffer at commit `b07d140` on branch `bench/pufferlib-parity`, binary SHA-256 `52a5e2d0…f934` | PufferLib branch `5.0` at `64e45702080a4fd60873ba0fbd0de6f08a16520b`, built with its own `build.sh breakout --cu` |
| Evaluator | `build/breakout_eval`, SHA-256 `325e9821…8665`, on the Mac for both engines | (the same binary, on the Mac) |
| Analysis | `compare.py` at commit `fbedbc0` | (the same) |
| Power | AC power, Low Power Mode off, `caffeinate`; no thermal or performance warning recorded at the start | pending |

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

## 3. Environment compatibility matrix

Details and sources: [compatibility.md](compatibility.md).

| Environment | PufferLib 5.0 | MetalPuffer | Status |
|---|---|---|---|
| Breakout | native CUDA env, `breakout.cu` | `examples/puffer_breakout.metal`, a port of `breakout.cu` operation by operation | ported and benchmarked; parity measured on Metal, pending on CUDA |
| Squared | CPU env only (`squared.h`), stepped with OpenMP and a host-device round trip every step | `examples/puffer_squared.metal`, a GPU port | ported; parity measured |
| Admiral | native CUDA env, `admiral.cu`, but upstream trains it on the CPU env: self-play and two policies, which `pufferl.cu` refuses on GPU envs | `examples/puffer_admiral.metal`, a GPU port of `admiral.cu`. MetalPuffer cannot train it without a core change: its multi-discrete actions allow 8 branches and 32 logits, and Admiral needs 15 and 65 | ported for parity and env-only speed; parity measured on Metal, pending on CUDA; trained on neither engine |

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

**CUDA:** pending. `cuda/breakout_parity_cuda.cu` and `cuda/admiral_parity_cuda.cu` run the same batteries against
`breakout.cu` and `admiral.cu` on the GPU. The CUDA runner runs the parity stage before tuning, as a gate:
a failure stops the session unless `--continue-without-parity` is given.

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

**Native evaluation of the confirmatory final checkpoints** (amendment 5; 1,024 envs, seed 900002, each env played in
the Metal port and in the reference env with the same draws):

| Arm (MetalPuffer) | Runs | Native score | Native minus evaluator | Envs never diverged | Median divergence step |
|---|---|---|---|---|---|
| Defaults | 30 | 84.60 (59.47–109.72) (measured) | +0.83 (−0.91 to +2.56) (calculated) | 0 of 1,024 in every run (measured) | 1 (measured) |
| Tuned | 30 | 141.05 (129.69–152.40) (measured) | +0.37 (−1.32 to +2.06) (calculated) | 0 of 1,024 in every run (measured) | 1 (measured) |
| PufferLib arms | pending | pending | pending | pending | pending |

Both intervals include 0, so the plan's mark for an engine whose native scores differ from the evaluator's is not
set for MetalPuffer. With the 1-ulp launch angle, every pair of games parts at the first step. The native and
reference games of an env are therefore separate samples, and each run's difference carries the noise of two
1,024-episode means (SD 4.5–4.7 over runs). An effect the size of the evaluator check's (+1.0 to +1.5) would be
detected only about 20–40% of the time at this precision (calculated).

## 5. Controlled throughput comparison (Track A)

Workload: 4,096 envs × 32 steps, MinGRU 32×4, 2 minibatches of 65,536, one pass, 419 rollouts (54,919,168 agent
steps); breakout.ini's γ, λ, clip and coefficients on both engines, each engine's own optimizer.

| | MetalPuffer (M4) | PufferLib (RTX 5090) |
|---|---|---|
| Steady-state agent steps/s (from 10% of the budget) | mean 5.614M (5.590M–5.639M), median 5.607M, SD 0.065M, n = 30 (measured) | pending |
| End-to-end agent steps/s (budget / process wall time) | mean 5.560M (5.536M–5.583M), n = 30 (measured) | pending |
| Sustained block: 10 runs back to back | mean 5.608M (5.594M–5.622M); last run's rate / first run's 1.006 (calculated) | pending |
| Physics frames/s (3 per agent step) | median 16.82M (calculated) | pending |
| Time per rollout: rollout, update | median 6.51 ms, 16.86 ms (measured); the rollout is 28% (calculated) | pending |
| Time outside the engine's clock (setup, teardown) | median 0.08 s (calculated) | pending |
| Peak memory (physical footprint) | 0.24 GiB (measured) | pending |
| CPU use | 0.02 cores (measured) | pending |
| Training return at the end, from the engine's log | mean 6.77 (6.70–6.83) (measured; descriptive) | pending |
| MetalPuffer / PufferLib, steady state and end to end | pending | pending |

Without amendments 6 and 7's 23 flagged runs, the steady rate is 5.603M (5.584M–5.621M), n = 23 (measured).

Track A saves no checkpoints, so it has no evaluator score and no cold start: the plan defines cold start from the
engine's log, but the analysis anchors it on the first checkpoint's file time, so it reports none for Track A. The
training return comes from MetalPuffer's own log, so it is not the evaluator's number. It shows only that the runs
did not leave the plateau. When PufferLib's Track A runs, the plan reports their learning as that of a different
algorithm on the same task, so a speed ratio will compare speed alone.

## 6. Best-native throughput comparison (Track B)

**Tuning** (development data; [results/tuning/metalpuffer.md](results/tuning/metalpuffer.md)). Each engine gets 24
random-search trials of its own hyperparameters, with a 600 s limit per trial. Trials are ranked by the time to a
score of 50. On Metal only trial 10 reached 50, after 110.7 s, so it became the tuned arm: MinGRU 128×5, 16,384 envs
× 256 steps, 3 epochs of 128 minibatches, AdamW at 0.0026. Four trials diverged to NaN. PufferLib's 24 trials are
pending. Its baseline, `breakout.ini`, comes from upstream, whose sweep settings for it allow up to 1,200 runs;
how many upstream used is not recorded. The plan reports that advantage rather than removing it.

**Throughput of each Track C arm** (measured unless marked):

| | MetalPuffer defaults | MetalPuffer tuned | PufferLib defaults | PufferLib tuned |
|---|---|---|---|---|
| Steady-state agent steps/s | 1.051M (1.046M–1.055M) | 0.327M (0.326M–0.328M) | pending | pending |
| End-to-end agent steps/s | 1.050M (1.045M–1.055M) | 0.327M (0.326M–0.328M) | pending | pending |
| Rollout / update per rollout | 9.54 ms / 52.80 ms | 1,329 ms / 11,388 ms | pending | pending |
| Optimizer samples per agent step | 2 (calculated) | 3 (calculated) | pending | pending |
| Optimizer samples/s | 2.10M (calculated) | 0.98M (calculated) | pending | pending |
| Cold start: launch to the engine's clock | 0.09 s (calculated) | 0.26 s (calculated) | pending | pending |
| Peak memory | 0.18 GiB | 1.62 GiB | pending | pending |
| CPU use | 0.007 cores | 0.006 cores | pending | pending |

The best configuration MetalPuffer found runs 17 times slower per agent step than Track A's workload. It is a
five-layer, 128-wide MinGRU trained for 3 epochs on 4.2M-sample batches with a 256-step horizon. What that buys is
learning (section 7).

## 7. Time-to-equivalent-learning comparison (Track C)

Time to a threshold is from process launch to the file time of the first checkpoint whose evaluation (256 envs, seed
900001) reaches it. A run that never gets there is censored at its exit.

| Threshold | Defaults: reached (Wilson) | Defaults: KM median time | Tuned: reached (Wilson) | Tuned: KM median time |
|---|---|---|---|---|
| 20 | 25/30 (0.66–0.93) | 36.3 s (31.1–42.9) | 30/30 (0.89–1.00) | 90.1 s (88.9–91.3) |
| 50 | 16/30 (0.36–0.70) | 47.3 s (38.5 to not reached) | 30/30 (0.89–1.00) | 126.9 s (116.6–129.0) |
| 100 | 12/30 (0.25–0.58) | not reached (at least 47.4 s) | 28/30 (0.79–0.98) | 153.0 s (142.5–154.9) |
| 200 (secondary ladder) | 1/30 | not reached | 0/30 | not reached |
| 432 and 864 (secondary ladder) | 0/30 | not reached | 0/30 | not reached |

All calculated. "Not reached" means fewer than half the runs got there before their budget ran out.

- **Final score** (1,024 envs, seed 900002; measured): defaults mean 83.77 (58.72–108.82), median 58.49
  (31.78–113.34), SD 67.09, range 8.02–234.86; tuned mean 140.68 (129.40–151.96), median 142.39 (126.78–152.49),
  SD 30.20, range 65.52–193.51.
- **The arms trade speed for reliability.** The defaults arm gets to 20 and 50 sooner, in the runs that get there at
  all. Five of its runs never reached 20: their best checkpoints scored 7.6 to 19.5. The tuned arm takes 2.5 times
  as long to reach 20, but every run arrives, and it alone reaches 100 reliably.
- **Secondary time,** from the zero of the engine's clock: medians 0.1 s (defaults) and 0.2–0.3 s (tuned) below
  the primary ones (calculated). MetalPuffer's cold start does not matter at this scale.
- **Without the flagged runs** (amendments 6 and 7): the medians stay within one checkpoint interval. For example,
  the tuned arm's median time to 50 is 117.4 s (114.7–128.3) with n = 18. Tuned checkpoints come about every 13 s, and
  the median falls between two of them, so dropping runs can move it by one interval.
- **Cross-engine tests:** log-rank, RMST, Fisher's exact test, Welch's t test and TOST on final scores, all pending.

## 8. Sample efficiency

Agent steps at the first checkpoint that reached each threshold, over the runs that reached it (calculated):

| Threshold | Defaults: median (IQR) | Tuned: median (IQR) |
|---|---|---|
| 20 | 35.7M (27.3M–43.0M), n = 25 | 29.4M (29.4M–29.4M), n = 30 |
| 50 | 39.3M (32.8M–45.1M), n = 16 | 41.9M (37.7M–41.9M), n = 30 |
| 100 | 42.5M (38.0M–46.4M), n = 12 | 50.3M (46.1M–50.3M), n = 28 |

The tuned arm saves a checkpoint every rollout of 4,194,304 steps, and the defaults arm every 1,048,576 steps.
Steps to a threshold are therefore known only to within one interval: tuned figures can overstate by up to 4.2M
steps. The medians differ by 6.3M steps at 20, 2.6M at 50 and 7.8M at 100, untested, and each covers only the runs
that reached the threshold, so these figures do not show which arm uses fewer samples. Learning curves against steps and against wall time, with 95%
bands, are in `charts/return_vs_steps.svg` and `charts/return_vs_time.svg`. PufferLib: pending.

## 9. Energy efficiency where measured

The Mac's figures are package power (CPU + GPU + ANE) from Apple's energy model via `powermetrics`: **estimated**.
Apple's manual says they "should not be used for any comparison between devices". The CUDA runner records the board's own sensor through
`nvidia-smi`: GPU board power only. The two are different quantities, so no energy ratio between the engines is
reported, and none will be unless both are measured at the wall with the same kind of meter.

| MetalPuffer arm | Mean package power | Energy per run | Energy per million agent steps |
|---|---|---|---|
| Track A | 13.8 W | 135 J | 2.46 J (IQR 2.42–2.56) |
| Sustained | 13.6 W | 134 J | 2.43 J (IQR 2.42–2.44) |
| Defaults | 14.7 W | 771 J | 14.0 J (IQR 13.8–14.2) |
| Tuned | 14.2 W | 2,406 J | 44.1 J (IQR 42.2–45.7) |

All estimated: medians over runs, from 35,015 samples taken about every 0.25–0.43 s and matched to each run's window.
PufferLib's board energy is pending. The plan also names energy to threshold, which the analysis does not compute yet.

## 10. Statistical uncertainty

- **Throughput is tight.** The steady rate varies by 1.1–1.2% between runs in each 30-run arm and by
  0.34% in the sustained block (SD / mean; calculated). A cross-engine
  ratio will carry an interval of a few tenths of a percent, unless PufferLib varies more.
- **Learning is not.** The defaults arm's final scores have an SD of 67 on a mean of 84. With 30 runs, its mean is
  known to ±25 points, so only a large difference between the engines' defaults could show. The tuned arm (SD 30) is
  about twice as precise.
- **Multiple comparisons:** the plan's three Holm families (throughput, 2 tests; time to threshold, 6; final score, 2)
  are all pending, because each test needs both engines. Supporting tests are reported with unadjusted p values and
  labelled as such.
- **The flagged runs.** Without them, no throughput, timing, time-to-threshold or energy result moves beyond its
  interval or by more than one checkpoint interval (sections 5 and 7; `summary.md`). Final scores, sample
  efficiency, training return, native scores, memory and CPU use were not recomputed without them.
- **Determinism of the scoring.** 43 checkpoints re-evaluated with the same build matched in every field but wall
  time, and the native harness, which shares the evaluator's policy code, sampler and protocol, reproduced all 60
  final scores exactly (section 4).

## 11. Performance bottlenecks

Measured, and calculated from measured times.

- **The env is not the bottleneck.** Stepping Breakout alone runs at 381.8M transitions/s. That is 19 times Track A's
  rollout rate (20.1M agent steps per second of rollout, which includes the policy) and 68 times its training rate.
- **The update dominates.** It takes 72% of each Track A iteration (16.86 of 23.37 ms), 85% in the defaults arm and
  90% in the tuned arm, where one update is 3 epochs over 4.2M samples with a 256-step horizon: 11.4 s per rollout.
  These are steady-window means of the moving averages (α = 0.15) that the engine logs. Each iteration's own times,
  recovered from them, give the same shares to within 0.03 points and the tuned arm's update as 11.5 s
  (calculated).
- **Model size.** The size sweep (amendment 4; exploratory) ran Track A's workload at hidden sizes 32, 64, 128 and
  256. It trained at 5.57M, 2.95M, 1.03M and 0.31M steps/s (medians of 3; measured). Each doubling cost 1.9, 2.9 and
  3.4 times, approaching the 4 times by which a MinGRU's matrix work grows. At the sizes that learn, MetalPuffer is
  bound by its own network kernels.
- **The host is idle.** MetalPuffer uses 0.6–2% of one CPU core. Cold start is 0.09–0.26 s, and all the time outside
  the engine's clock, cold start included, is 0.04–0.32 s per run (medians by arm).
- **The update takes 85–90% of each iteration in the configurations that learn.** That share covers GAE, the forward
  and backward passes, the optimizer and synchronisation together; the confirmatory logs split it no further.
  Phase 9's profile, below, splits it.
- PufferLib's profile (its rollout, inference, env and copy shares) is pending.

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

- **The comparison is incomplete** until the CUDA side runs. Nothing here says how MetalPuffer compares with PufferLib.
- **Track A measures speed only.** On MetalPuffer its workload does not leave the plateau within its budget (section
  1). A Track A speed ratio will be a ratio of speeds of two different algorithms, one of which stalls at this
  setting.
- **The defaults arm is erratic:** 5 of 30 runs never reached 20, and final scores span 8 to 235.
- **Checkpoint spacing limits time resolution:** about 1 s for the defaults arm and 13 s for the tuned arm. Times
  and steps to a threshold are upper bounds within one interval.
- **The training return lags the evaluator** when a run improves fast over few, large rollouts. The tuned arm's
  training return at the end was 85.7, against an evaluator score of 140.7, because it averages episodes played by
  earlier policies. It is reported as descriptive only.
- **The Mac was not idle for all of its confirmatory session** (amendments 6 and 7). A diagnostic evaluation,
  compiles, tests and, for about a second, one GPU test ran during runs 1–16; light tests ran during runs 24–30.
  Those 23 runs are flagged. The primary analysis keeps them, and every Metal throughput and time-to-threshold result
  is also reported without them.
- **The evaluator check failed for trial 08's MLP** (development data; section 4). At the scale of the confirmatory
  final checkpoints, native play found no difference, but it could not detect one as small as the check's.
- **Cold start was measured on a machine that had run MetalPuffer before.** The operating system's shader cache was
  therefore probably warm. A first-ever compile was not measured.
- **Energy is estimated** by Apple's model for the package only. It cannot be compared with NVIDIA board power, and
  energy to threshold is not computed.
- **Env-only throughput** was measured for Breakout and Admiral (section 4), not for Squared.
- **PufferLib's defaults come from upstream, whose sweep allows up to 1,200 runs, against 24 trials here** (plan,
  Track B). That favours PufferLib's defaults arm, and the plan keeps it.
- **One machine per platform,** and no wall-power meter.
- **Code changed after the Metal runs ended** (17:35 UTC). The changes to what this report uses:
  - `7a5d50c`, `2e9e52c`, `576d3a0`, `472b1bd` and `999dbc1`: native play, its verification and the results
    without the flagged runs, which amendments 5–7 specified before any evaluation. The evaluator built from the
    current tree has the session's SHA-256;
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

## 13. Exact reproduction commands

From the repository root, on the branch `bench/pufferlib-parity` ([README.md](README.md) has each step's details):

```sh
# Metal (Apple silicon Mac)
bash bench/cross-platform/run_metal.sh tuning
python3 bench/cross-platform/runner/select_tuned.py bench/cross-platform/runs/metal/<tuning session> metalpuffer --write
bash bench/cross-platform/run_metal.sh confirmatory
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/metal/<confirmatory session>/*/
PYTHONPATH=bench/cross-platform python3 -m runner.native_eval \
    bench/cross-platform/runs/metal/<confirmatory session>/defaults-*/ \
    bench/cross-platform/runs/metal/<confirmatory session>/tuned-*/
bash bench/cross-platform/run_metal.sh sizes

# CUDA (Linux, one NVIDIA GPU): checks, fetch, build, parity gate, tuning, selection, confirmatory runs, native
# play, sizes and archive
bash bench/cross-platform/run_cuda.sh --install-deps

# Back on the Mac, with the CUDA session copied to bench/cross-platform/runs/cuda/<session>
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/cuda/<session>/confirmatory/*/
python3 bench/cross-platform/compare.py --metal bench/cross-platform/runs/metal/<confirmatory session> \
    --cuda bench/cross-platform/runs/cuda/<session>/confirmatory --metal-power <capture file> \
    --charts bench/cross-platform/charts --metal-sizes bench/cross-platform/runs/metal/<sizes session> \
    --cuda-sizes bench/cross-platform/runs/cuda/<session>/sizes
python3 bench/cross-platform/verify.py bench/cross-platform/runs/metal/<confirmatory session> \
    bench/cross-platform/runs/cuda/<session> --reevaluate 3
```

The Metal analysis in this report is reproduced, byte for byte, by the commands in
[results/confirmatory/README.md](results/confirmatory/README.md), without a GPU. Phase 9's commands are in
[results/optimization/20261216T231628Z-2aa45f7/README.md](results/optimization/20261216T231628Z-2aa45f7/README.md).

## Appendix: three X posts (drafts, not posted)

Drawn only from the measured and verified Metal results above. None compares the engines, because no PufferLib
number exists yet.

1. PufferLib's Breakout, ported to Metal, trains at 5.6M agent steps/s on an M4 Mac mini (4,096 envs × 32,
   MinGRU 32×4; 30 runs). Caveat: on MetalPuffer that config stalls at a score near 7 within its 55M steps. The
   configs that do learn run at 1.05M and 0.33M steps/s.
2. Scored by an independent evaluator on PufferLib's own breakout.cu, built for the CPU: tuned MetalPuffer reached
   a score of 100 in 28 of 30 seeds (median 153 s on an M4), with a final score of 141 (95% CI 129–152).
3. MetalPuffer vs PufferLib 5.0: the Metal side is done. Its env ports match PufferLib's env code (built for the
   CPU) bit for bit once math-library values and FMA use are matched. Raw data sealed; 43 random checkpoints
   re-scored identically. No head-to-head until the RTX 5090 run.
