# Breakout on a base M4 · December 20, 2026

**No fresh cross-system winner can be established.** The previously used
provider returned zero authorized instances. No machine was rented. The
M4 results below use an audited numerical compatibility build. The stock
Metal plugin failed replay. Independently, a NaN ended one of twelve M4
tuning runs. The [analysis](derived/summary.json) requires complete records
for a paired result. Adding a CUDA session alone cannot qualify this
archive for ratios. The single-system estimates retain the failure.

The selected 100M-step native configuration reached a raw score of 700 in
**3.938 s of active training** (95% CI 3.710–4.043) and **5.661 s from
launch through CPU verification** (5.420–6.033). All 30 final policies
averaged at least 700. Their mean was 837.64 (825.25–846.97). The fixed
55M-step recipe reached 700 earlier, in **2.365 s active** and **3.454 s
through verification**, despite processing fewer steps per second. Its
schedule is a separate control. It was never substituted for the selection.

[Seven-page review PDF](output/pdf/breakout-m4.pdf) ·
[Full statistical tables](derived/metal_tables.md) ·
[Training seeds](derived/runs.csv) · [All checkpoints](derived/checkpoints.csv) ·
[Commands](REPRODUCE.md) · [Technical differences](TRACKS.md) ·
[Data and code index](README.md)

## Primary comparison

A is the adapted FP32 workload. All other rows use B, the native choice
locked before confirmation. “Best” refers to this four-candidate search.
SPS is the median after seven rollouts. Sustained SPS is measured in a
separate ten-process block. Thresholds are Kaplan–Meier medians of active
time at the first independently scored hit. Launch through verification
includes setup and all preceding evaluations. The score is a mean across
seeds. The memory figure is the maximum across B’s confirmation runs.
Dashes denote missing evidence. [Recompute the table](headline.py) with
`python3 headline.py --check`.

<!-- BEGIN outcomes -->
| Metric | MetalPuffer M4 | PufferLib RTX 5090 | Ratio |
|---|---|---|---|
| Environment parity | Stock failed. Corrected FP16, JIT and FP32 passed locally | Unverified | — |
| Matched training SPS · A | 2.472M | — | — |
| Best native training SPS · B | 18.979M | — | — |
| Sustained native SPS · B | 19.047M | — | — |
| Time to 100 | 1.561 s | — | — |
| Time to 300 | 2.387 s | — | — |
| Time to 500 | 3.407 s | — | — |
| Time to 700 | 3.938 s | — | — |
| Time to 800 | 4.231 s | — | — |
| Launch through verified 700 | 5.661 s | — | — |
| Steps to 700 | 74,973,184 | — | — |
| Final independent CPU score | 837.64 / 864 | — | — |
| Successful seeds at 700 | 30/30 reached it, 30/30 finished above it | — | — |
| Fresh process startup | 78.4 ms | — | — |
| Fresh launch through exit | 9.023 s | — | — |
| Peak memory · max physical footprint | 421.50 MiB | — | — |
| Energy through verified 700 | 202.0 J · PSTR estimate | — | — |
| Performance per US dollar | 31,797 sustained steps/s | — | — |
<!-- END outcomes -->

The M4 build and CPU reference pin MetalPuffer
[`d079611`](https://github.com/New1Direction/metalpuffer/tree/d079611c09025e0af35f1e301c3ae16b7a8cae8e)
and PufferLib
[`64e4570`](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b).
The official default branch `5.0` still pointed to the earlier study’s
commit at fetch time. [Branches, releases and provider check](manifests/sources.json)
are recorded separately from the build. A [follow-up on December 21 UTC](manifests/availability.json)
confirmed unchanged default branches and zero available instances.
The [offline Linux rehearsal](PORTABILITY.md#portable-archive-rehearsal-on-linux)
linked the packaged CUDA code. It provides no device measurements.
PufferLib’s official CPU executable
plays or evaluates checkpoints. Its native trainer requires CUDA. There
is no supported M4 training comparison at this pin, either Metal, MPS or CPU.
[Track C source review](TRACKS.md#c--same-m4).

## What learned, and at which budget?

Each of A, B and H had 30 fresh confirmation seeds, 241031–241060. Each
seed ran all three in balanced random order. Each final policy played
1,024 independent games in the same CPU evaluator. Each configuration
therefore has 30,720 final games. The inferential unit is a training seed.

| Workload | A · Matched | B · Selected native | H · Fixed recipe |
|---|---:|---:|---:|
| MinGRU layers × width | 4 × 32 | 2 × 32 | 2 × 32 |
| Training precision | FP32 | Mixed FP16 | Mixed FP16 |
| Sequences per rollout × horizon | 4,096 × 32 | 4,096 × 32 | 4,096 × 32 |
| Minibatches × samples | 2 × 65,536 | 2 × 65,536 | 4 × 32,768 |
| Consumed steps | 99,876,864 | 99,876,864 | 54,919,168 |
| Optimizer updates | 1,524 | 1,524 | 1,676 |
| Steps to 700 | 74,973,184 | 74,973,184 | 39,976,960 |
| Training seconds to 700 | 29.665 | 3.938 | 2.365 |
| Launch through verification at 700, s | 36.734 | 5.661 | 3.454 |
| Training-log seconds to 700 | 30.563 | 4.047 | 2.770 |
| Mean last training-log score | 838.20 | 835.67 | 838.58 |
| Mean final CPU score [95% CI] | 842.22 [832.32, 849.24] | 837.64 [825.25, 846.97] | 837.81 [829.46, 845.22] |
| Median final CPU score | 847.87 | 849.40 | 844.30 |
| Minimum final CPU score | 729.31 | 710.90 | 769.76 |
| Mean final score / 864 | 0.975 | 0.969 | 0.970 |
| Truncated final episodes | 49 | 85 | 59 |
| Final games scoring 864 | 25,227 | 24,808 | 24,852 |
| Seeds reaching 700 / 800 | 30 / 29 | 30 / 27 | 30 / 28 |

B reached 700 on 30 of 30 seeds (Wilson 95% interval 88.6%–100%).
At 800, three B runs, one A run and two H runs were right-censored.
No confirmation or thermal run crashed, timed out or reported a NaN.
The [schedule](raw/metal/confirm/plan.json) and [outcomes](raw/metal/confirm/completed.json)
include every launch. The identical seed numbers do not imply identical
random streams between training implementations.

![CPU score by environment steps](charts/score_steps.svg)

The table below shows the arithmetic mean across those same 30 seeds.
The last whole rollout by each ceiling is evaluated. A rollout contains
131,072 decisions. There is no interpolation to a later step. One agent
decision is one transition and three simulated frames. The horizon counter
advances once per decision. A game can end partway through a frame skip.

| Ceiling | Actual decisions | A | B | H |
|---|---:|---:|---:|---:|
| 1M | 917,504 | 1.20 | 2.45 | 5.37 |
| 5M | 4,980,736 | 4.31 | 4.49 | 4.56 |
| 10M | 9,961,472 | 17.58 | 6.16 | 31.78 |
| 25M | 24,903,680 | 173.60 | 107.09 | 292.82 |
| 50M | 49,938,432 | 373.48 | 320.90 | 830.22 |
| 55M | 54,919,168 | 418.96 | 410.99 | 837.81 |
| 100M | 99,876,864 | 842.22 | 837.64 | — |

At 39,976,960 decisions, H averaged 708.05 versus 262.30 for B. By the
end, their means were close. H took smaller minibatches, made more
optimizer updates in total, and decayed its learning rate over a shorter
schedule. The experiment cannot isolate how much each difference mattered.
It shows why ranking configurations by throughput alone can mislead.

Intermediate checkpoints use 128 episodes. Final checkpoints use 1,024.
The first hit can be noisy, can precede a later decline and lies on a
coarse decision grid. H has a shorter follow-up window. At 55M its
evaluation population also differs from A and B. [Final score spread](charts/final_scores.svg)
and [reliability at each threshold](charts/reliability.svg) provide separate
checks. Each truncated game contributes its actual score at 36,000 decisions.

![Score by synchronized training time](charts/score_time.svg)

![Fraction reaching 700 by training time](charts/time_to_700.svg)

## What the clocks include

Times below are medians across the 30 confirmation processes. The
[clock observer](train.py) uses monotonic events and blocks on the GPU
queue and any deferred CPU work. The controller acknowledges a save only
after the CPU score has arrived. All jobs continue to the scheduled
budget. **Time to verification is measured live.** The second offline
rescore contributes no timestamp to the threshold calculations.

| Seconds per process | A | B | H |
|---|---:|---:|---:|
| Launch to initial device fence | 0.098 | 0.078 | 0.075 |
| Active training | 40.411 | 5.281 | 3.227 |
| Checkpoint writes | 0.0139 | 0.0055 | 0.0030 |
| Policy export | 1.397 | 0.846 | 0.484 |
| CPU evaluation | 15.110 | 2.809 | 1.895 |
| Launch to process exit | 56.985 | 9.023 | 5.692 |
| Launch to exit, ten-run series without in-process CPU scoring | 39.492 | 5.317 | 3.225 |

The medians need not add. See the [full time breakdown](derived/metal_tables.md#elapsed-time-by-phase)
for process entry, initialization, pause and teardown. The median measured
GPU-to-CPU completion gap charged to active training was 68.6 ms for B and
26.0 ms for H over each full run. These are measured waits under the
corrected observer, not estimates of the earlier bias.

[The clean trainer build](manifests/build_v2.json) took 19.874 s. The
diagnostic and profiling builds took another 4.646 s and 10.552 s. These
are build costs. Runtime MSL compilation, pipeline setup, math table load,
allocation and initialization are included between process entry and the
initial device fence. Every job starts a new process with the application
pipeline cache disabled. OS and driver caches can be warm. No factory-cold
OS time is claimed. The first seven rollouts remain in training and
end-to-end times. Steady-state rates exclude them.

![Launch through independent verification](charts/score_end_to_end.svg)

### Component diagnostics

[Separate probes](raw/metal/components/components.json) measure environment
replay, policy forward plus action sampling, and the device training span.
They use the same compiled math corrections. The environment test uses
five blocks of 4,096 × 4,096 decisions with random actions. Inference uses
the final policy of seed 241031, 4,096 lanes and five measured blocks of
128 forwards after one warm block. The optimizer diagnostic uses development
seed 240003 and 96 measured iterations after eight warm iterations.

| Measurement | A | B | H |
|---|---:|---:|---:|
| Environment only, M transitions/s | 289.86 | 284.36 | 284.36 |
| Inference, M decisions/s | 12.31 | 22.25 | 28.75 |
| PPO device span, M nominal training samples/s | 3.02 | 28.98 | 25.06 |
| Optimizer updates per device second | 46.03 | 442.24 | 764.69 |
| Confirmation steady training, M transitions/s | 2.472 | 18.979 | 17.155 |
| Sustained training, M transitions/s | 2.537 | 19.047 | 17.494 |
| Last development rollout reward sum | 5,534 | 1,914 | 3,732 |
| Same rollout after reward clipping | 3,873 | 1,883 | 3,177 |

B and H share the FP16 environment probe. Their GPU inference measurements
are separate runs on the same network shape. The observed variation has no
causal interpretation. The device training span can overlap CPU work on
the hybrid path. Its numerator is the nominal minibatch population. It does
not measure complete hybrid training throughput. The full synchronized rates
account for all training work. Never sum the component rates.

The reward sums cover 131,072 decisions in one separate development rollout.
They are **training feedback**. A broken brick contributes 1, 4 or 7 raw
points. PPO clips decision rewards, while the evaluator uses the game score
recorded at termination. The normalized statistic divides by 864. None of
these measures uses MetalPuffer’s built-in 37-feature task or its return of 20.

![Throughput by configuration](charts/throughput.svg)

## Parity, inference and failed attempts

- [Replay](ENVIRONMENT_PARITY.md) used the pinned upstream CUDA source as
  a C reference. The stock Metal port diverged. A benchmark-only correction
  for trigonometry, constant folding and subnormals passed every discrete
  comparison on 30,035,968 transitions per tested path, with zero state
  drift. The FP16 maximum observation discrepancy was half a binary16
  subnormal spacing. No bins violated the specified rounding rule. Of
  these transitions, 12,582,912 came from the 12,288-lane free-running
  replay without resynchronization. Lockstep tests do not count as additional independent games.
- [The matched update](TRACKS.md#shared-update-diagnostic) uses 16,192
  parameters and two sequential minibatches. Metal’s relative L2 error in
  the weight change was 0.00005582 against the independent double-precision
  calculation. No unexecuted CUDA update is presumed equivalent.
- [CPU rescoring](raw/rescored/summary.json) reproduced 1,927/1,927
  checkpoint records across 377,472 games, including all valid policies
  from the failed trial. All 146 complete finals re-exported identically
  and passed batch-independence checks. The unsharded scorer reproduced
  every game in the designated full-size A, B and H cross-checks.
- [Native sampling](raw/metal/sampler/report.json) compared 598,016 native
  decisions against the actual random draw. The native logits reproduced
  every action. With the exported CPU logits, 256 actions differed. All
  final policies met the frozen precision-specific thresholds. This
  supplements the common-draw and greedy checks below.

| Native inference on confirmation finals | A | B | H |
|---|---:|---:|---:|
| Decisions tested per arm | 122,880 | 122,880 | 122,880 |
| Greedy action differences | 1 | 69 | 78 |
| Common-draw sampled differences | 0 | 73 | 90 |
| Worst relative RMS, logits | 9.40e−7 | 0.00195 | 0.00258 |
| Worst relative RMS, hidden state | 4.15e−7 | 0.00113 | 0.00128 |
| Worst mean probability TV | 2.75e−7 | 0.000896 | 0.001008 |

Each trace includes terminal resets and carried states. The inference test
uses native rollout operators with instrumentation on a fixed sequence.
It does not guarantee the same long-run trajectory under GPU sampling.
The common independent CPU score remains the endpoint.

[The amendment](AMENDMENTS.md) withdrew all of v1 after identifying CPU
work that could finish during a checkpoint pause. It includes 15 smoke,
12 tuning and 36 finished confirmation jobs plus one interrupted job. The
entire confirmation cohort advanced by 30 on both platforms. No v1 run
contributes to the new estimates.

All 15 v2 smoke runs passed. Each of the four candidates received three
100M-step tuning allocations. All had three hits at 700. The frozen
[selection](raw/metal/selection.json) ranked `two_large` first at 3.971 s,
followed by `prior` at 4.117 s, `three` at 4.736 s and `deep` at 5.244 s.
The [`prior` run on seed 240202](raw/metal/tuning/tuning-prior-240202/)
reported a NaN at iteration 576 after 75,628,544 steps. It had already
reached 700. The 16 valid checkpoints remain in the archive. Its final
score is missing. No failed job was retried or replaced. The shorter H
schedule used different confirmation seeds.

## What was reproducible?

A [separate calculation](independent_check.py) reconstructed the 45 survival
curves and median intervals, the final score intervals and the steady
rates directly from raw episode rows and clock events. A [clean M4
rebuild](REPLICATION.md) reproduced all 31 training artifacts and the
replay outcomes. All three FP32 smoke policies repeated byte for byte.
All twelve hybrid smoke policies changed despite identical seeds. In
separate development tests both a fixed CPU share and fixed assignment
of chunks to workers were needed for identical hybrid weights. We kept
the adaptive trainer for all measured jobs. The estimates describe the
observed distribution over 30 launches per configuration.

A [CPU portability check](PORTABILITY.md#complete-final-game-populations)
used the three final policies for seed 241031 on Linux x86-64 under
emulation. Native host libraries changed 63 of 3,072 game records,
including 27 scores. Changing only the environment trig functions in
a diagnostic recovered all records. This supports using one common CPU
for scoring and withholding a comparison until both native gates pass.
The [historical reconstruction](HISTORY.md#rebuilding-and-separating-the-earlier-gpu-evaluation)
separates episode selection, actions and inference for the prior failed
evaluator check. All these controls are excluded from the primary estimates.

## Resources, cost and sustained operation

The [host record](raw/metal/confirm/plan.json) identifies a Mac mini
Mac16,10, base M4 with four performance and six efficiency CPU cores, a
ten-core GPU, 16 GiB unified memory and 2.07 GiB free plus 4.13 GiB inactive
at confirmation start. The host ran macOS 26.5.1 (25F80), SDK 26.5,
Apple Clang 21.0.0 and Metal 4 with AGX 351.2. It used AC power with Low
Power Mode disabled. No thermal warning was recorded. B and H use **Metal
plus six CPU threads with SME2**. Their rates characterize this hybrid
implementation on the complete machine.

| Ten consecutive fresh starts per run block | A | B | H |
|---|---:|---:|---:|
| Last three vs first three, change in median SPS | −0.45% | −0.88% | −2.76% |
| Mean active power, W | 21.53 | 44.55 | 42.65 |
| Peak sampled active power, W | 25.70 | 49.91 | 47.01 |
| Mean launch-to-exit energy, J | 850.13 | 236.58 | 137.59 |
| Median active J per million transitions | 8.52 | 2.35 | 2.57 |

In the separate confirmation series the median **launch-through-verified-700**
energy was 844.6, 202.0 and 107.3 J for A, B and H. The maximum observed
trainer physical footprints were 639.88, 421.50 and 378.38 MiB. Resident
set size and physical footprint are distinct OS counters. They exclude
the memory of the separate evaluator processes.

Power uses Apple’s undocumented PSTR system sensor. The [SMC key reference](https://github.com/sebhildebrandt/macos-smc/blob/main/docs/smc-keys.md)
identifies this key as system power. Treat these as approximate readings.
The sampler requested 10 Hz. The median numbers of changes in the ten-run
series were just 39, five and three per process. Energy uses trapezoids with
linear interpolation to the exact boundaries and no idle subtraction. The
intervals capture variation across seeds, excluding calibration and refresh
uncertainty. There was no calibrated AC wall meter or comparable RTX system
power measurement. OS thermal state stayed nominal. Rate changes alone do
not identify thermal throttling.

[Energy per million steps](charts/energy.svg) · [Ten-run sequences](charts/sustained.svg)

The launch-price denominator is [Apple’s $599 base computer](https://www.apple.com/newsroom/2024/10/apples-new-mac-mini-is-more-mighty-more-mini-and-built-for-apple-intelligence/).
B’s median sustained 19,046,504.49 steps/s divided by $599 gives 31,797
steps/s per US dollar. [NVIDIA’s $1,999 figure](https://nvidianews.nvidia.com/news/nvidia-blackwell-geforce-rtx-50-series-opens-new-world-of-ai-computer-graphics)
covers a graphics card alone. No full RTX system price or cross-system
ratio is assumed. [Price assumptions](manifests/measurement_notes.json)
exclude taxes, displays, peripherals and electricity.

## Historical controls and limits

The [December 16–18 comparison](../cross-platform/RESULTS.md) reported
5.614M and 77.705M mean steady steps/s for its original controlled workloads.
That comparison used different precision, optimizer settings, timing and
parity conditions. Even though the official PufferLib hash matches the
current pin, its historical RTX rates are ineligible for the present table.
The [old two-layer M4 run](../looped_m4/README.md) reported 17.40M sustained
steps/s, a 2.7495 s **training-log** crossing, 833.77 reference points and
12/12 hits. Its log clock and seeds differ from this study.

The [historical GPU audit](ENVIRONMENT_PARITY.md#arithmetic-in-the-historical-cuda-runs)
exposes discrete trajectory divergence under native math. Historical policy
rescoring and environment controls are documented [separately](HISTORY.md).
No archived policy participates in training.

A separate [Linux CPU replication](PORTABILITY.md) found a host
arithmetic problem before any physical GPU comparison. The first difference
on the long replay was one binary32 spacing at decision 145. The first
score difference came at decision 4,901. Matching host trig rounding
reproduced the Mac signatures in every diagnostic case. It leaves the
original qualification failure intact. The offline Linux guest also
linked both CUDA replay binaries and all nine trainer variants. No device
kernels ran. No guest clock was used.

The prespecified 2% quality test would require a positive one-sided
95% bootstrap lower bound on mean M4 score minus 0.98 times mean RTX score,
and a separate reverse test for mutual non-inferiority. The paired analysis
also requires complete qualifying records. The audit reports the tuning
failure and the absent GPU session. No paired speedup interval, quality
verdict or statement about hardware superiority is justified. The rate
and time estimates here apply to one host, these builds and these seeds.
