# Phase 9 plan: optimizing MetalPuffer after the frozen baseline

Written on 2026-12-16, before any learning-check run. The Metal baseline is frozen: the confirmatory session
`confirmatory-20261216`, run with binary `52a5e2d0…f934` at commit `b07d140`. Nothing here changes it or reruns it, and
the benchmark's rules (BENCHMARK_PLAN.md) do not change.

## Rules

- **Default computation.** A change either computes exactly what the default does, or it is an engine option that is
  off by default. Exactly means byte-identical saved weights on the three confirmatory arms' configurations.
- **Kept only if checked.** A change is kept only if it passes three checks:
  - correctness: MetalPuffer's gradient checks (`--test-grad`) pass with it on;
  - numerical stability: no run diverges or logs a non-finite loss;
  - learning quality: the check written below for that change, before its runs.
- **Speed.** Speed is measured against the default path of the same binary, in interleaved runs.
- **Reporting.** Results are reported apart from the confirmatory results, as exploratory.

## Profile (measured before any change)

`run_profile.py` times every phase of an iteration on each arm's exact confirmatory configuration, and
`gemm_reference.mm` times Apple's MPS GEMM on the same matrix shapes. The profile showed where time goes:
- **The MinGRU layer products dominate.** Each layer's forward projection, input gradient and weight gradient take 53%
  of the defaults arm's GPU time and 61% of the tuned arm's.
- **MPS is faster on those two arms' shapes.** MetalPuffer's SIMD-group kernels reach 2.3–2.65 TFLOPS in place. MPS
  reaches 3.2–3.7 TFLOPS.
- **Apple's GEMM slows down past 32,768 rows.** Its fp16 product [N × 128] × [128 × 384] runs at 3.41 TFLOPS with
  N = 32,768 rows and at 1.47 with N = 32,769, and the drop is 2.3–3.8 times at hidden sizes 32–256. The forward and
  input-gradient products have one row per minibatch sample. The defaults arm's minibatches have 16,384 samples, the
  tuned arm's 32,768 and Track A's 65,536.

## Change 1: `MP_MPS_GEMM=1`

**What it does.**
- For minibatches of at most 32,768 samples, the fp16 training passes take MetalPuffer's existing MPS path, the one
  fp16 convolutional networks use, so the layer products run in MPS.
- Larger minibatches keep the SIMD-group kernels, and the engine prints that it kept them.
- The rollout is unchanged.
- The option changes the arithmetic (another GEMM implementation), so it is off by default. Off, each arm's saved
  weights equal the frozen binary's byte for byte (checked on all three arms).

**Correctness.** With the option on, `--test-grad` passes all its checks against fp64 finite differences. 49 of its
networks took the MPS path.

**Speed.** `speed_compare.py` runs each configuration with and without the option, alternately, 3 times. A first
comparison, with a build that did not yet have the 32,768-sample limit, measured steady-state rates 1.21 times the
default's on the tuned arm and 1.16 times on the defaults arm. That is development data: neither arm's minibatches
exceed the limit, so the limit does not change those two arms.

**Learning-quality check.** It is fixed here before its runs.
- **Runs.** The tuned arm's 30 confirmatory seeds, 101–130. Each run uses the exact confirmatory command plus
  `MP_MPS_GEMM=1`. `learning_check.py` launches and records the runs as `run_metal.py` does, one after another, with
  the benchmark's 2 s gap, on the otherwise idle Mac.
- **Evaluation.** The same evaluator build (`325e9821…8665`) and the same curve and final protocols, through
  `runner/evaluate.py`.
- **Baseline.** The frozen confirmatory tuned runs at the same seeds. The default path reproduces their computation
  bit for bit (checked on shortened runs).
- **Primary measure.** The per-seed difference in final score: option minus baseline.
  - Its mean, with a 95% t interval.
  - A BCa bootstrap interval, and a two-sided sign-flip permutation p. The differences are rounded to 10⁻⁹ first.
- **Kept if all three hold:**
  - (a) no run diverges or logs a non-finite loss;
  - (b) every run reaches a score of 50, as all 30 baseline runs did;
  - (c) the lower bound of the mean difference's 95% t interval is above −30 points. That is about one SD of the
    baseline's final scores, 30.2.
- **Descriptive only:**
  - how many runs reach 20, 50 and 100;
  - the Kaplan–Meier median times to 50 and 100;
  - the steps to each threshold;
  - the training rate.
- **What it can show.** It can show a large loss of learning quality, and nothing finer:
  - The two builds' trajectories part at the first update, so the pairs are close to independent.
  - The SD of a paired difference is then about 42. That puts the interval's half-width near 16 points.
  - So it cannot establish equivalence within less than that.
- **What "kept" means.** The change stays as an option, with its measured effect documented. Whether it becomes the
  default is the owner's decision, because it changes the arithmetic of every fp16 run within the limit.

## Not done: splitting large products

Splitting each product of more than 32,768 rows into row blocks would bring MPS's speed to larger minibatches too. On
Track A's workload at hidden 128, halving the minibatch to 32,768 samples took the MPS path's update from 1.18 times
the default's time to 0.82 times (development data). The split touches dozens of MPS call sites, so it is left for
later.

## Erratum (2026-12-16, after the learning-check runs began)

The profile section says the drop past 32,768 rows is 2.3–3.8 times. The measurements behind it give 1.7–3.8 times:
at hidden 256 the forward product falls from 3.55 to 2.10 TFLOPS (1.7 times), and at hidden 128 the input-gradient
product from 3.71 to 1.83 (2.0 times). `gemm_reference.mm` now times both sides of the limit at hidden 32, 64, 128 and
256. Nothing in the checks above depends on the figure.

## Note (2026-12-16, after a code review, before any learning-check result was seen)

- **The analysis's inputs.** `learning_compare.py` now refuses to give a verdict unless the runs are the ones this plan
  describes:
  - the 30 seeds;
  - each launched with the option, with the engine reporting the MPS path;
  - every run on both sides scored at every checkpoint by the plan's evaluator build, with the benchmark's protocol.
  The measures and the three conditions are unchanged.
- **The speed comparison** now runs 4 repeats in a balanced order: even repeats reverse the configurations and run the
  option first. It keeps the arms' commands whole, checkpoint saves included, and changes only the budget. It no
  longer reports the engine's logged update time, which is a moving average that keeps part of the first iteration's.
- **The option's scope.** It moves the training products of every fp16 network onto the MPS path, not only the
  MinGRU's. The 32,768 limit counts minibatch samples, so products with a row per sample and entity, or per sample
  and position in a convolution, can still exceed 32,768 rows and run slower. The gradient checks passed with 49
  networks on the MPS path; speed was measured on the MinGRU configurations only.
- **Switching it on.** The option is on whenever the variable is set, as with the engine's other `MP_` switches, so
  `MP_MPS_GEMM=0` turns it on too.
- **First use.** Networks on the option's path do not warm MPS's kernels at start-up, so the first update pays their
  first-use cost inside the timed run. That can only lengthen the option's times to thresholds; the steady-state
  window starts after it.

## Erratum (2026-12-16, after the results)

The boundary measurements committed with the results
(`bench/cross-platform/results/optimization/20261216T231628Z-2aa45f7/gemm_reference.jsonl`) put the drop past 32,768
rows at 1.5–4.5 times, wider than either range above:
- at hidden 32 the forward product falls from 2.39 to 0.54 TFLOPS (4.5 times);
- at hidden 256 the input-gradient product falls from 3.81 to 2.53 (1.5 times).

The development runs did not time the hidden-256 input-gradient product at the limit, and they measured the small
hidden-32 forward product below it at 1.90 TFLOPS. The engine comment and the test's docstring now give 1.5–4.5 times.
Nothing in the checks depends on the figure.
