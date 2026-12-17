# Phase 9: MP_MPS_GEMM, measured

These are the exploratory results of the brief's Phase 9 (`optimization/PLAN.md`). They are kept apart from the
frozen confirmatory results and do not change them. Every number here was measured on the M4 Mac mini that ran the
confirmatory session, unless it is labelled calculated.

| Path | What it holds |
|---|---|
| `speed/` | `speed_compare.py`: four configurations, each run 4 times with and 4 times without `MP_MPS_GEMM=1`, in a balanced order (even repeats reverse the configurations and run the option first). Each run's `train.jsonl` and `stdout.log`, and the summary |
| `profile_default/`, `profile_mps/` | `run_profile.py`: GPU time by phase on each confirmatory arm's configuration, without and with the option |
| `gemm_reference.jsonl` | `gemm_reference.mm`: Apple's MPS fp16 GEMM on the layers' shapes, on a 4096³ product, and on both sides of the 32,768-row limit at hidden 32 to 256 |
| `learning_check/` | `learning_compare.py`: the pre-registered learning-quality check, 30 seeds with the option against the frozen runs of the same seeds |
| `SHA256SUMS` | the SHA-256 of each of these files |

## Provenance

- **Engine.**
  - Binary `cfb2f94298c370c8d06d8bf2969d03d03631efa565531cd0b77da1a2fe911442`, built from `bd5930d` on `bench/metal-opt`.
  - The learning check's `session.json` records it. The post-run script checked it before the timed runs.
  - The commits after `bd5930d` change tools, tests and comments only. Rebuilding from `2aa45f7` after the timed
    runs, and again after a later comment fix, gave the same bytes.
- **The default path is unchanged.** With the option off, this binary's final weights match the frozen binary's
  (`52a5e2d0…`) byte for byte. This was checked on each arm's first-seed command, shortened, and checked again after
  these runs.
- **Tools.** The speed comparison, the profiles and the analysis ran from `2aa45f7`. The speed and profile JSON
  files count one dirty path: this directory, which was untracked while it was being written.
- **Evaluator.** `325e9821d40668e4d890d8535198f98af18e8644a05a2b69ab8811d22ae98665`, the same build the confirmatory
  session used.
- **Seal.** The learning check's session, `runs/metal/optcheck-20261216T220622Z`, was sealed after its last run and
  before scoring, and scoring extended the seal. SHA-256 of its `SHA256SUMS`:
  - before scoring: `6f955fc28fe6eead131fcfe95920be2689139d063f3b1dffecb466baea5a13c2`;
  - after scoring: `7cb5ddabbe6aee03a0bda9db06cfb5377319a1a02bc7609021a610b1fb01022a`.

  Like the confirmatory sessions, it is not in git, because its records hold the Mac's serial number, hardware UUID
  and host name.
- **The machine.**
  - The power log shows no sleep from 21:55 UTC, before the learning check began, to the end.
  - `caffeinate` covered the check from 22:29 UTC, partway through its tenth run, and covered every later step.
  - The Mac was in use (a browser, at times playing video) during the learning check and the first minutes of the
    speed comparison.

## Commands

Run these from the repository root of `bench/metal-opt`, in this order. Everything after the learning check ran under
`caffeinate -i -s`.

```sh
python3 bench/cross-platform/optimization/learning_check.py --option MP_MPS_GEMM=1 --seeds 101 130
(cd bench/cross-platform && python3 -c "from pathlib import Path; from runner.sums import write_sums; \
    write_sums(Path('runs/metal/optcheck-20261216T220622Z'))")
clang++ -O2 -std=c++20 -fobjc-arc bench/cross-platform/optimization/gemm_reference.mm \
    -o bench/cross-platform/build/gemm_reference -framework Metal -framework MetalPerformanceShaders -framework Foundation
python3 bench/cross-platform/optimization/speed_compare.py --option MP_MPS_GEMM=1 --out <this dir>/speed
python3 bench/cross-platform/optimization/run_profile.py --out <this dir>/profile_default
python3 bench/cross-platform/optimization/run_profile.py --out <this dir>/profile_mps --env MP_MPS_GEMM=1
bench/cross-platform/build/gemm_reference > <this dir>/gemm_reference.jsonl
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/metal/optcheck-20261216T220622Z/tuned-*/
python3 bench/cross-platform/optimization/learning_compare.py \
    --baseline <the frozen session, runs/metal/confirmatory-20261216 on bench/pufferlib-parity> \
    --option bench/cross-platform/runs/metal/optcheck-20261216T220622Z --out <this dir>/learning_check
```

- The timed runs came before the scoring, which loads the CPU.
- The analysis needs no GPU. A second run wrote the same bytes.
- Each speed run's rate, recomputed from its `train.jsonl` here, matches the summary.

## Results

### Speed

The table gives steady-state agent steps per second, the median of 4 runs (measured). The ratio is the option's
median over the default's (calculated). Each run's rate is in `speed/summary.md`.

| Configuration | Default | MP_MPS_GEMM=1 | Ratio |
|---|---|---|---|
| tuned | 0.3367M | 0.4088M | 1.214 |
| defaults | 1.0814M | 1.2388M | 1.146 |
| track_a | 5.6915M | 5.6925M | 1.000 |
| track_a_h128_mb4 (exploratory) | 1.0460M | 1.2194M | 1.166 |

- **tuned, defaults and track_a_h128_mb4.** The slowest run with the option beat the fastest run without it.
- **track_a.** Track A's minibatches hold 65,536 samples, which is over the limit, so the option stays off. The
  engine says so at start-up. This ratio shows only that the switch costs nothing when it is off.
- **track_a_h128_mb4.** Track A's settings at hidden 128, with 4 minibatches of 32,768 samples. That keeps each
  minibatch within the limit.

### GPU time

**Without the option** (measured times, calculated shares):

| Group | tuned | defaults | Track A |
|---|---|---|---|
| MinGRU layer products | 61.6% | 52.6% | 30.4% |
| Scans | 21.9% | 19.3% | 25.9% |
| Rollout | 10.4% | 15.2% | 28.1% |

The engine's SIMD-group kernels run the layer products at 1.1 to 2.7 TFLOPS (calculated).

**With the option on**, the training pass takes the engine's general path. The profiler does not label that path's
encoders, so the phase tables cover only 14% (tuned) and 20% (defaults) of the GPU time, and only the totals can be
compared. The table gives GPU time per iteration, summed over command buffers (measured; the change is calculated):

| Arm | Default | MP_MPS_GEMM=1 | Change |
|---|---|---|---|
| tuned | 12,479 ms | 10,301 ms | −17.5% |
| defaults | 62.05 ms | 53.13 ms | −14.4% |
| track_a | 23.78 ms | 23.71 ms | option off |

### MPS on the layers' shapes

MPS runs the tuned and defaults arms' products at 3.20 to 3.72 TFLOPS, against 3.80 for a 4096³ product. Past 32,768
result rows it slows down. The table gives TFLOPS at 32,768 rows and then at 32,769 (measured), and the drop
(calculated):

| Hidden | Forward | Input gradient |
|---|---|---|
| 32 | 2.39 → 0.54 (4.5×) | 2.75 → 0.72 (3.8×) |
| 64 | 3.12 → 0.93 (3.4×) | 3.32 → 1.25 (2.7×) |
| 128 | 3.40 → 1.47 (2.3×) | 3.72 → 1.82 (2.0×) |
| 256 | 3.54 → 2.10 (1.7×) | 3.81 → 2.53 (1.5×) |

The weight-gradient product sums over the rows instead of returning them. At hidden 128 it runs at 3.48 TFLOPS with
65,536 rows, as fast as with 32,768 (3.39).

### Learning quality

`learning_check/learning_check.md`, as the analysis wrote it:

> **Kept** by the plan's three conditions:
> - (a) no run diverged or logged a non-finite value (measured);
> - (b) runs that never reached 50: none (measured);
> - (c) final score, option minus baseline, per seed: mean -7.16, 95% t interval -23.56 to +9.23, against the
>   margin -30 (calculated).
>
> BCa interval -22.16 to +9.02; sign-flip p = 0.3773; t = -0.89 (calculated).

| | Baseline (frozen, default path) | MP_MPS_GEMM=1 |
|---|---|---|
| Runs | 30 | 30 |
| Final score, mean (SD) | 140.68 (30.20) | 133.52 (39.78) |
| Steady-state agent steps/s, median | 0.3264M | 0.3948M |
| Reached 20; KM median time | 30/30; 90.1 s | 30/30; 75.8 s |
| Reached 50; KM median time | 30/30; 126.9 s | 30/30; 104.7 s |
| Reached 100; KM median time | 28/30; 153.0 s | 26/30; 128.5 s |

A separate script recomputed the per-seed differences from the sessions' `evals.json` files and got the same mean,
t and interval.

What the check shows, and what it does not:
- **The paired runs differ in more than the option.** MPS adds in a different order, so a seed's two runs drift
  apart. Each difference therefore mixes the option's effect with ordinary run-to-run variation.
- **It rules out a large loss, not a small one.** The check excludes a loss of 30 points or more, the plan's margin,
  which is about one standard deviation of the baseline's final scores. It does not show that the option learns as
  well: the mean difference is −7.2, and the interval runs from −23.6 to +9.2.
- **The descriptive rows lean the same way.** 26 of the option's runs reached 100, against 28, and its final scores
  spread more (SD 39.8 against 30.2).
- **The time rows are not a controlled comparison.** They compare two sessions run hours apart. The speed comparison
  above is the controlled measurement.
