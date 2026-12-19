# Track B on CUDA: the tuning stage of session `cuda-20261217T212322Z`

Development data: seeds 1–24, as Track B in `BENCHMARK_PLAN.md` defines it. **None of it is a confirmatory result.**

## How it ran

- **Machine:** one rented NVIDIA RTX 5090 (32 GB) with an AMD Ryzen 7 7800X3D, Ubuntu 24.04, CUDA 12.8, driver
  580.178.04. PufferLib branch `5.0` at `64e4570`, built with its own `build.sh breakout --cu`.
- **Session:** started 2026-12-17 21:23 UTC at commit `7c737b6`. The parity gate passed at 21:42 UTC (amendment 8),
  and the trials ran from 21:42 to 23:38 UTC.
- **Stopped and resumed (amendment 10).** Six trials (01, 19, 12, 10, 15 and 17) trained under the plan as it
  stood. The session was stopped during trial 17's evaluation, which was not finished, and resumed at 23:21 UTC at
  commit `dcb64d2`, which implements amendment 10.
- **Trials:** 24, sampled from `configs/search_space.json` and run in the plan's shuffled order, each with a 600 s
  wall limit and the confirmatory budget of 54,919,168 agent steps. Every one ended by itself with exit 0.
- **Canaries (amendment 9):** `canary/tuning/` holds two, with the arguments of trials 01 and 05, one before each
  start of the stage. The stage's record in `session.json` lists the second.
- **Evaluation (amendment 2):** on the GPU machine's CPU, each trial as soon as it finished, with the curve protocol
  (256 episodes, seed 900001), stopping at the first checkpoint that reached the tuning threshold, a score of 50.
  The evaluator built there has SHA-256 `2261e3b1…0897`.
- **Not evaluated (amendment 10):** a trial whose hidden_size² × num_layers is over 131,072 cannot be chosen. Nine
  such trials (05, 06, 07, 08, 14, 17, 18, 21 and 24) trained but were not evaluated; each one's `not_scored.json`
  lists every checkpoint it wrote. Trial 12 is over the bound too. It was evaluated before the amendment and keeps
  its evaluation, but it could not be chosen.
- **Selection:** the session's `select` stage wrote `tuned_pufferlib.json`: trial 13.

## Results

Steady SPS is agent steps per second from each trial's own log, from 10% of its budget (measured). The training
return is the last one in that log (measured; PufferLib's own number, not the evaluator's). Time to 50 is from launch
to the file time of the first checkpoint that reached it, read on the GPU machine before any copy (measured). The
final score is the curve evaluation of the final checkpoint. It is "-" where the protocol stopped at an earlier
crossing, where the policy had diverged (amendment 1), or where the trial was not evaluated.

| Rank | Trial | Hidden × layers | Hidden² × layers | Agents × horizon | Minibatch | LR | Steady SPS | Training return | Time to 50 | Final score | Wall (s) | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13 | 32×5 | 5,120 | 2048 × 64 | 8,192 | 0.040 | 19.9M | 849.2 | 0.67 s | - | 3.4 | reached 50 at 4.2M steps |
| 2 | 04 | 128×2 | 32,768 | 2048 × 512 | 16,384 | 0.014 | 10.8M | 76.0 | 4.93 s | - | 5.9 | reached 50 at 45.1M steps |
| 3 | 10 | 128×5 | 81,920 | 16384 × 256 | 32,768 | 0.019 | 17.7M | 7.3 | never | 7.5 | 4.0 | ok |
| 4 | 03 | 256×2 | 131,072 | 1024 × 32 | 16,384 | 0.83 | 24.2M | 6.7 | never | 7.0 | 2.8 | ok |
| 5 | 20 | 32×4 | 4,096 | 512 × 32 | 8,192 | 0.00022 | 12.9M | 7.0 | never | 7.0 | 4.8 | ok |
| 6 | 22 | 64×5 | 20,480 | 512 × 64 | 16,384 | 0.00035 | 14.2M | 6.7 | never | 7.0 | 4.4 | ok |
| 7 | 02 | 128×8 | 131,072 | 16384 × 32 | 32,768 | 0.0038 | 11.3M | 6.7 | never | 6.4 | 5.4 | ok |
| 8 | 01 | 128×6 | 98,304 | 16384 × 512 | 4,096 | 0.015 | 3.7M | 5.0 | never | 6.4 | 20.2 | ok |
| 9 | 19 | 32×1 | 1,024 | 256 × 512 | 65,536 | 0.0030 | 16.7M | 6.3 | never | 6.0 | 3.8 | ok |
| 10 | 16 | 64×4 | 16,384 | 1024 × 256 | 16,384 | 0.00042 | 15.3M | 3.7 | never | 3.7 | 4.2 | ok |
| 11 | 09 | 32×1 | 1,024 | 512 × 512 | 32,768 | 0.0016 | 32.1M | 2.1 | never | 2.2 | 2.3 | ok |
| 12 | 15 | 64×3 | 12,288 | 256 × 32 | 8,192 | 0.00094 | 12.8M | 0.6 | never | 0.6 | 4.8 | ok |
| 13 | 11 | 128×8 | 131,072 | 1024 × 128 | 16,384 | 0.48 | 14.7M | 6.9 | never | - | 4.3 | final policy diverged |
| 14 | 23 | 128×4 | 65,536 | 1024 × 128 | 65,536 | 0.22 | 10.8M | 6.8 | never | - | 5.7 | final policy diverged |
| - | 12 | 512×5 | 1,310,720 | 1024 × 256 | 65,536 | 0.60 | 4.8M | 0.0 | never | 0.0 | 12.0 | over the bound; evaluated before amendment 10 |
| - | 18 | 512×7 | 1,835,008 | 1024 × 128 | 32,768 | 0.0081 | 2.8M | 145.0 | - | - | 20.0 | over the bound; not evaluated |
| - | 17 | 1024×6 | 6,291,456 | 256 × 64 | 8,192 | 0.013 | 0.3M | 21.4 | - | - | 211.7 | over the bound; not evaluated |
| - | 08 | 256×7 | 458,752 | 4096 × 64 | 4,096 | 0.00025 | 2.9M | 6.8 | - | - | 19.3 | over the bound; not evaluated |
| - | 05 | 512×1 | 262,144 | 4096 × 128 | 4,096 | 0.023 | 3.6M | 6.7 | - | - | 16.0 | over the bound; not evaluated |
| - | 06 | 512×7 | 1,835,008 | 2048 × 32 | 32,768 | 0.17 | 1.8M | 6.7 | - | - | 31.3 | over the bound; not evaluated |
| - | 21 | 1024×4 | 4,194,304 | 1024 × 32 | 8,192 | 0.034 | 0.6M | 6.6 | - | - | 88.8 | over the bound; not evaluated |
| - | 14 | 512×1 | 262,144 | 1024 × 256 | 65,536 | 0.00058 | 14.8M | 1.6 | - | - | 4.2 | over the bound; not evaluated |
| - | 07 | 512×7 | 1,835,008 | 512 × 512 | 65,536 | 0.00020 | 2.2M | 1.0 | - | - | 25.4 | over the bound; not evaluated |
| - | 24 | 256×6 | 393,216 | 256 × 128 | 32,768 | 0.00014 | 6.8M | 0.8 | - | - | 8.6 | over the bound; not evaluated |

Trials are ranked as the plan ranks them: those that reached 50 first, fastest first; the rest by final score, a
trial without one last.

## What the bound may have cost (amendment 10)

The amendment says that if PufferLib's best configuration is a larger network, the tuned arm understates PufferLib.
The trials over the bound have no evaluator score, so that cannot be settled. Their own logs say this much
(measured):
- Trial 18 (512×7) ended at a training return of 145.0, and trial 17 (1024×6) at 21.4. The other eight ended between
  0.0 and 6.8, on or below the plateau near 7 where most trials stayed.
- Trial 13, the pick, ended at 849.2 and reached an evaluator score of 50 after 0.67 s. Trial 18's whole run took
  20.0 s and trial 17's 211.7 s.

Track B ranks by the time to a score of 50. A trial over the bound could have outranked trial 13 only by reaching 50
within 0.67 s of its launch, and the two that left the plateau ran at 2.8M and 0.3M steps/s against trial 13's
19.9M. So the bound probably did not change the pick (calculated from the logs; not evaluated).
