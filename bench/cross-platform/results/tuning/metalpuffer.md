# Track B on Metal: tuning session `tuning-20261216`

Development data: seeds 1–24, as Track B in `BENCHMARK_PLAN.md` defines it. **None of it is a confirmatory result.**

## How it ran

- **Session:** started 2026-12-16 09:58 UTC at commit a86061c, where the plan was frozen. It was resumed at 10:08 UTC at
  commit 1b1ac97, which brought in amendment 1's evaluator and runner, and finished the same day.
- **Binaries:** MetalPuffer SHA-256 `52a5e2d0…`. The evaluator was `4bfaa9ee…` before the resume and `325e9821…`
  after it. `session.json` in the raw session records all of them in full.
- **Trials:** 24, sampled from `configs/search_space.json` and run in the plan's shuffled order, each with a 600 s wall
  limit.
- **Evaluation:** each trial as soon as it finished, with the curve protocol (256 episodes, seed 900001), stopping at
  the first checkpoint that reached the tuning threshold, a score of 50.
- **Selection:** `python3 bench/cross-platform/runner/select_tuned.py bench/cross-platform/runs/metal/tuning-20261216
  metalpuffer --write`. It wrote [`configs/tuned_metalpuffer.json`](../../configs/tuned_metalpuffer.json), which also
  holds every trial's arguments and its place in the ranking.
- **Conditions:** the runner's preflight checks passed at the start and at the resume. While the session ran, other
  work on the Mac was limited to unit tests and compiles.

## Results

Steady SPS is agent steps per second from each trial's own log, from 10% of its budget (measured). Time to 50 is from
launch to the file time of the first checkpoint that reached it (measured). The final score is the curve evaluation of
the final checkpoint. It is "-" where the protocol stopped at an earlier crossing, or where the policy had diverged
(amendment 1).

| Rank | Trial | Network | Envs × horizon | Epochs × minibatches | LR | Steady SPS | Time to 50 | Final score | Wall (s) | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | mingru 128×5 | 16384 × 256 | 3 × 128 | 0.0026 | 0.341M | 110.7 s | - | 159.9 | ok |
| 2 | 08 | mlp 256×7 | 4096 × 64 | 1 × 64 | 0.00018 | 0.581M | never | 16.00 | 94.4 | ok |
| 3 | 04 | mlp 128×2 | 2048 × 512 | 1 × 64 | 0.0021 | 4.871M | never | 8.06 | 11.3 | ok |
| 4 | 09 | mingru 32×1 | 512 × 512 | 3 × 8 | 0.00056 | 3.910M | never | 7.02 | 14.1 | ok |
| 5 | 01 | mlp 128×6 | 16384 × 512 | 1 × 2048 | 0.0022 | 1.996M | never | 6.98 | 25.6 | ok |
| 6 | 19 | mlp 32×1 | 256 × 512 | 3 × 2 | 0.00082 | 5.033M | never | 6.98 | 11.0 | ok |
| 7 | 22 | mingru 64×5 | 512 × 64 | 1 × 2 | 0.00022 | 2.158M | never | 6.45 | 25.6 | ok |
| 8 | 02 | mingru 128×8 | 16384 × 32 | 3 × 16 | 0.00095 | 0.218M | never | 6.45 | 250.5 | ok |
| 9 | 11 | mlp 128×8 | 1024 × 128 | 1 × 8 | 0.019 | 1.694M | never | 6.45 | 32.6 | ok |
| 10 | 17 | mlp 1024×6 | 256 × 64 | 1 × 2 | 0.0021 | 0.047M | never | 6.45 | 600.0 | wall limit |
| 11 | 20 | mlp 32×4 | 512 × 32 | 2 × 2 | 0.00016 | 4.316M | never | 6.45 | 12.8 | ok |
| 12 | 24 | mlp 256×6 | 256 × 128 | 2 × 1 | 0.00012 | 0.356M | never | 6.45 | 154.5 | ok |
| 13 | 14 | mingru 512×1 | 1024 × 256 | 2 × 4 | 0.0003 | 0.194M | never | 6.43 | 283.0 | ok |
| 14 | 07 | mingru 512×7 | 512 × 512 | 4 × 4 | 0.00015 | 0.016M | never | 6.43 | 602.0 | wall limit |
| 15 | 23 | mingru 128×4 | 1024 × 128 | 2 × 2 | 0.012 | 0.606M | never | 6.40 | 90.8 | ok |
| 16 | 18 | mingru 512×7 | 1024 × 128 | 2 × 4 | 0.0015 | 0.030M | never | 6.38 | 600.0 | wall limit |
| 17 | 15 | mlp 64×3 | 256 × 32 | 2 × 1 | 0.0004 | 3.025M | never | 5.41 | 18.3 | ok |
| 18 | 16 | mlp 64×4 | 1024 × 256 | 3 × 16 | 0.00024 | 2.838M | never | 4.53 | 19.4 | ok |
| 19 | 21 | mlp 1024×4 | 1024 × 32 | 4 × 4 | 0.0037 | 0.022M | never | 0.74 | 600.0 | wall limit |
| 20 | 03 | mlp 256×2 | 1024 × 32 | 2 × 2 | 0.027 | 0.962M | never | 0.52 | 57.3 | ok |
| 21 | 05 | mingru 512×1 | 4096 × 128 | 3 × 128 | 0.0029 | 0.131M | never | - | 208.4 | diverged: NaN, exit 1 |
| 22 | 06 | mlp 512×7 | 2048 × 32 | 4 × 2 | 0.01 | - | never | - | 4.3 | diverged: NaN, exit 1 |
| 23 | 12 | mingru 512×5 | 1024 × 256 | 3 × 4 | 0.022 | - | never | - | 30.8 | diverged: NaN, exit 1 |
| 24 | 13 | mingru 32×5 | 2048 × 64 | 4 × 16 | 0.0041 | 1.257M | never | - | 16.9 | diverged: NaN, exit 1 |

## What it shows

- **Only trial 10 reached the threshold:** after 110.7 s and 37,748,736 steps. It is the tuned arm. Its final
  checkpoint was not evaluated, because the protocol stops at the first crossing.
- **Four trials diverged:** 05, 06, 12 and 13. Their losses went NaN, and each printed `NaNs=YES` and exited with
  status 1. Under amendment 1 they have no final score and rank last.
- **Four trials hit the 600 s wall limit:** 07, 17, 18 and 21, all with networks 512 or 1,024 wide.
- **The rest never reached 50.** Most ended at 6–7, the plateau that MetalPuffer's defaults also sat on for their first
  20–30M steps in the pilot. Uniform random play scores 0.6.
- **The search did not beat MetalPuffer's defaults (calculated, from the pilot).** In the pilot, the defaults first
  reached 50 at 29.4M–46.1M steps (seeds 1–3, `results/pilot/README.md`). At their idle-GPU rate of 1.09M steps/s,
  that is about 27–42 s of training, well under trial 10's 110.7 s. The pilot's run times were not measurements, so
  this is only an indication. The confirmatory runs measure both arms.
