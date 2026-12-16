# Pilot: development seeds, exploratory

This pilot ran on 2026-12-16, before `BENCHMARK_PLAN.md` was frozen. It used development seeds 1–3 only, and set the
Track C thresholds. **None of it is a confirmatory result.**

## How it was run

- **Script:** `pilot.py`, as run, from a scratch directory, with `caffeinate -i -s python3 pilot.py 1,2,3`. Paths in
  `launch.json` are rewritten: `./` is the repository root and `<pilot>/` is the scratch directory.
- **Build:** MetalPuffer at commit 41de49e, with the evaluator then uncommitted. It was committed unchanged as
  821cc73. Commit d76a1f0 later changed how the evaluator batches MetalPuffer policies. That moves logits by at most
  about 5e-6, and two pilot checkpoints re-evaluated afterwards gave the same 256 episodes.
- **Env:** `examples/puffer_breakout.metal`, the port of PufferLib's `breakout.cu`.
- **Arms:**
  - `mp_default`: MetalPuffer's command-line defaults with `--total-steps 55000000`, which MetalPuffer rounds up to
    55,050,240 steps. A checkpoint every 16 iterations (1,048,576 steps).
  - `track_a`: the Track A workload (MinGRU 32×4, 4,096 × 32, PufferLib's γ, λ, clip and coefficients) with
    MetalPuffer's default learning rate, for 54,919,168 steps. A checkpoint every 8 iterations.
- **Evaluation:** every periodic checkpoint (the final `ck` was not evaluated), 256 envs × 1 episode, seed 900001,
  step cap 36,000. This is the plan's curve protocol.
- **Conditions:** at times during the pilot, two background jobs were building and testing other Metal code. So the
  pilot's run times are not measurements. Rerun later on an idle GPU, both configurations ran at the same speeds:
  Track A at 5.65M steps/s and the defaults at 1.09M steps/s.

## Results

Uniform random play scores 0.6 on the same protocol.

| Run | Last checkpoint | Its mean score | Best | First ≥ 20 | First ≥ 50 | First ≥ 100 | Run time (s) |
|---|---|---|---|---|---|---|---|
| mp_default_s1 | 54.5M | 145.6 | 145.6 | 25.2M | 29.4M | 34.6M | 50.3 |
| mp_default_s2 | 54.5M | 89.7 | 89.7 | 33.6M | 46.1M | never | 50.5 |
| mp_default_s3 | 54.5M | 93.4 | 93.4 | 35.7M | 45.1M | never | 50.7 |
| track_a_s1 | 54.5M | 7.0 | 7.0 | never | never | never | 9.5 |
| track_a_s2 | 54.5M | 6.4 | 6.5 | never | never | never | 9.7 |
| track_a_s3 | 54.5M | 6.4 | 6.5 | never | never | never | 9.7 |

Every `mp_default` run sat at a mean score of 5–7 for its first 20–30M steps before rising. Under the Track A
workload, which keeps PufferLib's tuned γ, λ, clip and coefficients but uses MetalPuffer's optimizer and learning
rate, MetalPuffer never left that plateau in three seeds. That is one reason Track A is reported as a throughput
comparison and not as a learning comparison.
