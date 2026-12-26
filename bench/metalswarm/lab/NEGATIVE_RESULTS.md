# Negative results

<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->

Refuted, inconclusive, invalid and exploratory results, kept so that nobody pays for them twice. Refuted means the data exclude the predicted effect. Inconclusive means they do not settle it, which is not evidence of no effect.

## Refuted

- **A compensated float32 dot product is at least as fast as float64 accumulation at the same accuracy.** At most 0.8536 times as fast, 1 was predicted. Speedup 0.849 [0.844, 0.854], error 1 times the baseline's. `E0010-dot-compensated`, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, stated confidence 0.12.
- **Blocking eight rows instead of four makes the full-width kernel at least 5% faster by loading each row of B half as often.** At most 1.002 times as fast, 1.05 was predicted. Speedup 0.997 [0.992, 1.002], error 1 times the baseline's. `E0011-gemm-wide-eight-rows`, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, stated confidence 0.08.
- **Spreading a float32 sum over 64 lanes keeps its error within 1.5 times that of float64 accumulation while running at least 1.5 times as fast.** Typical error is 6.27 times the baseline's, the limit is 1.5. Speedup 1.962 [1.947, 1.976], error 6.3 times the baseline's. `E0012-dot-float32-lanes`, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, stated confidence 0.04.

## Inconclusive

None.

## Supported once, not confirmed

None.

## Disputed by the verifier

None.

## Invalid candidates

None.

## Withdrawn before testing

- `breakout-adaptive-cpu-share` on macbook-air-m4: The owner decided that no loss of score is acceptable. This changes the policies, so it would have to show a score at least as good, which an equally good recipe does about 5% of the time. Not worth 150 minutes of the Mac
- `breakout-fixed-cpu-share` on macbook-air-m4: The owner decided that no loss of score is acceptable. This changes the policies, so it would have to show a score at least as good, which an equally good recipe does about 5% of the time. Not worth 150 minutes of the Mac

## Exploratory observations

- **A register-blocked kernel with constant trip counts beats the platform BLAS on the encoder's 16 by 118 by 32 product.** 0.8418 times as fast, 95% bounds 0.8364 to 0.8473. Exploratory, so it supports nothing by itself. Speedup 0.842 [0.836, 0.847], error 1 times the baseline's. `E0007-gemm-fixed-shape`, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, stated confidence 0.5.

## Inherited from MetalSwarm

Ideas that MetalSwarm's ledger ruled out or marked down before this laboratory existed. The learning twin counts decisions and measures no time.

- `average-late-weights-stop-142`: Learning twin, 48 paired seeds: averaging the last 16 rollouts did not help. It lost 11.5 points, and stopping at 142 without averaging lost 7.8.
- `cut-dead-cosine-tail`: Learning twin, 120 fresh paired seeds: stopping at 156 passes the 8.5-point rule but is not free. The mean fell 3.3 points (95% interval 0.9 to 5.7), with 2 seeds below 700 in both arms and 17 against 14 below 800. Stopping at 152 lost 6.9 points and at 148 lost 8.8. The owner decided on 2026-12-25 that no loss of score is acceptable, so it is ruled out.
- `deterministic-fixed-cpu-share`: Changes the policies. The owner decided on 2026-12-25 that no loss of score is acceptable, so this passes only if its score is shown to be at least as good. An equally good recipe would do that about 5% of the time.
- `fill-ten-cores-640-envs`: The published runner checks 16,384 decisions per rollout and this shape has 20,480. Learning twin, 48 paired seeds: 150 rollouts of 640 environments changed the mean by -11.2 points, with an interval from -26 to +3.
- `fixed-budget-140-rollouts`: Learning twin, 48 paired seeds: the mean fell 32.5 points (95% interval 14 to 54) and 10 seeds ended below 800 against 1. The six archived M4 runs that all passed were too few to show it.
- `flash-fwd-heads-frontier`: Already tried. In the study archive's runtime phase, ten runs per arm on an M4 Mac mini at 512 environments, it raised median train time from 1.27 to 1.58 ms per rollout. The fusion agent searched only the checked-out files, where no trial is recorded.
- `gpu-cpu-split-exact-scoring`: The GPU would play part of the scoring games. The evaluator must stay the same, so this is treated as not allowed unless the owner rules otherwise.
- `hybrid-share-on-short-recipe`: Same change as mingru-cpu-share-in-short-recipe. Do not add the two savings.
- `mingru-cpu-share-in-short-recipe`: Changes the policies. The owner decided on 2026-12-25 that no loss of score is acceptable, so this passes only if its score is shown to be at least as good. An equally good recipe would do that about 5% of the time.
- `prespawn-blocked-scorer`: Moves the scorer's start inside the training interval, which changes the timing harness. Needs the owner's ruling.
- `prestart-blocked-scorer`: Same change as prespawn-blocked-scorer.
- `rollout-1024-envs-8-minibatches`: The published runner checks 16,384 decisions per rollout and this shape has 32,768.
- `tail-weight-average`: Learning twin, 48 paired seeds: stopping at 134 with a 10% floor and averaging the last 24 rollouts lost 17.2 points and had 8 seeds below 800 against 1. Not worth a patch.
- `two-updates-higher-muon-rate`: Learning twin, 48 paired seeds: at 1.41 times the rate the mean fell 29.9 points (interval 13 to 49).
- `wide-encoder-staging`: Same change as rollout-stage-observation-once, proposed by two agents independently. Do not add the two savings.
- `wide-short-1024x16`: Learning twin, 48 paired seeds: 9 seeds missed 700 against 1, and the mean fell 66 points.

## Not yet tested on the target Mac

- `breakout-lazy-shader-startup`: Making only the shader libraries and pipelines that a run uses, the libraries in the background, shortens the time to a verified 700 without changing one bit of any policy.
- `breakout-simd-local-groups`: Running the Breakout rollout in threadgroups of one SIMD group shortens the time to a verified 700 without changing one bit of any policy.
- `breakout-sustained-shapes`: The Breakout trainer sustains more than 20 million decisions per second on a MacBook Air at some batch shape.
- `cpu-read-in-cache`: One core reads a 256 KiB working set at least twice as fast as a 64 MiB one.
- `dot-compensated`: A compensated float32 dot product is at least as fast as float64 accumulation at the same accuracy.
- `dot-float32-lanes`: Spreading a float32 sum over 64 lanes keeps its error within 1.5 times that of float64 accumulation while running at least 1.5 times as fast.
- `event-spin-beats-wait`: Spinning on a shared event returns control to the CPU sooner than waitUntilCompleted.
- `gemm-fixed-shape`: A register-blocked kernel with constant trip counts beats the platform BLAS on the encoder's 16 by 118 by 32 product.
- `gemm-sme-outer`: A shape-specialized SME outer-product kernel beats Accelerate on the encoder's 16 by 118 by 32 product.
- `gemm-wide-eight-rows`: Blocking eight rows instead of four makes the full-width kernel at least 5% faster by loading each row of B half as often.
- `gemm-wide-vectors`: Asking clang for full-width vectors makes the fixed-shape kernel faster than the platform BLAS at 16 by 118 by 32.
- `gpu-ane-overlap`: Running fixed GPU and Neural Engine work at the same time finishes at least 1.3 times sooner than running them in turn.
- `gpu-sme-overlap`: Running fixed GPU and CPU matrix work at the same time finishes at least 1.3 times sooner than running them in turn.
- `indirect-commands-beat-encoding`: Replaying 256 dispatches from an indirect command buffer is faster than encoding them again each time.
- `minigrid-10k-larger-processes`: Training 10,000 Empty 8 by 8 policies in three processes instead of five is at least 2% faster and changes no policy.
- `one-encoder-beats-waiting`: Encoding 256 small dependent dispatches in one encoder is at least five times as fast as committing and waiting for each.
- `register-pressure-128-live`: A shader with 128 live values per thread runs the same arithmetic at least 1.5 times slower than one with 16.
- `residency-set-first-touch`: Adding a new 64 MiB buffer to a residency set makes its first GPU use at least 5% faster.
